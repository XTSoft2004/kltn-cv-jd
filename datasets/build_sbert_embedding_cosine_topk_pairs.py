import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\+\#\.\-/]*", flags=re.IGNORECASE)
SEP_PATTERN = re.compile(r"(?:\s*\[\s*SEP\s*\]\s*|\s+SEP\s+)", flags=re.IGNORECASE)
SENTENCE_BREAK_RE = re.compile(
    r"(?<=[\.\!\?\;\:])\s+|(?<=\))\s+(?=[A-Z])|(?<=\d)\s+(?=[A-Z][a-z])"
)

LABEL_TO_SCORE = {
    "no fit": 0.0,
    "potential fit": 0.5,
    "good fit": 1.0,
}

CONFIG = {
    "train": Path("train.csv"),
    "validation": Path("validation.csv"),
    "out_train": Path("train_sbert_embedding_cosine_topk_pairs.csv"),
    "out_validation": Path("validation_sbert_embedding_cosine_topk_pairs.csv"),
    "model_name_or_path": "sentence-transformers/all-mpnet-base-v2",
    "device": None,
    "batch_size": 32,
    "max_seq_length": 384,
    "top_k": 3,
    "min_similarity": 0.20,
    "min_chunk_words": 45,
    "max_chunk_words": 140,
    "semantic_break_threshold": 0.16,
    "max_pairs_per_sample": 24,
    "start_row": 0,
    "limit": None,
    "progress_every": 100,
}


@dataclass(frozen=True)
class PairCandidate:
    resume_idx: int
    jd_idx: int
    resume_chunk: str
    jd_chunk: str
    similarity: float


def clean_text(text: object) -> str:
    out = "" if text is None else str(text)
    out = out.replace("\u00a0", " ").replace("\ufeff", " ")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def split_resume_job(text: object) -> Tuple[str, str]:
    cleaned = clean_text(text)
    parts = SEP_PATTERN.split(cleaned, maxsplit=1)
    if len(parts) == 2:
        return clean_text(parts[0]), clean_text(parts[1])
    return cleaned, ""


def get_resume_jd_text(row: Dict[str, str]) -> Tuple[str, str]:
    resume_text = clean_text(row.get("resume_text", ""))
    jd_text = clean_text(row.get("job_description_text", ""))
    if resume_text or jd_text:
        return resume_text, jd_text
    return split_resume_job(row.get("text", ""))


def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a).intersection(b)
    dot = sum(a[t] * b[t] for t in common)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def split_sentence_units(text: str) -> List[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    rough = SENTENCE_BREAK_RE.split(cleaned)
    units = [clean_text(x) for x in rough if clean_text(x)]
    return units or [cleaned]


def merge_tiny_units(units: Sequence[str], min_words: int) -> List[str]:
    if not units:
        return []

    merged: List[str] = []
    buf: List[str] = []
    buf_words = 0

    for unit in units:
        w = len(tokenize(unit))
        if w == 0:
            continue

        if w >= min_words:
            if buf:
                merged.append(clean_text(" ".join(buf)))
                buf = []
                buf_words = 0
            merged.append(unit)
            continue

        buf.append(unit)
        buf_words += w
        if buf_words >= min_words:
            merged.append(clean_text(" ".join(buf)))
            buf = []
            buf_words = 0

    if buf:
        if merged:
            merged[-1] = clean_text(f"{merged[-1]} {' '.join(buf)}")
        else:
            merged.append(clean_text(" ".join(buf)))

    return [x for x in merged if x]


def split_chunk_by_words(text: str, max_words: int, min_tail_words: int = 10) -> List[str]:
    words = text.split()
    if len(words) <= max_words:
        return [clean_text(text)] if clean_text(text) else []

    out: List[str] = []
    i = 0
    n = len(words)
    while i < n:
        j = min(i + max_words, n)
        tail = n - j
        if out and tail > 0 and tail < min_tail_words:
            out[-1] = clean_text(f"{out[-1]} {' '.join(words[i:n])}")
            break
        out.append(clean_text(" ".join(words[i:j])))
        i = j
    return [x for x in out if x]


def semantic_chunk_text(
    text: str,
    min_chunk_words: int,
    max_chunk_words: int,
    semantic_break_threshold: float,
) -> List[str]:
    units = merge_tiny_units(split_sentence_units(text), min_words=6)
    if not units:
        return []

    chunks: List[str] = []
    cur_units: List[str] = []
    cur_tf: Counter = Counter()
    cur_words = 0

    for unit in units:
        tokens = tokenize(unit)
        if not tokens:
            continue
        unit_tf = Counter(tokens)

        if not cur_units:
            cur_units = [unit]
            cur_tf = Counter(unit_tf)
            cur_words = len(tokens)
            continue

        sim = cosine_sparse(cur_tf, unit_tf)
        force_break = cur_words >= max_chunk_words
        semantic_break = sim < semantic_break_threshold and cur_words >= min_chunk_words

        if force_break or semantic_break:
            current = clean_text(" ".join(cur_units))
            chunks.extend(split_chunk_by_words(current, max_words=max_chunk_words))
            cur_units = [unit]
            cur_tf = Counter(unit_tf)
            cur_words = len(tokens)
        else:
            cur_units.append(unit)
            cur_tf.update(unit_tf)
            cur_words += len(tokens)

    if cur_units:
        current = clean_text(" ".join(cur_units))
        chunks.extend(split_chunk_by_words(current, max_words=max_chunk_words))

    return [x for x in chunks if len(tokenize(x)) >= 3]


def label_to_score(label: str) -> float:
    cleaned = clean_text(label).lower()
    if cleaned in LABEL_TO_SCORE:
        return LABEL_TO_SCORE[cleaned]
    try:
        value = float(cleaned)
    except ValueError:
        return 0.0
    if value > 1.0:
        value = value / 100.0
    return max(0.0, min(1.0, value))


def safe_float(value: object, default: float = 0.0) -> float:
    cleaned = clean_text(value)
    if not cleaned:
        return default
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        return float(cleaned)
    except ValueError:
        return default


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def compute_score_norm(row: Dict[str, str]) -> float:
    raw_score_norm = row.get("score_norm")
    if raw_score_norm is not None and clean_text(raw_score_norm):
        return clamp01(safe_float(raw_score_norm, default=0.0))

    raw_ats_score = row.get("ats_score")
    if raw_ats_score is not None and clean_text(raw_ats_score):
        return clamp01(safe_float(raw_ats_score, default=0.0) / 100.0)

    label = clean_text(row.get("label", "")) or clean_text(row.get("original_label", ""))
    return label_to_score(label)


def load_sentence_transformer(
    model_name_or_path: str,
    device: Optional[str],
    max_seq_length: int,
):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: sentence-transformers. Install it in the runtime used to build "
            "chunk 04, for example: pip install sentence-transformers"
        ) from exc

    kwargs = {}
    if device:
        kwargs["device"] = device

    model = SentenceTransformer(model_name_or_path, **kwargs)

    if max_seq_length > 0:
        model.max_seq_length = max_seq_length
    return model


def encode_chunks(model, texts: Sequence[str], batch_size: int):
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)
    return embeddings


def make_pair_candidates_sbert(
    model,
    resume_chunks: Sequence[str],
    jd_chunks: Sequence[str],
    top_k: int,
    min_similarity: float,
    batch_size: int,
) -> List[PairCandidate]:
    if not resume_chunks or not jd_chunks:
        return []

    resume_emb = encode_chunks(model, resume_chunks, batch_size=batch_size)
    jd_emb = encode_chunks(model, jd_chunks, batch_size=batch_size)
    scores = jd_emb @ resume_emb.T

    out: List[PairCandidate] = []
    for jd_idx in range(scores.shape[0]):
        ranked = sorted(
            ((resume_idx, float(scores[jd_idx, resume_idx])) for resume_idx in range(scores.shape[1])),
            key=lambda x: x[1],
            reverse=True,
        )

        kept = 0
        for resume_idx, sim in ranked:
            if kept >= top_k:
                break
            if sim < min_similarity and kept > 0:
                continue
            out.append(
                PairCandidate(
                    resume_idx=resume_idx,
                    jd_idx=jd_idx,
                    resume_chunk=resume_chunks[resume_idx],
                    jd_chunk=jd_chunks[jd_idx],
                    similarity=sim,
                )
            )
            kept += 1

        if kept == 0 and ranked:
            resume_idx, sim = ranked[0]
            out.append(
                PairCandidate(
                    resume_idx=resume_idx,
                    jd_idx=jd_idx,
                    resume_chunk=resume_chunks[resume_idx],
                    jd_chunk=jd_chunks[jd_idx],
                    similarity=sim,
                )
            )

    return out


def dedup_pairs_keep_best(candidates: Sequence[PairCandidate]) -> List[PairCandidate]:
    best: Dict[Tuple[str, str], PairCandidate] = {}
    for c in candidates:
        key = (c.resume_chunk, c.jd_chunk)
        prev = best.get(key)
        if prev is None or c.similarity > prev.similarity:
            best[key] = c
    return list(best.values())


def cap_pairs_with_coverage(
    candidates: Sequence[PairCandidate],
    max_pairs_per_sample: int,
) -> List[PairCandidate]:
    if max_pairs_per_sample <= 0 or len(candidates) <= max_pairs_per_sample:
        return list(candidates)

    by_jd: Dict[int, List[PairCandidate]] = defaultdict(list)
    for c in candidates:
        by_jd[c.jd_idx].append(c)
    for jd_idx in by_jd:
        by_jd[jd_idx].sort(key=lambda x: x.similarity, reverse=True)

    selected: List[PairCandidate] = []
    seen_keys = set()

    for jd_idx in sorted(by_jd.keys()):
        best = by_jd[jd_idx][0]
        key = (best.resume_chunk, best.jd_chunk)
        if key not in seen_keys:
            selected.append(best)
            seen_keys.add(key)
        if len(selected) >= max_pairs_per_sample:
            return selected

    rest = sorted(candidates, key=lambda x: x.similarity, reverse=True)
    for c in rest:
        if len(selected) >= max_pairs_per_sample:
            break
        key = (c.resume_chunk, c.jd_chunk)
        if key in seen_keys:
            continue
        selected.append(c)
        seen_keys.add(key)
    return selected


def process_file(
    input_path: Path,
    output_path: Path,
    model,
    top_k: int,
    min_similarity: float,
    min_chunk_words: int,
    max_chunk_words: int,
    semantic_break_threshold: float,
    max_pairs_per_sample: int,
    batch_size: int,
    start_row: int,
    limit: Optional[int],
    progress_every: int,
) -> Dict[str, float]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "source_row",
        "pair_id",
        "label",
        "ats_score",
        "score_norm",
        "original_label",
        "resume_chunk",
        "job_chunk",
        "text",
        "resume_chunk_id",
        "job_chunk_id",
        "sim_score",
        "chunk_method",
        "pair_method",
    ]

    n_rows = 0
    n_pairs = 0
    n_empty = 0
    sum_pairs = 0
    sum_resume_chunks = 0
    sum_jd_chunks = 0
    label_counts: Counter = Counter()
    score_counts: Counter = Counter()

    with input_path.open("r", encoding="utf-8-sig", newline="") as fin, output_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        input_columns = set(reader.fieldnames or [])
        has_split_text = {"resume_text", "job_description_text"}.issubset(input_columns)
        has_joined_text = "text" in input_columns
        if not has_split_text and not has_joined_text:
            raise ValueError(
                f"{input_path}: missing text columns; expected either "
                "resume_text/job_description_text or a joined text column with SEP"
            )
        score_columns = {"score_norm", "ats_score", "label", "original_label"}
        if not input_columns.intersection(score_columns):
            raise ValueError(
                f"{input_path}: missing score column; expected one of {sorted(score_columns)}"
            )

        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        processed_rows = 0
        for row_idx, row in enumerate(reader):
            if row_idx < start_row:
                continue
            if limit is not None and processed_rows >= limit:
                break

            n_rows += 1
            processed_rows += 1
            if progress_every > 0 and processed_rows % progress_every == 0:
                print(f"{input_path.name}: processed {processed_rows} rows; current source row={row_idx}")

            resume_text, jd_text = get_resume_jd_text(row)
            label = clean_text(row.get("label", ""))
            original_label = clean_text(row.get("original_label", "")) or label
            if not label:
                label = original_label
            ats_score = safe_float(row.get("ats_score"), default=float("nan"))
            ats_score_out = "" if math.isnan(ats_score) else f"{ats_score:.6f}"
            if not resume_text or not jd_text:
                n_empty += 1
                continue

            resume_chunks = semantic_chunk_text(
                resume_text,
                min_chunk_words=min_chunk_words,
                max_chunk_words=max_chunk_words,
                semantic_break_threshold=semantic_break_threshold,
            )
            jd_chunks = semantic_chunk_text(
                jd_text,
                min_chunk_words=min_chunk_words,
                max_chunk_words=max_chunk_words,
                semantic_break_threshold=semantic_break_threshold,
            )

            if not resume_chunks:
                resume_chunks = [resume_text]
            if not jd_chunks:
                jd_chunks = [jd_text]
            if not resume_chunks or not jd_chunks:
                n_empty += 1
                continue

            candidates = make_pair_candidates_sbert(
                model=model,
                resume_chunks=resume_chunks,
                jd_chunks=jd_chunks,
                top_k=top_k,
                min_similarity=min_similarity,
                batch_size=batch_size,
            )
            final_pairs = cap_pairs_with_coverage(
                dedup_pairs_keep_best(candidates),
                max_pairs_per_sample=max_pairs_per_sample,
            )
            final_pairs.sort(key=lambda x: (x.jd_idx, -x.similarity, x.resume_idx))
            if not final_pairs:
                n_empty += 1
                continue

            score_norm = compute_score_norm(row)
            sample_id = clean_text(row.get("sample_id", "")) or f"s_{row_idx}"

            sum_resume_chunks += len(resume_chunks)
            sum_jd_chunks += len(jd_chunks)
            sum_pairs += len(final_pairs)
            n_pairs += len(final_pairs)
            label_counts[original_label or label or "unknown"] += len(final_pairs)
            score_counts[f"{score_norm:.6f}"] += len(final_pairs)

            for pair_idx, p in enumerate(final_pairs):
                resume_chunk = clean_text(p.resume_chunk)
                job_chunk = clean_text(p.jd_chunk)
                writer.writerow(
                    {
                        "sample_id": sample_id,
                        "source_row": str(row_idx),
                        "pair_id": str(pair_idx),
                        "label": label,
                        "ats_score": ats_score_out,
                        "score_norm": f"{score_norm:.6f}",
                        "original_label": original_label,
                        "resume_chunk": resume_chunk,
                        "job_chunk": job_chunk,
                        "text": f"{resume_chunk} [SEP] {job_chunk}",
                        "resume_chunk_id": str(p.resume_idx),
                        "job_chunk_id": str(p.jd_idx),
                        "sim_score": f"{p.similarity:.6f}",
                        "chunk_method": "semantic_chunking_no_overlap",
                        "pair_method": "sbert_embedding_cosine_topk",
                    }
                )

    avg_pairs = (sum_pairs / n_rows) if n_rows else 0.0
    avg_resume_chunks = (sum_resume_chunks / n_rows) if n_rows else 0.0
    avg_jd_chunks = (sum_jd_chunks / n_rows) if n_rows else 0.0
    return {
        "rows": n_rows,
        "pairs": n_pairs,
        "empty_rows_skipped": n_empty,
        "avg_pairs_per_row": avg_pairs,
        "avg_resume_chunks_per_row": avg_resume_chunks,
        "avg_jd_chunks_per_row": avg_jd_chunks,
        "label_counts": dict(label_counts),
        "score_norm_counts": dict(score_counts),
    }


def main() -> None:
    model = load_sentence_transformer(
        model_name_or_path=CONFIG["model_name_or_path"],
        device=CONFIG["device"],
        max_seq_length=max(0, int(CONFIG["max_seq_length"])),
    )

    train_stats = process_file(
        input_path=CONFIG["train"],
        output_path=CONFIG["out_train"],
        model=model,
        top_k=max(1, int(CONFIG["top_k"])),
        min_similarity=float(CONFIG["min_similarity"]),
        min_chunk_words=max(20, int(CONFIG["min_chunk_words"])),
        max_chunk_words=max(40, int(CONFIG["max_chunk_words"])),
        semantic_break_threshold=max(0.0, float(CONFIG["semantic_break_threshold"])),
        max_pairs_per_sample=max(1, int(CONFIG["max_pairs_per_sample"])),
        batch_size=max(1, int(CONFIG["batch_size"])),
        start_row=max(0, int(CONFIG["start_row"])),
        limit=CONFIG["limit"],
        progress_every=max(0, int(CONFIG["progress_every"])),
    )
    print(f"Saved: {CONFIG['out_train']}")
    print("Train stats:", train_stats)

    validation_stats = process_file(
        input_path=CONFIG["validation"],
        output_path=CONFIG["out_validation"],
        model=model,
        top_k=max(1, int(CONFIG["top_k"])),
        min_similarity=float(CONFIG["min_similarity"]),
        min_chunk_words=max(20, int(CONFIG["min_chunk_words"])),
        max_chunk_words=max(40, int(CONFIG["max_chunk_words"])),
        semantic_break_threshold=max(0.0, float(CONFIG["semantic_break_threshold"])),
        max_pairs_per_sample=max(1, int(CONFIG["max_pairs_per_sample"])),
        batch_size=max(1, int(CONFIG["batch_size"])),
        start_row=max(0, int(CONFIG["start_row"])),
        limit=CONFIG["limit"],
        progress_every=max(0, int(CONFIG["progress_every"])),
    )
    print(f"Saved: {CONFIG['out_validation']}")
    print("Validation stats:", validation_stats)


if __name__ == "__main__":
    main()
