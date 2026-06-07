import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SEP_PATTERN = re.compile(r"(?:\s*\[\s*SEP\s*\]\s*|\s+SEP\s+)", flags=re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\+\#\.\-/]*", flags=re.IGNORECASE)
SENTENCE_BREAK_RE = re.compile(
    r"(?<=[\.\!\?\;\:])\s+|(?<=\))\s+(?=[A-Z])|(?<=\d)\s+(?=[A-Z][a-z])"
)

CONFIG = {
    "train": Path("train.csv"),
    "validation": Path("validation.csv"),
    "out_train": Path("train_tfidf_cosine_topk_pairs.csv"),
    "out_validation": Path("validation_tfidf_cosine_topk_pairs.csv"),
    "top_k": 3,
    "min_similarity": 0.05,
    "min_chunk_words": 45,
    "max_chunk_words": 140,
    "semantic_break_threshold": 0.16,
    "max_pairs_per_sample": 24,
    "limit": None,
}


@dataclass(frozen=True)
class PairCandidate:
    resume_idx: int
    jd_idx: int
    resume_chunk: str
    jd_chunk: str
    similarity: float


def clean_text(text: str) -> str:
    out = "" if text is None else str(text)
    out = out.replace("\u00a0", " ").replace("\ufeff", " ")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def split_resume_job(text: str) -> Tuple[str, str]:
    cleaned = clean_text(text)
    parts = SEP_PATTERN.split(cleaned, maxsplit=1)
    if len(parts) == 2:
        return clean_text(parts[0]), clean_text(parts[1])
    return cleaned, ""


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
    if not units:
        return [cleaned]
    return units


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

    out = []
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


def build_local_idf(texts: Sequence[str]) -> Dict[str, float]:
    n_docs = len(texts)
    df: Dict[str, int] = defaultdict(int)
    for txt in texts:
        toks = set(tokenize(txt))
        for t in toks:
            df[t] += 1
    return {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def to_tfidf_vector(text: str, idf: Dict[str, float]) -> Dict[str, float]:
    tf = Counter(tokenize(text))
    if not tf:
        return {}
    return {t: float(v) * idf.get(t, 1.0) for t, v in tf.items()}


def make_pair_candidates(
    resume_chunks: Sequence[str],
    jd_chunks: Sequence[str],
    top_k: int,
    min_similarity: float,
) -> List[PairCandidate]:
    if not resume_chunks or not jd_chunks:
        return []

    idf = build_local_idf(list(resume_chunks) + list(jd_chunks))
    resume_vecs = [to_tfidf_vector(x, idf) for x in resume_chunks]
    jd_vecs = [to_tfidf_vector(x, idf) for x in jd_chunks]

    out: List[PairCandidate] = []
    for jd_idx, jd_vec in enumerate(jd_vecs):
        scored = []
        for resume_idx, resume_vec in enumerate(resume_vecs):
            sim = cosine_sparse(resume_vec, jd_vec)
            scored.append((resume_idx, sim))
        scored.sort(key=lambda x: x[1], reverse=True)

        kept = 0
        for resume_idx, sim in scored:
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

        if kept == 0 and scored:
            resume_idx, sim = scored[0]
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
    if max_pairs_per_sample <= 0:
        return list(candidates)
    if len(candidates) <= max_pairs_per_sample:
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


def safe_float(v: Optional[str], default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def compute_score_norm(row: Dict[str, str]) -> float:
    raw = row.get("score_norm")
    if raw is not None and str(raw).strip():
        x = safe_float(raw, default=0.0)
        return max(0.0, min(1.0, x))
    ats = safe_float(row.get("ats_score"), default=0.0)
    return max(0.0, min(1.0, ats / 100.0))


def process_file(
    input_path: Path,
    output_path: Path,
    top_k: int,
    min_similarity: float,
    min_chunk_words: int,
    max_chunk_words: int,
    semantic_break_threshold: float,
    max_pairs_per_sample: int,
    limit: Optional[int] = None,
) -> Dict[str, float]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "pair_id",
        "ats_score",
        "score_norm",
        "original_label",
        "resume_chunk",
        "job_chunk",
        "text",
        "resume_chunk_id",
        "job_chunk_id",
        "sim_score",
        "pair_method",
    ]

    n_rows = 0
    n_pairs = 0
    n_empty = 0
    sum_pairs = 0
    sum_resume_chunks = 0
    sum_jd_chunks = 0

    with open(input_path, "r", encoding="utf-8-sig", newline="") as fin, open(
        output_path, "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for row_idx, row in enumerate(reader):
            if limit is not None and row_idx >= limit:
                break

            n_rows += 1
            sample_id = clean_text(row.get("sample_id", "")) or f"s_{row_idx}"
            original_label = clean_text(row.get("original_label", ""))
            ats_score = safe_float(row.get("ats_score"), default=0.0)
            score_norm = compute_score_norm(row)

            full_text = clean_text(row.get("text", ""))
            resume_text, jd_text = split_resume_job(full_text)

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
                resume_chunks = [resume_text] if resume_text else []
            if not jd_chunks:
                jd_chunks = [jd_text] if jd_text else []

            if not resume_chunks or not jd_chunks:
                n_empty += 1
                continue

            sum_resume_chunks += len(resume_chunks)
            sum_jd_chunks += len(jd_chunks)

            candidates = make_pair_candidates(
                resume_chunks=resume_chunks,
                jd_chunks=jd_chunks,
                top_k=top_k,
                min_similarity=min_similarity,
            )
            deduped = dedup_pairs_keep_best(candidates)
            final_pairs = cap_pairs_with_coverage(deduped, max_pairs_per_sample=max_pairs_per_sample)
            final_pairs.sort(key=lambda x: (x.jd_idx, -x.similarity, x.resume_idx))

            sum_pairs += len(final_pairs)
            n_pairs += len(final_pairs)

            for pair_idx, p in enumerate(final_pairs):
                resume_chunk = clean_text(p.resume_chunk)
                job_chunk = clean_text(p.jd_chunk)
                if not resume_chunk or not job_chunk:
                    continue
                pair_text = f"{resume_chunk} [SEP] {job_chunk}"
                writer.writerow(
                    {
                        "sample_id": sample_id,
                        "pair_id": str(pair_idx),
                        "ats_score": f"{ats_score:.6f}",
                        "score_norm": f"{score_norm:.6f}",
                        "original_label": original_label,
                        "resume_chunk": resume_chunk,
                        "job_chunk": job_chunk,
                        "text": pair_text,
                        "resume_chunk_id": str(p.resume_idx),
                        "job_chunk_id": str(p.jd_idx),
                        "sim_score": f"{p.similarity:.6f}",
                        "pair_method": "tfidf_cosine_topk",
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
    }


def main() -> None:
    train_stats = process_file(
        input_path=CONFIG["train"],
        output_path=CONFIG["out_train"],
        top_k=max(1, int(CONFIG["top_k"])),
        min_similarity=max(0.0, float(CONFIG["min_similarity"])),
        min_chunk_words=max(20, int(CONFIG["min_chunk_words"])),
        max_chunk_words=max(40, int(CONFIG["max_chunk_words"])),
        semantic_break_threshold=max(0.0, float(CONFIG["semantic_break_threshold"])),
        max_pairs_per_sample=max(1, int(CONFIG["max_pairs_per_sample"])),
        limit=CONFIG["limit"],
    )
    val_stats = process_file(
        input_path=CONFIG["validation"],
        output_path=CONFIG["out_validation"],
        top_k=max(1, int(CONFIG["top_k"])),
        min_similarity=max(0.0, float(CONFIG["min_similarity"])),
        min_chunk_words=max(20, int(CONFIG["min_chunk_words"])),
        max_chunk_words=max(40, int(CONFIG["max_chunk_words"])),
        semantic_break_threshold=max(0.0, float(CONFIG["semantic_break_threshold"])),
        max_pairs_per_sample=max(1, int(CONFIG["max_pairs_per_sample"])),
        limit=CONFIG["limit"],
    )

    print(f"Saved: {CONFIG['out_train']}")
    print(f"Saved: {CONFIG['out_validation']}")
    print("Train stats:", train_stats)
    print("Validation stats:", val_stats)


if __name__ == "__main__":
    main()
