# Datasets Chunk

Thư mục này chứa file zip nén dữ liệu ghép cặp Resume - JD dạng đoạn văn bản (chunk).

## 1. Dữ liệu nén (`train_semantic_sbert_topk_pairs.zip`)
Sau khi giải nén file zip này, bạn sẽ nhận được 4 file CSV:
*   **`train_semantic_sbert_topk_pairs.csv`**: Dữ liệu huấn luyện tạo bằng phương pháp SBERT (Sentence-BERT) Cosine Top-K.
*   **`train_tfidf_cosine_topk_pairs.csv`**: Dữ liệu huấn luyện tạo bằng phương pháp TF-IDF Cosine Top-K.
*   **`validation_sbert_embedding_cosine_topk_pairs.csv`**: Dữ liệu đánh giá (validation) tương ứng cho phương pháp SBERT.
*   **`validation_tfidf_cosine_topk_pairs.csv`**: Dữ liệu đánh giá (validation) tương ứng cho phương pháp TF-IDF.

## 2. Cấu trúc cột chính trong file CSV
*   `sample_id`: ID của mẫu Resume-JD gốc.
*   `resume_chunk`: Đoạn văn bản cắt từ Resume.
*   `job_chunk`: Đoạn văn bản cắt từ Job Description (JD).
*   `text`: Văn bản ghép cặp dạng `[resume_chunk] [SEP] [job_chunk]`.
*   `score_norm`: Điểm chuẩn hóa độ phù hợp (từ 0.0 đến 1.0) dùng để huấn luyện mô hình.
