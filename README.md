# ATS Resume-JD Matching System

Dự án so khớp Hồ sơ xin việc (Resume) và Mô tả công việc (Job Description - JD) phục vụ cho hệ thống ATS.

## Cấu trúc thư mục dự án

*   **`datasets/`**: Chứa dữ liệu gốc và script tạo dữ liệu chunk.
    *   `train.csv` & `validation.csv`: Dữ liệu thô gốc.
    *   `build_tfidf_cosine_topk_pairs.py`: Script tạo cặp chunk bằng phương pháp TF-IDF.
    *   `build_sbert_embedding_cosine_topk_pairs.py`: Script tạo cặp chunk bằng phương pháp SBERT.
*   **`datasets_chunk/`**: Chứa file nén dữ liệu ghép cặp (`train_semantic_sbert_topk_pairs.zip`) và file README hướng dẫn.
*   **`full_backbone/`**: Chứa các file Jupyter Notebook (`.ipynb`) dùng để fine-tune các mô hình phân loại/so khớp.
    *   `tfidf_cosine_topk/`: Các notebook huấn luyện mô hình dựa trên dữ liệu tạo từ TF-IDF.
    *   `sbert_embedding_cosine_topk/`: Các notebook huấn luyện mô hình dựa trên dữ liệu tạo từ SBERT.
