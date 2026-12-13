# Two is Better Than One: Thí nghiệm Học Đa miền trên Bài toán Phân loại Cảm xúc từ Giọng nói (SER)

Đồ án học phần **Nhập môn Học máy và Khai phá dữ liệu (IT3190)** — Nhóm 24 (Trường CNTT&TT, Đại học Bách Khoa Hà Nội).

## Cấu trúc thư mục
- `notebooks/`: Toàn bộ 5 Jupyter Notebook thực nghiệm lưu giữ đầy đủ mã nguồn và bảng kết quả chạy:
  - `01_preprocessing_and_feature_extraction.ipynb`
  - `02_speaker_split_single_models.ipynb`
  - `03_emotion_split_single_models.ipynb`
  - `04_ensemble_soft_voting_and_stacking.ipynb`
  - `05_error_analysis_and_visualization.ipynb`
- `src/`: Mã nguồn Python được mô-đun hóa kèm cấu hình siêu tham số:
  - `config.yaml`: Cấu hình đường dẫn, thông số trích xuất đặc trưng và siêu tham số tối ưu cho 2 kịch bản chia dữ liệu.
  - `preprocessing.py`: Làm sạch tín hiệu, cắt khoảng lặng, trích xuất 355 đặc trưng (`openSMILE eGeMAPSv02` + `Librosa`) và phân chia dữ liệu.
  - `training.py`: Huấn luyện và đánh giá đa hạt giống các mô hình đơn (`RF`, `SVM`, `XGBoost`) và tổ hợp (`Soft Voting`, `Stacking`).
  - `visualization.py`: Vẽ ma trận nhầm lẫn chuẩn hóa và biểu đồ chiếu không gian đặc trưng PCA 2D.
- `reports/`: Mã nguồn báo cáo LaTeX (`main.tex`) và slide thuyết trình Beamer (`slides.tex`).
- `ser-demo-system.zip`: Gói ứng dụng demo web **SER Demo Studio**.

## Bộ dữ liệu đặc trưng (Kaggle Datasets)
Toàn bộ 355 đặc trưng âm học (`openSMILE eGeMAPSv02` + `Librosa` + thống kê khoảng lặng) đã được trích xuất sẵn và chia theo 2 kịch bản thực nghiệm trên Kaggle:
- **Speaker-Split (Độc lập người nói):** [quhiulng/ser-speaker](https://www.kaggle.com/datasets/quhiulng/ser-speaker) (`tabular_features_v2_raw.csv`)
- **Emotion-Split (Phân tầng theo cặp dataset–cảm xúc):** [quhiulng/ser-emotion](https://www.kaggle.com/datasets/quhiulng/ser-emotion) (`tabular_features_v2_emotion_split.csv`)

Khi chạy trên Local, tải hai file `.csv` trên về thư mục `ser_features/` để `src/training.py` tự động nạp dữ liệu.

## Chạy nhanh bằng CLI
```bash
pip install -r requirements.txt
python src/training.py --split speaker --config src/config.yaml
python src/training.py --split emotion --config src/config.yaml

