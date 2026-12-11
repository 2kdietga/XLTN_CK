# Cấu trúc dự án Nhận dạng tiếng nói

Dự án gồm 4 bài nhận dạng tiếng nói không phụ thuộc người nói: **B1 — FFT + Euclidean**, **B2 — MFCC + K-Means**, **B3 — MFCC + GMM-HMM cho nguyên âm**, **B4 — MFCC + GMM-HMM cho 52 từ rời rạc**. Hướng dẫn cài đặt và chạy từng bài xem tại [README.md](README.md).

## Cấu trúc chính

```text
Cuối Kỳ/
├── B1/                  Nhận dạng 5 nguyên âm bằng FFT
├── B2/                  Nhận dạng 5 nguyên âm bằng MFCC và K-Means
├── B3/                  Nhận dạng 5 nguyên âm bằng MFCC và GMM-HMM
├── B4/                  Nhận dạng 52 từ bằng MFCC và GMM-HMM
├── Common/              Đọc audio, quản lý dữ liệu, MFCC và tách khoảng lặng
├── data/
│   ├── data_123/        Dữ liệu nguyên âm dùng cho B1–B3
│   └── data_4/          Dữ liệu từ rời rạc và bảng nhãn cho B4
├── eda/                 Notebook khảo sát dữ liệu nguyên âm và từ
├── requirements.txt     Danh sách thư viện Python
└── README.md            Hướng dẫn sử dụng và tổng quan bài toán
```

## Vai trò các thành phần

| Thành phần | File/thư mục chính và chức năng |
|---|---|
| **B1** | `preprocessing.py`: lấy vùng ổn định; `fft_features.py`: trích FFT; `training.py` / `testing.py`: tạo mẫu và nhận dạng; `validation.py`: chọn cấu hình bằng CV; `improved_fft.py`: bản cải tiến pre-emphasis + L2 |
| **B2** | `config.py`: cấu hình, đường dẫn; `features.py`: trích MFCC; `model.py`: mẫu trung bình, K-Means và so khớp; `main.py`: thực nghiệm; `validate.py`: CV; `final_test.py`: đánh giá test |
| **B3** | `run.py`: điểm chạy chính; `config.py` / `data.py`: cấu hình và dữ liệu; `features/`: MFCC và đặc trưng động; `models/`: GMM-HMM; `training/`: CV, Grid search và Optuna; `evaluation.py`: đánh giá; `state_analysis.py`: phân tích trạng thái ẩn |
| **B4** | Cấu trúc pipeline riêng tương tự B3; `run.py`: Grid search, báo cáo CV và kiểm thử; `configs/`: các cấu hình, gồm ensemble khuyến nghị; `models/`: GMM-HMM và ensemble; `research.py`: thực nghiệm so sánh; `tests/`: kiểm tra một số thành phần mô hình |
| **Common** | `audio.py`: đọc WAV; `dataset.py`: quét dữ liệu, gán nhãn; `mfcc.py`: trích MFCC; `silence_removal.py`: tách khoảng lặng bằng năng lượng; `b4_silence_removal.py`: xử lý khoảng lặng bằng Silero VAD cho B4 |
| **eda** | `eda_123.ipynb` và `eda_4.ipynb`: khảo sát hai bộ dữ liệu |

Các file trực quan hóa trong từng bài phục vụ vẽ đặc trưng, ma trận nhầm lẫn và phân tích kết quả.

## Dữ liệu và kết quả

- **B1–B3:** `data/data_123/NguyenAmHuanLuyen-16k/` và `NguyenAmKiemThu-16k/` có thêm một cấp thư mục cùng tên trước các thư mục người nói. TRAIN gồm **28 người, 140 WAV**; TEST gồm **14 người, 70 WAV**. Mỗi người có 5 file `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`.
- **B4:** `data/data_4/train/` gồm **20 người A–T, 1.040 WAV**, mỗi người đọc 52 từ. `labels.csv` ánh xạ mã bản ghi sang nhãn; `TextLabels.docx` là tài liệu nhãn gốc. Tập TEST do giảng viên cung cấp, chưa có sẵn trong dự án.
- **Đầu ra:** B1 lưu trong `B1/results/`; B2 trong `B2/outputs/`; B3 trong các thư mục `B3/results_<loại mô hình>/` và các thư mục thực nghiệm riêng; B4 trong `B4/results/`. Các báo cáo gồm dự đoán từng file, độ chính xác, ma trận nhầm lẫn; B3–B4 còn có model, lịch sử EM và biểu đồ Viterbi.

B1–B2 dùng vùng 1/3 giữa nguyên âm để lấy đặc trưng ổn định; B3 dùng toàn bộ vùng speech liên tục dài nhất; B4 cắt khoảng lặng ngoài bằng Silero VAD. Các bước CV tách theo người nói, sau đó huấn luyện lại trên toàn bộ TRAIN để đánh giá TEST.

Tài liệu chi tiết nằm trong từng bài: [B1](B1/readme1.md), [B2](B2/reamde2.md), [B3](B3/PIPELINE.md), [B4](B4/README.md).
