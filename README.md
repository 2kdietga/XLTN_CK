Tên từng thành viên ứng với username github:
Lê Văn Gia Huy: giahuy2005
Nguyễn Văn Huy: naamsiu, huy123456
Đặng Đức Thắng: 2kdietga

# Nhận dạng tiếng nói — B1–B4

## Cách sử dụng

### 1. Cài đặt và chuẩn bị dữ liệu

Chạy các lệnh dưới đây bằng **PowerShell tại thư mục gốc dự án** (chứa `B1/`–`B4/` và `requirements.txt`). Dùng Python 3.11 hoặc 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
python -m pip install -r requirements.txt

$trainRoot = "data/data_123/NguyenAmHuanLuyen-16k/NguyenAmHuanLuyen-16k"
$testRoot = "data/data_123/NguyenAmKiemThu-16k/NguyenAmKiemThu-16k"
```

- **B1–B3:** mỗi thư mục người nói chứa `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`; TRAIN có 28 người (140 file), TEST có 14 người (70 file).
- **B4:** đặt dữ liệu huấn luyện tại `data/data_4/train/<speaker>/`, ví dụ `A/A01.wav`; nhãn nằm trong `data/data_4/labels.csv`. Có 20 người nói, 52 từ, tổng cộng 1.040 file.
- Audio đầu vào là WAV mono, 16 kHz. Nếu bố trí dữ liệu khác, sửa đường dẫn tương ứng; riêng B2 sửa trong `B2/config.py`. Khai báo lại hai biến khi mở terminal mới.

### 2. Bài 1 — FFT + Euclidean

```powershell
# Huấn luyện và kiểm thử baseline
python -m B1.training "$trainRoot"
python -m B1.testing "$testRoot" --model B1/results/training/fft_templates.npz

# So sánh cấu hình bằng CV, sau đó chạy bản cải tiến
python -m B1.validation "$trainRoot"
python -m B1.improved_fft "$trainRoot" "$testRoot"
```

Kết quả lưu tại `B1/results/`: mẫu FFT, bảng dự đoán, độ chính xác và ma trận nhầm lẫn; bản cải tiến nằm trong `improved_fft/`.

### 3. Bài 2 — MFCC + K-Means

```powershell
# Thực nghiệm MFCC 13 chiều với K = 2, 3, 4, 5
python -m B2.main

# Đánh giá chéo trên TRAIN và kiểm thử các phương án
python -m B2.validate
python -m B2.final_test
```

Kết quả lưu tại `B2/outputs/`; báo cáo CV nằm trong `validation/`, báo cáo test cuối nằm trong `final_test/`. Mã kiểm thử cuối dùng K = 2 đã chốt từ validation, đồng thời xuất bảng so sánh các K.

### 4. Bài 3 — MFCC + GMM-HMM cho nguyên âm

```powershell
# Grid search → Optuna → huấn luyện lại → đánh giá TEST
python -m B3.run optimize --train "$trainRoot" --test "$testRoot" --top-k 5 --trials 50 --seed 42
```

Chương trình thử MFCC 13/26/39 chiều, 3/4/5 trạng thái và 1/2/3 Gaussian; CV tách theo người nói. Kết quả mặc định lưu tại `B3/results_left-right/<run-id>/`, gồm cấu hình tốt nhất, model, báo cáo CV/test, đường hội tụ EM và biểu đồ Viterbi. Bước tối ưu có thể chạy lâu.

### 5. Bài 4 — MFCC + GMM-HMM cho từ rời rạc

Trong B4, grid dùng train để chọn cấu hình qua 5-fold CV. Sau đó final huấn luyện lại trên toàn bộ train rồi chấm test. Chạy từ thư mục gốc dự án trong PowerShell:

1. Tìm cấu hình bằng grid search
   .\.venv312\Scripts\python.exe -u -m B4.run grid `  --train data/data_4/train`
   --labels data/data_4/labels.csv `  --config-json B4/configs/recommended.json`
   --states 5 6 7 --mixes 1 2 3 `  --topologies bakis_tempered --covariances tied`
   --folds 5 --n-iter 30 `
   --out B4/results/grid
   Lệnh in ra đường dẫn best_config.json của lượt grid mới.
2. Huấn luyện trên toàn bộ train và chạy test
   Thay đường dẫn cấu hình dưới đây bằng best_config.json vừa được grid in ra:
   .\.venv312\Scripts\python.exe -u -m B4.run final `  --train data/data_4/train`
   --test data/data_4/test `  --labels data/data_4/labels.csv`
   --config-json B4/results/grid/<run-id>/best_config.json `
   --out B4/results/final
   Nếu muốn dùng luôn cấu hình đã chọn trước đó, bỏ qua grid và dùng [best_config.json hiện có](/D:/xltn/cuoiky/XLTN_CK/B4/results/grid/20261211_164705_187034/best_config.json) ở lệnh final. Kết quả gồm accuracy test, confusion matrix và các hình Viterbi.

## Tổng quan 4 bài toán

Các bài đều nhận dạng tiếng nói **không phụ thuộc người nói**, tiến từ so khớp phổ đến mô hình hóa chuỗi đặc trưng.

| Bài    | Bài toán                                           | Phương pháp chính                                                                      | Nội dung khảo sát                                                                          |
| ------ | -------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **B1** | Nhận dạng 5 nguyên âm `a, e, i, o, u`              | Tách khoảng lặng → lấy 1/3 giữa → FFT → so khớp Euclidean với mẫu đại diện             | N_FFT = 512/1024/2048; cải tiến pre-emphasis và chuẩn hóa L2                               |
| **B2** | Nhận dạng 5 nguyên âm bằng đặc trưng đường bao phổ | MFCC 13 chiều trên vùng ổn định → K-Means tạo K mẫu/nguyên âm → so khớp Euclidean      | K = 2/3/4/5; so sánh đặc trưng gốc và chuẩn hóa                                            |
| **B3** | Nhận dạng nguyên âm bằng mô hình chuỗi             | MFCC và đặc trưng động → GMM-HMM riêng cho mỗi nguyên âm → chọn nhãn theo điểm mô hình | Số chiều MFCC, số trạng thái, số Gaussian; hội tụ EM và đường trạng thái Viterbi           |
| **B4** | Nhận dạng 52 từ rời rạc                            | Silero VAD cắt khoảng lặng ngoài → MFCC 39 chiều → GMM-HMM cho từng từ                 | Số trạng thái/Gaussian; kết hợp mô hình; CV theo người nói và đánh giá TEST khi có dữ liệu |

`Common/` chứa các hàm dùng chung; `data/` chứa dữ liệu; `eda/` chứa notebook khảo sát. Đầu ra nhận dạng gồm nhãn dự đoán từng file, độ chính xác và ma trận nhầm lẫn.

Chi tiết: [B1](B1/readme1.md) · [Yêu cầu B2](B2/reamde2.md) · [Yêu cầu B3](B3/readme3.md) · [Pipeline B3](B3/PIPELINE.md) · [Yêu cầu B4](B4/reamde4.md) · [Hướng dẫn B4](B4/README.md).
