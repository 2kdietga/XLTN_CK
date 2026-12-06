# Bài 1 – Nhận dạng nguyên âm không phụ thuộc người nói bằng FFT

**Trọng số:** 20% · **Kết quả TEST:** 91,43% (64/70 mẫu đúng) · **N_FFT được chọn:** 512.

## 1. Mục tiêu và dữ liệu

Nhận dạng một nguyên âm trong file WAV thành một trong năm nhãn `a`, `e`, `i`, `o`, `u` bằng so khớp vector phổ biên độ FFT với năm vector đại diện, sử dụng khoảng cách Euclidean. Nhãn thật lấy từ tên file để đánh giá, không dùng để quyết định dự đoán.

Theo cập nhật của giảng viên, dữ liệu gồm 42 người nói, mỗi người có 5 bản ghi nguyên âm tại 16 kHz:

| Tập | Người nói | File WAV | Mỗi nguyên âm | Mục đích |
|---|---:|---:|---:|---|
| TRAIN | 28 | 140 | 28 | Xây dựng mẫu đại diện và lựa chọn cấu hình bằng CV |
| TEST | 14 | 70 | 14 | Đánh giá trên người nói khác |

Thư mục TRAIN/TEST không trùng người nói. Mỗi thư mục người nói chứa `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. Không đưa WAV sinh tự động vào dữ liệu gốc.

## 2. Cấu trúc mã nguồn

| File | Chức năng |
|---|---|
| `../common/silence_removal.py` | Đọc WAV, Log-STE, Otsu, tách speech/silence dùng chung |
| `demo_silence.py` | Minh họa phân đoạn một file WAV |
| `preprocessing.py` | Lấy 1/3 giữa vùng nguyên âm, chia frame và kiểm tra dữ liệu |
| `fft_features.py` | Tính phổ biên độ FFT và vector trung bình của một WAV |
| `training.py` | Tạo năm vector đại diện cho mỗi N_FFT (baseline) |
| `testing.py` | Nhận dạng Euclidean, xuất kết quả baseline và confusion matrix |
| `validation.py` | 4-fold CV theo người nói, so sánh 12 cấu hình FFT |
| `improved_fft.py` | Huấn luyện và kiểm thử FFT cải tiến |
| `visualization.py` | Biểu diễn hai chiều FFT của TRAIN và TEST |
| `results/` | Kết quả thực nghiệm sinh khi chạy chương trình |

## 3. Cài đặt và chuẩn bị đường dẫn

Chạy từ thư mục gốc repository `XLTN_CK` (không phải từ trong `B1`). Môi trường đã sử dụng: Python 3.11, Windows PowerShell. Bài 1 cần NumPy, SoundFile và Matplotlib; dùng `requirements.txt` chung để cài đặt các thư viện của nhóm.

```powershell
python -m pip install -r requirements.txt
```

Ví dụ với cấu trúc dữ liệu đã sử dụng khi thực nghiệm:

```powershell
$trainRoot = ".\data\data_123\NguyenAmHuanLuyen-16k\NguyenAmHuanLuyen-16k"
$testRoot = ".\data\data_123\NguyenAmKiemThu-16k\NguyenAmKiemThu-16k"
Test-Path "$trainRoot"
Test-Path "$testRoot"
```

Cả hai lệnh `Test-Path` cần trả về `True`. Nếu cách bố trí thư mục trong repository khác, sửa hai biến cho đúng thư mục chứa các thư mục người nói. Khai báo lại hai biến nếu mở Terminal mới.

## 4. Hướng dẫn chạy từng bước

### 4.1. Tiền xử lý và kiểm tra dữ liệu

```powershell
python -m B1.demo_silence "$trainRoot/01MDA/a.wav" --min-silence-ms 300 --min-speech-ms 50
python -m B1.preprocessing "$trainRoot" --output B1/results/preprocessing/train_audit.csv
python -m B1.preprocessing "$testRoot" --output B1/results/preprocessing/test_audit.csv
```

Kết quả audit TRAIN đã ghi nhận: 138 OK, 2 CHECK, 0 ERROR trên 140 file. Hai file `04MHB/i.wav` và `04MHB/o.wav` có cảnh báo `CHECK_EDGE_SILENCE` nhưng vẫn đủ frame để trích xuất FFT. Giữ lại cả hai, không ép ranh giới phân đoạn khi không có nhãn chuẩn. Lệnh audit TEST xuất riêng để không ghi đè báo cáo TRAIN; khi kiểm thử ghi nhận 1 file CHECK và không bỏ mẫu.

### 4.2. Trích xuất FFT mẫu, huấn luyện và kiểm thử baseline

```powershell
python -m B1.fft_features "$trainRoot/01MDA/a.wav" --no-show
python -m B1.training "$trainRoot"
python -m B1.testing "$testRoot"
```

Baseline đạt 58/70 mẫu đúng (82,86%) ở cả ba N_FFT. Model lưu tại `B1/results/training/fft_templates.npz`.

### 4.3. Lựa chọn phương pháp cải tiến bằng Cross-Validation

```powershell
python -m B1.validation "$trainRoot"
```

Chương trình chia 28 người TRAIN thành 4 fold, mỗi fold giữ 7 người validation và 21 người huấn luyện, seed = 42. Các file của cùng người nói luôn nằm cùng fold. So sánh bốn cách trích xuất với ba N_FFT, tổng cộng 12 cấu hình. Không đọc TEST trong bước này.

### 4.4. Huấn luyện lại và kiểm thử cấu hình cải tiến

```powershell
python -m B1.improved_fft "$trainRoot" "$testRoot"
```

Sử dụng cấu hình cố định `preemphasis_l2` đã chọn qua CV; huấn luyện lại trên toàn bộ 140 WAV rồi kiểm thử 70 WAV. Kết quả lưu riêng tại `B1/results/improved_fft/`, không ghi đè baseline.

### 4.5. Trực quan hóa 2D

```powershell
python -m B1.visualization
```

Đọc model và vector đặc trưng từ kết quả cải tiến ở bước 4.4. Không cần huấn luyện lại.

## 5. Quy trình thực hiện và cấu hình

1. Đọc WAV, chuyển mono, loại DC và chuẩn hóa biên độ tín hiệu.
2. Chia frame 25 ms, tính STE và Log-STE; tìm ngưỡng bằng Otsu nếu không cung cấp ngưỡng cố định.
3. Loại vùng speech ngắn dưới 50 ms, sau đó lấp khoảng silence nội bộ ngắn dưới 300 ms. Nếu còn nhiều vùng speech, B1 chọn vùng liên tục dài nhất và ghi cảnh báo.
4. Lấy 1/3 giữa vùng nguyên âm và chia thành M frame không chồng lấp, 400 mẫu/frame. Chỉ dùng frame đầy đủ.
5. Với bản cải tiến, thực hiện pre-emphasis trên chuỗi mẫu liên tục của các frame: `y[n] = x[n] - 0.97*x[n-1]` (giữ mẫu đầu). Áp dụng cửa sổ Hamming rồi tính phổ biên độ FFT. Baseline bỏ qua pre-emphasis.
6. Trung bình M vector phổ biên độ thành một vector cho mỗi WAV; bản cải tiến chuẩn hóa L2 vector này. Với từng nguyên âm, trung bình 28 vector TRAIN tạo một vector đại diện. Không chuẩn hóa lại vector đại diện.
7. Tính năm khoảng cách Euclidean từ vector TEST tới năm vector đại diện, chọn nhãn có khoảng cách nhỏ nhất.

| Tham số | Giá trị B1 |
|---|---|
| Sampling rate | 16.000 Hz |
| Frame / hop | 25 ms / 25 ms |
| Số mẫu mỗi frame | 400 |
| Ngưỡng phân đoạn | Otsu trên Log-STE |
| Minimum speech / silence nội bộ | 50 ms / 300 ms |
| N_FFT | 512, 1024, 2048 |
| Cửa sổ | Hamming |
| Pre-emphasis (cải tiến) | alpha = 0,97 |
| Chuẩn hóa đặc trưng (cải tiến) | L2 sau trung bình các frame |
| Phân loại | Euclidean, một vector đại diện mỗi nguyên âm |

Module `common` có thể được gọi độc lập bởi B2–B4. Cấu hình và lấy 1/3 giữa ở trên thuộc B1, không bắt buộc áp dụng cho toàn bộ các bài.

## 6. Kết quả thực nghiệm

### 6.1. Audit tiền xử lý TRAIN

| Cấu hình | OK | CHECK | ERROR |
|---|---:|---:|---:|
| Trước lọc speech ngắn | 135 | 5 | 0 |
| Sau lọc speech ngắn | 138 | 2 | 0 |

Tỷ lệ OK sau cải tiến là 98,57% (138/140), chỉ là tỷ lệ vượt qua audit tự động, không phải độ chính xác phân đoạn hay nhận dạng. Không có ground truth phân đoạn để đo sai số ranh giới.

### 6.2. Cross-Validation (TRAIN)

| Đặc trưng | FFT 512 | FFT 1024 | FFT 2048 | Đúng/140 (mỗi N_FFT) |
|---|---:|---:|---:|---:|
| FFT gốc | 84,29% | 84,29% | 84,29% | 118 |
| FFT + L2 | 87,86% | 87,86% | 87,86% | 123 |
| FFT + Pre-emphasis | 86,43% | 86,43% | 86,43% | 121 |
| **FFT + Pre-emphasis + L2** | **90,00%** | **90,00%** | **90,00%** | **126** |

Chọn `preemphasis_l2`. Ưu tiên N_FFT = 512 khi đồng hạng để giảm số chiều và chi phí tính toán.

### 6.3. Đánh giá TEST

| N_FFT | Baseline đúng/sai | Baseline accuracy | Cải tiến đúng/sai | Cải tiến accuracy |
|---:|---:|---:|---:|---:|
| 512 | 58 / 12 | 82,86% | 64 / 6 | 91,43% |
| 1024 | 58 / 12 | 82,86% | 64 / 6 | 91,43% |
| 2048 | 58 / 12 | 82,86% | 64 / 6 | 91,43% |

Accuracy tăng 8,57 điểm phần trăm, số lỗi giảm 50%. Tăng N_FFT chỉ làm dày lưới lấy mẫu phổ thông qua zero-padding của frame 400 mẫu, không bổ sung thông tin tín hiệu mới. Cả ba N_FFT có cùng accuracy trong thực nghiệm này.

### 6.4. Confusion matrix cải tiến (N_FFT = 512)

Hàng là nhãn thật, cột là nhãn dự đoán.

| Thật / Dự đoán | a | e | i | o | u | Đúng (%) |
|---|---:|---:|---:|---:|---:|---:|
| a | 13 | 0 | 0 | 1 | 0 | 92,86 |
| e | 1 | 11 | 1 | 1 | 0 | 78,57 |
| i | 0 | 0 | 13 | 0 | 1 | 92,86 |
| o | 1 | 0 | 0 | 13 | 0 | 92,86 |
| u | 0 | 0 | 0 | 0 | **14** | 100,00 |

/u/ đúng nhiều nhất (14/14); /e/ sai nhiều nhất (3/14). Có sáu cặp nhầm lẫn đồng hạng, mỗi cặp một mẫu. Nhầm lẫn hai chiều giữa /i/ và /u/ giảm từ 7 xuống 1. Tuy nhiên /e/ giảm từ 12 xuống 11 mẫu đúng so với baseline.

### 6.5. Trực quan hóa FFT trên mặt phẳng 2D

Chọn hai bin trên tập TRAIN theo Fisher Score (ưu tiên các chiều có biến thiên giữa lớp lớn so với trong lớp), cách nhau tối thiểu 250 Hz. Loại bin DC và nửa phổ đối xứng khỏi tập ứng viên. Kết quả N_FFT = 512: bin 46 (1437,5 Hz) và bin 14 (437,5 Hz). Mỗi điểm biểu diễn một WAV, màu là nhãn thật, dấu X là mẫu đại diện TRAIN. Hai biểu đồ dùng cùng hệ trục. Đây chỉ là hình chiếu 2D; phân loại vẫn dùng đủ 512 chiều.

## 7. Kết quả đầu ra

Các đường dẫn sau tính từ thư mục gốc repository. Chạy các lệnh ở mục 4 để tạo lại nếu file chưa được lưu trên GitHub.

| Thư mục | File chính |
|---|---|
| `B1/results/preprocessing/` | `train_audit.csv`, `test_audit.csv` (sau khi chạy audit tương ứng), WAV demo |
| `B1/results/fft_demo/` | `01MDA_a_fft.png`, `01MDA_a_fft.npz` |
| `B1/results/training/` | `fft_templates.npz`, `training_details.csv`, `vowel_templates_512.png`, `vowel_templates_1024.png`, `vowel_templates_2048.png` |
| `B1/results/testing/` | `predictions.csv`, `accuracy_summary.csv`, `confusion_matrix_512.png/.csv`, `per_vowel_512.csv` |
| `B1/results/validation/` | `validation_summary.csv`, `validation_folds.csv`, `validation_variants.csv` |
| `B1/results/improved_fft/training/` | Model, vector TRAIN, CSV và ba biểu đồ phổ nguyên âm |
| `B1/results/improved_fft/testing/` | Vector TEST, `predictions.csv`, `accuracy_summary.csv`, `confusion_matrix_512.png/.csv`, `per_vowel_512.csv` |
| `B1/results/visualization/` | `fft_train_2d.png`, `fft_test_2d.png`, `selected_dimensions.csv` |

Mỗi `predictions.csv` của baseline và cải tiến có 210 kết quả (70 WAV × 3 N_FFT), gồm nhãn thật, nhãn dự đoán, đúng/sai và khoảng cách Euclidean. Đồ thị phổ hiển thị nửa phổ không âm từ 0 đến 8 kHz, trong khi vector dùng để nhận dạng có đầy đủ N_FFT chiều.

## 8. Lưu ý đánh giá và giới hạn

- Tập TEST baseline đã được đánh giá trước khi xây dựng phương pháp cải tiến. Việc lựa chọn cấu hình cải tiến thực hiện bằng CV trên TRAIN, nhưng kết quả TEST sau cải tiến không phải đánh giá trên một tập hoàn toàn chưa từng tiếp xúc trong quá trình phát triển.
- Tỷ lệ nhận dạng 91,43% là kết quả trên 70 bản ghi của 14 người, không bảo đảm cùng mức chính xác cho mọi người nói hoặc điều kiện thu âm khác.
- B1 vẫn sử dụng FFT và Euclidean, không sử dụng MFCC, K-Means, GMM hay HMM.

## 9. Tài liệu tham khảo theo đề bài

- Slide Chapter 6 – Speech Signal Processing (phân đoạn tín hiệu).
- Hands-on lab on Speech Processing – Frequency-domain processing (2021): https://www.csd.uoc.gr/~hy578/2021/Project0_Part2.pdf
- CITA – So sánh phương pháp đường bao phổ và phương pháp ảnh phổ trong tìm kiếm âm nhạc (2021), phần mô hình so khớp mẫu.
