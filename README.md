# Nhận dạng tiếng nói

Repository phục vụ bài tập xử lý và nhận dạng tiếng nói. Hiện tại có dữ liệu nguyên âm tiếng Việt, các hàm dùng chung để đọc và xử lý âm thanh, cùng phần tiền xử lý B1. Tài liệu yêu cầu cho B1–B4 nằm trong từng thư mục bài.

## Cấu trúc hiện tại

```text
.
├── common/
│   ├── __init__.py
│   ├── audio.py
│   ├── dataset.py
│   ├── mfcc.py
│   └── silence_removal.py
├── B1/
│   ├── demo_silence.py
│   ├── preprocessing.py
│   └── readme1.md
├── B2/
│   ├── __init__.py
│   └── reamde2.md
├── B3/
│   └── readme3.md
├── B4/
│   └── reamde4.md
├── eda/
│   └── eda_123.py
├── data/
│   ├── data_123/
│   └── data_4/
│       ├── train/
│       └── TextLabels.docx
├── requirements.txt
└── README.md
```

- **`common/`**: code dùng lại giữa các bài để đọc audio, quét và gán nhãn dataset, trích xuất MFCC, và phân đoạn Speech/Silence. Chi tiết API ở mục [Common API](#common-api).
- **`B1/`**: tiền xử lý file nguyên âm, lấy đoạn ổn định ở giữa nguyên âm, chia thành các khung FFT và xuất báo cáo kiểm tra dataset CSV. `demo_silence.py` minh họa phân đoạn và có thể lưu WAV chỉ chứa Speech.
- **`B2/`, `B3/`, `B4/`**: hiện có tài liệu yêu cầu bài tập; chưa thấy mã nguồn pipeline nhận dạng trong các thư mục này.
- **`eda/`**: dành cho phân tích dữ liệu; `eda_123.py` hiện đang trống.
- **`data/`**: dữ liệu âm thanh của B1–B3 và dữ liệu từ rời rạc cho B4.

## Common API

Các hàm dưới đây được mô tả theo code hiện tại. WAV thường được đọc ở 16 kHz; các hàm đọc audio mặc định kiểm tra sample rate này, trừ khi truyền `expected_sr=None`.

### `common/audio.py` — đọc audio và metadata

#### `load_audio(path, expected_sr=16000, mono=True)`

- **Input:** đường dẫn `str | Path`; sample rate mong đợi (`int` hoặc `None`); `mono=True` để bắt buộc một kênh, `False` để cho phép nhiều kênh.
- **Output:** tuple `(waveform, sr)`. `waveform` là `numpy.ndarray` `float32`; mono có shape `(n_samples,)`, nhiều kênh có shape `(n_samples, n_channels)`. `sr` là sample rate thực tế.
- **Lỗi:** `FileNotFoundError` nếu không có file; `ValueError` nếu không phải WAV, sai sample rate/số kênh, file rỗng hoặc tín hiệu có NaN/Inf.
- **Lưu ý:** không bỏ DC, không chuẩn hóa biên độ và không tự chuyển stereo thành mono.

#### `get_audio_info(path, expected_sr=16000)`

- **Input:** đường dẫn WAV; sample rate mong đợi (`int` hoặc `None`).
- **Output:** dictionary gồm `path`, `sample_rate`, `channels`, `frames`, `duration` (giây), `format` và `subtype`. Chỉ đọc metadata, không tải waveform.
- **Lỗi:** `FileNotFoundError` nếu không có file; `ValueError` nếu không phải WAV hoặc sample rate không khớp.

### `common/dataset.py` — tìm file và gán nhãn

#### `scan_audio(root)`

- **Input:** thư mục gốc.
- **Output:** danh sách `Path` của tất cả file `.wav` tìm đệ quy, sắp xếp theo đường dẫn không phân biệt hoa/thường. Trả danh sách rỗng nếu thư mục không có WAV.
- **Lỗi:** `FileNotFoundError` nếu `root` không phải thư mục.

#### `load_labels(csv_path)`

- **Input:** CSV có hai cột bắt buộc `id` và `labels`; hỗ trợ UTF-8/UTF-8 BOM.
- **Output:** dictionary `{id: label}`. ID giữ dạng chuỗi để không mất số 0 đầu, ví dụ `"01"`.
- **Lỗi:** `ValueError` nếu thiếu cột, ID/label rỗng hoặc ID trùng; file không tồn tại sẽ phát sinh `FileNotFoundError`.

#### `load_vowel_dataset(root)`

- **Input:** thư mục chứa WAV theo dạng `<speaker>/a.wav`, `<speaker>/e.wav`, ...
- **Output:** `pandas.DataFrame` chỉ gồm file có tên `a`, `e`, `i`, `o`, `u` (không phân biệt hoa/thường). Mỗi hàng có `path` (`Path`), `speaker` (tên thư mục cha), `label_id` và `label` (nguyên âm viết thường).
- **Lưu ý:** chỉ lập danh sách đường dẫn và nhãn, không đọc nội dung audio. Kết quả thực tế là DataFrame, dù docstring trong hàm đang ghi `list[dict]`.

#### `load_word_dataset(root, csv_path)`

- **Input:** thư mục WAV B4 dạng `<speaker>/<speaker><id>.wav` (ví dụ `A/A01.wav`) và CSV nhãn dạng `id,labels` (ví dụ `01,Chủ`).
- **Output:** danh sách dictionary, mỗi phần tử có `path` (`Path`), `speaker`, `label_id` (chuỗi hai chữ số) và `label` tra từ CSV.
- **Kiểm tra:** tên file phải khớp mẫu một chữ cái + hai chữ số; chữ cái phải khớp thư mục speaker và ID phải có trong CSV. Sai định dạng/không khớp sẽ báo `ValueError`.

### `common/mfcc.py` — trích xuất đặc trưng MFCC

#### `extract_mfcc(signal, sample_rate, *, n_mfcc=13, frame_ms=25.0, hop_ms=10.0, n_fft=512, n_mels=40)`

- **Input:** `signal` mono một chiều, không rỗng và hữu hạn; `sample_rate` tính bằng Hz. Các tham số còn lại điều khiển số hệ số MFCC, độ dài khung/bước nhảy, FFT và số băng Mel.
- **Output:** `numpy.ndarray` shape `(M, n_mfcc)`, mỗi hàng là vector MFCC của một khung. Giá trị mặc định tạo khung 25 ms với bước 10 ms.
- **Lỗi:** `ValueError` nếu audio không hợp lệ, tham số không dương, tín hiệu ngắn hơn một khung, `n_fft` nhỏ hơn khung hoặc `n_mfcc` không nằm trong `[1, n_mels]`.
- **Lưu ý:** không cắt khoảng lặng, không lấy trung bình các khung; bước khung dùng các khung đầy đủ.

### `common/silence_removal.py` — đọc WAV và phân đoạn Speech/Silence

#### Kiểu kết quả `SegmentationResult`

`split_speech_silence()` và `process_wav()` trả về dataclass `SegmentationResult` với:

- Metadata: `sample_rate`, `threshold_db`, `frame_ms`, `hop_ms`, `min_silence_ms`, `min_speech_ms`, `frame_length`.
- Mảng theo khung: `ste`, `log_ste_db`, `frame_start_samples`, `speech_mask`.
- Các đoạn theo thời gian: `speech_segments` và `silence_segments`, mỗi đoạn là `(start_seconds, end_seconds)`.
- Audio đã cắt: `speech_chunks` / `silence_chunks` là danh sách mảng mono; `speech_audio` / `silence_audio` là các chunk cùng loại được nối lại. Nếu không có chunk, audio nối là mảng rỗng.

#### Các hàm

| Hàm | Input chính | Output và tác dụng |
|---|---|---|
| `read_wav_file(file_path, *, remove_dc=True, normalize=True)` | Đường dẫn WAV; tùy chọn bỏ DC và chuẩn hóa đỉnh | `(sample_rate, signal)`; tín hiệu mono `float64`. Nhiều kênh được gộp bằng trung bình; mặc định trừ mean và chia cho peak lớn nhất. |
| `extract_ste(signal, sample_rate, frame_ms=25.0, hop_ms=None)` | Mảng mono; sample rate; thời lượng frame/hop | `(ste, frame_start_samples, frame_length)`; năng lượng trung bình bình phương mỗi frame, vị trí bắt đầu theo sample và độ dài frame theo sample. Bỏ qua frame cuối nếu không đủ mẫu; mặc định hop bằng frame (không overlap). |
| `compute_log_ste(ste, epsilon=1e-12)` | Mảng STE không âm | Mảng Log-STE theo dB: `10 * log10(ste + epsilon)`. |
| `estimate_threshold_otsu(log_ste_db, bins=256)` | Mảng Log-STE; số bins histogram | Một ngưỡng dB ước lượng bằng Otsu. Báo `ValueError` nếu không có giá trị hữu hạn. |
| `classify_speech(log_ste_db, threshold_db)` | Log-STE và ngưỡng dB | Mảng boolean theo frame; `True` khi Log-STE `>= threshold_db`. |
| `remove_short_speech_regions(speech_mask, frame_step_ms=25.0, min_speech_ms=50.0, *, frame_ms=None)` | Mask Speech theo frame và thời lượng tối thiểu | Mask boolean mới, trong đó các run Speech ngắn hơn ngưỡng bị xóa. Đặt `min_speech_ms=0` để tắt lọc. |
| `fill_short_silence_gaps(speech_mask, frame_step_ms, min_silence_ms=200.0)` | Mask Speech, khoảng cách frame và ngưỡng thời lượng | Mask boolean mới; lấp khoảng lặng ngắn hơn ngưỡng chỉ khi nằm giữa hai đoạn Speech. Giữ nguyên khoảng lặng đầu/cuối. |
| `remove_short_silences(speech_mask, frame_ms, min_silence_ms=200.0)` | Cùng loại input như `fill_short_silence_gaps` | Tên tương thích cũ; chuyển tiếp tới hàm lấp khoảng lặng ngắn. |
| `mask_to_segments(speech_mask, frame_start, frame_length, sample_rate, signal_length)` | Mask theo frame, vị trí/độ dài frame theo sample, sample rate và tổng số mẫu | Danh sách `(start_seconds, end_seconds)`; các frame Speech kề nhau hoặc chồng lấp được gộp. |
| `split_speech_silence(signal, sample_rate, *, threshold_db=None, threshold_method="otsu", frame_ms=25.0, hop_ms=None, min_silence_ms=200.0, min_speech_ms=0.0)` | Audio mono và sample rate; ngưỡng/tham số phân đoạn tùy chọn | `SegmentationResult`. Tính STE → Log-STE → phân lớp; nếu không truyền ngưỡng thì hiện chỉ hỗ trợ Otsu. Sau đó lọc Speech ngắn, lấp gap ngắn và tạo chunk Speech/Silence. |
| `process_wav(file_path, **segmentation_kwargs)` | Đường dẫn WAV và các tùy chọn được hỗ trợ bởi `split_speech_silence` | Đọc WAV bằng `read_wav_file()` rồi trả `SegmentationResult`. |
| `save_audio(file_path, signal, sample_rate)` | Đường dẫn đích, audio mono một chiều không rỗng và sample rate | Ghi WAV, tự tạo thư mục cha nếu cần; không trả giá trị. |

`read_wav_file()` báo `FileNotFoundError` khi thiếu file; các hàm xử lý báo `ValueError` khi shape, thời lượng hoặc tham số không hợp lệ.

### `common/__init__.py` — API package

File này gom và định nghĩa `__all__` cho các hàm audio, dataset và phân đoạn, để dự định có thể import trực tiếp từ `common`. Tuy nhiên code hiện tại có hai điểm cần biết:

1. `__init__.py` import `export_csv` từ `dataset.py`, nhưng `dataset.py` hiện không định nghĩa hàm đó. Đã kiểm tra: `python -c "import common"` lỗi `ImportError` vì `export_csv` không tồn tại. Do đó **hiện chưa dùng được các import qua package `common`** cho tới khi sửa điểm này.
2. `extract_mfcc` có trong `mfcc.py` nhưng chưa được re-export trong `__init__.py`.

## Dữ liệu nguyên âm

Trong `data/data_123/` có hai tập:

```text
data/data_123/
├── NguyenAmHuanLuyen-16k/
│   └── NguyenAmHuanLuyen-16k/
│       └── <speaker-id>/
│           ├── a.wav
│           ├── e.wav
│           ├── i.wav
│           ├── o.wav
│           └── u.wav
└── NguyenAmKiemThu-16k/
    └── NguyenAmKiemThu-16k/
        └── <speaker-id>/
            └── (cùng 5 file nguyên âm)
```

Mỗi file WAV là một mẫu nguyên âm; tên file là nhãn. Dataset hiện có 210 file: 28 người nói trong tập huấn luyện (140 file) và 14 người nói trong tập kiểm thử (70 file). Các file đã kiểm tra có định dạng mono, 16 kHz, 16-bit PCM; thời lượng mỗi mẫu thay đổi.

**Lưu ý:** tài liệu bài tập trong `B1/readme1.md`, `B2/reamde2.md` và `B3/readme3.md` mô tả mỗi tập có 21 người nói, 105 file. Số lượng đó không khớp với dữ liệu hiện có trong `data/data_123/`; nên xác nhận phiên bản dataset trước khi báo cáo kết quả.

## Dữ liệu từ rời rạc B4

`data/data_4/` hiện có tập huấn luyện và bảng nhãn:

```text
data/data_4/
├── TextLabels.docx
└── train/
    ├── A/
    │   ├── A01.wav
    │   ├── A02.wav
    │   └── ... A52.wav
    ├── B/
    │   └── ... B01.wav–B52.wav
    └── ... T/
        └── ... T01.wav–T52.wav
```

Có 20 thư mục người nói (`A`–`T`), mỗi thư mục chứa 52 file, tổng cộng **1.040 WAV**. Tên file gồm mã người nói và số thứ tự bản ghi, ví dụ `A01.wav`. [TextLabels.docx](data/data_4/TextLabels.docx) ánh xạ 52 mã nhãn `VC001`–`VC052` với từ được đọc; dùng bảng này để tra nhãn tương ứng với thứ tự bản ghi. Nội dung gồm từ điều khiển và chữ số/nguyên âm, ví dụ `VC001` là “Chủ”, `VC002` là “Về”, `VC052` là “Thổ địa”.

Các file WAV trong tập huấn luyện đã kiểm tra đều là mono, 16 kHz, 16-bit PCM; thời lượng quan sát được khoảng 0,56–3,14 giây. Tài liệu B4 mô tả mỗi bản ghi là một từ kẹp giữa hai khoảng lặng. Hiện tại `data/data_4/` **chưa có thư mục test**; tài liệu B4 nói tập kiểm thử sẽ được cung cấp riêng.

## Cài đặt

Từ thư mục gốc repository, cài các thư viện liệt kê trong `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Các dependency chính gồm NumPy, SciPy, librosa, SoundFile, scikit-learn, hmmlearn, Matplotlib, Seaborn và Pandas.

## Chạy tiền xử lý B1

Audit tập huấn luyện và xuất CSV:

```bash
python -m B1.preprocessing "data/data_123/NguyenAmHuanLuyen-16k/NguyenAmHuanLuyen-16k"
```

Mặc định CSV được ghi vào `B1/results/preprocessing/train_audit.csv`. Có thể chỉ định đường dẫn xuất và thông số khoảng lặng:

```bash
python -m B1.preprocessing "data/data_123/NguyenAmHuanLuyen-16k/NguyenAmHuanLuyen-16k" --output "B1/results/preprocessing/train_audit.csv" --min-silence-ms 300 --min-speech-ms 50
```

Script chỉ quét các file WAV có tên `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. Mỗi file được phân đoạn với khung 25 ms; B1 giữ đoạn Speech dài nhất, lấy một phần ba ở giữa rồi chia thành các khung FFT dài 25 ms. Các trường hợp có nhiều đoạn Speech, thiếu khoảng lặng hoặc lỗi sẽ được đánh dấu trong CSV.

Chạy demo phân đoạn cho một file:

```bash
python -m B1.demo_silence "data/data_123/NguyenAmHuanLuyen-16k/NguyenAmHuanLuyen-16k/01MDA/a.wav"
```

Demo hiển thị waveform, Log-STE và các đoạn Speech; nếu tìm thấy Speech thì lưu WAV kết quả trong `B1/results/preprocessing/`.

## Tài liệu bài tập

- [B1/readme1.md](B1/readme1.md): nhận dạng nguyên âm bằng đặc trưng FFT.
- [B2/reamde2.md](B2/reamde2.md): nhận dạng nguyên âm bằng MFCC và phân cụm K-means.
- [B3/readme3.md](B3/readme3.md): nhận dạng nguyên âm bằng MFCC và HMM.
- [B4/reamde4.md](B4/reamde4.md): nhận dạng từ rời rạc bằng MFCC và HMM; tập huấn luyện hiện có ở `data/data_4/train/`, còn tập test được cung cấp riêng theo tài liệu.

Tên `reamde2.md` và `reamde4.md` giữ nguyên như trong repository.
