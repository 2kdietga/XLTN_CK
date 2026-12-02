Bài 1: Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT
(trọng số điểm: 20%)

Input:
tín hiệu tiếng nói (chứa 01 nguyên âm và khoảng lặng) của tập kiểm thử (thư mục NguyenAmKiemThu-16k gồm 21 người, 105 file test).

Output:
Kết quả nhận dạng (dự đoán) nhãn nguyên âm của mỗi file test (/a/, …,/u/), Đúng/Sai (dựa vào nhãn tên file).
Xuất 05 vector đặc trưng biểu diễn 05 nguyên âm trên cùng 01 đồ thị.
Bảng thống kê độ chính xác nhận dạng tổng hợp (%) theo số chiều của vector đặc trưng (là số điểm lấy mẫu trên miền tần số N_FFT với 03 giá trị 512, 1024, 2048).
Ma trận nhầm lẫn (confusion matrix) của trường hợp có độ chính xác tổng hợp cao nhất trong 3 giá trị N_FFT trên: ma trận này thống kê số lần nhận dạng đúng/sai của mỗi cặp nguyên âm (có highlight nguyên âm đc nhận dạng đúng và bị nhận dạng sai nhiều nhất) theo format sau:

Nhãn dự đoán
/a/
/e/
/i/
/o/
/u/
Nhãn đúng
/a/
Số lần /a/ nhận dạng đúng là /a/
Số lần /a/ nhận dạng sai thành /e/
Số lần /a/ nhận dạng sai thành /i/
Số lần /a/ nhận dạng sai thành /o/
Số lần /a/ nhận dạng sai thành /u/
/e/
Số lần /e/ nhận dạng sai thành /a/
Số lần /e/ nhận dạng đúng là /e/
…
…
…
/i/
Số lần /i/ nhận dạng sai thành /a/
…
Số lần /i/ nhận dạng đúng là /i/
…
…
/o/
…
…
…
Số lần /o/ nhận dạng đúng là /o/
…
/u/
…
…
…
…
Số lần /u/ nhận dạng đúng là /u/

Dữ liệu sử dụng để thiết lập và hiệu chỉnh các thông số của thuật toán:
tín hiệu tiếng nói (mỗi tín hiệu chứa 01 nguyên âm ở giữa và 2 khoảng lặng ở 2 đầu) của tập huấn luyện (thư mục NguyenAmHuanLuyen-16k gồm 21 người, 105 file huấn luyện).

Yêu cầu:
Cài đặt BT nhận dạng theo mô hình tương tự như BT tìm kiếm âm thanh (trong TLTK [4]) gồm 3 thuật toán sau:
Phân đoạn tín hiệu thành nguyên âm và khoảng lặng (slide Chapter6_SPEECH SIGNAL PROCESSING).
Trích xuất vector đặc trưng phổ của 05 nguyên âm dựa trên tập huấn luyện (gồm 21 người, 105 file huấn luyện):
Đánh dấu vùng có đặc trưng phổ ổn định đặc trưng cho nguyên âm: chia vùng chứa nguyên âm tìm được ở bước 1 thành 3 đoạn có độ dài bằng nhau và lấy đoạn nằm giữa (giả sử gồm M khung).
Trích xuất vector FFT của 1 khung tín hiệu với số chiều là N_FFT (=512, 1024, 2048) dùng các hàm thư viện.
Tính vector đặc trưng cho 1 nguyên âm của 1 người nói = Trung bình cộng của M vector FFT của M khung thuộc vùng ổn định.
Tính vector đặc trưng cho 1 nguyên âm của nhiều người nói = Trung bình cộng của các vector đặc trưng cho 1 nguyên âm của 21 người nói (trong tập huấn luyện).
So khớp vector FFT của tín hiệu nguyên âm đầu vào (thuộc tập kiểm thử) với 5 vector đặc trưng đã trích xuất của 5 nguyên âm (dựa trên tập huấn luyện) để đưa ra kết quả nhận dạng nguyên âm bằng cách tính 5 khoảng cách Euclidean giữa 2 vector và đưa ra quyết định nhận dạng dựa trên k/c nhỏ nhất.

TLTK:
[1] Hands-on lab on Speech Processing-Frequency-domain processing_2021 (phần 1 về spectrogram, nguồn: https://www.csd.uoc.gr/~hy578/2021/Project0_Part2.pdf).
[4]CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_2021 (phần 2 về mô hình của BT tìm kiếm/nhận dạng dựa trên so khớp mẫu).
