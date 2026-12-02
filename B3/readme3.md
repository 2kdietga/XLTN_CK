Bài 3: Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ MFCC và mô hình Markov ẩn
(trọng số điểm: 20%)

BT3 là phần mở rộng của BT2 nhằm cải thiện độ chính xác nhận dạng với mô tả các phần Input, Output và Yêu cầu tương tự như BT2. Điểm khác biệt ở chỗ thuật toán phân cụm K-mean được thay bằng mô hình Markov ẩn để học đặc trưng MFCC của mỗi nguyên âm. Do đó các mô tả được cập nhật như sau:

Input:
Tín hiệu tiếng nói (chứa 01 nguyên âm và 2 khoảng lặng) trong tập kiểm thử (gồm 21 người, 105 file test).

Output:
Kết quả nhận dạng (dự đoán) nhãn nguyên âm của mỗi file test (/a/, …,/u/), Đúng/Sai (dựa vào nhãn tên file).
Kết quả độ chính xác nhận dạng tổng hợp (%) theo các siêu tham số sau (trình bày ở bước lựa chọn mô hình dùng Validation set hoặc k-fold Cross-Validation): + N_MFCC: là số chiều của vector đặc trưng MFCC, chọn 13, 26, hay 39; 2 trường hợp sau là có dùng thêm đặc trưng động bậc 1 và bậc 2. + nStates: là số trạng thái của một HMM, chọn 3, 4, 5. + nMixes: là số phân phối Gauss dùng để biểu diễn hàm mật độ xác suất output của mỗi trạng thái, chọn 1, 2, 3.
Ma trận nhầm lẫn (confusion matrix) của mô hình tối ưu được lựa chọn: ma trận này thống kê số lần nhận dạng đúng/sai của mỗi cặp nguyên âm (có highlight nguyên âm đc nhận dạng đúng và bị nhận dạng sai nhiều nhất).

Dữ liệu sử dụng để thiết lập và hiệu chỉnh các thông số của thuật toán:
tín hiệu tiếng nói (mỗi tín hiệu chứa 01 nguyên âm ở giữa và 2 khoảng lặng ở 2 đầu) của tập huấn luyện (thư mục NguyenAmHuanLuyen-16k gồm 21 người, 105 file huấn luyện).

Yêu cầu:
Cài đặt BT nhận dạng theo mô hình tương tự như BT tìm kiếm âm thanh (trong TLTK [4]) gồm 3 thuật toán sau:
NHÓM SV được sử dụng lại mã nguồn Python đã cung cấp trên slide học phần.
NHÓM SV xuất ra sự biến thiên của hàm mục tiêu (log-likelihood function) của thuật toán huấn luyện (EM algorithm) qua các vòng lặp để thấy rõ sự hội tụ của quá trình huấn luyện HMM của mỗi nguyên âm.
Lập bảng báo cáo kết quả độ chính xác nhận dạng tổng hợp (%) theo bộ siêu tham số {N_MFCC, nStates, nMixes} để lựa chọn mô hình. Chú ý: Vì tập huấn luyện có kích thước nhỏ nên cần huấn luyện lại (re-train) mô hình tối ưu dùng toàn bộ tập huấn luyện.
Xuất ma trận nhầm lẫn và độ chính xác nhận dạng tổng hợp (%) của mô hình tối ưu khi kiểm thử với tập test.
TLTK:
[3] Lê Vũ Công Hòa et al.,“Xây Dựng Mô-đun Điều Khiển Bằng Giọng Nói Trong Ứng Dụng Đọc Báo Điện Tử Cho Người Khiếm Thị”, CITA, 2017.
