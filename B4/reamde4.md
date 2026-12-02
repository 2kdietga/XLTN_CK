Bài 4: Nhận dạng tiếng nói rời rạc không phụ thuộc người nói dùng đặc trưng phổ MFCC và mô hình Markov ẩn
(trọng số điểm: 30%)

BT4 là phần mở rộng của BT3 nhằm thử nghiệm nhận dạng với mô tả các phần Input, Output và Yêu cầu tương tự như BT3. Điểm khác biệt ở chỗ các nguyên âm được thay bằng các từ đơn (rời rạc). Do đó các mô tả được cập nhật như sau:

Input:
Tập huấn luyện gồm 20 speakers có mã A đến T (mỗi speaker thu âm 52 từ, mỗi từ kẹp giữa 2 khoảng lặng) kèm theo nhãn trong file “TextLabels”. Link: https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing
Tập kiểm thử: cấu trúc giống tập huấn luyện (GV cung cấp đầu buổi thi để SV chạy test và báo cáo kết quả tại chỗ).

Output:
Kết quả nhận dạng (dự đoán) nhãn của mỗi file test (dựa vào nhãn tên file).
Kết quả độ chính xác nhận dạng tổng hợp (%) theo các siêu tham số sau (trình bày ở bước lựa chọn mô hình dùng Validation set hoặc k-fold Cross-Validation): + N_MFCC: là số chiều của vector đặc trưng MFCC, chọn cố định 39; + nStates: là số trạng thái của một HMM biểu diễn 1 từ, chọn số trạng thái thay đổi trong dải nào đó (thường thì nStates tỉ lệ thuận với số âm vị của từ). + nMixes: là số phân phối Gauss dùng để biểu diễn hàm mật độ xác suất output của mỗi trạng thái, thử 1 đến 3.
Ma trận nhầm lẫn (confusion matrix) của mô hình tối ưu được lựa chọn: ma trận này thống kê số lần nhận dạng đúng/sai của mỗi cặp từ.

SV sử dụng tập huấn luyện để thiết lập và hiệu chỉnh các siêu tham số của thuật toán/mô hình và báo cáo.

Yêu cầu: tương tự như BT3.

TLTK:
[3] Lê Vũ Công Hòa et al.,“Xây Dựng Mô-đun Điều Khiển Bằng Giọng Nói Trong Ứng Dụng Đọc Báo Điện Tử Cho Người Khiếm Thị”, CITA, 2017.
