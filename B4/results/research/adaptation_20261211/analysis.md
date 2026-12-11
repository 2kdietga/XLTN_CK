# Phân tích B4: CV tách speaker

Phạm vi: 1.040 file train, 20 speaker × 52 từ. Mỗi fold: 832 file train, 208 file validation. Không dùng tập test của giảng viên. Điểm dưới đây là điểm CV dùng để lựa chọn cấu hình, không phải ước lượng trên một tập test mới.

## Bằng chứng đã xác nhận

- Baseline tied, 3 state, 2 mix: 748/1040 = 71,92%.
- Warp augmentation: 786/1040 = 75,58%; các fold: 82,69 / 58,65 / 75,96 / 75,48 / 85,10%.
- Co covariance về đường chéo (0,2): 772/1040 = 74,23%; đủ 5 fold, tối đa 30 vòng EM.
- Co covariance về covariance gộp từ residual của các từ/state train (0,5): 770/1040 = 74,04%.
- Tách hai nhánh HMM theo profile speaker train: 703/1040 = 67,60%; không khuyến nghị.

## Fold 2 yếu ở đâu?

- Với warp augmentation: D đúng 48/52; I 9/52; N 33/52; S 32/52. Fold 2 không yếu đồng đều ở cả bốn speaker.
- Speaker I: 19/52 file bị nhận thành Thổ địa; 6 file bị nhận thành Đúng. Đây là các nhãn hút nhiều lỗi; chưa đủ bằng chứng kết luận nguyên nhân là sai nhãn hoặc cắt mất âm.
- Dù loại I khỏi phép thống kê thì 19 speaker còn lại chỉ đạt 78,64%. Vì vậy không thể giải quyết toàn bộ vấn đề bằng xử lý riêng I. Không loại I khỏi CV.
- Nhóm có F0 trung vị ước lượng >180 Hz đạt 478/520 = 91,92%; nhóm còn lại đạt 308/520 = 59,23%. F0 được ước lượng bằng YIN trong vùng Silero, bỏ frame năng lượng thấp. Đây là phân tích tương quan, không phải nhãn giới tính và không được dùng để chia lại fold.
- Các đường phổ trung bình cho thấy khác biệt giữa speaker cả ở hình dạng phổ, không chỉ cao độ. Không thể từ đồ thị này tách riêng ảnh hưởng giọng nói và microphone.

## Những hướng không nên bật hàng loạt

- C0, CMN đầy đủ, pre-emphasis: không cải thiện baseline trong các lần chạy đã lưu.
- CMN một nửa và CMVN: tăng ít khi chạy đơn lẻ; CMVN có lỗi khác với mô hình raw nên vẫn có giá trị khi đánh giá tổ hợp.
- VTLN tự chọn bằng GMM trung tính: giảm xuống 68,75%.
- Forward và Viterbi: cùng dự đoán ở baseline đã đo. Điều này không chứng minh hai thuật toán luôn tương đương.

## Diễn giải thuật toán

Với tied, mỗi state vẫn có một ma trận covariance 39×39 riêng (780 phần tử độc lập), không phải toàn bộ 52 từ chia sẻ cùng một covariance. Mỗi từ chỉ có 16 bản ghi train/fold. Các frame cạnh nhau tương quan nên số quan sát hiệu dụng thấp hơn số frame. Co covariance giúp tổng quát hóa nhưng chưa đủ để đạt 80%.

Hướng shrinkage có cơ sở trong nghiên cứu GMM-HMM ít dữ liệu: https://www.isca-archive.org/interspeech_2008/bell08_interspeech.pdf . Mã ở đây dùng hệ số cố định, không triển khai bộ ước lượng hệ số tối ưu của bài báo.

## Tệp đối chiếu

- summary.csv: kết quả mỗi thí nghiệm hoàn tất.
- <experiment>/oof_predictions.csv: dự đoán và toàn bộ điểm số từng nhãn.
- speaker_error_analysis.csv: điểm theo speaker, fold và F0 ước lượng.
- speaker_diagnostics.png, spectral_audit.png: đồ thị phân tích.

## Cải tiến đã đóng gói: ensemble GMM-HMM

Ba thành phần: warp_augmentation (75,58%), pooled_states5 (75,00%), warp_cmvn (73,94%). Các thành phần đều hoàn tất 5 fold; mỗi fold cùng 832 file train và 208 file validation, seed 42, tối đa 30 EM. Mỗi HMM vẫn nhận vector 39 chiều.

Với mỗi file và từng mô hình, chuẩn hóa 52 điểm nhãn bằng trung bình/độ lệch chuẩn của chính 52 điểm đó; lấy trung bình ba vector, chọn nhãn lớn nhất. Không dùng nhãn thật để chuẩn hóa, không fit scaler trên validation, không chọn mô hình riêng theo speaker.

Kết quả đã xác minh qua CLI: 836/1040 = **80,38% CV**, độ lệch chuẩn giữa fold 8,10 điểm phần trăm. Fold 1–5: **83,65 / 65,87 / 79,33 / 82,69 / 90,38%**. Tăng 50 file đúng (+4,81 điểm phần trăm) so với mô hình đơn tốt nhất.

Đây là chấm lại và kết hợp điểm OOF từ những mô hình đã huấn luyện đầy đủ, không phải một lượt train lại ensemble mới từ đầu. Đã kiểm tra đường dẫn, nhãn, speaker, fold, cấu hình và sự nhất quán điểm số/dự đoán/metrics trước khi kết hợp; mã băm nguồn nằm trong oof_provenance.json. Không có fingerprint audio từ các lượt cũ nên nếu audio đã thay đổi phải chạy CV mới.

Tổ hợp được chọn sau khi so sánh nhiều tổ hợp trên chính CV này (gồm các cách tổng hợp điểm raw, z-score, MAD); do đó 80,38% là điểm **lựa chọn cấu hình**, không phải ước lượng không thiên lệch của hệ thống đã chốt. Không thể bảo đảm đạt 80% với seed khác hoặc tập test của thầy. Không đổi fold, bỏ speaker I, hay dùng test của thầy để đạt mốc này.

Cải thiện không đến từ việc bật mọi tiền xử lý: CMVN đơn lẻ không tốt nhưng bổ sung lỗi khác cho mô hình raw. Covariance gộp 5 state giúp biểu diễn thời gian và giảm dao động ước lượng covariance. Ensemble vẫn không khắc phục hết khoảng cách giữa các speaker; fold 2 còn 65,87%.

## Kiểm chứng phần mềm và chi phí

- Unit tests kiểm tra co covariance, tính xác định khi bỏ KMeans thừa, ensemble khớp các mô hình huấn luyện riêng, chuẩn hóa độc lập từng file, lưu/nạp và Viterbi.
- Smoke test âm thanh thật: 12 file train và 4 file khác speaker, 2 từ, 2 vòng EM. Đặc trưng từng view khớp chính xác pipeline đơn; lưu/nạp joblib, confusion matrix, Viterbi đều chạy. Đây không phải phép đo accuracy 1040 file.
- Bỏ các KMeans có kết quả bị hmmlearn bỏ đi khi B4 đã tự khởi tạo. Kiểm tra đối chiếu tham số và điểm số khớp; chưa benchmark tốc độ toàn bộ ensemble sau tối ưu.
- Ensemble cần train ba mô hình và chấm ba lần; không nhanh hơn mô hình đơn. Lệnh --reuse-oof chỉ nhanh nhờ dùng lại các điểm số đã tính.
- Dừng lượt warp_states5 chưa hoàn tất sau khi đã có ensemble đạt mục tiêu; chỉ quan sát được fold 1 = 82,21%. Không đưa nó vào xếp hạng full-CV hay ensemble.
