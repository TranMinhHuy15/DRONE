# G5 · Quy luật độ dài lịch sử theo độ chậm motor · xe B (12/12/2026) [SAU G4c]

## Câu hỏi
Lịch sử hành động cần dài bao nhiêu so với độ chậm của motor?
- Cửa sổ lịch sử: W = N_H × 10 ms.
- Trễ hiệu dụng của motor (mô hình bậc nhất có trễ, FOPDT): T_eff = d × 10 ms + τ.

G4 gợi ý rằng lợi thế của N_H = 8 (80 ms) biến mất ở các ô có τ ≥ 60 ms. Nếu điều đó đúng, cửa sổ lịch sử cần dài ra theo T_eff. Đây là ứng viên cho một **quy luật thiết kế**, đóng góp mới mà các bài trước chưa có.

## Thiết kế
| N_H | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| Nguồn | actor G3 | train mới | train mới | actor G3 | train mới | train mới |

- Train mới 20 run (4 giá trị N_H × seed 100–104). Mọi nhánh dùng cấu hình B, **ngân sách cố định 1M** và quy tắc chọn ckpt bằng val như cũ.
- Lý do cố định ngân sách: G4c cho thấy kết luận phụ thuộc vào ngân sách train.
- Đánh giá trên split mới **test_p7** (mã 11), mở đúng một lần: 30 actor × 24 ô × 30 tập trên cf.

## Quy tắc khóa trước (`experiments/stats_g5.py`)
Hai phép kiểm chính, hiệu chỉnh Holm 2 phép:
- **P1, quy luật cửa sổ.**
  - W*(ô) là N_H nhỏ nhất bay được ô đó, tức completion trung bình 5 seed ≥ 0,9.
  - Kiểm định: ρ_Spearman(T_eff, W*) trên các ô có ít nhất một N_H bay được, ρ > 0.
  - CI 95 % và p lấy bằng bootstrap lấy lại seed (10⁴ lần).
  - XÁC NHẬN khi CI > 0 và p_Holm < 0,05.
- **P2, liều–đáp ứng.**
  - Đại lượng: độ dốc của completion trung bình lưới theo log₂ N_H, tức mức completion tăng thêm mỗi lần gấp đôi lịch sử. Đây là thước đo liên tục, không dùng ngưỡng 0,9; đó là bài học từ G4c.
  - XÁC NHẬN khi CI > 0, ≥ 4/5 seed dương và p_Holm < 0,05.

Phần mô tả, không đưa vào Holm:
- vùng bay được theo N_H;
- RMSE theo N_H, tức cái giá độ chính xác;
- tỉ số phủ k = W/T_eff, cho biết lịch sử cần dài gấp mấy lần T_eff;
- bản đồ W* trên lưới.

## Chạy
1. Tải `g5_bundle.zip` lên `MyDrive/uav-drone-project/`. Khóa: zip `e6f1272d85d39413`, code `af2fea4b501ba40a…`.
2. Mở `g5_law.ipynb` bằng tài khoản Pro, chọn runtime **CPU + RAM cao cấp**, bấm **Run all**.
3. Thời gian ước tính khoảng **3 giờ**: train khoảng 2–2,5 giờ (chạy 7 run song song), test_p7 khoảng 35 phút.
4. Nếu bị ngắt: Run all lại. Train chạy tiếp từ checkpoint trên Drive, eval chạy tiếp từ CSV đã lưu.

## Lưu ý trung thực
- Actor h1 và h8 được train bằng code G3. Cổng resume của G4c đã chứng minh code mới cho ra cùng actor và cùng kết quả val.
- 20 run mới train bằng code hiện tại.
- Run nào không đạt learned_ok vẫn được báo cáo nguyên trạng, không loại.
- Bước này được thiết kế sau G4c. Trong bài phải ghi rõ là phân tích bổ sung, xác nhận trên test_p7.
