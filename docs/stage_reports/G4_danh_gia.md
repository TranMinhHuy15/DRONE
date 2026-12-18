# G4 · Đánh giá kết quả (11/12/2026) [SAU G3b]

Chỉ dùng dữ liệu validation (val_p4, log val); không train, không mở test. 15 actor đã chốt (sha256 khớp). Kiểm trước đạt toàn bộ: test_g4 17/17, ba simulator dựng được.
Đánh giá: 6/6 job đủ 2400/2400 tập, 0 trùng. Probe: 15/15 actor.

## Kết quả theo quy tắc khóa trước

| Kiểm định | Hiệu TB | CI 95 % | Seed dương | p_Holm | Đạt |
|---|---|---|---|---|---|
| M1 R² resid lớp ẩn: h8 − h1 | +0,101 | [+0,083; +0,120] | 5/5 | 0,0017 | ✔ |
| M2 R² resid lớp ẩn: h8 − h8m | +0,134 | [+0,097; +0,166] | 5/5 | 0,0024 | ✔ |
| X1 vùng bay được (PyBullet): h8 − h1 | +5,6 | [+4,8; +6,4] | 5/5 | 0,0008 | ✔ |
| X2 vùng bay được (MuJoCo): h8 − h1 | +5,2 | [+4,0; +6,2] | 5/5 | 0,0014 | ✔ |
| X0 (Crazyflow, val_p4, mô tả) | +5,0 | [+4,0; +5,8] | 5/5 | — | — |

→ **Cơ chế được ủng hộ** (M1 và M2). **Lợi ích lặp lại trên cả 3 engine.** **Engine đồng nhất** (|Δcompletion| ≤ 0,016; Δvùng trong [−0,8; +0,6]). **D1: nom_h8 chưa hội tụ ở 1M** → khuyến nghị G4c.

## Diễn giải

1. **Cơ chế.** Từ lớp ẩn cuối của nom_h8, probe tuyến tính đọc được phần trạng thái motor đang áp mà a(t−1) không mang theo với R² 0,63. Con số này ở nom_h1 là 0,53, ở nom_h8m là 0,49. Đối chứng nom_h8m có cùng kích thước đầu vào nhưng còn thấp hơn nom_h1, nên lợi thế không đến từ việc mạng có nhiều input hơn.
2. **Kiểm thiên lệch thành phần mẫu** (phân tích sau, không nằm trong quy tắc khóa): nom_h8 bay sống ở nhiều ô hơn nên có nhiều mẫu hơn ở các ô có lag. So từng ô riêng trên 18 ô có trễ d ≥ 1, lấy trung vị theo seed:
   - h8 − h1 = +0,08 … +0,14; nom_h8 cao hơn ở 66/90 cặp (seed × ô).
   - h8 − h8m = +0,07 … +0,21; nom_h8 cao hơn ở 73/90 cặp.

   Vậy kết luận không do khác biệt thành phần mẫu. Các ô d = 0 bị loại vì đích gần như hằng, làm R² không ổn định (ví dụ −1,9 và −3,2 ở ô (0,15)).
3. **Vị trí lợi thế trên lưới.** Lợi thế của nom_h8 tập trung ở trễ 1–2 bước với τ ≤ 45 ms; R² lớp ẩn đạt 0,62–0,76, so với nom_h1 0,33–0,52. Ở τ ≥ 60 ms, và ở d = 3 với τ ≥ 45 ms, lợi thế biến mất: R² của nom_h8 bằng hoặc thấp hơn nom_h1. Điều này khớp với giả thuyết cửa sổ 8 bước (80 ms) không phủ hết "bộ nhớ" của motor chậm, và gợi ý độ dài lịch sử cần tăng theo d·Δt + τ. Đây là động lực trực tiếp cho G5. Cần nói thêm một điểm chưa khớp: ở ô (0,80), nom_h8 bay tốt hơn nhưng R² probe lại thấp hơn, nên cơ chế đọc trạng thái motor có thể chưa giải thích hết lợi ích.
4. **Lưu ý về giới hạn của probe.** R² lớp ẩn của nom_h8 (0,63) thấp hơn R² từ chính đầu vào của nó (0,74). Thông tin có trong đầu vào nhưng mạng chỉ giữ lại một phần dưới dạng tuyến tính. Kết luận đúng là "nom_h8 mã hóa trạng thái motor tốt hơn hẳn các đối chứng", không phải "nom_h8 tái tạo đầy đủ trạng thái motor".
5. **Chéo simulator toàn lưới.** Vùng bay được trên cf / mj / pyb lần lượt là:
   - nom_h1: 8,8 / 8,6 / 8,4
   - nom_h8: 13,8 / 13,8 / 14,0

   Hiện tượng là thuộc tính của policy + động học motor, không phải đặc thù của Crazyflow. Lưu ý đây là cùng 5 actor train trên cf được đánh giá lặp ở 3 engine với cùng mô hình motor, không phải 3 lần train độc lập.
6. **Cái giá RMSE.**
   - Không do quy tắc chọn checkpoint: 5/5 actor nom_h8 được chọn ở checkpoint cuối.
   - RMSE của nom_h8 vẫn đang giảm khi dừng (5/5 seed, trung vị −26 % từ 800k đến cuối), nên có khả năng chưa hội tụ. nom_h1 cũng giảm nhưng ít hơn (4/5 seed, −16 %).
   - Policy không bay rụt rè mà giật lệnh nhiều hơn: da_rms +0,20 [+0,18; +0,22], 5/5 seed; act_sat_frac không khác biệt.
   - Hướng kiểm tiếp là G4c.

## Hệ quả cho bài báo
- Có thêm bằng chứng cơ chế (probe) và bằng chứng tổng quát qua engine (toàn lưới). Hai điểm yếu (i) và (iii) của bản phản biện đã được trả lời trên dữ liệu validation.
- Điểm yếu (ii), cái giá RMSE, mới được chẩn đoán chứ chưa được giải quyết. Việc này cần G4c.
- Mọi phân tích G4 là sau G3b và trên validation, phải ghi rõ trong bài là phân tích cơ chế / độ bền, không phải xác nhận trên tập test.

## Bước tiếp
**G4c**: chạy tiếp nom_h1 và nom_h8 (5 seed mỗi nhánh) từ checkpoint 1M lên 2M, theo đúng lịch LR horizon 2M đã khai báo từ G0. Quy tắc sẽ khóa trước, rồi xác nhận một lần trên split mới **test_p6**. Câu hỏi: khoảng cách RMSE thu hẹp được bao nhiêu khi train đủ, và vùng bay được có giữ nguyên không.
