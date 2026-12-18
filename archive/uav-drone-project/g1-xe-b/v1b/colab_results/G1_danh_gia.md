# G1 · Đánh giá kết quả sàng lọc lịch sử action (08/12/2026)

Nguồn: `ket_qua_g1.zip`, `g1_screen_act_hist_imple.ipynb` (bundle 85dbcc4e537f85d9, code 370b165b…). Chỉ val_p4, cf, lưới 24 điểm × 20 tập. Sàng lọc 2 seed, **chưa phải xác nhận**.

## 1. Đường ống
Kiểm trước 10/10 (act_hist 6/6, e4_conditions 26/26 đủ 3 sim, mirror_train 3/3, ppo_v12 4/4…). 6 run nominal + 2 oracle-slow đều learned_ok; đánh giá 8 640/8 640 tập; N_H* tính lại khớp bản đã chốt. Lượt đầu dừng do ngưỡng parity (đã sửa, xem CHANGELOG 08/12).
Đối chiếu baseline: nom_h1 (5 policy P1) ở điểm thật-đo = danh định đạt 0,94 trên val_p4, khớp E3 (94,7 % trên test_p3) và E2 (96 % trên test_id) → đánh giá tái lập.

## 2. Kết quả

| Nhánh | Seed | Vùng bay được /24 | thật-đo (d1, τ30) | cf-native d1/τ60 | cf-native d2/τ60 | rmse_c thật-đo |
|---|---|---|---|---|---|---|
| nom_h1 (P1) | 5 | 8,6 (8–9) | 0,94 | 0,08 | 0,00 | 2,6 cm |
| nom_h4 | 2 | 9,0 | 1,00 | 0,12 | 0,00 | 2,8 cm |
| **nom_h8 (N_H\*)** | 2 | **12,5** (12; 13) | 1,00 | 0,75 | 0,00 | 3,5 cm |
| nom_h16 | 2 | 16,5 (16; 17) | 1,00 | 1,00 | 0,60 | **10,9 cm** (không hợp lệ) |
| dr_h1 (P3) | 5 | 11,2 (9–13) | 0,98 | 0,62 | 0,00 | 6,2 cm |
| oracle_slow_h8 | 2 | 17,0 | 0,97 | 0,97 | **0,97** | 7,3 cm |

- **Sàng lọc H1 ĐẠT**: N_H* = 8, vùng +4 điểm ở cả hai seed so với N_H = 1; rmse_c thật-đo tăng 0,4 cm (trong dung sai 1 cm).
- **Liều–đáp ứng đơn điệu**: vùng 8,6 → 9,0 → 12,5 → 16,5 khi N_H 1 → 4 → 8 → 16. Biên bay được dịch dần sang trễ/τ lớn hơn (hình `G1_grid.png`).
- **Đánh đổi độ chính xác**: N_H = 16 phủ rộng nhất nhưng sai số bám ở danh định gấp ≈ 4 lần (10,9 so với 2,6 cm) → bị quy tắc loại.
- **Cổng khả thi act_slow (trễ 2, τ 60 ms) nay đạt**: oracle-slow với N_H = 8 đạt 0,95 và 1,00 trên val_p4; val khi chọn ckpt 30/30 ngay ở 600k (s0) và 800k (s1). Oracle-slow N_H = 1 ở P3 chỉ 0,57–0,63 sau 1M → ngân sách bước **không** giải thích được thất bại cũ; thiếu thông tin trễ giải thích được.

## 3. So với paper

| Nhận định trong tài liệu | Kết quả G1 | Đánh giá |
|---|---|---|
| L2F (Eschmann 2024): trễ motor 5–25 bước gây quan sát không đầy đủ; actor dùng lịch sử action để xử lý | Thêm lịch sử làm vùng bay được rộng ra đơn điệu; oracle ở góc chậm từ 58 % lên ≥ 95 % | **Cùng chiều**. Khác: mình đo trên lưới actuator trong sim, L2F đo bay thật; không so số trực tiếp |
| Luận văn Bologna (Crazyflie 2.1): mô hình trễ rotor + lịch sử action then chốt | Như trên | Cùng chiều |
| Bài bay qua khe hẹp (arXiv 2610.37557): độ dài lịch sử chọn để phủ trễ lớn nhất, N_a = ⌊trễ_max/dt⌋ + 2 | N_H = 4 gần như không giúp; 8 giúp tới khoảng trễ 1 + τ 60 ms; 16 tới trễ 2 + τ 60 ms | Phù hợp: lịch sử phải dài hơn phần "trễ + lọc" (≈ 3τ/dt bước) mới có ích |
| L2F: actor nhận tốc độ motor vì motor là bộ lọc bậc nhất, RPM là trạng thái | Quan sát của mình **chưa có** RPM | Đòn bẩy chưa thử; xe B (brushless, IDSIA) có đo eRPM nên thực tế được |

## 4. Giới hạn
- 2 seed/N_H, chỉ val_p4, chỉ cf. Phải xác nhận ở G3 (5 seed, test_p4 khóa).
- Oracle-slow train 2M bước (ckpt chọn 600k và 1,6M); so với oracle P3 là khác N_H **và** ngân sách, nhưng val ≥ 0,97 đã đạt trước 1M ở cả hai seed.
- Đánh đổi độ chính xác chưa được giải quyết: N_H dài → bám kém hơn ở danh định.

## 5. Đề xuất bước tiếp
1. **G2** (đã có trong kế hoạch): DR theo khoảng đo (trễ 1–2, τ 30–60 ms) với N_H = 8, 2 seed, val_p4.
2. Tùy chọn (khóa trước nếu làm): thêm RPM motor vào quan sát (theo L2F) — có thể cho vùng rộng mà không cần lịch sử dài, tránh đánh đổi độ chính xác của N_H = 16.
3. G3: xác nhận 5 seed trên test_p4 với cấu hình chốt sau G2.

## 6. Đánh giá công tâm trước G2 (bổ sung 08/12 chiều)

**Đứng vững**
- Quy tắc chọn N_H* khóa trước khi chạy; chỉ val_p4; test_p4 chưa mở; N_H* tính lại khớp bản chốt.
- Không phụ thuộc ngưỡng 0,9: vùng của N_H = 8 là 13–14 / 12–13 / 12–13 ở ngưỡng 0,8 / 0,9 / 0,95, còn N_H = 1 (5 seed) tối đa 10 / 9 / 9.
- Không phụ thuộc thước đo vùng: completion trung bình trên cả lưới 0,445 (N_H = 1, 5 seed: 0,41–0,48) → 0,588 (N_H = 8: 0,58; 0,60). Hai seed N_H = 8 nằm ngoài toàn bộ khoảng của 5 seed N_H = 1.

**Còn yếu — phải xử lý ở G2/G3**
1. 2 seed/N_H: hiệu ứng lớn hơn khoảng biến thiên seed, nhưng chưa phải xác nhận.
2. Lời nguyền người thắng: N_H* được chọn trên chính val_p4 nên con số 12,5 lạc quan; số chính thức phải lấy từ test_p4 ở G3.
3. Nhiễu phần mềm: N_H = 1 là policy P1 train 27/11 (Colab lúc đó), N_H 4/8/16 train 07/12. Môi trường bit-trùng (H1), nhưng phiên bản thư viện có thể khác. G3 phải **train lại N_H = 1** cùng lượt.
4. Giải thích thay thế chưa loại: đầu vào dài hơn (25 → 53 chiều) có thể tự nó đổi chuẩn hóa/khả năng mạng. Đối chứng rẻ: N_H = 8 nhưng phần lịch sử luôn là action hover (cùng kích thước, không có thông tin trễ).
5. Đánh đổi chính xác: N_H = 8 bám kém hơn 0,4 cm (≈ 12 %) ở danh định; chỉ đo ở một điểm.
6. Chỉ cf; oracle khác ngân sách bước (đã đạt trước 1M ở cả hai seed).

**Kết luận:** đủ để sang G2 dưới dạng sàng lọc tiếp, với 3 điều kiện: (a) giữ N_H = 8 cố định, không chỉnh lại trên val_p4; (b) G2 thêm nhánh đối chứng "lịch sử hover" (mục 4) để loại giải thích kích thước đầu vào; (c) G3 train lại N_H = 1 cùng lượt với cấu hình chốt, 5 seed, đánh giá trên test_p4.
