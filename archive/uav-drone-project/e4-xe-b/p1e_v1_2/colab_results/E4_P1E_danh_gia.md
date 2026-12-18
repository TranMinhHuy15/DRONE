# E4 · P1 + E1 + E2 — đánh giá kết quả (28/11)

Nguồn: `ket_qua_e4_p1e.zip` (Colab, bundle 226a6b19, code 86e56e33). Thống kê tính lại sau khi sửa lỗi mốc val: `STATS2/`.
Đơn vị thống kê = seed huấn luyện (5 seed/nguồn; gộp 3 nguồn = 15 đơn vị). CI = bootstrap 95 % theo seed.

## 0. Một lỗi pipeline (đã sửa phần tính toán; cần chạy bổ sung E2b/E2c)
- E2 chỉ chạy 7 điều kiện nhiễu; mốc danh định lấy từ E1, mà E1 không có nhóm **val** → xếp hạng TOP (chỉ dùng val) rỗng → notebook in "không cơ chế nào nhạy" và **bỏ qua E2b**. Kết luận đó **sai do lỗi**, không phải kết quả.
- Sửa: lấy val danh định từ đánh giá của `select_ckpt` (đúng policy đã chọn, cùng hàm, cùng seed). Kiểm: chạy lại bằng `eval_e4` cho pyb s0, s3 → lệch ≤ 1e-15 (tái lập cả giữa Colab và sandbox).
- Theo quy tắc §4.4: **TOP = act_slow, act_none** → cần chạy E2b và E2c (notebook bổ sung, ≈ 1 h, không train).
- **Cảnh báo về TOP2.** Val danh định là val đã dùng để chọn checkpoint → lạc quan → mọi Δ trên val bị đẩy lên. Thứ hạng giữa các cơ chế không đổi, nhưng điều kiện "CI dưới > 0" dễ đạt hơn. act_none: val +3,7 cm, nhưng **test_id −0,6 [−2,2; +1,0] cm**, và tỉ lệ rơi **giảm** 4 %. → act_none là TOP2 có thể là hệ quả của thiết kế này. Cần partner quyết định trước P3 (xem §6).

## 1. Huấn luyện: đạt

| | Kết quả |
|---|---|
| Ngưỡng học (≥ 29/30 val) | **15/15** |
| Checkpoint chọn | 9/15 run chọn ở 1M; 6 run chọn sớm hơn (400k–800k) |
| Val theo bước (trung bình 15 run) | 200k: 0,87 → 600k: **0,99** → 1M: 0,98; RMSE trên tập hoàn tất 14,8 → 3,6 → 2,2 cm |
| Suy giảm cuối train | nhẹ: 6/15 run có checkpoint cuối < 30/30 (thấp nhất 0,90); không còn sụp như v1.1 |
| Tốc độ (2 tiến trình) | pyb 308–322; mj 264–271; cf 417–642 bước/s |

Hiện tượng "chính xác hơn nhưng giòn hơn ở sines" của P0b lặp lại ở mức nhẹ: sines 0,98 (600k) → 0,96 (1M).

## 2. E1 — chuyển giữa 3 simulator (cấu hình matched)

**test_id, RMSE_pad (cm), trung bình 5 seed [CI 95 %]**

| nguồn \ đích | pyb | mj | cf |
|---|---|---|---|
| pyb | 7,67 [5,01; 10,33] | 7,96 [5,01; 11,10] | 7,88 [5,05; 10,72] |
| mj | 6,65 [5,24; 9,00] | 7,11 [4,29; 10,53] | 7,32 [4,24; 11,01] |
| cf | 5,64 [4,08; 7,24] | 6,56 [4,47; 8,54] | 6,23 [4,50; 7,94] |

- **Gap chuyển sim G = đích − nguồn:** từ −0,59 tới +0,33 cm; CI chứa 0 ở 5/6 cặp (cf → pyb: −0,59 [−1,37; −0,03]). Hoàn tất test_id 0,95–0,97 ở mọi ô.
- **Đối chứng engine (DYN − engine chính, cùng sim):** −0,55 tới +0,71 cm trên test_id; ≤ 0,02 cm trên standard.
- **Đọc đúng:** khi tham số vật lý được khớp, khác biệt engine/simulator nhỏ hơn rất nhiều so với khác biệt cơ chế ở §4 (lớn nhất ≈ 0,7 cm so với 2–97 cm). Phần lớn biến thiên trong bảng là **giữa các seed** (CI rộng 5–6 cm), không phải giữa các sim.
- test_id hoàn tất 0,95 dù val 1,00: tập val đã dùng để chọn checkpoint nên lạc quan; thất bại test_id tập trung ở sines (hoàn tất 0,90 so với seg7 1,00, orbit 0,99).

## 3. E1 — quỹ đạo khác (nguồn → đích gần như giống nhau; số liệu gộp)

| Nhóm | PPO hoàn tất | PPO RMSE_pad | Mellinger hoàn tất | Mellinger RMSE_pad |
|---|---|---|---|---|
| standard (hover/circle/fig8) | 1,00 | 0,9–1,1 cm | 1,00 | 2,1–2,2 cm |
| struct_holdout (helix/liss3) | 1,00 | 1,2–1,4 cm | 1,00 | 3,4–3,5 cm |
| ood_mag (vượt giới hạn L2) | **0,21–0,36** | 54–65 cm | 1,00 | 12 cm |
| dev (step pilot) | **0,00** (cf, mj); 0,33–0,40 (pyb) | 56–92 cm | 1,00 | 3,0 cm |

- Trong miền train và cấu trúc giữ riêng: PPO chính xác hơn Mellinger khoảng 2–3 lần.
- Ngoài miền độ lớn: PPO hỏng nặng, Mellinger không. Mở rộng train lên L2 **không** giải quyết step (jerk 144 > 40 của L2): đúng như thiết kế (step vẫn ngoài L2), nhưng xác nhận PPO không ngoại suy được độ lớn.

## 4. E2 — độ nhạy cơ chế (trên sim nguồn; Δ = nhiễu − danh định, ghép cặp theo seed; 15 đơn vị)

| Cơ chế | Δ RMSE_pad test_id (cm) [CI] | Δ tỉ lệ rơi test_id | p Holm | Mellinger hoàn tất test_id |
|---|---|---|---|---|
| **act_slow** (trễ 20 ms, τ 60 ms) | **+93,0 [+91,4; +94,5]** | **+0,95** | 3e-21 | 0,37–0,53 |
| act_none (không trễ/lọc) | −0,6 [−2,2; +1,0] | −0,04 | 0,48 | **0,20–0,23** |
| drag_off | +3,4 [+2,3; +4,5] | +0,04 | 2e-4 | 1,00 |
| J_only (cf21b) | +3,1 [+1,5; +5,1] | +0,04 | 0,02 | 1,00 |
| kM_only (cf21b, ×3) | +2,6 [+0,5; +4,7] | +0,04 | 0,11 | 1,00 |
| sens_cf21b (J + kM) | +2,0 [+0,2; +3,7] | +0,03 | 0,11 | 1,00 |
| drag_x2 | **−2,0 [−2,9; −1,2]** | −0,02 | 0,003 | 1,00 |

- **Động học actuator áp đảo:** actuator chậm hơn làm PPO rơi 95 %, lớn hơn mọi cơ chế khác khoảng 30 lần.
- **Bất đối xứng:** actuator nhanh hơn (act_none) không hại PPO, nhưng làm Mellinger rơi gần hết. Điều này khớp với phát hiện trước đó: gain firmware cần độ trễ của motor.
- **Drag có hướng:** bỏ drag thì xấu đi, nhân đôi drag thì **tốt lên**. Một khả năng là policy hơi thiếu giảm chấn nên được lợi khi drag tăng thêm giảm chấn. Nguyên nhân **chưa xác định**.
- **Tương tác J và kM là dưới cộng:** I = Δ_S − (Δ_J + Δ_K) = −3,7 [−6,5; −1,2] cm trên test_id. Tác động tổ hợp nhỏ hơn tổng các tác động riêng.
- Mellinger hầu như không nhạy với drag, J, kM. PPO nhạy nhẹ (2–3 cm).

## 5. So với tài liệu (nhất quán, không phải xác nhận)
- **Actuator quan trọng nhất ở điều khiển cấp motor:** cùng chiều với Learning to Fly in Seconds (bỏ mô hình trễ rotor → 0/10 lần bay thật). Khác SimpleFlight, nơi T_m ít nhạy, nhưng SimpleFlight dùng CTBR có vòng điều khiển trong. Kết quả của mình ủng hộ giả thuyết "mức trừu tượng của action điều tiết độ nhạy với actuator"; **chưa kiểm** vì E4 chỉ dùng cmd.
- **Khác biệt engine nhỏ khi tham số khớp:** bổ sung định lượng cho nhận định "công thức giống pybullet" của MuJoCo-Drones-Gym (paper không có so sánh định lượng). Gap thường được báo giữa các simulator có lẽ đến từ tham số và mô hình actuator mặc định, không từ engine. Đây là **giả thuyết**, cần kiểm bằng cấu hình native.
- **PPO chính xác hơn trong miền, Mellinger bền hơn ngoài miền:** phù hợp với phân tích "Leveling the Playing Field". Baseline của mình dùng gain firmware chưa tune, nên không kết luận RL tốt hơn.
- **Miền nhiễu actuator:** act_slow (τ 60 ms) vượt cận trên 50 ms của dải DR trong MuJoCo-Drones-Gym; act_none nằm ngoài cận dưới. Mới có 2 mức nên **chưa có đường liều–đáp ứng**.

## 6. Giới hạn và việc tiếp theo
1. **Chạy notebook bổ sung** (E2b + E2c theo đúng quy tắc §4.4, khoảng 1 giờ, không train).
2. **Partner quyết định trước P3:**
   - TOP2 = act_none có thể do val bị lạc quan; test_id không thấy hiệu ứng.
   - Gợi ý: P3 chỉ làm TOP1 (act_slow), hoặc giữ đúng quy tắc và báo cáo kèm cảnh báo.
   - Không chọn lại bằng test_id.
3. Đề xuất (chưa khóa): **đường liều–đáp ứng actuator.** Thêm mức trễ/τ giữa danh định và act_slow (ví dụ τ 40 ms, trễ 1 → 2 mẫu) để biết ngưỡng gây hỏng. E2c tách trễ và lọc là bước đầu.
4. **Matched có nghĩa vật lý đã được khớp.** Câu hỏi "chuyển sim với cấu hình native" chưa được kiểm. Kết luận về engine chỉ áp cho matched.
5. **Phạm vi:** 1 khung xe, trạng thái hoàn hảo, action cấp motor, 5 seed.
