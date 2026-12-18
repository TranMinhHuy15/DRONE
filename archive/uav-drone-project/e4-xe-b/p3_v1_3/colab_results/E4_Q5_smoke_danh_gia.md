# E4 v1.3 — kết quả chẩn đoán Q5 và smoke P3 (28/11/2026)

Bundle `ab80c96994af28e9`, code `54cedd65…`. Hai phiên Colab chạy song song. Không train P3, không chạm test_p3.

## 1. Smoke P3: mọi cổng đạt
| Cổng | Kết quả |
|---|---|
| Kiểm thử (đủ 3 sim) | dr_e4 7/7, e4_conditions **26/26, skip 0**, eval_identity 6/6, stats_gates 9/9, stats_e4 7/7, drive_io 5/5, select_ckpt 8/8, reference_e4 6/6, ppo_v12 4/4 |
| DR rút thật mỗi episode | 789 episode huấn luyện: trễ 0 / 1 / 2 = 0,319 / 0,336 / 0,345; τ 0–60 ms, TB 30,1 ms. Oracle cố định đúng (2, 60) và (0, 0) |
| Resume | cả 3 run: 2 đoạn, tiếp từ `ckpt_20480`, kết thúc 40 960 bước |
| Nạp checkpoint thật | 3/3 nạp SB3 + VecNormalize đạt; cặp giả (policy.pth giả + .pkl rác) bị từ chối 3/3 |
| Đồng bộ Drive trong lúc train | sau mỗi checkpoint và khi xong; mọi lần OK, 0,1–1 s |
| Chọn checkpoint | oracle trên plant của nó (30 tập); DR trên lưới 5 điểm (150 tập), báo từng điểm |
| `all_gates_pass` | **True** |

learned_ok = False ở cả 3 run là đúng dự kiến (40 960 bước, policy chưa học).

**Ngân sách notebook in ra (6,8 h train, 0,25 h val) KHÔNG dùng được như số cuối:**
- Tốc độ train đo ở đầu quá trình học, khi episode rất ngắn và reset chiếm nhiều thời gian; hai oracle chạy song song (265 bước/s) còn DR chạy một mình (447 bước/s). P1 trên cf đo cả 1M bước: 417–642 bước/s với 2 tiến trình.
- Thời gian val mỗi tập (0,24–0,4 s) là của policy rơi ngay; tập bay đủ 10 s trên cf mất khoảng 1–2 s (Q5: cf 1 170 tập trong khoảng 18 phút).
- Ước lượng hợp lý hơn: **train 15 run ≈ 4–7 h; validation ≈ 1–1,5 h** (4 500 tập DR + 1 800 tập oracle, 2 tiến trình). Sẽ đo lại sau run đầu tiên của chiến dịch.

## 2. Chẩn đoán Q5: tái lập và cơ chế hỏng

**Tái lập:** 3 276 tập Q5 trùng khóa với E1/E2/E2c cũ cho kết quả **giống hệt bit** (completion, số bước, RMSE_pad, RMSE_c, max_err, thời điểm rơi). 234 tập còn lại là Mellinger dưới delay-only/τ-only (mới).

**PPO (15 policy, sim nguồn; test_id / standard):**

| Điều kiện | Hoàn tất | Thời điểm rơi (trung vị, tập rơi) | Lý do kết thúc | ω lớn nhất (trung vị) | Action bão hòa | Δaction RMS |
|---|---|---|---|---|---|---|
| nominal | 95,3 % / 100 % | 1,57 s | 21 lần lật (tilt) | 6,4 / 2,8 rad/s | 17–28 % | 0,21–0,28 |
| act_none | 99,3 % / 100 % | 3,23 s | 3 lần lật | 6,7 / 4,0 | 44–53 % | **1,60–1,78** |
| τ-only | 1,3 % / 10,4 % | 1,34 / 2,64 s | 565 lần lật | 20–21 | 41–42 % | 0,22–0,26 |
| delay-only | 0 % / 0 % | 0,78 / 0,98 s | 583 lần lật | 22 | 50 % | 0,27–0,29 |
| act_slow | 0 % / 0 % | 0,52 / 0,61 s | 584 lần lật | 21 | 47–48 % | 0,23–0,24 |

Đọc (quan sát, cơ chế vẫn là giả thuyết):
- **Actuator chậm → mất ổn định tư thế**, không phải trôi vị trí: gần như mọi lần rơi là lật (nghiêng > 80°), tốc độ góc vọt lên khoảng 20 rad/s, trace cho dao động roll 1,8–3,5 Hz lớn dần trong dưới 1 s. Phù hợp với giả thuyết "trễ pha thêm làm vòng điều khiển tư thế mà policy học được mất ổn định".
- **act_none → action rung ở tần số Nyquist (50 Hz).** Trace hover: thành phần trội của action ở 50 Hz (đổi dấu mỗi bước), Δaction gấp khoảng 7 lần danh định; sai số hover gần như là **lệch tĩnh** (lệch 7,4 cm, dao động chỉ 0,5 cm), **bay cao hơn điểm đặt** khoảng 4,8 cm.
  Giả thuyết: ở danh định, bộ lọc 30 ms làm mượt phần rung này; bỏ lọc thì rung tới thẳng motor, và vì lực đẩy tăng theo bình phương tốc độ quay, rung đối xứng làm lực đẩy trung bình tăng → lệch lên trên. **Chưa kiểm chứng** (cần thử: lọc action ở đầu ra policy, hoặc đo lực đẩy trung bình trong trace).
- Ngay ở danh định, PPO đã cho 17–28 % thành phần action ở biên — policy dùng điều khiển gần kiểu bật/tắt.

**Mellinger (mới: delay-only, τ-only):** test_id hoàn tất: nominal 100 %, τ-only 98,9 %, delay-only 95,6 %, act_slow 44,4 %, act_none 22,2 % (rơi chủ yếu do lệch > 1 m, không lật; cũng rung 50 Hz khi bỏ lọc). Mellinger chịu được từng thành phần riêng lẻ nhưng không chịu được cả hai cùng lúc; PPO không chịu được thành phần nào.

## 3. Sửa nhỏ phát hiện khi kiểm
- `stats_e4`: E1 báo "OK" với 0 cặp chéo sim khi dữ liệu chỉ có sim nguồn (Q5) → nay báo NO_DATA. Không ảnh hưởng số liệu nào đã báo.
- Ghi chú hiển thị: dòng "resume từ…" bị in lặp lại trong log tiến độ (chỉ là hiển thị).

## 4. Đánh giá so với kế hoạch
Đúng như thiết kế v1.3: DR rút đúng phân phối, đi vào actuator, oracle cố định đúng, resume và nạp thật đều đạt, đồng bộ Drive theo checkpoint chạy, lưới validation DR hoạt động, test_p3 chưa bị mở. **Có thể mở chiến dịch 15 run P3.** Chỉ cần sửa ngân sách như mục 1 và xác nhận ma trận E3 (protocol v1.3 §6) trước khi mở test_p3.
