# E4 · P0 (protocol v1.1) — kết quả Colab 27/11 và chẩn đoán

## Tóm tắt
- T: test mới đạt hết (reference_e4 6/6, select_ckpt 8/8, điều kiện cơ chế 42/42 trên pyb PYB/DYN, mj MJC/DYN, cf; cổng bắt lỗi đạt ở mọi engine).
- F: L2 đạt quy tắc trên cả 3 sim (cả L2×0,8) → **mức chung L2**. Số liệu pyb trùng sandbox (tái lập được).
- S: smoke train + chọn checkpoint (SB3) chạy được trên cả 3 sim.
- PROBE (cf, seed 100, 2M bước, 424 bước/s): checkpoint tốt nhất theo val là 200k với completion 0,933 < 0,95 → **quy tắc §5.3: STOP**. Theo protocol, **không chạy P1**.

## Validation từng checkpoint (30 tập val, cf, plant danh định)
| Bước | Completion | RMSE_pad | orbit (5) | seg7 (13) | sines (12) |
|---|---|---|---|---|---|
| 200k | 0,933 | 17,8 cm | 1,0 | 1,00 | 0,83 |
| 400k | 0,800 | 21,6 | 0,8 | 1,00 | 0,58 |
| 600k | 0,833 | 17,1 | 1,0 | 1,00 | 0,58 |
| 800k | 0,667 | 32,7 | 0,8 | 1,00 | 0,25 |
| 1M | 0,633 | 35,2 | 0,8 | 0,92 | 0,25 |
| 1,4M | 0,467 | 52,0 | 0,8 | 0,77 | 0,00 |
| 2M | 0,533 | 45,6 | 0,8 | 0,92 | 0,00 |

Policy **xấu đi khi train thêm**; thất bại tập trung ở họ sines.

## Chẩn đoán (bằng chứng từ log, không phải kết luận cuối)
1. **Cập nhật PPO quá mạnh — bằng chứng mạnh nhất.** Từ `logs/seg000/progress.csv` của run thăm dò:

| Bước | std action | approx_kl | clip_fraction | tỉ lệ rơi lúc train |
|---|---|---|---|---|
| 0–200k | 0,68 | 0,017 | 0,16 | 0,80 (đang học) |
| 200–400k | 0,36 | 0,032 | 0,26 | 0,13 |
| 600–800k | 0,12 | 0,14 | 0,51 | 0,21 |
| 1,0–1,2M | 0,064 | 0,35 | 0,65 | 0,35 |
| 1,8–2,0M | 0,042 | 0,65–1,12 | 0,73 | 0,41 |

   - std của policy co rất nhanh; KL mỗi lần cập nhật tăng gấp ~50 lần mức thường gặp (≈ 0,01–0,02); hơn 70 % mẫu bị clip.
   - Tỉ lệ rơi **lúc train, trên chính phân phối train**, tăng từ 13 % lên 41 % → không phải do quỹ đạo val khác train.
   - **Pilot v2 cũng có cùng dấu hiệu** (cả 3 sim: std 0,50 → 0,05; KL 0,02 → 0,07–0,14; clip 0,21 → 0,44–0,54). Phân phối pilot hẹp nên chỉ pyb lộ suy giảm. → Đây là vấn đề của **cấu hình PPO dùng chung**, không riêng E4.
   - Nguyên nhân hợp lý: 4 env × 256 bước = 1 024 mẫu mỗi lần cập nhật, batch 64, 10 epoch → 160 bước gradient trên 1 024 mẫu, lr cố định 3e-4, không giới hạn KL.
2. **Họ sines là phần khó nhất của L2.** Mellinger cũng sai số lớn nhất ở sines (p95 sai số lớn nhất 0,41 m, so với 0,13 orbit và 0,17 seg7), dù vẫn hoàn tất 100 %. Sines ở L2 chạm giới hạn v/a/j liên tục suốt tập (không có đoạn nghỉ như seg7). Đây là đặc điểm thiết kế, không phải lỗi; ảnh hưởng của nó tới việc học **chưa xác định** tách khỏi (1).
3. Tốc độ train đo được: **424 bước/s** (cf, 1 tiến trình), thấp hơn 548 giả định → ngân sách cần cập nhật (×1,29 cho cf).

## Theo protocol
STOP là kết quả đúng của quy tắc chốt trước. Không chạy 15 policy. Bước tiếp theo là sửa thiết kế (protocol v1.2), đánh dấu `[SAU P0]`, rồi chạy lại run thăm dò.
