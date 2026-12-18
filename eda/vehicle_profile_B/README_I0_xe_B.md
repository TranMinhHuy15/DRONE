# I0 — Xe B (Crazyflie 2.1 Brushless, IDSIA): gói review v0

Ngày: 2026-11-25. Trạng thái: chuẩn bị, chưa sửa plant, chưa chạy sim.

> **Cập nhật v1 (25/11, sau review):** split 9 fit / 3 val / 3 test đã đưa vào `drone-xsim-v5` (loader, manifest, G2); ghép main ↔ raw sửa và tách offset trạng thái / độ dịch RPM; KB IDSIA chạy lại (`knowledge-base\v5`). Thống kê actuator ở mục 4 nay tính trên **9 chuyến fit**; val/test chỉ báo. Script cũ trong `scripts\` hardcode đường dẫn, đã được thay bằng `drone-xsim-v5\experiments\i0_b_data_checks.py` và `tests\test_idsia_loader.py`; kết quả mới ở `data_checks_v5\`.
Phạm vi: bốn đầu ra để review — hồ sơ B, mapping main–raw, giới hạn actuator, thiết kế hai đường input.
v0 tính trên 12 chuyến train gốc; v1 (mục 3–4) tính lại trên 9 chuyến **fit**. Melon chỉ dùng để kiểm mapping, không dùng chọn tham số.

## 1. Kiểm lại năm điểm phản biện

| # | Phản biện | Kết quả tự kiểm | Kết luận |
|---|---|---|---|
| 1 | Raw dev có lệnh motor và Vbat | Đúng. 16 CSV, có `m1..4_thrust` (0,1526–1,0), `m1..4_erpm`, `Vbat`. SHA-256 khớp `manifest.json` | Bỏ hai câu "N/A" cũ. Vbat train 3,26–4,07 V |
| 2 | Mô-men lệch ~3× | Đúng: 2,17e-4 (IDSIA paper) so với 6,59e-4 N·m (cf21B) ở 16k RPM. Code IDSIA còn thấp hơn 10× | Chỉ lực đẩy là khớp (≤4,2%) |
| 3 | Chưa chốt trần 0,2 N | Đúng: 0,348% mẫu rotor train vượt 0,2 N theo kF; max 24.166 RPM (lọc), 24.450 (raw) | Trần 0,2 N bị loại cho replay |
| 4 | NanoBench: 87 khác nhau + 20 bản sao, đã có cờ | Đúng: manifest E1 `is_dup` 20/107, `use_dynamics` 85/107 | Việc còn lại là kiểm các phân tích có dùng cờ |
| 5 | ω̇≡0 không có nghĩa mọi số công bố không bị ảnh hưởng | Đồng ý: ước lượng kM (Eq. 22) dùng J | Giữ baseline upstream để tái lập; plant riêng có động lực đầy đủ |

## 2. Phát hiện mới

**2a. Loader v4 ghép sai một chuyến.** `xsim_data/idsia.py` giới hạn offset ≤ 900 mẫu (`_offset(maxo=900)`), nên main `square_run1` bị ghép với raw `square_run5`. Kiểm bằng tín hiệu motor (vị trí không phân biệt được vì các lần square cùng quỹ đạo tham chiếu):

| main | raw đúng (offset, corr motor) | ứng viên tốt nhì |
|---|---|---|
| square_run1 | raw run1 (4903, **0,998**) | run2 (0,920); run5 chỉ 0,908 |
| square_run2..4 | raw run2..4 (≈240–247, 0,996–0,999) | ≤ 0,958 |

Hệ quả: trong trace v4, `rotor_cmd`, `vbat`, `pos_sp` của square_run1 lấy nhầm chuyến; mọi tổng hợp KB v4 dùng lệnh/Vbat có square_run1 cần chạy lại. Raw `square_run5` là chuyến không có trong main → dùng được cho actuator (phía train).

**2b. Dấu yaw trong code IDSIA ngược với dữ liệu.** Hồi quy ω̇z theo (Ω1²+Ω3²−Ω2²−Ω4²) trên train cho hệ số **âm** (−3,2e-6, R² 0,29), khớp Eq. 5 và mixing của Crazyflow; `models.py` dùng dấu ngược nhưng bị che vì ω̇≡0. Hồ sơ dùng [−1, +1, −1, +1].

**2c. Cặp J/kM.** Cặp paper (Jz 3,2347e-5, kM 7,73e-11) và cặp code (3,2347e-6, 7,74e-12) cho **cùng kM/Jz = 2,39e-6**. Mâu thuẫn 10× là co cùng tỉ lệ; chỉ khác ở số hạng con quay ω×Jω. Cặp cf21B cho kM/Jz ≈ 4,6e-6 (≈2×). Hồi quy tĩnh trên train không phân xử được (R² 0,12–0,29; hệ số roll/pitch thấp hơn dự đoán 5–11×, nghi do lọc, trễ và closed-loop) → phân xử phải qua replay động lực (bước 6), không qua hồi quy tĩnh.

**2d. eRPM.** main `m*_rads` = raw eRPM/6 đúng tỉ số 6,000 ở mọi chuyến. Raw có glitch eRPM (tới 6e6) ở 0,05–0,13% mẫu → mask. Lệch thời gian eRPM raw so với main 0 đến −3 mẫu (IDSIA §5.1 có dịch motor theo gia tốc) → đường RPM đo phải dùng **main**, không dùng eRPM raw.

## 3. Mapping main–raw

File `idsia_main_raw_map.csv`: 15 chuyến main ↔ raw, offset, corr vị trí (≥ 0,9999), RMSE vị trí (≤ 2,4 cm), tỉ số eRPM/RPM, % glitch, lag, miền Vbat, % lệnh bão hòa, RPM max, hash.
Split đã chốt và triển khai (`SPLIT_VERSION = v5-2026-11-25`): **fit** = chirp/random/square run1–3 (9 chuyến) + raw square_run5 (chỉ actuator); **val** = chirp_run4, random_run4, square_run4; **test** = melon 1–3, chỉ đánh giá cuối sau khi khóa mô hình. k_F = 3,72e-8 là fit của IDSIA, giữ làm tham chiếu, không gọi là fit của dự án trên 9 chuyến.

Thời gian (v1): `raw_state_offset` theo khớp x, y, z; `rpm_shift_samples` = offset motor − offset trạng thái, từ 0 đến −3 mẫu (square_run1: 4906 và 4903 → −3). Lệnh, Vbat, setpoint gắn theo offset trạng thái. Nhận dạng lệnh → RPM dùng lệnh và eRPM raw trên cùng trục raw, không qua RPM của main. Manifest: `data_checks_v5/idsia_manifest_v5.csv`.

## 4. Giới hạn actuator (v1: tính trên 9 chuyến fit; val/test chỉ báo)

| Đại lượng | fit | val | test |
|---|---|---|---|
| RPM trung vị / p99 / p99,9 / max (main) | 16.596 / 21.170 / 22.613 / 23.761 | 16.623 / 21.286 / 22.956 / 24.166 | 16.812 / 20.499 / 23.197 / 23.782 |
| RPM max (eRPM raw, đã mask glitch) | 23.867 | 24.450 | 23.867 |
| % mẫu rotor có F > 0,2 N (theo k_F tham chiếu) | 0,32% | 0,44% | 0,53% |
| % mẫu F > 0,255 N | 0 | 0 | 0 |
| % mẫu lệnh bão hòa (= 1,0) | 0,32% | 0,41% | 0,30% |
| Vbat | 3,26–3,95 V | 3,28–4,07 V | 3,39–4,00 V |

RPM khi lệnh bão hòa (fit, eRPM raw): trung vị 20.000–21.500, max 23.750, không phụ thuộc rõ vào Vbat trong 3,2–4,1 V → dữ liệu **không cho trần phần cứng sạch** (bão hòa ngắn, rotor chưa lên hết).

Giới hạn replay đề xuất: **25.000 RPM ≈ 0,2550 N/motor, T/W ≈ 2,310**; dùng 2,32 và 0,255 N làm cấu hình có biên. Kiểm thực tế: 0 mẫu vượt 25.000 RPM ở cả fit, val, test. Đây là giới hạn phục vụ replay; trần phần cứng và giới hạn action RL quyết định riêng.

Trễ lệnh → RPM (fit + raw_only_fit, cùng trục raw, theo sai phân): 1 mẫu ở 35/40 cặp chuyến–motor, 2 mẫu ở 5/40 → ≈ 10 ms là **trễ hiệu dụng** trên lưới 10 ms, chưa phải hằng số cơ học. KB v5 (lưới d × τ): d = 10 ms, τ = 30 ms; R² với gain cố định: fit 0,872, val 0,713, test 0,886.

Mô hình lệnh → RPM để đưa vào plant (v5.1): 4 cặp gain/offset riêng từng motor + công thức lọc/bước thời gian trong `knowledge-base\v5\kb_data_idsia_outputs\kb_summary.json` (`kb.m2.model`). R² val 0,713 (riêng từng motor); không dùng cặp gộp (0,706).

Replay phải giữ mask `velocity`: 4 chuyến square có vận tốc lệch đạo hàm vị trí, trễ vận tốc IDSIA trung vị 10 ms, max 20 ms; báo ảnh hưởng trong kết quả replay.

## 5. Hai đường input

| | Đường 1: RPM đo | Đường 2: lệnh thô |
|---|---|---|
| Kiểm cái gì | Rigid body + thrust/torque law + aero | Actuator + toàn bộ trên |
| Input | main `m*_rads` → RPM (đã đồng bộ IDSIA) | raw `m*_thrust` (đã ghép offset) |
| Rotor dynamics | **Không** chồng thêm. PyBullet/MuJoCo vốn áp tức thời. Crazyflow: phải bypass rotor state (đặt rotor_vel = RPM đo mỗi bước, hoặc dùng nhánh `rotor_vel=None`), nếu không sẽ trễ hai lần | Một mô hình u→RPM (tĩnh + bậc nhất bất đối xứng) fit trên train, **dùng y hệt** ở 3 sim qua lớp actuator chung trong adapter; tắt rotor dynamics gốc của Crazyflow ở mode matched |
| Bước thời gian | Dữ liệu 100 Hz; giữ zero-order hold 10 ms; sim 1000 Hz | Như trên; trễ lệnh ≈ 1 mẫu (thô) |
| Đánh giá | Sai số p, v, R, ω theo horizon h = 1/10/50 trên validation | Như trên + sai số RPM dự đoán so với RPM đo |
| Rủi ro | Lọc 20 Hz trên Ω làm mượt transient | Lệnh 100 Hz, eRPM có glitch, bão hòa ngắn |

## 6. Thay đổi code cần làm (chưa làm)

1. ~~`xsim_data/idsia.py`: bỏ giới hạn `maxo=900`; ghép theo tín hiệu motor; mask glitch eRPM; raw square_run5 = raw_only_fit.~~ **Xong trong drone-xsim-v5.**
2. Hồ sơ xe đọc từ `profile_B_v0.yaml` cho cả 3 adapter và `DroneParams`; bỏ `assert drone == "cf2x_L250"` (`adapters/cf.py:42`).
3. Plant: PyBullet (URDF + biến env), MuJoCo (`DRONE_PARAMS`/XML), Crazyflow (profile mới). Đọc lại tham số thực tế sau khi nạp.
4. Lớp actuator dùng chung (đường 2) + chế độ bypass rotor cho Crazyflow (đường 1).
5. Test I0: hover, dấu từng motor (roll/pitch/yaw), lực/mô-men tĩnh, đơn vị, timebase, reset, 0 clip khi replay train.
6. ~~Chạy lại phần KB v4 dùng lệnh/Vbat của IDSIA sau khi sửa loader.~~ **Xong: knowledge-base\v5.**

## 7. Còn mở (cần quyết)

- Giới hạn hành động RL.
- Số cặp cực động cơ thật (eRPM/6 là quy ước của main; ảnh hưởng mô-men con quay, không ảnh hưởng kF·Ω²).
- Ngữ nghĩa cột `thrust`, `torque_*` trong raw: chưa xác minh, không dùng.
