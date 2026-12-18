# E4 — Protocol v1 · xe B (Crazyflie 2.1 Brushless, hồ sơ `cf21b_idsia_v0`)

Bản: v1, 26/11/2026. Trạng thái: **đề xuất để khóa**. Chưa chạy chiến dịch train E4.
Đi kèm: `E4_RUN_MANIFEST_v1.csv` (102 dòng), `diag/` (các phép kiểm nhỏ đã chạy), `ket_qua_pilot_v2_phan_tich_v2.md` (báo cáo pilot đã sửa).

**Câu hỏi nghiên cứu.** Cơ chế vật lý nào ảnh hưởng đến việc chuyển policy giữa simulator, và hiệu chuẩn/DR theo đúng cơ chế đó cải thiện được bao nhiêu?
Mọi lựa chọn dưới đây phục vụ câu hỏi này. Mục tiêu **không** phải giảm RMSE trên một quỹ đạo.

**Ký hiệu**
- `[SAU PILOT]`: quyết định đưa ra sau khi xem kết quả pilot v2.
- `[SAU KIỂM]`: quyết định đưa ra sau khi xem một phép kiểm nhỏ của chính protocol này (§2.4).
- **Chưa xác định**: thiếu bằng chứng; luôn kèm phép kiểm giúp phân biệt.
- Các phần còn lại được chốt trước, không chỉnh theo kết quả E4.

---

## 0. Tóm tắt quyết định

| # | Quyết định | Phục vụ câu hỏi nào | Nhãn |
|---|---|---|---|
| D1 | Giữ action `cmd` (đường lệnh đo, 100 Hz) cho chiến dịch đầu | So sánh giữa sim không bị lẫn khác biệt action | chốt trước |
| D2 | Mở rộng quỹ đạo train: hỗn hợp sines / seg7 / orbit, mức giới hạn **L2** | Để thất bại task đã biết (step) không chi phối benchmark vật lý | `[SAU PILOT]`, mức `[SAU KIỂM]` |
| D3 | Tách split: train / val / test_id / standard / dev / ood_mag / ood_shape theo luồng seed riêng | Phân biệt đổi seed với đổi phân phối; tách thử thách quỹ đạo khỏi thử thách vật lý | `[SAU PILOT]` |
| D4 | Step pilot và lưới step → **bài kiểm phát triển** | Đã dùng để thiết kế lại → không còn là test chưa nhìn thấy | `[SAU PILOT]` |
| D5 | Matched là đối chứng; can thiệp **từng** cơ chế: động học actuator, drag, J, kM; sau đó mới đến tổ hợp sens_cf21b | Tách được ảnh hưởng từng cơ chế | chốt trước |
| D6 | Checkpoint chọn theo val trên **sim nguồn**, plant danh định | Không rò rỉ sim đích; xử lý suy giảm cuối train đã thấy ở pilot pyb | `[SAU PILOT]` |
| D7 | 5 seed huấn luyện mỗi nguồn; đơn vị thống kê = seed huấn luyện | Suy luận đúng đơn vị lặp | chốt trước |
| D8 | Chiến dịch tối thiểu đầu tiên = 15 policy (3 sim × 5 seed) + đánh giá độ nhạy chỉ cần eval | Đo độ nhạy cơ chế trước khi tốn tiền cho DR | chốt trước |

---

## 1. Những gì giữ nguyên từ pilot v2

Cố ý giữ nguyên, để kết quả E4 nối được với pilot:

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Plant danh định | `nominal_idsia` + drag hiệu dụng chung (cx 0,3522; cy 0,3275 s⁻¹) + quán tính rotor 0 | quyết định 25/11 với partner |
| Đường lệnh | CmdToRPM: gain/offset từng motor, trễ 1 mẫu (10 ms), lọc bậc 1 τ = 30 ms; miền lệnh hợp lệ [0,16; 0,99] | fit dữ liệu IDSIA (split fit + raw_only_fit) |
| Hình bao lực | T/W qua đường lệnh: 0,24–1,97 | suy ra từ miền lệnh hợp lệ (dữ liệu) |
| Tần số | policy 100 Hz; adapter 500 Hz; vật lý 1 kHz | pilot |
| Quan sát (25) | e_p, e_v, a_ref, vec(R), ω thân, a_{t−1} — **trạng thái hoàn hảo, không nhiễu** | pilot |
| Reward | exp(−‖e_p‖/0,3) + 0,1·up − 0,005‖ω‖² − 0,05‖Δa‖²; rơi −10 | pilot (chốt trước pilot) |
| Điều kiện rơi | z < 0,05 m; nghiêng > 80°; ‖e_p‖ > 1,0 m | pilot |
| Episode, reset | 10 s (1000 bước); khởi tạo tại ref(0) ± 5 cm, v_ref ± 0,05 m/s, ±5° roll/pitch/yaw, ω = 0, rotor và lọc lệnh ở hover | pilot |
| PPO | SB3; lr 3e-4; n_steps 256/env; batch 64; 10 epoch; γ 0,99; λ 0,95; clip 0,2; MLP 64-64 tanh (pi, vf); n_envs 4 | pilot |
| Chuẩn hóa | VecNormalize quan sát, clip 10; không chuẩn hóa reward | pilot |
| Baseline | Mellinger cmd100: gain firmware cf21B_500 + CTRL_FIXES (mass_thrust, thrust2torque 0,00594, mass 0,045), dùng tham số **danh định** cho mọi plant và mọi điều kiện | pilot; reviewer chấp nhận |

**Không phải giới hạn phần cứng.** Trần 25 000 RPM chỉ là ngưỡng bảo vệ khi replay. Nó **không** phải giới hạn phần cứng hay giới hạn action RL, và đường lệnh không bao giờ chạm tới nó. Giới hạn action thực tế là miền lệnh hợp lệ [0,16; 0,99] của mô hình lệnh → RPM đã fit (≈ 8 000–23 400 RPM).

**Đã biết về baseline** `[SAU KIỂM]`. Mellinger cmd100 đưa lệnh motor tới sát trần/sàn miền lệnh ở 34 % số bước ngay khi hover, và 51 % khi bay circle, tức là có rung lệnh. Tracking vẫn tốt (1,8–2,3 cm).
- Nguyên nhân: **chưa xác định**. Giả thuyết: gain firmware thiết kế cho 500 Hz, đang chạy ở 100 Hz qua trễ + lọc.
- Phép kiểm: phổ lệnh motor của Mellinger cmd100 so với direct500_lag trên hover.
- Hệ quả: baseline này là *một* baseline cụ thể, không đại diện cho "điều khiển cổ điển tốt nhất".

---

## 2. Phân phối quỹ đạo E4 `[SAU PILOT]`

### 2.1 Vì sao mở rộng

Pilot train chỉ trên random_sines (gia tốc ≤ 3,16 m/s², jerk ≤ 7,94 m/s³ theo x). Kết quả: policy rơi 100 % ở step, ở mọi sim.

Lưới step (`diag/step_grid_pyb.csv`) cho thấy: với cùng gia tốc đỉnh 2,31 m/s² (trong miền gia tốc train), jerk 48 m/s³ làm policy pyb/mj rơi 3/3, còn jerk 16 thì không. Mellinger bay được mọi ô.

Nếu giữ phân phối cũ, mọi ma trận cơ chế sẽ bị chi phối bởi một thất bại task đã biết. Khi đó, khi plant thay đổi, ta không đọc được policy hỏng vì vật lý hay vì quỹ đạo.

Không mở rộng "vừa đủ để chữa step": mức giới hạn được chọn theo khả thi của xe (lực, góc nghiêng, baseline bay được), không theo bài step. Step dev (a 6,93; j 144) vẫn **nằm ngoài** L2.

### 2.2 Giới hạn (mỗi trục; xy dùng chung giới hạn)

| Đại lượng | L1 (pilot, đối chiếu) | **L2 (đề xuất chốt)** | L3 (đã thử, loại) | Nguồn / lý do |
|---|---|---|---|---|
| Vị trí | \|x\|,\|y\| ≤ 0,5; \|z−1\| ≤ 0,2 m | \|x\|,\|y\| ≤ **0,7**; \|z−1\| ≤ **0,3** m | như L2 | Lựa chọn thiết kế: giữ cách sàn ≥ 0,65 m (ngưỡng rơi z 0,05 m); tâm 1 m như pilot |
| Vận tốc xy / z | 1,26 / 0,50 m/s | **1,5 / 0,8** m/s | 2,0 / 1,0 | Lựa chọn thiết kế; kiểm bằng baseline (§2.4) |
| Gia tốc xy / z | 3,16 / 1,26 m/s² | **5,0 / 2,5** m/s² | 7,0 / 3,5 | Lựa chọn thiết kế; kiểm tĩnh: T/W yêu cầu ≤ 1,6 trên 1,97 có sẵn (dữ liệu) và nghiêng ≤ 45°; kiểm bằng baseline |
| Jerk xy / z | 7,94 / 3,18 m/s³ | **40 / 20** m/s³ | 80 / 40 | Lựa chọn thiết kế; kiểm bằng baseline. Jerk/\|a+g\| ≈ tốc độ nghiêng cần có: 40/9,8 ≈ 4 rad/s |
| Tần số sines | 0,05–0,4 Hz | **0,05–1,0 Hz** (biên độ co lại để không vượt v, a, j) | 0,05–1,2 | Lựa chọn thiết kế: phủ dải tần rộng hơn mà không vượt giới hạn |
| T/W yêu cầu lớn nhất (đo) | — | **1,36** | 1,58 | Tính từ quỹ đạo rút được (40 mẫu) |
| Nghiêng yêu cầu lớn nhất (đo) | — | **39,8°** | 52,8° | như trên |

### 2.3 Họ quỹ đạo và tỉ lệ lấy mẫu (`xsim_core/reference_e4.py`)

| Họ | Tỉ lệ train | Mô tả | Lý do |
|---|---|---|---|
| sines | 0,4 | 3 sin mỗi trục, f 0,05–1,0 Hz, biên độ chia Dirichlet theo hộp vị trí rồi co để tổng đỉnh v, a, j ≤ giới hạn | Phủ chuyển động trơn, nhiều tần số (mở rộng họ của pilot) |
| seg7 | 0,4 | Chuỗi đoạn nghỉ → nghỉ đa thức bậc 7 (v, a, j bằng 0 ở hai đầu → **jerk liên tục**). Hướng 3D, quãng 0,1–1,0 m, T = T_min × U(1; 2,5); nghỉ U(0; 1) s giữa các đoạn | Phủ chuyển động "điểm tới điểm", tăng/giảm tốc nhanh, và hover. Đỉnh: v 2,1875·d/T; a 7,513·d/T²; j 52,5·d/T³ |
| orbit | 0,2 | Elip trong xy (bán trục 0,15–0,6 m), tốc độ góc 0,3–1,0 × mức tối đa theo giới hạn, chiều quay ngẫu nhiên, + dao động z ≤ 0,15 m | Phủ chuyển động gia tốc hướng tâm liên tục |
| helix, liss3 | **0 (chỉ OOD)** | Xoắn ốc lên–xuống; Lissajous 3 trục 1:2:3; đỉnh ≤ 0,8 × L2 | Hình dạng mới, trong hình bao → kiểm tổng quát hóa hình dạng |

Hover không có họ riêng; các đoạn nghỉ của seg7 phủ hover. Task hover chuẩn vẫn được báo cáo ở nhóm standard.

### 2.4 Kiểm khả thi bằng actuator và baseline `[SAU KIỂM]`

Script `experiments/feasibility_e4.py`: Mellinger cmd100 bay trên plant danh định, 40 quỹ đạo mỗi split. Đã chạy trên **PyBullet PYB** (sandbox, 175 s); kết quả ở `diag/feas/`.

| Mức | Split | Hoàn tất | p95 sai số lớn nhất | T/W yêu cầu max | Nghiêng max |
|---|---|---|---|---|---|
| L2 | feas (= phân phối train) | **100 %** | 0,37 m | 1,36 | 39,8° |
| L2 | ood_mag | 100 % | 0,46 m | 1,66 | 55,3° |
| L2 | ood_shape | 100 % | 0,12 m | 1,21 | 22,3° |
| L3 | feas | **97,5 %** | 0,79 m | 1,58 | 52,8° |
| L3 | ood_mag | 87,5 % | 0,91 m | 1,99 | 68,8° |

**Quy tắc chọn mức.** Chọn mức lớn nhất mà split feas đạt đủ cả bốn điều kiện: Mellinger hoàn tất 100 %; p95 sai số lớn nhất ≤ 0,5 m; T/W yêu cầu ≤ 1,6; nghiêng yêu cầu ≤ 45°. Kết quả: **L2 đạt, L3 không đạt** (hoàn tất 97,5 %, nghiêng 52,8°).

**Ghi nhận trung thực.**
- Quy tắc ban đầu (viết trước lần chạy này) có thêm hai điều kiện: p95 sai số ≤ 0,15 m và bão hòa lệnh ≤ 1 %. Với quy tắc đó, không mức nào đạt.
- Sau khi thấy Mellinger bão hòa 34 % ngay ở hover, mình bỏ tiêu chí bão hòa và nới ngưỡng sai số lên 0,5 m (nửa ngưỡng rơi). Đây là sửa đổi `[SAU KIỂM]`.
- Kết luận "L3 không đạt" không phụ thuộc vào việc sửa này.

**Còn phải kiểm (P0-F, Colab).** Cùng script trên mj MJC và cf first_principles. Nếu L2 không đạt quy tắc ở sim nào thì dùng **L2 × 0,8** (mọi giới hạn v, a, j nhân 0,8) và kiểm lại. Đây là quy tắc dự phòng chốt trước, không chỉnh tay.

---

## 3. Split train / validation / OOD `[SAU PILOT]`

Mỗi quỹ đạo của split S, chỉ số i được sinh bằng `SeedSequence([mã_S, i])`. Các split vì vậy là các luồng ngẫu nhiên độc lập; trùng nhau chỉ khi cố ý. Test `tests/test_reference_e4.py`: 6/6 PASS (tất định, rời nhau, train trong giới hạn, ood_mag vượt giới hạn ≥ 90 %, ood_shape trong giới hạn, jerk giải tích khớp sai phân).

| Nhóm | Mã / nguồn | Nội dung | Số tập / policy / engine | Loại thay đổi so với train | Dùng để |
|---|---|---|---|---|---|
| train | 0, i do env rút | hỗn hợp §2.3, L2 | không giới hạn | — | train |
| **val** | 1, i = 0–29 | cùng phân phối train | 30 | chỉ đổi seed | chọn checkpoint (sim nguồn); xếp hạng cơ chế ở P2 |
| **test_id** | 2, i = 0–29 | cùng phân phối train | 30 | chỉ đổi seed | báo cáo chính; nền cho thử thách vật lý |
| standard | hover, circle, fig8 × seed khởi tạo 0–2 | quỹ đạo pilot (trong L2) | 9 | hình dạng cố định, đã xem trong pilot nhưng không dùng để thiết kế | báo cáo, nối với pilot |
| **dev** | step pilot × seed khởi tạo 0–2 (+ lưới step) | a 6,93; j 144 (ngoài L2) | 3 | đổi phân phối, **đã dùng để thiết kế** | chỉ báo như bài kiểm phát triển |
| **ood_mag** | 3, i = 0–19 | seg7 "nóng" (×1,0–1,5 giới hạn, ít nhất một đỉnh a hoặc j vượt L2) / sines ×1,2–1,5 | 20 | **đổi phân phối độ lớn** | báo cáo OOD độ lớn |
| **ood_shape** | 4, i = 0–19 | helix / liss3, ≤ 0,8 × L2 | 20 | **đổi phân phối hình dạng**, trong hình bao | báo cáo OOD hình dạng |
| feas | 9 | như train | 40 | — | chỉ kiểm khả thi (§2.4) |

- **Đổi seed và đổi phân phối là hai thứ khác nhau.** random_eval của pilot và test_id ở đây chỉ đổi seed, không được gọi là OOD.
- **Tách thử thách quỹ đạo khỏi thử thách vật lý.** Thử thách vật lý (P2, P3) chỉ dùng val, test_id và standard, tức các quỹ đạo trong phân phối. Thử thách quỹ đạo (ood_mag, ood_shape, dev) chỉ dùng plant danh định. Nhờ vậy, mỗi thất bại quy được về đúng một nguồn.
- **Bộ OOD được khóa trước khi train:** họ, khoảng tham số và chỉ số seed như bảng trên. Không thêm hay bớt sau khi thấy kết quả E4.
- **Melon** (test IDSIA) không được dùng ở bất kỳ bước nào của E4: không để chọn quỹ đạo, tham số, cơ chế hay checkpoint. Nó chỉ dùng ở giai đoạn sim-to-real cuối, sau khi đã khóa mọi thứ.

---

## 4. Thí nghiệm cơ chế

### 4.1 Nguyên tắc

- **Matched là đối chứng.** Ở matched, ba sim gần tương đương (replay v2; ma trận pilot gần phẳng). Ta không cố tạo chênh lệch chỉ để ma trận đẹp.
- **Can thiệp từng cơ chế một** trên cùng một plant cấu hình được, sim nào cũng chạy cùng can thiệp. Tổ hợp (sens_cf21b) chỉ diễn giải sau khi đã có từng thành phần riêng.
- **Bốn nguồn khác biệt được báo riêng:**
  - sai số engine (PYB ↔ DYN, MJC ↔ DYN: cùng tham số, khác bộ tích phân);
  - khác tham số (J, kM, drag);
  - khác động học actuator;
  - khác task.
- Cấu hình native của từng repo (drone khác khối lượng/khung) **không** dùng để quy chênh lệch cho engine. Chúng khác nhiều tham số cùng lúc nên không nằm trong E4 v1.

### 4.2 Bảng cơ chế

| Mã | Cơ chế | Tham số và giá trị | Nguồn giá trị | Giả thuyết cần kiểm | Đổi lúc | Giữ cố định |
|---|---|---|---|---|---|---|
| C0 | Danh định | như §1 | — | — | — | — |
| E-dyn | Engine | PYB ↔ DYN, MJC ↔ DYN (cùng tham số) | — | Sai số tích phân nhỏ hơn ảnh hưởng mọi cơ chế dưới đây | đánh giá | mọi tham số |
| A1 `act_none` | Actuator: không trễ, không lọc | trễ 0, τ 0 (= cmd_static) | ablation thiết kế | Policy học trên đường lệnh có trễ có thể dùng quá mức pha bù; bỏ trễ → dao động/vọt lố | đánh giá (P2) | gain/offset, plant |
| A2 `act_slow` | Actuator: chậm hơn | trễ 2 mẫu (20 ms), τ 60 ms | thiết kế: ×2 giá trị fit (10 ms, 30 ms); bằng chứng trước: trễ rotor là ứng viên chính của gap pyb/mj → cf ở nb06 (khung khác) | Trễ lớn hơn làm hỏng nhiều nhất ở quỹ đạo jerk cao; độ nhạy tăng theo jerk | đánh giá (P2); train (P3) | như trên |
| D0 `drag_off` | Drag | cx = cy = 0 | đối chứng | Sai drag → lỗi phụ thuộc vận tốc, ít ảnh hưởng tới hoàn tất | đánh giá | còn lại |
| D2 `drag_x2` | Drag | cx, cy × 2 | thiết kế (kiểm tính đơn điệu) | Như D0, chiều ngược lại; độ lớn tỉ lệ với vận tốc | đánh giá | còn lại |
| J `J_only_cf21b` | Quán tính | J = (25; 28; 49)·10⁻⁶ kg·m², kM giữ danh định | Crazyflow params.toml [cf21B_500] @aa54a0e | Quyền điều khiển pitch giảm 14 %, roll giảm 4 %, yaw (với kM danh định) giảm 34 % → ảnh hưởng nhỏ tới vừa, rõ hơn ở jerk cao | đánh giá; train (P3) | kM, khối lượng, kF |
| K `kM_only_cf21b` | Hệ số mô-men yaw | kM_rpm = 2,553·10⁻¹² (×3,01), J giữ danh định | fit từ rpm2torque Crazyflow cf21B_500 | Mô-men yaw/lệnh ×3 → vọt lố yaw, ghép sang roll/pitch qua mixer | đánh giá; train (P3) | J, khối lượng, kF |
| S `sens_cf21b` | Tổ hợp J + kM | như biến thể hiện có | như trên | Kiểm tương tác: Δ_S có ≈ Δ_J + Δ_K không | đánh giá | còn lại |

Chưa đưa vào v1:
- **Khối lượng và kF.** Chúng được báo cáo hoặc fit tốt, và quyết định T/W; nhiễu chúng chủ yếu đo khả thi lực chứ không đo cơ chế động học.
- **Quán tính rotor.** Đã loại khỏi baseline theo quyết định 25/11.
- **Lệch gain roll/pitch trong replay** (0,21 / 0,10). Nguyên nhân **chưa xác định**, nên không dùng để đặt miền tham số. Phép kiểm giúp phân biệt: so đáp ứng roll/pitch vòng kín giữa replay dữ liệu FIT và mô hình khi thay J_xy ±20 % và trễ lệnh.

### 4.3 Metric và phép đối chiếu cho từng cơ chế

- Đánh giá P2 trên **sim nguồn, engine chính** (đúng plant mà policy đã train), các nhóm val, test_id, standard.
- **Độ nhạy:** Δ_M = S(π_nom, P_M) − S(π_nom, P0), ghép cặp theo seed huấn luyện (§6).
- Metric chính: RMSE_pad (§6). Đồng chính: completion. Báo thêm RMSE_c (kèm n) và TTF.
- **Kiểm tính phụ thuộc jerk** (cho A2): hồi quy RMSE_pad của từng tập theo jerk đỉnh của quỹ đạo, dưới P0 và P_A2. Đây là phân tích mô tả, không dùng làm cổng.
- **Kiểm tương tác** (cho S): I = Δ_S − (Δ_J + Δ_K), CI theo seed.
- Mellinger chạy đúng các điều kiện này trên cả 3 sim. Đây là đối chứng "không học": cơ chế làm hỏng cả điều khiển cổ điển, hay chỉ làm hỏng policy?

### 4.4 Chọn cơ chế cho hiệu chuẩn/DR (P3)

- Xếp hạng các cơ chế bằng Δ_M trên **val**, trung bình 3 sim nguồn.
- Lấy hai cơ chế đứng đầu (TOP1, TOP2) có CI 95 % theo seed không chứa 0. Nếu không cơ chế nào có CI loại 0 → bỏ P3 và báo "không phát hiện cơ chế nhạy trong miền đã thử".
- Test_id **không** được dùng để chọn.
- Với mỗi cơ chế được chọn, train trên Crazyflow (sim nhanh nhất, 548 bước/s):
  - **oracle-calib:** train trên đúng giá trị của plant nhiễu. Đây là mức trần của hiệu chuẩn hoàn hảo.
  - **DR:** mỗi episode rút tham số đều trên đoạn [danh định, giá trị nhiễu]; với A2 là trễ ∈ {0, 1, 2} mẫu và τ ∈ [0, 60] ms.
- Hiệu chuẩn ước lượng (fit tham số từ dữ liệu của plant đích) **chưa xác định** có làm trong v1 hay không. Phần này cần một công cụ system-ID cho từng cơ chế. Để sau P2.

---

## 5. Protocol học và đánh giá

### 5.1 Action

`cmd` cho mọi run. `cmd_static` **không** phải một thuật toán điều khiển khác: trong E4 nó chỉ là điều kiện plant A1 (bỏ động học actuator) lúc đánh giá. Thêm action khác (ví dụ CTBR qua rate controller) cần env mới, test I0/T mới và nhân đôi ngân sách P1, nên để sau E4 v1.

### 5.2 Số bước huấn luyện — chốt bằng một run thăm dò

Phân phối E4 rộng hơn pilot nên chưa biết cần bao nhiêu bước.

- **P0-PROBE:** cf, seed 100 (không thuộc E4), 2M bước, đánh giá val mỗi 200k.
- **Quy tắc (chốt trước):** N = 1M nếu checkpoint tốt nhất trong ≤ 1M đạt completion val ≥ 0,95 × mức tốt nhất trong ≤ 2M **và** RMSE_pad val ≤ 1,10 × mức tốt nhất trong ≤ 2M. Ngược lại, N = 2M.
- Run thăm dò không được báo cáo như kết quả.

### 5.3 Checkpoint `[SAU PILOT]`

- Lưu checkpoint mỗi 100k bước.
- Đánh giá val (30 tập, sim nguồn, engine chính, plant danh định) mỗi 200k bước và ở bước cuối.
- Chọn checkpoint có RMSE_pad val nhỏ nhất. Nếu chênh < 2 % thì lấy checkpoint muộn hơn.
- Báo thêm kết quả của checkpoint cuối (phụ lục), để thấy ảnh hưởng của việc chọn.
- Không bao giờ chọn theo sim đích, test_id, OOD hay melon.

### 5.4 Seed

- 5 seed huấn luyện mỗi nguồn: **0, 1, 2, 3, 4**. Mỗi seed là seed PPO cộng seed môi trường. Run E4 nằm trong thư mục mới, không dùng lại run pilot.
- Seed khởi tạo khi đánh giá: 0–2 cho standard/dev. Với test_id/val/OOD, mỗi chỉ số quỹ đạo dùng seed khởi tạo bằng chính chỉ số đó.

### 5.5 Ma trận đánh giá

- **Ma trận chính:** 3 simulator, mỗi sim một engine chính: pyb PYB, mj MJC, cf first_principles. Gồm 3 × 3 ô nguồn → đích, mỗi ô 5 seed.
- **Đối chứng engine:** pyb DYN và mj DYN, chạy trên test_id và standard. Báo riêng, **không** tính là simulator độc lập.
- **Baseline:** Mellinger cmd100 chạy mọi nhóm và mọi điều kiện, trên cả 3 sim.
- **Cổng phủ:** đủ mọi tổ hợp policy × engine × nhóm × chỉ số quỹ đạo, không skip; thiếu → FAIL (như pilot).

---

## 6. Metric và thống kê

Ký hiệu mỗi tập:
- e_k = ‖p_k − p_ref,k‖ ở bước k (100 Hz), k = 1..K, với K ≤ 1000 là số bước đã bay.
- Cửa sổ đánh giá W = {k : 100 ≤ k < 1000}, tức t ∈ [1, 10) s, bỏ 1 s đầu cho quá độ khởi tạo.

| Metric | Định nghĩa |
|---|---|
| Hoàn tất | C = 1 nếu bay đủ 1000 bước không chạm điều kiện rơi; crash rate = 1 − mean(C) |
| RMSE_c | √(mean_{k∈W} e_k²), **chỉ** cho tập C = 1. Luôn báo kèm n_c (số tập hoàn tất). Không định nghĩa nếu n_c = 0 |
| Coverage | K / 1000 |
| TTF | t_rơi = K / 100 s cho tập rơi; báo trung vị và phân bố, kèm số tập rơi |
| RMSE_pad (metric chính) | ẽ_k = e_k nếu k < K; ẽ_k = 1,0 m (= ngưỡng rơi) nếu k ≥ K; bước rơi ẽ_{K−1} = max(e_{K−1}, 1,0). RMSE_pad = √(mean_{k∈W} ẽ_k²). Mức phạt 1,0 m là quy ước; độ nhạy với quy ước được báo bằng bản phạt 0,5 m trong phụ lục |
| Độ nhạy cơ chế | Δ_M = S(π_nom, P_M) − S(π_nom, P0), cùng seed huấn luyện, S = RMSE_pad (chính) hoặc crash rate |
| Gap chuyển sim | G_{s→t} = S(π_s, t) − S(π_s, s), cùng seed |
| Phục hồi (P3) | Gap_m = S(π_m, P) − S(π_oracle, P); Rec_m = 1 − Gap_m / Gap_nom, với Gap_nom = S(π_nom, P) − S(π_oracle, P). Chỉ báo khi CI của Gap_nom loại 0; ngược lại ghi "không đo được". Báo kèm chi phí trên plant danh định: S(π_m, P0) − S(π_nom, P0) |

**Thống kê**
- **Đơn vị = seed huấn luyện (n = 5).** Trong mỗi seed, lấy trung bình mọi tập của một nhóm × engine × điều kiện thành một số. Engine và tập của cùng policy **không** phải lần train độc lập.
- Báo cáo: cả 5 giá trị theo seed; trung bình; CI 95 % bằng bootstrap theo seed (10 000 lần lặp, percentile).
- Hiệu ghép cặp (Δ_M, G) dùng bootstrap trên hiệu theo seed. Phục hồi dùng bootstrap độc lập từng nhóm (các policy khác nhau).
- Với 7 điều kiện ở P2: kiểm t ghép cặp trên hiệu theo seed, hiệu chỉnh Holm, α = 0,05. Phép kiểm này chỉ hỗ trợ; kết luận dựa vào cỡ hiệu ứng và CI.
- Với n = 5, hiệu ứng nhỏ nhất phát hiện được ≈ 1,24 × độ lệch chuẩn của hiệu (t₀.₉₇₅,₄ = 2,776; 2,776/√5). Hiệu nhỏ hơn mức này sẽ được báo là "chưa phân biệt được", không phải "không có".
- Không yêu cầu mọi ô chuyển sim hay mọi task OOD phải thành công thì benchmark mới có giá trị. Thất bại được báo như kết quả.

---

## 7. Ngân sách và manifest

### 7.1 Giả định

- **SPS khi train** (pilot, 2 tiến trình song song, Colab 2 CPU): pyb 259, mj 226, cf 548 bước/s.
  - Bộ sinh quỹ đạo mới tính bằng Python ở mỗi bước, có thể làm chậm thêm. Mức này **chưa đo**; P0-PROBE sẽ đo cho cf.
- **Thời gian mỗi tập đánh giá** (log eval pilot): pyb PYB 1,13 s; pyb DYN 2,55 s; mj MJC 1,40 s; mj DYN 2,75 s; cf 0,87 s.
  - Đây là cận trên cho các tập rơi sớm, và có thể thấp hơn thực tế cho quỹ đạo dài hơn.
- **Thời gian thực** ≈ CPU-giờ / 2, nếu chạy 2 tiến trình song song trên Colab 2 CPU như pilot.
  - Có giả định là hiệu suất song song giữ như pilot. Chưa tính cài đặt (khoảng 15 phút mỗi phiên) và mất kết nối; train tự resume.

### 7.2 Tổng (chi tiết từng run trong `E4_RUN_MANIFEST_v1.csv`)

| Pha | Nội dung | Policy mới | Tập đánh giá | CPU-giờ (N = 1M) | CPU-giờ (N = 2M) | Trạng thái |
|---|---|---|---|---|---|---|
| P0 | Test mới, khả thi mj/cf, run thăm dò cf | (1 thăm dò) | 1 020 | 1,7 | 1,7 | bắt buộc |
| P1 | Train 3 sim × 5 seed (+ val chọn checkpoint) | **15** | 2 250 | 14,7 | 29,5 | bắt buộc |
| E1 | Ma trận chính + DYN + Mellinger | — | 5 184 | 2,1 | 2,1 | bắt buộc |
| E2 | Độ nhạy 7 cơ chế (chỉ đánh giá) + Mellinger | — | 8 694 | 2,8 | 2,8 | bắt buộc |
| **Tối thiểu (P0 + P1 + E1 + E2)** | | **15** | **17 148** | **≈ 21** (≈ 11 h thực) | **≈ 36** (≈ 18 h thực) | |
| P3 + E3 | Oracle + DR cho TOP1, TOP2 trên cf × 5 seed | 20 | 7 680 | 12,2 | 23,2 | có điều kiện (§4.4) |
| P3 lặp | TOP1 trên pyb × {oracle, DR} × 5 seed | 10 | 1 500 | 11,2 | 22,4 | tùy chọn |

Không nhân chéo mọi chiều:
- P2 chỉ đánh giá trên sim nguồn của mỗi policy, vì câu hỏi là "cơ chế làm hỏng policy bao nhiêu".
- Tương tác engine × cơ chế chỉ kiểm qua Mellinger trên cả 3 sim.
- P3 chỉ trên 2 cơ chế đã chọn bằng val.

---

## 8. Cần cài thêm trước E4

| # | Hạng mục | Trạng thái | Chi phí ước lượng |
|---|---|---|---|
| I1 | `xsim_core/reference_e4.py` (họ quỹ đạo, split, hình bao có jerk) + `tests/test_reference_e4.py` | **xong, 6/6 PASS** (sandbox) | — |
| I2 | `experiments/feasibility_e4.py` | **xong**; đã chạy pyb | — |
| I3 | TrackEnv nhận `ref="e4:<split>:<level>"` (train: chỉ số rút từ np_random; eval: chỉ số cố định). Mặc định giữ hành vi pilot | chưa | nhỏ |
| I4 | Hồ sơ biến thể ablation **trong file mới** `profiles/cf21b_idsia_v0_e4.json` (J_only_cf21b, kM_only_cf21b; tham chiếu sens_cf21b). Không sửa hồ sơ pilot, để giữ fingerprint pilot | chưa | nhỏ |
| I5 | Tham số hóa actuator (trễ, τ) cho CmdToRPM và TrackEnv (A1, A2); hệ số nhân drag (D0, D2) | chưa | nhỏ |
| I6 | I0 K1–K7 và K4 (mô-men từng trục) cho J_only, kM_only, sens, act_slow, drag_x2 trên cả 3 sim. Cổng bắt buộc: chứng minh can thiệp đi vào đúng plant | chưa | vừa (chủ yếu thời gian chạy) |
| I7 | `train_track_e4.py`: như pilot, thêm ref E4, đánh giá val mỗi 200k trên sim nguồn, `select_ckpt.json` | chưa | vừa |
| I8 | `eval_e4.py` chạy theo manifest: nhóm, điều kiện cơ chế, cổng phủ | chưa | vừa |
| I9 | `stats_e4.py`: tổng hợp theo seed, bootstrap, Δ_M, G, Rec, Holm, bản phạt 0,5 m | chưa | vừa |
| I10 | DR theo episode trên cf (P3) | **chưa xác định chi phí** | A1/A2 rẻ (actuator nằm trong Python). J, kM, drag cần đổi tham số sim Crazyflow mỗi reset — chưa kiểm có phải biên dịch lại JAX không. Phép kiểm: đổi `drag_matrix` / J giữa hai reset, đo thời gian |
| I11 | Notebook Colab E4 (theo mẫu pilot: bundle trên Drive, resume, cổng từng pha) | chưa | vừa |

---

## 9. Phép kiểm nhỏ

| Phép kiểm | Mục đích | Trạng thái |
|---|---|---|
| Lưới step × clip/không clip (pyb, 3 policy pilot, seed khởi tạo 0–2) | Kiểm nhận định clip; tách sơ bộ gia tốc và jerk | **đã chạy** (`diag/step_grid_pyb.csv`) |
| Khả thi L2/L3 trên pyb | Chọn mức giới hạn | **đã chạy** (`diag/feas/`) |
| Test reference_e4 | Tính đúng của split và hình bao | **đã chạy**, 6/6 |
| Khả thi L2 trên mj, cf | Hoàn tất quy tắc §2.4 | cần chạy (P0-F) |
| I0 trên biến thể mới (I6) | Can thiệp có thật sự vào plant không | cần chạy |
| Run thăm dò cf 2M (P0-PROBE) | Chốt N; đo SPS với bộ sinh mới; xem có học được không | cần chạy (≈ 1 h) |
| DR trên cf có phải biên dịch lại không (I10) | Chi phí P3 | cần chạy trước P3 |

Không cần chạy lại I0 gốc, replay hay pilot.

---

## 10. Quyết định còn mở và giới hạn

1. **N (1M hay 2M):** theo quy tắc §5.2 sau P0-PROBE.
2. **TOP1, TOP2:** theo val ở E2 (§4.4).
3. **Hiệu chuẩn ước lượng** (khác oracle): chưa xác định có làm trong v1.
4. **Nguyên nhân thất bại step:** chưa xác định (gia tốc, jerk, jerk gián đoạn hay phản ứng với a_ref). Phép kiểm sau P1:
   - so step bậc 5 với bậc 7 ở cùng đỉnh a và j;
   - cho policy quan sát a_ref = 0.
   Kết quả chỉ báo như phân tích phát triển.
5. **Rung lệnh của Mellinger cmd100:** chưa xác định nguyên nhân (§1). Có thể bổ sung một baseline đã tune ở bản sau; không đưa vào v1.
6. **Lệch roll/pitch trong replay:** chưa xác định nguyên nhân; chưa dùng làm cơ chế.
7. **Ngoài phạm vi:**
   - trạng thái hoàn hảo (không nhiễu cảm biến, không ước lượng trạng thái);
   - không có gió, hiệu ứng mặt đất hay downwash;
   - một khung xe.
   Suy rộng ra bay thật cần giai đoạn sim-to-real (melon) sau E4.
8. **Pilot v2** được giữ nguyên làm kết quả phát triển: thất bại step, suy giảm cuối train của pyb, ma trận matched gần phẳng.
