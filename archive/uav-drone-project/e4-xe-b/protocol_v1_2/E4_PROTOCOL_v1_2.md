# E4 — Protocol v1.2 · xe B (Crazyflie 2.1 Brushless, hồ sơ `cf21b_idsia_v0`)

Bản: v1.2, 27/11/2026. Sửa từ v1.1 sau kết quả P0 (STOP) và review partner 27/11 (§12). Trạng thái: **đề xuất để khóa**. Chưa chạy chiến dịch train E4.
Đi kèm: `E4_RUN_MANIFEST_v1_1.csv` (cấu trúc run không đổi; ngân sách cập nhật ở §7). Kết quả P0: `../p0_v1_1/colab_results/`. Phép kiểm cũ: `../protocol_v1/diag/`. Bản v1, v1.1 giữ nguyên.
- `[SAU P0]`: quyết định đưa ra sau khi xem kết quả P0 v1.1.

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
| D3 | Tách split: train / val / test_id / standard / dev / ood_mag / struct_holdout theo luồng seed riêng | Phân biệt đổi seed với đổi phân phối; tách thử thách quỹ đạo khỏi thử thách vật lý | `[SAU PILOT]` |
| D4 | Step pilot và lưới step → **bài kiểm phát triển** | Đã dùng để thiết kế lại → không còn là test chưa nhìn thấy | `[SAU PILOT]` |
| D5 | Matched là đối chứng; can thiệp **từng** cơ chế: động học actuator, drag, J, kM; sau đó mới đến tổ hợp sens_cf21b | Tách được ảnh hưởng từng cơ chế | chốt trước |
| D6 | Checkpoint chọn theo val trên **sim nguồn**, plant danh định | Không rò rỉ sim đích; xử lý suy giảm cuối train đã thấy ở pilot pyb | `[SAU PILOT]` |
| D7 | 5 seed huấn luyện mỗi nguồn; đơn vị thống kê = seed huấn luyện | Suy luận đúng đơn vị lặp | chốt trước |
| D8 | Chiến dịch tối thiểu đầu tiên = 15 policy (3 sim × 5 seed) + đánh giá độ nhạy (E2) + đánh giá chéo cơ chế trên sim khác (E2b) — chỉ cần eval | Đo độ nhạy cơ chế và chuyển chéo trước khi tốn tiền cho DR | chốt trước; E2b thêm ở v1.1 |
| D9 | Một hàm chọn checkpoint duy nhất (ưu tiên completion rồi RMSE_pad), ngưỡng tuyệt đối completion val ≥ 0,95 | Tránh chốt số bước hay checkpoint khi policy chưa học được | v1.1 |
| D10 | PPO: thêm `target_kl` 0,02 + LR giảm tuyến tính theo **bước toàn cục**, horizon 2M (cấu hình A); B (rollout lớn hơn) chỉ chạy nếu A STOP. Giữ L2 và mọi quy tắc khác | Ổn định huấn luyện để benchmark đo cơ chế vật lý, không đo bất ổn của PPO | `[SAU P0]`, v1.2 |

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
| PPO | SB3; n_steps 256/env; batch 64; 10 epoch; γ 0,99; λ 0,95; clip 0,2; MLP 64-64 tanh (pi, vf); n_envs 4. **v1.2: thêm target_kl 0,02 và lịch LR toàn cục (§5.7)** | pilot; v1.2 `[SAU P0]` |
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

Lưới step (`../protocol_v1/diag/step_grid_pyb.csv`) cho thấy: với cùng gia tốc đỉnh 2,31 m/s² (trong miền gia tốc train), jerk 48 m/s³ làm policy pyb/mj rơi 3/3, còn jerk 16 thì không. Mellinger bay được mọi ô.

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
| helix, liss3 | **0 (chỉ bộ giữ riêng)** | Xoắn ốc lên–xuống (z khóa tần số w/2, biên độ 0,25 m); Lissajous 3 trục tỉ lệ 1:2:3, một tần số mỗi trục; đỉnh ≤ 0,8 × L2 | **Bộ cấu trúc/tần số giữ riêng**, không phải họ chuyển động chưa gặp (xem §3) |

Hover không có họ riêng; các đoạn nghỉ của seg7 phủ hover. Task hover chuẩn vẫn được báo cáo ở nhóm standard.

### 2.4 Kiểm khả thi bằng actuator và baseline `[SAU KIỂM]`

Script `experiments/feasibility_e4.py`: Mellinger cmd100 bay trên plant danh định, 40 quỹ đạo mỗi split. Đã chạy trên **PyBullet PYB** (sandbox, 175 s); kết quả ở `../protocol_v1/diag/feas/`.

| Mức | Split | Hoàn tất | p95 sai số lớn nhất | T/W yêu cầu max | Nghiêng max |
|---|---|---|---|---|---|
| L2 | feas (= phân phối train) | **100 %** | 0,37 m | 1,36 | 39,8° |
| L2 | ood_mag | 100 % | 0,46 m | 1,66 | 55,3° |
| L2 | struct_holdout | 100 % | 0,12 m | 1,21 | 22,3° |
| L3 | feas | **97,5 %** | 0,79 m | 1,58 | 52,8° |
| L3 | ood_mag | 87,5 % | 0,91 m | 1,99 | 68,8° |

**Quy tắc chọn mức.** Chọn mức lớn nhất mà split feas đạt đủ cả bốn điều kiện: Mellinger hoàn tất 100 %; p95 sai số lớn nhất ≤ 0,5 m; T/W yêu cầu ≤ 1,6; nghiêng yêu cầu ≤ 45°. Kết quả: **L2 đạt, L3 không đạt** (hoàn tất 97,5 %, nghiêng 52,8°).

**Ghi nhận trung thực.**
- Quy tắc ban đầu (viết trước lần chạy này) có thêm hai điều kiện: p95 sai số ≤ 0,15 m và bão hòa lệnh ≤ 1 %. Với quy tắc đó, không mức nào đạt.
- Sau khi thấy Mellinger bão hòa 34 % ngay ở hover, mình bỏ tiêu chí bão hòa và nới ngưỡng sai số lên 0,5 m (nửa ngưỡng rơi). Đây là sửa đổi `[SAU KIỂM]`.
- Kết luận "L3 không đạt" không phụ thuộc vào việc sửa này.

**Còn phải kiểm (P0-F, Colab).** Cùng script trên mj MJC và cf first_principles. **Một mức chung cho cả ba sim** (v1.1):
1. L2 đạt quy tắc trên cả pyb, mj, cf → dùng L2 cho toàn bộ chiến dịch.
2. L2 không đạt ở bất kỳ sim nào → dùng **L2 × 0,8** (mọi giới hạn v, a, j nhân 0,8) cho **toàn bộ** chiến dịch, và kiểm lại trên **cả ba** sim (kể cả pyb).
3. L2 × 0,8 vẫn không đạt ở bất kỳ sim nào → **dừng P0**, xem lại thiết kế. Không giảm tiếp, không đặt mức riêng cho từng sim.

Các ngưỡng trên là ngưỡng thiết kế kiểm bằng baseline trong sim, **không** phải bảo chứng từ drone thật.

---

## 3. Split train / validation / OOD `[SAU PILOT]`

Mỗi quỹ đạo của split S, chỉ số i được sinh bằng `SeedSequence([mã_S, i])`. Các split vì vậy là các luồng ngẫu nhiên độc lập; trùng nhau chỉ khi cố ý. Test `tests/test_reference_e4.py`: 6/6 PASS (tất định, rời nhau, train trong giới hạn, ood_mag vượt giới hạn, struct_holdout trong giới hạn, jerk giải tích khớp sai phân). Bản v1.1 siết: cả 20 tập ood_mag dùng để đánh giá đều phải vượt giới hạn.

| Nhóm | Mã / nguồn | Nội dung | Số tập / policy / engine | Loại thay đổi so với train | Dùng để |
|---|---|---|---|---|---|
| train | 0, i do env rút | hỗn hợp §2.3, L2 | không giới hạn | — | train |
| **val** | 1, i = 0–29 | cùng phân phối train | 30 | chỉ đổi seed | chọn checkpoint (sim nguồn); xếp hạng cơ chế ở P2 |
| **test_id** | 2, i = 0–29 | cùng phân phối train | 30 | chỉ đổi seed | báo cáo chính; nền cho thử thách vật lý |
| standard | hover, circle, fig8 × seed khởi tạo 0–2 | quỹ đạo pilot (trong L2) | 9 | hình dạng cố định, đã xem trong pilot nhưng không dùng để thiết kế | báo cáo, nối với pilot |
| **dev** | step pilot × seed khởi tạo 0–2 (+ lưới step) | a 6,93; j 144 (ngoài L2) | 3 | đổi phân phối, **đã dùng để thiết kế** | chỉ báo như bài kiểm phát triển |
| **ood_mag** | 3, i = 0–19 | seg7 "nóng" (×1,0–1,5 giới hạn, ít nhất một đỉnh a hoặc j vượt L2) / sines ×1,2–1,5 | 20 | **đổi phân phối độ lớn** | báo cáo OOD độ lớn |
| **struct_holdout** | 4, i = 0–19 | helix / liss3, ≤ 0,8 × L2 | 20 | **cấu trúc/tần số cố định được giữ riêng**, nằm trong miền mà hỗn hợp train phủ được (không phải OOD) | báo cáo như bộ giữ riêng |
| feas | 9 | như train | 40 | — | chỉ kiểm khả thi (§2.4) |

- **Đổi seed và đổi phân phối là hai thứ khác nhau.** random_eval của pilot và test_id ở đây chỉ đổi seed, không được gọi là OOD.
- **Tách thử thách quỹ đạo khỏi thử thách vật lý.** Thử thách vật lý (P2, P3) chỉ dùng val, test_id và standard, tức các quỹ đạo trong phân phối. Thử thách quỹ đạo (ood_mag, struct_holdout, dev) chỉ dùng plant danh định. Nhờ vậy, mỗi thất bại quy được về đúng một nguồn.
- **Vì sao không gọi struct_holdout là OOD** (v1.1, theo review). Train đã có elip + dao động z (orbit) và tổng sóng sin độc lập mỗi trục (sines). Helix là elip có z khóa tần số w/2, biên độ 0,25 m: vượt miền biên độ z của orbit train (≤ 0,15 m), nhưng vẫn trong miền z của sines (≤ 0,3 m). Liss3 là một sin mỗi trục với tỉ lệ tần số nguyên: trong sines train, một sóng có thể chiếm tới ≈ 82 % biên độ (p90). → Đây là các **cấu trúc cụ thể** chưa được rút trong train, không phải phân phối khác. Chỉ diễn giải: "policy có giữ được trên những cấu trúc cố định này không".
  - Nếu cần một họ hình dạng thực sự mới (ví dụ spline đi qua điểm mốc với vận tốc khác 0 tại mốc), phải nêu quy tắc phân phối khác train và chỉ số chứng minh sự khác biệt, rồi khóa trước khi train. **Không có trong v1.1.**
- **Duy nhất ood_mag được gọi là OOD.** Kiểm: 20/20 quỹ đạo ood_mag dùng để đánh giá có ít nhất một đỉnh a hoặc j vượt giới hạn L2.
- **Các bộ đánh giá được khóa trước khi train:** họ, khoảng tham số và chỉ số seed như bảng trên. Không thêm hay bớt sau khi thấy kết quả E4.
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
- **Giới hạn của E2 (v1.1).** E2 đo **độ nhạy với sai mô hình** trên chính sim nguồn. Nó chưa phải phép kiểm chuyển chéo từ sim A sang sim B khi cơ chế thay đổi. E2 chỉ dùng để **sàng lọc** (bằng val).
- **E2b — chuyển chéo cho cơ chế được chọn (v1.1).** Với TOP1 và TOP2 (§4.4), đánh giá mỗi policy P1 trên **hai sim đích còn lại** (engine chính), plant đặt cơ chế đó, nhóm test_id (30 tập).
  - Số tập: 15 policy × 2 cơ chế × 2 sim đích × 30 = **1 800**, không thêm policy train.
  - Đối chiếu: G_{s→t}(P_M) so với G_{s→t}(P0) (E1) và với Δ_M trên sim nguồn (E2). Câu hỏi: ảnh hưởng của cơ chế có giữ nguyên khi chuyển sang engine khác không.
- **Actuator: chưa tách trễ và lọc.** A1 và A2 đổi **cùng lúc** trễ và τ. Kết luận chỉ ở mức "động học actuator", **không** quy riêng "do trễ" hay "do bộ lọc".
  - **E2c (có điều kiện):** nếu A1 hoặc A2 nằm trong TOP2, thêm hai điều kiện tách: chỉ trễ 2 mẫu (τ 30 ms) và chỉ τ 60 ms (trễ 1 mẫu). Chỉ đánh giá, trên sim nguồn, nhóm val + test_id + standard: 15 × 2 × 69 = 2 070 tập.

### 4.4 Chọn cơ chế cho hiệu chuẩn/DR (P3)

- Xếp hạng các cơ chế bằng Δ_M trên **val**, trung bình 3 sim nguồn.
- Lấy hai cơ chế đứng đầu (TOP1, TOP2) có CI 95 % theo seed không chứa 0. Nếu không cơ chế nào có CI loại 0 → bỏ P3 và báo "không phát hiện cơ chế nhạy trong miền đã thử".
- Test_id **không** được dùng để chọn.
- Với mỗi cơ chế được chọn, train trên Crazyflow (sim nhanh nhất, 548 bước/s):
  - **oracle-calib:** train trên đúng giá trị của plant nhiễu. Đây là **baseline biết đúng plant**, không bảo đảm là trần hiệu năng (ví dụ DR có thể bền hơn cả oracle do huấn luyện trên miền rộng).
  - **DR:** mỗi episode rút tham số đều trên đoạn [danh định, giá trị nhiễu]; với A2 là trễ ∈ {0, 1, 2} mẫu và τ ∈ [0, 60] ms.
- Hiệu chuẩn ước lượng (fit tham số từ dữ liệu của plant đích) **chưa xác định** có làm trong v1 hay không. Phần này cần một công cụ system-ID cho từng cơ chế. Để sau P2.

---

## 5. Protocol học và đánh giá

### 5.1 Action

`cmd` cho mọi run. `cmd_static` **không** phải một thuật toán điều khiển khác: trong E4 nó chỉ là điều kiện plant A1 (bỏ động học actuator) lúc đánh giá. Thêm action khác (ví dụ CTBR qua rate controller) cần env mới, test I0/T mới và nhân đôi ngân sách P1, nên để sau E4 v1.

### 5.2 Hàm chọn checkpoint duy nhất (v1.1)

Dùng **cùng một hàm** cho chốt số bước (§5.3) và cho chọn checkpoint của mọi run (§5.4).

**Cách đánh giá validation**
- 30 tập val, trên sim nguồn, engine chính, plant danh định.
- Env đánh giá mới tạo, giống mã của `eval_e4`; không dùng env huấn luyện.
- Actor **tất định** (lấy trung bình của phân phối action).
- Chuẩn hóa quan sát lấy đúng thống kê VecNormalize **lưu cùng checkpoint đó**; chế độ không huấn luyện (`training = False`), **không cập nhật** thống kê; không chuẩn hóa reward.
- Mỗi checkpoint c cho hai số: completion comp(c) (bội của 1/30) và RMSE_pad r(c) (§6).

**SEL(C)** với C là tập checkpoint ứng viên đã được đánh giá validation:
1. c_max = max comp(c) trên C.
2. A = các checkpoint có comp(c) = c_max (ưu tiên completion).
3. r_min = min r(c) trên A.
4. E = các checkpoint trong A có r(c) ≤ 1,02 × r_min (dung sai 2 % so với giá trị nhỏ nhất của **toàn bộ** A, không so từng cặp).
5. Chọn checkpoint **muộn nhất** trong E.

**Ngưỡng tuyệt đối "đã học được":** comp(SEL(C)) ≥ **0,95** (≥ 29/30 tập val hoàn tất).

### 5.3 Số bước huấn luyện — chốt bằng một run thăm dò

Phân phối E4 rộng hơn pilot nên chưa biết cần bao nhiêu bước.

- **P0-PROBE:** cf, seed 100 (không thuộc E4), 2M bước. Lưu checkpoint mỗi 100k; đánh giá validation mỗi 200k và ở bước cuối (10 checkpoint ứng viên).
- S1 = SEL(ứng viên ≤ 1M); S2 = SEL(ứng viên ≤ 2M).
- **Quy tắc (chốt trước):**
  1. comp(S2) < 0,95 → **dừng trước P1**. Không chạy 15 policy; xem lại thiết kế (phân phối quỹ đạo, PPO).
  2. Ngược lại, N = **1M** nếu comp(S1) ≥ 0,95 **và** r(S1) ≤ 1,10 × r(S2).
  3. Còn lại N = **2M**.
- Run thăm dò không được báo cáo như kết quả.
- Giới hạn: chỉ thăm dò trên cf (sim nhanh nhất). Pilot cho thấy ba sim đạt gần bình nguyên cùng khoảng 300k bước với phân phối cũ; giả định này **chưa kiểm** cho phân phối mới trên pyb/mj. Ngưỡng ở §5.4 sẽ lộ ra nếu giả định sai.

### 5.4 Checkpoint của mỗi run `[SAU PILOT]`

- Lưu checkpoint mỗi 100k bước; đánh giá validation mỗi 200k bước và ở bước cuối (N = 1M: 5 ứng viên; N = 2M: 10 ứng viên).
- Checkpoint dùng cho mọi đánh giá = SEL(tất cả ứng viên của run).
- Nếu comp(SEL) < 0,95: run được gắn cờ **"chưa đạt ngưỡng học"** nhưng **vẫn giữ** trong mọi phân tích. Không chạy lại, không thay seed, vì thay seed theo kết quả là chọn lọc. Báo số run bị gắn cờ theo từng nguồn.
- Báo thêm kết quả của checkpoint cuối (phụ lục), để thấy ảnh hưởng của việc chọn.
- Không bao giờ chọn theo sim đích, test_id, bộ giữ riêng, OOD hay melon.

### 5.5 Seed

- 5 seed huấn luyện mỗi nguồn: **0, 1, 2, 3, 4**. Mỗi seed là seed PPO cộng seed môi trường. Run E4 nằm trong thư mục mới, không dùng lại run pilot.
- Seed khởi tạo khi đánh giá: 0–2 cho standard/dev. Với test_id/val/OOD, mỗi chỉ số quỹ đạo dùng seed khởi tạo bằng chính chỉ số đó.

### 5.6 Ma trận đánh giá

- **Ma trận chính:** 3 simulator, mỗi sim một engine chính: pyb PYB, mj MJC, cf first_principles. Gồm 3 × 3 ô nguồn → đích, mỗi ô 5 seed.
- **Đối chứng engine:** pyb DYN và mj DYN, chạy trên test_id và standard. Báo riêng, **không** tính là simulator độc lập.
- **Baseline:** Mellinger cmd100 chạy mọi nhóm và mọi điều kiện, trên cả 3 sim.
- **Cổng phủ:** đủ mọi tổ hợp policy × engine × nhóm × chỉ số quỹ đạo, không skip; thiếu → FAIL (như pilot).

### 5.7 Cấu hình PPO (v1.2, `[SAU P0]`)

**Lý do.** P0 v1.1 ra STOP: checkpoint tốt nhất của run thăm dò (200k) hoàn tất 28/30 tập val (< 29/30), rồi giảm dần còn 16/30 ở 2M. Log PPO cho thấy **cập nhật policy mất ổn định**: KL trung bình mỗi lần cập nhật ≈ 0,032 → 0,656; clip_fraction 0,26 → 0,73; std action 0,68 → 0,04; tỉ lệ rơi lúc train (trên chính phân phối train) 13 % → 41 %. Pilot v2 có cùng xu hướng ở cả 3 sim. Mellinger bay được 30/30 tập val (gồm 12 tập sines) → chưa có lý do hạ L2.
**Thận trọng:** log là bằng chứng mạnh cho cập nhật mất ổn định, **chưa chứng minh đây là nguyên nhân duy nhất**. Std giảm tự nó không phải lỗi; rollout, chuẩn hóa quan sát và độ khó quỹ đạo (sines) có thể tương tác. Nếu A và B đều STOP → chẩn đoán tiếp, không kết luận quỹ đạo sai hay sines là nguyên nhân duy nhất.

| | v1.1 (P0) | **A (đề xuất)** | B (chỉ khi A STOP) |
|---|---|---|---|
| n_steps/env × n_envs | 256 × 4 = 1 024 | 256 × 4 | **1 024 × 4 = 4 096** |
| batch | 64 | 64 | **256** |
| epoch | 10 | 10 | 10 |
| target_kl | không | **0,02** | 0,02 |
| learning rate | 3e-4 cố định | **3e-4 · max(0, 1 − t / 2 000 000)** | như A |

- `target_kl` trong SB3: trong mỗi lần cập nhật, khi KL ước lượng của một minibatch vượt **1,5 × target_kl = 0,03** thì dừng các epoch còn lại. Không bảo đảm KL luôn < 0,02. 0,01–0,02 là mức thường dùng, không phải chuẩn bắt buộc.
- **Lịch LR theo bước toàn cục t**, horizon cố định 2M, **dùng chung cho run thăm dò và mọi run E4** (kể cả khi N = 1M: run 1M dừng sớm trên cùng lịch, LR lúc dừng 1,5e-4). Nhờ vậy checkpoint 1M của run 2M đại diện đúng cho một run 1M. Resume tiếp đúng lịch; LR không âm nếu t vượt horizon. Cài đặt: `LinearGlobalLR` trong `experiments/train_track_e4.py`, đặt lại sau mỗi lần nạp checkpoint.
- Fingerprint ghi mô tả lịch **bằng dữ liệu**: `lr_schedule = {type: linear_global_step, lr0: 3e-4, lr_end: 0, horizon: 2000000}` (không ghi chuỗi biểu diễn hàm → không đổi giữa các tiến trình).
- A/B chạy **mới** trong thư mục riêng (`e4_outputs/P0b/PROBE_A|B/`), cùng seed 100, cùng điều kiện ban đầu; không tiếp tục từ checkpoint v1.1.
- Trước run dài: kiểm nhỏ `tests/test_ppo_v12.py` (lịch LR, LR đúng sau resume, fingerprint ổn định, dừng sớm theo KL, cấu hình B dựng được).
- **Quy tắc chọn (chốt trước):** A đạt §5.3 → dùng A cho toàn bộ E4. A STOP → chạy B; B đạt → dùng B. Cả hai STOP → **dừng**, chẩn đoán tiếp; không thử thêm cấu hình PPO khác trong v1.2.
- Toàn bộ log v1.1 và A/B là hồ sơ phát triển. Seed 100 không gộp vào 5 seed E4.
- Cơ sở tài liệu (không phải bằng chứng cho dữ liệu của mình): SB3 ghi rõ clipping không đủ ngăn cập nhật lớn nên có `target_kl`; nghiên cứu về dừng sớm theo KL cho thấy PPO nhạy với số lần lặp cập nhật và dừng sớm giảm độ nhạy đó; SimpleFlight (Crazyflie) báo batch lớn giúp ổn định chất lượng (cơ sở cho B).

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
| Phục hồi (P3) | Gap_m = S(π_m, P) − S(π_oracle, P); Rec_m = 1 − Gap_m / Gap_nom, với Gap_nom = S(π_nom, P) − S(π_oracle, P). Chỉ diễn giải khi Gap_nom **dương và CI 95 % loại 0**; ngược lại ghi "không đo được". Rec có thể > 1 (π_m tốt hơn oracle) hoặc < 0 (tệ hơn danh định) — báo nguyên giá trị, không cắt. Báo kèm chi phí trên plant danh định: S(π_m, P0) − S(π_nom, P0) |

**Thống kê**
- **Đơn vị = seed huấn luyện (n = 5).** Trong mỗi seed, lấy trung bình mọi tập của một nhóm × engine × điều kiện thành một số. Engine và tập của cùng policy **không** phải lần train độc lập.
- Báo cáo: cả 5 giá trị theo seed; trung bình; CI 95 % bằng bootstrap theo seed (10 000 lần lặp, percentile).
- Hiệu ghép cặp (Δ_M, G) dùng bootstrap trên hiệu theo seed. Phục hồi dùng bootstrap độc lập từng nhóm (các policy khác nhau).
- Với 7 điều kiện ở P2: kiểm t ghép cặp trên hiệu theo seed, hiệu chỉnh Holm, α = 0,05. Phép kiểm này chỉ hỗ trợ; kết luận dựa vào cỡ hiệu ứng và CI.
- **Chưa phân tích power** (v1.1: bỏ câu "hiệu ứng nhỏ nhất phát hiện được ≈ 1,24σ" của v1; đó chỉ là ngưỡng t quan sát tương ứng, không phải statistical power). Với n = 5, CI sẽ rộng. Hiệu có CI chứa 0 được báo là "chưa phân biệt được", không phải "không có". Sau P1, dùng phương sai giữa seed đo được để tính cỡ mẫu cần cho các so sánh quan trọng, trước khi quyết định thêm seed.
- Không yêu cầu mọi ô chuyển sim hay mọi task OOD phải thành công thì benchmark mới có giá trị. Thất bại được báo như kết quả.

---

## 7. Ngân sách và manifest

### 7.1 Giả định

- **SPS khi train** (pilot, 2 tiến trình song song, Colab 2 CPU): pyb 259, mj 226, cf 548 bước/s.
  - **Đo thật ở P0 (v1.2 cập nhật):** cf với bộ sinh quỹ đạo E4 chỉ đạt **424 bước/s** (1 tiến trình) → chậm hơn ≈ 23 %. Ngân sách train ở §7.2 vì vậy là **cận dưới**; nhân khoảng 1,3 cho cf, và giả định cùng tỉ lệ cho pyb/mj cho tới khi đo (P1 sẽ in SPS).
- **Thời gian mỗi tập đánh giá** (log eval pilot): pyb PYB 1,13 s; pyb DYN 2,55 s; mj MJC 1,40 s; mj DYN 2,75 s; cf 0,87 s.
  - Đây là cận trên cho các tập rơi sớm, và có thể thấp hơn thực tế cho quỹ đạo dài hơn.
- **Thời gian thực** ≈ CPU-giờ / 2, nếu chạy 2 tiến trình song song trên Colab 2 CPU như pilot.
  - Có giả định là hiệu suất song song giữ như pilot. Chưa tính cài đặt (khoảng 15 phút mỗi phiên) và mất kết nối; train tự resume.

### 7.2 Tổng (chi tiết từng run trong `E4_RUN_MANIFEST_v1_1.csv`, 132 dòng)

Số tập đánh giá tách theo N (v1.1): validation để chọn checkpoint gấp đôi khi N = 2M.

| Pha | Nội dung | Policy mới | Tập (N = 1M) | Tập (N = 2M) | CPU-giờ (1M) | CPU-giờ (2M) | Trạng thái |
|---|---|---|---|---|---|---|---|
| P0 | Test mới, khả thi 3 sim, run thăm dò cf 2M | (1 thăm dò) | 1 020 | 1 020 | 1,6 | 1,6 | bắt buộc |
| P1 | Train 3 sim × 5 seed + validation chọn checkpoint | **15** | 2 250 | 4 500 | 14,8 | 29,6 | bắt buộc |
| E1 | Ma trận chính + DYN + Mellinger | — | 5 184 | 5 184 | 2,1 | 2,1 | bắt buộc |
| E2 | Độ nhạy 7 cơ chế trên sim nguồn + Mellinger 3 sim | — | 8 694 | 8 694 | 2,8 | 2,8 | bắt buộc |
| E2b | Chuyển chéo TOP1/TOP2 sang 2 sim đích, test_id | — | 1 800 | 1 800 | 0,6 | 0,6 | bắt buộc (v1.1) |
| **Tối thiểu (P0 + P1 + E1 + E2 + E2b)** | | **15** | **18 948** | **21 198** | **≈ 22** (≈ 11 h thực) | **≈ 37** (≈ 18 h thực) | |
| v1.2: điều chỉnh theo SPS đo (×1,3 phần train) | | | | | **≈ 27** (≈ 14 h thực) | **≈ 46** (≈ 23 h thực) | ước lượng |
| v1.2: P0b (thăm dò A, B nếu cần) | | (1–2 thăm dò) | 300–600 | 300–600 | 1,4–2,9 | 1,4–2,9 | bắt buộc |
| E2c | Tách trễ / lọc actuator | — | 2 070 | 2 070 | 0,6 | 0,6 | có điều kiện (§4.3) |
| P3 + E3 | Oracle + DR cho TOP1, TOP2 trên cf × 5 seed | 20 | 7 680 | 10 680 | 12,2 | 23,2 | có điều kiện (§4.4) |
| P3 lặp | TOP1 trên pyb × {oracle, DR} × 5 seed | 10 | 1 500 | 3 000 | 11,2 | 22,4 | tùy chọn |

Đối chiếu với review: không tính E2b, tổng tối thiểu ở 2M là 19 398 tập (khớp con số reviewer); có E2b là 21 198.

Không nhân chéo mọi chiều:
- E2 chỉ đánh giá trên sim nguồn (sàng lọc). Chuyển chéo khi cơ chế thay đổi chỉ chạy cho TOP1/TOP2 (E2b), không cho cả 7 điều kiện.
- Tương tác engine × cơ chế chỉ kiểm qua Mellinger trên cả 3 sim.
- P3 chỉ trên 2 cơ chế đã chọn bằng val.

---

## 8. Cần cài thêm trước E4 (trạng thái 27/11)

| # | Hạng mục | Trạng thái |
|---|---|---|
| I1 | `xsim_core/reference_e4.py` (họ quỹ đạo, split, hình bao có jerk, mức L2×0,8 dự phòng) + `tests/test_reference_e4.py` | **xong**, 6/6 PASS (ood_mag: cả 20 tập đánh giá đều vượt giới hạn) |
| I2 | `experiments/feasibility_e4.py` | **xong**; đã chạy pyb; mj/cf ở P0 |
| I3 | `envs/track_env_e4.py` (TrackEnvE4): ref `e4:<split>:<level>`, eval `(split, i)`, tên quỹ đạo pilot; plant theo điều kiện. TrackEnv pilot không đổi | **xong**, kiểm trên pyb |
| I4 | `profiles/cf21b_idsia_v0_e4.json` (bản sao + J_only_cf21b, kM_only_cf21b) và `xsim_core/conditions_e4.py` (10 điều kiện, gồm 2 điều kiện tách E2c) | **xong** |
| I5 | Trễ/τ của đường lệnh, hệ số drag theo điều kiện | **xong** |
| I6 | `tests/test_e4_conditions.py`: V1 I0 K1–K7 trên từng biến thể; V2 chỉ đổi đúng tham số khai báo; V3 trễ/α của đường lệnh; V4 env; V5 cổng bắt lỗi (dựng plant A, kiểm như B → phải FAIL, 5 cặp) | **xong**; pyb PYB + DYN đạt hết; mj, cf chạy ở P0 (sandbox không có) |
| I7 | `experiments/train_track_e4.py` (PPO/chuẩn hóa như pilot) + `experiments/select_ckpt.py` (SEL §5.2, quy tắc số bước §5.3, validation tất định với thống kê của checkpoint) + `tests/test_select_ckpt.py` | **xong**; test SEL 8/8 PASS. Phần SB3 chưa chạy được trong sandbox → smoke ở P0 (giai đoạn S) |
| I8 | `experiments/eval_e4.py`: nhóm, điều kiện, Mellinger, ghi dần + resume, cổng phủ | **xong**, kiểm trên pyb (128/128, chạy lại không trùng) |
| I9 | `stats_e4.py`: tổng hợp theo seed, bootstrap, Δ_M, G, Rec, Holm, bản phạt 0,5 m | chưa — cần trước phân tích E1/E2, không cần cho P0 |
| I10 | DR theo episode trên cf (P3) | **chưa xác định chi phí**; kiểm trước P3 |
| I11 | Notebook `e4_p0_v1_1.ipynb` (T → F → S → PROBE) | **xong**; notebook P1/E1/E2 làm sau khi có kết quả P0 |
| I12 (v1.2) | `train_track_e4.py --ppo-config {v11,A,B} --lr-horizon` + `LinearGlobalLR` + mô tả PPO dạng dữ liệu; `tests/test_ppo_v12.py` (P1 lịch LR, P2 resume + LR sau resume + fingerprint, P3 dừng sớm theo KL, P4 cấu hình B) | **xong**; P1 đạt trong sandbox; P2–P4 cần SB3 → chạy ở P0b (giai đoạn K) |
| I13 (v1.2) | Notebook `e4_p0b_v1_2.ipynb` (K → PROBE-A → PROBE-B nếu A STOP → quyết định) | **xong** |

## 9. Phép kiểm nhỏ

| Phép kiểm | Mục đích | Trạng thái |
|---|---|---|
| Lưới step × clip/không clip (pyb, 3 policy pilot, seed khởi tạo 0–2) | Kiểm nhận định clip; tách sơ bộ gia tốc và jerk | **đã chạy** (`../protocol_v1/diag/step_grid_pyb.csv`) |
| Khả thi L2/L3 trên pyb | Chọn mức giới hạn | **đã chạy** (`../protocol_v1/diag/feas/`) |
| Test reference_e4 | Tính đúng của split và hình bao | **đã chạy**, 6/6 |
| Khả thi L2 trên mj, cf | Hoàn tất quy tắc §2.4 | cần chạy (P0-F) |
| I0 trên biến thể mới (I6) | Can thiệp có thật sự vào plant không | cần chạy |
| Run thăm dò cf 2M (P0-PROBE) | Chốt N theo §5.3 (có ngưỡng tuyệt đối, dừng nếu chưa học được); đo SPS với bộ sinh mới | cần chạy (≈ 1 h) |
| DR trên cf có phải biên dịch lại không (I10) | Chi phí P3 | cần chạy trước P3 |

Không cần chạy lại I0 gốc, replay hay pilot.

---

## 10. Quyết định còn mở và giới hạn

1. **N (1M hay 2M), hoặc dừng:** theo quy tắc §5.3 sau P0-PROBE.
2. **TOP1, TOP2:** theo val ở E2 (§4.4).
3. **Hiệu chuẩn ước lượng** (khác oracle): chưa xác định có làm trong v1.
4. **Nguyên nhân thất bại step:** chưa xác định (gia tốc, jerk, jerk gián đoạn hay phản ứng với a_ref). Phép kiểm sau P1:
   - so step bậc 5 với bậc 7 ở cùng đỉnh a và j;
   - cho policy quan sát a_ref = 0.
   Kết quả chỉ báo như phân tích phát triển.
5. **Rung lệnh của Mellinger cmd100:** chưa xác định nguyên nhân (§1). Có thể bổ sung một baseline đã tune ở bản sau; không đưa vào v1. So sánh RL với điều khiển cổ điển trong tài liệu thường bất đối xứng (gain cổ điển tune cho hover rồi dùng cho bay nhanh; thiếu feedforward); khi làm đối xứng thì chênh lệch thu hẹp nhiều (Leveling the Playing Field, 2025). → Trong E4, Mellinger chỉ là **đối chứng "không học" cho độ nhạy cơ chế**, không dùng để kết luận RL tốt hơn.
6. **Lệch roll/pitch trong replay:** chưa xác định nguyên nhân; chưa dùng làm cơ chế.
7. **Phạm vi của kết luận về cơ chế: điều khiển cấp motor.** E4 dùng action `cmd` (lệnh motor). Tài liệu cho thấy độ nhạy cơ chế phụ thuộc mức trừu tượng của action: với lệnh cấp motor/RPM, bỏ mô hình trễ rotor làm policy thất bại khi bay thật (Learning to Fly in Seconds, ablation 0/10); với CTBR (có vòng điều khiển trong), hằng số thời gian motor có độ nhạy thấp và DR không giúp (SimpleFlight). → Kết luận E4 chỉ áp cho cấp motor; mở rộng sang CTBR là hướng sau, không thuộc v1.2.
8. **Ngoài phạm vi:**
   - trạng thái hoàn hảo (không nhiễu cảm biến, không ước lượng trạng thái);
   - không có gió, hiệu ứng mặt đất hay downwash;
   - một khung xe.
   Suy rộng ra bay thật cần giai đoạn sim-to-real (melon) sau E4.
9. **Pilot v2** được giữ nguyên làm kết quả phát triển: thất bại step, suy giảm cuối train của pyb, ma trận matched gần phẳng.

---

## 11. Thay đổi so với v1 (review 26/11)

| # | Review | Đánh giá | Sửa ở v1.1 |
|---|---|---|---|
| R1 | L2 phải dùng chung một mức cho cả ba sim | Đúng | §2.4: một mức chung; L2 × 0,8 áp cho toàn chiến dịch và kiểm lại cả ba sim; không đạt nữa → dừng P0 |
| R2 | ood_shape chưa đủ khác train để gọi là họ hình dạng mới | Đúng: helix/liss3 là elip + z và sin với tỉ lệ cố định; sines train có một sóng chiếm tới ≈ 82 % biên độ (p90) và z tới 0,3 m | §2.3, §3: đổi tên **struct_holdout** (bộ cấu trúc/tần số giữ riêng), không gọi OOD; chỉ ood_mag là OOD (kiểm lại 20/20 vượt giới hạn) |
| R3 | E2 chỉ đo độ nhạy trên sim nguồn, chưa kiểm chuyển chéo | Đúng | §4.3: E2 giữ làm sàng lọc; thêm **E2b** (TOP1/TOP2 trên 2 sim đích, test_id, 1 800 tập) |
| R3b | act_none/act_slow đổi cùng lúc trễ và τ | Đúng | §4.3: chỉ kết luận "động học actuator"; thêm **E2c** có điều kiện để tách |
| R4 | Quy tắc 1M/2M thiếu điều kiện "đã học được" | Đúng: nếu completion đều 0 thì quy tắc tương đối vẫn chọn 1M | §5.2–5.4: hàm SEL duy nhất, ngưỡng tuyệt đối 0,95, dừng nếu 2M chưa đạt, dung sai 2 % so với min toàn tập, chọn muộn nhất, validation tất định với thống kê chuẩn hóa của checkpoint |
| R5 | Câu "1,24σ" không phải power | Đúng | §6: bỏ; ghi chưa phân tích power, tính sau P1 từ phương sai seed |
| R6 | Oracle không bảo đảm là trần | Đúng | §4.4, §6: gọi là baseline biết đúng plant; chỉ diễn giải Rec khi Gap_nom dương và CI loại 0; báo nguyên giá trị |
| R7 | Manifest chưa tách validation theo N | Đúng | Manifest v1.1: cột `n_eval_1M`, `n_eval_2M`; tổng §7.2 |

Thêm (không do review, đánh dấu để minh bạch): §5.4 — run có comp(SEL) < 0,95 được gắn cờ nhưng vẫn giữ trong phân tích; không chạy lại, không thay seed.

---

## 12. Thay đổi so với v1.1 (sau P0 STOP + review partner 27/11)

| # | Nội dung | Đánh giá | Sửa ở v1.2 |
|---|---|---|---|
| Q1 | Giữ L2 và các quy tắc; chỉ ổn định PPO | Đồng ý (Mellinger 30/30 val, gồm sines) | §5.7, D10 |
| Q2 | Viết chẩn đoán PPO thận trọng | Đúng | §5.7 "Thận trọng" |
| Q3 | target_kl 0,02 dừng ở KL > 0,03, không giữ KL < 0,02; 0,01–0,02 không phải chuẩn bắt buộc | Đúng | §5.7 |
| Q4 | Lịch LR phải theo bước toàn cục, horizon 2M, chung cho thăm dò và E4; resume đúng lịch, LR không âm | Đúng: lịch theo ngân sách từng run làm checkpoint 1M của run 2M có LR 1,5e-4 trong khi run 1M có LR 0 | `LinearGlobalLR`, §5.7 |
| Q5 | Fingerprint ghi mô tả lịch bằng dữ liệu, không ghi chuỗi callable | Đúng (địa chỉ hàm đổi giữa tiến trình → resume báo khác) | `ppo_config()` trả mô tả dữ liệu |
| Q6 | A/B chạy mới, thư mục riêng, cùng seed 100; kiểm nhỏ trước | Đúng | `tests/test_ppo_v12.py`, notebook P0b |
| Q7 | Chạy A trước; B chỉ khi A STOP; chưa hứa 1,5 giờ | Đồng ý | §5.7; notebook tự chạy B khi A STOP |
| Q8 | Cả hai STOP → dừng chẩn đoán, không kết luận quỹ đạo/sines | Đồng ý | §5.7 |
| — | Ngân sách theo SPS đo 424 | thêm | §7 |
| — | Phạm vi cấp motor; Mellinger chỉ là đối chứng không học (tài liệu) | thêm | §10 |

### Tài liệu tham khảo dùng trong v1.2
- Stable-Baselines3, PPO docs (`target_kl`: clipping không đủ ngăn cập nhật lớn).
- An Empirical Investigation of Early Stopping Optimizations in PPO, IEEE Access 2021.
- J. Chen et al., What Matters in Learning a Zero-Shot Sim-to-Real RL Policy for Quadrotor Control? (SimpleFlight), arXiv 2412.11764.
- J. Eschmann, D. Albani, G. Loianno, Learning to Fly in Seconds, IEEE RA-L 2024, arXiv 2311.13081.
- Leveling the Playing Field: Carefully Comparing Classical and Learned Controllers for Quadrotor Trajectory Tracking, arXiv 2506.17832.
- MuJoCo-Drones-Gym, arXiv 2606.08039 (miền DR tham khảo: motor lag 5–50 ms, latency 0–50 ms).
- Nên đọc trước P3: mô hình Crazyflie Brushless và mức DR cần thiết, arXiv 2603.05944.
