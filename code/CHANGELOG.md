# CHANGELOG

## v5 · 14/12 — G6 (Conv1D trên lịch sử lệnh motor vs MLP phẳng [SAU G5]) — vòng thực nghiệm CUỐI

- G5 (12/12, test_p7) theo quy tắc khóa: P1 ρ(T_eff, W*) = +0,61 XÁC NHẬN; P2 độ dốc +0,076/lần gấp đôi N_H XÁC NHẬN (5/5 seed); RMSE đo tăng theo N_H (2,5 → 10,9 cm).
  → đánh đổi độ bền ↔ độ chính xác; G6 hỏi: đánh đổi có do cách NỐI PHẲNG lịch sử vào lớp đầu của MLP không.
- `xsim_core/conv_extractor.py` (+ `conv_torch.py`, lớp torch ở cấp module → SB3 lưu theo tham chiếu): Conv1d(4 kênh motor → C, kernel 4, không padding, tanh) áp CHỈ lên lịch sử
  a_{t−1}…a_{t−N_H} (tensor (batch, 4, N_H), mới nhất trước), ghép s_t (21 chiều), đầu MLP 64×64; actor và critic mỗi bên một extractor.
  C chọn bằng phép tính tham số (`choose_channels`): Conv-16 = 5 kênh (19 955 tham số, +1,5 % so MLP-16), Conv-8 = 6 kênh (15 509, −0,3 %). Không tìm kiến trúc.
- `train_track_e4.py --extractor conv1d [--conv-channels C]`; run đặt tên `…_nominal_h{N}_cv_B_s{seed}`; `select_ckpt.py` ghi meta extractor + method `_cv`.
- `policy_io.py`: export lưu conv_W/conv_b; NumpyPolicy chạy Conv bằng numpy (float64). MLP: file export và đầu ra GIỮ NGUYÊN BIT (test).
- `stats_e4.parse_source`: nhãn nguồn `…_h16_cv` không còn làm train_cond lệch (lỗi bắt được bằng dữ liệu giả TRƯỚC khi có dữ liệu thật).
- Split mới `test_p8` (mã 12), KHÓA, `--unlock-test-p8`.
- `experiments/stats_g6.py` (khóa trước khi mở test_p8): họ chính Conv-16 vs MLP-16, Holm 2 — TC1 RMSE đo ở ô (d=1, τ=30), TC3 vùng chính xác (bay được ∧ RMSE ≤ 10 cm);
  TC2 không-kém-hơn vùng bay được (cận dưới CI > −2 ô); họ phụ Conv-8 vs MLP-8; cách đọc kết quả khóa trước (nhánh TC1✓ TC2✓ TC3✗ bổ sung lúc viết code, trước dữ liệu).
  Phụ lục C: 6 nhãn MLP trên pyb và mj (mô tả). Ngưỡng 10 cm có nguồn gốc post-hoc từ G5, khóa trước trên split mới.
- `tests/test_g6.py` 40/40 (+3 với --smoke: train Conv thật 2048 bước trên pyb): extractor khớp vòng lặp tay; torch float64 ↔ numpy 8e-17; SB3 float32 ↔ numpy 8e-8 (1000 vector);
  tính cục bộ theo thời gian; kênh motor; tham số công thức = torch; thứ tự lịch sử của env; MLP không đổi bit; stats giả (dịch biên / đánh đổi / không khác / chỉ chính xác điểm đo /
  RMSE không xác định / thiếu seed / actor lệch / sai N_H / sai split / tham số lệch).
- `make_nb_g6.py` → `g6_conv.ipynb` + `g6_bundle.zip`: train 10 run Conv (1M), chốt 40 actor, mở test_p8 một lần (cf 8 nhãn), thống kê chính, phụ lục C (pyb, mj), thống kê cuối.

## v5 · 12/12 — G5 (quy luật độ dài lịch sử theo độ chậm motor [SAU G4c])

- G4c (12/12, test_p6) theo quy tắc khóa: C1 XÁC NHẬN (cái giá RMSE 3,7 → 1,0 cm khi train 2M); C2 KHÔNG XÁC NHẬN (vùng h8_2M − h1_2M +1,4, 3/5 seed).
  → ngân sách train là trục đánh đổi độ chính xác ↔ độ bền; G5 cố định ngân sách 1M.
- Split mới `test_p7` (mã 11), KHÓA, `--unlock-test-p7`.
- `experiments/stats_g5.py` (khóa trước khi mở test_p7): P1 ρ_Spearman(T_eff = 10d + τ, W* = N_H nhỏ nhất bay được) > 0 (bootstrap seed);
  P2 độ dốc completion TB lưới theo log2 N_H > 0 (t một mẫu); Holm 2. Mô tả: vùng, RMSE, tỉ số phủ k = W/T_eff.
- `tests/test_g5.py` 11/11 (quy luật giả → xác nhận; không quy luật → không; W*, ρ khớp tính tay; thiếu/lệch/sai split → FAIL).
- `make_nb_g5.py` → `g5_law.ipynb` + `g5_bundle.zip`: train N_H ∈ {2,4,12,16} × seed 100–104 (1M), h1/h8 = actor G3.

## v5 · 11/12 tối — G4c (train đủ 2M + test_p6 [SAU G4])

- G4 (11/12, validation) theo quy tắc khóa: cơ chế M1/M2 đạt; X1/X2 đạt; engine đồng nhất; D1: nom_h8 chưa hội tụ ở 1M → G4c.
- `xsim_core/reference_e4.py`: split mới `test_p6` (mã 10; 9 = feas đã dùng). `experiments/eval_e4.py`: test_p6 30 tập, KHÓA, `--unlock-test-p6`.
- `xsim_core/provenance.py` + `train_track_e4.py --accept-code-from <sha>`: resume được run tạo bằng code cũ CHỈ khi code_sha256 là trường
  duy nhất khác và bằng sha khai báo; ghi `code_change_accepted` vào resume_log.
- `experiments/resume_gate_g4c.py`: cổng trước khi train tiếp — xuất lại actor từ ckpt 1003520 bằng code mới phải BẰNG ĐÚNG policy.npz G3;
  chạy lại 30 tập val phải trùng completion từng tập (|ΔRMSE_pad| ≤ 1 mm); fingerprint chỉ khác ở code.
- `experiments/stats_g4c.py` (khóa trước khi mở test_p6): C1 cost(1M) − cost(2M) > 0 (cost = rmse_c thật-đo h8 − h1), C2 vùng h8_2M − h1_2M > 0
  (Holm 2); phụ S1–S3 (Holm 3). `tests/test_g4c.py` 16/16.
- `make_nb_g4c.py` → `g4c_train2m.ipynb` + `g4c_bundle.zip`. G3 trên Drive chỉ đọc (chép sang G4C rồi mới train tiếp).

## v5 · 11/12 — G4 (cơ chế + chéo simulator + chẩn đoán RMSE [SAU G3b]): chỉ validation, không train, không mở test

- G3b (10/12) theo quy tắc khóa: H2 XÁC NHẬN (nom_h8 − nom_h8m vùng +5,2 [3,8; 6,6], p_Holm 0,006; nom_h8m − nom_h1 −0,2).
- Phản biện bên ngoài (11/12): (i) chưa có bằng chứng cơ chế, (ii) cái giá RMSE 2,3 → 5,6 cm, (iii) chéo sim mới 3 điểm neo. G4 trả lời cả ba, chỉ trên dữ liệu validation.
- `experiments/probe_g4.py`: probe ridge từ lớp ẩn cuối (và từ đầu vào) → trạng thái motor đang áp. Đích chính `resid` = lệnh đang áp trừ phần
  suy ra tuyến tính từ a(t−1) (gap = u − c bị loại khỏi kiểm định vì một phần tầm thường). val_p4, cf, 24 điểm × 12 tập, chia train/test theo tập.
- `experiments/diag_g4.py`: chẩn đoán RMSE từ log val đã có (đường RMSE theo checkpoint, da_rms, act_sat_frac).
- `experiments/stats_g4.py` (khóa trước khi chạy): họ M Holm 2 phép (R² resid lớp ẩn: h8 − h1, h8 − h8m); họ X Holm 2 phép (vùng h8 − h1 trên pyb, mj; val_p4 20 tập);
  X0 cf mô tả; đồng nhất engine (|Δcomp| ≤ 0,05, CI Δvùng ⊂ [−2; 2]); D1 chưa hội tụ (≥ 4/5 seed giảm 800k→cuối và trung vị ≥ 10 %) → khuyến nghị G4c (train tiếp tới 2M).
- `tests/test_g4.py` 17/17 (env giả có motor lag + trễ; đáp án biết trước; không hiệu ứng → không xác nhận; thiếu actor / sai split / actor lệch → FAIL; mã không nhắc split test).
- `make_nb_g4.py` → `g4_mech.ipynb` + `g4_bundle.zip`.

## v5 · 10/12 — G3b (xác nhận cơ chế [SAU G3]): split test_p5, stats_g3b, notebook 1 phiên

- G3 (10/12) theo quy tắc khóa: H1 XÁC NHẬN (vùng +5,0 [3,8; 6,2], 5/5, p_Holm 0,004); rmse_c thật-đo 2,30 → 5,65 cm. Đánh giá: `g3-xe-b/v1/colab_results/G3_danh_gia.md`. test_p4 đã dùng.
- Partner chỉ ra: G3 không có đối chứng lịch sử hover → chưa tách "nội dung lịch sử" khỏi "đầu vào dài hơn". G3b trả lời câu này.
- `reference_e4.SPLIT_CODE["test_p5"] = 8` (split mới, cùng phân phối train); `eval_e4`: nhóm test_p5 (30 tập), khóa, `--unlock-test-p5`. Các split cũ không đổi.
- `experiments/stats_g3b.py` (khóa trước khi mở test_p5): 3 nhánh nom_h1, nom_h8 (actor G3 dùng lại, sha256 = G3_FROZEN), nom_h8m (mới); họ chính Holm 2 phép nom_h8 − nom_h8m (vùng, completion TB); H2 xác nhận khi CI vùng > 0, ≥ 4/5 seed dương, p_Holm < 0,05; họ phụ Holm 3 phép (lặp H1 trên test_p5, nom_h8m − nom_h1, rmse_c thật-đo).
- `tests/test_stats_g3b.py` 12/12 (đáp án biết trước; không hiệu ứng → không xác nhận; thiếu seed/tập, actor lệch, sai split → FAIL; test_p5 khác nội dung mọi split cũ; eval khóa test_p5).
- `make_nb_g3b.py` → `g3b_confirm.ipynb` + `g3b_bundle.zip`. Smoke mở khóa test_p5 đầu-cuối: chỉ Mellinger, pyb, 1 điểm (30/30 tập) — không có policy nào, không chọn gì.

## v5 · 09/12 — G3 (xác nhận [SAU G2]): stats_g3, notebook 2 phiên, chốt actor trước khi mở test_p4

- G2 (08/12) theo quy tắc khóa: D1 đạt (sát ngưỡng), D2 không đạt (DR đo phủ 19,5/24 nhưng rmse_c thật-đo 9,4 cm), D3 hợp lệ nhưng không mở rộng vùng → cấu hình G3 = nom_h8. Đánh giá: `g2-xe-b/v1/colab_results/G2_danh_gia.md`.
- `experiments/stats_g3.py` (quy tắc khóa trước khi mở test_p4): seed mới 100–104; họ chính Holm 3 phép (nom_h8 − nom_h1: vùng, completion TB lưới, rmse_c thật-đo); H1 xác nhận khi CI vùng > 0, ≥ 4/5 seed dương, p_Holm < 0,05; họ phụ Holm 3 phép (drm_h8 vùng & rmse_c, oracle_slow_h8 tại d2/τ60); khả thi góc chậm ≥ 0,95; khối mô tả 3 điểm neo trên pyb/mj; cổng dữ liệu + kiểm actor với `G3_FROZEN.json`.
- `tests/test_stats_g3.py` 10/10 (dữ liệu giả có đáp án; không hiệu ứng → không xác nhận; thiếu seed / thiếu tập / actor lệch → FAIL).
- `stats_g1.regions(n_ep=…)`, `figure(split=…)`: tham số hóa cho test_p4 (30 tập); số liệu G1/G2 không đổi (test G1/G2 vẫn 10/10).
- `make_nb_g3.py` → `g3_confirm.ipynb` + `g3_bundle.zip`: kiểm G2 chọn nom_h8 → kiểm trước → 20 run → nạp checkpoint thật + chốt sha256 → mở test_p4 (16 200 tập) → stats_g3. Kiểm mở khóa test_p4 đầu-cuối trên pyb (30/30 tập).

## v5 · 08/12 tối — G2 (sàng lọc tiếp [SAU G1]): DR theo khoảng đo, đối chứng lịch sử hover, RPM trong quan sát

Mọi tùy chọn mới mặc định tắt; `test_g2_obs` O1: mặc định (N_H = 1) và N_H = 8 **bit-trùng code trước G2** (pyb, 3 điều kiện gồm DR cũ).

| Thay đổi | Chi tiết |
|---|---|
| `TrackEnvE4(hist_mode="hover")` | Cùng kích thước lịch sử, phần a_{t−2}…a_{t−N_H} luôn = action hover → đối chứng "thông tin" vs "đầu vào dài hơn" (kiêm N_H = 1 train lại cùng lượt phần mềm) |
| `TrackEnvE4(obs_rpm=True)` | +4 chiều RPM rotor đang áp vào sim (sau trễ + lọc), rpm/rpm_hover − 1; = 0 lúc reset |
| `envs.track_env_e4.obs_kw/obs_tag/obs_dim` | Một nguồn cho tham số quan sát; hậu tố tên run/method/nhãn: "" (mặc định), _h8, _h8m, _h1r, _h8r; train/select/eval/verify/stats_e4 dùng chung |
| `conditions_e4.DR["dr_act_meas"]` | Trễ {1, 2} (50/50) × τ U[30, 60] ms — từ actuator thật-đo tới Crazyflow-native; `DR_VAL_GRIDS` theo miền (dr_act_meas: 4 góc hộp đo; dr_act_common giữ 5 điểm v1.3) |
| `experiments/stats_g2.py` | Quy tắc khóa trước: D1 thông tin lịch sử (h8 − h8m ≥ 2 điểm ở cả 2 seed), D2 DR đo (3 điểm neo ≥ 0,9 ở cả 2 seed + rmse_c ≤ h8 + 1 cm), D3 RPM (hợp lệ nếu completion ≥ 0,95 và rmse_c ≤ h1 + 1 cm); cấu hình G3 suy ra theo thứ tự D2 → D3 → nom_h8; từ chối tập trùng giữa thư mục |
| Test | `test_g2_obs` 8/8 (O1–O8), `test_stats_g2` 10/10, `test_g2_smoke` (SB3 + cf: train 20 480 bước → chọn ckpt → nạp thật → eval cho cả 3 nhánh; chạy trong ô kiểm của notebook) |
| `make_nb_g2.py` → `g2_screen.ipynb` + `g2_bundle.zip` | 6 run (3 nhánh × seed 0–1) → đánh giá lưới → stats_g2 gộp với đánh giá G1 trên Drive (chỉ đọc); kiểm N_H* G1 = 8 trước khi chạy |
| `stats_g1.figure` | Sắp xếp nhánh có hậu tố m/r; tiêu đề theo giai đoạn (không đổi số liệu G1) |

Kiểm tích hợp: stats_g2 trên đánh giá G1 THẬT (`ket_qua_g1.zip`) + nhánh G2 giả → chạy đúng định dạng.

## v5 · 08/12 sáng — sửa ngưỡng parity khi chọn checkpoint [SAU G1, lượt 1]

- Lượt G1 đầu (07/12 tối): 4/6 run (N_H 4, 8) xong; 2 run N_H 16 **train đạt** (1M bước, gương 35/35, parity export lúc train 8,9e-7 / 9,0e-7) nhưng `select_ckpt` dừng ở ckpt 800k (s0) / 600k (s1) vì `assert par < 1e-6`: parity đo được 1,02e-6 / 1,39e-6.
- Nguyên nhân: so actor SB3 (float32) với numpy (float64); với quan sát 89 chiều sai số làm tròn float32 tích lũy lớn hơn 25 chiều. Không phải lỗi export.
- Sửa: hằng số chung `xsim_core.policy_io.PARITY_TOL = 1e-5` cho cổng parity của `train_track_e4` và `select_ckpt` (action ∈ [−1, 1] nên vẫn nhỏ hơn mọi khác biệt có nghĩa ~5 bậc). Run N_H = 1 cũ đều < 1e-6 nên không bị ảnh hưởng.
- Không train lại: notebook bỏ qua 4 run đã xong, bỏ qua train của 2 run N_H 16 (result.json đủ 1M bước), chỉ chạy lại chọn checkpoint (dùng lại kết quả val đã có của các ckpt trước).

## v5 · 07/12 — G0 (định hướng lại [SAU E3]): lịch sử action, lưới actuator 24 điểm, split p4, notebook sàng lọc G1

Định hướng: `D:\uav-drone-project\dinh-huong\DINH_HUONG_LAI_v2_07-12.md`. Không đổi kết quả cũ; mọi thay đổi là tùy chọn, mặc định = hành vi cũ.

| Thay đổi | Chi tiết | Kiểm |
|---|---|---|
| `TrackEnvE4(act_hist=N_H)` | obs = 25 chiều cũ + a_{t−2} … a_{t−N_H} → 25 + 4(N_H − 1); reset = action hover; N_H = 1 không thêm khóa vào describe() | `test_act_hist` H1 **bit-trùng code trước G0** (pyb, 3 điều kiện gồm DR); H2 động học/reward không đổi; H3 nội dung lịch sử đúng (có clip) |
| Lưới actuator | `conditions_e4.ACT_GRID` = `g_d{0..3}_t{00,15,30,45,60,80}`; `ANCHORS` thật-đo g_d1_t30, Crazyflow-native g_d1_t60 / g_d2_t60 | H6; `test_e4_conditions` mở rộng cho lưới |
| Split | `val_p4` (mã 6, 20 tập/điểm), `test_p4` (mã 7, 30 tập, **khóa**, `--unlock-test-p4`) | H7 (nội dung khác val/test_id/test_p3; test_p4 bị từ chối khi chưa mở) |
| train/select/verify/eval | `--act-hist`; tên run `…_{cond}_h{N}_B_s{seed}`; method `ppo_B_h{N}`; meta `act_hist`; eval dựng env theo N_H của policy, từ chối trộn N_H; nhãn nguồn `…/{cond}_h{N}/s{seed}`; `stats_e4.parse_source` bỏ hậu tố `_h{N}` | tích hợp: eval 2 policy giả N_H = 8 trên 24 điểm (960/960 tập); trộn N_H → exit 2 |
| `experiments/stats_g1.py` + `tests/test_stats_g1.py` | vùng bay được (số điểm completion ≥ 0,9), quy tắc chọn N_H* khóa trước, cổng sàng lọc H1 (+2 điểm ở cả 2 seed), báo oracle-slow, hình lưới | 10/10 trên dữ liệu giả có đáp án |
| `make_nb_g1.py` → `g1_screen_act_hist.ipynb` + `g1_bundle.zip` | kiểm trước → 6 run N_H ∈ {4,8,16} × seed {0,1} → đánh giá lưới (gồm 5 P1 + 5 DR cũ, chỉ đọc) → N_H* → oracle-slow N_H* × 2 seed × 2M → báo cáo | ast 17 ô |

Sandbox: drive_io 7/7, stats_gates 9/9, stats_e4 7/7, stats_p3 10/10, stats_g1 10/10, select_ckpt 8/8, eval_identity 6/6, dr_e4 7/7, act_hist 7/7 (pyb). Cần SB3/cf (chạy trong notebook): mirror_train, ppo_v12, e4_conditions đủ 3 sim, act_hist trên cf.

## v5 · 28/11 khuya — sửa lưu kết quả (duyệt partner 28/11 tối) + protocol v1.3.1 + notebook chiến dịch P3 — chưa train P3

| Mục partner | Thay đổi | Kiểm |
|---|---|---|
| A. Mã thoát | `train_track_e4`: `exit_code` = 1 nếu cổng train lỗi, **3** nếu cổng đạt nhưng gương cuối chưa đủ, 0 khi cả hai đạt | M2 (exit 3) |
| B. Checksum | `result.json` ghi **một lần, trước** khi đồng bộ cuối; trạng thái gương nằm ở `mirror_log.json` riêng (cũng ghi trước); `mirror_final_ok` chỉ giữ trong bộ nhớ | M1 (sha cục bộ = gương) |
| C. Mount | `drive_io.assert_mounted` trước mkdir, trước từng file, trước ghi manifest; `sync --require-mount`; train tự bật khi gương nằm dưới `/content/drive` | D-tests, M2 |
| Phục hồi | `drive_io.restore_run`: chỉ nhận gương có `SYNC_OK.json`, đích phải trống/mới, so sha256 từng file, lỗi thì xóa bản dở; CLI `restore` | D-tests, M3 (resume 20 480 → 40 960) |
| Test | `tests/test_mirror_train.py` M1–M3 (cần SB3 + cf; thiếu thì FAIL rõ ràng, không traceback) | chạy trong notebook P3 |
| Protocol | `e4-xe-b/protocol_v1_3_1/E4_PROTOCOL_v1_3_1.md`: loss L = RMSE_pad hoặc 1 − completion; Gap_nom, Rec_DR từ hiệu trung bình, bootstrap cặp theo seed, chỉ diễn giải khi CI mẫu số > 0, không cắt; họ Holm chính 4 so sánh; 3 sim đích = đo lặp trên 5 seed; sửa diễn đạt 50 Hz | — |
| Notebook | `make_nb_e4_p3.py` → `e4_p3_campaign_v1_3_1.ipynb` + `e4_p3_bundle.zip`: kiểm trước chiến dịch (lưu theo hash code), phục hồi từ Drive, 15 run DR trước, tối đa 2 tiến trình, chọn checkpoint ngay, đồng bộ từng run, ước thời gian còn lại sau mỗi run; không mở test_p3 | — |

Sandbox: drive_io 7/7, stats_gates 9/9, stats_e4 7/7, select_ckpt 8/8. Các test cần simulator/SB3 (dr_e4, e4_conditions, eval_identity, mirror_train, ckpt_load) chạy ở ô kiểm của notebook.
Bổ sung cùng tối: `experiments/stats_p3.py` (họ chính 4 phép, họ phụ 14 phép Holm riêng, Rec_DR tỉ số trung bình + bootstrap ghép cặp theo seed, cổng dữ liệu, kiểm actor với `P3_FROZEN.json` theo sha256) + `tests/test_stats_p3.py` (10/10, dữ liệu giả có hiệu ứng biết trước). Notebook gộp thành `e4_p3_campaign_e3_v1_3_1.ipynb`: kiểm trước chiến dịch thêm stats_p3, e4_conditions, eval_identity, ppo_v12; sau chiến dịch nạp checkpoint thật 15 run, chốt 20 actor, rồi mở test_p3 chạy E3 (19 job, 6 990 tập, đồng bộ từng job, phục hồi được) và stats_p3. `test_mirror_train`: thiếu SB3/cf → FAIL rõ ràng.

## v5 · 28/11 tối — kết quả Q5 + smoke P3; sửa nhỏ stats_e4
- Smoke P3 (bundle ab80c969…, code 54cedd65…): mọi cổng đạt trên Colab (e4_conditions 26/26 đủ 3 sim), DR rút đúng phân phối, resume + nạp checkpoint thật đạt.
- Q5: 3 276 tập trùng khóa với E1/E2/E2c cho kết quả giống hệt bit.
- `stats_e4.e1`: báo NO_DATA khi không có dữ liệu chéo sim (trước đây báo OK với 0 cặp). Bundle sau sẽ gồm sửa này.
- Kết quả và đánh giá: `e4-xe-b/p3_v1_3/colab_results/`.


## v5 · Protocol v1.3 (P3) + sửa cổng còn sót (duyệt partner 28/11 chiều) — chưa train P3

Quyết định partner: Q1 = 1A (TOP1 act_slow + TOP2 act_none), Q2 = 2B (một DR chung), Q2b (trễ {0,1,2} mỗi mức 1/3, τ ~ U[0, 60] ms, độc lập, mỗi episode),
Q3 = 4C (DR chọn checkpoint trên lưới 5 điểm × 30 val, ≥ 143/150; oracle trên plant của nó), Q4 (test_p3 mới, khóa), Q5 (chẩn đoán có mục tiêu).
Protocol: `e4-xe-b/protocol_v1_3/E4_PROTOCOL_v1_3.md`. P1 và mọi kết quả E4 giữ nguyên.

| Hạng mục | Thay đổi | Kiểm |
|---|---|---|
| DR | `conditions_e4`: `DR["dr_act_common"]`, `draw_actuator`, lưới `DR_VAL_GRID` (thêm act_d0_t60, act_d2_t0); `TrackEnvE4` rút trễ/τ mỗi reset (sau quỹ đạo và trạng thái đầu), dựng lại hàng đợi trễ + bộ lọc, ghi `dr_delay`/`dr_tau` vào info và Monitor | `tests/test_dr_e4.py` DR1–DR7 (pyb) |
| Oracle | dùng điều kiện cố định đã có (`--cond act_slow` / `act_none`); meta actor có `role` = nominal / oracle / dr | — |
| Chọn checkpoint DR | `select_ckpt`: DR chấm val trên lưới 5 điểm (150 tập), SEL trên tổng; `per_point` completion từng điểm | test_select_ckpt |
| test_p3 | `SPLIT_CODE["test_p3"] = 5`; `split_fingerprint` = 58941360…; `eval_e4` từ chối nhóm test_p3 nếu thiếu `--unlock-test-p3` | thủ công (exit 2) |
| A. Đồng bộ | `sync_dir`: nguồn phải tồn tại và có file (không công nhận 0/0), `required` phải có ở nguồn và lên đích; `check_mount` đòi `/content/drive` là điểm mount thật; `train_track_e4 --mirror` đồng bộ sau MỖI checkpoint và khi xong, ghi kết quả vào result.json | `tests/test_drive_io.py` D1–D5 |
| B. Checkpoint | `inventory_ckpts` ghi rõ là kiểm nhanh; thêm `verify_ckpt_load` (nạp SB3 + VecNormalize thật, số bước, obs/action, predict) | `tests/test_ckpt_load.py` (cần SB3, chạy trong smoke) |
| C. TOP | `--select-top` FAIL khi bộ sàng lọc thiếu điều kiện; `--screen-subset` cho phân tích bộ con (trạng thái SUBSET, p3 = False); mốc val kiểm ghép **từng tập** (không đếm cứng 30) | `tests/test_stats_gates.py` G8 |
| D. Windows | test chuẩn hóa dấu phân cách đường dẫn; `read_csv_safe` cho CSV rỗng / chỉ "\r\n" | G3, G9 |
| E. Chẩn đoán | `eval_e4`: `rmse_pre0`, `max_err_pre0` (từ 0 s tới trước bước rơi); `--trace` lưu chuỗi thời gian (p, p_ref, action, RPM, góc, nghiêng, ω, trễ/τ) | hồi quy pyb |

Hồi quy: thống kê E4 chạy lại bằng code mới cho cùng TOP (act_slow, act_none), 450 tập danh định val cho 15 actor. Đánh giá pyb s0 (standard, nominal + act_slow): RMSE_pad lệch ≤ 1e-16 so với Colab.
Notebook (bundle `e4_v13_bundle.zip`): `e4_q5_diag_v1_3.ipynb` (chẩn đoán Q5), `e4_p3_smoke_v1_3.ipynb` (cổng + smoke P3 + đo ngân sách).


## v5 · Sửa theo duyệt partner 28/11 (định danh actor, resume, cổng thống kê, lưu Drive) — không train lại, không đánh giá lại

Code trước khi sửa vẫn nằm trong `e4-xe-b/p1e_v1_2/bo_sung/e4_p1sup_bundle.zip` (code 06d110f7). Kết quả P1/E1/E2/E2b/E2c giữ nguyên.

| Ý partner | Đúng? | Sửa | Kiểm |
|---|---|---|---|
| A. `parse_source`/`per_seed` bỏ điều kiện train → hai actor cùng sim/seed bị gộp | **Đúng** (tái hiện: 1,00 và 0,01 → 0,5 ở code cũ). Chưa ảnh hưởng P1 (chỉ một phương pháp) | stats_e4: đơn vị = (method, train_cond, sim, engine, seed, policy_key); `train_cond` tách khỏi `cond` (điều kiện đánh giá); E1/E2/E2b tính riêng từng họ phương pháp; hai actor khác nhau cùng định danh → FAIL. select_ckpt/train_track_e4 ghi `method`, `train_cond` vào meta actor | `tests/test_stats_gates.py` G1, G2 |
| B. Resume eval_e4 không kiểm actor/cấu hình | **Đúng** | eval_e4: mỗi dòng có method, train_cond, run_id, seed, `policy_sha256` (sha256 file .npz, gồm thống kê chuẩn hóa; Mellinger = gain + mã controller) và `eval_fp` (env.describe() của plant đã dựng + level + quy ước metric + hash mã ảnh hưởng tập). Resume chỉ dùng lại khi khớp; khác actor/eval_fp hoặc CSV định dạng cũ → exit 2 | `tests/test_eval_identity.py` R1–R6 (pyb) |
| C. Cổng thống kê: một dòng nominal-val là đủ; merge không kiểm đủ cặp; không có dữ liệu = không hiệu ứng; đọc E2_top.json cũ | **Đúng cả 4** | bổ sung mốc val theo từng actor + kiểm đủ 30 tập/actor; `require_pairs` cho mọi phép ghép (thiếu → FAIL, exit 2); trạng thái OK / NO_DATA / FAIL trong `STATS_STATUS.json`; TOP luôn tính từ dữ liệu hiện tại, kèm `input_fp`; E2_top.json cũ đổi tên `.prev`, không đọc lại; TOP chỉ xếp hạng trong bộ sàng lọc 7 cơ chế (E2c không dự tuyển) | G4, G5, G6 |
| D. `drop_duplicates` che dòng mâu thuẫn | **Đúng** (code cũ giữ dòng đầu im lặng) | trùng khóa: giống nội dung → bỏ bản sao; khác metric hoặc khác eval_fp → FAIL kèm hai nguồn. Dữ liệu hiện tại: 900 dòng nominal trùng giữa E1 và E2b, giống hệt | G3 |
| E. Lỗi ghi Drive | **Đúng** | `experiments/drive_io.py`: check_mount (ghi–đọc–xóa thử, còn chỗ), sync_dir (chép + so sha256, SYNC_OK.json chỉ khi đủ, thiếu → SYNC_INCOMPLETE.json + lỗi), inventory_ckpts (cặp ckpt_N.zip + vecnorm_N.pkl dùng được). Dùng từ notebook P3 | `tests/test_drive_io.py` D1–D4 |
| 3.3 Gộp 15 run cần phân tích độ nhạy | **Đúng**; tái lập đúng số partner (khối seed: act_slow 3e-7, drag_off 0,031, J 0,216, drag_x2 0,210) | `E2_robustness.csv/.md`: t 15 actor, dấu ngẫu nhiên chính xác 15, khối theo chỉ số seed (t và dấu), số nguồn cùng dấu; Holm theo họ | G7 |
| 3.4 RMSE_pad bão hòa | **Đúng** | `E2_decomposition.csv` (hoàn tất, TTF chỉ trên tập rơi + số tập rơi, RMSE tập hoàn tất, rmse_pre, tỉ lệ bão hòa + ghi chú); Δ RMSE tập hoàn tất trong E2_sensitivity; E2b gắn cờ bão hòa. eval_e4 thêm `rmse_pre`, `term_reason`, `act_sat_frac`, `da_rms`, `omega_max` (chỉ có ở lần đánh giá mới) | regression pyb |
| 3.5 DR chưa cài | **Đúng** (`--cond act_slow` = oracle, plant cố định) | Chưa implement — chờ chốt miền DR | — |
| 3.6 §4.4 mô tả miền DR hai cách | **Đúng** | Nêu lựa chọn trong `protocol_v1_3_draft/E4_P3_PHU_LUC_du_thao.md`, không tự chọn | — |

Thay đổi có thể thấy trong số: `p_holm` của E2 nay tính trong họ 7 cơ chế sàng lọc (E2c là họ riêng). Bản thống kê cuối 28/11 tính Holm trên 9 điều kiện (gồm E2c) → p Holm cũ hơi lớn hơn. Mọi trung bình/CI không đổi (lệch ≤ 1e-16).
Hồi quy eval_e4 mới trên pyb s0 + Mellinger (test_id, standard): cùng hoàn tất/số bước; RMSE lệch ≤ 1,2e-6 m so với Colab (khác nền tảng), ≤ 1e-15 trên standard.
Thống kê chạy lại bằng dữ liệu có sẵn: `e4-xe-b/p1e_v1_2/bo_sung/colab_results/STATS3_cong_du_lieu/`.


## v5 · Train pilot v2: sửa theo review 26/11 (trước lượt Colab dài)

| Ý review | Sửa | Kiểm |
|---|---|---|
| `test_trace` Crazyflow rơi xuống sàn (plant conv, không reset, hở vòng 2 s) | plant xe B, reset hover 1 m + rotor hover, kích thích ±0,2 % trong 1 s; điều kiện fixture (z > 0,5 m, nghiêng < 30°) kiểm riêng; ngưỡng validate giữ nguyên | PYB/DYN: z ≥ 0,986 m, nghiêng 11°, validate đạt |
| B0 `KeyError: 't'` (Monitor `override_existing=False` trên file mới → không header) | Monitor mỗi đoạn train một thư mục `monitor/segNNN/`, file mới có header; chỉ số đoạn = số thư mục đã có (đoạn bị ngắt không bị ghi đè) | `tests/test_train_utils.py` U1 |
| Thứ tự episode sai sau resume (t đếm lại); `latest_ckpt` lấy zip thiếu vecnorm | đọc theo đoạn → t; chỉ nhận cặp ckpt + vecnorm đầy đủ, ghi nguyên tử (tệp tạm + os.replace), nạp lỗi → lùi cặp trước; có checkpoint mà không cặp nào nạp được → dừng (không train lại từ đầu); luôn lưu cặp ở bước cuối | U2 |
| Notebook dùng kết quả cũ; smoke lẫn cổng reward | `result.json` cũ bị xóa khi bắt đầu; notebook bắt buộc exit 0, đúng một result, cùng code_sha256 bundle, ghi sau thời điểm khởi chạy, đủ bước; `--smoke` = cổng đường ống (không đòi reward tăng); B0 thêm thử resume 2 048 → 4 096 | notebook v2 |
| `eval_track` không chặn thiếu sim; tập rơi muộn có RMSE ≈ 0 | cổng phủ đủ (mặc định 225 PPO + 75 Mellinger), thiếu → exit 1; metric: tỉ lệ hoàn tất, RMSE trên tập hoàn tất (NaN nếu rơi), thời điểm rơi, RMSE horizon 10 s lấp 1 m sau khi rơi, coverage; baseline cũng có metric này | `tests/test_eval_track.py` E1–E5 (E5: thiếu MuJoCo → 30/60, exit 1) |
| Gợi ý: đo một nguồn 50–100 nghìn bước trước khi mở 3 × 1 triệu | B0b: mỗi nguồn tới 50 000 bước (chính run đó), in ước lượng; notebook DỪNG cho tới khi đặt `RUN_FULL = True`; B1 resume tới 1 triệu | — |
| Cách gọi controller | `cmd100` = baseline so công bằng với RL; `direct500_lag` = đối chứng chẩn đoán, chưa phải cận trên; `thrust2torque` = giữ phân bổ lệnh của firmware, không phải phép đảo đã hiệu chuẩn | docstring |
| T/W thực tế qua đường lệnh | ghi trong TrackEnv: tối đa ≈ 1,97 (từng motor 1,92–2,02 × lực hover), tối thiểu ≈ 0,24 | — |

check_all thêm T0a (tiện ích train) và T0b (đường đánh giá). Sandbox (pyb + dữ liệu): **14/14**. Colab: `experiments/train_pilot_v2.ipynb`.


## v5 · Env tracking + baseline + kiểm tổng + train pilot (26/11/2026)

- `xsim_core/reference.py`: quỹ đạo train "random" (3 sin/trục, |xy| ≤ 0,5 m, |z−1| ≤ 0,2 m, 0,05–0,4 Hz; seed < 10 000) và đánh giá cố định hover, circle, fig8, step, random_eval (seed 10 000+). Không có hình melon.
- `envs/track_env.py` (TrackEnv): cấu hình pilot `nominal_idsia` + drag + quán tính rotor 0; policy 100 Hz; a ∈ [−1,1]⁴ → lệnh motor 0,16–0,99 → CmdToRPM (trễ 1 mẫu, lọc τ 30 ms) [`cmd`] hoặc tĩnh [`cmd_static`]; quan sát 25; reward như env hover (chốt trước); rơi z < 0,05 / nghiêng > 80° / ‖e_p‖ > 1 m; 10 s.
- `xsim_core/controllers/mellinger.py`: nhúng gain `cf21B_500` (khớp params.toml Crazyflow @aa54a0e).
- `experiments/track_baseline.py`: Mellinger cf21B trên env. Hai chỉnh để bản port đúng ngữ nghĩa firmware trên xe B (ghi trong `CTRL_FIXES`): mass_thrust → thang lực 1 (mục cf21B giữ 132000 của cf2x với thrust_max 0,2 → thang 1,61, hover lệch 13 cm); mixer dùng thrust2torque của firmware (đảo bằng kM/kF plant phóng lệch lực yaw 2,86× → bão hòa, nghiêng 23°).
  Phát hiện: firmware (D lớn) cần động học motor; plant RPM tức thời → `direct500` dao động ở tần số lấy mẫu. Cổng đổi (SAU khi thấy kết quả, có lý do) từ "direct500 không rơi" sang `direct500_lag` (lọc τ hồ sơ, không trễ) + `cmd100` (đường lệnh thật) không rơi; direct500 và cmd_static100 giữ để chẩn đoán.
  PyBullet (sandbox) 16/16: drag bật, RMSE sau 1 s direct500_lag 0,2 / 1,0 / 1,0 / 2,4 / 0,9 cm; cmd100 1,8 / 2,3 / 2,2 / 2,9 / 2,1 cm (hover/circle/fig8/step/random_eval).
- `tests/test_track_env.py` T1–T8 (check_env, hover, trễ/lọc lệnh, thời gian + đồng hồ gốc, tái lập seed, rơi, quan sát, cờ plant): PyBullet 8/8.
- `experiments/check_all.py`: kiểm tổng D (loader, G2, actuator) · R (hồi quy) · G1 · I0 (K1–K7 × drag, cài lỗi) · RP (unit replay) · T (env, baseline). Sandbox (pyb + dữ liệu): 12/12.
- `experiments/train_track_pilot.py` (PPO như run_train, n_envs 4, VecNormalize obs, resume, export numpy + parity; cổng pilot = đường ống) và `experiments/eval_track.py` (đánh giá chéo numpy, có baseline Mellinger cmd100). Đánh giá đã thử với policy giả trong sandbox; train cần SB3 → Colab `experiments/train_pilot_v1.ipynb`.


## v5 · Drag hiệu dụng trong plant v1 (25/11/2026, tối)

Theo quyết định pilot: `nominal_idsia` + drag chung + quán tính rotor = 0; không drag giữ làm đối chứng (mặc định).
- Hồ sơ: `drag_body_effective` (cx 0,3522, cy 0,3275 s⁻¹, F_body = −m·[cx·vx, cy·vy, 0], nhãn mô hình hiệu dụng đã fit, `default_enabled: false`).
- `Vehicle.drag_c`, `drag_force_body/world`, `plant_mode`; `load_vehicle(..., drag=True)`.
- Adapter: PyBullet PYB (applyExternalForce mỗi bước con), PyBullet/MuJoCo DYN (hiệu chỉnh sau bước Euler, tương đương cộng gia tốc), MuJoCo MJC (xfrc_applied), Crazyflow (drag_matrix = diag(−m·cx, −m·cy, 0)); phys_mods ghi `drag_body_effective`.
- Test: K7 lực drag (bật: ≤ 2 % từng trục; tắt: dư ≤ 1 %); `test_i0_vehicle --drag off|on|both`; K1 Crazyflow kiểm drag_matrix khi bật.
- Replay: `--drag`; C1 dùng mô hình giải tích có drag khi plant có drag; C2 so với tham chiếu NumPy có drag; C4 yêu cầu drag dư ≈ 0; kiểm c hồ sơ = c tính lại từ FIT.
- PyBullet (sandbox): K1–K7 8/8; replay có drag 4/4 (att_forced VAL 0,092 → 0,065 m; hở vòng 0,614 → 0,582 m, góc ≈ 102° không đổi). MuJoCo + Crazyflow: `experiments/drag_v1_mj_cf_light.ipynb`.
- Báo cáo so sánh ba sim sửa diễn giải theo review lượt 2 (`replay-xe-b/v2/cross_sim_summary.md`).


## v5 · Replay / fingerprint v2 (25/11/2026): sửa theo review

| Ý review | Sửa | Kiểm |
|---|---|---|
| Cổng `test_blocked` đòi phải có file test → notebook (chỉ fit + val) luôn FAIL | `split_scope_ok`: đúng 9 fit + 3 val, không split khác, file test nếu có thì bị chặn trước khi mở; thiếu test hợp lệ; `all_done` (exit code) và notebook dùng cùng điều kiện | `tests/test_replay_fingerprint.py` R3 |
| Lọc hai phía không tương đương (SG đạo hàm ω vs SG làm mượt ω̇) | đo = sai phân thô trên [k, k+1]; dự đoán = trung bình khoảng; so có lọc dùng cùng toán tử S; trễ quét trên dự đoán trung bình khoảng; giữ `v1_mismatch` để đối chiếu | R1: tổng hợp 10 Hz → v2 gain 1,000, v1 0,48 |
| `pos_deriv` vẫn dùng gia tốc từ vận tốc log | đổi thành `pos_only`: cả gia tốc (sai phân bậc hai vị trí, tâm k + ½) và vận tốc từ vị trí | kết quả: R² val ≈ 0,01 → quá nhiễu, ghi rõ không phải xác nhận độc lập |
| Drag tham chiếu lấy từ `cfgs[0]` | `drag_reference()` khóa từ dữ liệu FIT, không simulator | c_x 0,3522, c_y 0,3275 mọi lượt |
| Đạo hàm SG nhận mẫu có NaN trong cửa sổ | `ok[k]` yêu cầu mask + hữu hạn trên [k − 6, k + 7]; assert hữu hạn | R2 |

Báo cáo: số hở vòng (0,61 m / ≈ 100°) là con số đại diện; att_forced chỉ là chẩn đoán tịnh tiến. Nguyên nhân chênh lệch roll/pitch để mở (giả thuyết, chưa nhận dạng).
PyBullet (sandbox): 4/4, C1–C4 đạt; `results/replay_v2_pyb_sandbox/README.md`. MuJoCo + Crazyflow: `experiments/replay_v2_mj_cf.ipynb`.


## v5 · Replay / fingerprint v1 (25/11/2026)

`experiments/replay_fingerprint.py`: RPM ĐO (fit + val; test bị chặn trước khi mở file) → plant xe B, hở vòng. Một bước 10 ms trên mọi mẫu hợp lệ; fingerprint lực đẩy, drag (3 nguồn vận tốc: có/không mask, đạo hàm vị trí), mô-men từng trục (gain, R², trễ ±80 ms có cờ mép), yaw có quán tính rotor với trễ chung, chẩn đoán roll/pitch (lọc khớp băng thông, làm mượt RPM, ω từ quaternion, thông cao); rollout h = 50 open / att_forced + tham chiếu numpy (naive, P0, att_forced có/không drag) trên cùng cửa sổ, hai tập cửa sổ (all / vel_ok); cờ cơ chế theo ngưỡng `FLAG` đặt trước; kiểm tự nhất quán C1–C4; hình; exit 1 nếu thiếu tổ hợp, skip, lỗi hoặc bộ replay không nhất quán.

PyBullet (sandbox): 4/4, C1–C4 đạt. Kết quả và đọc số: `results/replay_v1_pyb_sandbox/README.md`. MuJoCo + Crazyflow: `experiments/replay_v1_mj_cf.ipynb`.


## v5 · I0 plant v2 (25/11/2026): sửa bộ kiểm theo review

Kết quả v1 giữ nguyên (`i0-xe-b/plant_checks_v1/`); kết quả v2 lưu riêng (`plant_checks_v2/`).

| Ý review | Sửa | Kiểm lại |
|---|---|---|
| K5 Crazyflow: `TypeError` trùng khóa `substeps` | khóa riêng `cf_substeps`, `mj_steps_per_ctrl`; K5 viết lại | chạy trên Colab |
| Reset không xóa đồng hồ gốc (MuJoCo `data.time` 0,020 s; Crazyflow `core.steps` 20) | `mj.reset`: `mj_resetData` + `step_counter = 0`; `cf.reset`: `core.steps = 0`; `pyb.reset`: `step_counter = 0`; mỗi adapter có `native_clock()` | K2: chạy 10 bước rồi reset → đồng hồ gốc phải về 0; K5: đồng hồ gốc tăng đúng dt từ 0 và bằng đồng hồ adapter |
| K4 chia mọi trục cho mô-men lớn nhất (kM +30 % vẫn PASS) | sai số theo TỪNG trục, ngưỡng tuyệt đối gần 0 = 1e-3 × mô-men yaw của ΔRPM một motor; K4 phải trượt khi so với hồ sơ sai (kM ×1,3 / ×1,05, kF ×1,03, L ×1,03, đảo yaw, đổi m1↔m2) | `tests/test_i0_mutation.py`: cài lỗi VÀO PLANT (kM ×1,3, kM ×1,05, kF ×1,03, đảo yaw) → K4 phải FAIL, đối chứng phải PASS. PyBullet 10/10 đúng dự đoán (kM ×1,3 → sai trục z 0,30) |
| `all_ok` bỏ qua `skipped`; exit code 0 khi có lỗi | cổng = đủ mọi tổ hợp yêu cầu, không skip, tất cả đạt; exit 1 nếu không; notebook assert đủ 6 (10 nếu có PyBullet) tổ hợp + 15 (25) dòng đột biến | chạy pyb,mj,cf trong sandbox (thiếu mj/cf) → GATE FAIL 4/10, exit 1 |
| A3 không dùng `pred_over` | cổng A3 = 0 mẫu đo VÀ 0 mẫu dự đoán > rpm_max trên fit + val + raw_only_fit; test chỉ báo cáo | PASS; biên còn 367 RPM (đo), 1 652 RPM (dự đoán) |
| Đọc JSON thiếu `encoding="utf-8"` (lỗi trên Windows) | thêm ở actuator, test_actuator, test_i0_vehicle, test_i0_mutation; notebook chạy `python -X utf8` | — |

**v2.1 (review lượt 2):** MuJoCo DYN tự tích phân, không gọi `mj_step` → `data.time` đứng yên (sau 200 bước: adapter 0,4 s, `step_counter` 400, `data.time` 0) → K5 trượt. Sửa `MjAdapter.native_clock()`: MJC lấy `data.time`, DYN lấy `step_counter / SIM_FREQ`; mọi adapter ghi `clock_source`; `mj_data_time_s` giữ riêng để tra cứu. K5 thêm `clock_source_declared`, với MJC thêm `data.time = step_counter/SIM_FREQ`; kiểm timestep và số bước con giữ nguyên; K2 kiểm thêm `data.time` về 0 sau reset. Kết quả review trước khi sửa: MJC 2/2, CF 2/2, DYN trượt K5 (2/2), đột biến MJ/CF 15/15 → cổng 4/6.

Sandbox 25/11 (v2): PyBullet 4/4 PASS, đột biến 10/10 đúng dự đoán, actuator A1–A3 PASS, test_step1 18/18, test_feedback 24/24, test_trace PASS, G1 phần pyb 36/36 như dự đoán. MuJoCo và Crazyflow: chạy bằng `i0_plant_checks_mj_cf_v2.ipynb`.


## v5 · I0 plant (25/11/2026): nạp hồ sơ xe B vào cả ba plant

| Phần | Nội dung |
|---|---|
| `profiles/cf21b_idsia_v0.json` | Hồ sơ máy đọc được (mỗi giá trị có nhãn + nguồn): mass, g, L_xy, kF (IDSIA, tham chiếu), yaw_sign, rpm_limit_replay = 25 000; hai bộ J/kM `nominal_idsia`, `sens_cf21b`; `matched_mode`; `actuator_cmd_path` (mô hình lệnh → RPM kb v5.1, theo motor) |
| `xsim_core/vehicle.py` | `Vehicle`, `load_vehicle()` (sha256 của file hồ sơ), `wrench(u)` kỳ vọng để kiểm |
| `xsim_core/actuator.py` | `MeasuredRPM` (ZOH 100 Hz → 500 Hz) và `CmdToRPM` (lọc bậc 1, trễ bằng hàng đợi, gain/offset từng motor) |
| `adapters/pyb.py` | `vehicle=`: sinh URDF (props tại ±L_xy, quán tính, kf/km, T/W); `plant_readback()` đọc từ PyBullet |
| `adapters/mj.py` | `vehicle=`: thay tạm `DRONE_PARAMS[CF2X]` lúc dựng XML rồi trả lại; `plant_readback()` |
| `adapters/cf.py` | `vehicle=`: khung `cf21B_500`, ghi đè params JAX (bậc 0/1, prop_inertia, drag = 0), dựng lại bước clip theo rpm_max hồ sơ, `build_default_data()`; `rotor_mode="measured"` đặt thẳng trạng thái rotor; kiểm mixing = quy ước chuẩn |
| `tests/test_i0_vehicle.py` | K1 readback, K2 reset, K3 hover, K4 lực/mô-men từng motor, K5 timing, K6 clip; mọi tổ hợp sim × engine × 2 bộ J/kM |
| `tests/test_actuator.py` | A1 đáp ứng bậc, A2 tái hiện R² kb v5.1 (fit/val/test), A3 số mẫu RPM vượt 25 000 |

Kết quả sandbox 25/11: PyBullet PYB + DYN × 2 bộ = 4/4 PASS (K4 sai số lớn nhất: lực 8,6e-9, mô-men 1,6e-6); actuator A1–A3 PASS (R² trùng kb tới 2e-16; 0 mẫu vượt 25 000, max đo 24 633 ở val chirp_run4). MuJoCo, Crazyflow: chưa chạy (sandbox thiếu mujoco/jax) → notebook `i0_plant_checks_mj_cf.ipynb`. Hồi quy: test_step1 18/18, test_feedback 24/24, test_trace PASS, G1 phần pyb 36/36 như dự đoán.

## v5 (25/11/2026): split IDSIA 9/3/3, sửa ghép main ↔ raw và trục thời gian

Bản v4 giữ nguyên ở `D:\uav-drone-project\drone-xsim-v4` để đối chiếu.

| Vấn đề | Sửa | Kiểm |
|---|---|---|
| Loader v4 giới hạn offset 900 mẫu → main `square_run1` ghép nhầm raw `square_run5` (đúng: raw run1, offset 4906) | `xsim_data/idsia.py`: tìm trên toàn miền offset; chọn chuyến raw theo tương quan 4 kênh motor; lưu ứng viên tốt nhì, độ chênh, cờ `ambiguous` | `tests/test_idsia_loader.py` 19/19; G2 thêm mục "chọn chuyến (motor, không mơ hồ)" |
| Offset trạng thái và độ dịch RPM bị gộp | Tách `raw_state_offset` (khớp x, y, z) và `rpm_shift_samples` = offset motor − offset trạng thái (0 đến −3 mẫu; IDSIA §5.1 dịch motor). Lệnh, Vbat, setpoint gắn theo offset trạng thái. `raw_actuator()` trả lệnh + eRPM trên cùng trục raw cho nhận dạng lệnh → RPM | test so `rotor_cmd` với raw tại offset trạng thái |
| Split IDSIA chỉ có train/test | `SPLIT` cố định `v5-2026-11-25`: fit = run1–3 chirp/random/square, val = run4 mỗi họ, test = melon; raw `square_run5` = `raw_only_fit`; tên lạ → KeyError | test + G2 "split 9/3/3" |
| Glitch eRPM (tới 6e6) | `raw_rpm()` → NaN ngoài [1e3, 2e5] eRPM; mask mới `raw_erpm` (thêm vào `MASK_GROUPS`) | trace validate 102/102 |
| G2 dùng 12 chuyến train cho thứ tự motor | dùng 9 chuyến fit | G2 PASS 11/11 |
| Script I0 hardcode đường dẫn | `experiments/i0_b_data_checks.py` (tham số dòng lệnh, thống kê theo split) | chạy lại ra cùng bảng |

Chạy lại (máy local hoặc Colab, từ thư mục gốc repo):
```
python -m tests.test_idsia_loader --idsia <nanodrone-sysid-benchmark> --raw <raw-idsia-dev> --out runs/test_idsia_loader.json
python -m tests.g2 --nanobench <nanobench-iros2026> --idsia <nanodrone-sysid-benchmark> --idsia-raw <raw-idsia-dev> --out runs/g2_results_v5.json --traces runs/traces
python -m experiments.i0_b_data_checks --idsia <nanodrone-sysid-benchmark> --raw <raw-idsia-dev> --out runs/i0_b_data_checks
python -m tests.test_trace && python -m tests.test_feedback && python -m tests.test_step1
```
Kết quả sandbox 25/11: test_idsia_loader 19/19, G2 PASS 11/11 (102 trace), test_feedback 24/24, test_step1 18/18, test_trace PASS (phần simulator SKIP vì sandbox không có gym_pybullet_drones).


## v4 (23/11/2026): sửa theo review sau lượt Colab 23/11

Lượt Colab 23/11 (v3) giữ nguyên làm bằng chứng lịch sử. Kết quả sau sửa lưu thành lượt mới `v4-2026-11-23`.

| Ý review | Sửa | Kiểm (`tests/test_feedback.py`, 24 mục) |
|---|---|---|
| 3. Validator trace | `schema_errors()`: số cột theo SCHEMA, độ dài, kiểu số, mask bool đúng độ dài; `Trace()` từ chối trace sai schema. `validate()` kiểm hữu hạn cho **mọi** tín hiệu trong mask nhóm của nó (gồm `gyro_b`, `acc_b`). `valid_windows()` + `gap_breaks()`: cửa sổ nhận dạng/dự đoán không vượt khoảng trống timestamp hoặc mẫu bị mask | acc 4 chiều bị từ chối; gyro NaN trong mask bị phát hiện; NaN ngoài mask được phép; cửa sổ không vượt gap/mask |
| 4. Resume | Fingerprint thêm `n_envs`, `versions` (so sánh), `sim_source` (package, hash mã + mô hình, commit của simulator **thực sự được import**). Resume hợp lệ trả fingerprint hiện tại và ghi `resume_log.jsonl`; `fingerprint.json` gốc giữ nguyên | đổi engine / phiên bản / n_envs / source bị chặn; cấu hình tương thích resume được; run P0 cũ không đụng tới |
| 5. G1 parity | Bắt buộc đủ 4 tầng `mellinger_parity_{state2attitude, attitude2force_torque, body_rate2force_torque, force_torque2rotor_vel}`. Thêm: không sim nào chạy → FAIL kể cả `--partial-ok` | thiếu từng tầng → FAIL |
| 1. Fit tách test (KB) | NanoBench: ε, u_hover, độ dốc theo Vbat, drag chỉ từ calibration; IDSIA: drag chỉ từ train (melon chỉ kiểm). Ghi `fit_policy` vào `kb_summary.json` | bảng kiểm theo split |
| 2. M2 | Tách M2a (lệnh → RPM, đo trên trạng thái rotor), M2b (lệnh → f_z), M2c (lệnh → ω̇); bảng định nghĩa feature | atlas chỉ so ô cùng feature |
| 6. Atlas | Chỉ đọc `<notebook>_outputs/kb_summary.json` trong một thư mục kết quả (`KB_RESULTS`); bảng provenance (sha256, kb_version, thời điểm, fit_policy); không còn số gõ tay hay fallback; thiếu → N/A. Notebook sim không còn dòng "THẬT" gõ tay. Runner chạy cả 6 notebook KB trong một lượt | atlas chạy trên bộ kết quả thử |

G2 trên dữ liệu thật với validator mới: PASS 9/9 (102 trace). G1 PyBullet (sandbox): 36/36 đúng dự đoán, PASS-PARTIAL như mong đợi.

## v3 (22/11/2026): bước 1 (sửa audit) và bước 2 (E1)

### Bước 1: sửa theo audit độc lập (findings.json)
| Mã | Vấn đề | Sửa | Kiểm |
|---|---|---|---|
| F01 | Evaluator cố định 100 Hz và ≥ 1000 bước → episode 50 Hz hoàn hảo vẫn thất bại | `XSimEnv.dt`, `policy_freq`; `evaluate.py` dùng dt và `env.max_steps` thật | test bám hoàn hảo 50/100/200 Hz |
| F02 | src-calib pyb→cf chỉ đạt T/W 0,805: thất bại do giới hạn điều khiển | `feasibility.envelope_feasibility`; xeval ghi `hover_feasible`, `tw_max`, `tw_min` | test 0,806 |
| F04 | nb07 mục 13 nói sai paper Crazyflow chỉ có controller cổ điển | đính chính câu chữ, tách 3 hạng mục không so được | nb07 chạy lại |
| F05 | Episode crash có RMSE = NaN hoặc tính trên horizon ngắn | RMSE chỉ trên episode hoàn tất; thêm coverage, tỉ lệ thất bại, time-to-failure, RMSE chịu thất bại (sau crash gán 2 m); xeval giữ từng điều kiện đầu | test crash ở bước 600 |
| F06 | Ngân sách dùng SPS trung bình cộng → thấp | `budget.train_hours` = Σ steps_i/SPS_i; nb07 mục 9 | P1: 42,59 h (cũ 38,7 h); Crazyflow 18,17 h |
| F07 | G1 có thể PASS khi thiếu simulator | `gate_summary`: PASS chỉ khi đủ 3 sim, đủ test bắt buộc, 0 dòng sai dự đoán; `--partial-ok` cho local → `PASS-PARTIAL`; exit code theo gate | test 4 tình huống |
| F08 | Resume có thể trộn engine/code | tên run có engine; `fingerprint.json` (hash mã nguồn, git SHA, plant, env, PPO, chuẩn hóa, version thư viện); khác → dừng | test đổi engine bị chặn |

Không đổi: adapter, controller, env, reward, PPO. G1 trên PyBullet: 36/36 dòng đúng dự đoán như v2.

### Bước 2: E1 – trace chuẩn, manifest, cổng G2
- `xsim_core/trace.py`: schema 13 cột (đơn vị, nhóm mask), mask theo nhóm tín hiệu (mocap, imu, motor, vbat, setpoint, ekf, airborne, velocity), provenance (commit, sha256, phép đổi đơn vị), `validate()` có mức error/warn, `from_adapter_run()` cho dữ liệu sim.
- `xsim_data/nanobench.py`, `xsim_data/idsia.py`: loader + manifest theo quy tắc (không ép số chuyến).
- `tests/g2.py`: cổng G2. Kết quả trên sandbox: **PASS 9/9 mục bắt buộc**, 102 trace (87 NanoBench + 15 IDSIA).
- Phát hiện mới khi làm E1:
  - IDSIA: vận tốc trễ 0–20 ms so với đạo hàm vị trí; ở họ square, 10–18% mẫu vận tốc và đạo hàm vị trí lệch nhau > 0,3 m/s (góc vuông, trục z; chưa rõ bên nào sai) → mask `velocity`.
  - NanoBench C4_battery_drain_rep2: 797 khoảng trống log (dt = 20 ms) → cảnh báo, giữ nguyên, không nội suy.
  - Tốc độ góc từ sai phân quaternion Vicon nhiễu ở 100 Hz; phải làm trơn trước khi so với ω.

## E4 protocol_v1 — chuẩn bị (26/11 tối) — thêm file mới, không sửa code/hồ sơ pilot
- `xsim_core/reference_e4.py`: họ quỹ đạo E4 (sines f ≤ 1 Hz, seg7 bậc 7 jerk liên tục, orbit; helix/liss3 chỉ OOD), split bằng SeedSequence([mã split, i]), mức giới hạn L1/L2/L3 có jerk, `envelope_j`.
- `tests/test_reference_e4.py`: 6/6 PASS (tất định, split rời nhau, train trong giới hạn, ood_mag vượt, ood_shape trong, jerk khớp sai phân).
- `experiments/feasibility_e4.py`: Mellinger cmd100 bay mẫu từng split; quy tắc chọn mức (sửa sau lần chạy đầu: bỏ tiêu chí bão hòa vì Mellinger bão hòa 34 % ngay ở hover; ghi trong protocol §2.4). pyb: L2 đạt, L3 không.
- Chẩn đoán step (sau pilot): `e4-xe-b/protocol_v1/diag/step_grid.py` — clip quan sát không đổi kết quả; cùng a đỉnh 2,31 m/s², jerk 48 rơi còn jerk 16 không.
- Protocol + manifest: `e4-xe-b/protocol_v1/`.

## E4 protocol v1.1 + cài đặt P0 (26/11 khuya) — chỉ thêm file mới; code/hồ sơ pilot không sửa
- Protocol v1.1 (review 26/11): một mức quỹ đạo chung 3 sim (L2, dự phòng L2×0,8, không đạt → dừng P0); ood_shape → `struct_holdout` (không gọi OOD); E2b chuyển chéo TOP1/TOP2; E2c tách trễ/lọc (có điều kiện); hàm SEL duy nhất + ngưỡng 0,95 + dừng nếu 2M chưa học; bỏ câu "1,24σ"; oracle ≠ trần.
- `reference_e4.py`: đổi tên split ood_shape → struct_holdout (cùng mã seed 4 → cùng quỹ đạo); thêm LIMITS["L2x08"]. Test: ood_mag cả 20 tập đánh giá phải vượt.
- Mới: `profiles/cf21b_idsia_v0_e4.json`, `xsim_core/conditions_e4.py`, `envs/track_env_e4.py`, `experiments/train_track_e4.py`, `experiments/select_ckpt.py`, `experiments/eval_e4.py`, `tests/test_e4_conditions.py`, `tests/test_select_ckpt.py`.
- Sandbox: test_reference_e4 6/6; test_select_ckpt 8/8; test_e4_conditions pyb (PYB+DYN) đạt hết, cổng bắt lỗi 5/5 cặp; eval_e4 128/128 + resume. mj/cf và đường SB3 kiểm ở notebook P0.

## E4 protocol v1.2 (27/11) — sau P0 STOP + review partner
- P0 v1.1 (Colab): T 42/42, F mức chung L2, S đạt; PROBE cf seed 100 → STOP (val tốt nhất 28/30 ở 200k, giảm còn 16/30 ở 2M). Log PPO: KL 0,03 → 0,66, clip 0,26 → 0,73, std 0,68 → 0,04, rơi lúc train 13 % → 41 %; pilot v2 cùng xu hướng.
- `experiments/train_track_e4.py`: `--ppo-config {v11,A,B}` (mặc định A), `--lr-horizon` (mặc định 2M); `LinearGlobalLR` = LR theo bước toàn cục, đặt lại sau mỗi lần nạp; `ppo_config()` trả mô tả dạng dữ liệu cho fingerprint (v11 giữ mô tả cũ); thư mục run có hậu tố `_A`/`_B`; assert checkpoint đúng cấu hình PPO.
- Mới: `tests/test_ppo_v12.py` (P1 thuần đạt trong sandbox; P2–P4 chạy trên Colab), notebook `e4_p0b_v1_2.ipynb`.
- 27/11 trưa: `tests/test_ppo_v12.py` P2 sửa phép so LR: SB3 ghi log trước khi train → LR của lần cập nhật sau rollout kết thúc ở t nằm ở dòng có time/total_timesteps = t + 512 (kiểm trên log P0: dòng 1024 có cột train/* trống). Lần chạy Colab đầu báo P2 FAIL do test so sai dòng; lịch LR không đổi. Thêm kiểm LR giảm dần và in sai số theo cách so cũ (kỳ vọng đúng 1,875e-5 nếu lịch đúng). Test tự xóa thư mục p2/p4 trong --out trước khi chạy.

## E4 P1 chuẩn bị (27/11 chiều) — partner duyệt B, N = 1M
- `train_track_e4.py`: mặc định `--ppo-config B` (notebook vẫn truyền rõ `--ppo-config B --steps 1000000 --lr-horizon 2000000`).
- `eval_e4.py`: `--policies` nhận nhiều glob ngăn bằng dấu phẩy (cho E2b).
- Mới: `experiments/stats_e4.py` (theo seed, bootstrap CI, gap E1, đối chứng DYN, Δ_M + Holm, tương tác, TOP §4.4 chỉ từ val, E2b, Mellinger riêng, đường ổn định theo checkpoint × họ quỹ đạo, cờ learned_ok) + `tests/test_stats_e4.py` (dữ liệu giả có hiệu ứng biết trước: 7/7).
- Notebook `e4_p1e_v1_2.ipynb`: kiểm SHA zip TRƯỚC giải nén + hash cây code SAU giải nén (sửa lỗi đóng gói của P0b), resume qua nhiều phiên, 15 run mới seed 0–4, E1 → E2 → TOP (val) → E2b (+E2c nếu cần) → thống kê.

## E4 P1E kết quả + sửa lỗi (28/11)
- Colab: P1 15/15 run đạt ngưỡng học; E1 đủ 5 cổng; E2 đủ 3 cổng. Phiên bị cắt ở 12 h trong E2 (traceback "non-existent directory" lúc Drive bị gỡ) → Run all resume, không trùng tập.
- LỖI: E2 không có mốc danh định trên val (E1 không có nhóm val) → TOP rỗng → E2b bị bỏ qua sai. Sửa `stats_e4.nominal_val_from_runs`: lấy val danh định từ `select_ckpt` (đúng policy_selected, cùng hàm/ seed; kiểm lại bằng eval_e4 trên pyb s0, s3: lệch ≤ 1e-15). Tính lại: TOP = act_slow, act_none (theo quy tắc §4.4) → cần E2b + E2c.
- Ghi chú: mốc val danh định là val ĐÃ dùng để chọn checkpoint → lạc quan (winner's curse) → Δ trên val bị đẩy lên đều cho mọi cơ chế (thứ hạng không đổi, nhưng điều kiện "CI dưới > 0" dễ đạt hơn). act_none: val +3,7 cm nhưng test_id −0,6 [−2,2; +1,0] cm.
- Mới: notebook bổ sung `e4_p1e_sup_v1_2.ipynb` (chỉ E2b + E2c + thống kê; không train).
