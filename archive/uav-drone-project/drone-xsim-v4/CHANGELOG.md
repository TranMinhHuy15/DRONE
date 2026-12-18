# CHANGELOG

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
