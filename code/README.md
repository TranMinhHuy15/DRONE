# drone-xsim (v4, 23/11/2026)

> **v5 (25/11/2026):** split IDSIA 9 fit / 3 val / 3 test, sửa ghép main ↔ raw và trục thời gian. Xem CHANGELOG.md.

> **v4 = v3 + sửa theo review 23/11 (validator trace, resume, parity G1).** v3 = v2 + sửa audit (bước 1) + trace chuẩn E1 (bước 2). Code v2 (dùng cho 6 policy P0) giữ nguyên trong
> `drone-xsim_nb06_2026-11-22.zip` làm mốc tái lập. Adapter, controller, env và reward **không đổi** so với v2;
> chỉ evaluator, xeval, run_train, G1 và các module mới thay đổi. Chi tiết ở `CHANGELOG.md`.

Hạ tầng cho benchmark chuyển policy RL chéo 3 simulator drone (gym-pybullet-drones @781e434,
MuJoCo-Drones-Gym @664e736, Crazyflow @aa54a0e). Không vendor code của các repo trên. Riêng phần Mellinger
được port sang numpy từ Crazyflow (MIT License) và có test parity.

## Cấu trúc

```
xsim_core/conventions.py      quy ước chuẩn: z lên, quat xyzw, ω hệ thân, G 9.81, thứ tự motor pybullet/Crazyflow/IDSIA
xsim_core/params.py           DroneParams (đường cong lực đẩy đa thức theo RPM, k_M/k_F, L_xy, g)
xsim_core/controllers/        mellinger.py (port firmware, parity < 1e-6), rate.py (P rate cho CTBR)
xsim_core/closed_loop.py      chạy Mellinger trên adapter bất kỳ; RMSE thô / sau căn trễ
xsim_core/policy_io.py        export actor SB3 + VecNormalize → .npz, forward numpy
adapters/{pyb,mj,cf}.py       reset(State) / step_rotor(RPM) / state() ; cấu hình conv | phys
envs/xsim_gym.py              Gymnasium env chung: hover, action rpm | ctbr, reward chốt trước
experiments/run_train.py      PPO (SB3), checkpoint + resume, export, validation
experiments/xeval.py          ma trận đánh giá chéo, src-calib | tgt-calib
tests/g1.py, tests/parity.py  cổng G1 (v4: đủ 3 sim, đủ test, đủ 4 tầng parity)
tests/test_feedback.py        regression review 23/11 (trace, resume, parity)
xsim_core/feasibility.py      cờ khả thi dải action khi đánh giá chéo (F02)
xsim_core/budget.py           ngân sách train = Σ steps_i/SPS_i (F06)
xsim_core/provenance.py       fingerprint run, chặn resume khi đổi code/engine/tham số (F08)
xsim_core/trace.py            trace chuẩn: schema, đơn vị, mask theo nhóm tín hiệu, provenance, validate()
xsim_data/nanobench.py        NanoBench → trace + manifest theo quy tắc
xsim_data/idsia.py            IDSIA main (+ dev raw) → trace + manifest
tests/test_step1.py           test các sửa audit (không cần SB3/MuJoCo/Crazyflow)
tests/test_trace.py           test trace (lưu/đọc, trace từ simulator)
tests/g2.py                   cổng G2 (dữ liệu thật)
```

## Cấu hình adapter

| sim | conv (chỉ quy ước) | phys mặc định (đổi plant, có tên) |
|---|---|---|
| pyb | ω thế giới → thân | `no_damping` (Bullet ≈ 0.077/s), `g981` |
| mj | wxyz → xyzw; motor hoán vị theo vị trí (m_i → mj m_{3−i}) | `yaw_mirror_fix` (KM → −KM), `no_fluid`; DYN thêm `dyn_quat_fix` |
| cf | — | — (`no_drag` chỉ dùng trong test G1) |

## Phát hiện mới khi viết adapter (chưa có trong EDA)

1. **MuJoCo-Drones-Gym, engine DYN, tích phân quaternion sai.**
   - `_integrateQ` chép công thức dạng xyzw của pybullet nhưng áp lên quaternion wxyz. Kiểm số: sau 0,5 s quay với ω = (2, 1, 4) rad/s, hướng lệch 147°; bản pybullet lệch 8e-14°.
   - DYN cũng ghi ω (đã quay sang hệ thế giới) vào `qvel` góc, trong khi với freejoint đó là hệ thân.
   - Paper của repo (arXiv 2606.08039) nói DYN "dùng để kiểm chứng integrator" nhưng không báo kết quả kiểm chứng nào.
2. **Chirality.** Không có phép hoán vị motor nào làm MuJoCo khớp pybullet ở cả roll, pitch và yaw.
   - Theo index: roll đảo dấu.
   - Theo vị trí hình học: yaw đảo dấu.
   - Drone MuJoCo là ảnh gương thật sự, nên vá yaw là thay plant và chỉ nằm trong cấu hình `phys`.
3. **Gain firmware không dùng được với motor tức thời.** Nhánh body-rate của Mellinger firmware (kw = 20000, kd_omega = 200) tạo dao động bang-bang trên pybullet: lệnh 2 rad/s cho ω dao động 0,24–0,88 rad/s.
   - Vì vậy action CTBR dùng rate controller P riêng: K = (8, 8, 4), chọn trên mô hình có trễ rotor 136 ms.
4. **Bullet hội tụ chậm hơn bậc 1 theo bước thời gian.** Tỉ số sai số 2000/1000 Hz là 0,66–0,79; DYN cho 0,333.

## Quyết định thiết kế chốt trước pilot

Các giá trị dưới đây có thể đổi sau P0, nhưng mọi thay đổi phải ghi lại trước P1.

- **Reward:** σ_p = 0.3, w_up = 0.1, w_ω = 0.005, w_Δ = 0.05, crash = −10.
- **Action:**
  - A1: α = 0.2.
  - A2: β = 0.4, ω_max = (6, 6, 3) rad/s.
- **Điều kiện đầu:** ±0,5 m, ±0,2 m/s, ±10°. Rotor ở tốc độ hover của plant.
- **PPO:** MLP 2×64 tanh, 8 env × 256 bước, lr 3e-4, các giá trị khác theo mặc định SB3. Chỉ chuẩn hóa obs.

## Chạy

```bash
export GPD_REPO=... MJ_REPO=... CRAZYFLOW_REPO=... PYTHONPATH=$PWD
python -m tests.g1 --sims pyb mj cf            # PASS chỉ khi đủ 3 sim (thêm --partial-ok khi phát triển local)
python -m tests.test_step1 && python -m tests.test_trace
python -m tests.g2 --nanobench <repo> --idsia <repo> --idsia-raw <dir> --traces traces
python -m experiments.run_train --sim pyb --action rpm --seed 0 --steps 2000000 --out runs
python -m experiments.xeval --runs runs --calib src
```

Hoặc mở notebook `06_xsim.ipynb` trên Colab. Notebook nhúng sẵn package này, cài 3 simulator, chạy G1, B2 và P0.
