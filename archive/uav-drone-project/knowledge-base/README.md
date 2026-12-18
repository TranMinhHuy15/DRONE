# Knowledge base: toàn bộ materials theo cơ chế vật lý M1–M6

Ngày tạo: 22/11/2026. Hướng: sim-to-real theo cơ chế (fingerprint từng simulator so với dữ liệu thật, can thiệp có kiểm soát, RL tracking, targeted DR).

Tên file **không đánh số** để không lẫn với chuỗi notebook 01–07 cũ.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `kb_data_nanobench.ipynb` | Dữ liệu NanoBench (CF2.1 brushed, 40,85 g), 16 mục |
| `kb_data_idsia.ipynb` | Dữ liệu IDSIA main + dev raw (CF2.1 Brushless, có RPM đo), 14 mục |
| `kb_sim_pybullet.ipynb` | gym-pybullet-drones: nguồn, tham số, 6 cấu hình × phép đo M1–M6 |
| `kb_sim_mujoco.ipynb` | MuJoCo-Drones-Gym: như trên, 7 cấu hình |
| `kb_sim_crazyflow.ipynb` | Crazyflow: tham số 4 drone + phép đo trên cf2x_L250 |
| `kb_atlas.ipynb` | Tổng hợp: ma trận cơ chế × nguồn, số đo trên sim, số paper, hệ quả thiết kế |
| `chay_g1_va_kb_sim.ipynb` | **Chạy 1 lần trên Colab**: cổng G1 đủ 3 sim (bước 1) + chạy MuJoCo, Crazyflow, atlas; tự tải zip kết quả |
| `da_chay/` | Bản **đã chạy sẵn** (có output) của các notebook chạy được trong sandbox |
| `outputs/<tên notebook>/` | Hình PNG, bảng CSV, `kb_summary.json`, manifest |

## Notebook nào đã chạy, chạy ở đâu

| Notebook | Trạng thái | Chạy lại ở đâu |
|---|---|---|
| kb_data_nanobench | Đã chạy, 0 lỗi | Jupyter local (Anaconda: `pyyaml`, `scipy`) hoặc Colab |
| kb_data_idsia | Đã chạy, 0 lỗi | Local hoặc Colab; lần đầu tải LFS + 16 CSV raw (~60 MB) |
| kb_sim_pybullet | Đã chạy, 0 lỗi | Local (đã có PyBullet) hoặc Colab |
| kb_atlas | Đã chạy (thiếu 2 tóm tắt MuJoCo, Crazyflow nên dùng số đọc từ tham số) | Local |
| kb_sim_mujoco | **Chưa chạy** (sandbox không có `mujoco`) | Chạy qua `chay_g1_va_kb_sim.ipynb` (Colab), hoặc mở trực tiếp trên Windows (máy đã có MuJoCo 4.0.1) |
| kb_sim_crazyflow | **Chưa chạy** (sandbox không có JAX); phần đọc tham số đã thử offline | Như trên (máy đã có Crazyflow 0.4.0 + JAX) |

Notebook tự tìm repo có sẵn trong `D:\uav-drone-project\drone-paper-audit-2026-11-22\upstream`; không có thì clone đúng commit.

**Cách hoàn tất phần còn thiếu:** upload `chay_g1_va_kb_sim.ipynb` lên Colab → Run all (khoảng 20–40 phút, phần lớn là build PyBullet) → giải nén file zip tải về vào thư mục này. Atlas trong `da_chay/` khi đó có đủ số đo của cả 3 simulator.

**Cập nhật 22/11/2026 (tối):** phép đo sim bỏ bước điều khiển đầu sau `reset` vì drag của PyBullet/MuJoCo dùng lệnh của bước trước (bằng 0 ngay sau reset). Drag `PYB_DRAG` vì vậy là **0,285** 1/s (bản trước 0,265).

## Phát hiện chính (đều có trong notebook, kèm hình)

**NanoBench**
- Cột `pid_controller_roll/pitch` là **setpoint góc** (độ, kẹp ±20°), không phải lệnh mô-men. Góc Vicon bám sau ≈ 120 ms.
- **PWM log đã bù điện áp pin**: ln PWM = a + 0,42 ln cmd − 1,00 ln Vbat (R² 0,99, 62 chuyến). Biến vật lý đúng là điện áp motor u = PWM·Vbat; hover ở u ≈ 2,94 V.
- Lực đẩy theo điện áp motor có độ đàn hồi ε ≈ 1,69; T/W ≈ 1,47 ở 3,7 V, ≈ 1,15 ở 3,2 V.
- Bố trí motor m1..m4 **khớp** quy ước adapter m0..m3 (suy từ gia tốc góc); trễ actuator tổng ≈ 40 ms.
- **Drag tuyến tính** c ≈ 0,38–0,44 1/s, IMU và Vicon khớp; lớn hơn drag ngầm của PyBullet ≈ 5 lần, MuJoCo ≈ 7 lần.
- Yaw: ρ ≈ 0,034, nhỏ hơn tham số cf2x.urdf (0,58) ≈ 17 lần (R² yaw thấp, coi là khoảng).
- Ground effect: dấu hiệu +9% ở h/R < 2, lẫn với tiếp xúc đất → chỉ định tính.
- Dữ liệu thật làm mốc tracking: helix fast PID 0,564 m / Mellinger 0,570 m RMSE thô, 0,113 / 0,166 m sau bù trễ (paper Task 2: 0,29 / 0,28 m theo giao thức riêng).

**IDSIA**
- Main là đoạn cắt của raw (tương quan ≥ 0,9994); main `square_run1` = raw `square_run5`; raw `square_run1` không có trong main.
- Tốc độ rotor main = eRPM/6 (motor 6 cặp cực). ω ở hệ thân.
- k_F = 3,739e-8 N·s²/rad² (code 3,72e-8, lệch +0,5%); lực ∝ ω^1,93.
- **Động học motor đo trực tiếp**: lệnh → RPM trễ 10 ms + τ 30 ms (R² 0,93). RPM ở cùng lệnh tăng theo Vbat (γ ≈ 0,7 giữa các chuyến).
- **Phản lực quán tính rotor (M3b)**: thêm J_r·ω̇_rotor nâng R² yaw từ 0,43 lên 0,84 (test 0,16 → 0,66); J_r/J_z ≈ 1,1e-3. Crazyflow cf21B_500 có 7,9e-4, cùng bậc; PyBullet và MuJoCo không có.
- Drag c ≈ 0,32–0,35 1/s.
- Baseline "Physics" của IDSIA trong code: ω̇ = 0, không drag, J_z < J_x, Kc nghi lẫn đơn vị; cột raw `torch_yaw` = `thrust` (lỗi log).
- Dự đoán h = 50 (test melon), so với paper: naive 0,6756 m (paper 0,6797); vật lý kiểu IDSIA 0,124 (paper 0,1269); **+ drag 0,111; + drag + quay 0,108** (paper phys+res 0,1119, residual 0,1712, LSTM 0,2572).

**Simulator (tham số + đo PyBullet)**
- PyBullet: lực ∝ RPM², T/W 2,25, rotor tức thời, không J_r, ρ 0,579; damping Bullet ≈ 0,08 1/s; `PYB_DRAG` ≈ 0,285; `PYB_GND` +27% ở z = 3 cm.
- Crazyflow: đầy đủ nhất (động học rotor, drag, J_r); cf21B_500: hover 15 900 RPM (IDSIA 16 618), drag/m 0,50, τ 57/62 ms (IDSIA d 10 + τ 30).

**Ưu tiên can thiệp:** M4 drag và M2 actuator (bằng chứng mạnh trên hai drone), rồi M3b và M1 pin; M3 κ quét độ nhạy; M6 chỉ quét.

## Dữ liệu và bản quyền

Repo IDSIA không có license: chỉ dùng nội bộ để nghiên cứu, không phát lại dữ liệu. Các CSV raw tải về nằm trong thư mục `src/` khi chạy notebook, không đóng gói ở đây.
