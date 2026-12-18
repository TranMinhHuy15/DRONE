# Drag hiệu dụng trong plant ba simulator · kiểm (25/11/2026, tối)

Cấu hình pilot (chốt với partner): `nominal_idsia` + drag chung + quán tính rotor = 0. Bản không drag giữ làm đối chứng (`load_vehicle(drag=False)`, mặc định).

## Mô hình
`F_body = −m·[cx·vx_body, cy·vy_body, 0]`, cx 0,3522, cy 0,3275 s⁻¹ (trong hồ sơ `drag_body_effective`, nhãn "mô hình hiệu dụng đã fit", nguồn: chỉ dữ liệu FIT, khóa; replay kiểm hồ sơ = giá trị tính lại tới 1e-9).
Áp MỖI bước vật lý con, cùng công thức ở mọi sim; không bật chế độ drag native nào (adapter chỉ nhận PYB/DYN/MJC):
| Sim / engine | Cách áp |
|---|---|
| PyBullet PYB | `applyExternalForce` (LINK_FRAME, tâm khối) sau lực đẩy, trạng thái Bullet hiện tại |
| PyBullet DYN, MuJoCo DYN | sau bước Euler của repo: v += h·a_d, x += h²·a_d (a_d ở trạng thái đầu bước con) — tương đương cộng a_d vào gia tốc |
| MuJoCo MJC | cộng vào `xfrc_applied` (repo gán lực đẩy trước), cùng ma trận quay repo dùng cho lực đẩy |
| Crazyflow | `drag_matrix = diag(−m·cx, −m·cy, 0)` (F_world = Rᵀ·D·R·v) |
Adapter ghi `drag_body_effective` vào phys_mods; readback báo drag_c / drag_matrix.

## Kiểm
- K7 (mới, `tests/test_i0_vehicle.py`): trạng thái nghiêng + yaw, v_world (1,2; −0,8; 0,4), một bước. Drag bật: lực drag suy ra khớp kỳ vọng từng trục thân ≤ 2 %, trục z thân ≈ 0. Drag tắt: lực dư ≤ 1 % lực drag tham chiếu (không drag ẩn).
  PyBullet (sandbox) `--drag both`: **8/8 PASS**, K1–K7; drag bật sai 0,13 % (x) / 0,04 % (y); drag tắt dư 1e-9.
  MuJoCo + Crazyflow (Colab 26/11, bundle sha256 2aeb85352d720538 = bản trên D): **DRAG_GATE = True** — K1–K7 **12/12**, cài lỗi **15/15**, không skip, exit 0.
  Drag bật: sai 0,13 % / 0,04 % (MuJoCo MJC, DYN), 0,12 % / 0,04 % (Crazyflow); trục z thân ≤ 3e-5. Drag tắt: dư 1e-13 (MuJoCo), 9e-5 (Crazyflow, float32).
  → Drag hiệu dụng đã vào plant cả ba sim, năm engine, đúng công thức; bản không drag không có drag ẩn.
- Hồi quy: test_step1 18/18, test_feedback 24/24, cài lỗi PyBullet 10/10, test_replay_fingerprint R1–R3, actuator A1–A3: PASS.
- Replay có drag (PyBullet, `--drag`): cổng 4/4; mô hình giải tích của C1 nay cũng có drag khi plant có drag (lượt đầu C1 trượt vì tham chiếu thiếu drag — lỗi bộ đánh giá, không phải plant; DYN nay khớp giải tích tới 9e-10, PYB 0,054 m/s² như trước).
  C2: rollout att_forced của sim có drag ≈ tham chiếu NumPy có drag (lệch 2,0–2,4 %). C4: drag còn trong phần dư ≈ 0 (c −0,017 … −0,024 ≈ 5–7 % c khóa).

## Kết quả replay VAL (PyBullet, nominal, mọi cửa sổ)
| | không drag | có drag |
|---|---|---|
| sim att_forced (chẩn đoán tịnh tiến, được cấp góc thật) | 0,0916 (PYB) / 0,0913 (DYN) m | 0,0654 / 0,0651 m |
| sim hở vòng (con số đại diện) | 0,614 / 0,620 m, ≈ 102° | 0,582 / 0,587 m, ≈ 102° |
Drag trong plant cải thiện phần tịnh tiến như tham chiếu dự đoán; hở vòng vẫn bị chi phối bởi sai lệch roll/pitch (góc ≈ 102° không đổi).
