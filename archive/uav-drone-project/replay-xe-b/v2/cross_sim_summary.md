# Replay / fingerprint v2 · so sánh ba simulator · xe B (25/11/2026, sửa diễn giải theo review lượt 2)

Nguồn: PyBullet `pyb_sandbox/` (sandbox) + MuJoCo/Crazyflow `replay_v2_outputs/` (Colab, cổng REPLAY_GATE = True: 6/6, unit test R1–R3, split 9/3, tự nhất quán C1–C4). Cùng code v2 (bundle sha256 766ac88e…), cùng cửa sổ, cùng drag tham chiếu khóa (c_x 0,3522, c_y 0,3275). Melon không dùng.

## 1. Sim với sim, trong matched mode đang kiểm: gần như tương đương (không giống hệt)
| Engine | Một bước: \|sim − giải tích 1 kHz\| p99, gia tốc / ω̇ | Hở vòng h50 VAL (nominal): vị trí / góc | att_forced VAL |
|---|---|---|---|
| PyBullet PYB | 0,054 m/s² / 0,10 rad/s² | 0,614 m / 101,8° | 0,0916 m |
| PyBullet DYN | 9e-10 / 8e-9 | 0,620 m / 101,9° | 0,0913 m |
| MuJoCo MJC | 0,0037 / 0,084 | 0,614 m / 101,8° | 0,0912 m |
| MuJoCo DYN | 5e-14 / 9e-14 | 0,620 m / 101,9° | 0,0913 m |
| Crazyflow | 0,0073 / 8e-5 | 0,611 m / 101,9° | 0,0911 m |

Chênh giữa các sim: ≤ 0,5 % lực riêng ở bước một (lớn nhất PyBullet PYB, do bộ tích phân Bullet); ≤ 1,6 % MAE hở vòng; ≤ 0,5 % att_forced. Hai engine DYN (PyBullet, MuJoCo) tương đương tới sai số số học (trùng 6 chữ số ở MAE), không trùng tuyệt đối.
Fingerprint KHÔNG giống hệt giữa engine: hệ số drag phần dư chênh 1,8 % (c_x 0,3303–0,3356) và 2,0 % (c_y 0,3019–0,3078); gain yaw chênh ≤ 0,4 %; lực đẩy, roll/pitch trùng tới 4 chữ số.
Khoảng cách trên từng mẫu (partner đối chiếu, hai chuyến VAL có lưu chuỗi, một bước 10 ms): RMS lực riêng sim − dữ liệu ≈ 0,90 m/s², sim − sim ≈ 0,001–0,006 m/s². Điều này ủng hộ "khoảng cách mô hình − dữ liệu lớn hơn nhiều" ở phép đo MỘT BƯỚC. Với rollout 0,5 s, MAE gần nhau chưa đo trực tiếp khoảng cách giữa quỹ đạo của hai sim; muốn khẳng định cần lưu và so dự đoán của các sim trên cùng cửa sổ (chưa làm).

## 2. Mô hình (giống nhau ở mọi sim) với dữ liệu thật
| Cơ chế | Kết quả | Cờ |
|---|---|---|
| Lực đẩy | s_T 1,0064 (kF hiệu dụng 3,7438e-8 ≈ KB) | không |
| Drag (tắt) | tham chiếu NumPy att_forced (được cấp góc thật) thêm drag khóa: MAE VAL 0,093 → 0,067 m (−28 %). CHƯA phải kết quả thêm drag vào ba plant (xem mục 4) | có |
| Mô-men roll/pitch | gain 0,21 / 0,10; R² VAL gain 1 âm; nguyên nhân chưa nhận dạng | có |
| Mô-men yaw | gain 0,77 (nominal) / 0,39 (sens) | có |
| Số hạng theo Ω̇ ở yaw (plant: quán tính rotor = 0) | hồi quy thêm số hạng Σ s·Ω̇: hệ số 1,3e-3; R² ω̇_z VAL −0,04 → 0,46 (nominal). Chưa chứng minh hệ số này là quán tính rotor vật lý | có |
| Trễ | −10 ms mọi trục | không |
Hở vòng (con số đại diện): ≈ 0,61 m / ≈ 101° sau 0,5 s, tệ hơn naive 0,43 m — ở MỌI sim. att_forced chỉ là chẩn đoán tịnh tiến.

## 3. Hệ quả
- Trong matched mode đang kiểm, các sim gần như tương đương; ở phép đo một bước, khoảng cách mô hình − dữ liệu lớn hơn sim − sim nhiều lần. Điều này ỦNG HỘ hướng làm ablation theo cơ chế; chưa khẳng định được khác biệt transfer "phải" đến từ cơ chế — việc quy nguyên nhân cần các lượt bật/tắt cơ chế và đánh giá policy sau đó.
- Quyết định cho pilot (chốt với partner 25/11): `nominal_idsia` + drag chung (mô hình hiệu dụng đã fit, c_x 0,3522, c_y 0,3275 s⁻¹, F_body = −m·[cx·vx_b, cy·vy_b, 0]) + quán tính rotor = 0. Giữ bản không drag làm đối chứng. Số hạng Ω̇ ở yaw: nhánh thử riêng, chưa vào baseline. Roll/pitch: giữ prior, không nhân gain 0,21/0,10 vào J hoặc mixing.

## 4. Drag đã vào ba plant (25/11, tối)
Xem `drag_plant_check.md`.
