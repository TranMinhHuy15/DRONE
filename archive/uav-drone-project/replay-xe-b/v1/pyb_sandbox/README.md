# Replay / fingerprint v1 · xe B · PyBullet (sandbox 25/11/2026)

Lệnh: `python -X utf8 -m experiments.replay_fingerprint --traces <e1_v5/traces_idsia> --sims pyb --out <thư mục> --kb-summary <kb_summary.json>`
(stride 50, h = 50, trễ quét ±80 ms). Chỉ fit (9 chuyến) + val (3 chuyến); melon bị chặn, không mở file.

Cổng: 4/4 cấu hình (PYB, DYN × nominal_idsia, sens_cf21b), không skip, không lỗi; bộ replay tự nhất quán:
C1 sim ≡ giải tích tích phân 1 kHz ở bước một (DYN 9e-10 m/s²; PYB p99 0,054 m/s² = 0,5 % lực riêng — khác biệt riêng của Bullet, ghi lại);
C2 rollout att_forced của sim ≈ tham chiếu numpy (lệch 1,7–2,1 %); C3 kF hiệu dụng 3,740e-8 ≈ KB 3,744e-8 (0,1 %); C4 drag nằm trong ±1 CV của KB.

## Fingerprint (ước lượng trên FIT, quyết định trên VAL; ngưỡng đặt trước trong `FLAG`)
| Cơ chế | Kết quả | Cờ |
|---|---|---|
| Lực đẩy | s_T = 1,0055 (kF hiệu dụng 3,740e-8); R² f_z val 0,896 | không |
| Drag (đang tắt) | c_x 0,341 / c_y 0,313 (vel_masked); 0,358/0,332 không mask; 0,351/0,294 từ đạo hàm vị trí; KB 0,353/0,325. Thêm drag giảm MAE att_forced val 0,093 → 0,068 m (−27,5 %) | **có** |
| Mô-men roll/pitch | ω̇ đo / dự đoán: gain 0,14 / 0,07; std dự đoán gấp 3,5 / 5,3 lần đo (val); R² val với gain 1: −10 / −25. Không do lọc, nhiễu RPM, nguồn ω (quaternion cho cùng kết quả), hay trễ (tốt nhất 0 ms). Thông cao 1 s: gain 0,38 / 0,27, R² val 0,47 / 0,42 → phần lớn là mất cân bằng chậm (lực đẩy từng motor không đều hoặc trọng tâm lệch, controller đang bù), phần động vẫn chỉ ≈ 0,3–0,4 lần dự đoán (chưa giải thích) | **có** |
| Mô-men yaw | gain 0,70 (nominal) / 0,35 (sens); khi thêm quán tính rotor: gain kM 0,56 / 0,28, R² val 0,61 cả hai | **có** |
| Quán tính rotor (= 0 trong plant) | hệ số 1,04e-3 (KB 1,1e-3); R² ω̇_z val −0,11 → 0,58 (nominal); −0,88 → −0,07 (sens) | **có** |
| Trễ RPM → ω̇ | roll/pitch 0 ms; yaw (có quán tính rotor) −10 ms; không trục nào ở mép khoảng quét. Trễ yaw một số hạng (40 ms) bị lẫn với số hạng rotor, không phải trễ thật | không |

## Rollout h = 50 (0,5 s), MAE vị trí VAL (cửa sổ all / vel_ok)
naive 0,435 / 0,374 · sim open 0,61 / 0,57 (sai số góc ≈ 100°) · P0 ω giữ nguyên 0,130 / 0,105 ·
sim att_forced 0,091 / 0,077 · att_forced numpy không drag 0,093 / 0,078 · có drag 0,068 / 0,059.
Hở vòng hoàn toàn phân kỳ về góc ở mọi cấu hình (do mô-men roll/pitch dự đoán quá lớn), tệ hơn cả giữ trạng thái;
so sánh giữa các sim về tịnh tiến phải dùng att_forced, về góc phải dùng vòng kín (tracking pilot).
Mask velocity: mọi mô hình (kể cả naive) có sai số thấp hơn trên cửa sổ vel_ok → phần lớn do chọn cửa sổ ít gắt hơn; so sánh mô hình phải trong cùng một tập cửa sổ.
Hai bộ J/kM chỉ khác nhau ở phần quay (open: 0,614 vs 0,586 m); tịnh tiến giống hệt.
