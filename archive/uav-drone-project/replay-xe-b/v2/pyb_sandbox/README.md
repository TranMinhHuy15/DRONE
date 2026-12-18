# Replay / fingerprint v2 · xe B · PyBullet (sandbox 25/11/2026)

v2 sửa theo review lượt 1 (kết quả v1 giữ ở `replay-xe-b/v1/` để đối chiếu):
1. Cổng phạm vi split: `split_scope_ok` = đúng 9 fit + 3 val, không nạp split khác; thiếu file test là hợp lệ (v1 đòi phải có file test bị chặn → notebook luôn FAIL). CLI và notebook dùng cùng điều kiện.
2. Toán tử hai phía: đo là sai phân thô trên đúng khoảng [k, k+1] mà sim tích phân (không lọc); khi so có lọc thì cùng toán tử S cho cả đo lẫn dự đoán. Tín hiệu tổng hợp 10 Hz: v2 cho gain 1,000; định nghĩa v1 cho 0,48 (`tests/test_replay_fingerprint.py` R1).
3. Drag `pos_only`: cả gia tốc (sai phân bậc hai vị trí) lẫn vận tốc đều từ vị trí (v1 chỉ đổi vận tốc).
4. Drag tham chiếu cho rollout: khóa từ dữ liệu FIT (không simulator, không phụ thuộc thứ tự chạy): c_x 0,3522, c_y 0,3275.
5. Mask hợp lệ trên toàn cửa sổ lọc (±6 mẫu) và kiểm hữu hạn; một NaN đã mask → mọi mẫu lân cận bị loại (R2).

Cổng: 4/4 (PYB, DYN × hai bộ J/kM), không skip/lỗi, split {fit 9, val 3}; tự nhất quán C1 (DYN 9e-10 m/s²; PYB p99 0,054 m/s² = 0,5 % lực riêng), C2 (1,7–2,1 %), C3 (kF hiệu dụng 3,7438e-8 so với KB 3,7443e-8), C4 (drag trong ±1 CV của KB).

## Chất lượng dự đoán toàn drone (hở vòng hoàn toàn, 0,5 s) — con số đại diện
MAE vị trí VAL 0,61 m (tệ hơn giữ trạng thái 0,43 m), sai số góc ≈ 100° — mọi cấu hình, cả hai bộ J/kM.
`att_forced` được cấp góc thật mỗi mẫu nên CHỈ là chẩn đoán phần tịnh tiến; 0,067 m của nó không đại diện cho chất lượng dự đoán của drone.

## Fingerprint (FIT ước lượng, VAL quyết định; ngưỡng `FLAG` đặt trước)
| Cơ chế | v2 (PYB, nominal) | v1 | Cờ |
|---|---|---|---|
| Lực đẩy | s_T 1,0064 (kF hiệu dụng 3,7438e-8); R² f_z val 0,81 (sai phân thô, nhiễu hơn) | 1,0055; 0,90 (SG một phía) | không |
| Drag (đang tắt) | vel_masked c 0,336 / 0,308; không mask 0,355 / 0,327; tham chiếu khóa 0,352 / 0,328; KB 0,353 / 0,325. `pos_only`: c 0,42 / 0,42 nhưng R² val ≈ 0,01 — vị trí sai phân bậc hai ở 100 Hz quá nhiễu, KHÔNG phải xác nhận độc lập. Thêm drag: MAE att_forced val 0,093 → 0,067 m (−28 %) | v1: `pos_deriv` không độc lập | **có** |
| Mô-men roll/pitch | gain 0,21 / 0,095; R² val gain 1: −4,9 / −13,9; std dự đoán/đo (cùng S) 2,8 / 4,4. Thông cao 1 s (cùng toán tử): gain 0,53 / 0,37, R² val 0,34 / 0,35; 0,5 s: 0,63 / 0,52 | 0,14 / 0,07 (v1 có lệch toán tử) | **có** |
| Mô-men yaw | gain 0,77 (nominal) / 0,39 (sens); có quán tính rotor: gain kM 0,57 / 0,29, R² val 0,46 | 0,70 / 0,35 | **có** |
| Quán tính rotor (= 0 trong plant) | hệ số 1,34e-3 (KB 1,1e-3); R² ω̇_z val −0,04 → 0,46 (nominal), −0,40 → 0,17 (sens) | 1,04e-3 | **có** |
| Trễ RPM → ω̇ | roll/pitch −10 ms, yaw (có rotor) −10 ms; không ở mép | 0 / 0 / −10 | không |

Roll/pitch: chênh lệch lớn vẫn còn sau khi sửa toán tử. Đã loại: lệch toán tử (sửa ở v2), nhiễu RPM (làm mượt RPM không tăng gain), nguồn ω (quaternion cho cùng kết quả), trễ. Phần biến thiên chậm (< ~1 Hz) chiếm phần lớn chênh lệch, phần động vẫn ≈ 0,4–0,6 lần dự đoán.
Nguyên nhân CHƯA nhận dạng: trọng tâm lệch, lực từng motor không đều, quán tính rotor, quán tính thật khác prior, ảnh hưởng vòng kín (controller bù mô-men chưa mô hình) đều là giả thuyết cần kiểm riêng; dữ liệu hiện tại không phân biệt được chúng.

## Rollout h = 50, MAE vị trí VAL (all / vel_ok)
naive 0,435 / 0,374 · sim open 0,614 / 0,572 · P0 ω giữ nguyên 0,130 / 0,105 · sim att_forced 0,092 / 0,078 · numpy att_forced không drag 0,093 / 0,078 · có drag (khóa) 0,067 / 0,058.
Mọi mô hình kể cả naive thấp hơn trên vel_ok → chủ yếu do chọn cửa sổ; chỉ so mô hình trong cùng tập cửa sổ.
