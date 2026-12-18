# G1 · sàng lọc lịch sử action (07/12/2026)

1. Tải `g1_bundle.zip` lên `MyDrive/uav-drone-project/` (cạnh các bundle cũ).
2. Mở `g1_screen_act_hist.ipynb` trên Colab → Run all. Khoảng 6,5–7 h, 1 phiên.
3. Xong: notebook tải về `ket_qua_g1.zip` → gửi lại zip + notebook đã chạy.

Quy tắc chọn N_H* (khóa trước khi chạy, chỉ val_p4, nhánh danh định seed 0–1):
- Ứng viên N_H ∈ {4, 8, 16} hợp lệ nếu ở điểm thật-đo (trễ 1, τ 30 ms): completion ≥ 0,95 và rmse_c ≤ rmse_c của N_H = 1 + 1 cm.
- N_H* = vùng bay được (số điểm lưới có completion ≥ 0,9) trung bình lớn nhất; hòa → N_H nhỏ hơn.
- Sàng lọc H1 ĐẠT nếu vùng(N_H*) ≥ vùng(N_H = 1) + 2 điểm ở CẢ hai seed (ghép theo seed).
Sàng lọc 2 seed không phải kết quả xác nhận; xác nhận ở G3 (5 seed, test_p4 khóa).
Không train lại policy cũ: 5 P1 (N_H = 1) và 5 DR P3 chỉ được đánh giá lại trên val_p4.

## v1b (08/12)
Sửa ngưỡng parity (1e-6 → 1e-5) làm 2 run N_H 16 dừng ở bước chọn checkpoint. Run all lại: bỏ qua phần đã xong trên Drive, chỉ chọn checkpoint cho 2 run N_H 16 rồi chạy tiếp. Ô kiểm trước chạy lại (code mới) khoảng 30–40 phút.
