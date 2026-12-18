# G3 · xác nhận trên test_p4 (09/12/2026)

1. Tải `g3_bundle.zip` lên `MyDrive/uav-drone-project/`. Giữ nguyên `e4_outputs/G1`, `e4_outputs/G2` trên Drive.
2. Mở `g3_confirm.ipynb` trên Colab (runtime CPU) → Run all. **Phiên 1** (≈ 10 h): kiểm trước + train 20 run.
3. Hết giờ / ngắt → mở lại đúng notebook, Run all. **Phiên 2** (≈ 3,5 h): phục hồi từ Drive, cổng + chốt actor, mở test_p4, thống kê.
4. Xong: `e4_outputs/ket_qua_g3.zip` trên Drive → gửi zip + notebook đã chạy.

Thiết kế (khóa trước khi mở test_p4, `experiments/stats_g3.py`):
- Seed mới 100–104; 4 nhánh: nom_h1 (train lại), nom_h8 (cấu hình G2 chọn), drm_h8, oracle_slow_h8; PPO B 1M bước trên cf.
- Họ chính (Holm 3 phép), nom_h8 − nom_h1 theo seed: vùng bay được (chính), completion TB lưới, rmse_c thật-đo.
- H1 XÁC NHẬN khi CI 95 % của vùng > 0, ≥ 4/5 seed dương, p_Holm < 0,05.
- Họ phụ (Holm 3 phép): drm_h8 − nom_h8 (vùng, rmse_c); oracle_slow_h8 − nom_h8 (completion tại trễ 2 / τ 60 ms).
- Mô tả: 3 điểm neo trên pyb và mj cho nom_h1, nom_h8.
