# G2 · sàng lọc tiếp (08/12/2026)

1. Tải `g2_bundle.zip` lên `MyDrive/uav-drone-project/`. **Giữ nguyên** `e4_outputs/G1/` trên Drive (G2 đọc kết quả G1 từ đó).
2. Mở `g2_screen.ipynb` trên Colab (runtime CPU) → Run all. Khoảng 4,5–5 h, 1 phiên. Kiểm trước khoảng 45–50 phút (có smoke đầu-cuối cho 3 nhánh mới).
3. Xong: `e4_outputs/ket_qua_g2.zip` trên Drive (và tải về nếu tab còn mở) → gửi zip + notebook đã chạy.

Ba nhánh (N_H = 8 cố định từ G1), seed 0–1, PPO B 1M bước, cf:
- `drm_h8`: DR theo khoảng đo (trễ {1, 2} mẫu × τ U[30, 60] ms) + lịch sử 8 lệnh.
- `nom_h8m`: đối chứng — lịch sử 8 lệnh nhưng luôn là action hover.
- `nom_h1r`: thêm 4 chiều RPM rotor vào quan sát (lịch sử 1 lệnh).

Quy tắc khóa trước (`experiments/stats_g2.py`):
- D1 thông tin lịch sử: vùng(h8) − vùng(h8 hover) ≥ 2 điểm ở cả 2 seed.
- D2 DR theo khoảng đo: completion ≥ 0,9 tại 3 điểm neo (trễ 1/τ 30, trễ 1/τ 60, trễ 2/τ 60) ở cả 2 seed, và rmse_c tại điểm thật-đo ≤ nom_h8 + 1 cm.
- D3 RPM: hợp lệ nếu completion điểm thật-đo ≥ 0,95 và rmse_c ≤ nom_h1 + 1 cm.
- Cấu hình G3: D2 đạt → drm_h8; nếu không, D3 hợp lệ và vùng ≥ nom_h8 → nom_h1r; còn lại → nom_h8. G3 luôn kèm nom_h1 train lại, nom_h8, oracle_slow_h8; 5 seed; test_p4 mở một lần.
