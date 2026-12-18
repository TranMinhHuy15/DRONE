# EDA v1 — 4 lần chạy Colab của E4 (xe B), 27–28/11/2026

Mỗi notebook ứng với một lần chạy Colab và đọc đúng file zip kết quả của lần đó. Notebook **chỉ đọc**: không train, không đánh giá lại, không ghi vào thư mục kết quả gốc.

| Notebook | Lần chạy | Dữ liệu đọc (mặc định) | Hình |
|---|---|---|---|
| `eda_1_e4_p0_v1_1.ipynb` | P0 — kiểm thử, khả thi quỹ đạo, smoke, probe v1.1 | `p0_v1_1/colab_results/ket_qua_e4_p0.zip` | `figs/p0/` (9) |
| `eda_2_e4_p0b_v1_2b.ipynb` | P0b — so sánh PPO A/B (và v1.1) | `p0b_v1_2b/colab_results/ket_qua_e4_p0b.zip` (+ zip P0 để đối chứng) | `figs/p0b/` (7) |
| `eda_3_e4_p1e_v1_2.ipynb` | P1E — 15 policy, E1, E2 | `p1e_v1_2/colab_results/ket_qua_e4_p1e.zip` | `figs/p1e/` (16) |
| `eda_4_e4_p1e_sup_v1_2.ipynb` | Bổ sung — E2b, E2c, tổng hợp cơ chế | `p1e_v1_2/bo_sung/colab_results/ket_qua_e4_p1e_sup.zip` (+ zip P1E để kiểm toàn vẹn) | `figs/sup/` (6) |

## Chạy lại
- Cần Python 3.10+, `numpy`, `pandas`, `matplotlib`, Jupyter. Không cần simulator.
- Mở notebook, **Run all**. Đường dẫn mặc định: `E4_ROOT = D:\uav-drone-project\e4-xe-b`. Đổi ở ô tham số đầu tiên, hoặc đặt biến môi trường `E4_ROOT`, `EDA_DATA`, `EDA_DIR`.
- Zip được giải nén một lần vào `eda_v1/_data/<tên zip>/`.
- `ref_episodes_L2.csv`: họ quỹ đạo và đỉnh v, a, j của từng quỹ đạo val/test_id/ood_mag/struct_holdout, sinh từ `drone-xsim-v5/xsim_core/reference_e4.py` (mức L2). Nhờ file này notebook không cần import code mô phỏng.

## Phát hiện mới từ EDA (ngoài các báo cáo trước)
1. **act_none có tác động thật nhưng bị RMSE_pad che** (EDA 4 §3): ít rơi hơn (−4 điểm %) nhưng sai số khi bay hết tăng gấp đôi trên test_id (2,7 → 5,5 cm) và khoảng 8 lần trên standard (0,87 → 7,4 cm, kể cả hover). Hai tác động triệt tiêu trong RMSE_pad. → Lý do "TOP2 có thể là ảo" trong bản đánh giá bổ sung 28/11 không còn đứng vững.
2. **Mọi cơ chế khác tác động chủ yếu qua tỉ lệ rơi**, độ chính xác khi bay hết gần như không đổi (≤ 0,33 cm).
3. **Biến thiên do seed lớn hơn do simulator khoảng 6 lần** (SD 3,7 so với 0,61 cm); ở mức từng tập, trạng thái rơi khớp giữa 2 sim ở 98–99 % số tập (EDA 3 §3).
4. **Cấu hình A ổn định nhờ dừng sớm KL (54 % số vòng), B không cần** (EDA 2 §4).
5. Đính chính: số run có checkpoint cuối < 30/30 val là **7/15** (checkpoint cuối thật 1 003 520), không phải 6/15.
