# Knowledge base, lượt v5.1 (25/11/2026) — chỉ chạy lại phần IDSIA

## v5.1 (sau review 25/11)
- `kb_data_idsia`: xuất đủ mô hình lệnh → RPM cho plant (`kb_summary.json` → `kb.m2.model`): 4 cặp gain/offset riêng từng motor, d = 1 mẫu, τ = 0,03 s, dt = 0,01 s, công thức lọc bậc 1 rời rạc và miền hợp lệ. R² val: riêng từng motor 0,7128; một cặp gộp 0,7057 (cặp gộp chỉ để tham khảo, không đưa vào plant). Bảng `table_m2_cmd_to_rpm_model_per_motor.csv`.
- M3b (J_r/J_z ≈ 1,11e-3): ghi là **ước lượng hiệu dụng từ hồi quy, cần kiểm thêm**, không dùng như tham số vật lý đã xác nhận.
- `kb_atlas`: ô M6 của NanoBench = **N/A** (không có phép đo có kiểm soát f(3 cm)/f(1 m)); giá trị 1,086 chỉ còn ở `kb.observations` như quan sát định tính.
- Thư mục này nay chứa đủ 5 nguồn đầu vào của atlas (bốn nguồn v4 giải nén từ zip v4, hash khớp provenance) → chạy lại atlas tại đây với `KB_RESULTS=<thư mục này>`.
- `kb_data_nanobench_outputs` (v4, không chạy lại) vẫn ghi M6 là "dấu hiệu +9% ở h/R < 2", độ tin cậy thấp, `status = qualitative sign only` — đúng bản chất quan sát định tính; atlas không còn đưa con số này vào ma trận.


Lượt v4 (`..\v4\`) giữ nguyên để đối chiếu. Lượt này chỉ chạy lại những gì bị ảnh hưởng bởi:
1. lỗi ghép main ↔ raw của v4 (main `square_run1` ghép nhầm raw `square_run5` do giới hạn offset 900 mẫu);
2. split mới của dự án cho IDSIA: **fit** = run1–3 chirp/random/square (9 chuyến), **val** = run4 mỗi họ (3), **test** = melon 1–3 (chỉ báo cuối); raw `square_run5` chỉ dùng cho actuator, thuộc fit.

| Notebook | Lượt v5 | Lý do |
|---|---|---|
| `kb_data_idsia` | **chạy lại** (`kb_version = v5-2026-11-25`) | đọc dữ liệu IDSIA, dùng ghép main ↔ raw và split |
| `kb_atlas` | **chạy lại** | tổng hợp; bảng provenance ghi phiên bản từng nguồn |
| `kb_data_nanobench`, `kb_sim_pybullet`, `kb_sim_mujoco`, `kb_sim_crazyflow` | giữ kết quả v4 (bản sao trong thư mục này) | không đọc dữ liệu IDSIA |

## Đã đổi trong `kb_data_idsia`
- Split và ghép main ↔ raw lấy trực tiếp từ `drone-xsim-v5/xsim_data/idsia.py` (một nguồn sự thật). Chọn chuyến raw theo 4 kênh motor; lệnh và Vbat gắn theo offset **trạng thái**; ghi riêng độ dịch RPM (0 đến −3 mẫu).
- Mọi tham số fit trên 9 chuyến fit. Báo R² trên fit, val và test tách riêng. Dự đoán h = 50 báo trên val (để chọn mô hình) và test (giao thức paper).
- M2 (lệnh → RPM): chỉ fit + raw square_run5, lệnh và eRPM cùng trục raw, glitch eRPM bị mask; tổng hợp `b_fix`, γ giữa chuyến, gain/offset chỉ từ fit (v4 có lẫn melon). d = 10 ms, τ = 30 ms là trễ **hiệu dụng** trên lưới 10 ms.
- `ARM_XY` = 0,03535 m (IDSIA Fig. 2: khoảng cách vuông góc tới trục; v4 chia thêm √2). J_x suy từ hồi quy được ghi rõ **không phải phép đo J** (hệ số hồi quy bị suy giảm).
- Diễn giải code IDSIA: cặp (J_z, Kc) của code và cặp (J_z, k_M) của paper cho cùng k_M/J_z ≈ 2,39e-6; dấu yaw của code ngược Eq. 5 và dữ liệu.
- k_F của dự án (fit 9 chuyến) ghi tách khỏi 3,72e-8 của IDSIA (tham chiếu, fit của tác giả).

## So với v4
`so_sanh_idsia_v4_v5.csv`. Tóm tắt: k_F 3,739e-8 → 3,744e-8; M2 d/τ không đổi (10/30 ms); γ gộp 0,657 → 0,623; ρ 0,305 → 0,344; c_x 0,361 → 0,353; MAE h50 test (P2 quay + drag) 0,1078 → 0,1070 m. Lỗi ghép chuyến của v4 chỉ ảnh hưởng mục 3 (bảng đơn vị) và trace E1; M2 đọc raw theo tên nên không bị lệch chuyến, nhưng v4 có lẫn val/test trong tổng hợp.

## Chạy lại
Không cần Jupyter: `python run_nb.py kb_data_idsia.ipynb da_chay/kb_data_idsia.ipynb` với biến môi trường
`XSIM_REPO=<drone-xsim-v5>`, `KB_REPOS=<thư mục upstream chứa nanodrone-sysid-benchmark>`, `IDSIA_DEV_RAW=<raw-idsia-dev>`, `NB_OUT=<thư mục>/kb_data_idsia_outputs`, `KB_VERSION=v5-2026-11-25`.
Atlas: `KB_RESULTS=<thư mục này> NB_OUT=<thư mục này>/kb_atlas_outputs python run_nb.py kb_atlas.ipynb da_chay/kb_atlas.ipynb`.
Trên Colab: chạy notebook như thường sau khi đặt các biến trên. Sandbox 25/11 (v5.1): 18 cell, 0 lỗi, 13/13 assert PASS; atlas 9 cell, 0 lỗi, provenance đủ 5 nguồn.
