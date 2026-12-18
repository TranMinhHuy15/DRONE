# G3b · xác nhận cơ chế trên test_p5 (10/12/2026)

1. Tải `g3b_bundle.zip` lên `MyDrive/uav-drone-project/`. **Giữ nguyên `e4_outputs/G3`** (10 actor G3 dùng lại, chỉ đọc).
2. Mở `g3b_confirm.ipynb` trên Colab (runtime CPU, cùng tài khoản Drive với G3) → Run all. 1 phiên ≈ 5,5–6,5 h. Giữ tab mở, cắm sạc, tắt Sleep.
3. Ngắt giữa chừng → mở lại đúng notebook, Run all: phục hồi từ `e4_outputs/G3B`, bỏ qua phần đã xong.
4. Xong: `e4_outputs/ket_qua_g3b.zip` trên Drive → gửi zip.

Thiết kế (khóa trước khi mở test_p5, `experiments/stats_g3b.py`):
- 3 nhánh, seed 100–104: nom_h1, nom_h8 (actor G3, sha256 phải khớp G3_FROZEN) + nom_h8m MỚI (lịch sử 8 lệnh luôn là hover).
- test_p5: split mới (mã 8), chưa dùng cho policy nào. Lưới 24 điểm × 30 tập × 15 actor = 10 800 tập trên cf.
- Họ chính (Holm 2 phép), nom_h8 − nom_h8m: vùng bay được (chính), completion TB lưới.
- H2 XÁC NHẬN (lợi ích đến từ nội dung lịch sử) khi CI 95 % vùng > 0, ≥ 4/5 seed dương, p_Holm < 0,05.
- Họ phụ (Holm 3 phép): nom_h8 − nom_h1 vùng (lặp H1 trên test mới, cùng actor), nom_h8m − nom_h1 vùng, rmse_c thật-đo nom_h8 − nom_h8m.
- Giới hạn khai trước: nom_h1/nom_h8 là actor G3 → lặp H1 ở đây là dữ liệu test mới, không phải seed train mới.
