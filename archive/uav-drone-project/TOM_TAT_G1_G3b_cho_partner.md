# Drone RL cross-sim (xe B) · Tóm tắt G1 → G3b (11/12/2026)

Câu hỏi: vì sao policy PPO train trên cf thất bại khi actuator chậm hơn (trễ/τ lớn), và thêm lịch sử action vào quan sát có mở rộng vùng bay được không?
Đo: "vùng bay được" = số điểm (trên lưới 24 điểm trễ {0..3} × τ {0..80 ms}) có completion ≥ 0,9.

| Giai đoạn | Vai trò | Dữ liệu | Kết quả chính |
|---|---|---|---|
| G1 | Sàng lọc độ dài lịch sử N_H | val_p4, seed 0–1 | h1 8,6 → h8 12,5 vùng; chọn N_H = 8 |
| G2 | Sàng lọc nhánh: đối chứng hover, RPM, DR đo | val_p4, seed 0–1 | Lợi ích đến từ thông tin lịch sử (không phải đầu vào dài hơn); RPM không mở rộng; DR phủ 19,5 nhưng sai số 9,4 cm → G3 dùng nom_h8 |
| G3 | Xác nhận, khóa trước | test_p4 (mở 1 lần), seed mới 100–104 | **H1 xác nhận**: vùng +5,0 [3,8; 6,2], 5/5, p_Holm 0,004. Cái giá: sai số bám 2,3 → 5,7 cm |
| G3b | Xác nhận cơ chế (đối chứng lịch sử hover) | test_p5 (mở 1 lần), seed 100–104 | **H2 xác nhận**: nom_h8 − nom_h8m vùng +5,2 [3,8; 6,6], 5/5, p_Holm 0,006; h8m ≈ h1 (−0,2) |

Kết luận hiện tại: lịch sử 8 action mở rộng vùng bay được một cách chắc chắn, và lợi ích đến từ nội dung lịch sử (đối chứng hover không giúp), đổi lại độ chính xác; DR theo khoảng đo phủ gần hết lưới nhưng sai số ~12 cm; oracle cho thấy góc chậm khả học.

## File trên máy (D:\uav-drone-project\)
- G1: `g1-xe-b\v1b\` — code `g1_bundle.zip`, notebook, `README_G1.md`; kết quả `colab_results\ket_qua_g1.zip`, `G1_danh_gia.md`, notebook đã chạy
- G2: `g2-xe-b\v1\` — `g2_bundle.zip`, `g2_screen.ipynb`, `README_G2.md`; kết quả `colab_results\ket_qua_g2.zip`, `G2_danh_gia.md`
- G3: `g3-xe-b\v1\` — `g3_bundle.zip`, `g3_confirm.ipynb`, `README_G3.md`; kết quả `colab_results\ket_qua_g3.zip`, `G3_danh_gia.md`
- G3b: `g3b-xe-b\v1\` — `g3b_bundle.zip`, `g3b_confirm.ipynb`, `README_G3B.md`; kết quả `colab_results\ket_qua_g3b.zip`, `G3B_danh_gia.md`, notebook đã chạy
- Bối cảnh: `dinh-huong\DINH_HUONG_LAI_v2_07-12.md` (vì sao chuyển sang G1–G3 sau E3), `00_BAN_DO_O_D_07-12.md` (bản đồ thư mục)
- Bản cũ G1 `g1-xe-b\v1\` lỗi ngưỡng parity, đã thay bằng v1b; giữ lại để đối chiếu.
