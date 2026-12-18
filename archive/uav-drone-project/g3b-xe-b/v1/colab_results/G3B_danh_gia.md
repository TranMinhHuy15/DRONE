# G3b · Kết quả xác nhận cơ chế trên test_p5 (11/12/2026)

Nguồn: `ket_qua_g3b.zip`, notebook đã chạy `g3b_confirm_executed.ipynb`. cf, lưới 24 điểm × 30 tập, seed 100–104.
Toàn vẹn: kiểm trước 12/12 đạt; 10 actor G3 khớp sha256 G3_FROZEN; 5 run nom_h8m mới learned_ok 5/5; nạp ckpt 15/15; chốt 15 actor trước khi mở test_p5; 10 800/10 800 tập, 0 trùng.

| Nhánh | Vùng /24 (theo seed) | Comp TB | thật-đo | cf d1/τ60 | cf d2/τ60 | rmse_c thật-đo |
|---|---|---|---|---|---|---|
| nom_h1 | 8,8 (9;8;9;9;9) | 0,466 | 0,99 | 0,01 | 0,00 | 2,34 cm |
| nom_h8 | 13,8 (16;13;12;13;15) | 0,635 | 0,99 | 0,91 | 0,00 | 5,97 cm |
| nom_h8m (lịch sử hover) | 8,6 (9;8;8;10;8) | 0,456 | 0,99 | 0,03 | 0,00 | 2,40 cm |

Họ chính (Holm 2), nom_h8 − nom_h8m: vùng +5,2 [3,8; 6,6] 5/5, p_Holm 0,006; completion +0,178 [0,129; 0,227] 5/5, p_Holm 0,006.
→ **H2 XÁC NHẬN**: lợi ích đến từ nội dung lịch sử, không phải đầu vào dài hơn.

Họ phụ (Holm 3):
- S1 nom_h8 − nom_h1 vùng +5,0 [3,8; 6,2] 5/5, p_Holm 0,006 → H1 lặp lại trên test mới (cùng actor G3).
- S2 nom_h8m − nom_h1 vùng −0,2 [−0,8; 0,4] 1/5, p_Holm 0,62 → lịch sử không thông tin ≈ h1.
- S3 rmse_c thật-đo nom_h8 − nom_h8m +3,57 cm [1,53; 5,77] 5/5, p 0,044, p_Holm 0,087 → cùng hướng cái giá chính xác ở G3, nhưng không đủ ý nghĩa sau Holm trong họ phụ.

Nhất quán: G2 (val, 2 seed) h8m 9,5 ≈ h1 8,6; G3 (test_p4) h1 9,4 / h8 14,4; G3b (test_p5) h1 8,8 / h8 13,8.
Giới hạn: 5 seed (p dấu chính xác ≥ 0,0625); nom_h1/nom_h8 dùng lại actor G3 → S1 là dữ liệu test mới, không phải seed train mới; chỉ cf; góc d2/τ60 vẫn 0 cho mọi nhánh nominal; chưa bay thật.
