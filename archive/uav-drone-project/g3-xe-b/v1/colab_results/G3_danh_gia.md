# G3 · Kết quả xác nhận trên test_p4 (10/12/2026)

Nguồn: `ket_qua_g3.zip` (cùng thư mục). cf, lưới 24 điểm × 30 tập, seed 100–104, 4 nhánh × 5 seed.
Toàn vẹn: cổng ckpt 20/20, chốt sha256 20 actor trước khi mở test, 16 200 tập (4×3 600 cf + 4×450 pyb/mj), 0 bản trùng.

| Nhánh | Vùng /24 (theo seed) | Comp TB | thật-đo | cf d1/τ60 | cf d2/τ60 | rmse_c thật-đo |
|---|---|---|---|---|---|---|
| nom_h1 (baseline) | 9,4 (11;8;9;9;10) | 0,474 | 0,99 | 0,01 | 0,00 | 2,30 cm |
| nom_h8 | 14,4 (16;15;12;15;14) | 0,644 | 1,00 | 0,94 | 0,00 | 5,65 cm (2,9–8,7) |
| drm_h8 | 19,2 | 0,826 | 1,00 | 1,00 | 0,99 | 12,26 cm (4,3–17,2) |
| oracle_slow_h8 | 18,6 | 0,816 | 1,00 | 1,00 | 0,99 | 8,83 cm |

## Họ chính (Holm), nom_h8 − nom_h1, ghép theo seed
- Vùng bay được: +5,0 [3,8; 6,2], 5/5 seed, p_Holm 0,004
- Completion TB lưới: +0,170 [0,143; 0,191], 5/5, p_Holm 0,0009
- rmse_c thật-đo: +3,34 cm [1,60; 5,19], 5/5, p_Holm 0,031 (TỆ hơn)

**H1 XÁC NHẬN** theo quy tắc khóa trước (CI > 0, ≥ 4/5 seed dương, p_Holm < 0,05). Lặp lại G1/G2 trên seed mới + test khóa.

## Lưu ý trung thực
- Cái giá chính xác: h8 tăng sai số bám ở điểm thật-đo ~2,5 lần (2,3 → 5,7 cm), có ý nghĩa, 5/5 seed. G2 (seed 0–1) chỉ thấy 3,5 cm. Kết luận đúng: mở rộng vùng bay được, đổi lại độ chính xác.
- nom_h8 vẫn không bay được góc chậm d2/τ60 (0,00).
- Họ phụ: drm_h8 − nom_h8 vùng +4,8 [4,0; 6,0] 5/5 p_Holm 0,002; rmse_c +6,6 cm [1,0; 11,8] 4/5 p_Holm 0,106 (không đủ ý nghĩa). 4/5 run drm chọn ckpt 400k.
- Oracle d2/τ60 = 0,99 [0,97; 1,00] ≥ 0,95: góc chậm khả học; thất bại của nom do phân phối train.
- pyb/mj tại 3 điểm neo khớp cf (completion lệch ≤ 0,02; rmse lệch ≤ 0,8 cm). Mô tả, cùng seed, không phải bằng chứng độc lập.
- 5 seed: sign-flip chính xác không thể < 0,0625; p theo t-test như đã khóa.
- Benchmark tự dựng: không có số paper so trực tiếp; baseline là nom_h1.
