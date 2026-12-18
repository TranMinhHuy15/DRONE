# G2 · Đánh giá kết quả + đề xuất thiết kế G3 (09/12/2026)

Nguồn: `ket_qua_g2.zip` (Drive, chạy 08/12, code 8373eae9…). val_p4, cf, lưới 24 điểm × 20 tập; 2 seed/nhánh; gộp đánh giá G1. Sàng lọc, chưa phải xác nhận.
6/6 run learned_ok; đánh giá 2 880/2 880 tập mới.

## 1. Kết quả theo quy tắc đã khóa

| Nhánh | Vùng /24 (theo seed) | Comp TB lưới | thật-đo | cf d1/τ60 | cf d2/τ60 | rmse_c thật-đo |
|---|---|---|---|---|---|---|
| nom_h1 (P1, 5 seed) | 8,6 (8–9) | 0,445 | 0,94 | 0,08 | 0,00 | 2,6 cm |
| nom_h8m (đối chứng hover) | 9,5 (10; 9) | 0,481 | 1,00 | 0,10 | 0,00 | 2,8 cm |
| nom_h1r (RPM) | 9,5 (11; 8) | 0,501 | 1,00 | 0,12 | 0,00 | 2,4 cm |
| nom_h8 (G1) | 12,5 (12; 13) | 0,588 | 1,00 | 0,75 | 0,00 | 3,5 cm |
| **drm_h8 (DR đo + N_H 8)** | **19,5 (19; 20)** | **0,833** | 1,00 | 1,00 | 1,00 | **9,4 cm** |
| oracle_slow_h8 (G1) | 17,0 | 0,788 | 0,97 | 0,97 | 0,97 | 7,3 cm |

- **D1 thông tin lịch sử: ĐẠT, nhưng sát ngưỡng.** vùng(h8) − vùng(h8 hover) = 2 và 4 điểm (cần ≥ 2). Completion TB lưới: hover 0,48 ≈ h1 0,45, còn h8 0,59 → lợi ích đi kèm thông tin lịch sử, không phải do đầu vào dài hơn. Tuy nhiên hover seed 0 hơn P1 seed 0 tới 2 điểm (trôi phần mềm / biến thiên train lại ±2), bằng đúng biên của D1 ở seed 0 → cần 5 seed ở G3.
- **D2 DR theo khoảng đo: KHÔNG ĐẠT vì độ chính xác.** Phủ rộng nhất trong mọi nhánh (19,5/24, cả 3 điểm neo = 1,00, hơn cả oracle-slow), nhưng sai số bám ở điểm thật-đo 9,4 cm so với 3,5 cm của nom_h8 (dung sai +1 cm).
- **D3 RPM: hợp lệ nhưng không mở rộng vùng** (9,5 ≈ h1). RPM giữ chính xác (2,4 cm) nhưng không thay được lịch sử dài trong thiết lập này.
- **Cấu hình G3 theo quy tắc khóa: `nom_h8`.**

## 2. Phát hiện quan trọng: đánh đổi chính xác ↔ bền vững thay đổi theo quá trình train (DR đo)

Val trên 4 góc hộp đo theo checkpoint (completion / RMSE_pad):

| Bước | s0: d1/τ30 | s0: d2/τ60 | s1: d1/τ30 | s1: d2/τ60 |
|---|---|---|---|---|
| 400k | 0,97 / 12,8 cm | 0,97 / 14,1 | 1,00 / 13,5 | 1,00 / 14,5 |
| 600k | 1,00 / 6,9 | 1,00 / 6,8 | 1,00 / 8,9 | 0,97 / 11,2 |
| 800k | 1,00 / 4,4 | 0,87 / 15,6 | 1,00 / 5,9 | 0,97 / 6,8 |
| 1M | 1,00 / 3,6 | **0,73** / 25,3 | 1,00 / 4,7 | **0,73** / 23,5 |

Càng train, policy càng chính xác ở plant nhanh nhưng mất dần góc chậm. Quy tắc chọn ckpt (completion trước) lấy 600k/400k → bền nhưng kém chính xác. Không ckpt nào đạt cả hai ở s0. Đây là đánh đổi thật của PPO + DR trên miền này, không phải lỗi chọn ckpt; cùng kiểu "chính xác hơn nhưng giòn hơn" đã thấy ở P0b/P1 (7/15 run suy giảm cuối train).

## 3. Đề xuất thiết kế G3 (cần duyệt trước khi code; khóa trước khi mở test_p4)

- **Seed mới 100–104 cho mọi nhánh** (seed 0–1 đã dùng để chọn N_H và quy tắc → dùng lại là lời nguyền người thắng).
- **Họ chính (H1 xác nhận):** nom_h8 vs nom_h1 train lại cùng lượt; ghép theo seed (5 cặp); điểm cuối chính: vùng bay được trên lưới 24 điểm × 30 tập test_p4; kèm completion TB lưới và rmse_c ở điểm thật-đo; bootstrap theo seed, Holm trong họ.
- **Họ phụ (báo cáo, khai báo trước):** drm_h8 (đánh đổi phủ ↔ chính xác), oracle_slow_h8 (khả thi, 1M bước — G1 cho thấy đạt trước 1M), so với nom_h8.
- **Mô tả:** 3 điểm neo trên pyb và mj cho nom_h1 / nom_h8 (lặp lại cùng seed; bổ trợ E1).
- **Ngân sách:** 20 run × ≈ 0,9 h / 2 tiến trình ≈ 9–10 h + đánh giá test_p4 (≈ 14 400 tập, 2,5–3 h) → **2 phiên Colab**, phục hồi từ Drive như các lượt trước.
- Hạn mục tiêu: ICUAS 2027 (nộp 5/2/2027).
