# G4c · Đánh giá kết quả (12/12/2026) [SAU G4]

## Kỹ thuật: lượt chạy sạch
- Cổng resume đạt 10/10. Actor xuất lại bằng code mới trùng đúng từng số với actor G3 (Δ = 0). Chạy lại val trùng G3 từng tập, RMSE trùng tới 0,001 cm. Fingerprint chỉ khác ở code.
- Train tiếp 10 run lên 2.002.944 bước, learned_ok 10/10. Nạp lại checkpoint thật đạt 10/10.
- Chốt 20 actor trước khi mở test_p6. test_p6 đủ 4 × 3600/3600 tập, 0 trùng.

## Kết quả theo quy tắc khóa trước (test_p6, cf, seed 100–104)

| Nhãn | Vùng bay được TB /24 | Theo seed | RMSE thật-đo TB |
|---|---|---|---|
| nom_h1 1M | 8,6 | 9;8;9;8;9 | 2,62 cm |
| nom_h8 1M | 12,8 | 15;10;12;13;14 | 6,31 cm |
| nom_h1 2M | 8,6 | 9;8;9;8;9 | 2,25 cm |
| nom_h8 2M | 10,0 | 13;9;9;10;9 | 3,23 cm |

| Kiểm định | Hiệu TB | CI 95 % | Seed dương | p_Holm | Kết quả |
|---|---|---|---|---|---|
| **C1** cái giá RMSE thu hẹp: cost(1M) − cost(2M) | +2,70 cm | [+1,40; +3,90] | 5/5 | 0,039 | **XÁC NHẬN** |
| **C2** vùng nom_h8_2M − nom_h1_2M | +1,4 ô | [+0,2; +2,8] | 3/5 | 0,135 | **KHÔNG XÁC NHẬN** |
| S1 RMSE h8 2M − 1M | −3,07 cm | [−4,07; −2,09] | 0/5 | 0,019 | RMSE giảm rõ |
| S2 vùng h8 2M − 1M | −2,8 ô | [−4,0; −1,6] | 0/5 | 0,027 | vùng co lại rõ |
| S3 cái giá còn lại ở 2M | +0,99 cm | [+0,05; +2,17] | 4/5 | 0,181 | không có ý nghĩa thống kê |

**Kết luận theo đúng quy tắc đã khóa:** "lợi ích vùng bay được không còn rõ ở 2M". Cái giá RMSE giảm từ 3,7 cm xuống 1,0 cm (đã xác nhận).

## Diễn giải
1. **Train lâu hơn đổi độ bền lấy độ chính xác, và chỉ xảy ra ở nom_h8.** Từ 1M lên 2M, nom_h8 bám chính xác hơn hẳn (RMSE 6,3 → 3,2 cm) nhưng vùng bay được co lại (12,8 → 10,0 ô). Đây là cùng một kiểu đánh đổi đã thấy ở DR trong G3: càng train, policy càng chuyên vào actuator danh định.
2. **nom_h1 gần như không đổi.** Quy tắc SEL chọn checkpoint 0,6–1,4M cho cả 5 seed, vì RMSE val của nom_h1 **tăng** khi train quá khoảng 1,2M. Vì vậy "nom_h1 2M" thực chất là nom_h1 khoảng 1,2M. Baseline không được lợi gì từ ngân sách 2M.
3. **Lợi ích không biến mất, chỉ không còn vượt ngưỡng 0,9 ở nhiều ô.** Phân tích sau, mô tả, không phải kiểm định đã khóa: completion trung bình trên 24 ô của nom_h8_2M vẫn cao hơn nom_h1_2M **+0,11** (5/5 seed dương; ở 1M là +0,16). Ví dụ: ô (1,60) 0,49 so với 0,07; ô (2,30) 0,53 so với 0; ô (3,0) 0,88 so với 0,35. Thước đo "vùng" dùng ngưỡng cứng 0,9, nên các ô này không được tính dù cách biệt lớn. Không được dùng con số này thay cho C2. Nếu đưa vào bài thì ghi rõ là phân tích sau.
4. **Kết quả 1M lặp lại lần thứ 3.** Trên test_p6, hiệu vùng nom_h8_1M − nom_h1_1M là +4,2 ô (mô tả), sau test_p4 (G3, +5,0) và test_p5 (G3b, +5,0).

## Hệ quả cho bài báo (sửa câu chuyện cho trung thực)
- Không viết "history mở rộng vùng bay được" một cách vô điều kiện. Phải viết: **ở ngân sách 1M (cùng ngân sách cho mọi nhánh), history mở rộng vùng bay được, đổi lại RMSE cao hơn. Train tiếp tới 2M làm cái giá RMSE gần như biến mất (≈ 1 cm, không có ý nghĩa thống kê) nhưng lợi thế vùng bay được (ngưỡng 0,9) co lại và không còn được xác nhận.**
- Đóng góp mới, có thể là điểm mạnh nhất: **ngân sách train là một trục đánh đổi độ chính xác ↔ độ bền với actuator.** Mỗi checkpoint cần được báo cáo cùng ngân sách của nó. So sánh "có history / không history" ở một ngân sách duy nhất là chưa đủ.
- Cơ chế (G4) và tính đồng nhất qua engine (G4) vẫn giữ, nhưng chỉ cho actor 1M.

## Đề xuất tiếp (cần quyết định)
1. Viết bài với cách kể "đánh đổi theo ngân sách". Đủ số liệu cho ICUAS / workshop.
2. Nếu muốn khẳng định lợi ích ở mọi ngân sách: khóa trước một thước đo liên tục (completion trung bình trên lưới, hoặc vùng ở nhiều ngưỡng) **và** một quy tắc chọn checkpoint cân bằng độ chính xác với độ bền, rồi xác nhận trên split mới (test_p7). Không được dùng lại test_p6 để xác nhận thước đo mới.
3. G5 (độ dài lịch sử theo độ trễ) và bay thật vẫn là hướng nâng tầm.
