# G5 · Đánh giá kết quả (13/12/2026) [SAU G4c]

## Kỹ thuật: lượt chạy sạch
- Chạy trên máy 8 nhân, 7 job song song.
- Kiểm trước đạt hết (test_g5 11/11). 20 run mới đều đạt learned_ok 20/20. Nạp lại checkpoint thật đạt 20/20.
- Chốt 30 actor trước khi mở test_p7. test_p7 đủ 6 × 3600/3600 tập, 0 trùng.

## Kết quả theo quy tắc khóa trước (test_p7, cf, ngân sách 1M, seed 100–104)

| N_H | Vùng /24 | Completion TB lưới | RMSE thật-đo (ô danh định) |
|---|---|---|---|
| 1 | 9,4 | 0,478 | 2,5 cm |
| 2 | 9,8 | 0,481 | 2,9 cm |
| 4 | 10,2 | 0,502 | 3,5 cm |
| 8 | 14,4 | 0,641 | 6,4 cm |
| 12 | 15,0 | 0,673 | **15,8 cm** |
| 16 | 17,2 | 0,794 | **10,9 cm** |

| Kiểm định | Ước lượng | CI 95 % | p_Holm | Kết quả |
|---|---|---|---|---|
| P1 quy luật cửa sổ ρ(T_eff, W*) | +0,61 (16 ô) | [+0,52; +0,71] | 0,0002 | **XÁC NHẬN** |
| P2 độ dốc completion / lần gấp đôi N_H | +0,076 | [+0,064; +0,086], 5/5 seed | 0,0002 | **XÁC NHẬN** |

- Mô tả: tỉ số phủ trung vị k = W/T_eff ≈ 1,8, tức lịch sử cần dài khoảng 1,8 lần trễ hiệu dụng của motor.
- Theo completion, N_H = 16 tốt nhất ở cả 5 seed.
- Không N_H nào (kể cả 16) bay được 8 ô chậm nhất: d = 2 với τ ≥ 45, và d = 3 với τ ≥ 15.

## Hạn chế quan trọng (phân tích sau, không nằm trong quy tắc khóa)
1. **"Bay được" chỉ nghĩa là không rơi, không có nghĩa là bám chính xác.** Trên các ô bay được, trung vị RMSE là 2–3 cm ở N_H = 1–2, 3–12 cm ở N_H = 8, và **12–19 cm ở N_H = 12–16**. Nếu thêm điều kiện RMSE ≤ 10 cm thì vùng bay được còn: h1 9,4, h2 9,8, h4 9,6, h8 10,0, **h12 0, h16 1,8**. Với điều kiện ≤ 5 cm thì h8 chỉ còn 4,0 và h1 là 8,0.
   → Lợi ích "vùng bay được" của lịch sử dài là lợi ích về **sống sót** (không rơi) trong khi độ chính xác giảm mạnh. Ở ngân sách 1M, lịch sử dài cho policy "bền nhưng lỏng".
2. **Ngân sách 1M có khả năng chưa đủ cho đầu vào dài.** Ở val, RMSE_pad của N_H = 12–16 là 7–19 cm, so với 2–7 cm ở N_H = 2–4. Có 4/10 run được chọn ở checkpoint 0,6–0,8M. G4c đã cho thấy train thêm thì độ chính xác tăng nhưng vùng bay được co lại, nên không thể suy kết quả này cho ngân sách lớn hơn.
3. **Trễ thuần nặng hơn quán tính (mô tả).** T_eff = 10·d + τ coi 1 bước trễ ngang với 10 ms τ, nhưng dữ liệu cho thấy trễ khó hơn nhiều. Ô (d = 0, τ = 60), T_eff = 60 ms, chỉ cần W* = 1. Ô (d = 3, τ = 0), T_eff = 30 ms, lại cần W* = 8. ρ = 0,61 là có thật nhưng quy luật chỉ là xấp xỉ. Một chỉ số trễ có trọng số lớn hơn cho d có thể khớp tốt hơn, nhưng đó là phân tích sau và phải xác nhận trên split mới.

## Đánh giá trung thực
- **Ổn về mặt quy trình**: khóa trước, test mới, đủ dữ liệu, cả hai luật đạt với biên rộng.
- **Ổn về khoa học, với điều kiện viết đúng phạm vi**: "ở ngân sách cố định, cửa sổ lịch sử cần tăng theo độ chậm của motor để policy *không rơi*, với W ≈ 1,8·T_eff". **Không được** viết là "lịch sử dài giúp bay tốt hơn", vì độ chính xác giảm mạnh.
- Ghép với G4c thành câu chuyện nhất quán: **lịch sử hành động dịch chuyển policy dọc một đường biên Pareto giữa độ bền và độ chính xác; ngân sách train dịch chuyển ngược lại.** Đây là đóng góp rõ, đo được và trung thực.

## Đề xuất cho bài
- Hình chính: biên Pareto "vùng sống sót ↔ RMSE" cho N_H = 1…16 (G5) và cho 1M ↔ 2M (G4c).
- Bảng: vùng bay được ở ba ngưỡng (chỉ không rơi; RMSE ≤ 10 cm; RMSE ≤ 5 cm), ghi rõ ngưỡng chính xác là phân tích sau.
- Quy tắc thiết kế cho người làm thực tế: chọn N_H sao cho N_H·10 ms ≈ 1,5–2 × (trễ + τ) nếu ưu tiên không rơi; ưu tiên chính xác thì giữ N_H nhỏ và train đủ.
