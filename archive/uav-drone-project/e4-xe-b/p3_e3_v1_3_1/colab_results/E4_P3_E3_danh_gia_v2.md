# E4 · P3 + E3 — đánh giá kết quả (protocol v1.3.1) · 30/11/2026 · v2 (thêm kiểm lỗi, sửa câu về cơ chế)

Nguồn: `ket_qua_e4_p3_campaign_e3.zip`, `e4_p3_campaign_e3_v1_3_1_imple.ipynb` (chạy 29/11, một phiên, không phục hồi). Bundle `c1b44529b299c6da`, code `a32b167e…`.

## 1. Đường ống — đạt hết

- Kiểm trước chiến dịch: drive_io 7/7, mirror_train 3/3 (mã thoát, checksum, phục hồi), dr_e4 7/7, e4_conditions 26/26, eval_identity 6/6, select_ckpt 8/8, ppo_v12 4/4, stats_gates 9/9, stats_e4 7/7, stats_p3 10/10.
- 15/15 run train đủ 1M bước, chọn checkpoint, gương đủ; nạp checkpoint thật 15/15; chốt 20 actor bằng sha256 trước khi mở test_p3; E3 đủ 19/19 job, **6 990/6 990 tập**, 0 trùng; stats_p3 kiểm lại 20/20 actor khớp danh sách chốt.
- Thời gian thật: 0,68–0,92 h/run (300–410 bước/s), tức nhanh hơn ước lượng 4–7 h cho cả chiến dịch.
- Lỗi hiển thị nhỏ (không ảnh hưởng kết quả): ô phục hồi in "còn train: −15" (đảo bit trên cột object); khối mô tả ghi tên khối vào cột `family`.

## 2. Ngưỡng học (giữ mọi run, gắn cờ, không thay seed)

| Phương pháp | learned_ok | Val completion của checkpoint đã chọn |
|---|---|---|
| oracle-none | 5/5 | 30/30 cả 5 |
| oracle-slow | **0/5** | 17–19/30 (0,57–0,63) |
| DR-chung | **0/5** | 118–120/150; **act_slow 0/30 ở cả 5 run và ở mọi ứng viên** (200k → 1M); 4 điểm còn lại 0,93–1,00 |

DR "không đạt" hoàn toàn vì một góc lưới (act_slow). Lựa chọn checkpoint không phải nguyên nhân: không ứng viên nào có act_slow > 0.

## 3. Kết quả chính (cf, test_p3, 5 seed ghép cặp)

| Họ chính (Holm 4 phép) | Hiệu DR − nom | CI 95 % | p_Holm | Ghi chú |
|---|---|---|---|---|
| act_slow, 1 − completion | 0 điểm % | [0; 0] | 1 | cả hai 0/150 |
| act_slow, RMSE_pad | −2,17 cm | [−3,51; −1,15] | 0,146 | **không dùng được** (≥ 90 % tập bão hòa); chỉ phản ánh DR rơi muộn hơn (TTF trung vị 1,26 s so với 0,59 s) |
| act_none, 1 − completion | 0 | [0; 0] | 1 | cả hai 150/150 |
| act_none, RMSE_pad | +1,70 cm (DR kém hơn) | [−0,47; +4,82] | 1 | CI chứa 0 |

**Rec_DR** (Gap_nom có CI hoàn toàn dương ở act_slow cả hai loss và act_none RMSE_pad):
- act_slow: Gap_nom = 69,3 điểm % completion [67,3; 71,3]; **Rec_DR = 0,00** (completion), 0,03 [0,02; 0,05] (RMSE_pad).
- act_none, RMSE_pad: Gap_nom = 4,31 cm [2,94; 5,52]; Rec_DR = −0,39 [−1,61; 0,10].
- act_none, completion: không đo được (Gap_nom ≤ 0).

→ **Với miền DR chung đã khóa, DR không khôi phục được phần nào khoảng cách nominal–oracle ở cả hai đầu mút.**

## 4. Họ phụ và mô tả

- **Oracle rất chuyên biệt**: oracle-none trên nominal 0/150 (rơi trung vị 0,35 s); oracle-slow trên nominal 75 %, act_none 76 %. Chi phí danh định của cả hai có CI xa 0.
- **DR có lợi ở vùng giữa**: nominal 99,3 % so với 94,7 % (+4,7 điểm % [2,0; 8,0], p_Holm 0,21); act_d0_t60 94 % so với 87 %; act_d2_t0 99 % so với 97 %. Đổi lại, sai số bám trên tập hoàn tất lớn hơn (nominal rmse_c 5,5 cm so với 2,3 cm).
- **Chéo sim**: pyb và mj cho số gần như trùng cf ở mọi ô (vd act_slow oracle 69/71/69 %). Đây là đánh giá lặp của cùng 5 seed, nên chỉ cho thấy hiệu ứng actuator này không phụ thuộc engine động lực học; không phải bằng chứng độc lập.
- **Mellinger** (một controller, không có CI theo seed): act_slow 60 %, act_none 47 %, các điểm khác 100 %.

## 5. Cơ chế (chẩn đoán, không phải kiểm định) — monitor huấn luyện DR, 30 % cuối, 5 run

Tỉ lệ episode bay đủ 10 s theo (trễ, τ):

| trễ \ τ (ms) | 0–15 | 15–30 | 30–45 | 45–60 |
|---|---|---|---|---|
| 0 | 1,00 | 0,99 | 0,99 | 0,92 |
| 1 | 0,99 | 0,99 | 0,92 | 0,72 |
| 2 | 0,92 | 0,74 | 0,37 | **0,02** |

Ô góc được rút khoảng 1/12 số episode (307 tập trong 30 % cuối), nên lỗi không do thiếu mẫu. Tỉ lệ thành công giảm dần về góc chậm, và ngay cả oracle-slow cũng chỉ đạt khoảng 0,6–0,7.
(v2) Đường học theo bước (mục 8) cho thấy oracle-slow **chững ở khoảng 0,55–0,58 từ 400k đến 1M**, DR chững ở khoảng 0,78 từ 400k. Vì vậy **chưa phân biệt được** hai giải thích: (i) act_slow gần giới hạn khả thi với quan sát và tần số hiện tại; (ii) PPO cấu hình B bị kẹt ở cực trị địa phương, có thể thoát nhờ ngân sách hoặc siêu tham số khác. Không viết "vách khả học" như một kết luận.

## 6. Câu chữ đề xuất (cho partner duyệt)

> Với miền DR chung (trễ {0, 1, 2} mẫu × τ U[0, 60] ms) và PPO 1M bước, DR không khôi phục khoảng cách nominal–oracle ở cả hai đầu mút: act_slow (Rec_DR ≈ 0) và act_none (Rec_DR âm, CI chứa 0). DR cải thiện completion ở vùng giữa miền (danh định +4,7 điểm %), đổi lại sai số bám lớn hơn. Ở góc chậm, ngay cả oracle cũng không đạt ngưỡng học (≈ 0,6–0,7); tỉ lệ thành công trong huấn luyện DR giảm đơn điệu về góc này dù góc được lấy mẫu đều.

Không viết "DR thất bại" chung chung, cũng không viết "act_slow không khả thi" (Mellinger đạt 60 %).

## 7. Những gì KHÔNG được làm tiếp với dữ liệu này

- test_p3 đã dùng một lần → không chọn thêm gì trên test_p3. Mọi phương pháp mới (DR có trọng số, curriculum, lịch sử action trong quan sát, train dài hơn) cần **protocol mới + split xác nhận mới**, gắn `[SAU E3]`.

## 8. Kiểm lỗi (30/11, sau khi người dùng nghi run sai)

Mục tiêu: phân biệt "đường ống sai" với "kết quả thật nhưng xấu".

| Kiểm | Kết quả | Kết luận |
|---|---|---|
| P1-cf nominal trên E3 so với E2/Q5 cũ (cùng 5 policy, tập khác) | test_p3: nominal 94,7 %, act_slow 0 %, act_none 100 % (RMSE_pad 6,1 cm). E2/Q5 test_id: 96,0 %, 0 %, 100 % (6,0 cm) | eval tái lập; không có lỗi mới ở eval |
| Plant có thật sự đổi khi train? | config ghi đúng cond; ba phương pháp có đường học khác hẳn nhau; oracle-none đạt 99–100 % trên plant của nó, oracle-slow chỉ 58 % | plant được áp dụng |
| Đường học (tỉ lệ bay đủ 10 s mỗi 200k bước, 5 seed) | oracle-none: 0,12 → 0,99 → 1,0 ngay từ 200k; DR: 0,05 → 0,7–0,8 → **chững 0,78**; oracle-slow: 0 → 0,05–0,20 → 0,43–0,53 → **chững 0,55–0,58** | không lỗi; học chững sớm |
| Dấu của Rec_DR âm ở act_none | nom 6,1 cm, oracle 1,8 cm, DR 7,9 cm → (6,1 − 7,9)/(6,1 − 1,8) = −0,42 | đúng công thức: DR **kém chính xác hơn** nominal, CI chứa 0 |
| Mellinger (không học) | act_slow 60 %, act_none 47 % | act_slow khó nhưng không bất khả |

Đã biết từ Q5 và được xác nhận lại: policy P1 nominal rất nhạy với actuator chậm hơn danh định (act_delay_only 0 %, act_tau_only 3 % trên test_id). Policy học được nằm sát mép ổn định theo độ trễ, nên "âm" và "không đạt" ở đây là kết quả thật của thiết kế (PPO B, 1M bước, quan sát hiện tại), không phải lỗi chạy.
