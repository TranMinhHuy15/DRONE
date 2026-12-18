# Train pilot v2 — kết quả Colab 26/11 và phân tích

## Đường ống: ĐẠT
- A check_all (pyb, mj, cf): 13/13 đạt; D1–D3 không chạy vì thiếu dữ liệu thô (đúng thiết kế).
- B0 smoke + resume: đạt cả 3 sim.
- B1: 1 000 448 bước/nguồn, 2 đoạn (B0b → B1 resume), parity export ≤ 3,1e-7, reward 10 % đầu → 10 % cuối: pyb 2,2 → 806; mj 2,6 → 1033; cf 2,8 → 1030.
  Tỉ lệ rơi 10 % episode train cuối: pyb 29 %, mj 4,7 %, cf 4,3 %.
- Thời gian train: pyb 64 phút, mj 74 phút, cf 30 phút (2 song song).
- C: 225/225 PPO + 75/75 Mellinger, PILOT_PIPELINE_OK = true.

## Kết quả đánh giá (mỗi ô trung bình 3 seed × 5 engine đích; các engine gần như trùng nhau)
| Nguồn | hover | circle | fig8 | random_eval | step |
|---|---|---|---|---|---|
| PPO cf | 0,2 cm | 0,3 | 0,3 | 0,3 | rơi ở 2,41 s (15/15) |
| PPO mj | 0,3 | 0,4 | 0,3 | 0,4 | rơi ở 2,22 s (15/15) |
| PPO pyb | 0,5 | 1,0 | 0,7 | 0,9 | rơi ở 2,41 s (15/15) |
| Mellinger cmd100 | 1,8 | 2,3 | 2,2 | 2,2 | 3,0 cm, không rơi |

## Phát hiện 1 — PPO rơi 100 % ở quỹ đạo step: ngoài phân phối train
Chạy lại trong sandbox (PyBullet, seed 0) cho cả 3 policy:
- step dịch 0,3 m theo x trong 0,5 s → a_ref đỉnh ±6,8 m/s². Phân phối train (random_sines) có std a_ref_x ≈ 0,74 m/s² → đỉnh step ≈ 9σ; quan sát chuẩn hóa chạm ngưỡng clip 10.
- Policy nghiêng mạnh, R22 xuống 0,2–0,3 (nghiêng > 80°) trong khi sai số vị trí chỉ 5–15 cm → rơi do điều kiện nghiêng, không do lệch vị trí.
- Mellinger trên cùng tập: không rơi, sai số lớn nhất 11 cm → quỹ đạo khả thi với xe B.
Kết luận: PPO học tốt trong phân phối train nhưng không tổng quát hóa ra quỹ đạo gia tốc lớn. Đây là kết quả đo thật, không phải lỗi đường ống.

## Phát hiện 2 — Ma trận chéo sim gần như phẳng
Mỗi policy cho cùng completion, cùng thời điểm rơi, RMSE lệch < 0,1 cm giữa 5 engine đích. Khớp với replay v2 (sim–sim một bước 0,001–0,006 m/s²): ở chế độ matched, ba sim gần tương đương nên khoảng cách chuyển sim ≈ 0 theo cấu trúc. Ma trận này là kiểm tra hợp lệ, chưa phải phát hiện khoa học về chuyển sim.

## Lưu ý khi diễn giải
- Một seed mỗi nguồn: chênh pyb (0,8 cm, rơi train 29 %) so với mj/cf (0,3 cm, ~4 %) chưa tách được khỏi phương sai seed, vì plant gần trùng nhau.
- PPO 0,3 cm so với Mellinger 2,3 cm: trạng thái hoàn hảo, không nhiễu, plant train = plant test; gain Mellinger là gain firmware, không tune lại cho xe B. Chưa đủ để kết luận RL tốt hơn.

## Quyết định cần chốt trước E4 (ghi rõ: đưa ra SAU khi xem pilot)
1. Phân phối quỹ đạo train: chỉ random_sines (giữ step là phép thử OOD), hay mở rộng bao phủ hình bao gia tốc khả thi (ví dụ thêm đoạn quintic ngẫu nhiên). Nếu mở rộng, step không còn là held-out sạch; cần một họ OOD mới chưa nhìn kết quả (khác biên độ/hướng/thời gian).
2. Trục tạo khoảng cách chuyển sim cho E4: biến thể sens_cf21b, bật/tắt drag lệch giữa train–test, rotor dynamics, cấu hình native, và đối chiếu dữ liệu bay thật (melon chỉ dùng cuối).
3. Số seed (≥ 5/nguồn) và thống kê theo seed.
