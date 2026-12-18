# Train pilot v2 — kết quả và phân tích (bản sửa v2, 26/11 tối)

Bản này thay cho `ket_qua_pilot_v2_phan_tich.md` (giữ nguyên bản cũ để đối chiếu). Sửa theo review 26/11 và các phép kiểm lại trong sandbox.
Model, log và kết quả pilot v2 không bị chạy lại hay ghi đè.

**Quy ước đánh dấu.** `[SAU PILOT]` = nhận định hoặc quyết định đưa ra sau khi đã xem kết quả pilot.

## 1. Đường ống: ĐẠT

| Hạng mục | Kết quả |
|---|---|
| A check_all (pyb, mj, cf) | 13/13 kiểm đã chạy đều đạt. D1–D3 không chạy trên Colab vì thiếu dữ liệu thô (ghi rõ trong bảng). |
| B0 smoke + resume | Đạt cả 3 sim; mỗi run ghép 2 đoạn. |
| B1 | Mỗi nguồn 1 000 448 bước, 2 đoạn (B0b → B1 resume). Parity export lớn nhất ≈ 3,13·10⁻⁷. Actor và thống kê chuẩn hóa hữu hạn. |
| Thời gian train (2 tiến trình song song, Colab 2 CPU) | pyb 64 phút (259 bước/s), mj 74 phút (226 bước/s), cf 30 phút (548 bước/s). |
| C | 225/225 PPO + 75/75 Mellinger cmd100, không trùng, không thiếu engine. `PILOT_PIPELINE_OK = true`. |
| Khả năng phục hồi | Zip kết quả không chứa checkpoint SB3/VecNormalize. Các file đó chỉ nằm trên Drive (`train_pilot_v2_outputs/B1_runs/*/ckpt_*.zip`, `vecnorm_*.pkl`) → phải giữ trên Drive nếu muốn khôi phục model + optimizer. |

## 2. Kết quả chính — phải đọc cùng thất bại

Mỗi nguồn là **1 seed huấn luyện**. Ba "seed" trong đánh giá là **seed khởi tạo** (vị trí/vận tốc/góc ban đầu, và seed của random_eval), không phải ba lần train độc lập.

| Policy | Hoàn tất (5 task × 3 seed khởi tạo × 5 engine) | RMSE trên tập hoàn tất (n) | RMSE horizon 1–10 s có tính thất bại* |
|---|---|---|---|
| PPO cf (first_principles) | 80 % | 0,29 cm (n = 60) | 18,61 cm |
| PPO mj (MJC) | 80 % | 0,35 cm (n = 60) | 18,88 cm |
| PPO pyb (PYB) | 80 % | 0,79 cm (n = 60) | 19,02 cm |
| Mellinger cmd100 | 100 % | 2,30 cm (n = 75) | 2,30 cm |

\* Sai số vị trí trong cửa sổ t ∈ [1, 10] s; sau khi rơi lấp bằng sai số quy ước 1,0 m (= ngưỡng rơi), bước rơi tính ít nhất 1,0 m.

Theo task (RMSE trên tập hoàn tất, trung bình 3 seed khởi tạo × 5 engine):

| Nguồn | hover | circle | fig8 | random_eval | step |
|---|---|---|---|---|---|
| PPO cf | 0,2 cm | 0,3 | 0,3 | 0,3 | rơi 15/15, t ≈ 2,41 s |
| PPO mj | 0,3 | 0,4 | 0,3 | 0,4 | rơi 15/15, t ≈ 2,22 s |
| PPO pyb | 0,5 | 1,0 | 0,7 | 0,9 | rơi 15/15, t ≈ 2,41 s |
| Mellinger cmd100 | 1,8 | 2,3 | 2,2 | 2,2 | 3,0 cm, không rơi |

**Kết luận tổng thể.** Trên bốn task bay hết, PPO chính xác hơn baseline Mellinger cmd100 này. Trên toàn bộ bộ thử (gồm step), Mellinger ổn định hơn và có metric tính thất bại tốt hơn khoảng 8 lần. Chưa thể kết luận RL tốt hơn tổng thể. Lý do: một baseline cụ thể (gain firmware cf21B_500, không tune lại cho xe B), phạm vi 5 task, và 1 seed huấn luyện mỗi nguồn.

**Trạng thái quan sát.** Cả PPO và Mellinger đều dùng trạng thái hoàn hảo, không nhiễu, không trễ cảm biến. Đây là giới hạn khi suy rộng ra bay thật, **không** phải lợi thế riêng của PPO.

## 3. Thất bại ở step

### 3.1 Điều đã xác định

- Step pilot: dịch 0,3 m theo x trong 0,5 s, đa thức bậc 5. Đỉnh gia tốc **6,93 m/s²**, đỉnh jerk **144 m/s³**. Jerk nhảy từ 0 lên 144 ngay lúc bắt đầu, vì đa thức bậc 5 không có jerk bằng 0 ở hai đầu.
- Bộ sinh quỹ đạo train (`random_sines`: tổng biên độ 0,5 m mỗi trục xy, tần số ≤ 0,4 Hz) có chặn trên theo x: gia tốc 0,5·(2π·0,4)² ≈ **3,16 m/s²**, jerk 0,5·(2π·0,4)³ ≈ **7,94 m/s³**.
- → Step vượt miền train ở **cả** độ lớn gia tốc (×2,2) **và** tốc độ biến thiên gia tốc (×18).
- Thống kê chuẩn hóa lưu trong actor: đỉnh gia tốc tham chiếu theo x sau chuẩn hóa ≈ **9,25–9,37** (theo từng policy), **thấp hơn** ngưỡng clip 10.
  - Bản phân tích cũ viết "a_ref chạm clip 10" là **sai**. Giá trị chạm 10 trong lần chạy của mình thuộc các thành phần khác của quan sát (ma trận quay / tốc độ góc), xuất hiện **sau khi** drone đã bắt đầu nghiêng mạnh.
- Rơi do điều kiện nghiêng > 80°; sai số vị trí lúc rơi chỉ 5–15 cm.
- Thất bại xảy ra trên **cả sim nguồn lẫn sim đích** (15/15 ở mọi engine). Đây là thất bại **chuyển task**, không phải thất bại chuyển sim.

### 3.2 Phép kiểm lại (bằng chứng, không phải nguyên nhân)

- **Reviewer:** MuJoCo, seed khởi tạo 0, ba actor, bỏ clipping quan sát → cả ba vẫn rơi.
- **Mình** `[SAU PILOT]`: PyBullet PYB, seed khởi tạo 0–2, ba actor, có và không clip quan sát, trên lưới step (dx, T). Script: `e4-xe-b/protocol_v1/diag/step_grid.py`, kết quả: `diag/step_grid_pyb.csv`.

| dx (m) | T (s) | a đỉnh (m/s²) | jerk đỉnh (m/s³) | PPO cf rơi | PPO mj rơi | PPO pyb rơi | Mellinger rơi |
|---|---|---|---|---|---|---|---|
| 0,3 | 1,5 | 0,77 | 5,3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 0,3 | 1,0 | 1,73 | 18 | 0/3 | 0/3 | 0/3 | 0/3 |
| 0,9 | 1,5 | 2,31 | 16 | 0/3 | 1/3 | 0/3 | 0/3 |
| **0,1** | **0,5** | **2,31** | **48** | 0/3 | **3/3** | **3/3** | 0/3 |
| 0,6 | 1,0 | 3,46 | 36 | 1/3 | 3/3 | 3/3 | 0/3 |
| 0,3 | 0,7 | 3,53 | 52 | 3/3 | 3/3 | 3/3 | 0/3 |
| 0,3 | 0,5 (pilot) | 6,93 | 144 | 3/3 | 3/3 | 3/3 | 0/3 |
| 0,6 | 0,7 | 7,07 | 105 | 3/3 | 3/3 | 3/3 | 0/3 |

- Bỏ clip quan sát cho tỉ lệ rơi **giống hệt** có clip ở mọi ô → clip quan sát không phải nguyên nhân trong các trường hợp đã thử.
- Với cùng gia tốc đỉnh 2,31 m/s² (**trong** miền gia tốc train): jerk 16 → policy pyb và cf bay được; jerk 48 → policy pyb và mj rơi 3/3. → **Giới hạn gia tốc không đủ để giải thích; độ lớn/tốc độ biến thiên của jerk (hoặc độ "đột ngột" lúc khởi động) là ứng viên mạnh.**
- Mellinger không rơi ở ô nào → các quỹ đạo này khả thi với xe B qua đường lệnh cmd100.

### 3.3 Còn chưa xác định

- Chưa tách được ảnh hưởng của gia tốc, jerk, gián đoạn jerk lúc bắt đầu, và cách policy phản ứng với a_ref (feedforward) — vì trong họ step, các đại lượng này cùng biến thiên.
  - Phép kiểm phân biệt: cùng a và j đỉnh, so đa thức bậc 5 (jerk gián đoạn) với bậc 7 (jerk liên tục); và cho policy quan sát a_ref = 0 (bỏ feedforward) trên cùng quỹ đạo.
- Kết quả trên chỉ là 1 seed huấn luyện/nguồn, 3 seed khởi tạo, chỉ trên PyBullet PYB (của mình) và MuJoCo seed 0 (của reviewer). Không suy rộng cho mọi seed/mọi engine.

## 4. Ma trận chéo sim (cấu hình matched)

- Nhìn chung **gần phẳng**: hầu hết chênh giữa 5 engine < 0,02 cm (trung bình 3 seed khởi tạo). Thời điểm rơi ở step giống nhau theo từng policy.
- **Ngoại lệ — policy pyb, task circle:**
  - Chênh giữa engine ≈ **0,283 cm** (trung bình 3 seed khởi tạo).
  - Ở seed khởi tạo 1: 1,27 (DYN) – 2,09 (cf) cm, chênh lớn nhất ≈ **0,819 cm**.
  - Ở seed 0 và 2: chênh ≤ 0,04 cm.
  - Hai engine DYN (pyb DYN, mj DYN) cho kết quả trùng nhau, đúng với việc chúng dùng cùng phương trình tích phân.
  - Nguyên nhân: **chưa xác định**. Một khả năng là policy pyb (đã suy giảm cuối train, xem §5) nằm sát biên ổn định, nên khuếch đại sai khác số nhỏ giữa engine.
  - Phép kiểm phân biệt: lặp lại circle seed 1 với các checkpoint trước 700k của run pyb.
- Diễn đạt đúng: **ảnh hưởng engine nhìn chung nhỏ trong cấu hình matched**; không gọi là "giống hệt". Điều này khớp với replay v2 (sai khác sim–sim một bước 0,001–0,006 m/s²). Ma trận này kiểm tính hợp lệ của đường ống; nó chưa phải phát hiện về chuyển sim.

## 5. Đường học (tính lại từ Monitor) `[SAU PILOT]`

| Run | Reward TB theo 100k bước (từ 100k → 1M) | Tỉ lệ rơi 100k cuối |
|---|---|---|
| cf | 922 → 1056 (≈ 700k) → 1033 | 4 % |
| mj | 944 → 1058 (≈ 600k) → 1037 | 4 % |
| pyb | 945 → 1057 (≈ 600k) → **765** | **34 %** |

- Cả ba đạt gần bình nguyên từ khoảng 300k bước.
- Run pyb **suy giảm** sau 700k bước (tỉ lệ rơi lúc train tăng từ 0–5 % lên 13–34 %). Checkpoint cuối là checkpoint đánh giá → policy pyb trong ma trận là bản đã suy giảm. Đây là lời giải thích khả dĩ cho RMSE pyb cao hơn mj/cf.
- Vì plant gần trùng nhau, chênh pyb so với mj/cf **chưa tách được khỏi phương sai seed / bất ổn huấn luyện**. Không quy cho simulator.

## 6. Quyết định `[SAU PILOT]` (chi tiết trong E4_PROTOCOL_v1.md)

1. Giữ nguyên pilot v2 cùng thất bại step làm **kết quả phát triển**.
2. Step (và lưới step ở §3.2) đã được dùng để phân tích và thiết kế lại → từ nay là **bài kiểm phát triển**, không gọi là test chưa nhìn thấy.
3. Mở rộng phân phối quỹ đạo train có giới hạn vận tốc, gia tốc và jerk. Chọn mức bằng phép kiểm khả thi với baseline (không theo kết quả policy), kèm bộ OOD mới khóa trước khi train.
4. Chọn checkpoint theo validation trên sim nguồn (vì đã thấy suy giảm cuối train).
5. Ít nhất 5 seed huấn luyện mỗi nguồn; thống kê theo seed huấn luyện.
