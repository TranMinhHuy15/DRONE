# Drone RL · Định hướng lại sau E3 (07/12/2026)

Tài liệu này rà lại toàn bộ những gì đã làm từ 21/11, tách phần đã làm được và phần thất bại, chẩn đoán vì sao thất bại, rồi đặt lại **một** câu hỏi chính, tiêu chí thành công đo được và cách train/cài đặt cụ thể cho vòng tới.
Nguồn: các file trong `D:\uav-drone-project` (knowledge-base, replay-xe-b, train-pilot-xe-b, e4-xe-b) và tài liệu Project. Mọi con số đều lấy từ kết quả đã chạy; chỗ nào là giả thuyết thì ghi rõ.

---

## 1. Tóm tắt một đoạn

Hạ tầng (adapter 3 simulator, kiểm, protocol, lưu trữ, thống kê) **đã chắc**. Phần dữ liệu thật **có kết quả tốt** (đo được động học actuator và drag; mô hình vật lý của mình dự đoán melon tốt ngang baseline mạnh nhất của IDSIA). Phần RL **thất bại theo cùng một kiểu**: policy PPO chỉ bay tốt trên đúng plant đã train và gãy hoàn toàn khi actuator chậm đi một chút; DR đều không sửa được. Nguyên nhân khả dĩ nhất không nằm ở simulator mà ở **thiết kế policy**: quan sát chỉ có 1 action trước nên policy không "thấy" được trễ và lọc của motor, trong khi bài tham chiếu gần nhất (Learning to Fly in Seconds) thêm lịch sử action đúng vì lý do này. Vòng tới nên kiểm đúng điểm đó trước, trên một lưới actuator có cổng khả thi, thay vì mở thêm cơ chế hay thêm simulator.

---

## 2. Đã làm gì — được và chưa được

| Chặng (thời gian) | Kết quả chính | Đánh giá |
|---|---|---|
| Dữ liệu thật + knowledge base (21–23/11) | IDSIA: **lệnh → RPM trễ 10 ms + τ 30 ms** (R² 0,93); drag c ≈ 0,32–0,35 1/s; phản lực rotor J_r nâng R² yaw 0,43 → 0,84. NanoBench: drag lớn hơn PyBullet ≈ 5×, MuJoCo ≈ 7×; trễ actuator tổng ≈ 40 ms | **Được.** Đây là phần mới và chắc nhất |
| Replay trên melon (IDSIA test, h = 50) | Vật lý kiểu IDSIA 0,124 m (paper 0,1269); **+ drag + quay 0,108 m**; paper: phys+res 0,1119, residual 0,1712, LSTM 0,2572 | **Được.** Mô hình vật lý thuần của mình ngang/nhỉnh hơn phys+res của paper (khác giao thức nhỏ, cần ghi rõ khi viết) |
| Adapter + replay sim–sim (nb06, replay v2) | Cấu hình matched: sai khác một bước giữa sim 0,001–0,006 m/s² | **Được** (kiểm hợp lệ) |
| Train pilot v2 (26/11) | PPO chính xác hơn Mellinger trong miền (0,3–0,8 cm so với 2,3 cm) nhưng **rơi 15/15 ở step**; pyb suy giảm cuối train | Thất bại chuyển task; dẫn tới protocol E4 |
| E4 P1 + E1 (27–28/11) | 15/15 run học được; ma trận chuyển sim matched **gần phẳng** (gap −0,59…+0,33 cm, CI chứa 0 ở 5/6 cặp) | Kết quả **null**: engine không quan trọng khi tham số khớp |
| E2 / E2c / Q5 (28/11) | act_slow: +93 cm, rơi +95 %; **chỉ thêm trễ 10 ms → 0 % hoàn tất**; chỉ τ 60 ms → 1,3 % | **Phát hiện chính**: policy nằm sát mép ổn định theo actuator |
| P3 + E3 (29–30/11) | DR-chung: Rec_DR ≈ 0 ở act_slow, âm ở act_none; oracle-slow chỉ **58 %**, chững từ 400k; DR 0 % ở góc chậm | Thất bại phương pháp; act_slow chưa có cổng khả thi |

Thời gian: khoảng 2 tuần, phần lớn dành cho hạ tầng và protocol (v1 → v1.3.1). Số thí nghiệm khoa học thật sự khác nhau chỉ có 3 (E1, E2, E3).

---

## 3. Chẩn đoán: vì sao thất bại

Ký hiệu: **[Đo]** có số liệu của mình; **[Tài liệu]** từ paper; **[GT]** giả thuyết chưa kiểm.

### 3.1 Policy không có thông tin để xử lý trễ — nguyên nhân khả dĩ nhất
- Quan sát hiện tại (25 chiều): sai số vị trí, sai số vận tốc, gia tốc tham chiếu, ma trận quay, ω, và **chỉ 1 action trước** [Đo, `envs/track_env.py`].
- Plant danh định có trễ 1 bước + τ 30 ms (≈ 3 bước); act_slow là trễ 2 bước + τ 60 ms (≈ 6 bước). Phần lệnh "đang trên đường tới motor" dài hơn 1 bước nhiều → bài toán **quan sát không đầy đủ** [Đo + suy luận].
- Learning to Fly in Seconds gặp đúng vấn đề này với Crazyflie (trễ motor 5–25 bước điều khiển) và giải bằng **lịch sử action trong quan sát** của actor, kèm critic bất đối xứng và curriculum [Tài liệu]. Một luận văn tái lập trên Crazyflie 2.1 cũng kết luận mô hình trễ rotor và lịch sử action là then chốt [Tài liệu].
- Khớp với các hiện tượng đã thấy: thêm 10 ms trễ → 0 %; oracle-slow (train đúng plant chậm) vẫn chỉ 58 %; DR chững ở 78 %, gãy ở góc chậm [Đo]. Một policy không biết lệnh nào còn đang trễ thì không thể vừa bám tốt ở plant nhanh vừa ổn định ở plant chậm [GT, kiểm ở G1].

### 3.2 Train trên một plant → policy giòn
- oracle-none trên plant danh định: **0 %** (rơi trung vị 0,35 s); P1 nominal trên act_slow: 0 % [Đo]. Không có cơ chế nào trong train buộc policy có biên ổn định.

### 3.3 Đánh giá ở điểm chưa chắc khả thi
- act_slow được chọn để làm phép thử mạnh, nhưng không có cổng "baseline biết đúng plant phải bay được" trước khi dùng nó để chấm DR. Kết quả: so DR với một oracle 58 % thì Rec_DR khó diễn giải [Đo].
- Mellinger (không học) đạt 60 % ở act_slow → điểm này khó nhưng không bất khả [Đo].

### 3.4 Câu hỏi nghiên cứu bị trôi
- Kế hoạch 21/11 có RQ1–RQ4 (ma trận 3×3, simulator nào gần thật nhất, hybrid, DR theo khoảng đo). RQ1 cho kết quả phẳng; RQ3 chưa làm; RQ4 thử với DR đều và thất bại. Mỗi vòng sinh thêm protocol nhưng **chưa có câu chuyện chính** để viết.

### 3.5 Ngân sách và công cụ
- PPO MLP 64×64, 4 env, 1M bước, CPU Colab 2 lõi. Đường học chững từ 400k ở cả DR và oracle-slow [Đo]. Chưa biết tăng bước có giúp không; nên kiểm rẻ (2 seed) trước khi tăng cho cả chiến dịch [GT].

---

## 4. Mục tiêu mới

### 4.1 Câu hỏi chính (một câu)
> Với điều khiển cấp motor trên nano-quadrotor, sai lệch động học actuator giữa simulator và xe thật là nguồn gap lớn nhất ta đo được. **Thiết kế policy nào làm vùng actuator bay được rộng ra đủ để phủ khoảng từ actuator đo trên xe thật (trễ 10 ms, τ 30 ms) tới actuator mặc định của Crazyflow (τ ≈ 60 ms), mà không mất độ chính xác?**

Câu chuyện bài báo đi theo đúng thứ tự đã có bằng chứng:
1. Đo actuator, drag, J_r từ dữ liệu thật; mô hình vật lý dự đoán melon 0,108 m (so với 0,1119 của phys+res IDSIA).
2. Dấu vân tay simulator: PyBullet/MuJoCo motor tức thời; Crazyflow cf21B_500 τ ≈ 57–62 ms, chậm gấp đôi xe thật.
3. Khi tham số khớp, engine gần như không tạo gap (E1).
4. Sai lệch actuator làm policy gãy hoàn toàn (E2, Q5) và DR đều không sửa (E3).
5. **Cái gì sửa được** (vòng tới).

### 4.2 Giả thuyết kiểm được (khóa trước khi train)
- **H1 — lịch sử action.** Thêm lịch sử N_H action vào quan sát của actor làm vùng bay được rộng hơn so với N_H = 1 (hiện tại), ở cùng plant train.
- **H2 — DR theo khoảng đo.** Với N_H tốt nhất, DR trên khoảng từ actuator đo (trễ 1 bước, τ 30 ms) tới Crazyflow-native (trễ 1–2 bước, τ 60 ms) phủ cả hai đầu mà RMSE trên plant danh định tăng không quá 1 cm.
- **H3 — mức trừu tượng action (giai đoạn sau, không thuộc vòng này).** Lệnh CTBR qua vòng điều khiển tốc độ góc kém nhạy actuator hơn lệnh cấp motor.

### 4.3 Thước đo và tiêu chí thành công
- **Lưới actuator phát triển** (thay cho 2 điểm đầu mút): trễ {0, 1, 2, 3} bước × τ {0, 15, 30, 45, 60, 80} ms = 24 điểm; đánh giá trên split val mới.
- **Thước đo chính:** *vùng bay được* = số điểm lưới có completion ≥ 0,9; báo kèm completion và RMSE_pad ở hai điểm neo: **thật-đo** (trễ 1, τ 30) và **Crazyflow-native** (trễ 1–2, τ 60).
- **Cổng khả thi:** một điểm chỉ vào họ so sánh chính khi baseline biết đúng plant (oracle cùng N_H) đạt ≥ 0,95 trên val ở điểm đó. Điểm không qua cổng vẫn được báo, nhưng tách riêng.
- **Baseline bắt buộc:** P1 nominal N_H = 1, DR-chung P3, Mellinger; và số paper làm mốc tham khảo (L2F, IDSIA, NanoBench), ghi rõ khác giao thức.
- **Thành công tối thiểu:** H1 đúng nếu N_H tốt nhất có vùng bay được lớn hơn N_H = 1 ở ≥ 4/5 seed. Nếu H1 sai → bỏ hướng "sửa policy", chuyển sang viết bài cơ chế (mục 4.1, ý 1–4) kèm kết quả âm, hoặc sang H3.

---

## 5. Train và cài đặt tốt hơn — thay đổi cụ thể

| # | Thay đổi | Lý do | Chi phí |
|---|---|---|---|
| 1 | `--act-hist N_H` trong env (mặc định 1 = hiện tại); quan sát = 22 + 4·N_H | 3.1 | Nhỏ; thêm test hình dạng obs + tái lập N_H = 1 bit-trùng |
| 2 | Lưới actuator 24 điểm + split `val_p4` mới; giữ `test_p4` khóa cho xác nhận | 3.3, test_p3 đã dùng | Nhỏ |
| 3 | Cổng khả thi tự động trong stats | 3.3 | Nhỏ |
| 4 | Hai tầng: **sàng lọc** (2 seed, rẻ, chỉ val) → **xác nhận** (5 seed, test khóa) | Mỗi vòng hiện tại tốn 1–2 ngày cho kết quả 1 câu hỏi | Giảm thời gian vòng lặp |
| 5 | Critic bất đối xứng (critic thấy tham số actuator, actor không) — tùy chọn, chỉ thêm nếu H1 đúng | Theo L2F; giúp DR | Vừa |
| 6 | Curriculum mở rộng dải DR dần từ danh định | DR chững 78 %, gãy ở góc | Vừa |
| 7 | Giữ nguyên hạ tầng: gương Drive, chốt actor sha256, cổng dữ liệu, mã thoát | Đã chạy ổn ở P3/E3 (0 lỗi) | 0 |

Không làm trong vòng này: thêm simulator hay cơ chế (drag/J/kM chỉ báo cáo), xe thứ hai (NanoBench), mô hình hybrid, train ảnh.

---

## 6. Kế hoạch theo giai đoạn

| Giai đoạn | Việc | Thời gian ước | Cổng quyết định |
|---|---|---|---|
| **G0** Code | Mục 5 (#1–#4) + test; tái lập P1 với N_H = 1 trên 1 seed để chắc không đổi hành vi | 1–2 ngày | Test đạt; tái lập khớp |
| **G1** Sàng lọc H1 | Train plant danh định, N_H ∈ {1, 4, 8, 16} × 2 seed × 1M; oracle-slow với N_H tốt nhất × 2 seed × 2M; đánh giá lưới 24 điểm trên val | 1 phiên Colab (≈ 6–8 h, ước theo 0,7–0,9 h/run đã đo ở P3) | Chọn N_H theo quy tắc trên val (khóa trước). H1 không đạt → dừng, chuyển 4.3 nhánh "sai" |
| **G2** Sàng lọc H2 | DR theo khoảng đo, N_H tốt nhất, 2 seed | ≈ 3–4 h | Vùng bay được phủ hai điểm neo? |
| **G3** Xác nhận | 5 seed: nominal N_H = 1, nominal N_H*, DR N_H*, oracle; test_p4 mở một lần; thống kê như v1.3.1 | 1–2 phiên Colab | — |
| **G4** Viết | Mục 4.1, 5 phần; so với baseline và số paper | 1–2 tuần | Partner duyệt câu chữ |

---

## 7. Cần quyết định (bạn và partner)

1. Đồng ý câu hỏi chính 4.1 và bỏ RQ3 (hybrid) khỏi bài này?
2. Đồng ý thước đo "vùng bay được" + cổng khả thi oracle ≥ 0,95?
3. Lưới actuator 24 điểm và hai điểm neo (thật-đo, Crazyflow-native) có đúng ý không? Có cần đo lại τ của Crazyflow cf21B_500 trong code trước khi chốt điểm neo (hiện ghi 57/62 ms)?
4. Ngưỡng dừng: nếu H1 sai ở G1 thì viết bài cơ chế với kết quả âm, hay thử H3 (CTBR) trước?

## Nguồn
- Learning to Fly in Seconds (Eschmann, Albani, Loianno; RA-L 2024; arXiv 2311.13081): lịch sử action cho actor để xử lý quan sát không đầy đủ do trễ motor; critic bất đối xứng; curriculum. Code: github.com/arplaboratory/learning-to-fly.
- Luận văn Đại học Bologna (amslaurea.unibo.it/36244): RL cấp motor trên Crazyflie 2.1; mô hình trễ rotor và lịch sử action then chốt cho sim-to-real.
- Kết quả của mình: `knowledge-base/`, `train-pilot-xe-b/`, `e4-xe-b/p1e_v1_2/`, `e4-xe-b/p3_v1_3/`, `e4-xe-b/p3_e3_v1_3_1/colab_results/E4_P3_E3_danh_gia_v2.md`.
