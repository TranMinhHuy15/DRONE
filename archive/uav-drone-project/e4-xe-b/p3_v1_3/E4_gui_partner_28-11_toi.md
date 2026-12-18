# Gửi partner — E4 v1.3: kết quả smoke P3 + chẩn đoán Q5, và việc cần xác nhận (28/11 tối)

Bundle `ab80c969…`, code `54cedd65…`. Hai phiên Colab chạy song song. Chưa train P3, chưa mở test_p3.
Chi tiết: `p3_v1_3/colab_results/E4_Q5_smoke_danh_gia.md` (kèm 2 zip kết quả và 2 notebook đã chạy).

## 1. Smoke P3: mọi cổng đạt (`all_gates_pass = True`)
- **Kiểm thử trên Colab:**
  - e4_conditions **26/26, đủ 3 sim, skip 0**
  - dr_e4 7/7, eval_identity 6/6, stats_gates 9/9, drive_io 5/5
  - select_ckpt 8/8, ppo_v12 4/4, reference_e4 6/6, stats_e4 7/7
- **DR rút thật mỗi episode** (789 episode huấn luyện):
  - trễ 0 / 1 / 2 = 0,319 / 0,336 / 0,345;
  - τ trong 0–60 ms, trung bình 30,1 ms.

  Oracle cố định đúng (2 mẫu, 60 ms) và (0, 0).
- **Resume:** 3/3 run tiếp đúng từ checkpoint 20 480 lên 40 960 (2 đoạn).
- **Nạp checkpoint thật** (SB3 + VecNormalize; số bước, obs/action, predict): 3/3 đạt. Cặp file giả (`policy.pth` giả + `.pkl` rác) bị từ chối 3/3, dù kiểm kê nhanh vẫn coi là "đủ file" — đúng như partner lưu ý.
- **Đồng bộ Drive** sau mỗi checkpoint và khi xong: mọi lần OK. Không có đồng bộ 0/0.
- **Chọn checkpoint:**
  - DR chấm trên lưới 5 điểm × 30 val, có completion từng điểm;
  - oracle chấm trên plant của nó.
- learned_ok = False ở run smoke là đúng dự kiến (chỉ 40 960 bước).

**Ngân sách notebook tự in ra (6,8 h train, 0,25 h val) không dùng được.** Tốc độ đo lúc episode còn rất ngắn (policy mới học), hai oracle chạy song song nên chậm hơn, và thời gian val mỗi tập là của policy rơi ngay. Ước lượng hợp lý hơn, dựa trên P1 và Q5:
- **train 15 run khoảng 4–7 h** (cf 420–640 bước/s, 2 tiến trình);
- **validation khoảng 1–1,5 h** (4 500 tập DR + 1 800 tập oracle; tập bay đủ 10 s trên cf mất khoảng 1–2 s).

Sẽ đo lại sau run đầu tiên của chiến dịch rồi cập nhật protocol §10.

## 2. Chẩn đoán Q5: tái lập và kiểu hỏng
**Tái lập:** 3 276 tập trùng khóa với E1/E2/E2c cũ cho kết quả **giống hệt bit**. 234 tập mới là Mellinger dưới delay-only và τ-only.

PPO, sim nguồn, test_id:

| Điều kiện | Hoàn tất | TTF trung vị (chỉ tập rơi) | Lý do kết thúc | ω lớn nhất (trung vị) | Δaction RMS |
|---|---|---|---|---|---|
| nominal | 95,3 % | 1,57 s | 21 lần lật | 6,4 rad/s | 0,21 |
| act_none | 99,3 % | 3,23 s | 3 lần lật | 6,7 | **1,60** |
| τ-only | 1,3 % | 1,34 s | lật | 20 | 0,22 |
| delay-only | 0 % | 0,78 s | lật | 22 | 0,27 |
| act_slow | 0 % | 0,52 s | lật | 21 | 0,23 |

**Quan sát** (cơ chế vẫn là giả thuyết, chưa kiểm chứng):
- **Actuator chậm làm policy mất ổn định tư thế**, không làm trôi vị trí: gần như mọi lần rơi là lật (nghiêng > 80°), tốc độ góc khoảng 20 rad/s, roll dao động 2–3,5 Hz và lớn dần trong dưới 1 s.
- **act_none làm action đổi dấu mỗi bước (rung 50 Hz)**, Δaction gấp khoảng 7 lần danh định.
  - Sai số khi hover gần như là lệch tĩnh: lệch 7,4 cm, dao động chỉ 0,5 cm.
  - Drone bay **cao hơn điểm đặt khoảng 4,8 cm**.

  Giả thuyết: bộ lọc 30 ms bình thường làm mượt phần rung này; bỏ lọc thì rung đi thẳng tới motor, và vì lực đẩy tăng theo bình phương tốc độ quay, lực đẩy trung bình tăng.
- Ngay ở danh định, 17–28 % thành phần action của PPO đã ở biên.
- **Mellinger** (test_id): chịu được từng thành phần riêng lẻ, không chịu được khi gộp hoặc khi bỏ lọc.

  | Điều kiện | τ-only | delay-only | act_slow | act_none |
  |---|---|---|---|---|
  | Hoàn tất | 98,9 % | 95,6 % | 44,4 % | 22,2 % |

  Ở act_none, Mellinger rơi do lệch > 1 m, không phải lật.

Những điều này không đổi kết quả hay TOP của E4. Khi diễn giải P3 sẽ dùng chúng để nhìn kiểu hỏng (lật hay trôi, rung action), không phải để chọn lại gì.

## 3. Sửa nhỏ
`stats_e4.e1` báo "OK" với 0 cặp khi dữ liệu không có cặp chéo sim (trường hợp Q5); nay báo NO_DATA. Lỗi này không ảnh hưởng số liệu nào đã báo. Bundle chiến dịch sẽ gồm bản sửa này.

## 4. Cần partner xác nhận
1. **Ma trận E3 (protocol v1.3 §6)** — chạy một lần trên test_p3. Đây là đề xuất của Claude, partner chưa chốt:

   | Khối | Policy | Đích | Điều kiện | Nhóm | Số tập |
   |---|---|---|---|---|---|
   | E3 chính | P1-cf nominal, oracle-slow, oracle-none, DR (4 × 5) | cf | nominal, act_slow, act_none | test_p3 | 1 800 |
   | E3 lưới | P1-cf nominal, DR | cf | act_d0_t60, act_d2_t0 | test_p3 | 600 |
   | E3 chéo sim | như E3 chính | pyb, mj | nominal, act_slow, act_none | test_p3 | 3 600 |
   | E3 phụ | như E3 chính | cf | nominal, act_slow, act_none | standard | 540 |
   | Mellinger | cmd100 | 3 sim | 5 điểm lưới | test_p3 | 450 |

   Ma trận này không ảnh hưởng gì tới train; chỉ cần chốt trước khi mở test_p3.
2. **Đồng ý mở chiến dịch 15 run P3** (5 oracle-slow + 5 oracle-none + 5 DR-chung, cf, seed 0–4, PPO B, 1M bước). Cấu hình như protocol v1.3; ngân sách chưa cam kết, sẽ đo lại sau run đầu.

## 5. Kế hoạch tiếp theo
1. **Notebook chiến dịch P3** (bundle mới):
   - train 15 run, 2 tiến trình, DR xếp trước;
   - đồng bộ Drive sau mỗi checkpoint;
   - chọn checkpoint ngay khi từng run xong;
   - đo tốc độ thật và in thời gian còn lại;
   - Run all lại khi Colab ngắt.
2. Kiểm kết quả train: learned_ok, checkpoint được chọn, completion từng điểm của lưới DR.
3. Sau khi partner chốt E3: mở test_p3 **một lần**, chạy E3, thống kê theo các so sánh định trước, báo hiệu ứng và CI kèm phân tích độ nhạy (chỉ 5 seed/phương pháp, không hứa đạt ý nghĩa thống kê).
