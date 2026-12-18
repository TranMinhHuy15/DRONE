# Tổng quan dự án: Lịch sử hành động mở rộng vùng bay được của policy RL điều khiển motor cho nano-drone

*Tài liệu cho mentor, viết từ đầu đến cuối, không giả định người đọc đã biết dự án. Cập nhật 11/12/2026.*
*Nhóm: Minh Huy Tran (tác giả chính), Duy Loi Duong, Thanh Dat Tran, Duy Luu Hoang, FPT University, TP.HCM.*

---

## 0. Tóm tắt trong một đoạn

Chúng em huấn luyện policy học tăng cường (RL) điều khiển trực tiếp 4 motor của nano-drone **Crazyflie 2.1 Brushless**. Policy loại này rất nhạy với **tốc độ phản ứng của motor (actuator)**. Khi train với một mô hình motor rồi đem dùng với motor có độ trễ hoặc quán tính khác, nó dễ rơi. Từ log bay thật công khai, chúng em xác định motor của xe có **trễ 1 bước (10 ms) và hằng số thời gian τ = 30 ms** (R² = 0.93). Sau đó chúng em đo **"vùng bay được"**: số ô (trên tổng 24 ô) trong lưới độ trễ × hằng số thời gian mà policy hoàn thành ≥ 90% số episode. Kết quả chính:

- Chỉ cần cho policy thấy **8 hành động gần nhất** (thay vì 1) thì vùng bay được tăng từ **9.4 lên 14.4 ô** (+5.0 ô, CI95 [3.8, 6.2], Holm p = 0.004). Kết quả này đúng với 5/5 seed và được xác nhận trên tập test mở đúng một lần.
- Một thí nghiệm đối chứng (G3b) giữ nguyên kích thước đầu vào nhưng **xoá nội dung lịch sử**: lợi ích biến mất hoàn toàn (−0.2 ô). Vậy lợi ích đến từ **thông tin trong lịch sử**, không phải từ mạng có nhiều input hơn.
- Cái giá phải trả: độ chính xác bám quỹ đạo giảm (RMSE 2.3 → 5.6 cm).

Mọi kết quả hiện mới ở **mô phỏng**, với tham số actuator lấy từ dữ liệu bay thật; **chưa bay phần cứng**.

---

## 1. Bối cảnh và vấn đề

### 1.1 Vì sao điều khiển drone bằng RL ở mức motor?
- Bộ điều khiển truyền thống (PID xếp tầng) cần chỉnh tay nhiều tầng. RL có thể học thẳng ánh xạ **trạng thái → lệnh 4 motor**, gọn hơn và nhanh hơn. Các nhóm như Eschmann et al. (Learning to Fly, RA-L 2024) và Molchanov et al. (IROS 2019) đã chứng minh cách làm này bay được trên Crazyflie thật.
- Đổi lại, policy phải "hiểu" động học motor: lệnh gửi đi không biến thành lực đẩy ngay lập tức mà có **trễ truyền** và **quán tính quay** của cánh quạt.

### 1.2 Vấn đề cụ thể
- Mỗi simulator mô hình hoá motor theo cách riêng:

| Mô hình | Trễ d (bước 10 ms) | τ (ms) | Ghi chú |
|---|---|---|---|
| Xe thật (chúng em tự xác định) | 1 | 30 | lag bậc 1 + trễ, R² = 0.93 |
| PyBullet (gym-pybullet-drones) | 0 | 0 | tốc độ rotor đặt tức thời |
| MuJoCo-Drones-Gym | 0 | 0 | tức thời |
| Crazyflow (cf21B_500) | – | 57 / 62 | lag bậc 1, lên / xuống |

- Ba simulator cho ba "con xe" khác nhau ở phần motor, và không cái nào khớp xe thật. Một policy train trên simulator này có thể không chịu được động học motor ở simulator khác hay ngoài đời. Đây là một nguồn chính của **khoảng cách sim-to-real**.

### 1.3 Câu hỏi nghiên cứu
> Có cách **rẻ** nào (không cần biết trước tham số motor) giúp policy chịu được dải động học motor rộng hơn không?

Ý tưởng: cho policy quan sát **lịch sử các lệnh nó vừa gửi** (action history). Khi motor chậm, các lệnh vừa gửi vẫn "đang trên đường" tác động lên xe. Nhìn thấy chúng, policy có thể suy ra phần trạng thái bị che khuất (trạng thái thật của motor). Về lý thuyết, đây là bài toán quan sát được một phần (POMDP).

### 1.4 Hai giả thuyết (đăng ký trước khi mở tập test)
- **H1**: Tăng độ dài lịch sử hành động N_H làm **tăng vùng bay được** so với N_H = 1.
- **H2**: Mức tăng đến từ **thông tin** trong lịch sử. Một đối chứng có cùng kích thước đầu vào nhưng phần lịch sử bị thay bằng giá trị cố định (lệnh hover) sẽ **không** cho mức tăng đó.

---

## 2. Các thành phần của dự án

### 2.1 Phương tiện và dữ liệu
- **Xe**: Crazyflie 2.1 Brushless (≈ 45 g, motor brushless). Đây là xe dùng trong benchmark của IDSIA.
- **Dữ liệu bay thật**: log công khai của benchmark NanoBench / IDSIA (Busetto et al., *Control Engineering Practice* 2026). Gồm lệnh motor, tốc độ rotor đo được và quỹ đạo motion-capture. Chúng em chỉ dùng log, không phát tán lại vì log không có license.

### 2.2 Xác định mô hình actuator
- Mô hình: `y_t = α·c_t + (1−α)·y_{t−1}`, với `α = Δt/(τ+Δt)`, Δt = 10 ms; tốc độ rotor `ω = g ⊙ y_{t−d} + o` (g, o là gain/offset riêng từng motor).
- Fit trên log thật được **d = 1 (10 ms), τ = 30 ms, R² = 0.93**.
- **Kiểm chứng với số của bài gốc** (replay quỹ đạo "melon", horizon 50 bước):

| Mô hình | Sai số vị trí |
|---|---|
| Mô hình của chúng em (có drag + mô-men phản lực rotor) | **0.108 m** |
| IDSIA physics (bài gốc) | 0.1269 m |
| IDSIA physics + residual (bài gốc) | 0.1119 m |

→ Mô hình của chúng em ít nhất ngang mức bài gốc, đủ tin cậy để làm "xe ảo".

### 2.3 Simulator
- **Crazyflow** (engine vật lý first-principles, 1 kHz) là môi trường train và đánh giá chính. Các tham số động học motor được ghi đè theo từng ô của lưới.
- **PyBullet** và **MuJoCo** dùng để kiểm tra chéo: cùng tham số xe và motor thì kết quả có giống nhau không.

### 2.4 Mã nguồn
- Repo `drone-xsim-v5` (trên máy: `D:\uav-drone-project\drone-xsim-v5`). Gồm môi trường `TrackEnvE4`, mô hình actuator, script train và eval, script thống kê và test tự động.
- Train trên **Google Colab** (CPU 2 nhân), kết quả lưu Google Drive `MyDrive/uav-drone-project/e4_outputs/`.

---

## 3. Phương pháp

### 3.1 Bài toán điều khiển
- **Nhiệm vụ**: bám một quỹ đạo tham chiếu 3D ngẫu nhiên (tổng các sóng sin, quỹ đạo tròn/hình số 8, điểm đích), thời lượng 10 s (1000 bước ở 100 Hz).
- **Hành động**: 4 lệnh motor chuẩn hoá trong [−1, 1].
- **Quan sát cơ bản s_t (21 chiều)**: sai số vị trí e_p, sai số vận tốc e_v, gia tốc tham chiếu, ma trận quay (9 số), vận tốc góc thân ω_b.
- **Lịch sử hành động**: nối thêm N_H hành động gần nhất, `o_t = [s_t, a_{t−1}, …, a_{t−N_H}]`, nên số chiều là 21 + 4·N_H.
- **Phần thưởng**: `exp(−‖e_p‖/0.3) + 0.1·R33 − 0.005‖ω_b‖² − 0.05‖Δa‖²`. Rơi bị phạt −10. Rơi tức là z < 5 cm, nghiêng > 80°, hoặc lệch > 1 m.

### 3.2 Thước đo chính: "vùng bay được" (flyable region)
- Lưới 24 ô gồm trễ **d ∈ {0, 1, 2, 3} bước** × **τ ∈ {0, 15, 30, 45, 60, 80} ms**.
- Ở mỗi ô, chạy nhiều episode và đo **tỷ lệ hoàn thành** (không rơi suốt 10 s).
- **Vùng bay được** = số ô có tỷ lệ hoàn thành ≥ 0.9, từ 0 đến 24.
- Ba ô "mốc" được theo dõi riêng: (1, 30) là motor thật; (1, 60) và (2, 60) là motor kiểu Crazyflow.
- Thước đo phụ: **RMSE** bám quỹ đạo (cm) trên các episode hoàn thành, tại ô motor thật.

### 3.3 Các nhóm so sánh (arms)

| Tên | Mô tả | Vai trò |
|---|---|---|
| `nom_h1` | train ở motor thật, N_H = 1 | **baseline** |
| `nom_h8` | train ở motor thật, N_H = 8 | phương pháp chính |
| `nom_h8m` | N_H = 8 nhưng a_{t−2}…a_{t−8} bị thay bằng lệnh hover cố định | **đối chứng H2** (cùng kích thước input, không có thông tin) |
| `dr_meas_h8` | domain randomization: mỗi episode bốc ngẫu nhiên d ∈ {1, 2}, τ ∈ [30, 60] ms | baseline mạnh, cần biết dải tham số |
| `oracle` | train thẳng ở motor chậm nhất (2, 60) | cận trên ở ô đó |
| `nom_h4`, `nom_h16`, `h1r` | các biến thể dùng khi sàng lọc (G1/G2); `h1r` = N_H = 1 + quan sát tốc độ rotor | sàng lọc |

### 3.4 Huấn luyện
- **PPO** (Stable-Baselines3). MLP 64×64, 4 env × 1024 bước, batch 256, 10 epoch, γ = 0.99, λ = 0.95, clip 0.2, target_kl 0.02, lr 3e-4 giảm tuyến tính, **10⁶ bước mỗi run**.
- **Chọn checkpoint** theo quy tắc cố định, chỉ dùng tập validation: tỷ lệ hoàn thành cao nhất → trong số đó lấy RMSE ≤ 1.02 × min → lấy checkpoint muộn nhất. Một run được coi là "học được" khi tỷ lệ hoàn thành validation ≥ 0.95.

---

## 4. Giao thức thực nghiệm (thiết kế chống "p-hacking")

### 4.1 Các tập dữ liệu (split)
Quỹ đạo tham chiếu và trạng thái đầu sinh ngẫu nhiên từ các seed tách biệt:
- **val** (20 episode/ô): dùng cho mọi quyết định thiết kế.
- **test₄** (30 episode/ô): **khoá**, chỉ mở một lần ở G3.
- **test₅** (30 episode/ô): tập mới, mở một lần ở G3b.

### 4.2 Các giai đoạn

| Giai đoạn | Mục đích | Seed | Dữ liệu |
|---|---|---|---|
| **G1** | Sàng lọc độ dài lịch sử N_H ∈ {1, 4, 8, 16} | 0, 1 | val |
| **G2** | Sàng lọc đối chứng (hover-filled, quan sát rotor) và DR | 0, 1 | val |
| *(chốt luật)* | Viết sẵn arm, kiểm định, ngưỡng; **đóng băng actor bằng SHA-256** trước khi mở test | – | – |
| **G3** | Xác nhận H1 | 100–104 | test₄ |
| **G3b** | Xác nhận H2 (train thêm 5 run `nom_h8m`, đánh giá lại actor G3) | 100–104 | test₅ |

### 4.3 Thống kê
- So sánh **ghép cặp theo seed** (5 seed). CI95 bằng bootstrap (10⁴ mẫu), p từ t-test ghép cặp, **hiệu chỉnh Holm** cho nhiều kiểm định trong cùng họ. Kèm theo số seed có hiệu dương và p của sign-flip test chính xác. Với 5 seed, p nhỏ nhất của sign-flip test là 0.0625.
- **Tiêu chí xác nhận**: CI95 > 0, ≥ 4/5 seed dương, p_Holm < 0.05.

### 4.4 Kiểm tra tính toàn vẹn
- Actor được băm SHA-256 trước khi chạy test. Mọi lần eval đều đối chiếu băm.
- Kiểm tra parity giữa các lần eval có sai lệch tối đa 1.06e-6, dưới ngưỡng 1e-5.
- Tổng **39 run train**: G1 8, G2 6, G3 20, G3b 5 run mới. **38,520 episode đánh giá**, 0 trùng lặp. Trung bình ≈ 0.86 giờ mỗi run trên CPU Colab.

---

## 5. Kết quả

### 5.1 G1: sàng lọc độ dài lịch sử (val, 2 seed)

| N_H | Vùng bay được | Ghi chú |
|---|---|---|
| 1 | 8.5 | |
| 4 | 9.0 | |
| 8 | 12.5 | **được chọn** |
| 16 | 16.5 | bị loại: RMSE 10.9 cm, vượt ngưỡng 1 cm |

→ Chọn N_H = 8 cho giai đoạn xác nhận.

### 5.2 G2: sàng lọc đối chứng (val, 2 seed)
- `nom_h8m` (hover-filled): 9.5 ô. Quan sát tốc độ rotor (`h1r`): 9.5 ô, RMSE 2.4 cm. DR: 19.5 ô nhưng RMSE 9.4 cm.
- Tín hiệu ban đầu: xoá lịch sử thì mất lợi ích, DR rộng nhưng kém chính xác.

### 5.3 G3: xác nhận H1 (test₄, 5 seed, 30 episode/ô)

| Arm | Vùng bay được ↑ | RMSE (cm) ↓ |
|---|---|---|
| `nom_h1` (baseline) | 9.4 | **2.3** |
| `nom_h8` | 14.4 | 5.6 (dải 2.9–8.7 theo seed) |
| DR | **19.2** | 12.3 |
| Oracle (2, 60) | 18.6 | 8.8 |

Kiểm định chính (`nom_h8` − `nom_h1`):
- **Vùng bay được: +5.0 ô, CI95 [3.8, 6.2], p_Holm = 0.004, 5/5 seed → H1 xác nhận.**
- Tỷ lệ hoàn thành trung bình: +0.170 [0.142, 0.191].
- RMSE: +3.34 cm [1.60, 5.19], p_Holm = 0.031. Đây là **cái giá về độ chính xác**, cũng có ý nghĩa thống kê.

Kiểm định phụ:
- DR − `nom_h8`, vùng bay được: +4.8 ô [4.0, 6.0], p = 0.002.
- DR − `nom_h8`, RMSE: +6.61 cm [1.00, 11.81], 4/5 seed, p = 0.106, chưa đủ ý nghĩa.

Quan sát thêm:
- Các ô `nom_h8` thắng `nom_h1`: (0, 80), (1, 45), (1, 60), (2, 15), (3, 0). **Không arm nào bay được ở d = 3 với τ ≥ 30 ms.**
- **DR**: theo quá trình train, RMSE ở motor thật giảm từ 14.9 cm (400k bước) xuống 5.2 cm (cuối). Nhưng tỷ lệ hoàn thành ở góc chậm nhất giảm từ 0.99 xuống 0.87. Quy tắc chọn checkpoint đã chọn mốc 400k cho 4/5 seed, nên RMSE của DR trong bảng cao. Đây là đánh đổi thật, không phải lỗi.

### 5.4 G3b: xác nhận H2 (test₅ mới, 5 seed)

| Arm | Vùng bay được ↑ | RMSE (cm) |
|---|---|---|
| `nom_h1` | 8.8 | – |
| `nom_h8m` (hover-filled) | 8.6 | – |
| `nom_h8` | **13.8** | 6.0 |

- **Q1 (`nom_h8` − `nom_h8m`): +5.2 ô [3.8, 6.6], p_Holm = 0.006 → H2 xác nhận.**
- `nom_h8m` − `nom_h1`: −0.2 ô [−0.8, 0.4], p = 0.62. Thêm chiều đầu vào mà không có thông tin thì **không giúp gì**.
- `nom_h8` − `nom_h1`: +5.0 ô, lặp lại đúng kết quả G3 trên tập test mới.
- RMSE `nom_h8` − `nom_h8m`: +3.57 cm [1.53, 5.77], p_Holm = 0.087.

### 5.5 Kiểm tra chéo simulator
Chạy cùng các actor đóng băng trong PyBullet và MuJoCo với tham số xe và motor khớp nhau. Tỷ lệ hoàn thành ở 3 ô mốc lệch Crazyflow ≤ 0.02, RMSE lệch < 0.1 cm. → Hiện tượng là **thuộc tính của policy + động học motor**, không phải đặc thù của engine Crazyflow.

### 5.6 So với các công trình trước
- **Eschmann et al. (Learning to Fly, 2024)** dùng action history làm thành phần thiết kế để sim-to-real, nhưng không cô lập tác dụng của nó theo dải động học motor. Chúng em đo trực tiếp tác dụng đó.
- **Ferede et al. ("One Net to Rule Them All", ICRA 2025)** báo cáo thêm 1–3 hành động quá khứ không cải thiện. Kết quả của chúng em khớp với họ ở vùng ngắn (N_H = 4 gần như bằng N_H = 1: 9.0 so với 8.5) và cho thấy lợi ích chỉ xuất hiện khi lịch sử **đủ dài so với độ trễ + quán tính motor** (N_H = 8).
- **Mô hình actuator**: sai số replay 0.108 m, so với 0.1269 / 0.1119 m của IDSIA (mục 2.2).

---

## 6. Diễn giải

- **Vì sao lịch sử giúp?** Với motor có trễ d và quán tính τ, lực đẩy hiện tại phụ thuộc vào các lệnh của khoảng d + vài·τ/Δt bước trước. 8 bước (80 ms) bao được phần lớn "bộ nhớ" của motor ở phần lớn lưới, nên policy suy ra được trạng thái motor bị che khuất. G3b loại trừ giải thích "chỉ do mạng to hơn".
- **Cái giá**: policy có lịch sử bay "thận trọng" hơn nên kém chính xác ở motor danh định (RMSE ×2.4). Lịch sử là một lựa chọn rẻ ở giữa: vùng bay được bằng khoảng 75% DR, không cần biết dải tham số, RMSE bằng khoảng một nửa DR.
- **Ý nghĩa thực tế**: khi không chắc động học motor ngoài đời (pin yếu, motor mòn, simulator lệch), thêm lịch sử 8 bước là cách rẻ để tăng độ bền. Khi biết rõ dải tham số thì DR vẫn rộng hơn.

---

## 7. Hạn chế (nói thẳng)

1. **Chưa bay phần cứng.** Mọi kết quả là mô phỏng với tham số từ dữ liệu thật. Đây là điểm yếu lớn nhất nếu nhắm tạp chí Q2.
2. **Một nền tảng xe, một nhiệm vụ** (bám quỹ đạo), một thuật toán (PPO), một kiến trúc mạng (MLP 64×64).
3. **5 seed** cho giai đoạn xác nhận. Đủ cho kiểm định đã đăng ký, nhưng sign-flip test không thể dưới 0.0625.
4. Mô hình motor là lag bậc 1 + trễ. Bỏ qua phụ thuộc điện áp pin và bão hoà.
5. Đánh giá kiểm tra chéo ở PyBullet/MuJoCo mới làm ở 3 ô mốc, chưa phải toàn lưới.
6. Độ mới (novelty) hẹp: action history không phải ý tưởng mới. Đóng góp nằm ở **đo lường có kiểm soát + đối chứng H2 + giao thức chống thiên lệch**.

**Đánh giá trung thực về mức bài**: hiện phù hợp hội nghị robot (ICUAS, workshop). Muốn đạt Q2 chắc chắn cần ít nhất một trong các mục sau: bay thật, quy luật "độ dài lịch sử ↔ độ trễ" (G5), hoặc lưới đầy đủ trên PyBullet/MuJoCo.

---

## 8. Lịch sử hướng đi (để mentor hiểu vì sao có dự án này)
- Ban đầu nhóm theo hướng **Aerial Vision-Language Navigation (CityNav)**. Hướng này bị bỏ vì yêu cầu tính toán lớn và khó tạo đóng góp riêng.
- Chuyển sang **benchmark RL drone đa simulator**. Khảo sát thấy các simulator lệch nhau chủ yếu ở mô hình motor, nên thu hẹp thành câu hỏi cơ chế: *động học motor ảnh hưởng thế nào và action history có bù được không*.
- Partner phản biện (dẫn Ferede et al.) rằng lợi ích có thể do mạng nhiều input hơn. Đó là lý do có **G3b**, và G3b đã trả lời phản biện này.

---

## 9. Sản phẩm và vị trí file (trên máy `D:\uav-drone-project\`)

| Nội dung | Đường dẫn |
|---|---|
| Mã nguồn | `drone-xsim-v5\` |
| Kết quả G3 | `g3-xe-b\v1\colab_results\` (`ket_qua_g3.zip`, `G3_danh_gia.md`) |
| Kết quả G3b | `g3b-xe-b\v1\colab_results\` (`ket_qua_g3b.zip`, `G3B_danh_gia.md`, notebook đã chạy) |
| Tóm tắt G1–G3b và vị trí file từng giai đoạn | `TOM_TAT_G1_G3b_cho_partner.md` |
| Notebook trực quan hoá toàn bộ quá trình (có sẵn hình + số) | `viz_az\viz_az_G0_G3b.ipynb`, `.html` |
| Bản thảo bài báo LaTeX (IEEE) cho Overleaf | `paper-ieee\v2_overleaf.zip`, bản xem trước `v2_preview.pdf` |

Bài báo dự kiến: *"Action History Widens the Flyable Actuator Envelope of Motor-Level Reinforcement-Learning Policies for a Nano-Quadrotor"* (IEEE, 2 cột, ~12 trang, 15 hình, 6 bảng).

---

## 10. Bước tiếp theo (đề xuất, xin ý kiến mentor)

1. **Ngắn hạn**: hoàn thiện bản thảo (tác giả, chọn tạp chí/hội nghị, xác minh 2 trích dẫn còn TODO), rồi review nội bộ.
2. **Nâng tầm**, chọn một hoặc nhiều:
   - **Bay thật** trên Crazyflie 2.1 Brushless ở motor danh định và motor bị làm chậm nhân tạo. Đây là giá trị lớn nhất.
   - **G5**: quét N_H × độ trễ để tìm quy luật "lịch sử cần dài bao nhiêu theo d và τ".
   - Kiểm tra chéo **toàn lưới** trên PyBullet/MuJoCo.
   - Thêm thuật toán (SAC) hoặc kiến trúc có bộ nhớ (GRU) để so với action history.

**Câu hỏi cho mentor**: nên ưu tiên bay thật hay G5? Hướng tạp chí hay hội nghị robot trước?

---

## Phụ lục: thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Actuator / động học motor | Quan hệ giữa lệnh gửi motor và tốc độ cánh quạt thực tế |
| Trễ d | Số bước 10 ms từ lúc gửi lệnh đến lúc motor bắt đầu phản ứng |
| Hằng số thời gian τ | Thời gian motor đạt ~63% giá trị lệnh; càng lớn càng "ì" |
| Action history N_H | Số hành động quá khứ đưa vào quan sát của policy |
| Hover-filled control | Đối chứng giữ kích thước input nhưng xoá thông tin lịch sử |
| Domain randomization (DR) | Train trên nhiều tham số ngẫu nhiên để tăng độ bền |
| Oracle | Policy train đúng điều kiện được đánh giá (cận trên) |
| Flyable region | Số ô / 24 có tỷ lệ hoàn thành ≥ 90% |
| Holm | Phương pháp hiệu chỉnh p-value khi làm nhiều kiểm định |
| Seed | Hạt giống ngẫu nhiên; mỗi seed là một lần train độc lập |
| Sim-to-real gap | Khoảng cách hiệu năng giữa mô phỏng và thực tế |
