# AI RESEARCH PROJECT BLUEPRINT

### What Breaks Cross-Simulator Transfer of RL Nano-Quadrotor Policies? A Benchmark Grounded in Public Real-Flight Data

*Phiên bản 1.0, 22/11/2026. Giai đoạn: **lập kế hoạch**. Chưa có kết quả thực nghiệm RL nào.*

**Nhóm thực hiện:** 2 người. Compute trên Kaggle (CPU).

**Tài liệu nền trong project:**
- `drone-rl-repo-analysis-strategy.md`
- `drone-rl-pipeline-v2.md`
- `drone-rl-5-notebooks-findings.md`
- `drone-rl-5-materials-check.md`
- `drone-rl-cross-sim-methodology.md`
- `de-xuat-drone-rl-cross-simulator.md`
- `drone-rl-research-plan.md`

### Quy ước nhãn bằng chứng (dùng trong toàn bộ tài liệu)

| Nhãn | Nghĩa |
|---|---|
| **[Đo]** | Giá trị nhóm tự đo: chạy code trong sandbox hoặc đọc trực tiếp từ dữ liệu / code ở commit đã khóa |
| **[Paper]** | Giá trị do tác giả công bố trong paper hoặc README; chưa tự kiểm lại |
| **[Ước]** | Ước lượng, có ghi giả định và cách tính |
| **[Chưa biết]** | Chưa có cơ sở. Phải đo hoặc tra trước khi dùng |
| **[GT]** | Giả thuyết, chưa kiểm chứng |

### Các commit được khóa

| Repo | Commit |
|---|---|
| gym-pybullet-drones | `781e434` |
| MuJoCo-Drones-Gym | `664e736` |
| Crazyflow | `aa54a0e` |
| NanoBench | `934a1ab` |
| IDSIA nanodrone-sysid-benchmark | `2d921b5` (main), `f17f6b3` (nhánh dev) |

---

## 1. Executive Summary

**Vấn đề.** Policy RL cho drone nano (Crazyflie) thường được train trong một simulator mã nguồn mở rồi dùng ở nơi khác. Chưa có nghiên cứu nào đo có hệ thống ba điều:
- policy train ở simulator này còn bay được bao nhiêu khi chuyển sang simulator khác;
- thành phần vật lý nào gây ra phần chênh lệch;
- những thành phần đó có khớp với sai lệch so với dữ liệu bay thật hay không.

**Cách làm.** Benchmark chéo 3 simulator mở:
- gym-pybullet-drones (engine Bullet);
- MuJoCo-Drones-Gym (MuJoCo, cùng mô hình với pybullet);
- Crazyflow (JAX, tham số nhận dạng từ bay thật).

Công bằng được đảm bảo bằng ba thứ dùng chung: **adapter chuẩn hóa** (đã kiểm chứng bằng test tự động), **một controller** và **một cài đặt PPO**. Kết quả được neo vào **hai dataset bay thật công khai**:
- IDSIA nano-drone SysID: replay open-loop, input là tốc độ rotor;
- NanoBench: replay closed-loop, setpoint + controller onboard.

**Câu hỏi nghiên cứu**
- **RQ1:** Ma trận chuyển 3×3. Tách phần gap do engine và phần do mô hình; so action RPM với CTBR.
- **RQ2:** Thành phần vật lý nào gây gap? Gap giữa simulator có khớp với sai số trên dữ liệu thật không?
- **RQ3 (stretch):** Mô hình hybrid làm proxy drone thật.
- **RQ4:** Domain randomization (DR) với dải lấy từ gap đo được.

**Bằng chứng sơ bộ đã có** (đều là [Đo], chưa phải kết quả RL):
- Quy ước motor của MuJoCo-Drones-Gym là **ảnh gương** của pybullet.
- k_M/k_F của pybullet lớn gấp 3,42 lần giá trị nhận dạng trong Crazyflow.
- Bullet có damping ngầm khoảng 0,077/s.
- Baseline naive của IDSIA tái lập lệch ≤ 1,1%.
- NanoBench còn 76 chuyến sạch trong số 107 file.

**Tài nguyên**
- Không cần GPU. pybullet đo được [Đo] 5 577 bước env/s ở 1000 Hz vật lý / 100 Hz điều khiển, trên 1 lõi CPU sandbox.
- Kế hoạch đề xuất khoảng 184 lần train [Ước]. Tổng khoảng 40–135 giờ phiên Kaggle 4 lõi [Ước]. Con số chốt sau khi đo ở Milestone 1.

**Đóng góp dự kiến** (mỗi đóng góp có tiêu chí chứng minh ở mục 15):
1. Ma trận chuyển RL chéo simulator có cặp đối chứng engine.
2. Audit quy ước/tham số kèm bộ test mở.
3. Gán gap cho từng thành phần, nối với sai số trên dữ liệu thật công khai.
4. DR hiệu chuẩn từ gap đo được.
5. Tài nguyên tái lập: manifest NanoBench đã làm sạch, tái lập giao thức IDSIA.

**Thời gian:** 13 tuần, 9 milestone, có cổng kiểm tra (G1–G3).

---

## 2. Problem Statement

*(Phase 1)*

### 2.1 Problem Statement

**Phát biểu hình thức.**

Cho:
- các simulator S₁, S₂, S₃ cùng mô phỏng một drone Crazyflie và một task T;
- policy π_i được train bằng cùng thuật toán và ngân sách trên S_i;
- J_j(π) là hiệu năng của π khi chạy trên S_j, đo bằng success, RMSE và crash.

Định nghĩa:
- gap chuyển: Δ_ij = J_j(π_j) − J_j(π_i);
- tỉ lệ chuyển: ρ_ij = J_j(π_i) / J_j(π_j).

Bài toán gồm ba phần:
1. Ước lượng Δ_ij, có khoảng tin cậy.
2. Phân rã Δ_ij theo nguồn: giao diện/quy ước, engine, và từng thành phần vật lý c_k (khối lượng, lực đẩy, k_M, động học rotor, drag…).
3. Kiểm tra xem những c_k làm Δ lớn có đồng thời làm tăng sai số dự đoán E_real(c_k) trên dữ liệu bay thật công khai hay không.

**Phát biểu đời thường.** Policy học bay trên simulator A thì bay thế nào trên simulator B? Cái gì làm nó hỏng? Cái làm nó hỏng có phải là cái làm simulator khác drone thật không?

### 2.2 Research Motivation (vấn đề thực tế)

1. **Chọn simulator đang dựa vào thói quen.**
   - gym-pybullet-drones là simulator RL phổ biến nhất cho Crazyflie [Paper: MuJoCo-Drones-Gym, arXiv 2606.08039].
   - Các nhóm mới thường chọn theo độ dễ cài, không theo độ trung thực.
2. **Drone nano rất nhạy với sai lệch mô hình.**
   - T/W thấp: khoảng 1,2 ở drone NanoBench khi gắn marker [Đo].
   - Motor brushed chậm: t63 khoảng 136 ms trong cf2x_L250 [Đo từ tham số Crazyflow].
   - Khối lượng thực tế khác xa giá trị mặc định: 27 g trong pybullet so với 40,85 g đo được [Paper: README NanoBench].
3. **Bay thật tốn kém và rủi ro.**
   - Sim-to-sim là bước kiểm chứng trung gian rẻ, đã được dùng trong thực hành (Humanoid-Gym; E2E-Fly).
   - Nhưng chưa có thước đo nào cho thấy gap sim-to-sim có báo trước gap sim-to-real hay không.
4. **Gap giả do quy ước.**
   - Nhóm đã tìm thấy [Đo]: MuJoCo-Drones-Gym đặt motor theo ảnh gương của pybullet; quaternion khác thứ tự; ω khác hệ; G khác.
   - Đem thẳng policy RPM qua lại sẽ cho gap không do vật lý. Các so sánh trước có thể đã lẫn lỗi này (Mohammed & Valdenegro-Toro 2020 không chuẩn hóa giao diện).
5. **Dữ liệu thật đã công khai nhưng chưa được dùng để chấm simulator RL.**
   - Crazyflow so simulator với bay thật bằng dữ liệu riêng, không công bố.
   - NanoBench và IDSIA công bố dữ liệu, nhưng dùng cho system identification, không dùng để đánh giá simulator RL.

### 2.3 Research Objectives

| Mã | Mục tiêu | Đo bằng |
|---|---|---|
| O1 | Xây hạ tầng so sánh công bằng: adapter + controller + PPO dùng chung, có test tự động | Qua cổng G1 (mục 9.4) |
| O2 | Đo ma trận chuyển 3×3 cho 2 task × 2 action, có khoảng tin cậy | Heatmap IQM + CI 95% |
| O3 | Tách gap theo engine và theo thành phần vật lý | Hiệu ứng leave-one-in/out, có CI |
| O4 | Kiểm tra liên hệ giữa gap sim-to-sim và sai số trên dữ liệu thật | Hệ số tương quan hạng, có CI |
| O5 | Đánh giá DR hiệu chuẩn so với DR đều và train nhiều simulator | Leave-one-sim-out IQM |
| O6 | Công bố tài nguyên tái lập | Code, test, manifest, config, seed |

### 2.4 Research Scope (trong phạm vi)

- **Drone:** họ Crazyflie 2.x. Hai bộ tham số thật: `cf2x_L250` (brushed, gần drone NanoBench) và `cf21B_500` (brushless, drone IDSIA). Thêm tham số CF2X mặc định của pybullet/MuJoCo.
- **Simulator:** 3 cái ở trên, khóa commit.
- **Task:**
  - T1 hover: giữ một điểm;
  - T2 figure-8: bám quỹ đạo, có 2 mức tốc độ.
- **Action:**
  - A1: RPM chuẩn hóa;
  - A2: CTBR (lực đẩy tổng + tốc độ góc mong muốn), qua một rate controller dùng chung.
- **Thuật toán RL:** PPO (SB3), cùng hyperparameter.
- **Observation:** trạng thái động học (không dùng ảnh).
- **Dữ liệu thật:** IDSIA (main + nhánh dev), NanoBench (76 chuyến sạch).

### 2.5 Ngoài phạm vi

- Bay trên drone thật. Không có phần cứng nên **không claim sim-to-real**.
- Observation từ ảnh/camera; điều hướng tránh vật cản; multi-agent.
- Simulator khác (Isaac, Genesis, Flightmare, L2F, CrazySim). Để dành cho future work.
- So sánh nhiều thuật toán RL (SAC, TD3…), trừ một kiểm tra độ nhạy nhỏ (E7).
- Viết simulator mới hoặc sửa engine.
- Headline kiểu "simulator nào giống thật nhất". Crazyflow đã làm việc này trên dữ liệu riêng. Ở đây chỉ dùng replay để gán lỗi cho từng thành phần.

---

## 3. Research Gap

### 3.1 Các nghiên cứu liên quan đã phân tích

| Nghiên cứu | Làm gì | Thiếu gì so với bài toán của mình |
|---|---|---|
| Mohammed & Valdenegro-Toro 2020 (arXiv 2010.14444) | RL train trên một engine, test trên các engine khác. Task Gym chung | Không chuẩn hóa giao diện giữa engine; không phải quadrotor; không phân rã nguồn gap; không có dữ liệu thật |
| Kaufmann, Bauersfeld, Scaramuzza, ICRA 2022 (arXiv 2202.10796) | So kiểu action (LV / CTBR / SRT); CTBR chuyển sim-to-real bền hơn điều khiển từng rotor [Paper] | Một simulator tự viết + mô hình BEM; không so chéo simulator mở; drone agile, không phải nano |
| Panerati et al., IROS 2021 (gym-pybullet-drones) | Môi trường RL cho Crazyflie trên Bullet | Không so với simulator khác bằng RL; tham số CF2X cũ |
| Tayal 2026 (MuJoCo-Drones-Gym, arXiv 2606.08039) | Port thiết kế pybullet sang MuJoCo; Section 5 so trực tiếp với gym-pybullet-drones [Paper] | Abstract không có số RL hay tốc độ [Paper]; [Chưa biết] Section 5 có so transfer policy không, cần đọc toàn văn |
| Schuck et al. 2026 (Crazyflow, arXiv 2606.01478) | So sim-to-real bằng RMS sai số vị trí với GPD, L2F, CrazySim; giảm gap ít nhất 46,0% [Paper] | Chỉ controller cổ điển trong phần so sánh; không có MuJoCo; không có RL train-A-test-B; dữ liệu thật không công bố |
| Lei et al. 2025 (PolySim, arXiv 2510.01708) | Train trên nhiều simulator cùng lúc (randomization ở mức dynamics); trên MuJoCo, success tăng 52,8% so với baseline IsaacSim [Paper] | Humanoid, không phải quadrotor; không phân rã thành phần; không neo dữ liệu thật công khai |
| Chen et al. 2024/2025 (SimpleFlight, arXiv 2412.11764) | 5 yếu tố thiết kế PPO cho zero-shot sim-to-real trên Crazyflie 2.1; giảm hơn 50% sai số tracking [Paper] | Một simulator; không so chéo simulator |
| Busetto et al. 2026 (IDSIA, CEP vol. 172, arXiv 2512.14450) | Benchmark system ID: naive / physics / residual / phys+res / LSTM; MAE theo horizon [Paper] | Không đánh giá simulator RL; baseline physics đặt gia tốc góc = 0 [Paper] |
| Ullah & Baca 2026 (NanoBench, arXiv 2603.09908) | Dataset 3 task: sysid, controller, state estimation [Paper] | Không dùng để chấm simulator; nhiều lỗi dữ liệu (mục 5.1) |
| E2E-Fly 2026 (arXiv 2604.12916) | Kiểm chứng sim-to-sim VisFly → AirSim trước khi bay thật [Paper] | Là bước kiểm chứng trong một hệ thống, không phải benchmark có phân rã nguồn gap |

### 3.2 Khoảng trống

| Mã | Khoảng trống | Mức chắc chắn |
|---|---|---|
| G1 | Chưa có ma trận chuyển policy RL giữa các simulator quadrotor mở, với giao diện đã chuẩn hóa và kiểm chứng bằng test | Trung bình. Chưa tìm thấy qua các lượt tìm kiếm trong phiên, nhưng **chưa làm systematic review**. Phải tìm lại trước khi viết chữ "first" (Milestone 8) |
| G2 | Chưa có phân rã gap sim-to-sim của RL quadrotor theo từng thành phần vật lý | Trung bình, cùng lý do |
| G3 | Chưa có nghiên cứu kiểm tra gap sim-to-sim có báo trước sai số trên dữ liệu thật hay không | Trung bình. Crazyflow so sim-to-real nhưng không nối với gap RL |
| G4 | Chưa có đánh giá simulator RL trên dữ liệu bay thật **công khai**, ai cũng tái lập được | Cao hơn: dữ liệu của Crazyflow không công bố [Đo: `results/` bị gitignore trong crazyflow_experiments] |
| G5 | Lỗi quy ước giữa pybullet và MuJoCo-Drones-Gym chưa được ghi nhận công khai | Cao: đọc code ở commit đã khóa [Đo]; chưa thấy issue nào trên repo [Chưa biết, cần kiểm lại] |

---

## 4. Research Questions & Hypotheses

*(Phase 2)*

### 4.1 Research Questions Matrix

#### RQ1a: Mức chuyển

**Câu hỏi.** Policy PPO train trên S_i giữ được bao nhiêu hiệu năng trên S_j (i ≠ j)? Mức đó phụ thuộc task và kiểu action thế nào?

**Lý do.** Đây là thông tin thực tế cần nhất khi chọn simulator, và là nền cho mọi RQ khác.

**Cơ sở.**
- Mohammed 2020: chuyển giữa engine thường thất bại, phụ thuộc mạnh vào seed.
- Kaufmann 2022: CTBR bền hơn SRT.

**Biến.**
- Độc lập: S_train, S_test, task, action.
- Phụ thuộc: success, crash, RMSE.

**Phương pháp:** E1.

**Metric:** ρ_ij, Δ_ij, IQM success, RMSE.

**Tiêu chí đã trả lời:** Có heatmap đầy đủ 3×3 × 2 task × 2 action, mỗi ô có CI 95% từ ≥ 5 seed.

#### RQ1b: Engine hay mô hình

**Câu hỏi.** Sau khi đã chuẩn hóa quy ước, gap giữa pybullet và MuJoCo (cùng công thức, khác engine) lớn cỡ nào so với gap giữa pybullet và Crazyflow (khác mô hình)?

**Lý do.** Cần tách "engine" khỏi "mô hình" để biết nên sửa ở đâu.

**Cơ sở.** MuJoCo-Drones-Gym là bản port của pybullet [Paper]. DYN của MuJoCo ghi rõ là dựa trên tích phân tường minh của pybullet [Đo].

**Biến.**
- Độc lập: chế độ native / matched; cặp simulator.
- Phụ thuộc: Δ.

**Phương pháp:** E2.

**Metric:** Δ ở chế độ native, Δ ở chế độ matched, và hiệu của hai giá trị.

**Tiêu chí đã trả lời:** Có CI cho Δ(pyb↔mj, matched) và Δ(pyb↔cf, native), và kết luận được hai CI có chồng nhau không.

#### RQ2a: Thành phần vật lý

**Câu hỏi.** Trong mô hình cấu hình được (first_principles của Crazyflow), thành phần c_k nào làm gap tăng nhiều nhất? Có tương tác giữa các thành phần không?

**Lý do.** Để biết cần hiệu chuẩn cái gì trước.

**Cơ sở.**
- Bảng tham số khác nhau giữa các simulator [Đo].
- Ablation dạng VARIANTS trong crazyflow_experiments.

**Biến.**
- Độc lập: c_k ∈ {khối lượng/quán tính, đường cong lực đẩy, k_M, rotor lên/xuống, mô-men phản lực, drag, damping, trễ lệnh, G}; bộ tham số (L250, cf21B).
- Phụ thuộc: Δ.

**Phương pháp:** E5.

**Metric:** δ_k (leave-one-in) và δ_−k (leave-one-out), có CI; vài cặp tương tác.

**Tiêu chí đã trả lời:** Xếp hạng δ_k cho cả 2 bộ tham số, có CI.

#### RQ2b: Nối với dữ liệu thật

**Câu hỏi.** Những thành phần làm gap RL lớn có đồng thời làm tăng sai số replay trên dữ liệu thật không (IDSIA open-loop, NanoBench closed-loop)?

**Lý do.** Cho biết sim-to-sim có dùng làm proxy rẻ cho sim-to-real được không.

**Cơ sở.**
- Giao thức IDSIA: MAE theo horizon.
- Giao thức closed-loop kiểu Crazyflow (RMS sai số vị trí).

**Biến.**
- Độc lập: c_k.
- Phụ thuộc: δ_k (gap RL), ε_k (thay đổi sai số replay).

**Phương pháp:** E3, E4, E6.

**Metric:** Spearman ρ giữa δ_k và ε_k, CI bằng bootstrap; bảng đặt cạnh nhau.

**Tiêu chí đã trả lời:** Có ρ kèm CI cho cả open-loop và closed-loop. Kết quả âm hay bằng 0 cũng là một câu trả lời.

#### RQ3 (stretch): Hybrid proxy

**Câu hỏi.** Mô hình hybrid (first_principles + residual MLP học từ IDSIA) có giảm sai số replay so với first_principles không? Thứ hạng của các policy trên hybrid có khác thứ hạng trên các simulator không?

**Lý do.** Muốn có một môi trường đánh giá gần thật hơn.

**Cơ sở.** IDSIA: phys+res tốt nhất cho vị trí dài hạn [Paper].

**Biến.**
- Độc lập: mô hình đánh giá.
- Phụ thuộc: MAE replay; thứ hạng policy.

**Phương pháp:** E12.

**Metric:** MAE ở h = 1/10/50; Kendall τ giữa các thứ hạng.

**Tiêu chí đã trả lời:** Có MAE trên split test của IDSIA, và τ có CI.

#### RQ4: DR hiệu chuẩn

**Câu hỏi.** Train với DR có dải lấy từ gap đo được (RQ2) có cho mức chuyển sang simulator chưa thấy cao hơn DR đều, train nhiều simulator, và train một simulator không?

**Lý do.** Đây là cải tiến thực dụng rút ra từ RQ2.

**Cơ sở.**
- Domain randomization (Tobin 2017).
- PolySim: randomization ở mức dynamics.

**Biến.**
- Độc lập: chiến lược train.
- Phụ thuộc: J trên simulator để ngoài.

**Phương pháp:** E9.

**Metric:** IQM success / RMSE theo leave-one-sim-out.

**Tiêu chí đã trả lời:** So cặp có CI giữa 4 chiến lược, trên 3 lần để-ngoài.

### 4.2 Research Hypotheses

*Tất cả đều là [GT]. Ngưỡng được chốt trước khi chạy, lưu trong `experiments/preregistration.md` (Milestone 4).*

| Mã | Giả thuyết | Bác bỏ nếu |
|---|---|---|
| H1a | IQM success ngoài đường chéo thấp hơn trên đường chéo, ở mọi ô có Crazyflow | CI của hiệu chứa 0 ở đa số ô có Crazyflow |
| H1b | ρ_ij của A2 (CTBR) lớn hơn của A1 (RPM), xét trung bình các ô ngoài đường chéo | CI của hiệu ρ(A2) − ρ(A1) chứa 0 hoặc âm |
| H1c | Chế độ matched sau chuẩn hóa: ρ(pyb↔mj) ≥ 0,9. Chế độ "native thô" (không xử lý ảnh gương): ρ(pyb→mj, A1) thấp rõ rệt | ρ(matched) < 0,9 với CI dưới 0,9 |
| H2a | Ba thành phần có δ_k lớn nhất nằm trong {khối lượng/lực đẩy, động học rotor, k_M} ở bộ L250. Ở cf21B, động học rotor tụt hạng (motor brushless trễ khoảng 20 ms [Đo]) | Thứ hạng ngược lại, với CI tách biệt |
| H2b | Spearman ρ(δ_k, ε_k) > 0 cho open-loop IDSIA | CI của ρ chứa 0. Ghi chú: chỉ khoảng 9 thành phần, nên lực thống kê thấp; báo cáo như kết quả mô tả |
| H3 | Hybrid giảm MAE vị trí ở h = 50 so với first_principles trên split test IDSIA | MAE không giảm |
| H4 | DR hiệu chuẩn ≥ DR đều và ≥ single-sim ở leave-one-sim-out, cùng ngân sách bước | CI của hiệu chứa 0 hoặc âm |

### 4.3 RQ-to-Experiment Mapping

| RQ | Experiment chính | Experiment phụ | Giả thuyết |
|---|---|---|---|
| RQ1a | E1 (ma trận RL) | B1, B2 (baseline), E7 (độ nhạy hyperparameter), E8 (độ bền), E10 (quỹ đạo lạ), E11 (failure) | H1a, H1b |
| RQ1b | E2 (native vs matched) | E0 (test DYN parity) | H1c |
| RQ2a | E5 (ablation) | — | H2a |
| RQ2b | E3 (replay IDSIA), E4 (replay NanoBench), E6 (bảng nối) | B3, B4 | H2b |
| RQ3 | E12 (hybrid) | B3 | H3 |
| RQ4 | E9 (leave-one-sim-out DR) | E8 | H4 |

---

## 5. Materials & Resources

*(Phase 3)*

### 5.1 Dataset Selection Matrix

| Thuộc tính | IDSIA nano-drone SysID (main) | IDSIA nhánh dev (thô) | NanoBench |
|---|---|---|---|
| Nguồn chính thức | github.com/idsia-robotics/nanodrone-sysid-benchmark; paper CEP vol. 172 (2026), arXiv 2512.14450 | Cùng repo, nhánh dev, commit `f17f6b3` | github.com/syediu/nanobench-iros2026; arXiv 2603.09908 |
| Tải được | Có, qua Git LFS. Trong sandbox tải qua `media.githubusercontent.com` vì `git lfs pull` bị chặn [Đo] | Có (parquet trong git) [Đo] | Có, CSV trong git [Đo] |
| Dung lượng | 29 MB thư mục `data/` [Đo] | Repo kèm nhánh dev khoảng 1,4 GB do git object [Đo] | 278 MB thư mục `datasets/` [Đo] |
| Số mẫu | Khoảng 75k mẫu, 15 chuyến, 100 Hz [Paper]. Test 19 497 [Đo, khớp paper]; train 55 599 [Đo] so với 55 999 [Paper] | 21 parquet bay thật thô: melon 4, multisine 4, random1 4, random2 4, square 5 [Đo]. Cùng nhánh còn dữ liệu sim, dự đoán của model, old/debug (tổng 76 parquet) | README: 172 chuyến / 107 phút [Paper]. Repo: 107 CSV / 72,7 phút [Đo]. 20 file trùng, 11 chuyến hỏng → **76 chuyến sạch** [Đo] |
| Features / labels | 21 cột: t, vị trí, quaternion xyzw, vận tốc, ω hệ thân, 4 tốc độ motor (rad/s), gia tốc hệ thân [Đo]. Input: 4 tốc độ rotor. Output: trạng thái 13 chiều [Paper] | Thêm setpoint (vị trí, quaternion, vận tốc, ω), lệnh motor chuẩn hóa `m*_thrust`, `m*_erpm`, thrust/torque, Vbat, `is_flying` [Đo] | 52 cột: Vicon (góc là **radian** dù README ghi độ [Đo]), IMU, EKF, PID internals, PWM motor, setpoint, pin 10 Hz [Paper] |
| Định dạng | CSV qua LFS | Parquet | CSV phẳng |
| License | **Không có** [Đo] | **Không có** | BSD-3-Clause [Đo] |
| Split | Train: Square, Random, Chirp; test: Melon [Paper]. Lưu ý paper tự mâu thuẫn: Section 6.1 ghi Multisine [Paper]. Tên checkpoint `*_random_square_chirp.pt` ủng hộ Chirp [Đo] | Không có split chính thức | Task 1: train nhóm A (temporal 80/20), test nhóm B. Task 2: `split_by_file` 70/15/15, seed 42 [Đo] |
| Chất lượng | Tốt. Hồi quy mô-men R² ≤ 0,19 nên yaw kém ràng buộc [Đo]. Jz và k_M trong code lệch paper 10 lần [Đo] | Thô; có chuyến "corrupt" và "dark"; nhánh chưa merge | Nhiều lỗi: file trùng; chuyến hỏng (PWM > 65535, Vbat 2,0/10,5 V, EKF lệch hàng mét, không cất cánh); bảng kết quả từ phiên bản dữ liệu khác; nhóm A chỉ còn 2 chuyến [Đo]. Khối lượng: abstract ghi 27 g (bản gốc), README ghi 40,85 g đo được khi bay có marker [Paper] |
| Phù hợp | **Cao cho open-loop** (RQ2b, RQ3): input RPM cắm thẳng vào adapter, không có controller xen vào; drone cf21B có sẵn trong Crazyflow | Trung bình: định danh trễ motor (lệnh → eRPM khoảng 20 ms [Đo]) và closed-loop phụ | **Cao cho closed-loop** (RQ2b): có setpoint + PID onboard + Vicon + pin. Thấp cho sysid (input PWM, không đo RPM) |
| Rủi ro riêng | Không license → không phát lại | Có thể bị xóa; không license | `split_by_file` trên dữ liệu có file trùng → **leakage** trong task 2 của họ [Đo] |

**Quyết định:**
- IDSIA main là dataset chính cho open-loop.
- NanoBench (sau khi làm sạch) là dataset chính cho closed-loop.
- IDSIA dev là nguồn phụ, chỉ dùng để định danh trễ motor.

### 5.2 Repository Comparison

| Thuộc tính | gym-pybullet-drones | MuJoCo-Drones-Gym | Crazyflow | NanoBench | IDSIA |
|---|---|---|---|---|---|
| Repo chính thức | utiasDSL/gym-pybullet-drones | tau-intelligence/MuJoCo-drones-gym | learnsyslab/crazyflow | syediu/nanobench-iros2026 | idsia-robotics/nanodrone-sysid-benchmark |
| Tác giả gốc | Panerati, Zheng, Zhou, Xu, Prorok, Schoellig (IROS 2021) | Manan Tayal (arXiv 2606.08039) | Schuck, Rath, Hua, Goudar, Zhou, Schoellig (arXiv 2606.01478) | Ullah, Baca (arXiv 2603.09908) | Busetto, Cereda, Forgione, Maroni, Piga, Palossi (CEP 2026) |
| Sức khỏe repo [Đo] | 865 commit, 2020→21/11/2026, ~90% do 1 người viết | 15 commit, 05→11/2026, 3 tác giả | 495 commit, 11/2024→20/11/2026 | 4 commit, 1 tác giả, dừng từ 09/2026 | 43 commit (main), dev dừng 12/2025 |
| Mã nguồn | Đủ | Đủ | Đủ | Thiếu code task 1 (gitlink hỏng) | Đủ (train/test/models) |
| Cài đặt | pybullet không có wheel cho Python > 3.10, phải build (`CFLAGS="-Dfdopen=fdopen"`); `pip install -e` hỏng do poetry khóa phiên bản → thêm vào `sys.path` [Đo] | pip mujoco [Chưa biết trên Kaggle] | Python ≥ 3.12; jax ≥ 0.7 trừ 0.10.2; pixi [Đo] | pandas | torch |
| Dependencies chính | pybullet, gymnasium, numpy, scipy, transforms3d; SB3 cho ví dụ | mujoco, gymnasium; jax/mjx (tùy chọn) | jax, numpy, scipy (`SCIPY_ARRAY_API=1`), mujoco (MJCF) | pandas, torch | torch, numpy, nonlinear_benchmarks (submodule) |
| Checkpoint có sẵn | Không | Không | Không (không cần) | `bc_lstm.pt`, `bc_mlp_policy.pt`, `dynamics_mlp.pt`, `obs_scaler.pkl` (task 2) [Đo] | `.pt` và ONNX cho physical / residual / phys+res / LSTM [Đo] |
| Hướng dẫn tái lập | README + ví dụ `learn.py` | README + ví dụ | Docs đầy đủ, `pixi.lock`, 191 test, CI | README; nhiều đường dẫn ghi cứng theo máy tác giả | README; script train/test |
| Tương thích project | Simulator A qua adapter | Simulator B qua adapter (hoán vị motor + đổi dấu yaw) | Simulator C; mô hình cho ablation; controller tham chiếu | Dữ liệu closed-loop | Dữ liệu open-loop + baseline có sẵn |
| Lỗi đã biết [Đo] | Test không kiểm vật lý; damping ngầm của Bullet; G = 9,8; ω hệ thế giới; k_M ×3,42 | Motor ảnh gương; không có file LICENSE (pyproject ghi MIT); không CI; task RL hover mới sửa ngày 08/11/2026; drag ngầm qua fluid | Env là JAX VectorEnv, không dùng thẳng với SB3; mặc định so_rpy + attitude | Gitlink hỏng; dữ liệu trùng/hỏng; đơn vị sai trong README | Không license; Jz và k_M lệch paper; train 55 599 vs 55 999 |

**Repo tham khảo (không tích hợp):**
- crazyflow_experiments: cấu trúc adapter, ablation dạng VARIANTS.
- SimpleFlight: thiết kế obs/reward.
- PolySim: code công bố tại github.com/EmboMaster/PolySim [Paper].

### 5.3 Simulation Environment Specification

| Thuộc tính | gym-pybullet-drones | MuJoCo-Drones-Gym | Crazyflow |
|---|---|---|---|
| Tài liệu | README, docstring | README, paper | Docs (get-started, user-guide), `SKILL.md` |
| Engine | Bullet (PYB) hoặc python tường minh (DYN) | MuJoCo RK4 hoặc DYN | JAX, tích phân tường minh |
| Tham số drone [Đo] | CF2X: 27 g, k_F 3,16e-10, k_M 7,94e-12, hover 14 468 RPM | Giống pybullet (dict `DRONE_PARAMS`) | cf2x_L250: 32,8 g, thrust_max 0,12 N, hover 19 217 RPM, max 23 216 RPM. cf21B_500: brushless 45 g |
| Động học motor | Tức thời | Tức thời | Bậc nhất bất đối xứng: t63 lên 136 ms, xuống 100 ms (L250) |
| Khí động | Tùy chọn: ground effect, drag, downwash; damping ngầm của Bullet khoảng 0,077/s [Đo] | Tùy chọn như pybullet + fluid drag ngầm (density 1,225; viscosity 1,8e-5) | Tùy dynamics (so_rpy_rotor_drag, first_principles) |
| Quy ước [Đo] | G 9,8; quat xyzw; ω hệ thế giới; m0 ở (+x,−y) | G 9,81; quat wxyz; ω lấy từ qvel; m0 ở (+x,+y) (ảnh gương) | Mixing matrix giống pybullet; trạng thái là pytree |
| Kịch bản sẵn có | Hover, multi-hover, Ctrl, Velocity, PettingZoo | 7 env: hover, velocity, multi-hover, waypoint, formation, gate racing, template [Paper] | DroneEnv, FigureEight, Landing, ReachPos, ReachVel |
| Action sẵn có | RPM, PID, VEL, ONE_D_* | RPM, collective thrust, VEL, PID waypoint, ATTITUDE | state, attitude, body_rate, force_torque, rotor_vel |
| Tốc độ | [Đo] 1 lõi sandbox: PYB 5 577 bước env/s ở 1000/100 Hz (55,8× thời gian thực); DYN 1 061 bước env/s | [Chưa biết], đo ở Milestone 1 | [Paper] khoảng 900 triệu bước/s đỉnh trên GPU tiêu dùng (song song hóa cực lớn, không so được với 1 env CPU). [Chưa biết] tốc độ trên CPU với 8 world |
| Cách sinh dữ liệu trong project | Rollout qua adapter `step_rotor` ở 500 Hz (vật lý 1000 Hz), policy 100 Hz | Như bên trái | Như bên trái |
| Tương thích phương pháp | Tốt; cần tắt damping ở biến thể matched | Tốt sau khi xử lý ảnh gương; cần tắt fluid ở matched | Tốt; cần bọc `Sim` thành SB3 VecEnv |

### 5.4 Technical Resource Inventory

| Nhóm | Thành phần | Trạng thái |
|---|---|---|
| Ngôn ngữ | Python 3.10–3.12 tùy môi trường (sandbox dùng 3.13) | [Đo] sandbox |
| Simulator | pybullet 3.2.7 (build từ source); mujoco; crazyflow + jax | pybullet đã chạy trong sandbox [Đo]; mujoco và jax **chưa chạy** vì pip bị chặn trong sandbox [Đo] |
| RL | stable-baselines3 (PPO), torch CPU | Chưa cài trong sandbox; chạy trên Kaggle |
| Môi trường | gymnasium 1.x | 1.4.0 trong sandbox [Đo] |
| Dữ liệu | pandas, pyarrow (parquet), numpy, scipy | pandas 3.0.5, numpy 2.5.3 [Đo] |
| Thống kê | rliable (IQM, stratified bootstrap), scipy.stats | Cần cài |
| Biểu đồ | matplotlib | Có |
| Quản lý môi trường | uv (venv Python 3.12 cho Crazyflow), Kaggle Datasets cho wheel và artifact | Kế hoạch |
| Pretrained model | Không cần cho RL. Checkpoint IDSIA (.pt/ONNX) dùng làm baseline replay [Đo: có trong repo] | — |
| Phần cứng | CPU. Kaggle CPU: 4 lõi, 30 GB RAM, phiên tối đa 12 giờ (sách *The Kaggle Book* trích docs Kaggle; phải kiểm lại trên tài khoản). GPU không bắt buộc (quota GPU 30 giờ/tuần theo cùng nguồn) | [Paper/nguồn thứ cấp] |
| Cloud thay thế | Colab hoặc máy CPU thuê. Giá chưa tra | [Chưa biết] |

### 5.5 Resource Feasibility Report

| Tài nguyên | Đã xác minh nguồn? | Truy cập được? | Phù hợp? | Rủi ro / việc còn thiếu |
|---|---|---|---|---|
| gym-pybullet-drones | Có (repo + bibtex IROS 2021) | Có. Đã build và chạy trong sandbox [Đo] | Cao | Chưa đo thời gian build trên Kaggle → build một lần, lưu wheel thành Kaggle Dataset |
| MuJoCo-Drones-Gym | Có (repo + bibtex arXiv) | Clone được. **Chưa chạy** [Đo] | Cao (cặp đối chứng engine) | Notebook 04 viết theo source, chưa chạy; phải chạy trên Kaggle ở Milestone 1. Thiếu file LICENSE |
| Crazyflow | Có (CITATION.cff, arXiv) | Clone được. **Chưa chạy phần simulator**; phần tham số đã đọc [Đo] | Rất cao | Python ≥ 3.12 trên Kaggle [Chưa biết phiên bản mặc định] |
| IDSIA data + checkpoint | Có (README + bibtex CEP) | Có, qua LFS media [Đo] | Rất cao | Không license → email tác giả; chạy checkpoint cần torch/onnxruntime |
| NanoBench | Có (README + arXiv) | Có [Đo] | Cao (closed-loop) | Phải làm sạch; dedupe trước khi chia |
| Kaggle compute | Nguồn thứ cấp | Có tài khoản (user đang dùng) | Đủ cho kịch bản đề xuất [Ước] | Throughput của MuJoCo/Crazyflow chưa đo |
| rliable, SB3 | Thư viện phổ biến (paper NeurIPS 2021, JMLR 2021) | pip trên Kaggle [Chưa biết, nhưng thường có] | Cao | — |

**Kết luận khả thi:** khả thi, với điều kiện Milestone 1 xác nhận ba việc:
- (i) MuJoCo-Drones-Gym và Crazyflow chạy được trên Kaggle;
- (ii) throughput của hai simulator này đủ: ≥ 500 bước policy/s mỗi tiến trình [Ước, ngưỡng tự đặt];
- (iii) bridge Crazyflow → SB3 hoạt động.

Nếu (i) hoặc (ii) thất bại, xem kịch bản tối thiểu ở mục 10.

---

## 6. Methodology

*(Phase 4)*

### 6.1 Methodology Specification

#### M1. Adapter chuẩn hóa (canonical adapter)

**Nguyên lý.** Mỗi simulator chỉ được truy cập qua một interface chung. Interface quy đổi trạng thái và lệnh về một quy ước duy nhất. Nhờ vậy, mọi khác biệt còn lại là khác biệt của plant (engine + mô hình), không phải của giao diện.

**Formulation.**
- Trạng thái chuẩn: s = (p, q, v, ω_B), trong đó p, v ∈ ℝ³ (hệ thế giới, z hướng lên), q là quaternion xyzw, ω_B là vận tốc góc ở hệ thân. G = 9,81 m/s².
- Với simulator k:
  - đổi trạng thái: s = T_k(s_k^native);
  - đổi lệnh: u_k^native = P_k · u, với u ∈ ℝ⁴ là tốc độ rotor (RPM) theo thứ tự motor chuẩn (= pybullet = Crazyflow = IDSIA) và P_k là ma trận hoán vị.
- Các phép đổi cụ thể:
  - pybullet: ω_B = R(q)ᵀ ω_W (pybullet trả ω ở hệ thế giới).
  - MuJoCo: q_xyzw = (q_x, q_y, q_z, q_w) lấy từ q_wxyz.
  - MuJoCo, motor:
    - P_mj ghép motor theo **vị trí hình học**;
    - riêng dấu mô-men yaw phải đổi bằng một vector dấu σ_mj = −σ, vì MuJoCo là ảnh gương: hoán vị xong thì roll/pitch khớp nhưng yaw ngược.
    - Adapter vá σ_mj khi tính mô-men phản lực, và **phải** có test lệnh step từng motor đi kèm.
- Hai thao tác của adapter:
  - `step_rotor(u)` gọi ở 500 Hz, bên trong tích phân vật lý ở 1000 Hz;
  - `reset(s)` đặt được trạng thái tùy ý, kể cả vận tốc và tốc độ rotor (cần cho replay).

**Input/Output.**
- Input: DroneParams (m, J, ℓ, k_F, k_M, τ_up, τ_down, hệ số drag), variant (physics, damping, fluid, rotor_dyn, km_scale, G), u.
- Output: s.

**Thành phần:** `conventions.py`, `params.py`, `adapters/{pyb,mj,cf}.py`, `tests/`.

**Ưu điểm.**
- Loại bỏ gap giả do quy ước.
- Tách được biến thể native và matched.
- Kiểm chứng được tự động.

**Hạn chế.**
- Không tránh được khác biệt bên trong engine (bước tích phân, contact).
- Vá dấu yaw của MuJoCo là can thiệp vào simulator, phải ghi rõ trong paper.

**Lý do chọn.** Mohammed 2020 thiếu chuẩn hóa giao diện. crazyflow_experiments dùng adapter cho từng simulator.

**Khả năng triển khai:** cao. Các phép đổi đã được xác định từ code [Đo].

#### M2. Controller dùng chung

**(a) Mellinger** (Mellinger & Kumar, ICRA 2011), dùng để đo gap của controller cổ điển và cho replay closed-loop.

- Lực đẩy: f = (−K_p e_p − K_v e_v + m g e₃ + m ä_ref) · R e₃.
- Sai số attitude: e_R = ½ (R_dᵀ R − Rᵀ R_d)^∨.
- Mô-men: τ = −K_R e_R − K_ω e_ω.
- Triển khai: port sang numpy từ bản trong Crazyflow. Bản Crazyflow đã được fuzz-test với `cffirmware` [Đo: `tests/fuzzing/test_mellinger.py`]. Yêu cầu parity < 1e-6.

**(b) Rate controller cho action CTBR:**
- τ = J [K_ω (ω_cmd − ω_B) + K_I ∫(ω_cmd − ω_B) dt].
- Bộ trộn: [f, τ]ᵀ = M · (k_F u²). Giải ra u = sqrt(M⁻¹[f, τ]ᵀ / k_F), có clip trong [0, u_max].
- Gain được chọn **một lần** trên mô hình tham chiếu (cf2x_L250), rồi giữ nguyên cho mọi simulator.

**Ưu điểm.** Gap đo được không bị lẫn khác biệt giữa các controller.

**Hạn chế.**
- Gain cố định có thể không tối ưu cho từng simulator.
- Điều này là chủ ý, nhưng phải báo cáo.

#### M3. Học policy bằng PPO

**Objective** (Schulman et al. 2017):
- L^CLIP(θ) = 𝔼_t [ min( r_t(θ) Â_t , clip(r_t(θ), 1−ε, 1+ε) Â_t ) ];
- r_t(θ) = π_θ(a_t | o_t) / π_θ_old(a_t | o_t);
- Â_t tính bằng GAE(γ, λ).

**Observation** (gợi ý từ SimpleFlight: vận tốc + ma trận quay trong input actor):
- o_t = [p − p_ref(t), v, vec(R), ω_B, a_{t−1}, {p_ref(t + iΔ) − p}_{i=1..K}].
- K = 0 cho hover, K = 10 cho figure-8.

**Action.**
- A1 (RPM): u = u_hover · (1 + α a), với a ∈ [−1, 1]⁴. α được chọn để không vượt trần RPM của cấu hình hẹp nhất.
  - Ví dụ: cf2x_L250 có u_max/u_hover = 23 216 / 19 217 ≈ 1,21 [Đo] → α ≤ 0,2.
- A2 (CTBR): f = m g (1 + β a₀); ω_cmd = ω_max · a_{1:3}.

**Reward.** Trọng số chốt trước, **không tune riêng cho từng simulator**:
- r_t = exp(−‖e_p‖ / σ_p) + w_up · (R e₃)·e₃ − w_ω ‖ω_B‖² − w_Δ ‖a_t − a_{t−1}‖²;
- crash (z < 0,05 m, nghiêng > 80° hoặc ‖e_p‖ > 2 m): kết thúc episode, r = −c.

**Lý do chọn PPO.**
- Phổ biến trong RL quadrotor: Kaufmann 2022, SimpleFlight, ví dụ trong gym-pybullet-drones, crazyflow_experiments.
- Ổn định với VecEnv.

**Hạn chế.** Kết luận có thể phụ thuộc thuật toán. E7 chỉ kiểm độ nhạy theo hyperparameter, không theo thuật toán.

#### M4. Đánh giá chéo và thống kê

- **Hiệu năng.** Cho policy π, simulator S_j và tập điều kiện đầu cố định 𝒳 (|𝒳| = 50):
  - J_j^succ(π) = (1/|𝒳|) Σ 𝟙[success];
  - J_j^rmse(π) = RMSE vị trí trên pha ổn định của các episode thành công. Luôn báo cáo kèm success.
- **Tỉ lệ chuyển:**
  - ρ_ij = J_j^succ(π_i) / J_j^succ(π_j);
  - κ_ij = J_j^rmse(π_i) / J_j^rmse(π_j).
- **Thống kê** (Agarwal et al. 2021, rliable):
  - đơn vị là lần train (seed);
  - IQM của điểm trung bình theo run;
  - CI 95% bằng stratified bootstrap, 10 000 mẫu;
  - so sánh cặp bằng bootstrap của hiệu;
  - hiệu chỉnh Holm–Bonferroni cho họ giả thuyết H1–H4.

#### M5. Ablation thành phần

**Mô hình.** Một mô hình cấu hình được M(c), với c ∈ {0,1}^K:
- c_k = 0: giá trị "kiểu pybullet" của thành phần k;
- c_k = 1: giá trị nhận dạng (L250 hoặc cf21B).
- Mô hình nền: first_principles của Crazyflow.
- K = 9 thành phần: khối lượng/quán tính, đường cong lực đẩy, k_M, rotor lên, rotor xuống, mô-men phản lực, drag, damping, trễ lệnh. (G được kiểm riêng bằng một lần chạy.)

**Mức sụt của một policy cố định** (chỉ cần đánh giá, không train thêm):
- D(π, c) = J_{M(c_π)}(π) − J_{M(c)}(π), trong đó c_π là cấu hình π được train.
- Leave-one-in: δ_k = D(π₀, e_k), với π₀ train ở c = 0.
- Leave-one-out: δ_−k = D(π₁, 𝟙 − e_k), với π₁ train ở c = 1.
- Tương tác: δ_kl = D(π₀, e_k + e_l) − δ_k − δ_l, chỉ cho vài cặp.

**Lý do không dùng phân rã cộng hay Shapley.**
- Phân rã cộng giả định không có tương tác.
- Shapley đầy đủ cần 2⁹ = 512 cấu hình × số seed.
- LOI + LOO + vài cặp là đủ để xếp hạng.

**Hạn chế.** δ_k đo độ nhạy của policy đã train, không đo mức transfer tối ưu.

#### M6. Replay dữ liệu thật

**(a) Open-loop, theo giao thức IDSIA.**
- Với mỗi cửa sổ bắt đầu tại t trên split test (Melon):
  - x̂_t = x_t (gồm cả tốc độ rotor thật);
  - x̂_{t+1} = F_sim(x̂_t, u_t), với u là tốc độ rotor đo được, giữ bậc 0 từ 100 Hz lên tần số vật lý.
- Sai số: MAE_h = mean_t |x̂_{t+h} − x_{t+h}| cho vị trí, vận tốc, hướng (sai số geodesic) và ω, với h = 1…50.
- Cùng cửa sổ, cùng split như paper.

**(b) Closed-loop trên NanoBench.**
- Setpoint thật → controller (Mellinger port; PID firmware qua `cffirmware` nếu build được [Chưa biết]) → simulator.
- So quỹ đạo với Vicon:
  - RMSE thô;
  - RMSE sau căn trễ tối ưu τ* = argmin_τ RMSE(τ).
- Chỉ dùng các chuyến khớp với controller có sẵn. Thư mục `pid_mell_data` có file Mellinger; [Chưa biết] số chuyến cụ thể.

**Hạn chế.**
- Open-loop nhạy với sai số trạng thái đầu.
- Closed-loop lẫn cả sai lệch giữa gain controller dùng ở sim và gain thật trên drone.

#### M7. Domain randomization hiệu chuẩn

- **DR hiệu chuẩn.** θ_k ~ U[θ_k^min, θ_k^max], với dải lấy từ khoảng giá trị đo được giữa các simulator và 2 bộ tham số thật [Đo]:
  - khối lượng 27–45 g;
  - t63 của rotor 0–136 ms;
  - k_M/k_F 0,00735–0,0251 m;
  - damping 0–0,077/s;
  - sụt áp pin lấy từ NanoBench nhóm C.
- **DR đều (so sánh).** θ_k ~ θ_k^nom · U[1 − r, 1 + r], với cùng r = 0,3 cho mọi k (lựa chọn thiết kế, không lấy từ paper).
- **Multi-sim** (kiểu PolySim): kernel là hỗn hợp T(·|s, a) = Σ_i w_i T_i(·|s, a) trên các simulator train, w_i = 1/n.
- **Đánh giá:** leave-one-sim-out.
  - DR được train trên 2 simulator không bị để ngoài.
  - Tham số được đổi mỗi episode qua `adapter.configure`.
  - Với pybullet/MuJoCo, trễ rotor và trễ lệnh được hiện thực ở tầng adapter (lọc bậc nhất trên lệnh RPM).
- **Chống rò rỉ:** khi để ngoài simulator S_h, dải DR hiệu chuẩn được **tính lại, không dùng tham số của S_h**.

#### M8 (stretch). Mô hình hybrid

- ẋ = f_fp(x, u; θ_id) + g_φ(x, u, V_bat).
- g_φ là MLP, train trên split train của IDSIA với loss nhiều bước (như phys+res của IDSIA).
- Đánh giá bằng giao thức M6(a).

### 6.2 Method Selection Matrix

| Quyết định | Phương án | Chọn | Lý do |
|---|---|---|---|
| Thuật toán RL | PPO / SAC / TD3 | **PPO** | Chuẩn trong RL quadrotor; on-policy ổn định với VecEnv; giảm biến số |
| Kiểu action | RPM / CTBR / attitude / velocity | **RPM + CTBR** | Phủ hai đầu độ nhạy (Kaufmann 2022). Attitude bị bỏ vì chồng lên CTBR |
| Controller cổ điển | DSLPID / Mellinger / PID firmware | **Mellinger port** (PID firmware nếu `cffirmware` build được) | Chỉ Mellinger có bản đã kiểm với firmware; DSLPID khác gain giữa 2 repo [Đo] |
| Phân rã gap | Phân rã cộng / LOI + LOO / Shapley | **LOI + LOO + cặp** | Phân rã cộng sai khi có tương tác; Shapley quá tốn |
| So với dữ liệu thật | Open-loop / closed-loop / tự fit sysid | **Cả open-loop và closed-loop** | Tách lỗi mô hình khỏi lỗi controller |
| Thống kê | mean ± std / t-test / IQM + bootstrap | **IQM + stratified bootstrap** | Ít seed; rliable là chuẩn |
| DR | Không / đều / hiệu chuẩn / ADR / multi-sim | **Hiệu chuẩn vs đều vs multi-sim vs không** | ADR tốn compute và lệch câu hỏi |
| Môi trường Python | Một env chung / env riêng | **Riêng** (mặc định); thử một env Python 3.12 chung cho multi-sim | Tránh xung đột phiên bản; multi-sim cần chung tiến trình |

### 6.3 Phân loại: có sẵn / sửa / cải tiến / mới

| Loại | Thành phần | Cơ sở |
|---|---|---|
| **Existing**, dùng nguyên | PPO (SB3); first_principles của Crazyflow; giao thức + baseline IDSIA; rliable; khái niệm DR | Paper/repo tương ứng |
| **Modified** | Mellinger port sang numpy (có test parity); obs/reward kiểu SimpleFlight cho 3 simulator; giao thức IDSIA áp dụng cho **simulator** thay vì mô hình học; split NanoBench đã dedupe; Crazyflow bọc thành SB3 VecEnv | Thay đổi có kiểm chứng |
| **Proposed improvements** | Adapter chuẩn + bộ test quy ước; giao thức native/matched có audit quy ước; ablation nối với sai số replay; dải DR lấy từ gap đo được | Thiết kế của project |
| **Ứng viên novel**, chưa đủ bằng chứng | (a) Ma trận chuyển RL giữa các simulator quadrotor mở, với giao diện đã kiểm chứng. (b) Kiểm tra gap sim-to-sim theo thành phần có báo trước sai số trên dữ liệu thật công khai không | Chưa tìm thấy công trình trùng, nhưng **chưa làm systematic review**. Không viết "first" cho đến khi Milestone 8 hoàn tất tìm kiếm |

---

## 7. System Architecture

*(Phase 5)*

### 7.1 System Architecture Diagram

```mermaid
flowchart TB
  subgraph TP[third_party, khóa commit]
    PYB[gym-pybullet-drones]
    MJ[MuJoCo-Drones-Gym]
    CF[Crazyflow]
    NB[(NanoBench CSV)]
    ID[(IDSIA CSV/parquet + checkpoint)]
  end
  subgraph CORE[xsim_core, numpy thuần]
    CONV[conventions + DroneParams]
    CTRL[controllers: Mellinger, rate PID, mixer]
    TASK[tasks: obs, reward, termination]
    PIO[policy_io .npz]
    MET[metrics + stats]
  end
  subgraph AD[adapters]
    APYB[pyb.py]
    AMJ[mj.py]
    ACF[cf.py]
  end
  PYB --> APYB
  MJ --> AMJ
  CF --> ACF
  CONV --> AD
  AD --> ENV[xsim_gym env 100 Hz]
  CTRL --> ENV
  TASK --> ENV
  ENV --> TR[train: SB3 PPO, DR wrapper]
  TR --> PIO
  PIO --> EV[eval: ma trận chéo, nhiễu]
  AD --> EV
  NB --> DATA[data loaders + làm sạch + manifest]
  ID --> DATA
  DATA --> RP[replay open/closed-loop]
  AD --> RP
  CTRL --> RP
  EV --> MET
  RP --> MET
  AB[ablation runner] --> EV
  AB --> RP
  MET --> OUT[bảng / hình / summary.json]
```

### 7.2 Mô tả từng module

| Module | Mục tiêu | Input | Xử lý | Output | Thuật toán | Phụ thuộc | Điểm dễ hỏng |
|---|---|---|---|---|---|---|---|
| M0 `clone_third_party.sh` | Lấy code đúng phiên bản | Danh sách repo + commit | `git clone`, `checkout`, tải LFS qua media URL | Thư mục `third_party/` | — | git | Repo bị xóa hoặc đổi tên → giữ bản sao riêng |
| M1 `conventions`, `params` | Một quy ước duy nhất | Tham số từ URDF / dict / TOML | Đọc, đổi đơn vị, kiểm miền giá trị | `DroneParams`, hàm đổi quaternion/ω | Đổi hệ quay | numpy | Nhầm đơn vị (RPM vs rad/s; eRPM = 6 cặp cực × RPM [Đo]) |
| M2 `adapters/*` | Truy cập simulator qua một interface | DroneParams, variant, u | `configure`, `reset`, `step_rotor`; hoán vị motor; vá dấu yaw | Trạng thái chuẩn s | Theo engine | M1 + simulator | Sai quy ước; tham số runtime không thực sự được áp dụng (vd mass trong URDF) |
| M3 `controllers` | Controller dùng chung | s, tham chiếu | Mellinger; rate PID; mixer + clip | u (RPM) | Mellinger 2011; PID | M1 | Bão hòa motor; gain không hợp drone nặng |
| M4 `xsim_gym` | Môi trường RL chung | Adapter, task, kiểu action | Ghép obs, tính reward, kết thúc episode, sinh điều kiện đầu | Gymnasium API | — | M2, M3 | Reward hacking; lệch tần số |
| M5 `train` | Train PPO công bằng | Config YAML, seed | SB3 PPO; VecNormalize; DR wrapper; `CrazyflowSB3VecEnv` | Checkpoint SB3 + log | PPO | torch, SB3, M4 | Hết giờ phiên Kaggle → bắt buộc resume được |
| M6 `policy_io` | Đưa policy qua lại giữa môi trường | Checkpoint SB3 + thống kê VecNormalize | Trích trọng số actor; lưu `.npz`; forward numpy | Policy di động | MLP | numpy | Quên thống kê chuẩn hóa → sai lệch giả |
| M7 `eval` | Đánh giá chéo | `.npz`, adapter, tập điều kiện đầu | Chạy 50 episode, deterministic; bộ nhiễu | Rollout parquet + chỉ số | — | M2, M4, M6 | Seed điều kiện đầu khác nhau giữa simulator |
| M8 `data` | Dữ liệu sạch | CSV/parquet thô | Dedupe (hash), cờ chất lượng, đổi đơn vị (radian), resample, chia split | Manifest + parquet sạch | — | pandas | Leakage; lệch đồng bộ thời gian |
| M9 `replay` | So simulator với thật | Dữ liệu sạch, adapter, controller | Open-loop theo cửa sổ; closed-loop + căn trễ | MAE_h, RMSE | Giao thức IDSIA | M2, M3, M8 | Không reset được trạng thái rotor; tần số không khớp |
| M10 `ablation` | Gán gap cho thành phần | Mô hình cấu hình được, policy π₀/π₁ | Lặp qua LOI / LOO / cặp | δ_k, ε_k | M5 | M2(cf), M7, M9 | Thành phần không độc lập (vd khối lượng và đường cong lực đẩy) |
| M11 `stats/report` | Thống kê + trình bày | Bảng chỉ số | IQM, bootstrap, Holm; vẽ hình | Hình/bảng, `summary.json` | rliable | M7, M9, M10 | Chọn đơn vị thống kê sai |
| M12 `tests` | Cổng G1 | Adapter, controller | Test tự động (mục 9.4) | Pass/fail | — | M1–M3 | Ngưỡng quá lỏng |

### 7.3 Data Flow Diagram

```mermaid
flowchart LR
  RAW1[(IDSIA CSV)] --> CLEAN[M8 làm sạch + split] --> REPLAY[M9 replay]
  RAW2[(NanoBench CSV)] --> CLEAN
  CFG[config YAML + seed] --> TRAIN[M5 train trên S_i] --> CKPT[checkpoint] --> EXP[M6 export .npz]
  EXP --> EVAL[M7 eval trên S_j] --> ROLL[(rollout parquet)] --> STATS[M11]
  REPLAY --> ERR[(MAE_h, RMSE)] --> STATS
  ABL[M10] --> EVAL
  ABL --> REPLAY
  STATS --> FIG[(hình, bảng, summary.json)]
```

### 7.4 Module Dependency Map

```
M0 → M1 → M2 → {M3, M4} → M5 → M6 → M7 → M11
                      M8 → M9 ──────────────↗
              M2 + M7 + M9 → M10 ───────────↗
              M1 + M2 + M3 → M12 (cổng G1, chặn M5)
```

**Không thêm module không cần thiết:**
- không dùng database, dịch vụ web hay hệ thống tracking nặng;
- log bằng file (CSV/JSON/parquet) trong Kaggle Dataset có version.

---

## 8. End-to-End Pipeline

| Bước | Tên | Input | Thao tác | Output / artifact | Cổng |
|---|---|---|---|---|---|
| 1 | Raw input | 5 repo, 2 dataset | — | — | — |
| 2 | Data acquisition | URL + commit | M0 clone; tải LFS | `third_party/`, `data/raw/` | Kiểm hash file |
| 3 | Preprocessing | CSV/parquet thô | M8: dedupe, cờ hỏng, radian, đồng bộ, split | `manifest_nanobench.csv` (76 chuyến), `idsia_{train,test}.parquet` | Số mẫu khớp [Đo]: test 19 497 |
| 4 | Xác minh adapter | Adapter + controller | M12 | Báo cáo test | **G1** |
| 5 | Baseline không học | Mellinger, dữ liệu sạch | M7 (controller qua 3 simulator), M9 (replay) | Bảng B2, B3, B4; E3, E4 | **G2** |
| 6 | Model architecture | — | MLP 2×64 cho actor/critic (mặc định SB3) | — | — |
| 7 | Training | Config + seed | M5 trên từng S_i | Checkpoint, learning curve | — |
| 8 | Validation | Checkpoint | Đánh giá trên **S_i nguồn** với tập điều kiện đầu validation | Ngưỡng success | **G3** |
| 9 | Inference / export | Checkpoint | M6 | `.npz` | Test export: cùng kết quả trên S_i |
| 10 | Evaluation | `.npz` × 3 simulator | M7 + bộ nhiễu | Rollout + chỉ số | — |
| 11 | Ablation & DR | π₀, π₁, chiến lược DR | M10; M5 với DR | δ_k, ε_k, bảng leave-one-sim-out | — |
| 12 | Final output | Tất cả chỉ số | M11 | Hình 1–4, bảng 1–4, `summary.json`, bản nháp paper | — |

---

## 9. Experimental Design

*(Phase 6)*

### 9.1 Experimental objectives

1. Xác minh hạ tầng: E0.
2. Đo gap của controller cổ điển và gap so với dữ liệu thật: B2–B4, E3, E4.
3. Đo ma trận chuyển RL: E1, E2.
4. Gán gap cho thành phần, nối với dữ liệu thật: E5, E6.
5. Kiểm cải tiến: E9.
6. Kiểm độ vững của kết luận: E7, E8, E10, E11.

### 9.2 Experimental scenarios

| Kịch bản | Mô tả |
|---|---|
| T1 hover | Mục tiêu (0, 0, 1) m. Điều kiện đầu: vị trí trong hộp ±0,5 m, vận tốc ±0,2 m/s, nghiêng ±10°. Episode 10 s |
| T2 figure-8 | Lemniscate, biên độ 1 m [lựa chọn thiết kế]. Train ở chu kỳ 8 s; đánh giá ở cả 8 s và 5 s (mức nhanh chỉ dùng để đánh giá). Episode 2 chu kỳ |
| Nhiễu (chỉ đánh giá) | Đẩy xung 0,02–0,05 N·s; gió hằng 0–1 m/s; khối lượng ±20%; trễ lệnh 0–60 ms (quét kiểu Kaufmann 2022) |
| Quỹ đạo lạ | Vòng tròn r = 1 m, 0,5 m/s (giống thông số đã dùng ở nb03) |

### 9.3 Biến số

| Loại | Biến |
|---|---|
| Độc lập | Simulator train; simulator test; task; kiểu action; chế độ native/matched; thành phần c_k; bộ tham số (L250/cf21B); chiến lược DR |
| Phụ thuộc | Success, crash, RMSE, độ mượt, ρ, κ; MAE_h; RMSE closed-loop; δ_k; ε_k |
| Kiểm soát | Thuật toán và hyperparameter PPO; ngân sách bước; seed; kiến trúc mạng; obs/reward/kết thúc episode; tần số (1000/500/100 Hz); tập điều kiện đầu; gain controller; adapter; commit các repo |

### 9.4 Training configuration

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Policy | MLP 2×64 tanh (actor + critic tách riêng) | Mặc định SB3 |
| learning rate | 3e-4 | Mặc định SB3; doc methodology |
| n_envs × n_steps | 8 × 256 = 2048 mỗi rollout | Giữ bằng nhau ở mọi simulator |
| batch, epochs | 64, 10 | Mặc định SB3 |
| γ, λ, clip | 0,99; 0,95; 0,2 | Mặc định SB3 |
| Chuẩn hóa | VecNormalize cho obs (thống kê được export) | — |
| Ngân sách | Hover 2M bước, figure-8 5M bước | [Ước], chốt sau pilot |
| Seed | 0–4 (5 seed); 10 nếu đủ compute | rliable khuyến nghị CI |
| Checkpoint | Mỗi 100k bước; resume được | Giới hạn 12 giờ/phiên Kaggle |

**Validation strategy**
- Mỗi 100k bước, đánh giá trên **simulator nguồn** với 20 điều kiện đầu validation, chỉ để theo dõi.
- Model cuối là **checkpoint cuối cùng**. Không chọn checkpoint theo simulator đích, để tránh leakage.

**Test protocol**
- 50 điều kiện đầu test cố định (seed list khác tập validation), giống nhau cho mọi simulator.
- Action deterministic (mean). Không nhiễu, trừ E8.

**Cổng kiểm tra**

| Cổng | Điều kiện qua |
|---|---|
| **G1** | (1) Bảng dấu lực/mô-men khi step từng motor giống nhau ở 3 adapter. (2) RPM hover lệch ≤ 0,5% so với √(mg / 4k_F). (3) DYN(pyb) vs DYN(mj), cùng G, tắt damping và fluid: lệch vị trí < 1 mm sau 2 s. (4) Mellinger numpy vs Crazyflow: sai khác < 1e-6 trên 10 000 trạng thái. (5) Quay quanh trục đã biết → cùng q và ω_B |
| **G2** | MAE vị trí ở h = 50 của Crazyflow cf21B (matched) không vượt quá 1,5 × MAE của Physics IDSIA (0,1269 m [Paper]) |
| **G3** | IQM success trên simulator nguồn ≥ 0,9 cho hover; ≥ 0,7 cho figure-8 [ngưỡng tự đặt, chốt trong preregistration] |

### 9.5 Evaluation metrics

| Metric | Định nghĩa |
|---|---|
| Success (T1) | Không crash; ‖e_p‖ < 0,1 m trong 2 s cuối |
| Success (T2) | Không crash; sai số bám trung bình < 0,2 m |
| Crash | z < 0,05 m, nghiêng > 80° hoặc ‖e_p‖ > 2 m |
| RMSE | Hover: t ∈ [5, 10] s. Figure-8: chu kỳ thứ 2 |
| Độ mượt | S = mean ‖a_t − a_{t−1}‖ |
| ρ, κ | Như M4 |
| Replay | MAE_h (vị trí m, vận tốc m/s, geodesic rad, ω rad/s) với h = 1, 10, 50; RMSE closed-loop thô và sau căn trễ |

### 9.6 Statistical analysis

- Đơn vị thống kê: run (seed).
- Chỉ số tổng hợp: IQM; CI 95% bằng stratified bootstrap (10 000 mẫu).
- So cặp: bootstrap của hiệu.
- Họ H1–H4: Holm–Bonferroni.
- Spearman ρ (H2b) với khoảng 9 điểm: báo cáo mô tả kèm CI bootstrap, không dùng p-value làm kết luận chính.
- **Preregistration:** `experiments/preregistration.md` được commit trước khi chạy E1. File ghi ngưỡng, metric, cách loại outlier.

### 9.7 Danh mục thực nghiệm

**Baseline Experiments**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| B1 | RQ1a | Tái hiện cách dùng "out-of-the-box" | HoverAviary gốc của pybullet và MuJoCo, DSLPID gốc, PPO theo `learn.py` | Train trên env gốc, chạy thẳng sang env kia (không adapter) | Success, RMSE | Chuyển kém, một phần do giao diện (obs 72 vs 12, 30 vs 48 Hz) [Đo: khác giao diện] | Có số để so với E1 |
| B2 | RQ1b, RQ2b | Gap của controller cổ điển | Mellinger port × 3 adapter; hover, figure-8, circle | Cùng tham chiếu, cùng điều kiện đầu | RMSE, trễ | Cặp pyb↔mj gần nhau sau chuẩn hóa | Qua G1 thì mới chạy |
| B3 | RQ2b, RQ3 | Baseline system ID | Naive / Physics / Residual / Phys+Res / LSTM của IDSIA: số [Paper] + chạy lại checkpoint [Đo sau] | Giao thức IDSIA | MAE_h | Tái lập trong ±2% (naive đã lệch ≤ 1,1% [Đo]) | Có bảng tái lập |
| B4 | RQ2b | Hiệu năng thật làm mốc | PID/Mellinger thật của NanoBench | Tính trực tiếp từ log | RMSE tracking thô và sau căn trễ | Thô 371 mm → 124 mm sau căn trễ [Đo] | Có mốc |

**Proposed Method Experiments**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| E0 | Hạ tầng | Xác minh adapter | Test M12 | CI chạy mỗi commit | Pass/fail | Pass | G1 |
| E1 | RQ1a | Ma trận chuyển | 3 simulator × {T1, T2} × {A1, A2} × 5 seed = **60 run**, chế độ native (tham số riêng của từng simulator, quy ước đã chuẩn hóa) | Train → export → eval 50 episode trên 3 simulator | ρ, κ, success, RMSE | H1a, H1b | Heatmap đủ ô kèm CI |
| E2 | RQ1b | Engine vs mô hình | (a) "Native thô": bỏ hoán vị motor của MuJoCo. (b) "Matched": pyb và mj cùng tham số cf2x_L250, tắt damping/fluid, cùng G. T1 × {A1, A2} × 3 simulator × 5 seed = **30 run** (matched); (a) chỉ đánh giá lại policy của E1 | Như E1 | Δ native thô / native / matched | H1c | Kết luận được CI có chồng nhau không |
| E3 | RQ2b | Replay open-loop | Split test IDSIA; mỗi simulator ở native và matched (cf21B); mỗi biến thể của E5 | Giao thức M6(a) | MAE_h | Crazyflow cf21B ≤ Physics IDSIA ở ω (vì Physics IDSIA đặt gia tốc góc = 0 [Paper]) | Bảng đầy đủ |
| E4 | RQ2b | Replay closed-loop | 76 chuyến NanoBench khớp controller; cf2x_L250 với khối lượng 40,85 g | Giao thức M6(b) | RMSE thô và sau căn trễ | Trễ chủ yếu do controller (sim khoảng 480 ms vs thật 540 ms [Đo nb03/nb01]) | Bảng theo nhóm quỹ đạo |

**Ablation Studies**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| E5 | RQ2a | Thành phần nào gây gap | first_principles; π₀, π₁ cho {L250, cf21B} × {A1, A2} × 5 seed = **40 run** (T1) | Đánh giá: 9 LOI + 9 LOO + khoảng 6 cặp | δ_k, δ_−k, δ_kl | H2a | Xếp hạng có CI |
| E6 | RQ2b | Nối gap với dữ liệu thật | δ_k từ E5; ε_k = thay đổi MAE (E3) và RMSE (E4) khi bật thành phần k | Tính Spearman | ρ(δ, ε) có CI | H2b | Báo cáo cả khi ρ ≈ 0 |

**Hyperparameter Experiments**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| E7 | RQ1a (độ vững) | Kết luận có phụ thuộc hyperparameter không | Crazyflow, T1, A1: {lr 1e-4, 3e-4, 1e-3} × {MLP 2×64, 2×256} (chọn 3 tổ hợp) × 3 seed = **9 run**; thêm policy 50 Hz vs 100 Hz | Eval chéo như E1 | ρ | Thứ hạng các ô ngoài đường chéo giữ nguyên | Kendall τ giữa các thứ hạng ≥ 0,6 [ngưỡng tự đặt] |

**Robustness Experiments**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| E8 | RQ1a, RQ4 | Độ bền trước nhiễu | Policy E1 và E9; bộ nhiễu mục 9.2 | Chỉ đánh giá | Success theo mức nhiễu | CTBR bền hơn RPM khi có trễ | Có đường cong độ bền kèm CI |

**Generalization Experiments**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| E9 | RQ4 | DR hiệu chuẩn | T1 × A2: {DR hiệu chuẩn, DR đều, multi-sim} × 3 lần để-ngoài × 5 seed = **45 run mới** (single-sim lấy từ E1) | Train trên 2 simulator hoặc trên mô hình randomized; test trên simulator để ngoài | IQM success, RMSE | H4 | So cặp có CI |
| E10 | RQ1a | Quỹ đạo chưa thấy | Policy T2 của E1 | Đánh giá trên vòng tròn | RMSE | Gap tăng so với figure-8 | Có số |

**Failure Case Analysis**

| Mã | RQ | Mục tiêu | Cấu hình | Quy trình | Metric | Kỳ vọng [GT] | Tiêu chí |
|---|---|---|---|---|---|---|---|
| E11 | Mọi RQ | Hiểu vì sao hỏng | Mọi episode crash ở E1/E2/E9 | Gắn nhãn tự động: bão hòa motor, phân kỳ attitude, mất độ cao, trôi ngang; vẽ một số trường hợp | Phân bố loại lỗi theo ô | Ô có Crazyflow chủ yếu mất độ cao / bão hòa (T/W 1,49 vs 2,25 [Đo]) | Có bảng phân loại |
| E12 (stretch) | RQ3 | Hybrid làm proxy | M8 trên IDSIA | Replay + đánh giá policy E1 trên hybrid (cần drone cf21B) | MAE_h; Kendall τ | H3 | Chỉ làm nếu Milestone 7 đúng hạn |

**Tổng số lần train** (kịch bản đề xuất):
- E1: 60; E2: 30; E5: 40; E7: 9; E9: 45.
- Tổng **184 run** [Ước].
- Mọi experiment còn lại chỉ cần đánh giá.

---

## 10. Preliminary Estimation & Feasibility

*(Phase 7)*

### 10.1 Giá trị đo được [Đo]

Đo trong sandbox, ngày 22/11/2026, Python 3.13, 2 vCPU, 7 GB RAM, chạy 1 tiến trình:

| Chế độ pybullet | Vật lý / điều khiển | Bước env/s | Bước vật lý/s | × thời gian thực |
|---|---|---|---|---|
| PYB | 1000 / 100 Hz | 5 577 | 55 765 | 55,8 |
| PYB | 1000 / 500 Hz | 18 780 | 37 560 | 37,6 |
| PYB | 240 / 48 Hz | 10 291 | 51 456 | 214,4 |
| DYN | 1000 / 100 Hz | 1 061 | 10 611 | 10,6 |
| DYN | 1000 / 500 Hz | 4 944 | 9 889 | 9,9 |

- **Cách đo:**
  - script `bench/pyb_throughput.py`;
  - `CtrlAviary` CF2X, lệnh RPM quanh hover;
  - không có PPO, không có overhead của adapter.
- **Quy đổi cho thiết kế của project:**
  - adapter gọi env ở 500 Hz, mỗi bước policy (100 Hz) gồm 5 bước env;
  - suy ra **3 756 bước policy/s** cho PYB và **989 bước policy/s** cho DYN.
  - Đây là số suy ra từ phép đo, không phải đo trực tiếp.

**Dung lượng [Đo]:**
- dữ liệu: NanoBench 278 MB, IDSIA 29 MB;
- repo: pybullet 134 MB, MuJoCo 256 MB, Crazyflow 67 MB, NanoBench 450 MB, IDSIA 1,4 GB (gồm cả nhánh dev).

**Không đo được trong sandbox [Chưa biết]:**
- throughput của MuJoCo-Drones-Gym và Crazyflow (không cài được do pip bị chặn);
- overhead của SB3 PPO;
- thời gian build pybullet trên Kaggle;
- bộ nhớ khi JAX compile.

### 10.2 Ước lượng [Ước]

| Hạng mục | Ước lượng | Giả định / cách tính |
|---|---|---|
| Lưu trữ policy | Khoảng 1 GB | MLP actor khoảng 7,8k tham số (obs ≤ 52 chiều) ≈ 31 KB. File SB3 (actor + critic + optimizer) khoảng 100 KB × khoảng 50 checkpoint/run × 184 run ≈ 0,9 GB. Chỉ giữ checkpoint cuối + mỗi 500k bước → < 200 MB |
| Lưu trữ rollout | 0,1–0,7 GB | E1: 60 policy × 3 simulator × 50 episode × 1000 bước = 9 triệu dòng × 20 cột float32 ≈ 720 MB. Chỉ lưu đầy đủ 5 episode/ô, còn lại lưu tóm tắt → < 100 MB |
| Tổng lưu trữ | < 5 GB | Vừa thư mục working 20 GB của Kaggle (nguồn thứ cấp) |
| RAM | < 8 GB mỗi phiên | pybullet chạy thoải mái trong 7 GB của sandbox [Đo]; 8 tiến trình env × khoảng 0,3–0,5 GB [Ước]; JAX [Chưa biết] |
| GPU VRAM | 0 | Thiết kế chỉ dùng CPU. GPU chỉ tùy chọn cho Crazyflow ở kịch bản tài nguyên cao |
| Thời gian một run hover 2M bước, phiên Kaggle 4 lõi | 10–35 phút | Phần sim: 2M / 3 756 ≈ 8,9 phút cho 1 tiến trình; 8 env trên 4 lõi → chia khoảng 3–3,5. Cập nhật PPO: 977 rollout × 320 minibatch × khoảng 1 ms ≈ 5 phút. Overhead Python/VecEnv [Chưa biết] → nhân 1–3 |
| Run figure-8 5M bước | 25–90 phút | × 2,5 |
| Đơn vị compute (kịch bản đề xuất) | 229 "đơn vị 2M bước" | 154 run hover + 30 run figure-8 × 2,5 |
| Tổng thời gian train | **Khoảng 40–135 giờ phiên** (phiên Kaggle 4 lõi) | 229 × 10–35 phút. Giả định MuJoCo và Crazyflow cùng bậc tốc độ với pybullet [Chưa biết] |
| Đánh giá | Khoảng 6 giờ phiên | E1: 9M bước policy ≈ 50 phút. E5: 40 policy × khoảng 24 biến thể × 50 × 1000 = 48M bước ≈ 4,4 giờ. Replay: nhỏ |
| Inference | < 1 ms mỗi bước | Forward MLP 2×64 bằng numpy [Ước] |
| Thời gian phát triển | 13 tuần × 2 người | Mục 13 |

### 10.3 Ba kịch bản cấu hình

| | Tối thiểu | **Đề xuất** | Tài nguyên cao |
|---|---|---|---|
| Phạm vi | T1; A1 + A2; 3 seed; E2 chỉ cho pyb↔mj; E5 chỉ cho L250 × A2; không làm E7/E9 | Như mục 9 | 10 seed; E2/E5 cho cả T2; E12; nhiều mức r cho DR; thêm SAC |
| Số run | Khoảng 30 | 184 | Khoảng 500 |
| Compute [Ước] | 5–18 giờ phiên | 40–135 giờ phiên | 120–400 giờ phiên, hoặc GPU cho Crazyflow |
| Trả lời được | RQ1a, RQ1b, RQ2a (một phần), RQ2b (open-loop) | RQ1–RQ2, RQ4 | Thêm RQ3, phân tích mạnh hơn |
| Đầu ra | Bài workshop | Bài hội nghị / tạp chí (ICUAS, IEEE Access, JIRS, Drones) | Bài tạp chí đầy đủ |
| Khi nào chọn | Milestone 1 cho thấy một simulator không chạy hoặc throughput < 500 bước/s | Mặc định | Có thêm compute |

### 10.4 Budget Estimation

- **Kaggle:** miễn phí.
  - Nguồn thứ cấp chỉ nêu quota tuần cho GPU/TPU (30 giờ GPU).
  - [Chưa biết] CPU có bị giới hạn theo tuần không, và được chạy bao nhiêu phiên song song. Kiểm trên tài khoản ở Milestone 1.
- **Wall-clock với kịch bản đề xuất:** 2 người × 2 phiên song song [Ước] → 10–34 giờ, rải trong tuần 5–11. Khả thi.
- **Cloud trả phí** (dự phòng): chi phí = số giờ phiên × giá máy 4 vCPU mỗi giờ. Giá **chưa tra** [Chưa biết]; không dùng con số bịa.

### 10.5 Development Timeline

| Tuần | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Milestone | M1 | M1–M2 | M3 | M3 → G1, G2 | M4 | M5 | M5 → G3 | M6 | M7 | M7 | M8 | M9 | M9 |

### 10.6 Nút thắt kỹ thuật

1. Cài MuJoCo-Drones-Gym và Crazyflow trên Kaggle chưa được kiểm chứng.
2. Bridge Crazyflow → SB3: chuyển numpy ↔ jax ở mỗi bước có thể làm chậm.
3. Multi-sim (E9) cần 2 simulator trong cùng một tiến trình.
   - Cần một env Python 3.12 chung.
   - pybullet đã build được cho 3.13 trong sandbox [Đo], nhưng chưa thử 3.12 trên Kaggle.
   - Dự phòng: VecEnv tự viết, nói chuyện với worker ở interpreter khác qua socket.
4. Replay closed-loop với PID firmware cần `cffirmware` [Chưa biết khả năng build].
5. Reset trạng thái rotor trong pybullet/MuJoCo: hiện thực động học rotor ở tầng adapter.

### 10.7 Feasibility Assessment

| Phần | Mức khả thi | Lý do |
|---|---|---|
| Hạ tầng (O1) | Cao | Quy ước đã xác định từ code [Đo]; pybullet đã chạy [Đo] |
| Ma trận RL (O2) | Trung bình – cao | Phụ thuộc throughput của 2 simulator chưa đo |
| Ablation (O3) | Cao | Chủ yếu là đánh giá, chỉ 40 run train |
| Nối với dữ liệu thật (O4) | Cao cho open-loop; trung bình cho closed-loop | Open-loop không cần controller; closed-loop cần controller khớp với drone thật |
| DR (O5) | Trung bình | Multi-sim cần env chung |
| Tái lập (O6) | Cao | Commit khóa, artifact trên Kaggle Dataset |

### 10.8 Risk Register

| ID | Rủi ro | Xác suất | Tác động | Dấu hiệu | Đối sách | Người phụ trách |
|---|---|---|---|---|---|---|
| R1 | MuJoCo/Crazyflow không chạy trên Kaggle | TB | Cao | Lỗi cài đặt sau 3 ngày | Máy cá nhân hoặc Colab; kịch bản tối thiểu không có simulator đó | A |
| R2 | Throughput thấp | TB | Cao | < 500 bước policy/s | Giảm ngân sách; Crazyflow trên GPU; kịch bản tối thiểu | A |
| R3 | Lỗi adapter không bị phát hiện | TB | Cao | DYN parity không đạt | Cổng G1; partner review chéo | A + B |
| R4 | PPO không học được trên một simulator | TB | TB | G3 không đạt | Kiểm reward; tăng ngân sách; báo cáo trung thực | A |
| R5 | IDSIA không có license | Chắc chắn | TB | — | Email xin phép; chỉ dùng để đánh giá; không phát lại dữ liệu | B |
| R6 | Dữ liệu NanoBench lỗi | Chắc chắn | TB | — | Manifest + dedupe + cờ chất lượng | B |
| R7 | Không có PID firmware | TB | Thấp–TB | `cffirmware` không build được | Chỉ dùng chuyến bay Mellinger | B |
| R8 | Phát hiện công trình trùng | TB | Cao | Khi làm systematic search ở M8 | Định vị lại thành bài benchmark/tái lập; nhấn mạnh G4, G5 | A + B |
| R9 | Repo upstream thay đổi | Cao | Thấp | Commit mới | Khóa commit | A |
| R10 | Trễ tiến độ | TB | TB | Trượt cổng > 1 tuần | Chuyển sang kịch bản tối thiểu | A + B |
| R11 | Phiên Kaggle bị ngắt | TB | TB | Phiên dừng giữa chừng | Checkpoint + resume | A |
| R12 | Lực thống kê thấp ở H2b | Cao | Thấp | CI rộng | Báo cáo mô tả, không claim mạnh | B |
| R13 | Leakage khi train hybrid | TB | TB | Dùng split test để chọn model | Chỉ dùng split train/val; test cố định. ASIA cũng tự nêu rủi ro này | B |

---

## 11. Benchmark & Baseline Selection

*(Phase 8)*

| Nhóm | Baseline | Tham chiếu | Phương pháp | Dataset | Metric | Kết quả công bố | Code | Tái lập | Vì sao phù hợp |
|---|---|---|---|---|---|---|---|---|---|
| Traditional (control) | Mellinger | Mellinger & Kumar 2011; bản Crazyflow | Controller hình học | — (sim) và NanoBench (Mellinger) | RMSE, trễ | Không có số cho setting này | Crazyflow (fuzz-test với firmware) [Đo] | Cao | Controller dùng chung; đo gap không học (B2) |
| Traditional (control) | DSLPID | Panerati et al. 2021 | PID | Sim | RMSE | [Đo nb03] vòng tròn r = 1 m: RMSE 246 mm, trễ 479 ms | Có | Cao | Dòng "out-of-the-box" (B1) |
| Traditional (thật) | PID firmware trên drone thật | NanoBench | PID | NanoBench | RMSE tracking | [Đo] 371 mm thô, 124 mm sau căn trễ | Dữ liệu | Cao | Mốc thực tế (B4) |
| Traditional (sysid) | Naive, Physics | IDSIA 2026 | Hằng số; mô hình vật lý (gia tốc góc = 0) | IDSIA | MAE_h | h = 50, vị trí: naive 0,6797 m; physics 0,1269 m [Paper]. Naive tái lập lệch ≤ 1,1% [Đo] | Có + checkpoint | Cao | Thước đo cho replay open-loop (B3) |
| Classical ML | Fit k_F bằng bình phương tối thiểu | IDSIA (notebook thrust/drag) | Hồi quy | IDSIA | Sai số tham số | k_F 3,718e-8 [Đo] vs 3,72e-8 [Paper] | Có | Cao | Nguồn tham số. Không thêm regressor ML cổ điển nào khác, vì benchmark IDSIA đã có baseline DL |
| Deep Learning | Residual, Phys+Res, LSTM | IDSIA 2026 | MLP residual; hybrid; LSTM | IDSIA | MAE_h | h = 50, vị trí: residual 0,1712; phys+res 0,1119; LSTM 0,2572 m [Paper] | `.pt` + ONNX [Đo] | Cao (có checkpoint) | Đặt simulator cạnh mô hình học (E3) |
| Deep Learning | BC-MLP, BC-LSTM, dynamics MLP | NanoBench task 2 | Behavior cloning | NanoBench | — | Bảng trong repo sinh từ phiên bản dữ liệu khác [Đo] | `.pt` [Đo] | Thấp | **Không** dùng số của họ để so; chỉ tham khảo |
| SOTA (độ trung thực sim) | Crazyflow | Schuck et al. 2026 | Mô hình nhận dạng + JAX | Dữ liệu riêng | RMS sai số vị trí sim vs thật | Giảm ≥ 46,0% so với GPD, L2F, CrazySim; đến 61,2% so với GPD [Paper] | Simulator có; dữ liệu không | Thấp cho số liệu | Chỉ so định tính. Mình đo lại trên dữ liệu công khai |
| SOTA (thiết kế RL) | SimpleFlight | Chen et al. 2024/2025 | PPO + 5 yếu tố thiết kế | Crazyflie thật | Sai số tracking | Giảm > 50% so với baseline RL [Paper] | Có (OmniDrones / Isaac) | Thấp trên Kaggle | Mượn thiết kế obs/reward |
| SOTA (multi-sim) | PolySim | Lei et al. 2025 | Hỗn hợp nhiều simulator | Humanoid | Success, sai số | Trên MuJoCo: success +52,8% so với baseline IsaacSim [Paper] | github.com/EmboMaster/PolySim | Thấp (khác platform) | Tự hiện thực ý tưởng multi-sim làm baseline ở E9 |
| SOTA (kiểu action) | CTBR vs SRT | Kaufmann et al. 2022 | PPO | Sim + drone thật | Sai số tracking, crash | CTBR bền hơn khi chuyển [Paper, định tính] | Không dùng | — | Cơ sở cho H1b |
| Proposed | Chuẩn hóa + DR hiệu chuẩn | Project này | M1–M7 | 3 simulator + IDSIA + NanoBench | Mục 9.5 | — | Sẽ công bố | — | — |

### Giao thức đánh giá thống nhất

1. Cùng commit, cùng adapter, cùng tần số.
2. Cùng tập 50 điều kiện đầu test; action deterministic.
3. Cùng hyperparameter PPO và ngân sách. Chọn checkpoint cuối, không chọn theo simulator đích.
4. Replay open-loop dùng đúng split và cửa sổ của IDSIA. Closed-loop dùng manifest 76 chuyến và cùng cách căn trễ.
5. Thống kê theo mục 9.6.
6. **Không đặt số [Paper] và số [Đo] vào cùng một cột** khi điều kiện khác nhau. Nếu đặt cạnh nhau thì ghi rõ nguồn.

---

## 12. Comparison with Existing Research

*(Phase 9)*

| Tiêu chí | Mohammed & Valdenegro-Toro 2020 | Kaufmann et al. 2022 | Crazyflow 2026 | PolySim 2025 | IDSIA 2026 | **Project này** |
|---|---|---|---|---|---|---|
| Problem | RL có tổng quát hóa qua engine không | Kiểu action nào bền khi chuyển | Simulator chính xác, nhanh, khả vi | Giảm bias của một simulator | Benchmark system ID cho nano-drone | Cái gì làm hỏng chuyển RL giữa các simulator quadrotor, và có khớp với sai số thật không |
| Dataset | Task Gym, không có dữ liệu thật | Sim + bay thật (riêng) | Bay thật (không công bố) | Humanoid sim + G1 thật | 15 chuyến công khai | 3 simulator + IDSIA + NanoBench (công khai) |
| Methodology | Train một engine, test nhiều engine | PPO 3 kiểu action, quét trễ | Nhận dạng tham số; so RMS | Train hỗn hợp nhiều simulator | So các mô hình học | Adapter chuẩn; ma trận 3×3; native/matched; ablation; replay; DR hiệu chuẩn |
| Architecture | Môi trường gốc của từng engine | Một simulator tự viết | JAX functional | Router API giữa các simulator | Mô hình PyTorch | Adapter + core numpy + env riêng cho từng simulator |
| Pipeline | Train → test chéo | Train → test sim/thật | Sysid → so sim-to-real | Train song song → zero-shot | Train → MAE_h | Mục 8 (12 bước, 3 cổng) |
| Metrics | Return | Sai số tracking, crash | RMS sai số vị trí | Success, sai số tracking | MAE_h | Success, RMSE, ρ, κ, MAE_h, δ_k, Spearman |
| Results | Đa số không chuyển được; train trên PyBullet không chuyển được [Paper] | CTBR bền hơn [Paper] | Giảm gap ≥ 46% [Paper] | +52,8% success trên MuJoCo [Paper] | Phys+Res tốt nhất cho vị trí dài hạn [Paper] | **Chưa có** |
| Limitations | Không chuẩn hóa giao diện; nhạy seed | Một simulator; drone agile | Dữ liệu riêng; không có RL chéo | Humanoid; code chỉ được công bố từ bản arXiv v3 | Yaw khó; physics bỏ gia tốc góc | Không bay thật; 3 simulator; 1 thuật toán |
| Research gap | Quadrotor + chuẩn hóa | Chéo simulator mở | Dữ liệu công khai, RL, MuJoCo | Quadrotor + phân rã thành phần | Dùng để chấm simulator | G1–G5 (mục 3.2) |

*Lưu ý: không so trực tiếp các con số giữa các cột, vì điều kiện thực nghiệm không tương đương.*

**Kế thừa:**
- thiết kế ma trận train × test (Mohammed);
- biến kiểu action (Kaufmann);
- tham số và controller đã kiểm (Crazyflow);
- ý tưởng hỗn hợp simulator (PolySim);
- giao thức và baseline (IDSIA);
- dữ liệu closed-loop (NanoBench);
- thiết kế obs/reward (SimpleFlight);
- thống kê (rliable).

**Cải tiến:**
- chuẩn hóa giao diện có test (sửa điểm yếu của Mohammed);
- dùng dữ liệu công khai thay dữ liệu riêng (so với Crazyflow);
- làm sạch NanoBench và phát hiện leakage trong split của họ.

**Thay đổi:**
- dùng giao thức IDSIA để chấm **simulator** thay vì mô hình học;
- ablation dạng LOI/LOO thay cho phân rã cộng native − matched (bỏ cách cũ trong doc methodology).

**Chưa được kiểm chứng trong các nghiên cứu đã khảo sát:**
- ma trận chuyển RL giữa gym-pybullet-drones, MuJoCo-Drones-Gym và Crazyflow;
- quan hệ giữa gap theo thành phần và sai số trên dữ liệu thật;
- DR với dải lấy từ gap đo được giữa các simulator quadrotor.

---

## 13. Implementation Roadmap

*(Phase 10)*

### Milestone 1: Environment Setup (tuần 1)

- **Tasks:**
  - notebook Kaggle cho từng simulator;
  - build wheel pybullet một lần, lưu thành Kaggle Dataset;
  - venv Python 3.12 bằng `uv` cho Crazyflow;
  - cài và chạy notebook 04 (MuJoCo) và 05 (Crazyflow);
  - đo throughput 3 simulator ở 1000/500/100 Hz;
  - thử một env Python 3.12 chung cho cả 3 simulator;
  - kiểm giới hạn CPU và số phiên song song của Kaggle.
- **Dependencies:** không có.
- **Deliverables:** `summary.json` của nb04/nb05; bảng throughput; quyết định chọn kịch bản.
- **Completion criteria:** 3 simulator chạy trên Kaggle **và** throughput đã đo.
- **Risks:** R1, R2.

### Milestone 2: Dataset Acquisition & Preprocessing (tuần 1–2)

- **Tasks:**
  - loader IDSIA (main + dev) và NanoBench;
  - dedupe bằng hash; cờ chất lượng; đổi đơn vị;
  - manifest 76 chuyến; split đã dedupe;
  - tái lập số mẫu của IDSIA;
  - email nhóm IDSIA (license, Jz/k_M, nhánh dev).
- **Dependencies:** không có.
- **Deliverables:** `manifest_nanobench.csv`; parquet sạch; báo cáo chất lượng dữ liệu.
- **Completion criteria:** test IDSIA đúng 19 497 mẫu; manifest đúng 76 chuyến; không còn file trùng giữa các split.
- **Risks:** R5, R6.

### Milestone 3: Baseline Implementation (tuần 2–4)

- **Tasks:**
  - `conventions.py`, `DroneParams`, 3 adapter;
  - bộ test G1;
  - port Mellinger + test parity;
  - B1, B2;
  - harness replay open-loop (E3) và closed-loop (E4);
  - B3 (chạy lại checkpoint IDSIA), B4.
- **Dependencies:** M1, M2.
- **Deliverables:** test pass; bảng B1–B4; E3/E4 bản đầu.
- **Completion criteria:** **qua G1 và G2**.
- **Risks:** R3, R7.

### Milestone 4: Proposed Method Implementation (tuần 4–5)

- **Tasks:**
  - `xsim_gym` (T1/T2, A1/A2, reward);
  - rate controller;
  - `policy_io`;
  - `CrazyflowSB3VecEnv`;
  - DR wrapper; multi-sim VecEnv;
  - viết và commit `preregistration.md`.
- **Dependencies:** M3.
- **Deliverables:** env chạy trên 3 simulator; pilot hover 2 seed/simulator; test export.
- **Completion criteria:**
  - pilot học được trên cả 3 simulator;
  - eval sau export khớp eval trong SB3 (sai khác < 1e-6 trên action);
  - preregistration đã commit.
- **Risks:** R4.

### Milestone 5: Training & Validation (tuần 5–7)

- **Tasks:** train E1 (60 run) và E2 (30 run); validation trên simulator nguồn.
- **Dependencies:** M4.
- **Deliverables:** checkpoint + learning curve.
- **Completion criteria:** **qua G3**; mọi run có checkpoint cuối.
- **Risks:** R2, R4, R11.

### Milestone 6: Experimental Evaluation (tuần 6–8)

- **Tasks:** đánh giá chéo E1/E2; E10; chạy E3/E4 đầy đủ.
- **Dependencies:** M5 (chạy chồng theo từng batch đã train xong).
- **Deliverables:** heatmap; bảng replay.
- **Completion criteria:** đủ ô kèm CI.
- **Risks:** R3 (phát hiện muộn).

### Milestone 7: Ablation & Robustness Studies (tuần 8–10)

- **Tasks:** E5 (40 run + đánh giá), E6, E7, E8, E9; E12 nếu kịp.
- **Dependencies:** M6.
- **Deliverables:** bảng δ_k / ε_k; đường cong độ bền; bảng leave-one-sim-out.
- **Completion criteria:** có CI cho mọi số cần cho H2a, H2b, H4.
- **Risks:** R2, R10, R13.

### Milestone 8: Result Analysis (tuần 10–11)

- **Tasks:**
  - quyết định H1–H4 theo preregistration;
  - E11 (phân tích lỗi);
  - **systematic literature search** để kiểm claim novelty.
- **Dependencies:** M6, M7.
- **Deliverables:** bản phân tích; bảng giả thuyết (chấp nhận / bác bỏ); ghi chú novelty có nguồn.
- **Completion criteria:** mọi H có quyết định; mọi claim novelty có bằng chứng tìm kiếm.
- **Risks:** R8, R12.

### Milestone 9: Documentation & Research Report (tuần 12–13)

- **Tasks:**
  - viết paper;
  - phát hành code + test + manifest + config;
  - partner tái lập từ notebook Kaggle sạch.
- **Dependencies:** M8.
- **Deliverables:** bản thảo; repo công khai; artifact.
- **Completion criteria:** partner tái lập được 1 ô của ma trận và 1 bảng replay, sai khác nằm trong CI.
- **Risks:** R5 (phần dữ liệu không phát lại được: chỉ phát hành script tải).

**Không sang milestone sau khi chưa đạt completion criteria.** Nếu trượt quá 1 tuần, chuyển sang kịch bản tối thiểu (mục 10.3).

---

## 14. Expected Results

*(Phase 11)*

### 14.1 Kết quả thực nghiệm thực tế

**Chưa có.** Chưa chạy lần train RL nào theo thiết kế này.

### 14.2 Bằng chứng sơ bộ đã đo

Đây là [Đo], **không phải** câu trả lời cho RQ:

| Phát hiện | Nguồn |
|---|---|
| Motor của MuJoCo là ảnh gương của pybullet; quaternion và hệ của ω khác nhau; G 9,8 vs 9,81 | Đọc code ở commit khóa |
| k_M/k_F của pybullet = 3,42 × giá trị nhận dạng | So tham số với Crazyflow |
| Damping ngầm của Bullet khoảng 0,077/s | nb03 |
| DSLPID trong pybullet: vòng tròn RMSE 246 mm, trễ 479 ms; dùng khối lượng 40,85 g thì z thiếu 103 mm sau 10 s | nb03 |
| Dùng thông số Crazyflow cf21B (khối lượng 45 g), dự đoán RPM hover lệch −1,9% so với IDSIA | nb05 |
| Baseline naive IDSIA tái lập lệch ≤ 1,1% | nb02 |
| NanoBench: 76/107 chuyến sạch; leakage tiềm ẩn trong `split_by_file` | nb01 + đọc loader |
| Trong mô hình numpy viết lại (không phải simulator gốc): RPM hover của pybullet đưa vào mô hình Crazyflow → rơi sau khoảng 0,8 s | `sim_gap_explore.py` |

### 14.3 Kết quả kỳ vọng (dạng đầu ra)

1. **Bảng 1:** audit quy ước/tham số của 3 simulator.
2. **Bảng 2:** replay open-loop trên IDSIA.
   - Hàng: naive, physics, residual, phys+res, LSTM ([Paper] + tái lập), pybullet / MuJoCo / Crazyflow ở native và matched.
   - Cột: h = 1 / 10 / 50.
3. **Bảng 3:** replay closed-loop trên NanoBench, theo nhóm quỹ đạo.
4. **Hình 1:** heatmap 3×3 × 2 task × 2 action (IQM + CI).
5. **Hình 2:** cột δ_k cho 2 bộ tham số.
6. **Bảng 4:** δ_k đặt cạnh ε_k, kèm Spearman ρ.
7. **Hình 3:** so 4 chiến lược DR, leave-one-sim-out.
8. **Hình 4:** đường cong độ bền theo trễ / khối lượng.

### 14.4 Giả thuyết

Xem mục 4.2. Nếu giả thuyết sai, đó vẫn là kết quả có giá trị:
- H1c sai → engine quan trọng hơn dự kiến.
- H2b sai → sim-to-sim không thay được kiểm chứng trên dữ liệu thật.
- H4 sai → DR đều đã đủ.

---

## 15. Expected Research Contributions

| Loại | Đóng góp dự kiến | Bằng chứng cần để claim |
|---|---|---|
| Technical | Adapter chuẩn hóa + bộ test quy ước cho 3 simulator; policy di động dạng `.npz`; bridge Crazyflow → SB3 | Test G1 pass; partner tái lập (M9) |
| Methodological | Giao thức đánh giá chuyển RL chéo simulator: chuẩn hóa → controller cổ điển → RL → ablation → replay dữ liệu thật; có preregistration | Áp dụng đủ trên 3 simulator; tài liệu giao thức |
| Empirical | Ma trận chuyển 3×3 có CI; xếp hạng thành phần; quan hệ gap ↔ sai số thật | Hình 1–2, Bảng 4 |
| Cải tiến | DR với dải lấy từ gap đo được | E9 có CI; so với 3 chiến lược khác |
| Tài nguyên | Manifest NanoBench sạch; tái lập giao thức IDSIA; báo cáo lỗi cho upstream | File công bố; issue đã mở |
| Ứng dụng thực tế | Hướng dẫn chọn simulator và thiết lập DR cho nhóm làm Crazyflie; tài liệu giảng dạy | Bảng khuyến nghị dựa trên kết quả |

**So với cách làm hiện có (nếu giả thuyết đúng):**
- loại được gap giả do quy ước (so với Mohammed 2020);
- dữ liệu thật ai cũng tái lập được (so với Crazyflow);
- áp dụng ý tưởng multi-sim cho quadrotor kèm phân rã thành phần (so với PolySim).

---

## 16. Risks & Limitations

**Validity nội tại**
- Kết luận phụ thuộc vào độ đúng của adapter. Giảm bằng G1.
- Vá dấu yaw của MuJoCo là can thiệp có chủ ý.
- Gain controller dùng chung có thể bất lợi cho một simulator.

**Validity bên ngoài**
- Chỉ họ Crazyflie, 3 simulator, PPO, observation không có ảnh.
- Không bay thật, nên **không claim sim-to-real**.
- Hai dataset thật là hai phần cứng khác nhau (brushed và brushless).

**Validity cấu trúc**
- Success/RMSE chưa phản ánh hết chất lượng bay.
- Replay open-loop nhạy với trạng thái đầu.
- Yaw ít được dữ liệu ràng buộc (R² ≤ 0,19).

**Validity thống kê**
- 5 seed.
- H2b chỉ có khoảng 9 điểm.
- Nhiều so sánh: đã hiệu chỉnh Holm.

**Dữ liệu**
- IDSIA không có license.
- NanoBench có nhiều lỗi, và mâu thuẫn về khối lượng: abstract ghi 27 g (khối lượng cất cánh gốc), README ghi 40,85 g đo được khi bay có marker. Project dùng 40,85 g.
- Paper IDSIA tự mâu thuẫn về quỹ đạo train (Chirp hay Multisine).

**Compute:** throughput của 2 simulator chưa đo.

Risk register chi tiết ở mục 10.8.

---

## 17. Expected Conclusion & Future Work

*Đây là kết luận dự kiến ở giai đoạn lập kế hoạch. **Phải viết lại** sau khi có kết quả.*

1. **Giải quyết vấn đề gì?** Đo và giải thích việc policy RL cho drone nano mất bao nhiêu hiệu năng khi đổi simulator.
2. **Tại sao quan trọng?** Chọn simulator đang dựa vào thói quen; bay thật đắt; gap giả do quy ước có thể làm sai lệch các so sánh.
3. **Phương pháp?** Adapter chuẩn hóa có kiểm chứng; controller và PPO dùng chung; ma trận chéo; native/matched; ablation LOI/LOO; replay trên dữ liệu thật công khai; DR hiệu chuẩn.
4. **Hệ thống hoạt động thế nào?** Mỗi simulator chạy trong env riêng qua adapter. Policy được export ra numpy để đánh giá chéo. Dữ liệu thật được làm sạch rồi replay qua cùng adapter (mục 7–8).
5. **Thực nghiệm nào chứng minh?** E1/E2 cho RQ1; E5/E6 cùng E3/E4 cho RQ2; E9 cho RQ4; E12 cho RQ3.
6. **Đóng góp dự kiến?** Mục 15.
7. **Giới hạn?** Mục 16.
8. **Hướng tiếp theo?**
   - bay thật trên Crazyflie (zero-shot);
   - thêm simulator: Isaac Lab, Genesis, L2F, Flightmare, CrazySim;
   - observation từ ảnh;
   - nhiều thuật toán (SAC, TD3);
   - hiệu chuẩn bằng gradient qua simulator khả vi (Crazyflow);
   - thu dữ liệu chủ động (active system identification);
   - multi-drone (downwash).

---

## 18. References

*Ký hiệu: ✓ = đã kiểm lại trong phiên 22/11/2026 (repo, bibtex hoặc trang arXiv). ○ = chưa kiểm lại trong phiên này; phải kiểm trước khi đưa vào paper.*

1. ✓ J. Panerati, H. Zheng, S. Zhou, J. Xu, A. Prorok, A. P. Schoellig. *Learning to Fly—a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control.* IROS 2021, pp. 7512–7519. DOI 10.1109/IROS51168.2021.9635857. arXiv 2103.02142.
2. ✓ M. Tayal. *MuJoCo-Drones-Gym: A GPU-Accelerated Multi-Drone Simulator for Control and Reinforcement Learning.* arXiv 2606.08039, 2026.
3. ✓ M. Schuck, M. P. Rath, Y. Hua, A. Goudar, S. Zhou, A. P. Schoellig. *Crazyflow: An Accurate, GPU-Accelerated, Differentiable Drone Simulator in JAX.* arXiv 2606.01478, 2026.
4. ✓ S. I. Ullah, J. Baca. *NanoBench: A Multi-Task Benchmark Dataset for Nano-Quadrotor System Identification, Control, and State Estimation.* arXiv 2603.09908, 2026.
5. ✓ R. Busetto, E. Cereda, M. Forgione, G. Maroni, D. Piga, D. Palossi. *Nonlinear system identification for a nano-drone benchmark.* Control Engineering Practice 172:106871, 2026. DOI 10.1016/j.conengprac.2026.106871. arXiv 2512.14450.
6. ✓ A. P. Mohammed, M. Valdenegro-Toro. *Can Reinforcement Learning for Continuous Control Generalize Across Physics Engines?* arXiv 2010.14444, 2020.
7. ✓ E. Kaufmann, L. Bauersfeld, D. Scaramuzza. *A Benchmark Comparison of Learned Control Policies for Agile Quadrotor Flight.* ICRA 2022, pp. 10504–10510. DOI 10.1109/ICRA46639.2022.9811564. arXiv 2202.10796.
8. ✓ Z. Lei et al. *PolySim: Bridging the Sim-to-Real Gap for Humanoid Control via Multi-Simulator Dynamics Randomization.* arXiv 2510.01708, 2025.
9. ✓ J. Chen, C. Yu et al. *What Matters in Learning A Zero-Shot Sim-to-Real RL Policy for Quadrotor Control? A Comprehensive Study* (SimpleFlight). arXiv 2412.11764, 2024/2025.
10. ✓ D. Piga, M. Forgione. *ASIA: an Autonomous System Identification Agent.* arXiv 2605.10480, 2026.
11. ✓ (chỉ kiểm tiêu đề) *E2E-Fly: An Integrated Training-to-Deployment System for End-to-End Quadrotor Autonomy.* arXiv 2604.12916, 2026.
12. ○ R. Agarwal et al. *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021 (rliable).
13. ○ J. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv 1707.06347, 2017.
14. ○ A. Raffin et al. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22, 2021.
15. ○ D. Mellinger, V. Kumar. *Minimum snap trajectory generation and control for quadrotors.* ICRA 2011.
16. ○ J. Tobin et al. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* IROS 2017.
17. ○ X. Gu et al. *Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer.* 2024.
18. ○ F. Dionigi, G. Costante, G. Loianno. *The Power of Input* (benchmark zero-shot sim-to-real cho quadrotor). IROS 2024. Tiêu đề đầy đủ cần kiểm.

**Repository (commit khóa):**
- utiasDSL/gym-pybullet-drones `781e434`
- tau-intelligence/MuJoCo-drones-gym `664e736`
- learnsyslab/crazyflow `aa54a0e`
- syediu/nanobench-iros2026 `934a1ab`
- idsia-robotics/nanodrone-sysid-benchmark `2d921b5` / dev `f17f6b3`
- tham khảo: EmboMaster/PolySim; crazyflow_experiments `203ad4e`

**Nguồn về giới hạn Kaggle:** *The Kaggle Book* (Packt), có trích docs Kaggle. Phải đối chiếu lại với kaggle.com/docs/notebooks.
