# Drone RL cross-simulator theo cơ chế vật lý — hướng dẫn A–Z cho partner

**Ngày chốt nội dung:** 23/11/2026. **Bản hướng dẫn:** 1.0.1 (đính chính thứ tự State.vec ở mục 28). **Source đã đối chiếu:** `drone-xsim-v4` và kết quả `v4-2026-11-23`.

Đây là tài liệu bàn giao để một người mới có thể hiểu câu hỏi nghiên cứu, đọc đúng materials, hiểu mô hình và tham số, biết code nào đã có, chạy lại setup, rồi triển khai phần còn thiếu theo thứ tự. Phạm vi là dự án hiện tại: **3 simulator, 2 bộ dữ liệu thật, RL tracking, phân tích cơ chế và cải thiện transfer**. Tài liệu không thay thế toàn văn các paper và không khẳng định mọi thông số chưa đo là đã biết.

Để tra từng file Python, folder, dataset, simulator, notebook và ZIP trên máy, đọc thêm [bản đồ file và thư mục](D:/uav-drone-project/DRONE_RL_BAN_DO_FILE_PY_FOLDER_DATASET_SIMULATOR.md).

> **Trạng thái quan trọng:** đã có hạ tầng, EDA, KB, trace/manifest, các lượt kiểm G1/G2 và 6 policy **P0 hover**. Chưa có bộ 30 policy tracking E4; chưa hoàn thành nhận dạng E2, fingerprint E3, matched vehicle, targeted DR hay thử policy mới trên drone thật. Source v4 hiện chỉ có env hover. Chạy `run_train` hôm nay sẽ train hover.

**Nhãn dùng xuyên suốt:**

| Nhãn | Ý nghĩa |
|---|---|
| **[CODE]** | Hành vi đọc trực tiếp từ source hiện có |
| **[ĐO]** | Có log/kết quả chạy; phải đọc kèm điều kiện đo |
| **[PAPER]** | Thông tin của paper, không tự biến thành kết quả của nhóm |
| **[THIẾT KẾ]** | Cách làm dự kiến, chưa đồng nghĩa đã implement |
| **[ĐỀ XUẤT]** | Lựa chọn được khuyến nghị, nhóm còn phải xác nhận và ghi lại |
| **[TBD]** | Chưa chốt hoặc thiếu bằng chứng; không tự điền số |
| **N/A** | Phép đo không khả dụng/không nhận dạng được, có lý do; **không phải 0** |

**Cách đọc:** đọc mục 1–5 để hiểu đề tài; 6–16 để hiểu kỹ thuật; 17–25 để triển khai thí nghiệm; 26–37 để chạy, kiểm, phân tích và bàn giao. Mục 35 cho biết việc cần làm ngay; mục 37 có ví dụ tính tay.

**Mục lục — 37 phần**

- [1. Dự án thực sự đang giải quyết vấn đề gì?](#s01)
- [2. Sơ đồ toàn bộ pipeline và các lớp dễ bị nhầm](#s02)
- [3. Câu hỏi nghiên cứu, giả thuyết và giới hạn đóng góp](#s03)
- [4. Năm materials: mỗi thứ phục vụ phần nào?](#s04)
- [5. Trạng thái thực tế và những gì chưa được phép khẳng định](#s05)
- [6. “Chốt xe” cụ thể là chốt cái gì?](#s06)
- [7. Từ điển vật lý, đơn vị và quy ước bắt buộc](#s07)
- [8. Mô hình động lực học: từ lệnh motor tới drone chuyển động](#s08)
- [9. M1–M6: cơ chế, tín hiệu kích thích, thứ nhận dạng được](#s09)
- [10. Ba simulator: native parameters, mode và khác biệt đã biết](#s10)
- [11. Hai dataset: inventory, tín hiệu và giới hạn sử dụng](#s11)
- [12. Quỹ đạo nào dùng để làm gì và chia tập ra sao?](#s12)
- [13. Trace chuẩn, mask và tiền xử lý](#s13)
- [14. E2: cách nhận dạng từng cơ chế từ dữ liệu thật](#s14)
- [15. E3: fingerprint có nghĩa gì và phải đo thế nào?](#s15)
- [16. Controller, mixer và hai cấp lệnh RPM/CTBR](#s16)
- [17. Thuật toán chính PPO: train cái gì, bằng dữ liệu nào?](#s17)
- [18. Env hiện có và env tracking cần xây](#s18)
- [19. Roadmap A–P: đầu vào, việc làm, output và cổng](#s19)
- [20. Pilot tracking và preregistration: chốt trước đợt train lớn](#s20)
- [21. E4: chiến dịch baseline tracking và ma trận 3×3](#s21)
- [22. E5: can thiệp và diễn giải nguyên nhân trong sim](#s22)
- [23. E6: cải thiện transfer bằng DR, kiểm bằng leave-one-simulator-out](#s23)
- [24. E7: đối chiếu dữ liệu thật bằng prediction/replay](#s24)
- [25. E8: kiểm độ bền với nhiễu và sai lệch plant](#s25)
- [26. Metric chung: công thức, đơn vị, chiều tốt và cách xử lý thất bại](#s26)
- [27. Paper đánh giá gì, con số nào được dùng làm mốc?](#s27)
- [28. Bản đồ file: mở gì, nằm ở đâu, có tác dụng gì?](#s28)
- [29. Chạy lại hiện trạng: đúng code, đúng môi trường, đúng phạm vi](#s29)
- [30. Log, checkpoint, model cuối, actor: giữ gì và resume thế nào?](#s30)
- [31. Thống kê và tiêu chí kết luận không bias](#s31)
- [32. Compute budget: số run, transitions, physics steps và thời gian](#s32)
- [33. Phân công partner, bàn giao và xử lý lỗi thường gặp](#s33)
- [34. Viết paper, công bố benchmark và giới hạn kết luận](#s34)
- [35. Làm gì ngay bây giờ và trả lời những câu dễ hiểu nhầm](#s35)
- [36. Danh mục paper, repo và tài liệu nên đọc theo thứ tự](#s36)
- [37. Ví dụ tính tay để partner hiểu tham số trước khi code](#s37)

<a id="s01"></a>
## 1. Dự án thực sự đang giải quyết vấn đề gì?

Một policy drone học được trong simulator A có thể bay tốt ở A nhưng thất bại khi chuyển sang B hoặc C. Một heatmap success 3×3 cho biết **thất bại ở đâu**, nhưng chưa giải thích **do cơ chế nào**. Dự án muốn nối hai việc:

1. Đo khác biệt động lực học giữa các simulator và đối chiếu dữ liệu thật.
2. Đóng băng policy, thay đổi từng cơ chế có kiểm soát trong sim, rồi đo hiệu năng đổi bao nhiêu.

Ví dụ: giữ nguyên policy, điều kiện đầu, quỹ đạo và giới hạn action; chỉ thêm động học rotor vào sim đích. Nếu tracking giảm một cách lặp lại qua seed, ta có bằng chứng về tác động của can thiệp đó **trong mô hình mô phỏng**. Dữ liệu thật giúp chọn cơ chế/miền tham số hợp lý và kiểm độ đúng dự đoán; chưa chứng minh policy đó đã bay được ngoài đời.

**Đầu ra mong muốn của cả bài:**

- Bảng quy ước/đặc tính và các lỗi đã kiểm của 3 simulator.
- Bộ trace và split manifest có provenance.
- Bảng fingerprint có định nghĩa feature, ngữ cảnh và độ bất định.
- Ma trận transfer RL tracking theo simulator, action, tốc độ và quỹ đạo.
- Hiệu ứng can thiệp từng cơ chế và một số tương tác.
- So sánh targeted DR với uniform DR, multi-sim và no DR trên simulator để ngoài.
- Kiểm dự đoán/replay trên dữ liệu thật chưa dùng fit và giới hạn kết luận rõ ràng.

Thành công của nghiên cứu không bắt buộc targeted DR phải thắng. Một kết quả âm được đo đúng, có độ bất định và tái lập vẫn có giá trị.

<a id="s02"></a>
## 2. Sơ đồ toàn bộ pipeline và các lớp dễ bị nhầm

```mermaid
flowchart TD
    A[Materials + EDA + adapter + P0] --> G[Setup v4: G1, G2, KB]
    G --> F[Khóa protocol dữ liệu và xử lý feedback còn mở]
    F --> E2[E2: nhận dạng theo từng hồ sơ phần cứng]
    F --> I0[I0: xe chính + matched tối thiểu]
    E2 --> E3[E3: fingerprint native và matched]
    I0 --> E3
    E3 --> I[Env tracking + 6 pilot]
    I --> J[Preregistration]
    J --> E4[E4: 30 policy, transfer 3x3]
    E4 --> E5[E5: policy đóng băng, can thiệp cơ chế]
    E3 --> E7[E7: dự đoán và replay dữ liệu thật]
    E5 --> E6[E6: DR, leave-one-simulator-out]
    E4 --> E8[E8: độ bền]
    E6 --> N[Thống kê, viết, phát hành]
    E7 --> N
    E8 --> N
```

| Lớp | Nhận gì → trả gì? | Ví dụ |
|---|---|---|
| **Plant / dynamics** | Trạng thái + lệnh + nhiễu → trạng thái tiếp theo | Khối lượng, rotor, drag, integrator |
| **Controller / policy** | Trạng thái/quan sát + tham chiếu → lệnh | PPO, Mellinger, P-rate |
| **Task** | Quy định cần làm gì | Hover, bám circle/helix/trefoil |
| **Reward** | Tín hiệu để PPO học | Sai số vị trí, phạt tốc độ góc/action |
| **Evaluator** | Quỹ đạo kết quả → metric | Success, RMSE, crash, bão hòa |
| **SysID** | Log vào/ra → tham số mô hình | Fit drag hoặc động học actuator |
| **Fingerprint** | Cùng phép đo trên các nguồn → feature so sánh | Gain lực đẩy, thời gian đáp ứng |

“Fit mô hình”, “train policy”, “chạy controller”, “replay log” và “evaluate” là các thao tác khác nhau. PPO không tự tính khí động học: simulator tính lực/mô-men; PPO học cách chọn action khi tương tác với plant đó.

<a id="s03"></a>
## 3. Câu hỏi nghiên cứu, giả thuyết và giới hạn đóng góp

| RQ | Câu hỏi | Thí nghiệm | Đầu ra chính |
|---|---|---|---|
| RQ1 | Các sim khác nhau ở cơ chế nào, nhất quán với dữ liệu thật đến đâu? | E2/E3 | Feature, tham số, bất định, N/A |
| RQ2 | Tracking chuyển chéo ra sao theo action/tốc độ/task? | E4 | Success, RMSE, worst cell |
| RQ3 | Can thiệp cơ chế nào làm hiệu năng đổi, có tương tác không? | E5 | Hiệu ứng trực tiếp và Δgap |
| RQ4 | Targeted DR có cải thiện tổng quát hóa với ngân sách công bằng không? | E6 | Success/RMSE trên target để ngoài |
| RQ5 | Mô hình có dự đoán đúng log thật không dùng fit không? | E7 | MAE theo horizon, ratio so naive |

Giả thuyết dự kiến từ roadmap:

- **H1:** actuator lag là cơ chế quan trọng khi chuyển từ sim tức thời sang sim có trễ.
- **H2:** CTBR với mixer biết cấu hình xe bớt nhạy với một số sai khác so với RPM trực tiếp.
- **H3:** drag ảnh hưởng mạnh hơn khi tốc độ cao so với hover.
- **H4:** targeted DR trên cơ chế được chọn hợp lệ tốt hơn uniform DR với cùng ngân sách.

Trước J phải viết thành mệnh đề kiểm được. “Lớn nhất”, “đáng kể”, “thắng” cần có metric, tập điều kiện và cách so cụ thể. CI chứa 0 là **chưa đủ bằng chứng**; muốn kết luận “không có ảnh hưởng đáng kể về thực tiễn” cần khai báo biên tương đương, không chỉ dựa vào p-value lớn.

**Novelty chưa được bảo đảm chỉ bởi việc ghép materials.** Crazyflow đã có mô hình motor/rotor và ablation vật lý trong phần phụ lục. Đóng góp dự kiến của nhóm nằm ở tổ chức benchmark **cross-simulator RL + nhận dạng/fingerprint + can thiệp + targeted DR**, cần kiểm literature trước khi tốn ngân sách E4. Không viết “chưa ai làm” khi chưa có khảo sát đủ. Nguồn: [Crazyflow v3](https://arxiv.org/html/2606.01478v3).

**Phạm vi bản đầu:** 3 sim; 2 hồ sơ dữ liệu; 1 xe chính cho chiến dịch RL; PPO; RPM và CTBR; tracking; 6 nhóm cơ chế, có thể có submechanism. Gió/khối lượng/xung dùng kiểm độ bền. Multi-drone downwash, vision navigation, VLN, CFD và bay thật mới chưa nằm trong chiến dịch chính hiện tại.

<a id="s04"></a>
## 4. Năm materials: mỗi thứ phục vụ phần nào?

| Material | Vai trò không thay thế nhau |
|---|---|
| gym-pybullet-drones | Sim A; engine Bullet; tham chiếu các mode drag/ground-effect/downwash |
| MuJoCo-Drones-Gym | Sim B; MuJoCo và DYN; đối chiếu cách hiện thực động lực học/engine |
| Crazyflow | Sim C; JAX; mô hình rotor và lực/mô-men chi tiết hơn ở cấu hình đang xét |
| IDSIA | Log Crazyflie brushless; RPM đo và raw commands cho SysID actuator; benchmark dự đoán |
| NanoBench | Log Crazyflie brushed; PWM, pin, quỹ đạo tracking, controller/estimator; hồ sơ đề xuất cho xe chính |

### 4.1 Paper nào nói về thuật toán nào?

| Paper | Nội dung cần đọc | Nhóm sử dụng |
|---|---|---|
| **Learning to Fly**, IROS 2021 | Môi trường Gym/Bullet, PID; ví dụ A2C/PPO/SAC; hiệu ứng khí động | Sim A và công thức tham chiếu; không cần chạy mọi thuật toán RL trong paper |
| **MuJoCo-Drones-Gym**, v1 | API, rigid-body/DYN, mode vật lý và controller minh họa | Sim B; kiểm source và tuyên bố tương đương; không coi nó là bằng chứng PPO của nhóm |
| **Crazyflow**, v3 | Tracking PPO/BPTT, thêm TD3; motor/rotor và ablation; sim–thật | Sim C; tham chiếu mô hình; PPO của nhóm dùng implementation riêng SB3 |
| **Nonlinear System Identification Nano-drone Benchmark**, IDSIA | Naive, physics, feedforward/residual, LSTM, hybrid; multi-horizon | Dữ liệu và baseline dự đoán; đây không phải policy PPO |
| **NanoBench**, v2 | Task 1 SysID; Task 2 controller; Task 3 estimator | Dữ liệu brushed; mốc đánh giá; không gộp controller bay thật với rollout offline |

Nguồn chính: [PyBullet](https://arxiv.org/abs/2103.02142v3), [MuJoCo](https://arxiv.org/abs/2606.08039v1), [Crazyflow](https://arxiv.org/html/2606.01478v3), [IDSIA](https://arxiv.org/html/2512.14450v1), [NanoBench](https://arxiv.org/html/2603.09908v2).

Riêng NanoBench: PID/Mellinger có kết quả bay thật; BC-MLP, BC-LSTM, MPPI được đánh giá trên plant học offline. Các dòng đó không phải cuộc thi cùng điều kiện. Trong dự án, Task 1/2 có vai trò trực tiếp; Task 3 hữu ích khi xét chất lượng quan sát/EKF, không tự tạo thêm yêu cầu train estimator.

### 4.2 Repo và commit của snapshot

| Repo | Commit đã khóa |
|---|---|
| [utiasDSL/gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones/tree/781e434) | `781e4340fd1a83d643ae8f874b9ec0172d0a99d3` |
| [tau-intelligence/MuJoCo-drones-gym](https://github.com/tau-intelligence/MuJoCo-drones-gym/tree/664e736) | `664e736a391a08cec1819961d70ab380934088f8` |
| [learnsyslab/crazyflow](https://github.com/learnsyslab/crazyflow/tree/aa54a0e) | `aa54a0e8efc6fc8916cebbd737f3949d72b550fc` |
| [syediu/nanobench-iros2026](https://github.com/syediu/nanobench-iros2026/tree/934a1ab) | `934a1ab92c458cad99c9278a5cb63bf68af6e56c` |
| [idsia-robotics/nanodrone-sysid-benchmark](https://github.com/idsia-robotics/nanodrone-sysid-benchmark/tree/2d921b5) main | `2d921b57d166fe2debe08a5d39bd07297c5abc39` |
| Cùng repo IDSIA, dev exports | `f17f6b30aa656abdcc1765ea0a416ca9edee8977` |
| [Crazyflow experiments, bản audit](https://github.com/learnsyslab/crazyflow_experiments/tree/203ad4e) | `203ad4e31b9380fec985f17008bb7a68ad5cf768` |

Paper mô tả, source tại commit, package thực sự import và mode thực sự bật là **bốn bằng chứng riêng**. Ví dụ paper quảng bá một hiệu ứng không có nghĩa adapter của nhóm đang gọi đúng hiệu ứng ấy. Phải giữ cả commit, package path, version và cấu hình.

Paper PDF đã lưu trong `D:\uav-drone-project\drone-paper-audit-2026-11-22\papers\`; `manifest.json` có hash. Paper CISIT 2026 từng được nhắc nhưng chưa có PDF để kiểm; không dùng nó làm trụ cột phương pháp hoặc khẳng định số liệu.

<a id="s05"></a>
## 5. Trạng thái thực tế và những gì chưa được phép khẳng định

| Hạng mục | Trạng thái tại ngày tài liệu |
|---|---|
| A–C: EDA, adapter/controller/env, P0 | Đã có đầu ra, giữ làm mốc lịch sử |
| D–G: KB, audit fixes, trace/manifest, Colab | Đã có các lượt chạy |
| G4/v4 | 24/24 feedback tests; 18/18 step1 tests; G2 9/9 trên 102 trace được chạy lại độc lập |
| G1 đủ 3 sim v4 | Log Colab: **94 as_expected = 85 pass + 9 fail đúng dự kiến** |
| 6 KB notebook v4 | Đủ cell code đã chạy, không có output error; 5 nguồn atlas khớp hash ZIP |
| I0 / H / tracking pilot / E4–E8 | Chưa hoàn thành theo thiết kế nghiên cứu |
| Bay thật bằng policy mới của nhóm | Chưa có |

G1 PASS chứng minh các kiểm tra được khai báo đã cho kết quả dự kiến. Nó không biến native MuJoCo DYN bị lỗi thành mô hình đúng, không chứng minh mọi tác vụ bay đều ổn định, và không chứng minh sim gần drone thật nhất.

### 5.1 Feedback v4 còn mở

1. **Mocap NaN ngoài mask:** quaternion NaN đã mask vẫn làm `validate()` lỗi; position NaN làm nhiễu filter/correlation. Cần xử lý theo đoạn hợp lệ; `t` phải là vector `(N,)`, không nhận `(N,1)` rồi crash.
2. **Fit scope IDSIA:** drag đã train-only. Nhưng một số aggregate M1/M2 như `b_fix`, `gamma_between_runs`, gain/offset hoặc thống kê RPM còn dùng cả melon. Đưa về train nếu dùng calibration/DR; nếu chỉ mô tả thì ghi exploratory. Gamma giữa chuyến đo lại là khoảng `0.714` khi gộp, `0.704` khi chỉ train; đây không phải bằng chứng làm sai kết quả drag h50.
3. **M6 thật:** số khoảng `1.09` từ mẫu thấp `h/R < 2` chưa phải phép đo `f(3 cm)/f(1 m)` có kiểm soát. Ô thật định lượng phải N/A; giữ quan sát trong ghi chú.
4. **Runner:** đang xóa output/`da_chay` có sẵn và dùng run ID cố định. Cần run directory mới, kiểm kernel hoàn tất, số cell thực thi, summary/version/assertion; không dùng riêng “0 lỗi”.
5. **Tài liệu:** phần “code hiện hành v3” cũ phải hiểu là lịch sử; dùng v4. Bản roadmap mới trong chat đã tách I0, còn Word trên D có thể chưa đồng bộ.

Các điểm này là việc chuẩn bị E2/E3 và bảo toàn kết quả. Không tự xóa P0 hay bác bỏ các log setup đã kiểm. `7/16` là cách đếm 16 giai đoạn chính; nếu G4/I0 thành task ngang cấp thì phải đổi mẫu số, tránh trộn hai cách đếm.

<a id="s06"></a>
## 6. “Chốt xe” cụ thể là chốt cái gì?

Chọn một **hồ sơ drone vật lý** để ba sim cùng mô phỏng trong chiến dịch RL chính. Đây là lựa chọn về mass, inertia, hình học motor/cánh, force/torque law, giới hạn actuator và điều kiện vận hành.

**[ĐỀ XUẤT] Xe chính:** Crazyflie 2.1 **brushed** theo NanoBench, khối lượng bay `0.04085 kg`. Giữ brushless IDSIA thành track riêng. Lựa chọn này phù hợp mục tiêu tracking và quỹ đạo có sẵn; chưa có file vehicle profile hoàn chỉnh trong v4.

| Trường profile | Giá trị/nguồn cần ghi | Trạng thái |
|---|---|---|
| `vehicle_id` | Ví dụ `nanobench_cf21_brushed_40g85_v1` | Tên đề xuất |
| motor/prop/deck | Đúng cấu hình của dataset; không suy từ tên CF2X chung | Đối chiếu paper/metadata |
| `mass_kg` | `0.04085` cho cấu hình as-flown | Có nguồn paper |
| `J` | Ma trận quán tính `kg·m²`, không chỉ ghi mass | Cần nguồn/ước lượng và sensitivity |
| `motor_positions` / `L_xy` | Tọa độ từng motor, đúng tâm khối lượng | Cần xác minh |
| motor spin/mixing | Thứ tự và dấu roll/pitch/yaw chuẩn | Có convention, cần profile cụ thể |
| thrust/torque law | Đơn vị input rõ; static map theo RPM hoặc PWM/V hiệu dụng | Nhận dạng/khai báo giả định |
| bounds | RPM/thrust/PWM min/max và khả thi hover | Kiểm trên cả 3 sim |
| dynamics | Rotor law, trễ, drag, rotor inertia | Có nguồn/fit/N/A theo từng trường |
| battery | Vbat danh định, miền đánh giá và saturation | Cần chốt protocol |
| controller parameters | Gain, mixer, loop frequency | Dùng chung/được biết khi deploy |

Mass 40.85 g có trong NanoBench; **J, geometry và map motor của cấu hình bay không tự được xác định chỉ từ mass**. Có thể khởi tạo bằng nominal/prior có nguồn rồi hiệu chỉnh sau E2; phải đánh dấu uncertainty. Không lấy J hoặc τ của brushless làm “ground truth brushed”.

### 6.1 Native và matched

- **Native:** mỗi sim dùng xe mặc định của nó. Đo cách sử dụng thông thường; lẫn engine và cấu hình xe.
- **Matched nominal:** dùng chung mass, J, geometry, motor order/spin và điểm hover; vẫn có thể khác đường cong ngoài hover, rotor, drag… Phải liệt kê phần chưa match.
- **Matched plant để so engine:** cần thêm cùng force/torque law, actuator, damping/drag, gravity, input holding và timing. Chỉ khi đó mới quy phần sai khác còn lại chủ yếu cho engine/integrator và cách thực hiện.

Hai thuật ngữ matched sau là **khái niệm thiết kế**, chưa phải các giá trị hợp lệ của `--config` trong v4. `conv`/`phys` hiện tại không tự đồng nghĩa matched.

**Giới hạn nhận dạng xe chính:** NanoBench không có RPM đo. Từ PWM/Vbat và chuyển động có thể fit lực hiệu dụng, nhưng không tách duy nhất PWM→RPM khỏi RPM→thrust. Nhánh RPM của policy cần ghi phần mapping chưa được xác minh trực tiếp. IDSIA cho phép nghiên cứu actuator trên xe brushless; chuyển được quy trình/dạng mô hình, không chuyển nguyên hằng số.

<a id="s07"></a>
## 7. Từ điển vật lý, đơn vị và quy ước bắt buộc

| Ký hiệu | Ý nghĩa | Đơn vị |
|---|---|---|
| `p`, `v` | Vị trí, vận tốc tâm khối lượng trong world | m; m/s |
| `R` | Ma trận quay body→world | Không đơn vị |
| `q` | Quaternion cùng hướng với R; canonical `xyzw` | Norm = 1 |
| `ω_B` | Tốc độ góc thân, biểu diễn trong body | rad/s |
| `m`, `J` | Khối lượng; quán tính quanh tâm khối lượng | kg; kg·m² |
| `g` | Độ lớn trọng trường | m/s² |
| `Ω_i` | Rotor angular speed khi dùng SI | rad/s |
| `u_i` | Có thể RPM, PWM hoặc normalized command; phải ghi rõ | Theo interface |
| `f_i`, `τ` | Lực từng rotor; mô-men thân | N; N·m |
| `k_F`, `k_M` | Hệ số lực và mô-men theo bình phương rotor speed | Phụ thuộc đơn vị rotor speed |
| `κ = k_M/k_F` | Torque/thrust ratio | **m**, không phải vô thứ nguyên |
| `L_xy` | Khoảng cách từ tâm đến motor theo mỗi trục x/y | m |
| `τ_up/down` | Hằng số thời gian actuator | s |
| `d` | Dead time / trễ thuần | s |
| `c_d` | Hệ số drag/mass tuyến tính | 1/s |
| `J_r` | Quán tính một rotor/prop theo mô hình | kg·m² |
| `Vbat` | Điện áp pin | V |

Canonical motor positions: `m0(+x,-y), m1(-x,-y), m2(-x,+y), m3(+x,+y)`; body z lên; yaw torque signs `[-,+,-,+]`. Tọa độ và dấu này là quy ước hợp đồng của project, không phải thứ tự mặc định mọi firmware.

World có z lên, nên `g_W = [0,0,-g]`. PyBullet trả angular velocity world; adapter đổi sang body. MuJoCo quaternion `wxyz` phải đổi về `xyzw`. Crazyflow dùng canonical quaternion trong cấu hình đã kiểm. Không hoán đổi vị trí các thành phần quaternion bằng suy đoán.

**RPM không phải rad/s:**

```text
Ω_rad_s = RPM * 2π / 60
kF_rad = kF_rpm * (60 / 2π)^2
```

Ví dụ `kF_rpm = 3.16e-10 N/RPM²` tương đương khoảng `2.882e-8 N/(rad/s)²`. Không so trực tiếp số này với `3.739e-8` của một hồ sơ khác rồi kết luận lệch hai bậc độ lớn.

Nếu dùng arm theo bán kính tâm→motor `l` cho khung X đối xứng thì `L_xy = l/√2`. Không dùng l và L_xy thay cho nhau. Deg/rad cũng phải được xác minh từng cột: góc Vicon NanoBench trong audit là radian dù README có mô tả dễ gây nhầm.

<a id="s08"></a>
## 8. Mô hình động lực học: từ lệnh motor tới drone chuyển động

Nền là **vật rắn 6 DoF** với state chuyển động 13 thành phần `[p(3),q(4),v(3),ω(3)]`; quaternion có ràng buộc norm nên 13 thành phần không có nghĩa 13 bậc tự do độc lập. Nếu mô hình motor động, thêm 4 rotor states.

$$
\dot p=v,\qquad m\dot v=m g_W+R\big(F_{T,B}+F_{aero,B}\big),
$$

$$
J\dot\omega=\tau_{motor}+\tau_{rotor}+\tau_{ext}-\omega\times(J\omega).
$$

Trong đó `F_T,B=[0,0,Σf_i]`. R/quaternion biến đổi theo ω; integrator phải đúng quy ước và giữ orientation hợp lệ. Bỏ số hạng `ω×Jω` là một thay đổi mô hình, không phải tối ưu vô hại.

### 8.1 Static thrust và mixing

Mô hình cơ bản `f_i=k_F Ω_i²`. Dạng tổng quát trong `DroneParams`:

$$f_i(u_i)=c_0+c_1u_i+c_2u_i^2,\quad u_i\text{ tính bằng RPM trong dataclass hiện tại}. $$

Với khung chuẩn và cùng κ:

```text
T     = f0 + f1 + f2 + f3
τx    = Lxy * (-f0 - f1 + f2 + f3)
τy    = Lxy * (-f0 + f1 + f2 - f3)
τz    = κ   * (-f0 + f1 - f2 + f3)
```

Đây là mixing lý tưởng. Crazyflow nguồn có đa thức torque riêng; một κ hằng trong mixer của nhóm là xấp xỉ điều khiển, không mô tả toàn bộ nonlinear yaw law. Saturation làm lệnh lực/mô-men yêu cầu khác lực/mô-men thực hiện.

Hover tĩnh thẳng đứng cần `Σf_i=mg`. Với kF thuần bình phương: `Ω_h=sqrt(mg/(4kF))`. Có c1 thì giải đúng đa thức; `params.py` đã có hàm nghịch đảo. T/W = tổng lực tối đa chia mg; T/W>1 là điều kiện cần để hover, chưa đủ đảm bảo còn quyền điều khiển khi nghiêng hoặc pin yếu.

### 8.2 Motor dynamics và trễ

Mô hình thấp bậc có thể là `dotΩ=(Ω_cmd-Ω)/τ`, với τ riêng cho tăng/giảm. Source Crazyflow pinned còn có hệ số nonlinear theo sai khác bình phương speed; vì thế τ tuyến tính hóa phụ thuộc điểm làm việc. Trễ thuần `d` khác với τ: d làm đáp ứng bắt đầu muộn, τ làm nó tăng chậm sau khi bắt đầu.

### 8.3 Aerodynamics và rotor effects

- Drag tuyến tính body: `F_drag,B=-D v_air,B`, hoặc dạng rotor-dependent; thử thêm thành phần theo `|v|v` nếu dữ liệu hỗ trợ.
- `v_air` là vận tốc tương đối không khí. Không có wind đo thì drag fit được có thể là **effective drag**.
- Ground effect là thay đổi lift gần mặt đất theo height/prop radius; cần đúng rotor-to-floor height.
- Rotor acceleration tạo phản lực yaw; rotor angular momentum tạo gyroscopic torque. Các dấu phụ thuộc spin và convention; không chép dấu từ công thức khác frame.
- Downwash là tương tác nhiều drone, phụ thuộc vị trí tương đối; một-drone hover không đủ kiểm.

Mức mô hình của dự án là rigid-body cộng force/torque laws được đo/ước lượng. Không có solver CFD/Navier–Stokes trong thiết kế hiện tại. Có khí động học không đồng nghĩa đã mô phỏng mọi dòng chảy.

### 8.4 Công thức khí động ở PyBullet source đang dùng

Viết `n_i` là RPM, `Rp` là bán kính propeller, `h_i` là độ cao rotor, `h_clip` là giới hạn gần sàn. Source ground-effect thêm lực lift cho từng rotor:

```text
Delta_f_i = kF_rpm*n_i^2*C_GE*(Rp/(4*max(h_i,h_clip)))^2
f_total_i = f_thrust_i + Delta_f_i
```

Có guard theo roll/pitch trong implementation. `h_i` lấy từ rotor link, không tự giống z tâm thân. Muốn so feature theo h/Rp phải dùng đúng height này; clipping làm công thức không tăng vô hạn sát sàn. `C_GE` và `h_clip` lấy từ asset/initialization tại commit, không fit lại test.

Drag explicit của source dùng tổng rotor speed theo rad/s để đặt gain. Cách đổi frame trong code là:

```text
drag_factors = -DRAG_COEFF * sum_i(2*pi*n_i/60)
drag_body    = R^T @ (drag_factors * v_world)
# force này được apply trong LINK_FRAME
```

Dấu `*` ở dòng vector là nhân từng phần tử. Đây là công thức **implementation cụ thể**, không mặc định bằng mọi dạng body-drag lý tưởng trong literature. Damping Bullet native còn là thành phần khác; bật explicit DRAG mà giữ damping có thể làm tổng cản lớn hơn dự tính.

Downwash source dùng dạng lực xuống phụ thuộc khoảng cách đứng/ngang: `-alpha*exp(-0.5*(d_xy/beta)^2)`, với `alpha=C1*(Rp/(4*d_z))^2`, `beta=C2*d_z+C3`, chỉ tác dụng khi drone kia ở trên theo điều kiện code. Đây là mô hình thực nghiệm nhiều drone; không thể nhận dạng bằng dataset một drone và không thuộc ma trận chính bản đầu.

### 8.5 Rotor torque: vì sao thrust đúng vẫn yaw sai?

Thrust dọc z tạo roll/pitch qua cánh tay đòn. Aerodynamic reaction torque của rotor tạo yaw qua spin signs. Khi rotor tăng/giảm tốc, còn có mô-men do thay đổi angular momentum; thân đang quay còn tương tác gyroscopic với momentum rotor.

Trong convention của Crazyflow pinned, đặt `H=sum_i(s_i*Jr_i*Omega_i)` với Omega tính rad/s. Implementation cộng một vector rotor-inertia dạng `[omega_y*H, -omega_x*H, dH/dt]` vào torque thân. Dấu `s_i` và torque law phải đi cùng convention source; không chỉ nhìn một công thức ở paper khác rồi đổi dấu riêng.

Hai mô hình có cùng total lift và hover RPM vẫn có thể yaw khác vì torque curve, spin signs, Jz, Jr hoặc timing. Đây là lý do M1 không thay M3 và model chỉ fit vị trí có thể đạt MAE tốt nhưng rotation sai.

Nguồn kiểm triển khai: [PyBullet BaseAviary pinned](https://github.com/utiasDSL/gym-pybullet-drones/blob/781e434/gym_pybullet_drones/envs/BaseAviary.py), [Crazyflow dynamics pinned](https://github.com/learnsyslab/crazyflow/blob/aa54a0e/crazyflow/dynamics/first_principles/dynamics.py).

<a id="s09"></a>
## 9. M1–M6: cơ chế, tín hiệu kích thích, thứ nhận dạng được

| Nhóm | Câu hỏi | Kích thích phù hợp | Đại lượng đo | Giới hạn |
|---|---|---|---|---|
| **M1 thrust/pin** | Cùng lệnh tạo bao nhiêu lực? Pin đổi gain thế nào? | Hover, bước z, multisine, battery hover | Gain, elasticity, T/W, residual theo V | PWM không cho kF RPM riêng nếu không có RPM |
| **M2 actuator** | Lệnh đi tới tốc độ rotor/lực nhanh thế nào? | Step, multisine/chirp, random | d, τ, rise/fall, bandwidth, phase | Static map, delay, filter và clock có thể lẫn nhau |
| **M3 yaw** | Rotor vi sai tạo gia tốc quay bao nhiêu? | Yaw steps, đoạn có excitation yaw | kM/Jz, gain ratios, residual | Không biết Jz độc lập thì không suy ra kM độc lập |
| **M3b, thuộc M3** | Rotor acceleration/gyro có cần thiết không? | Rotor vi sai nhanh | Gain của rotor derivative, transient | R² tốt hơn chưa tự chứng minh đúng cơ chế vật lý |
| **M4 drag** | Bay nhanh cần thêm lực chống cản bao nhiêu? | Ramp, circle/oval nhiều tốc độ | c theo trục; residual theo speed | Wind, thrust map, orientation và bias ảnh hưởng |
| **M5 delay** | Đường lệnh/quan sát có trễ thật hay lệch thời gian? | Thay lệnh nhanh, multisine | Dead time/group delay theo kênh | Tách khỏi M2 và controller lag trước khi diễn giải |
| **M6 ground effect** | Lift đổi theo độ cao ở cùng rotor speed? | Hover quasi-static, nhiều h/R | Tỉ số lift ở các h/R | Dữ liệu hiện chưa có controlled height sweep |

### 9.1 Ba observable M2 không được trộn

| Feature | Input → output | Nguồn hiện đo được |
|---|---|---|
| **M2a** | Command → rotor RPM | IDSIA raw; Crazyflow rotor state |
| **M2b** | Command → force/specific-force response | Probe sim; phải nêu rõ lift hay net specific force |
| **M2c** | Command → angular acceleration | NanoBench hiệu dụng; còn controller/clock/filter |

V4 tách các hàng này là đúng hướng. Cùng output RPM vẫn cần ghi input semantics, amplitude, operating point, bandwidth, sample rate và loại xe. Một waveform raw khác step ±10% chưa phải full fingerprint matched có thể trừ số trực tiếp.

### 9.2 Cổng nhận dạng

Mỗi kết quả cần có: danh sách fit flights; model equation/input units; excitation coverage; preprocessing; residual; uncertainty theo chuyến; kiểm sensitivity theo filter/clock; kiểm rank/condition number và xác thực ngoài fit. Nếu nhiều cặp d–τ cùng giải thích tốt, báo miền bất định hoặc gộp dynamics hiệu dụng. Nếu không đủ excitation/identifiability, ghi N/A và chỉ quét sensitivity trong sim.

<a id="s10"></a>
## 10. Ba simulator: native parameters, mode và khác biệt đã biết

| Thuộc tính native | PyBullet CF2X | MuJoCo CF2X | Crazyflow cf2x_L250 |
|---|---|---|---|
| Mass | 0.027 kg | 0.027 kg | 0.0328 kg |
| J diagonal | `(1.4,1.4,2.17)e-5` kg·m² | Nominal cùng PyBullet | `(1.68,1.68,2.98)e-5` kg·m² |
| L_xy | `0.0397/√2` m | Nominal cùng PyBullet | `0.03253` m |
| Thrust law | `3.16e-10 × RPM²` | Nominal cùng PyBullet | `-5.382196e-7×RPM + 2.458293e-10×RPM²` |
| Max T/W | Khoảng 2.25 | Khoảng 2.25 | Khoảng 1.49 |
| Rotor dynamics mặc định | Tức thời | Tức thời | Asymmetric nonlinear |
| Canonical yaw sau conv | Khớp | Đảo do native chirality | Khớp |
| Native engine P0 | PYB | MJC | first_principles |
| DYN | Tích phân Python, không phải Bullet engine | Tích phân Python, có bug native đã kiểm | Không dùng làm nhánh đối chứng này |

Các con số là snapshot source/config đã audit, không phải bộ tham số của NanoBench 40.85 g. Datasheet `DroneParams` chỉ phục vụ controller/mixer; full plant còn nằm trong upstream simulator, asset và flags.

**Các mode có sẵn:** PyBullet có PYB, DYN, PYB_DRAG, PYB_GND, PYB_DW và kết hợp; MuJoCo có MJC/DYN và mode aerodynamic tương ứng. Việc một enum có trong repo không bảo đảm adapter/experiment đã bật nó. Crazyflow có first_principles và các abstraction; paper/source/version khác nhau có thể có capability khác nhau. Chỉ ghi hiệu ứng đang gọi trong commit và cấu hình cụ thể.

**conv:** đổi interface/frame/order, giữ khác biệt plant native. **phys:** sửa plant có tên:

- PyBullet: `no_damping`, `g981`.
- MuJoCo: `yaw_mirror_fix`, `no_fluid`; DYN thêm `dyn_quat_fix`.
- Crazyflow: mặc định không thêm sửa; `no_drag` dùng trong test.

### 10.1 Những khác biệt không được gọi chung là “khí động”

- Bullet có damping ngay cả khi explicit DRAG tắt: đo khoảng `0.08 1/s` trong probe.
- MuJoCo native XML có fluid effects; conv/MJC đo khoảng `0.059 1/s`, phys/no_fluid gần 0.
- Motor chirality là bố trí/chiều quay, không phải drag.
- MuJoCo DYN quaternion integration sai là bug implementation. Audit free-rotation error khoảng 170% trước vá, khoảng 0.03% sau vá; đây không phải physical uncertainty cần DR.
- Gravity 9.8 vs 9.81 là khác cấu hình; không suy g chính xác từ đoạn freefall ngắn có drag mà bỏ qua lực cản.

### 10.2 Những mốc Crazyflow phải ghi đúng tên

Adapter `DroneParams` ghi τ xấp xỉ `136/100 ms`. Source nonlinear tuyến tính hóa quanh hover cho khoảng `135.95/106.44 ms`. Probe v4 step ±10% fit **M2a rotor** khoảng `136/114 ms`; **M2b force response** khoảng `154/124 ms`. Đây là các định nghĩa/điểm làm việc khác nhau, không phải bốn cách đo cùng một hằng số. Không sửa hồi tố P0 chỉ để chúng trùng nhau.

### 10.3 Các hệ số dễ bị sao chép nhầm

| Hệ số native | Giá trị/đơn vị | Cách hiểu |
|---|---|---|
| PyBullet/MuJoCo `kM` | `7.94e-12 N·m/RPM²` | Cùng đơn vị speed với kF native |
| PyBullet/MuJoCo `kM/kF` | Khoảng `0.0251266 m` | Torque/thrust, không phải hệ số vô thứ nguyên |
| Crazyflow mixer `thrust2torque` | `0.007350862856566459 m` | Hằng xấp xỉ điều khiển trong DroneParams của nhóm |
| Crazyflow source `rpm2torque` | `[0, 1.4104541e-9, 1.4592584e-12]` theo đa thức RPM | Torque law đầy đủ khác một kappa cố định |
| Crazyflow `prop_inertia` | `34.52e-9 kg·m²` | Quán tính rotor trong plant; source có ghi chú TODO về giá trị |
| Crazyflow signed drag diagonal | Khoảng `[-0.01495379,-0.01495379,-0.01390009] N/(m/s)` | Dấu đã nằm trong hệ số source; không thêm dấu âm lần hai |
| Crazyflow max thrust | `0.12 N/rotor` | Không phải 0.12 N cho toàn drone |

Trong source Crazyflow pinned, viết bằng biến **n có đơn vị RPM** và command nc:

```text
dn/dt = a_up*(nc-n) + b_up*(nc^2-n^2)  nếu nc > n
dn/dt = a_dn*(nc-n) + b_dn*(nc^2-n^2)  nếu nc <= n
coeff = [7.355623702172756, 0, 0, 0.00024443862952110715]
```

Nhánh tăng có tau tuyến tính `1/a_up`; nhánh giảm có tốc độ hồi phục phụ thuộc điểm làm việc vì hệ số b khác 0. Đổi RPM sang rad/s trong state mà giữ nguyên b sẽ làm dynamics sai. Khi tính angular momentum vật lý, source đổi rotor RPM sang rad/s trước khi nhân `J_r`.

J native Crazyflow và rotor inertia có ghi chú TODO trong file tham số; chúng là tham số mô hình của snapshot, không tự trở thành đo kiểm chuẩn của phần cứng thật. Bounds/thrust-min trong upstream cũng cần kiểm với control mode đang dùng; `rpm_min=0` trong dataclass controller không chứng minh mọi mode plant dùng cùng giới hạn dưới.

Nguồn hệ số: [Crazyflow params pinned](https://github.com/learnsyslab/crazyflow/blob/aa54a0e/crazyflow/dynamics/first_principles/params.toml), cùng `D:\uav-drone-project\drone-xsim-v4\xsim_core\params.py`.

<a id="s11"></a>
## 11. Hai dataset: inventory, tín hiệu và giới hạn sử dụng

### 11.1 NanoBench — brushed

| Nội dung trong snapshot repo | Giá trị |
|---|---|
| Root flight exports | 107 CSV + metadata YAML |
| Nội dung byte-unique | 87; 20 bản sao byte |
| `use_dynamics` theo E1 hiện tại | 85 chuyến unique, loại 2 no-takeoff theo rule hiện có |
| Họ trajectory | 12 |
| Tín hiệu chính | Vicon pose/velocity, IMU, EKF, PWM, một số controller internals/setpoint, Vbat |
| Sampling | Nhiều kênh 100 Hz; Vbat khoảng 10 Hz giữ mẫu; có gaps |
| RPM đo | Không có |
| Flying mass | 40.85 g theo cấu hình của dataset |

Paper mô tả 172 recording cho phạm vi benchmark rộng hơn. Không đổi con số repo 107 thành 172 để “khớp paper”. Đếm theo export/task, byte-unique và physical flight là ba việc khác nhau. Task 3 có các export PID/Mellinger khác; chưa được tự coi là các chuyến độc lập với root.

Một số controller labels trong notebook suy từ tên file; khi cần closed-loop replay phải xác minh controller, firmware, gains, input semantics và timing. Có log vị trí không có nghĩa đủ metadata tái dựng controller.

### 11.2 IDSIA — brushless

| Nội dung | Giá trị |
|---|---|
| Main CSV | 15: train 12, test 3 melon |
| Train families | Chirp 4, random 4, square 4 |
| Main samples | Train 55,599; test 19,497 |
| Test mỗi flight | 6,499 state samples; h50 có 6,449 within-flight windows |
| Main motor input | `m1_rads..m4_rads`: rotor speed **đo**, rad/s |
| Raw CSV subset đã dùng | 16 file, có command/eRPM/Vbat/setpoints |
| Đổi rotor speed | Trong exports đã đối chiếu: mechanical RPM = eRPM/6 |
| Mass trong baseline code | 0.045 kg; phải phân biệt thông số code với phép cân độc lập |

Dev cũng có các parquet exports khác. 16 CSV và 21 parquet là hai inventory khác; không tự gộp theo filename/family hoặc cho rằng là 37 flight độc lập. Raw đã resample 100 Hz; `m*_thrust` là command chuẩn hóa, không phải desired mechanical RPM.

Audit đã đối chiếu main là đoạn cắt raw: có trường hợp main `square_run1` tương ứng raw `square_run5`; raw square run1 không nằm trong main. Match cần raw identity, offset, correlation và hash. `torch_yaw` gần trùng thrust trong raw, không dùng như yaw torque ground truth.

### 11.3 Metadata chất lượng không đồng nghĩa loại cả flight

- PWM >65535: mask phần motor lỗi; không clip rồi coi mẫu đó là đo hợp lệ.
- Vbat bất thường sau landing: giữ prefix đủ điều kiện, không xóa cả chuyến vì suffix.
- C4 battery rep2 có nhiều gap 20 ms: giữ timestamp thật, ngăn windows/filter bắc qua gap.
- IDSIA velocity có trễ quan sát 0–20 ms so với đạo hàm vị trí; square có tỷ lệ residual lớn hơn. Phải tách hiện tượng preprocessing khỏi physical motor lag.
- Yaw/rotation excitation hạn chế: CI rộng là thông tin, không phải lý do lựa chọn model/test sau khi thấy số.

<a id="s12"></a>
## 12. Quỹ đạo nào dùng để làm gì và chia tập ra sao?

| Họ NanoBench | File/unique | Vai trò hiện tại của manifest |
|---|---:|---|
| multisine_sysid | 2/2 | calibration |
| linear_ramp | 4/4 | calibration |
| circle | 9/9 | calibration |
| oval | 9/9 | calibration |
| star | 9/9 | validation |
| staircase_climb | 1/1 | validation |
| random_waypoints | 2/2 | validation |
| hover_until_landing | 2/2 | validation; quan sát pin, chưa tự dùng fit nếu split chưa đổi |
| figure_eight | 8/8 | test |
| helix | 10/10 | test |
| lissajous | 2/2 | test |
| trefoil | 49/29 | test; duplicate giữ cùng split |

Đây là split theo họ của project, không phải mặc định tương đương split publication. Metadata cụ thể từng flight mới là hợp đồng: trajectory parameters, speed label, duration, controller, session, Vbat, mask và provenance.

Mốc excitation đã đọc: multisine khoảng 0.1–5 Hz; circle/oval và các tracking flights có nhiều speed regime, thường quanh 0.5/0.75/1 m/s. Không biến mọi label “medium” thành một số duy nhất mà không đọc YAML. Lissajous `3:2` là tỷ lệ tần số, không tự là 3 Hz và 2 Hz.

**Quy tắc split:**

1. Đơn vị là flight gốc/nhóm bản sao, không chia ngẫu nhiên từng dòng rồi gọi độc lập.
2. Fit tham số, normalization scale, model selection, DR range chỉ dùng phần được phép.
3. Validation dùng chốt thiết kế; final test chỉ chạy theo protocol đóng băng.
4. Kiểm raw/processed overlap; toàn bộ melon exports liên quan giữ ngoài fit.
5. Những test đã được xem trong EDA là benchmark công khai đã thăm dò; không gọi là blind test. Có thể dùng lại minh bạch với protocol mới đóng băng, nhưng không xóa lịch sử đã xem.
6. Nếu cần battery hover để fit M1, phải sửa manifest/version trước và công bố đổi split; không lén sử dụng validation như calibration.

**Tracking policy train/test là một split riêng:** task generator cho PPO dùng họ train và phân phối speed; sysID dùng logged input/output. Không đưa log test vào PPO chỉ vì nó cùng tên trajectory. Test phải kiểm cả họ quỹ đạo và mức tốc độ; muốn có speed chưa thấy thì chọn miền train/test thực sự không trùng, không train cả 0.5/0.75/1 rồi gọi 1 m/s là unseen speed.

<a id="s13"></a>
## 13. Trace chuẩn, mask và tiền xử lý

`xsim_core/trace.py` lưu một flight/rollout thành `.npz`: `d_<field>` cho data, `m_<group>` cho mask, `meta` là JSON. Không nối hai flight thành một chuỗi động lực học liên tục.

| Field | Shape | Frame / đơn vị |
|---|---|---|
| `t` | `(N,)` | Thời gian s từ đầu trace, giữ gap thật |
| `pos`, `vel` | `(N,3)` | World, m và m/s |
| `quat` | `(N,4)` | xyzw, body→world |
| `omega_b` | `(N,3)` | Body rad/s |
| `acc_b`, `gyro_b` | `(N,3)` nếu có | Specific force m/s²; gyro rad/s |
| `rotor_rpm` | `(N,4)` nếu có | Rotor speed đo/state, RPM |
| `rotor_cmd` | `(N,4)` nếu có | Đơn vị nguyên bản ghi trong metadata |
| `motor_voltage` | `(N,4)` nếu có | Effective PWM/65535 × Vbat |
| `vbat` | `(N,)` hoặc shape scalar-channel hiện hỗ trợ | V |
| `pos_sp`, `est_pos` | `(N,3)` nếu có | Setpoint và estimate world, m |

Nhóm mask hiện có: `mocap`, `imu`, `motor`, `vbat`, `setpoint`, `ekf`, `airborne`, `velocity`. `tr.valid("mocap", "motor")` là phép AND. Không có mask nhóm thì hàm hiện coi nhóm đó không hợp lệ; không suy là dữ liệu tốt.

### 13.1 Specific force và gravity

IMU accelerometer không trực tiếp bằng world acceleration. Với `g_W=[0,0,-g]`:

$$f_B=R^T(\dot v_W-g_W).$$

Hover thẳng đứng có world acceleration gần 0 nhưng accelerometer specific force gần `[0,0,g]`. Khi lấy residual drag, phải thống nhất gravity đã được loại ở đâu. Nếu dùng đạo hàm vận tốc trong body thay vì world còn có số hạng do frame quay; cách ít nhầm hơn là đạo hàm `v_W` rồi quay sang body.

### 13.2 Quy trình tiền xử lý phải lưu

1. Hash file đầu vào, ghi commit, flight identity, hardware, controller và nguồn từng kênh.
2. Xác minh timebase, đơn vị và frame; quan sát missing/zero-filled channels.
3. Dựng mask theo tín hiệu và ngữ cảnh. Mẫu motor hỏng không tự làm mọi kênh mocap hỏng.
4. Tách đoạn liên tục; xử lý quaternion sign continuity và normalization đúng.
5. Filter/đạo hàm trong từng đoạn; loại biên cửa sổ filter gần gap. Không filter xuyên NaN hoặc flight boundary.
6. Dùng một quy trình cho sim và thật; ghi loại filter, cutoff, order, window, causal/noncausal.
7. Lưu tỷ lệ mẫu trước/sau mask cho từng phép fit; không chỉ lưu một nhãn flight “clean”.

Savitzky–Golay và zero-phase filtering có thể dùng cho phân tích offline nhưng dùng thông tin tương lai. Nếu thuật toán dự kiến chạy online, cần estimator causal và kiểm lại. Không biến một con số fit sau lọc thành “độ trễ truyền lệnh thật” mà không phân tích pipeline.

### 13.3 Horizon 50 bước cần bao nhiêu mẫu?

Ở 100 Hz, h=50 là 0.5 s. Dự đoán từ `x[t]` tới `x[t+50]` cần **51 state samples** và 50 input intervals. Hàm v4 `valid_windows()` nhận **length theo số mẫu**, không phải horizon:

```python
from xsim_core.trace import Trace, valid_windows

# Ví dụ đường dẫn: thay bằng flight có thật trong manifest vừa regenerate.
tr = Trace.load("traces/idsia/melon_20251017_run1.npz")
H = 50
starts = valid_windows(tr, length=H + 1, groups=("mocap", "motor"))
# N=6499, không mask/gap: N-H = 6449 starts.
```

Một window không được chứa mẫu bị mask hoặc bắc qua gap. Input tại t được áp cho interval `[t,t+dt)`; phải ghi đó là pre-step hay post-step. `adapter.run()` trả T+1 states nhưng có T actions. Khi đóng trace cùng chiều dài, quy định terminal command/mask rõ; đừng thêm action 0 để vô tình tạo một step giả.

`State.vec()`/`adapter.run()` hiện lưu 13 motion fields; muốn đo M2a còn phải ghi rotor states và commands riêng. `from_adapter_run()` không tự khôi phục rotor speed đã mất.

<a id="s14"></a>
## 14. E2: cách nhận dạng từng cơ chế từ dữ liệu thật

**Đầu vào:** trace đủ provenance, split khóa, tín hiệu hợp lệ và model candidate định nghĩa trước. **Đầu ra:** tham số + ngữ cảnh + uncertainty + residual + kiểm ngoài fit; không chỉ một hệ số đẹp.

### 14.1 Thrust/pin

- IDSIA: rotor rad/s đo cho phép fit tổng lực theo `ΣΩ_i²`; kiểm exponent/miền vận hành. Có mass độc lập thì quy đổi gain acceleration sang kF.
- NanoBench: fit effective force từ PWM/Vbat. V4 cho thấy ε điện áp motor khoảng 1.665 trên 22 calibration flights và `u_hover≈2.954 V`; đây là số mô tả fit của snapshot, không mặc định đúng ở mọi pin/tải.
- Hover force bị ràng buộc bởi mg nên cần excitation tăng/giảm thrust để phân biệt đường cong. Phép ngoại suy T/W đến full voltage phải mang nhãn ước lượng.
- PWM log đã có cơ chế firmware bù pin trong phân tích hiện tại; không bù lần hai nếu đang dùng mapping sau bù.
- Điện áp khởi tạo/scale/fit thresholds phải lấy từ calibration. Quality rules trên test được áp nhất quán theo protocol, không chọn lại để loại các chuyến cho metric xấu.

### 14.2 Actuator M2 và delay M5

So ít nhất các candidate static map + first-order + dead time; cho phép τ tăng/giảm khác nhau nếu dữ liệu kích thích đủ. Quét d/τ trên train, kiểm trên flight khác, giữ bản đồ loss/CI để thấy coupling. 100 Hz không hỗ trợ tuyên bố độ chính xác dưới 1 ms chỉ vì grid search có bước nhỏ.

Đáp ứng command→RPM từ raw brushless là dynamics hiệu dụng của motor/ESC/processing đang đo. Setpoint vị trí→position là đáp ứng closed-loop, không phải network delay. Với NanoBench, command→angular acceleration còn lẫn inertia, controller/log clock và filter: ghi effective response, không tự gán toàn bộ 40 ms cho rotor.

### 14.3 Rotation M3/M3b

Fit angular acceleration theo rotor forces/differentials; kiểm các số hạng rigid-body, rotor derivative và timing. Cần excitation độc lập đủ để hệ số không chỉ bù cho nhau. Nếu Jz không biết thì kết quả là gain như kM/Jz; muốn tách kM cần thêm thông tin độc lập.

Audit trước ghi nhận một số giá trị Jz/kM trong mô tả paper và baseline code IDSIA khác nhau cỡ hệ số 10. Vì vậy không chọn một số chỉ vì nó có nhiều chữ số: giữ cả hai nguồn, kiểm unit/mapping/version và tác động dự đoán trước khi khóa. `mass = 0.045 kg` trong baseline code cũng là giả thiết mô hình, không thay bằng chứng cân đúng xe as-flown.

KB mới có yaw R² khoảng `0.435→0.838` train khi thêm rotor-derivative regressors; test khoảng `0.159→0.664`. Đây là bằng chứng quan sát mạnh hơn mô hình yaw đơn giản trước đó, **chưa là phép chứng minh nhân quả trên drone thật**. R² one-step tốt không bảo đảm rollout 50 bước ổn; xem mục 27.

### 14.4 Drag M4

Tính specific force body; trừ thành phần thrust/known effects theo model rồi fit residual theo air-relative velocity. So linear, rotor-dependent, và quadratic khi có bằng chứng. Fit theo trục/flight/speed bins; kiểm residual theo speed, tilt, voltage và trajectory.

Trong snapshot v4: NanoBench calibration IMU c_x khoảng 0.389 1/s, Vicon khoảng 0.426 1/s; IDSIA train c_x khoảng 0.361 1/s nhưng melon diagnostic khoảng 0.163 1/s. Không lấy trung bình để che chênh lệch. Kiểm coverage, wind, filter/time alignment, thrust/attitude errors và model form. Chênh lệch này chưa được giải thích hoàn toàn.

### 14.5 Ground effect M6

Cần cùng RPM, height chuẩn theo rotor plane/floor, quasi-static hover, không chạm đất và nhiều h/R. Dữ liệu cất/hạ cánh thấp hiện chưa đáp ứng; ghi N/A ở fingerprint thật. Có thể can thiệp trong sim với mức khai báo trước, nhưng đó là sensitivity simulation.

### 14.6 Uncertainty và kiểm nhận dạng

Ưu tiên bootstrap **theo flight** hoặc block phù hợp, không coi mọi dòng 10 ms là độc lập. Báo sensitivity với filter, clock và mask. Hệ số đổi dấu/lệch lớn qua flights là kết quả cần trình bày. N/A có thể vì thiếu kênh, thiếu excitation, tham số không tách được hoặc mô hình sai; ghi đúng lý do.

<a id="s15"></a>
## 15. E3: fingerprint có nghĩa gì và phải đo thế nào?

Fingerprint là tập feature đáp ứng đo bằng một quy trình, không phải “sim score” chung bất kỳ. Mỗi ô cần khóa:

```text
vehicle profile / parameter version / simulator & engine / code commit
controller & available reference information / input interface
stimulus trace / speed / altitude / voltage / initial state
sampling & preprocessing / mask / feature definition / fit split / uncertainty
```

Ví dụ schema thiết kế cho một feature:

```yaml
feature_id: actuator.command_to_rpm.tau_up
input_semantics: mechanical_rpm_setpoint
output_semantics: actual_mechanical_rpm
unit: ms
vehicle_profile: TBD
stimulus: step_plus_10pct_from_hover
estimator: declared_first_order_delay_fit
fit_scope: calibration_only
value: null
uncertainty: null
availability_reason: not_run_yet
```

Schema trên là ví dụ thiết kế, chưa là file config đã có trong source. Muốn đối chiếu raw IDSIA normalized command với command RPM, cần nêu mapping/linearization và miền vận hành; không đổi tên input để coi chúng tự giống nhau.

Một normalized difference có thể dùng:

$$D_{k,s}=(f_{k,s}-f_{k,real})/\sigma_k.$$

Scale `σ_k` phải lấy từ calibration hoặc thang vật lý khai báo trước, cùng definition cho mọi sim, xử lý scale rất nhỏ/0 có quy tắc. Chỉ tính khi hai bên hợp lệ; nếu uncertainty lớn phải thể hiện. Không gán missing=0 và không chọn scale từ test.

Fingerprint gần nhau không xác định duy nhất cơ chế: nhiều model khác nhau có thể tạo đáp ứng giống trong một miền hẹp. Hai sim đồng ý cũng có thể cùng sai. E5 và E7 trả lời các câu hỏi bổ sung, không thay thế nhau.

Output E3 nên có: bảng raw features; bảng D và CI; mask availability; stimulus/coverage plots; registry capability native/matched/intervention; mọi version/config. Native và matched báo riêng. Atlas v4 hiện là **KB thăm dò**, chưa tự là E3 hoàn chỉnh.

<a id="s16"></a>
## 16. Controller, mixer và hai cấp lệnh RPM/CTBR

```mermaid
flowchart LR
    O[Observation + reference] --> P[PPO policy]
    P --> A1[A1: 4 RPM commands]
    P --> A2[A2: thrust + body-rate commands]
    A2 --> R[P-rate controller]
    R --> M[Mixer + inverse thrust map + limits]
    M --> PL[Actuator + rigid body + aero]
    A1 --> PL
    REF[Reference trajectory] --> C[Mellinger baseline]
    C --> M
    PL --> O
```

### 16.1 Mellinger baseline

Mellinger là geometric tracking controller, dùng state/reference để tạo yêu cầu thrust/attitude/torque theo stack. Port NumPy hiện có đi qua hàm từ Crazyflow/firmware; parity kiểm các hàm với implementation JAX. Nó là baseline cổ điển, không được PPO “train” và không tự là nhánh CTBR của PPO.

Khi so với PPO phải ghi Mellinger có reference position, velocity, acceleration/feedforward hay chỉ position. P0/EDA đã cho thấy thông tin tham chiếu làm sai số đổi mạnh. Parity machine precision không chứng minh gain phù hợp mọi actuator/mass.

### 16.2 P-rate controller của CTBR

Code hiện dùng:

$$\tau=J_{calib}\,[K_\omega\odot(\omega_{cmd}-\omega_B)],\quad K_\omega=(8,8,4).$$

Controller chạy 500 Hz, mixer chuyển thrust/torque sang rotor commands. K được chọn trên mô hình tham chiếu có motor lag, rồi dùng chung. Trong môi trường có disturbances/model errors, P thuần không được bảo đảm sai số tĩnh bằng 0; phải đo tracking và saturation.

**Thông tin đích:** mixer hiện biết motor yaw sign của plant đang bay kể cả src-calib. Đây là giả định deployment: firmware biết cấu hình motor. CTBR vì thế có thêm lợi ích của low-level controller và kiến thức phần cứng; không diễn giải toàn bộ lợi thế là do neural policy tự học chirality.

### 16.3 Calib và plant khác nhau

- `src-calib`: giữ mass/hover/thrust-map calibration từ source theo code; physical plant vẫn là target. Yaw sign mixer hiện lấy từ target.
- `tgt-calib`: sử dụng calibration của target trong action decode/mixer.
- `matched`: profile chung có thể làm hai cách gần nhau ở một số trường, nhưng khác nonlinear laws hoặc bounds vẫn phải kiểm.

Ở RPM trực tiếp, không có P-rate/mixer cứu các khác biệt motor order/chirality. Ở CTBR, low-level loop có thể hấp thụ sai khác. Phải báo cấp lệnh cùng performance, effort/saturation và giả định thông tin.

<a id="s17"></a>
## 17. Thuật toán chính PPO: train cái gì, bằng dữ liệu nào?

**[CODE] PPO của Stable-Baselines3** là thuật toán chính. Actor chọn action; critic ước lượng value để huấn luyện. Các transition `(obs, action, reward, next_obs, done)` được lấy từ simulator đang train. Log NanoBench/IDSIA dùng nhận dạng/đánh giá trong thiết kế này, không tự được đưa vào PPO như supervised demonstrations.

PPO sử dụng policy-ratio clipping để giới hạn cập nhật quá lớn. Một dạng objective:

$$L^{clip}=E[\min(r_t A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t)].$$

`A_t` là advantage; tỷ số `r_t` ở đây là likelihood ratio, không phải reward. Critic loss, entropy và GAE cũng ảnh hưởng. Nguồn thuật toán: [PPO, Schulman et al.](https://arxiv.org/abs/1707.06347). Giữ PPO cố định giúp so plant/action, thay vì lẫn thêm thay đổi thuật toán.

| Hyperparameter v4/P0 | Giá trị trong code |
|---|---|
| Actor / critic hidden layers | `[64,64]`; activation Tanh theo SB3 policy hiện dùng |
| Learning rate | `3e-4` |
| `n_envs` | Default 8 |
| `n_steps` mỗi env | 256 |
| Samples/rollout | 8×256 = 2048 khi dùng default |
| Batch size | 64 |
| Epoch/update | 10 |
| Gamma / GAE lambda | 0.99 / 0.95 |
| Clip range | 0.2 |
| Normalize | Obs có; reward không; obs clip=10 |
| Evaluation | Deterministic policy |
| Device theo runner train hiện tại | CPU; torch threads=1 |

Đổi `n_envs` làm đổi rollout batch và learning dynamics, không chỉ tốc độ. Các defaults không ghi trong `PPO_KW` vẫn phụ thuộc version SB3; log effective configuration/version trước pilot.

PPO trong paper Crazyflow là pipeline JAX/GPU với cấu hình khác; thời gian giây trong paper không phải runtime SB3/CPU của nhóm. BPTT cần differentiable dynamics; chưa làm thuật toán chính để so đồng nhất cả ba backend.

`DummyVecEnv` hiện chạy env tuần tự trong một process. Tám env không đồng nghĩa tám lõi chạy song song. Vector hóa Crazyflow nhiều world và process parallel là hạng mục tối ưu cần kiểm parity/thời gian riêng.

<a id="s18"></a>
## 18. Env hiện có và env tracking cần xây

### 18.1 Env hover đang chạy được

- State observation 22 chiều: `[p-p_ref (3), v_W (3), vec(R) (9), ω_B (3), previous_action (4)]`.
- Reference cố định `(0,0,1)` m; episode 10 s.
- Policy 100 Hz; adapter/controller 500 Hz; physics 1000 Hz. Một policy step = 5 adapter steps = 10 physics steps.
- Controller frequency phải chia hết cho policy frequency theo assertion hiện tại; ví dụ 500/100 = 5.
- Init: position quanh reference ±0.5 m, z≥0.5 m; velocity ±0.2 m/s; attitude ±10°; angular rate 0; rotor state ở hover nếu có.

**Action decode hiện tại:**

```text
RPM:   u_i = u_hover_calib * (1 + 0.2*a_i)
CTBR:  T   = m_calib*g*(1 + 0.4*a_0)
       ωcmd = (6,6,3) * a_[1:4] rad/s
a_i trong [-1,1]
```

**Reward hover hiện tại:**

$$r=e^{-\|e_p\|/0.3}+0.1R_{33}-0.005\|\omega_B\|^2-0.05\|a_t-a_{t-1}\|^2,$$

crash → reward −10. Crash nếu z<0.05 m, tilt>80° hoặc position error>2 m. Các điều kiện này không tự là ngưỡng tracking final.

### 18.2 Tracking contract đề xuất

Phải có reference generator trả `p_ref(t)`, và nếu dùng thì `v_ref/a_ref/yaw_ref`. Không thể biến hover actor cũ thành tracking actor bằng cách đổi tên task.

Đề xuất observation có error hiện tại, velocity theo convention chốt, R, ω, K=10 future reference points cách 0.1 s và 3 action history. **Nếu** mỗi future point chỉ có position 3D thì tổng dự kiến `3+3+9+3+30+12=60` chiều; thêm velocity/heading thì đổi. Số 60 là ví dụ contract, không phải checkpoint đã tồn tại.

Action history 3 bước ở 100 Hz chỉ phủ 30 ms; actuator response có thể dài hơn nhiều. Pilot phải kiểm history/rotor-state observability, có thể cần history dài hơn hoặc recurrent policy. Không mặc định 3 action làm hệ trở thành Markov. Nếu critic có privileged rotor state còn actor không có, phải khai báo rõ thay đổi so với actor-critic đối xứng hiện tại.

**Các việc I cần implement:**

1. Reference generator, sample task/speed/phase, boundary và episode horizon theo chu kỳ.
2. Obs/action schema với dimension/order/units và normalization.
3. Reward tracking versioned, chốt trước pilot theo task; tuning chỉ trên tập được phép, không tune từng sim theo test.
4. Evaluator riêng cho tracking: success, window, crash, hoàn tất và reference timebase.
5. Saturation/feasibility logging, controller baseline và cùng thông tin tham chiếu.
6. Tests đổi dt/frequency, seed-paired init, future-reference timing, action-history reset và reference continuity.

Mốc dự kiến: train circle/oval/linear ở nhiều speed; test figure-eight/helix/lissajous/trefoil và speed extrapolation đã định nghĩa. Open-loop instability, giới hạn T/W và wind phải phản ánh trong difficulty, không giải quyết bằng đổi metric sau khi thấy thất bại.

**Termination/truncation:** crash là terminal failure. Dừng vì external time limit cần xử lý truncation/bootstrapping đúng; nếu horizon là phần của finite-horizon task thì state/observation cần chứa thông tin thời gian phù hợp để giữ tính Markov. Không gộp hai nhãn thành `done` rồi bỏ terminal observation. SB3 VecEnv tự reset có semantics riêng; evaluator phải lưu state cuối trước reset. Nguồn: [Gymnasium time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).

<a id="s19"></a>
## 19. Roadmap A–P: đầu vào, việc làm, output và cổng

| Stage | Việc / output | Gate / quan hệ |
|---|---|---|
| A | EDA 5 materials, design questions | Nguồn/đơn vị/ý nghĩa được ghi; hướng nghiên cứu rõ |
| B | Adapter 3 sim, convention, controller, hover env | G1; hiểu cả expected failures |
| C | P0 6 policy hover và visualization | Pipeline train/export/eval chạy; không kết luận đa seed |
| D | 6 notebook KB | Đủ execution, output provenance, assertions và coverage |
| E | Sửa audit infrastructure | Test cũ và regression; resume/evaluator đúng contract |
| F | E1: trace + split manifest | G2 + các giới hạn validator đã ghi |
| G | Colab đủ 3 sim | G1 strict, parity, KB output |
| G4 | v4 sau review | Kết quả lưu riêng; các việc tồn ở mục 5 còn cần theo dõi |
| I0 | Chốt profile và matched tối thiểu | Trước E3-matched; không phụ thuộc hoàn tất tracking |
| H | E2 + E3 | Mỗi feature có số/CI hoặc N/A/lý do; protocol không rò test |
| I | Tracking env, shared baseline, pilot | G3-tracking; ngân sách và feasibility được kiểm |
| J | Preregistration | Commit trước E4; khóa analysis/threshold/folds |
| K | E4 30 policy | Đủ run/cell, uncertainty theo train seed |
| L | E5 can thiệp và E7 fidelity | Paired effects và held-out prediction |
| M | E6 DR và E8 robustness | Target không bị sửa; ngân sách công bằng |
| N | Phân tích | Kết luận đúng prereg và phạm vi bằng chứng |
| O | Literature/viết paper | Claim–evidence và review; novelty check nhanh đã làm trước J |
| P | Release/nộp | Repro instructions, manifest, license/source review, build/anonymity |

E2 có thể nhận dạng hai hồ sơ riêng khi I0 chưa hoàn tất; E3-matched mới cần I0. E7 dựa vào H và replay implementation, có thể chạy trước khi E4 xong; không cần chờ policy mới để đo fidelity. Đây là quan hệ kỹ thuật, không nên biến mọi stage thành chuỗi chờ không cần thiết.

### 19.1 I0 cụ thể: làm xong phải giao gì?

- Một profile có ID/version, nguồn từng tham số, unknown/prior/fit và miền uncertainty.
- Cả ba adapter đọc được profile; thay mass/J/geometry/model coefficients phải thực sự vào dynamics, không chỉ sửa `DroneParams` của controller.
- Test reset roundtrip, hover equilibrium, từng motor tạo đúng trục/sign, static force/torque, timebase và actuator initial state.
- Bảng remaining differences: cái gì đã matched, cái gì là can thiệp/biến nghiên cứu.
- Nếu chỉ match hover mà chưa match force curve, ghi matched nominal; không gọi là engine-only benchmark.

### 19.2 H cụ thể: output tối thiểu

`fit_manifest`, `mechanism_registry`, `feature_definitions`, `stimulus_manifest`, tham số theo flight + CI, residual/sensitivity plots, fingerprint raw/normalized, availability mask và run manifest. Các tên này là artifact đề xuất; implementation/format nhóm chọn rồi khóa, không giả vờ đã có sẵn tất cả trong v4.

<a id="s20"></a>
## 20. Pilot tracking và preregistration: chốt trước đợt train lớn

Pilot dự kiến `3 sim × 2 action × 1 seed = 6 run`. Nó trả lời: task có học được, action envelope có khả thi, normalization/obs/reference có lỗi không, reward có động lực đúng không, rollout có ổn định số, tốc độ thực tế và ngân sách đủ không.

Pilot được dùng sửa thiết kế trên **development tasks**, không lựa checkpoint theo sim đích test. Sau thay đổi reward/obs/profile/algorithm, tăng version và ghi pilot nào thuộc version nào. Chưa đạt pilot không được gọi chạy 30 seed là cách chữa pipeline.

Preregistration J cần chốt:

- Primary/secondary metric theo từng RQ; direction “cao tốt/thấp tốt”.
- Success/crash/coverage/window, xử lý NaN/failure và invalid-run.
- Train/validation/test tasks, speeds, hardware profiles, seed lists.
- Training budget, checkpoint selection và stop rule; CPU/GPU/JIT settings.
- Source/target calibration và thông tin mixer được biết.
- Các cơ chế, mức can thiệp và interaction pairs; thế nào là effect thực tiễn.
- E6 fold, anchor nguồn, model selection, top-k và DR range chỉ từ phần được phép.
- Đơn vị thống kê, paired comparisons, bootstrap và điều chỉnh nhiều giả thuyết.
- Những gì sẽ công bố khi kết quả âm, run lỗi hoặc cơ chế N/A.

Không lấy H/E5 trên toàn bộ target rồi mới gọi lựa chọn DR là held-out. Các thay đổi sau prereg có thể cần thiết, nhưng phải gắn nhãn exploratory và không xóa protocol cũ.

<a id="s21"></a>
## 21. E4: chiến dịch baseline tracking và ma trận 3×3

**Thiết kế hiện tại:** 3 source simulators × 2 action interfaces × 5 training seeds = **30 policy** cho một phân phối task train đã chốt. Mỗi policy đánh giá ở cả 3 target. Trong một cặp hardware/config/action/calibration, hàng là source training, cột là target evaluation.

```text
                  Eval PyBullet    Eval MuJoCo    Eval Crazyflow
Train PyBullet        A→A              A→B             A→C
Train MuJoCo          B→A              B→B             B→C
Train Crazyflow       C→A              C→B             C→C
```

Hai action tạo hai bộ matrix, không gộp chúng thành một policy. Thêm speed/task/config/seed là thêm chiều phân tích, không đổi tên “3×3” để che số điều kiện.

**Evaluation phải paired:** cùng reference trace, phase, initial position/velocity/attitude, disturbance realization và mask test giữa các target phù hợp. Seed training và seed condition đánh giá là hai trường riêng. Năm mươi episode không thay thế năm seed train.

**No hidden adaptation:** policy/normalization đóng băng; low-level calibration theo chế độ đã khai báo; không fine-tune ở target rồi gọi zero-shot. Source-trained normalization đi cùng actor. Checkpoint cuối theo budget là mặc định hiện tại; muốn early selection cần rule chỉ nhìn source validation.

**Baselines:**

- B1: native deployment/P0 là mốc lịch sử; hover và tracking không cùng task nên không so RMSE trực tiếp để nói học tracking tốt hơn.
- B2: Mellinger chung trên cùng references/profile, công bố feedforward/gain.
- In-target policy `π_t`: trần tham chiếu học trực tiếp trên target với cùng budget; không phải optimal control thật.

**Gate E4:** đủ run theo manifest, không thiếu cell silently, mỗi cell có success/failure và uncertainty theo seed; source diagonal đạt mức đã khai báo để tránh chỉ đo policy chưa học. Nếu một sim khó học trong cùng budget, báo đó là training/optimization gap bên cạnh transfer gap, không tự tăng riêng budget rồi gộp.

**Phải làm rõ trước J:** “50 điều kiện đầu” là tổng cho một task distribution hay 50 cho mỗi family×speed? Hai cách có ngân sách evaluation rất khác; lưu danh sách trial IDs cụ thể.

<a id="s22"></a>
## 22. E5: can thiệp và diễn giải nguyên nhân trong sim

Giữ policy, observation normalization, reference, IC và action interface cố định; đổi một thành phần plant target. Mức thay đổi lấy từ calibration uncertainty hoặc sensitivity grid khai báo trước. Không train lại policy cho từng ô ablation nếu câu hỏi là độ nhạy policy đóng băng.

Ví dụ interventions:

- Thêm/bớt rotor response với initial rotor state đúng.
- Bật/tắt drag; so model forms ở cùng miền speed.
- Thay thrust curve nhưng công bố có giữ hover/bounds hay không.
- Quét yaw gain/rotor inertia; tách sửa convention khỏi sửa dynamics.
- Thêm command delay, observation delay theo kênh.
- Quét ground effect theo height ở điều kiện kiểm soát; real feature vẫn N/A nếu thiếu dữ liệu.

Đổi thrust curve có thể đồng thời đổi hover và T/W. Đổi mass mà không sửa inertia/hover/gains gây nhiều tác động; phải gọi đó là can thiệp cấu hình, không “chỉ đổi drag”. Bug-fix experiments và physically plausible parameter experiments nên có nhãn riêng.

Với score M “cao hơn tốt hơn”, ví dụ success hoặc −RMSE:

$$Gap_{s\to t}=M(\pi_t\text{ on }t)-M(\pi_s\text{ on }t).$$

**Quan trọng:** nếu cùng thay target, performance của cả `π_t` và `π_s` đều đổi. Vì thế báo thêm:

$$\Delta M_s=M(\pi_s,t_{with\ k})-M(\pi_s,t_{without\ k}).$$

`ΔGap` là thay đổi relative gap, không riêng sensitivity của source policy. Đóng băng cả policy tham chiếu; ghi target variant mà mỗi policy được đánh giá. Không dùng metric failure-truncated như thể mọi trajectory có cùng horizon.

Interaction của hai cơ chế có thể đo bằng difference-in-differences:

$$I_{kl}=M(1,1)-M(1,0)-M(0,1)+M(0,0).$$

Cần cùng mức/IC và CI paired. Chọn một số cặp có lý do như thrust×delay, rotor×reaction torque; không chạy mọi tổ hợp rồi chỉ công bố cặp đẹp. Causal claim chỉ trong can thiệp được mô phỏng; sự nhất quán với log thật giúp tăng plausibility, không chứng minh nguyên nhân crash thật.

<a id="s23"></a>
## 23. E6: cải thiện transfer bằng DR, kiểm bằng leave-one-simulator-out

**Domain randomization (DR)** là lấy mẫu tham số plant trong lúc train. Policy học trên một phân bố plant thay vì đúng một bộ số. DR không tự sửa quy ước motor/quaternion và không đảm bảo phân bố lấy mẫu đúng phần cứng.

| Nhánh | Thay đổi khi train | Mục đích |
|---|---|---|
| No DR | Một plant nguồn cố định | Mốc cơ sở |
| Uniform DR | Randomize bộ tham số định trước, cùng quy tắc độ rộng | Đối chứng cách randomize rộng |
| Targeted DR | Randomize cơ chế được chọn và miền có cơ sở | Kiểm lợi ích của thông tin cơ chế |
| Multi-sim | Huấn luyện trên hai simulator nguồn | Đối chứng đa dạng nguồn |

Uniform DR phải được định nghĩa bằng công thức: tham số nào, đơn vị nào, khoảng nào, độc lập hay tương quan, đổi mỗi episode hay mỗi bước. “±20% mọi thứ” không áp dụng thẳng cho delay bằng 0, dấu quay motor hay tham số có thể làm plant bất khả thi. Kiểm `m > 0`, inertia xác định dương, thrust đủ hover và miền actuator trước khi chấp nhận mẫu.

**Ba fold LOSO:**

1. Train bằng thông tin cho phép từ PyBullet + MuJoCo; để Crazyflow ngoài.
2. Train bằng PyBullet + Crazyflow; để MuJoCo ngoài.
3. Train bằng MuJoCo + Crazyflow; để PyBullet ngoài.

Trong mỗi fold phải quyết định trước sim nguồn làm anchor cho no/uniform/targeted DR. Đây đang là **[TBD]**, không chọn anchor sau khi nhìn success trên target. Có thể chọn một nguồn theo quy tắc cố định hoặc chạy đủ cả hai, nhưng phương án thứ hai tăng ngân sách.

**Ngăn leakage:** không lấy ranking E5 đã sử dụng target để chọn top-k cơ chế cho chính fold đó; không dùng fingerprint/fit từ target để đặt miền DR hoặc chọn checkpoint. Dùng hai nguồn, calibration thật thuộc split cho phép và quy tắc chọn đã khóa. Một hồ sơ xe chung được công bố trước là kiến thức bài toán; việc tối ưu theo kết quả target là việc khác.

Nhóm đã xem cả ba simulator ở setup nên không nên gọi target là “vật lý chưa từng được biết tới”. Tuyên bố chính xác là **để ngoài quá trình tối ưu/tuning của fold**. E5 trên cả ba nguồn có thể trình bày như phân tích mô tả riêng; không dùng nó bí mật để thiết kế LOSO.

**Ngân sách dự kiến:** CTBR, 3 fold × 3 chiến lược DR/multi-sim × 3 seed = **27 lượt train mới**. No DR có thể lấy từ E4 chỉ khi anchor, task, matched profile, số bước, checkpoint rule và mọi hyperparameter trùng protocol. Nếu không trùng, phải train thêm và cập nhật budget. Multi-sim chia **tổng** transitions bằng các nhánh kia, không được gấp đôi vì có hai sim.

Đánh giá policy đóng băng trên target nguyên trạng theo protocol, cùng bộ IC/quỹ đạo/nhiễu. Dành riêng một tập validation trong nguồn để tuning; số lượt tuning cũng phải tương đương. Báo từng fold và worst fold, không chỉ mean có thể che một simulator thất bại.

<a id="s24"></a>
## 24. E7: đối chiếu dữ liệu thật bằng prediction/replay

### 24.1 Ba phép thử khác nhau

| Phép thử | Đầu vào | Đo được | Không suy ra được |
|---|---|---|---|
| One-step / multi-step prediction | Trạng thái đầu đo được + chuỗi input thật | Sai số dự đoán theo horizon | Policy mới bay thật được |
| Open-loop replay dài | Khởi tạo một lần, chạy input đã log | Drift và sensitivity tổng hợp | Closed-loop controller tương đương |
| Closed-loop reference replay | Chạy đúng controller theo reference/observation | Plant + controller pipeline | Kết quả bay thật nếu controller/latency không khớp |

Một rollout 0.5 s ở 100 Hz có **50 khoảng chuyển tiếp và 51 mẫu trạng thái**. Đánh giá h = 1, 10, 50 tương ứng khoảng 0.01, 0.1, 0.5 s nếu sampling đã chuẩn 100 Hz; thêm đường cong h = 1…50 để không giấu lỗi ở giữa. Horizon dài chỉ có ý nghĩa khi input, initialization và mask được quy định như nhau.

### 24.2 Thủ tục một cửa sổ

1. Chọn start index từ manifest split, đủ mask hợp lệ cho toàn cửa sổ, không bắc qua flight/gap.
2. Nạp `p, v, R, omega` ở thời điểm đầu; nêu cách khởi tạo rotor state và mọi hidden state.
3. Nạp input ở đúng thời điểm tác dụng; chỉ dùng delay được fit trên calibration/train.
4. Tích phân liên tục đến các horizon; **không reset về ground truth giữa các bước** của phép multi-step open-loop.
5. Tính lỗi từng cửa sổ; tổng hợp theo flight rồi theo split, giữ số mẫu/flight và lý do loại.
6. Chạy cùng cửa sổ cho naive và các mô hình đối chứng; lưu prediction hoặc đủ dữ liệu tái dựng metric.

**IDSIA có hai đường hợp lệ, trả lời hai câu hỏi khác nhau:**

- Dùng **RPM đo** làm input cho mô hình rigid-body: đo phần dynamics sau actuator. Không thêm motor lag từ command vào RPM đã đo rồi gọi đó là plant đầy đủ; làm vậy lọc actuator hai lần.
- Dùng **raw command** và mô hình actuator để dự đoán RPM rồi state: đo pipeline command → rotor → rigid body. Phải xác nhận mapping raw–main, clock, eRPM/6 và state rotor đầu.

**NanoBench:** dùng PWM/pin và voltage mapping đã xác định. Vì thiếu RPM đo, chỉ có thể kiểm effective actuator/thrust theo giả thiết; không tuyên bố đã tách được từng khối PWM → RPM → thrust. PWM sau bù pin không tự giống command trước bù; document đường tín hiệu.

Rotor state đầu có thể lấy từ RPM đo, từ lịch sử input trước cửa sổ hoặc từ trạng thái cân bằng với burn-in. Không dùng dữ liệu tương lai sau điểm bắt đầu để suy hidden state nếu bài toán không cho phép; ghi ảnh hưởng của cách khởi tạo và burn-in. Dùng cùng quy tắc ở train và test.

### 24.3 Đồng bộ và closed-loop

Delay fit trên calibration được đóng băng. Chọn dịch thời gian riêng cho từng test trajectory để metric đẹp là **oracle alignment**, chỉ báo như phân tích chẩn đoán bên cạnh metric chính. Ví dụ lỗi giảm sau dịch 520 ms có thể do lệch clock, controller/plant, reference phase hoặc khởi động, chưa phải đo được chính xác transport delay 520 ms.

Muốn closed-loop replay cần đúng controller, gains, feedforward, yaw rule, estimator, sampling, saturation, initial state và firmware semantics. Thiếu một mắt xích thì đánh dấu **approximate replay** hoặc N/A. Không dùng cột `des_*` mặc nhiên làm bằng chứng đã tái dựng controller thật. Kết quả E7 là **real-log validation**, chưa phải sim-to-real deployment của PPO.

<a id="s25"></a>
## 25. E8: kiểm độ bền với nhiễu và sai lệch plant

Các dải sau là **[THIẾT KẾ]**, cần khóa tại J và kiểm khả thi, chưa phải thí nghiệm đã chạy:

| Nhiễu | Dải dự kiến | Cần ghi thêm |
|---|---|---|
| Gió | 0–1 m/s | Hướng, profile thời gian, seed, mô hình lực theo relative airspeed |
| Xung lực | 0.02–0.05 N·s | Thời điểm, hướng, vị trí tác dụng và thời gian phân bố xung |
| Khối lượng | ±20% | Cập nhật inertia hay chỉ m, actuator có giữ nguyên không |
| Command delay | 0–60 ms | Delay cố định hay jitter, nội suy/queue, clock áp dụng |

Gió là vận tốc không khí, không phải lực N; phải có mô hình đổi relative velocity thành force. Xung `I` N·s trải trong `Delta t` s cần lực `F = I/Delta t` N. Thay physics dt mà giữ nguyên force một bước sẽ thay impulse, làm so sánh sai.

Giữ common IC, reference, disturbance realization khi so policy. Thay khối lượng target mà vẫn để action calibration lấy khối lượng mới sẽ cung cấp thêm thông tin cho controller; nếu có, gọi rõ target-calibrated và báo cùng nhánh không cập nhật calibration. Với mỗi policy lưu cả thông số plant thật và thông số controller đang biết.

Đo success, full-horizon/failure-aware tracking error, saturation, recovery time và thời gian đến thất bại. Định nghĩa recovery bằng việc trở lại một error band trong một khoảng dwell time, không chỉ đi ngang qua band một frame. Episode chưa crash là dữ liệu **right-censored** cho time-to-failure; không gộp nó thành crash ở cuối episode.

Không cần mọi tổ hợp nhiễu ở bản đầu. Bắt đầu one-factor-at-a-time, sau đó vài tổ hợp có giả thuyết. Mỗi tổ hợp thêm phải đi vào manifest và compute budget.

<a id="s26"></a>
## 26. Metric chung: công thức, đơn vị, chiều tốt và cách xử lý thất bại

Một benchmark thống nhất cần cùng **task, vehicle scope, input/observation, clock, split, failure rule, evaluator và thống kê**. Không cần ép prediction, control và compute thành một điểm duy nhất.

Đặt `e_t = p_t - p_ref,t`, số mẫu hợp lệ N, đơn vị vị trí m. Với prediction đặt `e_(j,h) = p_hat_(j,h) - p_(j+h)` tại start j. Trong bảng, `norm2(x)` là Euclidean norm của vector x. Ghi rõ lấy norm vector hay MAE từng tọa độ: hai cách khác nhau hệ số và ý nghĩa.

| Metric | Định nghĩa/diễn giải | Đơn vị; tốt hơn |
|---|---|---|
| Position RMSE | `sqrt(mean_t(norm2(e_t)^2))` | m; thấp |
| ADE / mean Euclidean error | `mean_t(norm2(e_t))` | m; thấp |
| P95 / max error | Phân vị 95% / lớn nhất của `norm2(e_t)` | m; thấp |
| Velocity RMSE | Thay vị trí bằng velocity và reference velocity | m/s; thấp |
| Attitude error | `acos(clip((trace(R_ref^T R)-1)/2,-1,1))` | rad hoặc degree; thấp |
| Yaw error | Sai số góc wrap về `[-pi,pi]` | degree; thấp; không thay full attitude |
| Prediction MAE_p(h) | Theo định nghĩa benchmark, thường mean Euclidean norm trên start j; kiểm code | m; thấp |
| Cumulative prediction MAE | `sum_(h=1..H) MAE_p(h)`; **không phải trung bình** | m với tổng rời rạc; thấp |
| Relative prediction ratio rho(h) | `MAE_model(h)/MAE_naive(h)` trên cùng cửa sổ | Không đơn vị; thấp; <1 tốt hơn naive |
| Success rate | Episode thỏa đầy đủ tiêu chí success / tổng episode | %; cao |
| Crash rate | Episode thỏa crash predicate / tổng episode | %; thấp |
| Failure-aware error | Error trên đủ horizon theo quy tắc đã khóa sau crash | m; thấp, kèm định nghĩa penalty |
| Saturation fraction | Tỷ lệ command đạt/ngang biên với tolerance định trước | %; thấp thường tốt, nhưng tùy task |
| Action variation | `mean(norm2(a_t-a_(t-1))^2)`, nêu sampling và scaling | Action²; thấp không tự đồng nghĩa tracking tốt |
| Recovery time | Từ disturbance tới đạt error band đủ dwell | s; thấp, kèm tỷ lệ không recover |
| Time-to-failure | Thời gian tới crash/event, giữ censoring | s; cao |
| Transfer gap | Khác biệt với policy tham chiếu in-target trên cùng target | Theo score; cần quy ước dấu |
| Throughput / SPS | Số **policy transitions** train / thời gian đo | transition/s; cao |
| RTF | Thời gian mô phỏng / wall time, nêu workload/batch | Không đơn vị; cao |
| Inference latency | Thời gian policy/action, nêu batch và hardware | ms; thấp |

`sum_h MAE` nếu nhân thêm `Delta t` trở thành xấp xỉ tích phân với đơn vị m·s và giá trị khác. Không thay tên/công thức giữa các bảng. Để tái lập paper, dùng đúng metric upstream bên cạnh metric nội bộ được định nghĩa rõ.

Attitude theo Euler từng trục không tương đương geodesic SO(3); wrap yaw không chữa singularity pitch. Không lấy trung bình quaternion trực tiếp từng thành phần để tạo ground truth orientation.

### 26.1 Success/failure trong code hover hiện tại

- Episode danh định 10 s, policy 100 Hz, 1,000 transitions.
- `RMSE` đánh giá ở cửa sổ 5–10 s theo evaluator hiện có; phải đọc kèm crash/validity.
- Trong evaluator v4, `rmse` chỉ trả số cho episode **hoàn tất**; aggregate giữ `n_completed/coverage` và failure-aware error để không bỏ qua những episode crash.
- Success: hoàn tất không crash và **max position error trong 2 s cuối < 0.1 m**.
- Crash: `z < 0.05 m`, tilt > 80° hoặc position error > 2 m theo env.
- Failure-aware error điền mức 2 m sau crash đến đủ horizon; đó là penalty quy ước, không phải vị trí đo được sau khi đã dừng sim.
- Median time-to-failure đang báo trên các episode crash không phải survival median của toàn tập.
- Trường `smooth` hiện là `mean(||a_t-a_(t-1)||_2)` **không bình phương**, khác phạt squared action difference trong reward và khác metric squared variation có thể chọn cho tracking. Giữ nguyên công thức/tên khi so kết quả cũ; muốn đổi thì version metric mới.

Đó là định nghĩa hover, không tự dùng làm success tracking. Tracking đang đề xuất ADE < 0.2 m ở chu kỳ đánh giá và thêm yêu cầu hoàn tất/không crash; cần khóa số chu kỳ, warm-up, error band, yaw, tốc độ và cách xử lý reference không tuần hoàn trước J. Không viết “2 chu kỳ” cho task không có chu kỳ mà không định nghĩa đoạn tương đương.

### 26.2 Báo crash để không thưởng cho policy chết sớm

Ví dụ policy A crash ở giây 1 có RMSE 0.02 m trước crash; policy B bay đủ 10 s RMSE 0.08 m. Kết luận A tốt hơn từ RMSE đó là sai. Luôn báo success/crash và error đủ horizon theo quy ước; conditional RMSE chỉ trên episode sống đủ phải ghi rõ số episode còn lại.

Lưu cả raw metrics và từng episode. Nếu dùng một score tổng hợp, khai báo trọng số/scaling/penalty trước khi xem test; vẫn công bố các thành phần. Các giá trị reward PPO chỉ so được khi reward, horizon và termination giống nhau; chúng không thay benchmark metric.

### 26.3 Năng lượng và độ mượt

`sum RPM²` hoặc `sum a²` là **effort proxy**, không phải năng lượng Joule. Muốn năng lượng cần điện áp, dòng điện và tích phân công suất hoặc mô hình công suất đã kiểm. Action variation phụ thuộc tần số; nếu muốn đạo hàm command thì chia đúng `Delta t` và ghi đơn vị. Khi so RPM với CTBR, không lấy trực tiếp norm hai action-space khác đơn vị để xếp hạng chung; có thể so motor command vật lý sau mixer với cùng chuẩn hóa.

<a id="s27"></a>
## 27. Paper đánh giá gì, con số nào được dùng làm mốc?

### 27.1 Mốc prediction của benchmark IDSIA/NanoBench

Đây là các giá trị được trích vào scorecard từ materials đã audit, **không phải thành tích mới của nhóm**. MAE vị trí đơn vị m; cumulative là tổng 50 horizon theo protocol gốc. Giữ precision như bảng gốc để đối chiếu; không xem bốn chữ số là độ chính xác vật lý thật của thí nghiệm.

| Dataset | Predictor | Position MAE h50 | Tổng MAE h1…50 |
|---|---|---:|---:|
| IDSIA | Naive | 0.6797 | 17.7878 |
| IDSIA | Physics | 0.1269 | 2.3223 |
| IDSIA | Residual | 0.1712 | 4.0519 |
| IDSIA | Physics + Residual | 0.1119 | 2.3625 |
| IDSIA | LSTM | 0.2572 | 5.9711 |
| NanoBench | Naive | 0.2866 | 7.3866 |
| NanoBench | Physics | 0.6364 | 10.9641 |
| NanoBench | Residual | 0.2282 | 5.6810 |
| NanoBench | Physics + Residual | 0.2621 | 4.4071 |
| NanoBench | LSTM | 0.2562 | 5.9194 |

Đọc bảng đúng: model thắng ở h50 chưa chắc thắng tổng horizon; model thắng vị trí chưa chắc thắng orientation/velocity. Physics trên NanoBench kém naive là một kết quả cần giải thích theo mapping/plant/protocol, không phải lý do loại dòng đó khỏi báo cáo. Phải giữ baseline đơn giản để phát hiện mô hình phức tạp nhưng sai.

**Đối chiếu protocol:** code upstream IDSIA cho naive h50 khoảng `0.67970029` khi tái chạy theo cách ghép dữ liệu gốc. Tính lại bằng cửa sổ chỉ nằm trong từng flight cho khoảng `0.6756`. Chênh lệch này không chứng minh nhóm cải thiện predictor; denominator/window set đã đổi. Báo hai chế độ: **upstream reproduction** và **flight-safe internal protocol**, cùng số cửa sổ. Nguồn: [IDSIA paper](https://arxiv.org/html/2512.14450v1), [repo IDSIA](https://github.com/idsia-robotics/nanodrone-sysid-benchmark), [NanoBench paper](https://arxiv.org/html/2603.09908v2).

### 27.2 Mốc điều khiển và sim–thật của các paper simulator

| Paper/phép đo | Mốc cần hiểu | Không so trực tiếp với |
|---|---|---|
| MuJoCo, ví dụ vertical circle | r = 0.3 m, T = 8 s; mean error khoảng 0.7 cm, peak khoảng 3.5 cm | RMSE hover hoặc tracking khác controller/profile |
| Crazyflow, Table 1 | RMS gap giữa quỹ đạo sim và thật, vòng thứ hai, 5 lần lặp | Tracking error so với reference |
| Crazyflow, học controller | PPO/BPTT và thử thật trong hệ JAX/pipeline của paper | Training wall time SB3 CPU của nhóm |
| NanoBench, controller thật | RMSE/ADE/velocity/yaw/divergence theo từng cấu hình | Predictor MAE h50 hoặc BC/MPPI offline |

Ví dụ Crazyflow Table 1: ở circle chậm T = 9 s, gap GPD khoảng **47.1 ± 1.0 mm**, Crazyflow **18.3 ± 2.6 mm**; circle nhanh T = 3.5 s là **122.0 ± 2.8 mm** và **60.0 ± 1.7 mm**. Đây là **gap sim–thật**, không phải “drone cách quỹ đạo lý tưởng 18.3 mm”. Điều kiện controller, calibration và hardware của paper đi kèm số đó. Nguồn: [Crazyflow](https://arxiv.org/html/2606.01478v3).

NanoBench báo ví dụ RMSE vị trí bay thật PID khoảng **0.29 ± 0.03 m**, Mellinger khoảng **0.28 ± 0.00 m** theo rounding của bảng. Giá trị ±0.00 là làm tròn, không có nghĩa không bất định. Những dòng controller học offline dùng plant đánh giá khác; không xếp chung như tất cả đã bay thật. Nguồn: [NanoBench](https://arxiv.org/html/2603.09908v2).

**Cách “bằng paper” hợp lệ:** tái lập cùng task, input, hardware profile, dt, split, metric và baseline rồi báo khoảng bất định. Cùng tên simulator hoặc metric “RMSE” chưa đủ. Bài của nhóm chủ yếu cần benchmark transfer và giải thích cơ chế có kiểm soát; không cần thắng mọi con số thuộc các bài có câu hỏi khác.

### 27.3 Kết quả P0 của nhóm: giữ nguyên điều kiện khi trích

P0 gồm 6 policy hover, **mỗi cấu hình một training seed**, khoảng 150k transitions danh định; do kích thước rollout, một số run thực tế kết thúc ở 151,072/151,552. Validation tại source có 20/20 episode success cho cả sáu policy:

| Source | RPM: median RMSE tại source | CTBR: median RMSE tại source |
|---|---:|---:|
| PyBullet | 11.25 mm | 8.40 mm |
| MuJoCo | 8.73 mm | 15.09 mm |
| Crazyflow | 40.06 mm | 26.76 mm |

RMSE ở cửa sổ evaluator hover, không phải kết quả tracking đầy đủ. Chênh vài mm giữa hai run một seed chưa cho kết luận simulator/thuật toán hơn nhau về tổng quát.

Ma trận dưới là **target-calibrated, conv, validation, 10 episode/cell**. Hàng = nguồn train; cột = đích eval; phần trăm success. Các ô diagonal hiển thị thành ma trận hoàn chỉnh từ kết quả source/self tương ứng; cần giữ provenance khi tái tạo từ file xeval có thể bỏ ô self trùng.

| RPM | PyBullet | MuJoCo | Crazyflow |
|---|---:|---:|---:|
| PyBullet | 100 | 0 | 0 |
| MuJoCo | 0 | 100 | 0 |
| Crazyflow | 100 | 0 | 100 |

| CTBR | PyBullet | MuJoCo | Crazyflow |
|---|---:|---:|---:|
| PyBullet | 100 | 100 | 0 |
| MuJoCo | 100 | 100 | 0 |
| Crazyflow | 100 | 100 | 100 |

Mean off-diagonal:

| Calibration | Target config | RPM | CTBR |
|---|---|---:|---:|
| Source | conv | 0.0% | 33.3% |
| Source | phys | 16.7% | 33.3% |
| Target | conv | 16.7% | 66.7% |
| Target | phys | 50.0% | 66.7% |

**Không được viết CTBR source-calibration bằng 0%.** Target calibration cung cấp thông tin plant đích và shared CTBR mixer luôn biết yaw-sign của target; đây là giả thiết hỗ trợ controller phải nêu.

Một failure cụ thể đã giải thích được bằng **action feasibility**: RPM source PyBullet chỉ khoảng 11,575–17,362, trong khi Crazyflow native hover cần khoảng 19,217 rpm. Ở command cao nhất vẫn chỉ đạt khoảng 0.805 mg theo mapping đã xét; policy không thể hover dù chọn action tối đa. Không quy mọi crash ô PyBullet → Crazyflow cho rotor lag.

Probe thêm lag lên plant PyBullet cho thấy policy train không lag có thể crash, còn một số policy Crazyflow chuyển ngược chịu được. Số IC nhỏ, cấu hình hover và một seed: coi là **chẩn đoán để đặt giả thuyết**, chưa là kết quả nhân quả tổng quát E5. Conv/phys cũng chưa tạo thành matched vehicle.

### 27.4 Prediction v4 đang có nói được đến đâu?

Trên IDSIA, phép tái tính nội bộ h50 cho thấy baseline kiểu physics với `omega_dot = 0` không drag khoảng **0.1242 m**; thêm drag khoảng **0.1108 m**; mô hình có rotation + drag khoảng **0.1078 m**. Nhưng orientation error của full rotation khoảng **22.09°**, kém baseline constant-omega khoảng **14.38°**. Vì vậy không viết “mô hình vật lý mới tốt hơn toàn diện”.

Đây là các probe theo protocol nội bộ, chưa tự là leaderboard paper. Một số thống kê calibration còn cần khóa train-only như mục 5/14. Mọi số phát hành phải lấy từ artifact cụ thể, giữ full precision trong JSON/CSV, chỉ làm tròn khi trình bày.

<a id="s28"></a>
## 28. Bản đồ file: mở gì, nằm ở đâu, có tác dụng gì?

**Root dự án:** `D:\uav-drone-project`.

| Vị trí | Nội dung/vai trò |
|---|---|
| `drone-xsim-v4\` | Source hiện hành của setup; 33 file Python, README/CHANGELOG |
| `knowledge-base\v4\` | 6 notebook KB + runner; README; ZIP kết quả v4 |
| `knowledge-base\v4\ket_qua_v4-2026-11-23.zip` | Notebook đã chạy, summaries, outputs và source snapshot để kiểm provenance |
| `e1-data-traces\` | Notebook tạo trace, outputs/manifest và G2; trace có thể cần regenerate từ raw |
| `drone-paper-audit-2026-11-22\upstream\` | Snapshot repo upstream đã pin |
| `drone-paper-audit-2026-11-22\papers\` | PDF + manifest/hash paper |
| `drone-paper-audit-2026-11-22\archives\` | Source/log/model P0 được giữ từ ZIP |
| `lich_su\` | Notebook/Word/bản cũ, chỉ dùng tra lịch sử |

Trong `knowledge-base` ngoài thư mục `v4` còn bản cũ. File cùng tên không đảm bảo cùng version. ZIP v4 đang chứa các output đã chạy; không mặc định tất cả đã được giải nén thành output cạnh notebook trên D. Một số notebook `04/05` gốc chưa chạy nhưng bản `(1)` đã chạy; kiểm execution/output của đúng file trước khi báo “chưa làm”.

**Các module source chính** — đường dẫn dưới đây tương đối với `D:\uav-drone-project\drone-xsim-v4`:

| Module | Trách nhiệm |
|---|---|
| `adapters\base.py`, `pyb.py`, `mj.py`, `cf.py` | API trạng thái/step/reset và kết nối engine |
| `xsim_core\conventions.py`, `params.py` | Frames, motor order, mixer, tham số |
| `xsim_core\controllers\rate.py` | Vòng body-rate cho CTBR |
| `xsim_core\controllers\mellinger.py` | Controller bám reference cổ điển |
| `xsim_core\trace.py` | Schema trace, validate, save/load, windows |
| `xsim_data\nanobench.py`, `idsia.py` | Loader và chuẩn hóa dataset |
| `xsim_core\feasibility.py` | Kiểm miền action đủ khả thi |
| `xsim_core\closed_loop.py` | Công cụ kiểm/replay controller; không có nghĩa mọi real controller đã khớp |
| `xsim_core\provenance.py` | Fingerprint code/runtime cho resume |
| `xsim_core\policy_io.py` | Export/load actor và observation statistics |
| `xsim_core\budget.py` | Công cụ budget |
| `envs\xsim_gym.py` | Env **hover** Gymnasium |
| `experiments\run_train.py` | PPO, log/checkpoint/resume |
| `experiments\evaluate.py`, `xeval.py` | Self-eval, cross-eval, metrics/IC |
| `tests\g1.py`, `g2.py`, `parity.py` | Gates simulator/data/controller |
| `tests\test_step1.py`, `test_feedback.py`, `test_trace.py` | Các kiểm setup bổ sung |

`State.vec()` hiện gồm 13 giá trị rigid-body **theo đúng thứ tự** `p(3)+quat(4)+v(3)+omega(3)`: position ở cột 0:3, quaternion ở 3:7, velocity ở 7:10, body angular rate ở 10:13. Một số adapter có rotor state riêng/optional; lưu vector 13 số không bảo đảm lưu đủ hidden state để tiếp tục một plant có actuator lag. Checkpoint policy không thay snapshot trạng thái plant.

### 28.1 Truy vết bằng chứng audit

- Audit v4 trong workspace: `C:\Users\Admin\Documents\ChatGPT\UAV\v4-review-2026-11-23\V4_REVIEW.html` và `V4_REVIEW.json`.
- Các kiểm độc lập tương ứng: `test_feedback_independent.json`, `test_step1_independent.json`, `g2_independent_raw.json`, `remaining-probes.json`, `fit-scope-probe.json` trong cùng thư mục.
- Scorecard tổng hợp paper/P0: `C:\Users\Admin\Documents\ChatGPT\UAV\audit-evidence\benchmark-scorecard.json`.
- P0 archive: `D:\uav-drone-project\drone-paper-audit-2026-11-22\archives\drone-xsim_nb06_2026-11-22\drone-xsim_nb06_2026-11-22\outputs\runs\`.

Các đường dẫn workspace phục vụ truy vết ở máy hiện tại; khi gửi partner cần gửi artifact được phép chia sẻ hoặc bundle có manifest, không giả định máy partner cũng có ổ D cùng tên.

<a id="s29"></a>
## 29. Chạy lại hiện trạng: đúng code, đúng môi trường, đúng phạm vi

### 29.1 Chọn môi trường

Workflow đầy đủ ba sim đã được chạy trên Colab. Snapshot log có Python/package versions; ví dụ PyBullet 3.2.7, MuJoCo 4.0.1, Crazyflow 0.4.0, JAX 0.11.1, NumPy 2.4.6, SciPy 1.18.1, Gymnasium 1.4.0. Đây là **thông tin môi trường đã ghi nhận**, không phải một requirements lock đầy đủ cho mọi OS/Python/driver.

Không `pip install -U` toàn bộ rồi kỳ vọng tái lập. Cần Python version, SB3/Torch, JAX/jaxlib, upstream commits, backend CPU/GPU, driver và import path đúng. Package cài từ Git có thể mang version string giống nhau dù commit khác. Chụp `pip freeze`, commit và đường dẫn module thực sự import của từng run.

Kiểm Windows độc lập đã chạy step1/feedback/G2; lần audit đó không có đầy đủ PyBullet tại runtime Windows nên không tuyên bố đã rerun full G1 trên Windows. Log full G1 đủ ba sim thuộc Colab. Trường hợp wheel/native dependency không phù hợp thì dùng môi trường Colab đã ghi nhận thay vì sửa source vật lý để né cài đặt.

### 29.2 Quy trình Colab có sẵn

1. Mở đúng `D:\uav-drone-project\knowledge-base\v4\chay_g1_va_kb_sim.ipynb`.
2. Đối chiếu source upload là v4; 33 Python files trong snapshot kết quả cũ khớp v4 đã audit, nhưng lần chạy mới phải kiểm lại hash.
3. Dùng **thư mục output mới, chưa chứa run cần giữ**: runner hiện có thao tác xóa output/`da_chay` cố định. Sửa bảo toàn output là feedback còn mở; trước khi sửa chỉ chạy trong session/thư mục sạch đã xác minh.
4. Chạy cài đặt/imports, G1, lần lượt notebook KB, atlas; đợi kernel hoàn tất.
5. Kiểm G1 count, parity, số notebook đủ 6, tất cả cell code cần thiết có execution/output, không có error và atlas/version/hash phù hợp.
6. Tải ZIP về, mở được ZIP, kiểm manifest và summary. “Notebook không có error output” chưa đủ nếu kernel dừng trước khi chạy cell.

`94 as_expected` của full G1 gồm 9 lỗi đã biết được đánh dấu kỳ vọng. Gate xanh nghĩa tập test khớp kỳ vọng, không phải 94 phép đo vật lý đều PASS nguyên bản.

### 29.3 PowerShell: thiết lập đường dẫn ở máy hiện tại

Các lệnh sau **dùng CLI v4 có thật**, vẫn yêu cầu môi trường đã cài đúng dependencies. Chúng không tự cài đủ môi trường. Chỉ chạy trên bản source/môi trường đã kiểm; tự thay path clone nếu khác.

```powershell
$projectRoot = 'D:\uav-drone-project'
$sourceRoot = Join-Path $projectRoot 'drone-xsim-v4'
$upstreamRoot = Join-Path $projectRoot 'drone-paper-audit-2026-11-22\upstream'
Set-Location -LiteralPath $sourceRoot
# Chọn một môi trường Python đã cài dependencies và có upstream đúng commit.
$env:GPD_REPO = Join-Path $upstreamRoot 'gym-pybullet-drones'
$env:MJ_REPO = Join-Path $upstreamRoot 'MuJoCo-drones-gym'
$env:CRAZYFLOW_REPO = Join-Path $upstreamRoot 'crazyflow'
$env:PYTHONPATH = $sourceRoot
python -m experiments.run_train --help
python -m experiments.xeval --help
```

`GPD_REPO` và `MJ_REPO` là tên biến adapter v4 thực sự đọc; `CRAZYFLOW_REPO` cũng xuất hiện trong hướng dẫn môi trường, nhưng Crazyflow vẫn cần được cài/import đúng package, không coi riêng biến này là đã cài đặt. Đoạn trên đặt `PYTHONPATH` cho phiên shell chuyên chạy project; nếu môi trường có path bổ sung cần thiết, lưu lại và ghép đúng bằng dấu `;` trên Windows. Không dùng code v4 với upstream ngẫu nhiên mới nhất.

### 29.4 Gates setup

Tạo một output riêng cho kiểm tra, không ghi đè bằng chứng gốc:

```powershell
$auditOut = Join-Path $projectRoot ('partner-check-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $auditOut -ErrorAction Stop | Out-Null
python -m tests.test_step1 (Join-Path $auditOut 'step1.json')
python -m tests.test_feedback (Join-Path $auditOut 'feedback.json')
python -m tests.test_trace --sim mj
python -m tests.g1 --sims pyb mj cf --out (Join-Path $auditOut 'g1.json')
```

Kiểm exit code sau từng lệnh và đọc JSON; PowerShell không mặc định dừng mọi native command khi exit nonzero. `test_trace` v4 đọc đối số theo vị trí; dùng đúng dạng trên, không coi nó có parser option đầy đủ. Không dùng `--partial-ok` để phát hành full gate khi simulator bắt buộc bị SKIP. Nếu thiếu dependency, giữ kết quả từng test là SKIP/FAIL với nguyên nhân.

G2 cần chỉ đến đúng raw/data root theo loader, không phải đường dẫn ZIP còn nén:

```powershell
# Điền đúng ba đường dẫn đã kiểm tồn tại và đúng commit trước khi chạy.
$nanoData = 'DUONG_DAN_DATA_NANOBENCH'
$idsiaData = 'DUONG_DAN_DATA_IDSIA_MAIN'
$idsiaRaw = 'DUONG_DAN_RAW_IDSIA_DEV'
# KHÔNG chạy khi còn placeholder ở ba biến trên.
python -m tests.g2 --nanobench $nanoData --idsia $idsiaData --idsia-raw $idsiaRaw --out (Join-Path $auditOut 'g2.json') --traces (Join-Path $auditOut 'traces')
```

Placeholder là cố ý: raw dev và main khác nguồn; xác nhận folder đúng bằng inventory/hash trước khi chọn. Trace có thể chứa dữ liệu nguồn nên kiểm điều kiện chia sẻ trước khi đưa vào bundle công khai.

### 29.5 Train một smoke test hover — chưa phải E4

```powershell
$smokeOut = Join-Path $projectRoot ('hover-smoke-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python -m experiments.run_train --sim mj --action ctbr --config conv --seed 0 --steps 10000 --n-envs 8 --ckpt-every 5000 --out $smokeOut
```

Lệnh này kiểm train/export/log trong **env hover**. Số bước thực tế có thể làm tròn theo rollout. Nó không chứng minh convergence, không tạo tracking policy, không thay 2M-step pilot. Không chạy hàng loạt 30 run chỉ vì CLI train đã chạy.

Run name tạo theo dạng `<sim>_<config>_<engine>_<action>_s<seed>` trong output root; dùng tên engine mà adapter hỗ trợ. Không thêm `--task tracking`, `--config matched` hay `--dr targeted`: các option đó **chưa tồn tại trong v4**. Phải implement và kiểm rồi mới viết run script chiến dịch tương ứng.

### 29.6 Cross-eval CLI đang có

```powershell
python -m experiments.xeval --runs $smokeOut --sims pyb mj cf --episodes 50 --calib src tgt --tgt-configs conv phys --split test --out (Join-Path $auditOut 'hover-xeval.json')
```

Đây là **đánh giá hover** nếu models lấy từ smoke test. Dùng model P0 đầy đủ để tái kiểm P0; dùng output tracking tương lai khi evaluator đã hỗ trợ tracking.

- `--split val` chỉ có 20 IC seeds; ghi `--episodes 50` với split val không tự tạo 50 IC, slice vẫn chỉ có 20.
- `--split test` có 50 IC seeds cố định trong code; chưa đủ nếu protocol tracking yêu cầu 50 IC **cho mỗi** family×speed, cần thêm manifest/evaluator.
- xeval dùng default engine của target; không có option chọn mọi target engine tùy ý. Không gọi output đó là toàn bộ engine combinations.
- Một số ô self cùng config/default engine được bỏ vì trùng kết quả source. Ghép diagonal phải dùng metric/split/IC tương thích, không điền 100% theo cảm tính.
- Chạy test chỉ sau khi khóa quy tắc chọn model; smoke/debug dùng validation, không lặp test để tuning.

<a id="s30"></a>
## 30. Log, checkpoint, model cuối, actor: giữ gì và resume thế nào?

### 30.1 Một run cần có những artifact nào?

| File/thư mục | Ý nghĩa | Giới hạn |
|---|---|---|
| `config.json` | Cấu hình run | Không thay provenance code/runtime |
| `fingerprint.json` | Hash/cấu hình runtime kiểm resume của v4 | Run P0 cũ có thể chưa có; không tự dựng để lách kiểm |
| `resume_log.jsonl` | Lịch sử resume/kiểm runtime | Không đảm bảo bit-exact continuation |
| `logs/seg*/progress.csv` | Learning curve theo từng đoạn train | Phải ghép bằng timestep, tránh trùng segment |
| `monitor/` | Episode reward/length và thông tin monitor | Reward không thay tracking metric |
| `progress.json` | Tiến độ checkpoint | Đối chiếu num_timesteps và file thực |
| `ckpt_<n>.zip` | Checkpoint SB3 | Ghép đúng `vecnorm_<n>.pkl` |
| `vecnorm_<n>.pkl` | Running mean/variance obs | Sai cặp làm input policy sai dù weights đúng |
| `final.zip` | Model cuối SB3 | Model cuối chưa chắc checkpoint tốt nhất validation |
| `vecnorm_final.pkl` | Normalizer của model cuối | Eval phải khóa cập nhật statistics |
| `policy.npz` | Actor NumPy và observation statistics | Không có critic/optimizer; dùng inference |
| `result.json` | Kết quả self-evaluation/tóm tắt | Kiểm split, số episode, tiêu chí metric |

Actor P0 là MLP **22 → 64 → 64 → 4**; hidden activation tanh, output mean tuyến tính rồi clipping theo action bounds trong pipeline hiện tại. Không phải tanh ở mọi layer đầu ra. File NPZ đủ chạy actor bằng NumPy, không cần Torch/SB3; output là action chuẩn hóa, vẫn phải qua action calibration/controller/mixer và plant.

Kiểm parity SB3–NumPy của hai run PyBullet đã cho sai khác action tối đa cỡ `5.4e-7` trở xuống trong các probe được chạy. Các file model được kiểm load có đầy đủ cấu trúc actor/critic/optimizer và finite weights trong phạm vi đã kiểm. Không mở rộng câu này thành “mọi checkpoint của cả sáu run đã load độc lập” nếu chưa có log cho từng file.

### 30.2 Resume có thật nhưng không phải tua lại bit-for-bit

V4 tìm checkpoint tương ứng khi chạy lại cùng cấu hình/output. Không có yêu cầu thêm một option `--resume` giả. Fingerprint chặn đổi code, engine, số env, plant/env/PPO/normalization và provenance simulator theo các trường được cài. Khi đổi những thứ đó, mở **run mới** và ghi quan hệ với run cũ; không sửa hash để ép load.

Checkpoint policy không lưu đủ mọi env state, RNG của mọi thư viện, rollout đang dở và simulator hidden state để đảm bảo chuỗi train tiếp giống từng bit với lượt không ngắt. Gọi là **tiếp tục train từ checkpoint có kiểm provenance**, không cam kết exact reproducibility.

Các checkpoint 50k/100k/150k và lần test resume 20k trong P0 là artifact lịch sử. Không trỏ run_train v4 vào thư mục P0 để “nâng version”; giữ nguyên source v2 đi cùng P0 nếu tái lập. Không chỉ lấy `final.zip` mà bỏ normalizer.

### 30.3 Manifest chiến dịch nên bổ sung

YAML dưới là **[THIẾT KẾ]**, không phải file đã có parser trong v4. Mục tiêu là partner biết cần lưu gì:

```yaml
run_id: e4_profileA_ctbr_source-mj_seed0_YYYYMMDD_HHMMSS
experiment: E4
status: planned
source_snapshot_sha256: TO_FILL
upstream_commits: {pyb: TO_FILL, mj: TO_FILL, cf: TO_FILL}
vehicle_profile_id: TO_FILL
vehicle_profile_sha256: TO_FILL
task_manifest_sha256: TO_FILL
split_manifest_sha256: TO_FILL
source_sim: mj
source_engine: TO_FILL
action: ctbr
calibration: src
policy_seed: 0
env_seed_rule: TO_FILL
steps_requested: 2000000
steps_actual: null
checkpoint_rule: TO_FILL_BEFORE_TEST
dt_policy_s: 0.01
dt_controller_s: 0.002
dt_physics_s: 0.001
normalization: {obs: true, reward: false, update_during_eval: false}
evaluation_manifest_sha256: TO_FILL
hardware_and_versions: TO_FILL
parent_run_id: null
```

Lưu cả config vật lý chi tiết, unit, reference hash, controller gains, support flags cơ chế, failures, thời gian bắt đầu/kết thúc, wall time compile/train/eval và lý do dừng. Không dùng run ID này với loader v4 như thể nó tự hiểu YAML.

<a id="s31"></a>
## 31. Thống kê và tiêu chí kết luận không bias

### 31.1 Đơn vị độc lập là gì?

- Với RL, **training seed** là đơn vị lặp chính của quá trình học. 50 IC của cùng một policy là 50 điều kiện evaluate, không phải 50 policy độc lập.
- Với real logs, flight/nhóm flight là cluster; những cửa sổ overlap trong cùng flight không độc lập.
- File NanoBench trùng nhau hoặc cùng chuyến phải thuộc cùng group/split. Nhân bản file không tăng độ tin cậy.
- Với can thiệp, dùng cùng policy và IC/noise realization hai phía để tính paired difference; vẫn giữ cấu trúc training seed.

### 31.2 Cách tổng hợp đề xuất

1. Lưu metric từng episode/window, không chỉ mean đã gộp.
2. Với mỗi policy seed và cell, tính summary theo IC; với dataset, tính theo flight trước.
3. Báo mean/median, 95% CI và số đơn vị độc lập. Có thể thêm IQM (trung bình phần giữa 50%) khi phân bố nhiều outlier, nhưng không thay báo crash.
4. Bootstrap theo hierarchy: lấy lại training seeds, rồi IC/flight phù hợp; giữ pairing khi so hai nhánh. Không bootstrap hàng triệu frame như mẫu độc lập.
5. Báo effect size và CI theo đơn vị hiểu được: giảm bao nhiêu cm, tăng bao nhiêu điểm phần trăm success.
6. Report từng simulator/action/speed và worst cell; thêm aggregate với weighting khóa trước.

5 seed E4 là mức dự kiến thực dụng, chưa chứng minh power cho mọi hiệu ứng. 3 seed E6 càng có bất định lớn; kết quả sát nhau nên gọi chưa phân biệt rõ, không chọn một nhánh thắng tuyệt đối bằng rounding. Nếu cần kết luận tương đương, đặt equivalence margin và thiết kế phù hợp.

### 31.3 Multiple comparisons và selection

Nếu H1–H4 tạo một family kiểm định, có thể dùng Holm theo family khai báo. Không có nghĩa mọi tổ hợp nhỏ trong cả paper đã được giải quyết bằng một thao tác correction. Tách confirmatory và exploratory; không đổi metric chính sau khi nhìn kết quả.

Checkpoint chọn bằng validation nguồn với quy tắc đã khóa, ví dụ success ưu tiên rồi error trong tập hợp xác định. Nếu dùng model cuối, áp dụng đồng đều. Không lấy best test checkpoint cho từng cell. CI sau khi đã chọn trong hàng trăm trial có thể đánh giá thấp bất định selection; ghi tuning budget.

NaN, timeout, simulator error và run train không hoàn tất phải được đếm, có category và lý do. Không bỏ những run xấu khỏi denominator. Lỗi hạ tầng có thể rerun theo quy tắc trước; crash do policy là kết quả cần giữ. Chính sách rerun/replacement seed cũng phải khóa trước.

<a id="s32"></a>
## 32. Compute budget: số run, transitions, physics steps và thời gian

**Thiết kế hiện tại, chưa phải số đã chạy:**

| Hạng mục | Số lượt train | Budget/lượt | Tổng transitions |
|---|---:|---:|---:|
| Tracking pilot | 3 sim × 2 action = 6 | 2M | 12M |
| E4 chính | 3 sim × 2 action × 5 seed = 30 | 2M | 60M |
| E6 mới | 3 fold × 3 chiến lược × 3 seed = 27 | 2M | 54M |
| Tổng ba dòng | **63** | | **126M** |

Pilot không tự gộp vào E4 nếu đã dùng nó để điều chỉnh thiết kế; cần quy tắc trước hoặc tách khỏi kết quả confirmatory. No-DR bổ sung, tuning, run lỗi cần chạy lại và các controller baselines có thể tăng tổng trên.

P0 đã ghi khoảng SPS: PyBullet RPM/CTBR **555/455**, MuJoCo **469/376**, Crazyflow **552/211**, phụ thuộc máy và workload. Ước theo các tốc độ đó, pilot khoảng 8.5 giờ, E4 khoảng 42.6 giờ, E6 khoảng 48 giờ, tức cỡ **100 giờ train CPU**. Đây là ngoại suy hover; tracking obs/history, physics variants, tài nguyên Colab và implementation mới có thể đổi nhiều.

Công thức đúng:

$$T_{train}\approx\sum_i\frac{steps_i}{SPS_i}.$$

Không lấy tổng steps chia trung bình cộng SPS khi từng workload có số bước cố định. Cần đo pilot tracking rồi cập nhật budget. 8 `DummyVecEnv` trong code hiện tại được step tuần tự trong một process, không có nghĩa sử dụng 8 core song song. Crazyflow chạy bên trong wrapper SB3/NumPy không tự có throughput end-to-end của batch JAX PPO paper.

**Đánh giá có thể rất tốn:** 30 policy × 3 target × 50 IC = **4,500 episode** cho một tập điều kiện đánh giá. Nếu 10 s/episode, 100 Hz và không crash sớm thì 4.5M policy transitions, khoảng 45M physics substeps ở 1 kHz. Nếu “50 IC” là mỗi family×speed thì nhân tiếp số điều kiện đó; phải chốt cách hiểu trước khi đặt lịch.

E5 không train lại nhưng có source-target × seed × mechanism × level × IC; hoàn toàn có thể tốn ngang hoặc hơn E4 evaluation. Cơ chế không hỗ trợ phải N/A, không tạo giả một ô “off” để đủ bảng. E7 có rất nhiều cửa sổ overlap nên cần cache/sampling có manifest; không tùy tiện bớt test sau khi thấy khó chạy.

Lưu wall time **compile/import, train rollout, optimizer, self-eval, cross-eval, export**, hardware, precision và batch. Báo peak memory và disk size nếu là yêu cầu hệ thống. Policy transition, controller step và physics substep là ba đơn vị khác nhau: ở 100/500/1000 Hz, 1 transition chứa 5 control steps và 10 physics substeps.

<a id="s33"></a>
## 33. Phân công partner, bàn giao và xử lý lỗi thường gặp

### 33.1 Phân công hai người theo artifact

| Vai trò gợi ý | Phần chịu trách nhiệm | Artifact bàn giao |
|---|---|---|
| Partner A: data/physics | E1/E2, signal mapping, splits, identifiability, real validation | Trace manifest; fit report; profile registry; uncertainty; E7 predictions |
| Partner B: simulator/control | Adapter, I0, tracking env, baselines, training/eval | G1/G2; matched tests; task manifest; pilot; E4/E5/E6 runs |
| Cùng duyệt | J, benchmark protocol, statistics, paper claims | Preregistration, scorecards, figures, limitations |

Chốt interface trước: canonical frame/unit/order; `reset/step/state`; T+1 states/T inputs; profile ID; task schema; eval row schema. Khi A thay force coefficient, B phải biết unit, miền fit, vehicle và version; không chỉ gửi một số `kF = ...` qua chat.

Không hai người cùng train vào một output folder hoặc sửa file registry không ghi version. Mỗi thay đổi plant/controller/task là một config/profile version; mỗi run gắn commit/hash. Notebook kết quả dùng artifact đã lưu, không âm thầm fit lại bằng test khi vẽ biểu đồ.

### 33.2 Checklist bàn giao một task

- [ ] Có tên task và question cần giải quyết.
- [ ] Ghi input version/path/hash và split được phép dùng.
- [ ] Có lệnh/notebook tái chạy trong đúng environment.
- [ ] Output schema, units, masks, failure cases được mô tả.
- [ ] Có kết quả nhỏ kiểm được bằng tay và kiểm vật lý có ý nghĩa.
- [ ] Có tiêu chí pass/fail gắn câu hỏi, không chỉ “cell xanh”.
- [ ] Tất cả TBD/N/A có lý do và người phụ trách.
- [ ] Có báo cáo ngắn: đã chứng minh gì, chưa chứng minh gì, next dependency.

### 33.3 Bảng chẩn đoán

| Hiện tượng | Kiểm trước | Cách xử lý đúng hướng |
|---|---|---|
| Rơi dù policy chọn action tối đa | Thrust/weight, RPM bounds, voltage mapping | Feasibility trước khi đổ lỗi PPO |
| Roll/pitch ổn nhưng yaw ngược | Chirality, motor sign, mixer target/source | Kiểm torque từng motor; đổi plant phải ghi phys |
| Orientation nhảy/NaN | Quat order, normalization, mask NaN, Euler unwrap | Validate từng đoạn hợp lệ trước filter |
| Acceleration lệch gần g | Specific force vs world acceleration | Kiểm `R @ f_b + g_world`, units g/m·s⁻² |
| Dự đoán RPM chậm bất thường | RPM đo bị lọc motor model lần hai | Tách command-input và measured-RPM-input |
| Delay fit rất lớn/khác mỗi flight | Clock alignment, phase, initialization, input semantics | Fit calibration; giữ oracle-shift như diagnostic |
| Train reward cao nhưng tracking kém | Reward khác metric, action saturation, termination | Xem reference error đủ horizon và success |
| Output actor đúng shape nhưng bay sai | Normalizer, clip, source/target calibration, action units | Load đúng cặp model/VecNorm và test parity |
| Resume bị từ chối | Source/runtime fingerprint đổi | Tạo run mới; không vá hash để lách |
| G1 xanh nhưng một mode sai vật lý | Known-fail được đánh expected | Đọc từng test/mode, dùng bản fix có tên |
| “Không lỗi” nhưng thiếu output | Kernel chưa chạy xong, cell chưa execute | Gate số notebook/cell/artifact/version |
| Kết quả khác giữa hai máy | Commit/package path, precision/JAX/backend | Chụp provenance; tái chạy smoke nhỏ |
| Tốc độ train chậm hơn paper | CPU SB3 wrapper vs JAX vectorized GPU | Đo workload end-to-end, không so SPS khác đơn vị |

### 33.4 Tiêu chuẩn kiểm implementation mới

Không cần viết test cho mọi dòng vẽ hình. Cần các kiểm có thể bắt sai khoa học: thrust cân mg ở hover; torque/sign của từng motor; quay quaternion; free-fall không lực; rotor step response; drag chống relative velocity; đúng timing và queue delay; same-input parity với baseline; mask không bắc qua gaps; cố tình tạo profile bất khả thi bị bắt. Tracking env cần reset reproducibility, reference derivatives/yaw, crash/time-limit và metrics trên trajectory tổng hợp biết trước đáp án.

<a id="s34"></a>
## 34. Viết paper, công bố benchmark và giới hạn kết luận

### 34.1 Tổ chức bài quanh câu hỏi và bằng chứng

| Phần paper | Nội dung cần có | Artifact làm bằng chứng |
|---|---|---|
| Problem / related work | Transfer gap và phần còn thiếu so với các benchmark có sẵn | Literature matrix theo protocol/claims |
| Benchmark setup | Vehicle, frames, 3 sim, 2 datasets, tasks, policy/controller | Profiles, adapter audit, manifests |
| Mechanism identification | Observable, fit scope, identifiability, uncertainty | E2/E3 feature table và residuals |
| Cross-sim tracking | Performance/gap theo action và difficulty | E4 full scorecard/heatmap |
| Interventions | Policy cố định, effect và interactions | E5 paired results |
| Improvement | Targeted/uniform/multi-sim/no-DR, LOSO | E6 manifest và held-out scores |
| Real-log fidelity | Prediction curves, baseline-relative errors | E7 windows/protocol/predictions |
| Robustness / limitations | E8, negative results và điều chưa nhận dạng | Stress-test curves và failure taxonomy |

Các hình chính dự kiến: pipeline + profile; fingerprint có mask/CI; heatmap transfer kèm uncertainty; effect-size plot cơ chế; LOSO DR comparison; prediction-vs-horizon và robustness curves. Figure nào cũng cần legend, units, số seed/flight, error-bar definition và ID artifact đầu vào. Dùng cùng thang màu khi so hai heatmap cùng metric; không tự đổi scale để làm một nhánh trông thắng.

Trước khi chốt novelty cần đọc sâu các công trình cross-simulator/model-fidelity/targeted DR liên quan ngoài 5 materials. Năm materials là nền triển khai hiện tại, chưa phải literature review đầy đủ. RotorPy, Flightmare, Isaac Lab và các simulator khác là ứng viên so sánh literature/mở rộng; không tự thêm adapter hoặc thay phạm vi bản đầu chỉ vì có thêm repo.

### 34.2 Claim được và không được

| Có thể nói khi đủ bằng chứng | Không được suy rộng thành |
|---|---|
| “Can thiệp rotor lag làm giảm success trong protocol này” | “Rotor lag là nguyên nhân mọi thất bại ngoài đời” |
| “Mô hình giảm position MAE trên flight test” | “Mọi trạng thái vật lý đều chính xác hơn” |
| “CTBR chuyển tốt hơn với mixer biết target signs” | “Actor tự học và giải được mọi chirality” |
| “DR cải thiện trên simulator để ngoài tuning” | “Đã chứng minh sim-to-real deployment” |
| “G1 khớp toàn bộ expected outcomes” | “Simulator không còn lỗi vật lý” |
| “Native A/B khác nhau” | “Engine A/B gây ra toàn bộ chênh lệch” |

Cần ghi limitations: brushed/brushless là hai hồ sơ khác; NanoBench không đo rotor RPM; inertia/geometry có thể chưa biết đủ; delay/filter/controller khó tách; real ground effect chưa nhận dạng; model form và dataset coverage hạn chế; ít training seeds; chỉ ba sim; E7 offline không thay thử policy trên drone thật.

### 34.3 Bundle release cần gì?

- Source của nhóm với commit/tag và dependency/environment lock theo môi trường được hỗ trợ.
- Upstream commit manifest; script tái tải/cài, không cần chép toàn bộ repo nếu không cần thiết.
- Vehicle profiles, mechanism capability registry, task/split/stimulus/evaluation manifests.
- Run configs, seeds, code hashes, learning curves, summary/per-episode metrics, weights và normalizers.
- Script từ raw artifacts tạo bảng/hình; README tái tạo smoke, setup gates và các thí nghiệm chính.
- Danh sách known failures, N/A, invalid runs và sai lệch khỏi preregistration.
- Điều kiện sử dụng/phân phối của từng repo/dataset; attribution cho phần Mellinger được port.

Trong snapshot audit, một số nguồn như IDSIA/MuJoCo chưa có thông tin license đủ rõ để mặc định redistribute mọi code/raw. Kiểm lại tại commit phát hành và lưu bằng chứng; metadata license của paper không tự cấp cùng quyền cho repo/dataset. Trước khi rõ, ưu tiên script tải từ nguồn và chỉ phát hành phần code/derived artifact có quyền phù hợp. Đây là việc quản lý nguồn của release, không phải kết luận pháp lý về toàn bộ dự án.

E1 không bundle trace raw không có nghĩa loader sai; có thể regenerate từ nguồn. Nhưng partner cần biết phải có data gốc để tái lập. Không ghi “fully reproducible” nếu còn một bước thủ công không được mô tả hoặc một nguồn không truy cập được.

<a id="s35"></a>
## 35. Làm gì ngay bây giờ và trả lời những câu dễ hiểu nhầm

### 35.1 Thứ tự công việc tiếp theo

1. **Khóa snapshot setup.** Giữ ZIP v4/P0; lập bảng task–artifact–status. Không ghi đè output và không trộn v2/v3/v4.
2. **Xử lý feedback trước E2/E3.** Mask/NaN theo đoạn hợp lệ; train-only fit scope; real M6 N/A; runner completion/version gates và output mới; cập nhật tài liệu trạng thái.
3. **I0 chọn xe chính.** Đề xuất brushed NanoBench 40.85 g; nhóm xác nhận scope và unknowns. Tạo profile versioned; không chép hằng số brushless để lấp chỗ trống.
4. **E2 và matched tối thiểu có thể song song theo phụ thuộc.** Fit hai hồ sơ riêng; chạy physics/profile checks; công bố uncertainty/N/A. Chưa cần chờ PPO tracking để làm việc này.
5. **E3 đo bằng protocol chung.** Stimulus, operating point, input/output semantics, units, masks, estimator và split phải khớp; native/matched tách riêng.
6. **Xây tracking env/evaluator/baselines.** Chốt task/obs/reward version, kiểm unit/reference/timing/action envelope. Chạy 6 pilot, đo SPS và difficulty thật.
7. **J khóa thiết kế rồi mới E4.** Chốt thresholds, train/test tasks/speeds, số IC, seed, model selection, E5 levels, E6 fold/anchor và statistics.
8. **Chạy E4–E8 có manifest.** E7 có thể chạy sớm khi E2/E3 và replay sẵn; mỗi output có code/config/hash. Phân tích và paper theo đúng mức bằng chứng.

Đây là hướng dẫn công việc; tài liệu này **không tự sửa source hoặc đánh dấu các task đó hoàn thành**. Nếu artifact thay đổi sau ngày chốt, cập nhật version và trạng thái trong tài liệu.

### 35.2 Các quyết định còn cần ghi rõ trước chiến dịch lớn

| Quyết định | Hiện trạng | Điều kiện để khóa |
|---|---|---|
| Xe chính và scope matched | Brushed 40.85 g là đề xuất | Profile có unknowns/priors và nguồn; adapters thực sự nhận |
| J/geometry/thrust/RPM mapping | Chưa đầy đủ cho xe as-flown | Nguồn hoặc fit hợp lệ; uncertainty/sensitivity |
| Feature M2 và M5 | Có nhiều observables | Phân biệt command→RPM/lift/angular response và clock |
| Observation tracking/history | Ví dụ 60D, chưa code | Contract và pilot kiểm observability |
| Reward/success tracking | Chưa khóa cuối | Development pilot; định nghĩa đủ cho task tuần hoàn/không tuần hoàn |
| 50 IC là mỗi điều kiện hay toàn tập | Chưa rõ | Evaluation trial manifest và budget |
| DR anchor/top-k/ranges | Chưa khóa | Quy tắc chỉ dùng nguồn trong fold, tuning budget công bằng |
| Checkpoint selection | Code hiện export cuối | Khóa rule dùng source validation hoặc model cuối |
| Claim real validation | Hiện offline logs | Phân biệt prediction/replay/deployment |

### 35.3 FAQ dành cho partner

**“Hiện tại chưa train gì đúng không?”** Đã train 6 policy P0 **hover**. Phần chưa train là chiến dịch **tracking theo cơ chế** và DR có protocol đầy đủ. Setup/EDA/trace không phải những run PPO tracking bị thiếu tên.

**“Các bước cũ có vô dụng không?”** Không. Adapter, convention, controller, trace, gates, checkpoint và P0 là hạ tầng/mốc chẩn đoán cần giữ. Cần nối chúng với câu hỏi và evaluator tracking, không bỏ rồi làm lại toàn bộ.

**“Chọn một xe là bỏ hai simulator à?”** Không. Ba backend vẫn còn; chọn một cấu hình xe chung để giảm lẫn lộn giữa hardware và engine. Hai dataset vẫn dùng, nhưng có hai hardware profiles riêng.

**“Thế dataset là để PPO học?”** Theo thiết kế hiện tại, PPO lấy transitions từ sim. Dữ liệu thật dùng SysID, calibration theo split, chọn miền cơ chế hợp lệ và prediction/replay. Thêm imitation/offline RL là một thay đổi thuật toán cần thiết kế riêng.

**“Thuật toán chính là gì?”** PPO SB3 cho policy; P-rate+mixer cho CTBR; Mellinger làm baseline; SysID dùng regression/optimization theo model và split. BPTT/TD3 trong Crazyflow và LSTM/residual trong benchmark là materials tham chiếu, không phải tất cả đều là thuật toán phải implement ngay.

**“Có khí động học chưa?”** Upstream có một số lực cản, ground effect, rotor effects và downwash; adapter hiện không tự bật mọi mode. Đề tài xét các force/torque laws thấp bậc. Không có CFD không làm dự án vô nghĩa; cần nêu đúng mô hình và kiểm trên miền kích thích liên quan.

**“Có quỹ đạo chưa?”** Có quỹ đạo trong data và công cụ/controller EDA. Env PPO v4 hiện chỉ hover. Có CSV circle không tự biến env RL thành task circle.

**“Có thể lấy số NanoBench trừ số IDSIA làm sim-to-real gap không?”** Không: khác xe, input, task và protocol. Đối chiếu trong cùng hồ sơ/metric rồi mới so pattern; không gộp native constants thành một drone giả.

**“Simulator nào thật nhất?”** Chưa có xếp hạng tổng quát. Một sim có thể tốt hơn ở yaw/actuator nhưng kém ở drag hoặc operating regime khác. Fingerprint + held-out E7 định lượng theo từng feature/task.

**“Cứ train 2M là hội tụ?”** Không. Đó là budget. Cần learning curves, source validation, failure analysis và seed variability. Equal-budget comparison không bảo đảm equal-convergence.

**“Ô N/A có làm benchmark yếu đi?”** N/A đúng lý do làm benchmark trung thực. Điền 0 hoặc số quan sát không đủ nhận dạng mới làm kết luận sai. Công bố availability/coverage để thấy giới hạn.

**“Muốn có một đánh giá chung thì chỉ cần một score?”** Cần evaluator/protocol chung trước. Primary control outcomes là success + tracking error có xử lý failure; fidelity dùng prediction theo horizon; compute báo riêng. Một score cộng các nhóm đó có thể che lý do thất bại.

**“Khi nào đủ để nói dự án khả thi?”** Khi setup/provenance dùng được, reference profile hợp lệ, những feature chính có số hoặc N/A có lý do, tracking pilot học được và ngân sách đủ. Có thể nghiên cứu một phần cơ chế không nhận dạng được từ log thật bằng sim sensitivity, nhưng phải giảm claim tương ứng.

### 35.4 Từ điển ngắn

| Từ | Cách hiểu trong project |
|---|---|
| Adapter | Lớp đổi API/representation để code chung gọi các simulator |
| Calibration | Ước lượng/chọn tham số từ phần dữ liệu được phép |
| SysID | Nhận dạng model/parameters từ input–output |
| Fingerprint | Các đặc trưng đáp ứng có protocol và context |
| Ablation/intervention | Bỏ/thay thành phần có kiểm soát và đo tác động |
| Chirality | Cấu hình chiều quay/ảnh gương, không chỉ đổi index |
| Native/matched | Plant mặc định / plant được đồng bộ ở các trường khai báo |
| Zero-shot transfer | Đem policy đóng băng sang target, không fine-tune |
| LOSO | Một simulator để ngoài quá trình train/tuning của fold |
| Leakage | Thông tin test/target đi vào fit, selection hoặc thiết kế trái protocol |
| Identifiability | Dữ liệu/giả thiết có cho tách duy nhất tham số cần tìm không |
| Provenance | Nguồn gốc dữ liệu/code/config và đường biến đổi tạo artifact |
| Preregistration | Khóa câu hỏi và cách đánh giá trước khi xem kết quả chính |

<a id="s36"></a>
## 36. Danh mục paper, repo và tài liệu nên đọc theo thứ tự

Mỗi nguồn dưới có công việc cụ thể; không yêu cầu partner đọc toàn bộ mọi paper trước khi làm một task nhỏ.

| Thứ tự | Nguồn chính | Đọc để làm gì? |
|---|---|---|
| 1 | **Learning to Fly — a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control**, Panerati et al., IROS 2021. [Paper v3](https://arxiv.org/abs/2103.02142v3), [repo](https://github.com/utiasDSL/gym-pybullet-drones) | Hiểu môi trường/rigid body/action, đối chiếu lực khí động với source |
| 2 | **MuJoCo-Drones-Gym: A GPU-Accelerated Multi-Drone Simulator for Control and Reinforcement Learning**, Manan Tayal, 2026. [Paper v1](https://arxiv.org/abs/2606.08039v1), [repo](https://github.com/tau-intelligence/MuJoCo-drones-gym) | API/modes, cặp đối chứng và giới hạn DYN đã audit |
| 3 | **Crazyflow: An Accurate, GPU-Accelerated, Differentiable Drone Simulator in JAX**, Schuck et al., 2026. [Paper v3](https://arxiv.org/html/2606.01478v3), [repo](https://github.com/learnsyslab/crazyflow), [project](https://learnsyslab.github.io/crazyflow/) | Motor/rotor, calibration, sim–thật, supplementary physics ablation |
| 4 | **Nonlinear System Identification Nano-drone Benchmark**, Busetto et al. [Paper v1](https://arxiv.org/abs/2512.14450v1), [repo](https://github.com/idsia-robotics/nanodrone-sysid-benchmark) | Signal/metric/split và baselines brushless; kiểm main/dev riêng |
| 5 | **NanoBench: A Multi-Task Benchmark Dataset for Nano-Quadrotor System Identification, Control, and State Estimation**, Ullah & Baca, 2026. [Paper v2](https://arxiv.org/abs/2603.09908v2), [repo](https://github.com/syediu/nanobench-iros2026) | Brushed data, trajectories, input semantics và ba task benchmark |
| 6 | **Proximal Policy Optimization Algorithms**, Schulman et al., 2017. [Paper](https://arxiv.org/abs/1707.06347) | Thuật toán policy-gradient chính |
| 7 | [SB3 PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) và [VecEnv/VecNormalize](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html) | Effective defaults, rollout, normalization và inference/resume; dùng version phù hợp run |
| 8 | [Gymnasium: Handling Time Limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) | Phân biệt terminal failure và external truncation để bootstrapping đúng |

Paper/version ở bảng là bản dùng đối chiếu materials hiện tại; “master documentation” có thể đổi sau ngày tài liệu. Để tái lập, ưu tiên source snapshot và version log của run. Link project có thể trỏ phiên bản mới; dùng commit ở mục 4 để đọc đúng implementation.

**Thứ tự đọc source của nhóm:** conventions/params → adapters → rate/mellinger → env → evaluate/xeval → run_train/policy_io/provenance → trace/loaders → tests và notebook KB. Khi gặp số lạ trong notebook, quay về công thức/đơn vị/nguồn, không chép vào profile chỉ vì đã có output.

**Tài liệu thiết kế nội bộ:** Word “Drone RL cross-simulator thiết kế theo cơ chế vật lý (A–Z)” và “Drone RL theo cơ chế lộ trình task A–Z”, blueprint cũ và roadmap chat là lịch sử ý tưởng. Bản chat mới có I0; Word cũ có thể còn v3. Dùng chúng để hiểu intent; dùng source/log/manifest để biết điều gì thực sự đã chạy. Nếu tài liệu và code mâu thuẫn, ghi issue/discrepancy, không tự coi cả hai đều đúng.

<a id="s37"></a>
## 37. Ví dụ tính tay để partner hiểu tham số trước khi code

### 37.1 Hover và quyền điều khiển

Với xe giả sử đúng mass NanoBench `m = 0.04085 kg`, chọn `g = 9.81 m/s²`:

```text
mg             = 0.4007385 N
lực mỗi rotor  = mg/4 = 0.1001846 N khi hover đối xứng
```

Nếu T/W = 1.5 thì tổng thrust tối đa là khoảng `0.60111 N`, dư thrust khi thẳng đứng khoảng `0.20037 N`. **Đây là phép tính minh họa với giả thiết T/W**, không phải fit actuator mới. Khi nghiêng góc theta, thành phần nâng chỉ là `T*cos(theta)`; muốn giữ độ cao phải tăng T. Vì vậy action bounds chỉ vừa đủ hover có thể làm tracking thất bại khi cần tăng tốc ngang.

Không dùng kF native 27 g rồi mặc nhiên xem RPM hover tính ra là rotor speed thật của xe 40.85 g. Cùng mass mà prop/motor khác vẫn có map khác. Với đường cong có c1 âm, còn phải kiểm miền RPM hợp lệ và không cho thrust âm ngoài miền fit.

### 37.2 Từ circle thành velocity/acceleration tham chiếu

Một circle trong mặt phẳng xy, bán kính r, tốc độ góc `omega_ref`, độ cao z0:

```text
p_ref(t) = [r*cos(omega_ref*t), r*sin(omega_ref*t), z0]
v_ref(t) = [-r*omega_ref*sin(omega_ref*t), r*omega_ref*cos(omega_ref*t), 0]
a_ref(t) = [-r*omega_ref^2*cos(omega_ref*t), -r*omega_ref^2*sin(omega_ref*t), 0]
speed    = r*omega_ref
period   = 2*pi/omega_ref
```

Với r = 1 m, speed 1 m/s: gia tốc hướng tâm 1 m/s² và góc nghiêng cân bằng lý tưởng khoảng `atan(1/9.81) = 5.82°` nếu bỏ drag. Cùng speed mà r = 0.3 m thì gia tốc khoảng 3.33 m/s², góc khoảng 18.8°. Vì thế chỉ ghi “test tốc độ 1 m/s” chưa mô tả đủ difficulty; cần curvature/acceleration/yaw và jerk khi đổi đoạn.

Helix thêm z theo thời gian; đường gấp khúc cần làm trơn hoặc nêu discontinuity. Không dùng sai đạo hàm analytic làm feedforward rồi kết luận controller kém. Tham chiếu tương lai là thông tin kế hoạch có thể cho policy; **ground-truth trạng thái drone trong tương lai** là privileged information khác. Khi so Mellinger/PPO, ghi chính xác mỗi bên biết bao nhiêu reference horizon/derivatives.

### 37.3 Tau, delay và số bước

Actuator tuyến tính first-order với tau = 136 ms đạt khoảng 63.2% một bước đổi command sau đúng 136 ms, nếu không có dead time và không saturation. Sau 100 ms mới đạt khoảng 52.1%. Delay 60 ms ở policy 100 Hz tương ứng 6 khoảng policy trước khi command bắt đầu có tác dụng; physics 1 kHz có 60 khoảng tương ứng.

History 3 action ở policy 100 Hz chỉ nhìn khoảng 30 ms; không chắc đủ tái dựng rotor state có tau 136 ms. Thay tau bằng delay 136 ms cũng tạo một đáp ứng khác hoàn toàn. Đây là lý do phải tách M2/M5, khai báo state khởi tạo và không chỉ đưa một số “lag” vào mọi sim.

### 37.4 Kiểm trước khi công bố một con số

Với bất kỳ số nào như `0.11`, `136`, `0.36`, partner phải trả lời được: **đại lượng nào, đơn vị gì, xe nào, input/output nào, clock nào, fit split nào, metric theo công thức nào, bao nhiêu flight/seed, uncertainty ra sao, file nào tạo số đó**. Thiếu một trường quan trọng thì chưa đưa số vào claim chính. Đây là quy tắc dùng xuyên suốt từ setup đến paper cuối.
