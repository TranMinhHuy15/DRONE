# Bản đồ code, folder, dataset và simulator — Drone RL trên ổ D và Downloads

**Snapshot kiểm kê:** 23/11/2026. **Phạm vi chính:** `D:\uav-drone-project` và các materials UAV hiện có trong `C:\Users\Admin\Downloads`.

Tài liệu này trả lời **file nào là gì, ai gọi nó, nhận/trả dữ liệu nào, mở/sửa ở đâu, output nằm đâu**. Đọc cùng [hướng dẫn project A–Z](D:/uav-drone-project/DRONE_RL_HUONG_DAN_A_Z_CHO_PARTNER.md) để hiểu lý do nghiên cứu, physics, metrics và roadmap. Đây là bản đồ của những file thực sự có trên máy ở ngày kiểm kê, không phải cây thư mục mong muốn trong tương lai.

> **Bản triển khai hiện hành:** `D:\uav-drone-project\drone-xsim-v4`. Env RL hiện tại **chỉ hover**. Có circle helper và data tracking chưa có nghĩa PPO tracking đã được implement. Không trộn source v4 với checkpoint/source P0 v2 hoặc runner v3.

**Mức độ kiểm:** đã đọc implementation v4, trích AST của mọi `.py` thuộc phạm vi D, kiểm inventory/notebook outputs/ZIP member metadata/CSV headers và đối chiếu hash bản trùng. Parsing thành công không chứng minh runtime hoặc vật lý đúng cho mọi file upstream. Không chạy lại tất cả simulator/training trong lần lập bản đồ này.

**Mục lục — 25 phần**

- [1. Phạm vi, số lượng và cách dùng bản đồ](#m01)
- [2. Cây thư mục cấp cao trên ổ D](#m02)
- [3. Downloads: file nào trùng với D, file nào là bản cũ?](#m03)
- [4. Cấu trúc code v4: 33 file Python tổ chức thế nào?](#m04)
- [5. Hợp đồng dữ liệu xuyên file: phải nhớ trước khi sửa code](#m05)
- [6. Giải thích từng file Python trong v4 và API của nó](#m06)
- [7. Theo dõi một lần chạy từ đầu đến cuối](#m07)
- [8. Tests: chạy file nào để kiểm phần nào?](#m08)
- [9. Simulator A: gym-pybullet-drones và bản paper 2021](#m09)
- [10. Simulator B: MuJoCo-Drones-Gym](#m10)
- [11. Simulator C: Crazyflow và Crazyflow experiments](#m11)
- [12. NanoBench: đúng dataset root, từng nhóm cột và các benchmark con](#m12)
- [13. IDSIA: main CSV, raw dev, model và prediction outputs](#m13)
- [14. Knowledge base và E1: notebook, output và ZIP đọc thế nào?](#m14)
- [15. Archives, P0 models và các loại ZIP](#m15)
- [16. Analysis, audit-results, papers và lịch sử thiết kế](#m16)
- [17. Muốn làm việc X thì mở/sửa file nào?](#m17)
- [18. Các giới hạn cần ghi nhớ khi đọc code/setup](#m18)
- [19. Phụ lục: toàn bộ Python upstream, chức năng theo folder và symbols](#m19)
- [20. Phụ lục: Python lịch sử, audit scripts và đối chiếu với v4](#m20)
- [21. Phụ lục: tất cả notebook trên D và execution status](#m21)
- [22. Phụ lục: dataset CSV/YAML và bảng kết quả, phân biệt từng file](#m22)
- [23. Phụ lục: tất cả ZIP trên D, SHA-256 và nhóm nội dung](#m23)
- [24. Phụ lục: chỉ mục toàn bộ file/folder trong snapshot D](#m24)
- [25. Cách partner đọc và tự kiểm bản đồ](#m25)

<a id="m01"></a>
## 1. Phạm vi, số lượng và cách dùng bản đồ

**2,263 file trên D; 649 Python vật lý, 506 nội dung Python khác nhau theo SHA-256; 56 notebook; 55 ZIP; 7 file UAV liên quan ở Downloads.** Python v4:33; upstream:534; v3:32; archives/audit:48; analysis:2. Số lượng là snapshot trước khi tạo file bản đồ này.

| Nhóm | Files | Python | Notebook | MiB |
|---|---|---|---|---|
| (root files) | 22 | 0 | 11 | 19.42 |
| analysis | 8 | 2 | 0 | 1.55 |
| drone-paper-audit-2026-11-22 | 1990 | 582 | 19 | 1423.77 |
| drone-xsim-v3 | 35 | 32 | 1 | 2.09 |
| drone-xsim-v4 | 38 | 33 | 0 | 0.16 |
| e1-data-traces | 15 | 0 | 2 | 1.95 |
| knowledge-base | 148 | 0 | 20 | 25.48 |
| lich_su | 7 | 0 | 3 | 3.96 |

Kiểm kê không đi vào các directory `.git`, `__pycache__`, `.venv`, `node_modules`, `.pytest_cache`, `.mypy_cache`. Git object history, thư viện Python cài ngoài repo và file chỉ tồn tại trong ZIP không được cộng như file đã giải nén. Tệp `.git` trỏ tới worktree nếu có vẫn là file metadata trong chỉ mục; không phải nội dung Git object store. `build/lib` vẫn được liệt kê vì thực sự có trên D, nhưng đánh dấu là bản build có thể trùng source.

Downloads có file học tập/dự án khác. Bản đồ chỉ đưa materials UAV được nhận diện bằng tên/nội dung; không gộp các notebook/Python bài tập hoặc tài liệu không liên quan vào dự án drone. Con số dataset trong phụ lục bao gồm CSV kết quả và LFS pointer; **không** gọi tất cả là flight data.

Đường dẫn trong bảng có link tuyệt đối tới máy hiện tại. Trong phần giải thích, một path tương đối được dùng sau khi đã nêu rõ root của nó. Khi chuyển máy, thay root nhưng giữ cấu trúc/commit/manifest. Dùng Ctrl+F theo tên file/hàm; mục 6 đọc sâu code hiện hành; mục 19–24 là danh mục tra cứu đầy đủ.

<a id="m02"></a>
## 2. Cây thư mục cấp cao trên ổ D

```text
D:\uav-drone-project\
├── drone-xsim-v4\                    code triển khai hiện hành
├── drone-xsim-v3\                    code lịch sử trước review v4
├── knowledge-base\
│   ├── v4\                          templates, runner và ZIP v4
│   ├── da_chay\                     notebooks đã chạy thuộc lượt cũ
│   └── *_outputs\                   số liệu KB lượt cũ
├── e1-data-traces\                   E1 loader/trace notebook, manifests, G2
├── analysis\mechanism-design-v1\    thiết kế registry + trajectory inventory
├── drone-paper-audit-2026-11-22\
│   ├── upstream\                    5 materials + CF experiments + GPD 2021
│   ├── papers\                      PDFs và provenance
│   ├── user-materials\              bản bảo tồn materials người dùng
│   ├── archives\                    ZIP đã giải nén riêng từng bộ
│   └── audit-results\               reports và scripts kiểm độc lập
├── lich_su\                         runner/notebook/Word cũ
├── 01_... tới 07_....ipynb            EDA, implementation, visualization gốc
├── *.zip                            source/output snapshot gốc
├── *.docx, blueprint.md              thiết kế và roadmap
└── DRONE_RL_HUONG_DAN_A_Z_CHO_PARTNER.md
```

| File ở root D | Bytes | Cách đọc |
|---|---|---|
| [01_nanobench_eda.ipynb](<D:/uav-drone-project/01_nanobench_eda.ipynb>) | 3105842 | Notebook; xem execution summary trước khi dùng |
| [02_idsia_sysid_eda.ipynb](<D:/uav-drone-project/02_idsia_sysid_eda.ipynb>) | 1778449 | Notebook; xem execution summary trước khi dùng |
| [03_gym_pybullet_drones.ipynb](<D:/uav-drone-project/03_gym_pybullet_drones.ipynb>) | 792423 | Notebook; xem execution summary trước khi dùng |
| [04_mujoco_drones_gym (1).ipynb](<D:/uav-drone-project/04_mujoco_drones_gym (1).ipynb>) | 963634 | Notebook; xem execution summary trước khi dùng |
| [04_mujoco_drones_gym.ipynb](<D:/uav-drone-project/04_mujoco_drones_gym.ipynb>) | 42397 | Notebook; xem execution summary trước khi dùng |
| [05_crazyflow (1).ipynb](<D:/uav-drone-project/05_crazyflow (1).ipynb>) | 900407 | Notebook; xem execution summary trước khi dùng |
| [05_crazyflow.ipynb](<D:/uav-drone-project/05_crazyflow.ipynb>) | 46554 | Notebook; xem execution summary trước khi dùng |
| [06_xsim (2).ipynb](<D:/uav-drone-project/06_xsim (2).ipynb>) | 593846 | Notebook; xem execution summary trước khi dùng |
| [06_xsim_imple.ipynb](<D:/uav-drone-project/06_xsim_imple.ipynb>) | 609857 | Notebook; xem execution summary trước khi dùng |
| [07_p0_visualization.ipynb](<D:/uav-drone-project/07_p0_visualization.ipynb>) | 2056179 | Notebook; xem execution summary trước khi dùng |
| [DRONE_RL_HUONG_DAN_A_Z_CHO_PARTNER.md](<D:/uav-drone-project/DRONE_RL_HUONG_DAN_A_Z_CHO_PARTNER.md>) | 141465 | Tệp hỗ trợ; kiểm theo folder/README |
| [Drone RL cross-simulator thiết kế theo cơ chế vật lý (A–Z).docx](<D:/uav-drone-project/Drone RL cross-simulator thiết kế theo cơ chế vật lý (A–Z).docx>) | 115134 | Tệp hỗ trợ; kiểm theo folder/README |
| [Drone RL theo cơ chế lộ trình task A–Z.docx](<D:/uav-drone-project/Drone RL theo cơ chế lộ trình task A–Z.docx>) | 155824 | Tệp hỗ trợ; kiểm theo folder/README |
| [drone-rl-ai-research-project-blueprint.md](<D:/uav-drone-project/drone-rl-ai-research-project-blueprint.md>) | 91438 | Tệp hỗ trợ; kiểm theo folder/README |
| [drone-xsim.zip](<D:/uav-drone-project/drone-xsim.zip>) | 36563 | Archive/model ZIP; xem mục23 |
| [drone-xsim_nb06_2026-11-22.zip](<D:/uav-drone-project/drone-xsim_nb06_2026-11-22.zip>) | 4281998 | Archive/model ZIP; xem mục23 |
| [nb04_outputs.zip](<D:/uav-drone-project/nb04_outputs.zip>) | 628090 | Archive/model ZIP; xem mục23 |
| [nb05_outputs (1).zip](<D:/uav-drone-project/nb05_outputs (1).zip>) | 604447 | Archive/model ZIP; xem mục23 |
| [nb05_outputs.zip](<D:/uav-drone-project/nb05_outputs.zip>) | 591739 | Archive/model ZIP; xem mục23 |
| [nb06_outputs (1).zip](<D:/uav-drone-project/nb06_outputs (1).zip>) | 1458203 | Archive/model ZIP; xem mục23 |
| [nb06_outputs.zip](<D:/uav-drone-project/nb06_outputs.zip>) | 1356600 | Archive/model ZIP; xem mục23 |
| [smoke_test_5_materials.ipynb](<D:/uav-drone-project/smoke_test_5_materials.ipynb>) | 14585 | Notebook; xem execution summary trước khi dùng |

**Cách chọn đúng bản:** phát triển dựa trên v4; tái lập P0 dùng source đi cùng archive P0; đọc KB mới trong ZIP v4; giữ output v3 như lịch sử. Dòng “v3/06_xsim” trong Word/README cũ không ghi đè trạng thái source v4 hiện có.

<a id="m03"></a>
## 3. Downloads: file nào trùng với D, file nào là bản cũ?

| File Downloads | Bytes | Loại/status | D file trùng SHA-256 | SHA-256 |
|---|---|---|---|---|
| [chay_g1_va_kb_sim (1).ipynb](<C:/Users/Admin/Downloads/chay_g1_va_kb_sim (1).ipynb>) | 911884 | 5/5 code cells, errors=0 | [knowledge-base/v4/chay_g1_va_kb_sim.ipynb](<D:/uav-drone-project/knowledge-base/v4/chay_g1_va_kb_sim.ipynb>) | 3a1ba56c0c945ac593e2f044fdbd792d37a731a95447d67ae0e6e9f16d7fd8f2 |
| [chay_g1_va_kb_sim.ipynb](<C:/Users/Admin/Downloads/chay_g1_va_kb_sim.ipynb>) | 599305 | 5/5 code cells, errors=0 | [knowledge-base/chay_g1_va_kb_sim.ipynb](<D:/uav-drone-project/knowledge-base/chay_g1_va_kb_sim.ipynb>) | b373148de446126ed2c1cc14e078c6fa4444eb81fc36171a2a32933411e26620 |
| [chay_g1_va_kb_sim_dachay.ipynb](<C:/Users/Admin/Downloads/chay_g1_va_kb_sim_dachay.ipynb>) | 582180 | 5/5 code cells, errors=0 | [lich_su/colab_truoc_v4/chay_g1_va_kb_sim_dachay.ipynb](<D:/uav-drone-project/lich_su/colab_truoc_v4/chay_g1_va_kb_sim_dachay.ipynb>) | c55faaa4647430818d012c8a52a638a86040a8b05a001157239a882631b506c3 |
| [Drone RL theo cơ chế lộ trình task A–Z.docx](<C:/Users/Admin/Downloads/Drone RL theo cơ chế lộ trình task A–Z.docx>) | 155824 | Word roadmap | [Drone RL theo cơ chế lộ trình task A–Z.docx](<D:/uav-drone-project/Drone RL theo cơ chế lộ trình task A–Z.docx>) | a97d42dbc6fc5ccd3d61f33c5aede0d21947b401961965751bcf9c43518ba051 |
| [ket_qua_g1_va_kb_sim (1).zip](<C:/Users/Admin/Downloads/ket_qua_g1_va_kb_sim (1).zip>) | 1419557 | ZIP snapshot | [knowledge-base/ket_qua_g1_va_kb_sim.zip](<D:/uav-drone-project/knowledge-base/ket_qua_g1_va_kb_sim.zip>) | 222c5976885922dc0210a94f2bfad2ff40ee6d150fc13e6c72f755304059b1e8 |
| [ket_qua_g1_va_kb_sim.zip](<C:/Users/Admin/Downloads/ket_qua_g1_va_kb_sim.zip>) | 1416086 | ZIP snapshot | [lich_su/colab_truoc_v4/ket_qua_g1_va_kb_sim.zip](<D:/uav-drone-project/lich_su/colab_truoc_v4/ket_qua_g1_va_kb_sim.zip>) | 4728641794c628325aace9e586b0febcdab644f84e8b0dbb695aa5aebaeda827 |
| [ket_qua_v4-2026-11-23.zip](<C:/Users/Admin/Downloads/ket_qua_v4-2026-11-23.zip>) | 9577035 | ZIP snapshot | [knowledge-base/v4/ket_qua_v4-2026-11-23.zip](<D:/uav-drone-project/knowledge-base/v4/ket_qua_v4-2026-11-23.zip>) | 0524f4d0324f88c05d0fd02b9b4d3a9af5ec008ef7098cc41753d636d94acacc |

Các runner đã có execution outputs không có nghĩa package embedding của chúng cùng version. `(1)` chỉ là hậu tố tải xuống; phải so hash với bản D được chọn. `ket_qua_g1_va_kb_sim.zip` và `(1).zip` khác hash; ZIP v4 có tên riêng. Đừng đổi tên tất cả thành “latest.zip” rồi mất provenance.

File Word cùng tên chỉ được gọi identical khi SHA-256 trùng, không chỉ cùng size. Main.tex/main.pdf và các notebook học tập generic trong Downloads không thuộc code UAV theo kiểm tra nhận diện; không dùng chúng làm paper/materials của project này.

<a id="m04"></a>
## 4. Cấu trúc code v4: 33 file Python tổ chức thế nào?

Root: [drone-xsim-v4](D:/uav-drone-project/drone-xsim-v4).

```text
drone-xsim-v4/
├── adapters/                  base contract + 3 backend + factory
├── xsim_core/
│   ├── conventions.py         State, quaternion, motor order/frame
│   ├── params.py              calibration/mixer profile
│   ├── controllers/           Mellinger và P body-rate
│   ├── trace.py               schema/masks/windows/validation
│   ├── policy_io.py           actor NumPy, normalization và parity
│   ├── provenance.py          fingerprint/resume protection
│   ├── feasibility.py         action-envelope kiểm hover
│   ├── budget.py              tính thời gian theo workload
│   └── closed_loop.py         controller rollout/reference helper
├── envs/xsim_gym.py            Gymnasium hover env
├── experiments/               PPO train, evaluate, cross-evaluate
├── xsim_data/                  NanoBench/IDSIA loaders
└── tests/                      G1, G2, parity và regression
```

| File | Dòng | Vai trò ngắn |
|---|---|---|
| [adapters/__init__.py](<D:/uav-drone-project/drone-xsim-v4/adapters/__init__.py>) | 18 | Xem giải thích/API riêng ở mục6 |
| [adapters/base.py](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py>) | 87 | Xem giải thích/API riêng ở mục6 |
| [adapters/cf.py](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py>) | 98 | Xem giải thích/API riêng ở mục6 |
| [adapters/mj.py](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py>) | 133 | Xem giải thích/API riêng ở mục6 |
| [adapters/pyb.py](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py>) | 107 | Xem giải thích/API riêng ở mục6 |
| [envs/__init__.py](<D:/uav-drone-project/drone-xsim-v4/envs/__init__.py>) | 0 | Package namespace rỗng |
| [envs/xsim_gym.py](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py>) | 125 | Xem giải thích/API riêng ở mục6 |
| [experiments/__init__.py](<D:/uav-drone-project/drone-xsim-v4/experiments/__init__.py>) | 0 | Package namespace rỗng |
| [experiments/evaluate.py](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py>) | 78 | Xem giải thích/API riêng ở mục6 |
| [experiments/run_train.py](<D:/uav-drone-project/drone-xsim-v4/experiments/run_train.py>) | 155 | Xem giải thích/API riêng ở mục6 |
| [experiments/xeval.py](<D:/uav-drone-project/drone-xsim-v4/experiments/xeval.py>) | 58 | Xem giải thích/API riêng ở mục6 |
| [tests/__init__.py](<D:/uav-drone-project/drone-xsim-v4/tests/__init__.py>) | 0 | Package namespace rỗng |
| [tests/g1.py](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py>) | 297 | Xem giải thích/API riêng ở mục6 |
| [tests/g2.py](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py>) | 151 | Xem giải thích/API riêng ở mục6 |
| [tests/parity.py](<D:/uav-drone-project/drone-xsim-v4/tests/parity.py>) | 53 | Xem giải thích/API riêng ở mục6 |
| [tests/test_feedback.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py>) | 144 | Xem giải thích/API riêng ở mục6 |
| [tests/test_step1.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py>) | 126 | Xem giải thích/API riêng ở mục6 |
| [tests/test_trace.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_trace.py>) | 43 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/__init__.py>) | 0 | Package namespace rỗng |
| [xsim_core/budget.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/budget.py>) | 25 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/closed_loop.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py>) | 48 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/conventions.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py>) | 94 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/feasibility.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/feasibility.py>) | 26 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/params.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py>) | 80 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/policy_io.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py>) | 54 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/provenance.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py>) | 106 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/trace.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py>) | 207 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/controllers/__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/__init__.py>) | 0 | Package namespace rỗng |
| [xsim_core/controllers/mellinger.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py>) | 213 | Xem giải thích/API riêng ở mục6 |
| [xsim_core/controllers/rate.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py>) | 45 | Xem giải thích/API riêng ở mục6 |
| [xsim_data/__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/__init__.py>) | 0 | Package namespace rỗng |
| [xsim_data/idsia.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py>) | 91 | Xem giải thích/API riêng ở mục6 |
| [xsim_data/nanobench.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py>) | 101 | Xem giải thích/API riêng ở mục6 |

`README.md` giải thích cách dùng và module; `CHANGELOG.md` ghi lịch sử fixes. Các `*_sandbox*.json` trong source root là kết quả kiểm, không phải code import hoặc cấu hình plant. Ghi output run mới ra folder riêng để không làm lẫn source tree với artifacts.

<a id="m05"></a>
## 5. Hợp đồng dữ liệu xuyên file: phải nhớ trước khi sửa code

| Object/array | Layout/đơn vị | Ai dùng |
|---|---|---|
| `State` | pos, quat xyzw, vel world, omega body, rotor RPM optional, t | Adapter/controller/env |
| `State.vec()` | **pos[0:3], quat[3:7], vel[7:10], omega[10:13]** | Rollout X và trace conversion |
| `Adapter.run` X | `(T+1,13)`, có initial state | Probe dynamics, trace |
| `closed_loop.fly` X | `(T,13)`, chỉ post-step state; có U `(T,4)` | Controller baseline |
| PPO observation | 22D: error3, v3, R9, omega3, previous_action4 | Actor/critic/VecNormalize |
| PPO action | 4 số chuẩn hóa [-1,1] | Env decode |
| CTBR rate_cmd | `[wx,wy,wz,T_N]` | RateP/Mellinger body-rate |
| Mellinger cmd16 | pos3,vel3,acc3,quat4,omega3 | Mellinger outer loop |
| Rotor interface | 4 **RPM** canonical | Adapter.step_rotor |
| Trace NPZ | d_fields, m_masks, meta JSON; t float64, data còn lại lưu float32 | E1/G2/E2/E7 |
| Actor NPZ | W/b + obs statistics + meta | NumpyPolicy/xeval |

Hai file cùng đuôi NPZ có thể khác hoàn toàn schema; không load trace bằng NumpyPolicy. Một quaternion phải đúng order và body→world convention. RPM/rad/s khác hệ số 60/(2π); quaternion norm phải hợp lệ. 13D state, 16D reference, 22D obs và 4D action không thay cho nhau.

**Đính chính tài liệu A–Z:** bản đầu có một câu ở mục 28 ghi nhầm thứ tự vel/quat trong State.vec; bản đã cập nhật dùng layout chính xác như bảng trên. Không có thay đổi source tương ứng.

<a id="m06"></a>
## 6. Giải thích từng file Python trong v4 và API của nó

Mỗi mục dưới nêu vai trò, luồng gọi, input/output và giới hạn. Signature/line number lấy từ AST của snapshot, có thể thay khi code đổi. Bảng API giữ cả helper private để tìm source; nó không có nghĩa mọi hàm đều là public API ổn định. Imports liệt kê tĩnh ở top-level; import lười trong body cần đọc thêm implementation.

### 6.1. [adapters/__init__.py](<D:/uav-drone-project/drone-xsim-v4/adapters/__init__.py>)

**Snapshot:** 18 dòng; SHA-256 `59149cfcb00bd71f96050c57cdeae62542bf20c71937b6357d5d3f38011965c7`.

**Vai trò:** factory `make_adapter`; nhận tên ngắn `pyb/mj/cf`, config `conv/phys`, engine optional và kwargs rồi tạo đúng adapter. Import bên trong từng nhánh giúp dùng một sim mà không bắt buộc cài cả ba.

**Luồng gọi:** env, G1 và controller probes gọi factory này; factory chuyển sang `PybAdapter`, `MjAdapter` hoặc `CfAdapter`. Không chứa động lực học riêng và không tự tải repo.

**Đọc kỹ:** engine=None được nhánh factory đổi thành mặc định của sim. Muốn thêm simulator phải thêm factory dispatch và thực hiện hợp đồng Adapter; không chỉ tạo một file mới.

| Symbol/line source | Signature/fields |
|---|---|
| [make_adapter](<D:/uav-drone-project/drone-xsim-v4/adapters/__init__.py:5>) | `make_adapter(sim: str, config: str='conv', engine: str \| None=None, **kw)` |

### 6.2. [adapters/base.py](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py>)

**Snapshot:** 87 dòng; SHA-256 `85f6ebfe733b6d290084e1936dac605f93e288c90e5fdf1ea73aef9c4f30de6a`.

**Vai trò:** hợp đồng abstract `Adapter`. Subclass phải có `reset(State)`, `state()`, `step_rotor(u_rpm)` và `params`; các tiện ích chung là `dt`, `describe`, `run`, `step_rotor_n`, `close`.

**Input/output:** `step_rotor` nhận 4 RPM canonical, tiến đúng một controller interval; mặc định 500 Hz nên `dt=0.002 s`. Physics mặc định 1000 Hz và phải chia hết ctrl_freq. `run(u_fn, seconds)` ghi state ban đầu rồi các post-step state, trả `(X, wall_seconds)` với X `(T+1,13)`; không trả mảng action.

**Khác biệt quan trọng:** `step_rotor_n` mặc định lặp n lần, Crazyflow override để gộp lời gọi. `describe()` là metadata cho provenance, không phải bản sao toàn engine state. Cấu hình `upstream` trong docstring chỉ là khái niệm so sánh; constructor thực tế chỉ chấp nhận conv/phys.

**Giới hạn:** mass override được thêm vào phys_mods nếu truyền mass, kể cả khi nhãn config là conv. Phải đọc `describe().phys_mods` thật, không suy plant giữ nguyên từ tên conv. Module không tự cung cấp matched profile hoặc command-delay queue.

| Symbol/line source | Signature/fields |
|---|---|
| [class Adapter](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:21>) | Xem constructor/state trong source |
| [Adapter.__init__](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:26>) | `__init__(self, config='conv', phys_mods=None, mass=None, engine=None, sim_freq=None)` |
| [Adapter.reset](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:42>) | `reset(self, s: State)` |
| [Adapter.step_rotor](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:46>) | `step_rotor(self, u_rpm)` |
| [Adapter.state](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:50>) | `state(self)` |
| [Adapter.step_rotor_n](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:52>) | `step_rotor_n(self, u_rpm, n: int)` |
| [Adapter.params](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:61>) | `params(self)` |
| [Adapter.default_phys_mods](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:64>) | `default_phys_mods(self)` |
| [Adapter.close](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:67>) | `close(self)` |
| [Adapter.dt](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:72>) | `dt(self)` |
| [Adapter.describe](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:75>) | `describe(self)` |
| [Adapter.run](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py:79>) | `run(self, u_fn, seconds)` |

**Imports top-level:** `from __future__ import annotations`; `import abc`; `import time`; `import numpy as np`; `from xsim_core.conventions import State`; `from xsim_core.params import DroneParams`.

### 6.3. [adapters/cf.py](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py>)

**Snapshot:** 98 dòng; SHA-256 `e7f7633a49290f9cc3043fdf3cac7e8ccca2eddaf2f30db03f15efeee52d7c5c`.

**Vai trò:** nối NumPy/State của nhóm với JAX Crazyflow `Sim`; mặc định `drone=cf2x_L250`, `dynamics=first_principles`, `control=rotor_vel`. Assert hiện chỉ cho profile L250 được khai báo trong DroneParams.

**State:** lấy world/drone đầu tiên `[0,0]` trong arrays batched, đổi thành NumPy. Có thêm `State.rotor` RPM. Reset dùng state rotor cung cấp hoặc hover rotor nếu thiếu; ghi arrays shape `(1,1,d)` float32 qua immutable `.replace`, đồng bộ rotor command và clock.

**Step:** ghi rotor setpoint rồi `sim.step(substeps)`; `substeps=sim_freq/ctrl_freq`. `step_rotor_n` gộp n control intervals vào một lần gọi sim, có lợi cho RPM hold. CTBR cần cập nhật controller mỗi control interval nên không thể gộp tùy tiện như RPM.

**Mods đang có:** mass thay params.mass trong plant và metadata; no_drag đưa drag_matrix về 0, chủ yếu dùng G1. Không tự bật mọi plugin ground effect/downwash/wind/delay chỉ vì upstream có chúng.

**Hiệu năng:** wrapper này chạy một drone/world qua boundary NumPy↔JAX; không tự là vectorized PPO JAX. `_last_u` là lệnh gần nhất, không thay rotor speed thật. `close()` đóng sim khi backend hỗ trợ.

| Symbol/line source | Signature/fields |
|---|---|
| [class CfAdapter](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:27>) | Xem constructor/state trong source |
| [CfAdapter.__init__](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:30>) | `__init__(self, config='conv', engine='first_principles', phys_mods=None, mass=None, drone='cf2x_L250', sim_freq=None)` |
| [CfAdapter.params](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:56>) | `params(self)` |
| [CfAdapter.state](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:59>) | `state(self)` |
| [CfAdapter.reset](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:64>) | `reset(self, s: State)` |
| [CfAdapter.step_rotor](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:76>) | `step_rotor(self, u_rpm)` |
| [CfAdapter.step_rotor_n](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:85>) | `step_rotor_n(self, u_rpm, n: int)` |
| [CfAdapter.close](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py:94>) | `close(self)` |

**Imports top-level:** `from __future__ import annotations`; `import os`; `import numpy as np`; `from xsim_core.conventions import State`; `from xsim_core.params import DroneParams, cf2x_L250_crazyflow`; `from .base import Adapter`.

### 6.4. [adapters/mj.py](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py>)

**Snapshot:** 133 dòng; SHA-256 `b05dca8233de8d401f11f0ca16d8f9bda618e792cbc97c90822b225675f31ddf`.

**Vai trò:** nối với `multi_drone_mujoco.envs.base_aviary.BaseAviary` và MuJoCo. `_import()` đọc `MJ_REPO`; mặc định engine MJC, action upstream RPM.

**Khởi tạo:** tìm body/joint `drone0` để biết index qpos/qvel; áp no_fluid, yaw_mirror_fix, mass và dyn_quat_fix khi được chọn. `_integrate_q_wxyz` là bản tích phân quaternion được gắn vào instance cho mode DYN có fix.

**Convention:** `PERM=[3,2,1,0]` đổi motor theo vị trí hình học. Quaternion wxyz upstream đổi về xyzw canonical. Permutation này giữ roll/pitch nhưng chirality native còn đảo yaw; thay dấu KM là thay plant, không đơn thuần đổi index.

**Reset:** ghi pose và velocity đúng các slice joint, gọi `mj_forward`, cập nhật cache, rpy_rates, last action và clock. Step clip RPM, gán `u_mj[PERM]=u`, rồi gọi env.step.

**Giới hạn:** DYN native có lỗi đã biết; phys-fix có tên và phải báo riêng. Đổi body_mass không tự biến toàn inertia/geometry thành matched vehicle. Package `gym_mujoco_drones.egg-info` chỉ metadata cài đặt; code import tên `multi_drone_mujoco`.

| Symbol/line source | Signature/fields |
|---|---|
| [_import](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:37>) | `_import()` |
| [_integrate_q_wxyz](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:47>) | `_integrate_q_wxyz(self, quat, omega, dt)` |
| [class MjAdapter](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:61>) | Xem constructor/state trong source |
| [MjAdapter.__init__](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:64>) | `__init__(self, config='conv', engine='MJC', phys_mods=None, mass=None, sim_freq=None)` |
| [MjAdapter.default_phys_mods](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:94>) | `default_phys_mods(self)` |
| [MjAdapter.params](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:98>) | `params(self)` |
| [MjAdapter.state](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:101>) | `state(self)` |
| [MjAdapter.reset](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:107>) | `reset(self, s: State)` |
| [MjAdapter.step_rotor](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:122>) | `step_rotor(self, u_rpm)` |
| [MjAdapter.close](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py:131>) | `close(self)` |

**Imports top-level:** `from __future__ import annotations`; `import contextlib`; `import io`; `import os`; `import sys`; `import numpy as np`; `from xsim_core.conventions import State, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz`; `from xsim_core.params import DroneParams, cf2x_pybullet`; `from .base import Adapter`.

### 6.5. [adapters/pyb.py](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py>)

**Snapshot:** 107 dòng; SHA-256 `bdf1abb24c07cc29f1de630a6d2fb808a716887b60d60233a36c51c203d70d98`.

**Vai trò:** nối code chung với `gym_pybullet_drones.envs.CtrlAviary` và engine `pybullet`; `_import()` dùng biến `GPD_REPO` nếu có. Mặc định drone CF2X, engine PYB, GUI tắt.

**Khởi tạo:** đọc enum Physics; áp g981/mass nếu chọn; cập nhật gravity, MAX_RPM, reset engine rồi `_apply_body_mods` để tắt damping/đổi mass trong Bullet body. `params` dựng từ thông số CF2X, không phải profile NanoBench.

**State/reset:** Bullet angular velocity world được đổi sang body bằng quaternion. DYN đọc `rpy_rates`. Reset đặt pose/velocity, đồng bộ cache upstream, xóa last action và đưa clock về 0. State không có rotor dynamic state.

**Step:** clip RPM về `[0,MAX_RPM]`, reshape `(1,4)`, gọi upstream `env.step`, cập nhật thời gian/counter. `close()` đóng client.

**Nơi cần nhìn nếu bay sai:** mode physics thực sự, gravity, damping, motor signs, RPM cap, conversion omega. Chỉ sửa DroneParams không bảo đảm J/geometry/force law trong URDF hoặc upstream thay theo.

| Symbol/line source | Signature/fields |
|---|---|
| [_import](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:26>) | `_import()` |
| [class PybAdapter](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:36>) | Xem constructor/state trong source |
| [PybAdapter.__init__](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:39>) | `__init__(self, config='conv', engine='PYB', phys_mods=None, mass=None, sim_freq=None)` |
| [PybAdapter.default_phys_mods](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:60>) | `default_phys_mods(self)` |
| [PybAdapter._apply_body_mods](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:63>) | `_apply_body_mods(self)` |
| [PybAdapter.params](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:74>) | `params(self)` |
| [PybAdapter.state](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:77>) | `state(self)` |
| [PybAdapter.reset](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:86>) | `reset(self, s: State)` |
| [PybAdapter.step_rotor](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:98>) | `step_rotor(self, u_rpm)` |
| [PybAdapter.close](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py:105>) | `close(self)` |

**Imports top-level:** `from __future__ import annotations`; `import contextlib`; `import io`; `import os`; `import sys`; `import numpy as np`; `from xsim_core.conventions import State, omega_body_to_world, omega_world_to_body`; `from xsim_core.params import DroneParams, cf2x_pybullet`; `from .base import Adapter`.

### 6.6. [envs/__init__.py](<D:/uav-drone-project/drone-xsim-v4/envs/__init__.py>)

**Snapshot:** 0 dòng; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

File rỗng để tạo namespace package; không có thuật toán/side effect riêng trong snapshot. Python vẫn dùng nó để tổ chức import. Không có hàm cần chạy trực tiếp.

### 6.7. [envs/xsim_gym.py](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py>)

**Snapshot:** 125 dòng; SHA-256 `262e6b412cb53f7e4233ee2cd66f00e745a1ce3f81fed227e5f7b7edad2a0950`.

**Vai trò:** env Gymnasium `XSimEnv` mà PPO hiện học. Constructor có tham số task nhưng assert **task == hover**; p_ref cố định `(0,0,1)`. Đây chưa phải tracking env.

**Observation:** 22 float32 `[p-p_ref(3), v_world(3), vec(R)(9), omega_body(3), previous_action(4)]`; action là Box 4D `[-1,1]`. R được flatten row-major bởi NumPy. Observation không cùng layout với State.vec 13D.

**Action/clock:** RPM dùng hover_calib*(1+0.2*a); CTBR dùng total thrust `m_calib*g*(1+0.4*a0)` và body rates `(6,6,3)*a[1:4]`. Policy 100 Hz; 5 control intervals 500 Hz; physics 1000 Hz. RPM hold được gộp; CTBR tính lại P-rate/mixer mỗi interval.

**Reset:** cùng seed tạo phân phối vị trí/vận tốc/góc đầu, ω=0; Crazyflow rotor bắt đầu hover. Reset previous action và controller memory. Có thể truyền `options={'state': State(...)}` để dùng IC tường minh.

**Step/output:** `(obs,reward,terminated,truncated,info)`. Crash nếu z<0.05, tilt>80° hoặc error>2 m; reward crash=-10. Hết max_steps mà không crash là truncation. Reward thường gồm exp position error, upright reward, omega² và delta-action² penalties.

**Calib:** plant target và calibration decode tách nhau; yaw_sign của CTBR luôn lấy target. `describe_env` ghi reward/action/init/frequency và effective controller/plant metadata. Tracking phải bổ sung reference generator, obs, reward, evaluator và tests; không chỉ thêm CLI flag.

| Symbol/line source | Signature/fields |
|---|---|
| [class XSimEnv](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:34>) | Xem constructor/state trong source |
| [XSimEnv.__init__](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:37>) | `__init__(self, sim='pyb', config='conv', engine=None, action='rpm', task='hover', calib: DroneParams \| None=None, policy_freq=100, episode_s=10.0, adapter=None, adapter_kw=None)` |
| [XSimEnv._obs](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:59>) | `_obs(self)` |
| [XSimEnv.sample_init](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:63>) | `sample_init(self, rng)` |
| [XSimEnv.reset](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:71>) | `reset(self, *, seed=None, options=None)` |
| [XSimEnv._rpm](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:81>) | `_rpm(self, a, s)` |
| [XSimEnv.step](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:88>) | `step(self, action)` |
| [XSimEnv.close](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:112>) | `close(self)` |
| [describe_env](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py:116>) | `describe_env(env: 'XSimEnv \| None'=None)` |

**Imports top-level:** `from __future__ import annotations`; `import gymnasium as gym`; `import numpy as np`; `from gymnasium import spaces`; `from adapters import make_adapter`; `from xsim_core.controllers.rate import RateP`; `from xsim_core.conventions import State, quat_from_euler, rotmat`; `from xsim_core.params import DroneParams`.

### 6.8. [experiments/__init__.py](<D:/uav-drone-project/drone-xsim-v4/experiments/__init__.py>)

**Snapshot:** 0 dòng; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

File rỗng để tạo namespace package; không có thuật toán/side effect riêng trong snapshot. Python vẫn dùng nó để tổ chức import. Không có hàm cần chạy trực tiếp.

### 6.9. [experiments/evaluate.py](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py>)

**Snapshot:** 78 dòng; SHA-256 `f2da0c81f4b47e587993cba6843f87742416402cc58ff84596ed74accd0d0060`.

**Vai trò:** evaluator deterministic chung, tách metric khỏi môi trường để kiểm bằng trajectory tổng hợp. `VAL_SEEDS=10000..10019`, `TEST_SEEDS=20000..20049`.

**Hàm chính:** `env_timing` đọc dt/max_steps thật; `run_episode` reset seed, chạy policy đến term/trunc, ghi post-step position và action; `episode_metrics` tính từng episode; `aggregate` tổng hợp; `evaluate` trả `(aggregate, rows)`.

**Metric hiện tại:** RMSE position ở 5–10 s chỉ khi đủ horizon không crash; success nếu hoàn tất và mọi error 2 s cuối <0.1 m. Failure-aware RMSE điền 2 m phần sau dừng vào cùng cửa sổ. Có coverage, n_completed, crash và time-to-failure.

**Đọc đúng:** `smooth = mean(norm2(diff(action)))`, không bình phương. `time_to_failure_median_s` chỉ lấy các episode crash, chưa là survival median. Alias `rmse_median` hiện trỏ completed-only để giữ compatibility. p_ref dùng hiện tại là điểm cố định; evaluator này chưa đánh giá reference thời gian của tracking.

| Symbol/line source | Signature/fields |
|---|---|
| [env_timing](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py:24>) | `env_timing(env)` |
| [episode_metrics](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py:30>) | `episode_metrics(P, p_ref, A, crash, dt, max_steps, window=WINDOW_S, settle=SETTLE_S, tol=TOL_M, fail_err=FAIL_ERR)` |
| [run_episode](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py:50>) | `run_episode(env, policy, seed)` |
| [aggregate](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py:64>) | `aggregate(rows)` |
| [evaluate](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py:76>) | `evaluate(env, policy, seeds=VAL_SEEDS)` |

**Imports top-level:** `from __future__ import annotations`; `import numpy as np`.

### 6.10. [experiments/run_train.py](<D:/uav-drone-project/drone-xsim-v4/experiments/run_train.py>)

**Snapshot:** 155 dòng; SHA-256 `f1c65386eb34516e2103176773f7b0156c999c91fa3e0f0326de3e556ee9d7af`.

**Vai trò:** entrypoint PPO SB3; `main(argv)` parse sim/action/config/engine/seed/budget/n_envs/output. Không có option tracking/matched/DR trong v4.

**Luồng:** mở probe env lấy engine/plant/env metadata → xác định run_dir → tìm latest checkpoint → tạo/so fingerprint trước ghi config hoặc load model → tạo Monitor+DummyVecEnv → VecNormalize → tạo/load PPO CPU → train → save final/model/normalizer → export actor NumPy → parity → self-validation.

**Hyperparameters:** actor/critic hidden [64,64], lr3e-4, 256 steps/env, 8 env mặc định, batch64, 10 epochs, gamma0.99, GAE0.95, clip0.2; obs normalized, reward không normalized. Torch threads=1; DummyVecEnv step tuần tự.

**Các helper:** `make_vec` seed env bằng `seed*1000+i`, ghi monitor append; `latest_ckpt` chọn num_timesteps lớn nhất từ ckpt_*.zip. Callback `Ckpt` nằm bên trong main, lưu model+vecnorm/progress khi vượt checkpoint boundary. `--stop-after` là công cụ kiểm resume.

**Output:** config/fingerprint/progress, monitor, logs/seg*, ckpt/vecnorm cặp, final.zip/vecnorm_final.pkl, policy.npz và result.json với val_rows. Không tự chọn best checkpoint theo target. Resume không lưu toàn bộ plant/RNG/rollout state để đảm bảo bit-exact.

| Symbol/line source | Signature/fields |
|---|---|
| [make_vec](<D:/uav-drone-project/drone-xsim-v4/experiments/run_train.py:29>) | `make_vec(sim, config, action, n_envs, seed, run_dir, engine=None)` |
| [latest_ckpt](<D:/uav-drone-project/drone-xsim-v4/experiments/run_train.py:45>) | `latest_ckpt(run_dir)` |
| [main](<D:/uav-drone-project/drone-xsim-v4/experiments/run_train.py:50>) | `main(argv=None)` |

**Imports top-level:** `from __future__ import annotations`; `import argparse`; `import glob`; `import json`; `import os`; `import re`; `import sys`; `import time`; `from pathlib import Path`; `import numpy as np`.

### 6.11. [experiments/xeval.py](<D:/uav-drone-project/drone-xsim-v4/experiments/xeval.py>)

**Snapshot:** 58 dòng; SHA-256 `1411203e544b277fd8cb624d7fb40d44beb6e1acd67ebb031447cde957f79ca1`.

**Vai trò:** quét `<runs>/*/policy.npz`, load NumpyPolicy/meta, chạy mỗi policy trên target/config/calibration và lưu cells + từng episode.

**Source/target calib:** src dựng DroneParams từ actor metadata; tgt truyền None để env lấy target. Target engine luôn default vì không có CLI target-engine. Khi tgt==source, cùng config và cal=tgt, code bỏ dòng trùng với src-calib.

**Seed slicing:** episodes lấy từ danh sách val 20 hoặc test 50; episodes=50 với split val vẫn chỉ tối đa 20. No policy found có thể tạo output rỗng; không xem file JSON tồn tại là hoàn thành matrix.

**Feasibility:** mỗi cell báo hover_feasible, tw_min/max từ calibration envelope/target. Giữ source engine metadata nhưng đừng gọi kết quả là mọi target engine combination. Đây là evaluator hover, chưa tự loop family/speed/phase tracking.

| Symbol/line source | Signature/fields |
|---|---|
| [main](<D:/uav-drone-project/drone-xsim-v4/experiments/xeval.py:21>) | `main(argv=None)` |

**Imports top-level:** `from __future__ import annotations`; `import argparse`; `import glob`; `import json`; `import sys`; `import time`; `from pathlib import Path`; `from envs.xsim_gym import XSimEnv`; `from experiments.evaluate import TEST_SEEDS, VAL_SEEDS, evaluate`; `from xsim_core.feasibility import envelope_feasibility`; `from xsim_core.params import DroneParams`; `from xsim_core.policy_io import NumpyPolicy`.

### 6.12. [tests/__init__.py](<D:/uav-drone-project/drone-xsim-v4/tests/__init__.py>)

**Snapshot:** 0 dòng; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

File rỗng để tạo namespace package; không có thuật toán/side effect riêng trong snapshot. Python vẫn dùng nó để tổ chức import. Không có hàm cần chạy trực tiếp.

### 6.13. [tests/g1.py](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py>)

**Snapshot:** 297 dòng; SHA-256 `f29162e20c9f5d4a8874bab28b8e2004b39f6f2160092449c3f1a7d980fb8e48`.

**Vai trò:** gate adapter/engine; mỗi row có sim/config/engine/value/threshold/pass/expected_pass/note. `gate_summary` xét đủ sims và pass==expected_pass, không yêu cầu mọi physical test native đều xanh.

**Nhóm kiểm:** t_motor_signs, t_hover, t_freefall, t_free_rotation, t_dt_convergence, t_dyn_pair, t_reset_timing và t_mellinger_parity. Doublet là kích thích roll/pitch/yaw hở dùng chung. available thử dependency, ghi reason nếu thiếu.

**Parity:** gọi subprocess để bật JAX x64 rồi chạy tests.parity, tránh precision toàn process đang dùng khác. run_g1 điều phối và ghi JSON. `--partial-ok` phục vụ phát triển, không thay full three-simulator gate.

**Đọc đúng:** expected failures lưu những khác biệt native đã biết; gate qua chứng minh implementation tái hiện đúng kỳ vọng được khai báo. Chưa chứng minh tracking, SysID hay mọi mode khí động.

| Symbol/line source | Signature/fields |
|---|---|
| [row](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:27>) | `row(test, a, value, threshold, ok, expected=True, note='')` |
| [hover_state](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:40>) | `hover_state(a, z=1.0)` |
| [doublet](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:44>) | `doublet(a, amp=0.03)` |
| [t_motor_signs](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:58>) | `t_motor_signs(a)` |
| [t_hover](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:77>) | `t_hover(a)` |
| [t_freefall](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:90>) | `t_freefall(a, T=0.5)` |
| [t_free_rotation](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:106>) | `t_free_rotation(a, T=1.0)` |
| [t_dt_convergence](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:125>) | `t_dt_convergence(sim, config, engine)` |
| [t_dyn_pair](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:146>) | `t_dyn_pair()` |
| [t_reset_timing](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:161>) | `t_reset_timing(a)` |
| [t_mellinger_parity](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:186>) | `t_mellinger_parity()` |
| [available](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:200>) | `available(sim)` |
| [gate_summary](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:224>) | `gate_summary(rows, have, require_all=True)` |
| [run_g1](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py:250>) | `run_g1(sims=('pyb', 'mj', 'cf'), out=None, require_all=True)` |

**Imports top-level:** `from __future__ import annotations`; `import argparse`; `import json`; `import subprocess`; `import sys`; `import time`; `import traceback`; `import numpy as np`; `from adapters import make_adapter`; `from xsim_core.conventions import State, expected_motor_signs, quat_from_euler, rotmat`.

### 6.14. [tests/g2.py](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py>)

**Snapshot:** 151 dòng; SHA-256 `3ca034860b1b168e7d75efcd9d298a6841e173ead010d3fbfcb366cfd3af83ab`.

**Vai trò:** gate trace/manifest của hai datasets. run_g2 đọc NanoBench/IDSIA/raw optional, dựng manifest, kiểm split/hash deterministic, schema/physical consistency và canonical motor signs, có thể save traces.

**Motor regressions:** _sg lấy đạo hàm Savitzky–Golay; _regs dựng design matrix với voltage hoặc rotorRPM², lag và rotor derivative khi chọn; motor_signs trả dấu coefficients theo roll/pitch/yaw và R². Đây là diagnostic convention, không tự là SysID có đủ uncertainty.

**Protocol:** IDSIA test19,497 samples và 3×6,449 windowsH50; NanoBench duplicate không xuyên split; no-takeoff được đánh riêng. Chênh train55,599 vs55,999 trong paper được ghi nhận, không mặc nhiên chặn gate.

**Raw:** CLI idsia-raw cần directory CSV exports đúng schema; code không giải nén ZIP hoặc giải quyết mọi Git LFS pointer. Passing G2 không xóa các giới hạn validator ở trace.py.

| Symbol/line source | Signature/fields |
|---|---|
| [_sg](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py:35>) | `_sg(x, dt)` |
| [_regs](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py:40>) | `_regs(tr: Trace, regressor: str, lag: int, rotor_acc: bool)` |
| [motor_signs](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py:53>) | `motor_signs(trs, regressor: str, lag: int, rotor_acc: bool)` |
| [_hash_df](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py:67>) | `_hash_df(df)` |
| [run_g2](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py:71>) | `run_g2(nanobench_repo, idsia_repo, idsia_raw=None, traces_out=None, out=None)` |

**Imports top-level:** `from __future__ import annotations`; `import argparse`; `import hashlib`; `import json`; `import sys`; `from pathlib import Path`; `import numpy as np`; `import pandas as pd`; `from xsim_core.conventions import MIXING`; `from xsim_core.trace import Trace, validate`; `from xsim_data import idsia as ID`; `from xsim_data import nanobench as NB`.

### 6.15. [tests/parity.py](<D:/uav-drone-project/drone-xsim-v4/tests/parity.py>)

**Snapshot:** 53 dòng; SHA-256 `fb06daca0a3746548130e4167568cec2a645ec0449d34d833195f8dac4e33f21`.

**Vai trò:** entrypoint parity 4 hàm controller NumPy với Crazyflow JAX, thường do G1 gọi trong subprocess x64. main tạo inputs ngẫu nhiên, so output các tầng và in JSON max relative errors.

**Phạm vi:** state2attitude, attitude2force_torque, body_rate2force_torque và force_torque2rotor_vel theo config probe. Cần source/gain đúng version. Không phải policy actor parity, không kiểm toàn trajectory engine và không train.

| Symbol/line source | Signature/fields |
|---|---|
| [main](<D:/uav-drone-project/drone-xsim-v4/tests/parity.py:14>) | `main(n=200)` |

**Imports top-level:** `import json`; `import os`; `import jax`; `import jax.numpy as jnp`; `import numpy as np`.

### 6.16. [tests/test_feedback.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py>)

**Snapshot:** 144 dòng; SHA-256 `edcedc9f72f876f11e900c086a704084165e12ac892d3dc46800fd43c07a4678`.

**Vai trò:** regression bổ sung sau review cho trace/provenance/G1 parity. Có synthetic Trace, helper đọc error checks, các t_trace/t_provenance/t_g1_parity và main xuất tổng hợp.

**Phạm vi:** cấu trúc/kênh hữu hạn/masks, version/n_envs/sim-source fingerprints và completeness parity. 24 check rows trong snapshot đã audit không có nghĩa mọi edge case NaN/gap đã được bao phủ.

**Còn mở:** các probe masked mocap NaN/t shape/fit-scope/runner ngoài bộ này vẫn cần xử lý trước E2/E3; không dùng số24/24 để bác bỏ failure mới có bằng chứng.

| Symbol/line source | Signature/fields |
|---|---|
| [check](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:22>) | `check(name, ok, detail='')` |
| [_trace](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:27>) | `_trace(n=400, dt=0.01)` |
| [_err_checks](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:40>) | `_err_checks(tr)` |
| [t_trace](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:44>) | `t_trace()` |
| [_fp](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:83>) | `_fp(**kw)` |
| [t_provenance](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:90>) | `t_provenance()` |
| [t_g1_parity](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:118>) | `t_g1_parity()` |
| [main](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py:131>) | `main(out=None)` |

**Imports top-level:** `from __future__ import annotations`; `import json`; `import sys`; `import tempfile`; `from pathlib import Path`; `import numpy as np`; `from tests.g1 import PARITY_TIERS, gate_summary`; `from tests.test_step1 import _rows`; `from xsim_core.provenance import check_or_write`; `from xsim_core.trace import Trace, valid_windows, validate`.

### 6.17. [tests/test_step1.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py>)

**Snapshot:** 126 dòng; SHA-256 `58168742b8f9ec3377ee0089e1c63ff996cf7aa1f77efa4b5b8b240be91e9c83`.

**Vai trò:** regression fixes F01/F02/F05/F06/F07/F08 không cần đầy đủ simulator/SB3. main chạy test functions, ghi result rows/JSON nếu được cung cấp path và exit theo kết quả.

**Kiểm:** metric đúng khi đổi frequency; crash không được có completed RMSE; action feasibility; time budget; G1 đủ sims/correct expectation; fingerprint chặn các thay đổi. Các _rows/helper tạo dữ liệu giả có đáp án biết trước.

**Giới hạn:** test synthetic này không chứng minh đã rerun mọi engine, không thay G1/G2 thật. 18 check rows đã ghi trong lượt audit v4 là snapshot cụ thể, không hứa count đó sẽ cố định khi code đổi.

| Symbol/line source | Signature/fields |
|---|---|
| [check](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:25>) | `check(name, ok, detail='')` |
| [t_f01_ideal_tracking_any_freq](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:30>) | `t_f01_ideal_tracking_any_freq()` |
| [t_f05_crash_metrics](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:37>) | `t_f05_crash_metrics()` |
| [t_f02_feasibility](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:51>) | `t_f02_feasibility()` |
| [t_f06_budget](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:59>) | `t_f06_budget()` |
| [_rows](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:69>) | `_rows(sims)` |
| [t_f07_gate](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:82>) | `t_f07_gate()` |
| [t_f08_provenance](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:94>) | `t_f08_provenance()` |
| [main](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py:113>) | `main(out=None)` |

**Imports top-level:** `from __future__ import annotations`; `import json`; `import math`; `import sys`; `import tempfile`; `from pathlib import Path`; `import numpy as np`; `from experiments.evaluate import aggregate, episode_metrics`; `from tests.g1 import gate_summary`; `from xsim_core.budget import naive_mean_sps_hours, train_hours`; `from xsim_core.feasibility import envelope_feasibility`; `from xsim_core.params import cf2x_L250_crazyflow, cf2x_pybullet`; `from xsim_core.provenance import check_or_write, diff_fingerprint`.

### 6.18. [tests/test_trace.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_trace.py>)

**Snapshot:** 43 dòng; SHA-256 `753c36e3c4afa452a66cefca1666e9d7792058db3b82c5e638f956b6daa3bb06`.

**Vai trò:** smoke roundtrip save/load trace synthetic và trace tạo từ adapter. main gọi validate trên cả hai, báo PASS/FAIL/SKIP.

**Dependency:** roundtrip synthetic nhẹ; simulator branch có thể SKIP nếu không import được adapter/backend. Code v4 đọc argv theo vị trí; dạng `python -m tests.test_trace --sim mj` truyền mj qua argv[2], không có argparse đầy đủ cho mọi option.

**Giới hạn:** synthetic roundtrip dùng allclose tolerance chứ không khẳng định bit-exact float64; một trace sim qua validator không chứng minh mọi dataset hoặc M2 hidden state đã lưu.

| Symbol/line source | Signature/fields |
|---|---|
| [main](<D:/uav-drone-project/drone-xsim-v4/tests/test_trace.py:16>) | `main(sim='pyb')` |

**Imports top-level:** `from __future__ import annotations`; `import sys`; `import tempfile`; `from pathlib import Path`; `import numpy as np`; `from xsim_core.trace import Trace, from_adapter_run, validate`.

### 6.19. [xsim_core/__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/__init__.py>)

**Snapshot:** 0 dòng; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

File rỗng để tạo namespace package; không có thuật toán/side effect riêng trong snapshot. Python vẫn dùng nó để tổ chức import. Không có hàm cần chạy trực tiếp.

### 6.20. [xsim_core/budget.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/budget.py>)

**Snapshot:** 25 dòng; SHA-256 `53c1e1a6aa26878ed1b67f4a3d2360d84c00fe2a862f68705e694e7ee9cb5c61`.

**Vai trò:** train_hours(plan,sps,overhead,margin) tính tổng thời gian từng workload đúng `sum(n_runs*steps/SPS)`, cộng overhead/margin và trả tổng giờ cùng bảng rows.

**Input:** plan gồm tuples `(sim,action,steps,n_runs)`; sps là dict key `(sim,action)`. Số bước là policy transitions, không phải physics substeps.

**Hàm naive_mean_sps_hours:** cố ý giữ công thức cũ để đối chứng trong regression; không dùng nó lập budget chính. Module không tự đo SPS, không tự cộng E5/E7/evaluation nếu plan không chứa phần đó.

| Symbol/line source | Signature/fields |
|---|---|
| [train_hours](<D:/uav-drone-project/drone-xsim-v4/xsim_core/budget.py:10>) | `train_hours(plan, sps, overhead_s_per_run=0.0, margin=1.0)` |
| [naive_mean_sps_hours](<D:/uav-drone-project/drone-xsim-v4/xsim_core/budget.py:19>) | `naive_mean_sps_hours(plan, sps)` |

**Imports top-level:** `from __future__ import annotations`.

### 6.21. [xsim_core/closed_loop.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py>)

**Snapshot:** 48 dòng; SHA-256 `224d8316aa2137e1c6b19fa8d0a77f8acf420bda6c98d77212764e84d858ac36`.

**Vai trò:** chạy baseline controller trên adapter, tiện ích reference/replay chẩn đoán; không phải env PPO.

**Hàm:** cmd16 đóng gói reference; circle_ref sinh circle với analytic v/a và offset x để điểm đầu ở x=0; fly điều khiển Mellinger outer100Hz/inner adapter500Hz và trả `(t,X,U)` post-step; lag_rmse trả raw RMSE, best lag và RMSE sau shift.

**Timing:** fly không giữ state ban đầu trong X nên X `(T,13)` và U `(T,4)`, khác Adapter.run `(T+1,13)`. Timestamp lưu sau bước; reference tính ở thời điểm điều khiển trước bước.

**Giới hạn:** lag_rmse tìm lag trên chính trajectory đánh giá là oracle diagnostic, không phải calibration delay hợp lệ để đưa vào primary test. Có helper circle_ref không có nghĩa PPO đã train tracking.

| Symbol/line source | Signature/fields |
|---|---|
| [cmd16](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py:9>) | `cmd16(pos, vel=(0, 0, 0), acc=(0, 0, 0), yaw=0.0)` |
| [circle_ref](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py:13>) | `circle_ref(r=1.0, v=0.5, z=1.0)` |
| [fly](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py:21>) | `fly(adapter, ref_fn, seconds, ctrl: Mellinger \| None=None, s0=None)` |
| [lag_rmse](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py:38>) | `lag_rmse(t, X, ref_fn, max_lag=1.5, dt_search=0.01)` |

**Imports top-level:** `from __future__ import annotations`; `import numpy as np`; `from .controllers.mellinger import Mellinger`.

### 6.22. [xsim_core/conventions.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py>)

**Snapshot:** 94 dòng; SHA-256 `19bceb04ecaec69cf4185a8aa699709a52ed36927209f6702f8191a328465d91`.

**Vai trò:** định nghĩa State, G, motor geometry signs, yaw signs và mixing matrix canonical. Hàm đổi quaternion, Euler→quat, quaternion→R, omega world/body và tilt là nền của mọi module.

**State fields:** pos(3), quat(4 xyzw), vel(3), omega_b(3), rotor optional(4 RPM), t scalar. `hover` dựng state đứng thẳng; `copy` sao arrays; **vec() chỉ nối pos,quat,vel,omega_b**, không có rotor/t.

**Layout chuẩn X:** `[0:3] pos`, `[3:7] quat`, `[7:10] vel`, `[10:13] omega_b`. Phải dùng đúng cả khi đọc adapter.run, closed_loop.fly hoặc trace.from_adapter_run. 13 số không lưu đủ actuator memory.

**Giới hạn:** rotmat hiện viết cho một quaternion 1D; đừng đưa batch vào rồi kỳ vọng broadcast API hoàn chỉnh. G canonical9.81 không có nghĩa native Bullet đã đổi từ9.8 khi config conv.

| Symbol/line source | Signature/fields |
|---|---|
| [expected_motor_signs](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:24>) | `expected_motor_signs()` |
| [quat_wxyz_to_xyzw](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:29>) | `quat_wxyz_to_xyzw(q)` |
| [quat_xyzw_to_wxyz](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:34>) | `quat_xyzw_to_wxyz(q)` |
| [rotmat](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:39>) | `rotmat(q_xyzw)` |
| [quat_from_euler](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:49>) | `quat_from_euler(rpy)` |
| [omega_world_to_body](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:61>) | `omega_world_to_body(q_xyzw, w_world)` |
| [omega_body_to_world](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:65>) | `omega_body_to_world(q_xyzw, w_body)` |
| [tilt_deg](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:69>) | `tilt_deg(q_xyzw)` |
| [class State](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:75>) | pos: np.ndarray, quat: np.ndarray, vel: np.ndarray, omega_b: np.ndarray, rotor: np.ndarray \| None = None, t: float = 0.0 |
| [State.hover](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:85>) | `hover(z=1.0, rotor=None)` |
| [State.copy](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:89>) | `copy(self)` |
| [State.vec](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py:93>) | `vec(self)` |

**Imports top-level:** `from __future__ import annotations`; `from dataclasses import dataclass, field`; `import numpy as np`.

### 6.23. [xsim_core/feasibility.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/feasibility.py>)

**Snapshot:** 26 dòng; SHA-256 `6b785337a91fe2140ff4e39c76872a949e676a06b63f77edac931bfc1ab5c62b`.

**Vai trò:** hàm thuần envelope_feasibility(calib,target,action,alpha,beta), không cần engine. Tính miền RPM từ action decode của source calibration, áp RPM cap target, tính lực theo target rồi chia trọng lượng.

**Output:** rpm_lo/hi, target_hover_rpm, tw_min/max và hover_feasible theo `tw_min <1< tw_max`. CTBR là kiểm collective-thrust envelope quanh hover; không kiểm mọi torque/saturation khi nghiêng.

**Ứng dụng:** xeval gắn cờ những cell không đủ lực hover, tránh đổ mọi failure cho lag/PPO. Đây là điều kiện cần/chẩn đoán theo metadata, chưa chứng minh task nonlinear tracking khả thi và không thay phép đo plant thực tế.

| Symbol/line source | Signature/fields |
|---|---|
| [envelope_feasibility](<D:/uav-drone-project/drone-xsim-v4/xsim_core/feasibility.py:14>) | `envelope_feasibility(calib: DroneParams, target: DroneParams, action: str, alpha: float=0.2, beta: float=0.4)` |

**Imports top-level:** `from __future__ import annotations`; `import numpy as np`; `from .params import DroneParams`.

### 6.24. [xsim_core/params.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py>)

**Snapshot:** 80 dòng; SHA-256 `29add080233a7fbda8b159561bc0b7a4370e64a38f3395701381c6736b0d5869`.

**Vai trò:** dataclass DroneParams cho calibration/controller/mixer. Các field chính mass/J/L_xy, rpm2thrust polynomial, thrust2torque, RPM bounds, tau metadata, g và yaw_sign.

**Hàm:** thrust(u) tính c0+c1*u+c2*u² với u RPM; rpm_for_thrust(f) lấy nghiệm dương quadratic; hover_rpm giải mg/4; thrust_max tính ở rpm_max; from_dict/to_dict giúp lưu metadata JSON.

**Profiles hiện có:** cf2x_pybullet 27 g (đồng nominal MuJoCo), cf2x_L250_crazyflow32.8 g. Không có profile NanoBench40.85 g hoàn chỉnh. Với L250 đa thức có c1 âm nên sqrt(f/kF) sai.

**Giới hạn:** đây không phải toàn bộ vật lý engine; chỉnh J ở đây có thể chỉ đổi controller mà không đổi inertia trong URDF/XML/JAX plant. tau_up/down là metadata xấp xỉ, không phải constructor này tự thêm actuator ODE cho Bullet/MuJoCo.

| Symbol/line source | Signature/fields |
|---|---|
| [class DroneParams](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:19>) | name: str, mass: float, J: np.ndarray, L_xy: float, rpm2thrust: np.ndarray, thrust2torque: float, rpm_max: float, rpm_min: float = 0.0, tau_up: float \| None = None, tau_down: float \| None = None, g: float = G, yaw_sign: float = 1.0, notes: dict = field(default_factory=dict) |
| [DroneParams.thrust](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:34>) | `thrust(self, u)` |
| [DroneParams.rpm_for_thrust](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:38>) | `rpm_for_thrust(self, f)` |
| [DroneParams.hover_rpm](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:45>) | `hover_rpm(self)` |
| [DroneParams.thrust_max](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:49>) | `thrust_max(self)` |
| [DroneParams.from_dict](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:53>) | `from_dict(d: dict)` |
| [DroneParams.to_dict](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:59>) | `to_dict(self)` |
| [cf2x_pybullet](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:64>) | `cf2x_pybullet(mass=0.027, G_=None)` |
| [cf2x_L250_crazyflow](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py:74>) | `cf2x_L250_crazyflow()` |

**Imports top-level:** `from __future__ import annotations`; `from dataclasses import asdict, dataclass, field`; `import numpy as np`; `from .conventions import G`.

### 6.25. [xsim_core/policy_io.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py>)

**Snapshot:** 54 dòng; SHA-256 `1c4bb4486b0f702ad0a8fe7b9fc92385e91b0d75076143ee8f9d1422c244e685`.

**Vai trò:** export actor SB3 và obs running statistics sang policy.npz; load actor NumPy dùng chung khi cross-eval để giảm dependency và giữ cùng inference.

**Export:** kiểm hidden activation Tanh, lưu W/b của policy_net+action_net, obs_mean/var, clip_obs, epsilon, layer count và JSON meta. Không export critic/log-std/optimizer để resume PPO.

**Inference:** normalize `(obs-mean)/sqrt(var+eps)` rồi obs clipping; hidden Tanh; output linear rồi action clipping[-1,1]. NumpyPolicy.meta chứa sim/config/action/calib dùng xeval.

**Parity:** sinh obs ngẫu nhiên theo running moments, đưa cùng normalization cho SB3 deterministic và NumPy, trả max_abs_difference. Chỉ hỗ trợ kiến trúc export đang kiểm; đổi activation/recurrent/obs schema phải sửa exporter và tests, không load actor22D vào obs60D.

| Symbol/line source | Signature/fields |
|---|---|
| [export_sb3](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py:10>) | `export_sb3(model, vecnorm, path, meta: dict \| None=None)` |
| [class NumpyPolicy](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py:28>) | Xem constructor/state trong source |
| [NumpyPolicy.__init__](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py:29>) | `__init__(self, path)` |
| [NumpyPolicy.normalize](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py:38>) | `normalize(self, obs)` |
| [NumpyPolicy.__call__](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py:41>) | `__call__(self, obs)` |
| [parity](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py:48>) | `parity(model, vecnorm, npz_path, n=2000, seed=0)` |

**Imports top-level:** `from __future__ import annotations`; `import json`; `import numpy as np`.

### 6.26. [xsim_core/provenance.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py>)

**Snapshot:** 106 dòng; SHA-256 `99d38d1627dc793fd6689590a6edf1be98d6987d49069f8e5761f4bc33b1ef8c`.

**Vai trò:** fingerprint run và chặn resume khác điều kiện quan trọng. code_hash hash các Python trong package; tree_hash hash source/assets simulator; sim_source_info tìm package thực sự import, path, tree hash và Git SHA; lib_versions ghi dependency versions.

**make_fingerprint:** gộp code, sim/config/engine/action/seed/n_envs, plant, env/controller, PPO, normalization, versions và sim_source. Path runtime tách riêng để đổi máy C/D/Colab không gây mismatch chỉ vì path.

**check_or_write:** run mới chưa có fingerprint thì ghi; có fingerprint thì diff CRITICAL, khác là dừng; match thì ghi thêm resume_log và trả fingerprint hiện tại. Có checkpoint cũ nhưng không fingerprint thì từ chối resume.

**Giới hạn:** hash/version không tự lưu state engine/RNG hoặc bảo đảm kết quả bit-exact. Hash code gồm test source nên sửa test cũng có thể làm resume bị chặn; phải mở run mới thay vì tự vá fingerprint.

| Symbol/line source | Signature/fields |
|---|---|
| [code_hash](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:23>) | `code_hash(root: Path=PKG_ROOT)` |
| [git_sha](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:32>) | `git_sha(root: Path=PKG_ROOT)` |
| [tree_hash](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:40>) | `tree_hash(root: Path, ext=SRC_EXT)` |
| [sim_source_info](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:48>) | `sim_source_info(sim: str)` |
| [lib_versions](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:61>) | `lib_versions()` |
| [_canon](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:71>) | `_canon(x)` |
| [make_fingerprint](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:75>) | `make_fingerprint(sim, config, engine, action, seed, plant: dict, env: dict, ppo: dict, normalization: dict, n_envs: int=1, sim_source: dict \| None=None)` |
| [diff_fingerprint](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:84>) | `diff_fingerprint(old: dict, new: dict, keys=CRITICAL)` |
| [check_or_write](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py:88>) | `check_or_write(run_dir, fp: dict, resuming: bool)` |

**Imports top-level:** `from __future__ import annotations`; `import hashlib`; `import json`; `import subprocess`; `from importlib import metadata`; `from pathlib import Path`.

### 6.27. [xsim_core/trace.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py>)

**Snapshot:** 207 dòng; SHA-256 `8f64a222056fa461eccb7b0f97b94a4678d0917f94021d3cd1e83a2f5d5f3a37`.

**Vai trò:** data contract của real logs/sim traces. SCHEMA khai báo fields/units/mask groups; Trace chứa data/mask/meta, kiểm schema ở constructor; save/load NPZ không dùng pickle.

**Precision:** save t float64, các data còn lại float32, mask bool; load data đổi float64 nhưng không khôi phục precision đã mất. Không hứa roundtrip bit-identical mọi float64 ban đầu.

**Helpers:** schema_errors kiểm cấu trúc; gap_breaks phát hiện timestamp gap; valid_windows lấy start index của window số mẫu length, mọi sample hợp mask và không bắc gap. H50 cần length51. velocity_consistency dùng Savitzky–Golay và search lag; _quat_body_rate sai phân quay; validate tạo rows check/value/ok/level.

**from_adapter_run:** cắt X theo pos0:3/quat3:7/vel7:10/omega10:13; nhận optional rotor_rpm/rotor_cmd có cùng N. Adapter.run trả N state nhưng command gốc có thể N-1, cần quy tắc terminal mask.

**Giới hạn còn mở:** t(N,1) có thể qua schema rồi lỗi sau; masked NaN quaternion vẫn có thể đi vào Rotation toàn mảng; masked position NaN có thể làm nhiễu filter/correlation. valid_windows là công cụ đúng hướng nhưng không tự sửa mọi tiền xử lý. Không filter xuyên gap.

| Symbol/line source | Signature/fields |
|---|---|
| [class Trace](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:39>) | data: dict, mask: dict, meta: dict = field(default_factory=dict) |
| [Trace.__post_init__](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:44>) | `__post_init__(self)` |
| [Trace.n](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:50>) | `n(self)` |
| [Trace.dt](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:54>) | `dt(self)` |
| [Trace.valid](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:57>) | `valid(self, *groups)` |
| [Trace.save](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:63>) | `save(self, path)` |
| [Trace.load](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:71>) | `load(path)` |
| [_ncols](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:78>) | `_ncols(v)` |
| [schema_errors](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:83>) | `schema_errors(data: dict, mask: dict)` |
| [gap_breaks](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:110>) | `gap_breaks(t, factor=1.5)` |
| [valid_windows](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:116>) | `valid_windows(tr: 'Trace', length: int, groups=('mocap',), stride: int=1, factor: float=1.5)` |
| [velocity_consistency](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:128>) | `velocity_consistency(pos, vel, dt, tol=0.3, max_lag=5)` |
| [_quat_body_rate](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:137>) | `_quat_body_rate(q, dt)` |
| [validate](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:144>) | `validate(tr: Trace)` |
| [from_adapter_run](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py:198>) | `from_adapter_run(X, dt, meta, rotor_rpm=None, rotor_cmd=None)` |

**Imports top-level:** `from __future__ import annotations`; `import json`; `from dataclasses import dataclass, field`; `from pathlib import Path`; `import numpy as np`; `from .conventions import G`.

### 6.28. [xsim_core/controllers/__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/__init__.py>)

**Snapshot:** 0 dòng; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

File rỗng để tạo namespace package; không có thuật toán/side effect riêng trong snapshot. Python vẫn dùng nó để tổ chức import. Không có hàm cần chạy trực tiếp.

### 6.29. [xsim_core/controllers/mellinger.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py>)

**Snapshot:** 213 dòng; SHA-256 `3abba87ba8fea87ec3f16c1f376eab087131c31ee0d71582d12647bee2940fc8`.

**Vai trò:** port NumPy controller Crazyflow/firmware, có memory tích phân và angular-rate trước. Là baseline cổ điển; có 4 tầng hàm được parity với JAX.

**Gain loading:** load_gains đọc `<CRAZYFLOW_REPO>/crazyflow/control/mellinger/params.toml` nếu có; nếu không dùng dictionary nhúng cho L250. Khối lượng fallback trong firmware core không tự là mass plant; class Mellinger thay mass theo plant hoặc override.

**Pipeline:** state2attitude nhận position/velocity/acc/yaw reference và state → `[roll,pitch,yaw,T]`; attitude2force_torque hoặc body_rate2force_torque → force/torque; force_torque2rotor_vel → RPM qua inverse thrust map và saturation. Các helper Euler/yaw/PWM chuyển representation và đơn vị theo port.

**Class methods:** reset xóa integral/previous commands; state_cmd chạy outer loop; att_to_rpm chạy inner loop; rate_to_rpm là nhánh firmware body-rate có memory. PPO CTBR hiện dùng RateP riêng, không gọi mặc định nhánh firmware này.

**Reference cmd16:** `[pos3,vel3,acc3,quat4,omega3]`; đừng nhầm nó với State.vec13 hoặc obs22. Full state2attitude dùng các phần reference cần thiết theo implementation, không mặc định mọi field cmd16 được cả stack sử dụng.

**Giới hạn:** parity chứng minh công thức port khớp source trong probe, không chứng minh gains hợp mọi sim. Mixer thrust saturation có bước hạ đồng loạt force khi motor cao nhất vượt max; không chỉ clip độc lập mỗi RPM. Giữ attribution nguồn khi phát hành.

| Symbol/line source | Signature/fields |
|---|---|
| [load_gains](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:39>) | `load_gains(drone='cf2x_L250', repo=None)` |
| [_euler2mat](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:53>) | `_euler2mat(rpy)` |
| [_mat2euler](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:62>) | `_mat2euler(M)` |
| [_yaw](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:66>) | `_yaw(q_xyzw)` |
| [pwm2force](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:71>) | `pwm2force(pwm, thrust_max, pwm_max)` |
| [force2pwm](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:75>) | `force2pwm(thrust, thrust_max, pwm_max)` |
| [state2attitude](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:79>) | `state2attitude(pos, quat, vel, cmd, pos_err_i, ctrl_freq, *, mass, kp, kd, ki, gravity_vec, mass_thrust, int_err_max, thrust_max, pwm_max)` |
| [_attitude2force_torque](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:101>) | `_attitude2force_torque(quat, ang_vel, rpy_des, ang_vel_des, force_des, prev_ang_vel, prev_ang_vel_des, rot_err_i, ctrl_freq, *, kR, kw, ki_m, kd_omega, int_err_max, torque_pwm_max, thrust_max, pwm_max, L, thrust2torque, mixing_matrix)` |
| [attitude2force_torque](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:126>) | `attitude2force_torque(quat, ang_vel, cmd, prev_ang_vel, rot_err_i, ctrl_freq, **g)` |
| [body_rate2force_torque](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:131>) | `body_rate2force_torque(quat, ang_vel, cmd, prev_ang_vel, prev_cmd, rot_err_i, ctrl_freq, **g)` |
| [force_torque2rotor_vel](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:139>) | `force_torque2rotor_vel(force, torque, *, thrust_min, thrust_max, L, rpm2thrust, thrust2torque, mixing_matrix)` |
| [_pick](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:148>) | `_pick(d: dict, keys)` |
| [class Mellinger](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:157>) | Xem constructor/state trong source |
| [Mellinger.__init__](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:165>) | `__init__(self, plant: DroneParams, mass: float \| None=None, gains: dict \| None=None, state_freq=100, att_freq=500, rate_mode=False)` |
| [Mellinger.reset](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:185>) | `reset(self)` |
| [Mellinger.state_cmd](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:193>) | `state_cmd(self, s, cmd16)` |
| [Mellinger.att_to_rpm](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:199>) | `att_to_rpm(self, s, att_cmd=None)` |
| [Mellinger.rate_to_rpm](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py:207>) | `rate_to_rpm(self, s, rate_cmd)` |

**Imports top-level:** `from __future__ import annotations`; `import os`; `import tomllib`; `from pathlib import Path`; `import numpy as np`; `from ..params import DroneParams`; `from ..conventions import rotmat as _quat2mat`.

### 6.30. [xsim_core/controllers/rate.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py>)

**Snapshot:** 45 dòng; SHA-256 `a6bdc7f582bc9e24c66d2811c91a010682de6bc75ff70538e8129de44c453df3`.

**Vai trò:** controller P body-rate cho action CTBR thực tế của PPO. `RateP` lưu J_calib, K=(8,8,4), mixer với bounds/geometry/thrust map và yaw_sign được truyền từ target.

**Interface:** `rate_to_rpm(s,rate_cmd)` nhận `[wx,wy,wz,T_N]`, tính torque `J @ (K*(wcmd-omega_b))`, gọi force_torque2rotor_vel. `reset` hiện không có dynamic memory.

**Phân biệt thứ tự:** policy action CTBR đặt thrust ở a0; hàm controller lại nhận thrust ở phần tử cuối rate_cmd. Env chịu trách nhiệm đổi thứ tự. Đây không phải Mellinger full attitude controller.

**Giới hạn:** P gain dùng chung không chứng minh ổn định cho mọi plant/lag/saturation. Mixer biết yaw signs target kể cả src-calib; phải nêu giả định thông tin khi so transfer.

| Symbol/line source | Signature/fields |
|---|---|
| [class RateP](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py:28>) | Xem constructor/state trong source |
| [RateP.__init__](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py:29>) | `__init__(self, calib: DroneParams, k_omega=K_OMEGA, yaw_sign: float \| None=None)` |
| [RateP.reset](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py:38>) | `reset(self)` |
| [RateP.rate_to_rpm](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py:41>) | `rate_to_rpm(self, s, rate_cmd)` |

**Imports top-level:** `from __future__ import annotations`; `import numpy as np`; `from ..params import DroneParams`; `from .mellinger import force_torque2rotor_vel`.

### 6.31. [xsim_data/__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/__init__.py>)

**Snapshot:** 0 dòng; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

File rỗng để tạo namespace package; không có thuật toán/side effect riêng trong snapshot. Python vẫn dùng nó để tổ chức import. Không có hàm cần chạy trực tiếp.

### 6.32. [xsim_data/idsia.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py>)

**Snapshot:** 91 dòng; SHA-256 `578fb5d2a6ffafa6501c57887ee3688fbe74509325ccbc80a028eee25a464f29`.

**Vai trò:** loader main `data/train/*.csv` + `data/test/*.csv`, optional dict raw dev để ghép actuator command/pin/setpoint.

**Main:** pos/quaternion/velocity/omega body; m*_rads là RPM đo được biểu diễn rad/s, đổi `*60/(2*pi)` sang RPM. Không lấy nó làm motor command. Acc body có sẵn; rate100Hz; mass0.045 là giả thiết code baseline.

**Raw matching:** _offset quét positive sample offsets theo correlation x; match_raw chỉ so cùng family; chọn best run/offset rồi cắt raw. Main square_run1 khớp raw square_run5 theo audit. Không có guard mạnh cho mọi trường hợp thiếu/short raw, vì vậy phải kiểm correlation/length và identity trong manifest.

**Manifest:** rows/windows_h50/hash/family/split; thêm raw_run/offset/correlation khi có. RAW_NAMES liệt kê16 chuyến, raw_only row không phải thêm flight vào prediction test.

**Giới hạn:** file này không tải raw dev từ Internet; cần caller cung cấp raw DataFrames đã đọc/resample đúng. `main_csvs` glob data/*/*.csv nên phải kiểm tree chứa đúng train/test. Hàm loader/manifest chuẩn hóa không tự hoàn thành E2 SysID.

| Symbol/line source | Signature/fields |
|---|---|
| [main_csvs](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py:27>) | `main_csvs(repo)` |
| [_offset](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py:31>) | `_offset(a, b, maxo=900)` |
| [match_raw](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py:39>) | `match_raw(main: pd.DataFrame, name: str, raw: dict)` |
| [load_trace](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py:48>) | `load_trace(csv: Path, raw: dict \| None=None)` |
| [build_manifest](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py:75>) | `build_manifest(repo, raw: dict \| None=None)` |

**Imports top-level:** `from __future__ import annotations`; `import hashlib`; `from pathlib import Path`; `import numpy as np`; `import pandas as pd`; `from xsim_core.trace import Trace`.

### 6.33. [xsim_data/nanobench.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py>)

**Snapshot:** 101 dòng; SHA-256 `3b064e001402dffb23490379c940a438d3b5b017f9ffa1d7d3604d5d63cc12d3`.

**Vai trò:** loader của nhóm cho `datasets/dataset/*.csv` NanoBench và metadata `_metadata.yaml`; không đọc nhầm `benchmarks/task1_sysid/data` chứa dataset khác/LFS pointers.

**Chuyển đổi:** t về đầu trace; quat xyzw normalize và thay quaternion invalid để tiếp tục array processing; omega Vicon world→body theo giả định README được ghi meta; IMU acc g×9.81; motor_voltage=clippedPWM/65535*Vbat. Không có rotor RPM đo.

**Masks:** mocap finite/quat norm; IMU norm<4g; motor0..65535; vbat2.8..4.4V; setpoint z0..3m; EKF position deviation; airborne cao hơn ground đầu chuyến0.1m; velocity consistency riêng. Đây là quality heuristics cụ thể, chưa là mọi điều kiện hợp lệ khoa học.

**Manifest:** đọc metadata, hash raw CSV, ghi rows/split/dup_of/is_dup/no_takeoff/use_dynamics và bad fractions. Split theo trajectory family. Controller label theo filename có `_mell` là heuristic, không thay chứng minh firmware thật.

**Giới hạn:** dữ liệu hiện không đủ phân biệt chắc frame omega Vicon ở mọi trường hợp; ghi giả định khi nhận dạng rotation. Duplicate exclusion và no_takeoff không đồng nghĩa xóa các file nguồn. Metadata vẫn phải giữ để biết params/speed/session.

| Symbol/line source | Signature/fields |
|---|---|
| [dataset_dir](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py:30>) | `dataset_dir(repo)` |
| [flight_meta](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py:34>) | `flight_meta(csv: Path)` |
| [load_trace](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py:45>) | `load_trace(csv: Path, split=None)` |
| [build_manifest](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py:85>) | `build_manifest(repo)` |

**Imports top-level:** `from __future__ import annotations`; `import hashlib`; `import re`; `from pathlib import Path`; `import numpy as np`; `import pandas as pd`; `from xsim_core.conventions import G`; `from xsim_core.trace import Trace`.


<a id="m07"></a>
## 7. Theo dõi một lần chạy từ đầu đến cuối

### 7.1 PPO train hiện tại

```mermaid
flowchart TD
    CLI[run_train.main: CLI/config] --> PROBE[XSimEnv probe + describe]
    PROBE --> FP[provenance: check_or_write]
    FP --> VEC[Monitor + DummyVecEnv + VecNormalize]
    VEC --> PPO[SB3 PPO CPU]
    PPO --> ENV[XSimEnv.step: decode/reward/termination]
    ENV --> RATE[CTBR: RateP + mixer]
    ENV --> RPM[RPM: hold rotor command]
    RATE --> AD[make_adapter: pyb/mj/cf]
    RPM --> AD
    AD --> SIM[upstream simulator + physics engine]
    SIM --> STATE[State canonical]
    STATE --> ENV
    PPO --> CK[checkpoint ZIP + matching vecnorm]
    CK --> EXPORT[policy_io: actor NPZ + parity]
    EXPORT --> EVAL[evaluate: source validation]
    EVAL --> RESULT[result.json + per-episode rows]
```

Ở 100/500/1000 Hz: một policy transition = 5 lần controller/adapter = 10 physics substeps. Đường RPM gộp command hằng; CTBR phải quan sát state mới để cập nhật rate controller. Dữ liệu thật không nằm trực tiếp trong rollout PPO của implementation này.

### 7.2 Cross-evaluation

`xeval.main` → tìm policy.npz → đọc meta/calib → tạo target XSimEnv → evaluate trên seed list → feasibility → cells/episodes JSON. Actor/normalization đóng băng. Config target, source calibration và native plant không được hiểu như cùng một thứ. Không có target adaptation, tracking family loop hay LOSO DR training được cài sẵn.

### 7.3 Data pipeline

Raw CSV + YAML NanoBench / main CSV + optional raw IDSIA → xsim_data loader → Trace(data,mask,meta) → manifest/validate/G2 → notebook fit/feature → summary/CSV/figures → atlas. Loader là chuẩn hóa; fit code E2 nằm trong KB/prototype và cần protocol hoàn chỉnh, không tự là một module SysID production đã xong.

### 7.4 Controller baseline

Reference `ref_fn(t)` → cmd16 → Mellinger.state_cmd outer loop → att_to_rpm inner loop → adapter → State → `fly` X/U → lag_rmse/metrics. Có controller rollout khác với train policy và khác replay log motor commands.

<a id="m08"></a>
## 8. Tests: chạy file nào để kiểm phần nào?

| File | Phần kiểm | Dependency/phạm vi |
|---|---|---|
| test_step1.py | timing metric, failure handling, feasibility, budget, gate completeness, provenance | Synthetic, không cần đủ backend |
| test_feedback.py | trace/provenance/parity regression bổ sung | Không bao phủ mọi edge case |
| test_trace.py | NPZ roundtrip và một trace từ adapter | Nhánh sim có thể SKIP |
| g1.py | motor signs, hover, fall/rotation, dt convergence, DYN pair, reset/timing, controller parity | Full gate cần đủ3 sim |
| parity.py | Mellinger NumPy/JAX 4 tầng | JAX x64 và Crazyflow |
| g2.py | manifests/splits/data integrity và motor signs | Data thật đúng folder; optional raw |

Gate G1 xét expected outcomes. Native failure đúng dự kiến vẫn có thể góp vào gate PASS. G2 không chứng minh E2 nhận dạng đúng, và AST parse không thay tests. Hướng dẫn A–Z có CLI đầy đủ; tại đây không lặp một loạt lệnh train lớn.

<a id="m09"></a>
## 9. Simulator A: gym-pybullet-drones và bản paper 2021

Root hiện hành: [gym-pybullet-drones](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones). Repo này có 33 Python files trong snapshot. Bản [gym-pybullet-drones-paper2021](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021) có 49, phục vụ đọc/tái lập code paper cũ; không tự là package adapter đang import.

| Path trong root hiện hành | Vai trò |
|---|---|
| gym_pybullet_drones/envs/BaseAviary.py | Khởi tạo Bullet, assets/constants, step, kinematics, lực/mô-men, ground effect/drag/downwash, DYN |
| envs/CtrlAviary.py | Interface rotor command mà PybAdapter sử dụng |
| envs/BaseRLAviary.py, HoverAviary.py, MultiHoverAviary.py, VelocityAviary.py | Env/task RL upstream; PPO của nhóm dùng XSimEnv riêng |
| control/BaseControl.py, DSLPIDControl.py, CTBRControl.py, MRACControl.py | Controller upstream; không phải tất cả được gọi trong benchmark nhóm |
| utils/enums.py | DroneModel, Physics, action/obs enum; kiểm mode đang bật |
| utils/Logger.py, utils.py | Logging/hỗ trợ; không chứa PPO weights của nhóm |
| assets/*.urdf, meshes/model assets | Mass/inertia/geometry, KF/KM và thông số model; không chỉ file .py quyết định plant |
| examples/ | PID, velocity, learning, downwash, multi-agent demos |
| tests/ | Tests upstream, độc lập tests G1 của nhóm |
| pyproject.toml | Packaging/dependencies, không thay environment lock đã chạy |

Tên envs/control ở bảng viết ngắn sau prefix `gym_pybullet_drones/`. `pybullet` thực thi engine native trong package cài đặt ngoài repo; repo cung cấp wrapper và force laws. Sửa BaseAviary hoặc URDF phải kiểm đúng package path import và thay fingerprint/version.

Bản 2021 có assignments/examples/experiments/ros2 và API cũ. Không copy một ví dụ cũ vào package mới rồi mặc định tham số constructor/step API tương thích. Toàn bộ Python hai bản đều có trong mục19 để tra tên lớp/hàm.

<a id="m10"></a>
## 10. Simulator B: MuJoCo-Drones-Gym

Root: [MuJoCo-drones-gym](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym), **48 Python files**.

| Path trong root | Vai trò |
|---|---|
| multi_drone_mujoco/envs/base_aviary.py | Init model/data, rotor physics, explicit DYN, state caching; MjAdapter import trực tiếp |
| envs/hover_aviary.py, velocity_aviary.py, formation_aviary.py, race_aviary.py, fly_through_aviary.py | Tasks upstream, khác task hover XSimEnv của nhóm |
| control/pid_control.py, dsl_pid_control.py | Controller minh họa/upstream |
| utils/enums.py, logger.py | Mode definitions và logging |
| assets/XML/URDF có trong tree | Model geometry/inertia/fluid; engine nhận XML và các sửa runtime |
| bench/ | baseline/calibrate/compare/env/verify hỗ trợ benchmark upstream; không tự thay G1/G2 |
| wrappers/ | wind, curriculum, obstacles; phải bật rõ mới có tác dụng |
| rendering/, vec/, vectorized/ | Rendering/vector wrapper; không tự kích hoạt trong SB3 DummyVecEnv của nhóm |
| tests/, examples/ | Kiểm/demo upstream |
| render_demos*.py | Sinh demo/render; không phải train main project |
| setup.py, pyproject.toml, *.egg-info | Cài đặt/metadata; không phải trained model |

Các path `envs/...` viết ngắn sau `multi_drone_mujoco/`. Module import tên `multi_drone_mujoco`, distribution có thể tên khác. Engine MuJoCo cài ngoài repo; mode DYN dùng Python code, không phải MJC engine.

**Cần nhớ:** chirality native còn khác sau đổi motor order; DYN quaternion native có lỗi đã ghi nhận; fluid drag có thể bật trong XML. Nếu cần matched vehicle, sửa plant fields thực tế và kiểm G1, không chỉ sửa controller params.py.

<a id="m11"></a>
## 11. Simulator C: Crazyflow và Crazyflow experiments

Root simulator: [crazyflow](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow), **175 Python files kể cả build copies**. Root thí nghiệm paper: [crazyflow_experiments](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments), **150 Python files**. Đây là hai repo khác nhau.

| Path trong simulator root | Vai trò |
|---|---|
| crazyflow/sim/sim.py | Sim class và API mutable-facing mà adapter gọi |
| sim/data.py, functional.py, pipeline.py, integration.py, dynamics.py | Batched state/params, functional stepping, integration và chọn dynamics |
| dynamics/first_principles/dynamics.py | Rigid-body, force/torque polynomial, rotor dynamics, rotor inertia và drag |
| dynamics/first_principles/params.toml | Profile L250 và các drone khác; xem units, TODO và domain mỗi hệ số |
| dynamics/so_rpy*/, core.py, symbols.py, utils/ | Các dynamics abstraction, symbolic/identification helpers |
| control/mellinger/control.py, params.toml | Mellinger JAX/gains gốc cho port/parity |
| control/core.py, transform.py và các controller subfolder | Điều khiển/đổi interface; không cùng file với dynamics |
| drones/*.xml | Drone assets/geometry |
| sim/, plugins hoặc plugin modules theo inventory | Hạ tầng sim/effects; kiểm file cụ thể ở mục19/24 |
| examples/plugins/ground_effect.py, downwash.py, action_delay.py, randomize.py, disturbance.py, imu.py | Ví dụ cách bật effects/DR/sensor; không mặc định adapter đã dùng |
| envs/ | Env Gym upstream, khác env wrapper của nhóm |
| benchmark/ | Throughput/compile/plot benchmarks upstream |
| tests/, docs/, examples/ | Kiểm, tài liệu, demo |
| build/lib/ | Bản build, có thể lặp source; không sửa nó để mong source import thay |
| pixi.lock, pyproject.toml | Dependency config của upstream, cần đối chiếu runtime của nhóm |

Sau dòng đầu, nhiều path viết ngắn sau `crazyflow/`. Đừng nhầm `crazyflow/dynamics/...` với `crazyflow/sim/dynamics.py`: một bên là model equations, một bên là hạ tầng chọn/thực thi dynamics. Trong repo experiments, xem package `crazyflow_experiments/` và các thư mục controller/task/train/eval theo catalog; không có nghĩa nhóm đang dùng PPO của repo đó thay SB3.

Submodules được khai báo trong `.gitmodules` chưa chắc đã được initialize đầy đủ. Dùng file có thực trên D và commit manifest; một folder submodule trống không tương đương code đã cài. JAX/GPU throughput paper không trực tiếp áp cho wrapper một world NumPy↔JAX hiện tại.

<a id="m12"></a>
## 12. NanoBench: đúng dataset root, từng nhóm cột và các benchmark con

Root: [nanobench-iros2026](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026), **43 Python files**. Dữ liệu bay brushed dùng cho loader nhóm nằm ở [datasets/dataset](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset): **107 CSV + 107 YAML**, CSV52 cột. Audit trước xác định87 nội dung flight unique,20 duplicate;85 unique dùng dynamics sau loại2 no-takeoff.

### 12.1 Toàn bộ 52 cột raw và cách sử dụng

| # | Cột | Ý nghĩa/cách dùng |
|---|---|---|
| 1 | t | Time s; kiểm time origin/interval/gaps |
| 2 | px | Vicon position world, m |
| 3 | py | Vicon position world, m |
| 4 | pz | Vicon position world, m |
| 5 | qx | Vicon orientation quaternion xyzw |
| 6 | qy | Vicon orientation quaternion xyzw |
| 7 | qz | Vicon orientation quaternion xyzw |
| 8 | qw | Vicon orientation quaternion xyzw |
| 9 | roll | Euler Vicon; audit xác định radian, ưu tiên quaternion |
| 10 | pitch | Euler Vicon; audit xác định radian, ưu tiên quaternion |
| 11 | yaw | Euler Vicon; audit xác định radian, ưu tiên quaternion |
| 12 | vx | Velocity world m/s; kiểm derivative/timing |
| 13 | vy | Velocity world m/s; kiểm derivative/timing |
| 14 | vz | Velocity world m/s; kiểm derivative/timing |
| 15 | wx_vicon | Angular rate Vicon; loader đổi world→body theo giả định ghi meta |
| 16 | wy_vicon | Angular rate Vicon; loader đổi world→body theo giả định ghi meta |
| 17 | wz_vicon | Angular rate Vicon; loader đổi world→body theo giả định ghi meta |
| 18 | imu_acc_x | IMU specific force g; loader nhân9.81 |
| 19 | imu_acc_y | IMU specific force g; loader nhân9.81 |
| 20 | imu_acc_z | IMU specific force g; loader nhân9.81 |
| 21 | imu_gyro_x | IMU gyro body rad/s |
| 22 | imu_gyro_y | IMU gyro body rad/s |
| 23 | imu_gyro_z | IMU gyro body rad/s |
| 24 | motor_motor_m1 | Motor PWM sau bù pin; không phải RPM |
| 25 | motor_motor_m2 | Motor PWM sau bù pin; không phải RPM |
| 26 | motor_motor_m3 | Motor PWM sau bù pin; không phải RPM |
| 27 | motor_motor_m4 | Motor PWM sau bù pin; không phải RPM |
| 28 | est_stateEstimate_x | Onboard estimator p/v/a; không phải Vicon ground truth |
| 29 | est_stateEstimate_y | Onboard estimator p/v/a; không phải Vicon ground truth |
| 30 | est_stateEstimate_z | Onboard estimator p/v/a; không phải Vicon ground truth |
| 31 | est_stateEstimate_vx | Onboard estimator p/v/a; không phải Vicon ground truth |
| 32 | est_stateEstimate_vy | Onboard estimator p/v/a; không phải Vicon ground truth |
| 33 | est_stateEstimate_vz | Onboard estimator p/v/a; không phải Vicon ground truth |
| 34 | est_stateEstimate_ax | Onboard estimator p/v/a; không phải Vicon ground truth |
| 35 | est_stateEstimate_ay | Onboard estimator p/v/a; không phải Vicon ground truth |
| 36 | est_stateEstimate_az | Onboard estimator p/v/a; không phải Vicon ground truth |
| 37 | att_stateEstimate_roll | Onboard estimated attitude, unit theo firmware/field |
| 38 | att_stateEstimate_pitch | Onboard estimated attitude, unit theo firmware/field |
| 39 | att_stateEstimate_yaw | Onboard estimated attitude, unit theo firmware/field |
| 40 | att_stateEstimate_qx | Onboard estimated attitude, unit theo firmware/field |
| 41 | att_stateEstimate_qy | Onboard estimated attitude, unit theo firmware/field |
| 42 | att_stateEstimate_qz | Onboard estimated attitude, unit theo firmware/field |
| 43 | att_stateEstimate_qw | Onboard estimated attitude, unit theo firmware/field |
| 44 | sp_ctrltarget_x | Controller reference/setpoint, không phải measured state |
| 45 | sp_ctrltarget_y | Controller reference/setpoint, không phải measured state |
| 46 | sp_ctrltarget_z | Controller reference/setpoint, không phải measured state |
| 47 | sp_ctrltarget_yaw | Controller reference/setpoint, không phải measured state |
| 48 | pid_controller_roll | Controller internals; kiểm logged/zero-filled và semantics |
| 49 | pid_controller_pitch | Controller internals; kiểm logged/zero-filled và semantics |
| 50 | pid_controller_yaw | Controller internals; kiểm logged/zero-filled và semantics |
| 51 | pid_controller_cmd_thrust | Controller internals; kiểm logged/zero-filled và semantics |
| 52 | pwr_pm_vbat | Vbat V, source10Hz rồi align/hold |

`motor_motor_m1..m4` là PWM, không phải RPM. Điện áp motor hiệu dụng cần Vbat và biết firmware bù pin; IMU acceleration g phải đổi đơn vị. Vicon omega/frame và controller labels có giả định/heuristic đã ghi trong loader. Các cột estimator/setpoint/controller không phải ground truth độc lập.

### 12.2 YAML đi cùng flight

Một CSV có metadata `<stem>_metadata.yaml`: trajectory_id/type/category/repetition; recording_start/end_utc; crazyflie_id; firmware_version; battery_voltage_start/end; params; row_counts theo stream. Params có thể là altitude/duration/amplitude/frequency/radius/speed tùy task; không ép mọi flight dùng chung bộ params.

Ví dụ A1b_multisine_sysid_rep1 có15 components, dải0.1–5Hz, nominal altitude1.1m, amplitude x/y0.8m/z0.35m; đó là metadata của stimulus, không phải state đo. row_counts theo stream trước align không nhất thiết bằng số hàng CSV đã đồng bộ.

### 12.3 Các folder benchmark không phải cùng loại dữ liệu

| Folder trong repo | Vai trò và cách đọc |
|---|---|
| datasets/dataset/build_dataset.py | Xây dữ liệu aligned từ nguồn theo script; không phải PPO |
| benchmarks/task1_sysid/ | Worktree/baselines SysID; xem dataset/models/train/test/results/utils |
| benchmarks/task1_sysid/data/ | **Trong snapshot hiện có Git LFS pointers**, không phải mặc định raw NanoBench52 cột |
| benchmarks/task2_control/ | BC-MLP, BC-LSTM, MPPI, learned dynamics và rollout/evaluation |
| task2_control/pid_mell_data/ | PID/Mellinger recordings; tách khỏi rollout model học |
| task2_control/results/tables/ | Bảng kết quả, không phải input flight logs |
| benchmarks/task3_stateEst/ | PID/Mellinger trefoil và đánh giá estimator |
| benchmarks/results/tables/ | Bảng tổng hợp các task |
| benchmarks/utils/ | Loader/metrics/plotting chung upstream |

File `benchmarks/task1_sysid/data/test/melon_...csv` trong snapshot bắt đầu bằng `version https://git-lfs.github.com/spec/v1`. Nó là văn bản pointer3 dòng dù có đuôi CSV; phải lấy object LFS đúng commit hoặc dùng primary IDSIA checkout phù hợp, không pd.read_csv rồi coi đó là flight3 samples. LFS pointers cũng có thể xuất hiện ở predictions/weights. Kiểm từng file, không suy từ extension.

Không mặc định NanoBench đã có wrapper `run_nanobench_sysid.py`: audit snapshot ghi wrapper README nhắc tới không hiện diện. Phần này cần xác minh/port nếu tái lập Task1 trên brushed; không sử dụng bộ brushless lồng trong Task1 để đổi nhãn thành NanoBench brushed.

<a id="m13"></a>
## 13. IDSIA: main CSV, raw dev, model và prediction outputs

Root: [nanodrone-sysid-benchmark](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark), **36 Python files**.

| Path | Ý nghĩa |
|---|---|
| data/train/*.csv | 12 flight main (chirp/random/square),55,599 sample theo snapshot |
| data/test/*.csv | 3 melon flight,6,499 mỗi file; tổng19,497 |
| dataset/dataset.py | Dataset/window loader upstream; folder dataset này là code, không phải raw data root |
| models/models.py | Các predictor model definitions; không phải PPO policy |
| train/train_lstm.py, train_residual.py, train_phys+res.py, losses.py | Fit predictors theo benchmark |
| test/test_naive.py, test_physics.py, test_residual.py, test_lstm.py, test_phys+res.py | Multi-horizon prediction/evaluation; tên test ở đây không nhất thiết unit test pytest |
| nonlinear_benchmarks/ | Submodule/package metrics/benchmark utilities; có ví dụ benchmark khác ngoài drone |
| utils/ | Metrics, plotting, quaternion/topic/export helpers |
| out/predictions/ | Predictions từng model/horizon, không phải raw CSV bổ sung |
| out/export/, scalers/, results/ | Export/runtime benchmark, fitted normalization, bảng/hình |
| animations/, media/, figures/, examples/ | Minh họa/báo cáo; không phải thêm flight độc lập |

### 13.1 Toàn bộ21 cột main

| # | Cột | Ý nghĩa |
|---|---|---|
| 1 | t | Time s |
| 2 | x | Position world m |
| 3 | y | Position world m |
| 4 | z | Position world m |
| 5 | qx | Quaternion xyzw body→world |
| 6 | qy | Quaternion xyzw body→world |
| 7 | qz | Quaternion xyzw body→world |
| 8 | qw | Quaternion xyzw body→world |
| 9 | vx | Velocity world m/s |
| 10 | vy | Velocity world m/s |
| 11 | vz | Velocity world m/s |
| 12 | wx | Angular velocity body rad/s |
| 13 | wy | Angular velocity body rad/s |
| 14 | wz | Angular velocity body rad/s |
| 15 | m1_rads | Rotor speed đo rad/s; đổi sang RPM trong loader |
| 16 | m2_rads | Rotor speed đo rad/s; đổi sang RPM trong loader |
| 17 | m3_rads | Rotor speed đo rad/s; đổi sang RPM trong loader |
| 18 | m4_rads | Rotor speed đo rad/s; đổi sang RPM trong loader |
| 19 | ax_body | Specific force body m/s² theo main schema |
| 20 | ay_body | Specific force body m/s² theo main schema |
| 21 | az_body | Specific force body m/s² theo main schema |

m*_rads là mechanical rotor speed **đo**, rad/s; main không có raw motor commands. eRPM→mechanical RPM cần chia số cặp cực6 theo mapping đã audit; không nhầm eRPM/6 với rad/s/6. Main acc_body không tự là world linear acceleration.

### 13.2 Raw dev thực sự có ở đâu?

Source v4 khai báo commit dev và RAW_NAMES16 flight nhưng **không tải chúng**. Inventory D hiện không có một directory16 raw CSV đầy đủ. Một file exploratory Parquet nằm tại [raw-idsia-dev](D:/uav-drone-project/analysis/mechanism-design-v1/raw-idsia-dev); không phải toàn bộ raw dev.

Lượt audit giữ **16 raw CSV đã export** tại [C workspace raw-idsia-dev](C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev). Đây là audit working data, chưa được chuyển thành dataset canonical trên D. G2 v4 có thể nhận đúng directory này qua `--idsia-raw`, sau khi đối chiếu commit/manifest; không trỏ vào file Parquet lẻ trên D.

CSV export có một cột index trống tên đầu tiên và **70 kênh dữ liệu**; g2 dùng `pd.read_csv(index_col=0)` để bỏ index. Các nhóm kênh:

| Nhóm raw | Tín hiệu | Diễn giải |
|---|---|---|
| State/time | t,x,y,z,qx,qy,qz,qw,yaw,pitch,roll,vx,vy,vz,wx,wy,wz,ros_timestamp | State/time đã align; kiểm source clocks |
| Pose stream | *_poses, ros_timestamp poses chung theo schema | Dữ liệu pose nguồn; không thêm flight mới |
| Motor | m1..m4_thrust, m1..m4_erpm, ros_timestamp_motors | Command normalized và electrical RPM; mechanical RPM=eRPM/6 |
| Wrench/IMU | thrust, torque_roll, torque_pitch, **torch_yaw**, ax,ay,az,ros_timestamp_image_accel | Giữ đúng tên torch_yaw trong file; không tự coi nó là yaw torque đã kiểm |
| Setpoint | x/y/z/q/Euler/v/omega_setpoint và ros_timestamp_setpoint | Reference, không phải measured future state |
| Power/status | Vbat, can_be_armed,is_armed,auto_arm,can_fly,is_flying,is_tumbled,is_locked | Pin và flight-state flags |

Exports được chuẩn bị/aligned theo pipeline audit; loader hiện không tự resample dữ liệu ROS thô nếu cung cấp một format khác. Mục22 có danh sách16file, số dòng và hash để bàn giao đúng root này.

**Schema raw đầy đủ, giữ đúng tên và thứ tự sau khi bỏ index CSV:**

| # | Tên cột raw |
|---|---|
| 1 | t |
| 2 | x |
| 3 | y |
| 4 | z |
| 5 | qx |
| 6 | qy |
| 7 | qz |
| 8 | qw |
| 9 | yaw |
| 10 | pitch |
| 11 | roll |
| 12 | vx |
| 13 | vy |
| 14 | vz |
| 15 | wx |
| 16 | wy |
| 17 | wz |
| 18 | ros_timestamp |
| 19 | x_poses |
| 20 | y_poses |
| 21 | z_poses |
| 22 | qx_poses |
| 23 | qy_poses |
| 24 | qz_poses |
| 25 | qw_poses |
| 26 | yaw_poses |
| 27 | pitch_poses |
| 28 | roll_poses |
| 29 | m1_thrust |
| 30 | m2_thrust |
| 31 | m3_thrust |
| 32 | m4_thrust |
| 33 | m1_erpm |
| 34 | m2_erpm |
| 35 | m3_erpm |
| 36 | m4_erpm |
| 37 | ros_timestamp_motors |
| 38 | thrust |
| 39 | torque_roll |
| 40 | torque_pitch |
| 41 | torch_yaw |
| 42 | ax |
| 43 | ay |
| 44 | az |
| 45 | ros_timestamp_image_accel |
| 46 | x_setpoint |
| 47 | y_setpoint |
| 48 | z_setpoint |
| 49 | qx_setpoint |
| 50 | qy_setpoint |
| 51 | qz_setpoint |
| 52 | qw_setpoint |
| 53 | yaw_setpoint |
| 54 | pitch_setpoint |
| 55 | roll_setpoint |
| 56 | vx_setpoint |
| 57 | vy_setpoint |
| 58 | vz_setpoint |
| 59 | wx_setpoint |
| 60 | wy_setpoint |
| 61 | wz_setpoint |
| 62 | ros_timestamp_setpoint |
| 63 | Vbat |
| 64 | can_be_armed |
| 65 | is_armed |
| 66 | auto_arm |
| 67 | can_fly |
| 68 | is_flying |
| 69 | is_tumbled |
| 70 | is_locked |

Các exports khác có thể gọi multisine/random1/random2/melon với inventory khác. Không gộp21 parquet/16 raw/15 main thành52 flight mới. Phải map flight identity, raw offset và correlation; main square1 khớp raw square5, không suy bằng tên tương tự.

### 13.3 Model/prediction không phải data ground truth mới

`.pt` là model Torch theo workflow upstream; `.pkl` thường scaler/serialized object; `.onnx` là exported model; CSV có x_pred_h1…h50 là output dự đoán. Đọc tên, metadata và loader trước khi load. File chỉ có LFS pointer chưa có model bytes; unpickle chỉ artifact tin cậy/đúng môi trường.

Không đưa predicted state vào test ground truth. Với physics baseline, kiểm source có thực sự tích phân omega hay đang để omega_dot=0; cùng tên “physics” chưa đảm bảo đầy đủ rotor/rotation equations.

<a id="m14"></a>
## 14. Knowledge base và E1: notebook, output và ZIP đọc thế nào?

| Vị trí | Dùng để làm gì |
|---|---|
| knowledge-base/v4/chay_g1_va_kb_sim.ipynb | Runner cài deps/chạy gates và6KB; có source embedding |
| v4/kb_sim_pybullet.ipynb | Thăm dò parameters, signs, damping, response của PyBullet |
| v4/kb_sim_mujoco.ipynb | MuJoCo convention/engine/phys probes |
| v4/kb_sim_crazyflow.ipynb | Rotor/force/drag/rotation probes Crazyflow |
| v4/kb_data_nanobench.ipynb | Inventory/split/physics observables brushed |
| v4/kb_data_idsia.ipynb | Main/raw mapping, actuator/drag/rotation observables brushless |
| v4/kb_atlas.ipynb | Đọc5summaries cùng version, đối chiếu features/provenance |
| v4/ket_qua_v4-2026-11-23.zip | Các notebook đã thực thi và outputs mới; chưa mặc định giải nén hết cạnh template |
| knowledge-base/ ngoài v4 | Runner/templates/da_chay/*_outputs thuộc lượt trước |
| e1-data-traces/e1_data_traces.ipynb | Notebook tạo trace chuẩn/manifests/G2 |
| e1-data-traces/da_chay/ | Bản notebook E1 đã chạy |
| e1-data-traces/outputs/ | nanobench_manifest, idsia_manifest, schema/warnings/check tables và figures |
| e1-data-traces/g2_results_v4.json | Kết quả G2 hiện có, đối chiếu outputs/g2_results.json bằng hash |

Trong ZIP v4, `da_chay` có6notebook. Kiểm kê lại số cell code thực thi/error:

| ZIP member | Code cells | Executed | Error outputs |
|---|---|---|---|
| da_chay/kb_sim_crazyflow.ipynb | 13 | 13 | 0 |
| da_chay/kb_data_nanobench.ipynb | 22 | 22 | 0 |
| da_chay/kb_sim_mujoco.ipynb | 13 | 13 | 0 |
| da_chay/kb_data_idsia.ipynb | 18 | 18 | 0 |
| da_chay/kb_atlas.ipynb | 9 | 9 | 0 |
| da_chay/kb_sim_pybullet.ipynb | 13 | 13 | 0 |

Output folder thường có `kb_summary.json`, `table_*.csv`, plot và code/version metadata. Atlas summary không tự là đầy đủ E3; có ô thiếu/N/A, context và fit-scope cần kiểm. Templates chưa có outputs không phải thất bại nếu bản đã chạy được lưu trong ZIP; ngược lại “0 lỗi” ở template0executed không chứng minh đã chạy.

Runner dùng output/da_chay tên cố định và có thao tác xóa; chưa xử lý bảo toàn output thì chỉ chạy ở thư mục/session sạch được xác minh. Embedded source có thể khác folder v4 nếu notebook cũ; không sửa file .py rồi quên cập nhật embedding cho lượt Colab mới.

<a id="m15"></a>
## 15. Archives, P0 models và các loại ZIP

Root [archives](D:/uav-drone-project/drone-paper-audit-2026-11-22/archives) tách riêng mỗi gói giải nén. Đường dẫn dài lặp `drone-xsim_nb06_2026-11-22` là nesting trong ZIP, không phải hai lần train khác nhau.

P0 source nằm cạnh outputs dưới archive cùng tên; source archive này là bản v2 đi với6run hover. `archives/drone-xsim/` là một snapshot nguồn khác; không gộp các file cùng tên vào một source tree. `drone-xsim-v3` cũng là lịch sử riêng.

| Artifact run | Nội dung | Đừng nhầm với |
|---|---|---|
| logs/seg*/progress.csv | Learning curve SB3 theo segment | Raw flight dataset |
| monitor/*.csv | Episode rewards/lengths trong train | Multi-horizon predictor outputs |
| config/result/progress.json | Config/self-eval/timesteps | Source implementation |
| ckpt_*.zip và final.zip | SB3 policy/critic/optimizer saved model | ZIP source dự án |
| vecnorm_*.pkl | Statistics chuẩn hóa obs của đúng model | Dataset ground truth |
| policy.npz | Actor NumPy+obs stats+meta | Trace NPZ chứa flight |

SB3 ZIP nhìn bên trong có metadata/model tensors như data/policy.pth/...; không giải nén rồi import như Python project. Checkpoint cần matching VecNormalize; actor không đủ để resume PPO. Không xem mọi ZIP là dataset và không chỉ dựa vào dung lượng chọn bản mới nhất.

Các `nb04_outputs`, `nb05_outputs`, `nb06_outputs` ghi outputs theo notebook, có nhiều bản khác nhau. Mục23 liệt kê SHA/member count/type để phân biệt. Mục24 cho mọi file đã giải nén, còn nội dung ZIP chưa giải nén được mô tả theo member prefixes, không cộng lặp vào tổng filesystem.

<a id="m16"></a>
## 16. Analysis, audit-results, papers và lịch sử thiết kế

`analysis/mechanism-design-v1` gồm registry, trajectory-inventory, HTML, manifest và2script build/render. Đây là thiết kế/phân tích, không phải physics runtime. `mechanism-registry.json` không tự được XSimEnv đọc để bật cơ chế; `trajectory-inventory.json` là metadata/quality inventory, không thay raw flight data.

`drone-paper-audit-2026-11-22/audit-results` chứa audit reports, independent numerical evidence và4Python scripts. Script kiểm static/model/dataset/engine có thể dùng đường dẫn mặc định Downloads cũ từ trước migration; đọc ROOT/CLI trước khi rerun ở D. Chúng không phải entrypoint PPO của nhóm.

`papers` chứa PDFs và manifest URL/hash; PDF có tên paper không có nghĩa repo cài đúng commit. `user-materials` là bản bảo tồn files gốc; không sửa để đồng bộ v4. `lich_su` giữ các lượt trước; không dùng nó làm output root của run mới.

Danh mục từng Python lịch sử/audit và so hash với v4 ở mục20; mọi non-code file ở mục24. File hướng dẫn A–Z là tài liệu onboarding; source và artifact hashes mới quyết định code nào đã chạy.

<a id="m17"></a>
## 17. Muốn làm việc X thì mở/sửa file nào?

| Việc | Điểm bắt đầu | Phải kiểm kèm |
|---|---|---|
| Thêm simulator | adapters/base.py, factory và adapter mới | G1, canonical State, timebase |
| Đổi mass/J/geometry | params.py **và plant upstream/asset hoặc params thực tế** | Không chỉ đổi calibration; hover/torque/reset tests |
| Chỉnh force curve/rotor/drag | Adapter và force-law/asset đúng backend | Native/matched/intervention version; E2 split |
| Đổi motor order/quaternion/frame | conventions.py + adapter cụ thể | Motor-sign/rotation/reset parity |
| Đổi CTBR rate gains | controllers/rate.py | Gain shared, source/target info và saturation |
| Chỉnh Mellinger | controllers/mellinger.py | JAX parity, gains/feedforward contract |
| Xây tracking PPO | envs/xsim_gym.py hoặc env mới + evaluate + run_train/xeval | Reference/obs/reward/schema/model export cần version |
| Thêm metrics | experiments/evaluate.py | Failure-aware, sampling/window, synthetic known-answer checks |
| Thay hyperparameters | run_train.PPO_KW và config/manifest | Budget, rollout size, seed và fingerprint |
| Export actor mới | policy_io.py | Architecture/normalization parity |
| Data schema/masks | trace.py và loaders | NaN/gaps/T+1/window semantics |
| Đổi NanoBench split | nanobench.SPLIT_RULE/manifest | Duplicate groups và data/calib/test leakage |
| Ghép raw IDSIA | idsia.match_raw/load_trace và raw export pipeline | Identity/offset/correlation/units |
| Xây E2/E3 | KB prototype → module/registry/stimulus versioned | Identifiability/uncertainty/train-only |
| DR/LOSO | Cần implementation mới cho parameter sampling/train schedule | Hiện chưa có một flag DR dùng sẵn |

Không sửa `build/lib`, `.egg-info` hay output CSV để thay model vật lý. Không sửa model weights/output chỉ để bảng đẹp. Nếu đổi source/schema, tạo version/run mới và cập nhật notebook embedding/README theo workflow; không ép resume bằng sửa fingerprint.

<a id="m18"></a>
## 18. Các giới hạn cần ghi nhớ khi đọc code/setup

- **Hover khác tracking:** constructor task bị assert hover, evaluator p_ref cố định; reference helper hiện chưa nối thành chiến dịch tracking.
- **Metadata khác plant:** DroneParams không chứa đầy đủ mọi asset/ODE; native→matched cần cập nhật dynamics thực sự.
- **Trace validator còn edge cases:** masked NaN quaternion/position, t(N,1), filtering xuyên gap cần xử lý đúng trước E2/E3.
- **Fit scope:** một số aggregate IDSIA còn all-flights dù drag đã train-only; đọc cell và artifact, không chỉ README.
- **M6 thật:** quan sát low-height khoảng1.09 chưa là controlled ground-effect feature, quantitative real cell N/A.
- **Runner:** fixed-output deletion, completion/version gates cần được xử lý; “0 error output” chưa đủ.
- **Raw dev:** declaration trong loader không tự có16CSV trên D; directory thực tế/manifest phải cung cấp.
- **LFS:** CSV/PT/PKL có thể chỉ pointer; extension không xác nhận file payload.
- **Versions:** v2P0/v3/v4/2021upstream/build copies không thay cho nhau. AST649files không đồng nghĩa649modules đều tham gia run.
- **Gates:** số check PASS/as_expected là phạm vi test đã định nghĩa; chưa chứng minh full-paper experiments đã xong.

<a id="m19"></a>
## 19. Phụ lục: toàn bộ Python upstream, chức năng theo folder và symbols

**534 file Python upstream vật lý.** Cột chức năng phân loại theo vị trí/module; symbols lấy từ AST, không giả định mọi file đã được runtime test. Build copies và scripts unrelated benchmark trong submodule được giữ để không mất dấu.

<details>
<summary>MuJoCo-drones-gym: 48 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [render_demos.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/render_demos.py>) | 326 | Module/script; xem symbols và source để biết call path | save_gif@14, make_env@21, stabilize@33, stabilize_multi@41, demo_hover_track@53, demo_hover_fixed@72, demo_hover_fpv@91, demo_multi_drone@110, demo_formation@134, demo_wind@169, demo_obstacles@194, demo_domain_randomization@251, demo_vertical_circle@282 |
| [render_demos2.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/render_demos2.py>) | 452 | Module/script; xem symbols và source để biết call path | save_gif@9, warmup@17, demo_hover@38, demo_multi_drone@111, demo_formation@154, demo_wind@194, demo_obstacles@233, demo_obstacles_cluttered@300, demo_domain_randomization@383 |
| [setup.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/setup.py>) | 28 | Packaging/dependency config | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/__init__.py>) | 18 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/bench/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/__init__.py>) | 9 | Công cụ benchmark/calibration upstream | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/bench/_common.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/_common.py>) | 153 | Công cụ benchmark/calibration upstream | resolve_env_class@22, make_env_factory@31, GPUSampler@43, GPUSampler.__init__@50, GPUSampler.available@66, GPUSampler._loop@69, GPUSampler.__enter__@80, GPUSampler.__exit__@88, GPUSampler.report@93, host_rss_mb@103, gpu_info@119, cpu_count@141, timing_summary@146 |
| [multi_drone_mujoco/bench/baseline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/baseline.py>) | 291 | Công cụ benchmark/calibration upstream | microbench@37, sweep_one@134, plot@177, main@234 |
| [multi_drone_mujoco/bench/calibrate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/calibrate.py>) | 211 | Công cụ benchmark/calibration upstream | measure@33, choose_m@76, plot@99, main@143 |
| [multi_drone_mujoco/bench/compare.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/compare.py>) | 251 | Công cụ benchmark/calibration upstream | _run@34, run_baseline@60, run_shared@72, _settle@88, aggregate@98, plot@116, main@162 |
| [multi_drone_mujoco/bench/env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/env.py>) | 203 | Công cụ benchmark/calibration upstream | _clutter_xml@42, _make_injector@75, BenchAviary@100, BenchAviary.__init__@119, BenchAviary._observationSpace@151, BenchAviary._actionSpace@157, BenchAviary._preprocessAction@160, BenchAviary._computeObs@173, BenchAviary._computeReward@193, BenchAviary._computeTerminated@196, BenchAviary._computeTruncated@199, BenchAviary._computeInfo@202 |
| [multi_drone_mujoco/bench/verify.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/verify.py>) | 325 | Công cụ benchmark/calibration upstream | _maxdiff@46, _rgb_stats@54, measure_noise_floor@68, _diagnose@105, run_check@143, main@246 |
| [multi_drone_mujoco/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control/__init__.py>) | 2 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/control/dsl_pid_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control/dsl_pid_control.py>) | 104 | Controller, mixer hoặc đổi cấp lệnh | DSLPIDControl@12, DSLPIDControl.__init__@22, DSLPIDControl.reset@46, DSLPIDControl.computeControl@51 |
| [multi_drone_mujoco/control/pid_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control/pid_control.py>) | 226 | Controller, mixer hoặc đổi cấp lệnh | PIDControl@10, PIDControl.__init__@13, PIDControl.reset@59, PIDControl.computeControl@66, PIDControl._thrustTorquesToRPM@175, PIDControl._quatToRPY@219 |
| [multi_drone_mujoco/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/__init__.py>) | 7 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/envs/base_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/base_aviary.py>) | 1168 | Environment/task interface | _generate_aviary_xml@101, BaseAviary@267, BaseAviary.__init__@284, BaseAviary.reset@490, BaseAviary.step@528, BaseAviary._physics@604, BaseAviary._groundEffect@650, BaseAviary._drag@669, BaseAviary._downwash@679, BaseAviary._dynamics@697, BaseAviary._integrateQ@753, BaseAviary._updateAndStoreKinematicInformation@773, BaseAviary._quatToRPY@790, BaseAviary._getDroneStateVector@806, BaseAviary._getDroneImages@820, BaseAviary._getAdjacencyMatrix@871, BaseAviary._preprocessAction@884, BaseAviary._normalizedActionToRPM@953, BaseAviary._actionSpace@965, BaseAviary._observationSpace@989, BaseAviary._computeObs@1013, BaseAviary._computeReward@1027, BaseAviary._computeTerminated@1031, BaseAviary._computeTruncated@1035, BaseAviary._computeInfo@1039, BaseAviary.render@1053, BaseAviary._saveFrame@1127, BaseAviary.close@1139, BaseAviary.set_wind@1147, BaseAviary._calculateNextStep@1162 |
| [multi_drone_mujoco/envs/fly_through_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/fly_through_aviary.py>) | 134 | Environment/task interface | FlyThroughAviary@13, FlyThroughAviary.__init__@16, FlyThroughAviary.reset@63, FlyThroughAviary._actionSpace@67, FlyThroughAviary._observationSpace@73, FlyThroughAviary._preprocessAction@77, FlyThroughAviary._computeObs@84, FlyThroughAviary._computeReward@96, FlyThroughAviary._computeTerminated@116, FlyThroughAviary._computeTruncated@124, FlyThroughAviary._computeInfo@130 |
| [multi_drone_mujoco/envs/formation_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/formation_aviary.py>) | 168 | Environment/task interface | FormationAviary@13, FormationAviary.__init__@16, FormationAviary.reset@77, FormationAviary._get_formation_targets@82, FormationAviary._advance_path@90, FormationAviary._actionSpace@97, FormationAviary._observationSpace@103, FormationAviary._preprocessAction@107, FormationAviary._computeObs@114, FormationAviary._computeReward@125, FormationAviary._computeTerminated@149, FormationAviary._computeTruncated@157, FormationAviary._computeInfo@160 |
| [multi_drone_mujoco/envs/hover_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/hover_aviary.py>) | 137 | Environment/task interface | HoverAviary@15, HoverAviary.__init__@18, HoverAviary._actionSpace@62, HoverAviary._observationSpace@66, HoverAviary._preprocessAction@73, HoverAviary._computeObs@84, HoverAviary._computeReward@91, HoverAviary._computeTerminated@115, HoverAviary._computeTruncated@129, HoverAviary._computeInfo@133 |
| [multi_drone_mujoco/envs/multi_agent_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/multi_agent_aviary.py>) | 188 | Environment/task interface | MultiAgentAviary@26, MultiAgentAviary.__init__@41, MultiAgentAviary.observation_space@96, MultiAgentAviary.action_space@101, MultiAgentAviary.reset@105, MultiAgentAviary.step@118, MultiAgentAviary._get_agent_obs@175, MultiAgentAviary.render@184, MultiAgentAviary.close@187 |
| [multi_drone_mujoco/envs/multi_hover_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/multi_hover_aviary.py>) | 133 | Environment/task interface | MultiHoverAviary@13, MultiHoverAviary.__init__@16, MultiHoverAviary._actionSpace@57, MultiHoverAviary._observationSpace@64, MultiHoverAviary._preprocessAction@79, MultiHoverAviary._computeObs@84, MultiHoverAviary._computeReward@95, MultiHoverAviary._computeTerminated@111, MultiHoverAviary._computeTruncated@121, MultiHoverAviary._computeInfo@124 |
| [multi_drone_mujoco/envs/race_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/race_aviary.py>) | 146 | Environment/task interface | RaceAviary@13, RaceAviary.__init__@16, RaceAviary.reset@67, RaceAviary._actionSpace@71, RaceAviary._observationSpace@77, RaceAviary._preprocessAction@81, RaceAviary._computeObs@88, RaceAviary._computeReward@102, RaceAviary._computeTerminated@128, RaceAviary._computeTruncated@136, RaceAviary._computeInfo@141 |
| [multi_drone_mujoco/envs/velocity_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/velocity_aviary.py>) | 100 | Environment/task interface | VelocityAviary@13, VelocityAviary.__init__@16, VelocityAviary.reset@47, VelocityAviary._actionSpace@55, VelocityAviary._observationSpace@58, VelocityAviary._preprocessAction@62, VelocityAviary._computeObs@66, VelocityAviary._computeReward@71, VelocityAviary._computeTerminated@86, VelocityAviary._computeTruncated@93, VelocityAviary._computeInfo@96 |
| [multi_drone_mujoco/examples/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/__init__.py>) | 0 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/examples/downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/downwash.py>) | 72 | Ví dụ/demo, không mặc định tham gia run nhóm | downwash_demo@10 |
| [multi_drone_mujoco/examples/learn.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/learn.py>) | 160 | Ví dụ/demo, không mặc định tham gia run nhóm | _tb_log_dir@15, train_single@24, train_multi@83 |
| [multi_drone_mujoco/examples/pid.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/pid.py>) | 180 | Ví dụ/demo, không mặc định tham gia run nhóm | pid_hover@16, pid_velocity@67, multi_drone_pid@121 |
| [multi_drone_mujoco/examples/play.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/play.py>) | 72 | Ví dụ/demo, không mặc định tham gia run nhóm | play@13 |
| [multi_drone_mujoco/examples/train_all_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/train_all_envs.py>) | 87 | Ví dụ/demo, không mặc định tham gia run nhóm | train_env@17, main@62 |
| [multi_drone_mujoco/examples/train_rl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/train_rl.py>) | 55 | Ví dụ/demo, không mặc định tham gia run nhóm | main@7 |
| [multi_drone_mujoco/rendering/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/rendering/__init__.py>) | 14 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/rendering/shared.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/rendering/shared.py>) | 227 | Module/script; xem symbols và source để biết call path | RenderStats@38, RenderStats.as_dict@47, SharedStaticRenderer@60, SharedStaticRenderer.__init__@86, SharedStaticRenderer.assert_compatible@107, SharedStaticRenderer.render@131, SharedStaticRenderer.close@192, SharedStaticRenderer.__del__@197, attach_shared_renderer@204 |
| [multi_drone_mujoco/tests/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/tests/test_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_control.py>) | 89 | Kiểm thử/evaluation theo workflow của repo | TestPIDControl@12, TestPIDControl.test_hover_convergence@15, TestPIDControl.test_3d_tracking@31, TestPIDControl.test_no_motor_saturation@47, TestPIDControl.test_reset@66, TestDSLPIDControl@73, TestDSLPIDControl.test_convergence@76 |
| [multi_drone_mujoco/tests/test_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_envs.py>) | 137 | Kiểm thử/evaluation theo workflow của repo | TestBaseAviary@17, TestBaseAviary.test_instantiation@20, TestBaseAviary.test_multi_drone@26, TestBaseAviary.test_hover_rpm_stability@32, TestBaseAviary.test_physics_modes@44, TestBaseAviary.test_action_space_shape@52, TestHoverAviary@59, TestHoverAviary.test_obs_shape@62, TestHoverAviary.test_action_range@68, TestHoverAviary.test_step_returns@75, TestHoverAviary.test_episode_terminates@86, TestVelocityAviary@100, TestVelocityAviary.test_obs_shape@101, TestMultiHoverAviary@108, TestMultiHoverAviary.test_obs_shape@109, TestFlyThroughAviary@116, TestFlyThroughAviary.test_obs_shape@117, TestFormationAviary@124, TestFormationAviary.test_obs_shape@125, TestRaceAviary@132, TestRaceAviary.test_obs_shape@133 |
| [multi_drone_mujoco/tests/test_features.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_features.py>) | 235 | Kiểm thử/evaluation theo workflow của repo | TestDomainRandomization@22, TestDomainRandomization.test_wraps_env@23, TestDomainRandomization.test_mass_randomized@32, TestDomainRandomization.test_action_delay@40, TestDomainRandomization.test_motor_lag@50, TestWindModel@59, TestWindModel.test_constant_wind@60, TestWindModel.test_dryden_turbulence@73, TestWindModel.test_gust@87, TestWindModel.test_wind_in_env@95, TestWindModel.test_sinusoidal@113, TestObstacles@125, TestObstacles.test_forest@126, TestObstacles.test_urban@132, TestObstacles.test_indoor@137, TestObstacles.test_gates@142, TestObstacles.test_xml_generation@147, TestObstacles.test_safe_zone@154, TestCurriculum@168, TestCurriculum.test_basic_curriculum@169, TestCurriculum.test_level_advances@187, TestCurriculum.test_stats@210, TestMJXVectorized@220, TestMJXVectorized.test_import@223, TestMJXVectorized.test_instantiation@232 |
| [multi_drone_mujoco/tests/test_multi_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_multi_agent.py>) | 29 | Kiểm thử/evaluation theo workflow của repo | TestMultiAgentAviary@15, TestMultiAgentAviary.test_agents@16, TestMultiAgentAviary.test_step@22 |
| [multi_drone_mujoco/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils/__init__.py>) | 2 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/utils/enums.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils/enums.py>) | 44 | Tiện ích dữ liệu/metric/plot/geometry | DroneModel@6, Physics@13, ActionType@23, ObservationType@32, ImageType@39 |
| [multi_drone_mujoco/utils/logger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils/logger.py>) | 191 | Tiện ích dữ liệu/metric/plot/geometry | Logger@12, Logger.__init__@19, Logger.log@34, Logger.save_to_csv@70, Logger.save_rewards@92, Logger.plot@99, Logger.plot_3d@161 |
| [multi_drone_mujoco/vec/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vec/__init__.py>) | 5 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [multi_drone_mujoco/vec/shared_render_vec.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vec/shared_render_vec.py>) | 388 | Module/script; xem symbols và source để biết call path | _stack_obs@44, _split_indices@60, _worker@79, SharedRenderVecEnv@206, SharedRenderVecEnv.__init__@224, SharedRenderVecEnv._recv@263, SharedRenderVecEnv.step_async@283, SharedRenderVecEnv.step_wait@288, SharedRenderVecEnv.reset@301, SharedRenderVecEnv.close@313, SharedRenderVecEnv._remotes_for@335, SharedRenderVecEnv.get_attr@346, SharedRenderVecEnv.set_attr@355, SharedRenderVecEnv.env_method@363, SharedRenderVecEnv.env_is_wrapped@373, SharedRenderVecEnv.render_stats@384 |
| [multi_drone_mujoco/vectorized/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vectorized/__init__.py>) | 425 | Khởi tạo namespace hoặc re-export API | _check_deps@58, MJXState@71, MJXVectorAviary@80, MJXVectorAviary.__init__@114, MJXVectorAviary.observation_shape@161, MJXVectorAviary.action_shape@165, MJXVectorAviary.reset@168, MJXVectorAviary.step@199, MJXVectorAviary.get_obs@227, MJXVectorAviary._single_step@231, MJXVectorAviary._single_reset@290, MJXVectorAviary._single_obs@305, MJXVectorAviary._compute_reward@321, MJXVectorAviary._generate_xml@342, MJXVecEnvGymWrapper@373, MJXVecEnvGymWrapper.__init__@389, MJXVecEnvGymWrapper.reset@411, MJXVecEnvGymWrapper.step@417 |
| [multi_drone_mujoco/wrappers/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/__init__.py>) | 195 | Khởi tạo namespace hoặc re-export API | DomainRandomizationConfig@14, DomainRandomizationWrapper@53, DomainRandomizationWrapper.__init__@69, DomainRandomizationWrapper.reset@87, DomainRandomizationWrapper.step@121, DomainRandomizationWrapper._randomize_dynamics@142, DomainRandomizationWrapper._add_obs_noise@177, DomainRandomizationWrapper._get_domain_params@184 |
| [multi_drone_mujoco/wrappers/curriculum.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/curriculum.py>) | 162 | Module/script; xem symbols và source để biết call path | CurriculumConfig@15, CurriculumWrapper@44, CurriculumWrapper.__init__@62, CurriculumWrapper.level@81, CurriculumWrapper.progress@85, CurriculumWrapper.reset@89, CurriculumWrapper.step@103, CurriculumWrapper._record_episode@120, CurriculumWrapper._maybe_adjust_level@133, CurriculumWrapper.get_stats@153 |
| [multi_drone_mujoco/wrappers/obstacles.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/obstacles.py>) | 345 | Module/script; xem symbols và source để biết call path | ObstacleType@19, Obstacle@31, ObstacleConfig@41, generate_obstacles@71, obstacles_to_xml@95, _try_place@130, _generate_forest@145, _generate_urban@177, _generate_indoor@210, _generate_random@265, _generate_gates@298 |
| [multi_drone_mujoco/wrappers/wind.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/wind.py>) | 244 | Module/script; xem symbols và source để biết call path | WindModel@18, WindConfig@29, WindConfig.__post_init__@69, WindField@75, WindField.__init__@86, WindField.reset@100, WindField.get_force@110, WindField._constant_wind_force@151, WindField._gust_force@162, WindField._dryden_force@190, WindField._sinusoidal_force@232 |
| [multi_drone_mujoco/wrappers/wind_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/wind_wrapper.py>) | 80 | Module/script; xem symbols và source để biết call path | WindWrapper@13, WindWrapper.__init__@34, WindWrapper.reset@39, WindWrapper.step@50 |

</details>

<details>
<summary>crazyflow: 175 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [benchmark/compile.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/compile.py>) | 41 | Công cụ benchmark/calibration upstream | main@11 |
| [benchmark/main.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/main.py>) | 294 | Công cụ benchmark/calibration upstream | analyze_timings@18, profile_gym_env_step@45, profile_step@84, profile_reset@113, main@149 |
| [benchmark/op_count.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/op_count.py>) | 16 | Công cụ benchmark/calibration upstream | main@5 |
| [benchmark/performance.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/performance.py>) | 98 | Công cụ benchmark/calibration upstream | profile_step@23, profile_gym_env_step@50, main@84 |
| [benchmark/plot.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/plot.py>) | 227 | Công cụ benchmark/calibration upstream | collect_csv_files@9, plot_fps_data@33, plot_splat_data@120, format_log_axes@181 |
| [benchmark/splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/splat.py>) | 166 | Công cụ benchmark/calibration upstream | build_rollout@49, benchmark@74 |
| [build/lib/crazyflow/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/__init__.py>) | 26 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/_typing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/_typing.py>) | 8 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/exception.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/exception.py>) | 10 | Bản build/copy, kiểm path import trước khi sửa | CrazyflowError@1, ConfigError@5, NotInitializedError@9 |
| [build/lib/crazyflow/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/utils.py>) | 192 | Bản build/copy, kiểm path import trước khi sửa | grid_2d@24, world_mask@41, _flag@57, _declares_fields@77, pytree_replace@82, leaf_replace@101, broadcast_mask@117, enable_cache@123, parametrize@142, filter_to_signature@169, to_xp@183 |
| [build/lib/crazyflow/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/__init__.py>) | 28 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/control/core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/core.py>) | 162 | Bản build/copy, kiểm path import trước khi sửa | Control@26, parametrize@66, load_params@98, load_fn_params@125, controllable@149 |
| [build/lib/crazyflow/control/transform.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/transform.py>) | 64 | Bản build/copy, kiểm path import trước khi sửa | motor_force2rotor_vel@19, force2pwm@37, pwm2force@51 |
| [build/lib/crazyflow/control/mellinger/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/mellinger/__init__.py>) | 36 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/control/mellinger/control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/mellinger/control.py>) | 744 | Bản build/copy, kiểm path import trước khi sửa | state2attitude@34, attitude2force_torque@152, body_rate2force_torque@228, _attitude2force_torque@318, force_torque_pwms2pwms@429, force_torque2rotor_vel@436, MellingerStateData@487, MellingerStateData.create@505, MellingerAttitudeData@524, MellingerAttitudeData.create@545, MellingerBodyRateData@567, MellingerBodyRateData.create@587, MellingerForceTorqueData@607, MellingerForceTorqueData.create@623, control_state2attitude@634, control_attitude2force_torque@657, control_body_rate2force_torque@693, control_commit_attitude@726, control_force_torque2rotor_vel@734 |
| [build/lib/crazyflow/drones/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/__init__.py>) | 29 | Bản build/copy, kiểm path import trước khi sửa | Drone@15 |
| [build/lib/crazyflow/dynamics/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/__init__.py>) | 77 | Bản build/copy, kiểm path import trước khi sửa | dynamics_features@51 |
| [build/lib/crazyflow/dynamics/core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/core.py>) | 182 | Bản build/copy, kiểm path import trước khi sửa | Dynamics@24, supports@34, parametrize@56, load_params@89, load_fn_params@125, _param_sections@148, supported_drones@154, supported_dynamics@169 |
| [build/lib/crazyflow/dynamics/symbols.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/symbols.py>) | 53 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/dynamics/first_principles/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/first_principles/__init__.py>) | 127 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/dynamics/first_principles/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/first_principles/dynamics.py>) | 360 | Bản build/copy, kiểm path import trước khi sửa | dynamics@38, symbolic_dynamics@178, Params@319, Params.create@344 |
| [build/lib/crazyflow/dynamics/so_rpy/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy/__init__.py>) | 64 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/dynamics/so_rpy/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy/dynamics.py>) | 366 | Bản build/copy, kiểm path import trước khi sửa | dynamics@38, dynamics_euler@128, symbolic_dynamics@159, symbolic_dynamics_euler@261, Params@323, Params.create@352 |
| [build/lib/crazyflow/dynamics/so_rpy_rotor/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor/__init__.py>) | 59 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/dynamics/so_rpy_rotor/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor/dynamics.py>) | 420 | Bản build/copy, kiểm path import trước khi sửa | dynamics@40, dynamics_euler@139, symbolic_dynamics@180, symbolic_dynamics_euler@299, Params@382, Params.create@405 |
| [build/lib/crazyflow/dynamics/so_rpy_rotor_drag/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor_drag/__init__.py>) | 64 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/dynamics/so_rpy_rotor_drag/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor_drag/dynamics.py>) | 455 | Bản build/copy, kiểm path import trước khi sửa | dynamics@51, dynamics_euler@153, symbolic_dynamics@201, symbolic_dynamics_euler@325, Params@414, Params.create@439 |
| [build/lib/crazyflow/dynamics/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/__init__.py>) | 1 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/dynamics/utils/data_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/data_utils.py>) | 223 | Bản build/copy, kiểm path import trước khi sửa | preprocessing@25, derivatives_svf@92, state_variable_filter@159 |
| [build/lib/crazyflow/dynamics/utils/identification.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/identification.py>) | 499 | Bản build/copy, kiểm path import trước khi sửa | _rmse@46, _r2@50, _simulate_system_translation@55, _build_residuals_fun_translation@121, sys_id_translation@194, _simulate_system_rotation@321, _build_residuals_fun_rotation@367, sys_id_rotation@391 |
| [build/lib/crazyflow/dynamics/utils/rotation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/rotation.py>) | 565 | Bản build/copy, kiểm path import trước khi sửa | ang_vel2quat_dot@18, ang_vel2rpy_rates@48, rpy_rates2ang_vel@75, ang_vel_deriv2rpy_rates_deriv@101, rpy_rates_deriv2ang_vel_deriv@147, cs_quat2euler@194, cs_quat2matrix@313, cs_rpy2matrix@344, create_cs_ang_vel2rpy_rates@375, create_cs_rpy_rates2ang_vel@410, create_cs_ang_vel_deriv2rpy_rates_deriv@443, create_cs_rpy_rates_deriv2ang_vel_deriv@494, create_cs_quat2matrix@541, create_cs_rpy2matrix@555 |
| [build/lib/crazyflow/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/__init__.py>) | 17 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/envs/drone_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/drone_env.py>) | 225 | Bản build/copy, kiểm path import trước khi sửa | action_space@23, DroneEnv@48, DroneEnv.__init__@62, DroneEnv.step@122, DroneEnv._apply_action@131, DroneEnv._sanitize_action@146, DroneEnv._done@154, DroneEnv.reset@157, DroneEnv.render@167, DroneEnv.close@170, DroneEnv._reset@173, DroneEnv.reward@176, DroneEnv.terminated@179, DroneEnv.truncated@182, DroneEnv._reward@185, DroneEnv._terminated@190, DroneEnv._truncated@195, DroneEnv.obs@198, DroneEnv._reset_randomization@209 |
| [build/lib/crazyflow/envs/figure_8_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/figure_8_env.py>) | 135 | Bản build/copy, kiểm path import trước khi sửa | FigureEightEnv@15, FigureEightEnv.__init__@23, FigureEightEnv.render@80, FigureEightEnv.obs@87, FigureEightEnv.reward@94, FigureEightEnv.steps@100, FigureEightEnv._reward@106, FigureEightEnv._terminated@115, FigureEightEnv._reset_randomization@121 |
| [build/lib/crazyflow/envs/landing_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/landing_env.py>) | 65 | Bản build/copy, kiểm path import trước khi sửa | LandingEnv@14, LandingEnv.__init__@17, LandingEnv.render@39, LandingEnv.obs@49, LandingEnv.reward@55, LandingEnv._reward@60 |
| [build/lib/crazyflow/envs/norm_actions_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/norm_actions_wrapper.py>) | 43 | Bản build/copy, kiểm path import trước khi sửa | NormalizeActions@11, NormalizeActions.__init__@18, NormalizeActions.step@34, NormalizeActions._scale_actions@41 |
| [build/lib/crazyflow/envs/reach_pos_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/reach_pos_env.py>) | 111 | Bản build/copy, kiểm path import trước khi sửa | ReachPosEnv@17, ReachPosEnv.__init__@20, ReachPosEnv._reset@54, ReachPosEnv.render@62, ReachPosEnv.obs@72, ReachPosEnv.reward@78, ReachPosEnv._reward@83, ReachPosEnv._sample_goal@91, ReachPosEnv._reset_randomization@102 |
| [build/lib/crazyflow/envs/reach_vel_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/reach_vel_env.py>) | 76 | Bản build/copy, kiểm path import trước khi sửa | ReachVelEnv@12, ReachVelEnv.__init__@15, ReachVelEnv.obs@41, ReachVelEnv.reward@47, ReachVelEnv._reward@52, ReachVelEnv._reset@58, ReachVelEnv._sample_goal_vel@68 |
| [build/lib/crazyflow/sim/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/__init__.py>) | 4 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/sim/data.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/data.py>) | 292 | Bản build/copy, kiểm path import trước khi sửa | SimState@27, SimState.create@44, SimStateDeriv@61, SimStateDeriv.create@74, ControlData@88, SimControls@108, SimControls.create@123, SimParams@208, SimParams.create@219, SimCore@235, SimCore.create@252, SimData@277 |
| [build/lib/crazyflow/sim/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/dynamics.py>) | 89 | Bản build/copy, kiểm path import trước khi sửa | first_principles_dynamics@16, so_rpy_dynamics@35, so_rpy_rotor_dynamics@54, so_rpy_rotor_drag_dynamics@73 |
| [build/lib/crazyflow/sim/functional.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/functional.py>) | 100 | Bản build/copy, kiểm path import trước khi sửa | state_control@16, attitude_control@27, body_rate_control@45, force_torque_control@57, rotor_vel_control@72, controllable@83 |
| [build/lib/crazyflow/sim/integration.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/integration.py>) | 196 | Bản build/copy, kiểm path import trước khi sửa | Integrator@16, euler@23, rk4@36, symplectic_euler@54, rk4_average@64, integrate@71, integrate_symplectic@89, _integrate@111, _integrate_symplectic@155 |
| [build/lib/crazyflow/sim/pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/pipeline.py>) | 119 | Bản build/copy, kiểm path import trước khi sửa | append_fn@17, prepend_fn@31, replace_fn@48, remove_fn@64, insert_fn_before@76, insert_fn_after@88, _insert@100, _resolve_name@110 |
| [build/lib/crazyflow/sim/sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sharding.py>) | 113 | Bản build/copy, kiểm path import trước khi sửa | world_mesh@32, placement@47, shard@66, build_sharded_data@79, build_sharded_mjx_data@100 |
| [build/lib/crazyflow/sim/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sim.py>) | 894 | Bản build/copy, kiểm path import trước khi sửa | requires_mujoco_sync@57, Sim@69, Sim.__init__@82, Sim.reset@184, Sim.step@194, Sim.state_control@199, Sim.attitude_control@209, Sim.body_rate_control@219, Sim.force_torque_control@229, Sim.rotor_vel_control@239, Sim.render@248, Sim._spin_props@311, Sim.seed@325, Sim.close@333, Sim.build_mjx_spec@338, Sim._replicate_drone@365, Sim.build_mjx_model@399, Sim._unweld_drones@414, Sim.build_step_fn@426, Sim.build_reset_fn@471, Sim.build_data@497, Sim.shard@520, Sim.build_default_data@540, Sim.build_mjx@555, Sim.init_data@563, Sim.time@601, Sim.control_freq@605, Sim.controllable@619, Sim.contacts@630, Sim.build_contact_fn@650, Sim.contact_bodies@690, Sim._reset@703, Sim._step@707, build_control_fns@711, select_dynamics_fn@749, select_integrate_fn@764, reset@781, increment_steps@792, contacts@797, contact_bodies@810, sync_sim2mjx@817, clip_floor_pos@833, rotor_vel_limits@843, clip_rotor_vel_cmd@853, seed_sim@866, use_box_collision@872 |
| [build/lib/crazyflow/sim/splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/splat.py>) | 172 | Bản build/copy, kiểm path import trước khi sửa | SplatData@49, SplatData.params@70, requires_splats@75, attach_splats@87, SplatViewer@120, SplatViewer.__init__@134, SplatViewer.update@148, SplatViewer.close@161, SplatViewer._drone_mocap_poses@167 |
| [build/lib/crazyflow/sim/visualize.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/visualize.py>) | 157 | Bản build/copy, kiểm path import trước khi sửa | draw_line@9, draw_points@47, draw_capsule@75, change_material@106, _rotation_matrix_from_points@149 |
| [build/lib/crazyflow/sim/sensors/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors/__init__.py>) | 6 | Bản build/copy, kiểm path import trước khi sửa | (Không có class/function top-level; xem constants/import/script body) |
| [build/lib/crazyflow/sim/sensors/depth.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors/depth.py>) | 103 | Bản build/copy, kiểm path import trước khi sửa | render_depth@13, build_render_depth_fn@31, _render_depth@56, _render_rays@71, _to_mjx_frame@84, _camera_rays@89 |
| [build/lib/crazyflow/sim/sensors/splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors/splat.py>) | 371 | Bản build/copy, kiểm path import trước khi sửa | render_splat_rgb@35, render_splat_rgbd@77, _resolve_drones@127, _warn_if_cpu@135, _camera_id@144, build_render_splat_fn@154, build_render_splat_rgbd_fn@187, viewmats@226, _homogeneous@245, camera_intrinsics@251, _camera_transforms@270, _render@307 |
| [crazyflow/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/__init__.py>) | 26 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/_typing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/_typing.py>) | 8 | Module/script; xem symbols và source để biết call path | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/exception.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/exception.py>) | 10 | Module/script; xem symbols và source để biết call path | CrazyflowError@1, ConfigError@5, NotInitializedError@9 |
| [crazyflow/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/utils.py>) | 192 | Module/script; xem symbols và source để biết call path | grid_2d@24, world_mask@41, _flag@57, _declares_fields@77, pytree_replace@82, leaf_replace@101, broadcast_mask@117, enable_cache@123, parametrize@142, filter_to_signature@169, to_xp@183 |
| [crazyflow/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/__init__.py>) | 28 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/control/core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/core.py>) | 162 | Controller, mixer hoặc đổi cấp lệnh | Control@26, parametrize@66, load_params@98, load_fn_params@125, controllable@149 |
| [crazyflow/control/transform.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/transform.py>) | 64 | Controller, mixer hoặc đổi cấp lệnh | motor_force2rotor_vel@19, force2pwm@37, pwm2force@51 |
| [crazyflow/control/mellinger/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/mellinger/__init__.py>) | 36 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/control/mellinger/control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/mellinger/control.py>) | 744 | Controller, mixer hoặc đổi cấp lệnh | state2attitude@34, attitude2force_torque@152, body_rate2force_torque@228, _attitude2force_torque@318, force_torque_pwms2pwms@429, force_torque2rotor_vel@436, MellingerStateData@487, MellingerStateData.create@505, MellingerAttitudeData@524, MellingerAttitudeData.create@545, MellingerBodyRateData@567, MellingerBodyRateData.create@587, MellingerForceTorqueData@607, MellingerForceTorqueData.create@623, control_state2attitude@634, control_attitude2force_torque@657, control_body_rate2force_torque@693, control_commit_attitude@726, control_force_torque2rotor_vel@734 |
| [crazyflow/drones/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/__init__.py>) | 29 | Model/geometry/asset và cấu hình drone | Drone@15 |
| [crazyflow/dynamics/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/__init__.py>) | 77 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | dynamics_features@51 |
| [crazyflow/dynamics/core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/core.py>) | 182 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | Dynamics@24, supports@34, parametrize@56, load_params@89, load_fn_params@125, _param_sections@148, supported_drones@154, supported_dynamics@169 |
| [crazyflow/dynamics/symbols.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/symbols.py>) | 53 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/dynamics/first_principles/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/first_principles/__init__.py>) | 127 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/dynamics/first_principles/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/first_principles/dynamics.py>) | 360 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | dynamics@38, symbolic_dynamics@178, Params@319, Params.create@344 |
| [crazyflow/dynamics/so_rpy/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy/__init__.py>) | 64 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/dynamics/so_rpy/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy/dynamics.py>) | 366 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | dynamics@38, dynamics_euler@128, symbolic_dynamics@159, symbolic_dynamics_euler@261, Params@323, Params.create@352 |
| [crazyflow/dynamics/so_rpy_rotor/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor/__init__.py>) | 59 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/dynamics/so_rpy_rotor/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor/dynamics.py>) | 420 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | dynamics@40, dynamics_euler@139, symbolic_dynamics@180, symbolic_dynamics_euler@299, Params@382, Params.create@405 |
| [crazyflow/dynamics/so_rpy_rotor_drag/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor_drag/__init__.py>) | 64 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/dynamics/so_rpy_rotor_drag/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor_drag/dynamics.py>) | 455 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | dynamics@51, dynamics_euler@153, symbolic_dynamics@201, symbolic_dynamics_euler@325, Params@414, Params.create@439 |
| [crazyflow/dynamics/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/__init__.py>) | 1 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/dynamics/utils/data_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/data_utils.py>) | 223 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | preprocessing@25, derivatives_svf@92, state_variable_filter@159 |
| [crazyflow/dynamics/utils/identification.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/identification.py>) | 499 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | _rmse@46, _r2@50, _simulate_system_translation@55, _build_residuals_fun_translation@121, sys_id_translation@194, _simulate_system_rotation@321, _build_residuals_fun_rotation@367, sys_id_rotation@391 |
| [crazyflow/dynamics/utils/rotation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/rotation.py>) | 565 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | ang_vel2quat_dot@18, ang_vel2rpy_rates@48, rpy_rates2ang_vel@75, ang_vel_deriv2rpy_rates_deriv@101, rpy_rates_deriv2ang_vel_deriv@147, cs_quat2euler@194, cs_quat2matrix@313, cs_rpy2matrix@344, create_cs_ang_vel2rpy_rates@375, create_cs_rpy_rates2ang_vel@410, create_cs_ang_vel_deriv2rpy_rates_deriv@443, create_cs_rpy_rates_deriv2ang_vel_deriv@494, create_cs_quat2matrix@541, create_cs_rpy2matrix@555 |
| [crazyflow/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/__init__.py>) | 17 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/envs/drone_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/drone_env.py>) | 225 | Environment/task interface | action_space@23, DroneEnv@48, DroneEnv.__init__@62, DroneEnv.step@122, DroneEnv._apply_action@131, DroneEnv._sanitize_action@146, DroneEnv._done@154, DroneEnv.reset@157, DroneEnv.render@167, DroneEnv.close@170, DroneEnv._reset@173, DroneEnv.reward@176, DroneEnv.terminated@179, DroneEnv.truncated@182, DroneEnv._reward@185, DroneEnv._terminated@190, DroneEnv._truncated@195, DroneEnv.obs@198, DroneEnv._reset_randomization@209 |
| [crazyflow/envs/figure_8_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/figure_8_env.py>) | 135 | Environment/task interface | FigureEightEnv@15, FigureEightEnv.__init__@23, FigureEightEnv.render@80, FigureEightEnv.obs@87, FigureEightEnv.reward@94, FigureEightEnv.steps@100, FigureEightEnv._reward@106, FigureEightEnv._terminated@115, FigureEightEnv._reset_randomization@121 |
| [crazyflow/envs/landing_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/landing_env.py>) | 65 | Environment/task interface | LandingEnv@14, LandingEnv.__init__@17, LandingEnv.render@39, LandingEnv.obs@49, LandingEnv.reward@55, LandingEnv._reward@60 |
| [crazyflow/envs/norm_actions_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/norm_actions_wrapper.py>) | 43 | Environment/task interface | NormalizeActions@11, NormalizeActions.__init__@18, NormalizeActions.step@34, NormalizeActions._scale_actions@41 |
| [crazyflow/envs/reach_pos_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/reach_pos_env.py>) | 111 | Environment/task interface | ReachPosEnv@17, ReachPosEnv.__init__@20, ReachPosEnv._reset@54, ReachPosEnv.render@62, ReachPosEnv.obs@72, ReachPosEnv.reward@78, ReachPosEnv._reward@83, ReachPosEnv._sample_goal@91, ReachPosEnv._reset_randomization@102 |
| [crazyflow/envs/reach_vel_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/reach_vel_env.py>) | 76 | Environment/task interface | ReachVelEnv@12, ReachVelEnv.__init__@15, ReachVelEnv.obs@41, ReachVelEnv.reward@47, ReachVelEnv._reward@52, ReachVelEnv._reset@58, ReachVelEnv._sample_goal_vel@68 |
| [crazyflow/sim/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/__init__.py>) | 4 | Hạ tầng state/step/integration/render/plugin simulator | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/sim/data.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/data.py>) | 292 | Hạ tầng state/step/integration/render/plugin simulator | SimState@27, SimState.create@44, SimStateDeriv@61, SimStateDeriv.create@74, ControlData@88, SimControls@108, SimControls.create@123, SimParams@208, SimParams.create@219, SimCore@235, SimCore.create@252, SimData@277 |
| [crazyflow/sim/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/dynamics.py>) | 89 | Hạ tầng state/step/integration/render/plugin simulator | first_principles_dynamics@16, so_rpy_dynamics@35, so_rpy_rotor_dynamics@54, so_rpy_rotor_drag_dynamics@73 |
| [crazyflow/sim/functional.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/functional.py>) | 100 | Hạ tầng state/step/integration/render/plugin simulator | state_control@16, attitude_control@27, body_rate_control@45, force_torque_control@57, rotor_vel_control@72, controllable@83 |
| [crazyflow/sim/integration.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/integration.py>) | 196 | Hạ tầng state/step/integration/render/plugin simulator | Integrator@16, euler@23, rk4@36, symplectic_euler@54, rk4_average@64, integrate@71, integrate_symplectic@89, _integrate@111, _integrate_symplectic@155 |
| [crazyflow/sim/pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/pipeline.py>) | 119 | Hạ tầng state/step/integration/render/plugin simulator | append_fn@17, prepend_fn@31, replace_fn@48, remove_fn@64, insert_fn_before@76, insert_fn_after@88, _insert@100, _resolve_name@110 |
| [crazyflow/sim/sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sharding.py>) | 113 | Hạ tầng state/step/integration/render/plugin simulator | world_mesh@32, placement@47, shard@66, build_sharded_data@79, build_sharded_mjx_data@100 |
| [crazyflow/sim/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sim.py>) | 894 | Hạ tầng state/step/integration/render/plugin simulator | requires_mujoco_sync@57, Sim@69, Sim.__init__@82, Sim.reset@184, Sim.step@194, Sim.state_control@199, Sim.attitude_control@209, Sim.body_rate_control@219, Sim.force_torque_control@229, Sim.rotor_vel_control@239, Sim.render@248, Sim._spin_props@311, Sim.seed@325, Sim.close@333, Sim.build_mjx_spec@338, Sim._replicate_drone@365, Sim.build_mjx_model@399, Sim._unweld_drones@414, Sim.build_step_fn@426, Sim.build_reset_fn@471, Sim.build_data@497, Sim.shard@520, Sim.build_default_data@540, Sim.build_mjx@555, Sim.init_data@563, Sim.time@601, Sim.control_freq@605, Sim.controllable@619, Sim.contacts@630, Sim.build_contact_fn@650, Sim.contact_bodies@690, Sim._reset@703, Sim._step@707, build_control_fns@711, select_dynamics_fn@749, select_integrate_fn@764, reset@781, increment_steps@792, contacts@797, contact_bodies@810, sync_sim2mjx@817, clip_floor_pos@833, rotor_vel_limits@843, clip_rotor_vel_cmd@853, seed_sim@866, use_box_collision@872 |
| [crazyflow/sim/splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/splat.py>) | 172 | Hạ tầng state/step/integration/render/plugin simulator | SplatData@49, SplatData.params@70, requires_splats@75, attach_splats@87, SplatViewer@120, SplatViewer.__init__@134, SplatViewer.update@148, SplatViewer.close@161, SplatViewer._drone_mocap_poses@167 |
| [crazyflow/sim/visualize.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/visualize.py>) | 157 | Hạ tầng state/step/integration/render/plugin simulator | draw_line@9, draw_points@47, draw_capsule@75, change_material@106, _rotation_matrix_from_points@149 |
| [crazyflow/sim/sensors/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors/__init__.py>) | 6 | Hạ tầng state/step/integration/render/plugin simulator | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow/sim/sensors/depth.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors/depth.py>) | 103 | Hạ tầng state/step/integration/render/plugin simulator | render_depth@13, build_render_depth_fn@31, _render_depth@56, _render_rays@71, _to_mjx_frame@84, _camera_rays@89 |
| [crazyflow/sim/sensors/splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors/splat.py>) | 371 | Hạ tầng state/step/integration/render/plugin simulator | render_splat_rgb@35, render_splat_rgbd@77, _resolve_drones@127, _warn_if_cpu@135, _camera_id@144, build_render_splat_fn@154, build_render_splat_rgbd_fn@187, viewmats@226, _homogeneous@245, camera_intrinsics@251, _camera_transforms@270, _render@307 |
| [docs/capture_example.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/capture_example.py>) | 214 | Tạo/hỗ trợ tài liệu upstream | Video@35, Video.__init__@38, Video.add@45, Video.close@71, save_figure@77, parse_cam_config@95, capture@105 |
| [docs/conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/conftest.py>) | 1 | Tạo/hỗ trợ tài liệu upstream | (Không có class/function top-level; xem constants/import/script body) |
| [docs/gen_drone_renders.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/gen_drone_renders.py>) | 74 | Tạo/hỗ trợ tài liệu upstream | render@22 |
| [docs/gen_example_media.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/gen_example_media.py>) | 127 | Tạo/hỗ trợ tài liệu upstream | fingerprint@42, capture@47, main@72 |
| [docs/gen_ref_pages.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/gen_ref_pages.py>) | 93 | Tạo/hỗ trợ tài liệu upstream | (Không có class/function top-level; xem constants/import/script body) |
| [docs/hooks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/hooks.py>) | 91 | Tạo/hỗ trợ tài liệu upstream | on_startup@27, on_page_markdown@32, options@38, media_dir@48, _example@53, _media@65, _indent@90 |
| [examples/contacts/collision_pairs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts/collision_pairs.py>) | 49 | Ví dụ/demo, không mặc định tham gia run nhóm | main@20 |
| [examples/contacts/contacts.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts/contacts.py>) | 35 | Ví dụ/demo, không mặc định tham gia run nhóm | main@15 |
| [examples/contacts/crash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts/crash.py>) | 54 | Ví dụ/demo, không mặc định tham gia run nhóm | main@18 |
| [examples/control/attitude.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/attitude.py>) | 56 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@21, main@31 |
| [examples/control/body_rate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/body_rate.py>) | 74 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@25, control@35, main@41 |
| [examples/control/change_pos.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/change_pos.py>) | 46 | Ví dụ/demo, không mặc định tham gia run nhóm | main@17 |
| [examples/control/dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/dynamics.py>) | 132 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@29, reset_sim@41, main@66, plot_results@98 |
| [examples/control/force_torque.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/force_torque.py>) | 30 | Ví dụ/demo, không mặc định tham gia run nhóm | main@12 |
| [examples/control/hover.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/hover.py>) | 48 | Ví dụ/demo, không mặc định tham gia run nhóm | main@18 |
| [examples/control/integrators.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/integrators.py>) | 59 | Ví dụ/demo, không mặc định tham gia run nhóm | main@21, plot_results@41 |
| [examples/control/sampling.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/sampling.py>) | 341 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@71, obstacle_grid@81, step_sim@90, rollout_sim@129, update_controller@156, control@197, main@220 |
| [examples/control/spiral.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/spiral.py>) | 39 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@14, main@23 |
| [examples/control/symbolic.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/symbolic.py>) | 36 | Ví dụ/demo, không mặc định tham gia run nhóm | main@16 |
| [examples/environments/figure8.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/environments/figure8.py>) | 51 | Ví dụ/demo, không mặc định tham gia run nhóm | main@15 |
| [examples/environments/gymnasium_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/environments/gymnasium_env.py>) | 47 | Ví dụ/demo, không mặc định tham gia run nhóm | main@15 |
| [examples/jax/cache.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/cache.py>) | 46 | Ví dụ/demo, không mặc định tham gia run nhóm | main@24 |
| [examples/jax/gradient.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/gradient.py>) | 64 | Ví dụ/demo, không mặc định tham gia run nhóm | main@19 |
| [examples/jax/gradient_clipping.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/gradient_clipping.py>) | 131 | Ví dụ/demo, không mặc định tham gia run nhóm | clip_rotor_vel_cmd_nonblocking@30, rollout@38, main@61, plot_results@94 |
| [examples/jax/sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/sharding.py>) | 43 | Ví dụ/demo, không mặc định tham gia run nhóm | main@18 |
| [examples/plugins/action_delay.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/action_delay.py>) | 94 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@27, action_delay@34, main@49 |
| [examples/plugins/derivatives.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/derivatives.py>) | 131 | Ví dụ/demo, không mặc định tham gia run nhóm | dynamics_deriv@38, finite_diff_deriv@43, trajectory@57, main@66, plot_results@103 |
| [examples/plugins/disturbance.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/disturbance.py>) | 116 | Ví dụ/demo, không mặc định tham gia run nhóm | disturbance_fn@24, main@37, plot_results@76 |
| [examples/plugins/downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/downwash.py>) | 301 | Ví dụ/demo, không mặc định tham gia run nhóm | downwash_speed@47, downwash_fn@68, plot_hover_velocity_field@150, main@190, plot_results@264 |
| [examples/plugins/ground_effect.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/ground_effect.py>) | 128 | Ví dụ/demo, không mặc định tham gia run nhóm | ground_effect_fn@41, measure_hover_points@61, main@96, plot_results@115 |
| [examples/plugins/imu.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/imu.py>) | 211 | Ví dụ/demo, không mặc định tham gia run nhóm | IMUData@45, IMUData.create@66, simulate_imu@90, add_imu@108, trajectory@133, main@142, plot_results@188 |
| [examples/plugins/randomize.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/randomize.py>) | 167 | Ví dụ/demo, không mặc định tham gia run nhóm | randomize_mass@28, randomize_inertia@41, randomize_thrust_curve@52, randomize_torque_curve@67, randomize_rotor_dynamics@80, randomize_prop_inertia@93, randomize_arm_length@108, randomize_drag@121, main@131 |
| [examples/rendering/cam_config.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/cam_config.py>) | 40 | Ví dụ/demo, không mặc định tham gia run nhóm | main@19 |
| [examples/rendering/cameras.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/cameras.py>) | 156 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@26, add_smiley@38, main@72, plot_results@121 |
| [examples/rendering/draw_line.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/draw_line.py>) | 37 | Ví dụ/demo, không mặc định tham gia run nhóm | main@11 |
| [examples/rendering/led_deck.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/led_deck.py>) | 101 | Ví dụ/demo, không mặc định tham gia run nhóm | main@46 |
| [examples/rendering/raycasting.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/raycasting.py>) | 52 | Ví dụ/demo, không mặc định tham gia run nhóm | main@18, plot_depth@40 |
| [examples/rendering/splat_camera.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_camera.py>) | 116 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@39, main@51, plot_views@83 |
| [examples/rendering/splat_depth.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_depth.py>) | 103 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@43, main@54, plot_depth@78 |
| [examples/rendering/splat_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_gradients.py>) | 180 | Ví dụ/demo, không mặc định tham gia run nhóm | _camera_viewmats@51, _build_renderer@77, plot_results@104, main@132 |
| [examples/rendering/splat_viewer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_viewer.py>) | 55 | Ví dụ/demo, không mặc định tham gia run nhóm | trajectory@27, main@34 |
| [tests/conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/conftest.py>) | 67 | Kiểm thử/evaluation theo workflow của repo | available_backends@24, device@38, drone_dynamics_fns@52, drone_dynamics@61 |
| [tests/fuzzing/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/fuzzing/conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/conftest.py>) | 6 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/fuzzing/test_mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/test_mellinger.py>) | 331 | Kiểm thử/evaluation theo workflow của repo | _vector@28, _rpy@34, _states@42, _ctrl_states@49, _state_cmds@56, _attitude_cmds@66, _body_rate_cmds@72, _reference_step@77, test_params@112, test_state2attitude@141, test_attitude2force_torque@176, test_body_rate2force_torque@217, test_mixer@253, sim@270, test_end_to_end@278 |
| [tests/integration/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/integration/test_disturbance.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_disturbance.py>) | 43 | Kiểm thử/evaluation theo workflow của repo | disturbance_fn@11, test_disturbance@21 |
| [tests/integration/test_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_envs.py>) | 34 | Kiểm thử/evaluation theo workflow của repo | test_gymnasium_reset@10 |
| [tests/integration/test_examples.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_examples.py>) | 70 | Kiểm thử/evaluation theo workflow của repo | test_example_main@38, test_examples_in_docs@63 |
| [tests/integration/test_interfaces.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_interfaces.py>) | 172 | Kiểm thử/evaluation theo workflow của repo | test_state_interface@15, test_state_interface_body_rate_feedforward@36, test_attitude_interface@62, test_body_rate_interface@87, test_rotor_vel_interface@113, test_swarm_control@133, test_yaw_rotation@154 |
| [tests/integration/test_models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_models.py>) | 12 | Kiểm thử/evaluation theo workflow của repo | test_attitude_symbolic@10 |
| [tests/integration/test_reset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_reset.py>) | 123 | Kiểm thử/evaluation theo workflow của repo | vectorize_state@14, test_reset_during_simulation@22, test_reset_multi_world@46, test_reset_masked_batched_params@73 |
| [tests/integration/dynamics/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/dynamics/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/integration/dynamics/test_identification_pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/dynamics/test_identification_pipeline.py>) | 57 | Kiểm thử/evaluation theo workflow của repo | test_sys_id_rotation@13, test_sys_id_translation@37 |
| [tests/unit/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/unit/test_contacts.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_contacts.py>) | 171 | Kiểm thử/evaluation theo workflow của repo | test_contacts@17, test_contacts_between_drones@29, test_contacts_ignore@48, test_contact_bodies@82, _attach_obstacle@100, test_contacts_with_obstacle@121, test_max_geom_pairs_caps_contact_buffer@143, test_capped_contacts_identify_colliding_drones@158 |
| [tests/unit/test_functional.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_functional.py>) | 181 | Kiểm thử/evaluation theo workflow của repo | test_functional_resets@20, test_functional_steps@38, test_functional_attitude_control@54, test_functional_attitude_control_device@100, test_functional_state_control@113, test_functional_state_control_device@159, test_functional_controllable@173 |
| [tests/unit/test_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_gradients.py>) | 78 | Kiểm thử/evaluation theo workflow của repo | test_state_cmd_gradients@16, test_attitude_cmd_gradients@40, test_force_torque_cmd_gradients@60 |
| [tests/unit/test_integrators.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_integrators.py>) | 46 | Kiểm thử/evaluation theo workflow của repo | test_integrators_close_to_default@15 |
| [tests/unit/test_pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_pipeline.py>) | 116 | Kiểm thử/evaluation theo workflow của repo | fn_a@20, fn_b@24, fn_c@28, test_append_and_prepend_order_and_names@33, test_insert_before_after@43, test_replace_keeps_position_and_name@53, test_remove_existing_stage@61, test_unique_names@68, test_anonymous_fn_requires_name@77, test_missing_stage@86, test_explicit_name_with_append@97, test_pipeline_snapshot@104 |
| [tests/unit/test_plugins.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_plugins.py>) | 141 | Kiểm thử/evaluation theo workflow của repo | Counter@28, Counter.create@34, counter_plugin@39, accumulater_plugin@45, test_empty_by_default@54, test_builds@62, test_plugin_data_changes@74, test_plugin_resets@89, test_plugin_masked_reset@104, test_chained_plugins@123 |
| [tests/unit/test_readme.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_readme.py>) | 16 | Kiểm thử/evaluation theo workflow của repo | test_readme_lists_all_drones@12 |
| [tests/unit/test_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_render.py>) | 92 | Kiểm thử/evaluation theo workflow của repo | test_render_camera_selection_from_name@14, test_render_camera_selection_from_id@28, test_drone_camera_follows_drone@41, test_render_free_camera@62, test_render_spins_props@74 |
| [tests/unit/test_sensors.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_sensors.py>) | 52 | Kiểm thử/evaluation theo workflow của repo | test_camera_rays@15, test_render_depth@36, test_build_render_depth_fn@45 |
| [tests/unit/test_sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_sharding.py>) | 118 | Kiểm thử/evaluation theo workflow của repo | assert_sharding@31, test_placement@39, test_sharded_oop_api@62, test_sharded_functional_api@77, test_sharded_step_values@93, test_sharded_contacts@107 |
| [tests/unit/test_sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_sim.py>) | 702 | Kiểm thử/evaluation theo workflow của repo | array_meta_assert@29, array_compare_assert@45, test_sim_init@59, test_sim_data_buffers_are_distinct@113, test_reset@133, test_reset_masked@170, test_sim_step@221, test_state_control_forwards_body_rates@233, test_sim_attitude_control@251, test_sim_attitude_control_device@277, test_sim_state_control@288, test_sim_state_control_device@315, test_render_human@327, test_render_rgb_array@334, test_device@345, test_sync_shape_consistency@354, test_control_frequency@364, test_control_frequency_rotor_vel@405, test_seed@412, test_seed_reset@424, test_floor_penetration@434, test_rotor_vel_clip@460, test_thrust_clip@489, test_spec_copy_during_attach@511, test_drone_meshes_shared@524, test_data_committed@553, test_compile@581, test_scan_results@592, test_change_material@615, test_change_material_errors@639, test_build_data@664, test_fused_model@674, test_partial_reset_keeps_shared_arrays@683, test_full_reset_restores_shared_arrays@693 |
| [tests/unit/test_splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_splat.py>) | 310 | Kiểm thử/evaluation theo workflow của repo | _write_splat@30, test_viewmats@44, test_camera_intrinsics@62, test_attach_splats@74, test_attach_splats_scene_only@94, test_attach_splats_sh_mismatch@104, test_attach_splats_no_input@113, test_render_splat_before_attach@120, test_render_splat_cpu_warning@135, test_render_splat_rgb@150, test_render_splat_clips@172, test_render_splat_camera@188, test_render_splat_rgbd@205, test_render_splat_rgbd_range@233, test_build_render_splat_fn@252, test_build_render_splat_rgbd_fn@275, test_splat_viewer@300 |
| [tests/unit/test_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_utils.py>) | 145 | Kiểm thử/evaluation theo workflow của repo | test_enable_cache@22, test_world_mask@66, test_world_mask_covers_batched_arrays@80, test_world_mask_user_dataclass@90, test_world_mask_matches_structure@104, test_world_mask_rejects_tagged_struct@126, test_world_mask_infers_randomized_parameter@137 |
| [tests/unit/test_visualizations.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_visualizations.py>) | 90 | Kiểm thử/evaluation theo workflow của repo | test_draw_capsule@11, test_draw_capsule_cylinder@30, test_draw_line@47, test_draw_points@63, test_draw_combined@79 |
| [tests/unit/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/unit/control/test_core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/test_core.py>) | 57 | Kiểm thử/evaluation theo workflow của repo | test_load_fn_params_keys@29, test_unknown_drone@37, test_unknown_controller@47, test_parametrize_xp_namespace@54 |
| [tests/unit/control/test_mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/test_mellinger.py>) | 374 | Kiểm thử/evaluation theo workflow của repo | create_rnd_states@22, test_state2attitude@29, test_attitude2force_torque@45, test_body_rate2force_torque@66, test_force_torque2rotor_vel@87, test_state2attitude_at_setpoint@106, test_state2attitude_integral_error_accumulation@122, test_attitude2force_torque_at_setpoint@149, test_attitude2force_torque_zero_thrust@164, test_body_rate2force_torque_at_setpoint@177, test_body_rate2force_torque_zero_thrust@192, test_body_rate2force_torque_sign@205, test_body_rate2force_torque_matches_attitude@221, test_body_rate2force_torque_leveling@243, test_state2attitude_batch_consistency@262, test_attitude2force_torque_batch_consistency@277, test_body_rate2force_torque_batch_consistency@294, test_force_torque2rotor_vel_batch_consistency@321, test_attitude2force_torque_batch_zero_thrust@335, test_force_torque2rotor_vel_batch_zero_force@351, test_force_torque2rotor_vel_symmetric@368 |
| [tests/unit/control/test_transform.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/test_transform.py>) | 69 | Kiểm thử/evaluation theo workflow của repo | core_params@13, test_force2pwm_pwm2force_roundtrip@18, test_force2pwm_boundary@28, test_motor_force2rotor_vel_shape@36, test_motor_force2rotor_vel_positive@43, test_motor_force2rotor_vel_batched_coefficients@50 |
| [tests/unit/dynamics/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/unit/dynamics/test_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_dynamics.py>) | 289 | Kiểm thử/evaluation theo workflow của repo | _enable_x64@27, create_rnd_states@45, create_rnd_commands@59, make_inputs@64, make_params@94, state_vector@108, symbolic_flags@114, assert_array_meta@124, assert_shapes@139, check_shapes@151, test_dynamics_features@165, test_dynamics_shapes@181, test_dynamics_shapes_batched@187, test_symbolic_dynamics@200, test_compare_batched_non_batched@230, test_batched_params@246, test_numeric_jit@273, test_external_wrench@289 |
| [tests/unit/dynamics/test_identification.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_identification.py>) | 65 | Kiểm thử/evaluation theo workflow của repo | _enable_x64@14, test_translation_jacobian@32 |
| [tests/unit/dynamics/test_parametrization.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_parametrization.py>) | 71 | Kiểm thử/evaluation theo workflow của repo | test_dynamics_parameter_loading@24, test_model_parameter_loading@31, test_unknown_drone@38, test_unknown_dynamics@50, test_supported_pairs@58, test_dynamics_parametrization@69 |
| [tests/unit/dynamics/test_preprocessing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_preprocessing.py>) | 60 | Kiểm thử/evaluation theo workflow của repo | test_preprocessing@12, test_derivatives_svf@33 |
| [tests/unit/dynamics/test_rotation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_rotation.py>) | 270 | Kiểm thử/evaluation theo workflow của repo | create_uniform_quats@21, create_uniform_ang_vel@27, test_ang_vel2quat_dot@34, test_ang_vel2rpy_rates_two_way@53, test_ang_vel2rpy_rates_batching@63, test_rpy_rates2ang_vel_batching@79, test_ang_vel2rpy_rates_symbolic@95, test_rpy_rates2ang_vel_symbolic@109, test_ang_vel_deriv2rpy_rates_deriv_two_way@123, test_ang_vel_deriv2rpy_rates_deriv_batching@139, test_rpy_rates_deriv2ang_vel_deriv_batching@160, test_ang_vel_deriv2rpy_rates_deriv_symbolic@181, test_rpy_rates_deriv2ang_vel_deriv_symbolic@201, test_quat2matrix_symbolic@224, test_rpy2matrix_symbolic@235, test_quat2euler_symbolic@249, test_symbolic_function_names_unique@266 |

</details>

<details>
<summary>crazyflow_experiments: 150 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [crazyflow_experiments/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/__init__.py>) | 6 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/benchmarks/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/__init__.py>) | 5 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/benchmarks/aerial_gym_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/aerial_gym_dynamics.py>) | 190 | Module/script; xem symbols và source để biết call path | BenchmarkSimParamsCPU@47, BenchmarkSimParamsGPU@59, benchmark_aerial_gym@75, run_benchmarks@116, main@157 |
| [crazyflow_experiments/benchmarks/common.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/common.py>) | 264 | Module/script; xem symbols và source để biết call path | WorkerError@41, _isolated_target@45, run_isolated@52, _is_dominated@85, benchmark_function@104, run_sweep@120, metadata@162, load_result_keys@198, save_results@217, checkpoint@236, check_parameters@241 |
| [crazyflow_experiments/benchmarks/crazyflow_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_dynamics.py>) | 297 | Module/script; xem symbols và source để biết call path | _cpu_sharding@65, configure_cpu@74, pin_worker_threads@86, _hover_rotor_vel@104, benchmark_crazyflow@111, run_benchmarks@205, main@264 |
| [crazyflow_experiments/benchmarks/crazyflow_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_gradients.py>) | 181 | Module/script; xem symbols và source để biết call path | benchmark_crazyflow_grad@45, run_benchmarks@106, main@154 |
| [crazyflow_experiments/benchmarks/crazyflow_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_render.py>) | 424 | Module/script; xem symbols và source để biết call path | add_obstacles@90, _set_drone_height@152, check_parameters@163, benchmark_render@176, run_benchmarks@249, print_summary@304, inspect_env@337, main@389 |
| [crazyflow_experiments/benchmarks/crazyflow_scaling.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_scaling.py>) | 119 | Module/script; xem symbols và source để biết call path | run_benchmarks@43, main@86 |
| [crazyflow_experiments/benchmarks/crazyflow_splat_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_splat_render.py>) | 276 | Module/script; xem symbols và source để biết call path | _build_sim@61, benchmark_render@83, run_benchmarks@129, print_summary@183, inspect_env@214, main@243 |
| [crazyflow_experiments/benchmarks/diff_aero_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_dynamics.py>) | 181 | Module/script; xem symbols và source để biết call path | create_env_config@47, benchmark_diff_aero@64, run_benchmarks@109, main@144 |
| [crazyflow_experiments/benchmarks/diff_aero_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_gradients.py>) | 237 | Module/script; xem symbols và source để biết call path | create_env_config@46, _run_backward@71, benchmark_diff_aero_grad@99, run_benchmarks@156, main@200 |
| [crazyflow_experiments/benchmarks/diff_aero_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_render.py>) | 369 | Module/script; xem symbols và source để biết call path | check_parameters@57, create_env_config@70, benchmark_render@107, run_benchmarks@160, print_summary@215, inspect_env@248, main@328 |
| [crazyflow_experiments/benchmarks/flightmare_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/flightmare_dynamics.py>) | 160 | Module/script; xem symbols và source để biết call path | benchmark_flightmare@48, run_benchmarks@93, main@130 |
| [crazyflow_experiments/benchmarks/flightmare_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/flightmare_render.py>) | 351 | Module/script; xem symbols và source để biết call path | _die_with_parent@80, _launch_unity@85, _vehicles@95, _connect@115, _render@139, benchmark_render@166, run_benchmarks@204, print_summary@258, inspect_env@289, main@317 |
| [crazyflow_experiments/benchmarks/gym_pybullet_drones_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/gym_pybullet_drones_dynamics.py>) | 225 | Module/script; xem symbols và source để biết call path | check_action_space@44, benchmark_gym_pybullet_drones@57, run_benchmarks@149, main@188 |
| [crazyflow_experiments/benchmarks/l2f_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/l2f_dynamics.py>) | 152 | Module/script; xem symbols và source để biết call path | benchmark_l2f@40, run_benchmarks@85, main@122 |
| [crazyflow_experiments/benchmarks/stats.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/stats.py>) | 271 | Module/script; xem symbols và source để biết call path | with_fps@20, analyze_crazyflow@25, analyze_vs_gpd@35, analyze_gradients@53, analyze_speedup@65, analyze_annotations@102, _log_ratios@166, analyze_rendering@177, analyze_splat_vs_unity@193, main@210 |
| [crazyflow_experiments/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/__init__.py>) | 1 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/control/config.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/config.py>) | 176 | Controller, mixer hoặc đổi cấp lệnh | drone_params@33, build_trajectory@49, FlightStart@82, FlightStart.start_time@88, FlightStart.start_pose@92, TrajectoryConfig@99, TrajectoryConfig.from_config@113, TrajectoryConfig.build@118, TrajectorySetConfig@135, TrajectorySetConfig.from_config@151, TrajectorySetConfig.build@169 |
| [crazyflow_experiments/control/controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/controller.py>) | 38 | Controller, mixer hoặc đổi cấp lệnh | Controller@13, Controller.__call__@17, Controller.done@29 |
| [crazyflow_experiments/control/interface.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/interface.py>) | 23 | Controller, mixer hoặc đổi cấp lệnh | control_interface@8 |
| [crazyflow_experiments/control/loop.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/loop.py>) | 20 | Controller, mixer hoặc đổi cấp lệnh | sleep_until_next_cycle@9 |
| [crazyflow_experiments/control/mellinger_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/mellinger_controller.py>) | 147 | Controller, mixer hoặc đổi cấp lệnh | MellingerController@26, MellingerController.__init__@32, MellingerController.__call__@83, MellingerController.done@145 |
| [crazyflow_experiments/control/model_predictive_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/model_predictive_controller.py>) | 282 | Controller, mixer hoặc đổi cấp lệnh | create_acados_model@28, create_ocp_solver@55, ModelPredictiveController@173, ModelPredictiveController.__init__@176, ModelPredictiveController.__call__@217, ModelPredictiveController.done@280 |
| [crazyflow_experiments/control/simulator.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/simulator.py>) | 24 | Controller, mixer hoặc đổi cấp lệnh | extract_obs@14 |
| [crazyflow_experiments/control/state_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/state_controller.py>) | 49 | Controller, mixer hoặc đổi cấp lệnh | StateController@18, StateController.__init__@21, StateController.__call__@32, StateController.done@47 |
| [crazyflow_experiments/control/takeoff.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/takeoff.py>) | 109 | Controller, mixer hoặc đổi cấp lệnh | TakeoffTrajectory@24, TakeoffTrajectory.pos@36, TakeoffTrajectory.vel@41, TakeoffTrajectory.acc@45, TakeoffTrajectory.yaw@49, TakeoffTrajectory.setpoints@54, takeoff@70 |
| [crazyflow_experiments/control/trajectories.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/trajectories.py>) | 476 | Controller, mixer hoặc đổi cấp lệnh | Trajectory@20, Trajectory.pos@31, Trajectory.vel@35, Trajectory.acc@39, Trajectory.yaw@43, Trajectory.warm_up@46, PeriodicTrajectory@53, PeriodicTrajectory.pos@65, PeriodicTrajectory.vel@69, PeriodicTrajectory.acc@73, PeriodicTrajectory.order@77, PeriodicTrajectory.extent@82, PeriodicTrajectory.place@86, PeriodicTrajectory.yaw@90, PeriodicTrajectory.theta@112, spline_derivative@126, Ellipse@133, Ellipse.pos@138, Ellipse3D@151, Ellipse3D.pos@156, Lissajous@170, Lissajous.pos@175, Figure8@188, Figure8.pos@193, Figure8Bent@207, Figure8Bent.pos@212, Flower1@226, Flower1.pos@231, Flower2@246, Flower2.pos@251, Pringle@265, Pringle.pos@270, Melon@284, Melon.pos@289, Spiral@304, Spiral.pos@309, Spiral3D@324, Spiral3D.pos@329, _linear_chirp@341, Chirp1D@349, Chirp1D.pos@354, Chirp2D@367, Chirp2D.pos@372, CompositeTrajectory@386, CompositeTrajectory.__post_init__@403, CompositeTrajectory.starts@414, CompositeTrajectory.duration@423, CompositeTrajectory.pos@429, CompositeTrajectory.yaw@437, CompositeTrajectory._piecewise@441 |
| [crazyflow_experiments/control/trajectory_visualizer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/trajectory_visualizer.py>) | 94 | Controller, mixer hoặc đổi cấp lệnh | load_config@32, plot_trajectory@40, main@83 |
| [crazyflow_experiments/core/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/__init__.py>) | 1 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/core/agents/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/__init__.py>) | 1 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/core/agents/bptt_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/bptt_agent.py>) | 141 | Module/script; xem symbols và source để biết call path | ActorNet@17, ActorNet.__call__@25, Agent@43, Agent.create@56, Agent.reinit@105 |
| [crazyflow_experiments/core/agents/bptt_agent_deterministic.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/bptt_agent_deterministic.py>) | 85 | Module/script; xem symbols và source để biết call path | ActorNet@15, ActorNet.__call__@23, Agent@36, Agent.sample_action@45, Agent.mean_action@50, Agent.create@55, Agent.reinit@74 |
| [crazyflow_experiments/core/agents/ppo_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/ppo_agent.py>) | 207 | Module/script; xem symbols và source để biết call path | ActorNet@17, ActorNet.__call__@24, CriticNet@43, CriticNet.__call__@49, Agent@60, Agent.create@78, Agent.reinit@153 |
| [crazyflow_experiments/core/agents/td3_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/td3_agent.py>) | 413 | Module/script; xem symbols và source để biết call path | ActorNet@22, ActorNet.__call__@30, CriticNet@41, CriticNet.__call__@48, TD3Agent@58, TD3Agent.create@83, TD3Agent.reinit@177, Transition@212, ReplayBuffer@222, ReplayBuffer.create@237, update_policy@279, load_actor_params@390, load_actor@396 |
| [crazyflow_experiments/core/agents/vision_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/vision_agent.py>) | 139 | Module/script; xem symbols và source để biết call path | ImageEncoder@17, ImageEncoder.__call__@24, VisionPolicyNet@36, VisionPolicyNet.__call__@48, Agent@59, Agent.create@70, Agent.update@111 |
| [crazyflow_experiments/core/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/__init__.py>) | 1 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/core/envs/augmentation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/augmentation.py>) | 106 | Environment/task interface | CameraNoise@17, focal_length@26, build_zoom@31, build_augment@51 |
| [crazyflow_experiments/core/envs/domain_randomization.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/domain_randomization.py>) | 477 | Environment/task interface | Domain@31, Ranges@42, sample@67, replace_done@110, drift_imu@120, disturb@126, randomize_mass_inertia@135, DynamicsRanges@153, DynamicsRanges.scale@175, build_randomize_pos_vel_fn@180, build_reset_rotor_fn@204, build_reset_velocity_fn@220, build_randomize_mass_fn@233, build_randomize_inertia_fn@250, build_randomize_rotor_dynamics_fn@273, build_randomize_thrust_curve_fn@294, build_randomize_torque_curve_fn@315, Wrench@337, add_wrench_plugin@344, build_randomize_wrench_fn@353, Delay@379, add_delay_plugin@389, build_randomize_delay_fn@405, build_delay_attitude_fn@429, build_disturb_wrench_fn@457 |
| [crazyflow_experiments/core/envs/drone_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/drone_env.py>) | 356 | Environment/task interface | create_action_space@28, DroneEnv@61, DroneEnv.render@103, DroneEnv.close@108, DroneEnv.unwrapped@113, DroneEnv.create@118 |
| [crazyflow_experiments/core/envs/figure8_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/figure8_env.py>) | 384 | Environment/task interface | FigureEightEnv@29, FigureEightEnv.target_pos@41, FigureEightEnv.target_vel@48, FigureEightEnv.render@55, FigureEightEnv.create@82 |
| [crazyflow_experiments/core/envs/reach_pos_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/reach_pos_env.py>) | 362 | Environment/task interface | ReachPosEnv@28, ReachPosEnv.render@50, ReachPosEnv.create@59 |
| [crazyflow_experiments/core/envs/throw_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/throw_env.py>) | 592 | Environment/task interface | create_action_space@45, thrust2rotor_vel@69, _obs@75, _reward@86, _terminated@122, _truncated@128, _success@133, _apply_action@141, reset@167, step@181, reset_rotor_velocities@237, reset_randomization@248, reset_randomization_x_start@289, _make_default_data@362, ThrowEnv@375, ThrowEnv.render@420, ThrowEnv.close@435, ThrowEnv.create@440 |
| [crazyflow_experiments/core/envs/vision_reach_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/vision_reach_env.py>) | 454 | Environment/task interface | _splat_pool@42, setpoints@66, mount_camera@83, attitudes@97, set_inertial@107, _mass_thrust@126, VisionReachEnv@131, VisionReachEnv.render@168, VisionReachEnv.create@175 |
| [crazyflow_experiments/core/envs/wrappers.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/wrappers.py>) | 1198 | Environment/task interface | Wrapper@26, Wrapper.single_observation_space@35, Wrapper.observation_space@40, Wrapper.single_action_space@45, Wrapper.action_space@50, Wrapper.num_envs@55, Wrapper.unwrapped@60, Wrapper.steps@65, Wrapper.recursive_replace@70, Wrapper.render@77, Wrapper.close@81, NormalizeActions@88, NormalizeActions.single_action_space@97, NormalizeActions.action_space@103, NormalizeActions.create@108, quadratic_action_coefficients@143, NormalizeActionsQuadratic@172, NormalizeActionsQuadratic.single_action_space@181, NormalizeActionsQuadratic.action_space@187, NormalizeActionsQuadratic.create@192, ZeroYaw@246, ZeroYaw.create@255, AngleReward@283, AngleReward.create@292, VelocityPenalty@327, VelocityPenalty.create@336, ActionPenalty@370, ActionPenalty.single_observation_space@381, ActionPenalty.observation_space@391, ActionPenalty.create@396, StackFrames@464, StackFrames.single_observation_space@477, StackFrames.observation_space@487, StackFrames.create@492, ActionDelay@550, ActionDelay.create@564, ActionHistory@604, ActionHistory.single_observation_space@615, ActionHistory.observation_space@624, ActionHistory.create@629, PrivilegedCriticObs@657, PrivilegedCriticObs.single_observation_space@668, PrivilegedCriticObs.observation_space@675, PrivilegedCriticObs.create@680, NormalizeObs@712, NormalizeObs.create@724, FlattenJaxObservation@757, FlattenJaxObservation.single_observation_space@763, FlattenJaxObservation.observation_space@768, FlattenJaxObservation.create@776, TerminateOnMaxAngVel@815, TerminateOnMaxAngVel.create@825, QuatToMatrixObs@858, QuatToMatrixObs.single_observation_space@867, QuatToMatrixObs.observation_space@876, QuatToMatrixObs.create@881, GoalRelativeObs@913, GoalRelativeObs.create@925, ClipObs@953, ClipObs.create@964, _record_write@998, RecordData@1007, RecordData.create@1023, RecordData.pos_error@1113, RecordData.calc_rmse@1122, CurriculumWrapper@1127, CurriculumWrapper.create@1141 |
| [crazyflow_experiments/deploy/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/__init__.py>) | 1 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/deploy/crazyflie.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/crazyflie.py>) | 361 | Module/script; xem symbols và source để biết call path | Drone@44, Drone.__init__@47, Drone.obs@95, Drone.send_state@109, Drone.send_action@122, Drone.update_estimators@138, Drone.close@151, Drone._emergency_stop@161, Drone._thrust2pwm@169, Drone._connect@173, Drone._reset@247, Drone._apply_settings@266, Drone.return_to_start@284, Drone.land@353 |
| [crazyflow_experiments/deploy/experiment.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/experiment.py>) | 171 | Module/script; xem symbols và source để biết call path | is_px4@34, connect@39, start@84, track@110, finish@160 |
| [crazyflow_experiments/deploy/px4.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/px4.py>) | 628 | Module/script; xem symbols và source để biết call path | Drone@92, Drone.__init__@95, Drone.mode@222, Drone.offboard@228, Drone.armed@233, Drone.obs@238, Drone._is_outdated@252, Drone._send_state@258, Drone.send_action@263, Drone.wait_for_offboard@279, Drone.fly_to@288, Drone.hold@319, Drone.land@327, Drone.wait_for_takeover@340, Drone.close@347, Drone._spin@359, Drone._on_home@363, Drone._on_pose@372, Drone._on_vision@381, Drone._on_velocity@387, Drone._on_imu@392, Drone._on_gps@398, Drone._on_state@427, Drone._keepalive@440, Drone._publish_target@462, Drone._publish_cmd@469, Drone._position_target@472, Drone._attitude_target@488, Drone._wait_for_data@501, Drone._missing_hint@530, Drone._set_thrust_scaling@551, Drone._request_stream_rates@563, Drone._call@578, Drone._log_stream_rates@592, thrust2pwm@613 |
| [crazyflow_experiments/deploy/takeoff.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/takeoff.py>) | 75 | Module/script; xem symbols và source để biết call path | takeoff@24 |
| [crazyflow_experiments/figure8/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/__init__.py>) | 37 | Khởi tạo namespace hoặc re-export API | checkpoint_name@16 |
| [crazyflow_experiments/figure8/controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/controller.py>) | 141 | Module/script; xem symbols và source để biết call path | AttitudeRL@32, AttitudeRL.__init__@35, AttitudeRL.__call__@99, AttitudeRL._obs_rl@116, AttitudeRL._scale_actions@131, AttitudeRL.done@139 |
| [crazyflow_experiments/figure8/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/deploy.py>) | 98 | Module/script; xem symbols và source để biết call path | main@29 |
| [crazyflow_experiments/figure8/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/sim.py>) | 135 | Module/script; xem symbols và source để biết call path | main@38 |
| [crazyflow_experiments/figure8/train_bptt.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/train_bptt.py>) | 592 | Module/script; xem symbols và source để biết call path | Args@50, Args.create@101, reward_coefs@146, make_jitted_envs@159, RolloutData@199, update_policy@213, make_train_fn@302, setup_train@341, train_bptt@395, evaluate_bptt@478, main@529 |
| [crazyflow_experiments/figure8/train_ppo.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/train_ppo.py>) | 837 | Module/script; xem symbols và source để biết call path | Args@57, Args.create@128, reward_coefs@177, make_jitted_envs@190, RolloutData@243, collect_rollout@259, compute_gae@303, update_policy@337, make_train_fn@427, setup_train@484, train_ppo@544, load_agent@635, evaluate_ppo@652, evaluate_ppo_batched@692, main@766 |
| [crazyflow_experiments/learn2fly/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/__init__.py>) | 12 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/learn2fly/controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/controller.py>) | 132 | Module/script; xem symbols và source để biết call path | Learn2FlyRL@29, Learn2FlyRL.__init__@32, Learn2FlyRL._compute_scaling_coefficients@69, Learn2FlyRL.__call__@90, Learn2FlyRL._obs@107, Learn2FlyRL._scale_actions@121, Learn2FlyRL.done@126, Learn2FlyRL._safety_check@130 |
| [crazyflow_experiments/learn2fly/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/deploy.py>) | 83 | Module/script; xem symbols và source để biết call path | main@40 |
| [crazyflow_experiments/learn2fly/export.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/export.py>) | 167 | Module/script; xem symbols và source để biết call path | _dense_layers@20, _float_literal@43, _format_array_values@51, _validate_layer_chain@65, _format_layer@74, export_header@96 |
| [crazyflow_experiments/learn2fly/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/sim.py>) | 126 | Module/script; xem symbols và source để biết call path | main@42 |
| [crazyflow_experiments/learn2fly/train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/train.py>) | 769 | Module/script; xem symbols và source để biết call path | Args@80, Args.__post_init__@141, Args.rollout_batchsize@150, Args.num_iterations@155, _action_obs_wrappers@161, make_reach_pos_envs@173, RolloutData@217, collect_rollout@228, make_train_fn@286, setup_train@333, _masked_mean@376, train_td3@381, _log_eval_to_wandb@506, _eval_episodes@552, eval_reach_pos@591, make_figure8_env@614, make_figure8_envs@630, eval_figure8@638, main@673 |
| [crazyflow_experiments/mppi_obstacles/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/__init__.py>) | 9 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/mppi_obstacles/controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/controller.py>) | 336 | Module/script; xem symbols và source để biết call path | AttitudeMPPIController@42, AttitudeMPPIController.__init__@45, AttitudeMPPIController.__call__@123, AttitudeMPPIController.start@156, AttitudeMPPIController.elapsed@160, AttitudeMPPIController.reference_positions@164, AttitudeMPPIController.done@169, build_compute_control_fn@174, update_mode@257, shift_controls@281, set_state@293, compute_cost@306 |
| [crazyflow_experiments/mppi_obstacles/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/deploy.py>) | 117 | Module/script; xem symbols và source để biết call path | main@32 |
| [crazyflow_experiments/mppi_obstacles/generate_markers.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/generate_markers.py>) | 166 | Module/script; xem symbols và source để biết call path | marker_positions@29, is_unique_deck@41, generate_mocap_decks@57, export_decks_to_csv@107, visualize_decks@124, main@149 |
| [crazyflow_experiments/mppi_obstacles/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/sim.py>) | 261 | Module/script; xem symbols và source để biết call path | build_initial_info@44, create_sim@59, render_obstacles@75, should_render@88, run_experiment@93, _render_experiment_frame@150, save_data@175, save_recording@184, run@229, main@249 |
| [crazyflow_experiments/mppi_obstacles/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/utils.py>) | 24 | Module/script; xem symbols và source để biết call path | experiment_name@11, load_config@22 |
| [crazyflow_experiments/racing/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/__init__.py>) | 1 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/racing/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/deploy.py>) | 99 | Module/script; xem symbols và source để biết call path | main@30 |
| [crazyflow_experiments/racing/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/sim.py>) | 142 | Module/script; xem symbols và source để biết call path | simulate@30, log_episode_stats@129 |
| [crazyflow_experiments/racing/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/control/__init__.py>) | 1 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/racing/control/attitude_mpcc.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/control/attitude_mpcc.py>) | 299 | Controller, mixer hoặc đổi cấp lệnh | create_acados_model@28, create_ocp_solver@62, AttitudeMPCC@191, AttitudeMPCC.__init__@194, AttitudeMPCC.compute_control@247, AttitudeMPCC.step_callback@289 |
| [crazyflow_experiments/sim2real/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/__init__.py>) | 7 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/sim2real/compute_rmses.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/compute_rmses.py>) | 202 | Module/script; xem symbols và source để biết call path | load_recording@53, crashed@69, middle_run@82, find_conditions@102, simulator_paths@131, compute_model@141, main@188 |
| [crazyflow_experiments/sim2real/compute_stats.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/compute_stats.py>) | 214 | Module/script; xem symbols và source để biết call path | load_rmses@96, iut@114, geometric_mean_ratio@133, compare@150, main@171 |
| [crazyflow_experiments/sim2real/crazysim_sim_tick.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/crazysim_sim_tick.py>) | 104 | Module/script; xem symbols và source để biết call path | patch@84, main@92 |
| [crazyflow_experiments/sim2real/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/deploy.py>) | 88 | Module/script; xem symbols và source để biết call path | main@39 |
| [crazyflow_experiments/sim2real/run_crazysim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/run_crazysim.py>) | 383 | Module/script; xem symbols và source để biết call path | bootstrap@73, condition_config@105, recording_paths@130, setup_gz_environment@139, generate_model_sdf@150, start_gz_sim@174, start_cf2@203, stop_gz_processes@214, run_condition@224, run_single@283, record_condition@298, write_attempts@317, chown_results_to_workspace_owner@333, main@345 |
| [crazyflow_experiments/sim2real/sim_automation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_automation.py>) | 84 | Module/script; xem symbols và source để biết call path | main@16 |
| [crazyflow_experiments/sim2real/sim_crazyflow.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_crazyflow.py>) | 133 | Module/script; xem symbols và source để biết call path | rollout@34, main@124 |
| [crazyflow_experiments/sim2real/sim_crazysim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_crazysim.py>) | 238 | Module/script; xem symbols và source để biết call path | takeoff_succeeded@55, Clock@80, Clock.__init__@89, Clock.sleep_until_next_cycle@94, rollout@108, main@224 |
| [crazyflow_experiments/sim2real/sim_crazysim_interface.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_crazysim_interface.py>) | 438 | Module/script; xem symbols và source để biết call path | SitlCrazyflie@56, SitlCrazyflie.__init__@64, SitlCrazyflie._connect_to_drone@73, SitlCrazyflie._reset_drone@102, SitlCrazyflie._apply_drone_settings@109, SitlCrazyflie.send_action@125, SitlCrazyflie.update_estimators@141, SitlCrazyflie.close@147, SitlCrazyflie.get_obs@154, SitlCrazyflie.sim_time@158, SitlCrazyflie._thrust2pwm@162, GzCrazyflie@171, GzCrazyflie.__init__@174, GzCrazyflie.get_obs@207, GzCrazyflie.sim_time@211, GzCrazyflie._odometry_callback@215, load_mj_backend@245, MjCrazyflie@309, MjCrazyflie.__init__@317, MjCrazyflie._run_sim@378, MjCrazyflie.sim_time@416, MjCrazyflie.get_obs@420, MjCrazyflie.close@434 |
| [crazyflow_experiments/sim2real/sim_flightmare.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_flightmare.py>) | 320 | Module/script; xem symbols và source để biết call path | state2obs@49, identified_config@62, MellingerAttitudeControl@88, MellingerAttitudeControl.__init__@93, MellingerAttitudeControl.__call__@101, ApproachControl@113, ApproachControl.__init__@125, ApproachControl.__call__@133, Simulator@158, Simulator.__init__@171, Simulator.reset@190, Simulator.step@203, step_attitude_loop@220, rollout@236, main@311 |
| [crazyflow_experiments/sim2real/sim_l2f.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_l2f.py>) | 196 | Module/script; xem symbols và source để biết call path | state2obs@40, MellingerAttitudeControl@52, MellingerAttitudeControl.__init__@55, MellingerAttitudeControl.__call__@65, Simulator@81, Simulator.__init__@84, Simulator.reset@98, Simulator.step@104, step_attitude_loop@111, rollout@127, main@187 |
| [crazyflow_experiments/sim2real/sim_pybullet.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_pybullet.py>) | 464 | Module/script; xem symbols và source để biết call path | state2obs@77, identified_drone@93, rotor_dynamics@153, rotor_inertia_torque@181, RotorModel@207, RotorModel.__init__@215, RotorModel.gpd2rotor_vel@231, RotorModel.rotor_vel2gpd@235, RotorModel.__call__@240, body_ang_vel@262, DSLAttitudeControl@267, DSLAttitudeControl.__init__@274, DSLAttitudeControl.__call__@292, MellingerAttitudeControl@306, MellingerAttitudeControl.__init__@313, MellingerAttitudeControl.__call__@328, step_attitude_loop@342, rollout@358, main@455 |
| [crazyflow_experiments/sim2real/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/utils.py>) | 84 | Module/script; xem symbols và source để biết call path | param_grid@27, generate_filename_from_config@34, next_recording_path@52, list2dict@76 |
| [crazyflow_experiments/sysid/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/__init__.py>) | 5 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/sysid/collect_data.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/collect_data.py>) | 128 | Module/script; xem symbols và source để biết call path | resample@46, main@69 |
| [crazyflow_experiments/sysid/data_converter_mocap.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/data_converter_mocap.py>) | 208 | Module/script; xem symbols và source để biết call path | extract_and_plot@62, extract_and_save_to_csv@88, plot_tf_data@163 |
| [crazyflow_experiments/sysid/data_converter_px4.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/data_converter_px4.py>) | 542 | Module/script; xem symbols và source để biết call path | Recording@153, rotation_from_px4@186, topic@191, blocks@200, trajectory_window@207, localization@224, reset_intervals@237, gnss_intervals@247, vision_intervals@283, report_absorbed@325, merge_intervals@334, read_log@346, latest_before@432, valid_segments@437, save_to_csv@457, plot_recording@476, ask_time@510 |
| [crazyflow_experiments/sysid/extract_thrust_from_video.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/extract_thrust_from_video.py>) | 1377 | Module/script; xem symbols và source để biết call path | Regions@116, Regions.save@124, Regions.load@137, Regions.terminal_slice@151, Regions.display_box@158, Regions.lcd_transform@165, ValueLine@182, TerminalEvent@191, Command@199, Adjust@208, Decoded@216, Reading@232, iter_frames@247, frame_at@264, frame_size@275, preview_scale@290, select_rectangle@296, select_corners@308, mask_runs@404, ink_mask@410, parse_value_line@424, same_text@457, pane_changed@468, scan_terminal@483, find_commands@517, glyph_similarity@548, GlyphLibrary@557, GlyphLibrary.prototype@568, GlyphLibrary.match@572, GlyphLibrary.save@585, GlyphLibrary.load@595, label_glyphs@604, read_commands@653, drop_redraws@663, step_ends@678, rectify@707, segment_boxes@713, to_bw@729, segment_darkness@741, split_segments@760, segments_value@776, decode_display@790, force_segments@819, read_step@852, track_display@879, collect_displays@901, put_text@967, draw_reading@980, review_sheet@1019, review_header@1033, list_steps@1051, locate_box@1059, print_table@1077, review@1091, write_csv@1201, run@1226, main@1312 |
| [crazyflow_experiments/sysid/fit_pwm_to_thrust.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/fit_pwm_to_thrust.py>) | 102 | Module/script; xem symbols và source để biết call path | read_file@35, thrust_model_func@43, fixed_alpha_thrust_model@49 |
| [crazyflow_experiments/sysid/fit_simplified_model.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/fit_simplified_model.py>) | 195 | Module/script; xem symbols và source để biết call path | load_drone_params@66, pwm2thrust@90, load_recording@102, params_table@137, main@152 |
| [crazyflow_experiments/sysid/fit_thrust_to_thrust.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/fit_thrust_to_thrust.py>) | 152 | Module/script; xem symbols và source để biết call path | Fit@41, Fit.predict@50, Fit.formula@54, design@67, read_file@72, fit_model@80, print_table@90, print_config_lines@98 |
| [crazyflow_experiments/sysid/lol_sysid.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/lol_sysid.py>) | 932 | Module/script; xem symbols và source để biết call path | extract_timeframes@325, slice_gaps_and_interpolate@351, filter_ema@493, combine@509, estimate_motor_parameters@615 |
| [crazyflow_experiments/sysid/px4_random_thrust.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/px4_random_thrust.py>) | 323 | Module/script; xem symbols và source để biết call path | RandomThrustNode@83, RandomThrustNode.__init__@86, RandomThrustNode._on_imu@111, RandomThrustNode._on_state@114, RandomThrustNode._on_battery@117, RandomThrustNode._on_statustext@120, RandomThrustNode._publish_setpoint@123, RandomThrustNode.spin_for@139, RandomThrustNode.wait_for_data@145, RandomThrustNode.call@155, RandomThrustNode.set_offboard@168, RandomThrustNode.arm@183, RandomThrustNode.force_disarm@195, RandomThrustNode.wait_armed@206, RandomThrustNode.voltage@214, infer_cells@219, confirm_cells@235, run@251, main@301 |
| [crazyflow_experiments/sysid/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/utils.py>) | 63 | Module/script; xem symbols và source để biết call path | csv2dict@16, dict2csv@44 |
| [crazyflow_experiments/throw/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/__init__.py>) | 21 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/throw/collect.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/collect.py>) | 427 | Module/script; xem symbols và source để biết call path | ThrowTrace@70, ReplayArtifacts@84, _obs_to_arrays@92, _first_state_index@96, _extract_throw_trace@101, _load_throw_traces@153, _make_eval_sim@160, _inject_exact_state_into_sim_data@180, _advance_eval_sim@210, _out_of_bounds@226, make_deploy_evaluation@243, _make_replay_artifacts@311, _initial_training_carry@334, _compute_success_curves@358, main@389 |
| [crazyflow_experiments/throw/controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/controller.py>) | 375 | Module/script; xem symbols và source để biết call path | _get_param_id@64, _send_params@85, _build_param_names@111, _make_ballistic_prediction_fn@135, ThrowController@185, ThrowController.__init__@196, ThrowController.__call__@260, ThrowController.precompute_param_ids@277, ThrowController.send_parameters@293, ThrowController.train@315, ThrowController.warmup_jit@340, ThrowController._default_x_throw@359, ThrowController._action_tf@368, ThrowController.done@373 |
| [crazyflow_experiments/throw/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/deploy.py>) | 262 | Module/script; xem symbols và source để biết call path | main@46, _save_recording@234 |
| [crazyflow_experiments/throw/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/sim.py>) | 108 | Module/script; xem symbols và source để biết call path | main@37 |
| [crazyflow_experiments/throw/train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/train.py>) | 732 | Module/script; xem symbols và source để biết call path | flat_obs@62, Args@87, Args.batch_size@135, Args.num_iterations@140, make_jitted_envs@146, RolloutData@191, update_policy@209, _set_x_start@303, reset_at_x_start@327, make_train_fns@339, setup_train@386, train@438, load_agent@552, evaluate@565, main@627 |
| [crazyflow_experiments/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/__init__.py>) | 1 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/utils/errors.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/errors.py>) | 101 | Tiện ích dữ liệu/metric/plot/geometry | tracking_error@20, tracking_rmse@43, sim2real_rmse@52, run_mask@80 |
| [crazyflow_experiments/utils/paths.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/paths.py>) | 26 | Tiện ích dữ liệu/metric/plot/geometry | new_recording_path@14 |
| [crazyflow_experiments/utils/ros.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/ros.py>) | 53 | Tiện ích dữ liệu/metric/plot/geometry | _call_service@11, clear_calibration@28, calibrate_async@33 |
| [crazyflow_experiments/vision/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/__init__.py>) | 5 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/vision/controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/controller.py>) | 146 | Module/script; xem symbols và source để biết call path | checkpoint@27, load_checkpoint@34, ReachController@44, ReachController.__init__@47, ReachController.warmup_jit@84, ReachController.reset@89, ReachController._observation@99, ReachController.__call__@112, ReachController._update_estimate@136, ReachController.done@143 |
| [crazyflow_experiments/vision/deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/deploy.py>) | 319 | Module/script; xem symbols và source để biết call path | policy_frame@68, crazyflie_imu_conversion@80, main@92 |
| [crazyflow_experiments/vision/deploy_gamepad.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/deploy_gamepad.py>) | 107 | Module/script; xem symbols và source để biết call path | main@27 |
| [crazyflow_experiments/vision/expert.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/expert.py>) | 175 | Module/script; xem symbols và source để biết call path | state_command@50, smooth_actions@65, expert_state@72, expert_attitude@80, build_expert@114, view@134 |
| [crazyflow_experiments/vision/scenes.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/scenes.py>) | 21 | Module/script; xem symbols và source để biết call path | splat@17 |
| [crazyflow_experiments/vision/sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/sim.py>) | 152 | Module/script; xem symbols và source để biết call path | imu@50, main@58 |
| [crazyflow_experiments/vision/train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/train.py>) | 615 | Module/script; xem symbols và source để biết call path | Args@43, Buffer@176, pack@186, unpack@193, create_buffer@200, insert@213, sample@226, train_epoch@234, Step@246, _advance@259, collect@292, flatten@318, Rollout@326, evaluate@337, score@368, build_randomization@400, build_env@439, build_policy@465, blind_imu@472, main@480 |
| [crazyflow_experiments/vision/viewer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/viewer.py>) | 46 | Module/script; xem symbols và source để biết call path | add_drone@21, update_drone_pose@32, gray2rgb@41 |
| [crazyflow_experiments/vision/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/control/__init__.py>) | 1 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/vision/control/gamepad_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/control/gamepad_controller.py>) | 101 | Controller, mixer hoặc đổi cấp lệnh | GamepadController@23, GamepadController.__init__@26, GamepadController.__call__@52, GamepadController.done@94, GamepadController._apply_deadzone@98 |
| [crazyflow_experiments/vision/reconstruct/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/__init__.py>) | 1 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/vision/reconstruct/align.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/align.py>) | 332 | Module/script; xem symbols và source để biết call path | SimilarityTransform@77, SimilarityTransform.as_dict@84, basis@94, rotate_harmonics@109, transform@125, Ramp@136, Ramp.__init__@139, Ramp.next@144, readout_text@153, draw_axes@169, place_camera@182, redraw@188, nudge@197, save@212, bind@219, refine@246, main@303 |
| [crazyflow_experiments/vision/reconstruct/export.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/export.py>) | 100 | Module/script; xem symbols và source để biết call path | export@24, main@78 |
| [crazyflow_experiments/vision/reconstruct/frames.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/frames.py>) | 155 | Module/script; xem symbols và source để biết call path | scan@24, select@50, write_frames@79, main@100 |
| [crazyflow_experiments/vision/reconstruct/sfm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/sfm.py>) | 211 | Module/script; xem symbols và source để biết call path | counts@31, run@41, extract_features@56, match_features@75, reconstruct@101, survey@117, main@154 |
| [crazyflow_experiments/vision/reconstruct/train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/train.py>) | 555 | Module/script; xem symbols và source để biết call path | Args@43, load_views@110, load_mask@121, knn_log_scales@128, init_params@134, normalize@164, to_metres@177, cap_anisotropy@188, render@193, build_loss_fn@218, reset_moments@246, psnr@258, learning_schedule@264, exposure_table@269, build_optimizer@275, build_step_fn@290, build_relocate_fn@316, build_inject_noise_fn@348, train@369, main@495 |
| [crazyflow_experiments/vision/ros/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/__init__.py>) | 1 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [crazyflow_experiments/vision/ros/cam_publisher.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/cam_publisher.py>) | 454 | Module/script; xem symbols và source để biết call path | CaptureCardNode@34, CaptureCardNode.__init__@39, CaptureCardNode._load_calibration@159, CaptureCardNode._undistort@199, CaptureCardNode._capture_loop@235, CaptureCardNode._on_frame_ready@280, CaptureCardNode._report_stats@370, CaptureCardNode.stop@415, main@426 |
| [crazyflow_experiments/vision/ros/cam_viewer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/cam_viewer.py>) | 262 | Module/script; xem symbols và source để biết call path | CameraViewer@27, CameraViewer.__init__@33, CameraViewer._on_image@79, CameraViewer.get_latest_image@103, CameraViewer._take_latest_image@110, CameraViewer._decode_image@121, CameraViewer.display_once@153, CameraViewer._report_stats@187, CameraViewer.stop@220, main@226 |
| [crazyflow_experiments/vision/ros/imu_publisher.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/imu_publisher.py>) | 50 | Module/script; xem symbols và source để biết call path | ImuPublisher@17, ImuPublisher.__init__@22, ImuPublisher.cf_log_callback@31 |
| [tests/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/__init__.py>) | 1 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [tests/conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/conftest.py>) | 54 | Kiểm thử/evaluation theo workflow của repo | requires_env@30, module_requires_env@35, repo_root@46, package_root@52 |
| [tests/px4_fixtures.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/px4_fixtures.py>) | 197 | Kiểm thử/evaluation theo workflow của repo | FakeMavros@29, FakeMavros.__init__@32, FakeMavros.set_mode@95, FakeMavros.targets@100, FakeMavros.publish_state@106, FakeMavros.close@116, FakeMavros._spin@123, FakeMavros._on_position_target@127, FakeMavros._on_attitude_target@131, FakeMavros._on_set_parameters@135, FakeMavros._on_interval@143, FakeMavros._publish_home@154, FakeMavros._publish_gps@160, FakeMavros._publish_vision@167, FakeMavros._publish_sensors@176 |
| [tests/sim2real_fixtures.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/sim2real_fixtures.py>) | 54 | Kiểm thử/evaluation theo workflow của repo | single_lap_config@23, fly@37, tracking_error@49 |
| [tests/test_benchmarks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_benchmarks.py>) | 192 | Kiểm thử/evaluation theo workflow của repo | run_benchmark@49, check_results@74, test_crazyflow_dynamics@89, test_crazyflow_dynamics_rotor_level@96, test_crazyflow_gradients@103, test_crazyflow_render@110, test_crazyflow_splat_render@117, test_flightmare_dynamics@124, test_flightmare_render@131, test_l2f_dynamics@138, test_diff_aero_dynamics@145, test_diff_aero_gradients@152, test_diff_aero_render@159, test_aerial_gym_dynamics@166, test_aerial_gym_dynamics_rotor_level@173, test_gym_pybullet_drones_dynamics@180, test_gym_pybullet_drones_dynamics_rotor_level@187 |
| [tests/test_controllers.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_controllers.py>) | 91 | Kiểm thử/evaluation theo workflow của repo | hover@25, test_state_controller_plays_the_trajectory@37, test_mellinger_controller_commands_attitude_and_thrust@52, test_mellinger_controller_heading_variants@68, test_mellinger_controller_mass_from_drone_config@87 |
| [tests/test_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_envs.py>) | 12 | Kiểm thử/evaluation theo workflow của repo | test_vision_reach_env@9 |
| [tests/test_errors.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_errors.py>) | 59 | Kiểm thử/evaluation theo workflow của repo | test_tracking_error_is_the_distance_to_the_reference@25, test_tracking_error_rejects_mismatched_shapes@36, test_sim2real_rmse_samples_the_simulation_at_the_real_timestamps@42, test_run_mask_selects_all_or_one_run@53 |
| [tests/test_figure8.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_figure8.py>) | 254 | Kiểm thử/evaluation theo workflow của repo | run_training@50, trained_checkpoint@84, single_lap_config@103, test_sim_tracks_the_trajectory@114, check_checkpoint@135, test_train_bptt@144, test_train_ppo@155, test_train_ppo_randomized@165, test_randomized_env@179, test_randomized_env_zero_scale@235 |
| [tests/test_learn2fly.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_learn2fly.py>) | 110 | Kiểm thử/evaluation theo workflow của repo | run_training@42, checkpoint@68, test_train_td3@75, test_sim_tracks_the_trajectory@94 |
| [tests/test_mppi_obstacles.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_mppi_obstacles.py>) | 33 | Kiểm thử/evaluation theo workflow của repo | test_mppi@16 |
| [tests/test_px4.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_px4.py>) | 344 | Kiểm thử/evaluation theo workflow của repo | to_global@45, xyz@49, test_thrust2pwm@53, test_thrust2pwm_linear_curve@63, test_thrust2pwm_limits@72, test_thrust2pwm_concave_curve@81, test_configured_model_has_params@96, test_configured_thrust_curves@102, fake@124, drone@133, mocap_drone@147, switch_to_offboard@160, test_stream_rates_are_requested@166, test_observation@171, test_rtk_loss_outdates_the_observation@194, test_mocap_watches_the_vision_pose@209, test_hold_stream_before_and_after_offboard@221, test_fly_to@242, test_attitude_setpoint@253, test_state_setpoint_hold_and_takeover@272, ConstantAttitude@311, ConstantAttitude.__init__@314, ConstantAttitude.__call__@320, ConstantAttitude.done@325, test_track_records_trajectory_time@330 |
| [tests/test_racing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_racing.py>) | 15 | Kiểm thử/evaluation theo workflow của repo | test_racing@12 |
| [tests/test_sim2real.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_sim2real.py>) | 33 | Kiểm thử/evaluation theo workflow của repo | test_sim_crazyflow_tracks_the_trajectory@25 |
| [tests/test_sim2real_l2f.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_sim2real_l2f.py>) | 28 | Kiểm thử/evaluation theo workflow của repo | test_sim_l2f_tracks_the_trajectory@22 |
| [tests/test_sim2real_pybullet.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_sim2real_pybullet.py>) | 32 | Kiểm thử/evaluation theo workflow của repo | test_sim_pybullet_tracks_the_trajectory@24 |
| [tests/test_throw.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_throw.py>) | 102 | Kiểm thử/evaluation theo workflow của repo | run_script@34, test_train@46, test_sim@78, test_collect_success_curves@83 |
| [tests/test_trajectories.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_trajectories.py>) | 91 | Kiểm thử/evaluation theo workflow của repo | test_provides_position_velocity_and_acceleration@28, ellipse@35, test_composite_plays_the_trajectories_one_after_another@40, test_composite_connects_matching_trajectories_directly@57, test_composite_transition_is_linear@66, test_composite_interpolates_the_yaw_through_the_transition@79, test_chirp_yaw_mode_sweeps_the_heading_while_hovering@85 |
| [tests/test_vision.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_vision.py>) | 73 | Kiểm thử/evaluation theo workflow của repo | trained@45, test_train@54, test_sim@67 |
| [tests/test_vision_align.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_vision_align.py>) | 40 | Kiểm thử/evaluation theo workflow của repo | colour@24, test_rotation_carries_the_colour_field@30 |
| [tests/throw_fixtures.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/throw_fixtures.py>) | 36 | Kiểm thử/evaluation theo workflow của repo | write_recording@14 |

</details>

<details>
<summary>gym-pybullet-drones: 33 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [gym_pybullet_drones/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/__init__.py>) | 21 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/control/BaseControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/BaseControl.py>) | 215 | Controller, mixer hoặc đổi cấp lệnh | BaseControl@8, BaseControl.__init__@18, BaseControl.reset@45, BaseControl.computeControlFromState@55, BaseControl.computeControl@97, BaseControl.setPIDCoefficients@138, BaseControl._getURDFParameter@180 |
| [gym_pybullet_drones/control/CTBRControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py>) | 249 | Controller, mixer hoặc đổi cấp lệnh | CTBRControl@13, CTBRControl.__init__@23, CTBRControl.reset@51, CTBRControl.computeControlFromState@61, CTBRControl.computeControl@103, CTBRControl.setPIDCoefficients@172, CTBRControl._getURDFParameter@214 |
| [gym_pybullet_drones/control/DSLPIDControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/DSLPIDControl.py>) | 297 | Controller, mixer hoặc đổi cấp lệnh | DSLPIDControl@9, DSLPIDControl.__init__@24, DSLPIDControl.reset@69, DSLPIDControl.computeControl@86, DSLPIDControl._dslPIDPositionControl@156, DSLPIDControl._dslPIDAttitudeControl@219, DSLPIDControl._one23DInterface@274 |
| [gym_pybullet_drones/control/MRACControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/MRACControl.py>) | 154 | Controller, mixer hoặc đổi cấp lệnh | MRACControl@12, MRACControl.__init__@18, MRACControl._compute_K@55, MRACControl.reset@105, MRACControl.computeControl@108 |
| [gym_pybullet_drones/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/envs/BaseAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/BaseAviary.py>) | 1149 | Environment/task interface | BaseAviary@18, BaseAviary.__init__@25, BaseAviary.reset@221, BaseAviary.step@260, BaseAviary.render@388, BaseAviary.close@417, BaseAviary.getPyBulletClient@426, BaseAviary.getDroneIds@439, BaseAviary._housekeeping@452, BaseAviary._updateAndStoreKinematicInformation@510, BaseAviary._startVideoRecording@524, BaseAviary._getDroneStateVector@542, BaseAviary._getDroneImages@566, BaseAviary._exportImage@621, BaseAviary._getAdjacencyMatrix@657, BaseAviary._physics@678, BaseAviary._groundEffect@714, BaseAviary._drag@753, BaseAviary._downwash@784, BaseAviary._dynamics@814, BaseAviary._integrateQ@878, BaseAviary._normalizedActionToRPM@895, BaseAviary._showDroneLocalAxes@917, BaseAviary._addObstacles@957, BaseAviary._parseURDFParameters@984, BaseAviary._actionSpace@1020, BaseAviary._observationSpace@1030, BaseAviary._computeObs@1040, BaseAviary._preprocessAction@1050, BaseAviary._computeReward@1067, BaseAviary._computeTerminated@1077, BaseAviary._computeTruncated@1087, BaseAviary._computeInfo@1097, BaseAviary._calculateNextStep@1107 |
| [gym_pybullet_drones/envs/BaseRLAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/BaseRLAviary.py>) | 347 | Environment/task interface | BaseRLAviary@11, BaseRLAviary.__init__@16, BaseRLAviary._addObstacles@99, BaseRLAviary._actionSpace@132, BaseRLAviary._preprocessAction@159, BaseRLAviary._observationSpace@241, BaseRLAviary._computeObs@298 |
| [gym_pybullet_drones/envs/BetaAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/BetaAviary.py>) | 333 | Environment/task interface | BetaAviary@19, BetaAviary.__init__@24, BetaAviary.step@117, BetaAviary.ctbr2beta@182, BetaAviary._actionSpace@198, BetaAviary._observationSpace@214, BetaAviary._computeObs@230, BetaAviary._preprocessAction@245, BetaAviary._computeReward@277, BetaAviary._computeTerminated@292, BetaAviary._computeTruncated@307, BetaAviary._computeInfo@322 |
| [gym_pybullet_drones/envs/CtrlAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/CtrlAviary.py>) | 204 | Environment/task interface | CtrlAviary@7, CtrlAviary.__init__@12, CtrlAviary._actionSpace@78, CtrlAviary._observationSpace@94, CtrlAviary._computeObs@110, CtrlAviary._preprocessAction@125, CtrlAviary._computeReward@148, CtrlAviary._computeTerminated@163, CtrlAviary._computeTruncated@178, CtrlAviary._computeInfo@193 |
| [gym_pybullet_drones/envs/HoverAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/HoverAviary.py>) | 132 | Environment/task interface | HoverAviary@6, HoverAviary.__init__@11, HoverAviary._computeReward@68, HoverAviary._computeTerminated@83, HoverAviary._computeTruncated@100, HoverAviary._computeInfo@121 |
| [gym_pybullet_drones/envs/MultiHoverAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/MultiHoverAviary.py>) | 145 | Environment/task interface | MultiHoverAviary@6, MultiHoverAviary.__init__@11, MultiHoverAviary._computeReward@75, MultiHoverAviary._computeTerminated@92, MultiHoverAviary._computeTruncated@112, MultiHoverAviary._computeInfo@134 |
| [gym_pybullet_drones/envs/VelocityAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/VelocityAviary.py>) | 232 | Environment/task interface | VelocityAviary@9, VelocityAviary.__init__@14, VelocityAviary._actionSpace@86, VelocityAviary._observationSpace@102, VelocityAviary._computeObs@118, VelocityAviary._preprocessAction@133, VelocityAviary._computeReward@176, VelocityAviary._computeTerminated@191, VelocityAviary._computeTruncated@206, VelocityAviary._computeInfo@221 |
| [gym_pybullet_drones/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/__init__.py>) | 5 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/examples/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/__init__.py>) | 0 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/examples/beta.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/beta.py>) | 182 | Ví dụ/demo, không mặc định tham gia run nhóm | run@53 |
| [gym_pybullet_drones/examples/debug.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/debug.py>) | 105 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/examples/downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/downwash.py>) | 136 | Ví dụ/demo, không mặc định tham gia run nhóm | run@33 |
| [gym_pybullet_drones/examples/learn.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/learn.py>) | 207 | Ví dụ/demo, không mặc định tham gia run nhóm | run@47 |
| [gym_pybullet_drones/examples/mrac.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/mrac.py>) | 115 | Ví dụ/demo, không mặc định tham gia run nhóm | run@28 |
| [gym_pybullet_drones/examples/pettingzoo_multiagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/pettingzoo_multiagent.py>) | 250 | Ví dụ/demo, không mặc định tham gia run nhóm | SharedPolicyVecEnv@54, SharedPolicyVecEnv.__init__@63, SharedPolicyVecEnv._stack@78, SharedPolicyVecEnv.reset@82, SharedPolicyVecEnv.step_async@87, SharedPolicyVecEnv.step_wait@90, SharedPolicyVecEnv.close@104, SharedPolicyVecEnv.seed@107, SharedPolicyVecEnv.get_attr@111, SharedPolicyVecEnv.set_attr@114, SharedPolicyVecEnv.env_method@117, SharedPolicyVecEnv.env_is_wrapped@120, make_env@125, run@133 |
| [gym_pybullet_drones/examples/pid.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/pid.py>) | 198 | Ví dụ/demo, không mặc định tham gia run nhóm | run@49 |
| [gym_pybullet_drones/examples/pid_velocity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/pid_velocity.py>) | 173 | Ví dụ/demo, không mặc định tham gia run nhóm | run@47 |
| [gym_pybullet_drones/examples/play.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/play.py>) | 84 | Ví dụ/demo, không mặc định tham gia run nhóm | play@20 |
| [gym_pybullet_drones/utils/Logger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/Logger.py>) | 379 | Tiện ích dữ liệu/metric/plot/geometry | Logger@9, Logger.__init__@19, Logger.log@83, Logger.save@123, Logger.save_as_csv@131, Logger.plot@205 |
| [gym_pybullet_drones/utils/PettingZooWrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/PettingZooWrapper.py>) | 188 | Tiện ích dữ liệu/metric/plot/geometry | PettingZooWrapper@31, PettingZooWrapper.__init__@53, PettingZooWrapper._agentSpace@89, PettingZooWrapper.observation_space@95, PettingZooWrapper.action_space@98, PettingZooWrapper._splitObs@103, PettingZooWrapper._perAgent@114, PettingZooWrapper.reset@127, PettingZooWrapper.step@139, PettingZooWrapper.state@174, PettingZooWrapper.render@184, PettingZooWrapper.close@187 |
| [gym_pybullet_drones/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/utils/enums.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/enums.py>) | 50 | Tiện ích dữ liệu/metric/plot/geometry | DroneModel@3, Physics@13, ImageType@25, ActionType@35, ObservationType@45 |
| [gym_pybullet_drones/utils/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/utils.py>) | 54 | Tiện ích dữ liệu/metric/plot/geometry | sync@10, str2bool@33 |
| [tests/test_build.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_build.py>) | 6 | Kiểm thử/evaluation theo workflow của repo | test_imports@1 |
| [tests/test_examples.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_examples.py>) | 23 | Kiểm thử/evaluation theo workflow của repo | test_pid@1, test_pid_velocity@5, test_downwash@9, test_learn@13, test_pettingzoo_multiagent@17, test_pid_record@21 |
| [tests/test_pettingzoo.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_pettingzoo.py>) | 40 | Kiểm thử/evaluation theo workflow của repo | test_parallel_api@10, test_matches_underlying_aviary@15, test_actions_reach_the_right_drone@31 |
| [tests/test_vision_attr.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_vision_attr.py>) | 21 | Kiểm thử/evaluation theo workflow của repo | test_vision_attributes@6, test_get_images_without_vision_raises@16 |

</details>

<details>
<summary>gym-pybullet-drones-paper2021: 49 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [setup.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/setup.py>) | 6 | Packaging/dependency config | (Không có class/function top-level; xem constants/import/script body) |
| [assignments/aer1216_fall2020_hw1_ctrl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw1_ctrl.py>) | 137 | Module/script; xem symbols và source để biết call path | HW1Control@19, HW1Control.__init__@24, HW1Control.reset@65, HW1Control.compute_control@71 |
| [assignments/aer1216_fall2020_hw1_sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw1_sim.py>) | 102 | Module/script; xem symbols và source để biết call path | (Không có class/function top-level; xem constants/import/script body) |
| [assignments/aer1216_fall2020_hw2_ctrl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw2_ctrl.py>) | 274 | Module/script; xem symbols và source để biết call path | HW2Control@23, HW2Control.__init__@28, HW2Control.reset@99, HW2Control.compute_control@105, HW2Control.pd_control@242 |
| [assignments/aer1216_fall2020_hw2_sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw2_sim.py>) | 159 | Module/script; xem symbols và source để biết call path | (Không có class/function top-level; xem constants/import/script body) |
| [examples/compare.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/compare.py>) | 118 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [examples/downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/downwash.py>) | 116 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [examples/fly.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/fly.py>) | 197 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [examples/groundeffect.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/groundeffect.py>) | 136 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [examples/learn.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/learn.py>) | 106 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [examples/velocity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/velocity.py>) | 151 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [experiments/learning/multiagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/multiagent.py>) | 306 | Module/script; xem symbols và source để biết call path | CustomTorchCentralizedCriticModel@67, CustomTorchCentralizedCriticModel.__init__@80, CustomTorchCentralizedCriticModel.forward@99, CustomTorchCentralizedCriticModel.value_function@103, FillInActions@108, FillInActions.on_postprocess_trajectory@109, central_critic_observer@122 |
| [experiments/learning/shared_constants.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/shared_constants.py>) | 2 | Module/script; xem symbols và source để biết call path | (Không có class/function top-level; xem constants/import/script body) |
| [experiments/learning/singleagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/singleagent.py>) | 256 | Module/script; xem symbols và source để biết call path | (Không có class/function top-level; xem constants/import/script body) |
| [experiments/learning/test_multiagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/test_multiagent.py>) | 339 | Kiểm thử/evaluation theo workflow của repo | CustomTorchCentralizedCriticModel@55, CustomTorchCentralizedCriticModel.__init__@68, CustomTorchCentralizedCriticModel.forward@87, CustomTorchCentralizedCriticModel.value_function@91, FillInActions@96, FillInActions.on_postprocess_trajectory@97, central_critic_observer@110 |
| [experiments/learning/test_singleagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/test_singleagent.py>) | 138 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [experiments/performance/script.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/performance/script.py>) | 147 | Module/script; xem symbols và source để biết call path | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/__init__.py>) | 62 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/control/BaseControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/BaseControl.py>) | 218 | Controller, mixer hoặc đổi cấp lệnh | BaseControl@11, BaseControl.__init__@21, BaseControl.reset@48, BaseControl.computeControlFromState@58, BaseControl.computeControl@100, BaseControl.setPIDCoefficients@141, BaseControl._getURDFParameter@184 |
| [gym_pybullet_drones/control/DSLPIDControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/DSLPIDControl.py>) | 274 | Controller, mixer hoặc đổi cấp lệnh | DSLPIDControl@9, DSLPIDControl.__init__@18, DSLPIDControl.reset@54, DSLPIDControl.computeControl@71, DSLPIDControl._dslPIDPositionControl@138, DSLPIDControl._dslPIDAttitudeControl@201, DSLPIDControl._one23DInterface@252 |
| [gym_pybullet_drones/control/SimplePIDControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/SimplePIDControl.py>) | 241 | Controller, mixer hoặc đổi cấp lệnh | SimplePIDControl@9, SimplePIDControl.__init__@18, SimplePIDControl.reset@56, SimplePIDControl.computeControl@71, SimplePIDControl._simplePIDPositionControl@136, SimplePIDControl._simplePIDAttitudeControl@190 |
| [gym_pybullet_drones/control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/envs/BaseAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/BaseAviary.py>) | 1095 | Environment/task interface | DroneModel@16, Physics@25, ImageType@37, BaseAviary@47, BaseAviary.__init__@54, BaseAviary.reset@250, BaseAviary.step@272, BaseAviary.render@386, BaseAviary.close@415, BaseAviary.getPyBulletClient@424, BaseAviary.getDroneIds@437, BaseAviary._housekeeping@450, BaseAviary._updateAndStoreKinematicInformation@503, BaseAviary._startVideoRecording@517, BaseAviary._getDroneStateVector@536, BaseAviary._getDroneImages@560, BaseAviary._exportImage@616, BaseAviary._getAdjacencyMatrix@653, BaseAviary._physics@674, BaseAviary._groundEffect@708, BaseAviary._drag@749, BaseAviary._downwash@780, BaseAviary._dynamics@810, BaseAviary._normalizedActionToRPM@872, BaseAviary._saveLastAction@894, BaseAviary._showDroneLocalAxes@919, BaseAviary._addObstacles@959, BaseAviary._parseURDFParameters@986, BaseAviary._actionSpace@1022, BaseAviary._observationSpace@1032, BaseAviary._computeObs@1042, BaseAviary._preprocessAction@1052, BaseAviary._computeReward@1069, BaseAviary._computeDone@1079, BaseAviary._computeInfo@1089 |
| [gym_pybullet_drones/envs/CtrlAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/CtrlAviary.py>) | 198 | Environment/task interface | CtrlAviary@6, CtrlAviary.__init__@11, CtrlAviary._actionSpace@71, CtrlAviary._observationSpace@91, CtrlAviary._computeObs@113, CtrlAviary._preprocessAction@131, CtrlAviary._computeReward@157, CtrlAviary._computeDone@172, CtrlAviary._computeInfo@187 |
| [gym_pybullet_drones/envs/DynAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/DynAviary.py>) | 216 | Environment/task interface | DynAviary@7, DynAviary.__init__@12, DynAviary._actionSpace@77, DynAviary._observationSpace@97, DynAviary._computeObs@119, DynAviary._preprocessAction@137, DynAviary._computeReward@175, DynAviary._computeDone@190, DynAviary._computeInfo@205 |
| [gym_pybullet_drones/envs/VelocityAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/VelocityAviary.py>) | 226 | Environment/task interface | VelocityAviary@9, VelocityAviary.__init__@14, VelocityAviary._actionSpace@82, VelocityAviary._observationSpace@102, VelocityAviary._computeObs@124, VelocityAviary._preprocessAction@142, VelocityAviary._computeReward@185, VelocityAviary._computeDone@200, VelocityAviary._computeInfo@215 |
| [gym_pybullet_drones/envs/VisionAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/VisionAviary.py>) | 239 | Environment/task interface | VisionAviary@7, VisionAviary.__init__@12, VisionAviary._actionSpace@77, VisionAviary._observationSpace@97, VisionAviary._computeObs@136, VisionAviary._preprocessAction@172, VisionAviary._computeReward@198, VisionAviary._computeDone@213, VisionAviary._computeInfo@228 |
| [gym_pybullet_drones/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/__init__.py>) | 4 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/envs/multi_agent_rl/BaseMultiagentAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/BaseMultiagentAviary.py>) | 359 | Environment/task interface | BaseMultiagentAviary@13, BaseMultiagentAviary.__init__@18, BaseMultiagentAviary._addObstacles@108, BaseMultiagentAviary._actionSpace@141, BaseMultiagentAviary._preprocessAction@167, BaseMultiagentAviary._observationSpace@271, BaseMultiagentAviary._computeObs@305, BaseMultiagentAviary._clipAndNormalizeState@346 |
| [gym_pybullet_drones/envs/multi_agent_rl/FlockAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/FlockAviary.py>) | 254 | Environment/task interface | FlockAviary@12, FlockAviary.__init__@17, FlockAviary._computeReward@78, FlockAviary._computeDone@138, FlockAviary._computeInfo@155, FlockAviary._clipAndNormalizeState@170, FlockAviary._clipAndNormalizeStateWarning@232 |
| [gym_pybullet_drones/envs/multi_agent_rl/LeaderFollowerAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/LeaderFollowerAviary.py>) | 213 | Environment/task interface | LeaderFollowerAviary@12, LeaderFollowerAviary.__init__@17, LeaderFollowerAviary._computeReward@78, LeaderFollowerAviary._computeDone@97, LeaderFollowerAviary._computeInfo@114, LeaderFollowerAviary._clipAndNormalizeState@129, LeaderFollowerAviary._clipAndNormalizeStateWarning@191 |
| [gym_pybullet_drones/envs/multi_agent_rl/MeetupAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/MeetupAviary.py>) | 213 | Environment/task interface | MeetupAviary@12, MeetupAviary.__init__@17, MeetupAviary._computeReward@78, MeetupAviary._computeDone@97, MeetupAviary._computeInfo@114, MeetupAviary._clipAndNormalizeState@129, MeetupAviary._clipAndNormalizeStateWarning@191 |
| [gym_pybullet_drones/envs/multi_agent_rl/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/__init__.py>) | 4 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/envs/single_agent_rl/BaseSingleAgentAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/BaseSingleAgentAviary.py>) | 381 | Environment/task interface | ActionType@14, ObservationType@27, BaseSingleAgentAviary@34, BaseSingleAgentAviary.__init__@39, BaseSingleAgentAviary._addObstacles@134, BaseSingleAgentAviary._actionSpace@167, BaseSingleAgentAviary._preprocessAction@194, BaseSingleAgentAviary._observationSpace@298, BaseSingleAgentAviary._computeObs@332, BaseSingleAgentAviary._clipAndNormalizeState@368 |
| [gym_pybullet_drones/envs/single_agent_rl/FlyThruGateAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/FlyThruGateAviary.py>) | 225 | Environment/task interface | FlyThruGateAviary@10, FlyThruGateAviary.__init__@15, FlyThruGateAviary._addObstacles@69, FlyThruGateAviary._computeReward@95, FlyThruGateAviary._computeDone@110, FlyThruGateAviary._computeInfo@126, FlyThruGateAviary._clipAndNormalizeState@141, FlyThruGateAviary._clipAndNormalizeStateWarning@203 |
| [gym_pybullet_drones/envs/single_agent_rl/HoverAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/HoverAviary.py>) | 195 | Environment/task interface | HoverAviary@7, HoverAviary.__init__@12, HoverAviary._computeReward@66, HoverAviary._computeDone@80, HoverAviary._computeInfo@96, HoverAviary._clipAndNormalizeState@111, HoverAviary._clipAndNormalizeStateWarning@173 |
| [gym_pybullet_drones/envs/single_agent_rl/TakeoffAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/TakeoffAviary.py>) | 198 | Environment/task interface | TakeoffAviary@7, TakeoffAviary.__init__@12, TakeoffAviary._computeReward@66, TakeoffAviary._computeDone@83, TakeoffAviary._computeInfo@99, TakeoffAviary._clipAndNormalizeState@114, TakeoffAviary._clipAndNormalizeStateWarning@176 |
| [gym_pybullet_drones/envs/single_agent_rl/TuneAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/TuneAviary.py>) | 232 | Environment/task interface | TuneAviary@7, TuneAviary.__init__@12, TuneAviary._trajectoryTrackingRPMs@76, TuneAviary._computeReward@102, TuneAviary._computeDone@117, TuneAviary._computeInfo@133, TuneAviary._clipAndNormalizeState@148, TuneAviary._clipAndNormalizeStateWarning@210 |
| [gym_pybullet_drones/envs/single_agent_rl/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/__init__.py>) | 5 | Environment/task interface | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/utils/Logger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils/Logger.py>) | 368 | Tiện ích dữ liệu/metric/plot/geometry | Logger@10, Logger.__init__@20, Logger.log@74, Logger.save@113, Logger.save_as_csv@123, Logger.plot@197 |
| [gym_pybullet_drones/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [gym_pybullet_drones/utils/utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils/utils.py>) | 133 | Tiện ích dữ liệu/metric/plot/geometry | sync@10, str2bool@33, nnlsRPM@58 |
| [ros2/src/ros2_gym_pybullet_drones/setup.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/setup.py>) | 27 | Packaging/dependency config | (Không có class/function top-level; xem constants/import/script body) |
| [ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/aviary_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/aviary_wrapper.py>) | 77 | Module/script; xem symbols và source để biết call path | AviaryWrapper@14, AviaryWrapper.__init__@17, AviaryWrapper.step_callback@48, AviaryWrapper.get_action_callback@64, main@71 |
| [ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/random_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/random_control.py>) | 64 | Module/script; xem symbols và source để biết call path | RandomControl@14, RandomControl.__init__@17, RandomControl.action_callback@35, RandomControl.get_obs_callback@46, main@58 |
| [ros2/src/ros2_gym_pybullet_drones/test/test_copyright.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test/test_copyright.py>) | 23 | Kiểm thử/evaluation theo workflow của repo | test_copyright@21 |
| [ros2/src/ros2_gym_pybullet_drones/test/test_flake8.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test/test_flake8.py>) | 25 | Kiểm thử/evaluation theo workflow của repo | test_flake8@21 |
| [ros2/src/ros2_gym_pybullet_drones/test/test_pep257.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test/test_pep257.py>) | 23 | Kiểm thử/evaluation theo workflow của repo | test_pep257@21 |

</details>

<details>
<summary>nanobench-iros2026: 43 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [benchmarks/task1_sysid/dataset/dataset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/dataset/dataset.py>) | 248 | Module/script; xem symbols và source để biết call path | quat_xyzw_to_wxyz@14, quat_wxyz_to_xyzw@18, quat_to_so3_log@25, QuadDataset@38, QuadDataset.__init__@39, QuadDataset.__len__@91, QuadDataset.__getitem__@94, combine_concat_dataset@97 |
| [benchmarks/task1_sysid/models/models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/models/models.py>) | 433 | Model definitions hoặc fitted model artifacts | quat_xyzw_to_wxyz@11, quat_wxyz_to_xyzw@15, BaseQuadModel@23, BaseQuadModel.__init__@24, BaseQuadModel.one_step@28, BaseQuadModel.forward@32, PhysQuadModel@55, PhysQuadModel.__init__@61, PhysQuadModel.motor_to_phys@79, PhysQuadModel.one_step@89, PhysQuadModel._step_from_phys@119, PhysQuadModel.quat_to_so3_log@209, PhysQuadModel.so3_log_to_quat@220, PhysQuadModel.quat_rotate@230, PhysQuadModel.quat_derivative@237, ResidualQuadModel@247, ResidualQuadModel.__init__@248, ResidualQuadModel.one_step@263, PhysResQuadModel@271, PhysResQuadModel.__init__@272, PhysResQuadModel.x_denorm@295, PhysResQuadModel.x_normed@298, PhysResQuadModel.u_denorm@301, PhysResQuadModel.one_step@304, QuadLSTM@331, QuadLSTM.__init__@332, QuadLSTM.forward@376, main@406 |
| [benchmarks/task1_sysid/results/model_comparison.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/results/model_comparison.py>) | 205 | Module/script; xem symbols và source để biết call path | add_rotation_columns@82 |
| [benchmarks/task1_sysid/test/test_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_lstm.py>) | 254 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/test/test_naive.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_naive.py>) | 102 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/test/test_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_phys+res.py>) | 192 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/test/test_physics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_physics.py>) | 129 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/test/test_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_residual.py>) | 262 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/train/losses.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/losses.py>) | 241 | Huấn luyện model theo workflow upstream | QuadStateMSELoss@7, QuadStateMSELoss.__init__@8, QuadStateMSELoss.forward@12, ScaledMSELoss@20, ScaledMSELoss.__init__@21, ScaledMSELoss.forward@26, WeightedMSELoss@33, WeightedMSELoss.__init__@44, WeightedMSELoss.forward@48, clamp_rotvec@71, so3_exp@81, so3_log@111, WeightedGeodesicLoss@153, WeightedGeodesicLoss.__init__@164, WeightedGeodesicLoss.forward@172 |
| [benchmarks/task1_sysid/train/train_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/train_lstm.py>) | 183 | Huấn luyện model theo workflow upstream | load_split@72 |
| [benchmarks/task1_sysid/train/train_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/train_phys+res.py>) | 213 | Huấn luyện model theo workflow upstream | load_split@76 |
| [benchmarks/task1_sysid/train/train_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/train_residual.py>) | 205 | Huấn luyện model theo workflow upstream | load_split@71 |
| [benchmarks/task1_sysid/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/utils/export_models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/export_models.py>) | 115 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task1_sysid/utils/latex_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/latex_utils.py>) | 105 | Tiện ích dữ liệu/metric/plot/geometry | bold_best@7, italic_bold_best@21, print_latex_table_results@34 |
| [benchmarks/task1_sysid/utils/metrics_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/metrics_utils.py>) | 89 | Tiện ích dữ liệu/metric/plot/geometry | quat_conj@4, quat_mul@8, quat_geodesic_error@20, compute_errors@28, compute_simerr@84 |
| [benchmarks/task1_sysid/utils/plot_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/plot_utils.py>) | 691 | Tiện ích dữ liệu/metric/plot/geometry | setup_matplotlib@6, plot_reference_trajectory@27, animate_trajectory@67, animate_sim_vs_real@171, plot_positions@287, plot_velocities@304, plot_angular_rates@321, plot_position_errors@338, plot_euler_angles@351, plot_3d_traj@374, plot_multistate_predictions@387, plot_multistate_boxplots@494, plot_metrics@614 |
| [benchmarks/task1_sysid/utils/quat_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/quat_utils.py>) | 119 | Tiện ích dữ liệu/metric/plot/geometry | quat_to_euler@12, quat_to_euler_torch@45, quat_xyzw_to_wxyz@78, quat_wxyz_to_xyzw@82, quat_to_so3_log@86, so3_log_to_quat@92, so3_log_to_quat_np@98, quat_to_euler_np@109 |
| [benchmarks/task1_sysid/utils/topic_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/topic_utils.py>) | 435 | Tiện ích dữ liệu/metric/plot/geometry | extract_cols@9, extract_position@20, extract_orientation@24, extract_pose@37, extract_lin_vel@44, extract_ang_vel@48, extract_twist@52, extract_odom@59, extract_lin_accel@66, extract_motors@70, extract_motor_thrusts@78, extract_motor_erpm@84, extract_motors@91, extract_controls@98, extract_supervisor_info@104, extract_status@118, extract_metadata@125, retime_wifi_topics@129, estimate_clock_delays@180, apply_clock_delays@288, get_flight_window@322, crop_topics_to_flight@353, merge_topics@382 |
| [benchmarks/task2_control/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/__init__.py>) | 2 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task2_control/benchmark_classical_vs_learned.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/benchmark_classical_vs_learned.py>) | 893 | Module/script; xem symbols và source để biết call path | _file_hash@123, discover_runs@132, _detect_trajectory_phase@153, load_trajectory_data@169, compute_tracking_metrics@175, load_baseline_trefoil@232, load_baseline_main@242, _ms@252, _bold_best@256, build_combined_table@268, build_speed_summary@317, _latex_combined@341, _latex_speed@402, _save@442, plot_main_comparison_bar@450, plot_multi_metric_bar@481, plot_speed_analysis@510, plot_tracking_xyz@544, plot_error_timeseries@572, plot_3d_trajectory@596, plot_boxplot@630, plot_per_axis_rmse@672, parse_args@713, main@727 |
| [benchmarks/task2_control/plot_from_saved_csv.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/plot_from_saved_csv.py>) | 245 | Module/script; xem symbols và source để biết call path | _parse_args@41, _apply_time_window@84, load_open_loop@92, load_closed_loop_xyz@120, _load_pid_mell_overlays@149, main@190 |
| [benchmarks/task2_control/run_task2.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/run_task2.py>) | 514 | Module/script; xem symbols và source để biết call path | _set_seeds@76, Task2Config@83, _print_config@90, _load_obs_actions_for_file@96, _trajectory_type_for_run@140, main@161 |
| [benchmarks/task2_control/baselines/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/__init__.py>) | 2 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task2_control/baselines/bc_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/bc_lstm.py>) | 243 | Module/script; xem symbols và source để biết call path | BCLSTMConfig@17, LSTMController@30, LSTMController.__init__@38, LSTMController.forward@61, SlidingWindowDataset@66, SlidingWindowDataset.__init__@69, SlidingWindowDataset.__len__@84, SlidingWindowDataset.__getitem__@87, _set_seeds@95, _count_params@101, train_bc_lstm@105, BCLSTMController@202, BCLSTMController.__init__@205, BCLSTMController.predict@213, save_checkpoint@229, load_checkpoint@238 |
| [benchmarks/task2_control/baselines/bc_mlp.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/bc_mlp.py>) | 97 | Module/script; xem symbols và source để biết call path | BCMLPConfig@14, train_bc_mlp@21, BCMLPController@61, BCMLPController.__init__@64, BCMLPController.predict@70, save_policy@80, load_policy@86 |
| [benchmarks/task2_control/baselines/mppi_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/mppi_controller.py>) | 197 | Module/script; xem symbols và source để biết call path | MPPIConfig@22, _ensure_mppi_available@30, make_running_cost_from_reference@38, make_running_cost_from_state_setpoint@72, make_running_cost_with_bc_prior@109, MPPIController@158, MPPIController.__init__@161, MPPIController.predict@190 |
| [benchmarks/task2_control/data/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/data/__init__.py>) | 2 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task2_control/data/loader.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/data/loader.py>) | 256 | Module/script; xem symbols và source để biết call path | SplitMetadata@69, _ensure_imitation_available@76, discover_aligned_csvs@84, split_by_file@105, save_split_metadata@127, _reconstruct_att_qw@134, _load_one@150, load_transitions@190 |
| [benchmarks/task2_control/debug/sanity_check_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/debug/sanity_check_dynamics.py>) | 179 | Module/script; xem symbols và source để biết call path | load_obs_actions@62, pos_err_m@82, main@86 |
| [benchmarks/task2_control/dynamics/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/dynamics/__init__.py>) | 2 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task2_control/dynamics/learned_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/dynamics/learned_dynamics.py>) | 175 | Mô hình dynamics hoặc nhận dạng/parameters liên quan | DynamicsMLPConfig@21, MLPDynamics@32, MLPDynamics.__init__@35, MLPDynamics.forward@46, _set_seeds@51, train_dynamics_mlp@57, save_dynamics@161, load_dynamics@168 |
| [benchmarks/task2_control/evaluation/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation/__init__.py>) | 2 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task2_control/evaluation/metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation/metrics.py>) | 127 | Module/script; xem symbols và source để biết call path | BatteryBin@12, BatteryBin.mask@17, rmse@29, pos_errors@34, yaw_from_quat_wxyz@39, wrap_deg@49, compute_metrics@54 |
| [benchmarks/task2_control/evaluation/rollout.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation/rollout.py>) | 145 | Module/script; xem symbols và source để biết call path | ControllerInterface@19, ControllerInterface.predict@22, RolloutResult@27, clip_state_to_physical_bounds@37, rollout_controller@57 |
| [benchmarks/task2_control/visualization/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/visualization/__init__.py>) | 2 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/task2_control/visualization/plots.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/visualization/plots.py>) | 282 | Module/script; xem symbols và source để biết call path | _out_dirs@27, save_pdf_png@35, plot_training_curves@42, plot_open_loop_motor_predictions@64, plot_closed_loop_xyz@93, plot_rmse_vs_battery@130, plot_rmse_vs_trajectory_type@156, plot_3d_trajectory@183, save_rep_trajectory_plot_data@216, save_tables_latex_csv@264 |
| [benchmarks/task3_stateEst/run_task3_trefoil.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/run_task3_trefoil.py>) | 653 | Module/script; xem symbols và source để biết call path | _load_trajectory_from_csv@72, load_trefoil_trajectories@118, _parse_speed@138, evaluate_single@151, group_results@219, group_by_speed@231, _interp_to_common_time@242, plot_ate_comparison@261, _y_fmt_k@288, plot_error_timeseries@301, plot_error_2x2_with_overlay@332, plot_velocity_error_comparison@398, plot_trajectory_overlay_grid@423, plot_per_axis_error@457, build_trefoil_table@502, save_trefoil_table@534, run@577 |
| [benchmarks/utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [benchmarks/utils/data_loader.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/data_loader.py>) | 241 | Tiện ích dữ liệu/metric/plot/geometry | TrajectoryData@39, TrajectoryData.flight_mask@55, TrajectoryData.flight_df@60, TrajectoryData.__repr__@64, _load_metadata@70, _reconstruct_att_qw@80, _load_aligned_csv@94, _parse_traj_id@114, load_trajectory@119, discover_datasets@178, get_best_trajectory@230 |
| [benchmarks/utils/metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/metrics.py>) | 312 | Tiện ích dữ liệu/metric/plot/geometry | rmse@16, mae@26, r2_score@36, voltage_bin_label@61, bin_by_voltage@69, umeyama_align@89, compute_ate@139, _cumulative_path_length@180, compute_rte@187, sliding_window_metric@254, compute_windowed_ate@268, segment_stats@299 |
| [benchmarks/utils/plotting.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/plotting.py>) | 178 | Tiện ích dữ liệu/metric/plot/geometry | setup_plotting@73, save_fig@97, traj_color@112, dual_axis_timeseries@121, add_voltage_vlines@163 |
| [datasets/dataset/build_dataset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/build_dataset.py>) | 248 | Module/script; xem symbols và source để biết call path | quat_xyzw_to_wxyz@14, quat_wxyz_to_xyzw@18, quat_to_so3_log@25, QuadDataset@38, QuadDataset.__init__@39, QuadDataset.__len__@91, QuadDataset.__getitem__@94, combine_concat_dataset@97 |

</details>

<details>
<summary>nanodrone-sysid-benchmark: 36 Python files — mở danh mục</summary>

| File trong repo | Dòng | Chức năng theo vị trí | Symbols @ line |
|---|---|---|---|
| [dataset/dataset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/dataset/dataset.py>) | 248 | Module/script; xem symbols và source để biết call path | quat_xyzw_to_wxyz@14, quat_wxyz_to_xyzw@18, quat_to_so3_log@25, QuadDataset@38, QuadDataset.__init__@39, QuadDataset.__len__@91, QuadDataset.__getitem__@94, combine_concat_dataset@97 |
| [models/models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/models/models.py>) | 433 | Model definitions hoặc fitted model artifacts | quat_xyzw_to_wxyz@11, quat_wxyz_to_xyzw@15, BaseQuadModel@23, BaseQuadModel.__init__@24, BaseQuadModel.one_step@28, BaseQuadModel.forward@32, PhysQuadModel@55, PhysQuadModel.__init__@61, PhysQuadModel.motor_to_phys@79, PhysQuadModel.one_step@89, PhysQuadModel._step_from_phys@119, PhysQuadModel.quat_to_so3_log@209, PhysQuadModel.so3_log_to_quat@220, PhysQuadModel.quat_rotate@230, PhysQuadModel.quat_derivative@237, ResidualQuadModel@247, ResidualQuadModel.__init__@248, ResidualQuadModel.one_step@263, PhysResQuadModel@271, PhysResQuadModel.__init__@272, PhysResQuadModel.x_denorm@295, PhysResQuadModel.x_normed@298, PhysResQuadModel.u_denorm@301, PhysResQuadModel.one_step@304, QuadLSTM@331, QuadLSTM.__init__@332, QuadLSTM.forward@376, main@406 |
| [nonlinear_benchmarks/nonlinear_benchmarks/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/__init__.py>) | 11 | Khởi tạo namespace hoặc re-export API | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/nonlinear_benchmarks/benchmarks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/benchmarks.py>) | 566 | Module/script; xem symbols và source để biết call path | EMPS@15, CED@54, Cascaded_Tanks@113, WienerHammerBenchMark@141, Silverbox@164, ParWH@260, F16@311, FineSteeringMirror@362, NanoDrone@429 |
| [nonlinear_benchmarks/nonlinear_benchmarks/error_metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/error_metrics.py>) | 192 | Module/script; xem symbols và source để biết call path | RMSE@6, NRMSE@41, R_squared@82, MAE@109, fit_index@141 |
| [nonlinear_benchmarks/nonlinear_benchmarks/nanodrone_error_metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/nanodrone_error_metrics.py>) | 99 | Module/script; xem symbols và source để biết call path | quat_geodesic_error@4, compute_errors@12, compute_simerr@67, print_results@74 |
| [nonlinear_benchmarks/nonlinear_benchmarks/nanodrone_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/nanodrone_utils.py>) | 114 | Module/script; xem symbols và source để biết call path | quat_conj@4, quat_mul@8, quat_geodesic_error@19, compute_errors@27, compute_simerr@82, print_results@89 |
| [nonlinear_benchmarks/nonlinear_benchmarks/not_splitted_benchmarks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/not_splitted_benchmarks.py>) | 128 | Module/script; xem symbols và source để biết call path | BoucWen@12, WienerHammerstein_Process_Noise@44, Industrial_robot@74 |
| [nonlinear_benchmarks/nonlinear_benchmarks/utilities.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/utilities.py>) | 287 | Module/script; xem symbols và source để biết call path | Input_output_data@14, Input_output_data.__init__@15, Input_output_data.__repr__@23, Input_output_data.__iter__@30, Input_output_data.__len__@34, Input_output_data.__getitem__@37, Input_output_data.atleast_2d@53, Input_output_data.split@60, atleast_2d_fun@64, always_return_tuples_of_datasets_fun@75, get_tmp_benchmark_directory@83, clear_cache@119, MyProgressBar@134, MyProgressBar.__init__@135, MyProgressBar.__call__@139, cashed_download@151, download_file_from_google_drive@242, get_confirm_token@257, save_response_content@264 |
| [nonlinear_benchmarks/submission_examples/CED.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/CED.py>) | 29 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/Cascaded_Tanks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/Cascaded_Tanks.py>) | 26 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/EMPS.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/EMPS.py>) | 27 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/F16.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/F16.py>) | 36 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/FineSteeringMirror.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/FineSteeringMirror.py>) | 47 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/NanoDrone.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/NanoDrone.py>) | 123 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/ParallelWH.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/ParallelWH.py>) | 35 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/WienerHammerBenchMark.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/WienerHammerBenchMark.py>) | 27 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/silverbox.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/silverbox.py>) | 35 | Ví dụ/demo, không mặc định tham gia run nhóm | (Không có class/function top-level; xem constants/import/script body) |
| [nonlinear_benchmarks/submission_examples/simple_model.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/simple_model.py>) | 10 | Ví dụ/demo, không mặc định tham gia run nhóm | train_model@5, apply_model@8 |
| [results/model_comparison.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/results/model_comparison.py>) | 205 | Module/script; xem symbols và source để biết call path | add_rotation_columns@82 |
| [test/test_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_lstm.py>) | 254 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [test/test_naive.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_naive.py>) | 102 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [test/test_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_phys+res.py>) | 192 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [test/test_physics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_physics.py>) | 129 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [test/test_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_residual.py>) | 262 | Kiểm thử/evaluation theo workflow của repo | (Không có class/function top-level; xem constants/import/script body) |
| [train/losses.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/losses.py>) | 241 | Huấn luyện model theo workflow upstream | QuadStateMSELoss@7, QuadStateMSELoss.__init__@8, QuadStateMSELoss.forward@12, ScaledMSELoss@20, ScaledMSELoss.__init__@21, ScaledMSELoss.forward@26, WeightedMSELoss@33, WeightedMSELoss.__init__@44, WeightedMSELoss.forward@48, clamp_rotvec@71, so3_exp@81, so3_log@111, WeightedGeodesicLoss@153, WeightedGeodesicLoss.__init__@164, WeightedGeodesicLoss.forward@172 |
| [train/train_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/train_lstm.py>) | 183 | Huấn luyện model theo workflow upstream | load_split@72 |
| [train/train_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/train_phys+res.py>) | 213 | Huấn luyện model theo workflow upstream | load_split@76 |
| [train/train_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/train_residual.py>) | 205 | Huấn luyện model theo workflow upstream | load_split@71 |
| [utils/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [utils/export_models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/export_models.py>) | 115 | Tiện ích dữ liệu/metric/plot/geometry | (Không có class/function top-level; xem constants/import/script body) |
| [utils/latex_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/latex_utils.py>) | 105 | Tiện ích dữ liệu/metric/plot/geometry | bold_best@7, italic_bold_best@21, print_latex_table_results@34 |
| [utils/metrics_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/metrics_utils.py>) | 89 | Tiện ích dữ liệu/metric/plot/geometry | quat_conj@4, quat_mul@8, quat_geodesic_error@20, compute_errors@28, compute_simerr@84 |
| [utils/plot_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/plot_utils.py>) | 692 | Tiện ích dữ liệu/metric/plot/geometry | setup_matplotlib@6, plot_reference_trajectory@27, animate_trajectory@67, animate_sim_vs_real@171, plot_positions@287, plot_velocities@304, plot_angular_rates@321, plot_position_errors@338, plot_euler_angles@351, plot_3d_traj@374, plot_multistate_predictions@387, plot_multistate_boxplots@495, plot_metrics@615 |
| [utils/quat_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/quat_utils.py>) | 119 | Tiện ích dữ liệu/metric/plot/geometry | quat_to_euler@12, quat_to_euler_torch@45, quat_xyzw_to_wxyz@78, quat_wxyz_to_xyzw@82, quat_to_so3_log@86, so3_log_to_quat@92, so3_log_to_quat_np@98, quat_to_euler_np@109 |
| [utils/topic_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/topic_utils.py>) | 435 | Tiện ích dữ liệu/metric/plot/geometry | extract_cols@9, extract_position@20, extract_orientation@24, extract_pose@37, extract_lin_vel@44, extract_ang_vel@48, extract_twist@52, extract_odom@59, extract_lin_accel@66, extract_motors@70, extract_motor_thrusts@78, extract_motor_erpm@84, extract_motors@91, extract_controls@98, extract_supervisor_info@104, extract_status@118, extract_metadata@125, retime_wifi_topics@129, estimate_clock_delays@180, apply_clock_delays@288, get_flight_window@322, crop_topics_to_flight@353, merge_topics@382 |

</details>


<a id="m20"></a>
## 20. Phụ lục: Python lịch sử, audit scripts và đối chiếu với v4

**82 file ngoài upstream/v4** =32v3+44source archives+4audit scripts+2analysis scripts. Giống bytes chỉ áp cho file đó, không chứng minh cả cây source/run version giống.

| File | Dòng | Vai trò | So với module v4 | Symbols |
|---|---|---|---|---|
| [analysis/mechanism-design-v1/build_mechanism_design.py](<D:/uav-drone-project/analysis/mechanism-design-v1/build_mechanism_design.py>) | 126 | Thiết kế/phân tích; không tự được env runtime đọc | Không phải module tương ứng trực tiếp của v4 | safe@18, describe_csv@27, longest_low_segment@35, main@58 |
| [analysis/mechanism-design-v1/render_mechanism_design.py](<D:/uav-drone-project/analysis/mechanism-design-v1/render_mechanism_design.py>) | 162 | Thiết kế/phân tích; không tự được env runtime đọc | Không phải module tương ứng trực tiếp của v4 | main@7 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/__init__.py>) | 18 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | make_adapter@5 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/base.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/base.py>) | 87 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | Adapter@21, Adapter.__init__@26, Adapter.reset@42, Adapter.step_rotor@46, Adapter.state@50, Adapter.step_rotor_n@52, Adapter.params@61, Adapter.default_phys_mods@64, Adapter.close@67, Adapter.dt@72, Adapter.describe@75, Adapter.run@79 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/cf.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/cf.py>) | 98 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | CfAdapter@27, CfAdapter.__init__@30, CfAdapter.params@56, CfAdapter.state@59, CfAdapter.reset@64, CfAdapter.step_rotor@76, CfAdapter.step_rotor_n@85, CfAdapter.close@94 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/mj.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/mj.py>) | 133 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | _import@37, _integrate_q_wxyz@47, MjAdapter@61, MjAdapter.__init__@64, MjAdapter.default_phys_mods@94, MjAdapter.params@98, MjAdapter.state@101, MjAdapter.reset@107, MjAdapter.step_rotor@122, MjAdapter.close@131 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/pyb.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/pyb.py>) | 107 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | _import@26, PybAdapter@36, PybAdapter.__init__@39, PybAdapter.default_phys_mods@60, PybAdapter._apply_body_mods@63, PybAdapter.params@74, PybAdapter.state@77, PybAdapter.reset@86, PybAdapter.step_rotor@98, PybAdapter.close@105 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/envs/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/envs/xsim_gym.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/envs/xsim_gym.py>) | 114 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | XSimEnv@33, XSimEnv.__init__@36, XSimEnv._obs@55, XSimEnv.sample_init@59, XSimEnv.reset@67, XSimEnv._rpm@77, XSimEnv.step@84, XSimEnv.close@108, describe_env@112 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/evaluate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/evaluate.py>) | 38 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | run_episode@14, evaluate@34 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/run_train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/run_train.py>) | 145 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | make_vec@28, latest_ckpt@44, main@49 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/xeval.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/xeval.py>) | 48 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | main@20 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/tests/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/tests/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/tests/g1.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/tests/g1.py>) | 263 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | row@27, hover_state@40, doublet@44, t_motor_signs@58, t_hover@77, t_freefall@90, t_free_rotation@106, t_dt_convergence@125, t_dyn_pair@146, t_reset_timing@161, t_mellinger_parity@186, available@200, run_g1@216 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/tests/parity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/tests/parity.py>) | 53 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | main@14 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/closed_loop.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/closed_loop.py>) | 48 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | cmd16@9, circle_ref@13, fly@21, lag_rmse@38 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/conventions.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/conventions.py>) | 94 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | expected_motor_signs@24, quat_wxyz_to_xyzw@29, quat_xyzw_to_wxyz@34, rotmat@39, quat_from_euler@49, omega_world_to_body@61, omega_body_to_world@65, tilt_deg@69, State@75, State.hover@85, State.copy@89, State.vec@93 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/params.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/params.py>) | 79 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | DroneParams@19, DroneParams.thrust@33, DroneParams.rpm_for_thrust@37, DroneParams.hover_rpm@44, DroneParams.thrust_max@48, DroneParams.from_dict@52, DroneParams.to_dict@58, cf2x_pybullet@63, cf2x_L250_crazyflow@73 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/policy_io.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/policy_io.py>) | 54 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | export_sb3@10, NumpyPolicy@28, NumpyPolicy.__init__@29, NumpyPolicy.normalize@38, NumpyPolicy.__call__@41, parity@48 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/mellinger.py>) | 211 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | load_gains@39, _euler2mat@53, _mat2euler@62, _yaw@66, pwm2force@71, force2pwm@75, state2attitude@79, _attitude2force_torque@101, attitude2force_torque@126, body_rate2force_torque@131, force_torque2rotor_vel@139, _pick@148, Mellinger@157, Mellinger.__init__@165, Mellinger.reset@183, Mellinger.state_cmd@191, Mellinger.att_to_rpm@197, Mellinger.rate_to_rpm@205 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/rate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/rate.py>) | 40 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | RateP@25, RateP.__init__@26, RateP.reset@33, RateP.rate_to_rpm@36 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/__init__.py>) | 18 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | make_adapter@5 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/base.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/base.py>) | 87 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | Adapter@21, Adapter.__init__@26, Adapter.reset@42, Adapter.step_rotor@46, Adapter.state@50, Adapter.step_rotor_n@52, Adapter.params@61, Adapter.default_phys_mods@64, Adapter.close@67, Adapter.dt@72, Adapter.describe@75, Adapter.run@79 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/cf.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/cf.py>) | 98 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | CfAdapter@27, CfAdapter.__init__@30, CfAdapter.params@56, CfAdapter.state@59, CfAdapter.reset@64, CfAdapter.step_rotor@76, CfAdapter.step_rotor_n@85, CfAdapter.close@94 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/mj.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/mj.py>) | 133 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | _import@37, _integrate_q_wxyz@47, MjAdapter@61, MjAdapter.__init__@64, MjAdapter.default_phys_mods@94, MjAdapter.params@98, MjAdapter.state@101, MjAdapter.reset@107, MjAdapter.step_rotor@122, MjAdapter.close@131 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/pyb.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/pyb.py>) | 107 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | _import@26, PybAdapter@36, PybAdapter.__init__@39, PybAdapter.default_phys_mods@60, PybAdapter._apply_body_mods@63, PybAdapter.params@74, PybAdapter.state@77, PybAdapter.reset@86, PybAdapter.step_rotor@98, PybAdapter.close@105 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs/xsim_gym.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs/xsim_gym.py>) | 115 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | XSimEnv@34, XSimEnv.__init__@37, XSimEnv._obs@56, XSimEnv.sample_init@60, XSimEnv.reset@68, XSimEnv._rpm@78, XSimEnv.step@85, XSimEnv.close@109, describe_env@113 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/evaluate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/evaluate.py>) | 38 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | run_episode@14, evaluate@34 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/run_train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/run_train.py>) | 145 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | make_vec@28, latest_ckpt@44, main@49 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/xeval.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/xeval.py>) | 53 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | main@20 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/g1.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/g1.py>) | 263 | Snapshot lịch sử đã giải nén; không phải source v4 | Khác bytes v4; đọc diff, không thay lẫn | row@27, hover_state@40, doublet@44, t_motor_signs@58, t_hover@77, t_freefall@90, t_free_rotation@106, t_dt_convergence@125, t_dyn_pair@146, t_reset_timing@161, t_mellinger_parity@186, available@200, run_g1@216 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/parity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/parity.py>) | 53 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | main@14 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/closed_loop.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/closed_loop.py>) | 48 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | cmd16@9, circle_ref@13, fly@21, lag_rmse@38 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/conventions.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/conventions.py>) | 94 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | expected_motor_signs@24, quat_wxyz_to_xyzw@29, quat_xyzw_to_wxyz@34, rotmat@39, quat_from_euler@49, omega_world_to_body@61, omega_body_to_world@65, tilt_deg@69, State@75, State.hover@85, State.copy@89, State.vec@93 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/params.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/params.py>) | 80 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | DroneParams@19, DroneParams.thrust@34, DroneParams.rpm_for_thrust@38, DroneParams.hover_rpm@45, DroneParams.thrust_max@49, DroneParams.from_dict@53, DroneParams.to_dict@59, cf2x_pybullet@64, cf2x_L250_crazyflow@74 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/policy_io.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/policy_io.py>) | 54 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | export_sb3@10, NumpyPolicy@28, NumpyPolicy.__init__@29, NumpyPolicy.normalize@38, NumpyPolicy.__call__@41, parity@48 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/mellinger.py>) | 213 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | load_gains@39, _euler2mat@53, _mat2euler@62, _yaw@66, pwm2force@71, force2pwm@75, state2attitude@79, _attitude2force_torque@101, attitude2force_torque@126, body_rate2force_torque@131, force_torque2rotor_vel@139, _pick@148, Mellinger@157, Mellinger.__init__@165, Mellinger.reset@185, Mellinger.state_cmd@193, Mellinger.att_to_rpm@199, Mellinger.rate_to_rpm@207 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/rate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/rate.py>) | 45 | Snapshot lịch sử đã giải nén; không phải source v4 | Giống bytes v4 | RateP@28, RateP.__init__@29, RateP.reset@38, RateP.rate_to_rpm@41 |
| [drone-paper-audit-2026-11-22/audit-results/build_audit_report.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/build_audit_report.py>) | 119 | Bằng chứng hoặc script kiểm độc lập | Không phải module tương ứng trực tiếp của v4 | table@21, code@23 |
| [drone-paper-audit-2026-11-22/audit-results/build_benchmark_scorecard.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/build_benchmark_scorecard.py>) | 85 | Bằng chứng hoặc script kiểm độc lập | Không phải module tương ứng trực tiếp của v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-paper-audit-2026-11-22/audit-results/independent_audit.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/independent_audit.py>) | 304 | Bằng chứng hoặc script kiểm độc lập | Không phải module tương ứng trực tiếp của v4 | read_torch_state_dict@34, save@64, static@76, idsia@163, nanobench@199, runtime@227, lag_diagnostic@256, main@295 |
| [drone-paper-audit-2026-11-22/audit-results/recheck_zip.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/recheck_zip.py>) | 160 | Bằng chứng hoặc script kiểm độc lập | Không phải module tương ứng trực tiếp của v4 | content@19, policy_class@24, inventory@30, numpy_only@63, load_sb3@85, main@144 |
| [drone-xsim-v3/adapters/__init__.py](<D:/uav-drone-project/drone-xsim-v3/adapters/__init__.py>) | 18 | Khởi tạo namespace hoặc re-export API | Giống bytes v4 | make_adapter@5 |
| [drone-xsim-v3/adapters/base.py](<D:/uav-drone-project/drone-xsim-v3/adapters/base.py>) | 87 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | Adapter@21, Adapter.__init__@26, Adapter.reset@42, Adapter.step_rotor@46, Adapter.state@50, Adapter.step_rotor_n@52, Adapter.params@61, Adapter.default_phys_mods@64, Adapter.close@67, Adapter.dt@72, Adapter.describe@75, Adapter.run@79 |
| [drone-xsim-v3/adapters/cf.py](<D:/uav-drone-project/drone-xsim-v3/adapters/cf.py>) | 98 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | CfAdapter@27, CfAdapter.__init__@30, CfAdapter.params@56, CfAdapter.state@59, CfAdapter.reset@64, CfAdapter.step_rotor@76, CfAdapter.step_rotor_n@85, CfAdapter.close@94 |
| [drone-xsim-v3/adapters/mj.py](<D:/uav-drone-project/drone-xsim-v3/adapters/mj.py>) | 133 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | _import@37, _integrate_q_wxyz@47, MjAdapter@61, MjAdapter.__init__@64, MjAdapter.default_phys_mods@94, MjAdapter.params@98, MjAdapter.state@101, MjAdapter.reset@107, MjAdapter.step_rotor@122, MjAdapter.close@131 |
| [drone-xsim-v3/adapters/pyb.py](<D:/uav-drone-project/drone-xsim-v3/adapters/pyb.py>) | 107 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | _import@26, PybAdapter@36, PybAdapter.__init__@39, PybAdapter.default_phys_mods@60, PybAdapter._apply_body_mods@63, PybAdapter.params@74, PybAdapter.state@77, PybAdapter.reset@86, PybAdapter.step_rotor@98, PybAdapter.close@105 |
| [drone-xsim-v3/envs/__init__.py](<D:/uav-drone-project/drone-xsim-v3/envs/__init__.py>) | 0 | Environment/task interface | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-xsim-v3/envs/xsim_gym.py](<D:/uav-drone-project/drone-xsim-v3/envs/xsim_gym.py>) | 125 | Environment/task interface | Giống bytes v4 | XSimEnv@34, XSimEnv.__init__@37, XSimEnv._obs@59, XSimEnv.sample_init@63, XSimEnv.reset@71, XSimEnv._rpm@81, XSimEnv.step@88, XSimEnv.close@112, describe_env@116 |
| [drone-xsim-v3/experiments/__init__.py](<D:/uav-drone-project/drone-xsim-v3/experiments/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-xsim-v3/experiments/evaluate.py](<D:/uav-drone-project/drone-xsim-v3/experiments/evaluate.py>) | 78 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | env_timing@24, episode_metrics@30, run_episode@50, aggregate@64, evaluate@76 |
| [drone-xsim-v3/experiments/run_train.py](<D:/uav-drone-project/drone-xsim-v3/experiments/run_train.py>) | 154 | Module/script; xem symbols và source để biết call path | Khác bytes v4; đọc diff, không thay lẫn | make_vec@29, latest_ckpt@45, main@50 |
| [drone-xsim-v3/experiments/xeval.py](<D:/uav-drone-project/drone-xsim-v3/experiments/xeval.py>) | 58 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | main@21 |
| [drone-xsim-v3/tests/__init__.py](<D:/uav-drone-project/drone-xsim-v3/tests/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-xsim-v3/tests/g1.py](<D:/uav-drone-project/drone-xsim-v3/tests/g1.py>) | 294 | Kiểm thử/evaluation theo workflow của repo | Khác bytes v4; đọc diff, không thay lẫn | row@27, hover_state@40, doublet@44, t_motor_signs@58, t_hover@77, t_freefall@90, t_free_rotation@106, t_dt_convergence@125, t_dyn_pair@146, t_reset_timing@161, t_mellinger_parity@186, available@200, gate_summary@223, run_g1@247 |
| [drone-xsim-v3/tests/g2.py](<D:/uav-drone-project/drone-xsim-v3/tests/g2.py>) | 151 | Kiểm thử/evaluation theo workflow của repo | Giống bytes v4 | _sg@35, _regs@40, motor_signs@53, _hash_df@67, run_g2@71 |
| [drone-xsim-v3/tests/parity.py](<D:/uav-drone-project/drone-xsim-v3/tests/parity.py>) | 53 | Kiểm thử/evaluation theo workflow của repo | Giống bytes v4 | main@14 |
| [drone-xsim-v3/tests/test_step1.py](<D:/uav-drone-project/drone-xsim-v3/tests/test_step1.py>) | 125 | Kiểm thử/evaluation theo workflow của repo | Khác bytes v4; đọc diff, không thay lẫn | check@25, t_f01_ideal_tracking_any_freq@30, t_f05_crash_metrics@37, t_f02_feasibility@51, t_f06_budget@59, _rows@69, t_f07_gate@81, t_f08_provenance@93, main@112 |
| [drone-xsim-v3/tests/test_trace.py](<D:/uav-drone-project/drone-xsim-v3/tests/test_trace.py>) | 43 | Kiểm thử/evaluation theo workflow của repo | Giống bytes v4 | main@16 |
| [drone-xsim-v3/xsim_core/__init__.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-xsim-v3/xsim_core/budget.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/budget.py>) | 25 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | train_hours@10, naive_mean_sps_hours@19 |
| [drone-xsim-v3/xsim_core/closed_loop.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/closed_loop.py>) | 48 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | cmd16@9, circle_ref@13, fly@21, lag_rmse@38 |
| [drone-xsim-v3/xsim_core/conventions.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/conventions.py>) | 94 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | expected_motor_signs@24, quat_wxyz_to_xyzw@29, quat_xyzw_to_wxyz@34, rotmat@39, quat_from_euler@49, omega_world_to_body@61, omega_body_to_world@65, tilt_deg@69, State@75, State.hover@85, State.copy@89, State.vec@93 |
| [drone-xsim-v3/xsim_core/feasibility.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/feasibility.py>) | 26 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | envelope_feasibility@14 |
| [drone-xsim-v3/xsim_core/params.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/params.py>) | 80 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | DroneParams@19, DroneParams.thrust@34, DroneParams.rpm_for_thrust@38, DroneParams.hover_rpm@45, DroneParams.thrust_max@49, DroneParams.from_dict@53, DroneParams.to_dict@59, cf2x_pybullet@64, cf2x_L250_crazyflow@74 |
| [drone-xsim-v3/xsim_core/policy_io.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/policy_io.py>) | 54 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | export_sb3@10, NumpyPolicy@28, NumpyPolicy.__init__@29, NumpyPolicy.normalize@38, NumpyPolicy.__call__@41, parity@48 |
| [drone-xsim-v3/xsim_core/provenance.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/provenance.py>) | 71 | Module/script; xem symbols và source để biết call path | Khác bytes v4; đọc diff, không thay lẫn | code_hash@20, git_sha@29, lib_versions@36, _canon@46, make_fingerprint@50, diff_fingerprint@55, check_or_write@59 |
| [drone-xsim-v3/xsim_core/trace.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/trace.py>) | 154 | Module/script; xem symbols và source để biết call path | Khác bytes v4; đọc diff, không thay lẫn | Trace@39, Trace.__post_init__@44, Trace.n@53, Trace.dt@57, Trace.valid@60, Trace.save@66, Trace.load@74, velocity_consistency@81, _quat_body_rate@90, validate@97, from_adapter_run@145 |
| [drone-xsim-v3/xsim_core/controllers/__init__.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/controllers/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-xsim-v3/xsim_core/controllers/mellinger.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/controllers/mellinger.py>) | 213 | Controller, mixer hoặc đổi cấp lệnh | Giống bytes v4 | load_gains@39, _euler2mat@53, _mat2euler@62, _yaw@66, pwm2force@71, force2pwm@75, state2attitude@79, _attitude2force_torque@101, attitude2force_torque@126, body_rate2force_torque@131, force_torque2rotor_vel@139, _pick@148, Mellinger@157, Mellinger.__init__@165, Mellinger.reset@185, Mellinger.state_cmd@193, Mellinger.att_to_rpm@199, Mellinger.rate_to_rpm@207 |
| [drone-xsim-v3/xsim_core/controllers/rate.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/controllers/rate.py>) | 45 | Controller, mixer hoặc đổi cấp lệnh | Giống bytes v4 | RateP@28, RateP.__init__@29, RateP.reset@38, RateP.rate_to_rpm@41 |
| [drone-xsim-v3/xsim_data/__init__.py](<D:/uav-drone-project/drone-xsim-v3/xsim_data/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API | Giống bytes v4 | (Không có class/function top-level; xem constants/import/script body) |
| [drone-xsim-v3/xsim_data/idsia.py](<D:/uav-drone-project/drone-xsim-v3/xsim_data/idsia.py>) | 91 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | main_csvs@27, _offset@31, match_raw@39, load_trace@48, build_manifest@75 |
| [drone-xsim-v3/xsim_data/nanobench.py](<D:/uav-drone-project/drone-xsim-v3/xsim_data/nanobench.py>) | 101 | Module/script; xem symbols và source để biết call path | Giống bytes v4 | dataset_dir@30, flight_meta@34, load_trace@45, build_manifest@85 |

<a id="m21"></a>
## 21. Phụ lục: tất cả notebook trên D và execution status

Execution metadata của **56 file đã nằm trên filesystem D**; chưa cộng6 notebook chỉ ở trong ZIP v4. Error count là saved output, không suy hết nội dung đã đúng.

| Notebook | Code | Executed | Errors | Ghi chú | SHA-256 |
|---|---|---|---|---|---|
| [01_nanobench_eda.ipynb](<D:/uav-drone-project/01_nanobench_eda.ipynb>) | 20 | 20 | 0 |  | bb47c3b0011373b9207401db97d08320ed32d93ba498f3e58a854b5e14d4f1f6 |
| [02_idsia_sysid_eda.ipynb](<D:/uav-drone-project/02_idsia_sysid_eda.ipynb>) | 17 | 17 | 0 |  | f273cca96825ce2afd27c0c67c9ed5061ea8748e2309b1b745f8bf1030b7481c |
| [03_gym_pybullet_drones.ipynb](<D:/uav-drone-project/03_gym_pybullet_drones.ipynb>) | 17 | 17 | 0 |  | 6d744cabc72de0dbec5e263d1aed166b0d44d58ae9b4e8d4b02dd715e067c8fa |
| [04_mujoco_drones_gym (1).ipynb](<D:/uav-drone-project/04_mujoco_drones_gym (1).ipynb>) | 21 | 19 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | ad7dcfb21dfe6fbe2a167fdf697c3b1c815df783ce9156f70c8d9805f9389239 |
| [04_mujoco_drones_gym.ipynb](<D:/uav-drone-project/04_mujoco_drones_gym.ipynb>) | 18 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 75e47829e94d07f3729bb4afcb54d7fe3683bd6616f371184e26f18f79255c88 |
| [05_crazyflow (1).ipynb](<D:/uav-drone-project/05_crazyflow (1).ipynb>) | 19 | 19 | 0 |  | 72bc15ce1da502d4725dbfb1030bff58c4e409c858b7abc2c0bdbfb4e06cd84f |
| [05_crazyflow.ipynb](<D:/uav-drone-project/05_crazyflow.ipynb>) | 18 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 6a187bb5ebdc16fd152e361d04b76fa2fffb8561ca718dedbe08f49c35fa2a2a |
| [06_xsim (2).ipynb](<D:/uav-drone-project/06_xsim (2).ipynb>) | 10 | 10 | 0 |  | 90b1253df64452dd73a8db68018f0058f59b18298858fdbb82cfb0b73b76fab9 |
| [06_xsim_imple.ipynb](<D:/uav-drone-project/06_xsim_imple.ipynb>) | 12 | 12 | 1 | Có KeyboardInterrupt tại cell index18 (từ0), execution_count11; kiểm snapshot hoàn tất khác để tái lập P0 | e08ee037bf351fd22510a68fdd15f881c5017b3013b90dd3fcf21592e6240991 |
| [07_p0_visualization.ipynb](<D:/uav-drone-project/07_p0_visualization.ipynb>) | 14 | 14 | 0 |  | f2dc41a42bb046ac3f5dc11efdb3052361a46e3afd08f96f720cca83f163592d |
| [smoke_test_5_materials.ipynb](<D:/uav-drone-project/smoke_test_5_materials.ipynb>) | 8 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 64343601ba95b3b9f6d3552b64821f1388674746fe0aa771bf8b9040e37dbfae |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/examples/eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/examples/eda.ipynb>) | 5 | 3 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | a7ca6ad33c00ebf10b2fe67e84988531d8b9b16506569488710e743f053e9e2d |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/results/model_comparison.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/results/model_comparison.ipynb>) | 9 | 8 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | 82ec60e284727155214d03ea72c449c169ebee0827964c8503bf3f8a403968db |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/thurst_drag_coeff_identification.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/thurst_drag_coeff_identification.ipynb>) | 30 | 29 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | 5cf41ffe17e53f1064f3a66fac4b2e3242d42db88bcafe46533e7cd28ea1cd5f |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/examples/eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/examples/eda.ipynb>) | 7 | 5 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | 8b0472017877f8ffd66140df470f612eb3df3f8329250def8550113be610ea7d |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples/nanodrone_split_visualization.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples/nanodrone_split_visualization.ipynb>) | 3 | 2 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | 3b409e6364b8ea2ced2411af6923a4a62ae42605f0682aaf32ebf2b3dc8f85be |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples/split visualization.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples/split visualization.ipynb>) | 11 | 11 | 0 |  | d59f3a153263a3964c820c3f6f6bec16ef3aede0efe0cdae50b69bff799e5849 |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/results/model_comparison.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/results/model_comparison.ipynb>) | 8 | 8 | 0 |  | 173af349a5c5e950ed5f374134ae3d09c05f2619d6dcf9cc48dfeb227e695dec |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/thurst_drag_coeff_identification.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/thurst_drag_coeff_identification.ipynb>) | 30 | 29 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | 5cf41ffe17e53f1064f3a66fac4b2e3242d42db88bcafe46533e7cd28ea1cd5f |
| [drone-paper-audit-2026-11-22/user-materials/01_nanobench_eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/01_nanobench_eda.ipynb>) | 20 | 20 | 0 |  | bb47c3b0011373b9207401db97d08320ed32d93ba498f3e58a854b5e14d4f1f6 |
| [drone-paper-audit-2026-11-22/user-materials/02_idsia_sysid_eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/02_idsia_sysid_eda.ipynb>) | 17 | 17 | 0 |  | f273cca96825ce2afd27c0c67c9ed5061ea8748e2309b1b745f8bf1030b7481c |
| [drone-paper-audit-2026-11-22/user-materials/03_gym_pybullet_drones.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/03_gym_pybullet_drones.ipynb>) | 17 | 17 | 0 |  | 6d744cabc72de0dbec5e263d1aed166b0d44d58ae9b4e8d4b02dd715e067c8fa |
| [drone-paper-audit-2026-11-22/user-materials/04_mujoco_drones_gym (1).ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/04_mujoco_drones_gym (1).ipynb>) | 21 | 19 | 0 | Không phải mọi code cell đều có execution_count; kiểm cell rỗng/optional và completion | ad7dcfb21dfe6fbe2a167fdf697c3b1c815df783ce9156f70c8d9805f9389239 |
| [drone-paper-audit-2026-11-22/user-materials/04_mujoco_drones_gym.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/04_mujoco_drones_gym.ipynb>) | 18 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 75e47829e94d07f3729bb4afcb54d7fe3683bd6616f371184e26f18f79255c88 |
| [drone-paper-audit-2026-11-22/user-materials/05_crazyflow (1).ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/05_crazyflow (1).ipynb>) | 19 | 19 | 0 |  | 72bc15ce1da502d4725dbfb1030bff58c4e409c858b7abc2c0bdbfb4e06cd84f |
| [drone-paper-audit-2026-11-22/user-materials/05_crazyflow.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/05_crazyflow.ipynb>) | 18 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 6a187bb5ebdc16fd152e361d04b76fa2fffb8561ca718dedbe08f49c35fa2a2a |
| [drone-paper-audit-2026-11-22/user-materials/06_xsim (2).ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/06_xsim (2).ipynb>) | 10 | 10 | 0 |  | 90b1253df64452dd73a8db68018f0058f59b18298858fdbb82cfb0b73b76fab9 |
| [drone-paper-audit-2026-11-22/user-materials/06_xsim_imple.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/06_xsim_imple.ipynb>) | 12 | 12 | 1 |  | e08ee037bf351fd22510a68fdd15f881c5017b3013b90dd3fcf21592e6240991 |
| [drone-paper-audit-2026-11-22/user-materials/07_p0_visualization.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/07_p0_visualization.ipynb>) | 14 | 14 | 0 |  | f2dc41a42bb046ac3f5dc11efdb3052361a46e3afd08f96f720cca83f163592d |
| [drone-paper-audit-2026-11-22/user-materials/smoke_test_5_materials.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/smoke_test_5_materials.ipynb>) | 8 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 64343601ba95b3b9f6d3552b64821f1388674746fe0aa771bf8b9040e37dbfae |
| [drone-xsim-v3/notebooks/07_p0_visualization_dinh_chinh.ipynb](<D:/uav-drone-project/drone-xsim-v3/notebooks/07_p0_visualization_dinh_chinh.ipynb>) | 14 | 14 | 0 |  | c2269a5dffbdc6582d397f78996ec13bafe708189f2e1965c00df80dd3681f42 |
| [e1-data-traces/e1_data_traces.ipynb](<D:/uav-drone-project/e1-data-traces/e1_data_traces.ipynb>) | 9 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | bc1547d8a1f78d4ee96e4ace4a2044e64d46af22a8002f0bd9935fcd0d20730e |
| [e1-data-traces/da_chay/e1_data_traces.ipynb](<D:/uav-drone-project/e1-data-traces/da_chay/e1_data_traces.ipynb>) | 9 | 9 | 0 |  | 5489a1c50d3952895e474da46c64ee73a4e31b6084cf562a610721b691ea039f |
| [knowledge-base/chay_g1_va_kb_sim.ipynb](<D:/uav-drone-project/knowledge-base/chay_g1_va_kb_sim.ipynb>) | 5 | 5 | 0 |  | b373148de446126ed2c1cc14e078c6fa4444eb81fc36171a2a32933411e26620 |
| [knowledge-base/kb_atlas.ipynb](<D:/uav-drone-project/knowledge-base/kb_atlas.ipynb>) | 9 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 361baaa8ee4db85780a3f06e7b4382d44cb717cc1d11099b9efed3bddab2d6ae |
| [knowledge-base/kb_data_idsia.ipynb](<D:/uav-drone-project/knowledge-base/kb_data_idsia.ipynb>) | 18 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 4a67d48b3bfcca736c898d9883ee94d002a22855d62f2718515a983d7ec2c9d3 |
| [knowledge-base/kb_data_nanobench.ipynb](<D:/uav-drone-project/knowledge-base/kb_data_nanobench.ipynb>) | 22 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 8300768a310590389f0968180cca09e2b929de3455468f8c0d716e6d9de58ec1 |
| [knowledge-base/kb_sim_crazyflow.ipynb](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow.ipynb>) | 13 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 8f118ea629f1ca41eaf2531b3cdb27f2cfab9553619a82a347749c79adbaa3d8 |
| [knowledge-base/kb_sim_mujoco.ipynb](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco.ipynb>) | 13 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 7c7ec489013a722f456c2d1427762d95fea3a5da860594405dcdad9f39ef616d |
| [knowledge-base/kb_sim_pybullet.ipynb](<D:/uav-drone-project/knowledge-base/kb_sim_pybullet.ipynb>) | 13 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 259b7380004b10852c03be583a4fd6e28c9abcdb83d418cc3bf697036d89a187 |
| [knowledge-base/da_chay/kb_atlas.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_atlas.ipynb>) | 9 | 9 | 0 |  | 209a66976b0c17b895abd7487b7bde117a2689550ee4abe83f36abab60f62252 |
| [knowledge-base/da_chay/kb_data_idsia.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_data_idsia.ipynb>) | 18 | 18 | 0 |  | 39cff89cc66a5e0166ef3da001f95a73899d1055b9f83a17576309b75f9bd4f7 |
| [knowledge-base/da_chay/kb_data_nanobench.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_data_nanobench.ipynb>) | 22 | 22 | 0 |  | 5665ea59de3fd552048b3c9ededd9f7c73d71f65cbca2313be51768cf0d95067 |
| [knowledge-base/da_chay/kb_sim_crazyflow.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_sim_crazyflow.ipynb>) | 13 | 13 | 0 |  | 72a13e84c0dab38b4829d7d306777492aba9444acf64ab88a0548b56a5b193a1 |
| [knowledge-base/da_chay/kb_sim_mujoco.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_sim_mujoco.ipynb>) | 13 | 13 | 0 |  | 0020be9040d558c349bdf322ef119fb660fe9df219a6544f897fcd43f471a780 |
| [knowledge-base/da_chay/kb_sim_pybullet.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_sim_pybullet.ipynb>) | 13 | 13 | 0 |  | 92f624b5a7ab7211d74d8af8ba917133e982413434b07e79828da5f59135e971 |
| [knowledge-base/v4/chay_g1_va_kb_sim.ipynb](<D:/uav-drone-project/knowledge-base/v4/chay_g1_va_kb_sim.ipynb>) | 5 | 5 | 0 |  | 3a1ba56c0c945ac593e2f044fdbd792d37a731a95447d67ae0e6e9f16d7fd8f2 |
| [knowledge-base/v4/kb_atlas.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_atlas.ipynb>) | 9 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | c31810d7daeedb5c45f72b64c8bd6e865099f12290b73a848b87313f2f8efeb5 |
| [knowledge-base/v4/kb_data_idsia.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_data_idsia.ipynb>) | 18 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | e89c391656ee1ca8276dad62c0bc51ac561b6aa8a095f611de576ce016c5612b |
| [knowledge-base/v4/kb_data_nanobench.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_data_nanobench.ipynb>) | 22 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | e21d682c43a014a79814e47f2c19f177b674467b6bfd0db3cbfab0403debffb1 |
| [knowledge-base/v4/kb_sim_crazyflow.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_sim_crazyflow.ipynb>) | 13 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 67722b786a9acb78eb78c754ac1cc7249db75d8f564846e2b7083fdcfae85a90 |
| [knowledge-base/v4/kb_sim_mujoco.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_sim_mujoco.ipynb>) | 13 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 6b458223157ea4a160bbf491dccc996dfa7d5daefabb781a3a5f30c9ae14d430 |
| [knowledge-base/v4/kb_sim_pybullet.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_sim_pybullet.ipynb>) | 13 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | 9101b29f1742e46264548e73b701d6ba7683556878c6a6402d9824b9a3ff49f1 |
| [lich_su/colab_truoc_v4/chay_g1_va_kb_sim_dachay.ipynb](<D:/uav-drone-project/lich_su/colab_truoc_v4/chay_g1_va_kb_sim_dachay.ipynb>) | 5 | 5 | 0 |  | c55faaa4647430818d012c8a52a638a86040a8b05a001157239a882631b506c3 |
| [lich_su/notebook06/06_xsim_ban_a.ipynb](<D:/uav-drone-project/lich_su/notebook06/06_xsim_ban_a.ipynb>) | 10 | 0 | 0 | Chưa có execution_count trong file này; tìm bản da_chay/ZIP nếu có | ba7e1b35d4b612d465bb533dbf5b13fa933f1f1cb1df1a58087953bde72f67cd |
| [lich_su/notebook06/06_xsim_ban_b.ipynb](<D:/uav-drone-project/lich_su/notebook06/06_xsim_ban_b.ipynb>) | 10 | 10 | 0 |  | b3121dd90b23f1c30ae5ce0163dde51ae7849d8cba38f50145e545fb98d787ad |

<a id="m22"></a>
## 22. Phụ lục: dataset CSV/YAML và bảng kết quả, phân biệt từng file

**301 CSV/YAML trong hai repo dataset**, gồm flight logs, metadata, tables và LFS pointers. Rows numeric đếm từ record lines của CSV dạng số một hàng/mẫu; pointer không có số sample. Các YAML không phải samples; CSV bảng kết quả không phải flight mới.

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables — 5 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [dataset_summary_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/dataset_summary_table.csv>) | 239 | 2 | CSV 8 cột |
| [task1_model_comparison_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task1_model_comparison_table.csv>) | 288 | 4 | CSV 6 cột |
| [task2_performance_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task2_performance_table.csv>) | 294 | 3 | CSV 8 cột |
| [task3_evaluation_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task3_evaluation_table.csv>) | 552 | 6 | CSV 8 cột |
| [task3_trefoil_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task3_trefoil_table.csv>) | 359 | 3 | CSV 7 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test — 3 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test/melon_20251017_run1.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [melon_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test/melon_20251017_run2.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [melon_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test/melon_20251017_run3.csv>) | 132 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train — 12 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [chirp_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run1.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [chirp_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run2.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [chirp_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run3.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [chirp_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run4.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [random_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run1.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [random_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run2.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [random_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run3.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [random_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run4.csv>) | 132 | N/A | LFS POINTER — chưa có payload |
| [square_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run1.csv>) | 131 | N/A | LFS POINTER — chưa có payload |
| [square_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run2.csv>) | 131 | N/A | LFS POINTER — chưa có payload |
| [square_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run3.csv>) | 131 | N/A | LFS POINTER — chưa có payload |
| [square_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run4.csv>) | 131 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [benchmark-results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/benchmark-results.csv>) | 2108 | 4 | CSV 35 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/baseline_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/baseline_model_multistep/melon_multistep.csv>) | 134 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/lstm_random_square_chirp_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/lstm_random_square_chirp_model_multistep/melon_multistep.csv>) | 134 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/phys+res_random_square_chirp_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/phys+res_random_square_chirp_model_multistep/melon_multistep.csv>) | 134 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/physics_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/physics_model_multistep/melon_multistep.csv>) | 134 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/residual_random_square_chirp_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/residual_random_square_chirp_model_multistep/melon_multistep.csv>) | 134 | N/A | LFS POINTER — chưa có payload |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/pid_mell_data — 2 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [mell_aligned.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/pid_mell_data/mell_aligned.csv>) | 2089439 | 3453 | CSV 52 cột |
| [pid_aligned.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/pid_mell_data/pid_aligned.csv>) | 2190715 | 3490 | CSV 52 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/plot_data — 2 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [task2_rep_closed_loop_xyz.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/plot_data/task2_rep_closed_loop_xyz.csv>) | 514778 | 3490 | CSV 13 cột |
| [task2_rep_open_loop_motors.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/plot_data/task2_rep_open_loop_motors.csv>) | 856479 | 3489 | CSV 13 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables — 7 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [table_task2_classical_per_run.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_classical_per_run.csv>) | 8208 | 22 | CSV 16 cột |
| [table_task2_classical_speed_summary.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_classical_speed_summary.csv>) | 2092 | 6 | CSV 19 cột |
| [table_task2_closed_loop_main.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_closed_loop_main.csv>) | 908 | 3 | CSV 13 cột |
| [table_task2_combined_comparison.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_combined_comparison.csv>) | 1251 | 5 | CSV 17 cột |
| [table_task2_open_loop_imitation.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_open_loop_imitation.csv>) | 319 | 2 | CSV 7 cột |
| [table_task2_per_trajectory_type.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_per_trajectory_type.csv>) | 224 | 3 | CSV 5 cột |
| [task2_closed_loop_metrics_per_traj.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/task2_closed_loop_metrics_per_traj.csv>) | 7039 | 30 | CSV 14 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil — 15 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [B9_trefoil_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep1.csv>) | 2024547 | 3294 | CSV 52 cột |
| [B9_trefoil_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep2.csv>) | 2130192 | 3482 | CSV 52 cột |
| [B9_trefoil_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep3.csv>) | 2112747 | 3491 | CSV 52 cột |
| [B9_trefoil_fast_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep4.csv>) | 2127358 | 3499 | CSV 52 cột |
| [B9_trefoil_fast_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep5.csv>) | 2131767 | 3500 | CSV 52 cột |
| [B9_trefoil_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep1.csv>) | 2101466 | 3473 | CSV 52 cột |
| [B9_trefoil_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep2.csv>) | 2101171 | 3474 | CSV 52 cột |
| [B9_trefoil_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep3.csv>) | 2097837 | 3474 | CSV 52 cột |
| [B9_trefoil_medium_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep4.csv>) | 2101466 | 3473 | CSV 52 cột |
| [B9_trefoil_medium_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep5.csv>) | 2099793 | 3474 | CSV 52 cột |
| [B9_trefoil_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep1.csv>) | 1203763 | 1994 | CSV 52 cột |
| [B9_trefoil_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep2.csv>) | 1206973 | 1992 | CSV 52 cột |
| [B9_trefoil_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep3.csv>) | 1211675 | 2000 | CSV 52 cột |
| [B9_trefoil_slow_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep4.csv>) | 1214083 | 2001 | CSV 52 cột |
| [B9_trefoil_slow_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep5.csv>) | 1219860 | 2003 | CSV 52 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil — 13 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [B9_trefoil_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_fast_rep1.csv>) | 2184129 | 3483 | CSV 52 cột |
| [B9_trefoil_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_fast_rep2.csv>) | 2203628 | 3488 | CSV 52 cột |
| [B9_trefoil_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep1.csv>) | 2190315 | 3491 | CSV 52 cột |
| [B9_trefoil_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep2.csv>) | 2183002 | 3488 | CSV 52 cột |
| [B9_trefoil_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep3.csv>) | 2189677 | 3490 | CSV 52 cột |
| [B9_trefoil_medium_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep4.csv>) | 2024578 | 3233 | CSV 52 cột |
| [B9_trefoil_medium_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep5.csv>) | 2183002 | 3488 | CSV 52 cột |
| [B9_trefoil_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep1.csv>) | 1260706 | 2012 | CSV 52 cột |
| [B9_trefoil_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep2.csv>) | 1257138 | 2003 | CSV 52 cột |
| [B9_trefoil_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep3.csv>) | 1260645 | 2007 | CSV 52 cột |
| [B9_trefoil_slow_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep4.csv>) | 1258544 | 2005 | CSV 52 cột |
| [B9_trefoil_slow_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep5.csv>) | 1253926 | 1999 | CSV 52 cột |
| [B9_trefoil_slow_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep6.csv>) | 1257198 | 1999 | CSV 52 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results/tables — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [task3_trefoil_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results/tables/task3_trefoil_table.csv>) | 359 | 3 | CSV 7 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset — 214 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [A1b_multisine_sysid_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep1.csv>) | 4860154 | 7224 | Raw aligned NanoBench52 cột |
| [A1b_multisine_sysid_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep1_metadata.yaml>) | 715 | N/A | YAML metadata |
| [A1b_multisine_sysid_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep2.csv>) | 4848187 | 7207 | Raw aligned NanoBench52 cột |
| [A1b_multisine_sysid_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep2_metadata.yaml>) | 716 | N/A | YAML metadata |
| [B10_lissajous_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_fast_rep1.csv>) | 2833468 | 4221 | Raw aligned NanoBench52 cột |
| [B10_lissajous_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_fast_rep1_metadata.yaml>) | 650 | N/A | YAML metadata |
| [B10_lissajous_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_slow_rep1.csv>) | 2827368 | 4225 | Raw aligned NanoBench52 cột |
| [B10_lissajous_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_slow_rep1_metadata.yaml>) | 650 | N/A | YAML metadata |
| [B11_random_waypoints_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep1.csv>) | 4848903 | 7226 | Raw aligned NanoBench52 cột |
| [B11_random_waypoints_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep1_metadata.yaml>) | 702 | N/A | YAML metadata |
| [B11_random_waypoints_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep2.csv>) | 4845719 | 7224 | Raw aligned NanoBench52 cột |
| [B11_random_waypoints_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep2_metadata.yaml>) | 702 | N/A | YAML metadata |
| [B12_staircase_climb_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B12_staircase_climb_rep1.csv>) | 4883120 | 7225 | Raw aligned NanoBench52 cột |
| [B12_staircase_climb_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B12_staircase_climb_rep1_metadata.yaml>) | 638 | N/A | YAML metadata |
| [B2_circle_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep1.csv>) | 1787788 | 2674 | Raw aligned NanoBench52 cột |
| [B2_circle_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep1_metadata.yaml>) | 571 | N/A | YAML metadata |
| [B2_circle_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep2.csv>) | 2827994 | 4225 | Raw aligned NanoBench52 cột |
| [B2_circle_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep2_metadata.yaml>) | 571 | N/A | YAML metadata |
| [B2_circle_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep3.csv>) | 2831923 | 4227 | Raw aligned NanoBench52 cột |
| [B2_circle_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep3_metadata.yaml>) | 571 | N/A | YAML metadata |
| [B2_circle_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep1.csv>) | 1821596 | 2725 | Raw aligned NanoBench52 cột |
| [B2_circle_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep1_metadata.yaml>) | 574 | N/A | YAML metadata |
| [B2_circle_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep2.csv>) | 2835083 | 4229 | Raw aligned NanoBench52 cột |
| [B2_circle_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep2_metadata.yaml>) | 573 | N/A | YAML metadata |
| [B2_circle_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep3.csv>) | 2846167 | 4226 | Raw aligned NanoBench52 cột |
| [B2_circle_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep3_metadata.yaml>) | 573 | N/A | YAML metadata |
| [B2_circle_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep1.csv>) | 1820001 | 2728 | Raw aligned NanoBench52 cột |
| [B2_circle_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep1_metadata.yaml>) | 572 | N/A | YAML metadata |
| [B2_circle_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep2.csv>) | 2831771 | 4226 | Raw aligned NanoBench52 cột |
| [B2_circle_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep2_metadata.yaml>) | 571 | N/A | YAML metadata |
| [B2_circle_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep3.csv>) | 2832355 | 4228 | Raw aligned NanoBench52 cột |
| [B2_circle_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep3_metadata.yaml>) | 571 | N/A | YAML metadata |
| [B3_figure8_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep1.csv>) | 1789711 | 2677 | Raw aligned NanoBench52 cột |
| [B3_figure8_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep1_metadata.yaml>) | 577 | N/A | YAML metadata |
| [B3_figure8_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep2.csv>) | 2834563 | 4226 | Raw aligned NanoBench52 cột |
| [B3_figure8_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep2_metadata.yaml>) | 578 | N/A | YAML metadata |
| [B3_figure8_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep1.csv>) | 1653020 | 2476 | Raw aligned NanoBench52 cột |
| [B3_figure8_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep1_metadata.yaml>) | 580 | N/A | YAML metadata |
| [B3_figure8_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep2.csv>) | 2824619 | 4227 | Raw aligned NanoBench52 cột |
| [B3_figure8_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep2_metadata.yaml>) | 580 | N/A | YAML metadata |
| [B3_figure8_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep3.csv>) | 2812708 | 4223 | Raw aligned NanoBench52 cột |
| [B3_figure8_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep3_metadata.yaml>) | 579 | N/A | YAML metadata |
| [B3_figure8_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep1.csv>) | 1784166 | 2674 | Raw aligned NanoBench52 cột |
| [B3_figure8_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep1_metadata.yaml>) | 577 | N/A | YAML metadata |
| [B3_figure8_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep2.csv>) | 2829416 | 4227 | Raw aligned NanoBench52 cột |
| [B3_figure8_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep2_metadata.yaml>) | 577 | N/A | YAML metadata |
| [B3_figure8_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep3.csv>) | 2830815 | 4229 | Raw aligned NanoBench52 cột |
| [B3_figure8_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep3_metadata.yaml>) | 577 | N/A | YAML metadata |
| [B5_helix_fast_mell_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_mell_rep1.csv>) | 2810262 | 4227 | Raw aligned NanoBench52 cột |
| [B5_helix_fast_mell_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_mell_rep1_metadata.yaml>) | 599 | N/A | YAML metadata |
| [B5_helix_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep1.csv>) | 2830708 | 4221 | Raw aligned NanoBench52 cột |
| [B5_helix_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep1_metadata.yaml>) | 598 | N/A | YAML metadata |
| [B5_helix_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep2.csv>) | 2832555 | 4225 | Raw aligned NanoBench52 cột |
| [B5_helix_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep2_metadata.yaml>) | 599 | N/A | YAML metadata |
| [B5_helix_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep3.csv>) | 2834547 | 4223 | Raw aligned NanoBench52 cột |
| [B5_helix_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep3_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B5_helix_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep1.csv>) | 2831317 | 4225 | Raw aligned NanoBench52 cột |
| [B5_helix_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep1_metadata.yaml>) | 602 | N/A | YAML metadata |
| [B5_helix_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep2.csv>) | 2827727 | 4222 | Raw aligned NanoBench52 cột |
| [B5_helix_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep2_metadata.yaml>) | 600 | N/A | YAML metadata |
| [B5_helix_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep3.csv>) | 2822126 | 4221 | Raw aligned NanoBench52 cột |
| [B5_helix_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep3_metadata.yaml>) | 602 | N/A | YAML metadata |
| [B5_helix_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_rep1.csv>) | 2820136 | 4214 | Raw aligned NanoBench52 cột |
| [B5_helix_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_rep1_metadata.yaml>) | 593 | N/A | YAML metadata |
| [B5_helix_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep1.csv>) | 2825010 | 4222 | Raw aligned NanoBench52 cột |
| [B5_helix_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep1_metadata.yaml>) | 598 | N/A | YAML metadata |
| [B5_helix_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep2.csv>) | 2827503 | 4226 | Raw aligned NanoBench52 cột |
| [B5_helix_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep2_metadata.yaml>) | 598 | N/A | YAML metadata |
| [B6_linear_ramp_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep1.csv>) | 2151641 | 3223 | Raw aligned NanoBench52 cột |
| [B6_linear_ramp_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep1_metadata.yaml>) | 605 | N/A | YAML metadata |
| [B6_linear_ramp_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep2.csv>) | 2147720 | 3226 | Raw aligned NanoBench52 cột |
| [B6_linear_ramp_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep2_metadata.yaml>) | 604 | N/A | YAML metadata |
| [B6_linear_ramp_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep3.csv>) | 2144661 | 3220 | Raw aligned NanoBench52 cột |
| [B6_linear_ramp_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep3_metadata.yaml>) | 602 | N/A | YAML metadata |
| [B6_linear_ramp_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep4.csv>) | 2167388 | 3224 | Raw aligned NanoBench52 cột |
| [B6_linear_ramp_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep4_metadata.yaml>) | 604 | N/A | YAML metadata |
| [B7_oval_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep1.csv>) | 2823194 | 4213 | Raw aligned NanoBench52 cột |
| [B7_oval_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep1_metadata.yaml>) | 589 | N/A | YAML metadata |
| [B7_oval_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep2.csv>) | 2831554 | 4227 | Raw aligned NanoBench52 cột |
| [B7_oval_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep2_metadata.yaml>) | 588 | N/A | YAML metadata |
| [B7_oval_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep3.csv>) | 2829297 | 4227 | Raw aligned NanoBench52 cột |
| [B7_oval_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep3_metadata.yaml>) | 588 | N/A | YAML metadata |
| [B7_oval_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep1.csv>) | 2833256 | 4226 | Raw aligned NanoBench52 cột |
| [B7_oval_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep1_metadata.yaml>) | 592 | N/A | YAML metadata |
| [B7_oval_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep2.csv>) | 2825925 | 4227 | Raw aligned NanoBench52 cột |
| [B7_oval_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep2_metadata.yaml>) | 589 | N/A | YAML metadata |
| [B7_oval_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep3.csv>) | 2831786 | 4230 | Raw aligned NanoBench52 cột |
| [B7_oval_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep3_metadata.yaml>) | 591 | N/A | YAML metadata |
| [B7_oval_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep1.csv>) | 137515 | 211 | Raw aligned NanoBench52 cột |
| [B7_oval_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep1_metadata.yaml>) | 578 | N/A | YAML metadata |
| [B7_oval_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep2.csv>) | 2831985 | 4228 | Raw aligned NanoBench52 cột |
| [B7_oval_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep2_metadata.yaml>) | 587 | N/A | YAML metadata |
| [B7_oval_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep3.csv>) | 2826611 | 4226 | Raw aligned NanoBench52 cột |
| [B7_oval_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep3_metadata.yaml>) | 589 | N/A | YAML metadata |
| [B8_star_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep1.csv>) | 2834673 | 4227 | Raw aligned NanoBench52 cột |
| [B8_star_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep1_metadata.yaml>) | 568 | N/A | YAML metadata |
| [B8_star_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep2.csv>) | 2803048 | 4219 | Raw aligned NanoBench52 cột |
| [B8_star_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep2_metadata.yaml>) | 567 | N/A | YAML metadata |
| [B8_star_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep3.csv>) | 2815785 | 4228 | Raw aligned NanoBench52 cột |
| [B8_star_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep3_metadata.yaml>) | 569 | N/A | YAML metadata |
| [B8_star_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep1.csv>) | 2830221 | 4224 | Raw aligned NanoBench52 cột |
| [B8_star_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep1_metadata.yaml>) | 569 | N/A | YAML metadata |
| [B8_star_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep2.csv>) | 2807780 | 4225 | Raw aligned NanoBench52 cột |
| [B8_star_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep2_metadata.yaml>) | 571 | N/A | YAML metadata |
| [B8_star_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep3.csv>) | 2809248 | 4222 | Raw aligned NanoBench52 cột |
| [B8_star_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep3_metadata.yaml>) | 569 | N/A | YAML metadata |
| [B8_star_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep1.csv>) | 2824222 | 4227 | Raw aligned NanoBench52 cột |
| [B8_star_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep1_metadata.yaml>) | 565 | N/A | YAML metadata |
| [B8_star_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep2.csv>) | 2805099 | 4226 | Raw aligned NanoBench52 cột |
| [B8_star_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep2_metadata.yaml>) | 568 | N/A | YAML metadata |
| [B8_star_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep3.csv>) | 2806974 | 4227 | Raw aligned NanoBench52 cột |
| [B8_star_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep3_metadata.yaml>) | 569 | N/A | YAML metadata |
| [B9_trefoil_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep1.csv>) | 1925351 | 2868 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep10.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep10.csv>) | 2845410 | 4223 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep10_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep10_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep11.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep11.csv>) | 2810729 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep11_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep11_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep12.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep12.csv>) | 2817428 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep12_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep12_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_fast_rep13.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep13.csv>) | 2823580 | 4225 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep13_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep13_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_fast_rep14.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep14.csv>) | 2830563 | 4223 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep14_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep14_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_fast_rep15.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep15.csv>) | 2867808 | 4226 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep15_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep15_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep1_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep2.csv>) | 2887607 | 4228 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep2_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep3.csv>) | 2867808 | 4226 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep3_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep4.csv>) | 2818749 | 4227 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep4_metadata.yaml>) | 593 | N/A | YAML metadata |
| [B9_trefoil_fast_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep5.csv>) | 2845410 | 4223 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep5_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep5_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep6.csv>) | 2810729 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep6_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep6_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_fast_rep7.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep7.csv>) | 2817428 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep7_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep7_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_fast_rep8.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep8.csv>) | 2823580 | 4225 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep8_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep8_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_fast_rep9.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep9.csv>) | 2887607 | 4228 | Raw aligned NanoBench52 cột |
| [B9_trefoil_fast_rep9_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep9_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep1.csv>) | 2803278 | 4227 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep10.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep10.csv>) | 2804100 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep10_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep10_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep11.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep11.csv>) | 2805250 | 4227 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep11_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep11_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep12.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep12.csv>) | 2827017 | 4224 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep12_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep12_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep13.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep13.csv>) | 2831036 | 4225 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep13_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep13_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep14.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep14.csv>) | 2824561 | 4223 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep14_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep14_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep15.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep15.csv>) | 2842785 | 4229 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep15_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep15_metadata.yaml>) | 598 | N/A | YAML metadata |
| [B9_trefoil_medium_rep16.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep16.csv>) | 2831036 | 4225 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep16_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep16_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep1_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep2.csv>) | 2807973 | 4228 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep2_metadata.yaml>) | 598 | N/A | YAML metadata |
| [B9_trefoil_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep3.csv>) | 2804100 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep3_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep4.csv>) | 2827017 | 4224 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep4_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep5.csv>) | 2831036 | 4225 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep5_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep5_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep6.csv>) | 2805250 | 4227 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep6_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep6_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep7.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep7.csv>) | 2804100 | 4222 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep7_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep7_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_medium_rep8.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep8.csv>) | 2807973 | 4228 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep8_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep8_metadata.yaml>) | 598 | N/A | YAML metadata |
| [B9_trefoil_medium_rep9.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep9.csv>) | 2803278 | 4227 | Raw aligned NanoBench52 cột |
| [B9_trefoil_medium_rep9_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep9_metadata.yaml>) | 597 | N/A | YAML metadata |
| [B9_trefoil_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep1.csv>) | 1817533 | 2726 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep10.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep10.csv>) | 1804470 | 2720 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep10_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep10_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_slow_rep11.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep11.csv>) | 1809939 | 2725 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep11_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep11_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep12.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep12.csv>) | 1815354 | 2724 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep12_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep12_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep13.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep13.csv>) | 1814272 | 2725 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep13_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep13_metadata.yaml>) | 594 | N/A | YAML metadata |
| [B9_trefoil_slow_rep14.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep14.csv>) | 1815416 | 2723 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep14_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep14_metadata.yaml>) | 594 | N/A | YAML metadata |
| [B9_trefoil_slow_rep15.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep15.csv>) | 1818918 | 2725 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep15_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep15_metadata.yaml>) | 594 | N/A | YAML metadata |
| [B9_trefoil_slow_rep16.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep16.csv>) | 1819207 | 2729 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep16_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep16_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep17.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep17.csv>) | 1816820 | 2723 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep17_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep17_metadata.yaml>) | 594 | N/A | YAML metadata |
| [B9_trefoil_slow_rep18.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep18.csv>) | 1823371 | 2726 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep18_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep18_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep1_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep2.csv>) | 1809667 | 2735 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep2_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep3.csv>) | 1823371 | 2726 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep3_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep4.csv>) | 1809939 | 2725 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep4_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep5.csv>) | 1804470 | 2720 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep5_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep5_metadata.yaml>) | 596 | N/A | YAML metadata |
| [B9_trefoil_slow_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep6.csv>) | 1806857 | 2725 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep6_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep6_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep7.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep7.csv>) | 1815354 | 2724 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep7_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep7_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep8.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep8.csv>) | 1809667 | 2735 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep8_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep8_metadata.yaml>) | 595 | N/A | YAML metadata |
| [B9_trefoil_slow_rep9.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep9.csv>) | 1806857 | 2725 | Raw aligned NanoBench52 cột |
| [B9_trefoil_slow_rep9_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep9_metadata.yaml>) | 595 | N/A | YAML metadata |
| [C4_battery_drain_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep1.csv>) | 9001708 | 13433 | Raw aligned NanoBench52 cột |
| [C4_battery_drain_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep1_metadata.yaml>) | 561 | N/A | YAML metadata |
| [C4_battery_drain_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep2.csv>) | 6128537 | 9127 | Raw aligned NanoBench52 cột |
| [C4_battery_drain_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep2_metadata.yaml>) | 553 | N/A | YAML metadata |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test — 3 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test/melon_20251017_run1.csv>) | 2543109 | 6499 | Main IDSIA21 cột |
| [melon_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test/melon_20251017_run2.csv>) | 2537432 | 6499 | Main IDSIA21 cột |
| [melon_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test/melon_20251017_run3.csv>) | 2549177 | 6499 | Main IDSIA21 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train — 12 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [chirp_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run1.csv>) | 2360840 | 6000 | Main IDSIA21 cột |
| [chirp_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run2.csv>) | 2352232 | 6000 | Main IDSIA21 cột |
| [chirp_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run3.csv>) | 2352015 | 6000 | Main IDSIA21 cột |
| [chirp_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run4.csv>) | 2348369 | 6000 | Main IDSIA21 cột |
| [random_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run1.csv>) | 2346029 | 6000 | Main IDSIA21 cột |
| [random_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run2.csv>) | 2346472 | 6000 | Main IDSIA21 cột |
| [random_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run3.csv>) | 2355450 | 6000 | Main IDSIA21 cột |
| [random_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run4.csv>) | 2353710 | 5999 | Main IDSIA21 cột |
| [square_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run1.csv>) | 755523 | 1900 | Main IDSIA21 cột |
| [square_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run2.csv>) | 744850 | 1900 | Main IDSIA21 cột |
| [square_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run3.csv>) | 744542 | 1900 | Main IDSIA21 cột |
| [square_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run4.csv>) | 743660 | 1900 | Main IDSIA21 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [benchmark-results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/benchmark-results.csv>) | 2108 | 4 | CSV 35 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/baseline_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/baseline_model_multistep/melon_multistep.csv>) | 133560074 | 19347 | CSV 613 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/hybrid_random_square_chirp_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/hybrid_random_square_chirp_model_multistep/melon_multistep.csv>) | 133716024 | 19347 | CSV 613 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/lstm_random_square_chirp_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/lstm_random_square_chirp_model_multistep/melon_multistep.csv>) | 133789216 | 19347 | CSV 613 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/mlp_random_square_chirp_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/mlp_random_square_chirp_model_multistep/melon_multistep.csv>) | 133878003 | 19347 | CSV 613 cột |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/physics_model_multistep — 1 files</summary>

| File | Bytes | Rows/mẫu | Loại |
|---|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/physics_model_multistep/melon_multistep.csv>) | 133223268 | 19347 | CSV 613 cột |

</details>

**Parquet exploratory ngoài hai repo:** [analysis/mechanism-design-v1/raw-idsia-dev/multisine_20251017_run1.parquet](<D:/uav-drone-project/analysis/mechanism-design-v1/raw-idsia-dev/multisine_20251017_run1.parquet>). Không gọi đây là bộ raw dev đầy đủ.

**Raw IDSIA exports trong C workspace, ngoài tổng D/Downloads:**

| File | Rows | Kênh ngoài index | Bytes | SHA-256 |
|---|---|---|---|---|
| [chirp_20251017_run1.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/chirp_20251017_run1.csv>) | 6533 | 70 | 4389025 | b77d16861f4e0370428368bfe66921ca5065835c3353e14a0cbb9f31ca484382 |
| [chirp_20251017_run2.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/chirp_20251017_run2.csv>) | 6505 | 70 | 4383433 | 182b8f43a77916b91c8d8a562ab9fa1f9f3ee88850e704131a0f08d3d09dff51 |
| [chirp_20251017_run3.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/chirp_20251017_run3.csv>) | 6481 | 70 | 4365352 | 9190300ae335a94eff90f20bf00f69506db32035ec02c1f6b85c6bf3f8372aa3 |
| [chirp_20251017_run4.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/chirp_20251017_run4.csv>) | 6490 | 70 | 4381464 | 8c3727bddbac09ce9cf28580ff1f5d27fc31e3416f17b897bfd05a73dbc9ca4c |
| [melon_20251017_run1.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/melon_20251017_run1.csv>) | 6995 | 70 | 4711481 | cfd2585e335472f89a2b21436a546ebe1ac25957161da7b30a6fb902bc1f3e93 |
| [melon_20251017_run2.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/melon_20251017_run2.csv>) | 6994 | 70 | 4713859 | 893c7830e61aa7ecdf738e3951fa3fc41d8542dc2ede8fdeec00f0bf0e310cc6 |
| [melon_20251017_run3.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/melon_20251017_run3.csv>) | 6983 | 70 | 4711098 | b831ffc7c3d2fe8bc95ccab1872249cdf820cfdd5823b6772aecd95ae5a20065 |
| [random_20251017_run1.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/random_20251017_run1.csv>) | 6419 | 70 | 4342474 | 9ec55430e93e340e0827004dfcb6fc128f1fcaa2898932d4cbdb7723f2d607b1 |
| [random_20251017_run2.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/random_20251017_run2.csv>) | 6538 | 70 | 4402834 | b3e88a7878a55c58a6d1c7fc54cc0885e2c509373fc7adb3bdd9a50fcd0230c1 |
| [random_20251017_run3.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/random_20251017_run3.csv>) | 6597 | 70 | 4438162 | e820dff4e90f2e97c3ff0383f2f0ba47df308e2c83ca07f27e670d56924493bf |
| [random_20251017_run4.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/random_20251017_run4.csv>) | 6602 | 70 | 4443525 | 128d2d68ccb82fc493127f0a179b2716aa131704e653218480ccbac0ede0455f |
| [square_20251017_run1.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/square_20251017_run1.csv>) | 6973 | 70 | 4144702 | 6f806b0c0310915bfd9fc790d8fceb4bbaaa26ef9d86613078d143416388715c |
| [square_20251017_run2.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/square_20251017_run2.csv>) | 2310 | 70 | 1529850 | bdaad3e9ec85ecb24d745873eec8cb5d660cf35cec908d660dfc4e72ef6e1cf0 |
| [square_20251017_run3.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/square_20251017_run3.csv>) | 2495 | 70 | 1648336 | 086ac262d5ef1167be1d8a388526eca7bee6479a4961292f1f971105370e39ac |
| [square_20251017_run4.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/square_20251017_run4.csv>) | 2499 | 70 | 1651671 | 82b1e968fd044dd81fa9bbb914d87bf842c31f2299961d4eca764a1468e832dc |
| [square_20251017_run5.csv](<C:/Users/Admin/Documents/ChatGPT/UAV/setup-fixes-2026-11-23/raw-idsia-dev/square_20251017_run5.csv>) | 2484 | 70 | 1638830 | 6edc71636d7d603d25261ee905eca3d40fbefefb1cc6f2dc92afb5b9a2af1322 |

<a id="m23"></a>
## 23. Phụ lục: tất cả ZIP trên D, SHA-256 và nhóm nội dung

| ZIP | Bytes | Members files | Loại | Member prefix(count) | SHA-256 |
|---|---|---|---|---|---|
| [drone-xsim.zip](<D:/uav-drone-project/drone-xsim.zip>) | 36563 | 23 | Source/output/archive — đọc member prefixes | README.md(1), adapters(5), envs(2), experiments(4), tests(3), xsim_core(8) | 8e0f2f85a38686ec3ebeeca7c94e6e991ee6d3c406b87bf72e7e9b52bcf6ecd8 |
| [drone-xsim_nb06_2026-11-22.zip](<D:/uav-drone-project/drone-xsim_nb06_2026-11-22.zip>) | 4281998 | 162 | Source/output/archive — đọc member prefixes | drone-xsim_nb06_2026-11-22(162) | 2defab704a770ce126f6cdf9ee9ea2a5eb47f8373ee0bc01f40eb27bd9ed5a7e |
| [nb04_outputs.zip](<D:/uav-drone-project/nb04_outputs.zip>) | 628090 | 30 | Source/output/archive — đọc member prefixes | 01_motor_layout_vs_pybullet.png(1), 02_freefall_hover.png(1), 03_motor_sign.png(1), 04_aero_effects.png(1), 05_pid_step.png(1), 06_circle_tracking.png(1), 07_mass_mismatch.png(1), 08_wind.png(1), 09_speed.png(1), sim_profile.json(1), summary.json(1), table_ang_v_frame_test.csv(1), table_circle_tracking.csv(1), table_controller_gains.csv(1), table_downwash.csv(1), table_drone_parameters.csv(1), table_enums.csv(1), table_freefall_hover.csv(1), table_ground_effect.csv(1), table_hover_episodes.csv(1), table_mass_mismatch.csv(1), table_modules.csv(1), table_motor_layout_vs_pybullet.csv(1), table_pid_step_metrics.csv(1), table_pybullet_vs_mujoco.csv(1), table_sign_vs_pybullet.csv(1), table_speed_benchmark.csv(1), table_state_vector_at_reset.csv(1), table_thrust_check.csv(1), table_wind.csv(1) | f6bf61ad32fd75b5c5262b4b6cf93f82bad3cc2933e8348ed489dfab4f91f0bd |
| [nb05_outputs (1).zip](<D:/uav-drone-project/nb05_outputs (1).zip>) | 604447 | 29 | Source/output/archive — đọc member prefixes | 05_crazyflow_outputs(29) | d4581b56e6bd2b6717d8e7f82694085eb9ebdac7cc69021e25abb607782d63b5 |
| [nb05_outputs.zip](<D:/uav-drone-project/nb05_outputs.zip>) | 591739 | 29 | Source/output/archive — đọc member prefixes | 05_crazyflow_outputs(29) | dcf89fef5a6357fe81adb322ddbd66920af0b8a95866efca3910e678bd882a7f |
| [nb06_outputs (1).zip](<D:/uav-drone-project/nb06_outputs (1).zip>) | 1458203 | 101 | Source/output/archive — đọc member prefixes | 06_xsim_outputs(101) | 2731fe67f1becd618ddda034e8c7a32803965f71b3fc0febfb2bf8a0e0704fcc |
| [nb06_outputs.zip](<D:/uav-drone-project/nb06_outputs.zip>) | 1356600 | 101 | Source/output/archive — đọc member prefixes | 06_xsim_outputs(101) | d763db02c27236fc4ebe11827f0e3a2dd3391030cf0130f142cf9f54d3c159d1 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_100000.zip>) | 175611 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 596dd39ad3152fee14f88cf3380830f6b76022def0284d94ec885f53aed9ea5c |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_150000.zip>) | 175627 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 863a7393036a8b4cd6956c4cbdab40cf7ed2cca7a7fd0c0f2333fc0e378d0bb9 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_50000.zip>) | 175542 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 9c4b47f1b3d40ed8707f35b9e85c3f7a32191a793fbfde80b716042e980f0629 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | ecb1401e7988cb7bbe4d9ceffab02b5f373cf15cacafc234a308b1039f8fefc0 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_100000.zip>) | 175595 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 4778bf40500deff5e429f5b2cbce4fedbd59d4e385bc3025a7b6101b442f1f6b |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_150000.zip>) | 175619 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | ee8caa37e7dfe6581a31048964f3e70923cc12cb92f2bfe9e9fb22941e227741 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_50000.zip>) | 175490 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 32a937606c72af55a41f2ac9b5e964b60abc52897eb819bade7587fc43e52d88 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/final.zip>) | 175625 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 56cfa1d02e8a13f399b66a07a059f50ca120a9035cdef295b0201119439937c0 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_100000.zip>) | 175595 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 601f4a67950e488f428ed670236738d7ce683ea0b7fa83cd260d51c210daabf9 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_150000.zip>) | 175627 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | b398d90f91fa300ab6a52edaa22f13b8ce1070b707422bf944c6e6ec1b9ee798 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_50000.zip>) | 175522 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | bff54f07670f3f353442267758c5a70627c7eeff7ac30040f923ed7eff2cf303 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 83425625efb60241e5ac70cc9728b919ee9d902d02da263aac59382d308651d6 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_100000.zip>) | 175607 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 0031b03477966951ba5f591441634b8a38c3d2ddb220e4fe22de1004de5845d4 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_150000.zip>) | 175623 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 144ad1df201b52122ba047acff98d16436c073ada3ea66a582be628f4b528a08 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_50000.zip>) | 175546 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | d00e0162b06976c718d60c9c3958399e3560fa0cdfae01a929f82d58937f38e2 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/final.zip>) | 175625 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | d1cadbe8d705e8a6698022930709ebffb76d6bc54cd4f4f98fdd8bdf135676ee |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_100000.zip>) | 175595 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 071b07d458d53a2ae362a315f8ef33bba727897186e2dbd2d61be85f1e95afca |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_150000.zip>) | 175627 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 333cc89e73c947886fed1c715f592fba0bc7f797c0e2ec14dbfd24b23b2c5761 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_50000.zip>) | 175534 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | d9afa04d286c9601484fc4ca65a5ab3b02b76d09abca8a3bb9c7311225b601d9 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 407b7673b14b5b43f3edf44a1d405f77f12e939852ba475116f5e4f656ad1a15 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_100000.zip>) | 175599 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | d83550a72555017a1a40901733909512189dd272cb920b75fadefa664964f813 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_150000.zip>) | 175620 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | ce5e9a4dd9f6b9db7612d929d6893a33fcbf5e76b5195407da5df2433add1ecc |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_20000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_20000.zip>) | 175496 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 26794ecbe9eb8fb8543ee18c3f3ae6ded86f8d770535047f313ba03cce6c856c |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_50000.zip>) | 175538 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 4e29632773e151d16300438245b61f7005b42216bc47c04cc08eb76fc950fa62 |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/final.zip>) | 175622 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 53ce0dcd9d2afd6239405652f3d7e49e434c7a89817f176e7998c609710eb1af |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 3b98e627dcd8915b9dcacfbd28c53d1575ec123c51e78b289975fbecc39ccc18 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/final.zip>) | 175625 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 27250777a08a3d04d9010079034792e6a433b7569cfd2a32ea04377e2fcb6c16 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/final.zip>) | 175493 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 5ae73cf78dd60cc2eddafefdf22413b03acdc9b616f5908b1186f34f9422059f |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/final.zip>) | 175621 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 7f2f72255e4ac614355495bb4818be08e1a59c140c07e377fd1f31c533162e15 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | c8a34ec72ea6e8ead55f8f3f43aca0962e5955c9d5a937c2b892a0ad8c28ad4e |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/final.zip>) | 175634 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 55b690a0d7dcf3967b10d69b5467a7e788ac5baf762b2d02a3ba1a196fc398d2 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | ecb1401e7988cb7bbe4d9ceffab02b5f373cf15cacafc234a308b1039f8fefc0 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/final.zip>) | 175625 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 56cfa1d02e8a13f399b66a07a059f50ca120a9035cdef295b0201119439937c0 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 83425625efb60241e5ac70cc9728b919ee9d902d02da263aac59382d308651d6 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/final.zip>) | 175625 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | d1cadbe8d705e8a6698022930709ebffb76d6bc54cd4f4f98fdd8bdf135676ee |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/final.zip>) | 175629 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 407b7673b14b5b43f3edf44a1d405f77f12e939852ba475116f5e4f656ad1a15 |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/final.zip>) | 175622 | 6 | SB3 saved model | _stable_baselines3_version(1), data(1), policy.optimizer.pth(1), policy.pth(1), pytorch_variables.pth(1), system_info.txt(1) | 53ce0dcd9d2afd6239405652f3d7e49e434c7a89817f176e7998c609710eb1af |
| [drone-paper-audit-2026-11-22/user-materials/drone-xsim.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/drone-xsim.zip>) | 36563 | 23 | Source/output/archive — đọc member prefixes | README.md(1), adapters(5), envs(2), experiments(4), tests(3), xsim_core(8) | 8e0f2f85a38686ec3ebeeca7c94e6e991ee6d3c406b87bf72e7e9b52bcf6ecd8 |
| [drone-paper-audit-2026-11-22/user-materials/drone-xsim_nb06_2026-11-22.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/drone-xsim_nb06_2026-11-22.zip>) | 4281998 | 162 | Source/output/archive — đọc member prefixes | drone-xsim_nb06_2026-11-22(162) | 2defab704a770ce126f6cdf9ee9ea2a5eb47f8373ee0bc01f40eb27bd9ed5a7e |
| [drone-paper-audit-2026-11-22/user-materials/nb04_outputs.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb04_outputs.zip>) | 628090 | 30 | Source/output/archive — đọc member prefixes | 01_motor_layout_vs_pybullet.png(1), 02_freefall_hover.png(1), 03_motor_sign.png(1), 04_aero_effects.png(1), 05_pid_step.png(1), 06_circle_tracking.png(1), 07_mass_mismatch.png(1), 08_wind.png(1), 09_speed.png(1), sim_profile.json(1), summary.json(1), table_ang_v_frame_test.csv(1), table_circle_tracking.csv(1), table_controller_gains.csv(1), table_downwash.csv(1), table_drone_parameters.csv(1), table_enums.csv(1), table_freefall_hover.csv(1), table_ground_effect.csv(1), table_hover_episodes.csv(1), table_mass_mismatch.csv(1), table_modules.csv(1), table_motor_layout_vs_pybullet.csv(1), table_pid_step_metrics.csv(1), table_pybullet_vs_mujoco.csv(1), table_sign_vs_pybullet.csv(1), table_speed_benchmark.csv(1), table_state_vector_at_reset.csv(1), table_thrust_check.csv(1), table_wind.csv(1) | f6bf61ad32fd75b5c5262b4b6cf93f82bad3cc2933e8348ed489dfab4f91f0bd |
| [drone-paper-audit-2026-11-22/user-materials/nb05_outputs (1).zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb05_outputs (1).zip>) | 604447 | 29 | Source/output/archive — đọc member prefixes | 05_crazyflow_outputs(29) | d4581b56e6bd2b6717d8e7f82694085eb9ebdac7cc69021e25abb607782d63b5 |
| [drone-paper-audit-2026-11-22/user-materials/nb05_outputs.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb05_outputs.zip>) | 591739 | 29 | Source/output/archive — đọc member prefixes | 05_crazyflow_outputs(29) | dcf89fef5a6357fe81adb322ddbd66920af0b8a95866efca3910e678bd882a7f |
| [drone-paper-audit-2026-11-22/user-materials/nb06_outputs (1).zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb06_outputs (1).zip>) | 1458203 | 101 | Source/output/archive — đọc member prefixes | 06_xsim_outputs(101) | 2731fe67f1becd618ddda034e8c7a32803965f71b3fc0febfb2bf8a0e0704fcc |
| [drone-paper-audit-2026-11-22/user-materials/nb06_outputs.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb06_outputs.zip>) | 1356600 | 101 | Source/output/archive — đọc member prefixes | 06_xsim_outputs(101) | d763db02c27236fc4ebe11827f0e3a2dd3391030cf0130f142cf9f54d3c159d1 |
| [knowledge-base/ket_qua_g1_va_kb_sim.zip](<D:/uav-drone-project/knowledge-base/ket_qua_g1_va_kb_sim.zip>) | 1419557 | 37 | Results/notebooks | chay_g1_va_kb_sim_outputs(3), da_chay(3), kb_atlas_outputs(7), kb_sim_crazyflow_outputs(12), kb_sim_mujoco_outputs(12) | 222c5976885922dc0210a94f2bfad2ff40ee6d150fc13e6c72f755304059b1e8 |
| [knowledge-base/v4/ket_qua_v4-2026-11-23.zip](<D:/uav-drone-project/knowledge-base/v4/ket_qua_v4-2026-11-23.zip>) | 9577035 | 129 | Results/notebooks | chay_g1_va_kb_sim_outputs(4), da_chay(6), kb_atlas_outputs(9), kb_data_idsia_outputs(31), kb_data_nanobench_outputs(43), kb_sim_crazyflow_outputs(12), kb_sim_mujoco_outputs(12), kb_sim_pybullet_outputs(12) | 0524f4d0324f88c05d0fd02b9b4d3a9af5ec008ef7098cc41753d636d94acacc |
| [lich_su/colab_truoc_v4/ket_qua_g1_va_kb_sim.zip](<D:/uav-drone-project/lich_su/colab_truoc_v4/ket_qua_g1_va_kb_sim.zip>) | 1416086 | 35 | Results/notebooks | chay_g1_va_kb_sim_outputs(1), da_chay(3), kb_atlas_outputs(7), kb_sim_crazyflow_outputs(12), kb_sim_mujoco_outputs(12) | 4728641794c628325aace9e586b0febcdab644f84e8b0dbb695aa5aebaeda827 |
| [lich_su/nb06/nb06_outputs_ban2.zip](<D:/uav-drone-project/lich_su/nb06/nb06_outputs_ban2.zip>) | 1458203 | 101 | Source/output/archive — đọc member prefixes | 06_xsim_outputs(101) | 2731fe67f1becd618ddda034e8c7a32803965f71b3fc0febfb2bf8a0e0704fcc |

Member names không chứng minh nội dung model/load được; các file chỉ kiểm ZIP structure trong lượt kiểm kê này. Nhiều weights ZIP là cùng nội dung được lưu ở các archive khác nhau.

<a id="m24"></a>
## 24. Phụ lục: chỉ mục toàn bộ file/folder trong snapshot D

Snapshot có **2,263 file**. Bảng theo directory dưới đây liệt kê các file đã thấy; size là bytes. Mỗi folder mở/đóng riêng để phần giải thích chính không bị chìm trong assets/hình. Link trỏ file thật, không trỏ vào ZIP virtual members. Folder không có file trực tiếp được liệt kê riêng, có thể vẫn chứa subfolder.

| Directory không có file trực tiếp | Số subdirectory | Trạng thái |
|---|---|---|
| [analysis](<D:/uav-drone-project/analysis>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives>) | 7 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/logs>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb05_outputs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb05_outputs (1)](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream>) | 7 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow/build](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow/build/bdist.win-amd64](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/bdist.win-amd64>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets>) | 3 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets>) | 3 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow/examples](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples>) | 6 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules>) | 6 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/aerial_gym_simulator](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/aerial_gym_simulator>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/crazyflie-firmware](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/crazyflie-firmware>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/diffaero](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/diffaero>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/drone-estimators](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/drone-estimators>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/flightmare](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/flightmare>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/gym-pybullet-drones](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/submodules/gym-pybullet-drones>) | 0 | Rỗng trong filesystem snapshot; không chứng minh dependency đã cài |
| [drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.github](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.github>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks>) | 5 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out>) | 3 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions>) | 5 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers>) | 10 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets>) | 1 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data>) | 2 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out>) | 3 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions>) | 5 | Có subfolder |
| [drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers>) | 10 | Có subfolder |
| [knowledge-base/outputs](<D:/uav-drone-project/knowledge-base/outputs>) | 4 | Có subfolder |

<details>
<summary>D root — 22 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_nanobench_eda.ipynb](<D:/uav-drone-project/01_nanobench_eda.ipynb>) | 3105842 | Notebook; xem execution summary trước khi dùng |
| [02_idsia_sysid_eda.ipynb](<D:/uav-drone-project/02_idsia_sysid_eda.ipynb>) | 1778449 | Notebook; xem execution summary trước khi dùng |
| [03_gym_pybullet_drones.ipynb](<D:/uav-drone-project/03_gym_pybullet_drones.ipynb>) | 792423 | Notebook; xem execution summary trước khi dùng |
| [04_mujoco_drones_gym (1).ipynb](<D:/uav-drone-project/04_mujoco_drones_gym (1).ipynb>) | 963634 | Notebook; xem execution summary trước khi dùng |
| [04_mujoco_drones_gym.ipynb](<D:/uav-drone-project/04_mujoco_drones_gym.ipynb>) | 42397 | Notebook; xem execution summary trước khi dùng |
| [05_crazyflow (1).ipynb](<D:/uav-drone-project/05_crazyflow (1).ipynb>) | 900407 | Notebook; xem execution summary trước khi dùng |
| [05_crazyflow.ipynb](<D:/uav-drone-project/05_crazyflow.ipynb>) | 46554 | Notebook; xem execution summary trước khi dùng |
| [06_xsim (2).ipynb](<D:/uav-drone-project/06_xsim (2).ipynb>) | 593846 | Notebook; xem execution summary trước khi dùng |
| [06_xsim_imple.ipynb](<D:/uav-drone-project/06_xsim_imple.ipynb>) | 609857 | Notebook; xem execution summary trước khi dùng |
| [07_p0_visualization.ipynb](<D:/uav-drone-project/07_p0_visualization.ipynb>) | 2056179 | Notebook; xem execution summary trước khi dùng |
| [DRONE_RL_HUONG_DAN_A_Z_CHO_PARTNER.md](<D:/uav-drone-project/DRONE_RL_HUONG_DAN_A_Z_CHO_PARTNER.md>) | 141465 | Tệp hỗ trợ; kiểm theo folder/README |
| [Drone RL cross-simulator thiết kế theo cơ chế vật lý (A–Z).docx](<D:/uav-drone-project/Drone RL cross-simulator thiết kế theo cơ chế vật lý (A–Z).docx>) | 115134 | Tệp hỗ trợ; kiểm theo folder/README |
| [Drone RL theo cơ chế lộ trình task A–Z.docx](<D:/uav-drone-project/Drone RL theo cơ chế lộ trình task A–Z.docx>) | 155824 | Tệp hỗ trợ; kiểm theo folder/README |
| [drone-rl-ai-research-project-blueprint.md](<D:/uav-drone-project/drone-rl-ai-research-project-blueprint.md>) | 91438 | Tệp hỗ trợ; kiểm theo folder/README |
| [drone-xsim.zip](<D:/uav-drone-project/drone-xsim.zip>) | 36563 | Archive/model ZIP; xem mục23 |
| [drone-xsim_nb06_2026-11-22.zip](<D:/uav-drone-project/drone-xsim_nb06_2026-11-22.zip>) | 4281998 | Archive/model ZIP; xem mục23 |
| [nb04_outputs.zip](<D:/uav-drone-project/nb04_outputs.zip>) | 628090 | Archive/model ZIP; xem mục23 |
| [nb05_outputs (1).zip](<D:/uav-drone-project/nb05_outputs (1).zip>) | 604447 | Archive/model ZIP; xem mục23 |
| [nb05_outputs.zip](<D:/uav-drone-project/nb05_outputs.zip>) | 591739 | Archive/model ZIP; xem mục23 |
| [nb06_outputs (1).zip](<D:/uav-drone-project/nb06_outputs (1).zip>) | 1458203 | Archive/model ZIP; xem mục23 |
| [nb06_outputs.zip](<D:/uav-drone-project/nb06_outputs.zip>) | 1356600 | Archive/model ZIP; xem mục23 |
| [smoke_test_5_materials.ipynb](<D:/uav-drone-project/smoke_test_5_materials.ipynb>) | 14585 | Notebook; xem execution summary trước khi dùng |

</details>

<details>
<summary>analysis/mechanism-design-v1 — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [MECHANISM_DESIGN_V1.html](<D:/uav-drone-project/analysis/mechanism-design-v1/MECHANISM_DESIGN_V1.html>) | 16469 | Thiết kế/phân tích; không tự được env runtime đọc |
| [README.txt](<D:/uav-drone-project/analysis/mechanism-design-v1/README.txt>) | 2444 | Thiết kế/phân tích; không tự được env runtime đọc |
| [build_mechanism_design.py](<D:/uav-drone-project/analysis/mechanism-design-v1/build_mechanism_design.py>) | 8526 | Thiết kế/phân tích; không tự được env runtime đọc |
| [manifest.json](<D:/uav-drone-project/analysis/mechanism-design-v1/manifest.json>) | 1102 | Thiết kế/phân tích; không tự được env runtime đọc |
| [mechanism-registry.json](<D:/uav-drone-project/analysis/mechanism-design-v1/mechanism-registry.json>) | 12902 | Thiết kế/phân tích; không tự được env runtime đọc |
| [render_mechanism_design.py](<D:/uav-drone-project/analysis/mechanism-design-v1/render_mechanism_design.py>) | 24139 | Thiết kế/phân tích; không tự được env runtime đọc |
| [trajectory-inventory.json](<D:/uav-drone-project/analysis/mechanism-design-v1/trajectory-inventory.json>) | 361371 | Thiết kế/phân tích; không tự được env runtime đọc |

</details>

<details>
<summary>analysis/mechanism-design-v1/raw-idsia-dev — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [multisine_20251017_run1.parquet](<D:/uav-drone-project/analysis/mechanism-design-v1/raw-idsia-dev/multisine_20251017_run1.parquet>) | 1201188 | Thiết kế/phân tích; không tự được env runtime đọc |

</details>

<details>
<summary>drone-paper-audit-2026-11-22 — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README_AUDIT.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/README_AUDIT.txt>) | 2652 | Tệp hỗ trợ; kiểm theo folder/README |
| [audit-results-manifest.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results-manifest.json>) | 5162 | Manifest/config/summary/log; đọc schema và provenance |
| [upstream-manifest.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream-manifest.json>) | 3848 | Manifest/config/summary/log; đọc schema và provenance |
| [user-manifest.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-manifest.json>) | 3877 | Manifest/config/summary/log; đọc schema và provenance |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/README.md>) | 4029 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim/adapters — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/__init__.py>) | 642 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [base.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/base.py>) | 3280 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [cf.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/cf.py>) | 4137 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [mj.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/mj.py>) | 6186 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [pyb.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/adapters/pyb.py>) | 4182 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim/envs — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/envs/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [xsim_gym.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/envs/xsim_gym.py>) | 5689 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim/experiments — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [evaluate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/evaluate.py>) | 1781 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [run_train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/run_train.py>) | 6676 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [xeval.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/experiments/xeval.py>) | 1978 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim/tests — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/tests/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [g1.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/tests/g1.py>) | 12453 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [parity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/tests/parity.py>) | 3160 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [closed_loop.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/closed_loop.py>) | 1883 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [conventions.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/conventions.py>) | 3502 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [params.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/params.py>) | 3043 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy_io.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/policy_io.py>) | 2521 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/mellinger.py>) | 10775 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [rate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim/xsim_core/controllers/rate.py>) | 1901 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/README.md>) | 4029 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/__init__.py>) | 642 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [base.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/base.py>) | 3280 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [cf.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/cf.py>) | 4167 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [mj.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/mj.py>) | 6168 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [pyb.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/adapters/pyb.py>) | 4182 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [xsim_gym.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/envs/xsim_gym.py>) | 5899 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [evaluate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/evaluate.py>) | 1781 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [run_train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/run_train.py>) | 6676 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [xeval.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/experiments/xeval.py>) | 2380 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [g1.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/g1.py>) | 12453 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [parity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/tests/parity.py>) | 3160 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [closed_loop.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/closed_loop.py>) | 1883 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [conventions.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/conventions.py>) | 3502 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [params.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/params.py>) | 3196 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy_io.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/policy_io.py>) | 2521 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/__init__.py>) | 0 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/mellinger.py>) | 10982 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [rate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/xsim_core/controllers/rate.py>) | 2530 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_b2_circle.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/01_b2_circle.png>) | 220325 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [02_p0_learning_curves.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/02_p0_learning_curves.png>) | 94174 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [g1_results.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/g1_results.json>) | 30717 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/summary.json>) | 2767 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_b2_mellinger.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/table_b2_mellinger.csv>) | 792 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_g1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/table_g1.csv>) | 11670 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_p0_results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/table_p0_results.csv>) | 692 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_xeval_crash.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/table_xeval_crash.csv>) | 512 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_xeval_success.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/table_xeval_success.csv>) | 512 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [xeval_src_tgt_val.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/xeval_src_tgt_val.json>) | 17247 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0 — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_100000.zip>) | 175611 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_150000.zip>) | 175627 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/ckpt_50000.zip>) | 175542 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/policy.npz>) | 52322 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/progress.json>) | 151 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/result.json>) | 4192 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_100000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/vecnorm_100000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_150000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/vecnorm_150000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_50000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/vecnorm_50000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/logs/seg0/progress.csv>) | 14906 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1092 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env1.monitor.csv>) | 1002 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1113 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env3.monitor.csv>) | 1206 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env4.monitor.csv>) | 1134 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1073 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env6.monitor.csv>) | 1175 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1255 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0 — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_100000.zip>) | 175595 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_150000.zip>) | 175619 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/ckpt_50000.zip>) | 175490 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/config.json>) | 869 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/final.zip>) | 175625 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/policy.npz>) | 52318 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/result.json>) | 4166 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_100000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/vecnorm_100000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_150000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/vecnorm_150000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_50000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/vecnorm_50000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/logs/seg0/progress.csv>) | 14754 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env0.monitor.csv>) | 1942 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env1.monitor.csv>) | 1987 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env2.monitor.csv>) | 2063 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env3.monitor.csv>) | 1950 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env4.monitor.csv>) | 1941 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env5.monitor.csv>) | 1919 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env6.monitor.csv>) | 1848 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/cf_conv_rpm_s0/monitor/env7.monitor.csv>) | 1898 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0 — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_100000.zip>) | 175595 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_150000.zip>) | 175627 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/ckpt_50000.zip>) | 175522 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/policy.npz>) | 52410 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/result.json>) | 4178 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_100000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/vecnorm_100000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_150000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/vecnorm_150000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_50000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/vecnorm_50000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/logs/seg0/progress.csv>) | 14889 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1086 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env1.monitor.csv>) | 1127 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1018 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env3.monitor.csv>) | 1103 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env4.monitor.csv>) | 1098 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1122 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env6.monitor.csv>) | 1060 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1130 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0 — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_100000.zip>) | 175607 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_150000.zip>) | 175623 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/ckpt_50000.zip>) | 175546 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/config.json>) | 869 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/final.zip>) | 175625 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/policy.npz>) | 52406 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/progress.json>) | 153 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/result.json>) | 4179 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_100000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/vecnorm_100000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_150000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/vecnorm_150000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_50000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/vecnorm_50000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/logs/seg0/progress.csv>) | 14857 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env0.monitor.csv>) | 1353 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env1.monitor.csv>) | 1373 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env2.monitor.csv>) | 1376 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env3.monitor.csv>) | 1318 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env4.monitor.csv>) | 1205 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env5.monitor.csv>) | 1299 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env6.monitor.csv>) | 1302 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/mj_conv_rpm_s0/monitor/env7.monitor.csv>) | 1374 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0 — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_100000.zip>) | 175595 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_150000.zip>) | 175627 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/ckpt_50000.zip>) | 175534 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/config.json>) | 871 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/policy.npz>) | 52406 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/progress.json>) | 151 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/result.json>) | 4168 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_100000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/vecnorm_100000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_150000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/vecnorm_150000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_50000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/vecnorm_50000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/logs/seg0/progress.csv>) | 14952 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1010 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env1.monitor.csv>) | 981 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1007 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env3.monitor.csv>) | 1031 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env4.monitor.csv>) | 983 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1029 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env6.monitor.csv>) | 936 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1056 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0 — 14 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ckpt_100000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_100000.zip>) | 175599 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_150000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_150000.zip>) | 175620 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_20000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_20000.zip>) | 175496 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [ckpt_50000.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/ckpt_50000.zip>) | 175538 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/final.zip>) | 175622 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/policy.npz>) | 52402 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/progress.json>) | 227 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/result.json>) | 4182 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_100000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/vecnorm_100000.pkl>) | 3165 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_150000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/vecnorm_150000.pkl>) | 3165 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_20000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/vecnorm_20000.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_50000.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/vecnorm_50000.pkl>) | 3165 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/vecnorm_final.pkl>) | 3165 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/logs/seg0/progress.csv>) | 1942 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/logs/seg1 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/logs/seg1/progress.csv>) | 12826 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env0.monitor.csv>) | 1409 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env1.monitor.csv>) | 1351 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env2.monitor.csv>) | 1345 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env3.monitor.csv>) | 1367 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env4.monitor.csv>) | 1374 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env5.monitor.csv>) | 1462 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env6.monitor.csv>) | 1423 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/pyb_conv_rpm_s0/monitor/env7.monitor.csv>) | 1405 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb04_outputs — 30 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_motor_layout_vs_pybullet.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/01_motor_layout_vs_pybullet.png>) | 72287 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [02_freefall_hover.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/02_freefall_hover.png>) | 68736 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [03_motor_sign.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/03_motor_sign.png>) | 30092 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [04_aero_effects.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/04_aero_effects.png>) | 161167 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [05_pid_step.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/05_pid_step.png>) | 106183 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [06_circle_tracking.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/06_circle_tracking.png>) | 112859 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [07_mass_mismatch.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/07_mass_mismatch.png>) | 57248 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [08_wind.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/08_wind.png>) | 50434 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [09_speed.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/09_speed.png>) | 30277 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [sim_profile.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/sim_profile.json>) | 1454 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/summary.json>) | 2916 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_ang_v_frame_test.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_ang_v_frame_test.csv>) | 58 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_circle_tracking.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_circle_tracking.csv>) | 210 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_controller_gains.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_controller_gains.csv>) | 532 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_downwash.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_downwash.csv>) | 471 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_drone_parameters.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_drone_parameters.csv>) | 724 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_enums.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_enums.csv>) | 176 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_freefall_hover.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_freefall_hover.csv>) | 101 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_ground_effect.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_ground_effect.csv>) | 178 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_hover_episodes.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_hover_episodes.csv>) | 216 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_mass_mismatch.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_mass_mismatch.csv>) | 114 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_modules.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_modules.csv>) | 1678 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_motor_layout_vs_pybullet.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_motor_layout_vs_pybullet.csv>) | 278 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_pid_step_metrics.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_pid_step_metrics.csv>) | 206 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_pybullet_vs_mujoco.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_pybullet_vs_mujoco.csv>) | 311 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_sign_vs_pybullet.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_sign_vs_pybullet.csv>) | 205 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_speed_benchmark.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_speed_benchmark.csv>) | 465 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_state_vector_at_reset.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_state_vector_at_reset.csv>) | 148 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_thrust_check.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_thrust_check.csv>) | 87 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_wind.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb04_outputs/table_wind.csv>) | 86 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs — 29 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_thrust_curves.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/01_thrust_curves.png>) | 153548 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [02_rotor_dynamics.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/02_rotor_dynamics.png>) | 98153 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [03_hover_spinup.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/03_hover_spinup.png>) | 39803 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [04_motor_sign.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/04_motor_sign.png>) | 30275 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [05_dynamics_models.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/05_dynamics_models.png>) | 103108 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [06_mellinger_step_circle.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/06_mellinger_step_circle.png>) | 109523 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [07_mass_mismatch.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/07_mass_mismatch.png>) | 49198 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [08_speed_vs_worlds.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/08_speed_vs_worlds.png>) | 31668 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [09_gradient.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/09_gradient.png>) | 37491 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [sim_profile.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/sim_profile.json>) | 1137 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/summary.json>) | 2902 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_ang_vel_frame_test.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_ang_vel_frame_test.csv>) | 59 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_circle_3way.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_circle_3way.csv>) | 185 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_control_recommended_freq.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_control_recommended_freq.csv>) | 120 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_dataset_links.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_dataset_links.csv>) | 273 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_dynamics_models.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_dynamics_models.csv>) | 128 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_enums.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_enums.csv>) | 226 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_first_principles_params.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_first_principles_params.csv>) | 536 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_gym_envs.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_gym_envs.csv>) | 166 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_hover_spinup.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_hover_spinup.csv>) | 112 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_mass_mismatch.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_mass_mismatch.csv>) | 92 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_modules.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_modules.csv>) | 989 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_motor_layout_3_sims.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_motor_layout_3_sims.csv>) | 260 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_rotor_time_constants.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_rotor_time_constants.csv>) | 105 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_sign_vs_pybullet.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_sign_vs_pybullet.csv>) | 217 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_so_rpy_attitude_dynamics.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_so_rpy_attitude_dynamics.csv>) | 287 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_speed_vs_worlds.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_speed_vs_worlds.csv>) | 191 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_step_metrics.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_step_metrics.csv>) | 59 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_three_simulators.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs (1)/05_crazyflow_outputs/table_three_simulators.csv>) | 479 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs — 29 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_thrust_curves.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/01_thrust_curves.png>) | 153548 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [02_rotor_dynamics.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/02_rotor_dynamics.png>) | 98153 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [03_hover_spinup.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/03_hover_spinup.png>) | 39803 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [04_motor_sign.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/04_motor_sign.png>) | 30275 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [05_dynamics_models.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/05_dynamics_models.png>) | 103108 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [06_mellinger_step_circle.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/06_mellinger_step_circle.png>) | 109523 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [07_mass_mismatch.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/07_mass_mismatch.png>) | 49198 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [08_speed_vs_worlds.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/08_speed_vs_worlds.png>) | 30969 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [09_gradient.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/09_gradient.png>) | 26860 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [sim_profile.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/sim_profile.json>) | 1137 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/summary.json>) | 2825 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_ang_vel_frame_test.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_ang_vel_frame_test.csv>) | 59 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_circle_3way.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_circle_3way.csv>) | 185 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_control_recommended_freq.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_control_recommended_freq.csv>) | 120 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_dataset_links.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_dataset_links.csv>) | 273 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_dynamics_models.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_dynamics_models.csv>) | 128 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_enums.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_enums.csv>) | 226 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_first_principles_params.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_first_principles_params.csv>) | 536 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_gym_envs.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_gym_envs.csv>) | 165 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_hover_spinup.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_hover_spinup.csv>) | 82 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_mass_mismatch.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_mass_mismatch.csv>) | 92 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_modules.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_modules.csv>) | 989 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_motor_layout_3_sims.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_motor_layout_3_sims.csv>) | 260 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_rotor_time_constants.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_rotor_time_constants.csv>) | 105 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_sign_vs_pybullet.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_sign_vs_pybullet.csv>) | 217 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_so_rpy_attitude_dynamics.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_so_rpy_attitude_dynamics.csv>) | 287 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_speed_vs_worlds.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_speed_vs_worlds.csv>) | 192 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_step_metrics.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_step_metrics.csv>) | 59 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_three_simulators.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb05_outputs/05_crazyflow_outputs/table_three_simulators.csv>) | 479 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_b2_circle.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/01_b2_circle.png>) | 220325 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [02_p0_learning_curves.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/02_p0_learning_curves.png>) | 94174 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [g1_results.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/g1_results.json>) | 30717 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/summary.json>) | 2767 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_b2_mellinger.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/table_b2_mellinger.csv>) | 792 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_g1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/table_g1.csv>) | 11670 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_p0_results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/table_p0_results.csv>) | 692 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_xeval_crash.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/table_xeval_crash.csv>) | 512 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_xeval_success.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/table_xeval_success.csv>) | 512 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [xeval_src_tgt_val.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/xeval_src_tgt_val.json>) | 17247 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/policy.npz>) | 52322 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/progress.json>) | 151 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/result.json>) | 4192 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs/seg0/progress.csv>) | 14906 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1092 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env1.monitor.csv>) | 1002 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1113 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env3.monitor.csv>) | 1206 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env4.monitor.csv>) | 1134 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1073 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env6.monitor.csv>) | 1175 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1255 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/config.json>) | 869 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/final.zip>) | 175625 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/policy.npz>) | 52318 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/result.json>) | 4166 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/logs/seg0/progress.csv>) | 14754 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env0.monitor.csv>) | 1942 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env1.monitor.csv>) | 1987 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env2.monitor.csv>) | 2063 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env3.monitor.csv>) | 1950 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env4.monitor.csv>) | 1941 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env5.monitor.csv>) | 1919 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env6.monitor.csv>) | 1848 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env7.monitor.csv>) | 1898 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/policy.npz>) | 52410 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/result.json>) | 4178 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs/seg0/progress.csv>) | 14889 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1086 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env1.monitor.csv>) | 1127 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1018 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env3.monitor.csv>) | 1103 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env4.monitor.csv>) | 1098 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1122 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env6.monitor.csv>) | 1060 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1130 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/config.json>) | 869 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/final.zip>) | 175625 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/policy.npz>) | 52406 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/progress.json>) | 153 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/result.json>) | 4179 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/logs/seg0/progress.csv>) | 14857 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env0.monitor.csv>) | 1353 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env1.monitor.csv>) | 1373 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env2.monitor.csv>) | 1376 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env3.monitor.csv>) | 1318 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env4.monitor.csv>) | 1205 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env5.monitor.csv>) | 1299 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env6.monitor.csv>) | 1302 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env7.monitor.csv>) | 1374 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/config.json>) | 871 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/policy.npz>) | 52406 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/progress.json>) | 151 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/result.json>) | 4168 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs/seg0/progress.csv>) | 14952 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1010 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env1.monitor.csv>) | 981 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1007 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env3.monitor.csv>) | 1031 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env4.monitor.csv>) | 983 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1029 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env6.monitor.csv>) | 936 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1056 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/final.zip>) | 175622 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/policy.npz>) | 52402 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/progress.json>) | 227 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/result.json>) | 4182 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/vecnorm_final.pkl>) | 3165 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg0/progress.csv>) | 1942 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg1 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg1/progress.csv>) | 12826 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env0.monitor.csv>) | 1409 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env1.monitor.csv>) | 1351 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env2.monitor.csv>) | 1345 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env3.monitor.csv>) | 1367 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env4.monitor.csv>) | 1374 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env5.monitor.csv>) | 1462 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env6.monitor.csv>) | 1423 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs (1)/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env7.monitor.csv>) | 1405 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_b2_circle.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/01_b2_circle.png>) | 126286 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [02_p0_learning_curves.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/02_p0_learning_curves.png>) | 71627 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [g1_results.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/g1_results.json>) | 28999 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/summary.json>) | 2792 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_b2_mellinger.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/table_b2_mellinger.csv>) | 791 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_g1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/table_g1.csv>) | 10798 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_p0_results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/table_p0_results.csv>) | 676 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_xeval_crash.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/table_xeval_crash.csv>) | 140 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [table_xeval_success.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/table_xeval_success.csv>) | 140 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [xeval_src_val.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/xeval_src_val.json>) | 4115 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/policy.npz>) | 52254 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/result.json>) | 4195 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/logs/seg0/progress.csv>) | 14916 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1036 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env1.monitor.csv>) | 990 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env2.monitor.csv>) | 1037 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env3.monitor.csv>) | 999 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env4.monitor.csv>) | 1116 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env5.monitor.csv>) | 948 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env6.monitor.csv>) | 938 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1070 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/config.json>) | 869 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/final.zip>) | 175625 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/policy.npz>) | 52250 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/progress.json>) | 151 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/result.json>) | 4177 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/logs/seg0/progress.csv>) | 14793 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env0.monitor.csv>) | 1701 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env1.monitor.csv>) | 1840 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env2.monitor.csv>) | 1896 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env3.monitor.csv>) | 1736 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env4.monitor.csv>) | 1777 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env5.monitor.csv>) | 1746 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env6.monitor.csv>) | 1803 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/cf_conv_rpm_s0/monitor/env7.monitor.csv>) | 1590 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/final.zip>) | 175493 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/policy.npz>) | 52454 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/progress.json>) | 150 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/result.json>) | 3768 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/logs/seg0/progress.csv>) | 14720 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env0.monitor.csv>) | 6361 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env1.monitor.csv>) | 6434 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env2.monitor.csv>) | 6208 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env3.monitor.csv>) | 6249 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env4.monitor.csv>) | 6365 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env5.monitor.csv>) | 6162 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env6.monitor.csv>) | 6173 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_ctbr_s0/monitor/env7.monitor.csv>) | 6343 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/config.json>) | 869 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/final.zip>) | 175621 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/policy.npz>) | 52450 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/result.json>) | 4177 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/logs/seg0/progress.csv>) | 14914 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env0.monitor.csv>) | 1459 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env1.monitor.csv>) | 1396 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env2.monitor.csv>) | 1418 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env3.monitor.csv>) | 1483 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env4.monitor.csv>) | 1374 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env5.monitor.csv>) | 1389 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env6.monitor.csv>) | 1415 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/mj_conv_rpm_s0/monitor/env7.monitor.csv>) | 1469 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/config.json>) | 871 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/final.zip>) | 175629 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/policy.npz>) | 52338 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/progress.json>) | 152 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/result.json>) | 4173 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/vecnorm_final.pkl>) | 3097 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/logs/seg0/progress.csv>) | 14871 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env0.monitor.csv>) | 1006 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env1.monitor.csv>) | 1025 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env2.monitor.csv>) | 945 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env3.monitor.csv>) | 976 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env4.monitor.csv>) | 975 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env5.monitor.csv>) | 1004 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env6.monitor.csv>) | 980 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_ctbr_s0/monitor/env7.monitor.csv>) | 1049 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0 — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [config.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/config.json>) | 870 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [final.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/final.zip>) | 175634 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [policy.npz](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/policy.npz>) | 52334 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [progress.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/progress.json>) | 229 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [result.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/result.json>) | 4171 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [vecnorm_final.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/vecnorm_final.pkl>) | 3165 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg0 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg0/progress.csv>) | 1920 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg1 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [progress.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/logs/seg1/progress.csv>) | 12845 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [env0.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env0.monitor.csv>) | 1471 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env1.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env1.monitor.csv>) | 1310 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env2.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env2.monitor.csv>) | 1293 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env3.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env3.monitor.csv>) | 1249 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env4.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env4.monitor.csv>) | 1313 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env5.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env5.monitor.csv>) | 1357 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env6.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env6.monitor.csv>) | 1371 | Snapshot lịch sử đã giải nén; không phải source v4 |
| [env7.monitor.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/archives/nb06_outputs/06_xsim_outputs/runs/pyb_conv_rpm_s0/monitor/env7.monitor.csv>) | 1377 | Snapshot lịch sử đã giải nén; không phải source v4 |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/audit-results — 34 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [AUDIT_REPORT.html](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/AUDIT_REPORT.html>) | 21510 | Bằng chứng hoặc script kiểm độc lập |
| [BENCHMARK_SCORECARD.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/BENCHMARK_SCORECARD.txt>) | 4251 | Bằng chứng hoặc script kiểm độc lập |
| [ZIP_RECHECK.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/ZIP_RECHECK.txt>) | 2078 | Bằng chứng hoặc script kiểm độc lập |
| [benchmark-scorecard.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/benchmark-scorecard.json>) | 8956 | Bằng chứng hoặc script kiểm độc lập |
| [build_audit_report.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/build_audit_report.py>) | 21372 | Bằng chứng hoặc script kiểm độc lập |
| [build_benchmark_scorecard.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/build_benchmark_scorecard.py>) | 6542 | Bằng chứng hoặc script kiểm độc lập |
| [crazyflow-2606.01478v3.pdf.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/crazyflow-2606.01478v3.pdf.txt>) | 122826 | Bằng chứng hoặc script kiểm độc lập |
| [crazyflow-table1.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/crazyflow-table1.png>) | 288093 | Bằng chứng hoặc script kiểm độc lập |
| [fetch_audit_sources.ps1](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/fetch_audit_sources.ps1>) | 2325 | Bằng chứng hoặc script kiểm độc lập |
| [finalize_paper_audit.ps1](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/finalize_paper_audit.ps1>) | 6724 | Bằng chứng hoặc script kiểm độc lập |
| [findings.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/findings.json>) | 9382 | Bằng chứng hoặc script kiểm độc lập |
| [idsia-2512.14450.pdf.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/idsia-2512.14450.pdf.txt>) | 64980 | Bằng chứng hoặc script kiểm độc lập |
| [idsia-independent.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/idsia-independent.json>) | 1315 | Bằng chứng hoặc script kiểm độc lập |
| [independent_audit.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/independent_audit.py>) | 15663 | Bằng chứng hoặc script kiểm độc lập |
| [lag-diagnostic.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/lag-diagnostic.json>) | 13200 | Bằng chứng hoặc script kiểm độc lập |
| [mujoco-2606.08039v1.pdf.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/mujoco-2606.08039v1.pdf.txt>) | 41198 | Bằng chứng hoặc script kiểm độc lập |
| [mujoco-page-14.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/mujoco-page-14.png>) | 260462 | Bằng chứng hoặc script kiểm độc lập |
| [mujoco-page-15.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/mujoco-page-15.png>) | 218190 | Bằng chứng hoặc script kiểm độc lập |
| [nanobench-2603.09908.pdf.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/nanobench-2603.09908.pdf.txt>) | 45945 | Bằng chứng hoặc script kiểm độc lập |
| [nanobench-independent.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/nanobench-independent.json>) | 17622 | Bằng chứng hoặc script kiểm độc lập |
| [paper-2103.02142.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/paper-2103.02142.txt>) | 5078 | Bằng chứng hoặc script kiểm độc lập |
| [paper-2512.14450.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/paper-2512.14450.txt>) | 56202 | Bằng chứng hoặc script kiểm độc lập |
| [paper-2603.09908.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/paper-2603.09908.txt>) | 54470 | Bằng chứng hoặc script kiểm độc lập |
| [paper-2606.01478v3.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/paper-2606.01478v3.txt>) | 100731 | Bằng chứng hoặc script kiểm độc lập |
| [paper-2606.08039v1.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/paper-2606.08039v1.txt>) | 45129 | Bằng chứng hoặc script kiểm độc lập |
| [prepare_paper_audit.ps1](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/prepare_paper_audit.ps1>) | 4114 | Bằng chứng hoặc script kiểm độc lập |
| [pybullet-2103.02142v3.pdf.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/pybullet-2103.02142v3.pdf.txt>) | 41839 | Bằng chứng hoặc script kiểm độc lập |
| [recheck_zip.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/recheck_zip.py>) | 8720 | Bằng chứng hoặc script kiểm độc lập |
| [runtime-cf.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/runtime-cf.json>) | 9723 | Bằng chứng hoặc script kiểm độc lập |
| [runtime-mj.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/runtime-mj.json>) | 10308 | Bằng chứng hoặc script kiểm độc lập |
| [runtime-versions.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/runtime-versions.json>) | 484 | Bằng chứng hoặc script kiểm độc lập |
| [static.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/static.json>) | 8769 | Bằng chứng hoặc script kiểm độc lập |
| [zip-recheck-numpy.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/zip-recheck-numpy.json>) | 10727 | Bằng chứng hoặc script kiểm độc lập |
| [zip-recheck-sb3.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/audit-results/zip-recheck-sb3.json>) | 3988 | Bằng chứng hoặc script kiểm độc lập |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/papers — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [crazyflow-2606.01478v3.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/papers/crazyflow-2606.01478v3.pdf>) | 16220053 | Hình/media/paper/report; không tự là raw samples |
| [idsia-2512.14450.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/papers/idsia-2512.14450.pdf>) | 9493894 | Hình/media/paper/report; không tự là raw samples |
| [manifest.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/papers/manifest.json>) | 1265 | Manifest/config/summary/log; đọc schema và provenance |
| [mujoco-2606.08039v1.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/papers/mujoco-2606.08039v1.pdf>) | 1785098 | Hình/media/paper/report; không tự là raw samples |
| [nanobench-2603.09908.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/papers/nanobench-2603.09908.pdf>) | 3009646 | Hình/media/paper/report; không tự là raw samples |
| [pybullet-2103.02142v3.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/papers/pybullet-2103.02142v3.pdf>) | 2106060 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/.gitignore>) | 159 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/README.md>) | 6697 | Tệp hỗ trợ; kiểm theo folder/README |
| [pyproject.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/pyproject.toml>) | 929 | Packaging/dependency config |
| [render_demos.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/render_demos.py>) | 13050 | Module/script; xem symbols và source để biết call path |
| [render_demos2.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/render_demos2.py>) | 15543 | Module/script; xem symbols và source để biết call path |
| [setup.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/setup.py>) | 744 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [domain_randomization.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/domain_randomization.gif>) | 5141012 | Hình/media/paper/report; không tự là raw samples |
| [formation.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/formation.gif>) | 7692288 | Hình/media/paper/report; không tự là raw samples |
| [hover.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/hover.gif>) | 3247312 | Hình/media/paper/report; không tự là raw samples |
| [hover_fixed.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/hover_fixed.gif>) | 7227434 | Hình/media/paper/report; không tự là raw samples |
| [hover_fpv.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/hover_fpv.gif>) | 3379145 | Hình/media/paper/report; không tự là raw samples |
| [hover_track.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/hover_track.gif>) | 5347067 | Hình/media/paper/report; không tự là raw samples |
| [multi_drone.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/multi_drone.gif>) | 5789295 | Hình/media/paper/report; không tự là raw samples |
| [obstacles.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/obstacles.gif>) | 14824630 | Hình/media/paper/report; không tự là raw samples |
| [obstacles_cluttered.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/obstacles_cluttered.gif>) | 11136591 | Hình/media/paper/report; không tự là raw samples |
| [vertical_circle.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/vertical_circle.gif>) | 26456880 | Hình/media/paper/report; không tự là raw samples |
| [vertical_circle_front.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/vertical_circle_front.gif>) | 15427247 | Hình/media/paper/report; không tự là raw samples |
| [wind.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/wind.gif>) | 7935782 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [domain_randomization_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/domain_randomization_frame.png>) | 40782 | Hình/media/paper/report; không tự là raw samples |
| [formation_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/formation_frame.png>) | 95208 | Hình/media/paper/report; không tự là raw samples |
| [hover_fixed_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/hover_fixed_frame.png>) | 103213 | Hình/media/paper/report; không tự là raw samples |
| [hover_fpv_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/hover_fpv_frame.png>) | 38236 | Hình/media/paper/report; không tự là raw samples |
| [hover_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/hover_frame.png>) | 179197 | Hình/media/paper/report; không tự là raw samples |
| [hover_track_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/hover_track_frame.png>) | 53836 | Hình/media/paper/report; không tự là raw samples |
| [multi_drone_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/multi_drone_frame.png>) | 151018 | Hình/media/paper/report; không tự là raw samples |
| [obstacles_cluttered_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/obstacles_cluttered_frame.png>) | 165695 | Hình/media/paper/report; không tự là raw samples |
| [obstacles_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/obstacles_frame.png>) | 133150 | Hình/media/paper/report; không tự là raw samples |
| [wind_frame.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/demo_gifs/frames/wind_frame.png>) | 55884 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/gym_mujoco_drones.egg-info — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [PKG-INFO](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/gym_mujoco_drones.egg-info/PKG-INFO>) | 7324 | Tệp hỗ trợ; kiểm theo folder/README |
| [SOURCES.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/gym_mujoco_drones.egg-info/SOURCES.txt>) | 338 | Tệp hỗ trợ; kiểm theo folder/README |
| [dependency_links.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/gym_mujoco_drones.egg-info/dependency_links.txt>) | 2 | Tệp hỗ trợ; kiểm theo folder/README |
| [requires.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/gym_mujoco_drones.egg-info/requires.txt>) | 325 | Tệp hỗ trợ; kiểm theo folder/README |
| [top_level.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/gym_mujoco_drones.egg-info/top_level.txt>) | 2 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/__init__.py>) | 897 | Khởi tạo namespace hoặc re-export API |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2 — 40 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/LICENSE>) | 1091 | Model/geometry/asset và cấu hình drone |
| [cf2_0.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_0.obj>) | 362281 | Model/geometry/asset và cấu hình drone |
| [cf2_1.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_1.obj>) | 6620 | Model/geometry/asset và cấu hình drone |
| [cf2_2.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_2.obj>) | 345174 | Model/geometry/asset và cấu hình drone |
| [cf2_3.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_3.obj>) | 2060 | Model/geometry/asset và cấu hình drone |
| [cf2_4.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_4.obj>) | 63204 | Model/geometry/asset và cấu hình drone |
| [cf2_5.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_5.obj>) | 137229 | Model/geometry/asset và cấu hình drone |
| [cf2_6.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_6.obj>) | 173306 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_0.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_0.obj>) | 1568 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_1.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_1.obj>) | 1720 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_10.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_10.obj>) | 1262 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_11.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_11.obj>) | 553 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_12.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_12.obj>) | 548 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_13.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_13.obj>) | 743 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_14.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_14.obj>) | 714 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_15.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_15.obj>) | 742 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_16.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_16.obj>) | 883 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_17.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_17.obj>) | 670 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_18.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_18.obj>) | 1457 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_19.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_19.obj>) | 1115 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_2.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_2.obj>) | 1361 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_20.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_20.obj>) | 1042 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_21.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_21.obj>) | 1053 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_22.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_22.obj>) | 820 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_23.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_23.obj>) | 1304 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_24.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_24.obj>) | 1686 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_25.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_25.obj>) | 743 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_26.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_26.obj>) | 1117 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_27.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_27.obj>) | 1128 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_28.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_28.obj>) | 424 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_29.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_29.obj>) | 424 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_3.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_3.obj>) | 1249 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_30.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_30.obj>) | 685 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_31.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_31.obj>) | 428 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_4.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_4.obj>) | 1272 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_5.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_5.obj>) | 870 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_6.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_6.obj>) | 1243 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_7.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_7.obj>) | 804 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_8.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_8.obj>) | 995 | Model/geometry/asset và cấu hình drone |
| [cf2_collision_9.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2/cf2_collision_9.obj>) | 555 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [TEST.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/TEST.md>) | 7552 | Kiểm thử/evaluation theo workflow của repo |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/__init__.py>) | 324 | Công cụ benchmark/calibration upstream |
| [_common.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/_common.py>) | 5121 | Công cụ benchmark/calibration upstream |
| [baseline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/baseline.py>) | 10532 | Công cụ benchmark/calibration upstream |
| [calibrate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/calibrate.py>) | 8136 | Công cụ benchmark/calibration upstream |
| [compare.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/compare.py>) | 9597 | Công cụ benchmark/calibration upstream |
| [env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/env.py>) | 8416 | Công cụ benchmark/calibration upstream |
| [verify.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/bench/verify.py>) | 13610 | Công cụ benchmark/calibration upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control/__init__.py>) | 133 | Controller, mixer hoặc đổi cấp lệnh |
| [dsl_pid_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control/dsl_pid_control.py>) | 3731 | Controller, mixer hoặc đổi cấp lệnh |
| [pid_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/control/pid_control.py>) | 8427 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/__init__.py>) | 466 | Environment/task interface |
| [base_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/base_aviary.py>) | 50240 | Environment/task interface |
| [fly_through_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/fly_through_aviary.py>) | 4749 | Environment/task interface |
| [formation_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/formation_aviary.py>) | 6029 | Environment/task interface |
| [hover_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/hover_aviary.py>) | 5265 | Environment/task interface |
| [multi_agent_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/multi_agent_aviary.py>) | 6510 | Environment/task interface |
| [multi_hover_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/multi_hover_aviary.py>) | 4766 | Environment/task interface |
| [race_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/race_aviary.py>) | 5029 | Environment/task interface |
| [velocity_aviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/velocity_aviary.py>) | 3470 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/__init__.py>) | 0 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/downwash.py>) | 2391 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [learn.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/learn.py>) | 4638 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [pid.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/pid.py>) | 5629 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [play.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/play.py>) | 2850 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [train_all_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/train_all_envs.py>) | 3536 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [train_rl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/examples/train_rl.py>) | 1707 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/rendering — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/rendering/__init__.py>) | 548 | Khởi tạo namespace hoặc re-export API |
| [shared.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/rendering/shared.py>) | 9341 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [test_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_control.py>) | 3315 | Kiểm thử/evaluation theo workflow của repo |
| [test_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_envs.py>) | 4313 | Kiểm thử/evaluation theo workflow của repo |
| [test_features.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_features.py>) | 8688 | Kiểm thử/evaluation theo workflow của repo |
| [test_multi_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/tests/test_multi_agent.py>) | 886 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils/__init__.py>) | 156 | Tiện ích dữ liệu/metric/plot/geometry |
| [enums.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils/enums.py>) | 1590 | Tiện ích dữ liệu/metric/plot/geometry |
| [logger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/utils/logger.py>) | 7117 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vec — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vec/__init__.py>) | 163 | Khởi tạo namespace hoặc re-export API |
| [shared_render_vec.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vec/shared_render_vec.py>) | 15028 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vectorized — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/vectorized/__init__.py>) | 14434 | Khởi tạo namespace hoặc re-export API |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/__init__.py>) | 7685 | Khởi tạo namespace hoặc re-export API |
| [curriculum.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/curriculum.py>) | 5628 | Module/script; xem symbols và source để biết call path |
| [obstacles.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/obstacles.py>) | 12181 | Module/script; xem symbols và source để biết call path |
| [wind.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/wind.py>) | 9020 | Module/script; xem symbols và source để biết call path |
| [wind_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/MuJoCo-drones-gym/multi_drone_mujoco/wrappers/wind_wrapper.py>) | 3311 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitattributes](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.gitattributes>) | 124 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.gitignore>) | 516 | Tệp hỗ trợ; kiểm theo folder/README |
| [CITATION.cff](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/CITATION.cff>) | 1254 | Tệp hỗ trợ; kiểm theo folder/README |
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/LICENSE>) | 1096 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/README.md>) | 4825 | Tệp hỗ trợ; kiểm theo folder/README |
| [SKILL.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/SKILL.md>) | 5817 | Tệp hỗ trợ; kiểm theo folder/README |
| [pixi.lock](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/pixi.lock>) | 614706 | Tệp hỗ trợ; kiểm theo folder/README |
| [properdocs.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/properdocs.yml>) | 4945 | Metadata/model/config; kiểm consumer và đơn vị |
| [pyproject.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/pyproject.toml>) | 8074 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/.devcontainer — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [Dockerfile](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.devcontainer/Dockerfile>) | 2341 | Tệp hỗ trợ; kiểm theo folder/README |
| [devcontainer.linux.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.devcontainer/devcontainer.linux.json>) | 2530 | Manifest/config/summary/log; đọc schema và provenance |
| [devcontainer.wsl2.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.devcontainer/devcontainer.wsl2.json>) | 2969 | Manifest/config/summary/log; đọc schema và provenance |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/.github — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [CODEOWNERS](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.github/CODEOWNERS>) | 550 | Tệp hỗ trợ; kiểm theo folder/README |
| [copilot-instructions.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.github/copilot-instructions.md>) | 375 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/.github/workflows — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [docs.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.github/workflows/docs.yml>) | 1420 | Metadata/model/config; kiểm consumer và đơn vị |
| [fuzzing.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.github/workflows/fuzzing.yml>) | 569 | Metadata/model/config; kiểm consumer và đơn vị |
| [ruff.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.github/workflows/ruff.yml>) | 397 | Metadata/model/config; kiểm consumer và đơn vị |
| [testing.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/.github/workflows/testing.yml>) | 1186 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [compile.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/compile.py>) | 1327 | Công cụ benchmark/calibration upstream |
| [main.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/main.py>) | 10499 | Công cụ benchmark/calibration upstream |
| [op_count.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/op_count.py>) | 574 | Công cụ benchmark/calibration upstream |
| [performance.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/performance.py>) | 2806 | Công cụ benchmark/calibration upstream |
| [plot.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/plot.py>) | 8088 | Công cụ benchmark/calibration upstream |
| [splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/benchmark/splat.py>) | 6625 | Công cụ benchmark/calibration upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/__init__.py>) | 1297 | Bản build/copy, kiểm path import trước khi sửa |
| [_typing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/_typing.py>) | 283 | Bản build/copy, kiểm path import trước khi sửa |
| [exception.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/exception.py>) | 290 | Bản build/copy, kiểm path import trước khi sửa |
| [scene.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/scene.xml>) | 1243 | Bản build/copy, kiểm path import trước khi sửa |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/utils.py>) | 7478 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/__init__.py>) | 1413 | Bản build/copy, kiểm path import trước khi sửa |
| [core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/core.py>) | 5883 | Bản build/copy, kiểm path import trước khi sửa |
| [transform.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/transform.py>) | 2129 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/mellinger — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/mellinger/__init__.py>) | 1021 | Bản build/copy, kiểm path import trước khi sửa |
| [control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/mellinger/control.py>) | 33744 | Bản build/copy, kiểm path import trước khi sửa |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/control/mellinger/params.toml>) | 5782 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/__init__.py>) | 920 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_500.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/cf21B_500.xml>) | 5520 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_L250.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/cf2x_L250.xml>) | 5576 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_P250.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/cf2x_P250.xml>) | 5475 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_T350.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/cf2x_T350.xml>) | 5576 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/hb_x500.xml>) | 12636 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B — 14 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [cf21B_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_PropL.stl>) | 261384 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_PropR.stl>) | 274684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_battery-holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_battery-holder.stl>) | 102684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_battery.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_battery.stl>) | 1084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_connector-pins.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_connector-pins.stl>) | 476084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_connectors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_connectors.stl>) | 219684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_full.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_full.stl>) | 5552934 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_fused.stl>) | 4283684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_header.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_header.stl>) | 184484 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_motors.stl>) | 605284 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_no-prop.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_no-prop.stl>) | 4484634 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_pcb.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_pcb.stl>) | 598684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf21B_prop-guards.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf21B_prop-guards.stl>) | 1208884 | Bản build/copy, kiểm path import trước khi sửa |
| [cf_led-diffuser.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf21B/cf_led-diffuser.stl>) | 80284 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x — 17 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [cf2xL_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xL_PropL.stl>) | 44484 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xL_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xL_PropR.stl>) | 44484 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xL_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xL_fused.stl>) | 1135684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xL_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xL_motors.stl>) | 82084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xP_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xP_PropL.stl>) | 100684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xP_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xP_PropR.stl>) | 101884 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xP_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xP_fused.stl>) | 1362884 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xP_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xP_motors.stl>) | 82084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xT_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xT_fused.stl>) | 2029884 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2xT_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2xT_motors.stl>) | 82084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_battery-holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2x_battery-holder.stl>) | 102684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_battery.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2x_battery.stl>) | 1084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_connector-pins.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2x_connector-pins.stl>) | 380084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_connectors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2x_connectors.stl>) | 219684 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_motor-holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2x_motor-holder.stl>) | 112884 | Bản build/copy, kiểm path import trước khi sửa |
| [cf2x_pcb.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf2x_pcb.stl>) | 60084 | Bản build/copy, kiểm path import trước khi sửa |
| [cf_led-diffuser.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/cf2x/cf_led-diffuser.stl>) | 80284 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500 — 19 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [hb_x500_PropHub.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_PropHub.stl>) | 6484 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_PropL.stl>) | 154484 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_PropR.stl>) | 154484 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_arm_plastics.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_arm_plastics.stl>) | 1755484 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_battery_holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_battery_holder.stl>) | 61284 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_frame.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_frame.stl>) | 1746784 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_fused.stl>) | 6170484 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_gps_antenna.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_gps_antenna.stl>) | 124884 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_gps_mount.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_gps_mount.stl>) | 389184 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_gps_sma.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_gps_sma.stl>) | 22084 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_gps_tube.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_gps_tube.stl>) | 32084 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_leg.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_leg.stl>) | 446984 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_motors.stl>) | 504084 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_propguard_arm.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_propguard_arm.stl>) | 37784 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_propguard_center.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_propguard_center.stl>) | 128684 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_propguard_left.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_propguard_left.stl>) | 73884 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_propguard_right.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_propguard_right.stl>) | 81484 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_screws.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_screws.stl>) | 691284 | Bản build/copy, kiểm path import trước khi sửa |
| [hb_x500_tubes.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/drones/assets/hb_x500/hb_x500_tubes.stl>) | 488884 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/__init__.py>) | 2963 | Bản build/copy, kiểm path import trước khi sửa |
| [core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/core.py>) | 6978 | Bản build/copy, kiểm path import trước khi sửa |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/params.toml>) | 78 | Bản build/copy, kiểm path import trước khi sửa |
| [symbols.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/symbols.py>) | 2126 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/first_principles — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/first_principles/__init__.py>) | 6316 | Bản build/copy, kiểm path import trước khi sửa |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/first_principles/dynamics.py>) | 16707 | Bản build/copy, kiểm path import trước khi sửa |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/first_principles/params.toml>) | 5031 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy/__init__.py>) | 3284 | Bản build/copy, kiểm path import trước khi sửa |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy/dynamics.py>) | 14333 | Bản build/copy, kiểm path import trước khi sửa |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy/params.toml>) | 3134 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor/__init__.py>) | 2890 | Bản build/copy, kiểm path import trước khi sửa |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor/dynamics.py>) | 17734 | Bản build/copy, kiểm path import trước khi sửa |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor/params.toml>) | 3380 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor_drag — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor_drag/__init__.py>) | 3301 | Bản build/copy, kiểm path import trước khi sửa |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor_drag/dynamics.py>) | 19398 | Bản build/copy, kiểm path import trước khi sửa |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/so_rpy_rotor_drag/params.toml>) | 4314 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/__init__.py>) | 49 | Bản build/copy, kiểm path import trước khi sửa |
| [data_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/data_utils.py>) | 9647 | Bản build/copy, kiểm path import trước khi sửa |
| [identification.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/identification.py>) | 18650 | Bản build/copy, kiểm path import trước khi sửa |
| [rotation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/dynamics/utils/rotation.py>) | 18489 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/__init__.py>) | 711 | Bản build/copy, kiểm path import trước khi sửa |
| [drone_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/drone_env.py>) | 9281 | Bản build/copy, kiểm path import trước khi sửa |
| [figure_8_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/figure_8_env.py>) | 5882 | Bản build/copy, kiểm path import trước khi sửa |
| [landing_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/landing_env.py>) | 2383 | Bản build/copy, kiểm path import trước khi sửa |
| [norm_actions_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/norm_actions_wrapper.py>) | 1809 | Bản build/copy, kiểm path import trước khi sửa |
| [reach_pos_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/reach_pos_env.py>) | 4491 | Bản build/copy, kiểm path import trước khi sửa |
| [reach_vel_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/envs/reach_vel_env.py>) | 3024 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/__init__.py>) | 109 | Bản build/copy, kiểm path import trước khi sửa |
| [data.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/data.py>) | 11723 | Bản build/copy, kiểm path import trước khi sửa |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/dynamics.py>) | 3034 | Bản build/copy, kiểm path import trước khi sửa |
| [functional.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/functional.py>) | 4279 | Bản build/copy, kiểm path import trước khi sửa |
| [integration.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/integration.py>) | 7288 | Bản build/copy, kiểm path import trước khi sửa |
| [pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/pipeline.py>) | 4436 | Bản build/copy, kiểm path import trước khi sửa |
| [sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sharding.py>) | 3944 | Bản build/copy, kiểm path import trước khi sửa |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sim.py>) | 42754 | Bản build/copy, kiểm path import trước khi sửa |
| [splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/splat.py>) | 7257 | Bản build/copy, kiểm path import trước khi sửa |
| [visualize.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/visualize.py>) | 6131 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors/__init__.py>) | 288 | Bản build/copy, kiểm path import trước khi sửa |
| [depth.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors/depth.py>) | 3820 | Bản build/copy, kiểm path import trước khi sửa |
| [splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/build/lib/crazyflow/sim/sensors/splat.py>) | 14209 | Bản build/copy, kiểm path import trước khi sửa |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/__init__.py>) | 1297 | Khởi tạo namespace hoặc re-export API |
| [_typing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/_typing.py>) | 283 | Module/script; xem symbols và source để biết call path |
| [exception.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/exception.py>) | 290 | Module/script; xem symbols và source để biết call path |
| [scene.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/scene.xml>) | 1243 | Metadata/model/config; kiểm consumer và đơn vị |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/utils.py>) | 7478 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow.egg-info — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [PKG-INFO](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow.egg-info/PKG-INFO>) | 7448 | Tệp hỗ trợ; kiểm theo folder/README |
| [SOURCES.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow.egg-info/SOURCES.txt>) | 4567 | Tệp hỗ trợ; kiểm theo folder/README |
| [dependency_links.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow.egg-info/dependency_links.txt>) | 1 | Tệp hỗ trợ; kiểm theo folder/README |
| [requires.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow.egg-info/requires.txt>) | 278 | Tệp hỗ trợ; kiểm theo folder/README |
| [top_level.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow.egg-info/top_level.txt>) | 10 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/__init__.py>) | 1413 | Controller, mixer hoặc đổi cấp lệnh |
| [core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/core.py>) | 5883 | Controller, mixer hoặc đổi cấp lệnh |
| [transform.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/transform.py>) | 2129 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/mellinger — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/mellinger/__init__.py>) | 1021 | Controller, mixer hoặc đổi cấp lệnh |
| [control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/mellinger/control.py>) | 33744 | Controller, mixer hoặc đổi cấp lệnh |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/control/mellinger/params.toml>) | 5782 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/__init__.py>) | 920 | Model/geometry/asset và cấu hình drone |
| [cf21B_500.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/cf21B_500.xml>) | 5520 | Model/geometry/asset và cấu hình drone |
| [cf2x_L250.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/cf2x_L250.xml>) | 5576 | Model/geometry/asset và cấu hình drone |
| [cf2x_P250.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/cf2x_P250.xml>) | 5475 | Model/geometry/asset và cấu hình drone |
| [cf2x_T350.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/cf2x_T350.xml>) | 5576 | Model/geometry/asset và cấu hình drone |
| [hb_x500.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/hb_x500.xml>) | 12636 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B — 14 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [cf21B_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_PropL.stl>) | 261384 | Model/geometry/asset và cấu hình drone |
| [cf21B_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_PropR.stl>) | 274684 | Model/geometry/asset và cấu hình drone |
| [cf21B_battery-holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_battery-holder.stl>) | 102684 | Model/geometry/asset và cấu hình drone |
| [cf21B_battery.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_battery.stl>) | 1084 | Model/geometry/asset và cấu hình drone |
| [cf21B_connector-pins.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_connector-pins.stl>) | 476084 | Model/geometry/asset và cấu hình drone |
| [cf21B_connectors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_connectors.stl>) | 219684 | Model/geometry/asset và cấu hình drone |
| [cf21B_full.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_full.stl>) | 5552934 | Model/geometry/asset và cấu hình drone |
| [cf21B_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_fused.stl>) | 4283684 | Model/geometry/asset và cấu hình drone |
| [cf21B_header.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_header.stl>) | 184484 | Model/geometry/asset và cấu hình drone |
| [cf21B_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_motors.stl>) | 605284 | Model/geometry/asset và cấu hình drone |
| [cf21B_no-prop.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_no-prop.stl>) | 4484634 | Model/geometry/asset và cấu hình drone |
| [cf21B_pcb.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_pcb.stl>) | 598684 | Model/geometry/asset và cấu hình drone |
| [cf21B_prop-guards.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf21B_prop-guards.stl>) | 1208884 | Model/geometry/asset và cấu hình drone |
| [cf_led-diffuser.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf21B/cf_led-diffuser.stl>) | 80284 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x — 17 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [cf2xL_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xL_PropL.stl>) | 44484 | Model/geometry/asset và cấu hình drone |
| [cf2xL_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xL_PropR.stl>) | 44484 | Model/geometry/asset và cấu hình drone |
| [cf2xL_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xL_fused.stl>) | 1135684 | Model/geometry/asset và cấu hình drone |
| [cf2xL_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xL_motors.stl>) | 82084 | Model/geometry/asset và cấu hình drone |
| [cf2xP_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xP_PropL.stl>) | 100684 | Model/geometry/asset và cấu hình drone |
| [cf2xP_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xP_PropR.stl>) | 101884 | Model/geometry/asset và cấu hình drone |
| [cf2xP_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xP_fused.stl>) | 1362884 | Model/geometry/asset và cấu hình drone |
| [cf2xP_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xP_motors.stl>) | 82084 | Model/geometry/asset và cấu hình drone |
| [cf2xT_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xT_fused.stl>) | 2029884 | Model/geometry/asset và cấu hình drone |
| [cf2xT_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2xT_motors.stl>) | 82084 | Model/geometry/asset và cấu hình drone |
| [cf2x_battery-holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2x_battery-holder.stl>) | 102684 | Model/geometry/asset và cấu hình drone |
| [cf2x_battery.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2x_battery.stl>) | 1084 | Model/geometry/asset và cấu hình drone |
| [cf2x_connector-pins.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2x_connector-pins.stl>) | 380084 | Model/geometry/asset và cấu hình drone |
| [cf2x_connectors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2x_connectors.stl>) | 219684 | Model/geometry/asset và cấu hình drone |
| [cf2x_motor-holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2x_motor-holder.stl>) | 112884 | Model/geometry/asset và cấu hình drone |
| [cf2x_pcb.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf2x_pcb.stl>) | 60084 | Model/geometry/asset và cấu hình drone |
| [cf_led-diffuser.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/cf2x/cf_led-diffuser.stl>) | 80284 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500 — 19 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [hb_x500_PropHub.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_PropHub.stl>) | 6484 | Model/geometry/asset và cấu hình drone |
| [hb_x500_PropL.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_PropL.stl>) | 154484 | Model/geometry/asset và cấu hình drone |
| [hb_x500_PropR.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_PropR.stl>) | 154484 | Model/geometry/asset và cấu hình drone |
| [hb_x500_arm_plastics.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_arm_plastics.stl>) | 1755484 | Model/geometry/asset và cấu hình drone |
| [hb_x500_battery_holder.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_battery_holder.stl>) | 61284 | Model/geometry/asset và cấu hình drone |
| [hb_x500_frame.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_frame.stl>) | 1746784 | Model/geometry/asset và cấu hình drone |
| [hb_x500_fused.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_fused.stl>) | 6170484 | Model/geometry/asset và cấu hình drone |
| [hb_x500_gps_antenna.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_gps_antenna.stl>) | 124884 | Model/geometry/asset và cấu hình drone |
| [hb_x500_gps_mount.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_gps_mount.stl>) | 389184 | Model/geometry/asset và cấu hình drone |
| [hb_x500_gps_sma.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_gps_sma.stl>) | 22084 | Model/geometry/asset và cấu hình drone |
| [hb_x500_gps_tube.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_gps_tube.stl>) | 32084 | Model/geometry/asset và cấu hình drone |
| [hb_x500_leg.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_leg.stl>) | 446984 | Model/geometry/asset và cấu hình drone |
| [hb_x500_motors.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_motors.stl>) | 504084 | Model/geometry/asset và cấu hình drone |
| [hb_x500_propguard_arm.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_propguard_arm.stl>) | 37784 | Model/geometry/asset và cấu hình drone |
| [hb_x500_propguard_center.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_propguard_center.stl>) | 128684 | Model/geometry/asset và cấu hình drone |
| [hb_x500_propguard_left.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_propguard_left.stl>) | 73884 | Model/geometry/asset và cấu hình drone |
| [hb_x500_propguard_right.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_propguard_right.stl>) | 81484 | Model/geometry/asset và cấu hình drone |
| [hb_x500_screws.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_screws.stl>) | 691284 | Model/geometry/asset và cấu hình drone |
| [hb_x500_tubes.stl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/drones/assets/hb_x500/hb_x500_tubes.stl>) | 488884 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/__init__.py>) | 2963 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/core.py>) | 6978 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/params.toml>) | 78 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [symbols.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/symbols.py>) | 2126 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/first_principles — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/first_principles/__init__.py>) | 6316 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/first_principles/dynamics.py>) | 16707 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/first_principles/params.toml>) | 5031 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy/__init__.py>) | 3284 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy/dynamics.py>) | 14333 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy/params.toml>) | 3134 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor/__init__.py>) | 2890 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor/dynamics.py>) | 17734 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor/params.toml>) | 3380 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor_drag — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor_drag/__init__.py>) | 3301 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor_drag/dynamics.py>) | 19398 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/so_rpy_rotor_drag/params.toml>) | 4314 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/__init__.py>) | 49 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [data_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/data_utils.py>) | 9647 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [identification.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/identification.py>) | 18650 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [rotation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/dynamics/utils/rotation.py>) | 18489 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/__init__.py>) | 711 | Environment/task interface |
| [drone_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/drone_env.py>) | 9281 | Environment/task interface |
| [figure_8_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/figure_8_env.py>) | 5882 | Environment/task interface |
| [landing_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/landing_env.py>) | 2383 | Environment/task interface |
| [norm_actions_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/norm_actions_wrapper.py>) | 1809 | Environment/task interface |
| [reach_pos_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/reach_pos_env.py>) | 4491 | Environment/task interface |
| [reach_vel_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/envs/reach_vel_env.py>) | 3024 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/__init__.py>) | 109 | Hạ tầng state/step/integration/render/plugin simulator |
| [data.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/data.py>) | 11723 | Hạ tầng state/step/integration/render/plugin simulator |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/dynamics.py>) | 3034 | Hạ tầng state/step/integration/render/plugin simulator |
| [functional.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/functional.py>) | 4279 | Hạ tầng state/step/integration/render/plugin simulator |
| [integration.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/integration.py>) | 7288 | Hạ tầng state/step/integration/render/plugin simulator |
| [pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/pipeline.py>) | 4436 | Hạ tầng state/step/integration/render/plugin simulator |
| [sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sharding.py>) | 3944 | Hạ tầng state/step/integration/render/plugin simulator |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sim.py>) | 42754 | Hạ tầng state/step/integration/render/plugin simulator |
| [splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/splat.py>) | 7257 | Hạ tầng state/step/integration/render/plugin simulator |
| [visualize.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/visualize.py>) | 6131 | Hạ tầng state/step/integration/render/plugin simulator |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors/__init__.py>) | 288 | Hạ tầng state/step/integration/render/plugin simulator |
| [depth.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors/depth.py>) | 3820 | Hạ tầng state/step/integration/render/plugin simulator |
| [splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/crazyflow/sim/sensors/splat.py>) | 14209 | Hạ tầng state/step/integration/render/plugin simulator |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [capture_example.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/capture_example.py>) | 8179 | Tạo/hỗ trợ tài liệu upstream |
| [cite.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/cite.md>) | 722 | Tạo/hỗ trợ tài liệu upstream |
| [conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/conftest.py>) | 58 | Tạo/hỗ trợ tài liệu upstream |
| [gen_drone_renders.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/gen_drone_renders.py>) | 2746 | Tạo/hỗ trợ tài liệu upstream |
| [gen_example_media.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/gen_example_media.py>) | 5388 | Tạo/hỗ trợ tài liệu upstream |
| [gen_ref_pages.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/gen_ref_pages.py>) | 4337 | Tạo/hỗ trợ tài liệu upstream |
| [hooks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/hooks.py>) | 4072 | Tạo/hỗ trợ tài liệu upstream |
| [index.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/index.md>) | 15274 | Tạo/hỗ trợ tài liệu upstream |
| [projects.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/projects.md>) | 1822 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/api — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [index.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/api/index.md>) | 1412 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [contacts.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/contacts.md>) | 622 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [control.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/control.md>) | 1457 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [environments.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/environments.md>) | 531 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [index.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/index.md>) | 1101 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [jax.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/jax.md>) | 698 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [plugins.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/plugins.md>) | 1107 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [rendering.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/examples/rendering.md>) | 1747 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/get-started — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [installation.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/get-started/installation.md>) | 3025 | Tạo/hỗ trợ tài liệu upstream |
| [quick-start.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/get-started/quick-start.md>) | 5197 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [logo.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img/logo.png>) | 249600 | Tạo/hỗ trợ tài liệu upstream |
| [logo.svg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img/logo.svg>) | 12385 | Tạo/hỗ trợ tài liệu upstream |
| [logo_text_black.svg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img/logo_text_black.svg>) | 1346 | Tạo/hỗ trợ tài liệu upstream |
| [logo_text_white.svg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img/logo_text_white.svg>) | 1346 | Tạo/hỗ trợ tài liệu upstream |
| [logo_white.svg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img/logo_white.svg>) | 10789 | Tạo/hỗ trợ tài liệu upstream |
| [performance.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/img/performance.png>) | 208949 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/javascripts — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [mathjax.js](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/javascripts/mathjax.js>) | 256 | Tạo/hỗ trợ tài liệu upstream |
| [showcase.js](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/javascripts/showcase.js>) | 4058 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/stylesheets — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [extra.css](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/stylesheets/extra.css>) | 5217 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [adding-drones.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/adding-drones.md>) | 3726 | Tạo/hỗ trợ tài liệu upstream |
| [functional-api.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/functional-api.md>) | 6623 | Tạo/hỗ trợ tài liệu upstream |
| [gymnasium-envs.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/gymnasium-envs.md>) | 3587 | Tạo/hỗ trợ tài liệu upstream |
| [index.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/index.md>) | 1280 | Tạo/hỗ trợ tài liệu upstream |
| [mujoco-rendering.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/mujoco-rendering.md>) | 4228 | Tạo/hỗ trợ tài liệu upstream |
| [mujoco.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/mujoco.md>) | 8971 | Tạo/hỗ trợ tài liệu upstream |
| [oo-api.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/oo-api.md>) | 10180 | Tạo/hỗ trợ tài liệu upstream |
| [pipelines.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/pipelines.md>) | 12863 | Tạo/hỗ trợ tài liệu upstream |
| [sharding.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/sharding.md>) | 2431 | Tạo/hỗ trợ tài liệu upstream |
| [sim-overview.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/sim-overview.md>) | 4321 | Tạo/hỗ trợ tài liệu upstream |
| [splat-rendering.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/splat-rendering.md>) | 5494 | Tạo/hỗ trợ tài liệu upstream |
| [world-axis.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/world-axis.md>) | 4439 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [batching.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/batching.md>) | 1468 | Tạo/hỗ trợ tài liệu upstream |
| [controllers.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/controllers.md>) | 1862 | Tạo/hỗ trợ tài liệu upstream |
| [index.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/index.md>) | 7842 | Tạo/hỗ trợ tài liệu upstream |
| [integral-errors.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/integral-errors.md>) | 3246 | Tạo/hỗ trợ tài liệu upstream |
| [jit.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/jit.md>) | 2321 | Tạo/hỗ trợ tài liệu upstream |
| [mellinger.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/mellinger.md>) | 7771 | Tạo/hỗ trợ tài liệu upstream |
| [parametrize.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/control/parametrize.md>) | 4427 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [batching.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/batching.md>) | 4136 | Tạo/hỗ trợ tài liệu upstream |
| [dynamics-functions.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/dynamics-functions.md>) | 6267 | Tạo/hỗ trợ tài liệu upstream |
| [equations.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/equations.md>) | 481 | Tạo/hỗ trợ tài liệu upstream |
| [index.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/index.md>) | 4693 | Tạo/hỗ trợ tài liệu upstream |
| [parametrize.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/parametrize.md>) | 6427 | Tạo/hỗ trợ tài liệu upstream |
| [symbolic.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/symbolic.md>) | 4542 | Tạo/hỗ trợ tài liệu upstream |
| [system-identification.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/docs/user-guide/dynamics/system-identification.md>) | 5827 | Tạo/hỗ trợ tài liệu upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [collision_pairs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts/collision_pairs.py>) | 1401 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [contacts.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts/contacts.py>) | 1329 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [crash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/contacts/crash.py>) | 1771 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [attitude.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/attitude.py>) | 1999 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [body_rate.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/body_rate.py>) | 3056 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [change_pos.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/change_pos.py>) | 1735 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/dynamics.py>) | 5464 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [force_torque.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/force_torque.py>) | 878 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [hover.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/hover.py>) | 1193 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [integrators.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/integrators.py>) | 2082 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [sampling.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/sampling.py>) | 13465 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [spiral.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/spiral.py>) | 1084 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [symbolic.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/control/symbolic.py>) | 1382 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/examples/environments — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [figure8.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/environments/figure8.py>) | 1717 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [gymnasium_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/environments/gymnasium_env.py>) | 1577 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [cache.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/cache.py>) | 1818 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [gradient.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/gradient.py>) | 2670 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [gradient_clipping.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/gradient_clipping.py>) | 5736 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/jax/sharding.py>) | 1375 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [action_delay.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/action_delay.py>) | 3330 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [derivatives.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/derivatives.py>) | 5426 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [disturbance.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/disturbance.py>) | 4474 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/downwash.py>) | 11211 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [ground_effect.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/ground_effect.py>) | 4385 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [imu.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/imu.py>) | 8877 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [randomize.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/plugins/randomize.py>) | 7322 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [cam_config.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/cam_config.py>) | 1102 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [cameras.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/cameras.py>) | 5376 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [draw_line.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/draw_line.py>) | 1199 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [led_deck.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/led_deck.py>) | 3591 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [raycasting.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/raycasting.py>) | 2108 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [splat_camera.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_camera.py>) | 4229 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [splat_depth.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_depth.py>) | 3594 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [splat_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_gradients.py>) | 7027 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [splat_viewer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/examples/rendering/splat_viewer.py>) | 1694 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/conftest.py>) | 2250 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/conftest.py>) | 350 | Kiểm thử/evaluation theo workflow của repo |
| [test_mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/test_mellinger.py>) | 16902 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/cffirmware — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [recipe.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/fuzzing/cffirmware/recipe.yaml>) | 483 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [test_disturbance.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_disturbance.py>) | 1619 | Kiểm thử/evaluation theo workflow của repo |
| [test_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_envs.py>) | 1005 | Kiểm thử/evaluation theo workflow của repo |
| [test_examples.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_examples.py>) | 2988 | Kiểm thử/evaluation theo workflow của repo |
| [test_interfaces.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_interfaces.py>) | 7779 | Kiểm thử/evaluation theo workflow của repo |
| [test_models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_models.py>) | 376 | Kiểm thử/evaluation theo workflow của repo |
| [test_reset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/test_reset.py>) | 5368 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/dynamics — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/dynamics/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [test_identification_pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/integration/dynamics/test_identification_pipeline.py>) | 1740 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit — 15 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [test_contacts.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_contacts.py>) | 7512 | Kiểm thử/evaluation theo workflow của repo |
| [test_functional.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_functional.py>) | 7928 | Kiểm thử/evaluation theo workflow của repo |
| [test_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_gradients.py>) | 2766 | Kiểm thử/evaluation theo workflow của repo |
| [test_integrators.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_integrators.py>) | 2097 | Kiểm thử/evaluation theo workflow của repo |
| [test_pipeline.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_pipeline.py>) | 3588 | Kiểm thử/evaluation theo workflow của repo |
| [test_plugins.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_plugins.py>) | 4988 | Kiểm thử/evaluation theo workflow của repo |
| [test_readme.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_readme.py>) | 485 | Kiểm thử/evaluation theo workflow của repo |
| [test_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_render.py>) | 3975 | Kiểm thử/evaluation theo workflow của repo |
| [test_sensors.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_sensors.py>) | 2181 | Kiểm thử/evaluation theo workflow của repo |
| [test_sharding.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_sharding.py>) | 4740 | Kiểm thử/evaluation theo workflow của repo |
| [test_sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_sim.py>) | 31898 | Kiểm thử/evaluation theo workflow của repo |
| [test_splat.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_splat.py>) | 14740 | Kiểm thử/evaluation theo workflow của repo |
| [test_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_utils.py>) | 5654 | Kiểm thử/evaluation theo workflow của repo |
| [test_visualizations.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/test_visualizations.py>) | 3813 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [test_core.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/test_core.py>) | 1965 | Kiểm thử/evaluation theo workflow của repo |
| [test_mellinger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/test_mellinger.py>) | 15881 | Kiểm thử/evaluation theo workflow của repo |
| [test_transform.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/control/test_transform.py>) | 3025 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [test_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_dynamics.py>) | 12752 | Kiểm thử/evaluation theo workflow của repo |
| [test_identification.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_identification.py>) | 2011 | Kiểm thử/evaluation theo workflow của repo |
| [test_parametrization.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_parametrization.py>) | 2610 | Kiểm thử/evaluation theo workflow của repo |
| [test_preprocessing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_preprocessing.py>) | 1617 | Kiểm thử/evaluation theo workflow của repo |
| [test_rotation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow/tests/unit/dynamics/test_rotation.py>) | 10740 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitattributes](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/.gitattributes>) | 124 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/.gitignore>) | 391 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitmodules](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/.gitmodules>) | 988 | Tệp hỗ trợ; kiểm theo folder/README |
| [CITATION.cff](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/CITATION.cff>) | 1122 | Tệp hỗ trợ; kiểm theo folder/README |
| [CLAUDE.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/CLAUDE.md>) | 15668 | Tệp hỗ trợ; kiểm theo folder/README |
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/LICENSE>) | 1089 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/README.md>) | 7388 | Tệp hỗ trợ; kiểm theo folder/README |
| [pixi.lock](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/pixi.lock>) | 2634749 | Tệp hỗ trợ; kiểm theo folder/README |
| [pyproject.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/pyproject.toml>) | 14125 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/__init__.py>) | 126 | Khởi tạo namespace hoặc re-export API |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks — 20 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/README.md>) | 2325 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/__init__.py>) | 232 | Khởi tạo namespace hoặc re-export API |
| [aerial_gym_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/aerial_gym_dynamics.py>) | 5704 | Module/script; xem symbols và source để biết call path |
| [common.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/common.py>) | 10440 | Module/script; xem symbols và source để biết call path |
| [crazyflow_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_dynamics.py>) | 11402 | Module/script; xem symbols và source để biết call path |
| [crazyflow_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_gradients.py>) | 6291 | Module/script; xem symbols và source để biết call path |
| [crazyflow_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_render.py>) | 16224 | Module/script; xem symbols và source để biết call path |
| [crazyflow_scaling.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_scaling.py>) | 4133 | Module/script; xem symbols và source để biết call path |
| [crazyflow_splat_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/crazyflow_splat_render.py>) | 10070 | Module/script; xem symbols và source để biết call path |
| [diff_aero_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_dynamics.py>) | 6125 | Module/script; xem symbols và source để biết call path |
| [diff_aero_gradients.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_gradients.py>) | 8324 | Module/script; xem symbols và source để biết call path |
| [diff_aero_multi_cfg.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_multi_cfg.toml>) | 1378 | Metadata/model/config; kiểm consumer và đơn vị |
| [diff_aero_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_render.py>) | 13810 | Module/script; xem symbols và source để biết call path |
| [diff_aero_render_cfg.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_render_cfg.toml>) | 3418 | Metadata/model/config; kiểm consumer và đơn vị |
| [diff_aero_single_cfg.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/diff_aero_single_cfg.toml>) | 1858 | Metadata/model/config; kiểm consumer và đơn vị |
| [flightmare_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/flightmare_dynamics.py>) | 5197 | Module/script; xem symbols và source để biết call path |
| [flightmare_render.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/flightmare_render.py>) | 12738 | Module/script; xem symbols và source để biết call path |
| [gym_pybullet_drones_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/gym_pybullet_drones_dynamics.py>) | 7496 | Module/script; xem symbols và source để biết call path |
| [l2f_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/l2f_dynamics.py>) | 5189 | Module/script; xem symbols và source để biết call path |
| [stats.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/benchmarks/stats.py>) | 11961 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/__init__.py>) | 26 | Controller, mixer hoặc đổi cấp lệnh |
| [config.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/config.py>) | 6234 | Controller, mixer hoặc đổi cấp lệnh |
| [controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/controller.py>) | 1133 | Controller, mixer hoặc đổi cấp lệnh |
| [interface.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/interface.py>) | 1047 | Controller, mixer hoặc đổi cấp lệnh |
| [loop.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/loop.py>) | 599 | Controller, mixer hoặc đổi cấp lệnh |
| [mellinger_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/mellinger_controller.py>) | 6538 | Controller, mixer hoặc đổi cấp lệnh |
| [model_predictive_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/model_predictive_controller.py>) | 10003 | Controller, mixer hoặc đổi cấp lệnh |
| [simulator.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/simulator.py>) | 745 | Controller, mixer hoặc đổi cấp lệnh |
| [state_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/state_controller.py>) | 1792 | Controller, mixer hoặc đổi cấp lệnh |
| [takeoff.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/takeoff.py>) | 4007 | Controller, mixer hoặc đổi cấp lệnh |
| [trajectories.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/trajectories.py>) | 18075 | Controller, mixer hoặc đổi cấp lệnh |
| [trajectory_visualizer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/control/trajectory_visualizer.py>) | 3556 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/__init__.py>) | 55 | Khởi tạo namespace hoặc re-export API |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/__init__.py>) | 71 | Khởi tạo namespace hoặc re-export API |
| [bptt_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/bptt_agent.py>) | 5439 | Module/script; xem symbols và source để biết call path |
| [bptt_agent_deterministic.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/bptt_agent_deterministic.py>) | 3234 | Module/script; xem symbols và source để biết call path |
| [ppo_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/ppo_agent.py>) | 8375 | Module/script; xem symbols và source để biết call path |
| [td3_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/td3_agent.py>) | 17480 | Module/script; xem symbols và source để biết call path |
| [vision_agent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/agents/vision_agent.py>) | 6184 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/__init__.py>) | 93 | Environment/task interface |
| [augmentation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/augmentation.py>) | 5032 | Environment/task interface |
| [domain_randomization.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/domain_randomization.py>) | 22594 | Environment/task interface |
| [drone_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/drone_env.py>) | 14511 | Environment/task interface |
| [figure8_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/figure8_env.py>) | 18785 | Environment/task interface |
| [reach_pos_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/reach_pos_env.py>) | 16469 | Environment/task interface |
| [throw_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/throw_env.py>) | 25020 | Environment/task interface |
| [vision_reach_env.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/vision_reach_env.py>) | 22839 | Environment/task interface |
| [wrappers.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/core/envs/wrappers.py>) | 51968 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/__init__.py>) | 106 | Khởi tạo namespace hoặc re-export API |
| [crazyflie.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/crazyflie.py>) | 16672 | Module/script; xem symbols và source để biết call path |
| [experiment.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/experiment.py>) | 6681 | Module/script; xem symbols và source để biết call path |
| [px4.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/px4.py>) | 30941 | Module/script; xem symbols và source để biết call path |
| [takeoff.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/deploy/takeoff.py>) | 2651 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8 — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/README.md>) | 1800 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/__init__.py>) | 1553 | Khởi tạo namespace hoặc re-export API |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/config.toml>) | 1183 | Metadata/model/config; kiểm consumer và đơn vị |
| [controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/controller.py>) | 7036 | Module/script; xem symbols và source để biết call path |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/deploy.py>) | 3697 | Module/script; xem symbols và source để biết call path |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/sim.py>) | 5036 | Module/script; xem symbols và source để biết call path |
| [train_bptt.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/train_bptt.py>) | 20582 | Module/script; xem symbols và source để biết call path |
| [train_ppo.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/figure8/train_ppo.py>) | 31175 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/README.md>) | 1053 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/__init__.py>) | 531 | Khởi tạo namespace hoặc re-export API |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/config.toml>) | 1309 | Metadata/model/config; kiểm consumer và đơn vị |
| [controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/controller.py>) | 5810 | Module/script; xem symbols và source để biết call path |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/deploy.py>) | 3249 | Module/script; xem symbols và source để biết call path |
| [export.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/export.py>) | 6627 | Module/script; xem symbols và source để biết call path |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/sim.py>) | 4611 | Module/script; xem symbols và source để biết call path |
| [train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/learn2fly/train.py>) | 28130 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/README.md>) | 611 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/__init__.py>) | 267 | Khởi tạo namespace hoặc re-export API |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/config.toml>) | 2676 | Metadata/model/config; kiểm consumer và đơn vị |
| [controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/controller.py>) | 14618 | Module/script; xem symbols và source để biết call path |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/deploy.py>) | 3932 | Module/script; xem symbols và source để biết call path |
| [generate_markers.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/generate_markers.py>) | 6382 | Module/script; xem symbols và source để biết call path |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/sim.py>) | 9653 | Module/script; xem symbols và source để biết call path |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/mppi_obstacles/utils.py>) | 758 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/README.md>) | 602 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/__init__.py>) | 33 | Khởi tạo namespace hoặc re-export API |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/deploy.py>) | 3890 | Module/script; xem symbols và source để biết call path |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/sim.py>) | 5069 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/config — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [scene.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/config/scene.xml>) | 1625 | Metadata/model/config; kiểm consumer và đơn vị |
| [track.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/config/track.toml>) | 5503 | Metadata/model/config; kiểm consumer và đơn vị |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/control — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/control/__init__.py>) | 47 | Controller, mixer hoặc đổi cấp lệnh |
| [attitude_mpcc.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/racing/control/attitude_mpcc.py>) | 10635 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real — 18 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [CrazySimDocker](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/CrazySimDocker>) | 7590 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/README.md>) | 6403 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/__init__.py>) | 220 | Khởi tạo namespace hoặc re-export API |
| [compute_rmses.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/compute_rmses.py>) | 8805 | Module/script; xem symbols và source để biết call path |
| [compute_stats.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/compute_stats.py>) | 10197 | Module/script; xem symbols và source để biết call path |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/config.toml>) | 2180 | Metadata/model/config; kiểm consumer và đơn vị |
| [crazysim_sim_tick.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/crazysim_sim_tick.py>) | 4560 | Module/script; xem symbols và source để biết call path |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/deploy.py>) | 3109 | Module/script; xem symbols và source để biết call path |
| [run_crazysim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/run_crazysim.py>) | 15616 | Module/script; xem symbols và source để biết call path |
| [scene.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/scene.xml>) | 1821 | Metadata/model/config; kiểm consumer và đơn vị |
| [sim_automation.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_automation.py>) | 3143 | Module/script; xem symbols và source để biết call path |
| [sim_crazyflow.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_crazyflow.py>) | 5036 | Module/script; xem symbols và source để biết call path |
| [sim_crazysim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_crazysim.py>) | 10226 | Module/script; xem symbols và source để biết call path |
| [sim_crazysim_interface.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_crazysim_interface.py>) | 18744 | Module/script; xem symbols và source để biết call path |
| [sim_flightmare.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_flightmare.py>) | 13945 | Module/script; xem symbols và source để biết call path |
| [sim_l2f.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_l2f.py>) | 8149 | Module/script; xem symbols và source để biết call path |
| [sim_pybullet.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/sim_pybullet.py>) | 20980 | Module/script; xem symbols và source để biết call path |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sim2real/utils.py>) | 3592 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid — 16 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [PX4_thrust_sweep.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/PX4_thrust_sweep.sh>) | 1860 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/README.md>) | 4523 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/__init__.py>) | 176 | Khởi tạo namespace hoặc re-export API |
| [collect_data.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/collect_data.py>) | 5335 | Module/script; xem symbols và source để biết call path |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/config.toml>) | 1841 | Metadata/model/config; kiểm consumer và đơn vị |
| [config_drones.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/config_drones.toml>) | 1799 | Metadata/model/config; kiểm consumer và đơn vị |
| [config_trajectories.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/config_trajectories.toml>) | 6388 | Metadata/model/config; kiểm consumer và đơn vị |
| [data_converter_mocap.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/data_converter_mocap.py>) | 8541 | Module/script; xem symbols và source để biết call path |
| [data_converter_px4.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/data_converter_px4.py>) | 27039 | Module/script; xem symbols và source để biết call path |
| [extract_thrust_from_video.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/extract_thrust_from_video.py>) | 63058 | Module/script; xem symbols và source để biết call path |
| [fit_pwm_to_thrust.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/fit_pwm_to_thrust.py>) | 3500 | Module/script; xem symbols và source để biết call path |
| [fit_simplified_model.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/fit_simplified_model.py>) | 9438 | Module/script; xem symbols và source để biết call path |
| [fit_thrust_to_thrust.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/fit_thrust_to_thrust.py>) | 6297 | Module/script; xem symbols và source để biết call path |
| [lol_sysid.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/lol_sysid.py>) | 37058 | Module/script; xem symbols và source để biết call path |
| [px4_random_thrust.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/px4_random_thrust.py>) | 15616 | Module/script; xem symbols và source để biết call path |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/sysid/utils.py>) | 1952 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/README.md>) | 1442 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/__init__.py>) | 878 | Khởi tạo namespace hoặc re-export API |
| [collect.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/collect.py>) | 17104 | Module/script; xem symbols và source để biết call path |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/config.toml>) | 1638 | Metadata/model/config; kiểm consumer và đơn vị |
| [controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/controller.py>) | 15847 | Module/script; xem symbols và source để biết call path |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/deploy.py>) | 9992 | Module/script; xem symbols và source để biết call path |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/sim.py>) | 3304 | Module/script; xem symbols và source để biết call path |
| [train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/throw/train.py>) | 27812 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/__init__.py>) | 46 | Tiện ích dữ liệu/metric/plot/geometry |
| [errors.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/errors.py>) | 3996 | Tiện ích dữ liệu/metric/plot/geometry |
| [paths.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/paths.py>) | 1153 | Tiện ích dữ liệu/metric/plot/geometry |
| [ros.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/utils/ros.py>) | 1929 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision — 11 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/README.md>) | 957 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/__init__.py>) | 154 | Khởi tạo namespace hoặc re-export API |
| [config.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/config.toml>) | 1460 | Metadata/model/config; kiểm consumer và đơn vị |
| [controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/controller.py>) | 6476 | Module/script; xem symbols và source để biết call path |
| [deploy.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/deploy.py>) | 13303 | Module/script; xem symbols và source để biết call path |
| [deploy_gamepad.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/deploy_gamepad.py>) | 3558 | Module/script; xem symbols và source để biết call path |
| [expert.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/expert.py>) | 7309 | Module/script; xem symbols và source để biết call path |
| [scenes.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/scenes.py>) | 729 | Module/script; xem symbols và source để biết call path |
| [sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/sim.py>) | 5930 | Module/script; xem symbols và source để biết call path |
| [train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/train.py>) | 25610 | Module/script; xem symbols và source để biết call path |
| [viewer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/viewer.py>) | 1779 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/control — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/control/__init__.py>) | 44 | Controller, mixer hoặc đổi cấp lệnh |
| [gamepad_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/control/gamepad_controller.py>) | 3982 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/README.md>) | 2052 | Tệp hỗ trợ; kiểm theo folder/README |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/__init__.py>) | 58 | Khởi tạo namespace hoặc re-export API |
| [align.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/align.py>) | 14382 | Module/script; xem symbols và source để biết call path |
| [export.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/export.py>) | 4052 | Module/script; xem symbols và source để biết call path |
| [frames.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/frames.py>) | 5595 | Module/script; xem symbols và source để biết call path |
| [sfm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/sfm.py>) | 8180 | Module/script; xem symbols và source để biết call path |
| [train.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/reconstruct/train.py>) | 22652 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/__init__.py>) | 49 | Khởi tạo namespace hoặc re-export API |
| [cam_params.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/cam_params.toml>) | 544 | Metadata/model/config; kiểm consumer và đơn vị |
| [cam_publisher.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/cam_publisher.py>) | 17023 | Module/script; xem symbols và source để biết call path |
| [cam_viewer.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/cam_viewer.py>) | 9257 | Module/script; xem symbols và source để biết call path |
| [imu_publisher.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/crazyflow_experiments/vision/ros/imu_publisher.py>) | 1722 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests — 21 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/__init__.py>) | 46 | Kiểm thử/evaluation theo workflow của repo |
| [conftest.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/conftest.py>) | 2064 | Kiểm thử/evaluation theo workflow của repo |
| [px4_fixtures.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/px4_fixtures.py>) | 9030 | Kiểm thử/evaluation theo workflow của repo |
| [sim2real_fixtures.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/sim2real_fixtures.py>) | 1968 | Kiểm thử/evaluation theo workflow của repo |
| [test_benchmarks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_benchmarks.py>) | 6836 | Kiểm thử/evaluation theo workflow của repo |
| [test_controllers.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_controllers.py>) | 4364 | Kiểm thử/evaluation theo workflow của repo |
| [test_envs.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_envs.py>) | 416 | Kiểm thử/evaluation theo workflow của repo |
| [test_errors.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_errors.py>) | 2658 | Kiểm thử/evaluation theo workflow của repo |
| [test_figure8.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_figure8.py>) | 11891 | Kiểm thử/evaluation theo workflow của repo |
| [test_learn2fly.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_learn2fly.py>) | 4250 | Kiểm thử/evaluation theo workflow của repo |
| [test_mppi_obstacles.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_mppi_obstacles.py>) | 775 | Kiểm thử/evaluation theo workflow của repo |
| [test_px4.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_px4.py>) | 15398 | Kiểm thử/evaluation theo workflow của repo |
| [test_racing.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_racing.py>) | 465 | Kiểm thử/evaluation theo workflow của repo |
| [test_sim2real.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_sim2real.py>) | 1218 | Kiểm thử/evaluation theo workflow của repo |
| [test_sim2real_l2f.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_sim2real_l2f.py>) | 987 | Kiểm thử/evaluation theo workflow của repo |
| [test_sim2real_pybullet.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_sim2real_pybullet.py>) | 1226 | Kiểm thử/evaluation theo workflow của repo |
| [test_throw.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_throw.py>) | 3339 | Kiểm thử/evaluation theo workflow của repo |
| [test_trajectories.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_trajectories.py>) | 4226 | Kiểm thử/evaluation theo workflow của repo |
| [test_vision.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_vision.py>) | 2503 | Kiểm thử/evaluation theo workflow của repo |
| [test_vision_align.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/test_vision_align.py>) | 1629 | Kiểm thử/evaluation theo workflow của repo |
| [throw_fixtures.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tests/throw_fixtures.py>) | 1321 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [build_colmap.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/build_colmap.sh>) | 2006 | Tệp hỗ trợ; kiểm theo folder/README |
| [flightmare_build.patch](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/flightmare_build.patch>) | 1799 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup_acados.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/setup_acados.sh>) | 2396 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup_flightmare.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/setup_flightmare.sh>) | 5029 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup_isaacgym.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/setup_isaacgym.sh>) | 1842 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup_mavros_msgs.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/setup_mavros_msgs.sh>) | 2527 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup_mocap.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/crazyflow_experiments/tools/setup_mocap.sh>) | 1861 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/.gitignore>) | 5576 | Tệp hỗ trợ; kiểm theo folder/README |
| [CITATION.cff](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/CITATION.cff>) | 966 | Tệp hỗ trợ; kiểm theo folder/README |
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/LICENSE>) | 1093 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/README.md>) | 7304 | Tệp hỗ trợ; kiểm theo folder/README |
| [pyproject.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/pyproject.toml>) | 806 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021 — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.git](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.git>) | 136 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.gitignore>) | 5554 | Tệp hỗ trợ; kiểm theo folder/README |
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/LICENSE>) | 1093 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/README.md>) | 28135 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/setup.py>) | 212 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.github/ISSUE_TEMPLATE — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [bug_report.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.github/ISSUE_TEMPLATE/bug_report.md>) | 686 | Tệp hỗ trợ; kiểm theo folder/README |
| [feature_request.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/.github/ISSUE_TEMPLATE/feature_request.md>) | 615 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/README.md>) | 3159 | Tệp hỗ trợ; kiểm theo folder/README |
| [aer1216_fall2020_hw1_ctrl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw1_ctrl.py>) | 5846 | Module/script; xem symbols và source để biết call path |
| [aer1216_fall2020_hw1_sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw1_sim.py>) | 4190 | Module/script; xem symbols và source để biết call path |
| [aer1216_fall2020_hw2_ctrl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw2_ctrl.py>) | 11264 | Module/script; xem symbols và source để biết call path |
| [aer1216_fall2020_hw2_sim.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/assignments/aer1216_fall2020_hw2_sim.py>) | 7597 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [compare.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/compare.py>) | 5289 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/downwash.py>) | 5572 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [fly.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/fly.py>) | 11050 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [groundeffect.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/groundeffect.py>) | 6609 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [learn.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/learn.py>) | 4240 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [velocity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/examples/velocity.py>) | 7144 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ma_script.bash](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/ma_script.bash>) | 0 | Tệp hỗ trợ; kiểm theo folder/README |
| [ma_script.slrm](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/ma_script.slrm>) | 0 | Tệp hỗ trợ; kiểm theo folder/README |
| [multiagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/multiagent.py>) | 15167 | Module/script; xem symbols và source để biết call path |
| [sa_script.bash](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/sa_script.bash>) | 743 | Tệp hỗ trợ; kiểm theo folder/README |
| [sa_script.slrm](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/sa_script.slrm>) | 2927 | Tệp hỗ trợ; kiểm theo folder/README |
| [shared_constants.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/shared_constants.py>) | 101 | Module/script; xem symbols và source để biết call path |
| [singleagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/singleagent.py>) | 13921 | Module/script; xem symbols và source để biết call path |
| [test_multiagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/test_multiagent.py>) | 16017 | Kiểm thử/evaluation theo workflow của repo |
| [test_singleagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/test_singleagent.py>) | 5778 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/results — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [foo.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/learning/results/foo.txt>) | 0 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/performance — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [parallelism.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/performance/parallelism.sh>) | 571 | Tệp hỗ trợ; kiểm theo folder/README |
| [script.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/experiments/performance/script.py>) | 8141 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [example_trace.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/example_trace.pkl>) | 3592226 | Serialized model/data; kiểm schema/normalizer/LFS |
| [ffmpeg_png2mp4.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/ffmpeg_png2mp4.sh>) | 631 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/logs — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [foo.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/logs/foo.txt>) | 0 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images — 22 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [2020.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/2020.gif>) | 13956820 | Hình/media/paper/report; không tự là raw samples |
| [2020.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/2020.png>) | 878118 | Hình/media/paper/report; không tự là raw samples |
| [assignment_img1.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/assignment_img1.png>) | 177206 | Hình/media/paper/report; không tự là raw samples |
| [assignment_img2.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/assignment_img2.png>) | 244473 | Hình/media/paper/report; không tự là raw samples |
| [assignment_img3.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/assignment_img3.png>) | 470258 | Hình/media/paper/report; không tự là raw samples |
| [crash.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/crash.gif>) | 8783359 | Hình/media/paper/report; không tự là raw samples |
| [crash.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/crash.png>) | 394042 | Hình/media/paper/report; không tự là raw samples |
| [dep.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/dep.gif>) | 11265 | Hình/media/paper/report; không tự là raw samples |
| [downwash.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/downwash.gif>) | 7819814 | Hình/media/paper/report; không tự là raw samples |
| [downwash.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/downwash.png>) | 690148 | Hình/media/paper/report; không tự là raw samples |
| [helix.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/helix.gif>) | 8297446 | Hình/media/paper/report; không tự là raw samples |
| [helix.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/helix.png>) | 908397 | Hình/media/paper/report; không tự là raw samples |
| [learn1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/learn1.gif>) | 96828 | Hình/media/paper/report; không tự là raw samples |
| [learn2.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/learn2.gif>) | 754025 | Hình/media/paper/report; không tự là raw samples |
| [learn3.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/learn3.gif>) | 249157 | Hình/media/paper/report; không tự là raw samples |
| [learn4.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/learn4.gif>) | 648783 | Hình/media/paper/report; không tự là raw samples |
| [rgb.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/rgb.gif>) | 398403 | Hình/media/paper/report; không tự là raw samples |
| [seg.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/seg.gif>) | 31235 | Hình/media/paper/report; không tự là raw samples |
| [trace_comparison.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/trace_comparison.gif>) | 21094277 | Hình/media/paper/report; không tự là raw samples |
| [trace_comparison.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/trace_comparison.png>) | 486754 | Hình/media/paper/report; không tự là raw samples |
| [wp.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/wp.gif>) | 14754966 | Hình/media/paper/report; không tự là raw samples |
| [wp.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/readme_images/wp.png>) | 446215 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/videos — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [foo.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/files/videos/foo.txt>) | 0 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/__init__.py>) | 1299 | Khởi tạo namespace hoặc re-export API |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [architrave.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets/architrave.urdf>) | 668 | Model/geometry/asset và cấu hình drone |
| [cf2.dae](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets/cf2.dae>) | 531600 | Model/geometry/asset và cấu hình drone |
| [cf2p.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets/cf2p.urdf>) | 2926 | Model/geometry/asset và cấu hình drone |
| [cf2x.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets/cf2x.urdf>) | 2932 | Model/geometry/asset và cấu hình drone |
| [hb.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets/hb.urdf>) | 3277 | Model/geometry/asset và cấu hình drone |
| [quad.obj](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/assets/quad.obj>) | 49525 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [BaseControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/BaseControl.py>) | 9776 | Controller, mixer hoặc đổi cấp lệnh |
| [DSLPIDControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/DSLPIDControl.py>) | 12766 | Controller, mixer hoặc đổi cấp lệnh |
| [SimplePIDControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/SimplePIDControl.py>) | 10839 | Controller, mixer hoặc đổi cấp lệnh |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/control/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [BaseAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/BaseAviary.py>) | 54580 | Environment/task interface |
| [CtrlAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/CtrlAviary.py>) | 8328 | Environment/task interface |
| [DynAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/DynAviary.py>) | 9538 | Environment/task interface |
| [VelocityAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/VelocityAviary.py>) | 10224 | Environment/task interface |
| [VisionAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/VisionAviary.py>) | 11024 | Environment/task interface |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/__init__.py>) | 250 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [BaseMultiagentAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/BaseMultiagentAviary.py>) | 19060 | Environment/task interface |
| [FlockAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/FlockAviary.py>) | 11788 | Environment/task interface |
| [LeaderFollowerAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/LeaderFollowerAviary.py>) | 9730 | Environment/task interface |
| [MeetupAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/MeetupAviary.py>) | 9477 | Environment/task interface |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/multi_agent_rl/__init__.py>) | 344 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [BaseSingleAgentAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/BaseSingleAgentAviary.py>) | 19368 | Environment/task interface |
| [FlyThruGateAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/FlyThruGateAviary.py>) | 9600 | Environment/task interface |
| [HoverAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/HoverAviary.py>) | 8373 | Environment/task interface |
| [TakeoffAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/TakeoffAviary.py>) | 8411 | Environment/task interface |
| [TuneAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/TuneAviary.py>) | 10349 | Environment/task interface |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/envs/single_agent_rl/__init__.py>) | 422 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [Logger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils/Logger.py>) | 19575 | Tiện ích dữ liệu/metric/plot/geometry |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/gym_pybullet_drones/utils/utils.py>) | 5344 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2 — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/.gitignore>) | 634 | Tệp hỗ trợ; kiểm theo folder/README |
| [ros2_and_pkg_setups.bash](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/ros2_and_pkg_setups.bash>) | 231 | Tệp hỗ trợ; kiểm theo folder/README |
| [ros2_and_pkg_setups.zsh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/ros2_and_pkg_setups.zsh>) | 231 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [package.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/package.xml>) | 765 | Metadata/model/config; kiểm consumer và đơn vị |
| [setup.cfg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/setup.cfg>) | 121 | Tệp hỗ trợ; kiểm theo folder/README |
| [setup.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/setup.py>) | 839 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/resource — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [ros2_gym_pybullet_drones](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/resource/ros2_gym_pybullet_drones>) | 0 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [aviary_wrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/aviary_wrapper.py>) | 3789 | Module/script; xem symbols và source để biết call path |
| [random_control.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/ros2_gym_pybullet_drones/random_control.py>) | 3031 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [test_copyright.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test/test_copyright.py>) | 813 | Kiểm thử/evaluation theo workflow của repo |
| [test_flake8.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test/test_flake8.py>) | 909 | Kiểm thử/evaluation theo workflow của repo |
| [test_pep257.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones-paper2021/ros2/src/ros2_gym_pybullet_drones/test/test_pep257.py>) | 826 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/.github — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [dependabot.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/.github/dependabot.yml>) | 379 | Metadata/model/config; kiểm consumer và đơn vị |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/.github/workflows — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [test.yml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/.github/workflows/test.yml>) | 687 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/__init__.py>) | 464 | Khởi tạo namespace hoặc re-export API |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets — 15 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [architrave.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/architrave.urdf>) | 668 | Model/geometry/asset và cấu hình drone |
| [beta-presets-bak.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/beta-presets-bak.txt>) | 1388 | Model/geometry/asset và cấu hình drone |
| [beta-traj.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/beta-traj.csv>) | 2031427 | Model/geometry/asset và cấu hình drone |
| [box.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/box.urdf>) | 405 | Model/geometry/asset và cấu hình drone |
| [cf2.dae](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/cf2.dae>) | 531600 | Model/geometry/asset và cấu hình drone |
| [cf2p.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/cf2p.urdf>) | 2931 | Model/geometry/asset và cấu hình drone |
| [cf2x.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/cf2x.urdf>) | 2937 | Model/geometry/asset và cấu hình drone |
| [clone_bfs.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/clone_bfs.sh>) | 2574 | Model/geometry/asset và cấu hình drone |
| [eeprom.bin](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/eeprom.bin>) | 32768 | Model/geometry/asset và cấu hình drone |
| [ffmpeg_png2mp4.sh](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/ffmpeg_png2mp4.sh>) | 617 | Model/geometry/asset và cấu hình drone |
| [helix.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/helix.gif>) | 8297446 | Model/geometry/asset và cấu hình drone |
| [helix.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/helix.png>) | 908397 | Model/geometry/asset và cấu hình drone |
| [marl.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/marl.gif>) | 1665718 | Model/geometry/asset và cấu hình drone |
| [racer.urdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/racer.urdf>) | 2658 | Model/geometry/asset và cấu hình drone |
| [rl.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/assets/rl.gif>) | 1510652 | Model/geometry/asset và cấu hình drone |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [BaseControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/BaseControl.py>) | 9694 | Controller, mixer hoặc đổi cấp lệnh |
| [CTBRControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py>) | 11359 | Controller, mixer hoặc đổi cấp lệnh |
| [DSLPIDControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/DSLPIDControl.py>) | 14056 | Controller, mixer hoặc đổi cấp lệnh |
| [MRACControl.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/MRACControl.py>) | 5991 | Controller, mixer hoặc đổi cấp lệnh |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/control/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs — 8 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [BaseAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/BaseAviary.py>) | 56087 | Environment/task interface |
| [BaseRLAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/BaseRLAviary.py>) | 17768 | Environment/task interface |
| [BetaAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/BetaAviary.py>) | 13932 | Environment/task interface |
| [CtrlAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/CtrlAviary.py>) | 8020 | Environment/task interface |
| [HoverAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/HoverAviary.py>) | 4748 | Environment/task interface |
| [MultiHoverAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/MultiHoverAviary.py>) | 5550 | Environment/task interface |
| [VelocityAviary.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/VelocityAviary.py>) | 9808 | Environment/task interface |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/envs/__init__.py>) | 322 | Environment/task interface |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/__init__.py>) | 0 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [beta.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/beta.py>) | 7725 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [debug.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/debug.py>) | 6062 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [downwash.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/downwash.py>) | 6067 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [learn.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/learn.py>) | 9664 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [mrac.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/mrac.py>) | 4038 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [pettingzoo_multiagent.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/pettingzoo_multiagent.py>) | 11318 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [pid.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/pid.py>) | 10236 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [pid_velocity.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/pid_velocity.py>) | 7733 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [play.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/examples/play.py>) | 3295 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [Logger.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/Logger.py>) | 20179 | Tiện ích dữ liệu/metric/plot/geometry |
| [PettingZooWrapper.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/PettingZooWrapper.py>) | 8301 | Tiện ích dữ liệu/metric/plot/geometry |
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry |
| [enums.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/enums.py>) | 2156 | Tiện ích dữ liệu/metric/plot/geometry |
| [utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/gym_pybullet_drones/utils/utils.py>) | 1527 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [test_build.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_build.py>) | 209 | Kiểm thử/evaluation theo workflow của repo |
| [test_examples.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_examples.py>) | 890 | Kiểm thử/evaluation theo workflow của repo |
| [test_pettingzoo.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_pettingzoo.py>) | 1932 | Kiểm thử/evaluation theo workflow của repo |
| [test_vision_attr.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/gym-pybullet-drones/tests/test_vision_attr.py>) | 656 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026 — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/LICENSE>) | 1546 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/README.md>) | 18724 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [dataset_battery_profiles.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/dataset_battery_profiles.pdf>) | 26815 | Hình/media/paper/report; không tự là raw samples |
| [dataset_sensor_agreement_B2_circle_slow_rep01.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/dataset_sensor_agreement_B2_circle_slow_rep01.pdf>) | 43027 | Hình/media/paper/report; không tự là raw samples |
| [dataset_sensor_agreement_B3_figure8_fast_rep01.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/dataset_sensor_agreement_B3_figure8_fast_rep01.pdf>) | 51206 | Hình/media/paper/report; không tự là raw samples |
| [task3_trefoil_error_timeseries.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/task3_trefoil_error_timeseries.pdf>) | 46727 | Hình/media/paper/report; không tự là raw samples |
| [task3_trefoil_trajectory_overlay.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/task3_trefoil_trajectory_overlay.pdf>) | 30170 | Hình/media/paper/report; không tự là raw samples |
| [task3_trefoil_velocity_error.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/task3_trefoil_velocity_error.pdf>) | 51182 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [dataset_summary_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/dataset_summary_table.csv>) | 239 | Bảng kết quả; không phải flight ground truth |
| [dataset_summary_table.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/dataset_summary_table.tex>) | 601 | Tệp hỗ trợ; kiểm theo folder/README |
| [task1_model_comparison_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task1_model_comparison_table.csv>) | 288 | Bảng kết quả; không phải flight ground truth |
| [task1_model_comparison_table.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task1_model_comparison_table.tex>) | 598 | Tệp hỗ trợ; kiểm theo folder/README |
| [task2_performance_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task2_performance_table.csv>) | 294 | Bảng kết quả; không phải flight ground truth |
| [task2_performance_table.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task2_performance_table.tex>) | 631 | Tệp hỗ trợ; kiểm theo folder/README |
| [task3_evaluation_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task3_evaluation_table.csv>) | 552 | Bảng kết quả; không phải flight ground truth |
| [task3_evaluation_table.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task3_evaluation_table.tex>) | 1072 | Tệp hỗ trợ; kiểm theo folder/README |
| [task3_trefoil_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task3_trefoil_table.csv>) | 359 | Bảng kết quả; không phải flight ground truth |
| [task3_trefoil_table.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/results/tables/task3_trefoil_table.tex>) | 779 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.git](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.git>) | 124 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitattributes](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.gitattributes>) | 133 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.gitignore>) | 60 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/README.md>) | 7709 | Tệp hỗ trợ; kiểm theo folder/README |
| [requirements.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/requirements.txt>) | 184 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/.gitignore>) | 184 | Tệp hỗ trợ; kiểm theo folder/README |
| [deployment.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/deployment.xml>) | 2204 | Metadata/model/config; kiểm consumer và đơn vị |
| [misc.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/misc.xml>) | 328 | Metadata/model/config; kiểm consumer và đơn vị |
| [modules.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/modules.xml>) | 309 | Metadata/model/config; kiểm consumer và đơn vị |
| [nanodrone-sysid-benchmark.iml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/nanodrone-sysid-benchmark.iml>) | 510 | Tệp hỗ trợ; kiểm theo folder/README |
| [vcs.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/vcs.xml>) | 172 | Metadata/model/config; kiểm consumer và đơn vị |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/inspectionProfiles — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [profiles_settings.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/.idea/inspectionProfiles/profiles_settings.xml>) | 179 | Metadata/model/config; kiểm consumer và đơn vị |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/animations — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chirp_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/animations/chirp_run1.gif>) | 5035396 | Hình/media/paper/report; không tự là raw samples |
| [melon_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/animations/melon_run1.gif>) | 12267542 | Hình/media/paper/report; không tự là raw samples |
| [random_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/animations/random_run1.gif>) | 11345932 | Hình/media/paper/report; không tự là raw samples |
| [square_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/animations/square_run1.gif>) | 2212651 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test/melon_20251017_run1.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [melon_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test/melon_20251017_run2.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [melon_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/test/melon_20251017_run3.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chirp_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run1.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [chirp_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run2.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [chirp_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run3.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [chirp_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/chirp_20251017_run4.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [random_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run1.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [random_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run2.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [random_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run3.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [random_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/random_20251017_run4.csv>) | 132 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [square_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run1.csv>) | 131 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [square_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run2.csv>) | 131 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [square_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run3.csv>) | 131 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |
| [square_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/data/train/square_20251017_run4.csv>) | 131 | Task1 dataset snapshot; kiểm LFS pointer trước khi đọc |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/dataset — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [dataset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/dataset/dataset.py>) | 8723 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/examples — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/examples/eda.ipynb>) | 42979 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures — 17 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [boxplots_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/boxplots_models.pdf>) | 33381 | Hình/media/paper/report; không tự là raw samples |
| [forces_non_idealities.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/forces_non_idealities.pdf>) | 138098 | Hình/media/paper/report; không tự là raw samples |
| [inputs_square.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/inputs_square.pdf>) | 215897 | Hình/media/paper/report; không tự là raw samples |
| [kf_leastsquare.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/kf_leastsquare.pdf>) | 47266 | Hình/media/paper/report; không tự là raw samples |
| [lineplots_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/lineplots_models.pdf>) | 198654 | Hình/media/paper/report; không tự là raw samples |
| [new_lineplots_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/new_lineplots_models.pdf>) | 102533 | Hình/media/paper/report; không tự là raw samples |
| [new_metrics_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/new_metrics_models.pdf>) | 38705 | Hình/media/paper/report; không tự là raw samples |
| [r2_score_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/r2_score_models.pdf>) | 93936 | Hình/media/paper/report; không tự là raw samples |
| [rmse_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/rmse_models.pdf>) | 94344 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_1.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/thrust_timeseries_1.pdf>) | 51402 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_2.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/thrust_timeseries_2.pdf>) | 81049 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_3.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/thrust_timeseries_3.pdf>) | 82008 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/thrust_timeseries_mean_std.pdf>) | 333283 | Hình/media/paper/report; không tự là raw samples |
| [torque_x_comparison_zoomed.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/torque_x_comparison_zoomed.pdf>) | 43515 | Hình/media/paper/report; không tự là raw samples |
| [torque_x_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/torque_x_timeseries_mean_std.pdf>) | 51675 | Hình/media/paper/report; không tự là raw samples |
| [torque_y_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/torque_y_timeseries_mean_std.pdf>) | 324045 | Hình/media/paper/report; không tự là raw samples |
| [torque_z_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/figures/torque_z_timeseries_mean_std.pdf>) | 290976 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/media — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chirp.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/media/chirp.jpg>) | 16323 | Hình/media/paper/report; không tự là raw samples |
| [melon.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/media/melon.jpg>) | 59954 | Hình/media/paper/report; không tự là raw samples |
| [random.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/media/random.jpg>) | 62288 | Hình/media/paper/report; không tự là raw samples |
| [square.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/media/square.jpg>) | 30357 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/models — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/models/models.py>) | 15459 | Model definitions hoặc fitted model artifacts |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [benchmark-results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/benchmark-results.csv>) | 2108 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/lstm — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.DS_Store](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/lstm/.DS_Store>) | 6148 | Tệp hỗ trợ; kiểm theo folder/README |
| [lstm-init.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/lstm/lstm-init.onnx>) | 8081 | Serialized model/data; kiểm schema/normalizer/LFS |
| [lstm-loop.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/lstm/lstm-loop.onnx>) | 96224 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/phys+residual — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [phys+residual.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/phys+residual/phys+residual.onnx>) | 147617 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/physical — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [physical.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/physical/physical.onnx>) | 71212 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/residual — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [residual.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/export/residual/residual.onnx>) | 76114 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/models — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [lstm_random_square_chirp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/models/lstm_random_square_chirp.pt>) | 313647 | Model definitions hoặc fitted model artifacts |
| [phys+res_random_square_chirp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/models/phys+res_random_square_chirp.pt>) | 240730 | Model definitions hoặc fitted model artifacts |
| [residual_random_square_chirp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/models/residual_random_square_chirp.pt>) | 237886 | Model definitions hoặc fitted model artifacts |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/baseline_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/baseline_model_multistep/melon_multistep.csv>) | 134 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/lstm_random_square_chirp_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/lstm_random_square_chirp_model_multistep/melon_multistep.csv>) | 134 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/phys+res_random_square_chirp_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/phys+res_random_square_chirp_model_multistep/melon_multistep.csv>) | 134 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/physics_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/physics_model_multistep/melon_multistep.csv>) | 134 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/residual_random_square_chirp_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/out/predictions/residual_random_square_chirp_model_multistep/melon_multistep.csv>) | 134 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/results — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [model_comparison.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/results/model_comparison.ipynb>) | 848916 | Notebook; xem execution summary trước khi dùng |
| [model_comparison.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/results/model_comparison.py>) | 5413 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random/trajectories.json>) | 98 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_chirp/trajectories.json>) | 116 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_melon_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_melon_chirp/trajectories.json>) | 135 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_melon_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_melon_chirp/x_scaler.pkl>) | 815 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_v2_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_v2_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_v2_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/lstm_v2_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_v2_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_v2_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_v2_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/neural_v2_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_v2_random_square_chirp — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_v2_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/phys+res_v2_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/residual_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/residual_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/residual_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/scalers/residual_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [test_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_lstm.py>) | 9518 | Kiểm thử/evaluation theo workflow của repo |
| [test_naive.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_naive.py>) | 3652 | Kiểm thử/evaluation theo workflow của repo |
| [test_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_phys+res.py>) | 7132 | Kiểm thử/evaluation theo workflow của repo |
| [test_physics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_physics.py>) | 4569 | Kiểm thử/evaluation theo workflow của repo |
| [test_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/test/test_residual.py>) | 9759 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [losses.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/losses.py>) | 8149 | Huấn luyện model theo workflow upstream |
| [thurst_drag_coeff_identification.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/thurst_drag_coeff_identification.ipynb>) | 666922 | Huấn luyện model theo workflow upstream |
| [train_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/train_lstm.py>) | 7155 | Huấn luyện model theo workflow upstream |
| [train_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/train_phys+res.py>) | 7816 | Huấn luyện model theo workflow upstream |
| [train_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/train/train_residual.py>) | 7625 | Huấn luyện model theo workflow upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry |
| [export_models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/export_models.py>) | 3495 | Tiện ích dữ liệu/metric/plot/geometry |
| [latex_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/latex_utils.py>) | 3724 | Tiện ích dữ liệu/metric/plot/geometry |
| [metrics_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/metrics_utils.py>) | 3197 | Tiện ích dữ liệu/metric/plot/geometry |
| [plot_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/plot_utils.py>) | 25706 | Tiện ích dữ liệu/metric/plot/geometry |
| [quat_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/quat_utils.py>) | 3366 | Tiện ích dữ liệu/metric/plot/geometry |
| [topic_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task1_sysid/utils/topic_utils.py>) | 15094 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/__init__.py>) | 82 | Khởi tạo namespace hoặc re-export API |
| [benchmark_classical_vs_learned.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/benchmark_classical_vs_learned.py>) | 35091 | Module/script; xem symbols và source để biết call path |
| [plot_from_saved_csv.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/plot_from_saved_csv.py>) | 8445 | Module/script; xem symbols và source để biết call path |
| [run_task2.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/run_task2.py>) | 21727 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/__init__.py>) | 66 | Khởi tạo namespace hoặc re-export API |
| [bc_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/bc_lstm.py>) | 8046 | Module/script; xem symbols và source để biết call path |
| [bc_mlp.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/bc_mlp.py>) | 2907 | Module/script; xem symbols và source để biết call path |
| [mppi_controller.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/baselines/mppi_controller.py>) | 7202 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/data — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/data/__init__.py>) | 68 | Khởi tạo namespace hoặc re-export API |
| [loader.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/data/loader.py>) | 8658 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/debug — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [sanity_check_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/debug/sanity_check_dynamics.py>) | 6472 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/dynamics — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/dynamics/__init__.py>) | 73 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |
| [learned_dynamics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/dynamics/learned_dynamics.py>) | 6239 | Mô hình dynamics hoặc nhận dạng/parameters liên quan |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation/__init__.py>) | 73 | Khởi tạo namespace hoặc re-export API |
| [metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation/metrics.py>) | 3790 | Module/script; xem symbols và source để biết call path |
| [rollout.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/evaluation/rollout.py>) | 5093 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/pid_mell_data — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [mell_aligned.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/pid_mell_data/mell_aligned.csv>) | 2089439 | Dữ liệu/bảng; xem header, location và LFS status |
| [pid_aligned.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/pid_mell_data/pid_aligned.csv>) | 2190715 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [split_metadata.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/split_metadata.json>) | 10175 | Manifest/config/summary/log; đọc schema và provenance |
| [summary.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/summary.json>) | 18309 | Manifest/config/summary/log; đọc schema và provenance |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/checkpoints — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [bc_lstm.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/checkpoints/bc_lstm.pt>) | 860364 | Serialized model/data; kiểm schema/normalizer/LFS |
| [bc_mlp_policy.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/checkpoints/bc_mlp_policy.pt>) | 27163 | Serialized model/data; kiểm schema/normalizer/LFS |
| [dynamics_mlp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/checkpoints/dynamics_mlp.pt>) | 563772 | Serialized model/data; kiểm schema/normalizer/LFS |
| [obs_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/checkpoints/obs_scaler.pkl>) | 951 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures — 32 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [fig_task2_3d_trajectory.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_3d_trajectory.pdf>) | 20553 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_3d_trajectory.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_3d_trajectory.png>) | 156754 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_closed_loop_xyz.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_closed_loop_xyz.pdf>) | 21520 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_closed_loop_xyz.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_closed_loop_xyz.png>) | 194759 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_closed_loop_xyz_custom.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_closed_loop_xyz_custom.pdf>) | 22368 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_closed_loop_xyz_custom.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_closed_loop_xyz_custom.png>) | 200767 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_error_timeseries.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_error_timeseries.pdf>) | 37411 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_error_timeseries.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_error_timeseries.png>) | 193126 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_main_comparison_bar.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_main_comparison_bar.pdf>) | 16967 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_main_comparison_bar.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_main_comparison_bar.png>) | 62216 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_multi_metric_bar.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_multi_metric_bar.pdf>) | 13516 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_multi_metric_bar.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_multi_metric_bar.png>) | 70079 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_open_loop_motor.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_open_loop_motor.pdf>) | 204118 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_open_loop_motor.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_open_loop_motor.png>) | 330391 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_open_loop_motor_custom.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_open_loop_motor_custom.pdf>) | 80913 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_open_loop_motor_custom.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_open_loop_motor_custom.png>) | 324352 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_per_axis_rmse.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_per_axis_rmse.pdf>) | 12074 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_per_axis_rmse.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_per_axis_rmse.png>) | 35199 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_rmse_vs_battery.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_rmse_vs_battery.pdf>) | 13869 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_rmse_vs_battery.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_rmse_vs_battery.png>) | 51567 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_rmse_vs_trajectory_type.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_rmse_vs_trajectory_type.pdf>) | 11261 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_rmse_vs_trajectory_type.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_rmse_vs_trajectory_type.png>) | 39939 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_speed_analysis.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_speed_analysis.pdf>) | 15926 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_speed_analysis.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_speed_analysis.png>) | 60293 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_tracking_error_boxplot.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_tracking_error_boxplot.pdf>) | 14700 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_tracking_error_boxplot.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_tracking_error_boxplot.png>) | 71990 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_tracking_xyz_mellinger.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_tracking_xyz_mellinger.pdf>) | 26647 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_tracking_xyz_mellinger.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_tracking_xyz_mellinger.png>) | 205103 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_tracking_xyz_pid.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_tracking_xyz_pid.pdf>) | 27812 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_tracking_xyz_pid.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_tracking_xyz_pid.png>) | 198267 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_training_curves.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_training_curves.pdf>) | 16492 | Hình/media/paper/report; không tự là raw samples |
| [fig_task2_training_curves.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/figures/fig_task2_training_curves.png>) | 89398 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/plot_data — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [task2_rep_closed_loop_xyz.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/plot_data/task2_rep_closed_loop_xyz.csv>) | 514778 | Bảng kết quả; không phải flight ground truth |
| [task2_rep_open_loop_motors.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/plot_data/task2_rep_open_loop_motors.csv>) | 856479 | Bảng kết quả; không phải flight ground truth |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables — 13 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [table_task2_classical_per_run.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_classical_per_run.csv>) | 8208 | Bảng kết quả; không phải flight ground truth |
| [table_task2_classical_speed_summary.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_classical_speed_summary.csv>) | 2092 | Bảng kết quả; không phải flight ground truth |
| [table_task2_classical_speed_summary.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_classical_speed_summary.tex>) | 1045 | Tệp hỗ trợ; kiểm theo folder/README |
| [table_task2_closed_loop_main.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_closed_loop_main.csv>) | 908 | Bảng kết quả; không phải flight ground truth |
| [table_task2_closed_loop_main.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_closed_loop_main.tex>) | 664 | Tệp hỗ trợ; kiểm theo folder/README |
| [table_task2_combined_comparison.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_combined_comparison.csv>) | 1251 | Bảng kết quả; không phải flight ground truth |
| [table_task2_combined_comparison.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_combined_comparison.tex>) | 1244 | Tệp hỗ trợ; kiểm theo folder/README |
| [table_task2_open_loop_imitation.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_open_loop_imitation.csv>) | 319 | Bảng kết quả; không phải flight ground truth |
| [table_task2_open_loop_imitation.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_open_loop_imitation.tex>) | 284 | Tệp hỗ trợ; kiểm theo folder/README |
| [table_task2_per_trajectory_type.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_per_trajectory_type.csv>) | 224 | Bảng kết quả; không phải flight ground truth |
| [table_task2_per_trajectory_type.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/table_task2_per_trajectory_type.tex>) | 265 | Tệp hỗ trợ; kiểm theo folder/README |
| [task2_closed_loop_metrics_per_traj.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/task2_closed_loop_metrics_per_traj.csv>) | 7039 | Bảng kết quả; không phải flight ground truth |
| [task2_closed_loop_metrics_per_traj.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/results/tables/task2_closed_loop_metrics_per_traj.tex>) | 4682 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/visualization — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/visualization/__init__.py>) | 52 | Khởi tạo namespace hoặc re-export API |
| [plots.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task2_control/visualization/plots.py>) | 10446 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [run_task3_trefoil.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/run_task3_trefoil.py>) | 24593 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil — 15 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [B9_trefoil_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep1.csv>) | 2024547 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep2.csv>) | 2130192 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep3.csv>) | 2112747 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_fast_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep4.csv>) | 2127358 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_fast_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_fast_rep5.csv>) | 2131767 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep1.csv>) | 2101466 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep2.csv>) | 2101171 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep3.csv>) | 2097837 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep4.csv>) | 2101466 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_medium_rep5.csv>) | 2099793 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep1.csv>) | 1203763 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep2.csv>) | 1206973 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep3.csv>) | 1211675 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep4.csv>) | 1214083 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/mellinger_trefoil/B9_trefoil_slow_rep5.csv>) | 1219860 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil — 13 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [B9_trefoil_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_fast_rep1.csv>) | 2184129 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_fast_rep2.csv>) | 2203628 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep1.csv>) | 2190315 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep2.csv>) | 2183002 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep3.csv>) | 2189677 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep4.csv>) | 2024578 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_medium_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep5.csv>) | 2183002 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep1.csv>) | 1260706 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep2.csv>) | 1257138 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep3.csv>) | 1260645 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep4.csv>) | 1258544 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep5.csv>) | 1253926 | Dữ liệu/bảng; xem header, location và LFS status |
| [B9_trefoil_slow_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_slow_rep6.csv>) | 1257198 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results/tables — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [task3_trefoil_table.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results/tables/task3_trefoil_table.csv>) | 359 | Bảng kết quả; không phải flight ground truth |
| [task3_trefoil_table.tex](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/task3_stateEst/results/tables/task3_trefoil_table.tex>) | 779 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry |
| [__init__.pyc](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/__init__.pyc>) | 115 | Tiện ích dữ liệu/metric/plot/geometry |
| [data_loader.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/data_loader.py>) | 8371 | Tiện ích dữ liệu/metric/plot/geometry |
| [metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/metrics.py>) | 10112 | Tiện ích dữ liệu/metric/plot/geometry |
| [plotting.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/benchmarks/utils/plotting.py>) | 6063 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset — 215 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [A1b_multisine_sysid_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep1.csv>) | 4860154 | Raw aligned NanoBench flight log52 cột |
| [A1b_multisine_sysid_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep1_metadata.yaml>) | 715 | Metadata flight NanoBench đi cùng CSV |
| [A1b_multisine_sysid_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep2.csv>) | 4848187 | Raw aligned NanoBench flight log52 cột |
| [A1b_multisine_sysid_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/A1b_multisine_sysid_rep2_metadata.yaml>) | 716 | Metadata flight NanoBench đi cùng CSV |
| [B10_lissajous_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_fast_rep1.csv>) | 2833468 | Raw aligned NanoBench flight log52 cột |
| [B10_lissajous_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_fast_rep1_metadata.yaml>) | 650 | Metadata flight NanoBench đi cùng CSV |
| [B10_lissajous_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_slow_rep1.csv>) | 2827368 | Raw aligned NanoBench flight log52 cột |
| [B10_lissajous_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B10_lissajous_slow_rep1_metadata.yaml>) | 650 | Metadata flight NanoBench đi cùng CSV |
| [B11_random_waypoints_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep1.csv>) | 4848903 | Raw aligned NanoBench flight log52 cột |
| [B11_random_waypoints_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep1_metadata.yaml>) | 702 | Metadata flight NanoBench đi cùng CSV |
| [B11_random_waypoints_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep2.csv>) | 4845719 | Raw aligned NanoBench flight log52 cột |
| [B11_random_waypoints_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B11_random_waypoints_rep2_metadata.yaml>) | 702 | Metadata flight NanoBench đi cùng CSV |
| [B12_staircase_climb_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B12_staircase_climb_rep1.csv>) | 4883120 | Raw aligned NanoBench flight log52 cột |
| [B12_staircase_climb_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B12_staircase_climb_rep1_metadata.yaml>) | 638 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep1.csv>) | 1787788 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep1_metadata.yaml>) | 571 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep2.csv>) | 2827994 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep2_metadata.yaml>) | 571 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep3.csv>) | 2831923 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_fast_rep3_metadata.yaml>) | 571 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep1.csv>) | 1821596 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep1_metadata.yaml>) | 574 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep2.csv>) | 2835083 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep2_metadata.yaml>) | 573 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep3.csv>) | 2846167 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_medium_rep3_metadata.yaml>) | 573 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep1.csv>) | 1820001 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep1_metadata.yaml>) | 572 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep2.csv>) | 2831771 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep2_metadata.yaml>) | 571 | Metadata flight NanoBench đi cùng CSV |
| [B2_circle_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep3.csv>) | 2832355 | Raw aligned NanoBench flight log52 cột |
| [B2_circle_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B2_circle_slow_rep3_metadata.yaml>) | 571 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep1.csv>) | 1789711 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep1_metadata.yaml>) | 577 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep2.csv>) | 2834563 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_fast_rep2_metadata.yaml>) | 578 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep1.csv>) | 1653020 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep1_metadata.yaml>) | 580 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep2.csv>) | 2824619 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep2_metadata.yaml>) | 580 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep3.csv>) | 2812708 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_medium_rep3_metadata.yaml>) | 579 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep1.csv>) | 1784166 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep1_metadata.yaml>) | 577 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep2.csv>) | 2829416 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep2_metadata.yaml>) | 577 | Metadata flight NanoBench đi cùng CSV |
| [B3_figure8_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep3.csv>) | 2830815 | Raw aligned NanoBench flight log52 cột |
| [B3_figure8_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B3_figure8_slow_rep3_metadata.yaml>) | 577 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_fast_mell_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_mell_rep1.csv>) | 2810262 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_fast_mell_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_mell_rep1_metadata.yaml>) | 599 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep1.csv>) | 2830708 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep1_metadata.yaml>) | 598 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep2.csv>) | 2832555 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep2_metadata.yaml>) | 599 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep3.csv>) | 2834547 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_fast_rep3_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep1.csv>) | 2831317 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep1_metadata.yaml>) | 602 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep2.csv>) | 2827727 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep2_metadata.yaml>) | 600 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep3.csv>) | 2822126 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_medium_rep3_metadata.yaml>) | 602 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_rep1.csv>) | 2820136 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_rep1_metadata.yaml>) | 593 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep1.csv>) | 2825010 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep1_metadata.yaml>) | 598 | Metadata flight NanoBench đi cùng CSV |
| [B5_helix_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep2.csv>) | 2827503 | Raw aligned NanoBench flight log52 cột |
| [B5_helix_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B5_helix_slow_rep2_metadata.yaml>) | 598 | Metadata flight NanoBench đi cùng CSV |
| [B6_linear_ramp_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep1.csv>) | 2151641 | Raw aligned NanoBench flight log52 cột |
| [B6_linear_ramp_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep1_metadata.yaml>) | 605 | Metadata flight NanoBench đi cùng CSV |
| [B6_linear_ramp_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep2.csv>) | 2147720 | Raw aligned NanoBench flight log52 cột |
| [B6_linear_ramp_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep2_metadata.yaml>) | 604 | Metadata flight NanoBench đi cùng CSV |
| [B6_linear_ramp_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep3.csv>) | 2144661 | Raw aligned NanoBench flight log52 cột |
| [B6_linear_ramp_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep3_metadata.yaml>) | 602 | Metadata flight NanoBench đi cùng CSV |
| [B6_linear_ramp_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep4.csv>) | 2167388 | Raw aligned NanoBench flight log52 cột |
| [B6_linear_ramp_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B6_linear_ramp_rep4_metadata.yaml>) | 604 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep1.csv>) | 2823194 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep1_metadata.yaml>) | 589 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep2.csv>) | 2831554 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep2_metadata.yaml>) | 588 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep3.csv>) | 2829297 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_fast_rep3_metadata.yaml>) | 588 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep1.csv>) | 2833256 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep1_metadata.yaml>) | 592 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep2.csv>) | 2825925 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep2_metadata.yaml>) | 589 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep3.csv>) | 2831786 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_medium_rep3_metadata.yaml>) | 591 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep1.csv>) | 137515 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep1_metadata.yaml>) | 578 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep2.csv>) | 2831985 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep2_metadata.yaml>) | 587 | Metadata flight NanoBench đi cùng CSV |
| [B7_oval_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep3.csv>) | 2826611 | Raw aligned NanoBench flight log52 cột |
| [B7_oval_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B7_oval_slow_rep3_metadata.yaml>) | 589 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep1.csv>) | 2834673 | Raw aligned NanoBench flight log52 cột |
| [B8_star_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep1_metadata.yaml>) | 568 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep2.csv>) | 2803048 | Raw aligned NanoBench flight log52 cột |
| [B8_star_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep2_metadata.yaml>) | 567 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep3.csv>) | 2815785 | Raw aligned NanoBench flight log52 cột |
| [B8_star_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_fast_rep3_metadata.yaml>) | 569 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep1.csv>) | 2830221 | Raw aligned NanoBench flight log52 cột |
| [B8_star_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep1_metadata.yaml>) | 569 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep2.csv>) | 2807780 | Raw aligned NanoBench flight log52 cột |
| [B8_star_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep2_metadata.yaml>) | 571 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep3.csv>) | 2809248 | Raw aligned NanoBench flight log52 cột |
| [B8_star_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_medium_rep3_metadata.yaml>) | 569 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep1.csv>) | 2824222 | Raw aligned NanoBench flight log52 cột |
| [B8_star_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep1_metadata.yaml>) | 565 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep2.csv>) | 2805099 | Raw aligned NanoBench flight log52 cột |
| [B8_star_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep2_metadata.yaml>) | 568 | Metadata flight NanoBench đi cùng CSV |
| [B8_star_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep3.csv>) | 2806974 | Raw aligned NanoBench flight log52 cột |
| [B8_star_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B8_star_slow_rep3_metadata.yaml>) | 569 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep1.csv>) | 1925351 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep10.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep10.csv>) | 2845410 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep10_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep10_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep11.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep11.csv>) | 2810729 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep11_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep11_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep12.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep12.csv>) | 2817428 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep12_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep12_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep13.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep13.csv>) | 2823580 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep13_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep13_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep14.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep14.csv>) | 2830563 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep14_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep14_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep15.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep15.csv>) | 2867808 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep15_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep15_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep1_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep2.csv>) | 2887607 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep2_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep3.csv>) | 2867808 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep3_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep4.csv>) | 2818749 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep4_metadata.yaml>) | 593 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep5.csv>) | 2845410 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep5_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep5_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep6.csv>) | 2810729 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep6_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep6_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep7.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep7.csv>) | 2817428 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep7_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep7_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep8.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep8.csv>) | 2823580 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep8_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep8_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_fast_rep9.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep9.csv>) | 2887607 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_fast_rep9_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_fast_rep9_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep1.csv>) | 2803278 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep10.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep10.csv>) | 2804100 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep10_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep10_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep11.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep11.csv>) | 2805250 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep11_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep11_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep12.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep12.csv>) | 2827017 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep12_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep12_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep13.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep13.csv>) | 2831036 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep13_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep13_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep14.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep14.csv>) | 2824561 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep14_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep14_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep15.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep15.csv>) | 2842785 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep15_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep15_metadata.yaml>) | 598 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep16.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep16.csv>) | 2831036 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep16_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep16_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep1_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep2.csv>) | 2807973 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep2_metadata.yaml>) | 598 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep3.csv>) | 2804100 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep3_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep4.csv>) | 2827017 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep4_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep5.csv>) | 2831036 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep5_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep5_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep6.csv>) | 2805250 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep6_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep6_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep7.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep7.csv>) | 2804100 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep7_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep7_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep8.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep8.csv>) | 2807973 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep8_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep8_metadata.yaml>) | 598 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_medium_rep9.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep9.csv>) | 2803278 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_medium_rep9_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_medium_rep9_metadata.yaml>) | 597 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep1.csv>) | 1817533 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep10.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep10.csv>) | 1804470 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep10_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep10_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep11.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep11.csv>) | 1809939 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep11_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep11_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep12.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep12.csv>) | 1815354 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep12_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep12_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep13.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep13.csv>) | 1814272 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep13_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep13_metadata.yaml>) | 594 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep14.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep14.csv>) | 1815416 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep14_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep14_metadata.yaml>) | 594 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep15.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep15.csv>) | 1818918 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep15_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep15_metadata.yaml>) | 594 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep16.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep16.csv>) | 1819207 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep16_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep16_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep17.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep17.csv>) | 1816820 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep17_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep17_metadata.yaml>) | 594 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep18.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep18.csv>) | 1823371 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep18_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep18_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep1_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep2.csv>) | 1809667 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep2_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep3.csv>) | 1823371 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep3_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep3_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep4.csv>) | 1809939 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep4_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep4_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep5.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep5.csv>) | 1804470 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep5_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep5_metadata.yaml>) | 596 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep6.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep6.csv>) | 1806857 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep6_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep6_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep7.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep7.csv>) | 1815354 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep7_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep7_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep8.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep8.csv>) | 1809667 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep8_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep8_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [B9_trefoil_slow_rep9.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep9.csv>) | 1806857 | Raw aligned NanoBench flight log52 cột |
| [B9_trefoil_slow_rep9_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/B9_trefoil_slow_rep9_metadata.yaml>) | 595 | Metadata flight NanoBench đi cùng CSV |
| [C4_battery_drain_rep1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep1.csv>) | 9001708 | Raw aligned NanoBench flight log52 cột |
| [C4_battery_drain_rep1_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep1_metadata.yaml>) | 561 | Metadata flight NanoBench đi cùng CSV |
| [C4_battery_drain_rep2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep2.csv>) | 6128537 | Raw aligned NanoBench flight log52 cột |
| [C4_battery_drain_rep2_metadata.yaml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/C4_battery_drain_rep2_metadata.yaml>) | 553 | Metadata flight NanoBench đi cùng CSV |
| [build_dataset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanobench-iros2026/datasets/dataset/build_dataset.py>) | 8721 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitattributes](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.gitattributes>) | 133 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.gitignore>) | 60 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitmodules](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.gitmodules>) | 127 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/README.md>) | 8019 | Tệp hỗ trợ; kiểm theo folder/README |
| [requirements.txt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/requirements.txt>) | 184 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/.gitignore>) | 184 | Tệp hỗ trợ; kiểm theo folder/README |
| [deployment.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/deployment.xml>) | 2204 | Metadata/model/config; kiểm consumer và đơn vị |
| [misc.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/misc.xml>) | 420 | Metadata/model/config; kiểm consumer và đơn vị |
| [modules.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/modules.xml>) | 309 | Metadata/model/config; kiểm consumer và đơn vị |
| [nanodrone-sysid-benchmark.iml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/nanodrone-sysid-benchmark.iml>) | 602 | Tệp hỗ trợ; kiểm theo folder/README |
| [vcs.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/vcs.xml>) | 172 | Metadata/model/config; kiểm consumer và đơn vị |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/inspectionProfiles — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [profiles_settings.xml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/.idea/inspectionProfiles/profiles_settings.xml>) | 179 | Metadata/model/config; kiểm consumer và đơn vị |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/animations — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chirp_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/animations/chirp_run1.gif>) | 5035396 | Hình/media/paper/report; không tự là raw samples |
| [melon_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/animations/melon_run1.gif>) | 12267542 | Hình/media/paper/report; không tự là raw samples |
| [random_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/animations/random_run1.gif>) | 11345932 | Hình/media/paper/report; không tự là raw samples |
| [square_run1.gif](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/animations/square_run1.gif>) | 2212651 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test/melon_20251017_run1.csv>) | 2543109 | Main IDSIA flight log21 cột, train/test theo directory |
| [melon_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test/melon_20251017_run2.csv>) | 2537432 | Main IDSIA flight log21 cột, train/test theo directory |
| [melon_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/test/melon_20251017_run3.csv>) | 2549177 | Main IDSIA flight log21 cột, train/test theo directory |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chirp_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run1.csv>) | 2360840 | Main IDSIA flight log21 cột, train/test theo directory |
| [chirp_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run2.csv>) | 2352232 | Main IDSIA flight log21 cột, train/test theo directory |
| [chirp_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run3.csv>) | 2352015 | Main IDSIA flight log21 cột, train/test theo directory |
| [chirp_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/chirp_20251017_run4.csv>) | 2348369 | Main IDSIA flight log21 cột, train/test theo directory |
| [random_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run1.csv>) | 2346029 | Main IDSIA flight log21 cột, train/test theo directory |
| [random_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run2.csv>) | 2346472 | Main IDSIA flight log21 cột, train/test theo directory |
| [random_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run3.csv>) | 2355450 | Main IDSIA flight log21 cột, train/test theo directory |
| [random_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/random_20251017_run4.csv>) | 2353710 | Main IDSIA flight log21 cột, train/test theo directory |
| [square_20251017_run1.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run1.csv>) | 755523 | Main IDSIA flight log21 cột, train/test theo directory |
| [square_20251017_run2.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run2.csv>) | 744850 | Main IDSIA flight log21 cột, train/test theo directory |
| [square_20251017_run3.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run3.csv>) | 744542 | Main IDSIA flight log21 cột, train/test theo directory |
| [square_20251017_run4.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train/square_20251017_run4.csv>) | 743660 | Main IDSIA flight log21 cột, train/test theo directory |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/dataset — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [dataset.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/dataset/dataset.py>) | 8723 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/examples — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/examples/eda.ipynb>) | 44085 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures — 18 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [boxplots_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/boxplots_models.pdf>) | 33381 | Hình/media/paper/report; không tự là raw samples |
| [forces_non_idealities.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/forces_non_idealities.pdf>) | 138098 | Hình/media/paper/report; không tự là raw samples |
| [inputs_square.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/inputs_square.pdf>) | 215897 | Hình/media/paper/report; không tự là raw samples |
| [kf_leastsquare.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/kf_leastsquare.pdf>) | 47266 | Hình/media/paper/report; không tự là raw samples |
| [lineplots_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/lineplots_models.pdf>) | 198654 | Hình/media/paper/report; không tự là raw samples |
| [metrics_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/metrics_models.pdf>) | 46194 | Hình/media/paper/report; không tự là raw samples |
| [new_lineplots_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/new_lineplots_models.pdf>) | 102526 | Hình/media/paper/report; không tự là raw samples |
| [new_metrics_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/new_metrics_models.pdf>) | 38705 | Hình/media/paper/report; không tự là raw samples |
| [r2_score_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/r2_score_models.pdf>) | 93936 | Hình/media/paper/report; không tự là raw samples |
| [rmse_models.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/rmse_models.pdf>) | 94344 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_1.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/thrust_timeseries_1.pdf>) | 51402 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_2.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/thrust_timeseries_2.pdf>) | 81049 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_3.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/thrust_timeseries_3.pdf>) | 82008 | Hình/media/paper/report; không tự là raw samples |
| [thrust_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/thrust_timeseries_mean_std.pdf>) | 333283 | Hình/media/paper/report; không tự là raw samples |
| [torque_x_comparison_zoomed.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/torque_x_comparison_zoomed.pdf>) | 43515 | Hình/media/paper/report; không tự là raw samples |
| [torque_x_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/torque_x_timeseries_mean_std.pdf>) | 51675 | Hình/media/paper/report; không tự là raw samples |
| [torque_y_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/torque_y_timeseries_mean_std.pdf>) | 324045 | Hình/media/paper/report; không tự là raw samples |
| [torque_z_timeseries_mean_std.pdf](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/figures/torque_z_timeseries_mean_std.pdf>) | 290976 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/media — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chirp.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/media/chirp.jpg>) | 16323 | Hình/media/paper/report; không tự là raw samples |
| [melon.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/media/melon.jpg>) | 59954 | Hình/media/paper/report; không tự là raw samples |
| [random.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/media/random.jpg>) | 62288 | Hình/media/paper/report; không tự là raw samples |
| [square.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/media/square.jpg>) | 30357 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/models — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/models/models.py>) | 15459 | Model definitions hoặc fitted model artifacts |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.git](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/.git>) | 45 | Tệp hỗ trợ; kiểm theo folder/README |
| [.gitignore](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/.gitignore>) | 133 | Tệp hỗ trợ; kiểm theo folder/README |
| [LICENSE](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/LICENSE>) | 1505 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/README.md>) | 11856 | Tệp hỗ trợ; kiểm theo folder/README |
| [pyproject.toml](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/pyproject.toml>) | 499 | Packaging/dependency config |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [nanodrone_split_visualization.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples/nanodrone_split_visualization.ipynb>) | 1246292 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [split visualization.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/examples/split visualization.ipynb>) | 2236006 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [CED.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/CED.jpg>) | 229516 | Hình/media/paper/report; không tự là raw samples |
| [Cascaded_Tanks.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/Cascaded_Tanks.jpg>) | 192637 | Hình/media/paper/report; không tự là raw samples |
| [EMPS.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/EMPS.jpg>) | 209831 | Hình/media/paper/report; không tự là raw samples |
| [F16.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/F16.jpg>) | 403360 | Hình/media/paper/report; không tự là raw samples |
| [FineSteeringMirror.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/FineSteeringMirror.jpg>) | 730972 | Hình/media/paper/report; không tự là raw samples |
| [NanoDrone_repeatability.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/NanoDrone_repeatability.jpg>) | 670073 | Hình/media/paper/report; không tự là raw samples |
| [ParWH.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/ParWH.jpg>) | 546942 | Hình/media/paper/report; không tự là raw samples |
| [Silverbox.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/Silverbox.jpg>) | 182046 | Hình/media/paper/report; không tự là raw samples |
| [WienerHammerBenchMark.jpg](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/figures/WienerHammerBenchMark.jpg>) | 191864 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/__init__.py>) | 800 | Khởi tạo namespace hoặc re-export API |
| [benchmarks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/benchmarks.py>) | 31496 | Module/script; xem symbols và source để biết call path |
| [error_metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/error_metrics.py>) | 7094 | Module/script; xem symbols và source để biết call path |
| [nanodrone_error_metrics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/nanodrone_error_metrics.py>) | 4002 | Module/script; xem symbols và source để biết call path |
| [nanodrone_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/nanodrone_utils.py>) | 4310 | Module/script; xem symbols và source để biết call path |
| [not_splitted_benchmarks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/not_splitted_benchmarks.py>) | 6327 | Module/script; xem symbols và source để biết call path |
| [utilities.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/nonlinear_benchmarks/utilities.py>) | 10663 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples — 10 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [CED.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/CED.py>) | 1345 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [Cascaded_Tanks.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/Cascaded_Tanks.py>) | 992 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [EMPS.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/EMPS.py>) | 1143 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [F16.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/F16.py>) | 1360 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [FineSteeringMirror.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/FineSteeringMirror.py>) | 1951 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [NanoDrone.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/NanoDrone.py>) | 6178 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [ParallelWH.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/ParallelWH.py>) | 1368 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [WienerHammerBenchMark.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/WienerHammerBenchMark.py>) | 1147 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [silverbox.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/silverbox.py>) | 1877 | Ví dụ/demo, không mặc định tham gia run nhóm |
| [simple_model.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/nonlinear_benchmarks/submission_examples/simple_model.py>) | 208 | Ví dụ/demo, không mặc định tham gia run nhóm |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [benchmark-results.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/benchmark-results.csv>) | 2108 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/lstm — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [.DS_Store](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/lstm/.DS_Store>) | 6148 | Tệp hỗ trợ; kiểm theo folder/README |
| [lstm-init.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/lstm/lstm-init.onnx>) | 8081 | Serialized model/data; kiểm schema/normalizer/LFS |
| [lstm-loop.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/lstm/lstm-loop.onnx>) | 96224 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/phys+residual — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [phys+residual.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/phys+residual/phys+residual.onnx>) | 147617 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/physical — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [physical.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/physical/physical.onnx>) | 71212 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/residual — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [residual.onnx](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/export/residual/residual.onnx>) | 76114 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/models — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [lstm_random_square_chirp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/models/lstm_random_square_chirp.pt>) | 313647 | Model definitions hoặc fitted model artifacts |
| [phys+res_random_square_chirp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/models/phys+res_random_square_chirp.pt>) | 240730 | Model definitions hoặc fitted model artifacts |
| [residual_random_square_chirp.pt](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/models/residual_random_square_chirp.pt>) | 237886 | Model definitions hoặc fitted model artifacts |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/baseline_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/baseline_model_multistep/melon_multistep.csv>) | 133560074 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/hybrid_random_square_chirp_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/hybrid_random_square_chirp_model_multistep/melon_multistep.csv>) | 133716024 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/lstm_random_square_chirp_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/lstm_random_square_chirp_model_multistep/melon_multistep.csv>) | 133789216 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/mlp_random_square_chirp_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/mlp_random_square_chirp_model_multistep/melon_multistep.csv>) | 133878003 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/physics_model_multistep — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [melon_multistep.csv](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/out/predictions/physics_model_multistep/melon_multistep.csv>) | 133223268 | Predictions/output model theo horizon, không phải raw flight |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/results — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [model_comparison.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/results/model_comparison.ipynb>) | 859132 | Notebook; xem execution summary trước khi dùng |
| [model_comparison.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/results/model_comparison.py>) | 5413 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random/trajectories.json>) | 98 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_chirp/trajectories.json>) | 116 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_melon_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_melon_chirp/trajectories.json>) | 135 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_melon_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_melon_chirp/x_scaler.pkl>) | 815 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_v2_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_v2_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_v2_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/lstm_v2_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_v2_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_v2_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_v2_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/neural_v2_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_v2_random_square_chirp — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_v2_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/phys+res_v2_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/residual_random_square_chirp — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [trajectories.json](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/residual_random_square_chirp/trajectories.json>) | 173 | Manifest/config/summary/log; đọc schema và provenance |
| [u_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/residual_random_square_chirp/u_scaler.pkl>) | 711 | Serialized model/data; kiểm schema/normalizer/LFS |
| [x_scaler.pkl](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/scalers/residual_random_square_chirp/x_scaler.pkl>) | 903 | Serialized model/data; kiểm schema/normalizer/LFS |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [test_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_lstm.py>) | 9518 | Kiểm thử/evaluation theo workflow của repo |
| [test_naive.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_naive.py>) | 3652 | Kiểm thử/evaluation theo workflow của repo |
| [test_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_phys+res.py>) | 7132 | Kiểm thử/evaluation theo workflow của repo |
| [test_physics.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_physics.py>) | 4569 | Kiểm thử/evaluation theo workflow của repo |
| [test_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/test/test_residual.py>) | 9759 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [losses.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/losses.py>) | 8149 | Huấn luyện model theo workflow upstream |
| [thurst_drag_coeff_identification.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/thurst_drag_coeff_identification.ipynb>) | 666922 | Huấn luyện model theo workflow upstream |
| [train_lstm.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/train_lstm.py>) | 7155 | Huấn luyện model theo workflow upstream |
| [train_phys+res.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/train_phys+res.py>) | 7816 | Huấn luyện model theo workflow upstream |
| [train_residual.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/train/train_residual.py>) | 7625 | Huấn luyện model theo workflow upstream |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/__init__.py>) | 0 | Tiện ích dữ liệu/metric/plot/geometry |
| [export_models.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/export_models.py>) | 3495 | Tiện ích dữ liệu/metric/plot/geometry |
| [latex_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/latex_utils.py>) | 3724 | Tiện ích dữ liệu/metric/plot/geometry |
| [metrics_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/metrics_utils.py>) | 3197 | Tiện ích dữ liệu/metric/plot/geometry |
| [plot_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/plot_utils.py>) | 25764 | Tiện ích dữ liệu/metric/plot/geometry |
| [quat_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/quat_utils.py>) | 3366 | Tiện ích dữ liệu/metric/plot/geometry |
| [topic_utils.py](<D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/utils/topic_utils.py>) | 15094 | Tiện ích dữ liệu/metric/plot/geometry |

</details>

<details>
<summary>drone-paper-audit-2026-11-22/user-materials — 20 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [01_nanobench_eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/01_nanobench_eda.ipynb>) | 3105842 | Bản bảo tồn materials gốc |
| [02_idsia_sysid_eda.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/02_idsia_sysid_eda.ipynb>) | 1778449 | Bản bảo tồn materials gốc |
| [03_gym_pybullet_drones.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/03_gym_pybullet_drones.ipynb>) | 792423 | Bản bảo tồn materials gốc |
| [04_mujoco_drones_gym (1).ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/04_mujoco_drones_gym (1).ipynb>) | 963634 | Bản bảo tồn materials gốc |
| [04_mujoco_drones_gym.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/04_mujoco_drones_gym.ipynb>) | 42397 | Bản bảo tồn materials gốc |
| [05_crazyflow (1).ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/05_crazyflow (1).ipynb>) | 900407 | Bản bảo tồn materials gốc |
| [05_crazyflow.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/05_crazyflow.ipynb>) | 46554 | Bản bảo tồn materials gốc |
| [06_xsim (2).ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/06_xsim (2).ipynb>) | 593846 | Bản bảo tồn materials gốc |
| [06_xsim_imple.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/06_xsim_imple.ipynb>) | 609857 | Bản bảo tồn materials gốc |
| [07_p0_visualization.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/07_p0_visualization.ipynb>) | 2056179 | Bản bảo tồn materials gốc |
| [drone-rl-ai-research-project-blueprint.md](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/drone-rl-ai-research-project-blueprint.md>) | 91438 | Bản bảo tồn materials gốc |
| [drone-xsim.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/drone-xsim.zip>) | 36563 | Bản bảo tồn materials gốc |
| [drone-xsim_nb06_2026-11-22.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/drone-xsim_nb06_2026-11-22.zip>) | 4281998 | Bản bảo tồn materials gốc |
| [nb04_outputs.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb04_outputs.zip>) | 628090 | Bản bảo tồn materials gốc |
| [nb05_outputs (1).zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb05_outputs (1).zip>) | 604447 | Bản bảo tồn materials gốc |
| [nb05_outputs.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb05_outputs.zip>) | 591739 | Bản bảo tồn materials gốc |
| [nb06_outputs (1).zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb06_outputs (1).zip>) | 1458203 | Bản bảo tồn materials gốc |
| [nb06_outputs.zip](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/nb06_outputs.zip>) | 1356600 | Bản bảo tồn materials gốc |
| [pipeline-original.png](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/pipeline-original.png>) | 63868 | Bản bảo tồn materials gốc |
| [smoke_test_5_materials.ipynb](<D:/uav-drone-project/drone-paper-audit-2026-11-22/user-materials/smoke_test_5_materials.ipynb>) | 14585 | Bản bảo tồn materials gốc |

</details>

<details>
<summary>drone-xsim-v3 — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [CHANGELOG.md](<D:/uav-drone-project/drone-xsim-v3/CHANGELOG.md>) | 2899 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-xsim-v3/README.md>) | 5432 | Tệp hỗ trợ; kiểm theo folder/README |

</details>

<details>
<summary>drone-xsim-v3/adapters — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/adapters/__init__.py>) | 642 | Khởi tạo namespace hoặc re-export API |
| [base.py](<D:/uav-drone-project/drone-xsim-v3/adapters/base.py>) | 3280 | Module/script; xem symbols và source để biết call path |
| [cf.py](<D:/uav-drone-project/drone-xsim-v3/adapters/cf.py>) | 4167 | Module/script; xem symbols và source để biết call path |
| [mj.py](<D:/uav-drone-project/drone-xsim-v3/adapters/mj.py>) | 6168 | Module/script; xem symbols và source để biết call path |
| [pyb.py](<D:/uav-drone-project/drone-xsim-v3/adapters/pyb.py>) | 4182 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v3/envs — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/envs/__init__.py>) | 0 | Environment/task interface |
| [xsim_gym.py](<D:/uav-drone-project/drone-xsim-v3/envs/xsim_gym.py>) | 6849 | Environment/task interface |

</details>

<details>
<summary>drone-xsim-v3/experiments — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/experiments/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [evaluate.py](<D:/uav-drone-project/drone-xsim-v3/experiments/evaluate.py>) | 4371 | Module/script; xem symbols và source để biết call path |
| [run_train.py](<D:/uav-drone-project/drone-xsim-v3/experiments/run_train.py>) | 7458 | Module/script; xem symbols và source để biết call path |
| [xeval.py](<D:/uav-drone-project/drone-xsim-v3/experiments/xeval.py>) | 2889 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v3/notebooks — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [07_p0_visualization_dinh_chinh.ipynb](<D:/uav-drone-project/drone-xsim-v3/notebooks/07_p0_visualization_dinh_chinh.ipynb>) | 2055433 | Notebook; xem execution summary trước khi dùng |

</details>

<details>
<summary>drone-xsim-v3/tests — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/tests/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [g1.py](<D:/uav-drone-project/drone-xsim-v3/tests/g1.py>) | 14540 | Kiểm thử/evaluation theo workflow của repo |
| [g2.py](<D:/uav-drone-project/drone-xsim-v3/tests/g2.py>) | 9071 | Kiểm thử/evaluation theo workflow của repo |
| [parity.py](<D:/uav-drone-project/drone-xsim-v3/tests/parity.py>) | 3160 | Kiểm thử/evaluation theo workflow của repo |
| [test_step1.py](<D:/uav-drone-project/drone-xsim-v3/tests/test_step1.py>) | 6266 | Kiểm thử/evaluation theo workflow của repo |
| [test_trace.py](<D:/uav-drone-project/drone-xsim-v3/tests/test_trace.py>) | 2191 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-xsim-v3/xsim_core — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [budget.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/budget.py>) | 1421 | Module/script; xem symbols và source để biết call path |
| [closed_loop.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/closed_loop.py>) | 1883 | Module/script; xem symbols và source để biết call path |
| [conventions.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/conventions.py>) | 3502 | Module/script; xem symbols và source để biết call path |
| [feasibility.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/feasibility.py>) | 1501 | Module/script; xem symbols và source để biết call path |
| [params.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/params.py>) | 3196 | Module/script; xem symbols và source để biết call path |
| [policy_io.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/policy_io.py>) | 2521 | Module/script; xem symbols và source để biết call path |
| [provenance.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/provenance.py>) | 2751 | Module/script; xem symbols và source để biết call path |
| [trace.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/trace.py>) | 8365 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v3/xsim_core/controllers — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/controllers/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh |
| [mellinger.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/controllers/mellinger.py>) | 10982 | Controller, mixer hoặc đổi cấp lệnh |
| [rate.py](<D:/uav-drone-project/drone-xsim-v3/xsim_core/controllers/rate.py>) | 2530 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-xsim-v3/xsim_data — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v3/xsim_data/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [idsia.py](<D:/uav-drone-project/drone-xsim-v3/xsim_data/idsia.py>) | 5008 | Module/script; xem symbols và source để biết call path |
| [nanobench.py](<D:/uav-drone-project/drone-xsim-v3/xsim_data/nanobench.py>) | 6218 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v4 — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [CHANGELOG.md](<D:/uav-drone-project/drone-xsim-v4/CHANGELOG.md>) | 5353 | Tệp hỗ trợ; kiểm theo folder/README |
| [README.md](<D:/uav-drone-project/drone-xsim-v4/README.md>) | 5586 | Tệp hỗ trợ; kiểm theo folder/README |
| [g1_pyb_sandbox_v4.json](<D:/uav-drone-project/drone-xsim-v4/g1_pyb_sandbox_v4.json>) | 11773 | Manifest/config/summary/log; đọc schema và provenance |
| [test_feedback_sandbox.json](<D:/uav-drone-project/drone-xsim-v4/test_feedback_sandbox.json>) | 2779 | Kiểm thử/evaluation theo workflow của repo |
| [test_step1_sandbox.json](<D:/uav-drone-project/drone-xsim-v4/test_step1_sandbox.json>) | 3417 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-xsim-v4/adapters — 5 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/adapters/__init__.py>) | 642 | Khởi tạo namespace hoặc re-export API |
| [base.py](<D:/uav-drone-project/drone-xsim-v4/adapters/base.py>) | 3280 | Module/script; xem symbols và source để biết call path |
| [cf.py](<D:/uav-drone-project/drone-xsim-v4/adapters/cf.py>) | 4167 | Module/script; xem symbols và source để biết call path |
| [mj.py](<D:/uav-drone-project/drone-xsim-v4/adapters/mj.py>) | 6168 | Module/script; xem symbols và source để biết call path |
| [pyb.py](<D:/uav-drone-project/drone-xsim-v4/adapters/pyb.py>) | 4182 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v4/envs — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/envs/__init__.py>) | 0 | Environment/task interface |
| [xsim_gym.py](<D:/uav-drone-project/drone-xsim-v4/envs/xsim_gym.py>) | 6849 | Environment/task interface |

</details>

<details>
<summary>drone-xsim-v4/experiments — 4 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/experiments/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [evaluate.py](<D:/uav-drone-project/drone-xsim-v4/experiments/evaluate.py>) | 4371 | Module/script; xem symbols và source để biết call path |
| [run_train.py](<D:/uav-drone-project/drone-xsim-v4/experiments/run_train.py>) | 7558 | Module/script; xem symbols và source để biết call path |
| [xeval.py](<D:/uav-drone-project/drone-xsim-v4/experiments/xeval.py>) | 2889 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v4/tests — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/tests/__init__.py>) | 0 | Kiểm thử/evaluation theo workflow của repo |
| [g1.py](<D:/uav-drone-project/drone-xsim-v4/tests/g1.py>) | 14846 | Kiểm thử/evaluation theo workflow của repo |
| [g2.py](<D:/uav-drone-project/drone-xsim-v4/tests/g2.py>) | 9071 | Kiểm thử/evaluation theo workflow của repo |
| [parity.py](<D:/uav-drone-project/drone-xsim-v4/tests/parity.py>) | 3160 | Kiểm thử/evaluation theo workflow của repo |
| [test_feedback.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_feedback.py>) | 7501 | Kiểm thử/evaluation theo workflow của repo |
| [test_step1.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_step1.py>) | 6403 | Kiểm thử/evaluation theo workflow của repo |
| [test_trace.py](<D:/uav-drone-project/drone-xsim-v4/tests/test_trace.py>) | 2191 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>drone-xsim-v4/xsim_core — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [budget.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/budget.py>) | 1421 | Module/script; xem symbols và source để biết call path |
| [closed_loop.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/closed_loop.py>) | 1883 | Module/script; xem symbols và source để biết call path |
| [conventions.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/conventions.py>) | 3502 | Module/script; xem symbols và source để biết call path |
| [feasibility.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/feasibility.py>) | 1501 | Module/script; xem symbols và source để biết call path |
| [params.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/params.py>) | 3196 | Module/script; xem symbols và source để biết call path |
| [policy_io.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/policy_io.py>) | 2521 | Module/script; xem symbols và source để biết call path |
| [provenance.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/provenance.py>) | 4947 | Module/script; xem symbols và source để biết call path |
| [trace.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/trace.py>) | 10851 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>drone-xsim-v4/xsim_core/controllers — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/__init__.py>) | 0 | Controller, mixer hoặc đổi cấp lệnh |
| [mellinger.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/mellinger.py>) | 10982 | Controller, mixer hoặc đổi cấp lệnh |
| [rate.py](<D:/uav-drone-project/drone-xsim-v4/xsim_core/controllers/rate.py>) | 2530 | Controller, mixer hoặc đổi cấp lệnh |

</details>

<details>
<summary>drone-xsim-v4/xsim_data — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [__init__.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/__init__.py>) | 0 | Khởi tạo namespace hoặc re-export API |
| [idsia.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/idsia.py>) | 5008 | Module/script; xem symbols và source để biết call path |
| [nanobench.py](<D:/uav-drone-project/drone-xsim-v4/xsim_data/nanobench.py>) | 6218 | Module/script; xem symbols và source để biết call path |

</details>

<details>
<summary>e1-data-traces — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/e1-data-traces/README.md>) | 838 | Tệp hỗ trợ; kiểm theo folder/README |
| [e1_data_traces.ipynb](<D:/uav-drone-project/e1-data-traces/e1_data_traces.ipynb>) | 101608 | Notebook; xem execution summary trước khi dùng |
| [g2_results_v4.json](<D:/uav-drone-project/e1-data-traces/g2_results_v4.json>) | 47833 | Manifest/config/summary/log; đọc schema và provenance |

</details>

<details>
<summary>e1-data-traces/da_chay — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [e1_data_traces.ipynb](<D:/uav-drone-project/e1-data-traces/da_chay/e1_data_traces.ipynb>) | 920405 | Notebook; xem execution summary trước khi dùng |

</details>

<details>
<summary>e1-data-traces/outputs — 11 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [example_traces.png](<D:/uav-drone-project/e1-data-traces/outputs/example_traces.png>) | 604434 | Hình/media/paper/report; không tự là raw samples |
| [g2_results.json](<D:/uav-drone-project/e1-data-traces/outputs/g2_results.json>) | 47833 | Manifest/config/summary/log; đọc schema và provenance |
| [idsia_manifest.csv](<D:/uav-drone-project/e1-data-traces/outputs/idsia_manifest.csv>) | 3007 | Dữ liệu/bảng; xem header, location và LFS status |
| [kb_summary.json](<D:/uav-drone-project/e1-data-traces/outputs/kb_summary.json>) | 2920 | Manifest/config/summary/log; đọc schema và provenance |
| [mask_fractions.png](<D:/uav-drone-project/e1-data-traces/outputs/mask_fractions.png>) | 280881 | Hình/media/paper/report; không tự là raw samples |
| [nanobench_manifest.csv](<D:/uav-drone-project/e1-data-traces/outputs/nanobench_manifest.csv>) | 30515 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_g2_checks.csv](<D:/uav-drone-project/e1-data-traces/outputs/table_g2_checks.csv>) | 1770 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_idsia_manifest.csv](<D:/uav-drone-project/e1-data-traces/outputs/table_idsia_manifest.csv>) | 1930 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_nanobench_manifest_summary.csv](<D:/uav-drone-project/e1-data-traces/outputs/table_nanobench_manifest_summary.csv>) | 494 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_trace_schema.csv](<D:/uav-drone-project/e1-data-traces/outputs/table_trace_schema.csv>) | 883 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_trace_warnings.csv](<D:/uav-drone-project/e1-data-traces/outputs/table_trace_warnings.csv>) | 853 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>knowledge-base — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/knowledge-base/README.md>) | 5957 | Tệp hỗ trợ; kiểm theo folder/README |
| [chay_g1_va_kb_sim.ipynb](<D:/uav-drone-project/knowledge-base/chay_g1_va_kb_sim.ipynb>) | 599305 | Notebook; xem execution summary trước khi dùng |
| [kb_atlas.ipynb](<D:/uav-drone-project/knowledge-base/kb_atlas.ipynb>) | 23587 | Notebook; xem execution summary trước khi dùng |
| [kb_data_idsia.ipynb](<D:/uav-drone-project/knowledge-base/kb_data_idsia.ipynb>) | 66899 | Notebook; xem execution summary trước khi dùng |
| [kb_data_nanobench.ipynb](<D:/uav-drone-project/knowledge-base/kb_data_nanobench.ipynb>) | 79279 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_crazyflow.ipynb](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow.ipynb>) | 113541 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_mujoco.ipynb](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco.ipynb>) | 112649 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_pybullet.ipynb](<D:/uav-drone-project/knowledge-base/kb_sim_pybullet.ipynb>) | 113151 | Notebook; xem execution summary trước khi dùng |
| [ket_qua_g1_va_kb_sim.zip](<D:/uav-drone-project/knowledge-base/ket_qua_g1_va_kb_sim.zip>) | 1419557 | Archive/model ZIP; xem mục23 |

</details>

<details>
<summary>knowledge-base/chay_g1_va_kb_sim_outputs — 3 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [g1_v3.json](<D:/uav-drone-project/knowledge-base/chay_g1_va_kb_sim_outputs/g1_v3.json>) | 30804 | Manifest/config/summary/log; đọc schema và provenance |
| [summary.json](<D:/uav-drone-project/knowledge-base/chay_g1_va_kb_sim_outputs/summary.json>) | 1111 | Manifest/config/summary/log; đọc schema và provenance |
| [test_step1.json](<D:/uav-drone-project/knowledge-base/chay_g1_va_kb_sim_outputs/test_step1.json>) | 3417 | Kiểm thử/evaluation theo workflow của repo |

</details>

<details>
<summary>knowledge-base/da_chay — 6 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [kb_atlas.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_atlas.ipynb>) | 170609 | Notebook; xem execution summary trước khi dùng |
| [kb_data_idsia.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_data_idsia.ipynb>) | 1652463 | Notebook; xem execution summary trước khi dùng |
| [kb_data_nanobench.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_data_nanobench.ipynb>) | 3192727 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_crazyflow.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_sim_crazyflow.ipynb>) | 447035 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_mujoco.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_sim_mujoco.ipynb>) | 571500 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_pybullet.ipynb](<D:/uav-drone-project/knowledge-base/da_chay/kb_sim_pybullet.ipynb>) | 481441 | Notebook; xem execution summary trước khi dùng |

</details>

<details>
<summary>knowledge-base/kb_atlas_outputs — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/kb_summary.json>) | 9602 | Manifest/config/summary/log; đọc schema và provenance |
| [normalized_mechanisms.png](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/normalized_mechanisms.png>) | 89128 | Hình/media/paper/report; không tự là raw samples |
| [table_implications.csv](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/table_implications.csv>) | 1234 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_materials.csv](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/table_materials.csv>) | 1431 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_by_source.csv](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/table_mechanism_by_source.csv>) | 1048 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_paper_baselines.csv](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/table_paper_baselines.csv>) | 935 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_sim_measured_cards.csv](<D:/uav-drone-project/knowledge-base/kb_atlas_outputs/table_sim_measured_cards.csv>) | 1272 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>knowledge-base/kb_sim_crazyflow_outputs — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/kb_summary.json>) | 4763 | Manifest/config/summary/log; đọc schema và provenance |
| [m1_thrust.png](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/m1_thrust.png>) | 81763 | Hình/media/paper/report; không tự là raw samples |
| [m2_step_response.png](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/m2_step_response.png>) | 80234 | Hình/media/paper/report; không tự là raw samples |
| [m3_yaw.png](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/m3_yaw.png>) | 67237 | Hình/media/paper/report; không tự là raw samples |
| [m4_drag.png](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/m4_drag.png>) | 31776 | Hình/media/paper/report; không tự là raw samples |
| [m6_ground_effect.png](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/m6_ground_effect.png>) | 53623 | Hình/media/paper/report; không tự là raw samples |
| [table_m1_thrust.csv](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/table_m1_thrust.csv>) | 148 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m2_step_response.csv](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/table_m2_step_response.csv>) | 91 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m3_authority.csv](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/table_m3_authority.csv>) | 155 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag.csv](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/table_m4_drag.csv>) | 148 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_card.csv](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/table_mechanism_card.csv>) | 482 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_source_params_all_drones.csv](<D:/uav-drone-project/knowledge-base/kb_sim_crazyflow_outputs/table_source_params_all_drones.csv>) | 622 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>knowledge-base/kb_sim_mujoco_outputs — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/kb_summary.json>) | 10760 | Manifest/config/summary/log; đọc schema và provenance |
| [m1_thrust.png](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/m1_thrust.png>) | 114134 | Hình/media/paper/report; không tự là raw samples |
| [m2_step_response.png](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/m2_step_response.png>) | 83986 | Hình/media/paper/report; không tự là raw samples |
| [m3_yaw.png](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/m3_yaw.png>) | 111192 | Hình/media/paper/report; không tự là raw samples |
| [m4_drag.png](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/m4_drag.png>) | 50656 | Hình/media/paper/report; không tự là raw samples |
| [m6_ground_effect.png](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/m6_ground_effect.png>) | 75503 | Hình/media/paper/report; không tự là raw samples |
| [table_m1_thrust.csv](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/table_m1_thrust.csv>) | 524 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m2_step_response.csv](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/table_m2_step_response.csv>) | 245 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m3_authority.csv](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/table_m3_authority.csv>) | 497 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag.csv](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/table_m4_drag.csv>) | 727 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_card.csv](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/table_mechanism_card.csv>) | 902 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_source_params.csv](<D:/uav-drone-project/knowledge-base/kb_sim_mujoco_outputs/table_source_params.csv>) | 164 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>knowledge-base/outputs/kb_atlas — 7 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/kb_summary.json>) | 6864 | Manifest/config/summary/log; đọc schema và provenance |
| [normalized_mechanisms.png](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/normalized_mechanisms.png>) | 103988 | Hình/media/paper/report; không tự là raw samples |
| [table_implications.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/table_implications.csv>) | 1234 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_materials.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/table_materials.csv>) | 1431 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_by_source.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/table_mechanism_by_source.csv>) | 1048 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_paper_baselines.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/table_paper_baselines.csv>) | 935 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_sim_measured_cards.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_atlas/table_sim_measured_cards.csv>) | 625 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>knowledge-base/outputs/kb_data_idsia — 30 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [battery_per_run.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/battery_per_run.png>) | 77512 | Hình/media/paper/report; không tự là raw samples |
| [excitation_bands.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/excitation_bands.png>) | 110011 | Hình/media/paper/report; không tự là raw samples |
| [idsia_manifest.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/idsia_manifest.csv>) | 3776 | Dữ liệu/bảng; xem header, location và LFS status |
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/kb_summary.json>) | 21764 | Manifest/config/summary/log; đọc schema và provenance |
| [m1_thrust_rpm.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/m1_thrust_rpm.png>) | 194907 | Hình/media/paper/report; không tự là raw samples |
| [m2_motor_dynamics.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/m2_motor_dynamics.png>) | 263603 | Hình/media/paper/report; không tự là raw samples |
| [m4_drag.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/m4_drag.png>) | 129103 | Hình/media/paper/report; không tự là raw samples |
| [prediction_ablation.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/prediction_ablation.png>) | 82525 | Hình/media/paper/report; không tự là raw samples |
| [rotation_and_rotor_inertia.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/rotation_and_rotor_inertia.png>) | 199039 | Hình/media/paper/report; không tự là raw samples |
| [table_dictionary_main.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_dictionary_main.csv>) | 497 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_dictionary_raw.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_dictionary_raw.csv>) | 991 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_envelope_by_family.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_envelope_by_family.csv>) | 361 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_firmware_columns.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_firmware_columns.csv>) | 1253 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_idsia_code_vs_measured.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_idsia_code_vs_measured.csv>) | 291 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_inventory.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_inventory.csv>) | 1755 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m1_command_to_speed_static.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m1_command_to_speed_static.csv>) | 89 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m1_kF_reference.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m1_kF_reference.csv>) | 134 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m1_per_run.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m1_per_run.csv>) | 1486 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m2_motor_model_fit.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m2_motor_model_fit.csv>) | 708 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag_by_family.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m4_drag_by_family.csv>) | 482 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag_summary.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m4_drag_summary.csv>) | 150 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m5_lags.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m5_lags.csv>) | 516 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m6_altitude.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_m6_altitude.csv>) | 558 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_knowledge_card.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_mechanism_knowledge_card.csv>) | 958 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_prediction_h50_ablation_vs_paper.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_prediction_h50_ablation_vs_paper.csv>) | 453 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_rotation_best_lag_per_axis_ms.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_rotation_best_lag_per_axis_ms.csv>) | 57 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_rotation_coefficients_model_B.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_rotation_coefficients_model_B.csv>) | 274 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_rotation_r2_train_test.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_rotation_r2_train_test.csv>) | 110 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_units_frames_sources.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/table_units_frames_sources.csv>) | 1416 | Dữ liệu/bảng; xem header, location và LFS status |
| [trajectory_gallery.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_idsia/trajectory_gallery.png>) | 659711 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>knowledge-base/outputs/kb_data_nanobench — 41 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [attitude_setpoint_tracking.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/attitude_setpoint_tracking.png>) | 450048 | Hình/media/paper/report; không tự là raw samples |
| [battery_compensation.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/battery_compensation.png>) | 144147 | Hình/media/paper/report; không tự là raw samples |
| [battery_per_flight.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/battery_per_flight.png>) | 163908 | Hình/media/paper/report; không tự là raw samples |
| [effective_rates.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/effective_rates.png>) | 52190 | Hình/media/paper/report; không tự là raw samples |
| [envelope_heatmap.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/envelope_heatmap.png>) | 119174 | Hình/media/paper/report; không tự là raw samples |
| [excitation_bands.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/excitation_bands.png>) | 233806 | Hình/media/paper/report; không tự là raw samples |
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/kb_summary.json>) | 25512 | Manifest/config/summary/log; đọc schema và provenance |
| [m1_thrust_voltage.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/m1_thrust_voltage.png>) | 312286 | Hình/media/paper/report; không tự là raw samples |
| [m3_yaw_ratio.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/m3_yaw_ratio.png>) | 45039 | Hình/media/paper/report; không tự là raw samples |
| [m4_drag.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/m4_drag.png>) | 116448 | Hình/media/paper/report; không tự là raw samples |
| [m5_lags.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/m5_lags.png>) | 80752 | Hình/media/paper/report; không tự là raw samples |
| [m6_low_altitude.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/m6_low_altitude.png>) | 86379 | Hình/media/paper/report; không tự là raw samples |
| [motor_layout_and_actuator_lag.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/motor_layout_and_actuator_lag.png>) | 209653 | Hình/media/paper/report; không tự là raw samples |
| [nanobench_manifest.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/nanobench_manifest.csv>) | 26115 | Dữ liệu/bảng; xem header, location và LFS status |
| [signal_overview.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/signal_overview.png>) | 317704 | Hình/media/paper/report; không tự là raw samples |
| [table_attitude_setpoint_semantics.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_attitude_setpoint_semantics.csv>) | 113 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_battery_compensation_fit.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_battery_compensation_fit.csv>) | 469 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_data_dictionary.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_data_dictionary.csv>) | 1490 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_effective_rates.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_effective_rates.csv>) | 293 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_excitation_band_fractions.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_excitation_band_fractions.csv>) | 1874 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_hover_drain_slopes.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_hover_drain_slopes.csv>) | 114 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_inventory_by_type.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_inventory_by_type.csv>) | 492 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_kinematic_envelope.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_kinematic_envelope.csv>) | 1609 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m1_command_to_force_models.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m1_command_to_force_models.csv>) | 280 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m1_per_family.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m1_per_family.csv>) | 783 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m1_thrust_margin.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m1_thrust_margin.csv>) | 117 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m3_implied_inertia_rough.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m3_implied_inertia_rough.csv>) | 206 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m3_yaw_ratio.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m3_yaw_ratio.csv>) | 235 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag_by_family_imu.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m4_drag_by_family_imu.csv>) | 202 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag_summary.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m4_drag_summary.csv>) | 259 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m5_lags_by_family.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_m5_lags_by_family.csv>) | 532 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_manifest_summary.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_manifest_summary.csv>) | 503 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_knowledge_card.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_mechanism_knowledge_card.csv>) | 969 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_metadata_row_rates_Hz.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_metadata_row_rates_Hz.csv>) | 157 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_motor_layout_from_angular_accel.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_motor_layout_from_angular_accel.csv>) | 201 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_pid_log_availability.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_pid_log_availability.csv>) | 206 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_tracking_rmse_by_family.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_tracking_rmse_by_family.csv>) | 1155 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_tracking_vs_paper.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/table_tracking_vs_paper.csv>) | 187 | Dữ liệu/bảng; xem header, location và LFS status |
| [tracking_error.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/tracking_error.png>) | 106473 | Hình/media/paper/report; không tự là raw samples |
| [trajectory_gallery_xy.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/trajectory_gallery_xy.png>) | 736874 | Hình/media/paper/report; không tự là raw samples |
| [trajectory_gallery_z.png](<D:/uav-drone-project/knowledge-base/outputs/kb_data_nanobench/trajectory_gallery_z.png>) | 185938 | Hình/media/paper/report; không tự là raw samples |

</details>

<details>
<summary>knowledge-base/outputs/kb_sim_pybullet — 12 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [kb_summary.json](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/kb_summary.json>) | 9483 | Manifest/config/summary/log; đọc schema và provenance |
| [m1_thrust.png](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/m1_thrust.png>) | 106849 | Hình/media/paper/report; không tự là raw samples |
| [m2_step_response.png](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/m2_step_response.png>) | 95294 | Hình/media/paper/report; không tự là raw samples |
| [m3_yaw.png](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/m3_yaw.png>) | 103101 | Hình/media/paper/report; không tự là raw samples |
| [m4_drag.png](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/m4_drag.png>) | 50028 | Hình/media/paper/report; không tự là raw samples |
| [m6_ground_effect.png](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/m6_ground_effect.png>) | 71962 | Hình/media/paper/report; không tự là raw samples |
| [table_m1_thrust.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/table_m1_thrust.csv>) | 459 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m2_step_response.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/table_m2_step_response.csv>) | 220 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m3_authority.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/table_m3_authority.csv>) | 440 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_m4_drag.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/table_m4_drag.csv>) | 650 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_mechanism_card.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/table_mechanism_card.csv>) | 833 | Dữ liệu/bảng; xem header, location và LFS status |
| [table_source_params_cf2x_urdf.csv](<D:/uav-drone-project/knowledge-base/outputs/kb_sim_pybullet/table_source_params_cf2x_urdf.csv>) | 271 | Dữ liệu/bảng; xem header, location và LFS status |

</details>

<details>
<summary>knowledge-base/v4 — 9 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/knowledge-base/v4/README.md>) | 1833 | Tệp hỗ trợ; kiểm theo folder/README |
| [chay_g1_va_kb_sim.ipynb](<D:/uav-drone-project/knowledge-base/v4/chay_g1_va_kb_sim.ipynb>) | 911884 | Notebook; xem execution summary trước khi dùng |
| [kb_atlas.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_atlas.ipynb>) | 27282 | Notebook; xem execution summary trước khi dùng |
| [kb_data_idsia.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_data_idsia.ipynb>) | 67737 | Notebook; xem execution summary trước khi dùng |
| [kb_data_nanobench.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_data_nanobench.ipynb>) | 80622 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_crazyflow.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_sim_crazyflow.ipynb>) | 120138 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_mujoco.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_sim_mujoco.ipynb>) | 119284 | Notebook; xem execution summary trước khi dùng |
| [kb_sim_pybullet.ipynb](<D:/uav-drone-project/knowledge-base/v4/kb_sim_pybullet.ipynb>) | 119786 | Notebook; xem execution summary trước khi dùng |
| [ket_qua_v4-2026-11-23.zip](<D:/uav-drone-project/knowledge-base/v4/ket_qua_v4-2026-11-23.zip>) | 9577035 | Archive/model ZIP; xem mục23 |

</details>

<details>
<summary>lich_su — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [README.md](<D:/uav-drone-project/lich_su/README.md>) | 562 | Lịch sử notebook/tài liệu |

</details>

<details>
<summary>lich_su/colab_truoc_v4 — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [chay_g1_va_kb_sim_dachay.ipynb](<D:/uav-drone-project/lich_su/colab_truoc_v4/chay_g1_va_kb_sim_dachay.ipynb>) | 582180 | Lịch sử notebook/tài liệu |
| [ket_qua_g1_va_kb_sim.zip](<D:/uav-drone-project/lich_su/colab_truoc_v4/ket_qua_g1_va_kb_sim.zip>) | 1416086 | Lịch sử notebook/tài liệu |

</details>

<details>
<summary>lich_su/docx — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [Drone RL theo cơ chế lộ trình task A–Z (truoc).docx](<D:/uav-drone-project/lich_su/docx/Drone RL theo cơ chế lộ trình task A–Z (truoc).docx>) | 155811 | Lịch sử notebook/tài liệu |

</details>

<details>
<summary>lich_su/nb06 — 1 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [nb06_outputs_ban2.zip](<D:/uav-drone-project/lich_su/nb06/nb06_outputs_ban2.zip>) | 1458203 | Lịch sử notebook/tài liệu |

</details>

<details>
<summary>lich_su/notebook06 — 2 files</summary>

| Tên file | Bytes | Vai trò theo vị trí/loại |
|---|---|---|
| [06_xsim_ban_a.ipynb](<D:/uav-drone-project/lich_su/notebook06/06_xsim_ban_a.ipynb>) | 70732 | Lịch sử notebook/tài liệu |
| [06_xsim_ban_b.ipynb](<D:/uav-drone-project/lich_su/notebook06/06_xsim_ban_b.ipynb>) | 464714 | Lịch sử notebook/tài liệu |

</details>


<a id="m25"></a>
## 25. Cách partner đọc và tự kiểm bản đồ

Lượt đầu: mục2–5 để chọn đúng root và data contract. Lượt hai: mục6 theo luồng ở mục7, không nhất thiết đọc alphabet. Người làm data đi tiếp mục12–14; người làm sim đọc9–11 và adapter tương ứng. Trước sửa task dùng mục17; khi tìm bất kỳ file cụ thể dùng19–24.

Trước bắt đầu implement, partner nên tự trả lời được: source v4 ở đâu; run source P0 ở đâu; State.vec/obs/cmd16 khác nhau ra sao; loader đọc đúng raw folder nào; force coefficient là RPM hay rad/s; norm obs nằm đâu; target engine/calib là gì; metric nào completed-only; file nào là LFS pointer; output nào thuộc lượt v4.

Danh mục tạo bằng đọc file/AST/hash trên máy; phần diễn giải v4 dựa trực tiếp implementation. Các nguồn project chính: [README v4](D:/uav-drone-project/drone-xsim-v4/README.md), [CHANGELOG](D:/uav-drone-project/drone-xsim-v4/CHANGELOG.md), [upstream manifest](D:/uav-drone-project/drone-paper-audit-2026-11-22/upstream-manifest.json), [user manifest](D:/uav-drone-project/drone-paper-audit-2026-11-22/user-manifest.json), [README audit](D:/uav-drone-project/drone-paper-audit-2026-11-22/README_AUDIT.txt), [KB v4 README](D:/uav-drone-project/knowledge-base/v4/README.md), [E1 README](D:/uav-drone-project/e1-data-traces/README.md).

Khi folder được chuyển hoặc code mới được thêm, số lượng/line/hash cần refresh. Một link không mở được trên máy partner là vấn đề root/thiếu bundle, không bằng chứng file chưa từng có. Không đánh dấu task hoàn thành chỉ vì đã tìm thấy một file tên giống task.
