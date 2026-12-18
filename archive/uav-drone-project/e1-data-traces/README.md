# E1: trace chuẩn, manifest theo chuyến, cổng G2 (bước 2)

- `e1_data_traces.ipynb`: notebook để chạy lại (Jupyter local hoặc Colab, khoảng 1 phút khi đã có dữ liệu). Notebook nhúng sẵn `drone-xsim` v3.
- `da_chay/e1_data_traces.ipynb`: bản đã chạy, **G2 = PASS (9/9 mục bắt buộc)**, 102 trace (87 NanoBench + 15 IDSIA).
- `outputs/`: `nanobench_manifest.csv`, `idsia_manifest.csv`, `g2_results.json` (từng mục kiểm, từng trace), hình mask và ví dụ trace.
- Trace `.npz` **không đóng gói** (IDSIA không có license); chạy notebook sẽ sinh lại vào `e1_data_traces_outputs/traces/`.

Đọc trace:
```python
from xsim_core.trace import Trace
tr = Trace.load("e1_data_traces_outputs/traces/nanobench/B2_circle_fast_rep1.npz")
m = tr.valid("mocap", "motor", "airborne")
```
