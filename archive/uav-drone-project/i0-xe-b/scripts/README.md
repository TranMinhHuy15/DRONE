# scripts/ (v0, 25/11) — đã thay thế

`map.py`, `act.py`, `sq.py` là script thăm dò v0, hardcode đường dẫn sandbox và tính trên 12 chuyến train gốc. Giữ lại làm lịch sử, **không dùng**.
Thay bằng (trong `D:\uav-drone-project\drone-xsim-v5`, chạy từ thư mục gốc repo):

    python -m tests.test_idsia_loader --idsia <nanodrone-sysid-benchmark> --raw <raw-idsia-dev> --out runs/test_idsia_loader.json
    python -m experiments.i0_b_data_checks --idsia <nanodrone-sysid-benchmark> --raw <raw-idsia-dev> --out runs/i0_b_data_checks

Trên máy này: `<nanodrone-sysid-benchmark>` = `D:\uav-drone-project\drone-paper-audit-2026-11-22\upstream\nanodrone-sysid-benchmark`,
`<raw-idsia-dev>` = `C:\Users\Admin\Documents\ChatGPT\UAV\setup-fixes-2026-11-23\raw-idsia-dev`.
