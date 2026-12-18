"""F06: ước lượng thời gian train đúng công thức.

Thời gian = Σ_i steps_i / SPS_i (từng simulator × action), KHÔNG phải tổng bước / SPS trung bình cộng
(cách cũ cho số thấp hơn vì trung bình cộng của tốc độ lớn hơn trung bình điều hòa). Cộng thêm phần cố định
(khởi tạo, JIT, đánh giá) và hệ số dự phòng. DummyVecEnv chạy env tuần tự: thêm lõi CPU không tự tăng tốc tuyến tính.
"""
from __future__ import annotations


def train_hours(plan, sps, overhead_s_per_run=0.0, margin=1.0):
    """plan: list (sim, action, steps, n_runs); sps: dict {(sim, action): bước/s}. Trả (giờ, bảng chi tiết)."""
    rows, tot = [], 0.0
    for sim, action, steps, n in plan:
        h = n * (steps / sps[(sim, action)] + overhead_s_per_run) / 3600 * margin
        rows.append(dict(sim=sim, action=action, steps=steps, runs=n, sps=sps[(sim, action)], hours=h)); tot += h
    return tot, rows


def naive_mean_sps_hours(plan, sps):
    """Công thức cũ (sai): tổng bước chia SPS trung bình cộng của các action trong cùng simulator. Chỉ để đối chiếu."""
    tot = 0.0
    for sim in {p[0] for p in plan}:
        mean = sum(v for (s, _), v in sps.items() if s == sim) / sum(1 for (s, _) in sps if s == sim)
        tot += sum(steps * n for s, _, steps, n in plan if s == sim) / mean / 3600
    return tot
