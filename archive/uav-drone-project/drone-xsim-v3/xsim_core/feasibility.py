"""F02: cờ khả thi của dải action khi đánh giá chéo.

Với src-calib, dải lệnh được tính theo plant NGUỒN; plant ĐÍCH có thể không đủ lực để hover trong dải đó
(ví dụ pyb→cf: lực tối đa chỉ 0,805 lần trọng lượng). Ô như vậy thất bại vì giới hạn điều khiển, không cần
giả thuyết cơ chế (motor lag...). Hàm thuần, chỉ dùng DroneParams, không cần simulator.
"""
from __future__ import annotations

import numpy as np

from .params import DroneParams


def envelope_feasibility(calib: DroneParams, target: DroneParams, action: str, alpha: float = 0.2, beta: float = 0.4) -> dict:
    w = target.mass * target.g
    cap = lambda u: np.minimum(u, target.rpm_max) if target.rpm_max else u
    if action == "rpm":
        u_lo, u_hi = calib.hover_rpm * (1 - alpha), calib.hover_rpm * (1 + alpha)
    elif action == "ctbr":  # lệnh lực tổng (1 ± β)·m_calib·g_calib, đổi sang RPM bằng đường cong calib
        u_lo = float(calib.rpm_for_thrust(calib.mass * calib.g * (1 - beta) / 4))
        u_hi = float(calib.rpm_for_thrust(calib.mass * calib.g * (1 + beta) / 4))
    else:
        raise ValueError(action)
    tw_min, tw_max = (float(4 * target.thrust(cap(u)) / w) for u in (u_lo, u_hi))
    return dict(action=action, rpm_lo=float(u_lo), rpm_hi=float(u_hi), target_hover_rpm=float(target.hover_rpm),
                tw_min=tw_min, tw_max=tw_max, hover_feasible=bool(tw_min < 1.0 < tw_max))
