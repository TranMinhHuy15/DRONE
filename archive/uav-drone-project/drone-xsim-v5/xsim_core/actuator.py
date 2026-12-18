"""Lớp chấp hành dùng chung cho cả ba simulator (I0).

Hai đường đưa RPM vào plant (plant ở mọi sim đã đặt rotor tức thời / rotor_dyn_coef = 0):
- MeasuredRPM : RPM ĐO 100 Hz → giữ bậc thang (ZOH) qua các bước điều khiển 500 Hz. Không lọc, không trễ thêm.
- CmdToRPM    : lệnh motor 0–1 (100 Hz) → RPM theo mô hình kb v5.1 của hồ sơ: lọc bậc 1 rời rạc α = dt/(τ+dt),
                trễ d mẫu bằng HÀNG ĐỢI (không np.roll), ω_i = gain_i·y + offset_i (rad/s), RPM = ω·60/2π.
Cả hai trả RPM theo thứ tự motor chuẩn; plant tự clip ở rpm_max của hồ sơ.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from .vehicle import PROFILE_DIR

RADS2RPM = 60.0 / (2 * np.pi)


class ZOH:
    """Giữ mẫu 100 Hz cho n_hold bước điều khiển."""

    def __init__(self, data_dt=0.01, ctrl_dt=0.002):
        r = data_dt / ctrl_dt
        if abs(r - round(r)) > 1e-9:
            raise ValueError(f"data_dt/ctrl_dt = {r} không nguyên")
        self.n_hold = int(round(r))

    def expand(self, x):
        return np.repeat(np.asarray(x, float), self.n_hold, axis=0)


class MeasuredRPM(ZOH):
    def __call__(self, rpm_100hz):
        return self.expand(rpm_100hz)


class CmdToRPM:
    def __init__(self, vehicle_id="cf21b_idsia_v0", path=None, ctrl_dt=0.002):
        P = json.loads(Path(path or PROFILE_DIR / f"{vehicle_id}.json").read_text(encoding="utf-8"))["actuator_cmd_path"]
        self.dt, self.d, self.tau = float(P["timestep_s"]), int(P["delay_samples"]), float(P["tau_s"])
        self.alpha = self.dt / (self.tau + self.dt)
        self.gain = np.array([m["gain"] for m in P["per_motor_rad_s"]], float)
        self.offset = np.array([m["offset"] for m in P["per_motor_rad_s"]], float)
        self.validity = tuple(P["validity"])
        self.zoh = ZOH(self.dt, ctrl_dt)
        self.reset(None)

    def reset(self, c0):
        self._y = None if c0 is None else np.asarray(c0, float).copy()
        self._q = deque([] if c0 is None else [self._y.copy()] * self.d, maxlen=max(self.d, 1))

    def step(self, c):
        """Một mẫu 100 Hz: lệnh c (4,) → RPM (4,)."""
        c = np.asarray(c, float)
        self._y = c.copy() if self._y is None else self.alpha * c + (1 - self.alpha) * self._y
        if self.d == 0:
            y_d = self._y
        else:
            if not self._q:
                self._q.extend([self._y.copy()] * self.d)
            y_d = self._q[0].copy()
            self._q.append(self._y.copy())
        return (self.gain * y_d + self.offset) * RADS2RPM

    def run(self, C):
        """Chuỗi lệnh (T,4) 100 Hz → RPM (T,4) 100 Hz (reset ở mẫu đầu, y[0] = c[0])."""
        C = np.asarray(C, float); self.reset(C[0])
        return np.array([self.step(c) for c in C])

    def run_ctrl(self, C):
        """Như run, rồi ZOH lên lưới điều khiển."""
        return self.zoh.expand(self.run(C))
