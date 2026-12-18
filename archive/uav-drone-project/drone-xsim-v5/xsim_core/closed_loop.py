"""Chạy controller dùng chung trên một adapter bất kỳ (baseline B2, replay closed-loop E4, test G1)."""
from __future__ import annotations

import numpy as np

from .controllers.mellinger import Mellinger


def cmd16(pos, vel=(0, 0, 0), acc=(0, 0, 0), yaw=0.0):
    return np.concatenate([pos, vel, acc, [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)], [0.0, 0.0, 0.0]])


def circle_ref(r=1.0, v=0.5, z=1.0):
    w = v / r
    def f(t):
        c, s = np.cos(w * t), np.sin(w * t)
        return cmd16([r * c - r, r * s, z], [-r * w * s, r * w * c, 0], [-r * w * w * c, -r * w * w * s, 0])
    return f


def fly(adapter, ref_fn, seconds, ctrl: Mellinger | None = None, s0=None):
    """ref_fn(t) -> cmd16. Mellinger state 100 Hz, attitude ở tần số adapter (500 Hz). Trả (t, X(T,13), U(T,4))."""
    ctrl = ctrl or Mellinger(adapter.params)
    ctrl.reset()
    s = adapter.reset(s0) if s0 is not None else adapter.state()
    every = adapter.ctrl_freq // ctrl.state_freq
    T, X, U = [], [], []
    for k in range(int(round(seconds * adapter.ctrl_freq))):
        t = k * adapter.dt
        if k % every == 0:
            ctrl.state_cmd(s, ref_fn(t))
        u = ctrl.att_to_rpm(s)
        s = adapter.step_rotor(u)
        T.append(t + adapter.dt); X.append(s.vec()); U.append(u)
    return np.array(T), np.array(X), np.array(U)


def lag_rmse(t, X, ref_fn, max_lag=1.5, dt_search=0.01):
    """RMSE vị trí thô và sau khi căn trễ (giống nb01/nb03/nb05)."""
    P = X[:, :3]
    raw = float(np.sqrt(np.mean(np.sum((P - np.array([ref_fn(ti)[:3] for ti in t])) ** 2, 1))))
    best = (raw, 0.0)
    for lag in np.arange(0, max_lag, dt_search):
        R_ = np.array([ref_fn(max(ti - lag, 0))[:3] for ti in t])
        e = float(np.sqrt(np.mean(np.sum((P - R_) ** 2, 1))))
        if e < best[0]:
            best = (e, lag)
    return raw, best[1], best[0]
