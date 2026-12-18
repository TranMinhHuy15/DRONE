"""Quỹ đạo tham chiếu cho tracking (pilot). Mọi quỹ đạo trả về ref(t) = (p, v, a) trong hệ thế giới (z lên).

Huấn luyện: "random" — tổng 3 sóng sin mỗi trục, biên độ/tần số/pha ngẫu nhiên theo seed, quanh tâm (0, 0, 1).
  Giới hạn (chốt trước pilot, không chỉnh theo kết quả): |x|,|y| ≤ 0,5 m; |z − 1| ≤ 0,2 m; tần số 0,05–0,4 Hz
  → vận tốc ≲ 1,3 m/s, gia tốc ≲ 3,2 m/s² (≈ 0,33 g; xe B T/W 2,32).
Đánh giá (cố định, không dùng để train): hover, circle (r 0,5 m, 0,6 m/s), fig8 (Lissajous 0,6 × 0,3 m, chu kỳ 8 s),
  step (dịch 0,3 m theo x lúc t = 2 s, đa thức bậc 5 trong 0,5 s), random_eval (seed riêng 10_000+).
Không quỹ đạo nào mô phỏng hình "melon" của bộ test IDSIA.
"""
from __future__ import annotations

import numpy as np

CENTER = np.array([0.0, 0.0, 1.0])
RANDOM = dict(n_sines=3, amp_xy=0.5, amp_z=0.2, f_min=0.05, f_max=0.4)
EVAL_NAMES = ("hover", "circle", "fig8", "step", "random_eval")


class Reference:
    def __init__(self, name: str, fn, meta: dict | None = None):
        self.name, self._fn, self.meta = name, fn, meta or {}

    def __call__(self, t):
        p, v, a = self._fn(float(t))
        return np.asarray(p, float), np.asarray(v, float), np.asarray(a, float)

    def cmd16(self, t, yaw=0.0):
        """Lệnh cho Mellinger: [p v a q(xyzw) ω]."""
        p, v, a = self(t)
        return np.concatenate([p, v, a, [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)], [0.0, 0.0, 0.0]])


def hover():
    return Reference("hover", lambda t: (CENTER, np.zeros(3), np.zeros(3)))


def circle(r=0.5, speed=0.6):
    w = speed / r

    def f(t):
        c, s = np.cos(w * t), np.sin(w * t)
        return (CENTER + [r * c - r, r * s, 0], [-r * w * s, r * w * c, 0], [-r * w * w * c, -r * w * w * s, 0])
    return Reference("circle", f, dict(r=r, speed=speed))


def fig8(ax=0.6, ay=0.3, period=8.0):
    w = 2 * np.pi / period

    def f(t):
        return (CENTER + [ax * np.sin(w * t), ay * np.sin(2 * w * t), 0],
                [ax * w * np.cos(w * t), 2 * ay * w * np.cos(2 * w * t), 0],
                [-ax * w * w * np.sin(w * t), -4 * ay * w * w * np.sin(2 * w * t), 0])
    return Reference("fig8", f, dict(ax=ax, ay=ay, period=period))


def step(dx=0.3, t0=2.0, T=0.5):
    def f(t):
        s = np.clip((t - t0) / T, 0.0, 1.0)
        on = 0.0 < (t - t0) < T
        pos = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        vel = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T if on else 0.0
        acc = (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2 if on else 0.0
        return CENTER + [dx * pos, 0, 0], [dx * vel, 0, 0], [dx * acc, 0, 0]
    return Reference("step", f, dict(dx=dx, t0=t0, T=T))


def random_sines(seed: int, name="random"):
    rng = np.random.default_rng(seed)
    n = RANDOM["n_sines"]
    amp_lim = np.array([RANDOM["amp_xy"], RANDOM["amp_xy"], RANDOM["amp_z"]])
    f = rng.uniform(RANDOM["f_min"], RANDOM["f_max"], (3, n))
    w = 2 * np.pi * f
    amp = rng.dirichlet(np.ones(n), 3) * amp_lim[:, None]  # tổng biên độ mỗi trục = giới hạn → |lệch| ≤ giới hạn
    ph = rng.uniform(0, 2 * np.pi, (3, n))  # ref(0) ≠ tâm nói chung → env khởi tạo drone tại ref(0)

    def fn(t):
        arg = w * t + ph
        p = CENTER + (amp * np.sin(arg)).sum(1)
        v = (amp * w * np.cos(arg)).sum(1)
        a = -(amp * w * w * np.sin(arg)).sum(1)
        return p, v, a
    return Reference(name, fn, dict(seed=int(seed), f=f.tolist(), amp=amp.tolist()))


def make_reference(name: str, seed: int = 0) -> Reference:
    if name == "hover":
        return hover()
    if name == "circle":
        return circle()
    if name == "fig8":
        return fig8()
    if name == "step":
        return step()
    if name == "random":
        return random_sines(seed)
    if name == "random_eval":
        return random_sines(10_000 + seed, "random_eval")  # dải seed riêng, không trùng seed train
    raise ValueError(name)


def envelope(ref: Reference, seconds=10.0, dt=0.01) -> dict:
    t = np.arange(0, seconds + 1e-9, dt)
    P, V, A = map(np.array, zip(*[ref(ti) for ti in t]))
    return dict(max_dev_xy=float(np.abs(P[:, :2] - CENTER[:2]).max()), max_dev_z=float(np.abs(P[:, 2] - CENTER[2]).max()),
                max_speed=float(np.linalg.norm(V, axis=1).max()), max_acc=float(np.linalg.norm(A, axis=1).max()))
