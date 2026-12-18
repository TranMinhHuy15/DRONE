"""DroneParams: mô tả plant ở mức controller/mixer cần biết.

Lực đẩy mỗi motor f(u) = c0 + c1·u + c2·u² (u tính bằng RPM).
- pybullet / MuJoCo-Drones-Gym: c = (0, 0, k_F).
- Crazyflow first_principles: đa thức đã fit (có số hạng bậc 1).
Mô-men phản lực mỗi motor = thrust2torque · f (Crazyflow) hoặc (k_M/k_F)·f (pybullet/MuJoCo).
L_xy là khoảng cách từ tâm tới motor theo trục x (hoặc y): mô-men roll = L_xy · Σ(±f).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .conventions import G


@dataclass
class DroneParams:
    name: str
    mass: float
    J: np.ndarray
    L_xy: float
    rpm2thrust: np.ndarray  # (c0, c1, c2)
    thrust2torque: float
    rpm_max: float
    rpm_min: float = 0.0
    tau_up: float | None = None  # hằng số thời gian rotor (s), None = tức thời
    tau_down: float | None = None
    g: float = G  # gia tốc trọng trường mà simulator thực sự dùng
    yaw_sign: float = 1.0  # +1: chiều quay motor như chuẩn; −1: ảnh gương (MuJoCo conv). Là cấu hình khung, không phải hiệu chuẩn
    notes: dict = field(default_factory=dict)

    def thrust(self, u):
        c0, c1, c2 = self.rpm2thrust
        return c0 + c1 * np.asarray(u) + c2 * np.asarray(u) ** 2

    def rpm_for_thrust(self, f):
        """Nghiệm dương của c2·u² + c1·u + (c0 − f) = 0. Không dùng √(mg/4k_F) cho đa thức có c1."""
        c0, c1, c2 = self.rpm2thrust
        f = np.asarray(f, dtype=float)
        return (-c1 + np.sqrt(c1 ** 2 - 4 * c2 * (c0 - f))) / (2 * c2)

    @property
    def hover_rpm(self) -> float:
        return float(self.rpm_for_thrust(self.mass * self.g / 4))

    @property
    def thrust_max(self) -> float:
        return float(self.thrust(self.rpm_max))

    @staticmethod
    def from_dict(d: dict) -> "DroneParams":
        d = dict(d)
        d["J"] = np.asarray(d["J"], float)
        d["rpm2thrust"] = np.asarray(d["rpm2thrust"], float)
        return DroneParams(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def cf2x_pybullet(mass=0.027, G_=None) -> DroneParams:
    """CF2X của gym-pybullet-drones (cf2x.urdf) — MuJoCo-Drones-Gym chép y nguyên."""
    kf, km, arm, t2w = 3.16e-10, 7.94e-12, 0.0397, 2.25
    g = G if G_ is None else G_
    rpm_max = float(np.sqrt(t2w * g * mass / (4 * kf)))
    return DroneParams("cf2x_pyb", mass, np.diag([1.4e-5, 1.4e-5, 2.17e-5]), arm / np.sqrt(2),
                       np.array([0.0, 0.0, kf]), km / kf, rpm_max, g=g,
                       notes={"kf": kf, "km": km, "arm": arm, "t2w": t2w})


def cf2x_L250_crazyflow() -> DroneParams:
    """cf2x_L250, Crazyflow first_principles @aa54a0e (đã đo ở nb05)."""
    c = np.array([0.0, -5.382196214637237e-7, 2.4582929831265485e-10])
    p = DroneParams("cf2x_L250", 0.0328, np.diag([16.8e-6, 16.8e-6, 29.8e-6]), 0.03253, c,
                    0.007350862856566459, 0.0, tau_up=0.136, tau_down=0.100)
    p.rpm_max = float(p.rpm_for_thrust(0.12))
    return p
