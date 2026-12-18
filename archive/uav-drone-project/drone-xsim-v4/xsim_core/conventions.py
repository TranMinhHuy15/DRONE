"""Quy ước chuẩn (canonical) cho mọi adapter.

- z hướng lên, G = 9.81 m/s².
- Quaternion xyzw (scipy), vị trí/vận tốc ở hệ thế giới, vận tốc góc ω ở hệ THÂN.
- Thứ tự motor chuẩn = pybullet = Crazyflow = IDSIA:
    m0 (+x, −y), m1 (−x, −y), m2 (−x, +y), m3 (+x, +y)
  Dấu mô-men yaw (phản lực): τz ∝ −t0 + t1 − t2 + t3.
- Lệnh motor chuẩn: tốc độ rotor tính bằng RPM.
Đã đo ở nb03/nb04/nb05 (xem drone-rl-5-notebooks-findings.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81
MOTOR_XY = np.array([[1, -1], [-1, -1], [-1, 1], [1, 1]], dtype=float)  # dấu vị trí (x, y)
YAW_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])
# Hàng: roll, pitch, yaw. τ = MIX · f (với L ở hàng 0-1 và k_M/k_F ở hàng 2). Giống mixing_matrix của Crazyflow.
MIXING = np.array([[-1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, -1.0], YAW_SIGN])


def expected_motor_signs() -> np.ndarray:
    """Dấu (Δωx, Δωy, Δωz) khi tăng riêng motor i. Shape (4, 3)."""
    return np.sign(MIXING.T)


def quat_wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 1:4], q[..., :1]], axis=-1)


def quat_xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 3:4], q[..., :3]], axis=-1)


def rotmat(q_xyzw) -> np.ndarray:
    """Ma trận quay R (thân → thế giới) từ quaternion xyzw, numpy thuần."""
    x, y, z, w = np.asarray(q_xyzw, dtype=float) / np.linalg.norm(q_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_euler(rpy) -> np.ndarray:
    """rpy (rad, thứ tự xyz ngoại = ZYX nội như pybullet) → quaternion xyzw."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.array([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ])


def omega_world_to_body(q_xyzw, w_world):
    return rotmat(q_xyzw).T @ np.asarray(w_world, dtype=float)


def omega_body_to_world(q_xyzw, w_body):
    return rotmat(q_xyzw) @ np.asarray(w_body, dtype=float)


def tilt_deg(q_xyzw) -> float:
    """Góc giữa trục z thân và trục z thế giới."""
    return float(np.degrees(np.arccos(np.clip(rotmat(q_xyzw)[2, 2], -1.0, 1.0))))


@dataclass
class State:
    """Trạng thái chuẩn s = (p, q, v, ω_B) + tốc độ rotor (RPM, nếu simulator có)."""
    pos: np.ndarray
    quat: np.ndarray  # xyzw
    vel: np.ndarray
    omega_b: np.ndarray
    rotor: np.ndarray | None = None
    t: float = 0.0

    @staticmethod
    def hover(z=1.0, rotor=None) -> "State":
        return State(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3),
                     None if rotor is None else np.full(4, float(rotor)))

    def copy(self) -> "State":
        return State(self.pos.copy(), self.quat.copy(), self.vel.copy(), self.omega_b.copy(),
                     None if self.rotor is None else self.rotor.copy(), self.t)

    def vec(self) -> np.ndarray:
        return np.concatenate([self.pos, self.quat, self.vel, self.omega_b])
