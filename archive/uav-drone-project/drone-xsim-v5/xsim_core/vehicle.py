"""Hồ sơ xe (I0): một nguồn tham số plant cho cả ba simulator.

load_vehicle("cf21b_idsia_v0", "nominal_idsia") → Vehicle (đơn vị RPM cho lực/mô-men, như mọi adapter dùng).
Mọi adapter nhận `vehicle=` và tự ghi tham số đó vào plant của simulator (URDF / DRONE_PARAMS / params JAX),
không chỉ vào DroneParams.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .params import DroneParams

PROFILE_DIR = Path(__file__).resolve().parents[1] / "profiles"
RAD2RPM_SQ = (2 * np.pi / 60) ** 2  # k[N/RPM²] = k[N/(rad/s)²] · (2π/60)²


@dataclass
class Vehicle:
    vehicle_id: str
    variant: str
    mass: float
    g: float
    J_diag: np.ndarray
    L_xy: float
    kF_rpm: float
    kM_rpm: float
    yaw_sign: np.ndarray
    rpm_max: float
    profile_sha256: str
    labels: dict = field(default_factory=dict)
    drag_c: tuple | None = None  # (cx, cy) 1/s khi bật drag hiệu dụng; None = tắt (matched mode gốc)

    @property
    def arm_radius(self) -> float:
        """Khoảng cách tâm–motor (PyBullet/MuJoCo dùng 'arm' này rồi chia √2)."""
        return float(self.L_xy * np.sqrt(2))

    @property
    def hover_rpm(self) -> float:
        return float(np.sqrt(self.mass * self.g / (4 * self.kF_rpm)))

    @property
    def thrust2weight_at_rpm_max(self) -> float:
        return float(4 * self.kF_rpm * self.rpm_max ** 2 / (self.mass * self.g))

    def drone_params(self) -> DroneParams:
        return DroneParams(f"{self.vehicle_id}/{self.variant}", self.mass, np.diag(self.J_diag), self.L_xy, np.array([0.0, 0.0, self.kF_rpm]),
                           self.kM_rpm / self.kF_rpm, self.rpm_max, g=self.g,
                           notes=dict(vehicle_id=self.vehicle_id, variant=self.variant, profile_sha256=self.profile_sha256))

    def describe(self) -> dict:
        d = asdict(self)
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()} | dict(hover_rpm=self.hover_rpm,
                                                                                                  t2w=self.thrust2weight_at_rpm_max, plant_mode=self.plant_mode)

    @property
    def plant_mode(self) -> str:
        return "matched+drag_body" if self.drag_c else "matched"

    def drag_force_body(self, v_body):
        """F_body = −m·[cx·vx, cy·vy, 0] (N). Bằng 0 khi drag tắt."""
        v_body = np.asarray(v_body, float)
        if not self.drag_c:
            return np.zeros_like(v_body)
        cx, cy = self.drag_c
        return -self.mass * np.stack([cx * v_body[..., 0], cy * v_body[..., 1], np.zeros_like(v_body[..., 0])], axis=-1)

    def drag_force_world(self, R_body_to_world, v_world):
        R = np.asarray(R_body_to_world, float)
        return R @ self.drag_force_body(R.T @ np.asarray(v_world, float))

    # lực/mô-men kỳ vọng (để test): u RPM, thứ tự motor chuẩn
    def wrench(self, u):
        u = np.asarray(u, float); f = self.kF_rpm * u ** 2; t = self.kM_rpm * u ** 2
        from .conventions import MIXING
        M = np.asarray(MIXING, float)
        tx = self.L_xy * (M[0] @ f); ty = self.L_xy * (M[1] @ f); tz = float(np.asarray(self.yaw_sign, float) @ t)
        return float(f.sum()), np.array([tx, ty, tz])


def load_vehicle(vehicle_id: str = "cf21b_idsia_v0", variant: str = "nominal_idsia", path: str | Path | None = None, drag: bool = False) -> Vehicle:
    p = Path(path) if path else PROFILE_DIR / f"{vehicle_id}.json"
    raw = p.read_bytes(); P = json.loads(raw)
    V = P["variants"][variant]
    kM_rpm = V["kM_rpm"]["value"] if "kM_rpm" in V else V["kM_rads"]["value"] * RAD2RPM_SQ
    labels = {k: v.get("label") for k, v in {**P, **V}.items() if isinstance(v, dict) and "label" in v}
    return Vehicle(vehicle_id=P["vehicle_id"], variant=variant, mass=float(P["mass_kg"]["value"]), g=float(P["g"]),
                   J_diag=np.asarray(V["J_diag"]["value"], float), L_xy=float(P["L_xy_m"]["value"]),
                   kF_rpm=float(P["kF_rads"]["value"] * RAD2RPM_SQ), kM_rpm=float(kM_rpm), yaw_sign=np.asarray(P["yaw_sign"]["value"], float),
                   rpm_max=float(P["rpm_limit_replay"]["value"]), profile_sha256=hashlib.sha256(raw).hexdigest(), labels=labels,
                   drag_c=(float(P["drag_body_effective"]["cx"]), float(P["drag_body_effective"]["cy"])) if drag else None)
