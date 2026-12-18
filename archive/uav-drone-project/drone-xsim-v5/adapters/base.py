"""Hợp đồng adapter. Mọi chi tiết riêng của simulator chỉ nằm trong adapters/*.py.

Ba cấu hình (blueprint M1), luôn báo cáo tách riêng:
- upstream : không dùng adapter (chỉ để so với cách dùng gốc, không đi qua lớp này).
- conv     : chỉ chuẩn hóa quy ước (thứ tự motor theo vị trí, quaternion, frame của ω, đơn vị). Không đổi plant.
- phys     : thêm các sửa vật lý có tên trong `phys_mods` (đổi plant). Mỗi mod được ghi lại.
"""
from __future__ import annotations

import abc
import time

import numpy as np

from xsim_core.conventions import State
from xsim_core.params import DroneParams

PHYS_MODS_ALL = ("no_damping", "no_fluid", "g981", "yaw_mirror_fix", "mass", "no_drag")  # no_drag: chỉ cho test G1


class Adapter(abc.ABC):
    name = "base"
    sim_freq = 1000  # tích phân vật lý
    ctrl_freq = 500  # step_rotor

    def __init__(self, config="conv", phys_mods=None, mass=None, engine=None, sim_freq=None, vehicle=None):
        assert config in ("conv", "phys")
        self.vehicle = vehicle  # xsim_core.vehicle.Vehicle hoặc None (plant gốc của simulator)
        if sim_freq is not None:
            self.sim_freq = int(sim_freq)
        assert self.sim_freq % self.ctrl_freq == 0
        self.engine = engine
        self.config = config
        self.phys_mods = tuple(phys_mods if phys_mods is not None else (self.default_phys_mods() if config == "phys" else ()))
        if mass is not None and "mass" not in self.phys_mods:
            self.phys_mods = self.phys_mods + ("mass",)
        if vehicle is not None and getattr(vehicle, "drag_c", None):
            self.phys_mods = self.phys_mods + ("drag_body_effective",)  # ghi lại: plant có drag hiệu dụng của hồ sơ
        self.mass_override = mass
        self.t = 0.0
        self.n_ctrl_steps = 0

    # ---- bắt buộc ----
    @abc.abstractmethod
    def reset(self, s: State) -> State:
        """Đặt trạng thái tùy ý (kể cả vận tốc và tốc độ rotor nếu sim có)."""

    @abc.abstractmethod
    def step_rotor(self, u_rpm) -> State:
        """Một bước điều khiển (1/ctrl_freq s) với lệnh RPM theo thứ tự motor chuẩn."""

    @abc.abstractmethod
    def state(self) -> State: ...

    def step_rotor_n(self, u_rpm, n: int) -> State:
        """Giữ cùng lệnh trong n bước điều khiển. Adapter có thể ghi đè để gộp lời gọi (Crazyflow: một lần JIT)."""
        s = None
        for _ in range(n):
            s = self.step_rotor(u_rpm)
        return s

    @property
    @abc.abstractmethod
    def params(self) -> DroneParams:
        """Tham số plant đang chạy (sau phys mods)."""

    def default_phys_mods(self):
        return ()

    def close(self):
        pass

    # ---- tiện ích ----
    @property
    def dt(self):
        return 1.0 / self.ctrl_freq

    def describe(self) -> dict:
        return dict(adapter=self.name, config=self.config, engine=self.engine, phys_mods=list(self.phys_mods),
                    sim_freq=self.sim_freq, ctrl_freq=self.ctrl_freq, params=self.params.to_dict(),
                    vehicle=None if self.vehicle is None else self.vehicle.describe())

    def run(self, u_fn, seconds):
        """u_fn(k, s) -> RPM. Trả mảng (T+1, 13) [pos quat vel ω_B] và thời gian chạy."""
        s = self.state()
        out = [s.vec()]
        t0 = time.perf_counter()
        for k in range(int(round(seconds * self.ctrl_freq))):
            s = self.step_rotor(u_fn(k, s))
            out.append(s.vec())
        return np.array(out), time.perf_counter() - t0
