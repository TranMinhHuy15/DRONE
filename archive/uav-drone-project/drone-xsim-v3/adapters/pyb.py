"""Adapter gym-pybullet-drones @781e434 (simulator A).

Quy ước gốc (đo ở nb03): quaternion xyzw, ω ở hệ THẾ GIỚI, G = 9.8, thứ tự motor = chuẩn.
→ conv: chỉ đổi ω thế giới → thân.
phys mods:
- no_damping : tắt linear/angular damping mặc định của Bullet (≈0.077/s đo ở nb03). Không ảnh hưởng DYN.
- g981       : G = 9.81 (env.G, env.GRAVITY và p.setGravity).
- mass       : ghi đè khối lượng (URDF qua changeDynamics + env.M cho DYN).
Engine: "PYB" (Bullet) hoặc "DYN" (tích phân tường minh trong Python).
"""
from __future__ import annotations

import contextlib
import io
import os
import sys

import numpy as np

from xsim_core.conventions import State, omega_body_to_world, omega_world_to_body
from xsim_core.params import DroneParams, cf2x_pybullet

from .base import Adapter


def _import():
    repo = os.environ.get("GPD_REPO")
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    import pybullet as p
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics
    return p, CtrlAviary, DroneModel, Physics


class PybAdapter(Adapter):
    name = "pyb"

    def __init__(self, config="conv", engine="PYB", phys_mods=None, mass=None, sim_freq=None):
        super().__init__(config, phys_mods, mass, engine, sim_freq)
        p, CtrlAviary, DroneModel, Physics = _import()
        self.p = p
        with contextlib.redirect_stdout(io.StringIO()):
            self.env = CtrlAviary(drone_model=DroneModel.CF2X, physics=getattr(Physics, engine),
                                  pyb_freq=self.sim_freq, ctrl_freq=self.ctrl_freq, gui=False, user_debug_gui=False,
                                  initial_xyzs=np.array([[0.0, 0.0, 1.0]]))
        e = self.env
        if "g981" in self.phys_mods:
            e.G = 9.81
        if "mass" in self.phys_mods and mass is not None:
            e.M = float(mass)
        e.GRAVITY = e.G * e.M
        e.MAX_RPM = np.sqrt((e.THRUST2WEIGHT_RATIO * e.GRAVITY) / (4 * e.KF))
        with contextlib.redirect_stdout(io.StringIO()):
            e.reset(seed=0)  # _housekeeping đặt lại gravity theo e.G
        self._apply_body_mods()
        self._params = cf2x_pybullet(mass=e.M, G_=e.G)
        self._params.rpm_max = float(e.MAX_RPM)

    def default_phys_mods(self):
        return ("no_damping", "g981")

    def _apply_body_mods(self):
        e, p = self.env, self.p
        kw = {}
        if "no_damping" in self.phys_mods:
            kw.update(linearDamping=0.0, angularDamping=0.0)
        if "mass" in self.phys_mods:
            kw.update(mass=float(e.M))
        if kw:
            p.changeDynamics(e.DRONE_IDS[0], -1, physicsClientId=e.CLIENT, **kw)

    @property
    def params(self) -> DroneParams:
        return self._params

    def state(self) -> State:
        e = self.env
        q = np.asarray(e.quat[0], float)
        if self.engine == "DYN":
            wb = np.asarray(e.rpy_rates[0], float).copy()
        else:
            wb = omega_world_to_body(q, e.ang_v[0])
        return State(np.asarray(e.pos[0], float).copy(), q.copy(), np.asarray(e.vel[0], float).copy(), wb, None, self.t)

    def reset(self, s: State) -> State:
        e, p = self.env, self.p
        p.resetBasePositionAndOrientation(e.DRONE_IDS[0], s.pos.tolist(), s.quat.tolist(), physicsClientId=e.CLIENT)
        p.resetBaseVelocity(e.DRONE_IDS[0], s.vel.tolist(), omega_body_to_world(s.quat, s.omega_b).tolist(),
                            physicsClientId=e.CLIENT)
        e._updateAndStoreKinematicInformation()
        if hasattr(e, "rpy_rates"):
            e.rpy_rates[0] = np.asarray(s.omega_b, float)
        e.last_clipped_action = np.zeros((1, 4))
        self.t, self.n_ctrl_steps = 0.0, 0
        return self.state()

    def step_rotor(self, u_rpm) -> State:
        u = np.clip(np.asarray(u_rpm, float), 0.0, self.env.MAX_RPM).reshape(1, 4)
        self.env.step(u)
        self.t += self.dt
        self.n_ctrl_steps += 1
        return self.state()

    def close(self):
        with contextlib.suppress(Exception):
            self.env.close()
