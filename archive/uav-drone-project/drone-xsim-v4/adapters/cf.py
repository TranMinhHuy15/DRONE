"""Adapter Crazyflow @aa54a0e (simulator C).

Quy ước gốc (đo ở nb05): quaternion xyzw, ω hệ thân, G = 9.81, thứ tự và dấu motor = chuẩn.
→ conv: không cần đổi gì ngoài numpy↔jax.
Plant mặc định: cf2x_L250, first_principles (đa thức lực đẩy, rotor bậc nhất bất đối xứng, drag tường minh,
mô-men gyroscopic). Trạng thái rotor là một phần của State (RPM) → reset phải đặt nó (nb05: spin-up từ 0
làm drone hụt 320 mm sau 0,3 s).
phys mods:
- mass    : ghi đè data.params.mass.
- no_drag : drag_matrix = 0 (chỉ để test G1, không dùng cho thực nghiệm).
Sim chạy freq = 1000 Hz, mỗi step_rotor = 2 bước vật lý.
"""
from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np

from xsim_core.conventions import State
from xsim_core.params import DroneParams, cf2x_L250_crazyflow

from .base import Adapter


class CfAdapter(Adapter):
    name = "cf"

    def __init__(self, config="conv", engine="first_principles", phys_mods=None, mass=None, drone="cf2x_L250",
                 sim_freq=None):
        super().__init__(config, phys_mods, mass, engine, sim_freq)
        import jax.numpy as jnp
        from crazyflow.control import Control
        from crazyflow.drones import Drone
        from crazyflow.sim import Dynamics, Sim
        self.jnp = jnp
        self.sim = Sim(drone=getattr(Drone, drone), dynamics=getattr(Dynamics, engine), control=Control.rotor_vel,
                       freq=self.sim_freq)
        self.sim.reset()
        self.substeps = self.sim_freq // self.ctrl_freq
        assert drone == "cf2x_L250", "DroneParams chỉ khai báo sẵn cho cf2x_L250"
        self._params = cf2x_L250_crazyflow()
        if "mass" in self.phys_mods and mass is not None:
            d = self.sim.data
            self.sim.data = d.replace(params=d.params.replace(mass=jnp.full_like(d.params.mass, float(mass))))
            self._params.mass = float(mass)
        if "no_drag" in self.phys_mods:  # chỉ dùng cho test G1 (rơi tự do)
            d = self.sim.data
            if not hasattr(d.params, "drag_matrix"):
                raise AttributeError(f"data.params không có drag_matrix; có: {[k for k in dir(d.params) if not k.startswith('_')]}")
            self.sim.data = d.replace(params=d.params.replace(drag_matrix=jnp.zeros_like(d.params.drag_matrix)))
        self._last_u = np.full(4, self._params.hover_rpm)

    @property
    def params(self) -> DroneParams:
        return self._params

    def state(self) -> State:
        st = self.sim.data.states
        f = lambda a: np.asarray(a, dtype=float)[0, 0].copy()
        return State(f(st.pos), f(st.quat), f(st.vel), f(st.ang_vel), f(st.rotor_vel), self.t)

    def reset(self, s: State) -> State:
        jnp = self.jnp
        d = self.sim.data
        rotor = np.full(4, self._params.hover_rpm) if s.rotor is None else np.broadcast_to(np.asarray(s.rotor, float), (4,)).copy()
        a = lambda x: jnp.asarray(np.asarray(x, np.float32).reshape(1, 1, -1))
        st = d.states.replace(pos=a(s.pos), quat=a(s.quat), vel=a(s.vel), ang_vel=a(s.omega_b), rotor_vel=a(rotor))
        self.sim.data = d.replace(states=st)
        self.sim.rotor_vel_control(a(rotor))
        self._last_u = rotor.copy()
        self.t, self.n_ctrl_steps = 0.0, 0
        return self.state()

    def step_rotor(self, u_rpm) -> State:
        u = np.asarray(u_rpm, np.float32).reshape(1, 1, 4)
        self.sim.rotor_vel_control(self.jnp.asarray(u))
        self.sim.step(self.substeps)
        self._last_u = u.reshape(4)
        self.t += self.dt
        self.n_ctrl_steps += 1
        return self.state()

    def step_rotor_n(self, u_rpm, n: int) -> State:
        u = np.asarray(u_rpm, np.float32).reshape(1, 1, 4)
        self.sim.rotor_vel_control(self.jnp.asarray(u))
        self.sim.step(self.substeps * n)
        self._last_u = u.reshape(4)
        self.t += n * self.dt
        self.n_ctrl_steps += n
        return self.state()

    def close(self):
        try:
            self.sim.close()
        except Exception:
            pass
