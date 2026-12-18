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
vehicle= (v5): drone cf21B_500 làm khung, ghi đè mass, J, L, rpm2thrust = [0,0,kF], rpm2torque = [0,0,kM], prop_inertia = 0,
drag = 0, clip RPM = rpm_max của hồ sơ; rotor_mode "measured" đặt thẳng trạng thái rotor (không lag).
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
                 sim_freq=None, vehicle=None, rotor_mode=None):
        """rotor_mode (chỉ khi có vehicle):
        - "measured": RPM đưa vào là RPM ĐO → đặt thẳng trạng thái rotor mỗi bước, rotor_dyn_coef = 0 (không chồng thêm lag).
        - "native": giữ động học rotor của Crazyflow (rotor_dyn_coef của drone gốc) — chỉ dùng cho probe cơ chế."""
        if vehicle is not None:
            if mass is not None:
                raise ValueError("vehicle đã có khối lượng; không dùng thêm mass=")
            config = "phys"
            drone = "cf21B_500"  # mô hình hình học/hiển thị gần nhất; mọi tham số động lực bị ghi đè từ hồ sơ
            rotor_mode = rotor_mode or "measured"
            assert rotor_mode in ("measured", "native"), rotor_mode
        self.rotor_mode = rotor_mode
        super().__init__(config, phys_mods, mass, engine, sim_freq, vehicle=vehicle)
        import jax.numpy as jnp
        from crazyflow.control import Control
        from crazyflow.drones import Drone
        from crazyflow.sim import Dynamics, Sim
        self.jnp = jnp
        self.sim = Sim(drone=getattr(Drone, drone), dynamics=getattr(Dynamics, engine), control=Control.rotor_vel,
                       freq=self.sim_freq)
        self.sim.reset()
        self.substeps = self.sim_freq // self.ctrl_freq
        if vehicle is not None:
            self._apply_vehicle(vehicle)
            self._params = vehicle.drone_params()
            self._last_u = np.full(4, vehicle.hover_rpm)
            return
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

    def _apply_vehicle(self, v):
        """Ghi hồ sơ xe vào params JAX của first_principles, đặt lại giới hạn clip lệnh rotor, cập nhật default_data cho reset."""
        jnp = self.jnp
        from functools import partial
        from crazyflow.sim.sim import clip_rotor_vel_cmd
        d = self.sim.data; P = d.params
        full = lambda like, val: jnp.broadcast_to(jnp.asarray(val, dtype=like.dtype), like.shape)
        J = np.diag(v.J_diag)
        upd = dict(mass=full(P.mass, v.mass), J=full(P.J, J), J_inv=full(P.J_inv, np.linalg.inv(J)), L=full(P.L, v.L_xy),
                   rpm2thrust=full(P.rpm2thrust, [0.0, 0.0, v.kF_rpm]), rpm2torque=full(P.rpm2torque, [0.0, 0.0, v.kM_rpm]),
                   prop_inertia=full(P.prop_inertia, 0.0),
                   # first_principles: F_world = Rᵀ_wb · D · R_wb · v (D trong hệ thân, âm = cản) → D = diag(−m·cx, −m·cy, 0) khi bật drag
                   drag_matrix=full(P.drag_matrix, np.diag([-v.mass * v.drag_c[0], -v.mass * v.drag_c[1], 0.0]) if v.drag_c else np.zeros((3, 3))))
        if self.rotor_mode == "measured":
            upd["rotor_dyn_coef"] = full(P.rotor_dyn_coef, [0.0, 0.0, 0.0, 0.0])
        from xsim_core.conventions import MIXING
        mix = np.asarray(P.mixing_matrix).reshape(-1, 3, 4)[0]
        if not (np.allclose(mix[:2], MIXING[:2]) and np.allclose(mix[2], v.yaw_sign)):
            raise ValueError(f"mixing của Crazyflow {mix.tolist()} ≠ quy ước chuẩn {MIXING[:2].tolist()} / yaw_sign hồ sơ {v.yaw_sign}")
        self.sim.data = d.replace(params=P.replace(**upd))
        self.sim.step_pipeline["clip_rotor_vel_cmd"] = partial(clip_rotor_vel_cmd, lower=0.0, upper=float(v.rpm_max), dynamics=self.sim.dynamics)
        self.sim._step = self.sim.build_step_fn()
        self.sim.build_default_data()
        self.rpm_clip = (0.0, float(v.rpm_max))

    def plant_readback(self) -> dict:
        P = self.sim.data.params
        f = lambda a: np.asarray(a, float).reshape(-1)
        J = np.asarray(P.J, float).reshape(-1, 3, 3)[0]
        return dict(mass=float(f(P.mass)[0]), J_diag=np.diag(J).tolist(), L_xy=float(f(P.L)[0]), rpm2thrust=f(P.rpm2thrust)[:3].tolist(),
                    rpm2torque=f(P.rpm2torque)[:3].tolist(), prop_inertia=float(f(P.prop_inertia)[0]), drag_matrix_absmax=float(np.abs(f(P.drag_matrix)).max()),
                    drag_matrix_diag=np.diag(np.asarray(P.drag_matrix, float).reshape(-1, 3, 3)[0]).tolist(),
                    drag_matrix_offdiag_absmax=float(np.abs(np.asarray(P.drag_matrix, float).reshape(-1, 3, 3)[0] * (1 - np.eye(3))).max()),
                    rotor_dyn_coef=f(P.rotor_dyn_coef)[:4].tolist(), mixing=np.asarray(P.mixing_matrix, float).reshape(-1, 3, 4)[0].tolist(),
                    gravity=f(P.gravity_vec)[:3].tolist(), rpm_clip=list(getattr(self, "rpm_clip", (None, None))), rotor_mode=self.rotor_mode,
                    sim_freq=int(self.sim.freq))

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
        self.sim.data = d.replace(states=st, core=d.core.replace(steps=jnp.zeros_like(d.core.steps)))  # core.steps = đồng hồ gốc (sim.time)
        self.sim.rotor_vel_control(a(rotor))
        self._last_u = rotor.copy()
        self.t, self.n_ctrl_steps = 0.0, 0
        return self.state()

    def native_clock(self) -> dict:
        steps = int(np.asarray(self.sim.data.core.steps).reshape(-1)[0])
        return dict(time_s=float(np.asarray(self.sim.time).reshape(-1)[0]), clock_source="sim.time (core.steps/freq)", step_counter=steps, counter_time_s=steps / self.sim.freq)

    def _set_rotor_state(self, u):
        """Đường RPM đo: RPM là trạng thái (đã clip như lệnh), giữ bậc thang trong bước điều khiển."""
        lo, hi = self.rpm_clip
        st = self.sim.data.states
        self.sim.data = self.sim.data.replace(states=st.replace(rotor_vel=self.jnp.asarray(np.clip(u, lo, hi), st.rotor_vel.dtype).reshape(st.rotor_vel.shape)))

    def step_rotor(self, u_rpm) -> State:
        u = np.asarray(u_rpm, np.float32).reshape(1, 1, 4)
        if self.vehicle is not None and self.rotor_mode == "measured":
            self._set_rotor_state(u)
        self.sim.rotor_vel_control(self.jnp.asarray(u))
        self.sim.step(self.substeps)
        self._last_u = u.reshape(4)
        self.t += self.dt
        self.n_ctrl_steps += 1
        return self.state()

    def step_rotor_n(self, u_rpm, n: int) -> State:
        u = np.asarray(u_rpm, np.float32).reshape(1, 1, 4)
        if self.vehicle is not None and self.rotor_mode == "measured":
            self._set_rotor_state(u)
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
