"""Adapter MuJoCo-Drones-Gym @664e736 (simulator B).

Quy ước gốc (đo ở nb04): quaternion wxyz, ω ở hệ THÂN, G = 9.81, CF2X 27 g chép từ pybullet.
Motor là ẢNH GƯƠNG của pybullet: mj m0..m3 ở (+x,+y), (−x,+y), (−x,−y), (+x,−y), cùng công thức yaw
−t0+t1−t2+t3. So theo index với pybullet thì chỉ roll đảo dấu (nb04).

conv: hoán vị motor theo VỊ TRÍ HÌNH HỌC (chuẩn m_i → mj m_{3−i}); roll/pitch khớp, yaw NGƯỢC
      (vì chiều quay gắn với index, không gắn với vị trí). Đây là khác biệt plant thật (chirality).
phys mods:
- yaw_mirror_fix : đảo dấu mô-men phản lực (KM → −KM) để yaw khớp chuẩn. Thay plant → chỉ ở phys.
- no_fluid       : model.opt.density = viscosity = 0 (drag chất lưu ngầm ≈0.056/s đo ở nb04).
- mass           : ghi đè khối lượng (model.body_mass + env.M).
- dyn_quat_fix   : chỉ cho engine DYN. Repo gốc (base_aviary._integrateQ) chép công thức tích phân quaternion
                   dạng xyzw của pybullet nhưng áp lên quaternion wxyz → sai hướng khi ω ≠ 0 (kiểm số: lệch 147°
                   sau 0,5 s quay ω = (2,1,4) rad/s). Repo cũng ghi ω (đã quay sang hệ thế giới) vào qvel góc,
                   vốn là hệ thân với freejoint. Mod này thay _integrateQ bằng bản đúng; adapter luôn đọc ω_B từ
                   env.rpy_rates khi chạy DYN (cả conv), nên chỉ phần tích phân là thay plant.
Engine: "MJC" (MuJoCo) hoặc "DYN".
"""
from __future__ import annotations

import contextlib
import io
import os
import sys

import numpy as np

from xsim_core.conventions import State, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz
from xsim_core.params import DroneParams, cf2x_pybullet

from .base import Adapter

PERM = np.array([3, 2, 1, 0])  # u_mj[PERM[i]] = u_chuẩn[i]


def _import():
    repo = os.environ.get("MJ_REPO")
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    import mujoco
    from multi_drone_mujoco.envs.base_aviary import BaseAviary
    from multi_drone_mujoco.utils.enums import ActionType, DroneModel, Physics
    return mujoco, BaseAviary, ActionType, DroneModel, Physics


def _integrate_q_wxyz(self, quat, omega, dt):
    """Bản đúng cho quaternion wxyz: đổi sang xyzw, dùng đúng công thức của pybullet, đổi lại."""
    n = np.linalg.norm(omega)
    if n < 1e-10:
        return quat
    p, q, r = omega
    lam = 0.5 * np.array([[0, r, -q, p], [-r, 0, p, q], [q, -p, 0, r], [-p, -q, -r, 0]])
    th = n * dt / 2
    qx = np.array([quat[1], quat[2], quat[3], quat[0]])
    qx = (np.eye(4) * np.cos(th) + 2 / n * lam * np.sin(th)) @ qx
    qx /= np.linalg.norm(qx)
    return np.array([qx[3], qx[0], qx[1], qx[2]])


class MjAdapter(Adapter):
    name = "mj"

    def __init__(self, config="conv", engine="MJC", phys_mods=None, mass=None, sim_freq=None, vehicle=None):
        if vehicle is not None:
            if mass is not None:
                raise ValueError("vehicle đã có khối lượng; không dùng thêm mass=")
            config = "phys"  # hồ sơ xe là thay plant → luôn ở cấu hình phys
        super().__init__(config, phys_mods, mass, engine, sim_freq, vehicle=vehicle)
        mujoco, BaseAviary, ActionType, DroneModel, Physics = _import()
        self.mujoco = mujoco
        import multi_drone_mujoco.envs.base_aviary as BA
        saved = BA.DRONE_PARAMS[DroneModel.CF2X]
        if vehicle is not None:
            # XML (khối lượng, quán tính) và mọi hằng số dẫn xuất được sinh trong __init__ từ DRONE_PARAMS → thay tạm bảng này
            BA.DRONE_PARAMS[DroneModel.CF2X] = dict(saved, mass=vehicle.mass, arm_length=vehicle.arm_radius,
                                                    thrust2weight_ratio=vehicle.thrust2weight_at_rpm_max,
                                                    ixx=float(vehicle.J_diag[0]), iyy=float(vehicle.J_diag[1]), izz=float(vehicle.J_diag[2]),
                                                    kf=vehicle.kF_rpm, km=vehicle.kM_rpm)
        Env = BaseAviary
        if vehicle is not None and vehicle.drag_c:
            veh = vehicle

            class _DragAviary(BaseAviary):
                """Drag hiệu dụng, áp mỗi bước vật lý con; cùng công thức với PyBullet/Crazyflow."""

                def _physics(self, rpm, nth_drone):
                    super()._physics(rpm, nth_drone)  # repo GÁN xfrc_applied (không cộng dồn) → drag cộng sau
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"drone{nth_drone}")
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"drone{nth_drone}_joint")
                    qv = self.model.jnt_dofadr[jid]
                    R = np.array(self.data.xmat[bid]).reshape(3, 3)  # cùng ma trận quay repo dùng cho lực đẩy
                    self.data.xfrc_applied[bid, :3] += veh.drag_force_world(R, self.data.qvel[qv:qv + 3])

                def _dynamics(self, rpm, nth_drone):
                    # như PyBullet DYN: v' = v + h·a, x' = x + h·v' → thêm v' += h·a_d, x' += h²·a_d (a_d ở trạng thái đầu bước con)
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"drone{nth_drone}")
                    R0 = np.array(self.data.xmat[bid]).reshape(3, 3).copy(); vel0 = self.vel[nth_drone, :].copy()
                    super()._dynamics(rpm, nth_drone)
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"drone{nth_drone}_joint")
                    qp, qv = self.model.jnt_qposadr[jid], self.model.jnt_dofadr[jid]; h = self.SIM_TIMESTEP
                    a_d = veh.drag_force_world(R0, vel0) / veh.mass
                    self.data.qvel[qv:qv + 3] += h * a_d
                    self.data.qpos[qp:qp + 3] += h * h * a_d
                    mujoco.mj_forward(self.model, self.data)
            Env = _DragAviary
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.env = Env(drone_model=DroneModel.CF2X, physics=getattr(Physics, engine), sim_freq=self.sim_freq,
                                      ctrl_freq=self.ctrl_freq, act_type=ActionType.RPM,
                                      initial_xyzs=np.array([[0.0, 0.0, 1.0]]))
                self.env.reset(seed=0)
        finally:
            BA.DRONE_PARAMS[DroneModel.CF2X] = saved
        e = self.env
        self.body_id = mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, "drone0")
        jid = mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_JOINT, "drone0_joint")
        self.qp, self.qv = e.model.jnt_qposadr[jid], e.model.jnt_dofadr[jid]
        if "no_fluid" in self.phys_mods:
            e.model.opt.density = 0.0
            e.model.opt.viscosity = 0.0
        if "yaw_mirror_fix" in self.phys_mods:
            e.KM = -abs(e.KM)
        if "mass" in self.phys_mods and mass is not None:
            e.model.body_mass[self.body_id] = float(mass)
            e.M = float(mass)
            e.GRAVITY = e.G * e.M
            e.MAX_RPM = np.sqrt((e.THRUST2WEIGHT_RATIO * e.GRAVITY) / (4 * e.KF))
        if "dyn_quat_fix" in self.phys_mods:
            import types
            e._integrateQ = types.MethodType(_integrate_q_wxyz, e)
        if vehicle is not None:
            if abs(float(e.G) - vehicle.g) > 1e-9:
                raise ValueError(f"MuJoCo G = {e.G} ≠ g của hồ sơ {vehicle.g}")
            self._params = vehicle.drone_params()
            self._params.rpm_max = float(e.MAX_RPM)
        else:
            self._params = cf2x_pybullet(mass=float(e.M), G_=float(e.G))
            self._params.rpm_max = float(e.MAX_RPM)
        self._params.yaw_sign = 1.0 if "yaw_mirror_fix" in self.phys_mods else -1.0

    def plant_readback(self) -> dict:
        e = self.env
        return dict(mass=float(e.model.body_mass[self.body_id]), J_diag=list(map(float, e.model.body_inertia[self.body_id])), env_M=float(e.M),
                    env_J_diag=np.diag(e.J).tolist(), KF=float(e.KF), KM=float(abs(e.KM)), KM_signed=float(e.KM), arm=float(e.L),
                    L_xy_from_arm=float(e.L / np.sqrt(2)), g=float(e.G), MAX_RPM=float(e.MAX_RPM), HOVER_RPM=float(e.HOVER_RPM),
                    fluid=dict(density=float(e.model.opt.density), viscosity=float(e.model.opt.viscosity)), sim_timestep=float(e.model.opt.timestep),
                    drag_c=list(self.vehicle.drag_c) if self.vehicle is not None and self.vehicle.drag_c else None, env_class=type(e).__name__)

    def default_phys_mods(self):
        return ("yaw_mirror_fix", "no_fluid") + (("dyn_quat_fix",) if self.engine == "DYN" else ())

    @property
    def params(self) -> DroneParams:
        return self._params

    def state(self) -> State:
        e = self.env
        w = e.rpy_rates[0] if self.engine == "DYN" else e.ang_v[0]  # DYN: qvel góc bị ghi ở hệ thế giới (lỗi repo)
        return State(np.asarray(e.pos[0], float).copy(), quat_wxyz_to_xyzw(e.quat[0]), np.asarray(e.vel[0], float).copy(),
                     np.asarray(w, float).copy(), None, self.t)

    def reset(self, s: State) -> State:
        e, m = self.env, self.mujoco
        m.mj_resetData(e.model, e.data)  # xóa data.time, warmstart, act/ctrl, mọi trạng thái ẩn; model (khối lượng, fluid) giữ nguyên
        e.step_counter = 0
        e.data.qpos[self.qp:self.qp + 3] = s.pos
        e.data.qpos[self.qp + 3:self.qp + 7] = quat_xyzw_to_wxyz(s.quat)
        e.data.qvel[self.qv:self.qv + 3] = s.vel
        e.data.qvel[self.qv + 3:self.qv + 6] = s.omega_b
        e.data.qacc[:] = 0
        m.mj_forward(e.model, e.data)
        e._updateAndStoreKinematicInformation()
        if hasattr(e, "rpy_rates"):
            e.rpy_rates[0] = np.asarray(s.omega_b, float)
        e.last_clipped_action = np.zeros((1, 4))
        self.t, self.n_ctrl_steps = 0.0, 0
        return self.state()

    def native_clock(self) -> dict:
        """Đồng hồ/bộ đếm GỐC của simulator (không phải self.t của adapter)."""
        e = self.env
        counter_t = float(e.step_counter / e.SIM_FREQ)
        if self.engine == "DYN":
            # DYN tự tích phân trong Python, không gọi mj_step → data.time đứng yên; đồng hồ gốc là step_counter
            return dict(time_s=counter_t, clock_source="step_counter/SIM_FREQ", step_counter=int(e.step_counter), counter_time_s=counter_t,
                        mj_data_time_s=float(e.data.time))
        return dict(time_s=float(e.data.time), clock_source="data.time", step_counter=int(e.step_counter), counter_time_s=counter_t,
                    mj_data_time_s=float(e.data.time))

    def step_rotor(self, u_rpm) -> State:
        u = np.clip(np.asarray(u_rpm, float), 0.0, self.env.MAX_RPM)
        u_mj = np.empty(4)
        u_mj[PERM] = u
        self.env.step(u_mj.reshape(1, 4))
        self.t += self.dt
        self.n_ctrl_steps += 1
        return self.state()

    def close(self):
        with contextlib.suppress(Exception):
            self.env.close()
