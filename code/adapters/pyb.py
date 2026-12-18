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


URDF_TEMPLATE = """<?xml version="1.0" ?>
<robot name="{name}">
  <!-- Sinh tự động từ hồ sơ xe {name} (xsim_core.vehicle). Thứ tự phần tử của base_link (inertial, visual, collision) phải giữ vì BaseAviary._parseURDFParameters đọc theo chỉ số. -->
  <properties arm="{arm:.10g}" kf="{kf:.10g}" km="{km:.10g}" thrust2weight="{t2w:.10g}" max_speed_kmh="30" gnd_eff_coeff="11.36859" prop_radius="2.31348e-2" drag_coeff_xy="9.1785e-7" drag_coeff_z="10.311e-7" dw_coeff_1="2267.18" dw_coeff_2=".16" dw_coeff_3="-.11" />
  <link name="base_link">
    <inertial><origin rpy="0 0 0" xyz="0 0 0"/><mass value="{m:.10g}"/>
      <inertia ixx="{ixx:.10g}" ixy="0.0" ixz="0.0" iyy="{iyy:.10g}" iyz="0.0" izz="{izz:.10g}"/></inertial>
    <visual><origin rpy="0 0 0" xyz="0 0 0"/><geometry><cylinder radius=".05" length=".01"/></geometry></visual>
    <collision><origin rpy="0 0 0" xyz="0 0 0"/><geometry><cylinder radius=".06" length=".025"/></geometry></collision>
  </link>
{props}
  <link name="center_of_mass_link"><inertial><origin rpy="0 0 0" xyz="0 0 0"/><mass value="0"/><inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial></link>
  <joint name="center_of_mass_joint" type="fixed"><parent link="base_link"/><child link="center_of_mass_link"/></joint>
</robot>
"""
PROP_XY = [(1, -1), (-1, -1), (-1, 1), (1, 1)]  # thứ tự motor chuẩn = thứ tự link prop0..3 của cf2x.urdf


def vehicle_urdf(vehicle) -> str:
    """URDF cho PyBullet từ hồ sơ xe: khối lượng, J, vị trí 4 motor (±L_xy), kF/kM theo RPM², T/W sao cho MAX_RPM = rpm_max."""
    L = vehicle.L_xy
    props = "\n".join(
        f'  <link name="prop{i}_link"><inertial><origin rpy="0 0 0" xyz="{sx * L:.10g} {sy * L:.10g} 0"/><mass value="0"/>'
        f'<inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial></link>\n'
        f'  <joint name="prop{i}_joint" type="fixed"><parent link="base_link"/><child link="prop{i}_link"/></joint>'
        for i, (sx, sy) in enumerate(PROP_XY))
    J = vehicle.J_diag
    return URDF_TEMPLATE.format(name=vehicle.vehicle_id, arm=vehicle.arm_radius, kf=vehicle.kF_rpm, km=vehicle.kM_rpm,
                                t2w=vehicle.thrust2weight_at_rpm_max, m=vehicle.mass, ixx=J[0], iyy=J[1], izz=J[2], props=props)


class PybAdapter(Adapter):
    name = "pyb"

    def __init__(self, config="conv", engine="PYB", phys_mods=None, mass=None, sim_freq=None, vehicle=None):
        if vehicle is not None:
            if mass is not None:
                raise ValueError("vehicle đã có khối lượng; không dùng thêm mass=")
            config = "phys"  # hồ sơ xe là thay plant → luôn ở cấu hình phys
        super().__init__(config, phys_mods, mass, engine, sim_freq, vehicle=vehicle)
        p, CtrlAviary, DroneModel, Physics = _import()
        self.p = p
        Env = CtrlAviary
        if vehicle is not None:
            import tempfile
            self._urdf_dir = tempfile.mkdtemp(prefix="xsim_urdf_")
            urdf_path = os.path.join(self._urdf_dir, f"{vehicle.vehicle_id}_{vehicle.variant}.urdf")
            with open(urdf_path, "w") as f:
                f.write(vehicle_urdf(vehicle))
            self.urdf_path = urdf_path

            veh = vehicle

            class _VehicleAviary(CtrlAviary):  # BaseAviary đặt self.URDF = "cf2x.urdf"; property bỏ qua phép gán đó
                @property
                def URDF(self):
                    return urdf_path

                @URDF.setter
                def URDF(self, _):
                    pass

                # ---- drag hiệu dụng (chỉ khi veh.drag_c), áp MỖI bước vật lý con, cùng công thức với MuJoCo/Crazyflow ----
                def _physics(self, rpm, nth_drone):
                    super()._physics(rpm, nth_drone)
                    if veh.drag_c:
                        bid = self.DRONE_IDS[nth_drone]
                        _, q = p.getBasePositionAndOrientation(bid, physicsClientId=self.CLIENT)
                        v, _ = p.getBaseVelocity(bid, physicsClientId=self.CLIENT)
                        R = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
                        F_b = veh.drag_force_body(R.T @ np.asarray(v))
                        p.applyExternalForce(bid, -1, forceObj=F_b.tolist(), posObj=[0, 0, 0], flags=p.LINK_FRAME, physicsClientId=self.CLIENT)

                def _dynamics(self, rpm, nth_drone):
                    # DYN của repo: v' = v + h·a, x' = x + h·v' (Euler). Thêm drag tính ở trạng thái đầu bước con:
                    # v' += h·a_d, x' += h²·a_d — tương đương cộng a_d vào a trong cùng sơ đồ.
                    vel0 = self.vel[nth_drone, :].copy(); q0 = self.quat[nth_drone, :].copy()
                    super()._dynamics(rpm, nth_drone)
                    if veh.drag_c:
                        bid = self.DRONE_IDS[nth_drone]; h = self.PYB_TIMESTEP
                        R0 = np.array(p.getMatrixFromQuaternion(q0)).reshape(3, 3)
                        a_d = veh.drag_force_world(R0, vel0) / veh.mass
                        pos, q = p.getBasePositionAndOrientation(bid, physicsClientId=self.CLIENT)
                        v, w = p.getBaseVelocity(bid, physicsClientId=self.CLIENT)
                        p.resetBasePositionAndOrientation(bid, (np.asarray(pos) + h * h * a_d).tolist(), q, physicsClientId=self.CLIENT)
                        p.resetBaseVelocity(bid, (np.asarray(v) + h * a_d).tolist(), w, physicsClientId=self.CLIENT)
            Env = _VehicleAviary
        with contextlib.redirect_stdout(io.StringIO()):
            self.env = Env(drone_model=DroneModel.CF2X, physics=getattr(Physics, engine),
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
        if vehicle is not None:
            self._params = vehicle.drone_params()
            self._params.rpm_max = float(e.MAX_RPM)
            self._params.g = float(e.G)
        else:
            self._params = cf2x_pybullet(mass=e.M, G_=e.G)
            self._params.rpm_max = float(e.MAX_RPM)

    def plant_readback(self) -> dict:
        """Tham số plant đọc ngược từ simulator (không từ hồ sơ)."""
        e, p = self.env, self.p
        info = p.getDynamicsInfo(e.DRONE_IDS[0], -1, physicsClientId=e.CLIENT)
        props = []
        for i in range(4):
            ls = p.getLinkState(e.DRONE_IDS[0], i, physicsClientId=e.CLIENT)
            bpos, born = p.getBasePositionAndOrientation(e.DRONE_IDS[0], physicsClientId=e.CLIENT)
            R = np.array(p.getMatrixFromQuaternion(born)).reshape(3, 3)
            props.append((R.T @ (np.asarray(ls[0]) - np.asarray(bpos))).tolist())
        return dict(drag_c=list(self.vehicle.drag_c) if self.vehicle is not None and self.vehicle.drag_c else None, env_class=type(self.env).__name__, mass=float(info[0]), J_diag=list(map(float, info[2])), env_M=float(e.M), env_J_diag=np.diag(e.J).tolist(), KF=float(e.KF), KM=float(e.KM),
                    arm=float(e.L), L_xy_from_props=float(np.mean(np.abs(np.asarray(props)[:, :2]))), prop_xy=props, g=float(e.G), MAX_RPM=float(e.MAX_RPM),
                    HOVER_RPM=float(np.sqrt(e.GRAVITY / (4 * e.KF))))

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
        e.step_counter = 0
        self.t, self.n_ctrl_steps = 0.0, 0
        return self.state()

    def native_clock(self) -> dict:
        """PyBullet không giữ thời gian sim; đồng hồ gốc = step_counter của BaseAviary."""
        e = self.env
        return dict(time_s=float(e.step_counter * e.PYB_TIMESTEP), clock_source="step_counter*PYB_TIMESTEP", step_counter=int(e.step_counter), counter_time_s=float(e.step_counter * e.PYB_TIMESTEP))

    def step_rotor(self, u_rpm) -> State:
        u = np.clip(np.asarray(u_rpm, float), 0.0, self.env.MAX_RPM).reshape(1, 4)
        self.env.step(u)
        self.t += self.dt
        self.n_ctrl_steps += 1
        return self.state()

    def close(self):
        with contextlib.suppress(Exception):
            self.env.close()
