"""Mellinger controller — bản numpy port từ Crazyflow (learnsyslab/crazyflow @aa54a0e, MIT License,
`crazyflow/control/mellinger/control.py`), vốn tái hiện firmware Crazyflie.

Giữ nguyên công thức và đơn vị PWM của firmware để parity < 1e-6 với bản JAX (test G1-5).
Khác biệt duy nhất: chỉ xử lý một drone (mảng 1-D), không batch.

Pipeline: state2attitude (100 Hz) → attitude2force_torque (500 Hz) → force_torque2rotor_vel.
body_rate2force_torque dùng cho action CTBR (A2) với kR = ki_m = 0.
Mixer cuối (force_torque2rotor_vel) nhận DroneParams của simulator → controller dùng chung,
chỉ phần đảo đường cong lực đẩy là theo plant (thông tin hiệu chuẩn, xem src-calib/tgt-calib).
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

import numpy as np

from ..params import DroneParams

# Mục [cf2x_L250] trong params.toml của Crazyflow @aa54a0e (dùng khi không có repo).
_CF2X_L250 = {
    "core": dict(mass=0.029, mass_thrust=132000.0, pwm_min=7000.0, pwm_max=65535.0,
                 thrust_min=0.012817578393224994, thrust_max=0.12,
                 torque_pwm_max=[32000.0, 32000.0, 32000.0], L=0.03253,
                 rpm2thrust=[0.0, -5.382196214637237e-7, 2.4582929831265485e-10],
                 thrust2torque=0.007350862856566459,
                 mixing_matrix=[[-1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]],
                 gravity_vec=[0.0, 0.0, -9.81]),
    "state2attitude": dict(kp=[0.4, 0.4, 1.25], kd=[0.2, 0.2, 0.4], ki=[0.05, 0.05, 0.05], int_err_max=[2.0, 2.0, 0.4]),
    "attitude2force_torque": dict(kR=[70000.0, 70000.0, 60000.0], kw=[20000.0, 20000.0, 12000.0],
                                  ki_m=[0.0, 0.0, 500.0], kd_omega=[200.0, 200.0, 0.0], int_err_max=[1.0, 1.0, 1500.0]),
    "body_rate2force_torque": dict(kR=[70000.0, 70000.0, 60000.0], kw=[20000.0, 20000.0, 12000.0],
                                   ki_m=[0.0, 0.0, 500.0], kd_omega=[200.0, 200.0, 0.0], int_err_max=[1.0, 1.0, 1500.0]),
}


# Mục [cf21B_500] (Crazyflie 2.1 Brushless) trong cùng file @aa54a0e — cùng dòng xe với hồ sơ B (IDSIA cf21B).
# Gain firmware giống cf2x_L250; khác ở core: L = 0,035355 (= L_xy hồ sơ), thrust_max 0,2 N/motor, mass 0,0393
# (file ghi chú "controller is using the wrong mass by default" → Mellinger dùng mass của hồ sơ, không dùng số này).
_CF21B_500 = {
    "core": dict(mass=0.0393, mass_thrust=132000.0, pwm_min=7000.0, pwm_max=65535.0,
                 thrust_min=0.02136263065537499, thrust_max=0.2,
                 torque_pwm_max=[32000.0, 32000.0, 32000.0], L=0.035355,
                 rpm2thrust=[0.0, -3.133427287299859e-7, 4.407354891648379e-10],
                 thrust2torque=0.00593893393599368,
                 mixing_matrix=[[-1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]],
                 gravity_vec=[0.0, 0.0, -9.81]),
    "state2attitude": dict(kp=[0.4, 0.4, 1.25], kd=[0.2, 0.2, 0.4], ki=[0.05, 0.05, 0.05], int_err_max=[2.0, 2.0, 0.4]),
    "attitude2force_torque": dict(kR=[70000.0, 70000.0, 60000.0], kw=[20000.0, 20000.0, 12000.0],
                                  ki_m=[0.0, 0.0, 500.0], kd_omega=[200.0, 200.0, 0.0], int_err_max=[1.0, 1.0, 1500.0]),
    "body_rate2force_torque": dict(kR=[70000.0, 70000.0, 60000.0], kw=[20000.0, 20000.0, 12000.0],
                                   ki_m=[0.0, 0.0, 500.0], kd_omega=[200.0, 200.0, 0.0], int_err_max=[1.0, 1.0, 1500.0]),
}
_EMBEDDED = {"cf2x_L250": _CF2X_L250, "cf21B_500": _CF21B_500}


def load_gains(drone="cf2x_L250", repo=None) -> dict:
    repo = repo or os.environ.get("CRAZYFLOW_REPO")
    if repo and (Path(repo) / "crazyflow/control/mellinger/params.toml").exists():
        d = tomllib.load(open(Path(repo) / "crazyflow/control/mellinger/params.toml", "rb"))[drone]
    else:
        assert drone in _EMBEDDED, f"chỉ nhúng sẵn {list(_EMBEDDED)}"
        d = _EMBEDDED[drone]
    return {k: {kk: np.asarray(vv, dtype=float) for kk, vv in v.items()} for k, v in d.items()}


# --- phép quay numpy thuần (nhanh hơn scipy ~10×; parity với scipy được kiểm ở tests/parity.py) ---
from ..conventions import rotmat as _quat2mat


def _euler2mat(rpy):
    """Euler 'xyz' ngoại (= scipy from_euler('xyz')): R = Rz(y) Ry(p) Rx(r)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _mat2euler(M):
    return np.array([np.arctan2(M[2, 1], M[2, 2]), -np.arcsin(np.clip(M[2, 0], -1.0, 1.0)), np.arctan2(M[1, 0], M[0, 0])])


def _yaw(q_xyzw):
    M = _quat2mat(q_xyzw)
    return np.arctan2(M[1, 0], M[0, 0])


def pwm2force(pwm, thrust_max, pwm_max):
    return pwm / pwm_max * thrust_max


def force2pwm(thrust, thrust_max, pwm_max):
    return thrust / thrust_max * pwm_max


def state2attitude(pos, quat, vel, cmd, pos_err_i, ctrl_freq, *, mass, kp, kd, ki, gravity_vec,
                   mass_thrust, int_err_max, thrust_max, pwm_max):
    dt = 1 / ctrl_freq
    pos_err = cmd[0:3] - pos
    vel_err = cmd[3:6] - vel
    pos_err_i = np.zeros(3) if pos_err_i is None else pos_err_i
    pos_err_i = np.clip(pos_err_i + pos_err * dt, -int_err_max, int_err_max)
    target_thrust = mass * (cmd[6:9] - gravity_vec) + kp * pos_err + kd * vel_err + ki * pos_err_i
    desired_yaw = _yaw(cmd[9:13])
    z_axis = _quat2mat(quat)[:, 2]
    current_thrust = float(target_thrust @ z_axis)
    z_des = target_thrust / np.linalg.norm(target_thrust)
    x_c = np.array([np.cos(desired_yaw), np.sin(desired_yaw), 0.0])
    y_des = np.cross(z_des, x_c)
    y_des /= np.linalg.norm(y_des)
    x_des = np.cross(y_des, z_des)
    rpy = _mat2euler(np.stack((x_des, y_des, z_des), axis=-1))
    thrust = pwm2force(mass_thrust * current_thrust, thrust_max * 4, pwm_max)
    pos_err_i = pos_err_i if current_thrust > 0 else np.zeros(3)
    return np.concatenate([rpy, [thrust]]), pos_err_i


def _attitude2force_torque(quat, ang_vel, rpy_des, ang_vel_des, force_des, prev_ang_vel, prev_ang_vel_des,
                           rot_err_i, ctrl_freq, *, kR, kw, ki_m, kd_omega, int_err_max, torque_pwm_max,
                           thrust_max, pwm_max, L, thrust2torque, mixing_matrix):
    dt = 1 / ctrl_freq
    R_delta = _euler2mat(rpy_des).T @ _quat2mat(quat)
    eRM = R_delta - R_delta.T
    eR = np.array([eRM[2, 1], eRM[0, 2], eRM[1, 0]])
    ew = ang_vel_des - ang_vel
    prev_ang_vel = np.zeros(3) if prev_ang_vel is None else prev_ang_vel
    d_err = ((ang_vel_des - prev_ang_vel_des) - (ang_vel - prev_ang_vel)) / dt
    d_err[2] = 0.0
    rot_err_i = np.zeros(3) if rot_err_i is None else rot_err_i
    rot_err_i = np.clip(rot_err_i - eR * dt, -int_err_max, int_err_max)
    torque_pwm = -kR * eR + kw * ew + ki_m * rot_err_i + kd_omega * d_err
    torque_pwm = np.clip(torque_pwm, -torque_pwm_max, torque_pwm_max)
    if not force_des > 0:
        torque_pwm, rot_err_i = np.zeros(3), np.zeros(3)
    force_pwm = force2pwm(force_des / 4, thrust_max, pwm_max)
    t = np.concatenate([torque_pwm[:2] / 2, torque_pwm[2:]])
    pwms = force_pwm + t @ mixing_matrix
    motor_forces = pwm2force(pwms, thrust_max, pwm_max)
    torque = (mixing_matrix @ motor_forces) * np.array([L, L, thrust2torque])
    return np.array([motor_forces.sum()]), torque, rot_err_i


def attitude2force_torque(quat, ang_vel, cmd, prev_ang_vel, rot_err_i, ctrl_freq, **g):
    z = np.zeros(3)
    return _attitude2force_torque(quat, ang_vel, cmd[:3], z, cmd[3], prev_ang_vel, z, rot_err_i, ctrl_freq, **g)


def body_rate2force_torque(quat, ang_vel, cmd, prev_ang_vel, prev_cmd, rot_err_i, ctrl_freq, **g):
    yaw = _yaw(quat)
    rpy_des = np.array([0.0, 0.0, yaw])
    prev_des = cmd[:3] if prev_cmd is None else prev_cmd[:3]
    return _attitude2force_torque(quat, ang_vel, rpy_des, cmd[:3], cmd[3], prev_ang_vel, prev_des, rot_err_i,
                                  ctrl_freq, **g)


def force_torque2rotor_vel(force, torque, *, thrust_min, thrust_max, L, rpm2thrust, thrust2torque, mixing_matrix):
    tf = (torque * np.array([1 / L, 1 / L, 1 / thrust2torque])) @ mixing_matrix
    f = (tf + force) / 4
    f = np.where(f < thrust_min, 0.0, f)
    f = np.clip(f - max(f.max() - thrust_max, 0.0), 0.0, None)
    c, b, a = rpm2thrust
    return (-b + np.sqrt(b ** 2 - 4 * a * (c - f))) / (2 * a)


def _pick(d: dict, keys):
    return {k: d[k] for k in keys}


_S2A = ["mass", "kp", "kd", "ki", "gravity_vec", "mass_thrust", "int_err_max", "thrust_max", "pwm_max"]
_A2FT = ["kR", "kw", "ki_m", "kd_omega", "int_err_max", "torque_pwm_max", "thrust_max", "pwm_max", "L",
         "thrust2torque", "mixing_matrix"]


class Mellinger:
    """Controller dùng chung, có trạng thái (tích phân, ω trước).

    `plant`: DroneParams dùng cho mixer (đảo đường cong lực đẩy, L, k_M/k_F, trần lực).
    `mass`: khối lượng controller dùng (None = plant.mass). Firmware Crazyflow mặc định 0.029 cho cf2x_L250.
    Gain giữ nguyên giá trị firmware cho mọi simulator (chủ ý, xem blueprint M2).
    """

    def __init__(self, plant: DroneParams, mass: float | None = None, gains: dict | None = None,
                 state_freq=100, att_freq=500, rate_mode=False):
        g = gains or load_gains()
        core = dict(g["core"])
        core["mass"] = float(plant.mass if mass is None else mass)
        self.s2a = {**_pick(core, ["mass", "gravity_vec", "mass_thrust", "thrust_max", "pwm_max"]), **g["state2attitude"]}
        sec = g["body_rate2force_torque" if rate_mode else "attitude2force_torque"]
        self.a2ft = {**_pick(core, ["torque_pwm_max", "thrust_max", "pwm_max", "L", "thrust2torque", "mixing_matrix"]), **sec}
        if rate_mode:  # bám ω thuần (blueprint M2b): bỏ các số hạng giữ thăng bằng
            self.a2ft = {**self.a2ft, "kR": np.zeros(3), "ki_m": np.zeros(3)}
        # thrust_min (motor tắt dưới ngưỡng) là đặc tính firmware/motor thật của Crazyflie → chỉ áp cho cf2x_L250.
        self.mix = dict(thrust_min=float(core["thrust_min"]) if plant.name == "cf2x_L250" else 0.0,
                        thrust_max=float(plant.thrust_max),
                        L=float(plant.L_xy), rpm2thrust=np.asarray(plant.rpm2thrust, float),
                        thrust2torque=float(plant.thrust2torque),
                        # dấu yaw theo khung đang bay (MuJoCo conv là ảnh gương); hàng roll/pitch giữ nguyên
                        mixing_matrix=np.asarray(core["mixing_matrix"]) * np.array([[1.0], [1.0], [getattr(plant, "yaw_sign", 1.0)]]))
        self.state_freq, self.att_freq, self.rate_mode = state_freq, att_freq, rate_mode
        self.reset()

    def reset(self):
        self.pos_err_i = None
        self.rot_err_i = None
        self.prev_ang_vel = None
        self.prev_cmd = None
        self.att_cmd = None
        self.k = 0

    def state_cmd(self, s, cmd16):
        """Gọi ở state_freq: cmd16 = [x y z vx vy vz ax ay az qx qy qz qw wx wy wz] → lệnh attitude [r p y T]."""
        self.att_cmd, self.pos_err_i = state2attitude(s.pos, s.quat, s.vel, np.asarray(cmd16, float), self.pos_err_i,
                                                      self.state_freq, **self.s2a)
        return self.att_cmd

    def att_to_rpm(self, s, att_cmd=None):
        """Gọi ở att_freq."""
        cmd = self.att_cmd if att_cmd is None else np.asarray(att_cmd, float)
        f, tau, self.rot_err_i = attitude2force_torque(s.quat, s.omega_b, cmd, self.prev_ang_vel, self.rot_err_i,
                                                       self.att_freq, **self.a2ft)
        self.prev_ang_vel = s.omega_b.copy()
        return force_torque2rotor_vel(f, tau, **self.mix)

    def rate_to_rpm(self, s, rate_cmd):
        """rate_cmd = [wx wy wz T(N)] — action CTBR. Gọi ở att_freq."""
        rate_cmd = np.asarray(rate_cmd, float)
        f, tau, self.rot_err_i = body_rate2force_torque(s.quat, s.omega_b, rate_cmd, self.prev_ang_vel, self.prev_cmd,
                                                        self.rot_err_i, self.att_freq, **self.a2ft)
        self.prev_ang_vel, self.prev_cmd = s.omega_b.copy(), rate_cmd.copy()
        return force_torque2rotor_vel(f, tau, **self.mix)
