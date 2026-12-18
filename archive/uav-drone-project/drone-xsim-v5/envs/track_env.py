"""Env tracking (pilot) cho xe B trên mọi simulator: cùng hồ sơ xe, cùng đường lệnh, cùng quỹ đạo, cùng reward.

Plant: adapter ở chế độ hồ sơ xe (`vehicle=`), mặc định cấu hình pilot đã chốt 25/11:
  `nominal_idsia` + drag hiệu dụng chung (`drag=True`) + quán tính rotor = 0. `drag=False` = đối chứng không drag.
Tần số: policy 100 Hz (= lưới của mô hình lệnh → RPM); adapter 500 Hz; vật lý 1 kHz. Mỗi bước policy = 5 bước adapter, RPM giữ bậc thang.
Hành động a ∈ [−1, 1]⁴ (thứ tự motor chuẩn m1..m4) → lệnh motor c = 0,575 + 0,415·a ∈ [0,16; 0,99] (đúng miền hợp lệ của mô hình lệnh), rồi:
  (miền lệnh này cho RPM 8 000–23 400 → T/W thực tế tối đa ≈ 1,97 khi mọi motor ở 0,99 (từng motor 1,92–2,02 lần lực hover),
   tối thiểu ≈ 0,24 — thấp hơn T/W 2,31 tính từ trần bảo vệ 25 000 RPM của plant; trần plant không bao giờ chạm qua đường lệnh)
  "cmd"        : CmdToRPM của hồ sơ (gain/offset từng motor, trễ 1 mẫu, lọc bậc 1 τ 30 ms) — đường lệnh thật (mặc định).
  "cmd_static" : cùng gain/offset nhưng không trễ, không lọc — ablation để tách ảnh hưởng động học motor.
Quan sát (25, float32): [p − p_ref, v − v_ref, a_ref, vec(R) (9), ω_thân, a_{t−1}].
Reward (chốt trước pilot, như env hover cũ, không tune theo simulator):
  r = exp(−‖e_p‖/0,3) + 0,1·(R e3)·e3 − 0,005‖ω‖² − 0,05‖a_t − a_{t−1}‖²; rơi → r = −10 và kết thúc.
Rơi: z < 0,05 m, nghiêng > 80°, ‖e_p‖ > 1,0 m. Episode 10 s (1000 bước).
Khởi tạo: tại ref(0) ± 5 cm, vận tốc ref ± 0,05 m/s, roll/pitch/yaw ± 5°, ω = 0, rotor và bộ lọc lệnh ở trạng thái hover.
Quỹ đạo: `ref="random"` (train; seed mỗi tập rút từ np_random) hoặc tên cố định trong xsim_core.reference.EVAL_NAMES.
Env không đọc dữ liệu bay nào (không chạm split test).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from adapters import make_adapter
from xsim_core.actuator import RADS2RPM, CmdToRPM
from xsim_core.conventions import State, quat_from_euler, rotmat
from xsim_core.reference import EVAL_NAMES, make_reference
from xsim_core.vehicle import load_vehicle

C_MID, C_HALF = 0.575, 0.415
REWARD = dict(sigma_p=0.3, w_up=0.1, w_omega=0.005, w_da=0.05, crash=10.0)
CRASH = dict(z_min=0.05, tilt_deg=80.0, err_max=1.0)
INIT = dict(pos=0.05, vel=0.05, ang_deg=5.0)
OBS_DIM = 25


def cmd_to_action(c):
    return (np.asarray(c, float) - C_MID) / C_HALF


def action_to_cmd(a):
    return C_MID + C_HALF * np.clip(np.asarray(a, float), -1.0, 1.0)


class TrackEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim="pyb", engine=None, variant="nominal_idsia", drag=True, action="cmd", ref="random",
                 episode_s=10.0, vehicle_id="cf21b_idsia_v0", adapter=None):
        super().__init__()
        assert action in ("cmd", "cmd_static"), action
        assert ref == "random" or ref in EVAL_NAMES, ref
        self.vehicle = load_vehicle(vehicle_id, variant, drag=drag)
        self.adapter = adapter or make_adapter(sim, "phys", engine, vehicle=self.vehicle)
        assert self.adapter.vehicle is self.vehicle or adapter is not None
        self.sim, self.action_type, self.ref_name = sim, action, ref
        self.policy_freq = 100
        assert self.adapter.ctrl_freq % self.policy_freq == 0
        self.n_sub = self.adapter.ctrl_freq // self.policy_freq
        self.dt = 1.0 / self.policy_freq
        self.episode_s = float(episode_s)
        self.max_steps = int(round(self.episode_s * self.policy_freq))
        self.act = CmdToRPM(vehicle_id, ctrl_dt=self.adapter.dt)
        assert abs(self.act.dt - self.dt) < 1e-12, "mô hình lệnh định nghĩa trên lưới 10 ms = bước policy"
        w_h = self.vehicle.hover_rpm / RADS2RPM
        self.c_hover = (w_h - self.act.offset) / self.act.gain  # lệnh hover từng motor (đảo tĩnh)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.ref = None
        self.s = None
        self.k = 0
        self.a_prev = np.zeros(4)

    # ------------------------------------------------------------------ đường lệnh
    def cmd_to_rpm(self, c):
        if self.action_type == "cmd":
            return self.act.step(c)
        return (self.act.gain * np.asarray(c, float) + self.act.offset) * RADS2RPM

    def rpm_to_action(self, rpm):
        """Đảo TĨNH (gain/offset), dùng cho controller baseline đi qua cùng đường lệnh."""
        c = (np.asarray(rpm, float) / RADS2RPM - self.act.offset) / self.act.gain
        return np.clip(cmd_to_action(c), -1.0, 1.0)

    # ------------------------------------------------------------------
    @property
    def t(self):
        return self.k * self.dt

    def _ref_now(self):
        return self.ref(self.t)

    def _obs(self):
        p_r, v_r, a_r = self._ref_now()
        s = self.s
        return np.concatenate([s.pos - p_r, s.vel - v_r, a_r, rotmat(s.quat).reshape(-1), s.omega_b, self.a_prev]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opt = options or {}
        name = opt.get("ref", self.ref_name)
        ref_seed = opt.get("ref_seed")
        if ref_seed is None:
            ref_seed = int(self.np_random.integers(0, 10_000)) if name == "random" else 0  # train < 10 000; random_eval dùng 10 000+
        self.ref = make_reference(name, ref_seed)
        rng = self.np_random
        p0, v0, _ = self.ref(0.0)
        if opt.get("exact_start"):
            s0 = State(p0, quat_from_euler([0, 0, 0]), v0, np.zeros(3), np.full(4, self.vehicle.hover_rpm))
        else:
            s0 = State(p0 + rng.uniform(-INIT["pos"], INIT["pos"], 3), quat_from_euler(np.radians(rng.uniform(-INIT["ang_deg"], INIT["ang_deg"], 3))),
                       v0 + rng.uniform(-INIT["vel"], INIT["vel"], 3), np.zeros(3), np.full(4, self.vehicle.hover_rpm))
        self.s = self.adapter.reset(s0)
        self.act.reset(self.c_hover)
        self.k = 0
        self.a_prev = cmd_to_action(self.c_hover)
        return self._obs(), dict(ref=self.ref.name, ref_seed=int(ref_seed))

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        rpm = self.cmd_to_rpm(action_to_cmd(a))
        self.s = self.adapter.step_rotor_n(rpm, self.n_sub)
        self.k += 1
        s = self.s
        p_r, _, _ = self._ref_now()
        e = s.pos - p_r
        en = float(np.linalg.norm(e))
        up = float(rotmat(s.quat)[2, 2])
        crash = bool(s.pos[2] < CRASH["z_min"] or up < np.cos(np.radians(CRASH["tilt_deg"])) or en > CRASH["err_max"] or not np.all(np.isfinite(s.vec())))
        da = a - self.a_prev
        if crash:
            r = -REWARD["crash"]
        else:
            r = (np.exp(-en / REWARD["sigma_p"]) + REWARD["w_up"] * up - REWARD["w_omega"] * float(s.omega_b @ s.omega_b)
                 - REWARD["w_da"] * float(da @ da))
        self.a_prev = a
        trunc = self.k >= self.max_steps and not crash
        return self._obs(), float(r), crash, bool(trunc), dict(err_p=en, crash=crash, t=self.t, rpm=rpm)

    def close(self):
        self.adapter.close()

    def describe(self) -> dict:
        return dict(env="TrackEnv", sim=self.sim, action=self.action_type, ref=self.ref_name, policy_freq=self.policy_freq, n_sub=self.n_sub,
                    episode_s=self.episode_s, reward=REWARD, crash=CRASH, init=INIT, cmd_map=dict(mid=C_MID, half=C_HALF),
                    c_hover=self.c_hover.tolist(), plant=self.adapter.describe(), plant_mode=self.vehicle.plant_mode)
