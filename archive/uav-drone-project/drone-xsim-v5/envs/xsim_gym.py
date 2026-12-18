"""Gymnasium env chung cho mọi adapter (blueprint M3/M4).

- Policy 100 Hz; mỗi bước policy = 5 bước adapter (500 Hz) = 10 bước vật lý (1000 Hz).
- Observation (22): [p − p_ref (3), v (3), vec(R) (9), ω_B (3), a_{t−1} (4)]. Task hover: p_ref = (0, 0, 1).
- Action ∈ [−1, 1]⁴:
    A1 "rpm" : u = u_hover_calib · (1 + α·a), α = 0.2 (trần của cấu hình hẹp nhất: cf2x_L250 u_max/u_hover = 1.21).
    A2 "ctbr": f = m_calib·g·(1 + β·a0), β = 0.4; ω_cmd = ω_max·a[1:4], ω_max = (6, 6, 3) rad/s;
               rate controller P dùng chung (xsim_core/controllers/rate.py, K_ω = (8, 8, 4)) chạy 500 Hz.
- `calib`: DroneParams cho u_hover / m / đường cong lực đẩy của mixer. None = của chính simulator (khi train).
  Dấu yaw của mixer (chiều quay motor) luôn lấy từ plant đang bay: đó là cấu hình khung, không phải hiệu chuẩn.
  Đánh giá chéo: src-calib (mặc định của bài) = truyền params của simulator NGUỒN; tgt-calib = None.
- Reward (chốt trước pilot, không tune theo simulator):
    r = exp(−‖e_p‖/σ_p) + w_up·(R e3)·e3 − w_ω‖ω_B‖² − w_Δ‖a_t − a_{t−1}‖²,  crash → r = −c và kết thúc.
- Crash: z < 0.05 m, nghiêng > 80°, ‖e_p‖ > 2 m. Episode 10 s (1000 bước).
- Điều kiện đầu: vị trí (0,0,1) ± 0.5 m (z ≥ 0.5), vận tốc ± 0.2 m/s, roll/pitch/yaw ± 10°, ω = 0,
  rotor ở tốc độ hover của plant (Crazyflow có trạng thái rotor; nb05: spin-up từ 0 làm hụt 320 mm).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from adapters import make_adapter
from xsim_core.controllers.rate import RateP
from xsim_core.conventions import State, quat_from_euler, rotmat
from xsim_core.params import DroneParams

REWARD = dict(sigma_p=0.3, w_up=0.1, w_omega=0.005, w_da=0.05, crash=10.0)
ACTION = dict(alpha=0.2, beta=0.4, omega_max=(6.0, 6.0, 3.0))
INIT = dict(pos=0.5, vel=0.2, ang_deg=10.0, z_min=0.5)


class XSimEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim="pyb", config="conv", engine=None, action="rpm", task="hover", calib: DroneParams | None = None,
                 policy_freq=100, episode_s=10.0, adapter=None, adapter_kw=None):
        super().__init__()
        assert action in ("rpm", "ctbr") and task == "hover"
        self.adapter = adapter or make_adapter(sim, config, engine, **(adapter_kw or {}))
        self.sim, self.action_type, self.task = sim, action, task
        self.calib = calib or self.adapter.params
        assert self.adapter.ctrl_freq % policy_freq == 0, "ctrl_freq phải chia hết cho policy_freq"
        self.n_sub = self.adapter.ctrl_freq // policy_freq
        self.policy_freq, self.episode_s = int(policy_freq), float(episode_s)
        self.dt = 1.0 / self.policy_freq                      # F01: evaluator đọc dt thật từ đây
        self.max_steps = int(round(episode_s * policy_freq))
        self.p_ref = np.array([0.0, 0.0, 1.0])
        self.observation_space = spaces.Box(-np.inf, np.inf, (22,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.rate_ctrl = RateP(self.calib, yaw_sign=self.adapter.params.yaw_sign) if action == "ctbr" else None
        self.u_hover = self.calib.hover_rpm
        self.a_prev = np.zeros(4)
        self.s = None
        self.k = 0

    # ------------------------------------------------------------------
    def _obs(self):
        s = self.s
        return np.concatenate([s.pos - self.p_ref, s.vel, rotmat(s.quat).reshape(-1), s.omega_b, self.a_prev]).astype(np.float32)

    def sample_init(self, rng) -> State:
        p = self.p_ref + rng.uniform(-INIT["pos"], INIT["pos"], 3)
        p[2] = max(p[2], INIT["z_min"])
        rpy = np.radians(rng.uniform(-INIT["ang_deg"], INIT["ang_deg"], 3))
        rotor = self.adapter.params.hover_rpm if self.sim == "cf" else None
        return State(p, quat_from_euler(rpy), rng.uniform(-INIT["vel"], INIT["vel"], 3), np.zeros(3),
                     None if rotor is None else np.full(4, rotor))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s0 = (options or {}).get("state") or self.sample_init(self.np_random)
        self.s = self.adapter.reset(s0)
        self.a_prev = np.zeros(4)
        self.k = 0
        if self.rate_ctrl is not None:
            self.rate_ctrl.reset()
        return self._obs(), {}

    def _rpm(self, a, s):
        if self.action_type == "rpm":
            return self.u_hover * (1.0 + ACTION["alpha"] * a)
        f = self.calib.mass * self.calib.g * (1.0 + ACTION["beta"] * a[0])
        w = np.asarray(ACTION["omega_max"]) * a[1:4]
        return self.rate_ctrl.rate_to_rpm(s, np.concatenate([w, [f]]))

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.action_type == "rpm":  # lệnh hằng trong cả bước policy → gộp (nhanh hơn nhiều với Crazyflow)
            self.s = self.adapter.step_rotor_n(self._rpm(a, self.s), self.n_sub)
        else:
            for _ in range(self.n_sub):
                self.s = self.adapter.step_rotor(self._rpm(a, self.s))
        self.k += 1
        s = self.s
        R = rotmat(s.quat)
        e = s.pos - self.p_ref
        en = float(np.linalg.norm(e))
        up = float(R[2, 2])
        crash = s.pos[2] < 0.05 or up < np.cos(np.radians(80)) or en > 2.0
        da = a - self.a_prev
        if crash:
            r = -REWARD["crash"]
        else:
            r = (np.exp(-en / REWARD["sigma_p"]) + REWARD["w_up"] * up - REWARD["w_omega"] * float(s.omega_b @ s.omega_b)
                 - REWARD["w_da"] * float(da @ da))
        self.a_prev = a
        trunc = self.k >= self.max_steps and not crash
        return self._obs(), float(r), bool(crash), bool(trunc), {"err_p": en, "crash": bool(crash)}

    def close(self):
        self.adapter.close()


def describe_env(env: "XSimEnv | None" = None) -> dict:
    """Mô tả env. Có env thì lấy tần số/thời lượng thật (F01, F08); không có thì giá trị mặc định."""
    d = dict(reward=REWARD, action=ACTION, init=INIT, obs="[e_p, v, vec(R), w_B, a_prev] (22)", policy_freq=100, episode_s=10.0)
    if env is not None:
        d.update(policy_freq=env.policy_freq, episode_s=env.episode_s, max_steps=env.max_steps, n_sub=env.n_sub,
                 action_type=env.action_type, calib=env.calib.to_dict(), plant=env.adapter.describe())
        if env.rate_ctrl is not None:
            d["rate_ctrl"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in vars(env.rate_ctrl).items()
                              if isinstance(v, (int, float, list, tuple, np.ndarray)) and not k.startswith("_")}
    return d
