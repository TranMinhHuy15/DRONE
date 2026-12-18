"""Env tracking cho E4 (protocol v1.1). Cùng quan sát, reward, rơi, khởi tạo, tần số và ánh xạ action như TrackEnv của pilot.

Khác pilot (chỉ hai điểm, đều theo protocol):
  1) Plant theo điều kiện cơ chế `cond` (xsim_core.conditions_e4): biến thể J/kM, hệ số drag, trễ/τ của đường lệnh.
     `cond="nominal"` = plant pilot (nominal_idsia + drag ×1 + trễ 1 mẫu, τ 30 ms).
  2) Quỹ đạo E4: `ref="e4:<split>:<level>"`.
       train  : mỗi reset rút chỉ số quỹ đạo từ np_random (0 … 2³¹−1) trong luồng split "train".
       eval   : reset(options=dict(ref=("test_id", i))) — chỉ số cố định; hoặc tên quỹ đạo pilot ("hover", "circle", "fig8", "step").
     Seed khởi tạo khi eval do người gọi truyền (protocol §5.5: = chỉ số quỹ đạo).
TrackEnv gốc không đổi → pilot v2 tái lập được.

G0 (07/12, định hướng lại [SAU E3]): `act_hist=N_H` — quan sát thêm N_H − 1 action cũ hơn sau a_{t−1}:
  obs = [25 chiều như cũ (kết thúc bằng a_{t−1}), a_{t−2}, …, a_{t−N_H}] → 25 + 4·(N_H − 1) chiều.
  N_H = 1 (mặc định) giữ nguyên quan sát, reward, động học → bit-trùng code cũ (test_act_hist H1).
  Lý do: plant trễ 1–3 mẫu + lọc τ ≤ 80 ms → lệnh "đang trên đường" dài hơn 1 bước (Learning to Fly in Seconds dùng lịch sử action vì lý do này).

G2 (08/12) [SAU G1]: hai tùy chọn quan sát nữa, mặc định tắt (→ bit-trùng code trước G2):
  hist_mode="hover": cùng kích thước lịch sử nhưng phần a_{t−2}…a_{t−N_H} luôn là action hover (đối chứng: cùng hình dạng mạng, không có
    thông tin lịch sử; sau VecNormalize các chiều hằng → 0, nên tương đương N_H = 1 train lại cùng lượt phần mềm).
  obs_rpm=True: thêm 4 chiều tốc độ rotor ĐANG áp vào sim (sau trễ + lọc), chuẩn hóa rpm/rpm_hover − 1 (theo L2F: RPM là trạng thái của
    actuator bậc nhất; xe B brushless đo được eRPM).
Thứ tự obs: [25 chiều cũ] + [lịch sử N_H − 1 action] + [4 RPM nếu bật].
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from adapters import make_adapter
from envs.track_env import OBS_DIM, TrackEnv, cmd_to_action
from xsim_core.actuator import RADS2RPM, CmdToRPM
from xsim_core.conditions_e4 import PROFILE_E4, configure_actuator, draw_actuator, is_dr, make_vehicle
from xsim_core.reference import EVAL_NAMES, make_reference
from xsim_core.reference_e4 import SPLIT_CODE, sample

HIST_MODES = ("real", "hover")


def obs_kw(d: dict | None) -> dict:
    """Tham số quan sát từ meta policy / config run (thiếu khóa = mặc định = hành vi cũ)."""
    d = d or {}
    return dict(act_hist=int(d.get("act_hist", 1)), hist_mode=str(d.get("hist_mode", "real")), obs_rpm=bool(d.get("obs_rpm", False)))


def obs_tag(act_hist=1, hist_mode="real", obs_rpm=False) -> str:
    """Hậu tố tên run/method/nhãn nguồn: "" cho mặc định; ví dụ _h8, _h8m (lịch sử hover), _h1r (RPM), _h8r."""
    if int(act_hist) == 1 and hist_mode == "real" and not obs_rpm:
        return ""
    return f"_h{int(act_hist)}" + ("m" if hist_mode == "hover" else "") + ("r" if obs_rpm else "")


def obs_dim(act_hist=1, hist_mode="real", obs_rpm=False) -> int:
    return OBS_DIM + 4 * (int(act_hist) - 1) + (4 if obs_rpm else 0)

PILOT_NAMES = tuple(n for n in EVAL_NAMES if n != "random_eval")


def parse_ref(spec):
    """'e4:train:L2' → ('train', 'L2'). Tên pilot → (tên, None)."""
    if isinstance(spec, str) and spec.startswith("e4:"):
        _, split, level = spec.split(":")
        assert split in SPLIT_CODE, split
        return split, level
    assert spec in PILOT_NAMES, spec
    return spec, None


class TrackEnvE4(TrackEnv):
    def __init__(self, sim="pyb", engine=None, cond="nominal", ref="e4:train:L2", level="L2", episode_s=10.0, action="cmd", act_hist=1,
                 hist_mode="real", obs_rpm=False):
        gym.Env.__init__(self)
        self.act_hist, self.hist_mode, self.obs_rpm = int(act_hist), str(hist_mode), bool(obs_rpm)
        assert self.act_hist >= 1, act_hist
        assert self.hist_mode in HIST_MODES and (self.hist_mode == "real" or self.act_hist > 1), (act_hist, hist_mode)
        assert action == "cmd", "E4 v1.1 chỉ dùng action cmd (§5.1); act_none là điều kiện plant, không phải action"
        self.vehicle, self.cond = make_vehicle(cond)
        self.adapter = make_adapter(sim, "phys", engine, vehicle=self.vehicle)
        self.sim, self.action_type, self.ref_name, self.level = sim, "cmd", ref, level
        self.ref_split, lv = parse_ref(ref)
        self.level = lv or level
        self.policy_freq = 100
        assert self.adapter.ctrl_freq % self.policy_freq == 0
        self.n_sub = self.adapter.ctrl_freq // self.policy_freq
        self.dt = 1.0 / self.policy_freq
        self.episode_s = float(episode_s)
        self.max_steps = int(round(self.episode_s * self.policy_freq))
        self.act = configure_actuator(CmdToRPM("cf21b_idsia_v0", path=PROFILE_E4, ctrl_dt=self.adapter.dt), self.cond)
        assert abs(self.act.dt - self.dt) < 1e-12
        w_h = self.vehicle.hover_rpm / RADS2RPM
        self.c_hover = (w_h - self.act.offset) / self.act.gain
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim(self.act_hist, self.hist_mode, self.obs_rpm),), np.float32)
        self.a_hover = cmd_to_action(self.c_hover)
        self._rpm_obs = np.full(4, float(self.vehicle.hover_rpm))
        self.a_hist = deque(maxlen=self.act_hist)   # a_hist[0] = a_{t−1} (= a_prev), a_hist[k] = a_{t−1−k}
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.ref, self.s, self.k, self.a_prev = None, None, 0, np.zeros(4)
        self.ref_id = None
        self.dr_draw = None   # DR: giá trị trễ/τ đã rút cho episode hiện tại (log qua info)

    def _make_ref(self, r):
        if isinstance(r, tuple):
            split, idx = r
            return sample(split, int(idx), self.level), f"{split}:{int(idx)}"
        split, _ = parse_ref(r)
        if split in PILOT_NAMES:
            return make_reference(split, 0), split
        idx = int(self.np_random.integers(0, 2**31 - 1))
        return sample(split, idx, self.level), f"{split}:{idx}"

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        opt = options or {}
        self.ref, self.ref_id = self._make_ref(opt.get("ref", self.ref_name))
        from xsim_core.conventions import State, quat_from_euler
        from envs.track_env import INIT
        rng = self.np_random
        p0, v0, _ = self.ref(0.0)
        s0 = State(p0 + rng.uniform(-INIT["pos"], INIT["pos"], 3), quat_from_euler(np.radians(rng.uniform(-INIT["ang_deg"], INIT["ang_deg"], 3))),
                   v0 + rng.uniform(-INIT["vel"], INIT["vel"], 3), np.zeros(3), np.full(4, self.vehicle.hover_rpm))
        self.s = self.adapter.reset(s0)
        if is_dr(self.cond["name"]):
            # rút SAU quỹ đạo và trạng thái đầu → cùng seed cho cùng quỹ đạo/khởi tạo như run danh định; configure_actuator dựng lại
            # hàng đợi trễ và bộ lọc (không mang trạng thái của episode trước)
            self.dr_draw = draw_actuator(self.cond["name"], rng)
            configure_actuator(self.act, self.dr_draw)
        self.act.reset(self.c_hover)
        self.k = 0
        self.a_prev = cmd_to_action(self.c_hover)
        self.a_hist.clear(); self.a_hist.extend([self.a_prev.copy()] * self.act_hist)
        self._rpm_obs = np.full(4, float(self.vehicle.hover_rpm))   # rotor ở hover lúc reset (cùng s0)
        return self._obs(), dict(ref=self.ref_id, cond=self.cond["name"], **self._dr_info())

    def _dr_info(self):
        return dict(dr_delay=self.act.d, dr_tau=self.act.tau)   # trễ/τ ĐANG dùng (cả điều kiện cố định) — đọc từ actuator, không từ spec

    def _obs(self):
        o = super()._obs()
        if self.act_hist == 1 and not self.obs_rpm:
            return o
        parts = [o]
        if self.act_hist > 1:
            parts.append(np.concatenate(list(self.a_hist)[1:]) if self.hist_mode == "real" else np.tile(self.a_hover, self.act_hist - 1))
        if self.obs_rpm:
            parts.append(self._rpm_obs / float(self.vehicle.hover_rpm) - 1.0)
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        if self.act_hist > 1:
            # cùng phép clip như TrackEnv.step (a_prev mới) → a_hist[0] == a_prev khi _obs() được gọi bên trong super().step
            self.a_hist.appendleft(np.clip(np.asarray(action, float), -1.0, 1.0))
        obs, r, term, trunc, info = super().step(action)
        info.update(self._dr_info())
        return obs, r, term, trunc, info

    def cmd_to_rpm(self, c):
        rpm = self.act.step(c)
        self._rpm_obs = np.asarray(rpm, float).copy()   # RPM đang áp vào sim ở bước này (TrackEnv.step gọi _obs() sau đó)
        return rpm

    def describe(self) -> dict:
        d = super().describe()
        d.update(env="TrackEnvE4", cond=self.cond, level=self.level, profile_sha256=self.vehicle.profile_sha256)
        if self.act_hist != 1:
            d.update(act_hist=self.act_hist)   # N_H = 1 không thêm khóa → describe()/eval_fp của code cũ giữ nguyên
        if self.hist_mode != "real":
            d.update(hist_mode=self.hist_mode)
        if self.obs_rpm:
            d.update(obs_rpm=True)
        return d
