"""Controller baseline (Mellinger, gain firmware cf21B_500) trên env tracking, mọi sim × engine × drag × quỹ đạo đánh giá.

Chế độ (cổng = hai chế độ đầu):
  cmd100        : Mellinger chạy 100 Hz, RPM → đảo tĩnh → lệnh → env.step (đường lệnh thật: trễ 10 ms + lọc) — cùng giao diện policy RL;
                  ĐÂY là baseline so công bằng với RL (review 26/11).
  direct500_lag : Mellinger state 100 Hz + attitude 500 Hz; RPM qua lọc motor bậc 1 τ của hồ sơ (30 ms), KHÔNG trễ — đối chứng chẩn đoán
                  (không có trễ, attitude 500 Hz); chưa được chứng minh là cận trên.
  direct500     : (chẩn đoán) như direct500_lag nhưng RPM tức thời. Firmware có số hạng D lớn (kd_omega·Δω/dt) chỉ ổn định khi motor
                  có quán tính; plant replay đặt RPM tức thời → vòng attitude dao động ở tần số lấy mẫu (m2/m4 nhảy 1 300 ↔ 22 000 RPM).
  cmd_static100 : (chẩn đoán) như cmd100 nhưng env "cmd_static" (không trễ/lọc) — cùng lý do, không ổn định với firmware.
Ghi chú cổng: bản đầu đặt cổng là "direct500 không rơi"; sau lượt thử đầu tiên phát hiện direct500 không có động học motor nên không
  phải trần lý tưởng hợp lệ → cổng đổi thành direct500_lag + cmd100 (đổi SAU khi thấy kết quả, có lý do ở trên; giữ direct500 để báo cáo).
Chỉ số mỗi tập (10 s, lưới 100 Hz): RMSE sau 1 s (chỉ tập hoàn tất; NaN nếu rơi), RMSE horizon 10 s lấp 1 m sau khi rơi, coverage,
  p95, max, rơi (thời điểm), nghiêng TB, RPM max.
Cổng: đủ mọi tổ hợp yêu cầu, không lỗi/skip; direct500_lag và cmd100 không rơi ở mọi quỹ đạo, mọi sim, drag bật và tắt.
python -m experiments.track_baseline --sims pyb --drag both --out <thư mục>
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from envs.track_env import TrackEnv
from xsim_core.controllers.mellinger import Mellinger, load_gains
from xsim_core.conventions import rotmat
from xsim_core.reference import EVAL_NAMES

ENGINES = dict(pyb=("PYB", "DYN"), mj=("MJC", "DYN"), cf=("first_principles",))
MODES = ("direct500_lag", "cmd100", "direct500", "cmd_static100")
REQUIRED_NO_CRASH = ("direct500_lag", "cmd100")


CTRL_FIXES = dict(
    mass_thrust="mass_thrust = pwm_max / (4·thrust_max) → thang lực lệnh = 1. Mục cf21B_500 của Crazyflow giữ 132000 của cf2x nhưng "
                "thrust_max 0,2 N → thang 1,61 (hover cao hơn đích 13 cm khi thử); cf2x_L250 gốc là 0,967",
    thrust2torque="mixer dùng thrust2torque của firmware (0,00594) thay kM/kF của plant: giữ cách firmware phân bổ lệnh yaw sang từng motor "
                  "(lệch lực = đúng mức firmware ra lệnh); mô-men yaw thật do kM của plant quyết định. KHÔNG phải phép đảo mô-men đã hiệu chuẩn theo plant. "
                  "Đảo bằng kM/kF plant (0,00208, nominal) phóng lệch lực 2,86× → bão hòa RPM, nghiêng 23° khi thử",
    mass="mass hồ sơ 0,045 kg (file firmware ghi 0,0393 là sai)")


def make_ctrl(env, freq_att):
    from dataclasses import replace
    v = env.vehicle
    g = load_gains("cf21B_500")
    core = g["core"]
    assert np.allclose(np.asarray(core["mixing_matrix"])[2], v.yaw_sign), "hàng yaw của mixer firmware ≠ yaw_sign hồ sơ"
    assert abs(float(core["L"]) - v.L_xy) < 1e-5, "L firmware ≠ L_xy hồ sơ"
    g = {**g, "core": {**core, "mass_thrust": np.asarray(float(core["pwm_max"]) / (4 * float(core["thrust_max"])))}}
    plant = replace(v.drone_params(), thrust2torque=float(core["thrust2torque"]))
    return Mellinger(plant, mass=v.mass, gains=g, state_freq=100, att_freq=freq_att)


def run_episode(env, mode, ref, seed=0):
    obs, info = env.reset(seed=seed, options=dict(ref=ref, ref_seed=0))
    ad = env.adapter
    E, TILT, RPM = [], [], []
    crash_t = None
    if mode in ("direct500", "direct500_lag"):
        ctrl = make_ctrl(env, ad.ctrl_freq); ctrl.reset()
        s = env.s
        alpha = 1.0 - np.exp(-ad.dt / env.act.tau) if mode == "direct500_lag" else 1.0
        w = np.full(4, env.vehicle.hover_rpm)
        for k in range(env.max_steps):
            t = k * env.dt
            ctrl.state_cmd(s, env.ref.cmd16(t))
            for j in range(env.n_sub):
                u = ctrl.att_to_rpm(s)
                w = w + alpha * (u - w)
                s = ad.step_rotor(w)
            RPM.append(float(np.max(w)))
            p_r, _, _ = env.ref(t + env.dt)
            e = float(np.linalg.norm(s.pos - p_r)); E.append(e)
            up = rotmat(s.quat)[2, 2]; TILT.append(np.degrees(np.arccos(np.clip(up, -1, 1))))
            if s.pos[2] < 0.05 or up < np.cos(np.radians(80)) or e > 1.0 or not np.all(np.isfinite(s.vec())):
                crash_t = t + env.dt; break
    else:
        ctrl = make_ctrl(env, 100); ctrl.reset()
        for k in range(env.max_steps):
            t = k * env.dt
            ctrl.state_cmd(env.s, env.ref.cmd16(t))
            u = ctrl.att_to_rpm(env.s)
            obs, r, term, trunc, inf = env.step(env.rpm_to_action(u))
            RPM.append(float(np.max(inf["rpm"])))
            E.append(inf["err_p"])
            TILT.append(np.degrees(np.arccos(np.clip(rotmat(env.s.quat)[2, 2], -1, 1))))
            if term:
                crash_t = inf["t"]; break
    E = np.asarray(E)
    after = E[int(1.0 / env.dt):] if len(E) > int(1.0 / env.dt) else E[-1:]
    pad = np.concatenate([E, np.full(env.max_steps - len(E), 1.0)]) if len(E) < env.max_steps else E  # lấp ngưỡng rơi 1 m (như eval_track)
    return dict(rmse=float(np.sqrt(np.mean(E ** 2))), rmse_after1s=float(np.sqrt(np.mean(after ** 2))) if crash_t is None else float("nan"),
                rmse_h10_padded=float(np.sqrt(np.mean(pad[int(1.0 / env.dt):] ** 2))), coverage=len(E) / env.max_steps,
                p95=float(np.percentile(E, 95)),
                max_err=float(E.max()), crash=crash_t is not None, crash_t=crash_t, steps=len(E), mean_tilt_deg=float(np.mean(TILT)),
                max_rpm=float(np.max(RPM)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", default="pyb,mj,cf")
    ap.add_argument("--drag", choices=["off", "on", "both"], default="both")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--variant", default="nominal_idsia")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    sims = [s for s in a.sims.split(",") if s]; modes = [m for m in a.modes.split(",") if m]
    drags = {"off": [False], "on": [True], "both": [False, True]}[a.drag]
    expected = [(s, e, dg, m) for s in sims for e in ENGINES[s] for dg in drags for m in modes]
    rows, skipped, failed = [], [], []
    t_all = time.time()
    for sim, eng, dg, mode in expected:
        t0 = time.time()
        try:
            env = TrackEnv(sim, eng, variant=a.variant, drag=dg, action="cmd_static" if mode == "cmd_static100" else "cmd", ref="hover")
        except ImportError as e:
            skipped.append(dict(sim=sim, engine=eng, drag=dg, mode=mode, reason=str(e))); print(f"{sim} {eng} drag={dg} {mode}: SKIP {e}", flush=True); continue
        try:
            for ref in EVAL_NAMES:
                r = run_episode(env, mode, ref)
                rows.append(dict(sim=sim, engine=eng, drag=dg, mode=mode, ref=ref, plant_mode=env.vehicle.plant_mode, **r))
            print(f"{sim} {eng} drag={'on ' if dg else 'off'} {mode:14s}: {time.time() - t0:.0f} s  "
                  + " ".join(f"{x['ref']}={x['rmse_after1s'] * 100:.1f}cm{'(RƠI)' if x['crash'] else ''}" for x in rows[-len(EVAL_NAMES):]), flush=True)
        except Exception as e:
            failed.append(dict(sim=sim, engine=eng, drag=dg, mode=mode, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=6)))
            print(f"{sim} {eng} drag={dg} {mode}: LỖI {e}", flush=True)
        finally:
            env.close()
    D = pd.DataFrame(rows); D.to_csv(OUT / "track_baseline.csv", index=False)
    done = {(r["sim"], r["engine"], r["drag"], r["mode"]) for r in rows}
    missing = [list(x) for x in expected if x not in done]
    crash_req = D[D["mode"].isin(REQUIRED_NO_CRASH) & D.crash] if len(D) else D
    gate = dict(n_expected=len(expected), n_done=len(done), skipped=skipped, failed=failed, missing=missing,
                no_crash_required_modes=bool(len(D)) and crash_req.empty, crashes_required=crash_req[["sim", "engine", "drag", "mode", "ref"]].to_dict("records") if len(crash_req) else [])
    gate["required_modes"] = list(REQUIRED_NO_CRASH)
    gate["all_ok"] = bool(not skipped and not failed and not missing and gate["no_crash_required_modes"])
    meta = dict(python=sys.version.split()[0], platform=platform.platform(), time=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=time.time() - t_all,
                refs=list(EVAL_NAMES), variant=a.variant, gains="cf21B_500 (Crazyflow @aa54a0e)", ctrl_fixes=CTRL_FIXES)
    json.dump(dict(meta=meta, gate=gate), open(OUT / "track_baseline_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    if len(D):
        print(D.pivot_table(index=["sim", "engine", "drag", "mode"], columns="ref", values="rmse_after1s").mul(100).round(1).to_string())
    print(f"GATE baseline: {'ĐẠT' if gate['all_ok'] else 'CHƯA ĐẠT'} {len(done)}/{len(expected)}, skip {len(skipped)}, lỗi {len(failed)}, "
          f"rơi ở chế độ bắt buộc: {len(gate['crashes_required'])}")
    return gate


if __name__ == "__main__":
    sys.exit(0 if main()["all_ok"] else 1)
