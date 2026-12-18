"""Kiểm env tracking (TrackEnv) trên một sim × engine; chạy cho mọi tổ hợp yêu cầu, cổng = đủ, không skip, tất cả đạt.

T1 gymnasium env_checker không báo lỗi.
T2 hover: start đúng ref, giữ lệnh hover từng motor 1 s → RPM = hover_rpm hồ sơ (≤ 1e-9 tương đối), |Δp| < 5 mm, nghiêng < 0,1°.
T3 đường lệnh: đổi lệnh ở bước k → RPM bước k chưa đổi (trễ 1 mẫu, "cmd"); bước k+1 đổi đúng α·Δ của bộ lọc. "cmd_static": đổi ngay.
T4 thời gian: 1000 bước → t = 10 s, truncated đúng ở bước 1000, đồng hồ gốc của sim = 10 s.
T5 tái lập: cùng seed → cùng obs đầu và cùng quỹ đạo; seed khác → quỹ đạo random khác; seed quỹ đạo train < 10 000.
T6 rơi: lệnh nhỏ nhất liên tục → kết thúc (terminated), reward = −10, trong ≤ 2 s.
T7 quan sát: obs = [p − p_ref, v − v_ref, a_ref, vec(R), ω, a_prev] đúng từng khối.
T8 plant: plant_mode và phys_mods đúng cờ drag; adapter dùng đúng hồ sơ (variant, mass).
python -m tests.test_track_env --sims pyb [--out f.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback

import numpy as np

from envs.track_env import C_HALF, C_MID, OBS_DIM, TrackEnv, action_to_cmd, cmd_to_action
from xsim_core.actuator import RADS2RPM
from xsim_core.conventions import rotmat, tilt_deg

ENGINES = dict(pyb=("PYB", "DYN"), mj=("MJC", "DYN"), cf=("first_principles",))


def t1(env):
    from gymnasium.utils.env_checker import check_env
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
    msgs = [str(x.message)[:120] for x in w if "precision lowered" not in str(x.message)]
    return dict(ok=True, warnings=msgs)


def t2(env):
    env.reset(seed=0, options=dict(ref="hover", exact_start=True))
    p0 = env.s.pos.copy()
    a = cmd_to_action(env.c_hover)
    for _ in range(100):
        _, _, term, _, inf = env.step(a)
    rpm_err = float(np.max(np.abs(inf["rpm"] / env.vehicle.hover_rpm - 1)))
    dp = float(np.linalg.norm(env.s.pos - p0)); tl = float(tilt_deg(env.s.quat))
    return dict(ok=bool(rpm_err < 1e-9 and dp < 5e-3 and tl < 0.1 and not term), rpm_rel_err=rpm_err, dpos_m=dp, tilt_deg=tl)


def t3(env, action_type):
    env.reset(seed=0, options=dict(ref="hover", exact_start=True))
    a0 = cmd_to_action(env.c_hover)
    env.step(a0)
    c1 = env.c_hover + 0.1
    _, _, _, _, i1 = env.step(cmd_to_action(c1))
    _, _, _, _, i2 = env.step(cmd_to_action(c1))
    rpm = lambda c: (env.act.gain * c + env.act.offset) * RADS2RPM
    r_h, r_1 = rpm(env.c_hover), rpm(c1)
    if action_type == "cmd":
        e1 = float(np.max(np.abs(i1["rpm"] - r_h)))                       # trễ 1 mẫu: chưa đổi
        e2 = float(np.max(np.abs(i2["rpm"] - (r_h + env.act.alpha * (r_1 - r_h)))))  # rồi lọc bậc 1
        ok = e1 < 1e-6 and e2 < 1e-6
    else:
        e1 = float(np.max(np.abs(i1["rpm"] - r_1))); e2 = float(np.max(np.abs(i2["rpm"] - r_1)))
        ok = e1 < 1e-6 and e2 < 1e-6
    return dict(ok=bool(ok), err_step_k=e1, err_step_k1=e2, alpha=env.act.alpha, delay=env.act.d)


def t4(env):
    env.reset(seed=0, options=dict(ref="hover", exact_start=True))
    a = cmd_to_action(env.c_hover); trunc_at = None
    for k in range(env.max_steps):
        _, _, term, trunc, inf = env.step(a)
        if trunc or term:
            trunc_at = k + 1; break
    clk = env.adapter.native_clock()
    ok = trunc_at == 1000 and abs(env.t - 10.0) < 1e-9 and abs(clk["time_s"] - 10.0) < 1e-6 and not term
    return dict(ok=bool(ok), truncated_at=trunc_at, t=env.t, native_time=clk["time_s"], clock_source=clk.get("clock_source"))


def t5(env):
    o1, i1 = env.reset(seed=123); o2, i2 = env.reset(seed=123); o3, i3 = env.reset(seed=124)
    same = np.array_equal(o1, o2) and i1["ref_seed"] == i2["ref_seed"]
    diff = i3["ref_seed"] != i1["ref_seed"]
    seeds = [env.reset(seed=s)[1]["ref_seed"] for s in range(50)]
    return dict(ok=bool(same and diff and max(seeds) < 10_000 and env.ref_name == "random"), ref_seeds=[i1["ref_seed"], i3["ref_seed"]], max_train_seed=max(seeds))


def t6(env):
    env.reset(seed=0, options=dict(ref="hover", exact_start=True))
    for k in range(200):
        _, r, term, trunc, _ = env.step(-np.ones(4))
        if term:
            return dict(ok=bool(r == -10.0 and not trunc), steps=k + 1, reward=r)
    return dict(ok=False, steps=200)


def t7(env):
    obs, _ = env.reset(seed=5)
    a = env.action_space.sample()
    obs, *_ = env.step(a)
    p, v, acc = env.ref(env.t); s = env.s
    exp = np.concatenate([s.pos - p, s.vel - v, acc, rotmat(s.quat).reshape(-1), s.omega_b, np.clip(a, -1, 1)])
    err = float(np.max(np.abs(obs - exp)))
    return dict(ok=bool(obs.shape == (OBS_DIM,) and obs.dtype == np.float32 and err < 1e-5), max_err=err)


def t8(env, drag, variant):
    v = env.vehicle; ad = env.adapter
    ok = (v.plant_mode == ("matched+drag_body" if drag else "matched") and ("drag_body_effective" in ad.phys_mods) == drag
          and v.variant == variant and ad.vehicle is v and abs(ad.params.mass - v.mass) < 1e-12)
    return dict(ok=bool(ok), plant_mode=v.plant_mode, phys_mods=list(ad.phys_mods))


def run_one(sim, eng, drag, action, variant="nominal_idsia"):
    env = TrackEnv(sim, eng, variant=variant, drag=drag, action=action, ref="random")
    try:
        res = dict(sim=sim, engine=eng, drag=drag, action=action)
        for name, fn in (("T1_check_env", lambda: t1(env)), ("T2_hover", lambda: t2(env)), ("T3_cmd_path", lambda: t3(env, action)),
                         ("T4_timing", lambda: t4(env)), ("T5_seeding", lambda: t5(env)), ("T6_crash", lambda: t6(env)),
                         ("T7_obs", lambda: t7(env)), ("T8_plant", lambda: t8(env, drag, variant))):
            try:
                res[name] = fn()
            except Exception as e:
                res[name] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=3))
        res["ok"] = all(res[k]["ok"] for k in res if k.startswith("T"))
        return res
    finally:
        env.close()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", default="pyb,mj,cf"); ap.add_argument("--out"); a = ap.parse_args(argv)
    sims = [s for s in a.sims.split(",") if s]
    expected = [(s, e, d, act) for s in sims for e in ENGINES[s] for d in (False, True) for act in ("cmd", "cmd_static")]
    runs, skipped = [], []
    for s, e, d, act in expected:
        try:
            r = run_one(s, e, d, act)
        except ImportError as ex:
            skipped.append(dict(sim=s, engine=e, drag=d, action=act, reason=str(ex))); continue
        except Exception as ex:
            r = dict(sim=s, engine=e, drag=d, action=act, ok=False, error=f"{type(ex).__name__}: {ex}")
        runs.append(r)
        print(f"{s:3s} {e:16s} drag={'on ' if d else 'off'} {act:10s} {'PASS' if r['ok'] else 'FAIL'}  "
              + " ".join(f"{k[:2]}={'✓' if r[k]['ok'] else '✗'}" for k in r if k.startswith("T")) + f" {r.get('error', '')}", flush=True)
    ok = not skipped and len(runs) == len(expected) and all(r["ok"] for r in runs)
    print(f"GATE track_env: {'PASS' if ok else 'FAIL'}  {sum(r['ok'] for r in runs)}/{len(expected)}, skip {len(skipped)}")
    if a.out:
        json.dump(dict(runs=runs, skipped=skipped, n_expected=len(expected), all_ok=ok), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
