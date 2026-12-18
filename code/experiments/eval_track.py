"""Đánh giá chéo policy tracking (numpy, không cần SB3): mỗi policy.npz × sim đích (mọi engine) × quỹ đạo đánh giá × seed khởi tạo.

python -m experiments.eval_track --policies runs_track/*/policy.npz --sims pyb,mj,cf --out <thư mục>
Cấu hình đích = cấu hình pilot (nominal_idsia + drag + action "cmd"); quỹ đạo: xsim_core.reference.EVAL_NAMES; seed khởi tạo 0, 1, 2
(random_eval dùng ref_seed 10 000 + seed, không trùng seed train). Hành động tất định (actor, không nhiễu).
Không chọn gì theo kết quả đánh giá; không dùng dữ liệu bay (melon không liên quan).
Chỉ số (review 26/11): tỉ lệ hoàn tất, RMSE trên tập hoàn tất, thời điểm rơi, RMSE horizon 10 s lấp ngưỡng rơi sau khi rơi, coverage;
baseline so công bằng = Mellinger cmd100 (cùng đường lệnh, 100 Hz) trên đúng các tập đó.
Cổng: đủ mọi tổ hợp (policy × engine × quỹ đạo × seed, + baseline), không skip — mặc định 3 policy × 5 engine: 225 PPO + 75 Mellinger.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from envs.track_env import TrackEnv
from experiments.track_baseline import make_ctrl
from xsim_core.policy_io import NumpyPolicy
from xsim_core.reference import EVAL_NAMES

ENGINES = dict(pyb=("PYB", "DYN"), mj=("MJC", "DYN"), cf=("first_principles",))
SEEDS = (0, 1, 2)


PAD_ERR = 1.0  # = ngưỡng rơi CRASH["err_max"] của env: sau khi rơi, sai số coi như ngưỡng rơi cho tới hết 10 s


def episode(env, act_fn, ref, seed, mellinger=False):
    """Một tập 10 s. Trả:
    completed        : bay hết 1000 bước không rơi
    time_to_failure  : thời điểm rơi (s), None nếu hoàn tất
    rmse_completed   : RMSE vị trí sau 1 s — CHỈ cho tập hoàn tất (NaN nếu rơi; không để tập rơi sớm trông như bám tốt)
    rmse_h10_padded  : RMSE sau 1 s trên đủ horizon 10 s, sau khi rơi lấp bằng PAD_ERR (so được mọi tập, kể cả rơi)
    coverage         : phần horizon đã bay (bước bay / 1000)"""
    obs, _ = env.reset(seed=seed, options=dict(ref=ref, ref_seed=seed))
    ctrl = make_ctrl(env, 100) if mellinger else None
    if ctrl:
        ctrl.reset()
    E, crash_t, R = [], None, 0.0
    for k in range(env.max_steps):
        if ctrl:
            ctrl.state_cmd(env.s, env.ref.cmd16(env.t))
            a = env.rpm_to_action(ctrl.att_to_rpm(env.s))
        else:
            a = act_fn(obs)
        obs, r, term, trunc, inf = env.step(a)
        R += r; E.append(inf["err_p"])
        if term:
            crash_t = inf["t"]; break
    return episode_metrics(np.asarray(E), crash_t, env.max_steps, R)


def episode_metrics(E, crash_t, horizon_steps, ep_return=float("nan"), skip=100):
    E = np.asarray(E, float)
    completed = crash_t is None and len(E) == horizon_steps
    padded = np.concatenate([E, np.full(horizon_steps - len(E), PAD_ERR)]) if len(E) < horizon_steps else E
    if crash_t is not None and len(E):
        padded[len(E) - 1] = max(padded[len(E) - 1], PAD_ERR)  # bước rơi tính ít nhất bằng ngưỡng rơi
    tail = lambda x: x[skip:] if len(x) > skip else x[-1:]
    return dict(completed=bool(completed), crash=crash_t is not None, time_to_failure=crash_t, coverage=len(E) / horizon_steps,
                rmse_completed=float(np.sqrt(np.mean(tail(E) ** 2))) if completed else float("nan"),
                rmse_h10_padded=float(np.sqrt(np.mean(tail(padded) ** 2))),
                p95_flown=float(np.percentile(E, 95)) if len(E) else float("nan"), max_err_flown=float(E.max()) if len(E) else float("nan"),
                ep_return=float(ep_return), steps=int(len(E)))


def expected_count(n_policies, sims, baseline=True):
    n_eng = sum(len(ENGINES[s]) for s in sims)
    per = n_eng * len(EVAL_NAMES) * len(SEEDS)
    return dict(ppo=n_policies * per, mellinger=per if baseline else 0)


def aggregate(D):
    g = D.groupby(["source", "target_sim", "target_engine"])
    S = g.agg(n=("completed", "size"), completion_rate=("completed", "mean"),
              rmse_completed_cm=("rmse_completed", lambda x: 100 * x.mean()),          # TB trên tập hoàn tất (NaN nếu không có)
              n_completed=("completed", "sum"),
              rmse_h10_padded_cm=("rmse_h10_padded", lambda x: 100 * x.mean()),
              mean_time_to_failure_s=("time_to_failure", lambda x: x.dropna().mean() if x.notna().any() else float("nan")),
              mean_coverage=("coverage", "mean")).reset_index()
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--sims", default="pyb,mj,cf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args(argv)
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    pols = [p for g in a.policies for p in sorted(glob.glob(g))]
    assert pols, "không thấy policy.npz"
    P = {p: NumpyPolicy(p) for p in pols}
    rows, skipped = [], []
    for sim in [s for s in a.sims.split(",") if s]:
        for eng in ENGINES[sim]:
            t0 = time.time()
            try:
                env = TrackEnv(sim, eng, variant="nominal_idsia", drag=True, action="cmd", ref="random")
            except ImportError as e:
                skipped.append(dict(sim=sim, engine=eng, reason=str(e))); print(f"{sim} {eng}: SKIP {e}"); continue
            try:
                for path, pol in P.items():
                    m = pol.meta
                    src = f"{m.get('sim')}/{m.get('engine')}/s{m.get('seed')}"
                    for ref in EVAL_NAMES:
                        for sd in SEEDS:
                            rows.append(dict(source=src, target_sim=sim, target_engine=eng, ref=ref, seed=sd, controller="ppo", policy=path,
                                             **episode(env, pol, ref, sd)))
                if not a.no_baseline:
                    for ref in EVAL_NAMES:
                        for sd in SEEDS:
                            rows.append(dict(source="mellinger_cmd100", target_sim=sim, target_engine=eng, ref=ref, seed=sd, controller="mellinger",
                                             policy="", **episode(env, None, ref, sd, mellinger=True)))
            finally:
                env.close()
            print(f"{sim} {eng}: {time.time() - t0:.0f} s", flush=True)
    D = pd.DataFrame(rows); D.to_csv(OUT / "eval_track.csv", index=False)
    sims = [s for s in a.sims.split(",") if s]
    exp = expected_count(len(pols), sims, baseline=not a.no_baseline)
    got = dict(ppo=int((D.controller == "ppo").sum()) if len(D) else 0, mellinger=int((D.controller == "mellinger").sum()) if len(D) else 0)
    S = aggregate(D) if len(D) else pd.DataFrame()
    S.to_csv(OUT / "eval_track_summary.csv", index=False)
    if len(S):
        print(S.round(3).to_string())
    gate = dict(expected=exp, got=got, skipped=skipped, coverage_ok=(got == exp and not skipped))
    json.dump(dict(policies=pols, sims=sims, seeds=SEEDS, refs=EVAL_NAMES, pad_err_m=PAD_ERR, gate=gate, n_rows=len(D)),
              open(OUT / "eval_track_meta.json", "w"), indent=1)
    print(f"GATE eval: {'ĐỦ' if gate['coverage_ok'] else 'THIẾU'} ppo {got['ppo']}/{exp['ppo']}, mellinger {got['mellinger']}/{exp['mellinger']}, skip {len(skipped)}")
    return gate


if __name__ == "__main__":
    sys.exit(0 if main()["coverage_ok"] else 1)
