"""Phép kiểm nhỏ (sau pilot, chỉ để thiết kế E4; step là bài phát triển): policy pilot v2 trên lưới step (dx, T)
tách phần nào gia tốc đỉnh vs jerk đỉnh; có/không clip quan sát; Mellinger cmd100 làm đối chứng khả thi. PyBullet PYB, seed 0-2."""
import json, sys, itertools, numpy as np, pandas as pd
import xsim_core.reference as REF
from envs.track_env import TrackEnv
from xsim_core.policy_io import NumpyPolicy
from experiments.track_baseline import make_ctrl
RUNS = sys.argv[1]; OUT = sys.argv[2]
GRID = [(0.1, 0.5), (0.3, 0.5), (0.3, 0.7), (0.3, 1.0), (0.6, 1.0), (0.3, 1.5), (0.9, 1.5), (0.6, 0.7)]
env = TrackEnv("pyb")
pols = {s: NumpyPolicy(f"{RUNS}/track_{s}_s0/policy.npz") for s in ("pyb_PYB", "mj_MJC", "cf_first_principles")}
def noclip(P):
    return lambda o: np.clip(np.tanh(np.tanh(((np.asarray(o, float) - P.mean) / np.sqrt(P.var + P.eps)) @ P.W[0].T + P.b[0]) @ P.W[1].T + P.b[1]) @ P.W[2].T + P.b[2], -1, 1)
rows = []
for (dx, T), seed in itertools.product(GRID, (0, 1, 2)):
    ctrls = [(s + ("" if c else "_noclip"), (P if c else noclip(P))) for s, P in pols.items() for c in (True, False)] + [("mellinger_cmd100", None)]
    for name, fn in ctrls:
        orig = REF.step
        env_ref = lambda: orig(dx=dx, T=T)
        import envs.track_env as TE
        TE.make_reference = lambda n, seed=0, _o=REF.make_reference: env_ref() if n == "step" else _o(n, seed)
        obs, _ = env.reset(seed=seed, options=dict(ref="step", ref_seed=seed))
        ctrl = make_ctrl(env, 100) if fn is None else None
        if ctrl: ctrl.reset()
        E, crash_t, minup = [], None, 1.0
        for k in range(env.max_steps):
            if ctrl:
                ctrl.state_cmd(env.s, env.ref.cmd16(env.t)); a = env.rpm_to_action(ctrl.att_to_rpm(env.s))
            else:
                a = fn(obs)
            obs, r, term, tr, inf = env.step(a); E.append(inf["err_p"]); minup = min(minup, float(obs[17]))
            if term: crash_t = inf["t"]; break
        rows.append(dict(dx=dx, T=T, acc_peak=dx * 5.7735 / T**2, jerk_peak=dx * 60 / T**3, seed=seed, ctrl=name,
                         crash=crash_t is not None, t_fail=crash_t, max_err_cm=100 * max(E), min_cos_tilt=minup))
        print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/step_grid_pyb.csv", index=False)
S = D.groupby(["dx", "T", "acc_peak", "jerk_peak", "ctrl"]).crash.mean().unstack().round(2)
S.to_csv(f"{OUT}/step_grid_pyb_summary.csv"); print(S.to_string())
