"""Kiểm G4 không cần simulator (đáp án biết trước):
 probe  : ridge khôi phục quan hệ tuyến tính (R² ≈ 1) và cho ≈ 0 với nhiễu; rollout trên env giả có motor lag bậc 1 + trễ:
          gap = u − c đúng bằng tay; đầu vào có lịch sử cho R² resid cao hơn actor không nhìn được; chia tập theo episode không rò.
 diag   : run giả — RMSE còn giảm ở cuối → D1 'chưa hội tụ'; đi ngang → không.
 stats  : probe CSV + eval CSV giả (3 sim) + diag CSV → M/X xác nhận khi có hiệu ứng, không xác nhận khi không; thiếu actor → FAIL;
          dữ liệu test_p4 thay vì val_p4 → FAIL; actor lệch danh sách chốt → FAIL.
 khóa   : probe/stats chỉ dùng val_p4 (không có nhóm test trong mã).
"""
import json, sys, tempfile
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import probe_g4 as PG, stats_g4 as SG, diag_g4 as DG
from xsim_core.conditions_e4 import ACT_GRID, grid_point

SEEDS = SG.SEEDS


# ------------------------------------------------------------------ env giả: điểm khối 1D/motor, motor lag + trễ
class FakeAct:
    def __init__(self, d, tau, dt=0.01):
        self.d, self.tau, self.dt = d, tau, dt; self.alpha = dt / (tau + dt)
        self.gain = np.full(4, 2000.0); self.offset = np.full(4, 100.0)

    def reset(self, c0):
        self.y = np.asarray(c0, float).copy(); self.q = deque([self.y.copy()] * self.d)

    def step(self, c):
        self.y = self.alpha * np.asarray(c, float) + (1 - self.alpha) * self.y
        if self.d == 0:
            yd = self.y
        else:
            yd = self.q[0].copy(); self.q.popleft(); self.q.append(self.y.copy())
        return (self.gain * yd + self.offset) * 60 / (2 * np.pi)


class FakeEnv:
    def __init__(self, d, tau, hist=1, max_steps=300):
        self.act, self.hist, self.max_steps = FakeAct(d, tau), hist, max_steps
        self.c_hover = np.full(4, 0.6)

    def reset(self, seed=0, options=None):
        from envs.track_env import cmd_to_action
        self.rng = np.random.default_rng(seed); self.act.reset(self.c_hover); self.x = np.zeros(4)
        self.a_prev = cmd_to_action(self.c_hover); self.H = deque([self.a_prev.copy()] * self.hist, maxlen=self.hist); self.k = 0
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.x, np.concatenate(list(self.H))]).astype(np.float32)

    def step(self, a):
        from envs.track_env import action_to_cmd
        a = np.clip(np.asarray(a, float) + 0.3 * self.rng.standard_normal(4), -1, 1)   # nhiễu khám phá → gap thay đổi
        rpm = self.act.step(action_to_cmd(a))
        self.x = 0.9 * self.x + 0.1 * self.rng.standard_normal(4)   # trạng thái KHÔNG mang thông tin motor
        self.a_prev = a; self.H.appendleft(a); self.k += 1
        return self._obs(), 0.0, False, self.k >= self.max_steps, dict(rpm=rpm)

    def close(self):
        pass


def fake_policy(path, n_in, seed=0, meta=None):
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0, 0.5, (64, n_in)); W1 = rng.normal(0, 0.3, (64, 64)); W2 = rng.normal(0, 0.05, (4, 64))
    np.savez(path, W0=W0, b0=np.zeros(64), W1=W1, b1=np.zeros(64), W2=W2, b2=np.zeros(4), obs_mean=np.zeros(n_in), obs_var=np.ones(n_in) * 0.1,
             clip_obs=np.array(10.0), epsilon=np.array(1e-8), n_layers=np.array(3), meta=np.array(json.dumps(meta or {})))
    return path


def t_probe(ok):
    rng = np.random.default_rng(0)
    F = rng.normal(size=(3000, 10)); Y = F[:, :4] @ rng.normal(size=(4, 4)) + 0.01 * rng.normal(size=(3000, 4)); ep = np.repeat(np.arange(12), 250)
    inner, val, test = PG.split_eps(12)
    ok["split_disjoint"] = not (set(inner) & set(val) or set(inner) & set(test) or set(val) & set(test)) and sorted(inner + val + test) == list(range(12))
    _, _, r_lin, _ = PG.fit_probe(F, Y, ep, inner, val, test); ok["ridge_linear_r2_1"] = r_lin > 0.99
    _, _, r_noise, _ = PG.fit_probe(F, rng.normal(size=(3000, 4)), ep, inner, val, test); ok["ridge_noise_r2_0"] = r_noise < 0.05
    # rollout: gap = u − c đúng; env trễ 0 / τ 0 → gap ≡ 0
    d = tempfile.mkdtemp(); pol_path = fake_policy(Path(d) / "p.npz", 4 + 4 * 8)
    from xsim_core.policy_io import NumpyPolicy
    pol = NumpyPolicy(pol_path)
    X, H, U, C, done = PG.rollout(FakeEnv(0, 0.0, hist=8), pol, None, 3, stride=1)
    ok["gap_zero_no_lag"] = float(np.abs(U[1:] - C[1:]).max()) < 1e-9 and done
    X, H, U, C, done = PG.rollout(FakeEnv(1, 0.03, hist=8), pol, None, 3, stride=1)
    ok["gap_nonzero_lag"] = float(np.abs(U - C).max()) > 0.01 and H.shape[1] == 64 and X.shape[1] == 36
    # đầu vào có lịch sử 8 → R² gap từ input cao; chỉ a_{t−1} → thấp hơn
    def rr(hist):
        p = fake_policy(Path(d) / f"p{hist}.npz", 4 + 4 * hist, seed=1)
        S, comp = PG.collect(p, ["g_d1_t30", "g_d1_t60"], 12, 1, make_env=lambda c: FakeEnv(*[(lambda dd, tt: (dd, tt / 1000))(*grid_point(c))][0], hist=hist))
        R = pd.DataFrame(PG.analyse(S, 12, dict(arm="x", seed=0, run="r", policy_sha256="s")))
        return R[(R.scope == "all") & (R.feature == "input") & (R.target == "resid")].r2.iloc[0], R
    r8, R8 = rr(8); r1, _ = rr(1)
    ok["history_more_decodable"] = r8 > 0.9 and r8 > r1 + 0.2
    ok["per_cell_rows"] = set(R8.scope) >= {"all", "g_d1_t30", "g_d1_t60"}


def t_diag(ok):
    d = Path(tempfile.mkdtemp())
    def mk(run, curve, arm):
        rd = d / "runs" / run; (rd / "val").mkdir(parents=True)
        cands = [dict(step=s, comp=1.0, rmse_pad=v, n_val=30, per_point=[]) for s, v in curve]
        json.dump(dict(candidates=cands, selected=cands[-1]), open(rd / "select_ckpt.json", "w"))
        eps = [dict(rmse_c=curve[-1][1], completed=True, da_rms=0.3, act_sat_frac=0.2, omega_max=5.0)] * 3
        json.dump(dict(episodes=eps), open(rd / "val" / f"ckpt_{curve[-1][0]}.json", "w"))
        return dict(arm=arm, run=run, policy_sha256="x")
    steps = [200000, 400000, 600000, 800000, 1000000, 1003520]
    acts = [mk(f"track_cf_first_principles_nominal_h8_B_s{s}", list(zip(steps, [0.3, 0.2, 0.15, 0.12, 0.09, 0.088])), "nom_h8") for s in SEEDS]
    acts += [mk(f"track_cf_first_principles_nominal_B_s{s}", list(zip(steps, [0.3, 0.1, 0.05, 0.03, 0.0301, 0.0302])), "nom_h1") for s in SEEDS]
    json.dump(dict(actors=acts), open(d / "fz.json", "w"))
    rc = DG.main(["--actors", str(d / "fz.json"), "--runs", str(d / "runs"), "--out", str(d / "diag"), "--arms", "nom_h1,nom_h8"])
    D1, D2, _ = SG.diag_block(d / "diag" / "diag_runs.csv")
    D1 = D1.set_index("arm")
    ok["diag_rc"] = rc == 0
    ok["d1_h8_not_converged"] = bool(D1.loc["nom_h8", "not_converged"]) and not bool(D1.loc["nom_h1", "not_converged"])
    return d / "diag" / "diag_runs.csv"


def fake_probe(path, gap8=0.8, gap1=0.3, gapm=0.35):
    rows = []
    for arm, base in (("nom_h1", gap1), ("nom_h8", gap8), ("nom_h8m", gapm)):
        tag = {"nom_h1": "", "nom_h8": "_h8", "nom_h8m": "_h8m"}[arm]
        for s in SEEDS:
            run = f"track_cf_first_principles_nominal{tag}_B_s{s}"
            for feat in ("hidden", "input"):
                for tg in ("resid", "gap", "applied"):
                    v = base + 0.02 * (s - 102) + (0.1 if feat == "input" else 0)
                    rows.append(dict(arm=arm, seed=s, run=run, policy_sha256=f"sha_{run}", feature=feat, target=tg, scope="all", r2=v, rmse=0.1, sd_target=0.2, n_test=100, alpha=1.0))
                    for c in ACT_GRID[:3]:
                        rows.append(dict(arm=arm, seed=s, run=run, policy_sha256=f"sha_{run}", feature=feat, target=tg, scope=c, r2=v, rmse=0.1, sd_target=0.2, n_test=50, alpha=1.0))
    pd.DataFrame(rows).to_csv(path, index=False)


def fake_evals(root, thr8=70, group="val_p4", drop=None):
    for tag, thr0, rc in (("", 40, 0.02), ("_h8", thr8, 0.03)):
        for sim, eng in (("pyb", "PYB"), ("mj", "MJC"), ("cf", "first_principles")):
            rows = []
            for s in SEEDS:
                if drop and (tag, sim, s) == drop:
                    continue
                th = thr0 + (s - 102) * 2.5 + (2 if sim == "pyb" else 0); run = f"track_cf_first_principles_nominal{tag}_B_s{s}"
                for c in ACT_GRID:
                    d, t = grid_point(c); fly = 10 * d + t <= th
                    for i in range(20):
                        okk = fly or i < 2
                        rows.append(dict(source=f"cf/first_principles/nominal{tag}/s{s}", method="ppo_B" + tag, train_cond="nominal", run_id=run, seed=s,
                                         policy_sha256=f"sha_{run}", eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim=sim,
                                         target_engine=eng, cond=c, group=group, ep=f"{group}:{i}", init_seed=i, completed=okk, crash=not okk,
                                         steps=1000 if okk else 150, time_to_failure=np.nan if okk else 1.5, rmse_c=rc if okk else np.nan, max_err=0.1,
                                         rmse_pad=rc if okk else 0.9, rmse_pad05=rc, rmse_pre0=rc))
            p = Path(root, f"nom{tag or '_h1'}_{sim}"); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)


def t_stats(ok, diag_csv):
    def go(probe_kw=None, ev_kw=None, frozen_bad=False):
        d = Path(tempfile.mkdtemp()); fake_probe(d / "probe.csv", **(probe_kw or {})); fake_evals(d / "ev", **(ev_kw or {}))
        acts = [dict(arm=a, run=f"track_cf_first_principles_nominal{t}_B_s{s}", policy_sha256=f"sha_track_cf_first_principles_nominal{t}_B_s{s}")
                for a, t in (("nom_h1", ""), ("nom_h8", "_h8"), ("nom_h8m", "_h8m")) for s in SEEDS]
        if frozen_bad:
            acts[0]["policy_sha256"] = "khac"
        json.dump(dict(actors=acts), open(d / "fz.json", "w"))
        rc = SG.main(["--probe", str(d / "probe.csv"), "--evals", f"{d}/ev/*", "--diag", str(diag_csv), "--out", str(d / "st"), "--frozen", str(d / "fz.json")])
        dec = json.load(open(d / "st" / "G4_decision.json")) if rc == 0 else None
        return rc, dec, d / "st"
    rc, dec, out = go()
    ok["stats_ok_files"] = rc == 0 and all((out / f).exists() for f in ("G4_report.md", "G4_tests.csv", "G4_probe_grid.png", "G4_xsim_regions.png"))
    ok["mech_and_xsim_confirmed"] = dec["mechanism_supported"] and dec["xsim_replicated"] and dec["recommend_g4c"]
    T = pd.read_csv(out / "G4_tests.csv")
    ok["families"] = (T.family == "M").sum() == 2 and (T.family == "X").sum() == 2 and (T.family == "X0").sum() == 1
    _, dec2, _ = go(probe_kw=dict(gap8=0.35, gap1=0.35, gapm=0.35), ev_kw=dict(thr8=40))
    ok["null_not_confirmed"] = dec2["mechanism_supported"] is False and dec2["xsim_replicated"] is False
    ok["missing_actor_fail"] = go(ev_kw=dict(drop=("_h8", "mj", 103)))[0] == 1
    ok["wrong_split_fail"] = go(ev_kw=dict(group="test_p4"))[0] == 1
    ok["frozen_mismatch_fail"] = go(frozen_bad=True)[0] == 1


def main():
    ok = {}
    t_probe(ok); dcsv = t_diag(ok); t_stats(ok, dcsv)
    src = Path(PG.__file__).read_text(encoding="utf-8") + Path(SG.__file__).read_text(encoding="utf-8")
    ok["no_test_split_in_code"] = all(f'"{g}"' not in src for g in ("test_p4", "test_p5", "test_id")) and PG.GROUP == "val_p4"
    for k, v in ok.items():
        print(f"{k:26s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE test_g4: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
