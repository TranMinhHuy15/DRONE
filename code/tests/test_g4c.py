"""Kiểm G4c không cần simulator (đáp án biết trước):
 split   : test_p6 có mã riêng (10), không trùng split nào; sinh quỹ đạo được; eval_e4 KHÓA test_p6 khi không có --unlock-test-p6.
 resume  : check_or_write chấp nhận khác code_sha256 CHỈ khi đó là trường duy nhất khác và bản cũ đúng sha khai báo (ghi resume_log);
           khác thêm trường khác (seed) hoặc sai sha khai báo → vẫn dừng.
 stats   : 4 nhãn × 5 seed giả — cái giá thu hẹp + lợi ích còn → C1, C2 xác nhận; không đổi → C1 không xác nhận; thiếu seed → FAIL;
           actor lệch G4C_FROZEN → FAIL; dữ liệu test_p5 thay vì test_p6 → FAIL.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_g4c as SG
from xsim_core.conditions_e4 import ACT_GRID, grid_point

SEEDS = SG.SEEDS


def t_split(ok):
    from xsim_core.reference_e4 import SPLIT_CODE, sample
    v = list(SPLIT_CODE.values())
    ok["split_code_unique"] = SPLIT_CODE["test_p6"] == 10 and len(v) == len(set(v))
    from experiments.eval_e4 import GROUPS, LOCKED_GROUPS, episodes
    ok["test_p6_30_eps"] = len(episodes("test_p6")) == 30 and "test_p6" in LOCKED_GROUPS and GROUPS["test_p6"][2] == 30
    P6 = [sample("test_p6", i)(3.0)[0] for i in range(30)]
    others = [sample(g, i)(3.0)[0] for g in ("train", "val", "val_p4", "test_p4", "test_p5") for i in range(30)]
    ok["test_p6_new_refs"] = all(min(np.abs(np.asarray(x) - np.asarray(y)).max() for y in others) > 1e-9 for x in P6)
    from experiments import eval_e4
    d = tempfile.mkdtemp(); pol = Path(d) / "p.npz"
    rng = np.random.default_rng(0)
    np.savez(pol, W0=rng.normal(size=(64, 25)), b0=np.zeros(64), W1=rng.normal(size=(64, 64)), b1=np.zeros(64), W2=rng.normal(size=(4, 64)), b2=np.zeros(4),
             obs_mean=np.zeros(25), obs_var=np.ones(25), clip_obs=np.array(10.0), epsilon=np.array(1e-8), n_layers=np.array(3),
             meta=np.array(json.dumps(dict(sim="cf", engine="first_principles", seed=0, cond="nominal", method="ppo_B", act_hist=1))))
    try:
        rc = eval_e4.main(["--policies", str(pol), "--sims", "cf", "--engines", "main", "--groups", "test_p6", "--conds", "g_d1_t30", "--out", str(Path(d) / "ev")])
    except SystemExit as e:
        rc = e.code
    ok["test_p6_locked"] = rc not in (0, None) and not (Path(d) / "ev" / "eval_e4.csv").exists()


def t_resume(ok):
    from xsim_core.provenance import check_or_write
    base = dict(code_sha256="OLD", sim="cf", config="c", engine="e", action="cmd", seed=1, n_envs=4, plant={}, env={}, ppo={}, normalization={},
                versions={"a": 1}, sim_source={})
    def go(new, acc):
        d = Path(tempfile.mkdtemp()); json.dump(base, open(d / "fingerprint.json", "w"))
        try:
            check_or_write(d, new, resuming=True, accept_code_from=acc)
            log = (d / "resume_log.jsonl").read_text()
            return True, log
        except RuntimeError:
            return False, ""
    good, log = go(dict(base, code_sha256="NEW"), "OLD")
    ok["accept_code_only"] = good and "code_change_accepted" in log and '"NEW"' in log
    ok["reject_without_flag"] = not go(dict(base, code_sha256="NEW"), None)[0]
    ok["reject_wrong_sha"] = not go(dict(base, code_sha256="NEW"), "OTHER")[0]
    ok["reject_other_field"] = not go(dict(base, code_sha256="NEW", seed=2), "OLD")[0]
    ok["same_code_no_flag_ok"] = go(dict(base), None)[0]


def fake(root, rmse, reg, group="test_p6", drop=None, frozen_bad=False):
    """rmse[label] (m), reg[label] (ngưỡng 'độ chậm' bay được) → eval CSV mỗi nhãn + G4C_FROZEN."""
    acts = []
    for lb in SG.LABELS:
        rows = []
        tag = "_h8" if "_h8_" in lb else ""
        for s in SEEDS:
            if drop == (lb, s):
                continue
            run = f"track_cf_first_principles_nominal{tag}_B_s{s}"; sha = f"sha_{lb}_{s}"
            acts.append(dict(label=lb, arm=lb[:-3], budget=lb[-2:], run=run, policy_sha256=("khac" if frozen_bad and lb == "nom_h8_2M" and s == 100 else sha),
                             selected_step=1_800_000 if lb.endswith("2M") else 1_003_520))
            th = reg[lb] + (s - 102) * 2 + (5 * (s % 2) if "_h8_" in lb else 0)   # hiệu thay đổi theo seed (t xác định)
            for c in ACT_GRID:
                d, t = grid_point(c); fly = 10 * d + t <= th
                for i in range(30):
                    okk = fly or i < 2
                    rmse_v = rmse[lb] * (1 + 0.05 * (s - 102)) if okk else np.nan
                    rows.append(dict(source=f"cf/first_principles/nominal{tag}/s{s}", method="ppo_B" + tag, train_cond="nominal", run_id=run, seed=s,
                                     policy_sha256=sha, eval_fp="fp", policy_path=f"/x/{lb}/{run}/policy_selected.npz", target_sim="cf",
                                     target_engine="first_principles", cond=c, group=group, ep=f"{group}:{i}", init_seed=i, completed=okk, crash=not okk,
                                     steps=1000 if okk else 150, time_to_failure=np.nan if okk else 1.5, rmse_c=rmse_v, max_err=0.1,
                                     rmse_pad=rmse_v if okk else 0.9, rmse_pad05=rmse_v, rmse_pre0=rmse_v))
        p = Path(root, "eval", lb); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)
    json.dump(dict(actors=acts), open(Path(root) / "G4C_FROZEN.json", "w"))


def t_stats(ok):
    def go(rmse, reg, **kw):
        d = Path(tempfile.mkdtemp()); fake(d, rmse, reg, **kw)
        rc = SG.main(["--evals", str(d / "eval"), "--frozen", str(d / "G4C_FROZEN.json"), "--out", str(d / "st")])
        return rc, (json.load(open(d / "st" / "G4C_decision.json")) if rc == 0 else None), d / "st"
    REG = dict(nom_h1_1M=40, nom_h8_1M=70, nom_h1_2M=40, nom_h8_2M=70)
    rc, dec, out = go(dict(nom_h1_1M=0.023, nom_h8_1M=0.056, nom_h1_2M=0.020, nom_h8_2M=0.030), REG)
    ok["effect_confirmed"] = rc == 0 and dec["c1_cost_reduced"] and dec["c2_benefit_kept"] and abs(dec["cost_1M_cm"] - 3.3) < 0.2
    ok["files"] = all((out / f).exists() for f in ("G4C_report.md", "G4C_tests.csv", "G4C_budget.png", "G4C_regions.csv"))
    T = pd.read_csv(out / "G4C_tests.csv"); ok["families"] = (T.family == "primary").sum() == 2 and (T.family == "secondary").sum() == 3
    rc, dec, _ = go(dict(nom_h1_1M=0.023, nom_h8_1M=0.056, nom_h1_2M=0.023, nom_h8_2M=0.056), dict(REG, nom_h8_2M=40))
    ok["null_not_confirmed"] = rc == 0 and not dec["c1_cost_reduced"] and not dec["c2_benefit_kept"]
    R0 = dict(nom_h1_1M=0.023, nom_h8_1M=0.056, nom_h1_2M=0.020, nom_h8_2M=0.030)
    ok["missing_seed_fail"] = go(R0, REG, drop=("nom_h8_2M", 103))[0] == 1
    ok["frozen_mismatch_fail"] = go(R0, REG, frozen_bad=True)[0] == 1
    ok["wrong_split_fail"] = go(R0, REG, group="test_p5")[0] == 1


def main():
    ok = {}
    t_split(ok); t_resume(ok); t_stats(ok)
    for k, v in ok.items():
        print(f"{k:24s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE test_g4c: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
