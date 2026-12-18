"""Kiểm G5 không cần simulator (đáp án biết trước):
 split : test_p7 mã riêng (11), 30 tập, KHÓA; quỹ đạo khác mọi split đã dùng.
 stats : dữ liệu giả 6 N_H × 5 seed —
   (a) có quy luật: ô bay được khi T_eff ≤ 15 + (6 ± 0,8)·N_H (ms) → W* tăng theo T_eff, completion tăng theo N_H → P1, P2 xác nhận;
   (b) không quy luật: ngưỡng không phụ thuộc N_H → W* hằng → P1, P2 KHÔNG xác nhận (không lỗi);
   (c) thiếu seed / actor lệch G5_FROZEN / nhãn trộn N_H / sai split → FAIL.
 tay   : W* và ρ của (a) khớp tính tay trên lưới.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import stats_g5 as SG
from xsim_core.conditions_e4 import ACT_GRID, grid_point

SEEDS, NS = SG.SEEDS, SG.NS


def thr(law, n, s):
    return ((15 + (6 + 0.4 * (s - 102)) * n) if law else 35) + (s - 102) * 0.5   # độ dốc khác nhau theo seed


def fake(root, law=True, group="test_p7", drop=None, frozen_bad=False, wrong_h=False):
    acts = []
    for n in NS:
        lb = f"nom_h{n}"; tag = "" if n == 1 else f"_h{n}"
        rows = []
        for s in SEEDS:
            if drop == (n, s):
                continue
            mtag = "_h16" if (wrong_h and n == 12 and s == 100) else tag
            run = f"track_cf_first_principles_nominal{tag}_B_s{s}"; sha = f"sha_{n}_{s}"
            acts.append(dict(label=lb, arm=lb, N=n, run=run, policy_sha256="khac" if (frozen_bad and n == 4 and s == 101) else sha))
            for c in ACT_GRID:
                fly = SG.t_eff(c) <= thr(law, n, s)
                for i in range(30):
                    okk = fly or i < 2
                    v = 0.02 + 0.002 * n if okk else np.nan
                    rows.append(dict(source=f"cf/first_principles/nominal{mtag}/s{s}", method="ppo_B" + mtag, train_cond="nominal", run_id=run, seed=s,
                                     policy_sha256=sha, eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim="cf",
                                     target_engine="first_principles", cond=c, group=group, ep=f"{group}:{i}", init_seed=i, completed=okk, crash=not okk,
                                     steps=1000 if okk else 150, time_to_failure=np.nan if okk else 1.5, rmse_c=v, max_err=0.1,
                                     rmse_pad=v if okk else 0.9, rmse_pad05=v, rmse_pre0=v))
        p = Path(root, "eval", lb); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)
    json.dump(dict(actors=acts), open(Path(root) / "G5_FROZEN.json", "w"))


def go(**kw):
    d = Path(tempfile.mkdtemp()); fake(d, **kw)
    rc = SG.main(["--evals", str(d / "eval"), "--frozen", str(d / "G5_FROZEN.json"), "--out", str(d / "st")])
    return rc, (json.load(open(d / "st" / "G5_decision.json")) if rc == 0 else None), d / "st"


def main():
    ok = {}
    from xsim_core.reference_e4 import SPLIT_CODE, sample
    from experiments.eval_e4 import GROUPS, LOCKED_GROUPS, episodes
    v = list(SPLIT_CODE.values())
    ok["split_p7"] = SPLIT_CODE["test_p7"] == 11 and len(v) == len(set(v)) and "test_p7" in LOCKED_GROUPS and len(episodes("test_p7")) == 30
    P7 = [sample("test_p7", i)(3.0)[0] for i in range(30)]
    others = [sample(g, i)(3.0)[0] for g in ("train", "val", "val_p4", "test_p4", "test_p5", "test_p6") for i in range(30)]
    ok["p7_new_refs"] = all(min(np.abs(np.asarray(x) - np.asarray(y)).max() for y in others) > 1e-9 for x in P7)
    rc, dec, out = go(law=True)
    ok["law_confirmed"] = rc == 0 and dec["p1_window_law"] and dec["p2_dose_response"]
    # tính tay W* cho dữ liệu (a): ngưỡng TB 5 seed = 15 + 6N (offset seed đối xứng; completion TB ≥ 0,9 ⇔ ≥ 3/5 seed bay + 2/30 tập rơi)
    W = pd.read_csv(out / "G5_wstar.csv").set_index("cond")
    hand = {}
    for c in ACT_GRID:
        te = SG.t_eff(c); cand = []
        for n in NS:
            frac = np.mean([1.0 if te <= thr(True, n, s) else 2 / 30 for s in SEEDS])
            if frac >= 0.9: cand.append(n)
        hand[c] = min(cand) if cand else np.nan
    ok["wstar_matches_hand"] = all((np.isnan(hand[c]) and np.isnan(W.loc[c, "W_star"])) or hand[c] == W.loc[c, "W_star"] for c in ACT_GRID)
    info = {c: w for c, w in hand.items() if np.isfinite(w)}
    rho_hand = spearmanr([SG.t_eff(c) for c in info], list(info.values())).correlation
    ok["rho_matches_hand"] = abs(rho_hand - dec["rho_law"]) < 1e-9
    ok["files"] = all((out / f).exists() for f in ("G5_report.md", "G5_tests.csv", "G5_wstar_grid.png", "G5_dose.png", "G5_by_N.csv"))
    rc, dec, _ = go(law=False)
    ok["null_not_confirmed"] = rc == 0 and not dec["p1_window_law"] and not dec["p2_dose_response"]
    ok["missing_seed_fail"] = go(drop=(12, 103))[0] == 1
    ok["frozen_mismatch_fail"] = go(frozen_bad=True)[0] == 1
    ok["wrong_h_fail"] = go(wrong_h=True)[0] == 1
    ok["wrong_split_fail"] = go(group="test_p6")[0] == 1
    for k, v in ok.items():
        print(f"{k:22s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE test_g5: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
