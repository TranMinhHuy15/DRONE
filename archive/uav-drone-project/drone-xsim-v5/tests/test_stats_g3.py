"""Kiểm stats_g3 trên dữ liệu giả có đáp án biết trước (không cần simulator).

Bay được ở (trễ d, τ) nếu 10·d + τ ≤ ngưỡng (seed thêm nhiễu ±5 vào ngưỡng). Gốc: h1 40, h8 70, drm 95 (bám kém hơn), oracle 95.
→ H1 xác nhận; oracle khả thi; khối pyb/mj có 3 điểm neo × 2 nhánh × 2 sim. Biến thể: h8 = h1 → không xác nhận; thiếu 1 seed → FAIL;
thiếu tập ở 1 điểm → FAIL; actor lệch danh sách chốt → FAIL.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_g3 as S
from xsim_core.conditions_e4 import ACT_GRID, ANCHORS, grid_point

ENG = {"cf": "first_principles", "pyb": "PYB", "mj": "MJC"}
BASE = {("nominal", ""): (40, 0.020), ("nominal", "_h8"): (70, 0.030), ("dr_act_meas", "_h8"): (95, 0.07), ("act_slow", "_h8"): (95, 0.06)}


def fake(root, arms=BASE, drop_seed=None, short_point=None):
    for (tc, tag), (thr, rc) in arms.items():
        for sim in ("cf", "pyb", "mj"):
            if sim != "cf" and (tc, tag) not in (("nominal", ""), ("nominal", "_h8")):
                continue
            rows = []
            for s in S.SEEDS:
                if drop_seed is not None and (tc, tag) == ("nominal", "_h8") and s == drop_seed:
                    continue
                th = thr + (s - 102) * 2.5; method = "ppo_B" + tag; run = f"track_cf_first_principles_{tc}{tag}_B_s{s}"
                conds = ACT_GRID if sim == "cf" else tuple(ANCHORS.values())
                for c in conds:
                    d, t = grid_point(c); fly = 10 * d + t <= th
                    n = 29 if short_point and (tc, tag, s, c) == short_point else 30
                    for i in range(n):
                        ok = fly or i < 3
                        rows.append(dict(source=f"cf/first_principles/{tc}{tag}/s{s}", method=method, train_cond=tc, run_id=run, seed=s,
                                         policy_sha256=f"sha_{run}", eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim=sim,
                                         target_engine=ENG[sim], cond=c, group="test_p4", ep=f"test_p4:{i}", init_seed=i, completed=ok, crash=not ok,
                                         steps=1000 if ok else 150, time_to_failure=np.nan if ok else 1.5, rmse_c=rc if ok else np.nan, max_err=0.1,
                                         rmse_pad=rc if ok else 0.9, rmse_pad05=rc, rmse_pre0=rc))
            p = Path(root, f"{tc}{tag}_{sim}"); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)


def frozen(path, arms=BASE, bad=False):
    acts = [dict(policy_sha256=f"sha_track_cf_first_principles_{tc}{tag}_B_s{s}") for (tc, tag) in arms for s in S.SEEDS]
    if bad:
        acts[0]["policy_sha256"] = "khac"
    json.dump(dict(actors=acts), open(path, "w"))


def run(d, fz=None):
    out = Path(d) / "st"; args = ["--evals", f"{d}/ev/*", "--out", str(out)] + (["--frozen", str(fz)] if fz else [])
    rc = S.main(args)
    return rc, (json.load(open(out / "G3_decision.json")) if rc == 0 else None), out


def main():
    ok = {}
    d = tempfile.mkdtemp(); fake(Path(d) / "ev"); fz = Path(d) / "fz.json"; frozen(fz); rc, dec, out = run(d, fz)
    ok["status_ok_files"] = rc == 0 and all((out / f).exists() for f in ("G3_report.md", "G3_grid.png", "G3_tests.csv", "G3_xsim_anchors.csv"))
    ok["h1_confirmed"] = dec["h1_confirmed"] is True
    ok["oracle_feasible"] = dec["oracle_feasible"] is True
    T = pd.read_csv(out / "G3_tests.csv")
    ok["families_3_3"] = (T.family == "primary").sum() == 3 and (T.family == "secondary").sum() == 3 and T.p_holm.notna().all()
    ok["p3_rmse_positive"] = T.iloc[2]["mean"] > 0
    X = pd.read_csv(out / "G3_xsim_anchors.csv"); ok["xsim_block"] = len(X) == 2 * 2 * 3 and (X.n_seeds == 5).all()
    d2 = tempfile.mkdtemp(); A = dict(BASE); A[("nominal", "_h8")] = (40, 0.02); fake(Path(d2) / "ev", A); _, x, _ = run(d2)
    ok["no_effect_not_confirmed"] = x["h1_confirmed"] is False
    d3 = tempfile.mkdtemp(); fake(Path(d3) / "ev", drop_seed=103); rc3, _, _ = run(d3); ok["missing_seed_fail"] = rc3 == 1
    d4 = tempfile.mkdtemp(); fake(Path(d4) / "ev", short_point=("nominal", "", 101, "g_d2_t15")); rc4, _, _ = run(d4); ok["short_point_fail"] = rc4 == 1
    fzb = Path(d) / "fzb.json"; frozen(fzb, bad=True); rc5, _, _ = run(d, fzb); ok["frozen_mismatch_fail"] = rc5 == 1
    for k, v in ok.items():
        print(f"{k:24s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_g3: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
