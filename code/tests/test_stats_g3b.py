"""Kiểm stats_g3b trên dữ liệu giả có đáp án biết trước (không cần simulator) + khóa split test_p5.

Bay được ở (trễ d, τ) nếu 10·d + τ ≤ ngưỡng (seed thêm nhiễu). Gốc: h1 40, h8 70, h8m 45 → H2 xác nhận.
Biến thể: h8m = h8 → không xác nhận; thiếu 1 seed h8m → FAIL; thiếu tập ở 1 điểm → FAIL; actor lệch danh sách chốt → FAIL;
dữ liệu test_p4 (không phải test_p5) → FAIL. Split: test_p5 khác nội dung mọi split cũ; eval_e4 khóa test_p5.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_g3b as S
from xsim_core.conditions_e4 import ACT_GRID, grid_point

BASE = {"": (40, 0.020), "_h8": (70, 0.030), "_h8m": (45, 0.025)}


def fake(root, arms=BASE, drop=None, short_point=None, group="test_p5"):
    for tag, (thr, rc) in arms.items():
        rows = []
        for s in S.SEEDS:
            if drop and (tag, s) == drop:
                continue
            th = thr + (s - 102) * 2.5; run = f"track_cf_first_principles_nominal{tag}_B_s{s}"
            for c in ACT_GRID:
                d, t = grid_point(c); fly = 10 * d + t <= th
                n = 29 if short_point and (tag, s, c) == short_point else 30
                for i in range(n):
                    ok = fly or i < 3
                    rows.append(dict(source=f"cf/first_principles/nominal{tag}/s{s}", method="ppo_B" + tag, train_cond="nominal", run_id=run, seed=s,
                                     policy_sha256=f"sha_{run}", eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim="cf",
                                     target_engine="first_principles", cond=c, group=group, ep=f"{group}:{i}", init_seed=i, completed=ok, crash=not ok,
                                     steps=1000 if ok else 150, time_to_failure=np.nan if ok else 1.5, rmse_c=rc if ok else np.nan, max_err=0.1,
                                     rmse_pad=rc if ok else 0.9, rmse_pad05=rc, rmse_pre0=rc))
        p = Path(root, f"nom{tag or '_h1'}_cf"); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)


def frozen(path, bad=False):
    acts = [dict(policy_sha256=f"sha_track_cf_first_principles_nominal{tag}_B_s{s}") for tag in BASE for s in S.SEEDS]
    if bad:
        acts[0]["policy_sha256"] = "khac"
    json.dump(dict(actors=acts), open(path, "w"))


def run(d, fz=None):
    out = Path(d) / "st"; rc = S.main(["--evals", f"{d}/ev/*", "--out", str(out)] + (["--frozen", str(fz)] if fz else []))
    return rc, (json.load(open(out / "G3B_decision.json")) if rc == 0 else None), out


def main():
    ok = {}
    d = tempfile.mkdtemp(); fake(Path(d) / "ev"); fz = Path(d) / "fz.json"; frozen(fz); rc, dec, out = run(d, fz)
    ok["status_ok_files"] = rc == 0 and all((out / f).exists() for f in ("G3B_report.md", "G3B_grid.png", "G3B_tests.csv", "G3B_regions.csv"))
    ok["h2_confirmed"] = dec["h2_confirmed"] is True
    T = pd.read_csv(out / "G3B_tests.csv")
    ok["families_2_3"] = (T.family == "primary").sum() == 2 and (T.family == "secondary").sum() == 3 and T.p_holm.notna().all()
    ok["q1_is_h8_minus_h8m"] = "nom_h8 − nom_h8m" in T.iloc[0].comparison and T.iloc[0]["mean"] > 0
    R = pd.read_csv(out / "G3B_regions.csv"); ok["three_arms"] = sorted(R.arm.unique()) == ["nom_h1", "nom_h8", "nom_h8m"]
    d2 = tempfile.mkdtemp(); A = dict(BASE); A["_h8m"] = (70, 0.03); fake(Path(d2) / "ev", A); _, x, _ = run(d2)
    ok["no_effect_not_confirmed"] = x["h2_confirmed"] is False
    d3 = tempfile.mkdtemp(); fake(Path(d3) / "ev", drop=("_h8m", 103)); rc3, _, _ = run(d3); ok["missing_seed_fail"] = rc3 == 1
    d4 = tempfile.mkdtemp(); fake(Path(d4) / "ev", short_point=("_h8", 101, "g_d2_t15")); rc4, _, _ = run(d4); ok["short_point_fail"] = rc4 == 1
    fzb = Path(d) / "fzb.json"; frozen(fzb, bad=True); rc5, _, _ = run(d, fzb); ok["frozen_mismatch_fail"] = rc5 == 1
    d6 = tempfile.mkdtemp(); fake(Path(d6) / "ev", group="test_p4"); rc6, _, _ = run(d6); ok["wrong_split_fail"] = rc6 == 1
    # split test_p5: khác nội dung mọi split cũ; eval_e4 khóa
    from xsim_core.reference_e4 import split_fingerprint
    fps = {s: split_fingerprint(s, 20) for s in ("val", "test_id", "test_p3", "val_p4", "test_p4", "test_p5")}
    ok["test_p5_distinct"] = len(set(fps.values())) == len(fps)
    from experiments.eval_e4 import GROUPS, LOCKED_GROUPS
    ok["test_p5_locked"] = "test_p5" in LOCKED_GROUPS and GROUPS["test_p5"][2] == 30
    for k, v in ok.items():
        print(f"{k:24s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_g3b: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
