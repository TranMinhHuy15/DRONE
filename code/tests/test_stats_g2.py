"""Kiểm stats_g2 trên dữ liệu giả có đáp án biết trước (không cần simulator).

Một actor bay được ở (trễ d, τ) nếu 10·d + τ ≤ ngưỡng nhánh. Kịch bản gốc: h1 40, h8 85, h8 hover 40 (= h1 → D1 đạt, không trôi),
RPM 60 (hợp lệ, vùng < h8), DR đo + h8: ngưỡng 85 nhưng ô (2, 60) = 80 ≤ 85 → 3 điểm neo đạt, rmse_c bằng h8 → D2 đạt → G3 = drm_h8.
Biến thể: hover = h8 (D1 không đạt); DR đo bám kém +2 cm (D2 không đạt → nom_h8); RPM vùng lớn + chính xác (→ nom_h1r); thiếu nhánh → FAIL;
cùng tập ở hai thư mục → FAIL.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_g2 as S
from xsim_core.conditions_e4 import ACT_GRID, grid_point

BASE = {("nominal", ""): (range(5), 40, 0.02), ("nominal", "_h8"): (range(2), 85, 0.025), ("nominal", "_h8m"): (range(2), 40, 0.02),
        ("nominal", "_h1r"): (range(2), 60, 0.022), ("dr_act_meas", "_h8"): (range(2), 85, 0.025), ("dr_act_common", ""): (range(5), 50, 0.05),
        ("act_slow", "_h8"): (range(2), 90, 0.06)}
G2_ARMS = {("nominal", "_h8m"), ("nominal", "_h1r"), ("dr_act_meas", "_h8")}


def fake(root, arms=BASE, dup=False):
    for (tc, tag), (seeds, thr, rc) in arms.items():
        rows = []
        for s in seeds:
            method = "ppo_B" + tag; run = f"track_cf_first_principles_{tc}{tag}_B_s{s}"
            for c in ACT_GRID:
                d, t = grid_point(c); fly = 10 * d + t <= thr
                for i in range(20):
                    ok = fly or i < 3
                    rows.append(dict(source=f"cf/first_principles/{tc}{tag}/s{s}", method=method, train_cond=tc, run_id=run, seed=s, policy_sha256=f"sha_{run}",
                                     eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim="cf", target_engine="first_principles", cond=c,
                                     group="val_p4", ep=f"val_p4:{i}", init_seed=i, completed=ok, crash=not ok, steps=1000 if ok else 150,
                                     time_to_failure=np.nan if ok else 1.5, rmse_c=rc if ok else np.nan, max_err=0.1, rmse_pad=rc if ok else 0.9,
                                     rmse_pad05=rc, rmse_pre0=rc))
        stage = "g2" if (tc, tag) in G2_ARMS else "g1"
        p = Path(root, stage, f"{tc}{tag}"); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)
        if dup and (tc, tag) == ("nominal", "_h8"):
            q = Path(root, "g2", "copy_h8"); q.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(q / "eval_e4.csv", index=False)


def run(root):
    out = Path(root) / "st"; rc = S.main(["--evals", f"{root}/g2/*,{root}/g1/*", "--out", str(out)])
    return rc, (json.load(open(out / "G2_decision.json")) if rc == 0 else None), out


def variant(chg):
    A = dict(BASE); A.update(chg); return A


def main():
    ok = {}
    d = tempfile.mkdtemp(); fake(d); rc, dec, out = run(d)
    ok["status_ok_files"] = rc == 0 and all((out / f).exists() for f in ("G2_report.md", "G2_grid.png", "G2_regions.csv"))
    ok["D1_pass_no_drift"] = dec["D1_info"]["pass_"] and dec["D1_info"]["no_drift"]
    ok["D2_pass"] = dec["D2_dr_meas"]["pass_"]
    ok["D3_valid"] = dec["D3_rpm"]["valid"]
    ok["g3_drm"] = dec["g3_config"] == "drm_h8"
    d2 = tempfile.mkdtemp(); fake(d2, variant({("nominal", "_h8m"): (range(2), 85, 0.025)})); _, x, _ = run(d2)
    ok["D1_fail_when_hover_equal"] = x["D1_info"]["pass_"] is False
    d3 = tempfile.mkdtemp(); fake(d3, variant({("dr_act_meas", "_h8"): (range(2), 85, 0.045)})); _, x, _ = run(d3)
    ok["D2_precision_fail_to_h8"] = x["D2_dr_meas"]["pass_"] is False and x["D2_dr_meas"]["anchors_ok"] and x["g3_config"] == "nom_h8"
    d4 = tempfile.mkdtemp(); fake(d4, variant({("dr_act_meas", "_h8"): (range(2), 70, 0.025), ("nominal", "_h1r"): (range(2), 90, 0.022)})); _, x, _ = run(d4)
    ok["rpm_chosen"] = x["D2_dr_meas"]["anchors_ok"] is False and x["g3_config"] == "nom_h1r"
    d5 = tempfile.mkdtemp(); A = dict(BASE); A.pop(("nominal", "_h1r")); fake(d5, A); rc5, _, _ = run(d5)
    ok["missing_arm_fail"] = rc5 == 1
    d6 = tempfile.mkdtemp(); fake(d6, dup=True); rc6, _, _ = run(d6)
    ok["duplicate_eval_fail"] = rc6 == 1
    for k, v in ok.items():
        print(f"{k:26s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_g2: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
