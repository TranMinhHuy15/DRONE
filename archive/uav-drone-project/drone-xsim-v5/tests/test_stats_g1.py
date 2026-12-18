"""Kiểm stats_g1 trên dữ liệu giả có đáp án biết trước (không cần simulator).

Thiết kế: một actor "bay được" ở điểm (trễ d, τ) nếu 10·d + τ ≤ ngưỡng của nhánh: h1 = 40, h4 = 60, h8 = 85, h16 = 85 nhưng h16 bám kém
(rmse_c thật-đo +3 cm → không hợp lệ). → N_H* = 8, sàng lọc H1 đạt. Biến thể: h8 = h4 = 60 → hòa → chọn 4; thiếu điểm → FAIL; freeze lệch → FAIL.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_g1 as S
from xsim_core.conditions_e4 import ACT_GRID, grid_point

ARMS = [("nominal", 1, range(5), 40, 0.02), ("nominal", 4, range(2), 60, 0.022), ("nominal", 8, range(2), 85, 0.024), ("nominal", 16, range(2), 85, 0.05),
        ("dr_act_common", 1, range(5), 70, 0.05), ("act_slow", 8, range(2), 85, 0.06)]


def fake(d, arms=ARMS, drop=None):
    rows = []
    for tc, h, seeds, thr, rc in arms:
        for s in seeds:
            tcl = tc if h == 1 else f"{tc}_h{h}"; method = "ppo_B" + ("" if h == 1 else f"_h{h}")
            run = f"track_cf_first_principles_{tc}{'' if h == 1 else f'_h{h}'}_B_s{s}"
            for c in ACT_GRID:
                if drop and (tc, h, s, c) == drop:
                    continue
                dd, t = grid_point(c); fly = 10 * dd + t <= thr
                for i in range(20):
                    ok = fly or i < 4
                    rows.append(dict(source=f"cf/first_principles/{tcl}/s{s}", method=method, train_cond=tc, run_id=run, seed=s, policy_sha256=f"sha_{run}",
                                     eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim="cf", target_engine="first_principles", cond=c,
                                     group="val_p4", ep=f"val_p4:{i}", init_seed=i, completed=ok, crash=not ok, steps=1000 if ok else 200,
                                     time_to_failure=np.nan if ok else 2.0, rmse_c=rc if ok else np.nan, max_err=0.1, rmse_pad=rc if ok else 0.9,
                                     rmse_pad05=rc, rmse_pre0=rc))
    D = pd.DataFrame(rows)
    for (tc, m), x in D.groupby(["train_cond", "method"]):
        p = Path(d, f"{tc}_{m}"); p.mkdir(parents=True, exist_ok=True); x.to_csv(p / "eval_e4.csv", index=False)


def run(d):
    out = Path(d) / "st"; rc = S.main(["--evals", str(Path(d) / "ev" / "*"), "--out", str(out)])
    return rc, (json.load(open(out / "G1_decision.json")) if rc == 0 else None), out


def main():
    ok = {}
    d = tempfile.mkdtemp(); fake(Path(d) / "ev"); rc, dec, out = run(d)
    ok["status_ok"] = rc == 0 and (out / "G1_grid.png").exists() and (out / "G1_report.md").exists()
    ok["nh_star_8"] = dec["n_h_star"] == 8
    ok["h16_invalid_rmse"] = [c for c in dec["candidates"] if c["h"] == 16][0]["valid"] is False
    ok["screen_pass"] = dec["h1_screen_pass"] is True
    R = pd.read_csv(out / "G1_regions.csv")
    exp = lambda thr: sum(10 * grid_point(c)[0] + grid_point(c)[1] <= thr for c in ACT_GRID)
    ok["region_counts"] = set(R[R.arm == "nom_h1"].region) == {exp(40)} and set(R[R.arm == "nom_h8"].region) == {exp(85)}
    ok["oracle_reported"] = len(dec["oracle_slow"]) == 2 and dec["feasible_cf_native_d2"] is True
    # hòa → N_H nhỏ hơn
    arms = [a if a[1] != 8 else ("nominal", 8, range(2), 60, 0.022) for a in ARMS]
    d2 = tempfile.mkdtemp(); fake(Path(d2) / "ev", arms); _, dec2, _ = run(d2); ok["tie_smaller"] = dec2["n_h_star"] == 4
    # không cải thiện → sàng lọc không đạt
    arms = [a if a[0] != "nominal" or a[1] == 1 else ("nominal", a[1], range(2), 40, 0.02) for a in ARMS]
    d3 = tempfile.mkdtemp(); fake(Path(d3) / "ev", arms); _, dec3, _ = run(d3); ok["no_gain_fail_screen"] = dec3["h1_screen_pass"] is False
    # thiếu một điểm lưới → FAIL
    d4 = tempfile.mkdtemp(); fake(Path(d4) / "ev", drop=("nominal", 4, 1, "g_d3_t80")); rc4, _, _ = run(d4); ok["missing_point_fail"] = rc4 == 1
    # freeze lệch → FAIL
    fz = Path(d) / "fz.json"; json.dump(dict(n_h_star=16), open(fz, "w"))
    ok["freeze_mismatch_fail"] = S.main(["--evals", str(Path(d) / "ev" / "*"), "--out", str(Path(d) / "st2"), "--freeze", str(fz)]) == 1
    for k, v in ok.items():
        print(f"{k:24s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_g1: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
