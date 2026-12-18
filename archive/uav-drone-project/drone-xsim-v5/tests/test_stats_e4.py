"""Kiểm stats_e4 trên dữ liệu giả có hiệu ứng biết trước (không cần simulator)."""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from experiments import stats_e4 as S

MAIN = S.MAIN

def fake(d, rng):
    rows = []
    eff = dict(nominal=0.0, act_slow=0.05, act_none=0.0, drag_off=0.0, drag_x2=0.004, J_only_cf21b=0.01, kM_only_cf21b=0.02, sens_cf21b=0.03)
    xgap = {("pyb", "cf"): 0.02}
    for sim in MAIN:
        for seed in range(5):
            src = f"{sim}/{MAIN[sim]}/nominal/s{seed}"; base = 0.03 + 0.003 * seed
            for tgt in MAIN:
                for cond in (eff if tgt == sim else ("nominal", "act_slow", "kM_only_cf21b")):
                    for grp, n in (("val", 30), ("test_id", 30)):
                        for i in range(n):
                            v = base + eff[cond] + xgap.get((sim, tgt), 0) + rng.normal(0, 0.002)
                            rows.append(dict(source=src, policy_path="", target_sim=tgt, target_engine=MAIN[tgt], cond=cond, group=grp, ep=f"{grp}:{i}",
                                             init_seed=i, completed=True, crash=False, steps=1000, coverage=1.0, time_to_failure=np.nan,
                                             rmse_c=v, max_err=v * 2, rmse_pad=v, rmse_pad05=v))
    for k, x in pd.DataFrame(rows).groupby("cond"):
        Path(d, k).mkdir(parents=True, exist_ok=True); x.to_csv(Path(d, k, "eval_e4.csv"), index=False)

def main():
    d = Path(tempfile.mkdtemp()); fake(d / "ev", np.random.default_rng(1)); out = d / "st"
    S.main(["--evals", str(d / "ev" / "*"), "--out", str(out), "--select-top"])
    top = json.load(open(out / "E2_top.json")); R = pd.read_csv(out / "E2_sensitivity.csv"); E = pd.read_csv(out / "E1_matrix.csv")
    I = pd.read_csv(out / "E2_interaction.csv"); T = pd.read_csv(out / "E2b_transfer.csv")
    g = E[(E.metric == "rmse_pad") & (E.kind == "gap_vs_own") & (E.src_sim == "pyb") & (E.target_sim == "cf")]["mean"].iloc[0]
    ok = dict(top_is_act_slow_then_sens=top["TOP"] == ["act_slow", "sens_cf21b"], null_effect_ci_has_0=bool(((lambda r: (r.ci_lo <= 0) & (r.ci_hi >= 0))(R[(R.cond == "drag_off") & (R.group == "val") & (R.source == "pooled") & (R.metric == "d_rmse_pad")].iloc[0]))),
              gap_recovered=abs(g - 0.02) < 0.002, interaction_zero=bool(abs(I[I.group == "test_id"].interaction_rmse_pad.iloc[0]) < 0.002),
              e2c_flag=top["E2c_needed"] is True, e2b_rows=len(T) > 0, holm_present="p_holm" in R.columns)
    for k, v in ok.items(): print(f"{k:28s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_e4: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
