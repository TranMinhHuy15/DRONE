"""Kiểm stats_p3 trên dữ liệu giả có hiệu ứng biết trước (không cần simulator).

Thiết kế: tại act_slow, RMSE nominal = base + 5 cm, oracle = base + 1 cm, DR = base + 2 cm → Gap ≈ 4 cm trên tập hoàn tất (Rec_DR RMSE_pad kiểm bằng tỉ số trung bình tính trực tiếp);
nominal rơi 6/30, oracle 0/30, DR 3/30 → Rec_DR(1 − completion) = 0,5. Tại act_none không có khoảng cách → Rec "không đo được".
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from experiments import stats_p3 as S

MAIN = {"pyb": "PYB", "mj": "MJC", "cf": "first_principles"}
TC = ("nominal", "act_slow", "act_none", "dr_act_common")
RM = {("nominal", "act_slow"): 0.05, ("act_slow", "act_slow"): 0.01, ("dr_act_common", "act_slow"): 0.02}
FAIL = {("nominal", "act_slow"): 6, ("dr_act_common", "act_slow"): 3}


def fake(d, rng, drop_seed=None):
    rows = []
    for tc in TC:
        for seed in range(5):
            if drop_seed is not None and tc == "dr_act_common" and seed == drop_seed:
                continue
            run = f"track_cf_first_principles_{tc}_B_s{seed}"; base = 0.03 + 0.003 * seed
            ident = dict(source=f"cf/first_principles/{tc}/s{seed}", method="ppo_B", train_cond=tc, run_id=run, seed=seed, policy_sha256=f"sha_{run}", eval_fp="fp")
            for sim in MAIN:
                conds = S.MAIN_CONDS + (S.GRID_EXTRA if sim == "cf" and tc in ("nominal", "dr_act_common") else ())
                groups = (("test_p3", 30), ("standard", 9)) if sim == "cf" else (("test_p3", 30),)
                for cond in conds:
                    for g, n in groups:
                        nf = FAIL.get((tc, cond), 0) if g == "test_p3" else 0
                        for i in range(n):
                            v = base + RM.get((tc, cond), 0.0) + rng.normal(0, 0.001); fail = i < nf
                            rows.append(dict(ident, policy_path=f"/x/{run}/policy_selected.npz", target_sim=sim, target_engine=MAIN[sim], cond=cond, group=g,
                                             ep=f"{g}:{i}", init_seed=i, completed=not fail, crash=fail, steps=1000, time_to_failure=3.0 if fail else np.nan,
                                             rmse_c=v, max_err=2 * v, rmse_pad=(0.5 if fail else v), rmse_pad05=v, rmse_pre0=v))
    for sim in MAIN:
        for cond in S.MAIN_CONDS + S.GRID_EXTRA:
            for i in range(30):
                rows.append(dict(source="mellinger_cmd100", method="mellinger_cmd100", train_cond="none", run_id="mellinger_cmd100", seed=-1,
                                 policy_sha256="mel", eval_fp="fp", policy_path="", target_sim=sim, target_engine=MAIN[sim], cond=cond, group="test_p3",
                                 ep=f"test_p3:{i}", init_seed=i, completed=True, crash=False, steps=1000, time_to_failure=np.nan, rmse_c=0.04,
                                 max_err=0.08, rmse_pad=0.04, rmse_pad05=0.04, rmse_pre0=0.04))
    D = pd.DataFrame(rows)
    for (tc, sim), x in D.groupby(["train_cond", "target_sim"]):
        p = Path(d, tc, sim); p.mkdir(parents=True, exist_ok=True); x.to_csv(p / "eval_e4.csv", index=False)
    return D


def main():
    ok = {}
    d = Path(tempfile.mkdtemp()); D = fake(d / "ev", np.random.default_rng(3)); out = d / "st"
    fr = d / "frozen.json"
    json.dump(dict(actors=[dict(run=r, policy_sha256=s) for r, s in D[D.method != "mellinger_cmd100"].groupby("run_id").policy_sha256.first().items()]), open(fr, "w"))
    rc = S.main(["--evals", str(d / "ev" / "*" / "*"), "--out", str(out), "--frozen", str(fr)])
    st = json.load(open(out / "STATS_P3_STATUS.json")); R = pd.read_csv(out / "P3_tests.csv"); REC = pd.read_csv(out / "P3_recovery.csv")
    rec = lambda sim, c, l: REC[(REC.target_sim == sim) & (REC.cond == c) & (REC.loss == l)].iloc[0]
    ok["status_ok"] = rc == 0 and st["status"] == "OK" and all(v.startswith("OK") for v in st["blocks"].values())
    ok["primary_4_holm"] = (R.family == "primary").sum() == 4 and R.p_holm.notna().all()
    ok["secondary_14"] = (R.family == "secondary").sum() == 14
    X = D[(D.target_sim == "cf") & (D.cond == "act_slow") & (D.group == "test_p3")].groupby("train_cond").rmse_pad.mean()
    want = (X["nominal"] - X["dr_act_common"]) / (X["nominal"] - X["act_slow"])   # tập rơi lấp 0,5 m nên khác 0,75 của riêng sai số bám
    r = rec("cf", "act_slow", "rmse_pad"); ok["rec_rmse_ratio_of_means"] = abs(r.rec_dr - want) < 1e-9 and bool(r.interpretable)
    r = rec("cf", "act_slow", "fail"); ok["rec_fail_0.5"] = abs(r.rec_dr - 0.5) < 1e-9 and bool(r.interpretable)
    r = rec("cf", "act_none", "rmse_pad"); ok["no_gap_not_interpretable"] = not bool(r.interpretable)
    p = R[(R.family == "primary") & (R.cond == "act_slow") & (R.loss == "fail")].iloc[0]; ok["primary_fail_-0.1"] = abs(p["mean"] + 0.1) < 1e-9
    ok["xsim_recovery_rows"] = set(REC.target_sim) == {"cf", "pyb", "mj"}
    # actor khác danh sách chốt → FAIL
    J = json.load(open(fr)); J["actors"][0]["policy_sha256"] = "khac"; json.dump(J, open(fr, "w"))
    ok["frozen_mismatch_fail"] = S.main(["--evals", str(d / "ev" / "*" / "*"), "--out", str(d / "st2"), "--frozen", str(fr)]) == 1
    # thiếu một seed DR → FAIL (không tính trên dữ liệu thiếu)
    d3 = Path(tempfile.mkdtemp()); fake(d3 / "ev", np.random.default_rng(3), drop_seed=2)
    ok["missing_seed_fail"] = S.main(["--evals", str(d3 / "ev" / "*" / "*"), "--out", str(d3 / "st")]) == 1
    for k, v in ok.items(): print(f"{k:28s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_p3: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
