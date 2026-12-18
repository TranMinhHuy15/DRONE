"""G2: smoke đầu-cuối cho 3 nhánh mới (cần SB3 + Crazyflow → chạy trong ô kiểm của notebook G2).

python -m tests.test_g2_smoke --work <thư mục tạm>
Mỗi nhánh: train 20 480 bước → chọn checkpoint → nạp checkpoint thật → đánh giá 1 điểm lưới val_p4 (20 tập).
S1 dr_act_meas + N_H 8 : tên run …_dr_act_meas_h8_B_s9xx; method ppo_B_h8; val trên 4 góc hộp đo (per_point đủ 4); monitor ghi trễ ∈ {1,2}, τ ∈ [30,60] ms
S2 nominal + N_H 8 hover: tên …_nominal_h8m_…; method ppo_B_h8m; obs 53; nhãn nguồn nominal_h8m
S3 nominal + RPM        : tên …_nominal_h1r_…; method ppo_B_h1r; obs 29; nhãn nguồn nominal_h1r
"""
import argparse, glob, json, shutil, subprocess, sys
from pathlib import Path

CK = 20480
PY = [sys.executable, "-X", "utf8", "-u", "-m"]
ARMS = [("S1_dr_meas_h8", "dr_act_meas", ["--act-hist", "8"], "_h8", 53, "ppo_B_h8"),
        ("S2_hover_h8", "nominal", ["--act-hist", "8", "--hist-mode", "hover"], "_h8m", 53, "ppo_B_h8m"),
        ("S3_rpm", "nominal", ["--obs-rpm"], "_h1r", 29, "ppo_B_h1r")]


def sh(args):
    p = subprocess.run(PY + args, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(argv)
    import importlib.util
    miss = [m for m in ("torch", "stable_baselines3", "crazyflow") if importlib.util.find_spec(m) is None]
    if miss:
        print(f"GATE g2_smoke: FAIL — thiếu {miss} (cần SB3 + Crazyflow; chạy trong notebook G2)"); return False
    W = Path(a.work); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); ok = {}
    for i, (name, cond, extra, tag, od, method) in enumerate(ARMS):
        seed = 910 + i; run = f"track_cf_first_principles_{cond}{tag}_B_s{seed}"; rd = W / "runs" / run; logs = []
        rc1, l1 = sh(["experiments.train_track_e4", "--sim", "cf", "--cond", cond, "--seed", str(seed), "--ppo-config", "B", "--lr-horizon", "2000000",
                      "--level", "L2", "--ckpt-every", str(CK), "--steps", str(CK), "--out", str(W / "runs")] + extra); logs.append(l1)
        good = rc1 == 0 and rd.exists()
        if good:
            res = json.load(open(rd / "result.json")); m = res["meta"]
            good &= m["method"] == method and m["train_cond"] == cond
            if cond == "dr_act_meas":
                import pandas as pd
                M = pd.concat([pd.read_csv(f, skiprows=1) for f in glob.glob(str(rd / "monitor" / "*" / "*.csv"))])
                good &= set(M.dr_delay.unique()) <= {1, 2} and M.dr_tau.between(0.03 - 1e-9, 0.06 + 1e-9).all()
            rc2, l2 = sh(["experiments.select_ckpt", "--run-dir", str(rd), "--every", str(CK)]); logs.append(l2)
            good &= rc2 == 0
            if rc2 == 0:
                sel = json.load(open(rd / "select_ckpt.json"))
                from xsim_core.policy_io import NumpyPolicy
                pm = NumpyPolicy(str(rd / "policy_selected.npz")).meta
                good &= pm.get("method") == method
                if cond == "dr_act_meas":
                    v = json.load(open(rd / "val" / f"ckpt_{sel['selected']['step']}.json"))
                    good &= [p["cond"] for p in v.get("per_point", [])] == ["g_d1_t30", "g_d1_t60", "g_d2_t30", "g_d2_t60"]
            rc3, l3 = sh(["experiments.drive_io", "verify", str(rd)]); logs.append(l3)
            good &= rc3 == 0 and "GATE ckpt_load: PASS" in l3
            rc4, l4 = sh(["experiments.eval_e4", "--policies", str(rd / "policy_selected.npz"), "--sims", "cf", "--engines", "main",
                          "--groups", "val_p4", "--conds", "g_d1_t30", "--out", str(W / "ev" / name)]); logs.append(l4)
            good &= rc4 == 0
            if rc4 == 0:
                import pandas as pd
                X = pd.read_csv(W / "ev" / name / "eval_e4.csv")
                good &= len(X) == 20 and X.source.str.contains(f"/{cond}{tag}/s{seed}").all() and (X.method == method).all()
        ok[name] = bool(good)
        if not good:
            print(f"--- {name} lỗi:"); print("\n".join(x[-1500:] for x in logs))
    for k, v in ok.items():
        print(f"{k:20s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE g2_smoke: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
