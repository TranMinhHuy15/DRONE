"""Định danh actor và resume của eval_e4 (duyệt partner 28/11, mục B). Cần PyBullet (pyb); actor là mạng ngẫu nhiên tạo tại chỗ.

R1 chạy lần đầu → đủ dòng; mỗi dòng có method, train_cond, run_id, seed, policy_sha256, eval_fp, term_reason, rmse_pre
R2 chạy lại cùng actor, cùng cấu hình → không thêm dòng (resume hợp lệ)
R3 đổi actor (khác trọng số) nhưng giữ sim/seed/điều kiện (cùng nhãn source) → exit 2, không ghi thêm
R4 cùng actor nhưng đổi điều kiện plant → eval_fp khác (không thể bị coi là cùng kết quả)
R5 CSV định dạng cũ (không có cột định danh) → exit 2
R6 Mellinger có policy_sha256 (gain + mã controller) và method riêng
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import eval_e4 as EV


def fake_actor(path, seed, meta):
    rng = np.random.default_rng(seed); dims = [25, 16, 16, 4]; arrs = {}
    for i in range(3):
        arrs[f"W{i}"] = rng.normal(0, 0.05, (dims[i + 1], dims[i])); arrs[f"b{i}"] = np.zeros(dims[i + 1])
    arrs.update(obs_mean=np.zeros(25), obs_var=np.ones(25), clip_obs=np.array(10.0), epsilon=np.array(1e-8), n_layers=np.array(3),
                meta=np.array(json.dumps(meta)))
    Path(path).parent.mkdir(parents=True, exist_ok=True); np.savez(path, **arrs); return str(path)


def main():
    T = Path(tempfile.mkdtemp()); ok = {}
    meta = dict(sim="pyb", engine="PYB", seed=0, cond="nominal", level="L2", run="track_pyb_PYB_nominal_B_s0")
    p1 = fake_actor(T / "a" / "track_pyb_PYB_nominal_B_s0" / "policy_selected.npz", 1, meta)
    p2 = fake_actor(T / "b" / "track_pyb_PYB_nominal_B_s0" / "policy_selected.npz", 2, meta)
    out = T / "ev"; args = ["--sims", "pyb", "--groups", "dev", "--out", str(out)]
    rc1 = EV.main(["--policies", p1, "--mellinger", *args]); D1 = pd.read_csv(out / "eval_e4.csv")
    cols = {"method", "train_cond", "run_id", "seed", "policy_sha256", "eval_fp", "term_reason", "rmse_pre", "act_sat_frac", "da_rms", "omega_max"}
    ok["R1_first_run_has_identity"] = rc1 == 0 and len(D1) == 6 and cols <= set(D1.columns) and set(D1.method) == {"ppo_B", "mellinger_cmd100"}
    rc2 = EV.main(["--policies", p1, "--mellinger", *args]); D2 = pd.read_csv(out / "eval_e4.csv")
    ok["R2_resume_same_actor_no_new_rows"] = rc2 == 0 and len(D2) == len(D1)
    rc3 = EV.main(["--policies", p2, *args]); D3 = pd.read_csv(out / "eval_e4.csv")
    ok["R3_swapped_actor_refused"] = rc3 == 2 and len(D3) == len(D1)
    out4 = T / "ev4"; EV.main(["--policies", p1, "--sims", "pyb", "--groups", "dev", "--conds", "act_slow", "--out", str(out4)])
    D4 = pd.read_csv(out4 / "eval_e4.csv")
    ok["R4_plant_change_changes_fp"] = set(D4.eval_fp).isdisjoint(set(D1[D1.method == "ppo_B"].eval_fp))
    out5 = T / "ev5"; out5.mkdir(); D1.drop(columns=["policy_sha256", "eval_fp"]).to_csv(out5 / "eval_e4.csv", index=False)
    ok["R5_legacy_csv_refused"] = EV.main(["--policies", p1, "--sims", "pyb", "--groups", "dev", "--out", str(out5)]) == 2
    mel = D1[D1.method == "mellinger_cmd100"]
    ok["R6_mellinger_identity"] = len(mel) == 3 and mel.policy_sha256.str.len().eq(64).all() and (mel.seed == -1).all()
    for k, v in ok.items():
        print(f"{k:36s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE eval_identity: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
