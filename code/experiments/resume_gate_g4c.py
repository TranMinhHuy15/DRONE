"""G4c (11/12 [SAU G4]): cổng TRƯỚC khi train tiếp một run G3 (1M → 2M) bằng code mới.

python -m experiments.resume_gate_g4c --run-dir <bản sao run G3 trong G4C> [--step 1003520] [--rmse-tol 0.001]

Code đã đổi từ G3 (thêm split/probe/thống kê), nên fingerprint khác ở code_sha256. Trước khi cho phép resume (--accept-code-from),
cổng này chứng minh bằng HÀNH VI rằng code mới tái lập đúng run cũ:
  A. Xuất lại actor từ ckpt_<step>.zip + vecnorm_<step>.pkl bằng code mới → mọi mảng (W, b, obs_mean, obs_var, …) BẰNG ĐÚNG policy.npz G3
     (policy.npz G3 xuất từ mô hình cuối = ckpt_<step>).
  B. Chạy lại 30 tập val của ckpt <step> trên điều kiện train bằng code mới → completion TỪNG TẬP trùng val/ckpt_<step>.json G3 và
     |Δ RMSE_pad TB| ≤ rmse_tol (mặc định 1 mm; dung sai cho khác biệt dấu phẩy động giữa máy CPU).
  C. fingerprint.json cũ chỉ khác fingerprint mới ở code_sha256 (các trường khác — sim, plant, env, ppo, chuẩn hóa, phiên bản, nguồn sim — khớp).
Đạt cả ba → ghi RESUME_GATE.json (ok=true, code_old) và in GATE; không đạt → exit 1 (notebook dừng, không train).
"""
from __future__ import annotations

import argparse, json, sys, tempfile
from pathlib import Path

import numpy as np


def arrays(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files if k != "meta"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--step", type=int, default=1_003_520)
    ap.add_argument("--rmse-tol", type=float, default=1e-3)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from envs.track_env_e4 import TrackEnvE4, obs_kw
    from experiments.eval_e4 import eval_group
    from experiments.train_track_e4 import NORM, ppo_config
    from xsim_core.policy_io import NumpyPolicy, export_sb3
    from xsim_core.provenance import diff_fingerprint, make_fingerprint

    rd = Path(a.run_dir); cfg = json.load(open(rd / "config.json")); n = a.step
    okw = obs_kw(cfg); level = cfg.get("level", "L2"); cond = cfg.get("cond", "nominal")
    res = dict(run=rd.name, step=n)
    # A. xuất lại actor
    venv = DummyVecEnv([lambda: TrackEnvE4(cfg["sim"], cfg["engine"], cond=cond, level=level, **okw)])
    vn = VecNormalize.load(str(rd / f"vecnorm_{n}.pkl"), venv); vn.training = False; vn.norm_reward = False
    model = PPO.load(str(rd / f"ckpt_{n}.zip"), device="cpu")
    tmp = Path(tempfile.mkdtemp()) / "re.npz"
    export_sb3(model, vn, tmp, dict(run=rd.name, ckpt=n)); venv.close()
    A, B = arrays(tmp), arrays(rd / "policy.npz")
    res["A_keys_equal"] = set(A) == set(B)
    res["A_max_abs_diff"] = float(max(np.max(np.abs(np.asarray(A[k], float) - np.asarray(B[k], float))) for k in A if k in B))
    res["A_ok"] = bool(res["A_keys_equal"] and res["A_max_abs_diff"] == 0.0)
    # B. chạy lại val
    old = json.load(open(rd / "val" / f"ckpt_{n}.json"))
    env = TrackEnvE4(cfg["sim"], cfg["engine"], cond=cond, level=level, **okw)
    try:
        rows = eval_group(env, NumpyPolicy(tmp), "val")
    finally:
        env.close()
    oe = old["episodes"]
    res["B_n"] = [len(rows), len(oe)]
    res["B_completed_same"] = bool(len(rows) == len(oe) and all(bool(r["completed"]) == bool(o["completed"]) for r, o in zip(rows, oe)))
    res["B_rmse_pad_new_old"] = [float(np.mean([r["rmse_pad"] for r in rows])), float(old["rmse_pad"])]
    res["B_ok"] = bool(res["B_completed_same"] and abs(res["B_rmse_pad_new_old"][0] - res["B_rmse_pad_new_old"][1]) <= a.rmse_tol)
    # C. fingerprint chỉ khác code
    fo = json.load(open(rd / "fingerprint.json"))
    probe = TrackEnvE4(cfg["sim"], cfg["engine"], **cfg["env_kw"])          # đúng kwargs lúc train (config.json), dựng bằng code MỚI
    env_desc, plant, engine = probe.describe(), probe.adapter.describe(), probe.adapter.engine; probe.close()
    _, desc = ppo_config((cfg.get("ppo") or {}).get("config", "B"), int(((cfg.get("ppo") or {}).get("lr_schedule") or {}).get("horizon", 2_000_000)))
    fn = make_fingerprint(cfg["sim"], "vehicle_e4:" + cond + ":" + env_desc["plant_mode"], engine, "cmd", cfg["seed"], plant, env_desc, desc, NORM,
                          n_envs=cfg.get("n_envs", 4))
    res["C_diff"] = diff_fingerprint(fo, fn)
    res["C_ok"] = res["C_diff"] in ([], ["code_sha256"])
    res["code_old"] = fo.get("code_sha256"); res["code_new"] = fn.get("code_sha256")
    res["ok"] = bool(res["A_ok"] and res["B_ok"] and res["C_ok"])
    json.dump(res, open(rd / "RESUME_GATE.json", "w"), indent=1)
    print(f"GATE resume_g4c {rd.name}: {'ĐẠT' if res['ok'] else 'KHÔNG ĐẠT'} | A Δ={res['A_max_abs_diff']:.2g} | "
          f"B comp trùng {res['B_completed_same']} RMSE {100 * res['B_rmse_pad_new_old'][0]:.3f}/{100 * res['B_rmse_pad_new_old'][1]:.3f} cm | "
          f"C khác {res['C_diff']}", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
