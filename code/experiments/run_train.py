"""Train PPO trên một simulator, resume được (blueprint M5, mục 9.4).

python -m experiments.run_train --sim pyb --action rpm --seed 0 --steps 2000000 --out runs
- Thư mục run: <out>/<sim>_<config>_<engine>_<action>_s<seed>/ (v3: thêm engine, F08)
- fingerprint.json: hash mã nguồn, plant, env, PPO, chuẩn hóa, version thư viện. Resume chỉ khi trùng; khác → báo lỗi.
- Checkpoint mỗi --ckpt-every bước: ckpt_<n>.zip + vecnorm_<n>.pkl + progress.json. Chạy lại cùng lệnh → tự resume.
- Kết thúc: final.zip, policy.npz (actor + thống kê chuẩn hóa), parity SB3↔numpy, đánh giá validation 20 tập
  trên simulator nguồn (chỉ để theo dõi; model cuối = checkpoint cuối, không chọn theo simulator đích).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PPO_KW = dict(learning_rate=3e-4, n_steps=256, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
              policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))


def make_vec(sim, config, action, n_envs, seed, run_dir, engine=None):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from envs.xsim_gym import XSimEnv
    os.makedirs(run_dir / "monitor", exist_ok=True)

    def fn(i):
        def _f():
            env = XSimEnv(sim, config, engine, action=action)
            env.reset(seed=seed * 1000 + i)
            return Monitor(env, str(run_dir / "monitor" / f"env{i}"), override_existing=False)
        return _f
    return DummyVecEnv([fn(i) for i in range(n_envs)])


def latest_ckpt(run_dir):
    c = sorted(((int(re.findall(r"ckpt_(\d+)\.zip", f)[0]), f) for f in glob.glob(str(run_dir / "ckpt_*.zip"))))
    return c[-1] if c else (0, None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["pyb", "mj", "cf"])
    ap.add_argument("--action", default="rpm", choices=["rpm", "ctbr"])
    ap.add_argument("--config", default="conv", choices=["conv", "phys"])
    ap.add_argument("--engine", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=100_000)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--stop-after", type=int, default=None, help="dừng sớm sau N bước (để test resume)")
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize

    from envs.xsim_gym import XSimEnv, describe_env
    from experiments.evaluate import VAL_SEEDS, evaluate
    from xsim_core.policy_io import NumpyPolicy, export_sb3, parity

    from xsim_core.provenance import check_or_write, make_fingerprint
    NORM = dict(norm_obs=True, norm_reward=False, clip_obs=10.0)
    probe = XSimEnv(a.sim, a.config, a.engine, action=a.action)
    engine = probe.adapter.engine
    env_desc, plant = describe_env(probe), probe.adapter.describe()
    probe.close()
    # F08: tên run có engine; fingerprint kiểm TRƯỚC khi ghi config hay nạp checkpoint
    run_dir = Path(a.out) / f"{a.sim}_{a.config}_{engine}_{a.action}_s{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    done, ck = latest_ckpt(run_dir)
    fp = check_or_write(run_dir, make_fingerprint(a.sim, a.config, engine, a.action, a.seed, plant, env_desc, PPO_KW, NORM, n_envs=a.n_envs), resuming=bool(ck))
    cfg = dict(vars(a), engine=engine, ppo=PPO_KW, env=env_desc, normalization=NORM, versions=fp["versions"], code_sha256=fp["code_sha256"], sim_source=fp["sim_source"],
               sim_source_path=fp["sim_source_path"])
    json.dump(cfg, open(run_dir / "config.json", "w"), indent=1, default=str)

    venv = make_vec(a.sim, a.config, a.action, a.n_envs, a.seed, run_dir, a.engine)
    if ck:
        venv = VecNormalize.load(str(run_dir / f"vecnorm_{done}.pkl"), venv)
        venv.training = True
        model = PPO.load(ck, env=venv, device="cpu")
        print(f"resume từ {ck} ({done} bước)")
    else:
        venv = VecNormalize(venv, **NORM)
        model = PPO("MlpPolicy", venv, seed=a.seed, device="cpu", verbose=0, **PPO_KW)
    prog_f = run_dir / "progress.json"
    prog = json.load(open(prog_f)) if prog_f.exists() else dict(segments=[])
    # SB3 ghi đè progress.csv khi mở lại → mỗi đoạn (resume) một thư mục log riêng: logs/seg<k>/progress.csv
    model.set_logger(configure(str(run_dir / "logs" / f"seg{len(prog['segments'])}"), ["csv"]))

    class Ckpt(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0, self.n0 = time.time(), None

        def _on_training_start(self):
            self.n0 = self.model.num_timesteps

        def _on_step(self):
            n = self.model.num_timesteps
            if n // a.ckpt_every > (n - self.training_env.num_envs) // a.ckpt_every:
                self.model.save(run_dir / f"ckpt_{n}.zip")
                self.model.get_env().save(str(run_dir / f"vecnorm_{n}.pkl"))
                sps = (n - self.n0) / (time.time() - self.t0)
                prog.update(last_ckpt=n, steps_per_s=sps)
                json.dump(prog, open(prog_f, "w"), indent=1)
                print(f"[ckpt] {n} bước | {sps:.0f} bước/s", flush=True)
            if a.stop_after and n >= a.stop_after:
                return False
            return True

    target = a.steps if not a.stop_after else min(a.steps, a.stop_after)
    t0 = time.time()
    if model.num_timesteps < target:
        model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False, callback=Ckpt())
    dt = time.time() - t0
    prog["segments"].append(dict(start=done, end=model.num_timesteps, seconds=dt))
    json.dump(prog, open(prog_f, "w"), indent=1)
    if a.stop_after and model.num_timesteps < a.steps:
        model.save(run_dir / f"ckpt_{model.num_timesteps}.zip")
        model.get_env().save(str(run_dir / f"vecnorm_{model.num_timesteps}.pkl"))
        print(f"dừng sớm ở {model.num_timesteps} bước (test resume)")
        return

    model.save(run_dir / "final.zip")
    venv.save(str(run_dir / "vecnorm_final.pkl"))
    env = XSimEnv(a.sim, a.config, a.engine, action=a.action)
    meta = dict(sim=a.sim, config=a.config, engine=env.adapter.engine, action=a.action, seed=a.seed,
                steps=int(model.num_timesteps), calib=env.calib.to_dict())  # calib → đánh giá chéo src-calib
    npz = export_sb3(model, venv, run_dir / "policy.npz", meta)
    par = parity(model, venv, npz)
    agg, rows = evaluate(env, NumpyPolicy(npz), VAL_SEEDS)
    env.close()
    total_s = sum(s["seconds"] for s in prog["segments"])
    res = dict({k: v for k, v in meta.items() if k != "calib"}, export_parity_max_abs=par, export_parity_ok=par < 1e-6, val=agg,
               train_seconds=total_s, steps_per_s_overall=model.num_timesteps / max(total_s, 1e-9))
    json.dump(dict(result=res, val_rows=rows), open(run_dir / "result.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
