"""Train pilot PPO trên env tracking (xe B, cấu hình pilot), resume được. Dựa trên run_train.py (đã chạy trên Colab).

python -m experiments.train_track_pilot --sim pyb --steps 1000000 --seed 0 --out runs_track
Chốt TRƯỚC khi chạy (pilot, một seed mỗi sim nguồn; không chọn checkpoint theo sim đích):
  env      : TrackEnv(sim, engine mặc định, nominal_idsia, drag=True, action="cmd", ref="random") — cấu hình pilot 25/11.
  PPO      : như run_train.PPO_KW (lr 3e-4, n_steps 256/env, batch 64, 10 epoch, γ 0,99, λ 0,95, clip 0,2, MLP 64-64 tanh);
             n_envs 4; VecNormalize obs (không chuẩn hóa reward), clip 10.
  Model cuối = checkpoint cuối. Export numpy (actor + thống kê chuẩn hóa), parity SB3↔numpy < 1e-6.
  Cổng pilot (pipeline, không phải hiệu năng): chạy hết số bước, không NaN, export parity đạt,
  reward TB 10 % tập cuối > 10 % tập đầu. Hiệu năng báo cáo bằng experiments.eval_track (so Mellinger cmd100), không là điều kiện.
"""
from __future__ import annotations

import argparse
import glob
import os
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PPO_KW = dict(learning_rate=3e-4, n_steps=256, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
              policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
NORM = dict(norm_obs=True, norm_reward=False, clip_obs=10.0)
ENV_KW = dict(variant="nominal_idsia", drag=True, action="cmd", ref="random")


def make_vec(sim, engine, n_envs, seed, run_dir, segment):
    """Mỗi đoạn train (lần chạy/resume) ghi Monitor vào thư mục riêng monitor/seg<k>/, file mới có header
    (override_existing=True trên file mới; không bao giờ nối vào file cũ — review 26/11: file nối thiếu header)."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from envs.track_env import TrackEnv
    mdir = run_dir / "monitor" / f"seg{segment:03d}"
    mdir.mkdir(parents=True, exist_ok=True)

    def fn(i):
        def _f():
            env = TrackEnv(sim, engine, **ENV_KW)
            env.reset(seed=seed * 1000 + 100 * segment + i)
            return Monitor(env, str(mdir / f"env{i}"), override_existing=True)
        return _f
    return DummyVecEnv([fn(i) for i in range(n_envs)])


def complete_ckpts(run_dir):
    """Các checkpoint HOÀN CHỈNH: có cả ckpt_<n>.zip và vecnorm_<n>.pkl (đều ghi nguyên tử qua tệp tạm + os.replace)."""
    out = []
    for f in glob.glob(str(run_dir / "ckpt_*.zip")):
        n = int(re.findall(r"ckpt_(\d+)\.zip$", f)[0])
        if (run_dir / f"vecnorm_{n}.pkl").exists() and Path(f).stat().st_size > 0:
            out.append((n, f))
    return sorted(out)


def save_ckpt(model, venv, run_dir, n):
    """Ghi nguyên tử: tệp tạm rồi os.replace → không bao giờ có ckpt/vecnorm dở dang mang tên chính thức."""
    import os
    tmp_zip, tmp_pkl = run_dir / f"tmp_ckpt_{n}.zip", run_dir / f"tmp_vecnorm_{n}.pkl"
    model.save(tmp_zip); venv.save(str(tmp_pkl))
    os.replace(tmp_pkl, run_dir / f"vecnorm_{n}.pkl"); os.replace(tmp_zip, run_dir / f"ckpt_{n}.zip")


def monitor_rewards(run_dir):
    """Mọi episode theo đúng thứ tự thời gian thật: theo đoạn (seg000, seg001, …) rồi theo t trong đoạn
    (t của Monitor đếm lại từ 0 mỗi lần resume — review 26/11)."""
    import pandas as pd
    parts = []
    for k, seg in enumerate(sorted((run_dir / "monitor").glob("seg*"))):
        fs = sorted(seg.glob("*.monitor.csv"))
        D = [pd.read_csv(f, skiprows=1) for f in fs if f.stat().st_size > 0]
        D = [d for d in D if {"r", "l", "t"} <= set(d.columns)]
        if D:
            d = pd.concat(D).sort_values("t"); d["segment"] = k; parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["pyb", "mj", "cf"])
    ap.add_argument("--engine", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=100_000)
    ap.add_argument("--out", default="runs_track")
    ap.add_argument("--smoke", action="store_true", help="kiểm đường ống: cổng bỏ điều kiện reward tăng (quá ít bước để có nghĩa)")
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize

    from envs.track_env import TrackEnv
    from xsim_core.policy_io import export_sb3, parity
    from xsim_core.provenance import check_or_write, make_fingerprint

    probe = TrackEnv(a.sim, a.engine, **ENV_KW)
    engine, env_desc, plant = probe.adapter.engine, probe.describe(), probe.adapter.describe()
    probe.close()
    run_dir = Path(a.out) / f"track_{a.sim}_{engine}_s{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in run_dir.glob("result.json"):
        stale.unlink()  # kết quả chỉ có nghĩa cho lượt đang chạy (review 26/11)
    cks = complete_ckpts(run_dir)
    done, ck = cks[-1] if cks else (0, None)
    fp = check_or_write(run_dir, make_fingerprint(a.sim, "vehicle:" + env_desc["plant_mode"], engine, ENV_KW["action"], a.seed, plant, env_desc,
                                                  PPO_KW, NORM, n_envs=a.n_envs), resuming=bool(ck))
    json.dump(dict(vars(a), engine=engine, ppo=PPO_KW, env=env_desc, env_kw=ENV_KW, normalization=NORM, versions=fp["versions"],
                   code_sha256=fp["code_sha256"]), open(run_dir / "config.json", "w"), indent=1, default=str)

    prog_f = run_dir / "progress.json"
    prog = json.load(open(prog_f)) if prog_f.exists() else dict(segments=[])
    # chỉ số đoạn = số thư mục monitor đã có (kể cả đoạn bị ngắt chưa kịp ghi progress) → không bao giờ ghi đè log cũ
    segment = len(list((run_dir / "monitor").glob("seg*"))) if (run_dir / "monitor").exists() else 0
    venv = make_vec(a.sim, a.engine, a.n_envs, a.seed, run_dir, segment)
    model = None
    for n_ck, f_ck in reversed(cks):  # cặp mới nhất nạp được; hỏng → lùi về cặp trước
        try:
            v2 = VecNormalize.load(str(run_dir / f"vecnorm_{n_ck}.pkl"), venv)
            v2.training = True
            model = PPO.load(f_ck, env=v2, device="cpu"); venv = v2; done = n_ck
            print(f"resume từ {f_ck} ({done} bước)", flush=True)
            break
        except Exception as e:
            print(f"bỏ checkpoint {f_ck}: {type(e).__name__}: {e}", flush=True)
    if model is None:
        if cks:
            raise RuntimeError("có checkpoint nhưng không cặp nào nạp được — không tự train lại từ đầu; kiểm tra thư mục run")
        done = 0
        venv = VecNormalize(venv, **NORM)
        model = PPO("MlpPolicy", venv, seed=a.seed, device="cpu", verbose=0, **PPO_KW)
    model.set_logger(configure(str(run_dir / "logs" / f"seg{segment:03d}"), ["csv"]))

    class Ckpt(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0, self.n0 = time.time(), None

        def _on_training_start(self):
            self.n0 = self.model.num_timesteps

        def _on_step(self):
            n = self.model.num_timesteps
            if n // a.ckpt_every > (n - self.training_env.num_envs) // a.ckpt_every:
                save_ckpt(self.model, self.model.get_env(), run_dir, n)
                sps = (n - self.n0) / (time.time() - self.t0)
                D = monitor_rewards(run_dir)
                last = float(D.r.tail(20).mean()) if D is not None and len(D) else float("nan")
                prog.update(last_ckpt=n, steps_per_s=sps, last20_ep_reward=last)
                json.dump(prog, open(prog_f, "w"), indent=1)
                eta = (a.steps - n) / max(sps, 1e-9) / 60
                print(f"[ckpt] {n} bước | {sps:.0f} bước/s | reward TB 20 tập gần nhất {last:.1f} | còn ≈ {eta:.0f} phút", flush=True)
            return True

    t0 = time.time()
    if model.num_timesteps < a.steps:
        model.learn(total_timesteps=a.steps - model.num_timesteps, reset_num_timesteps=False, callback=Ckpt())
    prog["segments"].append(dict(segment=segment, start=done, end=model.num_timesteps, seconds=time.time() - t0))
    json.dump(prog, open(prog_f, "w"), indent=1)
    if not any(n == model.num_timesteps for n, _ in complete_ckpts(run_dir)):
        save_ckpt(model, venv, run_dir, int(model.num_timesteps))  # cặp checkpoint ở bước cuối → lượt sau (nhiều bước hơn) resume đúng chỗ
    model.save(run_dir / "final.zip")
    venv.save(str(run_dir / "vecnorm_final.pkl"))
    meta = dict(sim=a.sim, engine=engine, seed=a.seed, steps=int(model.num_timesteps), steps_target=a.steps, env_kw=ENV_KW, plant_mode=env_desc["plant_mode"],
                code_sha256=fp["code_sha256"], segments=len(prog["segments"]), smoke=bool(a.smoke), finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    npz = export_sb3(model, venv, run_dir / "policy.npz", meta)
    par = parity(model, venv, npz)
    D = monitor_rewards(run_dir)
    if D is None:
        import pandas as pd
        D = pd.DataFrame(dict(r=pd.Series(dtype=float), l=pd.Series(dtype=float)))
    n10 = max(1, len(D) // 10)
    first, last = (float(D.r.head(n10).mean()), float(D.r.tail(n10).mean())) if len(D) else (float("nan"), float("nan"))
    finite = all(np.all(np.isfinite(p.detach().cpu().numpy())) for p in model.policy.parameters())
    total_s = sum(s["seconds"] for s in prog["segments"])
    gate = dict(steps_done=int(model.num_timesteps) >= a.steps, reward_improved_note="so 10 % episode đầu với 10 % cuối theo thứ tự đoạn → t", params_finite=bool(finite), export_parity=par, export_parity_ok=par < 1e-6,
                episodes=int(len(D)), reward_first10pct=first, reward_last10pct=last, reward_improved=last > first,
                ep_len_last10pct=float(D.l.tail(n10).mean()) if len(D) else float("nan"),
                crash_rate_last10pct=float((D.l.tail(n10) < 1000).mean()) if len(D) else float("nan"))
    gate["monitor_complete"] = bool(len(D) > 0 and D.r.notna().all())
    base_ok = gate["steps_done"] and gate["params_finite"] and gate["export_parity_ok"] and gate["monitor_complete"]
    gate["pilot_gate"] = bool(base_ok if a.smoke else (base_ok and gate["reward_improved"]))
    gate["gate_kind"] = "smoke (đường ống)" if a.smoke else "pilot (đường ống + reward tăng)"
    res = dict(meta=meta, gate=gate, train_seconds=total_s, steps_per_s_overall=model.num_timesteps / max(total_s, 1e-9))
    json.dump(res, open(run_dir / "result.json", "w"), indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    return res


if __name__ == "__main__":
    r = main()
    sys.exit(0 if r["gate"]["pilot_gate"] else 1)
