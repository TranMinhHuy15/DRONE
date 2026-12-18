"""Kiểm nhỏ trước run dài (protocol v1.2 §5.7, theo review partner 27/11). Cần SB3 → chạy trên Colab.

P1  Lịch LR (thuần): LR(t) đúng công thức, không âm khi t > horizon, pickle được, cùng giá trị với mọi --steps tại cùng t.
P2  Lưu/nạp + LR sau resume: train cf cấu hình A 4 096 bước (horizon thu nhỏ 8 192) → resume lên 8 192 bước.
    progress.csv của CẢ HAI đoạn: train/learning_rate = 3e-4·max(0, 1 − t/8192) với t = time/total_timesteps (sai số < 1e-9);
    có 2 đoạn monitor, resume_log.jsonl, fingerprint không đổi (resume không báo khác cấu hình), mô tả lịch LR trong config là dữ liệu.
P3  Dừng sớm theo KL: PPO SB3 với target_kl rất nhỏ (1e-6) phải in "Early stopping"; với target_kl=None thì không.
P4  Cấu hình B dựng và chạy được (n_steps 1024, batch 256), target_kl = 0,02.
python -m tests.test_ppo_v12 --out <thư mục>
"""
from __future__ import annotations

import argparse, contextlib, io, json, pickle, subprocess, sys, tempfile
from pathlib import Path

import numpy as np


def p1_schedule():
    from experiments.train_track_e4 import LinearGlobalLR
    a, b, c = LinearGlobalLR(3e-4, 2_000_000, 1_000_000), LinearGlobalLR(3e-4, 2_000_000, 2_000_000), LinearGlobalLR(3e-4, 2_000_000, 3_000_000)
    ok = dict(start=abs(a(1.0) - 3e-4) < 1e-15, same_t_same_lr=abs(a(0.0) - b(0.5)) < 1e-15 and abs(a(0.0) - 1.5e-4) < 1e-15,
              nonneg=c(0.0) == 0.0, pickle=pickle.loads(pickle.dumps(a))(0.0) == a(0.0))
    return dict(ok=all(ok.values()), **ok)


def run_cli(args, out):
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "experiments.train_track_e4"] + args + ["--out", str(out)], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-3000:]


def p2_resume(out):
    import pandas as pd
    H = 8192
    common = ["--sim", "cf", "--n-envs", "2", "--ckpt-every", "2048", "--ppo-config", "A", "--lr-horizon", str(H), "--seed", "7"]
    rc1, log1 = run_cli(common + ["--steps", "4096"], out)
    rd = next(Path(out).glob("track_cf_*_A_s7"))
    fp1 = json.load(open(rd / "fingerprint.json"))
    rc2, log2 = run_cli(common + ["--steps", "8192"], out)
    fp2 = json.load(open(rd / "fingerprint.json"))
    P = pd.concat([pd.read_csv(f).assign(seg=f.parent.name) for f in sorted((rd / "logs").glob("seg*/progress.csv"))])
    P = P.dropna(subset=["train/learning_rate"])
    # SB3 ghi log (dump) TRƯỚC khi train → số liệu train của lần cập nhật sau rollout kết thúc ở t xuất hiện ở dòng kế tiếp,
    # có time/total_timesteps = t + một rollout (n_steps × n_envs = 256 × 2). Kiểm trên log P0: dòng đầu (1024 bước) có cột train/* trống.
    ROLL = 256 * 2
    t_upd = P["time/total_timesteps"].to_numpy() - ROLL
    exp = 3e-4 * np.maximum(0.0, 1.0 - t_upd / H)
    err = float(np.abs(P["train/learning_rate"].to_numpy() - exp).max())
    err_naive = float(np.abs(P["train/learning_rate"].to_numpy() - 3e-4 * np.maximum(0.0, 1.0 - P["time/total_timesteps"].to_numpy() / H)).max())
    cfg = json.load(open(rd / "config.json"))
    ok = dict(exit=rc1 == 0 and rc2 == 0, resumed="resume từ" in log2, segments=sorted(P.seg.unique().tolist()) == ["seg000", "seg001"],
              lr_matches_global_schedule=err < 1e-9, lr_decreasing=bool(np.all(np.diff(P["train/learning_rate"].to_numpy()) < 0)),
              fingerprint_stable=fp1 == fp2, resume_log=(rd / "resume_log.jsonl").exists(),
              schedule_is_data=cfg["ppo"]["lr_schedule"] == dict(type="linear_global_step", lr0=3e-4, lr_end=0.0, horizon=H))
    return dict(ok=all(ok.values()), **ok, lr_max_abs_err=err, lr_err_if_logged_step_used=err_naive, n_updates=len(P), tail=log2[-600:] if not all(ok.values()) else "")


def p3_kl():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from envs.track_env_e4 import TrackEnvE4
    res = {}
    for tk in (1e-6, None):
        venv = VecNormalize(DummyVecEnv([lambda: TrackEnvE4("cf")]), norm_obs=True, norm_reward=False, clip_obs=10.0)
        m = PPO("MlpPolicy", venv, n_steps=256, batch_size=64, n_epochs=10, target_kl=tk, verbose=1, seed=0, device="cpu")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            m.learn(512)
        res[str(tk)] = "Early stopping" in buf.getvalue()
        venv.close()
    ok = dict(stops_with_tiny_target=res["1e-06"], no_stop_without_target=not res["None"])
    return dict(ok=all(ok.values()), **ok)


def p4_config_b(out):
    rc, log = run_cli(["--sim", "cf", "--n-envs", "2", "--ckpt-every", "2048", "--ppo-config", "B", "--steps", "4096", "--seed", "7"], out)
    rd = next(Path(out).glob("track_cf_*_B_s7"))
    cfg = json.load(open(rd / "config.json"))["ppo"]
    ok = dict(exit=rc == 0, n_steps=cfg["n_steps"] == 1024, batch=cfg["batch_size"] == 256, target_kl=cfg["target_kl"] == 0.02)
    return dict(ok=all(ok.values()), **ok, tail=log[-600:] if not all(ok.values()) else "")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    import shutil
    for sub in ("p2", "p4"):  # test phải chạy từ đầu: xóa thư mục kiểm của chính nó (chỉ trong --out, không đụng run thật)
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    rows = {}
    for name, fn in (("P1_schedule", p1_schedule), ("P2_resume_lr", lambda: p2_resume(out / "p2")), ("P3_kl_early_stop", p3_kl),
                     ("P4_config_B", lambda: p4_config_b(out / "p4"))):
        try:
            rows[name] = fn()
        except Exception as e:
            import traceback
            rows[name] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=4))
        print(f"{name:20s} {'PASS' if rows[name]['ok'] else 'FAIL'}  {json.dumps({k: v for k, v in rows[name].items() if k not in ('ok', 'tail', 'tb')}, default=str)[:300]}", flush=True)
        if not rows[name]["ok"]:
            print(rows[name].get("tail", "") or rows[name].get("tb", ""))
    good = all(r["ok"] for r in rows.values())
    json.dump(rows, open(out / "test_ppo_v12.json", "w"), indent=1, default=str)
    print(f"GATE ppo_v12: {'PASS' if good else 'FAIL'} {sum(r['ok'] for r in rows.values())}/{len(rows)}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
