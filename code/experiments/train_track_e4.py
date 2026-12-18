"""Train PPO cho E4 (protocol v1.1 §5), resume được. Bản sao có chỉnh của train_track_pilot.py (pilot giữ nguyên).

python -m experiments.train_track_e4 --sim cf --seed 0 --steps 1000000 --cond nominal --level L2 --out <E4_OUT>/P1
Khác pilot:
  env   : TrackEnvE4(sim, engine mặc định, cond, ref="e4:train:<level>") — quỹ đạo hỗn hợp E4, plant theo điều kiện cơ chế.
  PPO, VecNormalize, n_envs, checkpoint mỗi 100k: GIỮ NGUYÊN như pilot (§1).
  Cổng train = đường ống (đủ bước, tham số hữu hạn, parity export, Monitor đủ). KHÔNG chọn checkpoint ở đây:
  checkpoint dùng để đánh giá do experiments.select_ckpt chọn bằng validation trên sim nguồn (§5.2–5.4).
  policy.npz ở đây = checkpoint cuối (chỉ để phụ lục / parity).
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
LR0, LR_HORIZON = 3e-4, 2_000_000


class LinearGlobalLR:
    """Protocol v1.2 §5.7: LR(t) = LR0 · max(0, 1 − t / horizon), t = bước TOÀN CỤC của run (không theo ngân sách từng lượt learn).
    SB3 gọi lr_schedule(progress_remaining) với progress_remaining = 1 − num_timesteps / _total_timesteps; ở đây learn() luôn được gọi với
    _total_timesteps = steps_total (= --steps), nên t = (1 − progress_remaining) · steps_total. Đặt lại sau mỗi lần nạp → resume đúng lịch.
    Chỉ chứa hằng số → pickle được, không phụ thuộc địa chỉ hàm."""

    def __init__(self, lr0: float, horizon: int, steps_total: int):
        self.lr0, self.horizon, self.steps_total = float(lr0), int(horizon), int(steps_total)

    def t_of(self, progress_remaining: float) -> float:
        return (1.0 - float(progress_remaining)) * self.steps_total

    def at_step(self, t: float) -> float:
        return self.lr0 * max(0.0, 1.0 - float(t) / self.horizon)

    def __call__(self, progress_remaining: float) -> float:
        return self.at_step(self.t_of(progress_remaining))


def ppo_config(name: str, horizon: int = LR_HORIZON):
    """→ (kwargs cho PPO(...), mô tả dạng dữ liệu cho fingerprint/config). v11 = cấu hình pilot/P0 v1.1 (giữ để tái lập)."""
    if name == "v11":
        return dict(PPO_KW), dict(PPO_KW)  # mô tả giữ đúng như v1.1 → fingerprint các run v1.1 không đổi
    run = dict(PPO_KW, target_kl=0.02)
    if name == "B":
        run.update(n_steps=1024, batch_size=256)
    elif name != "A":
        raise ValueError(name)
    desc = {k: v for k, v in run.items() if k != "learning_rate"}
    desc.update(config=name, lr_schedule=dict(type="linear_global_step", lr0=LR0, lr_end=0.0, horizon=int(horizon)))
    return run, desc
ENV_KW = dict(cond="nominal", ref="e4:train:L2", level="L2", act_hist=1)  # ghi đè từ tham số dòng lệnh


def make_vec(sim, engine, n_envs, seed, run_dir, segment):
    """Mỗi đoạn train (lần chạy/resume) ghi Monitor vào thư mục riêng monitor/seg<k>/, file mới có header
    (override_existing=True trên file mới; không bao giờ nối vào file cũ — review 26/11: file nối thiếu header)."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from envs.track_env_e4 import TrackEnvE4 as TrackEnv
    mdir = run_dir / "monitor" / f"seg{segment:03d}"
    mdir.mkdir(parents=True, exist_ok=True)

    def fn(i):
        def _f():
            env = TrackEnv(sim, engine, **ENV_KW)
            env.reset(seed=seed * 1000 + 100 * segment + i)
            # trễ/τ đang dùng ở bước cuối mỗi episode → cột dr_delay, dr_tau trong monitor (DR: giá trị đã rút; điều kiện cố định: hằng)
            return Monitor(env, str(mdir / f"env{i}"), override_existing=True, info_keywords=("dr_delay", "dr_tau"))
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
    ap.add_argument("--smoke", action="store_true", help="kiểm đường ống với ít bước")
    ap.add_argument("--cond", default="nominal"); ap.add_argument("--level", default="L2")
    ap.add_argument("--act-hist", type=int, default=1, help="G0: số action trong quan sát (1 = như cũ)")
    ap.add_argument("--hist-mode", choices=["real", "hover"], default="real", help="G2: hover = đối chứng (lịch sử luôn là action hover)")
    ap.add_argument("--obs-rpm", action="store_true", help="G2: thêm 4 chiều RPM rotor đang áp vào sim")
    ap.add_argument("--extractor", choices=["mlp", "conv1d"], default="mlp", help="G6: conv1d = Conv1D trên lịch sử lệnh motor (xsim_core/conv_extractor.py); mlp = như cũ")
    ap.add_argument("--conv-channels", type=int, default=0, help="G6: số kênh Conv; 0 = chọn bằng choose_channels (cân bằng tham số ±5 % so với MLP cùng N_H)")
    ap.add_argument("--ppo-config", choices=["v11", "A", "B"], default="B", help="protocol v1.2 §5.7: E4 chốt B (P0b 27/11); A, v11 chỉ để tái lập")
    ap.add_argument("--lr-horizon", type=int, default=LR_HORIZON, help="horizon của lịch LR toàn cục (chỉ đổi trong test)")
    ap.add_argument("--mirror", default="", help="v1.3: thư mục gương (Drive). Đồng bộ có kiểm chứng sau MỖI checkpoint và khi xong; lỗi giữa chừng → ghi log, không dừng train")
    ap.add_argument("--accept-code-from", default="", help="G4c: sha cây code CŨ của run được phép khác khi resume (chỉ khi code là trường duy nhất khác; "
                    "dùng sau cổng resume_gate_g4c chứng minh actor + val tái lập)")
    ap.add_argument("--mirror-mount", default=None, help="điểm mount phải còn nguyên trước mỗi lần ghi gương; mặc định /content/drive nếu --mirror nằm dưới đó")
    a = ap.parse_args(argv)
    PPO_RUN, PPO_DESC = ppo_config(a.ppo_config, a.lr_horizon)
    CONV = None
    if a.extractor == "conv1d":   # G6: kiến trúc chốt trước (1 lớp, kernel 4, không padding, tanh); C chọn bằng tham số, không theo kết quả
        from xsim_core import conv_extractor as CX
        assert a.act_hist >= CX.KERNEL, f"conv1d cần --act-hist ≥ {CX.KERNEL}"
        ch = a.conv_channels or CX.choose_channels(a.act_hist)["channels"]
        CONV = dict(channels=int(ch), kernel=CX.KERNEL, n_hist=int(a.act_hist), params=CX.count_params(a.act_hist, ch), params_mlp=CX.count_params(a.act_hist, None))
        assert abs(CONV["params"] / CONV["params_mlp"] - 1) <= 0.05, f"tham số Conv lệch > 5 %: {CONV}"
        PPO_RUN = dict(PPO_RUN, policy_kwargs=CX.policy_kwargs(a.act_hist, ch))
        PPO_DESC = dict(PPO_DESC, extractor=dict(type="conv1d", **CONV))   # chỉ thêm khóa cho run Conv → fingerprint run MLP cũ không đổi
    ENV_KW.update(cond=a.cond, ref=f"e4:train:{a.level}", level=a.level, act_hist=a.act_hist)
    if a.hist_mode != "real" or a.obs_rpm:   # G2: chỉ thêm khóa khi khác mặc định → config/env_kw của run cũ giữ nguyên
        ENV_KW.update(hist_mode=a.hist_mode, obs_rpm=bool(a.obs_rpm))
    from envs.track_env_e4 import obs_tag
    OTAG = obs_tag(a.act_hist, a.hist_mode, a.obs_rpm)

    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize

    from envs.track_env_e4 import TrackEnvE4 as TrackEnv
    from xsim_core.policy_io import PARITY_TOL, export_sb3, parity
    from xsim_core.provenance import check_or_write, make_fingerprint

    probe = TrackEnv(a.sim, a.engine, **ENV_KW)
    engine, env_desc, plant = probe.adapter.engine, probe.describe(), probe.adapter.describe()
    probe.close()
    tag = ("" if a.ppo_config == "v11" else f"_{a.ppo_config}")
    if CONV:
        OTAG = OTAG + "_cv"   # tên run / method / nhãn nguồn riêng cho Conv: …_nominal_h16_cv_B_s100
    run_dir = Path(a.out) / f"track_{a.sim}_{engine}_{a.cond}{OTAG}{tag}_s{a.seed}"   # G0/G2: mặc định → tên run cũ
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in run_dir.glob("result.json"):
        stale.unlink()  # kết quả chỉ có nghĩa cho lượt đang chạy (review 26/11)
    cks = complete_ckpts(run_dir)
    done, ck = cks[-1] if cks else (0, None)
    fp = check_or_write(run_dir, make_fingerprint(a.sim, "vehicle_e4:" + a.cond + ":" + env_desc["plant_mode"], engine, "cmd", a.seed, plant, env_desc,
                                                  PPO_DESC, NORM, n_envs=a.n_envs), resuming=bool(ck), accept_code_from=a.accept_code_from or None)
    json.dump(dict(vars(a), engine=engine, ppo=PPO_DESC, env=env_desc, env_kw=ENV_KW, normalization=NORM, versions=fp["versions"],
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
        model = PPO("MlpPolicy", venv, seed=a.seed, device="cpu", verbose=0, **PPO_RUN)
    if a.ppo_config != "v11":  # lịch LR theo bước toàn cục, đặt lại sau MỖI lần nạp (kể cả resume)
        model.lr_schedule = LinearGlobalLR(LR0, a.lr_horizon, a.steps)
        assert model.target_kl == PPO_RUN["target_kl"] and model.n_steps == PPO_RUN["n_steps"] and model.batch_size == PPO_RUN["batch_size"], "checkpoint khác cấu hình PPO"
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
                mirror_sync(f"ckpt {n}")
            return True

    mirror_log = []
    mount = a.mirror_mount if a.mirror_mount is not None else ("/content/drive" if str(a.mirror).startswith("/content/drive") else "")

    def mirror_sync(tag, required=()):
        """Đồng bộ thư mục run → gương. Không dừng train khi lỗi; kết quả ghi vào result.json (mirror_ok) và mirror_log."""
        if not a.mirror:
            return True
        from experiments.drive_io import SyncError, sync_dir
        t1 = time.time()
        try:
            m = sync_dir(run_dir, Path(a.mirror) / run_dir.name, required=required, exclude=(".probe_", "tmp_"), require_mount=mount)
            mirror_log.append(dict(tag=tag, ok=True, files=m["n_files"], copied=sum(f["copied"] for f in m["files"]), seconds=round(time.time() - t1, 1)))
            print(f"[mirror] {tag}: OK {m['n_ok']}/{m['n_files']} file, {mirror_log[-1]['seconds']} s", flush=True); return True
        except (SyncError, OSError) as e:
            mirror_log.append(dict(tag=tag, ok=False, error=str(e)[:300], seconds=round(time.time() - t1, 1)))
            print(f"[mirror] {tag}: CHƯA ĐỦ — {e}", flush=True); return False

    t0 = time.time()
    if model.num_timesteps < a.steps:
        model.learn(total_timesteps=a.steps - model.num_timesteps, reset_num_timesteps=False, callback=Ckpt())
    prog["segments"].append(dict(segment=segment, start=done, end=model.num_timesteps, seconds=time.time() - t0))
    json.dump(prog, open(prog_f, "w"), indent=1)
    if not any(n == model.num_timesteps for n, _ in complete_ckpts(run_dir)):
        save_ckpt(model, venv, run_dir, int(model.num_timesteps))  # cặp checkpoint ở bước cuối → lượt sau (nhiều bước hơn) resume đúng chỗ
    model.save(run_dir / "final.zip")
    venv.save(str(run_dir / "vecnorm_final.pkl"))
    from xsim_core.conditions_e4 import is_dr
    role = "dr" if is_dr(a.cond) else ("nominal" if a.cond == "nominal" else "oracle")
    meta = dict(sim=a.sim, engine=engine, seed=a.seed, cond=a.cond, train_cond=a.cond, method=f"ppo_{a.ppo_config}" + OTAG, role=role, level=a.level, ckpt="final", ppo_config=a.ppo_config, act_hist=a.act_hist, **({} if not OTAG or (a.hist_mode == "real" and not a.obs_rpm) else dict(hist_mode=a.hist_mode, obs_rpm=bool(a.obs_rpm))), steps=int(model.num_timesteps), steps_target=a.steps, env_kw=ENV_KW, **({} if not CONV else dict(extractor="conv1d", conv=CONV)), plant_mode=env_desc["plant_mode"],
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
    gate = dict(steps_done=int(model.num_timesteps) >= a.steps, reward_improved_note="so 10 % episode đầu với 10 % cuối theo thứ tự đoạn → t", params_finite=bool(finite), export_parity=par, export_parity_ok=par < PARITY_TOL,
                episodes=int(len(D)), reward_first10pct=first, reward_last10pct=last, reward_improved=last > first,
                ep_len_last10pct=float(D.l.tail(n10).mean()) if len(D) else float("nan"),
                crash_rate_last10pct=float((D.l.tail(n10) < 1000).mean()) if len(D) else float("nan"))
    gate["monitor_complete"] = bool(len(D) > 0 and D.r.notna().all())
    base_ok = gate["steps_done"] and gate["params_finite"] and gate["export_parity_ok"] and gate["monitor_complete"]
    gate["pilot_gate"] = bool(base_ok)  # tên giữ như pilot để notebook đọc chung; E4: chỉ cổng đường ống (học đạt hay không do select_ckpt)
    gate["gate_kind"] = "e4 train (đường ống)" + (" smoke" if a.smoke else "")
    res = dict(meta=meta, gate=gate, train_seconds=total_s, steps_per_s_overall=model.num_timesteps / max(total_s, 1e-9))
    # duyệt 28/11 tối, mục B: result.json và mirror_log.json được CHỐT trước lần đồng bộ cuối và không bị ghi lại sau đó
    # (bản cục bộ = bản gương). Kết quả của chính lần đồng bộ cuối nằm ở manifest SYNC_OK.json / SYNC_INCOMPLETE.json bên gương.
    json.dump(res, open(run_dir / "result.json", "w"), indent=1)
    if a.mirror:
        json.dump(dict(dir=str(Path(a.mirror) / run_dir.name), mount=mount, during_training=mirror_log), open(run_dir / "mirror_log.json", "w"), indent=1)
        ok = mirror_sync("final", required=("result.json", "mirror_log.json", "config.json", "progress.json", "policy.npz", "final.zip", "vecnorm_final.pkl",
                                            f"ckpt_{int(model.num_timesteps)}.zip", f"vecnorm_{int(model.num_timesteps)}.pkl"))
        res = dict(res, mirror_final_ok=bool(ok))   # chỉ trong bộ nhớ (mã thoát), không ghi lại vào result.json
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    return res


def exit_code(r):
    """0 = train đạt cổng đường ống VÀ (không có --mirror hoặc đồng bộ cuối đủ); 1 = cổng train không đạt; 3 = train đạt nhưng gương CHƯA đủ.
    (duyệt 28/11 tối, mục A: notebook nối lệnh theo mã thoát → không được báo hoàn tất khi Drive chưa đủ.)"""
    if not r["gate"]["pilot_gate"]:
        return 1
    return 3 if r.get("mirror_final_ok") is False else 0


if __name__ == "__main__":
    sys.exit(exit_code(main()))
