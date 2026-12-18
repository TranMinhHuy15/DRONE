"""Chọn checkpoint bằng validation trên sim nguồn (protocol v1.1 §5.2–5.4). Dùng chung cho P0-PROBE (quy tắc số bước) và mọi run.

python -m experiments.select_ckpt --run-dir <run> [--every 200000] [--probe-rule]
Ứng viên: checkpoint hoàn chỉnh ở mọi bội của --every và checkpoint cuối.
Mỗi ứng viên: nạp ckpt + VecNormalize CỦA CHÍNH NÓ (training=False, không cập nhật thống kê, không chuẩn hóa reward) → export numpy
(actor tất định, parity < PARITY_TOL = 1e-5; trước 08/12 là 1e-6) → 30 tập val trên sim/engine nguồn, plant theo điều kiện val (mặc định = điều kiện train của run).
Kết quả từng ứng viên lưu val/ckpt_<n>.json (chạy lại thì dùng lại → resume).
SEL(C): ưu tiên completion cao nhất; trong nhóm đó lấy mọi ckpt có RMSE_pad ≤ 1,02 × min của nhóm; chọn ckpt MUỘN nhất.
Ngưỡng học: comp(SEL) ≥ 0,95. Không đạt → gắn cờ learned_ok=false (run vẫn giữ, §5.4).
v1.3 [SAU E4] (Q3 = 4C): run DR (train_cond ∈ conditions_e4.DR) chấm val trên LƯỚI cố định DR_VAL_GRID — 5 điểm (trễ, τ) × 30 tập val
= 150 tập, trọng số bằng nhau; SEL dùng completion/RMSE_pad gộp 150 tập (ngưỡng 0,95 ⇔ ≥ 143/150). Completion từng điểm ghi riêng
(per_point) để không bị trung bình che một góc hỏng. Đây là điểm trên lưới validation, không phải kỳ vọng trên toàn phân phối DR.
Oracle (train_cond = act_slow / act_none): val trên đúng plant của nó (mặc định = điều kiện train) — controller chuyên biệt.
--probe-rule (§5.3): S1 = SEL(≤ 1M), S2 = SEL(≤ 2M): comp(S2) < 0,95 → STOP; comp(S1) ≥ 0,95 và r(S1) ≤ 1,10·r(S2) → N = 1M; còn lại N = 2M.
"""
from __future__ import annotations

import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np

THRESH, TIE, PROBE_R = 0.95, 1.02, 1.10


def SEL(cands: list[dict]) -> dict | None:
    """cands: [{step, comp, rmse_pad}, ...] → ứng viên được chọn (hàm thuần, có unit test)."""
    if not cands:
        return None
    c_max = max(c["comp"] for c in cands)
    A = [c for c in cands if c["comp"] == c_max]
    r_min = min(c["rmse_pad"] for c in A)
    E = [c for c in A if c["rmse_pad"] <= TIE * r_min]
    return max(E, key=lambda c: c["step"])


def probe_rule(cands: list[dict]) -> dict:
    S1 = SEL([c for c in cands if c["step"] <= 1_000_000]); S2 = SEL([c for c in cands if c["step"] <= 2_000_000])
    if S2 is None or S2["comp"] < THRESH:
        return dict(decision="STOP", reason=f"comp(S2) = {None if S2 is None else S2['comp']:.3f} < {THRESH}" if S2 else "không có ứng viên", S1=S1, S2=S2)
    if S1 is not None and S1["comp"] >= THRESH and S1["rmse_pad"] <= PROBE_R * S2["rmse_pad"]:
        return dict(decision="N=1M", S1=S1, S2=S2)
    return dict(decision="N=2M", S1=S1, S2=S2)


def candidates_on_disk(run_dir: Path, every: int):
    from experiments.train_track_e4 import complete_ckpts
    cks = complete_ckpts(run_dir)
    if not cks:
        return []
    last = cks[-1][0]
    return [(n, f) for n, f in cks if n % every == 0 or n == last]


def val_conds_for(cfg: dict, val_cond: str | None):
    """→ (nhãn, danh sách điều kiện val). DR mặc định chấm trên lưới; oracle/danh định trên điều kiện train."""
    from xsim_core.conditions_e4 import DR_VAL_GRIDS, is_dr
    tc = cfg.get("cond", "nominal")
    if val_cond:
        return val_cond, [val_cond]
    if is_dr(tc):
        return "dr_grid:" + "+".join(DR_VAL_GRIDS[tc]), list(DR_VAL_GRIDS[tc])
    return tc, [tc]


def eval_candidate(run_dir: Path, n: int, f_ck: str, cfg: dict, val_cond: str, level: str, conds=None) -> dict:
    conds = conds or [val_cond]
    out_dir = run_dir / "val"; out_dir.mkdir(exist_ok=True)
    f_json = out_dir / f"ckpt_{n}.json"
    if f_json.exists():
        r = json.load(open(f_json))
        if r.get("val_cond") == val_cond and r.get("level") == level:
            return r
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from envs.track_env_e4 import TrackEnvE4
    from experiments.eval_e4 import eval_group
    from xsim_core.policy_io import NumpyPolicy, export_sb3, parity
    sim, eng = cfg["sim"], cfg["engine"]
    from envs.track_env_e4 import obs_kw, obs_tag
    okw = obs_kw(cfg); otag = obs_tag(**okw)   # G0/G2: tham số quan sát từ config run (thiếu khóa = mặc định)
    venv = DummyVecEnv([lambda: TrackEnvE4(sim, eng, cond=cfg.get("cond", "nominal"), level=level, **okw)])
    vn = VecNormalize.load(str(run_dir / f"vecnorm_{n}.pkl"), venv); vn.training = False; vn.norm_reward = False
    model = PPO.load(f_ck, device="cpu")
    from xsim_core.conditions_e4 import is_dr
    tc = cfg.get("cond", "nominal")
    meta = dict(sim=sim, engine=eng, seed=cfg["seed"], cond=tc, level=level, ckpt=int(n), run=run_dir.name,
                role="dr" if is_dr(tc) else ("nominal" if tc == "nominal" else "oracle"),
                train_cond=cfg.get("train_cond", cfg.get("cond", "nominal")),
                method=(cfg.get("method") or f"ppo_{(cfg.get('ppo') or {}).get('config', 'v11')}") + otag)
    exd = (cfg.get("ppo") or {}).get("extractor")
    if exd and exd.get("type") == "conv1d":   # G6: Conv1D — method/nhãn nguồn có hậu tố _cv; thông số kiến trúc ghi vào meta của actor
        meta.update(extractor="conv1d", conv={k: v for k, v in exd.items() if k != "type"}); meta["method"] += "_cv"
    if otag:
        meta.update({k: v for k, v in okw.items() if k == "act_hist" or v != obs_kw({})[k]})   # mặc định: meta như cũ   # định danh phương pháp (duyệt 28/11, mục A)
    npz = export_sb3(model, vn, out_dir / f"policy_{n}.npz", meta)
    par = parity(model, vn, npz); venv.close()
    from xsim_core.policy_io import PARITY_TOL
    assert par < PARITY_TOL, f"parity {par} ≥ {PARITY_TOL}"
    t0, rows, per_point = time.time(), [], []
    for c in conds:
        env = TrackEnvE4(sim, eng, cond=c, level=level, **okw)
        try:
            rc = [dict(r, val_point=c) for r in eval_group(env, NumpyPolicy(npz), "val")]
        finally:
            env.close()
        rows += rc
        per_point.append(dict(cond=c, comp=float(np.mean([r["completed"] for r in rc])), rmse_pad=float(np.mean([r["rmse_pad"] for r in rc])), n=len(rc)))
    comp = float(np.mean([r["completed"] for r in rows])); rp = float(np.mean([r["rmse_pad"] for r in rows]))
    res = dict(step=int(n), comp=comp, rmse_pad=rp, n_val=len(rows), n_completed=int(sum(r["completed"] for r in rows)), per_point=per_point,
               parity=par, val_cond=val_cond, level=level, seconds=time.time() - t0, npz=str(npz.name))
    json.dump(dict(res, episodes=rows), open(f_json, "w"), indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--every", type=int, default=200_000)
    ap.add_argument("--val-cond", default=None); ap.add_argument("--probe-rule", action="store_true")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    run_dir = Path(a.run_dir); cfg = json.load(open(run_dir / "config.json"))
    level = cfg.get("level", "L2"); val_cond, conds = val_conds_for(cfg, a.val_cond)
    cands = []
    for n, f in candidates_on_disk(run_dir, a.every):
        r = eval_candidate(run_dir, n, f, cfg, val_cond, level, conds)
        cands.append({k: r[k] for k in ("step", "comp", "rmse_pad", "n_val")} | ({"per_point": r["per_point"]} if "per_point" in r else {}))
        pp = " | ".join(f"{p['cond']} {p['comp']:.2f}" for p in r.get("per_point", [])) if len(conds) > 1 else ""
        print(f"[val] {run_dir.name} ckpt {n}: completion {r['comp']:.3f} ({r.get('n_completed', '?')}/{r['n_val']}) | RMSE_pad {r['rmse_pad'] * 100:.2f} cm {pp}", flush=True)
    sel = SEL(cands)
    out = dict(run=run_dir.name, val_cond=val_cond, val_conds=conds, level=level, every=a.every, candidates=cands, selected=sel,
               learned_ok=bool(sel and sel["comp"] >= THRESH), rule=dict(threshold=THRESH, tie=TIE))
    if sel:
        shutil.copyfile(run_dir / "val" / f"policy_{sel['step']}.npz", run_dir / "policy_selected.npz")
    if a.probe_rule:
        out["probe"] = probe_rule(cands)
        print("QUY TẮC SỐ BƯỚC:", out["probe"]["decision"], flush=True)
    json.dump(out, open(run_dir / "select_ckpt.json", "w"), indent=1)
    print(f"chọn ckpt {sel and sel['step']} | learned_ok {out['learned_ok']}", flush=True)
    return out


if __name__ == "__main__":
    o = main()
    sys.exit(0 if o["selected"] else 1)
