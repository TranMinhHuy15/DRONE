"""Đánh giá E4 (protocol v1.1 §3, §5.6, §6). Numpy, không cần SB3; actor tất định; thống kê chuẩn hóa lấy từ file policy, không cập nhật.

python -m experiments.eval_e4 --policies "<glob>/policy_selected.npz" [--mellinger] --sims pyb,mj,cf --engines main|dyn|all
        --groups test_id,standard,dev,ood_mag,struct_holdout --conds nominal --out <thư mục>
Mỗi (policy | Mellinger) × (sim, engine) × điều kiện × nhóm × tập → một dòng trong eval_e4.csv (ghi dần; chạy lại thì bỏ qua dòng đã có → resume).
Cổng phủ: đủ mọi tổ hợp yêu cầu, không skip, không trùng → exit 0; thiếu → exit 1.
Định danh (sửa theo duyệt partner 28/11): mỗi dòng mang method, train_cond, run_id, seed, policy_sha256 (sha256 file actor .npz — gồm cả
thống kê chuẩn hóa; Mellinger: sha256 gain + mã controller) và eval_fp (plant đã dựng, bộ quỹ đạo/level, quy ước metric, mã ảnh hưởng tập).
Resume chỉ dùng lại dòng cũ khi CẢ định danh actor lẫn eval_fp khớp; cùng nhãn nguồn nhưng khác actor/eval_fp → exit 2 (không trộn).
Cột mới (28/11): rmse_pre (RMSE trong cửa sổ W trước bước rơi), term_reason, act_sat_frac, da_rms, omega_max (chẩn đoán, không phải metric chính).
Nhóm (khóa trước khi train):
  val 30 (split val), test_id 30, standard 9 (hover/circle/fig8 × seed khởi tạo 0–2), dev 3 (step × 0–2),
  ood_mag 20, struct_holdout 20. Seed khởi tạo của tập (split, i) = i.
"""
from __future__ import annotations

import argparse, glob, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ENGINES = dict(pyb=("PYB", "DYN"), mj=("MJC", "DYN"), cf=("first_principles",))
PAD = 1.0          # metric chính: lấp sau rơi bằng ngưỡng rơi (§6)
PAD_ALT = 0.5      # phụ lục: độ nhạy với quy ước lấp
SKIP = 100         # cửa sổ W: bước 100–999 (t ∈ [1, 10) s)
GROUPS = dict(val=("e4", "val", 30), test_id=("e4", "test_id", 30), ood_mag=("e4", "ood_mag", 20), struct_holdout=("e4", "struct_holdout", 20),
              standard=("pilot", ("hover", "circle", "fig8"), 3), dev=("pilot", ("step",), 3),
              test_p3=("e4", "test_p3", 30),   # v1.3: tập xác nhận P3 — chỉ chạy với --unlock-test-p3 (đã dùng một lần 29/11)
              val_p4=("e4", "val_p4", 20),     # G0 [SAU E3]: val sàng lọc trên lưới actuator (20 tập/điểm)
              test_p4=("e4", "test_p4", 30),   # G0 [SAU E3]: test xác nhận G3 — chỉ với --unlock-test-p4, một lần (đã dùng 10/12)
              test_p5=("e4", "test_p5", 30),   # G3b [SAU G3]: test xác nhận cơ chế — chỉ với --unlock-test-p5, một lần (đã dùng 10/12)
              test_p6=("e4", "test_p6", 30),   # G4c [SAU G4]: test xác nhận 2M — đã dùng 12/12
              test_p7=("e4", "test_p7", 30),   # G5 [SAU G4c]: test quy luật N_H — chỉ với --unlock-test-p7, một lần
              test_p8=("e4", "test_p8", 30))   # G6 [SAU G5]: test Conv1D vs MLP + phụ lục chéo engine — chỉ với --unlock-test-p8, một lần
LOCKED_GROUPS = ("test_p3", "test_p4", "test_p5", "test_p6", "test_p7", "test_p8")


def episodes(group):
    kind, what, n = GROUPS[group]
    if kind == "e4":
        return [((what, i), i, f"{what}:{i}") for i in range(n)]
    return [(name, s, f"{name}:s{s}") for name in what for s in range(n)]


METRIC_CFG = dict(pad=PAD, pad_alt=PAD_ALT, skip=SKIP, horizon=1000, version="e4-metrics-3")
ID_COLS = ("source", "method", "train_cond", "run_id", "seed", "policy_sha256", "eval_fp")


def metrics(E, crashed, horizon=1000):
    E = np.asarray(E, float); K = len(E)
    completed = (not crashed) and K == horizon
    pre = E[SKIP:K - 1] if crashed else E[SKIP:]          # cửa sổ W, bỏ bước rơi (bước rơi đã bị lấp ở rmse_pad)
    out = dict(completed=bool(completed), crash=bool(crashed), steps=K, coverage=K / horizon, time_to_failure=(K / 100.0) if crashed else float("nan"),
               rmse_c=float(np.sqrt(np.mean(E[SKIP:] ** 2))) if completed else float("nan"),
               max_err=float(E.max()) if K else float("nan"),
               rmse_pre=float(np.sqrt(np.mean(pre ** 2))) if len(pre) else float("nan"))
    # chẩn đoán (không phải metric chính, duyệt 28/11 mục E): từ bước 0 tới TRƯỚC bước rơi → có cả các tập rơi < 1 s
    pre0 = E[:K - 1] if crashed else E
    out.update(rmse_pre0=float(np.sqrt(np.mean(pre0 ** 2))) if len(pre0) else float("nan"),
               max_err_pre0=float(pre0.max()) if len(pre0) else float("nan"))
    for key, pad in (("rmse_pad", PAD), ("rmse_pad05", PAD_ALT)):
        e = np.concatenate([E, np.full(horizon - K, pad)]) if K < horizon else E.copy()
        if crashed and K:
            e[K - 1] = max(e[K - 1], pad)
        out[key] = float(np.sqrt(np.mean(e[SKIP:] ** 2)))
    return out


def euler_deg(q):
    from xsim_core.conventions import rotmat
    R = rotmat(q)
    return np.degrees([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def run_episode(env, policy=None, ref=None, seed=0, trace=None):
    """policy: callable obs → action (NumpyPolicy) hoặc None = Mellinger cmd100 (cùng đường lệnh).
    trace: đường dẫn .npz → lưu chuỗi thời gian (t, p, p_ref, e, action, RPM, roll/pitch/yaw, nghiêng, ω, trễ/τ đang dùng)."""
    obs, info = env.reset(seed=int(seed), options=dict(ref=ref))
    ctrl = None
    if policy is None:
        from experiments.track_baseline import make_ctrl
        ctrl = make_ctrl(env, 100); ctrl.reset()
    E, crashed, A, W = [], False, [], []
    T = dict(t=[], p=[], p_ref=[], action=[], rpm=[], euler_deg=[], tilt_deg=[], omega=[]) if trace else None
    for _ in range(env.max_steps):
        if ctrl:
            ctrl.state_cmd(env.s, env.ref.cmd16(env.t)); a = env.rpm_to_action(ctrl.att_to_rpm(env.s))
        else:
            a = policy(obs)
        A.append(np.clip(np.asarray(a, float), -1, 1))
        obs, r, term, trunc, inf = env.step(a)
        E.append(inf["err_p"]); W.append(float(np.abs(env.s.omega_b).max()))
        if T is not None:
            from xsim_core.conventions import rotmat
            T["t"].append(env.t); T["p"].append(env.s.pos.copy()); T["p_ref"].append(env._ref_now()[0].copy()); T["action"].append(A[-1])
            T["rpm"].append(np.asarray(inf.get("rpm"), float)); T["euler_deg"].append(euler_deg(env.s.quat))
            T["tilt_deg"].append(float(np.degrees(np.arccos(np.clip(rotmat(env.s.quat)[2, 2], -1, 1))))); T["omega"].append(env.s.omega_b.copy())
        if term:
            crashed = True; break
    out = metrics(E, crashed, env.max_steps)
    A = np.asarray(A)
    out.update(term_reason=term_reason(env) if crashed else ("completed" if out["completed"] else "truncated"),
               act_sat_frac=float((np.abs(A) >= 0.999).mean()) if len(A) else float("nan"),
               da_rms=float(np.sqrt(np.mean(np.diff(A, axis=0) ** 2))) if len(A) > 1 else float("nan"),
               omega_max=float(np.nanmax(W)) if W else float("nan"))
    if T is not None:
        Path(trace).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace, **{k: np.asarray(v) for k, v in T.items()}, err=np.asarray(E),
                            act_delay=getattr(env.act, "d", -1), act_tau=getattr(env.act, "tau", np.nan),
                            meta=json.dumps(dict(term_reason=out["term_reason"], completed=out["completed"], steps=out["steps"])))
    return out


def term_reason(env):
    """Lý do kết thúc khi rơi — cùng điều kiện với TrackEnv.step (có thể nhiều lý do cùng lúc)."""
    from envs.track_env import CRASH
    from xsim_core.conventions import rotmat
    s = env.s
    if not np.all(np.isfinite(s.vec())):
        return "nonfinite"
    p_r, _, _ = env._ref_now()
    r = []
    if s.pos[2] < CRASH["z_min"]: r.append("z_min")
    if float(rotmat(s.quat)[2, 2]) < np.cos(np.radians(CRASH["tilt_deg"])): r.append("tilt")
    if float(np.linalg.norm(s.pos - p_r)) > CRASH["err_max"]: r.append("err_max")
    return "+".join(r) or "unknown"


def eval_group(env, policy, group):
    return [dict(group=group, ep=label, init_seed=int(s), **run_episode(env, policy, ref, s)) for ref, s, label in episodes(group)]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy_identity(path):
    """Định danh đầy đủ của một actor. Nhãn `source` giữ dạng cũ sim/engine/train_cond/sN (tương thích), nhưng KHÔNG đủ để phân biệt
    phương pháp → thêm method, run_id, policy_sha256. method lấy từ meta, nếu thiếu suy từ tên run track_{sim}_{eng}_{cond}_{cfg}_s{seed}."""
    from xsim_core.policy_io import NumpyPolicy
    m = NumpyPolicy(path).meta
    run = m.get("run") or Path(path).parent.name
    method = m.get("method")
    if not method:
        cfg = m.get("ppo_config")
        if not cfg:
            parts = run.split("_")
            cfg = parts[-2] if len(parts) >= 6 and parts[-2] in ("A", "B") else "v11"
        method = f"ppo_{cfg}"
    tc = m.get("train_cond", m.get("cond", "nominal"))
    from envs.track_env_e4 import obs_kw, obs_tag
    tcl = tc + obs_tag(**obs_kw(m)) + ("_cv" if m.get("extractor") == "conv1d" else "")   # G0/G2: quan sát khác mặc định → nhãn nguồn riêng (vd. nominal_h8, nominal_h8m, nominal_h1r); G6: _cv = Conv1D
    return dict(source=f"{m.get('sim')}/{m.get('engine')}/{tcl}/s{m.get('seed')}", method=method, train_cond=tc, run_id=run,
                seed=int(m.get("seed")), policy_sha256=sha256_file(path))


def policy_obs_kw(path):
    from envs.track_env_e4 import obs_kw
    from xsim_core.policy_io import NumpyPolicy
    return obs_kw(NumpyPolicy(path).meta)


def mellinger_identity():
    from xsim_core.controllers.mellinger import load_gains
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(json.dumps({k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in load_gains("cf21B_500").items()}, sort_keys=True).encode())
    for f in ("xsim_core/controllers/mellinger.py", "experiments/track_baseline.py"):
        h.update((root / f).read_bytes())
    h.update(b"freq_att=100")
    return dict(source="mellinger_cmd100", method="mellinger_cmd100", train_cond="none", run_id="mellinger_cmd100", seed=-1, policy_sha256=h.hexdigest())


def eval_code_sha():
    """Hash mã ảnh hưởng tới kết quả một tập (env, adapter, lõi, metric, Mellinger, hồ sơ xe) — không gồm thống kê/notebook/test."""
    root = Path(__file__).resolve().parents[1]; h = hashlib.sha256()
    files = sorted(p for d in ("envs", "adapters", "xsim_core", "profiles") for p in (root / d).rglob("*") if p.suffix in (".py", ".json") and "__pycache__" not in p.parts)
    files += [root / "experiments" / "eval_e4.py", root / "experiments" / "track_baseline.py"]
    for p in files:
        h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def eval_fingerprint(env, level, code_sha):
    """Plant đã dựng (env.describe(): điều kiện, tham số adapter, actuator, rơi, khởi tạo) + level quỹ đạo + quy ước metric + mã."""
    d = dict(plant=env.describe(), level=level, metric=METRIC_CFG, code=code_sha)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:20]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="", help="một hoặc nhiều glob, ngăn bằng dấu phẩy"); ap.add_argument("--mellinger", action="store_true")
    ap.add_argument("--sims", default="pyb,mj,cf"); ap.add_argument("--engines", choices=["main", "dyn", "all"], default="main")
    ap.add_argument("--groups", default="test_id,standard,dev,ood_mag,struct_holdout"); ap.add_argument("--conds", default="nominal")
    ap.add_argument("--level", default="L2"); ap.add_argument("--out", required=True)
    ap.add_argument("--unlock-test-p3", action="store_true", help="v1.3: chỉ bật cho lượt đánh giá xác nhận P3 (một lần)")
    ap.add_argument("--unlock-test-p4", action="store_true", help="G0: chỉ bật cho lượt xác nhận G3 (một lần)")
    ap.add_argument("--unlock-test-p5", action="store_true", help="G3b: chỉ bật cho lượt xác nhận cơ chế (một lần)")
    ap.add_argument("--unlock-test-p6", action="store_true", help="G4c: chỉ bật cho lượt xác nhận 2M (một lần)")
    ap.add_argument("--unlock-test-p7", action="store_true", help="G5: chỉ bật cho lượt quy luật N_H (một lần)")
    ap.add_argument("--unlock-test-p8", action="store_true", help="G6: chỉ bật cho lượt Conv1D vs MLP (một lần; cf cùng lượt với phụ lục pyb/mj)")
    ap.add_argument("--trace", default="", help="nhãn tập cần lưu chuỗi thời gian, ngăn bằng dấu phẩy, vd. 'hover:s0,test_id:0'")
    a = ap.parse_args(argv)
    from envs.track_env_e4 import TrackEnvE4
    from xsim_core.policy_io import NumpyPolicy
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); f_csv = out / "eval_e4.csv"
    pols = sorted({f for g in a.policies.split(",") if g for f in glob.glob(g)})  # nhiều glob, ngăn bằng dấu phẩy
    sources = [(policy_identity(p), p) for p in pols] + ([(mellinger_identity(), None)] if a.mellinger else [])
    kws = {tuple(sorted(policy_obs_kw(p).items())) for p in pols}
    if len(kws) > 1:   # quan sát của env phải khớp actor → mỗi lần gọi chỉ một kiểu quan sát
        print(f"LỖI: các policy có kiểu quan sát khác nhau {sorted(kws)} — đánh giá mỗi kiểu ở một lần gọi/thư mục --out riêng"); return 2
    from envs.track_env_e4 import obs_kw
    okw = dict(next(iter(kws))) if kws else obs_kw({})
    assert sources, "không có policy nào và không bật --mellinger"
    labels = pd.Series([i["source"] for i, _ in sources])
    if labels.duplicated().any():   # hai actor khác nhau cùng nhãn nguồn (vd. cùng sim/seed/điều kiện train, khác phương pháp)
        print("LỖI: các actor sau trùng nhãn source — đánh giá ở thư mục --out riêng cho từng phương pháp:", labels[labels.duplicated()].tolist())
        return 2
    code_sha = eval_code_sha()
    groups, conds = a.groups.split(","), a.conds.split(",")
    locked = [g for g in groups if g in LOCKED_GROUPS]
    unlocked = {"test_p3": a.unlock_test_p3, "test_p4": a.unlock_test_p4, "test_p5": a.unlock_test_p5, "test_p6": a.unlock_test_p6, "test_p7": a.unlock_test_p7, "test_p8": a.unlock_test_p8}
    if [g for g in locked if not unlocked[g]]:
        print(f"LỖI: nhóm {[g for g in locked if not unlocked[g]]} bị khóa — chỉ đánh giá một lần với --unlock-{{nhóm}}")
        return 2
    for g in locked:
        from xsim_core.reference_e4 import split_fingerprint
        print(f"MỞ KHÓA {g} — dấu vân tay nội dung {split_fingerprint(g, GROUPS[g][2], a.level)}", flush=True)
    trace_eps = {x for x in a.trace.split(",") if x}
    targets = [(s, e) for s in a.sims.split(",") for e in (ENGINES[s] if a.engines == "all" else ENGINES[s][:1] if a.engines == "main" else ENGINES[s][1:])]
    done, D0 = set(), None
    if f_csv.exists():
        D0 = pd.read_csv(f_csv)
        missing = [c for c in ID_COLS if c not in D0.columns]
        if missing:
            print(f"LỖI: {f_csv} là định dạng cũ (thiếu {missing}) — không thể xác minh actor/cấu hình để resume. Dùng thư mục --out mới.")
            return 2
        done = set(zip(D0.source, D0.policy_sha256, D0.eval_fp, D0.target_sim, D0.target_engine, D0.cond, D0.group, D0.ep))
    t0, skipped, fps = time.time(), [], {}
    for sim, eng in targets:
        for cond in conds:
            try:
                env = TrackEnvE4(sim, eng, cond=cond, level=a.level, **okw)
            except ImportError as e:
                skipped.append(f"{sim}/{eng}/{cond}: {e}"); print("SKIP", skipped[-1]); continue
            try:
                efp = eval_fingerprint(env, a.level, code_sha); fps[(sim, eng, cond)] = efp
                if D0 is not None:   # cùng nhãn nguồn + cùng đích/điều kiện nhưng khác actor hoặc khác eval_fp → không trộn
                    for ident, _ in sources:
                        old = D0[(D0.source == ident["source"]) & (D0.target_sim == sim) & (D0.target_engine == eng) & (D0.cond == cond)]
                        bad = old[(old.policy_sha256 != ident["policy_sha256"]) | (old.eval_fp != efp)]
                        if len(bad):
                            print(f"LỖI: {f_csv} đã có {len(bad)} dòng của {ident['source']} → {sim}/{eng} [{cond}] với actor/eval_fp KHÁC "
                                  f"(cũ {bad.policy_sha256.iloc[0][:12]}/{bad.eval_fp.iloc[0]}, mới {ident['policy_sha256'][:12]}/{efp}). Dùng --out mới.")
                            return 2
                for ident, path in sources:
                    pol = NumpyPolicy(path) if path else None
                    src = ident["source"]
                    for g in groups:
                        todo = [x for x in episodes(g) if (src, ident["policy_sha256"], efp, sim, eng, cond, g, x[2]) not in done]
                        if not todo:
                            continue
                        t1 = time.time(); rows = []
                        for ref, s, label in todo:
                            tr = (out / "traces" / f"{ident['run_id']}__{sim}_{eng}__{cond}__{label.replace(':', '-')}.npz") if label in trace_eps else None
                            rows.append(dict(source=src, policy_path=path or "", target_sim=sim, target_engine=eng, cond=cond, group=g, ep=label,
                                             init_seed=int(s), **run_episode(env, pol, ref, s, trace=tr),
                                             **{k: ident[k] for k in ID_COLS if k not in ("source", "eval_fp")}, eval_fp=efp))
                        pd.DataFrame(rows).to_csv(f_csv, mode="a", header=not f_csv.exists(), index=False)
                        print(f"{src} → {sim}/{eng} [{cond}] {g}: {len(rows)} tập, {time.time() - t1:.0f} s", flush=True)
            finally:
                env.close()
    D = pd.read_csv(f_csv) if f_csv.exists() else pd.DataFrame()
    exp = {(i["source"], i["policy_sha256"], fps.get((s, e, c)), s, e, c, g, x[2]) for i, _ in sources for s, e in targets for c in conds for g in groups for x in episodes(g)}
    got = set(zip(D.source, D.policy_sha256, D.eval_fp, D.target_sim, D.target_engine, D.cond, D.group, D.ep)) if len(D) else set()
    dup = int(D.duplicated(["source", "policy_sha256", "eval_fp", "target_sim", "target_engine", "cond", "group", "ep"]).sum()) if len(D) else 0
    gate = dict(expected=len(exp), got=len(exp & got), missing=len(exp - got), duplicates=dup, skipped=skipped,
                coverage_ok=bool(not (exp - got) and dup == 0 and not skipped))
    json.dump(dict(gate=gate, args=vars(a), seconds=time.time() - t0, eval_code_sha=code_sha, eval_fp={"/".join(k): v for k, v in fps.items()},
                   actors=[i for i, _ in sources]), open(out / "eval_e4_meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"GATE eval_e4: {'ĐỦ' if gate['coverage_ok'] else 'THIẾU'} {gate['got']}/{gate['expected']}, trùng {dup}, skip {len(skipped)}")
    return 0 if gate["coverage_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
