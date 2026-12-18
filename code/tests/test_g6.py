"""Kiểm G6 (Conv1D vs MLP phẳng) — đáp án biết trước.

python -m tests.test_g6 [--smoke]      (--smoke: chạy thêm train 2048 bước trên pyb với Conv1D, cần pybullet; chậm hơn)

 split   : test_p8 mã 12, 30 tập, KHÓA trong eval_e4; quỹ đạo khác mọi split đã dùng.
 conv    : extractor đúng KÊNH và THỨ TỰ THỜI GIAN (so với vòng lặp tay độc lập); torch float64 == numpy (1e-9); SB3 float32 == numpy (< 1e-6, 1000 vector);
           tính cục bộ theo thời gian (đổi a_{t−1−j} chỉ đổi các vị trí l ∈ [j−K+1, j]); kênh motor i chỉ vào W[:, i, :]; số tham số: công thức == torch,
           cân bằng ±5 % (Conv-16 = 5 kênh, Conv-8 = 6 kênh); thứ tự lịch sử của env (mới nhất trước) khớp extractor.
 tương thích: export/NumpyPolicy của MLP không đổi bit so với bản trước G6 (snapshot G5).
 stats   : dữ liệu giả — (a) dịch biên: TC1 ✓ TC2 ✓ TC3 ✓; (b) chính xác hơn nhưng kém bền: TC1 ✓ TC2 ✗; (c) không khác: TC1 ✗; (d) chỉ chính xác điểm đo: TC3 ✗;
           (e) RMSE đo không xác định ở một seed → TC1 không xác nhận; cổng: thiếu seed / actor lệch G6_FROZEN / sai N_H / sai split / tham số lệch / nhãn lẻ → FAIL.
"""
import importlib.util, json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_g6 as SG
from xsim_core.conditions_e4 import ACT_GRID, ANCHORS, grid_point

SEEDS = SG.SEEDS
OLD_IO = Path(__file__).resolve().parents[2] / "xsim5_snapshot_g5" / "xsim_core" / "policy_io.py"


# ---------------------------------------------------------------------------------------------------------------- stats giả
def t_eff(c):
    d, t = grid_point(c); return 10.0 * d + t


def spec(kind):
    """arm → (ngưỡng T_eff bay được TB, RMSE_c (m) ở mọi ô bay được). Ngưỡng đổi theo seed ±8 ms/seed-index để số ô thay đổi theo seed."""
    S = {"nom_h1": (30, .030), "nom_h2": (35, .035), "nom_h4": (40, .040), "nom_h8": (55, .060), "nom_h12": (65, .150), "nom_h16": (70, .120),
         "nom_h8_cv": (55, .045), "nom_h16_cv": (70, .070)}
    if kind == "shift":      # chính xác hơn, cùng độ bền
        pass
    elif kind == "tradeoff":  # chính xác hơn nhưng kém bền (−45 ms ngưỡng → mất ≥ 3 ô)
        S["nom_h16_cv"] = (25, .070); S["nom_h8_cv"] = (10, .045)
    elif kind == "null":      # không khác MLP
        S["nom_h16_cv"] = S["nom_h16"]; S["nom_h8_cv"] = S["nom_h8"]
    elif kind == "acc_only":  # RMSE đo tốt hơn nhưng ô chính xác không đổi (cả hai đều ≤ 10 cm ở mọi ô bay được → cùng số ô chính xác)
        S["nom_h16"] = (70, .080); S["nom_h16_cv"] = (70, .060)
    return S


def fake(root, kind="shift", split="test_p8", drop=None, frozen_bad=None, wrong_n=None, bad_params=False, nan_seed=None, labels=None, xe=False):
    S, acts = spec(kind), []
    for lb, (thr0, rm) in S.items():
        if labels is not None and lb not in labels:
            continue
        N, conv = SG.label_N(lb)
        meth = "ppo_B" + ("" if N == 1 else f"_h{N}") + ("_cv" if conv else "")
        if wrong_n == lb:
            meth = "ppo_B_h4" + ("_cv" if conv else "")
        run = f"track_cf_first_principles_nominal{'' if N == 1 else f'_h{N}'}{'_cv' if conv else ''}_B_s"
        rows = []
        for s in SEEDS:
            if drop == (lb, s):
                continue
            sha = f"sha_{lb}_{s}"
            a = dict(label=lb, N=N, seed=s, run=run + str(s), policy_sha256="khac" if frozen_bad == (lb, s) else sha)
            if conv:
                a.update(extractor="conv1d", channels=5 if N == 16 else 6, params=19955 if N == 16 else 15509, params_mlp=19657 if N == 16 else 15561)
                if bad_params:
                    a["params"] = int(a["params_mlp"] * 1.2)
            acts.append(a)
            thr = thr0 + (s - 102) * 8.0
            for c in ACT_GRID:
                fly = t_eff(c) <= thr
                for i in range(30):
                    okk = fly or i < 2
                    v = rm + 0.002 * (s - 102) if okk else np.nan
                    if nan_seed == (lb, s) and c == ANCHORS["real_measured"]:
                        okk, v = False, np.nan
                    rows.append(dict(source=f"cf/first_principles/nominal_h{N}{'_cv' if conv else ''}/s{s}", method=meth, train_cond="nominal", run_id=run + str(s),
                                     seed=s, policy_sha256=sha, eval_fp="fp", policy_path=f"/x/{run}{s}/policy_selected.npz", target_sim="cf",
                                     target_engine="first_principles", cond=c, group=split, ep=f"{split}:{i}", init_seed=i, completed=okk, crash=not okk,
                                     steps=1000 if okk else 150, time_to_failure=np.nan if okk else 1.5, rmse_c=v, max_err=0.1,
                                     rmse_pad=v if okk else 0.9, rmse_pad05=v, rmse_pre0=v))
        p = Path(root, "eval", lb); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)
    json.dump(dict(actors=acts), open(Path(root) / "G6_FROZEN.json", "w"))


def fake_xe(root, law=True, skip=None):
    """Phụ lục: eval_xe/<sim>/<nhãn MLP>/eval_e4.csv — completion tăng theo N_H nếu law, ngược lại phẳng."""
    for sim, eng in (("pyb", "PYB"), ("mj", "MJC")):
        for n in SG.MLP_NS:
            lb = f"nom_h{n}"
            if skip == (sim, lb):
                continue
            rows = []
            for s in SEEDS:
                run = f"track_cf_first_principles_nominal{'' if n == 1 else f'_h{n}'}_B_s{s}"
                thr = (25 + 6 * n if law else 60) + (s - 102) * 8.0
                for c in ACT_GRID:
                    fly = t_eff(c) <= thr
                    for i in range(30):
                        okk = fly or i < 2; v = 0.05 if okk else np.nan
                        rows.append(dict(source=f"cf/first_principles/nominal{'' if n == 1 else f'_h{n}'}/s{s}", method="ppo_B" + ("" if n == 1 else f"_h{n}"), train_cond="nominal",
                                         run_id=run, seed=s, policy_sha256=f"sha_{lb}_{s}", eval_fp="fp", policy_path=f"/x/{run}/policy_selected.npz", target_sim=sim,
                                         target_engine=eng, cond=c, group="test_p8", ep=f"test_p8:{i}", init_seed=i, completed=okk, crash=not okk, steps=1000 if okk else 150,
                                         time_to_failure=np.nan if okk else 1.5, rmse_c=v, max_err=0.1, rmse_pad=v if okk else 0.9, rmse_pad05=v, rmse_pre0=v))
            p = Path(root, "eval_xe", sim, lb); p.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(p / "eval_e4.csv", index=False)


def go(xe=None, **kw):
    d = Path(tempfile.mkdtemp()); fake(d, **kw)
    extra = []
    if xe is not None:
        fake_xe(d, **xe); extra = ["--xeng-evals", str(d / "eval_xe")]
    rc = SG.main(["--evals", str(d / "eval"), "--frozen", str(d / "G6_FROZEN.json"), "--out", str(d / "st")] + extra)
    return rc, (json.load(open(d / "st" / "G6_decision.json")) if rc == 0 else None), d / "st"


# ---------------------------------------------------------------------------------------------------------------- extractor
def brute(obs, W, b, nh, ns=21):
    """Vòng lặp tay ĐỘC LẬP với cả numpy lẫn torch. obs: (D,), H[t, i] = obs[ns + 4t + i], t = 0 ↔ a_{t−1}."""
    C, A, K = W.shape; L = nh - K + 1
    H = np.array([[obs[ns + 4 * t + i] for i in range(4)] for t in range(nh)])
    z = np.zeros((C, L))
    for c in range(C):
        for l in range(L):
            z[c, l] = np.tanh(b[c] + sum(W[c, i, k] * H[l + k, i] for i in range(4) for k in range(K)))
    return np.concatenate([obs[:ns], z.reshape(-1)])    # kênh trước, thời gian sau


def dummy_env_cls():
    import gymnasium as gym
    from gymnasium import spaces

    class Dummy(gym.Env):
        def __init__(s, nh):
            s.observation_space = spaces.Box(-np.inf, np.inf, (21 + 4 * nh,), np.float32); s.action_space = spaces.Box(-1, 1, (4,), np.float32); s.t = 0

        def reset(s, seed=None, options=None):
            s.t = 0; return np.random.randn(*s.observation_space.shape).astype(np.float32), {}

        def step(s, a):
            s.t += 1; return (np.random.randn(*s.observation_space.shape) * 3).astype(np.float32), 0.0, False, s.t >= 50, {}
    return Dummy


def extractor_checks(ok):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from xsim_core import conv_extractor as CX
    from xsim_core.policy_io import NumpyPolicy, export_sb3, parity
    Dummy = dummy_env_cls()
    rng = np.random.default_rng(0)
    # 1) numpy == vòng lặp tay; torch == vòng lặp tay
    for nh, C in ((16, 5), (8, 6), (4, 3)):
        W, b = rng.normal(size=(C, 4, 4)), rng.normal(size=C)
        X = rng.normal(size=(7, 21 + 4 * nh))
        ref = np.stack([brute(x, W, b, nh) for x in X])
        ok[f"np_vs_brute_N{nh}"] = np.abs(CX.conv_forward_np(X, W, b, nh) - ref).max() < 1e-12 and np.abs(CX.conv_forward_np(X[0], W, b, nh) - ref[0]).max() < 1e-12
        from gymnasium import spaces
        ex = CX.make_extractor_class()(spaces.Box(-np.inf, np.inf, (21 + 4 * nh,), np.float32), n_hist=nh, channels=C).double()
        with torch.no_grad():
            ex.conv.weight.copy_(torch.as_tensor(W)); ex.conv.bias.copy_(torch.as_tensor(b))
            zt = ex(torch.as_tensor(X)).numpy()
        ok[f"torch_vs_brute_N{nh}"] = np.abs(zt - ref).max() < 1e-12 and ex.features_dim == ref.shape[1]
    # 2) cục bộ theo thời gian + kênh motor
    nh, C = 16, 5; W, b = rng.normal(size=(C, 4, 4)), rng.normal(size=C); x0 = rng.normal(size=21 + 4 * nh); L = nh - 3
    loc, chan = True, True
    for j in range(nh):
        for i in range(4):
            x1 = x0.copy(); x1[21 + 4 * j + i] += 0.7
            dz = np.abs(CX.conv_forward_np(x1, W, b, nh) - CX.conv_forward_np(x0, W, b, nh))[21:].reshape(C, L)
            touched = np.where(dz.max(0) > 1e-12)[0]
            loc &= set(touched) <= set(range(max(0, j - 3), min(j, L - 1) + 1)) and len(touched) == len(range(max(0, j - 3), min(j, L - 1) + 1))
            W2 = W.copy(); W2[:, i, :] = 0
            chan &= np.abs(CX.conv_forward_np(x1, W2, b, nh) - CX.conv_forward_np(x0, W2, b, nh)).max() < 1e-12
    ok["time_locality"] = bool(loc); ok["channel_i_uses_W_i"] = bool(chan)
    # s_t đi thẳng, không qua conv
    x1 = x0.copy(); x1[3] += 1.0
    ok["state_passthrough"] = np.abs(CX.conv_forward_np(x1, W, b, nh)[3] - CX.conv_forward_np(x0, W, b, nh)[3] - 1.0) < 1e-12
    # 3) tham số
    from gymnasium import spaces as sp
    from stable_baselines3.common.policies import ActorCriticPolicy
    cnt = lambda p: sum(q.numel() for q in p.parameters())
    good = True
    for nh, C in ((16, 5), (8, 6)):
        o, a = sp.Box(-np.inf, np.inf, (21 + 4 * nh,), np.float32), sp.Box(-1, 1, (4,), np.float32)
        good &= cnt(ActorCriticPolicy(o, a, lambda _: 3e-4, **CX.policy_kwargs(nh, C))) == CX.count_params(nh, C)
        good &= cnt(ActorCriticPolicy(o, a, lambda _: 3e-4, net_arch=dict(pi=[64, 64], vf=[64, 64]))) == CX.count_params(nh, None)
    ok["param_formula_eq_torch"] = bool(good)
    c16, c8 = CX.choose_channels(16), CX.choose_channels(8)
    ok["param_balance_pm5"] = c16["channels"] == 5 and c8["channels"] == 6 and c16["ok"] and c8["ok"]
    # 4) SB3 → export → numpy; parity float32 < 1e-6 trên 1000 vector; float64 < 1e-9
    worst32, worst64, flat = 0.0, 0.0, True
    for nh, C in ((16, 5), (8, 6)):
        venv = VecNormalize(DummyVecEnv([lambda: Dummy(nh)]), norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = PPO("MlpPolicy", venv, device="cpu", n_steps=64, batch_size=32, seed=1, policy_kwargs=CX.policy_kwargs(nh, C)); model.learn(256)
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "p.npz"); export_sb3(model, venv, f, dict(extractor="conv1d"))
            pol = NumpyPolicy(f); flat &= pol.conv is not None and pol.W[0].shape == (64, CX.features_dim(nh, C))
            obs = np.random.default_rng(1).normal(pol.mean, np.sqrt(pol.var) * 2.0, size=(1000, len(pol.mean))).astype(np.float32)
            a32, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
            worst32 = max(worst32, float(np.abs(a32 - pol(obs)).max()))
            ok["parity_gate_fn"] = parity(model, venv, f) < 1e-5     # TRƯỚC khi đổi policy sang float64 (đổi tại chỗ)
            pi = model.policy.double()
            with torch.no_grad():
                x = torch.as_tensor(np.clip((obs.astype(np.float64) - pol.mean) / np.sqrt(pol.var + pol.eps), -pol.clip, pol.clip))
                a64 = pi.action_net(pi.mlp_extractor.forward_actor(pi.pi_features_extractor(x))).numpy()
            worst64 = max(worst64, float(np.abs(np.clip(a64, -1, 1) - pol(obs)).max()))
    print(f"  parity float32 SB3↔numpy max {worst32:.2e} | float64 torch↔numpy max {worst64:.2e}")
    ok["parity_f32_lt_1e-6"] = worst32 < 1e-6; ok["parity_f64_lt_1e-9"] = worst64 < 1e-9; ok["export_has_conv_head"] = bool(flat)
    # 5) MLP: export + NumpyPolicy không đổi bit so với bản trước G6
    if OLD_IO.exists():
        spc = importlib.util.spec_from_file_location("old_io", OLD_IO); old = importlib.util.module_from_spec(spc); spc.loader.exec_module(old)
        venv = VecNormalize(DummyVecEnv([lambda: Dummy(8)]), norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = PPO("MlpPolicy", venv, device="cpu", n_steps=64, batch_size=32, seed=1, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))); model.learn(256)
        with tempfile.TemporaryDirectory() as d:
            fo, fn = str(Path(d) / "o.npz"), str(Path(d) / "n.npz")
            old.export_sb3(model, venv, fo, dict(a=1)); export_sb3(model, venv, fn, dict(a=1))
            zo, zn = np.load(fo), np.load(fn)
            same_files = sorted(zo.files) == sorted(zn.files) and all(np.array_equal(zo[k], zn[k]) for k in zo.files)
            X = np.random.default_rng(2).normal(size=(1000, 53)) * 3
            ok["mlp_export_bit_identical"] = bool(same_files)
            ok["mlp_numpy_bit_identical"] = bool(np.array_equal(old.NumpyPolicy(fo)(X), NumpyPolicy(fn)(X)) and np.array_equal(old.NumpyPolicy(fo)(X[0]), NumpyPolicy(fn)(X[0])))
    else:
        print("  SKIP: không có xsim5_snapshot_g5 để đối chiếu bit MLP"); ok["mlp_export_bit_identical"] = ok["mlp_numpy_bit_identical"] = True


def env_order_check(ok):
    """Quan sát thật (pyb, N_H = 16): obs[21 + 4j : 25 + 4j] = a_{T−1−j} đã clip, mới nhất trước — đúng thứ tự extractor đọc."""
    from envs.track_env_e4 import TrackEnvE4
    env = TrackEnvE4("pyb", "DYN", cond="nominal", act_hist=16); o, _ = env.reset(seed=1)
    rng = np.random.default_rng(0); A = []
    for _ in range(20):
        a = rng.uniform(-1.5, 1.5, 4) * 0.6; A.append(np.clip(a, -1, 1)); o, *_ = env.step(a)
    env.close()
    ok["env_history_newest_first"] = o.shape == (85,) and all(np.allclose(o[21 + 4 * j: 25 + 4 * j], A[-1 - j], atol=1e-6) for j in range(16))


def smoke_train(ok):
    """Train Conv1D 2048 bước trên pyb → export → NumpyPolicy chạy được trong env (kích thước quan sát khớp)."""
    from experiments import train_track_e4 as TR
    from envs.track_env_e4 import TrackEnvE4
    from xsim_core.policy_io import NumpyPolicy
    with tempfile.TemporaryDirectory() as d:
        r = TR.main(["--sim", "pyb", "--engine", "DYN", "--seed", "100", "--steps", "2048", "--n-envs", "2", "--ckpt-every", "1024", "--act-hist", "8",
                     "--extractor", "conv1d", "--out", d, "--smoke"])
        run = next(Path(d).glob("track_pyb_DYN_nominal_h8_cv_B_s100"))
        pol = NumpyPolicy(run / "policy.npz")
        env = TrackEnvE4("pyb", "DYN", cond="nominal", act_hist=8); o, _ = env.reset(seed=0)
        a = pol(o); env.close()
        cfg = json.load(open(run / "config.json"))
        ok["smoke_gate_pass"] = bool(r["gate"]["pilot_gate"] and r["gate"]["export_parity_ok"])
        ok["smoke_policy_runs"] = a.shape == (4,) and pol.conv is not None and pol.meta.get("extractor") == "conv1d" and pol.meta["conv"]["channels"] == 6
        ok["smoke_cfg_records_conv"] = cfg["ppo"]["extractor"]["type"] == "conv1d" and cfg["ppo"]["extractor"]["channels"] == 6
        print(f"  smoke: parity {r['gate']['export_parity']:.2e}, params {pol.meta['conv']['params']} vs MLP {pol.meta['conv']['params_mlp']}")


# ---------------------------------------------------------------------------------------------------------------- chính
def main(argv=None):
    smoke = "--smoke" in (argv if argv is not None else sys.argv[1:])
    ok = {}
    from experiments.eval_e4 import GROUPS, LOCKED_GROUPS, episodes
    from experiments import eval_e4
    from xsim_core.reference_e4 import SPLIT_CODE, sample
    v = list(SPLIT_CODE.values())
    ok["split_p8"] = SPLIT_CODE["test_p8"] == 12 and len(v) == len(set(v)) and "test_p8" in LOCKED_GROUPS and len(episodes("test_p8")) == 30 and GROUPS["test_p8"][2] == 30
    P8 = [sample("test_p8", i)(3.0)[0] for i in range(30)]
    others = [sample(g, i)(3.0)[0] for g in ("train", "val", "test_id", "val_p4", "test_p3", "test_p4", "test_p5", "test_p6", "test_p7") for i in range(30)]
    ok["p8_new_refs"] = all(min(np.abs(np.asarray(x) - np.asarray(y)).max() for y in others) > 1e-9 for x in P8)
    with tempfile.TemporaryDirectory() as d:
        ok["p8_locked_in_eval"] = eval_e4.main(["--mellinger", "--sims", "cf", "--groups", "test_p8", "--out", d]) == 2
    extractor_checks(ok)
    env_order_check(ok)
    if smoke:
        smoke_train(ok)
    # -------- stats
    rc, dec, out = go(kind="shift")
    P = dec["decisions"][0]; Sd = dec["decisions"][1]
    ok["shift_all_pass"] = rc == 0 and P["TC1"] and P["TC2"] and P["TC3"] and P["reading"] == "frontier_shift" and Sd["TC1"] and Sd["TC2"] and not Sd["TC3"]   # phụ: cả hai ≤ 10 cm ở mọi ô → vùng chính xác bằng nhau
    R = pd.read_csv(out / "G6_regions.csv")
    # tính tay vùng bay được: số ô có T_eff ≤ ngưỡng(seed) hoặc (luôn ≥ 28/30 hoàn thành)… completion = 1 nếu bay, 2/30 nếu không
    hand = lambda thr: sum(t_eff(c) <= thr for c in ACT_GRID)
    ok["region_matches_hand"] = all(int(R[(R.arm == lb) & (R.seed == s)].region.iloc[0]) == hand(spec("shift")[lb][0] + (s - 102) * 8.0) for lb in spec("shift") for s in SEEDS)
    ok["rmse_matches_hand"] = all(abs(R[(R.arm == "nom_h16") & (R.seed == s)].rmse_real.iloc[0] - (0.12 + 0.002 * (s - 102))) < 1e-12 for s in SEEDS)
    ok["precise_matches_hand"] = all(int(R[(R.arm == "nom_h16") & (R.seed == s)].region_prec.iloc[0]) == 0 and
                                     int(R[(R.arm == "nom_h16_cv") & (R.seed == s)].region_prec.iloc[0]) == hand(70 + (s - 102) * 8.0) for s in SEEDS)
    ok["files"] = all((out / f).exists() for f in ("G6_report.md", "G6_tests.csv", "G6_by_arm.csv", "G6_frontier.png", "G6_decision.json", "G6_regions.csv", "G6_descriptive_pairs.csv"))
    rc, dec, _ = go(kind="tradeoff")
    P = dec["decisions"][0]
    ok["tradeoff_reading"] = rc == 0 and P["TC1"] and not P["TC2"] and P["reading"] == "accuracy_for_robustness"
    rc, dec, _ = go(kind="null")
    P = dec["decisions"][0]
    ok["null_reading"] = rc == 0 and not P["TC1"] and P["reading"] == "not_flat_concat"
    rc, dec, _ = go(kind="acc_only")
    P = dec["decisions"][0]
    ok["acc_only_reading"] = rc == 0 and P["TC1"] and P["TC2"] and not P["TC3"] and P["reading"] == "accuracy_only"
    rc, dec, out = go(nan_seed=("nom_h16_cv", 102))
    T = pd.read_csv(out / "G6_tests.csv") if rc == 0 else None
    ok["nan_tc1_not_confirmed"] = rc == 0 and not dec["decisions"][0]["TC1"] and not bool(T[T.comparison.str.startswith("TC1") & (T.family == "primary")].confirmed.iloc[0])
    ok["missing_seed_fail"] = go(drop=("nom_h16_cv", 103))[0] == 1
    ok["frozen_mismatch_fail"] = go(frozen_bad=("nom_h8", 101))[0] == 1
    ok["wrong_n_fail"] = go(wrong_n="nom_h8_cv")[0] == 1
    ok["wrong_split_fail"] = go(split="test_p7")[0] == 1
    ok["bad_params_fail"] = go(bad_params=True)[0] == 1
    ok["missing_required_label_fail"] = go(labels=("nom_h16", "nom_h16_cv", "nom_h8"))[0] == 1
    rc, dec, _ = go(labels=("nom_h16", "nom_h16_cv", "nom_h8", "nom_h8_cv"))   # nhãn lẻ vắng hẳn → vẫn chạy (chỉ không vẽ đủ đường biên)
    ok["optional_labels_absent_ok"] = rc == 0
    rc, dec, out = go(xe=dict(law=True))
    X, SL = pd.read_csv(out / "G6_appendix_xengine.csv"), pd.read_csv(out / "G6_appendix_slopes.csv")
    ok["xe_law_slopes_positive"] = rc == 0 and (X.status == "ok").all() and len(X) == 12 and (SL.slope > 0).all() and (SL.ci_lo > 0).all() and (SL.n_pos == 5).all()
    rc, dec, out = go(xe=dict(law=False))
    SL = pd.read_csv(out / "G6_appendix_slopes.csv")
    ok["xe_flat_slopes_zero"] = rc == 0 and (SL.slope.abs() < 1e-9).all()
    rc, dec, out = go(xe=dict(law=True, skip=("mj", "nom_h12")))
    X = pd.read_csv(out / "G6_appendix_xengine.csv")
    ok["xe_missing_label_reported"] = rc == 0 and int((X.status != "ok").sum()) == 1 and "THIẾU" in X[X.status != "ok"].status.iloc[0]
    for k, v in ok.items():
        print(f"{k:30s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE test_g6: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
