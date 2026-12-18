"""G2 (08/12): kiểm các tùy chọn quan sát mới (lịch sử hover, RPM), DR theo khoảng đo, nhãn và lưới val. Không cần SB3.

python -m tests.test_g2_obs [--sim cf] [--old-code <code trước G2>]

O1 (chỉ khi có --old-code) mặc định (N_H = 1) và N_H = 8 thật bit-trùng code trước G2 (3 điều kiện, gồm DR cũ).
O2 hist_mode=hover: 25 chiều đầu, reward, term trùng N_H = 1; phần lịch sử luôn = action hover.
O3 obs_rpm: 4 chiều cuối = RPM đang áp (info["rpm"]) / rpm_hover − 1; = 0 lúc reset; phần còn lại trùng mặc định.
O4 kích thước obs = obs_dim(...) cho mọi tổ hợp; hover với N_H = 1 bị từ chối.
O5 obs_tag/obs_kw: mặc định → "" (tên/nhãn cũ); _h8, _h8m, _h1r, _h8r; parse_source bỏ đúng hậu tố.
O6 dr_act_meas: trễ ∈ {1, 2} ≈ 50/50, τ ∈ [30, 60] ms; reset của env áp đúng giá trị rút.
O7 select_ckpt.val_conds_for: dr_act_meas → 4 góc hộp đo; dr_act_common giữ 5 điểm protocol v1.3.
O8 eval_e4: từ chối trộn kiểu quan sát; policy RPM giả chạy đủ tập với đúng kích thước obs, nhãn nguồn có hậu tố _h1r.
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ENG = dict(pyb="DYN", mj="DYN", cf=None)


def rollout(sim, cond, seed=5, T=200, **kw):
    from envs.track_env_e4 import TrackEnvE4
    env = TrackEnvE4(sim, ENG[sim], cond=cond, **kw)
    rng = np.random.default_rng(seed)
    o, _ = env.reset(seed=seed); O, R, D, RPM = [o], [], [], []
    for _ in range(T):
        a = rng.uniform(-1.3, 1.3, 4) * 0.3
        o, r, te, tr, info = env.step(a); O.append(o); R.append(r); D.append(te); RPM.append(info["rpm"])
        if te or tr:
            break
    hr = float(env.vehicle.hover_rpm); env.close()
    return np.array(O), np.array(R), np.array(D), np.array(RPM), hr


OLD = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from envs.track_env_e4 import TrackEnvE4
sim, eng, cond, nh, out = sys.argv[2], (None if sys.argv[3] == "None" else sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
env = TrackEnvE4(sim, eng, cond=cond, act_hist=nh); rng = np.random.default_rng(5)
o, _ = env.reset(seed=5); O, R = [o], []
for _ in range(200):
    o, r, te, tr, _ = env.step(rng.uniform(-1.3, 1.3, 4) * 0.3); O.append(o); R.append(r)
    if te or tr: break
np.savez(out, O=np.array(O), R=np.array(R))
"""


def make_fake_policy(path, obs_kw, seed=0):
    from envs.track_env_e4 import obs_dim
    d = obs_dim(**obs_kw); r = np.random.default_rng(seed)
    arrs = dict(W0=r.normal(0, .01, (64, d)), b0=np.zeros(64), W1=r.normal(0, .01, (64, 64)), b1=np.zeros(64), W2=r.normal(0, .01, (4, 64)),
                b2=np.zeros(4), obs_mean=np.zeros(d), obs_var=np.ones(d), clip_obs=np.array(10.), epsilon=np.array(1e-8), n_layers=np.array(3))
    m = dict(sim="pyb", engine="DYN", seed=seed, cond="nominal", train_cond="nominal", method="ppo_B", run=path.parent.name, **obs_kw)
    path.parent.mkdir(parents=True, exist_ok=True); np.savez(path, **arrs, meta=np.array(json.dumps(m)))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sim", default="cf"); ap.add_argument("--old-code", default="")
    a = ap.parse_args(argv); ok = {}; S = a.sim
    from envs.track_env_e4 import TrackEnvE4, obs_dim, obs_kw, obs_tag

    if a.old_code:
        same = True
        for c in ("nominal", "act_slow", "dr_act_common"):
            for nh in (1, 8):
                with tempfile.TemporaryDirectory() as td:
                    f, sf = Path(td) / "o.npz", Path(td) / "o.py"; sf.write_text(OLD)
                    subprocess.run([sys.executable, str(sf), a.old_code, S, str(ENG[S]), c, str(nh), str(f)], check=True, capture_output=True)
                    Z = np.load(f); O, R, *_ = rollout(S, c, act_hist=nh)
                    same &= Z["O"].shape == O.shape and np.array_equal(Z["O"], O) and np.array_equal(Z["R"], R)
        ok["O1_bit_identical_pre_g2"] = bool(same)

    o2, o3 = True, True
    for c in ("nominal", "dr_act_meas"):
        O1, R1, D1, P1, hr = rollout(S, c)
        Oh, Rh, Dh, _, _ = rollout(S, c, act_hist=8, hist_mode="hover")
        e = TrackEnvE4(S, ENG[S], cond=c, act_hist=8, hist_mode="hover"); e.reset(seed=5); hov = e.a_hover.copy(); e.close()
        o2 &= Oh.shape == (len(O1), 53) and np.array_equal(Oh[:, :25], O1) and np.array_equal(Rh, R1) and np.array_equal(Dh, D1)
        o2 &= np.allclose(Oh[:, 25:], np.tile(hov, 7)[None, :], atol=1e-6)
        Or, Rr, Dr_, Pr, _ = rollout(S, c, obs_rpm=True)
        o3 &= Or.shape == (len(O1), 29) and np.array_equal(Or[:, :25], O1) and np.array_equal(Rr, R1)
        o3 &= np.allclose(Or[0, 25:], 0, atol=1e-6) and np.allclose(Or[1:, 25:], Pr / hr - 1.0, atol=1e-5)
        O8r, _, _, P8, _ = rollout(S, c, act_hist=8, obs_rpm=True); O8, *_ = rollout(S, c, act_hist=8)
        o3 &= np.array_equal(O8r[:, :53], O8) and np.allclose(O8r[1:, 53:], P8 / hr - 1.0, atol=1e-5)
    ok["O2_hover_history"] = bool(o2); ok["O3_rpm_obs"] = bool(o3)

    dims = True
    for kw in (dict(), dict(act_hist=8), dict(act_hist=8, hist_mode="hover"), dict(obs_rpm=True), dict(act_hist=8, obs_rpm=True)):
        e = TrackEnvE4(S, ENG[S], **kw); o, _ = e.reset(seed=0); dims &= o.shape == (obs_dim(**obs_kw(kw)),) == e.observation_space.shape; e.close()
    try:
        TrackEnvE4(S, ENG[S], act_hist=1, hist_mode="hover"); dims = False
    except AssertionError:
        pass
    ok["O4_dims_and_guard"] = bool(dims)

    from experiments.stats_e4 import parse_source
    tags = [obs_tag(**obs_kw(k)) for k in ({}, dict(act_hist=8), dict(act_hist=8, hist_mode="hover"), dict(obs_rpm=True), dict(act_hist=8, obs_rpm=True))]
    ok["O5_tags"] = tags == ["", "_h8", "_h8m", "_h1r", "_h8r"] and all(parse_source(f"cf/first_principles/dr_act_meas{t}/s1")[2] == "dr_act_meas" for t in tags)

    from xsim_core.conditions_e4 import draw_actuator
    rng = np.random.default_rng(0); dr = [draw_actuator("dr_act_meas", rng) for _ in range(4000)]
    d = np.array([x["act_delay"] for x in dr]); t = np.array([x["act_tau"] for x in dr])
    g6 = set(d) == {1, 2} and abs((d == 2).mean() - 0.5) < 0.03 and t.min() >= 0.03 and t.max() <= 0.06 and abs(t.mean() - 0.045) < 0.001
    e = TrackEnvE4(S, ENG[S], cond="dr_act_meas")
    for k in range(20):
        _, info = e.reset(seed=k); g6 &= info["dr_delay"] in (1, 2) and 0.03 <= info["dr_tau"] <= 0.06 and e.act.d == info["dr_delay"]
    e.close()
    ok["O6_dr_meas"] = bool(g6)

    from experiments.select_ckpt import val_conds_for
    ok["O7_val_grids"] = (val_conds_for(dict(cond="dr_act_meas"), None)[1] == ["g_d1_t30", "g_d1_t60", "g_d2_t30", "g_d2_t60"]
                          and val_conds_for(dict(cond="dr_act_common"), None)[1] == ["act_none", "nominal", "act_slow", "act_d0_t60", "act_d2_t0"])

    from experiments.eval_e4 import main as ev
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td, "r1", "policy_selected.npz"), Path(td, "r2", "policy_selected.npz")
        make_fake_policy(p1, dict(act_hist=1, hist_mode="real", obs_rpm=True)); make_fake_policy(p2, dict(act_hist=8, hist_mode="real", obs_rpm=False), 1)
        rc_mix = ev(["--policies", f"{p1},{p2}", "--sims", S, "--groups", "val_p4", "--conds", "g_d1_t30", "--out", str(Path(td) / "mix")])
        rc_ok = ev(["--policies", str(p1), "--sims", S, "--groups", "val_p4", "--conds", "g_d1_t30", "--out", str(Path(td) / "rpm")])
        import pandas as pd
        X = pd.read_csv(Path(td) / "rpm" / "eval_e4.csv") if rc_ok == 0 else None
        ok["O8_eval_obs_kinds"] = rc_mix == 2 and rc_ok == 0 and len(X) == 20 and X.source.str.contains("nominal_h1r/").all()

    for k, v in ok.items():
        print(f"{k:28s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values())
    print(f"GATE g2_obs: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}" + ("" if a.old_code else " (O1 chỉ chạy khi có --old-code)"))
    return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
