"""G0 (07/12): kiểm lịch sử action, lưới actuator 24 điểm và split p4.

python -m tests.test_act_hist [--sim cf] [--old-code <thư mục code trước G0>]

H1  (chỉ khi có --old-code) N_H = 1 bit-trùng code trước G0: cùng seed + cùng chuỗi action → obs, reward, term giống hệt (3 điều kiện, gồm DR).
H2  N_H = 8: 25 chiều đầu của obs, reward, term trùng N_H = 1 → lịch sử không đổi động học/reward.
H3  Lịch sử đúng: phần thêm = a_{t−2}, …, a_{t−N_H} (đã clip); lúc reset = action hover.
H4  Kích thước obs = 25 + 4·(N_H − 1); observation_space khớp.
H5  describe(): N_H = 1 không có khóa act_hist (eval_fp cũ giữ nguyên); N_H > 1 có.
H6  Lưới 24 điểm: actuator dựng đúng (trễ, τ) cho từng điểm; g_d1_t30 trùng danh định, g_d2_t60 trùng act_slow.
H7  val_p4/test_p4: khác nội dung val/test_id/test_p3; test_p4 bị khóa trong eval_e4.
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ENG = dict(pyb="DYN", mj="DYN", cf=None)


def rollout(sim, cond, nh, seed=3, T=250, env_cls=None):
    from envs.track_env_e4 import TrackEnvE4
    env = (env_cls or TrackEnvE4)(sim, ENG[sim], cond=cond, **({} if nh is None else dict(act_hist=nh)))
    rng = np.random.default_rng(seed)
    o, _ = env.reset(seed=seed); O, R, D, A = [o], [], [], []
    for _ in range(T):
        a = rng.uniform(-1.3, 1.3, 4) * 0.3   # vượt [−1, 1] đôi khi → kiểm cả clip
        o, r, te, tr, _ = env.step(a); O.append(o); R.append(r); D.append(te); A.append(a)
        if te or tr:
            break
    env.close()
    return np.array(O), np.array(R), np.array(D), np.array(A)


OLD_SCRIPT = r"""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from envs.track_env_e4 import TrackEnvE4
sim, eng, cond, out = sys.argv[2], (None if sys.argv[3] == "None" else sys.argv[3]), sys.argv[4], sys.argv[5]
env = TrackEnvE4(sim, eng, cond=cond); rng = np.random.default_rng(3)
o, _ = env.reset(seed=3); O, R, D = [o], [], []
for _ in range(250):
    a = rng.uniform(-1.3, 1.3, 4) * 0.3
    o, r, te, tr, _ = env.step(a); O.append(o); R.append(r); D.append(te)
    if te or tr: break
np.savez(out, O=np.array(O), R=np.array(R), D=np.array(D))
"""


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sim", default="cf"); ap.add_argument("--old-code", default="")
    a = ap.parse_args(argv); ok = {}
    from envs.track_env_e4 import TrackEnvE4
    from xsim_core.conditions_e4 import ACT_GRID, grid_point
    conds = ("nominal", "act_slow", "dr_act_common")

    if a.old_code:
        same = True
        for c in conds:
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "old.npz"; sf = Path(td) / "old.py"; sf.write_text(OLD_SCRIPT)
                subprocess.run([sys.executable, str(sf), a.old_code, a.sim, str(ENG[a.sim]), c, str(f)], check=True, capture_output=True)
                Z = np.load(f); O, R, D, _ = rollout(a.sim, c, 1)
                same &= Z["O"].shape == O.shape and np.array_equal(Z["O"], O) and np.array_equal(Z["R"], R) and np.array_equal(Z["D"], D)
        ok["H1_bit_identical_old_code"] = bool(same)

    same, hist_ok = True, True
    for c in conds:
        O1, R1, D1, A = rollout(a.sim, c, 1)
        O8, R8, D8, _ = rollout(a.sim, c, 8)
        same &= O8.shape[0] == O1.shape[0] and np.array_equal(O8[:, :25], O1) and np.array_equal(R8, R1) and np.array_equal(D8, D1)
        env = TrackEnvE4(a.sim, ENG[a.sim], cond=c, act_hist=8); env.reset(seed=3)
        hover = env.a_prev.copy(); Ac = np.clip(A, -1, 1)
        for t in range(1, len(O8)):
            past = [Ac[t - 1 - k] if t - 1 - k >= 0 else hover for k in range(8)]   # a_{t−1}, …, a_{t−8}
            extra = O8[t, 25:].reshape(7, 4)
            hist_ok &= np.allclose(O8[t, 21:25], past[0], atol=1e-6) and np.allclose(extra, np.array(past[1:]), atol=1e-6)
        hist_ok &= np.allclose(O8[0, 25:].reshape(7, 4), hover, atol=1e-6)
        env.close()
    ok["H2_dynamics_reward_unchanged"] = bool(same)
    ok["H3_history_content"] = bool(hist_ok)

    dims = True
    for nh in (1, 4, 8, 16):
        e = TrackEnvE4(a.sim, ENG[a.sim], act_hist=nh); o, _ = e.reset(seed=0)
        dims &= o.shape == (25 + 4 * (nh - 1),) == e.observation_space.shape; e.close()
    ok["H4_obs_dim"] = bool(dims)

    e1, e8 = TrackEnvE4(a.sim, ENG[a.sim]), TrackEnvE4(a.sim, ENG[a.sim], act_hist=8)
    ok["H5_describe"] = "act_hist" not in e1.describe() and e8.describe().get("act_hist") == 8
    e1.close(); e8.close()

    g = True
    for c in ACT_GRID:
        e = TrackEnvE4(a.sim, ENG[a.sim], cond=c); d, t = grid_point(c)
        g &= e.act.d == d and abs(e.act.tau - t / 1000) < 1e-12; e.close()
    ok["H6_grid_24"] = bool(g and len(ACT_GRID) == 24 and grid_point("g_d1_t30") == grid_point("nominal") and grid_point("g_d2_t60") == grid_point("act_slow"))

    from xsim_core.reference_e4 import split_fingerprint
    fps = {s: split_fingerprint(s, 20) for s in ("val", "test_id", "test_p3", "val_p4", "test_p4")}
    from experiments.eval_e4 import main as ev
    with tempfile.TemporaryDirectory() as td:
        rc = ev(["--mellinger", "--sims", a.sim, "--groups", "test_p4", "--conds", "nominal", "--out", td])
    ok["H7_splits_distinct_and_locked"] = len(set(fps.values())) == 5 and rc == 2

    for k, v in ok.items():
        print(f"{k:32s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values())
    print(f"GATE act_hist: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}" + ("" if a.old_code else " (H1 chỉ chạy khi có --old-code)"))
    return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
