"""DR actuator chung (protocol v1.3, Q2 = 2B, Q2b) — kiểm trước khi train P3. Cần PyBullet (pyb).

DR1 mỗi reset rút trễ/τ mới; giá trị trong info = giá trị ĐANG nằm trong actuator; nằm trong miền {0,1,2} × [0, 60] ms
DR2 tái lập: cùng seed → cùng chuỗi rút; khác seed → khác
DR3 reset xóa trạng thái actuator: hàng đợi trễ dài đúng d mới, mọi phần tử và bộ lọc = lệnh hover
DR4 giá trị rút thật sự đi vào plant: đáp ứng RPM với một bước lệnh khác nhau theo (trễ, τ) đúng mô hình
DR5 phân phối: trễ mỗi mức ≈ 1/3, τ đều trên [0, 60] ms (3 000 lần rút, sai lệch trong 4σ / KS)
DR6 rút SAU quỹ đạo và trạng thái đầu: cùng seed → env DR và env danh định có cùng quỹ đạo, cùng trạng thái đầu
DR7 điều kiện cố định (oracle act_slow / act_none) không rút: info báo đúng (2, 0,06) / (0, 0) ở mọi reset
"""
import sys

import numpy as np

from envs.track_env_e4 import TrackEnvE4


def main():
    ok = {}
    env = TrackEnvE4("pyb", "PYB", cond="dr_act_common")
    draws, match = [], True
    for k in range(40):
        _, info = env.reset(seed=1000 + k)
        draws.append((info["dr_delay"], info["dr_tau"]))
        match &= info["dr_delay"] == env.act.d and abs(info["dr_tau"] - env.act.tau) < 1e-15 and env.dr_draw == dict(act_delay=env.act.d, act_tau=env.act.tau)
    d = np.array(draws)
    ok["DR1_new_draw_each_reset_in_domain"] = match and set(d[:, 0].astype(int)) <= {0, 1, 2} and len(set(d[:, 0])) == 3 \
        and d[:, 1].min() >= 0 and d[:, 1].max() <= 0.06 and len(set(np.round(d[:, 1], 9))) == 40
    seq = lambda s: [tuple(env.reset(seed=s + k)[1][x] for x in ("dr_delay", "dr_tau")) for k in range(10)]
    ok["DR2_reproducible"] = seq(7) == seq(7) and seq(7) != seq(8)
    # DR3: chạy episode với trễ 2, rồi reset sang lượt rút khác
    s3 = next(s for s in range(5000) if (env.reset(seed=s)[1]["dr_delay"] == 2))
    env.reset(seed=s3)
    for _ in range(20):
        env.step(np.ones(4))
    s0 = next(s for s in range(5000) if env.reset(seed=s)[1]["dr_delay"] == 0)
    _, info = env.reset(seed=s0)
    clean0 = len(env.act._q) == 0 and np.allclose(env.act._y, env.c_hover)
    s2 = next(s for s in range(5000) if env.reset(seed=s)[1]["dr_delay"] == 2)
    for _ in range(20):
        env.step(-np.ones(4))
    env.reset(seed=s2)
    clean2 = len(env.act._q) == 2 and all(np.allclose(q, env.c_hover) for q in env.act._q) and np.allclose(env.act._y, env.c_hover)
    ok["DR3_reset_clears_actuator"] = bool(clean0 and clean2)
    # DR4: bước lệnh từ hover lên c = 0,9 → RPM ở 3 mẫu đầu, so với mô hình (trễ d, lọc τ) tính tay
    res = {}
    for s in range(3000):
        _, info = env.reset(seed=s)
        key = (info["dr_delay"], round(info["dr_tau"], 3))
        if info["dr_delay"] in (0, 2) and key[0] not in res:
            c = np.full(4, 0.9); alpha = env.act.dt / (env.act.tau + env.act.dt); y = env.c_hover.copy(); exp = []
            q = [env.c_hover.copy()] * info["dr_delay"]
            for _ in range(3):
                y = alpha * c + (1 - alpha) * y
                if info["dr_delay"]:
                    q.append(y.copy()); yd = q.pop(0)
                else:
                    yd = y
                exp.append((env.act.gain * yd + env.act.offset) * 60 / (2 * np.pi))
            got = [env.cmd_to_rpm(c) for _ in range(3)]
            res[key[0]] = np.allclose(got, exp, rtol=1e-12) and (key[0] == 0) == (not np.allclose(got[0], got[0] * 0 + (env.act.gain * env.c_hover + env.act.offset) * 60 / (2 * np.pi)))
        if len(res) == 2:
            break
    ok["DR4_draw_reaches_actuator"] = res == {0: True, 2: True}
    # DR5: phân phối
    from xsim_core.conditions_e4 import draw_actuator
    rng = np.random.default_rng(123); D = [draw_actuator("dr_act_common", rng) for _ in range(3000)]
    dl = np.array([x["act_delay"] for x in D]); tau = np.array([x["act_tau"] for x in D])
    freq_ok = all(abs((dl == v).mean() - 1 / 3) < 4 * np.sqrt((1 / 3) * (2 / 3) / 3000) for v in (0, 1, 2))
    u = np.sort(tau / 0.06); ks = np.max(np.abs(u - (np.arange(1, 3001) / 3000)))
    ok["DR5_distribution"] = freq_ok and ks < 1.63 / np.sqrt(3000) and tau.min() >= 0 and tau.max() <= 0.06
    # DR6: cùng seed → cùng quỹ đạo và trạng thái đầu như env danh định
    nom = TrackEnvE4("pyb", "PYB", cond="nominal"); same = True
    for sd in range(5):
        o1, i1 = env.reset(seed=sd); p1 = env.s.pos.copy()
        o2, i2 = nom.reset(seed=sd); p2 = nom.s.pos.copy()
        same &= i1["ref"] == i2["ref"] and np.allclose(p1, p2) and np.allclose(o1, o2)
    ok["DR6_draw_after_ref_and_init"] = bool(same)
    # DR7: điều kiện cố định
    fx = True
    for cond, exp in (("act_slow", (2, 0.06)), ("act_none", (0, 0.0)), ("nominal", (1, 0.03))):
        e = TrackEnvE4("pyb", "PYB", cond=cond)
        for sd in range(5):
            _, info = e.reset(seed=sd); fx &= (info["dr_delay"], round(info["dr_tau"], 9)) == exp and e.dr_draw is None
        _, _, _, _, inf = e.step(np.zeros(4)); fx &= (inf["dr_delay"], round(inf["dr_tau"], 9)) == exp
        e.close()
    ok["DR7_fixed_conditions_no_draw"] = bool(fx)
    env.close(); nom.close()
    for k, v in ok.items():
        print(f"{k:38s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE dr_e4: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
