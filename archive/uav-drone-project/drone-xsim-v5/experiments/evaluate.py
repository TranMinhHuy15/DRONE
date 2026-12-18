"""Đánh giá policy (blueprint 9.5): deterministic, tập điều kiện đầu cố định theo seed, dùng chung mọi simulator.

Seed: validation 10_000 + i (20 tập), test 20_000 + i (50 tập). Cùng seed → cùng điều kiện đầu ở mọi simulator
(phân phối điểm đầu không phụ thuộc simulator, chỉ trạng thái rotor = hover của plant).

v3 (sửa audit):
- F01: thời gian dùng dt thật của env (1/policy_freq), độ dài episode dùng env.max_steps, không cố định 100 Hz / 1000 bước.
- F05: RMSE chỉ tính trên episode HOÀN TẤT (đủ horizon, không crash) → mọi ô cùng horizon. Báo kèm coverage,
  tỉ lệ thất bại, time-to-failure, và một metric chịu thất bại định nghĩa trước: sau khi crash, sai số coi bằng
  FAIL_ERR (= ngưỡng crash vị trí của env, 2 m) cho đến hết cửa sổ.
"""
from __future__ import annotations

import numpy as np

VAL_SEEDS = [10_000 + i for i in range(20)]
TEST_SEEDS = [20_000 + i for i in range(50)]
WINDOW_S = (5.0, 10.0)   # cửa sổ RMSE (s), tính từ đầu episode
SETTLE_S = 2.0           # cửa sổ cuối để xét success
TOL_M = 0.1              # sai số tối đa trong cửa sổ cuối để success
FAIL_ERR = 2.0           # m, sai số gán cho phần sau crash trong metric chịu thất bại (bằng ngưỡng crash của env)


def env_timing(env):
    """(dt, max_steps) thật của env. Env cũ (v2) không có dt → suy từ policy_freq hoặc mặc định 100 Hz."""
    dt = getattr(env, "dt", None) or 1.0 / float(getattr(env, "policy_freq", 100))
    return float(dt), int(env.max_steps)


def episode_metrics(P, p_ref, A, crash, dt, max_steps, window=WINDOW_S, settle=SETTLE_S, tol=TOL_M, fail_err=FAIL_ERR):
    """Tính metric từ quỹ đạo vị trí P (T,3). Tách khỏi env để test được ở mọi tần số."""
    P, A = np.asarray(P, float), np.asarray(A, float)
    T = len(P)
    t = np.arange(1, T + 1) * dt
    e = np.linalg.norm(P - p_ref, axis=1)
    completed = (not crash) and T >= max_steps
    last = t > t[-1] - settle
    t_full = np.arange(1, max_steps + 1) * dt
    win_full = (t_full >= window[0]) & (t_full <= window[1])
    e_fa = np.full(max_steps, fail_err); e_fa[:min(T, max_steps)] = e[:max_steps]
    return dict(
        crash=bool(crash), steps=T, completed=bool(completed), coverage=float(min(T, max_steps) / max_steps),
        time_to_failure_s=float(T * dt) if crash else None,
        success=bool(completed and np.all(e[last] < tol)),
        rmse=float(np.sqrt(np.mean(e[win_full[:T]] ** 2))) if completed and win_full.any() else float("nan"),
        rmse_failure_aware=float(np.sqrt(np.mean(e_fa[win_full] ** 2))) if win_full.any() else float("nan"),
        final_err=float(e[-1]), smooth=float(np.mean(np.linalg.norm(np.diff(A, axis=0), axis=1))) if len(A) > 1 else 0.0)


def run_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    P, A, crash = [], [], False
    while True:
        a = policy(obs)
        obs, r, term, trunc, info = env.step(a)
        P.append(env.s.pos.copy()); A.append(np.asarray(a, float))
        if term or trunc:
            crash = bool(info["crash"])
            break
    dt, max_steps = env_timing(env)
    return dict(seed=seed, dt=dt, **episode_metrics(P, env.p_ref, A, crash, dt, max_steps))


def aggregate(rows):
    comp = [r for r in rows if r["completed"]]
    ttf = [r["time_to_failure_s"] for r in rows if r["crash"]]
    return dict(n=len(rows), success=float(np.mean([r["success"] for r in rows])), crash=float(np.mean([r["crash"] for r in rows])),
                n_completed=len(comp), coverage_mean=float(np.mean([r["coverage"] for r in rows])),
                rmse_median_completed=float(np.median([r["rmse"] for r in comp])) if comp else float("nan"),
                rmse_failure_aware_median=float(np.median([r["rmse_failure_aware"] for r in rows])),
                time_to_failure_median_s=float(np.median(ttf)) if ttf else None,
                smooth=float(np.mean([r["smooth"] for r in rows])),
                rmse_median=float(np.median([r["rmse"] for r in comp])) if comp else float("nan"))  # tên cũ, giữ tương thích


def evaluate(env, policy, seeds=VAL_SEEDS):
    rows = [run_episode(env, policy, s) for s in seeds]
    return aggregate(rows), rows
