"""Kiểm đường đánh giá tracking (review 26/11; các test F05 cũ không phủ đường này).
E1 tập rơi lúc 6 s sau khi bám hoàn hảo: rmse_completed = NaN (không được = 0), rmse_h10_padded = √(4/9)·1 m, coverage 0,6, time_to_failure 6.
E2 tập hoàn tất: rmse_completed = rmse_h10_padded = RMSE sau 1 s; coverage 1.
E3 aggregate: RMSE hoàn tất chỉ lấy tập hoàn tất; tỉ lệ hoàn tất, TB thời điểm rơi đúng.
E4 số tổ hợp kỳ vọng mặc định: 3 policy × (pyb 2 + mj 2 + cf 1 engine) × 5 quỹ đạo × 3 seed = 225 PPO + 75 Mellinger.
E5 (nếu có PyBullet) chạy eval với policy giả, --sims gồm một sim không cài → exit ≠ 0 (thiếu tổ hợp không được báo thành công).
python -m tests.test_eval_track
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.eval_track import aggregate, episode_metrics, expected_count


def e1():
    m = episode_metrics(np.zeros(600), 6.0, 1000)
    exp = np.sqrt(400 / 900)  # sau 1 s: 500 bước 0 (bước rơi lấp 1) … kiểm trực tiếp bên dưới
    E = np.zeros(600); pad = np.concatenate([E, np.ones(400)]); pad[599] = 1.0
    ref = float(np.sqrt(np.mean(pad[100:] ** 2)))
    ok = np.isnan(m["rmse_completed"]) and abs(m["rmse_h10_padded"] - ref) < 1e-12 and m["coverage"] == 0.6 and m["time_to_failure"] == 6.0 and not m["completed"]
    return dict(ok=bool(ok), m=m, ref=ref)


def e2():
    E = np.r_[np.full(100, 0.5), np.full(900, 0.02)]
    m = episode_metrics(E, None, 1000)
    ok = m["completed"] and abs(m["rmse_completed"] - 0.02) < 1e-12 and abs(m["rmse_h10_padded"] - 0.02) < 1e-12 and m["coverage"] == 1.0
    return dict(ok=bool(ok), m=m)


def e3():
    rows = [dict(source="p", target_sim="pyb", target_engine="PYB", **episode_metrics(np.full(1000, 0.03), None, 1000)),
            dict(source="p", target_sim="pyb", target_engine="PYB", **episode_metrics(np.zeros(300), 3.0, 1000)),
            dict(source="p", target_sim="pyb", target_engine="PYB", **episode_metrics(np.zeros(500), 5.0, 1000))]
    S = aggregate(pd.DataFrame(rows)).iloc[0]
    ok = (abs(S.rmse_completed_cm - 3.0) < 1e-9 and S.n_completed == 1 and abs(S.completion_rate - 1 / 3) < 1e-12
          and abs(S.mean_time_to_failure_s - 4.0) < 1e-12)
    return dict(ok=bool(ok), row=S.to_dict())


def e4():
    c = expected_count(3, ["pyb", "mj", "cf"])
    return dict(ok=c == dict(ppo=225, mellinger=75), count=c)


def e5():
    try:
        import pybullet  # noqa: F401
    except ImportError:
        return dict(ok=True, skipped="không có PyBullet")
    try:
        import mujoco  # noqa: F401
        return dict(ok=True, skipped="máy có MuJoCo — không giả lập được sim thiếu")
    except ImportError:
        pass
    d = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0); arr = {}
    for i, (o, n) in enumerate([(64, 25), (64, 64), (4, 64)]):
        arr[f"W{i}"] = rng.normal(0, 0.01, (o, n)); arr[f"b{i}"] = np.zeros(o)
    arr.update(obs_mean=np.zeros(25), obs_var=np.ones(25), clip_obs=np.array(10.0), epsilon=np.array(1e-8), n_layers=np.array(3),
               meta=np.array(json.dumps(dict(sim="fake", engine="x", seed=0))))
    np.savez(d / "policy.npz", **arr)
    p = subprocess.run([sys.executable, "-X", "utf8", "-m", "experiments.eval_track", "--policies", str(d / "policy.npz"), "--sims", "pyb,mj",
                        "--out", str(d / "out")], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    meta = json.load(open(d / "out" / "eval_track_meta.json"))
    ok = p.returncode != 0 and not meta["gate"]["coverage_ok"] and meta["gate"]["got"]["ppo"] == 30 and meta["gate"]["expected"]["ppo"] == 60
    return dict(ok=bool(ok), exit=p.returncode, gate=meta["gate"])


def main():
    out = dict(E1_crash_late=e1(), E2_completed=e2(), E3_aggregate=e3(), E4_expected=e4(), E5_missing_sim=e5())
    for k, v in out.items():
        print(k, "PASS" if v["ok"] else "FAIL", {a: b for a, b in v.items() if a not in ("ok",)})
    return all(v["ok"] for v in out.values())


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
