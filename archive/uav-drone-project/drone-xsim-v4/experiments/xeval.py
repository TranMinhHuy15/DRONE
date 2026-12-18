"""Đánh giá chéo (E1 thu nhỏ): mỗi policy.npz chạy trên mọi simulator, calib = simulator NGUỒN (src-calib)
hoặc đích (tgt-calib). python -m experiments.xeval --runs runs --sims pyb mj cf --episodes 10 --calib src"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.xsim_gym import XSimEnv
from experiments.evaluate import TEST_SEEDS, VAL_SEEDS, evaluate
from xsim_core.feasibility import envelope_feasibility
from xsim_core.params import DroneParams
from xsim_core.policy_io import NumpyPolicy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--sims", nargs="+", default=["pyb", "mj", "cf"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--calib", nargs="+", default=["src"], choices=["src", "tgt"])
    ap.add_argument("--tgt-configs", nargs="+", default=None, help="mặc định: cùng config với lúc train")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    seeds = (VAL_SEEDS if a.split == "val" else TEST_SEEDS)[: a.episodes]
    rows, per_seed = [], []
    for npz in sorted(glob.glob(f"{a.runs}/*/policy.npz")):
        pol = NumpyPolicy(npz)
        m = pol.meta
        for tgt in a.sims:
            for tcfg in (a.tgt_configs or [m["config"]]):
                for cal in a.calib:
                    if cal == "tgt" and tgt == m["sim"] and tcfg == m["config"]:
                        continue  # trùng với src-calib
                    calib = DroneParams.from_dict(m["calib"]) if cal == "src" else None
                    t0 = time.time()
                    env = XSimEnv(tgt, tcfg, None, action=m["action"], calib=calib)
                    agg, ep = evaluate(env, pol, seeds)
                    feas = envelope_feasibility(env.calib, env.adapter.params, m["action"])  # F02
                    env.close()
                    key = dict(src=m["sim"], src_config=m["config"], src_engine=m.get("engine"), tgt=tgt, tgt_config=tcfg, action=m["action"],
                               seed=m["seed"], calib=cal)
                    rows.append(dict(key, **agg, hover_feasible=feas["hover_feasible"], tw_max=feas["tw_max"], tw_min=feas["tw_min"],
                                     seconds=round(time.time() - t0, 1)))
                    per_seed += [dict(key, **r) for r in ep]  # F05: giữ kết quả từng điều kiện đầu
                    print(json.dumps(rows[-1]), flush=True)
    out = a.out or f"{a.runs}/xeval_{'_'.join(a.calib)}_{a.split}.json"
    json.dump(dict(cells=rows, episodes=per_seed), open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
