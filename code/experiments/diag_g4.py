"""G4b (11/12 [SAU G3b]): chẩn đoán "cái giá RMSE" của N_H = 8 — CHỈ từ log validation đã có (không chạy mô phỏng, không đụng test).

python -m experiments.diag_g4 --actors <G3_FROZEN.json>[,<G3B_FROZEN.json>] --runs <runs G3>[,<runs G3B>] --out <thư mục>

Mỗi actor: bước được chọn, đường RMSE_pad / completion validation theo checkpoint (200k … cuối), và từ các tập val của checkpoint ĐƯỢC CHỌN:
rmse_c TB, da_rms (độ giật lệnh), act_sat_frac (tỉ lệ lệnh bão hòa), omega_max. Đầu ra diag_runs.csv, diag_curve.csv.
Hai câu hỏi (quy tắc trong stats_g4):
  D1 "chưa hội tụ": RMSE_pad val ở checkpoint cuối < ở 800k với ≥ 4/5 seed VÀ trung vị mức giảm tương đối ≥ 10 % → cần G4c (train tiếp tới 2M).
  D2 "rụt rè hay giật": hiệu ghép seed nom_h8 − nom_h1 của da_rms và act_sat_frac (dương = h8 giật/bão hòa nhiều hơn, KHÔNG rụt rè).
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REF_STEP = 800_000


def run_dir(run, dirs):
    for d in dirs:
        if (Path(d) / run / "select_ckpt.json").exists():
            return Path(d) / run
    raise FileNotFoundError(f"không thấy select_ckpt.json của {run}")


def one(run, arm, dirs):
    rd = run_dir(run, dirs)
    S = json.load(open(rd / "select_ckpt.json"))
    C = pd.DataFrame([dict(step=c["step"], comp=c["comp"], rmse_pad=c["rmse_pad"]) for c in S["candidates"]]).sort_values("step")
    sel = S["selected"]["step"]
    last = C.iloc[-1]
    ref = C[C.step == REF_STEP]
    ref_rmse = float(ref.rmse_pad.iloc[0]) if len(ref) else float("nan")
    E = pd.DataFrame(json.load(open(rd / "val" / f"ckpt_{sel}.json"))["episodes"])
    row = dict(arm=arm, run=run, seed=int(run.rsplit("_s", 1)[1]), selected_step=int(sel), last_step=int(last.step),
               selected_is_last=bool(sel == last.step or sel >= 1_000_000),
               rmse_pad_800k=ref_rmse, rmse_pad_last=float(last.rmse_pad), comp_last=float(last.comp),
               rel_drop_800k_last=(ref_rmse - float(last.rmse_pad)) / ref_rmse if ref_rmse > 0 else float("nan"),
               decreasing_at_end=bool(float(last.rmse_pad) < ref_rmse),
               val_rmse_c=float(E.rmse_c.mean()), val_comp=float(E.completed.mean()), da_rms=float(E.da_rms.mean()),
               act_sat_frac=float(E.act_sat_frac.mean()), omega_max=float(E.omega_max.mean()))
    return row, C.assign(arm=arm, run=run, seed=row["seed"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="nom_h1,nom_h8,nom_h8m")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    arms, dirs, seen, rows, curves = a.arms.split(","), a.runs.split(","), set(), [], []
    for f in a.actors.split(","):
        for x in json.load(open(f))["actors"]:
            if x["arm"] in arms and x["run"] not in seen:
                seen.add(x["run"]); r, c = one(x["run"], x["arm"], dirs); rows.append(r); curves.append(c)
    R = pd.DataFrame(rows).sort_values(["arm", "seed"]); R.to_csv(out / "diag_runs.csv", index=False)
    pd.concat(curves).to_csv(out / "diag_curve.csv", index=False)
    print(R[["arm", "seed", "selected_step", "rmse_pad_800k", "rmse_pad_last", "rel_drop_800k_last", "val_rmse_c", "da_rms", "act_sat_frac"]].round(3).to_string(index=False))
    print(f"GATE diag_g4: {len(R)} actor")
    return 0 if len(R) else 1


if __name__ == "__main__":
    sys.exit(main())
