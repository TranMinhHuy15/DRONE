"""Phép kiểm khả thi hình bao quỹ đạo E4 (chạy TRƯỚC khi train E4; không dùng policy nào, không dùng dữ liệu bay).

Với mỗi mức giới hạn (L2, L3) và mỗi split: rút N quỹ đạo, cho Mellinger cmd100 (baseline công bằng của pilot, cùng đường lệnh) bay
trên plant cấu hình pilot (nominal_idsia + drag, action cmd). Ghi: hoàn tất, sai số lớn nhất, tỉ lệ bước có motor ở sát trần/sàn
miền lệnh (|a| ≥ 0,904 ⇔ lệnh ≥ 0,95 hoặc ≤ 0,20), T/W yêu cầu và góc nghiêng yêu cầu của quỹ đạo.
Quy tắc chọn mức (bản sửa 26/11 tối, SAU lần chạy đầu — xem protocol §2.4): mức lớn nhất mà split feas (cùng phân phối train) đạt
Mellinger hoàn tất 100 %, p95 sai số lớn nhất ≤ 0,5 m (nửa ngưỡng rơi), T/W yêu cầu ≤ 1,6 (≈ 80 % của 1,97), nghiêng yêu cầu ≤ 45°.
Tỉ lệ bước bão hòa chỉ được BÁO, không làm tiêu chí: Mellinger cmd100 đã chạm trần/sàn lệnh ở 34 % bước ngay khi hover (rung lệnh),
nên chỉ số này không phân biệt được quỹ đạo khó với rung của baseline. OOD chỉ được báo, không dùng để chọn.
python -m experiments.feasibility_e4 --sim pyb --n 40 --out <thư mục>
"""
import argparse, json, time
import numpy as np, pandas as pd
import envs.track_env as TE
from envs.track_env import TrackEnv
from experiments.track_baseline import make_ctrl
from xsim_core.reference_e4 import sample, envelope_j

SAT = (0.95 - 0.575) / 0.415


def fly(env, ref, seed=0):
    TE.make_reference = lambda n, s=0: ref
    env.reset(seed=seed, options=dict(ref="hover", ref_seed=seed))
    ctrl = make_ctrl(env, 100); ctrl.reset()
    E, sat, crash = [], 0, None
    for k in range(env.max_steps):
        ctrl.state_cmd(env.s, env.ref.cmd16(env.t)); a = env.rpm_to_action(ctrl.att_to_rpm(env.s))
        sat += bool(np.any(np.abs(a) >= SAT))
        _, _, term, _, inf = env.step(a); E.append(inf["err_p"])
        if term:
            crash = inf["t"]; break
    return dict(completed=crash is None, t_fail=crash, max_err=float(max(E)), sat_frac=sat / len(E))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sim", default="pyb"); ap.add_argument("--engine", default=None)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--levels", default="L2,L3"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from pathlib import Path
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = TrackEnv(a.sim, a.engine); rows = []; t0 = time.time()
    for lev in a.levels.split(","):
        for sp in ("feas", "ood_mag", "struct_holdout"):
            for i in range(a.n):
                r = sample(sp, i, lev); e = envelope_j(r)
                rows.append(dict(sim=a.sim, level=lev, split=sp, idx=i, family=r.meta["family"], tw_req=e["tw_req"], tilt_req=e["tilt_deg"],
                                 a_xy=e["a"][0], j_xy=e["j"][0], **fly(env, r, i)))
    D = pd.DataFrame(rows); D.to_csv(out / f"feasibility_e4_{a.sim}.csv", index=False)
    S = D.groupby(["level", "split"]).agg(n=("completed", "size"), completion=("completed", "mean"), p95_max_err=("max_err", lambda x: x.quantile(.95)),
                                          max_err=("max_err", "max"), p95_sat=("sat_frac", lambda x: x.quantile(.95)), max_tw_req=("tw_req", "max"),
                                          max_tilt_req=("tilt_req", "max")).round(3)
    rule = {lev: bool(S.loc[(lev, "feas"), "completion"] == 1.0 and S.loc[(lev, "feas"), "p95_max_err"] <= 0.5
                      and S.loc[(lev, "feas"), "max_tw_req"] <= 1.6 and S.loc[(lev, "feas"), "max_tilt_req"] <= 45.0) for lev in a.levels.split(",")}
    S.to_csv(out / f"feasibility_e4_{a.sim}_summary.csv"); print(S.to_string()); print("đạt quy tắc:", rule, f"| {time.time() - t0:.0f} s")
    json.dump(dict(rule=rule, sim=a.sim, n=a.n), open(out / f"feasibility_e4_{a.sim}_rule.json", "w"), indent=1)
