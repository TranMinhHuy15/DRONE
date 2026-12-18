"""Kiểm dữ liệu cho hồ sơ xe B (I0): thống kê actuator theo split v5, trên đúng trục thời gian.

python -m experiments.i0_b_data_checks --idsia <repo main IDSIA> --raw <thư mục raw dev> --out <thư mục kết quả>

Đầu ra: actuator_stats_by_split.csv, cmd_saturation_by_vbat_fit.csv, cmd_to_rpm_lag_fit.csv, summary.json.
- RPM "main" = m*_rads đã lọc 20 Hz (trục thời gian main). RPM "raw" = eRPM/6, glitch bị mask (trục raw).
- Mọi thống kê dùng để CHỌN tham số chỉ lấy từ split fit (+ raw_only_fit cho phần chỉ cần raw). val/test chỉ báo.
- kF dùng để đổi RPM → lực là giá trị THAM CHIẾU của IDSIA (3,72e-8, fit của tác giả), không phải fit của dự án.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xsim_data import idsia as ID  # noqa: E402

KF_REF = 3.72e-8  # N/(rad/s)^2, IDSIA §6.3 (tham chiếu)
RPM2RAD = 2 * np.pi / 60


def main(repo, raw_dir, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    raw = ID.load_raw(raw_dir)
    M = ID.build_manifest(repo, raw)
    rows = []
    for csv in ID.main_csvs(repo):
        name = csv.stem; m = pd.read_csv(csv); mt = M.loc[name]
        o = int(mt.raw_state_offset); r = raw[mt.raw_run].iloc[o:o + len(m)].reset_index(drop=True)
        W = m[ID.ROT].to_numpy(float) / RPM2RAD
        Rr = ID.raw_rpm(r); U = r[ID.CMD].to_numpy(float)
        rows.append(pd.DataFrame(dict(flight=name, split=mt.split, rpm_main=W.ravel(), rpm_raw=Rr.ravel(), cmd=U.ravel(),
                                      vbat=np.repeat(r.Vbat.to_numpy(float), 4))))
    D = pd.concat(rows, ignore_index=True)
    D["F_main"] = KF_REF * (D.rpm_main * RPM2RAD) ** 2
    D["F_raw"] = KF_REF * (D.rpm_raw * RPM2RAD) ** 2
    stat = []
    for s, g in D.groupby("split"):
        stat.append(dict(split=s, rotor_samples=len(g), flights=g.flight.nunique(), rpm_main_p50=g.rpm_main.median(), rpm_main_p99=g.rpm_main.quantile(.99),
                         rpm_main_p999=g.rpm_main.quantile(.999), rpm_main_max=g.rpm_main.max(), rpm_raw_max=g.rpm_raw.max(),
                         F_main_max_N=g.F_main.max(), pct_F_gt_0p2=100 * (g.F_main > 0.2).mean(), pct_F_gt_0p255=100 * (g.F_main > 0.255).mean(),
                         pct_cmd_sat=100 * (g.cmd >= 0.9999).mean(), vbat_min=g.vbat.min(), vbat_max=g.vbat.max(),
                         share_Fgt0p2_confirmed_by_raw=100 * (g.F_raw[g.F_main > 0.2] > 0.2).mean() if (g.F_main > 0.2).any() else np.nan,
                         share_Fgt0p2_with_cmd_sat=100 * (g.cmd[g.F_main > 0.2] >= 0.9999).mean() if (g.F_main > 0.2).any() else np.nan))
    S = pd.DataFrame(stat).set_index("split").loc[["fit", "val", "test"]]
    S.round(4).to_csv(out / "actuator_stats_by_split.csv")
    F = D[D.split == "fit"]
    sat = F[F.cmd >= 0.9999].assign(vb=lambda x: pd.cut(x.vbat, [3.2, 3.4, 3.5, 3.6, 3.7, 4.1]))
    SV = sat.groupby("vb", observed=True).rpm_raw.describe(percentiles=[.5, .9])[["count", "50%", "90%", "max"]]
    SV.round(0).to_csv(out / "cmd_saturation_by_vbat_fit.csv")
    # trễ lệnh → RPM trên CÙNG trục raw (fit + raw_only_fit), theo sai phân, lưới 10 ms
    lag_rows = []
    A = ID.raw_actuator(raw, [n for n in ID.RAW_NAMES if ID.split_of(n) in ("fit", "raw_only_fit")])
    for rn, df in A.items():
        fl = df.flying.values
        for i in range(1, 5):
            u = df[f"cmd{i}"].values[fl]; w = pd.Series(df[f"rpm{i}"].values[fl]).interpolate(limit_direction="both").values
            du, dw = np.diff(u), np.diff(w)
            cc = [np.corrcoef(du[20:-20], np.roll(dw, -L)[20:-20])[0, 1] for L in range(0, 8)]
            lag_rows.append(dict(raw_run=rn, split=df.attrs["split"], motor=i, lag_samples=int(np.argmax(cc)), corr=float(max(cc))))
    LG = pd.DataFrame(lag_rows); LG.to_csv(out / "cmd_to_rpm_lag_fit.csv", index=False)
    rpm_limit = 25000.0
    summary = dict(kF_reference=KF_REF, split_version=ID.SPLIT_VERSION, fit_flights=sorted(M.index[M.split == "fit"]),
                   stats_by_split=S.round(6).reset_index().to_dict("records"),
                   replay_limit=dict(rpm=rpm_limit, thrust_per_motor_N=KF_REF * (rpm_limit * RPM2RAD) ** 2,
                                     t2w_at_limit=4 * KF_REF * (rpm_limit * RPM2RAD) ** 2 / (ID.MASS * 9.81),
                                     samples_above_limit={s: int((D[D.split == s].rpm_main > rpm_limit).sum()) for s in ("fit", "val", "test")},
                                     note="giới hạn phục vụ replay, không phải trần phần cứng hay giới hạn action RL"),
                   cmd_to_rpm_lag_samples=dict(values=LG.lag_samples.value_counts().to_dict(), median=float(LG.lag_samples.median()),
                                               note="trễ hiệu dụng trên lưới 10 ms (dữ liệu 100 Hz), chưa phải hằng số cơ học"))
    json.dump(summary, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    M.to_csv(out / "idsia_manifest_v5.csv")
    return S, SV, LG, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--idsia", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S, SV, LG, summ = main(a.idsia, a.raw, a.out)
    pd.set_option("display.width", 250)
    print(S.round(4).T.to_string()); print(SV.round(0).to_string()); print(json.dumps(summ["replay_limit"], ensure_ascii=False, indent=1)); print(summ["cmd_to_rpm_lag_samples"])
