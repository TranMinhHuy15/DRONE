"""IDSIA nanodrone-sysid main @2d921b5 (+ dev raw @f17f6b3) → Trace chuẩn + manifest (E1).

- main: m*_rads = tốc độ rotor ĐO (eRPM/6, 6 cặp cực) → RPM; ω hệ thân; quaternion xyzw; thứ tự motor = chuẩn.
- raw dev (không bắt buộc): lệnh motor m*_thrust (0–1), Vbat, setpoint. Ghép theo độ lệch mẫu tốt nhất trong cùng họ
  quỹ đạo (main square_run1 = raw square_run5; raw square_run1 không có trong main).
- Repo không có license: chỉ dùng nội bộ, không phát lại dữ liệu.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from xsim_core.trace import Trace

MAIN_COMMIT = "2d921b57d166fe2debe08a5d39bd07297c5abc39"
DEV_COMMIT = "f17f6b30aa656abdcc1765ea0a416ca9edee8977"
MASS = 0.045
ROT = ["m1_rads", "m2_rads", "m3_rads", "m4_rads"]
H = 50
RAW_NAMES = [f"chirp_20251017_run{i}" for i in range(1, 5)] + [f"melon_20251017_run{i}" for i in range(1, 4)] + \
            [f"random_20251017_run{i}" for i in range(1, 5)] + [f"square_20251017_run{i}" for i in range(1, 6)]


def main_csvs(repo):
    return sorted((Path(repo) / "data").glob("*/*.csv"))


def _offset(a, b, maxo=900):
    best = (0, -2.0)
    for o in range(0, min(maxo, len(b) - len(a) + 1)):
        c = np.corrcoef(a, b[o:o + len(a)])[0, 1]
        if c > best[1]: best = (o, float(c))
    return best


def match_raw(main: pd.DataFrame, name: str, raw: dict):
    fam = name.split("_")[0]; best = (None, 0, -2.0)
    for rn, r in raw.items():
        if rn.startswith(fam):
            o, c = _offset(main.x.values, r.x.values)
            if c > best[2]: best = (rn, o, c)
    return best


def load_trace(csv: Path, raw: dict | None = None) -> Trace:
    csv = Path(csv); m = pd.read_csv(csv); n = len(m); name = csv.stem
    split = "test" if csv.parent.name == "test" else "train"
    q = m[["qx", "qy", "qz", "qw"]].values; qn = np.linalg.norm(q, axis=1)
    W = m[ROT].values
    data = dict(t=m.t.values - m.t.values[0], pos=m[["x", "y", "z"]].values, quat=q / qn[:, None], vel=m[["vx", "vy", "vz"]].values,
                omega_b=m[["wx", "wy", "wz"]].values, acc_b=m[["ax_body", "ay_body", "az_body"]].values, rotor_rpm=W * 60 / (2 * np.pi))
    mask = dict(mocap=np.isfinite(data["pos"]).all(1) & (np.abs(qn - 1) < 1e-2), imu=np.isfinite(data["acc_b"]).all(1),
                motor=(W.max(1) < 4000) & (W.min(1) > 0), airborne=data["pos"][:, 2] > 0.1)
    from xsim_core.trace import velocity_consistency
    mask["velocity"], _vel_lag, _ = velocity_consistency(data["pos"], data["vel"], 0.01)
    meta = dict(dataset="idsia", commit=MAIN_COMMIT[:7], source_file=f"data/{csv.parent.name}/{csv.name}", sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                vehicle="CF2.1 Brushless", mass_kg=MASS, rate_hz=100, split=split, flight=name, family=name.split("_")[0],
                motor_order="canonical (dấu roll/pitch/yaw kiểm bằng gia tốc góc)", frames="quat xyzw; omega_b hệ thân (README, kiểm bằng đạo hàm quat)",
                units={"rotor_rpm": "RPM đo (= m_rads·60/2π = eRPM/6)", "acc_b": "m/s^2 (x, y nhiễu rung; dùng mocap cho drag)"},
                conversions=["m_rads → RPM", "quat chuẩn hóa"], windows_h50=max(n - H, 0), license="không có (chỉ dùng nội bộ)")
    if raw:
        rn, o, c = match_raw(m, name, raw)
        r = raw[rn].iloc[o:o + n].reset_index(drop=True)
        data.update(rotor_cmd=r[[f"m{i}_thrust" for i in range(1, 5)]].values, vbat=r.Vbat.values,
                    pos_sp=r[["x_setpoint", "y_setpoint", "z_setpoint"]].values)
        mask.update(vbat=(r.Vbat.values >= 2.8) & (r.Vbat.values <= 4.4), setpoint=np.isfinite(data["pos_sp"]).all(1))
        meta.update(raw_run=rn, raw_offset=int(o), raw_align_corr=c, raw_commit=DEV_COMMIT[:7],
                    units=dict(meta["units"], rotor_cmd="lệnh motor chuẩn hóa 0–1 (m*_thrust, dev raw)", vbat="V"))
    return Trace(data, mask, meta)


def build_manifest(repo, raw: dict | None = None) -> pd.DataFrame:
    rows = []
    for csv in main_csvs(repo):
        m = pd.read_csv(csv, usecols=["x"])
        row = dict(flight=csv.stem, family=csv.stem.split("_")[0], split="test" if csv.parent.name == "test" else "train", rows=len(m),
                   windows_h50=max(len(m) - H, 0), sha256=hashlib.sha256(csv.read_bytes()).hexdigest())
        if raw:
            rn, o, c = match_raw(pd.read_csv(csv), csv.stem, raw); row.update(raw_run=rn, raw_offset=o, raw_align_corr=c)
        rows.append(row)
    M = pd.DataFrame(rows).set_index("flight").sort_index()
    if raw:
        used = set(M.raw_run)
        for rn in RAW_NAMES:
            if rn not in used:
                M.loc[f"raw_only:{rn}"] = dict(family=rn.split("_")[0], split="raw_only (động học motor)", rows=len(raw[rn]), windows_h50=0,
                                               sha256=None, raw_run=rn, raw_offset=None, raw_align_corr=None)
    return M
