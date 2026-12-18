"""IDSIA nanodrone-sysid main @2d921b5 (+ dev raw @f17f6b3) → Trace chuẩn + manifest (E1).

v5 (25/11/2026):
- SPLIT cố định của dự án: fit = run1–3 của chirp/random/square (9 chuyến); val = run4 mỗi họ (3 chuyến);
  test = melon run1–3 (giao thức paper, chỉ đánh giá cuối). Raw `square_run5` không có trong main → raw_only_fit
  (chỉ dùng cho actuator, thuộc tập fit).
- Ghép main ↔ raw: tìm trên TOÀN miền offset hợp lệ (v4 giới hạn 900 mẫu nên ghép nhầm main square_run1 → raw run5),
  ứng viên trong cùng họ, chọn theo tương quan TÍN HIỆU MOTOR (4 kênh) vì các lần square có cùng quỹ đạo tham chiếu.
  Lưu ứng viên tốt nhì và độ chênh để phát hiện ghép mơ hồ.
- Hai đại lượng thời gian tách riêng:
  * state_offset: raw_index = main_index + state_offset, theo khớp vị trí x, y, z (trạng thái).
  * rpm_shift = motor_offset − state_offset: độ dịch mà RPM trong main có so với eRPM raw trên trục thời gian
    trạng thái (IDSIA §5.1 dịch motor để căn với gia tốc). Âm = RPM main ở mẫu k bằng eRPM raw ở mẫu k + rpm_shift
    (tức sớm hơn trên trục raw).
- Lệnh motor, Vbat, setpoint, eRPM raw được gắn vào trace theo state_offset (cùng trục thời gian raw với vị trí).
  Không căn lệnh theo RPM. Nhận dạng lệnh → RPM phải dùng raw_actuator() (lệnh và eRPM trên cùng trục raw).
- Glitch eRPM (< 1e3 hoặc > 2e5 eRPM, NaN) bị mask, không nội suy trong trace.

- main: m*_rads = tốc độ rotor ĐO (eRPM/6) → RPM; ω hệ thân; quaternion xyzw; thứ tự motor = chuẩn.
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
POLE_PAIRS = 6  # quy ước của main: m_rads = eRPM/6 · 2π/60 (tỉ số kiểm = 6,000 ở mọi chuyến)
ROT = ["m1_rads", "m2_rads", "m3_rads", "m4_rads"]
ERPM = ["m1_erpm", "m2_erpm", "m3_erpm", "m4_erpm"]
CMD = ["m1_thrust", "m2_thrust", "m3_thrust", "m4_thrust"]
ERPM_MIN, ERPM_MAX = 1.0e3, 2.0e5
H = 50
RAW_NAMES = [f"chirp_20251017_run{i}" for i in range(1, 5)] + [f"melon_20251017_run{i}" for i in range(1, 4)] + \
            [f"random_20251017_run{i}" for i in range(1, 5)] + [f"square_20251017_run{i}" for i in range(1, 6)]
SPLIT_VERSION = "v5-2026-11-25"
SPLIT = {**{f"{f}_20251017_run{i}": "fit" for f in ("chirp", "random", "square") for i in (1, 2, 3)},
         **{f"{f}_20251017_run4": "val" for f in ("chirp", "random", "square")},
         **{f"melon_20251017_run{i}": "test" for i in (1, 2, 3)}}
RAW_ONLY_SPLIT = {"square_20251017_run5": "raw_only_fit"}
AMBIGUITY_MARGIN = 0.02  # tương quan motor tốt nhất phải hơn tốt nhì ít nhất chừng này


def split_of(name: str) -> str:
    if name in SPLIT:
        return SPLIT[name]
    if name in RAW_ONLY_SPLIT:
        return RAW_ONLY_SPLIT[name]
    raise KeyError(f"chuyến {name} không có trong SPLIT {SPLIT_VERSION}")


def main_csvs(repo):
    return sorted((Path(repo) / "data").glob("*/*.csv"))


def raw_rpm(r: pd.DataFrame) -> np.ndarray:
    """eRPM raw → RPM, glitch thành NaN."""
    E = r[ERPM].to_numpy(float)
    E = np.where(np.isfinite(E) & (E >= ERPM_MIN) & (E <= ERPM_MAX), E, np.nan)
    return E / POLE_PAIRS


def _fill(x):
    return pd.DataFrame(x).interpolate(limit_direction="both").to_numpy(float)


def _best_offset(a: np.ndarray, b: np.ndarray):
    """a (n, k) trượt trên b (N, k), N ≥ n. Trả (offset, corr trung bình các kênh) tốt nhất trên toàn miền."""
    n, N = len(a), len(b)
    if N < n:
        return None, -2.0
    az = (a - a.mean(0)) / (a.std(0) + 1e-12)
    best = (None, -2.0)
    for o in range(0, N - n + 1):
        s = b[o:o + n]
        c = float(np.mean(((s - s.mean(0)) / (s.std(0) + 1e-12) * az).mean(0)))
        if c > best[1]:
            best = (o, c)
    return best


def match_raw(main: pd.DataFrame, name: str, raw: dict) -> dict:
    """Chọn chuyến raw theo tín hiệu motor (4 kênh), rồi tính state_offset theo vị trí trên chuyến đã chọn."""
    fam = name.split("_")[0]
    W = main[ROT].to_numpy(float) * 60 / (2 * np.pi)
    cands = []
    for rn, r in raw.items():
        if not rn.startswith(fam):
            continue
        o, c = _best_offset(W, _fill(raw_rpm(r)))
        if o is not None:
            cands.append((c, rn, o))
    if not cands:
        raise ValueError(f"{name}: không có chuyến raw cùng họ đủ dài")
    cands.sort(reverse=True)
    c1, rn, o_m = cands[0]
    c2, rn2, _ = cands[1] if len(cands) > 1 else (np.nan, None, None)
    r = raw[rn]
    P = main[["x", "y", "z"]].to_numpy(float)
    o_s, c_s = _best_offset(P, r[["x", "y", "z"]].to_numpy(float))
    seg = r[["x", "y", "z"]].to_numpy(float)[o_s:o_s + len(main)]
    rmse = float(np.sqrt(np.mean((seg - P) ** 2)))
    ambiguous = bool((c2 == c2) and (c1 - c2) < AMBIGUITY_MARGIN)
    return dict(raw_run=rn, state_offset=int(o_s), state_corr=float(c_s), state_rmse_m=rmse, motor_offset=int(o_m), motor_corr=float(c1),
                rpm_shift=int(o_m - o_s), second_raw_run=rn2, second_motor_corr=float(c2) if c2 == c2 else None,
                motor_corr_margin=float(c1 - c2) if c2 == c2 else None, ambiguous=ambiguous)


def load_raw(raw_dir) -> dict:
    raw_dir = Path(raw_dir)
    return {n: pd.read_csv(raw_dir / f"{n}.csv", index_col=0) for n in RAW_NAMES if (raw_dir / f"{n}.csv").exists()}


def load_trace(csv: Path, raw: dict | None = None, match: dict | None = None) -> Trace:
    csv = Path(csv); m = pd.read_csv(csv); n = len(m); name = csv.stem
    split = split_of(name)
    q = m[["qx", "qy", "qz", "qw"]].values; qn = np.linalg.norm(q, axis=1)
    W = m[ROT].values
    data = dict(t=m.t.values - m.t.values[0], pos=m[["x", "y", "z"]].values, quat=q / qn[:, None], vel=m[["vx", "vy", "vz"]].values,
                omega_b=m[["wx", "wy", "wz"]].values, acc_b=m[["ax_body", "ay_body", "az_body"]].values, rotor_rpm=W * 60 / (2 * np.pi))
    mask = dict(mocap=np.isfinite(data["pos"]).all(1) & (np.abs(qn - 1) < 1e-2), imu=np.isfinite(data["acc_b"]).all(1),
                motor=(W.max(1) < 4000) & (W.min(1) > 0), airborne=data["pos"][:, 2] > 0.1)
    from xsim_core.trace import velocity_consistency
    mask["velocity"], _vel_lag, _ = velocity_consistency(data["pos"], data["vel"], 0.01)
    meta = dict(dataset="idsia", commit=MAIN_COMMIT[:7], source_file=f"data/{csv.parent.name}/{csv.name}", sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                vehicle="CF2.1 Brushless", mass_kg=MASS, rate_hz=100, split=split, split_version=SPLIT_VERSION, flight=name, family=name.split("_")[0],
                motor_order="canonical (dấu roll/pitch/yaw kiểm bằng gia tốc góc)", frames="quat xyzw; omega_b hệ thân (README, kiểm bằng đạo hàm quat)",
                units={"rotor_rpm": "RPM đo (= m_rads·60/2π = eRPM/6), trục thời gian của main (đã dịch theo IDSIA §5.1)",
                       "acc_b": "m/s^2 (x, y nhiễu rung; dùng mocap cho drag)"},
                conversions=["m_rads → RPM", "quat chuẩn hóa"], windows_h50=max(n - H, 0), license="không có (chỉ dùng nội bộ)")
    if raw:
        mt = match or match_raw(m, name, raw)
        r = raw[mt["raw_run"]].iloc[mt["state_offset"]:mt["state_offset"] + n].reset_index(drop=True)
        if len(r) != n:
            raise ValueError(f"{name}: đoạn raw ngắn hơn main ({len(r)} < {n})")
        Rr = raw_rpm(r)
        data.update(rotor_cmd=r[CMD].values, vbat=r.Vbat.values, pos_sp=r[["x_setpoint", "y_setpoint", "z_setpoint"]].values)
        mask.update(vbat=(r.Vbat.values >= 2.8) & (r.Vbat.values <= 4.4), setpoint=np.isfinite(data["pos_sp"]).all(1),
                    raw_erpm=np.isfinite(Rr).all(1))
        meta.update(raw_run=mt["raw_run"], raw_commit=DEV_COMMIT[:7], raw_state_offset=mt["state_offset"], raw_state_corr=mt["state_corr"],
                    raw_motor_offset=mt["motor_offset"], raw_motor_corr=mt["motor_corr"], rpm_shift_samples=mt["rpm_shift"],
                    raw_second_run=mt["second_raw_run"], raw_motor_corr_margin=mt["motor_corr_margin"], raw_ambiguous=mt["ambiguous"],
                    raw_timebase="rotor_cmd, vbat, pos_sp, mask raw_erpm gắn theo raw_state_offset (cùng trục raw với vị trí); KHÔNG căn theo RPM",
                    units=dict(meta["units"], rotor_cmd="lệnh motor chuẩn hóa 0–1 (m*_thrust, dev raw), sàn 10000/65535", vbat="V"))
    return Trace(data, mask, meta)


def raw_actuator(raw: dict, runs=None) -> dict:
    """Lệnh và RPM đo trên CÙNG trục thời gian raw, cho nhận dạng lệnh → RPM. Trả {run: DataFrame(t, cmd1..4, rpm1..4, vbat, flying, split)}."""
    out = {}
    for rn, r in raw.items():
        if runs is not None and rn not in runs:
            continue
        R_ = raw_rpm(r)
        df = pd.DataFrame({"t": r.t.values, **{f"cmd{i + 1}": r[CMD[i]].values for i in range(4)}, **{f"rpm{i + 1}": R_[:, i] for i in range(4)},
                           "vbat": r.Vbat.values, "flying": r.is_flying.values.astype(bool)})
        df.attrs["split"] = split_of(rn)
        out[rn] = df
    return out


def build_manifest(repo, raw: dict | None = None) -> pd.DataFrame:
    rows = []
    for csv in main_csvs(repo):
        m = pd.read_csv(csv)
        row = dict(flight=csv.stem, family=csv.stem.split("_")[0], split=split_of(csv.stem), split_version=SPLIT_VERSION, rows=len(m),
                   windows_h50=max(len(m) - H, 0), sha256=hashlib.sha256(csv.read_bytes()).hexdigest())
        if raw:
            mt = match_raw(m, csv.stem, raw)
            row.update(raw_run=mt["raw_run"], raw_state_offset=mt["state_offset"], raw_state_corr=mt["state_corr"], raw_state_rmse_m=mt["state_rmse_m"],
                       raw_motor_offset=mt["motor_offset"], raw_motor_corr=mt["motor_corr"], rpm_shift_samples=mt["rpm_shift"],
                       raw_second_run=mt["second_raw_run"], raw_second_motor_corr=mt["second_motor_corr"],
                       raw_motor_corr_margin=mt["motor_corr_margin"], raw_ambiguous=mt["ambiguous"])
            r = raw[mt["raw_run"]].iloc[mt["state_offset"]:mt["state_offset"] + len(m)]
            Rr = raw_rpm(r)
            row.update(vbat_min=float(r.Vbat.min()), vbat_max=float(r.Vbat.max()), cmd_sat_pct=float(100 * (r[CMD].values >= 0.9999).mean()),
                       erpm_glitch_pct=float(100 * (~np.isfinite(Rr)).mean()))
        rows.append(row)
    M = pd.DataFrame(rows).set_index("flight").sort_index()
    if raw:
        used = set(M.raw_run)
        for rn in RAW_NAMES:
            if rn in raw and rn not in used:
                M.loc[f"raw_only:{rn}"] = dict(family=rn.split("_")[0], split=split_of(rn), split_version=SPLIT_VERSION, rows=len(raw[rn]), windows_h50=0,
                                               raw_run=rn)
    return M
