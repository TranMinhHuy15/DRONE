"""NanoBench @934a1ab → Trace chuẩn + manifest theo quy tắc (E1).

Đổi đơn vị và quy ước (đã kiểm ở kb_data_nanobench):
- góc Vicon là radian (README ghi độ) – không dùng cột Euler, chỉ dùng quaternion xyzw;
- imu_acc_* tính bằng g → nhân 9.81; imu_gyro_* rad/s;
- motor_motor_m1..m4 = m0..m3 chuẩn (dấu suy từ gia tốc góc khớp cả roll, pitch, yaw);
- PWM log là PWM SAU bù pin (ln PWM ≈ a + 0.42 ln cmd − 1.00 ln Vbat) → điện áp motor = PWM/65535 · Vbat;
- ω Vicon: README ghi hệ thế giới; dữ liệu không phân biệt được (yaw ≤ 58°) → đổi sang thân theo README, ghi vào meta.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from xsim_core.conventions import G
from xsim_core.trace import Trace

COMMIT = "934a1ab"
MASS = 0.04085
MOT = [f"motor_motor_m{i}" for i in range(1, 5)]
SPLIT_RULE = {"multisine_sysid": "calibration", "linear_ramp": "calibration", "circle": "calibration", "oval": "calibration",
              "star": "validation", "staircase_climb": "validation", "random_waypoints": "validation", "hover_until_landing": "validation",
              "figure_eight": "test", "helix": "test", "lissajous": "test", "trefoil": "test"}


def dataset_dir(repo):
    return Path(repo) / "datasets" / "dataset"


def flight_meta(csv: Path):
    import yaml
    y = csv.with_name(csv.stem + "_metadata.yaml")
    m = yaml.safe_load(open(y)) if y.exists() else {}
    return dict(flight=csv.stem, type=m.get("trajectory_type", "?"), trajectory_id=m.get("trajectory_id"),
                controller="mellinger" if "_mell" in csv.stem else "pid",
                regime=(re.search(r"_(slow|medium|fast)", csv.stem) or [None, "—"])[1],
                session=str(m.get("recording_start_utc") or "")[:8], vbat_start=m.get("battery_voltage_start"),
                vbat_end=m.get("battery_voltage_end"), cf_id=m.get("crazyflie_id"), firmware=m.get("firmware_version"))


def load_trace(csv: Path, split=None) -> Trace:
    csv = Path(csv)
    raw = csv.read_bytes()
    d = pd.read_csv(csv)
    n = len(d)
    t = d.t.values - d.t.values[0]
    q = d[["qx", "qy", "qz", "qw"]].values
    from scipy.spatial.transform import Rotation as Rot
    qn = np.linalg.norm(q, axis=1)
    mocap = np.isfinite(d[["px", "py", "pz", "vx", "vy", "vz"]].values).all(1) & (np.abs(qn - 1) < 1e-2)
    qs = np.where(mocap[:, None], q / np.maximum(qn, 1e-9)[:, None], np.array([0, 0, 0, 1.0]))
    R = Rot.from_quat(qs)
    w_world = d[["wx_vicon", "wy_vicon", "wz_vicon"]].values
    P0 = d[MOT].values; V = d.pwr_pm_vbat.values
    z0 = float(np.median(d.pz.values[:50]))
    data = dict(t=t, pos=d[["px", "py", "pz"]].values, quat=qs, vel=d[["vx", "vy", "vz"]].values, omega_b=R.inv().apply(w_world),
                acc_b=d[["imu_acc_x", "imu_acc_y", "imu_acc_z"]].values * G, gyro_b=d[["imu_gyro_x", "imu_gyro_y", "imu_gyro_z"]].values,
                rotor_cmd=P0, motor_voltage=np.clip(P0, 0, 65535) / 65535 * V[:, None], vbat=V,
                pos_sp=d[["sp_ctrltarget_x", "sp_ctrltarget_y", "sp_ctrltarget_z"]].values,
                est_pos=d[["est_stateEstimate_x", "est_stateEstimate_y", "est_stateEstimate_z"]].values)
    acc_n = np.linalg.norm(data["acc_b"], axis=1)
    mask = dict(mocap=mocap,
                imu=np.isfinite(data["acc_b"]).all(1) & (acc_n < 4 * G),
                motor=(P0.max(1) <= 65535) & (P0.min(1) >= 0) & np.isfinite(P0).all(1),
                vbat=(V >= 2.8) & (V <= 4.4),
                setpoint=(data["pos_sp"][:, 2] >= 0) & (data["pos_sp"][:, 2] <= 3) & np.isfinite(data["pos_sp"]).all(1),
                ekf=np.linalg.norm(data["pos"] - data["est_pos"], axis=1) <= 0.1,
                airborne=mocap & (d.pz.values - z0 > 0.1))
    from xsim_core.trace import velocity_consistency
    mask["velocity"], _vel_lag, _ = velocity_consistency(data["pos"], data["vel"], 0.01)
    fm = flight_meta(csv)
    meta = dict(dataset="nanobench", commit=COMMIT, source_file=f"datasets/dataset/{csv.name}", sha256=hashlib.sha256(raw).hexdigest(),
                vehicle="CF2.1 brushed", mass_kg=MASS, rate_hz=100, split=split or SPLIT_RULE.get(fm["type"], "?"), z_ground_m=z0,
                motor_order="canonical (m1..m4 → m0..m3, kiểm bằng gia tốc góc)",
                frames="quat xyzw thân→thế giới; omega_b = R^T·w_vicon (README: w_vicon hệ thế giới; dữ liệu không phân biệt được)",
                units={"acc_b": "m/s^2 (gốc g ×9.81)", "rotor_cmd": "PWM 0–65535 sau bù pin", "motor_voltage": "V", "vbat": "V (10 Hz, giữ giá trị)"},
                conversions=["imu_acc × 9.81", "quat chuẩn hóa", "omega world→body", "motor_voltage = PWM/65535·Vbat"], **fm)
    return Trace(data, mask, meta)


def build_manifest(repo) -> pd.DataFrame:
    """Manifest theo QUY TẮC (không ép số chuyến): sha256 → bản trùng; split theo họ; cờ theo nhóm tín hiệu."""
    rows = []
    for csv in sorted(dataset_dir(repo).glob("*.csv")):
        d = pd.read_csv(csv, usecols=["pz", "pwr_pm_vbat", "sp_ctrltarget_z", "pid_controller_cmd_thrust", "px", "est_stateEstimate_x"] + MOT)
        fm = flight_meta(csv)
        P0 = d[MOT].values
        rows.append(dict(fm, sha256=hashlib.sha256(csv.read_bytes()).hexdigest(), rows=len(d), split=SPLIT_RULE.get(fm["type"], "?"),
                         z_max=float(d.pz.max()), no_takeoff=bool(d.pz.max() < 0.3), pid_logged=bool(np.abs(d.pid_controller_cmd_thrust).max() > 0),
                         motor_bad_frac=float((P0 > 65535).any(1).mean()), vbat_bad_frac=float((~d.pwr_pm_vbat.between(2.8, 4.4)).mean()),
                         setpoint_bad_frac=float(((d.sp_ctrltarget_z < 0) | (d.sp_ctrltarget_z > 3)).mean()),
                         ekf_bad_frac=float((np.abs(d.px - d.est_stateEstimate_x) > 0.1).mean())))
    M = pd.DataFrame(rows).set_index("flight")
    M["dup_of"] = M.groupby("sha256").apply(lambda g: pd.Series(g.index[0], index=g.index)).reset_index(level=0, drop=True)
    M["is_dup"] = M.index != M.dup_of
    M["use_dynamics"] = ~M.is_dup & ~M.no_takeoff
    return M.sort_index()
