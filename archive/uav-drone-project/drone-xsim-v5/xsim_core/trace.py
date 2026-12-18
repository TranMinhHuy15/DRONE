"""Trace chuẩn cho dữ liệu thật và dữ liệu sim (E1, design doc mục 14.2).

Một trace = các mảng cùng độ dài theo thời gian, theo quy ước chuẩn của dự án (z lên, quaternion xyzw,
ω hệ thân, thứ tự motor m0 (+x,−y), m1 (−x,−y), m2 (−x,+y), m3 (+x,+y)), kèm mask theo NHÓM TÍN HIỆU
(audit F09: không bỏ cả chuyến vì một tín hiệu hỏng) và provenance (commit, sha256, phép đổi đơn vị).

Lưu dạng .npz nén (không cần pyarrow): khóa d_<tên> cho dữ liệu, m_<nhóm> cho mask, "meta" là JSON.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .conventions import G

SCHEMA = {
    # tên: (số cột, đơn vị, nhóm mask, mô tả)
    "t": (1, "s", None, "thời gian từ đầu trace, bước đều"),
    "pos": (3, "m", "mocap", "vị trí hệ thế giới, z lên"),
    "quat": (4, "-", "mocap", "quaternion xyzw, thân → thế giới"),
    "vel": (3, "m/s", "mocap", "vận tốc hệ thế giới"),
    "omega_b": (3, "rad/s", "mocap", "vận tốc góc hệ thân (từ mocap hoặc trạng thái đã xử lý)"),
    "acc_b": (3, "m/s^2", "imu", "lực riêng hệ thân đo bằng IMU (gồm phản lực trọng trường)"),
    "gyro_b": (3, "rad/s", "imu", "gyro hệ thân"),
    "rotor_rpm": (4, "RPM", "motor", "tốc độ rotor ĐO, thứ tự motor chuẩn"),
    "rotor_cmd": (4, "native", "motor", "lệnh motor nguyên bản (đơn vị ghi trong meta), thứ tự chuẩn"),
    "motor_voltage": (4, "V", "motor", "điện áp đặt lên motor = PWM/65535 · Vbat (khi PWM đã bù pin)"),
    "vbat": (1, "V", "vbat", "điện áp pin"),
    "pos_sp": (3, "m", "setpoint", "setpoint vị trí"),
    "est_pos": (3, "m", "ekf", "vị trí ước lượng onboard"),
}
MASK_GROUPS = ("mocap", "imu", "motor", "vbat", "setpoint", "ekf", "airborne", "velocity", "raw_erpm")  # v5: raw_erpm = eRPM raw không glitch (IDSIA)


@dataclass
class Trace:
    data: dict
    mask: dict
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        errs = schema_errors(self.data, self.mask)
        if errs:
            raise ValueError("trace sai schema: " + "; ".join(errs))

    @property
    def n(self):
        return len(self.data["t"])

    @property
    def dt(self):
        return float(np.median(np.diff(self.data["t"])))

    def valid(self, *groups):
        m = np.ones(self.n, bool)
        for g in groups:
            m &= self.mask.get(g, np.zeros(self.n, bool))
        return m

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {f"d_{k}": np.asarray(v, np.float32 if k != "t" else np.float64) for k, v in self.data.items()}
        arrs.update({f"m_{k}": np.asarray(v, bool) for k, v in self.mask.items()})
        np.savez_compressed(path, meta=np.array(json.dumps(self.meta, ensure_ascii=False, default=str)), **arrs)
        return path

    @staticmethod
    def load(path) -> "Trace":
        z = np.load(path, allow_pickle=False)
        data = {k[2:]: z[k].astype(np.float64) for k in z.files if k.startswith("d_")}
        mask = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        return Trace(data, mask, json.loads(str(z["meta"])))


def _ncols(v):
    v = np.asarray(v)
    return 1 if v.ndim == 1 else (v.shape[1] if v.ndim == 2 else -1)


def schema_errors(data: dict, mask: dict) -> list:
    """Lỗi cấu trúc: cột lạ, số chiều/số cột khác SCHEMA, độ dài lệch, mask không phải bool hoặc sai độ dài."""
    errs = []
    if "t" not in data:
        return ["thiếu cột t"]
    n = len(data["t"])
    for k, v in data.items():
        if k not in SCHEMA:
            errs.append(f"cột lạ: {k}"); continue
        v = np.asarray(v); want = SCHEMA[k][0]
        if v.ndim > 2 or (v.ndim == 2 and v.shape[1] != want) or (v.ndim == 1 and want != 1):
            errs.append(f"{k}: shape {v.shape}, cần {want} cột")
        if len(v) != n:
            errs.append(f"{k}: độ dài {len(v)} ≠ {n}")
        if not np.issubdtype(v.dtype, np.number):
            errs.append(f"{k}: kiểu {v.dtype} không phải số")
    for k, v in mask.items():
        v = np.asarray(v)
        if k not in MASK_GROUPS:
            errs.append(f"mask lạ: {k}")
        if v.dtype != bool:
            errs.append(f"mask {k}: kiểu {v.dtype}, cần bool")
        if v.ndim != 1 or len(v) != n:
            errs.append(f"mask {k}: shape {v.shape}, cần ({n},)")
    return errs


def gap_breaks(t, factor=1.5):
    """Chỉ số i sao cho t[i+1] − t[i] > factor · dt trung vị (khoảng trống log)."""
    dts = np.diff(np.asarray(t, float))
    return np.flatnonzero(dts > factor * np.median(dts))


def valid_windows(tr: "Trace", length: int, groups=("mocap",), stride: int = 1, factor: float = 1.5) -> np.ndarray:
    """Chỉ số bắt đầu của các cửa sổ `length` mẫu nằm TRỌN trong mask của `groups` và không vượt khoảng trống timestamp.
    Dùng cho mọi cửa sổ nhận dạng/dự đoán (E2, E7)."""
    ok = tr.valid(*groups).astype(int)
    brk = np.zeros(tr.n, int); brk[gap_breaks(tr.data["t"], factor)] = 1  # cửa sổ [s, s+L) vượt gap nếu chứa i với brk[i]=1, i < s+L-1
    cs_ok = np.r_[0, np.cumsum(ok)]; cs_b = np.r_[0, np.cumsum(brk)]
    s = np.arange(0, tr.n - length + 1, stride)
    full = (cs_ok[s + length] - cs_ok[s]) == length
    nogap = (cs_b[s + length - 1] - cs_b[s]) == 0
    return s[full & nogap]


def velocity_consistency(pos, vel, dt, tol=0.3, max_lag=5):
    """Mask 'velocity': |vel − dpos/dt| ≤ tol sau khi bù độ trễ tốt nhất của vel. Trả (mask, lag_mẫu, corr)."""
    from scipy.signal import savgol_filter
    dp = savgol_filter(pos, 9, 2, deriv=1, delta=dt, axis=0)
    cs = {L: np.corrcoef(np.roll(dp, L, axis=0)[10:-10].ravel(), vel[10:-10].ravel())[0, 1] for L in range(-max_lag, max_lag + 1)}
    L = max(cs, key=cs.get)
    return np.linalg.norm(np.roll(dp, L, axis=0) - vel, axis=1) <= tol, int(L), float(cs[L])


def _quat_body_rate(q, dt):
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_quat(q)
    wb = (R[:-1].inv() * R[1:]).as_rotvec() / dt
    return np.vstack([wb, wb[-1:]])


def validate(tr: Trace) -> list:
    """Kiểm tra bất biến của trace. Trả danh sách dict(check, value, ok). Không sửa dữ liệu."""
    from scipy.signal import savgol_filter
    out, d = [], tr.data
    add = lambda name, value, ok, level="error": out.append(dict(check=name, value=value, ok=bool(ok), level=level))
    errs = schema_errors(d, tr.mask)
    add("schema (số cột theo SCHEMA, độ dài, mask bool)", errs[:5], not errs)
    if errs:
        return out
    for k, v in d.items():  # mọi tín hiệu phải hữu hạn ở nơi mask nhóm của nó hợp lệ; NaN ngoài mask được phép
        grp = SCHEMA[k][2]
        sel = np.ones(tr.n, bool) if grp is None else tr.mask.get(grp, np.zeros(tr.n, bool))
        if sel.any():
            fin = np.isfinite(np.asarray(v)[sel]).all(axis=-1) if np.asarray(v).ndim == 2 else np.isfinite(np.asarray(v)[sel])
            add(f"{k}_hữu_hạn_trong_mask_{grp or 'luôn'}", float(fin.mean()), fin.all())
    t = d["t"]; dts = np.diff(t); med = np.median(dts)
    regular = float(np.mean(np.abs(dts / med - 1) < 0.01))
    add("t_tăng_dần", float(dts.min()), np.all(dts > 0))
    add("t_đều (≥ 99% bước = dt trung vị; khoảng trống log là cảnh báo)", dict(frac_regular=regular, gaps=int(np.sum(dts > 1.5 * med))),
        regular >= 0.99, level="warn")
    m = tr.valid("mocap")
    add("mocap_có_dữ_liệu", float(m.mean()), m.mean() > 0.05)
    if m.sum() > 10:
        qn = np.abs(np.linalg.norm(d["quat"][m], axis=1) - 1)
        add("quat_chuẩn_hóa", float(qn.max()), qn.max() < 1e-2)
        vm, L, c_all = velocity_consistency(d["pos"], d["vel"], med)
        mv = m & tr.mask.get("velocity", np.ones(tr.n, bool))
        dp = np.roll(savgol_filter(d["pos"], 9, 2, deriv=1, delta=med, axis=0), L, axis=0)
        c = np.corrcoef(dp[mv][10:-10].ravel(), d["vel"][mv][10:-10].ravel())[0, 1]
        add("vel≈dpos/dt trong mask velocity (độ trễ của vel)", dict(corr=float(c), corr_all=c_all, vel_lag_ms=float(L * med * 1000)), c > 0.95)
        bad_frac = float(1 - tr.mask.get("velocity", vm).mean())
        add("tỉ lệ mẫu vel lệch đạo hàm vị trí > 0,3 m/s", bad_frac, bad_frac < 0.05, level="warn")
        wq = _quat_body_rate(d["quat"], tr.dt)
        if len(wq) > 9:  # sai phân quaternion mocap nhiễu ở 100 Hz → làm trơn trước khi so
            from scipy.signal import savgol_filter
            wq = savgol_filter(wq, 9, 2, axis=0)
        mm = m & np.r_[m[1:], False]
        if np.std(d["omega_b"][mm]) < 1e-6 and np.std(wq[mm]) < 1e-6:
            add("omega_b≈đạo_hàm_quat_hệ_thân", "không quay", True)
        else:
            c = np.corrcoef(wq[mm].ravel(), d["omega_b"][mm].ravel())[0, 1]
            add("omega_b≈đạo_hàm_quat_hệ_thân", float(c), c > 0.9)
        add("z_lên", float(np.median(d["pos"][m, 2])), np.median(d["pos"][m, 2]) > 0)
    if "acc_b" in d and tr.valid("imu", "airborne", "mocap").sum() > 100:
        from scipy.spatial.transform import Rotation as Rot
        mi = tr.valid("imu", "airborne", "mocap")
        f_moc = Rot.from_quat(d["quat"]).inv().apply(savgol_filter(d["vel"], 11, 2, deriv=1, delta=med, axis=0) + np.array([0, 0, G]))
        r = float(np.median(np.linalg.norm(d["acc_b"][mi], axis=1)) / np.median(np.linalg.norm(f_moc[mi], axis=1)))
        add("|acc_b| IMU / |lực riêng mocap| khi bay", r, abs(r - 1) < 0.05)
    for key in ("dataset", "flight", "source_file", "sha256", "commit", "motor_order", "frames", "units"):
        add(f"provenance:{key}", tr.meta.get(key) is not None, tr.meta.get(key) is not None)
    return out


def from_adapter_run(X, dt, meta, rotor_rpm=None, rotor_cmd=None) -> Trace:
    """Trace từ adapter.run (mảng (T+1, 13): pos quat vel ω_B) để trích đặc trưng sim bằng cùng toán tử với dữ liệu thật."""
    X = np.asarray(X, float); n = len(X)
    data = dict(t=np.arange(n) * dt, pos=X[:, 0:3], quat=X[:, 3:7], vel=X[:, 7:10], omega_b=X[:, 10:13])
    if rotor_rpm is not None: data["rotor_rpm"] = np.asarray(rotor_rpm, float)
    if rotor_cmd is not None: data["rotor_cmd"] = np.asarray(rotor_cmd, float)
    mask = dict(mocap=np.ones(n, bool), airborne=X[:, 2] > 0.05)
    if rotor_rpm is not None or rotor_cmd is not None: mask["motor"] = np.ones(n, bool)
    meta = dict(dict(motor_order="canonical", frames="quat xyzw; omega body; z up", units={k: SCHEMA[k][1] for k in data}), **meta)
    return Trace(data, mask, meta)
