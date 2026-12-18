"""Kiểm bộ replay/fingerprint (không cần simulator).

R1 toán tử khớp: tín hiệu tổng hợp đúng vật lý (ω̇ = sin 10 Hz, ω = tích phân đúng) → gain đo/dự đoán ≈ 1 với định nghĩa v2
   ("fd": sai phân thô | trung bình khoảng; "S_both": cùng S hai phía); định nghĩa v1 (SG đạo hàm | S làm mượt) cho gain lệch rõ.
R2 mask cửa sổ: một NaN (đã bị mask) ở giữa chuỗi → mọi mẫu có cửa sổ lọc chạm NaN bị loại; mọi mẫu nhận là hợp lệ đều hữu hạn.
R3 phạm vi split: thư mục chỉ có fit + val (không có test) → split_scope hợp lệ; có thêm file test → bị chặn, không mở.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from experiments.replay_fingerprint import DT, SG, derived, ls, load_traces, smooth
from xsim_core.trace import Trace


def r1_operators():
    t = np.arange(0, 20, DT); f = 10.0
    wd_true = np.sin(2 * np.pi * f * t)
    w = (1 - np.cos(2 * np.pi * f * t)) / (2 * np.pi * f)  # tích phân đúng
    half = lambda x: 0.5 * (x[:-1] + x[1:])
    pred_interval = np.diff(w) / DT  # ω̇ trung bình khoảng = Δω/dt chính xác (sim tích phân đúng sẽ cho đúng giá trị này)
    meas_fd = np.diff(w) / DT
    g_fd = float(ls(pred_interval, meas_fd)[0])
    g_S = float(ls(smooth(pred_interval), smooth(meas_fd))[0])
    meas_v1 = half(savgol_filter(w, deriv=1, delta=DT, **SG)); pred_v1 = smooth(half(wd_true))
    g_v1 = float(ls(pred_v1[20:-20], meas_v1[20:-20])[0])
    ok = abs(g_fd - 1) < 1e-9 and abs(g_S - 1) < 1e-9 and abs(g_v1 - 1) > 0.2
    return dict(ok=ok, gain_v2_fd=g_fd, gain_v2_S_both=g_S, gain_v1_mismatch=g_v1)


def r2_nan_window(src):
    tr = Trace.load(src)
    d = {k: v.copy() for k, v in tr.data.items()}; m = {k: v.copy() for k, v in tr.mask.items()}
    i = 3000
    d["omega_b"][i] = np.nan; m["mocap"][i] = False
    tr2 = Trace(d, m, tr.meta)
    D = derived(tr2)
    ks = np.flatnonzero(D["ok"])
    near = np.abs(ks - i) <= 6
    finite = all(np.isfinite(D[k][ks]).all() for k in ("a", "wd", "a_pos", "v_pos", "a_sg", "wd_sg", "Wd"))
    # đối chứng: SG đạo hàm thô có bao nhiêu mẫu không hữu hạn quanh NaN
    n_nonfinite_raw = int((~np.isfinite(savgol_filter(d["omega_b"], deriv=1, delta=DT, axis=0, **SG))).any(1).sum())
    return dict(ok=bool(finite and not near.any()), excluded_near_nan=bool(not near.any()), all_finite=finite, sg_nonfinite_samples_without_mask=n_nonfinite_raw)


def r3_split_scope(trace_dir):
    tmp = Path(tempfile.mkdtemp())
    try:
        for f in Path(trace_dir).glob("*.npz"):
            if not f.stem.startswith("melon"):
                shutil.copy(f, tmp / f.name)
        tr1, bl1 = load_traces(tmp)
        c1 = {sp: sum(t.meta["split"] == sp for t in tr1.values()) for sp in ("fit", "val")}
        melon = sorted(Path(trace_dir).glob("melon*.npz"))
        if melon:
            shutil.copy(melon[0], tmp / melon[0].name)
        tr2, bl2 = load_traces(tmp)
        ok = c1 == {"fit": 9, "val": 3} and not bl1 and (not melon or (len(bl2) == 1 and bl2[0]["split"] == "test" and len(tr2) == 12))
        return dict(ok=bool(ok), counts_without_test=c1, blocked_without_test=bl1, blocked_with_test=bl2)
    finally:
        shutil.rmtree(tmp)


def main(argv=None):
    trace_dir = (argv or sys.argv[1:] or [None])[0]
    out = dict(R1_operators=r1_operators())
    if trace_dir:
        out["R2_nan_window"] = r2_nan_window(next(Path(trace_dir).glob("chirp_20251017_run1.npz")))
        out["R3_split_scope"] = r3_split_scope(trace_dir)
    for k, v in out.items():
        print(k, "PASS" if v["ok"] else "FAIL", {a: b for a, b in v.items() if a != "ok"})
    ok = all(v["ok"] for v in out.values())
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
