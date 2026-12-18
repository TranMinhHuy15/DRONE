"""Kiểm lớp chấp hành (I0).

A1 step     : lệnh bậc 0,3 → 0,7: không đổi trong d mẫu đầu, rồi y = 1 − (1−α)^k; ZOH 5 bước/ mẫu.
A2 tái hiện : chạy CmdToRPM trên raw val/test/fit (cùng mask KB: is_flying, eRPM hợp lệ, 0,16 < c < 0,99, bỏ 30 mẫu đầu),
              R² từng motor-chuyến (rad/s), trung bình → so với KB v5.1 (fit/val/test). Khác biệt chỉ đến từ hàng đợi
              (KB dùng np.roll: d mẫu đầu lấy từ cuối chuỗi — đều nằm trong 30 mẫu bị bỏ) → kỳ vọng trùng ≤ 1e-6.
A3 clip     : số mẫu RPM ĐO và RPM DỰ ĐOÁN từ lệnh > rpm_max hồ sơ. Cổng chỉ xét fit + val + raw_only_fit;
              test (melon) chỉ báo cáo, không dùng để quyết định.
Chạy: IDSIA_RAW_DIR=<thư mục raw dev> python -m tests.test_actuator [--out f.json]
"""
from __future__ import annotations

import argparse, json, os
from pathlib import Path

import numpy as np
import pandas as pd

from xsim_core.actuator import CmdToRPM, MeasuredRPM
from xsim_core.vehicle import load_vehicle
from xsim_data import idsia as XID

KB_R2 = dict(fit=None, val=0.7128, test=None)  # val đã báo; fit/test đọc từ kb_summary nếu có


def a1_step():
    a = CmdToRPM()
    C = np.r_[np.full((5, 4), 0.3), np.full((40, 4), 0.7)]
    R = a.run(C)
    y = (R / 60 * 2 * np.pi - a.offset) / a.gain
    k = np.arange(len(C)); ok = True
    exp = np.where(k < 5 + a.d, 0.3, 0.7 - 0.4 * (1 - a.alpha) ** (k - 5 - a.d + 1))
    err = float(np.abs(y - exp[:, None]).max())
    hold = MeasuredRPM().expand(np.arange(3)[:, None] * np.ones((1, 4)))
    ok = err < 1e-12 and hold.shape == (15, 4) and np.all(hold[:5] == 0) and np.all(hold[5:10] == 1)
    # 63 % thời điểm
    i63 = int(np.argmax(y[:, 0] >= 0.3 + 0.4 * (1 - np.exp(-1))))
    return dict(ok=bool(ok), max_err=err, t63_ms=float((i63 - 5) * 10), expect_t63_ms=f"≈ d + τ = {a.d * 10 + a.tau * 1000:.0f} ms (lưới 10 ms)",
                n_hold=int(MeasuredRPM().n_hold))


def raw_arrays(r):
    E = XID.raw_rpm(r) * 2 * np.pi / 60; C = r[[f"m{i}_thrust" for i in range(1, 5)]].values
    ok = r.is_flying.values.astype(bool) & np.isfinite(E).all(1) & (C.min(1) > 0.16) & (C.max(1) < 0.99); ok[:30] = False
    return E, C, ok


def a2_a3(raw_dir):
    RAW = {n: pd.read_csv(Path(raw_dir) / f"{n}.csv", index_col=0) for n in XID.RAW_NAMES}
    a = CmdToRPM(); v = load_vehicle()
    r2 = {"fit": [], "val": [], "test": []}; clip = []
    for n, r in RAW.items():
        sp = XID.split_of(n); sp = "fit" if sp in ("fit", "raw_only_fit") else sp
        E, C, ok = raw_arrays(r)
        P = a.run(C) * 2 * np.pi / 60
        for i in range(4):
            y, p = E[ok, i], P[ok, i]
            r2[sp].append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        rpm = XID.raw_rpm(r); fl = r.is_flying.values.astype(bool)
        clip.append(dict(run=n, split=XID.split_of(n), meas_rpm_max=float(np.nanmax(rpm[fl])), meas_over=int(np.nansum(rpm[fl] > v.rpm_max)),
                         pred_rpm_max=float(np.max(P[fl] * 60 / 2 / np.pi)), pred_over=int((P[fl] * 60 / 2 / np.pi > v.rpm_max).sum())))
    return {k: float(np.mean(x)) for k, x in r2.items()}, pd.DataFrame(clip)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=os.environ.get("IDSIA_RAW_DIR")); ap.add_argument("--kb-summary", default=os.environ.get("KB_SUMMARY"))
    ap.add_argument("--out"); A = ap.parse_args(argv)
    out = dict(A1_step=a1_step())
    if A.raw:
        kb = dict(KB_R2)
        if A.kb_summary and Path(A.kb_summary).exists():
            m2 = json.load(open(A.kb_summary, encoding="utf-8"))["kb"]["m2"]
            kb.update(m2["r2_fixed_gains"])
        r2, clip = a2_a3(A.raw)
        diff = {k: (None if kb.get(k) is None else abs(r2[k] - kb[k])) for k in r2}
        out["A2_reproduce"] = dict(ok=bool(all(d is None or d < 5e-5 for d in diff.values())), r2=r2, kb=kb, abs_diff=diff,
                                   note="so với r2_fixed_gains trong kb_summary (nếu không có: val 0,7128 làm tròn) → ngưỡng 5e-5")
        dev = clip[clip.split != "test"]; te = clip[clip.split == "test"]
        out["A3_clip"] = dict(ok=bool(dev.meas_over.sum() == 0 and dev.pred_over.sum() == 0), gate_on="fit + val + raw_only_fit (đo VÀ dự đoán từ lệnh)",
                              table=clip.to_dict("records"), meas_over_dev=int(dev.meas_over.sum()), pred_over_dev=int(dev.pred_over.sum()),
                              meas_over_test_report_only=int(te.meas_over.sum()), pred_over_test_report_only=int(te.pred_over.sum()),
                              rpm_max=load_vehicle().rpm_max, margin_meas_dev_rpm=float(load_vehicle().rpm_max - dev.meas_rpm_max.max()), margin_pred_dev_rpm=float(load_vehicle().rpm_max - dev.pred_rpm_max.max()))
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    for k, v in out.items():
        if isinstance(v, dict): print(k, "PASS" if v["ok"] else "FAIL", {kk: vv for kk, vv in v.items() if kk not in ("table",)})
    if A.out: json.dump(out, open(A.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    return out


if __name__ == "__main__":
    import sys
    sys.exit(0 if main()["ok"] else 1)
