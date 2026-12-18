"""Test cho các sửa audit bước 1 (F01, F02, F05, F06, F07, F08). Chạy: python -m tests.test_step1
Không cần SB3, MuJoCo hay Crazyflow."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate import aggregate, episode_metrics
from tests.g1 import gate_summary
from xsim_core.budget import naive_mean_sps_hours, train_hours
from xsim_core.feasibility import envelope_feasibility
from xsim_core.params import cf2x_L250_crazyflow, cf2x_pybullet
from xsim_core.provenance import check_or_write, diff_fingerprint

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(dict(test=name, passed=bool(ok), detail=str(detail)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def t_f01_ideal_tracking_any_freq():
    for hz in (50, 100, 200):
        n = int(10 * hz)
        m = episode_metrics(np.tile([0, 0, 1.0], (n, 1)), np.array([0, 0, 1.0]), np.zeros((n, 4)), False, 1 / hz, n)
        check(f"F01 bám hoàn hảo {hz} Hz → success", m["success"] and m["completed"] and m["rmse"] == 0.0, m)


def t_f05_crash_metrics():
    n, hz = 1000, 100
    P = np.tile([0, 0, 1.0], (600, 1))  # crash ở bước 600, trước đó bám hoàn hảo
    m = episode_metrics(P, np.array([0, 0, 1.0]), np.zeros((600, 4)), True, 1 / hz, n)
    check("F05 crash: RMSE hoàn tất = NaN (không còn RMSE=0 cho episode crash)", math.isnan(m["rmse"]), m["rmse"])
    check("F05 crash: coverage 0,6 và time-to-failure 6 s", abs(m["coverage"] - 0.6) < 1e-9 and abs(m["time_to_failure_s"] - 6.0) < 1e-9, m)
    exp = math.sqrt(((10.0 - 6.0) / (10.0 - 5.0 + 0.01)) * 4.0)  # 2 m trên phần sau crash của cửa sổ 5–10 s
    check("F05 metric chịu thất bại > 0 và đúng định nghĩa", abs(m["rmse_failure_aware"] - exp) < 0.02, (m["rmse_failure_aware"], exp))
    ok = episode_metrics(np.tile([0, 0, 1.05], (n, 1)), np.array([0, 0, 1.0]), np.zeros((n, 4)), False, 1 / hz, n)
    agg = aggregate([dict(m, seed=0), dict(ok, seed=1)])
    check("F05 tổng hợp: RMSE chỉ trên episode hoàn tất, có coverage và TTF",
          agg["n_completed"] == 1 and abs(agg["rmse_median_completed"] - 0.05) < 1e-9 and agg["time_to_failure_median_s"] == 6.0, agg)


def t_f02_feasibility():
    pyb, cf = cf2x_pybullet(0.027), cf2x_L250_crazyflow()
    f = envelope_feasibility(pyb, cf, "rpm")
    check("F02 pyb→cf src-calib RPM: T/W tối đa ≈ 0,805 → không hover được", abs(f["tw_max"] - 0.805) < 0.005 and not f["hover_feasible"], f)
    g = envelope_feasibility(cf, cf, "rpm")
    check("F02 cùng plant: hover khả thi", g["hover_feasible"], g)


def t_f06_budget():
    sps = {("pyb", "rpm"): 600.0, ("pyb", "ctbr"): 300.0, ("cf", "rpm"): 400.0, ("cf", "ctbr"): 200.0}
    plan = [(s, a, 2_000_000, 5) for (s, a) in sps]
    h, _ = train_hours(plan, sps)
    exp = sum(5 * 2e6 / v for v in sps.values()) / 3600
    check("F06 Σ steps_i/SPS_i", abs(h - exp) < 1e-9, round(h, 2))
    check("F06 công thức cũ (SPS trung bình cộng) cho số thấp hơn", naive_mean_sps_hours(plan, sps) < h,
          (round(naive_mean_sps_hours(plan, sps), 2), round(h, 2)))


def _rows(sims):
    from tests.g1 import ENGINES, MANDATORY_PER_ADAPTER
    rows = []
    for s in sims:
        for e in ENGINES[s]:
            for c in ("conv", "phys"):
                rows += [dict(test=t, sim=s, config=c, engine=e, passed=True, as_expected=True) for t in MANDATORY_PER_ADAPTER]
    if "pyb" in sims and "mj" in sims: rows.append(dict(test="dyn_pyb_vs_dyn_mj_mm", sim="mj", config="phys", engine="DYN", passed=True, as_expected=True))
    if "cf" in sims: rows += [dict(test=f"mellinger_parity_{k}", sim="-", config="-", engine="-", passed=True, as_expected=True)
                              for k in ("state2attitude", "attitude2force_torque", "body_rate2force_torque", "force_torque2rotor_vel")]
    return rows


def t_f07_gate():
    full = gate_summary(_rows(["pyb", "mj", "cf"]), dict(pyb=True, mj=True, cf=True))
    check("F07 đủ 3 sim + đủ test → PASS", full["gate_G1"] == "PASS", full["gate_G1"])
    part = gate_summary(_rows(["pyb"]), dict(pyb=True, mj=False, cf=False))
    check("F07 thiếu sim → FAIL khi require_all", part["gate_G1"] == "FAIL", part["gate_G1"])
    dev = gate_summary(_rows(["pyb"]), dict(pyb=True, mj=False, cf=False), require_all=False)
    check("F07 thiếu sim, chế độ dev → PASS-PARTIAL (không phải PASS)", dev["gate_G1"] == "PASS-PARTIAL", dev["gate_G1"])
    r = _rows(["pyb", "mj", "cf"]); r = [x for x in r if not (x["test"] == "freefall_err_pct" and x["sim"] == "mj")]
    miss = gate_summary(r, dict(pyb=True, mj=True, cf=True))
    check("F07 thiếu test bắt buộc → FAIL", miss["gate_G1"] == "FAIL" and miss["missing_mandatory"], miss["missing_mandatory"][:2])


def t_f08_provenance():
    with tempfile.TemporaryDirectory() as d:
        fp = dict(code_sha256="a", sim="pyb", config="conv", engine="PYB", action="rpm", seed=0, plant={}, env={}, ppo={}, normalization={}, versions={})
        check_or_write(d, fp, resuming=False)
        check_or_write(d, dict(fp), resuming=True)
        try:
            check_or_write(d, dict(fp, engine="DYN"), resuming=True); ok = False
        except RuntimeError:
            ok = True
        check("F08 đổi engine rồi resume → bị chặn", ok)
        check("F08 diff chỉ ra trường khác", diff_fingerprint(fp, dict(fp, code_sha256="b")) == ["code_sha256"])
    with tempfile.TemporaryDirectory() as d:
        try:
            check_or_write(d, {}, resuming=True); ok = False
        except RuntimeError:
            ok = True
        check("F08 checkpoint cũ không có fingerprint → không resume", ok)


def main(out=None):
    RESULTS.clear()
    for f in (t_f01_ideal_tracking_any_freq, t_f05_crash_metrics, t_f02_feasibility, t_f06_budget, t_f07_gate, t_f08_provenance):
        f()
    n_fail = sum(not r["passed"] for r in RESULTS)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    if out:
        json.dump(RESULTS, open(out, "w"), ensure_ascii=False, indent=1)
    return n_fail == 0, list(RESULTS)


if __name__ == "__main__":
    ok, _ = main(sys.argv[1] if len(sys.argv) > 1 else None)
    sys.exit(0 if ok else 1)
