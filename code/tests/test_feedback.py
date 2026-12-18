"""Regression cho feedback review 23/11 (trace, provenance, G1 parity). Chạy: python -m tests.test_feedback [out.json]
Không cần SB3, MuJoCo hay Crazyflow."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.g1 import PARITY_TIERS, gate_summary
from tests.test_step1 import _rows
from xsim_core.provenance import check_or_write
from xsim_core.trace import Trace, valid_windows, validate

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(dict(test=name, passed=bool(ok), detail=str(detail)[:300]))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{str(detail)[:160]}]" if detail != "" else ""))


def _trace(n=400, dt=0.01):
    t = np.arange(n) * dt
    q = np.tile([0, 0, 0, 1.0], (n, 1))
    w = 2 * np.pi * 0.5  # vòng tròn r = 0,5 m ở 1 m, để kiểm vel ≈ dpos/dt có nghĩa
    pos = np.c_[0.5 * np.cos(w * t), 0.5 * np.sin(w * t), np.ones(n)]
    vel = np.c_[-0.5 * w * np.sin(w * t), 0.5 * w * np.cos(w * t), np.zeros(n)]
    acc = np.c_[-0.5 * w ** 2 * np.cos(w * t), -0.5 * w ** 2 * np.sin(w * t), np.full(n, 9.81)]
    data = dict(t=t, pos=pos, quat=q, vel=vel, omega_b=np.zeros((n, 3)), acc_b=acc, gyro_b=np.zeros((n, 3)))
    mask = dict(mocap=np.ones(n, bool), imu=np.ones(n, bool), airborne=np.ones(n, bool))
    meta = dict(dataset="synthetic", flight="f", source_file="-", sha256="-", commit="-", motor_order="canonical", frames="-", units={})
    return data, mask, meta


def _err_checks(tr):
    return [c for c in validate(tr) if not c["ok"] and c["level"] == "error"]


def t_trace():
    d, m, meta = _trace()
    tr = Trace(d, m, meta)
    check("trace hợp lệ không có lỗi", not _err_checks(tr), _err_checks(tr))
    # gia tốc 4 chiều bị từ chối khi tạo trace
    d4 = dict(d, acc_b=np.zeros((len(d["t"]), 4)))
    try:
        Trace(d4, m, meta); ok = False; msg = "không bị từ chối"
    except ValueError as e:
        ok, msg = "acc_b" in str(e), e
    check("acc_b 4 chiều bị từ chối khi tạo trace", ok, msg)
    # và bị validate báo nếu bị sửa sau khi tạo
    tr2 = Trace(dict(d), dict(m), meta); tr2.data["acc_b"] = np.zeros((len(d["t"]), 4))
    check("acc_b 4 chiều bị validate báo lỗi schema", any("schema" in c["check"] for c in _err_checks(tr2)), [c["check"] for c in _err_checks(tr2)])
    # mask không phải bool
    try:
        Trace(d, dict(m, imu=m["imu"].astype(int)), meta); ok = False
    except ValueError as e:
        ok = "bool" in str(e)
    check("mask kiểu int bị từ chối", ok)
    # gyro NaN trong mask imu bị phát hiện
    g = d["gyro_b"].copy(); g[100] = np.nan
    tr3 = Trace(dict(d, gyro_b=g), m, meta)
    check("gyro_b NaN trong mask imu bị phát hiện", any(c["check"].startswith("gyro_b") for c in _err_checks(tr3)), [c["check"] for c in _err_checks(tr3)])
    # NaN ngoài mask được phép
    mi = m["imu"].copy(); mi[100] = False
    tr4 = Trace(dict(d, gyro_b=g), dict(m, imu=mi), meta)
    check("gyro_b NaN ngoài mask imu được phép", not _err_checks(tr4), [c["check"] for c in _err_checks(tr4)])
    # cửa sổ không vượt gap timestamp hoặc mẫu bị mask
    t = d["t"].copy(); t[200:] += 0.5  # gap giữa mẫu 199 và 200
    mo = m["mocap"].copy(); mo[300] = False
    tr5 = Trace(dict(d, t=t), dict(m, mocap=mo), meta)
    W = valid_windows(tr5, 50, ("mocap",))
    cross_gap = np.any((W <= 199) & (W + 49 >= 200)); cross_mask = np.any((W <= 300) & (W + 49 >= 300))
    check("cửa sổ 50 mẫu không vượt gap timestamp", not cross_gap and len(W) > 0, dict(n=len(W)))
    check("cửa sổ 50 mẫu không chứa mẫu bị mask", not cross_mask)
    check("cửa sổ sát gap vẫn được giữ (150..199, 200..249)", 150 in W and 200 in W)


def _fp(**kw):
    base = dict(code_sha256="a", git_sha=None, sim="pyb", config="conv", engine="PYB", action="rpm", seed=0, n_envs=4, plant={}, env={}, ppo={},
                normalization={}, versions=dict(numpy="2.4.6", pybullet="3.2.7"), sim_source=dict(package="gym_pybullet_drones", tree_sha256="s1", git_sha="781e434"),
                sim_source_path="/a")
    return dict(base, **kw)


def t_provenance():
    cases = dict(engine=_fp(engine="DYN"), versions=_fp(versions=dict(numpy="2.4.6", pybullet="3.2.8")), n_envs=_fp(n_envs=8),
                 sim_source=_fp(sim_source=dict(package="gym_pybullet_drones", tree_sha256="s2", git_sha="781e434")))
    for k, new in cases.items():
        with tempfile.TemporaryDirectory() as d:
            check_or_write(d, _fp(), resuming=False)
            try:
                check_or_write(d, new, resuming=True); ok = False
            except RuntimeError:
                ok = True
            check(f"resume bị chặn khi đổi {k}", ok)
    with tempfile.TemporaryDirectory() as d:
        check_or_write(d, _fp(), resuming=False)
        cur = _fp(sim_source_path="/content/src/x", git_sha="abc")  # khác đường dẫn / git của package mình: vẫn tương thích
        got = check_or_write(d, cur, resuming=True)
        log = (Path(d) / "resume_log.jsonl").read_text().strip().splitlines()
        check("cấu hình tương thích vẫn resume được", got == cur)
        check("resume ghi metadata môi trường hiện tại (không trả fingerprint cũ)", len(log) == 1 and json.loads(log[0])["sim_source_path"] == "/content/src/x")
        check("fingerprint.json gốc không bị ghi đè", json.load(open(Path(d) / "fingerprint.json"))["sim_source_path"] == "/a")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "ckpt_150000_steps.zip").write_bytes(b"x")
        try:
            check_or_write(d, _fp(), resuming=True); ok = False
        except RuntimeError:
            ok = True
        check("run P0 cũ (không fingerprint) không resume, thư mục giữ nguyên", ok and not (Path(d) / "fingerprint.json").exists())


def t_g1_parity():
    full = _rows(["pyb", "mj", "cf"])
    check("G1 đủ 4 tầng parity → PASS", gate_summary(full, dict(pyb=True, mj=True, cf=True))["gate_G1"] == "PASS")
    for k in PARITY_TIERS:
        r = [x for x in full if x["test"] != f"mellinger_parity_{k}"]
        s = gate_summary(r, dict(pyb=True, mj=True, cf=True))
        check(f"G1 thiếu tầng {k} → FAIL", s["gate_G1"] == "FAIL" and f"mellinger_parity_{k}" in s["missing_mandatory"], s["missing_mandatory"])
    r = [x for x in full if not x["test"].startswith("mellinger_parity_")] + [dict(test="mellinger_parity", sim="-", config="-", engine="-", passed=False, as_expected=False)]
    z = gate_summary([], dict(pyb=False, mj=False, cf=False), require_all=False)
    check("G1 không có sim nào chạy được → FAIL (kể cả chế độ dev)", z["gate_G1"] == "FAIL", z["gate_G1"])
    check("G1 parity lỗi chạy (chỉ dòng 'mellinger_parity') → FAIL", gate_summary(r, dict(pyb=True, mj=True, cf=True))["gate_G1"] == "FAIL")


def main(out=None):
    RESULTS.clear()
    for f in (t_trace, t_provenance, t_g1_parity):
        f()
    n_fail = sum(not r["passed"] for r in RESULTS)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    if out:
        json.dump(RESULTS, open(out, "w"), ensure_ascii=False, indent=1)
    return n_fail == 0, list(RESULTS)


if __name__ == "__main__":
    ok, _ = main(sys.argv[1] if len(sys.argv) > 1 else None)
    sys.exit(0 if ok else 1)
