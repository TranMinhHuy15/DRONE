"""Test trace chuẩn (E1): lưu/đọc giữ nguyên, trace từ simulator qua cùng validate() với dữ liệu thật.
python -m tests.test_trace [--sim pyb]"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xsim_core.trace import Trace, from_adapter_run, validate


def main(sim="pyb"):
    ok_all = True
    n = 500; t = np.arange(n) * 0.01
    tr = Trace(dict(t=t, pos=np.c_[np.sin(t), np.cos(t), 1 + 0 * t], quat=np.tile([0, 0, 0, 1.0], (n, 1)), vel=np.c_[np.cos(t), -np.sin(t), 0 * t],
                    omega_b=np.zeros((n, 3))), dict(mocap=np.ones(n, bool), airborne=np.ones(n, bool)),
               dict(dataset="test", flight="x", source_file="-", sha256="-", commit="-", motor_order="canonical", frames="-", units={}))
    with tempfile.TemporaryDirectory() as d:
        tr2 = Trace.load(tr.save(Path(d) / "x.npz"))
    same = all(np.allclose(tr.data[k], tr2.data[k], atol=1e-6) for k in tr.data) and tr.meta == tr2.meta
    print(("PASS" if same else "FAIL"), "lưu/đọc .npz giữ nguyên dữ liệu và meta"); ok_all &= same
    bad = [r for r in validate(tr) if not r["ok"] and r["level"] == "error"]
    print(("PASS" if not bad else "FAIL"), "trace tổng hợp qua validate", [r["check"] for r in bad]); ok_all &= not bad
    try:
        from adapters import make_adapter
        a = make_adapter(sim, "conv")
    except Exception as ex:
        print("SKIP trace từ simulator:", repr(ex)[:120]); return ok_all
    hr = a.params.hover_rpm
    X, _ = a.run(lambda k, s: hr * (1 + 0.03 * np.array([np.sin(0.02 * k), 0, -np.sin(0.02 * k), 0])), 2.0)
    st = from_adapter_run(X, a.dt, dict(dataset=f"sim:{sim}", flight="doublet", source_file="adapter.run", sha256="-", commit="-"))
    a.close()
    bad = [r for r in validate(st) if not r["ok"] and r["level"] == "error"]
    print(("PASS" if not bad else "FAIL"), f"trace từ {sim} qua validate", [(r["check"], r["value"]) for r in bad]); ok_all &= not bad
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[2] if len(sys.argv) > 2 else "pyb") else 1)
