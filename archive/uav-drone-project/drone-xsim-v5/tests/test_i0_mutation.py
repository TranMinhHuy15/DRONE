"""Kiểm chính bộ kiểm K4: cài lỗi VÀO PLANT của simulator (không phải vào hồ sơ) → K4 phải trượt.

Mỗi sim × engine (bộ nominal_idsia): đối chứng (không cài lỗi) phải PASS; mỗi đột biến phải FAIL:
  kM_x1_30, kM_x1_05 (yaw), kF_x1_03 (lực đẩy), yaw_flip (dấu yaw).
Chạy: python -m tests.test_i0_mutation [--sims pyb,mj,cf] [--out f.json]; exit 1 nếu có tổ hợp thiếu/skip/sai.
"""
from __future__ import annotations

import argparse, json, sys, traceback

import numpy as np

from tests.test_i0_vehicle import ENGINES, k4_wrench, make
from xsim_core.vehicle import load_vehicle

MUTS = ("none", "kM_x1_30", "kM_x1_05", "kF_x1_03", "yaw_flip")


def mutate(ad, m):
    if m == "none":
        return
    if ad.name in ("pyb", "mj"):
        e = ad.env
        if m.startswith("kM"):
            e.KM = e.KM * (1.30 if m == "kM_x1_30" else 1.05)
        elif m == "kF_x1_03":
            e.KF = e.KF * 1.03
        elif m == "yaw_flip":
            e.KM = -e.KM
        return
    d = ad.sim.data; P = d.params; jnp = ad.jnp
    if m.startswith("kM"):
        P = P.replace(rpm2torque=P.rpm2torque * (1.30 if m == "kM_x1_30" else 1.05))
    elif m == "kF_x1_03":
        P = P.replace(rpm2thrust=P.rpm2thrust * 1.03)
    elif m == "yaw_flip":
        P = P.replace(rpm2torque=-P.rpm2torque)
    ad.sim.data = d.replace(params=P)
    ad.sim.build_default_data()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", default="pyb,mj,cf"); ap.add_argument("--out"); a = ap.parse_args(argv)
    v = load_vehicle()
    rows, skipped = [], []
    for sim in a.sims.split(","):
        for eng in ENGINES[sim]:
            for m in MUTS:
                try:
                    ad = make(sim, eng, v)
                except ImportError as e:
                    skipped.append(dict(sim=sim, engine=eng, mutation=m, reason=str(e))); continue
                try:
                    mutate(ad, m)
                    r = k4_wrench(ad, v)
                    want_pass = m == "none"
                    rows.append(dict(sim=sim, engine=eng, mutation=m, k4_pass=bool(r["ok"]), as_expected=bool(r["ok"]) == want_pass,
                                     max_err_T=r["max_err_T"], max_err_tau_per_axis=r["max_err_tau_per_axis"]))
                except Exception as e:
                    rows.append(dict(sim=sim, engine=eng, mutation=m, k4_pass=None, as_expected=False, error=f"{type(e).__name__}: {e}",
                                     tb=traceback.format_exc(limit=3)))
                finally:
                    ad.close()
                x = rows[-1]
                print(f"{sim:3s} {eng:16s} {m:10s} K4={'PASS' if x['k4_pass'] else 'FAIL'}  {'đúng dự đoán' if x['as_expected'] else '!! SAI DỰ ĐOÁN'}"
                      f"  errT={x.get('max_err_T', float('nan')):.1e} errτ={np.round(x.get('max_err_tau_per_axis', [np.nan]*3), 4).tolist()} {x.get('error', '')}", flush=True)
    n_exp = sum(len(ENGINES[s]) for s in a.sims.split(",")) * len(MUTS)
    ok = not skipped and len(rows) == n_exp and all(r["as_expected"] for r in rows)
    print(f"GATE mutation: {'PASS' if ok else 'FAIL'}  {sum(r['as_expected'] for r in rows)}/{n_exp}, skip {len(skipped)}")
    if a.out:
        json.dump(dict(rows=rows, skipped=skipped, n_expected=n_exp, all_ok=ok), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
