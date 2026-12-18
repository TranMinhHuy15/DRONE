"""I6 (protocol v1.1 §8): can thiệp cơ chế E4 có thật sự đi vào plant không.

Với mỗi sim có trên máy × mỗi điều kiện:
  V1  I0 K1–K7 trên ĐÚNG vehicle của điều kiện (K1 readback J/kM/kF/khối lượng; K4 mô-men từng trục theo J, kM của điều kiện;
      K7 lực drag theo hệ số đã nhân; drag_off → không có lực dư). Đây là cổng chính: sai J/kM/drag → K1/K4/K7 FAIL.
  V2  Điều kiện chỉ đổi đúng tham số đã khai báo so với danh định (J, kM, drag_c, trễ, τ).
  V3  Đường lệnh: đáp ứng bậc thang của CmdToRPM có trễ đúng d mẫu và bước đầu đúng α = dt/(τ+dt).
  V5  Độ nhạy của cổng: dựng plant theo điều kiện A nhưng kiểm như điều kiện B → K1/K4/K7 phải FAIL (5 cặp).
  V4  TrackEnvE4: reset/step hữu hạn; quỹ đạo train tất định theo seed; quỹ đạo eval (split, i) đúng reference_e4.sample.
python -m tests.test_e4_conditions --sims pyb,mj,cf [--engines all] [--out thư_mục]
"""
from __future__ import annotations

import argparse, json, sys, time, traceback
from pathlib import Path

import numpy as np

from tests.test_i0_vehicle import ENGINES, _jsonable, k1_readback, k2_reset, k3_hover, k4_wrench, k5_timing, k6_clip, k7_drag, make
from xsim_core.actuator import CmdToRPM
from xsim_core.conditions_e4 import CONDITIONS, PROFILE_E4, configure_actuator, make_vehicle, spec

PLANT_CONDS = ("nominal", "drag_off", "drag_x2", "J_only_cf21b", "kM_only_cf21b", "sens_cf21b")  # đổi plant vật lý
ACT_CONDS = ("nominal", "act_none", "act_slow", "act_delay_only", "act_tau_only")                  # đổi đường lệnh


def v1_plant(sim, engine, cond):
    v, sp = make_vehicle(cond)
    ad = make(sim, engine, v)
    try:
        out = {}
        for name, fn in (("K1", lambda: k1_readback(sim, ad, v)), ("K2", lambda: k2_reset(ad, v)), ("K3", lambda: k3_hover(ad, v)),
                         ("K4", lambda: k4_wrench(ad, v)), ("K5", lambda: k5_timing(ad, v)), ("K6", lambda: k6_clip(ad, v)), ("K7", lambda: k7_drag(ad, v))):
            try:
                out[name] = _jsonable(fn())
            except Exception as e:
                out[name] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=3))
        return dict(ok=all(out[k]["ok"] for k in out), **{k: out[k]["ok"] for k in out}, detail=out)
    finally:
        ad.close()


def v2_only_declared():
    v0, s0 = make_vehicle("nominal"); res = {}
    for c in CONDITIONS:
        v, s = make_vehicle(c)
        diff = {k for k, a, b in (("J", v.J_diag, v0.J_diag), ("kM", v.kM_rpm, v0.kM_rpm), ("kF", v.kF_rpm, v0.kF_rpm), ("mass", v.mass, v0.mass),
                                  ("drag", np.asarray(v.drag_c or (0, 0)), np.asarray(v0.drag_c)), ("delay", s["act_delay"], s0["act_delay"]),
                                  ("tau", s["act_tau"], s0["act_tau"])) if not np.allclose(a, b, rtol=1e-12, atol=0)}
        expect = {"nominal": set(), "act_none": {"delay", "tau"}, "act_slow": {"delay", "tau"}, "act_delay_only": {"delay"}, "act_tau_only": {"tau"},
                  "drag_off": {"drag"}, "drag_x2": {"drag"}, "J_only_cf21b": {"J"}, "kM_only_cf21b": {"kM"}, "sens_cf21b": {"J", "kM"},
                  "act_d0_t60": {"delay", "tau"}, "act_d2_t0": {"delay", "tau"}}.get(c)   # v1.3: hai góc lưới validation DR
        if expect is None:   # G0: điểm lưới g_d{d}_t{ms} — chỉ trễ/τ được phép khác danh định, đúng theo tên
            d, t = int(c.split("_")[1][1:]), int(c.split("_")[2][1:])
            expect = ({"delay"} if d != 1 else set()) | ({"tau"} if t != 30 else set())
        ok = diff == expect
        if c == "drag_x2":
            ok = ok and np.allclose(np.asarray(v.drag_c), 2 * np.asarray(v0.drag_c))
        res[c] = dict(ok=bool(ok), changed=sorted(diff), expected=sorted(expect))
    return dict(ok=all(r["ok"] for r in res.values()), detail=res)


def v3_actuator():
    res = {}
    for c in ACT_CONDS:
        sp = spec(c); act = configure_actuator(CmdToRPM("cf21b_idsia_v0", path=PROFILE_E4, ctrl_dt=0.002), sp)
        act.reset(np.full(4, 0.5)); base = act.step(np.full(4, 0.5))
        rpm = np.array([act.step(np.full(4, 0.8)) for _ in range(12)])
        moved = np.where(np.abs(rpm[:, 0] - base[0]) > 1e-9)[0]
        first = int(moved[0]) if len(moved) else -1
        alpha = 0.01 / (sp["act_tau"] + 0.01)
        frac = (rpm[first, 0] - base[0]) / ((act.gain[0] * 0.3) * 60 / (2 * np.pi)) if first >= 0 else np.nan
        ok = first == sp["act_delay"] and abs(frac - alpha) < 1e-9
        res[c] = dict(ok=bool(ok), first_change_sample=first, expected_delay=sp["act_delay"], first_step_frac=float(frac), expected_alpha=alpha)
    return dict(ok=all(r["ok"] for r in res.values()), detail=res)


def v4_env(sim, engine):
    from envs.track_env_e4 import TrackEnvE4
    from xsim_core.reference_e4 import sample
    out = {}
    for c in ("nominal", "act_slow", "sens_cf21b", "drag_x2"):
        env = TrackEnvE4(sim, engine, cond=c)
        try:
            o1, i1 = env.reset(seed=7); r1 = env.ref(2.5)[0]
            o2, i2 = env.reset(seed=7); r2 = env.ref(2.5)[0]
            fin = True
            for _ in range(30):
                o, r, term, trunc, inf = env.step(env.rpm_to_action(np.full(4, env.vehicle.hover_rpm)))
                fin &= bool(np.all(np.isfinite(o)) and np.isfinite(r))
            oe, ie = env.reset(seed=3, options=dict(ref=("test_id", 3)))
            same_eval = np.allclose(env.ref(4.0)[0], sample("test_id", 3, "L2")(4.0)[0])
            env.reset(seed=0, options=dict(ref="step"))
            ok = bool(i1["ref"] == i2["ref"] and np.allclose(r1, r2) and fin and same_eval and ie["ref"] == "test_id:3" and env.describe()["cond"]["name"] == c)
            out[c] = dict(ok=ok, train_ref=i1["ref"], deterministic=bool(i1["ref"] == i2["ref"]), finite=fin, eval_ref_ok=bool(same_eval))
        finally:
            env.close()
    return dict(ok=all(v["ok"] for v in out.values()), detail=out)


MUT_PAIRS = (("nominal", "J_only_cf21b"), ("nominal", "kM_only_cf21b"), ("J_only_cf21b", "sens_cf21b"), ("nominal", "drag_x2"), ("drag_off", "nominal"))


def v5_detects(sim, engine):
    out = {}
    for built, claimed in MUT_PAIRS:
        vb, _ = make_vehicle(built); vc, _ = make_vehicle(claimed); ad = make(sim, engine, vb)
        try:
            k = dict(K1=k1_readback(sim, ad, vc)["ok"], K4=k4_wrench(ad, vc)["ok"], K7=k7_drag(ad, vc)["ok"])
        finally:
            ad.close()
        out[f"{built}->{claimed}"] = dict(ok=not all(k.values()), **k)
    return dict(ok=all(v["ok"] for v in out.values()), detail=out)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", default="pyb,mj,cf"); ap.add_argument("--engines", choices=["main", "all"], default="main")
    ap.add_argument("--out", default=None); a = ap.parse_args(argv)
    rows, t0 = [], time.time()
    def rec(group, name, r):
        rows.append(dict(group=group, name=name, ok=bool(r["ok"]), detail=r)); print(f"[{group}] {name:42s} {'PASS' if r['ok'] else 'FAIL'}", flush=True)
    rec("V2", "only_declared_params_change", v2_only_declared())
    rec("V3", "actuator_delay_tau", v3_actuator())
    for sim in a.sims.split(","):
        engines = ENGINES[sim] if a.engines == "all" else ENGINES[sim][:1]
        for eng in engines:
            try:
                for c in PLANT_CONDS:
                    r = v1_plant(sim, eng, c); rec("V1", f"{sim}/{eng}/{c} K1–K7", r)
                rec("V5", f"{sim}/{eng}/detects_wrong_condition", v5_detects(sim, eng))
                rec("V4", f"{sim}/{eng}/TrackEnvE4", v4_env(sim, eng))
            except ImportError as e:
                rows.append(dict(group="SKIP", name=f"{sim}/{eng}", ok=None, detail=str(e))); print(f"[SKIP] {sim}/{eng}: {e}")
    ran = [r for r in rows if r["ok"] is not None]; skipped = [r["name"] for r in rows if r["ok"] is None]
    good = all(r["ok"] for r in ran) and not skipped
    print(f"GATE e4_conditions: {'PASS' if good else 'FAIL'}  {sum(r['ok'] for r in ran)}/{len(ran)} đạt, skip {len(skipped)} {skipped} | {time.time() - t0:.0f} s")
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        json.dump(_jsonable(dict(gate=good, rows=rows, skipped=skipped)), open(Path(a.out) / "e4_conditions.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
