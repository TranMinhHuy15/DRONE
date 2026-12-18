"""I0 — kiểm plant sau khi nạp hồ sơ xe (mặc định cf21b_idsia_v0), chạy với CẢ HAI bộ J/kM.

Các kiểm (mỗi adapter × engine × variant):
  K1 readback    : tham số đọc NGƯỢC từ simulator (không từ hồ sơ) khớp hồ sơ (≤1e-6 tương đối).
  K2 reset       : reset về trạng thái tùy ý (có vận tốc, ω, nghiêng) rồi đọc lại → khớp.
  K3 hover       : giữ hover_rpm 1 s từ nghỉ → |Δpos| < 5 mm, nghiêng < 0,1°.
  K4 wrench      : từ hover, đổi RPM từng motor một (±1500), 1 bước điều khiển; lực đẩy và mô-men SUY RA từ Δv, Δω
                   so với vehicle.wrench(u) (≤2% của độ lớn kỳ vọng). Kiểm luôn thứ tự motor và dấu yaw.
  K5 timing      : t sim tăng đúng dt mỗi bước; bước vật lý con = sim_freq/ctrl_freq; ghi thời gian thực/bước.
  K6 clipping    : giới hạn clip BÊN TRONG simulator = rpm_max hồ sơ; lệnh 25 000 không bị cắt, 26 000 cho cùng lực như 25 000.

Chạy:  python -m tests.test_i0_vehicle [--sims pyb,mj,cf] [--out results.json]
Simulator nào không import được thì ghi "skipped" kèm lý do, không tính là đạt.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback

import numpy as np

from xsim_core.conventions import State, quat_from_euler, rotmat, tilt_deg
from xsim_core.vehicle import load_vehicle

VARIANTS = ("nominal_idsia", "sens_cf21b")
ENGINES = dict(pyb=("PYB", "DYN"), mj=("MJC", "DYN"), cf=("first_principles",))
TOL_PARAM, TOL_WRENCH, TOL_RESET, HOVER_POS, HOVER_TILT = 1e-6, 0.02, 1e-6, 5e-3, 0.1
DU = 1500.0


def make(sim, engine, vehicle):
    if sim == "pyb":
        from adapters.pyb import PybAdapter
        return PybAdapter(engine=engine, vehicle=vehicle)
    if sim == "mj":
        from adapters.mj import MjAdapter
        return MjAdapter(engine=engine, vehicle=vehicle)
    if sim == "cf":
        from adapters.cf import CfAdapter
        return CfAdapter(engine=engine, vehicle=vehicle)
    raise KeyError(sim)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


# ---------------- K1 ----------------
def k1_readback(sim, ad, v):
    rb = ad.plant_readback()
    exp = dict(mass=v.mass, J_diag=v.J_diag, rpm_max=v.rpm_max, g=v.g)
    got = {}
    if sim == "pyb":
        got = dict(mass=rb["mass"], J_diag=rb["J_diag"], rpm_max=rb["MAX_RPM"], g=rb["g"], kF=rb["KF"], kM=rb["KM"],
                   L_xy=rb["L_xy_from_props"], L_xy_arm=rb["arm"] / np.sqrt(2), env_M=rb["env_M"], env_J=rb["env_J_diag"])
    elif sim == "mj":
        got = dict(mass=rb["mass"], J_diag=rb["J_diag"], rpm_max=rb["MAX_RPM"], g=rb["g"], kF=rb["KF"], kM=rb["KM"],
                   L_xy=rb["L_xy_from_arm"], env_M=rb["env_M"], env_J=rb["env_J_diag"])
    elif sim == "cf":
        got = dict(mass=rb["mass"], J_diag=rb["J_diag"], rpm_max=rb["rpm_clip"][1], g=-rb["gravity"][2], kF=rb["rpm2thrust"][2],
                   kM=rb["rpm2torque"][2], L_xy=rb["L_xy"], kF_lin=abs(rb["rpm2thrust"][1]) + abs(rb["rpm2thrust"][0]),
                   kM_lin=abs(rb["rpm2torque"][1]) + abs(rb["rpm2torque"][0]), prop_inertia=rb["prop_inertia"],
                   rotor_dyn=max(map(abs, rb["rotor_dyn_coef"])))
        if v.drag_c:  # drag hiệu dụng bật: D = diag(−m·cx, −m·cy, 0)
            got.update(drag_xx=rb["drag_matrix_diag"][0], drag_yy=rb["drag_matrix_diag"][1], drag_zz=rb["drag_matrix_diag"][2],
                       drag_offdiag=rb["drag_matrix_offdiag_absmax"])
            exp.update(drag_xx=-v.mass * v.drag_c[0], drag_yy=-v.mass * v.drag_c[1])
        else:
            got.update(drag=rb["drag_matrix_absmax"])
    exp.update(kF=v.kF_rpm, kM=v.kM_rpm, L_xy=v.L_xy, L_xy_arm=v.L_xy, env_M=v.mass, env_J=v.J_diag)
    zero_keys = ("kF_lin", "kM_lin", "prop_inertia", "drag", "rotor_dyn", "drag_zz", "drag_offdiag")
    errs = {}
    for k, val in got.items():
        if k in zero_keys:
            errs[k] = float(abs(val))
        else:
            # PyBullet/MuJoCo lưu float64; Crazyflow lưu float32 → nới theo độ chính xác máy
            errs[k] = rel(val, exp[k])
    tol = TOL_PARAM  # float32 của Crazyflow (~6e-8) vẫn dưới ngưỡng này
    ok = all((e <= 1e-12) if k in zero_keys else (e <= tol) for k, e in errs.items())
    return dict(ok=bool(ok), rel_err=errs, readback=_jsonable(rb))


# ---------------- K2 ----------------
def k2_reset(ad, v):
    """Chạy vài bước để đồng hồ gốc của sim chạy, rồi reset về trạng thái tùy ý: trạng thái khớp, đồng hồ adapter VÀ đồng hồ gốc về 0,
    và cùng trạng thái + cùng lệnh cho cùng bước kế tiếp (không còn trạng thái ẩn)."""
    s = State(np.array([0.3, -0.2, 1.4]), quat_from_euler([0.1, -0.05, 0.3]), np.array([0.5, -0.3, 0.2]),
              np.array([0.4, -0.6, 0.8]), np.full(4, v.hover_rpm))
    ad.reset(State.hover(1.0, rotor=v.hover_rpm))
    ad.step_rotor_n(np.full(4, v.hover_rpm * 1.05), 10)
    clk_before = ad.native_clock()
    r = ad.reset(s)
    clk = ad.native_clock()
    errs = dict(pos=float(np.abs(r.pos - s.pos).max()), quat=float(min(np.abs(r.quat - s.quat).max(), np.abs(r.quat + s.quat).max())),
                vel=float(np.abs(r.vel - s.vel).max()), omega_b=float(np.abs(r.omega_b - s.omega_b).max()),
                adapter_t=float(abs(ad.t)), native_time=float(abs(clk["time_s"])), native_counter=float(abs(clk["step_counter"])))
    if "mj_data_time_s" in clk:
        errs["mj_data_time"] = float(abs(clk["mj_data_time_s"]))
    if r.rotor is not None:
        errs["rotor"] = float(np.abs(r.rotor - s.rotor).max() / v.hover_rpm)
    tol = TOL_RESET if ad.name != "cf" else 1e-5  # float32
    a = ad.step_rotor(np.full(4, v.hover_rpm)).vec()
    ad.reset(s)
    b = ad.step_rotor(np.full(4, v.hover_rpm)).vec()
    errs["repeat_step"] = float(np.abs(a - b).max())
    return dict(ok=bool(all(e <= tol for e in errs.values()) and clk_before["step_counter"] > 0), err=errs, tol=tol,
                native_clock_before_reset=clk_before, native_clock_after_reset=clk)


# ---------------- K3 ----------------
def k3_hover(ad, v):
    s0 = ad.reset(State.hover(1.0, rotor=v.hover_rpm))
    u = np.full(4, v.hover_rpm)
    s = ad.step_rotor_n(u, ad.ctrl_freq)
    dpos = float(np.linalg.norm(s.pos - s0.pos))
    tilt = float(tilt_deg(s.quat))
    return dict(ok=bool(dpos < HOVER_POS and tilt < HOVER_TILT), dpos_m=dpos, tilt_deg=tilt, t=float(s.t), hover_rpm=v.hover_rpm)


# ---------------- K4 ----------------
def implied_wrench(ad, v, u):
    """Một bước điều khiển từ hover tĩnh; suy lực đẩy (thân) và mô-men từ Δv, Δω."""
    s0 = ad.reset(State.hover(1.0, rotor=v.hover_rpm))
    s1 = ad.step_rotor(u)
    dt = s1.t - s0.t
    R = rotmat(s1.quat)
    a_w = (s1.vel - s0.vel) / dt + np.array([0.0, 0.0, v.g])
    T = float(v.mass * (R.T @ a_w)[2])
    J = np.asarray(v.J_diag, float)
    w0, w1 = s0.omega_b, s1.omega_b
    wm = 0.5 * (w0 + w1)
    tau = J * (w1 - w0) / dt + np.cross(wm, J * wm)
    return T, tau


def axis_err(sim, exp, floor):
    """Sai số tương đối THEO TỪNG TRỤC; trục có |kỳ vọng| < floor so tuyệt đối với floor."""
    sim, exp = np.asarray(sim, float), np.asarray(exp, float)
    return np.abs(sim - exp) / np.maximum(np.abs(exp), floor)


def k4_wrench(ad, v):
    """Từ hover, đổi RPM một motor, 1 bước. Mỗi trục mô-men chấm riêng (≤2 % của chính trục đó).
    Ngưỡng tuyệt đối gần 0: TAU_FLOOR = 1e-3 × mô-men yaw do ΔRPM một motor gây ra (≈ 0,1 % của trục nhỏ nhất).
    Kiểm độ nhạy: cùng số đo phải TRƯỢT khi so với hồ sơ đã làm sai (kM ×1,3; kM ×1,05; kF ×1,03; L ×1,03; đảo dấu yaw; đổi chỗ m1↔m2)."""
    import copy
    rows, ok = [], True
    tz_one = abs(float(v.kM_rpm * ((v.hover_rpm + DU) ** 2 - v.hover_rpm ** 2)))
    floor = 1e-3 * tz_one
    T_h, tau_h = implied_wrench(ad, v, np.full(4, v.hover_rpm))
    hover_ok = bool(abs(T_h - v.mass * v.g) / (v.mass * v.g) <= TOL_WRENCH and np.all(np.abs(tau_h) <= floor))
    ok &= hover_ok
    meas = []
    for i in range(4):
        for sgn in (+1, -1):
            u = np.full(4, v.hover_rpm); u[i] += sgn * DU
            T_e, tau_e = v.wrench(u)
            T_s, tau_s = implied_wrench(ad, v, u)
            meas.append((u, T_s, tau_s))
            e_T = abs(T_s - T_e) / T_e
            e_tau = axis_err(tau_s, tau_e, floor)
            sign_ok = bool(np.all(np.sign(tau_s) == np.sign(tau_e)))
            r_ok = bool(e_T <= TOL_WRENCH and np.all(e_tau <= TOL_WRENCH) and sign_ok)
            ok &= r_ok
            rows.append(dict(motor=i + 1, du=sgn * DU, T_exp=T_e, T_sim=T_s, tau_exp=tau_e.tolist(), tau_sim=tau_s.tolist(),
                             err_T=float(e_T), err_tau_per_axis=e_tau.tolist(), sign_ok=sign_ok, ok=r_ok))

    def wrong(**kw):
        w = copy.deepcopy(v)
        for k, f in kw.items():
            if k == "yaw_flip":
                w.yaw_sign = -np.asarray(w.yaw_sign, float)
            elif k == "swap12":
                continue
            else:
                setattr(w, k, getattr(w, k) * f)
        return w

    detects = {}
    for name, kw in dict(kM_x1_30=dict(kM_rpm=1.30), kM_x1_05=dict(kM_rpm=1.05), kF_x1_03=dict(kF_rpm=1.03), L_x1_03=dict(L_xy=1.03),
                         yaw_flip=dict(yaw_flip=True), swap_m1_m2=dict(swap12=True)).items():
        w = wrong(**kw); fail = False
        for u, T_s, tau_s in meas:
            uu = u[[1, 0, 2, 3]] if name == "swap_m1_m2" else u
            T_e, tau_e = w.wrench(uu)
            if abs(T_s - T_e) / T_e > TOL_WRENCH or np.any(axis_err(tau_s, tau_e, floor) > TOL_WRENCH) or not np.all(np.sign(tau_s) == np.sign(tau_e)):
                fail = True; break
        detects[name] = fail
    ok &= all(detects.values())
    return dict(ok=bool(ok), hover_ok=hover_ok, hover_T_sim=T_h, hover_T_exp=v.mass * v.g, hover_tau_sim=tau_h.tolist(), tau_floor=floor,
                rows=rows, max_err_T=max(r["err_T"] for r in rows), max_err_tau_per_axis=np.max([r["err_tau_per_axis"] for r in rows], axis=0).tolist(),
                detects_wrong_profile=detects)


# ---------------- K5 ----------------
def k5_timing(ad, v, n=200):
    """Đồng hồ adapter VÀ đồng hồ gốc của sim (data.time / core.steps / step_counter) tăng đúng dt mỗi bước, bắt đầu từ 0 sau reset."""
    ad.reset(State.hover(1.0, rotor=v.hover_rpm))
    u = np.full(4, v.hover_rpm)
    c0 = ad.native_clock()
    ts, nts = [ad.state().t], [c0["time_s"]]
    t0 = time.perf_counter()
    for _ in range(n):
        ts.append(ad.step_rotor(u).t); nts.append(ad.native_clock()["time_s"])
    wall = (time.perf_counter() - t0) / n
    c1 = ad.native_clock()
    dts, ndts = np.diff(ts), np.diff(nts)
    substeps = ad.sim_freq // ad.ctrl_freq
    tol_t = 1e-9 if ad.name != "cf" else 1e-6
    chk = dict(adapter_dt=bool(np.allclose(dts, ad.dt, rtol=0, atol=1e-9) and abs(ts[-1] - n * ad.dt) < 1e-9),
               native_start_zero=bool(abs(c0["time_s"]) < 1e-12 and c0["step_counter"] == 0),
               native_dt=bool(np.allclose(ndts, ad.dt, rtol=0, atol=tol_t) and abs(nts[-1] - n * ad.dt) < tol_t * n),
               native_counter=bool(c1["step_counter"] == n * substeps and abs(c1["counter_time_s"] - n * ad.dt) < tol_t * n),
               adapter_eq_native=bool(abs(ts[-1] - nts[-1]) < tol_t * n),
               clock_source_declared=bool(c1.get("clock_source")))
    extra = {}
    if ad.name == "pyb":
        extra = dict(pyb_steps_per_ctrl=int(ad.env.PYB_STEPS_PER_CTRL), pyb_timestep=float(ad.env.PYB_TIMESTEP))
        chk["native_substeps"] = extra["pyb_steps_per_ctrl"] == substeps
    elif ad.name == "mj":
        extra = dict(mj_timestep=float(ad.env.model.opt.timestep), mj_steps_per_ctrl=int(ad.env.SIM_STEPS_PER_CTRL))
        chk["native_substeps"] = abs(extra["mj_timestep"] - 1.0 / ad.sim_freq) < 1e-12 and extra["mj_steps_per_ctrl"] == substeps
        # MJC: data.time phải tăng (mj_step chạy); DYN: data.time đứng yên là hành vi gốc của repo, chỉ ghi lại
        extra["mj_data_time_end_s"] = c1["mj_data_time_s"]
        if ad.engine == "MJC":
            chk["mjc_data_time_eq_counter"] = abs(c1["mj_data_time_s"] - c1["counter_time_s"]) < tol_t * n
    elif ad.name == "cf":
        extra = dict(cf_freq=int(ad.sim.freq), cf_substeps=int(ad.substeps))
        chk["native_substeps"] = extra["cf_freq"] == ad.sim_freq and extra["cf_substeps"] == substeps
    return dict(ok=bool(all(chk.values())), checks=chk, clock_source=c1.get("clock_source"), dt=ad.dt, dt_min=float(dts.min()), dt_max=float(dts.max()), native_dt_min=float(ndts.min()),
                native_dt_max=float(ndts.max()), native_clock_end=c1, substeps=substeps, wall_s_per_step=wall, **extra)


# ---------------- K6 ----------------
def internal_clip(ad):
    if ad.name in ("pyb", "mj"):
        return float(ad.env.MAX_RPM)
    return float(ad.rpm_clip[1])


def k6_clip(ad, v):
    lim = internal_clip(ad)
    T25, _ = implied_wrench(ad, v, np.full(4, 25000.0))
    T26, _ = implied_wrench(ad, v, np.full(4, 26000.0))
    T25_e = 4 * v.kF_rpm * 25000.0 ** 2
    e25 = abs(T25 - T25_e) / T25_e
    e26 = abs(T26 - T25_e) / T25_e
    # Bỏ lớp np.clip của adapter, đưa thẳng 26 000 vào simulator để thấy clip BÊN TRONG
    raw = None
    if ad.name in ("pyb", "mj"):
        s0 = ad.reset(State.hover(1.0, rotor=v.hover_rpm))
        if ad.name == "pyb":
            ad.env.step(np.full((1, 4), 26000.0))
            vel = np.asarray(ad.env.vel[0], float)
        else:
            ad.env.step(np.full((1, 4), 26000.0))
            vel = np.asarray(ad.env.vel[0], float)
        a = (vel - s0.vel) / ad.dt + np.array([0, 0, v.g])
        raw = float(abs(v.mass * a[2] - T25_e) / T25_e)
    ok = bool(abs(lim - v.rpm_max) < 1e-6 * v.rpm_max and e25 <= TOL_WRENCH and e26 <= TOL_WRENCH and (raw is None or raw <= TOL_WRENCH))
    return dict(ok=ok, internal_limit=lim, profile_limit=v.rpm_max, err_T_at_25000=float(e25), err_T_cmd26000_vs_25000=float(e26),
                err_T_raw26000_bypass_adapter=raw)


# ---------------- K7 ----------------
def k7_drag(ad, v):
    """Lực drag trong plant. Trạng thái: nghiêng (roll 0,15, pitch −0,1, yaw 0,7 rad) để trục thân trộn với trục thế giới,
    v_world = (1,2; −0,8; 0,4) m/s, ω = 0, RPM hover; một bước điều khiển. Lực SUY RA = m·(Δv/dt + g) − lực đẩy kỳ vọng.
    Drag bật: khớp F_drag hồ sơ ở trung điểm bước (v ≈ trung bình hai đầu) từng trục ≤ 2 %; trục z thân ≈ 0.
    Drag tắt: |lực dư| ≤ 1 % lực drag tham chiếu (không có drag ẩn/native nào cộng trùng)."""
    from scipy.spatial.transform import Rotation as Rr
    q = quat_from_euler([0.15, -0.10, 0.7]); vw = np.array([1.2, -0.8, 0.4])
    s0 = ad.reset(State(np.array([0.0, 0.0, 1.0]), q, vw, np.zeros(3), np.full(4, v.hover_rpm)))
    s1 = ad.step_rotor(np.full(4, v.hover_rpm))
    dt = s1.t - s0.t
    R = Rr.from_quat(s0.quat).as_matrix()
    T = 4 * v.kF_rpm * v.hover_rpm ** 2
    F_res_w = v.mass * ((s1.vel - s0.vel) / dt + np.array([0, 0, v.g])) - R @ np.array([0, 0, T])
    F_res_b = R.T @ F_res_w
    v_mid_b = R.T @ (0.5 * (s0.vel + s1.vel))
    cx, cy = (v.drag_c if v.drag_c else load_vehicle(v.vehicle_id, v.variant, drag=True).drag_c)
    F_ref_b = -v.mass * np.array([cx * v_mid_b[0], cy * v_mid_b[1], 0.0])
    scale = float(np.abs(F_ref_b[:2]).max())
    if v.drag_c:
        e = np.abs(F_res_b - F_ref_b) / np.maximum(np.abs(F_ref_b), 0.01 * scale)
        ok = bool(np.all(e[:2] <= TOL_WRENCH) and abs(F_res_b[2]) <= 0.02 * scale)
        return dict(ok=ok, drag_on=True, F_body_sim=F_res_b.tolist(), F_body_expected=F_ref_b.tolist(), rel_err_xy=e[:2].tolist(), z_over_scale=float(abs(F_res_b[2]) / scale))
    r = float(np.abs(F_res_b).max() / scale)
    return dict(ok=bool(r <= 0.01), drag_on=False, F_body_sim=F_res_b.tolist(), residual_over_drag_ref=r, drag_ref_body=F_ref_b.tolist())


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def run_one(sim, engine, variant, vehicle_id="cf21b_idsia_v0", drag=False):
    v = load_vehicle(vehicle_id, variant, drag=drag)
    ad = make(sim, engine, v)
    try:
        res = dict(sim=sim, engine=engine, variant=variant, plant_mode=v.plant_mode, profile_sha256=v.profile_sha256, phys_mods=list(ad.phys_mods))
        for name, fn in (("K1_readback", lambda: k1_readback(sim, ad, v)), ("K2_reset", lambda: k2_reset(ad, v)),
                         ("K3_hover", lambda: k3_hover(ad, v)), ("K4_wrench", lambda: k4_wrench(ad, v)),
                         ("K5_timing", lambda: k5_timing(ad, v)), ("K6_clip", lambda: k6_clip(ad, v)), ("K7_drag", lambda: k7_drag(ad, v))):
            try:
                res[name] = _jsonable(fn())
            except Exception as e:  # một kiểm lỗi không chặn các kiểm khác
                res[name] = dict(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=3))
        res["ok"] = all(res[k]["ok"] for k in res if k.startswith("K"))
        return res
    finally:
        ad.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", default="pyb,mj,cf")
    ap.add_argument("--vehicle", default="cf21b_idsia_v0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--drag", choices=["off", "on", "both"], default="off", help="plant không drag / có drag hiệu dụng / cả hai")
    a = ap.parse_args(argv)
    sims = [x for x in a.sims.split(",") if x]
    drags = {"off": [False], "on": [True], "both": [False, True]}[a.drag]
    expected = [(sim, eng, var, dg) for sim in sims for eng in ENGINES[sim] for var in VARIANTS for dg in drags]
    out = dict(meta=dict(python=sys.version.split()[0], platform=platform.platform(), time=time.strftime("%Y-%m-%dT%H:%M:%S"), sims=sims,
                         n_expected=len(expected)), runs=[], skipped=[])
    for sim, eng, var, dg in expected:
        try:
            r = run_one(sim, eng, var, a.vehicle, drag=dg)
        except ImportError as e:
            out["skipped"].append(dict(sim=sim, engine=eng, variant=var, drag=dg, reason=f"ImportError: {e}"))
            print(f"{sim:3s} {eng:16s} {var:14s} drag={'on ' if dg else 'off'} SKIP  {e}", flush=True)
            continue
        except Exception as e:
            r = dict(sim=sim, engine=eng, variant=var, ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=5))
        r["drag"] = dg
        out["runs"].append(r)
        ks = " ".join(f"{k[:2]}={'✓' if r[k]['ok'] else '✗'}" for k in r if k.startswith("K"))
        print(f"{sim:3s} {eng:16s} {var:14s} drag={'on ' if dg else 'off'} {'PASS' if r['ok'] else 'FAIL'}  {ks}  {r.get('error', '')}", flush=True)
    done = {(r["sim"], r["engine"], r["variant"], r["drag"]) for r in out["runs"]}
    out["n_pass"] = sum(bool(r["ok"]) for r in out["runs"])
    out["missing"] = [list(x) for x in expected if x not in done]
    # Cổng: ĐỦ mọi tổ hợp yêu cầu, không skip, tất cả đạt
    out["all_ok"] = bool(expected) and not out["skipped"] and not out["missing"] and out["n_pass"] == len(expected)
    print(f"GATE: {'PASS' if out['all_ok'] else 'FAIL'}  {out['n_pass']}/{len(expected)} đạt, skip {len(out['skipped'])}", flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    return out


if __name__ == "__main__":
    sys.exit(0 if main()["all_ok"] else 1)
