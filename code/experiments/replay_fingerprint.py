"""Replay / fingerprint (sau I0): đưa RPM ĐO của chuyến bay thật vào plant xe B của từng simulator, chạy hở vòng, so với dữ liệu.

Chỉ dùng split fit và val. Test (melon) bị CHẶN ở bước nạp: file test không được mở (kiểm theo tên qua split_of trước khi đọc).

Ba phần:
1. Một bước (10 ms): reset sim về trạng thái đo tại k, giữ RPM[k] 5 bước điều khiển → gia tốc, ω̇ của sim.
   So với đạo hàm đo (Savitzky–Golay, lấy trung bình hai đầu khoảng [k, k+1]).
   Kèm mô hình giải tích của hồ sơ (kF·ΣΩ², mixing, J⁻¹(τ − ω×Jω)) → độ lệch sim − giải tích = phần riêng của simulator.
2. Fingerprint theo cơ chế (hệ số ước lượng trên FIT, kiểm trên VAL):
   - lực đẩy   : f_z đo = s_T · f_z dự đoán (thang lực đẩy hiệu dụng).
   - drag      : f_x, f_y đo (hệ thân) theo v thân → c (plant đang tắt drag, nên c đo được = phần thiếu).
   - quay      : ω̇ đo theo ω̇ dự đoán từng trục → hệ số khuếch đại, R², trễ tốt nhất (quét trễ RPM trên mô hình giải tích,
                 hợp lệ vì sim ≡ giải tích ở bước một, được đo ở phần 1).
   - quán tính rotor (yaw): phần dư ω̇_z theo Σ s_i·Ω̇_i → hệ số (so với J_r/J_z của KB).
3. Rollout h = 50 mẫu (0,5 s), hai chế độ:
   - open       : hở vòng hoàn toàn (vị trí + góc tự tích phân).
   - att_forced : mỗi mẫu đặt lại góc và ω bằng giá trị đo, giữ vị trí/vận tốc của sim → chỉ còn cơ chế tịnh tiến.
   Tham chiếu numpy trên CÙNG cửa sổ: naive, P0 (ω giữ nguyên, không drag, như KB), att_forced giải tích không drag và có drag (c fit ở FIT).
   Mỗi phép đo báo hai tập cửa sổ: tất cả, và chỉ cửa sổ có mask velocity hợp lệ trên toàn cửa sổ.

Chạy: python -m experiments.replay_fingerprint --traces <thư mục npz v5> --sims pyb --out <thư mục>
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot

from xsim_core.conventions import MIXING, State
from xsim_core.trace import Trace, valid_windows
from xsim_core.vehicle import load_vehicle
from xsim_data.idsia import split_of

DT = 0.01
ALLOWED_SPLITS = ("fit", "val")
EXPECTED_COUNTS = {"fit": 9, "val": 3}  # split v5-2026-11-25
RPM2RAD = 2 * np.pi / 60
ENGINES = dict(pyb=("PYB", "DYN"), mj=("MJC", "DYN"), cf=("first_principles",))
VARIANTS = ("nominal_idsia", "sens_cf21b")
BASE_GROUPS = ("mocap", "motor", "airborne")
LAGS = tuple(range(-8, 9))  # ±80 ms; điểm tốt nhất nằm ở mép → gắn cờ, không báo như trễ thật
SG = dict(window_length=9, polyorder=2)
FIG_FLIGHTS = ("chirp_20251017_run4", "random_20251017_run4")  # hai chuyến VAL để vẽ
# Ngưỡng gắn cờ cơ chế (đặt TRƯỚC khi có kết quả MuJoCo/Crazyflow; áp như nhau cho mọi sim)
FLAG = dict(thrust_scale_tol=0.02, drag_rollout_gain_rel=0.10, rot_gain_band=(0.8, 1.25), rotor_inertia_r2_gain=0.10)


# ------------------------------------------------------------------ dữ liệu
def load_traces(trace_dir):
    out, blocked = {}, []
    for f in sorted(Path(trace_dir).glob("*.npz")):
        sp = split_of(f.stem)
        if sp not in ALLOWED_SPLITS:
            blocked.append(dict(flight=f.stem, split=sp)); continue  # không mở file
        tr = Trace.load(f)
        assert tr.meta["split"] == sp, (f.stem, tr.meta["split"], sp)
        assert abs(tr.dt - DT) < 1e-6, (f.stem, tr.dt)
        out[f.stem] = tr
    return out, blocked


FILTER_HALF = 6  # nửa bề rộng lớn nhất của mọi toán tử quanh khoảng [k, k+1] (SG 9 → ±4, sai phân bậc hai vị trí k−1..k+2, làm mượt S ±4) + dự phòng


def smooth(x):
    """Toán tử làm mượt S (SG bậc 2, 9 mẫu, deriv 0) — áp GIỐNG HỆT cho đo và dự đoán khi so có lọc."""
    return savgol_filter(x, axis=0, **SG)


def derived(tr):
    """Đại lượng đo trên KHOẢNG [k, k+1] (cùng khoảng mà sim tích phân một bước), độ dài n − 1.
    Chính (v2): sai phân thô, không lọc — nhiễu chỉ ở biến phụ thuộc nên không làm lệch hệ số khuếch đại.
      a_fd = (v[k+1] − v[k])/dt,  wd_fd = (ω[k+1] − ω[k])/dt
      pos: v_pos = (p[k+1] − p[k])/dt; a_pos = ((p[k+2] − p[k+1]) − (p[k] − p[k−1]))/(2 dt²) (tâm k + ½) — độc lập với cột vận tốc log.
    Tham khảo (v1): a_sg, wd_sg = trung bình hai đầu của đạo hàm SG (bộ lọc chỉ ở phía đo).
    Ω̇ (hồi quy quán tính rotor) dùng đạo hàm SG của RPM: là biến hồi quy, làm mượt để giảm nhiễu biến độc lập.
    ok[k]: mọi mẫu trong [k − FILTER_HALF, k + 1 + FILTER_HALF] thuộc mask và hữu hạn (không chỉ hai đầu khoảng)."""
    d = tr.data; n = tr.n
    half = lambda x: 0.5 * (x[:-1] + x[1:])
    p = d["pos"]
    a_fd = np.diff(d["vel"], axis=0) / DT
    wd_fd = np.diff(d["omega_b"], axis=0) / DT
    v_pos = np.diff(p, axis=0) / DT
    a_pos = np.full((n - 1, 3), np.nan)
    a_pos[1:-1] = ((p[3:] - p[2:-1]) - (p[1:-2] - p[:-3])) / (2 * DT ** 2)
    a_sg = half(savgol_filter(d["vel"], deriv=1, delta=DT, axis=0, **SG))
    wd_sg = half(savgol_filter(d["omega_b"], deriv=1, delta=DT, axis=0, **SG))
    W = d["rotor_rpm"] * RPM2RAD
    Wd = half(savgol_filter(W, deriv=1, delta=DT, axis=0, **SG))
    good = tr.valid(*BASE_GROUPS).copy()
    for k in ("pos", "quat", "vel", "omega_b", "rotor_rpm"):
        good &= np.isfinite(np.asarray(d[k], float)).reshape(n, -1).all(1)
    bad = np.convolve((~good).astype(int), np.ones(2 * FILTER_HALF + 2, int), mode="full")[FILTER_HALF:FILTER_HALF + n - 1] > 0
    ok = ~bad
    ok[:FILTER_HALF + 1] = False; ok[-(FILTER_HALF + 1):] = False
    vel_ok = tr.mask["velocity"][:-1] & tr.mask["velocity"][1:]
    D = dict(a=a_fd, wd=wd_fd, a_pos=a_pos, v_pos=v_pos, a_sg=a_sg, wd_sg=wd_sg, Wd=Wd, ok=ok, vel_ok=vel_ok)
    ks = np.flatnonzero(ok)
    for k in ("a", "wd", "a_pos", "v_pos", "a_sg", "wd_sg", "Wd"):
        assert np.isfinite(D[k][ks]).all(), f"{tr.meta.get('flight')}: {k} không hữu hạn ở mẫu được nhận là hợp lệ"
    return D


# ------------------------------------------------------------------ mô hình giải tích của hồ sơ
def analytic_one_step(v, quat, omega, rpm):
    """Gia tốc thế giới và ω̇ thân từ hồ sơ (không drag, không quán tính rotor), vector hóa."""
    f = v.kF_rpm * rpm ** 2
    T = f.sum(1)
    R = Rot.from_quat(quat)
    a = R.apply(np.c_[np.zeros_like(T), np.zeros_like(T), T / v.mass]) - np.array([0, 0, v.g])
    M = np.asarray(MIXING, float)
    tau = np.c_[v.L_xy * f @ M[0], v.L_xy * f @ M[1], (v.kM_rpm * rpm ** 2) @ np.asarray(v.yaw_sign, float)]
    J = np.asarray(v.J_diag, float)
    wd = (tau - np.cross(omega, omega * J)) / J
    return a, wd


def analytic_integrated(v, quat, omega, rpm, n_sub=10, vel=None):
    """Như analytic_one_step nhưng TÍCH PHÂN qua 10 ms với n_sub bước con (1 kHz, Euler bán ẩn: ω rồi góc rồi v);
    khi hồ sơ bật drag (v.drag_c), cộng cùng drag hiệu dụng như plant (cần vel),
    RPM giữ nguyên → (Δv/dt, Δω/dt) cùng định nghĩa với phép đo một bước của sim. Dùng để tách phần riêng của simulator."""
    h = DT / n_sub
    f = v.kF_rpm * rpm ** 2; T = f.sum(1); M = np.asarray(MIXING, float); J = np.asarray(v.J_diag, float)
    tau = np.c_[v.L_xy * f @ M[0], v.L_xy * f @ M[1], (v.kM_rpm * rpm ** 2) @ np.asarray(v.yaw_sign, float)]
    R = Rot.from_quat(quat); w = omega.copy(); dv = np.zeros_like(omega)
    if v.drag_c and vel is None:
        raise ValueError("plant có drag → mô hình giải tích cần vận tốc ban đầu")
    for _ in range(n_sub):
        a = R.apply(np.c_[np.zeros_like(T), np.zeros_like(T), T / v.mass]) - np.array([0, 0, v.g])
        if v.drag_c:  # cùng drag hiệu dụng như plant, tính ở trạng thái đầu bước con
            a = a + R.apply(v.drag_force_body(R.inv().apply(vel + dv))) / v.mass
        dv += a * h
        w = w + h * (tau - np.cross(w, w * J)) / J
        R = R * Rot.from_rotvec(w * h)
    return dv / DT, (w - omega) / DT


def shifted(x, L):
    """x[k + L] với biên lặp giá trị cuối (chỉ dùng trong vùng ok đã chừa ≥ 10 mẫu ở hai đầu)."""
    idx = np.clip(np.arange(len(x)) + L, 0, len(x) - 1)
    return x[idx]


# ------------------------------------------------------------------ simulator
def make(sim, engine, vehicle):
    if sim == "pyb":
        from adapters.pyb import PybAdapter
        return PybAdapter(engine=engine, vehicle=vehicle)
    if sim == "mj":
        from adapters.mj import MjAdapter
        return MjAdapter(engine=engine, vehicle=vehicle)
    from adapters.cf import CfAdapter
    return CfAdapter(engine=engine, vehicle=vehicle)


def sim_one_step(ad, tr, ks):
    d = tr.data; n_sub = ad.ctrl_freq // 100
    a = np.full((len(ks), 3), np.nan); wd = np.full((len(ks), 3), np.nan)
    for i, k in enumerate(ks):
        s0 = ad.reset(State(d["pos"][k], d["quat"][k], d["vel"][k], d["omega_b"][k], d["rotor_rpm"][k].copy()))
        s1 = ad.step_rotor_n(d["rotor_rpm"][k], n_sub)
        a[i] = (s1.vel - s0.vel) / DT; wd[i] = (s1.omega_b - s0.omega_b) / DT
    return a, wd


def sim_rollout(ad, tr, starts, H, mode):
    d = tr.data; n_sub = ad.ctrl_freq // 100
    pos = np.zeros((len(starts), 3)); quat = np.zeros((len(starts), 4))
    for i, k in enumerate(starts):
        s = ad.reset(State(d["pos"][k], d["quat"][k], d["vel"][k], d["omega_b"][k], d["rotor_rpm"][k].copy()))
        for j in range(H):
            if mode == "att_forced" and j > 0:
                s = ad.reset(State(s.pos, d["quat"][k + j], s.vel, d["omega_b"][k + j], d["rotor_rpm"][k + j].copy()))
            s = ad.step_rotor_n(d["rotor_rpm"][k + j], n_sub)
        pos[i], quat[i] = s.pos, s.quat
    return pos, quat


def ref_rollouts(v, tr, starts, H, c_xy):
    """Tham chiếu numpy (Euler 10 ms như KB): naive, P0 (ω giữ nguyên), att_forced không drag / có drag."""
    d = tr.data; s = np.asarray(starts)
    out = {}
    out["naive"] = (d["pos"][s].copy(), d["quat"][s].copy())
    for name, forced, c in (("P0_omega_const", False, (0, 0)), ("att_forced_nodrag", True, (0, 0)), ("att_forced_drag", True, c_xy)):
        pos = d["pos"][s].copy(); vel = d["vel"][s].copy(); R = Rot.from_quat(d["quat"][s]); w = d["omega_b"][s].copy()
        for j in range(H):
            if forced:
                R = Rot.from_quat(d["quat"][s + j])
            T = v.kF_rpm * (d["rotor_rpm"][s + j] ** 2).sum(1) / v.mass
            vB = R.inv().apply(vel)
            acc = R.apply(np.c_[-c[0] * vB[:, 0], -c[1] * vB[:, 1], T]) - np.array([0, 0, v.g])
            pos = pos + vel * DT + 0.5 * acc * DT ** 2; vel = vel + acc * DT
            if not forced:
                R = R * Rot.from_rotvec(w * DT)
        if forced:
            R = Rot.from_quat(d["quat"][s + H])  # góc đã ép theo đo → sai số góc không có nghĩa
        out[name] = (pos, R.as_quat())
    return out


def errs(tr, starts, H, pos, quat):
    d = tr.data; s = np.asarray(starts)
    ep = np.linalg.norm(pos - d["pos"][s + H], axis=1)
    er = np.degrees((Rot.from_quat(d["quat"][s + H]).inv() * Rot.from_quat(quat)).magnitude())
    return ep, er


# ------------------------------------------------------------------ fingerprint
def ls(X, y):
    X = np.atleast_2d(np.asarray(X, float)); X = X.T if X.shape[0] != len(y) else X
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def body_specific_force(quat, a_world, g):
    return Rot.from_quat(quat).inv().apply(a_world + np.array([0, 0, g]))


def fingerprint(v, S_fit, S_val):
    """S_*: dict mảng gộp (đã lọc ok) gồm quat, omega, rpm(lag dict), a_meas, wd_meas, a_sim, wd_sim, vb, vb_pos, vel_ok, Wd."""
    out = {}
    # ---- lực đẩy (thân z)
    fz = lambda S, a: body_specific_force(S["quat"], a, v.g)[:, 2]
    fz_m, fz_p = fz(S_fit, S_fit["a_meas"]), fz(S_fit, S_fit["a_sim"])
    sT = float(ls(fz_p, fz_m)[0])
    out["thrust"] = dict(scale_fit=sT, r2_fit_scale1=r2(fz_m, fz_p), r2_fit_scaled=r2(fz_m, sT * fz_p),
                         r2_val_scale1=r2(fz(S_val, S_val["a_meas"]), fz(S_val, S_val["a_sim"])),
                         r2_val_scaled=r2(fz(S_val, S_val["a_meas"]), sT * fz(S_val, S_val["a_sim"])),
                         kF_eff_rads=float(sT * v.kF_rpm / RPM2RAD ** 2), note="kF hiệu dụng = s_T · kF hồ sơ (3,72e-8); KB fit 9 chuyến: 3,744e-8",
                         v1_sg_target=dict(scale_fit=float(ls(fz_p, fz(S_fit, S_fit["a_meas_sg"]))[0]),
                                           r2_val_scale1=r2(fz(S_val, S_val["a_meas_sg"]), fz(S_val, S_val["a_sim"]))))
    # ---- drag (thân x, y): phần dư f = đo − sim (sim không drag) theo v thân
    for vsrc in ("vel_masked", "vel_unmasked", "pos_only"):
        res = {}
        for j, ax in enumerate("xy"):
            def xy(S):
                a_m = S["a_pos"] if vsrc == "pos_only" else S["a_meas"]  # pos_only: CẢ gia tốc lẫn vận tốc suy từ vị trí
                fm = body_specific_force(S["quat"], a_m, v.g)[:, j]; fp = body_specific_force(S["quat"], S["a_sim"], v.g)[:, j]
                vb = S["vb_pos"][:, j] if vsrc == "pos_only" else S["vb"][:, j]
                m = S["vel_ok"] if vsrc == "vel_masked" else np.ones(len(fm), bool)
                return (fm - fp)[m], vb[m]
            r_f, x_f = xy(S_fit); r_v, x_v = xy(S_val)
            b = ls(np.c_[x_f, np.ones_like(x_f)], r_f)
            res[ax] = dict(c_fit=float(-b[0]), bias=float(b[1]), r2_resid_fit=r2(r_f, b[0] * x_f + b[1]), r2_resid_val=r2(r_v, b[0] * x_v + b[1]),
                           n_fit=int(len(x_f)), n_val=int(len(x_v)))
        out[f"drag_{vsrc}"] = res
    # ---- quay: ω̇ đo theo ω̇ sim từng trục
    rot = {}
    for j, ax in enumerate("xyz"):
        y_f, p_f = S_fit["wd_meas"][:, j], S_fit["wd_sim"][:, j]; y_v, p_v = S_val["wd_meas"][:, j], S_val["wd_sim"][:, j]
        g = float(ls(p_f, y_f)[0])
        lag_r2 = {L: r2(S_fit["wd_meas"][:, j], S_fit["wd_an_lag"][L][:, j] * float(ls(S_fit["wd_an_lag"][L][:, j], S_fit["wd_meas"][:, j])[0])) for L in LAGS}
        Lb = max(lag_r2, key=lag_r2.get)
        gL = float(ls(S_fit["wd_an_lag"][Lb][:, j], y_f)[0])
        rot[ax] = dict(gain_fit=g, r2_fit_gain1=r2(y_f, p_f), r2_val_gain1=r2(y_v, p_v), r2_val_gain_fit=r2(y_v, g * p_v), corr_val=float(np.corrcoef(y_v, p_v)[0, 1]),
                       best_lag_samples=int(Lb), best_lag_ms=int(10 * Lb), best_lag_at_edge=bool(Lb in (min(LAGS), max(LAGS))),
                       r2_fit_by_lag={int(k): float(x) for k, x in lag_r2.items()},
                       gain_fit_at_best_lag=gL, r2_val_at_best_lag=r2(y_v, gL * S_val["wd_an_lag"][Lb][:, j]))
    # yaw: trễ ước lượng KHI CÓ số hạng quán tính rotor (ω̇_z = a·ω̇_z,kM(L) + b·Σ s·Ω̇(L) + c), cùng trễ L cho cả hai
    ys = np.asarray(v.yaw_sign, float); jl = {}
    for L in LAGS:
        Xf = np.c_[S_fit["wd_an_lag"][L][:, 2], S_fit["Wd_lag"][L] @ ys, np.ones(len(S_fit["Wd"]))]
        b = ls(Xf, S_fit["wd_meas"][:, 2])
        Xv = np.c_[S_val["wd_an_lag"][L][:, 2], S_val["Wd_lag"][L] @ ys, np.ones(len(S_val["Wd"]))]
        jl[L] = dict(r2_fit=r2(S_fit["wd_meas"][:, 2], Xf @ b), r2_val=r2(S_val["wd_meas"][:, 2], Xv @ b), gain_kM=float(b[0]), coef_rotor=float(b[1]))
    Lb = max(jl, key=lambda L: jl[L]["r2_fit"])
    rot["z_with_rotor_inertia"] = dict(best_lag_samples=int(Lb), best_lag_ms=int(10 * Lb), best_lag_at_edge=bool(Lb in (min(LAGS), max(LAGS))), **jl[Lb],
                                       by_lag={int(L): x for L, x in jl.items()})
    out["rotation"] = rot
    # chẩn đoán: hệ số khuếch đại và R² val theo cách xử lý (mỗi khóa dùng cùng toán tử cho đo và dự đoán, trừ v1_mismatch)
    dg = {}
    for key in S_fit["wd_diag"]:
        dg[key] = {}
        for j, ax in enumerate("xyz"):
            pf, yf = S_fit["wd_diag"][key][0][:, j], S_fit["wd_diag"][key][1][:, j]; pv, yv = S_val["wd_diag"][key][0][:, j], S_val["wd_diag"][key][1][:, j]
            g = float(ls(pf, yf)[0])
            dg[key][ax] = dict(gain_fit=g, r2_val_gain1=r2(yv, pv), r2_val_gain_fit=r2(yv, g * pv), std_ratio_pred_over_meas_val=float(pv.std() / yv.std()))
    out["rotation_diagnostics"] = dg
    # ---- quán tính rotor (yaw): phần dư ω̇_z theo Σ s_i Ω̇_i
    ys = np.asarray(v.yaw_sign, float)
    Xf = S_fit["Wd"] @ ys; Xv = S_val["Wd"] @ ys
    rf = S_fit["wd_meas"][:, 2] - S_fit["wd_sim"][:, 2]; rv = S_val["wd_meas"][:, 2] - S_val["wd_sim"][:, 2]
    b = ls(np.c_[Xf, np.ones_like(Xf)], rf)
    out["rotor_inertia_yaw"] = dict(coef_fit=float(b[0]), bias=float(b[1]), r2_resid_fit=r2(rf, b[0] * Xf + b[1]), r2_resid_val=r2(rv, b[0] * Xv + b[1]),
                                    r2_val_before=r2(S_val["wd_meas"][:, 2], S_val["wd_sim"][:, 2]),
                                    r2_val_after=r2(S_val["wd_meas"][:, 2], S_val["wd_sim"][:, 2] + b[0] * Xv + b[1]),
                                    note="coef ≈ −J_r/J_z nếu phần dư là phản lực tăng tốc rotor (dấu theo yaw_sign); KB: |J_r/J_z| ≈ 1,1e-3 (hiệu dụng, chưa xác nhận)")
    return out


def data_diagnostics(traces):
    """Chẩn đoán không phụ thuộc simulator cho độ lệch roll/pitch: ω̇ đo từ omega_b so với ω̇ đo từ quaternion mocap,
    độ lệch chuẩn ω̇ dự đoán (vật cứng + RPM đo, cả hai bộ J/kM) so với đo, phổ (>10 Hz)."""
    from scipy.signal import welch
    half = lambda x: 0.5 * (x[:-1] + x[1:])
    out = {}
    for var in VARIANTS:
        v = load_vehicle(variant=var)
        acc = {"fit": [], "val": []}; hf = []
        for name, tr in traces.items():
            d = tr.data; D = derived(tr); ks = np.flatnonzero(D["ok"])
            R = Rot.from_quat(d["quat"]); wq = (R[:-1].inv() * R[1:]).as_rotvec() / DT; wq = np.vstack([wq, wq[-1:]])
            wdq = np.diff(wq, axis=0) / DT  # ω từ quaternion, sai phân thô (cùng định nghĩa với D["wd"])
            wd = analytic_one_step(v, d["quat"], d["omega_b"], d["rotor_rpm"])[1]
            acc[tr.meta["split"]].append((smooth(D["wd"])[ks], smooth(wdq)[ks], smooth(half(wd))[ks]))  # cùng toán tử S cả ba
            for j in range(2):
                fp, Pp = welch(wd[:, j], fs=100, nperseg=512); fm, Pm = welch(D["wd"][:, j], fs=100, nperseg=512)
                hf.append(dict(flight=name, axis="xy"[j], pred_frac_gt10Hz=float(Pp[fp > 10].sum() / Pp.sum()), meas_frac_gt10Hz=float(Pm[fm > 10].sum() / Pm.sum())))
        res = {}
        for sp, L in acc.items():
            m = np.concatenate([x[0] for x in L]); q = np.concatenate([x[1] for x in L]); p_ = np.concatenate([x[2] for x in L])
            res[sp] = dict(std_meas_omega_b=m.std(0).tolist(), std_meas_from_quat=q.std(0).tolist(), std_pred=p_.std(0).tolist(),
                           std_ratio_pred_over_meas=(p_.std(0) / m.std(0)).tolist(),
                           gain_meas_on_pred=[float(ls(p_[:, j], m[:, j])[0]) for j in range(3)],
                           gain_quatmeas_on_pred=[float(ls(p_[:, j], q[:, j])[0]) for j in range(3)],
                           corr_meas_pred=[float(np.corrcoef(m[:, j], p_[:, j])[0, 1]) for j in range(3)])
        # thông cao: trừ trung bình trượt (101 mẫu ≈ 1 s; 51 ≈ 0,5 s) ở cả đo và dự đoán → tách mất cân bằng chậm khỏi phần động
        from scipy.ndimage import uniform_filter1d
        hp = {}
        for win in (101, 51):
            Z = {"fit": [], "val": []}
            for name, tr in traces.items():
                d = tr.data; D = derived(tr); ks = np.flatnonzero(D["ok"])
                wd = half(analytic_one_step(v, d["quat"], d["omega_b"], d["rotor_rpm"])[1]); wm = D["wd"]  # sai phân thô hai phía, rồi cùng toán tử thông cao
                Z[tr.meta["split"]].append(((wd - uniform_filter1d(wd, win, axis=0, mode="nearest"))[ks], (wm - uniform_filter1d(wm, win, axis=0, mode="nearest"))[ks]))
            pf = np.concatenate([z[0] for z in Z["fit"]]); mf = np.concatenate([z[1] for z in Z["fit"]])
            pv = np.concatenate([z[0] for z in Z["val"]]); mv = np.concatenate([z[1] for z in Z["val"]])
            g = [float(ls(pf[:, j], mf[:, j])[0]) for j in range(3)]
            hp[f"highpass_{win}"] = dict(gain_fit=g, r2_val_gain1=[r2(mv[:, j], pv[:, j]) for j in range(3)], r2_val_gain_fit=[r2(mv[:, j], g[j] * pv[:, j]) for j in range(3)],
                                        std_ratio_val=(pv.std(0) / mv.std(0)).tolist())
        res["highpass"] = hp
        H = pd.DataFrame(hf)
        res["spectrum_frac_gt10Hz_median"] = dict(pred=float(H.pred_frac_gt10Hz.median()), meas=float(H.meas_frac_gt10Hz.median()))
        out[var] = res
    return out


def consistency_checks(cfgs, ROLL, kb):
    """Kiểm tự nhất quán của bộ replay (không phải kết luận về sim):
    C1 sim ≡ mô hình giải tích tích phân 1 kHz ở bước một (p99 |Δ| ≤ 2 % lực riêng |a+g|; ω̇ ≤ 2 % thang |ω̇|);
    C2 rollout att_forced của sim ≈ tham chiếu numpy không drag (|lệch| ≤ 10 %, MAE val, cửa sổ all);
    C3 thang lực đẩy s_T·kF ≈ kF KB (≤ 1 %); C4 drag c (FIT, vel_masked) trong ±1 CV của KB."""
    rows = []
    for c in cfgs:
        key = f"{c['sim']}/{c['engine']}/{c['variant']}"
        PF = pd.DataFrame(c["per_flight"])
        # thang gia tốc = lực riêng |a + g| (sai lệch sinh ra khi vector lực đẩy quay); |a| tịnh (≈ 1,9 m/s²) chỉ ghi để tham khảo
        c1a = float((PF.sim_vs_analytic_acc_p99 / PF.specific_force_scale).max()); c1w = float((PF.sim_vs_analytic_wd_p99 / PF.wd_scale).max())
        c1a_abs = float(PF.sim_vs_analytic_acc_p99.max()); c1a_net = float((PF.sim_vs_analytic_acc_p99 / PF.acc_scale).max())
        R = ROLL[(ROLL.sim == c["sim"]) & (ROLL.engine == c["engine"]) & (ROLL.variant == c["variant"]) & (ROLL.split == "val") & (ROLL.windows == "all")]
        wm = lambda m: float(np.average(R[R.model == m].mae_pos_m, weights=R[R.model == m].n))
        ref = "att_forced_drag" if c.get("drag") else "att_forced_nodrag"  # plant có drag → so với tham chiếu numpy CÓ drag (cùng c khóa)
        c2 = abs(wm("sim_att_forced") / wm(ref) - 1)
        fp = c["fingerprint"]
        kF_eff = fp["thrust"]["kF_eff_rads"]; c3 = abs(kF_eff / kb["kF"] - 1)
        if c.get("drag"):  # plant đã có drag: phần dư drag phải ≈ 0 (|c dư| ≤ 10 % c khóa)
            c4 = {ax: abs(fp["drag_vel_masked"][ax]["c_fit"]) <= 0.10 * kb["c"][ax] for ax in "xy"}
        else:
            c4 = {ax: abs(fp["drag_vel_masked"][ax]["c_fit"] - kb["c"][ax]) <= kb["c_cv"][ax] * kb["c"][ax] for ax in "xy"}
        rows.append(dict(config=key, C1_acc_p99_abs_ms2=c1a_abs, C1_acc_p99_rel_net_acc=c1a_net, C1_acc_p99_rel=c1a, C1_wd_p99_rel=c1w, C1_ok=c1a <= 0.02 and c1w <= 0.02, C2_attforced_rel=c2, C2_ref=ref, C2_ok=c2 <= 0.10,
                         C3_kF_eff=kF_eff, C3_rel=c3, C3_ok=c3 <= 0.01, C4_c_x=fp["drag_vel_masked"]["x"]["c_fit"], C4_c_y=fp["drag_vel_masked"]["y"]["c_fit"],
                         C4_ok=all(c4.values())))
    return pd.DataFrame(rows)


def drag_reference(traces, g=9.81):
    """Drag tham chiếu KHÓA, không phụ thuộc simulator hay thứ tự chạy: chỉ từ dữ liệu FIT.
    Lực riêng đo hệ thân (sai phân vận tốc trên [k, k+1]) theo trục x, y; mô hình lực đẩy thuần (thân z) dự đoán 0 ở hai trục này,
    nên hồi quy f_x,y = −c·v_thân + b trên mẫu có mask velocity. Kiểm trên VAL (R²)."""
    rows = {"fit": [], "val": []}
    for name, tr in traces.items():
        D = derived(tr); d = tr.data; ks = np.flatnonzero(D["ok"] & D["vel_ok"])
        R = Rot.from_quat(d["quat"][ks])
        f = R.inv().apply(D["a"][ks] + np.array([0, 0, g])); vb = R.inv().apply(0.5 * (d["vel"][ks] + d["vel"][ks + 1]))
        rows[tr.meta["split"]].append((f, vb))
    out = {}
    for j, ax in enumerate("xy"):
        ff = np.concatenate([r[0][:, j] for r in rows["fit"]]); vf = np.concatenate([r[1][:, j] for r in rows["fit"]])
        fv = np.concatenate([r[0][:, j] for r in rows["val"]]); vv = np.concatenate([r[1][:, j] for r in rows["val"]])
        b = ls(np.c_[vf, np.ones_like(vf)], ff)
        out[ax] = dict(c=float(-b[0]), bias=float(b[1]), r2_val=r2(fv, b[0] * vv + b[1]), n_fit=int(len(ff)), n_val=int(len(fv)))
    out["source"] = "chỉ dữ liệu FIT (mask velocity), sai phân vận tốc; không dùng simulator"
    return out


def mechanism_flags(cfgs, ROLL):
    """Cơ chế cần xử lý theo ngưỡng FLAG (đặt trước). Số liệu: FIT để ước lượng, VAL để quyết định."""
    rows = []
    for c in cfgs:
        fp = c["fingerprint"]; key = dict(sim=c["sim"], engine=c["engine"], variant=c["variant"])
        R = ROLL[(ROLL.sim == c["sim"]) & (ROLL.engine == c["engine"]) & (ROLL.variant == c["variant"]) & (ROLL.split == "val") & (ROLL.windows == "all")]
        wm = lambda m: float(np.average(R[R.model == m].mae_pos_m, weights=R[R.model == m].n))
        sT = fp["thrust"]["scale_fit"]
        rows.append(dict(key, mechanism="lực đẩy (kF)", value=sT, rule=f"|s_T − 1| > {FLAG['thrust_scale_tol']}", flagged=abs(sT - 1) > FLAG["thrust_scale_tol"]))
        g = 1 - wm("att_forced_drag") / wm("att_forced_nodrag")
        rows.append(dict(key, mechanism="drag (tắt trong plant)", value=g, rule=f"thêm drag giảm MAE att_forced val > {FLAG['drag_rollout_gain_rel']:.0%}",
                         flagged=g > FLAG["drag_rollout_gain_rel"], note=f"c_fit x {fp['drag_vel_masked']['x']['c_fit']:.3f}, y {fp['drag_vel_masked']['y']['c_fit']:.3f}"))
        lo, hi = FLAG["rot_gain_band"]
        for ax in "xyz":
            x = fp["rotation"][ax]
            rows.append(dict(key, mechanism=f"mô-men quay trục {ax}", value=x["gain_fit"], rule=f"gain ∉ [{lo}, {hi}] hoặc R² val (gain 1) < 0",
                             flagged=not (lo <= x["gain_fit"] <= hi) or x["r2_val_gain1"] < 0, note=f"R² val gain1 {x['r2_val_gain1']:.2f}"))
        x = fp["rotor_inertia_yaw"]; dg = x["r2_val_after"] - x["r2_val_before"]
        rows.append(dict(key, mechanism="quán tính rotor (yaw, = 0 trong plant)", value=x["coef_fit"], rule=f"tăng R² ω̇_z val > {FLAG['rotor_inertia_r2_gain']}",
                         flagged=dg > FLAG["rotor_inertia_r2_gain"], note=f"R² {x['r2_val_before']:.2f} → {x['r2_val_after']:.2f}"))
        zl = fp["rotation"]["z_with_rotor_inertia"]
        lags = {ax: fp["rotation"][ax]["best_lag_ms"] for ax in "xy"} | {"z (có rotor)": zl["best_lag_ms"]}
        edge = any(fp["rotation"][ax]["best_lag_at_edge"] for ax in "xy") or zl["best_lag_at_edge"]
        rows.append(dict(key, mechanism="trễ RPM → ω̇", value=max(abs(v_) for v_ in lags.values()), rule="|trễ| ≥ 20 ms ở trục nào, hoặc tối ưu ở mép",
                         flagged=max(abs(v_) for v_ in lags.values()) >= 20 or edge, note=json.dumps(lags, ensure_ascii=False)))
    return pd.DataFrame(rows)


def make_figures(OUT, cfgs, ROLL):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = cfgs[0]
    for fl, dd in c["series"].items():
        fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        sl = slice(1000, 1600)
        t = dd["t"][sl]
        ax[0].plot(t, smooth(dd["f_meas"])[sl, 2], lw=.8, label="đo (sai phân, làm mượt S)"); ax[0].plot(t, smooth(dd["f_sim"])[sl, 2], lw=.8, label="sim (cùng S)"); ax[0].set_ylabel("f_z thân (m/s²)")
        ax[1].plot(t, smooth(dd["f_meas"] - dd["f_sim"])[sl, 0], lw=.8, label="phần dư f_x (đo − sim), làm mượt S"); cx = c["fingerprint"]["drag_vel_masked"]["x"]["c_fit"]; ax[1].plot(t, -cx * dd["vb"][sl, 0], lw=.8, label=f"−c_x·v_x thân (c_x fit = {cx:.3f})")
        ax[1].set_ylabel("m/s²")
        ax[2].plot(t, dd["wd_meas_S"][sl, 0], lw=.8, label="đo (sai phân, làm mượt S)"); ax[2].plot(t, dd["wd_pred_S"][sl, 0], lw=.8, alpha=.7, label="dự đoán (cùng S)")
        ax[2].set_ylabel("ω̇_x (rad/s²)")
        ax[3].plot(t, dd["wd_meas_S"][sl, 2], lw=.8, label="đo (sai phân, làm mượt S)"); ax[3].plot(t, dd["wd_pred_S"][sl, 2], lw=.8, label="dự đoán (cùng S)")
        ax[3].set_ylabel("ω̇_z (rad/s²)")
        for a_ in ax: a_.legend(fontsize=7, loc="upper right"); a_.grid(alpha=.3)
        ax[-1].set_xlabel("t (s)")
        fig.suptitle(f"Một bước 10 ms, {fl} (VAL) · {c['sim']}/{c['engine']}/{c['variant']}")
        fig.tight_layout(); fig.savefig(OUT / f"fig_one_step_{fl}.png", dpi=130); plt.close(fig)
    R = ROLL[(ROLL.split == "val") & (ROLL.windows == "all")]
    agg = R.groupby(["sim", "engine", "variant", "model"]).apply(lambda g: np.average(g.mae_pos_m, weights=g.n), include_groups=False).unstack("model")
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(agg) + 2))
    order = ["naive", "sim_open", "P0_omega_const", "sim_att_forced", "att_forced_nodrag", "att_forced_drag"]
    agg[[o for o in order if o in agg]].plot.barh(ax=ax, width=.85)
    ax.set_xlabel("MAE vị trí ở h = 50 (m), VAL, mọi cửa sổ"); ax.grid(alpha=.3, axis="x"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_rollout_h50_val.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------ chạy một cấu hình
def run_config(sim, engine, variant, traces, H, stride, max_windows=None, drag=False):
    v = load_vehicle(variant=variant, drag=drag)
    ad = make(sim, engine, v)
    t0 = time.time()
    try:
        per_flight, pooled, series = [], {"fit": [], "val": []}, {}
        roll_rows = []
        for name, tr in traces.items():
            sp = tr.meta["split"]; D = derived(tr); d = tr.data
            ks = np.flatnonzero(D["ok"])
            a_sim, wd_sim = sim_one_step(ad, tr, ks)
            a_an, wd_an = analytic_integrated(v, d["quat"][ks], d["omega_b"][ks], d["rotor_rpm"][ks], vel=d["vel"][ks])
            _half = lambda x: 0.5 * (x[:-1] + x[1:])  # dự đoán trung bình khoảng [k, k+1], cùng khoảng với sai phân đo
            wd_an_lag = {L: _half(analytic_one_step(v, d["quat"], d["omega_b"], shifted(d["rotor_rpm"], L))[1])[ks] for L in LAGS}
            Wd_full = np.vstack([D["Wd"], D["Wd"][-1:]])
            Wd_lag = {L: shifted(Wd_full, L)[ks] for L in LAGS}
            R = Rot.from_quat(d["quat"][ks])
            vel_mid = 0.5 * (d["vel"][ks] + d["vel"][ks + 1])  # vận tốc log ở tâm khoảng
            S = dict(quat=d["quat"][ks], a_meas=D["a"][ks], wd_meas=D["wd"][ks], a_meas_sg=D["a_sg"][ks], wd_meas_sg=D["wd_sg"][ks], a_pos=D["a_pos"][ks],
                     a_sim=a_sim, wd_sim=wd_sim, wd_an_lag=wd_an_lag, Wd_lag=Wd_lag, Wd=D["Wd"][ks],
                     vb=R.inv().apply(vel_mid), vb_pos=R.inv().apply(D["v_pos"][ks]), vel_ok=D["vel_ok"][ks])
            # chẩn đoán quay (giải tích trên toàn chuỗi rồi lấy ks; sim ≡ giải tích ở bước một, xem C1). Mỗi khóa = (dự đoán, đo), CÙNG toán tử hai phía:
            #  fd           : dự đoán ω̇ trung bình khoảng (½ hai đầu) | đo sai phân thô
            #  S_both       : S(dự đoán) | S(sai phân đo)  — S là cùng một bộ làm mượt
            #  rpm_sgW+S    : như S_both nhưng RPM làm mượt SG W mẫu trước khi tính dự đoán (kiểm giả thuyết nhiễu RPM)
            #  v1_mismatch  : S(dự đoán) | đạo hàm SG của ω (định nghĩa v1, toán tử KHÁC nhau hai phía; chỉ để đối chiếu)
            half = lambda x: 0.5 * (x[:-1] + x[1:])
            wd_full = half(analytic_one_step(v, d["quat"], d["omega_b"], d["rotor_rpm"])[1])
            wd_fd_full = D["wd"]
            diag = {"fd": (wd_full[ks], wd_fd_full[ks]), "S_both": (smooth(wd_full)[ks], smooth(wd_fd_full)[ks]),
                    "v1_mismatch": (smooth(wd_full)[ks], D["wd_sg"][ks])}
            for wl in (5, 9, 15):
                rs = savgol_filter(d["rotor_rpm"], wl, 2, axis=0)
                wd_s = half(analytic_one_step(v, d["quat"], d["omega_b"], rs)[1])
                diag[f"rpm_sg{wl}+S"] = (smooth(wd_s)[ks], smooth(wd_fd_full)[ks])
            S["wd_diag"] = diag
            pooled[sp].append(S)
            if name in FIG_FLIGHTS:
                series[name] = dict(t=d["t"][ks], f_meas=body_specific_force(d["quat"][ks], D["a"][ks], v.g), f_sim=body_specific_force(d["quat"][ks], a_sim, v.g),
                                    wd_meas=D["wd"][ks], wd_sim=wd_sim, vb=S["vb"], wd_meas_S=smooth(D["wd"])[ks], wd_pred_S=smooth(wd_full)[ks])
            da = np.abs(a_sim - a_an); dw = np.abs(wd_sim - wd_an)
            per_flight.append(dict(flight=name, split=sp, n_one_step=len(ks),
                                   sim_vs_analytic_acc_max=float(da.max()), sim_vs_analytic_acc_p99=float(np.percentile(da, 99)),
                                   sim_vs_analytic_wd_max=float(dw.max()), sim_vs_analytic_wd_p99=float(np.percentile(dw, 99)),
                                   acc_scale=float(np.abs(a_an).mean()), specific_force_scale=float(np.linalg.norm(a_an + np.array([0, 0, v.g]), axis=1).mean()),
                                   wd_scale=float(np.abs(wd_an).mean()),
                                   r2_acc_z=r2(D["a"][ks][:, 2], a_sim[:, 2]), **{f"r2_wd_{ax}": r2(D["wd"][ks][:, j], wd_sim[:, j]) for j, ax in enumerate("xyz")}))
            # rollout
            for wset, groups in (("all", BASE_GROUPS), ("vel_ok", BASE_GROUPS + ("velocity",))):
                st = valid_windows(tr, H + 1, groups=groups, stride=stride)
                st = st[(st >= 10) & (st + H < tr.n - 1)]
                if max_windows:
                    st = st[:max_windows]
                if len(st) == 0:
                    continue
                res = {}
                for mode in ("open", "att_forced"):
                    res[f"sim_{mode}"] = sim_rollout(ad, tr, st, H, mode)
                roll_rows.append(dict(flight=name, split=sp, windows=wset, starts=st, res=res))
        S_fit = _cat(pooled["fit"]); S_val = _cat(pooled["val"])
        fp = fingerprint(v, S_fit, S_val)
        return dict(sim=sim, engine=engine, variant=variant, drag=bool(drag), plant_mode=v.plant_mode, profile_sha256=v.profile_sha256, phys_mods=list(ad.phys_mods),
                    per_flight=per_flight, fingerprint=fp, rollouts=roll_rows, series=series, seconds=time.time() - t0)
    finally:
        ad.close()


def _cat(lst):
    out = {}
    for k in lst[0]:
        if k == "wd_diag":
            out[k] = {L: tuple(np.concatenate([S[k][L][i] for S in lst]) for i in range(2)) for L in lst[0][k]}
        elif k in ("wd_an_lag", "Wd_lag"):
            out[k] = {L: np.concatenate([S[k][L] for S in lst]) for L in lst[0][k]}
        else:
            out[k] = np.concatenate([S[k] for S in lst])
    return out


def rollout_table(cfg, traces, H, c_xy):
    v = load_vehicle(variant=cfg["variant"])
    rows = []
    for rr in cfg["rollouts"]:
        tr = traces[rr["flight"]]; st = rr["starts"]
        models = {**{k: v_ for k, v_ in rr["res"].items()}, **ref_rollouts(v, tr, st, H, c_xy)}
        for mname, (pos, quat) in models.items():
            ep, er = errs(tr, st, H, pos, quat)
            forced = "att_forced" in mname
            rows.append(dict(sim=cfg["sim"], engine=cfg["engine"], variant=cfg["variant"], flight=rr["flight"], split=rr["split"], windows=rr["windows"],
                             model=mname, n=len(st), mae_pos_m=float(ep.mean()), p95_pos_m=float(np.percentile(ep, 95)),
                             mae_rot_deg=float("nan") if forced or mname == "naive" else float(er.mean())))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--sims", default="pyb,mj,cf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=int, default=50)
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--max-windows", type=int, default=0, help="0 = không giới hạn (chỉ để thử nhanh)")
    ap.add_argument("--kb-summary", default=None, help="kb_summary.json của kb_data_idsia v5.1 (tham chiếu kF, drag)")
    ap.add_argument("--drag", action="store_true", help="plant có drag hiệu dụng của hồ sơ (mặc định: tắt, matched mode gốc)")
    a = ap.parse_args(argv)
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    traces, blocked = load_traces(a.traces)
    sims = [s for s in a.sims.split(",") if s]
    expected = [(s, e, v) for s in sims for e in ENGINES[s] for v in VARIANTS]
    meta = dict(python=sys.version.split()[0], platform=platform.platform(), time=time.strftime("%Y-%m-%dT%H:%M:%S"), H=a.H, stride=a.stride,
                max_windows=a.max_windows, flights={k: t.meta["split"] for k, t in traces.items()}, blocked_test_not_opened=blocked,
                lags_samples=list(LAGS), savgol=SG, expected=[list(x) for x in expected], plant_drag=bool(a.drag))
    print(f"traces: {len(traces)} (fit {sum(t.meta['split'] == 'fit' for t in traces.values())}, val {sum(t.meta['split'] == 'val' for t in traces.values())}); "
          f"chặn không mở: {[b['flight'] for b in blocked]}", flush=True)
    cfgs, failed, skipped = [], [], []
    for sim, eng, var in expected:
        try:
            c = run_config(sim, eng, var, traces, a.H, a.stride, a.max_windows or None, drag=a.drag)
            cfgs.append(c); print(f"{sim} {eng} {var}: {c['seconds']:.0f} s", flush=True)
        except ImportError as e:
            skipped.append(dict(sim=sim, engine=eng, variant=var, reason=str(e))); print(f"{sim} {eng} {var}: SKIP {e}", flush=True)
        except Exception as e:
            failed.append(dict(sim=sim, engine=eng, variant=var, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=6)))
            print(f"{sim} {eng} {var}: LỖI {e}", flush=True)
    # drag tham chiếu cho rollout: KHÓA từ dữ liệu FIT, không phụ thuộc sim hay thứ tự chạy (review: v1 lấy từ cfgs[0])
    DREF = drag_reference(traces)
    c_xy = (DREF["x"]["c"], DREF["y"]["c"])
    c_prof = load_vehicle(drag=True).drag_c
    DREF["profile_c"] = list(c_prof); DREF["profile_matches"] = bool(np.allclose(c_prof, c_xy, rtol=1e-9, atol=0))
    assert DREF["profile_matches"], f"c trong hồ sơ {c_prof} ≠ c tính lại từ dữ liệu FIT {c_xy}"
    print(f"drag tham chiếu (dữ liệu FIT): c_x {c_xy[0]:.4f}, c_y {c_xy[1]:.4f}", flush=True)
    ROLL = pd.concat([rollout_table(c, traces, a.H, c_xy) for c in cfgs], ignore_index=True) if cfgs else pd.DataFrame()
    PF = pd.DataFrame([dict(sim=c["sim"], engine=c["engine"], variant=c["variant"], **r) for c in cfgs for r in c["per_flight"]])
    FP = {f"{c['sim']}/{c['engine']}/{c['variant']}": c["fingerprint"] for c in cfgs}
    if len(ROLL):
        ROLL.to_csv(OUT / "rollout_h50_per_flight.csv", index=False)
        agg = ROLL.groupby(["sim", "engine", "variant", "split", "windows", "model"]).apply(
            lambda g: pd.Series(dict(n=g.n.sum(), mae_pos_m=np.average(g.mae_pos_m, weights=g.n), p95_pos_m_mean=np.average(g.p95_pos_m, weights=g.n),
                                     mae_rot_deg=np.average(g.mae_rot_deg, weights=g.n) if g.mae_rot_deg.notna().all() else np.nan)), include_groups=False).reset_index()
        agg.to_csv(OUT / "rollout_h50_summary.csv", index=False)
    PF.to_csv(OUT / "one_step_per_flight.csv", index=False)
    rows = []
    for key, fp in FP.items():
        sim, eng, var = key.split("/")
        base = dict(sim=sim, engine=eng, variant=var)
        rows.append(dict(base, mechanism="thrust scale s_T", fit=fp["thrust"]["scale_fit"], val_metric="R² f_z val (s=1 → s_T)",
                         val=f"{fp['thrust']['r2_val_scale1']:.4f} → {fp['thrust']['r2_val_scaled']:.4f}"))
        for vsrc in ("vel_masked", "vel_unmasked", "pos_only"):
            for ax in "xy":
                x = fp[f"drag_{vsrc}"][ax]
                rows.append(dict(base, mechanism=f"drag c_{ax} [{vsrc}]", fit=x["c_fit"], val_metric="R² phần dư val", val=f"{x['r2_resid_val']:.4f}"))
        for ax in "xyz":
            x = fp["rotation"][ax]
            rows.append(dict(base, mechanism=f"ω̇_{ax} gain", fit=x["gain_fit"], val_metric="R² val (gain 1 / gain fit / lag tốt nhất)",
                             val=f"{x['r2_val_gain1']:.3f} / {x['r2_val_gain_fit']:.3f} / {x['r2_val_at_best_lag']:.3f} @ {x['best_lag_ms']} ms{' (MÉP)' if x['best_lag_at_edge'] else ''}"))
        for key, dd in fp["rotation_diagnostics"].items():
            for ax in "xy":
                rows.append(dict(base, mechanism=f"chẩn đoán ω̇_{ax} [{key}]", fit=dd[ax]["gain_fit"], val_metric="R² val gain 1 / gain fit; std dự đoán/đo",
                                 val=f"{dd[ax]['r2_val_gain1']:.3f} / {dd[ax]['r2_val_gain_fit']:.3f}; {dd[ax]['std_ratio_pred_over_meas_val']:.2f}"))
        x = fp["rotation"]["z_with_rotor_inertia"]
        rows.append(dict(base, mechanism="yaw: kM-term + Σ s·Ω̇, trễ chung", fit=x["gain_kM"], val_metric="R² val; hệ số rotor; trễ",
                         val=f"{x['r2_val']:.3f}; {x['coef_rotor']:.2e}; {x['best_lag_ms']} ms{' (MÉP)' if x['best_lag_at_edge'] else ''}"))
        x = fp["rotor_inertia_yaw"]
        rows.append(dict(base, mechanism="yaw: Σ s·Ω̇ (quán tính rotor)", fit=x["coef_fit"], val_metric="R² ω̇_z val trước → sau",
                         val=f"{x['r2_val_before']:.3f} → {x['r2_val_after']:.3f}"))
    FPT = pd.DataFrame(rows); FPT.to_csv(OUT / "fingerprint_table.csv", index=False)
    FL = mechanism_flags(cfgs, ROLL) if cfgs else pd.DataFrame()
    FL.to_csv(OUT / "mechanism_flags.csv", index=False)
    try:
        make_figures(OUT, cfgs, ROLL)
    except Exception as e:  # hình không được chặn kết quả số
        print("hình lỗi:", e)
    for c in cfgs:
        np.savez_compressed(OUT / f"series_{c['sim']}_{c['engine']}_{c['variant']}.npz",
                            **{f"{fl}__{k}": arr for fl, dd in c["series"].items() for k, arr in dd.items()})
    DD = data_diagnostics(traces)
    kb = dict(kF=3.744329068300831e-08, c=dict(x=0.35308, y=0.325037), c_cv=dict(x=0.239549, y=0.263837))  # kb v5.1 kb_summary (m1, m4)
    if a.kb_summary and Path(a.kb_summary).exists():
        K = json.load(open(a.kb_summary, encoding="utf-8"))["kb"]
        kb = dict(kF=K["m1"]["kF_N_s2"], c={ax: K["m4"][ax]["c_median"] for ax in "xy"}, c_cv={ax: K["m4"][ax]["c_cv_across_runs"] for ax in "xy"})
    CC = consistency_checks(cfgs, ROLL, kb) if cfgs else pd.DataFrame()
    CC.to_csv(OUT / "consistency_checks.csv", index=False)
    n_ok = len(cfgs)
    # phạm vi split: đủ đúng 9 fit + 3 val (split v5), không nạp split nào khác; file test nếu có trong thư mục thì bị chặn trước khi mở,
    # nếu không có (notebook chỉ đóng gói fit + val) cũng hợp lệ
    counts = {sp: sum(t.meta["split"] == sp for t in traces.values()) for sp in ALLOWED_SPLITS}
    split_ok = counts == EXPECTED_COUNTS and all(t.meta["split"] in ALLOWED_SPLITS for t in traces.values()) and all(b["split"] not in ALLOWED_SPLITS for b in blocked)
    harness_ok = bool(len(CC)) and bool(CC[["C1_ok", "C2_ok", "C3_ok"]].all().all())
    gate = dict(n_expected=len(expected), n_done=n_ok, skipped=skipped, failed=failed,
                harness_consistency_ok=harness_ok, drag_matches_kb=bool(len(CC)) and bool(CC.C4_ok.all()),
                all_done=n_ok == len(expected) and not skipped and not failed and harness_ok,
                split_counts=counts, split_scope_ok=split_ok)
    gate["all_done"] = gate["all_done"] and split_ok
    summary = dict(meta=meta, gate=gate, flag_thresholds=FLAG, mechanism_flags=FL.to_dict("records"), kb_reference=kb, drag_reference_locked=DREF, drag_c_used_for_reference=c_xy, data_diagnostics=DD,
                   consistency=CC.to_dict("records"), fingerprint=FP)
    with open(OUT / "replay_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(CC.to_string() if len(CC) else "không có cấu hình nào chạy xong")
    print(f"GATE replay: {'ĐẠT' if gate['all_done'] else 'CHƯA ĐẠT'} {n_ok}/{len(expected)}, skip {len(skipped)}, lỗi {len(failed)}, "
          f"bộ replay nhất quán: {harness_ok}; phạm vi split {counts} đúng: {split_ok}")
    return summary


if __name__ == "__main__":
    s = main()
    sys.exit(0 if s["gate"]["all_done"] else 1)  # cùng điều kiện với cổng trong notebook
