"""Điều kiện plant của E4 (protocol v1.1 §4.2). Mỗi điều kiện đổi ĐÚNG MỘT cơ chế so với danh định (trừ sens_cf21b = tổ hợp J + kM).

Danh định (C0): hồ sơ cf21b_idsia_v0_e4.json, biến thể nominal_idsia, drag hiệu dụng ×1, đường lệnh trễ 1 mẫu (10 ms), τ 30 ms.
Hồ sơ E4 là bản sao hồ sơ pilot + 2 biến thể ablation; số vật lý của nominal_idsia/sens_cf21b giống hệt hồ sơ pilot.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .vehicle import PROFILE_DIR, load_vehicle

PROFILE_E4 = PROFILE_DIR / "cf21b_idsia_v0_e4.json"
NOMINAL = dict(variant="nominal_idsia", drag_scale=1.0, act_delay=1, act_tau=0.03)
CONDITIONS = {
    "nominal": {},
    "act_none": dict(act_delay=0, act_tau=0.0),           # A1: không trễ, không lọc (= cmd_static của pilot)
    "act_slow": dict(act_delay=2, act_tau=0.06),          # A2: trễ 20 ms, τ 60 ms (×2 giá trị fit)
    "act_delay_only": dict(act_delay=2),                  # E2c (có điều kiện): chỉ trễ
    "act_tau_only": dict(act_tau=0.06),                   # E2c (có điều kiện): chỉ lọc
    "drag_off": dict(drag_scale=0.0),                     # D0
    "drag_x2": dict(drag_scale=2.0),                      # D2
    "J_only_cf21b": dict(variant="J_only_cf21b"),         # J
    "kM_only_cf21b": dict(variant="kM_only_cf21b"),       # K
    "sens_cf21b": dict(variant="sens_cf21b"),             # S = J + kM
    # protocol v1.3 [SAU E4]: hai góc còn lại của lưới validation DR (trễ mẫu, τ)
    "act_d0_t60": dict(act_delay=0, act_tau=0.06),        # (0, 60 ms)
    "act_d2_t0": dict(act_delay=2, act_tau=0.0),          # (2, 0 ms)
}
# G0 (07/12) [SAU E3]: lưới actuator phát triển 24 điểm — trễ {0,1,2,3} mẫu × τ {0,15,30,45,60,80} ms; phần plant còn lại = danh định.
# Hai điểm neo: thật-đo = g_d1_t30 (IDSIA: trễ 10 ms, τ 30 ms; trùng danh định) · Crazyflow-native = g_d1_t60 / g_d2_t60 (cf21B_500 τ ≈ 57–62 ms).
ACT_GRID_DELAYS = (0, 1, 2, 3)
ACT_GRID_TAUS_MS = (0, 15, 30, 45, 60, 80)
ACT_GRID = tuple(f"g_d{d}_t{t:02d}" for d in ACT_GRID_DELAYS for t in ACT_GRID_TAUS_MS)
for _d in ACT_GRID_DELAYS:
    for _t in ACT_GRID_TAUS_MS:
        CONDITIONS[f"g_d{_d}_t{_t:02d}"] = dict(act_delay=_d, act_tau=_t / 1000.0)
ANCHORS = dict(real_measured="g_d1_t30", cf_native_d1="g_d1_t60", cf_native_d2="g_d2_t60")

# protocol v1.3 §P3 [SAU E4] (partner chốt 28/11, Q2 = 2B, Q2b): MỘT miền DR chung cho cả TOP1 (act_slow) và TOP2 (act_none).
# Mỗi episode (lúc reset) rút ĐỘC LẬP: trễ ∈ {0, 1, 2} mẫu, mỗi mức xác suất 1/3; τ ~ Uniform[0, 60] ms (liên tục). Phần plant còn lại = danh định.
DR = {"dr_act_common": dict(delay=(0, 1, 2), delay_p=(1 / 3, 1 / 3, 1 / 3), tau=(0.0, 0.06)),
      # G2 (08/12) [SAU G1]: DR theo khoảng ĐO — từ actuator thật-đo (trễ 1 mẫu, τ 30 ms; IDSIA) tới Crazyflow-native (τ ≈ 60 ms, trễ 1–2)
      "dr_act_meas": dict(delay=(1, 2), delay_p=(0.5, 0.5), tau=(0.03, 0.06))}
# Q3 = 4C: lưới validation cố định cho run DR — (trễ, τ ms) = (0,0), (1,30), (2,60), (0,60), (2,0); 30 tập val mỗi điểm, trọng số bằng nhau.
DR_VAL_GRID = ("act_none", "nominal", "act_slow", "act_d0_t60", "act_d2_t0")
# Lưới val theo từng miền DR (chọn checkpoint): dr_act_common giữ đúng protocol v1.3; dr_act_meas = 4 góc của hộp đo (trễ {1,2} × τ {30,60} ms)
DR_VAL_GRIDS = {"dr_act_common": DR_VAL_GRID, "dr_act_meas": ("g_d1_t30", "g_d1_t60", "g_d2_t30", "g_d2_t60")}
E2_CONDITIONS = ("act_none", "act_slow", "drag_off", "drag_x2", "J_only_cf21b", "kM_only_cf21b", "sens_cf21b")


def is_dr(cond: str) -> bool:
    return cond in DR


def spec(cond: str) -> dict:
    """Điều kiện cố định → tham số plant. Điều kiện DR → plant danh định + khóa "dr" (miền rút); trễ/τ thật do env rút mỗi reset."""
    if cond in DR:
        return {**NOMINAL, "name": cond, "dr": {k: list(v) for k, v in DR[cond].items()}}
    if cond not in CONDITIONS:
        raise KeyError(f"điều kiện không có: {cond}")
    return {**NOMINAL, **CONDITIONS[cond], "name": cond}


def draw_actuator(cond: str, rng) -> dict:
    """Một lần rút DR (gọi MỘT lần mỗi episode). Trễ trước, τ sau, cùng rng của env → tái lập theo seed."""
    d = DR[cond]
    delay = int(rng.choice(np.asarray(d["delay"]), p=np.asarray(d["delay_p"])))
    tau = float(rng.uniform(*d["tau"]))
    return dict(act_delay=delay, act_tau=tau)


def grid_point(cond: str) -> tuple:
    sp = spec(cond)
    return int(sp["act_delay"]), round(1000 * float(sp["act_tau"]))


def make_vehicle(cond: str, path: str | Path | None = None):
    sp = spec(cond)
    v = load_vehicle("cf21b_idsia_v0", sp["variant"], path=path or PROFILE_E4, drag=sp["drag_scale"] > 0)
    if sp["drag_scale"] > 0 and sp["drag_scale"] != 1.0:
        cx, cy = v.drag_c
        v = replace(v, drag_c=(cx * sp["drag_scale"], cy * sp["drag_scale"]))
    return v, sp


def configure_actuator(act, sp: dict):
    """Đặt trễ/τ của CmdToRPM theo điều kiện (gain/offset giữ nguyên). Phải gọi trước reset()."""
    act.d, act.tau = int(sp["act_delay"]), float(sp["act_tau"])
    act.alpha = act.dt / (act.tau + act.dt)
    act.reset(None)
    return act


assert tuple(grid_point(c) for c in DR_VAL_GRID) == ((0, 0), (1, 30), (2, 60), (0, 60), (2, 0)), "lưới validation DR phải đúng protocol v1.3"

assert len(ACT_GRID) == 24 and grid_point("g_d1_t30") == grid_point("nominal") and grid_point("g_d2_t60") == grid_point("act_slow"), "lưới G0"
assert set(DR_VAL_GRIDS) == set(DR), "mỗi miền DR phải có lưới val"
