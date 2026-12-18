"""Cổng G2 (E1): dữ liệu thật đã thành trace chuẩn, manifest tái tạo được từ quy tắc, đơn vị và quy ước đúng.

python -m tests.g2 --nanobench <repo> --idsia <repo> [--idsia-raw <dir>] [--out g2.json] [--traces <dir>]

Mục bắt buộc (PASS khi tất cả đạt):
 1. IDSIA test = 19 497 mẫu, 3 × 6 449 cửa sổ h = 50 (giao thức paper); split v5 = 9 fit / 3 val / 3 test;
    nếu có raw: mỗi chuyến main ghép đúng một chuyến raw (motor corr > 0,99, không mơ hồ).
 2. NanoBench: không sha256 nào nằm ở hai split; bản trùng chung split với bản gốc.
 3. Manifest dựng hai lần ra cùng hash (tất định).
 4. Mọi trace qua validate() (t đều, quat chuẩn, vel ≈ dpos/dt, ω_B ≈ đạo hàm quat, |acc| ≈ g khi bay, provenance đủ),
    trừ chuyến không cất cánh (được ghi rõ, không tính lỗi).
 5. Thứ tự motor chuẩn: dấu roll/pitch/yaw suy từ gia tốc góc khớp quy ước, một chuyến calibration mỗi bộ dữ liệu.
Mục ghi nhận (không chặn cổng): IDSIA train 55 599 so với 55 999 của paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xsim_core.conventions import MIXING
from xsim_core.trace import Trace, validate
from xsim_data import idsia as ID
from xsim_data import nanobench as NB

CANON = {"roll": MIXING[0], "pitch": MIXING[1], "yaw": MIXING[2]}


def _sg(x, dt):
    from scipy.signal import savgol_filter
    return savgol_filter(x, 11, 2, deriv=1, delta=dt, axis=0)


def _regs(tr: Trace, regressor: str, lag: int, rotor_acc: bool):
    d = tr.data; dt = tr.dt
    w = d["gyro_b"] if "gyro_b" in d else d["omega_b"]
    wd = _sg(w, dt)
    u = d["motor_voltage"] if regressor == "voltage" else d["rotor_rpm"] ** 2
    u = np.roll(u, lag, axis=0)
    ok = tr.valid("mocap", "motor", "airborne"); ok[:30] = False; ok[-30:] = False
    cols = [u[ok]]
    if rotor_acc:
        cols.append(np.roll(_sg(d["rotor_rpm"], dt), lag, axis=0)[ok])
    return np.hstack(cols + [np.ones((ok.sum(), 1))]), wd[ok]


def motor_signs(trs, regressor: str, lag: int, rotor_acc: bool):
    """Hồi quy ω̇_B lên lệnh từng motor (lệch `lag` mẫu, gộp nhiều trace); trả dấu 4 hệ số mỗi trục và R²."""
    trs = trs if isinstance(trs, (list, tuple)) else [trs]
    XY = [_regs(t, regressor, lag, rotor_acc) for t in trs]
    X = np.vstack([x for x, _ in XY]); wd = np.vstack([y for _, y in XY])
    out = {}
    for j, ax in enumerate(("roll", "pitch", "yaw")):
        b, *_ = np.linalg.lstsq(X, wd[:, j], rcond=None)
        r = wd[:, j] - X @ b
        out[ax] = dict(signs=np.sign(b[:4]).astype(int).tolist(), match=bool((np.sign(b[:4]) == CANON[ax]).all()),
                       r2=float(1 - r.var() / wd[:, j].var()))
    return out


def _hash_df(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df.astype(str), index=True).values.tobytes()).hexdigest()


def run_g2(nanobench_repo, idsia_repo, idsia_raw=None, traces_out=None, out=None):
    rows, info = [], {}
    add = lambda name, value, ok, mandatory=True, note="": rows.append(dict(check=name, value=value, ok=bool(ok), mandatory=mandatory, note=note))
    raw = None
    if idsia_raw and Path(idsia_raw).exists():
        raw = {n: pd.read_csv(Path(idsia_raw) / f"{n}.csv", index_col=0) for n in ID.RAW_NAMES if (Path(idsia_raw) / f"{n}.csv").exists()}
    # --- manifest + tất định
    MN1, MN2 = NB.build_manifest(nanobench_repo), NB.build_manifest(nanobench_repo)
    MI1, MI2 = ID.build_manifest(idsia_repo, raw), ID.build_manifest(idsia_repo, raw)
    add("manifest_nanobench_tất_định", _hash_df(MN1)[:12], _hash_df(MN1) == _hash_df(MN2))
    add("manifest_idsia_tất_định", _hash_df(MI1)[:12], _hash_df(MI1) == _hash_df(MI2))
    # --- IDSIA giao thức
    te = MI1[MI1.split == "test"]
    add("idsia_test_mẫu", int(te.rows.sum()), int(te.rows.sum()) == 19497)
    add("idsia_test_cửa_sổ_h50", f"{len(te)} × {sorted(set(te.windows_h50))}", len(te) == 3 and set(te.windows_h50) == {6449})
    main_rows = MI1[~MI1.index.str.startswith("raw_only:")]
    tr_rows = int(main_rows[main_rows.split.isin(["fit", "val"])].rows.sum())
    add("idsia_train_mẫu = fit + val (paper 55 999)", tr_rows, True, mandatory=False, note=f"lệch {tr_rows - 55999} mẫu so với paper")
    add("idsia_split v5 (fit / val / test)", "/".join(str(int((main_rows.split == s_).sum())) for s_ in ("fit", "val", "test")),
        [int((main_rows.split == s_).sum()) for s_ in ("fit", "val", "test")] == [9, 3, 3])
    if raw:
        add("idsia_main↔raw_căn_khớp (vị trí)", float(main_rows.raw_state_corr.min()), main_rows.raw_state_corr.min() > 0.999)
        add("idsia_main↔raw_chọn_chuyến (motor, không mơ hồ)", f"corr min {main_rows.raw_motor_corr.min():.4f}, chênh min {main_rows.raw_motor_corr_margin.min():.3f}",
            (main_rows.raw_motor_corr.min() > 0.99) and not main_rows.raw_ambiguous.any() and main_rows.raw_run.is_unique)
    # --- NanoBench split và bản trùng
    cross = MN1.groupby("sha256").split.nunique().max()
    add("nanobench_không_trùng_giữa_split", int(cross), cross == 1)
    add("nanobench_số_chuyến (file / khác nhau / dùng cho động học)", f"{len(MN1)} / {MN1.sha256.nunique()} / {int(MN1.use_dynamics.sum())}", True, mandatory=False)
    # --- trace + validate
    vrows = []
    def handle(tr: Trace, ds):
        res = validate(tr)
        bad = [r["check"] for r in res if not r["ok"] and r["level"] == "error"]
        warn = [r["check"] for r in res if not r["ok"] and r["level"] == "warn"]
        info_ = {r["check"]: r["value"] for r in res}
        vrows.append(dict(dataset=ds, flight=tr.meta["flight"], split=tr.meta.get("split"), n=tr.n, failed=";".join(bad), warnings=";".join(warn),
                          vel_lag_ms=next((v.get("vel_lag_ms") for k, v in info_.items() if k.startswith("vel≈") and isinstance(v, dict)), None),
                          vel_corr_all=next((v.get("corr_all") for k, v in info_.items() if k.startswith("vel≈") and isinstance(v, dict)), None),
                          time_gaps=next((v.get("gaps") for k, v in info_.items() if k.startswith("t_đều") and isinstance(v, dict)), None),
                          **{f"mask_{k}": float(v.mean()) for k, v in tr.mask.items()}))
        if traces_out:
            tr.save(Path(traces_out) / ds / f"{tr.meta['flight']}.npz")
    for csv in sorted(NB.dataset_dir(nanobench_repo).glob("*.csv")):
        if MN1.loc[csv.stem, "is_dup"]:
            continue
        handle(NB.load_trace(csv, MN1.loc[csv.stem, "split"]), "nanobench")
    for csv in ID.main_csvs(idsia_repo):
        handle(ID.load_trace(csv, raw), "idsia")
    V = pd.DataFrame(vrows)
    no_takeoff = set(MN1.index[MN1.no_takeoff])
    real_bad = V[(V.failed != "") & ~V.flight.isin(no_takeoff)]
    add("trace_qua_validate (lỗi nghiêm trọng; trừ chuyến không cất cánh)", f"{len(V) - len(real_bad)}/{len(V)}", len(real_bad) == 0,
        note="; ".join(f"{r.flight}: {r.failed}" for r in real_bad.itertuples())[:500])
    W = V[V.warnings != ""]
    add("cảnh báo dữ liệu (ghi vào manifest, không chặn cổng)", f"{len(W)} trace", True, mandatory=False,
        note="; ".join(f"{r.flight}: {r.warnings}" for r in W.itertuples())[:500])
    lag = V[V.dataset == "idsia"].vel_lag_ms.astype(float)
    add("idsia: vel trễ so với đạo hàm vị trí (ms, trung vị / max)", f"{lag.median():.0f} / {lag.max():.0f}", True, mandatory=False,
        note="đặc tính xử lý dữ liệu của IDSIA; ảnh hưởng mô hình dùng vel làm trạng thái")
    # --- thứ tự motor
    cal = [c for c in sorted(NB.dataset_dir(nanobench_repo).glob("*multisine*.csv"))][0]
    s_nb = motor_signs(NB.load_trace(cal), "voltage", lag=4, rotor_acc=False)
    add("motor_order_nanobench (roll, pitch, yaw)", {k: v["signs"] for k, v in s_nb.items()}, all(v["match"] for v in s_nb.values()),
        note=f"{cal.stem}; R² " + ", ".join(f"{k} {v['r2']:.2f}" for k, v in s_nb.items()))
    trs = [ID.load_trace(c) for c in ID.main_csvs(idsia_repo) if ID.split_of(c.stem) == "fit"]
    s_a = motor_signs(trs, "rpm2", lag=1, rotor_acc=False); s_b = motor_signs(trs, "rpm2", lag=1, rotor_acc=True)
    ok_id = s_a["roll"]["match"] and s_a["pitch"]["match"] and s_b["yaw"]["match"]
    add("motor_order_idsia (roll, pitch: ω²; yaw: ω² + ω̇ rotor)", dict(roll=s_a["roll"]["signs"], pitch=s_a["pitch"]["signs"], yaw=s_b["yaw"]["signs"]), ok_id,
        note=f"gộp {len(trs)} chuyến fit, lệch 10 ms; R² roll {s_a['roll']['r2']:.2f}, pitch {s_a['pitch']['r2']:.2f}, yaw {s_b['yaw']['r2']:.2f}")
    G2 = pd.DataFrame(rows)
    gate = "PASS" if G2[G2.mandatory].ok.all() else "FAIL"
    summary = dict(gate_G2=gate, mandatory_passed=int(G2[G2.mandatory].ok.sum()), mandatory_total=int(G2.mandatory.sum()),
                   traces=len(V), raw_merged=bool(raw))
    if out:
        json.dump(dict(summary=summary, checks=rows, traces=vrows), open(out, "w"), ensure_ascii=False, indent=1, default=str)
    return summary, G2, V, MN1, MI1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanobench", required=True); ap.add_argument("--idsia", required=True)
    ap.add_argument("--idsia-raw", default=None); ap.add_argument("--out", default="g2_results.json"); ap.add_argument("--traces", default=None)
    a = ap.parse_args()
    s, G2, *_ = run_g2(a.nanobench, a.idsia, a.idsia_raw, a.traces, a.out)
    print(G2.to_string()); print(json.dumps(s, ensure_ascii=False))
    sys.exit(0 if s["gate_G2"] == "PASS" else 1)
