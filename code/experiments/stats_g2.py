"""G2 (sàng lọc tiếp, 08/12 [SAU G1]): ba câu hỏi trên val_p4, cf, lưới 24 điểm × 20 tập. Không chạm test.

python -m experiments.stats_g2 --evals "<G2>/eval/*,<G1>/eval/*" --out <thư mục>

Nhánh = vai trò (train_cond) + kiểu quan sát (hậu tố method): nom_h1 (P1), nom_h8 (G1), nom_h8m (đối chứng lịch sử hover, G2),
nom_h1r (RPM, G2), drm_h8 (DR theo khoảng đo + N_H 8, G2), drc_h1 (DR-chung P3), oracle_slow_h8 (G1).

QUY TẮC (khóa trước khi chạy G2; seed ghép theo chỉ số, seed 0–1):
 D1 Thông tin lịch sử (loại giải thích "chỉ do đầu vào dài hơn"): ĐẠT nếu vùng(nom_h8) − vùng(nom_h8m) ≥ 2 ở CẢ hai seed.
    Kèm kiểm trôi phần mềm: |vùng(nom_h8m) − vùng(nom_h1)| ≤ 1 ở cả hai seed là "không thấy trôi" (chỉ báo cáo).
 D2 DR theo khoảng đo: ĐẠT nếu ở CẢ hai seed completion ≥ 0,9 tại 3 điểm neo g_d1_t30, g_d1_t60, g_d2_t60
    VÀ rmse_c TB tại g_d1_t30 ≤ rmse_c TB của nom_h8 + 1,0 cm.
 D3 RPM: hợp lệ nếu completion TB tại g_d1_t30 ≥ 0,95 và rmse_c TB ≤ rmse_c TB của nom_h1 (seed 0–1) + 1,0 cm; báo vùng.
 Cấu hình cho G3: D2 đạt → drm_h8; nếu không, D3 hợp lệ và vùng TB(nom_h1r) ≥ vùng TB(nom_h8) → nom_h1r; còn lại → nom_h8.
 G3 luôn kèm: nom_h1 train lại cùng lượt, nom_h8, oracle_slow_h8; 5 seed; test_p4 mở một lần.
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, load_evals, per_seed
from experiments.stats_g1 import FLY, N_EP, figure, grid_table, regions
from xsim_core.conditions_e4 import ACT_GRID, ANCHORS

SEEDS = (0, 1)
MARGIN = 2
TOL = 0.01
ROLE = {"nominal": "nom", "dr_act_common": "drc", "dr_act_meas": "drm", "act_slow": "oracle_slow", "act_none": "oracle_none"}
NEED = ("nom_h1", "nom_h8", "nom_h8m", "nom_h1r", "drm_h8")


def arm_of(method, train_cond):
    m = re.search(r"_h(\d+)([mr]*)$", method)
    h, flags = (int(m.group(1)), m.group(2)) if m else (1, "")
    return f"{ROLE.get(train_cond, train_cond)}_h{h}{flags}", ROLE.get(train_cond, train_cond), h


def load(patterns):
    frames, nf, nd = [], 0, 0
    for pat in [p for p in patterns.split(",") if p]:
        D, files, n_dup = load_evals(pat); frames.append(D); nf += len(files); nd += n_dup
    D = pd.concat(frames, ignore_index=True)
    D = D[(D.group == "val_p4") & (D.cond.isin(ACT_GRID)) & (D.method != "mellinger_cmd100")]
    if not len(D):
        raise DataGateError("không có dữ liệu val_p4 trên lưới")
    dup = D.duplicated(["policy_sha256", "target_sim", "target_engine", "cond", "group", "ep"]).sum()
    if dup:
        raise DataGateError(f"{dup} tập trùng giữa các thư mục đánh giá")
    P = per_seed(D)
    P = P[P.target_sim == "cf"].copy()
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    return P, nf, nd


def pick(R, arm):
    x = R[(R.arm == arm) & R.seed.isin(SEEDS)].set_index("seed")
    if set(x.index) != set(SEEDS):
        raise DataGateError(f"thiếu {arm} seed 0–1 (có {sorted(x.index)})")
    return x


def decide(R, A):
    h1, h8, h8m, h1r, drm = (pick(R, a) for a in NEED)
    d1 = [int(h8.loc[s, "region"] - h8m.loc[s, "region"]) for s in SEEDS]
    drift = [int(h8m.loc[s, "region"] - h1.loc[s, "region"]) for s in SEEDS]
    anchors = {s: {k: float(A.loc[("drm_h8", s, c)]) for k, c in ANCHORS.items()} for s in SEEDS}
    d2_anchor = all(v >= FLY for s in SEEDS for v in anchors[s].values())
    d2_prec = bool(drm.rmse_c_real.mean() <= h8.rmse_c_real.mean() + TOL)
    d3_valid = bool(h1r.comp_real_measured.mean() >= 0.95 and h1r.rmse_c_real.mean() <= h1.rmse_c_real.mean() + TOL)
    if d2_anchor and d2_prec:
        cfg = "drm_h8"
    elif d3_valid and h1r.region.mean() >= h8.region.mean():
        cfg = "nom_h1r"
    else:
        cfg = "nom_h8"
    return dict(
        D1_info=dict(pass_=all(x >= MARGIN for x in d1), d_region_h8_minus_h8m=d1, drift_h8m_minus_h1=drift, no_drift=all(abs(x) <= 1 for x in drift)),
        D2_dr_meas=dict(pass_=bool(d2_anchor and d2_prec), anchors_ok=bool(d2_anchor), precision_ok=d2_prec, anchors=anchors,
                        rmse_c_real_cm=100 * float(drm.rmse_c_real.mean()), ref_nom_h8_cm=100 * float(h8.rmse_c_real.mean()), region=drm.region.tolist()),
        D3_rpm=dict(valid=d3_valid, region=h1r.region.tolist(), region_nom_h1=h1.region.tolist(), region_nom_h8=h8.region.tolist(),
                    comp_real=float(h1r.comp_real_measured.mean()), rmse_c_real_cm=100 * float(h1r.rmse_c_real.mean()),
                    ref_nom_h1_cm=100 * float(h1.rmse_c_real.mean())),
        g3_config=cfg, g3_baselines=["nom_h1 (train lại)", "nom_h8", "oracle_slow_h8"],
        rule=dict(fly=FLY, n_ep=N_EP, seeds=list(SEEDS), margin=MARGIN, tol_cm=100 * TOL))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G2", evals=a.evals)
    try:
        P, nf, nd = load(a.evals); st.update(n_files=nf, n_dup_dropped=nd)
        R = regions(P); R.to_csv(out / "G2_regions.csv", index=False)
        G = grid_table(P); G.to_csv(out / "G2_grid.csv", index=False)
        A = P.set_index(["arm", "seed", "cond"]).completion
        dec = decide(R, A)
        json.dump(dec, open(out / "G2_decision.json", "w"), indent=1)
        figure(G, out / "G2_grid.png", stage="G2")
        report(out, R, dec)
        st.update(status="OK", g3_config=dec["g3_config"], D1=dec["D1_info"]["pass_"], D2=dec["D2_dr_meas"]["pass_"], D3=dec["D3_rpm"]["valid"])
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G2 FAIL:", e)
    json.dump(st, open(out / "STATS_G2_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G2:", st["status"], {k: st.get(k) for k in ("g3_config", "D1", "D2", "D3")})
    return 0 if st["status"] == "OK" else 1


def report(out, R, dec):
    S = R.groupby("arm").agg(n=("seed", "size"), region=("region", "mean"), rs=("region", lambda v: ";".join(map(str, v))),
                             comp_mean=("comp_mean", "mean"), real=("comp_real_measured", "mean"), cf1=("comp_cf_native_d1", "mean"),
                             cf2=("comp_cf_native_d2", "mean"), rmse=("rmse_c_real", lambda v: 100 * v.mean())).reset_index()
    yn = lambda b: "ĐẠT" if b else "KHÔNG ĐẠT"
    d1, d2, d3 = dec["D1_info"], dec["D2_dr_meas"], dec["D3_rpm"]
    L = ["# G2 · sàng lọc tiếp (val_p4, cf, lưới 24 điểm × 20 tập)", "",
         "| Nhánh | Seed | Vùng TB | Vùng theo seed | Comp TB lưới | thật-đo | cf d1/τ60 | cf d2/τ60 | rmse_c thật-đo (cm) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.arm} | {r.n} | {r.region:.1f} | {r.rs} | {r.comp_mean:.3f} | {r.real:.2f} | {r.cf1:.2f} | {r.cf2:.2f} | {r.rmse:.2f} |")
    L += ["", f"**D1 thông tin lịch sử: {yn(d1['pass_'])}** — vùng(h8) − vùng(h8 hover) theo seed {d1['d_region_h8_minus_h8m']} (cần ≥ {MARGIN}); "
          f"trôi phần mềm h8 hover − h1: {d1['drift_h8m_minus_h1']} ({'không thấy trôi' if d1['no_drift'] else 'CÓ khác biệt > 1 điểm'})",
          f"**D2 DR theo khoảng đo: {yn(d2['pass_'])}** — 3 điểm neo ≥ 0,9 ở cả 2 seed: {d2['anchors_ok']} {d2['anchors']}; "
          f"rmse_c thật-đo {d2['rmse_c_real_cm']:.2f} cm so với nom_h8 {d2['ref_nom_h8_cm']:.2f} cm (+1 cm): {d2['precision_ok']}",
          f"**D3 RPM: {'hợp lệ' if d3['valid'] else 'không hợp lệ'}** — vùng {d3['region']} (nom_h1 {d3['region_nom_h1']}, nom_h8 {d3['region_nom_h8']}); "
          f"thật-đo {d3['comp_real']:.2f}, rmse_c {d3['rmse_c_real_cm']:.2f} cm (nom_h1 {d3['ref_nom_h1_cm']:.2f} cm)",
          "", f"**Cấu hình cho G3: {dec['g3_config']}** (kèm {', '.join(dec['g3_baselines'])}; 5 seed; test_p4 mở một lần).", "",
          "Sàng lọc 2 seed trên val_p4 — chưa phải kết quả xác nhận.", "", "![lưới](G2_grid.png)"]
    (out / "G2_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
