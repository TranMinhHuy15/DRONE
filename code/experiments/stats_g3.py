"""G3 (xác nhận, 09/12 [SAU G2]): test_p4, cf, lưới 24 điểm × 30 tập; seed MỚI 100–104 cho mọi nhánh; 5 cặp ghép theo seed.

python -m experiments.stats_g3 --evals "<G3>/eval/*" --out <thư mục> --frozen <G3_FROZEN.json>

Nhánh: nom_h1 (danh định, N_H 1, train lại cùng lượt) · nom_h8 (cấu hình chọn ở G2 theo quy tắc khóa) · drm_h8 (DR theo khoảng đo + N_H 8)
· oracle_slow_h8 (train đúng plant trễ 2 / τ 60 ms, 1M bước). Thêm: 3 điểm neo trên pyb và mj cho nom_h1, nom_h8 (mô tả).

QUY TẮC (khóa trước khi mở test_p4):
 Họ chính (Holm 3 phép), hiệu nom_h8 − nom_h1 theo seed:
   P1 vùng bay được (số điểm lưới có completion ≥ 0,9 = 27/30)   — điểm cuối chính
   P2 completion trung bình trên lưới
   P3 rmse_c tại điểm thật-đo g_d1_t30 (dương = h8 kém chính xác hơn; báo cáo đánh đổi)
   p cho Holm = t một mẫu; t không xác định → p dấu chính xác; mọi hiệu = 0 → 1. CI 95 % bootstrap theo seed.
   H1 XÁC NHẬN nếu: CI 95 % của P1 nằm hoàn toàn > 0, ≥ 4/5 seed có hiệu > 0, và p_Holm(P1) < 0,05.
 Họ phụ (Holm riêng 3 phép): drm_h8 − nom_h8 về vùng, về rmse_c thật-đo; oracle_slow_h8 − nom_h8 về completion tại g_d2_t60.
 Khả thi góc chậm: completion TB của oracle_slow_h8 tại g_d2_t60 ≥ 0,95 (báo cáo, kèm CI).
 Mô tả (không kiểm định): 3 điểm neo trên pyb, mj (đánh giá lặp của cùng 5 seed huấn luyện cf).
Cổng: thiếu nhánh/seed/điểm/tập ở cf → FAIL (không tính trên dữ liệu thiếu); actor khác danh sách chốt (sha256) → FAIL.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, boot_ci, holm, load_evals, per_seed, signflip_p, ttest_p
from experiments.stats_g1 import FLY, figure, grid_table, regions
from experiments.stats_g2 import arm_of
from xsim_core.conditions_e4 import ACT_GRID, ANCHORS

N_EP = 30
SEEDS = (100, 101, 102, 103, 104)
ARMS = ("nom_h1", "nom_h8", "drm_h8", "oracle_slow_h8")
SPLIT = "test_p4"


def load(pattern):
    D, files, n_dup = load_evals(pattern)
    D = D[(D.group == SPLIT) & (D.method != "mellinger_cmd100")]
    if not len(D):
        raise DataGateError("không có dữ liệu test_p4")
    P = per_seed(D)
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    return D, P, len(files), n_dup


def check_frozen(D, frozen):
    want = {a["policy_sha256"] for a in json.load(open(frozen))["actors"]}
    got = set(D[D.method != "mellinger_cmd100"].policy_sha256)
    if want != got:
        raise DataGateError(f"actor khác danh sách chốt: thiếu {sorted(want - got)[:3]}, thừa {sorted(got - want)[:3]}")
    return len(want)


def p_test(d):
    pt, ps = ttest_p(d), signflip_p(d)
    return (pt, "t") if np.isfinite(pt) else ((ps, "signflip") if np.isfinite(ps) else (1.0, "all_zero"))


def paired(R, a, b, col):
    A, Bb = R[R.arm == a].set_index("seed"), R[R.arm == b].set_index("seed")
    s = [x for x in SEEDS if x in A.index and x in Bb.index]
    return np.array([A.loc[x, col] - Bb.loc[x, col] for x in s], float), s


def row(fam, name, d, seeds, unit):
    m, lo, hi = boot_ci(d); p, src = p_test(d)
    return dict(family=fam, comparison=name, unit=unit, mean=m, ci_lo=lo, ci_hi=hi, n_seeds=len(d), n_pos=int((d > 0).sum()),
                per_seed=";".join(f"{v:.4g}" for v in d), seeds=";".join(map(str, seeds)), p_test=p, p_source=src, p_signflip=signflip_p(d))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frozen", default="")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G3", evals=a.evals)
    try:
        D, P, nf, nd = load(a.evals); st.update(n_files=nf, n_dup_dropped=nd)
        if a.frozen:
            st["frozen_actors"] = check_frozen(D, a.frozen)
        Pc = P[(P.target_sim == "cf") & P.cond.isin(ACT_GRID)]
        miss = [f"{arm}/s{s}" for arm in ARMS for s in SEEDS if not ((Pc.arm == arm) & (Pc.seed == s)).any()]
        if miss:
            raise DataGateError(f"thiếu actor trên lưới cf: {miss[:6]}")
        R = regions(Pc, n_ep=N_EP)
        miss = [f"{arm}/s{s}" for arm in ARMS for s in SEEDS if not ((R.arm == arm) & (R.seed == s)).any()]
        if miss:
            raise DataGateError(f"lưới chưa đủ 24 điểm × {N_EP} tập: {miss[:6]}")
        R = R[R.arm.isin(ARMS) & R.seed.isin(SEEDS)]
        R.to_csv(out / "G3_regions.csv", index=False)
        G = grid_table(Pc[Pc.arm.isin(ARMS)]); G.to_csv(out / "G3_grid.csv", index=False)

        rows = []
        for col, nm, unit in (("region", "P1 vùng bay được", "điểm"), ("comp_mean", "P2 completion TB lưới", "tỉ lệ"), ("rmse_c_real", "P3 rmse_c thật-đo", "m")):
            d, s = paired(R, "nom_h8", "nom_h1", col); rows.append(row("primary", f"{nm}: nom_h8 − nom_h1", d, s, unit))
        for col, nm, unit, b in (("region", "vùng", "điểm", "nom_h8"), ("rmse_c_real", "rmse_c thật-đo", "m", "nom_h8")):
            d, s = paired(R, "drm_h8", b, col); rows.append(row("secondary", f"drm_h8 − nom_h8: {nm}", d, s, unit))
        d, s = paired(R, "oracle_slow_h8", "nom_h8", "comp_cf_native_d2"); rows.append(row("secondary", "oracle_slow_h8 − nom_h8: completion d2/τ60", d, s, "tỉ lệ"))
        T = pd.DataFrame(rows); T["p_holm"] = np.nan
        for fam, x in T.groupby("family"):
            T.loc[x.index, "p_holm"] = holm(x.p_test.to_numpy())
        T.to_csv(out / "G3_tests.csv", index=False)
        p1 = T.iloc[0]
        h1 = bool(p1.ci_lo > 0 and p1.n_pos >= 4 and p1.p_holm < 0.05)
        orc = R[R.arm == "oracle_slow_h8"].comp_cf_native_d2.to_numpy(); om, olo, ohi = boot_ci(orc)

        X = P[P.target_sim.isin(["pyb", "mj"]) & P.arm.isin(["nom_h1", "nom_h8"]) & P.cond.isin(list(ANCHORS.values()))]
        XS = X.groupby(["target_sim", "arm", "cond"]).agg(n_seeds=("seed", "nunique"), completion=("completion", "mean"), rmse_c=("rmse_c", "mean")).reset_index()
        XS.to_csv(out / "G3_xsim_anchors.csv", index=False)
        CF = Pc[Pc.arm.isin(["nom_h1", "nom_h8"]) & Pc.cond.isin(list(ANCHORS.values()))].groupby(["arm", "cond"]).completion.mean()

        figure(G, out / "G3_grid.png", stage="G3", split=SPLIT)
        dec = dict(h1_confirmed=h1, oracle_feasible=bool(om >= 0.95), oracle_d2_mean=om, oracle_d2_ci=[olo, ohi],
                   xsim_block="OK" if len(XS) else "NO_DATA", rule=dict(fly=FLY, n_ep=N_EP, seeds=list(SEEDS)))
        json.dump(dec, open(out / "G3_decision.json", "w"), indent=1)
        report(out, R, T, dec, XS, CF)
        st.update(status="OK", h1_confirmed=h1, oracle_feasible=dec["oracle_feasible"])
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G3 FAIL:", e)
    json.dump(st, open(out / "STATS_G3_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G3:", st["status"], {k: st.get(k) for k in ("h1_confirmed", "oracle_feasible")})
    return 0 if st["status"] == "OK" else 1


def report(out, R, T, dec, XS, CF):
    S = R.groupby("arm").agg(region=("region", "mean"), rs=("region", lambda v: ";".join(map(str, v))), comp=("comp_mean", "mean"),
                             real=("comp_real_measured", "mean"), cf1=("comp_cf_native_d1", "mean"), cf2=("comp_cf_native_d2", "mean"),
                             rmse=("rmse_c_real", lambda v: 100 * v.mean())).reindex(list(ARMS)).reset_index()
    fmt = lambda r, v: f"{100 * v:+.2f} cm" if r.unit == "m" else (f"{v:+.3f}" if r.unit == "tỉ lệ" else f"{v:+.1f}")
    L = ["# G3 · xác nhận trên test_p4 (cf, lưới 24 điểm × 30 tập, seed 100–104)", "",
         "| Nhánh | Vùng TB /24 | Vùng theo seed | Comp TB lưới | thật-đo | cf d1/τ60 | cf d2/τ60 | rmse_c thật-đo |", "|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.arm} | {r.region:.1f} | {r.rs} | {r.comp:.3f} | {r.real:.2f} | {r.cf1:.2f} | {r.cf2:.2f} | {r.rmse:.2f} cm |")
    L += ["", "| Họ | So sánh | Trung bình | CI 95 % | seed > 0 | p (nguồn) | p_Holm |", "|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {r.family} | {r.comparison} | {fmt(r, r.mean)} | [{fmt(r, r.ci_lo)}; {fmt(r, r.ci_hi)}] | {r.n_pos}/{r.n_seeds} | {r.p_test:.3g} ({r.p_source}) | {r.p_holm:.3g} |")
    L += ["", f"**H1 (lịch sử action mở rộng vùng bay được): {'XÁC NHẬN' if dec['h1_confirmed'] else 'CHƯA XÁC NHẬN'}** "
          "(cần CI của P1 > 0, ≥ 4/5 seed dương, p_Holm < 0,05).",
          f"**Khả thi góc chậm (oracle_slow_h8 tại d2/τ60):** {dec['oracle_d2_mean']:.2f} [{dec['oracle_d2_ci'][0]:.2f}; {dec['oracle_d2_ci'][1]:.2f}] → "
          f"{'đạt' if dec['oracle_feasible'] else 'chưa đạt'} ngưỡng 0,95.", "",
          "## Mô tả: 3 điểm neo trên pyb / mj (đánh giá lặp của cùng 5 seed cf — không phải bằng chứng độc lập)", "",
          "| Sim | Nhánh | Điểm | Seed | Completion | rmse_c | cf (cùng điểm) |", "|---|---|---|---|---|---|---|"]
    for r in XS.itertuples():
        L.append(f"| {r.target_sim} | {r.arm} | {r.cond} | {r.n_seeds} | {r.completion:.2f} | {100 * r.rmse_c:.2f} cm | {CF.get((r.arm, r.cond), float('nan')):.2f} |")
    L += ["", "5 seed: báo hiệu ứng và CI; phép dấu chính xác không thể cho p < 0,0625.", "", "![lưới](G3_grid.png)"]
    (out / "G3_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
