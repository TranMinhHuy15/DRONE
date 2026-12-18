"""G3b (xác nhận cơ chế, 10/12 [SAU G3]): test_p5 (split MỚI, chưa dùng), cf, lưới 24 điểm × 30 tập, seed 100–104, 3 nhánh ghép theo seed.

python -m experiments.stats_g3b --evals "<G3B>/eval/*" --out <thư mục> --frozen <G3B_FROZEN.json>

Câu hỏi: lợi ích của lịch sử 8 lệnh (H1, đã xác nhận ở G3 trên test_p4) có đến từ NỘI DUNG lịch sử, hay chỉ vì đầu vào dài hơn?
Nhánh: nom_h1 (actor G3, dùng lại) · nom_h8 (actor G3, dùng lại) · nom_h8m (MỚI: lịch sử 8 nhưng luôn là action hover — cùng chiều quan sát,
không có thông tin). Mọi nhánh train trên plant danh định, PPO B 1M bước, cùng quy tắc chọn ckpt. nom_h1/nom_h8 không train lại: actor
phải khớp sha256 với G3_FROZEN.json.

QUY TẮC (khóa trước khi mở test_p5):
 Họ chính (Holm 2 phép), hiệu nom_h8 − nom_h8m theo seed:
   Q1 vùng bay được (số điểm lưới có completion ≥ 0,9 = 27/30)   — điểm cuối chính
   Q2 completion trung bình trên lưới
   p cho Holm = t một mẫu; t không xác định → p dấu chính xác; mọi hiệu = 0 → 1. CI 95 % bootstrap theo seed.
   H2 XÁC NHẬN (lợi ích đến từ nội dung lịch sử) nếu: CI 95 % của Q1 nằm hoàn toàn > 0, ≥ 4/5 seed có hiệu > 0, và p_Holm(Q1) < 0,05.
 Họ phụ (Holm riêng 3 phép, báo cáo):
   S1 vùng nom_h8 − nom_h1 (lặp H1 trên dữ liệu test mới; cùng actor G3 → không phải seed mới)
   S2 vùng nom_h8m − nom_h1 (đầu vào dài hơn nhưng không có thông tin có giúp không)
   S3 rmse_c thật-đo nom_h8 − nom_h8m (dương = h8 kém chính xác hơn)
Cổng: thiếu nhánh/seed/điểm/tập → FAIL; actor khác danh sách chốt (sha256) → FAIL.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, boot_ci, holm, load_evals, per_seed
from experiments.stats_g1 import FLY, figure, grid_table, regions
from experiments.stats_g2 import arm_of
from experiments.stats_g3 import check_frozen, paired as _paired, row
from xsim_core.conditions_e4 import ACT_GRID

N_EP = 30
SEEDS = (100, 101, 102, 103, 104)
ARMS = ("nom_h1", "nom_h8", "nom_h8m")
SPLIT = "test_p5"


def paired(R, a, b, col):
    return _paired(R, a, b, col)


def load(pattern):
    D, files, n_dup = load_evals(pattern)
    D = D[(D.group == SPLIT) & (D.method != "mellinger_cmd100")]
    if not len(D):
        raise DataGateError(f"không có dữ liệu {SPLIT}")
    P = per_seed(D)
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    return D, P, len(files), n_dup


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frozen", default="")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G3b", evals=a.evals)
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
        R.to_csv(out / "G3B_regions.csv", index=False)
        G = grid_table(Pc[Pc.arm.isin(ARMS)]); G.to_csv(out / "G3B_grid.csv", index=False)

        rows = []
        for col, nm, unit in (("region", "Q1 vùng bay được", "điểm"), ("comp_mean", "Q2 completion TB lưới", "tỉ lệ")):
            d, s = paired(R, "nom_h8", "nom_h8m", col); rows.append(row("primary", f"{nm}: nom_h8 − nom_h8m", d, s, unit))
        for a_, b_, col, nm, unit in (("nom_h8", "nom_h1", "region", "S1 vùng", "điểm"), ("nom_h8m", "nom_h1", "region", "S2 vùng", "điểm"),
                                      ("nom_h8", "nom_h8m", "rmse_c_real", "S3 rmse_c thật-đo", "m")):
            d, s = paired(R, a_, b_, col); rows.append(row("secondary", f"{nm}: {a_} − {b_}", d, s, unit))
        T = pd.DataFrame(rows); T["p_holm"] = np.nan
        for fam, x in T.groupby("family"):
            T.loc[x.index, "p_holm"] = holm(x.p_test.to_numpy())
        T.to_csv(out / "G3B_tests.csv", index=False)
        q1 = T.iloc[0]
        h2 = bool(q1.ci_lo > 0 and q1.n_pos >= 4 and q1.p_holm < 0.05)
        figure(G, out / "G3B_grid.png", stage="G3b", split=SPLIT)
        dec = dict(h2_confirmed=h2, rule=dict(fly=FLY, n_ep=N_EP, seeds=list(SEEDS), split=SPLIT))
        json.dump(dec, open(out / "G3B_decision.json", "w"), indent=1)
        report(out, R, T, dec)
        st.update(status="OK", h2_confirmed=h2)
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G3b FAIL:", e)
    json.dump(st, open(out / "STATS_G3B_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G3b:", st["status"], {"h2_confirmed": st.get("h2_confirmed")})
    return 0 if st["status"] == "OK" else 1


def report(out, R, T, dec):
    S = R.groupby("arm").agg(region=("region", "mean"), rs=("region", lambda v: ";".join(map(str, v))), comp=("comp_mean", "mean"),
                             real=("comp_real_measured", "mean"), cf1=("comp_cf_native_d1", "mean"), cf2=("comp_cf_native_d2", "mean"),
                             rmse=("rmse_c_real", lambda v: 100 * v.mean())).reindex(list(ARMS)).reset_index()
    fmt = lambda r, v: f"{100 * v:+.2f} cm" if r.unit == "m" else (f"{v:+.3f}" if r.unit == "tỉ lệ" else f"{v:+.1f}")
    L = ["# G3b · xác nhận cơ chế trên test_p5 (cf, lưới 24 điểm × 30 tập, seed 100–104)", "",
         "| Nhánh | Vùng TB /24 | Vùng theo seed | Comp TB lưới | thật-đo | cf d1/τ60 | cf d2/τ60 | rmse_c thật-đo |", "|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.arm} | {r.region:.1f} | {r.rs} | {r.comp:.3f} | {r.real:.2f} | {r.cf1:.2f} | {r.cf2:.2f} | {r.rmse:.2f} cm |")
    L += ["", "| Họ | So sánh | Trung bình | CI 95 % | seed > 0 | p (nguồn) | p dấu | p_Holm |", "|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {r.family} | {r.comparison} | {fmt(r, r.mean)} | [{fmt(r, r.ci_lo)}; {fmt(r, r.ci_hi)}] | {r.n_pos}/{r.n_seeds} | "
                 f"{r.p_test:.3g} ({r.p_source}) | {r.p_signflip:.3g} | {r.p_holm:.3g} |")
    L += ["", f"**H2 (lợi ích đến từ nội dung lịch sử, nom_h8 > nom_h8m): {'XÁC NHẬN' if dec['h2_confirmed'] else 'CHƯA XÁC NHẬN'}** "
          "(cần CI của Q1 > 0, ≥ 4/5 seed dương, p_Holm < 0,05).", "",
          "nom_h1 và nom_h8 là actor G3 dùng lại (cùng seed huấn luyện); test_p5 là dữ liệu đánh giá mới. S1 lặp H1 trên tập test mới, "
          "không phải bằng chứng từ seed huấn luyện mới.", "5 seed: phép dấu chính xác không thể cho p < 0,0625.", "", "![lưới](G3B_grid.png)"]
    (out / "G3B_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
