"""G6 (14/12 [SAU G5]): Conv1D trên lịch sử lệnh motor so với MLP phẳng — VÒNG THỰC NGHIỆM CUỐI, trên split MỚI test_p8 (mở một lần), cf, 1M, seed 100–104.

python -m experiments.stats_g6 --evals <G6>/eval --frozen <G6_FROZEN.json> --out <thư mục> [--xeng-evals <G6>/eval_xe   (gồm eval_xe/pyb/<nhãn>, eval_xe/mj/<nhãn>)]

Nhãn (mỗi nhãn một thư mục eval): MLP = nom_h{1,2,4,8,12,16} (actor G3: h1, h8; G5: h2, h4, h12, h16 — dùng lại, KHÔNG train lại, kiểm sha256 theo G6_FROZEN);
Conv = nom_h8_cv, nom_h16_cv (train mới 1M, cấu hình PPO B nguyên vẹn, kiến trúc chốt trước: xsim_core/conv_extractor.py).
BẮT BUỘC đủ: nom_h16, nom_h16_cv (cặp chính), nom_h8, nom_h8_cv (cặp phụ). Các nhãn MLP còn lại chỉ để vẽ đường biên (có thì phải đủ; thiếu hẳn thì bỏ qua).

ĐỊNH NGHĨA (khóa trước khi mở test_p8):
  ô bay được : completion ≥ 0,9 (FLY).                               vùng bay được = số ô bay được trên lưới 24 ô.
  ô chính xác: bay được VÀ RMSE_c ≤ 10 cm (RMSE trên tập hoàn thành, TB 30 tập). Ngưỡng 10 cm có nguồn gốc SAU G5 (post-hoc trên test_p7);
               ở G6 nó được khóa trước trên split mới. vùng chính xác = số ô chính xác.
  RMSE đo     : RMSE_c ở ô actuator đo được (d = 1, τ = 30 ms) — cùng thước đo G3/G4c/G5.

HỌ CHÍNH (cặp Conv-16 vs MLP-16), Holm 2 phép, hiệu theo seed (cùng chỉ số seed 100–104), dương = Conv tốt hơn:
  TC1  RMSE đo(MLP) − RMSE đo(Conv) > 0.            TC3  vùng chính xác(Conv) − vùng chính xác(MLP) > 0.
  XÁC NHẬN khi: CI bootstrap 95 % > 0 VÀ ≥ 4/5 seed dương VÀ p_Holm < 0,05 (t một mẫu như G3–G5). RMSE đo không xác định (không tập nào hoàn thành
  ở ô đo) ở một seed bất kỳ → TC1 "không đánh giá được" → KHÔNG xác nhận (bảo thủ).
KHÔNG KÉM HƠN, kiểm riêng (không vào Holm):
  TC2  hiệu vùng bay được (Conv − MLP): cận dưới CI bootstrap 95 % > −2 ô → "không kém bền".
HỌ PHỤ: cặp Conv-8 vs MLP-8, cùng TC1–TC3, Holm riêng; chỉ báo cáo (có/không lặp lại họ chính).

CÁCH ĐỌC (khóa trước; nhánh (T,T,F) được bổ sung lúc viết code, TRƯỚC khi có dữ liệu — bản đặc tả gốc chưa nêu):
  TC1 ✓, TC2 ✓, TC3 ✓ → "nén theo thời gian đẩy lùi đường biên".
  TC1 ✓, TC2 ✗       → "chính xác hơn nhưng đánh đổi bằng độ bền; đường biên không dịch" (TC3 chỉ mô tả).
  TC1 ✓, TC2 ✓, TC3 ✗ → "chính xác hơn tại điểm đo, không kém bền, nhưng không mở rộng vùng chính xác; chưa đủ để nói biên dịch".
  TC1 ✗              → "đánh đổi không do cách nối phẳng lịch sử vào MLP".
MÔ TẢ (không suy diễn): trung vị RMSE_c trên GIAO các ô bay được của từng cặp seed; Conv-16/8 so với MLP-8 (đường biên cũ); hạng mục từng ô;
  bảng đường biên 3 engine (phụ lục, --xeng-evals).
Cổng: thiếu nhãn/seed/ô/tập → FAIL; actor khác G6_FROZEN → FAIL; dữ liệu không phải test_p8/cf → FAIL; tham số Conv lệch > 5 % → FAIL.
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, boot_ci, holm, load_evals, per_seed
from experiments.stats_g1 import FLY, regions
from experiments.stats_g3 import p_test, row
from xsim_core.conditions_e4 import ACT_GRID, ANCHORS

N_EP = 30
SEEDS = (100, 101, 102, 103, 104)
SPLIT = "test_p8"
PREC_M = 0.10            # 10 cm
TC2_MARGIN = -2.0        # ô
MLP_NS = (1, 2, 4, 8, 12, 16)
PAIRS = {"primary": dict(conv="nom_h16_cv", mlp="nom_h16", N=16), "secondary": dict(conv="nom_h8_cv", mlp="nom_h8", N=8)}
REQUIRED = ("nom_h16", "nom_h16_cv", "nom_h8", "nom_h8_cv")
OPTIONAL = tuple(f"nom_h{n}" for n in MLP_NS if f"nom_h{n}" not in REQUIRED)
CELL = ANCHORS["real_measured"]


def label_N(lb):
    m = re.fullmatch(r"nom_h(\d+)(_cv)?", lb)
    return int(m.group(1)), bool(m.group(2))


def parse_method(method):
    m = re.search(r"_h(\d+)(_cv)?$", str(method))
    return (int(m.group(1)), bool(m.group(2))) if m else (1, False)


def load_label(root, lb, frozen, split=SPLIT, sims=("cf",), need_grid=True):
    N, conv = label_N(lb)
    D, files, nd = load_evals(str(Path(root) / lb))
    if not len(D):
        raise DataGateError(f"{lb}: không có eval_e4.csv trong {Path(root) / lb}")
    D = D[(D.group == split) & D.target_sim.isin(sims) & D.cond.isin(ACT_GRID)]
    if not len(D):
        raise DataGateError(f"{lb}: không có dữ liệu {split} trên {sims}")
    want = {a["policy_sha256"] for a in frozen if a["label"] == lb}
    got = set(D.policy_sha256)
    if got != want or len(want) != len(SEEDS):
        raise DataGateError(f"{lb}: actor khác G6_FROZEN ({len(got & want)}/{len(want)} khớp)")
    P = per_seed(D)
    nc = P.apply(lambda r: pd.Series(parse_method(r.method), index=["h", "conv"]), axis=1)
    if set(nc.h) != {N} or set(nc.conv) != {conv}:
        raise DataGateError(f"{lb}: actor có (N_H, conv) = {sorted(set(map(tuple, nc.values.tolist())))} ≠ ({N}, {conv})")
    P = P.assign(arm=lb, role="nominal", h=N, N=N, conv=conv)
    return P


def seed_table(P, lb):
    """Một dòng mỗi seed: vùng bay được, vùng chính xác, RMSE đo, ... + ma trận ô cho mô tả."""
    R = regions(P, n_ep=N_EP)
    miss = [s for s in SEEDS if s not in set(R.seed)]
    if miss:
        raise DataGateError(f"{lb}: lưới chưa đủ 24 điểm × {N_EP} tập cho seed {miss}")
    rows = []
    for s in SEEDS:
        a = P[P.seed == s].set_index("cond").loc[list(ACT_GRID)]
        fly = (a.completion >= FLY)
        prec = fly & (a.rmse_c <= PREC_M)          # NaN <= x → False
        r = R[R.seed == s].iloc[0]
        rows.append(dict(arm=lb, N=int(r.h), seed=s, region=int(fly.sum()), region_prec=int(prec.sum()), rmse_real=float(r.rmse_c_real),
                         comp_real=float(r.comp_real_measured), grid_comp=float(a.completion.mean())))
    return pd.DataFrame(rows)


def inter_median(P, a_lb, b_lb):
    """Mô tả: mỗi seed, trung vị RMSE_c của hai nhánh trên GIAO các ô bay được của cả hai."""
    out = []
    for s in SEEDS:
        A = P[(P.arm == a_lb) & (P.seed == s)].set_index("cond").loc[list(ACT_GRID)]
        B = P[(P.arm == b_lb) & (P.seed == s)].set_index("cond").loc[list(ACT_GRID)]
        m = (A.completion >= FLY) & (B.completion >= FLY) & A.rmse_c.notna() & B.rmse_c.notna()
        out.append(dict(seed=s, n_cells=int(m.sum()), med_a=float(A.rmse_c[m].median()) if m.any() else np.nan,
                        med_b=float(B.rmse_c[m].median()) if m.any() else np.nan))
    return pd.DataFrame(out)


def reading(tc1, tc2, tc3):
    if not tc1:
        return "not_flat_concat", "Đánh đổi (độ bền ↔ độ chính xác) KHÔNG do cách nối phẳng lịch sử vào MLP."
    if not tc2:
        return "accuracy_for_robustness", "Chính xác hơn nhưng đánh đổi bằng độ bền; đường biên không dịch (chỉ trượt dọc nó)."
    if tc3:
        return "frontier_shift", "Nén theo thời gian đẩy lùi đường biên: chính xác hơn, không kém bền, và mở rộng vùng chính xác."
    return "accuracy_only", "Chính xác hơn tại điểm đo, không kém bền, nhưng không mở rộng vùng chính xác; chưa đủ để nói đường biên dịch."


def pair_tests(S, fam, conv, mlp):
    """S: bảng seed (mọi nhãn). Trả (bảng test, quyết định)."""
    C, M = S[S.arm == conv].set_index("seed").loc[list(SEEDS)], S[S.arm == mlp].set_index("seed").loc[list(SEEDS)]
    d1 = (M.rmse_real - C.rmse_real).to_numpy(float) * 100.0      # cm, dương = Conv chính xác hơn
    d3 = (C.region_prec - M.region_prec).to_numpy(float)
    d2 = (C.region - M.region).to_numpy(float)
    t1 = row(fam, f"TC1 RMSE đo (ô 1,30): {mlp} − {conv}", d1, list(SEEDS), "cm")
    t3 = row(fam, f"TC3 vùng chính xác: {conv} − {mlp}", d3, list(SEEDS), "ô")
    if not np.isfinite(d1).all():       # không đánh giá được → không xác nhận
        t1.update(p_test=1.0, p_source="không xác định", ci_lo=np.nan, ci_hi=np.nan, n_pos=int((d1[np.isfinite(d1)] > 0).sum()))
    T = pd.DataFrame([t1, t3]); T["p_holm"] = holm(T.p_test.to_numpy())
    T["confirmed"] = [bool(np.isfinite(r.ci_lo) and r.ci_lo > 0 and r.n_pos >= 4 and r.p_holm < 0.05) for r in T.itertuples()]
    m2, lo2, hi2 = boot_ci(d2)
    t2 = dict(family=fam, comparison=f"TC2 vùng bay được (không kém hơn): {conv} − {mlp}", unit="ô", mean=m2, ci_lo=lo2, ci_hi=hi2, n_seeds=len(d2),
              n_pos=int((d2 > 0).sum()), per_seed=";".join(f"{v:.4g}" for v in d2), seeds=";".join(map(str, SEEDS)), p_test=np.nan, p_source="—",
              p_signflip=np.nan, p_holm=np.nan, confirmed=bool(np.isfinite(lo2) and lo2 > TC2_MARGIN))
    T = pd.concat([T, pd.DataFrame([t2])], ignore_index=True)
    tc1, tc3, tc2 = bool(T.confirmed[0]), bool(T.confirmed[1]), bool(T.confirmed[2])
    key, text = reading(tc1, tc2, tc3)
    return T, dict(family=fam, conv=conv, mlp=mlp, TC1=tc1, TC2=tc2, TC3=tc3, reading=key, reading_text=text)


def descriptive_pairs(S, specs):
    rows = []
    for a, b, why in specs:
        if a not in set(S.arm) or b not in set(S.arm):
            continue
        A, B = S[S.arm == a].set_index("seed").loc[list(SEEDS)], S[S.arm == b].set_index("seed").loc[list(SEEDS)]
        for name, col, k in (("RMSE đo (cm), b − a", "rmse_real", 100.0), ("vùng chính xác, a − b", "region_prec", 1.0), ("vùng bay được, a − b", "region", 1.0),
                             ("completion TB lưới, a − b", "grid_comp", 1.0)):
            d = ((B[col] - A[col]) if name.startswith("RMSE") else (A[col] - B[col])).to_numpy(float) * k
            m, lo, hi = boot_ci(d)
            rows.append(dict(a=a, b=b, note=why, metric=name, mean=m, ci_lo=lo, ci_hi=hi, n_pos=int((d > 0).sum()), per_seed=";".join(f"{v:.3g}" for v in d)))
    return pd.DataFrame(rows)


def params_gate(frozen):
    for a in frozen:
        if a.get("extractor") == "conv1d":
            r = a["params"] / a["params_mlp"] - 1
            if abs(r) > 0.05:
                raise DataGateError(f"{a['label']}: tham số Conv lệch {r:+.1%} > 5 %")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", required=True); ap.add_argument("--frozen", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--xeng-evals", default="")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G6")
    try:
        FJ = json.load(open(a.frozen)); FZ = FJ["actors"]; params_gate(FZ)
        labels = list(REQUIRED) + [lb for lb in OPTIONAL if (Path(a.evals) / lb / "eval_e4.csv").exists()]
        P = pd.concat([load_label(a.evals, lb, FZ) for lb in labels], ignore_index=True)
        S = pd.concat([seed_table(P[P.arm == lb], lb) for lb in labels], ignore_index=True)
        S.to_csv(out / "G6_regions.csv", index=False)
        tabs, decs = [], []
        for fam, sp in PAIRS.items():
            T, d = pair_tests(S, fam, sp["conv"], sp["mlp"]); tabs.append(T); decs.append(d)
        T = pd.concat(tabs, ignore_index=True); T.to_csv(out / "G6_tests.csv", index=False)
        DESC = descriptive_pairs(S, [("nom_h16_cv", "nom_h8", "Conv-16 so với MLP-8 (điểm cân bằng cũ)"), ("nom_h8_cv", "nom_h8", "Conv-8 so với MLP-8"),
                                     ("nom_h16_cv", "nom_h1", "Conv-16 so với MLP-1"), ("nom_h16", "nom_h8", "MLP-16 so với MLP-8 (tham chiếu G5)")])
        DESC.to_csv(out / "G6_descriptive_pairs.csv", index=False)
        IM = {fam: inter_median(P, sp["conv"], sp["mlp"]) for fam, sp in PAIRS.items()}
        for fam, df in IM.items():
            df.to_csv(out / f"G6_intersection_{fam}.csv", index=False)
        BY = S.groupby("arm").agg(N=("N", "first"), region=("region", "mean"), region_prec=("region_prec", "mean"), rmse_cm=("rmse_real", lambda v: 100 * np.nanmean(v)),
                                  comp_real=("comp_real", "mean"), grid_comp=("grid_comp", "mean")).reset_index()
        for col in ("region", "region_prec"):
            BY[col + "_per_seed"] = [";".join(map(str, S[S.arm == x].sort_values("seed")[col])) for x in BY.arm]
        par = {x["label"]: dict(params=x["params"], params_mlp=x["params_mlp"], channels=x["channels"]) for x in FZ if x.get("extractor") == "conv1d"}
        BY["params"] = [par.get(x, {}).get("params", np.nan) for x in BY.arm]
        BY.to_csv(out / "G6_by_arm.csv", index=False)
        dec = dict(decisions=decs, params=par, rule=dict(fly=FLY, prec_cm=100 * PREC_M, n_ep=N_EP, seeds=list(SEEDS), split=SPLIT, tc2_margin_cells=TC2_MARGIN, cell=CELL))
        json.dump(dec, open(out / "G6_decision.json", "w"), indent=1, ensure_ascii=False)
        figures(out, S, BY)
        xe = appendix_xeng(a.xeng_evals, FZ, out) if a.xeng_evals and Path(a.xeng_evals).exists() else None   # root/<pyb|mj>/<nhãn>/eval_e4.csv
        report(out, T, BY, DESC, IM, decs, par, xe)
        st.update(status="OK", primary=decs[0], secondary=decs[1], xengine=bool(xe is not None))
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G6 FAIL:", e)
    json.dump(st, open(out / "STATS_G6_STATUS.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("STATS G6:", st["status"], {k: v for k, v in st.items() if k not in ("stage", "status")})
    return 0 if st["status"] == "OK" else 1


def appendix_xeng(root, FZ, out):
    """Phụ lục C (mô tả, không kiểm định mới): cùng actor MLP N_H ∈ {1,2,4,8,12,16} trên pyb và mj, test_p8; root/<sim>/<nhãn>/eval_e4.csv.
    Câu hỏi: xu hướng theo N_H có giống cf không? Mỗi engine: vùng bay được, vùng chính xác, RMSE đo, completion TB lưới theo N_H;
    độ dốc completion TB lưới theo log2 N_H theo seed (như P2 của G5) với CI bootstrap. Thiếu nhãn → ghi 'THIẾU', không FAIL (phụ lục)."""
    rows, slopes = [], []
    for sim in ("pyb", "mj"):
        r, G = Path(root) / sim, {}
        for n in MLP_NS:
            lb = f"nom_h{n}"
            if not (r / lb / "eval_e4.csv").exists():
                rows.append(dict(sim=sim, arm=lb, N=n, status="THIẾU: chưa có eval_e4.csv")); continue
            try:
                P = load_label(r, lb, FZ, sims=(sim,)); S = seed_table(P, lb)
            except DataGateError as e:
                rows.append(dict(sim=sim, arm=lb, N=n, status=f"THIẾU: {e}")); continue
            rows.append(dict(sim=sim, arm=lb, N=n, region=S.region.mean(), region_prec=S.region_prec.mean(), rmse_cm=100 * np.nanmean(S.rmse_real),
                             grid_comp=S.grid_comp.mean(), status="ok"))
            G[n] = S.sort_values("seed").grid_comp.to_numpy()
        if len(G) >= 3:
            x = np.log2(sorted(G)); Y = np.array([G[n] for n in sorted(G)])
            b_ = np.array([np.polyfit(x, Y[:, i], 1)[0] for i in range(len(SEEDS))])
            m, lo, hi = boot_ci(b_); slopes.append(dict(sim=sim, slope=m, ci_lo=lo, ci_hi=hi, n_pos=int((b_ > 0).sum()), n_N=len(G), per_seed=";".join(f"{v:.3g}" for v in b_)))
    if not rows or all(r["status"] != "ok" for r in rows):
        return None
    X = pd.DataFrame(rows); X.to_csv(out / "G6_appendix_xengine.csv", index=False)
    SL = pd.DataFrame(slopes); SL.to_csv(out / "G6_appendix_slopes.csv", index=False)
    return dict(table=X, slopes=SL)


def figures(out, S, BY):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), constrained_layout=True)
    mlp = BY[~BY.arm.str.endswith("_cv")].sort_values("N"); cv = BY[BY.arm.str.endswith("_cv")]
    for ax, col, yl in ((axs[0], "region", "vùng bay được (ô /24)"), (axs[1], "region_prec", "vùng chính xác (ô /24)")):
        ax.plot(mlp.rmse_cm, mlp[col], color="#0072B2", marker="o", lw=1.4, label="MLP phẳng")
        for r in mlp.itertuples():
            ax.annotate(str(r.N), (r.rmse_cm, getattr(r, col)), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color="#0072B2")
        ax.scatter(cv.rmse_cm, cv[col], color="#D55E00", marker="s", s=34, zorder=3, label="Conv1D")
        for r in cv.itertuples():
            ax.annotate(f"C{r.N}", (r.rmse_cm, getattr(r, col)), textcoords="offset points", xytext=(4, -9), fontsize=6.5, color="#D55E00")
        ax.set_xlabel("RMSE đo (cm), ô (d=1, τ=30)"); ax.set_ylabel(yl)
    axs[0].legend(fontsize=7, frameon=False)
    fig.savefig(out / "G6_frontier.png", dpi=150); plt.close(fig)


def report(out, T, BY, DESC, IM, decs, par, xe):
    yn = lambda b: "ĐẠT" if b else "KHÔNG ĐẠT"
    L = ["# G6 · Conv1D vs MLP phẳng (test_p8, cf, ngân sách 1M, seed 100–104)", "",
         "| Nhánh | N_H | Vùng bay được | theo seed | Vùng chính xác (≤ 10 cm) | theo seed | RMSE đo | completion TB lưới | tham số |", "|---|---|---|---|---|---|---|---|---|"]
    for r in BY.sort_values(["N", "arm"]).itertuples():
        L.append(f"| {r.arm} | {r.N} | {r.region:.1f} | {r.region_per_seed} | {r.region_prec:.1f} | {r.region_prec_per_seed} | {r.rmse_cm:.2f} cm | {r.grid_comp:.3f} | "
                 f"{'' if not np.isfinite(r.params) else int(r.params)} |")
    for fam, nm in (("primary", "HỌ CHÍNH — Conv-16 vs MLP-16"), ("secondary", "HỌ PHỤ — Conv-8 vs MLP-8")):
        L += ["", f"## {nm}", "", "| Kiểm định | Ước lượng | CI 95 % | seed > 0 | p (nguồn) | p_Holm | kết luận |", "|---|---|---|---|---|---|---|"]
        for r in T[T.family == fam].itertuples():
            ph = "—" if not np.isfinite(r.p_holm) else f"{r.p_holm:.3g}"
            pt = "—" if not np.isfinite(r.p_test) else f"{r.p_test:.3g} ({r.p_source})"
            L.append(f"| {r.comparison} | {r.mean:+.3f} {r.unit} | [{r.ci_lo:+.3f}; {r.ci_hi:+.3f}] | {int(r.n_pos)}/{r.n_seeds} | {pt} | {ph} | {yn(r.confirmed)} |")
        d = next(x for x in decs if x["family"] == fam)
        L += ["", f"**Cách đọc (khóa trước): {d['reading_text']}** (TC1 {yn(d['TC1'])}, TC2 {yn(d['TC2'])}, TC3 {yn(d['TC3'])})"]
        im = IM[fam]
        L += [f"- Mô tả: trung vị RMSE_c trên giao ô bay được — {d['conv']}: {100 * np.nanmean(im.med_a):.2f} cm, {d['mlp']}: {100 * np.nanmean(im.med_b):.2f} cm "
              f"(số ô giao theo seed: {';'.join(map(str, im.n_cells))})."]
    L += ["", "## Mô tả: so với các điểm khác trên đường biên (không vào họ kiểm định)", "", "| a | b | chỉ số | TB | CI 95 % | seed > 0 |", "|---|---|---|---|---|---|"]
    for r in DESC.itertuples():
        L.append(f"| {r.a} | {r.b} | {r.metric} | {r.mean:+.3f} | [{r.ci_lo:+.3f}; {r.ci_hi:+.3f}] | {r.n_pos}/5 |")
    if par:
        L += ["", "Tham số (actor + critic): " + "; ".join(f"{k}: {v['params']} (MLP cùng N_H {v['params_mlp']}, {100 * (v['params'] / v['params_mlp'] - 1):+.1f} %, {v['channels']} kênh)" for k, v in par.items())]
    if xe is not None:
        L += ["", "## Phụ lục C · chéo engine (mô tả; test_p8)", "", "| engine | nhánh | vùng bay được | vùng chính xác | RMSE đo | completion TB lưới |", "|---|---|---|---|---|---|"]
        for r in xe["table"].itertuples():
            L.append(f"| {r.sim} | {r.arm} | " + (f"— | — | — | — ({r.status}) |" if r.status != "ok" else f"{r.region:.1f} | {r.region_prec:.1f} | {r.rmse_cm:.2f} cm | {r.grid_comp:.3f} |"))
        if len(xe["slopes"]):
            L += ["", "Độ dốc completion TB lưới theo log2 N_H (mỗi seed, như P2 của G5):", ""]
            for r in xe["slopes"].itertuples():
                L.append(f"- {r.sim}: {r.slope:+.3f} [{r.ci_lo:+.3f}; {r.ci_hi:+.3f}], {r.n_pos}/5 seed dương, {r.n_N} giá trị N_H")
    L += ["", "Ngân sách 1M cố định; Conv và MLP cùng cấu hình PPO B; MLP-h1/h8 = actor G3, MLP-h2/h4/h12/h16 = actor G5 (không train lại).", "",
          "![đường biên](G6_frontier.png)"]
    (out / "G6_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
