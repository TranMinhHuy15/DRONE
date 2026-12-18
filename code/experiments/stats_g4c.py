"""G4c (11/12 [SAU G4]): train đủ lịch LR (1M → 2M) có thu hẹp cái giá RMSE của N_H = 8 không, và lợi ích vùng bay được còn không?

python -m experiments.stats_g4c --evals <G4C>/eval --frozen <G4C_FROZEN.json> --out <thư mục>

Dữ liệu: test_p6 (split MỚI, mở một lần), cf, lưới 24 điểm × 30 tập, seed 100–104. Bốn nhãn, mỗi nhãn một thư mục eval:
  nom_h1_1M, nom_h8_1M : actor G3 (khớp G3_FROZEN)          nom_h1_2M, nom_h8_2M : cùng run G3 train tiếp tới 2M, chọn ckpt bằng
  đúng quy tắc SEL trên val (ứng viên 200k … 2M). Không có run/seed mới — 2M là CÙNG run được train tiếp.

QUY TẮC (khóa trước khi mở test_p6):
 cost(B) = rmse_c thật-đo (tập hoàn thành, điểm lưới actuator đo được) của nom_h8_B − nom_h1_B, theo seed.
 Họ chính (Holm 2 phép):
   C1 cost(1M) − cost(2M)                   > 0 ⇔ cái giá RMSE thu hẹp khi train đủ
   C2 vùng nom_h8_2M − vùng nom_h1_2M        > 0 ⇔ lợi ích vùng bay được còn ở 2M
   Mỗi phép XÁC NHẬN nếu: CI 95 % > 0, ≥ 4/5 seed dương, p_Holm < 0,05 (p = t một mẫu như G3/G3b/G4).
 Họ phụ (Holm 3 phép, báo cáo): S1 rmse nom_h8_2M − nom_h8_1M · S2 vùng nom_h8_2M − nom_h8_1M · S3 rmse nom_h8_2M − nom_h1_2M (cái giá còn lại).
 Kết luận ghi trong G4C_decision.json:
   C1 ✔ & C2 ✔ → "cái giá một phần do chưa hội tụ; lợi ích còn"   C1 ✘ & C2 ✔ → "cái giá không giảm khi train đủ; lợi ích còn"
   C2 ✘ → "lợi ích vùng bay được không còn rõ ở 2M" (báo cáo nguyên trạng).
Cổng: thiếu nhãn/seed/điểm/tập → FAIL; actor trong mỗi thư mục khác G4C_FROZEN → FAIL; dữ liệu không phải test_p6 → bỏ (không có → FAIL).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, boot_ci, holm, load_evals, per_seed
from experiments.stats_g1 import FLY, regions
from experiments.stats_g2 import arm_of
from experiments.stats_g3 import row
from xsim_core.conditions_e4 import ACT_GRID

N_EP = 30
SEEDS = (100, 101, 102, 103, 104)
LABELS = ("nom_h1_1M", "nom_h8_1M", "nom_h1_2M", "nom_h8_2M")
SPLIT = "test_p6"


def load_label(root, label, frozen):
    D, files, nd = load_evals(str(Path(root) / label))
    D = D[(D.group == SPLIT) & (D.target_sim == "cf") & D.cond.isin(ACT_GRID)]
    if not len(D):
        raise DataGateError(f"{label}: không có dữ liệu {SPLIT}")
    want = {a["policy_sha256"] for a in frozen if a["label"] == label}
    got = set(D.policy_sha256)
    if got != want:
        raise DataGateError(f"{label}: actor khác G4C_FROZEN ({len(got & want)}/{len(want)} khớp, lạ {sorted(got - want)[:2]})")
    P = per_seed(D)
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    P["arm"] = label
    R = regions(P, n_ep=N_EP)
    miss = [s for s in SEEDS if s not in set(R.seed)]
    if miss:
        raise DataGateError(f"{label}: lưới chưa đủ 24 điểm × {N_EP} tập cho seed {miss}")
    return R[R.seed.isin(SEEDS)].assign(label=label)


def by_seed(R, label, col):
    return R[R.label == label].set_index("seed")[col].reindex(SEEDS).to_numpy(float)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--frozen", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G4c")
    try:
        FZ = json.load(open(a.frozen))["actors"]
        R = pd.concat([load_label(a.evals, lb, FZ) for lb in LABELS], ignore_index=True)
        R.to_csv(out / "G4C_regions.csv", index=False)
        rm = {lb: by_seed(R, lb, "rmse_c_real") for lb in LABELS}; rg = {lb: by_seed(R, lb, "region") for lb in LABELS}
        if any(np.isnan(v).any() for v in rm.values()):
            raise DataGateError("rmse_c thật-đo thiếu (actor không hoàn thành tập nào ở điểm đo được)")
        s = list(SEEDS)
        cost1, cost2 = rm["nom_h8_1M"] - rm["nom_h1_1M"], rm["nom_h8_2M"] - rm["nom_h1_2M"]
        rows = [row("primary", "C1 cái giá RMSE thu hẹp: cost(1M) − cost(2M)", cost1 - cost2, s, "m"),
                row("primary", "C2 vùng: nom_h8_2M − nom_h1_2M", rg["nom_h8_2M"] - rg["nom_h1_2M"], s, "điểm"),
                row("secondary", "S1 rmse: nom_h8_2M − nom_h8_1M", rm["nom_h8_2M"] - rm["nom_h8_1M"], s, "m"),
                row("secondary", "S2 vùng: nom_h8_2M − nom_h8_1M", rg["nom_h8_2M"] - rg["nom_h8_1M"], s, "điểm"),
                row("secondary", "S3 cái giá còn lại: rmse nom_h8_2M − nom_h1_2M", cost2, s, "m")]
        T = pd.DataFrame(rows); T["p_holm"] = np.nan
        for fam, x in T.groupby("family"):
            T.loc[x.index, "p_holm"] = holm(x.p_test.to_numpy())
        T.to_csv(out / "G4C_tests.csv", index=False)
        ok = lambda r: bool(r.ci_lo > 0 and r.n_pos >= 4 and r.p_holm < 0.05)
        c1, c2 = ok(T.iloc[0]), ok(T.iloc[1])
        concl = ("cái giá một phần do chưa hội tụ; lợi ích còn" if c1 and c2 else
                 "cái giá không giảm rõ khi train đủ; lợi ích còn" if c2 else "lợi ích vùng bay được không còn rõ ở 2M")
        steps = {x["run"]: x.get("selected_step") for x in FZ if x["label"] == "nom_h8_2M" or x["label"] == "nom_h1_2M"}
        dec = dict(c1_cost_reduced=c1, c2_benefit_kept=c2, conclusion=concl, cost_1M_cm=float(100 * cost1.mean()), cost_2M_cm=float(100 * cost2.mean()),
                   selected_steps_2M=steps, rule=dict(fly=FLY, n_ep=N_EP, seeds=list(SEEDS), split=SPLIT))
        json.dump(dec, open(out / "G4C_decision.json", "w"), indent=1, ensure_ascii=False)
        report(out, R, T, dec); figure(out, R)
        st.update(status="OK", c1=c1, c2=c2, conclusion=concl)
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G4c FAIL:", e)
    json.dump(st, open(out / "STATS_G4C_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G4c:", st["status"], {k: v for k, v in st.items() if k not in ("stage", "status")})
    return 0 if st["status"] == "OK" else 1


def figure(out, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"nom_h1": "#0072B2", "nom_h8": "#E69F00"}
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), constrained_layout=True)
    for ax, col, lab, sc in ((axs[0], "region", "Vùng bay được (/24)", 1), (axs[1], "rmse_c_real", "RMSE thật-đo (cm)", 100)):
        for arm, mk in (("nom_h1", "o"), ("nom_h8", "s")):
            for s in SEEDS:
                y = [sc * R[(R.label == f"{arm}_{b}") & (R.seed == s)][col].iloc[0] for b in ("1M", "2M")]
                ax.plot([0, 1], y, color=COL[arm], alpha=0.35, lw=0.8, marker=mk, ms=3)
            m = [sc * R[R.label == f"{arm}_{b}"][col].mean() for b in ("1M", "2M")]
            ax.plot([0, 1], m, color=COL[arm], lw=2.2, marker=mk, label=arm)
        ax.set_xticks([0, 1], ["1M", "2M"]); ax.set_xlim(-0.3, 1.3); ax.set_ylabel(lab)
    axs[0].legend(frameon=False, fontsize=7)
    fig.savefig(out / "G4C_budget.png", dpi=150); plt.close(fig)


def report(out, R, T, dec):
    f = lambda r, v: f"{100 * v:+.2f} cm" if r.unit == "m" else f"{v:+.1f}"
    yn = lambda b: "XÁC NHẬN" if b else "KHÔNG XÁC NHẬN"
    L = ["# G4c · train đủ 2M: cái giá RMSE và lợi ích vùng bay được (test_p6, cf, 24 điểm × 30 tập, seed 100–104)", "",
         "| Nhãn | Vùng TB /24 | theo seed | rmse_c thật-đo TB | comp thật-đo |", "|---|---|---|---|---|"]
    for lb in LABELS:
        x = R[R.label == lb].sort_values("seed")
        L.append(f"| {lb} | {x.region.mean():.1f} | {';'.join(map(str, x.region))} | {100 * x.rmse_c_real.mean():.2f} cm | {x.comp_real_measured.mean():.3f} |")
    L += ["", "| Họ | So sánh | TB | CI 95 % | seed > 0 | p (nguồn) | p_Holm |", "|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {r.family} | {r.comparison} | {f(r, r.mean)} | [{f(r, r.ci_lo)}; {f(r, r.ci_hi)}] | {r.n_pos}/{r.n_seeds} | {r.p_test:.3g} ({r.p_source}) | {r.p_holm:.3g} |")
    L += ["", f"- C1 (cái giá thu hẹp): **{yn(dec['c1_cost_reduced'])}** — cái giá {dec['cost_1M_cm']:.2f} cm (1M) → {dec['cost_2M_cm']:.2f} cm (2M)",
          f"- C2 (lợi ích còn ở 2M): **{yn(dec['c2_benefit_kept'])}**", f"- Kết luận theo quy tắc: **{dec['conclusion']}**", "",
          "Bước được chọn (2M, quy tắc SEL trên val): " + ", ".join(f"{k[-4:]}={'h8' if '_h8_' in k else 'h1'}:{v}" for k, v in dec["selected_steps_2M"].items()), "",
          "1M và 2M là CÙNG run (train tiếp), không phải seed mới; test_p6 là dữ liệu đánh giá mới. 5 seed: phép dấu chính xác không thể cho p < 0,0625.",
          "", "![1M vs 2M](G4C_budget.png)"]
    (out / "G4C_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
