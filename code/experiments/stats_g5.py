"""G5 (12/12 [SAU G4c]): quy luật độ dài lịch sử hành động theo độ chậm của motor — ngân sách CỐ ĐỊNH 1M (như G1/G3), cf.

python -m experiments.stats_g5 --evals <G5>/eval --frozen <G5_FROZEN.json> --out <thư mục>

Dữ liệu: test_p7 (split MỚI, mở một lần), lưới 24 điểm (d ∈ {0..3} bước × τ ∈ {0,15,30,45,60,80} ms) × 30 tập, seed 100–104.
Nhãn (mỗi nhãn một thư mục eval): nom_h1, nom_h2, nom_h4, nom_h8, nom_h12, nom_h16 (N_H = độ dài lịch sử; h1 và h8 = actor G3 1M,
các nhánh còn lại train mới 1M cùng cấu hình B, cùng quy tắc chọn ckpt).

Định nghĩa (khóa trước):
  T_eff(d, τ) = d·10 ms + τ          — "trễ hiệu dụng" của mô hình bậc nhất có trễ (FOPDT: thời gian chết + hằng số thời gian).
  W = N_H·10 ms                       — cửa sổ lịch sử.
  C[N, ô] = completion trung bình 5 seed; W*(ô) = N_H nhỏ nhất có C ≥ 0,9 (ô "có thông tin" = có ít nhất một N_H bay được).
  g_s(N)  = completion trung bình trên 24 ô của seed s (thước đo LIÊN TỤC, không ngưỡng — rút kinh nghiệm G4c).

QUY TẮC (khóa trước khi mở test_p7), họ chính Holm 2 phép:
  P1 QUY LUẬT CỬA SỔ: ρ_Spearman(T_eff, W*) trên các ô có thông tin > 0.
     CI 95 % và p một phía bằng bootstrap lấy lại seed (B = 10⁴, cùng mẫu seed cho mọi N_H). XÁC NHẬN nếu CI > 0 và p_Holm < 0,05.
  P2 LIỀU–ĐÁP ỨNG: β_s = độ dốc OLS của g_s(N) theo log2 N_H (completion tăng thêm mỗi lần GẤP ĐÔI lịch sử) theo seed; TB β_s > 0.
     XÁC NHẬN nếu CI > 0, ≥ 4/5 seed dương, p_Holm < 0,05 (t một mẫu như G3–G4c). (Độ dốc thay vì Spearman: Spearman 6 điểm
     dễ bằng đúng 1 ở mọi seed → t không xác định, chỉ còn phép dấu với sàn 0,0625.)
Mô tả (không vào Holm): vùng bay được (ngưỡng 0,9) theo N_H; RMSE thật-đo theo N_H (cái giá độ chính xác); tỉ số phủ
  k(ô) = W*·10 ms / T_eff (trung vị trên các ô có T_eff > 0 và W* > 1); N_H tốt nhất theo g_s; bản đồ W* trên lưới.
Cổng: thiếu nhãn/seed/điểm/tập → FAIL; actor khác G5_FROZEN → FAIL; dữ liệu không phải test_p7 → FAIL.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.stats_e4 import DataGateError, boot_ci, holm, load_evals, per_seed
from experiments.stats_g1 import FLY, regions
from experiments.stats_g2 import arm_of
from experiments.stats_g3 import p_test, row
from xsim_core.conditions_e4 import ACT_GRID, grid_point

N_EP = 30
SEEDS = (100, 101, 102, 103, 104)
NS = (1, 2, 4, 8, 12, 16)
SPLIT = "test_p7"
B = 10_000


def t_eff(cond):
    d, t = grid_point(cond)
    return 10.0 * d + float(t)


def load_label(root, n, frozen):
    lb = f"nom_h{n}"
    D, files, nd = load_evals(str(Path(root) / lb))
    D = D[(D.group == SPLIT) & (D.target_sim == "cf") & D.cond.isin(ACT_GRID)]
    if not len(D):
        raise DataGateError(f"{lb}: không có dữ liệu {SPLIT}")
    want = {a["policy_sha256"] for a in frozen if a["label"] == lb}
    got = set(D.policy_sha256)
    if got != want or len(want) != len(SEEDS):
        raise DataGateError(f"{lb}: actor khác G5_FROZEN ({len(got & want)}/{len(want)} khớp)")
    P = per_seed(D)
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    if set(P.h) != {n}:
        raise DataGateError(f"{lb}: actor có N_H {sorted(set(P.h))} ≠ {n}")
    P["arm"] = lb
    R = regions(P, n_ep=N_EP)
    miss = [s for s in SEEDS if s not in set(R.seed)]
    if miss:
        raise DataGateError(f"{lb}: lưới chưa đủ 24 điểm × {N_EP} tập cho seed {miss}")
    return P.assign(N=n), R.assign(N=n)


def wstar(C):
    """C: DataFrame index = N (tăng dần), cột = ô → Series W*(ô) (NaN nếu không N nào bay)."""
    out = {}
    for c in C.columns:
        ok = [n for n in C.index if C.loc[n, c] >= FLY]
        out[c] = float(min(ok)) if ok else np.nan
    return pd.Series(out)


def law_rho(comp, seeds):
    """comp: dict seed → DataFrame (N × ô). Trả (ρ, W*, số ô có thông tin)."""
    C = sum(comp[s] for s in seeds) / len(seeds)
    W = wstar(C)
    info = W.dropna()
    if len(info) < 4 or info.nunique() < 2:
        return np.nan, W, len(info)
    return float(spearmanr([t_eff(c) for c in info.index], info.values).correlation), W, len(info)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--frozen", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G5")
    try:
        FZ = json.load(open(a.frozen))["actors"]
        parts = [load_label(a.evals, n, FZ) for n in NS]
        P = pd.concat([p for p, _ in parts], ignore_index=True); R = pd.concat([r for _, r in parts], ignore_index=True)
        R.to_csv(out / "G5_regions.csv", index=False)
        comp = {s: P[P.seed == s].pivot_table(index="N", columns="cond", values="completion").reindex(index=list(NS), columns=list(ACT_GRID)) for s in SEEDS}
        if any(c.isna().any().any() for c in comp.values()):
            raise DataGateError("ma trận completion thiếu ô")
        # P1: quy luật cửa sổ (bootstrap seed)
        rho, W, n_info = law_rho(comp, SEEDS)
        rng = np.random.default_rng(0); bs = []
        for _ in range(B):
            r, _, _ = law_rho(comp, list(rng.choice(SEEDS, len(SEEDS), replace=True)))
            if np.isfinite(r): bs.append(r)
        bs = np.asarray(bs)
        ok_b = np.isfinite(rho) and len(bs) >= B // 2          # ρ không xác định (W* hằng / quá ít ô) → không xác nhận
        p1 = dict(family="primary", comparison="P1 quy luật cửa sổ: ρ(T_eff, W*)", unit="ρ", mean=rho if np.isfinite(rho) else 0.0,
                  ci_lo=float(np.percentile(bs, 2.5)) if ok_b else np.nan, ci_hi=float(np.percentile(bs, 97.5)) if ok_b else np.nan,
                  n_seeds=len(SEEDS), n_pos=np.nan, per_seed=f"{n_info} ô có thông tin; {len(bs)} mẫu bootstrap xác định",
                  seeds=";".join(map(str, SEEDS)), p_test=float(max((bs <= 0).mean(), 1.0 / len(bs))) if ok_b else 1.0,
                  p_source="bootstrap một phía", p_signflip=np.nan)
        # P2: liều–đáp ứng (thước đo liên tục)
        g = {s: comp[s].mean(axis=1) for s in SEEDS}
        x = np.log2(np.asarray(NS, float))
        rs = np.array([np.polyfit(x, g[s].values, 1)[0] for s in SEEDS], float)
        p2 = row("primary", "P2 liều–đáp ứng: độ dốc completion TB lưới / lần gấp đôi N_H", rs, list(SEEDS), "Δcomp")
        T = pd.DataFrame([p1, p2]); T["p_holm"] = holm(T.p_test.to_numpy())
        T.to_csv(out / "G5_tests.csv", index=False)
        c1 = bool(np.isfinite(T.iloc[0].ci_lo) and T.iloc[0].ci_lo > 0 and T.iloc[0].p_holm < 0.05)
        c2 = bool(T.iloc[1].ci_lo > 0 and T.iloc[1].n_pos >= 4 and T.iloc[1].p_holm < 0.05)
        # mô tả
        G = pd.DataFrame({s: g[s] for s in SEEDS}); G.index.name = "N"; G.to_csv(out / "G5_grid_mean_completion.csv")
        best = {int(s): int(g[s].idxmax()) for s in SEEDS}
        Wdf = pd.DataFrame(dict(cond=W.index, T_eff_ms=[t_eff(c) for c in W.index], W_star=W.values)); Wdf.to_csv(out / "G5_wstar.csv", index=False)
        kk = Wdf[(Wdf.T_eff_ms > 0) & (Wdf.W_star > 1)].dropna()
        k_med = float(np.median(10 * kk.W_star / kk.T_eff_ms)) if len(kk) else float("nan")
        S = R.groupby("N").agg(region=("region", "mean"), region_sd=("region", "std"), rmse_cm=("rmse_c_real", lambda v: 100 * np.nanmean(v)),
                               comp_measured=("comp_real_measured", "mean")).reset_index()
        S["region_per_seed"] = [";".join(map(str, R[R.N == n].sort_values("seed").region)) for n in S.N]
        S["grid_mean_comp"] = [float(G.loc[n].mean()) for n in S.N]
        S.to_csv(out / "G5_by_N.csv", index=False)
        dec = dict(p1_window_law=c1, p2_dose_response=c2, rho_law=float(rho) if np.isfinite(rho) else float('nan'), n_informative_cells=n_info, coverage_ratio_median=k_med, best_N_per_seed=best,
                   rule=dict(fly=FLY, n_ep=N_EP, seeds=list(SEEDS), Ns=list(NS), split=SPLIT, t_eff="10*d + tau (ms)", B=B))
        json.dump(dec, open(out / "G5_decision.json", "w"), indent=1, ensure_ascii=False)
        figures(out, W, G, S); report(out, T, S, Wdf, dec)
        st.update(status="OK", p1=c1, p2=c2, rho=round(rho, 3), k=round(k_med, 2) if np.isfinite(k_med) else None)
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G5 FAIL:", e)
    json.dump(st, open(out / "STATS_G5_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G5:", st["status"], {k: v for k, v in st.items() if k not in ("stage", "status")})
    return 0 if st["status"] == "OK" else 1


def figures(out, W, G, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    taus = [0, 15, 30, 45, 60, 80]
    M = np.full((4, 6), np.nan)
    for c, v in W.items():
        d, t = grid_point(c); M[d, taus.index(t)] = v
    fig, ax = plt.subplots(figsize=(3.6, 2.4), constrained_layout=True)
    im = ax.imshow(np.log2(M), cmap="Oranges", origin="lower", vmin=0, vmax=4)
    for i in range(4):
        for j in range(6):
            ax.text(j, i, "—" if np.isnan(M[i, j]) else f"{int(M[i, j])}", ha="center", va="center", fontsize=7,
                    color="white" if np.isfinite(M[i, j]) and M[i, j] >= 8 else "black")
    ax.set_xticks(range(6), taus); ax.set_yticks(range(4), range(4)); ax.set_xlabel("τ (ms)"); ax.set_ylabel("d (bước 10 ms)")
    ax.set_title("W* = N_H nhỏ nhất bay được (— : không N_H nào)", fontsize=7)
    fig.savefig(out / "G5_wstar_grid.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), constrained_layout=True)
    for s in G.columns:
        axs[0].plot(G.index, G[s], color="#E69F00", alpha=0.35, marker="o", ms=3, lw=0.8)
    axs[0].plot(G.index, G.mean(axis=1), color="#E69F00", lw=2.2, marker="o")
    axs[0].set_xscale("log", base=2); axs[0].set_xticks(list(G.index), list(G.index)); axs[0].set_xlabel("N_H"); axs[0].set_ylabel("completion TB lưới")
    axs[1].plot(S.N, S.rmse_cm, color="#0072B2", marker="s", lw=1.8)
    axs[1].set_xscale("log", base=2); axs[1].set_xticks(list(S.N), list(S.N)); axs[1].set_xlabel("N_H"); axs[1].set_ylabel("RMSE thật-đo (cm)")
    fig.savefig(out / "G5_dose.png", dpi=150); plt.close(fig)


def report(out, T, S, Wdf, dec):
    yn = lambda b: "XÁC NHẬN" if b else "KHÔNG XÁC NHẬN"
    L = ["# G5 · quy luật độ dài lịch sử theo độ chậm motor (test_p7, cf, ngân sách 1M, seed 100–104)", "",
         "| N_H | Vùng TB /24 | theo seed | completion TB lưới | RMSE thật-đo | comp ở điểm đo |", "|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.N} | {r.region:.1f} | {r.region_per_seed} | {r.grid_mean_comp:.3f} | {r.rmse_cm:.2f} cm | {r.comp_measured:.3f} |")
    L += ["", "| Họ | Kiểm định | Ước lượng | CI 95 % | seed > 0 | p (nguồn) | p_Holm |", "|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        npos = "—" if not np.isfinite(r.n_pos) else f"{int(r.n_pos)}/{r.n_seeds}"
        L.append(f"| {r.family} | {r.comparison} | {r.mean:+.3f} | [{r.ci_lo:+.3f}; {r.ci_hi:+.3f}] | {npos} | {r.p_test:.3g} ({r.p_source}) | {r.p_holm:.3g} |")
    L += ["", f"- P1 quy luật cửa sổ: **{yn(dec['p1_window_law'])}** (ρ = {dec['rho_law']:.2f}, {dec['n_informative_cells']} ô có thông tin)",
          f"- P2 liều–đáp ứng: **{yn(dec['p2_dose_response'])}**",
          f"- Tỉ số phủ trung vị k = W/T_eff = {dec['coverage_ratio_median']:.2f} (mô tả)", f"- N_H tốt nhất theo seed: {dec['best_N_per_seed']}", "",
          "| ô | T_eff (ms) | W* |", "|---|---|---|"] + [f"| {r.cond} | {r.T_eff_ms:.0f} | {'—' if not np.isfinite(r.W_star) else int(r.W_star)} |" for r in Wdf.itertuples()]
    L += ["", "Ngân sách cố định 1M cho mọi N_H (G4c: kết quả phụ thuộc ngân sách — không suy ra cho 2M). h1, h8 = actor G3; h2, h4, h12, h16 train mới.",
          "", "![W*](G5_wstar_grid.png)", "", "![liều](G5_dose.png)"]
    (out / "G5_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
