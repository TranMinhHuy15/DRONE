"""v3 figures, all from the frozen G5/G6 outputs. python scripts/make_figures_v3.py <g6res> <g5res>"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
ROOT = Path(__file__).resolve().parents[1]; plt.style.use(str(ROOT / "scripts" / "paper.mplstyle"))
G6, G5 = Path(sys.argv[1]), Path(sys.argv[2])
DEL, TAU = [0, 1, 2, 3], [0, 15, 30, 45, 60, 80]
CM = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#9ECAE1", "#2171B5", "#08306B"])
OI = dict(mlp="#0072B2", conv="#D55E00", ref="#E69F00")

def comp_grid(lb):
    D = pd.read_csv(G6 / "eval" / lb / "eval_e4.csv")
    g = D.groupby("cond").completed.mean()
    return np.array([[g[f"g_d{d}_t{t:02d}"] for t in TAU] for d in DEL])

def heat(ax, lb, title):
    M = comp_grid(lb)
    ax.imshow(M, cmap=CM, vmin=0, vmax=1, aspect="auto", origin="upper")
    for i in range(4):
        for j in range(6):
            fly = M[i, j] >= 0.9
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if M[i, j] > 0.55 else "black", fontweight="bold" if fly else "normal")
            if fly: ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#E69F00", lw=1.3))
    ax.plot(2, 1, marker="o", mfc="none", mec="#009E73", ms=9, mew=1.2)     # measured actuator (d=1, tau=30)
    ax.set_xticks(range(6)); ax.set_xticklabels(TAU); ax.set_yticks(range(4)); ax.set_yticklabels(DEL)
    ax.set_xlabel("time constant τ (ms)", fontsize=7.5, fontfamily="DejaVu Sans"); ax.grid(False); ax.set_title(title, fontsize=7.5)
    for s in ax.spines.values(): s.set_visible(True)
    return M

# ---- Fig. 1: three heatmaps (test_8, mean of 5 seeds)
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.0), constrained_layout=True)
for ax, (lb, t) in zip(axs, [("nom_h1", r"MLP, $N_H{=}1$"), ("nom_h16", r"MLP, $N_H{=}16$"), ("nom_h16_cv", r"Conv1D, $N_H{=}16$")]):
    heat(ax, lb, t)
axs[0].set_ylabel("delay $d$ (steps)")
fig.savefig(ROOT / "figures" / "fig_heat.pdf", pad_inches=0.08); plt.close(fig)

# ---- Fig. 2: (a) frontier, (b) window law
B = pd.read_csv(G6 / "STATS_G6" / "G6_by_arm.csv"); S = pd.read_csv(G6 / "STATS_G6" / "G6_regions.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axs[0]; mlp = B[~B.arm.str.endswith("_cv")].sort_values("N")
for lb in mlp.arm:
    s = S[S.arm == lb]; ax.scatter(100 * s.rmse_real, s.region, s=7, color=OI["mlp"], alpha=.35, lw=0)
ax.plot(mlp.rmse_cm, mlp.region, "-o", color=OI["mlp"], ms=4, label="MLP (flat history)")
OFF = {1: (4, -8), 2: (5, -7), 4: (5, -8), 8: (4, 3), 12: (4, 3), 16: (4, 3)}
for r in mlp.itertuples(): ax.annotate(f"{r.N}", (r.rmse_cm, r.region), textcoords="offset points", xytext=OFF[r.N], fontsize=6.5, color=OI["mlp"])
cv = B[B.arm.str.endswith("_cv")]
for lb in cv.arm:
    s = S[S.arm == lb]; ax.scatter(100 * s.rmse_real, s.region, s=7, color=OI["conv"], alpha=.35, lw=0, marker="s")
ax.scatter(cv.rmse_cm, cv.region, marker="s", s=24, color=OI["conv"], zorder=3, label="Conv1D (shared weights)")
for r in cv.itertuples(): ax.annotate(f"C{r.N}", (r.rmse_cm, r.region), textcoords="offset points", xytext=(-15, 3) if r.N == 16 else (6, -3), fontsize=6.5, color=OI["conv"], fontweight="bold")
ax.set_xlabel("RMSE at measured actuator (cm)"); ax.set_ylabel("flyable region (cells of 24)"); ax.set_title("(a) robustness vs. precision", fontsize=7.5)
ax.legend(loc="lower right", fontsize=6.5, bbox_to_anchor=(1.0, 0.02)); ax.grid(True, axis="both")
ax = axs[1]; W = pd.read_csv(G5 / "STATS_G5" / "G5_wstar.csv"); rng = np.random.default_rng(1)
cens = W.W_star.isna(); y = W.W_star.fillna(24.0).to_numpy(float)
ylog = np.log2(y); jit = rng.uniform(-.06, .06, len(W))
ax.scatter(W.T_eff_ms[~cens], ylog[~cens] + jit[~cens], s=14, color=OI["mlp"], zorder=3, label=r"smallest flyable $N_H$ ($W^\star$)")
ax.scatter(W.T_eff_ms[cens], np.full(cens.sum(), np.log2(24)) + jit[cens], s=14, marker="^", color="#7F7F7F", zorder=3, label=r"none flyable up to $N_H{=}16$")
ax.set_yticks([0, 1, 2, 3, 4, np.log2(24)]); ax.set_yticklabels(["1", "2", "4", "8", "16", ">16"])
ax.set_xlabel(r"effective latency $T_\mathrm{eff}=10\,d+\tau$ (ms)"); ax.set_ylabel(r"history length $N_H$"); ax.set_title(r"(b) required window grows with $T_\mathrm{eff}$", fontsize=7.5)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.2), fontsize=6.3, borderaxespad=0.3, handletextpad=0.3)
fig.savefig(ROOT / "figures" / "fig_frontier.pdf"); plt.close(fig)
print("ok")

# ---- cross-simulator figure (single column)
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]; sims = ["Crazyflow", "PyBullet", "MuJoCo"]; h1 = [8.8, 8.4, 8.6]; h8 = [13.8, 14.0, 13.8]; x = np.arange(3); w = .38
ax.bar(x - w/2, h1, w, color="#0072B2", label=r"$N_H{=}1$"); ax.bar(x + w/2, h8, w, color="#E69F00", label=r"$N_H{=}8$")
ax.set_xticks(x); ax.set_xticklabels(["CF", "PB", "MJ"]); ax.set_ylabel("flyable region (cells)"); ax.set_ylim(0, 19.5)
ax.legend(fontsize=6.3, ncol=2, loc="upper left"); ax.set_title("(a) validation, G4", fontsize=7.5)
ax = axs[1]; sl = [0.076, 0.078, 0.079]; lo = [0.064, 0.066, 0.066]; hi = [0.086, 0.089, 0.090]
ax.errorbar(x, sl, yerr=[np.array(sl) - lo, np.array(hi) - sl], fmt="o", color="#009E73", capsize=2, ms=4)
ax.set_xticks(x); ax.set_xticklabels(["CF", "PB", "MJ"]); ax.set_xlim(-.5, 2.5); ax.set_ylim(0.04, 0.11)
ax.set_ylabel(r"completion slope per $\log_2 N_H$"); ax.set_title("(b) slope (CF: G5)", fontsize=7.5)
fig.savefig(ROOT / "figures" / "fig_xsim.pdf", pad_inches=0.06); plt.close(fig)

# ---- post-hoc alpha figure (single column)
from scipy.stats import spearmanr
Wd = pd.read_csv(G5 / "STATS_G5" / "G5_wstar.csv").dropna(subset=["W_star"])
d = Wd.cond.str.extract(r"_d(\d)_")[0].astype(int); tau = Wd.cond.str.extract(r"_t(\d+)")[0].astype(int)
al = np.linspace(0, 3, 31); rho = [spearmanr(a * 10 * d + tau, np.log2(Wd.W_star))[0] for a in al]
fig, ax = plt.subplots(figsize=(3.5, 1.85), constrained_layout=True)
ax.plot(al, rho, color="#0072B2", lw=1.3); ax.scatter([0, 1, 2], [rho[0], rho[10], rho[20]], color="#D55E00", zorder=3, s=14)
ax.axvline(1.6, color="#7F7F7F", ls="--", lw=.8); ax.text(1.65, 0.40, "bootstrap lower\nbound of best $\\alpha$", fontsize=6.3, color="#555")
ax.set_xlabel(r"delay weight $\alpha$ in $T_\mathrm{eff}=\alpha\,10\,d+\tau$"); ax.set_ylabel(r"Spearman $\rho(T_\mathrm{eff},W^\star)$")
fig.savefig(ROOT / "figures" / "fig_alpha.pdf", pad_inches=0.06); plt.close(fig)
print([round(r,2) for r in (rho[0],rho[10],rho[20],rho[30])])
