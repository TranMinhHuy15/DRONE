"""Generate every data figure of the paper (one PDF per figure, no multi-panel composites) and the CSV
files the tables are built from.

Usage:
    python scripts/make_figures.py --results <dir with G1/ G2/ G3/ G3b/ unpacked ket_qua_g*.zip>

Each figure is drawn at IEEE column width (3.5 in) or text width (7.16 in), 7-8 pt text,
Okabe-Ito colours with a fixed role per arm, and saved as a vector PDF in figures/.
No number in the paper is typed by hand: tables/*.tex are produced by make_tables.py from data/*.csv.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG, DATA = ROOT / "figures", ROOT / "data"
plt.style.use(str(ROOT / "scripts" / "paper.mplstyle"))
COL_W, TXT_W = 3.5, 7.16

# Okabe-Ito, one role per arm, identical in every figure
STYLE = {
    "nom_h1":         dict(c="#0072B2", m="o", ls="-",  lab=r"$N_H{=}1$ (baseline)"),
    "nom_h4":         dict(c="#56B4E9", m="v", ls="-",  lab=r"$N_H{=}4$"),
    "nom_h8":         dict(c="#E69F00", m="s", ls="-",  lab=r"$N_H{=}8$ (history)"),
    "nom_h16":        dict(c="#CC79A7", m="D", ls="-",  lab=r"$N_H{=}16$"),
    "nom_h8m":        dict(c="#7F7F7F", m="^", ls="--", lab=r"$N_H{=}8$, hover-filled"),
    "nom_h1r":        dict(c="#999999", m="x", ls=":",  lab=r"$N_H{=}1$ + rotor speed"),
    "drm_h8":         dict(c="#D55E00", m="P", ls="-",  lab=r"$N_H{=}8$ + measured-range DR"),
    "oracle_slow_h8": dict(c="#009E73", m="X", ls="-",  lab=r"$N_H{=}8$, trained on slow plant"),
}
DELAYS, TAUS = [0, 1, 2, 3], [0, 15, 30, 45, 60, 80]
ANCH = {"measured": (1, 30), "Crazyflow d1": (1, 60), "Crazyflow d2": (2, 60)}
CMAP = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#9ECAE1", "#2171B5", "#08306B"])


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); plt.close(fig); print("figure", name)


def load(results):
    R = {}
    for st in ("G1", "G2", "G3", "G3b"):
        d = Path(results) / st
        R[st] = dict(dir=d, regions=pd.read_csv(next(d.glob("STATS_*/*_regions.csv"))), grid=pd.read_csv(next(d.glob("STATS_*/*_grid.csv"))))
        t = list(d.glob("STATS_*/*_tests.csv"))
        if t:
            R[st]["tests"] = pd.read_csv(t[0])
    return R


# ---------------------------------------------------------------- figures
def fig_actuator_step():
    t = np.linspace(0, 0.30, 1201)
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for d in DELAYS:
        for tau in TAUS:
            td = t - 0.01 * d
            y = np.where(td < 0, 0.0, 1.0 if tau == 0 else 1 - np.exp(-np.clip(td, 0, None) / (tau / 1e3)))
            ax.plot(t * 1e3, y, color="#BDBDBD", lw=0.5, zorder=1)
    for (name, (d, tau)), c, ls in zip(ANCH.items(), ["#0072B2", "#E69F00", "#D55E00"], ["-", "--", ":"]):
        td = t - 0.01 * d
        y = np.where(td < 0, 0.0, 1 - np.exp(-np.clip(td, 0, None) / (tau / 1e3)))
        ax.plot(t * 1e3, y, color=c, ls=ls, lw=1.5, label=f"{name}: $d$={d}, $\\tau$={tau} ms", zorder=3)
    ax.set_xlabel("Time after command step (ms)"); ax.set_ylabel("Normalised rotor speed")
    ax.set_xlim(0, 300); ax.set_ylim(-0.02, 1.05); ax.legend(loc="lower right")
    save(fig, "fig_actuator_step")


def fig_grid(G, R, arm, name):
    M = G[G.arm == arm].pivot_table(index="delay", columns="tau_ms", values="completion").reindex(index=DELAYS, columns=TAUS).values
    reg = R[R.arm == arm].region
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    im = ax.imshow(M, vmin=0, vmax=1, cmap=CMAP, aspect="auto")
    for i in range(4):
        for k in range(6):
            v = M[i, k]
            fly = v >= 0.9
            ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, fontweight="bold" if fly else "normal",
                    color="white" if v > 0.6 else "black")
            if fly:   # flyable cell: orange outline + bold value (two channels besides fill colour)
                ax.add_patch(plt.Rectangle((k - .45, i - .45), 0.9, 0.9, fill=False, ec="#E69F00", lw=1.3))
    for (d, tau), mk in zip(ANCH.values(), ["o", "s", "D"]):
        ax.plot(TAUS.index(tau) - 0.33, d - 0.28, marker=mk, ms=3.2, mfc="white", mec="black", mew=0.6, ls="none")
    ax.set_xticks(range(6)); ax.set_xticklabels(TAUS); ax.set_yticks(range(4)); ax.set_yticklabels(DELAYS)
    ax.set_xlabel(r"Motor time constant $\tau$ (ms)"); ax.set_ylabel(r"Delay $d$ (10 ms steps)"); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("Completion rate", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.text(1.0, 1.02, f"flyable region {reg.mean():.1f}/24", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    save(fig, name)


def fig_nh_screening(R1):
    rows = []
    for arm, h in (("nom_h1", 1), ("nom_h4", 4), ("nom_h8", 8), ("nom_h16", 16)):
        x = R1[(R1.arm == arm) & (R1.seed.isin([0, 1]))]
        rows.append(dict(arm=arm, h=h, region=x.region.mean(), rmin=x.region.min(), rmax=x.region.max(), rmse=100 * x.rmse_c_real.mean(), seeds=list(x.region)))
    S = pd.DataFrame(rows); S.to_csv(DATA / "g1_nh_screening.csv", index=False)
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    xs = np.arange(len(S))
    for i, r in S.iterrows():
        st = STYLE[r.arm]
        for j, v in enumerate(r.seeds):
            ax.plot(i + (j - 0.5) * 0.12, v, marker=st["m"], color=st["c"], ls="none", ms=4)
        ax.plot([i - 0.22, i + 0.22], [r.region] * 2, color="black", lw=1.2)
        ax.text(i, r.rmax + 0.9, f"{r.rmse:.1f} cm", ha="center", fontsize=6.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"$N_H$={h}" for h in S.h]); ax.set_ylabel("Flyable region (of 24)")
    ax.set_ylim(0, 24); ax.set_xlim(-0.5, len(S) - 0.5)
    save(fig, "fig_nh_screening")


def fig_regions_seed(Rg, arms, name, ylim=(0, 24)):
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for i, arm in enumerate(arms):
        st = STYLE[arm]; x = Rg[Rg.arm == arm].sort_values("seed")
        off = np.linspace(-0.16, 0.16, len(x))
        ax.plot(i + off, x.region, marker=st["m"], color=st["c"], ls="none", ms=4)
        m = x.region.mean(); ax.plot([i - 0.25, i + 0.25], [m, m], color="black", lw=1.2)
        ax.text(i + 0.30, m, f"{m:.1f}", va="center", fontsize=7)
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([STYLE[a]["lab"] for a in arms], fontsize=6.5)
    ax.set_ylabel("Flyable region (of 24)"); ax.set_ylim(*ylim); ax.set_xlim(-0.5, len(arms) - 0.3)
    save(fig, name)


def fig_tradeoff(R3):
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for arm in ("nom_h1", "nom_h8", "drm_h8", "oracle_slow_h8"):
        st = STYLE[arm]; x = R3[R3.arm == arm]
        ax.plot(100 * x.rmse_c_real, x.region, marker=st["m"], color=st["c"], ls="none", ms=4.5, label=st["lab"])
        ax.plot(100 * x.rmse_c_real.mean(), x.region.mean(), marker=st["m"], mfc="white", mec=st["c"], mew=1.2, ms=8, ls="none")
    ax.set_xlabel("Tracking RMSE at measured actuator (cm)"); ax.set_ylabel("Flyable region (of 24)")
    ax.set_ylim(6, 22); ax.set_xlim(0, 19); ax.grid(True, axis="both")
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "fig_tradeoff")


def fig_drm_ckpt(dirG3):
    rows = []
    for rd in sorted((dirG3 / "runs").glob("track_*dr_act_meas_h8*")):
        s = json.load(open(rd / "select_ckpt.json"))
        for c in s["candidates"]:
            for p in c["per_point"]:
                rows.append(dict(seed=int(rd.name.split("_s")[-1]), step=c["step"], cond=p["cond"], comp=p["comp"], rmse=100 * p["rmse_pad"],
                                 selected=c["step"] == s["selected"]["step"]))
    D = pd.DataFrame(rows); D.to_csv(DATA / "g3_drm_ckpt.csv", index=False)
    lab = {"g_d1_t30": "$d$=1, $\\tau$=30 ms (measured)", "g_d1_t60": "$d$=1, $\\tau$=60 ms", "g_d2_t30": "$d$=2, $\\tau$=30 ms", "g_d2_t60": "$d$=2, $\\tau$=60 ms (slowest)"}
    cols = {"g_d1_t30": "#0072B2", "g_d1_t60": "#56B4E9", "g_d2_t30": "#CC79A7", "g_d2_t60": "#D55E00"}
    mks = {"g_d1_t30": "o", "g_d1_t60": "v", "g_d2_t30": "D", "g_d2_t60": "s"}
    for metric, ylab, name, ylim in (("comp", "Validation completion rate", "fig_drm_ckpt_completion", (0.5, 1.03)),
                                     ("rmse", "Validation RMSE$_{\\mathrm{pad}}$ (cm)", "fig_drm_ckpt_rmse", (0, None))):
        fig, ax = plt.subplots(figsize=(COL_W, 1.9))
        g = D.groupby(["cond", "step"])[metric].agg(["mean", "min", "max"]).reset_index()
        for cond in lab:
            x = g[g.cond == cond]
            ax.errorbar(x.step / 1e6, x["mean"], yerr=[x["mean"] - x["min"], x["max"] - x["mean"]], color=cols[cond], marker=mks[cond], ms=3.5,
                        capsize=2, lw=1.0, elinewidth=0.6, label=lab[cond])
        ax.set_xlabel("Training steps (millions)"); ax.set_ylabel(ylab); ax.set_ylim(*ylim)
        if metric == "comp":
            ax.legend(loc="lower left", fontsize=6)
        save(fig, name)


def fig_learning(dirG3):
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for arm, pat in (("nom_h1", "nominal_B"), ("nom_h8", "nominal_h8_B"), ("drm_h8", "dr_act_meas_h8_B"), ("oracle_slow_h8", "act_slow_h8_B")):
        st = STYLE[arm]; curves = []
        for rd in sorted((dirG3 / "runs").glob(f"track_cf_first_principles_{pat}_s*")):
            p = pd.read_csv(rd / "logs/seg000/progress.csv")[["time/total_timesteps", "rollout/ep_rew_mean"]].dropna()
            curves.append(p.set_index("time/total_timesteps")["rollout/ep_rew_mean"])
        C = pd.concat(curves, axis=1).sort_index().interpolate(limit_area="inside")
        m, lo, hi = C.mean(axis=1).rolling(5, min_periods=1).mean(), C.min(axis=1), C.max(axis=1)
        ax.fill_between(C.index / 1e6, lo, hi, color=st["c"], alpha=0.15, lw=0)
        ax.plot(C.index / 1e6, m, color=st["c"], ls=st["ls"], label=st["lab"])
    ax.set_xlabel("Training steps (millions)"); ax.set_ylabel("Mean episode return"); ax.set_xlim(0, 1.0)
    ax.legend(loc="lower right", fontsize=6)
    save(fig, "fig_learning")


def fig_consistency(R):
    split = {"G1": "val (G1)", "G2": "val (G2)", "G3": "test$_4$ (G3)", "G3b": "test$_5$ (G3b)"}
    own = {"G1": ["nom_h1", "nom_h8"], "G2": ["nom_h8m"], "G3": ["nom_h1", "nom_h8"], "G3b": ["nom_h1", "nom_h8", "nom_h8m"]}
    stages = list(split)
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for k, arm in enumerate(("nom_h1", "nom_h8m", "nom_h8")):
        st = STYLE[arm]; xs, ms, lo, hi = [], [], [], []
        for i, s in enumerate(stages):
            if arm in own[s]:
                x = R[s]["regions"]; x = x[x.arm == arm].region
                xs.append(i + (k - 1) * 0.1); ms.append(x.mean()); lo.append(x.mean() - x.min()); hi.append(x.max() - x.mean())
        ax.errorbar(xs, ms, yerr=[lo, hi], color=st["c"], marker=st["m"], ls=st["ls"], capsize=2, lw=1.0, label=st["lab"])
    ax.set_xticks(range(len(stages))); ax.set_xticklabels([split[s] for s in stages], fontsize=6.5)
    ax.set_ylabel("Flyable region (of 24)"); ax.set_ylim(6, 18); ax.legend(loc="upper left", fontsize=6, ncol=1)
    save(fig, "fig_consistency")


# ---------------------------------------------------------------- data for tables
def export(R):
    keep = ["arm", "seed", "region", "comp_mean", "comp_real_measured", "comp_cf_native_d1", "comp_cf_native_d2", "rmse_c_real"]
    for st in R:
        R[st]["regions"][keep].to_csv(DATA / f"{st.lower()}_regions.csv", index=False)
        if "tests" in R[st]:
            R[st]["tests"].to_csv(DATA / f"{st.lower()}_tests.csv", index=False)
    X = pd.read_csv(next((R["G3"]["dir"]).glob("STATS_*/G3_xsim_anchors.csv"))); X.to_csv(DATA / "g3_xsim_anchors.csv", index=False)
    runs = []
    for st in R:
        for rd in sorted((R[st]["dir"] / "runs").glob("track_*")):
            c = json.load(open(rd / "config.json")); r = json.load(open(rd / "result.json")); s = json.load(open(rd / "select_ckpt.json"))
            runs.append(dict(stage=st, run=rd.name, seed=c["seed"], cond=c["cond"], act_hist=c.get("act_hist", 1), hist_mode=c.get("hist_mode", "real"),
                             steps=r["meta"]["steps"], train_h=r["train_seconds"] / 3600, sel_step=s["selected"]["step"], learned_ok=s["learned_ok"],
                             parity=r["gate"]["export_parity"]))
    pd.DataFrame(runs).to_csv(DATA / "runs.csv", index=False)
    n = {}
    for st in R:
        n[st] = int(sum(len(pd.read_csv(f, usecols=["ep"])) for f in (R[st]["dir"] / "eval").glob("*/eval_e4.csv")))
    json.dump(n, open(DATA / "episode_counts.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
    FIG.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    R = load(a.results)
    fig_actuator_step()
    G3, R3 = R["G3"]["grid"], R["G3"]["regions"]
    for arm, nm in (("nom_h1", "fig_grid_nom_h1"), ("nom_h8", "fig_grid_nom_h8"), ("drm_h8", "fig_grid_drm_h8"), ("oracle_slow_h8", "fig_grid_oracle")):
        fig_grid(G3, R3, arm, nm)
    fig_grid(R["G3b"]["grid"], R["G3b"]["regions"], "nom_h8m", "fig_grid_nom_h8m")
    fig_nh_screening(R["G1"]["regions"])
    fig_regions_seed(R["G3b"]["regions"], ["nom_h1", "nom_h8m", "nom_h8"], "fig_regions_g3b")
    fig_tradeoff(R3)
    fig_drm_ckpt(R["G3"]["dir"])
    fig_learning(R["G3"]["dir"])
    fig_consistency(R)
    export(R)


if __name__ == "__main__":
    main()
