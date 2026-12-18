"""Build every LaTeX table (tables/*.tex, booktabs, no vertical rules) from data/*.csv written by make_figures.py.

Usage:  python scripts/make_tables.py
Values that are not produced by this repository's G1-G3b runs (actuator identification, simulator motor models)
are listed in ACTUATOR below together with the file they were taken from.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D, T = ROOT / "data", ROOT / "tables"
T.mkdir(exist_ok=True)
NAME = {"nom_h1": r"$N_H{=}1$ (baseline)", "nom_h4": r"$N_H{=}4$", "nom_h8": r"$N_H{=}8$", "nom_h16": r"$N_H{=}16$",
        "nom_h8m": r"$N_H{=}8$, hover-filled", "nom_h1r": r"$N_H{=}1$ + rotor speed", "drm_h8": r"$N_H{=}8$ + measured DR",
        "oracle_slow_h8": r"$N_H{=}8$, slow-plant oracle", "dr_h1": r"$N_H{=}1$ + broad DR"}


def write(name, s):
    (T / f"{name}.tex").write_text(s, encoding="utf-8"); print("table", name)


def ms(x, f="{:.1f}", scale=1.0):
    x = np.asarray(x, float) * scale
    return (f + r"\,$\pm$\," + f).format(x.mean(), x.std(ddof=1)) if len(x) > 1 else f.format(x.mean())


# ------------------------------------------------------------------ Table I: actuator and simulators
ACTUATOR = [  # source: knowledge-base notebooks (kb v5.1), IDSIA dev-branch raw logs; Crazyflow cf21B_500 params.toml
    (r"Vehicle (identified)", r"1", "30", r"lag + delay, $R^2{=}0.93$"),
    (r"gym-pybullet-drones~\cite{panerati2021learning}", "0", "0", "instantaneous"),
    (r"MuJoCo-Drones-Gym~\cite{tayal2026mujocodrones}", "0", "0", "instantaneous"),
    (r"Crazyflow~\cite{schuck2026crazyflow}", "--", "57/62", "lag, rise/fall"),
]


def tab_actuator():
    rows = "\n".join(f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in ACTUATOR)
    write("tab_actuator", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Command-to-rotor-speed dynamics of the vehicle and default motor models of three simulators. One delay step is 10\,ms; --: no separate delay in the model.}
\label{tab:actuator}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccl@{}}
\toprule
Model & $d$ (steps) & $\tau$ (ms) & Form \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Table II: setup
def tab_setup(runs):
    t = runs[runs.stage.isin(["G3", "G3b"]) & (runs.steps >= 1_000_000)]
    hrs = f"{t.train_h.mean():.2f}"
    rows = [
        ("Simulator / engine", r"Crazyflow, first-principles, 1\,kHz physics"),
        ("Policy rate, episode", r"100\,Hz, 10\,s (1000 steps)"),
        ("Action", r"4 normalised motor commands $\in[-1,1]$"),
        ("Observation", r"$21 + 4N_H$ dims (Section~\ref{sec:obs})"),
        ("Reward weights", r"$\sigma_p{=}0.3$, $w_{\mathrm{up}}{=}0.1$, $w_\omega{=}0.005$, $w_{\Delta a}{=}0.05$"),
        ("Termination", r"$z<0.05$\,m, tilt $>80^\circ$, $\|\mathbf{e}_p\|>1$\,m"),
        ("Algorithm", r"PPO (Stable-Baselines3), MLP $64{\times}64$ (actor, critic)"),
        ("Rollout, batch, epochs", r"$4\times1024$ steps, 256, 10"),
        (r"$\gamma$, $\lambda_{\mathrm{GAE}}$, clip, target KL", r"0.99, 0.95, 0.2, 0.02"),
        ("Learning rate", r"$3{\times}10^{-4}$, linear decay over $2{\times}10^{6}$ steps"),
        ("Training budget", r"$10^6$ steps; checkpoints every $10^5$"),
        ("Wall-clock per run", hrs + r"\,h (2-core CPU)"),
    ]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    write("tab_setup", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Environment and training configuration shared by every arm.}
\label{tab:setup}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}p{2.55cm}p{5.6cm}@{}}
\toprule
Item & Value \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Table III: screening (G1, G2)
def tab_screening():
    g1, g2 = pd.read_csv(D / "g1_regions.csv"), pd.read_csv(D / "g2_regions.csv")
    rows = []
    for src, arm in (("G1", "nom_h1"), ("G1", "nom_h4"), ("G1", "nom_h8"), ("G1", "nom_h16"), ("G1", "oracle_slow_h8"),
                     ("G2", "nom_h8m"), ("G2", "nom_h1r"), ("G2", "drm_h8")):
        R = (g1 if src == "G1" else g2)
        x = R[(R.arm == arm) & R.seed.isin([0, 1])]
        rows.append(f"{src} & {NAME[arm]} & {';'.join(map(str, x.region))} & {x.region.mean():.1f} & {x.comp_real_measured.mean():.2f} & "
                    f"{x.comp_cf_native_d1.mean():.2f} & {x.comp_cf_native_d2.mean():.2f} & {100 * x.rmse_c_real.mean():.1f} \\\\")
    write("tab_screening", r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Screening on the validation split (seeds 0 and 1, 20 episodes per cell). Region: number of the 24 actuator cells with completion $\geq 0.9$.
Anchor columns give the completion rate at the measured actuator ($d{=}1$, $\tau{=}30$\,ms) and at the Crazyflow-native actuator ($\tau{=}60$\,ms, $d{=}1$ or 2).
RMSE is the tracking error of completed episodes at the measured actuator. CF: Crazyflow-native actuator.}
\label{tab:screening}
\begin{tabular}{@{}llcccccc@{}}
\toprule
Stage & Arm & Region per seed & Region $\uparrow$ & Measured & CF $d{=}1$ & CF $d{=}2$ & RMSE (cm) $\downarrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


# ------------------------------------------------------------------ Table IV: confirmation results
def tab_main():
    g3, g3b = pd.read_csv(D / "g3_regions.csv"), pd.read_csv(D / "g3b_regions.csv")
    out = []
    for split, R, arms in ((r"test$_4$ (G3)", g3, ["nom_h1", "nom_h8", "drm_h8", "oracle_slow_h8"]),
                           (r"test$_5$ (G3b)", g3b, ["nom_h1", "nom_h8m", "nom_h8"])):
        best = max(R[R.arm.isin(arms) & R.arm.str.startswith("nom")].groupby("arm").region.mean())
        for i, arm in enumerate(arms):
            x = R[R.arm == arm].sort_values("seed")
            reg = ms(x.region)
            if arm.startswith("nom") and np.isclose(x.region.mean(), best):
                reg = r"\textbf{" + reg + "}"
            out.append(f"{split if i == 0 else ''} & {NAME[arm]} & {';'.join(map(str, x.region))} & {reg} & {ms(x.comp_mean, '{:.3f}')} & "
                       f"{x.comp_real_measured.mean():.2f} & {x.comp_cf_native_d1.mean():.2f} & {x.comp_cf_native_d2.mean():.2f} & "
                       f"{ms(x.rmse_c_real, '{:.1f}', 100)} \\\\")
        out.append(r"\midrule")
    out = out[:-1]
    write("tab_main", r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Confirmation results on the locked test splits (seeds 100--104, 30 episodes per cell, 3600 episodes per arm).
Values are mean\,$\pm$\,standard deviation over the five training seeds. Bold: largest region among arms trained on the nominal plant.
Measured, CF $d{=}1$, CF $d{=}2$: completion rate at the three anchor actuators. RMSE at the measured actuator.
The $N_H{=}1$ and $N_H{=}8$ actors on test$_5$ are the G3 actors re-evaluated on new episodes.}
\label{tab:main}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Split & Arm & Region per seed & Region $\uparrow$ & Mean compl. $\uparrow$ & Measured & CF $d{=}1$ & CF $d{=}2$ & RMSE (cm) $\downarrow$ \\
\midrule
""" + "\n".join(out) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


# ------------------------------------------------------------------ Table V: hypothesis tests
LABEL = {
    "P1": ("H1", "Region", r"$N_H{=}8$ $-$ $N_H{=}1$"), "P2": ("H1", "Mean completion", r"$N_H{=}8$ $-$ $N_H{=}1$"),
    "P3": ("H1", "RMSE (cm)", r"$N_H{=}8$ $-$ $N_H{=}1$"),
    "Q1": ("H2", "Region", r"$N_H{=}8$ $-$ hover-filled"), "Q2": ("H2", "Mean completion", r"$N_H{=}8$ $-$ hover-filled"),
    "S1": ("H2-s", "Region", r"$N_H{=}8$ $-$ $N_H{=}1$"), "S2": ("H2-s", "Region", r"hover-filled $-$ $N_H{=}1$"),
    "S3": ("H2-s", "RMSE (cm)", r"$N_H{=}8$ $-$ hover-filled"),
}


def fmt(v, unit):
    if unit == "m":
        t = f"{100 * v:+.2f}"
    elif unit == "tỉ lệ":
        t = f"{v:+.3f}"
    else:
        t = f"{v:+.1f}"
    return "$" + t.replace("-", "-") + "$"


def pf(p):
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def tab_tests():
    rows = []
    for st, f in (("G3", "g3_tests.csv"), ("G3b", "g3b_tests.csv")):
        X = pd.read_csv(D / f)
        for _, r in X.iterrows():
            key = r.comparison.split()[0]
            if st == "G3" and r.family == "secondary":
                if "vùng" in r.comparison:
                    fam, met, cmp_ = "H1-s", "Region", r"DR $-$ $N_H{=}8$"
                elif "rmse" in r.comparison:
                    fam, met, cmp_ = "H1-s", "RMSE (cm)", r"DR $-$ $N_H{=}8$"
                else:
                    fam, met, cmp_ = "H1-s", r"Completion $d{=}2,\tau{=}60$", r"oracle $-$ $N_H{=}8$"
            else:
                fam, met, cmp_ = LABEL[key]
            p_h = r.p_holm
            ph = pf(p_h)
            if r.family == "primary" and met == "Region" and p_h < 0.05:
                ph = r"\textbf{" + ph + "}"
            rows.append(f"{st} & {fam} & {met} & {cmp_} & {fmt(r['mean'], r.unit)} & [{fmt(r.ci_lo, r.unit)}, {fmt(r.ci_hi, r.unit)}] & "
                        f"{int(r.n_pos)}/{int(r.n_seeds)} & {pf(r.p_test)} & {r.p_signflip:.4g} & {ph} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    write("tab_tests", r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Pre-registered paired comparisons over training seeds. $\Delta$: mean seed-wise difference; CI: 95\,\% bootstrap interval
($10^4$ resamples); $+$/$n$: seeds with a positive difference; $p_t$: one-sample $t$-test; $p_{\mathrm{sign}}$: exact sign-flip test
(minimum attainable value 0.0625 with five seeds); $p_{\mathrm{Holm}}$: Holm correction of $p_t$ within each family.
Families: H1, H2 primary (confirmatory); H1-s, H2-s secondary (reported). Bold: the registered confirmatory test (region) of each hypothesis.}
\label{tab:tests}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llllcccccc@{}}
\toprule
Stage & Family & Metric & Contrast & $\Delta$ & 95\,\% CI & $+$/$n$ & $p_t$ & $p_{\mathrm{sign}}$ & $p_{\mathrm{Holm}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


# ------------------------------------------------------------------ Table VI: cross-simulator anchors
SHORT = {"nom_h1": r"$N_H{=}1$", "nom_h8": r"$N_H{=}8$"}


def tab_xsim():
    X = pd.read_csv(D / "g3_xsim_anchors.csv"); g3 = pd.read_csv(D / "g3_regions.csv")
    cond = {"g_d1_t30": "comp_real_measured", "g_d1_t60": "comp_cf_native_d1", "g_d2_t60": "comp_cf_native_d2"}
    rows = []
    for arm in ("nom_h1", "nom_h8"):
        cf = g3[g3.arm == arm]
        cells = [f"{cf[c].mean():.2f}" for c in cond.values()]
        rows.append(f"{SHORT[arm]} & Crazyflow & " + " & ".join(cells) + f" & {100 * cf.rmse_c_real.mean():.1f} \\\\")
        for sim, sname in (("pyb", "PyBullet"), ("mj", "MuJoCo")):
            x = X[(X.arm == arm) & (X.target_sim == sim)].set_index("cond")
            col = "completion" if "completion" in x else x.columns[2]
            cells = [f"{x.loc[c, col]:.2f}" for c in cond]
            rm = x.loc["g_d1_t30"].filter(like="rmse").iloc[0]
            rows.append(f" & {sname} & " + " & ".join(cells) + f" & {100 * rm:.1f} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    write("tab_xsim", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Completion rate at the three anchor actuators when the same frozen actors (seeds 100--104) are executed in three simulators with matched vehicle and actuator parameters (test$_4$, 30 episodes per cell and seed). RMSE at the measured actuator.}
\label{tab:xsim}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
Arm & Sim. & Meas. & CF $d{=}1$ & CF $d{=}2$ & RMSE (cm) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def main():
    runs = pd.read_csv(D / "runs.csv")
    tab_actuator(); tab_setup(runs); tab_screening(); tab_main(); tab_tests(); tab_xsim()


if __name__ == "__main__":
    main()
