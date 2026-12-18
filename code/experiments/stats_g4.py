"""G4 (11/12 [SAU G3b]): thống kê cơ chế + chéo simulator + chẩn đoán RMSE. CHỈ dữ liệu validation (val, val_p4), không mở test nào.

python -m experiments.stats_g4 --probe <probe_r2.csv> --evals "<G4>/eval/*" --diag <diag_runs.csv> --out <thư mục>
       [--frozen <G3_FROZEN.json>,<G3B_FROZEN.json>]

QUY TẮC (khóa trước khi chạy G4; xem drone-rl-g4-plan):
 Họ M (cơ chế, Holm 2 phép), hiệu ghép theo seed 100–104 của R² probe (đặc trưng = lớp ẩn cuối, đích = resid = phần lệnh motor đang áp
   KHÔNG suy ra được tuyến tính từ a_{t−1}, phạm vi = gộp 24 điểm):
   M1 nom_h8 − nom_h1      M2 nom_h8 − nom_h8m
   CƠ CHẾ ĐƯỢC ỦNG HỘ nếu CẢ M1 và M2: CI 95 % > 0, ≥ 4/5 seed dương, p_Holm < 0,05.
   Mô tả: R² từ đầu vào (giới hạn thông tin tuyến tính có sẵn), R² đích "applied" và "gap", R² từng điểm lưới.
 Họ X (chéo simulator, Holm 2 phép), val_p4 20 tập/điểm, lưới 24 điểm, hiệu ghép seed vùng bay được nom_h8 − nom_h1:
   X1 trên pyb      X2 trên mj        (X0 trên cf = lặp lại trên val_p4, báo cáo, không vào Holm)
   LẶP LẠI ĐƯỢC nếu X1 và X2 đều: CI > 0, ≥ 4/5 seed dương, p_Holm < 0,05.
   Đồng nhất engine (mô tả, ngưỡng khóa trước): mỗi sim ∈ {pyb, mj} và mỗi nhánh, TB |completion_sim − completion_cf| trên 24 điểm ≤ 0,05
   VÀ CI 95 % của (vùng_sim − vùng_cf) nằm trong [−2; 2] điểm.
 D (chẩn đoán RMSE, chỉ log val đã có):
   D1 "chưa hội tụ" theo nhánh: RMSE_pad val ở checkpoint cuối < ở 800k với ≥ 4/5 seed VÀ trung vị mức giảm tương đối ≥ 10 %.
      nom_h8 chưa hội tụ → khuyến nghị G4c (train tiếp tới 2M, đúng hết lịch LR horizon 2M đã khai báo từ G0).
   D2 hiệu ghép seed nom_h8 − nom_h1 của da_rms, act_sat_frac, val rmse_c (mô tả, CI bootstrap; không vào Holm).
Cổng: thiếu actor/điểm/tập → FAIL; actor khác danh sách chốt (sha256) → FAIL.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, boot_ci, holm, load_evals, per_seed
from experiments.stats_g1 import FLY, regions
from experiments.stats_g2 import arm_of
from experiments.stats_g3 import p_test, row
from xsim_core.conditions_e4 import ACT_GRID

SEEDS = (100, 101, 102, 103, 104)
N_EP_X = 20
SIMS = ("pyb", "mj", "cf")
CONSIST_COMP, CONSIST_REGION = 0.05, 2.0
D1_FRAC, D1_MIN_POS = 0.10, 4


def paired_seed(df, a, b, col, key="arm"):
    A, B = df[df[key] == a].set_index("seed")[col], df[df[key] == b].set_index("seed")[col]
    s = [x for x in SEEDS if x in A.index and x in B.index]
    return np.array([A[x] - B[x] for x in s], float), s


def confirmed(r):
    return bool(r["ci_lo"] > 0 and r["n_pos"] >= 4 and r["p_holm"] < 0.05)


def holm_fam(rows):
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p_test.to_numpy()); return T


# ------------------------------------------------------------------------------------------------ M: probe
def probe_block(f):
    P = pd.read_csv(f)
    A = P[P.scope == "all"]
    need = {(arm, s) for arm in ("nom_h1", "nom_h8", "nom_h8m") for s in SEEDS}
    got = {(r.arm, int(r.seed)) for r in A.itertuples()}
    if not need <= got:
        raise DataGateError(f"probe thiếu actor: {sorted(need - got)[:5]}")
    H = A[(A.feature == "hidden") & (A.target == "resid")]
    rows = []
    for nm, b in (("M1 R² resid (lớp ẩn): nom_h8 − nom_h1", "nom_h1"), ("M2 R² resid (lớp ẩn): nom_h8 − nom_h8m", "nom_h8m")):
        d, s = paired_seed(H, "nom_h8", b, "r2"); rows.append(row("M", nm, d, s, "R²"))
    T = holm_fam(rows)
    S = A.groupby(["arm", "feature", "target"]).r2.agg(["mean", "std", lambda v: ";".join(f"{x:.3f}" for x in v)]).reset_index()
    S.columns = ["arm", "feature", "target", "mean", "sd", "per_seed"]
    C = P[(P.scope != "all") & (P.feature == "hidden") & (P.target == "resid")].groupby(["arm", "scope"]).r2.mean().unstack(0)
    return T, S, C, P


# ------------------------------------------------------------------------------------------------ X: cross-sim
def xsim_block(pattern, frozen):
    D, files, nd = load_evals(pattern)
    D = D[(D.group == "val_p4") & D.cond.isin(ACT_GRID)]
    if not len(D):
        raise DataGateError("không có dữ liệu val_p4 cho chéo simulator")
    if frozen:
        want = {a["policy_sha256"] for f in frozen for a in json.load(open(f))["actors"] if a["arm"] in ("nom_h1", "nom_h8")}
        got = set(D.policy_sha256)
        if not got <= want or len(got) != 10:
            raise DataGateError(f"actor chéo sim khác danh sách chốt: {len(got)} actor, lạ {sorted(got - want)[:2]}")
    P = per_seed(D)
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    P = P[P.arm.isin(["nom_h1", "nom_h8"])]
    R = []
    for sim in SIMS:
        Ps = P[P.target_sim == sim]
        miss = [f"{sim}/{arm}/s{s}" for arm in ("nom_h1", "nom_h8") for s in SEEDS if not ((Ps.arm == arm) & (Ps.seed == s)).any()]
        if miss:
            raise DataGateError(f"thiếu actor: {miss[:6]}")
        R.append(regions(Ps, n_ep=N_EP_X).assign(sim=sim))
    R = pd.concat(R, ignore_index=True)
    rows = []
    for sim, nm in (("pyb", "X1"), ("mj", "X2")):
        d, s = paired_seed(R[R.sim == sim], "nom_h8", "nom_h1", "region"); rows.append(row("X", f"{nm} vùng ({sim}): nom_h8 − nom_h1", d, s, "điểm"))
    T = holm_fam(rows)
    d, s = paired_seed(R[R.sim == "cf"], "nom_h8", "nom_h1", "region"); x0 = row("X0", "X0 vùng (cf, val_p4): nom_h8 − nom_h1", d, s, "điểm")
    # đồng nhất engine
    G = P.pivot_table(index=["arm", "seed", "cond"], columns="target_sim", values="completion").reset_index()
    cons = []
    for sim in ("pyb", "mj"):
        for arm in ("nom_h1", "nom_h8"):
            g = G[G.arm == arm]
            mad = float((g[sim] - g["cf"]).abs().mean())
            Rs = R[(R.arm == arm)].pivot(index="seed", columns="sim", values="region")
            dr = (Rs[sim] - Rs["cf"]).to_numpy(float); m, lo, hi = boot_ci(dr)
            cons.append(dict(sim=sim, arm=arm, mean_abs_dcomp=mad, dregion_mean=m, dregion_lo=lo, dregion_hi=hi,
                             consistent=bool(mad <= CONSIST_COMP and lo >= -CONSIST_REGION and hi <= CONSIST_REGION)))
    return T, x0, R, pd.DataFrame(cons), G


# ------------------------------------------------------------------------------------------------ D: diag
def diag_block(f):
    R = pd.read_csv(f)
    d1 = []
    for arm, x in R.groupby("arm"):
        x = x[x.seed.isin(SEEDS)]
        n_dec, med = int(x.decreasing_at_end.sum()), float(x.rel_drop_800k_last.median())
        d1.append(dict(arm=arm, n_seeds=len(x), n_decreasing=n_dec, median_rel_drop=med,
                       not_converged=bool(n_dec >= D1_MIN_POS and med >= D1_FRAC)))
    d2 = []
    for col, unit in (("da_rms", "lệnh"), ("act_sat_frac", "tỉ lệ"), ("val_rmse_c", "m")):
        d, s = paired_seed(R, "nom_h8", "nom_h1", col); m, lo, hi = boot_ci(d)
        d2.append(dict(metric=col, unit=unit, mean=m, ci_lo=lo, ci_hi=hi, n_pos=int((d > 0).sum()), n=len(d), per_seed=";".join(f"{v:.3g}" for v in d)))
    return pd.DataFrame(d1), pd.DataFrame(d2), R


def figures(out, C, R, G):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"nom_h1": "#0072B2", "nom_h8": "#E69F00", "nom_h8m": "#7F7F7F"}
    if C is not None and len(C):
        fig, axs = plt.subplots(1, len(C.columns), figsize=(3.2 * len(C.columns), 2.6), constrained_layout=True)
        for ax, arm in zip(np.atleast_1d(axs), C.columns):
            M = np.full((4, 6), np.nan)
            for cond, v in C[arm].items():
                d, t = int(cond[3]), int(cond[6:]); M[d, [0, 15, 30, 45, 60, 80].index(t)] = v
            im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues", origin="lower")
            for i in range(4):
                for j in range(6):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if M[i, j] > 0.6 else "black")
            ax.set_xticks(range(6), [0, 15, 30, 45, 60, 80]); ax.set_yticks(range(4), range(4)); ax.set_title(arm, fontsize=8)
            ax.set_xlabel("τ (ms)", fontsize=7); ax.set_ylabel("d (bước)", fontsize=7)
        fig.colorbar(im, ax=axs, shrink=0.8, label="R² resid (lớp ẩn)")
        fig.savefig(out / "G4_probe_grid.png", dpi=150); plt.close(fig)
    if R is not None and len(R):
        fig, ax = plt.subplots(figsize=(4.2, 2.6), constrained_layout=True)
        for k, arm in enumerate(("nom_h1", "nom_h8")):
            for j, sim in enumerate(SIMS):
                v = R[(R.arm == arm) & (R.sim == sim)].region.to_numpy()
                x = j + (k - 0.5) * 0.3
                ax.scatter(np.full(len(v), x), v, s=12, color=COL[arm], alpha=0.6, label=arm if j == 0 else None, marker="os"[k])
                ax.hlines(v.mean(), x - 0.12, x + 0.12, color="k", lw=1.2)
        ax.set_xticks(range(3), SIMS); ax.set_ylabel("Vùng bay được (/24, val_p4)"); ax.legend(frameon=False, fontsize=7)
        fig.savefig(out / "G4_xsim_regions.png", dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True); ap.add_argument("--evals", required=True); ap.add_argument("--diag", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--frozen", default="")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); st = dict(stage="G4")
    frozen = [f for f in a.frozen.split(",") if f]
    try:
        TM, SM, CM, PM = probe_block(a.probe)
        if frozen:
            want = {x["run"]: x["policy_sha256"] for f in frozen for x in json.load(open(f))["actors"]}
            bad = [r.run for r in PM.drop_duplicates("run").itertuples() if want.get(r.run) != r.policy_sha256]
            if bad:
                raise DataGateError(f"probe: actor khác danh sách chốt {bad[:3]}")
        TX, X0, RX, CX, GX = xsim_block(a.evals, frozen)
        D1, D2, DR = diag_block(a.diag)
        T = pd.concat([TM, TX, pd.DataFrame([X0])], ignore_index=True); T.to_csv(out / "G4_tests.csv", index=False)
        SM.to_csv(out / "G4_probe_summary.csv", index=False); CM.to_csv(out / "G4_probe_cells.csv")
        RX.to_csv(out / "G4_xsim_regions.csv", index=False); CX.to_csv(out / "G4_xsim_consistency.csv", index=False)
        D1.to_csv(out / "G4_diag_convergence.csv", index=False); D2.to_csv(out / "G4_diag_h8_minus_h1.csv", index=False)
        mech = bool(all(confirmed(r) for _, r in TM.iterrows()))
        rep = bool(all(confirmed(r) for _, r in TX.iterrows()))
        h8nc = bool(D1.set_index("arm").loc["nom_h8", "not_converged"]) if "nom_h8" in set(D1.arm) else False
        dec = dict(mechanism_supported=mech, xsim_replicated=rep, engine_consistent=bool(CX.consistent.all()),
                   h8_not_converged=h8nc, recommend_g4c=h8nc,
                   rule=dict(fly=FLY, n_ep_xsim=N_EP_X, seeds=list(SEEDS), consist=[CONSIST_COMP, CONSIST_REGION], d1=[D1_FRAC, D1_MIN_POS]))
        json.dump(dec, open(out / "G4_decision.json", "w"), indent=1)
        figures(out, CM, RX, GX)
        report(out, T, SM, CX, D1, D2, RX, dec)
        st.update(status="OK", **{k: dec[k] for k in ("mechanism_supported", "xsim_replicated", "engine_consistent", "recommend_g4c")})
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G4 FAIL:", e)
    json.dump(st, open(out / "STATS_G4_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G4:", st["status"], {k: v for k, v in st.items() if k not in ("stage", "status")})
    return 0 if st["status"] == "OK" else 1


def report(out, T, SM, CX, D1, D2, RX, dec):
    f = lambda r, v: f"{v:+.3f}" if r.unit == "R²" else f"{v:+.1f}"
    yn = lambda b: "CÓ" if b else "KHÔNG"
    L = ["# G4 · cơ chế + chéo simulator + chẩn đoán RMSE (chỉ validation, seed 100–104)", "",
         "## Kiểm định (khóa trước)", "", "| Họ | So sánh | TB | CI 95 % | seed > 0 | p (nguồn) | p_Holm |", "|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        ph = "—" if not np.isfinite(r.p_holm) else f"{r.p_holm:.3g}"
        L.append(f"| {r.family} | {r.comparison} | {f(r, r.mean)} | [{f(r, r.ci_lo)}; {f(r, r.ci_hi)}] | {r.n_pos}/{r.n_seeds} | {r.p_test:.3g} ({r.p_source}) | {ph} |")
    L += ["", f"- **Cơ chế (M1 và M2 đạt): {yn(dec['mechanism_supported'])}**",
          f"- **Lợi ích lặp lại trên pyb và mj (X1 và X2 đạt): {yn(dec['xsim_replicated'])}**",
          f"- Đồng nhất engine (ngưỡng |Δcomp| ≤ {CONSIST_COMP}, CI Δvùng ⊂ [−{CONSIST_REGION:.0f}; {CONSIST_REGION:.0f}]): {yn(dec['engine_consistent'])}",
          f"- nom_h8 chưa hội tụ ở 1M (D1) → khuyến nghị G4c: {yn(dec['recommend_g4c'])}", "",
          "## Probe: R² trung bình theo nhánh (gộp 24 điểm, tập test của probe)", "", "| Nhánh | Đặc trưng | Đích | R² TB | SD | theo seed |", "|---|---|---|---|---|---|"]
    for r in SM.itertuples():
        L.append(f"| {r.arm} | {r.feature} | {r.target} | {r.mean:.3f} | {r.sd:.3f} | {r.per_seed} |")
    L += ["", "![probe](G4_probe_grid.png)", "", "## Chéo simulator: vùng bay được (val_p4, 20 tập/điểm)", "",
          "| Sim | Nhánh | Vùng TB | theo seed |", "|---|---|---|---|"]
    for (sim, arm), x in RX.groupby(["sim", "arm"]):
        L.append(f"| {sim} | {arm} | {x.region.mean():.1f} | {';'.join(map(str, x.sort_values('seed').region))} |")
    L += ["", "| Sim | Nhánh | TB abs(comp − cf) | vùng − cf (CI) | đồng nhất |", "|---|---|---|---|---|"]
    for r in CX.itertuples():
        L.append(f"| {r.sim} | {r.arm} | {r.mean_abs_dcomp:.3f} | {r.dregion_mean:+.1f} [{r.dregion_lo:+.1f}; {r.dregion_hi:+.1f}] | {yn(r.consistent)} |")
    L += ["", "![xsim](G4_xsim_regions.png)", "", "## Chẩn đoán RMSE (log validation)", "",
          "| Nhánh | seed giảm RMSE 800k→cuối | trung vị mức giảm | chưa hội tụ |", "|---|---|---|---|"]
    for r in D1.itertuples():
        L.append(f"| {r.arm} | {r.n_decreasing}/{r.n_seeds} | {100 * r.median_rel_drop:.0f} % | {yn(r.not_converged)} |")
    L += ["", "| nom_h8 − nom_h1 | TB | CI 95 % | seed > 0 | theo seed |", "|---|---|---|---|---|"]
    for r in D2.itertuples():
        sc = 100 if r.unit == "m" else 1
        L.append(f"| {r.metric} | {sc * r.mean:+.3f} | [{sc * r.ci_lo:+.3f}; {sc * r.ci_hi:+.3f}] | {r.n_pos}/{r.n} | {r.per_seed} |")
    L += ["", "da_rms / act_sat_frac dương = nom_h8 giật hoặc bão hòa NHIỀU hơn (trái với giả thuyết 'bay rụt rè'). val_rmse_c tính bằng cm.",
          "", "5 seed: phép dấu chính xác không thể cho p < 0,0625; p_Holm dùng t một mẫu như G3/G3b."]
    (out / "G4_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
