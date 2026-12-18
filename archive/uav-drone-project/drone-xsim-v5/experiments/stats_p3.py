"""Thống kê E3 (P3, protocol v1.3.1 §6–7) trên test_p3.

python -m experiments.stats_p3 --evals "<E3>/*/*" --out <thư mục> [--runs "<P3>/*,<P1>/track_cf_*_nominal_B_s*"] [--frozen P3_FROZEN.json]

Loss L ∈ {RMSE_pad, 1 − completion}; L nhỏ hơn là tốt hơn. Đơn vị = actor (train_cond, seed) nguồn cf; ghép cặp theo chỉ số seed.
- Họ chính (Holm 4 phép): ΔL = L(DR, P) − L(P1-cf nominal, P), P ∈ {act_slow, act_none}, hai loss.
- Họ phụ (Holm riêng): Gap_nom = L(nom, P) − L(oracle_P, P); L(DR, P) − L(oracle_P, P); chi phí danh định L(DR|oracle, P0) − L(nom, P0).
- Rec_DR(P) = [mean(L_nom − L_DR)] / [mean(L_nom − L_oracle)] — tỉ số các trung bình, bootstrap ghép cặp theo seed (cùng chỉ số seed cho
  tử và mẫu); chỉ "diễn giải được" khi CI 95 % của Gap_nom > 0 hoàn toàn; không cắt về [0, 1]; không kiểm định.
- p chính cho Holm = t một mẫu trên hiệu theo seed (như E2); khi t không xác định (phương sai 0) dùng p dấu chính xác; mọi hiệu = 0 → p = 1.
  p dấu ngẫu nhiên chính xác luôn báo kèm làm độ nhạy (n = 5 → p ≥ 0,0625).
- Lưới, chéo sim (pyb, mj = đo lặp của cùng 5 seed), standard, Mellinger: mô tả, CI không hiệu chỉnh.
Cổng dữ liệu: thiếu actor/điều kiện/tập → FAIL (không tính trên dữ liệu thiếu). Trạng thái ở STATS_P3_STATUS.json.
"""
import argparse, glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import (B, MAIN, SAT, DataGateError, boot_ci, holm, load_evals, per_seed, signflip_p, ttest_p)

ROLE = {"nominal": "nom", "act_slow": "oracle_slow", "act_none": "oracle_none", "dr_act_common": "dr"}
ORACLE = {"act_slow": "oracle_slow", "act_none": "oracle_none"}
ENDS = ("act_slow", "act_none")
MAIN_CONDS = ("nominal", "act_slow", "act_none")
GRID_EXTRA = ("act_d0_t60", "act_d2_t0")
SEEDS = (0, 1, 2, 3, 4)
N_P3, N_STD = 30, 9
LOSSES = {"rmse_pad": "rmse_pad", "fail": "L_fail"}   # L_fail = 1 − completion


def prep(D):
    D = D[D.method != "mellinger_cmd100"]
    P = per_seed(D)
    P = P[(P.src_sim == "cf") & (P.src_engine == MAIN["cf"])].copy()
    P["role"] = P.train_cond.map(ROLE)
    P["L_fail"] = 1.0 - P.completion
    return P[P.role.notna()]


def need(P, roles, sim, conds, group, n_ep, what):
    """Cổng: đủ 5 seed × điều kiện × số tập cho từng vai trò."""
    miss = []
    for r in roles:
        for c in conds:
            x = P[(P.role == r) & (P.target_sim == sim) & (P.target_engine == MAIN[sim]) & (P.cond == c) & (P.group == group)]
            got = set(x.seed)
            if got != set(SEEDS) or (x.n != n_ep).any():
                miss.append(f"{r}/{sim}/{c}/{group}: seed {sorted(got)}, tập {sorted(set(x.n))}")
    if miss:
        raise DataGateError(f"{what} thiếu: " + "; ".join(miss[:8]))


def cell(P, role, sim, cond, group):
    x = P[(P.role == role) & (P.target_sim == sim) & (P.target_engine == MAIN[sim]) & (P.cond == cond) & (P.group == group)]
    return x.set_index("seed").sort_index()


def paired(P, a, b, sim, cond_a, cond_b, group, loss):
    """Hiệu theo seed L(a, cond_a) − L(b, cond_b), ghép theo chỉ số seed."""
    A, Bb = cell(P, a, sim, cond_a, group), cell(P, b, sim, cond_b, group)
    s = sorted(set(A.index) & set(Bb.index))
    col = LOSSES[loss]
    d = A.loc[s, col].to_numpy() - Bb.loc[s, col].to_numpy()
    sat = max(A.loc[s, "sat_frac"].mean(), Bb.loc[s, "sat_frac"].mean())
    return np.asarray(d, float), s, sat


def row(name, family, d, seeds, sat, loss, **kw):
    m, lo, hi = boot_ci(d)
    usable = not (loss == "rmse_pad" and sat >= 0.9)
    pt, ps = ttest_p(d), signflip_p(d)
    # p cho Holm: t một mẫu; nếu t không xác định (phương sai 0, vd. mọi seed cùng lệch 3/30 tập rơi) → p dấu chính xác; mọi hiệu = 0 → 1
    p_test, p_src = (pt, "t") if np.isfinite(pt) else ((ps, "signflip") if np.isfinite(ps) else (1.0, "all_zero"))
    return dict(family=family, comparison=name, loss=loss, mean=m, ci_lo=lo, ci_hi=hi, n_seeds=len(d), seeds=";".join(map(str, seeds)),
                per_seed=";".join(f"{v:.4g}" for v in d), p_t=pt, p_signflip=ps, p_test=p_test, p_source=p_src, sat_frac_max=sat,
                rmse_usable=usable, **kw)


def add_holm(R):
    R = R.copy(); R["p_holm"] = np.nan
    for fam, x in R.groupby("family"):
        R.loc[x.index, "p_holm"] = holm(R.loc[x.index, "p_test"].to_numpy())
    return R


def recovery(P, sim, group, rng_seed=0):
    rows = []
    for c in ENDS:
        for loss, col in LOSSES.items():
            N, Dr, O = cell(P, "nom", sim, c, group), cell(P, "dr", sim, c, group), cell(P, ORACLE[c], sim, c, group)
            s = sorted(set(N.index) & set(Dr.index) & set(O.index))
            n, dr, o = (X.loc[s, col].to_numpy(float) for X in (N, Dr, O))
            num, den = n - dr, n - o
            rng = np.random.default_rng(rng_seed); I = rng.integers(0, len(s), (B, len(s)))
            bn, bd = num[I].mean(1), den[I].mean(1)
            g_lo, g_hi = np.percentile(bd, [2.5, 97.5])
            with np.errstate(divide="ignore", invalid="ignore"):
                br = bn / bd
            okb = bd > 0
            rec = float(num.mean() / den.mean()) if den.mean() != 0 else np.nan
            interp = bool(g_lo > 0)
            rows.append(dict(target_sim=sim, group=group, cond=c, loss=loss, gap_nom=float(den.mean()), gap_ci_lo=float(g_lo), gap_ci_hi=float(g_hi),
                             dr_gain=float(num.mean()), rec_dr=rec,
                             rec_ci_lo=float(np.percentile(br[okb], 2.5)) if okb.sum() > 100 else np.nan,
                             rec_ci_hi=float(np.percentile(br[okb], 97.5)) if okb.sum() > 100 else np.nan,
                             frac_boot_gap_le0=float(1 - okb.mean()), interpretable=interp, n_seeds=len(s),
                             note="" if interp else "không đo được: CI của Gap_nom không nằm hoàn toàn phía dương"))
    return pd.DataFrame(rows)


def describe(P, roles, sim, conds, group):
    rows = []
    for r in roles:
        for c in conds:
            x = cell(P, r, sim, c, group)
            if not len(x):
                continue
            for met in ("completion", "rmse_pad", "rmse_c", "ttf_median_failed", "sat_frac", "rmse_pre0"):
                m, lo, hi = boot_ci(x[met].to_numpy())
                rows.append(dict(target_sim=sim, group=group, cond=c, role=r, metric=met, mean=m, ci_lo=lo, ci_hi=hi,
                                 n_seeds=int(x[met].notna().sum()), n_fail_total=int(x.n_fail.sum())))
    return rows


def diff_rows(P, sim, conds, group, block):
    rows = []
    for c in conds:
        for loss in LOSSES:
            d, s, sat = paired(P, "dr", "nom", sim, c, c, group, loss)
            if len(d):
                rows.append(row(f"DR − nom @ {c}", block, d, s, sat, loss, target_sim=sim, group=group, cond=c))
    return rows


def learned_flags(run_patterns):
    out = {}
    for pat in [p for p in run_patterns.split(",") if p]:
        for d in glob.glob(pat):
            f = Path(d) / "select_ckpt.json"
            if f.exists():
                j = json.load(open(f)); out[Path(d).name] = dict(learned_ok=j.get("learned_ok"), step=(j.get("selected") or {}).get("step"))
    return out


def check_frozen(D, frozen):
    """Actor trong dữ liệu E3 phải đúng là actor đã chốt TRƯỚC khi mở test_p3 (sha256 policy)."""
    F = json.load(open(frozen))
    want = {a["policy_sha256"] for a in F["actors"]}   # so theo sha256 (tên run trong meta actor có thể khác tên thư mục)
    got = set(D[D.method != "mellinger_cmd100"].policy_sha256)
    bad, extra = sorted(want - got), sorted(got - want)
    if bad or extra:
        raise DataGateError(f"actor E3 khác danh sách chốt: thiếu {[b[:12] for b in bad[:5]]}, thừa {[e[:12] for e in extra[:5]]}")
    return len(want)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=""); ap.add_argument("--frozen", default="")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    status = dict(protocol="v1.3.1", evals=a.evals)
    try:
        D, files, n_dup = load_evals(a.evals)
        if not len(D):
            raise DataGateError("không có dữ liệu E3")
        status.update(n_files=len(files), n_rows=len(D), n_dup_dropped=n_dup)
        if a.frozen:
            status["frozen_actors"] = check_frozen(D, a.frozen)
        P = prep(D)
        roles4 = ("nom", "oracle_slow", "oracle_none", "dr")
        need(P, roles4, "cf", MAIN_CONDS, "test_p3", N_P3, "E3 chính")
        P.to_csv(out / "P3_per_seed.csv", index=False)

        prim = []
        for c in ENDS:
            for loss in LOSSES:
                d, s, sat = paired(P, "dr", "nom", "cf", c, c, "test_p3", loss)
                prim.append(row(f"DR − nom @ {c}", "primary", d, s, sat, loss, target_sim="cf", group="test_p3", cond=c))
        sec = []
        for c in ENDS:
            for loss in LOSSES:
                d, s, sat = paired(P, "nom", ORACLE[c], "cf", c, c, "test_p3", loss)
                sec.append(row(f"Gap_nom = nom − {ORACLE[c]} @ {c}", "secondary", d, s, sat, loss, target_sim="cf", group="test_p3", cond=c))
                d, s, sat = paired(P, "dr", ORACLE[c], "cf", c, c, "test_p3", loss)
                sec.append(row(f"DR − {ORACLE[c]} @ {c}", "secondary", d, s, sat, loss, target_sim="cf", group="test_p3", cond=c))
        for r in ("dr", "oracle_slow", "oracle_none"):
            for loss in LOSSES:
                d, s, sat = paired(P, r, "nom", "cf", "nominal", "nominal", "test_p3", loss)
                sec.append(row(f"chi phí danh định {r} − nom @ nominal", "secondary", d, s, sat, loss, target_sim="cf", group="test_p3", cond="nominal"))
        R = add_holm(pd.DataFrame(prim + sec))
        R.to_csv(out / "P3_tests.csv", index=False)
        REC = [recovery(P, "cf", "test_p3")]

        desc, extra, blocks = describe(P, roles4, "cf", MAIN_CONDS, "test_p3"), [], {}
        try:
            need(P, ("nom", "dr"), "cf", GRID_EXTRA, "test_p3", N_P3, "E3 lưới")
            desc += describe(P, ("nom", "dr"), "cf", GRID_EXTRA, "test_p3"); extra += diff_rows(P, "cf", GRID_EXTRA, "test_p3", "grid"); blocks["grid"] = "OK"
        except DataGateError as e:
            blocks["grid"] = f"FAIL: {e}"
        for sim in ("pyb", "mj"):
            try:
                need(P, roles4, sim, MAIN_CONDS, "test_p3", N_P3, f"E3 chéo sim {sim}")
                desc += describe(P, roles4, sim, MAIN_CONDS, "test_p3"); extra += diff_rows(P, sim, ENDS, "test_p3", f"xsim_{sim}")
                REC.append(recovery(P, sim, "test_p3")); blocks[f"xsim_{sim}"] = "OK"
            except DataGateError as e:
                blocks[f"xsim_{sim}"] = f"FAIL: {e}"
        try:
            need(P, roles4, "cf", MAIN_CONDS, "standard", N_STD, "E3 standard")
            desc += describe(P, roles4, "cf", MAIN_CONDS, "standard"); extra += diff_rows(P, "cf", ENDS, "standard", "standard"); blocks["standard"] = "OK"
        except DataGateError as e:
            blocks["standard"] = f"FAIL: {e}"
        pd.DataFrame(desc).to_csv(out / "P3_describe.csv", index=False)
        pd.DataFrame(extra).to_csv(out / "P3_descriptive_diffs.csv", index=False)
        REC = pd.concat(REC, ignore_index=True); REC.to_csv(out / "P3_recovery.csv", index=False)
        M = D[D.method == "mellinger_cmd100"]
        if len(M):
            MS = M.groupby(["target_sim", "cond", "group"]).agg(n=("completed", "size"), completion=("completed", "mean"), rmse_pad=("rmse_pad", "mean"),
                                                               rmse_c=("rmse_c", "mean")).reset_index()
            MS.to_csv(out / "P3_mellinger.csv", index=False); blocks["mellinger"] = f"OK ({len(M)} tập)"
        else:
            blocks["mellinger"] = "NO_DATA"
        flags = learned_flags(a.runs) if a.runs else {}
        nl = sorted(k for k, v in flags.items() if v["learned_ok"] is False)
        status.update(status="OK", blocks=blocks, not_learned=nl, n_runs_flagged=len(flags))
        report(out, R, REC, blocks, nl)
    except DataGateError as e:
        status.update(status="FAIL", error=str(e))
        print("STATS P3 FAIL:", e)
    json.dump(status, open(out / "STATS_P3_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS P3:", status["status"], "|", status.get("blocks", ""))
    return 0 if status["status"] == "OK" else 1


def report(out, R, REC, blocks, nl):
    f = lambda v, k=100: "—" if not np.isfinite(v) else f"{v * k:+.2f}"
    L = ["# E3 · P3 trên test_p3 (protocol v1.3.1)", "",
         "Đơn vị: seed (5). RMSE_pad tính bằng cm; 1 − completion tính bằng điểm % . Hiệu âm = DR/oracle tốt hơn nominal.", "",
         "## Họ chính (Holm 4 phép)", "", "| So sánh | Loss | Trung bình | CI 95 % | p (nguồn) | p_Holm | p dấu (độ nhạy) | RMSE dùng được |", "|---|---|---|---|---|---|---|---|"]
    for _, r in R[R.family == "primary"].iterrows():
        L.append(f"| {r.comparison} | {r.loss} | {f(r['mean'])} | [{f(r.ci_lo)}; {f(r.ci_hi)}] | {r.p_test:.3g} ({r.p_source}) | {r.p_holm:.3g} | {r.p_signflip:.3g} | {r.rmse_usable} |")
    L += ["", "## Họ phụ (Holm riêng)", "", "| So sánh | Loss | Trung bình | CI 95 % | p_Holm |", "|---|---|---|---|---|"]
    for _, r in R[R.family == "secondary"].iterrows():
        L.append(f"| {r.comparison} | {r.loss} | {f(r['mean'])} | [{f(r.ci_lo)}; {f(r.ci_hi)}] | {r.p_holm:.3g} |")
    L += ["", "## Rec_DR (không kiểm định; chỉ diễn giải khi CI Gap_nom > 0)", "",
          "| Sim | P | Loss | Gap_nom [CI] | Rec_DR [CI] | Diễn giải được |", "|---|---|---|---|---|---|"]
    for _, r in REC.iterrows():
        rec = "—" if not np.isfinite(r.rec_dr) else f"{r.rec_dr:.2f} [{r.rec_ci_lo:.2f}; {r.rec_ci_hi:.2f}]"
        L.append(f"| {r.target_sim} | {r.cond} | {r.loss} | {f(r.gap_nom)} [{f(r.gap_ci_lo)}; {f(r.gap_ci_hi)}] | {rec} | {r.interpretable} |")
    L += ["", "pyb, mj: đánh giá lặp của cùng 5 seed huấn luyện cf — mô tả, không phải bằng chứng độc lập.", "",
          f"Khối mô tả: {blocks}", f"Run chưa đạt ngưỡng học (giữ trong mọi phân tích, gắn cờ): {nl or 'không có'}",
          "", "Với 5 seed: báo hiệu ứng và CI; phép dấu không thể cho p < 0,0625."]
    (out / "P3_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
