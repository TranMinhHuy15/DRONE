"""G1 (sàng lọc, định hướng 07/12 [SAU E3]): lịch sử action có làm VÙNG BAY ĐƯỢC rộng hơn không — chỉ trên val_p4, không chạm test.

python -m experiments.stats_g1 --evals "<G1>/eval/*" --out <thư mục> [--freeze <G1_NH_STAR.json>]

Đơn vị: seed huấn luyện. Nhánh (arm) = (method, train_cond): nom_h1 (P1 cũ), nom_h4/h8/h16 (mới), dr_h1 (P3 cũ), oracle_slow_h* (mới).
Vùng bay được của một actor = số điểm trong lưới 24 điểm (conditions_e4.ACT_GRID) có completion ≥ 0,9 trên 20 tập val_p4.

QUY TẮC CHỌN N_H* (khóa trước khi chạy, chỉ dùng nhánh nominal, seed 0–1):
  1) Ứng viên N_H ∈ {4, 8, 16} hợp lệ nếu tại điểm thật-đo g_d1_t30 (= danh định): completion TB ≥ 0,95 và rmse_c TB ≤ rmse_c TB của nom_h1 (seed 0–1) + 1,0 cm.
  2) N_H* = ứng viên hợp lệ có vùng bay được TB lớn nhất; bằng nhau → N_H nhỏ hơn. Không ứng viên nào hợp lệ → lấy vùng lớn nhất trong cả ba, gắn cờ.
  3) Sàng lọc H1 ĐẠT nếu ở CẢ hai seed (ghép theo seed): vùng(N_H*) ≥ vùng(nom_h1) + 2 điểm.
Cổng khả thi (báo cáo, chưa dùng để so ở G1): một điểm là "khả thi" nếu oracle biết đúng plant đạt ≥ 0,95 — G1 chỉ có oracle tại g_d2_t60.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.stats_e4 import DataGateError, load_evals, per_seed
from xsim_core.conditions_e4 import ACT_GRID, ACT_GRID_DELAYS, ACT_GRID_TAUS_MS, ANCHORS, grid_point

N_EP = 20
FLY = 0.9
CANDS = (4, 8, 16)
SCREEN_SEEDS = (0, 1)
MARGIN_PTS = 2
RMSE_TOL = 0.01


def arm_of(method, train_cond):
    h = int(method.split("_h")[1]) if "_h" in method else 1
    role = {"nominal": "nom", "dr_act_common": "dr", "act_slow": "oracle_slow", "act_none": "oracle_none"}.get(train_cond, train_cond)
    return f"{role}_h{h}", role, h


def load(pattern):
    D, files, n_dup = load_evals(pattern)
    D = D[(D.group == "val_p4") & (D.cond.isin(ACT_GRID)) & (D.method != "mellinger_cmd100")]
    if not len(D):
        raise DataGateError("không có dữ liệu val_p4 trên lưới")
    P = per_seed(D)
    P = P[(P.target_sim == "cf")].copy()
    P[["arm", "role", "h"]] = P.apply(lambda r: pd.Series(arm_of(r.method, r.train_cond)), axis=1)
    return P, len(files), n_dup


def regions(P, n_ep=N_EP):   # G3: test_p4 dùng 30 tập/điểm
    rows, bad = [], []
    for (arm, seed), x in P.groupby(["arm", "seed"]):
        got = set(x.cond)
        if got != set(ACT_GRID) or (x.n != n_ep).any():
            if arm.startswith(("nom", "dr")):
                bad.append(f"{arm}/s{seed}: {len(got)}/24 điểm, tập {sorted(set(x.n))}")
            continue
        a = x.set_index("cond")
        rows.append(dict(arm=arm, role=x.role.iloc[0], h=int(x.h.iloc[0]), seed=int(seed), region=int((a.completion >= FLY).sum()),
                         comp_mean=float(a.completion.mean()),
                         **{f"comp_{k}": float(a.loc[c, "completion"]) for k, c in ANCHORS.items()},
                         rmse_c_real=float(a.loc[ANCHORS["real_measured"], "rmse_c"]), rmse_pad_real=float(a.loc[ANCHORS["real_measured"], "rmse_pad"])))
    if bad:
        raise DataGateError("lưới chưa đủ: " + "; ".join(bad[:6]))
    return pd.DataFrame(rows)


def decide(R):
    base = R[(R.arm == "nom_h1") & R.seed.isin(SCREEN_SEEDS)].set_index("seed")
    if set(base.index) != set(SCREEN_SEEDS):
        raise DataGateError("thiếu nom_h1 seed 0–1")
    rows = []
    for h in CANDS:
        x = R[(R.arm == f"nom_h{h}") & R.seed.isin(SCREEN_SEEDS)].set_index("seed")
        if set(x.index) != set(SCREEN_SEEDS):
            raise DataGateError(f"thiếu nom_h{h} seed 0–1")
        valid = bool(x.comp_real_measured.mean() >= 0.95 and x.rmse_c_real.mean() <= base.rmse_c_real.mean() + RMSE_TOL)
        rows.append(dict(h=h, region_mean=float(x.region.mean()), valid=valid, comp_real=float(x.comp_real_measured.mean()),
                         rmse_c_real_cm=100 * float(x.rmse_c_real.mean()), d_region=[int(x.loc[s, "region"] - base.loc[s, "region"]) for s in SCREEN_SEEDS]))
    C = pd.DataFrame(rows)
    pool = C[C.valid] if C.valid.any() else C
    best = pool.sort_values(["region_mean", "h"], ascending=[False, True]).iloc[0]
    passed = all(d >= MARGIN_PTS for d in best.d_region)
    return dict(n_h_star=int(best.h), valid_any=bool(C.valid.any()), h1_screen_pass=bool(passed),
                base_region=[int(base.loc[s, "region"]) for s in SCREEN_SEEDS], base_rmse_c_real_cm=100 * float(base.rmse_c_real.mean()),
                candidates=C.to_dict("records"),
                rule=dict(fly=FLY, n_ep=N_EP, screen_seeds=list(SCREEN_SEEDS), margin_points=MARGIN_PTS, rmse_tol_cm=100 * RMSE_TOL))


def grid_table(P):
    G = P.groupby(["arm", "cond"]).completion.mean().reset_index()
    G[["delay", "tau_ms"]] = G.cond.apply(lambda c: pd.Series(grid_point(c)))
    return G


def figure(G, out, stage="G1", split="val_p4"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import re
    key = lambda a: (lambda m: (m.group(1), int(m.group(2)), m.group(3)))(re.match(r"(.*)_h(\d+)([a-z]*)$", a))   # G2: hậu tố m/r
    arms = sorted(G.arm.unique(), key=key)
    fig, axs = plt.subplots(1, len(arms), figsize=(2.6 * len(arms), 2.9), squeeze=False)
    for ax, arm in zip(axs[0], arms):
        M = G[G.arm == arm].pivot(index="delay", columns="tau_ms", values="completion").reindex(index=ACT_GRID_DELAYS, columns=ACT_GRID_TAUS_MS)
        im = ax.imshow(M.to_numpy(), vmin=0, vmax=1, cmap="Blues", origin="lower", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else "#222")
        ax.set_xticks(range(len(ACT_GRID_TAUS_MS)), ACT_GRID_TAUS_MS, fontsize=7); ax.set_yticks(range(len(ACT_GRID_DELAYS)), ACT_GRID_DELAYS, fontsize=7)
        ax.set_title(arm, fontsize=9); ax.set_xlabel("τ (ms)", fontsize=8)
        for k, c in ANCHORS.items():
            d, t = grid_point(c)
            ax.add_patch(plt.Rectangle((ACT_GRID_TAUS_MS.index(t) - 0.5, d - 0.5), 1, 1, fill=False, lw=1.2, ec="#c2410c"))
    axs[0][0].set_ylabel("trễ (mẫu, 10 ms)", fontsize=8)
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, label="completion (TB seed)")
    fig.suptitle(f"{stage} · completion trên lưới actuator ({split}, cf) — ô viền cam: điểm neo", fontsize=10, y=1.06)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freeze", default="", help="G1_NH_STAR.json đã chốt: N_H* tính lại phải trùng")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = dict(stage="G1", evals=a.evals)
    try:
        P, nf, nd = load(a.evals); st.update(n_files=nf, n_dup_dropped=nd)
        R = regions(P); R.to_csv(out / "G1_regions.csv", index=False)
        G = grid_table(P); G.to_csv(out / "G1_grid.csv", index=False)
        dec = decide(R)
        if a.freeze and Path(a.freeze).exists():
            fz = json.load(open(a.freeze))
            if fz["n_h_star"] != dec["n_h_star"]:
                raise DataGateError(f"N_H* tính lại {dec['n_h_star']} ≠ đã chốt {fz['n_h_star']}")
        orc = R[R.role == "oracle_slow"]
        dec["oracle_slow"] = [dict(h=int(r.h), seed=int(r.seed), comp_cf_native_d2=r.comp_cf_native_d2, region=int(r.region)) for r in orc.itertuples()]
        dec["feasible_cf_native_d2"] = bool(len(orc) and orc.comp_cf_native_d2.mean() >= 0.95) if len(orc) else None
        json.dump(dec, open(out / "G1_decision.json", "w"), indent=1)
        figure(G, out / "G1_grid.png")
        report(out, R, dec)
        st.update(status="OK", n_h_star=dec["n_h_star"], h1_screen_pass=dec["h1_screen_pass"])
    except DataGateError as e:
        st.update(status="FAIL", error=str(e)); print("STATS G1 FAIL:", e)
    json.dump(st, open(out / "STATS_G1_STATUS.json", "w"), indent=1, ensure_ascii=False)
    print("STATS G1:", st["status"], {k: st.get(k) for k in ("n_h_star", "h1_screen_pass")})
    return 0 if st["status"] == "OK" else 1


def report(out, R, dec):
    S = R.groupby("arm").agg(n_seeds=("seed", "size"), region=("region", "mean"), region_seeds=("region", lambda v: ";".join(map(str, v))),
                             comp_real=("comp_real_measured", "mean"), comp_cf_d1=("comp_cf_native_d1", "mean"), comp_cf_d2=("comp_cf_native_d2", "mean"),
                             rmse_c_real_cm=("rmse_c_real", lambda v: 100 * v.mean())).reset_index()
    L = ["# G1 · sàng lọc lịch sử action (val_p4, cf, lưới 24 điểm)", "",
         "Vùng bay được = số điểm (trên 24) có completion ≥ 0,9. Điểm neo: thật-đo g_d1_t30, Crazyflow-native g_d1_t60 / g_d2_t60.", "",
         "| Nhánh | Seed | Vùng (TB) | Vùng theo seed | Comp thật-đo | Comp cf d1/τ60 | Comp cf d2/τ60 | rmse_c thật-đo (cm) |", "|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.arm} | {r.n_seeds} | {r.region:.1f} | {r.region_seeds} | {r.comp_real:.2f} | {r.comp_cf_d1:.2f} | {r.comp_cf_d2:.2f} | {r.rmse_c_real_cm:.2f} |")
    L += ["", f"**N_H\\* = {dec['n_h_star']}** (ứng viên hợp lệ: {dec['valid_any']}) · nom_h1 seed 0–1: vùng {dec['base_region']}, rmse_c thật-đo {dec['base_rmse_c_real_cm']:.2f} cm",
          f"**Sàng lọc H1: {'ĐẠT' if dec['h1_screen_pass'] else 'KHÔNG ĐẠT'}** (cần +{MARGIN_PTS} điểm ở cả hai seed).", "",
          "| N_H | Vùng TB | Hợp lệ | Comp thật-đo | rmse_c thật-đo (cm) | Δ vùng theo seed |", "|---|---|---|---|---|---|"]
    for c in dec["candidates"]:
        L.append(f"| {c['h']} | {c['region_mean']:.1f} | {c['valid']} | {c['comp_real']:.2f} | {c['rmse_c_real_cm']:.2f} | {c['d_region']} |")
    if dec.get("oracle_slow"):
        L += ["", f"Oracle-slow (N_H*): completion tại g_d2_t60 = {[round(o['comp_cf_native_d2'], 2) for o in dec['oracle_slow']]} → khả thi (≥ 0,95): {dec['feasible_cf_native_d2']}"]
    L += ["", "Sàng lọc 2 seed, chỉ val_p4: KHÔNG phải kết quả xác nhận. Xác nhận ở G3 (5 seed, test_p4 khóa).", "", "![lưới](G1_grid.png)"]
    (out / "G1_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
