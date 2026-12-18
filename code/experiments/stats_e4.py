"""Thống kê E4 (protocol v1.2 §6; bổ sung theo duyệt partner 27/11 và 28/11).

python -m experiments.stats_e4 --evals "<E4_OUT>/E1/*,<E4_OUT>/E2/*,<E4_OUT>/E2b/*" --runs "<E4_OUT>/P1/track_*" --out <thư mục> [--select-top]

Đơn vị thống kê = một actor (policy) đã train = (method, train_cond, sim nguồn, seed). Mỗi (actor, đích, engine, điều kiện ĐÁNH GIÁ, nhóm)
→ một số = trung bình các tập. CI 95 % bootstrap theo đơn vị (10 000 lần, percentile, seed bootstrap 0). Mellinger báo riêng, không CI.

Sửa 28/11 (duyệt partner, mục A–D, 3.3, 3.4):
  A. Định danh: giữ method, train_cond, run_id, seed, policy_key (= policy_sha256; dữ liệu cũ thiếu cột này → "run:<run_id>") xuyên suốt.
     Điều kiện TRAIN (train_cond) tách khỏi điều kiện ĐÁNH GIÁ (cond). Hai actor khác nhau không bao giờ bị gộp; mọi phép so sánh chạy
     riêng trong từng họ phương pháp (method, train_cond). Hai actor khác policy_key mà cùng (method, train_cond, sim, seed) → FAIL.
  B. (ở eval_e4) policy_sha256 + eval_fp; ở đây: cùng khóa tập mà khác eval_fp → FAIL.
  C. Cổng dữ liệu: mốc danh định val được bổ sung theo TỪNG actor còn thiếu (không phải "có một dòng là đủ"), rồi kiểm đủ từng tập;
     mọi phép ghép danh định–nhiễu kiểm đủ cặp, thiếu → FAIL (exit 2). Trạng thái từng phân tích: OK / NO_DATA (đầu vào không có loại
     dữ liệu đó) / FAIL. KHÔNG đọc lại E2_top.json cũ: TOP luôn tính từ dữ liệu đang phân tích; kèm input_fp.
  D. Dòng trùng khóa: giống nội dung → bỏ bản sao; khác metric (vượt --dup-atol) hoặc khác eval_fp → FAIL, báo hai nguồn.
  3.3 Độ nhạy của phép gộp: E2_robustness.csv — t ghép cặp 15 đơn vị, dấu ngẫu nhiên chính xác (sign-flip), khối theo chỉ số seed (5),
      từng nguồn riêng; Holm trong từng cách.
  3.4 Phân rã: E2_decomposition.csv — tỉ lệ rơi, RMSE tập hoàn tất (Δ chỉ trên đơn vị có tập hoàn tất ở cả hai phía), thời điểm rơi
      (CHỈ trên các tập đã rơi, kèm số tập rơi), RMSE trước khi rơi (cột rmse_pre, chỉ có ở dữ liệu đánh giá từ 28/11), tỉ lệ tập bão hòa
      (RMSE_pad ≥ 0,95 m: số đo chạm trần, không so sánh được).

Đầu ra (trong --out): per_seed.csv, E1_matrix.csv/.md, E1_engine_control.csv, E1_groups.csv, E2_sensitivity.csv/.md, E2_robustness.csv/.md,
E2_decomposition.csv, E2_interaction.csv, E2_top.json, E2b_transfer.csv, mellinger.csv, ckpt_stability.csv/.md, learned_flags.csv,
STATS_STATUS.json, STATS_E4.md.
"""
from __future__ import annotations

import argparse, re, glob, hashlib, itertools, json, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

B = 10_000
MAIN = {"pyb": "PYB", "mj": "MJC", "cf": "first_principles"}
METRIC_COLS = ("completed", "crash", "steps", "rmse_pad", "rmse_pad05", "rmse_c", "max_err", "time_to_failure")
UNIT = ["method", "train_cond", "src_sim", "src_engine", "seed", "policy_key"]
SAT = 0.95  # RMSE_pad ≥ 0,95 m: tập "chạm trần" do quy ước lấp 1 m
# Bộ sàng lọc E2 (protocol §4.3–4.4). TOP chỉ xếp hạng trong bộ này; E2c (act_delay_only, act_tau_only) là phép tách SAU khi chọn, không dự tuyển.
E2_SCREEN = ("act_none", "act_slow", "drag_off", "drag_x2", "J_only_cf21b", "kM_only_cf21b", "sens_cf21b")


class DataGateError(RuntimeError):
    """Dữ liệu thiếu hoặc mâu thuẫn — dừng thay vì trả kết quả sai."""


def boot_ci(x, rng=None):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan, np.nan
    rng = rng or np.random.default_rng(0)
    m = rng.choice(x, (B, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ----------------------------------------------------------------------------------------------------------------- định danh

def method_from_run(run: str) -> str:
    parts = str(run).split("_")
    cfg = parts[-2] if len(parts) >= 6 and parts[-2] in ("A", "B") else "v11"
    return f"ppo_{cfg}"


def parse_source(src):
    """Nhãn nguồn → (sim, engine, train_cond, seed). Mellinger: ('mellinger', None, 'none', -1)."""
    if src == "mellinger_cmd100":
        return "mellinger", None, "none", -1
    sim, eng, cond, s = src.split("/")
    cond = re.sub(r"_h\d+[mr]*(_cv)?$", "", cond)   # G0/G2: hậu tố kiểu quan sát (_h8, _h8m, _h1r) không thuộc train_cond
    return sim, eng, cond, int(s[1:])


def add_identity(D):
    """Đảm bảo mỗi dòng có đủ định danh actor. Dữ liệu trước 28/11 thiếu method/run_id/policy_sha256 → suy từ source + policy_path
    (đánh dấu legacy_id=True); policy_key = policy_sha256 nếu có, ngược lại 'run:<run_id>'."""
    D = D.copy()
    p = D.source.map(parse_source)
    D["src_sim"], D["src_engine"] = [t[0] for t in p], [t[1] for t in p]
    D["train_cond_src"], D["seed_src"] = [t[2] for t in p], [t[3] for t in p]
    mel = D.source == "mellinger_cmd100"
    D["legacy_id"] = D["policy_sha256"].isna() if "policy_sha256" in D else True
    run = D.get("run_id", pd.Series(index=D.index, dtype=object))
    run = run.where(run.notna(), D.get("policy_path", pd.Series("", index=D.index)).fillna("").map(lambda s: Path(s).parent.name if s else ""))
    run = run.where(run.astype(str).str.len() > 0, D.source)   # không có đường dẫn actor → dùng nhãn nguồn làm định danh (dữ liệu giả/thiếu)
    run = run.where(~mel, "mellinger_cmd100")
    D["run_id"] = run
    meth = D.get("method", pd.Series(index=D.index, dtype=object))
    D["method"] = meth.where(meth.notna(), np.where(mel, "mellinger_cmd100", D.run_id.map(method_from_run)))
    tc = D.get("train_cond", pd.Series(index=D.index, dtype=object))
    D["train_cond"] = tc.where(tc.notna(), D.train_cond_src)
    sd = D.get("seed", pd.Series(index=D.index, dtype=float))
    D["seed"] = sd.where(sd.notna(), D.seed_src).astype(int)
    sha = D.get("policy_sha256", pd.Series(index=D.index, dtype=object))
    D["policy_key"] = sha.where(sha.notna(), "run:" + D.run_id.astype(str))
    if "eval_fp" not in D:
        D["eval_fp"] = "legacy"
    D["eval_fp"] = D.eval_fp.fillna("legacy")
    bad = D[~mel & (D.train_cond != D.train_cond_src)]
    if len(bad):
        raise DataGateError(f"train_cond trong cột khác nhãn source ở {len(bad)} dòng (vd. {bad.source.iloc[0]})")
    return D.drop(columns=["train_cond_src", "seed_src"])


def check_unique_actor(D):
    """Một (method, train_cond, sim, engine, seed) phải ứng với đúng MỘT actor (policy_key)."""
    k = D[D.method != "mellinger_cmd100"].groupby(["method", "train_cond", "src_sim", "src_engine", "seed"]).policy_key.nunique()
    if (k > 1).any():
        raise DataGateError("hai actor khác nhau mang cùng (method, train_cond, sim, engine, seed): " + "; ".join(map(str, k[k > 1].index[:5])))


def dedupe(D, atol=0.0):
    """Trùng khóa tập: giống nội dung → giữ một; khác metric (> atol) hoặc khác eval_fp → DataGateError, kèm hai nguồn."""
    key = ["policy_key", "target_sim", "target_engine", "cond", "group", "ep"]
    dup = D[D.duplicated(key, keep=False)]
    if len(dup):
        for k, g in dup.groupby(key, sort=False):
            if g.eval_fp.nunique() > 1:
                raise DataGateError(f"khóa {k} có eval_fp khác nhau: {g.eval_fp.tolist()} từ {g.eval_dir.tolist()}")
            a = g[list(METRIC_COLS)].astype(float).to_numpy()
            same = np.all((np.abs(a - a[0]) <= atol) | (np.isnan(a) & np.isnan(a[0])))
            if not same:
                raise DataGateError(f"khóa {k} trùng nhưng KHÁC kết quả: {g[['eval_dir', 'completed', 'rmse_pad']].to_dict('records')}")
    return D.drop_duplicates(key).reset_index(drop=True), int(len(dup) - dup.drop_duplicates(key).shape[0])


def load_evals(patterns, atol=0.0):
    fs = sorted({f for p in patterns.split(",") if p for d in glob.glob(p) for f in glob.glob(str(Path(d) / "eval_e4.csv"))})
    if not fs:
        return pd.DataFrame(), [], 0
    parts = [(f, read_csv_safe(f)) for f in fs]
    parts = [d.assign(eval_dir=str(Path(f).parent)) for f, d in parts if d is not None]
    if not parts:
        return pd.DataFrame(), fs, 0
    D = pd.concat(parts, ignore_index=True)
    D = add_identity(D)
    D, n_dup = dedupe(D, atol)
    check_unique_actor(D)
    return D, fs, n_dup


def input_fingerprint(files):
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(Path(f).name.encode()); h.update(Path(f).read_bytes())
    return h.hexdigest()[:20]


# ------------------------------------------------------------------------------------------------ mốc danh định val (sửa C)

def nominal_val_from_runs(run_patterns, need=None):
    """Mốc danh định trên val lấy từ select_ckpt (đúng actor đã chọn: val/ckpt_<chọn>.json, cùng hàm và seed như eval_e4).
    need: tập policy_key cần bổ sung; None = mọi run. Trả (dòng, file đã đọc)."""
    rows, used = [], []
    for rd in sorted({d for p in run_patterns.split(",") if p for d in glob.glob(p)}):
        rd = Path(rd); f = rd / "select_ckpt.json"
        if not f.exists():
            continue
        S = json.load(open(f)); cfg = json.load(open(rd / "config.json")); st = (S.get("selected") or {}).get("step")
        vf = rd / "val" / f"ckpt_{st}.json"; v = json.load(open(vf))
        assert v["val_cond"] == "nominal" and v["npz"] == f"policy_{st}.npz"
        pol = rd / "policy_selected.npz"
        sha = hashlib.sha256(pol.read_bytes()).hexdigest() if pol.exists() else None
        vnpz = rd / "val" / f"policy_{st}.npz"
        if sha and vnpz.exists() and hashlib.sha256(vnpz.read_bytes()).hexdigest() != sha:
            raise DataGateError(f"{rd.name}: policy_selected.npz ≠ val/policy_{st}.npz — mốc val không thuộc actor đã chọn")
        key_run, key_sha = f"run:{rd.name}", sha
        if need is not None and key_run not in need and key_sha not in need:
            continue
        key = key_sha if key_sha in (need or {key_sha}) else key_run
        tc = cfg.get("train_cond", cfg.get("cond", "nominal"))
        src = f"{cfg['sim']}/{cfg['engine']}/{tc}/s{cfg['seed']}"
        used.append(str(vf))
        for e in v["episodes"]:
            rows.append(dict(source=src, policy_path=str(pol), target_sim=cfg["sim"], target_engine=cfg["engine"], cond="nominal",
                             eval_dir="select_ckpt_val", method=cfg.get("method") or method_from_run(rd.name), train_cond=tc, run_id=rd.name,
                             seed=int(cfg["seed"]), policy_sha256=key if key == key_sha else np.nan, eval_fp="select_ckpt",
                             **{k: e.get(k, np.nan) for k in ("group", "ep", "init_seed", "completed", "crash", "steps", "coverage",
                                                              "time_to_failure", "rmse_c", "max_err", "rmse_pad", "rmse_pad05", "rmse_pre")}))
    return pd.DataFrame(rows), used


def ensure_nominal_val(D, run_patterns):
    """Với MỖI actor học có dữ liệu nhiễu trên val (sim nguồn, engine chính): mọi tập val có ở điều kiện nhiễu phải có ở danh định
    (ghép đúng từng tập, không chỉ đếm). Thiếu → bổ sung từ select_ckpt cho đúng actor đó; sau bổ sung vẫn thiếu → DataGateError."""
    def lv(D):
        return D[(D.method != "mellinger_cmd100") & (D.src_sim == D.target_sim) & (D.target_engine == D.target_sim.map(MAIN)) & (D.group == "val")]

    def gaps(D):
        L = lv(D); need = L[L.cond != "nominal"].groupby("policy_key").ep.agg(set)
        have = L[L.cond == "nominal"].groupby("policy_key").ep.agg(set)
        return need, {k: sorted(e - have.get(k, set())) for k, e in need.items() if e - have.get(k, set())}

    need, miss = gaps(D)
    if len(need) == 0:
        return D, "không cần (không có dữ liệu nhiễu trên val)", []
    used = []
    if miss and run_patterns:
        V, used = nominal_val_from_runs(run_patterns, need=set(miss))
        if len(V):
            V = add_identity(V)
            D, _ = dedupe(pd.concat([D, V], ignore_index=True))
    need, miss = gaps(D)
    if miss:
        k = next(iter(miss))
        raise DataGateError(f"thiếu mốc danh định val cho {len(miss)} actor (vd. {k}: thiếu {len(miss[k])} tập, {miss[k][:3]})")
    n_nom = int(lv(D).query("cond == 'nominal'").shape[0])
    return D, f"đủ: {n_nom} tập danh định val cho {len(need)} actor (ghép từng tập; bổ sung từ select_ckpt khi thiếu)", used


# ---------------------------------------------------------------------------------------------------------- tổng hợp theo actor

def per_seed(D):
    has_pre = "rmse_pre" in D and D.rmse_pre.notna().any()
    D = D.assign(_sat=D.rmse_pad >= SAT, _fail_ttf=D.time_to_failure.where(D.crash.astype(bool)))
    agg = dict(n=("completed", "size"), completion=("completed", "mean"), crash_rate=("crash", "mean"), n_fail=("crash", "sum"),
               rmse_pad=("rmse_pad", "mean"), rmse_pad05=("rmse_pad05", "mean"), rmse_c=("rmse_c", "mean"), n_c=("completed", "sum"),
               ttf_median_failed=("_fail_ttf", "median"), sat_frac=("_sat", "mean"))
    if has_pre:
        agg["rmse_pre"] = ("rmse_pre", "mean")
    if "rmse_pre0" in D and D.rmse_pre0.notna().any():   # v1.3: từ 0 s tới trước bước rơi (có cả tập rơi < 1 s)
        agg["rmse_pre0"] = ("rmse_pre0", "mean")
    g = D.groupby(UNIT + ["target_sim", "target_engine", "cond", "group"], dropna=False)
    out = g.agg(**agg).reset_index()
    if not has_pre:
        out["rmse_pre"] = np.nan
    if "rmse_pre0" not in out:
        out["rmse_pre0"] = np.nan
    return out


def summarize(df, keys, val):
    rows = []
    for k, x in df.groupby(keys):
        m, lo, hi = boot_ci(x[val].to_numpy())
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), mean=m, ci_lo=lo, ci_hi=hi, n_seeds=int(x[val].notna().sum()),
                         per_seed=";".join(f"{v:.4g}" for v in x[val].to_numpy())))
    return pd.DataFrame(rows)


def require_pairs(left, right, on, what):
    """Mọi dòng `left` phải có đúng một dòng `right` theo khóa `on`; thiếu/thừa → DataGateError."""
    L, R = left[on].drop_duplicates(), right[on]
    if R.duplicated().any():
        raise DataGateError(f"{what}: mốc ghép trùng khóa {R[R.duplicated()].head(3).to_dict('records')}")
    m = L.merge(R, on=on, how="left", indicator=True)
    miss = m[m._merge == "left_only"]
    if len(miss):
        raise DataGateError(f"{what}: thiếu {len(miss)}/{len(L)} cặp, vd. {miss.drop(columns='_merge').head(3).to_dict('records')}")
    return len(L)


def main_engine(P):
    return P[P.target_engine == P.target_sim.map(MAIN)]


# --------------------------------------------------------------------------------------------------------------------- E1

def e1(P, out, fam):
    L = main_engine(P[(P.cond == "nominal")])
    t = L[L.group == "test_id"]
    if t.empty or t.target_sim.nunique() < 2 or not (t.src_sim != t.target_sim).any():
        return dict(status="NO_DATA", reason="không có test_id danh định chéo sim (policy bay trên sim khác sim nguồn)")
    res = []
    own = t[t.src_sim == t.target_sim]
    n = require_pairs(t[t.src_sim != t.target_sim], own.rename(columns={}), ["policy_key"], "E1 gap (đích ↔ chính sim nguồn)")
    for metric in ("rmse_pad", "completion", "rmse_c"):
        res.append(summarize(t, ["src_sim", "target_sim"], metric).assign(metric=metric, kind="level"))
        diag = own[["policy_key", metric]].rename(columns={metric: "own"})
        G = t.merge(diag, on="policy_key", validate="many_to_one"); G["gap"] = G[metric] - G["own"]
        res.append(summarize(G[G.src_sim != G.target_sim], ["src_sim", "target_sim"], "gap").assign(metric=metric, kind="gap_vs_own"))
    E = pd.concat(res).assign(**fam); E.to_csv(out / "E1_matrix.csv", index=False)
    lv = E[(E.metric == "rmse_pad") & (E.kind == "level")]
    md = ["| nguồn \\ đích | " + " | ".join(MAIN) + " |", "|---|" + "---|" * 3]
    for s in MAIN:
        cells = []
        for tt in MAIN:
            r = lv[(lv.src_sim == s) & (lv.target_sim == tt)]
            cells.append(f"{100 * r['mean'].iloc[0]:.2f} [{100 * r.ci_lo.iloc[0]:.2f}, {100 * r.ci_hi.iloc[0]:.2f}]" if len(r) else "—")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    (out / "E1_matrix.md").write_text(f"RMSE_pad test_id (cm), {fam}, trung bình theo actor [CI 95 % bootstrap]\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    Lall = P[P.cond == "nominal"]
    dyn = Lall[(Lall.target_engine == "DYN") & Lall.group.isin(["test_id", "standard"])]
    if len(dyn):
        ref = main_engine(Lall)[main_engine(Lall).group.isin(["test_id", "standard"])][["policy_key", "target_sim", "group", "rmse_pad", "completion"]]
        require_pairs(dyn, ref, ["policy_key", "target_sim", "group"], "E1 đối chứng engine (DYN ↔ chính)")
        C = dyn.merge(ref, on=["policy_key", "target_sim", "group"], suffixes=("", "_main"), validate="one_to_one")
        C["d_rmse_pad"] = C.rmse_pad - C.rmse_pad_main; C["d_completion"] = C.completion - C.completion_main
        pd.concat([summarize(C, ["src_sim", "target_sim", "group"], "d_rmse_pad").assign(metric="d_rmse_pad"),
                   summarize(C, ["src_sim", "target_sim", "group"], "d_completion").assign(metric="d_completion")]).assign(**fam).to_csv(out / "E1_engine_control.csv", index=False)
    other = L[~L.group.isin(["test_id", "val"])]
    if len(other):
        pd.concat([summarize(other, ["src_sim", "target_sim", "group"], m).assign(metric=m) for m in ("completion", "rmse_pad", "rmse_c")]).assign(**fam).to_csv(out / "E1_groups.csv", index=False)
    return dict(status="OK", n_gap_pairs=n)


# --------------------------------------------------------------------------------------------------------------------- E2

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def ttest_p(d):
    from scipy import stats
    d = np.asarray([v for v in d if np.isfinite(v)])
    return float(stats.ttest_1samp(d, 0.0).pvalue) if len(d) > 1 and np.std(d) > 0 else np.nan


def signflip_p(d):
    """p hai phía của phép dấu ngẫu nhiên CHÍNH XÁC (2^n hoán vị dấu) cho trung bình — không giả định phân phối chuẩn."""
    d = np.asarray([v for v in d if np.isfinite(v)], float); n = len(d)
    if n == 0 or np.all(d == 0):
        return np.nan
    if n > 20:
        rng = np.random.default_rng(0); S = rng.choice([-1, 1], (200_000, n))
    else:
        S = np.array(list(itertools.product([-1, 1], repeat=n)))
    obs = abs(d.mean()); null = np.abs((S * d).mean(1))
    return float((null >= obs - 1e-15).mean())


def own_main(P):
    L = P[(P.method != "mellinger_cmd100") & (P.src_sim == P.target_sim)]
    return main_engine(L)


def e2_pairs(P):
    L = own_main(P)
    base = L[L.cond == "nominal"]
    X = L[L.cond != "nominal"]
    if X.empty:
        return None, 0
    keys = ["policy_key", "group"]
    n = require_pairs(X, base[keys + ["rmse_pad"]], keys, "E2 (nhiễu ↔ danh định cùng actor, cùng nhóm)")
    cols = ["rmse_pad", "completion", "crash_rate", "rmse_c", "n_c", "rmse_pre"]
    X = X.merge(base[keys + cols], on=keys, suffixes=("", "_nom"), validate="many_to_one")
    X["d_rmse_pad"] = X.rmse_pad - X.rmse_pad_nom; X["d_crash"] = X.crash_rate - X.crash_rate_nom
    ok_c = (X.n_c > 0) & (X.n_c_nom > 0)
    X["d_rmse_c"] = (X.rmse_c - X.rmse_c_nom).where(ok_c)          # chỉ đơn vị còn tập hoàn tất ở cả hai phía
    X["d_rmse_pre"] = X.rmse_pre - X.rmse_pre_nom
    return X, n


def read_csv_safe(f):
    """CSV có thể rỗng (0 byte, hoặc chỉ '\r\n' trên Windows) → None thay vì EmptyDataError."""
    f = Path(f)
    if not f.exists() or not f.read_bytes().strip():
        return None
    try:
        d = pd.read_csv(f)
    except pd.errors.EmptyDataError:
        return None
    return d if len(d.columns) else None


def e2(P, out, select_top, fam, input_fp, screen_subset=False):
    X, n_pairs = e2_pairs(P)
    if X is None:
        st = dict(status="NO_DATA", reason="không có điều kiện nhiễu trên sim nguồn")
        if select_top:
            json.dump(dict(status="NO_DATA", reason=st["reason"], TOP=[], input_fp=input_fp, **fam), open(out / "E2_top.json", "w"), indent=1)
        return st, None, None
    rows = []
    for (cond, grp), x in X.groupby(["cond", "group"]):
        for metric in ("d_rmse_pad", "d_crash", "d_rmse_c", "d_rmse_pre"):
            if x[metric].notna().sum() == 0:
                continue
            m, lo, hi = boot_ci(x[metric].to_numpy())
            rows.append(dict(cond=cond, group=grp, source="pooled", metric=metric, mean=m, ci_lo=lo, ci_hi=hi, n_units=int(x[metric].notna().sum()), p_t=ttest_p(x[metric])))
            for s, xs in x.groupby("src_sim"):
                m, lo, hi = boot_ci(xs[metric].to_numpy())
                rows.append(dict(cond=cond, group=grp, source=s, metric=metric, mean=m, ci_lo=lo, ci_hi=hi, n_units=int(xs[metric].notna().sum()), p_t=ttest_p(xs[metric])))
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    R["holm_family"] = np.where(R.cond.isin(E2_SCREEN), "E2_screen", "E2c_followup")   # Holm trong từng họ: bộ sàng lọc 7 cơ chế; phép tách E2c riêng
    for (grp, metric, _), idx in R[R.source == "pooled"].groupby(["group", "metric", "holm_family"]).groups.items():
        ok = R.loc[idx, "p_t"].notna()
        R.loc[np.asarray(idx)[ok.to_numpy()], "p_holm"] = holm(R.loc[idx, "p_t"][ok].to_numpy())
    R.assign(**fam).to_csv(out / "E2_sensitivity.csv", index=False)
    robustness(X, out, fam)
    decomposition(P, X, out, fam)
    I = []
    for grp in X.group.unique():
        piv = X[X.group == grp].pivot_table(index="policy_key", columns="cond", values="d_rmse_pad")
        if {"sens_cf21b", "J_only_cf21b", "kM_only_cf21b"} <= set(piv.columns):
            v = (piv.sens_cf21b - piv.J_only_cf21b - piv.kM_only_cf21b).to_numpy(); m, lo, hi = boot_ci(v)
            I.append(dict(group=grp, interaction_rmse_pad=m, ci_lo=lo, ci_hi=hi, n_units=int(np.isfinite(v).sum()), **fam))
    pd.DataFrame(I).to_csv(out / "E2_interaction.csv", index=False)
    top, top_status = None, None
    if select_top:  # §4.4: chỉ val, gộp nguồn, Δ RMSE_pad, CI dưới > 0 (không dùng test_id). Luôn tính từ dữ liệu hiện tại.
        v = R[(R.group == "val") & (R.source == "pooled") & (R.metric == "d_rmse_pad") & R.cond.isin(E2_SCREEN)].sort_values("mean", ascending=False)
        if v.empty:
            top = dict(status="NO_DATA", reason="không có Δ trên val", TOP=[], input_fp=input_fp, **fam)
        else:
            elig = v[v.ci_lo > 0]
            missing = [c for c in E2_SCREEN if c not in set(v.cond)]
            if missing and not screen_subset:   # duyệt 28/11 chiều, mục C: thiếu điều kiện theo bộ sàng lọc → không phải TOP đầy đủ
                top = dict(status="FAIL", reason=f"bộ sàng lọc E2 thiếu {missing} — không chọn TOP; muốn phân tích bộ con dùng --screen-subset",
                           TOP=[], missing_screen=missing, input_fp=input_fp, **fam)
                json.dump(top, open(out / "E2_top.json", "w"), indent=1, ensure_ascii=False)
                raise DataGateError(top["reason"])
            top = dict(status="SUBSET" if missing else "OK", rule="§4.4: Δ RMSE_pad trên val, gộp nguồn×seed, CI 95 % dưới > 0, lấy 2 lớn nhất; chỉ trong bộ sàng lọc E2",
                       screen=list(E2_SCREEN), missing_screen=missing,
                       ranking=v[["cond", "mean", "ci_lo", "ci_hi"]].to_dict("records"), TOP=elig.cond.head(2).tolist(), p3=bool(len(elig)) and not missing,
                       note="BỘ CON — không phải kết quả chọn TOP đầy đủ" if missing else "",
                       input_fp=input_fp, **fam)
            top["E2c_needed"] = bool(set(top["TOP"]) & {"act_none", "act_slow"})
        json.dump(top, open(out / "E2_top.json", "w"), indent=1, ensure_ascii=False)
        top_status = top["status"]
    md = ["| cơ chế | Δ RMSE_pad val (cm) [CI] | Δ RMSE_pad test_id (cm) [CI] | Δ tỉ lệ rơi test_id [CI] | Δ RMSE tập hoàn tất test_id (cm) | p Holm (test_id) |",
          "|---|---|---|---|---|---|"]
    for c in sorted(X.cond.unique()):
        def g(grp, met, scale=100):
            r = R[(R.cond == c) & (R.group == grp) & (R.source == "pooled") & (R.metric == met)]
            return (f"{scale * r['mean'].iloc[0]:+.2f} [{scale * r.ci_lo.iloc[0]:+.2f}, {scale * r.ci_hi.iloc[0]:+.2f}]", r.p_holm.iloc[0]) if len(r) else ("—", np.nan)
        a, _ = g("val", "d_rmse_pad"); b, ph = g("test_id", "d_rmse_pad"); cr, _ = g("test_id", "d_crash", 1); rc, _ = g("test_id", "d_rmse_c")
        md.append(f"| {c} | {a} | {b} | {cr} | {rc} | {ph:.3g} |")
    (out / "E2_sensitivity.md").write_text(f"Độ nhạy cơ chế trên sim nguồn — {fam} (gộp nguồn; đơn vị = actor)\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    return dict(status="OK", n_pairs=n_pairs, TOP_status=top_status), top, X


def robustness(X, out, fam):
    """3.3: cùng Δ RMSE_pad, bốn cách suy diễn. Holm trong từng (nhóm, cách)."""
    rows = []
    for (grp, cond), x in X.groupby(["group", "cond"]):
        d = x.d_rmse_pad.to_numpy()
        blk = x.groupby("seed").d_rmse_pad.mean().to_numpy()
        src = x.groupby("src_sim").d_rmse_pad.mean()
        rows.append(dict(group=grp, cond=cond, mean_cm=100 * d.mean(), n_units=len(d), p_t15=ttest_p(d), p_signflip15=signflip_p(d),
                         n_blocks=len(blk), p_t_seedblock=ttest_p(blk), p_signflip_seedblock=signflip_p(blk),
                         src_means_cm=";".join(f"{k}:{100 * v:+.2f}" for k, v in src.items()),
                         same_sign_sources=int(max((src > 0).sum(), (src < 0).sum())), n_sources=len(src)))
    R = pd.DataFrame(rows)
    R["holm_family"] = np.where(R.cond.isin(E2_SCREEN), "E2_screen", "E2c_followup")
    for col in ("p_t15", "p_signflip15", "p_t_seedblock", "p_signflip_seedblock"):
        R[col + "_holm"] = np.nan
        for grp, idx in R.groupby(["group", "holm_family"]).groups.items():
            ok = R.loc[idx, col].notna()
            R.loc[np.asarray(idx)[ok.to_numpy()], col + "_holm"] = holm(R.loc[idx, col][ok].to_numpy())
    R.assign(**fam).to_csv(out / "E2_robustness.csv", index=False)
    md = ["Độ nhạy của kết luận E2 với cách gộp (Δ RMSE_pad; p hiệu chỉnh Holm trong từng nhóm, từng cách, từng họ: 7 cơ chế sàng lọc / 2 phép tách E2c)", "",
          "| nhóm | cơ chế | Δ (cm) | t, 15 actor | dấu ngẫu nhiên, 15 | t, 5 khối seed | dấu ngẫu nhiên, 5 khối | cùng dấu ở bao nhiêu nguồn |", "|---|---|---|---|---|---|---|---|"]
    for _, r in R.sort_values(["group", "mean_cm"], ascending=[True, False]).iterrows():
        md.append(f"| {r.group} | {r.cond} | {r.mean_cm:+.2f} | {r.p_t15_holm:.2g} | {r.p_signflip15_holm:.2g} | {r.p_t_seedblock_holm:.2g} | "
                  f"{r.p_signflip_seedblock_holm:.2g} | {r.same_sign_sources}/{r.n_sources} |")
    md += ["", "Ghi chú: cột '15 actor' dựa trên GIẢ ĐỊNH các run là độc lập (khác simulator không tự chứng minh điều này). Khối theo chỉ số seed "
           "là phân tích độ nhạy bảo thủ, không phải mô hình đúng duy nhất. Dấu ngẫu nhiên với 5 khối không thể cho p < 0,0625 (2/2⁵)."]
    (out / "E2_robustness.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def decomposition(P, X, out, fam):
    """3.4: mô tả từng điều kiện (gộp actor, sim nguồn, engine chính): rơi, chính xác, thời điểm rơi chỉ trên tập rơi, bão hòa."""
    L = own_main(P)
    rows = []
    for (grp, cond), x in L.groupby(["group", "cond"]):
        n = x.n.sum(); nf = x.n_fail.sum()
        rows.append(dict(group=grp, cond=cond, n_episodes=int(n), completion=float((x.completion * x.n).sum() / n), n_failed=int(nf),
                         ttf_median_failed_s=float(x.ttf_median_failed.median()) if nf else np.nan,
                         rmse_c_mean=float(np.nansum(x.rmse_c * x.n_c) / x.n_c.sum()) if x.n_c.sum() else np.nan, n_completed=int(x.n_c.sum()),
                         rmse_pre_mean=float(x.rmse_pre.mean()) if x.rmse_pre.notna().any() else np.nan,
                         rmse_pre0_mean=float(x.rmse_pre0.mean()) if x.rmse_pre0.notna().any() else np.nan,
                         sat_frac=float((x.sat_frac * x.n).sum() / n)))
    D = pd.DataFrame(rows)
    D["note"] = np.where(D.sat_frac >= 0.9, "RMSE_pad bão hòa (≥ 90 % tập chạm trần) — dùng completion/TTF", "")
    D.assign(**fam).to_csv(out / "E2_decomposition.csv", index=False)


# -------------------------------------------------------------------------------------------------------------------- E2b

def e2b(P, out, top, fam):
    if not top or top.get("status") not in ("OK", "SUBSET") or not top.get("TOP"):
        return dict(status="NO_DATA", reason="TOP không tính được từ dữ liệu đầu vào hiện tại (không đọc E2_top.json cũ)")
    L = main_engine(P[(P.method != "mellinger_cmd100") & (P.group == "test_id")])
    rows, n_all = [], 0
    for M in top["TOP"]:
        a = L[L.cond == M]; n = L[L.cond == "nominal"]
        cross = a[a.src_sim != a.target_sim]
        if cross.empty:
            continue
        own_M = a[a.src_sim == a.target_sim][["policy_key", "rmse_pad", "sat_frac"]].rename(columns={"rmse_pad": "own_M", "sat_frac": "sat_own_M"})
        own_0 = n[n.src_sim == n.target_sim][["policy_key", "rmse_pad"]].rename(columns={"rmse_pad": "own_0"})
        n0 = n[["policy_key", "target_sim", "rmse_pad"]]
        n_all += require_pairs(cross, n0, ["policy_key", "target_sim"], f"E2b {M}: danh định trên đích")
        require_pairs(cross, own_M, ["policy_key"], f"E2b {M}: {M} trên sim nguồn")
        require_pairs(cross, own_0, ["policy_key"], f"E2b {M}: danh định trên sim nguồn")
        X = cross.merge(n0, on=["policy_key", "target_sim"], suffixes=("", "_0"), validate="one_to_one")
        X = X.merge(own_M, on="policy_key", validate="many_to_one").merge(own_0, on="policy_key", validate="many_to_one")
        X["G_M"] = X.rmse_pad - X.own_M; X["G_0"] = X.rmse_pad_0 - X.own_0; X["dG"] = X.G_M - X.G_0
        for k, x in X.groupby(["src_sim", "target_sim"]):
            sat = float(np.minimum(x.sat_frac, x.sat_own_M).mean())
            for metric in ("G_M", "G_0", "dG"):
                m, lo, hi = boot_ci(x[metric].to_numpy())
                rows.append(dict(cond=M, src_sim=k[0], target_sim=k[1], metric=metric, mean=m, ci_lo=lo, ci_hi=hi, n_seeds=len(x),
                                 sat_frac_both=sat, note="bão hòa: G_M ≈ 0 do trần đo, không phải do không có gap" if sat >= 0.9 and metric != "G_0" else "", **fam))
    if not rows:
        return dict(status="NO_DATA", reason="không có dữ liệu chéo sim dưới cơ chế TOP")
    pd.DataFrame(rows).to_csv(out / "E2b_transfer.csv", index=False)
    return dict(status="OK", n_pairs=n_all)


# ------------------------------------------------------------------------------------------------------------- checkpoint

def ckpt_stability(run_patterns, out, level="L2"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xsim_core.reference_e4 import sample
    fam, rows, flags = {}, [], []
    for rd in sorted({d for p in run_patterns.split(",") if p for d in glob.glob(p)}):
        rd = Path(rd)
        for f in sorted(rd.glob("val/ckpt_*.json"), key=lambda x: int(x.stem.split("_")[1])):
            r = json.load(open(f))
            for e in r["episodes"]:
                i = int(e["ep"].split(":")[1]); fam.setdefault(i, sample("val", i, level).meta["family"])
                rows.append(dict(run=rd.name, step=r["step"], family=fam[i], completed=e["completed"], rmse_pad=e["rmse_pad"], rmse_c=e["rmse_c"]))
        if (rd / "select_ckpt.json").exists():
            s = json.load(open(rd / "select_ckpt.json"))
            cands = [c["step"] for c in s.get("candidates", [])]
            last = max(cands) if cands else None
            lastc = next((c for c in s.get("candidates", []) if c["step"] == last), {})
            flags.append(dict(run=rd.name, selected_step=(s["selected"] or {}).get("step"), comp=(s["selected"] or {}).get("comp"),
                              rmse_pad=(s["selected"] or {}).get("rmse_pad"), learned_ok=s["learned_ok"],
                              last_step=last, last_comp=lastc.get("comp"), last_below_30of30=bool(lastc.get("comp", 1) < 1)))
    if not rows:
        return
    D = pd.DataFrame(rows)
    T = D.groupby(["run", "step"]).agg(completion=("completed", "mean"), rmse_pad_cm=("rmse_pad", lambda x: 100 * x.mean()), rmse_c_cm=("rmse_c", lambda x: 100 * np.nanmean(x)))
    T = T.join(D.groupby(["run", "step", "family"]).completed.mean().unstack().add_prefix("comp_")).reset_index()
    T.to_csv(out / "ckpt_stability.csv", index=False)
    lines = [f"| run | bước | completion | RMSE_pad (cm) | RMSE_c (cm) | " + " | ".join(c for c in T.columns if c.startswith("comp_")) + " |"]
    lines.append("|---" * (5 + sum(c.startswith("comp_") for c in T.columns)) + "|")
    for _, r in T.iterrows():
        lines.append(f"| {r.run} | {r.step} | {r.completion:.3f} | {r.rmse_pad_cm:.2f} | {r.rmse_c_cm:.2f} | " + " | ".join(f"{r[c]:.2f}" for c in T.columns if c.startswith("comp_")) + " |")
    (out / "ckpt_stability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(flags).to_csv(out / "learned_flags.csv", index=False)


# ------------------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", default=""); ap.add_argument("--runs", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--select-top", action="store_true")
    ap.add_argument("--dup-atol", type=float, default=0.0, help="dung sai khi so dòng trùng khóa (mặc định 0 = phải giống hệt)")
    ap.add_argument("--screen-subset", action="store_true", help="cho phép xếp hạng trên BỘ CON của bộ sàng lọc (trạng thái SUBSET, không phải TOP đầy đủ)")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stale = out / "E2_top.json"
    if stale.exists():
        stale.replace(out / "E2_top.prev.json")   # không bao giờ dùng lại; giữ để đối chiếu
    summary, status = {}, {}
    try:
        if a.runs:
            ckpt_stability(a.runs, out)
            if (out / "learned_flags.csv").exists():
                F = pd.read_csv(out / "learned_flags.csv"); summary["learned_ok"] = f"{int(F.learned_ok.sum())}/{len(F)}"
                if "last_below_30of30" in F:
                    summary["last_ckpt_below_30of30"] = f"{int(F.last_below_30of30.sum())}/{len(F)} (checkpoint cuối = bước lớn nhất đã đánh giá)"
        D, files, n_dup = load_evals(a.evals, a.dup_atol)
        status["load"] = dict(status="OK" if len(D) else "NO_DATA", files=len(files), duplicate_rows_identical_removed=n_dup)
        D, desc, used = ensure_nominal_val(D, a.runs) if len(D) else (D, "", [])
        summary["nominal_val"] = desc
        input_fp = input_fingerprint(files + used) if files else None
        summary["input_fp"] = input_fp
        if len(D):
            P = per_seed(D); P.to_csv(out / "per_seed.csv", index=False)
            M = P[P.method == "mellinger_cmd100"]
            if len(M):
                M.drop(columns=["src_sim", "seed", "policy_key", "src_engine"]).to_csv(out / "mellinger.csv", index=False)
            fams = P[P.method != "mellinger_cmd100"][["method", "train_cond"]].drop_duplicates().to_dict("records")
            # các họ phương pháp ghi chung file (cột method, train_cond); E1/E2/E2b tính riêng từng họ, không trộn
            for k in ("E1", "E2", "E2b"):
                status[k] = {}
            tops = {}
            parts = {}
            for fam in fams:
                tag = f"{fam['method']}|{fam['train_cond']}"
                Pf = P[(P.method == fam["method"]) & (P.train_cond == fam["train_cond"])]
                sub = out / ("_fam_" + tag.replace("|", "__")); sub.mkdir(exist_ok=True)
                status["E1"][tag] = e1(Pf, sub, fam)
                st, top, _ = e2(Pf, sub, a.select_top and fam["train_cond"] == "nominal", fam, input_fp, a.screen_subset)
                status["E2"][tag] = st
                status["E2b"][tag] = e2b(Pf, sub, top, fam)
                if top: tops[tag] = top
                parts[tag] = sub
            for f in ("E1_matrix.csv", "E1_engine_control.csv", "E1_groups.csv", "E2_sensitivity.csv", "E2_robustness.csv", "E2_decomposition.csv",
                      "E2_interaction.csv", "E2b_transfer.csv"):
                X = [d for d in (read_csv_safe(p / f) for p in parts.values()) if d is not None]
                if X:
                    pd.concat(X, ignore_index=True).to_csv(out / f, index=False)
            for f in ("E1_matrix.md", "E2_sensitivity.md", "E2_robustness.md"):
                txt = [(p / f).read_text(encoding="utf-8") for p in parts.values() if (p / f).exists()]
                if txt:
                    (out / f).write_text("\n\n".join(txt), encoding="utf-8")
            if tops:
                main_top = next(iter(tops.values())) if len(tops) == 1 else dict(status="OK", per_family=tops)
                json.dump(main_top, open(out / "E2_top.json", "w"), indent=1, ensure_ascii=False)
                summary["TOP"] = {k: v.get("TOP") for k, v in tops.items()}
            summary.update(n_episodes=len(D), families=[f"{f['method']}|{f['train_cond']}" for f in fams],
                           actors=int(D[D.method != "mellinger_cmd100"].policy_key.nunique()))
        rc = 0
    except DataGateError as e:
        status["FAIL"] = str(e); rc = 2
        for f in out.glob("_fam_*/E2_top.json"):   # TOP bị từ chối → để file FAIL ở thư mục chính (không để trống, không để bản cũ)
            if json.load(open(f)).get("status") == "FAIL":
                shutil.copyfile(f, out / "E2_top.json")
        print("FAIL (cổng dữ liệu):", e)
    json.dump(dict(summary=summary, status=status), open(out / "STATS_STATUS.json", "w"), indent=1, ensure_ascii=False, default=str)
    parts_md = ["# STATS E4", "", "```", json.dumps(dict(summary=summary, status=status), indent=1, ensure_ascii=False, default=str), "```"]
    for f in ("E1_matrix.md", "E2_sensitivity.md", "E2_robustness.md", "ckpt_stability.md"):
        if (out / f).exists() and rc == 0:
            parts_md += ["", f"## {f}", "", (out / f).read_text(encoding="utf-8")]
    (out / "STATS_E4.md").write_text("\n".join(parts_md), encoding="utf-8")
    print(json.dumps(dict(summary=summary, status=status), ensure_ascii=False, default=str)[:3000])
    return rc


if __name__ == "__main__":
    sys.exit(main())
