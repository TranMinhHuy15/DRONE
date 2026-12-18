"""G4a (11/12 [SAU G3b]): probe tuyến tính — lớp ẩn cuối của actor có mã hóa trạng thái motor bị che khuất không?

python -m experiments.probe_g4 --actors <G3_FROZEN.json>,<G3B_FROZEN.json> --runs <thư mục runs G3>,<thư mục runs G3B> --out <thư mục>
       [--arms nom_h1,nom_h8,nom_h8m] [--n-ep 12] [--stride 2] [--conds <24 điểm lưới>]

Chỉ dùng split **val_p4** (tập 0 … n_ep−1 mỗi điểm lưới) — không đụng test_p4/test_p5. Actor đọc từ danh sách đã chốt, kiểm sha256.
Mỗi bước (lấy 1/stride bước), TRƯỚC khi actor hành động, ghi:
  x  = quan sát đã chuẩn hóa (đầu vào mạng)          h = lớp ẩn cuối (64, tanh)
  u  = lệnh motor ĐANG ÁP (đơn vị lệnh 0–1) = (RPM bước trước / RADS2RPM − offset) / gain   (u = c_hover lúc reset)
  c  = lệnh của action a_{t−1} = action_to_cmd(a_prev)
  gap = u − c   (độ lệch do trễ + quán tính motor; = 0 khi d = 0 và τ = 0) — MÔ TẢ (một phần gap suy ra tầm thường từ c vì c có trong
                 đầu vào của mọi nhánh, nên gap không dùng cho kiểm định)
  resid = u − û(c), û = ridge từ c (4 chiều) → u, fit trên tập train của probe: phần trạng thái motor KHÔNG suy ra được từ a_{t−1}.
                 ĐÍCH CHÍNH của kiểm định (stats_g4 họ M).
Probe: hồi quy ridge (chuẩn hóa đặc trưng theo tập train), α chọn trên tách trong của tập train. Chia theo TẬP (episode):
  tập 0 … ⌊2n/3⌋−1 = train (trong đó 3/4 đầu = train-trong, 1/4 sau = chọn α), còn lại = test. Một probe/actor, gộp 24 điểm.
R² = trung bình 4 motor của 1 − SSE/SST trên tập test (SST quanh trung bình test). Báo cáo thêm R² từng điểm lưới (cùng probe).
Đầu ra: probe_r2.csv (actor × đặc trưng {hidden,input} × đích {resid,gap,applied} × phạm vi {all, từng điểm}), probe_meta.json.
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
GROUP = "val_p4"


def forward(pol, obs):
    """(x chuẩn hóa, lớp ẩn cuối, action) — cùng phép tính với NumpyPolicy.__call__."""
    x = pol.normalize(obs); h = x
    for W, b in zip(pol.W[:-1], pol.b[:-1]):
        h = np.tanh(h @ W.T + b)
    return x, h, np.clip(h @ pol.W[-1].T + pol.b[-1], -1.0, 1.0)


def applied_cmd(env, rpm):
    from xsim_core.actuator import RADS2RPM
    return (np.asarray(rpm, float) / RADS2RPM - env.act.offset) / env.act.gain


def rollout(env, pol, ref, seed, stride=2):
    """Một tập; trả (mảng X, H, U, C, completed). Bản ghi lấy trước khi hành động ở bước k (k % stride == 0)."""
    from envs.track_env import action_to_cmd
    obs, _ = env.reset(seed=int(seed), options=dict(ref=ref))
    u = np.asarray(env.c_hover, float).copy()
    X, H, U, C = [], [], [], []
    crashed = False
    for k in range(env.max_steps):
        x, h, a = forward(pol, obs)
        if k % stride == 0:
            X.append(x); H.append(h); U.append(u.copy()); C.append(action_to_cmd(np.asarray(env.a_prev, float)))
        obs, r, term, trunc, inf = env.step(a)
        u = applied_cmd(env, inf["rpm"])
        if term:
            crashed = True; break
    k_done = k + 1
    return (np.asarray(X, np.float32), np.asarray(H, np.float32), np.asarray(U, np.float32), np.asarray(C, np.float32),
            bool((not crashed) and k_done == env.max_steps))


def split_eps(n_ep):
    n_tr = (2 * n_ep) // 3
    n_in = max(1, (3 * n_tr) // 4)
    return list(range(n_in)), list(range(n_in, n_tr)), list(range(n_tr, n_ep))


def r2(Y, P):
    Y, P = np.asarray(Y, float), np.asarray(P, float)
    sst = ((Y - Y.mean(0)) ** 2).sum(0); sse = ((Y - P) ** 2).sum(0)
    ok = sst > len(Y) * 1e-8          # đích gần hằng (vd. d = 0, τ = 0: resid ≈ 0) → bỏ motor đó
    return float(np.mean(1 - sse[ok] / sst[ok])) if ok.any() else float("nan")


class Ridge:
    def fit(self, F, Y, alpha):
        F, Y = np.asarray(F, float), np.asarray(Y, float)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-8
        self.ym = Y.mean(0)
        Z = (F - self.mu) / self.sd
        A = Z.T @ Z + alpha * len(Z) * np.eye(Z.shape[1])
        self.B = np.linalg.solve(A, Z.T @ (Y - self.ym))
        return self

    def predict(self, F):
        return ((np.asarray(F, float) - self.mu) / self.sd) @ self.B + self.ym


def fit_probe(F, Y, ep, inner, val, test):
    """Chọn α trên (inner → val), fit lại trên inner+val, đánh giá trên test. Trả (model, alpha, r2_test, mask_test)."""
    mi, mv, mt = np.isin(ep, inner), np.isin(ep, val), np.isin(ep, test)
    best = max(ALPHAS, key=lambda a: r2(Y[mv], Ridge().fit(F[mi], Y[mi], a).predict(F[mv])))
    m = Ridge().fit(F[mi | mv], Y[mi | mv], best)
    return m, best, r2(Y[mt], m.predict(F[mt])), mt


def collect(policy_path, conds, n_ep, stride, sim="cf", engine="first_principles", make_env=None):
    from envs.track_env_e4 import obs_kw
    from experiments.eval_e4 import episodes
    from xsim_core.policy_io import NumpyPolicy
    pol = NumpyPolicy(policy_path)
    if make_env is None:
        from envs.track_env_e4 import TrackEnvE4
        make_env = lambda cond: TrackEnvE4(sim, engine, cond=cond, level="L2", **obs_kw(pol.meta))
    eps = episodes(GROUP)[:n_ep]
    rows, comp = [], []
    for cond in conds:
        env = make_env(cond)
        try:
            for i, (ref, s, label) in enumerate(eps):
                X, H, U, C, done = rollout(env, pol, ref, s, stride)
                rows.append((cond, i, X, H, U, C)); comp.append(dict(cond=cond, ep=i, completed=done, n=len(X)))
        finally:
            env.close()
    cat = lambda j: np.concatenate([r[j] for r in rows])
    cond_arr = np.concatenate([[r[0]] * len(r[2]) for r in rows]); ep_arr = np.concatenate([[r[1]] * len(r[2]) for r in rows])
    return dict(X=cat(2), H=cat(3), U=cat(4), C=cat(5), cond=cond_arr, ep=ep_arr), pd.DataFrame(comp)


def analyse(S, n_ep, ident):
    inner, val, test = split_eps(n_ep)
    out = []
    tr = np.isin(S["ep"], inner + val)
    base = Ridge().fit(S["C"][tr], S["U"][tr], 1e-6)          # û(c): phần u suy ra tuyến tính từ a_{t−1}
    targets = dict(resid=S["U"] - base.predict(S["C"]), gap=S["U"] - S["C"], applied=S["U"])
    for feat in ("hidden", "input"):
        F = S["H"] if feat == "hidden" else S["X"]
        for tname, Y in targets.items():
            m, alpha, r_all, mt = fit_probe(F, Y, S["ep"], inner, val, test)
            P = m.predict(F)
            out.append(dict(**ident, feature=feat, target=tname, scope="all", r2=r_all, rmse=float(np.sqrt(np.mean((Y[mt] - P[mt]) ** 2))),
                            sd_target=float(Y[mt].std()), n_test=int(mt.sum()), alpha=alpha))
            for cond in np.unique(S["cond"]):
                mc = mt & (S["cond"] == cond)
                if mc.sum() < 20:
                    continue
                out.append(dict(**ident, feature=feat, target=tname, scope=str(cond), r2=r2(Y[mc], P[mc]),
                                rmse=float(np.sqrt(np.mean((Y[mc] - P[mc]) ** 2))), sd_target=float(Y[mc].std()), n_test=int(mc.sum()), alpha=alpha))
    return out


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def actor_list(frozen_files, run_dirs, arms):
    acts = []
    for f in frozen_files:
        for a in json.load(open(f))["actors"]:
            if a["arm"] in arms and a["run"] not in {x["run"] for x in acts}:
                acts.append(a)
    for a in acts:
        cands = [Path(d) / a["run"] / "policy_selected.npz" for d in run_dirs if (Path(d) / a["run"] / "policy_selected.npz").exists()]
        if not cands:
            raise FileNotFoundError(f"không thấy actor {a['run']} trong {run_dirs}")
        a["path"] = str(cands[0])
        got = sha256_file(cands[0])
        if got != a["policy_sha256"]:
            raise ValueError(f"{a['run']}: sha256 khác danh sách chốt ({got[:12]} ≠ {a['policy_sha256'][:12]})")
        a["seed"] = int(a["run"].rsplit("_s", 1)[1])
    return acts


def main(argv=None):
    from xsim_core.conditions_e4 import ACT_GRID
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors", required=True, help="các file *_FROZEN.json, ngăn bằng dấu phẩy")
    ap.add_argument("--runs", required=True, help="các thư mục chứa run, ngăn bằng dấu phẩy")
    ap.add_argument("--arms", default="nom_h1,nom_h8,nom_h8m"); ap.add_argument("--n-ep", type=int, default=12)
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--conds", default=",".join(ACT_GRID))
    ap.add_argument("--only-run", default="", help="chỉ một run (để chạy song song / smoke)"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    assert a.n_ep <= 20, "val_p4 có 20 tập/điểm"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    acts = actor_list(a.actors.split(","), a.runs.split(","), a.arms.split(","))
    if a.only_run:
        acts = [x for x in acts if x["run"] == a.only_run]; assert acts, a.only_run
    conds = a.conds.split(",")
    for act in acts:
        f = out / f"probe_{act['run']}.csv"
        if f.exists():
            print("đã có", f.name); continue
        t0 = time.time()
        S, comp = collect(act["path"], conds, a.n_ep, a.stride)
        ident = dict(arm=act["arm"], seed=act["seed"], run=act["run"], policy_sha256=act["policy_sha256"])
        R = pd.DataFrame(analyse(S, a.n_ep, ident))
        comp.assign(**ident).to_csv(out / f"comp_{act['run']}.csv", index=False)
        R.to_csv(f, index=False)
        ra = R[(R.scope == "all")].set_index(["feature", "target"]).r2
        print(f"[probe] {act['arm']} s{act['seed']}: R² resid hidden {ra[('hidden', 'resid')]:.3f} input {ra[('input', 'resid')]:.3f} | "
              f"{len(S['X'])} mẫu, {time.time() - t0:.0f} s", flush=True)
    files = sorted(out.glob("probe_track_*.csv"))
    D = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame()
    want = {x["run"] for x in actor_list(a.actors.split(","), a.runs.split(","), a.arms.split(","))} if not a.only_run else {acts[0]["run"]}
    got = set(D.run) if len(D) else set()
    gate = dict(expected=len(want), got=len(want & got), ok=want <= got)
    if not a.only_run and len(D):
        D.to_csv(out / "probe_r2.csv", index=False)
    json.dump(dict(gate=gate, args=vars(a), split=GROUP, alphas=ALPHAS, split_eps=split_eps(a.n_ep)), open(out / "probe_meta.json", "w"), indent=1)
    print(f"GATE probe_g4: {'ĐỦ' if gate['ok'] else 'THIẾU'} {gate['got']}/{gate['expected']}")
    return 0 if gate["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
