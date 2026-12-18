"""Sinh notebook trực quan A–Z cho G0 → G3b (đọc các ket_qua_g*.zip, không chạy simulator).
python make_nb_az.py <file .ipynb ra>
"""
import json, sys

CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md(r"""
# Drone RL xe B · Trực quan toàn bộ quá trình G0 → G3b (A–Z)

Notebook này **chỉ đọc kết quả đã chạy** (các `ket_qua_g*.zip`), không train hay đánh giá lại. Chạy được trên máy (Windows) hoặc Colab trong vài phút.

| Mục | Nội dung |
|---|---|
| A | Tổng quan quy trình và quy tắc của từng giai đoạn |
| B | G0 · thiết lập: xe, actuator, quan sát, reward, lưới actuator, DR |
| C | Tham số train của mọi run (PPO, môi trường, thời gian, cổng train) |
| D | Đường học (reward, độ dài tập, entropy, KL, learning rate) |
| E | Chọn checkpoint trên val |
| F | Đánh giá trên lưới 24 điểm: heatmap, vùng bay được, đánh đổi chính xác |
| G | Thống kê đã khóa trước (G3, G3b) |
| H | Nhất quán qua các giai đoạn + điểm neo pyb/mj |
| I | Kiểm toàn vẹn |

**Cách dùng:** sửa `ROOT` ở ô dưới nếu thư mục dự án khác, rồi Run all. Hình được lưu vào `ROOT/viz_az/`.
""")

code(r"""
# ===== THAM SỐ (sửa ở đây) =====
from pathlib import Path
import os
ROOT = Path(os.environ.get("XSIM_ROOT", r"D:\uav-drone-project"))      # thư mục dự án
ZIPS = {                                                                 # kết quả từng giai đoạn
    "G1":  ROOT / "g1-xe-b/v1b/colab_results/ket_qua_g1.zip",
    "G2":  ROOT / "g2-xe-b/v1/colab_results/ket_qua_g2.zip",
    "G3":  ROOT / "g3-xe-b/v1/colab_results/ket_qua_g3.zip",
    "G3b": ROOT / "g3b-xe-b/v1/colab_results/ket_qua_g3b.zip",
}
CACHE = ROOT / "viz_az" / "_cache"          # nơi giải nén
FIG = ROOT / "viz_az"                        # nơi lưu hình
SAVE_FIG = True
""")

code(r"""
import json, zipfile, re, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
try:
    display
except NameError:                     # chạy ngoài Jupyter
    display = print
FIG.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
STAGE = {}
for st, z in ZIPS.items():
    d = CACHE / st
    if not z.exists():
        print(f"[{st}] THIẾU {z} — bỏ qua giai đoạn này"); continue
    if not (d / ".ok").exists() or (d / ".ok").read_text() != str(z.stat().st_mtime):
        zipfile.ZipFile(z).extractall(d); (d / ".ok").write_text(str(z.stat().st_mtime))
    STAGE[st] = d
    print(f"[{st}] {z.name}: {len(list((d / 'runs').glob('track_*')))} run, {len(list((d / 'eval').glob('*/eval_e4.csv')))} file đánh giá")

def savefig(fig, name):
    if SAVE_FIG: fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.show()

ROLE = {"nominal": "nom", "act_slow": "oracle_slow", "dr_act_meas": "drm", "dr_act_common": "dr"}
ARM_ORDER = ["nom_h1", "nom_h1r", "nom_h4", "nom_h8m", "nom_h8", "nom_h16", "dr_h1", "drm_h8", "oracle_slow_h8"]
COL = {"nom_h1": "#7f7f7f", "nom_h1r": "#bcbd22", "nom_h4": "#9edae5", "nom_h8m": "#c49c94", "nom_h8": "#1f77b4", "nom_h16": "#17becf",
       "dr_h1": "#ff9896", "drc_h1": "#ff9896", "drm_h8": "#d62728", "oracle_slow_h8": "#2ca02c"}
def arm_of_cfg(c):
    h = c.get("act_hist", 1) or 1; fl = ("m" if c.get("hist_mode", "real") == "hover" else "") + ("r" if c.get("obs_rpm") else "")
    return f"{ROLE.get(c['cond'], c['cond'])}_h{h}{fl}"
def sort_arms(a): return sorted(a, key=lambda x: ARM_ORDER.index(x) if x in ARM_ORDER else 99)
""")

# ---------------------------------------------------------------- A
md(r"""
## A. Tổng quan quy trình

Câu hỏi: policy PPO điều khiển cấp motor bay được trên **vùng actuator rộng tới đâu**, và **lịch sử action** trong quan sát có mở rộng vùng đó không?
Thước đo chính: **vùng bay được** = số điểm (trên lưới 24 điểm trễ × τ) có completion ≥ 0,9.
""")
code(r"""
A = pd.DataFrame([
    ("G0", "07–08/12", "Code: lịch sử action N_H, lưới 24 điểm, split val_p4/test_p4, DR đo", "—", "—", "test bit-trùng với code cũ khi N_H=1"),
    ("G1", "08/12", "Sàng lọc độ dài lịch sử N_H ∈ {1,4,8,16} + oracle-slow", "val_p4 (20 tập/điểm)", "0, 1", "chọn N_H* = 8 (h16 vùng rộng nhưng sai số 10,9 cm > ngưỡng)"),
    ("G2", "08–09/12", "Sàng lọc: đối chứng hover (h8m), RPM (h1r), DR theo khoảng đo (drm)", "val_p4", "0, 1", "D1 đạt, D2 trượt vì độ chính xác, D3 hợp lệ → G3 dùng nom_h8"),
    ("G3", "09–10/12", "Xác nhận H1: nom_h8 vs nom_h1 (+ drm, oracle)", "test_p4 (30 tập/điểm, mở 1 lần)", "100–104", "H1 XÁC NHẬN: vùng +5,0 [3,8; 6,2], p_Holm 0,004"),
    ("G3b", "10–11/12", "Xác nhận cơ chế H2: nom_h8 vs nom_h8m (hover)", "test_p5 (mới, mở 1 lần)", "100–104", "H2 XÁC NHẬN: vùng +5,2 [3,8; 6,6], p_Holm 0,006"),
], columns=["Giai đoạn", "Ngày", "Việc", "Dữ liệu đánh giá", "Seed", "Kết luận theo quy tắc khóa"])
display(A)
""")

# ---------------------------------------------------------------- B
md(r"""
## B. G0 · Thiết lập (đọc từ `config.json` của run)

### B1. Xe, actuator, môi trường, reward
""")
code(r"""
cfg0 = json.load(open(next((STAGE.get("G3") or next(iter(STAGE.values()))).glob("runs/track_*nominal_h8_B_s*")) / "config.json"))
E, P = cfg0["env"], cfg0["env"]["plant"]
veh = P.get("vehicle", {}); par = P["params"]
B1 = pd.DataFrame([
    ("Xe", veh.get("vehicle_id"), "IDSIA Crazyflie 2.1 Brushless"),
    ("Khối lượng", f"{par['mass']*1000:.1f} g", veh.get("labels", {}).get("mass_kg", "")),
    ("Quán tính J (xx, yy, zz)", ", ".join(f"{v:.3e}" for v in veh.get("J_diag", [])), "kg·m²"),
    ("Cánh tay L_xy", f"{par['L_xy']*1000:.2f} mm", ""),
    ("kF (rpm²→N)", f"{veh.get('kF_rpm', 0):.3e}", veh.get("labels", {}).get("kF_rads", "")),
    ("kM (rpm²→N·m)", f"{veh.get('kM_rpm', 0):.3e}", ""),
    ("RPM tối đa", par["rpm_max"], ""),
    ("Mô hình vật lý", f"{P['adapter']} / {P['engine']} + {P.get('phys_mods')}", f"sim {P['sim_freq']} Hz, ctrl {P['ctrl_freq']} Hz"),
    ("Tần số policy", f"{E['policy_freq']} Hz ({E['n_sub']} bước con)", f"tập {E['episode_s']} s = {int(E['policy_freq']*E['episode_s'])} bước"),
    ("Action", E["action"], f"lệnh motor, map mid {E['cmd_map']['mid']} ± {E['cmd_map']['half']}"),
    ("Quỹ đạo tham chiếu", E["ref"], "split train, mức L2"),
    ("Reward", json.dumps(E["reward"]), "σ_p vị trí, phạt hướng lên, ω, Δa, crash"),
    ("Điều kiện crash", json.dumps(E["crash"]), ""),
    ("Khởi tạo ngẫu nhiên", json.dumps(E["init"]), "m, m/s, độ"),
], columns=["Mục", "Giá trị", "Ghi chú"])
display(B1)
""")
md(r"""
### B2. Bố cục quan sát theo N_H (lịch sử action)

Quan sát cơ sở 25 chiều kết thúc bằng a_{t−1}; mỗi bước lịch sử thêm thêm 4 chiều. `hist_mode="hover"` (h8m) giữ cùng chiều nhưng điền action hover → không có thông tin.
""")
code(r"""
parts = [("sai số vị trí", 3), ("sai số vận tốc", 3), ("gia tốc tham chiếu", 3), ("ma trận quay", 9), ("ω", 3), ("a(t−1)", 4)]
fig, ax = plt.subplots(figsize=(9, 2.4))
for i, nh in enumerate([1, 4, 8, 16]):
    x = 0
    for nm, w in parts:
        ax.barh(i, w, left=x, color="#c7c7c7" if nm != "a(t−1)" else "#1f77b4", edgecolor="w"); x += w
    for k in range(nh - 1):
        ax.barh(i, 4, left=x, color="#aec7e8", edgecolor="w"); x += 4
    ax.text(x + 1, i, f"{x} chiều", va="center")
ax.set_yticks(range(4)); ax.set_yticklabels([f"N_H={n}" for n in [1, 4, 8, 16]]); ax.set_xlabel("chiều quan sát"); ax.grid(False)
ax.set_title("Quan sát actor: 25 chiều cơ sở (xám) + a(t−1) (xanh đậm) + lịch sử a(t−2..t−N_H) (xanh nhạt)")
savefig(fig, "B2_obs_layout")
""")
md(r"""
### B3. Lưới actuator 24 điểm (trễ × τ) và đáp ứng bậc thang lệnh → RPM

Trễ d tính theo bước policy (10 ms). Điểm neo: **thật-đo** (d1, τ30 — từ dữ liệu IDSIA), **cf-native d1/d2** (d1–2, τ60 — motor mặc định Crazyflow).
""")
code(r"""
DELAYS, TAUS = [0, 1, 2, 3], [0, 15, 30, 45, 60, 80]
ANCH = {"thật-đo": (1, 30), "cf-native d1": (1, 60), "cf-native d2": (2, 60)}
t = np.linspace(0, 0.3, 601)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
for d in DELAYS:
    for tau in TAUS:
        td = t - d * 0.01
        y = np.where(td < 0, 0, 1 if tau == 0 else 1 - np.exp(-np.clip(td, 0, None) / (tau / 1000)))
        hi = (d, tau) in ANCH.values()
        axs[0].plot(t * 1000, y, lw=2 if hi else 0.6, color=plt.cm.viridis(d / 3), alpha=1 if hi else 0.45)
axs[0].set_xlabel("thời gian sau lệnh (ms)"); axs[0].set_ylabel("RPM chuẩn hóa"); axs[0].set_title("Đáp ứng bậc thang 24 điểm (đậm = điểm neo; màu = trễ)")
M = np.zeros((4, 6))
axs[1].imshow(M, cmap=ListedColormap(["#f0f0f0"]), aspect="auto")
for (nm, (d, tau)) in ANCH.items():
    axs[1].scatter(TAUS.index(tau), d, s=250, marker="*", color="#d62728"); axs[1].annotate(nm, (TAUS.index(tau), d), xytext=(6, 6), textcoords="offset points")
axs[1].add_patch(plt.Rectangle((TAUS.index(30) - .5, .5), 3, 2, fill=False, ec="#d62728", ls="--", lw=1.5))
axs[1].text(TAUS.index(30) - .4, 2.8, "hộp DR đo (drm): trễ {1,2} × τ U[30,60] ms", color="#d62728", fontsize=8)
axs[1].set_xticks(range(6)); axs[1].set_xticklabels(TAUS); axs[1].set_yticks(range(4)); axs[1].set_xlabel("τ (ms)"); axs[1].set_ylabel("trễ (bước 10 ms)")
axs[1].set_title("Lưới đánh giá 24 điểm"); axs[1].grid(False)
savefig(fig, "B3_actuator_grid")
""")
md("### B4. Phân bố actuator thật sự được rút trong lúc train DR (từ `monitor.csv`)")
code(r"""
rows = []
for st, d in STAGE.items():
    for f in d.glob("runs/track_*dr_act_meas*/monitor/seg000/env*.monitor.csv"):
        m = pd.read_csv(f, skiprows=1)
        if "dr_delay" in m: rows.append(m.assign(stage=st, run=f.parts[-4][-4:]))
if rows:
    M = pd.concat(rows); fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
    M.dr_delay.value_counts(normalize=True).sort_index().plot.bar(ax=axs[0], color="#d62728"); axs[0].set_title(f"trễ rút được ({len(M):,} tập)"); axs[0].set_xlabel("bước")
    axs[1].hist(M.dr_tau * 1000, bins=30, color="#d62728", alpha=.8); axs[1].set_title("τ rút được"); axs[1].set_xlabel("ms")
    savefig(fig, "B4_dr_samples")
else:
    print("Không có run DR")
""")

# ---------------------------------------------------------------- C
md(r"""
## C. Tham số train của mọi run

Mỗi dòng là một run: cấu hình, thời gian, và **cổng train** (reward tăng, parity xuất policy, crash cuối train).
""")
code(r"""
R = []
for st, d in STAGE.items():
    for rd in sorted(d.glob("runs/track_*")):
        c = json.load(open(rd / "config.json")); r = json.load(open(rd / "result.json")); g = r["gate"]
        s = json.load(open(rd / "select_ckpt.json")) if (rd / "select_ckpt.json").exists() else {}
        R.append(dict(stage=st, arm=arm_of_cfg(c), seed=c["seed"], cond=c["cond"], act_hist=c.get("act_hist", 1), hist_mode=c.get("hist_mode", "real"),
                      obs_rpm=c.get("obs_rpm", False), steps=r["meta"]["steps"], train_h=round(r["train_seconds"] / 3600, 2), fps=round(r["steps_per_s_overall"]),
                      episodes=g.get("episodes"), rew_first10=round(g.get("reward_first10pct", np.nan), 1), rew_last10=round(g.get("reward_last10pct", np.nan), 1),
                      crash_last10=g.get("crash_rate_last10pct"), parity=g.get("export_parity"), gate=g.get("pilot_gate"),
                      sel_step=s.get("selected", {}).get("step"), sel_val_comp=s.get("selected", {}).get("comp"), learned_ok=s.get("learned_ok"),
                      reused_from_G3=(st == "G3b" and c["seed"] >= 100 and arm_of_cfg(c) in ("nom_h1", "nom_h8")), dir=str(rd)))
RUNS = pd.DataFrame(R)
display(RUNS.drop(columns="dir"))
print(f"{len(RUNS)} run | cổng train đạt {int(RUNS.gate.sum())}/{len(RUNS)} | learned_ok {int(RUNS.learned_ok.fillna(False).sum())}/{len(RUNS)} | "
      f"parity tối đa {RUNS.parity.max():.2e} | tổng giờ train {RUNS.train_h.sum():.1f} h")
""")
code(r"""
ppo = cfg0["ppo"]
display(pd.DataFrame([("thuật toán", "PPO (stable-baselines3), cấu hình " + ppo["config"]), ("mạng", f"MLP pi {ppo['policy_kwargs']['net_arch']['pi']}, vf {ppo['policy_kwargs']['net_arch']['vf']}"),
    ("n_envs × n_steps", f"{cfg0['n_envs']} × {ppo['n_steps']} = {cfg0['n_envs']*ppo['n_steps']} bước/lượt cập nhật"), ("batch, epoch", f"{ppo['batch_size']}, {ppo['n_epochs']}"),
    ("γ, λ_GAE", f"{ppo['gamma']}, {ppo['gae_lambda']}"), ("clip, target_kl", f"{ppo['clip_range']}, {ppo['target_kl']}"),
    ("learning rate", f"{ppo['lr_schedule']['lr0']} → {ppo['lr_schedule']['lr_end']} tuyến tính theo {ppo['lr_schedule']['horizon']:,} bước"),
    ("tổng bước", f"{cfg0['steps']:,}, lưu ckpt mỗi {cfg0['ckpt_every']:,}")], columns=["PPO", "giá trị"]))
fig, ax = plt.subplots(figsize=(9, 2.8))
for st, x in RUNS.groupby("stage", sort=False):
    ax.scatter(x.train_h, x.fps, label=st, s=25)
ax.set_xlabel("thời gian train (h)"); ax.set_ylabel("bước/s"); ax.set_title("Chi phí train mỗi run (Colab CPU, 2 tiến trình song song)"); ax.legend()
savefig(fig, "C_train_cost")
""")

# ---------------------------------------------------------------- D
md(r"""
## D. Đường học (từ `logs/seg000/progress.csv`)

Nét mảnh = từng seed, nét đậm = trung bình. Reward tối đa lý thuyết ≈ 1000 (1000 bước, thưởng ≤ 1/bước).
""")
code(r"""
def prog(rd):
    f = Path(rd) / "logs/seg000/progress.csv"
    return pd.read_csv(f) if f.exists() else None
KEYS = [("rollout/ep_rew_mean", "reward TB/tập"), ("rollout/ep_len_mean", "độ dài tập (bước)"), ("train/std", "độ lệch chuẩn action"),
        ("train/approx_kl", "approx KL"), ("train/explained_variance", "explained variance"), ("train/learning_rate", "learning rate")]
for st in STAGE:
    S = RUNS[RUNS.stage == st]
    fig, axs = plt.subplots(2, 3, figsize=(13, 5.5)); axs = axs.ravel()
    for arm in sort_arms(S.arm.unique()):
        curves = [p for p in (prog(r) for r in S[S.arm == arm].dir) if p is not None]
        for k, (key, lab) in enumerate(KEYS):
            ser = []
            for p in curves:
                if key in p:
                    q = p[["time/total_timesteps", key]].dropna(); axs[k].plot(q.iloc[:, 0] / 1e6, q.iloc[:, 1], color=COL.get(arm), lw=.5, alpha=.35)
                    ser.append(q.set_index("time/total_timesteps")[key])
            if ser:
                m = pd.concat(ser, axis=1).sort_index().interpolate().mean(axis=1).rolling(5, min_periods=1).mean()
                axs[k].plot(m.index / 1e6, m.values, color=COL.get(arm), lw=2, label=arm if k == 0 else None)
            axs[k].set_title(lab); axs[k].set_xlabel("triệu bước")
    axs[0].legend(fontsize=7); fig.suptitle(f"{st} · đường học ({len(S)} run)", y=1.01)
    fig.tight_layout(); savefig(fig, f"D_learning_{st}")
""")

# ---------------------------------------------------------------- E
md(r"""
## E. Chọn checkpoint trên val (`select_ckpt.json`)

Quy tắc khóa: completion val cao nhất → trong các ckpt có RMSE_pad ≤ 1,02 × nhỏ nhất → lấy ckpt muộn nhất. Ngôi sao = ckpt được chọn.
Run DR được chấm trên 4 góc hộp đo; run khác trên điểm train.
""")
code(r"""
for st in STAGE:
    S = RUNS[RUNS.stage == st]; arms = sort_arms(S.arm.unique())
    fig, axs = plt.subplots(2, len(arms), figsize=(3.2 * len(arms), 5), squeeze=False)
    for j, arm in enumerate(arms):
        for _, r in S[S.arm == arm].iterrows():
            f = Path(r.dir) / "select_ckpt.json"
            if not f.exists(): continue
            s = json.load(open(f)); C = pd.DataFrame(s["candidates"])
            axs[0, j].plot(C.step / 1e6, C.comp, "o-", ms=3, lw=1, label=f"s{r.seed}")
            axs[1, j].plot(C.step / 1e6, C.rmse_pad * 100, "o-", ms=3, lw=1)
            sel = s["selected"]; axs[0, j].plot(sel["step"] / 1e6, sel["comp"], "*", ms=12, color="k"); axs[1, j].plot(sel["step"] / 1e6, sel["rmse_pad"] * 100, "*", ms=12, color="k")
        axs[0, j].set_title(arm); axs[0, j].set_ylim(-0.02, 1.05); axs[0, j].axhline(0.95, ls=":", c="gray"); axs[1, j].set_xlabel("triệu bước")
        axs[0, j].legend(fontsize=6)
    axs[0, 0].set_ylabel("completion val"); axs[1, 0].set_ylabel("RMSE_pad val (cm)")
    fig.suptitle(f"{st} · completion và sai số trên val theo checkpoint", y=1.01); fig.tight_layout(); savefig(fig, f"E_ckpt_{st}")
display(RUNS.pivot_table(index=["stage", "arm"], values="sel_step", aggfunc=lambda v: ", ".join(f"{int(x/1000)}k" for x in v)))
""")

# ---------------------------------------------------------------- F
md(r"""
## F. Đánh giá trên lưới 24 điểm

### F1. Heatmap completion (trung bình các seed) cho mỗi nhánh, mỗi giai đoạn
Ô viền đỏ = điểm neo; số = completion. Vùng bay được = số ô ≥ 0,9.
""")
code(r"""
GRID = {st: pd.read_csv(next(d.glob("STATS_*/*_grid.csv"))) for st, d in STAGE.items()}
REG = {st: pd.read_csv(next(d.glob("STATS_*/*_regions.csv"))) for st, d in STAGE.items()}
if "G2" in REG:   # stats G2 gộp lại số G1 để so → ở đây chỉ giữ nhánh G2 tự train (tránh đếm trùng)
    own = set(RUNS[RUNS.stage == "G2"].arm); REG["G2"] = REG["G2"][REG["G2"].arm.isin(own)]; GRID["G2"] = GRID["G2"][GRID["G2"].arm.isin(own)]
for st, G in GRID.items():
    arms = sort_arms(G.arm.unique()); n = len(arms)
    fig, axs = plt.subplots(1, n, figsize=(2.9 * n, 2.6), squeeze=False)
    for j, arm in enumerate(arms):
        M = G[G.arm == arm].pivot_table(index="delay", columns="tau_ms", values="completion").reindex(index=DELAYS, columns=TAUS)
        ax = axs[0, j]; ax.imshow(M.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        for i in range(4):
            for k in range(6):
                v = M.values[i, k]; ax.text(k, i, "" if np.isnan(v) else f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center", fontsize=6.5)
        for (d_, t_) in ANCH.values(): ax.add_patch(plt.Rectangle((TAUS.index(t_) - .5, d_ - .5), 1, 1, fill=False, ec="red", lw=1.5))
        reg = REG[st][REG[st].arm == arm].region
        ax.set_title(f"{arm}\nvùng {reg.mean():.1f}/24 ({';'.join(map(str, reg))})", fontsize=8)
        ax.set_xticks(range(6)); ax.set_xticklabels(TAUS, fontsize=7); ax.set_yticks(range(4)); ax.grid(False)
        ax.set_xlabel("τ (ms)", fontsize=7)
    axs[0, 0].set_ylabel("trễ (bước)")
    fig.suptitle(f"{st} · completion trên lưới actuator", y=1.08); savefig(fig, f"F1_grid_{st}")
""")
md("### F2. Vùng bay được theo seed và đánh đổi với sai số bám ở điểm thật-đo")
code(r"""
fig, axs = plt.subplots(1, len(REG), figsize=(3.6 * len(REG), 3.2), sharey=True, squeeze=False)
for j, (st, Rg) in enumerate(REG.items()):
    arms = sort_arms(Rg.arm.unique())
    for i, arm in enumerate(arms):
        v = Rg[Rg.arm == arm].region.values
        axs[0, j].scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color=COL.get(arm), s=22, zorder=3)
        axs[0, j].plot([i - .25, i + .25], [v.mean()] * 2, color="k", lw=2)
    axs[0, j].set_xticks(range(len(arms))); axs[0, j].set_xticklabels(arms, rotation=40, ha="right", fontsize=7); axs[0, j].set_title(st)
axs[0, 0].set_ylabel("vùng bay được (/24)"); savefig(fig, "F2_regions")
fig, ax = plt.subplots(figsize=(7, 4.2))
for st, mk in zip(REG, "osD^"):
    for arm, x in REG[st].groupby("arm"):
        ax.scatter(x.rmse_c_real * 100, x.region, color=COL.get(arm), marker=mk, s=28, alpha=.75, label=f"{st} {arm}")
ax.set_xlabel("rmse_c ở điểm thật-đo (cm)  → kém chính xác"); ax.set_ylabel("vùng bay được (/24)  → bền hơn")
ax.set_title("Đánh đổi bền ↔ chính xác (mỗi điểm = 1 seed)"); ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
savefig(fig, "F2_tradeoff")
""")
md("### F3. Completion ở 3 điểm neo theo nhánh (trung bình seed)")
code(r"""
T = []
for st, Rg in REG.items():
    g = Rg.groupby("arm")[["region", "comp_mean", "comp_real_measured", "comp_cf_native_d1", "comp_cf_native_d2", "rmse_c_real"]].mean()
    g["rmse_c_real"] *= 100; g.insert(0, "stage", st); T.append(g.reset_index())
T = pd.concat(T); T["arm"] = pd.Categorical(T.arm, sort_arms(T.arm.unique()))
display(T.sort_values(["stage", "arm"]).round(3).rename(columns={"rmse_c_real": "rmse_c_real_cm"}))
""")

# ---------------------------------------------------------------- G
md(r"""
## G. Thống kê đã khóa trước

Mỗi dòng: hiệu ghép theo seed, CI 95 % bootstrap, số seed dương, p (t một mẫu), p dấu chính xác, p_Holm trong họ.
Với 5 seed, p dấu chính xác không thể nhỏ hơn 0,0625.
""")
code(r"""
TT = []
for st in ("G3", "G3b"):
    if st in STAGE:
        f = next(STAGE[st].glob("STATS_*/*_tests.csv")); x = pd.read_csv(f); x.insert(0, "stage", st); TT.append(x)
        print(f"== {st} quyết định:", json.load(open(next(STAGE[st].glob("STATS_*/*_decision.json")))))
for st in ("G1", "G2"):
    if st in STAGE:
        print(f"== {st} quyết định (sàng lọc):", json.dumps(json.load(open(next(STAGE[st].glob("STATS_*/*_decision.json")))), ensure_ascii=False)[:700], "…")
if TT:
    TT = pd.concat(TT, ignore_index=True); display(TT)
    fig, axs = plt.subplots(1, 2, figsize=(12, 0.45 * len(TT) + 1.2))
    for ax, unit, sc in ((axs[0], "điểm", 1), (axs[1], "m", 100)):
        X = TT[TT.unit == unit] if unit == "m" else TT[TT.unit != "m"]
        for i, (_, r) in enumerate(X.iterrows()):
            c = "#1f77b4" if r.family == "primary" else "#7f7f7f"
            ax.errorbar(r["mean"] * sc, i, xerr=[[r["mean"] * sc - r.ci_lo * sc], [r.ci_hi * sc - r["mean"] * sc]], fmt="o", color=c, capsize=3)
            ax.text(r.ci_hi * sc, i, f"  p_Holm {r.p_holm:.3g}", va="center", fontsize=7)
        ax.axvline(0, c="k", lw=.8); ax.set_yticks(range(len(X))); ax.set_yticklabels([f"{r.stage} · {r.comparison}" for _, r in X.iterrows()], fontsize=7)
        ax.invert_yaxis(); ax.set_xlabel("hiệu (cm)" if unit == "m" else "hiệu (điểm vùng / tỉ lệ completion)")
    axs[0].set_title("Vùng / completion (xanh = họ chính)"); axs[1].set_title("Sai số bám thật-đo"); fig.tight_layout(); savefig(fig, "G_forest")
""")

# ---------------------------------------------------------------- H
md(r"""
## H. Nhất quán qua các giai đoạn và điểm neo trên pyb / mj

G1–G2 đo trên **val_p4** (seed 0–1), G3 trên **test_p4**, G3b trên **test_p5** (seed 100–104). Các nhánh giống nhau phải cho vùng gần nhau.
""")
code(r"""
Z = pd.concat([Rg.assign(stage=st) for st, Rg in REG.items()])
Z = Z[Z.arm.isin(["nom_h1", "nom_h8", "nom_h8m", "drm_h8", "oracle_slow_h8"])]
S = Z.groupby(["arm", "stage"]).region.agg(["mean", "min", "max", "count"]).reset_index()
fig, ax = plt.subplots(figsize=(8, 3.6)); stages = list(REG)
for k, arm in enumerate(sort_arms(S.arm.unique())):
    x = S[S.arm == arm]; xs = [stages.index(s) + (k - 2) * 0.08 for s in x.stage]
    ax.errorbar(xs, x["mean"], yerr=[x["mean"] - x["min"], x["max"] - x["mean"]], fmt="o-", color=COL.get(arm), capsize=3, label=arm)
ax.set_xticks(range(len(stages))); ax.set_xticklabels([f"{s}\n{'val_p4' if s in ('G1','G2') else 'test_p4' if s=='G3' else 'test_p5'}" for s in stages])
ax.set_ylabel("vùng bay được (TB, min–max seed)"); ax.legend(fontsize=7); ax.set_title("Cùng nhánh qua các giai đoạn"); savefig(fig, "H_consistency")
if "G3" in STAGE and (f := next(STAGE["G3"].glob("STATS_*/G3_xsim_anchors.csv"), None)):
    X = pd.read_csv(f); display(X)
""")

# ---------------------------------------------------------------- I
md("## I. Kiểm toàn vẹn")
code(r"""
rows = []
for st, d in STAGE.items():
    for f in sorted(d.glob("eval/*/eval_e4.csv")):
        e = pd.read_csv(f, usecols=["policy_sha256", "target_sim", "cond", "group", "ep"])
        dup = e.duplicated(["policy_sha256", "target_sim", "cond", "group", "ep"]).sum()
        rows.append(dict(stage=st, eval=f.parent.name, group=",".join(sorted(e.group.unique())), n_ep=len(e), n_actor=e.policy_sha256.nunique(), n_cond=e.cond.nunique(), dup=dup))
    fz = next(d.glob("G3*_FROZEN.json"), None)
    if fz: print(f"[{st}] {fz.name}: {len(json.load(open(fz))['actors'])} actor chốt sha256 trước khi mở test")
I = pd.DataFrame(rows); display(I)
print("Tổng tập đánh giá:", f"{I.n_ep.sum():,}", "| bản trùng:", int(I.dup.sum()))
print("Hình đã lưu ở:", FIG)
""")

nb = dict(cells=[], metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
for i, (t, s) in enumerate(CELLS):
    c = dict(cell_type=t, metadata={}, source=s, id=f"c{i:02d}")
    if t == "code": c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
if len(sys.argv) > 2:   # xuất script để kiểm
    open(sys.argv[2], "w", encoding="utf-8").write("\n\n".join(s for t, s in CELLS if t == "code"))
print("cells", len(CELLS))
