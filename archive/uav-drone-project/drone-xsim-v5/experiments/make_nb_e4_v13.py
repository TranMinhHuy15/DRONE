"""Hai notebook protocol v1.3 (28/11 chiều) dùng chung một bundle:
  e4_q5_diag_v1_3.ipynb  — chẩn đoán có mục tiêu 15 policy P1 (Q5): sim nguồn, 5 điều kiện actuator, test_id + standard, + Mellinger, trace
  e4_p3_smoke_v1_3.ipynb — cổng kiểm + smoke P3 (oracle-slow, oracle-none, DR-chung trên cf), resume, kiểm nạp, đo thời gian → ngân sách
python make_nb_e4_v13.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "e4_v13_bundle.zip"
with zipfile.ZipFile(B, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob("*")):
        r = p.relative_to(PKG)
        if p.is_file() and "__pycache__" not in r.parts and r.parts[0] not in ("results", ".git") and p.suffix not in (".pyc", ".ipynb"):
            z.write(p, "drone-xsim-v5/" + r.as_posix())
SHA16 = hashlib.sha256(B.read_bytes()).hexdigest()[:16]
tmp = Path(tempfile.mkdtemp()); zipfile.ZipFile(B).extractall(tmp)
CODE = subprocess.run([sys.executable, "-c", "from xsim_core.provenance import code_hash; print(code_hash())"], cwd=tmp / "drone-xsim-v5",
                      capture_output=True, text=True, check=True).stdout.strip()
SETUP = open("/home/claude/i0nb/_setup_pilot.py").read()
md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)


def params(name, extra=""):
    return code(f"""from google.colab import drive
drive.mount('/content/drive')
import os
DRIVE_DIR = "/content/drive/MyDrive/uav-drone-project"
BUNDLE = os.path.join(DRIVE_DIR, "e4_v13_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải e4_v13_bundle.zip lên đúng thư mục này"
BUNDLE_SHA16 = "{SHA16}"            # khóa: zip đi kèm notebook
CODE_SHA256 = "{CODE}"   # khóa: hash cây code sau giải nén
P1_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "P1E", "P1")      # 15 policy P1 đã có (chỉ đọc)
DRIVE_OUT = os.path.join(DRIVE_DIR, "e4_outputs", "{name}")          # bản gương trên Drive (đồng bộ có kiểm chứng)
os.environ["NB_OUT"] = "/content/work/{name}"                        # ghi cục bộ trước, rồi đồng bộ
RUN_PYB = True
SIMS = ["pyb", "mj", "cf"]; MAIN = {{"pyb": "PYB", "mj": "MJC", "cf": "first_principles"}}
PARALLEL = max(1, min(2, os.cpu_count() or 1))
{extra}print("CPU:", os.cpu_count(), "| song song:", PARALLEL)
""")


LOCK = code("""# KHÓA BUNDLE: SHA zip TRƯỚC khi giải nén, hash cây code SAU khi giải nén; Drive phải là điểm mount thật
if need("stable_baselines3"): sh("pip install -q 'stable-baselines3>=2.3'")
import importlib.util, hashlib; print({m: metadata.version(m) for m in ("stable-baselines3", "torch", "gymnasium") if importlib.util.find_spec(m.replace("-", "_"))})
sha16 = hashlib.sha256(open(BUNDLE, "rb").read()).hexdigest()[:16]
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại e4_v13_bundle.zip. CHƯA giải nén gì."
if (SRC / "drone-xsim-v5").exists(): shutil.rmtree(SRC / "drone-xsim-v5")
zipfile.ZipFile(BUNDLE).extractall(SRC)
PKG = (SRC / "drone-xsim-v5").resolve()
ENV = dict(os.environ, GPD_REPO=str(GPD), MJ_REPO=str(MJR), CRAZYFLOW_REPO=str(CFR), SCIPY_ARRAY_API="1", OMP_NUM_THREADS="1",
           PYTHONPATH=os.pathsep.join([str(PKG), str(GPD), str(MJR)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
code_now = subprocess.run([sys.executable, "-c", "from xsim_core.provenance import code_hash; print(code_hash())"], cwd=PKG, env=ENV, capture_output=True, text=True).stdout.strip()
assert code_now == CODE_SHA256, f"Hash cây code sau giải nén ({code_now[:16]}) ≠ khóa ({CODE_SHA256[:16]}) — dừng"
print("bundle", sha16, "| code", code_now[:16], "→ ĐÚNG BẢN KHÓA")
sys.path.insert(0, str(PKG))
from experiments.drive_io import check_mount, sync_dir, SyncError
print("Drive:", check_mount(DRIVE_OUT))            # lỗi nếu /content/drive không phải điểm mount thật
PY = [sys.executable, "-X", "utf8", "-u", "-m"]
QUIET = ("pybullet build", "WARN", "logger.warn", "Failed to import")
def run(args, log_name, show_all=True):
    t0 = time.time()
    p = subprocess.Popen(PY + args, cwd=PKG, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = []
    for line in p.stdout:
        log.append(line)
        if show_all and not any(w in line for w in QUIET): print(line, end="")
    rc = p.wait(); (OUT / log_name).write_text("".join(log), encoding="utf-8")
    print(f"--> {args[0]}: {time.time() - t0:.0f} s, exit {rc}\\n"); return rc

def mirror(required=(), tag=""):
    \"\"\"Đồng bộ OUT (cục bộ) → DRIVE_OUT có kiểm chứng; lỗi được in và trả False (không âm thầm coi là xong).\"\"\"
    t0 = time.time()
    try:
        m = sync_dir(OUT, DRIVE_OUT, required=required, exclude=(".probe_", "tmp_"))
        print(f"[mirror {tag}] OK {m['n_ok']}/{m['n_files']} file, {time.time() - t0:.0f} s"); return True
    except SyncError as e:
        print(f"[mirror {tag}] CHƯA ĐỦ: {e}"); return False

def run_parallel(jobs, tag, every=60, show=("[ckpt]", "resume", "[val]", "[mirror]", "GATE", "chọn ckpt", "Traceback", "Error", "LỖI")):
    \"\"\"jobs: [(tên, [lệnh1, lệnh2, ...])] — lệnh trong một job chạy nối tiếp (dừng ở lệnh lỗi); tối đa PARALLEL job; đồng bộ Drive sau mỗi job.\"\"\"
    queue, procs, rc, t0 = list(jobs), {}, {}, time.time()
    def start(name, cmds):
        f = open(OUT / f"log_{tag}_{name}.txt", "a", encoding="utf-8")
        sh_cmd = " && ".join(" ".join(f'"{x}"' for x in PY + c) for c in cmds)
        procs[name] = (subprocess.Popen(["bash", "-c", sh_cmd], cwd=PKG, env=ENV, stdout=f, stderr=subprocess.STDOUT, text=True), f)
        print(f"[{tag}] bắt đầu {name}", flush=True)
    while queue or procs:
        while queue and len(procs) < PARALLEL:
            start(*queue.pop(0))
        time.sleep(every)
        for name in list(procs):
            lines = [l for l in (OUT / f"log_{tag}_{name}.txt").read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith(show)]
            if lines: print(f"  {name}: {lines[-1][:160]}", flush=True)
            if procs[name][0].poll() is not None:
                procs[name][1].close(); rc[name] = procs[name][0].returncode
                print(f"[{tag}] {name}: xong, exit {rc[name]} | {(time.time() - t0) / 60:.0f} phút từ đầu giai đoạn", flush=True); procs.pop(name)
                mirror(tag=f"{tag}/{name}")
    return rc

def gate_ok(d): f = Path(d) / "eval_e4_meta.json"; return f.exists() and json.load(open(f))["gate"]["coverage_ok"]
""")

FINISH = lambda zipname, required: code(f"""zp = OUT.parent / "{zipname}"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and not (p.suffix == ".pkl" or p.suffix == ".zip" or (p.parent.name == "val" and p.suffix == ".npz")):
            z.write(p, p.relative_to(OUT).as_posix())
print(zp, round(zp.stat().st_size / 1e6, 1), "MB")
ok = mirror(required={required!r}, tag="cuối")
assert ok, "Drive CHƯA đủ — xem SYNC_INCOMPLETE.json; KHÔNG coi lượt này là hoàn tất"
shutil.copy(zp, Path(DRIVE_OUT).parent / zp.name)
if IN_COLAB:
    from google.colab import files; files.download(str(zp))
""")

# ------------------------------------------------------------------------------------------------------------------ Q5
q5 = [
md(f"""# E4 · Chẩn đoán có mục tiêu 15 policy P1 (protocol v1.3 §8, Q5) · xe B

**Không train.** Đọc 15 policy P1 từ Drive `e4_outputs/P1E/P1/`. Mỗi policy bay trên **sim nguồn** (engine chính) với 5 điều kiện actuator
(nominal, act_none, act_delay_only, act_tau_only, act_slow), nhóm test_id (30) + standard (9) = **2 925 tập PPO** + **585 tập Mellinger**.
Trace đầy đủ (vị trí, action, RPM, góc, tốc độ góc) cho `hover:s0` và `test_id:0`. Không đổi kết quả hay TOP của E4.

**Trước khi chạy:** tải `e4_v13_bundle.zip` lên `MyDrive/uav-drone-project/`. Rồi **Run all**. Khoảng 15 phút cài đặt + 1–1,5 giờ.
Kết quả ghi cục bộ rồi đồng bộ có kiểm chứng sang `e4_outputs/Q5_diag/` sau mỗi job. Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("Q5_diag", extra='CONDS = "nominal,act_none,act_delay_only,act_tau_only,act_slow"\nTRACE = "hover:s0,test_id:0"\n'),
code(SETUP),
LOCK,
code("""P1 = Path(P1_DRIVE)
pols = {s: sorted(P1.glob(f"track_{s}_*_nominal_B_s*/policy_selected.npz")) for s in SIMS}
print({s: len(v) for s, v in pols.items()})
assert all(len(v) == 5 for v in pols.values()), "Thiếu policy P1 trên Drive"
Q5 = OUT / "Q5"
jobs = [(s, [["experiments.eval_e4", "--policies", ",".join(map(str, pols[s])), "--mellinger", "--sims", s, "--engines", "main",
              "--groups", "test_id,standard", "--conds", CONDS, "--trace", TRACE, "--out", str(Q5 / s)]]) for s in SIMS]
jobs = [j for j in jobs if not gate_ok(Q5 / j[0])]
rc = run_parallel(jobs, "Q5", every=120) if jobs else {}
print({d.name: gate_ok(d) for d in sorted(Q5.glob("*"))})
assert all(gate_ok(Q5 / s) for s in SIMS), "Chưa đủ tập — chạy lại notebook (resume)"
"""),
code("""ST = OUT / "STATS_Q5"
rcS = run(["experiments.stats_e4", "--evals", str(Q5 / "*"), "--out", str(ST)], "log_STATS_Q5.txt")
import pandas as pd
D = pd.concat([pd.read_csv(f) for f in Q5.glob("*/eval_e4.csv")])
print(len(D), "tập |", D.groupby("method").size().to_dict())
T = D.groupby(["method", "cond", "group"]).agg(n=("ep", "size"), hoan_tat=("completed", "mean"), ttf_trung_vi_tap_roi=("time_to_failure", "median"),
     rmse_c_cm=("rmse_c", lambda x: 100 * x.mean()), rmse_pre0_cm=("rmse_pre0", lambda x: 100 * x.mean()),
     act_sat=("act_sat_frac", "mean"), da_rms=("da_rms", "mean"), omega_max=("omega_max", "median")).round(3)
display(T)
display(pd.crosstab([D.method, D.cond], D.term_reason))
"""),
FINISH("ket_qua_e4_q5_diag.zip", ["Q5/pyb/eval_e4.csv", "Q5/mj/eval_e4.csv", "Q5/cf/eval_e4.csv", "STATS_Q5/STATS_STATUS.json", "Q5/*/traces/*.npz"]),
]

# ------------------------------------------------------------------------------------------------------------- smoke P3
smoke = [
md(f"""# E4 · Cổng kiểm + smoke P3 (protocol v1.3 §9) · xe B · cf

**Mục đích:** trước khi mở 15 run P3, chứng minh trên Colab rằng (1) các cổng kiểm đạt đủ 3 sim, (2) oracle-slow / oracle-none / DR-chung train được,
(3) resume đúng chỗ, (4) checkpoint nạp được thật, (5) chọn checkpoint DR trên lưới 5 điểm chạy được, (6) đồng bộ Drive có kiểm chứng trong lúc train,
và (7) **đo thời gian** train / validation / đồng bộ để cập nhật ngân sách. Seed 900 — **không dùng cho kết quả**.

**Trước khi chạy:** tải `e4_v13_bundle.zip` lên `MyDrive/uav-drone-project/`. Rồi **Run all**. Khoảng 15 phút cài đặt + 40–60 phút.
Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("P3_smoke", extra='SMOKE_SEED = 900\nCK = 20480                       # checkpoint mỗi 20 480 bước (5 rollout × 4 096)\nMETHODS = {"oracle_slow": "act_slow", "oracle_none": "act_none", "dr_common": "dr_act_common"}\n'),
code(SETUP),
LOCK,
md("## 1. Cổng kiểm (đều phải đạt trước khi mở 15 run)"),
code("""TESTS = ["test_dr_e4", "test_e4_conditions", "test_eval_identity", "test_stats_gates", "test_stats_e4", "test_drive_io", "test_select_ckpt", "test_reference_e4", "test_ppo_v12"]
TR = {t: run([f"tests.{t}"], f"log_T_{t}.txt", show_all=False) for t in TESTS}
for t in TESTS:
    g = [l for l in (OUT / f"log_T_{t}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")]
    print(f"{t:22s} exit {TR[t]} | {g[-1] if g else '(không có dòng GATE)'}")
"""),
md("## 2. Smoke train: mỗi phương pháp 20 480 bước, rồi **resume** tới 40 960 (đồng bộ Drive sau mỗi checkpoint)"),
code("""P3S = OUT / "P3_smoke"; MIR = Path(DRIVE_OUT) / "P3_smoke_mirror"
base = ["--sim", "cf", "--seed", str(SMOKE_SEED), "--ppo-config", "B", "--lr-horizon", "2000000", "--level", "L2", "--ckpt-every", str(CK), "--out", str(P3S), "--mirror", str(MIR)]
jobs1 = [(m, [["experiments.train_track_e4", "--cond", c, "--steps", str(CK)] + base]) for m, c in METHODS.items()]
rc1 = run_parallel(jobs1, "train1", every=30)
jobs2 = [(m, [["experiments.train_track_e4", "--cond", c, "--steps", str(2 * CK)] + base]) for m, c in METHODS.items()]
rc2 = run_parallel(jobs2, "train2", every=30)
RUNS = {m: next(P3S.glob(f"track_cf_*_{c}_B_s{SMOKE_SEED}")) for m, c in METHODS.items()}
res = {}
for m, rd in RUNS.items():
    r = json.load(open(rd / "result.json")); pr = json.load(open(rd / "progress.json"))
    log2 = (OUT / f"log_train2_{m}.txt").read_text(encoding="utf-8")
    res[m] = dict(steps=r["meta"]["steps"], role=r["meta"]["role"], train_cond=r["meta"]["train_cond"], segments=len(pr["segments"]),
                  resumed_from=[l for l in log2.splitlines() if l.startswith("resume từ")][:1], sps=round(r["steps_per_s_overall"]),
                  pipeline_gate=r["gate"]["pilot_gate"], mirror_ok=r.get("mirror", {}).get("ok"),
                  mirror_s=[x["seconds"] for x in r.get("mirror", {}).get("log", [])])
    res[m]["resume_ok"] = res[m]["segments"] == 2 and bool(res[m]["resumed_from"]) and str(CK) in res[m]["resumed_from"][0] and res[m]["steps"] >= 2 * CK
display(pd.DataFrame(res).T)
"""),
code("""# DR có thật sự rút mỗi episode? (monitor: dr_delay, dr_tau theo từng episode huấn luyện)
import pandas as pd
for m, rd in RUNS.items():
    M = pd.concat([pd.read_csv(f, skiprows=1) for f in rd.glob("monitor/seg*/env*.monitor.csv")])
    print(m, "| episode:", len(M), "| trễ:", M.dr_delay.value_counts(normalize=True).round(3).to_dict(),
          "| τ (ms) min/TB/max:", round(1000 * M.dr_tau.min(), 1), round(1000 * M.dr_tau.mean(), 1), round(1000 * M.dr_tau.max(), 1))
"""),
md("## 3. Kiểm nạp checkpoint thật (không chỉ tên file)"),
code("""TL = {m: run(["tests.test_ckpt_load", "--run-dir", str(rd)], f"log_T_ckpt_load_{m}.txt", show_all=False) for m, rd in RUNS.items()}
for m in RUNS:
    print(m, [l for l in (OUT / f"log_T_ckpt_load_{m}.txt").read_text(encoding="utf-8").splitlines() if l.startswith(("L1", "L2", "GATE"))])
rcI = run(["experiments.drive_io", "inventory", str(MIR / "track_*")], "log_inventory_mirror.txt")
"""),
md("## 4. Chọn checkpoint: oracle trên plant của nó, DR trên lưới 5 điểm × 30 val (đo thời gian)"),
code("""jobsV = [(m, [["experiments.select_ckpt", "--run-dir", str(rd), "--every", str(CK)]]) for m, rd in RUNS.items()]
rcV = run_parallel(jobsV, "val", every=30)
VAL = {}
for m, rd in RUNS.items():
    s = json.load(open(rd / "select_ckpt.json"))
    js = [json.load(open(f)) for f in rd.glob("val/ckpt_*.json")]
    VAL[m] = dict(val_cond=s["val_cond"], n_val_per_cand=js[0]["n_val"], sec_per_ep=round(sum(j["seconds"] for j in js) / sum(j["n_val"] for j in js), 3),
                  per_point=[(p["cond"], round(p["comp"], 2)) for p in js[-1].get("per_point", [])], selected=(s["selected"] or {}).get("step"))
display(pd.DataFrame(VAL).T)
"""),
md("## 5. Ngân sách dự kiến cho chiến dịch P3 (từ số đo ở trên; chưa phải cam kết)"),
code("""import numpy as np
sps = {m: res[m]["sps"] for m in RUNS}; sec_ep = {m: VAL[m]["sec_per_ep"] for m in RUNS}
train_h = sum(5 * 1_000_000 / sps[m] for m in RUNS) / 3600 / PARALLEL
val_h = (5 * 6 * 150 * sec_ep["dr_common"] + 5 * 6 * 30 * (sec_ep["oracle_slow"] + sec_ep["oracle_none"])) / 3600 / PARALLEL
e3_cf_h = (1800 + 600 + 540) * float(np.mean(list(sec_ep.values()))) / 3600 / PARALLEL
mir_s = [x for m in RUNS for x in res[m]["mirror_s"]]
BUD = dict(steps_per_s=sps, val_sec_per_episode_cf=sec_ep, train_15_runs_h=round(train_h, 2), val_h=round(val_h, 2), e3_cf_part_h=round(e3_cf_h, 2),
           mirror_sync_s_median=float(np.median(mir_s)) if mir_s else None, note="E3 trên pyb/mj chưa tính (tốc độ khác cf); số đo 1 lượt smoke, Colab có thể dao động")
print(json.dumps(BUD, indent=1, ensure_ascii=False))
TESTS_OK = {t: TR[t] == 0 for t in TESTS}
SMOKE = dict(tests=TESTS_OK, train=res, ckpt_load={m: TL[m] == 0 for m in RUNS}, inventory_rc=rcI, val=VAL, budget=BUD,
             all_gates_pass=all(TESTS_OK.values()) and all(r["resume_ok"] and r["pipeline_gate"] and r["mirror_ok"] for r in res.values())
                             and all(v == 0 for v in TL.values()) and all(VAL[m]["selected"] for m in RUNS))
json.dump(SMOKE, open(OUT / "SMOKE_P3_v1_3.json", "w"), indent=1, ensure_ascii=False, default=str)
print("TẤT CẢ CỔNG ĐẠT:", SMOKE["all_gates_pass"])
"""),
FINISH("ket_qua_e4_p3_smoke.zip", ["SMOKE_P3_v1_3.json", "P3_smoke/*/select_ckpt.json", "P3_smoke/*/result.json"]),
]

for name, cells in (("e4_q5_diag_v1_3.ipynb", q5), ("e4_p3_smoke_v1_3.ipynb", smoke)):
    nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
               nbformat=4, nbformat_minor=5)
    json.dump(nbj, open(OUTD / name, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
