"""Notebook G4 (11/12 [SAU G3b]): cơ chế (probe) + chẩn đoán RMSE + chéo simulator toàn lưới — CHỈ validation, không train, không mở test.
python make_nb_g4.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "g4_bundle.zip"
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
BUNDLE = os.path.join(DRIVE_DIR, "g4_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải g4_bundle.zip lên đúng thư mục này"
BUNDLE_SHA16 = "{SHA16}"            # khóa: zip đi kèm notebook
CODE_SHA256 = "{CODE}"   # khóa: hash cây code sau giải nén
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
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại g4_bundle.zip. CHƯA giải nén gì."
if (SRC / "drone-xsim-v5").exists(): shutil.rmtree(SRC / "drone-xsim-v5")
zipfile.ZipFile(BUNDLE).extractall(SRC)
PKG = (SRC / "drone-xsim-v5").resolve()
ENV = dict(os.environ, GPD_REPO=str(GPD), MJ_REPO=str(MJR), CRAZYFLOW_REPO=str(CFR), SCIPY_ARRAY_API="1", OMP_NUM_THREADS="1",
           PYTHONPATH=os.pathsep.join([str(PKG), str(GPD), str(MJR)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
code_now = subprocess.run([sys.executable, "-c", "from xsim_core.provenance import code_hash; print(code_hash())"], cwd=PKG, env=ENV, capture_output=True, text=True).stdout.strip()
assert code_now == CODE_SHA256, f"Hash cây code sau giải nén ({code_now[:16]}) ≠ khóa ({CODE_SHA256[:16]}) — dừng"
print("bundle", sha16, "| code", code_now[:16], "→ ĐÚNG BẢN KHÓA")
sys.path.insert(0, str(PKG))
from experiments.drive_io import check_mount, sync_dir, restore_run, SyncError
print("Drive:", check_mount(DRIVE_OUT))            # lỗi nếu /content/drive không phải điểm mount thật
LOGS = OUT / "logs"; LOGS.mkdir(exist_ok=True)
PY = [sys.executable, "-X", "utf8", "-u", "-m"]
QUIET = ("pybullet build", "WARN", "logger.warn", "Failed to import")
def run(args, log_name, show_all=True):
    t0 = time.time()
    p = subprocess.Popen(PY + args, cwd=PKG, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = []
    for line in p.stdout:
        log.append(line)
        if show_all and not any(w in line for w in QUIET): print(line, end="")
    rc = p.wait(); (LOGS / log_name).write_text("".join(log), encoding="utf-8")
    print(f"--> {args[0]}: {time.time() - t0:.0f} s, exit {rc}\\n"); return rc

def mirror(required=(), tag="", src=None, dst=None):
    \"\"\"Đồng bộ OUT (cục bộ) → DRIVE_OUT có kiểm chứng; lỗi được in và trả False (không âm thầm coi là xong).\"\"\"
    t0 = time.time()
    try:
        m = sync_dir(src or OUT, dst or DRIVE_OUT, required=required, exclude=(".probe_", "tmp_"), require_mount="/content/drive")
        print(f"[mirror {tag}] OK {m['n_ok']}/{m['n_files']} file, {time.time() - t0:.0f} s"); return True
    except SyncError as e:
        print(f"[mirror {tag}] CHƯA ĐỦ: {e}"); return False

def run_parallel(jobs, tag, every=60, show=("[ckpt]", "resume", "[val]", "[mirror]", "GATE", "chọn ckpt", "Traceback", "Error", "LỖI", "SYNC"), on_done=None):
    \"\"\"jobs: [(tên, [lệnh1, lệnh2, ...])] — lệnh trong một job chạy nối tiếp (dừng ở lệnh lỗi); tối đa PARALLEL job; đồng bộ Drive sau mỗi job.\"\"\"
    queue, procs, rc, t0, starts = list(jobs), {}, {}, time.time(), {}
    def start(name, cmds):
        f = open(LOGS / f"log_{tag}_{name}.txt", "a", encoding="utf-8")
        sh_cmd = " && ".join(" ".join(f'"{x}"' for x in PY + c) for c in cmds)
        procs[name] = (subprocess.Popen(["bash", "-c", sh_cmd], cwd=PKG, env=ENV, stdout=f, stderr=subprocess.STDOUT, text=True), f)
        starts[name] = time.time(); print(f"[{tag}] bắt đầu {name}", flush=True)
    while queue or procs:
        while queue and len(procs) < PARALLEL:
            start(*queue.pop(0))
        time.sleep(every)
        for name in list(procs):
            lines = [l for l in (LOGS / f"log_{tag}_{name}.txt").read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith(show)]
            if lines: print(f"  {name}: {lines[-1][:160]}", flush=True)
            if procs[name][0].poll() is not None:
                procs[name][1].close(); rc[name] = procs[name][0].returncode
                print(f"[{tag}] {name}: xong, exit {rc[name]} | {(time.time() - t0) / 60:.0f} phút từ đầu giai đoạn", flush=True); procs.pop(name)
                if on_done: on_done(name, rc[name], time.time() - starts[name], len(queue) + len(procs))
                else: mirror(tag=f"{tag}/{name}")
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





# ------------------------------------------------------------------------------------------------------------- G4
GRID = "g_d0_t00,g_d0_t15,g_d0_t30,g_d0_t45,g_d0_t60,g_d0_t80,g_d1_t00,g_d1_t15,g_d1_t30,g_d1_t45,g_d1_t60,g_d1_t80,g_d2_t00,g_d2_t15,g_d2_t30,g_d2_t45,g_d2_t60,g_d2_t80,g_d3_t00,g_d3_t15,g_d3_t30,g_d3_t45,g_d3_t60,g_d3_t80"
cells = [
md(f"""# G4 · Cơ chế + chéo simulator + chẩn đoán RMSE (11/12) · xe B — Run all (1 phiên Colab)

**Không train, không mở test nào.** Chỉ dùng 15 actor đã chốt (G3: nom_h1, nom_h8; G3b: nom_h8m — kiểm sha256) và split **val_p4**.

| Khối | Câu hỏi | Dữ liệu |
|---|---|---|
| **G4b** chẩn đoán RMSE | Cái giá RMSE của N_H = 8 do chưa hội tụ, do quy tắc chọn ckpt, hay do bay "giật"? | log val đã có (không mô phỏng) |
| **G4a** probe | Lớp ẩn cuối có mã hóa trạng thái motor KHÔNG suy ra được từ a(t−1) không? (h8 vs h1, h8 vs h8m) | val_p4, cf, 24 điểm × 12 tập |
| **G4x** chéo simulator | Lợi ích vùng bay được có lặp lại trên PyBullet và MuJoCo trên **toàn lưới**? | val_p4, pyb/mj/cf, 24 điểm × 20 tập |

Quy tắc khóa trước trong `stats_g4` (họ M Holm 2 phép, họ X Holm 2 phép, ngưỡng hội tụ D1). Chi tiết: Project doc `drone-rl-g4-plan`.

| Bước | Ước thời gian |
|---|---|
| Kiểm trước (lần đầu) | 15–25 phút |
| Phục hồi 15 actor + G4b | 5 phút |
| G4a probe (15 actor) | ≈ 0,5–1 h |
| G4x đánh giá (2 nhánh × 3 sim) | ≈ 2–3 h |
| Thống kê + zip | 2 phút |

Ngắt giữa chừng → mở lại, **Run all**: phục hồi từ Drive (`e4_outputs/G4/...`), bỏ qua phần đã xong.
**Trước khi chạy:** tải `g4_bundle.zip` lên `MyDrive/uav-drone-project/`; **giữ nguyên `e4_outputs/G3` và `e4_outputs/G3B`** (chỉ đọc).
Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("G4", extra=f'''SEEDS = [100, 101, 102, 103, 104]
GRID = "{GRID}"
G3_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "G3")      # actor nom_h1, nom_h8 (CHỈ ĐỌC)
G3B_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "G3B")    # actor nom_h8m (CHỈ ĐỌC)
N_EP_PROBE, STRIDE = 12, 2
ARMS = [("nom_h1", "", "G3"), ("nom_h8", "_h8", "G3"), ("nom_h8m", "_h8m", "G3B")]
run_name = lambda tag, s: f"track_cf_first_principles_nominal{{tag}}_B_s{{s}}"
'''),
code(SETUP),
LOCK,
md("## 0. Danh sách actor đã chốt (G3_FROZEN, G3B_FROZEN)"),
code("""FZ = {k: Path(d) / f"{k}_FROZEN.json" for k, d in (("G3", G3_DRIVE), ("G3B", G3B_DRIVE))}
for k, f in FZ.items(): assert f.exists(), f"Không thấy {f}"
SHA = {a["run"]: a["policy_sha256"] for f in FZ.values() for a in json.load(open(f))["actors"]}
for k, f in FZ.items(): shutil.copy(f, OUT / f.name)
FROZEN_ARG = ",".join(str(OUT / f.name) for f in FZ.values())
print({k: len(json.load(open(f))["actors"]) for k, f in FZ.items()}, "actor trong danh sách chốt")
"""),
md("## 1. Kiểm trước (lần đầu của bundle; đạt rồi thì bỏ qua)"),
code("""PRE_F = Path(DRIVE_OUT) / "PRECHECK_OK.json"
pre = json.load(open(PRE_F)) if PRE_F.exists() else {}
if pre.get("code") == CODE_SHA256 and pre.get("all_ok"):
    print("Đã kiểm với đúng code này lúc", pre["at"], "→ bỏ qua")
else:
    TESTS = [["tests.test_g4"], ["tests.test_stats_g3b"], ["tests.test_g2_obs", "--sim", "cf"], ["tests.test_act_hist", "--sim", "cf"],
             ["tests.test_e4_conditions"], ["tests.test_eval_identity"], ["tests.test_drive_io"], ["tests.test_stats_e4"]]
    TR = {}
    for t in TESTS:
        nm = t[0].split(".")[-1]
        TR[t[0]] = run(t, f"log_T_{nm}.txt", show_all=False)
        g = [l for l in (LOGS / f"log_T_{nm}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")]
        print(f"{t[0]:28s} exit {TR[t[0]]} | " + " | ".join(g))
    # ba simulator dựng được với quan sát N_H = 8
    chk = ("from envs.track_env_e4 import TrackEnvE4\\n"
           "for s, e in (('cf','first_principles'),('pyb','PYB'),('mj','MJC')):\\n"
           "    v = TrackEnvE4(s, e, cond='g_d2_t60', level='L2', act_hist=8); v.reset(seed=0); v.step(v.a_prev); v.close(); print('GATE sim', s, 'OK')")
    TR["sims"] = subprocess.run([sys.executable, "-c", chk], cwd=PKG, env=ENV, capture_output=True, text=True).returncode
    print("3 sim dựng được:", TR["sims"] == 0)
    all_ok = all(v == 0 for v in TR.values())
    Path(DRIVE_OUT).mkdir(parents=True, exist_ok=True)
    json.dump(dict(code=CODE_SHA256, all_ok=all_ok, at=time.strftime("%Y-%m-%dT%H:%M:%S"), exit=TR), open(PRE_F, "w"), indent=1)
    mirror(tag="logs kiểm trước", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    assert all_ok, "Có kiểm KHÔNG đạt — DỪNG. Log đã lên Drive e4_outputs/G4/logs"
"""),
md("## 2. Phục hồi 15 actor (kiểm sha256) · G4b chẩn đoán RMSE từ log val"),
code("""RL = OUT / "runs"; RL.mkdir(exist_ok=True)
from experiments.drive_io import sha256
SRC_RUNS = {"G3": Path(G3_DRIVE) / "runs", "G3B": Path(G3B_DRIVE) / "runs"}
ALL = []
for arm, tag, stage in ARMS:
    for s in SEEDS:
        rn = run_name(tag, s); D = SRC_RUNS[stage] / rn
        assert (D / "SYNC_OK.json").exists(), f"Thiếu gương đủ của {rn} trên Drive ({D})"
        if not (RL / rn / "policy_selected.npz").exists():
            if (RL / rn).exists(): shutil.rmtree(RL / rn)
            restore_run(D, RL / rn)
        assert sha256(RL / rn / "policy_selected.npz") == SHA[rn], f"{rn}: actor KHÁC danh sách chốt — dừng"
        ALL.append((arm, rn))
print(len(ALL), "actor: sha256 khớp danh sách chốt")
rcD = run(["experiments.diag_g4", "--actors", FROZEN_ARG, "--runs", str(RL), "--out", str(OUT / "diag")], "log_DIAG.txt")
assert rcD == 0
"""),
md("## 3. G4a · probe tuyến tính (val_p4, cf) — smoke 1 actor rồi chạy đủ 15 actor (song song, resume được)"),
code("""PL, PD = OUT / "probe", Path(DRIVE_OUT) / "probe"; PL.mkdir(exist_ok=True)
if PD.exists():   # phục hồi kết quả từng actor đã xong ở phiên trước
    for f in list(PD.glob("probe_track_*.csv")) + list(PD.glob("comp_track_*.csv")):
        if not (PL / f.name).exists(): shutil.copy(f, PL / f.name)
rcSm = run(["experiments.probe_g4", "--actors", FROZEN_ARG, "--runs", str(RL), "--only-run", run_name("_h8", 100), "--n-ep", "3",
            "--conds", "g_d1_t30,g_d2_t60", "--out", str(OUT / "_probe_smoke")], "log_PROBE_smoke.txt")
sm = pd.read_csv(OUT / "_probe_smoke" / f"probe_{run_name('_h8', 100)}.csv")
assert rcSm == 0 and sm.r2.notna().any(), "smoke probe KHÔNG đạt — dừng"
print("smoke probe OK"); shutil.rmtree(OUT / "_probe_smoke")
def on_done_pr(name, rc, dur, left):
    mirror(tag=f"probe/{name}", src=PL, dst=PD); print(f"  → probe {name}: exit {rc} | {dur / 60:.0f} phút | còn {left}", flush=True)
jobs = [(rn.replace("track_cf_first_principles_", ""), [["experiments.probe_g4", "--actors", FROZEN_ARG, "--runs", str(RL), "--only-run", rn,
         "--n-ep", str(N_EP_PROBE), "--stride", str(STRIDE), "--conds", GRID, "--out", str(PL)]]) for _, rn in ALL if not (PL / f"probe_{rn}.csv").exists()]
print(len(jobs), "actor cần probe")
rcP = run_parallel(jobs, "G4P", every=120, show=("[probe]", "GATE", "Traceback", "Error"), on_done=on_done_pr) if jobs else {}
rcPA = run(["experiments.probe_g4", "--actors", FROZEN_ARG, "--runs", str(RL), "--n-ep", str(N_EP_PROBE), "--stride", str(STRIDE), "--out", str(PL)], "log_PROBE_all.txt")
assert rcPA == 0, "probe chưa đủ 15 actor — Run all lại (resume)"
mirror(required=("probe_r2.csv", "probe_meta.json"), tag="probe", src=PL, dst=PD)
"""),
md("## 4. G4x · chéo simulator toàn lưới (val_p4, 20 tập/điểm): nom_h1, nom_h8 × pyb, mj, cf"),
code("""EL, ED = OUT / "eval", Path(DRIVE_OUT) / "eval"; EL.mkdir(exist_ok=True)
def restore_ev(name):
    if not (EL / name).exists() and (ED / name / "SYNC_OK.json").exists():
        restore_run(ED / name, EL / name); print("phục hồi", name)
def ev_job(name, pols, sim):
    restore_ev(name)
    if gate_ok(EL / name): return None
    return (name, [["experiments.eval_e4", "--policies", ",".join(map(str, pols)), "--sims", sim, "--engines", "main", "--groups", "val_p4",
                    "--conds", GRID, "--out", str(EL / name)]])
def on_done_ev(name, rc, dur, left):
    mirror(required=("eval_e4.csv", "eval_e4_meta.json"), tag=f"eval/{name}", src=EL / name, dst=ED / name)
    print(f"  → eval {name}: exit {rc} | {dur / 60:.0f} phút | còn {left}", flush=True)
EV = [(f"{arm}_{sim}", [RL / run_name(tag, s) / "policy_selected.npz" for s in SEEDS], sim)
      for sim in ("pyb", "mj", "cf") for arm, tag, _ in ARMS if arm != "nom_h8m"]
jobs = [j for j in (ev_job(*x) for x in EV) if j]
print(len(jobs), "job đánh giá:", [j[0] for j in jobs])
rcE = run_parallel(jobs, "G4X", every=180, on_done=on_done_ev) if jobs else {}
cov = {x[0]: gate_ok(EL / x[0]) for x in EV}; print(cov)
assert all(cov.values()), "Đánh giá val_p4 chưa đủ — Run all lại (resume)"
"""),
md("## 5. Thống kê G4 (quy tắc khóa trước) — kiểm lại actor với danh sách đã chốt"),
code("""rcS = run(["experiments.stats_g4", "--probe", str(PL / "probe_r2.csv"), "--evals", str(EL / "*"), "--diag", str(OUT / "diag" / "diag_runs.csv"),
           "--out", str(OUT / "STATS_G4"), "--frozen", FROZEN_ARG], "log_STATS_G4.txt")
assert rcS == 0, "stats_g4 FAIL — xem log"
from IPython.display import Markdown, Image
display(Markdown((OUT / "STATS_G4" / "G4_report.md").read_text(encoding="utf-8")))
for f in ("G4_probe_grid.png", "G4_xsim_regions.png"): display(Image(str(OUT / "STATS_G4" / f)))
"""),
FINISH("ket_qua_g4.zip", ["STATS_G4/G4_decision.json", "STATS_G4/G4_report.md", "STATS_G4/G4_tests.csv", "probe/probe_r2.csv", "diag/diag_runs.csv", "eval/*/eval_e4.csv"]),
]

nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
           nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "g4_mech.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
