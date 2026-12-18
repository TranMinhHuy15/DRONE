"""Notebook G5 (12/12 [SAU G4c]): quy luật độ dài lịch sử N_H theo độ chậm motor — train N_H ∈ {2,4,12,16} × 5 seed (1M), dùng lại h1/h8 G3, mở test_p7 một lần.
python make_nb_g5.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "g5_bundle.zip"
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
BUNDLE = os.path.join(DRIVE_DIR, "g5_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải g5_bundle.zip lên đúng thư mục này"
BUNDLE_SHA16 = "{SHA16}"            # khóa: zip đi kèm notebook
CODE_SHA256 = "{CODE}"   # khóa: hash cây code sau giải nén
DRIVE_OUT = os.path.join(DRIVE_DIR, "e4_outputs", "{name}")          # bản gương trên Drive (đồng bộ có kiểm chứng)
os.environ["NB_OUT"] = "/content/work/{name}"                        # ghi cục bộ trước, rồi đồng bộ
RUN_PYB = True
SIMS = ["pyb", "mj", "cf"]; MAIN = {{"pyb": "PYB", "mj": "MJC", "cf": "first_principles"}}
PARALLEL = max(1, min(7, (os.cpu_count() or 2) - 1))
{extra}print("CPU:", os.cpu_count(), "| song song:", PARALLEL)
""")


LOCK = code("""# KHÓA BUNDLE: SHA zip TRƯỚC khi giải nén, hash cây code SAU khi giải nén; Drive phải là điểm mount thật
if need("stable_baselines3"): sh("pip install -q 'stable-baselines3>=2.3'")
import importlib.util, hashlib; print({m: metadata.version(m) for m in ("stable-baselines3", "torch", "gymnasium") if importlib.util.find_spec(m.replace("-", "_"))})
sha16 = hashlib.sha256(open(BUNDLE, "rb").read()).hexdigest()[:16]
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại g5_bundle.zip. CHƯA giải nén gì."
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

def run_parallel(jobs, tag, every=60, show=("[ckpt]", "resume", "[val]", "[mirror]", "GATE", "chọn ckpt", "Traceback", "Error", "LỖI", "SYNC"), on_done=None, on_tick=None, tick_every=600):
    \"\"\"jobs: [(tên, [lệnh1, lệnh2, ...])] — lệnh trong một job chạy nối tiếp (dừng ở lệnh lỗi); tối đa PARALLEL job; đồng bộ Drive sau mỗi job.\"\"\"
    queue, procs, rc, t0, starts = list(jobs), {}, {}, time.time(), {}
    last_tick = time.time()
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
        if on_tick and procs and time.time() - last_tick >= tick_every:   # lưu giữa chừng: rớt mạng chỉ mất ≤ tick_every
            on_tick(list(procs)); last_tick = time.time()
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





# ------------------------------------------------------------------------------------------------------------- G5
GRID = "g_d0_t00,g_d0_t15,g_d0_t30,g_d0_t45,g_d0_t60,g_d0_t80,g_d1_t00,g_d1_t15,g_d1_t30,g_d1_t45,g_d1_t60,g_d1_t80,g_d2_t00,g_d2_t15,g_d2_t30,g_d2_t45,g_d2_t60,g_d2_t80,g_d3_t00,g_d3_t15,g_d3_t30,g_d3_t45,g_d3_t60,g_d3_t80"
cells = [
md(f"""# G5 · Quy luật độ dài lịch sử theo độ chậm motor (12/12) · xe B — Run all

**Câu hỏi:** lịch sử hành động cần dài bao nhiêu (W = N_H·10 ms) so với "trễ hiệu dụng" của motor T_eff = d·10 ms + τ?
G4 gợi ý: lợi thế của N_H = 8 (80 ms) mất ở τ ≥ 60 ms → cửa sổ có thể phải tăng theo T_eff.

| N_H | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| Nguồn | G3 (đã chốt) | **train mới** | **train mới** | G3 (đã chốt) | **train mới** | **train mới** |

Mọi nhánh: cấu hình B, **ngân sách cố định 1M** (G4c cho thấy kết quả phụ thuộc ngân sách), cùng quy tắc chọn ckpt, seed 100–104.

| Bước | Việc | Ước thời gian (8 nhân) |
|---|---|---|
| 1 | Kiểm trước | 15–20 phút |
| 2 | Train 20 run mới (song song, gương Drive mỗi 100k) + chọn ckpt bằng val | ≈ 2–2,5 h |
| 3 | **Chốt 30 actor** (sha256) | 1 phút |
| 4 | **Mở test_p7** một lần: 6 N_H × 5 seed × 24 điểm × 30 tập (cf) | ≈ 35 phút |
| 5 | Thống kê theo quy tắc khóa (P1 quy luật cửa sổ, P2 liều–đáp ứng) + zip | 3 phút |

Ngắt giữa chừng → **Run all**: train resume từ checkpoint trên Drive (`e4_outputs/G5/runs`), eval chạy tiếp từ CSV đã lưu.
Runtime **CPU + RAM cao cấp**. Giữ nguyên `e4_outputs/G3` (chỉ đọc). Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("G5", extra=f'''SEEDS = [100, 101, 102, 103, 104]
GRID = "{GRID}"
STEPS = 1_000_000
NEW_N = [2, 4, 12, 16]                       # train mới
G3_N = {{1: "", 8: "_h8"}}                    # dùng lại actor G3 (đã chốt)
G3_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "G3")
run_name = lambda n, s: f"track_cf_first_principles_nominal{{'' if n == 1 else f'_h{{n}}'}}_B_s{{s}}"
'''),
code(SETUP),
LOCK,
md("## 1. Kiểm trước (lần đầu của bundle)"),
code("""PRE_F = Path(DRIVE_OUT) / "PRECHECK_OK.json"
pre = json.load(open(PRE_F)) if PRE_F.exists() else {}
if pre.get("code") == CODE_SHA256 and pre.get("all_ok"):
    print("Đã kiểm với đúng code này lúc", pre["at"], "→ bỏ qua")
else:
    TESTS = [["tests.test_g5"], ["tests.test_select_ckpt"], ["tests.test_act_hist", "--sim", "cf"], ["tests.test_e4_conditions"],
             ["tests.test_eval_identity"], ["tests.test_drive_io"], ["tests.test_stats_e4"]]
    TR = {}
    for t in TESTS:
        nm = t[0].split(".")[-1]
        TR[t[0]] = run(t, f"log_T_{nm}.txt", show_all=False)
        g = [l for l in (LOGS / f"log_T_{nm}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")]
        print(f"{t[0]:26s} exit {TR[t[0]]} | " + " | ".join(g))
    all_ok = all(v == 0 for v in TR.values())
    Path(DRIVE_OUT).mkdir(parents=True, exist_ok=True)
    json.dump(dict(code=CODE_SHA256, all_ok=all_ok, at=time.strftime("%Y-%m-%dT%H:%M:%S"), exit=TR), open(PRE_F, "w"), indent=1)
    mirror(tag="logs kiểm trước", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    assert all_ok, "Có kiểm KHÔNG đạt — DỪNG. Log trên Drive e4_outputs/G5/logs"
"""),
md("## 2. Actor G3 (N_H = 1, 8) · train 20 run mới (N_H = 2, 4, 12, 16) 1M + chọn ckpt bằng val"),
code("""from experiments.drive_io import sha256
G3_SHA = {a["run"]: a["policy_sha256"] for a in json.load(open(Path(G3_DRIVE) / "G3_FROZEN.json"))["actors"]}
AG = OUT / "actors_g3"; AG.mkdir(exist_ok=True)
for n in G3_N:
    for s in SEEDS:
        rn = run_name(n, s)
        if not (AG / rn / "policy_selected.npz").exists():
            (AG / rn).mkdir(parents=True, exist_ok=True); shutil.copy(Path(G3_DRIVE) / "runs" / rn / "policy_selected.npz", AG / rn / "policy_selected.npz")
        assert sha256(AG / rn / "policy_selected.npz") == G3_SHA[rn], f"{rn}: KHÁC G3_FROZEN"
print("10 actor G3 (N_H = 1, 8): sha256 khớp G3_FROZEN")
RL, RD = OUT / "runs", Path(DRIVE_OUT) / "runs"; RL.mkdir(exist_ok=True)
def done(rn):
    d = RD / rn
    if not all((d / f).exists() for f in ("SYNC_OK.json", "result.json", "select_ckpt.json", "policy_selected.npz")): return False
    return json.load(open(d / "result.json"))["meta"]["steps"] >= STEPS
def train_job(n, s):
    rn = run_name(n, s)
    if not (RL / rn).exists() and (RD / rn / "SYNC_OK.json").exists():
        restore_run(RD / rn, RL / rn); print("phục hồi", rn)
    if done(rn):
        return None
    res = RL / rn / "result.json"
    cmds = [] if (res.exists() and json.load(open(res))["meta"]["steps"] >= STEPS) else [
        ["experiments.train_track_e4", "--sim", "cf", "--cond", "nominal", "--seed", str(s), "--ppo-config", "B", "--steps", str(STEPS),
         "--lr-horizon", "2000000", "--level", "L2", "--act-hist", str(n), "--out", str(RL), "--mirror", str(RD)]]
    cmds += [["experiments.select_ckpt", "--run-dir", str(RL / rn)],
             ["experiments.drive_io", "sync", str(RL / rn), str(RD / rn), "--require-mount", "/content/drive",
              "--required", "result.json,mirror_log.json,select_ckpt.json,policy_selected.npz,config.json,policy.npz"]]
    return (f"h{n}_s{s}", cmds)
def on_done(name, rc, dur, left):
    mirror(tag=f"logs/{name}", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    msg = {0: "OK", 1: "LỖI cổng train/chọn ckpt", 2: "LỖI đồng bộ", 3: "train xong nhưng GƯƠNG CHƯA ĐỦ"}.get(rc, f"mã {rc}")
    print(f"  → {name}: {msg} | {dur / 3600:.2f} h | còn {left}", flush=True)
jobs = [j for j in (train_job(n, s) for n in NEW_N for s in SEEDS) if j]
print(len(jobs), "run cần train/chọn")
rcT = run_parallel(jobs, "G5T", every=300, on_done=on_done) if jobs else {}
bad = [run_name(n, s) for n in NEW_N for s in SEEDS if not done(run_name(n, s))]
assert not bad, f"Chưa xong / gương chưa đủ: {bad} — Run all lại (resume)"
for n in NEW_N:
    for s in SEEDS:
        rn = run_name(n, s)
        if not (RL / rn / "select_ckpt.json").exists(): shutil.rmtree(RL / rn, ignore_errors=True); restore_run(RD / rn, RL / rn)
SUM = pd.DataFrame([dict(N=n, seed=s, selected=json.load(open(RL / run_name(n, s) / "select_ckpt.json"))["selected"]["step"],
                         val_comp=round(json.load(open(RL / run_name(n, s) / "select_ckpt.json"))["selected"]["comp"], 3),
                         val_rmse_pad_cm=round(100 * json.load(open(RL / run_name(n, s) / "select_ckpt.json"))["selected"]["rmse_pad"], 2),
                         learned_ok=json.load(open(RL / run_name(n, s) / "select_ckpt.json"))["learned_ok"]) for n in NEW_N for s in SEEDS])
display(SUM); print("learned_ok:", int(SUM.learned_ok.sum()), "/ 20  (báo cáo nguyên trạng — KHÔNG loại run nào)")
"""),
md("## 3. Cổng trước test_p7: nạp checkpoint thật + **chốt 30 actor** (sha256)"),
code("""rcV = run(["experiments.drive_io", "verify", str(RL / "track_cf_*")], "log_verify_ckpt.txt", show_all=False)
print([l for l in (LOGS / "log_verify_ckpt.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")])
assert rcV == 0, "Nạp checkpoint thật KHÔNG đạt — dừng, không mở test_p7"
actors = []
for n in sorted(list(G3_N) + NEW_N):
    for s in SEEDS:
        rn = run_name(n, s); p = (AG if n in G3_N else RL) / rn / "policy_selected.npz"
        actors.append(dict(label=f"nom_h{n}", N=n, seed=s, run=rn, policy_sha256=sha256(p), path=str(p), source="G3" if n in G3_N else "G5"))
FZ_D = Path(DRIVE_OUT) / "G5_FROZEN.json"
if FZ_D.exists():
    old = {(a["label"], a["run"]): a["policy_sha256"] for a in json.load(open(FZ_D))["actors"]}
    badf = [(a["label"], a["run"]) for a in actors if old.get((a["label"], a["run"])) != a["policy_sha256"]]
    assert not badf and len(old) == len(actors), f"Actor KHÁC danh sách đã chốt: {badf}"
    shutil.copy(FZ_D, OUT / "G5_FROZEN.json"); print("Đã chốt từ trước:", json.load(open(FZ_D))["at"], "— khớp 30/30")
else:
    json.dump(dict(actors=actors, code=CODE_SHA256, bundle=BUNDLE_SHA16, at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   note="chốt TRƯỚC khi mở test_p7; h1, h8 = actor G3 (1M); h2, h4, h12, h16 = train mới 1M, chọn ckpt bằng val"),
              open(OUT / "G5_FROZEN.json", "w"), indent=1)
    shutil.copy(OUT / "G5_FROZEN.json", FZ_D); assert sha256(FZ_D) == sha256(OUT / "G5_FROZEN.json"); print("CHỐT 30 actor →", FZ_D)
"""),
md("## 4. MỞ test_p7 (một lượt, resume được): 6 nhãn N_H trên lưới cf"),
code("""EL, ED = OUT / "eval", Path(DRIVE_OUT) / "eval"; EL.mkdir(exist_ok=True)
FZ = json.load(open(OUT / "G5_FROZEN.json"))["actors"]
LABELS = [f"nom_h{n}" for n in sorted(list(G3_N) + NEW_N)]
def ev_job(label):
    if not (EL / label).exists() and (ED / label / "SYNC_OK.json").exists():
        restore_run(ED / label, EL / label); print("phục hồi", label)
    if gate_ok(EL / label): return None
    mine = [a for a in FZ if a["label"] == label]
    assert len(mine) == 5 and all(sha256(a["path"]) == a["policy_sha256"] for a in mine)
    return (label, [["experiments.eval_e4", "--policies", ",".join(a["path"] for a in mine), "--sims", "cf", "--engines", "main", "--groups", "test_p7",
                     "--conds", GRID, "--out", str(EL / label), "--unlock-test-p7"]])
def on_done_ev(name, rc, dur, left):
    mirror(required=("eval_e4.csv", "eval_e4_meta.json"), tag=f"eval/{name}", src=EL / name, dst=ED / name)
    print(f"  → eval {name}: exit {rc} | {dur / 60:.0f} phút | còn {left}", flush=True)
def tick_ev(names):
    for nm in names:
        if (EL / nm / "eval_e4.csv").exists(): mirror(tag=f"eval/{nm} giữa chừng", src=EL / nm, dst=ED / nm)
jobs = [j for j in (ev_job(lb) for lb in LABELS) if j]
print(len(jobs), "job:", [j[0] for j in jobs])
rcE = run_parallel(jobs, "G5X", every=180, on_done=on_done_ev, on_tick=tick_ev, tick_every=600,
                   show=("cf/first_principles/", "MỞ KHÓA", "GATE", "Traceback", "Error", "LỖI")) if jobs else {}
cov = {lb: gate_ok(EL / lb) for lb in LABELS}; print(cov)
assert all(cov.values()), "test_p7 chưa đủ — Run all lại (resume)"
"""),
md("## 5. Thống kê G5 (quy tắc khóa trước)"),
code("""rcS = run(["experiments.stats_g5", "--evals", str(EL), "--frozen", str(OUT / "G5_FROZEN.json"), "--out", str(OUT / "STATS_G5")], "log_STATS_G5.txt")
assert rcS == 0, "stats_g5 FAIL — xem log"
from IPython.display import Markdown, Image
display(Markdown((OUT / "STATS_G5" / "G5_report.md").read_text(encoding="utf-8")))
for f in ("G5_wstar_grid.png", "G5_dose.png"): display(Image(str(OUT / "STATS_G5" / f)))
"""),
FINISH("ket_qua_g5.zip", ["G5_FROZEN.json", "STATS_G5/G5_decision.json", "STATS_G5/G5_report.md", "STATS_G5/G5_tests.csv", "eval/*/eval_e4.csv"]),
]

nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
           nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "g5_law.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
