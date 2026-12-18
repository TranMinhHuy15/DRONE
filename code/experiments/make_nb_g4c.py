"""Notebook G4c (11/12 [SAU G4]): train tiếp 10 run G3 (nom_h1, nom_h8) 1M → 2M, chọn ckpt bằng val, chốt actor, mở test_p6 một lần.
python make_nb_g4c.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "g4c_bundle.zip"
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
BUNDLE = os.path.join(DRIVE_DIR, "g4c_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải g4c_bundle.zip lên đúng thư mục này"
BUNDLE_SHA16 = "{SHA16}"            # khóa: zip đi kèm notebook
CODE_SHA256 = "{CODE}"   # khóa: hash cây code sau giải nén
DRIVE_OUT = os.path.join(DRIVE_DIR, "e4_outputs", "{name}")          # bản gương trên Drive (đồng bộ có kiểm chứng)
os.environ["NB_OUT"] = "/content/work/{name}"                        # ghi cục bộ trước, rồi đồng bộ
RUN_PYB = True
SIMS = ["pyb", "mj", "cf"]; MAIN = {{"pyb": "PYB", "mj": "MJC", "cf": "first_principles"}}
PARALLEL = max(1, min(6, os.cpu_count() or 1))
{extra}print("CPU:", os.cpu_count(), "| song song:", PARALLEL)
""")


LOCK = code("""# KHÓA BUNDLE: SHA zip TRƯỚC khi giải nén, hash cây code SAU khi giải nén; Drive phải là điểm mount thật
if need("stable_baselines3"): sh("pip install -q 'stable-baselines3>=2.3'")
import importlib.util, hashlib; print({m: metadata.version(m) for m in ("stable-baselines3", "torch", "gymnasium") if importlib.util.find_spec(m.replace("-", "_"))})
sha16 = hashlib.sha256(open(BUNDLE, "rb").read()).hexdigest()[:16]
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại g4c_bundle.zip. CHƯA giải nén gì."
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





# ------------------------------------------------------------------------------------------------------------- G4c
GRID = "g_d0_t00,g_d0_t15,g_d0_t30,g_d0_t45,g_d0_t60,g_d0_t80,g_d1_t00,g_d1_t15,g_d1_t30,g_d1_t45,g_d1_t60,g_d1_t80,g_d2_t00,g_d2_t15,g_d2_t30,g_d2_t45,g_d2_t60,g_d2_t80,g_d3_t00,g_d3_t15,g_d3_t30,g_d3_t45,g_d3_t60,g_d3_t80"
G3_CODE = "9d04a2202468b79dc8cda607112ca1d6b1d65091697425f0f0500bd3f9857a51"
cells = [
md(f"""# G4c · Train đủ 2M (nom_h1, nom_h8) rồi mở test_p6 một lần (11/12) · xe B — Run all

**Câu hỏi:** cái giá RMSE của N_H = 8 (2,3 → 5,6 cm ở G3) có thu hẹp khi train đủ lịch LR (horizon 2M đã khai báo từ G0) không, và lợi ích vùng bay được còn không?
G4 (validation) cho thấy RMSE của nom_h8 vẫn đang giảm ở 1M (D1).

| Bước | Việc | Ước thời gian (8 nhân) |
|---|---|---|
| 1 | Kiểm trước | 15–20 phút |
| 2 | Chép 10 run G3 (chỉ đọc) → G4C · **cổng resume**: code mới xuất lại đúng actor G3 + chạy lại val trùng G3 | 10 phút |
| 3 | Train tiếp 10 run 1M → 2M (song song, có gương Drive mỗi 100k) + chọn ckpt bằng val (quy tắc SEL như cũ) | ≈ 2–2,5 h |
| 4 | **Chốt 20 actor** (10 × 1M từ G3 + 10 × 2M) bằng sha256 | 1 phút |
| 5 | **Mở test_p6** một lần: 4 nhãn × 5 seed × 24 điểm × 30 tập (cf) | ≈ 40 phút |
| 6 | Thống kê theo quy tắc khóa (C1 cái giá thu hẹp, C2 lợi ích còn) + zip | 2 phút |

Ngắt giữa chừng → mở lại, **Run all**: train resume từ checkpoint gần nhất trên Drive (`e4_outputs/G4C/runs`), eval chạy tiếp từ CSV đã lưu.
**Giữ nguyên `e4_outputs/G3`** (chỉ đọc — G4c chép sang thư mục riêng). Tải `g4c_bundle.zip` lên `MyDrive/uav-drone-project/`.
Runtime: **CPU + RAM cao cấp** (không cần GPU). Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("G4C", extra=f'''SEEDS = [100, 101, 102, 103, 104]
GRID = "{GRID}"
STEPS = 2_000_000
G3_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "G3")      # 10 run G3 (CHỈ ĐỌC — chép sang G4C rồi mới train tiếp)
G3_CODE = "{G3_CODE}"   # sha cây code lúc train G3 (fingerprint 10 run) — được phép khác SAU cổng resume
ARMS = [("nom_h1", "", []), ("nom_h8", "_h8", ["--act-hist", "8"])]
run_name = lambda tag, s: f"track_cf_first_principles_nominal{{tag}}_B_s{{s}}"
'''),
code(SETUP),
LOCK,
md("## 1. Danh sách G3 đã chốt + kiểm trước (lần đầu của bundle)"),
code("""G3F = Path(G3_DRIVE) / "G3_FROZEN.json"; assert G3F.exists(), G3F
G3_SHA = {a["run"]: a["policy_sha256"] for a in json.load(open(G3F))["actors"]}
RUNS = [(arm, tag, extra, run_name(tag, s)) for arm, tag, extra in ARMS for s in SEEDS]
assert all(rn in G3_SHA for *_, rn in RUNS)
PRE_F = Path(DRIVE_OUT) / "PRECHECK_OK.json"
pre = json.load(open(PRE_F)) if PRE_F.exists() else {}
if pre.get("code") == CODE_SHA256 and pre.get("all_ok"):
    print("Đã kiểm với đúng code này lúc", pre["at"], "→ bỏ qua")
else:
    TESTS = [["tests.test_g4c"], ["tests.test_select_ckpt"], ["tests.test_act_hist", "--sim", "cf"], ["tests.test_e4_conditions"],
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
    assert all_ok, "Có kiểm KHÔNG đạt — DỪNG. Log trên Drive e4_outputs/G4C/logs"
"""),
md("## 2. Chép 10 run G3 → G4C (G3 không bị sửa) · cổng resume (code mới tái lập đúng run cũ)"),
code("""RL, RD = OUT / "runs", Path(DRIVE_OUT) / "runs"; RL.mkdir(exist_ok=True)
A1 = OUT / "actors_1M"; A1.mkdir(exist_ok=True)
from experiments.drive_io import sha256
def g4c_done(rn):
    d = RD / rn
    if not (d / "SYNC_OK.json").exists() or not (d / "result.json").exists() or not (d / "select_ckpt.json").exists(): return False
    r = json.load(open(d / "result.json")); s = json.load(open(d / "select_ckpt.json"))
    return r["meta"]["steps"] >= STEPS and max(c["step"] for c in s["candidates"]) >= STEPS
for arm, tag, extra, rn in RUNS:
    # actor 1M (G3) — giữ riêng để đánh giá trên test_p6
    if not (A1 / rn / "policy_selected.npz").exists():
        (A1 / rn).mkdir(parents=True, exist_ok=True); shutil.copy(Path(G3_DRIVE) / "runs" / rn / "policy_selected.npz", A1 / rn / "policy_selected.npz")
    assert sha256(A1 / rn / "policy_selected.npz") == G3_SHA[rn], f"{rn}: actor 1M KHÁC G3_FROZEN"
    if (RL / rn).exists(): continue
    if (RD / rn / "SYNC_OK.json").exists():          # đã bắt đầu train tiếp ở phiên trước → phục hồi từ gương G4C
        restore_run(RD / rn, RL / rn); print("phục hồi G4C", rn)
    else:                                              # lần đầu: chép từ G3 (chỉ đọc), bỏ kết quả 1M cũ khỏi BẢN SAO
        D3 = Path(G3_DRIVE) / "runs" / rn; assert (D3 / "SYNC_OK.json").exists(), f"Thiếu gương đủ G3 {rn}"
        restore_run(D3, RL / rn)
        for f in ("result.json", "select_ckpt.json", "policy_selected.npz", "mirror_log.json"):
            if (RL / rn / f).exists(): (RL / rn / f).unlink()
        print("chép từ G3", rn)
def gate_ok_run(rn):
    f = RL / rn / "RESUME_GATE.json"; return f.exists() and json.load(open(f))["ok"]
need_gate = [rn for *_, rn in RUNS if not gate_ok_run(rn) and not g4c_done(rn)]
print(len(need_gate), "run cần cổng resume")
for rn in need_gate:
    rcG = run(["experiments.resume_gate_g4c", "--run-dir", str(RL / rn)], f"log_GATE_{rn[-12:]}.txt", show_all=False)
    print([l for l in (LOGS / f"log_GATE_{rn[-12:]}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")][-1])
    assert rcG == 0, f"Cổng resume KHÔNG đạt cho {rn} — DỪNG, không train tiếp (xem RESUME_GATE.json)"
print("Cổng resume: 10/10 đạt (hoặc đã train xong)")
"""),
md("## 3. Train tiếp 1M → 2M (song song, resume được) + chọn ckpt bằng val"),
code("""import numpy as np
def train_job(arm, tag, extra, rn):
    if g4c_done(rn):
        if not (RL / rn / "select_ckpt.json").exists() or json.load(open(RL / rn / "result.json"))["meta"]["steps"] < STEPS:
            shutil.rmtree(RL / rn); restore_run(RD / rn, RL / rn)
        return None
    res = RL / rn / "result.json"
    cmds = [] if (res.exists() and json.load(open(res))["meta"]["steps"] >= STEPS) else [
        ["experiments.train_track_e4", "--sim", "cf", "--cond", "nominal", "--seed", rn.rsplit("_s", 1)[1], "--ppo-config", "B", "--steps", str(STEPS),
         "--lr-horizon", "2000000", "--level", "L2", "--out", str(RL), "--mirror", str(RD), "--accept-code-from", G3_CODE] + extra]
    cmds += [["experiments.select_ckpt", "--run-dir", str(RL / rn)],
             ["experiments.drive_io", "sync", str(RL / rn), str(RD / rn), "--require-mount", "/content/drive",
              "--required", "result.json,mirror_log.json,select_ckpt.json,policy_selected.npz,config.json,policy.npz,RESUME_GATE.json"]]
    return (rn.replace("track_cf_first_principles_", ""), cmds)
DUR = []
def on_done(name, rc, dur, left):
    DUR.append(dur); mirror(tag=f"logs/{name}", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    msg = {0: "OK", 1: "LỖI cổng train/chọn ckpt", 2: "LỖI đồng bộ", 3: "train xong nhưng GƯƠNG CHƯA ĐỦ"}.get(rc, f"mã {rc}")
    print(f"  → {name}: {msg} | {dur / 3600:.2f} h | còn {left}", flush=True)
jobs = [j for j in (train_job(*x) for x in RUNS) if j]
print(len(jobs), "run cần train/chọn:", [j[0] for j in jobs])
rcT = run_parallel(jobs, "G4CT", every=300, on_done=on_done) if jobs else {}
bad = [rn for *_, rn in RUNS if not g4c_done(rn)]
assert not bad, f"Chưa xong / gương chưa đủ: {bad} — Run all lại (resume từ checkpoint trên Drive)"
SUM = []
for arm, tag, extra, rn in RUNS:
    j = json.load(open(RL / rn / "select_ckpt.json")); r = json.load(open(RL / rn / "result.json"))
    SUM.append(dict(arm=arm, seed=rn[-4:], steps=r["meta"]["steps"], selected=j["selected"]["step"], val_comp=round(j["selected"]["comp"], 3),
                    val_rmse_pad_cm=round(100 * j["selected"]["rmse_pad"], 2), learned_ok=j["learned_ok"]))
SUM = pd.DataFrame(SUM); display(SUM)
print("chọn ckpt > 1M:", int((SUM.selected > 1_003_520).sum()), "/ 10 | learned_ok:", int(SUM.learned_ok.sum()), "/ 10")
"""),
md("## 4. Cổng trước test_p6: nạp checkpoint thật + **chốt 20 actor** (sha256) — sau bước này không đổi actor nào"),
code("""rcV = run(["experiments.drive_io", "verify", str(RL / "track_cf_*")], "log_verify_ckpt.txt", show_all=False)
print([l for l in (LOGS / "log_verify_ckpt.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")])
assert rcV == 0, "Nạp checkpoint thật KHÔNG đạt — dừng, không mở test_p6"
actors = []
for arm, tag, extra, rn in RUNS:
    actors.append(dict(label=f"{arm}_1M", arm=arm, budget="1M", run=rn, policy_sha256=G3_SHA[rn], path=str(A1 / rn / "policy_selected.npz"), selected_step=None))
    sel = json.load(open(RL / rn / "select_ckpt.json"))["selected"]["step"]
    actors.append(dict(label=f"{arm}_2M", arm=arm, budget="2M", run=rn, policy_sha256=sha256(RL / rn / "policy_selected.npz"),
                       path=str(RL / rn / "policy_selected.npz"), selected_step=sel))
FZ_D = Path(DRIVE_OUT) / "G4C_FROZEN.json"
if FZ_D.exists():
    old = {(a["label"], a["run"]): a["policy_sha256"] for a in json.load(open(FZ_D))["actors"]}
    badf = [(a["label"], a["run"]) for a in actors if old.get((a["label"], a["run"])) != a["policy_sha256"]]
    assert not badf and len(old) == len(actors), f"Actor KHÁC danh sách đã chốt: {badf}"
    shutil.copy(FZ_D, OUT / "G4C_FROZEN.json"); print("Đã chốt từ trước:", json.load(open(FZ_D))["at"], "— khớp 20/20")
else:
    json.dump(dict(actors=actors, code=CODE_SHA256, bundle=BUNDLE_SHA16, at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   note="chốt TRƯỚC khi mở test_p6; 1M = actor G3 (khớp G3_FROZEN); 2M = cùng run train tiếp, chọn ckpt bằng val"),
              open(OUT / "G4C_FROZEN.json", "w"), indent=1)
    shutil.copy(OUT / "G4C_FROZEN.json", FZ_D); assert sha256(FZ_D) == sha256(OUT / "G4C_FROZEN.json"); print("CHỐT 20 actor →", FZ_D)
"""),
md("## 5. MỞ test_p6 (một lượt, resume được): 4 nhãn trên lưới cf"),
code("""EL, ED = OUT / "eval", Path(DRIVE_OUT) / "eval"; EL.mkdir(exist_ok=True)
FZ = json.load(open(OUT / "G4C_FROZEN.json"))["actors"]
def ev_job(label):
    if not (EL / label).exists() and (ED / label / "SYNC_OK.json").exists():
        restore_run(ED / label, EL / label); print("phục hồi", label)
    if gate_ok(EL / label): return None
    pols = [a["path"] for a in FZ if a["label"] == label]
    assert len(pols) == 5 and all(sha256(p) == a["policy_sha256"] for p, a in zip(pols, [a for a in FZ if a["label"] == label]))
    return (label, [["experiments.eval_e4", "--policies", ",".join(pols), "--sims", "cf", "--engines", "main", "--groups", "test_p6",
                     "--conds", GRID, "--out", str(EL / label), "--unlock-test-p6"]])
def on_done_ev(name, rc, dur, left):
    mirror(required=("eval_e4.csv", "eval_e4_meta.json"), tag=f"eval/{name}", src=EL / name, dst=ED / name)
    print(f"  → eval {name}: exit {rc} | {dur / 60:.0f} phút | còn {left}", flush=True)
def tick_ev(names):
    for nm in names:
        if (EL / nm / "eval_e4.csv").exists(): mirror(tag=f"eval/{nm} giữa chừng", src=EL / nm, dst=ED / nm)
LABELS = ["nom_h1_1M", "nom_h8_1M", "nom_h1_2M", "nom_h8_2M"]
jobs = [j for j in (ev_job(lb) for lb in LABELS) if j]
print(len(jobs), "job:", [j[0] for j in jobs])
rcE = run_parallel(jobs, "G4CX", every=180, on_done=on_done_ev, on_tick=tick_ev, tick_every=600,
                   show=("cf/first_principles/", "MỞ KHÓA", "GATE", "Traceback", "Error", "LỖI")) if jobs else {}
cov = {lb: gate_ok(EL / lb) for lb in LABELS}; print(cov)
assert all(cov.values()), "test_p6 chưa đủ — Run all lại (resume)"
"""),
md("## 6. Thống kê G4c (quy tắc khóa trước) + chẩn đoán độ giật lệnh của actor 2M (log val)"),
code("""rcS = run(["experiments.stats_g4c", "--evals", str(EL), "--frozen", str(OUT / "G4C_FROZEN.json"), "--out", str(OUT / "STATS_G4C")], "log_STATS_G4C.txt")
assert rcS == 0, "stats_g4c FAIL — xem log"
json.dump(dict(actors=[dict(arm=a["arm"], run=a["run"], policy_sha256=a["policy_sha256"]) for a in FZ if a["budget"] == "2M"]),
          open(OUT / "_fz2M.json", "w"))
run(["experiments.diag_g4", "--actors", str(OUT / "_fz2M.json"), "--runs", str(RL), "--out", str(OUT / "diag_2M"), "--arms", "nom_h1,nom_h8"], "log_DIAG_2M.txt")
from IPython.display import Markdown, Image
display(Markdown((OUT / "STATS_G4C" / "G4C_report.md").read_text(encoding="utf-8")))
display(Image(str(OUT / "STATS_G4C" / "G4C_budget.png")))
"""),
FINISH("ket_qua_g4c.zip", ["G4C_FROZEN.json", "STATS_G4C/G4C_decision.json", "STATS_G4C/G4C_report.md", "STATS_G4C/G4C_tests.csv", "eval/*/eval_e4.csv"]),
]

nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
           nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "g4c_train2m.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
