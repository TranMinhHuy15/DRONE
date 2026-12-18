"""Notebook chiến dịch P3 (protocol v1.3.1, 28/11 tối): 15 run trên cf (5 DR-chung, 5 oracle-slow, 5 oracle-none), chọn checkpoint,
gương Drive có kiểm chứng, phục hồi từ Drive khi runtime bị thay.  python make_nb_e4_p3.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "e4_p3_bundle.zip"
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
BUNDLE = os.path.join(DRIVE_DIR, "e4_p3_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải e4_p3_bundle.zip lên đúng thư mục này"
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
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại e4_p3_bundle.zip. CHƯA giải nén gì."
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


# ------------------------------------------------------------------------------------------------------------- chiến dịch P3
camp = [
md(f"""# E4 · Chiến dịch P3 + E3 (protocol v1.3.1) · xe B · Crazyflow — một notebook, Run all

**Phần A — train 15 run mới trên cf**, PPO cấu hình B, 1M bước (horizon LR 2M), seed 0–4:
**5 DR-chung** (`dr_act_common`, xếp trước) · **5 oracle-slow** (`act_slow`) · **5 oracle-none** (`act_none`). Mỗi run xong train thì **chọn checkpoint ngay**
(DR: lưới 5 điểm × 30 val, ≥ 143/150; oracle: 30 val trên plant của nó). Run chưa đạt ngưỡng học vẫn giữ và gắn cờ — **không thay seed**.

**Phần B — cổng rồi E3:** nạp checkpoint thật cho cả 15 run, **chốt danh sách 20 actor bằng sha256** (15 P3 + 5 P1-cf nominal) lên Drive, rồi mới
**mở test_p3** và chạy ma trận E3 (6 990 tập) + thống kê `stats_p3` (họ chính Holm 4 phép, họ phụ, Rec_DR). Sau khi chốt, không actor nào được đổi;
`stats_p3 --frozen` kiểm lại. Không có bước nào dùng test_p3 để chọn.

Lưu trữ: ghi cục bộ `/content/work/P3/...`, **đồng bộ có kiểm chứng sang Drive `e4_outputs/P3/...`** sau mỗi checkpoint 100k, khi train xong, sau chọn checkpoint,
và sau mỗi job E3; kiểm Drive còn mount trước mỗi lần ghi. **Colab ngắt / hết 12 h → mở lại notebook, Run all**: phục hồi từ Drive (so sha256 với manifest),
train tiếp từ checkpoint gần nhất, bỏ qua phần đã xong.

**Trước khi chạy:** tải `e4_p3_bundle.zip` lên `MyDrive/uav-drone-project/`. Ước lượng: cài đặt 15 phút + kiểm 20–30 phút (lần đầu) + train 4–7 h +
chọn checkpoint 1–1,5 h + E3 2–3 h → **2 phiên Colab** là bình thường. Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("P3", extra='''SEEDS = [0, 1, 2, 3, 4]
METHODS = [("dr_act_common", "DR-chung"), ("act_slow", "oracle-slow"), ("act_none", "oracle-none")]   # thứ tự: DR trước
STEPS = 1_000_000
RUNS = [(c, s) for c, _ in METHODS for s in SEEDS]
run_name = lambda c, s: f"track_cf_first_principles_{c}_B_s{s}"
'''),
code(SETUP),
LOCK,
md("## 1. Kiểm trước chiến dịch (lần đầu của bundle này; đã đạt thì bỏ qua — kết quả lưu trên Drive kèm hash code)"),
code("""PRE_F = Path(DRIVE_OUT) / "PRECHECK_OK.json"
pre = json.load(open(PRE_F)) if PRE_F.exists() else {}
if pre.get("code") == CODE_SHA256 and pre.get("all_ok"):
    print("Đã kiểm với đúng code này lúc", pre["at"], "→ bỏ qua")
else:
    TESTS = [["tests.test_drive_io"], ["tests.test_stats_gates"], ["tests.test_stats_e4"], ["tests.test_stats_p3"], ["tests.test_dr_e4"],
             ["tests.test_select_ckpt"], ["tests.test_e4_conditions"], ["tests.test_eval_identity"], ["tests.test_ppo_v12", "--out", "/content/work/_ppo_test"],
             ["tests.test_mirror_train", "--work", "/content/work/_mirror_test"]]
    TR = {}
    for t in TESTS:
        TR[t[0]] = run(t, f"log_T_{t[0].split('.')[-1]}.txt", show_all=False)
        g = [l for l in (LOGS / f"log_T_{t[0].split('.')[-1]}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")]
        print(f"{t[0]:28s} exit {TR[t[0]]} | " + " | ".join(g))
    all_ok = all(v == 0 for v in TR.values())
    Path(DRIVE_OUT).mkdir(parents=True, exist_ok=True)
    json.dump(dict(code=CODE_SHA256, all_ok=all_ok, at=time.strftime("%Y-%m-%dT%H:%M:%S"), exit=TR), open(PRE_F, "w"), indent=1)
    assert all_ok, "Có kiểm KHÔNG đạt — DỪNG, không mở chiến dịch. Gửi log trong /content/work/P3/logs"
    for t in ("_mirror_test", "_ppo_test"): shutil.rmtree(f"/content/work/{t}", ignore_errors=True)
"""),
md("## 2. Phục hồi từ Drive (runtime mới) và xác định việc còn lại"),
code("""P3L, P3D = OUT / "P3", Path(DRIVE_OUT) / "P3"; P3L.mkdir(exist_ok=True)
def manifest(c, s):
    f = P3D / run_name(c, s) / "SYNC_OK.json"
    return {x["file"] for x in json.load(open(f))["files"]} if f.exists() else set()
state = {}
for c, s in RUNS:
    rn = run_name(c, s); loc, mir = P3L / rn, P3D / rn
    if not loc.exists() and (mir / "SYNC_OK.json").exists():
        r = restore_run(mir, loc); print(f"phục hồi {rn}: {r['n_files']} file, sha256 khớp manifest ({r['manifest_at']})")
    elif not loc.exists() and mir.exists():
        print(f"CẢNH BÁO {rn}: gương có nhưng chưa từng đồng bộ đủ (không có SYNC_OK.json) → train lại từ đầu trong thư mục cục bộ mới")
    m = manifest(c, s)
    res = json.load(open(loc / "result.json")) if (loc / "result.json").exists() else None
    trained = bool(res and res["meta"]["steps"] >= STEPS and "result.json" in m)
    selected = trained and {"select_ckpt.json", "policy_selected.npz"} <= m and (loc / "select_ckpt.json").exists()
    ck = sorted(int(f.stem.split("_")[1]) for f in loc.glob("ckpt_*.zip")) if loc.exists() else []
    state[rn] = dict(cond=c, seed=s, trained=trained, selected=selected, last_ckpt=ck[-1] if ck else 0)
ST = pd.DataFrame(state).T
display(ST)
print("xong hẳn:", int(ST.selected.sum()), "/ 15 | đã train, chưa chọn:", int((ST.trained & ~ST.selected).sum()), "| còn train:", int((~ST.trained).sum()))
"""),
md("## 3. Chạy: train (đồng bộ mỗi checkpoint) → chọn checkpoint → đồng bộ run; in thời gian còn lại sau mỗi run"),
code("""def job(c, s):
    rn = run_name(c, s); st = state[rn]; cmds = []
    if not st["trained"]:
        cmds.append(["experiments.train_track_e4", "--sim", "cf", "--cond", c, "--seed", str(s), "--ppo-config", "B", "--steps", str(STEPS),
                     "--lr-horizon", "2000000", "--level", "L2", "--out", str(P3L), "--mirror", str(P3D)])
    cmds.append(["experiments.select_ckpt", "--run-dir", str(P3L / rn)])
    cmds.append(["experiments.drive_io", "sync", str(P3L / rn), str(P3D / rn), "--require-mount", "/content/drive",
                 "--required", "result.json,mirror_log.json,select_ckpt.json,policy_selected.npz,config.json,policy.npz"])
    return (rn, cmds)
jobs = [job(c, s) for c, s in RUNS if not state[run_name(c, s)]["selected"]]
DUR = []
def on_done(name, rc, dur, left):
    DUR.append(dur)
    mirror(tag=f"logs/{name}", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    msg = {0: "OK (train + chọn + đồng bộ đủ)", 1: "LỖI cổng train hoặc chọn ckpt", 2: "LỖI đồng bộ cuối (drive_io)", 3: "train xong nhưng GƯƠNG CHƯA ĐỦ"}.get(rc, f"mã {rc}")
    print(f"  → {name}: {msg} | {dur / 3600:.2f} h | còn {left} run ≈ {np.mean(DUR) * left / PARALLEL / 3600:.1f} h (ước theo các run đã xong)", flush=True)
import numpy as np
print(len(jobs), "job:", [j[0] for j in jobs])
rc = run_parallel(jobs, "P3", every=300, on_done=on_done) if jobs else {}
print({k: v for k, v in rc.items()})
"""),
md("## 4. Kiểm sau chiến dịch: đủ 15 run, mỗi run một actor đã chọn, gương đủ; cờ học"),
code("""rows = []
for c, s in RUNS:
    rn = run_name(c, s); loc = P3L / rn; m = manifest(c, s)
    sel = json.load(open(loc / "select_ckpt.json")) if (loc / "select_ckpt.json").exists() else {}
    res = json.load(open(loc / "result.json")) if (loc / "result.json").exists() else {}
    last = json.load(open(loc / "val" / f"ckpt_{(sel.get('selected') or {}).get('step')}.json")) if sel.get("selected") else {}
    rows.append(dict(run=rn, method=dict(METHODS)[c], seed=s, steps=(res.get("meta") or {}).get("steps"), sps=round(res.get("steps_per_s_overall", 0)),
                     train_h=round(res.get("train_seconds", 0) / 3600, 2), selected=(sel.get("selected") or {}).get("step"),
                     val_comp=(sel.get("selected") or {}).get("comp"), n_ok=last.get("n_completed"), n_val=last.get("n_val"),
                     learned_ok=sel.get("learned_ok"), per_point=" | ".join(f"{p['cond']} {p['comp']:.2f}" for p in last.get("per_point", [])) if c == "dr_act_common" else "",
                     mirror_ok={"select_ckpt.json", "policy_selected.npz", "result.json"} <= m))
SUM = pd.DataFrame(rows); display(SUM)
ok_all = len(SUM) == 15 and SUM.selected.notna().all() and SUM.mirror_ok.all()
print("ĐỦ 15 run, mỗi run một actor đã chọn, gương đủ:", ok_all, "| learned_ok:", int(SUM.learned_ok.fillna(False).sum()), "/ 15 (run chưa đạt giữ nguyên, gắn cờ)")
SUM.to_csv(OUT / "P3_CAMPAIGN_SUMMARY.csv", index=False)
json.dump(dict(all_present=bool(ok_all), learned_ok=int(SUM.learned_ok.fillna(False).sum()), code=CODE_SHA256, bundle=BUNDLE_SHA16,
               at=time.strftime("%Y-%m-%dT%H:%M:%S")), open(OUT / "P3_CAMPAIGN_STATUS.json", "w"), indent=1)
assert ok_all, "Chưa đủ — Run all lại (phục hồi + chạy tiếp phần còn thiếu)"
"""),
md("""## 5. Cổng trước khi mở test_p3: nạp checkpoint thật + **chốt danh sách actor** (sha256) — sau bước này không đổi actor nào nữa

Nếu Drive đã có `P3_FROZEN.json` (lượt trước đã chốt), notebook so khớp từng sha256 và dừng nếu khác. Run chưa đạt ngưỡng học vẫn vào E3, gắn cờ."""),
code("""rcV = run(["experiments.drive_io", "verify", str(P3L / "track_cf_*")], "log_verify_ckpt.txt", show_all=False)
print([l for l in (LOGS / "log_verify_ckpt.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")])
assert rcV == 0, "Nạp checkpoint thật KHÔNG đạt — dừng, không mở test_p3"
from experiments.drive_io import sha256
P1CF = sorted(Path(P1_DRIVE).glob("track_cf_first_principles_nominal_B_s*/policy_selected.npz"))
assert len(P1CF) == 5, f"Thiếu policy P1-cf nominal trên Drive ({len(P1CF)}/5)"
POL = {"nom": P1CF} | {r: [P3L / run_name(c, s) / "policy_selected.npz" for s in SEEDS] for c, r in
                       (("act_slow", "oracle_slow"), ("act_none", "oracle_none"), ("dr_act_common", "dr"))}
actors = [dict(role=r, run=p.parent.name, path=str(p), policy_sha256=sha256(p),
               learned_ok=(json.load(open(p.parent / "select_ckpt.json")).get("learned_ok") if (p.parent / "select_ckpt.json").exists() else None))
          for r, ps in POL.items() for p in ps]
FZ_D = Path(DRIVE_OUT) / "P3_FROZEN.json"
if FZ_D.exists():
    old = {a["run"]: a["policy_sha256"] for a in json.load(open(FZ_D))["actors"]}
    bad = [a["run"] for a in actors if old.get(a["run"]) != a["policy_sha256"]]
    assert not bad and len(old) == len(actors), f"Actor KHÁC danh sách đã chốt trên Drive: {bad} — dừng"
    shutil.copy(FZ_D, OUT / "P3_FROZEN.json"); print("Đã chốt từ trước:", json.load(open(FZ_D))["at"], "— khớp 20/20")
else:
    json.dump(dict(actors=actors, code=CODE_SHA256, bundle=BUNDLE_SHA16, at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   note="chốt TRƯỚC khi mở test_p3; stats_p3 --frozen kiểm lại"), open(OUT / "P3_FROZEN.json", "w"), indent=1)
    Path(DRIVE_OUT).mkdir(parents=True, exist_ok=True); shutil.copy(OUT / "P3_FROZEN.json", FZ_D)
    assert sha256(FZ_D) == sha256(OUT / "P3_FROZEN.json"); print("CHỐT 20 actor → Drive", FZ_D)
display(pd.DataFrame(actors)[["role", "run", "learned_ok", "policy_sha256"]].assign(policy_sha256=lambda x: x.policy_sha256.str[:12]))
"""),
md("""## 6. E3 — MỞ test_p3 (protocol v1.3.1 §6): 6 990 tập, một lượt đánh giá (resume được, không chọn lại gì)

19 job, tối đa 2 tiến trình, cf trước: mỗi vai trò {cf test_p3, cf standard, pyb, mj} + Mellinger trên 3 sim. Mỗi job xong được đồng bộ có kiểm chứng sang Drive."""),
code("""E3L, E3D = OUT / "E3", Path(DRIVE_OUT) / "E3"; E3L.mkdir(exist_ok=True)
MC, GRID = "nominal,act_slow,act_none", "act_d0_t60,act_d2_t0"
def ev(pols, sims, groups, conds, out, mel=False):
    a = ["experiments.eval_e4", "--sims", sims, "--engines", "main", "--groups", groups, "--conds", conds, "--out", str(out)]
    a += ["--policies", ",".join(map(str, pols))] if pols else []
    a += ["--mellinger"] if mel else []
    return a + (["--unlock-test-p3"] if "test_p3" in groups else [])
E3J = []
for r, ps in POL.items():
    E3J += [(f"{r}/cf_p3", ev(ps, "cf", "test_p3", MC + ("," + GRID if r in ("nom", "dr") else ""), E3L / r / "cf_p3")),
            (f"{r}/cf_std", ev(ps, "cf", "standard", MC, E3L / r / "cf_std"))]
E3J += [(f"mellinger/{s}", ev([], s, "test_p3", MC + "," + GRID, E3L / "mellinger" / s, mel=True)) for s in ("cf", "pyb", "mj")]
E3J += [(f"{r}/{s}", ev(ps, s, "test_p3", MC, E3L / r / s)) for s in ("pyb", "mj") for r, ps in POL.items()]
for name, _ in E3J:    # phục hồi khối đã xong từ Drive (runtime mới)
    if not (E3L / name).exists() and (E3D / name / "SYNC_OK.json").exists():
        restore_run(E3D / name, E3L / name); print("phục hồi", name)
todo = [(n.replace("/", "__"), [c]) for n, c in E3J if not gate_ok(E3L / n)]
def on_done_e3(name, rc, dur, left):
    n = name.replace("__", "/")
    mirror(required=("eval_e4.csv", "eval_e4_meta.json"), tag=f"E3/{n}", src=E3L / n, dst=E3D / n)
    mirror(tag=f"logs/{name}", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    print(f"  → E3 {n}: exit {rc} | {dur / 60:.0f} phút | còn {left} job", flush=True)
print(len(todo), "job E3 còn lại:", [t[0] for t in todo])
rcE = run_parallel(todo, "E3", every=300, on_done=on_done_e3) if todo else {}
cov = {n: gate_ok(E3L / n) for n, _ in E3J}
n_ep = sum(json.load(open(E3L / n / "eval_e4_meta.json"))["gate"]["got"] for n in cov if cov[n])
print("đủ:", sum(cov.values()), "/", len(cov), "| tập:", n_ep, "/ 6990")
assert all(cov.values()) and n_ep == 6990, "E3 chưa đủ — Run all lại (resume)"
"""),
md("## 7. Thống kê E3 (stats_p3: họ chính Holm 4 phép, họ phụ, Rec_DR, mô tả) — kiểm lại actor với danh sách đã chốt"),
code("""rcS = run(["experiments.stats_p3", "--evals", str(E3L / "*" / "*"), "--runs", str(P3L / "*"), "--frozen", str(OUT / "P3_FROZEN.json"),
           "--out", str(OUT / "STATS_P3")], "log_STATS_P3.txt")
st = json.load(open(OUT / "STATS_P3" / "STATS_P3_STATUS.json")); print(json.dumps(st, indent=1, ensure_ascii=False)[:1500])
from IPython.display import Markdown
display(Markdown((OUT / "STATS_P3" / "P3_report.md").read_text(encoding="utf-8")))
assert st["status"] == "OK", "stats_p3 FAIL — xem STATS_P3_STATUS.json"
"""),
FINISH("ket_qua_e4_p3_campaign_e3.zip", ["P3_CAMPAIGN_SUMMARY.csv", "P3_CAMPAIGN_STATUS.json", "P3_FROZEN.json", "P3/*/select_ckpt.json", "P3/*/policy_selected.npz",
                                         "E3/*/*/eval_e4.csv", "STATS_P3/STATS_P3_STATUS.json", "STATS_P3/P3_report.md", "STATS_P3/P3_tests.csv", "STATS_P3/P3_recovery.csv"]),
]

nbj = dict(cells=camp, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
           nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "e4_p3_campaign_e3_v1_3_1.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
