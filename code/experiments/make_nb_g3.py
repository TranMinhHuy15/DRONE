"""Notebook G3 (09/12 [SAU G2]): xác nhận trên test_p4 — 4 nhánh × seed 100–104 trên cf, chốt actor sha256 trước khi mở test_p4.
python make_nb_g3.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "g3_bundle.zip"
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
BUNDLE = os.path.join(DRIVE_DIR, "g3_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải g3_bundle.zip lên đúng thư mục này"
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
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại g3_bundle.zip. CHƯA giải nén gì."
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



# ------------------------------------------------------------------------------------------------------------- G3
GRID = "g_d0_t00,g_d0_t15,g_d0_t30,g_d0_t45,g_d0_t60,g_d0_t80,g_d1_t00,g_d1_t15,g_d1_t30,g_d1_t45,g_d1_t60,g_d1_t80,g_d2_t00,g_d2_t15,g_d2_t30,g_d2_t45,g_d2_t60,g_d2_t80,g_d3_t00,g_d3_t15,g_d3_t30,g_d3_t45,g_d3_t60,g_d3_t80"
cells = [
md(f"""# G3 · Xác nhận trên test_p4 (09/12) · xe B · Crazyflow — Run all (2 phiên Colab)

**Seed MỚI 100–104** cho mọi nhánh (seed 0–1 đã dùng để chọn cấu hình). PPO B 1M bước trên cf, chọn checkpoint ngay:

| Nhánh | Train | Vai trò |
|---|---|---|
| `nom_h1` | danh định, lịch sử 1 lệnh (train lại cùng lượt) | đối chứng |
| `nom_h8` | danh định, lịch sử 8 lệnh — cấu hình G2 chọn theo quy tắc khóa | **họ chính: H1** |
| `drm_h8` | DR theo khoảng đo + lịch sử 8 | họ phụ: đánh đổi phủ ↔ chính xác |
| `oracle_slow_h8` | đúng plant trễ 2 / τ 60 ms, lịch sử 8 | họ phụ: góc chậm có bay được không |

Sau khi đủ 20 run: nạp checkpoint thật cho cả 20, **chốt danh sách actor bằng sha256** lên Drive, rồi mới **mở test_p4 (một lần)**:
lưới 24 điểm × 30 tập cho 4 nhánh trên cf (14 400 tập) + 3 điểm neo trên pyb và mj cho nom_h1 / nom_h8 (1 800 tập). Thống kê `stats_g3`
(quy tắc khóa trước: họ chính Holm 3 phép, H1 xác nhận khi CI vùng > 0, ≥ 4/5 seed dương, p_Holm < 0,05).

| Bước | Ước thời gian |
|---|---|
| Kiểm trước | 45–50 phút |
| Train 20 run + chọn checkpoint | ≈ 9–10 h → **phiên 1** |
| Cổng + chốt actor | 10 phút |
| Đánh giá test_p4 | ≈ 3–3,5 h → **phiên 2** |
| Thống kê + zip | 5 phút |

Phiên 1 hết giờ / Colab ngắt → mở lại, **Run all**: phục hồi từ Drive (`e4_outputs/G3/...`), bỏ qua phần đã xong.
**Trước khi chạy:** tải `g3_bundle.zip` lên `MyDrive/uav-drone-project/`; giữ nguyên `e4_outputs/G1`, `G2`. Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("G3", extra=f'''SEEDS = [100, 101, 102, 103, 104]
STEPS = 1_000_000
GRID = "{GRID}"
ANCH = "g_d1_t30,g_d1_t60,g_d2_t60"     # điểm neo: thật-đo, Crazyflow-native trễ 1 / trễ 2
G2_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "G2")
ARMS = [("nom_h1", "nominal", [], ""),
        ("nom_h8", "nominal", ["--act-hist", "8"], "_h8"),
        ("drm_h8", "dr_act_meas", ["--act-hist", "8"], "_h8"),
        ("oracle_slow_h8", "act_slow", ["--act-hist", "8"], "_h8")]
run_name = lambda cond, tag, s: f"track_cf_first_principles_{{cond}}{{tag}}_B_s{{s}}"
'''),
code(SETUP),
LOCK,
md("## 0. Điều kiện từ G2 (cấu hình G3 = nom_h8 theo quy tắc khóa)"),
code("""cfg = json.load(open(Path(G2_DRIVE) / "G2_G3_CONFIG.json"))
assert cfg["g3_config"] == "nom_h8", f"G2 chọn {cfg['g3_config']} ≠ nom_h8 — notebook G3 này thiết kế cho nom_h8, dừng"
print("G2 →", cfg)
"""),
md("## 1. Kiểm trước (lần đầu của bundle; đạt rồi thì bỏ qua)"),
code("""PRE_F = Path(DRIVE_OUT) / "PRECHECK_OK.json"
pre = json.load(open(PRE_F)) if PRE_F.exists() else {}
if pre.get("code") == CODE_SHA256 and pre.get("all_ok"):
    print("Đã kiểm với đúng code này lúc", pre["at"], "→ bỏ qua")
else:
    TESTS = [["tests.test_stats_g3"], ["tests.test_g2_obs", "--sim", "cf"], ["tests.test_act_hist", "--sim", "cf"], ["tests.test_stats_g2"],
             ["tests.test_stats_g1"], ["tests.test_e4_conditions"], ["tests.test_eval_identity"], ["tests.test_drive_io"], ["tests.test_dr_e4"],
             ["tests.test_select_ckpt"], ["tests.test_stats_e4"], ["tests.test_ppo_v12", "--out", "/content/work/_ppo_test"],
             ["tests.test_mirror_train", "--work", "/content/work/_mirror_test"], ["tests.test_g2_smoke", "--work", "/content/work/_g2_smoke"]]
    TR = {}
    for t in TESTS:
        nm = t[0].split(".")[-1]
        TR[t[0]] = run(t, f"log_T_{nm}.txt", show_all=False)
        g = [l for l in (LOGS / f"log_T_{nm}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")]
        print(f"{t[0]:28s} exit {TR[t[0]]} | " + " | ".join(g))
    all_ok = all(v == 0 for v in TR.values())
    Path(DRIVE_OUT).mkdir(parents=True, exist_ok=True)
    json.dump(dict(code=CODE_SHA256, all_ok=all_ok, at=time.strftime("%Y-%m-%dT%H:%M:%S"), exit=TR), open(PRE_F, "w"), indent=1)
    mirror(tag="logs kiểm trước", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    assert all_ok, "Có kiểm KHÔNG đạt — DỪNG. Log đã lên Drive e4_outputs/G3/logs"
    for t in ("_mirror_test", "_ppo_test", "_g2_smoke"): shutil.rmtree(f"/content/work/{t}", ignore_errors=True)
"""),
md("## 2. Train 20 run (4 nhánh × seed 100–104; nhánh chính trước) → chọn checkpoint → đồng bộ"),
code("""RL, RD = OUT / "runs", Path(DRIVE_OUT) / "runs"; RL.mkdir(exist_ok=True)
EL, ED = OUT / "eval", Path(DRIVE_OUT) / "eval"; EL.mkdir(exist_ok=True)
def restore(name, L, D):
    if not (L / name).exists() and (D / name / "SYNC_OK.json").exists():
        r = restore_run(D / name, L / name); print(f"phục hồi {name}: {r['n_files']} file, sha256 khớp")
def run_done(rn):
    f = RD / rn / "SYNC_OK.json"
    return f.exists() and {"select_ckpt.json", "policy_selected.npz", "result.json"} <= {x["file"] for x in json.load(open(f))["files"]}
def train_job(cond, extra, tag, s):
    rn = run_name(cond, tag, s); restore(rn, RL, RD)
    if run_done(rn): return None
    res = RL / rn / "result.json"
    cmds = [] if (res.exists() and json.load(open(res))["meta"]["steps"] >= STEPS) else [
        ["experiments.train_track_e4", "--sim", "cf", "--cond", cond, "--seed", str(s), "--ppo-config", "B", "--steps", str(STEPS),
         "--lr-horizon", "2000000", "--level", "L2", "--out", str(RL), "--mirror", str(RD)] + extra]
    cmds += [["experiments.select_ckpt", "--run-dir", str(RL / rn)],
             ["experiments.drive_io", "sync", str(RL / rn), str(RD / rn), "--require-mount", "/content/drive",
              "--required", "result.json,mirror_log.json,select_ckpt.json,policy_selected.npz,config.json,policy.npz"]]
    return (rn, cmds)
DUR = []
def on_done(name, rc, dur, left):
    DUR.append(dur); mirror(tag=f"logs/{name}", src=LOGS, dst=Path(DRIVE_OUT) / "logs")
    msg = {0: "OK", 1: "LỖI cổng train/chọn ckpt", 2: "LỖI đồng bộ", 3: "train xong nhưng GƯƠNG CHƯA ĐỦ"}.get(rc, f"mã {rc}")
    print(f"  → {name}: {msg} | {dur / 3600:.2f} h | còn {left} ≈ {np.mean(DUR) * left / PARALLEL / 3600:.1f} h", flush=True)
import numpy as np
ORDER = [(c, e, t, s) for s in SEEDS for _, c, e, t in ARMS[:2]] + [(c, e, t, s) for _, c, e, t in ARMS[2:] for s in SEEDS]
jobs = [j for j in (train_job(*x) for x in ORDER) if j]
print(len(jobs), "run cần làm:", [j[0] for j in jobs])
rcA = run_parallel(jobs, "G3A", every=300, on_done=on_done) if jobs else {}
ALL = [(arm, run_name(c, t, s)) for arm, c, _, t in ARMS for s in SEEDS]
bad = [rn for _, rn in ALL if not run_done(rn)]
assert not bad, f"Chưa xong / gương chưa đủ ({len(bad)}): {bad[:4]}… — Run all lại (phục hồi + chạy tiếp)"
SUM = []
for arm, rn in ALL:
    j = json.load(open(RL / rn / "select_ckpt.json"))
    SUM.append(dict(arm=arm, run=rn[-4:], step=j["selected"]["step"], val=round(j["selected"]["comp"], 3), learned_ok=j["learned_ok"]))
SUM = pd.DataFrame(SUM); display(SUM); print("learned_ok:", int(SUM.learned_ok.sum()), "/ 20 (run chưa đạt vẫn giữ, gắn cờ)")
"""),
md("## 3. Cổng trước test_p4: nạp checkpoint thật 20 run + **chốt danh sách actor (sha256)** — sau bước này không đổi actor nào"),
code("""rcV = run(["experiments.drive_io", "verify", str(RL / "track_cf_*")], "log_verify_ckpt.txt", show_all=False)
print([l for l in (LOGS / "log_verify_ckpt.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")])
assert rcV == 0, "Nạp checkpoint thật KHÔNG đạt — dừng, không mở test_p4"
from experiments.drive_io import sha256
actors = [dict(arm=arm, run=rn, policy_sha256=sha256(RL / rn / "policy_selected.npz")) for arm, rn in ALL]
FZ_D = Path(DRIVE_OUT) / "G3_FROZEN.json"
if FZ_D.exists():
    old = {a["run"]: a["policy_sha256"] for a in json.load(open(FZ_D))["actors"]}
    badf = [a["run"] for a in actors if old.get(a["run"]) != a["policy_sha256"]]
    assert not badf and len(old) == len(actors), f"Actor KHÁC danh sách đã chốt: {badf}"
    shutil.copy(FZ_D, OUT / "G3_FROZEN.json"); print("Đã chốt từ trước:", json.load(open(FZ_D))["at"], "— khớp 20/20")
else:
    json.dump(dict(actors=actors, code=CODE_SHA256, bundle=BUNDLE_SHA16, at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   note="chốt TRƯỚC khi mở test_p4; stats_g3 --frozen kiểm lại"), open(OUT / "G3_FROZEN.json", "w"), indent=1)
    shutil.copy(OUT / "G3_FROZEN.json", FZ_D); assert sha256(FZ_D) == sha256(OUT / "G3_FROZEN.json"); print("CHỐT 20 actor →", FZ_D)
"""),
md("## 4. MỞ test_p4 (một lượt, resume được): lưới cf cho 4 nhánh + 3 điểm neo trên pyb / mj cho nom_h1, nom_h8"),
code("""def ev_job(name, pols, sims, conds):
    restore(name, EL, ED)
    if gate_ok(EL / name): return None
    return (name, [["experiments.eval_e4", "--policies", ",".join(map(str, pols)), "--sims", sims, "--engines", "main", "--groups", "test_p4",
                    "--conds", conds, "--out", str(EL / name), "--unlock-test-p4"]])
def on_done_ev(name, rc, dur, left):
    mirror(required=("eval_e4.csv", "eval_e4_meta.json"), tag=f"eval/{name}", src=EL / name, dst=ED / name)
    print(f"  → eval {name}: exit {rc} | {dur / 60:.0f} phút | còn {left}", flush=True)
POLS = {arm: [RL / run_name(c, t, s) / "policy_selected.npz" for s in SEEDS] for arm, c, _, t in ARMS}
EV = [(f"{arm}_cf", POLS[arm], "cf", GRID) for arm, *_ in ARMS] + [(f"{arm}_{sm}", POLS[arm], sm, ANCH) for sm in ("pyb", "mj") for arm in ("nom_h1", "nom_h8")]
jobs = [j for j in (ev_job(*x) for x in EV) if j]
print(len(jobs), "job đánh giá:", [j[0] for j in jobs])
rcB = run_parallel(jobs, "G3B", every=180, on_done=on_done_ev) if jobs else {}
cov = {x[0]: gate_ok(EL / x[0]) for x in EV}; print(cov)
assert all(cov.values()), "Đánh giá test_p4 chưa đủ — Run all lại (resume, không chọn lại gì)"
"""),
md("## 5. Thống kê G3 (quy tắc khóa trước) — kiểm lại actor với danh sách đã chốt"),
code("""rcS = run(["experiments.stats_g3", "--evals", str(EL / "*"), "--out", str(OUT / "STATS_G3"), "--frozen", str(OUT / "G3_FROZEN.json")], "log_STATS_G3.txt")
assert rcS == 0, "stats_g3 FAIL — xem log"
from IPython.display import Markdown, Image
display(Markdown((OUT / "STATS_G3" / "G3_report.md").read_text(encoding="utf-8").split("![lưới]")[0]))
display(Image(str(OUT / "STATS_G3" / "G3_grid.png")))
"""),
FINISH("ket_qua_g3.zip", ["G3_FROZEN.json", "STATS_G3/G3_decision.json", "STATS_G3/G3_report.md", "STATS_G3/G3_tests.csv", "STATS_G3/G3_regions.csv", "eval/*/eval_e4.csv"]),
]

nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
           nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "g3_confirm.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
