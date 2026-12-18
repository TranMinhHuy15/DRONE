"""Notebook G1 (định hướng 07/12 [SAU E3]): sàng lọc lịch sử action trên cf, lưới actuator 24 điểm, val_p4. Không chạm test.
python make_nb_g1.py <thư mục ra>
"""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "g1_bundle.zip"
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
BUNDLE = os.path.join(DRIVE_DIR, "g1_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải g1_bundle.zip lên đúng thư mục này"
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
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại g1_bundle.zip. CHƯA giải nén gì."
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



# ------------------------------------------------------------------------------------------------------------- G1
GRID = "g_d0_t00,g_d0_t15,g_d0_t30,g_d0_t45,g_d0_t60,g_d0_t80,g_d1_t00,g_d1_t15,g_d1_t30,g_d1_t45,g_d1_t60,g_d1_t80,g_d2_t00,g_d2_t15,g_d2_t30,g_d2_t45,g_d2_t60,g_d2_t80,g_d3_t00,g_d3_t15,g_d3_t30,g_d3_t45,g_d3_t60,g_d3_t80"
cells = [
md(f"""# G1 · Sàng lọc lịch sử action (định hướng 07/12) · xe B · Crazyflow — Run all

**Câu hỏi (H1):** thêm lịch sử N_H action vào quan sát có làm **vùng actuator bay được** rộng hơn policy hiện tại (N_H = 1) không?

| Bước | Việc | Ước thời gian |
|---|---|---|
| 1 | Kiểm trước (lần đầu của bundle): lịch sử action, lưới 24 điểm, split p4, thống kê G1, gương Drive, … | 30–40 phút |
| 2 | Train **6 run** trên plant danh định: N_H ∈ {{4, 8, 16}} × seed {{0, 1}}, PPO B 1M bước; chọn checkpoint ngay (30 val danh định) | ≈ 2,5 h |
| 3 | Đánh giá **lưới 24 điểm** (trễ 0–3 mẫu × τ 0–80 ms) × 20 tập **val_p4**: 6 run mới + 5 policy P1 cũ (N_H = 1) + 5 DR P3 cũ — **không train lại policy cũ** | ≈ 1,5 h |
| 4 | `stats_g1`: chọn **N_H\\*** theo quy tắc đã khóa (vùng lớn nhất, giữ chính xác ở điểm thật-đo), chốt lên Drive | 1 phút |
| 5 | Kiểm khả thi: **oracle-slow** với N_H\\* × 2 seed × **2M** bước (train đúng plant trễ 2, τ 60 ms) + đánh giá lưới | ≈ 2 h |
| 6 | Báo cáo G1 + zip | 5 phút |

Tổng ≈ 6,5–7 h, vừa một phiên Colab. **Không mở test_p3/test_p4** (chỉ val_p4). Policy cũ chỉ đọc từ Drive.
Lưu trữ như P3: ghi cục bộ, đồng bộ có kiểm chứng sang Drive `e4_outputs/G1/...` sau mỗi checkpoint/job; Colab ngắt → mở lại, Run all (phục hồi + chạy tiếp).

**Trước khi chạy:** tải `g1_bundle.zip` lên `MyDrive/uav-drone-project/`. Khóa: zip `{SHA16}`, code `{CODE[:16]}…`.
"""),
params("G1", extra=f'''HS = [4, 8, 16]                 # N_H cần sàng lọc (N_H = 1 = 5 policy P1 đã có)
SEEDS = [0, 1]
STEPS, ORACLE_STEPS = 1_000_000, 2_000_000
GRID = "{GRID}"
P3_DRIVE = os.path.join(DRIVE_DIR, "e4_outputs", "P3", "P3")      # 5 DR-chung P3 (chỉ đọc)
run_name = lambda cond, h, s: f"track_cf_first_principles_{{cond}}_h{{h}}_B_s{{s}}"
'''),
code(SETUP),
LOCK,
md("## 1. Kiểm trước (lần đầu của bundle; đạt rồi thì bỏ qua — kết quả lưu trên Drive kèm hash code)"),
code("""PRE_F = Path(DRIVE_OUT) / "PRECHECK_OK.json"
pre = json.load(open(PRE_F)) if PRE_F.exists() else {}
if pre.get("code") == CODE_SHA256 and pre.get("all_ok"):
    print("Đã kiểm với đúng code này lúc", pre["at"], "→ bỏ qua")
else:
    TESTS = [["tests.test_act_hist", "--sim", "cf"], ["tests.test_stats_g1"], ["tests.test_e4_conditions"], ["tests.test_eval_identity"],
             ["tests.test_drive_io"], ["tests.test_dr_e4"], ["tests.test_select_ckpt"], ["tests.test_stats_e4"],
             ["tests.test_ppo_v12", "--out", "/content/work/_ppo_test"], ["tests.test_mirror_train", "--work", "/content/work/_mirror_test"]]
    TR = {}
    for t in TESTS:
        nm = t[0].split(".")[-1]
        TR[t[0]] = run(t, f"log_T_{nm}.txt", show_all=False)
        g = [l for l in (LOGS / f"log_T_{nm}.txt").read_text(encoding="utf-8").splitlines() if l.startswith("GATE")]
        print(f"{t[0]:28s} exit {TR[t[0]]} | " + " | ".join(g))
    all_ok = all(v == 0 for v in TR.values())
    Path(DRIVE_OUT).mkdir(parents=True, exist_ok=True)
    json.dump(dict(code=CODE_SHA256, all_ok=all_ok, at=time.strftime("%Y-%m-%dT%H:%M:%S"), exit=TR), open(PRE_F, "w"), indent=1)
    assert all_ok, "Có kiểm KHÔNG đạt — DỪNG. Gửi log trong /content/work/G1/logs"
    for t in ("_mirror_test", "_ppo_test"): shutil.rmtree(f"/content/work/{t}", ignore_errors=True)
"""),
md("## 2. Train 6 run (N_H ∈ {4, 8, 16} × seed {0, 1}) → chọn checkpoint → đồng bộ"),
code("""RL, RD = OUT / "runs", Path(DRIVE_OUT) / "runs"; RL.mkdir(exist_ok=True)
EL, ED = OUT / "eval", Path(DRIVE_OUT) / "eval"; EL.mkdir(exist_ok=True)
def restore(name, L, D):
    if not (L / name).exists() and (D / name / "SYNC_OK.json").exists():
        r = restore_run(D / name, L / name); print(f"phục hồi {name}: {r['n_files']} file, sha256 khớp")
def run_done(rn):
    f = RD / rn / "SYNC_OK.json"
    return f.exists() and {"select_ckpt.json", "policy_selected.npz", "result.json"} <= {x["file"] for x in json.load(open(f))["files"]}
def train_job(cond, h, s, steps):
    rn = run_name(cond, h, s); restore(rn, RL, RD)
    if run_done(rn): return None
    res = RL / rn / "result.json"
    cmds = [] if (res.exists() and json.load(open(res))["meta"]["steps"] >= steps) else [
        ["experiments.train_track_e4", "--sim", "cf", "--cond", cond, "--act-hist", str(h), "--seed", str(s), "--ppo-config", "B", "--steps", str(steps),
         "--lr-horizon", "2000000", "--level", "L2", "--out", str(RL), "--mirror", str(RD)]]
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
jobs = [j for j in (train_job("nominal", h, s, STEPS) for s in SEEDS for h in HS) if j]
print(len(jobs), "run cần làm:", [j[0] for j in jobs])
rcA = run_parallel(jobs, "G1A", every=300, on_done=on_done) if jobs else {}
bad = [rn for rn in (run_name("nominal", h, s) for h in HS for s in SEEDS) if not run_done(rn)]
assert not bad, f"Chưa xong / gương chưa đủ: {bad} — Run all lại"
for h in HS:
    for s in SEEDS:
        j = json.load(open(RL / run_name("nominal", h, s) / "select_ckpt.json"))
        print(f"N_H {h:2d} s{s}: chọn {j['selected']['step']} | val danh định {j['selected']['comp']:.2f} | learned_ok {j['learned_ok']}")
"""),
md("## 3. Đánh giá lưới 24 điểm × 20 tập val_p4 (policy cũ chỉ đọc từ Drive; mỗi N_H một thư mục)"),
code("""P1CF = sorted(Path(P1_DRIVE).glob("track_cf_first_principles_nominal_B_s*/policy_selected.npz"))
DRP3 = sorted(Path(P3_DRIVE).glob("track_cf_first_principles_dr_act_common_B_s*/policy_selected.npz"))
assert len(P1CF) == 5 and len(DRP3) == 5, f"Thiếu policy cũ trên Drive: P1 {len(P1CF)}/5, DR {len(DRP3)}/5"
ARMS = {"nom_h1": P1CF, "dr_h1": DRP3} | {f"nom_h{h}": [RL / run_name("nominal", h, s) / "policy_selected.npz" for s in SEEDS] for h in HS}
def ev_job(arm, pols):
    restore(arm, EL, ED)
    if gate_ok(EL / arm): return None
    return (arm, [["experiments.eval_e4", "--policies", ",".join(map(str, pols)), "--sims", "cf", "--engines", "main", "--groups", "val_p4",
                   "--conds", GRID, "--out", str(EL / arm)]])
def on_done_ev(name, rc, dur, left):
    mirror(required=("eval_e4.csv", "eval_e4_meta.json"), tag=f"eval/{name}", src=EL / name, dst=ED / name)
    print(f"  → eval {name}: exit {rc} | {dur / 60:.0f} phút | còn {left}", flush=True)
jobs = [j for j in (ev_job(a, p) for a, p in ARMS.items()) if j]
print(len(jobs), "job đánh giá:", [j[0] for j in jobs])
rcB = run_parallel(jobs, "G1B", every=120, on_done=on_done_ev) if jobs else {}
cov = {a: gate_ok(EL / a) for a in ARMS}; print(cov)
assert all(cov.values()), "Đánh giá chưa đủ — Run all lại"
"""),
md("## 4. Chọn N_H* theo quy tắc đã khóa (chỉ val_p4, nhánh danh định seed 0–1) và chốt lên Drive"),
code("""rcS = run(["experiments.stats_g1", "--evals", str(EL / "*"), "--out", str(OUT / "STATS_G1")], "log_STATS_G1_a.txt")
assert rcS == 0, "stats_g1 FAIL — xem log"
dec = json.load(open(OUT / "STATS_G1" / "G1_decision.json"))
FZ = Path(DRIVE_OUT) / "G1_NH_STAR.json"
if FZ.exists():
    old = json.load(open(FZ)); assert old["n_h_star"] == dec["n_h_star"], f"N_H* đã chốt {old['n_h_star']} ≠ tính lại {dec['n_h_star']}"
else:
    json.dump(dict(n_h_star=dec["n_h_star"], h1_screen_pass=dec["h1_screen_pass"], at=time.strftime("%Y-%m-%dT%H:%M:%S"), code=CODE_SHA256), open(FZ, "w"), indent=1)
shutil.copy(FZ, OUT / "G1_NH_STAR.json")
H_STAR = dec["n_h_star"]
print(f"N_H* = {H_STAR} | sàng lọc H1: {'ĐẠT' if dec['h1_screen_pass'] else 'KHÔNG ĐẠT'} | nom_h1 vùng {dec['base_region']}")
display(pd.DataFrame(dec["candidates"]))
"""),
md("## 5. Kiểm khả thi: oracle-slow (trễ 2, τ 60 ms) với N_H* × 2 seed × 2M bước → chọn ckpt trên plant của nó → đánh giá lưới"),
code("""jobs = [j for j in (train_job("act_slow", H_STAR, s, ORACLE_STEPS) for s in SEEDS) if j]
print(len(jobs), "run oracle:", [j[0] for j in jobs])
rcC = run_parallel(jobs, "G1C", every=300, on_done=on_done) if jobs else {}
bad = [rn for rn in (run_name("act_slow", H_STAR, s) for s in SEEDS) if not run_done(rn)]
assert not bad, f"Oracle chưa xong: {bad} — Run all lại"
arm = f"oracle_slow_h{H_STAR}"
j = ev_job(arm, [RL / run_name("act_slow", H_STAR, s) / "policy_selected.npz" for s in SEEDS])
if j: run_parallel([j], "G1D", every=120, on_done=on_done_ev)
assert gate_ok(EL / arm), "Đánh giá oracle chưa đủ — Run all lại"
"""),
md("## 6. Báo cáo G1 (tính lại, kiểm N_H* trùng bản đã chốt)"),
code("""rcS = run(["experiments.stats_g1", "--evals", str(EL / "*"), "--out", str(OUT / "STATS_G1"), "--freeze", str(OUT / "G1_NH_STAR.json")], "log_STATS_G1_b.txt")
assert rcS == 0, "stats_g1 FAIL — xem log"
from IPython.display import Markdown, Image
display(Markdown((OUT / "STATS_G1" / "G1_report.md").read_text(encoding="utf-8").split("![lưới]")[0]))
display(Image(str(OUT / "STATS_G1" / "G1_grid.png")))
"""),
FINISH("ket_qua_g1.zip", ["G1_NH_STAR.json", "STATS_G1/G1_decision.json", "STATS_G1/G1_report.md", "STATS_G1/G1_regions.csv", "eval/*/eval_e4.csv"]),
]

nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])),
           nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "g1_screen_act_hist.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
