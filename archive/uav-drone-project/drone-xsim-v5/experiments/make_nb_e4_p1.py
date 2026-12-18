"""Notebook E4 P1 + E1 + E2 + E2b (+E2c có điều kiện) — protocol v1.2, duyệt partner 27/11."""
import hashlib, json, sys, zipfile, tempfile, subprocess
from pathlib import Path
PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "e4_p1_bundle.zip"
with zipfile.ZipFile(B, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob("*")):
        r = p.relative_to(PKG)
        if p.is_file() and "__pycache__" not in r.parts and r.parts[0] not in ("results", ".git") and p.suffix not in (".pyc", ".ipynb"):
            z.write(p, "drone-xsim-v5/" + r.as_posix())
SHA16 = hashlib.sha256(B.read_bytes()).hexdigest()[:16]
tmp = Path(tempfile.mkdtemp()); zipfile.ZipFile(B).extractall(tmp)
CODE = subprocess.run([sys.executable, "-c", "from xsim_core.provenance import code_hash; print(code_hash())"], cwd=tmp / "drone-xsim-v5",
                      capture_output=True, text=True, check=True).stdout.strip()
setup = open("/home/claude/i0nb/_setup_pilot.py").read().replace("./train_pilot_v2_outputs", "./e4_p1_outputs")
md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
cells = [
md(f"""# E4 · P1 + E1 + E2 + E2b — chiến dịch tối thiểu (protocol v1.2, cấu hình B, N = 1M) · xe B

**Trước khi chạy:** tải `e4_p1_bundle.zip` lên Drive `MyDrive/uav-drone-project/`. Rồi **Run all**, cho phép Drive. CPU là đủ.
Kết quả: `MyDrive/uav-drone-project/e4_outputs/P1E/`. Notebook **resume được qua nhiều phiên Colab**: mất kết nối / hết phiên → mở lại, **Run all**; việc đã xong được bỏ qua, train dở thì resume từ checkpoint.

**Khóa bundle:** notebook kiểm SHA của zip **trước khi giải nén** (`{SHA16}`) và kiểm hash cây code **sau khi giải nén** (`{CODE[:16]}…`). Sai một trong hai → dừng trước mọi bước chạy.

| Giai đoạn | Nội dung | Ước lượng thời gian thực (2 tiến trình) |
|---|---|---|
| P1 | Train mới 3 sim × seed 0–4 = **15 policy**: `--ppo-config B --steps 1000000 --lr-horizon 2000000`; mỗi run tự chọn checkpoint bằng validation sim nguồn (SEL §5.2) → `policy_selected.npz` | ≈ 6–8 h (pyb/mj chưa đo với B; ETA in theo run đầu) |
| E1 | Ma trận nguồn → đích (engine chính: test_id, standard, dev, ood_mag, struct_holdout) + DYN đối chứng (test_id, standard) + Mellinger | ≈ 1–1,5 h |
| E2 | Độ nhạy 7 cơ chế trên sim nguồn (val, test_id, standard) + Mellinger | ≈ 1,5 h |
| E2b | TOP1/TOP2 (chọn bằng val E2, §4.4) → 2 sim đích, test_id. E2c (tách trễ/lọc) chỉ khi actuator thuộc TOP2 | ≈ 0,5 h |
| Thống kê | `stats_e4`: theo seed, CI bootstrap, Δ_M, gap, đường ổn định theo checkpoint × họ quỹ đạo | vài phút |

Run không đạt 29/30 val vẫn được giữ (gắn cờ), không chạy lại, không thay seed.
"""),
code(f"""from google.colab import drive
drive.mount('/content/drive')
import os
DRIVE_DIR = "/content/drive/MyDrive/uav-drone-project"
BUNDLE = os.path.join(DRIVE_DIR, "e4_p1_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {{BUNDLE}} — tải e4_p1_bundle.zip lên đúng thư mục này"
BUNDLE_SHA16 = "{SHA16}"            # khóa: zip đi kèm notebook
CODE_SHA256 = "{CODE}"   # khóa: hash cây code sau giải nén
os.environ["NB_OUT"] = os.path.join(DRIVE_DIR, "e4_outputs", "P1E")
RUN_PYB = True
SIMS = ["pyb", "mj", "cf"]; MAIN = {{"pyb": "PYB", "mj": "MJC", "cf": "first_principles"}}
SEEDS = [0, 1, 2, 3, 4]
TRAIN_ARGS = ["--ppo-config", "B", "--steps", "1000000", "--lr-horizon", "2000000", "--level", "L2", "--cond", "nominal"]
E2_CONDS = "act_none,act_slow,drag_off,drag_x2,J_only_cf21b,kM_only_cf21b,sens_cf21b"
PARALLEL = max(1, min(2, os.cpu_count() or 1))
print("CPU:", os.cpu_count(), "| song song:", PARALLEL)
"""),
code(setup),
code("""# SB3 + KHÓA BUNDLE: kiểm SHA zip TRƯỚC khi giải nén, kiểm hash cây code SAU khi giải nén
if need("stable_baselines3"): sh("pip install -q 'stable-baselines3>=2.3'")
import importlib.util, hashlib; print({m: metadata.version(m) for m in ("stable-baselines3", "torch", "gymnasium") if importlib.util.find_spec(m.replace("-", "_"))})
sha16 = hashlib.sha256(open(BUNDLE, "rb").read()).hexdigest()[:16]
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) ≠ bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại e4_p1_bundle.zip. CHƯA giải nén gì."
if (SRC / "drone-xsim-v5").exists(): shutil.rmtree(SRC / "drone-xsim-v5")
zipfile.ZipFile(BUNDLE).extractall(SRC)
PKG = (SRC / "drone-xsim-v5").resolve()
ENV = dict(os.environ, GPD_REPO=str(GPD), MJ_REPO=str(MJR), CRAZYFLOW_REPO=str(CFR), SCIPY_ARRAY_API="1", OMP_NUM_THREADS="1",
           PYTHONPATH=os.pathsep.join([str(PKG), str(GPD), str(MJR)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
code_now = subprocess.run([sys.executable, "-c", "from xsim_core.provenance import code_hash; print(code_hash())"], cwd=PKG, env=ENV, capture_output=True, text=True).stdout.strip()
assert code_now == CODE_SHA256, f"Hash cây code sau giải nén ({code_now[:16]}) ≠ khóa ({CODE_SHA256[:16]}) — dừng"
print("bundle", sha16, "| code", code_now[:16], "→ ĐÚNG BẢN KHÓA")
P1 = OUT / "P1"; P1.mkdir(exist_ok=True)
PY = [sys.executable, "-X", "utf8", "-u", "-m"]
QUIET = ("pybullet build", "WARN", "logger.warn", "Failed to import")
def run(args, log_name):
    t0 = time.time()
    p = subprocess.Popen(PY + args, cwd=PKG, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = []
    for line in p.stdout:
        log.append(line)
        if not any(w in line for w in QUIET): print(line, end="")
    rc = p.wait(); (OUT / log_name).write_text("".join(log), encoding="utf-8")
    print(f"--> {args[0]}: {time.time() - t0:.0f} s, exit {rc}\\n"); return rc

def run_parallel(jobs, tag, every=60, show=("[ckpt]", "resume", "[val]", "GATE", "chọn ckpt", "Traceback", "Error")):
    \"\"\"jobs: [(tên, [lệnh1, lệnh2, ...])] — các lệnh của một job chạy nối tiếp (dừng ở lệnh lỗi); tối đa PARALLEL job cùng lúc.\"\"\"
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
    return rc
"""),
md("## P1. Train 15 policy + chọn checkpoint theo validation sim nguồn"),
code("""def run_dir(s, k): return P1 / f"track_{s}_{MAIN[s]}_nominal_B_s{k}"
def p1_done(s, k):
    rd = run_dir(s, k)
    if not ((rd / "select_ckpt.json").exists() and (rd / "result.json").exists() and (rd / "policy_selected.npz").exists()): return False
    r = json.load(open(rd / "result.json"))
    return r["meta"]["steps"] >= 1_000_000 and r["meta"]["code_sha256"] == CODE_SHA256 and r["meta"].get("ppo_config") == "B"
jobs = [(f"{s}_s{k}", [["experiments.train_track_e4", "--sim", s, "--seed", str(k), "--out", str(P1)] + TRAIN_ARGS,
                       ["experiments.select_ckpt", "--run-dir", str(run_dir(s, k)), "--every", "200000"]])
        for k in SEEDS for s in SIMS if not p1_done(s, k)]
print(f"P1: còn {len(jobs)}/15 run:", [j[0] for j in jobs])
rcP1 = run_parallel(jobs, "P1") if jobs else {}
rows = []
for k in SEEDS:
    for s in SIMS:
        rd = run_dir(s, k); ok = p1_done(s, k)
        sel = json.load(open(rd / "select_ckpt.json")) if (rd / "select_ckpt.json").exists() else {}
        res = json.load(open(rd / "result.json")) if (rd / "result.json").exists() else {}
        rows.append(dict(run=f"{s}_s{k}", done=ok, selected_step=(sel.get("selected") or {}).get("step"), val_comp=(sel.get("selected") or {}).get("comp"),
                         val_rmse_pad_cm=round(100 * (sel.get("selected") or {}).get("rmse_pad", float("nan")), 2), learned_ok=sel.get("learned_ok"),
                         sps=round(res.get("steps_per_s_overall", float("nan"))), exit=rcP1.get(f"{s}_s{k}", "đã có")))
T1 = pd.DataFrame(rows); display(T1); T1.to_csv(OUT / "P1_summary.csv", index=False)
print("Đạt ngưỡng học (≥ 29/30 val):", int(T1.learned_ok.fillna(False).sum()), "/ 15 — run không đạt vẫn được giữ (gắn cờ)")
assert T1.done.all(), "Còn run chưa xong / lỗi — Run all lại để resume; vẫn lỗi thì gửi log_P1_*.txt"
"""),
md("## E1. Ma trận nguồn → đích + DYN đối chứng + Mellinger"),
code("""POL_ALL = str(P1 / "track_*_nominal_B_s*" / "policy_selected.npz")
E1 = OUT / "E1"
jobsE1 = [(f"{t}_main", [["experiments.eval_e4", "--policies", POL_ALL, "--mellinger", "--sims", t, "--engines", "main",
                          "--groups", "test_id,standard,dev,ood_mag,struct_holdout", "--conds", "nominal", "--out", str(E1 / f"{t}_main")]]) for t in SIMS]
jobsE1 += [(f"{t}_dyn", [["experiments.eval_e4", "--policies", POL_ALL, "--mellinger", "--sims", t, "--engines", "dyn",
                          "--groups", "test_id,standard", "--conds", "nominal", "--out", str(E1 / f"{t}_dyn")]]) for t in ("pyb", "mj")]
def gate_ok(d): f = Path(d) / "eval_e4_meta.json"; return f.exists() and json.load(open(f))["gate"]["coverage_ok"]
jobsE1 = [j for j in jobsE1 if not gate_ok(E1 / j[0])]
rcE1 = run_parallel(jobsE1, "E1", every=120) if jobsE1 else {}
gE1 = {d.name: gate_ok(d) for d in sorted(E1.glob("*"))}; print(gE1)
assert len(gE1) == 5 and all(gE1.values()), "E1 thiếu tổ hợp — Run all lại (eval resume); vẫn thiếu thì gửi log_E1_*.txt"
"""),
md("## E2. Độ nhạy 7 cơ chế trên sim nguồn + Mellinger"),
code("""E2 = OUT / "E2"
jobsE2 = [(s, [["experiments.eval_e4", "--policies", str(P1 / f"track_{s}_*_nominal_B_s*" / "policy_selected.npz"), "--mellinger", "--sims", s,
                "--engines", "main", "--groups", "val,test_id,standard", "--conds", E2_CONDS, "--out", str(E2 / s)]]) for s in SIMS]
jobsE2 = [j for j in jobsE2 if not gate_ok(E2 / j[0])]
rcE2 = run_parallel(jobsE2, "E2", every=120) if jobsE2 else {}
gE2 = {d.name: gate_ok(d) for d in sorted(E2.glob("*"))}; print(gE2)
assert len(gE2) == 3 and all(gE2.values()), "E2 thiếu tổ hợp — Run all lại; vẫn thiếu thì gửi log_E2_*.txt"
"""),
md("## E2b (+ E2c nếu cần). TOP1/TOP2 chọn bằng **val** của E2 (§4.4), rồi đánh giá chéo trên test_id"),
code("""ST = OUT / "STATS"
rcS = run(["experiments.stats_e4", "--evals", str(E1 / "*") + "," + str(E2 / "*"), "--out", str(ST), "--select-top"], "log_STATS_top.txt")
TOP = json.load(open(ST / "E2_top.json")); print(json.dumps(TOP, indent=1, ensure_ascii=False)[:1500])
E2B, E2C = OUT / "E2b", OUT / "E2c"
if TOP["TOP"]:
    jobsB = [(t, [["experiments.eval_e4", "--policies", ",".join(str(P1 / f"track_{s}_*_nominal_B_s*" / "policy_selected.npz") for s in SIMS if s != t),
                   "--sims", t, "--engines", "main", "--groups", "test_id", "--conds", "nominal," + ",".join(TOP["TOP"]), "--out", str(E2B / t)]]) for t in SIMS]
    jobsB = [j for j in jobsB if not gate_ok(E2B / j[0])]
    rcB = run_parallel(jobsB, "E2b", every=120) if jobsB else {}
    print({d.name: gate_ok(d) for d in sorted(E2B.glob("*"))})
else:
    print("Không cơ chế nào có CI dưới > 0 trên val → không E2b, không P3 (§4.4)")
if TOP.get("E2c_needed"):
    jobsC = [(s, [["experiments.eval_e4", "--policies", str(P1 / f"track_{s}_*_nominal_B_s*" / "policy_selected.npz"), "--sims", s, "--engines", "main",
                   "--groups", "val,test_id,standard", "--conds", "act_delay_only,act_tau_only", "--out", str(E2C / s)]]) for s in SIMS]
    jobsC = [j for j in jobsC if not gate_ok(E2C / j[0])]
    rcC = run_parallel(jobsC, "E2c", every=120) if jobsC else {}
"""),
md("## Thống kê cuối + đóng gói"),
code("""evs = ",".join(str(d / "*") for d in (E1, E2, E2B, E2C) if d.exists())
rcF = run(["experiments.stats_e4", "--evals", evs, "--runs", str(P1 / "track_*_nominal_B_s*"), "--out", str(ST)], "log_STATS_final.txt")
from IPython.display import Markdown; display(Markdown((ST / "STATS_E4.md").read_text(encoding="utf-8")[:20000]))
zp = OUT.parent / "ket_qua_e4_p1e.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and not (p.suffix == ".pkl" or (p.suffix == ".zip" and p.name != "final.zip") or p.name == "final.zip" or (p.parent.name == "val" and p.suffix == ".npz")):
            z.write(p, p.relative_to(OUT).as_posix())
print(zp, round(zp.stat().st_size / 1e6, 1), "MB  (checkpoint SB3/VecNormalize đầy đủ vẫn nằm trên Drive)")
if IN_COLAB:
    from google.colab import files; files.download(str(zp))
"""),
]
nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "e4_p1e_v1_2.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("bundle", B.stat().st_size, SHA16, "code", CODE[:16])
