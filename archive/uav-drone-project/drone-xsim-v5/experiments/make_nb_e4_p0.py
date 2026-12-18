import json, sys, zipfile
from pathlib import Path
PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "e4_p0_bundle.zip"
with zipfile.ZipFile(B, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob("*")):
        r = p.relative_to(PKG)
        if p.is_file() and "__pycache__" not in r.parts and r.parts[0] not in ("results", ".git") and p.suffix not in (".pyc", ".ipynb"):
            z.write(p, "drone-xsim-v5/" + r.as_posix())
setup = open("/home/claude/i0nb/_setup_pilot.py").read().replace("./train_pilot_v2_outputs", "./e4_p0_outputs")
sb3 = open("/home/claude/i0nb/_sb3_pilot.py").read()
sb3 = sb3.replace('for d_ in ("drone-xsim-v5", "traces_fit_val"):', 'for d_ in ("drone-xsim-v5",):')
sb3 = sb3.replace('PKG = (SRC / "drone-xsim-v5").resolve(); TRD = (SRC / "traces_fit_val").resolve()\nassert not list(TRD.glob("melon*")) and len(list(TRD.glob("*.npz"))) == 12\n',
                  'PKG = (SRC / "drone-xsim-v5").resolve()\nassert (PKG / "xsim_core" / "reference_e4.py").exists() and (PKG / "experiments" / "select_ckpt.py").exists(), "bundle không phải bản E4"\n')
assert "TRD" not in sb3
md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
cells = [
md("""# E4 · P0 — kiểm trước chiến dịch (protocol v1.1) · xe B

**Trước khi chạy:** tải `e4_p0_bundle.zip` lên Drive `MyDrive/uav-drone-project/`. Rồi **Run all**, cho phép Drive. CPU là đủ.
Không train chiến dịch E4 ở đây. Kết quả: `MyDrive/uav-drone-project/e4_outputs/P0/`.

| Giai đoạn | Nội dung | Dừng khi |
|---|---|---|
| 0 | Cài đặt (PyBullet, MuJoCo, Crazyflow, SB3) | — |
| T | Test mới: reference_e4, hàm chọn checkpoint, **điều kiện cơ chế trên cả 3 sim, mọi engine** (I0 K1–K7 trên từng biến thể + cổng bắt lỗi) | có FAIL / skip |
| F | Khả thi quỹ đạo (Mellinger cmd100) trên **cả 3 sim**, mức L2 và L2×0,8 → **một mức chung** theo §2.4 | không mức nào đạt trên cả 3 sim → **dừng P0** |
| S | Smoke đường train E4 + chọn checkpoint (SB3) trên 3 sim, ít bước | lỗi |
| PROBE | Run thăm dò cf, seed 100, 2 000 000 bước (≈ 1 h) → validation 10 ứng viên → quy tắc số bước §5.3 | `STOP` → không chạy P1 |

Mất kết nối → **Run all** lại: các bước đã xong được dùng lại (train resume từ checkpoint, validation dùng lại kết quả đã lưu).
"""),
code("""from google.colab import drive
drive.mount('/content/drive')
import os
DRIVE_DIR = "/content/drive/MyDrive/uav-drone-project"
BUNDLE = os.path.join(DRIVE_DIR, "e4_p0_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {BUNDLE} — tải e4_p0_bundle.zip lên đúng thư mục này"
os.environ["NB_OUT"] = os.path.join(DRIVE_DIR, "e4_outputs", "P0")
RUN_PYB = True
PROBE_STEPS = 2_000_000   # chốt trong protocol v1.1 §5.3
PROBE_SEED = 100          # không thuộc 5 seed E4
print("CPU:", os.cpu_count())
"""),
code(setup),
code(sb3),
md("## T. Test mới (không đạt → dừng)"),
code("""rcT = {}
rcT["reference_e4"] = run(["tests.test_reference_e4"], "log_T_reference_e4.txt")
rcT["select_ckpt"] = run(["tests.test_select_ckpt"], "log_T_select_ckpt.txt")
rcT["e4_conditions"] = run(["tests.test_e4_conditions", "--sims", "pyb,mj,cf", "--engines", "all", "--out", str(OUT / "T_e4_conditions")], "log_T_e4_conditions.txt")
print(rcT)
assert all(v == 0 for v in rcT.values()), "Test P0 CHƯA ĐẠT — dừng, gửi log_T_*.txt + T_e4_conditions/"
"""),
md("## F. Khả thi quỹ đạo trên cả 3 sim → một mức chung (§2.4)"),
code("""FEAS = OUT / "F_feasibility"
rcF = {s: run(["experiments.feasibility_e4", "--sim", s, "--n", "40", "--levels", "L2,L2x08", "--out", str(FEAS)], f"log_F_{s}.txt") for s in ("pyb", "mj", "cf")}
rule = {s: json.load(open(FEAS / f"feasibility_e4_{s}_rule.json"))["rule"] for s in ("pyb", "mj", "cf")}
summ = pd.concat({s: pd.read_csv(FEAS / f"feasibility_e4_{s}_summary.csv", index_col=[0, 1]) for s in ("pyb", "mj", "cf")}); display(summ)
print(json.dumps(rule, indent=1))
if all(rule[s]["L2"] for s in rule): LEVEL = "L2"
elif all(rule[s]["L2x08"] for s in rule): LEVEL = "L2x08"
else: LEVEL = None
json.dump(dict(rule=rule, level=LEVEL, exit=rcF), open(OUT / "F_level_decision.json", "w"), indent=1)
print("MỨC CHUNG:", LEVEL)
assert all(v == 0 for v in rcF.values()), "feasibility_e4 lỗi — gửi log_F_*.txt"
assert LEVEL, "Không mức nào đạt quy tắc trên cả 3 sim → DỪNG P0 (protocol §2.4). Gửi F_feasibility/ + F_level_decision.json"
"""),
md("## S. Smoke đường train E4 + chọn checkpoint"),
code("""SM = OUT / "S_smoke"; rcS = {}
for s in ("pyb", "mj", "cf"):
    rcS[s + "_train"] = run(["experiments.train_track_e4", "--sim", s, "--steps", "4096", "--n-envs", "2", "--ckpt-every", "2048", "--smoke",
                             "--level", LEVEL, "--out", str(SM)], f"log_S_train_{s}.txt")
    rd = next(SM.glob(f"track_{s}_*"))
    rcS[s + "_select"] = run(["experiments.select_ckpt", "--run-dir", str(rd), "--every", "2048"], f"log_S_select_{s}.txt")
    sel = json.load(open(rd / "select_ckpt.json"))
    print(s, "ứng viên:", [c["step"] for c in sel["candidates"]], "| chọn:", sel["selected"]["step"], "| (smoke: learned_ok không có nghĩa)")
    assert (rd / "policy_selected.npz").exists() and len(sel["candidates"]) == 2
print(rcS)
assert all(v == 0 for v in rcS.values()), "Smoke E4 lỗi — dừng, gửi log_S_*.txt"
"""),
md("## PROBE. Run thăm dò cf → quy tắc số bước (§5.3)"),
code("""PR = OUT / "PROBE"
rcP = run(["experiments.train_track_e4", "--sim", "cf", "--seed", str(PROBE_SEED), "--steps", str(PROBE_STEPS), "--level", LEVEL, "--out", str(PR)], "log_PROBE_train.txt")
assert rcP == 0, "Train thăm dò lỗi — Run all lại để resume; vẫn lỗi thì gửi log_PROBE_train.txt"
rdP = next(PR.glob("track_cf_*"))
rcV = run(["experiments.select_ckpt", "--run-dir", str(rdP), "--every", "200000", "--probe-rule"], "log_PROBE_select.txt")
SELP = json.load(open(rdP / "select_ckpt.json"))
display(pd.DataFrame(SELP["candidates"]).assign(rmse_pad_cm=lambda d: (d.rmse_pad * 100).round(2)))
res = json.load(open(rdP / "result.json"))
print("bước/s:", round(res["steps_per_s_overall"]), "| QUY TẮC SỐ BƯỚC:", SELP["probe"]["decision"], SELP["probe"].get("reason", ""))
json.dump(dict(level=LEVEL, probe=SELP["probe"], sps=res["steps_per_s_overall"]), open(OUT / "P0_decision.json", "w"), indent=1, default=str)
"""),
code("""zp = OUT.parent / "ket_qua_e4_p0.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and not (p.suffix == ".pkl" or (p.suffix == ".zip" and p.parent.name != "val")):
            z.write(p, p.relative_to(OUT).as_posix())
print(zp, round(zp.stat().st_size / 1e6, 1), "MB")
if IN_COLAB:
    from google.colab import files; files.download(str(zp))
"""),
]
nbj = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
json.dump(nbj, open(OUTD / "e4_p0_v1_1.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(B, B.stat().st_size, OUTD / "e4_p0_v1_1.ipynb")
