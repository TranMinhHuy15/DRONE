import json, sys, zipfile
from pathlib import Path
PKG = Path("/home/claude/xsim5")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
B = OUTD / "e4_p0b2_bundle.zip"
with zipfile.ZipFile(B, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PKG.rglob("*")):
        r = p.relative_to(PKG)
        if p.is_file() and "__pycache__" not in r.parts and r.parts[0] not in ("results", ".git") and p.suffix not in (".pyc", ".ipynb"):
            z.write(p, "drone-xsim-v5/" + r.as_posix())
setup = open("/home/claude/i0nb/_setup_pilot.py").read().replace("./train_pilot_v2_outputs", "./e4_p0b_outputs")
sb3 = open("/home/claude/i0nb/_sb3_pilot.py").read()
sb3 = sb3.replace('for d_ in ("drone-xsim-v5", "traces_fit_val"):', 'for d_ in ("drone-xsim-v5",):')
sb3 = sb3.replace('PKG = (SRC / "drone-xsim-v5").resolve(); TRD = (SRC / "traces_fit_val").resolve()\nassert not list(TRD.glob("melon*")) and len(list(TRD.glob("*.npz"))) == 12\n',
                  'PKG = (SRC / "drone-xsim-v5").resolve()\nassert (PKG / "tests" / "test_ppo_v12.py").exists(), "bundle không phải bản E4 v1.2"\n')
assert "TRD" not in sb3
md = lambda s: dict(cell_type="markdown", metadata={}, source=s)
code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s)
cells = [
md("""# E4 · P0b (bản 2) — run thăm dò lại với PPO ổn định hơn (protocol v1.2) · xe B

**Trước khi chạy:** tải `e4_p0b2_bundle.zip` lên Drive `MyDrive/uav-drone-project/`. Rồi **Run all**, cho phép Drive. CPU là đủ.
Kết quả: `MyDrive/uav-drone-project/e4_outputs/P0b/` (thư mục mới; P0 v1.1 giữ nguyên).
Không chạy lại I0/F: mức quỹ đạo **L2** đã chốt ở P0 (đọc từ `e4_outputs/P0/F_level_decision.json` nếu còn).

| Giai đoạn | Nội dung | Dừng khi |
|---|---|---|
| 0 | Cài đặt | — |
| K | Kiểm nhỏ: lịch LR toàn cục + resume (LR đúng lịch sau resume, fingerprint ổn định), dừng sớm theo KL, cấu hình B dựng được; hồi quy reference/select | có FAIL |
| PROBE-A | cf, seed 100, **cấu hình A** (target_kl 0,02 + LR giảm tuyến tính theo bước toàn cục, horizon 2M), 2M bước → validation → quy tắc §5.3 | — |
| PROBE-B | **chỉ khi A ra STOP**: như trên với cấu hình B (thêm rollout 1 024 bước/env, batch 256) | — |
| Quyết định | A đạt → dùng A; A STOP và B đạt → dùng B; cả hai STOP → **dừng**, chẩn đoán tiếp | — |

Thời gian: K ≈ 10 phút; mỗi PROBE ≈ 80–90 phút train + ≈ 6 phút validation. Mất kết nối → **Run all** lại (train resume trong cùng phiên thư viện; nếu báo khác `versions` thì đổi tên thư mục PROBE đó thành `..._cu` rồi chạy lại).
"""),
code("""from google.colab import drive
drive.mount('/content/drive')
import os
DRIVE_DIR = "/content/drive/MyDrive/uav-drone-project"
BUNDLE = os.path.join(DRIVE_DIR, "e4_p0b2_bundle.zip")
assert os.path.exists(BUNDLE), f"Chưa thấy {BUNDLE} — tải e4_p0b2_bundle.zip lên đúng thư mục này"
BUNDLE_SHA16 = "__SHA16__"   # notebook chỉ chạy với đúng bundle đi kèm
os.environ["NB_OUT"] = os.path.join(DRIVE_DIR, "e4_outputs", "P0b")
RUN_PYB = False           # P0b chỉ dùng cf (Crazyflow) + MuJoCo không cần; bỏ build PyBullet cho nhanh
PROBE_STEPS = 2_000_000   # protocol §5.3
PROBE_SEED = 100          # không thuộc 5 seed E4
print("CPU:", os.cpu_count())
"""),
code(setup),
code(sb3),
code("""import json
f_lv = Path(DRIVE_DIR) / "e4_outputs" / "P0" / "F_level_decision.json"
LEVEL = json.load(open(f_lv))["level"] if f_lv.exists() else "L2"
assert LEVEL == "L2", f"P0 đã chốt L2; đọc được {LEVEL}"
print("Mức quỹ đạo:", LEVEL, "| nguồn:", f_lv if f_lv.exists() else "protocol (P0 27/11: L2 đạt trên cả 3 sim)")
"""),
md("## K. Kiểm nhỏ trước run dài (không đạt → dừng)"),
code("""import hashlib, shutil
sha16 = hashlib.sha256(open(BUNDLE, "rb").read()).hexdigest()[:16]
assert sha16 == BUNDLE_SHA16, f"Bundle trên Drive ({sha16}) không phải bản đi kèm notebook ({BUNDLE_SHA16}) — tải lại e4_p0b2_bundle.zip"
if (OUT / "K_ppo_v12").exists():
    shutil.rmtree(OUT / "K_ppo_v12")   # chỉ dữ liệu test của lần chạy trước
rcK = {"reference_e4": run(["tests.test_reference_e4"], "log_K_reference_e4.txt"),
       "select_ckpt": run(["tests.test_select_ckpt"], "log_K_select_ckpt.txt"),
       "ppo_v12": run(["tests.test_ppo_v12", "--out", str(OUT / "K_ppo_v12")], "log_K_ppo_v12.txt")}
print(rcK)
assert all(v == 0 for v in rcK.values()), "Kiểm nhỏ CHƯA ĐẠT — dừng, gửi log_K_*.txt + K_ppo_v12/"
"""),
md("## PROBE-A → (chỉ khi STOP) PROBE-B → quyết định"),
code("""def probe(cfg):
    out = OUT / f"PROBE_{cfg}"
    rc = run(["experiments.train_track_e4", "--sim", "cf", "--seed", str(PROBE_SEED), "--steps", str(PROBE_STEPS), "--level", LEVEL,
              "--ppo-config", cfg, "--out", str(out)], f"log_PROBE_{cfg}_train.txt")
    assert rc == 0, f"Train thăm dò {cfg} lỗi — Run all lại để resume; vẫn lỗi thì gửi log_PROBE_{cfg}_train.txt"
    rd = next(out.glob(f"track_cf_*_{cfg}_s{PROBE_SEED}"))
    rcv = run(["experiments.select_ckpt", "--run-dir", str(rd), "--every", "200000", "--probe-rule"], f"log_PROBE_{cfg}_select.txt")
    assert rcv == 0, f"select_ckpt {cfg} lỗi — gửi log_PROBE_{cfg}_select.txt"
    sel = json.load(open(rd / "select_ckpt.json")); res = json.load(open(rd / "result.json"))
    display(pd.DataFrame(sel["candidates"]).assign(rmse_pad_cm=lambda d: (d.rmse_pad * 100).round(2)))
    import glob
    P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(rd / "logs" / "seg*" / "progress.csv")))]).dropna(subset=["train/approx_kl"])
    P["b"] = (P["time/total_timesteps"] // 200_000) * 200_000
    display(P.groupby("b")[["train/learning_rate", "train/std", "train/approx_kl", "train/clip_fraction"]].mean().round(5).T)
    print(f"[{cfg}] bước/s: {res['steps_per_s_overall']:.0f} | QUY TẮC SỐ BƯỚC: {sel['probe']['decision']} {sel['probe'].get('reason', '')}")
    return dict(decision=sel["probe"]["decision"], probe=sel["probe"], sps=res["steps_per_s_overall"], run=rd.name)

R = {"A": probe("A")}
if R["A"]["decision"] == "STOP":
    R["B"] = probe("B")
chosen = "A" if R["A"]["decision"] != "STOP" else ("B" if R.get("B", {}).get("decision", "STOP") != "STOP" else None)
DEC = dict(level=LEVEL, chosen_ppo_config=chosen, N=(R[chosen]["decision"] if chosen else "STOP"), results=R)
json.dump(DEC, open(OUT / "P0b_decision.json", "w"), indent=1, default=str)
print("CẤU HÌNH PPO:", chosen, "| SỐ BƯỚC:", DEC["N"])
"""),
code("""zp = OUT.parent / "ket_qua_e4_p0b.zip"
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
import hashlib
sha16 = hashlib.sha256(open(B, "rb").read()).hexdigest()[:16]
txt = json.dumps(nbj, indent=1, ensure_ascii=False).replace("__SHA16__", sha16)
open(OUTD / "e4_p0b_v1_2b.ipynb", "w", encoding="utf-8").write(txt)
print("sha16", sha16)
print(B, B.stat().st_size)
