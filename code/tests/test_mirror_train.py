"""Train + gương + phục hồi từ gương (duyệt partner 28/11 tối, mục A, B, C và kiểm phục hồi). Cần SB3 + Crazyflow → chạy trong notebook P3.

python -m tests.test_mirror_train --work <thư mục tạm cục bộ>
M1 (B) train 20 480 bước với --mirror: mã thoát 0; result.json cục bộ và bản gương GIỐNG HỆT (sha256); có mirror_log.json; gương có SYNC_OK.json
M2 (A, C) gương nằm dưới một "điểm mount" giả (thư mục thường): train đạt cổng nhưng đồng bộ cuối lỗi → mã thoát 3 (không phải 0);
   gương không có gì được ghi (kiểm mount trước khi tạo thư mục)
M3 (phục hồi) phục hồi run M1 từ gương vào thư mục cục bộ MỚI, so sha256 với manifest, rồi train tiếp tới 40 960 bước:
   resume từ ckpt_20480, 2 đoạn, đủ bước, mã thoát 0
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

from experiments.drive_io import restore_run, sha256

CK = 20480
PY = [sys.executable, "-X", "utf8", "-u", "-m", "experiments.train_track_e4"]


def train(out, mirror, steps, seed, mount=None):
    args = PY + ["--sim", "cf", "--cond", "act_slow", "--seed", str(seed), "--ppo-config", "B", "--lr-horizon", "2000000", "--level", "L2",
                 "--ckpt-every", str(CK), "--steps", str(steps), "--out", str(out), "--mirror", str(mirror)]
    if mount is not None:
        args += ["--mirror-mount", mount]
    p = subprocess.run(args, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(argv)
    import importlib.util
    miss = [m for m in ("torch", "stable_baselines3", "crazyflow") if importlib.util.find_spec(m) is None]
    if miss:
        print(f"GATE mirror_train: FAIL — thiếu {miss} (kiểm này cần SB3 + Crazyflow; chạy trong notebook P3)"); return False
    W = Path(a.work); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); ok = {}
    run = "track_cf_first_principles_act_slow_B_s901"
    rc, log = train(W / "local1", W / "mirror", CK, 901, mount="")
    loc, mir = W / "local1" / run, W / "mirror" / run
    ok["M1_exit0_result_identical"] = rc == 0 and (mir / "SYNC_OK.json").exists() and (loc / "mirror_log.json").exists() \
        and sha256(loc / "result.json") == sha256(mir / "result.json") and sha256(loc / "mirror_log.json") == sha256(mir / "mirror_log.json")
    if not ok["M1_exit0_result_identical"]:
        print(log[-3000:])
    fake = W / "fake_mount"; fake.mkdir()
    rc2, log2 = train(W / "local2", fake / "MyDrive", CK, 902, mount=str(fake))
    ok["M2_final_mirror_fail_exit3"] = rc2 == 3 and not (fake / "MyDrive").exists() and "KHÔNG còn là điểm mount" in log2
    if not ok["M2_final_mirror_fail_exit3"]:
        print("rc2 =", rc2); print(log2[-2000:])
    rr = restore_run(mir, W / "local3" / run)
    rc3, log3 = train(W / "local3", W / "mirror", 2 * CK, 901, mount="")
    pr = json.load(open(W / "local3" / run / "progress.json")); res = json.load(open(W / "local3" / run / "result.json"))
    ok["M3_restore_fresh_dir_then_resume"] = rr["ok"] and rc3 == 0 and f"ckpt_{CK}.zip ({CK} bước)" in log3 and len(pr["segments"]) == 2 \
        and res["meta"]["steps"] >= 2 * CK
    if not ok["M3_restore_fresh_dir_then_resume"]:
        print(log3[-3000:])
    for k, v in ok.items():
        print(f"{k:36s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE mirror_train: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
