"""Kiểm nạp checkpoint THẬT (duyệt partner 28/11 chiều, mục B). Cần SB3 + simulator → chạy trong notebook smoke P3.

python -m tests.test_ckpt_load --run-dir <run smoke đã train>
L1 cặp checkpoint mới nhất của run: verify_ckpt_load ok (số bước, obs (25,), action (4,), VecNormalize hữu hạn, predict)
L2 bản sao có policy.pth GIẢ + vecnorm .pkl RÁC: inventory_ckpts vẫn coi là "đủ cặp file" (kiểm nhanh) NHƯNG verify_ckpt_load = không đạt
"""
import argparse, json, shutil, sys, tempfile, zipfile
from pathlib import Path

from experiments import drive_io as IO


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); a = ap.parse_args(argv)
    rd = Path(a.run_dir); ok = {}
    inv = IO.inventory_ckpts(rd); n = inv["latest_usable"]
    r = IO.verify_ckpt_load(rd, n) if n is not None else dict(ok=False, error="không có cặp")
    print(json.dumps(r, ensure_ascii=False)); ok["L1_real_ckpt_loads"] = bool(r["ok"])
    T = Path(tempfile.mkdtemp()) / rd.name; T.mkdir(parents=True)
    shutil.copy(rd / "config.json", T / "config.json")
    with zipfile.ZipFile(T / f"ckpt_{n}.zip", "w") as Z:
        Z.writestr("policy.pth", b"gia")
    (T / f"vecnorm_{n}.pkl").write_bytes(b"khong phai pickle")
    inv2 = IO.inventory_ckpts(T); r2 = IO.verify_ckpt_load(T, n)
    print(json.dumps(r2, ensure_ascii=False))
    ok["L2_fake_pair_inventory_yes_load_no"] = inv2["usable"] == 1 and not r2["ok"]
    for k, v in ok.items():
        print(f"{k:38s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE ckpt_load: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
