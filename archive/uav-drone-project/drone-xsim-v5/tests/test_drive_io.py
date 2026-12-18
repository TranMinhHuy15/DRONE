"""drive_io (duyệt partner 28/11, mục E). Không cần Drive thật: mô phỏng bằng thư mục tạm.

D1 check_mount: thư mục ghi được → OK (require_mount=""); thư mục thường giả làm Drive (không phải điểm mount) → SyncError
D2 sync_dir: đủ file, sha256 khớp → SYNC_OK.json; chạy lại không chép lại
D3 sync_dir: đích không ghi được (một thư mục con bị chiếm bởi file) → SyncError, không có SYNC_OK.json, có danh sách file chưa lên
D4 inventory_ckpts: cặp đủ / zip hỏng / thiếu vecnorm được phân biệt; progress.last_ckpt phải là cặp dùng được mới nhất
   (kiểm nhanh: policy.pth giả + .pkl rác vẫn qua — đúng thiết kế; nạp thật ở tests/test_ckpt_load.py, cần SB3)
D5 sync_dir không bao giờ công nhận 0/0: nguồn không tồn tại → lỗi; nguồn rỗng → lỗi; thiếu artifact bắt buộc ở nguồn → lỗi, SYNC_INCOMPLETE
D6 (28/11 tối, C) sync_dir với require_mount không phải điểm mount → lỗi TRƯỚC khi tạo thư mục đích (không ghi gì)
D7 (28/11 tối) restore_run: gương có SYNC_OK → phục hồi vào thư mục mới, sha256 khớp manifest; file gương bị sửa → lỗi và xóa phần dở;
   gương không có SYNC_OK → lỗi; thư mục đích không trống → lỗi
"""
import json, sys, tempfile, zipfile
from pathlib import Path

from experiments import drive_io as IO


def main():
    T = Path(tempfile.mkdtemp()); ok = {}
    fake = T / "content" / "drive"; fake.mkdir(parents=True)
    try:
        IO.check_mount(fake / "MyDrive" / "x", min_free_mb=1, require_mount=str(fake)); not_mount = False
    except IO.SyncError as e:
        not_mount = "KHÔNG phải điểm mount" in str(e)
    ok["D1_check_mount"] = IO.check_mount(T / "drive", min_free_mb=1, require_mount="")["ok"] and not_mount
    src = T / "local"; (src / "E2").mkdir(parents=True)
    (src / "a.csv").write_text("x,y\n1,2\n"); (src / "E2" / "b.csv").write_text("z\n3\n")
    m = IO.sync_dir(src, T / "drive" / "out"); m2 = IO.sync_dir(src, T / "drive" / "out")
    ok["D2_sync_verified_idempotent"] = m["n_ok"] == 2 and (T / "drive" / "out" / "SYNC_OK.json").exists() and not any(f["copied"] for f in m2["files"])
    dst = T / "drive" / "bad"; dst.mkdir(); (dst / "E2").write_text("chiếm chỗ thư mục")
    try:
        IO.sync_dir(src, dst, retries=0); ok["D3_partial_sync_fails_loudly"] = False
    except IO.SyncError as e:
        inc = json.load(open(dst / "SYNC_INCOMPLETE.json"))
        ok["D3_partial_sync_fails_loudly"] = "E2/b.csv" in str(e) and not (dst / "SYNC_OK.json").exists() and inc["n_failed"] == 1
    rd = T / "run"; rd.mkdir()
    for n in (100, 200, 300):
        with zipfile.ZipFile(rd / f"ckpt_{n}.zip", "w") as Z:
            Z.writestr("policy.pth", b"w")
    (rd / "vecnorm_100.pkl").write_bytes(b"v"); (rd / "vecnorm_200.pkl").write_bytes(b"v")      # 300: thiếu vecnorm
    (rd / "ckpt_400.zip").write_bytes(b"not a zip"); (rd / "vecnorm_400.pkl").write_bytes(b"v")  # 400: zip hỏng
    json.dump(dict(last_ckpt=200), open(rd / "progress.json", "w"))
    r = IO.inventory_ckpts(rd)
    ok["D4_inventory"] = r["usable"] == 2 and r["latest_usable"] == 200 and r["ok"] and {b["step"] for b in r["broken"]} == {300, 400}
    json.dump(dict(last_ckpt=400), open(rd / "progress.json", "w"))
    ok["D4_inventory"] = ok["D4_inventory"] and not IO.inventory_ckpts(rd)["ok"]
    errs = []
    for args in ((T / "khong_co", T / "d5a"), (T / "rong", T / "d5b")):
        if args[0].name == "rong": args[0].mkdir()
        try:
            IO.sync_dir(*args); errs.append(False)
        except IO.SyncError:
            errs.append(not (args[1] / "SYNC_OK.json").exists())
    try:
        IO.sync_dir(src, T / "d5c", required=("a.csv", "final.zip")); errs.append(False)
    except IO.SyncError as e:
        errs.append("final.zip" in str(e) and (T / "d5c" / "SYNC_INCOMPLETE.json").exists() and not (T / "d5c" / "SYNC_OK.json").exists())
    ok["D5_no_0of0_required_artifacts"] = all(errs) and len(errs) == 3
    fakem = T / "fake_mount"; fakem.mkdir()
    try:
        IO.sync_dir(src, fakem / "MyDrive" / "out", require_mount=str(fakem)); d6 = False
    except IO.SyncError as e:
        d6 = "mount" in str(e) and not (fakem / "MyDrive").exists()
    ok["D6_mount_checked_before_write"] = d6
    mir = T / "drive" / "out"
    r = IO.restore_run(mir, T / "rest1")
    same = all(IO.sha256(T / "rest1" / f) == IO.sha256(src / f) for f in ("a.csv", "E2/b.csv"))
    (T / "rest2").mkdir(); (T / "rest2" / "x").write_text("y")
    errs7 = []
    try:
        IO.restore_run(mir, T / "rest2"); errs7.append(False)
    except IO.SyncError:
        errs7.append(True)
    (mir / "a.csv").write_text("bị sửa\n")
    try:
        IO.restore_run(mir, T / "rest3"); errs7.append(False)
    except IO.SyncError as e:
        errs7.append("sha256" in str(e) and not (T / "rest3").exists())
    try:
        IO.restore_run(T / "d5c", T / "rest4"); errs7.append(False)
    except IO.SyncError:
        errs7.append(True)
    ok["D7_restore_verified"] = r["ok"] and same and all(errs7)
    for k, v in ok.items():
        print(f"{k:32s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE drive_io: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
