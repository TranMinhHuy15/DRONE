"""Lưu kết quả an toàn khi chạy trên Colab + Google Drive (duyệt partner 28/11, mục E).

Vấn đề đã gặp (P1E, 28/11): Drive bị gỡ giữa chừng → "Cannot save file into a non-existent directory"; lượt đó phục hồi được nhờ resume,
nhưng không có gì ngăn việc đánh dấu "xong" khi một phần kết quả chưa lên Drive.

Cách dùng (notebook P3 trở đi; sửa thêm theo duyệt 28/11 chiều):
  check_mount(DRIVE_OUT)            — /content/drive phải là ĐIỂM MOUNT thật (không chỉ là thư mục tạo được), ghi–đọc–xóa thử, còn chỗ
  train_track_e4 --mirror DRIVE_DIR — run ghi cục bộ; sau MỖI checkpoint và khi xong, sync_dir sang Drive (không chờ tới cuối)
  sync_dir(src, dst, required=...)  — nguồn phải tồn tại và có file (không công nhận 0/0); mỗi artifact bắt buộc phải có ở nguồn và lên đích
                                      với sha256 khớp; chỉ khi đó mới ghi SYNC_OK.json, ngược lại SYNC_INCOMPLETE.json + SyncError
  inventory_ckpts(run_dir)          — KIỂM NHANH: đủ cặp ckpt_N.zip + vecnorm_N.pkl (không chứng minh nạp được)
  verify_ckpt_load(run_dir, N)      — KIỂM NẠP THẬT bằng SB3: số bước, kích thước obs/action, thống kê chuẩn hóa, predict
  "resume được" chỉ được nói sau verify_ckpt_load + một lượt smoke resume (notebook smoke P3).
"""
from __future__ import annotations

import argparse, glob, hashlib, json, os, shutil, sys, time, uuid, zipfile
from pathlib import Path

import numpy as np


class SyncError(RuntimeError):
    pass


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def mount_root(path):
    """Điểm mount gần nhất chứa path (đi ngược lên tới thư mục tồn tại)."""
    p = Path(path).absolute()
    while not p.exists():
        p = p.parent
    while not os.path.ismount(p):
        p = p.parent
    return p


def check_mount(path, min_free_mb=200, require_mount="/content/drive"):
    """Trước khi chạy: (1) nếu require_mount khác rỗng — path phải nằm dưới require_mount VÀ require_mount là một điểm mount thật
    (Drive đã mount; một thư mục cục bộ trùng tên không qua được); (2) ghi + fsync + đọc lại + xóa một file thử; (3) còn ≥ min_free_mb MB.
    Chạy cục bộ (không Colab) thì gọi với require_mount=""."""
    p = Path(path)
    if require_mount:
        rm = Path(require_mount)
        if not str(p.absolute()).startswith(str(rm.absolute())):
            raise SyncError(f"{p} không nằm dưới {rm}")
        if not os.path.ismount(rm):
            raise SyncError(f"{rm} KHÔNG phải điểm mount — Drive chưa mount (chỉ là thư mục cục bộ)")
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f".probe_{uuid.uuid4().hex}"
    data = os.urandom(4096)
    with open(probe, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    ok = probe.read_bytes() == data
    probe.unlink()
    free = shutil.disk_usage(p).free / 2**20
    if not ok:
        raise SyncError(f"{p}: đọc lại file thử không khớp")
    if free < min_free_mb:
        raise SyncError(f"{p}: chỉ còn {free:.0f} MB < {min_free_mb} MB")
    return dict(path=str(p), free_mb=round(free), mount=str(mount_root(p)), ok=True)


def assert_mounted(dst, require_mount):
    """Trước MỖI lần ghi gương (duyệt 28/11 tối, mục C): require_mount phải đang là điểm mount thật và dst nằm dưới nó.
    Drive mất mount giữa chừng → SyncError; không coi việc ghi vào thư mục cục bộ trùng đường dẫn là đã lưu lên Drive."""
    if not require_mount:
        return
    rm = Path(require_mount)
    if not str(Path(dst).absolute()).startswith(str(rm.absolute())):
        raise SyncError(f"{dst} không nằm dưới {rm}")
    if not os.path.ismount(rm):
        raise SyncError(f"{rm} KHÔNG còn là điểm mount — Drive chưa mount hoặc đã mất mount; chưa đồng bộ")


def sync_dir(src, dst, exclude=(".probe_",), retries=2, required=(), allow_empty=False, require_mount=""):
    """Đồng bộ một chiều src → dst có kiểm chứng. Trả manifest; lỗi → SyncError (sau khi ghi SYNC_INCOMPLETE.json nếu dst còn ghi được).
    Không bao giờ công nhận "0/0": nguồn phải là thư mục tồn tại và có ≥ 1 file (trừ allow_empty); mỗi mẫu trong `required` (glob tương đối)
    phải khớp ≥ 1 file ở nguồn VÀ đã lên đích với sha256 khớp."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise SyncError(f"nguồn {src} không tồn tại hoặc không phải thư mục")
    files = sorted(f for f in src.rglob("*") if f.is_file() and not any(f.name.startswith(e) for e in exclude)
                   and f.name not in ("SYNC_OK.json", "SYNC_INCOMPLETE.json"))
    if not files and not allow_empty:
        raise SyncError(f"nguồn {src} không có file nào — không ghi SYNC_OK")
    miss_src = [r for r in required if not list(src.glob(r))]
    assert_mounted(dst, require_mount)           # kiểm TRƯỚC khi tạo thư mục đích
    dst.mkdir(parents=True, exist_ok=True)
    done, failed = [], []
    for f in files:
        rel = f.relative_to(src); tgt = dst / rel; h = sha256(f)
        if tgt.exists() and tgt.stat().st_size == f.stat().st_size and sha256(tgt) == h:
            done.append(dict(file=rel.as_posix(), sha256=h, bytes=f.stat().st_size, copied=False)); continue
        err = None
        for k in range(retries + 1):
            try:
                assert_mounted(dst, require_mount)
                tgt.parent.mkdir(parents=True, exist_ok=True)
                tmp = tgt.with_name(tgt.name + ".part")
                shutil.copyfile(f, tmp); os.replace(tmp, tgt)
                if sha256(tgt) != h:
                    raise SyncError("sha256 sau khi chép không khớp")
                done.append(dict(file=rel.as_posix(), sha256=h, bytes=f.stat().st_size, copied=True)); err = None; break
            except Exception as e:  # noqa: BLE001 — ghi lại mọi lỗi I/O rồi thử lại
                err = repr(e); time.sleep(1 + k)
        if err:
            failed.append(dict(file=rel.as_posix(), error=err))
    ok_names = {d["file"] for d in done}
    miss_dst = [r for r in required if r not in miss_src and not any(Path(f).match(r) for f in ok_names)]
    for r in miss_src:
        failed.append(dict(file=r, error="artifact bắt buộc KHÔNG có ở nguồn"))
    for r in miss_dst:
        failed.append(dict(file=r, error="artifact bắt buộc chưa lên đích"))
    man = dict(src=str(src), dst=str(dst), n_files=len(files), n_ok=len(done), n_failed=len(failed), failed=failed, files=done,
               required=list(required), at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    name = "SYNC_OK.json" if not failed else "SYNC_INCOMPLETE.json"
    try:
        assert_mounted(dst, require_mount)
        for old in ("SYNC_OK.json", "SYNC_INCOMPLETE.json"):
            if (dst / old).exists(): (dst / old).unlink()
        json.dump(man, open(dst / name, "w"), indent=1)
    except Exception as e:  # noqa: BLE001
        failed.append(dict(file=name, error=repr(e)))
    if failed:
        raise SyncError(f"{len(failed)}/{len(files)} file CHƯA lên {dst}: " + "; ".join(x["file"] for x in failed[:5]))
    return man


def restore_run(mirror_dir, local_dir):
    """Phục hồi một run từ gương (Drive) vào thư mục cục bộ TRỐNG/mới (runtime Colab bị thay): chỉ nhận gương có SYNC_OK.json;
    chép mọi file trong manifest và so sha256 với manifest. Sai/thiếu → SyncError (thư mục cục bộ dở dang bị xóa)."""
    mirror_dir, local_dir = Path(mirror_dir), Path(local_dir)
    man_f = mirror_dir / "SYNC_OK.json"
    if not man_f.exists():
        raise SyncError(f"{mirror_dir}: không có SYNC_OK.json (gương chưa từng đồng bộ đủ) — không phục hồi")
    if local_dir.exists() and any(local_dir.iterdir()):
        raise SyncError(f"{local_dir} không trống — chỉ phục hồi vào thư mục mới")
    man = json.load(open(man_f)); bad = []
    try:
        for f in man["files"]:
            src, tgt = mirror_dir / f["file"], local_dir / f["file"]
            tgt.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                bad.append(f"{f['file']}: thiếu trên gương"); continue
            shutil.copyfile(src, tgt)
            if sha256(tgt) != f["sha256"]:
                bad.append(f"{f['file']}: sha256 khác manifest")
        if bad:
            raise SyncError(f"phục hồi {mirror_dir.name} lỗi {len(bad)} file: " + "; ".join(bad[:5]))
    except Exception:
        shutil.rmtree(local_dir, ignore_errors=True); raise
    return dict(run=mirror_dir.name, n_files=len(man["files"]), manifest_at=man.get("at"), ok=True)


def inventory_ckpts(run_dir):
    """KIỂM NHANH (chỉ tên file, kích thước, zip mở được và có policy.pth) — KHÔNG chứng minh nạp/resume được.
    'usable' ở đây nghĩa là "đủ cặp file"; muốn nói "resume được" phải qua verify_ckpt_load() và một lượt smoke resume."""
    rd = Path(run_dir); rows = []
    steps = sorted({int(f.stem.split("_")[1]) for f in rd.glob("ckpt_*.zip") if f.stem.split("_")[1].isdigit()} |
                   {int(f.stem.split("_")[1]) for f in rd.glob("vecnorm_*.pkl") if f.stem.split("_")[1].isdigit()})
    for n in steps:
        z, v = rd / f"ckpt_{n}.zip", rd / f"vecnorm_{n}.pkl"
        zok = False
        if z.exists() and z.stat().st_size > 0:
            try:
                with zipfile.ZipFile(z) as Z:
                    zok = Z.testzip() is None and any(x.endswith("policy.pth") for x in Z.namelist())
            except zipfile.BadZipFile:
                zok = False
        vok = v.exists() and v.stat().st_size > 0
        rows.append(dict(step=n, ckpt_zip=zok, vecnorm=vok, usable=zok and vok))
    prog = json.load(open(rd / "progress.json")) if (rd / "progress.json").exists() else {}
    usable = [r["step"] for r in rows if r["usable"]]
    final = (rd / "final.zip").exists() and (rd / "vecnorm_final.pkl").exists()
    return dict(run=rd.name, n_ckpt=len(rows), usable=len(usable), latest_usable=max(usable) if usable else None,
                progress_last_ckpt=prog.get("last_ckpt"), final_pair=final, broken=[r for r in rows if not r["usable"]],
                ok=bool(usable) and (prog.get("last_ckpt") in (None, max(usable))))


def verify_ckpt_load(run_dir, step, n_envs=4):
    """Kiểm nạp THẬT (cần SB3 + simulator): PPO.load(ckpt_N.zip) và VecNormalize.load(vecnorm_N.pkl) trên env của run;
    num_timesteps == N; không gian quan sát (25,) / action (4,) khớp env; thống kê chuẩn hóa đúng kích thước, hữu hạn; predict chạy được."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from envs.track_env_e4 import TrackEnvE4
    rd = Path(run_dir); cfg = json.load(open(rd / "config.json"))
    from envs.track_env_e4 import obs_dim, obs_kw
    okw = obs_kw(cfg); od = obs_dim(**okw)
    mk = lambda: TrackEnvE4(cfg["sim"], cfg.get("engine"), cond=cfg.get("cond", "nominal"), level=cfg.get("level", "L2"), **okw)
    venv = DummyVecEnv([mk])
    out = dict(run=rd.name, step=int(step))
    try:
        vn = VecNormalize.load(str(rd / f"vecnorm_{step}.pkl"), venv); vn.training = False
        model = PPO.load(str(rd / f"ckpt_{step}.zip"), env=vn, device="cpu")
        env = venv.envs[0]
        obs = vn.reset()
        act, _ = model.predict(obs, deterministic=True)
        out.update(num_timesteps=int(model.num_timesteps), steps_match=int(model.num_timesteps) == int(step),
                   obs_shape_ok=tuple(model.observation_space.shape) == tuple(env.observation_space.shape) == (od,),
                   act_shape_ok=tuple(model.action_space.shape) == tuple(env.action_space.shape) == (4,),
                   vecnorm_ok=tuple(vn.obs_rms.mean.shape) == (od,) and bool(np.all(np.isfinite(vn.obs_rms.mean)) and np.all(vn.obs_rms.var > 0)),
                   predict_ok=bool(np.all(np.isfinite(act))) and act.shape == (1, 4))
    except Exception as e:  # noqa: BLE001
        out.update(error=f"{type(e).__name__}: {e}")
    finally:
        venv.close()
    out["ok"] = all(out.get(k) for k in ("steps_match", "obs_shape_ok", "act_shape_ok", "vecnorm_ok", "predict_ok"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("inventory"); a1.add_argument("runs", help="glob thư mục run, ngăn bằng dấu phẩy")
    a2 = sub.add_parser("sync"); a2.add_argument("src"); a2.add_argument("dst"); a2.add_argument("--require-mount", default="")
    a2.add_argument("--required", default="", help="glob tương đối bắt buộc, ngăn bằng dấu phẩy")
    a5 = sub.add_parser("restore"); a5.add_argument("mirror"); a5.add_argument("local")
    a3 = sub.add_parser("check"); a3.add_argument("path"); a3.add_argument("--require-mount", default="/content/drive")
    a4 = sub.add_parser("verify"); a4.add_argument("runs"); a4.add_argument("--step", default="latest")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        try:
            print(json.dumps(check_mount(a.path, require_mount=a.require_mount))); return 0
        except SyncError as e:
            print("CHƯA SẴN SÀNG:", e); return 2
    if a.cmd == "verify":
        R = []
        for d in (d for p in a.runs.split(",") for d in sorted(glob.glob(p)) if Path(d).is_dir()):
            inv = inventory_ckpts(d); st = inv["latest_usable"] if a.step == "latest" else int(a.step)
            R.append(verify_ckpt_load(d, st) if st is not None else dict(run=Path(d).name, ok=False, error="không có cặp checkpoint"))
            print(json.dumps(R[-1], ensure_ascii=False))
        ok = bool(R) and all(r["ok"] for r in R)
        print(f"GATE ckpt_load: {'PASS' if ok else 'FAIL'} {sum(r['ok'] for r in R)}/{len(R)}"); return 0 if ok else 1
    if a.cmd == "restore":
        try:
            print(json.dumps(restore_run(a.mirror, a.local), ensure_ascii=False)); return 0
        except SyncError as e:
            print("PHỤC HỒI LỖI:", e); return 2
    if a.cmd == "sync":
        try:
            m = sync_dir(a.src, a.dst, required=tuple(x for x in a.required.split(",") if x), require_mount=a.require_mount)
            print(f"SYNC OK: {m['n_ok']}/{m['n_files']} file"); return 0
        except SyncError as e:
            print("SYNC THIẾU:", e); return 2
    R = [inventory_ckpts(d) for p in a.runs.split(",") for d in sorted(glob.glob(p)) if Path(d).is_dir()]
    for r in R:
        print(f"{r['run']}: {r['usable']}/{r['n_ckpt']} cặp đủ file (CHƯA kiểm nạp), mới nhất {r['latest_usable']}, progress {r['progress_last_ckpt']}, "
              f"final {'có' if r['final_pair'] else 'KHÔNG'} — {'OK' if r['ok'] else 'THIẾU'}")
    print(f"GATE ckpt_inventory (kiểm nhanh, không phải kiểm resume): {'PASS' if R and all(r['ok'] for r in R) else 'FAIL'} {sum(r['ok'] for r in R)}/{len(R)}")
    return 0 if R and all(r["ok"] for r in R) else 1


if __name__ == "__main__":
    sys.exit(main())
