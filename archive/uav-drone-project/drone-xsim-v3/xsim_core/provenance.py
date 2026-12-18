"""F08: dấu vân tay bất biến của một run, kiểm khi resume.

Lưu: full Git SHA (nếu có), hash toàn bộ mã nguồn package, tham số plant + phys_mods, action/controller,
tần số, cấu hình PPO, chuẩn hóa, version các thư viện. Resume chỉ được phép khi các trường quan trọng trùng;
khác thì phải tạo run mới (thư mục khác).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from importlib import metadata
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
CRITICAL = ("code_sha256", "sim", "config", "engine", "action", "seed", "plant", "env", "ppo", "normalization")
LIBS = ("numpy", "scipy", "gymnasium", "stable-baselines3", "torch", "pybullet", "mujoco", "crazyflow", "jax")


def code_hash(root: Path = PKG_ROOT) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts or "runs" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def git_sha(root: Path = PKG_ROOT):
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def lib_versions():
    out = {}
    for m in LIBS:
        try:
            out[m] = metadata.version(m)
        except Exception:
            out[m] = None
    return out


def _canon(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def make_fingerprint(sim, config, engine, action, seed, plant: dict, env: dict, ppo: dict, normalization: dict) -> dict:
    return _canon(dict(code_sha256=code_hash(), git_sha=git_sha(), sim=sim, config=config, engine=engine, action=action, seed=seed,
                       plant=plant, env=env, ppo=ppo, normalization=normalization, versions=lib_versions()))


def diff_fingerprint(old: dict, new: dict, keys=CRITICAL):
    return [k for k in keys if old.get(k) != new.get(k)]


def check_or_write(run_dir, fp: dict, resuming: bool):
    """Chưa có fingerprint → ghi. Có rồi và đang resume → so; khác trường quan trọng thì dừng."""
    f = Path(run_dir) / "fingerprint.json"
    if f.exists():
        old = json.load(open(f))
        bad = diff_fingerprint(old, fp)
        if bad:
            raise RuntimeError(f"Không resume được {run_dir}: khác {bad}. Tạo run mới (đổi --out hoặc tên run).")
        return old
    if resuming:
        raise RuntimeError(f"{run_dir} có checkpoint nhưng không có fingerprint.json (run tạo bởi code cũ). Tạo run mới.")
    json.dump(fp, open(f, "w"), indent=1)
    return fp
