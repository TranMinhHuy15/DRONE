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
CRITICAL = ("code_sha256", "sim", "config", "engine", "action", "seed", "n_envs", "plant", "env", "ppo", "normalization",
            "versions", "sim_source")
SIM_PKG = {"pyb": "gym_pybullet_drones", "mj": "multi_drone_mujoco", "cf": "crazyflow"}
SRC_EXT = (".py", ".urdf", ".xml", ".toml", ".yaml", ".json")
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
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def tree_hash(root: Path, ext=SRC_EXT) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.suffix in ext and "__pycache__" not in p.parts:
            h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def sim_source_info(sim: str) -> dict:
    """Nguồn simulator THỰC SỰ được import (đường dẫn package, hash mã + mô hình, commit git nếu có)."""
    import importlib.util
    name = SIM_PKG.get(sim)
    if name is None:
        return dict(package=None)
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        return dict(package=name, path=None, tree_sha256=None, git_sha=None)
    root = Path(list(spec.submodule_search_locations)[0]).resolve()
    return dict(package=name, path=str(root), tree_sha256=tree_hash(root), git_sha=git_sha(root))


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


def make_fingerprint(sim, config, engine, action, seed, plant: dict, env: dict, ppo: dict, normalization: dict,
                     n_envs: int = 1, sim_source: dict | None = None) -> dict:
    src = sim_source if sim_source is not None else sim_source_info(sim)
    # path không vào phần so sánh (Colab /content vs Windows D:), chỉ hash + commit
    return _canon(dict(code_sha256=code_hash(), git_sha=git_sha(), sim=sim, config=config, engine=engine, action=action, seed=seed,
                       n_envs=int(n_envs), plant=plant, env=env, ppo=ppo, normalization=normalization, versions=lib_versions(),
                       sim_source={k: v for k, v in src.items() if k != "path"}, sim_source_path=src.get("path")))


def diff_fingerprint(old: dict, new: dict, keys=CRITICAL):
    return [k for k in keys if old.get(k) != new.get(k)]


def check_or_write(run_dir, fp: dict, resuming: bool, accept_code_from: str | None = None):
    """Chưa có fingerprint → ghi. Có rồi và đang resume → so; khác trường quan trọng thì dừng.
    Trả fingerprint HIỆN TẠI (không trả bản cũ), và ghi thêm một dòng vào resume_log.jsonl với metadata môi trường lúc resume.
    G4c (11/12): accept_code_from = sha cây code CŨ được phép khác — chỉ khi code_sha256 là trường DUY NHẤT khác và bản cũ đúng bằng
    sha đã khai báo (mọi trường khác: sim, plant, env, ppo, versions, sim_source… vẫn phải khớp). Ghi rõ vào resume_log."""
    f = Path(run_dir) / "fingerprint.json"
    accepted = None
    if f.exists():
        old = json.load(open(f))
        bad = diff_fingerprint(old, fp)
        if accept_code_from and bad == ["code_sha256"] and old.get("code_sha256") == accept_code_from:
            accepted = dict(code_old=old.get("code_sha256"), code_new=fp.get("code_sha256"))
            bad = []
        if bad:
            detail = {k: dict(cu=old.get(k), moi=fp.get(k)) for k in bad if k in ("engine", "n_envs", "seed", "versions", "sim_source")}
            raise RuntimeError(f"Không resume được {run_dir}: khác {bad} {json.dumps(detail, default=str)[:400]}. Tạo run mới.")
        import datetime
        with open(Path(run_dir) / "resume_log.jsonl", "a") as g:
            g.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), git_sha=fp.get("git_sha"),
                                    sim_source_path=fp.get("sim_source_path"), versions=fp.get("versions"),
                                    **({"code_change_accepted": accepted} if accepted else {})), default=str) + "\n")
        return fp
    if resuming:
        raise RuntimeError(f"{run_dir} có checkpoint nhưng không có fingerprint.json (run tạo bởi code cũ). Tạo run mới.")
    json.dump(fp, open(f, "w"), indent=1)
    return fp
