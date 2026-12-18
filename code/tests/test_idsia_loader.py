"""Kiểm loader IDSIA v5: split, ghép main ↔ raw, timebase.

python -m tests.test_idsia_loader --idsia <repo main> --raw <thư mục raw dev> [--out kết_quả.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xsim_data import idsia as ID  # noqa: E402


def run(repo, raw_dir, out=None):
    raw = ID.load_raw(raw_dir)
    rows = []
    add = lambda name, value, ok, note="": rows.append(dict(check=name, value=value, ok=bool(ok), note=note))
    add("raw_files", len(raw), len(raw) == 16)
    man_json = Path(raw_dir) / "manifest.json"
    if man_json.exists():
        import hashlib
        ref = {d["name"]: d["sha256"] for d in json.load(open(man_json))}
        bad = [n for n in raw if hashlib.sha256((Path(raw_dir) / f"{n}.csv").read_bytes()).hexdigest() != ref.get(n)]
        add("raw_sha256_khớp_manifest", f"{16 - len(bad)}/16", not bad, ",".join(bad))
    M = ID.build_manifest(repo, raw)
    main = M[~M.index.str.startswith("raw_only:")]
    add("split_counts fit/val/test", main.split.value_counts().to_dict(), main.split.value_counts().to_dict() == {"fit": 9, "val": 3, "test": 3})
    add("val = run4 mỗi họ train", sorted(main.index[main.split == "val"]),
        sorted(main.index[main.split == "val"]) == [f"{f}_20251017_run4" for f in ("chirp", "random", "square")])
    add("test = melon", sorted(main.index[main.split == "test"]), all(i.startswith("melon") for i in main.index[main.split == "test"]))
    add("tên main = tên raw (15 chuyến main, sau sửa)", int((main.index == main.raw_run).sum()), bool((main.index == main.raw_run).all()))
    add("square_run1 → raw square_run1 (v4 ghép nhầm run5)", main.loc["square_20251017_run1", "raw_run"], main.loc["square_20251017_run1", "raw_run"] == "square_20251017_run1")
    add("raw_only = square_run5, split raw_only_fit", list(M.index[M.index.str.startswith("raw_only:")]),
        list(M.index[M.index.str.startswith("raw_only:")]) == ["raw_only:square_20251017_run5"] and M.loc["raw_only:square_20251017_run5", "split"] == "raw_only_fit")
    add("raw_run duy nhất", bool(main.raw_run.is_unique), main.raw_run.is_unique)
    add("motor corr min", float(main.raw_motor_corr.min()), main.raw_motor_corr.min() > 0.99)
    add("motor corr chênh tốt nhì min", float(main.raw_motor_corr_margin.min()), main.raw_motor_corr_margin.min() >= ID.AMBIGUITY_MARGIN)
    add("state corr min", float(main.raw_state_corr.min()), main.raw_state_corr.min() > 0.999)
    add("state rmse max (m)", float(main.raw_state_rmse_m.max()), main.raw_state_rmse_m.max() < 0.03)
    add("rpm_shift (mẫu) min/max", f"{int(main.rpm_shift_samples.min())}/{int(main.rpm_shift_samples.max())}", main.rpm_shift_samples.abs().max() <= 10,
        "ghi lại, không ép bằng 0: là độ dịch IDSIA áp lên RPM so với trạng thái")
    # timebase: lệnh/Vbat lấy theo state_offset, không theo motor_offset
    n = "square_20251017_run1"; csv = [c for c in ID.main_csvs(repo) if c.stem == n][0]
    tr = ID.load_trace(csv, raw)
    r = raw[tr.meta["raw_run"]]; o = tr.meta["raw_state_offset"]
    add("trace: rotor_cmd theo state_offset", o, np.allclose(tr.data["rotor_cmd"], r[ID.CMD].values[o:o + tr.n]))
    add("trace: meta tách state_offset và rpm_shift", dict(state=o, shift=tr.meta["rpm_shift_samples"]), tr.meta["raw_motor_offset"] - o == tr.meta["rpm_shift_samples"])
    add("trace: mask raw_erpm có mặt", float(tr.mask["raw_erpm"].mean()), "raw_erpm" in tr.mask)
    A = ID.raw_actuator(raw, ["square_20251017_run5", "chirp_20251017_run1"])
    add("raw_actuator: split gắn đúng", {k: v.attrs["split"] for k, v in A.items()}, A["square_20251017_run5"].attrs["split"] == "raw_only_fit" and A["chirp_20251017_run1"].attrs["split"] == "fit")
    try:
        ID.split_of("không_tồn_tại"); add("split_of chặn tên lạ", "không raise", False)
    except KeyError:
        add("split_of chặn tên lạ", "KeyError", True)
    R = pd.DataFrame(rows)
    res = dict(passed=int(R.ok.sum()), total=len(R), checks=rows, manifest=M.reset_index().astype(str).to_dict("records"))
    if out:
        json.dump(res, open(out, "w"), ensure_ascii=False, indent=1, default=str)
        M.to_csv(Path(out).with_name("idsia_manifest_v5.csv"))
    return res, R, M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--idsia", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res, R, M = run(a.idsia, a.raw, a.out)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(R[["check", "value", "ok"]].to_string(index=False))
    print(f"\n{res['passed']}/{res['total']} PASS")
    sys.exit(0 if res["passed"] == res["total"] else 1)
