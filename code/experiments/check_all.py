"""Kiểm tổng từ I0 tới env tracking: chạy lại MỌI cổng trên code hiện tại, ghi một bảng duy nhất.

Nhóm (theo thứ tự pipeline):
  D  dữ liệu    : D1 loader IDSIA (split, ghép main↔raw), D2 cổng G2, D3 actuator (lệnh → RPM tái hiện KB, clip) — cần dữ liệu
  R  hồi quy    : R1 test_step1, R2 test_feedback, R3 test_trace (mỗi sim)
  G1 adapter    : tests.g1 (mỗi sim; --partial-ok vì mỗi máy chỉ có một phần sim — phủ đủ khi gộp sandbox + Colab)
  I0 plant      : I0a K1–K7 × drag tắt/bật, I0b cài lỗi vào plant
  RP replay     : RP1 unit test bộ replay (toán tử, mask NaN, phạm vi split); lượt replay đầy đủ KHÔNG chạy lại ở đây (48 phút),
                  kết quả đã có ghi ở replay-xe-b/v2 và drag-xe-b/v1
  T  tracking   : T0a tiện ích train (Monitor/resume/checkpoint), T0b đường đánh giá (metric rơi, phủ đủ tổ hợp),
                  T1 test_track_env, T2 track_baseline (Mellinger cf21B, cmd100 + direct500_lag không rơi)
Mỗi kiểm chạy bằng subprocess riêng, ghi log và exit code. Kiểm thiếu dữ liệu/simulator → "không chạy" (ghi lý do), không tính đạt.
Cổng của lượt = mọi kiểm được yêu cầu cho phạm vi này đều chạy và đạt.
python -m experiments.check_all --sims pyb --out <thư mục> [--idsia <repo> --raw <dir> --nanobench <repo> --traces <dir> --kb-summary <json>]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


def run(name, args, out_dir, timeout=7200):
    t0 = time.time()
    p = subprocess.run([sys.executable, "-X", "utf8", "-m"] + args, cwd=PKG, capture_output=True, text=True, timeout=timeout)
    log = p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr else "")
    (out_dir / f"log_{name}.txt").write_text(log, encoding="utf-8")
    tail = [l for l in p.stdout.splitlines() if l.strip() and not any(w in l for w in ("pybullet build", "WARN", "logger.warn", "Failed to import"))][-1:]
    return dict(name=name, cmd=" ".join(args), exit=p.returncode, ok=p.returncode == 0, seconds=round(time.time() - t0, 1), last_line=tail[0][:200] if tail else "")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", default="pyb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--idsia"); ap.add_argument("--raw"); ap.add_argument("--nanobench"); ap.add_argument("--traces"); ap.add_argument("--kb-summary")
    a = ap.parse_args(argv)
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    sims = [s for s in a.sims.split(",") if s]
    plan = []  # (nhóm, tên, args, điều kiện thiếu)
    miss = lambda *xs: [x for x, v in xs if not v]
    plan.append(("D", "D1_idsia_loader", ["tests.test_idsia_loader", "--idsia", str(a.idsia), "--raw", str(a.raw), "--out", str(OUT / "D1.json")], miss(("--idsia", a.idsia), ("--raw", a.raw))))
    plan.append(("D", "D2_g2", ["tests.g2", "--nanobench", str(a.nanobench), "--idsia", str(a.idsia), "--idsia-raw", str(a.raw), "--out", str(OUT / "D2_g2.json")]
                 + (["--traces", str(OUT / "D2_traces")] if a.traces else []), miss(("--nanobench", a.nanobench), ("--idsia", a.idsia), ("--raw", a.raw))))
    plan.append(("D", "D3_actuator", ["tests.test_actuator", "--raw", str(a.raw), "--kb-summary", str(a.kb_summary), "--out", str(OUT / "D3.json")],
                 miss(("--raw", a.raw), ("--kb-summary", a.kb_summary))))
    plan.append(("R", "R1_step1", ["tests.test_step1", str(OUT / "R1.json")], []))
    plan.append(("R", "R2_feedback", ["tests.test_feedback", str(OUT / "R2.json")], []))
    for s in sims:
        plan.append(("R", f"R3_trace_{s}", ["tests.test_trace", "--sim", s], []))
    plan.append(("G1", "G1_adapter", ["tests.g1", "--sims", *sims, "--partial-ok", "--out", str(OUT / "G1.json")], []))
    S = ",".join(sims)
    plan.append(("I0", "I0a_plant_K1_K7_drag_both", ["tests.test_i0_vehicle", "--sims", S, "--drag", "both", "--out", str(OUT / "I0a.json")], []))
    plan.append(("I0", "I0b_mutation", ["tests.test_i0_mutation", "--sims", S, "--out", str(OUT / "I0b.json")], []))
    plan.append(("RP", "RP1_replay_unit", ["tests.test_replay_fingerprint"] + ([str(a.traces)] if a.traces else []), []))
    plan.append(("T", "T0a_train_utils", ["tests.test_train_utils"], []))
    plan.append(("T", "T0b_eval_track", ["tests.test_eval_track"], []))
    plan.append(("T", "T1_track_env", ["tests.test_track_env", "--sims", S, "--out", str(OUT / "T1.json")], []))
    plan.append(("T", "T2_track_baseline", ["experiments.track_baseline", "--sims", S, "--drag", "both", "--out", str(OUT / "T2_baseline")], []))
    rows = []
    for grp, name, args, missing in plan:
        if missing:
            rows.append(dict(group=grp, name=name, ok=None, exit=None, seconds=0, last_line=f"không chạy: thiếu {', '.join(missing)}"))
        else:
            r = run(name, args, OUT); r["group"] = grp; rows.append(r)
        r = rows[-1]
        print(f"[{grp:2s}] {name:28s} {'PASS' if r['ok'] else ('KHÔNG CHẠY' if r['ok'] is None else 'FAIL')}  {r['seconds']:>6} s  {r['last_line']}", flush=True)
    ran = [r for r in rows if r["ok"] is not None]
    summary = dict(meta=dict(label=a.label, sims=sims, python=sys.version.split()[0], platform=platform.platform(), time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                             code_files=len(list(PKG.rglob("*.py")))),
                   rows=rows, n_ran=len(ran), n_pass=sum(r["ok"] for r in ran), n_not_run=len(rows) - len(ran),
                   all_ran_ok=bool(ran) and all(r["ok"] for r in ran))
    json.dump(summary, open(OUT / "check_all_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    md = ["| Nhóm | Kiểm | Kết quả | Thời gian | Dòng cuối |", "|---|---|---|---|---|"]
    md += [f"| {r['group']} | {r['name']} | {'PASS' if r['ok'] else ('không chạy' if r['ok'] is None else '**FAIL**')} | {r['seconds']} s | {r['last_line'].replace('|', '/')} |" for r in rows]
    (OUT / "check_all_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"CHECK ALL ({a.label or S}): {summary['n_pass']}/{summary['n_ran']} đạt, {summary['n_not_run']} không chạy")
    return summary


if __name__ == "__main__":
    s = main()
    sys.exit(0 if s["all_ran_ok"] else 1)
