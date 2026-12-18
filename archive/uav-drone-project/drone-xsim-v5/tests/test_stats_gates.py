"""Cổng dữ liệu của stats_e4 (duyệt partner 28/11, mục A, C, D). Dữ liệu giả, không cần simulator.

G1 (A) hai actor cùng sim/seed nhưng khác điều kiện TRAIN (nominal 1,00 / act_slow 0,01) → hai dòng riêng, không gộp thành 0,505
G2 (A) hai actor khác policy_sha256 nhưng cùng (method, train_cond, sim, seed) → FAIL
G3 (D) trùng khóa, cùng nội dung → bỏ bản sao; trùng khóa khác kết quả → FAIL, báo hai nguồn
G4 (C) thiếu mốc danh định val ở MỘT actor (các actor khác có) và không có run để bổ sung → FAIL (trước đây: âm thầm bỏ qua)
G5 (C) thiếu cặp danh định–nhiễu ở test_id → FAIL; không có điều kiện nhiễu → NO_DATA (khác FAIL)
G6 (C) E2_top.json cũ trong thư mục out KHÔNG được dùng lại khi dữ liệu không cho tính TOP
G7 (3.3) phép dấu ngẫu nhiên chính xác: 5 khối cùng dấu → p = 0,0625
G8 (28/11 chiều, C) --select-top với bộ sàng lọc THIẾU (chỉ nominal + act_slow) → FAIL; --screen-subset → SUBSET, p3 = False
G9 (28/11 chiều, D) CSV eval rỗng / chỉ "\r\n" không làm hỏng việc đọc
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import stats_e4 as S

MAIN = S.MAIN


def row(src, tgt, cond, grp, i, v, **kw):
    d = dict(source=src, policy_path="", target_sim=tgt, target_engine=MAIN[tgt], cond=cond, group=grp, ep=f"{grp}:{i}", init_seed=i,
             completed=v < 0.95, crash=v >= 0.95, steps=1000 if v < 0.95 else 50, coverage=1.0, time_to_failure=np.nan if v < 0.95 else 0.5,
             rmse_c=v if v < 0.95 else np.nan, max_err=v, rmse_pad=v, rmse_pad05=v)
    d.update(kw); return d


def write(d, name, rows):
    Path(d, name).mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(Path(d, name, "eval_e4.csv"), index=False)


def base_rows(sims=("pyb",), seeds=range(5), conds=("nominal", "act_slow"), groups=("val", "test_id"), n=3):
    R = []
    for s in sims:
        for k in seeds:
            for c in conds:
                for g in groups:
                    for i in range(n):
                        R.append(row(f"{s}/{MAIN[s]}/nominal/s{k}", s, c, g, i, 0.03 + (0.5 if c != "nominal" else 0)))
    return R


def run(evals, out, *extra):
    return S.main(["--evals", evals, "--out", str(out), *extra])


def main():
    T = Path(tempfile.mkdtemp()); ok = {}
    # G1 ---------------------------------------------------------------------------------------------------------------
    a = [row("pyb/PYB/nominal/s0", "pyb", "nominal", "test_id", i, 0.02, completed=True, method="ppo_B", train_cond="nominal", run_id="rA",
             seed=0, policy_sha256="aaa", eval_fp="f") for i in range(3)]
    b = [row("pyb/PYB/act_slow/s0", "pyb", "nominal", "test_id", i, 1.0, method="ppo_B", train_cond="act_slow", run_id="rB",
             seed=0, policy_sha256="bbb", eval_fp="f") for i in range(3)]
    for r in a: r["completed"] = True
    for r in b: r["completed"] = False
    a = [dict(r, completed=1.0) for r in a]; b = [dict(r, completed=0.0, rmse_pad=1.0) for r in b]
    write(T / "g1", "x", a + b)
    D, _, _ = S.load_evals(str(T / "g1" / "*")); P = S.per_seed(D)
    ok["G1_two_rows_not_0.505"] = len(P) == 2 and sorted(P.completion.round(3)) == [0.0, 1.0] and set(P.train_cond) == {"nominal", "act_slow"}
    # G2 ---------------------------------------------------------------------------------------------------------------
    c = [dict(r, policy_sha256="ccc", ep=f"test_id:{i + 10}") for i, r in enumerate(a)]
    write(T / "g2", "x", a + c)
    try:
        S.load_evals(str(T / "g2" / "*")); ok["G2_same_id_two_actors_FAIL"] = False
    except S.DataGateError:
        ok["G2_same_id_two_actors_FAIL"] = True
    # G3 ---------------------------------------------------------------------------------------------------------------
    write(T / "g3a", "x", a); write(T / "g3a", "y", a)
    D, _, n = S.load_evals(str(T / "g3a" / "*"))
    same_ok = len(D) == 3 and n == 3
    bad = [dict(r, rmse_pad=1.0) for r in a]
    write(T / "g3b", "x", a); write(T / "g3b", "y", bad)
    try:
        S.load_evals(str(T / "g3b" / "*")); conflict = False
    except S.DataGateError as e:
        msg = str(e).replace("\\\\", "/").replace("\\", "/")     # Windows: g3b\\x trong repr → g3b/x
        conflict = "KHÁC kết quả" in msg and "g3b/x" in msg and "g3b/y" in msg
    ok["G3_identical_dropped_conflict_FAIL"] = same_ok and conflict
    # G4 ---------------------------------------------------------------------------------------------------------------
    R = base_rows()
    R = [r for r in R if not (r["source"].endswith("s3") and r["cond"] == "nominal" and r["group"] == "val")]
    write(T / "g4", "x", R)
    rc = run(str(T / "g4" / "*"), T / "g4o", "--select-top")
    st = json.load(open(T / "g4o" / "STATS_STATUS.json"))["status"]
    ok["G4_missing_one_actor_baseline_FAIL"] = rc == 2 and "thiếu mốc danh định val" in st.get("FAIL", "")
    # G5 ---------------------------------------------------------------------------------------------------------------
    R = [r for r in base_rows() if not (r["source"].endswith("s2") and r["cond"] == "nominal" and r["group"] == "test_id")]
    write(T / "g5a", "x", R)
    rc_a = run(str(T / "g5a" / "*"), T / "g5ao")
    fail_msg = json.load(open(T / "g5ao" / "STATS_STATUS.json"))["status"].get("FAIL", "")
    write(T / "g5b", "x", base_rows(conds=("nominal",)))
    rc_b = run(str(T / "g5b" / "*"), T / "g5bo", "--select-top")
    st_b = json.load(open(T / "g5bo" / "STATS_STATUS.json"))["status"]
    ok["G5_missing_pairs_FAIL_vs_NO_DATA"] = rc_a == 2 and "thiếu" in fail_msg and rc_b == 0 and st_b["E2"]["ppo_v11|nominal"]["status"] == "NO_DATA"
    # G6 ---------------------------------------------------------------------------------------------------------------
    out = T / "g6o"; out.mkdir()
    json.dump(dict(TOP=["act_slow", "act_none"], status="OK"), open(out / "E2_top.json", "w"))
    write(T / "g6", "x", base_rows(conds=("nominal",)))
    run(str(T / "g6" / "*"), out)          # không --select-top, không có dữ liệu nhiễu
    st = json.load(open(out / "STATS_STATUS.json"))
    e2b = st["status"]["E2b"]["ppo_v11|nominal"]
    ok["G6_stale_top_not_reused"] = e2b["status"] == "NO_DATA" and not (out / "E2_top.json").exists() and (out / "E2_top.prev.json").exists() \
        and "TOP" not in st["summary"]
    # G7 ---------------------------------------------------------------------------------------------------------------
    ok["G7_signflip_floor_5"] = abs(S.signflip_p([1, 2, 3, 4, 5]) - 0.0625) < 1e-12 and S.signflip_p([1, -1, 1, -1]) == 1.0
    # G8 ---------------------------------------------------------------------------------------------------------------
    write(T / "g8", "x", base_rows(conds=("nominal", "act_slow")))
    rc_full = run(str(T / "g8" / "*"), T / "g8o", "--select-top")
    t_full = json.load(open(T / "g8o" / "E2_top.json")) if (T / "g8o" / "E2_top.json").exists() else {}
    rc_sub = run(str(T / "g8" / "*"), T / "g8s", "--select-top", "--screen-subset")
    t_sub = json.load(open(T / "g8s" / "E2_top.json"))
    ok["G8_incomplete_screen_FAIL_or_SUBSET"] = rc_full == 2 and t_full.get("status") == "FAIL" and rc_sub == 0 and t_sub["status"] == "SUBSET" \
        and t_sub["p3"] is False and len(t_sub["missing_screen"]) == 6
    # G9 ---------------------------------------------------------------------------------------------------------------
    write(T / "g9", "x", base_rows()); (T / "g9" / "y").mkdir(); (T / "g9" / "y" / "eval_e4.csv").write_bytes(b"\r\n")
    (T / "g9" / "z").mkdir(); (T / "g9" / "z" / "eval_e4.csv").write_bytes(b"")
    D, fs, _ = S.load_evals(str(T / "g9" / "*"))
    (T / "g9e.csv").write_bytes(b"\r\n")
    ok["G9_empty_csv_safe"] = len(fs) == 3 and len(D) == len(base_rows()) and S.read_csv_safe(T / "g9e.csv") is None
    for k, v in ok.items():
        print(f"{k:40s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE stats_gates: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
