"""Kiểm hàm SEL và quy tắc số bước (protocol v1.1 §5.2–5.3), không cần SB3."""
import sys
from experiments.select_ckpt import SEL, probe_rule

def C(step, comp, r): return dict(step=step, comp=comp, rmse_pad=r)

def main():
    ok = {}
    # ưu tiên completion trước RMSE
    ok["completion_first"] = SEL([C(200, 1.0, 0.05), C(400, 29/30, 0.01)])["step"] == 200
    # dung sai 2 % so với min TOÀN nhóm, chọn muộn nhất (không so từng cặp)
    ok["tie_vs_group_min"] = SEL([C(200, 1, 0.0100), C(400, 1, 0.0102), C(600, 1, 0.0103)])["step"] == 400
    ok["latest_in_tie"] = SEL([C(200, 1, 0.0101), C(400, 1, 0.0100), C(600, 1, 0.0101)])["step"] == 600
    # completion bằng 0 ở mọi nơi → quy tắc số bước phải STOP (lỗi của v1)
    ok["probe_stop_when_not_learned"] = probe_rule([C(s * 200_000, 0.0, 1.0) for s in range(1, 11)])["decision"] == "STOP"
    ok["probe_1M"] = probe_rule([C(200_000, 0.9, 0.2), C(1_000_000, 1.0, 0.0105), C(2_000_000, 1.0, 0.0100)])["decision"] == "N=1M"
    ok["probe_2M_rmse"] = probe_rule([C(1_000_000, 1.0, 0.020), C(2_000_000, 1.0, 0.010)])["decision"] == "N=2M"
    ok["probe_2M_comp"] = probe_rule([C(1_000_000, 0.9, 0.010), C(2_000_000, 1.0, 0.012)])["decision"] == "N=2M"
    ok["empty"] = SEL([]) is None
    for k, v in ok.items(): print(f"{k:30s} {'PASS' if v else 'FAIL'}")
    g = all(ok.values()); print(f"GATE select_ckpt: {'PASS' if g else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return g

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
