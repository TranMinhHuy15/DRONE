"""Kiểm reference_e4 (E4 protocol_v1): tất định, split độc lập, hình bao train ≤ giới hạn, OOD_mag vượt giới hạn, jerk khớp sai phân."""
import sys, numpy as np
from xsim_core.reference_e4 import sample, envelope_j, LIMITS, SPLIT_CODE

def main(n=40, level="L2"):
    ok = {}
    a, b = sample("train", 3, level), sample("train", 3, level)
    ok["deterministic"] = all(np.allclose(a(t)[0], b(t)[0]) for t in (0, 3.3, 9.9))
    sigs = {sp: {tuple(np.round(sample(sp, i, level)(1.234)[0], 9)) for i in range(n)} for sp in ("train", "val", "test_id")}
    ok["splits_disjoint"] = not (sigs["train"] & sigs["val"] or sigs["train"] & sigs["test_id"] or sigs["val"] & sigs["test_id"])
    L = LIMITS[level]; tol = 1.02
    env = [envelope_j(sample("train", i, level)) for i in range(n)]
    ok["train_within_limits"] = all(e["v"][0] <= L["v"][0] * tol and e["a"][0] <= L["a"][0] * tol and e["j"][0] <= L["j"][0] * tol
                                    and e["a"][1] <= L["a"][1] * tol and e["j"][1] <= L["j"][1] * tol and e["dev_xy"] <= 0.7 + 1e-9 and e["dev_z"] <= 0.3 + 1e-9 for e in env)
    om = [envelope_j(sample("ood_mag", i, level)) for i in range(n)]
    ok["ood_mag_exceeds"] = all(e["a"][0] > L["a"][0] or e["j"][0] > L["j"][0] or e["a"][1] > L["a"][1] or e["j"][1] > L["j"][1] for e in om[:20])  # bộ đánh giá i = 0–19: tất cả phải vượt
    os_ = [envelope_j(sample("struct_holdout", i, level)) for i in range(n)]
    ok["struct_within"] = all(e["a"][0] <= L["a"][0] and e["j"][0] <= L["j"][0] for e in os_)
    r = sample("train", 7, level); t = np.arange(0, 10, 1e-3); A = np.array([r(x)[2] for x in t]); J = np.array([r.jerk(x) for x in t])
    ok["jerk_consistent"] = float(np.abs(np.gradient(A, t, axis=0)[5:-5] - J[5:-5]).max()) < 0.02 * max(1.0, np.abs(J).max())
    for k, v in ok.items():
        print(f"{k:22s} {'PASS' if v else 'FAIL'}")
    good = all(ok.values()); print(f"GATE reference_e4: {'PASS' if good else 'FAIL'} {sum(ok.values())}/{len(ok)}"); return good

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
