"""Quỹ đạo cho E4 (bản nháp protocol_v1, viết SAU khi xem pilot v2 — xem e4-xe-b/protocol_v1/E4_PROTOCOL_v1.md).

Không sửa xsim_core/reference.py (pilot v2 phải tái lập được). Mọi quỹ đạo trả (p, v, a) như Reference cũ, thêm jerk(t)
để kiểm hình bao. Mỗi tập lấy ngẫu nhiên từ một "split" bằng SeedSequence([SPLIT_CODE, idx]) → các split độc lập,
không thể trùng nhau dù cùng chỉ số.

Họ quỹ đạo:
  sines  : 3 sóng sin mỗi trục, tần số 0,05–f_max Hz, biên độ co lại cho tới khi |lệch|, |v|, |a|, |j| mỗi trục ≤ giới hạn.
  seg7   : chuỗi đoạn "nghỉ → nghỉ" đa thức bậc 7 (v, a, j bằng 0 ở hai đầu → jerk liên tục, khác step bậc 5 của pilot),
           hướng/quãng đường/thời gian ngẫu nhiên, nghỉ 0–1 s giữa các đoạn. Đỉnh: v 2,1875 d/T; a 7,5132 d/T²; j 52,5 d/T³.
  orbit  : elip trong mặt phẳng xy + dao động z, bán trục/tốc độ/chiều quay ngẫu nhiên.
  helix, liss3 : cấu trúc cố định giữ riêng (struct_holdout), trong hình bao và trong miền mà hỗn hợp train phủ được — không dùng train, không gọi OOD.
"""
from __future__ import annotations

import numpy as np

from .reference import CENTER, Reference

SPLIT_CODE = dict(train=0, val=1, test_id=2, ood_mag=3, struct_holdout=4, feas=9,
                  test_p3=5,   # protocol v1.3 [SAU E4]: tập xác nhận P3 (đã dùng một lần 29/11)
                  val_p4=6, test_p4=7,
                  test_p5=8,   # G3b (10/12) [SAU G3]: test xác nhận cơ chế — đã dùng một lần 10/12
                  test_p6=10,  # G4c (11/12) [SAU G4]: test xác nhận train 2M — đã dùng một lần 12/12. (9 = feas.) test_p4: G3, đã dùng 10/12
                  test_p7=11,  # G5 (12/12) [SAU G4c]: test quy luật độ dài lịch sử — đã dùng một lần
                  test_p8=12)  # G6 (14/12) [SAU G5]: test Conv1D vs MLP + phụ lục chéo engine — KHÓA, chưa dùng
BOX = dict(xy=0.7, z=0.3)  # |x|,|y| ≤ 0,7 m; |z − 1| ≤ 0,3 m  (lựa chọn thiết kế)
LIMITS = {  # giới hạn từng trục [xy, z]; mức được chọn bằng phép kiểm khả thi (feasibility_e4.py), không theo kết quả policy
    "L1_pilot": dict(v=(1.26, 0.50), a=(3.16, 1.26), j=(7.94, 3.18), f_max=0.4),   # = hình bao random_sines của pilot (chỉ để đối chiếu)
    "L2": dict(v=(1.5, 0.8), a=(5.0, 2.5), j=(40.0, 20.0), f_max=1.0),
    "L3": dict(v=(2.0, 1.0), a=(7.0, 3.5), j=(80.0, 40.0), f_max=1.2),
}
# Dự phòng chốt trước (protocol v1.1 §2.4): L2 × 0,8 cho MỌI giới hạn v, a, j (tần số giữ nguyên), áp cho cả chiến dịch.
LIMITS["L2x08"] = dict(v=tuple(0.8 * x for x in LIMITS["L2"]["v"]), a=tuple(0.8 * x for x in LIMITS["L2"]["a"]),
                       j=tuple(0.8 * x for x in LIMITS["L2"]["j"]), f_max=LIMITS["L2"]["f_max"])
MIX_TRAIN = (("sines", 0.4), ("seg7", 0.4), ("orbit", 0.2))
C7 = dict(v=2.1875, a=7.513188, j=52.5)


def _rng(split, idx):
    return np.random.default_rng(np.random.SeedSequence([SPLIT_CODE[split], int(idx)]))


def _lim(level, scale=1.0):
    L = LIMITS[level]
    return {k: (np.array([L[k][0], L[k][0], L[k][1]]) * scale if k != "f_max" else L[k] * scale) for k in L}


class RefJ(Reference):
    def __init__(self, name, fn, jfn, meta=None):
        super().__init__(name, fn, meta)
        self._j = jfn

    def jerk(self, t):
        return np.asarray(self._j(float(t)), float)


def sines(rng, level="L2", scale=1.0, name="sines"):
    L = _lim(level, scale)
    f = rng.uniform(0.05, L["f_max"], (3, 3)); w = 2 * np.pi * f
    amp = rng.dirichlet(np.ones(3), 3) * np.array([BOX["xy"], BOX["xy"], BOX["z"]])[:, None]
    for k, p in (("v", 1), ("a", 2), ("j", 3)):  # co biên độ từng trục để chặn trên tổng đỉnh ≤ giới hạn
        peak = (amp * w ** p).sum(1)
        amp = amp * np.minimum(1.0, L[k] / peak)[:, None]
    ph = rng.uniform(0, 2 * np.pi, (3, 3))
    fn = lambda t: (CENTER + (amp * np.sin(w * t + ph)).sum(1), (amp * w * np.cos(w * t + ph)).sum(1), -(amp * w ** 2 * np.sin(w * t + ph)).sum(1))
    jf = lambda t: -(amp * w ** 3 * np.cos(w * t + ph)).sum(1)
    return RefJ(name, fn, jf, dict(family="sines", level=level, scale=scale, f=f.tolist(), amp=amp.tolist()))


def seg7(rng, level="L2", scale=1.0, episode_s=10.0, name="seg7", hot=False):
    """hot=True (chỉ OOD): mỗi đoạn có ít nhất một đỉnh a hoặc j vượt giới hạn train (×1,0–1,5)."""
    L = _lim(level, scale)
    Ltr = _lim(level, 1.0)
    p0 = CENTER + rng.uniform(-1, 1, 3) * np.array([BOX["xy"], BOX["xy"], BOX["z"]]) * 0.5
    segs, t = [], 0.0
    while t < episode_s + 1.0:
        for _ in range(200):
            p1 = CENTER + rng.uniform(-1, 1, 3) * np.array([BOX["xy"], BOX["xy"], BOX["z"]])
            d = p1 - p0; dist = np.linalg.norm(d)
            if 0.1 <= dist <= 1.0:
                break
        ad = np.abs(d)
        T_min = max(np.max(C7["v"] * ad / L["v"]), np.sqrt(np.max(C7["a"] * ad / L["a"])), np.cbrt(np.max(C7["j"] * ad / L["j"])))
        T = T_min * (rng.uniform(1.0, 1.15) if hot else rng.uniform(1.0, 2.5))
        if hot and not (np.any(C7["a"] * ad / T ** 2 > Ltr["a"]) or np.any(C7["j"] * ad / T ** 3 > Ltr["j"])):
            T = T_min  # chưa vượt thì dùng T nhỏ nhất của mức hot
        hold = rng.uniform(0.0, 1.0)
        segs.append((t + hold, T, p0.copy(), d.copy())); t += hold + T; p0 = p1

    def at(tq):
        p, v, a, j = segs[0][2].copy(), np.zeros(3), np.zeros(3), np.zeros(3)
        for ts, T, ps, d in segs:
            if tq < ts:
                return ps, v * 0, a * 0, j * 0
            s = min((tq - ts) / T, 1.0)
            if s < 1.0:
                pos = 35 * s**4 - 84 * s**5 + 70 * s**6 - 20 * s**7
                vel = (140 * s**3 - 420 * s**4 + 420 * s**5 - 140 * s**6) / T
                acc = (420 * s**2 - 1680 * s**3 + 2100 * s**4 - 840 * s**5) / T**2
                jer = (840 * s - 5040 * s**2 + 8400 * s**3 - 4200 * s**4) / T**3
                return ps + d * pos, d * vel, d * acc, d * jer
            p = ps + d
        return p, np.zeros(3), np.zeros(3), np.zeros(3)
    return RefJ(name, lambda tq: at(tq)[:3], lambda tq: at(tq)[3],
                dict(family="seg7", level=level, scale=scale, hot=hot, n_seg=len(segs)))


def orbit(rng, level="L2", scale=1.0, name="orbit"):
    L = _lim(level, scale)
    rx, ry = rng.uniform(0.15, 0.6, 2)
    wmax = min(L["v"][0] / max(rx, ry), np.sqrt(L["a"][0] / max(rx, ry)), np.cbrt(L["j"][0] / max(rx, ry)))
    w = rng.uniform(0.3, 1.0) * wmax * rng.choice([-1, 1])
    az = rng.uniform(0, 0.15); wz = min(rng.uniform(0.2, 1.0) * 2 * np.pi, np.sqrt(L["a"][2] / max(az, 1e-9)), np.cbrt(L["j"][2] / max(az, 1e-9)))
    ph, phz = rng.uniform(0, 2 * np.pi, 2)
    c = CENTER  # tâm elip

    def fn(t):
        q, qz = w * t + ph, wz * t + phz
        return (c + [rx * np.cos(q), ry * np.sin(q), az * np.sin(qz)], [-rx * w * np.sin(q), ry * w * np.cos(q), az * wz * np.cos(qz)],
                [-rx * w * w * np.cos(q), -ry * w * w * np.sin(q), -az * wz * wz * np.sin(qz)])
    jf = lambda t: np.array([rx * w**3 * np.sin(w * t + ph), -ry * w**3 * np.cos(w * t + ph), -az * wz**3 * np.cos(wz * t + phz)])
    return RefJ(name, fn, jf, dict(family="orbit", level=level, rx=rx, ry=ry, w=w, az=az, wz=wz))


def helix(rng, level="L2", frac=0.8, name="helix"):
    """struct_holdout: xoắn ốc lên–xuống liên tục (z và xy cùng chu kỳ), đỉnh ≤ frac × giới hạn train."""
    L = _lim(level, frac)
    r = rng.uniform(0.3, 0.5); w = rng.uniform(0.5, 1.0) * min(L["v"][0] / r, np.sqrt(L["a"][0] / r), np.cbrt(L["j"][0] / r))
    az = 0.25; wz = w / 2
    fn = lambda t: (CENTER + [r * np.cos(w * t), r * np.sin(w * t), az * np.sin(wz * t)], [-r * w * np.sin(w * t), r * w * np.cos(w * t), az * wz * np.cos(wz * t)],
                    [-r * w * w * np.cos(w * t), -r * w * w * np.sin(w * t), -az * wz**2 * np.sin(wz * t)])
    jf = lambda t: np.array([r * w**3 * np.sin(w * t), -r * w**3 * np.cos(w * t), -az * wz**3 * np.cos(wz * t)])
    return RefJ(name, fn, jf, dict(family="helix", r=r, w=w))


def liss3(rng, level="L2", frac=0.8, name="liss3"):
    """struct_holdout: Lissajous 3 trục tỉ lệ tần số 1:2:3, đỉnh ≤ frac × giới hạn train."""
    L = _lim(level, frac)
    A = np.array([0.5, 0.35, 0.2]); k = np.array([1.0, 2.0, 3.0])
    w0 = rng.uniform(0.5, 1.0) * np.min([np.min(L["v"] / (A * k)), np.min(np.sqrt(L["a"] / (A * k**2))), np.min(np.cbrt(L["j"] / (A * k**3)))])
    ph = rng.uniform(0, 2 * np.pi, 3); W = w0 * k
    fn = lambda t: (CENTER + A * np.sin(W * t + ph), A * W * np.cos(W * t + ph), -A * W**2 * np.sin(W * t + ph))
    jf = lambda t: -A * W**3 * np.cos(W * t + ph)
    return RefJ(name, fn, jf, dict(family="liss3", w0=w0))


def sample(split: str, idx: int, level="L2") -> RefJ:
    """Một quỹ đạo của split. train/val/test_id: cùng phân phối MIX_TRAIN (khác seed). ood_mag: seg7/sines ×1,0–1,5 giới hạn.
    struct_holdout: helix / liss3 trong hình bao (bộ cấu trúc giữ riêng, KHÔNG phải OOD — protocol v1.1 §3). feas: như train (chỉ cho phép kiểm khả thi).
    test_p3 (v1.3): như train/test_id, luồng seed riêng (mã 5); dùng một lần cho đánh giá xác nhận P3."""
    rng = _rng(split, idx)
    if split in ("train", "val", "test_id", "feas", "test_p3", "val_p4", "test_p4", "test_p5", "test_p6", "test_p7", "test_p8"):
        fam = rng.choice([m for m, _ in MIX_TRAIN], p=[p for _, p in MIX_TRAIN])
        return dict(sines=sines, seg7=seg7, orbit=orbit)[fam](rng, level, name=f"{split}_{fam}")
    if split == "ood_mag":
        if rng.random() < 0.5:
            return seg7(rng, level, scale=rng.uniform(1.0, 1.5), hot=True, name="oodmag_seg7")
        return sines(rng, level, scale=rng.uniform(1.2, 1.5), name="oodmag_sines")
    if split == "struct_holdout":
        return (helix if rng.random() < 0.5 else liss3)(rng, level)
    raise ValueError(split)


def envelope_j(ref: RefJ, seconds=10.0, dt=0.005) -> dict:
    t = np.arange(0, seconds + 1e-9, dt)
    P, V, A = map(np.array, zip(*[ref(ti) for ti in t])); J = np.array([ref.jerk(ti) for ti in t])
    ax = lambda X: (float(np.abs(X[:, :2]).max()), float(np.abs(X[:, 2]).max()))
    return dict(dev_xy=float(np.abs(P[:, :2] - CENTER[:2]).max()), dev_z=float(np.abs(P[:, 2] - CENTER[2]).max()),
                v=ax(V), a=ax(A), j=ax(J), tw_req=float(np.linalg.norm(A + [0, 0, 9.81], axis=1).max() / 9.81),
                tilt_deg=float(np.degrees(np.arccos(np.clip((A[:, 2] + 9.81) / np.linalg.norm(A + [0, 0, 9.81], axis=1), -1, 1))).max()))


def split_fingerprint(split: str, n: int, level="L2") -> str:
    """Hash nội dung n quỹ đạo của một split (họ + tham số + hình bao) → khóa nội dung tập trước khi dùng (v1.3: test_p3)."""
    import hashlib, json
    h = hashlib.sha256()
    for i in range(n):
        r = sample(split, i, level)
        h.update(json.dumps(dict(name=r.name, meta=r.meta, env=envelope_j(r)), sort_keys=True, default=lambda x: np.round(np.asarray(x, float), 12).tolist()).encode())
    return h.hexdigest()
