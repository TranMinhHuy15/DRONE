"""Kiểm phần tiện ích train pilot không cần SB3 (review 26/11):
U1 Monitor: mỗi đoạn một thư mục, file có header; đọc lại đúng thứ tự (đoạn → t) dù t đếm lại sau resume.
U2 checkpoint: chỉ nhận cặp ckpt + vecnorm đầy đủ; ckpt lẻ (thiếu vecnorm) hoặc rỗng bị bỏ; ghi nguyên tử không để tệp tạm mang tên chính thức.
python -m tests.test_train_utils
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from experiments.train_track_pilot import complete_ckpts, monitor_rewards, save_ckpt


def u1():
    d = Path(tempfile.mkdtemp())
    hdr = '#{"t_start": 0, "env_id": "x"}\nr,l,t\n'
    (d / "monitor" / "seg000").mkdir(parents=True); (d / "monitor" / "seg001").mkdir(parents=True)
    (d / "monitor" / "seg000" / "env0.monitor.csv").write_text(hdr + "1.0,1000,10.0\n2.0,1000,20.0\n")
    (d / "monitor" / "seg000" / "env1.monitor.csv").write_text(hdr + "1.5,1000,15.0\n")
    (d / "monitor" / "seg001" / "env0.monitor.csv").write_text(hdr + "9.0,1000,5.0\n")   # t đếm lại: 5 < 20 nhưng là episode SAU
    (d / "monitor" / "seg001" / "env1.monitor.csv").write_text("")                        # file rỗng (vừa tạo) bị bỏ qua
    D = monitor_rewards(d)
    order = D.r.tolist()
    ok = order == [1.0, 1.5, 2.0, 9.0] and D.segment.tolist() == [0, 0, 0, 1]
    return dict(ok=ok, order=order)


class FakeModel:
    def __init__(self, fail=False): self.fail = fail
    def save(self, p):
        if self.fail: raise IOError("ngắt giữa chừng")
        Path(p).write_bytes(b"zip")


class FakeVec:
    def save(self, p): Path(p).write_bytes(b"pkl")


def u2():
    d = Path(tempfile.mkdtemp())
    save_ckpt(FakeModel(), FakeVec(), d, 100)
    save_ckpt(FakeModel(), FakeVec(), d, 200)
    (d / "ckpt_300.zip").write_bytes(b"zip")              # thiếu vecnorm_300 → không hoàn chỉnh
    (d / "ckpt_400.zip").write_bytes(b""); (d / "vecnorm_400.pkl").write_bytes(b"pkl")  # zip rỗng
    try:
        save_ckpt(FakeModel(fail=True), FakeVec(), d, 500)  # ngắt khi ghi model
    except IOError:
        pass
    c = [n for n, _ in complete_ckpts(d)]
    no_official_partial = not (d / "ckpt_500.zip").exists() and not (d / "vecnorm_500.pkl").exists()
    return dict(ok=c == [100, 200] and no_official_partial, complete=c, no_official_partial=no_official_partial)


def main():
    out = dict(U1_monitor=u1(), U2_ckpt=u2())
    for k, v in out.items():
        print(k, "PASS" if v["ok"] else "FAIL", {a: b for a, b in v.items() if a != "ok"})
    return all(v["ok"] for v in out.values())


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
