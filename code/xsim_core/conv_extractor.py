"""G6 (14/12 [SAU G5]): bộ trích đặc trưng Conv1D cho lịch sử action — KIẾN TRÚC ĐÃ KHÓA TRƯỚC KHI TRAIN, không tìm kiến trúc.

Quan sát (N_H ≥ 2):  o_t = [ s_t (21 chiều) , a_{t−1}, a_{t−2}, …, a_{t−N_H} (mỗi cái 4 chiều, MỚI NHẤT TRƯỚC) ]   → 21 + 4·N_H chiều.
Chỉ LỆNH MOTOR có lịch sử; s_t chỉ ở thời điểm hiện tại → Conv1D chỉ áp lên phần lịch sử (KHÔNG reshape cả vector thành N_H × D_obs).

Tensor lịch sử: (batch, 4 kênh motor, N_H bước), trục thời gian: chỉ số 0 = a_{t−1} (mới nhất) … N_H−1 = a_{t−N_H}.
Conv1d(in = 4, out = C, kernel = K = 4, stride 1, KHÔNG padding, bias) → (batch, C, N_H − K + 1) → tanh → flatten (kênh trước, thời gian sau)
→ ghép [s_t, flatten] → đầu MLP 64×64 như bản gốc (tanh). Actor và critic mỗi bên MỘT extractor riêng (share_features_extractor = False),
giống MLP gốc (actor và critic không chung trọng số).

Lớp Conv là TRƯỜNG HỢP RÀNG BUỘC của lớp đầu MLP (chia sẻ trọng số theo thời gian, cục bộ K bước) → nếu Conv thắng, nguồn là thiên kiến quy nạp,
không phải năng lực biểu diễn. Số kênh C chọn bằng phép tính tham số (choose_channels), KHÔNG theo kết quả huấn luyện.
"""
from __future__ import annotations

import numpy as np

N_STATE = 21          # s_t: quan sát trừ phần lịch sử action
N_ACT = 4             # 4 motor
KERNEL = 4            # chốt trước
HIDDEN = (64, 64)     # đầu MLP, như MLP gốc (config B)


def hist_slice(n_hist: int, n_state: int = N_STATE) -> slice:
    return slice(n_state, n_state + N_ACT * n_hist)


def conv_out_len(n_hist: int, kernel: int = KERNEL) -> int:
    assert n_hist >= kernel, (n_hist, kernel)
    return n_hist - kernel + 1


def features_dim(n_hist: int, channels: int, kernel: int = KERNEL, n_state: int = N_STATE) -> int:
    return n_state + channels * conv_out_len(n_hist, kernel)


def conv_forward_np(x, W, b, n_hist: int, n_state: int = N_STATE):
    """Bản numpy của extractor (cùng phép tính, float64). x: (..., 21 + 4·N_H) ĐÃ chuẩn hóa → (..., 21 + C·L).
    W: (C, 4, K), b: (C,). Thứ tự flatten: kênh C trước, thời gian L sau (như torch .flatten(1) trên (B, C, L))."""
    x = np.asarray(x, np.float64)
    lead = x.shape[:-1]
    C, A, K = W.shape
    L = conv_out_len(n_hist, K)
    s = x[..., :n_state]
    H = x[..., hist_slice(n_hist, n_state)].reshape(*lead, n_hist, A)            # (..., N_H, 4), hàng 0 = a_{t−1}
    Hf = H.reshape(-1, n_hist, A)
    # cửa sổ trượt: win[n, l, k, i] = H[n, l + k, i] → (n, L, K, 4) rồi đưa về cùng thứ tự (i, k) với W[c, i, k]
    win = np.stack([Hf[:, k:k + L, :] for k in range(K)], axis=2)                 # (n, L, K, 4)
    win = win.transpose(0, 1, 3, 2).reshape(-1, L, A * K)                          # (n, L, 4·K) thứ tự (i, k)
    out = np.tanh(win @ W.reshape(C, A * K).T + b)                                 # (n, L, C)
    out = out.transpose(0, 2, 1).reshape(*lead, C * L)                             # (..., C·L) kênh trước
    return np.concatenate([s, out], axis=-1)


def make_extractor_class():
    """Lớp torch (import muộn: module này dùng được không cần torch — eval chỉ cần numpy). Lớp nằm ở cấp module trong conv_torch để SB3 lưu theo tham chiếu."""
    from .conv_torch import Conv1DHistExtractor
    return Conv1DHistExtractor


def policy_kwargs(n_hist: int, channels: int, kernel: int = KERNEL):
    return dict(net_arch=dict(pi=list(HIDDEN), vf=list(HIDDEN)), features_extractor_class=make_extractor_class(),
                features_extractor_kwargs=dict(n_hist=int(n_hist), channels=int(channels), kernel=int(kernel)), share_features_extractor=False)


def count_params(n_hist: int, channels: int | None = None, kernel: int = KERNEL, n_state: int = N_STATE) -> int:
    """Tổng tham số actor + critic (+ log_std) theo công thức, không cần torch. channels=None → MLP gốc (cả vector vào đầu MLP)."""
    h1, h2 = HIDDEN
    d_in = n_state + N_ACT * n_hist if channels is None else features_dim(n_hist, channels, kernel, n_state)
    head = lambda out: (d_in * h1 + h1) + (h1 * h2 + h2) + (h2 * out + out)
    ext = 0 if channels is None else 2 * (channels * N_ACT * kernel + channels)   # actor + critic mỗi bên một extractor
    return head(N_ACT) + head(1) + N_ACT + ext


def choose_channels(n_hist: int, kernel: int = KERNEL, tol: float = 0.05, c_max: int = 64) -> dict:
    """Quy tắc chốt TRƯỚC khi train: C nhỏ nhất làm |tham số_conv − tham số_MLP| / tham số_MLP nhỏ nhất; phải ≤ tol (±5 %)."""
    ref = count_params(n_hist, None)
    rows = [(abs(count_params(n_hist, c, kernel) - ref) / ref, c) for c in range(1, c_max + 1)]
    rel, c = min(rows)
    return dict(n_hist=n_hist, channels=c, params_conv=count_params(n_hist, c, kernel), params_mlp=ref, rel_diff=rel, ok=bool(rel <= tol))
