"""Đưa policy qua lại giữa môi trường (blueprint M6): export actor SB3 + thống kê VecNormalize → .npz,
forward bằng numpy. Quên thống kê chuẩn hóa là nguồn "gap giả" phổ biến nên chúng nằm chung một file."""
from __future__ import annotations

import json

import numpy as np


def export_sb3(model, vecnorm, path, meta: dict | None = None):
    import torch.nn as nn
    pol = model.policy
    conv = _conv_extractor(pol)   # G6: actor có extractor Conv1D → lưu thêm conv_W/conv_b (MLP gốc: None, file export không đổi)
    lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    acts = {type(m).__name__ for m in pol.mlp_extractor.policy_net if not isinstance(m, nn.Linear)}
    assert acts <= {"Tanh"}, f"chỉ hỗ trợ Tanh, gặp {acts}"
    arrs = {}
    for i, l in enumerate(lin + [pol.action_net]):
        arrs[f"W{i}"] = l.weight.detach().cpu().numpy().astype(np.float64)
        arrs[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float64)
    if conv is not None:
        arrs.update(conv_W=conv.conv.weight.detach().cpu().numpy().astype(np.float64), conv_b=conv.conv.bias.detach().cpu().numpy().astype(np.float64),
                    conv_n_hist=np.array(conv.n_hist), conv_n_state=np.array(conv.n_state))
    rms = vecnorm.obs_rms
    arrs.update(obs_mean=np.asarray(rms.mean, np.float64), obs_var=np.asarray(rms.var, np.float64),
                clip_obs=np.array(vecnorm.clip_obs, np.float64), epsilon=np.array(vecnorm.epsilon, np.float64),
                n_layers=np.array(len(lin) + 1), meta=np.array(json.dumps(meta or {}, ensure_ascii=False)))
    np.savez(path, **arrs)
    return path


def _conv_extractor(pol):
    """Extractor Conv1D CỦA ACTOR (G6) hoặc None. share_features_extractor=False → pi_features_extractor; chung → features_extractor."""
    ex = getattr(pol, "pi_features_extractor", None) or getattr(pol, "features_extractor", None)
    return ex if ex is not None and hasattr(ex, "conv") else None


class NumpyPolicy:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        n = int(d["n_layers"])
        self.conv = (d["conv_W"], d["conv_b"], int(d["conv_n_hist"]), int(d["conv_n_state"])) if "conv_W" in d.files else None
        self.W = [d[f"W{i}"] for i in range(n)]
        self.b = [d[f"b{i}"] for i in range(n)]
        self.mean, self.var = d["obs_mean"], d["obs_var"]
        self.clip, self.eps = float(d["clip_obs"]), float(d["epsilon"])
        self.meta = json.loads(str(d["meta"]))

    def normalize(self, obs):
        return np.clip((np.asarray(obs, np.float64) - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)

    def __call__(self, obs):
        h = self.normalize(obs)
        if self.conv is not None:   # G6: [s_t, tanh(Conv1d(lịch sử))] → đầu MLP; MLP gốc đi nhánh dưới, không đổi
            from .conv_extractor import conv_forward_np
            W, b, nh, ns = self.conv
            h = conv_forward_np(h, W, b, nh, ns)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.tanh(h @ W.T + b)
        return np.clip(h @ self.W[-1].T + self.b[-1], -1.0, 1.0)


# Ngưỡng parity SB3 (float32) ↔ numpy (float64). Ban đầu 1e-6 (quan sát 25 chiều). G1 [SAU G1, 08/12]: với N_H = 16 (89 chiều)
# sai số làm tròn float32 tích lũy qua 89·64 + 64·64 phép nhân-cộng đo được 0,9–1,4e-6 → 1e-6 gãy dù export đúng.
# Nới thành 1e-5: action ∈ [−1, 1] nên vẫn nhỏ hơn mọi khác biệt có nghĩa ~5 bậc; ngưỡng áp dụng chung cho train và select.
PARITY_TOL = 1e-5


def parity(model, vecnorm, npz_path, n=2000, seed=0) -> float:
    """max |a_sb3 − a_numpy| trên n obs ngẫu nhiên (đã qua cùng VecNormalize). Yêu cầu: < PARITY_TOL."""
    pol = NumpyPolicy(npz_path)
    rng = np.random.default_rng(seed)
    obs = rng.normal(pol.mean, np.sqrt(pol.var) * 2.0, size=(n, len(pol.mean))).astype(np.float32)
    a_sb3, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
    return float(np.abs(a_sb3 - pol(obs)).max())
