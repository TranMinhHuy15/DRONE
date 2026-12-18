"""Đưa policy qua lại giữa môi trường (blueprint M6): export actor SB3 + thống kê VecNormalize → .npz,
forward bằng numpy. Quên thống kê chuẩn hóa là nguồn "gap giả" phổ biến nên chúng nằm chung một file."""
from __future__ import annotations

import json

import numpy as np


def export_sb3(model, vecnorm, path, meta: dict | None = None):
    import torch.nn as nn
    pol = model.policy
    lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    acts = {type(m).__name__ for m in pol.mlp_extractor.policy_net if not isinstance(m, nn.Linear)}
    assert acts <= {"Tanh"}, f"chỉ hỗ trợ Tanh, gặp {acts}"
    arrs = {}
    for i, l in enumerate(lin + [pol.action_net]):
        arrs[f"W{i}"] = l.weight.detach().cpu().numpy().astype(np.float64)
        arrs[f"b{i}"] = l.bias.detach().cpu().numpy().astype(np.float64)
    rms = vecnorm.obs_rms
    arrs.update(obs_mean=np.asarray(rms.mean, np.float64), obs_var=np.asarray(rms.var, np.float64),
                clip_obs=np.array(vecnorm.clip_obs, np.float64), epsilon=np.array(vecnorm.epsilon, np.float64),
                n_layers=np.array(len(lin) + 1), meta=np.array(json.dumps(meta or {}, ensure_ascii=False)))
    np.savez(path, **arrs)
    return path


class NumpyPolicy:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        n = int(d["n_layers"])
        self.W = [d[f"W{i}"] for i in range(n)]
        self.b = [d[f"b{i}"] for i in range(n)]
        self.mean, self.var = d["obs_mean"], d["obs_var"]
        self.clip, self.eps = float(d["clip_obs"]), float(d["epsilon"])
        self.meta = json.loads(str(d["meta"]))

    def normalize(self, obs):
        return np.clip((np.asarray(obs, np.float64) - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)

    def __call__(self, obs):
        h = self.normalize(obs)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.tanh(h @ W.T + b)
        return np.clip(h @ self.W[-1].T + self.b[-1], -1.0, 1.0)


def parity(model, vecnorm, npz_path, n=2000, seed=0) -> float:
    """max |a_sb3 − a_numpy| trên n obs ngẫu nhiên (đã qua cùng VecNormalize). Yêu cầu G3: < 1e-6."""
    pol = NumpyPolicy(npz_path)
    rng = np.random.default_rng(seed)
    obs = rng.normal(pol.mean, np.sqrt(pol.var) * 2.0, size=(n, len(pol.mean))).astype(np.float32)
    a_sb3, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
    return float(np.abs(a_sb3 - pol(obs)).max())
