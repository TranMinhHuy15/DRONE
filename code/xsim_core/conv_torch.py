"""G6: lớp torch của extractor Conv1D ở CẤP MODULE (SB3 lưu theo tham chiếu xsim_core.conv_torch.Conv1DHistExtractor → nạp lại không phụ thuộc
phiên bản Python). Mô tả kiến trúc, quy ước kênh/thời gian: xsim_core/conv_extractor.py. Phần numpy (eval) không import file này."""
from __future__ import annotations

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .conv_extractor import KERNEL, N_ACT, N_STATE, features_dim, hist_slice


class Conv1DHistExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, n_hist: int = 16, channels: int = 5, kernel: int = KERNEL, n_state: int = N_STATE):
        d = int(observation_space.shape[0])
        assert d == n_state + N_ACT * n_hist, f"obs {d} ≠ {n_state} + 4·{n_hist}"
        super().__init__(observation_space, features_dim=features_dim(n_hist, channels, kernel, n_state))
        self.n_hist, self.channels, self.kernel, self.n_state = int(n_hist), int(channels), int(kernel), int(n_state)
        self.conv = nn.Conv1d(N_ACT, self.channels, self.kernel, stride=1, padding=0, bias=True)
        self.act = nn.Tanh()

    def forward(self, obs):
        s = obs[:, :self.n_state]
        H = obs[:, hist_slice(self.n_hist, self.n_state)].reshape(obs.shape[0], self.n_hist, N_ACT)   # (B, N_H, 4), hàng 0 = a_{t−1}
        z = self.act(self.conv(H.transpose(1, 2)))                                                    # (B, C, N_H) → (B, C, L)
        return torch.cat([s, z.flatten(1)], dim=1)
