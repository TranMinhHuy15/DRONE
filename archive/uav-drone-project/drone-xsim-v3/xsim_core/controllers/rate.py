"""Rate controller dùng chung cho action CTBR (A2), blueprint M2(b).

τ = J_calib · K_ω ⊙ (ω_cmd − ω_B)  (P thuần; plant là bộ tích phân nên không có sai số tĩnh khi không nhiễu),
rồi mixer force_torque2rotor_vel theo plant/calib.

Vì sao không dùng nhánh body-rate của Mellinger firmware: với simulator motor tức thời (pybullet, MuJoCo),
gain firmware (kw = 20000 PWM, kd_omega = 200 ở 500 Hz) tạo chu kỳ giới hạn bang-bang (đo: lệnh 2 rad/s
→ ω dao động 0,24–0,88 rad/s). Gain firmware được chỉnh cho drone có trễ rotor.

Chọn gain một lần trên mô hình tham chiếu cf2x_L250 (trễ rotor τ ≈ 0,136 s): vòng hở ≈ K/(s(τs+1)) cho
ζ = 1/(2√(Kτ)); K = 8 → ζ ≈ 0,48 trên Crazyflow, hằng số thời gian 1/K = 0,125 s trên plant không trễ.
Giữ nguyên cho mọi simulator (chủ ý, phải báo cáo).

Mixer dùng dấu yaw của khung đang bay. P0 cho thấy nếu dùng dấu chuẩn trên MuJoCo conv (ảnh gương), vòng
yaw 500 Hz thành hồi tiếp dương: mj/ctbr không học được (ep_len ≈ 77) và Mellinger bám tròn lệch 2 m.
"""
from __future__ import annotations

import numpy as np

from ..params import DroneParams
from .mellinger import force_torque2rotor_vel

K_OMEGA = np.array([8.0, 8.0, 4.0])
MIXING = np.array([[-1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]])


class RateP:
    def __init__(self, calib: DroneParams, k_omega=K_OMEGA, yaw_sign: float | None = None):
        """yaw_sign: chiều quay motor của KHUNG đang bay (cấu hình phần cứng mà firmware luôn biết), lấy từ plant
        đích. Khác với calib (khối lượng, đường cong lực đẩy) có thể là của simulator nguồn (src-calib)."""
        self.J = np.asarray(calib.J, float)
        self.k = np.asarray(k_omega, float)
        self.mix = dict(thrust_min=0.0, thrust_max=float(calib.thrust_max), L=float(calib.L_xy),
                        rpm2thrust=np.asarray(calib.rpm2thrust, float), thrust2torque=float(calib.thrust2torque),
                        mixing_matrix=MIXING * np.array([[1.0], [1.0], [calib.yaw_sign if yaw_sign is None else yaw_sign]]))

    def reset(self):
        pass

    def rate_to_rpm(self, s, rate_cmd):
        """rate_cmd = [wx wy wz T(N)]."""
        rate_cmd = np.asarray(rate_cmd, float)
        tau = self.J @ (self.k * (rate_cmd[:3] - s.omega_b))
        return force_torque2rotor_vel(np.array([rate_cmd[3]]), tau, **self.mix)
