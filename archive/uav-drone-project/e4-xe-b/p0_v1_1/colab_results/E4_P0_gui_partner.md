# E4 · P0 — kết quả và đề xuất (gửi partner duyệt)

Ngày 27/11. Protocol đang dùng: v1.1 (`D:\uav-drone-project\e4-xe-b\protocol_v1_1\`).
Kết quả: `D:\uav-drone-project\e4-xe-b\p0_v1_1\colab_results\`, gồm zip, notebook đã chạy và `E4_P0_ket_qua_v1_1.md`.

## 1. P0 đã chạy gì, kết quả ra sao

| Phần | Nội dung | Kết quả |
|---|---|---|
| T | Test bộ sinh quỹ đạo, hàm chọn checkpoint, 6 điều kiện cơ chế × 5 engine (I0 K1–K7 + cổng bắt lỗi: dựng plant A, kiểm như B phải FAIL) | **Đạt**: 6/6, 8/8, 42/42 |
| F | Khả thi quỹ đạo bằng Mellinger cmd100 trên cả 3 sim, mức L2 và L2×0,8 | **L2 đạt trên cả 3 sim** → mức chung L2. Số liệu pyb trùng sandbox |
| S | Smoke train SB3 + chọn checkpoint trên 3 sim | **Đạt** |
| PROBE | cf, seed 100, 2M bước; validation 10 checkpoint; quy tắc số bước §5.3 | **STOP**: checkpoint tốt nhất (200k) có completion val 0,933 < 0,95 |

Theo protocol, STOP nghĩa là **không chạy chiến dịch 15 policy**.

## 2. Vì sao STOP: policy càng train càng tệ

| Bước | Completion val | RMSE_pad | sines | seg7 | orbit |
|---|---|---|---|---|---|
| 200k | 0,933 | 17,8 cm | 0,83 | 1,00 | 1,0 |
| 1M | 0,633 | 35,2 cm | 0,25 | 0,92 | 0,8 |
| 2M | 0,533 | 45,6 cm | 0,00 | 0,92 | 0,8 |

Log PPO (`progress.csv`) của run thăm dò:

| Bước | std action | approx_kl | clip_fraction | Tỉ lệ rơi lúc train |
|---|---|---|---|---|
| 200–400k | 0,36 | 0,03 | 0,26 | 13 % |
| 1,0–1,2M | 0,064 | 0,35 | 0,65 | 35 % |
| 1,8–2,0M | 0,042 | 0,65–1,12 | 0,73 | 41 % |

**Nhận định:**
1. **Cập nhật PPO quá mạnh.** Đây là bằng chứng mạnh nhất.
   - KL mỗi lần cập nhật cao gấp khoảng 50 lần mức thường gặp (0,01–0,02).
   - Hơn 70 % mẫu bị clip; std co về 0,04.
   - Tỉ lệ rơi tăng **ngay trên phân phối train**, nên không phải do val khác train.
   - Cấu hình hiện tại: 4 env × 256 bước = 1 024 mẫu mỗi lần cập nhật, batch 64, 10 epoch (160 bước gradient), lr cố định 3e-4, không giới hạn KL.
2. **Pilot v2 cũng có cùng dấu hiệu ở cả 3 sim** (std 0,50 → 0,05; KL tới 0,07–0,14). Phân phối pilot hẹp nên chỉ run pyb lộ suy giảm. → Đây là vấn đề của cấu hình PPO, không riêng E4.
3. **Họ sines là phần khó nhất của L2.** Mellinger vẫn hoàn tất 100 % nhưng sai số lớn nhất p95 tới 0,41 m (orbit 0,13; seg7 0,17). Ảnh hưởng của họ này lên việc học **chưa tách được** khỏi điểm 1.
4. **Tốc độ đo thật:** 424 bước/s cho cf, chậm hơn mức giả định 548 → cần cập nhật ngân sách.

## 3. Đề xuất v1.2 `[SAU P0]` — cần partner duyệt

**Giữ nguyên:** mức quỹ đạo L2, hỗn hợp họ quỹ đạo, ngưỡng 0,95, hàm chọn checkpoint, quy tắc số bước. Lý do: đổi những thứ này sau khi đã thấy kết quả val là chỉnh theo kết quả.

**Chỉ sửa chế độ cập nhật PPO.** Chạy lại run thăm dò với 2 cấu hình **song song** (Colab có 2 CPU → khoảng 1,5 giờ), cùng seed 100:

| Cấu hình | Thay đổi so với hiện tại |
|---|---|
| **A** | `target_kl = 0,02` (dừng sớm epoch khi KL vượt ngưỡng) + learning rate giảm tuyến tính 3e-4 → 0 |
| **B** | Như A, thêm rollout lớn hơn: 1 024 bước/env (4 096 mẫu mỗi lần cập nhật), batch 256 |

**Quy tắc chọn (chốt trước khi chạy):**
- Cấu hình nào đạt quy tắc §5.3 thì dùng cấu hình đó cho toàn bộ E4.
- Cả hai cùng đạt → chọn **A** (ít thay đổi hơn).
- Cả hai đều STOP → dừng, xem lại thiết kế quỹ đạo (trọng tâm: họ sines). Không thử thêm cấu hình PPO khác.
- Run thăm dò vẫn không được báo cáo như kết quả.

**Đồng thời:** cập nhật ngân sách theo 424 bước/s; ghi chú pilot v2 cũng có dấu hiệu PPO cập nhật quá mạnh (giới hạn của kết quả phát triển).

## 4. Câu hỏi cho partner
1. Đồng ý chỉ sửa PPO, giữ nguyên L2 và các quy tắc?
2. Đồng ý chạy song song A/B với quy tắc chọn ở trên, hay muốn chỉ một cấu hình?
3. Có muốn thêm điều kiện nào khác trước khi chạy lại run thăm dò không?
