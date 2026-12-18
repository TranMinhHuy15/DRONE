# E4 · P0b — kết quả và đề nghị duyệt trước P1 (gửi partner)

Ngày 27/11. Protocol: v1.2 (`D:\uav-drone-project\e4-xe-b\protocol_v1_2\E4_PROTOCOL_v1_2.md`).
Kết quả đầy đủ: `D:\uav-drone-project\e4-xe-b\p0b_v1_2b\colab_results\`
- `ket_qua_e4_p0b.zip`
- `e4_p0b_v1_2b_executed.ipynb`
- `E4_P0b_ket_qua.md`: bảng chi tiết

Nhờ partner **check all** các mục dưới đây trước khi chạy P1 (15 policy, khoảng 15 giờ Colab).

## 1. Đã làm theo yêu cầu review 27/11

| Yêu cầu | Đã làm | Bằng chứng |
|---|---|---|
| Lịch LR theo bước toàn cục, horizon 2M, chung cho thăm dò và E4; resume đúng lịch; LR không âm | `LinearGlobalLR` trong `train_track_e4.py` | K/P2: sai số LR 1e-16 qua một lần resume; LR giảm dần |
| Fingerprint ghi mô tả lịch bằng dữ liệu | `ppo_config()` | K/P2: fingerprint không đổi giữa 2 tiến trình; `schedule_is_data` = true |
| A/B chạy mới, thư mục riêng, seed 100 | `e4_outputs/P0b/PROBE_A`, `PROBE_B` | — |
| Kiểm nhỏ trước run dài | `tests/test_ppo_v12.py` | K: 4/4 PASS |
| Chạy A trước, B chỉ khi A STOP | notebook | A STOP → B tự chạy |

**Sự cố trong quá trình chạy (ghi để minh bạch):**
1. Lần đầu K báo P2 FAIL do **test so sai dòng log**: SB3 ghi log trước khi train, nên LR của lần cập nhật sau rollout kết thúc ở t nằm ở dòng có bước = t + 512. Bằng chứng: trong log P0, dòng 1 024 có cột `train/*` trống. Đã sửa test. Theo cách so cũ, sai số đúng bằng 1,875e-5 như đã dự đoán.
2. Một lần FAIL do thư mục test cũ còn sót, bị cổng fingerprint chặn. Đây là cổng làm đúng việc của nó. Notebook bản 2 tự xóa thư mục test và kiểm sha của bundle.
3. **Code thực chạy:** cell giải nén chạy trước khi bundle được tải lại, nên run A/B dùng bundle 8fe40f89. Đã kiểm: code_sha256 của run (32ba4b4c…) bằng đúng bundle c47cd7f3 trừ 4 dòng tự xóa thư mục trong `tests/test_ppo_v12.py`. Code train, env, select giống hệt.

## 2. Quyết định theo quy tắc chốt trước

| | Kết quả | Quy tắc §5.3 |
|---|---|---|
| A (target_kl 0,02 + LR toàn cục) | val tốt nhất 28/30 (ở 1M) | **STOP** |
| B (A + rollout 1 024×4, batch 256) | checkpoint 600k: 30/30, RMSE_pad 3,1 cm; S1 = S2 | **N = 1M** |
| → | **E4 dùng cấu hình B, N = 1M** (LR theo lịch horizon 2M, dừng ở 1M với LR 1,5e-4) | |

## 3. Đánh giá trung thực: đạt quy tắc, nhưng mới ổn định một phần

**Cập nhật PPO đã ổn định:**

| | v1.1 (P0) | A | B |
|---|---|---|---|
| approx_kl | 0,02 → 0,65–1,1 | 0,016–0,021 | 0,005–0,012 |
| clip_fraction | 0,16 → 0,73 | 0,15–0,16 | 0,10–0,13 |
| tỉ lệ rơi lúc train | 13 % → 41 % | 15 % → 30 % (tăng lại sau 1,4M) | 2–9 % |
| bước/s (cf) | 424 | 518 | 592 |

**Hiệu năng theo thời gian chưa ổn định hẳn** (val B; sines 12 tập, seg7 13, orbit 5):

| Bước | 400k | 600k | 800k–1,2M | 1,4M | 1,8–2M |
|---|---|---|---|---|---|
| Hoàn tất | 30/30 | 30/30 | 28/30 | 29/30 | 25/30 |
| sines | 12/12 | 12/12 | 10–11/12 | 11/12 | 7/12 |
| RMSE trên tập hoàn tất | 6,0 cm | 3,1 | 1,8–2,1 | 1,7 | 1,2 |

- seg7 đạt 100 % ở mọi checkpoint của cả A và B.
- Sau 600k, policy chính xác hơn trên tập bay hết nhưng rơi nhiều hơn ở sines; có vẻ là đánh đổi giữa chính xác và bền. Nguyên nhân **chưa xác định**.
- A: KL ổn mà val vẫn dao động 0,57–0,93 → bất ổn KL không phải nguyên nhân duy nhất (đúng như partner lưu ý).

**Giới hạn bằng chứng:**
- 1 seed; 30 tập val (1 tập = 3,3 điểm %); 30/30 so với 28/30 có thể là nhiễu.
- Chọn tốt nhất trong 10 checkpoint làm số validation lạc quan. test_id ở E1 mới là ước lượng không chệch.
- Một số trong 5 seed E4 có thể không đạt 29/30. Protocol đã xử lý: gắn cờ, vẫn giữ, không chạy lại, không thay seed.

**Đối chiếu tài liệu** (chỉ là cùng chiều, không phải xác nhận):
- B tốt hơn A, cùng chiều với SimpleFlight (batch lớn là một trong 5 yếu tố).
- KL vọt lên dù có clip, đúng cảnh báo của SB3.
- Không so độ lớn RMSE, vì không có tài liệu cùng điều kiện.

## 4. Đề xuất trước P1 (cần partner duyệt)
1. **Chạy P1 với B, N = 1M**, đúng quy tắc. Không chỉnh thêm PPO, L2 hay ngưỡng sau khi đã thấy kết quả P0b.
2. **Thêm vào báo cáo E4 (không đổi thiết kế):** độ ổn định theo thời gian của từng run, tức completion val theo checkpoint và theo họ quỹ đạo, để thấy hiện tượng "tốt nhất sớm rồi giòn dần" có lặp lại qua 5 seed không.
3. **Ngân sách P1** theo SPS đo được (B: 592 bước/s ở cf; pyb/mj chưa đo với cấu hình B). Ước lượng P1 + E1 + E2 + E2b ≈ 11–14 giờ thực, chia 2–3 phiên Colab.
4. Mình sẽ làm notebook P1 và `stats_e4.py` sau khi partner duyệt.

## 5. Câu hỏi cho partner
1. Đồng ý chốt B, N = 1M và chạy P1 theo đúng quy tắc?
2. Hiện tượng "tốt nhất ở 400–600k rồi giảm ở sines" có cần thêm phép kiểm nào **trước** P1 không, hay chỉ cần báo cáo theo seed trong E4 như mục 4.2?
3. Có điểm nào trong mục 1 (sự cố, code thực chạy) cần kiểm thêm?
