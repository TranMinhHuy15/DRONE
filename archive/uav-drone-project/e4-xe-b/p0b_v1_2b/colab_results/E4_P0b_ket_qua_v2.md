# E4 · P0b (protocol v1.2) — kết quả 27/11 và đánh giá (bản 2: sửa 2 câu theo partner)

## Quyết định theo quy tắc chốt trước
- K: 4/4 PASS. Lịch LR đúng (sai số 1e-16; theo cách so cũ lệch đúng 1,875e-5 như dự đoán). Dừng sớm theo KL hoạt động. Cấu hình B dựng được.
- PROBE-A: **STOP** (val tốt nhất 28/30 ở 1M).
- PROBE-B: **đạt**. S1 = S2 = checkpoint 600k, val 30/30, RMSE_pad 3,08 cm → **N = 1M**.
- → **E4 dùng cấu hình B, N = 1M**, LR theo lịch toàn cục horizon 2M (run dừng ở 1M với LR 1,5e-4).

## Validation theo checkpoint (30 tập: sines 12, seg7 13, orbit 5)
| Bước | A completion | A RMSE_pad | B completion | B RMSE_pad | B RMSE trên tập hoàn tất | B sines |
|---|---|---|---|---|---|---|
| 200k | 0,57 | 42,4 cm | 0,90 | 20,1 cm | 15,3 cm | 0,75 |
| 400k | 0,83 | 19,1 | **1,00** | 6,0 | 6,0 | 1,00 |
| 600k | 0,83 | 14,3 | **1,00** | **3,1** | 3,1 | 1,00 |
| 800k | 0,80 | 17,1 | 0,93 | 8,3 | 2,1 | 0,92 |
| 1M | 0,93 | 6,3 | 0,93 | 8,3 | 1,8 | 0,83 |
| 1,4M | 0,87 | 14,3 | 0,97 | 5,0 | 1,7 | 0,92 |
| 1,8M | 0,63 | 36,1 | 0,83 | 17,4 | 1,2 | 0,58 |
| 2M | 0,67 | 33,9 | 0,83 | 17,4 | 1,2 | 0,58 |
seg7: 1,00 ở mọi checkpoint của cả A và B; orbit 0,8–1,0.

## Log PPO (trung bình theo khoảng 200k)
| | A | B | v1.1 (P0) |
|---|---|---|---|
| approx_kl | 0,016–0,021, giảm về 0 theo LR | 0,005–0,012 | 0,02 → 0,65–1,1 |
| clip_fraction | 0,15–0,16 | 0,10–0,13 | 0,16 → 0,73 |
| std action cuối | 0,12 | 0,15 | 0,04 |
| tỉ lệ rơi lúc train | 0,15 → 0,30 (tăng lại sau 1,4M) | 0,02–0,09 | 0,13 → 0,41 |
| bước/s (cf) | 518 | 592 | 424 |

## Đánh giá trung thực
1. **Cập nhật PPO đã ổn định** ở cả A và B: KL và clip không còn tăng vọt.
2. **Hiệu năng theo thời gian chưa ổn định hoàn toàn.**
   - A: KL ổn mà val vẫn dao động 0,57–0,93, tỉ lệ rơi lúc train tăng lại sau 1,4M → KL không phải nguyên nhân duy nhất.
   - B: tốt nhất ở 400–600k; sau đó độ chính xác trên tập hoàn tất tiếp tục tăng (3,1 → 1,2 cm) nhưng số tập rơi tăng lại, gần như toàn bộ ở họ **sines** (12/12 → 7/12 ở 2M).
   - Có vẻ đánh đổi: policy chính xác hơn nhưng giòn hơn trên quỹ đạo khó. Nguyên nhân **chưa xác định**.
3. **Giới hạn của bằng chứng.**
   - Một seed (100).
   - 30/30 so với 28/30 là khác biệt thật trên bộ validation cố định; độ bất định nằm ở việc suy rộng sang quỹ đạo khác và seed huấn luyện khác (sửa theo partner 27/11).
   - Chọn checkpoint tốt nhất trong 10 lần đo làm kết quả validation lạc quan. Đánh giá trên tập held-out chưa dùng để lựa chọn (test_id ở E1) sẽ cho ước lượng ít bị ảnh hưởng bởi việc chọn hơn (sửa theo partner 27/11).
   - Một số seed E4 có thể không đạt 29/30. Protocol đã xử lý: gắn cờ, vẫn giữ, không chạy lại.
4. **Code thực chạy.** Cell giải nén chạy trước khi tải lại bundle, nên run A/B dùng mã giải nén từ bundle 8fe40f89. Mình đã kiểm: code_sha256 của run (32ba4b4c…) bằng đúng bundle c47cd7f3 sau khi bỏ 4 dòng tự xóa thư mục trong `tests/test_ppo_v12.py`. Code train, env, select giống hệt.

## Đối chiếu tài liệu (chỉ là nhất quán, không phải xác nhận)
- B (rollout/batch lớn hơn) tốt hơn A: cùng chiều với SimpleFlight (batch lớn là một trong 5 yếu tố).
- KL tăng vọt dù có clip ở v1.1: đúng điều SB3 cảnh báo (clipping không đủ ngăn cập nhật lớn).
- Không có số tham chiếu cùng điều kiện (sim, cùng drone, cùng quỹ đạo) để so độ lớn RMSE → không so.

## Bổ sung từ kiểm độc lập của partner (27/11)
- Chạy lại độc lập actor B–600k trên 30 tập val (Crazyflow): 30/30, RMSE_pad 3,0757 cm — khớp Colab.
- Smoke resume cấu hình B (4 env, 8 192 → 16 384 bước): resume thành công, 2 đoạn, LR optimizer đúng lịch.
- Trên cùng 25 tập hoàn tất ở cả 600k và 2M: RMSE 2,61 → 1,21 cm; 5 tập khác chuyển sang thất bại; RMSE_pad toàn bộ 3,08 → 17,42 cm → hiện tượng "chính xác hơn trên một phần nhưng kém bền" có thật, không chỉ do đổi nhóm tập được tính. Nguyên nhân chưa xác định; theo dõi qua 5 seed ở P1.
- Partner duyệt: B, N = 1M; không thêm cấu hình PPO; không chạy lại P0b.
