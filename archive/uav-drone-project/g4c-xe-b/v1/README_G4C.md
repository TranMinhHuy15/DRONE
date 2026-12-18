# G4c · Train đủ 2M rồi xác nhận trên test_p6 · xe B (11/12/2026) [SAU G4]

## Vì sao làm
- G3: N_H = 8 mở rộng vùng bay được (+5 ô) nhưng RMSE tăng từ 2,3 lên 5,6 cm.
- G4 (chỉ validation) cho thấy cái giá RMSE này **không** do quy tắc chọn checkpoint và **không** do bay rụt rè. RMSE của nom_h8 **vẫn đang giảm khi dừng ở 1M** (5/5 seed, trung vị −26 %).
- Lịch LR đã khai báo từ G0 có horizon 2M, nhưng các run mới train tới 1M (LR lúc dừng còn bằng một nửa LR ban đầu).

G4c train tiếp **đúng 10 run đó** (nom_h1, nom_h8 × seed 100–104) tới 2M bước, theo đúng lịch đã khai báo, rồi kiểm trên một tập test mới.

## Câu hỏi (quy tắc khóa trong `experiments/stats_g4c.py`, trước khi mở test_p6)
- cost(B) = RMSE thật-đo (tập hoàn thành, ở điểm actuator đo được) của nom_h8 trừ nom_h1, ở cùng ngân sách train B.
- **C1** cost(1M) − cost(2M) > 0: cái giá RMSE thu hẹp khi train đủ.
- **C2** vùng bay được nom_h8_2M − nom_h1_2M > 0: lợi ích vẫn còn ở 2M.
- C1 và C2 dùng Holm 2 phép. Mỗi phép XÁC NHẬN khi CI 95 % > 0, ≥ 4/5 seed dương và p_Holm < 0,05.
- Phụ (Holm 3 phép): S1 RMSE h8 2M − 1M, S2 vùng h8 2M − 1M, S3 cái giá còn lại ở 2M.

## Quy trình (notebook `g4c_train2m.ipynb`, Run all, runtime CPU + RAM cao cấp)
1. Kiểm trước. `test_g4c` 16/16 đã đạt cục bộ.
2. Chép 10 run G3 sang `e4_outputs/G4C/runs`. **Thư mục G3 trên Drive chỉ được đọc, không bị sửa.**
3. **Cổng resume.** Code đã đổi từ G3 nên phải chứng minh code mới tái lập đúng run cũ:
   - xuất lại actor từ checkpoint 1003520 phải **bằng đúng** actor G3;
   - chạy lại 30 tập val phải trùng completion từng tập, sai lệch RMSE ≤ 1 mm;
   - fingerprint chỉ được khác ở mã code.

   Không đạt thì notebook dừng, không train.
4. Train tiếp lên 2M, đồng bộ Drive mỗi 100k bước, resume được. Sau đó chọn checkpoint bằng val theo đúng quy tắc SEL cũ, ứng viên từ 200k tới 2M. Ước khoảng 2–2,5 giờ với 8 nhân.
5. Chốt 20 actor bằng sha256: 10 actor 1M của G3 và 10 actor 2M.
6. **Mở test_p6 một lần.** Split mới, mã 10, chưa dùng bao giờ. Đánh giá 4 nhãn × 5 seed × 24 điểm × 30 tập trên cf, khoảng 40 phút.
7. Thống kê, chẩn đoán độ giật lệnh của actor 2M, rồi đóng gói `ket_qua_g4c.zip`.

## Lưu ý trung thực
- 1M và 2M là **cùng run** được train tiếp, không phải seed mới. test_p6 là dữ liệu đánh giá mới.
- Nếu quy tắc SEL chọn checkpoint ≤ 1M cho một seed, actor "2M" của seed đó gần như là actor 1M. Bảng tóm tắt sẽ báo số seed như vậy.
- Đây là bước [SAU G4]: quyết định train thêm được đưa ra sau khi xem log val. Trong bài phải ghi rõ.

## File
- `g4c_bundle.zip`: tải lên `MyDrive/uav-drone-project/`. Khóa `55adf8bf6e41b157`, code `310fb159a5caf3d0…`.
- `g4c_train2m.ipynb`: mở trên Colab, tài khoản Pro, Run all.
