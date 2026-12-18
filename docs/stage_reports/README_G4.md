# G4 · Cơ chế + chéo simulator + chẩn đoán RMSE · xe B (11/12/2026) [SAU G3b]

## Mục đích
Bản phản biện ngày 11/12 nêu 3 điểm yếu. G4 trả lời cả ba, **chỉ dùng dữ liệu validation: không train, không mở test nào**:

| Điểm yếu | Khối G4 | Câu hỏi |
|---|---|---|
| Chưa có bằng chứng cơ chế | **G4a probe** | Lớp ẩn cuối của actor có mã hóa trạng thái motor đang áp, phần **không** suy ra được từ a(t−1), không? So sánh h8 với h1 và h8 với h8m |
| Cái giá RMSE (2,3 → 5,6 cm) | **G4b chẩn đoán** | RMSE cao do chưa hội tụ, do quy tắc chọn checkpoint, hay do policy bay "rụt rè"? |
| Chéo sim mới có 3 điểm neo | **G4x** | Lợi ích vùng bay được có lặp lại trên PyBullet và MuJoCo trên **đủ 24 điểm** không? |

## Cách chạy (1 phiên Colab, khoảng 3–4 giờ, Run all)
1. Tải `g4_bundle.zip` lên `MyDrive/uav-drone-project/`. **Không đổi tên file.** Giữ nguyên hai thư mục `e4_outputs/G3` và `e4_outputs/G3B`.
2. Mở `g4_mech.ipynb` trên Colab, chọn **Run all**. Nếu phiên bị ngắt, mở lại và Run all: notebook tự phục hồi từ `e4_outputs/G4`.
3. Khi chạy xong sẽ có `ket_qua_g4.zip`, gồm báo cáo `STATS_G4/G4_report.md`, các bảng CSV và hình.

Khóa phiên bản: bundle `c43eeaa9ff7041b9`, code `1a781de84a8af9e4…`. Notebook dừng lại nếu bundle trên Drive khác bản này.

## Quy tắc đã khóa trước (`experiments/stats_g4.py`)
- **Họ M (cơ chế), Holm 2 phép.** Đo R² của probe ridge, đặc trưng là lớp ẩn cuối, đích `resid` = lệnh motor đang áp trừ đi phần suy ra tuyến tính từ a(t−1), gộp 24 điểm lưới. Hai hiệu ghép theo seed:
  - M1: nom_h8 − nom_h1
  - M2: nom_h8 − nom_h8m

  **Cơ chế được ủng hộ** nếu cả M1 và M2 đều thỏa: CI 95 % > 0, ≥ 4/5 seed dương, p_Holm < 0,05.
- **Họ X (chéo sim), Holm 2 phép.** Hiệu vùng bay được nom_h8 − nom_h1 trên val_p4 (20 tập/điểm):
  - X1: trên pyb
  - X2: trên mj

  Kết quả trên cf (X0) chỉ báo cáo, không đưa vào Holm. **Đồng nhất engine** nghĩa là trung bình |Δcompletion| ≤ 0,05 so với cf và CI của Δvùng nằm trong [−2; 2].
- **D1 (hội tụ).** Một nhánh được coi là "chưa hội tụ" nếu ≥ 4/5 seed có RMSE_pad val ở checkpoint cuối thấp hơn ở 800k, và trung vị mức giảm ≥ 10 %. Nếu nom_h8 chưa hội tụ thì khuyến nghị làm **G4c**: train tiếp tới 2M bước, đúng hết lịch LR có horizon 2M đã khai báo từ G0.
- **D2 (mô tả).** Hiệu nom_h8 − nom_h1 của `da_rms` (độ giật lệnh), `act_sat_frac` và val rmse_c.

## Xem trước G4b (đã tính trên log val có sẵn; notebook sẽ tính lại cùng cách)

| Nhánh | Số seed RMSE còn giảm (800k → cuối) | Trung vị mức giảm | da_rms TB | rmse_c val TB |
|---|---|---|---|---|
| nom_h1 | 4/5 | 16 % | 0,24 | 2,6 cm |
| nom_h8 | 5/5 | 26 % | 0,44 | 6,5 cm |
| nom_h8m | 3/5 | 8 % | 0,25 | 2,7 cm |

Cách đọc (từ log val, chưa phải kết luận chính thức):
1. **Không phải do quy tắc chọn checkpoint.** 5/5 actor nom_h8 đều được chọn ở checkpoint cuối (1,0M).
2. **Có dấu hiệu chưa hội tụ.** RMSE của nom_h8 vẫn đang giảm khi dừng ở 1M. nom_h1 cũng giảm, nhưng ít hơn.
3. **Không phải bay "rụt rè" mà ngược lại.** nom_h8 giật lệnh gần gấp đôi nom_h1 (da_rms 0,44 so với 0,24). Điều này khớp với giả thuyết policy chưa học xong cách dùng 32 chiều đầu vào thêm hơn là giả thuyết bay thận trọng. Chưa chứng minh được; G4c sẽ kiểm.

→ Nếu D1 xác nhận, bước tiếp là **G4c**: chạy tiếp cả nom_h1 và nom_h8 (5 seed mỗi nhánh) từ checkpoint 1M lên 2M. Ước khoảng 9 giờ Colab, chia được cho 2 tài khoản. Sau đó xác nhận một lần trên split mới `test_p6`.

## File trong thư mục
- `g4_bundle.zip`: code (thêm `probe_g4.py`, `diag_g4.py`, `stats_g4.py`, `tests/test_g4.py` 17/17).
- `g4_mech.ipynb`: notebook Colab.
- `README_G4.md`: file này.
