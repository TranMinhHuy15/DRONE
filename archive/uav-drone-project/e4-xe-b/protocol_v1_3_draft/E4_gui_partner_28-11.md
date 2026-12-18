# Gửi partner — E4 xe B: tình trạng và các quyết định cần chốt trước P3 (28/11/2026)

## 1. Đã xong
- **P1:** 15 policy (3 sim × 5 seed, PPO cấu hình B, 1M bước); 15/15 đạt ngưỡng chọn checkpoint.
- **Đánh giá:** E1, E2, E2b, E2c chạy đủ 100 %, không trùng, không thiếu.
- **EDA:** 4 notebook (`e4-xe-b/eda_v1/`).
- **Sửa code theo review A–E:**
  - định danh actor/phương pháp;
  - resume đánh giá có kiểm actor và cấu hình;
  - cổng đủ mốc và đủ cặp;
  - bắt dòng trùng mâu thuẫn;
  - không dùng lại TOP cũ;
  - lưu Drive có kiểm chứng.

  Các kiểm thử mới đều đạt.
- **Thống kê chạy lại bằng code đã sửa** (không train hay đánh giá lại): mọi trung bình và CI trùng bản trước, TOP vẫn là **act_slow, act_none**. Có thêm bảng độ nhạy cách gộp (khớp số partner tính) và bảng phân rã rơi / độ chính xác.

## 2. Đính chính
- 7/15 run có checkpoint cuối (1 003 520 bước) < 30/30 val, không phải 6/15.
- **act_none có tác động thật trên test_id, chỉ là RMSE_pad không thấy:**
  - giảm rơi 4,0 điểm % [−5,8; −2,4];
  - tăng sai số trên tập bay hết +2,8 cm [+2,3; +3,3] (standard +6,3 cm, kể cả hover).

  Hai tác động bù nhau nên Δ RMSE_pad ≈ 0. Vì vậy nhận định "TOP2 có thể là ảo" không còn đứng vững. Nguyên nhân chưa xác định.
- Câu chữ trong báo cáo dùng theo bảng của partner (phụ lục P3, mục 8).

## 3. Cần partner chốt (chi tiết: `protocol_v1_3_draft/E4_P3_PHU_LUC_du_thao.md`)

| # | Quyết định | Lựa chọn |
|---|---|---|
| Q1 | Phạm vi P3 | **1A** TOP1 + TOP2 theo quy tắc · **1B** chỉ TOP1, kèm câu "Thu hẹp phạm vi P3 sau khi xem kết quả E4; giữ và công bố kết quả TOP2" |
| Q2 | Miền DR | **2A** đúng câu chữ [danh định, nhiễu]: act_slow trễ {1,2}, τ 30–60 ms; act_none trễ {0,1}, τ 0–30 ms (hai DR riêng) · **2B** một miền chung trễ {0,1,2}, τ 0–60 ms (một DR cho cả hai) |
| Q2b | Phân phối trong miền | Xác suất từng mức trễ (đều?). τ rút liên tục đều hay theo lưới {0,15,30,45,60}? Trễ và τ rút độc lập, mỗi episode? |
| Q3 | Plant dùng khi chấm val để chọn checkpoint | **4A** plant train (DR chấm trên danh định) · **4B** plant nhiễu đích cho cả oracle và DR · **4C** trung bình một lưới cố định trên miền DR (val đắt hơn khoảng 5 lần) |
| Q4 | Tập xác nhận P3 | Đề xuất split mới **test_p3** (SPLIT_CODE 5, 30 quỹ đạo, chưa ai xem) làm kết quả chính; test_id/standard chỉ báo phụ vì đã xem khi thiết kế. Đồng ý? |
| Q5 | Đánh giá lại 15 policy hiện tại để có chẩn đoán mới (lý do kết thúc, bão hòa action, Δaction, tốc độ góc, sai số trước khi rơi)? | Có (khoảng 2–3 h Colab, không train) · Không (chỉ có cho lần đánh giá mới) |

Hệ quả chi phí (ước lượng, cf 420–640 bước/s, 2 tiến trình):

| Phương án | Số run | Thời gian train |
|---|---|---|
| 1B | 10 run (oracle + DR, 5 seed) | ≈ 3–3,5 h |
| 1A + 2A | 20 run | ≈ 6–7 h |
| 1A + 2B | 15 run | ≈ 4,5–5 h |

Cộng thêm khoảng 1 h đánh giá. Chi phí đổi tham số actuator mỗi episode trên cf (I10) **chưa đo** và có thể làm tăng thời gian.

## 4. Sau khi chốt, thứ tự làm (không train nhiều seed trước khi qua các cổng)
1. Ghi quyết định vào protocol v1.3 (khóa).
2. Implement DR, kèm meta `method` = oracle / dr / nominal.
3. Kiểm DR:
   - DR rút lại tham số mỗi reset, và giá trị rút thật sự đi vào actuator;
   - reset xóa trạng thái trễ và lọc cũ;
   - giá trị rút và seed được ghi log; cùng seed cho cùng chuỗi tham số;
   - đo chi phí trên cf (I10).
4. Kiểm phần hạ tầng:
   - xuất actor và phân biệt được phương pháp khi đánh giá;
   - resume sau khi ngắt;
   - Drive: kiểm trước, chép rồi kiểm lại từng file, kiểm kê checkpoint;
   - thống kê với dữ liệu giả có hai phương pháp cùng sim/seed.
5. Smoke train 1 run mỗi phương pháp.
6. Notebook P3, khóa bundle bằng SHA kiểm trước khi giải nén và hash code sau khi giải nén. Train 5 seed. Chọn checkpoint theo Q3.
7. Đánh giá trên `test_p3` một lần. Thống kê: riêng từng sim + gộp, Holm, bảng độ nhạy cách gộp, phân rã rơi / độ chính xác.

## 5. File để đọc
- `p1e_v1_2/colab_results/E4_P1E_danh_gia_v2.md` — đánh giá đã sửa, có bảng kiểm từng ý review.
- `protocol_v1_3_draft/E4_P3_PHU_LUC_du_thao.md` — phụ lục P3 (dự thảo).
- `p1e_v1_2/bo_sung/colab_results/STATS3_cong_du_lieu/` — thống kê chạy lại (`E2_robustness.md`, `E2_decomposition.csv`).
- `drone-xsim-v5/CHANGELOG.md` — mục 28/11.
- `eda_v1/` — 4 notebook EDA.
