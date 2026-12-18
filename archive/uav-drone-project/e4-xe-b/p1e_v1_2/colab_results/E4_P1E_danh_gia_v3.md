# E4 P1E — đánh giá v3 (28/11/2026, sau duyệt partner lần 2)

Khác v2 duy nhất ở cách viết về act_none (partner chỉnh 28/11 chiều): tác động lên độ chính xác là thật, nhưng **chưa loại trừ** thiên lệch chọn lọc của quy trình xếp hạng trên val.

Bản v1 (`E4_P1E_danh_gia.md`) và bản bổ sung (`bo_sung/colab_results/E4_P1E_bo_sung_danh_gia.md`) giữ nguyên. Bản này thay thế các câu đã sai hoặc dễ hiểu sai.
Thống kê dùng: `bo_sung/colab_results/STATS3_cong_du_lieu/` (code đã sửa, dữ liệu cũ, không train/đánh giá lại).

## 1. Giữ nguyên
- 15 run P1, mỗi run 1 003 520 bước thực tế; 15/15 checkpoint chọn đạt ≥ 29/30 val (đúng quy tắc chọn; không có nghĩa mọi tập đều hoàn tất).
- Standard: hoàn tất 100 %, RMSE_pad 0,86–1,14 cm. **test_id (bảng chính): RMSE_pad 5,64–7,96 cm, hoàn tất 94,7–97,3 %.**
- ood_mag hoàn tất 21–36 % (Mellinger 100 %); step (dev) 0–40 %.
- Tăng trễ hoặc τ actuator: gần như mọi policy thất bại (E2c: chỉ trễ +10 ms → 0 % hoàn tất; chỉ τ 60 ms → 1,3 %).

## 2. Đính chính
| Bản trước viết | Đúng là |
|---|---|
| 6/15 run suy giảm ở checkpoint cuối | **7/15** run có checkpoint cuối (1 003 520 bước) < 30/30 val, thấp nhất 27/30 (ở mốc 1 000 000 là 5/15). Từ nay "checkpoint cuối" = bước lớn nhất đã đánh giá. |
| TOP2 = act_none "có thể là ảo do val lạc quan" / "nhận định đó không còn đứng vững" | "Act_none không phải một thay đổi không có tác dụng: nó làm giảm độ chính xác nhưng tăng completion. Kết quả này chưa loại trừ thiên lệch chọn lọc của quy trình xếp hạng trên val." Số liệu: hoàn tất test_id 429/450 → 447/450; trên 429 tập cả hai cùng hoàn tất, sai số +2,79 cm [2,27; 3,29]; standard +6,25 cm [5,07; 7,42]; Δ RMSE_pad −0,60 cm (CI chứa 0). |
| "Actuator là cơ chế quan trọng nhất" | "Actuator gây suy giảm lớn nhất trong các cơ chế, mức can thiệp và giao diện motor đã thử." |
| "PPO tốt hơn Mellinger" | "PPO chính xác hơn trên các nhóm đã nêu; Mellinger hoàn tất tốt hơn trên OOD và test_id." |
| "Gap thường báo giữa các simulator có thể đến từ tham số mặc định" | "Chưa xác định đầy đủ nguồn tạo gap; kết quả hiện tại chỉ áp dụng cho cấu hình matched." |
| So sánh "ngang/hơn paper" | "Chưa so trực tiếp vì khác task, metric, tầng điều khiển và điều kiện sim/bay thật." Số Crazyflow/SimpleFlight chỉ là mốc tham khảo. |

## 3. Độ chắc của kết luận E2 theo cách gộp (test_id, Δ RMSE_pad, p Holm trong họ 7 cơ chế)

| Cơ chế | Δ (cm) | t, 15 actor | dấu ngẫu nhiên, 15 | t, 5 khối seed | nguồn cùng dấu |
|---|---|---|---|---|---|
| act_slow | +93,0 | 3e-21 | 4e-4 | 3e-7 | 3/3 |
| drag_off | +3,4 | 2e-4 | 4e-4 | 0,031 | 3/3 |
| J_only | +3,1 | 0,021 | 0,008 | 0,22 | 3/3 |
| kM_only | +2,6 | 0,11 | 0,10 | 0,27 | 3/3 |
| sens (J+kM) | +2,0 | 0,11 | 0,13 | 0,27 | 3/3 |
| act_none | −0,6 | 0,48 | 0,48 | 0,27 | 2/3 |
| drag_x2 | −2,0 | 0,003 | 4e-4 | 0,21 | 3/3 |

Đọc: actuator chắc dưới mọi cách gộp. drag_off còn chắc khi gộp theo khối seed. J, kM, sens, drag_x2 chỉ đạt khi coi 15 actor là đơn vị độc lập → trình bày thận trọng, báo riêng từng nguồn.
Giả định (không phải điều đã chứng minh): coi 15 actor là độc lập. Khối theo seed là phân tích độ nhạy bảo thủ, không phải mô hình duy nhất đúng; phép dấu với 5 khối không thể cho p < 0,0625.

## 4. Kiểm lại các ý duyệt của partner
| Ý | Kết luận | Đã làm |
|---|---|---|
| A. Thống kê có thể gộp hai phương pháp | Đúng (tái hiện) — chưa ảnh hưởng P1 | Sửa + test |
| B. Resume đánh giá không kiểm actor | Đúng | Sửa + test |
| C. Cổng baseline/cặp/TOP cũ | Đúng | Sửa + test; chạy lại thống kê: mọi trung bình/CI trùng bản trước (≤ 1e-16), TOP vẫn act_slow, act_none |
| D. Bỏ dòng trùng không kiểm nội dung | Đúng; dữ liệu hiện tại không có mâu thuẫn (900 dòng trùng E1/E2b giống hệt) | Sửa + test |
| E. Lỗi ghi Drive | Đúng; lượt đó đã phục hồi đủ | `drive_io.py` + test; dùng từ notebook P3 |
| 3.1 Val dùng cho hai quyết định | Đúng. act_none có tác động đo được trên test_id (độ chính xác), đồng thời thứ hạng TOP vẫn có thể chịu thiên lệch do dùng lại val — hai điều cùng tồn tại | `test_p3` mới (protocol v1.3 §5) |
| 3.2 Không âm thầm bỏ TOP2 | Đồng ý | Phụ lục P3, mục 1 |
| 3.3 Độ nhạy cách gộp | Đúng; số tái lập khớp | `E2_robustness` |
| 3.4 RMSE_pad bão hòa | Đúng | `E2_decomposition`, cột mới trong eval_e4 |
| 3.5 DR chưa cài | Đúng | Chờ chốt miền DR |
| 3.6 Miền DR §4.4 mâu thuẫn | Đúng | Phụ lục P3, mục 2 — partner chọn |
| 4. Điểm yếu policy | Đồng ý với bảng "được phép / chưa được kết luận" | Chẩn đoán đã thêm vào eval_e4 (chỉ cho lần đánh giá mới) |

## 5. Quyết định P3
Đã chốt (28/11 chiều): `protocol_v1_3/E4_PROTOCOL_v1_3.md`.
Thêm theo partner: "khác simulator" không tự chứng minh các run độc lập — đó là **giả định**, luôn kèm phân tích độ nhạy (bảng §3).
