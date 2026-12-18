# E4 · Phụ lục P3 — DỰ THẢO, chờ partner chốt (28/11/2026)

Phụ lục này bổ sung cho `protocol_v1_2/E4_PROTOCOL_v1_2.md` (§4.4, §5, §6, §7). **Chưa khóa.** Các mục ghi **[CHỌN]** là quyết định của partner; mình chỉ nêu lựa chọn và hệ quả, không tự chọn khi implement.
Mọi quyết định ở đây đều được đưa ra **sau khi đã xem kết quả E4 (E1, E2, E2b, E2c, cả test_id)** → đánh dấu `[SAU E4]`.

Chưa train P3. Thứ tự (theo partner): chốt phụ lục → implement oracle + DR → các cổng kiểm nhỏ (mục 9) → mới train nhiều seed.

---

## 1. Phạm vi cơ chế `[SAU E4]` — [CHỌN]

TOP theo quy tắc §4.4 (val, CI dưới > 0): **TOP1 = act_slow, TOP2 = act_none**. Tính lại từ dữ liệu thô bằng code đã sửa (28/11) cho cùng kết quả.

| Lựa chọn | Nội dung | Phải ghi trong báo cáo |
|---|---|---|
| **1A** (theo quy tắc) | P3 cho cả TOP1 và TOP2 | — |
| **1B** (thu hẹp) | P3 chỉ cho TOP1 | Nguyên văn: "Thu hẹp phạm vi P3 sau khi xem kết quả E4; giữ và công bố kết quả TOP2." Không thay TOP2 bằng cơ chế khác. |

Dữ kiện để cân nhắc (đều đã nhìn thấy test_id, nên **không** được dùng làm lý do chọn/loại, chỉ để partner biết):
- act_none trên test_id: Δ RMSE_pad −0,6 cm (CI chứa 0), nhưng phân rã cho thấy hai tác động ngược chiều: tỉ lệ rơi −4,0 điểm % [−5,8; −2,4] và RMSE tập hoàn tất +2,8 cm [+2,3; +3,3]; trên standard +6,3 cm. → Nhận định trước đây "act_none có thể là ảo do val lạc quan" **không còn đứng vững**; val +3,7 cm phù hợp với tác động lên độ chính xác.
- act_slow: mọi policy rơi (100 % tập chạm trần RMSE_pad); trễ riêng và τ riêng đều đủ làm rơi (E2c).

## 2. Miền DR — mâu thuẫn trong §4.4 v1.2 — [CHỌN]

§4.4 v1.2 viết hai điều không khớp: "rút đều trên đoạn [danh định, giá trị nhiễu]" **và** "với A2 là trễ ∈ {0, 1, 2} mẫu, τ ∈ [0, 60] ms". Danh định = trễ 1 mẫu (10 ms), τ 30 ms.

| Lựa chọn | act_slow (TOP1) | act_none (TOP2, nếu 1A) | Ghi chú |
|---|---|---|---|
| **2A** đúng câu chữ "[danh định, nhiễu]" | trễ ∈ {1, 2}, τ ~ U[30, 60] ms | trễ ∈ {0, 1}, τ ~ U[0, 30] ms | Hai DR riêng; DR không bao giờ thấy phía bên kia danh định |
| **2B** miền rộng một phía chung | trễ ∈ {0, 1, 2}, τ ~ U[0, 60] ms — **một** policy DR dùng cho cả TOP1 và TOP2 | (dùng chung) | Rẻ hơn (một bộ DR thay vì hai); bao cả phía "nhanh hơn" mà E2 cho thấy làm giảm độ chính xác |

Cần chốt thêm, dù chọn 2A hay 2B:
- **Xác suất của trễ** (rời rạc): đều trên tập giá trị? Mình đề nghị đều, nhưng là quyết định của partner.
- **τ**: đều trên đoạn (liên tục), hay lưới {0, 15, 30, 45, 60} ms.
- Trễ và τ rút **độc lập**, **mỗi episode** (lúc reset). Không đổi giữa episode.
- Oracle: train đúng plant nhiễu (act_slow: trễ 2, τ 60 ms; act_none: trễ 0, τ 0). Gọi là "oracle biết đúng plant", **không** gọi là "đã hiệu chuẩn".

## 3. Tập dữ liệu cho P3 `[SAU E4]` — [CHỌN một phần]

val đã dùng cho cả chọn checkpoint (P1) lẫn xếp hạng cơ chế; test_id đã được xem và dùng để thiết kế P3. Vì vậy:

| Vai trò | Tập | Ghi chú |
|---|---|---|
| Chọn checkpoint P3 | val (30), cùng hàm SEL §5.2 | **[CHỌN] plant dùng khi chấm val** — xem mục 4 |
| **Đánh giá xác nhận P3 (mới)** | `test_p3`: split mới, SPLIT_CODE = 5, 30 quỹ đạo, cùng phân phối train; **chưa ai xem** | Chỉ chạy một lần sau khi mọi run P3 xong; là kết quả chính của P3 |
| Báo cáo phụ | test_id, standard | Ghi rõ "đã xem khi thiết kế P3" |
| Không dùng | ood_mag, struct_holdout, dev cho P3 | Giữ nguyên nguyên tắc tách thử thách vật lý / quỹ đạo |

## 4. Quy tắc chọn checkpoint cho P3 — [CHỌN]

SEL §5.2 giữ nguyên (hoàn tất lớn nhất → RMSE_pad ≤ 1,02 × nhỏ nhất → checkpoint muộn nhất; ngưỡng học 0,95). Còn phải chốt **plant khi chấm val**:

| Lựa chọn | Oracle | DR | Hệ quả |
|---|---|---|---|
| **4A** plant train | plant nhiễu | danh định | DR được chọn không dùng thông tin về plant đích |
| **4B** plant đích | plant nhiễu | plant nhiễu | Công bằng giữa oracle/DR, nhưng DR được "nhìn" plant đích khi chọn checkpoint |
| **4C** trung bình miền | plant nhiễu | trung bình trên một lưới cố định của miền DR (vd. 5 điểm) | Đắt hơn ~5 lần phần val |

## 5. Metric

- Metric chính giữ nguyên: RMSE_pad (pad 1 m, cửa sổ 1–10 s).
- **Bắt buộc báo kèm** (duyệt 28/11, mục 3.4): tỉ lệ hoàn tất; thời điểm rơi **chỉ trên tập đã rơi** kèm số tập rơi; RMSE tập hoàn tất; RMSE trước khi rơi (`rmse_pre`, có từ eval_e4 bản 28/11); tỉ lệ tập bão hòa (RMSE_pad ≥ 0,95 m). Khi ≥ 90 % tập bão hòa, không dùng RMSE_pad để so sánh.
- Chẩn đoán (không phải metric chính): lý do kết thúc (`term_reason`), tỉ lệ action bão hòa, mức thay đổi action (`da_rms`), tốc độ góc lớn nhất.

## 6. Thống kê

- Đơn vị = actor (method, train_cond, sim, seed). Không gộp hai phương pháp; mọi so sánh ghép cặp theo seed trong cùng sim.
- So sánh chính: oracle vs P1-nominal, DR vs P1-nominal, DR vs oracle — trên plant nhiễu, `test_p3`.
- Báo **riêng từng sim nguồn** + gộp; CI bootstrap; Holm trong từng họ so sánh.
- Phân tích độ nhạy bắt buộc: t 15 actor, dấu ngẫu nhiên chính xác, khối theo chỉ số seed (5), và số nguồn cùng dấu. Ghi giả định: ba run cùng chỉ số seed trên ba sim là độc lập; khối theo seed là giới hạn bảo thủ (5 khối không thể cho p < 0,0625 với phép dấu).
- P3 theo §4.4 chỉ train trên cf → chỉ có 5 actor/phương pháp/cơ chế. Kết luận P3 sẽ yếu về thống kê; nên ghi trước điều này.

## 7. Ngân sách (ước lượng, chưa đo DR trên cf)

| Hạng mục | Run | Bước | Ước lượng Colab (2 tiến trình) |
|---|---|---|---|
| Oracle TOP1 + DR TOP1 trên cf × 5 seed | 10 | 10 × 1M (config B) | ≈ 3–3,5 h (cf 420–640 bước/s đo ở P1) |
| Nếu 1A + 2A: thêm oracle TOP2 + DR TOP2 | +10 | +10M | +3–3,5 h |
| Nếu 1A + 2B: thêm oracle TOP2 (DR dùng chung) | +5 | +5M | +1,5–2 h |
| Đánh giá (test_p3, test_id, standard, val) | — | — | ≈ 1 h |
| **I10: chi phí đổi tham số actuator mỗi episode trên cf** | — | — | **chưa đo** — có thể làm tăng thời gian nếu phải dựng lại mô hình |

## 8. Câu chữ trong báo cáo (theo partner, áp dụng từ nay)

| Tránh | Viết |
|---|---|
| "Sai số khoảng 1 cm" | "Standard 0,86–1,14 cm; test_id RMSE_pad 5,64–7,96 cm với hoàn tất 94,7–97,3 %." |
| "PPO tốt hơn Mellinger" | "PPO chính xác hơn trên các nhóm đã nêu; Mellinger hoàn tất tốt hơn trên OOD và test_id." |
| "Ngang hoặc hơn paper" | "Chưa so trực tiếp vì khác task, metric, tầng điều khiển và điều kiện sim/bay thật." |
| "Gap chỉ có thể đến từ tham số mặc định" | "Chưa xác định đầy đủ nguồn tạo gap; kết quả hiện tại chỉ áp dụng cho cấu hình matched." |
| "Actuator là cơ chế quan trọng nhất" | "Actuator gây suy giảm lớn nhất trong các cơ chế, mức can thiệp và giao diện motor đã thử." |
| "Đã hiệu chuẩn" (khi train đúng plant nhiễu) | "Oracle biết đúng plant"; "hiệu chuẩn" chỉ dùng khi thật sự nhận dạng tham số. |

## 9. Cổng kiểm trước khi train P3 nhiều seed (implement sau khi chốt mục 1–4)

1. **DR thật sự là DR:** mỗi reset rút tham số mới; giá trị rút đi vào actuator/plant (đọc lại từ env sau reset); reset xóa trạng thái actuator cũ (bộ đệm trễ, trạng thái lọc); log giá trị rút + seed vào monitor/info.
2. **Tái lập:** cùng seed → cùng chuỗi tham số; khác seed → khác chuỗi.
3. **Chi phí cf (I10):** đo bước/s khi đổi tham số mỗi episode so với cố định.
4. **Oracle:** `--cond act_slow` (đã có) = plant cố định; xác nhận đúng giá trị.
5. **Xuất actor + định danh:** meta có `method` (oracle / dr / nominal) và `train_cond`; eval_e4 phân biệt (test sẵn: `tests/test_eval_identity.py`, `tests/test_stats_gates.py`).
6. **Resume** sau khi ngắt giữa chừng, **lưu Drive có kiểm chứng** (`experiments/drive_io.py`), kiểm kê checkpoint SB3 + VecNormalize.
7. **Thống kê:** stats_e4 tách họ (method, train_cond); thử dữ liệu giả có hai phương pháp cùng sim/seed.
8. Smoke train 1 run/phương pháp, ngắn, trước khi chạy 5 seed.

## 10. Việc chưa làm và lý do
- **DR chưa implement** (`conditions_e4.py`, `TrackEnvE4` hiện chỉ có plant cố định; `--cond act_slow` là oracle, chưa phải DR). Chờ chốt mục 2.
- **Chẩn đoán độ bền policy** (bão hòa action, thay đổi action, tốc độ góc, lý do kết thúc) đã có trong eval_e4 bản 28/11 cho các lần đánh giá **mới**; dữ liệu E1/E2 cũ không có. Nếu partner muốn có cho 15 policy hiện tại → một lượt đánh giá lại (không train), khoảng 2–3 h Colab.
