# E4 · Protocol v1.3 — P3 (oracle + DR actuator chung) · xe B · KHÓA 28/11/2026

Bổ sung cho `protocol_v1_2/E4_PROTOCOL_v1_2.md`; mọi mục không nhắc ở đây **giữ nguyên v1.2**.
Toàn bộ thay đổi được quyết định **sau khi đã xem kết quả E4** (E1, E2, E2b, E2c, kể cả test_id) → `[SAU E4]`.
Nguồn quyết định: partner chốt Q1–Q5 ngày 28/11 (chiều). Dự thảo trước: `protocol_v1_3_draft/E4_P3_PHU_LUC_du_thao.md`.
Kết quả P1/E1/E2/E2b/E2c **giữ nguyên, không train lại**.

---

## 1. Phạm vi `[SAU E4]` — Q1 = 1A

- Giữ đúng quy tắc §4.4: **TOP1 = act_slow** (trễ 2 mẫu = 20 ms, τ 60 ms), **TOP2 = act_none** (không trễ, không lọc). Nghiên cứu cả hai phía actuator chậm và nhanh.
- Cách viết về act_none (thay mọi câu trước):
  > Act_none không phải một thay đổi không có tác dụng: nó làm giảm độ chính xác nhưng tăng completion. Kết quả này chưa loại trừ thiên lệch chọn lọc của quy trình xếp hạng trên val.
  Số liệu (test_id, sim nguồn): hoàn tất 429/450 → 447/450; trên 429 tập cả hai cùng hoàn tất, sai số +2,79 cm [2,27; 3,29]; standard (135/135 cả hai) +6,25 cm [5,07; 7,42]; Δ RMSE_pad −0,60 cm (CI chứa 0).

## 2. Phương pháp và run P3 `[SAU E4]`

| Phương pháp | train_cond | Plant khi train | Số run |
|---|---|---|---|
| oracle-slow | `act_slow` | cố định (2 mẫu, 60 ms) | 5 (seed 0–4) |
| oracle-none | `act_none` | cố định (0, 0) | 5 |
| **DR-chung** | `dr_act_common` | rút mỗi episode (mục 3) | 5 |

- **15 run mới, chỉ trên Crazyflow** (engine `first_principles`). Giữ nguyên: PPO cấu hình B, 1M bước (horizon LR 2M), quan sát, reward, action cmd, VecNormalize, checkpoint mỗi 100k, n_envs 4.
- Gọi "oracle biết đúng plant" — **không** gọi là "đã hiệu chuẩn". "Hiệu chuẩn" chỉ dùng khi thật sự nhận dạng tham số.
- **Baseline chính của P3 = 5 policy P1 nguồn Crazyflow** (`track_cf_first_principles_nominal_B_s0–4`, checkpoint đã chọn ở P1). Không train lại.
- Seed huấn luyện giống P1 (0–4) → so sánh ghép cặp theo chỉ số seed trong cùng sim cf.

## 3. Miền DR — Q2 = 2B, Q2b

Một miền chung cho cả TOP1 và TOP2 (`xsim_core/conditions_e4.py`, `DR["dr_act_common"]`):
- Trễ ∈ {0, 1, 2} mẫu (bước 10 ms), **mỗi mức xác suất 1/3**.
- τ ~ **Uniform[0, 60] ms**, liên tục.
- Hai biến **độc lập**; rút **một lần mỗi episode**, lúc reset, từ `np_random` của env (tái lập theo seed). Rút **sau** quỹ đạo và trạng thái đầu → cùng seed cho cùng quỹ đạo/khởi tạo như env danh định.
- Reset dựng lại hàng đợi trễ và bộ lọc (không mang trạng thái episode trước). Mọi tham số plant khác = danh định.
- Giá trị đang dùng được ghi vào `info` (`dr_delay`, `dr_tau`) và vào cột của Monitor mỗi episode.
- Không dùng trễ phân số ở bản này.

## 4. Chọn checkpoint — Q3

- **DR:** lưới validation cố định, viết (trễ mẫu, τ ms): **(0, 0), (1, 30), (2, 60), (0, 60), (2, 0)** (`DR_VAL_GRID` = act_none, nominal, act_slow, act_d0_t60, act_d2_t0). Mỗi điểm cùng 30 quỹ đạo val, trọng số bằng nhau → 150 tập.
  - SEL §5.2 áp dụng cho kết quả gộp 150 tập; ngưỡng 0,95 ⇔ **≥ 143/150**.
  - Completion **từng điểm** được ghi riêng (`per_point`) và báo cáo, để trung bình không che một góc hỏng.
  - Mỗi run DR chọn **một** checkpoint, dùng chung khi đánh giá mọi plant.
  - Gọi là "điểm trên lưới validation", không gọi là kỳ vọng trên toàn phân phối DR.
- **Oracle-slow / oracle-none:** val trên đúng plant của nó (act_slow / act_none); ghi rõ là controller chuyên biệt.
- Ứng viên: như v1.2 (mỗi 200k + checkpoint cuối = 6 ứng viên).

## 5. Tập xác nhận — Q4

- Split mới **`test_p3`**: `SPLIT_CODE = 5`, 30 quỹ đạo, cùng phân phối train (hỗn hợp sines/seg7/orbit, L2).
- **Dấu vân tay nội dung (khóa 28/11):** `split_fingerprint("test_p3", 30, "L2") = 5894136001b5a7d16f9e7f838dabba629db735b1a4bcab004eb5c4063797dd41`.
  (Đã chỉ xem thành phần họ để kiểm sinh mẫu: 15 seg7, 11 sines, 4 orbit; chưa chạy bất kỳ policy nào trên tập này.)
- `eval_e4` **từ chối** nhóm `test_p3` nếu thiếu `--unlock-test-p3`. Chỉ mở **một lần**, sau khi cả 15 run P3 đã train và chọn checkpoint xong.
- test_id, standard: báo phụ, ghi "đã xem khi thiết kế P3".

## 6. Ma trận đánh giá E3 (chạy một lần trên test_p3) — đề xuất, partner xác nhận trước khi mở test_p3 (không ảnh hưởng train)

| Khối | Policy | Đích | Điều kiện plant | Nhóm | Số tập |
|---|---|---|---|---|---|
| **E3 chính** | P1-cf nominal, oracle-slow, oracle-none, DR (4 × 5) | cf | nominal, act_slow, act_none | test_p3 (30) | 1 800 |
| E3 lưới | P1-cf nominal, DR (2 × 5) | cf | act_d0_t60, act_d2_t0 | test_p3 | 600 |
| E3 chéo sim | như E3 chính | pyb, mj (engine chính) | nominal, act_slow, act_none | test_p3 | 3 600 |
| E3 phụ | như E3 chính | cf | nominal, act_slow, act_none | standard (9) | 540 |
| Mellinger | cmd100 | cf, pyb, mj | 5 điểm lưới | test_p3 | 450 |

Ghi chú: đánh giá trên ba sim đích **vẫn chỉ có 5 seed huấn luyện mỗi phương pháp**; ba đích không phải 15 actor độc lập.

## 7. Metric và thống kê (bổ sung v1.2 §6)

- Metric chính giữ nguyên: RMSE_pad (pad 1 m, cửa sổ 1–10 s). **Bắt buộc báo kèm:** completion; TTF **chỉ trên tập đã rơi**, kèm số tập rơi; RMSE tập hoàn tất (Δ chỉ trên đơn vị có tập hoàn tất ở cả hai phía); tỉ lệ tập bão hòa (RMSE_pad ≥ 0,95 m). Khi ≥ 90 % tập bão hòa: không dùng RMSE_pad để so sánh.
- Chẩn đoán (không phải metric chính): `rmse_pre` (cửa sổ 1 s → trước bước rơi), **`rmse_pre0`, `max_err_pre0` (từ 0 s → trước bước rơi, có cả tập rơi < 1 s)**, `term_reason`, tỉ lệ action bão hòa, `da_rms`, `omega_max`; trace đầy đủ (vị trí, action, RPM, góc, tốc độ góc) cho tập đại diện.
- So sánh định trước (cf, test_p3, mỗi P ∈ {act_slow, act_none}):
  1. Gap_nom = S(π_nom, P) − S(π_oracle_P, P);
  2. Rec_DR = 1 − [S(π_DR, P) − S(π_oracle_P, P)] / Gap_nom — chỉ diễn giải khi Gap_nom > 0 và CI loại 0;
  3. Chi phí trên danh định: S(π_DR, P0) − S(π_nom, P0) và S(π_oracle, P0) − S(π_nom, P0);
  4. DR vs oracle trên P.
  Mỗi so sánh với S = RMSE_pad và S = completion; phần còn lại mô tả.
- Đơn vị = actor (method, train_cond, sim, seed); không gộp hai phương pháp. Ghép cặp theo chỉ số seed trong cf. CI bootstrap theo seed; Holm trong họ so sánh định trước.
- **Giả định gộp phải nêu rõ:** coi các run khác seed / khác simulator là độc lập là một **giả định**, không phải điều được chứng minh bởi việc khác simulator. Luôn kèm phân tích độ nhạy (t, dấu ngẫu nhiên chính xác, khối theo seed, số nguồn cùng dấu).
- P3 chỉ có 5 seed/phương pháp: **báo hiệu ứng và CI; không hứa đạt ý nghĩa thống kê.** Phép dấu với 5 đơn vị không thể cho p < 0,0625.

## 8. Chẩn đoán có mục tiêu cho 15 policy P1 — Q5

- Mỗi policy P1 trên **sim nguồn của nó** (engine chính), 5 điều kiện: nominal, act_none, act_delay_only, act_tau_only, act_slow; nhóm test_id (30) + standard (9) → **2 925 tập PPO**; Mellinger cùng thiết kế trên 3 sim → **585 tập**.
- Lưu trace cho `hover:s0` và `test_id:0` ở mọi (policy, điều kiện).
- Không chạy lại toàn bộ ma trận E1 hay các nhóm OOD. Đây là phân tích chẩn đoán, không đổi kết quả hay TOP của E4.

## 9. Lưu trữ và cổng trước khi train dài

- Notebook: kiểm `/content/drive` là **điểm mount thật** (`drive_io.check_mount`), train ghi cục bộ và **đồng bộ có kiểm chứng sang Drive sau mỗi checkpoint** (`train_track_e4 --mirror`); kết thúc phải có đủ artifact bắt buộc (result, config, progress, policy.npz, final.zip, vecnorm_final.pkl, cặp checkpoint cuối) và `SYNC_OK.json`; không công nhận đồng bộ 0/0.
- "Resume được" chỉ được nói sau `verify_ckpt_load` (nạp SB3 + VecNormalize thật, số bước, kích thước obs/action) **và** một lượt smoke resume.
- Cổng (đều phải đạt trên Colab trước 15 run): `test_dr_e4` (7), `test_e4_conditions` (đủ 3 sim), `test_eval_identity`, `test_stats_gates`, `test_drive_io`, `test_select_ckpt`, `test_ppo_v12`, `test_ckpt_load` trên run smoke.
- **Smoke P3** (notebook `e4_p3_smoke_v1_3`): mỗi phương pháp một run ngắn trên cf (seed 900, không dùng cho kết quả), chọn checkpoint (lưới DR), resume, kiểm nạp, đo thời gian train / validation / đồng bộ → cập nhật ngân sách mục 10 **trước** khi mở 15 run.

## 10. Ngân sách — CHƯA cam kết

| Hạng mục | Khối lượng | Ước lượng thô |
|---|---|---|
| Train 15 run × 1M trên cf (2 tiến trình) | 15M bước | ≈ 3,5–5 h (cf 420–640 bước/s ở P1) |
| Validation DR: 5 run × 6 ứng viên × 150 tập | 4 500 tập | chưa đo |
| Validation oracle: 10 run × 6 × 30 | 1 800 tập | chưa đo |
| E3 (mục 6) | ≈ 7 000 tập | chưa đo |
| Chẩn đoán Q5 | 3 510 tập | ≈ 1–1,5 h (ước theo E2) |

Số cuối cùng điền sau smoke. Với giới hạn 12 h/phiên Colab, chiến dịch chia nhiều phiên; mọi bước đều resume được.

## 11. Thay đổi so với v1.2

| Mục | v1.2 | v1.3 |
|---|---|---|
| §4.4 miền DR | hai mô tả không khớp | một miền chung {0,1,2} × U[0, 60] ms, xác suất trễ 1/3 |
| P3 | oracle + DR cho từng TOP (20 run) | oracle-slow, oracle-none, DR-chung (15 run) |
| Chọn checkpoint DR | (chưa định nghĩa) | lưới 5 điểm × 30 val, ≥ 143/150, báo từng điểm |
| Tập xác nhận | test_id | `test_p3` mới, khóa bằng dấu vân tay và cờ `--unlock-test-p3` |
| Metric | RMSE_pad + phụ | bắt buộc phân rã rơi/độ chính xác; chẩn đoán từ 0 s; trace |
| Thống kê | Holm trên 7 cơ chế | thêm phân tích độ nhạy cách gộp; giả định độc lập nêu rõ |
| Câu chữ | — | bảng câu chữ của partner (đánh giá v2 §2) |
