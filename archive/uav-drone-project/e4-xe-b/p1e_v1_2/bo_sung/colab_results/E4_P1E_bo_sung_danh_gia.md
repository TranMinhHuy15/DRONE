# E4 P1E bổ sung — E2b + E2c · đánh giá (28/11/2026)

Nguồn: `ket_qua_e4_p1e_sup.zip`, bundle 2a65f2f0bf45fb11, code 06d110f7…. Không train lại.

## Chạy có đủ không
- E2b: 3 × 900/900 tập, trùng 0, bỏ qua 0. E2c: 3 × 690/690. Thống kê cuối exit 0, 18 198 tập.
- TOP (theo val, §4.4): act_slow, act_none — giống bản tính lại 28/11. Cảnh báo act_none (winner's curse do val đã dùng chọn checkpoint) vẫn giữ.

## E2c — tách actuator chậm thành trễ và lọc (15 policy, test_id)
Danh định: trễ 1 mẫu (10 ms), τ 30 ms.

| Điều kiện | Hoàn tất | Thời gian tới khi rơi (TB) | Δ RMSE_pad [CI] | Δ rơi |
|---|---|---|---|---|
| nominal | 0,95–0,96 | — | — | — |
| act_none (0, 0) | 0,98–1,00 | — | −0,6 cm (n.s.) | −4 % |
| act_tau_only (τ 60 ms) | 0–3 % | 1,5–2,0 s | +86 cm [+82; +90] | +94 % |
| act_delay_only (trễ 20 ms) | 0 % | 0,8–1,1 s | +92 cm [+90; +94] | +95 % |
| act_slow (cả hai) | 0 % | 0,5 s | +93 cm | +95 % |

Đọc:
- **Mỗi thành phần riêng lẻ đã đủ làm policy rơi.** Thêm đúng 1 mẫu trễ (10 ms) → rơi gần 100 % sau khoảng 1 s. Riêng việc nhân đôi τ cũng rơi khoảng 94 %, nhưng chậm hơn (1,5–2 s) và trên standard còn 4–20 % hoàn tất.
- Ở liều đã thử, trễ nặng hơn lọc (TTF ngắn hơn, hoàn tất thấp hơn); gộp cả hai rơi nhanh nhất (0,5 s). **Không** suy ra "trễ quan trọng hơn lọc trên mỗi đơn vị": hai liều không tương đương, cần đường liều–đáp ứng.
- RMSE_pad bão hoà gần 1 m (pad) nên Δ cm **không** phân biệt được các mức; dùng TTF và tỉ lệ hoàn tất để so.
- Cùng hình dạng ở cả 3 simulator.
- Bất đối xứng: actuator nhanh hơn (act_none) không hại, còn tăng hoàn tất. Policy PPO "vừa khít" với trễ đã train, chậm hơn một chút là sụp → lý do mạnh cho DR actuator ở P3.

## E2b — gap chéo simulator dưới cơ chế M
G_M = gap chéo khi cả nguồn và đích chịu M; G_0 = gap chéo danh định.
- **act_slow:** G_M = 0 vì mọi policy đều rơi và RMSE_pad bão hoà ở 1 m → **không có thông tin** (trần đo), không phải "không có gap".
- **act_none:** |G_M| ≤ 0,045 cm; G_0 trong khoảng −0,6 đến +0,3 cm. Có vài CI không chứa 0 (cf→pyb dG +0,59 cm; pyb→mj, pyb→cf, mj→pyb nhỏ hơn 0,05 cm) nhưng chưa hiệu chỉnh đa so sánh và nhỏ hơn biến thiên giữa seed → coi là chưa có hiệu ứng.
- Kết luận E2b: với các simulator đã khớp tham số, cơ chế actuator tác động **giống nhau** lên cả ba engine — không tạo gap chéo. Phù hợp E1 (matched gap ≈ 0). Gap chéo chỉ có thể xuất hiện khi mô hình/tham số mặc định khác nhau (cấu hình native — chưa thử).

## Hệ quả cho P3 và câu hỏi cho partner
1. TOP1 act_slow đã chắc. TOP2 act_none: E2b/E2c không thêm bằng chứng nó là cơ chế gây hại → củng cố đề xuất chỉ làm P3 trên TOP1 (hoặc giữ quy tắc kèm cảnh báo). Không chọn lại bằng test_id.
2. Vì một mẫu trễ thêm đã làm sụp, P3 nên dùng DR **theo cả trễ và τ** (không chỉ τ), và đo ở nhiều liều.
3. Đề xuất (chưa khoá): nghiên cứu liều–đáp ứng actuator — trễ 1→2 mẫu (và trễ phân số nếu engine hỗ trợ), τ 30→40→50→60 ms, báo TTF/hoàn tất thay vì RMSE_pad bão hoà.
4. Hạn chế: chỉ action cmd (cấp motor); chưa thử CTBR nên chưa kiểm giả thuyết "mức trừu tượng action quyết định độ nhạy actuator".
