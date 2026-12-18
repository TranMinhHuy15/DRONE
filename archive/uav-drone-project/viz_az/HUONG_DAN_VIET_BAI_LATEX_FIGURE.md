# Hướng dẫn viết bài LaTeX + figure cho bài Drone RL xe B (11/12/2026)

Chắt lọc từ hai giáo trình của ThS. Lê Nhật Tùng: *Trình bày bài báo khoa học bằng LaTeX (IMRaD · LNCS)* và *Trình bày phương pháp nghiên cứu AI (pipeline, kiến trúc, thuật toán)*, áp dụng cho kết quả G1–G3b. Đây là tóm tắt bằng lời của mình, không chép nguyên văn.

## 1. Khung bài (IMRaD, biến thể ML)

| Mục | Vai trò | Nội dung của bài mình |
|---|---|---|
| 1 Introduction | I: vì sao | Actuator lệch là nguồn gap lớn nhất; policy gãy khi actuator chậm; L2F đã dùng action history → khoảng trống: chưa ai định lượng *bao nhiêu, ở đâu, vì sao, giá bao nhiêu*. 3–4 đóng góp kiểm chứng được, mỗi cái trỏ tới một bảng/hình |
| 2 Related Work | I: đã biết gì | 2–3 nhóm theo chủ đề (motor-level RL cho nano-quad; action history / delay; DR và sim-to-real). Mỗi nhóm kết bằng "Unlike these…" |
| 3 Method | M: làm gì | Bài toán + ký hiệu; actuator model (trễ d, τ) đo từ IDSIA; env, quan sát với lịch sử N_H, đối chứng hover; PPO; quy tắc chọn ckpt |
| 4 Experiments | M: kiểm thế nào | Lưới 24 điểm, thước đo vùng bay được (ngưỡng 0,9), split val/test_p4/test_p5, sàng lọc → xác nhận, seed, thống kê (bootstrap, Holm, t + sign-flip), chốt actor sha256 |
| 5 Results and Discussion | R + D | 5.1 H1 (G3); 5.2 H2 cơ chế (G3b); 5.3 DR và oracle; 5.4 đánh đổi chính xác; 5.5 điểm neo pyb/mj; 5.6 Discussion; 5.7 Limitations |
| 6 Conclusion | nhớ gì | 1–2 đoạn, có số, không thêm kết quả mới |

Quy tắc chính:
- **Sợi chỉ xuyên suốt**: khoảng trống ở I phải được xử lý ở M, đo ở R, trả lời ở D. Lập bảng 4 ô trước khi viết.
- **Results chỉ báo dữ kiện** (ai nhìn số cũng đồng ý); diễn giải để Discussion. Báo cả kết quả xấu (góc d2/τ60 = 0, cái giá chính xác).
- Mọi phép thống kê ở Results phải được mô tả trước ở Methods.
- Mức chắc chắn theo bằng chứng: *show* (đo trực tiếp) → *suggest* (ablation/đối chứng) → *may* (giải thích chưa kiểm).
- Chỉ dùng "significantly" khi có kiểm định, ghi tên kiểm định và p.
- "điểm" ≠ "%": vùng tăng 5,0/24 điểm; nói rõ.
- Thứ tự viết: bảng/hình → Method → Experiments/Results → Related Work → Introduction → Conclusion → Abstract/Title.
- Thì: Methods quá khứ cho việc đã làm, hiện tại cho mô tả mô hình; Results quá khứ, hiện tại khi trỏ bảng.

Tóm tắt (150–250 từ, 5 ý, có số, không cite): bối cảnh → khoảng trống → phương pháp → kết quả có số → ý nghĩa.

## 2. LaTeX

- Giáo trình dùng **LNCS** (1 cột, vùng chữ 122 mm). Nếu nộp IEEE (ICUAS, IROS…) thì 2 cột: 1 cột ≈ 8,5 cm, 2 cột ≈ 17,5 cm; caption IEEE: "Fig. 1." dưới hình, "TABLE I" trên bảng. **Chốt template trước khi vẽ hình.**
- Không nới lề, đổi phông, `\vspace` âm, thu nhỏ references, sửa .cls.
- Hình: `figure[t]`, rộng theo `\linewidth`/`\textwidth`, `\label` sau `\caption`, PDF vector. Tránh `[h]`/`[H]`.
- Bảng: `booktabs` (toprule/midrule/bottomrule), không kẻ dọc, caption trên bảng, cùng số chữ số thập phân, đơn vị ở tiêu đề cột, in đậm tốt nhất, ↑/↓ chiều tốt.
- Tham chiếu: `Fig.~\ref{}`, `Table~\ref{}`, `Eq.~\eqref{}`, `Sect.~\ref{}`; mọi hình/bảng phải được nhắc trong chữ, theo thứ tự.
- Công thức là một phần của câu (có dấu câu); sau công thức "where …" giải thích ký hiệu; chỉ đánh số công thức được nhắc lại. Vectơ đậm, tên hàm `\mathrm{}`.
- BibTeX lấy từ DBLP/nhà xuất bản/DOI, trích bản đã đăng thay arXiv; **mở từng tài liệu để xác nhận** (không tin tài liệu AI sinh). Cite không làm chủ ngữ: "Eschmann et al.~\cite{} …".
- Thuật toán (algpseudocode): có Require/Ensure, 10–20 dòng, ký hiệu khớp công thức, được nhắc trong chữ. Bài mình: 1 thuật toán "protocol sàng lọc → chốt → xác nhận" là hợp lý.

## 3. Figure

Quy trình 5 bước cho mỗi hình: (1) viết **một câu thông điệp** → (2) bảng thành phần/quan hệ → (3) phác tay 2–3 bố cục → (4) vẽ số hóa đúng kích thước in → (5) phép thử 30 giây với người ngoài nhóm.

Chọn hình thức: quan hệ/luồng → sơ đồ; tra số chính xác → bảng; xu hướng/đánh đổi → biểu đồ; một con số → câu văn. Không lặp cùng số ở bảng và biểu đồ.

Quy ước thị giác (dùng chung cả bài, viết ra trước khi vẽ):
- Bảng màu **Okabe–Ito**; ≤ 4–5 màu có nghĩa, còn lại xám. Màu không được là kênh duy nhất (thêm marker/nét/nhãn). Kiểm tra bản xám và mô phỏng mù màu.
- Gợi ý gán vai cho bài mình: nom_h8 (đề xuất) = cam #E69F00; nom_h1 (baseline) = lam đậm #0072B2; nom_h8m (đối chứng) = xám; drm_h8 = đỏ cam #D55E00; oracle = xanh ngọc #009E73. Giữ y nguyên ở mọi hình.
- Chữ ở kích thước in ≥ 7 pt, gần cỡ caption; tối đa 1–2 phông; ký hiệu toán viết đúng như công thức.
- Mũi tên: một kiểu đầu, ≤ 3 kiểu nét, vuông góc, không cắt nhau.
- Không bóng đổ, 3D, clipart, logo.
- Biểu đồ cột bắt đầu từ 0; chênh lệch nhỏ → biểu đồ điểm + thanh sai số (trục được bao quanh dữ liệu). Hiện từng seed khi chỉ có 5 seed.
- Một file style matplotlib chung (serif hoặc giống phông bài, 7–8 pt, bỏ khung trên/phải, lưới nhạt, `pdf.fonttype 42`), xuất PDF.

Caption 3 phần: hình là gì → luồng/phát hiện chính → ký hiệu, quy ước (n seed, n tập, ngưỡng). Caption tự đứng được.

## 4. Storyboard đề xuất cho bài (loại "đề xuất + benchmark")

| # | Thành phần | Câu hỏi trả lời | Nguồn dữ liệu |
|---|---|---|---|
| Fig. 1 | Teaser: heatmap 24 điểm nom_h1 vs nom_h8 (cùng thang màu, đánh dấu 3 điểm neo) | Lịch sử action mở rộng vùng bay được tới đâu? | G3 grid |
| Fig. 2 | Pipeline: dữ liệu IDSIA → nhận dạng actuator (d, τ) → env với lịch sử N_H → PPO → đánh giá lưới | Phương pháp gồm những bước nào? Phần mới ở đâu (cam)? | sơ đồ TikZ |
| Fig. 3 | Protocol: sàng lọc (val_p4, seed 0–1) → chốt actor sha256 → xác nhận (test_p4, test_p5, seed 100–104) | So sánh có công bằng, không rò rỉ test? | sơ đồ TikZ |
| Table I | Tham số actuator đo được + điểm neo | Actuator thật và sim khác nhau bao nhiêu? | knowledge base |
| Table II | Kết quả chính G3 + G3b: vùng, completion, 3 điểm neo, rmse (mean ± std, theo seed) | Tốt hơn bao nhiêu? | G3/G3b regions |
| Table III | Kiểm định khóa trước (Δ, CI, n_pos, p_t, p_dấu, p_Holm) | Có ý nghĩa thống kê? | G3/G3b tests |
| Fig. 4 | Vùng bay được theo seed (dot + CI) cho nom_h1 / nom_h8m / nom_h8 | Lợi ích đến từ nội dung lịch sử? | G3b |
| Fig. 5 | Đánh đổi vùng ↔ rmse thật-đo (mỗi điểm 1 seed, cả 4 nhánh) | Giá phải trả là gì? | G3 |
| Fig. 6 (tùy) | Val theo checkpoint của drm (chính xác tăng, góc chậm mất) | Vì sao DR không giải quyết hết? | G2/G3 select_ckpt |
| Algorithm 1 | Protocol staged | Trình tự chính xác | — |

Giới hạn 6–8 trang: Fig. 6 và Table I có thể chuyển phụ lục; Fig. 3 có thể gộp vào Algorithm 1.

## 5. Việc cần sửa ở bộ hình viz_az hiện tại trước khi đưa vào bài

- Đổi bảng màu sang Okabe–Ito theo vai ở trên (hiện mỗi nhánh một màu tùy ý).
- Vẽ đúng độ rộng cột của template (8,5 cm hoặc 17,5 cm), chữ 7–8 pt, xuất PDF.
- Bỏ tiêu đề trong hình (đưa vào caption); nhãn tiếng Anh.
- Heatmap: thêm marker cho điểm neo không chỉ dựa màu đỏ; colorbar có nhãn.
- Tradeoff: chỉ giữ giai đoạn xác nhận (G3), ít legend hơn.
- Viz_az giữ làm báo cáo nội bộ; hình bài báo sinh từ một script riêng.

## 6. Checklist trước khi nộp (rút gọn)

- Tóm tắt có số, không cite; 3–5 keywords; title 8–15 từ, không "novel".
- Không còn ?? / [?]; không overfull hbox.
- Mọi hình/bảng được nhắc theo thứ tự; caption hình dưới, bảng trên.
- Số trong chữ khớp bảng/hình; ký hiệu định nghĩa trước khi dùng.
- References đủ trường, đã mở kiểm từng bài; không dùng "sim-to-real" khi chưa bay thật.
- Khai báo dùng công cụ AI theo chính sách nơi nộp.
- Lưu cùng kho: code, config, kết quả, script sinh bảng/hình (đã có: bundle + ket_qua_g*.zip + viz_az).
