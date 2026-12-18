# Bản đồ `D:\uav-drone-project` theo định hướng mới (07/12/2026)

Định hướng: `dinh-huong/DINH_HUONG_LAI_v2_07-12.md`. Không xóa hay di chuyển file nào; bảng này chỉ ghi vai trò của từng thư mục.

## Dùng trực tiếp cho vòng tới

| Thư mục | Nội dung | Vai trò |
|---|---|---|
| `drone-xsim-v5/` | Code hiện hành (adapter 3 sim, env, PPO, eval, stats, drive_io, test) | **Nền cho G0**: thêm lịch sử action, lưới actuator, cổng khả thi. Bản v3, v4 chỉ để đối chiếu |
| `e4-xe-b/` | Protocol v1 → v1.3.1, mọi kết quả Colab E4 (P0, P0b, P1E, bổ sung, Q5, P3/E3), EDA v1 | Baseline cho vòng tới (P1 nominal, DR-chung, oracle, Mellinger) và phần 3–4 của bài |
| `dinh-huong/` | Bản định hướng lại | Mục tiêu hiện hành |

## Bằng chứng cho phần 1–2 của bài (dữ liệu thật, dấu vân tay simulator)

| Thư mục | Nội dung | Vai trò |
|---|---|---|
| `knowledge-base/` | Notebook dữ liệu IDSIA, NanoBench; đo 3 simulator; atlas | Số đo actuator (trễ 10 ms, τ 30 ms), drag, J_r |
| `i0-xe-b/` | Kiểm plant xe B (v1, v2, v2_1), profile_B_v0.yaml, bản đồ main↔raw IDSIA | Tham số xe B dùng trong mọi run |
| `replay-xe-b/` (v1, v2) | Replay melon và sim–sim | Kết quả 0,108 m so với 0,1119 (phys+res IDSIA) |
| `e1-data-traces/` | Vết dữ liệu E1, g2_results_v4 | Đối chiếu sim với dữ liệu |
| `drag-xe-b/v1` | Thử drag | Báo cáo phụ (drag không phải hướng chính) |
| `analysis/mechanism-design-v1` | Thiết kế cơ chế | Tham khảo |

## Lịch sử (giữ, không dùng tiếp)

| Thư mục / file | Ghi chú |
|---|---|
| `train-pilot-xe-b/` (v1, v2), `track-xe-b/v1` | Pilot trước E4; thất bại step đã ghi nhận |
| `drone-xsim-v3/`, `drone-xsim-v4/`, `drone-xsim.zip`, `drone-xsim_nb06_2026-11-22.zip` | Code cũ |
| `lich_su/` | Bản cũ trước v4 |
| Ở gốc: `01`–`07_*.ipynb`, `nb04/05/06_outputs*.zip`, `smoke_test_5_materials.ipynb` | Notebook khảo sát 22/11; có bản trùng tên "(1)", "(2)" |
| Ở gốc: 2 file `.docx`, `DRONE_RL_*.md`, `drone-rl-ai-research-project-blueprint.md` | Kế hoạch cũ (RQ1–RQ4), đã thay bằng `dinh-huong/` |

## Tài liệu tham khảo

| Thư mục | Ghi chú |
|---|---|
| `drone-paper-audit-2026-11-22/` (313 MB, lớn nhất) | Paper, repo upstream, kết quả audit. Cần cho phần so sánh với paper khi viết |

## Gợi ý dọn (bạn làm tay nếu muốn)
- Chuyển các notebook/zip/docx lẻ ở gốc vào `lich_su/goc_22-11/`.
- Bản trùng tên "(1)", "(2)": giữ bản mới nhất, chuyển bản còn lại vào `lich_su/`.
