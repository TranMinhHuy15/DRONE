# Knowledge base, lượt v4 (23/11/2026)

Lượt này được tạo sau review ngày 23/11. Lượt Colab v3 (ở `..\`, gồm `ket_qua_g1_va_kb_sim.zip`, `da_chay\`, `*_outputs\`) được giữ nguyên làm bằng chứng lịch sử. Kết quả v4 nằm riêng trong thư mục này.

## Chạy

1. Upload `chay_g1_va_kb_sim.ipynb` (bản trong thư mục này) lên Colab, rồi chọn Runtime → Run all. Chạy trên CPU là đủ, mất khoảng 30–50 phút.
2. Notebook tự tải về file `ket_qua_v4-2026-11-23.zip`. Giải nén file đó vào chính thư mục này.

Runner chạy hai phần:
- **Phần A:** test_step1, test_feedback (regression của review), test_trace, G1 đủ 3 sim (bắt buộc đủ 4 tầng parity), và parity.
- **Phần B:** chạy cả 6 notebook KB trong cùng một thư mục, với cùng `KB_VERSION`. Gồm 2 notebook dữ liệu, 3 notebook sim và atlas. Atlas chỉ đọc bộ kết quả này và ghi bảng provenance (sha256, phiên bản, `fit_policy`).

## Đã đổi so với v3

- **Dữ liệu thật:** chỉ fit trên calibration (NanoBench) hoặc train (IDSIA). Validation/test chỉ dùng để kiểm và được báo riêng.
- **M2 tách thành ba feature:**
  - M2a: lệnh → RPM. So được giữa IDSIA và Crazyflow.
  - M2b: lệnh → lực đẩy thân. Chỉ có ở sim.
  - M2c: lệnh → gia tốc góc. Chỉ có ở NanoBench.
- **Không còn số gõ tay:** notebook sim không chứa số dữ liệu thật, và atlas không có fallback. Ô nào thiếu thì ghi N/A kèm lý do.

## Kiểm đạt khi

- `gate_G1 = PASS`, cùng `test_step1`, `test_feedback`, `test_trace` và parity đều đúng.
- Cả 6 notebook chạy 0 lỗi.
- Bảng `kb_atlas_outputs/table_provenance.csv` đủ 5 nguồn, cùng `kb_version = v4-2026-11-23`.
