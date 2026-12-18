| Nhóm | Kiểm | Kết quả | Thời gian | Dòng cuối |
|---|---|---|---|---|
| D | D1_idsia_loader | PASS | 6.8 s | 19/19 PASS |
| D | D2_g2 | PASS | 25.6 s | {"gate_G2": "PASS", "mandatory_passed": 11, "mandatory_total": 11, "traces": 102, "raw_merged": true} |
| D | D3_actuator | PASS | 1.0 s | A3_clip PASS {'ok': True, 'gate_on': 'fit + val + raw_only_fit (đo VÀ dự đoán từ lệnh)', 'meas_over_dev': 0, 'pred_over_dev': 0, 'meas_over_test_report_only': 0, 'pred_over_test_report_only': 0, 'rpm_ |
| R | R1_step1 | PASS | 0.1 s | 18/18 PASS |
| R | R2_feedback | PASS | 0.6 s | 24/24 PASS |
| R | R3_trace_pyb | PASS | 0.9 s | PASS trace từ pyb qua validate [] |
| G1 | G1_adapter | PASS | 2.8 s | {"rows": 36, "passed": 34, "as_expected": 36, "not_as_expected": 0, "missing_mandatory": [], "sims": {"pyb": true, "mj": false, "cf": false}, "require_all": false, "gate_G1": "PASS-PARTIAL"} |
| I0 | I0a_plant_K1_K7_drag_both | PASS | 1.1 s | GATE: PASS  8/8 đạt, skip 0 |
| I0 | I0b_mutation | PASS | 0.4 s | GATE mutation: PASS  10/10, skip 0 |
| RP | RP1_replay_unit | PASS | 3.3 s | R3_split_scope PASS {'counts_without_test': {'fit': 9, 'val': 3}, 'blocked_without_test': [], 'blocked_with_test': [{'flight': 'melon_20251017_run1', 'split': 'test'}]} |
| T | T1_track_env | PASS | 6.7 s | GATE track_env: PASS  8/8, skip 0 |
| T | T2_track_baseline | PASS | 86.6 s | GATE baseline: ĐẠT 16/16, skip 0, lỗi 0, rơi ở chế độ bắt buộc: 0 |
