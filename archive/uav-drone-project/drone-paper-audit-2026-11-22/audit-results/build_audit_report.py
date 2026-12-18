from __future__ import annotations
import html
import importlib.metadata
import json
import math
from pathlib import Path
import platform

D = Path(__file__).parent
if D.name != 'audit-results':
    D = D / 'audit-evidence'
R = Path(r'C:\Users\Admin\Downloads\drone-paper-audit-2026-11-22')
P = R / 'archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim'
O = P.parent / 'outputs'
load = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
S, I, N = (load(D / n) for n in ('static.json','idsia-independent.json','nanobench-independent.json'))
runtime = {s:load(D / f'runtime-{s}.json') for s in ('mj','cf')}
lag = load(D / 'lag-diagnostic.json')
G = load(O / 'g1_results.json')
e = html.escape
def table(headers, rows):
    return '<table><thead><tr>'+''.join('<th>'+e(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
def code(path,line=None):
    rel='../archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim/'+path
    return f'<a href="{rel}"><code>{e(path)}'+(f':{line}' if line else '')+'</code></a>'

runs=[]
for name, audit in sorted(S['runs'].items()):
    res=load(O/'runs'/name/'result.json')['result']
    runs.append([e(name),f"{res['steps']:,}",f"{100*res['val']['success']:.0f}% / {res['val']['n']}",f"{res['val']['rmse_median']*1000:.2f}",f"{res['steps_per_s_overall']:.1f}",f"{audit['checkpoint_actor_max_difference']:.0f}"])
runtime_rows=[]
for sim,r in runtime.items():
    for action,v in r['own_validation'].items():
        runtime_rows.append([sim,action,v['aggregate']['n'],f"{100*v['aggregate']['success']:.0f}%",f"{v['max_rmse_difference']:.3g} m"])

findings=[
 ('F01','Cần sửa trước phép thử 50 Hz',code('experiments/evaluate.py',25),
  'Evaluator cố định thời gian bằng số bước/100 và yêu cầu ít nhất 1000 bước để thành công. Một episode 10 giây ở 50 Hz chỉ có 500 bước. Audit dựng trường hợp bám chính xác, không crash, vẫn nhận success=False.',
  'Lưu policy_freq hoặc dt thực vào env; dùng dt đó cho timestamp, dùng env.max_steps cho độ dài episode và cửa sổ 2 giây cuối. Thêm phép kiểm tra lý tưởng ở cả 50/100 Hz. P0 hiện tại ở 100 Hz không bị lỗi này.'),
 ('F02','Giới hạn diễn giải transfer',code('envs/xsim_gym.py',78),
  'Với src-calib RPM, PyBullet chỉ cho 11574.74–17362.12 RPM; Crazyflow cần khoảng 19217.21 RPM để hover. Lực đẩy tối đa ở đích chỉ bằng 0.8050 lần trọng lượng. Do đó ô pyb→cf/src đã có giới hạn điều khiển đủ để giải thích thất bại, chưa cần giả thuyết motor lag.',
  'Giữ kết quả src-calib nhưng gắn cờ action-envelope feasibility. Phân tích độ nhạy vật lý trên tập cấu hình có điểm hover khả thi; báo riêng src/tgt calibration và cấu hình matched. Không quy mọi ô crash cho motor lag.'),
 ('F03','Giả định deployment cần công bố',code('envs/xsim_gym.py',49)+'; '+code('xsim_core/controllers/rate.py',28),
  'CTBR luôn dùng dấu yaw của plant đích trong mixer, kể cả src-calib. RPM truyền trực tiếp lệnh từng motor. Kết quả CTBR chịu được chirality vì vậy bao gồm lợi ích của mixer biết cấu hình đích.',
  'Đây là lựa chọn hợp lệ cho firmware biết khung drone, không phải lỗi triển khai. Gọi rõ vehicle-aware controller transfer; chỉ gọi strict frozen-source transfer khi đóng băng toàn bộ phần đó. Chốt lựa chọn trước P1.'),
 ('F04','Cần sửa diễn giải paper','Notebook 07, mục 13',
  'Câu “Paper Crazyflow chỉ đánh giá controller cổ điển” không đúng với bản v3 đã đọc. Paper có PPO, BPTT, điều khiển rotor và triển khai trên drone thật. Table 1 riêng nó dùng controller cổ điển để đo sim-to-real gap.',
  'Pin phiên bản paper. Tách Table 1 (paired sim-real RMS), trajectory-tracking RL ngoài đời, và P0 hover trong sim thành các hạng mục khác nhau. Không so mm hoặc thời gian giữa những hạng mục khác điều kiện.'),
 ('F05','Cần định nghĩa lại RMSE khi crash',code('experiments/evaluate.py',28),
  'Episode crash trước 5 giây có RMSE NaN và bị nanmedian bỏ qua; crash sau 5 giây được tính trên đoạn ngắn hơn 5–10 giây. Audit có episode crash ở bước 600 vẫn nhận RMSE=0. Điều này không thay đổi success/crash, nhưng làm RMSE giữa các ô không cùng horizon.',
  'Báo full-horizon RMSE cho các episode hoàn tất cùng với coverage, failure rate và time-to-failure. Nếu cần điểm số cho mọi episode, định nghĩa trước một failure-aware metric. Giữ kết quả từng điều kiện đầu khi xeval, không chỉ aggregate.'),
 ('F06','Công thức budget bị thấp','Notebook 06 mục 5; notebook 07 mục 9',
  'Ngân sách dùng số bước chia trung bình cộng SPS của RPM/CTBR. Thời gian đúng là tổng steps_i/SPS_i. Với artifact hiện tại, P1 30 run ×2M là khoảng 42.59 giờ train; công thức notebook cho khoảng 38.8 giờ. Riêng Crazyflow là 18.17 giờ thay vì 14.6.',
  'Tính riêng từng simulator/action rồi cộng thời gian. Cộng thêm eval, khởi tạo và dự phòng. DummyVecEnv chạy các env tuần tự; thêm CPU core không tự bảo đảm tăng tốc tuyến tính. Đây là ước lượng từ P0, không phải cam kết wall time.'),
 ('F07','Guard của cổng G1 chưa nghiêm',code('tests/g1.py',247),
  'Khi thiếu simulator, G1 có thể trả PASS một phần và CLI vẫn exit 0 nếu không có dòng sai dự đoán. Notebook chỉ assert not_as_expected=0. Trong artifact hiện tại cả ba simulator đều có mặt; không có bằng chứng P0 đã bỏ qua simulator.',
  'Với full campaign, yêu cầu sims={pyb:true,mj:true,cf:true}, đủ các test bắt buộc và gate_G1 đúng bằng PASS. Phân biệt 85 passed với 94 as_expected. Ngưỡng dt-convergence đã được điều chỉnh ở P0; giữ lịch sử đó và đóng băng trước phép thử xác nhận.'),
 ('F08','Provenance khi resume',code('experiments/run_train.py',74),
  'Run ID không chứa engine; config bị ghi trước khi load checkpoint và không kiểm tra hash code/controller/params. Thay engine hoặc code rồi resume có thể tạo run pha trộn. Với bundle hiện tại, code nhúng trong notebook và code archive khớp byte-for-byte; actor của cả sáu checkpoint cũng khớp NPZ chính xác.',
  'Lưu và so sánh immutable fingerprint khi resume: full Git SHA, project hash, params/phys_mods, action/controller, frequency, PPO config và normalization. Thay đổi quan trọng phải tạo run mới; lưu version của PyBullet thay vì chỉ “ok”.'),
 ('F09','Nhãn chất lượng dữ liệu cần tách','Notebook 01, mục 7',
  'Audit xác nhận 107 CSV, 87 nội dung khác nhau, 20 bản trùng và 76 chuyến theo đúng rule hiện tại. Tuy nhiên EKF lệch Vicon không tự chứng minh Vicon hoặc dữ liệu động lực học hỏng. Ba file trefoil liên quan cũng có PWM ngoài miền; đó là lý do độc lập phải kiểm tra đầu vào motor, không phải chứng minh mọi tín hiệu đều hỏng.',
  'Dùng mask theo tín hiệu/task. Giữ lỗi estimator khi đánh giá Task 3; phân đoạn dữ liệu pin thay vì tự động bỏ cả chuyến. 76 là số được chọn theo rule dự án, không phải official split mới của paper.'),
 ('F10','Bằng chứng còn thiếu cho mức paper','IDSIA/NanoBench replay; P1',
  'Naive IDSIA đã tái lập, nhưng chưa có bảng open-loop error của chính ba simulator trên IDSIA, cũng chưa có paired closed-loop NanoBench replay. P0 chỉ có một training seed, task hover, 10–20 điều kiện đầu validation. Đây đúng là pilot, chưa phải đánh giá xác nhận hay kiểm chứng sim-to-real policy.',
  'Hoàn tất evaluator và feasibility trước; chạy replay mô hình theo phần cứng đúng, giữ raw timestamp làm kết quả chính. Sau đó mở tracking và nhiều seed. Không cần xem hover 150k thành công là thất bại chỉ vì paper khác dùng task khó hơn.'),
 ('F11','Thiếu thành phần đóng gói upstream','NanoBench @934a1ab, benchmarks/task1_sysid',
  'Task 1 được commit dưới dạng gitlink 1038275426ba41135ac35afb1d8597c757b032b0 nhưng thiếu .gitmodules. Đã tìm được commit đó thuộc repo IDSIA công khai và phục hồi code đúng SHA. Tuy nhiên tại commit này không có run_nanobench_sysid.py mà README NanoBench hướng dẫn chạy; đây là code IDSIA cũ, không phải bộ wrapper NanoBench đầy đủ.',
  'Ghi rõ baseline Task 1 chưa tái lập được bằng đúng hướng dẫn phát hành. Nếu cần so Task 1, phải có script chuyển đổi/split/wrapper tương ứng hoặc tự cài lại và công bố khác biệt. Điều này không ngăn dùng CSV NanoBench cho benchmark độc lập, và không phải lỗi implementation ba simulator của dự án.'),
]

parts=['''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Audit drone cross-simulator — 22/11/2026</title>
<style>body{max-width:1100px;margin:36px auto;padding:0 24px 60px;font:16px/1.55 system-ui,sans-serif;color:#1b2431}h1{font-size:29px}h2{margin-top:34px;font-size:22px}h3{margin-top:24px;font-size:18px}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{text-align:left;border:1px solid #d5dce6;padding:9px;vertical-align:top}th{background:#edf2f8}code{font-size:13px;overflow-wrap:anywhere}a{color:#1458a0}.note{background:#eef5fc;padding:16px;border-left:4px solid #2b6eb3}.muted{color:#596577}li{margin:7px 0}@media print{body{max-width:none;margin:12px}table{font-size:11px}h2,h3{break-after:avoid}}</style>
<h1>Kiểm chứng dự án drone cross-simulator</h1><p class="muted">Ngày 22/11/2026. Snapshot gốc được bảo toàn; audit không sửa implementation, notebook hay kết quả gốc.</p>
<p class="note"><strong>Kết luận:</strong> Dự án đã có implementation và PPO pilot thật trên cả ba simulator. Artifact nhất quán, một phần quan trọng đã tái chạy độc lập thành công. Chưa có đủ điều kiện để khẳng định ngang hoặc hơn các thực nghiệm paper; vẫn có lỗi evaluator và các giả định cần chốt trước chiến dịch nhiều seed.</p>
<h2>1. Phạm vi và mức bằng chứng</h2>
<ul><li>Đọc các notebook cập nhật 01–07, blueprint, hai phiên bản package và các ZIP output.</li><li>Clone năm repo chính ở đúng commit, thêm repo thí nghiệm Crazyflow; tải năm PDF paper. Manifest SHA-256 của file người dùng và full SHA upstream nằm ở thư mục gốc.</li><li>Phân tích cú pháp 22 file Python; so code trong payload notebook với bundle; đọc checkpoint tensor bằng allowlist, không chạy pickle tùy ý.</li><li>Tái tính IDSIA từ CSV và kiểm tra lựa chọn NanoBench từ dữ liệu đã clone.</li><li>Chạy mới các kiểm tra vật lý được chọn trên MuJoCo/Crazyflow, và 3 điều kiện đầu cho mỗi trong 4 policy tương ứng; làm thêm chẩn đoán lag trên một plant cố định.</li><li><strong>Giới hạn:</strong> Chưa tái chạy engine PyBullet tại Windows này; thiếu wheel thích hợp. Đối với PyBullet, bằng chứng gồm source, output, log, checkpoint và actor. Chưa train lại PPO, chưa tái lập các chuyến bay thật trong paper.</li></ul>
<h2>2. Sáu run P0 có trong artifact</h2>''',table(['Run','Bước','Success / episode','Median RMSE (mm)','Bước policy/s','Sai khác actor checkpoint–NPZ'],runs),
 '<p>Các run có 151072 hoặc 151552 bước là do ranh giới rollout/resume; không coi khác biệt nhỏ này là lỗi. Success ở đây là trên validation của một policy seed 0, không phải tỷ lệ thành công tổng quát đã được xác nhận.</p>',
 '<h2>3. Tái chạy độc lập</h2>',table(['Simulator','Action','Episode','Success','Sai khác RMSE lớn nhất so cùng episode đã lưu'],runtime_rows),
 f'<p>G1 được chọn: MuJoCo {sum(x["as_expected"] for x in runtime["mj"]["g1"])}/{len(runtime["mj"]["g1"])} đúng dự đoán; Crazyflow {sum(x["as_expected"] for x in runtime["cf"]["g1"])}/{len(runtime["cf"]["g1"])}. Đây là subset, không phải chạy mới toàn bộ 94 dòng. Artifact gốc có {len(G["rows"])} dòng as_expected, {sum(x["passed"] for x in G["rows"])} dòng passed; expected failures được công khai.</p>',
 f'<p>Naive IDSIA tại h=50: vị trí <strong>{I["upstream"]["50"]["p"]:.10f} m</strong> so paper 0.6797 m; cộng dồn h=1…50 <strong>{I["cumulative"]["p"]:.10f} m</strong>. Sai khác tương đối lớn nhất với các số đã làm tròn trong paper là {I["max_relative_difference"]*100:.3f}%. Bản tính sạch không nối qua ranh giới run cho h=50 là {I["clean"]["50"]["p"]:.10f} m. Không trộn hai protocol khi so mô hình.</p>',
 '<h2>4. So với paper: phép nào thực sự so được?</h2>',
 table(['Paper','Kết quả đang có','Kết luận'],[
 ['IDSIA SysID', 'Naive h=50 khớp 0.6797 m; chưa chạy replay của ba simulator.', 'Đã tái lập một baseline giao thức; chưa chứng minh simulator đạt Physics 0.1269 m.'],
 ['MuJoCo-Drones-Gym v1', 'Paper: mean error 7 mm, peak 35 mm trên vòng YZ R=0.3 m, T=8 s, SE(3). B2 dự án: vòng ngang R=1 m, v=0.5 m/s, Mellinger, RMSE khoảng 153 mm.', 'Khác task, controller và mean-vs-RMSE. Không kết luận kém 22 lần. Không tìm thấy implementation SE(3) bằng tìm kiếm toàn bộ Python ở commit 664e736; cần protocol/script tương ứng trước khi tái lập số 7 mm.'],
 ['Crazyflow v3, Table 1', 'Các số 18.3/60.0/10.5/20.6 mm là RMS giữa sim và chuyến bay thật đã ghép cặp, 5 flight, lấy vòng thứ hai. B2 19.6 mm là tracking error trong sim.', 'Số trong notebook 07 trích đúng, nhưng không phải cùng đại lượng với B2 hay P0.'],
 ['Crazyflow v3, RL', 'Paper có PPO/BPTT và policy rotor triển khai ngoài đời. P0 của dự án là hover trong sim, SB3/CPU, một seed.', 'Chưa có thí nghiệm đối sánh. Sửa câu paper chỉ có controller cổ điển.'],
 ['gym-pybullet-drones IROS 2021', 'Repo đang dùng là bản refactor mới; README chỉ rõ code gốc ở branch paper/master.', 'Không coi việc chạy thành công commit hiện tại là tái lập bảng thực nghiệm 2021.'],
 ['NanoBench', 'Đã xác minh inventory, duplicate và rule chọn dữ liệu. Chưa có Task 1/2/3 được tái lập đầy đủ trong project.', 'Dùng làm nguồn benchmark có cơ sở; chưa có điểm simulator tương đương paper.']]),
 '<p>Nguồn đã đọc trực tiếp: <a href="../papers/crazyflow-2606.01478v3.pdf">Crazyflow v3, Table 1 và phần RL</a>; <a href="../papers/mujoco-2606.08039v1.pdf">MuJoCo v1, mục 4.2.3/Figure 8</a>; <a href="https://arxiv.org/html/2512.14450">IDSIA</a>; <a href="https://arxiv.org/html/2603.09908">NanoBench</a>; <a href="https://github.com/utiasDSL/gym-pybullet-drones/blob/781e434/README.md">PyBullet README ở commit dùng</a>.</p>',
 '<h2>5. Những phát hiện cần sửa hoặc báo cáo rõ</h2>']
for ident,level,location,observation,fix in findings:
    parts += [f'<h3>{ident} — {e(level)}</h3><p>{location}</p><p>{e(observation)}</p><p><strong>Hành động:</strong> {e(fix)}</p>']

lagrows=[]
for row in lag['rows']:
    lagrows.append([row['src'],row['action'],f"{row['tau_up']*1000:.0f}/{row['tau_down']*1000:.0f}",f"{100*row['success']:.0f}%",f"{100*row['crash']:.0f}%",'—' if not math.isfinite(row['rmse_median']) else f"{row['rmse_median']*1000:.1f}"])
parts += ['<h2>6. Chẩn đoán lag độc lập: có bằng chứng thật cho giả thuyết</h2>',
 '<p>Giữ cùng plant MuJoCo phys, target calibration, policy đã lưu và ba điều kiện đầu validation; chỉ thêm bộ lọc rotor bậc nhất bất đối xứng ở 500 Hz. Không train lại policy, không chỉnh gain. Bộ lọc này là chẩn đoán, không mô phỏng đầy đủ motor phi tuyến của Crazyflow.</p>',
 table(['Policy train ở','Action','Lag up/down (ms)','Success (3 episode)','Crash','Median RMSE (mm)'],lagrows),
 '<p>Với cả RPM và CTBR, policy train ở PyBullet thành công khi không thêm lag nhưng crash cả ba trường hợp ở 136/100 ms; policy train ở Crazyflow vẫn thành công trên cùng plant ở cả ba mức lag. Đây là bằng chứng thăm dò cho độ nhạy và bất đối xứng, không chứng minh lag là nguyên nhân duy nhất của mọi ô transfer. Ở 50 ms, PyBullet/CTBR không crash nhưng không đạt ngưỡng success, nên cần báo cả hai metric.</p>',
 '<h2>7. Những điểm đã làm đúng và không nên làm lại vô ích</h2>',
 '<ul><li>Ba simulator, hai action và policy 22 chiều đã được đưa vào một interface chạy được; không còn là các notebook EDA rời nhau.</li><li>Đã tách conv/phys, src/tgt calibration và ghi rõ can thiệp yaw; giữ các nhãn này.</li><li>Đã sửa lỗi làm tròn hằng số ở notebook mới. Không giữ lỗi cũ trong danh sách lỗi hiện tại.</li><li>IDSIA đã phân biệt protocol gốc có nối qua ranh giới run và bản sạch. Tính lại độc lập xác nhận các số được lưu.</li><li>Actor trong sáu NPZ khớp chính xác tensor actor của final.zip; normalization nằm cùng policy. Không tìm thấy bằng chứng model/export bị lẫn.</li><li>G1 đã có các kiểm tra engine thực, reset/timing và DYN pair được mô tả đúng là kiểm tra adapter. Đánh giá trước dựa trên blueprint cũ không còn áp dụng cho phần này.</li>',
 f'<li>Lỗi quaternion upstream MuJoCo DYN là có thật: với q ban đầu identity, omega=(2,1,4) rad/s, dt=1 ms trong 0.5 s, phép kiểm tra độc lập cho sai lệch hướng {S["mujoco_upstream_quaternion_error_deg"]:.3f}°. Đây là kịch bản khác số 147° trong README nên không so trực tiếp hai con số. P0 dùng MJC, do đó lỗi DYN không tự làm mất giá trị P0.</li></ul>',
 '<h2>8. Thứ tự sửa được đề nghị</h2>',
 '<ol><li>Sửa evaluator frequency/horizon và policy metrics khi crash; giữ per-episode output trong xeval.</li><li>Đóng băng các điều kiện transfer: strict source, vehicle-aware hay target calibrated. Thêm action-feasibility mask và matched-plant control.</li><li>Sửa mô tả paper Crazyflow, công thức budget, guard G1 và resume fingerprint.</li><li>Chạy lại các phép đánh giá bị thay đổi metric; không mặc định train lại sáu actor đang nhất quán.</li><li>Hoàn thành replay IDSIA bằng actual rotor speeds; không đặt thêm lag trên tín hiệu đã đo. NanoBench chỉ replay các log có controller metadata đủ, alignment cố định từ calibration.</li><li>Thực hiện tracking và nhiều seed sau khi khóa protocol. Hover đã bão hòa trên validation; tăng tất cả run lên 2M trước các sửa này ít giúp giải quyết câu hỏi khoa học.</li></ol>',
 '<h2>9. Dữ liệu kiểm chứng đi kèm</h2>',
 '<p><code>static.json</code>: checkpoint/actor, envelope, phản ví dụ metrics, ngân sách. <code>runtime-mj.json</code> và <code>runtime-cf.json</code>: test mới và từng episode. <code>idsia-independent.json</code>, <code>nanobench-independent.json</code>: audit dữ liệu. <code>lag-diagnostic.json</code>: mọi điều kiện chẩn đoán lag. <code>independent_audit.py</code>: mã chạy kiểm chứng. <code>runtime-versions.json</code>: phiên bản tại máy audit.</p>',
 '<p class="muted">Không gán điểm số chủ quan cho dự án. Phán quyết là theo từng bằng chứng: P0 chạy được và nhất quán; có tín hiệu nghiên cứu đáng theo; đối sánh paper và bằng chứng sim-to-real còn thiếu; evaluator cần sửa trước mở rộng.</p></html>']
(D/'AUDIT_REPORT.html').write_text('\n'.join(parts),encoding='utf-8')
versions={'python':platform.python_version(),'platform':platform.platform(),'packages':{}}
for name in ['numpy','scipy','mujoco','gymnasium','jax','jaxlib','crazyflow','flax','transforms3d','pypdf','pymupdf']:
    try:versions['packages'][name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:versions['packages'][name]=None
versions['notes']='PyBullet engine not rerun in this Windows audit. Original Colab versions are in the user output summary.'
(D/'runtime-versions.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')
(D/'findings.json').write_text(json.dumps([dict(id=i,severity=s,location=l,observation=o,action=f) for i,s,l,o,f in findings],ensure_ascii=False,indent=2),encoding='utf-8')
print('Wrote AUDIT_REPORT.html, findings.json, runtime-versions.json')
