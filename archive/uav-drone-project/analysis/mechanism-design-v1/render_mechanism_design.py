from __future__ import annotations
import argparse
from pathlib import Path
import json
import html

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'mechanism-design')
    a=ap.parse_args();out=a.output_dir;data=json.loads((out/'trajectory-inventory.json').read_text(encoding='utf-8'))
    M=[
      dict(id='M1',name='Đường cong lực đẩy và điều kiện điện áp',group='actuation_static',
        model='f_i(Ω,V); với NanoBench dùng ánh xạ hiệu dụng f_i(PWM,V), không gọi hệ số này là k_F theo RPM.',
        signatures=['gain gia tốc riêng theo lệnh chuẩn hóa','đường cong thrust-per-weight','độ thay đổi gain theo Vbat'],
        inputs=['motor command','actual mechanical rotor speed when available','Vbat when available','state/IMU','mass prior'],
        evidence='IDSIA main có actual rotor speed và gia tốc; NanoBench có PWM/Vbat/IMU/Vicon. k_F riêng cần mass và quy ước gia tốc đúng.',
        identifiability='Có điều kiện; NanoBench không đo RPM nên không tách độc lập PWM→RPM khỏi RPM→force.',
        existing='IDSIA chirp/random/square; NanoBench multisine, linear ramp, đoạn hover của C4.',
        gate='Fit trên calibration flights; kiểm tra range kích thích, residuals và CI theo flight; kiểm tra ngoài flight dùng để fit.'),
      dict(id='M2',name='Động học actuator lên/xuống',group='actuation_dynamic',
        model='Đáp ứng command→rotor đo được; cho phép nonlinear static map và động học bất đối xứng.',
        signatures=['rise/fall response','t63 hoặc bandwidth/phase trong dải được kích thích','residual command→rotor'],
        inputs=['normalized motor command','eRPM with verified conversion','timestamps and preprocessing provenance'],
        evidence='IDSIA dev sample có m1_thrust..m4_thrust và m1_erpm..m4_erpm; main chỉ có actual rotor speed.',
        identifiability='Chỉ gọi effective actuator dynamics cho đến khi tách được mapping, clock/filter và command delay.',
        existing='Dev multisine/random1/random2/square; dùng các phần có lệnh thay đổi đủ mạnh.',
        gate='Xác minh đơn vị, pole pairs, timestamp và resampling. Khi input là actual rotor speed trong replay, bypass actuator để tránh đếm lag hai lần.'),
      dict(id='M3',name='Mô-men yaw / hệ số k_M',group='yaw_dynamics',
        model='τ_z(Ω); nếu J_z không được xác định độc lập thì chỉ nhận dạng gain hiệu dụng k_M/J_z hoặc sweep độ nhạy.',
        signatures=['yaw acceleration gain theo differential Ω²','yaw rate response','cross-axis residuals'],
        inputs=['actual rotor speed','body angular rate','inertia prior','canonical motor geometry/spin signs'],
        evidence='IDSIA có các tín hiệu cần thiết nhưng EDA trước cho hồi quy mô-men yếu. Dev sample có kênh torch_yaw gần trùng thrust, phải audit.',
        identifiability='Yếu/chưa chứng minh; không coi k_M là ground truth đã nhận dạng chỉ vì có RPM.',
        existing='Các đoạn có differential rotor excitation và đủ yaw response; chưa có dedicated yaw sweep được xác minh.',
        gate='Độ kích thích, condition number, CI, độ ổn định khi đổi preprocessing. Xác minh riêng J_z (paper/code đang có chênh lệch).'),
      dict(id='M4',name='Drag theo vận tốc',group='aerodynamics',
        model='Force residual theo relative airspeed; so linear/quadratic hoặc hệ số effective drag-per-mass.',
        signatures=['acceleration residual theo velocity bin','phase/amplitude tracking theo tốc độ','directional drag response'],
        inputs=['position/velocity/orientation','motor input and thrust model','wind context or explicit no-wind assumption'],
        evidence='NanoBench có nhiều tốc độ/quỹ đạo; IDSIA cũng có excitation. Thrust-map error và gió chưa đo có thể lẫn vào drag.',
        identifiability='Có điều kiện; cần thrust model trước và điều kiện bay đủ đa dạng.',
        existing='NanoBench circle/oval/linear ramp để calibration; figure-eight/helix/trefoil làm held-out.',
        gate='Fit trên calibration speed/runs; kiểm tra dự đoán ở hướng/tốc độ chưa fit; báo uncertainty và tương tác với M1.'),
      dict(id='M5',name='Trễ lệnh và trễ quan sát',group='actuation_dynamic',
        model='Dead time d trong command→actuator; clock offset và sensor/resampling delay được ghi riêng.',
        signatures=['group delay theo frequency band','onset delay','command→rotor prediction residual'],
        inputs=['command and actuator timestamps','measured response','known filtering/clock alignment'],
        evidence='Dev có lệnh và rotor response nhưng đã đưa về 100 Hz. Setpoint→position lag của NanoBench còn chứa controller và plant response.',
        identifiability='Thường bị lẫn với M2; nếu không tách được thì báo một nhóm actuator dynamics hiệu dụng.',
        existing='Dev multisine/command transitions; NanoBench dùng chủ yếu để kiểm tra composite closed-loop response.',
        gate='Không dùng lag tracking 540 ms như trễ truyền lệnh. Không tối ưu clock offset trên từng test flight/variant. Merge M2/M5 nếu profile likelihood cho thấy không tách được.'),
      dict(id='M6',name='Ground effect',group='aerodynamics',
        model='Tỷ lệ lift theo h/R ở cùng actual rotor speed và trạng thái gần tĩnh.',
        signatures=['lift ratio vs rotor-to-floor h/R','vertical acceleration residual','hover-command shift by height'],
        inputs=['calibrated propeller-to-ground height','rotor input','attitude/vertical velocity','contact state'],
        evidence='Có các đoạn z thấp trong dữ liệu nhưng chưa có controlled height sweep. Metadata nominal altitude thấp nhất là 0.5 m; nhiều đoạn thấp thuộc takeoff/landing.',
        identifiability='Chưa có cơ sở nhận dạng hệ số thật. Giữ thành sim-only sensitivity hoặc extension cho đến khi có dữ liệu đạt điều kiện.',
        existing='Screen các đoạn thấp để kiểm tra dữ liệu; không tự coi chúng là thí nghiệm ground effect.',
        gate='Cần nhiều h/R ở cùng actuator setting và không contact; tách tiêu chí landing khỏi crash. Nếu không đạt, ô dữ liệu thật là N/A, không phải 0.'),
    ]
    design=dict(status='DESIGN DRAFT; no new parameter fits, fingerprints or tracking policies have been produced',
      objective='Explain cross-simulator policy transfer by interventions on physical mechanisms, test observable consistency on held-out real data, then test targeted randomization.',
      materials=dict(pybullet='Simulator A; optional aero modes need explicit run configuration',
        mujoco='Simulator B; engine comparison only after matching vehicle, actuator, aerodynamic and timing assumptions',
        crazyflow='Simulator C and a mechanism-rich intervention reference; not physical ground truth and not every possible effect is implemented',
        idsia='Separate brushless identification/prediction track; raw dev is auxiliary and signal availability is checked per file',
        nanobench='Brushed calibration and held-out prediction/replay track; controller metadata required for faithful closed-loop replay'),
      hardware_scope='One primary RL vehicle configuration. IDSIA brushless and NanoBench brushed are separate profiles; do not transfer fitted constants between them. Keep P0 native profiles as historical baselines.',
      interventions=M,
      fingerprint=dict(operator='Same feature extractor, units, bandwidth, windows, input trace and valid-signal mask for simulated and measured outputs.',
        context_keys=['vehicle_profile','simulator_or_dataset','version','controller_if_closed_loop','input_interface','trajectory','speed','height','voltage','preprocessing'],
        discrepancy='Compare (feature_sim-feature_real)/scale on mutually valid features; scale is frozen from calibration or a declared physical scale.',
        unavailable='N/A with reason; never replace an unobservable mechanism with zero discrepancy.',
        limitations='A signature is not guaranteed to uniquely identify one physical mechanism. Observational agreement is distinct from an in-simulator intervention effect.'),
      outputs=['trajectory-inventory.json','mechanism-registry.json','future: fingerprint-table with uncertainty/masks',
        'future: per-episode 3x3 transfer results conditioned on mechanism','future: held-out real prediction errors',
        'future: targeted-DR vs uniform-DR vs multi-sim vs no-DR comparison'],
      first_paper=dict(core='3 simulators, 2 datasets in separate hardware tracks, one primary RL profile, fixed PPO, RPM/CTBR, tracking task family, 5-6 candidate mechanisms with identifiability gates',
        ground_effect='Conditional extension, not a mandatory claim of real-data identification',
        existing_P0='Preserve the six hover actors and all metadata; new tracking observations/tasks require new policies.',
        extension_warning='Another single-drone simulator can reuse an adapter contract; multi-drone downwash adds joint state, geometry and evaluation logic, not just a scalar registry row.'),
      experiment_protocol=dict(
        phase1='Validate schema/units/flight provenance; build calibration/validation/test manifests before fitting.',
        phase2='Fit observable mechanisms with uncertainty; run identical excitation traces through simulator and data feature extractors.',
        phase3='Pilot tracking, then baseline 3x3: 3 sources x2 actions x5 training seeds =30 tracking policies for one fixed task distribution.',
        phase4='Freeze policies; paired mechanism sweeps and selected interactions; record source performance and the full target matrix.',
        phase5='Targeted DR, uniform DR, multi-sim and no-DR with equal transition/tuning budgets; 3 leave-one-simulator-out folds; targets remain unmodified.',
        leakage='No held-out target simulator parameters or final real test flights in fitting, scale selection, mechanism selection or DR ranges.',
        statistics='Cluster uncertainty by original flight for data and training seed for policy; preserve paired evaluation initial conditions.',
        claims='Causal effects are demonstrated within controlled simulator interventions. Real-data consistency supports plausibility, not proof of the real-world cause of a policy failure.'),
      proposed_split=dict(status='Family-level recommendation only; exact flight IDs must be frozen after quality/provenance audit',
        idsia='Main train chirp/random/square: fit/validation by original run. Melon is held out, including every dev export of Melon. Raw-to-processed run identities must be verified.',
        nano='Calibration candidates: multisine and selected circle/linear-ramp runs. Validation: different flight groups. Test: held-out figure-eight/helix/trefoil and speed regimes.',
        battery='Only 2 C4 logs exist in this snapshot. Retain valid powered segments with voltage masks; do not discard a whole flight because of invalid post-landing telemetry.',
        duplicate='All byte duplicates share a split. Different Task3 exports are not assumed independent of the root recordings.'),
      implementation_next=['Keep the P0 code/results immutable and record relocated project root via CLI arguments.',
        'Add vehicle profiles and explicit mechanism support/injection registry; current phys fixes are not a fully matched plant.',
        'Implement canonical real/sim trace records and feature extractors with availability masks.',
        'Audit dev command/eRPM units, yaw channel and clocks; implement calibration-only parameter fits.',
        'Implement reference-conditioned tracking and action history; validate shared controller inputs and timing.',
        'Run paired mechanism ablations before a large training campaign; add targeted DR after informative mechanisms survive validation.'])
    (out/'mechanism-registry.json').write_text(json.dumps(design,ensure_ascii=False,indent=2),encoding='utf-8')
    esc=html.escape
    def table(head,rows):
        return '<table><thead><tr>'+''.join('<th>'+esc(str(x))+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table>'
    families=data['nanobench']['groups'];src=data['idsia_dev']['verified_sample']
    rows=[]
    for g in families:
        speeds=set()
        for p in g['metadata_param_variants']:
            if 'speed_mps' in p:speeds.add(float(p['speed_mps']))
            speeds.update(float(v) for v in p.get('speeds_mps',[]))
        rows.append([g['family'],g['csv_files'],g['unique_byte_contents'],g['selected_by_previous_rule'],', '.join(f'{v:g}' for v in sorted(speeds)) or '—',f"{g['actual_duration_min_s']:.1f}–{g['actual_duration_max_s']:.1f}",esc(', '.join(g['examples']))])
    parts=['''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Thiết kế benchmark cơ chế v1</title><style>
body{max-width:1180px;margin:32px auto;padding:0 24px 60px;font:16px/1.55 system-ui,sans-serif;color:#202a38}h1{font-size:29px}h2{margin-top:32px;font-size:22px}h3{margin-top:22px;font-size:18px}table{width:100%;border-collapse:collapse;font-size:13px;margin:16px 0}td,th{padding:8px;border:1px solid #d1dae4;vertical-align:top}th{background:#edf3f8}code{font-size:13px;overflow-wrap:anywhere}a{color:#1759a1}.note{padding:15px;background:#edf6ff;border-left:4px solid #3175ab}.muted{color:#586578}li{margin:6px 0}</style>
<h1>Benchmark chuyển chéo theo cơ chế vật lý — thiết kế v1</h1>
<p class="muted">22/11/2026. Bản thiết kế để review; không thay source, actor P0 hoặc số liệu gốc. Inventory được tính từ file tại D:\\uav-drone-project.</p>
<p class="note"><strong>Giữ nguyên 3 simulator và cả 2 dataset.</strong> Ma trận chuyển chéo vẫn là trục chính. Thêm can thiệp cơ chế và dấu hiệu đáp ứng quan sát được để giải thích thất bại, rồi kiểm chứng cải tiến trên đích để ngoài.</p>
<h2>1. Những điều cần chỉnh trong đề xuất trước khi triển khai</h2>
<ol><li><strong>Không gọi hai dataset là một drone duy nhất.</strong> IDSIA là CF2.1 brushless; NanoBench là brushed. Chọn một cấu hình chính cho chiến dịch RL và giữ track kia để kiểm chứng bổ sung. Các giá trị k_F, k_M, inertia, rotor dynamics không được chuyển thẳng giữa hai track.</li>
<li><strong>Có tín hiệu không đồng nghĩa nhận dạng được từng hằng số.</strong> Main IDSIA có actual rotor speed, không có command-to-rotor pair. Dev có cặp tín hiệu nhưng motor command không phải desired mechanical RPM; cần audit mapping và timing. k_M có thể chỉ hiện ra dưới dạng k_M/J_z.</li>
<li><strong>Ground effect không tự trở thành cơ chế có ground truth.</strong> Dữ liệu hiện có chưa chứng minh controlled height sweep. Giữ ablation trong sim và gate dữ liệu rõ ràng; nếu thiếu quan sát thì ghi N/A.</li>
<li><strong>Tách ba loại kết luận:</strong> khác dấu vân tay, tác động của intervention trong sim, và cải thiện policy trên đích chưa thấy. Chúng liên quan nhưng không thay thế nhau.</li></ol>
<h2>2. Inventory quỹ đạo NanoBench đã đọc từ CSV + YAML</h2>''',
      table(['Trajectory type','CSV','Nội dung khác nhau','Qua rule cũ','Tốc độ mục tiêu (m/s)','Thời lượng log thật (s)','Ví dụ file'],rows),
      '<p>Tổng 107 CSV, 87 nội dung khác nhau. Cột “qua rule cũ” giữ lại kết quả lựa chọn trước (76), không định nghĩa chất lượng hợp lệ cho mọi cơ chế. Tốc độ lấy từ metadata; thời lượng lấy từ timestamp CSV, gồm các pha ngoài phần tracking.</p>',
      '<p>Multisine có 15 thành phần 0.1–5 Hz, biên độ metadata x/y=0.8 m, z=0.35 m. Circle thường r=1 m; Lissajous có biên độ 0.6 m và tỉ lệ tần số 3:2. Geometry/params của từng file được giữ nguyên trong <a href="trajectory-inventory.json">inventory JSON</a>, không suy từ nhãn slow/fast.</p>',
      '<p>Task3 có 28 CSV riêng: 15 trong thư mục Mellinger và 13 PID. Không cộng chúng thành 28 chuyến độc lập ngoài 107 root recordings khi chưa đối chiếu provenance.</p>',
      '<h2>3. IDSIA: quỹ đạo và tín hiệu có thật</h2>',
      table(['Nhánh','Các nhóm file','Vai trò'],[
        ['Main','chirp 4 train; random 4 train; square 4 train; melon 3 test','Dự đoán open-loop với actual rotor speed. Giữ đúng split/cửa sổ.'],
        ['Dev raw/parquets','multisine 4; random1 4; random2 4; square 5; melon 4','21 file index công khai; mới kiểm schema một sample, không coi mọi file đều cùng chất lượng.']]),
      f'<p>Sample dev đã kiểm SHA-256: <code>multisine_20251017_run1.parquet</code>, {src["rows"]} hàng × {len(src["columns"])} cột, bước thời gian 10 ms. Có motor command chuẩn hóa, eRPM và Vbat. Upstream đưa dữ liệu về 100 Hz bằng nearest-neighbor resampling.</p>',
      f'<p>Kênh <code>torch_yaw</code> trùng số với collective <code>thrust</code> ở {100*src["logged_yaw_equals_collective_fraction"]:.2f}% hàng của sample; đây là dấu hiệu phải audit, chưa chứng minh lỗi nào ở mọi file. Không dùng nó như torque ground truth. Quaternion mocap cũng gần như thiếu hoàn toàn trong sample; cần ghi rõ nguồn orientation thay vì mặc định là Vicon.</p>',
      '<h2>4. Sáu ứng viên cơ chế và gate nhận dạng</h2>',
      table(['ID / cơ chế','Dấu hiệu đáp ứng','Dữ liệu / mức nhận dạng','Gate trước khi tuyên bố'],[
        [m['id']+' — '+esc(m['name']),esc('; '.join(m['signatures'])),esc(m['evidence']+' '+m['identifiability']),esc(m['gate'])] for m in M]),
      '<p>Hiệu ứng điện áp nằm trong M1, không đồng nghĩa đã có mô hình pin hoàn chỉnh. M2 và M5 chỉ được xếp hạng độc lập khi tách được động học khỏi dead time; nếu chưa thì dùng một nhóm actuator dynamics hiệu dụng.</p>',
      '<h2>5. “Dấu vân tay chung” phải được định nghĩa thế nào?</h2>',
      '<p>Mỗi cơ chế có một feature extractor áp dụng giống nhau cho trace của sim và trace thật: cùng đơn vị, bandwidth, cửa sổ và điều kiện kích thích. Ví dụ gain thrust-per-weight, rotor rise/fall response, yaw acceleration gain, drag residual theo velocity bin và lift ratio theo h/R.</p>',
      '<p><code>fingerprint_key = vehicle + version + input interface + controller (nếu closed-loop) + trajectory + speed/height/voltage + preprocessing</code>. Không có một cột Crazyflow hoặc “thật” chung cho mọi phần cứng và controller.</p>',
      '<p>Sai khác feature được chia cho scale đã cố định từ calibration hoặc scale vật lý. So trên giao của các tín hiệu hợp lệ; ô thiếu là N/A và có lý do. Không tối ưu alignment trên từng test flight, không gán missing feature thành 0.</p>',
      '<p>Giữ thêm MAE_p/v/R/omega theo horizon để chấm prediction fidelity. Dấu vân tay dùng để giải thích, không thay thế success/trajectory errors của policy.</p>',
      '<h2>6. Quy trình thực nghiệm nối được cơ chế với transfer</h2>',
      '''<ol><li><strong>Calibration:</strong> chọn flight groups, kiểm đơn vị và preprocessing; fit các cơ chế quan sát được, lưu confidence intervals. Melon và các final NanoBench test flights không được dùng để fit hoặc chọn dải DR.</li>
      <li><strong>Tracking baseline:</strong> giữ P0 làm mốc hover, thêm reference-conditioned tracking và action history khi cần. Train 3 sim × 2 action × 5 seed = 30 tracking policy cho một task distribution cố định.</li>
      <li><strong>Intervention:</strong> freeze policy; bật/tắt hoặc sweep một cơ chế với cùng initial conditions và cùng nuisance parameters; kiểm thêm một số cặp tương tác. Tránh đặt cả actuator lag lên actual RPM đã đo trong IDSIA replay.</li>
      <li><strong>Real-data check:</strong> xem intervention có làm feature/prediction gần log thật hơn không. NanoBench có thể replay open-loop bằng PWM/Vbat nếu actuator mapping đủ kiểm chứng; closed-loop chỉ trên subset biết controller/gain/timing.</li>
      <li><strong>Improvement:</strong> dùng kết quả calibration để thiết kế targeted DR; so no-DR, uniform DR và multi-sim với cùng ngân sách. Train trên 2 simulator, test simulator thứ ba giữ nguyên, quay vòng 3 folds.</li>
      <li><strong>Reporting:</strong> CI theo training seed/flight group, bảng worst-condition, success/crash, tracking error, saturation và compute. Không chỉ báo một điểm trung bình.</li></ol>''',
      '<p class="note">Chỉ ra nguyên nhân trong sim cần intervention có kiểm soát. Feature gần dữ liệu thật hỗ trợ tính hợp lý vật lý, chưa chứng minh nguyên nhân của thất bại policy trên drone thật. Hai simulator giống nhau hơn cũng chưa đủ: cả hai có thể cùng sai so với dữ liệu thật.</p>',
      '<h2>7. Phạm vi paper đầu và khả năng mở rộng</h2>',
      '<p>Giữ 3 sim, 2 dataset theo track phần cứng riêng, một profile RL chính, PPO, RPM/CTBR và tracking. Có 5–6 cơ chế ứng viên nhưng chỉ claim nhận dạng thực nghiệm với các cơ chế qua gate. Ground effect, multi-drone, MPC/SAC và drone mới là extension có yêu cầu dữ liệu/interface riêng.</p>',
      '<p>Cặp PyBullet↔MuJoCo chỉ là đối chứng engine khi đã matched mass, inertia, force/torque laws, actuator dynamics, aero assumptions, gravity và timing. <code>phys</code> hiện tại là một tập sửa có tên, chưa đồng nghĩa fully matched plant. DYN↔DYN là kiểm phương trình/adapter, không phải đối chứng Bullet↔MuJoCo.</p>',
      '<p>Thêm simulator đơn drone có thể tái dùng adapter/trace/feature contract. Downwash cần joint state và geometry nhiều drone; thêm data cần unit/provenance/identifiability audit. Khung mở rộng được nhưng không phải mọi extension chỉ là thêm một dòng.</p>',
      '<h2>8. Đầu ra và việc tiếp theo</h2>',
      '<p><a href="mechanism-registry.json">mechanism-registry.json</a>: schema cơ chế, tín hiệu yêu cầu, gate và protocol. <a href="trajectory-inventory.json">trajectory-inventory.json</a>: params, timestamp stats, file hashes và các nhóm dữ liệu. Chưa tạo parameter fits, fingerprint measurements hoặc policy tracking mới.</p>',
      '<ol>'+''.join('<li>'+esc(x)+'</li>' for x in design['implementation_next'])+'</ol>',
      '<p class="muted">Nguồn: NanoBench @934a1ab; IDSIA main @2d921b5, dev @f17f6b3. Git LFS SHA-256 của sample đã được đối chiếu. Tham khảo <a href="https://github.com/idsia-robotics/nanodrone-sysid-benchmark/blob/f17f6b3/utils/topic_utils.py">topic_utils.py</a> và <a href="https://github.com/idsia-robotics/nanodrone-sysid-benchmark/blob/f17f6b3/processing/bag_to_csv.py">bag_to_csv.py</a> cho command/eRPM và resampling.</p></html>']
    (out/'MECHANISM_DESIGN_V1.html').write_text('\n'.join(parts),encoding='utf-8')
    print('Wrote mechanism-registry.json and MECHANISM_DESIGN_V1.html')

if __name__=='__main__':main()
