from pathlib import Path
import json
import math

BASE=Path(r'C:\Users\Admin\Downloads\drone-paper-audit-2026-11-22')
OUT=Path(__file__).parent/'audit-evidence'
X=json.loads((BASE/'archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/outputs/runs/xeval_src_tgt_val.json').read_text())
summary=[]
for calib in ('src','tgt'):
    for config in ('conv','phys'):
        for action in ('rpm','ctbr'):
            rows=[r for r in X if r['calib']==calib and r['tgt_config']==config and r['action']==action and r['src']!=r['tgt']]
            assert len(rows)==6 and all(r['n']==10 for r in rows)
            score=100*sum(r['success'] for r in rows)/len(rows)
            summary.append(dict(calibration=calib,target_config=config,action=action,
                off_diagonal_cells=6,episodes=60,training_seeds=1,split='validation',transfer_score_percent=score))
matrix=[]
for src in ('pyb','mj','cf'):
    for action in ('rpm','ctbr'):
        values={}
        for tgt in ('pyb','mj','cf'):
            r=next(r for r in X if r['src']==src and r['tgt']==tgt and r['action']==action
                   and r['tgt_config']=='conv' and r['calib']==('src' if src==tgt else 'tgt'))
            values[tgt]=100*r['success']
        matrix.append(dict(source=src,action=action,target_success_percent=values,
            transfer_score_percent=sum(v for k,v in values.items() if k!=src)/2))

idsia={
 'Naive':[.6797,1.4749,.3041,.8837,17.7878],
 'Physics':[.1269,.5781,.2544,.8837,2.3223],
 'Residual':[.1712,.5720,.2268,.9005,4.0519],
 'Phys+Res':[.1119,.5556,.2306,.5979,2.3625],
 'LSTM':[.2572,.7407,.2325,1.2407,5.9711]}
nano={
 'Naive':[.2866,.3542,.0915,.4524,7.3866],
 'Physics':[.6364,2.5673,.1425,.4524,10.9641],
 'Residual':[.2282,.6708,.1971,1.3046,5.6810],
 'Phys+Res':[.2621,1.0771,.1825,1.1781,4.4071],
 'LSTM':[.2562,.4782,.3059,5.1525,5.9194]}
keys=['position_MAE_h50_m','velocity_MAE_h50_m_per_s','orientation_MAE_h50_rad',
      'angular_velocity_MAE_h50_rad_per_s','position_cumulative_MAE_h1_to_50_m']
papers=dict(idsia={k:dict(zip(keys,v)) for k,v in idsia.items()},nanobench={k:dict(zip(keys,v)) for k,v in nano.items()})
protocol=dict(status='PROPOSED common evaluation contract; not implemented by this script',
 primary='Mean success percentage over the six off-diagonal source-target cells, fixed task/action/calibration/config',
 current_primary_condition=dict(task='hover',action=['rpm','ctbr'],calibration='tgt',target_config='conv'),
 future_confirmatory=dict(training_seeds=5,episodes_per_cell_per_seed=50,split='held-out test',
                         statistics='Mean and confidence interval across training seeds; evaluation conditions paired across simulators'),
 hover=dict(duration_s=10,reference_m=[0,0,1],success='Complete episode without crash and all position errors <0.1 m in final 2 s',
            tracking_error_window_s=[5,10]),
 figure8=dict(status='PROPOSED extension based on blueprint; no current P0 result',period_s=8,duration_s=16,
              reference='p(t)=[sin(2*pi*t/8),0.5*sin(4*pi*t/8),1] m',evaluation_window_s=[8,16],
              success='Complete episode without crash and ADE in second cycle <0.2 m'),
 crash='z<0.05 m OR tilt>80 deg OR position error>2 m',
 rates_Hz=dict(policy=100,controller=500,physics=1000),
 ancillary_policy_metrics=['completed-episode 3D position RMSE','ADE','P95 position error','crash rate','time to failure'],
 prediction=dict(data_tracks=['IDSIA CF2.1 brushless','NanoBench brushed CF2.1'],sampling_Hz=100,horizons=[1,10,50],
                 windows='Main project score uses fixed 50-step windows wholly within each flight; paper-reproduction protocol is reported separately.',
                 baselines='Rerun baselines on the exact project test manifest. Published table values are references, not interchangeable with scores on a different released subset.',
                 primary='Position MAE at h=50',normalized='MAE_p50(model)/MAE_p50(naive), evaluated on same dataset and protocol',
                 secondary=['MAE_p(h)','MAE_v(h)','MAE_SO3(h)','MAE_omega(h)','cumulative MAE over horizons 1..50']),
 outputs=['per_episode_results','transfer_success_3x3 with confidence intervals','tracking_error_table',
          'real_data_prediction_error_by_horizon','compute_table with hardware/batch/rates/JIT metadata'])
payload=dict(paper_baselines=papers,p0_scorecard=summary,p0_matrix_target_calibrated_conv=matrix,common_protocol=protocol)
(OUT/'benchmark-scorecard.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['BENCHMARK SCORECARD - 22/11/2026',
       'Published values below are source-paper results; P0 scores are recomputed from supplied xeval JSON.',
       'The proposed common protocol is a design recommendation and has not generated new simulator results.',
       '', 'PAPER MODEL-PREDICTION BASELINES (50 steps = 0.5 s at 100 Hz)',
       'Model | IDSIA p50 (m) | IDSIA sum_h1:50 (m) | NanoBench p50 (m) | NanoBench sum_h1:50 (m)']
for name in idsia:
    lines.append(f'{name} | {idsia[name][0]:.4f} | {idsia[name][4]:.4f} | {nano[name][0]:.4f} | {nano[name][4]:.4f}')
lines+=['','The two datasets use different hardware and input signals. Baseline models are trained/calibrated per paper.',
        'Naive IDSIA is reproduced by this project; three-simulator prediction scores are NOT YET AVAILABLE.',
        '', 'P0 TRANSFER SCORE: average success over six off-diagonal cells. One training seed, 10 validation episodes/cell.']
for row in summary:
    lines.append(f"{row['calibration']}/{row['target_config']}/{row['action']}: {row['transfer_score_percent']:.2f}%")
lines+=['','TARGET-CALIBRATED CONV MATRIX','Source/action | pyb | mj | cf | off-diagonal score']
for r in matrix:
    v=r['target_success_percent'];lines.append(f"{r['source']}/{r['action']} | {v['pyb']:.0f}% | {v['mj']:.0f}% | {v['cf']:.0f}% | {r['transfer_score_percent']:.0f}%")
lines+=['','COMMON EVALUATION CONTRACT (PROPOSED)',json.dumps(protocol,ensure_ascii=False,indent=2),
        '', 'Prediction fidelity and policy success answer different questions. The primary ranking is transfer success;',
        'prediction error is a separately reported validation axis. No arbitrary weighted sum is used.']
(OUT/'BENCHMARK_SCORECARD.txt').write_text('\n'.join(lines),encoding='utf-8')
assert all(math.isfinite(r['transfer_score_percent']) and 0<=r['transfer_score_percent']<=100 for r in summary)
print(json.dumps({'scores':summary,'files':['benchmark-scorecard.json','BENCHMARK_SCORECARD.txt']},indent=1))
