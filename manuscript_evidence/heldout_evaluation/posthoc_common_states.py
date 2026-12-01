"""Post-hoc saved-state action diagnostic; no env construction/steps or annual reruns."""
import csv,gzip,hashlib,json,sys,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));import run as runner
from agents.safety_layers import CommandShield
from envs.degradation import DegradationModel
O=P/'posthoc_all_hours';O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(n,rows):
    with (O/n).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def socbin(s):return '<0.20' if s<.20 else '0.20–0.25' if s<.25 else '0.25–0.35' if s<.35 else '0.35–0.50' if s<.5 else '>=0.50'
original={n:sha(P/n) for n in ['PROTOCOL.json','PROTOCOL_SHA256.txt','COMMON_STATE_ACTION_DIAGNOSTICS.csv','COMMON_STATE_SUMMARY.csv','REVIEW_BUNDLE.zip']}
m=runner.verify();rows=json.loads((P/'RESULTS.json').read_text());states=[];coverage={};assets=[]
(O/'SAMPLING_DEFINITION.json').write_text(json.dumps(dict(label='POST-HOC all-clock-hours diagnostic; separate from frozen midnight selection',rule='first chronological saved pre-state in each policy_id × chronology × clock_hour × SOC-bin × prior-mode stratum; no action-distance or performance selection',SOC_bins=['<.20','[.20,.25)','[.25,.35)','[.35,.50)','>=.50'],prior_mode='EL if previous_el>1e-6; FC if previous_fc>1e-6; idle otherwise',conditions='source exogenous surplus/deficit at tolerance1e-9 kW; SOC bands; prior operating mode; clock hour',weighting='selected-state descriptive means; not annual occupancy-weighted or population estimates; overlapping conditions not independent',low_inventory='preSOC<.25; learner source policies labelled separately; no fabricated below-reserve states'),indent=2),encoding='utf-8')
for result in rows:
    path=runner.R/result['annual_log'];assert sha(path)==result['annual_log_sha256'];assets.append(dict(policy_id=result['id'],chronology_seed=result['chronology_seed'],source_path=result['annual_log'],sha256=result['annual_log_sha256']))
    seen=set()
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line);p=r['pre'];s=p['soc'];clock=p['hour']%24;mode='EL' if p['previous_el_kW']>1e-6 else 'FC' if p['previous_fc_kW']>1e-6 else 'idle';band=socbin(s);net=p['pv']-p['load'];condition='surplus' if net>1e-9 else 'deficit' if net< -1e-9 else 'balanced'
            key=(clock,band,mode);ck=(result['id'],clock,band,mode,condition)
            c=coverage.setdefault(ck,dict(source_policy=result['id'],clock_hour=clock,SOC_band=band,prior_mode=mode,exogenous_condition=condition,available=0,selected=0));c['available']+=1
            if key in seen:continue
            seen.add(key);c['selected']+=1
            states.append(dict(state_id=len(states),source_policy=result['id'],source_training_seed=result.get('training_seed'),chronology_seed=result['chronology_seed'],hour=p['hour'],clock_hour=clock,SOC_band=band,prior_mode=mode,exogenous_condition=condition,source_log_sha256=result['annual_log_sha256'],soc=s,d=p['d'],previous_action=p['previous_action'],previous_el_kW=p['previous_el_kW'],previous_fc_kW=p['previous_fc_kW'],pv=p['pv'],load=p['load'],observation=json.dumps(p['observation'])))
    print('selected',len(states),'after',result['id'],result['chronology_seed'],flush=True)
table('SELECTED_STATES.csv',states);table('SAMPLING_COVERAGE.csv',list(coverage.values()));table('SOURCE_HASHES.csv',assets)
deg=DegradationModel(json.loads((runner.R/'configs/env.json').read_text()));obs=torch.tensor([json.loads(s['observation']) for s in states],dtype=torch.float32);teacher=runner.c.ensure_teacher()
with torch.no_grad():teacher_mean=teacher.act_deterministic(obs).numpy().reshape(-1)
summaries=[]
with (O/'ACTION_DISTANCES.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,['state_id','policy_id','training_seed','beta','teacher_raw','student_raw','raw_difference','teacher_processed','student_processed','processed_difference']);writer.writeheader()
    for policy in m['policies']:
        student=runner.build(policy);before=runner.c.tensor_hash(student.policy.state_dict())
        with torch.no_grad():means=student.policy.act_deterministic(obs).numpy().reshape(-1)
        shield=CommandShield();dist=[]
        for s,a,b in zip(states,means,teacher_mean):
            env=SimpleNamespace(soc=s['soc'],d=s['d'],u_prev=s['previous_action'],deg=deg)
            aa=student._apply_reserve_shield(shield.project(float(a),env)[0],env)[0];bb=student._apply_reserve_shield(shield.project(float(b),env)[0],env)[0]
            raw=float(a-b);processed=aa-bb;dist.append((raw,processed));writer.writerow(dict(state_id=s['state_id'],policy_id=policy['id'],training_seed=policy['training_seed'],beta=policy['beta'],teacher_raw=float(b),student_raw=float(a),raw_difference=raw,teacher_processed=bb,student_processed=aa,processed_difference=processed))
        assert before==runner.c.tensor_hash(student.policy.state_dict())
        d=np.array(dist)
        groups={'all':np.ones(len(states),dtype=bool),'learner_low_inventory':np.array([s['source_policy'].startswith('beta') and s['soc']<.25 for s in states])}
        for field in ['clock_hour','SOC_band','prior_mode','exogenous_condition','source_policy']:
            for value in sorted({str(s[field]) for s in states}):groups[field+'='+value]=np.array([str(s[field])==value for s in states])
        for condition,mask in groups.items():
            if not mask.any():continue
            v=d[mask];summaries.append(dict(policy_id=policy['id'],beta=policy['beta'],training_seed=policy['training_seed'],condition=condition,n=int(mask.sum()),raw_MAE=float(abs(v[:,0]).mean()),raw_RMSE=float(np.sqrt((v[:,0]**2).mean())),raw_signed_mean=float(v[:,0].mean()),processed_MAE=float(abs(v[:,1]).mean()),processed_RMSE=float(np.sqrt((v[:,1]**2).mean())),processed_signed_mean=float(v[:,1].mean())))
        print('diagnosed',policy['id'],flush=True)
table('DISTANCES_BY_CONDITION.csv',summaries)
assert all(sha(P/n)==h for n,h in original.items())
report=f'''# Post-hoc all-hours common-state diagnostic

Frozen midnight diagnostic and original review ZIP preserved byte-identical. No annual reruns, environment construction/step, training or solver calls. Action inference only on saved observations; each selected state is shared by all30 unchanged students and frozen teacher. Identical CommandShield then SOC wrapper applied to both. Processed commands are not claimed to be executed physical powers.

Selected {len(states)} states from330 hash-verified annual logs; clock hours covered: {sorted({s['clock_hour'] for s in states})}. Learner-visited preSOC<.25 selected states: {sum(s['source_policy'].startswith('beta') and s['soc']<.25 for s in states)}. Below.20 selected: {sum(s['soc']<.20 for s in states)}. Source policy, training seed, chronology/hour and log hash are retained for each state. Empty strata are unavailable, not manufactured. SAMPLING_COVERAGE reports available and selected counts for observed strata; absent rows mean zero available.

Sampling is explicitly post-hoc, first chronological state per source-policy/chronology/clock/SOC/prior-mode stratum. Exogenous condition is reported but not a selection stratum. This guarantees common observations across policies, not balanced occupancy or representative annual sampling. Source policies have different state visitation. Descriptive distances by clock, SOC, prior mode, exogenous condition, source policy and learner low inventory are in DISTANCES_BY_CONDITION.csv. Signed differences are student-minus-teacher; MAE/RMSE use normalized action units. No inferential intervals, causal mechanism, retention or safety guarantee is asserted.

Use this addendum alongside, never as a replacement for, the frozen midnight diagnostic. Original artifact SHA256 records are included. No manuscript edits.
'''
(O/'REPORT.md').write_text(report,encoding='utf-8');(O/'ORIGINAL_ARTIFACT_HASHES.json').write_text(json.dumps(original,indent=2))
files={p.name:sha(p) for p in O.iterdir() if p.is_file() and p.name!='CHECKSUMS.json'};(O/'CHECKSUMS.json').write_text(json.dumps(files,indent=2))
with zipfile.ZipFile(P/'POSTHOC_COMMON_STATE_ADDENDUM.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in O.iterdir():z.write(p,'posthoc_all_hours/'+p.name)
    z.write(Path(__file__),'posthoc_common_states.py')
with zipfile.ZipFile(P/'POSTHOC_COMMON_STATE_ADDENDUM.zip') as z:
    assert z.testzip() is None
    for name,h in files.items():assert hashlib.sha256(z.read('posthoc_all_hours/'+name)).hexdigest()==h
print('PASS addendum sealed; original artifacts unchanged',flush=True)
