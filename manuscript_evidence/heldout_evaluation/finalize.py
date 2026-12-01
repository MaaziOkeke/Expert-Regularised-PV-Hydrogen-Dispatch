"""Post-evaluation analysis; no training or dispatch changes."""
import sys,time,json,csv,gzip,copy,hashlib,zipfile
from pathlib import Path
from types import SimpleNamespace
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import run as runner
import torch,numpy as np
from agents.safety_layers import CommandShield
R=runner.R
def table(n,rows):
    with (P/n).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def main():
    m=runner.verify();rows=json.loads((P/'RESULTS.json').read_text());assert len(rows)==330
    table('PER_EVALUATION.csv',rows);scores=[];diagnostics=[];solver=[]
    for r in rows:
        H0=2000.;H1=r['soc_final']*4000
        for w in m['scores']['curtailment_weights']:
            for credit in m['scores']['terminal_credit']:
                scores.append(dict(policy_id=r['id'],training_seed=r.get('training_seed'),chronology_seed=r['chronology_seed'],curtailment_weight=w,vent_weight=.01,credit_per_kWh_LHV=credit,EENS_kWh=r['EENS_kWh'],curtailment_kWh=r['curtailment_kWh'],net_inventory_change_kWh_LHV=H1-H0,score=-r['EENS_kWh']-w*r['curtailment_kWh']+r['reward_vent']+credit*(H1-H0)))
        if r['id']=='MPC-PreviousDay':
            status={};fallback=0
            with gzip.open(R/r['annual_log'],'rt') as f:
                for line in f:
                    x=json.loads(line)['mpc'];status[x['status']]=status.get(x['status'],0)+1;fallback+=int(x['fallback'])
            solver.append(dict(chronology_seed=r['chronology_seed'],solver_calls=r['solver_calls'],solver_failures=r['solver_failures'],fallback_actions=fallback,status_counts=json.dumps(status),annual_runtime_seconds=r['annual_runtime_seconds']))
    table('FIXED_POLICY_SCORE_SENSITIVITY.csv',scores);table('MPC_SOLVER_OUTCOMES.csv',solver)
    # Same recorded BC observations/state for every policy. No environmental step.
    states=[]
    for r in rows:
        if r['id']=='BCStatic':
            with gzip.open(R/r['annual_log'],'rt') as f:
                for i,line in enumerate(f):
                    if i%24==0: states.append((r['chronology_seed'],json.loads(line)['pre']))
    teacher=runner.c.ensure_teacher()
    from envs.degradation import DegradationModel
    deg=DegradationModel(json.loads((R/'configs/env.json').read_text()))
    for p in m['policies']:
        student=runner.build(p);shield=CommandShield()
        for seed,s in states:
            env=SimpleNamespace(soc=s['soc'],d=s['d'],u_prev=s['previous_action'],p_el_prev=s['previous_el_kW'],p_fc_prev=s['previous_fc_kW'])
            # CommandShield needs degradation and device parameters: use a model container,
            # never step or reset an environment for these diagnostics.
            from envs.degradation import DegradationModel
            # Reuse current-state model attribute from shield's actual interface below.
            env.deg=deg
            obs=torch.tensor(s['observation'],dtype=torch.float32).unsqueeze(0)
            with torch.no_grad(): a=float(student.policy.act_deterministic(obs)[0,0]);b=float(teacher.act_deterministic(obs)[0,0])
            aa=student._apply_reserve_shield(shield.project(a,env)[0],env)[0];bb=student._apply_reserve_shield(shield.project(b,env)[0],env)[0]
            diagnostics.append(dict(policy_id=p['id'],training_seed=p['training_seed'],chronology_seed=seed,hour=s['hour'],student_raw_mean=a,teacher_raw_mean=b,raw_difference=a-b,student_common_processed=aa,teacher_common_processed=bb,processed_difference=aa-bb))
    table('COMMON_STATE_ACTION_DIAGNOSTICS.csv',diagnostics)
    summary=[]
    for policy in [p['id'] for p in m['policies']]+['BCStatic','BCWrapped','MPC-PreviousDay']:
        g=[r for r in rows if r['id']==policy];summary.append(dict(policy_id=policy,n=10,**{k:float(np.mean([r[k] for r in g])) for k in ['EENS_kWh','curtailment_kWh','reward_total','soc_final','physical_violation_count','annual_runtime_seconds']}))
    table('SUMMARY.csv',summary)
    (P/'FINAL_REPORT.md').write_text('# Frozen-policy held-out evaluation\n\nAll330 annual evaluations retained. New seeds are unseen realizations of the existing generator, not real-weather or independent external-data validation. See PER_EVALUATION.csv for crossed checkpoint/chronology identities, SUMMARY.csv for ten-chronology means, common-state raw/processed diagnostics and fixed-policy score scenarios separately. No hypothesis tests or retraining. Policy hashes and chronology arrays were frozen before outcomes. Missing original pretraining provenance remains unresolved: releasing available weights does not reconstruct pretraining. No DOI assigned. No manuscript edits.\n',encoding='utf-8')
    files={str(p.relative_to(P)):runner.c.sha(p) for p in P.rglob('*') if p.is_file() and p.name not in ['RELEASE.zip','RELEASE_HASHES.json'] and '__pycache__' not in str(p)}
    runner.dump(P/'RELEASE_HASHES.json',files)
    with zipfile.ZipFile(P/'RELEASE.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in list(files)+['RELEASE_HASHES.json']:z.write(P/name,'heldout/'+name)
        for name,h in m['frozen_inputs'].items():
            assert runner.c.sha(R/name)==h;z.write(R/name,'frozen_assets/'+name)
        for p in m['policies']:z.write(R/p['checkpoint'],'frozen_assets/'+p['checkpoint'])
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
