"""Frozen-policy evaluation only. Never calls training or optimizer updates."""
import sys,json,gzip,hashlib,subprocess,copy,time,csv
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R));O=Path(__file__).resolve().parent
import numpy as np,torch
from unified_beta_sensitivity import core as c
from envs.h2_microgrid import H2MicrogridEnv
from experiments import run_v2_r4 as r4
from annual_logging_replay.replay import Observer
torch.set_num_threads(1)
def dump(p,x):p.write_text(json.dumps(c.jsonable(x),indent=2,allow_nan=False),encoding='utf-8')
def freeze():
    assert not (O/'PROTOCOL.json').exists()
    old=json.loads((R/'unified_beta_sensitivity/UNIFIED_BETA_RUN_MANIFEST.json').read_text())
    for p,h in old['frozen_hashes'].items():assert c.sha(R/p)==h,p
    policies=[]
    for b in c.BETAS:
        for s in c.SEEDS:
            p=f'unified_beta_sensitivity/runs/beta_{str(b).replace(".","p")}/seed{s}/selected.pt'
            policies.append(dict(id=f'beta{b}_train{s}',beta=b,training_seed=s,checkpoint=p,sha256=c.sha(R/p)))
    cases=[]
    for s in range(10001,10011):
        e=H2MicrogridEnv(str(R/'configs/env.json'),seed=s)
        p=O/f'chronology_{s}.npz';np.savez_compressed(p,pv=e.pv_series,load=e.load_series,pv_pre=e.pv_pre_history,load_pre=e.load_pre_history)
        cases.append(dict(seed=s,array_asset=p.name,sha256=c.sha(p),pv_sha256=hashlib.sha256(e.pv_series.astype(np.float64).tobytes()).hexdigest(),load_sha256=hashlib.sha256(e.load_series.astype(np.float64).tobytes()).hexdigest()))
    m=dict(authority='dd906130349625f781c2eb7b0f662be47ae22a36',policies=policies,cases=cases,frozen_inputs=old['frozen_hashes'],runner_sha256=c.sha(Path(__file__)),teacher_sha256=c.TEACHER_SHA,
        expected_evaluations=330,claims='unseen realizations of existing generator; not external weather validation',
        seed_exposure='10001..10010 absent from searched registered manifest files; cannot prove absence from every informal historical use',
        annual_initial=dict(soc=.5,d=0,previous_powers=0,hours=8760),wrappers='unchanged learned evaluation; bare BC; BC through identical learned wrappers; causal MPC previous_day48 target.20 time_limit5 gap1e-4',
        scores=dict(curtailment_weights=[0,.001,.005,.01,.02,.05,.1],vent_weight=.01,formula='-EENS - w*bus_curtailment - .01*vent_electric + credit*(H_final-H_initial)',terminal_credit=[0,.4,.5],credit_justification='0 primary; .4 conservative hypothetical future FC efficiency; .5 undegraded FC efficiency upper conversion credit. Electricity-equivalent reporting scenarios, not prices or realizable stock-adjusted trajectories; negative net stock debited equally'),
        common_states='every24th pre-state of each bare-BC heldout annual trace; same logged observation,d,SOC,prior actual powers/action for all30 students and teacher; raw means then identical CommandShield and SOC wrapper; no environmental step',
        analysis='all outcomes; per checkpoint and chronology identities; descriptive chronology-paired means and favorable counts, no new hypothesis tests; common-state differences not causal mechanism',
        failure='preserve every failure; no replacement seeds or selective time limits; zero-request MPC fallback unchanged; logs retain per-step provenance',
        release='available assets and full eval logs, dependencies and hashes; original pretraining provenance incomplete; no DOI assigned')
    dump(O/'PROTOCOL.json',m);(O/'PROTOCOL_SHA256.txt').write_text(c.sha(O/'PROTOCOL.json'))
    print('FROZEN',c.sha(O/'PROTOCOL.json'),flush=True)
def verify():
    assert c.sha(O/'PROTOCOL.json')==(O/'PROTOCOL_SHA256.txt').read_text()
    m=json.loads((O/'PROTOCOL.json').read_text());assert c.sha(Path(__file__))==m['runner_sha256']
    for p,h in m['frozen_inputs'].items():assert c.sha(R/p)==h,p
    for p in m['policies']:assert c.sha(R/p['checkpoint'])==p['sha256']
    return m
def build(p):
    a=c.build(p['training_seed'],p['beta']);ck=torch.load(R/p['checkpoint'],map_location='cpu',weights_only=False)
    for k,v in ck['modules'].items():getattr(a,k).load_state_dict(v)
    for k,v in ck['eval_state'].items():setattr(a,k,v)
    a.policy.eval();return a
def run():
    m=verify();results=[]
    for case in m['cases']:
        jobs=m['policies']+[dict(id='BCStatic'),dict(id='BCWrapped'),dict(id='MPC-PreviousDay')]
        for p in jobs:
            directory=O/'runs'/str(case['seed'])/p['id'];directory.mkdir(parents=True,exist_ok=True);target=directory/'result.json'
            if target.exists():results.append(json.loads(target.read_text()));continue
            assert not (directory/'annual.jsonl.gz').exists(),'partial log preserved; diagnose before retry'
            if 'checkpoint' in p:a=build(p)
            elif p['id']=='BCStatic':a=copy.deepcopy(c.ensure_teacher())
            elif p['id']=='BCWrapped':
                a=build(m['policies'][0]);a.policy=copy.deepcopy(c.ensure_teacher())
            else:a=r4.PracticalMPCController('previous_day',48,.20,solver_time_limit_seconds=5,mip_relative_gap=1e-4)
            before=c.tensor_hash(a.policy.state_dict()) if hasattr(a,'policy') else (c.tensor_hash(a.state_dict()) if hasattr(a,'state_dict') else None)
            with gzip.open(directory/'annual.jsonl.gz','wt',encoding='utf-8',compresslevel=4) as f:
                observer=Observer(a,p['id'],case['seed']);rawpolicy=getattr(a,'policy',a)
                class Logged(H2MicrogridEnv):
                    def __init__(self,*args,**kwargs):
                        super().__init__(*args,**kwargs)
                        assert hashlib.sha256(self.pv_series.astype(np.float64).tobytes()).hexdigest()==case['pv_sha256']
                        assert hashlib.sha256(self.load_series.astype(np.float64).tobytes()).hexdigest()==case['load_sha256']
                    def step(self,action):
                        observer.before(self);out=super().step(action);row=observer.after(self,action,out[1],out[3]);row.update(policy_id=p['id'],training_seed=p.get('training_seed'),chronology_seed=case['seed'],checkpoint_sha256=p.get('sha256',m['teacher_sha256'] if p['id'].startswith('BC') else None));f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');return out
                r4.H2MicrogridEnv=Logged
                try:result=r4.evaluate(a,case['seed'])
                finally:r4.H2MicrogridEnv=H2MicrogridEnv
            after=c.tensor_hash(a.policy.state_dict()) if hasattr(a,'policy') else (c.tensor_hash(a.state_dict()) if hasattr(a,'state_dict') else None);assert before==after
            result.update(**p,chronology_seed=case['seed'],chronology_sha256=case['sha256'],annual_log=str((directory/'annual.jsonl.gz').relative_to(R)),annual_log_sha256=c.sha(directory/'annual.jsonl.gz'),policy_unchanged=True)
            dump(target,result);results.append(result);dump(O/'PROGRESS.json',dict(completed=len(results),expected=330,last=result));print('DONE',len(results),case['seed'],p['id'],flush=True)
    dump(O/'RESULTS.json',results)
if __name__=='__main__': {'freeze':freeze,'run':run}[sys.argv[1]]()
