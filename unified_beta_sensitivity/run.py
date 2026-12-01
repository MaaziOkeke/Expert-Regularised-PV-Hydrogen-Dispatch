"""Freeze and execute the 30 fresh unified coefficient/seed runs."""
import sys,copy,json,gzip,time,traceback,shutil,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));OUT=Path(__file__).resolve().parent
from unified_beta_sensitivity import core as c
from envs.h2_microgrid import H2MicrogridEnv
from baselines.rule_based import RuleBasedController
def tag(beta):return str(float(beta)).replace('.','p')
def folder(beta,seed):return OUT/'runs'/f'beta_{tag(beta)}'/f'seed{seed}'
def init_digest(arm):
    return hashlib.sha256(json.dumps(c.jsonable({'models':c.model_hashes(arm),'optimizers':{k:v.state_dict() for k,v in vars(arm).items() if isinstance(v,torch.optim.Optimizer)},'streams':arm.streams.state()}),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def verify():
    m=json.loads((OUT/'UNIFIED_BETA_RUN_MANIFEST.json').read_text())
    for p,h in m['frozen_hashes'].items():assert c.sha(ROOT/p)==h,p
    return m
def freeze():
    assert not (OUT/'runs').exists(),'Do not refreeze a started study'
    checks=json.loads((OUT/'checks_result.json').read_text());assert all(v for k,v in checks.items() if isinstance(v,bool))
    assert json.loads((OUT/'regression_tests.json').read_text())['failed']==0
    old=json.loads((ROOT/'application_study_five_seeds/APP5_RUN_MANIFEST.json').read_text())
    for p,h in old['frozen_hashes'].items():assert c.sha(ROOT/p)==h,p
    torch.set_num_threads(4);initial={};degradation={};cases=[];(OUT/'initial_states').mkdir(exist_ok=True)
    for seed in c.SEEDS:
        arm=c.build(seed,0);initial[str(seed)]={'model_hashes':c.model_hashes(arm),'initial_state_digest':init_digest(arm),'stream_seeds':arm.streams.seeds}
        torch.save(c.snapshot(arm),OUT/'initial_states'/f'seed{seed}.pt')
        env=H2MicrogridEnv(str(ROOT/'configs/env.json'),seed=seed);case=next(x for x in old['cases'] if x['seed']==seed)
        assert hashlib.sha256(env.pv_series.astype(np.float64).tobytes()).hexdigest()==case['pv_series_sha256'];assert hashlib.sha256(env.load_series.astype(np.float64).tobytes()).hexdigest()==case['load_series_sha256']
        cases.append(case);levels=[0.];rule=RuleBasedController()
        for _ in range(8760):
            env.step(np.array([rule.act(env)],dtype=np.float32))
            if env.t in [2190,4380,6570]:levels.append(env.d)
        degradation[str(seed)]=levels
    paths=set(old['frozen_hashes'])
    paths|={str(p.relative_to(ROOT)).replace('\\','/') for p in OUT.iterdir() if p.suffix in ['.py','.md']}
    paths|={str(p.relative_to(ROOT)).replace('\\','/') for p in (OUT/'initial_states').glob('*.pt')}
    paths|={'unified_beta_sensitivity/checks_result.json','unified_beta_sensitivity/regression_tests.json','application_study_five_seeds/APP5_RESULTS.json','application_study_five_seeds/artifact_checksums.json','annual_logging_replay/replay.py'}
    packages=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True)
    lock={x.strip().lower() for x in (ROOT/'requirements-v2.lock').read_text().splitlines() if x and not x.startswith('#')};assert lock=={x.lower().strip() for x in packages.splitlines()}
    manifest={'base_commit':'76441e0985890036c4164c6c03601fe9b4ea965f','registration_commit_parent':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'betas':c.BETAS,'seeds':c.SEEDS,'new_training_runs':30,'run_order':[{'beta':b,'seed':s} for b in c.BETAS for s in c.SEEDS],
        'execution':'two isolated spawned processes; fixed submission order, recorded actual starts/completions','training_threads_per_worker':4,'evaluation_threads_per_worker':1,
        'seed_derivation':'SHA256(UTF8 joined by | of unified-beta-v1,study_seed,stream,optional update,epoch); first4bytes big-endian uint32; coefficient excluded',
        'initialization':initial,'quarter_start_degradation_from_original_expert_probe':degradation,'cases':cases,'packages':packages,
        'training_budget':{'transitions':34560,'updates':120,'reset_episodes':320,'curriculum':[[24,20,4],[72,20,4],[168,40,2]],'tasks':[[0,2190],[2190,4380],[4380,6570],[6570,8760]]},
        'selection':'last completed curriculum checkpoint; selected is byte-identical copy of final','teacher_sha256':c.TEACHER_SHA,
        'frozen_hashes':{p:c.sha(ROOT/p) for p in sorted(paths)},'historical_endpoints_reused':False,'references':'only compatible APP5 BCStatic and final causal MPC, verified by case and log hashes',
        'commands':['python unified_beta_sensitivity/checks.py','python unified_beta_sensitivity/run.py freeze','python unified_beta_sensitivity/run.py train','python unified_beta_sensitivity/run.py evaluate','python unified_beta_sensitivity/analyze.py','python unified_beta_sensitivity/validate.py','python unified_beta_sensitivity/report.py','python unified_beta_sensitivity/seal.py']}
    c.dump(OUT/'UNIFIED_BETA_RUN_MANIFEST.json',manifest);print('FROZEN',c.sha(OUT/'UNIFIED_BETA_RUN_MANIFEST.json'),flush=True)
def train_one(job):
    beta,seed=job['beta'],job['seed'];torch.set_num_threads(4);m=verify();p=folder(beta,seed)
    if (p/'training_result.json').exists():return json.loads((p/'training_result.json').read_text())
    assert not p.exists(),f'Preserve and diagnose partial run before rerun: {p}'
    p.mkdir(parents=True);c.dump(p/'status.json',{'status':'started','beta':beta,'seed':seed,'time_unix':time.time()})
    arm=c.build(seed,beta,folder=p,logging=True);assert init_digest(arm)==m['initialization'][str(seed)]['initial_state_digest']
    c.dump(p/'initialization.json',{'beta':beta,'seed':seed,'initial_state_digest':init_digest(arm),'shared_initial_state':f'../../../initial_states/seed{seed}.pt'})
    env=H2MicrogridEnv(str(ROOT/'configs/env.json'),seed=seed);teacher_before=c.tensor_hash(arm.memory.bc_policy.state_dict());started=time.perf_counter()
    try:
        with gzip.open(p/'minibatch_losses.jsonl.gz','wt',encoding='utf-8',compresslevel=4) as handle:
            arm.loss_handle=handle;stage=0
            for task in range(4):
                arm.set_task_idx(task);arm.task_index=task
                for horizon,episodes,accum in [(24,20,4),(72,20,4),(168,40,2)]:
                    arm.stage_index=stage
                    arm.train_task(env,(task*2190,(task+1)*2190),episodes,d_at_start=m['quarter_start_degradation_from_original_expert_probe'][str(seed)][task],seed=seed,reseed=stage==0,episode_len=horizon,accum_episodes=accum,soc_low_prob=.5,soc_reserve=.35,soc_shaping_coef=2.,curtail_coef=.01,soc_reserve_shield=.42,soc_floor_hard=.21)
                    torch.save(c.snapshot(arm,env),p/f'stage_{stage:02d}.pt');stage+=1
            assert arm.update_count==120 and arm.train_steps==34560 and arm.episode_counter==320
        assert c.tensor_hash(arm.memory.bc_policy.state_dict())==teacher_before
        ck=c.snapshot(arm,env);ck.update(schema='unified-beta-v1',training_seconds=time.perf_counter()-started,teacher_sha256=c.TEACHER_SHA,selection='final curriculum, no performance selection')
        torch.save(ck,p/'final.pt');shutil.copyfile(p/'final.pt',p/'selected.pt')
        result={'beta':beta,'seed':seed,'status':'complete','training_seconds':ck['training_seconds'],'checkpoint_sha256':c.sha(p/'selected.pt'),'updates':120,'transitions':34560,'episodes':320,'completion_unix':time.time()}
        c.dump(p/'training_result.json',result);c.dump(p/'status.json',result);return result
    except Exception:
        c.dump(p/'failure.json',{'beta':beta,'seed':seed,'traceback':traceback.format_exc(),'time_unix':time.time()});torch.save(c.snapshot(arm,env),p/'failure_state.pt');raise
def evaluate_one(job):
    from experiments import run_v2_r4 as r4
    from annual_logging_replay.replay import Observer
    beta,seed=job['beta'],job['seed'];torch.set_num_threads(1);verify();p=folder(beta,seed)
    if (p/'evaluation.json').exists():return json.loads((p/'evaluation.json').read_text())
    cp=p/'selected.pt';cp_hash=c.sha(cp);ck=torch.load(cp,map_location='cpu',weights_only=False);arm=c.build(seed,beta)
    for name,sd in ck['modules'].items():getattr(arm,name).load_state_dict(sd)
    arm.policy.eval()
    for k,v in ck['eval_state'].items():setattr(arm,k,v)
    streams_before=init_digest(arm);counts={'soft_reserve_interventions':0,'hard_floor_interventions':0};reserve=arm._apply_reserve_shield
    def monitored(u,e):
        result=reserve(u,e);counts['soft_reserve_interventions']+=int(result[1]>1e-6 and not result[2]);counts['hard_floor_interventions']+=int(result[2]);return result
    arm._apply_reserve_shield=monitored
    with gzip.open(p/'annual.jsonl.gz','wt',encoding='utf-8',compresslevel=4) as f:
        ob=Observer(arm,f'Unified-beta={beta}',seed,None);actual=arm.policy.act_deterministic
        def capture(obs):
            result=actual(obs);ob.raw=float(result.detach().numpy()[0,0]);return result
        arm.policy.act_deterministic=capture
        class Logged(H2MicrogridEnv):
            def step(self,a):
                ob.before(self);result=super().step(a);row=ob.after(self,a,result[1],result[3]);row.update(beta=beta,checkpoint=str(cp.relative_to(ROOT)).replace('\\','/'),checkpoint_sha256=cp_hash)
                f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');return result
        r4.H2MicrogridEnv=Logged
        try:row=r4.evaluate(arm,seed)
        finally:r4.H2MicrogridEnv=H2MicrogridEnv
    assert init_digest(arm)==streams_before
    row.update(beta=beta,seed=seed,controller='Unified-PPO-PI (beta=0)' if beta==0 else f'Unified fixed beta={beta}',checkpoint_sha256=c.sha(cp),**counts)
    c.dump(p/'evaluation.json',row);return row
def execute(mode):
    m=verify();jobs=m['run_order'];worker=train_one if mode=='train' else evaluate_one;remaining=iter(jobs);done=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        active={}
        for _ in range(2):
            job=next(remaining,None)
            if job is not None:active[pool.submit(worker,job)]=job
        while active:
            ready,_=wait(active,return_when=FIRST_COMPLETED)
            for future in ready:
                job=active.pop(future)
                try:result=future.result()
                except Exception:
                    c.dump(OUT/f'{mode}_coordinator_failure.json',{'job':job,'traceback':traceback.format_exc(),'completed':done})
                    for other in active:other.cancel()
                    raise
                done.append(result);c.dump(OUT/f'{mode}_progress.json',done)
                print(mode.upper(),'DONE',job,'seconds',result.get('training_seconds',result.get('annual_runtime_seconds')),'EENS',result.get('EENS_kWh'),flush=True)
                job=next(remaining,None)
                if job is not None:active[pool.submit(worker,job)]=job
    assert len(done)==30;c.dump(OUT/f'{mode}_complete.json',done)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':freeze()
    else:execute(mode)
