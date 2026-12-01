"""Frozen corrected-R2 extension; production learning/plant code is reused unchanged."""
import sys,json,hashlib,subprocess,types,time,shutil,random,gzip
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
MODE=sys.argv[1] if len(sys.argv)>1 else 'freeze'
# Import validated passive recording functions without invoking their old main.
sys.argv=[str(ROOT/'correction_experiment_r2/run.py'),'import_only']
import correction_experiment_r2.run as corrected
from agents.ppo_stage4_arms import _load_bc_policy
from experiments import run_v2_r4 as r4
from annual_logging_replay.replay import Observer,BASE
from experiments.run_v2_r2_reconstruction import load_learned,load_bc
LABELS=[('EA-PI-PPO','PIWithBCAnchor'),('LagPI','PPOLagPI')]
SEEDS=[8,9]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def tensors_hash(state):
    h=hashlib.sha256()
    for key,tensor in sorted(state.items()):
        a=tensor.detach().cpu().numpy(); h.update(key.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()
def module_hashes(arm): return {k:tensors_hash(getattr(arm,k).state_dict()) for k in ['policy','reward_critic','soc_critic','shed_critic']}
def verify():
    m=json.loads((OUT/'APP5_RUN_MANIFEST.json').read_text())
    for p,h in m['frozen_hashes'].items(): assert sha(ROOT/p)==h,p
    return m
def freeze():
    assert not (OUT/'checkpoints').exists(),'Do not refreeze after training'
    old=json.loads((ROOT/'correction_experiment_r2/CORRECTION_RUN_MANIFEST.json').read_text())
    for p,h in old['frozen_hashes'].items(): assert sha(ROOT/p)==h,('corrected source drift',p)
    _load_bc_policy() # continuation of original sequential seeds5–7, teacher already warm
    init={}
    for s in SEEDS:
        for label,name in LABELS: init[f'{label}_seed{s}']=module_hashes(corrected.original.build_stage4_arm(name,seed=s))
    series=[]
    for s in [5,6,7,8,9]:
        e=BASE(str(ROOT/'configs/env.json'),seed=s); x=r4.series_record(s)
        x['pre_episode_observations_sha256']=hashlib.sha256(np.array([e.observed_exogenous(t) for t in range(-23,0)],dtype=np.float64).tobytes()).hexdigest(); series.append(x)
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
    import re
    named=[p for p in tracked if re.search(r'seed[89](?!\d)',p,re.I)]
    exposure_sources=['results/stage_l1g/L1g_results.json','configs/v2_experiment_manifest.json','correction_experiment_r2/CORRECTION_RUN_MANIFEST.json','algorithmic_paper_audit/ALGO_AUDIT_MANIFEST.json']
    dump(OUT/'seed_exposure_inventory.json',{'tracked_seed8_9_paths':named,'historical_sources':{p:sha(ROOT/p) for p in exposure_sources},'selection':[8,9],'corrected_protocol_tuning_exposure_found':False})
    paths=set(old['frozen_hashes'])|set(r4.CODE_PATHS)|set(r4.CONFIG_PATHS)
    paths|={f'correction_experiment_r2/checkpoints/{n}_seed{s}.pt' for s in [5,6,7] for n,_ in LABELS}
    paths|={'annual_logging_replay/replay.py','annual_logging_replay/REPLAY_MANIFEST.json','annual_logging_replay/artifact_checksums.json','data/pv.csv','data/load.csv'}
    paths|={str(p.relative_to(ROOT)).replace('\\','/') for p in OUT.glob('*') if p.suffix in ['.py','.md']}
    installed=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True)
    lock={x.strip().lower() for x in (ROOT/'requirements-v2.lock').read_text().splitlines() if x and not x.startswith('#')}
    assert lock=={x.strip().lower() for x in installed.splitlines()}
    dump(OUT/'APP5_RUN_MANIFEST.json',{'base_commit':'0616ae186da465aa8134465031694c7b9ef3cae2','original_seeds':[5,6,7],'extension_seeds':SEEDS,'all_seeds':[5,6,7,8,9],
        'seed_selection':'8/9 prior other-protocol exposure disclosed; no corrected-protocol tuning exposure found','initialization_hashes':init,'cases':series,'teacher_cache':'warm continuation after retained original seeds',
        'selected_checkpoint':'last completed curriculum checkpoint; selected=final, no performance selection','interactions_per_arm_seed':34560,'updates_per_arm_seed':120,
        'frozen_hashes':{p:sha(ROOT/p) for p in sorted(paths)},'packages':installed,'torch_threads':torch.get_num_threads(),
        'commands':['python application_study_five_seeds/study.py smoke','python application_study_five_seeds/study.py train','python application_study_five_seeds/study.py evaluate','python application_study_five_seeds/analyze.py','python application_study_five_seeds/validate.py','python application_study_five_seeds/seal.py']})
    print('FROZEN',sha(OUT/'APP5_RUN_MANIFEST.json'),flush=True)
def state(arm,label,name,seed,elapsed=0):
    result=corrected.original._arm_checkpoint(arm,label,name,seed,elapsed)
    result['python_rng_state']=random.getstate(); result['all_optimizer_states']={k:v.state_dict() for k,v in vars(arm).items() if isinstance(v,torch.optim.Optimizer)}
    return result
def instrument(arm,label,name,seed,folder):
    arm=corrected.instrument(arm,label,seed,folder)
    orig=arm.train_task; index=[0]
    def capture(self,*args,**kwargs):
        result=orig(*args,**kwargs)
        source=folder/'latest_stage_state.pt'; saved=torch.load(source,weights_only=False)
        saved['python_rng_state']=random.getstate(); saved['all_optimizer_states']={k:v.state_dict() for k,v in vars(self).items() if isinstance(v,torch.optim.Optimizer)}
        torch.save(saved,folder/f'stage_{index[0]:02d}_state.pt'); index[0]+=1
        return result
    arm.train_task=types.MethodType(capture,arm); return arm
def smoke():
    verify(); _load_bc_policy(); gains=json.loads((ROOT/'results/critics/pid_gains_frozen.json').read_text()); results=[]
    from agents.safety_layers import ConstraintPID
    for label,name in LABELS:
        states=[]
        recording_add=corrected.q1.RolloutBuffer.add; recording_as=corrected.q1.RolloutBuffer.as_tensors
        for logging in [False,True]:
            corrected.q1.RolloutBuffer.add=recording_add if logging else corrected.old_add
            corrected.q1.RolloutBuffer.as_tensors=recording_as if logging else corrected.old_as
            arm=corrected.original.build_stage4_arm(name,seed=8)
            if logging: arm=instrument(arm,label,name,8,OUT/'smoke'/label)
            g=gains['pid']; arm.configure_pids(ConstraintPID(**g,budget=0),ConstraintPID(**g,budget=.005))
            env=corrected.original._make_env(8)
            if logging: corrected.active['env']=env
            arm.train_task(env,(0,2190),4,d_at_start=0,seed=8,episode_len=24,accum_episodes=4)
            states.append((module_hashes(arm),torch.get_rng_state().clone(),np.random.get_state(),arm.snapshot_diagnostics()))
        corrected.q1.RolloutBuffer.add=recording_add; corrected.q1.RolloutBuffer.as_tensors=recording_as
        a,b=states; assert a[0]==b[0] and torch.equal(a[1],b[1]); assert np.array_equal(a[2][1],b[2][1]) and a[2][2:]==b[2][2:]; assert a[3]==b[3]
        results.append({'controller':label,'transitions':96,'modules_rng_diagnostics_identical':True})
    # The imported passive buffer wrapper requires active env; disable it for off path via a harmless holder.
    dump(OUT/'training_logging_equivalence.json',results); print('SMOKE PASS',results,flush=True)
def train():
    m=verify(); _load_bc_policy(); gains=json.loads((ROOT/'results/critics/pid_gains_frozen.json').read_text())
    base=corrected.original.build_stage4_arm; (OUT/'checkpoints').mkdir(exist_ok=True)
    for s in SEEDS:
        for label,name in LABELS:
            target=OUT/'checkpoints'/f'{label}_seed{s}.pt'
            if target.exists(): continue
            folder=OUT/'transitions'/f'{label}_seed{s}'
            assert not folder.exists(),'Preserve and diagnose interrupted training before identical rerun'
            def builder(arm_name,seed=s):
                arm=base(arm_name,seed=seed); assert module_hashes(arm)==m['initialization_hashes'][f'{label}_seed{s}']
                folder.mkdir(parents=True); torch.save(state(arm,label,name,s),folder/'initial_state.pt')
                return instrument(arm,label,name,s,folder)
            corrected.original.build_stage4_arm=builder
            print('TRAIN',label,s,flush=True); tick=time.perf_counter()
            try: arm=corrected.original._train_curriculum(name,s,gains)
            finally: corrected.original.build_stage4_arm=base
            ck=state(arm,label,name,s,time.perf_counter()-tick); ck['selection']='final curriculum; no annual selection'; torch.save(ck,target)
            shutil.copyfile(target,OUT/'checkpoints'/f'{label}_seed{s}_selected.pt')
            dump(OUT/f'{label}_seed{s}_training.json',{'controller':label,'seed':s,'seconds':ck['training_seconds'],'checkpoint_sha256':sha(target),'initialization_hashes':m['initialization_hashes'][f'{label}_seed{s}']})
            print('TRAIN DONE',label,s,ck['training_seconds'],flush=True)
def evaluate():
    verify(); (OUT/'annual_logs').mkdir(exist_ok=True); (OUT/'evaluations').mkdir(exist_ok=True)
    manifest_sha=sha(OUT/'APP5_RUN_MANIFEST.json')
    for s in SEEDS:
        for label in ['EA-PI-PPO','LagPI','BCStatic','MPC-PreviousDay']:
            target=OUT/'evaluations'/f'{label}_seed{s}.json'
            if target.exists(): continue
            cp=OUT/'checkpoints'/f'{label}_seed{s}.pt' if label in ['EA-PI-PPO','LagPI'] else (ROOT/'results/bc/bc_policy_seed0.pt' if label=='BCStatic' else None)
            c=load_learned(cp)[0] if label in ['EA-PI-PPO','LagPI'] else (load_bc(cp) if label=='BCStatic' else r4.PracticalMPCController('previous_day',48,.20,solver_time_limit_seconds=5,mip_relative_gap=1e-4))
            with gzip.open(OUT/'annual_logs'/f'{label}_seed{s}.jsonl.gz','wt',encoding='utf-8',compresslevel=5) as f:
                ob=Observer(c,label,s,None); policy=getattr(c,'policy',c)
                if hasattr(policy,'act_deterministic'):
                    actual=policy.act_deterministic
                    def capture(obs):
                        result=actual(obs); ob.raw=float(result.detach().numpy()[0,0]); return result
                    policy.act_deterministic=capture
                counts={'soft_reserve_interventions':0,'hard_floor_interventions':0}
                if hasattr(c,'_apply_reserve_shield'):
                    reserve=c._apply_reserve_shield
                    def monitored(u,e):
                        result=reserve(u,e); counts['soft_reserve_interventions']+=int(result[1]>1e-6 and not result[2]); counts['hard_floor_interventions']+=int(result[2]); return result
                    c._apply_reserve_shield=monitored
                class Logged(BASE):
                    def step(self,a):
                        ob.before(self); result=super().step(a)
                        record=ob.after(self,a,result[1],result[3])
                        record['checkpoint']=str(cp.relative_to(ROOT)).replace('\\','/') if cp else None
                        record['run_manifest_sha256']=manifest_sha
                        record['policy_mean_provenance']='captured existing deterministic inference output' if ob.raw is not None else 'not applicable: MPC'
                        f.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
                        return result
                r4.H2MicrogridEnv=Logged
                print('EVALUATE',label,s,flush=True)
                try: row=r4.evaluate(c,s)
                finally: r4.H2MicrogridEnv=BASE
            row.update(controller=label,seed=s,checkpoint_path=str(cp.relative_to(ROOT)).replace('\\','/') if cp else None,checkpoint_sha256=sha(cp) if cp else None,**counts)
            dump(target,row); print('EVAL DONE',label,s,row['EENS_kWh'],row['curtailment_kWh'],flush=True)
if __name__=='__main__':
    # Match the exact recoverable training environment's CPU setting (recorded before execution).
    torch.set_num_threads(1 if MODE=='evaluate' else 4)
    {'freeze':freeze,'smoke':smoke,'train':train,'evaluate':evaluate}[MODE]()
