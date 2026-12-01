"""Bounded correction run; original R2 curriculum with passive diagnostics."""
import sys, json, time, types, hashlib, zipfile, subprocess
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
mode=sys.argv[1] if len(sys.argv)>1 else 'smoke'
sys.argv=[sys.argv[0],'--seeds','5','6','7','--output-dir',str(OUT/'train')]
import experiments.run_curriculum_L1g as original
import agents.ppo_q1_arms as q1
from agents.ppo_stage4_arms import build_stage4_arm
from experiments.run_v2_r2_reconstruction import evaluate, load_learned

active={}
old_add=q1.RolloutBuffer.add
def recording_add(self,*args,**kwargs):
    old_add(self,*args,**kwargs)
    if not hasattr(self,'audit_next_obs'):self.audit_next_obs=[];self.audit_time=[]
    self.audit_next_obs.append(active['env']._obs().copy())
    self.audit_time.append(int(active['env'].t))
q1.RolloutBuffer.add=recording_add
old_as=q1.RolloutBuffer.as_tensors
def recording_as(self):
    buf=old_as(self)
    buf['next_observations']=np.array(self.audit_next_obs)
    buf['time_after_step']=np.array(self.audit_time)
    return buf
q1.RolloutBuffer.as_tensors=recording_as

def instrument(arm,label,seed,folder):
    folder.mkdir(parents=True,exist_ok=True)
    orig_update=arm._ppo_update
    orig_train=arm.train_task
    context={'update':0,'episode':0,'task':0,'stage':0}
    def train(self,env,task_range,n_episodes,*args,**kwargs):
        active['env']=env
        context['task']=task_range[0]//2190
        context['stage']=kwargs.get('episode_len',24)
        result=orig_train(env,task_range,n_episodes,*args,**kwargs)
        state=original._arm_checkpoint(self,label,self.arm_name,seed,0.)
        state['runner_context']=dict(context)
        state['environment_rng_state']=env.rng.bit_generator.state
        state['environment_state']={k:getattr(env,k) for k in ['t','soc','d','p_el_prev','p_fc_prev','u_prev']}
        torch.save(state,folder/'latest_stage_state.pt')
        return result
    def update(self,buf):
        arrays={k:(v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k,v in buf.items()}
        end=buf['episode_end'];term=buf['terminated']
        ar,rr=q1.compute_gae(buf['rewards'],buf['vR'],buf['vR_next'],end,terminated=term)
        arrays['reward_advantage_raw']=ar;arrays['reward_return']=rr
        z=lambda x:(x-x.mean())/(x.std(ddof=1)+1e-8)
        combined=z(ar)
        meta={**context,'label':label,'seed':seed,'normalization':{},'PI_before':{}}
        for key,c,v,vn,pid in [('soc','c_soc','vS','vS_next','pid_soc'),('shed','c_shed','vSH','vSH_next','pid_shed')]:
            ret=q1.compute_cost_return(buf[c],end,v_next=buf[vn],terminated=term)
            adv=ret-arrays[v]
            arrays[key+'_return']=ret;arrays[key+'_advantage_raw']=adv
            norm=z(adv) if adv.std(ddof=1)>1e-8 else adv.copy()
            arrays[key+'_advantage_normalized']=norm
            multiplier=getattr(self,pid).current_lambda()
            meta['normalization'][key]={'mean':float(adv.mean()),'std_unbiased':float(adv.std(ddof=1))}
            meta['PI_before'][key]=dict(getattr(self,pid).__dict__)
            if multiplier>0 and adv.std(ddof=1)>1e-8:combined=combined-multiplier*norm
        arrays['reward_advantage_normalized']=z(ar)
        arrays['combined_advantage']=combined/(1+self.pid_soc.current_lambda()+self.pid_shed.current_lambda())
        arrays['episode_id']=context['episode']+np.r_[0,np.cumsum(np.array(end,dtype=int)[:-1])]
        arrays['terminated']=np.array(term,dtype=bool)
        arrays['truncated']=np.array(end,dtype=bool)&~arrays['terminated']
        assert np.isfinite(rr).all() and all(np.isfinite(arrays[k]).all() for k in ['soc_return','shed_return'])
        orig_update(buf)
        meta['PI_after']={k:dict(getattr(self,'pid_'+k).__dict__) for k in ['soc','shed']}
        number=context['update']
        np.savez_compressed(folder/f'update_{number:04d}.npz',**arrays)
        (folder/f'update_{number:04d}.json').write_text(json.dumps(meta,indent=2)+'\n')
        context['episode']+=sum(end);context['update']+=1
    arm.train_task=types.MethodType(train,arm)
    arm._ppo_update=types.MethodType(update,arm)
    return arm

def main():
    gains=json.loads((ROOT/'results/critics/pid_gains_frozen.json').read_text())
    if mode=='smoke':
        for name in ['PPOLagPI','PIWithBCAnchor']:
            arm=instrument(build_stage4_arm(name,seed=5),name,5,OUT/'smoke'/name)
            from agents.safety_layers import ConstraintPID
            g=gains['pid']
            arm.configure_pids(ConstraintPID(**g,budget=0),ConstraintPID(**g,budget=.005))
            env=original._make_env(5)
            arm.train_task(env,(0,2190),4,d_at_start=0,seed=5,episode_len=24,accum_episodes=4)
        print('SMOKE PASS both production update paths;4 episodes each',flush=True)
        return
    manifest=json.loads((OUT/'CORRECTION_RUN_MANIFEST.json').read_text())
    for path,digest in manifest['frozen_hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    checkpoints=OUT/'checkpoints';checkpoints.mkdir(exist_ok=True)
    base_builder=original.build_stage4_arm
    rows=[]
    for seed in [5,6,7]:
        for label,name in [('EA-PI-PPO','PIWithBCAnchor'),('LagPI','PPOLagPI')]:
            print('TRAIN',label,seed,flush=True)
            def builder(arm_name,seed=seed):
                return instrument(base_builder(arm_name,seed=seed),label,seed,OUT/'transitions'/f'{label}_seed{seed}')
            original.build_stage4_arm=builder
            tick=time.perf_counter()
            arm=original._train_curriculum(name,seed,gains)
            elapsed=time.perf_counter()-tick
            ckpt=original._arm_checkpoint(arm,label,name,seed,elapsed)
            ckpt['training_status']='corrected_training'
            path=checkpoints/f'{label}_seed{seed}.pt';torch.save(ckpt,path)
            original.build_stage4_arm=base_builder
            print('EVALUATE',label,seed,flush=True)
            row=evaluate(label,seed,lambda obs,env:float(arm.select_action_eval(torch.tensor(obs,dtype=torch.float32).unsqueeze(0),env)),path,elapsed)
            row['training_status']='corrected_training'
            rows.append(row)
            (OUT/'corrected_partial_results.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(label,seed,'EENS',row['EENS_kWh'],'curtail',row['curtailment_kWh'],flush=True)
    (OUT/'corrected_results_raw.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()
