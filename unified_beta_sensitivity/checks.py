"""Deterministic fixed-batch and short integration verification, not study outcomes."""
import sys,copy,gzip,json,types
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from unified_beta_sensitivity import core as c
from envs.h2_microgrid import H2MicrogridEnv
OUT=Path(__file__).resolve().parent
def equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def fixture():
    p=ROOT/'correction_experiment_r2/transitions/EA-PI-PPO_seed5/update_0000.npz'
    with np.load(p) as z:
        keys=['obs','actions_raw','log_probs','rewards','vR','vR_next','vS','vS_next','vSH','vSH_next','c_soc','c_shed']
        buf={k:torch.tensor(z[k]) for k in keys};buf.update(episode_end=z['episode_end'].tolist(),terminated=z['terminated'].tolist(),next_observations=z['next_observations'],time_after_step=z['time_after_step'])
    memory=torch.load(ROOT/'correction_experiment_r2/checkpoints/EA-PI-PPO_seed5.pt',weights_only=False)['memory_state']['data']
    return buf,memory
def run():
    torch.set_num_threads(4);folder=OUT/'verification';folder.mkdir(exist_ok=True);results={}
    assert c.s4.PIWithBCAnchor.memory_beta==1.;assert c.sha(ROOT/'results/bc/bc_policy_seed0.pt')==c.TEACHER_SHA
    c.s4._BC_CACHE=None;a=c.build(5,1);b=c.build(5,1)
    assert equal(c.snapshot(a),c.snapshot(b));results['cold_warm_student_optimizer_streams_exact']=True
    state=c.snapshot(a);c.ensure_teacher();assert equal(state,c.snapshot(a));results['teacher_loading_leaves_training_streams_unchanged']=True
    teacher_before=c.tensor_hash(a.memory.bc_policy.state_dict())
    buf,memory=fixture();indices=np.arange(32);params=lambda arm:[p for p in arm.policy.parameters() if p.requires_grad]
    gradients=[];reference=None;maxerr=0.;lossrows=[]
    for beta in c.BETAS:
        arm=c.build(5,beta);arm.memory.data=copy.deepcopy(memory);arm.pid_soc.lambda_val=.4;arm.pid_shed.lambda_val=.7
        before=arm.streams.state();terms=c.fixed_terms(arm,buf,indices)
        current={k:v.detach().clone() for k,v in terms.items() if k not in ['MSE','weighted_anchor']}
        if reference is None:reference=current
        else:assert equal(current,reference)
        gppo=torch.autograd.grad(terms['ppo'],params(arm),retain_graph=True)
        gmse=torch.autograd.grad(terms['MSE'],params(arm),retain_graph=True)
        actual=torch.autograd.grad(terms['ppo']+terms['weighted_anchor'],params(arm))
        error=max(float((g-a-beta*b).abs().max()) for g,a,b in zip(actual,gppo,gmse));maxerr=max(maxerr,error);assert error<2e-6
        assert abs(float(terms['weighted_anchor'].detach())-beta*float(terms['MSE'].detach()))<1e-7
        assert equal(before,arm.streams.state())
        lossrows.append({'beta':beta,'ppo_loss':float(terms['ppo'].detach()),'critic_loss':float(terms['critic'].detach()),'MSE':float(terms['MSE'].detach()),'anchor_loss':float(terms['weighted_anchor'].detach()),'gradient_decomposition_error':error})
    results['fixed_batch_reward_cost_PPO_critic_identical_all_betas']=True;results['positive_beta_independent_MSE_loss_gradient_scaling']=True;results['max_gradient_decomposition_error']=maxerr
    def updated(beta,disabled=False,logging=False):
        arm=c.build(5,beta,folder=folder,logging=logging,anchor_disabled=disabled);arm.memory.data=copy.deepcopy(memory);arm.pid_soc.lambda_val=.4;arm.pid_shed.lambda_val=.7
        grad=[];step=arm.policy_opt.step
        def capture(*args,**kwargs):grad.append([p.grad.detach().clone() for p in params(arm)]);return step(*args,**kwargs)
        arm.policy_opt.step=capture
        global_t=torch.get_rng_state().clone();global_n=np.random.get_state()
        if logging:
            with gzip.open(folder/'fixed_update_loss.jsonl.gz','wt') as f:arm.loss_handle=f;arm._ppo_update(copy.deepcopy(buf))
        else:arm._ppo_update(copy.deepcopy(buf))
        assert torch.equal(global_t,torch.get_rng_state()) and equal(global_n,np.random.get_state())
        return arm,grad
    a,ga=updated(0);b,gb=updated(0,disabled=True)
    assert equal(ga,gb) and equal(c.snapshot(a),c.snapshot(b));results['zero_vs_disabled_exact_gradients_optimizer_updates_rng']=True
    a,ga=updated(1);b,gb=updated(1);assert equal(ga,gb) and equal(c.snapshot(a),c.snapshot(b));results['repeat_fixed_batch_update_exact']=True
    b,gb=updated(1,logging=True);assert equal(ga,gb) and equal(c.snapshot(a),c.snapshot(b));results['fixed_update_logging_exact']=True
    captures=[]
    for logging in [False,True]:
        arm=c.build(5,1,folder=folder/'collector',logging=logging)
        if logging:arm.folder.mkdir(exist_ok=True)
        env=H2MicrogridEnv(str(ROOT/'configs/env.json'),seed=5);captured=[];orig=arm._ppo_update
        def observe(self,buf):captured.append(copy.deepcopy(buf));return orig(buf)
        arm._ppo_update=types.MethodType(observe,arm);gt=torch.get_rng_state().clone();gn=np.random.get_state()
        with gzip.open(folder/f'collector_loss_{logging}.jsonl.gz','wt') as f:
            arm.loss_handle=f;arm.train_task(env,(0,2190),4,d_at_start=0,seed=5,episode_len=24,accum_episodes=4,soc_low_prob=.5,soc_reserve=.35,soc_shaping_coef=2.,curtail_coef=.01,soc_reserve_shield=.42,soc_floor_hard=.21)
        assert torch.equal(gt,torch.get_rng_state()) and equal(gn,np.random.get_state())
        captures.append((c.snapshot(arm,env),captured))
    assert equal(captures[0],captures[1]);results['96_transition_integration_logging_outputs_parameters_optimizers_rng_exact']=True
    assert teacher_before==c.tensor_hash(arm.memory.bc_policy.state_dict()) and all(not p.requires_grad for p in arm.memory.bc_policy.parameters());results['teacher_frozen']=True
    # Independent epoch addresses must not depend on another coefficient's early stopping.
    x=c.Streams(5);y=c.Streams(5);x.permutation(96,0,0);x.permutation(96,0,1)
    assert np.array_equal(x.permutation(288,1,0),y.permutation(288,1,0));results['permutation_schedule_update_indexed']=True
    (OUT/'generated_collector.py').write_text(c.COLLECT_SOURCE,encoding='utf-8');(OUT/'generated_update.py').write_text(c.UPDATE_SOURCE,encoding='utf-8')
    c.dump(folder/'fixed_batch_loss_checks.json',lossrows);c.dump(OUT/'checks_result.json',results)
    print(json.dumps(results,indent=2))
if __name__=='__main__':run()
