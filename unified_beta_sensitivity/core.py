"""One corrected EA trainer with explicit random streams; historical files untouched."""
import ast,copy,hashlib,inspect,json,textwrap,types
from pathlib import Path
import numpy as np
import torch
from agents import ppo_q1_arms as q1,ppo_stage4_arms as s4
from agents.safety_layers import ConstraintPID

ROOT=Path(__file__).resolve().parents[1]
TEACHER_SHA='b74c2aa3d833a2f49e47cc87b2bafbfc2e3365396063d875adc52c2d3bf8bd68'
q1.GAE_LAMBDA=.99
q1.set_critic_dir(str(ROOT/'results/critics_L1b'))
BETAS=[0.,.1,.3,1.,3.,10.]
SEEDS=[5,6,7,8,9]
def derive(seed,stream,*indices):
    raw='|'.join(map(str,('unified-beta-v1',int(seed),stream,*indices))).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4],'big')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jsonable(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x
def dump(path,x):Path(path).write_text(json.dumps(jsonable(x),indent=2,allow_nan=False)+'\n',encoding='utf-8')
def tensor_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def ensure_teacher():
    assert sha(ROOT/'results/bc/bc_policy_seed0.pt')==TEACHER_SHA
    # Both cache paths are isolated from global and explicit training RNGs.
    saved=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]): teacher=s4._load_bc_policy()
    finally:np.random.set_state(saved)
    teacher.eval()
    for p in teacher.parameters():p.requires_grad_(False)
    return teacher
class Streams:
    def __init__(self,seed):
        self.seed=int(seed)
        self.seeds={k:derive(seed,k) for k in ['initialization','action','minibatch','episode','regularization','diagnostics']}
        self.initialization=torch.Generator(device='cpu').manual_seed(self.seeds['initialization'])
        self.action=torch.Generator(device='cpu').manual_seed(self.seeds['action'])
        self.minibatch=torch.Generator(device='cpu').manual_seed(self.seeds['minibatch'])
        self.episode=np.random.default_rng(self.seeds['episode'])
        self.regularization=np.random.default_rng(self.seeds['regularization']) # unused: all-memory loss
        self.diagnostics=np.random.default_rng(self.seeds['diagnostics']) # unused: deterministic diagnostics
        self.permutation_calls=[]
    def reset_episode(self):self.episode=np.random.default_rng(self.seeds['episode'])
    def permutation(self,T,update,epoch):
        seed=derive(self.seed,'minibatch',int(update),int(epoch))
        self.minibatch.manual_seed(seed)
        result=torch.randperm(T,generator=self.minibatch).numpy()
        self.permutation_calls.append({'update':int(update),'epoch':int(epoch),'T':int(T),'seed':seed,'permutation_sha256':hashlib.sha256(result.tobytes()).hexdigest()})
        return result
    def state(self):
        return {'seeds':dict(self.seeds),'initialization':self.initialization.get_state().clone(),'action':self.action.get_state().clone(),'minibatch':self.minibatch.get_state().clone(),
                'episode':copy.deepcopy(self.episode.bit_generator.state),'regularization':copy.deepcopy(self.regularization.bit_generator.state),'diagnostics':copy.deepcopy(self.diagnostics.bit_generator.state),'permutation_calls':copy.deepcopy(self.permutation_calls)}
class Buffer(q1.RolloutBuffer):
    def __init__(self):super().__init__();self.next_obs=[];self.times=[]
    def add(self,*args,audit_next_observation,audit_time,**kwargs):
        super().add(*args,**kwargs);self.next_obs.append(audit_next_observation);self.times.append(audit_time)
    def as_tensors(self):
        x=super().as_tensors();x.update(next_observations=np.array(self.next_obs),time_after_step=np.array(self.times));return x

def dotted(node):
    if isinstance(node,ast.Name):return node.id
    if isinstance(node,ast.Attribute):return dotted(node.value)+'.'+node.attr
    return ''
class CollectorTransform(ast.NodeTransformer):
    def visit_Call(self,node):
        node=self.generic_visit(node);name=dotted(node.func)
        mapping={'np.random.seed':'self.streams.reset_episode','np.random.randint':'self.streams.episode.integers','np.random.rand':'self.streams.episode.random','np.random.uniform':'self.streams.episode.uniform'}
        if name in mapping:
            node.func=ast.parse(mapping[name],mode='eval').body
            if name=='np.random.seed':node.args=[]
        if name=='buffer.add':
            node.keywords.extend([ast.keyword(arg='audit_next_observation',value=ast.parse('next_obs.copy()',mode='eval').body),ast.keyword(arg='audit_time',value=ast.parse('int(env.t)',mode='eval').body)])
        return node
class UpdateTransform(ast.NodeTransformer):
    def visit_For(self,node):
        node=self.generic_visit(node)
        if isinstance(node.iter,ast.Call) and dotted(node.iter.func)=='range' and any(isinstance(a,ast.Name) and a.id=='N_EPOCHS' for a in node.iter.args):node.target=ast.Name(id='epoch_index',ctx=ast.Store())
        return node
    def visit_Call(self,node):
        if isinstance(node.func,ast.Attribute) and node.func.attr=='numpy' and isinstance(node.func.value,ast.Call) and dotted(node.func.value.func)=='torch.randperm':
            return ast.parse('self.streams.permutation(T,self.update_count,epoch_index)',mode='eval').body
        return self.generic_visit(node)
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        if any(isinstance(t,ast.Name) and t.id=='adv_combined' for t in node.targets):
            if isinstance(node.value,ast.Call) and dotted(node.value.func)=='adv_R_t.clone':return [*ast.parse('norm_adv_soc=torch.zeros_like(adv_R_t)\nnorm_adv_shed=torch.zeros_like(adv_R_t)').body,node]
            if isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Sub):
                text=ast.unparse(node.value)
                if 'lam_soc * adv_soc' in text:return [node,*ast.parse('norm_adv_soc=adv_soc').body]
                if 'lam_shed * adv_shed' in text:return [node,*ast.parse('norm_adv_shed=adv_shed').body]
        return node
    def visit_Expr(self,node):
        node=self.generic_visit(node)
        if isinstance(node.value,ast.Call) and dotted(node.value.func)=='torch.nn.utils.clip_grad_norm_' and isinstance(node.value.args[0],ast.ListComp):
            return ast.Assign(targets=[ast.Name(id='actor_grad_norm',ctx=ast.Store())],value=node.value)
        return node
    def visit_AugAssign(self,node):
        node=self.generic_visit(node)
        if isinstance(node.target,ast.Name) and node.target.id=='total_kl':return [*ast.parse('self._observe_minibatch(locals())').body,node]
        return node
def transformed(fn,transform,namespace,name):
    tree=ast.parse(textwrap.dedent(inspect.getsource(fn)));tree=transform().visit(tree);tree.body[0].name=name;ast.fix_missing_locations(tree)
    source=ast.unparse(tree)+'\n';scope=dict(namespace);scope['RolloutBuffer']=Buffer
    exec(compile(source,f'<unified:{name}>','exec'),scope)
    return scope[name],source
COLLECT,COLLECT_SOURCE=transformed(q1.BasePPOArm.train_task,CollectorTransform,vars(q1),'collect_unified')
UPDATE,UPDATE_SOURCE=transformed(s4._Stage4Base._ppo_update,UpdateTransform,vars(s4),'update_unified')

class UnifiedArm(s4.PIWithBCAnchor):
    def train_task(self,*args,**kwargs):return COLLECT(self,*args,**kwargs)
    def _policy_extra_loss(self):
        extra=super()._policy_extra_loss()
        return torch.zeros_like(extra).detach() if self.anchor_disabled else extra
    def _ppo_update(self,buf):
        before=self.streams.state();meta={'task':self.task_index,'stage':self.stage_index,'update':self.update_count,'beta':self.memory_beta,'seed':self.study_seed,'PI_before':{k:copy.deepcopy(getattr(self,'pid_'+k).__dict__) for k in ['soc','shed']}}
        arrays={k:v.detach().numpy() if torch.is_tensor(v) else np.asarray(v) for k,v in buf.items()}
        ar,rr=q1.compute_gae(buf['rewards'],buf['vR'],buf['vR_next'],buf['episode_end'],terminated=buf['terminated']);arrays.update(reward_advantage_raw=ar,reward_return=rr)
        z=lambda a:(a-a.mean())/(a.std(ddof=1)+1e-8)
        combined=z(ar)
        for key,cost,current,nxt in [('soc','c_soc','vS','vS_next'),('shed','c_shed','vSH','vSH_next')]:
            ret=q1.compute_cost_return(buf[cost],buf['episode_end'],v_next=buf[nxt],terminated=buf['terminated']);adv=ret-arrays[current];norm=z(adv) if adv.std(ddof=1)>1e-8 else adv.copy()
            arrays.update({key+'_return':ret,key+'_advantage_raw':adv,key+'_advantage_normalized':norm})
            lam=getattr(self,'pid_'+key).current_lambda()
            if lam>0 and adv.std(ddof=1)>1e-8:combined-=lam*norm
        arrays.update(reward_advantage_normalized=z(ar),combined_advantage=combined/(1+self.pid_soc.current_lambda()+self.pid_shed.current_lambda()),
                      episode_id=self.episode_counter+np.r_[0,np.cumsum(np.array(buf['episode_end'],dtype=int)[:-1])],truncated=np.array(buf['episode_end'])&~np.array(buf['terminated']))
        number=self.update_count;UPDATE(self,buf)
        self.episode_counter+=sum(buf['episode_end'])
        if self.logging:
            after=self.streams.state()
            for key in ['action','minibatch']:
                arrays['rng_'+key+'_before']=before[key].numpy();arrays['rng_'+key+'_after']=after[key].numpy()
            meta.update(PI_after={k:copy.deepcopy(getattr(self,'pid_'+k).__dict__) for k in ['soc','shed']},episode_rng_before=before['episode'],episode_rng_after=after['episode'],permutations=after['permutation_calls'][len(before['permutation_calls']):])
            np.savez_compressed(self.folder/f'update_{number:04d}.npz',**arrays);dump(self.folder/f'update_{number:04d}.json',meta)
    def _observe_minibatch(self,v):
        if not self.logging:return
        with torch.no_grad():
            ratio=v['ratio'].detach();clipped=ratio.clamp(1-s4.CLIP_RATIO,1+s4.CLIP_RATIO);branch=torch.where(v['surr1']<=v['surr2'],ratio,clipped);b=v['b'];den=v['normalizer']
            reward=-float((branch*v['adv_R_t'][b]/den).mean());soc=float((branch*v['lam_soc']*v['norm_adv_soc'][b]/den).mean());shed=float((branch*v['lam_shed']*v['norm_adv_shed'][b]/den).mean())
            row={'seed':self.study_seed,'beta':self.memory_beta,'update':self.update_count,'epoch':v['epoch_index'],'minibatch':v['i']//s4.BATCH_SIZE,
                 'PPO_actor_loss':float(v['policy_loss'].detach()),'reward_branch_loss':reward,'SOC_branch_loss':soc,'shed_branch_loss':shed,'decomposition_residual':float(v['policy_loss'].detach())-reward-soc-shed,
                 'expert_MSE':float(self._last_memory_loss),'weighted_anchor_loss':float(v['extra_loss'].detach()),'total_actor_loss':float(v['total_loss'].detach()),'critic_Huber_loss':float(v['value_loss'].detach()),
                 'lambda_SOC':v['lam_soc'],'lambda_shed':v['lam_shed'],'advantage_denominator':den,'actor_grad_norm_before_clip':float(v['actor_grad_norm']),'empirical_KL':float(v['kl']),'memory_states':self.memory.total_states()}
        self.loss_handle.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')

def build(seed,beta,folder=None,logging=False,anchor_disabled=False):
    streams=Streams(seed);ensure_teacher();numpy_state=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(streams.initialization.get_state())
            arm=UnifiedArm(seed=streams.seeds['initialization'])
            streams.initialization.set_state(torch.get_rng_state())
    finally:np.random.set_state(numpy_state)
    arm.streams=streams;arm.study_seed=int(seed);arm.memory_beta=float(beta);arm.anchor_disabled=anchor_disabled
    arm.logging=logging;arm.folder=folder;arm.loss_handle=None;arm.episode_counter=0;arm.task_index=0;arm.stage_index=0
    gains=json.loads((ROOT/'results/critics/pid_gains_frozen.json').read_text());g=gains['pid']
    arm.configure_pids(ConstraintPID(**g,budget=0,lambda_max=gains['lambda_max'],derivative_smoothing=gains['derivative_smoothing']),ConstraintPID(**g,budget=.005,lambda_max=gains['lambda_max'],derivative_smoothing=gains['derivative_smoothing']))
    def sample(policy,obs):
        mean,std=policy.forward(obs);noise=torch.randn(mean.shape,generator=streams.action,dtype=mean.dtype,device=mean.device);action=mean+std*noise
        return action,torch.distributions.Normal(mean,std).log_prob(action).sum(dim=-1),mean
    arm.policy.sample=types.MethodType(sample,arm.policy)
    return arm
def model_hashes(arm):return {k:tensor_hash(getattr(arm,k).state_dict()) for k in ['policy','reward_critic','soc_critic','shed_critic']}
def snapshot(arm,env=None):
    x={'modules':{k:copy.deepcopy(getattr(arm,k).state_dict()) for k in ['policy','reward_critic','soc_critic','shed_critic']},'optimizers':{k:copy.deepcopy(v.state_dict()) for k,v in vars(arm).items() if isinstance(v,torch.optim.Optimizer)},
       'streams':arm.streams.state(),'PI':{k:copy.deepcopy(getattr(arm,'pid_'+k).__dict__) for k in ['soc','shed']},'memory':copy.deepcopy(arm.memory.data),'memory_recent_SOC':list(arm.memory.recent_soc_history),
       'seed':arm.study_seed,'beta':arm.memory_beta,'update_count':arm.update_count,'episode_count':arm.episode_counter,'task':arm.task_index,'stage':arm.stage_index,'eval_state':{'soc_reserve_shield':arm.soc_reserve_shield,'soc_floor_hard':arm.soc_floor_hard},'diagnostics':arm.snapshot_diagnostics()}
    if env is not None:x['env']={**{k:getattr(env,k) for k in ['t','soc','d','p_el_prev','p_fc_prev','u_prev']},'rng_state':copy.deepcopy(env.rng.bit_generator.state)}
    return x
def fixed_terms(arm,buf,indices):
    """Independent fixed-batch algebra used only in verification."""
    ar,rr=q1.compute_gae(buf['rewards'],buf['vR'],buf['vR_next'],buf['episode_end'],terminated=buf['terminated']);a=torch.tensor(ar);a=(a-a.mean())/(a.std()+1e-8)
    ls=arm.pid_soc.current_lambda();lh=arm.pid_shed.current_lambda();combined=a.clone();cs=torch.zeros_like(a);ch=torch.zeros_like(a)
    for cost,v,vn,lam,which in [('c_soc','vS','vS_next',ls,'soc'),('c_shed','vSH','vSH_next',lh,'shed')]:
        ret=torch.tensor(q1.compute_cost_return(buf[cost],buf['episode_end'],v_next=buf[vn],terminated=buf['terminated']));adv=ret-buf[v]
        if lam>0 and adv.std()>1e-8:
            adv=(adv-adv.mean())/(adv.std()+1e-8);combined-=lam*adv
            if which=='soc':cs=adv
            else:ch=adv
    combined/=(1+ls+lh);new_lp,_=arm.policy.evaluate(buf['obs'][indices],buf['actions_raw'][indices]);ratio=(new_lp-buf['log_probs'][indices]).clamp(-s4.LOG_RATIO_CLIP,s4.LOG_RATIO_CLIP).exp()
    ppo=-torch.minimum(ratio*combined[indices],ratio.clamp(1-s4.CLIP_RATIO,1+s4.CLIP_RATIO)*combined[indices]).mean()
    mo,mt,_=arm.memory.get_tensors();mse=((arm.policy(mo)[0]-mt)**2).mean() if mo is not None else torch.tensor(0.)
    critic=torch.nn.functional.smooth_l1_loss(arm.reward_critic(buf['obs'][indices]),torch.tensor(rr)[indices])
    return {'ppo':ppo,'MSE':mse,'weighted_anchor':arm._policy_extra_loss(),'critic':critic,'reward_advantage':a,'SOC_advantage':cs,'shed_advantage':ch,'combined_advantage':combined,'reward_return':torch.tensor(rr)}
