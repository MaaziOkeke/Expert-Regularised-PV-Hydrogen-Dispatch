"""Observational frozen annual replay; never trains or changes production code."""
import sys, json, gzip, hashlib, time, argparse, subprocess
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_v2_r4 as r4
from experiments.run_v2_r2_reconstruction import load_bc, load_learned
from agents.mpc_v2_controller import persistence_forecast, previous_day_source_index
from baselines.rule_based import RuleBasedController
from agents.safety_layers import CommandShield
BASE=r4.H2MicrogridEnv
OUT=ROOT/'annual_logging_replay'
NAMES=['EA-PI-PPO','LagPI','BCStatic','MPC-PreviousDay']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def checkpoint(name,s):
    if name in NAMES[:2]: return f'correction_experiment_r2/checkpoints/{name}_seed{s}.pt'
    if name=='BCStatic': return 'results/bc/bc_policy_seed0.pt'
    return None
def factory(name,s):
    p=checkpoint(name,s)
    if name in NAMES[:2]: return load_learned(ROOT/p)[0]
    if name=='BCStatic': return load_bc(ROOT/p)
    return r4.PracticalMPCController('previous_day',horizon=48,terminal_soc_target=.20,solver_time_limit_seconds=5,mip_relative_gap=1e-4)
def clean(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    return x
class Observer:
    def __init__(self,c,name,seed,handle=None):
        self.c,self.name,self.seed,self.handle=c,name,seed,handle
        # Initialization draws random weights before loading: isolate those draws.
        with torch.random.fork_rng(devices=[]):
            self.bc=load_bc(ROOT/'results/bc/bc_policy_seed0.pt')
        self.expert=RuleBasedController()
        self.raw=None
        self.shield_info=None
        self.common_shield=CommandShield()
        if getattr(c,'shield',None) is not None:
            original=c.shield.project
            def capture_project(*args,**kwargs):
                result=original(*args,**kwargs)
                self.shield_info=result[1]
                return result
            c.shield.project=capture_project
        policy=getattr(c,'policy',c)
        self.hook=policy.register_forward_hook(self.capture) if hasattr(policy,'register_forward_hook') else None
    def capture(self,module,args,output): self.raw=float(output[0].detach().numpy()[0,0])
    def before(self,e):
        self.pre={'hour':e.t,'timestamp':f'episode_hour_{e.t:04d}','observation_timestamp':e.t,'forecast_issue_time':e.t,
            'reset_id':0,'soc':e.soc,'inventory_kWh_LHV':e.soc*e.tank_capacity,'d':e.d,
            'previous_el_kW':e.p_el_prev,'previous_fc_kW':e.p_fc_prev,'previous_action':e.u_prev,
            'pv':float(e.pv_series[e.t]),'load':float(e.load_series[e.t]),'observation':e._obs().tolist()}
        with torch.no_grad(): self.pre['same_state_bc_proposal']=float(self.bc.act_deterministic(torch.tensor(e._obs()).unsqueeze(0)).numpy()[0,0])
        self.pre['same_state_expert_proposal']=self.expert.act(e)
        self.pre['same_state_common_command_projection']={}
        self.pre['same_state_common_interlock_power']={}
        for label,u in [('bc',self.pre['same_state_bc_proposal']),('expert',self.pre['same_state_expert_proposal'])]:
            projected,detail=self.common_shield.project(u,e)
            self.pre['same_state_common_command_projection'][label]={'action':projected,'detail':detail}
            self.pre['same_state_common_interlock_power'][label]=e._map_signed_to_physical(float(np.clip(projected,-1,1)),e.p_el_prev,e.p_fc_prev)
        pv,load=persistence_forecast(e,'previous_day',48)
        self.pre['causal_deficit_48_kWh']=float(np.maximum(load-pv,0).sum())
        self.pre['causal_surplus_48_kWh']=float(np.maximum(pv-load,0).sum())
        self.pre['ramp_el']=e.deg.ramp_el_max(e.d); self.pre['ramp_fc']=e.deg.ramp_fc_max(e.d)
        self.forecast=None
        if isinstance(self.c,r4.PracticalMPCController):
            self.forecast={'pv':pv.tolist(),'load':load.tolist(),'source_indices':[e.t]+[previous_day_source_index(e.t,h) for h in range(1,len(pv))]}
    def after(self,e,a,reward,info):
        p=self.pre; charge=info['p_el']*info['eta_el']*e.dt; consume=info['p_fc']/info['eta_fc']*e.dt
        vent=info['p_vent_elec']*info['eta_el']*e.dt
        bus=(info['pv']+info['p_fc']+info['p_shed']-info['load']-info['p_el']-info['p_curtail'])*e.dt
        tank=e.soc*e.tank_capacity-p['inventory_kWh_LHV']-charge+consume+vent
        ramp={k:v for k,v in zip(['el_up','el_down','fc_up','fc_down'],[info['p_el']-p['previous_el_kW']-p['ramp_el'],p['previous_el_kW']-info['p_el']-p['ramp_el'],info['p_fc']-p['previous_fc_kW']-p['ramp_fc'],p['previous_fc_kW']-info['p_fc']-p['ramp_fc']])}
        row={'controller':self.name,'seed':self.seed,'case':f'annual_seed{self.seed}','checkpoint':checkpoint(self.name,self.seed),
            'pre':p,'raw_proposal':self.raw,'policy_mean':self.raw,'projected_action':float(a[0]),
            'projection_delta':None if self.raw is None else float(a[0])-self.raw,
            'command_shield_info':self.shield_info,
            'actuator_delta_el_kW':info['p_el']-info['p_el_cmd'],'actuator_delta_fc_kW':info['p_fc']-info['p_fc_cmd'],
            'projection_reason':'raw policy to command shield/reserve; actuator warnings recorded in info; exact per-layer reasons unavailable',
            'post_inventory_kWh_LHV':e.soc*e.tank_capacity,'info':info,'reward':reward,
            'reward_components':{'shed':-info['p_shed'],'curtail':-.01*info['p_curtail'],'vent':-.01*info['p_vent_elec']},
            'charge_chemical_kWh':charge,'consumed_chemical_kWh':consume,'vent_chemical_kWh':vent,'leakage_kWh':0.,
            'el_conversion_loss_kWh':info['p_el']*e.dt-charge,'fc_conversion_loss_kWh':consume-info['p_fc']*e.dt,
            'served_load_kWh':(info['load']-info['p_shed'])*e.dt,'bus_residual_kWh':bus,'tank_residual_kWh':tank,'ramp_residuals_kW':ramp,
            'forecast':self.forecast,'mpc':None,'same_state_alternative_executed_power':None}
        if self.forecast is not None:
            row['mpc']={'status':self.c._last_message,'runtime_seconds':self.c._solver_seconds[-1],
                'fallback':self.c._last_plan is None,'predicted_plan':self.c._last_plan,'reserve_trajectory':None}
        row=clean(row)
        if self.handle: self.handle.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        return row
def short(name,logging):
    c=factory(name,5); e=BASE(str(ROOT/'configs/env.json'),seed=5); ob=Observer(c,name,5) if logging else None
    fn=r4.controller_action(c); rows=[]
    for _ in range(24):
        if ob: ob.before(e)
        a=np.array([fn(e._obs(),e)],dtype=np.float32); _,rew,_,info=e.step(a)
        if ob: ob.after(e,a,rew,info)
        rows.append([float(a[0]),e.soc,e.d,e.p_el_prev,e.p_fc_prev])
    if ob and ob.hook: ob.hook.remove()
    return np.array(rows),torch.get_rng_state().numpy().copy(),np.random.get_state()
def freeze():
    OUT.mkdir(exist_ok=True)
    registered=json.loads((ROOT/'manifests/v2_r2_evaluation_manifest.json').read_text())
    assert sha(ROOT/'configs/env.json')==registered['environment_config_sha256']
    for x in registered['scenarios']:
        actual=r4.series_record(x['seed'])
        for k in ['pv_series_sha256','load_series_sha256','pv_load_series_sha256']: assert x[k]==actual[k],k
    checks={k.replace('\\','/'):v for k,v in json.loads((ROOT/'correction_experiment_r2/artifact_checksums.json').read_text()).items()}
    paths=[checkpoint(n,s) for n in NAMES for s in [5,6,7] if checkpoint(n,s)]
    for p in paths:
        if p.startswith('correction_experiment_r2/'): assert sha(ROOT/p)==checks[p.removeprefix('correction_experiment_r2/')]
    paths+=['configs/env.json','requirements-v2.lock','manifests/v2_r2_evaluation_manifest.json','V2_R4_FROZEN_CONFIGS.json','V2_R4_RUN_MANIFEST.json','V2_R4_RESULTS.json','correction_experiment_r2/CORRECTION_RESULTS.json']
    paths+=r4.CODE_PATHS+['annual_logging_replay/replay.py','annual_logging_replay/REPLAY_PROTOCOL.md','annual_logging_replay/REPLAY_EVENT_DEFINITIONS.md']
    paths+=['data/pv.csv','data/load.csv']
    paths+=['results/critics/reward_critic.pt','results/critics/soc_critic.pt','results/critics/shed_critic.pt']
    manifest={'base_commit':'bb34a16afadad978eb765fde30aee2433763237b','cases':registered['scenarios'],'controllers':NAMES,
        'files':{p:sha(ROOT/p) for p in sorted(set(paths))},'initial_state':{'soc':.5,'d':0,'previous_el':0,'previous_fc':0},
        'tolerances':{'short_absolute':1e-8,'annual_absolute':1e-5,'annual_relative':1e-8,'soc_absolute':1e-8,'lole_exact':True},
        'environment':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),'commands':['python annual_logging_replay/replay.py freeze','python annual_logging_replay/replay.py run']}
    dump(OUT/'REPLAY_MANIFEST.json',manifest)
    eq=[]
    for n in NAMES:
        # Load the original process-level frozen-teacher cache before pairing.
        factory(n,5)
        # BC/MPC builders do not seed torch; explicitly pair their initial streams.
        torch.manual_seed(500); np.random.seed(500)
        a,ta,na=short(n,False)
        torch.manual_seed(500); np.random.seed(500)
        b,tb,nb=short(n,True)
        diff=float(np.max(abs(a-b))); assert diff<=1e-8,(n,diff)
        rng_equal=np.array_equal(ta,tb) and na[0]==nb[0] and np.array_equal(na[1],nb[1]) and na[2:]==nb[2:]
        assert rng_equal,n
        eq.append({'controller':n,'hours':24,'maximum_action_state_difference':diff,'torch_numpy_rng_identical':bool(rng_equal)})
    dump(OUT/'logging_equivalence.json',eq)
    (OUT/'REPLAY_LOGGING_EQUIVALENCE.md').write_text('# Logging equivalence\n\nFirst24h seed5, independent logging-on/off initializations; action,SOC,d,previous EL/FC compared with absolute tolerance1e-8.\n\n'+json.dumps(eq,indent=2)+'\nNo sampling or production modifications. Historical full hourly traces unavailable.\n')
    print('Frozen manifest',sha(OUT/'REPLAY_MANIFEST.json'),eq,flush=True)
def run():
    m=json.loads((OUT/'REPLAY_MANIFEST.json').read_text())
    for p,h in m['files'].items(): assert sha(ROOT/p)==h,p
    for n in NAMES:
        for s in [5,6,7]:
            target=OUT/f'{n}_seed{s}.json'
            if target.exists(): continue
            c=factory(n,s)
            with gzip.open(OUT/f'{n}_seed{s}.jsonl.gz','wt',encoding='utf-8',compresslevel=5) as f:
                ob=Observer(c,n,s,f)
                class Logged(BASE):
                    def step(self,a):
                        # act already occurred; pre-state is unchanged by deterministic controllers.
                        ob.before(self)
                        result=super().step(a)
                        ob.after(self,a,result[1],result[3]); return result
                r4.H2MicrogridEnv=Logged
                try: result=r4.evaluate(c,s)
                finally: r4.H2MicrogridEnv=BASE
            result['controller']=n; dump(target,result)
            print(n,s,result['EENS_kWh'],result['curtailment_kWh'],result['physical_violation_count'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    {'freeze':freeze,'run':run}[sys.argv[1]]()
