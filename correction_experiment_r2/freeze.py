import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from envs.h2_microgrid import H2MicrogridEnv
import numpy as np
OUT=Path(__file__).resolve().parent
m=json.loads((ROOT/'V2_R2_RUN_MANIFEST.json').read_text())
evaluation=json.loads((ROOT/'manifests/v2_r2_evaluation_manifest.json').read_text())
assert m['training_seeds']==evaluation['training_seeds']==[5,6,7]
for s in evaluation['scenarios']:
 env=H2MicrogridEnv(str(ROOT/'configs/env.json'),seed=s['seed'])
 for key,data in [('pv_series_sha256',env.pv_series),('load_series_sha256',env.load_series)]:
  assert hashlib.sha256(np.asarray(data,dtype=np.float64).tobytes()).hexdigest()==s[key]
paths=set(m['provenance']['code_hashes'])|set(m['provenance']['config_hashes'])
paths|={'requirements-v2.lock','manifests/v2_r2_evaluation_manifest.json','results/bc/bc_policy_seed0.pt',
 'results/critics_L1b/reward_critic.pt','results/critics_L1b/soc_critic.pt','results/critics_L1b/shed_critic.pt',
 'agents/mpc_v2_controller.py','V2_R4_RESULTS.json','V2_R4_CAUSALITY_TEST_RESULTS.json'}
paths|={str(p.relative_to(ROOT)).replace('\\','/') for p in OUT.glob('*.py')}
paths|={str(p.relative_to(ROOT)).replace('\\','/') for p in OUT.glob('*.md')}
manifest=dict(stage='bounded R2 boundary correction',seeds=[5,6,7],arms=['EA-PI-PPO','LagPI'],
 base_commit='1200490bad42fb70d327a757d886e96ed5938bce',historical_execution=m['execution_commit'],
 annual_series_match=True,dependency_lock_exact_match=True,regression_tests='29 passed',integration='both arms4x24h smoke passed',
 intended_training_interactions_per_arm_seed=34560,
 train_command="$env:PYTHONPATH='.'; python correction_experiment_r2/run.py train",
 failure_policy='retain failure then identical rerun or valid-stage resume only',
 frozen_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)})
(OUT/'CORRECTION_RUN_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Frozen configuration and all annual input hashes verified.')
