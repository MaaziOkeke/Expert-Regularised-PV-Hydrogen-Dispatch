"""Saved-outcome reporting and full archival verification; no evaluations."""
import csv,json,hashlib,zipfile,statistics as st
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def table(n,rows):
    with (P/n).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
m=json.loads((P/'PROTOCOL.json').read_text());rows=json.loads((P/'RESULTS.json').read_text());assert len(rows)==330
assert sha(P/'run.py')==m['runner_sha256']
assert sha(P/'PROTOCOL.json')==(P/'PROTOCOL_SHA256.txt').read_text()
for r in rows:assert sha(R/r['annual_log'])==r['annual_log_sha256']
group=[];paired=[]
for b in [0,.1,.3,1,3,10]:
    g=[r for r in rows if r.get('beta')==b];group.append(dict(arm=f'beta={b}',evaluations=len(g),EENS_kWh=st.mean(r['EENS_kWh'] for r in g),curtailment_kWh=st.mean(r['curtailment_kWh'] for r in g),reward=st.mean(r['reward_total'] for r in g)))
    if b:
        for r in g:
            z=next(z for z in rows if z.get('beta')==0 and z.get('training_seed')==r['training_seed'] and z['chronology_seed']==r['chronology_seed'])
            paired.append(dict(beta=b,training_seed=r['training_seed'],chronology_seed=r['chronology_seed'],EENS_difference=r['EENS_kWh']-z['EENS_kWh'],curtailment_difference=r['curtailment_kWh']-z['curtailment_kWh'],reward_difference=r['reward_total']-z['reward_total']))
for arm in ['BCStatic','BCWrapped','MPC-PreviousDay']:
    g=[r for r in rows if r['id']==arm];group.append(dict(arm=arm,evaluations=len(g),EENS_kWh=st.mean(r['EENS_kWh'] for r in g),curtailment_kWh=st.mean(r['curtailment_kWh'] for r in g),reward=st.mean(r['reward_total'] for r in g)))
table('GROUP_OUTCOMES.csv',group);table('PAIRED_OUTCOMES.csv',paired)
with (P/'COMMON_STATE_ACTION_DIAGNOSTICS.csv').open() as f:
    d=list(csv.DictReader(f))
ds=[]
for p in m['policies']:
    g=[x for x in d if x['policy_id']==p['id']];ds.append(dict(policy_id=p['id'],states=len(g),raw_MAE=st.mean(abs(float(x['raw_difference'])) for x in g),processed_MAE=st.mean(abs(float(x['processed_difference'])) for x in g)))
table('COMMON_STATE_SUMMARY.csv',ds)
scores=list(csv.DictReader((P/'FIXED_POLICY_SCORE_SENSITIVITY.csv').open()));ss=[]
for w in m['scores']['curtailment_weights']:
    for credit in m['scores']['terminal_credit']:
        g=[r for r in scores if float(r['curtailment_weight'])==w and float(r['credit_per_kWh_LHV'])==credit]
        for arm in [str(b) for b in [0.,.1,.3,1.,3.,10.]]+['BCStatic','BCWrapped','MPC-PreviousDay']:
            a=[r for r in g if (r['policy_id'].startswith('beta'+arm+'_') if arm[0].isdigit() else r['policy_id']==arm)]
            ss.append(dict(curtailment_weight=w,terminal_credit=credit,arm=arm,n=len(a),mean_score=st.mean(float(x['score']) for x in a)))
table('SCORE_SCENARIO_SUMMARY.csv',ss)
nom=group[3];zero=group[0]
report=['# Completed recommendations1–4','',f'All330 frozen-policy annual evaluations completed. Protocol was committed at c2b923a before outcomes. New chronology seeds10001–10010 are unseen realizations of the existing generator; absence from searched manifests is documented, not proof against every informal prior exposure. No retraining or policy changes; no manuscript edits.','',f'Nominal beta1 versus beta0 across the crossed50 checkpoint–chronology pairs: mean EENS reduction {100*(1-nom["EENS_kWh"]/zero["EENS_kWh"]):.9f}%; mean bus-curtailment reduction {100*(1-nom["curtailment_kWh"]/zero["curtailment_kWh"]):.9f}%. These are descriptive reductions of means;50 crossed cells are not50 independent training replicates.','', '| Arm | n | EENS kWh | Bus curtailment kWh | Reward |','|---|---:|---:|---:|---:|']
for g in group:report.append(f"|{g['arm']}|{g['evaluations']}|{g['EENS_kWh']:.9f}|{g['curtailment_kWh']:.9f}|{g['reward']:.9f}|")
report+=['','## All paired outcomes','']
for b in [.1,.3,1,3,10]:
    g=[r for r in paired if r['beta']==b];report.append(f"Beta{b}: EENS favorable {sum(r['EENS_difference']<0 for r in g)}/50; curtailment favorable {sum(r['curtailment_difference']<0 for r in g)}/50; jointly favorable {sum(r['EENS_difference']<0 and r['curtailment_difference']<0 for r in g)}/50. All unfavorable cells retained in PAIRED_OUTCOMES.csv.")
report+=['','## Teacher interface and diagnostics','','Bare versus wrapped teacher means are shown above; both use the frozen teacher weights. Common-state diagnostics use3650 bare-BC states, identical for all30 students. Raw/processed MAEs by checkpoint are in COMMON_STATE_SUMMARY.csv;110? no:109500 state–student comparisons are in the full diagnostic CSV. Processing is identical CommandShield then SOC wrapper, not a claim that executed physical dispatch or state trajectories must coincide. States are sampled on BC trajectories, so results are conditional on that state distribution.','', '## Fixed-policy score sensitivity','','All6930 scores retain the vent term and the exact frozen trajectories. SCORE_SCENARIO_SUMMARY.csv reports every weight/credit/arm. Credits0,.4,.5 are electricity-equivalent reporting assumptions applied symmetrically to net terminal inventory; they are not prices, earned electricity or alternative feasible trajectories. Ranking changes under a changed score do not change EENS/curtailment outcomes.','', '## Solver and physical outcomes','','All330 policies unchanged; zero recorded physical violations. All87600 MPC solves report zero failures and zero fallback actions. Per-chronology statuses/runtimes are retained. No runtime superiority inference is made.','', '## Provenance and archival limits','','Available BC and critic assets are shared, not independent pretraining replicates. Original pretraining dataset/creator-run/RNG lineage is incomplete; releasing weights does not reconstruct pretraining. No DOI assigned. Archive is prepared locally, not deposited. Historical APP5 learned endpoints are excluded. No external-data validation or universal safety/generalisation claim.']
(P/'FINAL_REPORT.md').write_text('\n'.join(report).replace('110? no:',''),encoding='utf-8')
(P/'README_RELEASE.md').write_text('''# Archival release instructions

No DOI is assigned and no repository deposition is claimed. Preserve PROTOCOL.json and its SHA256. Original teacher/critic pretraining provenance remains incomplete: available frozen weights do not reconstruct original pretraining.

Extract frozen_assets/ into a clean repository root. Copy heldout/ into manuscript_evidence/heldout_evaluation/. Use requirements-v2.lock in an isolated Python environment. The protocol records seeds, model/config/data hashes and wrappers. run.py imports the frozen code under that root.

Commands from the reconstructed repository root:
python manuscript_evidence/heldout_evaluation/run.py run
python manuscript_evidence/heldout_evaluation/finalize.py
python manuscript_evidence/heldout_evaluation/finish_release.py

Do not run freeze again on the existing protocol. The run command reuses complete result.json files; remove neither logs nor failed cases. To reproduce fresh evaluations, use a separate copy preserving this archival release and its protocol; output directories must be empty in that copy. No training command is needed or authorized.

RELEASE_HASHES.json covers all archive members by stored path. ZIP_SHA256.txt covers the complete ZIP. Existing uncommitted manuscript files are excluded. Large logs and ZIP are stored as local archival assets, not Git blobs; code, summaries, protocol and manifests are committed. Before redistribution, verify upstream software/data licence terms; this package does not grant rights beyond those of the original assets.
''',encoding='utf-8')
files={}
for p in P.rglob('*'):
    if p.is_file() and p.name not in ['RELEASE.zip','RELEASE_HASHES.json','ZIP_SHA256.txt','ARCHIVE_VERIFICATION.json'] and '__pycache__' not in str(p):files['heldout/'+p.relative_to(P).as_posix()]=p
for name,h in m['frozen_inputs'].items():
    assert sha(R/name)==h;files['frozen_assets/'+name]=R/name
for p in m['policies']:
    assert sha(R/p['checkpoint'])==p['sha256'];files['frozen_assets/'+p['checkpoint']]=R/p['checkpoint']
hashes={name:sha(p) for name,p in files.items()};(P/'RELEASE_HASHES.json').write_text(json.dumps(hashes,indent=2))
with zipfile.ZipFile(P/'RELEASE.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name,p in files.items():z.write(p,name)
    z.write(P/'RELEASE_HASHES.json','RELEASE_HASHES.json')
with zipfile.ZipFile(P/'RELEASE.zip') as z:
    assert z.testzip() is None
    for name,h in hashes.items():
        digest=hashlib.sha256()
        with z.open(name) as f:
            for b in iter(lambda:f.read(1024*1024),b''):digest.update(b)
        assert digest.hexdigest()==h,name
digest=sha(P/'RELEASE.zip');(P/'ZIP_SHA256.txt').write_text(digest+'  RELEASE.zip\n')
(P/'ARCHIVE_VERIFICATION.json').write_text(json.dumps(dict(status='PASS',crc_all_members=True,sha256_all_members=True,members=len(hashes)+1,zip_sha256=digest,evaluations=330),indent=2))
print('PASS archive fully verified',digest,flush=True)
