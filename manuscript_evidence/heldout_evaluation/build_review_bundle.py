"""Compact scientific-review package from saved results; no model execution."""
import csv,gzip,hashlib,json,shutil,zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P.parents[1];B=P/'review_bundle';B.mkdir(exist_ok=True)
names=['FINAL_REPORT.md','PROTOCOL.json','PROTOCOL_SHA256.txt','PER_EVALUATION.csv','PAIRED_OUTCOMES.csv','COMMON_STATE_ACTION_DIAGNOSTICS.csv','COMMON_STATE_SUMMARY.csv','FIXED_POLICY_SCORE_SENSITIVITY.csv','SCORE_SCENARIO_SUMMARY.csv','MPC_SOLVER_OUTCOMES.csv','GROUP_OUTCOMES.csv','SUMMARY.csv','README_RELEASE.md','ARCHIVE_VERIFICATION.json','ZIP_SHA256.txt','run.py','finalize.py','finish_release.py','build_review_bundle.py']
for n in names:shutil.copyfile(P/n,B/n)
def read(n):return list(csv.DictReader((P/n).open(encoding='utf-8')))
def writecsv(n,rows):
    with (B/n).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
rows=read('PER_EVALUATION.csv');assert len(rows)==330
writecsv('WRAPPED_TEACHER_RESULTS.csv',[r for r in rows if r['id'] in ['BCStatic','BCWrapped']])
states=[]
for r in rows:
    if r['id']!='BCStatic':continue
    p=R/r['annual_log'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['annual_log_sha256']
    with gzip.open(p,'rt') as f:
        for i,line in enumerate(f):
            if i%24:continue
            x=json.loads(line)['pre'];states.append(dict(chronology_seed=r['chronology_seed'],hour=x['hour'],observation=json.dumps(x['observation']),soc=x['soc'],d=x['d'],previous_action=x['previous_action'],previous_el_kW=x['previous_el_kW'],previous_fc_kW=x['previous_fc_kW'],source_log_sha256=r['annual_log_sha256']))
assert len(states)==3650;writecsv('COMMON_STATE_SELECTION.csv',states)
(B/'METHODS_AND_EVIDENCE_GAPS.md').write_text('''# Review scope, methods and missing evidence

The held-out protocol was frozen at commit c2b923a before outcomes; completed evidence commit7f8a3f71400097df04605137d21e2f1e9c125f17. PER_EVALUATION.csv contains all330 outcomes with policy ID, training seed, checkpoint hash/path, chronology seed/hash and log hash. PROTOCOL.json maps chronology assets and individual PV/load array hashes. No weights, annual trajectory logs, or installed dependencies are included here.

## Paired comparisons and uncertainty

PAIRED_OUTCOMES.csv reports positive-beta minus same-training-seed beta0 on the same chronology (250 contrasts). Negative favors beta for EENS/curtailment; positive favors beta for reward. GROUP_OUTCOMES pools50 crossed evaluations per coefficient, versus10 each for bare/wrapped BC and MPC. Fifty cells are not50 independent training replicates: five fixed training checkpoints cross ten generator realizations. Reported held-out effects and favorable counts are descriptive. **No held-out confidence intervals, bootstrap uncertainty estimates or hypothesis tests were computed or registered.** They are missing, not implied by favorable counts. Do not transfer the original five-case study's3125 bootstrap intervals to this cohort. Original-study uncertainty method was exhaustive5^5 whole-paired-case resampling with linear2.5/97.5 percentiles; it is contextual only and does not quantify this crossed held-out design.

## Common-state teacher diagnostics

COMMON_STATE_SELECTION.csv contains all3650 selected observations and current state attributes: every24th pre-step state, hours0,24,...,8736, from each of ten bare-BC held-out trajectories. Full log hashes were verified before extracting these rows. Every one of30 students and the frozen teacher uses this same set; COMMON_STATE_ACTION_DIAGNOSTICS.csv contains109500 comparisons. Raw deterministic means and identically processed commands are separate. Processing is the frozen CommandShield followed by learner SOC wrapper; no environment step is used in diagnostics. This is BC-state-distribution-conditional, not an invariant safety or causal mechanism test. WRAPPED_TEACHER_RESULTS.csv contains the20 bare/wrapped teacher annual outcomes, preserving identity.

## Scores and solver evidence

PROTOCOL.json defines weights0,.001,.005,.01,.02,.05,.1 and terminal credits0,.4,.5. Score=-EENS-w*bus_spill-.01*vent_electric+credit*(Hfinal-Hinitial). FIXED_POLICY_SCORE_SENSITIVITY.csv contains6930 individual scores; SCORE_SCENARIO_SUMMARY.csv has189 arm/scenario means. Credit0 is primary; .4/.5 are hypothetical electrical-conversion sensitivities, not prices or new trajectories. Vent penalty is retained. MPC_SOLVER_OUTCOMES.csv reports all ten chronologies:87600 solves, zero failures/fallbacks. No solver-specific optimality proof beyond recorded success/status and frozen tolerance is asserted.

## Provenance and limitations

Original BC/critic pretraining creator-run/data/RNG provenance remains incomplete. Available frozen assets do not reconstruct pretraining. New seeds are unseen realizations of the existing synthetic generator, not external weather validation. No DOI/deposition claimed. ARCHIVE_VERIFICATION.json and ZIP_SHA256.txt refer to the full archival release; REVIEW_BUNDLE_HASHES.json verifies this smaller bundle. The full release is available separately. No manuscript edits or new evaluations were performed for this package.

Requested evidence absent: held-out inferential uncertainty (not computed); complete original pretraining provenance (unavailable). All other requested review categories are included. Figures are descriptive aggregates of existing outcomes, without uncertainty bands or interpolated controllers.
''',encoding='utf-8')
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
g=read('GROUP_OUTCOMES.csv');f,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
for a,k,label in zip(ax,['EENS_kWh','curtailment_kWh'],['Mean annual EENS (kWh)','Mean curtailed electrical energy (MWh)']):
    vals=[float(r[k])/(1000 if k=='curtailment_kWh' else 1) for r in g];a.bar(range(9),vals,color=['#4278a8']*6+['#a28755','#bd9c72','#537d50']);a.set_xticks(range(9),['0','.1','.3','1','3','10','BC','BC+W','MPC'],rotation=45);a.set_ylabel(label);a.set_xlabel('Fixed β / reference')
f.savefig(B/'REVIEW_OUTCOMES.pdf');f.savefig(B/'REVIEW_OUTCOMES.png',dpi=170);plt.close(f)
d=read('COMMON_STATE_SUMMARY.csv');f,a=plt.subplots(figsize=(7,3.4),layout='constrained');a.plot(range(30),[float(r['raw_MAE']) for r in d],'o',ms=3,label='Raw mean MAE');a.plot(range(30),[float(r['processed_MAE']) for r in d],'x',ms=4,label='Common-processed command MAE');a.set(xlabel='Checkpoint index (protocol order)',ylabel='Absolute teacher–student difference');a.legend();f.savefig(B/'REVIEW_TEACHER.pdf');f.savefig(B/'REVIEW_TEACHER.png',dpi=170);plt.close(f)
(B/'FIGURE_CAPTIONS.md').write_text('REVIEW_OUTCOMES: Mean annual outcomes for each coefficient across five fixed checkpoints and ten chronologies (n50 crossed cells); references each n10. BC+W is the frozen teacher through learner wrappers. No uncertainty band; cohorts share assets and chronologies. EENS in kWh, curtailment in MWh. Source GROUP_OUTCOMES.csv.\n\nREVIEW_TEACHER: Mean absolute teacher–student differences over3650 identical bare-BC states per checkpoint, raw means versus common-processed commands. Horizontal index follows PROTOCOL.json policy order, not continuous beta. Source COMMON_STATE_SUMMARY.csv. No causal inference.\n',encoding='utf-8')
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in B.iterdir() if p.is_file() and p.name!='REVIEW_BUNDLE_HASHES.json'}
(B/'REVIEW_BUNDLE_HASHES.json').write_text(json.dumps(hashes,indent=2))
with zipfile.ZipFile(P/'REVIEW_BUNDLE.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in B.iterdir():z.write(p,'review_bundle/'+p.name)
with zipfile.ZipFile(P/'REVIEW_BUNDLE.zip') as z:
    assert z.testzip() is None
    for name,h in hashes.items():assert hashlib.sha256(z.read('review_bundle/'+name)).hexdigest()==h
assert (P/'REVIEW_BUNDLE.zip').stat().st_size<20_000_000
print('PASS',len(hashes)+1,'files,',(P/'REVIEW_BUNDLE.zip').stat().st_size,'bytes; full CRC and hashes verified')
