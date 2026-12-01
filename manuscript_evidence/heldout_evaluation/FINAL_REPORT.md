# Completed recommendations1–4

All330 frozen-policy annual evaluations completed. Protocol was committed at c2b923a before outcomes. New chronology seeds10001–10010 are unseen realizations of the existing generator; absence from searched manifests is documented, not proof against every informal prior exposure. No retraining or policy changes; no manuscript edits.

Nominal beta1 versus beta0 across the crossed50 checkpoint–chronology pairs: mean EENS reduction 50.930111918%; mean bus-curtailment reduction 2.777771758%. These are descriptive reductions of means;50 crossed cells are not50 independent training replicates.

| Arm | n | EENS kWh | Bus curtailment kWh | Reward |
|---|---:|---:|---:|---:|
|beta=0|50|1320.236648976|363462.034223242|-4954.856991209|
|beta=0.1|50|1280.463053748|362836.977653730|-4908.832830285|
|beta=0.3|50|1189.805322677|361563.965950480|-4805.444982182|
|beta=1|50|647.838646068|353365.888485838|-4181.497530927|
|beta=3|50|441.642532556|346178.758904225|-3903.430121599|
|beta=10|50|301.897604288|355705.899280480|-3858.956597093|
|BCStatic|10|2.112439010|443273.958770022|-4434.852026710|
|BCWrapped|10|2.121982794|443278.052508978|-4434.902507884|
|MPC-PreviousDay|10|0.003497792|295408.235402460|-2954.085852304|

## All paired outcomes

Beta0.1: EENS favorable 50/50; curtailment favorable 50/50; jointly favorable 50/50. All unfavorable cells retained in PAIRED_OUTCOMES.csv.
Beta0.3: EENS favorable 50/50; curtailment favorable 50/50; jointly favorable 50/50. All unfavorable cells retained in PAIRED_OUTCOMES.csv.
Beta1: EENS favorable 50/50; curtailment favorable 50/50; jointly favorable 50/50. All unfavorable cells retained in PAIRED_OUTCOMES.csv.
Beta3: EENS favorable 50/50; curtailment favorable 50/50; jointly favorable 50/50. All unfavorable cells retained in PAIRED_OUTCOMES.csv.
Beta10: EENS favorable 50/50; curtailment favorable 40/50; jointly favorable 40/50. All unfavorable cells retained in PAIRED_OUTCOMES.csv.

## Teacher interface and diagnostics

Bare versus wrapped teacher means are shown above; both use the frozen teacher weights. Common-state diagnostics use3650 bare-BC states, identical for all30 students. Raw/processed MAEs by checkpoint are in COMMON_STATE_SUMMARY.csv;109500 state–student comparisons are in the full diagnostic CSV. Processing is identical CommandShield then SOC wrapper, not a claim that executed physical dispatch or state trajectories must coincide. States are sampled on BC trajectories, so results are conditional on that state distribution.

## Fixed-policy score sensitivity

All6930 scores retain the vent term and the exact frozen trajectories. SCORE_SCENARIO_SUMMARY.csv reports every weight/credit/arm. Credits0,.4,.5 are electricity-equivalent reporting assumptions applied symmetrically to net terminal inventory; they are not prices, earned electricity or alternative feasible trajectories. Ranking changes under a changed score do not change EENS/curtailment outcomes.

## Solver and physical outcomes

All330 policies unchanged; zero recorded physical violations. All87600 MPC solves report zero failures and zero fallback actions. Per-chronology statuses/runtimes are retained. No runtime superiority inference is made.

## Provenance and archival limits

Available BC and critic assets are shared, not independent pretraining replicates. Original pretraining dataset/creator-run/RNG lineage is incomplete; releasing weights does not reconstruct pretraining. No DOI assigned. Archive is prepared locally, not deposited. Historical APP5 learned endpoints are excluded. No external-data validation or universal safety/generalisation claim.