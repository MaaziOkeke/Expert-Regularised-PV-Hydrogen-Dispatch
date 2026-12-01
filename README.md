# Expert-Regularised PV–Hydrogen Dispatch

Reproducibility materials for “Expert-Regularised Constrained Reinforcement Learning for PV–Hydrogen Microgrid Dispatch: A Reliability–Curtailment Assessment”.

The scientific question is reliability versus curtailed electrical energy under fixed expert regularisation. The study evaluates six beta coefficients, bare BC, wrapped BC and causal previous-day persistence MPC. There are330 held-out annual evaluations:300 learned-policy evaluations plus30 references. Five fixed training checkpoints per coefficient cross ten chronologies (seeds10001–10010), not50 independent training replicates. MPC's favorable comparisons and adverse beta10 training-seed5 curtailment outcomes are retained.

## Evidence boundaries

No held-out confidence intervals were computed. Seed non-exposure is supported by the recorded manifest audit, not proof against every informal historical use. Original teacher/critic pretraining provenance is incomplete. Post-hoc common-state sampling is not annual occupancy-weighted; it supplements the unchanged frozen midnight diagnostic. Terminal-stock credits are fixed-trajectory rescoring assumptions, not prices or rerun trajectories. New repository history is an import, not reconstruction of original historical Git commits. No DOI, acceptance, Zenodo deposition or publication date is claimed.

## Reproduction layout

Use Python in an isolated environment: `python -m pip install -r requirements-v2.lock`. The lock specifies dependencies; installed environments are not distributed. Frozen source paths retain the original repository layout so relative imports resolve from this root.

Full-release instructions and asset placement are in manuscript_evidence/heldout_evaluation/README_RELEASE.md. Extract frozen_assets/ to this repository root and heldout/ to manuscript_evidence/heldout_evaluation/. The original full release ZIP was deleted. RELEASE_RECONSTRUCTED.zip is newly packaged from789 retained members verified against the original SHA256 member manifest. The container has a new identity; original ZIP bytes are not claimed. Versioned assets are published at https://github.com/MaaziOkeke/Expert-Regularised-PV-Hydrogen-Dispatch/releases/tag/v1.0.0 (verify asset availability before use). Do not mistake the compact review or post-hoc ZIP for the full release.

Analysis only, after placing original assets: `python manuscript_evidence/heldout_evaluation/finalize.py` regenerates score/common-state analysis without annual reruns (requires frozen checkpoints and logs). `finish_release.py` assembles and verifies the archive. Existing CSV tables can be reviewed without loading policies. The common-state script performs frozen inference, not training.

Annual reruns, separately: `python manuscript_evidence/heldout_evaluation/run.py run`. This evaluates unchanged policies and requires all frozen assets; do not call freeze on the registered protocol. Completed result files are reused. No retraining is needed. Commands have been checked against source entry points, not rerun for publication.

## Rights

No new licence has been applied: no existing project licence/ownership record was located that establishes a licence grant for all selected assets. Third-party dependencies retain their upstream licences; installing them does not transfer ownership. Author spellings are taken from the submitted manuscript TeX; no affiliations or roles are inferred.

## Asset downloads

Download all RELEASE_RECONSTRUCTED.zip.partNNN assets, PARTS_MANIFEST.json and reconstruct.py from the versioned Release. In that download directory run python reconstruct.py to verify each part and assemble RELEASE_RECONSTRUCTED.zip. See RECONSTRUCTION.md. REVIEW_BUNDLE.zip and POSTHOC_COMMON_STATE_ADDENDUM.zip are separate assets; verify their SHA256 against ASSET_CHECKSUMS.json. The reconstructed ZIP contains all789 original members with matching member hashes plus recovery metadata. The compact bundles supplement the full archive. Original historical protocol/evidence commits are documented in PROTOCOL.json and reports; this repository imports files in a new history.
