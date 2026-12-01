# Archival release instructions

No DOI is assigned and no repository deposition is claimed. Preserve PROTOCOL.json and its SHA256. Original teacher/critic pretraining provenance remains incomplete: available frozen weights do not reconstruct original pretraining.

Extract frozen_assets/ into a clean repository root. Copy heldout/ into manuscript_evidence/heldout_evaluation/. Use requirements-v2.lock in an isolated Python environment. The protocol records seeds, model/config/data hashes and wrappers. run.py imports the frozen code under that root.

Commands from the reconstructed repository root:
python manuscript_evidence/heldout_evaluation/run.py run
python manuscript_evidence/heldout_evaluation/finalize.py
python manuscript_evidence/heldout_evaluation/finish_release.py

Do not run freeze again on the existing protocol. The run command reuses complete result.json files; remove neither logs nor failed cases. To reproduce fresh evaluations, use a separate copy preserving this archival release and its protocol; output directories must be empty in that copy. No training command is needed or authorized.

RELEASE_HASHES.json covers all archive members by stored path. ZIP_SHA256.txt covers the complete ZIP. Existing uncommitted manuscript files are excluded. Large logs and ZIP are stored as local archival assets, not Git blobs; code, summaries, protocol and manifests are committed. Before redistribution, verify upstream software/data licence terms; this package does not grant rights beyond those of the original assets.
