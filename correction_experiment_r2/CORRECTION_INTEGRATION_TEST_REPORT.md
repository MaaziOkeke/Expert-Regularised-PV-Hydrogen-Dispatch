# Pre-freeze integration

Both PPOLagPI and PIWithBCAnchor completed four24h episodes each through production collector and respective production _ppo_update. Logged final observations, masks, costs, predictions, normalized and raw targets and pre/post multipliers are present. These smoke states are discarded and are not experiment checkpoints. No performance criterion used.

Installed pip freeze exactly equals requirements-v2.lock; original configs and BC/three critic artifacts match historical R2. Regression command: PYTHONPATH=. pytest -q. Historical boundary regression suite previously29passed; current pre-freeze result recorded separately in manifest. No auto-reset support presumed.
