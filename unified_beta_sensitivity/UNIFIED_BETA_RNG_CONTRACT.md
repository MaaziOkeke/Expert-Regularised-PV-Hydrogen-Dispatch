# Explicit reproducible RNG contract

derive(seed,stream,*indices) = first4bytes, big-endian unsigned integer, of SHA256(UTF8('|'.join(['unified-beta-v1',seed,stream,*indices]))). No process-dependent Python hash is used. Coefficient is excluded from seed derivation.

| Purpose | Generator / addressing | Consumption |
|---|---|---|
| Parameter initialization | torch.Generator CPU, initialization seed | Original constructors run in isolated Torch-state bridge; consumed end state saved; NumPy global constructor seed restored |
| Policy action noise | torch.Generator CPU, action seed | One explicit standard-normal tensor per sampled policy action; separate from minibatch draws |
| Minibatch permutations | torch.Generator CPU; child seed indexed by update and epoch | Same permutation at any common (seed,update,epoch,T), even if another coefficient stopped earlier in a previous epoch |
| Episode starts and low-SOC resets | NumPy Generator PCG64, episode seed | Only collector integers/random/uniform; reset to registered initial state at first curriculum call |
| Training/evaluation exogenous arrays | Original environment NumPy Generator PCG64 at registered case seed | Original annual and pre-episode chronology, hashed before execution; not reseeded by learner operations |
| Regularization sampling | Reserved NumPy Generator PCG64, regularization seed | No draws: every stored state is used; original deterministic encounter-based selection retained |
| Diagnostics | Reserved NumPy Generator PCG64, diagnostics seed | No draws: all diagnostics deterministic |

Every coefficient within a seed starts from identical model/optimizer and stream states. Initial common snapshots are saved; each run verifies a combined initial digest and records its reference. State snapshots include all streams and environment RNG; per-update records retain action/minibatch states, episode states and indexed permutation seeds/hashes. No training global RNG is required after initialization. Global NumPy/Torch state is preserved in verification.

Teacher construction/loading is isolated from global and explicit learner generators; both cold/warm cache startup give identical student, optimizer and generator states. Teacher weights remain frozen. Logging and deterministic diagnostics do not draw from training streams.

All coefficients share initial streams, fixed episode schedule and indexed permutations where common epochs execute. Different coefficients may update differently, stop PPO epochs at different times and visit different states; identical post-update trajectories are neither expected nor required. Encounter-based memory contents may therefore differ. No common state set is manufactured after trajectory divergence.
