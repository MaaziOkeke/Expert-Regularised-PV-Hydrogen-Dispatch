# Differences from historical R2

Intended algorithm difference: verified1200490 boundary correction in PPO base/Stage4 update callers, RolloutBuffer terminated metadata, return reset order, cost truncation bootstrap and latent genuine-terminal reward suppression. No changes to rates, coefficients, architecture, curricula or selection.

Preexisting environment change since R2: independent pre-episode history at indices-23..-1 for corrected causal R4. Annual series are checked bytewise against R2 manifest; RNG stream used for annual generation is unchanged. No plant equation difference.

Operational differences: output directory, passive transition/target/multiplier logs, stage-state serialization and analysis wrapper. Frozen pretrained BC and critics are byte-identical to R2 Git source; all original config hashes match. Installed dependencies exactly match requirements-v2.lock. No essential setting is substituted. Original missing historical transition records prevent identical stochastic counterfactual attribution; corrected trajectories will naturally diverge.
