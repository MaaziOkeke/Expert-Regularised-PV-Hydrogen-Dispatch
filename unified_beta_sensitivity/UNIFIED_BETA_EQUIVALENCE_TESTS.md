# Pre-training equivalence and intervention checks

checks.py uses identical saved input batches for algebra/update tests, not independently evolved rollouts. It verifies:

- beta0 versus a detached-disabled anchor: identical actual gradients, optimizer updates, model states, PI state and RNG states in the same unified update;
- identical reward/cost advantages, PPO term and critic term across all coefficients on a fixed batch;
- actual actor-gradient change equals beta times independently calculated MSE gradient;
- repeated identical fixed-batch updates reproduce exactly;
- logging on/off leaves gradients, models, optimizers and RNG unchanged;
- a separate96transition integration smoke has identical recorded observations/actions, outputs, parameters, optimizer and RNG state with logging on/off;
- teacher loading does not advance learner streams; cold/warm cache yields identical startup;
- teacher weights remain frozen;
- update/epoch-indexed permutation schedules are independent of previous early stopping.

Results and numerical residuals are in checks_result.json and verification/fixed_batch_loss_checks.json. Maximum observed gradient-decomposition error before the sweep is5.58793545e-9. The integration smoke is verification only, discarded from all sensitivity outcomes and not used to select a coefficient.

Existing boundary, physical and MPC regression tests separately verify terminal suppression, continuing truncation bootstrap, trace resets, physical conservation/ramps/complementarity and causal forecast construction. Exact test command/results are recorded in regression_tests.json. The checks must pass before the run manifest is frozen and study training begins.
