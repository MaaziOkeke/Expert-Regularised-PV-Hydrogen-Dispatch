"""
Stage L1g: L1f + stage-3-heavy curriculum.

Diagnosis from L1f: reward coefficient is not the binding constraint.
Seeds 5 and 7 converge to a bad basin (EENS ~1,600) regardless of
coef 0.01 or 0.005. Seed 6 converges to a good basin (~280) regardless.
This is basin attraction, not reward-weighting.

Hypothesis: more training time on the long-horizon stage (168h) may
escape the bad basin by giving the policy more opportunities to
encounter multi-day depletion events (via the reserve shield
preventing aggressive discharge).

Curriculum change vs L1f:
  24h:  20 → 20 eps  (unchanged, just stabilization)
  72h:  15 → 20 eps  (slight boost)
  168h: 10 → 40 eps  (4x boost — this is the lever)

Total training ~1.6× L1f. ~30-40 min for 3 seeds.

Usage:
    python experiments/run_curriculum_L1g.py --smoke
    python experiments/run_curriculum_L1g.py

    # If EENS still > 1000 after L1g, try exploration boost:
    python experiments/run_curriculum_L1g.py --lr 2e-4
"""

import argparse
import copy
import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_here, "..")))

import numpy as np
import torch

from envs.h2_microgrid import H2MicrogridEnv
from baselines.rule_based import RuleBasedController
from agents.policy import GaussianPolicy
from agents.safety_layers import ConstraintPID
from agents.ppo_q1_arms import set_critic_dir

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--gae-lambda", type=float, default=0.99)
parser.add_argument("--soc-low-prob", type=float, default=0.50)
parser.add_argument("--soc-reserve", type=float, default=0.35)
parser.add_argument("--soc-shaping-coef", type=float, default=2.0)
parser.add_argument("--soc-reserve-shield", type=float, default=0.42)
parser.add_argument("--soc-floor-hard", type=float, default=0.21)
parser.add_argument("--curtail-coef", type=float, default=0.01)
parser.add_argument("--lr", type=float, default=None,
                    help="Override ACTOR_LR (default 1e-4)")
parser.add_argument("--entropy-coef", type=float, default=None,
                    help="Override policy log_std init (lower = more explore). "
                         "Default uses code value -2.5.")
parser.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="Training seeds; v2 protocol uses 0 1 2 3 4.")
parser.add_argument("--output-dir", default=None,
                    help="Raw result and checkpoint directory.")
args = parser.parse_args()

import agents.ppo_q1_arms as q1
q1.GAE_LAMBDA = args.gae_lambda
if args.lr is not None:
    q1.ACTOR_LR = args.lr

from agents.ppo_stage4_arms import build_stage4_arm

set_critic_dir(os.path.join(_here, "..", "results", "critics_L1b"))

CFG_PATH = os.path.join(_here, "..", "configs", "env.json")
GAINS_PATH = os.path.join(_here, "..", "results", "critics", "pid_gains_frozen.json")
BC_PATH = os.path.join(_here, "..", "results", "bc", "bc_policy_seed0.pt")
OUT_DIR = args.output_dir or os.path.join(_here, "..", "results", "stage_l1g")

SEEDS = [5] if args.smoke else (args.seeds or [5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
ALPHA = 1e-4
TRAIN_TASKS = [(0, 2190), (2190, 4380), (4380, 6570), (6570, 8760)]
SHED_BUDGET = 0.005
SOC_BUDGET = 0.0
EENS_TARGET_KWH = 1000.0

# L1g: stage-3-heavy curriculum (168h stage boosted 4x vs L1f)
CURRICULUM = [(24, 20, 4), (72, 20, 4), (168, 40, 2)]


def _make_env(seed):
    with open(CFG_PATH) as f:
        cfg = json.load(f)
    cfg["degradation"]["alpha_el_per_full_power_hour"] = ALPHA
    cfg["degradation"]["alpha_fc_per_full_power_hour"] = ALPHA
    tmp = CFG_PATH.replace(".json", f"_tmp_L1g_{seed}.json")
    with open(tmp, "w") as f:
        json.dump(cfg, f)
    env = H2MicrogridEnv(tmp, seed=seed)
    os.remove(tmp)
    return env


def _probe_d(env, rule):
    walk = copy.deepcopy(env)
    walk.reset()
    d_at = [0.0]
    bounds = [t[0] for t in TRAIN_TASKS[1:]]
    for _ in range(walk.hours_per_year):
        walk.step(np.array([rule.act(walk)], dtype=np.float32))
        if walk.t in bounds:
            d_at.append(walk.d)
    return d_at


def _train_curriculum(arm_name, seed, gains):
    arm = build_stage4_arm(arm_name, seed=seed)
    if args.entropy_coef is not None:
        # Override log_std initialization for more/less exploration
        with torch.no_grad():
            arm.policy.log_std.fill_(args.entropy_coef)
    if hasattr(arm, "configure_pids"):
        g = gains["pid"]
        arm.configure_pids(
            pid_soc=ConstraintPID(K_P=g["K_P"], K_I=g["K_I"], K_D=g["K_D"],
                                   budget=SOC_BUDGET, lambda_max=gains["lambda_max"],
                                   derivative_smoothing=gains["derivative_smoothing"]),
            pid_shed=ConstraintPID(K_P=g["K_P"], K_I=g["K_I"], K_D=g["K_D"],
                                    budget=SHED_BUDGET, lambda_max=gains["lambda_max"],
                                    derivative_smoothing=gains["derivative_smoothing"]),
        )
    env = _make_env(seed)
    d_at = _probe_d(env, RuleBasedController())
    first_call = True
    for tidx, task_range in enumerate(TRAIN_TASKS):
        if hasattr(arm, "set_task_idx"):
            arm.set_task_idx(tidx)
        for stage_idx, (ep_len, n_eps, accum) in enumerate(CURRICULUM):
            arm.train_task(env, task_range, n_eps,
                            d_at_start=d_at[tidx], seed=seed,
                            reseed=first_call,
                            episode_len=ep_len, accum_episodes=accum,
                            soc_low_prob=args.soc_low_prob,
                            soc_reserve=args.soc_reserve,
                            soc_shaping_coef=args.soc_shaping_coef,
                            curtail_coef=args.curtail_coef,
                            soc_reserve_shield=args.soc_reserve_shield,
                            soc_floor_hard=args.soc_floor_hard)
            first_call = False
        if hasattr(arm, "snapshot_task_boundary"):
            arm.snapshot_task_boundary(env, seed=seed, task_range=task_range)
    return arm


def _load_bc():
    policy = GaussianPolicy(obs_dim=10, action_dim=1, hidden=128,
                             init_log_std=-2.5, residual=True, residual_scale=0.1)
    policy.load_state_dict(torch.load(BC_PATH, weights_only=False))
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy


def _eval_full_year(policy_fn, env):
    env.reset(preserve_d=False)
    env.t = 0
    EENS = 0.0
    curtail = 0.0
    load_total = 0.0
    pv_total = 0.0
    reward_total = 0.0
    soc_min = 1.0
    for _ in range(env.hours_per_year):
        obs = env._obs()
        u = policy_fn(obs, env)
        _, r, done, info = env.step(np.array([u], dtype=np.float32))
        EENS += info["p_shed"] * env.dt
        curtail += info["p_curtail"] * env.dt
        load_total += info["load"] * env.dt
        pv_total += info["pv"] * env.dt
        reward_total += r
        soc_min = min(soc_min, env.soc)
        if done:
            break
    return {
        "EENS_kWh": float(EENS),
        "EENS_pct": float(EENS / max(load_total, 1e-6) * 100),
        "curtail_kWh": float(curtail),
        "curtail_pct": float(curtail / max(pv_total, 1e-6) * 100),
        "reward": float(reward_total),
        "soc_min": float(soc_min),
        "final_d": float(env.d),
    }


def _arm_checkpoint(arm, label, arm_name, seed, training_seconds):
    """Complete v2 training checkpoint; does not alter controller state."""
    module_names = ["policy", "reward_critic", "soc_critic", "shed_critic"]
    optimizer_names = ["policy_opt", "value_opt"]
    modules = {
        name: getattr(arm, name).state_dict()
        for name in module_names if hasattr(arm, name)
    }
    optimizers = {
        name: getattr(arm, name).state_dict()
        for name in optimizer_names if hasattr(arm, name)
    }
    pid_state = {
        name: dict(getattr(arm, name).__dict__)
        for name in ("pid_soc", "pid_shed")
        if getattr(arm, name, None) is not None
    }
    memory = getattr(arm, "memory", None)
    memory_state = None if memory is None else {
        "obs_dim": memory.obs_dim,
        "per_task_cap": memory.cap,
        "capture_mode": memory.capture_mode,
        "uniform_per_task": memory.uniform_per_task,
        "data": memory.data,
        "recent_soc_history": memory.recent_soc_history,
        "uniform_count": memory._uniform_count,
    }
    return {
        "schema_version": "2.0",
        "controller": label,
        "arm_name": arm_name,
        "seed": seed,
        "training_seconds": float(training_seconds),
        "modules": modules,
        "optimizers": optimizers,
        "pid_state": pid_state,
        "memory_state": memory_state,
        "fisher": getattr(arm, "fisher", None),
        "prior_params": getattr(arm, "prior_params", None),
        "eval_state": {
            "soc_reserve_shield": float(arm.soc_reserve_shield),
            "soc_floor_hard": float(arm.soc_floor_hard),
        },
        "diagnostics": arm.snapshot_diagnostics(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    checkpoint_dir = os.path.join(OUT_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(GAINS_PATH) as f:
        gains = json.load(f)
    bc = _load_bc()
    rule = RuleBasedController()
    print("=" * 90)
    print("STAGE L1g: L1f + stage-3-heavy curriculum")
    print("=" * 90)
    print(f"Seeds: {SEEDS}")
    print(f"GAMMA = {q1.GAMMA}, GAE_LAMBDA = {q1.GAE_LAMBDA}, "
          f"ACTOR_LR = {q1.ACTOR_LR}")
    print(f"γλ = {q1.GAMMA * q1.GAE_LAMBDA:.5f}, "
          f"effective horizon = {1/(1 - q1.GAMMA * q1.GAE_LAMBDA):.1f} steps")
    print(f"soc_low_prob = {args.soc_low_prob}")
    print(f"soc_reserve = {args.soc_reserve}, "
          f"soc_shaping_coef = {args.soc_shaping_coef}")
    print(f"soc_reserve_shield = {args.soc_reserve_shield}")
    print(f"soc_floor_hard = {args.soc_floor_hard}")
    print(f"curtail_coef = {args.curtail_coef}")
    if args.entropy_coef is not None:
        print(f"entropy_coef (log_std init) = {args.entropy_coef}")
    print(f"Curriculum: {CURRICULUM}")
    print(f"EENS target: ≤ {EENS_TARGET_KWH:.0f} kWh")
    print()

    results = {c: {} for c in ["EA-PI-PPO", "LagPI", "BCStatic", "FixedExpert"]}

    for seed in SEEDS:
        print(f"\n[Seed {seed}]")
        ea_started = time.time()
        ea = _train_curriculum("PIWithBCAnchor", seed, gains)
        ea_seconds = time.time() - ea_started
        print(f"  EA-PI-PPO trained ({ea_seconds:.0f}s)")
        ea_checkpoint_path = os.path.join(
            checkpoint_dir, f"EA-PI-PPO_seed{seed}.pt")
        torch.save(_arm_checkpoint(
            ea, "EA-PI-PPO", "PIWithBCAnchor", seed, ea_seconds),
            ea_checkpoint_path)
        print(f"  checkpoint -> {ea_checkpoint_path}")

        lag_started = time.time()
        lag = _train_curriculum("PPOLagPI", seed, gains)
        lag_seconds = time.time() - lag_started
        print(f"  LagPI trained ({lag_seconds:.0f}s)")
        lag_checkpoint_path = os.path.join(
            checkpoint_dir, f"LagPI_seed{seed}.pt")
        torch.save(_arm_checkpoint(
            lag, "LagPI", "PPOLagPI", seed, lag_seconds),
            lag_checkpoint_path)
        print(f"  checkpoint -> {lag_checkpoint_path}")

        def bc_act(o, e):
            with torch.no_grad():
                return float(bc.act_deterministic(
                    torch.tensor(o, dtype=torch.float32).unsqueeze(0)
                ).numpy()[0, 0])

        controllers = {
            "FixedExpert": lambda o, e: rule.act(e),
            "BCStatic":    bc_act,
            "EA-PI-PPO":   lambda o, e, a=ea: float(a.select_action_eval(
                torch.tensor(o, dtype=torch.float32).unsqueeze(0), e)),
            "LagPI":       lambda o, e, a=lag: float(a.select_action_eval(
                torch.tensor(o, dtype=torch.float32).unsqueeze(0), e)),
        }
        for cname, fn in controllers.items():
            env = _make_env(seed)
            m = _eval_full_year(fn, env)
            results[cname][seed] = m
            print(f"  {cname:12s}  EENS={m['EENS_kWh']:8.1f}  "
                  f"({m['EENS_pct']:5.2f}%)  curtail={m['curtail_pct']:5.2f}%  "
                  f"SOC_min={m['soc_min']:.2f}  reward={m['reward']:.0f}")

    def M(c, k): return float(np.mean([results[c][s][k] for s in SEEDS]))

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    print(f"\n{'Controller':12s}  {'EENS_kWh':>9s}  {'EENS%':>6s}  "
          f"{'curtail%':>9s}  {'reward':>9s}  {'SOC_min':>8s}")
    for c in ["FixedExpert", "BCStatic", "EA-PI-PPO", "LagPI"]:
        print(f"{c:12s}  {M(c,'EENS_kWh'):>9.1f}  {M(c,'EENS_pct'):>5.2f}%  "
              f"{M(c,'curtail_pct'):>8.2f}%  {M(c,'reward'):>9.0f}  "
              f"{M(c,'soc_min'):>8.3f}")

    ea = M("EA-PI-PPO", "EENS_kWh")
    bc = M("BCStatic", "EENS_kWh")
    lag = M("LagPI", "EENS_kWh")
    ea_r = M("EA-PI-PPO", "reward")
    bc_r = M("BCStatic", "reward")
    exp_curt = M("FixedExpert", "curtail_kWh")
    ea_curt = M("EA-PI-PPO", "curtail_kWh")
    curt_delta = (ea_curt - exp_curt) / max(exp_curt, 1) * 100
    ea_soc_min = M("EA-PI-PPO", "soc_min")

    print("\n" + "=" * 90)
    print("L1g DECISION")
    print("=" * 90)
    c1 = ea <= EENS_TARGET_KWH
    c2 = ea < lag
    c3 = ea_r >= bc_r - 500
    c4 = curt_delta < -3.0
    c5 = ea_soc_min >= 0.20
    print(f"1. EENS ≤ {EENS_TARGET_KWH:.0f}:      {ea:.1f}  [{'PASS' if c1 else 'FAIL'}]")
    print(f"2. EA < LagPI:            {ea:.1f} vs {lag:.1f}  [{'PASS' if c2 else 'FAIL'}]")
    print(f"3. Reward vs BC (Δ<500):  {ea_r:.0f} vs {bc_r:.0f}  [{'PASS' if c3 else 'FAIL'}]")
    print(f"4. Curtailment:           {curt_delta:+.1f}%  [{'PASS' if c4 else 'FAIL'}]")
    print(f"5. SOC_min ≥ 0.20:        {ea_soc_min:.3f}  [{'PASS' if c5 else 'FAIL'}]")
    print()

    # Report per-seed basin pattern
    ea_seeds = [results["EA-PI-PPO"][s]["EENS_kWh"] for s in SEEDS]
    n_good = sum(1 for e in ea_seeds if e < 500)
    print(f"Basin pattern: {n_good}/{len(SEEDS)} seeds under 500 kWh EENS")
    print(f"  Per-seed: {[f'{e:.0f}' for e in ea_seeds]}")
    print()

    if c1 and c2 and c3 and c4 and c5:
        print("L1g PASSED — positive result achieved!")
        print("Next: n=6 confirmation (seeds 8,9,10) + multi-weather L2.")
    else:
        print("L1g FAILED — pivot to Pareto-distribution paper framing.")

    out = os.path.join(OUT_DIR, "L1g_smoke.json" if args.smoke else "L1g_results.json")
    with open(out, "w") as f:
        json.dump({
            "seeds": SEEDS,
            "gamma": q1.GAMMA, "gae_lambda": q1.GAE_LAMBDA,
            "actor_lr": q1.ACTOR_LR,
            "soc_low_prob": args.soc_low_prob,
            "soc_reserve": args.soc_reserve,
            "soc_shaping_coef": args.soc_shaping_coef,
            "soc_reserve_shield": args.soc_reserve_shield,
            "soc_floor_hard": args.soc_floor_hard,
            "curtail_coef": args.curtail_coef,
            "entropy_coef": args.entropy_coef,
            "curriculum": CURRICULUM,
            "results": results,
        }, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
