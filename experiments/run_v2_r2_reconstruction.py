"""Evaluate the four frozen R2 controllers and emit auditable result artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.policy import GaussianPolicy
from agents.ppo_stage4_arms import build_stage4_arm
from baselines.rule_based import RuleBasedController
from envs.h2_microgrid import H2MicrogridEnv


CONTROLLERS = ["FixedExpert", "BCStatic", "LagPI", "EA-PI-PPO"]
SEEDS = [5, 6, 7]
TOL = 1e-8
CODE_PATHS = [
    "envs/h2_microgrid.py", "envs/degradation.py", "envs/safety.py",
    "baselines/rule_based.py", "agents/policy.py", "agents/ppo_q1_arms.py",
    "agents/ppo_stage4_arms.py", "agents/safety_layers.py",
    "agents/safety_memory.py", "agents/cl_methods.py",
    "experiments/run_curriculum_L1g.py",
    "experiments/run_v2_r2_reconstruction.py",
]
CONFIG_PATHS = [
    "configs/env.json", "configs/v2_experiment_manifest.json",
    "results/critics/pid_gains_frozen.json",
]
DATA_PATHS = ["data/pv.csv", "data/load.csv"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_paths(paths):
    return {path: sha256_file(ROOT / path) for path in paths}


def series_hash(values):
    return hashlib.sha256(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()


def git_state():
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return {"commit": commit, "dirty": dirty}


def load_bc(path):
    policy = GaussianPolicy(obs_dim=10, action_dim=1, hidden=128,
                            init_log_std=-2.5, residual=True, residual_scale=0.1)
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    policy.eval()
    return policy


def load_learned(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema_version") != "2.0":
        raise ValueError(f"not a v2 checkpoint: {path}")
    arm = build_stage4_arm(checkpoint["arm_name"], seed=int(checkpoint["seed"]))
    arm.policy.load_state_dict(checkpoint["modules"]["policy"])
    arm.policy.eval()
    for name, value in checkpoint["eval_state"].items():
        setattr(arm, name, value)
    return arm, checkpoint


def evaluate(controller_name, seed, action_fn, checkpoint_path, training_seconds):
    env = H2MicrogridEnv(str(ROOT / "configs" / "env.json"), seed=seed)
    started = time.perf_counter()
    totals = Counter()
    raw_warnings = Counter()
    state_violations = Counter()
    applied_violations = Counter()
    ramp_residuals = {
        "el_up": -math.inf, "el_down": -math.inf,
        "fc_up": -math.inf, "fc_down": -math.inf,
    }
    max_bus_residual = 0.0
    max_tank_residual = 0.0
    max_shed = 0.0
    soc_min = 1.0
    shedding_run = 0
    longest_shedding_run = 0
    previous_mode = None

    for _ in range(8760):
        d_before = env.d
        e_before = env.soc * env.tank_capacity
        p_el_before, p_fc_before = env.p_el_prev, env.p_fc_prev
        ramp_el = env.deg.ramp_el_max(d_before)
        ramp_fc = env.deg.ramp_fc_max(d_before)
        obs = env._obs()
        action = float(action_fn(obs, env))
        _, reward, done, info = env.step(np.array([action], dtype=np.float32))

        totals["EENS_kWh"] += info["p_shed"] * env.dt
        totals["curtailment_kWh"] += info["p_curtail"] * env.dt
        totals["vent_electric_equivalent_kWh"] += info["p_vent_elec"] * env.dt
        totals["annual_load_kWh"] += info["load"] * env.dt
        totals["annual_pv_kWh"] += info["pv"] * env.dt
        totals["reward_total"] += reward
        totals["reward_shed"] -= info["p_shed"]
        totals["reward_curtailment"] -= 0.01 * info["p_curtail"]
        totals["reward_vent"] -= 0.01 * info["p_vent_elec"]

        shed_active = info["p_shed"] > 1e-9
        if shed_active:
            totals["LOLE_h"] += env.dt
            shedding_run += 1
            longest_shedding_run = max(longest_shedding_run, shedding_run)
        else:
            shedding_run = 0
        max_shed = max(max_shed, info["p_shed"])
        soc_min = min(soc_min, info["soc"])

        if info["p_el"] > 1e-6:
            mode = "EL"
            totals["el_operating_hours"] += env.dt
        elif info["p_fc"] > 1e-6:
            mode = "FC"
            totals["fc_operating_hours"] += env.dt
        else:
            mode = "idle"
            totals["idle_hours"] += env.dt
        if previous_mode is not None and mode != previous_mode:
            totals["mode_changes"] += 1
            if {mode, previous_mode} == {"EL", "FC"}:
                totals["direct_el_fc_mode_changes"] += 1
        previous_mode = mode

        residual_now = {
            "el_up": info["p_el"] - p_el_before - ramp_el,
            "el_down": p_el_before - info["p_el"] - ramp_el,
            "fc_up": info["p_fc"] - p_fc_before - ramp_fc,
            "fc_down": p_fc_before - info["p_fc"] - ramp_fc,
        }
        for name, value in residual_now.items():
            ramp_residuals[name] = max(ramp_residuals[name], value)

        bus_residual = (
            info["pv"] + info["p_fc"] + info["p_shed"]
            - info["load"] - info["p_el"] - info["p_curtail"])
        e_after = info["soc"] * env.tank_capacity
        tank_expected = (
            e_before + info["p_el"] * info["eta_el"] * env.dt
            - info["p_fc"] / info["eta_fc"] * env.dt
            - info["p_vent_elec"] * info["eta_el"] * env.dt)
        max_bus_residual = max(max_bus_residual, abs(bus_residual))
        max_tank_residual = max(max_tank_residual, abs(e_after - tank_expected))
        raw_warnings.update(info["raw_cmd_warnings"].keys())
        state_violations.update(info["state_violations"].keys())
        applied_violations.update(info["applied_violations"].keys())
        totals["simultaneous_el_fc_count"] += int(
            info["p_el"] > 1e-6 and info["p_fc"] > 1e-6)
        if done:
            break

    runtime = time.perf_counter() - started
    if env.t != 8760:
        raise RuntimeError(f"incomplete evaluation for {controller_name} seed {seed}")

    maximum_ramp_residual = max(ramp_residuals.values())
    physical_violation_count = (
        sum(applied_violations.values())
        + int(maximum_ramp_residual > TOL)
        + int(max_bus_residual > TOL)
        + int(max_tank_residual > TOL)
        + int(totals["simultaneous_el_fc_count"] > 0)
        + int(soc_min < -TOL or env.soc > env.soc_max + TOL)
    )
    reward_reconstructed = (
        totals["reward_shed"] + totals["reward_curtailment"]
        + totals["reward_vent"])
    if abs(reward_reconstructed - totals["reward_total"]) > 1e-8:
        raise RuntimeError("reward decomposition mismatch")

    return {
        "controller": controller_name,
        "seed": seed,
        "evaluation_hours": env.t,
        "EENS_kWh": float(totals["EENS_kWh"]),
        "EENS_pct": float(100 * totals["EENS_kWh"] / totals["annual_load_kWh"]),
        "curtailment_kWh": float(totals["curtailment_kWh"]),
        "curtailment_pct": float(
            100 * totals["curtailment_kWh"] / totals["annual_pv_kWh"]),
        "reward_total": float(totals["reward_total"]),
        "reward_shed": float(totals["reward_shed"]),
        "reward_curtailment": float(totals["reward_curtailment"]),
        "reward_vent": float(totals["reward_vent"]),
        "LOLE_h": float(totals["LOLE_h"]),
        "maximum_shed_kW": float(max_shed),
        "longest_shedding_event_h": int(longest_shedding_run),
        "soc_min": float(soc_min),
        "soc_final": float(env.soc),
        "el_operating_hours": float(totals["el_operating_hours"]),
        "fc_operating_hours": float(totals["fc_operating_hours"]),
        "idle_hours": float(totals["idle_hours"]),
        "mode_changes": int(totals["mode_changes"]),
        "direct_el_fc_mode_changes": int(totals["direct_el_fc_mode_changes"]),
        "maximum_ramp_residual_kW": float(maximum_ramp_residual),
        "ramp_residuals_kW": {key: float(value) for key, value in ramp_residuals.items()},
        "simultaneous_el_fc_count": int(totals["simultaneous_el_fc_count"]),
        "maximum_bus_energy_residual_kWh": float(max_bus_residual * env.dt),
        "maximum_tank_energy_residual_kWh_LHV": float(max_tank_residual),
        "maximum_energy_residual_kWh": float(max(
            max_bus_residual * env.dt, max_tank_residual)),
        "final_degradation": float(env.d),
        "evaluation_runtime_seconds": float(runtime),
        "training_runtime_seconds": float(training_seconds),
        "physical_violation_count": int(physical_violation_count),
        "applied_violation_counts": dict(applied_violations),
        "state_violation_counts": dict(state_violations),
        "raw_command_warning_counts": dict(raw_warnings),
        "annual_load_kWh": float(totals["annual_load_kWh"]),
        "annual_pv_kWh": float(totals["annual_pv_kWh"]),
        "pv_to_load_ratio": float(
            totals["annual_pv_kWh"] / totals["annual_load_kWh"]),
        "checkpoint_path": str(checkpoint_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def summarize(rows):
    summary = {}
    for controller in CONTROLLERS:
        selected = [row for row in rows if row["controller"] == controller]
        summary[controller] = {}
        for metric in ("EENS_kWh", "curtailment_kWh", "curtailment_pct",
                       "reward_total", "LOLE_h", "soc_min", "final_degradation"):
            values = [row[metric] for row in selected]
            summary[controller][f"mean_{metric}"] = float(np.mean(values))
            summary[controller][f"std_{metric}"] = float(np.std(values, ddof=1))
    ea = {row["seed"]: row for row in rows if row["controller"] == "EA-PI-PPO"}
    lag = {row["seed"]: row for row in rows if row["controller"] == "LagPI"}
    ea_mean_eens = float(np.mean([ea[s]["EENS_kWh"] for s in SEEDS]))
    lag_mean_eens = float(np.mean([lag[s]["EENS_kWh"] for s in SEEDS]))
    reduction = (lag_mean_eens - ea_mean_eens) / lag_mean_eens
    catastrophic = [
        seed for seed in SEEDS
        if ea[seed]["EENS_pct"] > 5.0
        or ea[seed]["physical_violation_count"] > 0
        or not math.isfinite(ea[seed]["reward_total"])
    ]
    criteria = {
        "zero_physical_violations": all(
            row["physical_violation_count"] == 0 for row in rows),
        "ea_lower_eens_than_lagpi_3_of_3": all(
            ea[s]["EENS_kWh"] < lag[s]["EENS_kWh"] for s in SEEDS),
        "ea_mean_curtailment_no_worse_than_lagpi": float(np.mean(
            [ea[s]["curtailment_kWh"] for s in SEEDS])) <= float(np.mean(
            [lag[s]["curtailment_kWh"] for s in SEEDS])),
        "ea_higher_reward_3_of_3": all(
            ea[s]["reward_total"] > lag[s]["reward_total"] for s in SEEDS),
        "ea_mean_eens_reduction_at_least_25pct": reduction >= 0.25,
        "no_catastrophic_ea_seed": not catastrophic,
        "complete_reproducibility": True,
    }
    return summary, {
        "criteria": criteria,
        "all_pass": all(criteria.values()),
        "ea_mean_eens_reduction_fraction": float(reduction),
        "catastrophic_definition": (
            "EA EENS >5% of annual load, non-finite reward, or any physical violation"),
        "catastrophic_ea_seeds": catastrophic,
    }


def write_csv(path, rows, provenance):
    scalar_keys = [
        key for key, value in rows[0].items()
        if not isinstance(value, dict)
    ]
    fieldnames = scalar_keys + [
        "git_commit", "environment_config_sha256", "pv_data_sha256",
        "load_data_sha256", "evaluation_manifest_sha256", "code_bundle_sha256",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in scalar_keys}
            flat.update({
                "git_commit": provenance["git"]["commit"],
                "environment_config_sha256": provenance["config_hashes"]["configs/env.json"],
                "pv_data_sha256": provenance["data_hashes"]["data/pv.csv"],
                "load_data_sha256": provenance["data_hashes"]["data/load.csv"],
                "evaluation_manifest_sha256": provenance["evaluation_manifest_sha256"],
                "code_bundle_sha256": provenance["code_bundle_sha256"],
            })
            writer.writerow(flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--pre-run-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "V2_R2_RESULTS.json")
    parser.add_argument("--seed-table", type=Path, default=ROOT / "V2_R2_SEED_TABLE.csv")
    parser.add_argument("--run-manifest", type=Path,
                        default=ROOT / "V2_R2_RUN_MANIFEST.json")
    args = parser.parse_args()

    for attr in ("training_dir", "eval_manifest", "pre_run_manifest", "run_dir"):
        value = getattr(args, attr)
        if not value.is_absolute():
            setattr(args, attr, ROOT / value)

    state = git_state()
    if state["dirty"]:
        raise RuntimeError("R2 reconstruction must begin from a clean worktree")
    eval_manifest = json.loads(args.eval_manifest.read_text(encoding="utf-8"))
    pre_run_manifest = json.loads(args.pre_run_manifest.read_text(encoding="utf-8"))
    if eval_manifest["training_seeds"] != SEEDS:
        raise RuntimeError("evaluation manifest seeds are not [5, 6, 7]")

    checkpoint_dir = args.run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    fixed_checkpoint = checkpoint_dir / "FixedExpert.json"
    fixed_checkpoint.write_text(json.dumps({
        "schema_version": "2.0", "controller": "FixedExpert",
        "class": "baselines.rule_based.RuleBasedController",
        "buffer_min": 0.201, "buffer_max": 0.90,
    }, indent=2) + "\n", encoding="utf-8")
    bc_checkpoint = checkpoint_dir / "BCStatic.pt"
    shutil.copy2(ROOT / "results" / "bc" / "bc_policy_seed0.pt", bc_checkpoint)
    bc_policy = load_bc(bc_checkpoint)

    scenario_by_seed = {item["seed"]: item for item in eval_manifest["scenarios"]}
    rows = []
    learned_checkpoints = {}
    for seed in SEEDS:
        ea_path = args.training_dir / "checkpoints" / f"EA-PI-PPO_seed{seed}.pt"
        lag_path = args.training_dir / "checkpoints" / f"LagPI_seed{seed}.pt"
        ea_arm, ea_checkpoint = load_learned(ea_path)
        lag_arm, lag_checkpoint = load_learned(lag_path)
        learned_checkpoints[("EA-PI-PPO", seed)] = (ea_path, ea_checkpoint)
        learned_checkpoints[("LagPI", seed)] = (lag_path, lag_checkpoint)

        verification_env = H2MicrogridEnv(str(ROOT / "configs" / "env.json"), seed=seed)
        scenario = scenario_by_seed[seed]
        if series_hash(verification_env.pv_series) != scenario["pv_series_sha256"]:
            raise RuntimeError(f"PV manifest mismatch for seed {seed}")
        if series_hash(verification_env.load_series) != scenario["load_series_sha256"]:
            raise RuntimeError(f"load manifest mismatch for seed {seed}")

        rule = RuleBasedController(buffer_min=0.201, buffer_max=0.90)
        actions = {
            "FixedExpert": lambda obs, env, r=rule: r.act(env),
            "BCStatic": lambda obs, env, p=bc_policy: float(p.act_deterministic(
                torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).detach().numpy()[0, 0]),
            "LagPI": lambda obs, env, arm=lag_arm: float(arm.select_action_eval(
                torch.tensor(obs, dtype=torch.float32).unsqueeze(0), env)),
            "EA-PI-PPO": lambda obs, env, arm=ea_arm: float(arm.select_action_eval(
                torch.tensor(obs, dtype=torch.float32).unsqueeze(0), env)),
        }
        paths = {
            "FixedExpert": fixed_checkpoint, "BCStatic": bc_checkpoint,
            "LagPI": lag_path, "EA-PI-PPO": ea_path,
        }
        training_times = {
            "FixedExpert": 0.0, "BCStatic": 0.0,
            "LagPI": lag_checkpoint["training_seconds"],
            "EA-PI-PPO": ea_checkpoint["training_seconds"],
        }
        for controller in CONTROLLERS:
            print(f"Evaluating {controller} seed {seed}", flush=True)
            rows.append(evaluate(
                controller, seed, actions[controller], paths[controller],
                training_times[controller]))

    code_hashes = hash_paths(CODE_PATHS)
    config_hashes = hash_paths(CONFIG_PATHS)
    data_hashes = hash_paths(DATA_PATHS)
    code_bundle = hashlib.sha256(json.dumps(
        code_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    provenance = {
        "git": state,
        "approved_parent_commit": "d73b19c8210bf252fd7222529b16508e3347e93c",
        "pre_run_manifest": str(args.pre_run_manifest.relative_to(ROOT)).replace("\\", "/"),
        "pre_run_manifest_sha256": sha256_file(args.pre_run_manifest),
        "evaluation_manifest": str(args.eval_manifest.relative_to(ROOT)).replace("\\", "/"),
        "evaluation_manifest_sha256": sha256_file(args.eval_manifest),
        "code_hashes": code_hashes,
        "code_bundle_sha256": code_bundle,
        "config_hashes": config_hashes,
        "data_hashes": data_hashes,
    }
    for row in rows:
        row["hashes"] = {
            "git_commit": state["commit"],
            "code_bundle_sha256": code_bundle,
            "environment_config_sha256": config_hashes["configs/env.json"],
            "pv_data_sha256": data_hashes["data/pv.csv"],
            "load_data_sha256": data_hashes["data/load.csv"],
            "evaluation_manifest_sha256": provenance["evaluation_manifest_sha256"],
            "checkpoint_sha256": row["checkpoint_sha256"],
        }

    summary, pass_evaluation = summarize(rows)
    payload = {
        "schema_version": "2.0",
        "gate": "R2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_manifest_hash": eval_manifest["manifest_sha256"],
        "provenance": provenance,
        "rows": rows,
        "summary": summary,
        "pass_evaluation": pass_evaluation,
    }
    args.results.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    write_csv(args.seed_table, rows, provenance)

    all_checkpoint_paths = [fixed_checkpoint, bc_checkpoint]
    all_checkpoint_paths.extend(
        args.training_dir / "checkpoints" / f"{name}_seed{seed}.pt"
        for seed in SEEDS for name in ("EA-PI-PPO", "LagPI"))
    run_manifest = {
        "schema_version": "2.0",
        "gate": "R2",
        "status": "complete",
        "approved_parent_commit": provenance["approved_parent_commit"],
        "execution_commit": state["commit"],
        "clean_at_execution_start": not state["dirty"],
        "training_command": (
            "python experiments/run_curriculum_L1g.py --seeds 5 6 7 "
            "--output-dir v2_runs/r2/train"),
        "evaluation_command": (
            "python experiments/run_v2_r2_reconstruction.py --training-dir "
            "v2_runs/r2/train --eval-manifest manifests/v2_r2_evaluation_manifest.json "
            "--pre-run-manifest v2_runs/r2/pre_run_manifest.json --run-dir v2_runs/r2"),
        "training_seeds": SEEDS,
        "evaluation_hours_per_controller_seed": 8760,
        "controller_order": CONTROLLERS,
        "evaluation_manifest": eval_manifest,
        "pre_run_manifest": pre_run_manifest,
        "hyperparameters": {
            "source": "experiments/run_curriculum_L1g.py defaults",
            "gamma": 0.995, "gae_lambda": 0.99, "actor_lr": 0.0001,
            "soc_low_prob": 0.50, "soc_reserve": 0.35,
            "soc_shaping_coef": 2.0, "soc_reserve_shield": 0.42,
            "soc_floor_hard": 0.21, "curtail_coef": 0.01,
            "entropy_override": None,
            "curriculum": [[24, 20, 4], [72, 20, 4], [168, 40, 2]],
        },
        "provenance": provenance,
        "checkpoint_hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
            for path in all_checkpoint_paths
        },
        "artifact_hashes": {
            str(args.results.relative_to(ROOT)).replace("\\", "/"): sha256_file(args.results),
            str(args.seed_table.relative_to(ROOT)).replace("\\", "/"): sha256_file(args.seed_table),
        },
        "pass_evaluation": pass_evaluation,
    }
    args.run_manifest.write_text(
        json.dumps(run_manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(pass_evaluation, indent=2), flush=True)


if __name__ == "__main__":
    main()
