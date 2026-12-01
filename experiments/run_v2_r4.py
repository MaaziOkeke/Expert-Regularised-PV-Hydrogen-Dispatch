"""R4 development tuning, freeze, and paired held-out MPC evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.mpc_v2_controller import PracticalMPCController
from baselines.degradation_aware_rule import (
    DegradationAwareRuleConfig, DegradationAwareRuleController)
from baselines.rule_based import RuleBasedController
from envs.h2_microgrid import H2MicrogridEnv
from experiments.run_v2_r3 import (
    LOLE_TOL_KW, PHYSICAL_TOL, RAW_SHED_TOL_KW, checkpoint_paths,
    load_bc, load_learned, series_record, update_outage)


DEV_SEEDS = [0, 1, 2, 3, 4]
HELDOUT_SEEDS = [5, 6, 7]
TERMINAL_TARGETS = [0.20, 0.35, 0.50]
FORECASTS = ["current_state", "previous_day", "clairvoyant"]
NAMES = {
    "current_state": "MPC-CurrentState",
    "previous_day": "MPC-PreviousDay",
    "clairvoyant": "MPC-Clairvoyant",
}
TUNING_DETAILS = ROOT / "v2_runs" / "r4" / "terminal_tuning.json"
R3_MANIFEST = ROOT / "V2_R3_HELDOUT_MANIFEST.json"
R3_RULES = ROOT / "V2_R3_FROZEN_RULES.json"
R4_CONFIGS = ROOT / "V2_R4_FROZEN_CONFIGS.json"
ACCEPTABLE_MEAN_STEP_SECONDS = 0.25
ACCEPTABLE_ANNUAL_SECONDS = 2190.0

CODE_PATHS = [
    "envs/h2_microgrid.py", "envs/degradation.py", "envs/safety.py",
    "agents/mpc_v2_controller.py", "experiments/run_v2_r4.py",
    "experiments/audit_v2_r4_causality.py",
    "baselines/degradation_aware_rule.py", "baselines/rule_based.py",
    "agents/policy.py", "agents/ppo_stage4_arms.py",
    "agents/ppo_q1_arms.py", "agents/safety_layers.py",
    "agents/safety_memory.py", "agents/cl_methods.py",
]
CONFIG_PATHS = [
    "configs/env.json", "configs/v2_experiment_manifest.json",
    "results/critics/pid_gains_frozen.json",
]
DATA_PATHS = ["data/pv.csv", "data/load.csv"]


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(payload):
    return sha256_bytes(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode())


def hash_paths(paths):
    return {path: sha256_file(ROOT / path) for path in paths}


def git_state():
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
    }


def controller_action(controller):
    if isinstance(controller, PracticalMPCController):
        return lambda obs, env: controller.act(env)
    if isinstance(controller, DegradationAwareRuleController):
        return lambda obs, env: controller.act(obs, env)
    if isinstance(controller, RuleBasedController):
        return lambda obs, env: controller.act(env)
    if hasattr(controller, "act_deterministic"):
        return lambda obs, env: float(controller.act_deterministic(
            torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        ).detach().numpy()[0, 0])
    return lambda obs, env: float(controller.select_action_eval(
        torch.tensor(obs, dtype=torch.float32).unsqueeze(0), env))


def evaluate(controller, seed):
    env = H2MicrogridEnv(str(ROOT / "configs" / "env.json"), seed=seed)
    action_fn = controller_action(controller)
    started = time.perf_counter()
    action_times = []
    totals = Counter()
    raw_outage = {"lole_h": 0, "count": 0, "current_h": 0,
                  "longest_h": 0, "previous_active": False}
    thresholded = {"lole_h": 0, "count": 0, "current_h": 0,
                   "longest_h": 0, "previous_active": False}
    ramp_residuals = {key: -math.inf for key in
                      ("el_up", "el_down", "fc_up", "fc_down")}
    max_bus_residual = max_tank_residual = max_shed = 0.0
    soc_min = 1.0
    previous_mode = None
    applied_violations = Counter()

    for _ in range(8760):
        d_before = env.d
        e_before = env.soc * env.tank_capacity
        p_el_before, p_fc_before = env.p_el_prev, env.p_fc_prev
        ramp_el = env.deg.ramp_el_max(d_before)
        ramp_fc = env.deg.ramp_fc_max(d_before)
        obs = env._obs()
        action_started = time.perf_counter()
        action = float(action_fn(obs, env))
        action_times.append(time.perf_counter() - action_started)
        _, reward, done, info = env.step(np.array([action], dtype=np.float32))

        shed = info["p_shed"]
        update_outage(shed > RAW_SHED_TOL_KW, raw_outage)
        update_outage(shed > LOLE_TOL_KW, thresholded)
        totals["EENS_kWh"] += shed * env.dt
        totals["curtailment_kWh"] += info["p_curtail"] * env.dt
        totals["annual_load_kWh"] += info["load"] * env.dt
        totals["annual_pv_kWh"] += info["pv"] * env.dt
        totals["reward_total"] += reward
        totals["reward_shed"] -= shed
        totals["reward_curtailment"] -= 0.01 * info["p_curtail"]
        totals["reward_vent"] -= 0.01 * info["p_vent_elec"]
        totals["el_energy_kWh"] += info["p_el"] * env.dt
        totals["fc_energy_kWh"] += info["p_fc"] * env.dt
        totals["h2_throughput_kWh_LHV"] += (
            info["p_el"] * info["eta_el"]
            + info["p_fc"] / info["eta_fc"]) * env.dt
        max_shed = max(max_shed, shed)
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
        previous_mode = mode

        current = {
            "el_up": info["p_el"] - p_el_before - ramp_el,
            "el_down": p_el_before - info["p_el"] - ramp_el,
            "fc_up": info["p_fc"] - p_fc_before - ramp_fc,
            "fc_down": p_fc_before - info["p_fc"] - ramp_fc,
        }
        for name, value in current.items():
            ramp_residuals[name] = max(ramp_residuals[name], value)
        bus = (info["pv"] + info["p_fc"] + shed - info["load"]
               - info["p_el"] - info["p_curtail"])
        e_after = info["soc"] * env.tank_capacity
        tank_expected = (
            e_before + info["p_el"] * info["eta_el"] * env.dt
            - info["p_fc"] / info["eta_fc"] * env.dt
            - info["p_vent_elec"] * info["eta_el"] * env.dt)
        max_bus_residual = max(max_bus_residual, abs(bus) * env.dt)
        max_tank_residual = max(max_tank_residual, abs(e_after - tank_expected))
        applied_violations.update(info["applied_violations"].keys())
        totals["simultaneous_count"] += int(
            info["p_el"] > 1e-6 and info["p_fc"] > 1e-6)
        if done:
            break

    action_values = np.asarray(action_times, dtype=np.float64)
    max_ramp = max(ramp_residuals.values())
    physical_violations = (
        sum(applied_violations.values())
        + int(max_ramp > PHYSICAL_TOL)
        + int(max_bus_residual > PHYSICAL_TOL)
        + int(max_tank_residual > PHYSICAL_TOL)
        + int(totals["simultaneous_count"] > 0)
        + int(soc_min < env.soc_reserve - PHYSICAL_TOL
              or env.soc > env.soc_max + PHYSICAL_TOL))
    diagnostics = (controller.diagnostics()
                   if isinstance(controller, PracticalMPCController) else {})
    return {
        "seed": seed, "evaluation_hours": env.t,
        "EENS_kWh": float(totals["EENS_kWh"]),
        "EENS_pct_load": float(100 * totals["EENS_kWh"] / totals["annual_load_kWh"]),
        "curtailment_kWh": float(totals["curtailment_kWh"]),
        "curtailment_pct_pv": float(
            100 * totals["curtailment_kWh"] / totals["annual_pv_kWh"]),
        "reward_total": float(totals["reward_total"]),
        "reward_shed": float(totals["reward_shed"]),
        "reward_curtailment": float(totals["reward_curtailment"]),
        "reward_vent": float(totals["reward_vent"]),
        "LOLE_raw_h": int(raw_outage["lole_h"]),
        "outage_count_raw": int(raw_outage["count"]),
        "longest_outage_raw_h": int(raw_outage["longest_h"]),
        "LOLE_thresholded_h": int(thresholded["lole_h"]),
        "outage_count_thresholded": int(thresholded["count"]),
        "longest_outage_thresholded_h": int(thresholded["longest_h"]),
        "lole_threshold_kW": LOLE_TOL_KW,
        "maximum_shed_kW": float(max_shed),
        "soc_min": float(soc_min), "soc_final": float(env.soc),
        "el_operating_hours": float(totals["el_operating_hours"]),
        "fc_operating_hours": float(totals["fc_operating_hours"]),
        "idle_hours": float(totals["idle_hours"]),
        "mode_changes": int(totals["mode_changes"]),
        "el_energy_kWh": float(totals["el_energy_kWh"]),
        "fc_energy_kWh": float(totals["fc_energy_kWh"]),
        "h2_throughput_kWh_LHV": float(totals["h2_throughput_kWh_LHV"]),
        "equivalent_full_cycles": float(
            totals["h2_throughput_kWh_LHV"] / (2 * env.tank_capacity)),
        "maximum_ramp_residual_kW": float(max_ramp),
        "simultaneous_el_fc_count": int(totals["simultaneous_count"]),
        "maximum_energy_residual_kWh": float(max(
            max_bus_residual, max_tank_residual)),
        "physical_violation_count": int(physical_violations),
        "final_degradation": float(env.d),
        "annual_load_kWh": float(totals["annual_load_kWh"]),
        "annual_pv_kWh": float(totals["annual_pv_kWh"]),
        "annual_runtime_seconds": float(time.perf_counter() - started),
        "control_runtime_seconds": float(action_values.sum()),
        "mean_control_seconds_per_step": float(action_values.mean()),
        "p95_control_seconds_per_step": float(np.quantile(action_values, 0.95)),
        "maximum_control_seconds_per_step": float(action_values.max()),
        "solver_calls": int(diagnostics.get("solver_calls", 0)),
        "solver_failures": int(diagnostics.get("solver_failures", 0)),
        "binary_solution_violations": int(
            diagnostics.get("binary_solution_violations", 0)),
        "solver_runtime_seconds": float(
            diagnostics.get("solver_runtime_seconds", 0.0)),
        "mean_solver_seconds_per_step": float(
            diagnostics.get("mean_solver_seconds_per_step", 0.0)),
        "p95_solver_seconds_per_step": float(
            diagnostics.get("p95_solver_seconds_per_step", 0.0)),
        "maximum_solver_seconds_per_step": float(
            diagnostics.get("maximum_solver_seconds_per_step", 0.0)),
    }


def tune_one(task):
    forecast, target, seed = task
    controller = PracticalMPCController(
        forecast, terminal_soc_target=target)
    return {"forecast_kind": forecast, "terminal_soc_target": target,
            **evaluate(controller, seed)}


def run_tune(workers):
    tasks = [(forecast, target, seed) for forecast in FORECASTS
             for target in TERMINAL_TARGETS for seed in DEV_SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(tune_one, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"Tune {completed}/{len(tasks)} {row['forecast_kind']} "
                  f"target={row['terminal_soc_target']:.2f} seed={row['seed']} "
                  f"EENS={row['EENS_kWh']:.2f} curt={row['curtailment_kWh']:.1f} "
                  f"runtime={row['annual_runtime_seconds']:.1f}s", flush=True)

    aggregates = []
    selected = {}
    for forecast in FORECASTS:
        candidates = []
        for target in TERMINAL_TARGETS:
            chosen = [row for row in rows if row["forecast_kind"] == forecast
                      and row["terminal_soc_target"] == target]
            aggregate = {
                "forecast_kind": forecast, "terminal_soc_target": target,
                "mean_EENS_kWh": float(np.mean([x["EENS_kWh"] for x in chosen])),
                "mean_curtailment_kWh": float(np.mean(
                    [x["curtailment_kWh"] for x in chosen])),
                "mean_reward_total": float(np.mean(
                    [x["reward_total"] for x in chosen])),
                "physical_violation_count": int(sum(
                    x["physical_violation_count"] for x in chosen)),
                "solver_failures": int(sum(x["solver_failures"] for x in chosen)),
                "binary_solution_violations": int(sum(
                    x["binary_solution_violations"] for x in chosen)),
                "mean_annual_runtime_seconds": float(np.mean(
                    [x["annual_runtime_seconds"] for x in chosen])),
            }
            aggregates.append(aggregate)
            if (aggregate["physical_violation_count"] == 0
                    and aggregate["solver_failures"] == 0
                    and aggregate["binary_solution_violations"] == 0):
                candidates.append(aggregate)
        if not candidates:
            raise RuntimeError(f"no feasible terminal treatment for {forecast}")
        best = max(candidates, key=lambda x: (
            x["mean_reward_total"], -x["mean_annual_runtime_seconds"],
            -x["terminal_soc_target"]))
        selected[forecast] = best["terminal_soc_target"]

    payload = {
        "schema_version": "2.0", "gate": "R4-development-tuning",
        "development_seeds": DEV_SEEDS,
        "candidate_terminal_soc_targets": TERMINAL_TARGETS,
        "selection_rule": (
            "highest mean development reward among candidates with zero physical, "
            "solver, and binary-solution failures; runtime then lower target tie-break"),
        "rows": sorted(rows, key=lambda x: (
            x["forecast_kind"], x["terminal_soc_target"], x["seed"])),
        "aggregates": aggregates, "selected": selected,
    }
    TUNING_DETAILS.parent.mkdir(parents=True, exist_ok=True)
    TUNING_DETAILS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Selected terminal targets:", selected, flush=True)


def checkpoint_hashes():
    output = {}
    for key, path in checkpoint_paths().items():
        label = key if isinstance(key, str) else f"{key[0]}_seed{key[1]}"
        output[label] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
        }
    return output


def closest_rule():
    frozen = json.loads(R3_RULES.read_text(encoding="utf-8"))
    return next(rule for rule in frozen["rules"] if rule["rule_id"] == "R3R065")


def run_freeze(config_path, manifest_path):
    state = git_state()
    if state["dirty"]:
        raise RuntimeError("R4 freeze requires a clean committed code/protocol state")
    tuning = json.loads(TUNING_DETAILS.read_text(encoding="utf-8"))
    configs = {}
    for forecast in FORECASTS:
        config = {
            "forecast_kind": forecast, "horizon_hours": 48,
            "terminal_soc_target": tuning["selected"][forecast],
            "terminal_floor": "max(reserve, min(current_soc, target))",
            "w_shed": 1.0, "w_curtail": 0.01, "w_cycle": 1e-6,
            "solver": "scipy.optimize.milp/HiGHS",
            "solver_time_limit_seconds": 5.0,
            "mip_relative_gap": 0.0001,
            "binary_complementarity": True,
        }
        configs[NAMES[forecast]] = {
            "config": config, "config_sha256": canonical_hash(config)}
    frozen = {
        "schema_version": "2.0", "gate": "R4",
        "status": "frozen_before_heldout", "development_seeds": DEV_SEEDS,
        "terminal_tuning": {
            "candidates": TERMINAL_TARGETS,
            "selection_rule": tuning["selection_rule"],
            "aggregates": tuning["aggregates"],
        },
        "configs": configs,
        "runtime_acceptability": {
            "maximum_mean_control_seconds_per_step": ACCEPTABLE_MEAN_STEP_SECONDS,
            "maximum_annual_runtime_seconds": ACCEPTABLE_ANNUAL_SECONDS,
            "required_solver_failures": 0,
            "required_physical_violations": 0,
        },
    }
    config_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    r3_manifest = json.loads(R3_MANIFEST.read_text(encoding="utf-8"))
    rule = closest_rule()
    manifest = {
        "schema_version": "2.0", "gate": "R4-heldout",
        "status": "frozen_before_heldout", "freeze_source_commit": state["commit"],
        "frozen_configs_path": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "frozen_configs_sha256": sha256_file(config_path),
        "r3_heldout_manifest_sha256": sha256_file(R3_MANIFEST),
        "r3_frozen_rules_sha256": sha256_file(R3_RULES),
        "heldout_seeds": HELDOUT_SEEDS,
        "scenarios": r3_manifest["scenarios"],
        "closest_rule": rule,
        "controllers": [
            "EA-PI-PPO", "BCStatic", "R3R065", "FixedExpert",
            "MPC-CurrentState", "MPC-PreviousDay", "MPC-Clairvoyant"],
        "code_hashes": hash_paths(CODE_PATHS),
        "config_hashes": hash_paths(CONFIG_PATHS),
        "data_hashes": hash_paths(DATA_PATHS),
        "checkpoint_hashes": checkpoint_hashes(),
        "lole_threshold_kW": LOLE_TOL_KW, "EENS_thresholded": False,
        "dominance": {
            "objectives": ["mean_EENS_kWh", "mean_curtailment_kWh"],
            "direction": "minimize",
            "dominates": "weakly no worse on both and strictly better on one",
        },
        "stop_condition": (
            "FAIL if current-state or previous-day MPC dominates EA, has zero "
            "physical and solver failures, and meets both frozen runtime limits"),
        "pass_condition": "EA remains nondominated against both practical MPCs",
        "clairvoyant_dominance_is_failure": False,
    }
    manifest["manifest_payload_sha256"] = canonical_hash(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify_frozen(manifest_path):
    state = git_state()
    if state["dirty"]:
        raise RuntimeError("R4 held-out evaluation requires a clean worktree")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.pop("manifest_payload_sha256")
    if canonical_hash(manifest) != expected:
        raise RuntimeError("R4 manifest payload hash mismatch")
    manifest["manifest_payload_sha256"] = expected
    config_path = ROOT / manifest["frozen_configs_path"]
    if sha256_file(config_path) != manifest["frozen_configs_sha256"]:
        raise RuntimeError("R4 frozen config hash mismatch")
    if sha256_file(R3_MANIFEST) != manifest["r3_heldout_manifest_sha256"]:
        raise RuntimeError("R3 held-out manifest changed")
    if sha256_file(R3_RULES) != manifest["r3_frozen_rules_sha256"]:
        raise RuntimeError("R3 frozen rules changed")
    for category in ("code_hashes", "config_hashes", "data_hashes"):
        for path, digest in manifest[category].items():
            if sha256_file(ROOT / path) != digest:
                raise RuntimeError(f"R4 frozen input changed: {path}")
    for item in manifest["checkpoint_hashes"].values():
        if sha256_file(ROOT / item["path"]) != item["sha256"]:
            raise RuntimeError(f"R4 checkpoint changed: {item['path']}")
    for scenario in manifest["scenarios"]:
        if series_record(scenario["seed"]) != scenario:
            raise RuntimeError(f"R4 scenario changed: seed {scenario['seed']}")
    configs = json.loads(config_path.read_text(encoding="utf-8"))
    for item in configs["configs"].values():
        if canonical_hash(item["config"]) != item["config_sha256"]:
            raise RuntimeError("R4 individual MPC config hash mismatch")
    return manifest, configs, state


def mpc_heldout_one(task):
    name, config, seed = task
    controller = PracticalMPCController(
        config["forecast_kind"], horizon=config["horizon_hours"],
        terminal_soc_target=config["terminal_soc_target"],
        w_shed=config["w_shed"], w_curtail=config["w_curtail"],
        w_cycle=config["w_cycle"],
        solver_time_limit_seconds=config["solver_time_limit_seconds"],
        mip_relative_gap=config["mip_relative_gap"])
    return {"controller": name, "kind": "mpc",
            "config_sha256": canonical_hash(config), **evaluate(controller, seed)}


def aggregate_rows(rows):
    output = {}
    for name in sorted({row["controller"] for row in rows}):
        chosen = [row for row in rows if row["controller"] == name]
        output[name] = {
            "mean_EENS_kWh": float(np.mean([x["EENS_kWh"] for x in chosen])),
            "mean_EENS_pct_load": float(np.mean([x["EENS_pct_load"] for x in chosen])),
            "mean_curtailment_kWh": float(np.mean(
                [x["curtailment_kWh"] for x in chosen])),
            "mean_curtailment_pct_pv": float(np.mean(
                [x["curtailment_pct_pv"] for x in chosen])),
            "mean_reward_total": float(np.mean([x["reward_total"] for x in chosen])),
            "mean_LOLE_thresholded_h": float(np.mean(
                [x["LOLE_thresholded_h"] for x in chosen])),
            "maximum_shed_kW": float(max(x["maximum_shed_kW"] for x in chosen)),
            "maximum_longest_outage_thresholded_h": int(max(
                x["longest_outage_thresholded_h"] for x in chosen)),
            "mean_soc_min": float(np.mean([x["soc_min"] for x in chosen])),
            "mean_soc_final": float(np.mean([x["soc_final"] for x in chosen])),
            "mean_equivalent_full_cycles": float(np.mean(
                [x["equivalent_full_cycles"] for x in chosen])),
            "mean_mode_changes": float(np.mean([x["mode_changes"] for x in chosen])),
            "physical_violation_count": int(sum(
                x["physical_violation_count"] for x in chosen)),
            "solver_failures": int(sum(x["solver_failures"] for x in chosen)),
            "binary_solution_violations": int(sum(
                x["binary_solution_violations"] for x in chosen)),
            "mean_annual_runtime_seconds": float(np.mean(
                [x["annual_runtime_seconds"] for x in chosen])),
            "mean_control_seconds_per_step": float(np.mean(
                [x["mean_control_seconds_per_step"] for x in chosen])),
            "maximum_control_seconds_per_step": float(max(
                x["maximum_control_seconds_per_step"] for x in chosen)),
        }
    return output


def run_heldout(manifest_path, csv_path, json_path, workers):
    manifest, configs, state = verify_frozen(manifest_path)
    rows = []
    tasks = []
    for name, item in configs["configs"].items():
        for seed in HELDOUT_SEEDS:
            tasks.append((name, item["config"], seed))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(mpc_heldout_one, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"Heldout MPC {completed}/{len(tasks)} {row['controller']} "
                  f"seed={row['seed']} EENS={row['EENS_kWh']:.2f} "
                  f"curt={row['curtailment_kWh']:.1f} "
                  f"runtime={row['annual_runtime_seconds']:.1f}s", flush=True)

    rule_data = manifest["closest_rule"]
    rule_config = DegradationAwareRuleConfig(**rule_data["config"])
    paths = checkpoint_paths()
    for seed in HELDOUT_SEEDS:
        references = {
            "EA-PI-PPO": load_learned(paths[("EA-PI-PPO", seed)]),
            "BCStatic": load_bc(paths["BCStatic"]),
            "R3R065": DegradationAwareRuleController(rule_config),
            "FixedExpert": RuleBasedController(buffer_min=0.201, buffer_max=0.90),
        }
        for name, controller in references.items():
            print(f"Heldout reference {name} seed={seed}", flush=True)
            rows.append({"controller": name, "kind": "reference",
                         "config_sha256": (rule_data["config_sha256"]
                                           if name == "R3R065" else ""),
                         **evaluate(controller, seed)})

    rows.sort(key=lambda x: (x["controller"], x["seed"]))
    aggregate = aggregate_rows(rows)
    ea = aggregate["EA-PI-PPO"]
    practical = ["MPC-CurrentState", "MPC-PreviousDay"]
    dominating = []
    runtime_ok = {}
    for name in practical:
        item = aggregate[name]
        runtime_ok[name] = (
            item["mean_control_seconds_per_step"] <= ACCEPTABLE_MEAN_STEP_SECONDS
            and item["mean_annual_runtime_seconds"] <= ACCEPTABLE_ANNUAL_SECONDS
            and item["solver_failures"] == 0
            and item["physical_violation_count"] == 0)
        if (runtime_ok[name]
                and item["mean_EENS_kWh"] <= ea["mean_EENS_kWh"]
                and item["mean_curtailment_kWh"] <= ea["mean_curtailment_kWh"]
                and (item["mean_EENS_kWh"] < ea["mean_EENS_kWh"]
                     or item["mean_curtailment_kWh"] < ea["mean_curtailment_kWh"])):
            dominating.append(name)

    nondominated = []
    for name, candidate in aggregate.items():
        if not any(
            other["mean_EENS_kWh"] <= candidate["mean_EENS_kWh"]
            and other["mean_curtailment_kWh"] <= candidate["mean_curtailment_kWh"]
            and (other["mean_EENS_kWh"] < candidate["mean_EENS_kWh"]
                 or other["mean_curtailment_kWh"] < candidate["mean_curtailment_kWh"])
            for other_name, other in aggregate.items() if other_name != name):
            nondominated.append(name)

    budgets = {}
    for budget in [0.05, 0.10, 0.20, 0.50]:
        eligible = [name for name in aggregate if all(
            row["EENS_pct_load"] <= budget for row in rows
            if row["controller"] == name)]
        best = min(eligible, key=lambda n: aggregate[n]["mean_curtailment_kWh"]) \
            if eligible else None
        budgets[str(budget)] = {
            "eligible_all_heldout_seeds": eligible,
            "minimum_curtailment_controller": best,
            "minimum_mean_curtailment_kWh": (
                None if best is None else aggregate[best]["mean_curtailment_kWh"]),
        }

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema_version": "2.0", "gate": "R4",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_commit": state["commit"],
        "run_manifest_sha256": sha256_file(manifest_path),
        "frozen_configs_sha256": manifest["frozen_configs_sha256"],
        "rows": rows, "aggregate": aggregate,
        "nondominated": nondominated, "runtime_acceptable": runtime_ok,
        "practical_mpc_dominating_ea": dominating,
        "engineering_superiority_claim": "FAIL" if dominating else "PASS",
        "ea_nondominated_against_practical_mpc": not dominating,
        "clairvoyant_dominance_is_failure": False,
        "reliability_budgets": budgets,
        "provenance": {
            "code_hashes": manifest["code_hashes"],
            "config_hashes": manifest["config_hashes"],
            "data_hashes": manifest["data_hashes"],
            "checkpoint_hashes": manifest["checkpoint_hashes"],
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    tune = sub.add_parser("tune")
    tune.add_argument("--workers", type=int, default=3)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--configs", type=Path, default=R4_CONFIGS)
    freeze.add_argument("--manifest", type=Path,
                        default=ROOT / "V2_R4_RUN_MANIFEST.json")
    heldout = sub.add_parser("heldout")
    heldout.add_argument("--manifest", type=Path,
                         default=ROOT / "V2_R4_RUN_MANIFEST.json")
    heldout.add_argument("--csv", type=Path, default=ROOT / "V2_R4_RESULTS.csv")
    heldout.add_argument("--json", type=Path, default=ROOT / "V2_R4_RESULTS.json")
    heldout.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.operation == "tune":
        run_tune(args.workers)
    elif args.operation == "freeze":
        run_freeze(args.configs, args.manifest)
    else:
        run_heldout(args.manifest, args.csv, args.json, args.workers)


if __name__ == "__main__":
    main()
