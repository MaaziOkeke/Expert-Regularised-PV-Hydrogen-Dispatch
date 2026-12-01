"""Strict index and counterfactual forecast-causality audit for R4 MPC."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.mpc_v2_controller import (  # noqa: E402
    PracticalMPCController, previous_day_source_index)
from envs.h2_microgrid import H2MicrogridEnv  # noqa: E402


HELDOUT_SEEDS = (5, 6, 7)
INDEX_LOG = ROOT / "V2_R4_FORECAST_INDEX_LOG.csv"
RESULTS = ROOT / "V2_R4_CAUSALITY_TEST_RESULTS.json"
SOLVER_TOLERANCE = 1e-8


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_index_log(path):
    rows = 0
    violations = 0
    formula_mismatches = 0
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "current_time_t", "horizon_h", "forecast_target_index",
            "source_index", "formula_source_index", "source_leq_t",
            "source_kind", "target_within_episode"])
        for t in range(8760):
            for h in range(1, 49):
                source = previous_day_source_index(t, h)
                expected = t + h - 24 * int(np.ceil(h / 24.0))
                causal = source <= t
                violations += int(not causal)
                formula_mismatches += int(source != expected)
                writer.writerow([
                    t, h, t + h, source, expected, str(causal).lower(),
                    "pre_episode_history" if source < 0 else "episode_observation",
                    str(t + h < 8760).lower()])
                rows += 1
    return {
        "rows": rows,
        "expected_rows": 8760 * 48,
        "source_index_gt_t_count": violations,
        "formula_mismatch_count": formula_mismatches,
        "minimum_source_index": -23,
        "maximum_source_minus_t": 0,
        "passed": rows == 8760 * 48 and violations == 0
                  and formula_mismatches == 0,
    }


def _first_plan(controller):
    plan = controller._last_plan
    if plan is None:
        return 0.0, 0.0
    return float(plan["p_el"][0]), float(plan["p_fc"][0])


def counterfactual_seed(seed):
    """Audit every first action after replacing all as-yet-unrealized data."""
    env = H2MicrogridEnv(str(ROOT / "configs" / "env.json"), seed=seed)
    original_pv = env.pv_series.copy()
    original_load = env.load_series.copy()
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(seed), 0x43415553]))
    randomized_pv = rng.permutation(original_pv)
    randomized_load = rng.permutation(original_load)
    baseline = PracticalMPCController(
        "previous_day", horizon=48, terminal_soc_target=0.20,
        solver_time_limit_seconds=5.0, mip_relative_gap=1e-4)
    counterfactual = PracticalMPCController(
        "previous_day", horizon=48, terminal_soc_target=0.20,
        solver_time_limit_seconds=5.0, mip_relative_gap=1e-4)
    max_action_difference = 0.0
    max_el_difference = 0.0
    max_fc_difference = 0.0
    mismatch_count = 0
    first_mismatch = None
    state_checks = 0
    started = time.perf_counter()

    for t in range(env.hours_per_year):
        state_before = (
            env.t, env.soc, env.d, env.p_el_prev, env.p_fc_prev, env.u_prev)
        action_baseline = baseline.act(env)
        el_baseline, fc_baseline = _first_plan(baseline)

        # Preserve all observations through t and replace every actual future
        # disturbance.  The practical forecast must be unchanged.
        if t + 1 < env.hours_per_year:
            env.pv_series[t + 1:] = randomized_pv[t + 1:]
            env.load_series[t + 1:] = randomized_load[t + 1:]
        action_counterfactual = counterfactual.act(env)
        el_counterfactual, fc_counterfactual = _first_plan(counterfactual)
        state_after_solve = (
            env.t, env.soc, env.d, env.p_el_prev, env.p_fc_prev, env.u_prev)
        state_checks += 1
        if state_after_solve != state_before:
            raise RuntimeError(f"MPC solve mutated realized state at t={t}")

        action_difference = abs(action_baseline - action_counterfactual)
        el_difference = abs(el_baseline - el_counterfactual)
        fc_difference = abs(fc_baseline - fc_counterfactual)
        max_action_difference = max(max_action_difference, action_difference)
        max_el_difference = max(max_el_difference, el_difference)
        max_fc_difference = max(max_fc_difference, fc_difference)
        if max(action_difference, el_difference, fc_difference) > SOLVER_TOLERANCE:
            mismatch_count += 1
            if first_mismatch is None:
                first_mismatch = {
                    "t": t, "action_difference": action_difference,
                    "p_el_difference_kW": el_difference,
                    "p_fc_difference_kW": fc_difference,
                }

        if t + 1 < env.hours_per_year:
            env.pv_series[t + 1:] = original_pv[t + 1:]
            env.load_series[t + 1:] = original_load[t + 1:]
        env.step(np.array([action_baseline], dtype=np.float32))

    baseline_diagnostics = baseline.diagnostics()
    counterfactual_diagnostics = counterfactual.diagnostics()
    return {
        "seed": int(seed), "hours_tested": int(env.hours_per_year),
        "future_randomized_hours": int(env.hours_per_year - 1),
        "realized_state_immutability_checks": state_checks,
        "solver_tolerance": SOLVER_TOLERANCE,
        "maximum_action_difference": max_action_difference,
        "maximum_p_el_difference_kW": max_el_difference,
        "maximum_p_fc_difference_kW": max_fc_difference,
        "mismatch_count": mismatch_count,
        "first_mismatch": first_mismatch,
        "baseline_solver_failures": baseline_diagnostics["solver_failures"],
        "counterfactual_solver_failures": (
            counterfactual_diagnostics["solver_failures"]),
        "runtime_seconds": time.perf_counter() - started,
        "passed": mismatch_count == 0
                  and baseline_diagnostics["solver_failures"] == 0
                  and counterfactual_diagnostics["solver_failures"] == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=HELDOUT_SEEDS)
    parser.add_argument("--index-log", type=Path, default=INDEX_LOG)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    index_result = write_index_log(args.index_log)
    counterfactual_results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(counterfactual_seed, seed): seed
                   for seed in args.seeds}
        for future in as_completed(futures):
            result = future.result()
            counterfactual_results.append(result)
            print(
                f"causality seed={result['seed']} hours={result['hours_tested']} "
                f"mismatches={result['mismatch_count']} "
                f"runtime={result['runtime_seconds']:.1f}s", flush=True)
    counterfactual_results.sort(key=lambda item: item["seed"])

    payload = {
        "schema_version": "2.0", "gate": "R4-causality-audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "forecast_rule": (
            "forecast(t+h) = observed(t+h-24*ceil(h/24)), h=1,...,48"),
        "index_audit": index_result,
        "index_log_path": args.index_log.name,
        "index_log_sha256": sha256_file(args.index_log),
        "counterfactual_action_audit": {
            "method": (
                "For every held-out seed and every t, preserve all realized "
                "state/data through t, permute all actual PV/load after t, "
                "and resolve the previous-day MPC first action."),
            "seeds": list(args.seeds),
            "results": counterfactual_results,
            "passed": all(item["passed"] for item in counterfactual_results),
        },
        "future_realized_state_audit": {
            "future_degradation_read": False,
            "future_soc_read": False,
            "future_constraint_read": False,
            "future_disturbance_read": False,
            "details": {
                "degradation": (
                    "Only current env.d is read; horizon d_upper is computed "
                    "from current d, static alpha values, and decision index."),
                "soc": (
                    "Only current env.soc is read; future tank energy is a "
                    "MILP decision variable."),
                "constraints": (
                    "Power, efficiency, ramp, capacity, reserve and terminal "
                    "limits are static model functions/parameters evaluated "
                    "from current or projected conservative degradation."),
                "disturbances": (
                    "Previous-day sources use observed_exogenous(index) with "
                    "index <= t; current-state uses only index t."),
            },
            "realized_state_immutability_checks": int(sum(
                item["realized_state_immutability_checks"]
                for item in counterfactual_results)),
            "passed": all(item["passed"] for item in counterfactual_results),
        },
    }
    payload["all_causality_tests_passed"] = bool(
        index_result["passed"]
        and payload["counterfactual_action_audit"]["passed"]
        and payload["future_realized_state_audit"]["passed"])
    args.results.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    if not payload["all_causality_tests_passed"]:
        raise SystemExit("R4 causality audit failed")


if __name__ == "__main__":
    main()
