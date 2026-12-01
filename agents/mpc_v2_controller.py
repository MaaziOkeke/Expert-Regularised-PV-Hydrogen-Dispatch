"""Frozen-protocol v2 MPC with exact binary EL/FC complementarity."""

from __future__ import annotations

import time
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


FORECAST_KINDS = ("clairvoyant", "previous_day", "current_state")


def previous_day_source_index(t, h):
    """Source for forecast(t+h), following the frozen causal rule exactly."""
    t, h = int(t), int(h)
    if h < 1:
        raise ValueError("previous-day forecast lead h must be >= 1")
    return t + h - 24 * int(math.ceil(h / 24.0))


def persistence_forecast(env, kind, horizon=48):
    """Return a nonempty truncated forecast from information available at t."""
    if kind not in FORECAST_KINDS:
        raise ValueError(f"unsupported forecast kind: {kind}")
    t = int(env.t)
    length = min(int(horizon), int(env.hours_per_year) - t)
    if length <= 0:
        return np.empty(0), np.empty(0)
    if kind == "clairvoyant":
        return (np.asarray(env.pv_series[t:t + length], dtype=np.float64),
                np.asarray(env.load_series[t:t + length], dtype=np.float64))

    pv_now, load_now = env.observed_exogenous(t)
    if kind == "current_state":
        return (np.full(length, pv_now, dtype=np.float64),
                np.full(length, load_now, dtype=np.float64))

    pv = np.empty(length, dtype=np.float64)
    load = np.empty(length, dtype=np.float64)
    pv[0], load[0] = pv_now, load_now
    for lead in range(1, length):
        source = previous_day_source_index(t, lead)
        if source > t:
            raise RuntimeError("previous-day forecast attempted future access")
        pv[lead], load[lead] = env.observed_exogenous(source)
    return pv, load


class PracticalMPCController:
    """48-hour receding-horizon MILP for the v2 hydrogen microgrid.

    The first horizon interval uses the exact current degradation parameters.
    Future intervals use a conservative reachable degradation upper bound,
    preserving feasibility when the problem is re-solved one hour later.
    """

    def __init__(self, forecast_kind, horizon=48, terminal_soc_target=0.20,
                 w_shed=1.0, w_curtail=0.01, w_cycle=1e-6,
                 solver_time_limit_seconds=5.0,
                 mip_relative_gap=1e-4):
        if forecast_kind not in FORECAST_KINDS:
            raise ValueError(f"unsupported forecast kind: {forecast_kind}")
        self.forecast_kind = forecast_kind
        self.horizon = int(horizon)
        self.terminal_soc_target = float(terminal_soc_target)
        self.w_shed = float(w_shed)
        self.w_curtail = float(w_curtail)
        self.w_cycle = float(w_cycle)
        self.solver_time_limit_seconds = float(solver_time_limit_seconds)
        self.mip_relative_gap = float(mip_relative_gap)
        self._solves = 0
        self._failures = 0
        self._solver_seconds = []
        self._binary_violations = 0
        self._last_plan = None
        self._last_message = ""

    def reset(self):
        self._solves = 0
        self._failures = 0
        self._solver_seconds = []
        self._binary_violations = 0
        self._last_plan = None
        self._last_message = ""

    def act(self, env):
        pv, load = persistence_forecast(
            env, self.forecast_kind, self.horizon)
        if len(pv) == 0:
            return 0.0
        p_el, p_fc = self._solve(env, pv, load)
        if p_el > 1e-7:
            return float(np.clip(
                p_el / max(env.deg.p_el_max(env.d), 1e-12), 0.0, 1.0))
        if p_fc > 1e-7:
            return float(np.clip(
                -p_fc / max(env.deg.p_fc_max(env.d), 1e-12), -1.0, 0.0))
        return 0.0

    def _solve(self, env, pv, load):
        started = time.perf_counter()
        self._solves += 1
        h = len(pv)
        dt = float(env.dt)
        capacity = float(env.tank_capacity)
        energy_min = float(env.soc_reserve) * capacity
        energy_max = float(env.soc_max) * capacity
        energy_initial = float(env.soc) * capacity

        # Complementarity limits utilization to one device, hence degradation
        # can increase by at most max(alpha_el, alpha_fc) per future hour.
        alpha_max = max(float(env.deg.alpha_el), float(env.deg.alpha_fc))
        d_upper = np.minimum(
            1.0, float(env.d) + np.arange(h, dtype=np.float64) * alpha_max * dt)
        p_el_max = np.array([env.deg.p_el_max(d) for d in d_upper])
        p_fc_max = np.array([env.deg.p_fc_max(d) for d in d_upper])
        ramp_el = np.array([env.deg.ramp_el_max(d) for d in d_upper])
        ramp_fc = np.array([env.deg.ramp_fc_max(d) for d in d_upper])
        eta_el = np.array([env.deg.eta_el(d) for d in d_upper])
        eta_fc = np.array([env.deg.eta_fc(d) for d in d_upper])

        # Variables: EL, FC, curtailment, shedding, end-of-step tank energy,
        # and one binary mode variable per interval (1=EL, 0=FC/idle).
        n = 6 * h
        i_el, i_fc, i_cur, i_shed, i_energy, i_mode = (
            0, h, 2 * h, 3 * h, 4 * h, 5 * h)
        objective = np.zeros(n, dtype=np.float64)
        objective[i_el:i_el + h] = self.w_cycle * dt
        objective[i_fc:i_fc + h] = self.w_cycle * dt
        objective[i_cur:i_cur + h] = self.w_curtail * dt
        objective[i_shed:i_shed + h] = self.w_shed * dt

        lower = np.zeros(n, dtype=np.float64)
        upper = np.full(n, np.inf, dtype=np.float64)
        upper[i_el:i_el + h] = p_el_max
        upper[i_fc:i_fc + h] = p_fc_max
        lower[i_energy:i_energy + h] = energy_min
        upper[i_energy:i_energy + h] = energy_max
        upper[i_mode:i_mode + h] = 1.0
        net = np.asarray(pv, dtype=np.float64) - np.asarray(load, dtype=np.float64)
        el_carry_steps = int(np.ceil(
            float(np.max(p_el_max)) / max(float(np.min(ramp_el)), 1e-12)))
        fc_carry_steps = int(np.ceil(
            float(np.max(p_fc_max)) / max(float(np.min(ramp_fc)), 1e-12)))
        mode_fixed = np.zeros(h, dtype=bool)
        for k in range(h):
            if net[k] > 1e-9:
                prior_deficit = (
                    (k < fc_carry_steps and env.p_fc_prev > 1e-9)
                    or np.any(net[max(0, k - fc_carry_steps):k] < -1e-9))
                if not prior_deficit:
                    upper[i_fc + k] = 0.0
                    lower[i_mode + k] = upper[i_mode + k] = 1.0
                    mode_fixed[k] = True
            elif net[k] < -1e-9:
                prior_surplus = (
                    (k < el_carry_steps and env.p_el_prev > 1e-9)
                    or np.any(net[max(0, k - el_carry_steps):k] > 1e-9))
                if not prior_surplus:
                    upper[i_el + k] = 0.0
                    lower[i_mode + k] = upper[i_mode + k] = 0.0
                    mode_fixed[k] = True
            elif env.p_el_prev <= 1e-9 and env.p_fc_prev <= 1e-9 and k == 0:
                upper[i_el + k] = upper[i_fc + k] = 0.0
                lower[i_mode + k] = upper[i_mode + k] = 0.0
                mode_fixed[k] = True
        integrality = np.zeros(n, dtype=np.int32)
        integrality[i_mode:i_mode + h] = 1

        # Rows: balance, storage, two ramps, two mode constraints,
        # availability, successor ramp-down reserve, and terminal floor.
        max_rows = 9 * h + 1
        matrix = lil_matrix((max_rows, n), dtype=np.float64)
        row_lower = np.full(max_rows, -np.inf, dtype=np.float64)
        row_upper = np.full(max_rows, np.inf, dtype=np.float64)
        row = 0
        for k in range(h):
            # Electrical balance.
            matrix[row, i_el + k] = 1.0
            matrix[row, i_fc + k] = -1.0
            matrix[row, i_cur + k] = 1.0
            matrix[row, i_shed + k] = -1.0
            row_lower[row] = row_upper[row] = float(pv[k] - load[k])
            row += 1

            # LHV tank balance.
            matrix[row, i_energy + k] = 1.0
            matrix[row, i_el + k] = -eta_el[k] * dt
            matrix[row, i_fc + k] = dt / eta_fc[k]
            if k == 0:
                row_lower[row] = row_upper[row] = energy_initial
            else:
                matrix[row, i_energy + k - 1] = -1.0
                row_lower[row] = row_upper[row] = 0.0
            row += 1

            # EL and FC ramp-up/down constraints.
            matrix[row, i_el + k] = 1.0
            if k == 0:
                row_lower[row] = float(env.p_el_prev) - ramp_el[k]
                row_upper[row] = float(env.p_el_prev) + ramp_el[k]
            else:
                matrix[row, i_el + k - 1] = -1.0
                row_lower[row], row_upper[row] = -ramp_el[k], ramp_el[k]
            row += 1
            matrix[row, i_fc + k] = 1.0
            if k == 0:
                row_lower[row] = float(env.p_fc_prev) - ramp_fc[k]
                row_upper[row] = float(env.p_fc_prev) + ramp_fc[k]
            else:
                matrix[row, i_fc + k - 1] = -1.0
                row_lower[row], row_upper[row] = -ramp_fc[k], ramp_fc[k]
            row += 1

            # Exact binary complementarity: EL <= M*y; FC <= M*(1-y).
            matrix[row, i_el + k] = 1.0
            matrix[row, i_mode + k] = -p_el_max[k]
            row_upper[row] = 0.0
            row += 1
            matrix[row, i_fc + k] = 1.0
            matrix[row, i_mode + k] = p_fc_max[k]
            row_upper[row] = p_fc_max[k]
            row += 1
            # Give idle a unique binary representation (y=0). This removes
            # duplicate idle branches without imposing a material minimum
            # operating power.
            if not mode_fixed[k]:
                matrix[row, i_el + k] = 1.0
                matrix[row, i_mode + k] = -1e-6
                row_lower[row] = 0.0
                row += 1

            # Correct tank availability cap.
            matrix[row, i_fc + k] = 1.0
            if k == 0:
                row_upper[row] = energy_initial * eta_fc[k] / dt
            else:
                matrix[row, i_energy + k - 1] = -eta_fc[k] / dt
                row_upper[row] = 0.0
            row += 1

            # Next-hour FC ramp-down hydrogen reserve. Future degradation is
            # conservatively bounded; no successor reserve exists at hour 8759.
            global_hour = int(env.t) + k
            if global_hour < int(env.hours_per_year) - 1:
                d_next = min(1.0, float(env.d) + (k + 1) * alpha_max * dt)
                eta_next = float(env.deg.eta_fc(d_next))
                ramp_next = float(env.deg.ramp_fc_max(d_next))
                matrix[row, i_energy + k] = 1.0
                matrix[row, i_fc + k] = -dt / eta_next
                row_lower[row] = -ramp_next * dt / eta_next
                row += 1

        terminal_floor = max(
            energy_min, min(energy_initial, self.terminal_soc_target * capacity))
        matrix[row, i_energy + h - 1] = 1.0
        row_lower[row] = terminal_floor
        row += 1

        constraints = LinearConstraint(
            matrix[:row].tocsr(), row_lower[:row], row_upper[:row])
        result = milp(
            c=objective, integrality=integrality,
            bounds=Bounds(lower, upper), constraints=constraints,
            options={"time_limit": self.solver_time_limit_seconds,
                     "mip_rel_gap": self.mip_relative_gap, "presolve": True})
        elapsed = time.perf_counter() - started
        self._solver_seconds.append(elapsed)
        self._last_message = str(result.message)
        if not result.success or result.x is None:
            self._failures += 1
            self._last_plan = None
            return 0.0, 0.0

        p_el = np.asarray(result.x[i_el:i_el + h], dtype=np.float64)
        p_fc = np.asarray(result.x[i_fc:i_fc + h], dtype=np.float64)
        mode = np.asarray(result.x[i_mode:i_mode + h], dtype=np.float64)
        # HiGHS enforces integrality to its internal feasibility tolerance.
        simultaneous = (p_el > 1e-4) & (p_fc > 1e-4)
        nonbinary = np.abs(mode - np.round(mode)) > 1e-4
        if np.any(simultaneous) or np.any(nonbinary):
            self._binary_violations += 1
        self._last_plan = {
            "p_el": p_el, "p_fc": p_fc, "mode": mode,
            "energy": np.asarray(
                result.x[i_energy:i_energy + h], dtype=np.float64),
        }

        # Use the binary mode to remove solver-tolerance leakage exactly.
        if mode[0] >= 0.5:
            return max(0.0, float(p_el[0])), 0.0
        return 0.0, max(0.0, float(p_fc[0]))

    def diagnostics(self):
        values = np.asarray(self._solver_seconds, dtype=np.float64)
        return {
            "solver_calls": int(self._solves),
            "solver_failures": int(self._failures),
            "binary_solution_violations": int(self._binary_violations),
            "solver_runtime_seconds": float(values.sum()) if len(values) else 0.0,
            "mean_solver_seconds_per_step": float(values.mean()) if len(values) else 0.0,
            "p95_solver_seconds_per_step": float(
                np.quantile(values, 0.95)) if len(values) else 0.0,
            "maximum_solver_seconds_per_step": float(values.max()) if len(values) else 0.0,
            "last_solver_message": self._last_message,
        }
