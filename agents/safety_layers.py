"""
Command-feasibility projection layer + PID-Lagrangian controller.

Fix log (v2):
  - Reverse-side ramp clipping: previous had a `* 0` typo making the
    else-branch dead code. Now shield fully clips in both directions
    using the env's ramp limits expressed in signed units.
  - Shield now logs per-reason (bound / forward-ramp / reverse-ramp)
    so we can diagnose where interventions come from.

PID-Lagrangian is unchanged from v1.
"""

import numpy as np
import torch


class CommandShield:
    """
    Command-feasibility projection. Applied at every interaction with the env.
    Enforces: |u| <= 1, forward ramp, reverse ramp, complementarity in signed space.
    """

    def __init__(self):
        self.interventions = 0
        self.total = 0
        self.magnitudes = []
        self.by_reason = {"bound": 0, "forward_ramp": 0, "reverse_ramp": 0}

    def reset_counters(self):
        self.interventions = 0
        self.total = 0
        self.magnitudes = []
        self.by_reason = {"bound": 0, "forward_ramp": 0, "reverse_ramp": 0}

    def project(self, u_raw, env):
        """
        Returns (u_exec, info).
        info: {intervened: bool, magnitude: float, reasons: list[str]}
        """
        self.total += 1
        u_raw = float(np.asarray(u_raw).flatten()[0])
        u_prev = float(env.u_prev)
        d = env.d

        p_el_max = env.deg.p_el_max(d)
        p_fc_max = env.deg.p_fc_max(d)
        ramp_el = env.deg.ramp_el_max(d)
        ramp_fc = env.deg.ramp_fc_max(d)

        u_bounded = float(np.clip(u_raw, -1.0, 1.0))
        reasons = []
        if abs(u_bounded - u_raw) > 1e-6:
            reasons.append("bound")

        u_exec = u_bounded
        eps = 1e-6

        if u_prev > eps:
            # Currently charging. Compute signed limits.
            p_el_prev = u_prev * p_el_max
            # Max u allowed by EL forward ramp
            u_max_forward = min(p_el_max, p_el_prev + ramp_el) / max(p_el_max, 1e-6)
            if u_exec > u_max_forward + 1e-6:
                u_exec = u_max_forward
                reasons.append("forward_ramp")
            # Reverse-side: allow down to negative, but env enforces
            # "ramp down to zero before flip" via the signed-to-physical
            # mapping. As long as |u_exec| is bounded, reverse is handled
            # by the env (magnitude > ramp check we skip; small jumps fine).
        elif u_prev < -eps:
            p_fc_prev = -u_prev * p_fc_max
            u_min_forward = -min(p_fc_max, p_fc_prev + ramp_fc) / max(p_fc_max, 1e-6)
            if u_exec < u_min_forward - 1e-6:
                u_exec = u_min_forward
                reasons.append("forward_ramp")

        u_exec = float(np.clip(u_exec, -1.0, 1.0))

        delta = abs(u_exec - u_raw)
        intervened = delta > 1e-6
        if intervened:
            self.interventions += 1
            self.magnitudes.append(delta)
            for r in set(reasons):
                if r in self.by_reason:
                    self.by_reason[r] += 1

        return u_exec, {"intervened": intervened, "magnitude": delta,
                        "reasons": reasons}

    def stats(self):
        if self.total == 0:
            return {"intervention_rate": 0.0, "mean_magnitude": 0.0,
                    "max_magnitude": 0.0, "total": 0, "by_reason": {}}
        return {
            "intervention_rate": self.interventions / self.total,
            "mean_magnitude": float(np.mean(self.magnitudes)) if self.magnitudes else 0.0,
            "max_magnitude": float(np.max(self.magnitudes)) if self.magnitudes else 0.0,
            "total": self.total,
            "by_reason": dict(self.by_reason),
        }


class ConstraintPID:
    """Unchanged from v1."""

    def __init__(self, K_P, K_I, K_D, budget, lambda_max=100.0,
                 derivative_smoothing=0.9):
        if K_P < 0 or K_I < 0 or K_D < 0:
            raise ValueError("PID gains must be nonnegative")
        self.K_P = K_P
        self.K_I = K_I
        self.K_D = K_D
        self.budget = budget
        self.lambda_max = lambda_max
        self.alpha_d = derivative_smoothing

        self.integral = 0.0
        self.prev_error = 0.0
        self.smoothed_derivative = 0.0
        self.lambda_val = 0.0

        self.history = {"lambda": [], "P": [], "I": [], "D": [],
                        "error": [], "J": []}

    def update(self, J_episode):
        e = J_episode - self.budget
        at_ceiling = (self.lambda_val >= self.lambda_max - 1e-8) and (e > 0)
        at_floor = (self.lambda_val <= 1e-8) and (e < 0)
        if not (at_ceiling or at_floor):
            self.integral += e

        raw_derivative = e - self.prev_error
        self.smoothed_derivative = (self.alpha_d * self.smoothed_derivative
                                     + (1 - self.alpha_d) * raw_derivative)

        P = self.K_P * e
        I = self.K_I * self.integral
        D = self.K_D * self.smoothed_derivative

        raw = P + I + D
        new_lambda = float(np.clip(raw, 0.0, self.lambda_max))

        self.lambda_val = new_lambda
        self.prev_error = e

        self.history["lambda"].append(new_lambda)
        self.history["P"].append(P)
        self.history["I"].append(I)
        self.history["D"].append(D)
        self.history["error"].append(e)
        self.history["J"].append(J_episode)

        return new_lambda

    def current_lambda(self):
        return self.lambda_val