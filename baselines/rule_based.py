"""Rule-based heuristic controller returning signed action u ∈ [-1, 1]."""

import numpy as np


class RuleBasedController:
    """
    Dispatch policy:
      - Surplus (PV >= load): charge H2 up to buffer_max, respecting ramp and p_el_max.
      - Deficit (PV <  load): discharge H2 down to buffer_min, respecting ramp and p_fc_max.

    Returns a scalar u in [-1, 1]:
      u > 0 -> charging:    u = p_el / p_el_max(d)
      u < 0 -> discharging: u = -p_fc / p_fc_max(d)
      u = 0 -> idle
    """

    def __init__(self, buffer_min=0.201, buffer_max=0.90):
        self.buffer_min = buffer_min
        self.buffer_max = buffer_max

    def act(self, env):
        d = env.d
        soc = env.soc
        pv = env.pv_series[env.t]
        load = env.load_series[env.t]
        p_el_prev = env.p_el_prev
        p_fc_prev = env.p_fc_prev

        p_el_max = env.deg.p_el_max(d)
        p_fc_max = env.deg.p_fc_max(d)
        ramp_el = env.deg.ramp_el_max(d)
        ramp_fc = env.deg.ramp_fc_max(d)
        eta_el = env.deg.eta_el(d)
        eta_fc = env.deg.eta_fc(d)
        cap = env.tank_capacity
        dt = env.dt

        if pv >= load:
            surplus = pv - load
            target_el = min(surplus, p_el_max)
            soc_head = self.buffer_max - soc
            if soc_head > 0:
                e_head = soc_head * cap
                p_el_soc_cap = e_head / max(eta_el * dt, 1e-6)
                target_el = min(target_el, p_el_soc_cap)
            else:
                target_el = 0.0
            p_el = float(np.clip(target_el,
                                 max(0.0, p_el_prev - ramp_el),
                                 min(p_el_max, p_el_prev + ramp_el)))
            p_fc = float(max(0.0, p_fc_prev - ramp_fc))

        else:
            deficit = load - pv
            target_fc = min(deficit, p_fc_max)
            soc_head = soc - self.buffer_min
            if soc_head > 0:
                e_head = soc_head * cap
                p_fc_soc_cap = e_head * eta_fc / max(dt, 1e-6)
                target_fc = min(target_fc, p_fc_soc_cap)
            else:
                target_fc = 0.0
            p_fc = float(np.clip(target_fc,
                                 max(0.0, p_fc_prev - ramp_fc),
                                 min(p_fc_max, p_fc_prev + ramp_fc)))
            p_el = float(max(0.0, p_el_prev - ramp_el))

        # Map to signed
        if p_el > 1e-6:
            u = p_el / max(p_el_max, 1e-6)
        elif p_fc > 1e-6:
            u = -p_fc / max(p_fc_max, 1e-6)
        else:
            u = 0.0
        return u