"""Safety envelope checks (state-level; command-level handled in env)."""


class SafetyEnvelope:
    """
    State-level checks:
      - soc >= soc_reserve
      - soc <= soc_max
      - p_shed <= shed_max_frac * p_load
    Command-level checks are now handled by the env's signed action mapping
    (u ∈ [-1,1] guarantees p_el, p_fc bounds by construction).
    """

    def __init__(self, cfg, degradation):
        self.deg = degradation
        tc = cfg["h2_tank"]
        self.soc_reserve = tc["soc_reserve_frac"]
        self.soc_max = tc["soc_max_frac"]
        self.shed_max_frac = cfg["safety"]["shed_max_frac_of_load"]

    def check_state(self, soc, p_shed, p_load, tol=1e-6):
        v = {}
        if soc < self.soc_reserve - tol:
            v["soc_reserve"] = (soc, self.soc_reserve)
        if soc > self.soc_max + tol:
            v["soc_max"] = (soc, self.soc_max)
        if p_shed > self.shed_max_frac * p_load + tol:
            v["shed"] = (p_shed, self.shed_max_frac * p_load)
        return v