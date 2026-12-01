"""Degradation model: efficiency and power-limit coupling as functions of d in [0,1]."""


class DegradationModel:
    """Single-scalar degradation state d, monotone non-decreasing, driven by EL/FC utilization."""

    def __init__(self, cfg):
        dc = cfg["degradation"]
        self.alpha_el = dc["alpha_el_per_full_power_hour"]
        self.alpha_fc = dc["alpha_fc_per_full_power_hour"]
        self.d_max = dc["d_max"]

        ec = cfg["electrolyzer"]
        fc = cfg["fuel_cell"]
        self.p_el_max_0 = ec["p_el_max_0_kw"]
        self.p_fc_max_0 = fc["p_fc_max_0_kw"]
        self.eta_el_0 = ec["eta_el_0"]
        self.eta_fc_0 = fc["eta_fc_0"]
        self.k_el_eff = ec["k_el_eff"]
        self.k_fc_eff = fc["k_fc_eff"]
        self.gamma_el_power = ec["gamma_el_power"]
        self.gamma_fc_power = fc["gamma_fc_power"]
        self.rho_el_ramp = ec["rho_el_ramp"]
        self.rho_fc_ramp = fc["rho_fc_ramp"]
        self.ramp_el_0 = ec["ramp_max_0_kw_per_h"]
        self.ramp_fc_0 = fc["ramp_max_0_kw_per_h"]

    def step(self, d, p_el_kw, p_fc_kw, dt_hours):
        util_el = p_el_kw / max(self.p_el_max_0, 1e-6)
        util_fc = p_fc_kw / max(self.p_fc_max_0, 1e-6)
        d_new = d + (self.alpha_el * util_el + self.alpha_fc * util_fc) * dt_hours
        return float(min(d_new, self.d_max))

    def eta_el(self, d):
        return self.eta_el_0 * (1.0 - self.k_el_eff * d)

    def eta_fc(self, d):
        return self.eta_fc_0 * (1.0 - self.k_fc_eff * d)

    def round_trip_efficiency(self, d):
        """Electricity-to-hydrogen-to-electricity efficiency on the LHV basis."""
        return self.eta_el(d) * self.eta_fc(d)

    def p_el_max(self, d):
        return self.p_el_max_0 * (1.0 - self.gamma_el_power * d)

    def p_fc_max(self, d):
        return self.p_fc_max_0 * (1.0 - self.gamma_fc_power * d)

    def ramp_el_max(self, d):
        return self.ramp_el_0 * (1.0 - self.rho_el_ramp * d)

    def ramp_fc_max(self, d):
        return self.ramp_fc_0 * (1.0 - self.rho_fc_ramp * d)
