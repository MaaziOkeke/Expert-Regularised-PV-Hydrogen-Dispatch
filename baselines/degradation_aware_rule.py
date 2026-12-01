"""Forecast-free degradation-aware rule family for the frozen v2 R3 frontier."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DegradationAwareRuleConfig:
    charge_soc_threshold: float
    discharge_soc_threshold: float
    reserve_floor: float
    surplus_absorption_threshold_kw: float
    deadband_kw: float
    el_operating_margin: float
    fc_operating_margin: float
    degradation_reserve_slope: float

    def to_dict(self):
        return asdict(self)


class DegradationAwareRuleController:
    """Rule using only contemporaneous variables present in the EA observation.

    It uses SOC, degradation, PV, load, and previous signed action/device power.
    It has no clock schedule, forecast, scenario identifier, or seed parameter.
    """

    def __init__(self, config: DegradationAwareRuleConfig):
        self.config = config

    def act(self, obs, env):
        cfg = self.config
        soc = float(obs[0])
        d = float(obs[1])
        surplus = float(obs[5]) * float(env.pv_cap)
        previous_action = float(obs[9])

        p_el_max = float(env.deg.p_el_max(d))
        p_fc_max = float(env.deg.p_fc_max(d))
        eta_el = float(env.deg.eta_el(d))
        eta_fc = float(env.deg.eta_fc(d))
        reserve = min(
            env.soc_max,
            cfg.reserve_floor + cfg.degradation_reserve_slope * d)

        charge_trigger = max(
            cfg.deadband_kw, cfg.surplus_absorption_threshold_kw)
        if surplus > charge_trigger and soc < cfg.charge_soc_threshold:
            target = min(
                surplus - cfg.deadband_kw,
                cfg.el_operating_margin * p_el_max)
            storage_headroom = max(
                0.0, (cfg.charge_soc_threshold - soc) * env.tank_capacity)
            target = min(target, storage_headroom / max(eta_el * env.dt, 1e-12))
            return max(0.0, target) / max(p_el_max, 1e-12)

        deficit = -surplus
        discharge_enabled = (
            soc > cfg.discharge_soc_threshold
            or (previous_action < -1e-6 and soc > reserve))
        if deficit > cfg.deadband_kw and discharge_enabled and soc > reserve:
            target = min(
                deficit - cfg.deadband_kw,
                cfg.fc_operating_margin * p_fc_max)
            usable_h2 = max(0.0, (soc - reserve) * env.tank_capacity)
            target = min(target, usable_h2 * eta_fc / max(env.dt, 1e-12))
            return -max(0.0, target) / max(p_fc_max, 1e-12)

        return 0.0
