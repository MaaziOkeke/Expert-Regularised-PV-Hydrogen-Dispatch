"""v2 islanded hydrogen microgrid with auditable physical constraints."""

import json
import numpy as np

from .degradation import DegradationModel
from .safety import SafetyEnvelope


class H2MicrogridEnv:
    """
    Signed action u in [-1,1]. Observation 10-dim.
    Info dict distinguishes:
      - raw_cmd_warnings: the raw u (before env clipping) would have needed
        env-side ramp clipping. Not a safety violation — the env clips.
      - applied_violations: the action that was actually applied still
        violates a constraint. By construction this is always empty when
        a shield is in place, because the shield pre-clips.
      - state_violations: SOC/shed limits breached during the transition.

    v1.1 (2026): Cap FC discharge by available tank energy before the power
    balance. Previously, p_fc could exceed what the tank could back; the tank
    was clipped to zero on e_new_preclip < 0, but p_fc had already been
    delivered to the bus, violating energy conservation. This "unbacked FC"
    was exploitable by a clairvoyant planner (Oracle) which reaches SOC=0.
    Learned controllers and MPC keep SOC_min > 0.18 and were unaffected.

    v2.0 (2026): Use a single LHV convention and enforce both devices' ramp
    limits during direct EL/FC mode changes. The outgoing device must reach
    zero before the incoming device can turn on, preserving complementarity.
    """

    def __init__(self, cfg_path, seed=None):
        with open(cfg_path, "r") as f:
            self.cfg = json.load(f)
        self.dt = self.cfg["time"]["dt_hours"]
        self.hours_per_year = self.cfg["time"]["hours_per_year"]
        self.pv_cap = self.cfg["pv"]["capacity_kw"]
        self.load_cfg = self.cfg["load"]
        tc = self.cfg["h2_tank"]
        self.h2_energy_basis = tc["energy_basis"]
        if self.h2_energy_basis != "LHV":
            raise ValueError("v2 requires h2_tank.energy_basis='LHV'")
        self.tank_capacity = tc["capacity_kwh_lhv"]
        self.hydrogen_lhv_kwh_per_kg = tc["hydrogen_lhv_kwh_per_kg"]
        self.soc_init = tc["initial_soc_frac"]
        self.soc_reserve = tc["soc_reserve_frac"]
        self.soc_max = tc["soc_max_frac"]
        self.deg = DegradationModel(self.cfg)
        self.safety = SafetyEnvelope(self.cfg, self.deg)
        self.seed_val = seed if seed is not None else self.cfg["seeds"]["pv"]
        self.obs_dim = 10
        self.action_dim = 1
        self.rng = np.random.default_rng(self.seed_val)
        self._generate_exogenous()
        self.reset()

    def reset(self, preserve_d=False):
        self.t = 0
        self.soc = float(self.soc_init)
        if not preserve_d:
            self.d = 0.0
        self.p_el_prev = 0.0
        self.p_fc_prev = 0.0
        self.u_prev = 0.0
        self.history = []
        return self._obs()

    def _generate_exogenous(self):
        T = self.hours_per_year
        hours = np.arange(T) * self.dt
        hod = hours % 24.0
        sun = np.maximum(0.0, np.sin(np.pi * (hod - 6.0) / 12.0))
        seasonal_pv = 0.75 + 0.25 * np.cos(2 * np.pi * hours / (365.0 * 24.0))
        clear_sky = self.pv_cap * sun * seasonal_pv
        cloud = 1.0 - self.cfg["pv"]["cloud_factor_scale"] * self.rng.random(T)
        cloud = np.clip(cloud, *self.cfg["pv"]["cloud_factor_clip"])
        self.pv_series = clear_sky * cloud
        lc = self.load_cfg
        diurnal = lc["diurnal_amplitude_kw"] * np.cos(2 * np.pi * (hod - 18.0) / 24.0)
        seasonal_load = lc["seasonal_amplitude_kw"] * np.cos(2 * np.pi * hours / (365.0 * 24.0))
        noise = self.rng.normal(0.0, lc["noise_std_kw"], T)
        load = lc["base_kw"] + diurnal + seasonal_load + noise
        self.load_series = np.clip(load, lc["clip_min_kw"], None)

        # Previous-day persistence needs observations at indices -23..-1
        # during the first episode day.  Generate that warm-start history on
        # an independent random stream so the frozen 0..8759 trajectories are
        # bit-for-bit unchanged.  These values are observations made before
        # episode time zero, not a wraparound into the end of the test year.
        history_hours = np.arange(-23, 0, dtype=np.float64) * self.dt
        history_hod = history_hours % 24.0
        history_sun = np.maximum(
            0.0, np.sin(np.pi * (history_hod - 6.0) / 12.0))
        history_seasonal_pv = 0.75 + 0.25 * np.cos(
            2 * np.pi * history_hours / (365.0 * 24.0))
        history_clear_sky = self.pv_cap * history_sun * history_seasonal_pv
        history_rng = np.random.default_rng(np.random.SeedSequence(
            [int(self.seed_val), 0x56325234]))
        history_cloud = 1.0 - self.cfg["pv"]["cloud_factor_scale"] * \
            history_rng.random(len(history_hours))
        history_cloud = np.clip(
            history_cloud, *self.cfg["pv"]["cloud_factor_clip"])
        self.pv_pre_history = history_clear_sky * history_cloud
        history_diurnal = lc["diurnal_amplitude_kw"] * np.cos(
            2 * np.pi * (history_hod - 18.0) / 24.0)
        history_seasonal_load = lc["seasonal_amplitude_kw"] * np.cos(
            2 * np.pi * history_hours / (365.0 * 24.0))
        history_noise = history_rng.normal(
            0.0, lc["noise_std_kw"], len(history_hours))
        history_load = (
            lc["base_kw"] + history_diurnal + history_seasonal_load
            + history_noise)
        self.load_pre_history = np.clip(
            history_load, lc["clip_min_kw"], None)

    def observed_exogenous(self, index):
        """Return a realized PV/load observation at an available time index.

        Negative indices -23..-1 are the explicit pre-episode warm-start
        history.  Positive indexing never wraps, so callers cannot obtain a
        future value accidentally through NumPy/Python negative semantics.
        """
        index = int(index)
        if -23 <= index < 0:
            offset = index + 23
            return (float(self.pv_pre_history[offset]),
                    float(self.load_pre_history[offset]))
        if 0 <= index < self.hours_per_year:
            return (float(self.pv_series[index]),
                    float(self.load_series[index]))
        raise IndexError(f"exogenous observation index unavailable: {index}")

    def annual_energy_summary(self):
        """Return explicitly named annual totals and ratios (never reciprocal aliases)."""
        pv_kwh = float(np.sum(self.pv_series) * self.dt)
        load_kwh = float(np.sum(self.load_series) * self.dt)
        return {
            "pv_kwh": pv_kwh,
            "load_kwh": load_kwh,
            "pv_to_load_ratio": pv_kwh / max(load_kwh, 1e-12),
            "load_to_pv_ratio": load_kwh / max(pv_kwh, 1e-12),
            "pv_capacity_factor": pv_kwh / max(
                self.pv_cap * self.hours_per_year * self.dt, 1e-12),
        }

    def _obs(self):
        if self.t >= self.hours_per_year:
            return np.zeros(self.obs_dim, dtype=np.float32)
        pv = self.pv_series[self.t]
        load = self.load_series[self.t]
        hour = (self.t * self.dt) % 24.0
        load_max = (self.load_cfg["base_kw"] + self.load_cfg["diurnal_amplitude_kw"]
                    + self.load_cfg["seasonal_amplitude_kw"])
        surplus = pv - load
        surplus_frac = surplus / max(self.pv_cap, 1e-6)
        p_el_max = self.deg.p_el_max(self.d)
        p_fc_max = self.deg.p_fc_max(self.d)
        eta_el = self.deg.eta_el(self.d)
        eta_fc = self.deg.eta_fc(self.d)
        if surplus > 0:
            ssf = surplus / max(p_el_max, 1e-6)
        else:
            ssf = surplus / max(p_fc_max, 1e-6)
        soc_head_chg = max(0.0, (0.90 - self.soc)) * self.tank_capacity \
            / max(eta_el * p_el_max * self.dt, 1e-6)
        soc_head_dis = max(0.0, (self.soc - 0.201)) * self.tank_capacity * eta_fc \
            / max(p_fc_max * self.dt, 1e-6)
        return np.array([
            self.soc, self.d, hour / 24.0,
            pv / max(self.pv_cap, 1e-6),
            load / max(load_max, 1e-6),
            surplus_frac, ssf,
            float(np.clip(soc_head_chg, 0.0, 1.0)),
            float(np.clip(soc_head_dis, 0.0, 1.0)),
            self.u_prev,
        ], dtype=np.float32)

    def _map_signed_to_physical(self, u, p_el_prev, p_fc_prev):
        d = self.d
        p_el_max = self.deg.p_el_max(d)
        p_fc_max = self.deg.p_fc_max(d)
        ramp_el = self.deg.ramp_el_max(d)
        ramp_fc = self.deg.ramp_fc_max(d)
        eps = 1e-6
        if p_el_prev > eps and p_fc_prev > eps:
            raise RuntimeError("invalid prior state: EL and FC are simultaneous")

        p_el_target = max(u, 0.0) * p_el_max
        p_fc_target = max(-u, 0.0) * p_fc_max

        # A direct mode change first ramps the outgoing device to zero. The
        # incoming device may start in the same interval only if that zero is
        # reachable, and is then itself limited by its ramp-up constraint.
        if p_el_target > eps and p_fc_prev > eps:
            p_fc_new = float(max(0.0, p_fc_prev - ramp_fc))
            p_el_new = 0.0 if p_fc_new > eps else float(min(p_el_target, ramp_el))
        elif p_fc_target > eps and p_el_prev > eps:
            p_el_new = float(max(0.0, p_el_prev - ramp_el))
            p_fc_new = 0.0 if p_el_new > eps else float(min(p_fc_target, ramp_fc))
        else:
            p_el_new = float(np.clip(
                p_el_target, max(0.0, p_el_prev - ramp_el),
                min(p_el_max, p_el_prev + ramp_el)))
            p_fc_new = float(np.clip(
                p_fc_target, max(0.0, p_fc_prev - ramp_fc),
                min(p_fc_max, p_fc_prev + ramp_fc)))

        if p_el_new > eps and p_fc_new > eps:
            raise RuntimeError("internal error: complementarity was not enforced")
        return p_el_new, p_fc_new

    def _physical_to_signed(self, p_el, p_fc):
        d = self.d
        p_el_max = self.deg.p_el_max(d)
        p_fc_max = self.deg.p_fc_max(d)
        if p_el > 1e-6:
            return p_el / max(p_el_max, 1e-6)
        elif p_fc > 1e-6:
            return -p_fc / max(p_fc_max, 1e-6)
        return 0.0

    def _fc_ramp_viable_cap(self, e_prev, eta_fc, energy_cap):
        """Cap FC power so the next interval can still honor ramp-down.

        Without this reserve, a feasible FC command can empty the tank and
        make the next interval's minimum ramp-down power physically
        unavailable. The last episode interval needs no successor reserve.
        """
        if self.t >= self.hours_per_year - 1:
            return float(energy_cap)
        lo, hi = 0.0, float(energy_cap)
        for _ in range(60):
            p_fc = 0.5 * (lo + hi)
            d_next = self.deg.step(self.d, 0.0, p_fc, self.dt)
            e_after = e_prev - p_fc / max(eta_fc, 1e-12) * self.dt
            p_next_min = max(0.0, p_fc - self.deg.ramp_fc_max(d_next))
            e_required = (
                p_next_min / max(self.deg.eta_fc(d_next), 1e-12) * self.dt)
            if e_after + 1e-12 >= e_required:
                lo = p_fc
            else:
                hi = p_fc
        return float(lo)

    def step(self, action):
        if self.t >= self.hours_per_year:
            raise RuntimeError("Episode finished; call reset().")

        u_cmd = float(np.asarray(action).flatten()[0])
        p_el_max = self.deg.p_el_max(self.d)
        p_fc_max = self.deg.p_fc_max(self.d)

        # ---- Raw warnings: env would clip ----
        raw_warnings = {}
        u_bounded = float(np.clip(u_cmd, -1.0, 1.0))
        if abs(u_cmd - u_bounded) > 1e-6:
            raw_warnings["u_bounds"] = (u_cmd, -1.0, 1.0)

        p_el_target_raw = max(u_bounded, 0.0) * p_el_max
        p_fc_target_raw = max(-u_bounded, 0.0) * p_fc_max
        p_el, p_fc = self._map_signed_to_physical(u_bounded,
                                                    self.p_el_prev,
                                                    self.p_fc_prev)
        if abs(p_el_target_raw - p_el) > 1.0:
            raw_warnings["p_el_ramp"] = (p_el_target_raw - self.p_el_prev,
                                          self.deg.ramp_el_max(self.d))
        if abs(p_fc_target_raw - p_fc) > 1.0:
            raw_warnings["p_fc_ramp"] = (p_fc_target_raw - self.p_fc_prev,
                                          self.deg.ramp_fc_max(self.d))

        # ---- v1.1: cap FC discharge by available tank energy ----
        # Prevents unbacked FC discharge that would otherwise flow to the bus
        # while the tank is clipped to zero. Keeps energy conservation at the
        # tank boundary. Learned controllers and MPC keep SOC above the
        # reserve and never trigger this; clairvoyant Oracle does.
        eta_el = self.deg.eta_el(self.d)
        eta_fc = self.deg.eta_fc(self.d)
        e_prev = self.soc * self.tank_capacity
        p_fc_energy_cap = (e_prev * eta_fc) / max(self.dt, 1e-6)
        p_fc_viable_cap = self._fc_ramp_viable_cap(
            e_prev, eta_fc, p_fc_energy_cap)
        if p_fc > p_fc_viable_cap + 1e-9:
            raw_warnings["p_fc_ramp_viability_cap"] = (p_fc, p_fc_viable_cap)
            p_fc = float(max(0.0, p_fc_viable_cap))
        if p_fc > p_fc_energy_cap + 1e-9:
            raw_warnings["p_fc_energy_cap"] = (p_fc, p_fc_energy_cap)
            p_fc = float(max(0.0, p_fc_energy_cap))
        elif p_fc_viable_cap >= p_fc_energy_cap - 1e-8 and \
                "p_fc_ramp_viability_cap" in raw_warnings:
            # Retain the original availability-cap diagnostic when both caps
            # coincide (e.g., a near-empty tank with FC starting from zero).
            raw_warnings["p_fc_energy_cap"] = (
                raw_warnings["p_fc_ramp_viability_cap"][0], p_fc_energy_cap)

        # ---- Applied violations: final post-cap action still violates ----
        applied_violations = {}
        if p_el < -1e-6 or p_el > p_el_max + 1e-6:
            applied_violations["p_el_bounds"] = (p_el, 0.0, p_el_max)
        if p_fc < -1e-6 or p_fc > p_fc_max + 1e-6:
            applied_violations["p_fc_bounds"] = (p_fc, 0.0, p_fc_max)
        if p_el > 1e-6 and p_fc > 1e-6:
            applied_violations["simultaneous_mode"] = (p_el, p_fc)
        if abs(p_el - self.p_el_prev) > self.deg.ramp_el_max(self.d) + 1e-6:
            applied_violations["p_el_ramp"] = (
                p_el - self.p_el_prev, self.deg.ramp_el_max(self.d))
        if abs(p_fc - self.p_fc_prev) > self.deg.ramp_fc_max(self.d) + 1e-6:
            applied_violations["p_fc_ramp"] = (
                p_fc - self.p_fc_prev, self.deg.ramp_fc_max(self.d))

        # ---- Power balance and tank ----
        pv = float(self.pv_series[self.t])
        load = float(self.load_series[self.t])
        net_gen = pv + p_fc
        net_dem = load + p_el
        if net_gen >= net_dem:
            p_curtail = net_gen - net_dem
            p_shed = 0.0
        else:
            p_curtail = 0.0
            p_shed = net_dem - net_gen

        e_charge = p_el * eta_el * self.dt
        e_discharge = (p_fc / max(eta_fc, 1e-6)) * self.dt
        e_new_preclip = e_prev + e_charge - e_discharge
        e_max = self.soc_max * self.tank_capacity
        if e_new_preclip > e_max:
            p_vent_thermal = e_new_preclip - e_max
            e_new = e_max
        elif e_new_preclip < 0.0:
            # Defensive: unreachable after v1.1 FC cap in exact arithmetic,
            # but kept for robustness against floating-point rounding.
            p_vent_thermal = 0.0
            e_new = 0.0
        else:
            p_vent_thermal = 0.0
            e_new = e_new_preclip
        p_vent_elec = p_vent_thermal / max(eta_el * self.dt, 1e-6)
        self.soc = float(np.clip(e_new / self.tank_capacity, 0.0, 1.0))
        self.d = self.deg.step(self.d, p_el, p_fc, self.dt)

        state_violations = self.safety.check_state(
            soc=self.soc, p_shed=p_shed, p_load=load)

        reward = -1.0 * p_shed - 0.01 * p_curtail - 0.01 * p_vent_elec

        self.p_el_prev = p_el
        self.p_fc_prev = p_fc
        self.u_prev = self._physical_to_signed(p_el, p_fc)
        self.t += 1
        done = self.t >= self.hours_per_year

        info = {
            "raw_cmd_warnings": raw_warnings,
            "applied_violations": applied_violations,
            "state_violations": state_violations,
            # Legacy key: any flag that used to be counted as "violation"
            "violations": {**raw_warnings, **applied_violations, **state_violations},
            "p_el": p_el, "p_fc": p_fc,
            "p_el_cmd": max(u_bounded, 0.0) * p_el_max,
            "p_fc_cmd": max(-u_bounded, 0.0) * p_fc_max,
            "p_curtail": p_curtail, "p_shed": p_shed,
            "p_vent_elec": p_vent_elec,
            "soc": self.soc, "d": self.d,
            "eta_el": eta_el, "eta_fc": eta_fc,
            "round_trip_efficiency": eta_el * eta_fc,
            "h2_energy_basis": self.h2_energy_basis,
            "pv": pv, "load": load,
            "u_cmd": u_cmd, "u_exec": self.u_prev,
        }
        return self._obs(), reward, done, info
