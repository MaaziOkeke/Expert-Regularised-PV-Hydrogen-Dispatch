"""
Safety-stratified memory with KL distillation, task-balanced.

v3 adds two parameters for the causal ablation:
  - capture_mode: "stratified" (default) or "uniform"
  - bc_policy: if provided, distillation targets come from this fixed BC
    policy instead of the evolving policy that captured the state
"""

import numpy as np
import torch


STRATA = ["low_soc", "pre_shed", "cloudy", "binding_limits", "high_shield", "recovery"]
PER_TASK_CAP = 10
UNIFORM_PER_TASK = 60


class SafetyMemory:
    def __init__(self, obs_dim=10, per_task_cap=PER_TASK_CAP,
                 capture_mode="stratified",
                 uniform_per_task=UNIFORM_PER_TASK,
                 bc_policy=None):
        self.obs_dim = obs_dim
        self.cap = per_task_cap
        self.capture_mode = capture_mode
        self.uniform_per_task = uniform_per_task
        self.bc_policy = bc_policy
        # For uniform mode, all states go into one stratum "uniform"
        strata = STRATA if capture_mode == "stratified" else ["uniform"]
        self.data = {s: {"obs": [], "mean": [], "log_std": [], "task": []}
                     for s in strata}
        self.recent_soc_history = []
        self._uniform_count = {}

    def reset_recent(self):
        self.recent_soc_history = []

    def _target_for(self, obs_t, policy_mean, policy_log_std):
        """Return the mean to use as distillation target."""
        if self.bc_policy is None:
            return policy_mean, policy_log_std
        with torch.no_grad():
            bc_mean, bc_std = self.bc_policy(obs_t)
        return bc_mean.numpy()[0], bc_std.numpy()[0]

    def _store(self, stratum, obs, target_mean, target_log_std, task_idx):
        d = self.data[stratum]
        task_count = sum(1 for t in d["task"] if t == task_idx)
        cap = self.cap if self.capture_mode == "stratified" else self.uniform_per_task
        if task_count >= cap:
            return
        d["obs"].append(np.asarray(obs, dtype=np.float32).copy())
        d["mean"].append(np.asarray(target_mean, dtype=np.float32).copy())
        d["log_std"].append(np.asarray(target_log_std, dtype=np.float32).copy())
        d["task"].append(int(task_idx))

    def observe(self, obs, policy_out_mean, policy_out_log_std, info,
                shield_intervened, task_idx=0):
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        target_mean, target_log_std = self._target_for(
            obs_t, policy_out_mean, policy_out_log_std)

        if self.capture_mode == "uniform":
            self._store("uniform", obs, target_mean, target_log_std, task_idx)
            return

        # Stratified mode: replicate original triggers
        soc = float(info["soc"])
        pv = float(info["pv"])
        hour = float(obs[2]) * 24.0
        p_el_cmd = float(info["p_el_cmd"])
        p_fc_cmd = float(info["p_fc_cmd"])

        if 0.20 <= soc <= 0.25:
            self._store("low_soc", obs, target_mean, target_log_std, task_idx)
        if info["p_shed"] > 1e-3:
            self._store("pre_shed", obs, target_mean, target_log_std, task_idx)
        if 8 <= hour <= 16 and 0 < pv < 0.3 * 250.0:
            self._store("cloudy", obs, target_mean, target_log_std, task_idx)
        if p_el_cmd > 0.95 * 250.0 or p_fc_cmd > 0.95 * 100.0:
            self._store("binding_limits", obs, target_mean, target_log_std, task_idx)
        if shield_intervened:
            self._store("high_shield", obs, target_mean, target_log_std, task_idx)
        self.recent_soc_history.append(soc)
        if len(self.recent_soc_history) > 6:
            self.recent_soc_history.pop(0)
        if len(self.recent_soc_history) >= 3:
            prev = self.recent_soc_history[-3]
            curr = self.recent_soc_history[-1]
            if prev < 0.20 and curr >= 0.20 and curr < 0.30:
                self._store("recovery", obs, target_mean, target_log_std, task_idx)

    def total_states(self):
        return sum(len(d["obs"]) for d in self.data.values())

    def stratum_counts(self):
        return {s: len(d["obs"]) for s, d in self.data.items()}

    def stratum_counts_by_task(self):
        counts = {}
        for s, d in self.data.items():
            per_task = {}
            for t in d["task"]:
                per_task[t] = per_task.get(t, 0) + 1
            counts[s] = per_task
        return counts

    def get_tensors(self):
        all_obs, all_mean, all_log_std = [], [], []
        for s in self.data:
            d = self.data[s]
            for o, m, l in zip(d["obs"], d["mean"], d["log_std"]):
                all_obs.append(o)
                all_mean.append(m)
                all_log_std.append(l)
        if len(all_obs) == 0:
            return None, None, None
        return (
            torch.tensor(np.array(all_obs), dtype=torch.float32),
            torch.tensor(np.array(all_mean), dtype=torch.float32),
            torch.tensor(np.array(all_log_std), dtype=torch.float32),
        )


def memory_distillation_loss(policy, mem_obs, mem_mean, mem_log_std,
                              include_std=False):
    if mem_obs is None:
        return torch.tensor(0.0)
    new_mean, new_std = policy(mem_obs)
    loss = ((new_mean - mem_mean) ** 2).mean()
    if include_std:
        new_log_std = torch.log(new_std + 1e-8)
        kl_std = (mem_log_std - new_log_std).mean()
        loss = loss + 0.1 * kl_std
    return loss