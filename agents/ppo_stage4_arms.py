"""
Stage 4 arms: EWC and safety-memory distillation on top of PI-Lagrangian.

Stage L1 changes: _ppo_update uses new compute_gae/compute_cost_return
signatures (v_next bootstrap, episode_end reset).
"""

import os
import numpy as np
import torch
import torch.nn.functional as F

from agents.ppo_q1_arms import (
    PPOLagrangianIntegral, PPOLagrangianPID,
    compute_gae, compute_cost_return,
    CLIP_RATIO, BATCH_SIZE, N_EPOCHS, MAX_GRAD_NORM, TARGET_KL,
    LOG_RATIO_CLIP, EPISODE_LEN, ACCUM_EPISODES,
)
from agents.safety_memory import memory_distillation_loss, SafetyMemory
from agents.cl_methods import compute_fisher_diag, ewc_penalty


STAGE4_ARMS = [
    "NaivePPO", "PPOShield", "PPOLagInt", "PPOLagPI", "PPOCostOnly",
    "ResidualBCStatic", "PIWithMemory", "PIWithBCAnchor",
    "PIWithUniformMemory",
]


_BC_CACHE = None


def _load_bc_policy():
    global _BC_CACHE
    if _BC_CACHE is not None:
        return _BC_CACHE
    from agents.policy import GaussianPolicy
    path = os.path.join(os.path.dirname(__file__), "..", "results", "bc",
                        "bc_policy_seed0.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"BC policy not found: {path}")
    policy = GaussianPolicy(obs_dim=10, action_dim=1, hidden=128,
                             init_log_std=-2.5, residual=True, residual_scale=0.1)
    policy.load_state_dict(torch.load(path, weights_only=False))
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    _BC_CACHE = policy
    return policy


class _Stage4Base:
    use_ewc = False
    use_memory = False
    ewc_beta = 10.0
    memory_beta = 1.0
    ewc_gamma = 0.9

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fisher = None
        self.prior_params = None
        self.memory = SafetyMemory(obs_dim=10) if self.use_memory else None
        self._current_task_idx = 0

    def _on_step_capture(self, obs, obs_t, info, shield_info):
        if not self.use_memory or self.memory is None:
            return
        with torch.no_grad():
            mean, _ = self.policy(obs_t)
        self.memory.observe(
            obs,
            mean.numpy()[0],
            self.policy.log_std.detach().numpy(),
            info,
            bool(shield_info.get("intervened", False)),
            task_idx=self._current_task_idx,
        )

    def set_task_idx(self, task_idx):
        self._current_task_idx = task_idx

    def snapshot_task_boundary(self, env, seed=0, n_fisher_states=200,
                               task_range=(0, 2190)):
        if not self.use_ewc:
            return
        torch.manual_seed(seed + 9000)
        obs_list = []
        saved_t = env.t
        lo, hi = task_range
        for _ in range(n_fisher_states):
            env.t = int(torch.randint(lo, hi, (1,)).item())
            obs_list.append(env._obs())
        env.t = saved_t
        obs_t = torch.tensor(np.array(obs_list), dtype=torch.float32)
        fisher_new = compute_fisher_diag(self.policy, obs_t,
                                           n_samples=n_fisher_states)
        self.fisher = fisher_new
        self.prior_params = {n: p.detach().clone()
                             for n, p in self.policy.named_parameters()}
        if self.memory is not None:
            self.memory.reset_recent()

    def _policy_extra_loss(self):
        extra = torch.tensor(0.0)
        ewc_val = 0.0
        mem_val = 0.0
        if self.use_ewc and self.fisher is not None and self.prior_params is not None:
            ewc = ewc_penalty(self.policy, self.fisher, self.prior_params)
            ewc_val = float(ewc.item())
            extra = extra + self.ewc_beta * ewc
        if self.use_memory and self.memory is not None:
            obs_m, mean_m, log_std_m = self.memory.get_tensors()
            if obs_m is not None:
                mem_loss = memory_distillation_loss(
                    self.policy, obs_m, mean_m, log_std_m, include_std=False)
                mem_val = float(mem_loss.item())
                extra = extra + self.memory_beta * mem_loss
        self._last_ewc_penalty = ewc_val
        self._last_memory_loss = mem_val
        return extra

    def snapshot_diagnostics(self):
        diag = super().snapshot_diagnostics()
        if self.memory is not None:
            diag["memory_total"] = int(self.memory.total_states())
            diag["memory_by_stratum"] = self.memory.stratum_counts()
            if hasattr(self.memory, "stratum_counts_by_task"):
                diag["memory_by_task"] = self.memory.stratum_counts_by_task()
            else:
                diag["memory_by_task"] = {}
        return diag

    def _ppo_update(self, buf):
        obs = buf["obs"]
        actions_raw = buf["actions_raw"]
        old_lp = buf["log_probs"]
        rewards = buf["rewards"]
        vR = buf["vR"]
        vR_next = buf["vR_next"]
        vS = buf["vS"]
        vSH = buf["vSH"]
        episode_end = buf["episode_end"]
        c_soc = buf["c_soc"]
        c_shed = buf["c_shed"]

        adv_R, ret_R = compute_gae(rewards, vR, vR_next, episode_end,
                                  terminated=buf["terminated"])
        adv_R_raw = torch.tensor(adv_R, dtype=torch.float32)
        self._last_adv_R_std = (float(adv_R_raw.std().item())
                                 if len(adv_R_raw) > 1 else 0.0)
        adv_R_t = (adv_R_raw - adv_R_raw.mean()) / (adv_R_raw.std() + 1e-8)
        ret_R_t = torch.tensor(ret_R, dtype=torch.float32)

        lam_soc = self.pid_soc.current_lambda() if self.pid_soc is not None else 0.0
        lam_shed = self.pid_shed.current_lambda() if self.pid_shed is not None else 0.0

        adv_combined = adv_R_t.clone()
        if self.use_soc_lagrangian and lam_soc > 0:
            cost_ret_soc = torch.tensor(compute_cost_return(c_soc, episode_end,
                v_next=buf["vS_next"], terminated=buf["terminated"]),
                                          dtype=torch.float32)
            adv_soc = cost_ret_soc - vS
            if adv_soc.std() > 1e-8:
                adv_soc = (adv_soc - adv_soc.mean()) / (adv_soc.std() + 1e-8)
                adv_combined = adv_combined - lam_soc * adv_soc
        if self.use_shed_lagrangian and lam_shed > 0:
            cost_ret_shed = torch.tensor(compute_cost_return(c_shed, episode_end,
                v_next=buf["vSH_next"], terminated=buf["terminated"]),
                                           dtype=torch.float32)
            adv_shed = cost_ret_shed - vSH
            if adv_shed.std() > 1e-8:
                adv_shed = (adv_shed - adv_shed.mean()) / (adv_shed.std() + 1e-8)
                adv_combined = adv_combined - lam_shed * adv_shed

        normalizer = 1.0 + lam_soc + lam_shed
        adv_combined = adv_combined / normalizer

        T = len(obs)
        total_kl = 0.0
        n_updates = 0

        for _ in range(N_EPOCHS):
            idx = torch.randperm(T).numpy()
            for i in range(0, T, BATCH_SIZE):
                b = idx[i:i + BATCH_SIZE]
                if len(b) < 2:
                    continue
                obs_b = obs[b]
                actions_b = actions_raw[b]
                old_lp_b = old_lp[b]
                adv_b = adv_combined[b]
                ret_b = ret_R_t[b]

                new_lp, _ = self.policy.evaluate(obs_b, actions_b)
                log_ratio = torch.clamp(new_lp - old_lp_b,
                                        -LOG_RATIO_CLIP, LOG_RATIO_CLIP)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - CLIP_RATIO, 1 + CLIP_RATIO) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()
                extra_loss = self._policy_extra_loss()
                total_loss = policy_loss + extra_loss

                self.policy_opt.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    MAX_GRAD_NORM)
                self.policy_opt.step()

                vR_pred = self.reward_critic(obs_b)
                value_loss = F.smooth_l1_loss(vR_pred, ret_b)
                self.value_opt.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.reward_critic.parameters(),
                                               MAX_GRAD_NORM)
                self.value_opt.step()

                with torch.no_grad():
                    new_lp_now, _ = self.policy.evaluate(obs_b, actions_b)
                    kl = (old_lp_b - new_lp_now).mean().item()
                total_kl += abs(kl)
                n_updates += 1
                if total_kl / n_updates > TARGET_KL * 2:
                    break
            if total_kl / max(n_updates, 1) > TARGET_KL * 2:
                break

        self.update_count += 1
        ep_J_soc = float(c_soc.sum())
        ep_J_shed = float(c_shed.sum()) / max(len(c_shed), 1)
        if self.pid_soc is not None and self.use_soc_lagrangian:
            self.pid_soc.update(ep_J_soc)
        if self.pid_shed is not None and self.use_shed_lagrangian:
            self.pid_shed.update(ep_J_shed)


class PIWithBCAnchor(_Stage4Base, PPOLagrangianPID):
    arm_name = "PIWithBCAnchor"
    use_memory = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bc = _load_bc_policy()
        self.memory = SafetyMemory(obs_dim=10, capture_mode="stratified",
                                    bc_policy=bc)


class PIWithMemory(_Stage4Base, PPOLagrangianPID):
    arm_name = "PIWithMemory"
    use_memory = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class PIWithUniformMemory(_Stage4Base, PPOLagrangianPID):
    arm_name = "PIWithUniformMemory"
    use_memory = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.memory = SafetyMemory(obs_dim=10, capture_mode="uniform",
                                    uniform_per_task=60)


def build_stage4_arm(arm_name, seed=0):
    from agents.ppo_q1_arms import build_arm
    if arm_name in {"ResidualBCStatic", "NaivePPO", "PPOShield",
                    "PPOLagInt", "PPOLagPI", "PPOCostOnly"}:
        return build_arm(arm_name, seed=seed)
    if arm_name == "PIWithMemory":
        return PIWithMemory(seed=seed)
    if arm_name == "PIWithBCAnchor":
        return PIWithBCAnchor(seed=seed)
    if arm_name == "PIWithUniformMemory":
        return PIWithUniformMemory(seed=seed)
    raise ValueError(f"Unknown Stage 4 arm: {arm_name}")
