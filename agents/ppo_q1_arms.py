"""
Six Q1 arms sharing one PPO update loop.

Stage L1f changes (on top of L1e):
  - train_task accepts soc_floor_hard parameter
  - Hard floor: when SOC < soc_floor_hard, discharge is blocked entirely
    (u_exec = max(u_exec, 0.0)). Guarantees SOC_min >= soc_floor_hard.
  - Applied in both train and eval (deployment safety interlock).

Stage L1e (preserved):
  - soc_reserve_shield: rate-scaled discharge shield for SOC < reserve
  - curtail_coef parameter for reward rescaling (default 0.01, unchanged)

Stage L1d (preserved):
  - soc_low_prob, soc_reserve, soc_shaping_coef

Stage L1b (preserved):
  - GAMMA = 0.995, truncation bootstrap, episode-boundary GAE reset.
  - set_critic_dir() override.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from agents.policy import GaussianPolicy
from agents.ppo_critics import RewardCritic, SOCCritic, ShedCritic
from agents.safety_layers import CommandShield, ConstraintPID


GAMMA = 0.995
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2
N_EPOCHS = 4
BATCH_SIZE = 32
ACTOR_LR = 1e-4
CRITIC_LR = 3e-4
MAX_GRAD_NORM = 1.0
TARGET_KL = 0.015
LOG_RATIO_CLIP = 10.0
EPISODE_LEN = 24
ACCUM_EPISODES = 4

SOC_LOW_SOC_LO = 0.20
SOC_LOW_SOC_HI = 0.40
SOC_RESERVE_DEFAULT = 0.35
SOC_SHAPING_COEF_DEFAULT = 2.0
SOC_RESERVE_SHIELD_DEFAULT = 0.0
SOC_FLOOR_HARD_DEFAULT = 0.0
CURTAIL_COEF_DEFAULT = 0.01

_CRITIC_DIR = None


def set_critic_dir(path):
    global _CRITIC_DIR
    _CRITIC_DIR = os.path.abspath(path)


def _critic_path(filename):
    if _CRITIC_DIR is not None:
        return os.path.join(_CRITIC_DIR, filename)
    return os.path.join(os.path.dirname(__file__), "..", "results",
                        "critics", filename)


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions_raw = []
        self.log_probs = []
        self.rewards = []
        self.values_R = []
        self.values_SOC = []
        self.values_shed = []
        self.vR_next = []
        self.vSOC_next = []
        self.vshed_next = []
        self.episode_end = []
        self.terminated = []
        self.c_soc = []
        self.c_shed = []
        self.shield_hits = []

    def add(self, obs, u_raw, log_prob, reward,
            vR, vS, vSH, vR_next, vS_next, vSH_next,
            c_soc, c_shed, shield_hit, episode_end, terminated=False):
        self.obs.append(obs)
        self.actions_raw.append(u_raw)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values_R.append(vR)
        self.values_SOC.append(vS)
        self.values_shed.append(vSH)
        self.vR_next.append(vR_next)
        self.vSOC_next.append(vS_next)
        self.vshed_next.append(vSH_next)
        self.episode_end.append(bool(episode_end))
        self.terminated.append(bool(terminated))
        self.c_soc.append(c_soc)
        self.c_shed.append(c_shed)
        self.shield_hits.append(shield_hit)

    def __len__(self):
        return len(self.obs)

    def as_tensors(self):
        return {
            "obs": torch.tensor(np.array(self.obs), dtype=torch.float32),
            "actions_raw": torch.tensor(np.array(self.actions_raw),
                                        dtype=torch.float32).unsqueeze(-1),
            "log_probs": torch.tensor(self.log_probs, dtype=torch.float32),
            "rewards": torch.tensor(self.rewards, dtype=torch.float32),
            "vR": torch.tensor(self.values_R, dtype=torch.float32),
            "vS": torch.tensor(self.values_SOC, dtype=torch.float32),
            "vSH": torch.tensor(self.values_shed, dtype=torch.float32),
            "vR_next": torch.tensor(self.vR_next, dtype=torch.float32),
            "vS_next": torch.tensor(self.vSOC_next, dtype=torch.float32),
            "vSH_next": torch.tensor(self.vshed_next, dtype=torch.float32),
            "episode_end": self.episode_end,
            "terminated": self.terminated,
            "c_soc": torch.tensor(self.c_soc, dtype=torch.float32),
            "c_shed": torch.tensor(self.c_shed, dtype=torch.float32),
            "shield_hits": torch.tensor(self.shield_hits, dtype=torch.float32),
        }


def compute_gae(rewards, values, v_next, episode_end, gamma=None, lam=None,
                terminated=None, trace_tail=0.0):
    """Bootstrap at truncations/cutoffs; stop traces at resets, not terminals only.

    v_next must refer to the final pre-reset observation. trace_tail can be
    supplied when reconstructing an uninterrupted rollout from chunks.
    """
    if gamma is None:
        gamma = GAMMA
    if lam is None:
        lam = GAE_LAMBDA
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    terminated = [False] * T if terminated is None else terminated
    if not all(len(x) == T for x in (values, v_next, episode_end, terminated)):
        raise ValueError("transition arrays must have equal lengths")
    last = float(trace_tail)
    for t in reversed(range(T)):
        delta = (float(rewards[t].item()) + gamma * (not terminated[t]) * float(v_next[t].item())
                 - float(values[t].item()))
        if episode_end[t] or terminated[t]:
            last = delta
        else:
            last = delta + gamma * lam * last
        adv[t] = last
    ret = adv + values.numpy()
    return adv, ret


def compute_cost_return(costs, episode_end, gamma=None, *, v_next=None,
                        terminated=None, return_tail=None):
    """Discounted cost targets with separate reset and termination semantics.

    Omitted v_next explicitly selects zero-tail finite-episode returns. Active
    continuing-task callers supply next-state cost values at all cutoffs.
    return_tail is an optional exact suffix return for chunk reconstruction.
    """
    if gamma is None:
        gamma = GAMMA
    T = len(costs)
    out = np.zeros(T, dtype=np.float32)
    terminated = [False] * T if terminated is None else terminated
    if len(episode_end) != T or len(terminated) != T or (v_next is not None and len(v_next) != T):
        raise ValueError("transition arrays must have equal lengths")
    acc = float(return_tail) if return_tail is not None else 0.0
    for t in reversed(range(T)):
        if terminated[t]:
            acc = 0.0
        elif episode_end[t] or (t == T - 1 and return_tail is None):
            acc = 0.0 if v_next is None else float(v_next[t])
        acc = float(costs[t].item()) + gamma * acc
        out[t] = acc
    return out


class BasePPOArm:
    arm_name = "base"
    use_shield = False
    use_soc_lagrangian = False
    use_shed_lagrangian = False
    is_static = False

    soc_reserve_shield = SOC_RESERVE_SHIELD_DEFAULT
    soc_floor_hard = SOC_FLOOR_HARD_DEFAULT

    def __init__(self, obs_dim=10, hidden=128, seed=0, device="cpu"):
        self.device = device
        self.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.policy = GaussianPolicy(obs_dim=obs_dim, action_dim=1,
                                      hidden=hidden, init_log_std=-2.5,
                                      residual=True, residual_scale=0.1)
        self.policy.log_std.requires_grad_(False)
        self.policy_opt = torch.optim.Adam(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=ACTOR_LR)

        self.reward_critic = RewardCritic(obs_dim=obs_dim, hidden=256)
        self.value_opt = torch.optim.Adam(self.reward_critic.parameters(),
                                           lr=CRITIC_LR)
        self._load_reward_critic()

        self.soc_critic = None
        self.shed_critic = None
        if self.use_soc_lagrangian or self.use_shed_lagrangian:
            self._load_cost_critics()

        self.shield = CommandShield() if self.use_shield else None
        self.pid_soc = None
        self.pid_shed = None
        self.update_count = 0
        self._last_adv_R_std = 0.0
        self._last_adv_soc_std = 0.0
        self._last_adv_shed_std = 0.0
        self._last_ewc_penalty = 0.0
        self._last_memory_loss = 0.0
        self.train_shield_hits = 0
        self.train_steps = 0
        self.train_soc_pen_sum = 0.0
        self.train_reserve_shield_hits = 0
        self.train_reserve_shield_sum = 0.0
        self.train_hard_floor_hits = 0

    def _load_reward_critic(self):
        path = _critic_path("reward_critic.pt")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.reward_critic.load_state_dict(ckpt["state_dict"])
        self.reward_scale = ckpt["target_scale"]
        self.reward_critic.train()

    def _load_cost_critics(self):
        if self.use_soc_lagrangian:
            ckpt = torch.load(_critic_path("soc_critic.pt"),
                                map_location=self.device, weights_only=False)
            self.soc_critic = SOCCritic(obs_dim=10, hidden=128)
            self.soc_critic.load_state_dict(ckpt["state_dict"])
            self.soc_scale = ckpt["target_scale"]
            self.soc_critic.train()
        if self.use_shed_lagrangian:
            ckpt = torch.load(_critic_path("shed_critic.pt"),
                                map_location=self.device, weights_only=False)
            self.shed_critic = ShedCritic(obs_dim=10, hidden=128)
            self.shed_critic.load_state_dict(ckpt["state_dict"])
            self.shed_scale = ckpt["target_scale"]
            self.shed_critic.train()

    def configure_pids(self, pid_soc=None, pid_shed=None):
        self.pid_soc = pid_soc
        self.pid_shed = pid_shed

    def _apply_reserve_shield(self, u_exec, env):
        """
        L1e rate-scaled shield + L1f hard floor.

        Order: hard floor first (blocks discharge below floor),
               then rate-scaling (proportional restriction above floor).
        Returns (u_exec, reserve_delta, hard_floor_hit).
        """
        soc = float(env.soc)
        delta_from_soft = 0.0
        hard_hit = False

        # L1f hard floor: block discharge entirely below floor
        if self.soc_floor_hard > 0 and u_exec < 0 and soc < self.soc_floor_hard:
            hard_hit = True
            delta_from_soft += abs(u_exec)
            u_exec = 0.0

        # L1e rate-scaled soft shield: proportional restriction near reserve
        if self.soc_reserve_shield > 0 and u_exec < 0 and soc < self.soc_reserve_shield:
            soc_frac = max(0.0, soc / self.soc_reserve_shield)
            u_before = u_exec
            u_exec = u_exec * soc_frac
            delta_from_soft += abs(u_before - u_exec)

        return u_exec, delta_from_soft, hard_hit

    def select_action_eval(self, obs_t, env):
        with torch.no_grad():
            u_raw = float(self.policy.act_deterministic(obs_t).numpy()[0, 0])
        if self.shield is not None:
            u_exec, _ = self.shield.project(u_raw, env)
        else:
            u_exec = u_raw
        u_exec, _, _ = self._apply_reserve_shield(u_exec, env)
        return u_exec

    def _value(self, net, obs_t):
        with torch.no_grad():
            return float(net(obs_t).item())

    def _critic_value(self, critic, scale, obs_t):
        with torch.no_grad():
            return float(critic(obs_t).item()) * scale[1] + scale[0]

    def _on_step_capture(self, obs, obs_t, info, shield_info):
        pass

    def snapshot_diagnostics(self):
        diag = {
            "update_count": self.update_count,
            "train_shield_hits": int(self.train_shield_hits),
            "train_reserve_shield_hits": int(self.train_reserve_shield_hits),
            "train_reserve_shield_sum": float(self.train_reserve_shield_sum),
            "train_hard_floor_hits": int(self.train_hard_floor_hits),
            "train_steps": int(self.train_steps),
            "last_adv_R_std": float(self._last_adv_R_std),
            "last_adv_soc_std": float(self._last_adv_soc_std),
            "last_adv_shed_std": float(self._last_adv_shed_std),
            "train_soc_pen_sum": float(self.train_soc_pen_sum),
        }
        if self.pid_soc is not None:
            diag["lambda_soc"] = float(self.pid_soc.current_lambda())
            diag["lambda_shed"] = float(self.pid_shed.current_lambda())
        return diag

    def train_task(self, env, task_range, n_episodes, d_at_start, seed=0,
                    reseed=True, episode_len=EPISODE_LEN,
                    accum_episodes=ACCUM_EPISODES, soc_low_prob=0.0,
                    soc_reserve=SOC_RESERVE_DEFAULT,
                    soc_shaping_coef=SOC_SHAPING_COEF_DEFAULT,
                    curtail_coef=CURTAIL_COEF_DEFAULT,
                    soc_reserve_shield=None,
                    soc_floor_hard=None):
        if reseed:
            np.random.seed(seed)
        if soc_reserve_shield is not None:
            self.soc_reserve_shield = float(soc_reserve_shield)
        if soc_floor_hard is not None:
            self.soc_floor_hard = float(soc_floor_hard)

        buffer = RolloutBuffer()
        accum = 0
        task_lo, task_hi = task_range

        for ep_i in range(n_episodes):
            start_t = int(np.random.randint(task_lo, task_hi - episode_len))
            env.reset(preserve_d=False)
            env.d = d_at_start
            env.t = start_t

            if soc_low_prob > 0 and np.random.rand() < soc_low_prob:
                env.soc = float(np.random.uniform(SOC_LOW_SOC_LO, SOC_LOW_SOC_HI))

            for step_idx in range(episode_len):
                obs = env._obs()
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    u_raw_t, log_prob_t, _ = self.policy.sample(obs_t)
                u_raw = float(u_raw_t.numpy()[0, 0])
                log_prob = float(log_prob_t.item())

                if self.shield is not None:
                    u_exec, shield_info = self.shield.project(u_raw, env)
                else:
                    u_exec, shield_info = u_raw, {"intervened": False}

                u_exec, reserve_delta, hard_hit = self._apply_reserve_shield(u_exec, env)
                if reserve_delta > 1e-6:
                    self.train_reserve_shield_hits += 1
                    self.train_reserve_shield_sum += reserve_delta
                if hard_hit:
                    self.train_hard_floor_hits += 1

                if shield_info["intervened"]:
                    self.train_shield_hits += 1
                self.train_steps += 1

                _, reward, env_done, info = env.step(
                    np.array([u_exec], dtype=np.float32))

                soc_pen = soc_shaping_coef * max(
                    0.0, soc_reserve - float(info["soc"]))
                curtail_adj = (0.01 - curtail_coef) * float(info["p_curtail"]) * env.dt
                shaped_reward = float(reward) + curtail_adj - soc_pen
                self.train_soc_pen_sum += soc_pen

                self._on_step_capture(obs, obs_t, info, shield_info)

                c_soc = max(0.0, 0.20 - info["soc"])
                load = max(info["load"], 1.0)
                c_shed = info["p_shed"] / load

                next_obs = env._obs()
                next_obs_t = torch.tensor(next_obs, dtype=torch.float32).unsqueeze(0)
                vR = self._value(self.reward_critic, obs_t)
                vR_next = self._value(self.reward_critic, next_obs_t)
                vS = (self._critic_value(self.soc_critic, self.soc_scale, obs_t)
                      if self.soc_critic is not None else 0.0)
                vS_next = (self._critic_value(self.soc_critic, self.soc_scale,
                                                next_obs_t)
                            if self.soc_critic is not None else 0.0)
                vSH = (self._critic_value(self.shed_critic, self.shed_scale, obs_t)
                       if self.shed_critic is not None else 0.0)
                vSH_next = (self._critic_value(self.shed_critic, self.shed_scale,
                                                 next_obs_t)
                             if self.shed_critic is not None else 0.0)

                is_last_step = (step_idx == episode_len - 1) or env_done
                buffer.add(obs, u_raw, log_prob, shaped_reward,
                           vR, vS, vSH, vR_next, vS_next, vSH_next,
                           c_soc, c_shed,
                           1.0 if shield_info["intervened"] else 0.0,
                           is_last_step, terminated=env_done)

                if env_done:
                    break

            accum += 1
            if accum >= accum_episodes:
                self._ppo_update(buffer.as_tensors())
                buffer = RolloutBuffer()
                accum = 0

        if accum > 0 and len(buffer) > 0:
            self._ppo_update(buffer.as_tensors())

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
            self._last_adv_soc_std = (float(adv_soc.std().item())
                                       if len(adv_soc) > 1 else 0.0)
            if adv_soc.std() > 1e-8:
                adv_soc = (adv_soc - adv_soc.mean()) / (adv_soc.std() + 1e-8)
                adv_combined = adv_combined - lam_soc * adv_soc
        if self.use_shed_lagrangian and lam_shed > 0:
            cost_ret_shed = torch.tensor(compute_cost_return(c_shed, episode_end,
                v_next=buf["vSH_next"], terminated=buf["terminated"]),
                                           dtype=torch.float32)
            adv_shed = cost_ret_shed - vSH
            self._last_adv_shed_std = (float(adv_shed.std().item())
                                        if len(adv_shed) > 1 else 0.0)
            if adv_shed.std() > 1e-8:
                adv_shed = (adv_shed - adv_shed.mean()) / (adv_shed.std() + 1e-8)
                adv_combined = adv_combined - lam_shed * adv_shed

        normalizer = 1.0 + lam_soc + lam_shed
        adv_combined = adv_combined / normalizer

        T = len(obs)
        total_kl = 0.0
        n_updates = 0

        for _ in range(N_EPOCHS):
            idx = np.random.permutation(T)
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

                self.policy_opt.zero_grad()
                policy_loss.backward()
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


class ResidualBCStatic(BasePPOArm):
    arm_name = "ResidualBCStatic"
    is_static = True

    def train_task(self, env, task_range, n_episodes, d_at_start, seed=0,
                    reseed=True, episode_len=EPISODE_LEN,
                    accum_episodes=ACCUM_EPISODES, soc_low_prob=0.0,
                    soc_reserve=SOC_RESERVE_DEFAULT,
                    soc_shaping_coef=SOC_SHAPING_COEF_DEFAULT,
                    curtail_coef=CURTAIL_COEF_DEFAULT,
                    soc_reserve_shield=None,
                    soc_floor_hard=None):
        pass


class NaivePPO(BasePPOArm):
    arm_name = "NaivePPO"


class PPOShield(BasePPOArm):
    arm_name = "PPOShield"
    use_shield = True


class PPOLagrangianIntegral(BasePPOArm):
    arm_name = "PPOLagInt"
    use_shield = True
    use_soc_lagrangian = True
    use_shed_lagrangian = True


class PPOLagrangianPID(BasePPOArm):
    arm_name = "PPOLagPI"
    use_shield = True
    use_soc_lagrangian = True
    use_shed_lagrangian = True


class PPOCostOnly(BasePPOArm):
    arm_name = "PPOCostOnly"
    use_shield = True
    use_soc_lagrangian = False
    use_shed_lagrangian = True


def build_arm(arm_name, seed=0):
    if arm_name == "ResidualBCStatic":
        return ResidualBCStatic(seed=seed)
    if arm_name == "NaivePPO":
        return NaivePPO(seed=seed)
    if arm_name == "PPOShield":
        return PPOShield(seed=seed)
    if arm_name == "PPOLagInt":
        return PPOLagrangianIntegral(seed=seed)
    if arm_name in ("PPOLagPI", "PPOLagPID"):
        return PPOLagrangianPID(seed=seed)
    if arm_name == "PPOCostOnly":
        return PPOCostOnly(seed=seed)
    raise ValueError(f"Unknown arm: {arm_name}")
