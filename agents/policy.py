"""Gaussian policy with residual head; supports REINFORCE and PPO."""

import torch
import torch.nn as nn


class GaussianPolicy(nn.Module):
    """
    Residual architecture:
        u_mean = clip(ssf, -soc_discharge_cap, soc_charge_cap) + 0.1·tanh(net(obs))

    Methods:
      forward(obs)              -> (mean, std)
      sample(obs)               -> (action, log_prob, mean)        [REINFORCE]
      evaluate(obs, action)     -> (log_prob, entropy)             [PPO]
      act_deterministic(obs)    -> mean                            [Eval]
    """

    def __init__(self, obs_dim=10, action_dim=1, hidden=128, init_log_std=-2.5,
                 residual=True, residual_scale=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std))
        self.residual = residual
        self.residual_scale = residual_scale

    def forward(self, obs):
        net_out = torch.tanh(self.net(obs))
        if self.residual:
            ssf = obs[..., 6:7]
            soc_cap_chg = obs[..., 7:8]
            soc_cap_dis = obs[..., 8:9]
            base = torch.clamp(ssf, -soc_cap_dis, soc_cap_chg)
            mean = base + self.residual_scale * net_out
        else:
            mean = net_out
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std

    def sample(self, obs):
        """Sample action (no gradient through action)."""
        mean, std = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean

    def evaluate(self, obs, action):
        """Recompute log_prob + entropy for given actions (for PPO ratio)."""
        mean, std = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy

    def act_deterministic(self, obs):
        mean, _ = self.forward(obs)
        return mean