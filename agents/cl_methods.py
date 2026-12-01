"""Continual-learning building blocks: returns, REINFORCE, Fisher, EWC penalty.

compute_fisher_diag fix: uses dist.sample() not dist.rsample().
rsample() produces action = mean + σ·eps, so d(log_prob)/d(mean) cancels.
With sample() (leaf-detached action), gradient flows correctly through
mean = net(obs), giving nonzero diagonal Fisher for policy network weights.
This mirrors the earlier fix in GaussianPolicy.sample().
"""

import torch
import torch.nn.functional as F


def compute_returns(rewards, gamma=0.99):
    R = 0.0
    out = []
    for r in reversed(rewards):
        R = r + gamma * R
        out.append(R)
    return list(reversed(out))


def train_reinforce_episode(policy, optimizer, log_prob_list, reward_list,
                            gamma=0.99, clip_grad=1.0):
    returns = compute_returns(reward_list, gamma=gamma)
    returns_t = torch.tensor(returns, dtype=torch.float32)
    if len(returns_t) > 1:
        adv = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)
    else:
        adv = returns_t - returns_t.mean()

    log_probs_t = torch.stack(log_prob_list)
    loss = -(log_probs_t * adv).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), clip_grad)
    optimizer.step()

    return float(loss.item()), float(returns_t.mean())


def compute_fisher_diag(policy, obs_batch, n_samples=50):
    """
    Diagonal Fisher approximation via squared score-function gradients.

    IMPORTANT: uses dist.sample() (not rsample()). The reparameterized
    sample would cancel the mean gradient, giving zero Fisher for network
    weights. The score-function sample preserves d(log_prob)/d(mean).
    """
    fisher = {n: torch.zeros_like(p) for n, p in policy.named_parameters()}
    n = min(n_samples, obs_batch.shape[0])
    if n == 0:
        return fisher

    policy.train()
    n_used = 0
    for i in range(n):
        obs = obs_batch[i:i+1]
        mean, std = policy(obs)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()          # ← sample(), not rsample()
        log_prob = dist.log_prob(action).sum()

        # Zero grads manually; we do not step the optimizer
        for p in policy.parameters():
            if p.grad is not None:
                p.grad.zero_()

        # Compute grad only for params with requires_grad=True
        try:
            log_prob.backward(retain_graph=False)
        except RuntimeError:
            # log_std.requires_grad may be False; skip if no grad path
            continue

        any_grad = False
        for nm, p in policy.named_parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                fisher[nm] += p.grad.detach() ** 2
                any_grad = True
        if any_grad:
            n_used += 1

    for nm in fisher:
        fisher[nm] /= max(n_used, 1)

    # Clean up grads so we don't leak into next update
    for p in policy.parameters():
        if p.grad is not None:
            p.grad.zero_()

    return fisher


def compute_safety_importance(policy, obs_batch, d_batch,
                              p_el_max_0=250.0, p_fc_max_0=100.0,
                              gamma_el=0.10, gamma_fc=0.15, n_samples=50):
    safety = {n: torch.zeros_like(p) for n, p in policy.named_parameters()}
    n = min(n_samples, obs_batch.shape[0])
    if n == 0:
        return safety
    policy.train()
    n_used = 0
    for i in range(n):
        obs = obs_batch[i:i+1]
        d = float(d_batch[i])
        mean, _ = policy(obs)
        p_el_max_d = p_el_max_0 * (1.0 - gamma_el * d)
        p_fc_max_d = p_fc_max_0 * (1.0 - gamma_fc * d)
        p_el = mean[0, 0]
        p_fc = mean[0, 1] if mean.shape[1] > 1 else torch.tensor(0.0)
        v = (F.relu(p_el - p_el_max_d) + F.relu(-p_el)
             + F.relu(p_fc - p_fc_max_d) + F.relu(-p_fc))
        if float(v.detach()) < 1e-6:
            continue
        policy.zero_grad()
        v.backward(retain_graph=False)
        for nm, p in policy.named_parameters():
            if p.grad is not None:
                safety[nm] += p.grad.detach() ** 2
        n_used += 1
    for nm in safety:
        safety[nm] /= max(n_used, 1)
    return safety


def ewc_penalty(policy, importance_dict, prior_params):
    loss = torch.tensor(0.0)
    for nm, p in policy.named_parameters():
        imp = importance_dict.get(nm)
        if imp is None:
            continue
        prior = prior_params[nm]
        loss = loss + (imp * (p - prior) ** 2).sum()
    return loss