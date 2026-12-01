def update_unified(self, buf):
    obs = buf['obs']
    actions_raw = buf['actions_raw']
    old_lp = buf['log_probs']
    rewards = buf['rewards']
    vR = buf['vR']
    vR_next = buf['vR_next']
    vS = buf['vS']
    vSH = buf['vSH']
    episode_end = buf['episode_end']
    c_soc = buf['c_soc']
    c_shed = buf['c_shed']
    adv_R, ret_R = compute_gae(rewards, vR, vR_next, episode_end, terminated=buf['terminated'])
    adv_R_raw = torch.tensor(adv_R, dtype=torch.float32)
    self._last_adv_R_std = float(adv_R_raw.std().item()) if len(adv_R_raw) > 1 else 0.0
    adv_R_t = (adv_R_raw - adv_R_raw.mean()) / (adv_R_raw.std() + 1e-08)
    ret_R_t = torch.tensor(ret_R, dtype=torch.float32)
    lam_soc = self.pid_soc.current_lambda() if self.pid_soc is not None else 0.0
    lam_shed = self.pid_shed.current_lambda() if self.pid_shed is not None else 0.0
    norm_adv_soc = torch.zeros_like(adv_R_t)
    norm_adv_shed = torch.zeros_like(adv_R_t)
    adv_combined = adv_R_t.clone()
    if self.use_soc_lagrangian and lam_soc > 0:
        cost_ret_soc = torch.tensor(compute_cost_return(c_soc, episode_end, v_next=buf['vS_next'], terminated=buf['terminated']), dtype=torch.float32)
        adv_soc = cost_ret_soc - vS
        if adv_soc.std() > 1e-08:
            adv_soc = (adv_soc - adv_soc.mean()) / (adv_soc.std() + 1e-08)
            adv_combined = adv_combined - lam_soc * adv_soc
            norm_adv_soc = adv_soc
    if self.use_shed_lagrangian and lam_shed > 0:
        cost_ret_shed = torch.tensor(compute_cost_return(c_shed, episode_end, v_next=buf['vSH_next'], terminated=buf['terminated']), dtype=torch.float32)
        adv_shed = cost_ret_shed - vSH
        if adv_shed.std() > 1e-08:
            adv_shed = (adv_shed - adv_shed.mean()) / (adv_shed.std() + 1e-08)
            adv_combined = adv_combined - lam_shed * adv_shed
            norm_adv_shed = adv_shed
    normalizer = 1.0 + lam_soc + lam_shed
    adv_combined = adv_combined / normalizer
    T = len(obs)
    total_kl = 0.0
    n_updates = 0
    for epoch_index in range(N_EPOCHS):
        idx = self.streams.permutation(T, self.update_count, epoch_index)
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
            log_ratio = torch.clamp(new_lp - old_lp_b, -LOG_RATIO_CLIP, LOG_RATIO_CLIP)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1 - CLIP_RATIO, 1 + CLIP_RATIO) * adv_b
            policy_loss = -torch.min(surr1, surr2).mean()
            extra_loss = self._policy_extra_loss()
            total_loss = policy_loss + extra_loss
            self.policy_opt.zero_grad()
            total_loss.backward()
            actor_grad_norm = torch.nn.utils.clip_grad_norm_([p for p in self.policy.parameters() if p.requires_grad], MAX_GRAD_NORM)
            self.policy_opt.step()
            vR_pred = self.reward_critic(obs_b)
            value_loss = F.smooth_l1_loss(vR_pred, ret_b)
            self.value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.reward_critic.parameters(), MAX_GRAD_NORM)
            self.value_opt.step()
            with torch.no_grad():
                new_lp_now, _ = self.policy.evaluate(obs_b, actions_b)
                kl = (old_lp_b - new_lp_now).mean().item()
            self._observe_minibatch(locals())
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
