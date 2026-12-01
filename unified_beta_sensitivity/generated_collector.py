def collect_unified(self, env, task_range, n_episodes, d_at_start, seed=0, reseed=True, episode_len=EPISODE_LEN, accum_episodes=ACCUM_EPISODES, soc_low_prob=0.0, soc_reserve=SOC_RESERVE_DEFAULT, soc_shaping_coef=SOC_SHAPING_COEF_DEFAULT, curtail_coef=CURTAIL_COEF_DEFAULT, soc_reserve_shield=None, soc_floor_hard=None):
    if reseed:
        self.streams.reset_episode()
    if soc_reserve_shield is not None:
        self.soc_reserve_shield = float(soc_reserve_shield)
    if soc_floor_hard is not None:
        self.soc_floor_hard = float(soc_floor_hard)
    buffer = RolloutBuffer()
    accum = 0
    task_lo, task_hi = task_range
    for ep_i in range(n_episodes):
        start_t = int(self.streams.episode.integers(task_lo, task_hi - episode_len))
        env.reset(preserve_d=False)
        env.d = d_at_start
        env.t = start_t
        if soc_low_prob > 0 and self.streams.episode.random() < soc_low_prob:
            env.soc = float(self.streams.episode.uniform(SOC_LOW_SOC_LO, SOC_LOW_SOC_HI))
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
                u_exec, shield_info = (u_raw, {'intervened': False})
            u_exec, reserve_delta, hard_hit = self._apply_reserve_shield(u_exec, env)
            if reserve_delta > 1e-06:
                self.train_reserve_shield_hits += 1
                self.train_reserve_shield_sum += reserve_delta
            if hard_hit:
                self.train_hard_floor_hits += 1
            if shield_info['intervened']:
                self.train_shield_hits += 1
            self.train_steps += 1
            _, reward, env_done, info = env.step(np.array([u_exec], dtype=np.float32))
            soc_pen = soc_shaping_coef * max(0.0, soc_reserve - float(info['soc']))
            curtail_adj = (0.01 - curtail_coef) * float(info['p_curtail']) * env.dt
            shaped_reward = float(reward) + curtail_adj - soc_pen
            self.train_soc_pen_sum += soc_pen
            self._on_step_capture(obs, obs_t, info, shield_info)
            c_soc = max(0.0, 0.2 - info['soc'])
            load = max(info['load'], 1.0)
            c_shed = info['p_shed'] / load
            next_obs = env._obs()
            next_obs_t = torch.tensor(next_obs, dtype=torch.float32).unsqueeze(0)
            vR = self._value(self.reward_critic, obs_t)
            vR_next = self._value(self.reward_critic, next_obs_t)
            vS = self._critic_value(self.soc_critic, self.soc_scale, obs_t) if self.soc_critic is not None else 0.0
            vS_next = self._critic_value(self.soc_critic, self.soc_scale, next_obs_t) if self.soc_critic is not None else 0.0
            vSH = self._critic_value(self.shed_critic, self.shed_scale, obs_t) if self.shed_critic is not None else 0.0
            vSH_next = self._critic_value(self.shed_critic, self.shed_scale, next_obs_t) if self.shed_critic is not None else 0.0
            is_last_step = step_idx == episode_len - 1 or env_done
            buffer.add(obs, u_raw, log_prob, shaped_reward, vR, vS, vSH, vR_next, vS_next, vSH_next, c_soc, c_shed, 1.0 if shield_info['intervened'] else 0.0, is_last_step, terminated=env_done, audit_next_observation=next_obs.copy(), audit_time=int(env.t))
            if env_done:
                break
        accum += 1
        if accum >= accum_episodes:
            self._ppo_update(buffer.as_tensors())
            buffer = RolloutBuffer()
            accum = 0
    if accum > 0 and len(buffer) > 0:
        self._ppo_update(buffer.as_tensors())
