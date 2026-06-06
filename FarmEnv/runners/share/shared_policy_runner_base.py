import os

import numpy as np
import torch

from FarmEnv.algorithms.mappo.algorithm.mappo_policy import MAPPOPolicy
from FarmEnv.algorithms.mappo.mappo import MAPPO
from FarmEnv.buffers.shared_buffer import SharedReplayBuffer
from FarmEnv.runners.base_runner import BaseRunner
from FarmEnv.utils.util import update_linear_entropy


def _t2n(x):
    return x.detach().cpu().numpy()


def _water_value_targets(infos, eps, need_bias):
    targets = np.zeros((len(infos), len(infos[0]), 1), dtype=np.float32)
    for t, infos_t in enumerate(infos):
        for a, info in enumerate(infos_t):
            demand = max(eps, float(info.get("demand_water", 0.0)))
            water_satisfaction = float(info.get("resource_stress", 1.0))
            water_deficit_ratio = 1.0 - np.clip(water_satisfaction, 0.0, 1.0)
            potential = max(0.0, float(info.get("stage_potential_production", 0.0)))
            temp_eff = np.clip(float(info.get("temp_eff", 0.0)), 0.0, 1.0)
            water_productivity = potential * temp_eff / demand
            targets[t, a, 0] = water_productivity * (need_bias + water_deficit_ratio)
    return targets


class SharedPolicyRunnerBase(BaseRunner):
    def __init__(self, config):
        super().__init__(config)

        critic_obs_space = self.get_critic_obs_space()

        self.policy = MAPPOPolicy(
            self.all_args,
            self.envs.observation_space[0],
            critic_obs_space,
            self.envs.action_space[0],
            device=self.device,
        )

        self.trainer = MAPPO(self.all_args, self.policy, device=self.device)

        self.buffer = SharedReplayBuffer(
            self.all_args,
            self.num_agents,
            self.envs.observation_space[0],
            critic_obs_space,
            self.envs.action_space[0],
        )

        print("\n" + "=" * 40)
        print("CRITIC NETWORK STRUCTURE:")
        print(self.policy.critic.base)
        print("=" * 40 + "\n")

    def get_critic_obs_space(self):
        raise NotImplementedError

    def get_buffer_share_obs(self, obs, share_obs):
        raise NotImplementedError

    def apply_schedules(self, episode, episodes):
        if self.use_linear_lr_decay:
            self.trainer.policy.lr_decay(episode, episodes)

        if self.use_linear_entropy_decay:
            self.trainer.entropy_coef = update_linear_entropy(
                episode, episodes, self.all_args.entropy_coef
            )

    def init_train_episode_rewards(self):
        return {i: [] for i in range(self.num_agents)}

    def update_train_episode_rewards(self, train_episode_rewards, infos, rewards):
        for t in range(self.n_rollout_threads):
            for a in range(self.num_agents):
                if "episode_reward" in infos[t][a]:
                    train_episode_rewards[a].append(infos[t][a]["episode_reward"])

    def log_train(self, train_episode_rewards, train_infos, total_num_steps):
        agent_avg_rewards = []
        for a in range(self.num_agents):
            avg_reward = np.mean(train_episode_rewards[a]) if len(train_episode_rewards[a]) > 0 else 0.0
            agent_avg_rewards.append(avg_reward)
            self.writer.add_scalar(f"train/agent_{a}_reward", avg_reward, total_num_steps)

        team_reward = sum(agent_avg_rewards)
        self.writer.add_scalar("train/team_reward", team_reward, total_num_steps)

        train_avg_episode_rewards = np.mean(agent_avg_rewards)
        self.writer.add_scalar("train/avg_reward", train_avg_episode_rewards, total_num_steps)

        print(f"DEBUG CHECK: Step={total_num_steps}, Reward={train_avg_episode_rewards:.3f}")

        for k, v in train_infos.items():
            self.writer.add_scalar(f"train/{k}", v, total_num_steps)

    def warmup(self):
        obs, share_obs, available_actions = self.envs.reset()
        buffer_share_obs = self.get_buffer_share_obs(obs, share_obs)

        rnn_states = np.zeros(
            (self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32
        )
        rnn_states_critic = np.zeros_like(rnn_states)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

        self.buffer.share_obs[0] = buffer_share_obs.copy()
        self.buffer.obs[0] = obs.copy()
        self.buffer.rnn_states[0] = rnn_states.copy()
        self.buffer.rnn_states_critic[0] = rnn_states_critic.copy()
        self.buffer.masks[0] = masks.copy()
        self.buffer.active_masks[0] = masks.copy()
        if self.buffer.available_actions is not None and available_actions is not None:
            self.buffer.available_actions[0] = available_actions.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()

        value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer.policy.get_actions(
            np.concatenate(self.buffer.share_obs[step]),
            np.concatenate(self.buffer.obs[step]),
            np.concatenate(self.buffer.rnn_states[step]),
            np.concatenate(self.buffer.rnn_states_critic[step]),
            np.concatenate(self.buffer.masks[step]),
            np.concatenate(self.buffer.available_actions[step]) if self.buffer.available_actions is not None else None,
        )

        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_state), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_state_critic), self.n_rollout_threads))

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        obs, share_obs, rewards, dones, infos, available_actions, values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        field_terms = np.array([[info.get("field_term", False) for info in infos_t] for infos_t in infos])

        rnn_states[field_terms] = np.zeros((field_terms.sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[field_terms] = np.zeros(
            (field_terms.sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
        )

        rnn_states[dones == True] = np.zeros(
            ((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
        )
        rnn_states_critic[dones == True] = np.zeros(
            ((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
        )

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[field_terms] = np.zeros((field_terms.sum(), 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        bad_masks = np.array(
            [[[0.0] if info.get("bad_transition", False) else [1.0] for info in infos_t] for infos_t in infos]
        )
        active_masks = np.array(
            [[[info.get("is_active", 1.0)] for info in infos_t] for infos_t in infos], dtype=np.float32
        )
        water_value_targets = _water_value_targets(
            infos,
            self.all_args.water_value_eps,
            self.all_args.water_value_need_bias,
        )

        buffer_share_obs = self.get_buffer_share_obs(obs, share_obs)
        self.buffer.insert(
            buffer_share_obs,
            obs,
            rnn_states,
            rnn_states_critic,
            actions,
            action_log_probs,
            values,
            rewards,
            masks,
            bad_masks=bad_masks,
            active_masks=active_masks,
            available_actions=available_actions,
            water_value_targets=water_value_targets,
        )

    @torch.no_grad()
    def compute(self):
        self.trainer.prep_rollout()
        next_values = self.trainer.policy.get_values(
            np.concatenate(self.buffer.share_obs[-1]),
            np.concatenate(self.buffer.rnn_states_critic[-1]),
            np.concatenate(self.buffer.masks[-1]),
        )
        next_values = np.array(np.split(_t2n(next_values), self.n_rollout_threads))
        self.buffer.compute_returns(next_values, self.trainer.value_normalizer)

    def train(self):
        self.trainer.prep_training()
        train_infos = self.trainer.train(self.buffer)
        self.buffer.after_update()
        return train_infos

    def save(self):
        save_dir = str(self.model_dir)
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.trainer.policy.actor.state_dict(), save_dir + "/actor.pt")
        torch.save(self.trainer.policy.critic.state_dict(), save_dir + "/critic.pt")

    @torch.no_grad()
    def eval(self, total_num_steps):
        self.trainer.prep_rollout()

        eval_obs, _, eval_available_actions = self.eval_envs.reset()
        eval_rnn_states = np.zeros(
            (self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
        eval_rewards_accum = []

        for _ in range(self.episode_length):
            valid_avail_actions = None
            if eval_available_actions is not None and eval_available_actions[0] is not None:
                valid_avail_actions = np.concatenate(eval_available_actions)

            eval_actions, eval_rnn_states = self.trainer.policy.act(
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                valid_avail_actions,
                deterministic=True,
            )

            eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))

            eval_obs, _, eval_rewards, eval_dones, eval_infos, eval_available_actions = self.eval_envs.step(
                eval_actions
            )
            eval_rewards_accum.append(eval_rewards)

            eval_field_terms = np.array(
                [[info.get("field_term", False) for info in infos_t] for infos_t in eval_infos]
            )
            eval_rnn_states[eval_field_terms] = np.zeros(
                (eval_field_terms.sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
            )
            eval_rnn_states[eval_dones == True] = np.zeros(
                ((eval_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
            )

            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_field_terms] = np.zeros((eval_field_terms.sum(), 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_rewards_accum = np.array(eval_rewards_accum)
        mean_reward = np.sum(eval_rewards_accum, axis=0).mean()

        print(f"Eval Average Reward: {mean_reward:.3f}")
        self.writer.add_scalar("eval/average_episode_reward", mean_reward, total_num_steps)
