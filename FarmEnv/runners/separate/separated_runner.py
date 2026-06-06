import os
import numpy as np
import torch

from FarmEnv.buffers.separate_buffer import SeparatedReplayBuffer
from FarmEnv.algorithms.mappo.mappo import MAPPO
from FarmEnv.algorithms.mappo.algorithm.mappo_policy import MAPPOPolicy
from FarmEnv.utils.util import update_linear_entropy
from FarmEnv.runners.base_runner import BaseRunner
from FarmEnv.runners.share.shared_policy_runner_base import _water_value_targets

def _t2n(x):
    return x.detach().cpu().numpy()

class Runner(BaseRunner):
    def __init__(self, config):
        super().__init__(config)

        self.policies = []
        self.trainers = []
        self.buffers = []

        for agent_id in range(self.num_agents):
            policy = MAPPOPolicy(self.all_args,
                                 self.envs.observation_space[agent_id],
                                 self.envs.observation_space[agent_id],
                                 self.envs.action_space[agent_id],
                                 device=self.device
            )

            trainer = MAPPO(self.all_args, policy, device=self.device)

            buffer = SeparatedReplayBuffer(self.all_args,
                                 self.envs.observation_space[agent_id],
                                 self.envs.observation_space[agent_id],
                                 self.envs.action_space[agent_id],
            )

            self.policies.append(policy)
            self.trainers.append(trainer)
            self.buffers.append(buffer)

    def apply_schedules(self, episode, episodes):
        if self.use_linear_lr_decay:
            for agent_id in range(self.num_agents):
                self.trainers[agent_id].policy.lr_decay(episode, episodes)

        if self.use_linear_entropy_decay:
            for agent_id in range(self.num_agents):
                self.trainers[agent_id].entropy_coef = update_linear_entropy(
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

            if len(train_infos) > 0 and len(train_infos[a]) > 0:
                for k, v in train_infos[a].items():
                    self.writer.add_scalar(f"train/agent_{a}/{k}", v, total_num_steps)

        team_reward = sum(agent_avg_rewards)
        self.writer.add_scalar("train/team_reward", team_reward, total_num_steps)

        train_avg_episode_rewards = np.mean(agent_avg_rewards)
        self.writer.add_scalar("train/avg_reward", train_avg_episode_rewards, total_num_steps)

        print(f"DEBUG CHECK: Step={total_num_steps}, Reward={train_avg_episode_rewards:.3f}")
            
    def warmup(self):

        obs, share_obs, available_actions = self.envs.reset()
        
        #shape: (n_threads, n_agents, recurrent_N, hidden_size)
        for agent_id in range(self.num_agents):
            agent_obs = obs[:, agent_id] 
            self.buffers[agent_id].share_obs[0] = agent_obs.copy()
            self.buffers[agent_id].obs[0] = agent_obs.copy()

            rnn_states = np.zeros((self.n_rollout_threads, self.recurrent_N, self.hidden_size), dtype=np.float32)
            self.buffers[agent_id].rnn_states[0] = rnn_states.copy()
            self.buffers[agent_id].rnn_states_critic[0] = rnn_states.copy()

            masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
            self.buffers[agent_id].masks[0] = masks.copy()
            self.buffers[agent_id].active_masks[0] = masks.copy()

            if self.buffers[agent_id].available_actions is not None and available_actions is not None:
                self.buffers[agent_id].available_actions[0] = available_actions[:, agent_id].copy()

    @torch.no_grad()
    def collect(self, step):
        values, actions, action_log_probs = [], [], []
        rnn_states, rnn_states_critic = [], []
        
        for agent_id in range(self.num_agents):

            self.trainers[agent_id].prep_rollout() 

            value, action, action_log_prob, rnn_state, rnn_state_critic = \
                self.trainers[agent_id].policy.get_actions(
                    self.buffers[agent_id].share_obs[step],
                    self.buffers[agent_id].obs[step],
                    self.buffers[agent_id].rnn_states[step],
                    self.buffers[agent_id].rnn_states_critic[step],
                    self.buffers[agent_id].masks[step],
                    self.buffers[agent_id].available_actions[step] 
                    if self.buffers[agent_id].available_actions is not None else None
        )


            values.append(_t2n(value))
            actions.append(_t2n(action))
            action_log_probs.append(_t2n(action_log_prob))
            rnn_states.append(_t2n(rnn_state))           
            rnn_states_critic.append(_t2n(rnn_state_critic))

        values = np.stack(values, axis=1)
        actions = np.stack(actions, axis=1)
        action_log_probs = np.stack(action_log_probs, axis=1)
        rnn_states = np.stack(rnn_states, axis=1)
        rnn_states_critic = np.stack(rnn_states_critic, axis=1)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        obs, share_obs, rewards, dones, infos, available_actions, \
        values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        field_terms = np.array([
            [info.get("field_term", False) for info in infos_t]
            for infos_t in infos
        ])
        water_value_targets = _water_value_targets(
            infos,
            self.all_args.water_value_eps,
            self.all_args.water_value_need_bias,
        )

        for agent_id in range(self.num_agents):
            agent_obs = obs[:, agent_id]
            agent_rewards = rewards[:, agent_id]
            agent_actions = actions[:, agent_id]
            agent_action_log_probs = action_log_probs[:, agent_id]
            agent_values = values[:, agent_id]
            agent_water_value_targets = water_value_targets[:, agent_id]
            
            agent_rnn = rnn_states[:, agent_id]
            agent_rnn_critic = rnn_states_critic[:, agent_id]

            agent_field_terms = field_terms[:, agent_id]
            agent_dones = dones[:, agent_id]

            agent_rnn[agent_field_terms == True] = np.zeros(( (agent_field_terms == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            agent_rnn_critic[agent_field_terms == True] = np.zeros(( (agent_field_terms == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            
            agent_rnn[agent_dones == True] = np.zeros(((agent_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            agent_rnn_critic[agent_dones == True] = np.zeros(((agent_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)

            agent_masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
            agent_masks[agent_field_terms == True] = np.zeros(((agent_field_terms == True).sum(), 1), dtype=np.float32)
            agent_masks[agent_dones == True] = np.zeros(((agent_dones == True).sum(), 1), dtype=np.float32)

            agent_bad_masks = np.array([[0.0] if infos[t][agent_id].get("bad_transition", False) else [1.0]  for t in range(self.n_rollout_threads)], dtype=np.float32)
            agent_active_masks = np.array([[infos[t][agent_id].get("is_active", 1.0)] for t in range(self.n_rollout_threads)], dtype=np.float32)
            
            agent_avail_actions = available_actions[:, agent_id] if (available_actions is not None and available_actions[0] is not None) else None
            
            self.buffers[agent_id].insert(agent_obs, agent_obs, agent_rnn, agent_rnn_critic,
                                          agent_actions, agent_action_log_probs, agent_values, agent_rewards, agent_masks, 
                                          bad_masks=agent_bad_masks, active_masks=agent_active_masks,
                                          available_actions=agent_avail_actions,
                                          water_value_targets=agent_water_value_targets)

    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            self.trainers[agent_id].prep_rollout()
            next_values = self.policies[agent_id].get_values(
                self.buffers[agent_id].share_obs[-1],
                self.buffers[agent_id].rnn_states_critic[-1],
                self.buffers[agent_id].masks[-1]
            )        
            next_values = _t2n(next_values)
            self.buffers[agent_id].compute_returns(next_values, self.trainers[agent_id].value_normalizer)

    def train(self):
        train_infos = []
        for agent_id in range(self.num_agents):
            self.trainers[agent_id].prep_training()
            info = self.trainers[agent_id].train(self.buffers[agent_id])
            self.buffers[agent_id].after_update()
            train_infos.append(info)
        return train_infos

    def save(self):
        save_dir = str(self.model_dir)
        os.makedirs(save_dir, exist_ok=True)
        
        for i in range(self.num_agents):
            torch.save(self.trainers[i].policy.actor.state_dict(), os.path.join(save_dir, f"actor_agent{i}.pt"))
            torch.save(self.trainers[i].policy.critic.state_dict(), os.path.join(save_dir, f"critic_agent{i}.pt"))
            
    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        eval_rewards_accum = []

        for eval_step in range(self.episode_length):
            eval_actions = []
            eval_rnn_states_next = []

            for agent_id in range(self.num_agents):
                self.trainers[agent_id].prep_rollout()
                
                valid_avail_actions = None
                if eval_available_actions is not None and eval_available_actions[0] is not None:
                    valid_avail_actions = eval_available_actions[:, agent_id]

                action, rnn_state = self.policies[agent_id].act(
                    eval_obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    valid_avail_actions, 
                    deterministic=True
                )
                eval_actions.append(_t2n(action))
                eval_rnn_states_next.append(_t2n(rnn_state))

            eval_actions = np.stack(eval_actions, axis=1)
            eval_rnn_states = np.stack(eval_rnn_states_next, axis=1)

            eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions = self.eval_envs.step(eval_actions)
            eval_rewards_accum.append(eval_rewards)

            eval_field_terms = np.array([[info.get("field_term", False) for info in infos_t] for infos_t in eval_infos])
            
            eval_rnn_states[eval_field_terms] = np.zeros(((eval_field_terms == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_rnn_states[eval_dones == True] = np.zeros(((eval_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_field_terms] = np.zeros(((eval_field_terms == True).sum(), 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_rewards_accum = np.array(eval_rewards_accum)
        mean_reward = np.sum(eval_rewards_accum, axis=0).mean()

        print(f"Eval Average Reward: {mean_reward:.3f}")
        self.writer.add_scalar("eval/average_episode_reward", mean_reward, total_num_steps)
