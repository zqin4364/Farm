import os
import pickle
import time

import numpy as np
from torch.utils.tensorboard import SummaryWriter


class BaseRunner:
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = self.all_args.num_agents

        self.exp_name = self.all_args.experiment_name
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.use_linear_entropy_decay = self.all_args.use_linear_entropy_decay
        self.hidden_size = self.all_args.hidden_size
        self.recurrent_N = self.all_args.recurrent_N
        self.log_interval = self.all_args.log_interval
        self.save_interval = self.all_args.save_interval
        self.eval_interval = self.all_args.eval_interval
        self.model_dir = self.all_args.model_dir

        self.writer = SummaryWriter(log_dir=self.model_dir)

    def run(self):
        self.warmup()

        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        print(f"Debug: Plan to run {episodes} episodes.")

        for episode in range(episodes):
            self.apply_schedules(episode, episodes)

            train_episode_rewards = self.init_train_episode_rewards()
            save_trajectory = self.should_save_trajectory(episode)
            episode_trajectory = [] if save_trajectory else None

            print(
                f"Running Episode {episode * self.n_rollout_threads}/"
                f"{int(self.num_env_steps / self.episode_length)}..."
            )
            for step in range(self.episode_length):
                values, actions, action_log_probs, rnn_states, rnn_states_critic = self.collect(step)
                obs, share_obs, rewards, dones, infos, available_actions = self.envs.step(actions)

                self.update_train_episode_rewards(train_episode_rewards, infos, rewards)

                if save_trajectory:
                    episode_trajectory.append(
                        self.build_step_data(step, obs, share_obs, actions, rewards, dones, infos, values)
                    )

                data = (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )
                self.insert(data)

            self.compute()
            train_infos = self.train()

            if save_trajectory:
                self.save_trajectory(episode, episode_trajectory)

            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if episode % self.log_interval == 0:
                self.log_train(train_episode_rewards, train_infos, total_num_steps)

            if episode % self.save_interval == 0:
                self.save()

            if episode % self.eval_interval == 0 and self.eval_envs is not None:
                self.eval(total_num_steps)

    def apply_schedules(self, episode, episodes):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    def compute(self):
        raise NotImplementedError

    def train(self):
        raise NotImplementedError

    def save(self):
        raise NotImplementedError

    def eval(self, total_num_steps):
        raise NotImplementedError

    def init_train_episode_rewards(self):
        raise NotImplementedError

    def update_train_episode_rewards(self, train_episode_rewards, infos, rewards):
        raise NotImplementedError

    def log_train(self, train_episode_rewards, train_infos, total_num_steps):
        raise NotImplementedError

    def should_save_trajectory(self, episode):
        return episode % 10 == 0

    def build_step_data(self, step, obs, share_obs, actions, rewards, dones, infos, values):
        return {
            "step": step,
            "obs": obs.copy() if isinstance(obs, np.ndarray) else obs,
            "share_obs": share_obs.copy() if isinstance(share_obs, np.ndarray) else share_obs,
            "actions": actions.copy() if isinstance(actions, np.ndarray) else actions,
            "rewards": rewards.copy() if isinstance(rewards, np.ndarray) else rewards,
            "dones": dones.copy() if isinstance(dones, np.ndarray) else dones,
            "infos": infos,
            "values": values.copy() if isinstance(values, np.ndarray) else values,
        }

    def save_trajectory(self, episode, episode_trajectory):
        traj_dir = os.path.join(self.model_dir, "trajectories")
        os.makedirs(traj_dir, exist_ok=True)
        save_path = os.path.join(traj_dir, f"episode_{episode}_full_trajectory.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(episode_trajectory, f)
        print(f"成功保存第 {episode} 回合的完整环境与动作轨迹至: {save_path}")
