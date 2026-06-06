from FarmEnv.runners.share.shared_policy_runner_base import SharedPolicyRunnerBase


class Runner(SharedPolicyRunnerBase):
    def get_critic_obs_space(self):
        return self.envs.share_observation_space[0]

    def get_buffer_share_obs(self, obs, share_obs):
        return share_obs
