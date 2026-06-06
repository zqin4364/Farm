import torch
from FarmEnv.algorithms.mappo.algorithm.actor_critic import R_Actor, R_Critic
from FarmEnv.utils.util import update_linear_schedule

class MAPPOPolicy:
    """
    MAPPO Policy class:
    Wrap actor and critic networks to compute actions and value function predictions.
    :param args: arguments containing relevant model and policy information
    :param obs_space: observation space
    :param cent_obs_space: value function input space(centralized input for mappo/decentralized input for ippo)
    :param act_space: action space
    :param device specifies the device to run(cpu/gpu)
    """
    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device('cpu')):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay

        self.obs_space = obs_space
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        self.actor = R_Actor(args, self.obs_space, self.act_space, self.device)
        self.critic = R_Critic(args, self.share_obs_space, self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=self.lr,
                                                eps=self.opti_eps,
                                                weight_decay=self.weight_decay)

        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)

    def lr_decay(self, episode, episodes):
        """Decay learning rate."""

        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks, available_actions=None, deterministic=False):
        """
        Compute actions and value function predictions for the given inputs.
        :param cent_obs: centralized input to the critic.
        :param obs: local agent input to the actor.
        :param rnn_states_actor: if actor is RNN, RNN states for actor.
        :param rnn_states_critic: if actor is RNN, RNN states for critic.
        :param masks: denotes points at which RNN states should be reset.
        :param available_actions: denotes which actions are available for reset.(if None, all actions available)
        :param deterministic: whether the action should be mode of distribution or should be sample.

        :return: values: value function predictions for the given inputs.
        :return actions: actions to take.
        :return action_log_probs: log probabilities of chosen actions.
        :return rnn_states_actor: update actor RNN states.
        :return rnn_states_critic: update critic RNN states.
        """
        actions, action_log_probs, rnn_states_actor = self.actor(obs,
                                                                 rnn_states_actor,
                                                                 masks,
                                                                 available_actions,
                                                                 deterministic)

        values, rnn_states_critic = self.critic(cent_obs,
                                                rnn_states_critic,
                                                masks)

        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic

    def get_values(self, cent_obs, rnn_states_critic, masks):
        """
        Get value function predictions for the given inputs.
        """
        values, _ = self.critic(cent_obs,rnn_states_critic,masks)
        return values

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, action, masks, available_actions=None, active_masks=None):
        """
        Get action logprobs / entropy and value function predictions for actor update.
        """
        action_log_probs, dist_entropy, water_value_pred = self.actor.evaluate_actions(obs,
                                                                                      rnn_states_actor,
                                                                                      action,
                                                                                      masks,
                                                                                      available_actions,
                                                                                      active_masks)

        values, _ = self.critic(cent_obs, rnn_states_critic, masks)

        return  values, action_log_probs, dist_entropy, water_value_pred

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False):
        action, _, rnn_states_actor = self.actor( obs,
                                                     rnn_states_actor,
                                                     masks,
                                                     available_actions,
                                                     deterministic)
        return action, rnn_states_actor
