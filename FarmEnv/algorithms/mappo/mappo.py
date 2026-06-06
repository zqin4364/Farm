import numpy as np
import torch
import torch.nn as nn
from FarmEnv.utils.util import get_grad_norm, mse_loss, huber_loss
from FarmEnv.utils.valuenorm import ValueNorm
from FarmEnv.algorithms.utils.util import check

class MAPPO():
    """Trainer class for MAPPO to update policy."""
    def __init__(self, args, policy, device=torch.device('cpu')):

        self.device = device
        self.policy = policy
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        self.huber_delta = args.huber_delta
        self._use_water_value_aux = getattr(args, "use_water_value_aux", False)
        self.water_value_aux_coef = getattr(args, "water_value_aux_coef", 0.0)
        self._use_water_value_advantage = getattr(args, "use_water_value_advantage", False)
        self.water_value_advantage_alpha = getattr(args, "water_value_advantage_alpha", 0.5)
        self.water_value_advantage_max = getattr(args, "water_value_advantage_max", 2.0)

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks

        assert (self._use_popart and self._use_valuenorm) == False, ("self._use_popart and self._use_valuenorm can not be set True simultaneously.")

        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        """
        Calculate value function loss.
        :param values: value function predictions.
        :param value_preds_batch: 'old' value function predictions from data batch.(used for clip loss)
        :param return_batch: reward to go returns.
        :param active_masks_batch: denotes if agent is active or dead at a given timestep.

        :return value_loss: value function loss.
        """
        value_preds_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
        if self._use_popart or self._use_valuenorm:
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_preds_clipped
            error_original = self.value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_preds_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_clipped, value_loss_original)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample, update_actor=True):
        """
        Update actor and critic networks.
        :param sample: contains data batch with which to update networks.
        :param update_actor: whether to update actor network or not.

        :return: value_loss: value function loss.
        :return critic_grad_norm: gradient norm from critic update.
        :return policy_loss: actor loss value
        :return dist_entropy: action entropies.
        :return actor_grad_norm: gradient norm from actor update.
        :return imp_weights: importance sampling weights.
        """

        water_value_targets_batch = None
        if len(sample) == 12:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample
        elif len(sample) >= 13:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, water_value_targets_batch = sample[:13]
        else:
            raise ValueError(f"Unexpected PPO sample size: {len(sample)}")

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        if water_value_targets_batch is not None:
            water_value_targets_batch = check(water_value_targets_batch).to(**self.tpdv)

        advantage_weights = torch.ones_like(adv_targ)
        if self._use_water_value_advantage and water_value_targets_batch is not None:
            valid_targets = water_value_targets_batch
            if self._use_policy_active_masks:
                valid_mask = active_masks_batch > 0.0
                valid_targets = water_value_targets_batch[valid_mask]
            if valid_targets.numel() > 1:
                target_mean = valid_targets.mean()
                target_std = valid_targets.std(unbiased=False).clamp_min(1e-6)
                normalized_water_value = (water_value_targets_batch - target_mean) / target_std
                positive_water_value = torch.clamp(normalized_water_value, min=0.0)
                advantage_weights = 1.0 + self.water_value_advantage_alpha * positive_water_value
                advantage_weights = torch.clamp(advantage_weights, max=self.water_value_advantage_max)
                adv_targ = adv_targ * advantage_weights

        values, action_log_probs, dist_entropy, water_value_pred = self.policy.evaluate_actions(share_obs_batch,
                                                                                                obs_batch,
                                                                                                rnn_states_batch,
                                                                                                rnn_states_critic_batch,
                                                                                                actions_batch,
                                                                                                masks_batch,
                                                                                                available_actions_batch,
                                                                                                active_masks_batch)

        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = imp_weights *  adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        if self._use_policy_active_masks:
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2),
                                                       dim=-1,
                                                       keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        policy_loss = policy_action_loss
        water_value_loss = torch.tensor(0.0, device=self.device)
        if self._use_water_value_aux and water_value_pred is not None and water_value_targets_batch is not None:
            water_value_error = (water_value_pred - water_value_targets_batch) ** 2
            if self._use_policy_active_masks:
                water_value_loss = (water_value_error * active_masks_batch).sum() / active_masks_batch.sum()
            else:
                water_value_loss = water_value_error.mean()

        self.policy.actor_optimizer.zero_grad()

        if update_actor:
            (policy_loss - dist_entropy * self.entropy_coef
             + self.water_value_aux_coef * water_value_loss).backward()

        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_grad_norm(self.policy.actor.parameters())

        self.policy.actor_optimizer.step()

        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)

        self.policy.critic_optimizer.zero_grad()

        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_grad_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights, water_value_loss, advantage_weights

    def train(self, buffer, update_actor=True):
        """
        Perform a training update using minibatch GD.
        :param buffer: buffer containing training data.
        :param update_actor: whether to update actor network.
        :return train_info: contains information regarding training update.
        """
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        train_info = {}

        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['dist_entropy'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['ratio'] = 0
        train_info['water_value_loss'] = 0
        train_info['water_value_advantage_weight'] = 0

        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)

            for sample in data_generator:
                value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights, water_value_loss, advantage_weights \
                    = self.ppo_update(sample, update_actor)

                train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                train_info['dist_entropy'] += dist_entropy.item()
                train_info['actor_grad_norm'] += actor_grad_norm
                train_info['critic_grad_norm'] += critic_grad_norm
                train_info['ratio'] += imp_weights.mean()
                train_info['water_value_loss'] += water_value_loss.item()
                train_info['water_value_advantage_weight'] += advantage_weights.mean().item()

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates

        return train_info

    def prep_training(self):
        self.policy.actor.train()
        self.policy.critic.train()

    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.critic.eval()
