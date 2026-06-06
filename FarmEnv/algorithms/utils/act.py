from .distributions import Bernoulli, BetaDist, Categorical, DiagGaussian, SquashedDiagGaussian
import torch
import torch.nn as nn

class ACTLayer(nn.Module):
    """
    MLP Module to compute actions
    """

    def __init__(self, action_space, input_dim, use_orthogonal, gain, args=None):
        super(ACTLayer, self).__init__()
        self.mixed_action = False
        self.multi_discrete = False
        self.mujoco_box = False
        self.action_type = action_space.__class__.__name__

        if action_space.__class__.__name__ == 'Discrete':
            action_dim = action_space.n
            self.action_out = Categorical(input_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == 'Box':
            self.mujoco_box = True
            action_dim = action_space.shape[0]
            box_action_dist = getattr(args, "box_action_dist", "beta")
            if box_action_dist == "beta":
                self.action_out = BetaDist(
                    input_dim,
                    action_dim,
                    action_space.low,
                    action_space.high,
                    use_orthogonal,
                    gain,
                )
            elif box_action_dist == "squashed_gaussian":
                self.action_out = SquashedDiagGaussian(
                    input_dim,
                    action_dim,
                    action_space.low,
                    action_space.high,
                    use_orthogonal,
                    gain,
                    init_action_ratio=getattr(args, "squash_init_action_ratio", 0.05),
                    init_std=getattr(args, "squash_init_std", 0.1),
                )
            else:
                self.action_out = DiagGaussian(input_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == 'MultiBinary':
            action_dim = action_space.shape[0]
            self.action_out = Bernoulli(input_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == 'MultiDiscrete':
            self.multi_discrete = True
            action_dims = action_space.high - action_space.low + 1
            self.action_outs = []
            for action_dim in action_dims:
                self.action_outs.append(Categorical(input_dim, action_dim, use_orthogonal, gain))
            self.action_outs = nn.ModuleList(self.action_outs)
        #discrete + continous
        else:
            self.mixed_action = True
            continous_dim = action_space[0].shape[0]
            discrete_dim = action_space[1].n
            self.action_outs = nn.ModuleList([DiagGaussian(input_dim, continous_dim, use_orthogonal, gain),
            Categorical(input_dim, discrete_dim, use_orthogonal, gain)])

    def forward(self, x, available_actions=None, deterministic=False):
        """
        Compute actions and action logprobs from given input.
        :param x: input of network.
        :param available_actions: denotes which actions are available to agent.
        :param deterministic: whether to sample from action distribution or return the mode.
        :return actions: actions to take.
        :return action_log_probs: log probabilities of taking actions.
        """

        if self.mixed_action:
            actions = []
            action_log_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action = action_logit.mode() if deterministic else action_logit.sample()
                action_log_prob = action_logit.log_prob(action)
                actions.append(action)
                action_log_probs.append(action_log_prob)

            actions = torch.cat(actions, dim=-1)
            action_log_probs = torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True)

        elif self.multi_discrete:
            actions = []
            action_log_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action = action_logit.mode() if deterministic else action_logit.sample()
                action_log_prob = action_logit.log_probs(action)
                actions.append(action)
                action_log_probs.append(action_log_prob)

            actions = torch.cat(actions, dim=-1)
            action_log_probs = torch.cat(action_log_probs, -1)

        elif self.mujoco_box:
            action_logit = self.action_out(x)
            actions = action_logit.mode() if deterministic else action_logit.sample()
            action_log_probs = action_logit.log_probs(actions)

        else:
            action_logit = self.action_out(x, available_actions)
            actions = action_logit.mode() if deterministic else action_logit.sample()
            action_log_probs = action_logit.log_probs(actions)

        return actions, action_log_probs

    def get_probs(self, x, available_actions=None):
        """
        Compute action probabilities from inputs.
        :param x: input for network.
        :param available_actions: denotes which actions are available to agent.
        :return action_probs
        """
        if self.mixed_action or self.multi_discrete:
            action_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action_prob = action_logit.probs
                action_probs.append(action_prob)
            action_probs = torch.cat(action_probs, -1)
        else:
            action_logits = self.action_out(x, available_actions)
            action_probs = action_logits.probs

        return action_probs

    def evaluate_actions(self, x, action, available_actions=None, active_masks=None):
        """
        Compute log probability and entropy of given actions.
        :param x: input of network.
        :param action: actions whose entropy and log probability to evaluate.
        :param available_actions: denotes which actions are available to agent.
        :param active_masks: denotes whether an aagent is active or dead.
        :return action_log_probs: log probabilities of the input actions.
        return dist_entropy: action distribution entropy for the given inputs.
        """

        if self.mixed_action:
            #hard code to split continous and discrete
            a, b = action.split((2,1), -1)
            b = b.long()
            action = [a, b]
            action_log_probs = []
            dist_entropy = []
            for action_out, act in zip(self.action_outs, action):
                action_logit = action_out(x)
                action_log_probs.append(action_logit.log_prob(act))
                if active_masks is not None:
                    if len(action_logit.entropy().shape) == len(active_masks.shape):
                        dist_entropy.append((action_logit.entropy() * active_masks).sum() / active_masks.sum())
                    else:
                        dist_entropy.append((action_logit.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum())
                else:
                    dist_entropy.append(action_logit.entropy().mean())

            action_log_probs = torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True)
            dist_entropy = (dist_entropy[0] + dist_entropy[1]) / 2

        elif self.multi_discrete:
            action = torch.transpose(action, 0, 1)
            action_log_probs = []
            dist_entropy = []
            for action_out, act in zip(self.action_outs, action):
                action_logit = action_out(x)
                action_log_probs.append(action_logit.log_probs(act))
                if active_masks is not None:
                    dist_entropy.append((action_logit.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum())
                else:
                    dist_entropy.append(action_logit.entropy().mean())

            #could be wrong ! ! !
            action_log_probs = torch.cat(action_log_probs, -1)
            dist_entropy = sum(dist_entropy) / len(dist_entropy)

        elif self.mujoco_box:
            action_logits = self.action_out(x)
            action_log_probs = action_logits.log_probs(action)
            if active_masks is not None:
                dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
            else:
                dist_entropy = action_logits.entropy().mean()

        else:
            action_logits = self.action_out(x, available_actions)
            action_log_probs = action_logits.log_probs(action)
            if active_masks is not None:
                dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
            else:
                dist_entropy = action_logits.entropy().mean()

        return action_log_probs, dist_entropy



