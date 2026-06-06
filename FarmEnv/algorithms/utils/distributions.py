import torch
import torch.nn as nn
import torch.nn.functional as F
from .util import init

"""
Modify standard PyTorch distributions so they to make compatible with this codebase. 
"""


#
# Standardize distribution interfaces
#

# Categorical
class FixedCategorical(torch.distributions.Categorical):
    def sample(self):
        return super().sample().unsqueeze(-1)

    def log_probs(self, actions):
        return (
            super()
            .log_prob(actions.squeeze(-1))
            .view(actions.size(0), -1)
            .sum(-1)
            .unsqueeze(-1)
        )

    def mode(self):
        return self.probs.argmax(dim=-1, keepdim=True)


# Normal
class FixedNormal(torch.distributions.Normal):
    def log_probs(self, actions):
        return super().log_prob(actions).sum(-1, keepdim=True)

    def entropy(self):
        return super().entropy().sum(-1)

    def mode(self):
        return self.mean


class FixedSquashedNormal:
    def __init__(self, mean, std, action_low, action_high, eps=1e-6):
        self.normal = FixedNormal(mean, std)
        self.action_low = action_low
        self.action_high = action_high
        self.eps = eps

    @property
    def scale(self):
        return (self.action_high - self.action_low) / 2.0

    @property
    def bias(self):
        return (self.action_high + self.action_low) / 2.0

    def _squash(self, raw_action):
        return torch.tanh(raw_action) * self.scale + self.bias

    def _unsquash(self, action):
        scale = torch.clamp(self.scale, min=self.eps)
        normalized = (action - self.bias) / scale
        normalized = torch.clamp(normalized, -1.0 + self.eps, 1.0 - self.eps)
        return torch.atanh(normalized)

    def sample(self):
        raw_action = self.normal.rsample()
        return self._squash(raw_action)

    def mode(self):
        return self._squash(self.normal.mode())

    def log_probs(self, actions):
        raw_action = self._unsquash(actions)
        log_prob = self.normal.log_prob(raw_action)
        squash_correction = torch.log(
            torch.clamp(self.scale * (1.0 - torch.tanh(raw_action).pow(2)), min=self.eps)
        )
        return (log_prob - squash_correction).sum(-1, keepdim=True)

    def entropy(self):
        raw_action = self.normal.rsample()
        squashed_action = torch.tanh(raw_action)
        correction = torch.log(
            torch.clamp(self.scale * (1.0 - squashed_action.pow(2)), min=self.eps)
        ).sum(-1)
        return self.normal.entropy() - correction


class FixedScaledBeta:
    def __init__(self, alpha, beta, action_low, action_high, eps=1e-6):
        self.beta_dist = torch.distributions.Beta(alpha, beta)
        self.action_low = action_low
        self.action_high = action_high
        self.eps = eps

    @property
    def scale(self):
        return self.action_high - self.action_low

    def _scale_action(self, unit_action):
        return unit_action * self.scale + self.action_low

    def _unscale_action(self, action):
        scale = torch.clamp(self.scale, min=self.eps)
        unit_action = (action - self.action_low) / scale
        return torch.clamp(unit_action, self.eps, 1.0 - self.eps)

    @property
    def probs(self):
        mean = self.beta_dist.mean
        return self._scale_action(mean)

    def sample(self):
        unit_action = self.beta_dist.rsample()
        return self._scale_action(unit_action)

    def mode(self):
        alpha = self.beta_dist.concentration1
        beta = self.beta_dist.concentration0
        interior_mode = (alpha - 1.0) / torch.clamp(alpha + beta - 2.0, min=self.eps)
        mean_mode = alpha / torch.clamp(alpha + beta, min=self.eps)
        unit_mode = torch.where((alpha > 1.0) & (beta > 1.0), interior_mode, mean_mode)
        unit_mode = torch.clamp(unit_mode, self.eps, 1.0 - self.eps)
        return self._scale_action(unit_mode)

    def log_probs(self, actions):
        unit_action = self._unscale_action(actions)
        log_prob = self.beta_dist.log_prob(unit_action)
        correction = torch.log(torch.clamp(self.scale, min=self.eps))
        return (log_prob - correction).sum(-1, keepdim=True)

    def entropy(self):
        correction = torch.log(torch.clamp(self.scale, min=self.eps)).sum(-1)
        return self.beta_dist.entropy().sum(-1) + correction


# Bernoulli
class FixedBernoulli(torch.distributions.Bernoulli):
    def log_probs(self, actions):
        return super().log_prob(actions).view(actions.size(0), -1).sum(-1).unsqueeze(-1)

    def entropy(self):
        return super().entropy().sum(-1)

    def mode(self):
        return torch.gt(self.probs, 0.5).float()


class Categorical(nn.Module):
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super(Categorical, self).__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.linear = init_(nn.Linear(num_inputs, num_outputs))

    def forward(self, x, available_actions=None):
        x = self.linear(x)
        if available_actions is not None:
            x[available_actions == 0] = -1e10
        return FixedCategorical(logits=x)


class DiagGaussian(nn.Module):
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super(DiagGaussian, self).__init__()

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.fc_mean = init_(nn.Linear(num_inputs, num_outputs))
        self.logstd = AddBias(torch.zeros(num_outputs))

    def forward(self, x):
        action_mean = self.fc_mean(x)

        zeros = torch.zeros_like(action_mean)
        action_logstd = self.logstd(zeros)
        return FixedNormal(action_mean, action_logstd.exp())


class SquashedDiagGaussian(nn.Module):
    def __init__(
        self,
        num_inputs,
        num_outputs,
        action_low,
        action_high,
        use_orthogonal=True,
        gain=0.01,
        init_action_ratio=0.05,
        init_std=0.1,
    ):
        super(SquashedDiagGaussian, self).__init__()

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.fc_mean = init_(nn.Linear(num_inputs, num_outputs))
        self.logstd = AddBias(torch.zeros(num_outputs))
        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32).view(1, -1))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32).view(1, -1))
        self._init_squashed_parameters(init_action_ratio, init_std)

    def _init_squashed_parameters(self, init_action_ratio, init_std):
        clipped_ratio = min(max(float(init_action_ratio), 1e-4), 1.0 - 1e-4)
        clipped_std = max(float(init_std), 1e-4)
        normalized_mean = 2.0 * clipped_ratio - 1.0
        latent_bias = torch.atanh(torch.tensor(normalized_mean, dtype=self.fc_mean.bias.dtype))

        with torch.no_grad():
            self.fc_mean.bias.fill_(latent_bias.item())
            self.logstd._bias.fill_(torch.log(torch.tensor(clipped_std, dtype=self.logstd._bias.dtype)).item())

    def forward(self, x):
        action_mean = self.fc_mean(x)
        zeros = torch.zeros_like(action_mean)
        action_logstd = self.logstd(zeros)
        return FixedSquashedNormal(
            action_mean,
            action_logstd.exp(),
            self.action_low,
            self.action_high,
        )


class BetaDist(nn.Module):
    def __init__(self, num_inputs, num_outputs, action_low, action_high, use_orthogonal=True, gain=0.01):
        super(BetaDist, self).__init__()

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.fc_alpha = init_(nn.Linear(num_inputs, num_outputs))
        self.fc_beta = init_(nn.Linear(num_inputs, num_outputs))
        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32).view(1, -1))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32).view(1, -1))

    def forward(self, x):
        alpha = F.softplus(self.fc_alpha(x)) + 1.0
        beta = F.softplus(self.fc_beta(x)) + 1.0
        return FixedScaledBeta(alpha, beta, self.action_low, self.action_high)


class Bernoulli(nn.Module):
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super(Bernoulli, self).__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.linear = init_(nn.Linear(num_inputs, num_outputs))

    def forward(self, x):
        x = self.linear(x)
        return FixedBernoulli(logits=x)


class AddBias(nn.Module):
    def __init__(self, bias):
        super(AddBias, self).__init__()
        self._bias = nn.Parameter(bias.unsqueeze(1))

    def forward(self, x):
        if x.dim() == 2:
            bias = self._bias.t().view(1, -1)
        else:
            bias = self._bias.t().view(1, -1, 1, 1)

        return x + bias
