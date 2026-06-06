import torch
import torch.nn as nn
from FarmEnv.algorithms.utils.util import init, check
from FarmEnv.algorithms.utils.cnn import CNNBase
from FarmEnv.algorithms.utils.rnn import RNNLayer
from FarmEnv.algorithms.utils.mlp import MLPBase
from FarmEnv.algorithms.utils.act import ACTLayer
from FarmEnv.algorithms.utils.popart import PopArt
from FarmEnv.utils.util import get_shape_from_obs_space

class R_Actor(nn.Module):
    def __init__(self, args, obs_space, action_space, device=torch.device('cpu')):
        """Actor network for mappo, outputs actions given observation."""
        super(R_Actor, self).__init__()
        self.hidden_size = args.hidden_size

        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_water_value_aux = getattr(args, "use_water_value_aux", False)
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        obs_shape = get_shape_from_obs_space(obs_space)
        base = CNNBase if len(obs_shape) == 3 else MLPBase
        self.base = base(args, obs_space)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain, args)
        if self._use_water_value_aux:
            def init_(m, gain=1.0):
                return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

            self.water_value_head = nn.Sequential(
                init_(nn.Linear(self.hidden_size, self.hidden_size)),
                nn.ReLU(),
                init_(nn.Linear(self.hidden_size, 1), gain=1.0),
            )
        else:
            self.water_value_head = None
        self.to(device)
        self.algo = args.algorithm_name

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        "Compute actions from given inputs"
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)

        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        """Compute log probability and entropy of given action"""
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features,
                                                  action,
                                                  available_actions,
                                                  active_masks if self._use_policy_active_masks else None)
        water_value_pred = self.water_value_head(actor_features) if self.water_value_head is not None else None

        return action_log_probs, dist_entropy, water_value_pred

class R_Critic(nn.Module):
    """Critic network for mappo, outputs value function prediction given centralized input or local observations."""
    def __init__(self, args, cent_obs_space, device=torch.device('cpu')):
        super(R_Critic, self).__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        base = CNNBase if len(cent_obs_shape) == 3 else MLPBase
        self.base = base(args, cent_obs_space)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks):
        "Compute actions(values) from the given inputs"
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        critic_feature = self.base(cent_obs)
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            critic_feature, rnn_states = self.rnn(critic_feature, rnn_states, masks)
        values = self.v_out(critic_feature)

        return values, rnn_states
