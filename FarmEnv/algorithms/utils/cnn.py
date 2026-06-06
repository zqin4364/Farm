import torch
import torch.nn as nn
from .util import init

"""CNN Module"""
class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class CNNLayer(nn.Module):
    def __init__(self, obs_space, hidden_size, use_orthogonal, use_ReLU, kernel_size=3, stride=1):
        super(CNNLayer, self).__init__()

        active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(['tanh', 'relu'][use_ReLU])

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        input_channel = obs_space.shape[0]
        input_width = obs_space.shape[1]
        input_height = obs_space.shape[2]
        
        self.conv = nn.Sequential(
            init_(nn.Conv2d(in_channels=input_channel,
                            out_channels=hidden_size // 2,
                            kernel_size=kernel_size,
                            stride=stride)),
            active_func,
            Flatten()
        )
        
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channel, input_width, input_height)

            n_flatten = self.conv(dummy_input).shape[1]

        self.fc = nn.Sequential(
            init_(nn.Linear(n_flatten, hidden_size)),
            active_func,
            init_(nn.Linear(hidden_size, hidden_size)),
            active_func
        )

    def forward(self, x):
        x = x / 255.0
        
        x = self.conv(x)
        x = self.fc(x)

        return x

class CNNBase(nn.Module):
    def __init__(self, args, obs_space):
        super(CNNBase, self).__init__()

        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self.hidden_size = args.hidden_size

        self.cnn = CNNLayer(obs_space, self.hidden_size, self._use_orthogonal, self._use_ReLU)

    def forward(self, x):
        x = self.cnn(x)
        
        return x