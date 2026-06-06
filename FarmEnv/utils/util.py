import math
import torch
import numpy as np

def get_shape_from_act_space(act_space):
    if act_space.__class__.__name__ == 'Discrete':
        act_shape = 1
    elif act_space.__class__.__name__ == 'Box':
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == 'MultiBinary':
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == 'MultiDiscrete':
        act_shape = act_space.shape
    else:
        act_shape = act_space.shape.shape[0] + 1

    return act_shape

def get_shape_from_obs_space(obs_space):
    if obs_space.__class__.__name__ == 'Box':
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == 'list':
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape

def update_linear_schedule(optimizer, epoch, total_num_epochs, inital_lr):
    """Decreases the learning rate linearly."""
    lr = inital_lr - (inital_lr * epoch / float(total_num_epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def update_linear_entropy(epoch, total_num_epochs, inital_entropy):
    """Decreases the entropy coef linearly."""
    entropy = inital_entropy - (inital_entropy * epoch / float (total_num_epochs))
    return max(0.0, entropy)

def get_grad_norm(it):
    sum_gard = 0
    for x in it:
        if x.grad is None:
            continue
        sum_gard += x.grad.norm() ** 2
    return math.sqrt(sum_gard)


def huber_loss(e, d):
    a = (abs(e) <= d).float()
    b = (abs(e) > d).float()
    return a*e**2/2 + b*d*(abs(e) - d/2)


def mse_loss(e):
    return e**2/2

def check(input):
    output = torch.from_numpy(input) if type(input) == np.ndarray else input
    return output

def tile_images(img_nhwc):
    img_nhwc = np.asarray(img_nhwc)
    N, h, w, c = img_nhwc.shape
    H = int(np.ceil(np.sqrt(N)))
    W = int(np.ceil(float(N)/H))
    img_nhwc = np.array(list(img_nhwc) + [img_nhwc[0]*0 for _ in range(N, H*W)])
    img_HWhwc = img_nhwc.reshape(H, W, h, w, c)
    img_HhWwc = img_HWhwc.transpose(0, 2, 1, 3, 4)
    img_Hh_Ww_c = img_HhWwc.reshape(H*h, W*w, c)
    return img_Hh_Ww_c
