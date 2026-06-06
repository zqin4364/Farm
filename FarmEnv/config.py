import argparse

def get_config():
    """
    Init Parameters.

    :return:
    """
    parser = argparse.ArgumentParser(
        description='Farm Environment', formatter_class=argparse.RawTextHelpFormatter
    )

    #prepare Parameters
    parser.add_argument("--algorithm_name", type=str,
                        default="mappo", choices=["mappo", "ippo", "maddpg"])
    parser.add_argument("--algo", dest="algorithm_name", type=str,
                        choices=["mappo", "ippo", "maddpg"],
                        help="alias of --algorithm_name")

    #parser.add_argument("--env_name", type=str, default='FarmEnv-v0', help='choice the experiment environment.')
    parser.add_argument("--seed", type=int,default=42,
                        help='random seed for numpy/torch.')
    parser.add_argument("--cuda", action="store_true", default=False,
                        help="by default is false, will use cpu, else use gpu.")
    parser.add_argument("--cuda_deterministic", action="store_true", default=False,
                        help="by default, bypass such function, else make sure random seed effective.")
    parser.add_argument("--n_training_threads", type=int, default=1,
                        help="number of torch threads for training.")
    parser.add_argument("--n_rollout_threads", type=int, default=32,
                        help="number of parallel env for training rollout.")
    parser.add_argument("--n_eval_rollout_threads", type=int, default=1,
                        help="number of parallel env for evaluating rollout.")
    parser.add_argument("--n_render_rollout_threads", type=int, default=1,
                        help="number of parallel env for rendering rollout.")
    parser.add_argument("--num_env_steps", type=int, default=10e6,
                        help="number of env steps.")

    #env Parameters
    parser.add_argument("--env_name", type=str, default="Single_Env_v0",
                        help="specify the name of environment")
    parser.add_argument("--env_variant", type=str, default="farm",
                        choices=["farm"], help="which environment implementation to run")
    parser.add_argument("--use_obs_instead_of_state", action="store_true",
                        default=False, help="whether to use global observation or concatenated obs.")

    #reply buffer parameters
    parser.add_argument("--episode_length", type=int, default=365,
                        help="maximum episode length for buffer.")

    #network parameters
    parser.add_argument("--share_policy", action="store_false", default=True,
                        help="whether to use shared policy.")
    parser.add_argument("--policy_mode", type=str, default="shared",
                        choices=["shared", "separate"],
                        help="shared uses one policy for all agents, separate uses one policy per agent.")
    parser.add_argument("--use_centralized_V", action="store_false", default=True,
                        help="whether to use centralized value function.")
    parser.add_argument("--stacked_frames", type=int, default=1,
                        help="number of past observation frames to stack.")
    parser.add_argument("--use_stacked_frames", action="store_true", default=False,
                        help="whether to use stacked frames.")
    parser.add_argument("--hidden_size", type=int, default=64,
                        help="dimension of hidden layers for actor/critic networks.")
    parser.add_argument("--layer_N", type=int, default=1,
                        help="number of hidden layers ofr actor/critic networks.")
    parser.add_argument("--use_ReLU", action="store_false", default=True,
                        help="whether to use ReLU activation.")
    parser.add_argument("--use_popart", action="store_true", default=False,
                        help="by default False, use PopArt to normalize rewards.")
    parser.add_argument("--use_valuenorm", action="store_false", default=True,
                        help="by default True, use running mean and std to normalize rewards.")
    parser.add_argument("--use_feature_normalization", action="store_false", default=True,
                        help="whether to apply layernorm to the inputs.")
    parser.add_argument("--use_orthogonal", action="store_false", default=True,
                        help="whether to use orthogonal initialization for weights and 0 initialization for biases.")
    parser.add_argument("--gain", type=float, default=0.01,
                        help="the gain of last action layer.")
    parser.add_argument("--box_action_dist", type=str, default="beta",
                        choices=["beta", "squashed_gaussian", "gaussian"],
                        help="distribution used for Box action spaces.")
    parser.add_argument("--squash_init_action_ratio", type=float, default=0.05,
                        help="initial action ratio in [0, 1] for squashed Gaussian Box actions.")
    parser.add_argument("--squash_init_std", type=float, default=0.1,
                        help="initial latent std for squashed Gaussian Box actions.")

    #recurrent parameters
    parser.add_argument("--use_naive_recurrent_policy", action="store_true", default=False,
                        help="whether to use naive recurrent policy.")
    parser.add_argument("--use_recurrent_policy", action="store_false", default=True,
                        help="whether to use recurrent policy.")
    parser.add_argument("--recurrent_N", type=int, default=1,
                        help="number of recurrent layers.")
    parser.add_argument("--data_chunk_length", type=int, default=10,
                        help="time length of chunks used to train a recurrent policy.")

    #optimizer parameters
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="learning rate(default: 5e4)")
    parser.add_argument("--critic_lr", type=float, default=5e-4,
                        help="critic learning rate(default: 5e4)")
    parser.add_argument("--opti_eps", type=float, default=1e-5,
                        help="RMSprop optimizer epsilon(default: 1e-5)")
    parser.add_argument("--weight_decay", type= float, default=0.0)

    # ppo parameters
    parser.add_argument("--ppo_epoch", type=int, default=15,
                        help='number of ppo epochs (default: 15)')
    parser.add_argument("--use_clipped_value_loss",
                        action='store_false', default=True,
                        help="by default, clip loss value. If set, do not clip loss value.")
    parser.add_argument("--clip_param", type=float, default=0.2,
                        help='ppo clip parameter (default: 0.2)')
    parser.add_argument("--num_mini_batch", type=int, default=1,
                        help='number of batches for ppo (default: 1)')
    parser.add_argument("--entropy_coef", type=float, default=0.002,
                        help='entropy term coefficient (default: 0.002; reduced for squashed Gaussian Box actions)')
    parser.add_argument("--value_loss_coef", type=float,
                        default=1, help='value loss coefficient (default: 0.5)')
    parser.add_argument("--use_max_grad_norm",
                        action='store_false', default=True,
                        help="by default, use max norm of gradients. If set, do not use.")
    parser.add_argument("--max_grad_norm", type=float, default=10.0,
                        help='max norm of gradients (default: 0.5)')
    parser.add_argument("--use_gae", action='store_false',
                        default=True, help='use generalized advantage estimation')
    parser.add_argument("--gamma", type=float, default=0.99,
                        help='discount factor for rewards (default: 0.99)')
    parser.add_argument("--gae_lambda", type=float, default=0.95,
                        help='gae lambda parameter (default: 0.95)')
    parser.add_argument("--use_proper_time_limits", action='store_true',
                        default=False, help='compute returns taking into account time limits')
    parser.add_argument("--use_huber_loss", action='store_false', default=True,
                        help="by default, use huber loss. If set, do not use huber loss.")
    parser.add_argument("--use_value_active_masks",
                        action='store_false', default=True,
                        help="by default True, whether to mask useless data in value loss.")
    parser.add_argument("--use_policy_active_masks",
                        action='store_false', default=True,
                        help="by default True, whether to mask useless data in policy loss.")
    parser.add_argument("--huber_delta", type=float, default=10.0, help=" coefficience of huber loss.")
    parser.add_argument("--use_water_value_aux", action="store_true", default=False,
                        help="deprecated experimental actor auxiliary head for marginal water value prediction.")
    parser.add_argument("--water_value_aux_coef", type=float, default=0.05,
                        help="coefficient for actor water value auxiliary loss.")
    parser.add_argument("--water_value_eps", type=float, default=1e-3,
                        help="epsilon used in reward-aligned marginal water value target denominator.")
    parser.add_argument("--water_value_need_bias", type=float, default=0.5,
                        help="base productivity weight in water value target: productivity * (bias + water_need).")
    parser.add_argument("--use_water_value_advantage", action="store_true", default=False,
                        help="weight PPO advantages by normalized marginal water value targets.")
    parser.add_argument("--water_value_advantage_alpha", type=float, default=0.5,
                        help="strength for water-value-weighted PPO advantages.")
    parser.add_argument("--water_value_advantage_max", type=float, default=2.0,
                        help="maximum multiplicative advantage weight.")

    # run parameters
    parser.add_argument("--use_linear_lr_decay", action='store_true',
                        default=False, help='use a linear schedule on the learning rate')
    parser.add_argument("--use_linear_entropy_decay", action='store_true',
                        default=False, help='use a linear schedule on the entropy coef')
    # save parameters
    parser.add_argument("--save_interval", type=int, default=1, help="time duration between contiunous twice models saving.")

    # log parameters
    parser.add_argument("--log_interval", type=int, default=5, help="time duration between contiunous twice log printing.")

    # eval parameters
    parser.add_argument("--use_eval", action='store_true', default=False, help="by default, do not start evaluation. If set`, start evaluation alongside with training.")
    parser.add_argument("--eval_interval", type=int, default=25, help="time duration between contiunous twice evaluation progress.")
    parser.add_argument("--eval_episodes", type=int, default=32, help="number of episodes of a single evaluation.")

    # render parameters
    parser.add_argument("--save_gifs", action='store_true', default=False, help="by default, do not save render video. If set, save video.")
    parser.add_argument("--use_render", action='store_true', default=False, help="by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.")
    parser.add_argument("--render_episodes", type=int, default=5, help="the number of episodes to render a given env")
    parser.add_argument("--ifi", type=float, default=0.1, help="the play interval of each rendered image in saved video.")

    # pretrained parameters
    parser.add_argument("--model_dir", type=str, default=None, help="by default None. set the path to pretrained model.")
    
    # add for transformer
    parser.add_argument("--encode_state", action='store_true', default=False)
    parser.add_argument("--n_block", type=int, default=1)
    parser.add_argument("--n_embd", type=int, default=64)
    parser.add_argument("--n_head", type=int, default=1)
    parser.add_argument("--dec_actor", action='store_true', default=False)
    parser.add_argument("--share_actor", action='store_true', default=False)

    # add for online multi-task
    parser.add_argument("--train_maps", type=str, nargs='+', default=None)
    parser.add_argument("--eval_maps", type=str, nargs='+', default=None)

    parser.add_argument("--experiment_name", type=str, default="check", help="实验名称")
    parser.add_argument("--save_dir", type=str, default="./results", 
                    help="directory to save the results")
    parser.add_argument("--num_agents", type=int, default=2, help="number of agents")
    parser.add_argument("--use_agent_soil_heterogeneity", action="store_true", default=False,
                        help="use per-agent soil configs from region_config['agent_soils'] when available.")
    parser.add_argument("--use_agent_crop_heterogeneity", action="store_true", default=False,
                        help="use per-agent crop configs from region_config['agent_crops'] when available.")
    parser.add_argument("--use_water_budget_schedule", action="store_true", default=False,
                        help="release total water_pool according to region_config['farm']['water_budget_schedule'].")
    
    return parser

