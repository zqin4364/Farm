from pathlib import Path


def set_global_seeds(all_args):
    """Match the on-policy seed setup before creating envs or networks."""
    import os
    import random

    if all_args.cuda and all_args.cuda_deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import numpy as np
    import torch

    seed = int(all_args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if all_args.cuda and torch.cuda.is_available() and all_args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def validate_experiment_args(all_args):
    if all_args.env_variant != "farm":
        raise ValueError(f"Unsupported env_variant: {all_args.env_variant}")

    if all_args.algorithm_name == "mappo" and all_args.policy_mode != "shared":
        raise ValueError("MAPPO only supports policy_mode='shared' in the current codebase.")

    if all_args.algorithm_name == "ippo" and all_args.policy_mode not in {"shared", "separate"}:
        raise ValueError(f"Unsupported policy_mode for IPPO: {all_args.policy_mode}")


def get_project_dir():
    return Path(__file__).resolve().parents[1]


def configure_paths(all_args):
    project_dir = get_project_dir()
    all_args.save_dir = str(project_dir / "results")
    run_dir = Path(all_args.save_dir) / all_args.experiment_name / all_args.env_variant
    run_dir.mkdir(parents=True, exist_ok=True)
    all_args.run_dir = str(run_dir)
    return run_dir


def get_device(all_args):
    import torch

    if all_args.cuda and torch.cuda.is_available():
        print("Choose to use gpu")
        device = torch.device("cuda:0")
    else:
        print("Choose to use cpu")
        device = torch.device("cpu")
    torch.set_num_threads(all_args.n_training_threads)
    return device


def build_farm_env(all_args, seed):
    from FarmEnv.envs.farm import Farm

    return Farm(
        num_agents=all_args.num_agents,
        max_steps=all_args.episode_length,
        seed=seed,
        args=all_args,
    )


def make_train_env(all_args):
    from FarmEnv.envs.env_wrapper import ShareDummyVecEnv, ShareSubprocVecEnv

    def get_env_fn(rank):
        def init_env():
            seed = all_args.seed + rank * 1000
            return build_farm_env(all_args, seed)

        return init_env

    if all_args.n_rollout_threads == 1:
        return ShareDummyVecEnv([get_env_fn(0)])
    return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args):
    from FarmEnv.envs.env_wrapper import ShareDummyVecEnv, ShareSubprocVecEnv

    def get_env_fn(rank):
        def init_env():
            seed = all_args.seed * 50000 + rank * 10000
            return build_farm_env(all_args, seed)

        return init_env

    if all_args.n_eval_rollout_threads == 1:
        return ShareDummyVecEnv([get_env_fn(0)])
    return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])


def get_runner_cls(all_args):
    from FarmEnv.runners.separate.separated_runner import Runner as SeparateRunner
    from FarmEnv.runners.share.share_runner_ippo import Runner as SharedIPPORunner
    from FarmEnv.runners.share.shared_runner import Runner as SharedMAPPORunner

    if all_args.algorithm_name == "mappo":
        return SharedMAPPORunner
    if all_args.algorithm_name == "ippo" and all_args.policy_mode == "shared":
        return SharedIPPORunner
    if all_args.algorithm_name == "ippo" and all_args.policy_mode == "separate":
        return SeparateRunner
    raise ValueError(
        f"Unsupported combination: algorithm_name={all_args.algorithm_name}, "
        f"policy_mode={all_args.policy_mode}"
    )
