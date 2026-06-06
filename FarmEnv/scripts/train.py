import sys

from FarmEnv.config import get_config
from FarmEnv.scripts.common import (
    configure_paths,
    get_device,
    get_runner_cls,
    make_eval_env,
    make_train_env,
    set_global_seeds,
    validate_experiment_args,
)


def main(args):
    parser = get_config()
    all_args = parser.parse_args(args)
    validate_experiment_args(all_args)
    set_global_seeds(all_args)

    run_dir = configure_paths(all_args)
    all_args.model_dir = str(run_dir)
    print(f"Save Directory set to: {all_args.save_dir}")

    device = get_device(all_args)

    print("Creating training environments")
    envs = make_train_env(all_args)

    eval_envs = None
    if all_args.use_eval:
        print("Creating evaluation environments")
        eval_envs = make_eval_env(all_args)

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": all_args.num_agents,
        "device": device,
    }

    runner_cls = get_runner_cls(all_args)
    runner = runner_cls(config)
    print("Starting training")
    runner.run()

    envs.close()
    if eval_envs is not None:
        eval_envs.close()


if __name__ == "__main__":
    main(sys.argv[1:])
