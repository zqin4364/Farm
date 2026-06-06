import sys
from pathlib import Path

from FarmEnv.config import get_config
from FarmEnv.scripts.common import (
    configure_paths,
    get_device,
    get_runner_cls,
    make_eval_env,
    set_global_seeds,
    validate_experiment_args,
)


def load_eval_weights(runner, all_args, device):
    import torch

    run_dir = Path(all_args.run_dir)
    if all_args.policy_mode == "shared":
        model_path = run_dir / "actor.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Model weight file not found: {model_path}")
        print(f"\nLoading pre-trained actor weights from: {model_path}")
        runner.trainer.policy.actor.load_state_dict(torch.load(str(model_path), map_location=device))
        return

    missing = []
    for agent_id in range(all_args.num_agents):
        model_path = run_dir / f"actor_agent{agent_id}.pt"
        if not model_path.exists():
            missing.append(str(model_path))
            continue
        print(f"\nLoading pre-trained actor weights from: {model_path}")
        runner.trainers[agent_id].policy.actor.load_state_dict(
            torch.load(str(model_path), map_location=device)
        )
    if missing:
        raise FileNotFoundError("Missing separate-policy actor weights:\n" + "\n".join(missing))


def main(args):
    parser = get_config()
    all_args = parser.parse_args(args)
    all_args.use_eval = True
    validate_experiment_args(all_args)
    set_global_seeds(all_args)

    run_dir = configure_paths(all_args)
    eval_dir = run_dir / "eval_log"
    eval_dir.mkdir(parents=True, exist_ok=True)
    all_args.model_dir = str(eval_dir)
    print(f"Save Directory: {all_args.save_dir}")

    device = get_device(all_args)

    print(f"Creating evaluation environments (Threads: {all_args.n_eval_rollout_threads})")
    eval_envs = make_eval_env(all_args)

    config = {
        "all_args": all_args,
        "envs": eval_envs,
        "eval_envs": eval_envs,
        "num_agents": all_args.num_agents,
        "device": device,
    }

    runner_cls = get_runner_cls(all_args)
    runner = runner_cls(config)
    load_eval_weights(runner, all_args, device)

    eval_batch = 10
    print(
        f"\nStarting evaluation(deterministic=True) | "
        f"Total episodes {eval_batch * all_args.n_eval_rollout_threads}\n"
    )

    for i in range(eval_batch):
        eval_episodes = (i + 1) * all_args.n_eval_rollout_threads
        print(f"testing {i + 1}/{eval_batch} batch | accumulate {eval_episodes} episode")
        runner.eval(total_num_steps=eval_episodes)

    print("Successful evaluation!")
    eval_envs.close()


if __name__ == "__main__":
    main(sys.argv[1:])
