import argparse
import subprocess
import sys
from pathlib import Path


COMBINATIONS = {
    "mappo_shared": {"algo": "mappo", "policy_mode": "shared"},
    "ippo_shared": {"algo": "ippo", "policy_mode": "shared"},
    "ippo_separate": {"algo": "ippo", "policy_mode": "separate"},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run short end-to-end smoke tests for FarmEnv.")
    parser.add_argument(
        "--target",
        default="all",
        choices=["all", *COMBINATIONS.keys()],
        help="which smoke-test combination to run",
    )
    parser.add_argument(
        "--base-experiment-name",
        default="smoke",
        help="prefix used for generated experiment directories",
    )
    parser.add_argument(
        "--num-env-steps",
        type=int,
        default=365,
        help="total env steps per smoke run; use one episode by default",
    )
    parser.add_argument(
        "--episode-length",
        type=int,
        default=365,
        help="episode length used for the smoke run",
    )
    parser.add_argument(
        "--data-chunk-length",
        type=int,
        default=10,
        help="time length of recurrent chunks used by PPO during the smoke run",
    )
    parser.add_argument(
        "--n-rollout-threads",
        type=int,
        default=1,
        help="number of rollout threads; keep this at 1 for fast validation",
    )
    parser.add_argument(
        "--n-eval-rollout-threads",
        type=int,
        default=1,
        help="number of eval rollout threads when --run-eval is used",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="python interpreter used to launch FarmEnv.scripts.train/eval",
    )
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="run eval after each smoke training run",
    )
    return parser.parse_args()


def get_repo_root():
    return Path(__file__).resolve().parents[2]


def build_train_cmd(args, experiment_name, combo):
    return [
        args.python,
        "-m",
        "FarmEnv.scripts.train",
        "--algo",
        combo["algo"],
        "--policy_mode",
        combo["policy_mode"],
        "--experiment_name",
        experiment_name,
        "--num_env_steps",
        str(args.num_env_steps),
        "--episode_length",
        str(args.episode_length),
        "--data_chunk_length",
        str(args.data_chunk_length),
        "--n_rollout_threads",
        str(args.n_rollout_threads),
        "--n_eval_rollout_threads",
        str(args.n_eval_rollout_threads),
    ]


def build_eval_cmd(args, experiment_name, combo):
    return [
        args.python,
        "-m",
        "FarmEnv.scripts.eval",
        "--algo",
        combo["algo"],
        "--policy_mode",
        combo["policy_mode"],
        "--experiment_name",
        experiment_name,
        "--episode_length",
        str(args.episode_length),
        "--n_eval_rollout_threads",
        str(args.n_eval_rollout_threads),
    ]


def expected_checkpoint_paths(repo_root, experiment_name, combo):
    run_dir = repo_root / "FarmEnv" / "results" / experiment_name / "farm"
    if combo["policy_mode"] == "separate":
        return run_dir, [run_dir / "actor_agent0.pt", run_dir / "critic_agent0.pt"]
    return run_dir, [run_dir / "actor.pt", run_dir / "critic.pt"]


def run_command(cmd, cwd):
    print(f"\n$ {' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=cwd)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {' '.join(cmd)}")


def run_combo(args, name, combo, repo_root):
    experiment_name = f"{args.base_experiment_name}_{name}"
    print(f"\n=== Smoke Test: {name} | experiment={experiment_name} ===")

    train_cmd = build_train_cmd(args, experiment_name, combo)
    run_command(train_cmd, repo_root)

    run_dir, checkpoints = expected_checkpoint_paths(repo_root, experiment_name, combo)
    missing = [str(path) for path in checkpoints if not path.exists()]
    if missing:
        raise RuntimeError(
            "Training finished but expected checkpoint files were not created:\n" + "\n".join(missing)
        )
    print(f"Checkpoint verification passed: {run_dir}")

    if args.run_eval:
        eval_cmd = build_eval_cmd(args, experiment_name, combo)
        run_command(eval_cmd, repo_root)
        eval_dir = run_dir / "eval_log"
        if not eval_dir.exists():
            raise RuntimeError(f"Eval finished but eval_log directory was not created: {eval_dir}")
        print(f"Eval verification passed: {eval_dir}")


def main():
    args = parse_args()
    repo_root = get_repo_root()

    selected = COMBINATIONS.items() if args.target == "all" else [(args.target, COMBINATIONS[args.target])]

    for name, combo in selected:
        run_combo(args, name, combo, repo_root)

    print("\nAll requested smoke tests passed.")


if __name__ == "__main__":
    main()
