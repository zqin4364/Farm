import argparse
import pickle
from pathlib import Path

import numpy as np


TRACE_NAMES = [
    "req_norm",
    "alloc_norm",
    "satisfaction",
    "shortage_norm",
    "pool_drop_daily",
    "others_share_of_drop",
    "ema_shortage",
    "day_progress",
]


def summarize(name, values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        print(f"{name:28s} no finite values")
        return

    print(
        f"{name:28s} "
        f"mean={np.mean(values):9.5f} "
        f"std={np.std(values):9.5f} "
        f"min={np.min(values):9.5f} "
        f"p10={np.percentile(values, 10):9.5f} "
        f"p50={np.percentile(values, 50):9.5f} "
        f"p90={np.percentile(values, 90):9.5f} "
        f"max={np.max(values):9.5f}"
    )


def stats(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "p50": np.nan,
            "max": np.nan,
            "nonzero": np.nan,
        }

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p50": float(np.percentile(values, 50)),
        "max": float(np.max(values)),
        "nonzero": float(np.mean(np.abs(values) > 1e-6)),
    }


def format_stat(label, stat, keys=("mean", "std", "max")):
    parts = [f"{key}={stat[key]:.4f}" for key in keys]
    return f"{label}: " + ", ".join(parts)


def collect_trace_from_obs(trajectory, thread_idx, trace_dim):
    rows = []
    for step_data in trajectory:
        obs = np.asarray(step_data["obs"])
        if obs.ndim != 3:
            raise ValueError(f"Expected obs shape [threads, agents, dim], got {obs.shape}")
        rows.append(obs[thread_idx, :, -trace_dim:])
    return np.stack(rows, axis=0)


def collect_info_metrics(trajectory, thread_idx):
    req = []
    alloc = []
    satisfaction = []
    remain = []

    for step_data in trajectory:
        infos = step_data["infos"][thread_idx]
        step_req = []
        step_alloc = []
        step_sat = []

        for info in infos:
            r = float(info.get("req_water", 0.0))
            a = float(info.get("alloc_water", 0.0))
            step_req.append(r)
            step_alloc.append(a)
            step_sat.append(float(info.get("satisfaction_ratio", 1.0 if r <= 1e-6 else a / max(r, 1e-6))))

        req.append(step_req)
        alloc.append(step_alloc)
        satisfaction.append(step_sat)
        remain.append(float(infos[0].get("global_remain_water", np.nan)))

    req = np.asarray(req, dtype=np.float64)
    alloc = np.asarray(alloc, dtype=np.float64)
    satisfaction = np.asarray(satisfaction, dtype=np.float64)
    remain = np.asarray(remain, dtype=np.float64)
    pool_drop = np.maximum(0.0, np.concatenate([[0.0], remain[:-1] - remain[1:]]))

    return {
        "info_req_water": req,
        "info_alloc_water": alloc,
        "info_satisfaction": satisfaction,
        "info_total_req": req.sum(axis=1),
        "info_total_alloc": alloc.sum(axis=1),
        "info_total_shortage": np.maximum(req - alloc, 0.0).sum(axis=1),
        "info_pool_drop": pool_drop,
        "info_reward_gap_proxy_alloc_std": alloc.std(axis=1),
    }


def print_full_report(path, trajectory, trace, names, thread_idx):
    print(f"\n=== {path} ===")
    print(f"steps={len(trajectory)} thread={thread_idx}")
    print(f"trace_shape={trace.shape}")

    print("\n[actor obs tail]")
    for idx, name in enumerate(names):
        summarize(name, trace[:, :, idx])

    print("\n[info-derived]")
    info_metrics = collect_info_metrics(trajectory, thread_idx)
    for name, values in info_metrics.items():
        summarize(name, values)

    if len(names) == len(TRACE_NAMES):
        print("\n[quick checks]")
        summarize("trace_external_vs_pool_drop", trace[:, :, 5] / np.maximum(trace[:, :, 4], 1e-8))
        summarize("trace_shortage_nonzero", (trace[:, :, 3] > 1e-6).astype(np.float64))


def print_compact_report(path, trajectory, trace, names, thread_idx):
    info_metrics = collect_info_metrics(trajectory, thread_idx)
    print(f"\n{path}")
    print(f"steps={len(trajectory)} agents={trace.shape[1]} obs_tail={trace.shape[2]}")

    trace_stats = {name: stats(trace[:, :, idx]) for idx, name in enumerate(names)}
    info_stats = {name: stats(values) for name, values in info_metrics.items()}

    for name in ["satisfaction", "shortage_norm", "pool_drop_daily", "others_share_of_drop", "ema_shortage"]:
        if name in trace_stats:
            print("  " + format_stat(name, trace_stats[name]))

    print("  " + format_stat("total_shortage", info_stats["info_total_shortage"]))
    print("  " + format_stat("alloc_std", info_stats["info_reward_gap_proxy_alloc_std"]))

    warnings = []
    if "satisfaction" in trace_stats and trace_stats["satisfaction"]["std"] < 1e-3:
        warnings.append("satisfaction nearly constant")
    if "shortage_norm" in trace_stats and trace_stats["shortage_norm"]["nonzero"] < 0.05:
        warnings.append("shortage rarely appears")
    if "others_share_of_drop" in trace_stats and trace_stats["others_share_of_drop"]["std"] < 1e-3:
        warnings.append("others share nearly constant")
    if "ema_shortage" in trace_stats and trace_stats["ema_shortage"]["std"] < 1e-3:
        warnings.append("ema shortage nearly constant")

    print("  diagnosis: " + ("; ".join(warnings) if warnings else "trace has usable variation"))


def analyze_file(path, thread_idx, trace_dim, full):
    with path.open("rb") as f:
        trajectory = pickle.load(f)

    trace = collect_trace_from_obs(trajectory, thread_idx, trace_dim)
    names = TRACE_NAMES[-trace_dim:] if trace_dim <= len(TRACE_NAMES) else [f"trace_{i}" for i in range(trace_dim)]

    if full:
        print_full_report(path, trajectory, trace, names, thread_idx)
    else:
        print_compact_report(path, trajectory, trace, names, thread_idx)


def resolve_paths(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("**/*full_trajectory.pkl"))
    raise FileNotFoundError(path)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze anonymous interaction trace features saved in trajectories.")
    parser.add_argument("path", help="trajectory .pkl file or directory containing *_full_trajectory.pkl files")
    parser.add_argument("--thread-idx", type=int, default=0, help="rollout thread index to analyze")
    parser.add_argument("--trace-dim", type=int, default=8, help="number of actor obs tail dimensions used as trace")
    parser.add_argument("--limit", type=int, default=5, help="max number of trajectory files to analyze when path is a directory")
    parser.add_argument("--full", action="store_true", help="print full percentile tables instead of compact diagnosis")
    return parser.parse_args()


def main():
    args = parse_args()
    paths = resolve_paths(args.path)
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"No trajectory files found under {args.path}")

    for path in paths:
        analyze_file(path, args.thread_idx, args.trace_dim, args.full)


if __name__ == "__main__":
    main()
