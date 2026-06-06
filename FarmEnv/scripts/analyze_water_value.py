import argparse
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def finite(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return values[np.isfinite(values)]


def stat(values):
    values = finite(values)
    if values.size == 0:
        return {"mean": np.nan, "std": np.nan, "p50": np.nan, "p90": np.nan, "max": np.nan, "n": 0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
        "n": int(values.size),
    }


def fmt(label, values):
    s = stat(values)
    return (
        f"{label:24s} "
        f"mean={s['mean']:9.4f} std={s['std']:9.4f} "
        f"p50={s['p50']:9.4f} p90={s['p90']:9.4f} "
        f"max={s['max']:9.4f} n={s['n']}"
    )


def safe_div(num, den, eps=1e-6):
    return np.asarray(num, dtype=np.float64) / np.maximum(np.asarray(den, dtype=np.float64), eps)


def collect_rows(trajectory, thread_idx, need_bias):
    rows = []
    for step_data in trajectory:
        step = int(step_data.get("step", len(rows)))
        infos = step_data["infos"][thread_idx]

        for agent_id, info in enumerate(infos):
            alloc = float(info.get("alloc_water", info.get("allocated_w", 0.0)))
            req = float(info.get("req_water", 0.0))
            growth_reward = float(info.get("growth_reward", info.get("growth_daily", 0.0)))
            net_reward = float(info.get("net_reward", info.get("individual_reward", 0.0)))
            demand = float(info.get("demand_water", 0.0))
            deficit = float(info.get("irrigation_deficit", 0.0))
            stress = float(info.get("resource_stress", 1.0))
            soil_water = float(info.get("soil_water_level", 0.0))
            temp_eff = float(info.get("temp_eff", 0.0))
            stage_potential = float(info.get("stage_potential_production", 0.0))
            stage = str(info.get("stage", "unknown"))
            water_satisfaction = np.clip(stress, 0.0, 1.0)
            water_deficit_ratio = 1.0 - water_satisfaction
            water_productivity = max(0.0, stage_potential) * np.clip(temp_eff, 0.0, 1.0) / max(demand, 1e-6)
            reward_aligned_value = water_productivity * (need_bias + water_deficit_ratio)

            rows.append(
                {
                    "step": step,
                    "agent_id": agent_id,
                    "stage": stage,
                    "alloc": alloc,
                    "req": req,
                    "growth_reward": growth_reward,
                    "net_reward": net_reward,
                    "demand": demand,
                    "deficit": deficit,
                    "stress": stress,
                    "soil_water": soil_water,
                    "temp_eff": temp_eff,
                    "stage_potential": stage_potential,
                    "water_productivity": float(water_productivity),
                    "reward_aligned_value": float(reward_aligned_value),
                    "growth_per_alloc": float(safe_div(growth_reward, alloc)),
                    "net_per_alloc": float(safe_div(net_reward, alloc)),
                    "alloc_gap": max(0.0, req - alloc),
                }
            )
    return rows


def load_rows(path, thread_idx, need_bias):
    with path.open("rb") as f:
        trajectory = pickle.load(f)

    rows = collect_rows(trajectory, thread_idx, need_bias)
    for row in rows:
        row["trajectory"] = str(path)
    return rows, len(trajectory)


def rows_to_arrays(rows):
    keys = [
        "step",
        "agent_id",
        "alloc",
        "req",
        "growth_reward",
        "net_reward",
        "demand",
        "deficit",
        "stress",
        "soil_water",
        "temp_eff",
        "stage_potential",
        "water_productivity",
        "reward_aligned_value",
        "growth_per_alloc",
        "net_per_alloc",
        "alloc_gap",
    ]
    arrays = {key: np.asarray([row[key] for row in rows], dtype=np.float64) for key in keys}
    arrays["stage"] = np.asarray([row["stage"] for row in rows], dtype=object)
    return arrays


def corr(x, y):
    x = finite(x)
    y = finite(y)
    n = min(x.size, y.size)
    if n < 2:
        return np.nan
    x = x[:n]
    y = y[:n]
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def stage_report(rows, min_alloc):
    by_stage = defaultdict(list)
    for row in rows:
        by_stage[row["stage"]].append(row)

    print("\n[stage water value]")
    for stage in sorted(by_stage):
        stage_rows = by_stage[stage]
        productive = [row for row in stage_rows if row["alloc"] >= min_alloc]
        alloc = [row["alloc"] for row in stage_rows]
        demand = [row["demand"] for row in stage_rows]
        deficit = [row["deficit"] for row in stage_rows]
        growth_per_alloc = [row["growth_per_alloc"] for row in productive]
        reward_aligned_value = [row["reward_aligned_value"] for row in stage_rows]
        growth = [row["growth_reward"] for row in stage_rows]

        print(
            f"{stage:12s} "
            f"n={len(stage_rows):4d} "
            f"alloc_mean={np.mean(alloc):8.3f} "
            f"demand_mean={np.mean(demand):8.3f} "
            f"deficit_mean={np.mean(deficit):8.3f} "
            f"growth_mean={np.mean(growth):8.3f} "
            f"reward_value={np.mean(reward_aligned_value):8.3f} "
            f"growth/alloc={np.mean(growth_per_alloc) if growth_per_alloc else np.nan:8.3f}"
        )


def agent_report(rows):
    by_agent = defaultdict(list)
    for row in rows:
        by_agent[int(row["agent_id"])].append(row)

    print("\n[agent summary]")
    for agent_id in sorted(by_agent):
        agent_rows = by_agent[agent_id]
        alloc = [row["alloc"] for row in agent_rows]
        growth = [row["growth_reward"] for row in agent_rows]
        net = [row["net_reward"] for row in agent_rows]
        deficit = [row["deficit"] for row in agent_rows]
        print(
            f"agent_{agent_id:<3d} "
            f"alloc_sum={np.sum(alloc):9.3f} "
            f"growth_sum={np.sum(growth):9.3f} "
            f"net_sum={np.sum(net):9.3f} "
            f"deficit_sum={np.sum(deficit):9.3f}"
        )


def episode_report(episode_summaries):
    print("\n[episode-level mean +/- std]")
    keys = [
        ("net_sum", "net_sum"),
        ("alloc_sum", "alloc_sum"),
        ("deficit_sum", "deficit_sum"),
        ("corr_alloc_value", "corr(alloc,value)"),
        ("corr_alloc_reward_value", "corr(alloc,reward_value)"),
        ("high_value_alloc_mean", "high_value_alloc"),
        ("low_value_alloc_mean", "low_value_alloc"),
        ("high_reward_value_alloc_mean", "high_reward_value_alloc"),
        ("low_reward_value_alloc_mean", "low_reward_value_alloc"),
    ]
    for key, label in keys:
        values = finite([summary[key] for summary in episode_summaries if key in summary])
        if values.size == 0:
            continue
        print(f"{label:20s} mean={np.mean(values):9.4f} std={np.std(values):9.4f} n={values.size}")


def opportunity_report(arrays, min_alloc):
    has_alloc = arrays["alloc"] >= min_alloc
    productivity = arrays["growth_per_alloc"][has_alloc]
    alloc = arrays["alloc"][has_alloc]
    demand = arrays["demand"][has_alloc]
    stress = arrays["stress"][has_alloc]
    deficit = arrays["deficit"][has_alloc]
    reward_value = arrays["reward_aligned_value"]
    reward_value_with_alloc = reward_value[has_alloc]

    print("\n[allocation alignment]")
    print(f"corr(alloc, growth_per_alloc)={corr(alloc, productivity): .4f}")
    print(f"corr(alloc, reward_value)    ={corr(arrays['alloc'], reward_value): .4f}")
    print(f"corr(alloc, demand)          ={corr(arrays['alloc'], arrays['demand']): .4f}")
    print(f"corr(alloc, stress)          ={corr(arrays['alloc'], arrays['stress']): .4f}")
    print(f"corr(deficit, growth/alloc)  ={corr(deficit, productivity): .4f}")

    if productivity.size:
        high_value = productivity >= np.percentile(productivity, 75)
        low_value = productivity <= np.percentile(productivity, 25)
        print(
            "high_value_alloc_mean="
            f"{np.mean(alloc[high_value]):.4f} "
            "low_value_alloc_mean="
            f"{np.mean(alloc[low_value]):.4f}"
        )

    if reward_value.size:
        high_reward_value = reward_value >= np.percentile(reward_value, 75)
        low_reward_value = reward_value <= np.percentile(reward_value, 25)
        print(
            "high_reward_value_alloc_mean="
            f"{np.mean(arrays['alloc'][high_reward_value]):.4f} "
            "low_reward_value_alloc_mean="
            f"{np.mean(arrays['alloc'][low_reward_value]):.4f}"
        )
    if reward_value_with_alloc.size:
        high_reward_value_alloc = reward_value_with_alloc >= np.percentile(reward_value_with_alloc, 75)
        low_reward_value_alloc = reward_value_with_alloc <= np.percentile(reward_value_with_alloc, 25)
        print(
            "high_reward_value_alloc_mean_alloc_steps="
            f"{np.mean(alloc[high_reward_value_alloc]):.4f} "
            "low_reward_value_alloc_mean_alloc_steps="
            f"{np.mean(alloc[low_reward_value_alloc]):.4f}"
        )


def summarize_episode(rows, min_alloc):
    arrays = rows_to_arrays(rows)
    has_alloc = arrays["alloc"] >= min_alloc
    productivity = arrays["growth_per_alloc"][has_alloc]
    alloc = arrays["alloc"][has_alloc]

    summary = {
        "alloc_sum": float(np.sum(arrays["alloc"])),
        "growth_sum": float(np.sum(arrays["growth_reward"])),
        "net_sum": float(np.sum(arrays["net_reward"])),
        "deficit_sum": float(np.sum(arrays["deficit"])),
        "corr_alloc_value": corr(alloc, productivity),
        "corr_alloc_reward_value": corr(arrays["alloc"], arrays["reward_aligned_value"]),
    }

    if productivity.size:
        high_value = productivity >= np.percentile(productivity, 75)
        low_value = productivity <= np.percentile(productivity, 25)
        summary["high_value_alloc_mean"] = float(np.mean(alloc[high_value]))
        summary["low_value_alloc_mean"] = float(np.mean(alloc[low_value]))

    reward_value = arrays["reward_aligned_value"]
    if reward_value.size:
        high_reward_value = reward_value >= np.percentile(reward_value, 75)
        low_reward_value = reward_value <= np.percentile(reward_value, 25)
        summary["high_reward_value_alloc_mean"] = float(np.mean(arrays["alloc"][high_reward_value]))
        summary["low_reward_value_alloc_mean"] = float(np.mean(arrays["alloc"][low_reward_value]))
    return summary


def analyze_file(path, thread_idx, min_alloc, full, need_bias):
    rows, steps = load_rows(path, thread_idx, need_bias)
    arrays = rows_to_arrays(rows)

    print(f"\n{path}")
    print(f"steps={steps} rows={len(rows)} thread={thread_idx}")
    print(fmt("alloc_water", arrays["alloc"]))
    print(fmt("demand_water", arrays["demand"]))
    print(fmt("deficit", arrays["deficit"]))
    print(fmt("growth_reward", arrays["growth_reward"]))
    print(fmt("reward_aligned_value", arrays["reward_aligned_value"]))
    print(fmt("growth_per_alloc", arrays["growth_per_alloc"][arrays["alloc"] >= min_alloc]))

    agent_report(rows)
    stage_report(rows, min_alloc)
    opportunity_report(arrays, min_alloc)

    if full:
        print("\n[raw key summaries]")
        for key in ["req", "alloc_gap", "net_reward", "net_per_alloc", "stress", "soil_water", "temp_eff", "stage_potential", "water_productivity"]:
            print(fmt(key, arrays[key]))


def analyze_aggregate(paths, thread_idx, min_alloc, full, need_bias):
    all_rows = []
    episode_summaries = []
    total_steps = 0
    for path in paths:
        rows, steps = load_rows(path, thread_idx, need_bias)
        all_rows.extend(rows)
        total_steps += steps
        episode_summaries.append(summarize_episode(rows, min_alloc))

    arrays = rows_to_arrays(all_rows)

    print("\n[aggregate trajectory analysis]")
    print(f"files={len(paths)} total_steps={total_steps} rows={len(all_rows)} thread={thread_idx}")
    print(fmt("alloc_water", arrays["alloc"]))
    print(fmt("demand_water", arrays["demand"]))
    print(fmt("deficit", arrays["deficit"]))
    print(fmt("growth_reward", arrays["growth_reward"]))
    print(fmt("reward_aligned_value", arrays["reward_aligned_value"]))
    print(fmt("growth_per_alloc", arrays["growth_per_alloc"][arrays["alloc"] >= min_alloc]))

    episode_report(episode_summaries)
    agent_report(all_rows)
    stage_report(all_rows, min_alloc)
    opportunity_report(arrays, min_alloc)

    if full:
        print("\n[raw key summaries]")
        for key in ["req", "alloc_gap", "net_reward", "net_per_alloc", "stress", "soil_water", "temp_eff", "stage_potential", "water_productivity"]:
            print(fmt(key, arrays[key]))


def resolve_paths(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("**/*full_trajectory.pkl"))
    raise FileNotFoundError(path)


def episode_number(path):
    match = re.search(r"episode_(\d+)_full_trajectory\.pkl$", path.name)
    if not match:
        return None
    return int(match.group(1))


def filter_episode_range(paths, episode_from, episode_to):
    if episode_from is None and episode_to is None:
        return paths

    filtered = []
    for path in paths:
        episode = episode_number(path)
        if episode is None:
            continue
        if episode_from is not None and episode < episode_from:
            continue
        if episode_to is not None and episode > episode_to:
            continue
        filtered.append(path)
    return filtered


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze whether water allocation tracks marginal water value in saved trajectories."
    )
    parser.add_argument("path", help="trajectory .pkl file or directory containing *_full_trajectory.pkl files")
    parser.add_argument("--thread-idx", type=int, default=0, help="rollout thread index to analyze")
    parser.add_argument("--limit", type=int, default=0, help="max number of files to analyze when path is a directory; 0 means all")
    parser.add_argument("--episode-from", type=int, default=None, help="minimum episode number to include")
    parser.add_argument("--episode-to", type=int, default=None, help="maximum episode number to include")
    parser.add_argument("--min-alloc", type=float, default=1e-3, help="minimum allocation used for per-water ratios")
    parser.add_argument("--need-bias", type=float, default=0.5, help="base productivity weight for reward-aligned water value")
    parser.add_argument("--full", action="store_true", help="print extra raw metric summaries")
    parser.add_argument("--per-file", action="store_true", help="also print each trajectory separately")
    return parser.parse_args()


def main():
    args = parse_args()
    paths = resolve_paths(args.path)
    paths = filter_episode_range(paths, args.episode_from, args.episode_to)
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"No trajectory files found under {args.path}")

    analyze_aggregate(paths, args.thread_idx, args.min_alloc, args.full, args.need_bias)

    if args.per_file:
        for path in paths:
            analyze_file(path, args.thread_idx, args.min_alloc, args.full, args.need_bias)


if __name__ == "__main__":
    main()
