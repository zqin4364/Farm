import argparse
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def finite(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return values[np.isfinite(values)]


def mean_std(values):
    values = finite(values)
    if values.size == 0:
        return np.nan, np.nan, 0
    return float(np.mean(values)), float(np.std(values)), int(values.size)


def safe_div(num, den, eps=1e-8):
    return float(num / max(den, eps))


def jain_fairness(values, eps=1e-8):
    values = finite(values)
    if values.size == 0:
        return np.nan
    denom = values.size * float(np.sum(values ** 2))
    if denom <= eps:
        return np.nan
    return float((np.sum(values) ** 2) / denom)


def collect_rows(trajectory, thread_idx):
    rows = []
    pool_series = []

    for step_data in trajectory:
        step = int(step_data.get("step", len(pool_series)))
        infos = step_data["infos"][thread_idx]

        if infos:
            pool_series.append(float(infos[0].get("global_remain_water", np.nan)))

        for agent_id, info in enumerate(infos):
            alloc = float(info.get("alloc_water", info.get("allocated_w", 0.0)))
            req = float(info.get("req_water", 0.0))
            reward = float(info.get("net_reward", info.get("individual_reward", 0.0)))
            yield_acc = float(info.get("yield_accumulated", 0.0))
            deficit = float(info.get("irrigation_deficit", 0.0))

            rows.append(
                {
                    "step": step,
                    "agent_id": agent_id,
                    "reward": reward,
                    "yield_accumulated": yield_acc,
                    "request": req,
                    "allocation": alloc,
                    "irrigation_deficit": deficit,
                    "request_allocation_gap": max(0.0, req - alloc),
                }
            )

    return rows, np.asarray(pool_series, dtype=np.float64)


def water_exhaustion_day(pool_series, threshold):
    finite_pool = finite(pool_series)
    if finite_pool.size == 0:
        return np.nan
    exhausted = np.where(finite_pool <= threshold)[0]
    if exhausted.size == 0:
        return np.nan
    return float(exhausted[0])


def summarize_episode(path, thread_idx, exhaustion_threshold):
    with path.open("rb") as f:
        trajectory = pickle.load(f)

    rows, pool_series = collect_rows(trajectory, thread_idx)
    by_agent = defaultdict(list)
    for row in rows:
        by_agent[int(row["agent_id"])].append(row)

    agent_summaries = {}
    for agent_id, agent_rows in sorted(by_agent.items()):
        reward_sum = float(np.sum([row["reward"] for row in agent_rows]))
        yield_final = float(np.max([row["yield_accumulated"] for row in agent_rows]))
        alloc_sum = float(np.sum([row["allocation"] for row in agent_rows]))
        req_sum = float(np.sum([row["request"] for row in agent_rows]))
        deficit_sum = float(np.sum([row["irrigation_deficit"] for row in agent_rows]))
        gap_sum = float(np.sum([row["request_allocation_gap"] for row in agent_rows]))

        agent_summaries[agent_id] = {
            "reward_sum": reward_sum,
            "yield": yield_final,
            "alloc_sum": alloc_sum,
            "request_sum": req_sum,
            "avg_request": float(np.mean([row["request"] for row in agent_rows])),
            "deficit_sum": deficit_sum,
            "avg_deficit": float(np.mean([row["irrigation_deficit"] for row in agent_rows])),
            "request_allocation_gap_sum": gap_sum,
            "water_utilization_efficiency": safe_div(yield_final, alloc_sum),
        }

    alloc_by_agent = [summary["alloc_sum"] for summary in agent_summaries.values()]
    total_reward = float(np.sum([summary["reward_sum"] for summary in agent_summaries.values()]))
    total_yield = float(np.sum([summary["yield"] for summary in agent_summaries.values()]))
    total_alloc = float(np.sum(alloc_by_agent))
    total_request = float(np.sum([summary["request_sum"] for summary in agent_summaries.values()]))
    total_deficit = float(np.sum([summary["deficit_sum"] for summary in agent_summaries.values()]))
    total_gap = float(np.sum([summary["request_allocation_gap_sum"] for summary in agent_summaries.values()]))
    num_rows = max(1, len(rows))

    return {
        "path": str(path),
        "steps": len(trajectory),
        "num_agents": len(agent_summaries),
        "agent_summaries": agent_summaries,
        "reward_sum": total_reward,
        "reward_avg_agent": safe_div(total_reward, max(1, len(agent_summaries))),
        "yield_sum": total_yield,
        "yield_avg_agent": safe_div(total_yield, max(1, len(agent_summaries))),
        "alloc_sum": total_alloc,
        "request_sum": total_request,
        "avg_request": safe_div(total_request, num_rows),
        "irrigation_deficit_sum": total_deficit,
        "avg_irrigation_deficit": safe_div(total_deficit, num_rows),
        "request_allocation_gap_sum": total_gap,
        "water_utilization_efficiency": safe_div(total_yield, total_alloc),
        "allocation_fairness_jain": jain_fairness(alloc_by_agent),
        "water_exhaustion_day": water_exhaustion_day(pool_series, exhaustion_threshold),
    }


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


def print_metric(label, values):
    mean, std, n = mean_std(values)
    print(f"{label:34s} mean={mean:10.4f} std={std:10.4f} n={n}")


def print_episode_table(summaries):
    print("\n[episode-level mean +/- std]")
    for key, label in [
        ("reward_sum", "reward_sum_agents"),
        ("reward_avg_agent", "reward_avg_agent"),
        ("yield_sum", "yield_sum_agents"),
        ("yield_avg_agent", "yield_avg_agent"),
        ("water_utilization_efficiency", "water_utilization_efficiency"),
        ("water_exhaustion_day", "water_exhaustion_day"),
        ("avg_request", "avg_request_per_agent_step"),
        ("irrigation_deficit_sum", "irrigation_deficit_sum_agents"),
        ("avg_irrigation_deficit", "avg_irrigation_deficit"),
        ("allocation_fairness_jain", "allocation_fairness_jain"),
        ("request_allocation_gap_sum", "request_allocation_gap_sum"),
    ]:
        print_metric(label, [summary[key] for summary in summaries])


def print_agent_totals(summaries):
    by_agent = defaultdict(list)
    for summary in summaries:
        for agent_id, agent_summary in summary["agent_summaries"].items():
            by_agent[agent_id].append(agent_summary)

    print("\n[agent totals over selected trajectories]")
    for agent_id in sorted(by_agent):
        items = by_agent[agent_id]
        reward = float(np.sum([item["reward_sum"] for item in items]))
        yield_sum = float(np.sum([item["yield"] for item in items]))
        alloc = float(np.sum([item["alloc_sum"] for item in items]))
        request = float(np.sum([item["request_sum"] for item in items]))
        deficit = float(np.sum([item["deficit_sum"] for item in items]))
        avg_request = float(np.mean([item["avg_request"] for item in items]))
        avg_deficit = float(np.mean([item["avg_deficit"] for item in items]))
        wue = safe_div(yield_sum, alloc)
        print(
            f"agent_{agent_id:<3d} "
            f"reward_sum={reward:10.3f} "
            f"yield_sum={yield_sum:10.3f} "
            f"alloc_sum={alloc:10.3f} "
            f"wue={wue:9.4f} "
            f"request_sum={request:10.3f} "
            f"avg_request={avg_request:9.4f} "
            f"deficit_sum={deficit:10.3f} "
            f"avg_deficit={avg_deficit:9.4f}"
        )


def print_aggregate_totals(summaries):
    reward = float(np.sum([summary["reward_sum"] for summary in summaries]))
    yield_sum = float(np.sum([summary["yield_sum"] for summary in summaries]))
    alloc = float(np.sum([summary["alloc_sum"] for summary in summaries]))
    request = float(np.sum([summary["request_sum"] for summary in summaries]))
    deficit = float(np.sum([summary["irrigation_deficit_sum"] for summary in summaries]))
    gap = float(np.sum([summary["request_allocation_gap_sum"] for summary in summaries]))

    print("\n[aggregate totals]")
    print(f"reward_sum_agents              {reward:10.4f}")
    print(f"yield_sum_agents               {yield_sum:10.4f}")
    print(f"allocated_water_sum_agents     {alloc:10.4f}")
    print(f"water_utilization_efficiency   {safe_div(yield_sum, alloc):10.4f}")
    print(f"request_sum_agents             {request:10.4f}")
    print(f"irrigation_deficit_sum_agents  {deficit:10.4f}")
    print(f"request_allocation_gap_sum     {gap:10.4f}")


def print_per_file(summaries):
    print("\n[per-file]")
    for summary in summaries:
        print(
            f"{Path(summary['path']).name:36s} "
            f"reward_sum={summary['reward_sum']:9.3f} "
            f"yield_sum={summary['yield_sum']:8.3f} "
            f"wue={summary['water_utilization_efficiency']:8.4f} "
            f"exhaust_day={summary['water_exhaustion_day']:7.1f} "
            f"avg_request={summary['avg_request']:8.4f} "
            f"deficit_sum={summary['irrigation_deficit_sum']:9.3f} "
            f"fairness={summary['allocation_fairness_jain']:7.4f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze reward, yield, water use, exhaustion, requests, deficits, and allocation fairness."
    )
    parser.add_argument("path", help="trajectory .pkl file or directory containing *_full_trajectory.pkl files")
    parser.add_argument("--thread-idx", type=int, default=0, help="rollout thread index to analyze")
    parser.add_argument("--limit", type=int, default=0, help="max number of files to analyze when path is a directory; 0 means all")
    parser.add_argument("--episode-from", type=int, default=None, help="minimum episode number to include")
    parser.add_argument("--episode-to", type=int, default=None, help="maximum episode number to include")
    parser.add_argument("--exhaustion-threshold", type=float, default=1e-6, help="water pool value treated as exhausted")
    parser.add_argument("--per-file", action="store_true", help="also print one compact line per trajectory")
    return parser.parse_args()


def main():
    args = parse_args()
    paths = resolve_paths(args.path)
    paths = filter_episode_range(paths, args.episode_from, args.episode_to)
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"No trajectory files found under {args.path}")

    summaries = [summarize_episode(path, args.thread_idx, args.exhaustion_threshold) for path in paths]

    total_steps = int(np.sum([summary["steps"] for summary in summaries]))
    print("\n[performance indicators]")
    print(f"files={len(paths)} total_steps={total_steps} thread={args.thread_idx}")
    print_episode_table(summaries)
    print_agent_totals(summaries)
    print_aggregate_totals(summaries)

    if args.per_file:
        print_per_file(summaries)


if __name__ == "__main__":
    main()
