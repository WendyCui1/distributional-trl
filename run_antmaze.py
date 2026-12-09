"""Run and summarize the paired AntMaze Giant GCRL experiment."""

import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TASK = "antmaze-giant-navigate-v0"
METHODS = ("trl", "distributional_trl")
STEPS = (100000, 200000, 400000)
SUCCESS = "evaluation/overall_success"


def make_command(method, seed, args, milestones, output):
    smoke = args.smoke
    hidden_dims = "(32,32)" if smoke else "(512,512,512)"
    milestone_flag = ",".join(str(step) for step in milestones)
    command = [
        sys.executable, "-u", "main.py",
        f"--env_name={TASK}",
        f"--agent=agents/{method}.py",
        f"--seed={seed}",
        f"--eval_seed={10000 + 10 * seed}",
        f"--run_group={method}/seed{seed}",
        f"--save_dir={output}",
        f"--offline_steps={max(milestones)}",
        f"--eval_steps={milestone_flag}",
        f"--save_steps={milestone_flag}",
        f"--eval_episodes={1 if smoke else args.eval_episodes}",
        f"--log_interval={1 if smoke else 10000}",
        "--video_episodes=0",
        "--local_logs_only",
        "--agent.pe_type=rpg",
        "--agent.rpg.alpha=0.7",
        "--agent.discount=0.99",
        "--agent.oracle_distill=False",
        "--agent.expectile=0.7",
        "--agent.lam=0",
        f"--agent.actor_hidden_dims={hidden_dims}",
        f"--agent.value_hidden_dims={hidden_dims}",
        f"--agent.batch_size={16 if smoke else 1024}",
        "--agent.dataset.actor_geom_sample=False",
        "--agent.dataset.actor_p_trajgoal=1.0",
        "--agent.dataset.actor_p_randomgoal=0.0",
    ]
    if smoke and method == "distributional_trl":
        command += ["--agent.short_warmup=0", "--agent.split_ramp=1"]
    if args.dataset_dir is not None:
        command += [f"--dataset_path={args.dataset_dir / (TASK + '.npz')}"]
    return command


def read_run(output, method, seed, milestones):
    """Return the newest attempt that has every requested eval and checkpoint."""
    runs = output / "mrl" / method / f"seed{seed}"
    for path in sorted(runs.glob("*/eval.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        with path.open(newline="") as stream:
            rows = {int(row["step"]): row for row in csv.DictReader(stream)}
        if all(
            step in rows
            and rows[step].get(SUCCESS)
            and math.isfinite(float(rows[step][SUCCESS]))
            and (path.parent / f"params_{step}.pkl").is_file()
            for step in milestones
        ):
            return {step: rows[step] for step in milestones}
    return None


def summarize(output, methods, seeds, milestones):
    runs = {
        (method, seed): read_run(output, method, seed, milestones)
        for method in methods
        for seed in seeds
    }
    missing = [f"{method}/seed{seed}" for (method, seed), run in runs.items() if run is None]
    per_seed = []
    for (method, seed), run in runs.items():
        if run is None:
            continue
        for step, row in run.items():
            for key, value in row.items():
                if key.startswith("evaluation/") and key.endswith("_success") and value:
                    goal = key.removeprefix("evaluation/").removesuffix("_success")
                    per_seed.append((method, seed, step, goal, float(value) * 100))
    with (output / "per_seed.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "seed", "step", "goal", "success_pct"])
        writer.writerows(per_seed)

    aggregates = []
    for method in methods:
        for step in milestones:
            for goal in sorted({record[3] for record in per_seed}):
                scores = [
                    score for m, _, i, g, score in per_seed
                    if (m, i, g) == (method, step, goal)
                ]
                if scores:
                    stderr = statistics.stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else ""
                    aggregates.append((method, step, goal, len(scores), statistics.mean(scores), stderr))
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "step", "goal", "n_seeds", "mean_success_pct", "stderr_pct"])
        writer.writerows(aggregates)
    with (output / "paired_delta.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "n_pairs", "distributional_minus_trl_pct_points", "stderr_pct_points"])
        for step in milestones:
            deltas = [
                100 * (float(runs["distributional_trl", seed][step][SUCCESS])
                       - float(runs["trl", seed][step][SUCCESS]))
                for seed in seeds
                if runs.get(("distributional_trl", seed)) and runs.get(("trl", seed))
            ]
            if deltas:
                stderr = statistics.stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) > 1 else ""
                writer.writerow((step, len(deltas), statistics.mean(deltas), stderr))
    for method, step, goal, n, mean, stderr in aggregates:
        if goal == "overall":
            uncertainty = f" ± {stderr:.2f}" if stderr != "" else ""
            print(f"{method:20} {step:>6,d}  {mean:6.2f}{uncertainty}%  (n={n})")
    if missing:
        print("Incomplete runs: " + ", ".join(missing), file=sys.stderr)
    print(f"CSV reports: {output}")
    return not missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, help="Directory with the official train and val NPZ files.")
    parser.add_argument("--output", type=Path, help="Directory for logs, checkpoints and summary CSVs.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--method", choices=("both", *METHODS), default="both")
    parser.add_argument("--eval-episodes", type=int, default=15, help="Episodes per goal and checkpoint.")
    parser.add_argument("--smoke", action="store_true", help="Three updates and one evaluation episode per goal.")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    parser.add_argument("--summary-only", action="store_true", help="Aggregate existing runs.")
    args = parser.parse_args()
    seeds = [0] if args.smoke else args.seeds
    if min(seeds) < 0 or len(set(seeds)) != len(seeds) or args.eval_episodes < 1:
        parser.error("Use unique, nonnegative seeds and a positive evaluation episode count.")
    if args.dataset_dir is not None:
        args.dataset_dir = args.dataset_dir.expanduser().resolve()
        if not (args.dry_run or args.summary_only):
            for name in (f"{TASK}.npz", f"{TASK}-val.npz"):
                if not (args.dataset_dir / name).is_file():
                    parser.error(f"Missing official dataset file: {args.dataset_dir / name}")
    output = (args.output or Path("exp") / ("smoke" if args.smoke else TASK)).expanduser().resolve()
    methods = METHODS if args.method == "both" else (args.method,)
    milestones = (1, 2, 3) if args.smoke else STEPS
    if not args.summary_only:
        for method in methods:
            for seed in seeds:
                command = make_command(method, seed, args, milestones, output)
                if args.dry_run:
                    print(shlex.join(command))
                elif read_run(output, method, seed, milestones) is None:
                    output.mkdir(parents=True, exist_ok=True)
                    env = os.environ.copy()
                    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
                    print(shlex.join(command), flush=True)
                    subprocess.run(command, cwd=ROOT, env=env, check=True)
                else:
                    print(f"Already complete: {method}/seed{seed}", flush=True)
    if args.dry_run:
        return 0
    output.mkdir(parents=True, exist_ok=True)
    return 0 if summarize(output, methods, seeds, milestones) else 1


if __name__ == "__main__":
    sys.exit(main())
