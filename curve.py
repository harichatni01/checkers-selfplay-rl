import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import torch

from match_eval import run_match


matplotlib.use("Agg")
from matplotlib import pyplot as plt


FIELDS = ("seed", "games", "score", "ci_low", "ci_high", "wins", "draws", "losses")


def plot_curve(rows, training_logs, path):
    figure, (scores, losses) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    by_seed, by_game = defaultdict(list), defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
        by_game[row["games"]].append(row["score"])
    for seed, series in by_seed.items():
        label = f"Seed {seed}"
        scores.plot([r["games"] for r in series], [r["score"] for r in series], ".-", label=label)
        log = [row for row in training_logs[seed] if row["mean_loss"]]
        losses.plot([int(row["games"]) for row in log], [float(row["mean_loss"]) for row in log], label=label)
    games = sorted(by_game)
    scores.plot(games, [sum(by_game[n]) / len(by_game[n]) for n in games], "k-", linewidth=2.5, label="Mean")
    scores.axhline(50, linestyle="--", linewidth=1, color="0.5", label="Parity")
    scores.set(xlabel="Self-play games trained", ylabel="Score against material (%)", ylim=(0, 100))
    losses.set(xlabel="Self-play games trained", ylabel="Mean smooth L1 loss per 100 games")
    for axis in (scores, losses):
        axis.legend()
        axis.grid(alpha=0.2)
    figure.suptitle(f"Self-play score against the material bot, {len(by_seed)} seeds")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def build_curve(runs, out, pairs=30, seed=404, workers=4, depth=2, every=1, exclude=()):
    if every < 1:
        raise ValueError("Checkpoint cadence must be positive")
    out.mkdir(parents=True, exist_ok=True)
    reference = out / f"openings_{seed}.csv"
    rows, training_logs = [], {}
    for run in runs:
        checkpoints = sorted(run.glob("games_*.pt"))
        if not checkpoints:
            raise ValueError(f"No interval checkpoints in {run}")
        for checkpoint in checkpoints:
            games = int(checkpoint.stem.removeprefix("games_"))
            if games % every and checkpoint != checkpoints[-1]:
                continue
            metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
            train_seed = metadata["seed"]
            if metadata["completed_games"] != games:
                raise ValueError(f"Checkpoint game count disagrees with its name: {checkpoint}")
            match_dir = out / "curve" / run.name / checkpoint.stem
            summary_path = match_dir / "summary.json"
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                expected = (seed, pairs, depth, depth, str(checkpoint), "material", True)
                keys = ("seed", "opening_pairs", "depth", "opponent_depth", "candidate", "opponent", "randomize")
                if tuple(summary[key] for key in keys) != expected:
                    raise ValueError(f"Cached evaluation settings differ: {summary_path}")
            else:
                summary = run_match(checkpoint, "material", depth, depth, pairs, seed, match_dir,
                                    exclude=exclude, openings_file=reference if reference.exists() else None,
                                    randomize=True, workers=workers)
            openings = (match_dir / "openings.csv").read_bytes()
            if not reference.exists():
                reference.write_bytes(openings)
            elif reference.read_bytes() != openings:
                raise ValueError(f"Opening sequence differs in {match_dir}")
            rows.append(dict(seed=train_seed, games=games, score=summary["score_pct"],
                             **{key: summary[key] for key in FIELDS[3:]}))
        if train_seed in training_logs:
            raise ValueError(f"Repeated training seed {train_seed}")
        with (run / "train_log.csv").open(newline="", encoding="utf-8") as file:
            training_logs[train_seed] = list(csv.DictReader(file))
    rows.sort(key=lambda row: (row["seed"], row["games"]))
    with (out / "learning_curve.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    plot_curve(rows, training_logs, out / "learning_curve.png")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved checkers checkpoints on shared openings.")
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--every", type=int, default=1)
    args = parser.parse_args()
    exclusions = (args.out / "openings_303.csv", Path("runs/main/openings.csv"), Path("runs/improve/fresh/openings.csv"))
    build_curve(args.runs, args.out, args.pairs, args.seed, args.workers, args.depth, args.every,
                exclude=[path for path in exclusions if path.is_file()])
