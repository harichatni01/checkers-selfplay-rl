import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interpretation(row):
    if row["ci_low"] > 50:
        return "beats the depth-2 material bot"
    if row["ci_high"] < 50:
        return f"scores {row['score_pct']:.2f}%, below the material bot"
    return "is on par with the depth-2 material bot"


def verified_match(directory, openings, pairs, opponent, candidate):
    row = read_json(directory / "summary.json")
    if (row["seed"], row["opening_pairs"], row["depth"], row["opponent_depth"], row["opponent"],
            row["randomize"], row["workers"]) != (505, pairs, 2, 2, opponent, True, 4):
        raise ValueError(f"Unexpected final matchup settings in {directory}")
    if read_csv(directory / "openings.csv") != openings[:pairs]:
        raise ValueError(f"Final opening paths differ in {directory}")
    if Path(row["candidate"]).resolve() != Path(candidate).resolve():
        raise ValueError(f"Final checkpoint differs in {directory}")
    games = read_csv(directory / "games.csv")
    counts = Counter(game["result"] for game in games)
    colors = Counter((game["opening_id"], game["candidate_color"]) for game in games)
    expected = {(str(i), color): 1 for i in range(1, pairs + 1) for color in ("black", "white")}
    cutoffs = sum(game["termination"] == "turn_cutoff" for game in games)
    score = 100 * (counts["win"] + 0.5 * counts["draw"]) / (2 * pairs)
    if (colors != expected or row["games"] != len(games) or row["cutoff_draws"] != cutoffs
            or row["score_pct"] != score
            or (row["wins"], row["draws"], row["losses"]) != (counts["win"], counts["draw"], counts["loss"])
            or any((game["seed"], game["depth"], game["opponent_depth"]) != ("505", "2", "2") for game in games)):
        raise ValueError(f"Final game records disagree with the summary in {directory}")
    return row


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def final_table(results):
    matches = results["matches"]
    main = [row for row in matches if row["group"] == "main"]
    rows = []
    for index, row in enumerate(matches):
        rows.append([row["label"], row["opening_pairs"], row["games"], row["wins"], row["draws"], row["losses"],
                     row["cutoff_draws"], f"{row['score_pct']:.2f}%", f"{row['ci_low']:.2f}% to {row['ci_high']:.2f}%"])
        if index == len(main) - 1:
            low, high = results["score_range"]
            mean_and_range = f"{results['mean_score']:.2f}% ({low:.2f}% to {high:.2f}% across seeds)"
            rows.append(["Seed mean", f"{main[0]['opening_pairs']} shared", f"{main[0]['games']} per seed",
                         "–", "–", "–", "–", mean_and_range, "–"])
    return table(["Matchup", "Opening pairs", "Games", "Wins", "Draws", "Losses", "Cutoff draws", "Score", "95% interval"], rows)


def variant_table(rows):
    return table(["Variant", "Training games", "Material score", "95% interval", "Random score", "Wins", "Draws",
                  "Losses", "Cutoff draws", "Final loss"],
                 [[row["variant"], row["games_trained"], f"{float(row['score']):.2f}%",
                   f"{float(row['ci_low']):.2f}% to {float(row['ci_high']):.2f}%",
                   f"{float(row['score_against_random']):.2f}%", row["wins"], row["draws"], row["losses"],
                   row["cutoff_draws"], f"{float(row['final_training_loss']):.6f}"] for row in rows])


def stability_table(rows):
    return table(["Training seed", "Final training games", "Final curve score", "Mean of last three curve points"],
                 [[row["seed"], row["games"], f"{row['final_score']:.2f}%", f"{row['recent_mean']:.2f}%"]
                  for row in rows])


def build_report(root):
    openings = read_csv(root / "openings_505.csv")
    earlier = [root / "openings_303.csv", root / "openings_404.csv", Path("runs/main/openings.csv"),
               Path("runs/improve/fresh/openings.csv")]
    used = {row["fen"] for path in earlier for row in read_csv(path)}
    positions = {row["fen"] for row in openings}
    if len(openings) != 100 or len(positions) != 100 or positions & used or {r["seed"] for r in openings} != {"505"}:
        raise ValueError("The final set must have 100 distinct, previously unused seed-505 openings")

    by_seed = defaultdict(list)
    for row in read_csv(root / "learning_curve.csv"):
        by_seed[int(row["seed"])].append(row)
    stability = []
    seeds = sorted(by_seed)
    for seed in seeds:
        rows = sorted(by_seed[seed], key=lambda row: int(row["games"]))
        if len(rows) < 3:
            raise ValueError(f"Need three learning-curve scores for seed {seed}")
        recent = [float(row["score"]) for row in rows[-3:]]
        cadence = int(rows[1]["games"]) - int(rows[0]["games"])
        stability.append(dict(seed=seed, games=int(rows[-1]["games"]), final_score=recent[-1],
                              recent_mean=mean(recent), sample_interval=cadence))
    if seeds != [7, 8, 9] or len({row["games"] for row in stability}) != 1:
        raise ValueError("The final comparison requires all three training seeds at the same budget")

    matches = []
    for seed in seeds:
        row = verified_match(root / "eval" / f"seed{seed}_vs_material", openings, 100, "material",
                             root / f"seed{seed}" / "final.pt")
        matches.append(dict(row, label=f"Seed {seed} vs material", group="main", training_seed=seed,
                            interpretation=interpretation(row)))
    main = list(matches)
    baselines = [("v1_vs_material", "v1 vs material", 100, "material", "runs/main/final.pt"),
                 *[(f"seed{s}_vs_random", f"Seed {s} vs random", 50, "random", root / f"seed{s}" / "final.pt")
                   for s in seeds],
                 ("material_vs_random", "Material vs random", 50, "random", "material")]
    for directory, label, pairs, opponent, candidate in baselines:
        row = verified_match(root / "eval" / directory, openings, pairs, opponent, candidate)
        matches.append(dict(row, label=label, group="reference"))

    scores = sorted(main, key=lambda row: (row["score_pct"], row["training_seed"]))
    median = scores[len(scores) // 2]
    variants = read_csv(root / "ab" / "summary.csv")
    training = read_csv(root / "main_training_times.csv")
    if [int(row["seed"]) for row in training] != seeds or any(int(row["games"]) != stability[0]["games"] for row in training):
        raise ValueError("Training timings disagree with the learning curve")
    results = dict(matches=matches, mean_score=mean(row["score_pct"] for row in scores),
                   score_range=[scores[0]["score_pct"], scores[-1]["score_pct"]],
                   median_seed=median["training_seed"], median_checkpoint=Path(median["candidate"]).as_posix(),
                   variants=variants, selection=read_json(root / "ab" / "selection.json"), stability=stability,
                   training_seeds=seeds, training_games=stability[0]["games"], training_times=training,
                   total_games=sum(row["games"] for row in matches), python_version=platform.python_version())
    test_report = root / "pytest_summary.json"
    if test_report.is_file():
        results["pytest"] = read_json(test_report)
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    text = ["# Checkers results", "## Held-out comparison", final_table(results),
            f"The comparison contains {results['total_games']} games.",
            *[f"- Seed {row['training_seed']} {row['interpretation']}." for row in main],
            "## Training variant comparison", variant_table(variants),
            "## Learning curve stability", stability_table(stability),
            f"The curve sampled every {stability[0]['sample_interval']:,} training games.",
            f"The median seed is {results['median_seed']} with checkpoint `{results['median_checkpoint']}`."]
    text.append(f"The report ran on Python {results['python_version']}.")
    if "pytest" in results:
        text.append(f"Pytest reported {results['pytest']['passed']} passed tests.")
    (root / "results.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the checkers report from saved results.")
    parser.add_argument("--root", type=Path, default=Path("runs/v2"))
    build_report(parser.parse_args().root)
