import csv
import json
import random
from collections import defaultdict
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from draughts import BLACK, WHITE

from evaluate import GAME_FIELDS, generate_openings, load_openings, play_game, summarize, write_openings
from game import signed_result
from model import load_model
from search import material


MATCH_FIELDS = (*GAME_FIELDS, "candidate_color", "opponent_depth", "game_seed")
_MATCH = None


def paired_samples(rows, value, resamples, seed):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["opening_id"]].append(value(row["result"]))
    if not pairs or any(len(pair) != 2 for pair in pairs.values()) or resamples < 1:
        raise ValueError("Bootstrap needs two games per opening and a positive resample count")
    units = np.array(list(pairs.values())).sum(axis=1)
    indices = np.random.default_rng(seed).choice(len(units), size=(resamples, len(units)))
    return units[indices].sum(axis=1)


def bootstrap_ci(rows, resamples=2000, seed=0):
    rows = list(rows)
    scores = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    samples = paired_samples(rows, scores.__getitem__, resamples, seed)
    return tuple(map(float, np.percentile(100 * (samples * 0.5 / (len(rows) // 2)), [2.5, 97.5])))


def _init_worker(candidate, opponent, depth, opponent_depth, seed, randomize):
    global _MATCH
    torch.set_num_threads(1)
    _load_candidate.cache_clear()
    _MATCH = (candidate, opponent, depth, opponent_depth, seed, randomize)


@cache
def _load_candidate(candidate):
    if candidate in ("material", "random"):
        return candidate, material if candidate == "material" else None
    path = Path(candidate)
    return path.parent.name or path.stem, load_model(path).evaluate


def _play_pair_game(job):
    opening_id, opening, color = job
    candidate, opponent, depth, opponent_depth, seed, randomize = _MATCH
    name, evaluator = _load_candidate(candidate)
    opponent_evaluator = material if opponent == "material" else None
    agent_names = {color: name, 3 - color: opponent}
    game_seed = seed + 1000 * opening_id + color
    winner, reason, turns = play_game(opening, {color: evaluator, 3 - color: opponent_evaluator},
                                       depth, random.Random(game_seed),
                                       depths={color: depth, 3 - color: opponent_depth}, randomize=randomize)
    result = {-1: "loss", 0: "draw", 1: "win"}[signed_result(winner, color)]
    return dict(matchup=f"{name} vs {opponent}", opening_id=opening_id, seed=seed,
                black=agent_names[BLACK], white=agent_names[WHITE], result=result, turns=turns,
                depth=depth, termination=reason, candidate_color="black" if color == BLACK else "white",
                opponent_depth=opponent_depth, game_seed=game_seed)


def run_match(candidate, opponent, depth, opponent_depth, opening_pairs, seed, out, *,
              exclude=(), openings_file=None, randomize=False, workers=1):
    started = perf_counter()
    candidate = str(candidate)
    opponent_depth = depth if opponent_depth is None else opponent_depth
    if min(depth, opponent_depth, opening_pairs, workers) < 1:
        raise ValueError("Search depths, opening pairs, and workers must be positive")
    if opponent not in ("material", "random"):
        raise ValueError("Opponent must be material or random")
    if candidate not in ("material", "random"):
        if Path(candidate).suffix.lower() != ".pt":
            raise ValueError("Candidate must be a .pt checkpoint, material, or random")
        if torch.load(candidate, map_location="cpu", weights_only=True).get("seed") == seed:
            raise ValueError("Evaluation seed must differ from training seed")
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")

    excluded = {board.fen for path in exclude for board in load_openings(path)[0]}
    if openings_file is None:
        openings = generate_openings(opening_pairs, seed, excluded)
    else:
        saved, saved_seed = load_openings(openings_file)
        openings = saved[:opening_pairs]
        if saved_seed != seed or len(openings) != opening_pairs or any(b.fen in excluded for b in openings):
            raise ValueError("Saved openings must match the seed and count without overlapping excluded positions")
    jobs = [(index, board, color) for index, board in enumerate(openings, 1) for color in (BLACK, WHITE)]
    config = (candidate, opponent, depth, opponent_depth, seed, randomize)
    if workers == 1:
        _init_worker(*config)
        rows = _collect(map(_play_pair_game, jobs), len(jobs))
    else:
        with get_context("spawn").Pool(min(workers, len(jobs)), _init_worker, config) as pool:
            rows = _collect(pool.imap_unordered(_play_pair_game, jobs), len(jobs))

    rows.sort(key=lambda row: (row["opening_id"], row["candidate_color"]))
    matchup = rows[0]["matchup"]
    summary = summarize(rows, split_draws=True)[matchup]
    low, high = bootstrap_ci(rows, seed=seed)
    summary.update(matchup=matchup, candidate=candidate, opponent=opponent, depth=depth,
                   opponent_depth=opponent_depth, opening_pairs=opening_pairs, seed=seed,
                   randomize=randomize, ci_low=low, ci_high=high, workers=workers,
                   elapsed_seconds=perf_counter() - started)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".match-{uuid4().hex}"
    staging.mkdir()
    try:
        write_openings(staging / "openings.csv", openings, seed)
        with (staging / "games.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MATCH_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(out)
    finally:
        if staging.is_dir():
            for name in ("openings.csv", "games.csv", "summary.json"):
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()
    print(json.dumps(summary), flush=True)
    return summary


def _collect(games, total):
    rows = []
    for row in games:
        rows.append(row)
        if len(rows) % 20 == 0 or len(rows) == total:
            print(f"Finished {len(rows)}/{total} games", flush=True)
    return rows
