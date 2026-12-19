import argparse
import csv
import json
import random
import re
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from draughts import BLACK, WHITE

from game import legal_moves, new_board, outcome, signed_result
from model import load_model
from search import hybrid_value, material, negamax


GAME_FIELDS = ("matchup", "opening_id", "seed", "black", "white", "result", "turns", "depth", "termination")


def generate_openings(count, seed, excluded=()):
    rng = random.Random(seed)
    openings = {}
    for _ in range(max(1000, count * 20)):
        board = new_board()
        for _ in range(6):
            if outcome(board)[0] is not None:
                break
            board.push(rng.choice(legal_moves(board)))
        if outcome(board)[0] is None and board.fen not in excluded:
            openings.setdefault(board.fen, board)
            if len(openings) == count:
                return list(openings.values())
    raise ValueError(f"Could not generate {count} distinct openings")


def load_openings(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    openings = []
    for index, row in enumerate(rows, start=1):
        board = new_board()
        for notation in row["moves"].split():
            squares = list(map(int, re.split("[-x]", notation)))
            move = next((move for move in legal_moves(board) if move.steps_move == squares), None)
            if move is None:
                raise ValueError(f"Illegal move {notation} in saved opening {index}")
            board.push(move)
        if (row["opening_id"] != str(index) or len(board.move_stack) != 6
                or board.fen != row["fen"] or outcome(board)[0] is not None):
            raise ValueError(f"Invalid saved opening {index}")
        openings.append(board)
    seeds = {int(row["seed"]) for row in rows}
    if len(seeds) != 1 or len({board.fen for board in openings}) != len(openings):
        raise ValueError("Saved openings must be distinct and use one seed")
    return openings, seeds.pop()


def play_game(opening, agents, depth, rng, *, depths=None, randomize=False):
    board = opening.copy()
    while True:
        winner, termination = outcome(board)
        if winner is not None:
            return winner, termination, len(board.move_stack)
        evaluator = agents[board.turn]
        if evaluator is None:
            move = rng.choice(legal_moves(board))
        else:
            search_depth = depth if depths is None else depths[board.turn]
            _, move = negamax(board, evaluator, search_depth, rng=rng if randomize else None)
        board.push(move)


def game_records(openings, matchups, depth, seed):
    for network_name, network, opponent_name, opponent in matchups:
        for opening_id, opening in enumerate(openings, start=1):
            for color in (BLACK, WHITE):
                agents = {color: network, 3 - color: opponent}
                names = {color: network_name, 3 - color: opponent_name}
                winner, termination, turns = play_game(opening, agents, depth, random.Random(seed + opening_id))
                result = {-1: "loss", 0: "draw", 1: "win"}[signed_result(winner, color)]
                yield dict(matchup=f"{network_name} vs {opponent_name}", opening_id=opening_id,
                           seed=seed, black=names[BLACK], white=names[WHITE], result=result,
                           turns=turns, depth=depth, termination=termination)


def summarize(records, split_draws=False):
    counts = {}
    for row in records:
        totals = counts.setdefault(row["matchup"], Counter())
        totals[row["result"]] += 1
        if split_draws and row["result"] == "draw":
            totals[row["termination"]] += 1
    summary = {}
    for matchup, results in counts.items():
        wins, draws, losses = (results[key] for key in ("win", "draw", "loss"))
        games = wins + draws + losses
        summary[matchup] = dict(games=games, wins=wins, draws=draws, losses=losses,
                                score_pct=100 * (wins + 0.5 * draws) / games)
        if split_draws:
            summary[matchup].update(official_draws=results["official_draw"], cutoff_draws=results["turn_cutoff"])
    return summary


def evaluate_run(run, depth, opening_pairs, seed):
    if depth < 1 or opening_pairs < 1:
        raise ValueError("depth and opening-pairs must be positive")
    trained_path, untrained_path = run / "final.pt", run / "untrained.pt"
    if torch.load(trained_path, map_location="cpu", weights_only=True)["seed"] == seed:
        raise ValueError("evaluation seed must differ from the training seed")
    started = perf_counter()
    torch.set_num_threads(1)
    trained = load_model(trained_path).evaluate
    untrained = load_model(untrained_path).evaluate
    matchups = [("trained", trained, "material", material),
                ("untrained", untrained, "material", material),
                ("trained", trained, "random", None)]
    openings = generate_openings(opening_pairs, seed)
    write_evaluation(run, openings, matchups, depth, seed)
    print(f"Evaluation time: {perf_counter() - started:.2f}s")


def evaluate_hybrid(run, out, depth, opening_pairs, seed):
    if depth != 2 or opening_pairs < 1:
        raise ValueError("The hybrid comparison requires depth 2 and a positive opening count")
    trained_path = run / "final.pt"
    if torch.load(trained_path, map_location="cpu", weights_only=True)["seed"] == seed:
        raise ValueError("evaluation seed must differ from the training seed")
    original, original_seed = load_openings(run / "openings.csv")
    if seed == original_seed:
        if opening_pairs != len(original):
            raise ValueError(f"The original set contains {len(original)} opening pairs")
        openings = original
    else:
        openings = generate_openings(opening_pairs, seed, excluded={board.fen for board in original})
    torch.set_num_threads(1)
    trained = load_model(trained_path).evaluate
    matchups = [("trained", trained, "material", material),
                ("hybrid", partial(hybrid_value, neural=trained), "material", material)]
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    write_evaluation(out, openings, matchups, depth, seed, split_draws=True)
    print(f"Evaluation time: {perf_counter() - started:.2f}s")


def write_openings(path, openings, seed):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("opening_id", "seed", "moves", "fen"))
        for opening_id, board in enumerate(openings, start=1):
            moves = [("x" if move.captures else "-").join(map(str, move.steps_move)) for move in board.move_stack]
            writer.writerow((opening_id, seed, " ".join(moves), board.fen))


def write_evaluation(run, openings, matchups, depth, seed, split_draws=False):
    write_openings(run / "openings.csv", openings, seed)
    games_path = run / "games.csv"
    with games_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=GAME_FIELDS)
        writer.writeheader()
        for index, row in enumerate(game_records(openings, matchups, depth, seed), start=1):
            writer.writerow(row)
            if split_draws and index % 10 == 0:
                file.flush()
                print(f"Recorded {index} games", flush=True)
            if index % (2 * len(openings)) == 0:
                print(f"Finished {row['matchup']} ({index} games total)", flush=True)
    with games_path.open(newline="", encoding="utf-8") as file:
        summary = summarize(csv.DictReader(file), split_draws=split_draws)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare checkers agents from paired openings.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--candidate")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--opening-pairs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--hybrid-out", type=Path, help="Compare the trained and hybrid evaluators in a new directory.")
    parser.add_argument("--opponent", choices=("material", "random"), default="material")
    parser.add_argument("--opponent-depth", type=int)
    parser.add_argument("--exclude", type=Path, nargs="+", default=())
    parser.add_argument("--openings", type=Path, help="Replay a saved set or its requested prefix.")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.candidate is not None:
            from match_eval import run_match

            if args.out is None or args.hybrid_out is not None:
                parser.error("--candidate requires --out")
            run_match(args.candidate, args.opponent, args.depth, args.opponent_depth,
                      args.opening_pairs, args.seed, args.out, exclude=args.exclude,
                      openings_file=args.openings, randomize=args.randomize, workers=args.workers)
        elif args.hybrid_out is None:
            evaluate_run(args.run, args.depth, args.opening_pairs, args.seed)
        else:
            evaluate_hybrid(args.run, args.hybrid_out, args.depth, args.opening_pairs, args.seed)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
