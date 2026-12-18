import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from draughts import BLACK, WHITE

from game import legal_moves, new_board, outcome, signed_result
from model import load_model
from search import material, negamax


GAME_FIELDS = ("matchup", "opening_id", "seed", "black", "white", "result", "turns", "depth", "termination")


def generate_openings(count, seed):
    rng = random.Random(seed)
    openings = {}
    for _ in range(max(1000, count * 20)):
        board = new_board()
        for _ in range(6):
            if outcome(board)[0] is not None:
                break
            board.push(rng.choice(legal_moves(board)))
        if outcome(board)[0] is None:
            openings.setdefault(board.fen, board)
            if len(openings) == count:
                return list(openings.values())
    raise ValueError(f"Could not generate {count} distinct openings")


def play_game(opening, agents, depth, rng):
    board = opening.copy()
    while True:
        winner, termination = outcome(board)
        if winner is not None:
            return winner, termination, len(board.move_stack)
        evaluator = agents[board.turn]
        if evaluator is None:
            move = rng.choice(legal_moves(board))
        else:
            _, move = negamax(board, evaluator, depth)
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


def summarize(records):
    counts = {}
    for row in records:
        counts.setdefault(row["matchup"], Counter())[row["result"]] += 1
    summary = {}
    for matchup, results in counts.items():
        wins, draws, losses = (results[key] for key in ("win", "draw", "loss"))
        games = wins + draws + losses
        summary[matchup] = dict(games=games, wins=wins, draws=draws, losses=losses,
                                score_pct=100 * (wins + 0.5 * draws) / games)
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
    with (run / "openings.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("opening_id", "seed", "moves", "fen"))
        for opening_id, board in enumerate(openings, start=1):
            moves = [("x" if move.captures else "-").join(map(str, move.steps_move)) for move in board.move_stack]
            writer.writerow((opening_id, seed, " ".join(moves), board.fen))

    games_path = run / "games.csv"
    with games_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=GAME_FIELDS)
        writer.writeheader()
        for index, row in enumerate(game_records(openings, matchups, depth, seed), start=1):
            writer.writerow(row)
            if index % (2 * opening_pairs) == 0:
                print(f"Finished {row['matchup']} ({index} games total)", flush=True)
    with games_path.open(newline="", encoding="utf-8") as file:
        summary = summarize(csv.DictReader(file))
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Evaluation time: {perf_counter() - started:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare checkers agents from paired openings.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--opening-pairs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    try:
        evaluate_run(args.run, args.depth, args.opening_pairs, args.seed)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
