import argparse
import csv
import math
import random
from collections import deque
from copy import deepcopy
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import smooth_l1_loss

from game import TURN_LIMIT, encode, legal_moves, new_board, outcome, signed_result, successors
from model import ValueNetwork


SETTINGS = {
    "replay_capacity": 10_000,
    "batch_size": 64,
    "gamma": 0.99,
    "target_sync_updates": 0,
    "checkpoint_every": 0,
    "learning_rate": 0.001,
    "epsilon_start": 1.0,
    "epsilon_end": 0.1,
    "epsilon_decay_fraction": 0.8,
    "turn_limit": TURN_LIMIT,
    "torch_threads": 1,
}


def epsilon_for_game(game_index, games, settings=SETTINGS):
    decay_games = math.ceil(games * settings["epsilon_decay_fraction"])
    progress = min(1.0, game_index / max(1, decay_games - 1))
    start, end = settings["epsilon_start"], settings["epsilon_end"]
    return (1 - progress) * start + progress * end


@torch.no_grad()
def choose_successor(board, model, rng, epsilon, ending=outcome):
    if rng.random() < epsilon:
        return board.copy().push(rng.choice(legal_moves(board)))

    children = [child for _, child in successors(board)]
    positions = torch.tensor([encode(child) for child in children], dtype=torch.float32)
    scores = -model(positions)
    for index, child in enumerate(children):
        winner, _ = ending(child)
        if winner is not None:
            scores[index] = signed_result(winner, board.turn)
    return children[scores.argmax().item()]


def transition(board, child, ending=outcome):
    winner, _ = ending(child)
    if winner is None:
        return encode(board), encode(child), False, 0
    return encode(board), None, True, signed_result(winner, board.turn)


@torch.no_grad()
def td_targets(model, next_states, terminal, results, gamma):
    # The successor belongs to the other player. Terminal results already face the mover.
    targets = torch.tensor(results, dtype=torch.float32)
    live = [not done for done in terminal]
    if any(live):
        positions = torch.tensor([state for state in next_states if state is not None], dtype=torch.float32)
        targets[live] = -gamma * model(positions)
    return targets


def update_model(model, optimizer, batch, settings=SETTINGS, target=None, updates=0):
    states, next_states, terminal, results = zip(*batch)
    targets = td_targets(model if target is None else target, next_states, terminal, results, settings["gamma"])
    predictions = model(torch.tensor(states, dtype=torch.float32))
    loss = smooth_l1_loss(predictions, targets)
    value = loss.item()
    if not math.isfinite(value):
        raise RuntimeError("Training loss became non-finite.")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if target is not None and (updates + 1) % settings["target_sync_updates"] == 0:
        target.load_state_dict(model.state_dict())
    return value


def train(games, seed, out, overrides=None):
    if games < 1:
        raise ValueError("games must be positive")
    settings = {**SETTINGS, **(overrides or {})}
    sync = settings["target_sync_updates"]
    checkpoint_every = settings["checkpoint_every"]
    if not 0 <= settings["gamma"] <= 1 or min(sync, checkpoint_every) < 0:
        raise ValueError("Gamma must be in [0, 1] and update/checkpoint intervals must be nonnegative")
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(settings["torch_threads"])
    model = ValueNetwork()
    target = deepcopy(model) if sync else None
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    replay = deque(maxlen=settings["replay_capacity"])
    ending = partial(outcome, turn_limit=settings["turn_limit"])
    metadata = dict(seed=seed, settings=settings, planned_games=games)
    batch_size = settings["batch_size"]
    updates = 0
    loss = None
    window_losses = []

    def save(name, completed, elapsed):
        torch.save(dict(metadata, model_state=model.state_dict(), completed_games=completed,
                        updates=updates, final_loss=loss, elapsed_seconds=elapsed), out / name)

    save("untrained.pt", 0, 0.0)
    with (out / "train_log.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(("games", "updates", "mean_loss", "elapsed_seconds"))
        for game_index in range(games):
            board = new_board()
            epsilon = epsilon_for_game(game_index, games, settings)
            while ending(board)[0] is None:
                child = choose_successor(board, model, rng, epsilon, ending)
                replay.append(transition(board, child, ending))
                board = child
                if len(replay) >= batch_size:
                    loss = update_model(model, optimizer, rng.sample(replay, batch_size), settings, target, updates)
                    window_losses.append(loss)
                    updates += 1
            completed = game_index + 1
            elapsed = perf_counter() - started
            if checkpoint_every and completed % checkpoint_every == 0:
                save(f"games_{completed:05d}.pt", completed, elapsed)
            if completed % 100 == 0 or completed == games:
                mean_loss = math.fsum(window_losses) / len(window_losses) if window_losses else None
                print(f"Games: {completed}/{games}, updates: {updates}, mean loss: {mean_loss}", flush=True)
                log.writerow((completed, updates, mean_loss, elapsed))
                file.flush()
                window_losses.clear()

    save("final.pt", games, elapsed)
    print(f"Completed {games} games in {elapsed:.2f}s, updates: {updates}, final loss: {loss}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a checkers value network on CPU.")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--target-sync", dest="target_sync_updates", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    args = parser.parse_args()
    try:
        overrides = {key: value for key, value in vars(args).items() if key in SETTINGS and value is not None}
        train(args.games, args.seed, args.out, overrides)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
