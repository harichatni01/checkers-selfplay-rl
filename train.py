import argparse
import math
import random
from collections import deque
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
    "learning_rate": 0.001,
    "epsilon_start": 1.0,
    "epsilon_end": 0.1,
    "epsilon_decay_fraction": 0.8,
    "turn_limit": TURN_LIMIT,
    "torch_threads": 1,
}


def epsilon_for_game(game_index, games):
    decay_games = math.ceil(games * SETTINGS["epsilon_decay_fraction"])
    progress = min(1.0, game_index / max(1, decay_games - 1))
    start, end = SETTINGS["epsilon_start"], SETTINGS["epsilon_end"]
    return (1 - progress) * start + progress * end


@torch.no_grad()
def choose_successor(board, model, rng, epsilon):
    if rng.random() < epsilon:
        return board.copy().push(rng.choice(legal_moves(board)))

    children = [child for _, child in successors(board)]
    positions = torch.tensor([encode(child) for child in children], dtype=torch.float32)
    scores = -model(positions)
    for index, child in enumerate(children):
        winner, _ = outcome(child)
        if winner is not None:
            scores[index] = signed_result(winner, board.turn)
    return children[scores.argmax().item()]


def transition(board, child):
    winner, _ = outcome(child)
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


def update_model(model, optimizer, batch):
    states, next_states, terminal, results = zip(*batch)
    targets = td_targets(model, next_states, terminal, results, SETTINGS["gamma"])
    predictions = model(torch.tensor(states, dtype=torch.float32))
    loss = smooth_l1_loss(predictions, targets)
    value = loss.item()
    if not math.isfinite(value):
        raise RuntimeError("Training loss became non-finite.")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return value


def train(games, seed, out):
    if games < 1:
        raise ValueError("games must be positive")
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(SETTINGS["torch_threads"])
    model = ValueNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["learning_rate"])
    replay = deque(maxlen=SETTINGS["replay_capacity"])
    metadata = dict(seed=seed, settings=SETTINGS, planned_games=games)
    torch.save(dict(metadata, model_state=model.state_dict(), completed_games=0, updates=0), out / "untrained.pt")
    batch_size = SETTINGS["batch_size"]
    updates = 0
    loss = None
    for game_index in range(games):
        board = new_board()
        epsilon = epsilon_for_game(game_index, games)
        while outcome(board)[0] is None:
            child = choose_successor(board, model, rng, epsilon)
            replay.append(transition(board, child))
            board = child
            if len(replay) >= batch_size:
                loss = update_model(model, optimizer, rng.sample(replay, batch_size))
                updates += 1
        if (game_index + 1) % 25 == 0:
            print(f"Games: {game_index + 1}/{games}, updates: {updates}", flush=True)

    elapsed = perf_counter() - started
    torch.save(dict(metadata, model_state=model.state_dict(), completed_games=games,
                    updates=updates, final_loss=loss, elapsed_seconds=elapsed), out / "final.pt")
    print(f"Completed {games} games in {elapsed:.2f}s, updates: {updates}, final loss: {loss}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a checkers value network on CPU.")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        train(args.games, args.seed, args.out)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
