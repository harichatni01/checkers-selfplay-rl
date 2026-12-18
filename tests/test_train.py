import math

import pytest
import torch
from torch import nn

import game
from game import new_board, outcome, successors
from model import load_model
from train import td_targets, train, transition


def test_td_targets_for_live_win_and_cutoff(monkeypatch):
    value = nn.Sequential(nn.Linear(128, 1), nn.Flatten(0))
    with torch.no_grad():
        value[0].weight.zero_()
        value[0].bias.fill_(0.8)
    board = new_board()
    _, child = next(successors(board))
    live = transition(board, child)
    monkeypatch.setattr(game, "TURN_LIMIT", 1)
    assert outcome(child) == (0, "turn_cutoff")
    cutoff = transition(board, child)
    forced = new_board("B:W14:B9")
    _, finished = next(successors(forced))
    assert outcome(finished) == (forced.turn, "official_win")
    win = transition(forced, finished)
    _, next_states, terminal, results = zip(live, win, cutoff)
    targets = td_targets(value, next_states, terminal, results, 0.99)
    assert not targets.requires_grad
    assert targets.tolist() == pytest.approx([-0.792, 1, 0])


def test_training_updates_and_reloads_checkpoint(tmp_path):
    out = tmp_path / "test-run"
    model = train(3, 7, out)
    initial = load_model(out / "untrained.pt")
    final = load_model(out / "final.pt")
    saved = torch.load(out / "final.pt", weights_only=True)
    assert saved["updates"] > 0
    assert math.isfinite(saved["final_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(initial.parameters(), final.parameters()))
    assert model.evaluate(new_board()) == final.evaluate(new_board())
    with pytest.raises(FileExistsError):
        train(1, 7, out)
