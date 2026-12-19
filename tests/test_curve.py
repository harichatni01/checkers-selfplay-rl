import csv

import curve
import game
from train import train


def test_curve_creates_outputs_and_reuses_completed_matchups(tmp_path, monkeypatch):
    runs = [tmp_path / "first", tmp_path / "second"]
    for seed, run in zip((7, 8), runs):
        train(4, seed, run, dict(checkpoint_every=2, turn_limit=10))
    monkeypatch.setattr(game, "TURN_LIMIT", 10)
    output = tmp_path / "output"
    rows = curve.build_curve(runs, output, pairs=2, workers=1, depth=1)
    with (output / "learning_curve.csv").open(newline="") as file:
        assert len(list(csv.DictReader(file))) == len(rows) == 4
    assert (output / "learning_curve.png").read_bytes().startswith(b"\x89PNG")
    reference = (output / "openings_404.csv").read_bytes()
    for openings in (output / "curve").glob("*/*/openings.csv"):
        assert openings.read_bytes() == reference

    def unexpected_match(*args, **kwargs):
        raise AssertionError("A completed match was evaluated again")

    monkeypatch.setattr(curve, "run_match", unexpected_match)
    assert curve.build_curve(runs, output, pairs=2, workers=1, depth=1) == rows
