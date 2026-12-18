from collections import defaultdict

import game
from evaluate import game_records, generate_openings, summarize
from game import outcome
from search import material


def test_openings_are_distinct_seeded_and_six_turns():
    openings = generate_openings(20, 101)
    assert all(len(board.move_stack) == 6 and outcome(board)[0] is None for board in openings)
    fens = [board.fen for board in openings]
    assert len(set(fens)) == 20
    assert fens == [board.fen for board in generate_openings(20, 101)]


def test_opening_generation_skips_excluded_positions():
    excluded = {board.fen for board in generate_openings(3, 101)}
    assert {board.fen for board in generate_openings(3, 101, excluded)}.isdisjoint(excluded)


def test_every_matchup_swaps_colors_and_records_cutoff(monkeypatch):
    openings = generate_openings(2, 101)
    monkeypatch.setattr(game, "TURN_LIMIT", 7)
    matchups = [("trained", material, "material", material), ("trained", material, "random", None)]
    records = list(game_records(openings, matchups, 2, 101))
    colors = defaultdict(set)
    for row in records:
        colors[row["matchup"], row["opening_id"]].add((row["black"], row["white"]))
        assert row["result"] == "draw"
        assert row["termination"] == "turn_cutoff"
    assert len(colors) == 4
    for (_, opening), assignments in colors.items():
        assert opening in (1, 2)
        assert len(assignments) == 2
        assert all((white, black) in assignments for black, white in assignments)
    for result in summarize(records).values():
        assert result == dict(games=4, wins=0, draws=4, losses=0, score_pct=50.0)
    for result in summarize(records, split_draws=True).values():
        assert result["official_draws"] == 0
        assert result["cutoff_draws"] == 4
