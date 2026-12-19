from collections import defaultdict
import json
import subprocess
import sys
from time import perf_counter

import game
from evaluate import game_records, generate_openings, summarize
from game import outcome
from match_eval import bootstrap_ci
from report import decisive_stats, decisive_table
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


def test_upgrade_seed_sets_are_disjoint():
    used = set()
    for seed, pairs in ((303, 50), (404, 30), (505, 100)):
        positions = {board.fen for board in generate_openings(pairs, seed, used)}
        assert len(positions) == pairs and positions.isdisjoint(used)
        used.update(positions)


def test_bootstrap_resamples_whole_pairs():
    rows = [dict(opening_id=opening, result="win") for opening in range(20) for _ in range(2)]
    assert bootstrap_ci(rows) == (100, 100)
    for row in rows:
        if row["opening_id"] % 2:
            row["result"] = "loss"
    low, high = bootstrap_ci(rows)
    assert low < 50 < high


def test_decisive_share_resamples_complete_opening_pairs():
    results = ("win", "loss", "draw", "draw", "draw", "draw", "draw", "draw")
    rows = [dict(opening_id=i // 2, result=result, termination="turn_cutoff" if i >= 4 else "official")
            for i, result in enumerate(results)]
    stats = decisive_stats(rows)
    assert (stats["games"], stats["cutoff_draws"], stats["decisive_games"]) == (8, 4, 2)
    assert (stats["wins"], stats["losses"], stats["win_share"]) == (1, 1, 50)
    assert (stats["ci_low"], stats["ci_high"]) == (50, 50)
    assert 0 < stats["skipped_resamples"] < 2000


def test_decisive_share_is_undefined_when_all_games_draw():
    rows = [dict(opening_id=i // 2, result="draw", termination="turn_cutoff") for i in range(8)]
    stats = decisive_stats(rows)
    assert stats["decisive_games"] == 0 and stats["skipped_resamples"] == 2000
    assert stats["win_share"] is stats["ci_low"] is stats["ci_high"] is None
    assert "No decisive games" in decisive_table([dict(stats, label="Fixture")])


def test_cli_parallel_games_match_serial(tmp_path):
    command = [sys.executable, "evaluate.py", "--candidate", "material", "--opponent", "random",
               "--depth", "1", "--opening-pairs", "2", "--seed", "161", "--randomize"]
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    started = perf_counter()
    subprocess.run([*command, "--workers", "1", "--out", str(serial)], check=True, timeout=60)
    assert perf_counter() - started < 60
    subprocess.run([*command, "--workers", "2", "--out", str(parallel)], check=True, timeout=60)
    assert (parallel / "games.csv").read_bytes() == (serial / "games.csv").read_bytes()
    assert (parallel / "openings.csv").read_bytes() == (serial / "openings.csv").read_bytes()
    summary = json.loads((parallel / "summary.json").read_text())
    assert summary["opening_pairs"] == 2 and summary["games"] == 4
    assert summary["ci_low"] <= summary["score_pct"] <= summary["ci_high"]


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
