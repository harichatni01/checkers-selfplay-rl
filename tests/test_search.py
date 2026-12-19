import random

import pytest

from game import legal_moves, new_board, outcome, signed_result, successors
from search import hybrid_value, material, negamax


def exhaustive(board, depth):
    winner, _ = outcome(board)
    if winner is not None:
        return 100 * signed_result(winner, board.turn)
    if depth == 0:
        return material(board)
    return max(-exhaustive(child, depth - 1) for _, child in successors(board))


def test_material_uses_turn_and_king_value():
    assert material(new_board("B:W14:BK9")) == 1
    assert material(new_board("W:W14:BK9")) == -1


def test_immediate_win_beats_nonwinning_capture_at_depth_one():
    board = new_board("B:W14,23:B9,10")
    score, move = negamax(board, material, depth=1)
    assert score == 100
    assert move.steps_move == [9, 18, 27]


def test_depth_two_matches_exhaustive_and_preserves_board():
    board = new_board("B:WK14,23:BK9,10")
    before = board.fen, board.turn, list(board.fens), list(board.move_stack)
    score, _ = negamax(board, material)
    assert score == exhaustive(board, 2)
    assert (board.fen, board.turn, board.fens, board.move_stack) == before


def test_hybrid_normalizes_weighted_material_for_the_mover():
    def neural(_):
        return 0.4

    assert hybrid_value(new_board("B:W14:BK9"), neural) == pytest.approx(0.3 + 0.25 / 3)
    assert hybrid_value(new_board("W:W14:BK9"), neural) == pytest.approx(0.3 - 0.25 / 3)


def test_terminal_score_bypasses_hybrid():
    def evaluate(board):
        pytest.fail(f"Evaluated terminal position {board.fen}")

    assert negamax(new_board("W:W:B18"), evaluate, depth=0) == (-100, None)


def test_root_ties_match_exhaustive_windows_on_thirty_positions():
    class RecordChoices:
        def choice(self, moves):
            self.paths = [tuple(move.steps_move) for move in moves]
            return moves[-1]

    rng = random.Random(71)
    board = new_board()
    for index in range(30):
        if outcome(board)[0] is not None:
            board = new_board()
        board.push(rng.choice(legal_moves(board)))
        if outcome(board)[0] is not None:
            board = new_board()
            board.push(rng.choice(legal_moves(board)))
        evaluate = material if index % 2 else lambda b: material(b) * 0.9e-6
        scores = [(-negamax(child, evaluate, 1)[0], tuple(move.steps_move)) for move, child in successors(board)]
        best = max(score for score, _ in scores)
        choices = RecordChoices()
        actual, move = negamax(board, evaluate, rng=choices)
        assert actual == best
        assert choices.paths == [path for score, path in scores if score >= best - 1e-6]
        assert tuple(move.steps_move) == choices.paths[-1]
