from game import new_board, outcome, signed_result, successors
from search import material, negamax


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
