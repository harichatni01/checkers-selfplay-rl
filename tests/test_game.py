from draughts import BLACK, WHITE

from game import legal_moves, new_board, outcome, random_game, successors


def test_seeded_game_finishes():
    board = random_game(7)
    assert len(board.move_stack) == 40
    assert outcome(board) == (WHITE, "official_win")


def test_capture_excludes_quiet_moves():
    board = new_board("B:W14,23:B9,10")
    assert [move.steps_move for move in legal_moves(board)] == [[9, 18, 27], [10, 17]]


def test_multi_jump_is_one_complete_turn():
    board = new_board("B:W14,23:B9")
    [(move, child)] = successors(board)
    assert move.steps_move == [9, 18, 27]
    assert move.captures == [14, 23]
    assert board.turn == BLACK
    assert child.turn == WHITE
    assert len(child.move_stack) == 1
    assert child.fens[:-1] == board.fens
    assert outcome(child) == (BLACK, "official_win")


def test_copy_preserves_repetition_history():
    board = new_board("B:WK32:BK1")
    for path in ([1, 5], [32, 28], [5, 1], [28, 32]) * 2:
        board.push(next(move for move in legal_moves(board) if move.steps_move == path))
    assert outcome(board.copy()) == outcome(board) == (0, "official_draw")
