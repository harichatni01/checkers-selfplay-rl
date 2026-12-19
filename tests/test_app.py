from pathlib import Path
from random import Random

import torch
from draughts import BLACK, WHITE
from streamlit.testing.v1 import AppTest

from app import board_html
from game import legal_moves, new_board, outcome
from model import ValueNetwork, load_model


def render_test_app(checkpoint):
    from app import show_app

    show_app(checkpoint)


def test_app_move_selection_terminal_and_restart(tmp_path):
    checkpoint = tmp_path / "value.pt"
    torch.save({"model_state": ValueNetwork().state_dict()}, checkpoint)
    app = AppTest.from_function(render_test_app, args=(checkpoint,), default_timeout=10).run()
    assert not app.exception
    initial = app.session_state.board.fen
    assert app.selectbox[0].value == 2
    app.selectbox(key="move").select_index(0).run()
    assert not app.exception
    assert app.session_state.board.fen == initial
    app.button(key="play").click().run()
    assert not app.exception
    assert len(app.session_state.board.move_stack) == 2

    app.session_state.board = new_board("B:W14,23:B9")
    app.run()
    assert app.selectbox(key="move").options == ["9x18x27"]
    app.selectbox(key="move").select("9x18x27").run()
    app.button(key="play").click().run()
    assert not app.exception
    assert outcome(app.session_state.board)[1] == "official_win"
    assert len(app.session_state.board.move_stack) == 1
    assert app.button(key="play").disabled

    app.button(key="restart").click().run()
    assert not app.exception
    assert app.session_state.board.fen == initial
    assert len(app.session_state.board.move_stack) == 0


def test_board_and_missing_checkpoint(tmp_path):
    assert 'aria-label="Square 9, Black king"' in board_html(new_board("B:W14:BK9"))
    app = AppTest.from_function(render_test_app, args=(tmp_path / "missing.pt",), default_timeout=10).run()
    assert not app.exception
    assert "Train a checkpoint" in app.info[0].value
    assert app.get("code")


def test_white_starts_after_legal_computer_move_and_restart(tmp_path):
    checkpoint = tmp_path / "value.pt"
    torch.save({"model_state": ValueNetwork().state_dict()}, checkpoint)
    app = AppTest.from_function(render_test_app, args=(checkpoint,), default_timeout=10).run()
    app.radio(key="side").set_value(WHITE).run()
    initial_paths = [move.steps_move for move in legal_moves(new_board())]
    for _ in range(2):
        assert not app.exception
        board = app.session_state.board
        assert board.turn == WHITE and len(board.move_stack) == 1
        assert board.move_stack[0].steps_move in initial_paths
        assert app.selectbox(key="move").options
        app.button(key="restart").click().run()
    app.radio(key="side").set_value(BLACK).run()
    assert app.session_state.board.fen == new_board().fen


def test_checkbox_shows_current_player_value(tmp_path):
    checkpoint = tmp_path / "value.pt"
    torch.save({"model_state": ValueNetwork().state_dict()}, checkpoint)
    app = AppTest.from_function(render_test_app, args=(checkpoint,), default_timeout=10).run()
    assert not app.metric
    app.checkbox(key="show_value").check().run()
    assert not app.exception
    assert app.metric[0].label == "Network value for Black to move"
    assert app.metric[0].value == f"{load_model(checkpoint).evaluate(new_board()):+.3f}"
    assert any(caption.value == "learned value, not a probability" for caption in app.caption)


def test_v1_full_game_through_app_controls():
    checkpoint = Path("runs/main/final.pt")
    app = AppTest.from_function(render_test_app, args=(checkpoint,), default_timeout=10).run()
    rng = Random(101)
    while app.selectbox(key="move").options:
        selector = app.selectbox(key="move")
        selector.select_index(rng.randrange(len(selector.options))).run()
        app.button(key="play").click().run()
        assert not app.exception
    assert len(app.session_state.board.move_stack) == 156
    assert outcome(app.session_state.board) == (WHITE, "official_win")
    assert app.button(key="play").disabled
