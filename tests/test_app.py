import torch
from streamlit.testing.v1 import AppTest

from app import board_html
from game import new_board, outcome
from model import ValueNetwork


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
