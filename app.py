import argparse
from pathlib import Path

import streamlit as st
from draughts import BLACK, WHITE

from game import legal_moves, new_board, outcome, pieces
from model import load_model
from search import negamax


COLORS = {BLACK: "Black", WHITE: "White"}
STYLE = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 65rem; }
.checker-board { display: grid; grid-template-columns: repeat(8, 1fr);
    max-width: 36rem; overflow: hidden; border: 0.35rem solid #1d352f; border-radius: 0.65rem; }
.checker-square { aspect-ratio: 1; position: relative; display: grid; place-items: center;
    background: #f2e4c8; }
.checker-playable { background: #42675a; }
.checker-number { position: absolute; top: 5%; left: 7%; color: #fff4da; z-index: 1;
    font: 600 clamp(0.55rem, 1.4vw, 0.8rem)/1 system-ui, sans-serif; }
.checker-piece { width: 68%; aspect-ratio: 1; border-radius: 50%; display: grid; place-items: center;
    box-shadow: inset 0 0 0 0.12rem #8885, inset 0 0 0 0.31rem #8883, 0 0.16rem 0.18rem #0008;
    font: 750 clamp(0.65rem, 2vw, 1.35rem)/1 system-ui, sans-serif; }
.checker-black { background: #1c2021; color: #fff4da; }
.checker-white { background: #fdf9e9; color: #22291f; }
</style>
"""


def board_html(board):
    occupied = {square: (COLORS[color], king) for color, king, square in pieces(board)}
    cells = []
    square = 0
    for row in range(8):
        for column in range(8):
            if (row + column) % 2 == 0:
                cells.append('<div class="checker-square" aria-hidden="true"></div>')
                continue
            square += 1
            color, king = occupied.get(square, (None, False))
            description = f"{color} {'king' if king else 'man'}" if color else "empty"
            piece = f'<span class="checker-piece checker-{color.lower()}">{"K" if king else ""}</span>' if color else ""
            cells.append(f'<div class="checker-square checker-playable" role="img" '
                         f'aria-label="Square {square}, {description}">'
                         f'<span class="checker-number">{square}</span>{piece}</div>')
    return STYLE + '<div class="checker-board" role="group" aria-label="Checkers board">' + "".join(cells) + "</div>"


def move_label(move):
    return ("x" if move.captures else "–").join(map(str, move.steps_move))


def restart():
    st.session_state.board = new_board()
    st.session_state.move = None


def play(selected_moves, evaluator, depth):
    board = st.session_state.board
    selected = st.session_state.move
    if outcome(board)[0] is not None or board.turn != BLACK or selected not in selected_moves:
        return
    next_board = board.copy().push(selected_moves[selected])
    if outcome(next_board)[0] is None:
        _, reply = negamax(next_board, evaluator, depth)
        next_board.push(reply)
    st.session_state.board = next_board
    st.session_state.move = None


@st.cache_resource
def checkpoint_model(path):
    return load_model(path)


def show_app(checkpoint):
    st.set_page_config(page_title="English Checkers", layout="wide")
    if "board" not in st.session_state:
        restart()
    board = st.session_state.board
    winner, reason = outcome(board)

    st.title("English Checkers")
    display, controls = st.columns([3, 2], gap="large")
    with display:
        st.html(board_html(board))
    with controls:
        st.caption("You play Black. The computer plays White. K marks a king.")
        if winner is None:
            st.subheader(f"{COLORS[board.turn]} to move")
        elif winner == 0:
            st.subheader("Draw · 200-turn limit" if reason == "turn_cutoff" else "Draw")
        else:
            st.subheader(f"{COLORS[winner]} wins")
        if board.move_stack:
            st.caption(f"Turn {len(board.move_stack)} · Last move {move_label(board.move_stack[-1])}")

        if checkpoint.is_file():
            model = checkpoint_model(checkpoint)
            depth = st.selectbox("Search depth", [1, 2, 3], index=1)
            choices = {move_label(move): move for move in legal_moves(board)} if winner is None else {}
            st.selectbox("Legal move", list(choices), key="move", index=None, disabled=not choices)
            st.button("Play move", key="play", type="primary", disabled=st.session_state.move not in choices,
                      on_click=play, args=(choices, model.evaluate, depth))
        else:
            st.info("Train a checkpoint in a new run directory, then launch the demo with that checkpoint.")
            st.code("python train.py --games 500 --seed 7 --out runs/demo\n"
                    "streamlit run app.py --server.address 127.0.0.1 -- --checkpoint runs/demo/final.pt",
                    language="bash")
        st.button("Restart", key="restart", on_click=restart)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play English checkers against a saved model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/main/final.pt"))
    show_app(parser.parse_args().checkpoint)
