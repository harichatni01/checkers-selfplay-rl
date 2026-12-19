import argparse
import random

from draughts import BLACK, WHITE, Board


TURN_LIMIT = 200


def new_board(fen="startpos"):
    return Board(variant="english", fen=fen)


def legal_moves(board):
    return sorted(board.legal_moves(), key=lambda move: move.steps_move)


def successors(board):
    for move in legal_moves(board):
        yield move, board.copy().push(move)


def outcome(board, turn_limit=None):
    winner = board.winner()
    if winner is not None:
        return winner, "official_win" if winner else "official_draw"
    if len(board.move_stack) >= (TURN_LIMIT if turn_limit is None else turn_limit):
        return 0, "turn_cutoff"
    return None, None


def signed_result(winner, player):
    if winner == 0:
        return 0
    return 1 if winner == player else -1


def pieces(board):
    for color, field in zip((WHITE, BLACK), board.fen.split(":")[1:]):
        for token in field[1:].split(","):
            if token:
                yield color, token.startswith("K"), int(token.lstrip("K"))


def encode(board):
    turn = board.turn
    features = [0.0] * 128
    for color, king, square in pieces(board):
        # English PDN numbers each row in order from Black's end of the board.
        index = square - 1 if turn == BLACK else 32 - square
        plane = 2 * (color != turn) + king
        features[32 * plane + index] = 1.0
    return tuple(features)


def random_game(seed):
    rng = random.Random(seed)
    board = new_board()
    while outcome(board)[0] is None:
        board.push(rng.choice(legal_moves(board)))
    return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play a seeded random checkers game.")
    parser.add_argument("--seed", type=int, default=7)
    board = random_game(parser.parse_args().seed)
    winner, reason = outcome(board)
    print(f"Turns: {len(board.move_stack)}, winner: {winner}, termination: {reason}")
