from math import inf

from game import outcome, pieces, signed_result, successors


def material(board):
    return sum((1 + king) * (1 if color == board.turn else -1)
               for color, king, _ in pieces(board))


def hybrid_value(board, neural):
    own = opposing = 0
    player = board.turn
    for color, king, _ in pieces(board):
        if color == player:
            own += 1 + king
        else:
            opposing += 1 + king
    return 0.75 * neural(board) + 0.25 * (own - opposing) / (own + opposing)


def negamax(board, evaluate, depth=2, alpha=-inf, beta=inf):
    winner, _ = outcome(board)
    if winner is not None:
        return 100 * signed_result(winner, board.turn), None
    if depth == 0:
        return evaluate(board), None

    best_score, best_move = -inf, None
    for move, child in successors(board):
        score, _ = negamax(child, evaluate, depth - 1, -beta, -alpha)
        score = -score
        if score > best_score:
            best_score, best_move = score, move
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best_score, best_move
