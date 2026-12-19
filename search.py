from math import inf, nextafter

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


def negamax(board, evaluate, depth=2, alpha=-inf, beta=inf, rng=None):
    winner, _ = outcome(board)
    if winner is not None:
        return 100 * signed_result(winner, board.turn), None
    if depth == 0:
        return evaluate(board), None

    best_score, best_move = -inf, None
    root_scores = [] if rng is not None else None
    tolerance = 1e-6
    for move, child in successors(board):
        if root_scores is None:
            score, _ = negamax(child, evaluate, depth - 1, -beta, -alpha)
        else:
            # A bound at the edge of the tie window must fall strictly outside it.
            root_alpha = nextafter(best_score - tolerance, -inf)
            score, _ = negamax(child, evaluate, depth - 1, -inf, -root_alpha)
            root_scores.append((-score, move))
        score = -score
        if score > best_score:
            best_score, best_move = score, move
        alpha = max(alpha, score)
        if root_scores is None and alpha >= beta:
            break
    if root_scores is not None:
        best_move = rng.choice([move for score, move in root_scores if score >= best_score - tolerance])
    return best_score, best_move
