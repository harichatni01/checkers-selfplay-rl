# How our checkers agent learns and plays

We built an English checkers opponent. **Training** teaches a network to rate positions through self-play. **Search** uses those ratings to choose moves. We tested it against a piece-counting bot, and the app loads a saved trained model called a *checkpoint*. [Play locally](../README.md#play-locally)

## From board to prediction

**Game rules.** The `pydraughts` library handles legal moves, mandatory captures, and game endings. The agent decides which legal move to play.

**Board encoding.** Each of the 32 playable squares has four indicators for your regular piece, your king, an opposing regular piece, and an opposing king. An empty square has four zeros. Your king sets only the “your king” indicator to one. For White’s turns, we rotate the board to keep the input oriented for the mover.

**Value network.** A multilayer perceptron (MLP) is a neural network that combines inputs in layers. Ours has `128 inputs → 64 hidden units → 1 score`. Each hidden unit combines the inputs using adjustable *weights*. ReLU sets negative hidden values to zero, so units can switch on for particular combinations of inputs. The final function, tanh, keeps the score between −1 and +1. Positive scores favor the mover.

## How it learns

**Self-play and exploration.** The same network plays both sides and learns from the experience. This is *reinforcement learning*. The chance of choosing a random legal move drops from 100% to 10% during training. Otherwise the agent picks the move that leads to the best immediate position. This is called *epsilon-greedy*, where epsilon is the chance of exploring randomly.

**Temporal-difference learning (TD).** After each move, we use the next position’s prediction to teach the network about the previous position. If White is about to move and the network predicts `+0.8` for White, the target for Black’s previous position is `−0.99 × 0.8 = −0.792`. The minus sign flips the perspective and `0.99` slightly reduces the influence of the next prediction. A finished game supplies the actual outcome from the mover’s side, `+1` for a win, `0` for a draw, or `−1` for a loss.

If the network had scored Black’s previous position at `−0.3`, this update pushes that score toward `−0.792`. Positions near a win can learn from the actual outcome, and earlier positions can learn from those improved estimates in later updates.

**Replay buffer.** Each experience stores the position before a move and either the next position or the final outcome. Sampling 64 experiences from a buffer of up to 10,000 mixes older and newer moves in one update.

**Loss and optimizer.** Smooth L1 measures how far the prediction is from the target and softens the influence of larger misses. *Backpropagation* works out how each weight affects that error. *Adam* uses those calculations to adjust the weights.

## How it picks a move

**Negamax** looks ahead through legal moves and assumes the opponent chooses their strongest reply. It flips the score as it works back up the tree because a position that favors your opponent hurts you. At depth two it looks one full turn ahead for each side. A multi-jump still counts as a single turn.

**Alpha-beta pruning** saves work. Suppose move A leaves you with an estimated score of `+0.2` after the opponent’s best reply. If the opponent already has a reply to move B that leaves you at `−0.4`, the search can stop checking B’s other replies. The opponent can always choose the reply you already found.

**Material baseline.** At the search limit, the learned bot scores positions with its network. The comparison bot uses the same search and scores the difference in pieces, counting a regular piece as one point and a king as two. Giving both bots the same search depth lets us compare how they judge positions.

## How we checked it

We trained three runs for 10,000 games each, using a different *random seed* for each run. A seed is a starting number that makes random choices repeatable. We also tested turning off the discount and using a separate, periodically copied network to compute steadier TD targets. The original discounted setup scored best in that comparison, so it was used for the main runs. [Training comparison](../runs/v2/ab/summary.csv)

**Paired openings.** The main test used 100 starting positions set aside for evaluation. Each position was played twice with colors swapped, so each bot had a turn playing from either side of the same opening. A win earns one point and a draw earns half. For example, seed 8 scored `(56 wins + 119 draws × 0.5) ÷ 200 games = 57.75%`.

**Paired bootstrap.** To see how much the score might vary with the openings, we repeatedly sample whole two-game pairs from the results, allowing repeats, and recalculate the score. The middle 95% of those scores gives the reported interval. Seed 8’s depth-two interval was 53.75% to 62.00%, above the even score of 50%. The other two intervals included 50%, leaving room for either side to be stronger on a different sample.

**What the result tells us.** More than half of each upgraded run’s depth-two games against material reached the 200-turn limit. Those games counted as draws, so the main score reflects how often the agent avoided losing as well as how often it won. A smaller depth-three check reused the same openings at both depths and found that two of the three runs beat material on that sample. [Full results](../runs/v2/results.md) · [Depth-three check](../runs/v2/depth3.md)
