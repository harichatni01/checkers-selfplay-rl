# Self-play English checkers

[![Tests](https://github.com/harichatni01/checkers-selfplay-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/harichatni01/checkers-selfplay-rl/actions/workflows/tests.yml)

The program learns to judge checkers positions by playing against itself, then uses those judgments to choose moves against a rule-based opponent.

A small CPU-only PyTorch value network learns English checkers through TD self-play. After 10,000 games per seed, the median seed scored **51.75%** against the depth-2 material bot on held-out openings (95% paired interval **47.99% to 55.75%**). This measures performance against a material-counting opponent at a shallow search depth.

![Learning curve for the training seeds and their mean loss](runs/v2/learning_curve.png)

Scores include half a point per draw. Intervals resample whole color-swapped opening pairs. The mean uses the seed scores, and the range shows how much those scores varied.

| Matchup | Opening pairs | Games | Wins | Draws | Losses | Cutoff draws | Score | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed 7 vs material | 100 | 200 | 35 | 137 | 28 | 119 | 51.75% | 47.99% to 55.75% |
| Seed 8 vs material | 100 | 200 | 56 | 119 | 25 | 102 | 57.75% | 53.75% to 62.00% |
| Seed 9 vs material | 100 | 200 | 29 | 144 | 27 | 127 | 50.50% | 46.50% to 54.50% |
| Seed mean | 100 shared | 200 per seed | – | – | – | – | 53.33% (50.50% to 57.75% across seeds) | – |
| v1 vs material | 100 | 200 | 18 | 63 | 119 | 52 | 24.75% | 20.50% to 29.50% |
| Seed 7 vs random | 50 | 100 | 98 | 1 | 1 | 0 | 98.50% | 96.00% to 100.00% |
| Seed 8 vs random | 50 | 100 | 99 | 0 | 1 | 0 | 99.00% | 97.00% to 100.00% |
| Seed 9 vs random | 50 | 100 | 95 | 4 | 1 | 0 | 97.00% | 94.00% to 99.50% |
| Material vs random | 50 | 100 | 100 | 0 | 0 | 0 | 100.00% | 100.00% to 100.00% |

The seed-level intervals support different conclusions.

- Seed 7 is on par with the depth-2 material bot.
- Seed 8 beats the depth-2 material bot.
- Seed 9 is on par with the depth-2 material bot.

## Secondary view, chosen after seeing the main results

This view was added after the first evaluation and reports the win share among games with a winner. Cutoff draws are real games the agent failed to finish, and each still contributes to the primary score.

| Matchup | Games | Cutoff draws | Decisive games | Wins | Losses | Decisive win share | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seed 7 vs material | 200 | 119 (59.5%) | 63 | 35 | 28 | 55.56% | 43.55% to 67.69% |
| Seed 8 vs material | 200 | 102 (51.0%) | 81 | 56 | 25 | 69.14% | 58.82% to 78.48% |
| Seed 9 vs material | 200 | 127 (63.5%) | 56 | 29 | 27 | 51.79% | 37.29% to 65.63% |
| v1 vs material | 200 | 52 (26.0%) | 137 | 18 | 119 | 13.14% | 8.03% to 18.98% |

Among decisive games, seeds 7 and 9 won and lost about equally often, seed 8 won more often, and v1 lost more often. [Decisive-game report](runs/v2/decisive.md)

## Secondary view, depth-three check

Both depths use the first 20 opening pairs from the earlier held-out set. The final checkpoints were selected before any of these openings were played.

| Training seed | Depth per side | Games | Wins | Draws | Losses | Cutoff draws | Score | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 2 | 40 | 4 | 29 | 7 | 26 | 46.25% | 38.75% to 55.00% |
| 7 | 3 | 40 | 16 | 17 | 7 | 13 | 61.25% | 52.50% to 70.00% |
| 8 | 2 | 40 | 8 | 27 | 5 | 25 | 53.75% | 45.00% to 63.75% |
| 8 | 3 | 40 | 20 | 15 | 5 | 7 | 68.75% | 58.75% to 78.75% |
| 9 | 2 | 40 | 7 | 26 | 7 | 24 | 50.00% | 40.00% to 60.00% |
| 9 | 3 | 40 | 10 | 20 | 10 | 11 | 50.00% | 40.00% to 60.00% |

The depth-three intervals show that seeds 7 and 8 beat material, and seed 9 is on par with material. With 40 games per seed, the intervals are wide and give a rough check of the effect of deeper search. [Depth-three report](runs/v2/depth3.md)

## Training comparison

The short comparison tested whether undiscounted targets and a separate target network helped. Variant A kept the original discount and learned from the online network. B removed the discount, and C also synchronized a separate target network at fixed intervals. A scored highest against material, so the main runs used its settings.

| Variant | Training games | Material score | 95% interval | Random score | Wins | Draws | Losses | Cutoff draws | Final loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3000 | 51.50% | 45.50% to 57.50% | 92.50% | 18 | 67 | 15 | 48 | 0.002078 |
| B | 3000 | 25.00% | 20.00% to 30.00% | 97.50% | 3 | 44 | 53 | 37 | 0.007381 |
| C | 3000 | 30.50% | 25.00% to 36.00% | 97.50% | 8 | 45 | 47 | 34 | 0.017518 |

The curve measures the checkpoint every 2,000 games. The final comparison uses the last checkpoint for each seed. The mean of the last three curve points shows how stable each seed was near the end of training.

| Training seed | Final training games | Final curve score | Mean of last three curve points |
| --- | --- | --- | --- |
| 7 | 10000 | 56.67% | 56.11% |
| 8 | 10000 | 60.00% | 58.06% |
| 9 | 10000 | 52.50% | 55.83% |

## How it works

pydraughts handles complete turns, including mandatory captures and multi-jumps. The encoder rotates White's view and builds four binary planes for own men, own kings, opposing men, and opposing kings. A fully connected network returns one signed value for the side to move.

Self-play samples transitions from a replay buffer. A live target is `-gamma × V(next)` because the next value is from the opponent's perspective. Terminal transitions use the actual result from the mover's perspective. Alpha-beta negamax uses the network or weighted material as its leaf evaluator. A king counts twice as much as a man.

Both agents play each opening as Black and as White. The seed-controlled tie-break is randomized at the root. The variant, curve, and final opening sets are distinct. The final report uses 100 shared opening pairs for the material matchups and their first 50 pairs for the random-opponent checks.

## Play locally

Tested on Windows with Python 3.12.10. Run from the project root in PowerShell.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. The demo loads [seed 7](runs/v2/seed7/final.pt) because it was the median scorer on the held-out material matchups. Choose a color, select a legal path, and press **Play move**. The computer opens when you play White. **Show network evaluation** displays the learned value for the side to move.

![Checkers demo showing the board and move controls](docs/demo.png)

## Reproduce

Use fresh output directories for reruns. [NOTES.md](NOTES.md) records exact commands and checks. `python -m pytest -q` passed 33 tests.

```powershell
python -m pytest -q
python train.py --games 10000 --seed 7 --checkpoint-every 1000 --out runs/v2/seed7
python train.py --games 10000 --seed 8 --checkpoint-every 1000 --out runs/v2/seed8
python train.py --games 10000 --seed 9 --checkpoint-every 1000 --out runs/v2/seed9
python curve.py --runs runs/v2/seed7 runs/v2/seed8 runs/v2/seed9 --pairs 30 --seed 404 --workers 4 --every 2000
python evaluate.py --candidate runs/v2/seed7/final.pt --opponent material --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed7_vs_material --exclude runs/main/openings.csv runs/improve/fresh/openings.csv runs/v2/openings_303.csv runs/v2/openings_404.csv --openings runs/v2/openings_505.csv
python report.py
```

The saved checkpoint paths and other matchup commands are in [NOTES.md](NOTES.md). The figure, [learning-curve CSV](runs/v2/learning_curve.csv), and [report](runs/v2/results.md) use the recorded game results.

Run `python report.py --secondary-only` to regenerate the follow-up tables from the saved game records.

## What this does not show

The strength comparison covers three training seeds and one material-counting opponent at shallow search depths. Depth two is the main test and depth three is the smaller check. Random play serves as a reference baseline. Official draws and turn-limit draws both count as half a point. More than half of each upgraded seed's games against material ended at the turn limit, so the score mostly reflects avoiding losses.

## V1 record

The original [training run](runs/main), [hybrid follow-up](docs/v1_notes.md), and [saved hybrid game records](runs/improve) remain available. The [original plan](docs/CHECKERS_PROJECT_PLAN.md) explains the starting approach.

The [upgrade plan](docs/UPGRADE_PLAN.md) records the training comparison, and the [follow-up plan](docs/FOLLOWUP_PLAN.md) records the additional checks.

```powershell
python game.py --seed 7
python train.py --games 10 --seed 7 --out runs/smoke
python train.py --games 500 --seed 7 --out runs/repro
python evaluate.py --run runs/repro --depth 2 --opening-pairs 20 --seed 101
streamlit run app.py --server.address 127.0.0.1 -- --checkpoint runs/main/final.pt
```

## CV bullet

- Built a TD self-play checkers agent and a paired evaluation harness with bootstrap intervals. The median seed scored 51.75% (47.99% to 55.75%) against the depth-2 material bot, up from 24.75% for v1 on the same openings.
