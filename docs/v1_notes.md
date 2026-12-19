# Hybrid follow-up experiment

The diagnostic replay covered four short losses from distinct openings, two as Black and two as White, plus an official draw and a cutoff draw. All six games reproduced the recorded result, turn count, and termination. In each loss, the network made an early quiet move that allowed an immediate capture without an immediate recapture. The first 30 turns of the two sampled draws had no such move. The [replays](../runs/improve/replays.json) include the move paths and the replies that depth-2 material search chose for both branches.

For example, at turn 28 of opening 5, replay up to `W:W19,21,24,25,27,31:B10,12,18,4,5,6,8,9,K30`. White played `21-17`. Black's forced `30x21x14` took the men on 25 and 17 in one turn. White had no immediate recapture. White could play `24-20` instead, after which Black's depth-2 reply was `8-11`, with no capture. The board orientation, side-to-move sign, nonterminal outcome, and complete multi-jump all checked out on this position.

The hypothesis was that a small material term would reduce avoidable captures. The hybrid leaf score uses 75% of the original neural value and 25% of the material difference divided by the combined weighted pieces. Men count as one and kings as two. Both agents use the same checkpoint and depth-2 negamax, including its original terminal scores and tie-breaking. The experiment changes move evaluation alone. The hybrid chose the same move in all four highlighted positions, so the blend did not prevent those four captures.

```powershell
python evaluate.py --run runs/main --depth 2 --opening-pairs 20 --seed 101 --hybrid-out runs/improve/original
python evaluate.py --run runs/main --depth 2 --opening-pairs 20 --seed 202 --hybrid-out runs/improve/fresh
python -m pytest -q
```

Use new `--hybrid-out` directories when rerunning the comparison. The first command replays the original opening paths. The second generates new positions with seed 202 and excludes all original positions.

Each agent plays 40 games per set from 20 openings, once as each color. All opponents are the same material evaluator.

| Opening set | Evaluator | Games | Wins | Official draws | Cutoff draws | Losses | Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, seed 101 | Neural | 40 | 1 | 7 | 12 | 20 | 26.25% |
| Original, seed 101 | Hybrid | 40 | 3 | 9 | 12 | 16 | 33.75% |
| Fresh, seed 202 | Neural | 40 | 1 | 11 | 17 | 11 | 37.50% |
| Fresh, seed 202 | Hybrid | 40 | 4 | 10 | 13 | 13 | 38.75% |

On the original set, the hybrid gained **7.50 percentage points** through two extra wins and two extra official draws. Cutoff draws stayed at 12. All 40 neural-only records reproduced the original baseline exactly. [Original-set game records](../runs/improve/original/games.csv)

On the fresh set, the hybrid gained **1.25 percentage points**. Three extra wins outweighed one fewer official draw and four fewer cutoff draws. The hybrid also had two more losses. [Fresh-set game records](../runs/improve/fresh/games.csv)

The hybrid scored higher on both 20-opening sets against material. The fresh gain amounted to half a game point over 40 games. Both comparisons used the checkpoint from one training seed, so the result gives limited evidence about play on other positions or with other checkpoints. The 160 games took 802.09 seconds on the original set and 823.36 seconds on the fresh set. All 80 color pairs and reported scores were verified from the saved CSVs. The hybrid is opt-in via `--hybrid-out`.
