# Self-play English checkers

This project trains a small PyTorch value network from self-play on CPU, compares it with a material evaluator at the same search depth, and serves a playable Streamlit demo.

## Play locally

Tested on Windows with Python 3.12.10 and an Intel Core i5-1135G7. Dependency versions are pinned in [requirements.txt](requirements.txt). In PowerShell at the project root, put the virtual environment first on this shell's PATH and run the app against the included checkpoint.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1 -- --checkpoint runs/main/final.pt
```

Open `http://127.0.0.1:8501`. Play Black by selecting a complete move path and pressing **Play move**. The network replies as White. A move with `x` shows every landing square in a capture sequence. Depth 2 searches one complete turn per side. A **K** marks a king.

## Reproduce the experiment

Run these commands from the project root with the virtual environment on PATH. To preserve the included checkpoint and records, use `runs/repro` for a fresh 500-game run. Training requires a new output directory and stops if it already exists.

```powershell
python game.py --seed 7
python -m pytest -q
python train.py --games 10 --seed 7 --out runs/smoke
python train.py --games 500 --seed 7 --out runs/repro
python evaluate.py --run runs/repro --depth 2 --opening-pairs 20 --seed 101
```

### Rules, features, and training

The `english` board in pydraughts 0.6.7 has squares 1–32 and starts with Black to move. Each `legal_moves()` entry contains a full path, including continuation jumps. The engine handles promotion, captures, and official endings. `Board.copy()` preserves history for repetition draws. The experiment also draws at 200 complete player turns if the engine has not already reported an ending.

The encoder reads the numbered squares in the engine's position string. For White to move, it maps square `s` to `33 - s`, which rotates the board 180 degrees. The four binary planes hold own men, own kings, opposing men, and opposing kings, in that order. The network flattens these into 128 inputs, applies a 64-unit ReLU hidden layer and returns a single tanh value for the side to move.

Training starts from random weights. Epsilon decays from 1.0 to 0.1 across the first 80% of games. For each turn, the agent samples a legal move or selects the best successor by value. The replay buffer holds 10,000 immutable transitions. Once there are 64 transitions, each turn samples a batch of 64 and updates the network using smooth L1 loss and Adam with learning rate 0.001. For a live successor, the target is `-0.99 × V(next)` because the next value is measured for the opponent. A terminal move uses the mover's actual outcome of +1, 0, or −1.

On this CPU with one PyTorch thread, the 10-game smoke run took 10.94 seconds and made 805 optimizer updates. The 500-game run took 424.80 seconds and made 36,267 updates. It finished with a minibatch loss of 0.00548. The [initial weights](runs/main/untrained.pt) and [trained checkpoint](runs/main/final.pt) include the seed, settings, completed games, and update count.

### Evaluation protocol

The evaluation seed is 101 and the training seed is 7. Each of 20 distinct openings starts six random turns into a game. Every matchup plays the same positions twice with swapped colors. The trained and untrained networks, and the material agent, all use the same depth-2 alpha-beta negamax. Material scores a man as 1 and a king as 2 from the mover's perspective. Search visits complete paths in ascending square order and keeps the first move on a tie. The random opponent selects legal moves directly using `101 + opening_id` as the game seed.

### Results

The depth-2 comparison took 447.31 seconds and finished all 120 games. Win, draw, and loss counts refer to the named network. Score percentage is `100 × (wins + 0.5 × draws) / games`.

| Matchup | Games | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained vs. material | 40 | 1 | 19 | 20 | 26.25% |
| Untrained vs. material | 40 | 0 | 3 | 37 | 3.75% |
| Trained vs. random | 40 | 35 | 2 | 3 | 90.00% |

Training raised the score against material by 22.5 percentage points in this run. Material still won 20 of its 40 games against the trained network. Of the 19 draws in that matchup, 12 reached the experimental turn limit. The largest limitation is the single training seed and set of 20 paired openings. The size of the improvement across other seeds and positions remains unknown.

The [game records](runs/main/games.csv) count turns from the starting board, including the six opening turns. The [opening records](runs/main/openings.csv) store full paths and resulting positions. The [saved summary](runs/main/summary.json) can be recomputed from the game records with this command.

```powershell
python -c "import csv, json; from evaluate import summarize; f = open('runs/main/games.csv', newline='', encoding='utf-8'); print(json.dumps(summarize(csv.DictReader(f)), indent=2)); f.close()"
```

### A position where they disagree

In opening 1, Black is to move after `11-15 24-20 9-14 23-19 15x24 28x19`. The trained network chose `14-18`. At depth 2 it rated that move +0.031 and the material agent's `5-9` at −0.037. The material evaluator gave `5-9` an even score and `14-18` a score of −1 after White's best reply under material scoring. Both moves were played from this opening in the color-swapped trained-versus-material games.

## Verification

- `python -m pip install -r requirements.txt` accepted the pinned dependencies in the project virtual environment. `python -m pip check` found no broken dependencies.
- `python game.py --seed 7` finished in 40 complete turns with an official White win.
- `python -m pytest -q` passed all 16 tests, covering rules, encoding, search, TD targets, checkpoint loading, paired evaluation, and app controls.
- `python train.py --games 10 --seed 7 --out runs/smoke` and `python train.py --games 500 --seed 7 --out runs/main` saved both initial and final checkpoints with finite training loss.
- `python evaluate.py --run runs/smoke --depth 2 --opening-pairs 2 --seed 101` verified the evaluation workflow on 12 games before the demo work. `python evaluate.py --run runs/main --depth 2 --opening-pairs 20 --seed 101` produced 120 games. A separate verification replayed all 20 opening paths, checked the 60 color swaps, and recomputed all counts and scores from the CSV.
- `streamlit run app.py --server.address 127.0.0.1 -- --checkpoint runs/main/final.pt` returned HTTP 200 for the app and health endpoint. Streamlit AppTest played a complete 156-turn game with the final checkpoint and reached an official White win.

## CV bullet

- Built a CPU-only PyTorch checkers agent trained on 500 self-play games, benchmarked it in 120 color-balanced games, and shipped a playable Streamlit demo.
