# Build a self-play checkers agent

## Instructions for Codex

Implement this project in the current repository. Inspect existing files first and preserve the user's work. Follow the milestones in order. Run each milestone's checks before building the next one. Deliver working code, a playable local demo, and measured results. The seven days below are an effort budget for an intermediate developer. Proceed through the milestones in one session if practical.

## What the project should demonstrate

Can a small neural network learn to evaluate English checkers positions through self-play? Compare it with a handcrafted material score while giving both agents the same search depth. A negative result is a valid outcome. The owner should be able to explain how a position becomes a tensor, how the model learns from a move, and how the comparison was run.

Use Python, pydraughts, PyTorch, pytest, and Streamlit. Use Python's argparse, csv, random, and collections.deque where needed. Run on CPU. Keep MCTS, policy networks, Elo estimation, cloud deployment, accounts, and distributed training outside the build.

## Code structure

Start with the smallest runnable milestone. Add files as their milestones require them.

| File | Responsibility |
| --- | --- |
| game.py | English checkers engine setup, full-turn successors, outcome, board encoding |
| search.py | Material evaluator and a single negamax search with alpha-beta pruning |
| model.py | Small value network and checkpoint loading |
| train.py | Self-play, replay sampling, TD updates, checkpoint saving |
| evaluate.py | Opening generation, paired games, per-game CSV and summary |
| app.py | Local Streamlit board and game controls |
| tests/ | Focused rules, encoding, search, and training checks |
| README.md, requirements.txt | Tested commands, dependency versions, experiment and limitations |

Use descriptive names, ordinary functions and a single PyTorch model class. Explain the player perspective in a short comment beside the training target. Add other comments only where they explain a real decision. Skip agent class hierarchies, configuration frameworks, unused helpers, and placeholder features.

## Day 1 | Make a complete game run

Install pydraughts and verify its English variant name, square numbering, turn representation, move API, board copying, and outcome API in the installed version. Record the working version. Select 8-by-8 English checkers explicitly. Delegate captures, promotion, multi-jumps and official game endings to the engine.

Write a seeded random-vs-random smoke run. A move passed to search or training must cover a complete player's turn, including all forced continuation jumps. Preserve engine history when copying a position if the engine needs it for draw detection. Add an experimental draw cutoff at 200 complete player turns. Check official outcomes first and record cutoff draws separately.

**Pass when** a seeded game finishes, a forced capture excludes quiet moves, and a multi-jump changes sides only after the last jump.

## Day 2 | Build the opponent and the search

Score material from the side to move. Count each regular piece as 1 and each king as 2, then subtract the opponent's total. Write one negamax function that takes the evaluator as an argument. Use depth 2 by default, meaning one full turn per side. Check terminal outcomes before the depth cutoff. Use terminal search scores of +100, 0, and -100 so wins and losses dominate both evaluators. Negate the child's score when returning to the parent.

**Pass when** the agent takes an immediate win, search leaves the input position unchanged, and depth-2 alpha-beta returns the same score as exhaustive depth-2 search on a small fixture.

## Day 3 | Represent the board and predict a value

Orient the board from the current player's perspective. Rotate it 180 degrees when changing the viewing side, using the engine's actual coordinates. Encode the 32 playable squares in four binary planes: own men, own kings, opposing men, opposing kings. Flatten to 128 floats. Use a 128-to-64 linear layer, ReLU, a 64-to-1 linear layer, and tanh. The output estimates the signed game outcome for the player to move.

**Pass when** the opening has 24 occupied squares, a rotated and color-swapped position with the turn swapped encodes identically, and a batch of eight positions returns eight scalar predictions.

## Day 4 | Train by self-play

1. Seed Python and PyTorch. Save an untrained checkpoint before the first update.
2. Choose a random legal move with probability epsilon. Otherwise choose the successor with the highest value for the current mover. For a nonterminal successor use the negative of its network value. For a finished game use its actual outcome.
3. Store the current encoding, successor encoding when present, terminal flag, and terminal outcome from the mover's perspective in a bounded replay buffer. Store immutable snapshots.
4. After each full turn, sample one minibatch once the buffer contains enough examples. For a nonterminal move use the target `-gamma * V(next_state)`. For a finished game use +1, 0, or -1. Compute targets with gradients disabled. Fit the current-state predictions to the targets with smooth L1 loss.
5. Begin with replay capacity 10,000, batch size 64, gamma 0.99, and Adam learning rate 0.001. Decay epsilon linearly from 1.0 to 0.1 over the first 80% of planned games. These are starting settings, not measured optima.
6. Run 10 games as a smoke test. Time them before selecting a longer run. Start with a budget of 500 games and adjust using measured runtime. Save the final model, seed, settings, completed games, and update count. Keep outputs in a named run directory and protect existing runs from accidental overwrite.

**Pass when** a successor value of +0.8 produces a target of -0.792 with gamma 0.99, a terminal win produces +1, and a cutoff draw produces 0. Verify at least one optimizer update changed the weights, loss stayed finite, and a reloaded checkpoint gives the same prediction on a fixed board.

## Day 5 | Measure what the model learned

Generate 20 distinct nonterminal openings by playing six seeded random turns from the starting board. Save their move sequences. Use an evaluation seed distinct from training. Reuse exactly those openings for each matchup. Play each opening twice with colors swapped. Disable exploration, use evaluation mode, and fix tie-breaking for repeatability.

Run trained network versus material, untrained network versus material, and trained network versus random. Both material matchups use the same search, depth 2, draw rules, and move order. The random agent samples legal moves directly. If runtime is tight, use fewer opening pairs and report the actual number.

Write one CSV row per game with matchup, opening ID, seed, agent colors, result, turns, depth, and termination reason. Report wins, draws and losses from the named network's perspective. Score percentage is 100 times (wins + 0.5 times draws) divided by games. Report the trained and untrained scores against material side by side. A single training seed and a small opening set limit generalization.

**Pass when** color assignments balance for every opening, CSV counts reproduce the summary, and the README cites actual game totals. If training performs poorly, check target signs and terminal handling before spending time on tuning.

## Day 6 | Build the playable demo

Display a numbered board with distinguishable men and kings, the side to move, a legal-move selector showing the full move path, a play button, and restart. Use Streamlit session state to preserve the board. The human moves first and the AI replies once. Default to depth 2. Add depths 1 and 3 only if the demo stays responsive. When the checkpoint is missing, show the command to train one.

**Pass when** changing the selection leaves the board alone, submitting a move advances the game correctly, a finished game blocks further moves, and restart restores the initial position.

## Day 7 | Make the result reproducible

Implement and verify these intended entry points from the repository root. Document any changes using the commands that actually ran.

~~~bash
python -m pip install -r requirements.txt
python -m pytest -q
python train.py --games 10 --seed 7 --out runs/smoke
python train.py --games 500 --seed 7 --out runs/main
python evaluate.py --run runs/main --depth 2 --opening-pairs 20 --seed 101
streamlit run app.py -- --checkpoint runs/main/final.pt
~~~

Include the tested Python version, setup commands, training runtime and hardware, one results table, and a concise explanation of the largest limitation. Explain one actual game position where the two evaluators choose different moves if you observe one. Keep a small trained checkpoint accessible for the demo. Exclude caches and temporary runs from version control.

## Completion checklist for Codex

- [ ] Rules, encoding, search, and TD checks pass.
- [ ] The training and evaluation commands work with saved checkpoints.
- [ ] The user can play a complete local game.
- [ ] Reported metrics can be reproduced from the saved game records.
- [ ] The README includes one CV bullet describing only completed, verified work.
- [ ] The handoff lists the commands run, their outcomes, and any step that could not be verified.

If time is short, reduce the training budget, number of opening pairs, and interface polish in that order. Preserve the rules checks, the trained-versus-untrained comparison, and the raw evaluation records.
