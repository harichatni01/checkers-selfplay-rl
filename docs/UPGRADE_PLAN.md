# Checkers agent upgrade: task list for Codex

Dec 19, 2026 · @Aditya

## Goal and ground rules

The goal is to find out whether the same small MLP checkers agent beats the depth-2 material bot once training and evaluation are done properly. The current result (1 win, 19 draws, 20 losses over 40 games) comes from only 500 self-play games and a 40-game evaluation, so it says little about what the method can do. Six small tasks fix that, with no new algorithms and no new architecture.

**Instructions for Codex**

Work in the existing repository and keep its flat file layout. Do the tasks in order and run each task’s checks before starting the next. A negative result is a valid outcome: report whatever the games show.

**Guardrails that keep this an intermediate project**

- Keep the 128-64-1 MLP, CPU training, pydraughts, and the same negamax search. Do not add MCTS, policy heads, CNNs, TD(lambda), Elo fitting, distributed training or a config framework.
- The only new dependencies allowed are `numpy` and `matplotlib` (numpy already arrives with PyTorch).
- Change one thing at a time and keep every change small. If a task needs more than about 60 new lines in one file, stop and write the reason in `NOTES.md`.
- Keep `runs/main` and `runs/improve` untouched as the “v1” record. Write all new output to `runs/v2/`.
- Every number in the README must come from a saved CSV or JSON file written by a script. Never type a metric by hand.
- Seed everything. Keep the default behaviour of existing functions unchanged unless a task says otherwise, so the existing tests and v1 results still reproduce.
- Add `NOTES.md` and record each task’s outcome there in two or three lines, with the commands that were run and anything that could not be verified.

**Seed ranges (never mix them)**

| Purpose | Seeds |
| --- | --- |
| Training | 7, 8, 9 (one per run) |
| Variant comparison in Task 3 | 303 |
| Learning curves in Task 4 | 404 |
| Final evaluation in Task 5 | 505 |

## Task 1: fix the training targets

Two details in `train.py` probably hold learning back: the discount `gamma = 0.99` is applied on every move, so a position’s value shrinks the further it is from the end of the game, and the targets come from the same network that is being updated. This task makes both configurable without changing default behaviour, so the effect can be measured in Task 3. Estimated time: half a day.

**Changes in `train.py`**

1. Add two settings to `SETTINGS`: `target_sync_updates` (default 0, meaning targets come from the online network exactly as in v1) and keep `gamma` at 0.99 by default.
2. Let `train()` take an optional `overrides` dictionary and build `settings = {**SETTINGS, **overrides}`. Use `settings` everywhere inside `train()` and `update_model()` instead of the module-level dictionary, and save `settings` in both checkpoints so every run records what it used.
3. Add CLI flags `--gamma` (float), `--target-sync` (int) and `--checkpoint-every` (int, default 0 meaning off). Only flags that are given go into `overrides`.
4. Target network: when `target_sync_updates > 0`, create `target = copy.deepcopy(model)` once, compute `td_targets` with `target`, and copy `model.state_dict()` into `target` after every `target_sync_updates` optimizer updates. With the setting at 0, call `td_targets` with the online model as before.
5. Checkpoints: when `--checkpoint-every N` is set, save `games_XXXXX.pt` (zero-padded game count, same dictionary format as `final.pt`) into the run directory after every N completed games.
6. Print a progress line every 100 games with games, updates and the mean loss over those games. Also write the same values to `train_log.csv` in the run directory so Task 4 can plot the loss.

**One profiling pass (timebox 1 hour)**

Run `python -m cProfile -s cumtime train.py --games 20 --seed 7 --out runs/v2/profile` and put the top 10 lines in `NOTES.md`. If a single obvious hotspot is cheap to fix (for example `pieces()` re-parsing the FEN string several times per position), fix only that. The fix must leave `encode` output identical: add a test that compares the new and old implementations on 200 random positions. Skip the optimisation if it gains less than 20% or takes more than an hour. The point is to know how many games per minute the machine manages.

**Tests (extend `tests/test_train.py`)**

- Existing test still passes: a successor value of +0.8 gives a target of -0.792 at gamma 0.99.
- With `gamma = 1.0` the same successor gives exactly -0.8, and a terminal win still gives +1.
- With a target network, change the online network’s weights after the target is created and check that targets stay the same until the sync happens, then change after it.
- A 10-game run with `--checkpoint-every 5` writes `games_00005.pt` and `games_00010.pt`, and the saved settings match the overrides.
- `python train.py --games 10 --seed 7 --out runs/smoke2` with no new flags produces the same final loss as v1 code on the same seed (compare against the number printed by the original script before editing).

**Acceptance checklist**

- [x] All old and new tests pass
- [x] Default behaviour is unchanged (the same-seed smoke check above)
- [x] `--gamma`, `--target-sync` and `--checkpoint-every` work and are stored in the checkpoint
- [x] Games per minute is recorded in `NOTES.md`

## Task 2: make the evaluation trustworthy

In v1 every game is deterministic, so 40 games are really 20 openings played from both sides, and a score like 26.25% carries roughly 10 points of uncertainty (the standard error is about 5 points on 40 games). Four small changes fix this: random tie-breaks, more openings, a confidence interval, and parallel play so it all runs in minutes. Estimated time: 1 day.

**2a. Random tie-breaking in `search.py`**

- Add an optional `rng=None` argument to `negamax`, used at the root only. With `rng=None` the function behaves exactly as today (first best move in square order).
- With an `rng`, collect every root move whose value is within `1e-6` of the best and choose one with `rng`. Pruning would hide ties because a move that merely equals the best returns a fail-low bound, so at the root pass `alpha = best_score - 1e-6` into each child search instead of the plain `best_score`. Inner nodes are unchanged.
- Test: on 30 random positions, the set of tied best moves from this code equals the set found by searching every root move with a full window.

**2b. More flexible `evaluate.py`**

Add a new mode next to the old ones (keep `--run` and `--hybrid-out` working, because the v1 tests and results depend on them):

```bash
python evaluate.py --candidate runs/v2/seed7/final.pt --opponent material \
    --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 \
    --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv \
    --randomize --workers 4 --out runs/v2/eval/seed7_vs_material
```

- `--candidate` accepts a `.pt` checkpoint, `material` or `random`; `--opponent` accepts `material` or `random`.
- `--opponent-depth` defaults to `--depth`. `play_game` takes a separate depth for each side, and the old call signature keeps working.
- `--exclude` takes saved opening files so the 303, 404 and 505 sets never share a position. Each run writes its own `openings.csv`, `games.csv` and `summary.json` into `--out`, which must not already exist.
- `--randomize` turns on random tie-breaking. Use one `random.Random(seed + 1000 * opening_id + color)` per game for both sides, so results do not depend on worker order.
- `--workers N` plays games in a `multiprocessing.Pool`. Workers receive the checkpoint path and settings (not closures), call `torch.set_num_threads(1)`, and return rows that the parent sorts by (opening, colour) before writing the CSV. This must work on Windows, where processes are started by spawning, so keep the worker function at module level.

**2c. Confidence interval**

Add `bootstrap_ci(rows, resamples=2000, seed=0)` using numpy. Treat the two colour-swapped games of one opening as a single unit, resample the units with replacement, and return the 2.5th and 97.5th percentiles of the score. Write `opening_pairs`, `ci_low` and `ci_high` into `summary.json` for the new mode only; leave the v1 summary format unchanged.

**2d. Reference baselines**

The v1 README never showed how strong the material bot is. Add these to the final evaluation in Task 5: material depth 2 against random, and the trained net against random, so the net can be compared with the baseline it is meant to beat.

**Tests**

- Existing evaluation tests still pass unchanged.
- With the same seed, `--workers 1` and `--workers 2` write identical `games.csv` files.
- `bootstrap_ci` on 20 synthetic all-win units returns 100 and 100, and on alternating win and loss units returns an interval that contains 50.
- The 303, 404 and 505 opening sets share no position.
- A tiny run (2 opening pairs, depth 1) finishes in under a minute and writes all three files.

**Acceptance checklist**

- [x] Tie-break and parallel-equivalence tests pass
- [x] The new CLI runs end to end on the v1 `final.pt` against material with 20 pairs, and the winrates are close to the v1 numbers (they will differ a little because of random tie-breaks)
- [x] `summary.json` contains `ci_low` and `ci_high`
- [x] Seconds per game and the effect of `--workers 4` are recorded in `NOTES.md`

## Task 3: short A/B comparison of three training variants

Before spending hours on the long runs, check which training setup works best using three short runs of 3,000 games each. This is a small controlled experiment, not a hyperparameter sweep. Estimated time: about 1.5 hours of compute plus setup.

**Setup**

- Add `!/runs/v2/` to `.gitignore` so the new runs are tracked (checkpoints are about 36 KB each, so committing them is fine).
- Run the three trainings in parallel as separate processes, each with one PyTorch thread. At the v1 speed of about 0.85 seconds per game, each should take around 45 minutes.

| Variant | Settings | Command flags |
| --- | --- | --- |
| A (v1 settings) | gamma 0.99, targets from the online network | none |
| B | gamma 1.0 | `--gamma 1.0` |
| C | gamma 1.0 and a target network synced every 500 updates | `--gamma 1.0 --target-sync 500` |

All three use seed 7, `--games 3000` and `--checkpoint-every 1000`, writing to `runs/v2/ab/A`, `runs/v2/ab/B` and `runs/v2/ab/C`.

**Evaluation**

1. Evaluate each final checkpoint with the new CLI: depth 2 against `material` at depth 2, 50 opening pairs, seed 303, `--randomize`, `--workers 4`. Write to `runs/v2/ab/<variant>_vs_material`.
2. Also evaluate each against `random` with 20 opening pairs as a sanity check.
3. Copy the 303 `openings.csv` to `runs/v2/openings_303.csv`. Task 2’s `--exclude` example reads it from there.
4. Write one table, `runs/v2/ab/summary.csv`, with one row per variant: variant, games trained, score, `ci_low`, `ci_high`, wins, draws, losses, cutoff draws, score against random, final training loss.

**How to pick the winner (a fixed rule, decided now)**

- Take the variant with the highest score against material.
- If the top two are within 5 points of each other, take the simpler one, in the order A, then B, then C. At this sample size small gaps are noise, and the rule stops anyone from choosing by luck.
- The 303 games are used for this choice only. Final results come from the untouched 505 set in Task 5.

**Stop condition**

If the best variant scores below 20% against material, or below 85% against random, do not start Task 4. First look for a bug: re-run the target sign test, print the network’s value for the starting position and for a few positions with a one-piece advantage, and check that mean game length is not dominated by cutoff draws. Write what was found in `NOTES.md` and ask the human how to proceed.

**Acceptance checklist**

- [x] Three trained runs with checkpoints at 1,000, 2,000 and 3,000 games
- [x] `runs/v2/ab/summary.csv` exists and the winner was chosen by the rule above
- [x] `runs/v2/openings_303.csv` exists
- [x] `NOTES.md` states the winning settings and the scores of all three variants, including the ones that lost

## Task 4: main training runs and the learning curve

Train the winning variant from Task 3 for 10,000 games on each of three seeds, then measure strength at every 1,000 games. The learning curve is the single most convincing figure in the project, because it shows whether self-play actually improves the agent over time. Estimated time: 3 to 4 hours of compute, plus about 1 hour of work.

**4a. Training**

1. Update `SETTINGS` in `train.py` so the winning variant’s `gamma` and `target_sync_updates` become the defaults. Keep the v1 behaviour reachable through the flags (`--gamma 0.99 --target-sync 0`), and note the change in `NOTES.md`.
2. Run three trainings in parallel, one per process, each with one PyTorch thread:

```bash
python train.py --games 10000 --seed 7 --checkpoint-every 1000 --out runs/v2/seed7
python train.py --games 10000 --seed 8 --checkpoint-every 1000 --out runs/v2/seed8
python train.py --games 10000 --seed 9 --checkpoint-every 1000 --out runs/v2/seed9
```

3. Check the pace after the first 500 games. If it is slower than 1.5 seconds per game, cut the budget to 6,000 games for all three seeds, restart, and state the reason in `NOTES.md`. Use the same number of games for every seed.

**4b. Learning-curve script (`curve.py`, one new file)**

- Command: `python curve.py --runs runs/v2/seed7 runs/v2/seed8 runs/v2/seed9 --pairs 30 --seed 404 --workers 4`
- For every `games_XXXXX.pt` checkpoint in each run directory, call the function behind the Task 2 evaluation CLI (do not shell out): checkpoint at depth 2 against `material` at depth 2, 30 opening pairs, seed 404, `--randomize`. Skip checkpoints that already have a `summary.json`, so the script can be re-run after an interruption.
- Every evaluation must use the same 30 openings. Verify this by comparing the saved `openings.csv` files, and copy one to `runs/v2/openings_404.csv`.
- Write `runs/v2/learning_curve.csv` with columns seed, games, score, `ci_low`, `ci_high`, wins, draws, losses.
- Plot with matplotlib and save `runs/v2/learning_curve.png` at 200 dpi:
  - Left panel: score against material at depth 2 versus games trained, one thin line per seed plus a thicker mean line, and a dashed line at 50% (parity with material).
  - Right panel: mean training loss per 100 games from each run’s `train_log.csv`.
  - Axis labels with units, a legend, and a title that states what the figure shows (for example “Self-play score against the material bot, 3 seeds”).
- If time is short, evaluate every 2,000 games instead of every 1,000 and say so in the README.

**4c. Rules for reading the curve**

- The final model is the last checkpoint (10,000 games), not the best point on the curve. Picking the peak would inflate the result.
- Self-play often oscillates, so report the mean of the last three checkpoints as a stability measure next to the final value.
- If all three seeds are still below 40% and still rising at the end, tell the human and ask whether to extend training. Do not extend on your own.

**Tests**

- `curve.py` runs on two tiny fake run directories (two checkpoints each from a 4-game training, 2 opening pairs, depth 1) and writes the CSV and PNG.
- Re-running it does not re-evaluate finished checkpoints.

**Acceptance checklist**

- [x] Three runs finished, each with 10 checkpoints (or the reduced budget, documented)
- [x] `learning_curve.csv`, `learning_curve.png` and `openings_404.csv` exist
- [x] All evaluations used identical openings
- [x] `NOTES.md` records the training time per run and the pace per game

## Task 5: final evaluation and README rewrite

Run one clean evaluation on positions that no earlier step has touched, build the results table from the saved files, and rewrite the README so it leads with the result. Estimated time: 3 to 4 hours, mostly evaluation compute.

**5a. Final evaluation (seed 505, `--randomize`, `--workers 4`)**

Use the Task 2 CLI with `--exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv`, and write each run to its own folder under `runs/v2/eval/`.

| Matchup | Opening pairs | Why it is there |
| --- | --- | --- |
| Each seed’s final checkpoint (depth 2) vs material (depth 2), three runs | 100 (200 games) | The headline result |
| v1 `runs/main/final.pt` (depth 2) vs material (depth 2) | 100 | What the longer, fixed training bought over v1 |
| Each seed’s final checkpoint vs random | 50 | Sanity check |
| Material (depth 2) vs random | 50 | Shows how strong the baseline is |
| Optional: each seed’s final checkpoint (depth 3) vs material (depth 3) | 50 | Does the result hold with deeper search? Skip if it would take more than 30 minutes |

The 505 set must be generated once and reused for every row that uses it. Compare the saved `openings.csv` files to confirm.

**5b. Results table (`report.py`, one small file)**

- Command: `python report.py`. It reads the `summary.json` files under `runs/v2/eval/`, plus `runs/v2/ab/summary.csv` and `runs/v2/learning_curve.csv`, and writes `runs/v2/results.md` and `runs/v2/results.json`. It runs no games.
- Columns: matchup, opening pairs, games, wins, draws, losses, cutoff draws, score %, 95% interval.
- For the three seeds, show each seed’s row and one summary row with the mean score and the range across seeds. Do not pool the seeds’ games into a single interval.
- Add a small second table for the Task 3 comparison (variants A, B and C).

**5c. Wording rules for any claim in the README**

| What the 95% interval shows | What the README may say |
| --- | --- |
| Entirely above 50% | “beats the depth-2 material bot” |
| Contains 50% | “is on par with the depth-2 material bot” |
| Entirely below 50% | “scores X%, below the material bot” |

Apply the rule per seed. If the seeds disagree, say so and report all three.

**5d. README rewrite**

Keep the honest, reproducible style of v1, and reorder it so a reader gets the answer in 30 seconds:

1. Title and a three-sentence summary: what was built, the headline result with its interval, and the main limitation.
2. The learning-curve figure, then the final results table copied from `results.md`.
3. What changed from v1 and why (the discount, the target network), with the A/B table.
4. A short “How it works” section: board encoding, network, TD target and the player-perspective sign, search, evaluation protocol. Reuse and trim the existing text.
5. A “Play it” section and the reproduce commands (the v1 commands plus the new ones, all actually run).
6. Limitations: three seeds, 10,000 games, depth-2 search, a single weak opponent type, and cutoff draws counted as draws.
7. A short “v1 record” paragraph linking to the old runs.
8. One CV bullet written last, using only numbers from `results.md` and following the wording rules above.

Every number in the README must be traceable to `results.md`. Do not type metrics by hand.

**CV bullet templates (use whichever matches the result)**

- If it beats material: “Trained a CPU-only PyTorch value network for English checkers by TD self-play (3 seeds, 10,000 games each), reaching \[X\]% \[low to high\] against a depth-2 material bot over \[N\] colour-balanced games.”
- If it is on par or below: “Built a self-play TD-learning checkers agent and a reproducible evaluation harness (paired openings, bootstrap intervals, 3 seeds); improved the score against a depth-2 material bot from \[v1\]% to \[X\]% \[low to high\] and documented why it still trails.”

**Acceptance checklist**

- [x] Every evaluation row exists with the same 505 openings
- [x] `results.md` and `results.json` are produced by `report.py` and contain no hand-typed numbers
- [x] The README leads with the result and the figure, and its numbers match `results.md`
- [x] The README states the pytest count that actually ran (v1 said 16, but the test files contain 19 test functions, so check and correct it)
- [x] The CV bullet follows the wording rules

## Task 6: small demo upgrade and repo cleanup

These changes are small and make the repository read like a finished project. Estimated time: 2 to 3 hours.

**6a. Demo (`app.py`)**

- Change the default `--checkpoint` to the final checkpoint of the median-scoring seed from Task 5 (the middle of the three, chosen by final score, not the best one). State which seed it is and why in the README.
- Add a “Play as” radio button (Black or White). When the human plays White, the network makes the first move after a new game or restart. The existing depth selector (1, 2, 3) stays.
- Add a “Show network evaluation” checkbox. When ticked, display the network’s value for the current position, from the side to move’s point of view, with the caption “learned value, not a probability”.
- Keep the dropdown move selector. A clickable board is out of scope.
- Extend `tests/test_app.py` with an `AppTest` case for playing White (the network moves first and the board stays legal) and one for the evaluation checkbox. The existing 156-turn full-game test must still pass.

**6b. Repository cleanup**

1. Create `docs/` and move `CHECKERS_PROJECT_PLAN.md`, `IMPROVE_CHECKERS.md` and this upgrade plan (as `docs/UPGRADE_PLAN.md`) into it with `git mv`. Keep them, because they document how the project was planned, but take them out of the repository root.
2. Move the README’s v1 “Hybrid follow-up experiment” section to `docs/v1_notes.md` and link to it from the README’s v1 record paragraph.
3. Add `.github/workflows/tests.yml`: on every push, use Python 3.12, run `python -m pip install -r requirements.txt`, then `python -m pytest -q`. If it fails because of the pinned versions, report that in `NOTES.md` and do not unpin anything silently. Add the status badge to the top of the README.
4. Commit after each task with a clear message such as `upgrade-2: random tie-breaks, parallel eval, bootstrap CI`. Do not rewrite or squash the existing history.
5. Update `requirements.txt` only for `numpy` and `matplotlib`, pinned to the versions that were actually installed, then run `python -m pip check`.
6. Finish `NOTES.md` with a handoff: commands run, results of each task’s checks, and anything that could not be verified.

**6c. Steps for the human (Codex cannot do these)**

- [ ] Rename the GitHub repository from `ml` to something descriptive such as `checkers-selfplay-rl`
- [ ] Add a repository description and topics (`reinforcement-learning`, `pytorch`, `checkers`, `self-play`, `td-learning`, `streamlit`)
- [ ] Choose and add a licence if wanted
- [ ] Save a screenshot or short GIF of a game as `docs/demo.png` and reference it in the README
- [ ] Optional: deploy the demo to Hugging Face Spaces, which needs a CPU build of PyTorch in its requirements
- [ ] Be able to explain every file in an interview; the plan documents say the owner should be able to

**Acceptance checklist**

- [x] The demo runs, the White option and the evaluation checkbox work, and the app tests pass
- [x] The repository root holds only code, tests, `README.md`, `NOTES.md`, `requirements.txt`, `.gitignore`, `runs/`, `docs/` and `.github/`
- [ ] The CI workflow exists and its first run result is recorded in `NOTES.md`
- [x] Each task has its own commit

## Out of scope, time budget and definition of done

The whole upgrade fits in about three days of wall-clock time, and most of that is compute that runs in the background.

**Time budget**

| Task | Hands-on work | Compute |
| --- | --- | --- |
| 1. Training targets | 0.5 day | minutes |
| 2. Evaluation | 1 day | minutes |
| 3. A/B comparison | 1 hour | about 1.5 hours |
| 4. Main runs and curve | 1 hour | 3 to 4 hours |
| 5. Final evaluation and README | 3 hours | about 1 hour |
| 6. Demo and cleanup | 2 to 3 hours | minutes |

While the Task 4 training runs, Codex may prepare `report.py` and the Task 6 changes. Avoid heavy test runs during that time, because three training processes already use three of the four cores on the development machine.

**Out of scope for this upgrade**

If any of these seems tempting, write the idea under “Future work” in `NOTES.md` and move on.

- MCTS, policy networks, CNNs, TD(lambda) and any other new learning algorithm
- Elo fitting or an Elo ladder
- Quiescence search, deeper search than depth 3, endgame databases
- Hyperparameter sweeps beyond the three variants in Task 3
- More than three training seeds
- A clickable board, accounts, or a deployed web service
- Rewriting the engine wrapper or the board encoding (the one allowed optimisation is described in Task 1)
- Any new dependency other than `numpy` and `matplotlib`

**Definition of done**

- [ ] Tasks 1 to 6 are finished and each task’s acceptance checklist is ticked
- [x] `python -m pytest -q` passes, and the README states the real number of tests
- [x] `runs/main` and `runs/improve` are unchanged (check with `git diff` against the original commit)
- [x] The training, A/B, curve (404) and final (505) seed ranges were never mixed
- [x] The README leads with the result, shows the learning curve and the results table, and every number matches `runs/v2/results.md`
- [x] Claims follow the wording rules in Task 5, including when the result is negative
- [x] The CI workflow exists and the repository root is tidy
- [x] `NOTES.md` lists the commands run, the outcomes, any unverified steps, and future-work ideas
- [x] The human steps in Task 6 are handed back as a list

A fair negative result still counts as a finished project: if the net ends up at or below the material bot, the learning curve, the A/B table and the honest write-up are the deliverable.
