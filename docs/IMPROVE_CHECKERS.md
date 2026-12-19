# Diagnose and improve the checkers agent

Codex: carry out this experiment in the existing repo. Keep the current MLP, CPU training, and depth-2 search. The question is whether one simple change helps the agent play better against the same material bot.

## 1. Establish the baseline

Run the existing tests. Recompute the original result from runs/main/games.csv: 1 win, 19 draws, 20 losses in 40 games, for a score of 26.25%. Twelve draws reached the turn limit. If your counts differ, resolve the discrepancy before comparing models. Preserve runs/main and write new outputs to a separate directory.

## 2. Find a recurring mistake

Replay four losses from distinct openings, two as each color if available. Use saved moves if present, otherwise recreate the games with the saved openings, checkpoints and original tie-breaking. For each loss, look for an early decision where the agent had a real choice. Skip forced moves.

Record the opening, turn, chosen move, plausible alternative, and best opponent reply to each at depth 2. Look for concrete evidence such as a piece lost to an avoidable capture, a missed promotion, or a forced win overlooked. A lower material score alone does not prove a mistake: check what actually follows. Compare against two drawn games to see whether the same pattern appears there too.

Check the first suspicious position against the existing tests: board orientation, player-to-move sign, terminal outcome, and complete multi-jumps. If there is a bug, reproduce it with one small test, fix it, and evaluate that fix alone. Retrain if the bug affected training. If no recurring cause is clear, say so.

## 3. Try one change

Choose one experiment based on the evidence. Do not run a parameter sweep.

- **Confirmed bug:** evaluate the fix from step 2. Keep all other settings unchanged.
- **Repeated avoidable material losses, with correct code:** try a simple hybrid leaf score. For example, use 75% neural value and 25% normalized material value. Normalize material as (own weighted pieces minus opposing weighted pieces) divided by their combined weighted pieces, counting kings twice. Apply this only to nonterminal leaves and preserve exact terminal scoring. Reuse the existing checkpoint. Label this a hybrid evaluator and keep the original neural-only option. Any gain here comes from changing move evaluation, not additional learning.
- **No clear bug or repeated material error:** test whether the training budget matters. Train the same model for 1,500 games using the original seed and settings. Keep the original exploration schedule in absolute game counts, then hold epsilon at its final value. Save a checkpoint at game 500 so you can compare the same training trajectory at 500 and 1,500 games.

Skip deeper search, larger networks, new dependencies, UI changes, and further tuning this round.

## 4. Measure the change fairly

First compare the candidate and original trained agent against the unchanged material bot on the original 20 color-swapped opening pairs. Keep depth, move ordering, tie-breaking, draw rules and turn cap identical. Then freeze the candidate and repeat for both agents on 20 fresh opening pairs using a new evaluation seed (e.g. 202). Exclude positions already used in the original set. Both agents must face exactly the same positions and colors within each comparison.

Reuse evaluate.py and its CSV output. Report one row per agent per opening set: games, wins, official draws, cutoff draws, losses, and score. Score = 100 × (wins + 0.5 × all draws) / games. Give the candidate's change in percentage points on each set. Check whether extra wins, official draws or cutoff draws explain the difference.

## 5. Finish and stop

Add a short README section with one replayable position, the hypothesis, the single change, exact commands, and the measured comparison. Save the game records and run the tests again. If the candidate improves on both sets, report that result with the opening counts and single-seed limitation. If results are mixed, flat, or worse, keep the original default and document what happened. A fair negative result completes this task. Make no claim about stronger play until the games have been run.
