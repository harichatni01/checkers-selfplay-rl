# Checkers upgrade notes

The v1 reference is Git commit `3934e19`. Upgrade output is under `runs/v2/`.

## Task 1 — Training targets

Ran the pre-edit ten-game smoke and `python train.py --games 10 --seed 7 --out runs/v2/smoke2`. Both made 805 updates and ended at loss 0.0010481978533789515, with identical weights. Ran `python train.py --games 10 --seed 7 --gamma 1.0 --target-sync 500 --checkpoint-every 5 --out runs/v2/target_smoke` and verified both interval checkpoints and their saved settings.

Ran `python -m cProfile -s cumtime train.py --games 20 --seed 7 --out runs/v2/profile`. The profiled training loop took 46.02 seconds, or 26.1 games per minute. FEN piece parsing accounted for 0.22 seconds. The largest copy cost spans history-preserving engine operations, and even eliminating all pickle serialization alone could save under 9% of the profiled training time. Kept the engine and encoding as-is. The training file needed 67 added lines to keep log writing, checkpoint metadata, and the original CLI in one place.

First ten cumulative profile entries, including PyTorch import activity.

```text
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
      225    0.013    0.000  150.307    0.668 single_dim_strategy.py:627(_resolve_foreach_elementwise_overload)
      912    0.006    0.000   52.227    0.057 autogen.py:337(_find_foreach_variants)
      262    0.037    0.000   41.050    0.157 __init__.py:1(<module>)
     1564    0.064    0.000   30.284    0.019 train.py:40(choose_successor)
     5544    0.026    0.000   20.660    0.004 game.py:18(successors)
  180/162    0.046    0.000   14.983    0.092 library.py:273(define)
     5432    3.949    0.001   11.987    0.002 variant.py:296(copy)
     1564    0.006    0.000   11.542    0.007 game.py:14(legal_moves)
     1564    0.012    0.000   11.528    0.007 variant.py:363(legal_moves)
     1564    0.045    0.000   10.964    0.007 variant.py:352(_legal_moves_board)
```

`python -m pytest -q` passed 21 tests.

## Task 2 — Paired, randomized evaluation

The new evaluation path needs more than about 60 added lines because Windows spawning requires module-level worker setup, and opening validation, paired bootstrap, and report writing each serve a separate purpose. A flat `match_eval.py` keeps the existing evaluation entry points and v1 summary format intact.

`python -m pytest -q` passed 25 tests, including Windows spawn agreement and 30 root tie positions. `python evaluate.py --candidate runs/main/final.pt --opponent material --depth 2 --opening-pairs 20 --seed 101 --randomize --workers 4 --out runs/v2/eval_check` replayed the original openings at 28.75% (95% paired interval 17.50% to 40.00%) versus the saved deterministic 26.25%. It took 678.21 seconds, 16.96 seconds per game.

Reran the command with `--opening-pairs 2 --openings runs/main/openings.csv` and worker counts 1 and 4 in `runs/v2/pace_1` and `runs/v2/pace_4`. The game CSVs matched exactly. On that four-game sample, serial took 56.54 seconds per game versus 13.38 with four workers, a 4.23-fold speedup. The full compatibility run used the same 20 opening records as v1.

## Task 3 — Training variants

Launched `python train.py --games 3000 --seed 7 --checkpoint-every 1000 --out runs/v2/ab/<variant>` in three separate Windows processes, using no extra flags for A, `--gamma 1.0` for B, and `--gamma 1.0 --target-sync 500` for C.

The matched evaluations use `python evaluate.py --candidate runs/v2/ab/<variant>/final.pt --opponent <opponent> --depth 2 --opening-pairs <pairs> --seed 303 --randomize --workers 4 --out runs/v2/ab/<variant>_vs_<opponent> --exclude runs/main/openings.csv runs/improve/fresh/openings.csv`. The first 50-pair material run supplies `runs/v2/openings_303.csv`. The later runs pass it via `--openings`, and the 20-pair random checks use its first 20 positions.
Training logs and final checkpoints confirmed 3,000 games for A, B, and C in 5,350.38, 4,654.12, and 4,712.35 seconds, respectively. The PowerShell launcher reported failure when reading the process exit status. Loaded and verified all nine interval checkpoints and the three final checkpoints, then restarted the evaluation stage from those saved files.

The saved 303 scores against material were A 51.5%, B 25.0%, and C 30.5%. Against random they were 92.5%, 97.5%, and 97.5%, respectively. A led C by 21.0 points and cleared both stop thresholds. The fixed rule selected A, using gamma 0.99 and online-network TD targets. Independently verified all 420 game records, paired colors, scores, and saved opening files.
The first Task 3 commit skipped nine result directories because Python's Windows temporary-directory ACL blocked Git's staging process. Recreated the directories with inherited workspace permissions and verified every CSV and JSON byte. Updated future match output staging and reran `python -m pytest -q tests/test_evaluate.py` with six passes.

## Task 4 — Main runs and learning curve

A's selected settings already match the training defaults. Started seeds 7, 8, and 9 at 10,000 games with `python train.py --games 10000 --seed <seed> --checkpoint-every 1000 --out runs/v2/seed<seed>` in parallel. The controller records the pace from each 500-game log and uses the prescribed 6,000-game restart if any seed exceeds 1.5 seconds per game.

The curve script needs more than about 60 added lines to keep checkpoint validation, output reuse, and both labeled plot panels in one entry point. The actual curve will evaluate every 2,000 games to stay within the compute budget given the measured depth-2 evaluation times. All 1,000-game checkpoints are still saved.
The 500-game pace was 0.741, 0.717, and 0.727 seconds per game for seeds 7, 8, and 9 respectively, so all three retain the 10,000-game budget. `python -m pytest -q tests/test_curve.py` passed, including both tiny-run artifacts and the cached rerun. The local figure dependency is matplotlib 3.11.2 with NumPy 2.5.5.

Training finished for all three seeds. Verified the 30 interval files, their settings and seed, and exact agreement between each final checkpoint and its 10,000-game interval file. The saved `main_training_times.csv` records 21,023.95 seconds for seed 7, 21,302.20 for seed 8, and 20,422.77 for seed 9 (2.102, 2.130, and 2.042 seconds/game). Resumed the curve with `python curve.py --runs runs/v2/seed7 runs/v2/seed8 runs/v2/seed9 --pairs 30 --seed 404 --workers 4 --every 2000`, reusing seven completed evaluations.
The 404 run finished with 15 measured checkpoints across 900 games. Verified all 15 opening CSVs byte for byte, recalculated scores and bootstrap intervals, and checked every color pair. A full rerun reused every matchup and regenerated the CSV and PNG. The final curve scores were 56.67%, 60.00%, and 52.50%. The last-three means were 56.11%, 58.06%, and 55.83%. The conditions for extending training were not met.

## Task 5 — Held-out evaluation and report

The report reader needs more than about 60 added lines to verify the eight matchup artifacts, report each bootstrap interval without pooling seeds, and render the variant and stability tables. Prepared it while the Task 4 runs were in progress. The optional depth-three comparison is skipped because the measured depth-two runtime already exceeds its 30-minute allowance.

Generated the 505 opening file once and reused all 100 pairs for material matchups and its first 50 for random matchups. Verified no overlap with the 303, 404, or v1 openings. Reran the paired bootstrap directly on every CSV and verified all 1,200 games and eight summaries.

```powershell
python evaluate.py --candidate runs/v2/seed7/final.pt --opponent material --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed7_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed8/final.pt --opponent material --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed8_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed9/final.pt --opponent material --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed9_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/main/final.pt --opponent material --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 --randomize --workers 4 --out runs/v2/eval/v1_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed7/final.pt --opponent random --depth 2 --opponent-depth 2 --opening-pairs 50 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed7_vs_random --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed8/final.pt --opponent random --depth 2 --opponent-depth 2 --opening-pairs 50 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed8_vs_random --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed9/final.pt --opponent random --depth 2 --opponent-depth 2 --opening-pairs 50 --seed 505 --randomize --workers 4 --out runs/v2/eval/seed9_vs_random --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate material --opponent random --depth 2 --opponent-depth 2 --opening-pairs 50 --seed 505 --randomize --workers 4 --out runs/v2/eval/material_vs_random --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python report.py
```

Seed 7 and seed 9 were on par with material. Seed 8 beat material on this set. The seed mean was 53.33% with a 50.50% to 57.75% range. The median seed was 7. The report and README tables derive from the saved records.

## Task 6 — Demo, documentation and CI

The demo loads the median seed from `runs/v2/results.json`. On the real seed-7 checkpoint, Streamlit AppTest verified a legal opening computer move when playing White, the side-to-move value display, and a human move followed by one computer reply. A local launch with `streamlit run app.py --server.address 127.0.0.1 --server.port 8509` returned HTTP 200 for both the health endpoint and app page.

Moved the three plans to `docs/` with `git mv` and archived the v1 hybrid notes. `python -m pip install -r requirements.txt --disable-pip-version-check` accepted the pinned versions on the project virtual environment. The only new direct pins are NumPy 2.5.5 and matplotlib 3.11.2.

The GitHub Actions workflow is committed locally and triggers on push. Its first run is pending the first GitHub push. The unrelated untracked `conv` file was left in the working directory.

Final `python -m pytest -q` passed all 29 tests, including the legacy 156-turn game. `python -m pip check` reported no broken requirements. Verified all local README links, and `git diff --exit-code 3934e19 -- runs/main runs/improve` confirmed both v1 directories were unchanged.

### Project owner handoff

- Rename the GitHub repository and add its description and topics.
- Choose a license if desired.
- Save a screenshot or GIF as `docs/demo.png` and link it from the README.
- Deploy the app only if desired.
- Practice explaining the encoding, TD target sign, search, and paired-opening protocol.

### Future work

Repeat the comparison against stronger opponents and additional independent opening sets to check how well the result generalizes.

## Follow-up

### Task 1 — Decisive games

Ran `python report.py --secondary-only` and `python -m pytest -q tests/test_evaluate.py` (8 passed). Confirmed all four sets of wins, losses, and cutoffs match the saved primary results and the paired score intervals reproduce exactly. The README primary table and saved primary report are unchanged.

Seed 7 won 35 of 63 decisive games and reached the cutoff in 119 of 200 games. The decisive intervals include parity for seeds 7 and 9, are above parity for seed 8, and are below parity for v1. None of the 2,000 paired resamples per matchup lacked decisive games. The fixture checks also covered empty decisive draws and samples that must be skipped.

### Task 2 — Depth-three comparison

Ran `python evaluate.py --candidate runs/v2/seed7/final.pt --opponent material --depth 3 --opponent-depth 3 --opening-pairs 2 --seed 505 --randomize --workers 4 --out runs/v2/depth3_pilot --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv`. The four games took 117.40 seconds (29.35 seconds per game), projecting 19.57 minutes for 20 pairs or 9.78 minutes for 10 pairs. Selected 20 pairs per seed. The three matchups run sequentially with four workers each.

Ran `python -m pytest -q tests/test_evaluate.py -k 'depth3 or bootstrap or decisive'` (5 passed). The report fixture uses the same opening prefix at both depths and builds both files. Without the depth-three folder, `python report.py --secondary-only` still succeeds and writes only the decisive-game report.

```powershell
python evaluate.py --candidate runs/v2/seed7/final.pt --opponent material --depth 3 --opponent-depth 3 --opening-pairs 20 --seed 505 --randomize --workers 4 --out runs/v2/eval_d3/seed7_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed8/final.pt --opponent material --depth 3 --opponent-depth 3 --opening-pairs 20 --seed 505 --randomize --workers 4 --out runs/v2/eval_d3/seed8_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python evaluate.py --candidate runs/v2/seed9/final.pt --opponent material --depth 3 --opponent-depth 3 --opening-pairs 20 --seed 505 --randomize --workers 4 --out runs/v2/eval_d3/seed9_vs_material --exclude runs/v2/openings_303.csv runs/v2/openings_404.csv runs/main/openings.csv runs/improve/fresh/openings.csv --openings runs/v2/openings_505.csv
python report.py --secondary-only
```

- Seed 7: 61.25% (52.50% to 70.00%), 40 games in 24.91 minutes.
- Seed 8: 68.75% (58.75% to 78.75%), 40 games in 28.64 minutes.
- Seed 9: 50.00% (40.00% to 60.00%), 40 games in 39.37 minutes.

Verified every opening prefix, color pair, count, and confidence interval against the saved game CSVs. The primary results, curve, and all earlier game data are unchanged.

### Task 3 — Cleanup and CI

Searched the code, tests, README, notes, and plans for the seven scratch folders. Only historical commands referenced them. Removed their tracked files with `git rm -r` in `followup-3: clean scratch runs and verify the repository`. All seven are available in its parent `af773b3`.

Moved the follow-up plan to `docs/FOLLOWUP_PLAN.md` and added the plain-language summary and demo screenshot placeholder. The CV bullet matches the prior text exactly. Confirmed the caches and temporary match folders are ignored with no tracked files, and added the untracked `conv` file to the ignore list.

CI status is **not verified**. `gh run list --repo harichatni01/ml --workflow tests.yml --limit 1` returned an authentication requirement (exit 4), and the workflow page could not be opened without access. The existing workflow and version pins remain as saved.

After cleanup, `python -m pytest -q --junitxml .venv/checkers_followup_pytest.xml` passed 33 tests. Regenerated `runs/v2/pytest_summary.json` from the pytest XML and updated the README count from that JSON. `python -m pip check` reported no broken requirements. Verified UTF-8 without a BOM and checked that the primary table, the CV bullet, and both old experiment trees and their protected artifacts are unchanged.

#### Project-owner handoff

- Push the follow-up commits and check the workflow result and README badge.
- Rename the repository if desired and update the badge and repository links. Add a description and topics.
- Add `docs/demo.png` and replace the README placeholder. Choose a license if desired.
- Prepare to explain the encoding, the TD target sign, the search, and the paired-opening method.
