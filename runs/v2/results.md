# Checkers results

## Held-out comparison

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

The comparison contains 1200 games.

- Seed 7 is on par with the depth-2 material bot.

- Seed 8 beats the depth-2 material bot.

- Seed 9 is on par with the depth-2 material bot.

## Training variant comparison

| Variant | Training games | Material score | 95% interval | Random score | Wins | Draws | Losses | Cutoff draws | Final loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3000 | 51.50% | 45.50% to 57.50% | 92.50% | 18 | 67 | 15 | 48 | 0.002078 |
| B | 3000 | 25.00% | 20.00% to 30.00% | 97.50% | 3 | 44 | 53 | 37 | 0.007381 |
| C | 3000 | 30.50% | 25.00% to 36.00% | 97.50% | 8 | 45 | 47 | 34 | 0.017518 |

## Learning curve stability

| Training seed | Final training games | Final curve score | Mean of last three curve points |
| --- | --- | --- | --- |
| 7 | 10000 | 56.67% | 56.11% |
| 8 | 10000 | 60.00% | 58.06% |
| 9 | 10000 | 52.50% | 55.83% |

The curve sampled every 2,000 training games.

The median seed is 7 with checkpoint `runs/v2/seed7/final.pt`.

The report ran on Python 3.12.10.

Pytest reported 29 passed tests.
