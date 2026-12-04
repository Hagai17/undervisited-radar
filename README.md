[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hagai17/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Hagai17/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox game records and ranks the
undervisited games (under 25,000 total visits) most likely to pass 100,000
visits within the following 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a logistic model over 25 features of its 14-day visit history:

- **Growth:** the log-linear growth rate of daily visits, and the growth
  rate the game would need to reach 100k in 30 days from its recent pace.
- **Staying power:** how smoothly it grew (log-fit quality and scatter),
  so a one-day spike that fades is not mistaken for a real breakout.
- **Engagement:** favorites as a share of visits, and average session
  length.
- **Context:** age since release, recent visit level, and week-level
  platform drift and momentum shared by the whole snapshot.

Two decisions sit on top of the per-game probabilities. A **week gate**
returns an empty list when platform momentum (last-day total visits over
first-day) is below 1.05 — in the practice weeks, a platform that was not
growing produced no breakouts, and an empty list is the only answer that
scores on such a week. Otherwise the **number of picks is chosen by
maximising expected DCG** (at most 10 picks, each with probability at
least 0.15), because listing extra long shots costs points once the list
outruns the breakouts it can plausibly hold.

The coefficients were fitted offline on the 12 public practice snapshots
in the kit and are baked into `main.py`; the program runs offline and
deterministically (two runs write byte-identical output).

## Usage

The grader places one snapshot at `/input/<id>.in`; the program writes
its answer to `/output/<id>.out`:

```sh
python3.13 main.py
```

The answer is `{"ranked": ["g123", "g45", ...]}`, at most 10 eligible
game ids, likeliest first — or an empty list when nothing looks like a
breakout.

## Practice results (official kit checker)

| case | kind | score |
| ---- | ---- | ----- |
| ex1 | brief example | 1.0000 |
| p01 | quiet week | 0.0000 |
| p02 | quiet week | 0.0000 |
| p03 | quiet week | 0.4693 |
| p04 | normal week | 0.5102 |
| p05 | normal week | 0.5399 |
| p06 | normal week | 0.5390 |
| p07 | viral week | 0.6429 |
| p08 | viral week | 0.8007 |
| p09 | viral week | 0.7818 |
| p10 | no breakout | 1.0000 |
| p11 | no breakout | 1.0000 |
| p12 | no breakout | 1.0000 |

11 of 13 cases clear the 0.4 practice bar. The honest weak spot is the
two quiet weeks: their breakouts are mostly new launches whose first days
of history do not separate them from look-alikes that fizzle.

## License

MIT — see [LICENSE](LICENSE).
