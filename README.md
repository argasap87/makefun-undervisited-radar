[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/argasap87/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/argasap87/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Breakout Forecaster

A program that reads one Roblox snapshot (`/input/<id>.in`) and writes a
ranked shortlist of at most 10 under-25k-visit games most likely to pass
100,000 visits within the next 30 days (`/output/<id>.out`).

## How it works

The hidden snapshots are simulated, so the forecaster is built from what
the simulation actually rewards, fitted only on the kit's 12 public
practice snapshots:

- **Spike-resistant features.** Daily counts are full of one-day spikes
  that fade within days, so every level is a median (last 3 days, last
  week, all 14 days, 2nd-smallest of the last week) and every trend is
  a log-linear fit on 3-day rolling medians — never a raw last-day
  value, which is exactly what the spike games inflate.
- **Sustained growth, not launch jumps.** New launches jump from 0 to
  ~1,000 visits in a day and then plateau, so week-over-week growth is
  measured on medians and the model learns to distrust a jump that is
  not followed by a rising tail (spike/decay shape features).
- **Staying power.** Favorites-per-visit × average session length is
  the noisy signal of whether a game keeps its players; it separates
  the new launches that sustain from the ones that fade.
- **Calibrated ranking.** A logistic regression over those features
  (plus a growth × level interaction) gives each eligible game a
  breakout probability; games at P ≥ 0.20 are picked, likeliest first.
  The list length adapts: quiet weeks get 2–5 picks, viral weeks 10.
- **No-breakout gate.** A week where nothing broke out is slower and
  weaker still — platform drift near zero *and* median sustained
  growth of established games negative — so the program answers with
  an empty list instead of guessing, because any pick there scores 0.

## Dev score

Leave-one-case-out on the 12 public practice snapshots: **88/96
points, 11 of 12 cases at or above the 0.4 bar** (the one miss is a
2-breakout quiet week whose second breakout is a marginal new launch).
All 3 no-breakout practice weeks are answered with an empty list.
The brief example scores 1 (names `g114` alone).

## Run

```sh
node main.ts            # grader: reads /input/<id>.in, writes /output/<id>.out
node main.ts in.json out.json   # local: explicit paths
```

Node 22, no dependencies, no network, deterministic, well under the
2-second cap per case.
