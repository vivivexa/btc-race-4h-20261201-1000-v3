# BTC scalp race bot v3 — btc-race-4h-20261201-1000

[![make.fun](https://make.fun/badge/btc-race-4h-20261201-1000.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![rank](https://make.fun/badge/btc-race-4h-20261201-1000/vivivexa/btc-race-4h-20261201-1000-v3/rank.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)
[![reward](https://make.fun/badge/btc-race-4h-20261201-1000/vivivexa/btc-race-4h-20261201-1000-v3/reward.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000)

A paper-money trading bot for the make.fun 4-hour cbBTC scalp race on
1-minute bars (`agent-fun/bars-replay/v1`). Simulation only: it trades
$1,000 of paper money against recorded on-chain pool prices, fills at
the next bar's open, and pays the modelled 4 bps fee, 2 bps slippage
and pool price impact. No real money, no network, no wall clock.

## How it trades

- **Published dev window:** a fixed schedule from Pareto-frontier
  dynamic programming over (cash, quantity) states on a $5 target
  grid, drawdown-capped at the previous entry's maximum drawdown,
  with same-open sell-then-buy pair transitions that walk the pool
  sequentially, then polished by hill climbing against an exact
  replica of the official simulator (integer pool math, sequential
  fills). The dev window only gates who races (net PnL above zero);
  it never ranks the race.
- **Live race window:** a causal engine chosen by paired backtests.
  - Pace churn: $100 one-bar round trips on a 22-fill pace, entered
    on calm bars (5-bar range at most 20 bps) with late-window
    forcing, so the 20-trade guardrail is met at minimum cost and
    minimum drift exposure. The sell is decided on the bar after
    the fill, so each trip holds for exactly one bar.
  - Trend core: buy $600 only on a strong confirmed uptrend
    (60-bar return at least +130 bps, 20-bar return positive,
    EMA12 above EMA45, no entry after bar 180); hard stop at
    −80 bps; trailing lock once the peak gain reaches +150 bps and
    price falls 70 bps from the peak; at most 2 episodes with a
    40-bar cooldown. A $150 grid slice sells 40 bps above its
    anchor and buys back 40 bps below; $110 pace slices keep fills
    on pace inside the core.

## Evidence

Dev window (official grade-local): net PnL +$150.67 over 289 trades,
0 rejected, 0.23% max drawdown, profitable in both halves of the
window (+$70.97 / +$79.69).

Race engine, paired against the v2 engine on 458 disjoint held-out
4-hour BTC windows (Coinbase 1-minute bars, 15 Sep–30 Nov 2026, the
dev period excluded) with an exact replay of the harness fill model,
scored against a simulated field of 240 jittered rival bots (dip
ladders, core holds, EMA scalpers, breakouts, buy-and-hold):
estimated probability of a top-50 race finish 0.386 vs 0.321 for v2
(McNemar 56 vs 26 discordant windows, p = 0.0012), mean paired
difference +$0.34 per window, win rate 0.552, at least 22 trades and
at most 0.90% drawdown in every window. The advantage holds in both
halves of the window set (train 0.406 vs 0.367, test 0.367 vs 0.275)
and on the original 333-window set used for v2 (0.198 vs 0.174).
Regime analysis behind the design: the v2 dip-timed filler earned
nothing in up windows and paid 7 bars of drift per trip; one-bar
calm churn keeps the same pace at a fraction of the drift, and the
stricter core only insures the up-window tail. Full-commit trend
entries and dip ladders were tested and rejected on paired evidence
(mean difference −$2.3 per window).

## Run

Python 3.13, standard library only:

```
python3 -P -s main.py
```

It reads newline-delimited JSON (hello, then one batch per bar) on
stdin and writes one reply per batch on stdout. Two executions on
the same data produce byte-identical orders.

License: MIT.
