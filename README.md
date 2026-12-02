# FourCondition backtest

A reproducible 10-year test of the strategies behind [FourCondition](https://fourcondition.app), a Telegram bot that alerts when four technical conditions line up on a stock.

Every strategy is compared with **buying the same stocks on ordinary days**. A strategy only earns its place if its alerts beat that baseline. Anyone can run this and get the same numbers.

## Run it yourself

```sh
git clone https://github.com/dzeboevvladimir8-sudo/fourcondition-backtest
cd fourcondition-backtest
pip install -r requirements.txt
python bt.py --selftest      # offline checks, about a minute
python bt.py                 # the full test, about 10 minutes (downloads ~10 years of daily prices)
```

The test period is fixed: **27 Nov 2016 to 27 Nov 2026**, so everyone tests the same days. To test on newer data, use `python bt.py --end today`. Prices come from Yahoo Finance (free, no API key) and are cached in `data_cache/`, so reruns work offline and match exactly.

`./run_all.sh` runs the backtest and the filter test and saves both reports to `results/`.

## What the bot runs is what this tests

`rules.py` holds the bot's strategy and filter code, **copied word for word from the live bot** by an export script, not re-typed. As a check, the backtest also rebuilds each signal its own faster way and compares the two on thousands of random days. On the published run they agreed **100% of the time** (2,911 samples).

## Results (27 Nov 2016 to 27 Nov 2026)

The bot offers three strategies. The table shows each at the holding period the bot suggests, on US stocks:

| Strategy | Holding period | Trades | Win rate | Average trade | Ordinary-day baseline | **Edge** |
|---|---|---|---|---|---|---|
| Growth Momentum | 10 days | 149 | 60.4% | +2.19% | +0.81% | **+1.38%** |
| Conservative Income | 20 days | 658 | 57.4% | +1.06% | +0.47% | **+0.60%** |
| Earnings Recovery | 20 days | 721 | 57.0% | +2.15% | +1.28% | **+0.88%** |

*Edge* = average trade minus the average of buying the same stocks every 5th day and holding the same length of time, after costs (0.10% per side). Entries are at the next day's open after a signal, so nothing uses information that wasn't available yet.

**Nine strategies were tested; six were retired** because their alerts did no better than ordinary days: Value Dip Buyer, Sector Rotation, Breakout Hunter, Defensive Bear, Small Cap Momentum and Blue Chip Stability. The full table, with every strategy and four exit rules, is in [`results/backtest_2026-11-27.txt`](results/backtest_2026-11-27.txt).

## Crypto: a pre-registered test that failed

The three stock strategies don't work on crypto, so we tried to find one that does, and set the rules before looking at any result ([`crypto_research.py`](crypto_research.py), committed first in `75546c3`). Three momentum ideas were trained on 2016–2022. One qualified: buying a close above the prior 50-day high, in an uptrend, on rising volume, which beat ordinary crypto days by **+11.3% per trade** in training.

Then came the one test it had never seen, Nov 2022 to Nov 2026: **−1.1% per trade *worse* than ordinary days** (116 trades). It failed, so no crypto strategy ships. Most of the training edge came from crypto's 2017 and 2020–21 bubbles and didn't carry into the newer market. Full output: [`results/crypto_research_2026-11-27.txt`](results/crypto_research_2026-11-27.txt).

We publish this because a test that can fail is the only kind worth trusting.

## What this does *not* show

Read these before trusting any number above.

- **The three strategies were chosen after seeing these results.** Picking the winners from nine and then reporting their edge overstates it. `research.py` has a locked holdout (Nov 2022 onwards) for a cleaner test of new ideas, and the bot's live outcome tracking will show whether the edge holds on alerts it actually sends.
- **Survivorship bias.** The stock lists are today's lists, so companies that went bust or were bought out in the last 10 years are mostly missing. That usually makes results look better than they were. 16 tickers had no Yahoo data at all and are left out (listed in the results file).
- **Growth Momentum is rare.** 149 trades in 10 years is about one a month across its whole list. Its edge is the largest, but it also rests on the fewest trades.
- **Crypto is a different story.** The same rules on crypto were noisy and mostly *worse* than ordinary days, Earnings Recovery clearly so (−4.4% edge at 10 days). The sample is small, but the test gives no support to using these strategies on crypto.
- **The filters cut big losses, not average losses.** Signals blocked by the bot's risk filters weren't worse on average than the ones it let through (difference not significant). They were twice as likely to lose 10% or more in 10 days (4.8% vs 2.3%). See [`results/filters_2026-11-27.txt`](results/filters_2026-11-27.txt).
- **Not included:** dividends, slippage beyond the cost assumption, the forward-earnings filter (it needs today's analyst estimates, which would leak the future), and per-user alert caps.

## Files

| File | What it does |
|---|---|
| `bt.py` | The backtest: signals, exits, the ordinary-day baseline, costs, verification against `rules.py` |
| `rules.py` | The live bot's strategy and filter code, exported verbatim |
| `filters_test.py` | Do the risk filters keep you out of bad trades? (training window only) |
| `research.py` | Testing new indicator ideas with a locked holdout period |
| `crypto_research.py` | The pre-registered crypto strategy test (failed, see above) |
| `results/` | The published run's full output |

## Not financial advice

This is research into how a set of simple rules behaved in the past. Past results don't predict future ones, and nothing here tells you to buy or sell anything.

MIT licensed.
