"""
Crypto strategy research, pre-registered.

    python crypto_research.py --selftest   # offline checks on synthetic data
    python crypto_research.py --run        # training, automatic pick, then ONE holdout test

Everything below was fixed and committed BEFORE any result was computed (see this file's git history):

  Universe   the bot's crypto pack (rules.PACKS["crypto"]), 0.20% cost per side, the bot's own risk filters.
  Families   three momentum ideas, each with ONE declared exit and three neighbouring variants (C1, C2, C3).
  Training   27 Nov 2016 -> 26 Nov 2022. A family qualifies only if its best variant has clustered t > 2,
             all three variants have edge > 0, and the best variant's edge is > 0 in both halves.
  Pick       Of the qualifiers, only the variant with the highest training t goes to the holdout
             (testing several and keeping the best would be cherry-picking).
  Holdout    26 Nov 2022 -> 27 Nov 2026, run once. PASS = edge > 0, clustered t >= 1.5, at least 30 trades.
             Otherwise FAIL, and no crypto strategy ships.

Edge = mean trade return minus buying the same coins every 5th day with the same exit (see bt.py).
Honest caveat: these ideas were chosen after the full-period run (bt.py) suggested trend-following does better
on crypto than dip-buying. The holdout years were part of that run, so the holdout is cleaner than a fresh
period but not perfectly clean. Live outcome tracking in the bot is the final test.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt        # noqa: E402
import research  # noqa: E402  (window-restricted trades, baseline and clustered edge statistics)

TRAIN_START, TRAIN_MID, SPLIT = research.TRAIN_START, research.TRAIN_MID, research.SPLIT
HOLDOUT = {"min_t": 1.5, "min_trades": 30}


def extra_crypto(df: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Momentum features. All use data up to and including day t only."""
    e = research.extra(df, x)
    c = df["close"]
    for n in (20, 30, 50):
        e[f"prior_hi{n}"] = c.shift(1).rolling(n).max()          # highest close of the n days BEFORE today
    for n in (7, 30, 60, 90):
        e[f"ret{n}"] = c / c.shift(n) - 1
    return e


def _f(s):
    return s.fillna(False).astype(bool)


def C1(n):   # breakout: close above the prior n-day high, in an uptrend, on above-average volume
    return lambda e: _f((e.price > e[f"prior_hi{n}"]) & (e.sma50 > e.sma200) & (e.vr20 > 1.2) & (e.rsi < 80))


def C2(n):   # trend persistence: positive n-day and 7-day return, above the 200-day average, not overheated
    return lambda e: _f((e[f"ret{n}"] > 0) & (e.ret7 > 0) & (e.price > e.sma200) & (e.rsi < 70))


def C3(r):   # pullback inside an uptrend: trend intact, RSI dipped, momentum turning back up
    return lambda e: _f((e.price > e.sma200) & (e.sma50 > e.sma200) & (e.rsi < r) & e.macd_bull)


FAMILIES = {
    "C1 breakout to new high":   ("hold10", {"C1a": C1(20), "C1b": C1(30), "C1c": C1(50)}),
    "C2 trend persistence":      ("hold20", {"C2a": C2(30), "C2b": C2(60), "C2c": C2(90)}),
    "C3 pullback in uptrend":    ("hold10", {"C3a": C3(40), "C3b": C3(45), "C3c": C3(50)}),
}
VARIANTS = {v: (fam, exit_, fn) for fam, (exit_, vs) in FAMILIES.items() for v, fn in vs.items()}


def evaluate(data, variants, lo, hi, halves=None):
    prepared = {}
    for t, df in data.items():
        x = bt.indicators(df)
        prepared[t] = (df, extra_crypto(df, x), bt.arrays(df, x))
    cost = bt.COST["crypto"]
    base_cache, results = {}, {}
    for v in variants:
        fam, rule, fn = VARIANTS[v]
        trades = []
        for t, (df, e, a) in prepared.items():
            sig = fn(e) & bt.filters_ok(t, e, None)
            trades += research.trades_in_window(t, df, a, sig, rule, cost, lo, hi)

        def base_for(l, h, rule=rule):
            key = (rule, l, h)
            if key not in base_cache:
                b = []
                for t, (df, e, a) in prepared.items():
                    b += research.baseline_in_window(df, e, a, rule, cost, l, h)
                base_cache[key] = b
            return base_cache[key]

        res = {"family": fam, "exit": rule, "all": research.edge_stats(trades, base_for(lo, hi))}
        for name, (l, h) in (halves or {}).items():
            res[name] = research.edge_stats([x for x in trades if l <= x[0] < h], base_for(l, h))
        results[v] = res
    return results


def qualifiers(results):
    """Families whose best variant passes every training rule. Returns [(variant, t)]."""
    out = []
    for fam in FAMILIES:
        vs = {v: r for v, r in results.items() if r["family"] == fam and r["all"]}
        if len(vs) < 3:
            continue
        best = max(vs, key=lambda v: vs[v]["all"]["t"] if not math.isnan(vs[v]["all"]["t"]) else -99)
        b = vs[best]
        ok = (b["all"]["t"] > 2
              and all(r["all"]["edge"] > 0 for r in vs.values())
              and all(b[h] and b[h]["edge"] > 0 for h in ("h1", "h2")))
        print(f"  {fam:<26} best={best}  t={b['all']['t']:.2f}  all variants edge>0: "
              f"{all(r['all']['edge'] > 0 for r in vs.values())}  both halves: "
              f"{all(b[h] and b[h]['edge'] > 0 for h in ('h1', 'h2'))}  -> {'QUALIFIES' if ok else 'out'}")
        if ok:
            out.append((best, b["all"]["t"]))
    return out


def holdout_verdict(r):
    a = r["all"]
    if not a:
        return False, "no trades"
    ok = a["edge"] > 0 and a["t"] >= HOLDOUT["min_t"] and a["n"] >= HOLDOUT["min_trades"]
    return ok, f"edge {a['edge']*100:+.2f}%  t {a['t']:.2f}  trades {a['n']}"


def run():
    tick = sorted(bt.CRYPTO)
    print(f"Crypto universe: {len(tick)} pairs. Downloading ...", flush=True)
    data, missing = bt.download(tick)
    print(f"Got {len(data)}; missing {len(missing)}: {', '.join(missing)}", flush=True)
    halves = {"h1": (TRAIN_START, TRAIN_MID), "h2": (TRAIN_MID, SPLIT)}
    res = evaluate(data, list(VARIANTS), TRAIN_START, SPLIT, halves)
    print("=" * 100)
    print(f"TRAINING: {TRAIN_START.date()} -> {SPLIT.date()}  (holdout not computed yet)")
    research.print_table(res)
    print("-" * 100)
    q = qualifiers(res)
    if not q:
        print("RESULT: no family qualified in training -> no holdout test, no crypto strategy ships.")
        print("=" * 100, flush=True)
        return
    pick = max(q, key=lambda x: x[1])[0]
    print(f"PICK for the one-shot holdout: {pick}")
    print("=" * 100, flush=True)
    hres = evaluate(data, [pick], SPLIT, pd.Timestamp(bt.END))
    print(f"HOLDOUT (one shot): {SPLIT.date()} -> {bt.END}  variant {pick}")
    research.print_table(hres, halves=False)
    ok, why = holdout_verdict(hres[pick])
    print(f"RESULT: {'PASS' if ok else 'FAIL'} — {why}  "
          f"(needs edge > 0, t >= {HOLDOUT['min_t']}, trades >= {HOLDOUT['min_trades']})")
    print("=" * 100, flush=True)


def selftest():
    coins = {f"Z{k}-USD": bt.synthetic(k, crypto=True) for k in range(5)}
    df = coins["Z0-USD"]
    full = extra_crypto(df, bt.indicators(df))
    cut = extra_crypto(df.iloc[:1800], bt.indicators(df.iloc[:1800]))
    for v, (fam, rule, fn) in VARIANTS.items():
        assert (fn(full).iloc[:1800] == fn(cut)).all(), f"look-ahead in {v}"
    print("no look-ahead in any candidate: OK")
    lo, mid, hi = df.index[400], df.index[1400], df.index[2400]
    res = evaluate(coins, list(VARIANTS), lo, hi, {"h1": (lo, mid), "h2": (mid, hi)})
    research.print_table(res)
    qualifiers(res)
    print("SELFTEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="training, automatic pick, one-shot holdout")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--end", default=bt.END.isoformat(), help="last day of the test period (YYYY-MM-DD or 'today')")
    args = ap.parse_args()
    bt.set_end(args.end)
    if args.selftest:
        return selftest()
    if args.run:
        return run()
    ap.print_help()


if __name__ == "__main__":
    main()
