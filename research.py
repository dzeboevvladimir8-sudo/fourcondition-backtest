"""
Indicator research with a locked holdout.

    python backtest/research.py --train              # 2016-11 -> 2022-11 only; holdout never computed
    python backtest/research.py --holdout R1a,E1b    # ONE-SHOT final exam on 2022-11 -> today
    python backtest/research.py --selftest           # offline checks on synthetic data

Rules fixed BEFORE any results were seen:
  * Candidates and their parameter neighbours are defined below and not edited after the train run.
  * Each family has ONE pre-declared exit rule. Selection uses only that exit.
  * Shortlist = best variant has clustered t(edge) > 2 AND every variant in the family has edge > 0
    AND the best variant's edge is > 0 in both halves of the training window.
  * Universe: large/mid-cap stocks from the strategy watchlists (ETFs, crypto and the small-cap list excluded).
  * Edge = mean trade return - mean random-entry return on the same tickers, same window, same exit.
  * t(edge) is clustered by entry week (trades on the same week are not independent).
  * S1/S2/S9 were picked after seeing full-period results, so their holdout test is less clean.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt  # noqa: E402  (verified engine; loads real bot logic, no side effects)

SPLIT = pd.Timestamp("2022-11-26")      # holdout starts here; never touched by --train
TRAIN_START = pd.Timestamp("2016-11-26")
TRAIN_MID = pd.Timestamp("2019-11-26")


# ---------------------------------------------------------------------------
# Extra indicators (all use data up to and including day t only)
# ---------------------------------------------------------------------------
def extra(df: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    c, o, v = df["close"], df["open"], df["volume"]
    e = x.copy()
    d = c.diff()
    g2 = d.where(d > 0, 0).rolling(2).mean()
    l2 = -d.where(d < 0, 0).rolling(2).mean()
    e["rsi2"] = 100 - 100 / (1 + g2 / l2)
    e["sma5"] = c.rolling(5).mean()
    e["mom12_1"] = c.shift(21) / c.shift(252) - 1          # 12-month return skipping last month
    e["hi252"] = c.rolling(252, min_periods=200).max()
    e["atr_pct"] = x["atr"] / c
    e["atr_pct_med"] = e["atr_pct"].rolling(252, min_periods=200).median()
    e["gap"] = o / c.shift(1) - 1
    e["up_day"] = c > o
    e["vr20"] = x["vr20"]
    return e


def earnings_reaction_days(index: pd.DatetimeIndex, dates) -> pd.Series:
    """True on the first two trading days on/after each earnings date (covers pre- and post-market reports)."""
    m = pd.Series(False, index=index)
    if not dates:
        return m
    pos = index.searchsorted([pd.Timestamp(d) for d in dates])
    for p in pos:
        for k in (p, p + 1):
            if 0 <= k < len(index):
                m.iat[k] = True
    return m


# ---------------------------------------------------------------------------
# Candidate families: (declared exit, {variant: signal_fn})
# Each signal fn: (e, earn_days) -> bool Series. Four conditions each.
# ---------------------------------------------------------------------------
def _f(s):
    return s.fillna(False).astype(bool)


def R1(k):   # short-term reversal inside an uptrend
    return lambda e, ed: _f((e.price > e.sma200) & (e.sma50 > e.sma200) & (e.rsi2 < k) & (e.price < e.sma5))


def R2(m, r):  # pullback in a 12-month momentum leader
    return lambda e, ed: _f((e.mom12_1 > m) & (e.price > e.sma200) & (e.price < e.sma20) & (e.rsi < r))


def B1(p, vr):  # 52-week-high breakout with trend + volume
    return lambda e, ed: _f((e.price >= e.hi252 * (1 - p)) & (e.sma50 > e.sma200) & (e.vr20 > vr) & (e.mom12_1 > 0))


def E1(g):   # post-earnings announcement drift
    return lambda e, ed: _f(ed & (e.gap >= g) & e.up_day & (e.price > e.sma50))


def L1(q):   # low-volatility uptrend, neutral momentum
    return lambda e, ed: _f((e.price > e.sma200) & (e.sma50 > e.sma200) & (e.atr_pct < e.atr_pct_med * q)
                            & (e.rsi >= 40) & (e.rsi <= 60))


def S1(r):   # current Conservative Income, RSI threshold as the neighbour knob
    return lambda e, ed: _f((e.rsi < r) & (e.price < e.sma200) & e.atr_low & (e.price <= e.lower_band * 1.02))


def S2(vr):  # current Growth Momentum, volume-surge knob
    return lambda e, ed: _f((e.rsi >= 40) & (e.rsi <= 55) & (e.price > e.sma50) & e.macd_bull & (e.vr20 > vr))


def S9(r):   # current Earnings Recovery, RSI knob
    return lambda e, ed: _f((e.rsi < r) & e.obv_up & (e.price < e.sma20) & (e.price < e.hi52 * 0.85))


FAMILIES = {
    "R1 short-term reversal":   ("hold5",  {"R1a": R1(5), "R1b": R1(10), "R1c": R1(15)}),
    "R2 momentum pullback":     ("hold10", {"R2a": R2(0.2, 50), "R2b": R2(0.3, 45), "R2c": R2(0.5, 45)}),
    "B1 52w-high breakout":     ("hold20", {"B1a": B1(0.0, 1.3), "B1b": B1(0.02, 1.3), "B1c": B1(0.02, 1.6)}),
    "E1 post-earnings drift":   ("hold20", {"E1a": E1(0.02), "E1b": E1(0.04), "E1c": E1(0.06)}),
    "L1 low-vol uptrend":       ("hold20", {"L1a": L1(0.8), "L1b": L1(0.9), "L1c": L1(1.0)}),
    "S1 Conservative Income":   ("hold20", {"S1a": S1(40), "S1b": S1(45), "S1c": S1(50)}),
    "S2 Growth Momentum":       ("hold10", {"S2a": S2(1.3), "S2b": S2(1.5), "S2c": S2(1.8)}),
    "S9 Earnings Recovery":     ("hold20", {"S9a": S9(40), "S9b": S9(45), "S9c": S9(50)}),
}
VARIANTS = {v: (fam, exit_, fn) for fam, (exit_, vs) in FAMILIES.items() for v, fn in vs.items()}
PEAD_FAMILY = "E1 post-earnings drift"   # exempt from the bot's post-earnings blackout


def universe():
    s = bt.STRATEGIES
    names = {t for n in (1, 2, 3, 5, 6, 8, 9) for t in s[n]["stocks"]}
    return sorted(t for t in names if t not in bt.ETFS and not bt.is_crypto(t))


# ---------------------------------------------------------------------------
# Window-restricted trading: signals AND exits must fall inside [lo, hi)
# ---------------------------------------------------------------------------
def trades_in_window(t, df, a, sig, rule, cost, lo, hi):
    out, busy, last = [], -1, None
    idx = df.index
    for i in np.flatnonzero(sig.values):
        d = idx[i]
        if d < lo or d >= hi or i <= busy:
            continue
        if last is not None and (d - last).days < bt.COOLDOWN_DAYS:
            continue
        r = bt.simulate_exit(a, i, rule, cost)
        if r is None:
            continue
        net, held, i_out = r
        if idx[i_out] >= hi:          # exit would leak past the window -> drop
            continue
        out.append((d, net))
        busy, last = i_out, d
    return out


def baseline_in_window(df, x, a, rule, cost, lo, hi, step=5):
    out, idx = [], df.index
    valid = (x["nbars"] >= 200).values
    for i in range(0, a["n"] - 1, step):
        d = idx[i]
        if d < lo or d >= hi or not valid[i]:
            continue
        r = bt.simulate_exit(a, i, rule, cost)
        if r and idx[r[2]] < hi:
            out.append(r[0])
    return out


def edge_stats(trades, base):
    if not trades or not base:
        return None
    r = np.array([x[1] for x in trades])
    b = float(np.mean(base))
    wk = pd.Series(r - b, index=pd.DatetimeIndex([x[0] for x in trades])).groupby(pd.Grouper(freq="W")).mean().dropna()
    t = wk.mean() / (wk.std(ddof=1) / math.sqrt(len(wk))) if len(wk) > 2 and wk.std(ddof=1) > 0 else float("nan")
    return {"n": len(r), "win": float((r > 0).mean()), "exp": float(r.mean()), "base": b,
            "edge": float(r.mean() - b), "t": float(t), "weeks": len(wk)}


def evaluate(data, earn, variants, lo, hi, halves=None):
    prepared = {}
    for t in data:
        df = data[t]
        x = bt.indicators(df)
        prepared[t] = (df, extra(df, x), bt.arrays(df, x),
                       earnings_reaction_days(df.index, earn.get(t, [])),
                       bt.earnings_blackout_mask(df.index, earn[t]) if t in earn else None)
    base_cache, results = {}, {}
    for v in variants:
        fam, rule, fn = VARIANTS[v]
        cost = bt.COST["stock"]
        all_tr = []
        for t, (df, e, a, ed, bm) in prepared.items():
            blackout = None if fam == PEAD_FAMILY else bm
            sig = fn(e, ed) & bt.filters_ok(t, e, blackout)
            all_tr += trades_in_window(t, df, a, sig, rule, cost, lo, hi)
        def base_for(l, h):
            key = (rule, l, h)
            if key not in base_cache:
                b = []
                for t, (df, e, a, ed, bm) in prepared.items():
                    b += baseline_in_window(df, e, a, rule, cost, l, h)
                base_cache[key] = b
            return base_cache[key]
        res = {"family": fam, "exit": rule, "all": edge_stats(all_tr, base_for(lo, hi))}
        if halves:
            for name, (l, h) in halves.items():
                res[name] = edge_stats([x for x in all_tr if l <= x[0] < h], base_for(l, h))
        results[v] = res
    return results


def shortlist(results):
    picks = []
    for fam in FAMILIES:
        vs = {v: r for v, r in results.items() if r["family"] == fam and r["all"]}
        if not vs:
            continue
        best = max(vs, key=lambda v: vs[v]["all"]["t"] if not math.isnan(vs[v]["all"]["t"]) else -99)
        b = vs[best]
        ok_t = b["all"]["t"] > 2
        ok_nb = all(r["all"]["edge"] > 0 for r in vs.values())
        ok_h = all(b[h] and b[h]["edge"] > 0 for h in ("h1", "h2"))
        picks.append((fam, best, ok_t, ok_nb, ok_h, ok_t and ok_nb and ok_h))
    return picks


def p(v):
    return "   n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v*100:+.2f}%"


def print_table(results, halves=True):
    print(f"{'var':<5} {'family':<24} {'exit':<6} {'n':>5} {'win%':>6} {'EXPECT':>8} {'random':>8} {'EDGE':>8} "
          f"{'t(clu)':>6}" + (f" {'edge h1':>8} {'edge h2':>8}" if halves else ""))
    for v, r in results.items():
        a = r["all"]
        if not a:
            print(f"{v:<5} {r['family'][:24]:<24} {r['exit']:<6}  (no trades)")
            continue
        line = (f"{v:<5} {r['family'][:24]:<24} {r['exit']:<6} {a['n']:>5} {a['win']*100:>5.1f}% {p(a['exp']):>8} "
                f"{p(a['base']):>8} {p(a['edge']):>8} {a['t']:>6.2f}")
        if halves:
            line += f" {p(r['h1']['edge'] if r.get('h1') else None):>8} {p(r['h2']['edge'] if r.get('h2') else None):>8}"
        print(line, flush=True)


def load_data():
    tick = universe()
    print(f"Universe: {len(tick)} large/mid-cap stocks. Downloading ...", flush=True)
    data, missing = bt.download(tick)
    print(f"Got {len(data)}; missing {len(missing)}: {', '.join(missing)}", flush=True)
    earn = bt.earnings_dates(list(data))
    print(f"Earnings dates for {len(earn)} stocks", flush=True)
    return data, earn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--holdout", type=str, default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--end", default=bt.END.isoformat(), help="last day of the test period (YYYY-MM-DD or \'today\')")
    args = ap.parse_args()
    bt.set_end(args.end)
    if args.selftest:
        return selftest()
    if args.train:
        data, earn = load_data()
        res = evaluate(data, earn, list(VARIANTS), TRAIN_START, SPLIT,
                       halves={"h1": (TRAIN_START, TRAIN_MID), "h2": (TRAIN_MID, SPLIT)})
        print("=" * 100)
        print(f"TRAINING WINDOW ONLY: {TRAIN_START.date()} -> {SPLIT.date()} (holdout not computed)")
        print_table(res)
        print("-" * 100)
        print("SHORTLIST (t>2, all neighbours edge>0, both halves edge>0):")
        for fam, best, a, b, c, ok in shortlist(res):
            print(f"  {fam:<24} best={best:<4} t>2:{a!s:<5} neighbours:{b!s:<5} halves:{c!s:<5} -> {'FINALIST' if ok else 'out'}")
        print("=" * 100, flush=True)
    elif args.holdout:
        finalists = [v.strip() for v in args.holdout.split(",") if v.strip()]
        unknown = [v for v in finalists if v not in VARIANTS]
        if unknown:
            raise SystemExit(f"unknown variants: {unknown}")
        data, earn = load_data()
        res = evaluate(data, earn, finalists, SPLIT, pd.Timestamp(bt.END))
        print("=" * 100)
        print(f"HOLDOUT (one shot): {SPLIT.date()} -> {bt.END}  finalists={finalists}")
        print_table(res, halves=False)
        print("=" * 100, flush=True)
    else:
        ap.print_help()


def selftest():
    stocks = {f"T{k}": bt.synthetic(k) for k in range(6)}
    earn = {t: list(df.index[::63].date) for t, df in stocks.items()}
    # 1) no look-ahead in the extra indicators / candidate signals
    df = stocks["T0"]
    full = extra(df, bt.indicators(df))
    cut = extra(df.iloc[:1800], bt.indicators(df.iloc[:1800]))
    ed_f = earnings_reaction_days(df.index, earn["T0"])
    ed_c = earnings_reaction_days(df.index[:1800], earn["T0"])
    for v, (fam, rule, fn) in VARIANTS.items():
        assert (fn(full, ed_f).iloc[:1800] == fn(cut, ed_c)).all(), f"look-ahead in {v}"
    print("no look-ahead in any candidate: OK")
    # 2) window discipline: no trade or exit outside [lo, hi)
    lo, hi = df.index[400], df.index[1500]
    x = bt.indicators(df)
    sig = pd.Series(True, index=df.index)
    tr = trades_in_window("T0", df, bt.arrays(df, x), sig, "hold20", 0.001, lo, hi)
    assert tr and all(lo <= d < hi for d, _ in tr)
    last_ok = max(d for d, _ in tr)
    assert df.index.get_loc(last_ok) + 1 + 19 < df.index.get_loc(hi), "exit leaked past window"
    print("window discipline: OK")
    # 3) S1/S2/S9 middle variants equal the bot's own rules (vectorised replica in bt)
    e = full
    for v, s in (("S1b", 1), ("S2b", 2), ("S9b", 9)):
        mine = VARIANTS[v][2](e, ed_f)
        theirs = bt.raw_signal(s, e)
        assert (mine == theirs).all(), f"{v} differs from bot strategy {s}"
    print("S1b/S2b/S9b match bot strategies 1/2/9: OK")
    # 4) end-to-end on synthetic data (expect ~zero edges)
    res = evaluate(stocks, earn, list(VARIANTS), stocks["T0"].index[300], stocks["T0"].index[2400],
                   halves={"h1": (stocks["T0"].index[300], stocks["T0"].index[1350]),
                           "h2": (stocks["T0"].index[1350], stocks["T0"].index[2400])})
    print_table(res)
    for fam, best, a, b, c, ok in shortlist(res):
        print(f"  {fam:<24} best={best:<4} -> {'FINALIST' if ok else 'out'}")
    print("SELFTEST PASSED")


if __name__ == "__main__":
    main()
