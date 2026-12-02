"""
Do the bot's filters keep users out of bad trades?

For every RAW strategy signal (conditions met, before filters) in the training window, record the
hold-N return and which filter (if any) blocked it. Compare blocked vs allowed.

    python backtest/filters_test.py            # training window 2016-11 -> 2022-11 only
    python backtest/filters_test.py --selftest

Pre-declared rule: the filters "work" if blocked signals' mean hold10 return is LOWER than allowed
signals', with a 95% week-bootstrap confidence interval for (blocked - allowed) entirely below 0.
Each signal is evaluated independently (no cooldown) so blocked and allowed are measured identically.
The holdout (2022-11 -> today) is not used.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt  # noqa: E402
from research import SPLIT, TRAIN_START  # noqa: E402

PRIMARY = "hold10"
EXITS = ["hold5", "hold10", "hold20"]
STRATS = [1, 2, 3, 4, 5, 6, 8, 9]          # 7 (small caps) excluded: survivorship-biased universe
ORDER = ["penny", "earnings", "fresh_low", "trend_gate", "velocity"]   # bot's check order
S = bt.SETTINGS


def filter_passes(t, x, earn_mask):
    """Per-filter pass masks, mirroring bt.filters_ok (which is verified against the bot)."""
    p = x["price"]
    m = {}
    m["penny"] = (p >= 1.0) if not bt.is_crypto(t) else pd.Series(True, index=x.index)
    m["earnings"] = ~earn_mask.reindex(x.index, fill_value=False) if earn_mask is not None \
        else pd.Series(True, index=x.index)
    m["fresh_low"] = ~(x["recent_min"] == x["lo52"]) & ~((p - x["lo52"]) / x["lo52"] <= S["fresh_low_proximity"])
    below200 = (x["sma200"] - p) / x["sma200"]
    m["trend_gate"] = ~((x["nbars"] >= 200) & (below200 > S["trend_gate_pct"]))
    m["velocity"] = ~((x["sma20"] - p) / x["sma20"] > bt.BOT["MAX_PCT_BELOW_20MA"]) & \
        ~((x["close_5ago"] - p) / x["close_5ago"] > bt.BOT["MAX_5DAY_DECLINE"])
    return {k: v.fillna(False).astype(bool) for k, v in m.items()}


def collect(data, earn, lo, hi):
    rows = []
    for s in STRATS:
        tick = [t for t in bt.STRATEGIES[s]["stocks"] if t in data]
        for t in tick:
            df = data[t]
            x = bt.indicators(df)
            a = bt.arrays(df, x)
            em = bt.earnings_blackout_mask(df.index, earn[t]) if t in earn else None
            raw = bt.raw_signal(s, x) & (x["nbars"] >= 21)
            fp = filter_passes(t, x, em)
            cost = bt.COST["stock"]
            for i in np.flatnonzero(raw.values):
                d = df.index[i]
                if d < lo or d >= hi:
                    continue
                rets = {}
                for rule in EXITS:
                    r = bt.simulate_exit(a, i, rule, cost)
                    rets[rule] = r[0] if (r and df.index[r[2]] < hi) else np.nan
                if np.isnan(rets[PRIMARY]):
                    continue
                first_block = next((k for k in ORDER if not fp[k].iat[i]), None)
                rows.append({"strategy": s, "ticker": t, "date": d, "blocked_by": first_block, **rets})
    return pd.DataFrame(rows)


def boot_diff(df, col, n=2000, seed=1):
    """Week-clustered bootstrap CI for mean(blocked) - mean(allowed)."""
    df = df.dropna(subset=[col]).copy()
    df["wk"] = df["date"].dt.to_period("W")
    weeks = df["wk"].unique()
    g = {w: grp for w, grp in df.groupby("wk")}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = rng.choice(weeks, size=len(weeks), replace=True)
        samp = pd.concat([g[w] for w in pick])
        b, a = samp.loc[samp.blocked_by.notna(), col], samp.loc[samp.blocked_by.isna(), col]
        if len(b) and len(a):
            diffs.append(b.mean() - a.mean())
    return np.percentile(diffs, [2.5, 97.5])


def pct(v):
    return "   n/a" if v is None or pd.isna(v) else f"{v*100:+.2f}%"


def summarize(df, label):
    al, bl = df[df.blocked_by.isna()], df[df.blocked_by.notna()]
    out = {"label": label, "n_allowed": len(al), "n_blocked": len(bl)}
    for rule in EXITS:
        out[f"allowed_{rule}"] = al[rule].mean()
        out[f"blocked_{rule}"] = bl[rule].mean()
    out["big_loss_allowed"] = (al[PRIMARY] <= -0.10).mean() if len(al) else np.nan
    out["big_loss_blocked"] = (bl[PRIMARY] <= -0.10).mean() if len(bl) else np.nan
    out["worst5_allowed"] = al[PRIMARY].quantile(0.05) if len(al) else np.nan
    out["worst5_blocked"] = bl[PRIMARY].quantile(0.05) if len(bl) else np.nan
    return out


def report(df):
    print("=" * 110)
    print(f"FILTER TEST — training window {TRAIN_START.date()} -> {SPLIT.date()} (holdout untouched), primary exit {PRIMARY}")
    print(f"raw signals: {len(df)}   allowed: {df.blocked_by.isna().sum()}   blocked: {df.blocked_by.notna().sum()}")
    print("-" * 110)
    s = summarize(df, "ALL")
    lo, hi = boot_diff(df, PRIMARY)
    print(f"POOLED  allowed {PRIMARY} {pct(s['allowed_hold10'])} | blocked {pct(s['blocked_hold10'])} | "
          f"diff {pct(s['blocked_hold10'] - s['allowed_hold10'])}  95% CI [{pct(lo)}, {pct(hi)}]")
    for rule in EXITS:
        print(f"   {rule:<6} allowed {pct(s[f'allowed_{rule}'])}  blocked {pct(s[f'blocked_{rule}'])}")
    print(f"   losses <= -10% in 10d: allowed {s['big_loss_allowed']*100:.1f}%  blocked {s['big_loss_blocked']*100:.1f}%")
    print(f"   worst 5% of trades:     allowed {pct(s['worst5_allowed'])}  blocked {pct(s['worst5_blocked'])}")
    verdict = "FILTERS WORK (blocked significantly worse)" if hi < 0 else \
        ("FILTERS HURT (blocked significantly better)" if lo > 0 else "NOT PROVEN (CI includes 0)")
    print(f"   VERDICT: {verdict}")
    print("-" * 110)
    print("PER FILTER (signals blocked by this filter first, vs all allowed):")
    al = df[df.blocked_by.isna()]
    for f in ORDER:
        sub = df[(df.blocked_by == f) | df.blocked_by.isna()]
        bl = df[df.blocked_by == f]
        if len(bl) < 20:
            print(f"  {f:<11} n={len(bl):>5}  (too few to judge)")
            continue
        lo, hi = boot_diff(sub, PRIMARY, n=1000)
        print(f"  {f:<11} n={len(bl):>5}  blocked {pct(bl[PRIMARY].mean())} vs allowed {pct(al[PRIMARY].mean())}  "
              f"diff {pct(bl[PRIMARY].mean() - al[PRIMARY].mean())}  CI [{pct(lo)}, {pct(hi)}]  "
              f"big-loss {(bl[PRIMARY] <= -0.10).mean()*100:.1f}% vs {(al[PRIMARY] <= -0.10).mean()*100:.1f}%")
    print("-" * 110)
    print("PER STRATEGY (hold10):")
    for st in STRATS:
        d = df[df.strategy == st]
        if not len(d):
            continue
        x = summarize(d, st)
        print(f"  S{st} {bt.STRATEGIES[st]['name'][:22]:<22} allowed n={x['n_allowed']:>5} {pct(x['allowed_hold10'])}  "
              f"blocked n={x['n_blocked']:>5} {pct(x['blocked_hold10'])}")
    print("=" * 110, flush=True)


def holdout_report(df):
    """Pre-declared (before running): claim PASSES if the share of signals losing >=10% within
    10 trading days is lower for ALLOWED than for BLOCKED signals, with the 95% week-bootstrap CI
    of (blocked rate - allowed rate) entirely above 0. Run once."""
    df = df.copy()
    df["big_loss"] = (df[PRIMARY] <= -0.10).astype(float)
    al, bl = df[df.blocked_by.isna()], df[df.blocked_by.notna()]
    lo, hi = boot_diff(df, "big_loss")
    print("=" * 110)
    print(f"HOLDOUT (one shot) {SPLIT.date()} -> {bt.END}  raw signals {len(df)}  "
          f"allowed {len(al)}  blocked {len(bl)}")
    print(f"  crash rate (<= -10% in 10d): allowed {al.big_loss.mean()*100:.2f}%  blocked {bl.big_loss.mean()*100:.2f}%")
    print(f"  difference (blocked - allowed): {(bl.big_loss.mean()-al.big_loss.mean())*100:+.2f} pts  "
          f"95% CI [{lo*100:+.2f}, {hi*100:+.2f}] pts")
    print(f"  mean {PRIMARY}: allowed {pct(al[PRIMARY].mean())}  blocked {pct(bl[PRIMARY].mean())}")
    print(f"  worst 5%: allowed {pct(al[PRIMARY].quantile(0.05))}  blocked {pct(bl[PRIMARY].quantile(0.05))}")
    for f in ORDER:
        b = df[df.blocked_by == f]
        if len(b) >= 20:
            print(f"  {f:<11} n={len(b):>5}  crash rate {b.big_loss.mean()*100:.1f}%")
    print(f"  VERDICT: {'PASS' if lo > 0 else 'FAIL'} (pre-declared: CI lower bound > 0)")
    print("=" * 110, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--end", default=bt.END.isoformat(), help="last day of the test period (YYYY-MM-DD or \'today\')")
    ap.add_argument("--holdout", action="store_true",
                    help="ONE-SHOT: test the pre-declared crash-rate claim on 2022-11 -> today")
    args = ap.parse_args()
    bt.set_end(args.end)
    if args.selftest:
        data = {f"T{k}": bt.synthetic(k) for k in range(6)}
        saved = bt.STRATEGIES
        bt.STRATEGIES = {s: {**saved[s], "stocks": list(data)} for s in saved}
        earn = {t: list(df.index[::63].date) for t, df in data.items()}
        idx = data["T0"].index
        df = collect(data, earn, idx[300], idx[2400])
        # every blocked signal must fail bt.filters_ok, every allowed one must pass it
        for t in data:
            x = bt.indicators(data[t])
            ok = bt.filters_ok(t, x, bt.earnings_blackout_mask(x.index, earn[t]))
            sub = df[df.ticker == t]
            for _, r in sub.iterrows():
                assert bool(ok.loc[r.date]) == pd.isna(r.blocked_by), (t, r.date, r.blocked_by)
        print(f"selftest: {len(df)} signals, blocked/allowed labels match bt.filters_ok: OK")
        report(df)
        return
    tick = sorted({t for s in STRATS for t in bt.STRATEGIES[s]["stocks"]})
    print(f"Downloading {len(tick)} tickers ...", flush=True)
    data, missing = bt.download(tick)
    print(f"Got {len(data)}; missing {len(missing)}: {', '.join(missing)}", flush=True)
    earn = bt.earnings_dates(list(data))
    print(f"Earnings dates for {len(earn)} stocks", flush=True)
    if args.holdout:
        holdout_report(collect(data, earn, SPLIT, pd.Timestamp(bt.END)))
    else:
        report(collect(data, earn, TRAIN_START, SPLIT))


if __name__ == "__main__":
    main()
