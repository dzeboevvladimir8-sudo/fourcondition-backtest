"""
Attempts to break the result of rebalance_test.py. Written AFTER seeing that it passed, so nothing here can
upgrade the verdict, and no setting below may be picked because it looks better.

    python rebalance_checks.py
"""
import numpy as np
import pandas as pd
import yfinance as yf

import rebalance_test as rt


def closes(t):
    s = yf.Ticker(t).history(start="2002-07-01", end="2026-11-28", auto_adjust=True)["Close"].dropna()
    s.index = pd.DatetimeIndex(s.index.tz_localize(None)).normalize()
    return s


def rewrite(spy, tlt):
    """The same rules again from daily returns and month groups, sharing no code with rebalance_test.py."""
    r = pd.concat([spy.pct_change(), tlt.pct_change()], axis=1, keys=["s", "b"]).dropna()
    gaps, out = [], []
    for per, g in r.groupby([r.index.year, r.index.month]):
        if per in ((2002, 7), (2026, 11)):
            continue
        early, late = g.iloc[:-7], g.iloc[-6:]
        gap = (1 + early.s).prod() - (1 + early.b).prod()
        if len(gaps) >= 36:
            z = gap / pd.Series(gaps[-36:]).std()
            if abs(z) > 0.618:
                win, lose = ("b", "s") if z > 0 else ("s", "b")
                out.append((late.index[-1], z, (1 + late[win]).prod() - (1 + late[lose]).prod() - 0.0008))
        gaps.append(gap)
    return pd.DataFrame(out, columns=["end", "z", "net"])


def main():
    spy, tlt = closes("SPY"), closes("TLT")
    tr = rt.trades(spy, tlt)
    f = lambda v: "n {:>3}  avg {:+.2%}  t {:+.2f}  won {:.0%}".format(*rt.stat(v))
    print("CHECK 1 original      ", f(tr.net))
    w = rewrite(spy, tlt)
    print("CHECK 1 rewritten     ", f(w.net), " same trades:", list(w.end) == list(tr.end), " biggest difference:", f"{np.abs(w.net.values - tr.net.values).max():.1e}" if len(w) == len(tr) else "n/a")
    v = tr.net.sort_values()
    print("CHECK 2 median trade  ", f"{v.median():+.2%}")
    for k in (3, 5, 10):
        print(f"CHECK 2 without best {k:>2}", f(v[:-k]))
    print("CHECK 2 best:", ", ".join(f"{a.date()} {b:+.1%}" for a, b in tr.nlargest(5, "net")[["end", "net"]].values), "| worst:", ", ".join(f"{a.date()} {b:+.1%}" for a, b in tr.nsmallest(3, "net")[["end", "net"]].values))
    for a, b in ((2005, 2010), (2011, 2015), (2016, 2020), (2021, 2026)):
        print(f"CHECK 3 {a}-{b}     ", f(tr.net[tr.end.dt.year.between(a, b)]))
    sh = {e: rt.stat(rt.trades(spy, tlt, e).net) for e in range(0, 21)}
    print("CHECK 4 pretend month-end is N days early:", "  ".join(f"{e}:{s[1]*100:+.2f}%(t{s[2]:+.1f})" for e, s in sh.items()))
    for k in (0.25, 0.618, 1.0, 1.5):
        row = []
        for h in (2, 4, 6, 8, 10):
            rt.K, rt.HOLD = k, h
            s = rt.stat(rt.trades(spy, tlt).net)
            row.append(f"{h}d {s[1]*100:+.2f}%(t{s[2]:+.1f})")
        print(f"CHECK 5 k={k:<6}", "  ".join(row))
    rt.K, rt.HOLD = 0.618, 6
    rng = np.random.default_rng(1)
    t0 = rt.trades(spy, tlt)
    raw = (t0.raw * np.sign(t0.z)).to_numpy()            # bonds minus stocks in those windows
    sims = [(raw * rng.permutation(np.sign(t0.z.to_numpy()))).mean() for _ in range(20000)]
    print(f"CHECK 6 shuffled directions do as well: {np.mean(np.array(sims) >= t0.raw.mean()):.3%}")
    # CHECK 7: no shorting. 50/50 normally; all in the lagging fund for the last 6 days when |z| > k
    r = pd.concat([spy.pct_change(), tlt.pct_change()], axis=1, keys=["s", "b"]).dropna()
    r = r[r.index > t0.end.iloc[0] - pd.Timedelta(days=40)]
    share = pd.Series(0.5, index=r.index)
    for e, z in zip(t0.end, t0.z):
        j = r.index.get_loc(e)
        share.iloc[j - 5:j + 1] = 0.0 if z > 0 else 1.0
    for nm, sv in (("SPY only", share * 0 + 1), ("50/50 fixed", share * 0 + .5), ("50/50 + rule", share)):
        x = sv * r.s + (1 - sv) * r.b - sv.diff().abs().fillna(0) * 2 * rt.COST
        eq = (1 + x).cumprod()
        print(f"CHECK 7 {nm:<13} {eq.iloc[-1] ** (252 / len(x)) - 1:+.1%} a year  Sharpe {x.mean() / x.std() * 252 ** .5:.2f}  worst drop {(eq / eq.cummax() - 1).min():.0%}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
