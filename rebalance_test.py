"""
Month-end rebalancing: do stocks lag bonds at the end of months in which they ran ahead, and the reverse?

    python rebalance_test.py --run        # downloads prices, prints the report
    python rebalance_test.py --selftest   # offline checks

The idea: funds that must stay near a fixed mix (say 60% stocks, 40% bonds) have to sell whichever rose more.

RULES, fixed and committed before any result was seen (1 Jan 2027). One setting, nothing is tuned.
  * SPY and TLT (long US government bonds), dividends included, from TLT's start in 2002 to 27 Nov 2026.
  * gap = SPY's return minus TLT's, from the last close of the previous month to the 8th-last close of this month.
  * z = gap / standard deviation of the same gap in the previous 36 months.
  * k = 0.618. z > k: own TLT and short SPY. z < -k: own SPY and short TLT. Otherwise no trade.
  * HOLD the last 6 trading days of the month: in at the 7th-last close (a day after the decision), out at the last.
  * Score = the long side minus the short side, less 0.02% for each of the 4 orders (both funds trade at
    spreads of about a cent).
  * PASS = average above 0 with t >= 3, above 0 in both halves, at least 100 trades. The bar is 3, not 1.65,
    because 18 ideas were tested before this one.
  * Reported, not part of the pass rule: the same with IEF (medium-term bonds) in place of TLT, and a control that
    pretends every month ends 10 trading days early. If the control does as well, month-end is not the reason.

Known weaknesses: with about 130 trades only a large effect, near 1% a trade, can reach t = 3, so a FAIL does not
prove the effect is absent. The idea is published, so others may already trade it.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

K, HOLD, LOOK, COST, END = 0.618, 6, 36, 0.0002, "2026-11-27"


def month_ends(index, early=0):
    """Positions of each finished month's last trading day, optionally `early` trading days sooner."""
    m = index.to_period("M")
    last = np.flatnonzero(m[:-1] != m[1:])             # the final, unfinished month is never counted
    return last - early


def trades(stock, bond, early=0):
    df = pd.concat([stock, bond], axis=1, keys=["s", "b"]).dropna()
    s, b, ends = df.s.to_numpy(), df.b.to_numpy(), month_ends(df.index, early)
    ends = ends[ends >= 0]
    rows, gaps = [], []
    for p, e in zip(ends[:-1], ends[1:]):
        d, i = e - HOLD - 1, e - HOLD                  # decision close, entry close
        if d <= p:
            continue
        gap = s[d] / s[p] - b[d] / b[p]
        if len(gaps) >= LOOK:
            z = gap / np.std(gaps[-LOOK:], ddof=1)
            if abs(z) > K:
                raw = (b[e] / b[i] - s[e] / s[i]) * np.sign(z)
                rows.append((df.index[e], z, raw, raw - 4 * COST))
        gaps.append(gap)
    return pd.DataFrame(rows, columns=["end", "z", "raw", "net"])


def stat(v):
    v = np.asarray(v)
    return len(v), v.mean(), v.mean() / (v.std(ddof=1) / math.sqrt(len(v))), (v > 0).mean()


def report(name, tr):
    half = len(tr) // 2
    parts = {"all": tr, "half 1": tr[:half], "half 2": tr[half:]}
    print(f"\n{name}, months ending {tr.end.iloc[0].date()} to {tr.end.iloc[-1].date()}")
    out = {}
    for n, x in (parts | {"stocks ran ahead": tr[tr.z > 0], "bonds ran ahead": tr[tr.z < 0]}).items():
        out[n] = stat(x.net)
        c, a, t, w = out[n]
        print(f"  {n:<18}{c:>5} trades  avg {a*100:+.2f}%  (before costs {x.raw.mean()*100:+.2f}%)  t {t:+.2f}  won {w*100:.0f}%")
    return out


def selftest():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2000-01-03", "2040-12-31")
    r = rng.normal(0, .01, (len(idx), 2))
    mk = lambda q: [pd.Series(np.exp(np.cumsum(q[:, j])), index=idx) for j in (0, 1)]
    s, b = mk(r)
    full, cut = trades(s, b), trades(s[:5000], b[:5000])
    assert np.allclose(full.net[:len(cut)], cut.net) and len(cut) > 50        # no look-ahead
    t = stat(full.raw)[2]
    assert abs(t) < 3, t                                                      # random prices: nothing
    e = month_ends(idx)
    row = full.iloc[10]
    j = idx.get_loc(row.end)
    assert j in e and abs(row.raw - np.sign(row.z) * (b.iloc[j] / b.iloc[j-6] - s.iloc[j] / s.iloc[j-6])) < 1e-12
    q = r.copy()                                                              # plant the effect and find it
    for p, x in zip(e[:-1], e[1:]):
        g = s.iloc[x-7] / s.iloc[p] - b.iloc[x-7] / b.iloc[p]
        q[x-5:x+1, 0] -= np.sign(g) * .003
    s2, b2 = mk(q)
    assert stat(trades(s2, b2).raw)[2] > 5 and stat(trades(s2, b2, 10).raw)[2] < 3
    print("SELFTEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.run:
        return ap.print_help()
    import yfinance as yf
    stop = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def closes(t):
        s = yf.Ticker(t).history(start="2002-07-01", end=stop, auto_adjust=True)["Close"].dropna()
        s.index = pd.DatetimeIndex(s.index.tz_localize(None)).normalize()
        return s[~s.index.duplicated()]

    spy, tlt, ief = closes("SPY"), closes("TLT"), closes("IEF")
    print(f"REBALANCING TEST to {END}, k = {K}, hold {HOLD} days")
    m = report("SPY vs TLT", trades(spy, tlt))
    report("SPY vs IEF (not part of the pass rule)", trades(spy, ief))
    report("CONTROL, months end 10 days early (not part of the pass rule)", trades(spy, tlt, 10))
    n, avg, t, _ = m["all"]
    ok = avg > 0 and t >= 3 and m["half 1"][1] > 0 and m["half 2"][1] > 0 and n >= 100
    print(f"\nVERDICT: {'PASS' if ok else 'FAIL'}\nDONE", flush=True)


if __name__ == "__main__":
    main()
