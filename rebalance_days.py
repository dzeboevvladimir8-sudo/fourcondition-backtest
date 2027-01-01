"""Why does moving month-end by one day kill the result? Day-by-day look. Written after the verdict; descriptive only."""
import numpy as np
import pandas as pd

import rebalance_test as rt
from rebalance_checks import closes


def main():
    df = pd.concat([closes("SPY"), closes("TLT")], axis=1, keys=["s", "b"]).dropna()
    d = (df.b.pct_change() - df.s.pct_change()).to_numpy()          # bonds minus stocks, daily
    t0, t1 = rt.trades(df.s, df.b), rt.trades(df.s, df.b, 1)
    at = np.array([df.index.get_loc(e) for e in t0.end]); sg = np.sign(t0.z.to_numpy())
    row = []
    for k in range(-12, 11):
        v = sg * d[at + k]
        row.append(f"{k:+d}:{v.mean()*100:+.2f}%(t{v.mean()/(v.std(ddof=1)/len(v)**.5):+.1f})")
    print("DAYS signed daily return, 0 = last day of month; rule holds -5..0 |", "  ".join(row))
    s1 = pd.Series(np.sign(t1.z.to_numpy()), index=[df.index.get_loc(e) + 1 for e in t1.end])
    s0 = pd.Series(sg, index=at)
    both = s0.index.intersection(s1.index)
    print("DAYS trades in both:", len(both), "same direction:", int((s0[both] == s1[both]).sum()), "only original:", len(s0) - len(both), "only shifted:", len(s1) - len(both))
    w = lambda a, lo, hi, s: pd.Series({i: s[i] * (df.b.iloc[i + hi] / df.b.iloc[i + lo] - df.s.iloc[i + hi] / df.s.iloc[i + lo]) for i in a})
    same = [i for i in both if s0[i] == s1[i]]
    a, b = w(same, -6, 0, s0), w(same, -7, -1, s0)
    print(f"DAYS same trades: original window {a.mean():+.2%}, one day earlier {b.mean():+.2%}")
    x = w(s0.index.difference(same), -6, 0, s0); y = w(s1.index.difference(same), -7, -1, s1)
    print(f"DAYS other trades: original {len(x)} at {x.mean():+.2%}, shifted {len(y)} at {y.mean():+.2%}")
    diff = (a - b).sort_values()
    print("DAYS biggest gaps (original minus shifted):", ", ".join(f"{df.index[i].date()} {v:+.1%}" for i, v in diff.iloc[::-1][:6].items()))
    print(f"DAYS gap without the 5 largest: {diff.iloc[:-5].mean():+.2%}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
