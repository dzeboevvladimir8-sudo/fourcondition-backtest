"""
Three trading formulas, each tested once.

    python formulas_test.py --run        # downloads prices, prints the full report
    python formulas_test.py --selftest   # offline checks on synthetic data

RULES, fixed and committed before any result was seen (1 Jan 2027). One setting each, nothing is tuned.

F1 volatility targeting, F2 trend. Both hold SPY or cash (13-week T-bill rate), from SPY's start in 1993.
  * F1: share in SPY = min(1, 15% / s), s = yearly volatility from s2[t] = 0.94 s2[t-1] + 0.06 r[t]^2.
        Traded only when the target is 10 points or more away from the share held.
  * F2: at each month's last close, hold SPY if its past 252-day return beat cash over the same days, else cash.
  * Dividends are included. A decision made on one close is traded at the NEXT close, 0.10% per side.
  * PASS = all of: Sharpe ratio (over cash) above buy-and-hold's in the whole period and in both halves; worst
    drop smaller than buy-and-hold's; the Sharpe gain is above 0 in at least 95% of 5,000 bootstrap samples
    (63-day blocks); and a higher Sharpe than buy-and-hold on at least 2 of QQQ, IWM and EFA.
    Passing means a better return for the risk. It does not mean more money than SPY.

F3 support, on the 2016-2026 stock list, trades scored against SPY over the same days (method: spy_test.py).
  * Lows m_i: closes that are the lowest of the 10 days before and after. Usable only once those 10 later days
    have passed; equal lows in a row count once. Lows older than 504 days are dropped.
  * S(p) = sum of exp(-ln2 * age/126) * exp(-(ln p - ln m_i)^2 / (2 * 0.015^2)): a fresh low at today's price counts 1.
  * Buy when S at today's close reaches 2 after being below 2 yesterday, and the price is at least 3% below
    its close 10 days ago (falling INTO support). Next open, hold 20 days, 0.10% per side.
  * PASS = average vs SPY above 0 with t >= 1.65 and above 0 in both halves, average vs list above 0, 60+ trades.
  * Control, not part of the pass rule: the same rule with every stock's lows moved 7% up or down (half of the
    stocks each way). If fake levels do as well, the levels are not what matters.

Known weaknesses: F1 and F2 are published ideas, so their authors had already seen much of this history. F3 uses
today's stock list. Three formulas at a 5% bar means roughly a 1 in 7 chance that a useless one passes.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

import bt
import research as rs
import spy_test as st

COST = 0.0010
TARGET, LAM, BAND = 0.15, 0.94, 0.10
W, HALF, KEEP, H, LEVEL, HOLD = 10, 126, 504, 0.015, 2.0, 20


# ---------------------------------------------------------------- F1, F2: SPY or cash
def vol_target(r):
    """Share wanted in the fund, decided on each close."""
    s2 = np.empty(len(r))
    s2[:21] = np.var(r[1:21])
    for i in range(21, len(r)):
        s2[i] = LAM * s2[i - 1] + (1 - LAM) * r[i] ** 2
    want = np.minimum(1, TARGET / np.sqrt(s2 * 252))
    held = np.empty(len(r))
    held[0] = want[0]
    for i in range(1, len(r)):
        held[i] = want[i] if abs(want[i] - held[i - 1]) >= BAND else held[i - 1]
    return held


def trend(r, cash, index):
    g, c = np.cumsum(np.log1p(r)), np.cumsum(np.log1p(cash))
    up = np.zeros(len(r))
    up[252:] = (g[252:] - g[:-252]) > (c[252:] - c[:-252])
    m = pd.Series(index.to_period("M"), index=index)
    last = (m != m.shift(-1)).to_numpy().copy()
    last[-1] = False                                   # the final month may be unfinished
    return pd.Series(np.where(last, up, np.nan), index=index).ffill().fillna(0).to_numpy()


def returns(w, r, cash):
    """Decided on close t, traded at close t+1, so it earns from day t+2."""
    pos = np.r_[w[0], w[0], w[:-2]]
    turn = np.abs(np.diff(np.r_[pos[0], pos]))
    return pos * r + (1 - pos) * cash - turn * COST, pos


def sharpe(x):
    return x.mean() / x.std() * math.sqrt(252)


def perf(x, cash):
    eq = np.cumprod(1 + x)
    return {"cagr": eq[-1] ** (252 / len(x)) - 1, "vol": x.std() * math.sqrt(252), "sharpe": sharpe(x - cash),
            "dd": (eq / np.maximum.accumulate(eq) - 1).min(), "end": eq[-1]}


def boot(a, b, n=5000, block=63, seed=1):
    """Share of block-bootstrap samples where a's Sharpe is above b's."""
    rng, T = np.random.default_rng(seed), len(a)
    k, off, wins = math.ceil(T / block), np.arange(block), 0
    for _ in range(n):
        ix = ((rng.integers(0, T, k)[:, None] + off) % T).ravel()[:T]
        wins += sharpe(a[ix]) > sharpe(b[ix])
    return wins / n


def overlay(name, px, rate, quiet=False):
    r = px.pct_change().fillna(0).to_numpy()
    cash = (rate.reindex(px.index).ffill().bfill() / 100 / 252).to_numpy()
    out = {}
    for f, w in (("F1 volatility target", vol_target(r)), ("F2 trend", trend(r, cash, px.index))):
        x, pos = returns(w, r, cash)
        out[f] = (x[253:], pos[253:])
    b, c, days = r[253:], cash[253:], px.index[253:]
    half = len(b) // 2
    line = lambda n, x, p: (lambda q: f"{n:<24}{q['cagr']*100:>8.1f}%{q['vol']*100:>8.1f}%{q['sharpe']:>8.2f}{q['dd']*100:>9.1f}%"
                            f"{q['end']:>9.1f}x{p:>9.0f}%{sharpe((x-c)[:half]):>8.2f}{sharpe((x-c)[half:]):>8.2f}")(perf(x, c))
    print(f"\n{name}, {days[0].date()} to {days[-1].date()} (halves split at {days[half].date()})")
    print(f"{'':<24}{'per year':>9}{'vol':>9}{'Sharpe':>8}{'worst':>10}{'$1 ->':>10}{'invested':>10}{'half 1':>8}{'half 2':>8}")
    print(line("Buy and hold", b, 100))
    res = {}
    for f, (x, pos) in out.items():
        print(line(f, x, pos.mean() * 100))
        a, bb = perf(x, c), perf(b, c)
        res[f] = {"full": a["sharpe"] > bb["sharpe"], "h1": sharpe((x-c)[:half]) > sharpe((b-c)[:half]),
                  "h2": sharpe((x-c)[half:]) > sharpe((b-c)[half:]), "dd": a["dd"] > bb["dd"]}
        if not quiet:
            res[f]["boot"] = boot(x - c, b - c)
    return res


# ---------------------------------------------------------------- F3: support
def strength(close, shift=0.0):
    """S at each day's close, using only lows confirmed by that day."""
    lp = np.log(np.asarray(close, float))
    n, s = len(lp), np.zeros(len(lp))
    lows = [i for i in range(W, n - W) if lp[i] < lp[i - W:i].min() and lp[i] <= lp[i:i + W + 1].min()]
    for i in lows:
        t = np.arange(i + W, min(n, i + KEEP + 1))
        s[t] += np.exp(-math.log(2) * (t - i) / HALF) * np.exp(-(lp[t] - lp[i] - shift) ** 2 / (2 * H ** 2))
    return s


def support_signal(close, shift=0.0):
    c = pd.Series(close).astype(float)
    s = pd.Series(strength(c, shift), index=c.index)
    return (s >= LEVEL) & (s.shift(1) < LEVEL) & (c <= 0.97 * c.shift(10))


def support(m):
    uni = [t for t in rs.universe() if t in m.x]
    sig = lambda f: pd.DataFrame({t: support_signal(m.x[t].price, f(k)) for k, t in enumerate(uni)}).reindex(m.days).eq(True)
    real, fake = sig(lambda k: 0.0), sig(lambda k: 0.07 if k % 2 else -0.07)
    hi = pd.Timestamp(bt.END) + pd.Timedelta(days=1)
    print(f"\nF3 SUPPORT, {len(uni)} stocks, hold {HOLD} days\n" + st.HEAD)
    a = st.summary(st.pick_trades(m, real, HOLD, st.LO, hi))
    h1 = st.summary(st.pick_trades(m, real, HOLD, st.LO, st.MID5))
    h2 = st.summary(st.pick_trades(m, real, HOLD, st.MID5, hi))
    for n, s in (("Support", a), ("  first half", h1), ("  second half", h2),
                 ("Control: fake levels", st.summary(st.pick_trades(m, fake, HOLD, st.LO, hi)))):
        print(st.line(n, s))
    ok = bool(a and h1 and h2 and a["n"] >= 60 and a["vs_spy"] > 0 and a["t_spy"] >= 1.65 and h1["vs_spy"] > 0
              and h2["vs_spy"] > 0 and a["vs_list"] > 0)
    print(f"F3 support: {'PASS' if ok else 'FAIL'}")


st.MID5 = pd.Timestamp("2021-11-27")


def selftest():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2000-01-03", periods=3000)
    r = rng.normal(.0004, .01, 3000) * np.where(np.arange(3000) // 500 % 2, 2.5, 1)
    cash = np.full(3000, .0001)
    # no look-ahead: a decision does not change when later data is removed
    for f in (lambda k: vol_target(r[:k]), lambda k: trend(r[:k], cash[:k], idx[:k])):
        assert np.allclose(f(3000)[:1950], f(2000)[:1950])
    w = np.zeros(3000); w[100:] = 1                     # decided on close 100: traded at close 101, earns from day 102
    x, pos = returns(w, r, cash)
    assert pos[101] == 0 and pos[102] == 1 and abs(x[102] - (r[102] - COST)) < 1e-12
    x, _ = returns(np.ones(3000), r, cash)
    assert np.allclose(x, r) and abs(boot(x, x + 1e-5 * rng.normal(size=3000), 200) - .5) < .5
    assert vol_target(r)[700:990].mean() < vol_target(r)[200:490].mean()    # less invested when wilder
    p = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
    assert np.allclose(strength(p)[:1500], strength(p.iloc[:1500]))         # lows wait for confirmation
    k = np.r_[np.linspace(110, 100, 20), np.linspace(100, 110, 20)]
    z = pd.Series(np.tile(k, 12))                        # bounces off 100 again and again
    hit = np.flatnonzero(support_signal(z))
    assert len(hit) and all(z[i] < 104 for i in hit) and hit[0] > 160, hit
    flat = pd.Series(np.r_[z[:20], [100.0, 100.0], z[20:40]])
    assert strength(flat).max() <= 1.0 + 1e-9            # a double low counts once
    names = sorted(rs.universe())[:30]
    data = {t: bt.synthetic(i) for i, t in enumerate(names)} | {"SPY": bt.synthetic(100, drift=.0004)}
    m = st.Market(data, {})
    st.LO = m.days[300]
    support(m)
    px = m.spy["close"]
    overlay("synthetic", px, pd.Series(2.0, index=px.index), quiet=True)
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
    bt.set_end(bt.END.isoformat())
    stop = (pd.Timestamp(bt.END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def closes(t):
        s = yf.Ticker(t).history(start="1990-01-01", end=stop, auto_adjust=True)["Close"].dropna()
        s.index = pd.DatetimeIndex(s.index.tz_localize(None)).normalize()
        return s[~s.index.duplicated()]

    print(f"FORMULAS TEST to {bt.END}")
    rate = closes("^IRX")
    main_res = overlay("SPY", closes("SPY"), rate)
    others = {t: overlay(t, closes(t), rate, quiet=True) for t in ("QQQ", "IWM", "EFA")}
    print()
    for f, v in main_res.items():
        n = sum(o[f]["full"] for o in others.values())
        ok = v["full"] and v["h1"] and v["h2"] and v["dd"] and v["boot"] >= .95 and n >= 2
        print(f"{f}: {'PASS' if ok else 'FAIL'}  higher Sharpe {v['full']}, halves {v['h1']}/{v['h2']}, smaller worst drop {v['dd']}, "
              f"bootstrap {v['boot']*100:.1f}%, other funds {n}/3", flush=True)
    want = sorted(set(rs.universe()) | {"SPY"})
    data, missing = bt.download(want)
    print(f"\n{len(data)} tickers, missing {len(missing)}: {', '.join(missing)}", flush=True)
    support(st.Market(data, {}))
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
