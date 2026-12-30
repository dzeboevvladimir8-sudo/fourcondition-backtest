"""
Do the strategies beat simply owning SPY? And can anything be changed so that they do?

    python spy_test.py --run        # downloads prices, prints the full report
    python spy_test.py --forward    # paper trade: only signals after 30 Dec 2026, see FORWARD TEST below
    python spy_test.py --selftest   # offline checks on synthetic data

RULES, fixed and committed before any result was seen (30 Dec 2026):
  * Every trade is compared with SPY over the SAME days: SPY bought at the same open, sold at the same close.
    The strategy pays 0.10% per side, SPY pays nothing. Dividends are left out of both.
  * Second benchmark, "list": the average of every stock on the same list over the same days. The lists are
    today's, so companies that failed are missing and the lists themselves flatter any strategy. Beating SPY
    without beating the list means the stock list did the work, not the signal.
  * Part 1 scores the three live strategies as they are, at the holding period the bot suggests.
  * Part 2 tries improvements on TRAINING data only (Nov 2016 - Nov 2022).
      Overlays on each live strategy:
        a  only when SPY is above its 200-day average
        b  only stocks that beat SPY over the last 126 trading days
        c  both
      New ideas (3 variants each): R1 dip in an uptrend, R2 pullback in a 12-month leader, B1 52-week-high
      breakout, L1 quiet uptrend, E1 post-earnings drift (all as defined in research.py), and
      RS top 5/10/20% of the list by 12-month return (skipping the last month), above its 200-day average.
  * An idea QUALIFIES if its best variant has: average vs SPY > 0 in both halves of training, t >= 2 vs SPY,
    average vs list > 0 with t >= 1, at least 60 trades, and (new ideas) every variant is above SPY on average.
  * t is clustered by calendar month of entry: trades opened in the same month are mostly one market bet.
  * At most 3 qualifiers, highest t first, get ONE look at the holdout (Nov 2022 - Nov 2026).
    PASS = average vs SPY > 0 with t >= 1.65, average vs list > 0, at least 30 trades.
  * Known weakness: the live strategies were chosen after seeing 2016-2026 results, so the holdout is not
    fully clean for overlays on them. Around 9 ideas are tried, so one fluke in training is likely.
"""
from __future__ import annotations

# FORWARD TEST, fixed on 31 Dec 2026 before any of these signals existed:
#   RSa (top 5% momentum) narrowly failed the holdout, so it is paper traded instead of shipped. The live
#   strategies are scored next to it. Nothing below may be edited; rules.py is frozen at this commit too.
#   Signals count from 31 Dec 2026. One verdict, on signals up to 30 Jun 2027. PASS is the holdout rule: average vs SPY
#   above 0 with t >= 1.65, average vs list above 0, at least 30 trades. Earlier looks are progress, not verdicts.

import argparse
import math

import numpy as np
import pandas as pd

import bt
import research as rs

LO, MID, SPLIT = rs.TRAIN_START, rs.TRAIN_MID, rs.SPLIT
LIVE = {1: 20, 2: 10, 9: 20}
COST = bt.COST["stock"]


class Market:
    """Everything lined up on SPY's trading days: open/close, signals inputs and holding-period returns."""

    def __init__(self, data, earn):
        self.spy = data["SPY"]
        self.days = self.spy.index
        self.tick = [t for t in data if t != "SPY"]
        self.x, self.ed, self.bm = {}, {}, {}
        for t in self.tick:
            df = data[t]
            self.x[t] = rs.extra(df, bt.indicators(df))
            self.ed[t] = rs.earnings_reaction_days(df.index, earn.get(t, []))
            self.bm[t] = bt.earnings_blackout_mask(df.index, earn[t]) if t in earn else None
        grid = lambda col: pd.DataFrame({t: data[t][col] for t in self.tick}).reindex(self.days)
        self.o, self.c = grid("open"), grid("close")
        sc = self.spy["close"]
        self.spy_up = sc > sc.rolling(200).mean()
        self.rel = self.c.pct_change(126, fill_method=None).sub(sc.pct_change(126), axis=0) > 0
        mom = pd.DataFrame({t: self.x[t]["mom12_1"] for t in self.tick}).reindex(self.days)
        self.above200 = pd.DataFrame({t: self.x[t].price > self.x[t].sma200 for t in self.tick}).reindex(self.days).eq(True)
        self.mom = mom
        self._fwd = {}

    def fwd(self, h):
        """Return from the next day's open to the close h trading days in, by signal day. (stocks, SPY)"""
        if h not in self._fwd:
            self._fwd[h] = (self.c.shift(-h) / self.o.shift(-1) - 1,
                            self.spy["close"].shift(-h) / self.spy["open"].shift(-1) - 1)
        return self._fwd[h]

    def signals(self, fn, tickers, blackout=True):
        out = {}
        for t in tickers:
            x = self.x[t]
            out[t] = fn(x, self.ed[t]) & bt.filters_ok(t, x, self.bm[t] if blackout else None)
        return pd.DataFrame(out).reindex(self.days).eq(True)


def pick_trades(m, sig, h, lo, hi):
    """Same trade rules as bt.py: one position per stock, 5-day cooldown, entry and exit inside [lo, hi)."""
    stock, spy = m.fwd(h)
    tick = list(sig.columns)
    lst = stock[tick].mean(axis=1)
    days, rows = m.days, []
    last_i = days.searchsorted(hi) - 1 - h          # exit day must be before hi
    for t in tick:
        s, f, busy, last = sig[t].to_numpy(), stock[t].to_numpy(), -1, None
        for i in np.flatnonzero(s):
            if days[i] < lo or i > last_i or i <= busy or not np.isfinite(f[i]):
                continue
            if last is not None and (days[i] - last).days < bt.COOLDOWN_DAYS:
                continue
            net = (1 + f[i]) * (1 - COST) / (1 + COST) - 1
            rows.append((days[i], t, net, spy.iat[i], lst.iat[i]))
            busy, last = i + h, days[i]
    return pd.DataFrame(rows, columns=["day", "ticker", "ret", "spy", "list"])


def t_month(v, days):
    g = pd.Series(np.asarray(v), index=pd.DatetimeIndex(days)).groupby(lambda d: (d.year, d.month)).mean()
    sd = g.std(ddof=1)
    return float(g.mean() / (sd / math.sqrt(len(g)))) if len(g) > 2 and sd > 0 else float("nan")


def summary(tr):
    if len(tr) == 0:
        return None
    a, b = tr.ret - tr.spy, tr.ret - tr["list"]
    return {"n": len(tr), "win": (tr.ret > 0).mean(), "beat": (a > 0).mean(), "ret": tr.ret.mean(), "spy": tr.spy.mean(),
            "vs_spy": a.mean(), "t_spy": t_month(a, tr.day), "vs_list": b.mean(), "t_list": t_month(b, tr.day),
            "months": tr.day.dt.to_period("M").nunique()}


def line(name, s):
    if not s:
        return f"{name:<34} no trades"
    p = lambda v: f"{v * 100:+.2f}%"
    return (f"{name:<34}{s['n']:>5}{s['months']:>5}{s['win'] * 100:>6.1f}%{s['beat'] * 100:>6.1f}%{p(s['ret']):>8}{p(s['spy']):>8}"
            f"{p(s['vs_spy']):>8}{s['t_spy']:>6.2f}{p(s['vs_list']):>9}{s['t_list']:>6.2f}")


HEAD = (f"{'':<34}{'n':>5}{'mths':>5}{'win':>7}{'>SPY':>7}{'avg':>8}{'SPY':>8}{'vsSPY':>8}{'t':>6}{'vsList':>9}{'t':>6}")


def portfolio(m, sig, h, lo, hi, slots=10):
    """$1 run as a real account: up to `slots` positions of 1/slots each, idle money earns nothing."""
    tr = pick_trades(m, sig, h, lo, hi)
    days = m.days[(m.days >= lo) & (m.days < hi)]
    if len(tr) == 0:
        return None
    pos_of = {d: i for i, d in enumerate(m.days)}
    ret = pd.Series(0.0, index=m.days)
    open_until, used, c, o = [], 0, m.c.ffill(), m.o
    for r in tr.sort_values(["day", "ticker"]).itertuples():
        i = pos_of[r.day]
        open_until = [e for e in open_until if e > i]
        if len(open_until) >= slots:
            continue
        open_until.append(i + h)
        used += 1
        px = c[r.ticker].iloc[i + 1:i + h + 1].to_numpy()
        prev = np.r_[o[r.ticker].iat[i + 1], px[:-1]]
        day_ret = px / prev - 1
        day_ret[0] -= COST
        day_ret[-1] -= COST
        ret.iloc[i + 1:i + h + 1] += day_ret / slots
    return account(ret.loc[days]) | {"taken": used, "invested": float((ret.loc[days] != 0).mean())}


def account(daily):
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 252
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1, "sharpe": daily.mean() / daily.std() * math.sqrt(252),
            "dd": (eq / eq.cummax() - 1).min()}


def rs_family(m, tickers, q):
    rank = m.mom[tickers].rank(axis=1, pct=True)
    ok = pd.DataFrame({t: bt.filters_ok(t, m.x[t], m.bm[t]) for t in tickers}).reindex(m.days).eq(True)
    return (rank > 1 - q) & m.above200[tickers] & ok


def build(m):
    """name -> (family, hold, signals). Only signals; no returns are touched here."""
    out = {}
    for s, h in LIVE.items():
        tick = [t for t in bt.STRATEGIES[s]["stocks"] if t in m.x]
        base = m.signals(lambda x, ed, s=s: bt.raw_signal(s, x), tick)
        nm = bt.STRATEGIES[s]["name"]
        up = pd.DataFrame({t: m.spy_up for t in tick})
        out[f"{nm} (live)"] = (f"live{s}", h, base)
        out[f"{nm} +a market up"] = (f"{nm} a", h, base & up)
        out[f"{nm} +b beating SPY"] = (f"{nm} b", h, base & m.rel[tick])
        out[f"{nm} +c both"] = (f"{nm} c", h, base & up & m.rel[tick])
    uni = [t for t in rs.universe() if t in m.x]
    for fam, (rule, vs) in rs.FAMILIES.items():
        if fam[:2] in ("R1", "R2", "B1", "L1", "E1"):
            for v, fn in vs.items():
                out[f"{v} {fam[3:]}"] = (fam, int(rule[4:]), m.signals(fn, uni, blackout=fam != rs.PEAD_FAMILY))
    for v, q in (("RSa", .05), ("RSb", .10), ("RSc", .20)):
        out[f"{v} top {int(q * 100)}% momentum"] = ("RS momentum leaders", 20, rs_family(m, uni, q))
    return out


def qualify(cands, train):
    fams = {}
    for name, (fam, h, sig) in cands.items():
        if not fam.startswith("live"):
            fams.setdefault(fam, []).append(name)
    picks = []
    for fam, names in fams.items():
        ok = [n for n in names if train[n][0]]
        if not ok:
            continue
        best = max(ok, key=lambda n: train[n][0]["t_spy"] if train[n][0]["t_spy"] == train[n][0]["t_spy"] else -99)
        s, h1, h2 = train[best]
        good = (s["t_spy"] >= 2 and s["n"] >= 60 and h1 and h2 and h1["vs_spy"] > 0 and h2["vs_spy"] > 0
                and s["vs_list"] > 0 and s["t_list"] >= 1 and all(train[n][0] and train[n][0]["vs_spy"] > 0 for n in names))
        print(f"  {fam:<28} best: {best:<36} t={s['t_spy']:.2f}  {'QUALIFIES' if good else 'out'}")
        if good:
            picks.append((s["t_spy"], best))
    return [n for _, n in sorted(picks, reverse=True)[:3]]


def study(m, end):
    cands = build(m)
    print("\nPART 1. THE LIVE STRATEGIES vs SPY, same days, after costs\n" + HEAD)
    for name, (fam, h, sig) in cands.items():
        if fam.startswith("live"):
            for lab, lo, hi in (("10 years", LO, end), ("  Nov 2016 - Nov 2021", LO, pd.Timestamp("2021-11-26")),
                                ("  Nov 2021 - now", pd.Timestamp("2021-11-26"), end)):
                print(line(f"{name[:-7]} {h}d" if lab == "10 years" else lab, summary(pick_trades(m, sig, h, lo, hi))))
    print("\nAs a real account (10 slots, idle money in cash)   per year   Sharpe   worst drop   trades taken")
    span = m.days[(m.days >= LO) & (m.days < end)]
    spy = account(m.spy["close"].pct_change().loc[span])
    print(f"  {'SPY, bought and held':<46}{spy['cagr'] * 100:>8.1f}%{spy['sharpe']:>9.2f}{spy['dd'] * 100:>11.1f}%")
    for name, (fam, h, sig) in cands.items():
        if fam.startswith("live"):
            a = portfolio(m, sig, h, LO, end)
            print(f"  {name[:-7]:<46}{a['cagr'] * 100:>8.1f}%{a['sharpe']:>9.2f}{a['dd'] * 100:>11.1f}%{a['taken']:>13}")
    print(f"\nPART 2. IMPROVEMENTS, training only {LO.date()} - {SPLIT.date()}\n" + HEAD)
    train = {}
    for name, (fam, h, sig) in cands.items():
        tr = pick_trades(m, sig, h, LO, SPLIT)
        train[name] = (summary(tr), summary(tr[tr.day < MID]), summary(tr[tr.day >= MID]))
        print(line(name, train[name][0]), flush=True)
    print("\nWHO QUALIFIES")
    picks = qualify(cands, train)
    if not picks:
        print("\nNothing qualified, so the holdout stays closed.")
    else:
        print(f"\nHOLDOUT, one look: {SPLIT.date()} - {end.date()}\n" + HEAD)
    for name in picks:
        fam, h, sig = cands[name]
        s = summary(pick_trades(m, sig, h, SPLIT, end))
        ok = s and s["vs_spy"] > 0 and s["t_spy"] >= 1.65 and s["vs_list"] > 0 and s["n"] >= 30
        print(line(name, s) + f"   {'PASS' if ok else 'FAIL'}")
    return cands, train, picks


FORWARD_START = pd.Timestamp("2026-12-31")


def forward(m, end):
    cands = build(m)
    print(f"\nFORWARD TEST: signals from {FORWARD_START.date()}, finished by {end.date()}\n" + HEAD)
    for name, (fam, h, sig) in cands.items():
        if fam.startswith("live") or name.startswith("RSa"):
            s = summary(pick_trades(m, sig, h, FORWARD_START, end + pd.Timedelta(days=1)))
            ok = s and s["vs_spy"] > 0 and s["t_spy"] >= 1.65 and s["vs_list"] > 0 and s["n"] >= 30
            print(line(name, s) + ("   meets the bar" if ok else "   not there"))


def selftest():
    spy = bt.synthetic(100, drift=0.0004)
    names = sorted({t for s in LIVE for t in bt.STRATEGIES[s]["stocks"]} | set(rs.universe()))[:40]
    data = {t: bt.synthetic(k) for k, t in enumerate(names)}
    data["SPY"] = spy
    m = Market(data, {names[0]: list(spy.index[::63].date)})
    # 1) returns: bought at the next open, sold h closes later, same as bt.simulate_exit
    t = names[1]
    f, fs = m.fwd(20)
    a = bt.arrays(data[t], bt.indicators(data[t]))
    net, _, out = bt.simulate_exit(a, 700, "hold20", COST)
    assert abs((1 + f[t].iat[700]) * (1 - COST) / (1 + COST) - 1 - net) < 1e-9 and out == 720
    assert abs(fs.iat[700] - (spy.close.iat[720] / spy.open.iat[701] - 1)) < 1e-12
    # 2) no look-ahead: signals on cut data equal signals on full data
    cut = Market({k: v.iloc[:1800] for k, v in data.items()}, {names[0]: list(spy.index[:1800:63].date)})
    full_c, cut_c = build(m), build(cut)
    for n in full_c:
        assert full_c[n][2].iloc[:1790].equals(cut_c[n][2].iloc[:1790]), f"look-ahead in {n}"
    # 3) no trade leaves the window, and trades match bt.run_ticker for a live strategy
    hi = spy.index[1800]
    sig = full_c["Earnings Recovery (live)"][2]
    tr = pick_trades(m, sig, 20, spy.index[400], hi)
    assert len(tr) and all(m.days.get_loc(d) + 20 < 1800 for d in tr.day)
    t = tr.ticker.iloc[0]
    same = bt.run_ticker(t, data[t], bt.arrays(data[t], bt.indicators(data[t])), sig[t], 400, "hold20", COST)
    mine = tr[tr.ticker == t]
    assert [x["date"] for x in same][:len(mine)] == list(mine.day) and np.allclose([x["ret"] for x in same][:len(mine)], mine.ret)
    # 4) random signals on random prices show no excess over the list
    rng = np.random.default_rng(1)
    rnd = pd.DataFrame(rng.random((len(m.days), len(m.tick))) < 0.02, index=m.days, columns=m.tick)
    s = summary(pick_trades(m, rnd, 20, spy.index[300], spy.index[-1]))
    print("random signals:", {k: round(float(v), 4) for k, v in s.items()})
    assert abs(s["vs_list"]) < 0.01
    print("SELFTEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--forward", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.run or args.forward):
        return ap.print_help()
    bt.set_end(args.end or ("today" if args.forward else bt.END.isoformat()))
    want = sorted({t for s in LIVE for t in bt.STRATEGIES[s]["stocks"]} | set(rs.universe()) | {"SPY"})
    data, missing = bt.download(want)
    print(f"SPY TEST to {bt.END}. {len(data)} tickers, missing {len(missing)}: {', '.join(missing)}", flush=True)
    earn = bt.earnings_dates(list(data))
    print(f"Earnings dates for {len(earn)} stocks", flush=True)
    (forward if args.forward else study)(Market(data, earn), pd.Timestamp(bt.END))
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
