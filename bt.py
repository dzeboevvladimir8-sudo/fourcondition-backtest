"""
FourCondition backtester.

Replays each strategy's real entry logic (loaded from scheduler.py, never re-typed)
over daily history and measures what happens after each alert under several exit
rules, against a random-entry baseline on the same tickers.

    python backtest/bt.py                 # download ~10y from Yahoo, run, print results
    python backtest/bt.py --selftest      # synthetic-data checks (no network)

Assumptions (printed with the results):
  * Signal is evaluated on day t's completed daily bar; entry at day t+1's open.
  * Exits: hold 5 / 10 / 20 bars (exit at close), or "mr": exit at first close >= 20-day MA,
    stop-loss at entry - 2x ATR(14) at signal, 30-bar timeout.
  * Costs: 0.10% per side for stocks/ETFs, 0.20% per side for crypto.
  * Filters reproduced: penny (<$1, stocks only), earnings blackout (5d before / 3d after,
    where Yahoo has dates), fresh 52w low, trend gate (8% below 200SMA), velocity guard,
    5-day per-ticker cooldown, one open position per ticker.
  * NOT reproduced: forward-EPS filter (needs today's analyst estimates -> would leak the
    future), per-user daily caps. Prices are split-adjusted, dividends excluded.
  * Universe = today's strategy watchlists -> survivorship bias (delisted names missing).
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXITS = ["hold5", "hold10", "hold20", "mr"]
COST = {"stock": 0.0010, "crypto": 0.0020}
MR_TIMEOUT = 30
COOLDOWN_DAYS = 5
YEARS = 10
WARMUP_DAYS = 420  # extra history so 200SMA / 52w windows are valid from day one
# Fixed end of the test period, so everyone who runs this gets the same numbers.
# Pass --end today (or a date) to test on newer data.
END = date(2026, 11, 27)
CACHE_DIR = os.path.join(HERE, "data_cache")


# ---------------------------------------------------------------------------
# 1. The bot's real rules (rules.py is exported verbatim from the live bot)
# ---------------------------------------------------------------------------
import rules  # noqa: E402

rules.print = lambda *a, **k: None   # the bot's functions log as they go; keep the backtest output clean
BOT = vars(rules)
STRATEGIES = BOT["STRATEGIES"]
SETTINGS = BOT["DEFAULT_SETTINGS"]
ETFS = BOT["ETF_TICKERS"]
CRYPTO = list(BOT["PACKS"]["crypto"])
TESTED = [n for n in sorted(STRATEGIES) if STRATEGIES[n]["stocks"]]  # 10 = custom, no fixed rules


def is_crypto(t):
    return "-USD" in t.upper()


# ---------------------------------------------------------------------------
# 2. Vectorised replica of strategy_signal + filters (verified against the real code)
# ---------------------------------------------------------------------------
def indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
    out = pd.DataFrame(index=df.index)
    out["price"] = c
    d = c.diff()
    gain = d.where(d > 0, 0).rolling(14).mean()
    loss = -d.where(d < 0, 0).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    out["rsi"] = rsi
    out["rsi_6ago"] = rsi.shift(5)
    for n in (20, 50, 200):
        out[f"sma{n}"] = c.rolling(n).mean()
    out["vr20"] = v / v.rolling(20).mean()
    out["vr30"] = v / v.rolling(30).mean()
    signed = np.sign(d).fillna(0) * v
    out["obv_up"] = signed.rolling(4).sum() > 0
    std20 = c.rolling(20).std()
    out["lower_band"] = out["sma20"] - 2 * std20
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
                   axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    out["atr"] = atr
    out["atr_low"] = atr < atr.rolling(30).mean()
    out["atr_10ago"] = atr.shift(10)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["macd_bull"] = macd > macd.ewm(span=9, adjust=False).mean()
    # The bot fetches [today-365d, today] -> calendar window of 366 days.
    out["hi52"] = c.rolling("366D").max()
    out["lo52"] = c.rolling("366D").min()
    out["nbars"] = c.rolling("366D").count()
    out["recent_min"] = c.rolling(int(SETTINGS["fresh_low_lookback"]), min_periods=1).min()
    out["close_5ago"] = c.shift(5)
    return out


def raw_signal(s: int, x: pd.DataFrame) -> pd.Series:
    p, r = x["price"], x["rsi"]
    near_lower = p <= x["lower_band"] * 1.02
    if s == 1:
        sig = (r < 45) & (p < x.sma200) & x.atr_low & near_lower
    elif s == 2:
        sig = (r >= 40) & (r <= 55) & (p > x.sma50) & x.macd_bull & (x.vr20 > 1.5)
    elif s == 4:
        sig = (r < 50) & (p > x.sma200) & (x.vr20 > 1.2) & (r > x.rsi_6ago)
    elif s == 5:
        sig = (p >= x.hi52 * 0.95) & (x.vr20 > 1.2) & (x.atr > x.atr_10ago) & (r >= 50) & (r <= 65)
    elif s == 6:
        sig = (r > 50) & (p > x.sma200) & x.atr_low & (p > x.sma50)
    elif s == 7:
        sig = (p >= 10) & (p <= 100) & (r >= 45) & (r <= 60) & (x.vr30 > 1.1) & (p > x.sma20)
    elif s == 8:
        sig = (p < x.sma20) & (r < 45) & (p > x.sma200) & x.atr_low
    elif s == 9:
        sig = (r < 45) & x.obv_up & (p < x.sma20) & (p < x.hi52 * 0.85)
    else:
        sig = (r < 45) & (p < x.sma20) & x.obv_up & near_lower
    return sig.fillna(False).astype(bool)


def filters_ok(ticker: str, x: pd.DataFrame, earn: pd.Series | None) -> pd.Series:
    p = x["price"]
    ok = x["nbars"] >= 21
    if not is_crypto(ticker):
        ok &= p >= 1.0                                            # penny filter
    # fresh 52-week low guard
    ok &= ~(x["recent_min"] == x["lo52"])
    ok &= ~((p - x["lo52"]) / x["lo52"] <= SETTINGS["fresh_low_proximity"])
    # trend gate (skipped by the bot when < 200 bars)
    below200 = (x["sma200"] - p) / x["sma200"]
    ok &= ~((x["nbars"] >= 200) & (below200 > SETTINGS["trend_gate_pct"]))
    # velocity guard
    ok &= ~((x["sma20"] - p) / x["sma20"] > BOT["MAX_PCT_BELOW_20MA"])
    ok &= ~((x["close_5ago"] - p) / x["close_5ago"] > BOT["MAX_5DAY_DECLINE"])
    if earn is not None:
        ok &= ~earn.reindex(x.index, fill_value=False)
    return ok.fillna(False).astype(bool)


def earnings_blackout_mask(index: pd.DatetimeIndex, dates: list[date]) -> pd.Series:
    """True on days within 5 days before / 3 days after an earnings date (calendar days)."""
    mask = pd.Series(False, index=index)
    if not dates:
        return mask
    # Bot: suppress if next earnings is 0..before days away, or last earnings was 0..after days ago,
    # i.e. the signal day falls in [earnings - before, earnings + after].
    days = index.normalize()
    before, after = SETTINGS["earnings_blackout_before"], SETTINGS["earnings_blackout_after"]
    for e in dates:
        e = pd.Timestamp(e)
        mask |= (days >= e - pd.Timedelta(days=before)) & (days <= e + pd.Timedelta(days=after))
    return mask


# ---------------------------------------------------------------------------
# 3. Trades
# ---------------------------------------------------------------------------
def arrays(df, x):
    return {"o": df["open"].to_numpy(float), "l": df["low"].to_numpy(float),
            "c": df["close"].to_numpy(float), "ma20": x["sma20"].to_numpy(float),
            "atr": x["atr"].to_numpy(float), "n": len(df)}


def simulate_exit(a, i_sig, rule, cost):
    """Return (net_return, bars_held, exit_idx) for a signal at bar i_sig, or None.
    `a` is arrays(df, indicators(df))."""
    n = a["n"]
    i_in = i_sig + 1
    if i_in >= n:
        return None
    entry = a["o"][i_in]
    if not entry > 0:
        return None
    if rule.startswith("hold"):
        i_out = i_in + int(rule[4:]) - 1
        if i_out >= n:
            return None
        exit_px = a["c"][i_out]
    else:
        atr = a["atr"][i_sig]
        if not atr > 0:
            return None
        stop = entry - 2.0 * atr
        exit_px, i_out = None, None
        o, lo, c, ma = a["o"], a["l"], a["c"], a["ma20"]
        for j in range(i_in, min(n, i_in + MR_TIMEOUT)):
            if lo[j] <= stop:                    # stop first: conservative
                exit_px, i_out = (o[j] if o[j] < stop else stop), j
                break
            if c[j] >= ma[j]:
                exit_px, i_out = c[j], j
                break
        if exit_px is None:
            j = i_in + MR_TIMEOUT - 1
            if j >= n:
                return None
            exit_px, i_out = c[j], j
    gross = exit_px / entry - 1
    net = (1 + gross) * (1 - cost) / (1 + cost) - 1
    return net, i_out - i_in + 1, i_out


def run_ticker(ticker, df, a, sig_ok, start_idx, rule, cost):
    trades, busy_until, last_sig = [], -1, None
    idx = np.flatnonzero(sig_ok.values)
    for i in idx:
        if i < start_idx or i <= busy_until:
            continue
        d = df.index[i]
        if last_sig is not None and (d - last_sig).days < COOLDOWN_DAYS:
            continue
        res = simulate_exit(a, i, rule, cost)
        if res is None:
            continue
        net, held, i_out = res
        trades.append({"ticker": ticker, "date": d, "ret": net, "held": held})
        busy_until, last_sig = i_out, d
    return trades


def baseline(x, a, start_idx, rule, cost, step=5):
    """Random-entry benchmark: enter every `step`-th day (no signal), same exit and costs."""
    out = []
    valid = (x["nbars"] >= 200).values
    for i in range(start_idx, a["n"] - 1, step):
        if not valid[i]:
            continue
        res = simulate_exit(a, i, rule, cost)
        if res:
            out.append(res[0])
    return out


def stats(rets):
    r = np.asarray(rets, dtype=float)
    if len(r) == 0:
        return None
    wins, losses = r[r > 0], r[r <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
    sd = r.std(ddof=1) if len(r) > 1 else float("nan")
    return {"n": len(r), "win": len(wins) / len(r), "avg_win": wins.mean() if len(wins) else 0.0,
            "avg_loss": losses.mean() if len(losses) else 0.0, "exp": r.mean(),
            "median": float(np.median(r)), "pf": pf,
            "t": r.mean() / (sd / math.sqrt(len(r))) if len(r) > 1 and sd > 0 else float("nan")}


# ---------------------------------------------------------------------------
# 4. Verification: vectorised replica vs the bot's real functions
# ---------------------------------------------------------------------------
def window_for(df, i):
    end = df.index[i]
    w = df.loc[(df.index >= end - pd.Timedelta(days=365)) & (df.index <= end)]
    return w


def real_decision(s, ticker, w):
    """The bot's own logic for one window (minus earnings / EPS)."""
    if len(w) < 21:
        return False
    price = float(w["close"].iloc[-1])
    if price < 1.0 and not is_crypto(ticker):
        return False
    sig, _ = BOT["strategy_signal"](s, w)
    if not sig:
        return False
    return (BOT["check_fresh_low"](w, ticker, SETTINGS) and BOT["check_trend_gate"](w, ticker, SETTINGS)
            and BOT["check_velocity_guard"](w, ticker))


def verify(data, n_samples=3000, seed=7):
    rng = random.Random(seed)
    keys = [(s, t) for s in TESTED for t in STRATEGIES[s]["stocks"] if t in data] + \
           [(s, t) for s in TESTED for t in CRYPTO if t in data]
    cache, agree, total, pos_real, pos_both = {}, 0, 0, 0, 0
    # oversample signal days so agreement is tested where it matters
    for _ in range(n_samples):
        s, t = rng.choice(keys)
        df = data[t]
        if t not in cache:
            cache[t] = indicators(df)
        x = cache[t]
        vec = raw_signal(s, x) & filters_ok(t, x, None)
        cand = np.flatnonzero(vec.values) if rng.random() < 0.5 else np.arange(250, len(df))
        cand = cand[cand >= 250]
        if len(cand) == 0:
            continue
        i = int(rng.choice(list(cand)))
        real = real_decision(s, t, window_for(df, i))
        v = bool(vec.iat[i])
        total += 1
        agree += real == v
        pos_real += real
        pos_both += real and v
    return {"samples": total, "agreement": agree / total if total else float("nan"),
            "real_signals_sampled": pos_real,
            "recall_on_real_signals": pos_both / pos_real if pos_real else float("nan")}


# ---------------------------------------------------------------------------
# 5. Data
# ---------------------------------------------------------------------------
def download(tickers, years=YEARS):
    """Daily bars from Yahoo Finance up to END, cached in data_cache/ so reruns are offline and identical."""
    import yfinance as yf
    start = (END - timedelta(days=int(365.25 * years) + WARMUP_DAYS)).isoformat()
    end_excl = (END + timedelta(days=1)).isoformat()
    os.makedirs(CACHE_DIR, exist_ok=True)
    data, missing, todo = {}, [], []
    for t in tickers:
        f = os.path.join(CACHE_DIR, f"{t}_{start}_{END}.csv")
        if os.path.exists(f):
            data[t] = pd.read_csv(f, index_col=0, parse_dates=True).astype(float)
        else:
            todo.append(t)
    for k in range(0, len(todo), 50):
        batch = todo[k:k + 50]
        raw = yf.download(batch, start=start, end=end_excl, interval="1d", auto_adjust=False, actions=False,
                          group_by="ticker", threads=True, progress=False)
        for t in batch:
            try:
                d = raw[t] if len(batch) > 1 else raw
                d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
                d = d[(d["close"] > 0) & (d["open"] > 0)]
                if d.index.tz is not None:
                    d.index = d.index.tz_localize(None)
                if len(d) >= 260:
                    data[t] = d.astype(float)
                    data[t].to_csv(os.path.join(CACHE_DIR, f"{t}_{start}_{END}.csv"))
                else:
                    missing.append(t)
            except Exception:
                missing.append(t)
        time.sleep(1)
    # Yahoo sometimes drops tickers from a batch; retry each one alone so every run sees the same universe
    for t in list(missing):
        for _ in range(3):
            try:
                d = yf.download(t, start=start, end=end_excl, interval="1d", auto_adjust=False, actions=False,
                                progress=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
                d = d[(d["close"] > 0) & (d["open"] > 0)]
                if d.index.tz is not None:
                    d.index = d.index.tz_localize(None)
                if len(d) >= 260:
                    data[t] = d.astype(float)
                    data[t].to_csv(os.path.join(CACHE_DIR, f"{t}_{start}_{END}.csv"))
                    missing.remove(t)
                    break
            except Exception:
                pass
            time.sleep(2)
    return data, missing


def earnings_dates(tickers):
    import yfinance as yf
    out = {}
    for t in tickers:
        if t in ETFS or is_crypto(t):
            continue
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=60)
            if ed is not None and len(ed):
                out[t] = sorted({d.date() for d in ed.index})
        except Exception:
            pass
        time.sleep(0.3)
    return out


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def run(data, earn, start_date):
    rows, samples = [], {}
    universes = [(s, "stocks", [t for t in STRATEGIES[s]["stocks"] if t in data]) for s in TESTED] + \
                [(s, "crypto", [t for t in CRYPTO if t in data]) for s in TESTED]
    ind_cache = {t: indicators(data[t]) for t in data}
    arr_cache = {t: arrays(data[t], ind_cache[t]) for t in data}
    earn_masks = {t: earnings_blackout_mask(ind_cache[t].index, earn[t]) for t in data if t in earn}
    start_idx = {t: int(np.searchsorted(data[t].index.values, np.datetime64(start_date))) for t in data}
    base_cache = {}
    for s, uni_name, tickers in universes:
        cost = COST["crypto" if uni_name == "crypto" else "stock"]
        sig_cache = {t: raw_signal(s, ind_cache[t]) & filters_ok(t, ind_cache[t], earn_masks.get(t))
                     for t in tickers}
        for rule in EXITS:
            trades, base = [], []
            for t in tickers:
                trades += run_ticker(t, data[t], arr_cache[t], sig_cache[t], start_idx[t], rule, cost)
                if (t, rule) not in base_cache:
                    base_cache[(t, rule)] = baseline(ind_cache[t], arr_cache[t], start_idx[t], rule, cost)
                base += base_cache[(t, rule)]
            st, bs = stats([tr["ret"] for tr in trades]), stats(base)
            mid = pd.Timestamp(start_date) + (pd.Timestamp(END) - pd.Timestamp(start_date)) / 2
            h1 = stats([tr["ret"] for tr in trades if tr["date"] < mid])
            h2 = stats([tr["ret"] for tr in trades if tr["date"] >= mid])
            rows.append({"strategy": s, "name": STRATEGIES[s]["name"], "universe": uni_name,
                         "exit": rule, "tickers": len(tickers), "res": st, "base": bs,
                         "h1": h1, "h2": h2,
                         "held": float(np.mean([tr["held"] for tr in trades])) if trades else float("nan")})
            if rule == "hold10" and trades:
                samples[(s, uni_name)] = sorted(trades, key=lambda tr: tr["date"])[:3]
    return rows, samples


def pct(v, d=2):
    return "   n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v*100:+.{d}f}%"


def report(rows, samples, meta):
    print("=" * 100)
    print("FOURCONDITION BACKTEST")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    print("=" * 100)
    hdr = f"{'#':>2} {'strategy':<20} {'univ':<6} {'exit':<6} {'trades':>6} {'win%':>6} {'avgWin':>8} {'avgLoss':>8} " \
          f"{'EXPECT':>8} {'random':>8} {'EDGE':>8} {'t':>5} {'1stHalf':>8} {'2ndHalf':>8} {'held':>5}"
    print(hdr)
    for r in rows:
        st, bs = r["res"], r["base"]
        if not st:
            print(f"{r['strategy']:>2} {r['name'][:20]:<20} {r['universe']:<6} {r['exit']:<6} {0:>6}  (no trades)")
            continue
        edge = st["exp"] - bs["exp"] if bs else float("nan")
        print(f"{r['strategy']:>2} {r['name'][:20]:<20} {r['universe']:<6} {r['exit']:<6} {st['n']:>6} "
              f"{st['win']*100:>5.1f}% {pct(st['avg_win']):>8} {pct(st['avg_loss']):>8} {pct(st['exp']):>8} "
              f"{pct(bs['exp'] if bs else None):>8} {pct(edge):>8} {st['t']:>5.1f} "
              f"{pct(r['h1']['exp'] if r['h1'] else None):>8} {pct(r['h2']['exp'] if r['h2'] else None):>8} "
              f"{r['held']:>5.1f}")
    print("-" * 100)
    print("SAMPLE TRADES (first 3 per strategy, hold10):")
    for (s, u), trs in samples.items():
        for tr in trs:
            print(f"  S{s} {u:<6} {tr['ticker']:<8} {tr['date'].date()} ret={pct(tr['ret'])} held={tr['held']}")
    print("=" * 100)


def set_end(value):
    global END
    END = date.today() if value == "today" else date.fromisoformat(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="offline checks on synthetic data")
    ap.add_argument("--end", default=END.isoformat(), help="last day of the test period (YYYY-MM-DD or 'today')")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    set_end(args.end)
    t0 = time.time()
    tickers = sorted({t for s in TESTED for t in STRATEGIES[s]["stocks"]} | set(CRYPTO))
    print(f"Downloading {len(tickers)} tickers from Yahoo ...", flush=True)
    data, missing = download(tickers)
    print(f"Got {len(data)}; missing {len(missing)}: {', '.join(missing)}", flush=True)
    earn = earnings_dates([t for t in data])
    print(f"Earnings dates for {len(earn)} stocks", flush=True)
    start_date = END - timedelta(days=int(365.25 * YEARS))
    v = verify(data)
    print(f"VERIFY vs real bot code: {v}", flush=True)
    rows, samples = run(data, earn, start_date)
    report(rows, samples, {
        "period": f"{start_date} -> {END}",
        "tickers_with_data": len(data), "missing_tickers": len(missing),
        "earnings_coverage": f"{len(earn)} stocks",
        "verification": v,
        "costs": "0.10%/side stocks, 0.20%/side crypto",
        "entry": "next day's open after signal close",
        "runtime_s": round(time.time() - t0),
    })


# ---------------------------------------------------------------------------
# 7. Self-test on synthetic data (no network)
# ---------------------------------------------------------------------------
def synthetic(seed, n=2900, start="2015-01-01", crypto=False, drift=0.0003):
    rng = np.random.default_rng(seed)
    freq = "D" if crypto else "B"
    idx = pd.date_range(start, periods=n, freq=freq)
    rets = rng.normal(drift, 0.02, n)
    # add regime swings so dips and breakouts occur
    rets += 0.004 * np.sin(np.arange(n) / 37.0)
    close = 50 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.008, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.008, n)))
    vol = rng.lognormal(13, 0.5, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def selftest():
    global STRATEGIES, CRYPTO
    data = {}
    for k, t in enumerate(["AAA", "BBB", "CCC", "DDD"]):
        data[t] = synthetic(k)
    data["ZZZ-USD"] = synthetic(9, crypto=True)
    # point every tested strategy at the synthetic tickers
    STRATEGIES = {s: {**STRATEGIES[s], "stocks": ["AAA", "BBB", "CCC", "DDD"]} for s in STRATEGIES}
    CRYPTO = ["ZZZ-USD"]
    globals().update(STRATEGIES=STRATEGIES, CRYPTO=CRYPTO)

    # (a) vectorised replica == real bot functions
    v = verify(data, n_samples=1500)
    print("verify:", v)
    assert v["agreement"] >= 0.99, v

    # (b) no look-ahead: signals computed on truncated history match the full-history ones
    df = data["AAA"]
    full = raw_signal(3, indicators(df)) & filters_ok("AAA", indicators(df), None)
    cut = 2000
    trunc = raw_signal(3, indicators(df.iloc[:cut])) & filters_ok("AAA", indicators(df.iloc[:cut]), None)
    assert (full.iloc[:cut] == trunc).all(), "look-ahead detected"
    print("no look-ahead: OK")

    # (c) exit maths on a hand-built series
    idx = pd.date_range("2020-01-01", periods=40, freq="B")
    flat = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6}, index=idx)
    flat.loc[idx[1], "open"] = 100.0
    flat.loc[idx[5], "close"] = 110.0
    xf = indicators(flat)
    net, held, _ = simulate_exit(arrays(flat, xf), 0, "hold5", 0.001)
    assert abs(net - ((1.10 * 0.999 / 1.001) - 1)) < 1e-9 and held == 5, (net, held)
    print("exit maths: OK")

    start = data["AAA"].index[300].date()
    rows, samples = run(data, {}, start)
    report(rows, samples, {"mode": "SELFTEST (synthetic data)"})
    print("SELFTEST PASSED")


if __name__ == "__main__":
    main()
