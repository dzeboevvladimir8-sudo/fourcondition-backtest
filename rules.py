"""
FourCondition strategy and filter rules, exported from the live bot.

Generated 2026-12-03 from bot commit 3acdb27 by tools/export_rules.py.
Do not edit by hand: these are the exact functions the bot runs, copied verbatim, so the
backtest tests the real rules rather than a re-typed version of them.
"""
import numpy as np
import pandas as pd


def log_suppressed(*args, **kwargs):
    """The bot logs why a signal was filtered out; the backtest doesn't need those logs."""


STRATEGIES = {
    1: {
        "name": "Conservative Income",
        "description": "Low volatility dividend stocks. Alerts fire when stable, income-generating stocks show mean-reversion dips. Ideal for preserving capital while earning steady returns.",
        "conditions": ["RSI < 45", "Price below 200SMA", "ATR low (stable)", "Near lower Bollinger Band"],
        "stocks": [
            "JNJ", "PG", "KO", "PEP", "MCD", "WMT", "COST", "VZ", "T", "SO",
            "DUK", "NEE", "D", "ED", "XEL", "AEP", "PPL", "FE", "EIX", "WEC",
            "ABT", "MDT", "BMY", "ABBV", "MRK", "CVS", "CI", "HUM", "AFL", "MET",
            "PRU", "CB", "ALL", "TRV", "PGR", "MMM", "HON", "EMR", "ETN", "ITW",
            "GPC", "CLX", "CL", "CHD", "SYY", "HSY", "GIS", "CAG", "CPB",
            "BEN", "IVZ", "TROW", "STT", "BK"
        ]
    },
    2: {
        "name": "Growth Momentum",
        "description": "High-growth stocks showing strong upward momentum. Alerts fire on pullbacks within confirmed uptrends. Best for aggressive growth investors.",
        "conditions": ["RSI 40-55 pullback in uptrend", "Price above 50SMA", "MACD bullish", "Volume surge"],
        "stocks": [
            "NVDA", "TSLA", "META", "AMZN", "GOOGL", "MSFT", "AAPL", "AMD", "CRM", "NOW",
            "SNOW", "PLTR", "SHOP", "UBER", "ABNB", "COIN", "RKLB", "PANW", "CRWD", "ZS",
            "DDOG", "NET", "MDB", "GTLB", "BILL", "HUBS", "TEAM", "WDAY", "VEEV", "DOCU",
            "ZM", "TWLO", "OKTA", "APP", "ESTC", "CFLT", "U", "RBLX", "HOOD", "SOFI",
            "AFRM", "OPEN", "RIVN", "LCID", "NIO", "LI", "XPEV", "BIDU", "JD", "PDD",
            "SE", "GRAB", "MELI", "NU", "STNE"
        ]
    },
    3: {
        "name": "Value Dip Buyer",
        "description": "Our original strategy. Mean-reversion on fundamentally sound stocks. Alerts fire when 4 conditions align: RSI oversold, below 20MA, OBV healthy, near lower Bollinger Band.",
        "conditions": ["RSI < 45", "Price below 20MA", "OBV trending up", "Near lower Bollinger Band"],
        "stocks": [
            "AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMZN", "JPM", "V", "MA", "BAC",
            "GS", "MS", "WFC", "AXP", "BLK", "UNH", "JNJ", "PFE", "ABBV", "LLY",
            "XOM", "CVX", "COP", "SLB", "OXY", "WMT", "COST", "MCD", "NKE", "SBUX",
            "DIS", "CAT", "DE", "LMT", "BA", "HON", "MMM", "GE", "RTX", "NOC",
            "TSLA", "AMD", "INTC", "QCOM", "TXN", "ORCL", "CRM", "NOW", "ADBE", "PLTR",
            "NFLX", "UBER", "ABNB", "SHOP", "PYPL"
        ]
    },
    4: {
        "name": "Sector Rotation",
        "description": "Tracks money flowing between sectors. Alerts fire on lagging sectors showing recovery signals. For investors who like to ride macro trends.",
        "conditions": ["RSI < 50 sector ETF", "Relative strength improving", "Volume confirmation", "Above 200SMA"],
        "stocks": [
            "XLK", "XLF", "XLV", "XLE", "XLI", "XLC", "XLY", "XLP", "XLU", "XLRE",
            "SMH", "SOXX", "IBB", "XBI", "KRE", "KBE", "XOP", "OIH", "XME", "GDX",
            "ARKK", "ARKG", "ARKW", "ARKF", "ARKQ",
            "SPY", "QQQ", "IWM", "DIA", "MDY",
            "EFA", "EEM", "VWO", "FXI", "EWZ",
            "GLD", "SLV", "USO", "UNG", "CORN",
            "TLT", "HYG", "LQD", "MBB", "TIP",
            "VNQ", "IYR", "HST", "EQR", "AVB",
            "JETS", "XHB", "XRT", "ITB", "PEJ"
        ]
    },
    5: {
        "name": "Breakout Hunter",
        "description": "Stocks approaching or breaking 52-week highs with volume confirmation. For momentum traders who want to catch the next big move early.",
        "conditions": ["Near 52w high", "Volume surge > 20%", "ATR expanding", "RSI 50-65"],
        "stocks": [
            "NVDA", "META", "MSFT", "GOOGL", "AMZN", "AAPL", "LLY", "AVGO", "TSM", "ORCL",
            "NOW", "CRM", "PANW", "CRWD", "KLAC", "AMAT", "LRCX", "SNPS", "CDNS", "MRVL",
            "GE", "CAT", "DE", "ETN", "PWR", "URI", "MLM", "VMC", "NUE", "STLD",
            "JPM", "GS", "V", "MA", "AXP", "SPGI", "MCO", "ICE", "CME", "MSCI",
            "UNH", "ELV", "HUM", "CI", "CVS", "ISRG", "EW", "SYK", "BSX", "ZBH",
            "WMT", "COST", "HD", "LOW", "TGT"
        ]
    },
    6: {
        "name": "Defensive Bear",
        "description": "Works in downturns and high volatility. Alerts fire on defensive stocks holding up while the market falls. For cautious investors in uncertain times.",
        "conditions": ["RSI > 50 (relative strength)", "Above 200SMA", "Low ATR", "Sector outperforming SPY"],
        "stocks": [
            "WMT", "COST", "PG", "KO", "PEP", "MCD", "YUM", "DPZ", "CMG", "SBUX",
            "JNJ", "PFE", "ABBV", "MRK", "BMY", "ABT", "MDT", "SYK", "BSX", "ZBH",
            "SO", "DUK", "NEE", "AEP", "XEL", "ED", "WEC", "ES", "FE", "PPL",
            "WBA", "CVS", "CI", "HUM", "UNH", "ELV", "MOH", "CNC", "HCA", "THC",
            "GLD", "SLV", "GDX", "GDXJ", "IAU",
            "TLT", "IEF", "SHY", "BND", "AGG",
            "VZ", "T", "TMUS", "CHTR", "CMCSA",
            "CL", "CLX", "CHD", "HRL", "SJM"
        ]
    },
    7: {
        "name": "Small Cap Momentum",
        "description": "Smaller, faster-moving stocks with strong momentum. Higher risk, higher reward. Alerts fire on small cap stocks showing breakout signals.",
        "conditions": ["Price $10-$100", "RSI 45-60", "Volume above 30-day avg", "Above 20SMA"],
        "stocks": [
            "RKLB", "LUNR", "RDW", "ASTS", "SPCE", "JOBY", "ACHR", "LILM", "EVTL", "WKHS",
            "SOUN", "BBAI", "AIOT", "AITX", "BTAI", "CDXS", "CLOV", "CLPS", "CXAI", "CYCC",
            "ENVX", "EVGO", "FCEL", "GFAI", "GOEV", "HIMS", "IDEX", "IONQ", "LAES", "LAZR",
            "MVIS", "NKLA", "OPAD", "OPEN", "PAYO", "PRST", "QBTS", "QUBT", "RGTI", "RXRX",
            "SEER", "SKIN", "SOFI", "SPIR", "STEM", "SWVL", "TPVG", "TTOO", "TWST", "TYRA",
            "UAVS", "ULCC", "VIEW", "VLDR", "WFRD", "XAIR", "XBIO", "XELA", "ZETA", "ZYXI"
        ]
    },
    8: {
        "name": "Blue Chip Stability",
        "description": "The world's most reliable companies. Alerts fire when blue chips dip to attractive levels within long-term uptrends. For patient, long-term investors.",
        "conditions": ["Price below 20MA", "RSI < 45", "Above 200SMA", "Low ATR (stable)"],
        "stocks": [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B", "V", "JPM",
            "JNJ", "WMT", "PG", "MA", "UNH", "HD", "BAC", "XOM", "ABBV", "PFE",
            "KO", "AVGO", "PEP", "COST", "TMO", "MRK", "CSCO", "ABT", "ACN", "MCD",
            "LIN", "DHR", "WFC", "CRM", "NEE", "TXN", "PM", "RTX", "HON", "LOW",
            "BMY", "SPGI", "AMGN", "GE", "ISRG", "SBUX", "MDLZ", "ADP", "INTU", "BLK",
            "GS", "DE", "CAT", "MMM", "CVX"
        ]
    },
    9: {
        "name": "Earnings Recovery",
        "description": "Stocks that have recently beaten earnings but pulled back on market weakness. Alerts fire on post-earnings dips in fundamentally improving companies.",
        "conditions": ["RSI < 45 post-earnings", "OBV trending up", "Price below 20MA", "Distance from 52w high > 15%"],
        "stocks": [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "AMD", "INTC", "QCOM", "TXN",
            "JPM", "GS", "MS", "BAC", "WFC", "V", "MA", "AXP", "SCHW", "BLK",
            "UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK", "ABT", "BMY", "AMGN", "GILD",
            "XOM", "CVX", "COP", "SLB", "OXY", "PSX", "MPC", "VLO", "HAL", "BKR",
            "WMT", "COST", "MCD", "NKE", "SBUX", "DIS", "NFLX", "UBER", "ABNB", "SHOP",
            "CRM", "NOW", "SNOW", "PLTR", "PANW"
        ]
    },
    10: {
        "name": "Personal Strategy",
        "description": "Built for you by the 10-question /buildstrategy quiz: one of our three core setups, tuned to how often you want alerts, how long you hold, and how much risk you take.",
        "conditions": ["Built from your quiz answers"],
        "stocks": []
    }
}

PACKS = {
    "tech": [
        "AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMZN", "TSLA", "AMD", "ORCL", "CRM",
        "NOW", "PANW", "SHOP", "SNOW", "PLTR", "UBER", "NFLX", "QCOM", "INTC", "TXN",
        "ABNB", "COIN", "RKLB", "SAP", "ADBE"
    ],
    "finance": [
        "JPM", "GS", "MS", "BAC", "WFC", "AXP", "BLK", "SCHW", "V", "MA",
        "PYPL", "COF", "USB", "PNC", "TFC", "BX", "KKR", "ICE", "CME", "SPGI",
        "MCO", "CB", "AFL", "MET", "PRU"
    ],
    "health": [
        "UNH", "JNJ", "PFE", "ABBV", "MDT", "LLY", "MRK", "ABT", "BMY", "AMGN",
        "GILD", "ISRG", "SYK", "BSX", "EW", "VRTX", "REGN", "ZBH", "BAX", "BDX",
        "IQV", "CNC", "HUM", "CVS", "CI"
    ],
    "energy": [
        "XOM", "CVX", "SLB", "OXY", "PSX", "COP", "EOG", "EQT", "HAL", "BKR",
        "MPC", "VLO", "DVN", "FANG", "APA", "CTRA", "TRGP", "WMB", "KMI", "OKE",
        "ET", "EPD", "LNG", "NEE", "DUK"
    ],
    "universal": [
        "AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMZN", "TSLA", "AMD", "ORCL", "CRM",
        "JPM", "GS", "MS", "BAC", "AXP", "BLK", "SCHW", "V", "MA", "PYPL",
        "UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK", "ABT", "BMY", "AMGN", "GILD",
        "XOM", "CVX", "SLB", "OXY", "COP", "EOG", "HAL", "NEE", "DUK", "PSX",
        "WMT", "COST", "MCD", "NKE", "SBUX", "DIS", "CAT", "DE", "LMT", "BA"
    ],
    # Pro+ packs
    "crypto": [
        "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD",
        "ADA-USD", "AVAX-USD", "DOGE-USD", "DOT-USD", "LINK-USD",
        "LTC-USD", "ATOM-USD", "XLM-USD", "SUI-USD", "TON-USD"
    ],
    "london": [
        "BP.L", "SHEL.L", "HSBA.L", "AZN.L", "ULVR.L",
        "GSK.L", "RIO.L", "BATS.L", "DGE.L", "VOD.L",
        "LLOY.L", "BARC.L", "NWG.L", "LGEN.L", "PRU.L"
    ],
    "asia": [
        "0700.HK", "9988.HK", "1299.HK", "0005.HK", "0941.HK",
        "2318.HK", "3690.HK", "9999.HK", "1810.HK", "0388.HK",
        "7203.T", "6758.T", "9984.T", "8306.T", "6861.T"
    ],
    # Elite-only packs
    "currencies": [
        "C:EURUSD", "C:GBPUSD", "C:USDJPY", "C:AUDUSD", "C:USDCAD",
        "C:USDCHF", "C:NZDUSD", "C:EURGBP", "C:EURJPY", "C:GBPJPY",
        "C:USDCNH", "C:USDHKD", "C:USDSGD", "C:USDINR", "C:USDBRL",
        "C:USDMXN", "C:USDKRW", "C:USDTRY", "C:USDZAR", "C:USDSEK",
        "C:USDNOK", "C:USDDKK", "C:USDPLN", "C:EURCAD", "C:EURCHF"
    ],
    "indices": [
        "I:SPX", "I:NDX", "I:DJI", "I:RUT", "I:VIX",
        "I:FTSE", "I:DAX", "I:CAC", "I:AEX", "I:IBEX",
        "I:N225", "I:HSI", "I:CSI300", "I:KOSPI", "I:ASX",
        "I:SENSEX", "I:NIFTY50", "I:BVSP", "I:MXX", "I:MERVAL",
        "I:TA35", "I:MOEX", "I:TASI", "I:XU100", "I:EGX30"
    ]
}

DEFAULT_SETTINGS = {
    "rsi_threshold": 50,
    "bollinger_proximity": 1.02,
    "fresh_low_proximity": 0.08,
    "fresh_low_lookback": 10,
    "min_reward_risk": 1.8,
    "atr_stop_mult": 2.0,
    "congestion_haircut": 0.015,
    "earnings_blackout_before": 5,
    "earnings_blackout_after": 3,
    "trend_gate_pct": 0.08,
    "obv_lookback": 5,
    "base_strategy": 9,     # used by Personal Strategy (10)
    "rsi_adj": 0,           # added to each setup's RSI cut-off (-5 stricter ... +5 looser)
    "vol_mult": 1.0,        # multiplies volume-surge requirements (Growth Momentum)
    "hold_days": 0,         # suggested review horizon; 0 = the setup's own default
    "risk_pct": 1.0,        # % of account a stop-out should cost, for position sizing
    "explain": 0            # 1 = plain-language "why it fired" in alerts
}

ETF_TICKERS = {
    "QQQ", "SPY", "IWM", "DIA", "MDY", "VOO", "VTI", "VEA", "VWO",
    "XLK", "XLF", "XLV", "XLE", "XLI", "XLC", "XLY", "XLP", "XLU", "XLRE",
    "SMH", "SOXX", "IBB", "XBI", "KRE", "KBE", "XOP", "OIH", "XME", "GDX",
    "ARKK", "ARKG", "ARKW", "ARKF", "ARKQ",
    "EFA", "EEM", "VWO", "FXI", "EWZ",
    "GLD", "SLV", "USO", "UNG",
    "TLT", "HYG", "LQD", "MBB", "TIP", "IEF", "SHY", "BND", "AGG",
    "VNQ", "IYR", "JETS", "XHB", "XRT", "ITB",
    "GDXJ", "IAU"
}

MAX_PCT_BELOW_20MA = 0.12

MAX_5DAY_DECLINE = 0.15

ACTIVE_STRATEGIES = (2, 1, 9)

RETIRED_STRATEGY_MAP = {3: 9, 8: 1, 6: 1, 4: 2, 5: 2, 7: 2}

STRATEGY_HOLD_DAYS = {1: 20, 2: 10, 9: 20}


def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_obv(close, volume):
    obv = [0]
    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i-1]:
            obv.append(obv[-1] + volume.iloc[i])
        elif close.iloc[i] < close.iloc[i-1]:
            obv.append(obv[-1] - volume.iloc[i])
        else:
            obv.append(obv[-1])
    return pd.Series(obv, index=close.index)


def calculate_bollinger(prices, period=20):
    ma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = ma + (2 * std)
    lower = ma - (2 * std)
    return upper, ma, lower


def calculate_atr(df, period=14):
    prev_close = df["close"].shift(1)
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def calculate_macd(close):
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return macd_line, macd_line.ewm(span=9, adjust=False).mean()


def strategy_signal(strategy_num, df, rsi_adj=0, vol_mult=1.0):
    """Entry conditions per strategy (see STRATEGIES). Unknown/None/10 fall back to strategy 3
    (callers pass effective_strategy(...), so 10 and retired numbers never reach here in scans).
    rsi_adj shifts the RSI cut-offs of 1/2/9 and vol_mult scales Growth Momentum's volume surge;
    the defaults (0, 1.0) give exactly the backtested rules.
    Returns (signal, ind) where ind holds the values shown in alerts."""
    close, volume = df["close"], df["volume"]
    price = float(close.iloc[-1])
    sma = lambda n: float(close.rolling(window=n).mean().iloc[-1])  # NaN when history is short -> condition False
    def vol_ratio(n):
        avg = float(volume.rolling(window=n).mean().iloc[-1])
        return float(volume.iloc[-1]) / avg if avg > 0 else float("nan")   # forex/indices have no volume
    rsi_s = calculate_rsi(close)
    rsi = float(rsi_s.iloc[-1])
    ma20 = sma(20)
    obv = calculate_obv(close, volume)
    obv_up = float(obv.iloc[-1]) > float(obv.iloc[-5])
    lower_band = float(calculate_bollinger(close)[2].iloc[-1])
    near_lower = price <= lower_band * 1.02
    atr = calculate_atr(df)
    atr_low = float(atr.iloc[-1]) < float(atr.rolling(window=30).mean().iloc[-1])
    high_52w = float(close.max())  # data window is ~1y

    if strategy_num == 1:
        signal = rsi < 45 + rsi_adj and price < sma(200) and atr_low and near_lower
    elif strategy_num == 2:
        macd, sig = calculate_macd(close)
        signal = (40 <= rsi <= 55 + rsi_adj and price > sma(50) and float(macd.iloc[-1]) > float(sig.iloc[-1])
                  and vol_ratio(20) > 1.5 * vol_mult)
    elif strategy_num == 4:
        signal = rsi < 50 and price > sma(200) and vol_ratio(20) > 1.2 and rsi > float(rsi_s.iloc[-6])
    elif strategy_num == 5:
        signal = price >= high_52w * 0.95 and vol_ratio(20) > 1.2 and float(atr.iloc[-1]) > float(atr.iloc[-11]) and 50 <= rsi <= 65
    elif strategy_num == 6:
        signal = rsi > 50 and price > sma(200) and atr_low and price > sma(50)
    elif strategy_num == 7:
        signal = 10 <= price <= 100 and 45 <= rsi <= 60 and vol_ratio(30) > 1.1 and price > ma20
    elif strategy_num == 8:
        signal = price < ma20 and rsi < 45 and price > sma(200) and atr_low
    elif strategy_num == 9:
        signal = rsi < 45 + rsi_adj and obv_up and price < ma20 and price < high_52w * 0.85
    else:  # 3 Value Dip Buyer, also default and 10 Advanced Custom
        signal = rsi < 45 and price < ma20 and obv_up and near_lower
    return signal, {"price": price, "ma20": ma20, "rsi": rsi, "obv_up": obv_up,
                    "near_lower_band": near_lower, "lower_band": lower_band,
                    "atr": float(atr.iloc[-1]), "high_52w": high_52w,
                    "sma50": sma(50), "sma200": sma(200), "vol_ratio": vol_ratio(20)}


def check_fresh_low(df, ticker, settings):
    close = df["close"]
    price = float(close.iloc[-1])
    low_52w = float(close.min())
    recent = close.iloc[-int(settings["fresh_low_lookback"]):]
    if float(recent.min()) == low_52w:
        log_suppressed(ticker, f"New 52-week low in last {settings['fresh_low_lookback']} sessions")
        return False
    proximity = (price - low_52w) / low_52w
    if proximity <= settings["fresh_low_proximity"]:
        log_suppressed(ticker, f"Within {proximity*100:.1f}% of 52-week low")
        return False
    return True


def check_trend_gate(df, ticker, settings):
    close = df["close"]
    price = float(close.iloc[-1])
    if len(close) < 200:
        print(f"{ticker}: not enough data for 200-day SMA, skipping trend gate")
        return True
    sma200 = float(close.rolling(window=200).mean().iloc[-1])
    pct_below = (sma200 - price) / sma200
    if pct_below > settings["trend_gate_pct"]:
        log_suppressed(ticker, f"{pct_below*100:.1f}% below 200-day SMA — trend gate")
        return False
    return True


def check_velocity_guard(df, ticker):
    """
    Suppress freefalling stocks that appear cheap on headroom math but are in rapid decline.

    Two independent checks (either alone is sufficient to suppress):
      1. Price is more than MAX_PCT_BELOW_20MA (12%) below its 20-day MA.
         The 20MA is the short-term anchor for mean-reversion signals; being far
         below it means the reversion target has moved away and the stock may
         be in freefall rather than a healthy pullback.
         Example: AMD at $421 vs 20MA $536 = 21.4% below → suppressed.

      2. The 5-session price decline exceeds MAX_5DAY_DECLINE (15%).
         A stock dropping >15% in a week is in an event-driven collapse, not a
         mean-reversion setup. The headroom calculation shows reward but the risk
         of a continued gap-down overwhelms it.

    This filter runs BEFORE the headroom/R:R check so we never compute reward on
    a falling knife.
    """
    close = df["close"]
    if len(close) < 21:
        return True  # Not enough data — don't suppress
    price = float(close.iloc[-1])
    ma20 = float(close.rolling(window=20).mean().iloc[-1])

    # Check 1: price vs 20MA distance
    if ma20 > 0:
        pct_below_20ma = (ma20 - price) / ma20
        if pct_below_20ma > MAX_PCT_BELOW_20MA:
            log_suppressed(ticker,
                f"VELOCITY_GUARD: {pct_below_20ma*100:.1f}% below 20MA "
                f"(price={price:.2f}, MA20={ma20:.2f}, max={MAX_PCT_BELOW_20MA*100:.0f}%)")
            return False

    # Check 2: 5-session decline
    if len(close) >= 6:
        price_5d_ago = float(close.iloc[-6])
        if price_5d_ago > 0:
            decline_5d = (price_5d_ago - price) / price_5d_ago
            if decline_5d > MAX_5DAY_DECLINE:
                log_suppressed(ticker,
                    f"VELOCITY_GUARD: {decline_5d*100:.1f}% 5-session decline "
                    f"(from {price_5d_ago:.2f} to {price:.2f}, max={MAX_5DAY_DECLINE*100:.0f}%)")
                return False

    return True
