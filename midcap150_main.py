"""
Nifty Midcap 150 Systematic Capital-Preservation Momentum Rotation Engine
=========================================================================
Strategy ID : MIDCAP150_R2_ROT10_BUF25_CASH30 (Validated Low-Turnover CNC Model)
Universe    : Nifty Midcap 150 (nifty_midsmallcap400_midcap_companies.csv, NSE_Symbol)
Isolation   : Completely independent from the frozen Phase 2 `midsmall400-paper-sim` repo.
              Outputs to `midcap150_signals.json` and `midcap150_signal_history.csv`.

Key Features:
  1. Validated 3-Factor Structural Leadership Score (`Score_Leader`, 0-100):
     Equal-weight cross-sectional percentile rank of Pos_52W, Mom_6M_Skip1M, RiskAdj_Mom120.
  2. Configurable Gemini News Catalyst Weightage + Hard Risk Veto:
     - Hard Veto: News_Score <= -25.0 -> VETOED (blocks fraud/regulatory/earnings blowups).
     - Bounded Blend (default NEWS_WEIGHT = 0.15 => 85% Quant + 15% News):
       News_Score (+25 / +10 / 0) maps to News_Component (100 / 70 / 50), avoiding
       100.0 cap-clipping ties while keeping quant leadership dominant.
     - Both raw `Score_Leader`, `News_Score`, and `Final_Score` are archived for lift audits.
  3. Capital Allocation Engine (`--alloc-mode inv_atr` default, or `equal`):
     - Backtest-verified Inverse-ATR14% (Risk-Parity) weighting capped to [4%, 20%] per slot.
     - Improved R2 Sharpe (0.72 vs 0.70), PF (1.63 vs 1.56), Day-0 MaxDD (-15.01% vs -16.83%),
       and 5-Start Worst MaxDD (-19.7% vs -22.4%) while preserving net return (+44.65% vs +43.92%).
  4. Capital-Preservation Portfolio Rules:
     - 10 CNC slots, 21-trading-day monthly rebalance, Top-25 keep-rank buffer, -10% EOD SL.
     - Regime Cash Protection: <30% >50SMA = CASH_PROTECT; 30-45% = HOLD_ONLY; >=45% = RISK_ON.

Usage:
    python midcap150_main.py
    python midcap150_main.py --offline-ohlcv midcap150_ohlcv.csv --alloc-mode inv_atr --news-weight 0.15
"""

import argparse
import json
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    import requests
    import feedparser
except ImportError:
    requests = None
    feedparser = None

try:
    from google import genai
except ImportError:
    genai = None

IST = ZoneInfo("Asia/Kolkata")

# ==============================================================================
# 1. LOCKED STRATEGY CONFIGURATION (MIDCAP150_R2_ROT10_BUF25_CASH30)
# ==============================================================================
STRATEGY_VERSION = "MIDCAP150_R2_ROT10_BUF25_CASH30"

UNIVERSE_CSV = "nifty_midsmallcap400_midcap_companies.csv"
UNIVERSE_SYMBOL_COL = "NSE_Symbol"
MIN_UNIVERSE_CONSTITUENTS = 120

# Liquidity & Structural Trend Hygiene Gates
MIN_PRICE = 30.0
MIN_TURNOVER_CR = 12.0
MIN_POS_52W = 50.0
MIN_DIST_SMA200 = 0.0

# Portfolio & Capital-Preservation Parameters
DEFAULT_CAPITAL_INR = float((os.environ.get("SWING_CAPITAL") or "100000").strip() or "100000")
N_SLOTS = 10
KEEP_RANK_BUFFER = 25
REBALANCE_TRADING_DAYS = 21
EOD_STOP_LOSS_PCT = 0.100          # -10.0% EOD Close stop-loss (executes next Open)
REGIME_ENTRY_SMA50_PCT = 45.0      # New entries allowed when >= 45.0% of liquid Midcap 150 > 50-SMA
REGIME_CASH_EXIT_SMA50_PCT = 30.0  # Full cash protection exit when < 30.0% > 50-SMA

# Capital Allocation Settings (Backtest-verified: inv_atr reduces MaxDD without hurting net return)
DEFAULT_ALLOCATION_MODE = "inv_atr"  # Options: "inv_atr" (Risk-Parity) or "equal"
MIN_SLOT_WEIGHT = 0.04               # 4.0% floor per active slot
MAX_SLOT_WEIGHT = 0.20               # 20.0% hard cap per single stock

# News Catalyst Weightage (85% Quant Leadership + 15% News Catalyst; -50.0 always hard-vetoes)
DEFAULT_NEWS_WEIGHT = 0.15
NEWS_VETO_THRESHOLD = -25.0
TOP_N_NEWS_CHECK = 25                # Score Top-25 buffer candidates so news can lift/veto across the buffer

# Isolated Output Artifacts (never overwrites frozen Phase 2 midsmall400-paper-sim files)
SIGNALS_OUT_FILE = "midcap150_signals.json"
HISTORY_OUT_FILE = "midcap150_signal_history.csv"

# Gemini API Settings
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-4-hydrogen"]
RSS_TIMEOUT_SEC = 10
RSS_MAX_WORKERS = 6

BRAND_ALIASES = {
    "ZOMATO": "Zomato OR Eternal",
    "PAYTM": "Paytm OR One97 Communications",
    "NYKAA": "Nykaa OR FSN E-Commerce",
    "POLICYBZR": "Policybazaar OR PB Fintech",
    "SWIGGY": "Swiggy OR Bundl Technologies",
}


def now_ist() -> datetime:
    return datetime.now(IST)


# ==============================================================================
# 2. UNIVERSE LOADER & DATA SYNCHRONIZATION
# ==============================================================================
def load_midcap150_universe(csv_path: str = UNIVERSE_CSV, symbol_col: str = UNIVERSE_SYMBOL_COL) -> dict:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Universe CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if symbol_col not in df.columns:
        raise ValueError(f"Expected column '{symbol_col}' in {csv_path}; found {list(df.columns)}")

    mapping = {}
    for _, row in df.iterrows():
        sym = str(row[symbol_col]).strip().upper()
        if not sym or sym == "NAN" or "DUMMY" in sym:
            continue
        raw_name = str(row.get("Company_Name", row.get("Company Name", sym))).strip()
        clean_name = re.sub(
            r"\b(Limited|Ltd\.?|Private|Pvt\.?|India|Industries|Corporation|Corp\.?)\b",
            "",
            raw_name,
            flags=re.IGNORECASE,
        )
        clean_name = re.sub(r"\s+", " ", clean_name).strip(" ,.-")
        mapping[sym] = clean_name if len(clean_name) > 2 else raw_name

    if len(mapping) < MIN_UNIVERSE_CONSTITUENTS:
        raise ValueError(f"Loaded only {len(mapping)} Midcap 150 symbols (minimum: {MIN_UNIVERSE_CONSTITUENTS}).")
    return mapping


def _expected_last_trading_date(curr_ist: datetime):
    d = curr_ist.date()
    if d.weekday() < 5 and (curr_ist.hour, curr_ist.minute) >= (16, 0):
        return d
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _sanitize_unadjusted_split_glitches(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    if len(df) < 5:
        return df
    c = df["Close"].astype(float)
    o = df["Open"].astype(float)
    gap = (o / c.shift(1)) - 1.0
    extreme = gap[gap <= -0.45]
    if not extreme.empty:
        for dt, val in extreme.items():
            print(f"⚠️ Data hygiene warning [{sym}]: overnight gap {val*100:.1f}% on {dt.strftime('%Y-%m-%d')} (verify corporate action adjustment).")
    return df


def fetch_live_ohlcv_map(symbols: list) -> tuple[dict, pd.Timestamp]:
    if yf is None:
        raise RuntimeError("yfinance is not installed. Run: pip install yfinance")

    yf_tickers = [f"{s}.NS" for s in symbols]
    print(f"Downloading 18M daily OHLCV for {len(yf_tickers)} Midcap 150 tickers ({STRATEGY_VERSION})...")
    raw = yf.download(
        yf_tickers,
        period="18mo",
        group_by="ticker",
        threads=True,
        progress=False,
        auto_adjust=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned empty OHLCV frame.")

    idx = pd.to_datetime(raw.index)
    if idx.tz is not None:
        idx = idx.tz_convert(IST).tz_localize(None)
    raw = raw.copy()
    raw.index = idx.normalize()
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()

    expected_date = _expected_last_trading_date(now_ist())
    raw = raw[raw.index.date <= expected_date]

    if isinstance(raw.columns, pd.MultiIndex):
        lvl = 1 if "Close" in raw.columns.get_level_values(1) else 0
        close_panel = raw.xs("Close", axis=1, level=lvl)
    else:
        close_panel = raw[["Close"]]

    cov = close_panel.notna().mean(axis=1)
    settled = cov[cov >= 0.75].index
    if len(settled) == 0:
        raise RuntimeError("No settled trading date with >=75% ticker coverage.")
    target_date = settled[-1]
    print(f"Locked settled close date: {target_date.strftime('%Y-%m-%d')} (coverage: {cov.loc[target_date]*100:.1f}%)")
    raw = raw.loc[:target_date]

    ohlcv_map = {}
    for sym in symbols:
        yf_sym = f"{sym}.NS"
        try:
            sub = raw[yf_sym].dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
            sub = sub[(sub["Close"] > 0) & (sub["Open"] > 0)]
            if len(sub) >= 130 and sub.index[-1] == target_date:
                ohlcv_map[sym] = _sanitize_unadjusted_split_glitches(sub, sym)
        except Exception:
            continue
    return ohlcv_map, target_date


def load_offline_ohlcv_map(csv_path: str, symbols: list) -> tuple[dict, pd.Timestamp]:
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    sym_set = set(symbols)
    df = df[df["Ticker"].isin(sym_set)].copy()
    target_date = df["Date"].max()

    ohlcv_map = {}
    for sym, grp in df.groupby("Ticker", sort=False):
        sub = grp.drop(columns=["Ticker"]).set_index("Date").sort_index()
        sub = sub[~sub.index.duplicated(keep="last")]
        if len(sub) >= 130 and sub.index[-1] == target_date:
            ohlcv_map[str(sym)] = _sanitize_unadjusted_split_glitches(sub, str(sym))
    print(f"Loaded offline OHLCV for {len(ohlcv_map)}/{len(symbols)} tickers (as of {target_date.strftime('%Y-%m-%d')}).")
    return ohlcv_map, target_date


# ==============================================================================
# 3. GEMINI NEWS CATALYST SCORER (+25 / +10 / 0 / -50 HARD VETO)
# ==============================================================================
def fetch_and_score_news_catalysts(candidates_df: pd.DataFrame) -> tuple[dict, bool]:
    """
    Fetches 7-day Google News RSS headlines concurrently and batch-scores via Gemini:
      +25.0 : Tier 1 hard positive catalyst (earnings beat, major order win, regulatory approval)
      +10.0 : Tier 2 supportive catalyst (sector tailwind, capacity expansion, upgrade)
        0.0 : Neutral / routine market noise
      -50.0 : Hard negative risk veto (fraud, auditor exit, FDA 483/ban, earnings collapse)
    Returns (score_map, live_scored_flag).
    """
    if not GEMINI_API_KEY or genai is None or requests is None or feedparser is None or candidates_df.empty:
        return {sym: 0.0 for sym in candidates_df["Ticker"]}, False

    def _rss(sym, cname):
        search_term = BRAND_ALIASES.get(sym, f'"{cname}" OR "{sym}"')
        q = urllib.parse.quote(f"({search_term}) stock India when:7d")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=RSS_TIMEOUT_SEC)
            r.raise_for_status()
            feed = feedparser.parse(r.content)
            seen, items = set(), []
            for e in feed.entries:
                title = str(getattr(e, "title", "")).strip()
                key = re.sub(r"\s+", " ", title.lower())
                if title and key not in seen:
                    seen.add(key)
                    items.append(title)
                if len(items) >= 4:
                    break
            return items
        except Exception:
            return []

    payload = {}
    with ThreadPoolExecutor(max_workers=RSS_MAX_WORKERS) as ex:
        futs = {ex.submit(_rss, r["Ticker"], r["Company_Name"]): (r["Ticker"], r["Company_Name"]) for _, r in candidates_df.iterrows()}
        for fut in as_completed(futs):
            sym, cname = futs[fut]
            payload[sym] = {"company_name": cname, "headlines": fut.result()}

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        "Act as a quantitative equity analyst for the Indian stock market.\n"
        "Evaluate the recent 7-day headlines for each NSE Midcap 150 stock below.\n"
        "Assign a numeric catalyst score strictly using these rules:\n"
        "  +25.0: Tier 1 hard catalyst (strong earnings beat, margin expansion, major order win, regulatory clearance, institutional block buy).\n"
        "  +10.0: Tier 2 supportive catalyst (sector tailwind, strategic partnership, capacity expansion, brokerage upgrade).\n"
        "    0.0: No material news or routine market noise.\n"
        "  -50.0: Auto-Fail negative risk event (earnings miss/collapse, fraud, auditor resignation, regulatory ban/FDA 483, distressed stake sale).\n\n"
        "Return ONLY valid JSON mapping each NSE ticker to its float score:\n"
        f"{json.dumps(payload, indent=2)}"
    )
    for model_name in [PRIMARY_MODEL, *FALLBACK_MODELS]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            parsed = json.loads(resp.text)
            scores = {}
            for sym in payload:
                val = float(parsed.get(sym, 0.0))
                if val <= NEWS_VETO_THRESHOLD:
                    scores[sym] = -50.0
                elif val >= 20.0:
                    scores[sym] = 25.0
                elif val >= 5.0:
                    scores[sym] = 10.0
                else:
                    scores[sym] = 0.0
            return scores, True
        except Exception as err:
            print(f"⚠️ Gemini catalyst model {model_name} failed ({str(err)[:80]}); trying fallback...")
            time.sleep(2)
    return {sym: 0.0 for sym in payload}, False


# ==============================================================================
# 4. CAPITAL ALLOCATION ENGINE (INVERSE-ATR14% RISK-PARITY VS EQUAL WEIGHT)
# ==============================================================================
def compute_target_allocations(df_top: pd.DataFrame, alloc_mode: str, capital_inr: float, n_slots: int = N_SLOTS) -> pd.DataFrame:
    """
    Computes target portfolio weight (%) and target INR allocation for the top N_SLOTS.
      - 'inv_atr' : Inverse-ATR14% Risk-Parity (calmer leaders get larger weight), capped [4%, 20%].
      - 'equal'   : Flat 1/N_SLOTS (10.0% each).
    """
    out = df_top.copy()
    out["Target_Weight_Pct"] = 0.0
    out["Target_Alloc_INR"] = 0.0

    # Assign weights across top N_SLOTS non-vetoed names
    active_mask = (out["News_Score"] > NEWS_VETO_THRESHOLD)
    active_idx = out[active_mask].head(n_slots).index
    k = len(active_idx)
    if k == 0:
        return out

    if alloc_mode == "inv_atr":
        atrs = np.maximum(out.loc[active_idx, "ATR14_Pct"].to_numpy(dtype=float), 1.0)
        raw = 1.0 / atrs
        w = raw / raw.sum() * (k / float(n_slots))
    else:
        w = np.full(k, 1.0 / float(n_slots), dtype=float)

    w = np.clip(w, MIN_SLOT_WEIGHT, MAX_SLOT_WEIGHT)
    if w.sum() > 1.0:
        w = w / w.sum()

    out.loc[active_idx, "Target_Weight_Pct"] = np.round(w * 100.0, 2)
    out.loc[active_idx, "Target_Alloc_INR"] = np.round(w * capital_inr, 2)
    return out


# ==============================================================================
# 5. CORE QUANTITATIVE ENGINE (3 VALIDATED FACTORS + BOUNDED NEWS BLEND)
# ==============================================================================
def compute_midcap150_rankings(
    ohlcv_map: dict,
    universe_map: dict,
    target_date: pd.Timestamp,
    news_weight: float = DEFAULT_NEWS_WEIGHT,
    alloc_mode: str = DEFAULT_ALLOCATION_MODE,
    capital_inr: float = DEFAULT_CAPITAL_INR,
) -> tuple[pd.DataFrame, dict]:
    records = []
    for sym, df in ohlcv_map.items():
        c = df["Close"].astype(float)
        h = df["High"].astype(float)
        l = df["Low"].astype(float)
        v = df["Volume"].astype(float)

        cmp_val = float(c.iloc[-1])
        if cmp_val < MIN_PRICE or len(df) < 130:
            continue

        day_chg = ((cmp_val / float(c.iloc[-2])) - 1.0) * 100.0
        ret_5d = ((cmp_val / float(c.iloc[-6])) - 1.0) * 100.0
        ret_120d = ((cmp_val / float(c.iloc[-121])) - 1.0) * 100.0
        mom_6m_skip1m = ((float(c.iloc[-22]) / float(c.iloc[-127])) - 1.0) * 100.0

        sma50 = float(c.iloc[-50:].mean())
        sma200 = float(c.iloc[-200:].mean()) if len(c) >= 200 else float(c.iloc[-120:].mean())
        dist_sma200 = ((cmp_val / sma200) - 1.0) * 100.0

        h52 = float(h.iloc[-252:].max())
        l52 = float(l.iloc[-252:].min())
        pos_52w = (((cmp_val - l52) / (h52 - l52)) * 100.0) if h52 > l52 else 50.0

        ret_s = c.pct_change() * 100.0
        vol_120d = float(ret_s.iloc[-120:].std())
        risk_adj_mom120 = (ret_120d / vol_120d) if (pd.notna(vol_120d) and vol_120d > 0) else np.nan

        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14_pct = (float(tr.iloc[-14:].mean()) / cmp_val) * 100.0

        turnover_cr = float((c.iloc[-21:-1] * v.iloc[-21:-1]).mean()) / 1e7

        if not np.isfinite(risk_adj_mom120):
            continue

        records.append({
            "Ticker": sym,
            "Company_Name": universe_map.get(sym, sym),
            "CMP": round(cmp_val, 2),
            "Day_Chg": round(day_chg, 2),
            "Ret_5D": round(ret_5d, 2),
            "Pos_52W": round(pos_52w, 1),
            "Mom_6M_Skip1M": round(mom_6m_skip1m, 2),
            "RiskAdj_Mom120": round(risk_adj_mom120, 3),
            "Dist_SMA200": round(dist_sma200, 1),
            "ATR14_Pct": round(atr14_pct, 2),
            "Turnover_Cr": round(turnover_cr, 1),
            "Above_SMA50": cmp_val > sma50,
            "Above_SMA200": cmp_val > sma200,
        })

    if not records:
        raise RuntimeError("No valid Midcap 150 records computed.")

    full_df = pd.DataFrame(records)
    liq_df = full_df[full_df["Turnover_Cr"] >= MIN_TURNOVER_CR].copy()
    if liq_df.empty:
        raise RuntimeError("No liquid Midcap 150 stocks met Turnover_Cr >= 12.0.")

    # Market Regime Telemetry (computed strictly on liquid Midcap 150 peers)
    sma50_pct = float(liq_df["Above_SMA50"].mean() * 100.0)
    sma200_pct = float(liq_df["Above_SMA200"].mean() * 100.0)
    adv_pct = float((liq_df["Day_Chg"] > 0).mean() * 100.0)

    if sma50_pct < REGIME_CASH_EXIT_SMA50_PCT:
        regime, max_picks = "CASH_PROTECT", 0
    elif sma50_pct < REGIME_ENTRY_SMA50_PCT:
        regime, max_picks = "HOLD_ONLY", 0
    else:
        regime, max_picks = "RISK_ON", N_SLOTS

    # Cross-sectional percentile ranks (0..100) across liquid Midcap 150
    liq_df["R_Pos52W"] = liq_df["Pos_52W"].rank(pct=True) * 100.0
    liq_df["R_Mom6M"] = liq_df["Mom_6M_Skip1M"].rank(pct=True) * 100.0
    liq_df["R_RAMom120"] = liq_df["RiskAdj_Mom120"].rank(pct=True) * 100.0
    liq_df["Score_Leader"] = np.round((liq_df["R_Pos52W"] + liq_df["R_Mom6M"] + liq_df["R_RAMom120"]) / 3.0, 1)

    # Structural uptrend gates
    gate_pass = (liq_df["Dist_SMA200"] >= MIN_DIST_SMA200) & (liq_df["Pos_52W"] >= MIN_POS_52W)
    elig = liq_df[gate_pass].sort_values(["Score_Leader", "Pos_52W"], ascending=[False, False]).copy()

    # Fetch & score news catalysts on Top N candidates
    news_map, news_live = fetch_and_score_news_catalysts(elig.head(TOP_N_NEWS_CHECK))
    elig["News_Score"] = elig["Ticker"].map(lambda s: news_map.get(s, 0.0))

    # Map News_Score (+25 -> 100, +10 -> 70, 0 -> 50) for bounded convex blend when live news is active
    # (When offline / API key absent, Final_Score == Score_Leader so ranks are never distorted)
    eff_news_w = float(np.clip(news_weight, 0.0, 0.30)) if news_live else 0.0
    elig["News_Component"] = np.where(
        elig["News_Score"] <= NEWS_VETO_THRESHOLD,
        0.0,
        np.clip(50.0 + 2.0 * elig["News_Score"], 0.0, 100.0),
    )
    elig["Final_Score"] = np.where(
        elig["News_Score"] <= NEWS_VETO_THRESHOLD,
        0.0,
        np.round((1.0 - eff_news_w) * elig["Score_Leader"] + eff_news_w * elig["News_Component"], 1),
    )

    # Final ranking: non-vetoed first, then Final_Score desc, Score_Leader desc, Pos_52W desc
    elig["Is_Vetoed"] = elig["News_Score"] <= NEWS_VETO_THRESHOLD
    elig = elig.sort_values(
        ["Is_Vetoed", "Final_Score", "Score_Leader", "Pos_52W"],
        ascending=[True, False, False, False],
    ).drop(columns=["Is_Vetoed"]).reset_index(drop=True)
    elig["Rank"] = np.arange(1, len(elig) + 1)

    # Compute target portfolio weights & INR allocations
    elig = compute_target_allocations(elig, alloc_mode=alloc_mode, capital_inr=capital_inr, n_slots=N_SLOTS)

    statuses = []
    approved = 0
    for _, r in elig.iterrows():
        if r["News_Score"] <= NEWS_VETO_THRESHOLD:
            statuses.append("VETOED")
        elif regime == "CASH_PROTECT":
            statuses.append("CASH_EXIT")
        elif regime == "HOLD_ONLY":
            statuses.append("KEEP_ONLY" if r["Rank"] <= KEEP_RANK_BUFFER else "PAUSED")
        else:
            if approved < max_picks:
                statuses.append("BUY_ELIGIBLE")
                approved += 1
            elif r["Rank"] <= KEEP_RANK_BUFFER:
                statuses.append("HOLD_BUFFER")
            else:
                statuses.append("WATCHLIST")

    elig["Status"] = statuses

    breadth = {
        "Strategy_Version": STRATEGY_VERSION,
        "Data_Date": target_date.strftime("%Y-%m-%d"),
        "Regime": regime,
        "Max_Picks": max_picks,
        "Allocation_Mode": alloc_mode,
        "Capital_INR": round(capital_inr, 2),
        "News_Weight_Configured": round(news_weight, 2),
        "News_Weight_Applied": round(eff_news_w, 2),
        "News_Live_Scored": bool(news_live),
        "Keep_Rank_Buffer": KEEP_RANK_BUFFER,
        "EOD_Stop_Loss_Pct": round(EOD_STOP_LOSS_PCT * 100.0, 1),
        "Rebalance_Trading_Days": REBALANCE_TRADING_DAYS,
        "SMA50_Pct": round(sma50_pct, 1),
        "SMA200_Pct": round(sma200_pct, 1),
        "Adv_Pct": round(adv_pct, 1),
        "Liquid_Stocks": int(len(liq_df)),
    }
    return elig, breadth


# ==============================================================================
# 6. ARTIFACT EXPORTERS (ISOLATED FROM PHASE 2 MIDSMALL400)
# ==============================================================================
def export_artifacts(ranked_df: pd.DataFrame, breadth: dict):
    top25 = ranked_df.head(KEEP_RANK_BUFFER).copy()
    buy_list = ranked_df[ranked_df["Status"] == "BUY_ELIGIBLE"].copy()
    keep_symbols = ranked_df[(ranked_df["Rank"] <= KEEP_RANK_BUFFER) & (ranked_df["Status"] != "VETOED")]["Ticker"].tolist()

    sig_cols = [
        "Rank", "Ticker", "Company_Name", "Final_Score", "Score_Leader", "News_Score",
        "CMP", "ATR14_Pct", "Target_Weight_Pct", "Target_Alloc_INR",
        "Pos_52W", "Mom_6M_Skip1M", "RiskAdj_Mom120", "Dist_SMA200",
    ]
    payload = {
        "strategy_version": STRATEGY_VERSION,
        "generated_at": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
        "data_date": breadth["Data_Date"],
        "regime": breadth["Regime"],
        "allocation_mode": breadth["Allocation_Mode"],
        "capital_inr": breadth["Capital_INR"],
        "news_weight_applied": breadth["News_Weight_Applied"],
        "sma50_pct": breadth["SMA50_Pct"],
        "sma200_pct": breadth["SMA200_Pct"],
        "max_picks": breadth["Max_Picks"],
        "eod_stop_loss_pct": breadth["EOD_Stop_Loss_Pct"],
        "keep_rank_buffer_tickers": keep_symbols,
        "top_10_target_weights": ranked_df.head(N_SLOTS)[sig_cols].to_dict(orient="records"),
        "buy_eligible_signals": buy_list[sig_cols].to_dict(orient="records"),
    }
    with open(SIGNALS_OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    hist_cols = [
        "Rank", "Ticker", "Company_Name", "Status", "Final_Score", "Score_Leader", "News_Score",
        "CMP", "Day_Chg", "Pos_52W", "Mom_6M_Skip1M", "RiskAdj_Mom120", "Dist_SMA200",
        "ATR14_Pct", "Target_Weight_Pct", "Target_Alloc_INR", "Turnover_Cr",
    ]
    hist_rows = top25[hist_cols].copy()
    hist_rows.insert(0, "Data_Date", breadth["Data_Date"])
    hist_rows.insert(0, "Strategy_Version", STRATEGY_VERSION)
    hist_rows["Regime"] = breadth["Regime"]
    hist_rows["SMA50_Pct"] = breadth["SMA50_Pct"]
    hist_rows["Alloc_Mode"] = breadth["Allocation_Mode"]

    if os.path.exists(HISTORY_OUT_FILE) and os.path.getsize(HISTORY_OUT_FILE) > 0:
        old = pd.read_csv(HISTORY_OUT_FILE, dtype={"Data_Date": str, "Ticker": str})
        merged = pd.concat([old, hist_rows], ignore_index=True)
        merged = merged.drop_duplicates(subset=["Data_Date", "Ticker"], keep="last")
        merged = merged.sort_values(["Data_Date", "Rank"])
    else:
        merged = hist_rows
    merged.to_csv(HISTORY_OUT_FILE, index=False)

    print(f"\nExported {len(buy_list)} BUY_ELIGIBLE signals & Top-{len(keep_symbols)} buffer -> {SIGNALS_OUT_FILE}")
    print(f"Archived Top-{len(hist_rows)} rows -> {HISTORY_OUT_FILE} (total rows: {len(merged)})")


def main():
    parser = argparse.ArgumentParser(description=f"{STRATEGY_VERSION} Daily Scanner")
    parser.add_argument("--universe-csv", default=UNIVERSE_CSV)
    parser.add_argument("--symbol-col", default=UNIVERSE_SYMBOL_COL)
    parser.add_argument("--offline-ohlcv", default="", help="Optional local OHLCV CSV for offline dry-run")
    parser.add_argument("--alloc-mode", choices=["inv_atr", "equal"], default=DEFAULT_ALLOCATION_MODE)
    parser.add_argument("--news-weight", type=float, default=DEFAULT_NEWS_WEIGHT, help="News weight in [0.0, 0.30] (default 0.15)")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL_INR, help="Portfolio capital in INR")
    args = parser.parse_args()

    universe_map = load_midcap150_universe(args.universe_csv, args.symbol_col)
    symbols = list(universe_map.keys())

    if args.offline_ohlcv:
        ohlcv_map, target_date = load_offline_ohlcv_map(args.offline_ohlcv, symbols)
    else:
        ohlcv_map, target_date = fetch_live_ohlcv_map(symbols)

    ranked_df, breadth = compute_midcap150_rankings(
        ohlcv_map,
        universe_map,
        target_date,
        news_weight=args.news_weight,
        alloc_mode=args.alloc_mode,
        capital_inr=args.capital,
    )

    print("\n" + "=" * 124)
    print(
        f"{STRATEGY_VERSION} | Date: {breadth['Data_Date']} | Regime: {breadth['Regime']} | "
        f">50SMA: {breadth['SMA50_Pct']:.1f}% | Alloc: {breadth['Allocation_Mode']} | "
        f"NewsWt: {breadth['News_Weight_Applied']*100:.0f}% (Live={breadth['News_Live_Scored']})"
    )
    print("=" * 124)
    cols = [
        "Rank", "Ticker", "Status", "Final_Score", "Score_Leader", "News_Score",
        "CMP", "ATR14_Pct", "Target_Weight_Pct", "Target_Alloc_INR", "Pos_52W", "Dist_SMA200",
    ]
    print(ranked_df[cols].head(12).to_string(index=False))

    export_artifacts(ranked_df, breadth)


if __name__ == "__main__":
    main()
