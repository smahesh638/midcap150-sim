"""
Nifty Midcap 150 Paper-Trading Simulator (1-Month / Rolling Rotation Engine)
==========================================================================
Strategy ID : MIDCAP150_R2_ROT10_BUF25_CASH30
Universe    : Nifty Midcap 150 (nifty_midsmallcap400_midcap_companies.csv)
Purpose     : Mirrors the manual GitHub Actions workflow_dispatch lifecycle of
              `midsmall400-paper-sim` (`RESET_CLEAN_SLATE`, `SCAN_AND_ENTER`,
              `EOD_REPORT`, `FULL_CYCLE`) while enforcing Midcap 150 rotation rules:
                - Inverse-ATR14% risk-parity slot weights from `midcap150_signals.json`
                  (with equal-weight fallback if weights are absent)
                - Top-25 keep-rank buffer (rebalance cadence: 21 trading days)
                - Daily EOD -10.0% catastrophe stop-loss (executes next Open)
                - Regime Cash Protection:
                    * CASH_PROTECT (<30% >50SMA) -> exit open trades at next Open
                    * HOLD_ONLY (30-45% >50SMA)   -> retain valid holdings, 0 new buys
                    * RISK_ON (>=45% >50SMA)     -> rebalance/fill up to 10 slots
                - Indian CNC statutory charges + 0.15% slippage
                - Telegram + GITHUB_STEP_SUMMARY reporting
"""

import argparse
import json
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")

STRATEGY_VERSION = "MIDCAP150_R2_ROT10_BUF25_CASH30"


def _load_initial_capital() -> float:
    raw = (os.environ.get("SWING_CAPITAL") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 100_000.0


INITIAL_CAPITAL = _load_initial_capital()
N_SLOTS = 10
KEEP_RANK_BUFFER = 25
REBALANCE_TRADING_DAYS = 21
EOD_STOP_LOSS_PCT = 0.100          # -10.0% EOD Close stop-loss
MAX_OPEN_GAP_PCT = 0.025           # Skip entry if live open/LTP gaps > +2.5% above T-1 CMP
SLIPPAGE_PCT = 0.0015              # 0.15% entry / exit slippage
MAX_SIGNAL_AGE_DAYS = 4            # Reject stale signals older than 4 calendar days
MIN_SLOT_WEIGHT = 0.04
MAX_SLOT_WEIGHT = 0.20

SIGNALS_FILE = "midcap150_signals.json"
STATE_FILE = "midcap150_trades_state.json"
LEDGER_FILE = "midcap150_trade_ledger.csv"
DAILY_PERF_FILE = "midcap150_daily_performance.csv"

TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()


def now_ist() -> datetime:
    return datetime.now(IST)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {} if default is None else default


def save_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def compute_cnc_charges(buy_val: float, sell_val: float) -> float:
    """
    Exact Indian NSE CNC delivery round-trip statutory + DP charges:
      - STT: 0.1% on buy + 0.1% on sell (rounded to nearest rupee each side)
      - Stamp Duty: 0.015% on buy value
      - NSE txn + SEBI + GST: ~0.0045% on total turnover (buy + sell)
      - CDSL/Broker DP sell charge: Rs. 15.34 flat per sell transaction
    """
    stt = round(buy_val * 0.001) + round(sell_val * 0.001)
    stamp = buy_val * 0.00015
    exch_sebi_gst = (buy_val + sell_val) * 0.000045
    dp = 15.34
    return round(float(stt + stamp + exch_sebi_gst + dp), 2)


def _fetch_quote_df(symbol: str, period: str = "5d", interval: str = "1d") -> pd.DataFrame:
    yf_sym = f"{symbol}.NS" if not symbol.endswith(".NS") else symbol
    try:
        df = yf.download(yf_sym, period=period, interval=interval, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.dropna(subset=["Open", "Close"]).sort_index()
    except Exception:
        return pd.DataFrame()


def get_quote(symbol: str) -> float:
    for period, interval in [("1d", "5m"), ("5d", "1d")]:
        df = _fetch_quote_df(symbol, period=period, interval=interval)
        if not df.empty:
            val = float(df["Close"].iloc[-1])
            if np.isfinite(val) and val > 0:
                return round(val, 2)
    return 0.0


def _default_state() -> dict:
    return {
        "strategy_version": STRATEGY_VERSION,
        "initialized_at": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
        "initial_capital": INITIAL_CAPITAL,
        "realized_pnl": 0.0,
        "trading_days_since_rebal": REBALANCE_TRADING_DAYS,
        "rebalance_due": True,
        "last_rebal_eval_date": "",
        "pending_exits": {},       # symbol -> reason (executed at next SCAN_AND_ENTER)
        "open_trades": [],
        "last_eod_date": "",
    }


def get_available_cash(state: dict) -> float:
    initial = float(state.get("initial_capital", INITIAL_CAPITAL))
    realized = float(state.get("realized_pnl", 0.0))
    open_cost = sum(float(t["entry_price"]) * int(t["qty"]) for t in state.get("open_trades", []))
    return round(max(0.0, initial + realized - open_cost), 2)


def _is_signal_fresh(signals: dict) -> bool:
    data_date_str = str(signals.get("data_date") or "").strip()
    if not data_date_str:
        return False
    try:
        sig_date = datetime.strptime(data_date_str, "%Y-%m-%d").date()
        age_days = (now_ist().date() - sig_date).days
        return -1 <= age_days <= MAX_SIGNAL_AGE_DAYS
    except Exception:
        return False


def reset_clean_slate():
    state = _default_state()
    save_json(STATE_FILE, state)

    ledger_cols = [
        "Strategy_Version", "Entry_Date", "Exit_Date", "Ticker", "Company_Name",
        "Final_Score", "Score_Leader", "News_Score", "Qty", "Entry_Price", "Exit_Price",
        "Days_Held", "Charges_INR", "Net_PnL_INR", "Net_Return_Pct", "Exit_Reason",
    ]
    pd.DataFrame(columns=ledger_cols).to_csv(LEDGER_FILE, index=False)

    perf_cols = [
        "Date", "Strategy_Version", "Regime", "Open_Positions", "Available_Cash_INR",
        "Realized_PnL_INR", "Unrealized_PnL_INR", "Total_Equity_INR", "Cumulative_Return_Pct",
    ]
    today_str = now_ist().strftime("%Y-%m-%d")
    pd.DataFrame([{
        "Date": today_str,
        "Strategy_Version": STRATEGY_VERSION,
        "Regime": "INIT",
        "Open_Positions": 0,
        "Available_Cash_INR": INITIAL_CAPITAL,
        "Realized_PnL_INR": 0.0,
        "Unrealized_PnL_INR": 0.0,
        "Total_Equity_INR": INITIAL_CAPITAL,
        "Cumulative_Return_Pct": 0.0,
    }], columns=perf_cols).to_csv(DAILY_PERF_FILE, index=False)

    msg = (
        f"Clean Slate Reset Complete ({STRATEGY_VERSION})\n"
        f"Capital: INR {INITIAL_CAPITAL:,.2f} | Slots: {N_SLOTS} (inv_atr) | "
        f"Buffer: Top {KEEP_RANK_BUFFER} | Rebal: {REBALANCE_TRADING_DAYS}D | EOD SL: -{EOD_STOP_LOSS_PCT*100:.0f}%"
    )
    print(msg)
    _notify(msg)
    _write_github_summary("Clean Slate Reset (Midcap 150)", msg)


def _append_ledger_row(row: dict):
    cols = [
        "Strategy_Version", "Entry_Date", "Exit_Date", "Ticker", "Company_Name",
        "Final_Score", "Score_Leader", "News_Score", "Qty", "Entry_Price", "Exit_Price",
        "Days_Held", "Charges_INR", "Net_PnL_INR", "Net_Return_Pct", "Exit_Reason",
    ]
    df_new = pd.DataFrame([row], columns=cols)
    if os.path.exists(LEDGER_FILE) and os.path.getsize(LEDGER_FILE) > 0:
        df_old = pd.read_csv(LEDGER_FILE)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(LEDGER_FILE, index=False)


def _update_daily_performance(today_str: str, regime: str, state: dict, unrealized_pnl: float):
    initial = float(state.get("initial_capital", INITIAL_CAPITAL))
    realized = float(state.get("realized_pnl", 0.0))
    total_eq = round(initial + realized + unrealized_pnl, 2)
    cum_ret = round(((total_eq / initial) - 1.0) * 100.0, 2) if initial > 0 else 0.0

    row = {
        "Date": today_str,
        "Strategy_Version": STRATEGY_VERSION,
        "Regime": regime,
        "Open_Positions": len(state.get("open_trades", [])),
        "Available_Cash_INR": get_available_cash(state),
        "Realized_PnL_INR": round(realized, 2),
        "Unrealized_PnL_INR": round(unrealized_pnl, 2),
        "Total_Equity_INR": total_eq,
        "Cumulative_Return_Pct": cum_ret,
    }
    df_new = pd.DataFrame([row], columns=list(row.keys()))
    if os.path.exists(DAILY_PERF_FILE) and os.path.getsize(DAILY_PERF_FILE) > 0:
        df_old = pd.read_csv(DAILY_PERF_FILE, dtype={"Date": str})
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
    else:
        df_all = df_new
    df_all.to_csv(DAILY_PERF_FILE, index=False)
    return total_eq, cum_ret


def _compute_closed_trade_stats() -> dict:
    if not os.path.exists(LEDGER_FILE) or os.path.getsize(LEDGER_FILE) == 0:
        return {"closed": 0, "win_rate": 0.0, "pf": 0.0, "net_pnl": 0.0}
    df = pd.read_csv(LEDGER_FILE)
    if df.empty:
        return {"closed": 0, "win_rate": 0.0, "pf": 0.0, "net_pnl": 0.0}
    wins = float(df.loc[df["Net_PnL_INR"] > 0, "Net_PnL_INR"].sum())
    losses = float(-df.loc[df["Net_PnL_INR"] < 0, "Net_PnL_INR"].sum())
    pf = round(wins / losses, 2) if losses > 0 else (99.9 if wins > 0 else 0.0)
    win_rate = round(float((df["Net_PnL_INR"] > 0).mean() * 100.0), 1)
    return {"closed": len(df), "win_rate": win_rate, "pf": pf, "net_pnl": round(float(df["Net_PnL_INR"].sum()), 2)}


def auto_enter_eligible_trades():
    """Executes pending exits first, then enters BUY_ELIGIBLE signals using inv_atr weights in RISK_ON."""
    state = load_json(STATE_FILE, default=_default_state())
    if "open_trades" not in state:
        state = _default_state()

    signals = load_json(SIGNALS_FILE, default={})
    if not signals or not _is_signal_fresh(signals):
        msg = f"No fresh {SIGNALS_FILE} found (data_date={signals.get('data_date', 'N/A')}); skipping entries."
        print(msg)
        _write_github_summary("Midcap 150 Entry Scan Skipped", msg)
        return

    regime = str(signals.get("regime", "HOLD_ONLY")).upper()
    today_str = now_ist().strftime("%Y-%m-%d")
    entry_ts_str = now_ist().strftime("%Y-%m-%d %H:%M:%S %Z")
    realized_pnl = float(state.get("realized_pnl", 0.0))
    open_trades = state.get("open_trades", [])

    # Step 1: Execute pending EOD stop-loss / regime cash-exit orders at current open/LTP
    pending_exits = state.get("pending_exits", {}) or {}
    exited_logs = []
    if pending_exits and open_trades:
        still_open = []
        for t in open_trades:
            sym = t["symbol"]
            if sym in pending_exits:
                ltp = get_quote(sym)
                if ltp <= 0:
                    still_open.append(t)
                    continue
                exit_px = round(ltp * (1.0 - SLIPPAGE_PCT), 2)
                entry_px = float(t["entry_price"])
                qty = int(t["qty"])
                buy_val, sell_val = entry_px * qty, exit_px * qty
                charges = compute_cnc_charges(buy_val, sell_val)
                net_pnl = round((sell_val - buy_val) - charges, 2)
                net_ret_pct = round((net_pnl / buy_val) * 100.0, 2) if buy_val > 0 else 0.0
                realized_pnl = round(realized_pnl + net_pnl, 2)
                reason = pending_exits[sym]
                _append_ledger_row({
                    "Strategy_Version": STRATEGY_VERSION,
                    "Entry_Date": t["entry_date"],
                    "Exit_Date": today_str,
                    "Ticker": sym,
                    "Company_Name": t.get("company_name", sym),
                    "Final_Score": t.get("final_score", 0.0),
                    "Score_Leader": t.get("score_leader", 0.0),
                    "News_Score": t.get("news_score", 0.0),
                    "Qty": qty,
                    "Entry_Price": entry_px,
                    "Exit_Price": exit_px,
                    "Days_Held": int(t.get("trading_days_held", 1)),
                    "Charges_INR": charges,
                    "Net_PnL_INR": net_pnl,
                    "Net_Return_Pct": net_ret_pct,
                    "Exit_Reason": reason,
                })
                exited_logs.append(f"EXIT {sym} ({reason}) @ INR {exit_px:.2f} | Net {net_pnl:+,.2f}")
            else:
                still_open.append(t)
        open_trades = still_open
        state["pending_exits"] = {}
        state["realized_pnl"] = realized_pnl

    # Step 2: Enter new positions only in RISK_ON
    buy_list = signals.get("buy_eligible_signals", []) or []
    open_syms = {t["symbol"] for t in open_trades}
    avail_slots = max(0, N_SLOTS - len(open_trades))

    # H1_FAST_REENTRY_FROM_CASH parity:
    # Enter immediately if 0 open positions (fast rebound from cash) OR on scheduled 21D rebalance day.
    # Avoids mid-month whipsaw refills after single-stock EOD stop-outs.
    is_fast_reentry = (len(open_trades) == 0)
    rebalance_due = bool(state.get("rebalance_due", False))
    entry_window_open = is_fast_reentry or rebalance_due

    entered_logs, skipped_logs = [], []
    if regime != "RISK_ON" or avail_slots <= 0 or not buy_list or not entry_window_open:
        skipped_logs.append(
            f"Regime={regime}, Open={len(open_trades)}/{N_SLOTS}, EntryWindow={entry_window_open}, BuySignals={len(buy_list)}"
        )
    else:
        initial_cap = float(state.get("initial_capital", INITIAL_CAPITAL))
        equity_base = initial_cap + realized_pnl
        remaining_cash = get_available_cash({**state, "open_trades": open_trades, "realized_pnl": realized_pnl})

        # Build target INR allocations from inv_atr weights in signals.json (fallback to equal weight)
        weight_map = {}
        for item in signals.get("top_10_target_weights", []) or []:
            weight_map[str(item["Ticker"]).upper()] = float(item.get("Target_Weight_Pct", 0.0)) / 100.0

        to_enter = [s for s in buy_list if str(s["Ticker"]).upper() not in open_syms][:avail_slots]
        raw_weights = []
        for s in to_enter:
            sym = str(s["Ticker"]).upper()
            w = weight_map.get(sym, 1.0 / N_SLOTS)
            raw_weights.append(float(np.clip(w, MIN_SLOT_WEIGHT, MAX_SLOT_WEIGHT)))

        req_dols = [equity_base * w for w in raw_weights]
        tot_req = sum(req_dols)
        scale = min(1.0, remaining_cash / tot_req) if (tot_req > 0 and remaining_cash > 0) else 1.0

        for sig, target_dol in zip(to_enter, req_dols):
            sym = str(sig["Ticker"]).upper()
            ref_cmp = float(sig.get("CMP", 0.0))
            live_ltp = get_quote(sym)
            if live_ltp <= 0:
                skipped_logs.append(f"{sym}: quote unavailable")
                continue
            if ref_cmp > 0 and live_ltp > ref_cmp * (1.0 + MAX_OPEN_GAP_PCT):
                gap_pct = ((live_ltp / ref_cmp) - 1.0) * 100.0
                skipped_logs.append(f"{sym}: gap-up +{gap_pct:.2f}%")
                continue

            fill_px = round(live_ltp * (1.0 + SLIPPAGE_PCT), 2)
            alloc = min(target_dol * scale, remaining_cash)
            qty = math.floor(alloc / fill_px)
            if qty < 1 and fill_px <= min(alloc * 1.4, remaining_cash):
                qty = 1
            if qty < 1:
                skipped_logs.append(f"{sym}: insufficient cash")
                continue

            cost_val = round(qty * fill_px, 2)
            remaining_cash = max(0.0, round(remaining_cash - cost_val, 2))
            eod_sl_px = round(fill_px * (1.0 - EOD_STOP_LOSS_PCT), 2)

            open_trades.append({
                "strategy_version": STRATEGY_VERSION,
                "symbol": sym,
                "company_name": sig.get("Company_Name", sym),
                "final_score": float(sig.get("Final_Score", sig.get("Score_Leader", 0.0))),
                "score_leader": float(sig.get("Score_Leader", 0.0)),
                "news_score": float(sig.get("News_Score", 0.0)),
                "atr14_pct": float(sig.get("ATR14_Pct", 0.0)),
                "target_weight_pct": round((cost_val / max(equity_base, 1.0)) * 100.0, 2),
                "signal_date": signals.get("data_date", ""),
                "entry_date": today_str,
                "entry_ts": entry_ts_str,
                "trading_days_held": 0,
                "last_evaluated_date": "",
                "qty": int(qty),
                "entry_price": fill_px,
                "eod_sl_price": eod_sl_px,
            })
            open_syms.add(sym)
            entered_logs.append(f"BUY {sym} x{qty} @ INR {fill_px:.2f} (EOD SL INR {eod_sl_px:.2f})")

    if entered_logs and rebalance_due:
        state["rebalance_due"] = False
    state["open_trades"] = open_trades
    save_json(STATE_FILE, state)

    lines = [
        f"Midcap 150 Morning Execution ({STRATEGY_VERSION} | {today_str} | Regime: {regime})",
        f"Exited: {len(exited_logs)} | Entered: {len(entered_logs)} | Open: {len(open_trades)}/{N_SLOTS} | Cash: INR {get_available_cash(state):,.2f}",
    ]
    if exited_logs:
        lines.extend(f"  - {x}" for x in exited_logs)
    if entered_logs:
        lines.extend(f"  - {x}" for x in entered_logs)
    if skipped_logs:
        lines.extend(f"  - {x}" for x in skipped_logs)

    report = "\n".join(lines)
    print(report)
    _notify(report)
    _write_github_summary("Midcap 150 Morning Execution", report)


def run_eod_simulation_and_metrics():
    """Evaluates EOD -10% stop-loss, Top-25 buffer exits on rebalance days, CASH_PROTECT exits, and daily equity."""
    state = load_json(STATE_FILE, default=_default_state())
    if "open_trades" not in state:
        state = _default_state()

    signals = load_json(SIGNALS_FILE, default={})
    regime = str(signals.get("regime", "HOLD_ONLY")).upper()
    sma50_pct = float(signals.get("sma50_pct", 0.0))
    keep_set = {str(s).upper() for s in (signals.get("keep_rank_buffer_tickers") or [])}

    today_str = now_ist().strftime("%Y-%m-%d")
    open_trades = state.get("open_trades", [])
    realized_pnl = float(state.get("realized_pnl", 0.0))
    pending_exits = dict(state.get("pending_exits") or {})

    # Advance trading-day rebalance counter idempotently
    days_since_rebal = int(state.get("trading_days_since_rebal", REBALANCE_TRADING_DAYS))
    if state.get("last_rebal_eval_date") != today_str:
        days_since_rebal += 1
        state["last_rebal_eval_date"] = today_str

    is_rebal_day = (days_since_rebal >= REBALANCE_TRADING_DAYS) and (regime == "RISK_ON")
    if is_rebal_day:
        days_since_rebal = 0
        state["rebalance_due"] = True
    state["trading_days_since_rebal"] = days_since_rebal

    unrealized_pnl = 0.0
    open_logs = []

    for t in open_trades:
        sym = t["symbol"]
        entry_px = float(t["entry_price"])
        qty = int(t["qty"])

        if t.get("last_evaluated_date") != today_str:
            t["trading_days_held"] = int(t.get("trading_days_held", 0)) + 1
            t["last_evaluated_date"] = today_str

        ltp = get_quote(sym)
        if ltp <= 0:
            ltp = entry_px

        unr_pnl = (ltp - entry_px) * qty
        unr_pct = ((ltp / entry_px) - 1.0) if entry_px > 0 else 0.0
        unrealized_pnl += unr_pnl

        flag = ""
        if regime == "CASH_PROTECT":
            pending_exits[sym] = "REGIME_CASH_EXIT"
            flag = " [QUEUED: REGIME_CASH_EXIT]"
        elif unr_pct <= -EOD_STOP_LOSS_PCT:
            pending_exits[sym] = "EOD_STOPLOSS_HIT"
            flag = " [QUEUED: EOD_STOPLOSS_HIT]"
        elif is_rebal_day and keep_set and sym not in keep_set:
            pending_exits[sym] = "RANK_BUFFER_EXIT"
            flag = " [QUEUED: RANK_BUFFER_EXIT]"

        open_logs.append(
            f"HOLD {sym} x{qty} | Entry INR {entry_px:.2f} | LTP INR {ltp:.2f} ({unr_pct*100:+.2f}%) | Day {t['trading_days_held']}{flag}"
        )

    state["pending_exits"] = pending_exits
    state["last_eod_date"] = today_str
    state["strategy_version"] = STRATEGY_VERSION
    save_json(STATE_FILE, state)

    total_eq, cum_ret = _update_daily_performance(today_str, regime, state, unrealized_pnl)
    stats = _compute_closed_trade_stats()

    lines = [
        f"Midcap 150 EOD Report ({STRATEGY_VERSION} | {today_str} | Regime: {regime}, >50SMA: {sma50_pct:.1f}%)",
        f"Equity: INR {total_eq:,.2f} ({cum_ret:+.2f}%) | Realized: INR {realized_pnl:+,.2f} | Unrealized: INR {unrealized_pnl:+,.2f} | Cash: INR {get_available_cash(state):,.2f}",
        f"Closed Stats: {stats['closed']} trades | Win Rate: {stats['win_rate']:.1f}% | Net PF: {stats['pf']:.2f} | Queued Exits: {len(pending_exits)}",
    ]
    if open_logs:
        lines.extend(f"  - {x}" for x in open_logs)
    report = "\n".join(lines)
    print(report)
    _notify(report)
    _write_github_summary("Midcap 150 EOD Simulation Report", report)


def _notify(message: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:4000]}, timeout=10)
    except Exception as err:
        print(f"Telegram notify failed: {err}")


def _write_github_summary(title: str, body: str):
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(f"## {title}\n```text\n{body}\n```\n")
    except Exception:
        pass


def _resolve_action(cli_action: str = None) -> str:
    raw = (
        cli_action
        or os.environ.get("SIM_STAGE")
        or os.environ.get("ACTION")
        or os.environ.get("MODE")
        or "EOD_REPORT"
    )
    return str(raw).strip().upper()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Paper Sim ({STRATEGY_VERSION})")
    parser.add_argument("pos_action", nargs="?", default=None)
    parser.add_argument("--action", "--mode", dest="opt_action", default=None)
    args = parser.parse_args()

    action = _resolve_action(args.opt_action or args.pos_action)
    if action in ("RESET", "RESET_CLEAN_SLATE", "CLEAN_SLATE"):
        reset_clean_slate()
    elif action in ("ENTER", "SCAN_AND_ENTER", "MORNING_ENTER"):
        auto_enter_eligible_trades()
    elif action == "FULL_CYCLE":
        auto_enter_eligible_trades()
        run_eod_simulation_and_metrics()
    elif action in ("EOD", "EOD_REPORT", "EOD_RECONCILE"):
        run_eod_simulation_and_metrics()
    else:
        raise ValueError(f"Unsupported paper_sim action: {action}")
