"""Compute net performance metrics from a completed historical replay.

Run from student-pack:
    python strategy-reference/analyze_backtest.py strategy-reference/backtest-2026-11-02-to-11-27
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import json
import math
from pathlib import Path
from statistics import mean, stdev

TRADING_DAYS_PER_YEAR = 252
INITIAL_EQUITY = 1_000_000.0


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def analyze(folder: Path) -> dict[str, object]:
    daily = _csv(folder / "daily.csv")
    trades = _csv(folder / "trades.csv")
    rejections = json.loads((folder / "rejections.json").read_text(encoding="utf-8"))
    if not daily:
        raise ValueError("daily.csv has no trading sessions")
    dates = [row["date"] for row in daily]
    if dates != sorted(set(dates)):
        raise ValueError("Daily records must be sorted with unique dates")
    equities = [INITIAL_EQUITY] + [float(row["equity"]) for row in daily]
    returns = [
        current / previous - 1.0
        for previous, current in zip(equities, equities[1:], strict=False)
    ]
    peak = INITIAL_EQUITY
    max_drawdown = 0.0
    for equity in equities:
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, 1.0 - equity / peak)
    average_return = mean(returns)
    daily_sigma = stdev(returns) if len(returns) >= 2 else 0.0
    annual_volatility = daily_sigma * math.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (
        average_return / daily_sigma * math.sqrt(TRADING_DAYS_PER_YEAR)
        if daily_sigma > 0 else None
    )
    downside = [min(value, 0.0) for value in returns]
    downside_deviation = math.sqrt(mean(value * value for value in downside))
    sortino = (
        average_return / downside_deviation * math.sqrt(TRADING_DAYS_PER_YEAR)
        if downside_deviation > 0 else None
    )
    gross_notional = sum(
        float(row["quantity"]) * float(row["price"]) for row in trades
    )
    fees = sum(float(row["fee"]) for row in trades)
    weekly: dict[str, dict[str, object]] = {}
    for previous_equity, row in zip(equities, daily, strict=False):
        day = date.fromisoformat(row["date"])
        week = (day - timedelta(days=day.weekday())).isoformat()
        entry = weekly.setdefault(week, {
            "week_start": week,
            "first_trading_day": row["date"],
            "last_trading_day": row["date"],
            "trading_days": 0,
            "starting_equity": previous_equity,
            "ending_equity": float(row["equity"]),
            "fees_and_tax_yuan": 0.0,
        })
        entry["last_trading_day"] = row["date"]
        entry["trading_days"] += 1
        entry["ending_equity"] = float(row["equity"])
    for trade in trades:
        day = date.fromisoformat(trade["date"])
        week = (day - timedelta(days=day.weekday())).isoformat()
        weekly[week]["fees_and_tax_yuan"] += float(trade["fee"])
    weekly_results = []
    for entry in weekly.values():
        entry["return_pct"] = round(
            100 * (entry["ending_equity"] / entry["starting_equity"] - 1), 4,
        )
        entry["fees_and_tax_yuan"] = round(entry["fees_and_tax_yuan"], 2)
        weekly_results.append(entry)
    average_equity = mean(equities[1:])
    net_return = equities[-1] / INITIAL_EQUITY - 1.0
    result: dict[str, object] = {
        "start": dates[0],
        "end": dates[-1],
        "trading_days": len(daily),
        "initial_equity": INITIAL_EQUITY,
        "final_equity": round(equities[-1], 2),
        "net_profit_yuan": round(equities[-1] - INITIAL_EQUITY, 2),
        "cumulative_return_pct": round(100 * net_return, 4),
        "annualized_return_pct_extrapolated": round(
            100 * ((1 + net_return) ** (TRADING_DAYS_PER_YEAR / len(daily)) - 1),
            4,
        ) if 1 + net_return > 0 else None,
        "annualized_volatility_pct": round(100 * annual_volatility, 4),
        "sharpe_annualized_zero_risk_free": round(sharpe, 4) if sharpe is not None else None,
        "sortino_annualized_zero_target": round(sortino, 4) if sortino is not None else None,
        "max_drawdown_daily_close_pct": round(100 * max_drawdown, 4),
        "positive_days": sum(value > 0 for value in returns),
        "negative_days": sum(value < 0 for value in returns),
        "best_day_pct": round(100 * max(returns), 4),
        "worst_day_pct": round(100 * min(returns), 4),
        "average_invested_fraction_pct": round(
            100 * mean(1 - float(row["cash"]) / float(row["equity"]) for row in daily),
            4,
        ),
        "trade_count": len(trades),
        "rebalance_requests": sum(int(row["rebalance_requests"]) for row in daily),
        "gross_traded_yuan": round(gross_notional, 2),
        "gross_turnover_over_average_equity_pct": round(
            100 * gross_notional / average_equity, 4,
        ),
        "fees_and_tax_yuan": round(fees, 2),
        "weekly": weekly_results,
        "rejections": len(rejections),
        "missing_minute_keys": sum(int(row["missing_minute_keys"]) for row in daily),
        "assumptions": [
            "Returns and net profit include simulated commission and stamp tax.",
            "Sharpe uses daily close-to-close returns, sample standard deviation, 252 sessions/year, and zero risk-free rate.",
            "Maximum drawdown is measured only at daily close, not intraday.",
            "Annualized return and Sharpe are unstable for short historical windows.",
            "The research replay approximates limit/suspension status when minute OHLC is present.",
            "Historical security names and news may be revised or backfilled after the simulated date.",
        ],
    }
    (folder / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
