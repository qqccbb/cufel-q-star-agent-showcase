"""Research-only, multi-day replay of the actual CUFEL-Q Star Agent.

Usage (from student-pack, on campus/VPN):
    python strategy-reference/replay.py --start 2026-11-25 --end 2026-11-27

This uses the installed SDK's *development* exchange fixture. It is not an
official platform backtest and cannot reproduce live order acceptance.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, time, timedelta
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from arena_remote import RemoteResources
from arena_sdk.agent import ExecutionContext, ExecutionInitializationContext, StrategyContext
from arena_sdk.data import DataRequest
from arena_sdk.daycheck._exchange import SimulatedExchange
from arena_sdk.daycheck._market import batch_ends
from arena_sdk.errors import DataClientError
from arena_sdk.llm.deterministic import DeterministicLLMPort
from arena_sdk.market import MarketDataQuality, MarketUpdateBatch
from arena_sdk.market_status import (
    InstrumentMarketStatus, MarketGapReason, MarketLimitState, MarketMinute,
    MarketStatusReason,
)
from arena_sdk.runner import load_agent, validate_market_update_return

SH = ZoneInfo("Asia/Shanghai")
BAR_COLUMNS = (
    "sequence", "symbol", "bar_start", "bar_end", "open", "high",
    "low", "close", "volume", "amount",
)


def _date(value: str) -> date:
    return date.fromisoformat(value)


def _planning_time(day: date) -> datetime:
    return datetime.combine(day, time(8, 30), SH)


def _query_frame(data, **kwargs) -> pd.DataFrame:
    result = data.query(DataRequest(**kwargs))
    frames = list(result.iter_batches())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=kwargs["fields"])


def _sessions(data, start: date, end: date) -> list[date]:
    calendar = _query_frame(
        data, resource_id="reference.market.trading_calendar",
        fields=("exchange", "cal_date", "is_open", "pretrade_date"),
    )
    return sorted({
        day for exchange, day, is_open in calendar[
            ["exchange", "cal_date", "is_open"]
        ].itertuples(index=False, name=None)
        if exchange == "SSE" and str(is_open) == "1"
        and type(day) is date and start <= day <= end
    })


def _minute_data(data, day: date, symbols: tuple[str, ...]) -> dict[tuple[datetime, str], dict]:
    """Fetch only held/target symbols, keeping well below the 200k-row cap."""
    result: dict[tuple[datetime, str], dict] = {}
    for offset in range(0, len(symbols), 20):
        chunk = symbols[offset:offset + 20]
        frame = _query_frame(
            data, resource_id="market.stock.minute_bars",
            fields=("symbol", "trading_date", "date_time", "open", "high",
                    "low", "close", "volume", "amount"),
            start_date=day, end_date=day, symbols=chunk,
        )
        for row in frame.itertuples(index=False):
            stamp = datetime.fromisoformat(str(row.date_time)).replace(tzinfo=SH)
            values = (row.open, row.high, row.low, row.close)
            if not all(math.isfinite(float(x)) and float(x) > 0 for x in values):
                continue
            result[(stamp, str(row.symbol))] = {
                "open": float(row.open), "high": float(row.high),
                "low": float(row.low), "close": float(row.close),
                "volume": max(0.0, float(row.volume)),
                "amount": max(0.0, float(row.amount)),
            }
    return result


def _batch(day: date, number: int, symbols: tuple[str, ...],
           bars: dict[tuple[datetime, str], dict]) -> MarketUpdateBatch:
    end = batch_ends(day)[number]
    first = number * 5 + 1
    minutes = tuple(
        MarketMinute(first + index, end - timedelta(minutes=5 - index),
                     end - timedelta(minutes=4 - index))
        for index in range(5)
    )
    records = []
    statuses = {}
    gaps = {}
    for minute in minutes:
        for symbol in symbols:
            key = (minute.sequence, symbol)
            bar = bars.get((minute.end_time, symbol))
            if bar is None:
                gaps[key] = MarketGapReason.MISSING_BAR_AT_CUTOFF
                statuses[key] = InstrumentMarketStatus(
                    minute.end_time, False, MarketLimitState.UNKNOWN,
                    None, None, None, None, None,
                    MarketStatusReason.MARKET_FACTS_UNAVAILABLE,
                )
                continue
            records.append({
                "sequence": minute.sequence, "symbol": symbol,
                "bar_start": minute.start_time, "bar_end": minute.end_time,
                **bar,
            })
            # Minute OHLC alone does not establish official limit/suspension
            # flags. This is an explicit approximation in this research replay.
            statuses[key] = InstrumentMarketStatus(
                minute.end_time, False, MarketLimitState.NORMAL,
                None, None, False, True, True, MarketStatusReason.NORMAL,
            )
    frame = pd.DataFrame(records, columns=BAR_COLUMNS)
    if not frame.empty:
        frame["sequence"] = frame["sequence"].astype("int64")
        frame["symbol"] = frame["symbol"].astype("string")
        for column in ("open", "high", "low", "close", "volume", "amount"):
            frame[column] = frame[column].astype("float64")
    return MarketUpdateBatch(
        trading_date=day, first_sequence=first, last_sequence=first + 4,
        start_time=minutes[0].start_time, end_time=end,
        quality=MarketDataQuality.PARTIAL if gaps else MarketDataQuality.COMPLETE,
        warnings=(), bars=frame, minutes=minutes,
        instrument_statuses=statuses, bar_absences={}, data_gaps=gaps,
    )


def replay(start: date, end: date, output: Path) -> None:
    if end < start:
        raise ValueError("--end must be on or after --start")
    root = Path(__file__).resolve().parent
    agent_dir = root / "submission"
    env_file = root.parent / ".env"
    if not env_file.is_file():
        raise FileNotFoundError(f"Research configuration missing: {env_file}")
    agent, _ = load_agent(agent_dir)
    exchange = SimulatedExchange(initial_capital=1_000_000.0)
    last_marks: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    rejections: list[dict[str, object]] = []

    with RemoteResources.from_env(env_file) as remote:
        sessions = _sessions(remote.data, start, end)
    if not sessions:
        raise ValueError("No open SSE sessions in the requested range")

    for day in sessions:
        # Fresh research session per day: the remote session has a 15-minute limit.
        with RemoteResources.from_env(env_file) as remote:
            stamp = _planning_time(day)
            plan = agent.prepare_daily(StrategyContext(
                trading_date=day, run_time=stamp, data_cutoff=stamp,
                data=remote.data, llm=DeterministicLLMPort(),
            ))
            status = dict(plan.data_status)
            if "fallback" in status:
                raise RuntimeError(f"{day}: planning fell back: {status['fallback']}")

            # Initialize from yesterday's account before deciding which minute
            # bars to fetch. Lot-size filtering can replace a top-12 stock with
            # a lower-ranked candidate, so plan.ranked_symbols[:12] is unsafe.
            exchange.used_rebalances = 0
            for holding in exchange.holdings.values():
                holding.bought_today = 0.0
            marks = dict(last_marks)
            missing_held = set(exchange.holdings) - set(marks)
            if missing_held:
                raise RuntimeError(f"{day}: cannot value held symbols {sorted(missing_held)}")
            opening = exchange.account(
                as_of=datetime.combine(day, time(9, 15), SH), prices=marks, sequence=None,
            )
            state = agent.initialize_execution(ExecutionInitializationContext(
                trading_date=day, run_time=opening.as_of, account=opening,
                schedule=exchange.schedule(),
                rebalance_policy=exchange.rebalance_policy(opening.as_of),
            ), plan)
            symbols = tuple(sorted(set(state.target_weights) | set(exchange.holdings)))
            try:
                minute_bars = _minute_data(remote.data, day, symbols)
            except DataClientError as exc:
                raise RuntimeError(f"{day}: minute data: {exc.error_info.code}") from exc

        feedback = None
        before_trades = len(exchange.trades)
        before_rejections = len(exchange.rejections)
        actions = 0
        for number in range(46):
            batch = _batch(day, number, symbols, minute_bars)
            for bar in batch.iter_bars():
                marks[bar.symbol] = float(bar.close)
            account = exchange.account(
                as_of=batch.end_time, prices=marks, sequence=batch.last_sequence,
            )
            result = validate_market_update_return(
                agent.on_market_update(batch, ExecutionContext(
                    trading_date=day, decision_time=batch.end_time,
                    account=account, schedule=exchange.schedule(),
                    rebalance_policy=exchange.rebalance_policy(batch.end_time),
                    execution_feedback=feedback,
                ), plan, state),
                expected_state_type=type(state),
            )
            state = result.state
            targets = getattr(result, "target_portfolio", None)
            if targets is None:
                continue
            actions += 1
            execution_minute = batch.end_time + timedelta(minutes=2)
            required = set(targets.weights) | set(exchange.holdings)
            opens = {
                symbol: minute_bars[(execution_minute + timedelta(minutes=1), symbol)]["open"]
                for symbol in required
                if (execution_minute + timedelta(minutes=1), symbol) in minute_bars
            }
            request_id = f"replay-{day}-{number:02d}"
            if len(opens) != len(required):
                feedback = exchange._rejected(
                    number, targets, batch, request_id,
                    "PLATFORM_EXECUTION_PRICE_TIMEOUT", tuple(sorted(required - set(opens))),
                )
            else:
                feedback, _ = exchange.submit(
                    decision=number, targets=targets, batch=batch,
                    open_price=opens, request_id=request_id,
                    execution_minute=execution_minute,
                )
        for symbol in exchange.holdings:
            close_bars = [
                (t, bar["close"]) for (t, s), bar in minute_bars.items()
                if s == symbol and t.time() <= time(15, 0)
            ]
            if close_bars:
                marks[symbol] = max(close_bars)[1]
        last_marks = {symbol: marks[symbol] for symbol in exchange.holdings}
        equity = exchange.equity(last_marks)
        rows.append({
            "date": day.isoformat(), "equity": round(equity, 2),
            "cash": round(exchange.cash, 2),
            "holdings": len(exchange.holdings), "plan_targets": len(state.target_weights),
            "rebalance_requests": actions,
            "trades": len(exchange.trades) - before_trades,
            "rejections": len(exchange.rejections) - before_rejections,
            "missing_minute_keys": 230 * len(symbols) - sum(
                (batch_end - timedelta(minutes=offset), symbol) in minute_bars
                for batch_end in batch_ends(day)
                for offset in range(4, -1, -1)
                for symbol in symbols
            ),
        })
        for item in exchange.trades[before_trades:]:
            trades.append({
                "date": day.isoformat(), "symbol": item.symbol,
                "direction": item.direction, "quantity": item.quantity,
                "price": item.price, "fee": item.fee,
                "executed_at": item.executed_at.isoformat(),
            })
        for item in exchange.rejections[before_rejections:]:
            rejections.append({
                "date": day.isoformat(), "decision": item.decision,
                "code": item.code, "symbols": list(item.symbols),
            })
        print(f"{day}: equity={equity:.2f} targets={len(state.target_weights)} "
              f"trades={rows[-1]['trades']} rejections={rows[-1]['rejections']}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "daily.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "trades.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, fieldnames=("date", "symbol", "direction", "quantity", "price", "fee", "executed_at"),
        )
        writer.writeheader()
        writer.writerows(trades)
    (output / "rejections.json").write_text(
        json.dumps(rejections, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(f"Saved {len(rows)} days to {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=_date)
    parser.add_argument("--end", required=True, type=_date)
    parser.add_argument("--out", type=Path, default=Path("strategy-reference/replay-out"))
    args = parser.parse_args()
    replay(args.start, args.end, args.out)


if __name__ == "__main__":
    main()
