"""Course Agent with a frozen LightGBM stock ranker and limited daily swaps."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd

from arena_sdk.agent import (
    ArenaAgent,
    ExecutionContext,
    ExecutionInitializationContext,
    StrategyContext,
)
from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError
from arena_sdk.exchange import PLANNING_FEEDBACK_PATH
from arena_sdk.execution import ExecutionResult, ExecutionStatus
from arena_sdk.market import MarketUpdateBatch
from arena_sdk.payload import DailyPlan, ExecutionState

from helpers import (
    PLAN_RANK_LIMIT,
    TARGET_HOLDINGS,
    limited_momentum_weights,
    last_closed_session,
    liquidity_candidates,
    main_board_universe,
    price_features,
    symbols_from_bars,
)
from model_features import panel
from model_scores import score


class Plan(DailyPlan):
    universe: tuple[str, ...]
    signal_date: date
    target_weights: dict[str, float]
    scores: dict[str, float]
    ranked_symbols: tuple[str, ...]
    volatilities: dict[str, float]
    latest_prices: dict[str, float]
    regime: Literal["normal", "cautious", "defensive"]
    total_exposure: float
    research_universe_size: int
    liquid_universe_size: int
    llm_used: bool
    llm_comment: str
    data_status: dict[str, str]


class State(ExecutionState):
    target_weights: dict[str, float]
    rounds: int = 0
    attempts: int = 0
    holds: int = 0
    completed: bool = False
    cooldown_rounds: int = 0
    last_feedback_code: str | None = None


def _query_frames(context: StrategyContext, **kwargs: object) -> tuple[tuple[object, ...], str]:
    """Consume a DataResult once in bounded batches and report row coverage."""
    try:
        result = context.data.query(DataRequest(**kwargs))
        frames: list[object] = []
        rows = 0
        for frame in result.iter_batches():
            frames.append(frame)
            rows += len(frame.index)
        return tuple(frames), f"ok:{rows}"
    except DataClientError as exc:
        return (), exc.error_info.code


def _fallback_plan(context: StrategyContext, reason: str) -> Plan:
    return Plan(
        universe=(),
        signal_date=context.data_cutoff.date(),
        target_weights={},
        scores={},
        ranked_symbols=(),
        volatilities={},
        latest_prices={},
        regime="defensive",
        total_exposure=0.0,
        research_universe_size=0,
        liquid_universe_size=0,
        llm_used=False,
        llm_comment="",
        data_status={"fallback": reason[:160]},
    )


class Agent(ArenaAgent):
    def prepare_daily(self, context: StrategyContext) -> DailyPlan:
        try:
            return self._prepare_daily(context)
        except Exception as exc:
            # Returning an empty conservative Plan is safer than losing the day.
            return _fallback_plan(context, type(exc).__name__)

    def _prepare_daily(self, context: StrategyContext) -> Plan:
        status: dict[str, str] = {}
        calendar, status["calendar"] = _query_frames(
            context,
            resource_id="reference.market.trading_calendar",
            fields=("exchange", "cal_date", "is_open", "pretrade_date"),
        )
        cutoff_day = context.data_cutoff.date()
        signal_date = last_closed_session(calendar, cutoff_day)
        if signal_date is None:
            signal_date = cutoff_day - timedelta(days=1)

        securities, status["securities"] = _query_frames(
            context,
            resource_id="reference.stock.securities",
            fields=(
                "symbol", "exchange", "name", "listing_start_date", "listing_end_date",
            ),
        )
        active_symbols, symbol_names = main_board_universe(securities, signal_date)

        # One short all-market query provides the liquidity prefilter. At roughly
        # 25 trading days it remains below the course's 200k-row result limit.
        liquidity_bars, status["liquidity_bars"] = _query_frames(
            context,
            resource_id="market.stock.daily_bars",
            fields=("symbol", "trading_date", "close", "amount"),
            start_date=signal_date - timedelta(days=35),
            end_date=signal_date,
        )
        if not active_symbols:
            active_symbols = symbols_from_bars(liquidity_bars)
            symbol_names = {symbol: symbol for symbol in active_symbols}
            status["universe_fallback"] = "derived-from-bars"
        liquid_symbols = liquidity_candidates(liquidity_bars, active_symbols)
        if not liquid_symbols:
            return _fallback_plan(context, "no-liquid-main-board-symbols")

        # The course research gateway may reject longer lookbacks even when
        # the latest 60 trading sessions are available within this window.
        history_start = signal_date - timedelta(days=120)
        bars, status["daily_bars"] = _query_frames(
            context,
            resource_id="market.stock.daily_bars",
            fields=("symbol", "trading_date", "open", "high", "low",
                    "close", "volume", "amount"),
            start_date=history_start,
            end_date=signal_date,
            symbols=liquid_symbols,
        )
        adjustments, status["adjustments"] = _query_frames(
            context,
            resource_id="market.stock.adjustment_factors",
            fields=("symbol", "trading_date", "adjustment_factor"),
            start_date=history_start,
            end_date=signal_date,
            symbols=liquid_symbols,
        )
        price = price_features(bars, adjustments, liquid_symbols)
        if not bars:
            return _fallback_plan(context, "insufficient-model-history")
        feature_rows = panel(
            pd.concat(bars, ignore_index=True),
            pd.concat(adjustments, ignore_index=True) if adjustments else pd.DataFrame(
                columns=("symbol", "trading_date", "adjustment_factor")
            ),
        )
        signal_rows = feature_rows[feature_rows["trading_date"] == pd.Timestamp(signal_date)]
        features_by_symbol = {
            str(row["symbol"]): row for row in signal_rows.to_dict("records")
        }
        eligible_symbols = tuple(
            symbol for symbol in liquid_symbols
            if symbol in price and symbol in features_by_symbol
        )
        scores = {symbol: score(features_by_symbol[symbol]) for symbol in eligible_symbols}
        if not scores:
            return _fallback_plan(context, "insufficient-factor-history")

        ranked = tuple(
            sorted(scores, key=lambda symbol: (scores[symbol], symbol), reverse=True)
        )
        plan_ranked = ranked[:PLAN_RANK_LIMIT]
        exposure = 0.30
        target_weights = limited_momentum_weights(
            plan_ranked,
            {symbol: price[symbol]["latest_price"] for symbol in plan_ranked},
            (), 1_000_000.0, exposure,
        )
        top_scores = {symbol: scores[symbol] for symbol in plan_ranked}
        top_volatilities = {
            symbol: round(price[symbol].get("volatility_20", 0.30), 8)
            for symbol in plan_ranked
        }
        top_prices = {
            symbol: round(price[symbol].get("latest_price", 0.0), 6)
            for symbol in plan_ranked
        }
        plan = Plan(
            universe=plan_ranked,
            signal_date=signal_date,
            target_weights=target_weights,
            scores=top_scores,
            ranked_symbols=plan_ranked,
            volatilities=top_volatilities,
            latest_prices=top_prices,
            regime="defensive",
            total_exposure=exposure,
            research_universe_size=len(active_symbols),
            liquid_universe_size=len(eligible_symbols),
            llm_used=False,
            llm_comment="",
            data_status=dict(status),
        )
        self._write_feedback(plan)
        return plan

    def initialize_execution(
        self,
        context: ExecutionInitializationContext,
        plan: DailyPlan,
    ) -> ExecutionState:
        ranked_symbols = tuple(getattr(plan, "ranked_symbols", ()) or ())
        latest_prices = dict(getattr(plan, "latest_prices", {}) or {})
        targets = limited_momentum_weights(
            ranked_symbols, latest_prices,
            tuple(context.account.positions), float(context.account.equity),
            0.30,
        )
        return State(target_weights=targets)

    def on_market_update(
        self,
        update: MarketUpdateBatch,
        context: ExecutionContext,
        plan: DailyPlan,
        state: ExecutionState,
    ) -> ExecutionResult:
        state.rounds += 1

        def hold() -> ExecutionResult:
            state.holds += 1
            return ExecutionResult.hold(state=state)

        feedback = context.execution_feedback
        if feedback is not None:
            if feedback.status is ExecutionStatus.EXECUTED:
                state.completed = True
                state.last_feedback_code = "EXECUTED"
            elif feedback.status is ExecutionStatus.REJECTED:
                code = feedback.rejection.code if feedback.rejection is not None else "UNKNOWN"
                state.last_feedback_code = code
                state.cooldown_rounds = 1

        if state.completed or state.attempts >= 2:
            return hold()
        if state.cooldown_rounds > 0:
            state.cooldown_rounds -= 1
            return hold()
        if not context.rebalance_policy.can_rebalance:
            return hold()
        # One morning rebalance, with one retry window after a rejected request.
        if (context.decision_time.hour, context.decision_time.minute) > (10, 0):
            return hold()

        targets = dict(getattr(state, "target_weights", {}) or {})
        if not targets:
            return hold()
        account = context.account
        all_symbols = set(targets) | set(account.positions)
        last_symbols = {
            bar.symbol
            for bar in update.iter_bars()
            if bar.sequence == update.last_sequence and bar.close > 0
        }
        change = 0.0
        for symbol in all_symbols:
            desired = float(targets.get(symbol, 0.0))
            position = account.positions.get(symbol)
            current = float(position.weight) if position is not None else 0.0
            change += abs(desired - current)
            if abs(desired - current) < 0.005:
                continue
            key = (update.last_sequence, symbol)
            if key in update.data_gaps or key in update.bar_absences or symbol not in last_symbols:
                return hold()
            market_status = update.instrument_statuses.get(key)
            if market_status is None:
                return hold()
            if desired > current and market_status.buy_allowed is not True:
                return hold()
            if desired < current:
                if market_status.sell_allowed is not True or position is None:
                    return hold()
                price = float(position.mark_price)
                if price <= 0:
                    return hold()
                target_quantity = int(desired * account.equity / price / 100) * 100
                sell_needed = max(0.0, float(position.quantity) - target_quantity)
                if position.sellable_quantity is None:
                    return hold()
                if sell_needed > float(position.sellable_quantity) + 1e-9:
                    return hold()
        if change < 0.05:
            return hold()

        state.attempts += 1
        return ExecutionResult.rebalance_to(target_weights=targets, state=state)

    def _write_feedback(self, plan: Plan) -> None:
        lines = [
            "# A股主板20日动量限量换股实验",
            "",
            f"- 信号日：{plan.signal_date.isoformat()}",
            f"- 主板研究股票数：{plan.research_universe_size}",
            f"- 流动性及历史数据合格数：{plan.liquid_universe_size}",
            f"- 市场模式：{plan.regime}",
            f"- 目标总仓位：{plan.total_exposure:.1%}",
            f"- LLM 风险调节：{plan.llm_used}",
            "- 盘前目标权重：" + (
                ", ".join(
                    f"{symbol}={weight:.1%}"
                    for symbol, weight in sorted(plan.target_weights.items())
                ) or "空仓"
            ),
            "",
            "## 排名前列股票",
            "",
        ]
        lines.extend(
            f"- {index}. {symbol}: {plan.scores[symbol]:.3f}"
            for index, symbol in enumerate(plan.ranked_symbols, start=1)
        )
        lines.extend(["", "## 数据状态", ""])
        lines.extend(f"- {name}: {value}" for name, value in sorted(plan.data_status.items()))
        if plan.llm_comment:
            lines.extend(["", "## 新闻风险摘要", "", plan.llm_comment])
        raw = "\n".join(lines).encode("utf-8")
        if len(raw) > 65536:
            return
        try:
            output = Path(PLANNING_FEEDBACK_PATH)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(raw)
        except OSError:
            pass


__all__ = ["Agent", "Plan", "State"]
