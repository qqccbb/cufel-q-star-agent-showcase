"""A-share 20-day momentum with asymmetric market-breadth risk budgeting."""
from __future__ import annotations

from datetime import date, timedelta
import os
from pathlib import Path
from typing import Literal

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
    buffered_portfolio_weights,
    composite_scores,
    last_closed_session,
    liquidity_candidates,
    main_board_universe,
    momentum_excluding_limit_up,
    portfolio_weights,
    price_features,
    symbols_from_bars,
)
from regime import breadth_on_days, exposure_for_two_days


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
            fields=("symbol", "trading_date", "close", "amount"),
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
        if not price:
            return _fallback_plan(context, "insufficient-price-history")
        eligible_symbols = tuple(symbol for symbol in liquid_symbols if symbol in price)
        signal_mode = os.environ.get("CUFEL_SIGNAL_MODE", "standard")
        if signal_mode == "limitup":
            limits, status["daily_limits"] = _query_frames(
                context,
                resource_id="market.stock.daily_limits",
                fields=("symbol", "trading_date", "up_limit"),
                start_date=history_start,
                end_date=signal_date,
                symbols=liquid_symbols,
            )
            raw_scores = momentum_excluding_limit_up(
                bars, adjustments, limits, eligible_symbols,
            )
            if not raw_scores:
                return _fallback_plan(context, "no-daily-limit-coverage")
            scores = {symbol: score for symbol, score in raw_scores.items() if score > 0.0}
        elif signal_mode == "standard":
            raw_scores = composite_scores(price, {}, {}, eligible_symbols, "momentum_20")
            scores = {
                symbol: score for symbol, score in raw_scores.items()
                if price[symbol].get("momentum_20", 0.0) > 0.0
            }
        else:
            return _fallback_plan(context, "unknown-signal-mode")
        status["signal_mode"] = signal_mode
        status["signal_coverage"] = str(len(raw_scores))

        ranked = tuple(
            sorted(scores, key=lambda symbol: (scores[symbol], symbol), reverse=True)
        )
        plan_ranked = ranked[:PLAN_RANK_LIMIT]
        prior_day = last_closed_session(calendar, signal_date)
        if prior_day is None:
            return _fallback_plan(context, "no-prior-market-session")
        breadth = breadth_on_days(
            bars, adjustments, eligible_symbols, (signal_date, prior_day)
        )
        current_breadth = breadth[signal_date]
        previous_breadth = breadth[prior_day]
        mode = os.environ.get("CUFEL_RISK_MODE", "fixed30")
        exposure = exposure_for_two_days(current_breadth, previous_breadth, mode)
        regime = "normal" if exposure >= 0.50 else "cautious" if exposure >= 0.20 else "defensive"
        status["risk_mode"] = mode
        status["market_breadth"] = f"{current_breadth[0]:.6f}"
        status["previous_breadth"] = f"{previous_breadth[0]:.6f}"
        status["breadth_coverage"] = str(current_breadth[1])
        status["qualified_candidates"] = str(len(scores))
        status["risk_budget"] = f"{exposure:.2f}"

        target_weights = portfolio_weights(scores, price, exposure, TARGET_HOLDINGS)
        exposure = round(sum(target_weights.values()), 6)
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
            regime=regime,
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
        volatilities = dict(getattr(plan, "volatilities", {}) or {})
        latest_prices = dict(getattr(plan, "latest_prices", {}) or {})
        exposure = float(getattr(plan, "total_exposure", 0.0) or 0.0)
        targets = buffered_portfolio_weights(
            ranked_symbols=ranked_symbols,
            volatilities=volatilities,
            latest_prices=latest_prices,
            exposure=exposure,
            current_symbols=tuple(context.account.positions),
            equity=float(context.account.equity),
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
        if not targets and not context.account.positions:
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
            "# A股主板20日动量与市场宽度动态仓位实验",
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
