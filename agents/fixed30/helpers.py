"""Deterministic helpers for the course-compatible reference strategy.

The formal universe is the active Shanghai/Shenzhen main board. Offline SDK
fixtures contain only a few symbols, so every function also supports a small
universe without changing the public Agent contract.
"""
from __future__ import annotations

from datetime import date, timedelta
import math
from statistics import pstdev


MAIN_BOARD_PREFIXES: tuple[str, ...] = (
    "000", "001", "002", "003",  # Shenzhen main board
    "600", "601", "603", "605",  # Shanghai main board
)
LIQUIDITY_POOL_SIZE = 300
TARGET_HOLDINGS = 12
HOLD_RANK_CUTOFF = 25
PLAN_RANK_LIMIT = 30


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _frames(value: object) -> tuple[object, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(frame for frame in value if hasattr(frame, "columns"))
    return (value,) if hasattr(value, "columns") else ()


def _iter_rows(value: object, columns: tuple[str, ...]):
    required = set(columns)
    for frame in _frames(value):
        if not required.issubset(set(frame.columns)):
            continue
        selected = frame.loc[:, list(columns)]
        yield from selected.itertuples(index=False, name=None)


def last_closed_session(calendar_frame: object, cutoff_day: date) -> date | None:
    """Return the last SSE open day strictly before the planning cutoff."""
    best: date | None = None
    for exchange, cal_date, is_open in _iter_rows(
        calendar_frame, ("exchange", "cal_date", "is_open")
    ):
        if str(exchange) != "SSE" or str(is_open) != "1":
            continue
        if type(cal_date) is not date or cal_date >= cutoff_day:
            continue
        if best is None or cal_date > best:
            best = cal_date
    return best


def is_main_board_symbol(symbol: str) -> bool:
    return (
        len(symbol) == 6
        and symbol.isascii()
        and symbol.isdigit()
        and symbol.startswith(MAIN_BOARD_PREFIXES)
    )


def _is_risk_name(name: str) -> bool:
    normalized = name.upper().replace("＊", "*").strip()
    return normalized.startswith("ST") or normalized.startswith("*ST") or "退" in normalized


def main_board_universe(
    securities_frame: object,
    signal_date: date,
    minimum_listing_days: int = 180,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Build the point-in-time active main-board universe from security master data."""
    symbols: list[str] = []
    names: dict[str, str] = {}
    latest_start = signal_date - timedelta(days=minimum_listing_days)
    for raw_symbol, _exchange, raw_name, listing_start, listing_end in _iter_rows(
        securities_frame,
        ("symbol", "exchange", "name", "listing_start_date", "listing_end_date"),
    ):
        symbol = str(raw_symbol)
        name = str(raw_name)
        if not is_main_board_symbol(symbol) or _is_risk_name(name):
            continue
        if type(listing_start) is date and listing_start > latest_start:
            continue
        if type(listing_end) is date and listing_end <= signal_date:
            continue
        symbols.append(symbol)
        names[symbol] = name
    return tuple(sorted(set(symbols))), names


def symbols_from_bars(bars_frame: object) -> tuple[str, ...]:
    symbols = {
        str(raw_symbol)
        for (raw_symbol,) in _iter_rows(bars_frame, ("symbol",))
        if is_main_board_symbol(str(raw_symbol))
    }
    return tuple(sorted(symbols))


def _dated_values(
    frame: object,
    value_column: str,
    allowed_symbols: set[str] | None = None,
) -> dict[str, list[tuple[date, float]]]:
    values: dict[str, list[tuple[date, float]]] = {}
    for raw_symbol, raw_day, raw_value in _iter_rows(
        frame, ("symbol", "trading_date", value_column)
    ):
        symbol = str(raw_symbol)
        if allowed_symbols is not None and symbol not in allowed_symbols:
            continue
        value = safe_float(raw_value)
        if type(raw_day) is not date or value is None:
            continue
        values.setdefault(symbol, []).append((raw_day, value))
    for rows in values.values():
        rows.sort(key=lambda item: item[0])
    return values


def liquidity_candidates(
    bars_frame: object,
    active_symbols: tuple[str, ...],
    limit: int = LIQUIDITY_POOL_SIZE,
) -> tuple[str, ...]:
    """Keep liquid symbols using the latest 20 valid daily turnover observations."""
    allowed = set(active_symbols)
    amounts = _dated_values(bars_frame, "amount", allowed)
    minimum_observations = 15 if len(allowed) >= 50 else 2
    ranked: list[tuple[float, str]] = []
    for symbol in allowed:
        recent = [value for _, value in amounts.get(symbol, [])[-20:] if value > 0]
        if len(recent) < minimum_observations:
            continue
        ranked.append((sum(recent) / len(recent), symbol))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(symbol for _, symbol in ranked[:limit])


def _momentum(closes: list[float], lookback: int) -> float | None:
    if len(closes) < 2 or closes[-1] <= 0:
        return None
    index = max(0, len(closes) - 1 - lookback)
    base = closes[index]
    return closes[-1] / base - 1.0 if base > 0 else None


def _annualized_volatility(closes: list[float], lookback: int = 20) -> float | None:
    if len(closes) < 3:
        return None
    window = closes[-(lookback + 1):]
    returns = [
        window[index] / window[index - 1] - 1.0
        for index in range(1, len(window))
        if window[index - 1] > 0
    ]
    if len(returns) < 2:
        return None
    return pstdev(returns) * math.sqrt(252.0)


def price_features(
    bars_frame: object,
    adjustment_frame: object,
    symbols: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Create adjusted-price momentum, volatility, breadth and liquidity features."""
    allowed = set(symbols)
    closes = _dated_values(bars_frame, "close", allowed)
    amounts = _dated_values(bars_frame, "amount", allowed)
    factors = _dated_values(adjustment_frame, "adjustment_factor", allowed)
    factor_maps = {
        symbol: {day: value for day, value in rows if value > 0}
        for symbol, rows in factors.items()
    }
    minimum_history = 61 if len(symbols) >= 50 else 2
    features: dict[str, dict[str, float]] = {}
    for symbol in symbols:
        adjusted: list[float] = []
        factor_map = factor_maps.get(symbol, {})
        raw_rows = closes.get(symbol, [])
        for day, raw_close in raw_rows:
            if raw_close <= 0:
                continue
            factor = factor_map.get(day, 1.0)
            adjusted.append(raw_close * factor if factor > 0 else raw_close)
        if len(adjusted) < minimum_history:
            continue
        item: dict[str, float] = {
            "history_days": float(len(adjusted)),
            "latest_price": raw_rows[-1][1],
        }
        momentum_20 = _momentum(adjusted, 20)
        momentum_60 = _momentum(adjusted, 60)
        volatility_20 = _annualized_volatility(adjusted, 20)
        if momentum_20 is not None:
            item["momentum_20"] = momentum_20
        if momentum_60 is not None:
            item["momentum_60"] = momentum_60
        if volatility_20 is not None:
            item["volatility_20"] = volatility_20
        if len(adjusted) >= 60:
            moving_average = sum(adjusted[-60:]) / 60
            item["above_ma60"] = 1.0 if adjusted[-1] > moving_average else 0.0
        recent_amounts = [value for _, value in amounts.get(symbol, [])[-20:] if value >= 0]
        if recent_amounts:
            item["average_amount_20"] = sum(recent_amounts) / len(recent_amounts)
        features[symbol] = item
    return features


def momentum_excluding_limit_up(
    bars_frame: object,
    adjustment_frame: object,
    limits_frame: object,
    symbols: tuple[str, ...],
) -> dict[str, float]:
    """Twenty-session adjusted momentum, omitting limit-up day and next return.

    Missing limit records make a symbol ineligible rather than silently giving
    it the uncorrected score. The limit comparison uses the raw closing price.
    """
    allowed = set(symbols)
    closes = _dated_values(bars_frame, "close", allowed)
    factors = _dated_values(adjustment_frame, "adjustment_factor", allowed)
    limits = _dated_values(limits_frame, "up_limit", allowed)
    factor_map = {symbol: dict(rows) for symbol, rows in factors.items()}
    limit_map = {symbol: dict(rows) for symbol, rows in limits.items()}
    scores: dict[str, float] = {}
    for symbol in symbols:
        history = closes.get(symbol, [])
        if len(history) < 21:
            continue
        window = history[-21:]
        if any(day not in limit_map.get(symbol, {}) for day, _ in window):
            continue
        adjusted = [
            close * factor_map.get(symbol, {}).get(day, 1.0)
            for day, close in window
        ]
        if any(value <= 0 for value in adjusted):
            continue
        prior_hit = False
        if len(history) > 21:
            prior_day, prior_close = history[-22]
            prior_limit = limit_map.get(symbol, {}).get(prior_day)
            prior_hit = prior_limit is not None and prior_close >= prior_limit - 0.005
        product = 1.0
        for index in range(1, 21):
            day, close = window[index]
            limit = limit_map[symbol][day]
            hit = limit > 0 and close >= limit - 0.005
            if not (hit or prior_hit):
                product *= adjusted[index] / adjusted[index - 1]
            prior_hit = hit
        scores[symbol] = product - 1.0
    return scores


def moneyflow_features(
    flow_frame: object,
    bars_frame: object,
    symbols: tuple[str, ...],
) -> dict[str, float]:
    """Five-day net flow divided by five-day turnover to improve comparability."""
    allowed = set(symbols)
    flows = _dated_values(flow_frame, "net_mf_amount", allowed)
    amounts = _dated_values(bars_frame, "amount", allowed)
    values: dict[str, float] = {}
    for symbol in symbols:
        recent_flow = [value for _, value in flows.get(symbol, [])[-5:]]
        recent_amount = [value for _, value in amounts.get(symbol, [])[-5:] if value >= 0]
        denominator = sum(recent_amount)
        if recent_flow and denominator > 0:
            values[symbol] = sum(recent_flow) / denominator
    return values


def margin_features(frame: object, symbols: tuple[str, ...]) -> dict[str, float]:
    allowed = set(symbols)
    balances = _dated_values(frame, "rzye", allowed)
    values: dict[str, float] = {}
    for symbol in symbols:
        rows = [value for _, value in balances.get(symbol, []) if value >= 0]
        if len(rows) >= 2:
            base = rows[max(0, len(rows) - 6)]
            values[symbol] = rows[-1] / base - 1.0 if base > 0 else 0.0
    return values


def _ranks(values: dict[str, float], higher_is_better: bool) -> dict[str, float]:
    """Map a cross-section to [0, 1] ranks with deterministic tie breaking."""
    clean = {symbol: value for symbol, value in values.items() if math.isfinite(value)}
    ordered = sorted(
        clean,
        key=lambda symbol: (clean[symbol], symbol),
        reverse=higher_is_better,
    )
    if not ordered:
        return {}
    if len(ordered) == 1:
        return {ordered[0]: 0.5}
    return {
        symbol: 1.0 - index / (len(ordered) - 1)
        for index, symbol in enumerate(ordered)
    }


def composite_scores(
    price: dict[str, dict[str, float]],
    moneyflow: dict[str, float],
    margin: dict[str, float],
    symbols: tuple[str, ...],
    mode: str = "combined",
) -> dict[str, float]:
    """Qlib-style cross-sectional score built from interpretable factors."""
    momentum_20 = _ranks(
        {s: price[s]["momentum_20"] for s in price if "momentum_20" in price[s]}, True
    )
    momentum_60 = _ranks(
        {s: price[s]["momentum_60"] for s in price if "momentum_60" in price[s]}, True
    )
    low_volatility = _ranks(
        {s: price[s]["volatility_20"] for s in price if "volatility_20" in price[s]}, False
    )
    positive_flow = _ranks(moneyflow, True)
    margin_trend = _ranks(margin, True)

    single = {
        "momentum_20": momentum_20,
        "momentum_60": momentum_60,
        "low_volatility": low_volatility,
        "positive_flow": positive_flow,
        "margin_trend": margin_trend,
    }
    if mode not in single and mode != "combined":
        raise ValueError(f"Unknown factor mode: {mode}")
    scores: dict[str, float] = {}
    for symbol in symbols:
        if symbol not in price:
            continue
        if mode == "combined":
            score = (
                0.35 * momentum_20.get(symbol, 0.5)
                + 0.15 * momentum_60.get(symbol, 0.5)
                + 0.25 * low_volatility.get(symbol, 0.5)
                + 0.15 * positive_flow.get(symbol, 0.5)
                + 0.10 * margin_trend.get(symbol, 0.5)
            )
        else:
            # Missing factor coverage ranks last, never as a neutral winner.
            score = single[mode].get(symbol, -1.0)
        scores[symbol] = round(score, 6)
    return scores


def regime_and_exposure(price: dict[str, dict[str, float]]) -> tuple[str, float]:
    breadth_values = [
        item["above_ma60"] for item in price.values() if "above_ma60" in item
    ]
    volatilities = [
        item["volatility_20"] for item in price.values() if "volatility_20" in item
    ]
    mean_volatility = sum(volatilities) / len(volatilities) if volatilities else 1.0
    if len(breadth_values) >= 10:
        breadth = sum(breadth_values) / len(breadth_values)
        if breadth < 0.40 or mean_volatility >= 0.55:
            return "defensive", 0.30
        if breadth < 0.60 or mean_volatility >= 0.40:
            return "cautious", 0.50
        return "normal", 0.70

    # Small deterministic fallback for selfcheck/daycheck fixtures.
    momentums = [item["momentum_20"] for item in price.values() if "momentum_20" in item]
    mean_momentum = sum(momentums) / len(momentums) if momentums else 0.0
    if mean_momentum <= -0.03 or mean_volatility >= 0.50:
        return "defensive", 0.30
    if mean_momentum < 0.0 or mean_volatility >= 0.35:
        return "cautious", 0.50
    return "normal", 0.70


def allocate_weights(
    selected: tuple[str, ...],
    volatilities: dict[str, float],
    exposure: float,
    broad_universe_cap: float = 0.12,
) -> dict[str, float]:
    """Allocate inverse-volatility weights under a concentration cap."""
    if not selected or exposure <= 0:
        return {}
    exposure = clamp(exposure, 0.0, 1.0)
    max_weight = min(0.40, max(broad_universe_cap, exposure / len(selected)))
    risk_units = {
        symbol: 1.0 / max(volatilities.get(symbol, 0.30), 0.10)
        for symbol in selected
    }
    remaining = min(exposure, max_weight * len(selected))
    weights = {symbol: 0.0 for symbol in selected}
    active = set(selected)
    while active and remaining > 1e-9:
        denominator = sum(risk_units[symbol] for symbol in active)
        capped: list[str] = []
        for symbol in sorted(active):
            proposed = remaining * risk_units[symbol] / denominator
            capacity = max_weight - weights[symbol]
            if proposed >= capacity - 1e-12:
                weights[symbol] += capacity
                remaining -= capacity
                capped.append(symbol)
        if capped:
            active.difference_update(capped)
            continue
        for symbol in active:
            weights[symbol] += remaining * risk_units[symbol] / denominator
        remaining = 0.0
    return {
        symbol: round(weight, 6)
        for symbol, weight in weights.items()
        if weight > 1e-9
    }


def portfolio_weights(
    scores: dict[str, float],
    price: dict[str, dict[str, float]],
    exposure: float,
    max_holdings: int = TARGET_HOLDINGS,
) -> dict[str, float]:
    ranked = sorted(scores, key=lambda symbol: (scores[symbol], symbol), reverse=True)
    selected = tuple(ranked[:max_holdings])
    volatilities = {
        symbol: price.get(symbol, {}).get("volatility_20", 0.30)
        for symbol in selected
    }
    return allocate_weights(selected, volatilities, exposure)


def buffered_portfolio_weights(
    ranked_symbols: tuple[str, ...],
    volatilities: dict[str, float],
    latest_prices: dict[str, float],
    exposure: float,
    current_symbols: tuple[str, ...],
    equity: float,
    max_holdings: int = TARGET_HOLDINGS,
    hold_rank_cutoff: int = HOLD_RANK_CUTOFF,
) -> dict[str, float]:
    """Retain ranked incumbents and remove targets that cannot buy one board lot."""
    rank = {symbol: index for index, symbol in enumerate(ranked_symbols)}
    hold_set = set(ranked_symbols[:hold_rank_cutoff])
    incumbents = sorted(
        (symbol for symbol in current_symbols if symbol in hold_set),
        key=lambda symbol: rank[symbol],
    )
    excluded: set[str] = set()
    while True:
        selected = [symbol for symbol in incumbents if symbol not in excluded][:max_holdings]
        for symbol in ranked_symbols:
            if len(selected) >= max_holdings:
                break
            if symbol not in selected and symbol not in excluded:
                selected.append(symbol)
        if not selected:
            return {}
        weights = allocate_weights(tuple(selected), volatilities, exposure)
        infeasible: list[str] = []
        for symbol in selected:
            price = latest_prices.get(symbol)
            if equity <= 0 or price is None or price <= 0:
                continue
            one_lot_weight = 100.0 * price / equity
            if weights.get(symbol, 0.0) + 1e-9 < 1.05 * one_lot_weight:
                infeasible.append(symbol)
        if not infeasible:
            return weights
        excluded.update(infeasible)


def relevant_headlines(
    news_frame: object,
    symbols: tuple[str, ...],
    names: dict[str, str],
    limit: int = 12,
) -> list[str]:
    """Select company-linked headlines, with a small market-wide fallback."""
    terms = [term for symbol in symbols for term in (symbol, names.get(symbol, "")) if term]
    matched: list[str] = []
    fallback: list[str] = []
    for (raw_title,) in _iter_rows(news_frame, ("title",)):
        title = str(raw_title).strip()[:180]
        if not title:
            continue
        if any(term in title for term in terms):
            matched.append(title)
        elif len(fallback) < 3:
            fallback.append(title)
    return (matched + fallback)[:limit]


__all__ = [
    "HOLD_RANK_CUTOFF",
    "LIQUIDITY_POOL_SIZE",
    "PLAN_RANK_LIMIT",
    "TARGET_HOLDINGS",
    "allocate_weights",
    "buffered_portfolio_weights",
    "clamp",
    "composite_scores",
    "is_main_board_symbol",
    "last_closed_session",
    "liquidity_candidates",
    "main_board_universe",
    "margin_features",
    "moneyflow_features",
    "portfolio_weights",
    "price_features",
    "regime_and_exposure",
    "relevant_headlines",
    "symbols_from_bars",
]
