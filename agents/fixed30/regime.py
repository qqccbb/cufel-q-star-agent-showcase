"""Market-breadth exposure rule using only completed daily bars."""
from __future__ import annotations

from datetime import date

from helpers import _dated_values


def breadth_on_days(
    bars: object,
    adjustments: object,
    symbols: tuple[str, ...],
    days: tuple[date, date],
) -> dict[date, tuple[float, int]]:
    """Return breadth and coverage for two already-closed market sessions."""
    allowed = set(symbols)
    closes = _dated_values(bars, "close", allowed)
    factors = _dated_values(adjustments, "adjustment_factor", allowed)
    factor_maps = {
        symbol: {day: value for day, value in rows if value > 0}
        for symbol, rows in factors.items()
    }
    counts = {day: [0, 0] for day in days}  # above MA60, valid coverage
    for symbol in symbols:
        factor_map = factor_maps.get(symbol, {})
        history = [
            (day, close * factor_map.get(day, 1.0))
            for day, close in closes.get(symbol, []) if close > 0
        ]
        for target in days:
            recent = [adjusted for day, adjusted in history if day <= target][-60:]
            if len(recent) < 60 or not any(day == target for day, _ in history):
                continue
            counts[target][1] += 1
            counts[target][0] += int(recent[-1] > sum(recent) / 60.0)
    return {
        day: (above / valid if valid else 0.0, valid)
        for day, (above, valid) in counts.items()
    }


def exposure_tier(breadth: float, coverage: int) -> float:
    if coverage < 10:
        return 0.0
    if breadth >= 0.60:
        return 0.70
    if breadth >= 0.40:
        return 0.50
    if breadth >= 0.25:
        return 0.20
    if breadth >= 0.15:
        return 0.10
    return 0.0


def exposure_for_two_days(
    current: tuple[float, int], previous: tuple[float, int], mode: str
) -> float:
    """Cut risk immediately; raise it after two closed sessions in a tier."""
    if mode == "fixed30":
        return 0.30
    if mode in ("stress", "bull", "combined"):
        current_breadth, current_coverage = current
        previous_breadth, previous_coverage = previous
        if min(current_coverage, previous_coverage) < 10:
            return 0.0
        # De-risk below 25% breadth. Re-entry requires two closed sessions
        # at or above 25%; the rule needs no persisted state.
        if mode in ("stress", "combined"):
            if min(current_breadth, previous_breadth) < 0.25:
                return 0.10
        if mode in ("bull", "combined"):
            if current_breadth >= 0.60 and previous_breadth >= 0.60:
                return 0.50
        return 0.30
    if mode != "adaptive":
        raise ValueError(f"Unknown exposure mode: {mode}")
    return min(exposure_tier(*current), exposure_tier(*previous))
