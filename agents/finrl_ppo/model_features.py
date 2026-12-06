"""Causal price and turnover features shared by training and live planning."""
from __future__ import annotations

import numpy as np
import pandas as pd


FEATURES = (
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "close_ma_5", "close_ma_10", "close_ma_20",
    "volatility_5", "volatility_10", "volatility_20",
    "close_high_10", "close_low_10",
    "volume_ratio_5_20", "amount_ratio_5_20",
    "open_close", "high_low",
)


def panel(bars: pd.DataFrame, adjustments: pd.DataFrame) -> pd.DataFrame:
    """Compute features using rows dated at or before each signal date."""
    if bars.empty:
        return pd.DataFrame(columns=("symbol", "trading_date", *FEATURES))
    frame = bars.copy()
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    frame = frame[frame["symbol"].str.match(r"^(600|601|603|605|000|001|002|003)\d{3}$")]
    frame["trading_date"] = pd.to_datetime(frame["trading_date"])
    for column in ("open", "high", "low", "close", "volume", "amount"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    factors = adjustments[["symbol", "trading_date", "adjustment_factor"]].copy()
    factors["symbol"] = factors["symbol"].astype(str).str.zfill(6)
    factors["trading_date"] = pd.to_datetime(factors["trading_date"])
    factors["adjustment_factor"] = pd.to_numeric(factors["adjustment_factor"], errors="coerce")
    frame = frame.merge(factors, on=["symbol", "trading_date"], how="left", validate="one_to_one")
    frame["adjustment_factor"] = frame["adjustment_factor"].where(frame["adjustment_factor"] > 0, 1.0).fillna(1.0)
    frame = frame.sort_values(["symbol", "trading_date"]).reset_index(drop=True)
    for column in ("open", "high", "low", "close"):
        frame[f"adj_{column}"] = frame[column] * frame["adjustment_factor"]
    grouped = frame.groupby("symbol", sort=False)
    close = frame["adj_close"]
    daily_return = grouped["adj_close"].pct_change(fill_method=None)

    def rolling(column: str, window: int, operation: str) -> pd.Series:
        view = grouped[column].rolling(window, min_periods=window)
        return getattr(view, operation)().reset_index(level=0, drop=True).sort_index()

    for days in (1, 3, 5, 10, 20):
        frame[f"ret_{days}"] = grouped["adj_close"].pct_change(days, fill_method=None)
    for days in (5, 10, 20):
        frame[f"close_ma_{days}"] = close / rolling("adj_close", days, "mean") - 1.0
        frame[f"volatility_{days}"] = daily_return.groupby(frame["symbol"], sort=False).rolling(
            days, min_periods=days
        ).std().reset_index(level=0, drop=True).sort_index()
    frame["close_high_10"] = close / rolling("adj_high", 10, "max") - 1.0
    frame["close_low_10"] = close / rolling("adj_low", 10, "min") - 1.0
    frame["volume_ratio_5_20"] = rolling("volume", 5, "mean") / rolling("volume", 20, "mean") - 1.0
    frame["amount_ratio_5_20"] = rolling("amount", 5, "mean") / rolling("amount", 20, "mean") - 1.0
    frame["open_close"] = frame["adj_close"] / frame["adj_open"] - 1.0
    frame["high_low"] = frame["adj_high"] / frame["adj_low"] - 1.0
    frame["label_end_date"] = grouped["trading_date"].shift(-5)
    frame["label_5"] = grouped["adj_close"].shift(-5) / close - 1.0
    frame["latest_price"] = frame["close"]
    frame["adjusted_price"] = close
    frame["avg_amount_20"] = rolling("amount", 20, "mean")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame[["symbol", "trading_date", *FEATURES, "label_end_date", "label_5",
                  "latest_price", "adjusted_price", "avg_amount_20"]]
