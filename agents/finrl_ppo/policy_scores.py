"""Frozen PPO actor inference without PyTorch in the submitted Agent."""
from __future__ import annotations

import json
import math
from pathlib import Path


POLICY = json.loads(Path(__file__).with_name("policy.json").read_text(encoding="utf-8"))
SYMBOLS = tuple(POLICY["symbols"])
FEATURES = tuple(POLICY["features"])


def target_weights(features: dict[str, tuple[float, float, float]],
                   current_weights: dict[str, float]) -> dict[str, float]:
    rows = [features.get(symbol, (0.0, 0.0, 0.0)) for symbol in SYMBOLS]
    values = [float(row[0]) * 10 for row in rows]
    values += [float(row[1]) * 10 for row in rows]
    values += [float(row[2]) * 10 for row in rows]
    values += [float(current_weights.get(symbol, 0.0)) * 10 for symbol in SYMBOLS]
    for layer in POLICY["layers"]:
        output = [sum(float(weight) * value for weight, value in zip(weights, values)) + float(bias)
                  for weights, bias in zip(layer["weight"], layer["bias"])]
        values = [math.tanh(value) for value in output] if layer["activation"] == "tanh" else output
    clipped = [max(0.0, min(1.0, value)) for value in values]
    denominator = sum(clipped)
    exposure = float(POLICY["exposure"])
    if denominator <= 1e-12:
        return {symbol: exposure / len(SYMBOLS) for symbol in SYMBOLS}
    return {symbol: exposure * value / denominator for symbol, value in zip(SYMBOLS, clipped)}
