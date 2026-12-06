"""LightGBM tree inference without training dependencies in the course Agent."""
from __future__ import annotations

import json
import math
from pathlib import Path

from model_features import FEATURES


MODEL = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
if tuple(MODEL["feature_names"]) != FEATURES:
    raise ValueError("Model feature names do not match the feature pipeline")
TREES = tuple(item["tree_structure"] for item in MODEL["tree_info"])


def score(row: dict[str, float]) -> float:
    values = [float(row[name]) if row.get(name) is not None else math.nan for name in FEATURES]
    result = 0.0
    for tree in TREES:
        node = tree
        while "leaf_value" not in node:
            value = values[node["split_feature"]]
            if not math.isfinite(value):
                go_left = bool(node["default_left"])
            elif node["decision_type"] == "<=":
                go_left = value <= float(node["threshold"])
            else:
                raise ValueError("Unsupported LightGBM split type")
            node = node["left_child"] if go_left else node["right_child"]
        result += float(node["leaf_value"])
    return result
