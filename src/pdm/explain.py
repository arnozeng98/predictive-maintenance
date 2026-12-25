"""Turn TreeSHAP contributions into maintenance-readable explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pdm.features import CATEGORICAL, FEATURE_DESCRIPTIONS, FEATURES


def _fmt(feature: str, value) -> str:
    if feature in CATEGORICAL or isinstance(value, str):
        return str(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "missing"
    return f"{value:.2f}" if abs(value) < 100 else f"{value:,.0f}"


def top_drivers(contrib: pd.DataFrame, X: pd.DataFrame, k: int = 3) -> pd.Series:
    """Top-k features pushing each row's risk up, e.g. 'Fault messages last 7 days = 6.00 (+1.42)'."""
    c = contrib[FEATURES]
    out = []
    for idx, row in c.iterrows():
        top = row[row > 0].sort_values(ascending=False).head(k)
        out.append("; ".join(f"{FEATURE_DESCRIPTIONS[f]} = {_fmt(f, X.at[idx, f])} (+{v:.2f})" for f, v in top.items()))
    return pd.Series(out, index=c.index)


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    return contrib[FEATURES].abs().mean().sort_values(ascending=False)


def driver_family(feature: str) -> str:
    if feature.split("_")[0] in ("temp", "vibration", "pressure", "current"):
        return "sensor"
    if "fault" in feature or feature in ("troubleshooting_30d", "mel_30d"):
        return "fault/maintenance log"
    if feature in ("sensor_readings_7d", "days_since_reading"):
        return "data availability"
    return "usage/context"
