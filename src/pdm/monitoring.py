"""Drift and data-quality monitoring utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index with quantile bins from the reference; missing values form their own bin."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    ref_valid = reference[~np.isnan(reference)]
    edges = np.unique(np.quantile(ref_valid, np.linspace(0, 1, bins + 1))) if len(ref_valid) else np.array([0.0])
    edges[0], edges[-1] = -np.inf, np.inf

    def dist(x: np.ndarray) -> np.ndarray:
        counts = np.r_[np.histogram(x[~np.isnan(x)], edges)[0], np.isnan(x).sum()]
        return np.clip(counts / max(len(x), 1), 1e-4, None)

    e, a = dist(reference), dist(current)
    return float(np.sum((a - e) * np.log(a / e)))


def monthly_psi(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    month = current.date.dt.to_period("M")
    rows = {}
    for m, g in current.groupby(month):
        rows[str(m)] = {c: psi(reference[c].to_numpy(float), g[c].to_numpy(float)) for c in columns}
    return pd.DataFrame(rows).T


def base_sensor_offset(sensors: pd.DataFrame, sensor: str) -> pd.DataFrame:
    """Year-over-year change of each base's monthly median offset vs the whole fleet (same part, same day), in units
    of the part's robust sigma. Comparing with the same month last year cancels climate/seasonal effects, so a jump
    points at a base-specific sensor recalibration or ACMS software change."""
    s = sensors.dropna(subset=[sensor]).copy()
    fleet = s.groupby(["part_number", "date"])[sensor].transform("median")
    scale = s.groupby("part_number")[sensor].transform(lambda x: 1.4826 * (x - x.median()).abs().median())
    s["z"] = (s[sensor] - fleet) / scale
    s["month"] = s.date.dt.to_period("M")
    out = s.groupby(["month", "base"]).z.median().unstack().sort_index()
    out = out.reindex(pd.period_range(out.index.min(), out.index.max(), freq="M"))
    yoy = out - out.shift(12)
    yoy.index = yoy.index.astype(str)
    return yoy.dropna(how="all")
