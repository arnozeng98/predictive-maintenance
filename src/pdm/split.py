"""Leakage-aware train/validation/test split.

* Temporal: train < validation < test with embargo gaps, and a row is only used for
  training/validation if its label was already observable at that period's cutoff.
* Aircraft level: a random subset of aircraft is excluded from training and validation
  and only appears in test (plus new deliveries that join during the test period).
* Component level: features are built per installation from past data only; components
  that move between aircraft are tracked by serial, and test metrics are also reported
  for serials never seen in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pdm import config as C


def holdout_aircraft(aircraft: pd.DataFrame, frac: float = C.HOLDOUT_AIRCRAFT_FRAC, seed: int = C.SEED) -> set[str]:
    existing = aircraft.loc[aircraft.in_service_from <= pd.Timestamp(C.TRAIN_END), "aircraft_id"].sort_values()
    rng = np.random.default_rng(seed)
    return set(rng.choice(existing.to_numpy(), size=int(round(frac * len(existing))), replace=False))


def label_known_as_of(df: pd.DataFrame, cum: pd.DataFrame, cutoff: str | pd.Timestamp, horizon: int = C.HORIZON_CYCLES) -> pd.Series:
    """True when the row's label would have been known on `cutoff` (no peeking past the cutoff)."""
    cutoff = pd.Timestamp(cutoff)
    cum_at_cut = cum[cum.date <= cutoff].groupby("aircraft_id").cum_cycles.max()
    cycles_until_cut = df.aircraft_id.map(cum_at_cut) - df.cum_cycles
    positive_known = df.label.eq(1) & (df.removal_date <= cutoff)
    return positive_known | (cycles_until_cut >= horizon)


def make_splits(df: pd.DataFrame, raw: dict[str, pd.DataFrame], cum: pd.DataFrame) -> dict:
    holdout = holdout_aircraft(raw["aircraft"])
    seen_ac = ~df.aircraft_id.isin(holdout) & df.aircraft_id.isin(
        raw["aircraft"].loc[raw["aircraft"].in_service_from <= pd.Timestamp(C.TRAIN_END), "aircraft_id"]
    )
    d = df.date
    train = df[seen_ac & (d <= C.TRAIN_END) & label_known_as_of(df, cum, C.TRAIN_END)]
    val = df[seen_ac & d.between(C.VAL_START, C.VAL_END) & label_known_as_of(df, cum, C.VAL_END)]
    test = df[d.between(C.TEST_START, C.TEST_END) & df.label_observable].copy()

    train_serials = set(train.serial_number)
    test["segment_aircraft"] = np.select(
        [test.aircraft_id.isin(holdout), ~test.aircraft_id.isin(train.aircraft_id)],
        ["holdout_aircraft", "new_delivery"],
        "seen_aircraft",
    )
    test["unseen_serial"] = ~test.serial_number.isin(train_serials)
    return {"train": train.copy(), "val": val.copy(), "test": test, "holdout_aircraft": sorted(holdout)}
