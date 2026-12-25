"""Daily batch scoring: risk score, alert flag and top reasons for every active component on a date.

    python -m pdm.score --date 2025-06-30 --out risk_list.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from pdm.config import ARTIFACT_DIR, RAW_DIR
from pdm.data import load_raw
from pdm.evaluation import apply_alert_cap
from pdm.explain import top_drivers


def score_date(raw: dict[str, pd.DataFrame], bundle: dict, date: str | pd.Timestamp) -> pd.DataFrame:
    date = pd.Timestamp(date)
    feats = bundle["feature_builder"].transform(raw)
    day = feats[feats.date == date].copy()
    if day.empty:
        raise ValueError(f"No active components on {date.date()}")
    model = bundle["model"]
    day["risk_score"] = model.predict_proba(day)[:, 1]
    day["alert"] = apply_alert_cap(day, day.risk_score.to_numpy(), bundle["threshold"])
    day["top_drivers"] = top_drivers(model.contributions(day), day)
    cols = ["date", "aircraft_id", "position", "part_number", "serial_number", "risk_score", "alert", "top_drivers"]
    return day.sort_values("risk_score", ascending=False)[cols].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score all active components for one day.")
    parser.add_argument("--date", required=True)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--model", type=Path, default=ARTIFACT_DIR / "model.joblib")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = score_date(load_raw(args.raw), joblib.load(args.model), args.date)
    if args.out:
        out.to_csv(args.out, index=False, float_format="%.4f")
    n = len(out)
    print(f"{n} active components, {int(out.alert.sum())} alerts ({100 * out.alert.mean():.1f} per 100)")
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
