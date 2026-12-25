"""Operational metrics: alert budget, event-level recall, threshold selection and MRO cost."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pdm import config as C


def alerts_per_100(df: pd.DataFrame, alert: np.ndarray) -> pd.Series:
    """Daily alerts per 100 active (installed, scored) components. Partial days at split boundaries, where the
    label-observability filter leaves less than half of the usual fleet, are excluded."""
    g = pd.Series(alert, index=df.index).groupby(df.date)
    n = g.size()
    return (g.mean() * 100)[n >= 0.5 * n.median()]


def event_table(df: pd.DataFrame, alert: np.ndarray) -> pd.DataFrame:
    """One row per unscheduled removal with at least one scored snapshot inside its 30-cycle window."""
    pos = df.assign(alert=alert)[df.label.eq(1)]
    first_alert = pos[pos.alert].groupby("install_id").cycles_to_removal.max()
    ev = pos.groupby("install_id").agg(
        removal_date=("removal_date", "first"), part_number=("part_number", "first"), n_snapshots=("date", "size")
    )
    ev["detected"] = ev.index.isin(first_alert.index)
    ev["lead_cycles"] = first_alert.reindex(ev.index)
    return ev


def new_alerts(df: pd.DataFrame, alert: np.ndarray) -> pd.Series:
    """An alert opens a work order only when the component was not already alerted the previous day."""
    a = pd.Series(alert, index=df.index)
    order = df.sort_values(["install_id", "date"]).index
    prev = a.loc[order].groupby(df.loc[order, "install_id"]).shift(fill_value=False)
    return (a.loc[order] & ~prev).reindex(df.index)


def apply_alert_cap(df: pd.DataFrame, score: np.ndarray, threshold: float,
                    max_per_100: float = C.MAX_ALERTS_PER_100) -> np.ndarray:
    """Alert = score above threshold, but never more than `max_per_100` per 100 active components on a day
    (highest scores win). Protects the MCC's daily capacity if the score distribution shifts."""
    s = pd.Series(score, index=df.index)
    rank = s.groupby(df.date).rank(ascending=False, method="first")
    cap = np.floor(df.groupby("date").date.transform("size") * max_per_100 / 100)
    return ((s >= threshold) & (rank <= cap)).to_numpy()


def operating_point(df: pd.DataFrame, score: np.ndarray, threshold: float) -> dict:
    alert = score >= threshold
    y = df.label.to_numpy()
    daily = alerts_per_100(df, alert)
    ev = event_table(df, alert)
    wo = new_alerts(df, alert)
    # Work orders on components that are not removed within the horizon are false alerts, unless the component is
    # removed shortly after (31-90 cycles): those are early warnings that still let the removal be planned.
    early = wo & df.label.eq(0) & (df.cycles_to_removal <= 3 * C.HORIZON_CYCLES)
    false_wo = int((wo & df.label.eq(0) & ~early).sum())
    caught, missed = int(ev.detected.sum()), int((~ev.detected).sum())
    cost_model = caught * C.COST_PLANNED_REMOVAL + missed * C.COST_UNSCHEDULED_REMOVAL + false_wo * C.COST_FALSE_ALERT
    cost_none = len(ev) * C.COST_UNSCHEDULED_REMOVAL
    tp = int((alert & (y == 1)).sum())
    return dict(
        threshold=float(threshold),
        alerts_per_100_mean=float(daily.mean()),
        alerts_per_100_p95=float(daily.quantile(0.95)),
        alerts_per_100_max=float(daily.max()),
        event_recall=float(ev.detected.mean()) if len(ev) else float("nan"),
        events=int(len(ev)),
        events_detected=caught,
        median_lead_cycles=float(ev.lead_cycles.median()) if caught else float("nan"),
        snapshot_recall=float(tp / max(y.sum(), 1)),
        snapshot_precision=float(tp / max(alert.sum(), 1)),
        work_orders=int(wo.sum()),
        early_warning_work_orders=int(early.sum()),
        false_work_orders=false_wo,
        cost_with_model=float(cost_model),
        cost_without_model=float(cost_none),
        net_saving=float(cost_none - cost_model),
    )


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return dict(pr_auc=float(average_precision_score(y, score)), roc_auc=float(roc_auc_score(y, score)), prevalence=float(np.mean(y)))


def threshold_curve(df: pd.DataFrame, score: np.ndarray, n: int = 60) -> pd.DataFrame:
    qs = np.unique(np.quantile(score, np.linspace(0.85, 0.995, n)))
    return pd.DataFrame([operating_point(df, score, t) for t in qs])


def select_threshold(
    df: pd.DataFrame,
    score: np.ndarray,
    max_alerts: float = C.MAX_ALERTS_PER_100,
    target_recall: float = C.TARGET_RECALL,
    safety_margin: float = 0.9,
) -> tuple[float, pd.DataFrame]:
    """Pick the lowest-cost threshold that keeps the alert budget (with a safety margin for drift)
    and meets the recall target on validation; fall back to the highest-recall feasible threshold."""
    curve = threshold_curve(df, score)
    budget_ok = curve.alerts_per_100_mean <= max_alerts * safety_margin
    feasible = curve[budget_ok & (curve.event_recall >= target_recall)]
    if len(feasible):
        best = feasible.loc[feasible.cost_with_model.idxmin()]
    else:
        best = curve[budget_ok].sort_values("event_recall").iloc[-1]
    return float(best.threshold), curve
