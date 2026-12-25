import numpy as np
import pandas as pd
import pytest

from pdm import config as C
from pdm.evaluation import apply_alert_cap, operating_point
from pdm.features import FeatureBuilder, window_mean, window_sum, _group_start
from pdm.simulate import FleetSimulator
from pdm.split import make_splits


@pytest.fixture(scope="module")
def built():
    raw = {k: v for k, v in FleetSimulator(seed=7).run().items() if k != "simulation_truth"}
    fb = FeatureBuilder().fit(raw, C.TRAIN_END)
    df = fb.transform(raw)
    return raw, fb, df


def test_window_sum_respects_group_boundaries():
    g = _group_start(np.array(["a", "a", "a", "b", "b"]))
    np.testing.assert_allclose(window_sum(np.array([1, 2, 3, 10, 20]), g, 2), [1, 3, 5, 10, 30])
    lagged = window_sum(np.array([1, 2, 3, 10, 20]), g, 1, lag=1)
    np.testing.assert_allclose(lagged, [np.nan, 1, 2, np.nan, 10])
    np.testing.assert_allclose(window_mean(np.array([1, np.nan, 3, 5, np.nan]), g, 3), [1, 1, 2, 5, 5])


def test_labels_match_removals(built):
    _, _, df = built
    pos = df[df.label.eq(1)]
    assert pos.removal_type.eq("UNSCHEDULED").all()
    assert (pos.cycles_to_removal <= C.HORIZON_CYCLES).all() and (pos.date < pos.removal_date).all()
    assert 0.01 < df.label.mean() < 0.03


def test_features_do_not_use_future_data(built):
    raw, fb, df = built
    cutoff = pd.Timestamp("2024-03-31")
    truncated = {k: v for k, v in raw.items()}
    for name in ("sensor_readings", "fault_codes", "maintenance_actions", "flight_cycles"):
        truncated[name] = raw[name][raw[name].date <= cutoff]
    inst = raw["installations"][raw["installations"].install_date <= cutoff].copy()
    after = inst.removal_date > cutoff
    inst.loc[after, ["removal_date", "removal_type", "removal_reason", "shop_finding"]] = None
    truncated["installations"] = inst
    past = fb.transform(truncated)
    cols = ["faults_7d", "severe_faults_30d", "temp_delta7", "pressure_trend", "cycles_since_install", "prior_unscheduled_removals"]
    a = df[df.date == cutoff].set_index("install_id")[cols]
    b = past[past.date == cutoff].set_index("install_id")[cols]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_dtype=False)


def test_split_prevents_temporal_and_aircraft_leakage(built):
    raw, fb, df = built
    sp = make_splits(df, raw, fb.cumulative_cycles(raw))
    train, val, test = sp["train"], sp["val"], sp["test"]
    assert train.date.max() < val.date.min() and val.date.max() < test.date.min()
    assert not set(sp["holdout_aircraft"]) & (set(train.aircraft_id) | set(val.aircraft_id))
    # No training label depends on a removal that happens after the training cutoff
    assert (train.loc[train.label.eq(1), "removal_date"] <= pd.Timestamp(C.TRAIN_END)).all()
    assert (val.loc[val.label.eq(1), "removal_date"] <= pd.Timestamp(C.VAL_END)).all()


def test_alert_cap_limits_daily_alerts_to_highest_scores():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"] * 40 + ["2025-01-02"] * 40)})
    score = np.r_[np.linspace(0.99, 0.6, 40), np.linspace(0.3, 0.1, 40)]
    alert = apply_alert_cap(df, score, threshold=0.5, max_per_100=5)
    assert alert[:40].sum() == 2 and alert[:2].all()  # 5% of 40 active, top scores kept
    assert alert[40:].sum() == 0  # below threshold: cap never adds alerts


def test_operating_point_counts_alert_budget_and_events():
    df = pd.DataFrame(
        {
            "install_id": ["A", "A", "B", "B"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"] * 2),
            "label": [1, 1, 0, 0],
            "cycles_to_removal": [10.0, 5.0, np.nan, np.nan],
            "removal_date": pd.to_datetime(["2025-01-03"] * 2 + [None] * 2),
            "part_number": ["X"] * 4,
        }
    )
    op = operating_point(df, np.array([0.1, 0.9, 0.2, 0.95]), 0.5)
    assert op["alerts_per_100_mean"] == 50.0
    assert op["event_recall"] == 1.0 and op["median_lead_cycles"] == 5.0
    assert op["false_work_orders"] == 1
