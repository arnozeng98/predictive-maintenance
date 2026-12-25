"""Snapshot construction, labelling and point-in-time feature engineering.

One row = one installed component at the end of one calendar day. Every feature is
computed only from data dated on or before the snapshot date, and statistics used for
cleaning/normalisation are fitted on the training period only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pdm.config import HORIZON_CYCLES

SENSORS = ["temp", "vibration", "pressure", "current"]
SENTINEL = -9999.0
OUTLIER_MADS = 12.0
BASELINE_READINGS = 20
CATEGORICAL = ["part_number", "aircraft_type", "climate_zone"]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "part_number": "Part number",
    "aircraft_type": "Aircraft type",
    "climate_zone": "Operating climate",
    "aircraft_age_years": "Aircraft age (years)",
    "cycles_since_install": "Cycles since installation",
    "days_since_install": "Days since installation",
    "csn": "Cycles since new",
    "cso": "Cycles since overhaul",
    "prior_installs": "Previous installations of this serial",
    "prior_unscheduled_removals": "Previous unscheduled removals of this serial",
    "prior_nff_removals": "Previous no-fault-found removals of this serial",
    "cycles_7d": "Aircraft cycles last 7 days",
    "cycles_30d": "Aircraft cycles last 30 days",
    "faults_3d": "Fault messages last 3 days",
    "faults_7d": "Fault messages last 7 days",
    "faults_30d": "Fault messages last 30 days",
    "severe_faults_7d": "Severe (level 2-3) faults last 7 days",
    "severe_faults_30d": "Severe (level 2-3) faults last 30 days",
    "days_since_fault": "Days since last fault message",
    "troubleshooting_30d": "Troubleshooting actions last 30 days",
    "mel_30d": "MEL deferrals last 30 days",
    "sensor_readings_7d": "Sensor readings received last 7 days",
    "days_since_reading": "Days since last sensor reading",
}
for _s in SENSORS:
    FEATURE_DESCRIPTIONS.update(
        {
            f"{_s}_dev3": f"{_s} vs fleet peers, 3-day mean (sigma)",
            f"{_s}_dev7": f"{_s} vs fleet peers, 7-day mean (sigma)",
            f"{_s}_delta7": f"{_s} shift from own post-install baseline (sigma)",
            f"{_s}_trend": f"{_s} 7-day trend (sigma/week)",
        }
    )
NUMERIC = [f for f in FEATURE_DESCRIPTIONS if f not in CATEGORICAL]
FEATURES = CATEGORICAL + NUMERIC


# --------------------------------------------------------------------- helpers
def _group_start(keys: np.ndarray) -> np.ndarray:
    """Index of the first row of each row's (contiguous, sorted) group."""
    new = np.r_[True, keys[1:] != keys[:-1]]
    return np.maximum.accumulate(np.where(new, np.arange(len(keys)), 0))


def window_sum(x: np.ndarray, gstart: np.ndarray, window: int, lag: int = 0) -> np.ndarray:
    """Sum of x over rows [i-lag-window+1, i-lag] within the group; NaN when the window is empty."""
    x = np.nan_to_num(np.asarray(x, dtype=float))
    cs = np.r_[0.0, np.cumsum(x)]
    i = np.arange(len(x))
    hi = i - lag
    lo = np.maximum(hi - window + 1, gstart)
    out = cs[np.maximum(hi + 1, 0)] - cs[lo]
    return np.where(hi >= gstart, out, np.nan)


def window_mean(x: np.ndarray, gstart: np.ndarray, window: int, lag: int = 0) -> np.ndarray:
    valid = ~np.isnan(x)
    n = window_sum(valid, gstart, window, lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, window_sum(np.where(valid, x, 0), gstart, window, lag) / n, np.nan)


def group_cumsum(x: np.ndarray, gstart: np.ndarray) -> np.ndarray:
    cs = np.cumsum(np.nan_to_num(np.asarray(x, dtype=float)))
    return cs - np.r_[0.0, cs][gstart]


def _mad(x: pd.Series) -> float:
    return float(1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))))


# ------------------------------------------------------------------- builder
class FeatureBuilder:
    """Fits cleaning/normalisation statistics on the training period and builds snapshot features."""

    def __init__(self, horizon: int = HORIZON_CYCLES):
        self.horizon = horizon
        self.bounds: dict[tuple[str, str], tuple[float, float]] = {}
        self.scales: dict[tuple[str, str], float] = {}
        self.fit_end: pd.Timestamp | None = None

    # ---------------------------------------------------------- cleaning
    @staticmethod
    def _sensor_frame(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
        s = raw["sensor_readings"].merge(
            raw["components"][["serial_number", "part_number"]], on="serial_number", how="left"
        ).merge(raw["aircraft"][["aircraft_id", "base"]], on="aircraft_id", how="left")
        s[SENSORS] = s[SENSORS].replace(SENTINEL, np.nan)
        return s

    def _apply_bounds(self, s: pd.DataFrame) -> pd.DataFrame:
        for (pn, sensor), (lo, hi) in self.bounds.items():
            m = s.part_number.eq(pn)
            v = s.loc[m, sensor]
            s.loc[m, sensor] = v.where(v.between(lo, hi))
        return s

    @staticmethod
    def _peer_residual(s: pd.DataFrame) -> pd.DataFrame:
        # Same part number, same base, same day: removes ambient/seasonal effects and base-wide sensor recalibrations.
        for sensor in SENSORS:
            peer = s.groupby(["part_number", "base", "date"])[sensor].transform("median")
            s[f"r_{sensor}"] = s[sensor] - peer
        return s

    def fit(self, raw: dict[str, pd.DataFrame], fit_end: str | pd.Timestamp) -> "FeatureBuilder":
        self.fit_end = pd.Timestamp(fit_end)
        s = self._sensor_frame(raw)
        s = s[s.date <= self.fit_end]
        for (pn, sensor), v in s.melt(["part_number"], SENSORS).groupby(["part_number", "variable"])["value"]:
            med, mad = float(v.median()), _mad(v)
            self.bounds[(pn, sensor)] = (med - OUTLIER_MADS * mad, med + OUTLIER_MADS * mad)
        s = self._peer_residual(self._apply_bounds(s))
        for pn, g in s.groupby("part_number"):
            for sensor in SENSORS:
                scale = _mad(g[f"r_{sensor}"].dropna()) if g[f"r_{sensor}"].notna().any() else np.nan
                self.scales[(pn, sensor)] = scale if scale and scale > 0 else 1.0
        return self

    def clean_sensors(self, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
        s = self._peer_residual(self._apply_bounds(self._sensor_frame(raw)))
        for sensor in SENSORS:
            scale = s.part_number.map(lambda pn, sensor=sensor: self.scales.get((pn, sensor), 1.0))
            s[f"r_{sensor}"] = s[f"r_{sensor}"] / scale
        return s

    # --------------------------------------------------------- snapshots
    @staticmethod
    def cumulative_cycles(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
        fc = raw["flight_cycles"].sort_values(["aircraft_id", "date"]).copy()
        fc["cum_cycles"] = fc.groupby("aircraft_id").flight_cycles.cumsum()
        return fc[["aircraft_id", "date", "flight_cycles", "cum_cycles"]]

    def snapshots(self, raw: dict[str, pd.DataFrame], cum: pd.DataFrame) -> pd.DataFrame:
        inst = raw["installations"].merge(
            raw["aircraft"][["aircraft_id", "in_service_from"]], on="aircraft_id", how="left"
        )
        data_start = raw["flight_cycles"].date.min()
        data_end = raw["flight_cycles"].date.max()
        start = inst[["install_date", "in_service_from"]].max(axis=1).clip(lower=data_start)
        end = (inst.removal_date - pd.Timedelta(days=1)).fillna(data_end)
        n = ((end - start).dt.days + 1).clip(lower=0).to_numpy()
        snap = inst.loc[inst.index.repeat(n)].reset_index(drop=True)
        offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        snap["date"] = np.repeat(start.to_numpy(), n) + pd.to_timedelta(offset, unit="D")
        snap = snap.merge(cum, on=["aircraft_id", "date"], how="left")

        # Cycles at removal and at installation (on the same aircraft)
        cum_idx = cum.set_index(["aircraft_id", "date"]).cum_cycles
        rem_key = pd.MultiIndex.from_arrays([snap.aircraft_id, snap.removal_date])
        snap["cum_at_removal"] = cum_idx.reindex(rem_key).to_numpy()
        ins_key = pd.MultiIndex.from_arrays([snap.aircraft_id, snap.install_date])
        cum_at_install = cum_idx.reindex(ins_key).to_numpy()
        # Installations that pre-date the data: extrapolate with the aircraft's early utilisation.
        early_util = (
            cum[cum.date < data_start + pd.Timedelta(days=90)].groupby("aircraft_id").flight_cycles.mean()
        )
        pre_days = (data_start - snap.install_date).dt.days.clip(lower=0)
        est = -pre_days * snap.aircraft_id.map(early_util).fillna(5.0)
        snap["cum_at_install"] = np.where(np.isnan(cum_at_install), est, cum_at_install)

        end_cum = cum.groupby("aircraft_id").cum_cycles.max()
        snap["cycles_observed_after"] = snap.aircraft_id.map(end_cum) - snap.cum_cycles
        unsched = snap.removal_type.eq("UNSCHEDULED")
        snap["cycles_to_removal"] = np.where(unsched, snap.cum_at_removal - snap.cum_cycles, np.nan)
        snap["label"] = (unsched & (snap.cycles_to_removal <= self.horizon)).astype(int)
        snap["label_observable"] = snap.label.eq(1) | (snap.cycles_observed_after >= self.horizon)
        return snap.sort_values(["install_id", "date"]).reset_index(drop=True)

    # ---------------------------------------------------------- features
    def transform(self, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
        if not self.scales:
            raise RuntimeError("FeatureBuilder must be fitted before transform().")
        cum = self.cumulative_cycles(raw)
        snap = self.snapshots(raw, cum)
        g = _group_start(snap.install_id.to_numpy())
        days = snap.date.to_numpy()
        installed_in_data = (snap.install_date >= raw["flight_cycles"].date.min()).to_numpy()
        on_install_day = (snap.date == snap.install_date).to_numpy() & installed_in_data

        # Static / usage
        ac = raw["aircraft"].set_index("aircraft_id")
        snap["aircraft_type"] = snap.aircraft_id.map(ac.aircraft_type)
        snap["climate_zone"] = snap.aircraft_id.map(ac.climate_zone)
        snap["aircraft_age_years"] = (snap.date - snap.aircraft_id.map(ac.delivery_date)).dt.days / 365.25
        snap["cycles_since_install"] = snap.cum_cycles - snap.cum_at_install
        snap["days_since_install"] = (snap.date - snap.install_date).dt.days
        snap["csn"] = snap.csn_at_install + snap.cycles_since_install
        snap["cso"] = snap.cso_at_install + snap.cycles_since_install
        cyc = snap.flight_cycles.to_numpy(float)
        cyc_tot = cum.copy()
        gc = _group_start(cyc_tot.aircraft_id.to_numpy())
        cyc_tot["cycles_7d"] = window_sum(cyc_tot.flight_cycles.to_numpy(float), gc, 7)
        cyc_tot["cycles_30d"] = window_sum(cyc_tot.flight_cycles.to_numpy(float), gc, 30)
        snap = snap.merge(cyc_tot[["aircraft_id", "date", "cycles_7d", "cycles_30d"]], on=["aircraft_id", "date"], how="left")

        # Serial history known at installation time
        inst = raw["installations"].sort_values(["serial_number", "install_date"]).copy()
        gs = inst.groupby("serial_number")
        inst["prior_installs"] = gs.cumcount()
        inst["prior_unscheduled_removals"] = gs.removal_type.transform(lambda x: x.eq("UNSCHEDULED").cumsum().shift(fill_value=0))
        inst["prior_nff_removals"] = gs.shop_finding.transform(lambda x: x.eq("NFF").cumsum().shift(fill_value=0))
        snap = snap.merge(
            inst[["install_id", "prior_installs", "prior_unscheduled_removals", "prior_nff_removals"]], on="install_id", how="left"
        )

        # Fault codes and maintenance actions (position level, attributed to the unit installed at that time)
        fc = raw["fault_codes"].assign(severe=lambda d: d.severity >= 2)
        fc = fc.groupby(["aircraft_id", "position", "date"]).agg(n_faults=("fault_code", "size"), n_severe=("severe", "sum"))
        ma = raw["maintenance_actions"]
        ma = pd.crosstab([ma.aircraft_id, ma.position, ma.date], ma.action_type)
        keys = pd.MultiIndex.from_arrays([snap.aircraft_id, snap.position, snap.date])
        nf = np.where(on_install_day, 0, fc.n_faults.reindex(keys).fillna(0).to_numpy())
        ns = np.where(on_install_day, 0, fc.n_severe.reindex(keys).fillna(0).to_numpy())
        ts = np.where(on_install_day, 0, ma.get("TROUBLESHOOTING", pd.Series(dtype=float)).reindex(keys).fillna(0).to_numpy())
        mel = np.where(on_install_day, 0, ma.get("MEL_DEFERRAL", pd.Series(dtype=float)).reindex(keys).fillna(0).to_numpy())
        snap["faults_3d"] = window_sum(nf, g, 3)
        snap["faults_7d"] = window_sum(nf, g, 7)
        snap["faults_30d"] = window_sum(nf, g, 30)
        snap["severe_faults_7d"] = window_sum(ns, g, 7)
        snap["severe_faults_30d"] = window_sum(ns, g, 30)
        snap["troubleshooting_30d"] = window_sum(ts, g, 30)
        snap["mel_30d"] = window_sum(mel, g, 30)
        snap["days_since_fault"] = self._days_since(nf > 0, days, snap.install_id.to_numpy())

        # Sensors: peer-normalised residuals, own baseline, short/long windows and trend
        s = self.clean_sensors(raw)
        s = s[["aircraft_id", "position", "serial_number", "date"] + [f"r_{x}" for x in SENSORS]]
        snap = snap.merge(s, on=["aircraft_id", "position", "serial_number", "date"], how="left")
        any_reading = np.zeros(len(snap))
        for sensor in SENSORS:
            r = snap[f"r_{sensor}"].to_numpy(float)
            valid = ~np.isnan(r)
            any_reading = np.maximum(any_reading, valid)
            rank = group_cumsum(valid, g)
            first = valid & (rank <= BASELINE_READINGS)
            n_base = group_cumsum(first, g)
            with np.errstate(invalid="ignore", divide="ignore"):
                baseline = np.where(n_base >= 5, group_cumsum(np.where(first, r, 0), g) / n_base, np.nan)
            dev7 = window_mean(r, g, 7)
            snap[f"{sensor}_dev3"] = window_mean(r, g, 3)
            snap[f"{sensor}_dev7"] = dev7
            snap[f"{sensor}_delta7"] = dev7 - baseline
            snap[f"{sensor}_trend"] = dev7 - window_mean(r, g, 7, lag=7)
        snap["sensor_readings_7d"] = window_sum(any_reading, g, 7)
        snap["days_since_reading"] = self._days_since(any_reading > 0, days, snap.install_id.to_numpy())
        snap = snap.drop(columns=[f"r_{x}" for x in SENSORS] + ["in_service_from"])
        for c in CATEGORICAL:
            snap[c] = snap[c].astype("category")
        return snap

    @staticmethod
    def _days_since(event: np.ndarray, days: np.ndarray, groups: np.ndarray, cap: int = 365) -> np.ndarray:
        s = pd.Series(np.where(event, days, np.datetime64("NaT", "ns")), dtype="datetime64[ns]")
        last = s.groupby(groups).ffill()
        out = (pd.Series(days) - last).dt.days.to_numpy(float)
        return np.where(np.isnan(out), cap, np.minimum(out, cap))
