"""Synthetic fleet simulator that produces the mock MRO dataset.

Each tracked component has a hidden damage state that grows with flight cycles (faster
in harsh climates, on older aircraft and for weak units). Observable symptoms (sensor
shifts, fault codes, troubleshooting actions) appear as a unit approaches its own
failure threshold. Removals can be caused by:

* gradual degradation reaching the failure threshold (predictable, unscheduled)
* sudden random failures with no precursor (largely unpredictable, unscheduled)
* intermittent fault bursts that trigger a removal with a no-fault-found shop finding (unscheduled)
* swaps/robbery between aircraft and soft-time overhauls (scheduled, not a positive label)

Data quality issues are injected on purpose: missing values (random, data-link outages and
a sensor that does not exist on one fleet), sentinel/spike outliers, a supplier lot with
worse reliability introduced late in the period, a sensor recalibration at one base, and
new aircraft/components that have no history (cold start).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config import RAW_DIR, SEED

SIM_START = pd.Timestamp("2023-01-01")
# One month past the last test date so that test labels are fully observed.
SIM_END = pd.Timestamp("2025-07-31")

SENSORS = ["temp", "vibration", "pressure", "current"]

# base: nominal reading, sigma: day-to-day noise, resp: shift at failure in units of sigma
PARTS: dict[str, dict] = {
    "EDP-3001": dict(
        desc="Engine-driven hydraulic pump", ata="29", positions=["ENG1", "ENG2"], life=2200,
        climate={"hot_dry": 1.2},
        base=[80, 2.0, 3000, 5.0], sigma=[2.0, 0.25, 25, 0.5], resp=[3.0, 4.0, -3.0, 0.0],
        faults=[("29-1101", "HYD SYS PRESS LO", 2), ("29-1102", "EDP OVHT", 3)],
        nuisance=("29-1199", "HYD PRESS XDCR FAULT", 1),
    ),
    "BLV-3602": dict(
        desc="Engine bleed pressure regulating valve", ata="36", positions=["ENG1", "ENG2"], life=1900,
        climate={"hot_dry": 1.6, "hot_humid": 1.3},
        base=[200, 1.0, 45, 1.2], sigma=[5.0, 0.2, 1.5, 0.1], resp=[3.5, 1.0, -3.0, 1.5],
        faults=[("36-1105", "BLEED OVHT", 3), ("36-1110", "BLEED PRESS REG FAULT", 2)],
        nuisance=("36-1190", "BLEED MONITOR CMPTR FAULT", 1),
    ),
    "FCV-2101": dict(
        desc="Pack flow control valve", ata="21", positions=["PACK1"], life=2000,
        climate={"hot_dry": 1.3, "hot_humid": 1.3},
        base=[60, 0.8, 30, 0.9], sigma=[2.0, 0.15, 1.0, 0.08], resp=[3.0, 0.5, -2.5, 3.0],
        faults=[("21-5101", "PACK FLOW CTL VALVE DISAGREE", 2), ("21-5102", "PACK OVHT", 3)],
        nuisance=("21-5190", "PACK CTLR CHAN FAULT", 1),
    ),
    "STR-8001": dict(
        desc="Air turbine starter", ata="80", positions=["ENG1"], life=2600,
        climate={"cold": 1.4},
        base=[120, 3.0, 40, 2.0], sigma=[4.0, 0.4, 1.5, 0.2], resp=[2.0, 4.0, -1.0, 1.0],
        faults=[("80-1101", "START VALVE FAULT", 2), ("80-1105", "STARTER SHEAR / SLOW START", 3)],
        nuisance=("80-1190", "START SYS SENSOR FAULT", 1),
    ),
    "FPU-2801": dict(
        desc="Fuel boost pump", ata="28", positions=["CTR_TK"], life=2400,
        climate={},
        base=[45, 1.5, 25, 6.0], sigma=[1.5, 0.2, 0.8, 0.4], resp=[2.0, 2.0, -3.5, 3.5],
        faults=[("28-2101", "FUEL PUMP LO PR", 2), ("28-2105", "FUEL PUMP OVERCURRENT", 3)],
        nuisance=("28-2190", "FQIS SENSOR FAULT", 1),
    ),
}

BASES = {
    "HKG": dict(climate="hot_humid", amb=24, amp=6),
    "SIN": dict(climate="hot_humid", amb=28, amp=2),
    "DXB": dict(climate="hot_dry", amb=30, amp=8),
    "PEK": dict(climate="cold", amb=12, amp=15),
    "SYD": dict(climate="temperate", amb=18, amp=-6),
    "LHR": dict(climate="temperate", amb=12, amp=7),
}

AIRCRAFT_TYPES = {
    "A320neo": dict(share=0.5, util=5.5, sector_h=1.8, age=(1, 8)),
    "A321ceo": dict(share=0.3, util=4.5, sector_h=2.4, age=(5, 14)),
    "B737-800": dict(share=0.2, util=6.0, sector_h=1.6, age=(10, 20)),  # no vibration channel
}

N_AIRCRAFT = 84
N_NEW_AIRCRAFT = 8  # delivered during the test period
NEW_AIRCRAFT_FROM = pd.Timestamp("2025-01-01")

SUDDEN_HAZARD_PER_CYCLE = 1 / 40_000
BURST_START_PROB = 0.0015
BURST_REMOVAL_PROB = 0.10
SWAP_PROB = 1 / 3000
SOFT_TIME_FACTOR = 2.5  # soft-time overhaul limit = factor * mean life
DAMAGE_ACCEL = 2.0  # damage growth: dd = rate * cycles * (1 + DAMAGE_ACCEL * d)

BAD_LOT_PART = "EDP-3001"
BAD_LOT_FROM = pd.Timestamp("2024-09-01")
BAD_LOT_RATE = 2.0

RECAL_BASE = "PEK"
RECAL_FROM = pd.Timestamp("2025-03-01")
RECAL_TEMP_SHIFT_SIGMA = 1.5


@dataclass
class Unit:
    serial: str
    pn: str
    lot: str
    manufacture_date: pd.Timestamp
    d: float
    d_fail: float
    unit_rate: float
    bias: np.ndarray
    csn: int = 0
    cso: int = 0
    shop_visits: int = 0
    available_from: pd.Timestamp | None = None


class FleetSimulator:
    def __init__(self, seed: int = SEED):
        self.rng = np.random.default_rng(seed)
        self.serial_counter = 0
        self.units: dict[str, Unit] = {}
        self.pool: dict[str, list[Unit]] = {pn: [] for pn in PARTS}

    # ------------------------------------------------------------------ setup
    def _lot(self, pn: str, date: pd.Timestamp) -> str:
        if pn == BAD_LOT_PART and date >= BAD_LOT_FROM:
            return f"{pn}-L24X"
        half = "A" if date.month <= 6 else "B"
        return f"{pn}-L{date.year % 100:02d}{half}"

    def _new_unit(self, pn: str, date: pd.Timestamp) -> Unit:
        rng = self.rng
        self.serial_counter += 1
        spec = PARTS[pn]
        lot = self._lot(pn, date)
        unit_rate = float(rng.lognormal(0, 0.25)) * (BAD_LOT_RATE if lot.endswith("L24X") else 1.0)
        u = Unit(
            serial=f"SN{self.serial_counter:06d}",
            pn=pn,
            lot=lot,
            manufacture_date=date - pd.Timedelta(days=int(rng.integers(30, 180))),
            d=0.0,
            d_fail=float(np.clip(rng.normal(1.0, 0.1), 0.7, 1.3)),
            unit_rate=unit_rate,
            bias=rng.normal(0, 0.5, 4) * np.array(spec["sigma"]),
        )
        self.units[u.serial] = u
        return u

    def _build_fleet(self) -> pd.DataFrame:
        rng = self.rng
        types = list(AIRCRAFT_TYPES)
        shares = [AIRCRAFT_TYPES[t]["share"] for t in types]
        rows = []
        for i in range(N_AIRCRAFT + N_NEW_AIRCRAFT):
            new = i >= N_AIRCRAFT
            ac_type = "A320neo" if new else str(rng.choice(types, p=shares))
            spec = AIRCRAFT_TYPES[ac_type]
            base = str(rng.choice(list(BASES)))
            if new:
                in_service = NEW_AIRCRAFT_FROM + pd.Timedelta(days=int(rng.integers(0, 45)))
                delivery = in_service - pd.Timedelta(days=int(rng.integers(5, 20)))
            else:
                in_service = SIM_START
                delivery = SIM_START - pd.Timedelta(days=int(rng.uniform(*spec["age"]) * 365))
            rows.append(
                dict(
                    aircraft_id=f"AC{i + 1:03d}",
                    registration=f"B-{rng.integers(1000, 9999)}",
                    aircraft_type=ac_type,
                    base=base,
                    climate_zone=BASES[base]["climate"],
                    delivery_date=delivery.normalize(),
                    in_service_from=in_service.normalize(),
                    util=float(np.clip(rng.normal(spec["util"], 0.7), 2.5, 8.0)),
                )
            )
        return pd.DataFrame(rows)

    # --------------------------------------------------------------- dynamics
    def _rate(self, pn: str, climate: str, age_years: float, unit_rate: float) -> float:
        spec = PARTS[pn]
        base_rate = np.log1p(DAMAGE_ACCEL) / DAMAGE_ACCEL / spec["life"]
        return base_rate * spec["climate"].get(climate, 1.0) * (1 + 0.015 * age_years) * unit_rate

    def _pick_replacement(self, pn: str, date: pd.Timestamp) -> Unit:
        ready = [u for u in self.pool[pn] if u.available_from <= date]
        if ready and self.rng.random() < 0.85:
            u = min(ready, key=lambda x: x.available_from)
            self.pool[pn].remove(u)
            return u
        return self._new_unit(pn, date)

    def run(self) -> dict[str, pd.DataFrame]:
        rng = self.rng
        fleet = self._build_fleet()
        dates = pd.date_range(SIM_START, SIM_END, freq="D")
        n_days = len(dates)

        # Aircraft daily cycles
        n_ac = len(fleet)
        cycles = np.zeros((n_ac, n_days), dtype=int)
        for i, ac in fleet.iterrows():
            active = dates >= ac.in_service_from
            c = rng.poisson(ac.util, n_days)
            c[rng.random(n_days) < 0.03] = 0
            check_start = int(rng.integers(0, n_days - 20))
            c[check_start : check_start + int(rng.integers(7, 15))] = 0
            cycles[i] = np.where(active, c, 0)
        hours_per_cycle = fleet.aircraft_type.map(lambda t: AIRCRAFT_TYPES[t]["sector_h"]).to_numpy()

        # Positions
        pos_rows = []
        for i, ac in fleet.iterrows():
            for pn, spec in PARTS.items():
                for p in spec["positions"]:
                    pos_rows.append(dict(ac_idx=i, aircraft_id=ac.aircraft_id, pn=pn, position=f"{pn[:3]}-{p}"))
        positions = pd.DataFrame(pos_rows)
        n_pos = len(positions)
        pos_ac = positions.ac_idx.to_numpy()
        pos_pn = positions.pn.to_numpy()
        pos_climate = fleet.climate_zone.to_numpy()[pos_ac]
        pos_base = fleet.base.to_numpy()[pos_ac]
        ac_age0 = ((SIM_START - fleet.delivery_date).dt.days / 365.25).clip(lower=0).to_numpy()

        # Spare pools
        for pn in PARTS:
            for _ in range(3):
                u = self._new_unit(pn, SIM_START - pd.Timedelta(days=int(rng.integers(100, 900))))
                u.d = float(rng.uniform(0, 0.1))
                u.available_from = SIM_START
                u.csn = u.cso = int(rng.integers(0, 500))
                self.pool[pn].append(u)

        installed: list[Unit] = []
        install_rows: list[dict] = []
        open_install: dict[int, dict] = {}
        install_counter = 0

        def install(p: int, u: Unit, date: pd.Timestamp, cycles_before_start: int = 0) -> None:
            nonlocal install_counter
            install_counter += 1
            row = dict(
                install_id=f"I{install_counter:06d}",
                serial_number=u.serial,
                part_number=u.pn,
                aircraft_id=positions.aircraft_id.iat[p],
                position=positions.position.iat[p],
                install_date=date,
                csn_at_install=u.csn - cycles_before_start,
                cso_at_install=u.cso - cycles_before_start,
                removal_date=pd.NaT,
                removal_type=None,
                removal_reason=None,
                shop_finding=None,
                _truth=None,
            )
            install_rows.append(row)
            open_install[p] = row

        # Initial installed units: spread across their life
        for p in range(n_pos):
            ac = fleet.iloc[pos_ac[p]]
            pn = pos_pn[p]
            pre_cycles = 0
            if ac.in_service_from > SIM_START:
                u = self._new_unit(pn, ac.in_service_from)
                install_date = ac.delivery_date
            else:
                u = self._new_unit(pn, SIM_START - pd.Timedelta(days=int(rng.integers(200, 3000))))
                q0 = rng.uniform(0, 0.9)
                u.d = q0 * u.d_fail
                rate = self._rate(pn, pos_climate[p], ac_age0[pos_ac[p]], u.unit_rate)
                u.cso = int(np.log1p(DAMAGE_ACCEL * u.d) / DAMAGE_ACCEL / rate)
                u.shop_visits = int(rng.integers(0, 3))
                u.csn = u.cso + u.shop_visits * int(PARTS[pn]["life"] * rng.uniform(0.5, 1.2))
                days_installed = max(int(u.cso * rng.uniform(0.2, 1.0) / ac.util), 1)
                pre_cycles = min(int(days_installed * ac.util), u.cso)
                install_date = SIM_START - pd.Timedelta(days=days_installed)
            installed.append(u)
            install(p, u, install_date.normalize(), pre_cycles)

        sensor_chunks = []
        fault_rows = []
        action_rows = []
        burst_left = np.zeros(n_pos, dtype=int)
        parts_base = {pn: np.array(PARTS[pn]["base"], float) for pn in PARTS}
        parts_sigma = {pn: np.array(PARTS[pn]["sigma"], float) for pn in PARTS}
        parts_resp = {pn: np.array(PARTS[pn]["resp"], float) for pn in PARTS}
        base_arr = np.stack([parts_base[pn] for pn in pos_pn])
        sigma_arr = np.stack([parts_sigma[pn] for pn in pos_pn])
        resp_arr = np.stack([parts_resp[pn] for pn in pos_pn])
        amb_mean = np.array([BASES[b]["amb"] for b in pos_base], float)
        amb_amp = np.array([BASES[b]["amp"] for b in pos_base], float)

        for t, date in enumerate(dates):
            c = cycles[pos_ac, t]
            age = ac_age0[pos_ac] + t / 365.25
            d = np.array([u.d for u in installed])
            d_fail = np.array([u.d_fail for u in installed])
            rate = np.array(
                [self._rate(installed[p].pn, pos_climate[p], age[p], installed[p].unit_rate) for p in range(n_pos)]
            )
            d = d + c * rate * (1 + DAMAGE_ACCEL * d)
            q = np.minimum(d / d_fail, 1.0)

            # Burst state (intermittent electrical/sensor issue, unit itself healthy)
            new_burst = (burst_left == 0) & (c > 0) & (rng.random(n_pos) < BURST_START_PROB)
            burst_left[new_burst] = rng.integers(1, 4, new_burst.sum())
            in_burst = burst_left > 0

            # Sensors (daily aggregates)
            flying = c > 0
            amb = amb_mean + amb_amp * np.sin(2 * np.pi * (date.day_of_year - 110) / 365.25)
            symptom = q**10
            vals = (
                base_arr
                + np.stack([u.bias for u in installed])
                + sigma_arr * resp_arr * symptom[:, None]
                + sigma_arr * rng.normal(0, 1, (n_pos, 4))
            )
            vals[:, 0] += 0.35 * (amb - 20) * sigma_arr[:, 0] / 2
            if date >= RECAL_FROM:
                vals[pos_base == RECAL_BASE, 0] += RECAL_TEMP_SHIFT_SIGMA * sigma_arr[pos_base == RECAL_BASE, 0]
            idx = np.flatnonzero(flying)
            sensor_chunks.append(
                pd.DataFrame(
                    {
                        "date": date,
                        "aircraft_id": positions.aircraft_id.to_numpy()[idx],
                        "position": positions.position.to_numpy()[idx],
                        "serial_number": [installed[p].serial for p in idx],
                        **{s: vals[idx, k] for k, s in enumerate(SENSORS)},
                    }
                )
            )

            # Fault codes
            lam_deg = 1.8 * np.exp(14 * (q - 1)) * c / 5
            lam = lam_deg + in_burst * 2.5 + 0.02 * (c > 0)
            n_faults = rng.poisson(lam)
            for p in np.flatnonzero(n_faults):
                spec = PARTS[pos_pn[p]]
                p_deg = lam_deg[p] / lam[p]
                for _ in range(n_faults[p]):
                    if rng.random() < p_deg or (in_burst[p] and rng.random() < 0.5):
                        code, text, sev = spec["faults"][int(rng.integers(0, 2))]
                    else:
                        code, text, sev = spec["nuisance"]
                    fault_rows.append(
                        (date, positions.aircraft_id.iat[p], positions.position.iat[p], spec["ata"], code, text, sev)
                    )
                if rng.random() < 0.35:
                    action_rows.append((date, positions.aircraft_id.iat[p], positions.position.iat[p], "TROUBLESHOOTING"))
                if rng.random() < 0.15:
                    action_rows.append((date, positions.aircraft_id.iat[p], positions.position.iat[p], "MEL_DEFERRAL"))
            for p in np.flatnonzero(rng.random(n_pos) < 0.004):
                action_rows.append((date, positions.aircraft_id.iat[p], positions.position.iat[p], "SCHEDULED_INSPECTION"))

            # Removals
            failed = (d >= d_fail) & flying
            sudden = flying & (rng.random(n_pos) < 1 - np.exp(-c * SUDDEN_HAZARD_PER_CYCLE))
            nff = in_burst & (rng.random(n_pos) < BURST_REMOVAL_PROB)
            swap = (c > 0) & (rng.random(n_pos) < SWAP_PROB)
            for p in range(n_pos):
                u = installed[p]
                u.d = float(d[p])
                u.csn += int(c[p])
                u.cso += int(c[p])
            burst_left = np.maximum(burst_left - 1, 0)

            for p in range(n_pos):
                u = installed[p]
                spec = PARTS[u.pn]
                if failed[p]:
                    kind = ("UNSCHEDULED", "COMPONENT_FAULT", "CONFIRMED", "DEGRADATION")
                elif sudden[p]:
                    kind = ("UNSCHEDULED", "COMPONENT_FAULT", "CONFIRMED", "SUDDEN")
                elif nff[p]:
                    kind = ("UNSCHEDULED", "COMPONENT_FAULT", "NFF", "NFF_BURST")
                elif u.cso >= SOFT_TIME_FACTOR * spec["life"]:
                    kind = ("SCHEDULED", "SOFT_TIME", "OVERHAULED", "SOFT_TIME")
                elif swap[p]:
                    kind = ("SCHEDULED", "SWAP", "SERVICEABLE", "SWAP")
                else:
                    continue
                row = open_install.pop(p)
                row.update(removal_date=date, removal_type=kind[0], removal_reason=kind[1], shop_finding=kind[2], _truth=kind[3])
                burst_left[p] = 0
                # Shop handling
                if kind[2] in ("CONFIRMED", "OVERHAULED"):
                    u.d = float(rng.uniform(0, 0.08))
                    u.cso = 0
                    u.shop_visits += 1
                    u.available_from = date + pd.Timedelta(days=int(rng.integers(30, 76)))
                elif kind[2] == "NFF":
                    u.available_from = date + pd.Timedelta(days=int(rng.integers(10, 26)))
                else:
                    u.available_from = date + pd.Timedelta(days=1)
                self.pool[u.pn].append(u)
                new_u = self._pick_replacement(u.pn, date)
                installed[p] = new_u
                install(p, new_u, date)

        # ------------------------------------------------------------ outputs
        aircraft = fleet.drop(columns=["util"])
        flight = pd.DataFrame(
            {
                "aircraft_id": np.repeat(fleet.aircraft_id.to_numpy(), n_days),
                "date": np.tile(dates, n_ac),
                "flight_cycles": cycles.ravel(),
            }
        )
        flight["flight_hours"] = np.round(
            flight.flight_cycles * np.repeat(hours_per_cycle, n_days) * rng.uniform(0.85, 1.15, len(flight)), 1
        )
        flight = flight[flight.date >= flight.aircraft_id.map(fleet.set_index("aircraft_id").in_service_from)]

        sensors = pd.concat(sensor_chunks, ignore_index=True)
        sensors = self._inject_sensor_issues(sensors, fleet)

        installs = pd.DataFrame(install_rows)
        truth = installs[["install_id", "_truth"]].rename(columns={"_truth": "removal_cause_truth"})
        installs = installs.drop(columns="_truth")

        components = pd.DataFrame(
            [
                dict(serial_number=u.serial, part_number=u.pn, part_description=PARTS[u.pn]["desc"],
                     manufacturer_lot=u.lot, manufacture_date=u.manufacture_date.normalize())
                for u in self.units.values()
            ]
        )
        faults = pd.DataFrame(
            fault_rows, columns=["date", "aircraft_id", "position", "ata_chapter", "fault_code", "fault_text", "severity"]
        )
        actions = pd.DataFrame(action_rows, columns=["date", "aircraft_id", "position", "action_type"])
        return dict(
            aircraft=aircraft,
            components=components,
            flight_cycles=flight,
            installations=installs,
            sensor_readings=sensors,
            fault_codes=faults,
            maintenance_actions=actions,
            simulation_truth=truth,
        )

    def _inject_sensor_issues(self, sensors: pd.DataFrame, fleet: pd.DataFrame) -> pd.DataFrame:
        rng = self.rng
        n = len(sensors)
        # Structural missingness: B737 fleet has no vibration channel
        b737 = sensors.aircraft_id.isin(fleet.loc[fleet.aircraft_type == "B737-800", "aircraft_id"])
        sensors.loc[b737, "vibration"] = np.nan
        # Data-link outages: all channels missing for a few consecutive days on an aircraft
        outage = np.zeros(n, dtype=bool)
        for ac in fleet.aircraft_id:
            m = (sensors.aircraft_id == ac).to_numpy()
            ac_dates = sensors.date[m]
            for _ in range(rng.poisson(4)):
                start = SIM_START + pd.Timedelta(days=int(rng.integers(0, (SIM_END - SIM_START).days)))
                end = start + pd.Timedelta(days=int(rng.integers(2, 10)))
                outage[np.flatnonzero(m)[((ac_dates >= start) & (ac_dates <= end)).to_numpy()]] = True
        sensors.loc[outage, SENSORS] = np.nan
        # Random missing values and outliers
        for s in SENSORS:
            vals = sensors[s].to_numpy(copy=True)
            vals[rng.random(n) < 0.03] = np.nan
            spike = rng.random(n) < 0.002
            vals[spike] = vals[spike] * rng.uniform(3, 8, spike.sum())
            vals[rng.random(n) < 0.001] = -9999.0  # sensor dropout sentinel
            sensors[s] = np.round(vals, 3)
        return sensors


def write_dataset(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    tables = FleetSimulator(args.seed).run()
    write_dataset(tables, args.out)
    for name, df in tables.items():
        print(f"{name:22s} {len(df):>9,d} rows")
    inst = tables["installations"]
    print(inst.removal_type.value_counts(dropna=False).to_string())
    print(tables["simulation_truth"].removal_cause_truth.value_counts().to_string())


if __name__ == "__main__":
    main()
