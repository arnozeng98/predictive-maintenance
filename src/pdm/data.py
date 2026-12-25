from pathlib import Path

import pandas as pd

from pdm.config import RAW_DIR

DATE_COLUMNS = {
    "aircraft": ["delivery_date", "in_service_from"],
    "components": ["manufacture_date"],
    "flight_cycles": ["date"],
    "installations": ["install_date", "removal_date"],
    "sensor_readings": ["date"],
    "fault_codes": ["date"],
    "maintenance_actions": ["date"],
}


def load_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load the operational tables (the simulation ground-truth file is deliberately not loaded)."""
    missing = [n for n in DATE_COLUMNS if not (raw_dir / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {raw_dir}. Generate the mock dataset with `python -m pdm.simulate`."
        )
    return {name: pd.read_csv(raw_dir / f"{name}.csv", parse_dates=cols) for name, cols in DATE_COLUMNS.items()}


def load_truth(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Hidden removal causes from the simulator; used only for error analysis, never for training."""
    return pd.read_csv(raw_dir / "simulation_truth.csv")
