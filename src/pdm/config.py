from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
ARTIFACT_DIR = ROOT / "artifacts"
DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"
RESULTS_DIR = DOCS_DIR / "results"

SEED = 42

# Prediction target
HORIZON_CYCLES = 30

# Operating constraints from the PRD
TARGET_RECALL = 0.80
MAX_ALERTS_PER_100 = 5.0

# Time-based split (inclusive dates). Gaps between periods act as an embargo so that
# the 30-cycle label window of one period never overlaps the next one.
TRAIN_END = "2024-06-30"
VAL_START = "2024-07-15"
VAL_END = "2024-12-31"
TEST_START = "2025-01-15"
TEST_END = "2025-06-30"

# Fraction of aircraft held out entirely from training/validation (aircraft-level leakage check)
HOLDOUT_AIRCRAFT_FRAC = 0.15

# Illustrative MRO economics (USD) used for threshold/cost analysis
COST_UNSCHEDULED_REMOVAL = 30_000  # AOG, delay, expedited spares, unplanned labour
COST_PLANNED_REMOVAL = 8_000  # removal planned at next overnight check
COST_FALSE_ALERT = 1_500  # inspection/troubleshooting work order that finds nothing
