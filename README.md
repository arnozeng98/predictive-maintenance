# predictive-maintenance

Proof of concept that predicts whether an aircraft component will have an **unscheduled removal within the next 30 flight cycles**. It produces a daily risk score, an alert flag and an explanation for every installed component, keeping to an MRO alert budget of at most 5 alerts per 100 active components.

ðŸ“„ **Report:** [docs/report.md](docs/report.md). It covers the approach, results, design decisions, the production design and limitations. The task brief is in [docs/prd.md](docs/prd.md).

## Results (held-out test period, Janâ€“Jun 2025)

| Model | PR-AUC | Removals detected (event recall) | Alerts per 100 active (mean / p95) | False work orders |
|---|---|---|---|---|
| Rule baseline (fault-message counts) | 0.50 | 83.2% | 3.07 / 3.88 | 132 |
| Logistic regression | 0.67 | 85.3% | 2.55 / 3.32 | 34 |
| **LightGBM (selected)** | **0.76** | **86.7%** | **2.60 / 3.40** | **12** |

The data is split in time (train â†?validation â†?test, with embargo gaps). 13 aircraft are held out of training entirely, and 8 new aircraft are delivered only in the test period. The threshold is chosen on validation as the lowest-cost point that keeps the alert budget and reaches at least 80% recall.

## Repository layout

```
src/pdm/
  simulate.py    mock fleet/MRO data generator (seeded)
  data.py        loading
  features.py    snapshots, labels, point-in-time features, cleaning
  split.py       leakage-aware temporal + aircraft-holdout split
  models.py      rule baseline, logistic regression, LightGBM (+ TreeSHAP)
  evaluation.py  alert budget, event recall, threshold selection, MRO cost
  explain.py     human-readable reasons
  monitoring.py  PSI, base sensor-offset drift monitor
  pipeline.py    end-to-end run -> docs/figures, docs/results, artifacts/model.joblib
  score.py       daily batch scoring CLI
tests/           leakage, labelling and metric tests
docs/            report, figures and result tables
```

## Quick start

Python 3.11+:

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m pdm.simulate                              # mock dataset -> data/raw/*.csv
python -m pdm.pipeline                              # train, evaluate, explain, monitor
python -m pdm.score --date 2025-06-30 --out risk_list.csv
pytest -q
```

## Mock dataset

The dataset is synthetic and fully reproducible: `python -m pdm.simulate` (seed 42) writes 8 CSV tables (about 38 MB; 9 MB zipped) to `data/raw/`. The tables are described in the report's data dictionary. A zipped copy is published here:

**Download:** _<add public Google Drive / OneDrive link>_

## License

Licensed under the [Apache License 2.0](LICENSE).
