# predictive-maintenance

Proof of concept that predicts whether an aircraft component will have an **unscheduled removal within the next 30 flight cycles**. It produces a daily risk score, an alert flag and an explanation for every installed component, keeping to an MRO alert budget of at most 5 alerts per 100 active components.

🌐 **Live site:** [pdm.arnozeng.com](https://pdm.arnozeng.com/) ([MCC dashboard demo](https://pdm.arnozeng.com/dashboard/))

## Documentation

| Document | Content |
|---|---|
| 📄 [Report](docs/report.md) | Approach, results, design decisions, production design, limitations |
| 🛠 [Technical specification (TSD)](docs/tsd.md) | Data contracts, features, model, scoring service, APIs, monitoring, operations |
| 🧭 [Architecture Decision Records (pptx)](docs/adr/predictive-maintenance-adr.pptx) | 13 ADRs with alternatives and consequences, including the architecture diagram |
| 🗺 [Architecture diagram (draw.io)](docs/architecture/architecture.drawio) | AWS reference architecture ([PNG](docs/architecture/architecture.png)) |
| 🖥 [MCC dashboard](docs/dashboard/index.html) | Static demo: daily risk list, reasons, approve / defer / reject, drift alerts |
| 📋 [Task brief (PRD)](docs/prd.md) | Original assessment requirements |

![Architecture](docs/architecture/architecture.png)

## Results (held-out test period, Jan–Jun 2025)

| Model | PR-AUC | Removals detected (event recall) | Alerts per 100 active (mean / p95) | False work orders |
|---|---|---|---|---|
| Rule baseline (fault-message counts) | 0.50 | 83.2% | 3.07 / 3.88 | 132 |
| Logistic regression | 0.67 | 85.3% | 2.55 / 3.32 | 34 |
| **LightGBM (selected)** | **0.76** | **86.7%** | **2.60 / 3.40** | **12** |

The data is split in time (train → validation → test, with embargo gaps). 13 aircraft are held out of training entirely, and 8 new aircraft are delivered only in the test period. The threshold is chosen on validation as the lowest-cost point that keeps the alert budget and reaches at least 80% recall.

## Repository layout

```
src/pdm/
  simulate.py    mock fleet/MRO data generator (seeded)
  data.py        loading
  features.py    snapshots, labels, point-in-time features, cleaning
  split.py       leakage-aware temporal + aircraft-holdout split
  models.py      rule baseline, logistic regression, LightGBM (+ TreeSHAP)
  evaluation.py  alert budget and cap, event recall, threshold selection, MRO cost
  explain.py     human-readable reasons
  monitoring.py  PSI, base sensor-offset drift monitor
  pipeline.py    end-to-end run -> docs/figures, docs/results, docs/dashboard, artifacts/model.joblib
  score.py       daily batch scoring CLI (with 5-per-100 alert cap)
  dashboard.py   static MCC dashboard generator
tools/
  build_architecture.py  draw.io architecture diagram (AWS icons)
  render_drawio.py       render .drawio to PNG without the desktop app
  build_adr_deck.py      ADR deck (pptx)
tests/           leakage, labelling and metric tests
docs/            report, TSD, ADR deck, architecture, dashboard, figures, result tables (published via GitHub Pages)
deploy/cloudflare/  Worker serving the Pages site on pdm.arnozeng.com (`npx wrangler deploy`)
```

## Quick start

Python 3.11+:

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m pdm.simulate                              # mock dataset -> data/raw/*.csv
python -m pdm.pipeline                              # train, evaluate, explain, monitor, dashboard
python -m pdm.score --date 2025-06-30 --out risk_list.csv
pytest -q

python tools/build_architecture.py                  # docs/architecture/architecture.drawio
python tools/build_adr_deck.py                      # docs/adr/predictive-maintenance-adr.pptx
```

## Mock dataset

The dataset is synthetic and fully reproducible: `python -m pdm.simulate` (seed 42) writes 8 CSV tables (about 38 MB; 9 MB zipped) to `data/raw/`. The tables are described in the report's data dictionary. A zipped copy is published here:

**Download:** [mock_dataset.zip on OneDrive](https://1drv.ms/u/c/df68911c068015b1/IQDhiMQDs_78QLkRmHM03RYLAZsi456u04OmU-4OskKvY5M?e=FW0ynE) (9.4 MB; unzip into `data/raw/`)

## License

Licensed under the [Apache License 2.0](LICENSE).
