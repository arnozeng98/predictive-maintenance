# Predicting Unscheduled Component Removals Within 30 Flight Cycles

Proof-of-concept report for an aircraft MRO organisation. Every number below is produced by `python -m pdm.pipeline` on the seeded mock dataset; the full output is in [results/metrics.json](results/metrics.json).

## 1. Executive summary

| PRD requirement | Result (held-out test period, Jan–Jun 2025) |
|---|---|
| Compare at least two ML models | Rule baseline vs logistic regression vs **LightGBM** (selected) |
| Risk score for each component | A daily probability for each of the 644 installed components, plus an alert flag and the top 3 reasons ([example](results/risk_scores_2025-06-30.csv)) |
| Time-based / group-based split | Temporal train → validation → test with embargo gaps; 13 aircraft held out of training entirely; results also reported for serial numbers never seen in training |
| Explain high-risk predictions | TreeSHAP contribution for every score, translated into maintenance wording |
| **≥ 80% of removals detected** | **86.7%** of unscheduled removals got an alert in their 30-cycle window (80.7% of positive component-days) |
| **≤ 5 alerts per 100 active components** | **2.6** per 100 on average; 3.4 at the 95th percentile of days; **3.7 on the worst day** |
| New components, missing data, drift | Covered in sections 3, 8 and 9 |

On the test period, LightGBM detects more removals than the rule-based practice (86.7% vs 83.2%) while raising **91% fewer false work orders** (12 vs 132). Illustrative savings against "no prediction" are about $7.1M over 5.5 months for 92 aircraft, compared with $6.7M for the rule baseline.

## 2. Problem framing

* **Unit of prediction:** one installed component (serial number at an aircraft position), scored at the end of each day using only data available up to that day.
* **Label:** `1` if the component is removed **unscheduled** within the next **30 flight cycles** of the aircraft it is installed on. Scheduled removals (swaps, soft-time) count as `0`.
* **Alert budget:** on each daily run, the number of alerted components divided by the number of active (installed) components must be ≤ 5%. This matches how a maintenance control centre (MCC) consumes a daily list.
* **Recall:** two definitions are reported.
  * *Event recall* (the primary MRO metric): share of unscheduled removals that received at least one alert inside their 30-cycle window.
  * *Snapshot recall*: share of positive component-days that were alerted.
* **Early warning vs false alert:** an alert on a component that is removed 31–90 cycles later is counted as an *early warning*, not as a false alert.

## 3. Mock dataset

There is no public dataset that contains MRO removal records together with sensor readings, fault codes and maintenance history. NASA C-MAPSS covers only engines and run-to-failure, and Microsoft Azure PdM is not from aviation. I therefore built a **seeded simulator** ([simulate.py](../src/pdm/simulate.py)). Its table structure follows Azure PdM (telemetry, errors, maintenance, failures, machines) and its degradation curve follows C-MAPSS.

**Size**

| Item | Count |
|---|---|
| Aircraft | 92: A320neo, A321ceo, B737-800 across 6 bases and 4 climate zones. Includes 8 new deliveries in 2025 |
| Positions | 644, covering 5 part numbers (ATA 21/28/29/36/80) |
| Serial numbers | 1,114 |
| Daily sensor aggregates | 537k |
| Fault messages | 66k |
| Maintenance actions | 24k |
| Installations | 2,779 |

**Removals**

| Type | Count |
|---|---|
| Unscheduled | 1,956 |
| Scheduled | 179 |

The 564,858 component-day snapshots have a **positive rate of 1.9%**.

**Generative mechanism**

Each unit has a hidden damage state. Damage accelerates with flight cycles and grows faster in a hot or cold climate (depending on the part), on older aircraft, and for weak units. As a unit approaches its own failure threshold, it develops symptoms: sensor shifts, more frequent fault messages, and troubleshooting or MEL entries. Hidden removal causes on test:

| Hidden cause | Share of test removals | Predictable? |
|---|---|---|
| Gradual degradation | 87% | Yes |
| Sudden failure | 5% | No precursor |
| Intermittent fault burst → removal with a no-fault-found (NFF) shop finding | 9% | Mostly no |

Removed units go to the shop, come back to the spare pool and are reinstalled, often on another aircraft: **859 serials moved between aircraft**.

**Problems injected on purpose**

* Missing values at 3% random. Data-link outages of 2–10 days, which blank all channels. No vibration channel on the B737 fleet, so vibration is 19% missing.
* 2,183 sentinel values (`-9999`) and about 0.2% spike outliers.
* Drift:
  * From Sep 2024, a new supplier lot `EDP-3001-L24X` that wears out twice as fast.
  * From Mar 2025, a temperature-sensor recalibration at base PEK (+1.5σ).
* Cold start: new aircraft and brand-new serials with no history.

**Files**

Download: [mock_dataset.zip on OneDrive](https://1drv.ms/u/c/df68911c068015b1/IQDhiMQDs_78QLkRmHM03RYLAZsi456u04OmU-4OskKvY5M?e=FW0ynE) (9.4 MB). It can also be regenerated byte-for-byte with `python -m pdm.simulate`.

The tables are `aircraft`, `components`, `flight_cycles`, `installations` (the removal and shop-finding history, i.e. the labels), `sensor_readings`, `fault_codes` and `maintenance_actions`. `simulation_truth.csv` holds the hidden removal causes. It is used **only** for the error analysis and is never read by the training code. See the [data dictionary](#appendix-a-data-dictionary).

## 4. Data preparation

**Missing data**
* LightGBM uses its native missing-value branches. Logistic regression uses median imputation plus a missing-indicator column for every feature.
* Rolling means ignore gaps.
* Data availability is itself a feature (readings in the last 7 days, days since the last reading).
* Every rolling or baseline feature is defined per installation, so a new unit starts with an empty history instead of inheriting its predecessor's symptoms.

**Outliers**
* Sentinel values are converted to NaN.
* Readings outside median ± 12 × MAD per (part number, sensor) are dropped; 3,840 readings were removed. The bounds are fitted on the training period only.
* Logistic regression inputs are additionally clipped to ±20σ.

**Normalisation (the key design choice)**

Each reading is converted to a residual against the **same-day median of the same part number at the same base**, then scaled by a per-part robust sigma learned on training data. This removes ambient and seasonal effects and also any base-wide sensor recalibration. Each unit's own post-installation baseline (mean of its first 20 readings) removes unit-to-unit bias.

**Categorical features**

Part number, aircraft type and climate zone use LightGBM's native categorical handling, or one-hot encoding for logistic regression. Unknown levels are ignored. High-cardinality identifiers (serial, tail, manufacturer lot) are deliberately **not** features. This avoids memorising identities and keeps the model usable on unseen aircraft and new lots.

**Class imbalance**

The positive rate is about 2%.
* Training uses class weighting: `scale_pos_weight=10` for LightGBM and `class_weight="balanced"` for logistic regression.
* Model selection uses PR-AUC rather than accuracy or ROC-AUC.
* The operating point is set by threshold selection.

There is no resampling (SMOTE or undersampling). Consecutive daily snapshots are highly correlated, so synthetic interpolation would mostly duplicate information, and the alert budget is enforced through the threshold anyway.

## 5. Data splitting and leakage prevention

| Split | Dates | Aircraft | Rows | Positives |
|---|---|---|---|---|
| Train | 2023-01-01 → 2024-06-30 | 71 | 268,556 | 5,252 |
| Validation (early stopping, threshold) | 2024-07-15 → 2024-12-31 | same 71 | 80,950 | 1,621 |
| Test (reported) | 2025-01-15 → 2025-06-30 | all 92 | 106,771 | 2,011 |

* **Temporal leakage:**
  * There is a 14-day embargo between periods.
  * A training row is kept only if its label was **knowable at the training cutoff**: either the removal happened before the cutoff, or 30 cycles had already been flown by then.
  * Features use only past data. A unit test rebuilds features from data truncated at a date and checks they are identical to the full-history features.
* **Aircraft-level leakage:** 13 aircraft (15%) never appear in training or validation, and 8 aircraft are delivered only in the test period. Tail number is not a feature.
* **Component-level leakage:**
  * Rolling windows reset at every installation.
  * Serial history features count only *prior* removals.
  * Test results are also reported for serials never seen in training.
* **Leakage through fitted statistics:** outlier bounds and sensor scales are fitted on training data only.

## 6. Features and models

The model uses 39 features.

| Family | Examples |
|---|---|
| Sensor health | For each of temp, vibration, pressure and current: 3- and 7-day deviation from peers, shift from the unit's own baseline, 7-day trend |
| Fault and maintenance log | Fault messages and severe faults in the last 3/7/30 days, days since the last fault, troubleshooting actions, MEL deferrals |
| Usage | Cycles since new, cycles since overhaul, cycles since installation, aircraft cycles in the last 7/30 days (fixes how many days 30 cycles takes) |
| Component history | Prior installations, prior unscheduled removals and prior NFF removals of this serial |
| Context | Part number, aircraft type, climate zone, aircraft age |

| Model | Why it is included |
|---|---|
| **Rule baseline** | Approximates current practice: rank positions by repeated and severe fault messages |
| **Logistic regression** | Transparent linear baseline that is easy to audit |
| **LightGBM** | Handles non-linear interactions, missing values and categoricals natively. Early-stopped on validation PR-AUC (685 trees) |

## 7. Evaluation and threshold selection

| Model / split | PR-AUC | Alerts per 100 (mean / p95) | Event recall | Snapshot recall | Precision | False work orders | Net saving |
|---|---|---|---|---|---|---|---|
| Rule baseline / test | 0.50 | 3.07 / 3.88 | 83.2% | 68.5% | 0.42 | 132 | $6.67M |
| Logistic regression / test | 0.67 | 2.55 / 3.32 | 85.3% | 76.0% | 0.56 | 34 | $6.99M |
| **LightGBM / test** | **0.76** | **2.60 / 3.40** | **86.7%** | **80.7%** | **0.58** | **12** | **$7.13M** |
| LightGBM / validation | 0.78 | 2.95 / 4.02 | 89.7% | 85.6% | 0.58 | 9 | $5.95M |

The full table is in [results/model_comparison.md](results/model_comparison.md).

![Model comparison](figures/model_comparison.png)

**How the threshold is chosen (on validation only)**

1. Keep the alert budget with a 10% safety margin for drift: mean daily alerts ≤ 4.5 per 100.
2. Require event recall ≥ 80%.
3. Among the thresholds that pass, choose the one with the lowest expected MRO cost.

The cost model uses illustrative figures, configurable in [config.py](../src/pdm/config.py):

| Outcome | Cost |
|---|---|
| Missed removal (AOG, delay, expedited spares) | $30k |
| Removal planned at the next check | $8k |
| False-alert inspection work order | $1.5k |

The selected LightGBM threshold is **0.388**.

**Why the cost optimum sits well below the 5-alert budget**

Almost every *predictable* removal is already caught: 99.7% of degradation removals are detected. The removals that are missed are sudden failures and NFF bursts, which more alerts would not catch; extra alerts only add inspection cost. The operating curve flattens at about 89% recall for all models, which is the ceiling set by these unpredictable removals.

**Where LightGBM wins**

At the same recall, LightGBM is much more precise than the rule baseline: 91% fewer false work orders. Almost all of its other "false" alerts are early warnings on components that fail 31–90 cycles later.

The median lead time is 27 cycles before removal, which is about 5 days, or several overnight checks to plan the removal and position a spare.

## 8. Example predictions and explanations

**Daily risk list for 2025-06-30**

This is the output of `python -m pdm.score --date 2025-06-30`. There were 644 active components and 16 alerts (2.5 per 100). 12 of the 14 components that were actually removed in the next 30 cycles were on the list. Top entries:

| Aircraft | Position | Part number | Serial | Risk | Outcome | Top reasons (SHAP log-odds) |
|---|---|---|---|---|---|---|
| AC025 | FPU-CTR_TK | FPU-2801 | SN000239 | 0.990 | removed | 36 severe faults in 30 days (+4.99); pressure −2.9σ vs own baseline (+1.10) |
| AC009 | EDP-ENG1 | EDP-3001 | SN000234 | 0.989 | removed | 26 severe faults in 30 days (+4.38); 16 severe faults in 7 days (+1.00) |
| AC066 | BLV-ENG2 | BLV-3602 | SN000144 | 0.988 | removed | 28 severe faults (+4.18); temp +2.5σ vs baseline (+1.79); pressure −3.0σ (+1.38) |
| AC006 | EDP-ENG1 | EDP-3001 | SN000800 | 0.986 | removed | 15 severe faults (+2.27); vibration +2.7σ (+1.21); temp +2.7σ vs peers (+1.08) |
| AC030 | BLV-ENG1 | BLV-3602 | SN000494 | 0.880 | not removed in 30 cycles | 13 severe faults (+1.62); 927 cycles since overhaul (+0.95); temp +2.2σ vs peers (+0.84) |

The full list is in [results/risk_scores_2025-06-30.csv](results/risk_scores_2025-06-30.csv) and the top 10 are in [results/example_predictions.md](results/example_predictions.md).

**Case studies from the test period**

* **Correct alert:** AC079 EDP-ENG1 SN000352, 2025-05-10, risk 0.999. Drivers: 42 severe hydraulic faults in 30 days, temperature +2.7σ and vibration +2.7σ against its own post-installation baseline, and pressure −1.8σ. It was removed 7 cycles later; the shop finding was CONFIRMED.

  ![Example explanation](figures/example_explanation.png)

* **"False" alert:** AC035 FCV-PACK1, risk 0.92. Drivers: a burst of 12 pack fault messages in 3 days and 789 cycles since overhaul. There was no removal within 90 cycles, but the unit was removed (confirmed failure) **136 cycles later**. Many false alerts are in fact very early warnings.
* **Missed removal:** AC036 STR-ENG1, risk 0.10. Drivers: 4 fault messages in 3 days with normal sensors. This was an intermittent burst that led to a no-fault-found removal on the same day. With no physical degradation to detect, it is hard to predict by design.

**Global view**

![Feature importance](figures/feature_importance.png)

Across all rows, usage and context features (cycles since overhaul, cycles since new, age) set the *baseline* risk. For the **alerted** rows, the explanation is dominated by symptoms: fault and maintenance log 43%, sensors 39%, usage 18%. This is what a reliability engineer expects to see on a work order.

## 9. New components, missing data and drift

**New components and new aircraft (cold start)**
* Features are relative (to fleet peers on the same day, and to the unit's own baseline once 5 or more readings exist). Fault, usage and context features are available immediately.
* Serials never seen in training reach **84% event recall**.
* Holdout aircraft reach **98%** (50 removals). New deliveries reach 5 out of 8 removals; the sample is small.
* **Limitation:** removals within the first 100 cycles after installation are rarely caught (1 out of 5). These are infant-mortality or NFF-type events that have no degradation history. In production, these components should be covered by a fleet-level reliability rule, such as a repeat-defect check after a part change, rather than by the model.

**Missing data stress test (test period)**

| Scenario | PR-AUC | Event recall | Alerts per 100 |
|---|---|---|---|
| As observed | 0.756 | 86.7% | 2.60 |
| Another 30% of sensor values removed | 0.748 | 86.7% | 2.57 |
| All sensor data lost (fault and maintenance logs only) | 0.622 | 83.7% | 2.96 |

The model degrades gracefully because fault and maintenance logs are a redundant signal. In production, a component without sensor data for more than 7 days should be flagged "data stale" instead of being silently scored. The `days_since_reading` feature is already exposed for this.

**Drift**

![Monitoring](figures/monitoring.png)

* **Alert budget:** daily alerts per 100 are stable at 2.3–2.9 per month throughout the test period.
* **Score and feature population stability index (PSI) against validation:**
  * Risk score PSI ≤ 0.03.
  * Cycles since new drifts slowly (PSI 0.06 → 0.16) because the fleet ages. This is expected, and it is a trigger to retrain on recent data.
* **Sensor recalibration at PEK (Mar 2025):** the base-vs-fleet monitor (year-over-year, which cancels seasonality) shows **+0.71σ at PEK, while all other bases stay within ±0.3σ**. The model is not affected, because peer normalisation removes base-wide shifts (risk score PSI stays ≈ 0). The alert is still raised so that engineering can confirm whether the change is a sensor issue or a real problem.
* **Supplier lot `EDP-3001-L24X`:** the reliability monitor shows **2.6 vs 1.4 unscheduled removals per 1,000 unit-days** compared with other lots. This is concept drift in hazard. The model still catches 16 of 16 L24X removals, because it relies on symptoms rather than age. The lot is flagged to reliability engineering for a supplier or fleet campaign decision.

## 10. Production design

The detailed design is in the [Technical Specification Document](tsd.md), and the key decisions are in the [ADR deck](adr/predictive-maintenance-adr.pptx). The reference architecture is below; its editable draw.io source is [architecture.drawio](architecture/architecture.drawio).

![Architecture](architecture/architecture.png)

Components with a **red frame and ★ PoC badge** are implemented and validated in this repository; unmarked services are the production target.

Logical flow:

```mermaid
flowchart LR
  subgraph Sources
    ACMS[ACMS / QAR sensor downlink]
    CMS[Central maintenance system fault messages]
    MIS[M&E system: AMOS / TRAX<br/>installations, removals, MEL, work orders]
    SHOP[Shop findings / teardown reports]
  end
  Sources --> ING[Daily ingestion + data quality checks<br/>schema, ranges, freshness, completeness]
  ING --> FS[(Feature store<br/>point-in-time features)]
  FS --> SCORE[Batch scoring 02:00 local<br/>model from registry]
  SCORE --> RISK[(Risk table: score, alert, top reasons)]
  RISK --> MCC[MCC / reliability dashboard]
  RISK --> WO[Auto-drafted inspection work order<br/>in M&E system, engineer approval]
  WO --> SHOP
  SHOP --> LBL[Label + feedback store<br/>removal, finding, engineer verdict]
  LBL --> TRAIN[Retraining pipeline<br/>time split, threshold re-selection]
  FS --> TRAIN
  TRAIN --> REG[(Model registry<br/>champion / challenger)]
  REG --> SCORE
  RISK --> MON[Monitoring: alert rate, PSI,<br/>base sensor offsets, lot reliability,<br/>realised recall, lag 30 cycles]
  MON --> TRAIN
```

**Deployment**
* A daily batch job ([score.py](../src/pdm/score.py)) runs after the overnight data loads. Real-time scoring is not needed for a 30-cycle horizon.
* Feature definitions are shared between training and serving: the same `FeatureBuilder` object is serialised with the model.
* Roll-out: first 4–8 weeks in **shadow mode** (alerts logged but not actioned), then one fleet or base, then the whole fleet.

**Integration with MRO workflows**
* Alerts become *draft* inspection work orders in the M&E system. Each work order carries the risk score, the top reasons, the recent fault messages and the sensor trend plot.
* An engineer approves, defers or rejects each draft, and the decision is captured as feedback.
* Alerts are deduplicated per component: one open work order until it is closed.
* Stores and logistics use the list to pre-position spares at the station where the aircraft will overnight.
* A hard cap (top 5% of active components, `apply_alert_cap` in the scoring code) protects the daily budget if the score distribution shifts. On test the cap never had to act.
* A **lightweight MCC dashboard** demonstrates this workflow: [docs/dashboard/index.html](dashboard/index.html). It is a single static file generated by the pipeline. It shows the daily risk list with reasons, approve / defer / reject buttons, CSV export of work-order drafts, and drift alerts. The PRD does not require a UI; the dashboard exists to show the triage and feedback loop end to end. In production, the system of record remains the M&E work order.

![Dashboard](figures/dashboard.png)

**Monitoring**

| What | Signal | Action threshold |
|---|---|---|
| Data quality | Freshness, missing rate per channel and tail, out-of-range rate | Missing rate > 2× baseline, or no data for 48 h |
| Input drift | Monthly PSI per feature against the training reference | PSI > 0.2 on a top-10 feature |
| Sensor or ACMS changes | Base-vs-fleet offset, year over year | Absolute offset > 0.5σ |
| Output | Daily alerts per 100, score PSI | > 4.5 per 100 for 3 days, or PSI > 0.2 |
| Outcomes (lagged ~30 cycles) | Realised event recall, precision, early-warning rate, NFF rate of alert-driven removals | Recall < 80% on a rolling quarter |
| Reliability | Unscheduled removal rate per part number and lot | Lot rate > 1.5× fleet rate |

**Retraining**
* Scheduled monthly on a rolling window, for example the last 24 months, with the same time split. The threshold is re-selected on the most recent validation window.
* Triggered early by the monitoring rules above.
* A challenger is promoted only if it beats the champion on the most recent out-of-time window on both recall at budget and false work orders.
* Adding a new part number requires at least about 30 historical removals. Until then, a pooled model is used with part number as a feature.

**Governance**
* The tool is decision support. Airworthiness decisions stay with certifying staff and are taken under the approved maintenance programme.
* Training data, code version and model are versioned together.

## 11. Limitations and future improvements

* **Synthetic data:** the signal-to-noise ratio, the share of unpredictable removals (about 14%) and the cost figures are assumptions. Absolute numbers will differ on real data. The pipeline is the deliverable, and the first step on real data is to recalibrate the simulator to observed MTBUR and NFF rates.
* **Recall ceiling:** sudden failures and NFF-type removals are about 14% of events and are essentially undetectable from these signals. Recall above about 89% would need new data: ACMS high-frequency snapshots, borescope findings, or BITE/LRU internal logs.
* **Label definition:**
  * Scheduled removals inside the horizon are treated as negatives. They could instead be handled as censored observations.
  * NFF removals are positives here. The business may want a separate "will be removed but NFF" class to *prevent* unnecessary removals.
* **Model choices for later:**
  * A survival or time-to-event model (for example discrete-time hazard or gradient-boosted Cox) would give a horizon-free remaining-life estimate and handle censoring explicitly.
  * Hyperparameter tuning was minimal. Time-series cross-validation with several folds would give confidence intervals; currently only one test window is used.
  * Probability calibration (isotonic regression on validation) would let planners read the score as a true probability.
  * The cost model is per-fleet and illustrative. It should be replaced with finance-approved AOG and delay costs per station.
* **Workflow effects:** once the model is used, alerted components get removed early, which suppresses the label the model was trained on. Retraining must use the "removal planned because of alert" flag and the shop findings to keep labels unbiased.

## Appendix A: Data dictionary

| Table | Key columns |
|---|---|
| `aircraft` | aircraft_id, registration, aircraft_type, base, climate_zone, delivery_date, in_service_from |
| `components` | serial_number, part_number, part_description, manufacturer_lot, manufacture_date |
| `flight_cycles` | aircraft_id, date, flight_cycles, flight_hours |
| `installations` | install_id, serial_number, part_number, aircraft_id, position, install_date, csn_at_install, cso_at_install, removal_date, removal_type (`UNSCHEDULED`/`SCHEDULED`), removal_reason, shop_finding (`CONFIRMED`/`NFF`/`SERVICEABLE`/`OVERHAULED`) |
| `sensor_readings` | date, aircraft_id, position, serial_number, temp, vibration, pressure, current (daily aggregates; `-9999` = sensor dropout) |
| `fault_codes` | date, aircraft_id, position, ata_chapter, fault_code, fault_text, severity (1 = advisory, 2–3 = caution/warning) |
| `maintenance_actions` | date, aircraft_id, position, action_type (`TROUBLESHOOTING`, `MEL_DEFERRAL`, `SCHEDULED_INSPECTION`) |
| `simulation_truth` | install_id, removal_cause_truth. **Evaluation only, never used for training** |

## Appendix B: Reproduce

```bash
pip install -r requirements.txt && pip install -e .
python -m pdm.simulate          # writes data/raw/*.csv (seed 42, about 7 s)
python -m pdm.pipeline          # features, models, threshold, explanations, monitoring -> docs/
python -m pdm.score --date 2025-06-30 --out risk_list.csv
python -m pdm.dashboard         # regenerate docs/dashboard/index.html
pytest -q
```
