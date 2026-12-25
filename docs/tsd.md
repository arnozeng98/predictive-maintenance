# Technical Specification Document (TSD)

**System:** Predictive maintenance – unscheduled component removal risk
**Version:** 1.0 (PoC → production design)
**Related:**
* [PRD](prd.md)
* [PoC report](report.md)
* [Architecture Decision Records (ADR deck)](adr/Predictive-Maintenance_ADR.pptx)
* [Architecture diagram (draw.io)](architecture/architecture.drawio)

---

## 1. Purpose and scope

This document specifies how the predictive-maintenance model is built, served, integrated and operated. The model scores every installed, tracked component **once per day** with the probability that it will have an **unscheduled removal within the next 30 flight cycles**. It turns the scores into a capped daily alert list, with reasons, for Maintenance Control (MCC) and Reliability Engineering.

**In scope**
* Data ingestion contracts
* Feature and label definitions
* Model training and selection
* Threshold policy
* Batch scoring
* Risk API, work-order integration and dashboard
* Monitoring and retraining
* Security and operations

**Out of scope**
* Airworthiness decisions. The system is advisory only; certifying staff decide under the approved maintenance programme.
* Engine health monitoring (EHM) handled by OEM programmes.
* Real-time in-flight alerting.

## 2. System context

![Architecture](architecture/architecture.png)

The source is [architecture.drawio](architecture/architecture.drawio). It can be edited in draw.io or regenerated with `python tools/build_architecture.py`. Components with a **red frame and ★ PoC badge** are implemented and validated in this repository; unmarked services are the production target.

| Layer | PoC implementation (this repo) | Production component |
|---|---|---|
| Sources | `pdm.simulate` (mock tables) | ACMS/QAR downlink, CMS fault messages, AMOS/TRAX M&E system, shop findings |
| Ingest and store | CSV files in `data/raw` | Kinesis Data Firehose, AWS Transfer Family, S3 data lake (raw, curated, labels), Glue ETL with Data Quality |
| Features | `pdm.features.FeatureBuilder` | Same code packaged in a container; SageMaker Feature Store (offline + online) |
| Training | `pdm.pipeline` | SageMaker Pipelines, Model Registry, ECR |
| Scoring | `pdm.score` | EventBridge Scheduler → Step Functions → SageMaker Batch Transform → Aurora PostgreSQL |
| Serving and integration | `docs/dashboard/index.html` | App Runner dashboard, API Gateway Risk API, Lambda work-order sync, SNS |
| Monitoring | `pdm.monitoring`, `docs/results/*` | SageMaker Model Monitor, CloudWatch dashboards and alarms, EventBridge retrain rule |

## 3. Functional requirements

| ID | Requirement | PoC evidence |
|---|---|---|
| FR-1 | Produce a risk score in [0, 1] for every active component every day | `pdm.score`; [risk_scores_2025-06-30.csv](results/risk_scores_2025-06-30.csv) |
| FR-2 | Flag alerts so that ≥ 80% of unscheduled removals are detected within their 30-cycle window | 86.7% event recall on test |
| FR-3 | No more than 5 alerts per 100 active components per day | Mean 2.6, maximum 3.7; hard cap enforced by `apply_alert_cap` |
| FR-4 | Give the top reasons behind each alert in maintenance language | `pdm.explain.top_drivers` (TreeSHAP) |
| FR-5 | Score new components and new aircraft with no history | Per-installation features, peer normalisation; see report §9 |
| FR-6 | Tolerate missing and late data | Native missing-value handling; stress test −30% sensors → recall unchanged |
| FR-7 | Detect data, sensor and concept drift and trigger retraining | PSI, base sensor-offset and lot-reliability monitors (§11) |
| FR-8 | Create draft inspection work orders and capture the engineer's decision | Dashboard approve / defer / reject → production Lambda to M&E API (§9.2) |
| FR-9 | Compare at least two models and select by a documented rule | Rule baseline vs logistic regression vs LightGBM; selected by validation PR-AUC |

## 4. Non-functional requirements

| Category | Requirement |
|---|---|
| Timeliness | Risk list available by **04:00 local** each day. Scoring window is 02:00–03:30; end-to-end run < 30 min for 5,000 components. The PoC scores 644 components in < 10 s |
| Availability | Daily job success ≥ 99% per month. On failure, the previous day's list stays visible, marked "stale" |
| Data freshness | Sensor data ≤ 24 h old. Components with no reading for > 7 days are flagged `data_stale` |
| Scalability | Linear in number of components. Feature build is vectorised (565k snapshot rows in ~4 s) |
| Reproducibility | Every score is traceable to its model version, feature code version, threshold and input snapshot date |
| Security | Encryption at rest (KMS) and in transit (TLS 1.2+). Least-privilege IAM. No personal data. M&E credentials in Secrets Manager |
| Auditability | CloudTrail for the platform. Immutable risk-table history (append-only, partitioned by date). Engineer decisions logged |
| Explainability | Every alert carries its top-3 SHAP contributions and the raw feature values |

## 5. Data specification

### 5.1 Source tables (data contracts)

| Table | Grain | Key | Refresh | Critical fields |
|---|---|---|---|---|
| `aircraft` | aircraft | `aircraft_id` | on change | type, base, climate zone, delivery date, in-service date |
| `components` | serial | `serial_number` | on change | part number, manufacturer lot, manufacture date |
| `flight_cycles` | aircraft × day | (`aircraft_id`, `date`) | daily | flight cycles, flight hours |
| `installations` | installation | `install_id` | event | serial, aircraft, position, install date, CSN and CSO at install, removal date, removal type, removal reason, shop finding |
| `sensor_readings` | serial × day | (`aircraft_id`, `position`, `serial_number`, `date`) | daily | temp, vibration, pressure, current (daily aggregates) |
| `fault_codes` | message | (`aircraft_id`, `position`, `date`, `fault_code`) | daily | ATA chapter, severity 1–3 |
| `maintenance_actions` | action | (`aircraft_id`, `position`, `date`, `action_type`) | daily | troubleshooting, MEL deferral, inspection |

The full column list is in [report Appendix A](report.md#appendix-a-data-dictionary).

### 5.2 Data quality rules (Glue Data Quality / `FeatureBuilder`)

| Rule | Action |
|---|---|
| Sensor sentinel `-9999` | Convert to null |
| Value outside median ± 12·MAD per (part number, sensor), fitted on training data | Convert to null; count logged (3,840 in PoC) |
| Duplicate primary key | Keep the last record; alert if > 0.1% of rows |
| Installation overlap: two serials at one position on the same day | Reject the batch; raise a data-owner ticket |
| Missing daily load for > 48 h for an aircraft | Flag `data_stale` for its components |
| Missing-value rate per channel > 2× the 30-day baseline | CloudWatch alarm |

### 5.3 Label definition

```
label(component, day t) = 1  if removal_type == UNSCHEDULED
                              and cum_cycles(aircraft, removal_date) - cum_cycles(aircraft, t) <= 30
                          0  otherwise
```

* A row whose following 30 cycles are not yet observed is **unlabelled** and excluded from training.
* Scheduled removals inside the horizon are labelled 0.
* NFF removals are labelled 1, because they are still unscheduled removals.

## 6. Feature specification

All features are computed **as of the end of day t, from data dated ≤ t**. Rolling windows restart at every installation.

| Family | Features | Definition |
|---|---|---|
| Sensor (×4 channels) | `{s}_dev3`, `{s}_dev7` | Mean over 3 and 7 days of the peer residual r = (x − median of same part number, same base, same day) / σ_part |
| | `{s}_delta7` | `dev7` minus the unit's own baseline (mean of its first 20 residuals after installation; needs ≥ 5) |
| | `{s}_trend` | `dev7(t)` − `dev7(t − 7)` |
| Data availability | `sensor_readings_7d`, `days_since_reading` | Count of days with any reading; days since the last reading (capped at 365) |
| Fault log | `faults_{3,7,30}d`, `severe_faults_{7,30}d`, `days_since_fault` | Counts at the position since installation; severity ≥ 2 counts as severe |
| Maintenance log | `troubleshooting_30d`, `mel_30d` | Counts at the position since installation |
| Usage | `csn`, `cso`, `cycles_since_install`, `days_since_install`, `cycles_7d`, `cycles_30d` | From the installation record plus cumulative aircraft cycles |
| Serial history | `prior_installs`, `prior_unscheduled_removals`, `prior_nff_removals` | Counted over earlier installations of the same serial |
| Context | `part_number`, `aircraft_type`, `climate_zone` (categorical), `aircraft_age_years` | Master data |

There are 39 features. Identifiers (serial, tail, lot) are deliberately excluded.

## 7. Model specification

| Item | Specification |
|---|---|
| Algorithm | LightGBM binary classifier (`pdm.models.LightGBMModel`) |
| Hyperparameters | learning_rate 0.03, num_leaves 31, min_child_samples 200, subsample 0.8, colsample 0.8, λ₂ = 5, scale_pos_weight 10, up to 3,000 trees with early stopping (200 rounds) on validation average precision |
| Baselines | Rule baseline (fault counts); logistic regression with median imputation, missing indicators, scaling, ±20σ clipping, one-hot encoding, `alpha=10`, balanced class weights |
| Split | Train ≤ 2024-06-30 \| 14-day embargo \| validation 2024-07-15 → 2024-12-31 \| embargo \| test 2025-01-15 → 2025-06-30. Rows are kept only if their label was known at the cutoff. 15% of aircraft are held out of train and validation |
| Selection rule | Champion = highest validation PR-AUC. The champion must also meet FR-2 and FR-3 on validation |
| Threshold policy | Among thresholds with mean daily alerts ≤ 4.5 per 100 (90% of budget) **and** event recall ≥ 80% on validation, choose the one with the lowest expected cost (see the cost table below). Current value: 0.388 |
| Alert cap | At most ⌊0.05 × active components⌋ alerts per day; highest scores win (`apply_alert_cap`) |
| Explainability | LightGBM TreeSHAP (`pred_contrib=True`); top-3 positive contributions per row |
| Artefact | `model.joblib` = {fitted `FeatureBuilder` (cleaning bounds, scales), model, threshold, feature list} |

Costs used by the threshold policy:

| Outcome | Cost |
|---|---|
| Missed removal | $30k |
| Planned removal | $8k |
| False work order | $1.5k |

## 8. Batch scoring service

```mermaid
sequenceDiagram
  participant EB as EventBridge 02:00
  participant SF as Step Functions
  participant DQ as Glue DQ
  participant FS as Feature Store
  participant BT as Batch Transform
  participant DB as Aurora risk table
  participant L as Lambda WO sync
  participant ME as M&E system
  EB->>SF: start(run_date)
  SF->>DQ: validate yesterday's loads
  DQ-->>SF: pass / warn / fail
  SF->>FS: build point-in-time features (run_date)
  SF->>BT: score with Registry "Approved" model
  BT->>DB: upsert risk rows (append-only partition)
  SF->>L: new alerts
  L->>ME: draft inspection work orders (idempotent)
  L-->>SF: WO ids
```

**Failure handling**

| Failure | Action |
|---|---|
| Data quality check fails | Score with yesterday's features; mark all rows `data_stale`; page the on-call data engineer |
| Scoring fails | Retry twice; then keep the previous list visible, marked "stale", and notify MCC |
| M&E API unavailable | Queue the work orders (SQS dead-letter queue) and replay; the dashboard still shows the alerts |

**Risk table schema (`risk_daily`)**

| Column | Type | Notes |
|---|---|---|
| run_date | date | Partition key |
| aircraft_id, position, part_number, serial_number | text | |
| risk_score | float | Calibrated as a model score, not a guaranteed probability |
| alert | bool | After the cap |
| status | enum | ALERT / WATCH (≥ ½ threshold) / NORMAL / DATA_STALE |
| reasons | jsonb | `[{feature, description, value, shap}] × 3` |
| model_version, feature_version, threshold | text / float | Traceability |
| work_order_id, engineer_decision, decision_ts | text / enum / timestamp | Written back by the integration |

## 9. Interfaces

### 9.1 Risk API (API Gateway, read-only, IAM / OIDC auth)

| Method | Path | Returns |
|---|---|---|
| GET | `/v1/risk?date=YYYY-MM-DD&alert=true&part_number=` | Daily risk list (paged) |
| GET | `/v1/risk/{serial_number}/history?from=&to=` | Score and reason history of one component |
| GET | `/v1/model` | Active model version, threshold, validation metrics |
| POST | `/v1/decisions` | `{serial_number, run_date, decision: APPROVE\|DEFER\|REJECT, comment}` from the dashboard |

### 9.2 Work-order draft payload (Lambda → M&E API)

```json
{
  "source": "PDM-RISK",
  "idempotency_key": "2025-06-30:SN000239",
  "aircraft": "AC025", "position": "FPU-CTR_TK", "part_number": "FPU-2801", "serial_number": "SN000239",
  "type": "INSPECTION", "priority": "NEXT_NIGHT_STOP",
  "title": "Predictive alert: fuel boost pump unscheduled-removal risk 0.99",
  "reasons": ["36 severe faults in 30 days", "pressure -2.9σ vs own baseline"],
  "evidence_url": "https://pdm.example/risk/SN000239?date=2025-06-30",
  "requires_engineer_approval": true
}
```

**Deduplication**
* There is at most one open predictive work order per serial.
* Further alerts for the same serial are attached to the open work order as evidence, not raised as new work orders.

### 9.3 Notifications

An SNS daily digest goes to MCC and Reliability. It contains the number of alerts, any new aircraft or part hot spots, and any open drift alarms. Microsoft Teams and email are subscribers.

## 10. Dashboard

The PoC dashboard is [docs/dashboard/index.html](dashboard/index.html). It is generated by `python -m pdm.dashboard`, and the pipeline also regenerates it.

| Tab | Content |
|---|---|
| Daily risk list | KPI cards; filter by part number, aircraft and alerts-only; risk bar; ALERT/WATCH status; top-3 reasons; approve / defer / reject; CSV export of work-order drafts |
| Monitoring & drift | Open drift and reliability alerts; monthly alert rate, realised recall and PSI with threshold highlighting; charts |
| Model performance | Model comparison, segment performance, operating curve, global drivers |

![Dashboard](figures/dashboard.png)

## 11. Monitoring specification

| Monitor | Metric | Frequency | Threshold → action |
|---|---|---|---|
| Pipeline health | Job success, duration, row counts | Daily | Failure or ±20% row count → page on-call |
| Data quality | Missing rate per channel and tail, out-of-range rate, freshness | Daily | > 2× baseline or > 48 h stale → data-owner ticket |
| Feature drift | PSI of top-10 features vs training reference | Monthly | PSI > 0.2 → investigate; > 0.25 on two or more features → retrain |
| Sensor / ACMS change | Base-vs-fleet offset, year over year | Monthly | Absolute offset > 0.5σ → engineering review (PoC detected PEK at +0.71σ) |
| Output | Alerts per 100 (daily), risk-score PSI | Daily / monthly | > 4.5 per 100 for 3 days, or PSI > 0.2 → review the threshold |
| Outcome (lagged) | Realised event recall, precision, early-warning rate, NFF rate of alert-driven removals | Monthly, 30-cycle lag | Recall < 80% over a rolling quarter → retrain |
| Reliability | Unscheduled removal rate per part number and lot | Monthly | > 1.5× fleet rate → reliability-board item (PoC detected L24X at 1.9×) |

## 12. Training, release and retraining

1. **Triggers:** monthly schedule, a drift alarm (§11), or the addition of a new part number.
2. **Training pipeline:**
   1. Extract a rolling 24-month window.
   2. Fit `FeatureBuilder` on the training period.
   3. Split: temporal plus aircraft holdout.
   4. Train the challenger.
   5. Select the threshold on the latest validation window.
   6. Evaluate on the latest out-of-time window.
3. **Promotion gate:** the challenger must beat the champion on recall at budget **and** on false work orders on the out-of-time window. It must also pass the leakage tests (`pytest`).
4. **Model card:** required for every release.
5. **Roll-out:**
   1. Shadow mode for 4 weeks: score is logged but no work orders are created.
   2. One fleet or base.
   3. The whole fleet.

   Rollback means switching the Registry "Approved" version.
6. **Feedback labels:** shop findings and engineer decisions are joined back to the risk table. Alerts that led to a planned removal carry `removal_reason = PREDICTIVE`, so that future training does not learn from the model's own interventions without accounting for them.

## 13. Security and compliance

* Data classification: operational and technical, no personal data. Engineer IDs in the decision log are pseudonymised.
* IAM roles per stage (ingest, train, score, integrate); there are no long-lived keys.
* All S3 buckets and the Aurora database are encrypted with KMS. Access is through VPC endpoints only.
* CloudTrail and S3 access logs are retained for 7 years, in line with typical maintenance record retention.
* The output is **advisory**. Work orders require engineer approval, and the system never defers or releases a defect by itself.

## 14. Environments and deployment

| Environment | Purpose | Data |
|---|---|---|
| dev | Experiments, notebooks | Mock dataset (`pdm.simulate`) + sampled production extract |
| staging | Pipeline integration, shadow scoring | Production copy (read-only) |
| prod | Daily scoring, integration | Production |

* Infrastructure as code (AWS CDK or Terraform).
* CI/CD: CodePipeline runs unit and leakage tests, builds the container, deploys to staging, then requires manual approval before prod.

## 15. Testing strategy

| Level | What | Where |
|---|---|---|
| Unit | Window aggregations respect installation boundaries; alert cap; operating-point metrics | [tests/test_pipeline.py](../tests/test_pipeline.py) |
| Leakage | Features at date t are identical when built from data truncated at t; no training label depends on a post-cutoff removal; holdout aircraft absent from training | `tests/test_pipeline.py` |
| Data | Labels only on unscheduled removals within 30 cycles; positive rate within 1–3% | `tests/test_pipeline.py` |
| Model | Promotion gate on the out-of-time window; segment checks (new serials, holdout aircraft, parts) | `pdm.pipeline` outputs |
| Integration | Idempotent work-order creation, M&E API contract tests | Staging |

## 16. Operations runbook (summary)

| Symptom | Likely cause | Action |
|---|---|---|
| Alerts per 100 jump above 4.5 | Sensor or ACMS change, fleet event, or bad data load | Check the base offset monitor and DQ report; the cap protects MCC; consider pausing work-order creation |
| Many `DATA_STALE` components | Data-link or Firehose outage | Check ingestion; scores fall back to fault and log features (recall about 84% with no sensors) |
| Realised recall drops | Concept drift (new lot, modification) | Review the lot reliability monitor; retrain; involve Reliability Engineering |
| Engineers reject many alerts | Threshold too low or poor explanations | Review the rejected sample; recalibrate the cost assumptions |

## 17. Traceability to PRD

| PRD item | Where |
|---|---|
| Compare ≥ 2 models | §7; report §7 |
| Risk score per component | §8, FR-1 |
| Time-based or group-based split | §7; report §5 |
| Explain high-risk predictions | FR-4, §8 reasons; report §8 |
| ≥ 80% recall at ≤ 5 alerts / 100 | FR-2 and FR-3; report §7 |
| New components, missing data, drift | FR-5, FR-6, FR-7, §11; report §9 |
| Deployment, monitoring, retraining, MRO integration | §8–§12; ADR deck |

## 18. Open issues

* Finance-approved AOG and delay costs per station are needed to replace the illustrative cost model.
* Whether NFF removals should be a separate target, to *avoid* unnecessary removals.
* Probability calibration (isotonic regression) before the score is shown as a percentage to planners.
* M&E vendor API capabilities for draft work orders (AMOS vs TRAX) need confirmation.
