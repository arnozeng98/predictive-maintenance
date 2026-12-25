# Predictive Maintenance – Unscheduled Component Removal Risk

Proof of concept that predicts whether an aircraft component will have an unscheduled removal within the next 30 flight cycles. Every component gets a daily risk score with reasons, within an alert budget of at most 5 alerts per 100 active components.

| | |
|---|---|
| 🖥 [MCC risk dashboard (live demo)](dashboard/) | Daily risk list, SHAP reasons, approve / defer / reject, drift alerts |
| 📄 [PoC report](report.md) | Approach, results, design decisions, limitations |
| 🛠 [Technical specification (TSD)](tsd.md) | Data contracts, features, model, scoring service, APIs, monitoring |
| 🧭 [Architecture Decision Records (pptx)](adr/Predictive-Maintenance_ADR.pptx) | 13 ADRs with alternatives and trade-offs |
| 🗺 [Architecture diagram (draw.io)](architecture/architecture.drawio) | AWS reference architecture; PoC components highlighted |
| 📦 [Mock dataset (OneDrive)](https://1drv.ms/u/c/df68911c068015b1/IQDhiMQDs_78QLkRmHM03RYLAZsi456u04OmU-4OskKvY5M?e=FW0ynE) | 8 CSV tables, reproducible with `python -m pdm.simulate` |
| 💻 [Source code](https://github.com/arnozeng98/predictive-maintenance) | Python package `pdm`, tests, tools |

**Test-period results (LightGBM):** 86.7% of unscheduled removals detected at 2.6 alerts per 100 active components on average (3.7 on the worst day), with 12 false work orders against 132 for the rule baseline.

![Architecture](architecture/architecture.png)
