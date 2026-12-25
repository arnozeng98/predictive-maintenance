"""End-to-end proof of concept: features -> split -> models -> threshold -> explain -> monitor -> report artefacts.

Run with `python -m pdm.pipeline` after generating the mock data with `python -m pdm.simulate`.
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from pdm import config as C  # noqa: E402
from pdm.dashboard import build as build_dashboard  # noqa: E402
from pdm.data import load_raw, load_truth  # noqa: E402
from pdm.evaluation import (  # noqa: E402
    alerts_per_100,
    apply_alert_cap,
    event_table,
    operating_point,
    ranking_metrics,
    select_threshold,
    threshold_curve,
)
from pdm.explain import driver_family, global_importance, top_drivers  # noqa: E402
from pdm.features import FEATURE_DESCRIPTIONS, FEATURES, SENSORS, FeatureBuilder  # noqa: E402
from pdm.models import LightGBMModel, LogisticModel, RuleBaseline  # noqa: E402
from pdm.monitoring import base_sensor_offset, monthly_psi  # noqa: E402
from pdm.split import make_splits  # noqa: E402

OP_COLS = [
    "alerts_per_100_mean",
    "alerts_per_100_p95",
    "alerts_per_100_max",
    "event_recall",
    "events",
    "snapshot_recall",
    "snapshot_precision",
    "median_lead_cycles",
    "work_orders",
    "early_warning_work_orders",
    "false_work_orders",
    "net_saving",
]


def to_md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f(v) for v in row]) + " |")
    return "\n".join(lines) + "\n"


def mask_sensors(raw: dict[str, pd.DataFrame], frac: float, start: str, seed: int = C.SEED) -> dict[str, pd.DataFrame]:
    out = dict(raw)
    s = raw["sensor_readings"].copy()
    rng = np.random.default_rng(seed)
    in_window = (s.date >= pd.Timestamp(start)).to_numpy()
    for sensor in SENSORS:
        m = in_window & (rng.random(len(s)) < frac)
        s.loc[m, sensor] = np.nan
    out["sensor_readings"] = s
    return out


def data_summary(raw: dict[str, pd.DataFrame], fb: FeatureBuilder, df: pd.DataFrame) -> dict:
    s = raw["sensor_readings"]
    sentinel = int((s[SENSORS] == -9999).sum().sum())
    framed = fb._sensor_frame(raw)
    before = int(framed[SENSORS].isna().sum().sum())
    after = int(fb._apply_bounds(framed.copy())[SENSORS].isna().sum().sum())
    inst = raw["installations"]
    return dict(
        tables={k: int(len(v)) for k, v in raw.items()},
        aircraft=int(len(raw["aircraft"])),
        components=int(raw["components"].serial_number.nunique()),
        positions=int(inst.groupby(["aircraft_id", "position"]).ngroups),
        removals=inst.removal_type.value_counts().to_dict(),
        shop_findings=inst.shop_finding.value_counts().to_dict(),
        snapshots=int(len(df)),
        positive_rate=float(df.label.mean()),
        sensor_missing_rate={k: float(v) for k, v in s[SENSORS].isna().mean().items()},
        sentinel_values=sentinel,
        outliers_removed_by_bounds=after - before,
        components_moved_between_aircraft=int((inst.groupby("serial_number").aircraft_id.nunique() > 1).sum()),
    )


def main() -> None:
    for d in (C.FIG_DIR, C.RESULTS_DIR, C.ARTIFACT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    truth = load_truth().set_index("install_id").removal_cause_truth

    print("Building features ...")
    fb = FeatureBuilder().fit(raw, C.TRAIN_END)
    df = fb.transform(raw)
    cum = fb.cumulative_cycles(raw)
    sp = make_splits(df, raw, cum)
    train, val, test = sp["train"], sp["val"], sp["test"]
    metrics: dict = {"data": data_summary(raw, fb, df)}
    metrics["split"] = {
        k: dict(rows=int(len(v)), positives=int(v.label.sum()), positive_rate=float(v.label.mean()),
                start=str(v.date.min().date()), end=str(v.date.max().date()), aircraft=int(v.aircraft_id.nunique()))
        for k, v in (("train", train), ("val", val), ("test", test))
    }
    metrics["split"]["holdout_aircraft"] = sp["holdout_aircraft"]

    # ------------------------------------------------------------- models
    print("Training models ...")
    models = [RuleBaseline(), LogisticModel(), LightGBMModel()]
    scores, comparison, curves, thresholds = {}, [], {}, {}
    for m in models:
        m.fit(train, train.label, X_val=val, y_val=val.label)
        sv, st = m.predict_proba(val)[:, 1], m.predict_proba(test)[:, 1]
        scores[m.name] = (sv, st)
        thr, _ = select_threshold(val, sv)
        thresholds[m.name] = thr
        curves[m.name] = threshold_curve(test, st)
        for split_name, d, s in (("val", val, sv), ("test", test, st)):
            row = dict(model=m.name, split=split_name, **ranking_metrics(d.label.to_numpy(), s))
            row.update({k: v for k, v in operating_point(d, s, thr).items() if k in OP_COLS})
            comparison.append(row)
    comp = pd.DataFrame(comparison)
    metrics["model_comparison"] = comp.to_dict(orient="records")
    metrics["thresholds"] = thresholds
    val_rank = comp[comp.split == "val"].set_index("model")
    champion_name = val_rank.pr_auc.idxmax()
    champion = next(m for m in models if m.name == champion_name)
    metrics["champion"] = champion_name
    if isinstance(champion, LightGBMModel):
        metrics["lightgbm_best_iteration"] = int(champion.clf.best_iteration_)
    thr = thresholds[champion_name]
    st = scores[champion_name][1]
    test = test.assign(risk_score=st, alert=apply_alert_cap(test, st, thr))
    metrics["alert_cap_binding_days"] = int(
        (pd.Series(st >= thr, index=test.index).groupby(test.date).sum() > test.groupby("date").size() * C.MAX_ALERTS_PER_100 / 100).sum()
    )

    # ------------------------------------------------------ segment analysis
    seg_rows = []

    def seg(name: str, mask: pd.Series) -> None:
        d = test[mask]
        op = operating_point(d, d.risk_score.to_numpy(), thr)
        seg_rows.append(dict(segment=name, rows=len(d), positives=int(d.label.sum()), events=op["events"],
                             event_recall=op["event_recall"], snapshot_recall=op["snapshot_recall"],
                             alerts_per_100=op["alerts_per_100_mean"]))

    seg("all", test.label.notna())
    for s_name in ("seen_aircraft", "holdout_aircraft", "new_delivery"):
        seg(f"aircraft: {s_name}", test.segment_aircraft.eq(s_name))
    seg("serial never seen in training", test.unseen_serial)
    seg("recently installed (<100 cycles)", test.cycles_since_install < 100)
    seg("supplier lot EDP-3001-L24X (drift)", test.serial_number.isin(
        raw["components"].loc[raw["components"].manufacturer_lot.str.endswith("L24X"), "serial_number"]))
    seg("B737 fleet (no vibration channel)", test.aircraft_type.astype(str).eq("B737-800"))
    for pn in sorted(test.part_number.astype(str).unique()):
        seg(f"part {pn}", test.part_number.astype(str).eq(pn))
    segments = pd.DataFrame(seg_rows).set_index("segment")
    metrics["segments"] = segments.reset_index().to_dict(orient="records")

    ev = event_table(test, test.alert.to_numpy())
    ev["true_cause"] = truth.reindex(ev.index).to_numpy()
    by_cause = ev.groupby("true_cause").detected.agg(events="size", recall="mean")
    metrics["recall_by_true_cause"] = by_cause.reset_index().to_dict(orient="records")

    # ------------------------------------------------- missing data stress
    stress = []
    for name, frac in (("as observed", 0.0), ("+30% sensor values missing", 0.3), ("all sensors missing", 1.0)):
        if frac == 0:
            d = test
        else:
            d = fb.transform(mask_sensors(raw, frac, C.VAL_END)).set_index(["install_id", "date"]).loc[
                pd.MultiIndex.from_frame(test[["install_id", "date"]])].reset_index()
            d["label"], d["removal_date"] = test.label.to_numpy(), test.removal_date.to_numpy()
        s = champion.predict_proba(d)[:, 1]
        op = operating_point(d, s, thr)
        stress.append(dict(scenario=name, pr_auc=ranking_metrics(d.label.to_numpy(), s)["pr_auc"],
                           event_recall=op["event_recall"], alerts_per_100=op["alerts_per_100_mean"]))
    stress = pd.DataFrame(stress).set_index("scenario")
    metrics["missing_data_stress_test"] = stress.reset_index().to_dict(orient="records")

    # ------------------------------------------------------- explanations
    print("Explaining ...")
    contrib = champion.contributions(test) if isinstance(champion, LightGBMModel) else None
    last_day = test.date.max()
    today = test[test.date == last_day].copy()
    today["top_drivers"] = top_drivers(contrib.loc[today.index], today)
    today["outcome_next_30_cycles"] = np.where(
        today.label.eq(1), "UNSCHEDULED REMOVAL", "no unscheduled removal")
    risk_cols = ["aircraft_id", "position", "part_number", "serial_number", "risk_score", "alert",
                 "outcome_next_30_cycles", "top_drivers"]
    risk_list = today.sort_values("risk_score", ascending=False)[risk_cols]
    risk_list.to_csv(C.RESULTS_DIR / f"risk_scores_{last_day.date()}.csv", index=False, float_format="%.4f")
    metrics["risk_list_day"] = dict(date=str(last_day.date()), active=int(len(today)), alerts=int(today.alert.sum()),
                                    removals_next_30=int(today.label.sum()),
                                    removals_caught=int((today.alert & today.label.eq(1)).sum()))

    # Case studies: caught degradation, false alert, missed removal
    test["cause"] = test.install_id.map(truth)
    cases = {}
    tp = test[test.alert & test.label.eq(1) & test.cause.eq("DEGRADATION")]
    fp = test[test.alert & test.label.eq(0) & ~(test.cycles_to_removal <= 3 * C.HORIZON_CYCLES)]
    fn_events = ev[~ev.detected]
    fn = test[test.install_id.isin(fn_events.index) & test.label.eq(1)]
    for name, d in (("true_alert", tp), ("false_alert", fp), ("missed_removal", fn)):
        if len(d):
            idx = d.risk_score.idxmax() if name != "missed_removal" else d.sort_values("cycles_to_removal").index[0]
            cases[name] = idx
    case_rows = []
    for name, idx in cases.items():
        r = test.loc[idx]
        c = contrib.loc[idx, FEATURES].sort_values(key=np.abs, ascending=False).head(5)
        case_rows.append(dict(
            case=name, date=str(r.date.date()), aircraft=r.aircraft_id, position=r.position, serial=r.serial_number,
            risk_score=float(r.risk_score), alert=bool(r.alert), label=int(r.label),
            cycles_to_removal=None if np.isnan(r.cycles_to_removal) else float(r.cycles_to_removal),
            true_cause=r.cause, shop_finding=raw["installations"].set_index("install_id").shop_finding.get(r.install_id),
            drivers=[dict(feature=FEATURE_DESCRIPTIONS[f], value=None if pd.isna(r[f]) else (str(r[f]) if f in ("part_number", "aircraft_type", "climate_zone") else float(r[f])),
                          shap=float(v)) for f, v in c.items()],
        ))
    metrics["case_studies"] = case_rows

    imp = global_importance(contrib)
    fam = imp.groupby(imp.index.map(driver_family)).sum()
    alert_imp = global_importance(contrib.loc[test.index[test.alert]])
    fam_alert = alert_imp.groupby(alert_imp.index.map(driver_family)).sum()
    metrics["global_importance_top15"] = imp.head(15).to_dict()
    metrics["importance_by_family"] = (fam / fam.sum()).to_dict()
    metrics["importance_by_family_alerted_rows"] = (fam_alert / fam_alert.sum()).to_dict()
    lr = next(m for m in models if m.name == "logistic_regression")
    coef = pd.Series(lr.pipe.named_steps["clf"].coef_[0], index=lr.pipe.named_steps["pre"].get_feature_names_out())
    metrics["logistic_top_coefficients"] = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10).to_dict()

    # --------------------------------------------------------- monitoring
    print("Monitoring ...")
    val_scored = val.assign(risk_score=scores[champion_name][0])
    top_feats = list(imp.head(6).index)
    num_top = [f for f in top_feats if f not in ("part_number", "aircraft_type", "climate_zone")]
    psi_tab = monthly_psi(val_scored, test, ["risk_score"] + num_top)
    monthly = pd.DataFrame({
        "alerts_per_100": alerts_per_100(test, test.alert.to_numpy()).groupby(lambda d: str(d.to_period("M"))).mean(),
        "event_recall": ev.groupby(ev.removal_date.dt.to_period("M").astype(str)).detected.mean(),
        "removals": ev.groupby(ev.removal_date.dt.to_period("M").astype(str)).size(),
    })
    monthly = monthly.join(psi_tab.add_prefix("psi_")).dropna(subset=["alerts_per_100"])
    metrics["monitoring_monthly"] = monthly.reset_index(names="month").to_dict(orient="records")
    sensors_clean = fb._apply_bounds(fb._sensor_frame(raw))
    offset = base_sensor_offset(sensors_clean, "temp")
    metrics["temp_base_offset_yoy"] = offset.round(2).reset_index(names="month").to_dict(orient="records")

    inst = raw["installations"].merge(raw["components"][["serial_number", "manufacturer_lot"]], on="serial_number")
    edp = inst[inst.part_number.eq("EDP-3001") & inst.install_date.ge("2024-09-01")].copy()
    edp["lot_group"] = np.where(edp.manufacturer_lot.str.endswith("L24X"), "L24X (new supplier lot)", "other lots")
    edp_end = edp.removal_date.fillna(raw["flight_cycles"].date.max())
    edp["days_installed"] = (edp_end - edp.install_date).dt.days.clip(lower=1)
    edp["unsched"] = edp.removal_type.eq("UNSCHEDULED")
    lot_rel = edp.groupby("lot_group").agg(installs=("install_id", "size"), unscheduled=("unsched", "sum"),
                                           unit_days=("days_installed", "sum"))
    lot_rel["unscheduled_per_1000_unit_days"] = 1000 * lot_rel.unscheduled / lot_rel.unit_days
    metrics["edp_lot_reliability_since_2024_09"] = lot_rel.reset_index().to_dict(orient="records")

    # ------------------------------------------------------------ figures
    print("Plotting ...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, (sv, st_) in scores.items():
        p, r, _ = precision_recall_curve(test.label, st_)
        axes[0].plot(r, p, label=f"{name} (AP={ranking_metrics(test.label.to_numpy(), st_)['pr_auc']:.2f})")
        cv = curves[name]
        axes[1].plot(cv.alerts_per_100_mean, cv.event_recall, marker=".", label=name)
    axes[0].set(xlabel="Recall (snapshot)", ylabel="Precision", title="Precision-recall, test period")
    axes[1].axhline(C.TARGET_RECALL, color="red", ls="--", lw=1, label="80% recall target")
    axes[1].axvline(C.MAX_ALERTS_PER_100, color="grey", ls="--", lw=1, label="5 alerts / 100 budget")
    op = operating_point(test, st, thr)
    axes[1].scatter([op["alerts_per_100_mean"]], [op["event_recall"]], s=120, facecolors="none", edgecolors="k",
                    label="chosen threshold", zorder=5)
    axes[1].set(xlabel="Mean daily alerts per 100 active components", ylabel="Removal (event) recall",
                title="Operating curve, test period", xlim=(0, 12))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "model_comparison.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    top = imp.head(15)[::-1]
    colors = [{"sensor": "tab:blue", "fault/maintenance log": "tab:orange", "usage/context": "tab:green",
               "data availability": "tab:grey"}[driver_family(f)] for f in top.index]
    ax.barh([FEATURE_DESCRIPTIONS[f] for f in top.index], top.to_numpy(), color=colors)
    ax.set(xlabel="mean |SHAP| (log-odds)", title="Global drivers of risk (LightGBM, test)")
    ax.legend(handles=[Patch(color=c, label=l) for l, c in (("sensor", "tab:blue"), ("fault/maintenance log", "tab:orange"),
                                                             ("usage/context", "tab:green"))], loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)

    if "true_alert" in cases:
        idx = cases["true_alert"]
        c = contrib.loc[idx, FEATURES]
        c = c.reindex(c.abs().sort_values(ascending=False).index).head(10)[::-1]
        r = test.loc[idx]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh([f"{FEATURE_DESCRIPTIONS[f]} = {r[f] if f in ('part_number','aircraft_type','climate_zone') else round(float(r[f]), 2)}"
                 for f in c.index], c.to_numpy(), color=np.where(c > 0, "tab:red", "tab:blue"))
        ax.set(xlabel="SHAP contribution (log-odds)",
               title=f"{r.aircraft_id} {r.position} {r.serial_number}, {r.date.date()}\nrisk {r.risk_score:.3f}, "
                     f"removed {r.cycles_to_removal:.0f} cycles later")
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "example_explanation.png", dpi=130)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    daily = alerts_per_100(test, test.alert.to_numpy())
    axes[0].plot(daily.index, daily.to_numpy(), lw=1)
    axes[0].axhline(C.MAX_ALERTS_PER_100, color="red", ls="--", lw=1)
    axes[0].set(title="Daily alerts per 100 active components (test)", ylim=(0, 8))
    axes[0].tick_params(axis="x", rotation=30)
    for col in psi_tab.columns:
        axes[1].plot(psi_tab.index, psi_tab[col], marker="o", label=col if col == "risk_score" else FEATURE_DESCRIPTIONS.get(col, col))
    axes[1].axhline(0.2, color="red", ls="--", lw=1)
    axes[1].set(title="Monthly PSI vs validation period", ylabel="PSI")
    axes[1].legend(fontsize=7)
    axes[1].tick_params(axis="x", rotation=30)
    for base in offset.columns:
        axes[2].plot(offset.index, offset[base], marker=".", label=base, lw=2.5 if base == "PEK" else 1)
    axes[2].axhline(0.5, color="red", ls="--", lw=1)
    axes[2].axhline(-0.5, color="red", ls="--", lw=1)
    axes[2].set(title="Raw temp sensor: base offset vs fleet, YoY change", ylabel="sigma")
    axes[2].legend(fontsize=7, ncol=2)
    axes[2].tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "monitoring.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------ outputs
    show = comp.set_index(["model", "split"])[["pr_auc", "roc_auc"] + OP_COLS]
    show.index = [f"{m} / {s}" for m, s in show.index]
    show.index.name = "model / split"
    (C.RESULTS_DIR / "model_comparison.md").write_text(to_md(show), encoding="utf-8")
    (C.RESULTS_DIR / "segments.md").write_text(to_md(segments), encoding="utf-8")
    (C.RESULTS_DIR / "missing_data_stress.md").write_text(to_md(stress), encoding="utf-8")
    (C.RESULTS_DIR / "monitoring_monthly.md").write_text(to_md(monthly), encoding="utf-8")
    top10 = risk_list.head(10).set_index("aircraft_id")
    (C.RESULTS_DIR / "example_predictions.md").write_text(to_md(top10, "{:.3f}"), encoding="utf-8")
    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    joblib.dump(dict(feature_builder=fb, model=champion, threshold=thr, features=FEATURES), C.ARTIFACT_DIR / "model.joblib")
    build_dashboard()
    print(to_md(show))
    print(to_md(segments))
    print(to_md(stress))
    print(by_cause)
    print(f"Champion: {champion_name}, threshold={thr:.4f}")


if __name__ == "__main__":
    main()
