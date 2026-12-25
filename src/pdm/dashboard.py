"""Static MCC risk dashboard (single HTML file, no server or external assets).

Built from the pipeline outputs, so it can be opened locally or hosted on GitHub Pages:
    python -m pdm.dashboard   ->  docs/dashboard/index.html
In production the same view would be served by the dashboard app reading the Risk API.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pdm import config as C

OUT = C.DOCS_DIR / "dashboard" / "index.html"


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def build(results_dir: Path = C.RESULTS_DIR, out: Path = OUT) -> Path:
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    day = metrics["risk_list_day"]["date"]
    risk = pd.read_csv(results_dir / f"risk_scores_{day}.csv")
    comp = pd.DataFrame(metrics["model_comparison"])
    test = comp[(comp.model == metrics["champion"]) & (comp.split == "test")].iloc[0]
    offsets = pd.DataFrame(metrics["temp_base_offset_yoy"]).set_index("month")
    last_offsets = offsets.iloc[-1].drop(labels=[], errors="ignore")
    drift = [
        dict(kind="Sensor / ACMS change", subject=f"Base {b} temperature channel",
             detail=f"{v:+.2f}σ vs fleet, year over year (threshold ±0.5σ)")
        for b, v in last_offsets.items() if abs(v) > 0.5
    ]
    for lot in metrics["edp_lot_reliability_since_2024_09"]:
        if lot["lot_group"].startswith("L24X"):
            other = next(x for x in metrics["edp_lot_reliability_since_2024_09"] if x is not lot)
            ratio = lot["unscheduled_per_1000_unit_days"] / other["unscheduled_per_1000_unit_days"]
            if ratio > 1.5:
                drift.append(dict(kind="Reliability", subject="EDP-3001 supplier lot L24X",
                                  detail=f"{lot['unscheduled_per_1000_unit_days']:.1f} vs {other['unscheduled_per_1000_unit_days']:.1f} "
                                         f"unscheduled removals per 1,000 unit-days ({ratio:.1f}× other lots)"))
    data = dict(
        date=day,
        model=metrics["champion"],
        threshold=metrics["thresholds"][metrics["champion"]],
        kpi=dict(active=metrics["risk_list_day"]["active"], alerts=metrics["risk_list_day"]["alerts"],
                 recall=test.event_recall, alerts_mean=test.alerts_per_100_mean, pr_auc=test.pr_auc,
                 false_wo=int(test.false_work_orders)),
        risk=_records(risk),
        monthly=metrics["monitoring_monthly"],
        comparison=_records(comp[["model", "split", "pr_auc", "event_recall", "snapshot_recall",
                                  "alerts_per_100_mean", "false_work_orders"]]),
        segments=metrics["segments"],
        drift=drift,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.replace("__DATA__", json.dumps(data, default=str)), encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Component Removal Risk – MCC Dashboard</title>
<style>
:root{--ink:#232F3E;--muted:#5A6C86;--line:#E3E7EC;--bg:#F4F6F8;--red:#C7131F;--amber:#D45B07;--green:#1E8900;--blue:#147EBA}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 "Segoe UI",Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg)}
header{background:var(--ink);color:#fff;padding:14px 24px;display:flex;align-items:center;gap:16px}
header h1{font-size:18px;margin:0;font-weight:600}header .sub{color:#AAB7C4;font-size:12px}header .sp{flex:1}
.pill{background:#37475A;border-radius:12px;padding:3px 10px;font-size:12px}
main{padding:20px 24px;max-width:1500px;margin:auto}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:16px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.kpi .v{font-size:24px;font-weight:600}.kpi .l{color:var(--muted);font-size:12px}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin-bottom:12px}
.tab{padding:8px 14px;cursor:pointer;border:1px solid transparent;border-bottom:none;border-radius:6px 6px 0 0;color:var(--muted)}
.tab.on{background:#fff;border-color:var(--line);color:var(--ink);font-weight:600}
.panel{display:none;background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px}.panel.on{display:block}
.bar{display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
select,input[type=text]{padding:6px 8px;border:1px solid var(--line);border-radius:6px;font:inherit}
table{width:100%;border-collapse:collapse}th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600;background:#FAFBFC;position:sticky;top:0}
.score{display:flex;align-items:center;gap:6px}.score i{display:block;height:8px;border-radius:4px;background:var(--blue)}
.badge{font-size:11px;font-weight:700;border-radius:10px;padding:2px 8px;color:#fff}
.b-alert{background:var(--red)}.b-watch{background:var(--amber)}.b-ok{background:#9AA5B1}
.why{font-size:12px;color:#37475A;max-width:520px}
.act button{font-size:12px;margin:0 2px 2px 0;padding:3px 8px;border:1px solid var(--line);background:#fff;border-radius:5px;cursor:pointer}
.act button.sel{background:var(--ink);color:#fff}
.note{color:var(--muted);font-size:12px}.warn{border-left:4px solid var(--red);background:#FDF0F1;padding:8px 12px;margin:6px 0;border-radius:4px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{max-width:100%;border:1px solid var(--line);border-radius:6px}
.hot{color:var(--red);font-weight:600}.scroll{max-height:560px;overflow:auto}
</style></head><body>
<header><div><h1>✈ Component Removal Risk · MCC Dashboard</h1>
<div class="sub">Probability of unscheduled removal within the next 30 flight cycles · decision support only</div></div>
<div class="sp"></div><span class="pill" id="h-date"></span><span class="pill" id="h-model"></span></header>
<main>
<div class="kpis" id="kpis"></div>
<div class="tabs"><div class="tab on" data-t="risk">Daily risk list</div><div class="tab" data-t="mon">Monitoring &amp; drift</div><div class="tab" data-t="model">Model performance</div></div>

<section class="panel on" id="risk">
 <div class="bar">
  <select id="f-pn"><option value="">All part numbers</option></select>
  <input type="text" id="f-ac" placeholder="Aircraft / serial…">
  <label><input type="checkbox" id="f-alert"> Alerts only</label>
  <label><input type="checkbox" id="f-out"> Show actual outcome (PoC hindsight)</label>
  <span class="sp" style="flex:1"></span><button id="export">Export work-order drafts (CSV)</button>
 </div>
 <div class="scroll"><table><thead><tr><th>#</th><th>Aircraft</th><th>Position</th><th>Part no.</th><th>Serial</th><th>Risk</th><th>Status</th><th>Top reasons (SHAP)</th><th class="oc">Outcome</th><th>Engineer decision</th></tr></thead><tbody id="rows"></tbody></table></div>
 <p class="note">ALERT = risk ≥ model threshold (capped at 5 per 100 active components). WATCH = risk ≥ half the threshold. Decisions are stored in this browser only (demo of the approve / defer / reject feedback loop).</p>
</section>

<section class="panel" id="mon">
 <h3>Open drift &amp; reliability alerts</h3><div id="drift"></div>
 <h3>Monthly monitoring (test period)</h3><div class="scroll"><table id="monthly"></table></div>
 <p class="note">PSI vs validation reference; values above 0.2 are highlighted. Realised recall becomes available ~30 cycles after the month ends.</p>
 <img src="../figures/monitoring.png" alt="monitoring charts">
</section>

<section class="panel" id="model">
 <div class="grid2"><div><h3>Model comparison</h3><table id="comp"></table>
 <h3>Segment performance (test)</h3><table id="seg"></table></div>
 <div><img src="../figures/model_comparison.png" alt="model comparison"><br><br><img src="../figures/feature_importance.png" alt="feature importance"></div></div>
</section>
</main>
<script>
const D = __DATA__;
const $ = s => document.querySelector(s), fmt = (v, d=2) => v == null ? "" : (+v).toFixed(d), pct = v => (100*v).toFixed(1)+"%";
$("#h-date").textContent = "Scoring date " + D.date; $("#h-model").textContent = D.model + " · threshold " + fmt(D.threshold, 3);
const k = D.kpi;
[["Active components", k.active], ["Alerts today", k.alerts + ` <span class="note">(${(100*k.alerts/k.active).toFixed(1)} / 100)</span>`],
 ["Removal recall (test)", pct(k.recall)], ["Alerts / 100 (test mean)", fmt(k.alerts_mean)], ["PR-AUC (test)", fmt(k.pr_auc, 3)],
 ["False work orders (test)", k.false_wo]].forEach(([l, v]) => $("#kpis").insertAdjacentHTML("beforeend", `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`));
document.querySelectorAll(".tab").forEach(t => t.onclick = () => { document.querySelectorAll(".tab,.panel").forEach(e => e.classList.remove("on")); t.classList.add("on"); $("#" + t.dataset.t).classList.add("on"); });
[...new Set(D.risk.map(r => r.part_number))].sort().forEach(p => $("#f-pn").insertAdjacentHTML("beforeend", `<option>${p}</option>`));
const key = r => `pdm:${D.date}:${r.serial_number}`;
function status(r) { return r.alert ? ["ALERT", "b-alert"] : r.risk_score >= D.threshold / 2 ? ["WATCH", "b-watch"] : ["normal", "b-ok"]; }
function render() {
  const pn = $("#f-pn").value, q = $("#f-ac").value.toLowerCase(), only = $("#f-alert").checked, out = $("#f-out").checked;
  document.querySelectorAll(".oc").forEach(e => e.style.display = out ? "" : "none");
  $("#rows").innerHTML = D.risk.filter(r => (!pn || r.part_number === pn) && (!only || r.alert) &&
    (!q || (r.aircraft_id + r.serial_number).toLowerCase().includes(q))).slice(0, 300).map((r, i) => {
    const [s, c] = status(r), dec = localStorage.getItem(key(r)) || "";
    const btn = d => `<button class="${dec === d ? "sel" : ""}" data-k="${key(r)}" data-d="${d}">${d}</button>`;
    return `<tr><td>${i + 1}</td><td>${r.aircraft_id}</td><td>${r.position}</td><td>${r.part_number}</td><td>${r.serial_number}</td>
      <td><div class="score"><i style="width:${Math.max(2, 70 * r.risk_score)}px"></i>${fmt(r.risk_score, 3)}</div></td>
      <td><span class="badge ${c}">${s}</span></td><td class="why">${(r.top_drivers || "").split("; ").join("<br>")}</td>
      <td class="oc" style="display:${out ? "" : "none"}">${r.outcome_next_30_cycles.startsWith("UNSCHED") ? '<span class="hot">removed</span>' : "–"}</td>
      <td class="act">${r.alert ? btn("Approve WO") + btn("Defer") + btn("Reject") : ""}</td></tr>`;
  }).join("");
}
$("#rows").onclick = e => { const b = e.target.closest("button"); if (!b) return; localStorage.setItem(b.dataset.k, b.dataset.d); render(); };
["#f-pn", "#f-ac", "#f-alert", "#f-out"].forEach(s => $(s).oninput = render); render();
$("#export").onclick = () => {
  const rows = D.risk.filter(r => r.alert).map(r => [D.date, r.aircraft_id, r.position, r.part_number, r.serial_number, fmt(r.risk_score, 3),
    localStorage.getItem(key(r)) || "pending", '"' + (r.top_drivers || "").replace(/"/g, "'") + '"'].join(","));
  const csv = "date,aircraft,position,part_number,serial,risk,decision,reasons\n" + rows.join("\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"})); a.download = `work_order_drafts_${D.date}.csv`; a.click();
};
$("#drift").innerHTML = D.drift.length ? D.drift.map(d => `<div class="warn"><b>${d.kind}:</b> ${d.subject} — ${d.detail}</div>`).join("") : '<p class="note">No open alerts.</p>';
const cols = Object.keys(D.monthly[0]);
$("#monthly").innerHTML = "<tr>" + cols.map(c => `<th>${c}</th>`).join("") + "</tr>" + D.monthly.map(m => "<tr>" + cols.map(c => {
  const v = m[c]; if (typeof v !== "number") return `<td>${v ?? ""}</td>`;
  const hot = (c.startsWith("psi_") && v > 0.2) || (c === "alerts_per_100" && v > 4.5) || (c === "event_recall" && v < 0.8);
  return `<td class="${hot ? "hot" : ""}">${c === "removals" ? v : fmt(v, 3)}</td>`; }).join("") + "</tr>").join("");
$("#comp").innerHTML = "<tr><th>Model</th><th>Split</th><th>PR-AUC</th><th>Removal recall</th><th>Snapshot recall</th><th>Alerts/100</th><th>False WOs</th></tr>" +
  D.comparison.map(r => `<tr${r.model === D.model ? ' style="font-weight:600"' : ""}><td>${r.model}</td><td>${r.split}</td><td>${fmt(r.pr_auc, 3)}</td><td>${pct(r.event_recall)}</td><td>${pct(r.snapshot_recall)}</td><td>${fmt(r.alerts_per_100_mean)}</td><td>${r.false_work_orders}</td></tr>`).join("");
$("#seg").innerHTML = "<tr><th>Segment</th><th>Removals</th><th>Recall</th><th>Alerts/100</th></tr>" +
  D.segments.map(s => `<tr><td>${s.segment}</td><td>${s.events}</td><td class="${s.event_recall < 0.8 ? "hot" : ""}">${pct(s.event_recall)}</td><td>${fmt(s.alerts_per_100)}</td></tr>`).join("");
</script></body></html>
"""


def main() -> None:
    print(f"wrote {build()}")


if __name__ == "__main__":
    main()
