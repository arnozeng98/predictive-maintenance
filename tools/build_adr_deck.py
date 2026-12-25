"""Build the Architecture Decision Record deck.

    python tools/build_adr_deck.py   ->  docs/adr/predictive-maintenance-adr.pptx
Requires python-pptx and the figures produced by `python -m pdm.pipeline` and tools/build_architecture.py.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "adr" / "predictive-maintenance-adr.pptx"

# ST Engineering visual identity (taken from stengg.com stylesheet): brand red, charcoal greys, Inter.
ST_RED = RGBColor(0xE6, 0x3C, 0x4F)
ST_RED_DARK = RGBColor(0xB8, 0x23, 0x36)
RED_TINT = RGBColor(0xFD, 0xEC, 0xEE)
CHARCOAL = RGBColor(0x38, 0x38, 0x38)
INK = RGBColor(0x11, 0x18, 0x27)
GREY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
LINE = RGBColor(0xE5, 0xE7, 0xEB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Inter"
FOOTER = "Predictive Maintenance · Architecture Decision Records"

ADRS = [
    dict(
        id="ADR-001", title="Prediction unit, horizon and label", area="Problem framing",
        context=["PRD: predict unscheduled removal within the next 30 flight cycles (FC)",
                 "MCC plans work per overnight stop and consumes one daily list",
                 "Removals and shop findings live in the M&E system (AMOS / TRAX)"],
        decision=["One row = installed serial × day, scored at end of day with data ≤ that day",
                  "Label = 1 if UNSCHEDULED removal within 30 FC of the host aircraft",
                  "Scheduled removals → 0; NFF removals → 1; rows without 30 observed FC are excluded"],
        alternatives=[("RUL regression / survival", "No direct link to the alert budget; kept as future work"),
                      ("Per-flight scoring", "No benefit at a 30-cycle horizon, 5× data volume"),
                      ("Weekly snapshots", "Loses up to 7 days of the ~5-day warning window")],
        pros=["Matches the daily MCC run and the alert budget definition", "Enables event-level recall and lead time"],
        cons=["Consecutive rows are correlated (handled in split / no resampling)", "Scheduled removals are treated as negatives, not censored"],
    ),
    dict(
        id="ADR-002", title="Seeded fleet simulator for the mock dataset", area="Data",
        context=["No public dataset combines MRO removals, sensors, fault messages and maintenance history",
                 "PRD requires a shareable mock dataset"],
        decision=["`pdm.simulate`: hidden damage model per unit; removal causes = degradation, sudden, NFF burst, swap",
                  "Injected issues: missing data, sentinels/outliers, supplier-lot and sensor-recalibration drift, cold start",
                  "Seed 42; ground-truth causes in a separate file used only for error analysis"],
        alternatives=[("NASA C-MAPSS", "Engines only, run-to-failure, no MRO tables or fleet structure"),
                      ("Azure PdM (Kaggle)", "Closest schema but not aviation, no component moves between assets"),
                      ("Hand-made CSV", "No realistic degradation dynamics or leakage traps")],
        pros=["Every PRD evaluation criterion can be exercised", "Fully reproducible (≈7 s), documented generator"],
        cons=["Absolute results depend on simulator assumptions", "Must be recalibrated to real MTBUR / NFF rates"],
    ),
    dict(
        id="ADR-003", title="Leakage-aware train / validation / test split", area="Evaluation",
        context=["Daily rows of the same component are near-duplicates",
                 "Components move between aircraft; fleet ages and drifts over time"],
        decision=["Temporal split with 14-day embargo; keep a row only if its label was known at the cutoff",
                  "15% of aircraft held out of train/val; 8 new deliveries appear only in test",
                  "Windows reset per installation; cleaning stats fitted on train only; automated leakage tests"],
        alternatives=[("Random K-fold", "Adjacent days leak labels → grossly optimistic"),
                      ("GroupKFold by aircraft only", "Ignores time order and drift"),
                      ("Group by serial", "Serials move across aircraft and time; time split already isolates them")],
        pros=["Realistic out-of-time, out-of-fleet estimate", "Unit tests prevent regressions"],
        cons=["Less training data", "Single test window (no confidence interval yet)"],
    ),
    dict(
        id="ADR-004", title="Peer-normalised, per-installation sensor features", area="Features",
        context=["Raw readings depend on climate, season, unit bias and base-specific ACMS configuration"],
        decision=["Residual vs same-day median of the same P/N at the same base, scaled by a training sigma",
                  "Plus shift from the unit's own post-install baseline; 3/7-day means and 7-day trend",
                  "No identifiers (serial, tail, lot) as features"],
        alternatives=[("Raw sensor values", "Confounded by ambient temperature and recalibrations"),
                      ("Per-unit z-score only", "No signal for newly installed units"),
                      ("Tail / serial embeddings", "Memorises identities; fails on new aircraft")],
        pros=["Model unaffected by PEK recalibration (score PSI ≈ 0 while raw offset +0.7σ)", "Works for new units after 5 readings"],
        cons=["Needs enough peers per base and P/N", "Base-wide real problems are masked → monitored separately (ADR-012)"],
    ),
    dict(
        id="ADR-005", title="LightGBM as champion model", area="Modelling",
        context=["Tabular, non-linear interactions, ~2% positives, structural missing values, categoricals"],
        decision=["LightGBM, early stopping on validation PR-AUC, class weighting",
                  "Rule baseline and logistic regression kept as benchmarks and fallback"],
        alternatives=[("Logistic regression", "PR-AUC 0.67 vs 0.76; 3× more false work orders"),
                      ("Rule baseline (fault counts)", "PR-AUC 0.50; 11× more false work orders"),
                      ("LSTM / TCN sequence models", "Data volume, explainability and ops cost not justified")],
        pros=["Best PR-AUC; native NaN & categorical handling", "Fast exact TreeSHAP for every alert"],
        cons=["Less transparent than LR (mitigated by SHAP)", "Retraining needed when the part portfolio changes"],
    ),
    dict(
        id="ADR-006", title="Class imbalance handled by weighting + threshold", area="Modelling",
        context=["Positive rate 1.9%; consecutive daily rows highly correlated"],
        decision=["Class weights (scale_pos_weight=10 / balanced)", "Model selection on PR-AUC, operating point via threshold policy (ADR-007)",
                  "No resampling"],
        alternatives=[("SMOTE", "Interpolates correlated time rows; leakage-prone"),
                      ("Undersampling", "Discards information; shifts score scale"),
                      ("Focal loss", "Extra complexity without measurable gain here")],
        pros=["Simple, keeps all data", "Budget enforced where it matters: the threshold"],
        cons=["Scores are not calibrated probabilities → calibrate before showing % to planners"],
    ),
    dict(
        id="ADR-007", title="Threshold and alert policy", area="Evaluation",
        context=["PRD: ≥80% removals detected with ≤5 alerts per 100 active components",
                 "Missed removal ≈ $30k vs false inspection ≈ $1.5k (illustrative)"],
        decision=["Primary metric: event recall (≥1 alert in the 30-FC window)",
                  "On validation: mean alerts ≤4.5/100 AND recall ≥80% → minimum expected cost (t = 0.388)",
                  "Hard cap: top 5% per day; WATCH band at ≥½ threshold"],
        alternatives=[("Always top-k 5%", "Spends the full budget every day → more false work orders"),
                      ("Max-F1 / 0.5 cut-off", "Ignores MRO budget and cost asymmetry")],
        pros=["Test: 86.7% recall at 2.6 alerts/100, 12 false work orders", "Cap guarantees MCC capacity under drift"],
        cons=["Cost figures need finance validation"],
        image="figures/model_comparison.png",
    ),
    dict(
        id="ADR-008", title="Explainability via TreeSHAP reasons", area="Explainability",
        context=["Engineers must see why a component is flagged before acting on it"],
        decision=["LightGBM built-in TreeSHAP (pred_contrib)", "Top-3 positive contributions rendered in maintenance language with values",
                  "Monitor driver mix of alerted rows (PoC: faults 43%, sensors 39%, usage 18%)"],
        alternatives=[("shap library", "Same values, extra dependency"), ("LIME", "Unstable local explanations"),
                      ("LR coefficients only", "Requires the weaker model")],
        pros=["Exact, fast, per alert", "Reasons travel into the work order"],
        cons=["Associative, not causal", "Feature dictionary must be maintained"],
    ),
    dict(
        id="ADR-009", title="Daily batch scoring", area="Deployment",
        context=["ACMS / M&E data land overnight; horizon 30 FC ≈ 5 days; work planned at night stops"],
        decision=["Score once per day at 02:00 after data loads; list ready by 04:00 local"],
        alternatives=[("Real-time streaming", "Data arrives in batches; cost and complexity without lead-time gain"),
                      ("Weekly scoring", "Loses most of the ~5-day warning window")],
        pros=["Simple, cheap, aligned to MCC and night-stop planning"],
        cons=["Intraday fault bursts (NFF-type) caught only at the next run"],
    ),
    dict(
        id="ADR-010", title="AWS managed reference architecture", area="Platform",
        context=["Need governed data lake, reproducible training, scheduled scoring, integration and audit"],
        decision=["S3 + Glue + Firehose/Transfer; SageMaker Feature Store, Pipelines, Registry, Batch Transform, Model Monitor",
                  "Step Functions + EventBridge; Aurora risk table; API Gateway, Lambda, App Runner, SNS; CloudWatch",
                  "IAM, KMS, Secrets Manager, CloudTrail; CodePipeline CI/CD"],
        alternatives=[("Databricks + MLflow", "Equally valid if it is the airline standard"),
                      ("Self-managed Kubernetes", "Higher operations burden"),
                      ("On-premise", "Slower delivery, weaker elasticity")],
        pros=["Managed, audit-ready services", "Same container/package in PoC and production"],
        cons=["Vendor lock-in (mitigated: plain Python package)", "Final cloud choice follows airline IT standard"],
        image="architecture/architecture.png",
    ),
    dict(
        id="ADR-011", title="Human-in-the-loop work-order integration", area="MRO workflow",
        context=["Maintenance actions must follow Part-145 / approved maintenance programme processes"],
        decision=["Alert → draft inspection work order in the M&E system, engineer approval required",
                  "One open predictive work order per serial (idempotent, deduplicated)",
                  "Approve / defer / reject and shop findings captured as feedback labels"],
        alternatives=[("Auto-released work orders", "Airworthiness and alert-fatigue risk"),
                      ("Dashboard only", "No traceability, low adoption"), ("E-mail lists", "No audit trail or feedback")],
        pros=["Fits existing process and audit trail", "Creates clean feedback labels"],
        cons=["Requires M&E API integration", "Human latency in the loop"],
    ),
    dict(
        id="ADR-012", title="Monitoring and retraining policy", area="Operations",
        context=["Fleet ages, suppliers change, ACMS software changes; labels arrive ~30 FC late"],
        decision=["Monitors: data quality, feature/score PSI, base sensor offset (YoY), alert rate, lagged recall, lot reliability",
                  "Retrain monthly + on drift alarms; champion/challenger gate; shadow → one base → fleet",
                  "Tag alert-driven removals (PREDICTIVE) to control feedback-loop bias"],
        alternatives=[("Scheduled retrain only", "Slow to react to step changes"),
                      ("Online learning", "Lagged labels, unstable, hard to govern")],
        pros=["PoC detected PEK recalibration (+0.71σ) and lot L24X (1.9× removal rate)"],
        cons=["Requires lagged-label pipeline and governance effort"],
        image="figures/monitoring.png",
    ),
    dict(
        id="ADR-013", title="Lightweight MCC risk dashboard", area="Frontend",
        context=["PRD does not mandate a UI, but MCC needs to triage alerts and record decisions",
                 "Primary integration remains the M&E work order (ADR-011)"],
        decision=["PoC: static single-file dashboard generated by the pipeline (no server; GitHub Pages ready)",
                  "Production: App Runner web app on the Risk API with SSO; BI tool for reliability analytics"],
        alternatives=[("No UI", "Cannot demonstrate triage and feedback loop"),
                      ("BI tool only (QuickSight / Power BI)", "Good analytics, weak approve/reject workflow"),
                      ("Full SPA + backend in PoC", "Effort without evaluation value")],
        pros=["Shows risk list, reasons, decisions, drift alerts end-to-end"],
        cons=["PoC decisions stored only in the browser"],
        image="figures/dashboard.png",
    ),
]


# ------------------------------------------------------------------ helpers
def _style_run(run, size, color, bold=False):
    run.font.size, run.font.bold, run.font.name = Pt(size), bold, FONT
    run.font.color.rgb = color


def _text(slide, x, y, w, h, paras, size=12, color=INK, bold=False, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
          bullet=False, spacing=4, bullet_color=ST_RED):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, p in enumerate([paras] if isinstance(paras, str) else paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(spacing)
        if bullet:
            marker = para.add_run()
            marker.text = "■  "
            _style_run(marker, size * 0.6, bullet_color, bold=True)
        run = para.add_run()
        run.text = p.replace("`", "")
        _style_run(run, size, color, bold)
    return tb


def _rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, line_w=1.0):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    s.shadow.inherit = False
    return s


def _pill(slide, x, y, w, h, text, fill, color=WHITE, size=10):
    b = _rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    b.adjustments[0] = 0.5
    tf = b.text_frame
    tf.margin_top = tf.margin_bottom = 0
    tf.text = text
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            _style_run(r, size, color, bold=True)
    return b


def _footer(slide, page):
    _rect(slide, 0.5, 7.0, 12.33, 0.01, LINE)
    _text(slide, 0.45, 7.05, 8, 0.3, FOOTER, size=9, color=GREY)
    if page:
        _text(slide, 12.2, 7.05, 0.65, 0.3, f"{page:02d}", size=10, color=ST_RED, bold=True, align=PP_ALIGN.RIGHT)


def _header(slide, title, kicker=None, page=None):
    """White header: red kicker, charcoal title, short red rule, thin grey divider (ST Engineering style)."""
    _rect(slide, 0, 0, 0.18, 1.05, ST_RED)
    if kicker:
        _text(slide, 0.45, 0.2, 9, 0.3, kicker.upper(), size=11, color=ST_RED, bold=True)
    _text(slide, 0.45, 0.42 if kicker else 0.3, 10.5, 0.55, title, size=24, color=INK, bold=True)
    _rect(slide, 0.5, 1.02, 0.9, 0.05, ST_RED)
    _rect(slide, 1.4, 1.04, 11.43, 0.01, LINE)
    _footer(slide, page)


def _picture_fit(slide, path: Path, x, y, w, h, crop_top: float = 0.0):
    """Insert an image scaled to fit the box; `crop_top` removes that fraction of the image height from the top."""
    from io import BytesIO

    from PIL import Image

    im = Image.open(path)
    if crop_top:
        im = im.crop((0, round(im.size[1] * crop_top), im.size[0], im.size[1]))
    iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    buf = BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    slide.shapes.add_picture(buf, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


# The diagram has its own title and legend row (top 64 of 1130 px); slides carry their own title and legend.
ARCH_TITLE_CROP = 64 / 1130


def _section(slide, x, y, w, label, color=INK):
    _rect(slide, x, y + 0.09, 0.12, 0.12, ST_RED)
    _text(slide, x + 0.2, y, w, 0.35, label.upper(), size=11.5, color=color, bold=True)


def _table(slide, x, y, w, h, header, rows, widths, size=10.5):
    tbl = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for i, cw in enumerate(widths):
        tbl.columns[i].width = Inches(cw)
    for j, v in enumerate(header):
        tbl.cell(0, j).text = v
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            tbl.cell(i, j).text = v
    for ri, r in enumerate(tbl.rows):
        for c in r.cells:
            c.fill.solid()
            c.fill.fore_color.rgb = CHARCOAL if ri == 0 else (WHITE if ri % 2 else LIGHT)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.margin_left = Inches(0.08)
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    _style_run(run, size, WHITE if ri == 0 else INK, bold=ri == 0)
    return tbl


# ------------------------------------------------------------------- slides
def title_slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, WHITE)
    # Bold red block with an angled edge, echoing the brand's geometric style
    blk = _rect(s, 8.6, 0, 4.733, 7.5, ST_RED, shape=MSO_SHAPE.PARALLELOGRAM)
    blk.adjustments[0] = 0.25
    _rect(s, 10.0, 0, 3.333, 7.5, ST_RED)
    _rect(s, 0.8, 1.9, 0.1, 3.3, ST_RED)
    _text(s, 1.1, 1.8, 7.6, 0.4, "PREDICTIVE MAINTENANCE · AIRCRAFT COMPONENTS", size=13, color=ST_RED, bold=True)
    _text(s, 1.1, 2.25, 7.6, 1.6, "Architecture Decision Records", size=44, color=INK, bold=True)
    _text(s, 1.1, 3.95, 7.4, 1.2, "Unscheduled removal risk within the next 30 flight cycles — PoC and production design",
          size=18, color=CHARCOAL)
    _text(s, 1.1, 6.3, 7.6, 0.4, "13 decisions  ·  status: Accepted (PoC)  ·  detail in docs/tsd.md and docs/report.md",
          size=11, color=GREY)
    _text(s, 10.3, 5.9, 2.8, 1.0, ["ADR deck", "v1.0 · Dec 2026"], size=14, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)


def context_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, "Decision drivers and PoC outcome", "Context", page)
    _section(s, 0.5, 1.35, 6, "Requirements (PRD)")
    _text(s, 0.5, 1.8, 6.1, 3.0, [
        "Risk score for every installed component",
        "≥ 80% of unscheduled removals detected",
        "≤ 5 alerts per 100 active components",
        "Time / group split without temporal, aircraft or component leakage",
        "Explain why a component is high risk",
        "Handle new components, missing data and drift",
        "Deployment, monitoring, retraining, MRO workflow integration",
    ], size=13, bullet=True)
    _section(s, 0.5, 4.75, 6, "Quality attributes")
    _text(s, 0.5, 5.2, 6.1, 1.7, ["Auditability and human control (Part-145)", "Robustness to drift and data gaps",
                                  "Low operating cost, daily cadence", "Reproducibility"], size=13, bullet=True)
    kpis = [("86.7%", "removals detected (test)"), ("2.6", "alerts / 100 active (mean)"), ("3.7", "worst-day alerts / 100"),
            ("0.76", "PR-AUC (LightGBM)"), ("12", "false work orders vs 132 rule"), ("98%", "recall on held-out aircraft")]
    for i, (v, label) in enumerate(kpis):
        x, y = 7.0 + (i % 2) * 2.95, 1.4 + (i // 2) * 1.82
        _rect(s, x, y, 2.75, 1.6, WHITE, LINE)
        _rect(s, x, y, 0.07, 1.6, ST_RED if i < 2 else CHARCOAL)
        _text(s, x + 0.25, y + 0.18, 2.4, 0.7, v, size=32, color=ST_RED if i < 2 else INK, bold=True)
        _text(s, x + 0.25, y + 0.98, 2.4, 0.5, label, size=11.5, color=GREY)


def architecture_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    # Compact header so the diagram can use almost the whole slide.
    _rect(s, 0, 0, 0.18, 0.62, ST_RED)
    _text(s, 0.45, 0.1, 1.3, 0.42, "OVERVIEW", size=11, color=ST_RED, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    _text(s, 1.65, 0.06, 6.6, 0.5, "Target architecture · AWS reference", size=20, color=INK, bold=True,
          anchor=MSO_ANCHOR.MIDDLE)
    # Native legend for the PoC highlight (the diagram's own legend row is cropped away)
    _rect(s, 8.05, 0.1, 4.83, 0.44, RED_TINT, ST_RED, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    _rect(s, 8.17, 0.19, 0.26, 0.26, WHITE, ST_RED, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line_w=2.25)
    _pill(s, 8.52, 0.2, 0.85, 0.24, "★ PoC", ST_RED, size=8.5)
    _text(s, 9.42, 0.1, 3.46, 0.44, "= built in this repo  ·  unmarked = target design", size=9.5,
          color=INK, anchor=MSO_ANCHOR.MIDDLE)
    _rect(s, 0.5, 0.64, 12.33, 0.01, LINE)
    _picture_fit(s, DOCS / "architecture" / "architecture.png", 0.1, 0.7, 13.13, 6.68, crop_top=ARCH_TITLE_CROP)
    _text(s, 12.6, 7.15, 0.6, 0.3, f"{page:02d}", size=10, color=ST_RED, bold=True, align=PP_ALIGN.RIGHT)


def index_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, "Decision log", "Index", page)
    rows = [[a["id"], a["area"], a["title"], a["decision"][0].replace("`", "")] for a in ADRS]
    tbl = _table(s, 0.5, 1.3, 12.33, 5.55, ["ID", "Area", "Decision", "Summary"], rows, [1.15, 1.65, 3.9, 5.63], size=10)
    for r in tbl.rows:
        r.height = Emu(int(Inches(5.55) / (len(ADRS) + 1)))
    for i in range(1, len(ADRS) + 1):
        for run in tbl.cell(i, 0).text_frame.paragraphs[0].runs:
            run.font.color.rgb, run.font.bold = ST_RED, True


def adr_slide(prs, a, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, a["title"], f"{a['id']}  ·  {a['area']}", page)
    _pill(s, 11.43, 0.42, 1.4, 0.36, "ACCEPTED", ST_RED, size=10.5)

    img = a.get("image")
    left_w = 6.2
    _section(s, 0.5, 1.3, left_w, "Context")
    _text(s, 0.5, 1.72, left_w, 1.35, a["context"], size=12, bullet=True, spacing=2, bullet_color=GREY)
    _section(s, 0.5, 3.15, left_w, "Decision")
    _rect(s, 0.5, 3.55, left_w, 2.0, LIGHT)
    _rect(s, 0.5, 3.55, 0.07, 2.0, ST_RED)
    _text(s, 0.72, 3.65, left_w - 0.35, 1.85, a["decision"], size=12, bullet=True, spacing=3)
    _section(s, 0.5, 5.7, 3.0, "Benefits")
    _text(s, 0.5, 6.08, 3.05, 0.9, a["pros"], size=10.5, bullet=True, spacing=1, bullet_color=CHARCOAL)
    _section(s, 3.65, 5.7, 3.0, "Trade-offs")
    _text(s, 3.65, 6.08, 3.05, 0.9, a["cons"], size=10.5, bullet=True, spacing=1)

    rx, rw = 7.05, 5.78
    _section(s, rx, 1.3, rw, "Alternatives considered")
    alt_h = 0.55 * len(a["alternatives"]) + 0.35
    _table(s, rx, 1.72, rw, alt_h, ["Option", "Why not chosen"], [list(x) for x in a["alternatives"]], [2.0, rw - 2.0])
    if img:
        top = 1.72 + alt_h + 0.25
        _picture_fit(s, DOCS / img, rx, top, rw, 6.9 - top,
                     crop_top=ARCH_TITLE_CROP if img.startswith("architecture/") else 0.0)


def closing_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, "Open decisions and next steps", "Follow-up", page)
    items = [
        ("Proposed", "Probability calibration (isotonic) before showing % to planners"),
        ("Proposed", "Separate NFF target to avoid unnecessary removals"),
        ("Proposed", "Survival / time-to-event model for horizon-free remaining life"),
        ("Open", "Finance-approved AOG and delay costs per station for the threshold policy"),
        ("Open", "M&E vendor API capabilities for draft work orders (AMOS vs TRAX)"),
        ("Open", "Cloud platform aligned with airline IT standard (AWS reference vs Azure / Databricks)"),
    ]
    for i, (st, txt) in enumerate(items):
        y = 1.45 + i * 0.86
        _rect(s, 0.5, y - 0.1, 12.33, 0.7, LIGHT if i % 2 == 0 else WHITE)
        _pill(s, 0.7, y + 0.02, 1.4, 0.4, st.upper(), ST_RED if st == "Open" else CHARCOAL, size=10)
        _text(s, 2.35, y - 0.02, 10.3, 0.5, txt, size=15, anchor=MSO_ANCHOR.MIDDLE)


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    title_slide(prs)
    context_slide(prs, 2)
    architecture_slide(prs, 3)
    index_slide(prs, 4)
    for i, a in enumerate(ADRS):
        adr_slide(prs, a, 5 + i)
    closing_slide(prs, 5 + len(ADRS))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
