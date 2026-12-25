"""Build the Architecture Decision Record deck.

    python tools/build_adr_deck.py   ->  docs/adr/Predictive-Maintenance_ADR.pptx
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
OUT = DOCS / "adr" / "Predictive-Maintenance_ADR.pptx"

NAVY = RGBColor(0x23, 0x2F, 0x3E)
ORANGE = RGBColor(0xFF, 0x99, 0x00)
GREY = RGBColor(0x5A, 0x6C, 0x86)
LIGHT = RGBColor(0xF4, 0xF6, 0xF8)
LINE = RGBColor(0xE3, 0xE7, 0xEC)
GREEN = RGBColor(0x1E, 0x89, 0x00)
RED = RGBColor(0xC7, 0x13, 0x1F)
TEAL = RGBColor(0x01, 0xA8, 0x8D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Segoe UI"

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
def _text(slide, x, y, w, h, paras, size=12, color=NAVY, bold=False, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
          bullet=False, spacing=4):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, p in enumerate([paras] if isinstance(paras, str) else paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(spacing)
        run = para.add_run()
        run.text = ("•  " if bullet else "") + p.replace("`", "")
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, FONT
        run.font.color.rgb = color
    return tb


def _rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    return s


def _header(slide, title, kicker=None, page=None):
    _rect(slide, 0, 0, 13.333, 0.9, NAVY)
    _rect(slide, 0, 0.9, 13.333, 0.05, ORANGE)
    if kicker:
        _text(slide, 0.45, 0.08, 9, 0.3, kicker, size=11, color=ORANGE, bold=True)
    _text(slide, 0.45, 0.3 if kicker else 0.2, 11, 0.55, title, size=22, color=WHITE, bold=True)
    if page:
        _text(slide, 12.2, 7.05, 0.9, 0.3, str(page), size=10, color=GREY, align=PP_ALIGN.RIGHT)
    _text(slide, 0.45, 7.05, 8, 0.3, "Predictive Maintenance PoC · Architecture Decision Records", size=9, color=GREY)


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


# The diagram has its own title block (top 62 of 1130 px); slides already carry a title, so drop it there.
ARCH_TITLE_CROP = 62 / 1130


def _section(slide, x, y, w, label, color):
    _rect(slide, x, y + 0.07, 0.07, 0.24, color)
    _text(slide, x + 0.15, y, w, 0.35, label, size=13, color=color, bold=True)


# ------------------------------------------------------------------- slides
def title_slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(s, 0, 0, 13.333, 7.5, NAVY)
    _rect(s, 0.8, 2.2, 0.12, 2.2, ORANGE)
    _text(s, 1.1, 2.1, 11, 0.5, "PREDICTIVE MAINTENANCE · AIRCRAFT COMPONENTS", size=14, color=ORANGE, bold=True)
    _text(s, 1.1, 2.6, 11, 1.2, "Architecture Decision Records", size=40, color=WHITE, bold=True)
    _text(s, 1.1, 3.6, 11, 0.9, "Unscheduled removal risk within the next 30 flight cycles — PoC and production design",
          size=18, color=RGBColor(0xC8, 0xD1, 0xDC))
    _text(s, 1.1, 6.2, 11, 0.4, "13 decisions · status: Accepted (PoC) · see docs/tsd.md and docs/report.md for detail",
          size=12, color=RGBColor(0xAA, 0xB7, 0xC4))


def context_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, "Decision drivers and PoC outcome", "CONTEXT", page)
    _section(s, 0.5, 1.2, 6, "Requirements (PRD)", NAVY)
    _text(s, 0.5, 1.65, 6.1, 3.2, [
        "Risk score for every installed component",
        "≥ 80% of unscheduled removals detected",
        "≤ 5 alerts per 100 active components",
        "Time / group split without temporal, aircraft or component leakage",
        "Explain why a component is high risk",
        "Handle new components, missing data and drift",
        "Deployment, monitoring, retraining, MRO workflow integration",
    ], size=13, bullet=True)
    _section(s, 0.5, 4.75, 6, "Quality attributes", NAVY)
    _text(s, 0.5, 5.2, 6.1, 1.7, ["Auditability and human control (Part-145)", "Robustness to drift and data gaps",
                                  "Low operating cost, daily cadence", "Reproducibility"], size=13, bullet=True)
    kpis = [("86.7%", "removals detected (test)"), ("2.6", "alerts / 100 active (mean)"), ("3.7", "worst-day alerts / 100"),
            ("0.76", "PR-AUC (LightGBM)"), ("12", "false work orders vs 132 rule"), ("98%", "recall on held-out aircraft")]
    for i, (v, label) in enumerate(kpis):
        x, y = 7.0 + (i % 2) * 3.0, 1.25 + (i // 2) * 1.85
        _rect(s, x, y, 2.8, 1.6, LIGHT, LINE)
        _text(s, x + 0.2, y + 0.2, 2.5, 0.7, v, size=30, color=TEAL if i < 2 else NAVY, bold=True)
        _text(s, x + 0.2, y + 0.95, 2.5, 0.5, label, size=12, color=GREY)


def architecture_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    # Compact header so the diagram can use almost the whole slide.
    _rect(s, 0, 0, 13.333, 0.55, NAVY)
    _rect(s, 0, 0.55, 13.333, 0.04, ORANGE)
    _text(s, 0.4, 0.08, 1.4, 0.4, "OVERVIEW", size=11, color=ORANGE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    _text(s, 1.55, 0.05, 11, 0.45, "Target architecture (AWS reference) · daily batch scoring", size=18, color=WHITE,
          bold=True, anchor=MSO_ANCHOR.MIDDLE)
    _picture_fit(s, DOCS / "architecture" / "architecture.png", 0.1, 0.65, 13.13, 6.75, crop_top=ARCH_TITLE_CROP)
    _text(s, 12.6, 7.15, 0.6, 0.3, str(page), size=10, color=GREY, align=PP_ALIGN.RIGHT)


def index_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, "Decision log", "INDEX", page)
    rows, cols = len(ADRS) + 1, 4
    tbl = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.2), Inches(12.3), Inches(5.7)).table
    widths = [1.2, 1.7, 4.0, 5.4]
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for j, h in enumerate(["ID", "Area", "Decision", "Summary"]):
        c = tbl.cell(0, j)
        c.text = h
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
    for i, a in enumerate(ADRS, start=1):
        for j, v in enumerate([a["id"], a["area"], a["title"], a["decision"][0].replace("`", "")]):
            c = tbl.cell(i, j)
            c.text = v
            c.fill.solid()
            c.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
    for ri, r in enumerate(tbl.rows):
        r.height = Emu(int(Inches(5.7) / rows))
        for c in r.cells:
            c.margin_top = c.margin_bottom = Inches(0.02)
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size, run.font.name = Pt(10), FONT
                    run.font.color.rgb = WHITE if ri == 0 else NAVY
                    run.font.bold = ri == 0


def adr_slide(prs, a, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, a["title"], f"{a['id']} · {a['area'].upper()}", page)
    badge = _rect(s, 11.45, 0.28, 1.45, 0.38, GREEN, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    badge.text_frame.text = "ACCEPTED"
    for p in badge.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            r.font.size, r.font.bold, r.font.name = Pt(11), True, FONT
            r.font.color.rgb = WHITE

    img = a.get("image")
    left_w = 6.2
    _section(s, 0.5, 1.15, left_w, "Context", GREY)
    _text(s, 0.5, 1.55, left_w, 1.5, a["context"], size=12, color=NAVY, bullet=True, spacing=2)
    _rect(s, 0.5, 3.05, left_w, 0.04, LINE)
    _section(s, 0.5, 3.2, left_w, "Decision", TEAL)
    box = _rect(s, 0.5, 3.6, left_w, 1.95, RGBColor(0xEE, 0xF8, 0xF6), RGBColor(0xB5, 0xE3, 0xDA))
    box.text_frame.text = ""
    _text(s, 0.65, 3.68, left_w - 0.3, 1.85, a["decision"], size=12, color=NAVY, bullet=True, spacing=3)
    _section(s, 0.5, 5.7, 3.0, "Consequences  +", GREEN)
    _text(s, 0.5, 6.08, 3.05, 1.0, a["pros"], size=10.5, color=NAVY, bullet=True, spacing=1)
    _section(s, 3.65, 5.7, 3.0, "Consequences  −", RED)
    _text(s, 3.65, 6.08, 3.05, 1.0, a["cons"], size=10.5, color=NAVY, bullet=True, spacing=1)

    rx, rw = 7.05, 5.8
    _section(s, rx, 1.15, rw, "Alternatives considered", NAVY)
    alt_h = 0.55 * len(a["alternatives"]) + 0.35
    tbl = s.shapes.add_table(len(a["alternatives"]) + 1, 2, Inches(rx), Inches(1.55), Inches(rw), Inches(alt_h)).table
    tbl.columns[0].width, tbl.columns[1].width = Inches(2.0), Inches(rw - 2.0)
    for j, h in enumerate(["Option", "Why not chosen"]):
        tbl.cell(0, j).text = h
    for i, (o, why) in enumerate(a["alternatives"], start=1):
        tbl.cell(i, 0).text, tbl.cell(i, 1).text = o, why
    for ri, r in enumerate(tbl.rows):
        for c in r.cells:
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if ri == 0 else (WHITE if ri % 2 else LIGHT)
            c.margin_top = c.margin_bottom = Inches(0.03)
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size, run.font.name = Pt(10.5), FONT
                    run.font.bold = ri == 0
                    run.font.color.rgb = WHITE if ri == 0 else NAVY
    if img:
        top = 1.55 + alt_h + 0.25
        _picture_fit(s, DOCS / img, rx, top, rw, 6.95 - top,
                     crop_top=ARCH_TITLE_CROP if img.startswith("architecture/") else 0.0)


def closing_slide(prs, page):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _header(s, "Open decisions and next steps", "FOLLOW-UP", page)
    items = [
        ("Proposed", "Probability calibration (isotonic) before showing % to planners"),
        ("Proposed", "Separate NFF target to avoid unnecessary removals"),
        ("Proposed", "Survival / time-to-event model for horizon-free remaining life"),
        ("Open", "Finance-approved AOG and delay costs per station for the threshold policy"),
        ("Open", "M&E vendor API capabilities for draft work orders (AMOS vs TRAX)"),
        ("Open", "Cloud platform aligned with airline IT standard (AWS reference vs Azure / Databricks)"),
    ]
    for i, (st, txt) in enumerate(items):
        y = 1.3 + i * 0.85
        col = ORANGE if st == "Open" else TEAL
        b = _rect(s, 0.6, y, 1.4, 0.45, col, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        b.text_frame.text = st.upper()
        for p in b.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.size, r.font.bold, r.font.name = Pt(11), True, FONT
                r.font.color.rgb = WHITE
        _text(s, 2.2, y + 0.02, 10.5, 0.5, txt, size=15, color=NAVY)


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
