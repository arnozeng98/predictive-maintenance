"""Generate the production architecture diagram (draw.io, AWS architecture icon style).

    python tools/build_architecture.py   ->  docs/architecture/architecture.drawio
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture" / "architecture.drawio"

ICON = (
    "sketch=0;outlineConnect=0;fontColor=#232F3E;fillColor={fill};strokeColor=#ffffff;dashed=0;"
    "verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=11;fontStyle=0;aspect=fixed;"
    "shape=mxgraph.aws4.resourceIcon;resIcon=mxgraph.aws4.{icon};"
)
GENERIC = (
    "sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;fillColor=#232F3D;strokeColor=none;dashed=0;"
    "verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=11;fontStyle=0;aspect=fixed;"
    "pointerEvents=1;shape=mxgraph.aws4.{icon};"
)
AIRPLANE = (
    "shape=mxgraph.signs.transportation.airplane_1;html=1;pointerEvents=1;fillColor=#232F3D;strokeColor=none;"
    "verticalLabelPosition=bottom;verticalAlign=top;align=center;fontSize=11;fontColor=#232F3E;"
)
GROUP = (
    "outlineConnect=0;gradientColor=none;html=1;whiteSpace=wrap;fontSize=13;fontStyle=1;"
    "container=0;pointerEvents=0;collapsible=0;recursiveResize=0;shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.{icon};"
    "strokeColor={stroke};fillColor={fill};verticalAlign=top;align=left;spacingLeft=30;fontColor={stroke};dashed={dashed};"
)
LANE = (
    "rounded=1;arcSize=3;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};dashed=1;dashPattern=4 3;"
    "verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;fontSize=12;fontStyle=1;fontColor={stroke};"
)
EDGE = (
    "edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;strokeColor={color};strokeWidth=1.5;"
    "endArrow=block;endFill=1;fontSize=10;fontColor=#232F3E;labelBackgroundColor=#ffffff;{extra}"
)

STORAGE, ANALYTICS, ML, COMPUTE, INTEGRATION, DATABASE, SECURITY, MGMT, DEVOPS = (
    "#7AA116", "#8C4FFF", "#01A88D", "#ED7100", "#E7157B", "#C925D1", "#DD344C", "#E7157B", "#C925D1",
)
BLUE, GREEN, RED, GREY, ORANGE = "#147EBA", "#1E8900", "#7B3FBF", "#545B64", "#ED7100"
ST_RED = "#E63C4F"  # highlight for what this repository implements (ST Engineering brand red)
POC_FRAME = f"rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={ST_RED};strokeWidth=3;"
POC_BADGE = (
    f"rounded=1;arcSize=40;whiteSpace=wrap;html=1;fillColor={ST_RED};strokeColor=none;fontColor=#FFFFFF;"
    "fontSize=9;fontStyle=1;align=center;verticalAlign=middle;spacing=0;"
)


def _attr(s: str) -> str:
    return escape(s, {'"': "&quot;"})


class Diagram:
    def __init__(self) -> None:
        self.containers: list[str] = []
        self.edges: list[str] = []
        self.cells: list[str] = []
        self.bg = "#ffffff"

    def _add(self, cid: str, value: str, style: str, x: float, y: float, w: float, h: float, container=False) -> str:
        (self.containers if container else self.cells).append(
            f'<mxCell id="{cid}" value="{_attr(value)}" style="{_attr(style)}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
        return cid

    def icon(self, cid, label, icon, fill, x, y, size=52, poc: str | None = None):
        style = ICON.format(fill=fill, icon=icon) + f"labelBackgroundColor={self.bg};"
        if poc:
            self.poc_badge(cid, poc, x + size / 2, y - 25)
            self._add(f"{cid}_poc", "", POC_FRAME, x - 7, y - 7, size + 14, size + 14, True)
        return self._add(cid, label, style, x, y, size, size)

    def poc_badge(self, cid, text, cx, y, width=None):
        width = width or max(70, 6.2 * len(text) + 34)
        return self._add(f"{cid}_badge", f"★ PoC · {text}", POC_BADGE, cx - width / 2, y, width, 17)

    def generic(self, cid, label, icon, x, y, size=48):
        return self._add(cid, label, GENERIC.format(icon=icon) + "labelBackgroundColor=#ffffff;", x, y, size, size)

    def airplane(self, cid, label, x, y):
        return self._add(cid, label, AIRPLANE + "labelBackgroundColor=#ffffff;", x, y, 60, 56)

    def group(self, cid, label, icon, stroke, x, y, w, h, fill="none", dashed=0):
        self.bg = "#ffffff"
        return self._add(cid, label, GROUP.format(icon=icon, stroke=stroke, fill=fill, dashed=dashed), x, y, w, h, True)

    def lane(self, cid, label, x, y, w, h, stroke="#5A6C86", fill="#F7F9FB"):
        self.bg = fill
        return self._add(cid, label, LANE.format(stroke=stroke, fill=fill), x, y, w, h, True)

    def text(self, cid, label, x, y, w, h, style="text;html=1;align=left;verticalAlign=middle;fontSize=11;fontColor=#232F3E;"):
        return self._add(cid, label, style, x, y, w, h)

    def edge(self, cid, src, tgt, label="", color=GREY, dashed=False, extra="", points=()):
        style = EDGE.format(color=color, extra=("dashed=1;" if dashed else "") + extra)
        pts = ""
        if points:
            pts = '<Array as="points">' + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points) + "</Array>"
        self.edges.append(
            f'<mxCell id="{cid}" value="{_attr(label)}" style="{_attr(style)}" edge="1" parent="1" source="{src}" target="{tgt}">'
            f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry></mxCell>'
        )

    def xml(self, name: str) -> str:
        # Containers first, then connectors, then icons/text so that labels sit on top of lines.
        body = "".join(self.containers + self.edges + self.cells)
        return (
            '<mxfile host="drawio" agent="pdm tools/build_architecture.py">'
            f'<diagram id="arch" name="{_attr(name)}"><mxGraphModel dx="1960" dy="1160" grid="1" gridSize="10" guides="1" '
            'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1960" pageHeight="1160" '
            'math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
            f'{body}</root></mxGraphModel></diagram></mxfile>'
        )


def build() -> str:
    d = Diagram()
    d.text("title", "<b style='font-size:20px'>Predictive Maintenance – Unscheduled Removal Risk (next 30 flight cycles)</b>"
           "<br><span style='color:#5A6C86'>Production reference architecture · daily batch scoring · AWS</span>",
           20, 10, 1000, 50)
    d._add("legend_box", "", f"rounded=1;arcSize=10;html=1;fillColor=#FFF5F6;strokeColor={ST_RED};strokeWidth=2;",
           1180, 8, 760, 54)
    d._add("legend_frame", "", POC_FRAME, 1194, 20, 30, 30)
    d.text("legend_poc", f"<b style='color:{ST_RED}'>THIS PROJECT (PoC)</b> – red frame / ★ badge = implemented and validated in "
           "this repository (src/pdm, tests, docs). Unmarked services = production target design.",
           1236, 12, 696, 46, "text;html=1;align=left;verticalAlign=middle;fontSize=11;fontColor=#232F3E;whiteSpace=wrap;")

    # ---------------------------------------------------------------- sources
    d.group("g_src", "Airline / MRO systems", "group_corporate_data_center", "#5A6C86", 20, 80, 230, 800)
    d.airplane("acms", "Aircraft ACMS / QAR<br>sensor downlink", 105, 170)
    d.generic("cms", "Central Maintenance<br>System (fault msgs)", "traditional_server", 111, 340)
    d.generic("amos", "M&amp;E system AMOS / TRAX<br>(installs, removals,<br>MEL, work orders)", "generic_database", 111, 520)
    d.generic("shop", "Shop findings /<br>teardown reports", "documents", 111, 720)
    d.poc_badge("src", "simulate.py mock data", 135, 120, width=190)

    # ------------------------------------------------------------- AWS cloud
    d.group("g_aws", "AWS Cloud (private VPC, single region)", "group_aws_cloud_alt", "#232F3E", 280, 80, 1400, 1000)

    d.lane("l_ingest", "① Ingest &amp; store", 300, 120, 340, 760, stroke="#3F8624", fill="#F4F9EC")
    d.icon("firehose", "Kinesis Data Firehose<br>(ACMS + fault stream)", "kinesis_data_firehose", ANALYTICS, 340, 200)
    d.icon("transfer", "AWS Transfer Family<br>(SFTP / API extracts)", "transfer_family", STORAGE, 340, 560)
    d.icon("s3", "Amazon S3 data lake<br>raw · curated · labels", "s3", STORAGE, 540, 380, poc="data/raw · data.py")
    d.icon("glue", "AWS Glue ETL +<br>Data Quality rules", "glue", ANALYTICS, 540, 560, poc="cleaning · DQ")
    d.icon("athena", "Amazon Athena<br>(ad-hoc analysis)", "athena", ANALYTICS, 540, 740)

    d.lane("l_ml", "② Features &amp; training", 670, 120, 330, 760, stroke="#01A88D", fill="#EEF8F6")
    d.icon("fstore", "SageMaker Feature Store<br>point-in-time features", "sagemaker", ML, 720, 380, poc="features.py")
    d.icon("pipe", "SageMaker Pipelines<br>train · time split ·<br>threshold selection", "sagemaker", ML, 720, 560, poc="pipeline · split · models")
    d.icon("registry", "Model Registry<br>champion / challenger", "sagemaker", ML, 900, 560, poc="model.joblib")
    d.icon("ecr", "Amazon ECR<br>(pdm container)", "ecr", COMPUTE, 900, 740)

    d.lane("l_score", "③ Daily batch scoring", 1030, 120, 300, 390, stroke="#B0084D", fill="#FDF1F7")
    d.icon("sched", "EventBridge Scheduler<br>02:00 local", "eventbridge", INTEGRATION, 1065, 200)
    d.icon("sfn", "Step Functions<br>scoring workflow", "step_functions", INTEGRATION, 1235, 200)
    d.icon("batch", "SageMaker<br>Batch Transform", "sagemaker", ML, 1065, 380, poc="score.py")
    d.icon("aurora", "Aurora PostgreSQL<br>risk table (score,<br>alert, top reasons)", "aurora", DATABASE, 1235, 380, poc="risk_scores.csv")

    d.lane("l_serve", "④ Serve &amp; integrate", 1360, 120, 300, 390, stroke="#D45B07", fill="#FEF5EC")
    d.icon("dash", "Risk dashboard<br>(App Runner)", "app_runner", COMPUTE, 1395, 200, poc="dashboard.py")
    d.icon("lambda", "Lambda: work-order<br>sync (dedupe, cap 5%)", "lambda", COMPUTE, 1565, 200, poc="alert cap")
    d.icon("apigw", "API Gateway<br>Risk API (read)", "api_gateway", INTEGRATION, 1395, 380)
    d.icon("sns", "Amazon SNS<br>alert digest", "sns", INTEGRATION, 1565, 380)

    d.lane("l_mon", "⑤ Monitor &amp; retrain", 1030, 540, 630, 340, stroke="#7B3FBF", fill="#F5F0FB")
    d.icon("monitor", "SageMaker Model Monitor<br>data quality · PSI ·<br>realised recall (lag 30 cyc)", "sagemaker", ML, 1065, 620, poc="monitoring.py")
    d.icon("cw", "CloudWatch dashboards<br>&amp; alarms (alert rate, base<br>offsets, lot reliability)", "cloudwatch_2", MGMT, 1300, 620, poc="monitoring charts")
    d.icon("retrain", "EventBridge rule<br>monthly / on drift", "eventbridge", INTEGRATION, 1540, 620)
    d.text("mon_note", "Alarm thresholds: feature PSI &gt; 0.2 · alerts &gt; 4.5 per 100 for 3 days · recall &lt; 80% (rolling quarter) · "
           "|base sensor offset| &gt; 0.5σ · lot removal rate &gt; 1.5× fleet", 1050, 800, 600, 36,
           "text;html=1;align=left;verticalAlign=middle;fontSize=10;fontColor=#7B3FBF;whiteSpace=wrap;")

    d.lane("l_sec", "Security, governance &amp; CI/CD", 300, 910, 1360, 150, stroke="#DD344C", fill="#FFFFFF")
    for i, (cid, label, icon, fill) in enumerate(
        [
            ("iam", "IAM least-privilege<br>roles", "identity_and_access_management", SECURITY),
            ("kms", "KMS encryption<br>at rest", "key_management_service", SECURITY),
            ("secrets", "Secrets Manager<br>(M&amp;E API creds)", "secrets_manager", SECURITY),
            ("trail", "CloudTrail<br>audit log", "cloudtrail", MGMT),
            ("codecommit", "Git repository<br>(code + config)", "codecommit", DEVOPS),
            ("codebuild", "CodeBuild<br>pytest + leakage tests", "codebuild", DEVOPS),
            ("codepipeline", "CodePipeline<br>build → deploy", "codepipeline", DEVOPS),
        ]
    ):
        poc = {"codecommit": "this repo", "codebuild": "pytest"}.get(cid)
        d.icon(cid, label, icon, fill, 360 + i * 185, 955, 48, poc=poc)

    # ------------------------------------------------------------------ users
    d.group("g_users", "Users", "group_account", "#5A6C86", 1710, 80, 230, 800)
    d.generic("u_mcc", "MCC / line maintenance<br>controllers", "users", 1801, 200)
    d.generic("u_rel", "Reliability &amp;<br>powerplant engineers", "users", 1801, 450)
    d.generic("u_ds", "Data scientists /<br>ML engineers", "user", 1801, 700)

    # ------------------------------------------------------------------ edges
    d.edge("e1", "acms", "firehose", "sensor aggregates", BLUE)
    d.edge("e2", "cms", "firehose", "fault messages", BLUE, extra="entryX=0;entryY=0.75;entryDx=0;entryDy=0;")
    d.edge("e3", "amos", "transfer", "installs · removals · MEL", BLUE, extra="entryX=0;entryY=0.25;entryDx=0;entryDy=0;")
    d.edge("e4", "shop", "transfer", "shop findings", BLUE, extra="entryX=0;entryY=0.75;entryDx=0;entryDy=0;")
    d.edge("e5", "firehose", "s3", "", BLUE)
    d.edge("e6", "transfer", "s3", "", BLUE)
    d.edge("e7", "s3", "glue", "clean · DQ", BLUE, extra="startArrow=block;startFill=1;")
    d.edge("e8", "glue", "athena", "", GREY, dashed=True)
    d.edge("e9", "glue", "fstore", "point-in-time<br>features", GREEN,
           extra="exitX=1;exitY=0.25;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;",
           points=[(655, 573), (655, 406)])
    d.edge("e10", "fstore", "pipe", "training set", GREEN)
    d.edge("e11", "pipe", "registry", "register", GREEN)
    d.edge("e13", "sched", "sfn", "trigger", ORANGE)
    d.edge("e14", "sfn", "batch", "run", ORANGE,
           extra="exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;",
           points=[(1261, 330), (1091, 330)])
    d.edge("e15", "fstore", "batch", "today's features", GREEN)
    d.edge("e16", "registry", "batch", "approved model", GREEN, points=[(926, 470), (1040, 470), (1040, 406)])
    d.edge("e17", "batch", "aurora", "scores + SHAP", ORANGE)
    d.edge("e18", "apigw", "dash", "Risk API", ORANGE)
    d.edge("e19", "aurora", "lambda", "new alerts", ORANGE, points=[(1340, 406), (1340, 160), (1591, 160)])
    d.edge("e20", "aurora", "apigw", "read", ORANGE)
    d.edge("e21", "lambda", "sns", "", ORANGE)
    d.edge("e22", "lambda", "amos", "draft inspection work orders → M&amp;E system", ORANGE,
           extra="exitX=1;exitY=0.25;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;",
           points=[(1640, 213), (1640, 68), (36, 68), (36, 544)])
    d.edge("e23", "dash", "u_mcc", "daily risk list + reasons", ORANGE, points=[(1421, 150), (1700, 150), (1700, 224)])
    d.edge("e24", "sns", "u_rel", "digest", ORANGE, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge("e25", "u_mcc", "dash", "approve / defer / reject", GREY, dashed=True,
           extra="exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=1;entryY=0.75;entryDx=0;entryDy=0;",
           points=[(1825, 330), (1480, 330), (1480, 239)])
    d.edge("e26", "batch", "monitor", "scores + features", RED)
    d.edge("e27", "s3", "monitor", "lagged outcomes (labels)", RED,
           extra="exitX=1;exitY=0.75;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;",
           points=[(640, 419), (640, 520), (1045, 520), (1045, 646)])
    d.edge("e28", "monitor", "cw", "metrics", RED)
    d.edge("e29", "cw", "retrain", "alarm", RED)
    d.edge("e30", "retrain", "pipe", "retrain trigger", RED,
           extra="exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.75;entryDx=0;entryDy=0;",
           points=[(1566, 860), (684, 860), (684, 599)])
    d.edge("e31", "cw", "u_rel", "drift &amp; reliability alerts", RED, extra="exitX=1;exitY=0.25;exitDx=0;exitDy=0;",
           points=[(1500, 633), (1500, 520), (1760, 520), (1760, 490)])
    d.edge("e32", "u_ds", "pipe", "experiments", GREY, dashed=True,
           extra="exitX=0;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.25;entryDx=0;entryDy=0;",
           points=[(1690, 724), (1690, 893), (676, 893), (676, 573)])
    d.edge("e33", "codepipeline", "ecr", "deploy", GREY, dashed=True, points=[(1494, 935), (926, 935)])

    d.text("legend", "<b>Flows</b>&nbsp;&nbsp; <font color='#147EBA'>━ data ingestion</font> &nbsp; "
           "<font color='#1E8900'>━ features / model</font> &nbsp; <font color='#ED7100'>━ scoring &amp; integration</font> &nbsp; "
           "<font color='#7B3FBF'>━ monitoring &amp; retraining</font> &nbsp; <font color='#545B64'>┅ human / CI</font>",
           20, 1092, 1100, 24)
    return d.xml("Production architecture")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
