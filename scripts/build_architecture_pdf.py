"""Generate docs/architecture.pdf, the one-page architecture document."""

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Group, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.pdf"
WIDTH = A4[0] - 32 * mm - 12  # the page frame adds 6 points of padding on each side

INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
BLUE = colors.HexColor("#dbeafe")
GREY = colors.HexColor("#eef1f4")
RED = colors.HexColor("#fde2e1")
GREEN = colors.HexColor("#d9f2e3")

TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=INK)
HEADING = ParagraphStyle(
    "heading", fontName="Helvetica-Bold", fontSize=10, leading=12, textColor=INK, spaceBefore=6,
    spaceAfter=2,
)  # fmt: skip
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=8.3, leading=10.6, textColor=INK)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.8, leading=9.6)


def _box(d: Group, x: float, y: float, w: float, label: str, note: str, fill) -> None:
    d.add(Rect(x, y, w, 28, rx=3, ry=3, fillColor=fill, strokeColor=MUTED, strokeWidth=0.6))
    d.add(String(x + w / 2, y + 16, label, fontName="Helvetica-Bold", fontSize=8,
                 textAnchor="middle", fillColor=INK))  # fmt: skip
    d.add(String(x + w / 2, y + 6, note, fontName="Helvetica", fontSize=6.6,
                 textAnchor="middle", fillColor=MUTED))  # fmt: skip


def _arrow(d: Group, *points: tuple[float, float]) -> None:
    for (x1, y1), (x2, y2) in zip(points, points[1:], strict=False):
        d.add(Line(x1, y1, x2, y2, strokeColor=MUTED, strokeWidth=0.9))
    (x1, y1), (x2, y2) = points[-2:]
    if x1 == x2:
        s = 4 if y2 > y1 else -4
        head = [x2, y2, x2 - 2.5, y2 - s, x2 + 2.5, y2 - s]
    else:
        s = 4 if x2 > x1 else -4
        head = [x2, y2, x2 - s, y2 - 2.5, x2 - s, y2 + 2.5]
    d.add(Polygon(head, fillColor=MUTED, strokeColor=MUTED, strokeWidth=0.3))


def _support_diagram() -> Drawing:
    canvas = Drawing(WIDTH, 138)
    d = Group(transform=(1, 0, 0, 1, 0, 14))  # leaves room for the arrow below
    canvas.add(d)
    _box(d, 0, 48, 72, "Triage", "rules + history", GREY)
    _box(d, 94, 48, 72, "Classify", "model", BLUE)
    _box(d, 226, 92, 92, "Escalate", "human agent", RED)
    _box(d, 226, 48, 92, "Refund reply", "model picks clauses", BLUE)
    _box(d, 226, 4, 60, "Retrieve", "BM25", GREY)
    _box(d, 304, 4, 60, "Draft", "model", BLUE)
    _box(d, 394, 4, 62, "Verify", "code + model", BLUE)
    _box(d, 424, 48, 68, "Draft ready", "human approves", GREEN)
    _arrow(d, (72, 62), (94, 62))
    _arrow(d, (166, 62), (186, 62), (226, 62))
    d.add(String(206, 65, "refund", fontName="Helvetica-Oblique", fontSize=6.6,
                 textAnchor="middle", fillColor=MUTED))  # fmt: skip
    _arrow(d, (186, 62), (186, 106), (226, 106))
    d.add(String(183, 96, "flagged", fontName="Helvetica-Oblique", fontSize=6.6,
                 textAnchor="end", fillColor=MUTED))  # fmt: skip
    _arrow(d, (186, 62), (186, 18), (226, 18))
    d.add(String(183, 26, "other", fontName="Helvetica-Oblique", fontSize=6.6,
                 textAnchor="end", fillColor=MUTED))  # fmt: skip
    _arrow(d, (286, 18), (304, 18))
    _arrow(d, (364, 22), (394, 22))
    _arrow(d, (394, 11), (364, 11))
    d.add(String(379, 2, "retry", fontName="Helvetica-Oblique", fontSize=6.6,
                 textAnchor="middle", fillColor=MUTED))  # fmt: skip
    _arrow(d, (318, 62), (424, 62))
    _arrow(d, (440, 32), (440, 48))
    _arrow(d, (406, 32), (406, 106), (318, 106))
    d.add(String(362, 109, "failed checks or any error", fontName="Helvetica-Oblique",
                 fontSize=6.6, textAnchor="middle", fillColor=MUTED))  # fmt: skip
    _arrow(d, (334, 4), (334, -5), (256, -5), (256, 4))
    d.add(
        String(
            295,
            -12,
            "no answer found: search once more with new words",
            fontName="Helvetica-Oblique",
            fontSize=6.6,
            textAnchor="middle",
            fillColor=MUTED,
        )
    )
    return canvas


def _table(rows: list[tuple[str, ...]], widths: list[float]) -> Table:
    cells = [[Paragraph(f"<b>{c}</b>" if i == 0 else c, CELL) for c in row]
             for i, row in enumerate(rows)]  # fmt: skip
    table = Table(cells, colWidths=[WIDTH * w for w in widths])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), GREY),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd2d9")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def main() -> None:
    story = [
        Paragraph("Agentic Architect Challenge: System Architecture", TITLE),
        Spacer(1, 3),
        Paragraph(
            "The model handles language: classifying, drafting, choosing tools. Code handles "
            "whatever must always hold: escalation rules, refund wording, length limits. All three "
            "parts use Gemini through one client with timeouts, retries, validated JSON output "
            "and JSON logs.",
            BODY,
        ),
        Paragraph("Part 1: support email agent (LangGraph)", HEADING),
        _support_diagram(),
        Spacer(1, 3),
        Paragraph(
            "Escalation is decided before any drafting step can run. Rules catch data loss, "
            "outages, breaches and more than 3 emails in 7 days; the model can add a flag but "
            "never remove one. Refund replies quote the policy word for word, so there is no "
            "generated refund text to get wrong. Other drafts must cite exact quotes and pass "
            "number and grounding checks.",
            BODY,
        ),
        Paragraph("Part 2: web summarizer", HEADING),
        Paragraph(
            "Fetch over HTTP, render in a browser only if little text is found, extract the main "
            "content, condense chunks in parallel, combine. The bottleneck was sending the whole "
            "page in one prompt. Code counts the words, asks for up to 2 rewrites, then cuts at a "
            "sentence. As the assessment asks, the repository includes the hypothetical "
            "original script.",
            BODY,
        ),
        Paragraph("Part 3: document agent (LangGraph)", HEADING),
        Paragraph(
            "After each step the model chooses to search the document, use the calculator or "
            "answer. SQLite keeps each conversation across restarts. Old turns are folded into a "
            "summary that keeps facts such as the user's name.",
            BODY,
        ),
        Paragraph("Trade-offs", HEADING),
        _table(
            [
                ("Choice", "Gain", "Cost"),
                (
                    "Broad escalation rules",
                    "Critical emails are rarely missed",
                    "Some ordinary emails reach a human",
                ),
                ("Verbatim refund clauses", "No invented refund terms", "Replies sound formal"),
                (
                    "BM25 keyword search",
                    "No extra service; easy to inspect",
                    "The model must bridge synonyms; large sets need more",
                ),
                (
                    "Second model call to verify drafts",
                    "Catches claims that exact checks miss",
                    "More latency and tokens per email",
                ),
                (
                    "Browser only as a fallback",
                    "Most pages load fast",
                    "A page with partial static text may not be rendered",
                ),
            ],
            [0.28, 0.35, 0.37],
        ),  # fmt: skip
        Paragraph("Failure points", HEADING),
        _table(
            [
                ("What can fail", "What happens"),
                (
                    "Model is slow, rate limited or down",
                    "Retry with backoff. Then: email escalates, chat keeps its history, summary "
                    "reports an error",
                ),
                (
                    "Model returns invalid JSON",
                    "One repair attempt that shows the error, then as above",
                ),
                (
                    "Instructions hidden in an email or page",
                    "Marked as data in prompts. Rule flags "
                    "cannot be removed, and no reply is sent without a human",
                ),
                ("Some page chunks fail", "Up to 25% are tolerated and reported; more is an error"),
                ("Agent loops on tools", "Stopped after 5 rounds; it answers with what it has"),
                (
                    "High load",
                    "Bounded worker pools, shared request limit. Next step in production: a "
                    "durable queue and more workers",
                ),
            ],
            [0.36, 0.64],
        ),  # fmt: skip
        Paragraph("Operations", HEADING),
        Paragraph(
            "Every step logs its trace id, duration and outcome; model calls also log tokens. "
            "Message text is not logged. Offline tests cover control flow, guardrails and the API "
            "request format. Labelled emails and conversations measure the real model. A load test "
            "with 5% failing requests processed 300 emails at 13 per second and lost none.",
            BODY,
        ),
    ]
    document = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, title="System Architecture",
        leftMargin=16 * mm, rightMargin=16 * mm, topMargin=12 * mm, bottomMargin=10 * mm,
    )  # fmt: skip
    document.build(story)


if __name__ == "__main__":
    main()
