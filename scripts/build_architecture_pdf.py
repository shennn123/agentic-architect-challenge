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
        Paragraph("Agentic Architect Challenge: Architecture", TITLE),
        Spacer(1, 3),
        Paragraph(
            "I let the model do the language work (classify, draft, pick a tool) and kept the hard "
            "requirements in plain Python: when to escalate, what a refund reply may say, how "
            "long a summary can be. A prompt instruction is followed most of the time, not every "
            "time. All three parts call Gemini through one small client that adds timeouts, "
            "retries, JSON validation and logging.",
            BODY,
        ),
        Paragraph("Part 1: support emails (LangGraph)", HEADING),
        _support_diagram(),
        Spacer(1, 3),
        Paragraph(
            "Escalation runs first: regex rules plus a contact count kept in SQLite, so a flagged "
            "email never gets to the drafting step. The classifier can add a flag the rules "
            "missed, but it cannot clear one. For refunds the model only picks which policy "
            "clauses apply, and the reply pastes them word for word. Any other draft has to quote "
            "its sources exactly. Code checks the quotes and numbers, then a second model call "
            "looks for unsupported claims. A draft gets one retry, then goes to a human. Nothing "
            "is sent automatically.",
            BODY,
        ),
        Paragraph("Part 2: web summarizer", HEADING),
        Paragraph(
            "My hypothetical original (original_broken.py) fetched the page, took all of its text "
            "and sent it in one prompt. That one prompt is the bottleneck: a long page does not "
            "fit. The fixed version retries the fetch, keeps only the main content, and opens a "
            "real browser only when the static HTML has under 500 characters of text. It "
            "summarizes 12,000-character chunks in parallel and then combines them. The word "
            "limit is counted in code: up to 2 rewrites, then a cut at the end of a sentence.",
            BODY,
        ),
        Paragraph("Part 3: document agent (LangGraph)", HEADING),
        Paragraph(
            "A small loop: the model searches the document, uses the calculator, or answers, with "
            "at most 5 tool rounds. Conversations are stored in SQLite, so they survive a "
            "restart, and long ones get their older turns summarized. Two fixes came from "
            "running the real model. It said the document had nothing on taxis until I listed "
            "the section titles in the search tool's description, and it once got 17% of 2,340 "
            "wrong until the calculator accepted percentages.",
            BODY,
        ),
        Paragraph("Trade-offs", HEADING),
        _table(
            [
                ("What I chose", "Why", "What it costs"),
                (
                    "Broad escalation rules",
                    "Missing a critical email is the worst outcome",
                    "Some ordinary emails go to a human",
                ),
                (
                    "Refund clauses pasted, not written",
                    "The model cannot invent refund terms",
                    "Replies read stiffly",
                ),
                (
                    "Keyword search (BM25), no vector store",
                    "Nothing extra to run; easy to see why a result matched",
                    "No synonyms; would not scale to a large knowledge base",
                ),
                (
                    "A second model call to check each draft",
                    "Catches claims the exact checks miss",
                    "Slower. My first prompt rejected 6 of 24 good drafts; now 1 of 36",
                ),
                (
                    "Browser only as a fallback",
                    "Most pages load fast",
                    "Pages with some static text and a scripted body are missed",
                ),
            ],
            [0.30, 0.34, 0.36],
        ),  # fmt: skip
        Paragraph("Failure points", HEADING),
        _table(
            [
                ("What can fail", "What happens"),
                (
                    "Model is slow, rate limited or down",
                    "Retry with backoff. After that the email escalates, the chat keeps its "
                    "history, the summarizer reports an error",
                ),
                (
                    "Model returns invalid JSON",
                    "One repair attempt that includes the error, then as above",
                ),
                (
                    "Instructions hidden in an email or page",
                    "The text is marked as data in the prompt. Rule flags cannot be removed, and "
                    "a human approves every reply",
                ),
                ("Some page chunks fail", "Up to 25% are tolerated and reported; more is an error"),
                (
                    "Agent keeps calling tools",
                    "Stopped after 5 rounds; it answers with what it has",
                ),
                (
                    "High load",
                    "Bounded worker pool and one shared rate limit. For production I would add a "
                    "durable queue",
                ),
            ],
            [0.36, 0.64],
        ),  # fmt: skip
        Paragraph("How I checked it", HEADING),
        Paragraph(
            "79 offline tests run in CI without an API key. With the real model, 44 of 45 "
            "labelled emails came out right, with 0 missed escalations and 1 sent to a human "
            "unnecessarily; the chat agent passed 14 of 14 conversations. Against a simulated API "
            "with 5% failing requests, 300 emails went through at about 13 per second and none "
            "were lost. Each step logs a trace id, duration and outcome, and message text is "
            "never logged. Known gaps: an email that mixes a refund with another question only "
            "gets the refund part answered, and I wrote the small test set myself, so the numbers "
            "are a sanity check.",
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
