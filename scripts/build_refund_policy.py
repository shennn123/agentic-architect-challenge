"""Generate the sample refund policy PDF used as a knowledge base document."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "knowledge_base" / "refund_policy.pdf"

SECTIONS = [
    (
        "Annual plans",
        "Annual plans can be refunded in full within 30 days of purchase. After 30 "
        "days, annual plans are not refundable.",
    ),
    (
        "Monthly plans",
        "Monthly payments are not refundable. A customer can cancel at any time and "
        "keep access until the end of the paid month.",
    ),
    (
        "Duplicate or incorrect charges",
        "If a customer was charged twice or charged the wrong "
        "amount, the incorrect charge is refunded in full regardless of plan or date.",
    ),
    (
        "How refunds are paid",
        "Approved refunds go back to the original payment method within 5 to 10 business days.",
    ),
    (
        "Who approves refunds",
        "Every refund must be approved by a billing specialist. Support "
        "agents and automated systems cannot approve or promise a refund.",
    ),
]


def main() -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph("Northwind Notes Refund Policy", styles["Title"])]
    for number, (title, body) in enumerate(SECTIONS, start=1):
        story += [
            Paragraph(f"{number}. {title}", styles["Heading2"]),
            Paragraph(body, styles["BodyText"]),
        ]
    SimpleDocTemplate(str(OUTPUT), pagesize=A4, title="Refund Policy").build(story)


if __name__ == "__main__":
    main()
