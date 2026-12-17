"""Data types of the support pipeline."""

from enum import StrEnum

from pydantic import AwareDatetime, BaseModel, Field


class Category(StrEnum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    FEEDBACK = "feedback"
    OTHER = "other"


class Flag(StrEnum):
    """Conditions that always send an email to a human."""

    DATA_LOSS = "data_loss"
    SERVICE_OUTAGE = "service_outage"
    SECURITY_BREACH = "security_breach"
    REPEAT_CONTACT = "repeat_contact"


class CriticalIssue(StrEnum):
    """The subset of flags that depends on what the email says."""

    DATA_LOSS = "data_loss"
    SERVICE_OUTAGE = "service_outage"
    SECURITY_BREACH = "security_breach"


class Status(StrEnum):
    DRAFT_READY = "draft_ready"
    ESCALATED = "escalated"


class Email(BaseModel):
    message_id: str
    sender: str
    subject: str = ""
    body: str
    received_at: AwareDatetime

    @property
    def text(self) -> str:
        return f"{self.subject}\n{self.body}"


class Classification(BaseModel):
    categories: list[Category] = Field(min_length=1, description="Most important first")
    critical_issues: list[CriticalIssue] = Field(
        description="Critical issues the customer reports, even if worded indirectly; else empty"
    )
    about_refund: bool = Field(description="True if the email asks about or mentions a refund")


class Citation(BaseModel):
    chunk_id: str
    quote: str = Field(description="Exact words copied from that knowledge base section")


class Draft(BaseModel):
    answerable: bool = Field(description="False if the knowledge base does not hold the answer")
    body: str = Field(description="The reply to the customer; empty if not answerable")
    citations: list[Citation]


class SearchKeywords(BaseModel):
    keywords: str = Field(description="English search words, separated by spaces")


class RefundClauses(BaseModel):
    clause_ids: list[str] = Field(description="Ids of the policy clauses that answer the email")
    has_other_questions: bool = Field(description="True if the email also asks something else")


class GroundingVerdict(BaseModel):
    unsupported_claims: list[str] = Field(
        description="Claims in the reply that the sources do not state; empty if all are supported"
    )


class TicketResult(BaseModel):
    """What the pipeline hands to the support team. Nothing is ever sent automatically."""

    message_id: str
    status: Status
    categories: list[Category] = []
    flags: list[Flag] = []
    reason: str = ""
    reply: str | None = None
    sources: list[str] = []
    reviewer_note: str = ""
