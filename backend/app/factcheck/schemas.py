from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

ClaimVerdictStatus = Literal[
    "VERIFIED",
    "MOSTLY TRUE",
    "MISLEADING",
    "FALSE",
    "UNVERIFIED",
    "OUTDATED",
    "OPINION",
]

ClaimCategory = Literal[
    "factual",
    "opinion",
    "prediction",
    "historical",
    "financial_live",
    "financial_historical",
]

SourceTier = Literal[
    "Tier 1 — Official / Peer-Reviewed",
    "Tier 2 — Reputable News / Statistical DB",
    "Tier 3 — Reference / Encyclopedia",
    "Tier 4 — Social / Blog / Unverified",
]


class ExtractedClaim(BaseModel):
    claim_id: str
    original_statement: str
    claim_type: ClaimCategory = "factual"
    domain_topic: str = "General"
    entities: List[str] = Field(default_factory=list)
    dates_mentioned: List[str] = Field(default_factory=list)
    numbers_mentioned: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)


class SourceEvidence(BaseModel):
    url: str
    title: str
    domain: str
    publisher: str
    provider: str
    tier: SourceTier
    reliability_score: int
    published_date: str = "Date unspecified"
    freshness_note: str = ""
    snippet: str


class ClaimVerification(BaseModel):
    claim_id: str
    original_statement: str
    claim_type: ClaimCategory
    domain_topic: str
    status: ClaimVerdictStatus
    confidence: float
    explanation: str
    real_world_info: str
    ai_interpretation_note: str
    market_data_notice: Optional[str] = None
    supporting_evidence: List[str] = Field(default_factory=list)
    sources: List[SourceEvidence] = Field(default_factory=list)
    last_checked_at: str


class VerdictCounts(BaseModel):
    verified: int = 0
    mostly_true: int = 0
    misleading: int = 0
    false: int = 0
    unverified: int = 0
    outdated: int = 0
    opinion: int = 0


class FactCheckRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=12000)


class TextModelSignal(BaseModel):
    label: str
    real_probability: float
    fake_probability: float
    trained_dataset: str
    test_accuracy: float
    top_signals: List[str] = Field(default_factory=list)
    note: str


class FactCheckReport(BaseModel):
    report_id: str
    submitted_text: str
    overall_credibility_score: float
    total_claims: int
    counts: VerdictCounts
    summary: str
    facts_vs_interpretation_note: str
    llm_provider_used: str
    gemini_model: Optional[str] = None
    search_providers_used: List[str]
    search_queries_used: List[str] = Field(default_factory=list)
    text_model_signal: Optional[TextModelSignal] = None
    claims: List[ClaimVerification]
    checked_at: str
    processing_ms: int
