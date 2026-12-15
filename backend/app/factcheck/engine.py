from datetime import datetime, timezone
import os
import re
import secrets
import time
from typing import Any, Dict, List, Optional

from .gemini_service import GeminiFactService
from .llm_provider import LLMProvider
from .schemas import (
    ClaimVerification,
    FactCheckReport,
    TextModelSignal,
    VerdictCounts,
)
from .search_provider import LiveSearchAggregator
from .source_evaluator import rank_and_filter_sources
from .text_model import predict_text_credibility

STATUS_SCORE_MAP = {
    "VERIFIED": 98.0,
    "MOSTLY TRUE": 82.0,
    "UNVERIFIED": 48.0,
    "OUTDATED": 42.0,
    "MISLEADING": 32.0,
    "FALSE": 5.0,
    "OPINION": 70.0,
}


class UniversalFactCheckEngine:
    """
    Modular Universal AI Fact Verification Engine.
    Uses Google Gemini (`google-genai` + Google Search Grounding) as the primary AI engine
    whenever `GEMINI_API_KEY` is configured or `LLM_PROVIDER=gemini`, and preserves
    the modular open-data / local fallback pipeline for offline or unkeyed operation.
    """

    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        search: Optional[LiveSearchAggregator] = None,
        gemini: Optional[GeminiFactService] = None,
    ) -> None:
        self.gemini = gemini or GeminiFactService()
        self.llm = llm or LLMProvider()
        self.search = search or LiveSearchAggregator()

    async def verify_text(self, text: str) -> FactCheckReport:
        ml_raw = predict_text_credibility(text)
        ml_signal = TextModelSignal.model_validate(ml_raw) if ml_raw else None

        pref = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if pref == "gemini" or (pref == "auto" and self.gemini.is_configured()):
            report = await self.gemini.verify_text(text)
            return report.model_copy(update={"text_model_signal": ml_signal})

        t0 = time.perf_counter()
        now_iso = datetime.now(timezone.utc).isoformat()

        extracted = await self.llm.extract_claims(text)
        claim_verifications: List[ClaimVerification] = []
        all_search_providers: List[str] = []

        for claim in extracted:
            terms = list(
                dict.fromkeys(
                    t
                    for t in re.findall(r"[a-z0-9]{3,}", claim.original_statement.lower())
                    if t not in ("the", "and", "for", "with", "that", "this")
                )
            )

            # Skip external search only for pure subjective opinions
            raw_hits: List[Dict[str, Any]] = []
            used_p: List[str] = []
            if claim.claim_type != "opinion":
                raw_hits, used_p = await self.search.search(
                    queries=claim.search_queries,
                    claim_text=claim.original_statement,
                    domain_topic=claim.domain_topic,
                )
                all_search_providers.extend(used_p)

            ranked_sources, independent_domains = rank_and_filter_sources(raw_hits, terms)
            verdict_draft = await self.llm.verify_claim(claim, ranked_sources)

            status = verdict_draft["status"]
            confidence = float(verdict_draft.get("confidence", 50.0))
            explanation = str(verdict_draft.get("explanation", ""))
            real_world_info = str(verdict_draft.get("real_world_info", ""))
            ai_note = str(verdict_draft.get("ai_interpretation_note", ""))

            # Multi-source cross-reference note
            if independent_domains >= 2 and status in ("VERIFIED", "FALSE"):
                explanation += f" Cross-referenced across {independent_domains} independent authoritative domains."
            elif independent_domains == 0 and status in ("VERIFIED", "FALSE") and claim.claim_type != "opinion":
                # Never force high certainty without credible independent sources
                status = "UNVERIFIED"
                confidence = min(confidence, 52.0)
                explanation = "No Tier 1–3 authoritative sources corroborated this claim; downgraded to UNVERIFIED."

            market_notice: Optional[str] = None
            if claim.claim_type in ("financial_live", "financial_historical") or claim.domain_topic == "Finance & Trading":
                if claim.claim_type == "financial_historical":
                    market_notice = (
                        "Historical financial data: reflects past fiscal or market records for the specified period, not current live trading prices."
                    )
                else:
                    market_notice = (
                        "Financial / market data notice: spot feeds (e.g., CoinGecko) reflect point-in-time quotes at verification; equity/news snippets may be delayed and are never presented as real-time order-book quotes."
                    )

            supporting = [f"[{s.publisher} · {s.published_date}] {s.snippet}" for s in ranked_sources[:3]]

            claim_verifications.append(
                ClaimVerification(
                    claim_id=claim.claim_id,
                    original_statement=claim.original_statement,
                    claim_type=claim.claim_type,
                    domain_topic=claim.domain_topic,
                    status=status,  # type: ignore
                    confidence=round(confidence, 1),
                    explanation=explanation,
                    real_world_info=real_world_info,
                    ai_interpretation_note=ai_note,
                    market_data_notice=market_notice,
                    supporting_evidence=supporting,
                    sources=ranked_sources,
                    last_checked_at=now_iso,
                )
            )

        counts = VerdictCounts(
            verified=sum(1 for c in claim_verifications if c.status == "VERIFIED"),
            mostly_true=sum(1 for c in claim_verifications if c.status == "MOSTLY TRUE"),
            misleading=sum(1 for c in claim_verifications if c.status == "MISLEADING"),
            false=sum(1 for c in claim_verifications if c.status == "FALSE"),
            unverified=sum(1 for c in claim_verifications if c.status == "UNVERIFIED"),
            outdated=sum(1 for c in claim_verifications if c.status == "OUTDATED"),
            opinion=sum(1 for c in claim_verifications if c.status == "OPINION"),
        )

        # Calculate overall credibility score (excluding pure opinions when factual claims exist)
        factual_claims = [c for c in claim_verifications if c.status != "OPINION"]
        scored_pool = factual_claims if factual_claims else claim_verifications
        overall_score = (
            round(
                sum(STATUS_SCORE_MAP.get(c.status, 50.0) for c in scored_pool) / len(scored_pool),
                1,
            )
            if scored_pool
            else 50.0
        )

        summary = await self.llm.summarize(
            [
                {
                    "statement": c.original_statement,
                    "status": c.status,
                    "explanation": c.explanation,
                }
                for c in claim_verifications
            ]
        )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return FactCheckReport(
            report_id=f"FC-{secrets.token_hex(4).upper()}",
            submitted_text=text,
            overall_credibility_score=overall_score,
            total_claims=len(claim_verifications),
            counts=counts,
            summary=summary,
            facts_vs_interpretation_note=(
                "Supporting Evidence and Sources list verbatim excerpts and URLs retrieved from external databases; "
                "Verdict Explanations and Summary are AI-synthesized interpretations based strictly on that retrieved evidence."
            ),
            llm_provider_used=self.llm.provider_name,
            search_providers_used=list(dict.fromkeys(all_search_providers)) or ["None (Opinion / Offline)"],
            text_model_signal=ml_signal,
            claims=claim_verifications,
            checked_at=now_iso,
            processing_ms=elapsed_ms,
        )
