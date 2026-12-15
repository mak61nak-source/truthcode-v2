import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from .llm_provider import LLMProvider
from .schemas import (
    ClaimCategory,
    ClaimVerdictStatus,
    ClaimVerification,
    FactCheckReport,
    SourceEvidence,
    VerdictCounts,
)
from .search_provider import LiveSearchAggregator
from .source_evaluator import classify_source, rank_and_filter_sources

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env", override=False)
load_dotenv(BACKEND_DIR.parent / ".env", override=False)

STATUS_SCORE_MAP: Dict[str, float] = {
    "VERIFIED": 98.0,
    "MOSTLY TRUE": 82.0,
    "UNVERIFIED": 48.0,
    "OUTDATED": 42.0,
    "MISLEADING": 32.0,
    "FALSE": 5.0,
    "OPINION": 70.0,
}

SYSTEM_INSTRUCTION = """You are TruthCode, a strict, impartial real-world fact verification engine.
Verify user-submitted text across ANY domain (sports, player stats, celebrities, stocks/crypto, finance, politics, technology, business, science, history, general news). Do not restrict topics to fixed categories.

CRITICAL RULES:
1. Break the submitted text into individual atomic claims. For long text, cover all key factual assertions, statistics, dates, names, quotes, and opinions.
2. You MUST use the Google Search tool to research external real-world evidence for every verifiable factual claim (do NOT rely solely on pretrained memory, especially for stats, records, current officeholders, prices, recent news, or exact figures).
3. Assign each claim EXACTLY ONE status:
   - "VERIFIED": Strong independent evidence clearly supports the claim.
   - "MOSTLY TRUE": Generally accurate, minor missing nuance/context.
   - "MISLEADING": Uses real elements/stats out of context or creates a false impression.
   - "FALSE": Reliable external evidence contradicts the claim.
   - "UNVERIFIED": Insufficient, absent, or conflicting reliable evidence; NEVER guess TRUE/FALSE when unsure.
   - "OUTDATED": Was accurate previously, but no longer reflects current reality (e.g., former title/record).
   - "OPINION": Subjective viewpoint, preference, or unverified future prediction rather than a verifiable fact.
4. For financial/stock/crypto claims, distinguish historical market data from live prices and never present delayed snippets as real-time order-book quotes.
5. Never invent or fabricate URLs, statistics, quotes, or publication dates. Only state findings actually observed in Google Search grounding results.
6. Return ONLY a valid JSON object (no conversational preamble outside JSON) with this exact structure:
{
  "claims": [
    {
      "original_statement": "exact claim extracted from user text",
      "claim_type": "factual|opinion|prediction|historical|financial_live|financial_historical",
      "domain_topic": "short domain label e.g. Sports, Finance & Trading, Celebrities, Technology, Politics, Science, History, General News",
      "status": "VERIFIED|MOSTLY TRUE|MISLEADING|FALSE|UNVERIFIED|OUTDATED|OPINION",
      "confidence": 0.0,
      "explanation": "clear reasoning explaining why this verdict applies, distinguishing facts from nuance",
      "real_world_info": "concise factual summary of what retrieved real-world evidence shows (exact figures/dates/holders)",
      "supporting_evidence": ["brief key fact 1 from search evidence", "brief key fact 2"],
      "market_data_notice": null
    }
  ],
  "summary": "2-3 sentence executive summary of overall accuracy across all analyzed claims."
}"""


class GeminiClaimDraft(BaseModel):
    original_statement: str = Field(..., min_length=1)
    claim_type: ClaimCategory = "factual"
    domain_topic: str = "General News"
    status: ClaimVerdictStatus
    confidence: float = Field(default=60.0, ge=0.0, le=100.0)
    explanation: str = Field(..., min_length=1)
    real_world_info: str = Field(..., min_length=1)
    supporting_evidence: List[str] = Field(default_factory=list)
    market_data_notice: Optional[str] = None


class GeminiPayloadDraft(BaseModel):
    claims: List[GeminiClaimDraft] = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)


class GeminiExtractedClaimItem(BaseModel):
    original_statement: str = Field(..., min_length=1)
    claim_type: ClaimCategory = "factual"
    domain_topic: str = "General News"
    search_queries: List[str] = Field(default_factory=list)


class GeminiExtractionDraft(BaseModel):
    claims: List[GeminiExtractedClaimItem] = Field(..., min_length=1)


class GeminiServiceError(Exception):
    """Sanitized exception representing Gemini configuration, auth, quota, or upstream failures."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = _redact_secrets(detail)


def _redact_secrets(text: str) -> str:
    return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", text or "")


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(cleaned[start : idx + 1])
                        return parsed if isinstance(parsed, dict) else None
                    except json.JSONDecodeError:
                        return None
    return None


def _chunk_text_intelligently(text: str, max_chars: int = 3600) -> List[str]:
    clean = text.strip()
    if len(clean) <= max_chars:
        return [clean]

    # Split along paragraph or sentence boundaries to stay coherent while bounding token size
    units = re.split(r"(?:\n\s*\n+|(?<=[.!?])\s+)", clean)
    chunks: List[str] = []
    current: List[str] = []
    curr_len = 0

    for unit in units:
        u = unit.strip()
        if not u:
            continue
        if len(u) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current, curr_len = [], 0
            for i in range(0, len(u), max_chars):
                chunks.append(u[i : i + max_chars])
            continue
        if curr_len + len(u) + 1 > max_chars and current:
            chunks.append(" ".join(current))
            current = [u]
            curr_len = len(u)
        else:
            current.append(u)
            curr_len += len(u) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks or [clean[:max_chars]]


def _classify_api_error(exc: Exception) -> GeminiServiceError:
    msg = _redact_secrets(str(exc))
    low = msg.lower()
    if (
        "api_key_invalid" in low
        or "api key not valid" in low
        or "permission_denied" in low
        or "unauthenticated" in low
        or "401" in low
        or "403" in low
    ):
        return GeminiServiceError(
            401,
            "Gemini API authentication failed. Check that GEMINI_API_KEY in v2/backend/.env is valid and active.",
        )
    if "resource_exhausted" in low or "429" in low or "quota" in low or "rate limit" in low:
        return GeminiServiceError(
            429,
            "Gemini API rate limit or quota exceeded. Please wait briefly and try again.",
        )
    if (
        "unavailable" in low
        or "high demand" in low
        or "overloaded" in low
        or "503" in low
    ):
        return GeminiServiceError(
            503,
            "Gemini API is temporarily experiencing high demand (503). Please retry in a few seconds.",
        )
    if "not_found" in low or "is not found" in low or "unsupported model" in low or "404" in low:
        return GeminiServiceError(
            503,
            f"Configured Gemini model is unavailable ({msg[:180]}). Update GEMINI_MODEL in v2/backend/.env (e.g. gemini-3.5-flash-lite).",
        )
    if "timeout" in low or "timed out" in low or "deadline_exceeded" in low or "504" in low or "connect" in low:
        return GeminiServiceError(
            504,
            "Timed out waiting for Gemini API response. Please retry or submit fewer claims at once.",
        )
    return GeminiServiceError(502, f"Gemini verification request failed: {msg[:240]}")


def _extract_grounding_sources(response: Any) -> Tuple[List[SourceEvidence], List[Tuple[str, List[int]]], List[str]]:
    """Extract Grounding Chunks, Support Segment Mappings, and Web Search Queries from Gemini response."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return [], [], []

    metadata = getattr(candidates[0], "grounding_metadata", None)
    if not metadata:
        return [], [], []

    queries = [str(q) for q in (getattr(metadata, "web_search_queries", None) or []) if q]
    raw_chunks = getattr(metadata, "grounding_chunks", None) or []
    raw_supports = getattr(metadata, "grounding_supports", None) or []

    chunks: List[SourceEvidence] = []
    for chunk in raw_chunks:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        uri = str(getattr(web, "uri", "") or "").strip()
        title = str(getattr(web, "title", "") or "Google Search Grounded Source").strip()
        if not uri:
            continue

        # Preserve official Grounding URI; derive display domain from title if title is domain-like
        domain_hint = title.lower() if "." in title and " " not in title else urlparse(uri).netloc
        ev = classify_source(
            url=uri,
            title=title,
            publisher=title if "." not in title else title,
            provider="Google Search Grounding",
            published_date="Live Web Grounding",
            snippet=f"Retrieved via Google Search grounding for live verification ({title}).",
        )
        if domain_hint and "." in domain_hint and not domain_hint.startswith("vertexaisearch"):
            cleaned_dom = domain_hint[4:] if domain_hint.startswith("www.") else domain_hint
            ev_classified = classify_source(
                url=f"https://{cleaned_dom}/",
                title=title,
                publisher=title,
                provider="Google Search Grounding",
                published_date="Live Web Grounding",
                snippet=ev.snippet,
            )
            # Keep the real grounding redirect URL while preserving accurate domain tier classification
            ev = SourceEvidence(
                url=uri,
                title=title,
                domain=cleaned_dom,
                publisher=title,
                provider="Google Search Grounding",
                tier=ev_classified.tier,
                reliability_score=ev_classified.reliability_score,
                published_date="Live Web Grounding",
                freshness_note="Live Google Search Grounding",
                snippet=ev.snippet,
            )
        chunks.append(ev)

    supports: List[Tuple[str, List[int]]] = []
    for sup in raw_supports:
        seg = getattr(sup, "segment", None)
        seg_text = str(getattr(seg, "text", "") or "").strip() if seg else ""
        indices = [int(i) for i in (getattr(sup, "grounding_chunk_indices", None) or [])]
        if seg_text and indices:
            supports.append((seg_text, indices))

    return chunks, supports, queries


def _match_claim_sources(
    claim_text: str,
    real_world_info: str,
    chunks: List[SourceEvidence],
    supports: List[Tuple[str, List[int]]],
    limit: int = 5,
) -> List[SourceEvidence]:
    if not chunks:
        return []

    claim_terms = set(re.findall(r"[a-z0-9]{4,}", f"{claim_text} {real_world_info}".lower()))
    matched_indices: List[int] = []
    chunk_snippets: Dict[int, str] = {}

    for seg_text, indices in supports:
        seg_terms = set(re.findall(r"[a-z0-9]{4,}", seg_text.lower()))
        if claim_terms & seg_terms:
            for idx in indices:
                if 0 <= idx < len(chunks):
                    if idx not in matched_indices:
                        matched_indices.append(idx)
                    if idx not in chunk_snippets:
                        chunk_snippets[idx] = seg_text

    if not matched_indices:
        matched_indices = list(range(min(limit, len(chunks))))

    out: List[SourceEvidence] = []
    seen_urls = set()
    for idx in matched_indices[:limit]:
        src = chunks[idx]
        if src.url in seen_urls:
            continue
        seen_urls.add(src.url)
        snippet = chunk_snippets.get(idx) or src.snippet
        out.append(src.model_copy(update={"snippet": snippet[:650]}))
    return out


class GeminiFactService:
    """
    Centralized Google Gemini API verification service powered by the official
    `google-genai` SDK and native Google Search grounding.
    """

    def __init__(self, model: Optional[str] = None, client: Any = None) -> None:
        self.model = (
            model
            or os.getenv("GEMINI_MODEL", "").strip()
            or os.getenv("LLM_MODEL", "").strip()
            or DEFAULT_GEMINI_MODEL
        )
        self._injected_client = client
        self._cached_client: Any = None
        self._cached_api_key: str = ""
        self._grounding_blocked_until: float = 0.0
        self._report_cache: Dict[str, Tuple[float, FactCheckReport]] = {}

    def is_configured(self) -> bool:
        if self._injected_client is not None:
            return True
        return bool(os.getenv("GEMINI_API_KEY", "").strip())

    def _get_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise GeminiServiceError(
                503,
                "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY to v2/backend/.env.",
            )
        if self._cached_client is not None and self._cached_api_key == api_key:
            return self._cached_client
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiServiceError(
                500,
                "Official `google-genai` SDK is not installed on the backend.",
            ) from exc
        # Keep per-model timeout at 12s and 1 attempt so rotation across healthy models stays fast
        http_opts = types.HttpOptions(
            timeout=12000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._cached_client = genai.Client(api_key=api_key, http_options=http_opts)
        self._cached_api_key = api_key
        return self._cached_client

    async def _call_with_model_fallback(
        self,
        client: Any,
        preferred_model: str,
        contents: Any,
        config: Any,
        *,
        has_search_tool: bool = False,
    ) -> Tuple[Optional[Any], str, bool]:
        """Call generate_content with automatic rotation across active models on 404/503/429."""
        candidate_models = list(dict.fromkeys([preferred_model, *FALLBACK_GEMINI_MODELS]))
        last_exc: Optional[Exception] = None

        for m_name in candidate_models:
            try:
                resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=m_name,
                    contents=contents,
                    config=config,
                )
                return resp, m_name, False
            except Exception as exc:
                last_exc = exc
                err_low = _redact_secrets(str(exc)).lower()
                if (
                    "not_found" in err_low
                    or "404" in err_low
                    or "unavailable" in err_low
                    or "503" in err_low
                    or "high demand" in err_low
                    or "deadline_exceeded" in err_low
                    or "504" in err_low
                    or "timed out" in err_low
                ):
                    continue
                if "429" in err_low or "resource_exhausted" in err_low or "quota" in err_low:
                    if has_search_tool:
                        return None, m_name, True
                    continue
                raise _classify_api_error(exc) from exc

        assert last_exc is not None
        raise _classify_api_error(last_exc) from last_exc

    async def _generate_grounded_chunk(
        self, chunk_text: str
    ) -> Tuple[
        GeminiPayloadDraft,
        List[SourceEvidence],
        List[Tuple[str, List[int]]],
        List[str],
        Optional[Dict[int, List[SourceEvidence]]],
        List[str],
        str,
    ]:
        from google.genai import types

        client = self._get_client()
        # Skip repeated 429 grounding probes when free-tier grounding quota was recently rejected
        if self._injected_client is None and time.monotonic() < self._grounding_blocked_until:
            return await self._generate_hybrid_web_chunk(client, self.model, chunk_text)

        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.0,
            system_instruction=SYSTEM_INSTRUCTION,
        )
        prompt = (
            "Analyze and verify every factual claim and opinion in the following user text using live Google Search grounding. "
            "Return ONLY valid JSON following the schema specified in your system instructions.\n\n"
            f"SUBMITTED TEXT:\n\"\"\"\n{chunk_text}\n\"\"\""
        )

        response, active_model, grounding_quota_blocked = await self._call_with_model_fallback(
            client,
            self.model,
            prompt,
            config,
            has_search_tool=True,
        )

        if grounding_quota_blocked or response is None:
            if grounding_quota_blocked and self._injected_client is None:
                self._grounding_blocked_until = time.monotonic() + 900.0
            return await self._generate_hybrid_web_chunk(client, active_model, chunk_text)

        raw_text = str(getattr(response, "text", "") or "")
        chunks, supports, queries = _extract_grounding_sources(response)

        parsed = _extract_json_object(raw_text)
        validated = self._validate_or_none(parsed)

        if validated is None:
            repair_config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GeminiPayloadDraft,
                temperature=0.0,
            )
            try:
                repaired, _, _ = await self._call_with_model_fallback(
                    client,
                    active_model,
                    f"Convert this grounded fact-check output strictly into valid JSON matching the schema:\n\n{raw_text}",
                    repair_config,
                )
                validated = self._validate_or_none(_extract_json_object(str(getattr(repaired, "text", "") or "")))
            except Exception:
                validated = None

        if validated is None:
            raise GeminiServiceError(
                502,
                "Gemini verification succeeded upstream but returned malformed structured JSON.",
            )

        return validated, chunks, supports, queries, None, ["Google Search Grounding"], active_model

    async def _generate_hybrid_web_chunk(
        self, client: Any, model_name: str, chunk_text: str
    ) -> Tuple[
        GeminiPayloadDraft,
        List[SourceEvidence],
        List[Tuple[str, List[int]]],
        List[str],
        Dict[int, List[SourceEvidence]],
        List[str],
        str,
    ]:
        """
        Free-tier compatible two-stage live verification:
        1) Gemini extracts claims & targeted search queries.
        2) LiveSearchAggregator retrieves real-world web & official API evidence.
        3) Gemini verifies every claim strictly against retrieved evidence.
        """
        from google.genai import types

        # Skip an extra Gemini extraction call on short single-claim inputs to halve latency and token usage
        stripped = chunk_text.strip()
        sent_splits = [s for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
        if len(stripped) <= 220 and len(sent_splits) <= 1:
            local_claims = LLMProvider()._local_extract_claims(stripped)
            extracted = GeminiExtractionDraft(
                claims=[
                    GeminiExtractedClaimItem(
                        original_statement=c.original_statement,
                        claim_type=c.claim_type,
                        domain_topic=c.domain_topic,
                        search_queries=c.search_queries or [c.original_statement],
                    )
                    for c in local_claims
                ]
            )
            active_model = model_name
        else:
            extract_cfg = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GeminiExtractionDraft,
                temperature=0.0,
                max_output_tokens=1024,
            )
            extract_prompt = (
                "Split the following user text into individual atomic claims across ANY subject (sports, celebrities, finance, politics, tech, science, history, news). "
                "Classify each claim_type as factual, opinion, prediction, historical, financial_live, or financial_historical. "
                "Provide 2 concise web search queries for every non-opinion claim.\n\n"
                f"TEXT:\n\"\"\"\n{chunk_text}\n\"\"\""
            )
            try:
                ext_resp, active_model, _ = await self._call_with_model_fallback(
                    client, model_name, extract_prompt, extract_cfg
                )
                ext_obj = _extract_json_object(str(getattr(ext_resp, "text", "") or ""))
                extracted = GeminiExtractionDraft.model_validate(ext_obj)
            except GeminiServiceError as exc:
                if exc.status_code not in (503, 504):
                    raise
                local_claims = LLMProvider()._local_extract_claims(stripped)
                extracted = GeminiExtractionDraft(
                    claims=[
                        GeminiExtractedClaimItem(
                            original_statement=c.original_statement,
                            claim_type=c.claim_type,
                            domain_topic=c.domain_topic,
                            search_queries=c.search_queries or [c.original_statement],
                        )
                        for c in local_claims
                    ]
                )
            except ValidationError as exc:
                raise GeminiServiceError(502, "Gemini returned invalid claim extraction JSON.") from exc

        search_agg = LiveSearchAggregator(timeout_sec=4.0)
        claim_sources_map: Dict[int, List[SourceEvidence]] = {}
        all_queries: List[str] = []
        used_providers: List[str] = []
        evidence_blocks: List[str] = [""] * len(extracted.claims)

        async def _research_claim(idx: int, item: GeminiExtractedClaimItem) -> None:
            q_list = item.search_queries or [item.original_statement]
            if item.claim_type == "opinion":
                claim_sources_map[idx] = []
                evidence_blocks[idx] = (
                    f"CLAIM {idx + 1}: {item.original_statement}\nTYPE: opinion\nSOURCES: None (subjective opinion)."
                )
                return
            all_queries.extend(q_list[:2])
            raw_hits, provs = await search_agg.search(
                queries=q_list,
                claim_text=item.original_statement,
                domain_topic=item.domain_topic,
            )
            used_providers.extend(provs)
            terms = [t for t in re.findall(r"[a-z0-9]{3,}", item.original_statement.lower()) if t not in ("the", "and", "for", "with")]
            ranked, _ = rank_and_filter_sources(raw_hits, terms, max_results=5)
            claim_sources_map[idx] = ranked

            if ranked:
                src_lines = "\n".join(
                    f"  - [{s.publisher} | {s.tier} | {s.published_date}] {s.title}: {s.snippet} (URL: {s.url})"
                    for s in ranked
                )
            else:
                src_lines = "  - NO EXTERNAL SOURCES FOUND."
            evidence_blocks[idx] = (
                f"CLAIM {idx + 1}: {item.original_statement}\nTYPE: {item.claim_type} | TOPIC: {item.domain_topic}\nRETRIEVED EVIDENCE:\n{src_lines}"
            )

        await asyncio.gather(*(_research_claim(i, it) for i, it in enumerate(extracted.claims)))

        verify_cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GeminiPayloadDraft,
            temperature=0.0,
            max_output_tokens=2048,
            system_instruction=SYSTEM_INSTRUCTION,
        )
        verify_prompt = (
            "Verify each claim below STRICTLY using the retrieved external web/API evidence provided. "
            "If NO external evidence supports or contradicts a factual claim, mark it UNVERIFIED. "
            "Preserve exact facts, dates, and numbers from retrieved sources and keep claim ordering 1-to-1.\n\n"
            + "\n\n".join(evidence_blocks)
        )
        validated: Optional[GeminiPayloadDraft] = None
        try:
            ver_resp, active_model, _ = await self._call_with_model_fallback(
                client, active_model, verify_prompt, verify_cfg
            )
            ver_obj = _extract_json_object(str(getattr(ver_resp, "text", "") or ""))
            validated = self._validate_or_none(ver_obj)
        except GeminiServiceError as exc:
            if exc.status_code not in (503, 504):
                raise
            # Graceful fallback when Google's inference servers hit transient 503/504 overload:
            # evaluate the already-retrieved live sources locally instead of failing the request.
            local_llm = LLMProvider()
            local_drafts: List[GeminiClaimDraft] = []
            for idx, item in enumerate(extracted.claims):
                local_ext = local_llm._local_extract_claims(item.original_statement)[0]
                srcs = claim_sources_map.get(idx, [])
                if item.claim_type == "opinion":
                    local_res = {
                        "status": "OPINION",
                        "confidence": 92.0,
                        "explanation": "Expresses a personal viewpoint or subjective evaluation rather than a verifiable fact.",
                        "real_world_info": "Subjective value judgment without an objective factual ground truth.",
                    }
                else:
                    local_res = local_llm._local_verify_claim(local_ext, srcs)
                local_drafts.append(
                    GeminiClaimDraft(
                        original_statement=item.original_statement,
                        claim_type=item.claim_type,
                        domain_topic=item.domain_topic,
                        status=local_res["status"],
                        confidence=float(local_res.get("confidence", 50.0)),
                        explanation=str(local_res.get("explanation", "")),
                        real_world_info=str(local_res.get("real_world_info", "")),
                        supporting_evidence=[f"[{s.publisher}] {s.snippet}" for s in srcs[:3]],
                    )
                )
            validated = GeminiPayloadDraft(
                claims=local_drafts,
                summary=(
                    f"Analyzed {len(local_drafts)} claim(s) against retrieved live web sources "
                    f"(Gemini experienced a temporary upstream {exc.status_code} timeout, so evidence adjudication completed locally)."
                ),
            )
            active_model = f"{active_model} (503/504 Fallback)"

        if validated is None:
            raise GeminiServiceError(502, "Gemini returned invalid verification JSON.")

        return (
            validated,
            [],
            [],
            list(dict.fromkeys(all_queries)),
            claim_sources_map,
            list(dict.fromkeys(used_providers)) or ["Open Web Research"],
            active_model,
        )

    def _validate_or_none(self, obj: Optional[Dict[str, Any]]) -> Optional[GeminiPayloadDraft]:
        if not obj:
            return None
        try:
            return GeminiPayloadDraft.model_validate(obj)
        except ValidationError:
            return None

    async def verify_text(self, text: str) -> FactCheckReport:
        t0 = time.perf_counter()
        cache_key = " ".join(text.split()).lower()
        if self._injected_client is None:
            cached = self._report_cache.get(cache_key)
            if cached and (time.monotonic() - cached[0]) < 600.0:
                return cached[1].model_copy(
                    update={
                        "report_id": f"FC-{secrets.token_hex(4).upper()}",
                        "processing_ms": max(1, int((time.perf_counter() - t0) * 1000)),
                    }
                )

        now_iso = datetime.now(timezone.utc).isoformat()
        text_chunks = _chunk_text_intelligently(text, max_chars=3600)

        all_claims: List[ClaimVerification] = []
        all_queries: List[str] = []
        all_providers: List[str] = []
        chunk_summaries: List[str] = []
        active_model_used = self.model
        claim_counter = 0

        # Bound chunk count on extremely massive inputs to avoid runaway API costs
        for chunk_text in text_chunks[:2]:
            (
                payload,
                ground_chunks,
                supports,
                queries,
                claim_sources_map,
                providers_used,
                used_model,
            ) = await self._generate_grounded_chunk(chunk_text)
            active_model_used = used_model
            all_queries.extend(queries)
            all_providers.extend(providers_used)
            chunk_summaries.append(payload.summary)

            for draft_idx, draft in enumerate(payload.claims):
                claim_counter += 1
                claim_id = f"CLM-{claim_counter:02d}"
                if claim_sources_map is not None:
                    sources = claim_sources_map.get(draft_idx, [])
                else:
                    sources = _match_claim_sources(
                        draft.original_statement,
                        draft.real_world_info,
                        ground_chunks,
                        supports,
                    )

                status = draft.status
                confidence = float(draft.confidence)
                explanation = draft.explanation.strip()
                real_world_info = draft.real_world_info.strip()

                # Enforce strict grounding invariant: never assert high-certainty factual verdict with zero web evidence
                if draft.claim_type != "opinion" and status != "OPINION" and not sources:
                    if status in ("VERIFIED", "MOSTLY TRUE", "FALSE", "MISLEADING", "OUTDATED"):
                        status = "UNVERIFIED"
                        confidence = min(confidence, 48.0)
                        explanation = (
                            "No external web grounding sources were returned for this claim; marked UNVERIFIED instead of guessing."
                        )

                market_notice = draft.market_data_notice
                if not market_notice and (
                    draft.claim_type in ("financial_live", "financial_historical")
                    or "finance" in draft.domain_topic.lower()
                    or "trading" in draft.domain_topic.lower()
                    or "crypto" in draft.domain_topic.lower()
                    or "stock" in draft.domain_topic.lower()
                ):
                    if draft.claim_type == "financial_historical":
                        market_notice = (
                            "Historical market / financial figure: reflects past period records rather than live order-book prices."
                        )
                    else:
                        market_notice = (
                            "Financial / market data notice: retrieved web quotes reflect search-indexed prices at verification time, not real-time order-book execution feeds."
                        )

                supporting = [s for s in draft.supporting_evidence if s][:4]
                if not supporting and sources:
                    supporting = [f"[{s.publisher}] {s.snippet}" for s in sources[:3]]

                all_claims.append(
                    ClaimVerification(
                        claim_id=claim_id,
                        original_statement=draft.original_statement.strip(),
                        claim_type=draft.claim_type,
                        domain_topic=draft.domain_topic.strip() or "General News",
                        status=status,
                        confidence=round(confidence, 1),
                        explanation=explanation,
                        real_world_info=real_world_info,
                        ai_interpretation_note=(
                            f"Analyzed by {active_model_used} with live web grounding; verdict derived strictly from retrieved external sources."
                        ),
                        market_data_notice=market_notice,
                        supporting_evidence=supporting,
                        sources=sources,
                        last_checked_at=now_iso,
                    )
                )

        counts = VerdictCounts(
            verified=sum(1 for c in all_claims if c.status == "VERIFIED"),
            mostly_true=sum(1 for c in all_claims if c.status == "MOSTLY TRUE"),
            misleading=sum(1 for c in all_claims if c.status == "MISLEADING"),
            false=sum(1 for c in all_claims if c.status == "FALSE"),
            unverified=sum(1 for c in all_claims if c.status == "UNVERIFIED"),
            outdated=sum(1 for c in all_claims if c.status == "OUTDATED"),
            opinion=sum(1 for c in all_claims if c.status == "OPINION"),
        )

        factual_claims = [c for c in all_claims if c.status != "OPINION"]
        scored_pool = factual_claims if factual_claims else all_claims
        overall_score = (
            round(
                sum(STATUS_SCORE_MAP.get(c.status, 50.0) for c in scored_pool) / len(scored_pool),
                1,
            )
            if scored_pool
            else 50.0
        )

        unique_queries = list(dict.fromkeys(all_queries))
        unique_providers = list(dict.fromkeys(all_providers))
        summary = " ".join(dict.fromkeys(chunk_summaries))

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        report = FactCheckReport(
            report_id=f"FC-{secrets.token_hex(4).upper()}",
            submitted_text=text,
            overall_credibility_score=overall_score,
            total_claims=len(all_claims),
            counts=counts,
            summary=summary,
            facts_vs_interpretation_note=(
                "Supporting Evidence and Source Citations preserve real external URLs and grounding metadata returned during verification; "
                "Explanations and Summary are Gemini-synthesized analyses grounded in those citations."
            ),
            llm_provider_used=f"Google Gemini ({active_model_used})",
            gemini_model=active_model_used,
            search_providers_used=unique_providers
            if (unique_queries or any(c.sources for c in all_claims))
            else ["Google Gemini (Opinion / No External Search Needed)"],
            search_queries_used=unique_queries,
            claims=all_claims,
            checked_at=now_iso,
            processing_ms=elapsed_ms,
        )
        if self._injected_client is None:
            if len(self._report_cache) >= 64:
                oldest = next(iter(self._report_cache))
                del self._report_cache[oldest]
            self._report_cache[cache_key] = (time.monotonic(), report)
        return report
