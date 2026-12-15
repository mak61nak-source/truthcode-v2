from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import uuid

import httpx

from .schemas import ClaimVerdictStatus, ExtractedClaim, SourceEvidence

OPINION_MARKERS = (
    "i think",
    "i believe",
    "in my opinion",
    "arguably",
    "best ever",
    "worst ever",
    "greatest of all time",
    "goat",
    "should be",
    "ought to",
    "looks like",
    "probably",
    "might become",
    "will likely",
    "predict",
)

PREDICTION_MARKERS = (
    "will reach",
    "will hit",
    "will win",
    "by 2030",
    "by 2028",
    "next year",
    "going to skyrocket",
    "forecasted to",
)

TOPIC_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Sports", ("goal", "goals", "match", "fifa", "world cup", "cricket", "ipl", "nba", "transfer", "ronaldo", "messi", "kohli", "trophy", "league")),
    ("Finance & Trading", ("stock", "share price", "nasdaq", "nifty", "sensex", "bitcoin", "btc", "ethereum", "crypto", "gdp", "inflation", "market cap", "revenue", "earnings", "usd", "trillion")),
    ("Technology", ("apple", "iphone", "google", "openai", "microsoft", "nvidia", "ai model", "gpu", "software", "ios", "android", "launched", "release")),
    ("Politics & Policy", ("prime minister", "president", "parliament", "election", "government", "ministry", "policy", "senate", "congress", "bill", "cabinet")),
    ("Science & Education", ("study", "research", "university", "scientist", "nasa", "physics", "celsius", "vaccine", "dna", "planet", "light", "boiling")),
    ("Celebrities & Culture", ("actor", "actress", "singer", "grammy", "oscar", "celebrity", "album", "movie", "box office", "married", "divorce")),
    ("History", ("century", "war", "empire", "independence", "1947", "1969", "1914", "1945", "ancient", "king", "queen", "founded")),
]


def _detect_topic(text: str) -> str:
    low = text.lower()
    for topic, kws in TOPIC_RULES:
        if any(k in low for k in kws):
            return topic
    return "General News"


def _parse_nums(text: str) -> List[Tuple[str, float, str, bool]]:
    out = []
    re_num = re.compile(
        r"(\$?\s*-?\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million|crore|lakh|percent|%|goals|meters|metres|km|usd)?",
        re.IGNORECASE,
    )
    for m in re_num.finditer(text):
        base = float(m.group(1).replace("$", "").replace(",", "").strip())
        unit = (m.group(2) or "").lower()
        mult = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "crore": 1e7, "lakh": 1e5}.get(unit, 1.0)
        is_year = not unit and base.is_integer() and 1000 <= base <= 2100
        out.append((m.group(0).strip(), base * mult, unit, is_year))
    return out


class LLMProvider:
    """Provider-independent LLM wrapper supporting Gemini, Groq, OpenAI, and Local Fallback."""

    def __init__(self) -> None:
        self.provider_name = self._resolve_provider()

    def _resolve_provider(self) -> str:
        pref = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if pref == "local":
            return "local"
        if pref in ("gemini", "auto") and os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if pref in ("groq", "auto") and os.getenv("GROQ_API_KEY"):
            return "groq"
        if pref in ("openai", "auto") and os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("LLM_API_KEY"):
            return pref if pref != "auto" else "openai"
        return "local"

    async def _call_json_llm(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        if self.provider_name == "local":
            return None

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                if self.provider_name == "gemini":
                    key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")
                    model = os.getenv("LLM_MODEL", "gemini-2.0-flash")
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
                    r = await client.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
                        },
                    )
                    if r.status_code == 200:
                        txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                        return json.loads(txt)

                elif self.provider_name in ("groq", "openai"):
                    if self.provider_name == "groq":
                        key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY", "")
                        base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
                        model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
                    else:
                        key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY", "")
                        base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
                        model = os.getenv("LLM_MODEL", "gpt-4o-mini")

                    r = await client.post(
                        f"{base.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {key}"},
                        json={
                            "model": model,
                            "temperature": 0.1,
                            "response_format": {"type": "json_object"},
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                        },
                    )
                    if r.status_code == 200:
                        txt = r.json()["choices"][0]["message"]["content"]
                        return json.loads(txt)
        except Exception:
            return None
        return None

    async def extract_claims(self, text: str) -> List[ExtractedClaim]:
        if self.provider_name != "local":
            sys_prompt = (
                "You are a precision claim-extraction engine. Break the submitted text into individual "
                "verifiable claims, opinions, or predictions. Return JSON: {\"claims\": [{\"original_statement\": str, "
                "\"claim_type\": \"factual\"|\"opinion\"|\"prediction\"|\"historical\"|\"financial_live\"|\"financial_historical\", "
                "\"domain_topic\": str, \"entities\": [str], \"dates_mentioned\": [str], \"numbers_mentioned\": [str], \"search_queries\": [str]}]}. "
                "Distinguish opinions/predictions from factual claims."
            )
            res = await self._call_json_llm(sys_prompt, f"Submitted text:\n{text}")
            if res and isinstance(res.get("claims"), list) and res["claims"]:
                out: List[ExtractedClaim] = []
                for idx, raw in enumerate(res["claims"][:8], start=1):
                    stmt = str(raw.get("original_statement", "")).strip()
                    if not stmt:
                        continue
                    out.append(
                        ExtractedClaim(
                            claim_id=f"CLM-{idx:02d}-{uuid.uuid4().hex[:4].upper()}",
                            original_statement=stmt,
                            claim_type=raw.get("claim_type", "factual"),
                            domain_topic=raw.get("domain_topic", _detect_topic(stmt)),
                            entities=list(raw.get("entities", [])),
                            dates_mentioned=list(raw.get("dates_mentioned", [])),
                            numbers_mentioned=list(raw.get("numbers_mentioned", [])),
                            search_queries=list(raw.get("search_queries", [stmt]))[:3],
                        )
                    )
                if out:
                    return out

        return self._local_extract_claims(text)

    def _local_extract_claims(self, text: str) -> List[ExtractedClaim]:
        cleaned = re.sub(r"\s+", " ", text.strip())
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 3]
        if not sentences:
            sentences = [cleaned]

        clauses: List[str] = []
        for s in sentences:
            parts = re.split(r"\s*(?:;\s+|\band\b|\bwhile\b|\bwhereas\b)\s*", s, flags=re.IGNORECASE)
            if len(parts) > 1 and all(len(p.split()) >= 4 for p in parts):
                clauses.extend(p.strip() for p in parts)
            else:
                clauses.append(s)

        curr_year = datetime.now(timezone.utc).year
        out: List[ExtractedClaim] = []
        for idx, stmt in enumerate(clauses[:8], start=1):
            low = stmt.lower()
            entities = list(
                dict.fromkeys(
                    m.strip()
                    for m in re.findall(r"\b[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,})*", stmt)
                    if m.strip().lower() not in ("the", "this", "that", "however", "meanwhile", "although")
                )
            )
            nums = _parse_nums(stmt)
            dates = [n[0] for n in nums if n[3]]
            non_year_nums = [n[0] for n in nums if not n[3]]
            topic = _detect_topic(stmt)

            if any(m in low for m in OPINION_MARKERS):
                ctype = "opinion"
            elif any(m in low for m in PREDICTION_MARKERS):
                ctype = "prediction"
            elif topic == "Finance & Trading":
                if any(int(d) < curr_year for d in dates if d.isdigit()):
                    ctype = "financial_historical"
                else:
                    ctype = "financial_live"
            elif dates and any(int(d) < curr_year - 2 for d in dates if d.isdigit()):
                ctype = "historical"
            else:
                ctype = "factual"

            stop = {"the", "a", "an", "is", "was", "are", "were", "at", "of", "in", "on", "for", "to", "by", "that", "this", "worth", "and", "or", "as", "with"}
            keyword_q = " ".join(w for w in re.findall(r"[A-Za-z0-9'-]+", stmt) if w.lower() not in stop)[:80]
            queries = [q for q in [keyword_q, stmt, " ".join(entities[:2]) if entities else ""] if q]
            out.append(
                ExtractedClaim(
                    claim_id=f"CLM-{idx:02d}-{uuid.uuid4().hex[:4].upper()}",
                    original_statement=stmt,
                    claim_type=ctype,  # type: ignore
                    domain_topic=topic,
                    entities=entities,
                    dates_mentioned=dates,
                    numbers_mentioned=non_year_nums,
                    search_queries=list(dict.fromkeys(queries))[:3],
                )
            )
        return out

    async def verify_claim(
        self,
        claim: ExtractedClaim,
        sources: List[SourceEvidence],
    ) -> Dict[str, Any]:
        if claim.claim_type == "opinion":
            return {
                "status": "OPINION",
                "confidence": 92.0,
                "explanation": "This statement expresses a subjective viewpoint or value judgment rather than an objectively verifiable fact.",
                "real_world_info": "No factual check applies to personal opinions or value preferences.",
                "ai_interpretation_note": "Classified as OPINION based on subjective phrasing.",
            }

        if claim.claim_type == "prediction":
            return {
                "status": "UNVERIFIED",
                "confidence": 75.0,
                "explanation": "This statement is a future prediction or speculation, which cannot be verified as factual today.",
                "real_world_info": "Future outcomes cannot be confirmed by existing historical or current evidence.",
                "ai_interpretation_note": "Distinguished speculative forecast from verifiable historical/current facts.",
            }

        if self.provider_name != "local" and sources:
            ev_block = "\n\n".join(
                f"[{i+1}] Title: {s.title}\nDomain: {s.domain} ({s.tier}, score {s.reliability_score})\nDate: {s.published_date}\nURL: {s.url}\nSnippet: {s.snippet}"
                for i, s in enumerate(sources)
            )
            sys_prompt = (
                "You are an impartial, rigorous fact-verification analyst. Compare the CLAIM strictly against the RETRIEVED EVIDENCE below. "
                "NEVER fabricate statistics, URLs, or facts not present in the evidence. "
                "Choose status from exactly: VERIFIED, MOSTLY TRUE, MISLEADING, FALSE, UNVERIFIED, OUTDATED, OPINION. "
                "Use OUTDATED if the statement was true in the past (e.g., an old officeholder or outdated record) but is no longer current. "
                "Use MISLEADING if a real fact/number is stripped of crucial context. "
                "Use UNVERIFIED if retrieved evidence is insufficient or contradictory sources remain unresolved. "
                "Return JSON: {\"status\": str, \"confidence\": number (0-100), \"explanation\": str, \"real_world_info\": str, \"ai_interpretation_note\": str}."
            )
            res = await self._call_json_llm(
                sys_prompt,
                f"CLAIM ({claim.claim_type}, {claim.domain_topic}): {claim.original_statement}\n\nRETRIEVED EVIDENCE:\n{ev_block}",
            )
            valid_statuses = {"VERIFIED", "MOSTLY TRUE", "MISLEADING", "FALSE", "UNVERIFIED", "OUTDATED", "OPINION"}
            if res and res.get("status") in valid_statuses:
                return res

        return self._local_verify_claim(claim, sources)

    def _local_verify_claim(
        self,
        claim: ExtractedClaim,
        sources: List[SourceEvidence],
    ) -> Dict[str, Any]:
        if not sources:
            return {
                "status": "UNVERIFIED",
                "confidence": 25.0,
                "explanation": "No independent credible sources returned sufficient evidence for this claim.",
                "real_world_info": "Unable to retrieve corroborating or contradicting records from live public databases.",
                "ai_interpretation_note": "Refused to force a TRUE or FALSE verdict without external evidence.",
            }

        combined = " ".join(f"{s.title} {s.snippet}" for s in sources)
        combined_low = combined.lower()
        claim_low = claim.original_statement.lower()

        # Check outdated officeholder / past-tense markers in evidence
        if "former" in combined_low and ("is the" in claim_low or "is currently" in claim_low):
            return {
                "status": "OUTDATED",
                "confidence": 81.0,
                "explanation": "Retrieved evidence indicates this role or status refers to a former office/position that is no longer current.",
                "real_world_info": sources[0].snippet,
                "ai_interpretation_note": "Detected mismatch between present-tense claim and former/historical record.",
            }

        # Numeric comparison against retrieved evidence (prefer non-year metrics and year-aligned clauses)
        claim_nums = _parse_nums(claim.original_statement)
        years_in_claim = [n[0] for n in claim_nums if n[3]]
        target_nums = [n for n in claim_nums if not n[3]] or claim_nums
        ev_text_for_nums = combined
        if years_in_claim:
            clauses = re.split(r"[.!?;,\n]+", combined)
            aligned = [c for c in clauses if any(y in c for y in years_in_claim)]
            if aligned:
                ev_text_for_nums = " . ".join(aligned)
        ev_nums = _parse_nums(ev_text_for_nums)
        if target_nums:
            cn_raw, cn_val, cn_unit, cn_year = target_nums[0]
            compatible = [
                en
                for en in ev_nums
                if (en[3] == cn_year)
                and (
                    (not cn_unit and not en[2])
                    or cn_unit == en[2]
                    or (
                        cn_unit in ("trillion", "billion", "million", "crore", "lakh")
                        and en[2] in ("trillion", "billion", "million", "crore", "lakh")
                    )
                )
            ]
            if compatible:
                closest = min(compatible, key=lambda x: abs(x[1] - cn_val))
                rel_diff = abs(cn_val - closest[1]) / max(1e-9, abs(closest[1]))
                if (cn_year and cn_val == closest[1]) or (not cn_year and rel_diff <= 0.22):
                    return {
                        "status": "VERIFIED",
                        "confidence": 91.0,
                        "explanation": f"Claimed figure ({cn_raw}) matches retrieved authoritative evidence ({closest[0]}).",
                        "real_world_info": sources[0].snippet,
                        "ai_interpretation_note": "Numeric figure corroborated directly by retrieved source snippet.",
                    }
                elif (cn_year and cn_val != closest[1]) or (not cn_year and rel_diff >= 0.35):
                    return {
                        "status": "FALSE",
                        "confidence": 93.0,
                        "explanation": f"Claimed value ({cn_raw}) contradicts retrieved evidence showing {closest[0]}.",
                        "real_world_info": sources[0].snippet,
                        "ai_interpretation_note": "Numeric/date discrepancy detected between submitted claim and external data.",
                    }

        # Capital / entity / term overlap check
        terms = [t for t in re.findall(r"[a-z0-9]{3,}", claim_low) if t not in ("the", "and", "worth", "for", "with")]
        matched = [t for t in terms if t in combined_low]
        coverage = len(matched) / max(1, len(terms))

        missing_entities = [e for e in claim.entities if e.lower() not in combined_low]
        if len(claim.entities) >= 2 and missing_entities and coverage >= 0.45:
            return {
                "status": "FALSE",
                "confidence": 84.0,
                "explanation": f"Retrieved sources cover the subject but contradict or do not support '{', '.join(missing_entities)}'.",
                "real_world_info": sources[0].snippet,
                "ai_interpretation_note": "Entity mismatch flagged against top retrieved reference.",
            }

        if coverage >= 0.72 and len(matched) >= 3:
            status: ClaimVerdictStatus = "VERIFIED" if sources[0].reliability_score >= 78 else "MOSTLY TRUE"
            return {
                "status": status,
                "confidence": round(min(92.0, 72.0 + coverage * 20.0), 1),
                "explanation": f"Retrieved evidence corroborates {len(matched)}/{len(terms)} key concepts in this claim.",
                "real_world_info": sources[0].snippet,
                "ai_interpretation_note": "Synthesized from highest-reliability external evidence retrieved.",
            }

        return {
            "status": "UNVERIFIED",
            "confidence": round(min(64.0, 35.0 + coverage * 28.0), 1),
            "explanation": "Retrieved sources did not provide enough direct evidence to confirm or refute this claim.",
            "real_world_info": sources[0].snippet,
            "ai_interpretation_note": "Marked UNVERIFIED per strict anti-fabrication policy.",
        }

    async def summarize(self, claims_summary_input: List[Dict[str, Any]]) -> str:
        if self.provider_name != "local":
            res = await self._call_json_llm(
                "Summarize the fact-check findings objectively in 2-3 sentences. Return JSON: {\"summary\": str}.",
                json.dumps(claims_summary_input),
            )
            if res and res.get("summary"):
                return str(res["summary"])

        total = len(claims_summary_input)
        verified = sum(1 for c in claims_summary_input if c["status"] in ("VERIFIED", "MOSTLY TRUE"))
        false_c = sum(1 for c in claims_summary_input if c["status"] == "FALSE")
        misleading = sum(1 for c in claims_summary_input if c["status"] in ("MISLEADING", "OUTDATED"))
        unverified = sum(1 for c in claims_summary_input if c["status"] == "UNVERIFIED")
        return (
            f"Analyzed {total} claim(s) against live external sources: {verified} verified/mostly true, "
            f"{false_c} false, {misleading} misleading/outdated, and {unverified} unverified."
        )
