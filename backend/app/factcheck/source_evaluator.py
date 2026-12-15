from datetime import datetime, timezone
import re
from typing import Dict, List, Tuple
from urllib.parse import urlparse

from .schemas import SourceEvidence, SourceTier

TIER1_DOMAINS = (
    "worldbank.org",
    "who.int",
    "imf.org",
    "un.org",
    "nasa.gov",
    "nih.gov",
    "cdc.gov",
    "sec.gov",
    "rbi.org.in",
    "pib.gov.in",
    "nature.com",
    "science.org",
    "thelancet.com",
    "nejm.org",
    "arxiv.org",
    "doi.org",
    "fifa.com",
    "uefa.com",
    "icc-cricket.com",
    "olympics.com",
)

TIER2_DOMAINS = (
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "nytimes.com",
    "thehindu.com",
    "indianexpress.com",
    "espn.com",
    "espncricinfo.com",
    "transfermarkt.com",
    "coingecko.com",
    "finance.yahoo.com",
    "restcountries.com",
    "crossref.org",
)

TIER3_DOMAINS = (
    "en.wikipedia.org",
    "en.wikinews.org",
    "wikidata.org",
    "britannica.com",
)

TIER4_SOCIAL_BLOG = (
    "x.com",
    "twitter.com",
    "reddit.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "youtube.com",
    "medium.com",
    "substack.com",
    "blogspot.com",
    "wordpress.com",
    "quora.com",
)


def extract_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def _evaluate_freshness(published_date: str) -> str:
    if not published_date or published_date == "Date unspecified":
        return "Publication date unspecified"
    m = re.search(r"(20\d{2}|19\d{2})", published_date)
    if not m:
        return f"Published {published_date}"
    yr = int(m.group(1))
    curr = datetime.now(timezone.utc).year
    if yr >= curr - 1:
        return f"Current / Recent ({published_date})"
    if yr >= curr - 3:
        return f"Moderately recent ({published_date})"
    return f"Historical / Older record ({published_date})"


def classify_source(
    *,
    url: str,
    title: str,
    publisher: str,
    provider: str,
    published_date: str,
    snippet: str,
) -> SourceEvidence:
    domain = extract_domain(url)
    tier: SourceTier = "Tier 3 — Reference / Encyclopedia"
    score = 72

    if (
        domain.endswith(".gov")
        or domain.endswith(".gov.in")
        or domain.endswith(".edu")
        or domain.endswith(".ac.uk")
        or any(domain == d or domain.endswith("." + d) for d in TIER1_DOMAINS)
    ):
        tier = "Tier 1 — Official / Peer-Reviewed"
        score = 94
    elif any(domain == d or domain.endswith("." + d) for d in TIER2_DOMAINS):
        tier = "Tier 2 — Reputable News / Statistical DB"
        score = 84
    elif any(domain == d or domain.endswith("." + d) for d in TIER3_DOMAINS):
        tier = "Tier 3 — Reference / Encyclopedia"
        score = 74
    elif any(domain == d or domain.endswith("." + d) for d in TIER4_SOCIAL_BLOG):
        tier = "Tier 4 — Social / Blog / Unverified"
        score = 32
    else:
        # Unknown open-web domain
        tier = "Tier 3 — Reference / Encyclopedia"
        score = 62

    return SourceEvidence(
        url=url,
        title=title,
        domain=domain or "unknown",
        publisher=publisher or domain or provider,
        provider=provider,
        tier=tier,
        reliability_score=score,
        published_date=published_date or "Date unspecified",
        freshness_note=_evaluate_freshness(published_date),
        snippet=snippet[:650],
    )


def rank_and_filter_sources(
    candidates: List[Dict],
    claim_terms: List[str],
    max_results: int = 6,
) -> Tuple[List[SourceEvidence], int]:
    """
    Evaluate all retrieved search hits, penalize/demote Tier 4 social/blogs,
    deduplicate by URL, and return ranked evidence plus count of independent authoritative domains.
    """
    seen_urls = set()
    evaluated: List[Tuple[float, SourceEvidence]] = []

    for c in candidates:
        url = str(c.get("url", "")).strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        ev = classify_source(
            url=url,
            title=str(c.get("title", "Untitled Source")),
            publisher=str(c.get("publisher", "")),
            provider=str(c.get("provider", "Web Search")),
            published_date=str(c.get("published_date", "Date unspecified")),
            snippet=str(c.get("snippet", "")),
        )
        text_low = f"{ev.title} {ev.snippet}".lower()
        term_hits = sum(1 for t in claim_terms if t in text_low)
        relevance = term_hits / max(1, len(claim_terms))
        # Prioritize Tier 1/2/3 over Tier 4 social media
        rank_score = ev.reliability_score * 0.65 + (relevance * 100.0) * 0.35
        if ev.tier.startswith("Tier 4"):
            rank_score -= 40.0
        evaluated.append((rank_score, ev))

    evaluated.sort(key=lambda x: x[0], reverse=True)
    # Prefer authoritative sources; only include Tier 4 if nothing authoritative exists
    authoritative = [ev for _, ev in evaluated if not ev.tier.startswith("Tier 4")]
    final_list = (authoritative if authoritative else [ev for _, ev in evaluated])[:max_results]
    independent_domains = len({ev.domain for ev in final_list if ev.reliability_score >= 68})
    return final_list, independent_domains
