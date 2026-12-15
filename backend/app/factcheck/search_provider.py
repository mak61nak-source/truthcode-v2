import asyncio
import html
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse
import xml.etree.ElementTree as ET

import httpx

COUNTRY_CODES: Dict[str, Tuple[str, str, str]] = {
    "india": ("India", "IND", "New Delhi"),
    "indian": ("India", "IND", "New Delhi"),
    "united states": ("United States", "USA", "Washington, D.C."),
    "usa": ("United States", "USA", "Washington, D.C."),
    "american": ("United States", "USA", "Washington, D.C."),
    "china": ("China", "CHN", "Beijing"),
    "chinese": ("China", "CHN", "Beijing"),
    "united kingdom": ("United Kingdom", "GBR", "London"),
    "uk": ("United Kingdom", "GBR", "London"),
    "british": ("United Kingdom", "GBR", "London"),
    "australia": ("Australia", "AUS", "Canberra"),
    "australian": ("Australia", "AUS", "Canberra"),
    "japan": ("Japan", "JPN", "Tokyo"),
    "japanese": ("Japan", "JPN", "Tokyo"),
    "germany": ("Germany", "DEU", "Berlin"),
    "france": ("France", "FRA", "Paris"),
    "brazil": ("Brazil", "BRA", "Brasília"),
    "russia": ("Russia", "RUS", "Moscow"),
    "canada": ("Canada", "CAN", "Ottawa"),
    "pakistan": ("Pakistan", "PAK", "Islamabad"),
}

WB_INDICATORS: List[Tuple[Tuple[str, ...], str, str]] = [
    (("gdp per capita", "per capita gdp"), "NY.GDP.PCAP.CD", "GDP per capita (current US$)"),
    (("gdp", "gross domestic product"), "NY.GDP.MKTP.CD", "GDP (current US$)"),
    (("population", "inhabitants"), "SP.POP.TOTL", "Total Population"),
    (("inflation", "consumer price"), "FP.CPI.TOTL.ZG", "Inflation (annual %)"),
    (("unemployment",), "SL.UEM.TOTL.ZS", "Unemployment (% of labor force)"),
]

CRYPTO_IDS = {
    "bitcoin": "bitcoin",
    "btc": "bitcoin",
    "ethereum": "ethereum",
    "eth": "ethereum",
    "solana": "solana",
    "sol": "solana",
    "dogecoin": "dogecoin",
    "doge": "dogecoin",
}


class LiveSearchAggregator:
    """
    Provider-independent live web & structured database search aggregator.
    Uses configured commercial search APIs (Tavily, Serper, Brave) when env keys are set,
    plus zero-key authoritative APIs (World Bank, REST Countries, CoinGecko, Crossref, Wikipedia, Wikinews).
    """

    def __init__(self, timeout_sec: float = 4.0) -> None:
        self.timeout_sec = timeout_sec

    def active_providers(self) -> List[str]:
        providers: List[str] = []
        if os.getenv("TAVILY_API_KEY"):
            providers.append("Tavily Web Search")
        if os.getenv("SERPER_API_KEY"):
            providers.append("Serper Google Search")
        if os.getenv("BRAVE_API_KEY"):
            providers.append("Brave Search API")
        providers.extend(
            [
                "Wikipedia Live",
                "Wikinews Live",
                "World Bank Open Data",
                "REST Countries API",
                "Crossref Peer-Reviewed",
                "CoinGecko Market Data",
            ]
        )
        return providers

    async def search(
        self,
        queries: List[str],
        claim_text: str,
        domain_topic: str = "General",
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        results: List[Dict[str, Any]] = []
        used_providers: List[str] = []

        headers = {"User-Agent": "TruthCode/2.0 (Universal AI Fact Verification)"}
        async with httpx.AsyncClient(timeout=self.timeout_sec, headers=headers, follow_redirects=True) as client:
            primary_q = queries[0] if queries else claim_text

            tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
            serper_key = os.getenv("SERPER_API_KEY", "").strip()
            brave_key = os.getenv("BRAVE_API_KEY", "").strip()

            async def _run_named(name: str, coro):
                try:
                    return name, await coro
                except Exception:
                    return name, []

            tasks = [
                _run_named("World Bank / REST Countries", self._search_world_bank_and_countries(client, claim_text)),
                _run_named("Wikipedia Live", self._search_mediawiki(client, "https://en.wikipedia.org", "Wikipedia Live", queries[:2], deep_query=claim_text)),
                _run_named("Wikinews Live", self._search_mediawiki(client, "https://en.wikinews.org", "Wikinews Live", [primary_q])),
            ]

            if tavily_key:
                tasks.append(_run_named("Tavily Web Search", self._search_tavily(client, tavily_key, primary_q)))
            if serper_key:
                tasks.append(_run_named("Serper Google Search", self._search_serper(client, serper_key, primary_q)))
            if brave_key:
                tasks.append(_run_named("Brave Search API", self._search_brave(client, brave_key, primary_q)))
            if not (tavily_key or serper_key or brave_key):
                tasks.append(_run_named("Live Web Search (Bing)", self._search_bing_rss(client, primary_q, news=False)))
                tasks.append(_run_named("Live News Search (Bing News)", self._search_bing_rss(client, primary_q, news=True)))
                tasks.append(_run_named("Google News RSS", self._search_google_news_rss(client, primary_q)))
                tasks.append(_run_named("Live Web Search (DuckDuckGo)", self._search_duckduckgo(client, primary_q)))

            if domain_topic.lower().startswith("finance") or any(k in claim_text.lower() for k in CRYPTO_IDS):
                tasks.append(_run_named("CoinGecko Market Data", self._search_coingecko(client, claim_text)))

            if domain_topic.lower().startswith("science") or any(
                k in claim_text.lower() for k in ("study", "research", "paper", "discovery", "vaccine", "climate")
            ):
                tasks.append(_run_named("Crossref Peer-Reviewed", self._search_crossref(client, primary_q)))

            completed = await asyncio.gather(*tasks)
            for pname, hits in completed:
                if hits:
                    results.extend(hits)
                    used_providers.append(pname)

        return results, list(dict.fromkeys(used_providers))

    async def _search_tavily(
        self, client: httpx.AsyncClient, api_key: str, query: str
    ) -> List[Dict[str, Any]]:
        try:
            r = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": 5,
                },
            )
            if r.status_code != 200:
                return []
            data = r.json()
            return [
                {
                    "url": item.get("url", ""),
                    "title": item.get("title", ""),
                    "publisher": "",
                    "provider": "Tavily Web Search",
                    "published_date": item.get("published_date") or "Recent web result",
                    "snippet": item.get("content", ""),
                }
                for item in data.get("results", [])
            ]
        except Exception:
            return []

    async def _search_serper(
        self, client: httpx.AsyncClient, api_key: str, query: str
    ) -> List[Dict[str, Any]]:
        try:
            r = await client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": api_key},
                json={"q": query, "num": 5},
            )
            if r.status_code != 200:
                return []
            data = r.json()
            return [
                {
                    "url": item.get("link", ""),
                    "title": item.get("title", ""),
                    "publisher": "",
                    "provider": "Serper Google Search",
                    "published_date": item.get("date") or "Recent web result",
                    "snippet": item.get("snippet", ""),
                }
                for item in data.get("organic", [])
            ]
        except Exception:
            return []

    async def _search_brave(
        self, client: httpx.AsyncClient, api_key: str, query: str
    ) -> List[Dict[str, Any]]:
        try:
            r = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
                params={"q": query, "count": 5},
            )
            if r.status_code != 200:
                return []
            data = r.json()
            return [
                {
                    "url": item.get("url", ""),
                    "title": item.get("title", ""),
                    "publisher": "",
                    "provider": "Brave Search API",
                    "published_date": item.get("page_age") or "Recent web result",
                    "snippet": item.get("description", ""),
                }
                for item in data.get("web", {}).get("results", [])
            ]
        except Exception:
            return []

    async def _search_world_bank_and_countries(
        self, client: httpx.AsyncClient, claim: str
    ) -> List[Dict[str, Any]]:
        low = claim.lower()
        out: List[Dict[str, Any]] = []
        matched_country: Optional[Tuple[str, str, str]] = None
        for key, info in COUNTRY_CODES.items():
            if re.search(rf"\b{re.escape(key)}\b", low):
                matched_country = info
                break
        if matched_country is None:
            return out

        cname, iso3, capital = matched_country
        if "capital" in low:
            out.append(
                {
                    "url": f"https://restcountries.com/v3.1/alpha/{iso3}",
                    "title": f"{cname} — Official Country Profile",
                    "publisher": "REST Countries",
                    "provider": "REST Countries API",
                    "published_date": "Current registry",
                    "snippet": f"The official capital of {cname} is {capital}.",
                }
            )

        for kws, code, label in WB_INDICATORS:
            if any(k in low for k in kws):
                try:
                    r = await client.get(
                        f"https://api.worldbank.org/v2/country/{iso3}/indicator/{code}",
                        params={"format": "json", "per_page": 6},
                    )
                    if r.status_code == 200:
                        js = r.json()
                        rows = js[1] if isinstance(js, list) and len(js) > 1 and isinstance(js[1], list) else []
                        for row in rows:
                            if row.get("value") is not None:
                                val = float(row["value"])
                                dt = str(row.get("date", ""))
                                fmt = (
                                    f"${val/1e12:.2f} trillion USD"
                                    if val >= 1e12 and "US$" in label
                                    else f"{val/1e9:.2f} billion"
                                    if val >= 1e9
                                    else f"{val:,.2f}"
                                )
                                out.append(
                                    {
                                        "url": f"https://data.worldbank.org/indicator/{code}?locations={iso3}",
                                        "title": f"{cname} — {label} ({dt})",
                                        "publisher": "The World Bank",
                                        "provider": "World Bank Open Data",
                                        "published_date": dt,
                                        "snippet": f"Official World Bank indicator for {cname} ({dt}): {label} = {fmt}.",
                                    }
                                )
                                break
                except Exception:
                    pass
        return out

    async def _search_coingecko(
        self, client: httpx.AsyncClient, claim: str
    ) -> List[Dict[str, Any]]:
        low = claim.lower()
        ids = list({cid for k, cid in CRYPTO_IDS.items() if re.search(rf"\b{k}\b", low)})
        if not ids:
            return []
        try:
            r = await client.get(
                "https://api.coingecko.com/api/v3/simple/price",
                params={"ids": ",".join(ids), "vs_currencies": "usd", "include_last_updated_at": "true"},
            )
            if r.status_code != 200:
                return []
            data = r.json()
            out = []
            for cid, info in data.items():
                if "usd" in info:
                    out.append(
                        {
                            "url": f"https://www.coingecko.com/en/coins/{cid}",
                            "title": f"{cid.title()} Live Spot Price (CoinGecko)",
                            "publisher": "CoinGecko",
                            "provider": "CoinGecko Market Data",
                            "published_date": "Live spot feed",
                            "snippet": f"Current spot market price of {cid.title()} is ${info['usd']:,.2f} USD. Historical closing values differ from real-time spot feeds.",
                        }
                    )
            return out
        except Exception:
            return []

    async def _search_crossref(
        self, client: httpx.AsyncClient, query: str
    ) -> List[Dict[str, Any]]:
        try:
            r = await client.get(
                "https://api.crossref.org/works",
                params={"query": query, "rows": 2},
            )
            if r.status_code != 200:
                return []
            items = r.json().get("message", {}).get("items", [])
            out = []
            for it in items:
                title = (it.get("title") or ["Peer-reviewed paper"])[0]
                doi = it.get("DOI", "")
                issued = it.get("issued", {}).get("date-parts", [[""]])[0]
                year = str(issued[0]) if issued else "Date unspecified"
                abstract = re.sub(r"<[^>]+>", "", it.get("abstract", ""))[:400]
                out.append(
                    {
                        "url": f"https://doi.org/{doi}" if doi else it.get("URL", ""),
                        "title": title,
                        "publisher": (it.get("container-title") or ["Academic Journal"])[0],
                        "provider": "Crossref Peer-Reviewed",
                        "published_date": year,
                        "snippet": abstract or f"Peer-reviewed DOI publication ({year}): {title}",
                    }
                )
            return out
        except Exception:
            return []

    async def _search_mediawiki(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        provider_name: str,
        queries: List[str],
        deep_query: str = "",
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()
        deep_terms = [
            t
            for t in re.findall(r"[a-z0-9]{3,}", (deep_query or " ".join(queries)).lower())
            if t not in ("the", "and", "for", "with", "that", "this", "calendar", "year")
        ]

        for q in queries:
            if not q.strip():
                continue
            try:
                sr = await client.get(
                    f"{base_url}/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": q,
                        "srlimit": 3,
                        "format": "json",
                    },
                )
                if sr.status_code != 200:
                    continue
                hits = sr.json().get("query", {}).get("search", [])
                titles = [h["title"] for h in hits if h["title"] not in seen]
                snippet_by_title = {
                    h["title"]: html.unescape(re.sub(r"<[^>]+>", "", str(h.get("snippet", "")))).strip()
                    for h in hits
                    if h.get("title")
                }
                if not titles:
                    continue
                seen.update(titles)

                er = await client.get(
                    f"{base_url}/w/api.php",
                    params={
                        "action": "query",
                        "prop": "extracts|revisions",
                        "exintro": 1,
                        "exlimit": "max",
                        "explaintext": 1,
                        "rvprop": "timestamp",
                        "titles": "|".join(titles),
                        "format": "json",
                    },
                )
                if er.status_code != 200:
                    continue
                pages = er.json().get("query", {}).get("pages", {})

                # Fetch deep section paragraphs on the top matched Wikipedia page
                deep_extract = ""
                if deep_query and titles:
                    try:
                        dr = await client.get(
                            f"{base_url}/w/api.php",
                            params={
                                "action": "query",
                                "prop": "extracts",
                                "explaintext": 1,
                                "titles": titles[0],
                                "format": "json",
                            },
                        )
                        if dr.status_code == 200:
                            dpages = dr.json().get("query", {}).get("pages", {})
                            dpage = next(iter(dpages.values()), {})
                            full_txt = str(dpage.get("extract") or "")
                            if full_txt and deep_terms:
                                paras = [p.strip() for p in re.split(r"\n+", full_txt) if len(p.strip()) >= 40]
                                scored = []
                                for p in paras:
                                    plow = p.lower()
                                    score = sum(2 if re.match(r"^\d{4}$", t) else 1 for t in deep_terms if t in plow)
                                    if score > 0:
                                        scored.append((score, p))
                                scored.sort(key=lambda x: x[0], reverse=True)
                                if scored:
                                    deep_extract = " | ".join(p for _, p in scored[:2])[:500]
                    except Exception:
                        pass

                for idx_t, t in enumerate(titles):
                    page = next((p for p in pages.values() if p.get("title") == t), None)
                    if not page or not page.get("extract"):
                        continue
                    ts = ""
                    revs = page.get("revisions") or []
                    if revs:
                        ts = str(revs[0].get("timestamp", ""))[:10]
                    sec_match = snippet_by_title.get(t, "")
                    intro = str(page["extract"]).strip()
                    parts = []
                    if idx_t == 0 and deep_extract:
                        parts.append(deep_extract)
                    if sec_match and sec_match.lower() not in intro.lower():
                        parts.append(sec_match)
                    parts.append(intro)
                    combined_snip = " — ".join(parts)
                    out.append(
                        {
                            "url": f"{base_url}/wiki/{t.replace(' ', '_')}",
                            "title": t,
                            "publisher": provider_name,
                            "provider": provider_name,
                            "published_date": ts or "Recent revision",
                            "snippet": combined_snip[:750],
                        }
                    )
            except Exception:
                continue
        return out

    async def _search_bing_rss(
        self, client: httpx.AsyncClient, query: str, *, news: bool = False
    ) -> List[Dict[str, Any]]:
        if not query.strip():
            return []
        try:
            endpoint = "https://www.bing.com/news/search" if news else "https://www.bing.com/search"
            r = await client.get(endpoint, params={"q": query, "format": "rss"})
            if r.status_code != 200 or not r.text:
                return []
            root = ET.fromstring(r.text)
            out: List[Dict[str, Any]] = []
            for item in root.findall(".//item")[:5]:
                title = html.unescape(item.findtext("title") or "").strip()
                raw_link = (item.findtext("link") or "").strip()
                desc = html.unescape(re.sub(r"<[^>]+>", "", item.findtext("description") or "")).strip()
                pub_date = (item.findtext("pubDate") or "Live web index").strip()

                href = raw_link
                if "apiclick.aspx" in raw_link or "url=" in raw_link:
                    qs = parse_qs(urlparse(raw_link).query)
                    if qs.get("url"):
                        href = unquote(qs["url"][0])
                if not href.startswith("http") or not title:
                    continue
                dom = urlparse(href).netloc
                out.append(
                    {
                        "url": href,
                        "title": title,
                        "publisher": dom,
                        "provider": "Live News Search (Bing News)" if news else "Live Web Search (Bing)",
                        "published_date": pub_date[:25],
                        "snippet": desc[:600] or title,
                    }
                )
            return out
        except Exception:
            return []

    async def _search_google_news_rss(
        self, client: httpx.AsyncClient, query: str
    ) -> List[Dict[str, Any]]:
        if not query.strip():
            return []
        try:
            r = await client.get(
                "https://news.google.com/rss/search",
                params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            )
            if r.status_code != 200 or not r.text:
                return []
            root = ET.fromstring(r.text)
            out: List[Dict[str, Any]] = []
            for item in root.findall(".//item")[:4]:
                title = html.unescape(item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "Live news").strip()
                src_el = item.find("source")
                pub_name = (src_el.text or "").strip() if src_el is not None else "Google News"
                if not link.startswith("http") or not title:
                    continue
                out.append(
                    {
                        "url": link,
                        "title": title,
                        "publisher": pub_name or "Google News",
                        "provider": "Google News RSS",
                        "published_date": pub_date[:25],
                        "snippet": f"{title} ({pub_name}, {pub_date[:16]}).",
                    }
                )
            return out
        except Exception:
            return []

    async def _search_duckduckgo(
        self, client: httpx.AsyncClient, query: str
    ) -> List[Dict[str, Any]]:
        if not query.strip():
            return []
        try:
            r = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
                headers={"Referer": "https://html.duckduckgo.com/"},
            )
            if r.status_code != 200 or not r.text:
                return []
            links = re.findall(
                r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                r.text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            snippets = re.findall(
                r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
                r.text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            out: List[Dict[str, Any]] = []
            for idx, (raw_href, raw_title) in enumerate(links[:5]):
                href = html.unescape(raw_href)
                if "uddg=" in href:
                    qs = parse_qs(urlparse(href).query)
                    if qs.get("uddg"):
                        href = unquote(qs["uddg"][0])
                elif href.startswith("//"):
                    href = "https:" + href
                if not href.startswith("http"):
                    continue
                title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
                snip_tuple = snippets[idx] if idx < len(snippets) else ("", "")
                raw_snip = snip_tuple[0] or snip_tuple[1]
                snip = html.unescape(re.sub(r"<[^>]+>", "", raw_snip)).strip()
                if title and snip:
                    out.append(
                        {
                            "url": href,
                            "title": title,
                            "publisher": urlparse(href).netloc,
                            "provider": "Live Web Search (DuckDuckGo)",
                            "published_date": "Live web index",
                            "snippet": snip[:600],
                        }
                    )
            return out
        except Exception:
            return []
