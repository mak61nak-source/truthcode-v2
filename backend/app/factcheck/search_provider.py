import html
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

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

    def __init__(self, timeout_sec: float = 8.0) -> None:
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

            # 1. Commercial Web Search APIs (if configured in environment)
            tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
            if tavily_key:
                hits = await self._search_tavily(client, tavily_key, primary_q)
                if hits:
                    results.extend(hits)
                    used_providers.append("Tavily Web Search")

            serper_key = os.getenv("SERPER_API_KEY", "").strip()
            if serper_key:
                hits = await self._search_serper(client, serper_key, primary_q)
                if hits:
                    results.extend(hits)
                    used_providers.append("Serper Google Search")

            brave_key = os.getenv("BRAVE_API_KEY", "").strip()
            if brave_key:
                hits = await self._search_brave(client, brave_key, primary_q)
                if hits:
                    results.extend(hits)
                    used_providers.append("Brave Search API")

            # Zero-key live open-web search fallback when no commercial search key is set
            if not (tavily_key or serper_key or brave_key):
                ddg_hits = await self._search_duckduckgo(client, primary_q)
                if dgg_ok := bool(ddg_hits):
                    results.extend(ddg_hits)
                    used_providers.append("Live Web Search (DuckDuckGo)")
                elif len(queries) > 1:
                    ddg_alt = await self._search_duckduckgo(client, queries[1])
                    if ddg_alt:
                        results.extend(ddg_alt)
                        used_providers.append("Live Web Search (DuckDuckGo)")

            # 2. Authoritative Structured APIs (always available without API keys)
            wb_hits = await self._search_world_bank_and_countries(client, claim_text)
            if wb_hits:
                results.extend(wb_hits)
                used_providers.append("World Bank / REST Countries")

            if domain_topic.lower().startswith("finance") or any(
                k in claim_text.lower() for k in CRYPTO_IDS
            ):
                cg_hits = await self._search_coingecko(client, claim_text)
                if cg_hits:
                    results.extend(cg_hits)
                    used_providers.append("CoinGecko Market Data")

            if domain_topic.lower().startswith("science") or any(
                k in claim_text.lower() for k in ("study", "research", "paper", "discovery", "vaccine", "climate")
            ):
                cr_hits = await self._search_crossref(client, primary_q)
                if cr_hits:
                    results.extend(cr_hits)
                    used_providers.append("Crossref Peer-Reviewed")

            # 3. Wikipedia & Wikinews Live
            wiki_hits = await self._search_mediawiki(
                client, "https://en.wikipedia.org", "Wikipedia Live", queries[:2]
            )
            if wiki_hits:
                results.extend(wiki_hits)
                used_providers.append("Wikipedia Live")

            news_hits = await self._search_mediawiki(
                client, "https://en.wikinews.org", "Wikinews Live", [primary_q]
            )
            if news_hits:
                results.extend(news_hits)
                used_providers.append("Wikinews Live")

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
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()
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
                for t in titles:
                    page = next((p for p in pages.values() if p.get("title") == t), None)
                    if not page or not page.get("extract"):
                        continue
                    ts = ""
                    revs = page.get("revisions") or []
                    if revs:
                        ts = str(revs[0].get("timestamp", ""))[:10]
                    sec_match = snippet_by_title.get(t, "")
                    intro = str(page["extract"]).strip()
                    combined_snip = f"{sec_match} — {intro}" if sec_match and sec_match.lower() not in intro.lower() else intro
                    out.append(
                        {
                            "url": f"{base_url}/wiki/{t.replace(' ', '_')}",
                            "title": t,
                            "publisher": provider_name,
                            "provider": provider_name,
                            "published_date": ts or "Recent revision",
                            "snippet": combined_snip[:650],
                        }
                    )
            except Exception:
                continue
        return out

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
