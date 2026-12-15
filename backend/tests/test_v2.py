import io
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_model_info(client: TestClient):
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["version"] == "2.0.0"

    mi = client.get("/api/v1/model-info")
    assert mi.status_code == 200
    assert mi.json()["classes"] == ["Authentic", "Morphed / Tampered", "AI-Generated"]


def test_three_sample_classifications_and_pdf(client: TestClient):
    # Authentic sample
    r_auth = client.post("/api/v1/samples/authentic/analyze")
    assert r_auth.status_code == 200, r_auth.text
    a1 = r_auth.json()["analysis"]
    assert a1["verdict"] == "Authentic"
    assert a1["ela_image_b64"].startswith("data:image/png;base64,")

    # Morphed / Spliced sample
    r_morph = client.post("/api/v1/samples/morphed/analyze")
    assert r_morph.status_code == 200, r_morph.text
    a2 = r_morph.json()["analysis"]
    assert a2["verdict"] == "Morphed / Tampered"
    assert len(a2["bounding_boxes"]) >= 1

    # AI-Generated sample
    r_ai = client.post("/api/v1/samples/ai_generated/analyze")
    assert r_ai.status_code == 200, r_ai.text
    a3 = r_ai.json()["analysis"]
    assert a3["verdict"] == "AI-Generated"

    # PDF export & history
    pdf = client.get(f"/api/v1/analyses/{a2['analysis_id']}/pdf")
    assert pdf.status_code == 200
    assert pdf.content.startswith(b"%PDF-")

    hist = client.get("/api/v1/analyses")
    assert hist.status_code == 200
    assert len(hist.json()["items"]) >= 3


def test_single_image_upload_endpoint(client: TestClient):
    img = Image.new("RGB", (320, 220), "#F2EDE4")
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 300, 200], outline="#0B0B0C", width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/v1/analyze",
        files={"file": ("test_upload.png", buf, "image/png")},
    )
    assert res.status_code == 200, res.text
    data = res.json()["analysis"]
    assert data["filename"] == "test_upload.png"
    assert data["verdict"] in ("Authentic", "Morphed / Tampered", "AI-Generated")
    assert abs(sum(data["probabilities"].values()) - 100.0) <= 0.5



def test_source_reliability_demotes_social_and_prioritizes_tier1():
    from app.factcheck.source_evaluator import rank_and_filter_sources

    candidates = [
        {
            "url": "https://x.com/randomuser/status/12345",
            "title": "Viral tweet about India GDP",
            "publisher": "X / Twitter",
            "provider": "Web Search",
            "published_date": "2026-01-01",
            "snippet": "India GDP reached 100 trillion dollars today.",
        },
        {
            "url": "https://data.worldbank.org/indicator/NY.GDP.MKTP.CD?locations=IN",
            "title": "India GDP (current US$) — World Bank Open Data",
            "publisher": "World Bank",
            "provider": "World Bank Open Data",
            "published_date": "2024",
            "snippet": "Official World Bank series shows India GDP (2024): $3.91 trillion USD.",
        },
        {
            "url": "https://www.reuters.com/world/india/economy-2025/",
            "title": "India economic output nears $4 trillion mark",
            "publisher": "Reuters",
            "provider": "Web Search",
            "published_date": "2025-03-01",
            "snippet": "India economy stands around $3.91 trillion USD according to World Bank figures.",
        },
    ]

    ranked, independent_domains = rank_and_filter_sources(candidates, ["india", "gdp", "trillion"])
    assert len(ranked) == 2
    assert all(not s.tier.startswith("Tier 4") for s in ranked)
    assert ranked[0].domain == "data.worldbank.org"
    assert ranked[0].tier == "Tier 1 — Official / Peer-Reviewed"
    assert independent_domains == 2


def test_universal_factcheck_engine_cross_domain_offline(monkeypatch):
    import asyncio
    from app.factcheck.engine import UniversalFactCheckEngine
    from app.factcheck.llm_provider import LLMProvider
    from app.factcheck.search_provider import LiveSearchAggregator

    monkeypatch.setenv("LLM_PROVIDER", "local")

    class FakeSearchAggregator(LiveSearchAggregator):
        async def search(self, queries, claim_text, domain_topic="General"):
            low = claim_text.lower()
            if "ronaldo" in low and "60 goals" in low:
                return (
                    [
                        {
                            "url": "https://www.espn.com/soccer/story/ronaldo-2024-stats",
                            "title": "Cristiano Ronaldo 2024 calendar year goal tally",
                            "publisher": "ESPN",
                            "provider": "Live Sports Stats",
                            "published_date": "2024-12-31",
                            "snippet": "Cristiano Ronaldo scored 43 goals across club and international appearances in the 2024 calendar year, compared to 54 goals in 2023.",
                        },
                        {
                            "url": "https://www.transfermarkt.com/cristiano-ronaldo/leistungsdaten",
                            "title": "Cristiano Ronaldo Stats 2024",
                            "publisher": "Transfermarkt",
                            "provider": "Statistical DB",
                            "published_date": "2025-01-02",
                            "snippet": "Official match log records 43 goals for Cristiano Ronaldo in 2024.",
                        },
                    ],
                    ["Live Sports Stats", "Statistical DB"],
                )
            if "gdp" in low and "india" in low:
                return (
                    [
                        {
                            "url": "https://data.worldbank.org/indicator/NY.GDP.MKTP.CD?locations=IN",
                            "title": "World Bank — India GDP",
                            "publisher": "World Bank Open Data",
                            "provider": "World Bank Open Data",
                            "published_date": "2024",
                            "snippet": "Official World Bank series shows India GDP (current US$) for 2024: $3.91 trillion USD.",
                        }
                    ],
                    ["World Bank Open Data"],
                )
            if "former" in low or "barack obama" in low:
                return (
                    [
                        {
                            "url": "https://en.wikipedia.org/wiki/Barack_Obama",
                            "title": "Barack Obama",
                            "publisher": "Wikipedia",
                            "provider": "Wikipedia Live",
                            "published_date": "2026-01-10",
                            "snippet": "Barack Hussein Obama II is an American politician who served as the former 44th president of the United States from 2009 to 2017.",
                        }
                    ],
                    ["Wikipedia Live"],
                )
            return ([], [])

    engine = UniversalFactCheckEngine(llm=LLMProvider(), search=FakeSearchAggregator())

    # 1. Sports False + Multi-Source Cross-Reference
    sports_report = asyncio.run(
        engine.verify_text("Cristiano Ronaldo scored 60 goals in the 2024 calendar year.")
    )
    assert sports_report.total_claims == 1
    assert sports_report.claims[0].domain_topic == "Sports"
    assert sports_report.claims[0].status == "FALSE"
    assert "43 goals" in sports_report.claims[0].explanation
    assert "Cross-referenced across 2 independent authoritative domains" in sports_report.claims[0].explanation

    # 2. Finance & Trading False + Market Data Notice
    finance_report = asyncio.run(engine.verify_text("Indian GDP is worth 100 trillion dollars."))
    assert finance_report.claims[0].domain_topic == "Finance & Trading"
    assert finance_report.claims[0].status == "FALSE"
    assert finance_report.claims[0].market_data_notice is not None

    # 3. Opinion separation (never forced to TRUE/FALSE)
    opinion_report = asyncio.run(
        engine.verify_text("Test cricket is arguably the best ever format of the sport.")
    )
    assert opinion_report.claims[0].status == "OPINION"
    assert opinion_report.counts.opinion == 1

    # 4. Outdated officeholder check
    outdated_report = asyncio.run(
        engine.verify_text("Barack Obama is the president of the United States.")
    )
    assert outdated_report.claims[0].status == "OUTDATED"

    # 5. Unverified when no authoritative evidence is returned
    unverified_report = asyncio.run(
        engine.verify_text("Zorblaxium isotope 991 powers subterranean trains in Atlantis.")
    )
    assert unverified_report.claims[0].status == "UNVERIFIED"
    assert unverified_report.counts.unverified == 1


def test_factcheck_api_endpoints(client, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    from app import main as app_main

    # Providers endpoint
    prov_res = client.get("/api/v1/factcheck/providers")
    assert prov_res.status_code == 200
    prov_json = prov_res.json()
    assert "llm_provider" in prov_json
    assert isinstance(prov_json["search_providers"], list)

    # Mock search inside app_main.factcheck_engine so FastAPI endpoint stays 100% offline in test
    async def mock_search(queries, claim_text, domain_topic="General"):
        if "boils" in claim_text.lower():
            return (
                [
                    {
                        "url": "https://en.wikipedia.org/wiki/Boiling_point",
                        "title": "Boiling point",
                        "publisher": "Wikipedia",
                        "provider": "Wikipedia Live",
                        "published_date": "2026-01-01",
                        "snippet": "At standard atmospheric pressure, pure water boils at 100 degrees Celsius (212 degrees Fahrenheit).",
                    }
                ],
                ["Wikipedia Live"],
            )
        return ([], [])

    monkeypatch.setattr(app_main.fact_engine.search, "search", mock_search)

    post_res = client.post(
        "/api/v1/factcheck",
        json={
            "text": "Water boils at 100 degrees Celsius at standard atmospheric pressure. In my opinion, physics is fascinating."
        },
    )
    assert post_res.status_code == 200
    report = post_res.json()["report"]
    assert report["total_claims"] == 2
    assert report["counts"]["verified"] == 1
    assert report["counts"]["opinion"] == 1
    assert report["checked_at"]

    # Retrieve persisted report from SQLite archive endpoint
    get_res = client.get(f"/api/v1/factchecks/{report['report_id']}")
    assert get_res.status_code == 200
    assert get_res.json()["report"]["report_id"] == report["report_id"]



def test_gemini_service_grounded_multi_domain_and_json_validation(monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace
    from app.factcheck.gemini_service import GeminiFactService

    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-gemini-key")

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            payload = {
                "claims": [
                    {
                        "original_statement": "Cristiano Ronaldo scored 60 goals in the 2024 calendar year.",
                        "claim_type": "historical",
                        "domain_topic": "Sports",
                        "status": "FALSE",
                        "confidence": 95.0,
                        "explanation": "Match statistics show Cristiano Ronaldo scored 43 goals in 2024 across Al-Nassr and Portugal, not 60.",
                        "real_world_info": "Official 2024 match logs credit Cristiano Ronaldo with 43 total goals.",
                        "supporting_evidence": ["43 goals in 2024 across club and country"],
                        "market_data_notice": None,
                    },
                    {
                        "original_statement": "Taylor Swift won Album of the Year at the 66th Grammy Awards in 2024.",
                        "claim_type": "historical",
                        "domain_topic": "Celebrities & Entertainment",
                        "status": "VERIFIED",
                        "confidence": 98.0,
                        "explanation": "Taylor Swift won Album of the Year for Midnights at the February 2024 Grammy ceremony.",
                        "real_world_info": "Recording Academy records confirm Midnights won Album of the Year at the 66th Annual Grammy Awards.",
                        "supporting_evidence": ["Midnights won Album of the Year (2024)"],
                        "market_data_notice": None,
                    },
                    {
                        "original_statement": "Bitcoin traded above $100,000 in December 2024.",
                        "claim_type": "financial_historical",
                        "domain_topic": "Finance & Crypto",
                        "status": "VERIFIED",
                        "confidence": 96.0,
                        "explanation": "Market records confirm Bitcoin crossed $100,000 for the first time in early December 2024.",
                        "real_world_info": "Historical exchange data shows BTC surpassed $100,000 on December 5, 2024.",
                        "supporting_evidence": ["BTC crossed $100,000 in December 2024"],
                        "market_data_notice": None,
                    },
                    {
                        "original_statement": "Football is objectively the most entertaining sport on Earth.",
                        "claim_type": "opinion",
                        "domain_topic": "Sports",
                        "status": "OPINION",
                        "confidence": 92.0,
                        "explanation": "Entertainment value is subjective and cannot be empirically verified as a fact.",
                        "real_world_info": "No factual basis exists to measure subjective entertainment value.",
                        "supporting_evidence": [],
                        "market_data_notice": None,
                    },
                ],
                "summary": "Analyzed 4 claims across sports, entertainment, crypto, and opinion: 2 verified, 1 false, and 1 subjective opinion.",
            }
            grounding_metadata = SimpleNamespace(
                web_search_queries=[
                    "Cristiano Ronaldo goals 2024",
                    "Taylor Swift 2024 Grammy Album of the Year",
                    "Bitcoin 100000 December 2024",
                ],
                grounding_chunks=[
                    SimpleNamespace(
                        web=SimpleNamespace(
                            uri="https://vertexaisearch.cloud.google.com/grounding-api-redirect/espn-ronaldo",
                            title="espn.com",
                        )
                    ),
                    SimpleNamespace(
                        web=SimpleNamespace(
                            uri="https://vertexaisearch.cloud.google.com/grounding-api-redirect/grammy-2024",
                            title="grammy.com",
                        )
                    ),
                    SimpleNamespace(
                        web=SimpleNamespace(
                            uri="https://vertexaisearch.cloud.google.com/grounding-api-redirect/reuters-btc",
                            title="reuters.com",
                        )
                    ),
                ],
                grounding_supports=[
                    SimpleNamespace(
                        segment=SimpleNamespace(text="Cristiano Ronaldo scored 43 goals in 2024 across club and country."),
                        grounding_chunk_indices=[0],
                    ),
                    SimpleNamespace(
                        segment=SimpleNamespace(text="Taylor Swift won Album of the Year for Midnights at the 66th Grammy Awards."),
                        grounding_chunk_indices=[1],
                    ),
                    SimpleNamespace(
                        segment=SimpleNamespace(text="Bitcoin surpassed $100,000 in December 2024."),
                        grounding_chunk_indices=[2],
                    ),
                ],
            )
            return SimpleNamespace(
                text=f"```json\n{json.dumps(payload)}\n```",
                candidates=[SimpleNamespace(grounding_metadata=grounding_metadata)],
            )

    fake_client = SimpleNamespace(models=FakeModels())
    svc = GeminiFactService(model="gemini-2.5-flash", client=fake_client)
    report = asyncio.run(
        svc.verify_text(
            "Cristiano Ronaldo scored 60 goals in the 2024 calendar year. "
            "Taylor Swift won Album of the Year at the 66th Grammy Awards in 2024. "
            "Bitcoin traded above $100,000 in December 2024. "
            "Football is objectively the most entertaining sport on Earth."
        )
    )

    assert report.total_claims == 4
    assert report.llm_provider_used == "Google Gemini (gemini-2.5-flash)"
    assert report.gemini_model == "gemini-2.5-flash"
    assert len(report.search_queries_used) == 3
    assert report.counts.verified == 2
    assert report.counts.false == 1
    assert report.counts.opinion == 1
    assert report.claims[0].sources[0].url.startswith("https://vertexaisearch.cloud.google.com/")
    assert report.claims[2].market_data_notice is not None


def test_gemini_unverified_guard_and_error_handling(client, monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace
    from app import main as app_main
    from app.factcheck.gemini_service import GeminiFactService

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakeKeyThatMustNotLeak1234567890")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    # 1. Grounding guard: claim without returned search chunks cannot stay VERIFIED/FALSE
    class NoSourceModels:
        def generate_content(self, *, model, contents, config):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "claims": [
                            {
                                "original_statement": "ZetaCorp earned $9 billion in secret profits.",
                                "claim_type": "factual",
                                "domain_topic": "Business",
                                "status": "VERIFIED",
                                "confidence": 95.0,
                                "explanation": "Claimed verified without sources.",
                                "real_world_info": "No sources.",
                                "supporting_evidence": [],
                            }
                        ],
                        "summary": "1 claim analyzed.",
                    }
                ),
                candidates=[SimpleNamespace(grounding_metadata=None)],
            )

    guard_svc = GeminiFactService(client=SimpleNamespace(models=NoSourceModels()))
    guard_report = asyncio.run(guard_svc.verify_text("ZetaCorp earned $9 billion in secret profits."))
    assert guard_report.claims[0].status == "UNVERIFIED"
    assert guard_report.claims[0].confidence <= 48.0

    # 2. FastAPI error handling for invalid key (redacted) & rate limit (429)
    class AuthFailModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("403 PERMISSION_DENIED: API_KEY_INVALID for AIzaSyFakeKeyThatMustNotLeak1234567890")

    monkeypatch.setattr(app_main.fact_engine.gemini, "_injected_client", SimpleNamespace(models=AuthFailModels()))
    auth_res = client.post("/api/v1/factcheck", json={"text": "India is in Asia."})
    assert auth_res.status_code == 401
    assert "AIzaSyFakeKey" not in auth_res.json()["detail"]

    class QuotaFailModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")

    monkeypatch.setattr(app_main.fact_engine.gemini, "_injected_client", SimpleNamespace(models=QuotaFailModels()))
    quota_res = client.post("/api/v1/factcheck", json={"text": "India is in Asia."})
    assert quota_res.status_code == 429

    # 3. Providers endpoint reflects Gemini configured state cleanly
    prov = client.get("/api/v1/factcheck/providers")
    assert prov.status_code == 200
    assert prov.json()["gemini_configured"] is True
    assert prov.json()["gemini_model"] == "gemini-3.5-flash-lite"



def test_trained_text_fake_news_model_artifact_and_inference(client):
    from app.factcheck.text_model import get_text_model_status, predict_text_credibility

    status = get_text_model_status()
    assert status["weights_loaded"] is True
    metrics = status["metrics"]
    assert metrics["real_samples"] >= 500
    assert metrics["fake_samples"] >= 500
    assert metrics["total_samples"] == metrics["real_samples"] + metrics["fake_samples"]
    assert metrics["accuracy"] >= 0.85

    real_pred = predict_text_credibility(
        "The central bank announced Wednesday that benchmark interest rates will remain unchanged following its quarterly policy review."
    )
    assert real_pred is not None
    assert 0.0 <= real_pred["real_probability"] <= 100.0
    assert real_pred["trained_dataset"] == f"{metrics['real_samples']} Real + {metrics['fake_samples']} Fake News"

    fake_pred = predict_text_credibility(
        "SHOCKING BOMBSHELL!! WATCH THIS VIDEO BEFORE THEY DELETE IT!! Mainstream media refuses to report this secret!!"
    )
    assert fake_pred is not None
    assert fake_pred["fake_probability"] > real_pred["fake_probability"]

    # Check /api/v1/model-info exposes text_model metrics cleanly
    info = client.get("/api/v1/model-info").json()
    assert info["text_model"]["weights_loaded"] is True
    assert info["text_model"]["metrics"]["total_samples"] == metrics["total_samples"]



def test_private_link_access_gate(client, monkeypatch):
    monkeypatch.setenv("PRIVATE_ACCESS_TOKEN", "my-secret-invite-token")

    # Health check & robots stay accessible cleanly
    assert client.get("/api/v1/health").status_code == 200
    robots = client.get("/robots.txt")
    assert robots.status_code == 200
    assert "Disallow: /" in robots.text

    # Unauthenticated requests blocked with 403 + noindex header
    locked_home = client.get("/")
    assert locked_home.status_code == 403
    assert "Invite link required" in locked_home.text
    assert "noindex" in locked_home.headers.get("x-robots-tag", "")

    locked_api = client.get("/api/v1/factcheck/providers")
    assert locked_api.status_code == 403

    # Wrong token blocked
    wrong = client.get("/?access=wrong-token", follow_redirects=False)
    assert wrong.status_code == 403
    assert "Invalid access key" in wrong.text

    # Valid invite link sets HttpOnly cookie and unlocks portal + API
    unlock = client.get("/?access=my-secret-invite-token", follow_redirects=False)
    assert unlock.status_code == 302
    assert "truthcode_access" in unlock.cookies

    unlocked_api = client.get("/api/v1/factcheck/providers")
    assert unlocked_api.status_code == 200
    assert "gemini_configured" in unlocked_api.json()

    # Header X-Access-Token also unlocks API calls cleanly
    client.cookies.clear()
    hdr_ok = client.get("/api/v1/factcheck/providers", headers={"X-Access-Token": "my-secret-invite-token"})
    assert hdr_ok.status_code == 200



def test_factcheck_rate_limit_protection(client, monkeypatch):
    from app import main as app_main

    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("MAX_FACTCHECKS_PER_MINUTE", "2")
    monkeypatch.setenv("MAX_DAILY_FACTCHECKS", "100")
    app_main._RATE_BUCKETS.clear()
    app_main._DAILY_FACTCHECK_COUNTS.clear()

    ok1 = client.post("/api/v1/factcheck", json={"text": "Football is the best sport ever."})
    ok2 = client.post("/api/v1/factcheck", json={"text": "Cricket is arguably very popular."})
    blocked = client.post("/api/v1/factcheck", json={"text": "Music is wonderful."})

    assert ok1.status_code == 200
    assert ok2.status_code == 200
    assert blocked.status_code == 429
    assert "Rate limit exceeded" in blocked.json()["detail"]

    app_main._RATE_BUCKETS.clear()
    app_main._DAILY_FACTCHECK_COUNTS.clear()
