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
