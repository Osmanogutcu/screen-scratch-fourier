"""FastAPI uc nokta testleri."""
import io
from PIL import Image
from fastapi.testclient import TestClient

from app.server import app
from src.synthetic import generate_screen_sample

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_presets():
    r = client.get("/api/presets")
    assert r.status_code == 200
    data = r.json()
    assert "hybrid" in data["presets"]
    assert data["default"] == "hybrid"


def test_network():
    r = client.get("/api/network")
    assert r.status_code == 200
    data = r.json()
    assert "ip" in data and data["url"].startswith("http://")


def test_demo_and_overrides():
    r = client.post("/api/demo", data={"seed": 42, "grid_angle": 0, "notch_d0": 4.5, "high_k": 1.3})
    assert r.status_code == 200
    data = r.json()
    assert len(data["images"]) >= 9
    assert "magnitude_peaks" in data["images"]
    assert data["metrics"]["Tol_F1"] > 0.8
    assert data["trace"]["notch_d0"] == 4.5

    bad = client.post("/api/demo", data={"seed": 42, "notch_d0": 99.0})
    assert bad.status_code == 400


def test_demo_clean_screen_passes():
    r = client.post("/api/demo", data={"seed": 1001, "grid_angle": 45, "clean": "true"})
    assert r.status_code == 200
    data = r.json()
    assert data["quality"]["status"] == "PASS"
    assert data["metrics"]["Tol_F1"] == 1.0


def test_analyze_valid_and_corrupt():
    img, _, _ = generate_screen_sample(size=256, seed=7)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    buf.seek(0)
    r = client.post("/api/analyze", files={"file": ("test.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert "damage" in data and "quality" in data and "trace" in data and "overlay" in data["images"]
    assert data["quality"]["status"] in ("PASS", "WARN", "FAIL")
    assert "magnitude_peaks" in data["images"]

    bad = client.post("/api/analyze", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert bad.status_code == 400


def test_batch_analyze():
    img1, _, _ = generate_screen_sample(size=128, seed=1)
    img2, _, _ = generate_screen_sample(size=128, seed=2)
    b1, b2 = io.BytesIO(), io.BytesIO()
    Image.fromarray(img1).save(b1, format="PNG")
    Image.fromarray(img2).save(b2, format="PNG")
    r = client.post(
        "/api/batch",
        files=[
            ("files", ("a.png", b1.getvalue(), "image/png")),
            ("files", ("b.png", b2.getvalue(), "image/png")),
        ],
        data={"preset": "gabor"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 2
    assert len(data["items"]) == 2
    assert all(it["quality"]["status"] in ("PASS", "WARN", "FAIL") for it in data["items"])


def test_root_html():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
