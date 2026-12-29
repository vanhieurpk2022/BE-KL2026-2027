"""Unit and API tests for SigLIP 2 Search Service using real FAISS IndexFlatIP."""

import io
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


DIM = 8


def _unit_vec(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float32)
    arr = arr / (np.linalg.norm(arr) + 1e-12)
    return arr.reshape(1, -1)


def _make_png_bytes(color=(255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path):
    """Create a FastAPI TestClient backed by a real in-temp FAISS index and mocked encoder."""
    db_dir = tmp_path / "faiss_db"
    db_dir.mkdir()

    # Build a 3-item FAISS IndexFlatIP
    v0 = _unit_vec([1, 0, 0, 0, 0, 0, 0, 0])
    v1 = _unit_vec([0, 1, 0, 0, 0, 0, 0, 0])
    v2 = _unit_vec([0.8, 0.6, 0, 0, 0, 0, 0, 0])
    embeddings = np.vstack([v0, v1, v2])

    index = faiss.IndexFlatIP(DIM)
    index.add(embeddings)
    faiss.write_index(index, str(db_dir / "product_siglip2.index"))

    metadata_df = pd.DataFrame(
        [
            {
                "index_id": 0,
                "parent_asin": "ASIN_WD_001",
                "title": "Ổ cứng di động WD Scorpio Blue 320GB",
                "main_category": "Máy tính",
                "store": "Western Digital",
                "tags": "ổ cứng, wd, 320gb",
                "main_image": "https://example.com/wd.jpg",
                "categories": "Điện tử, Máy tính",
                "description": np.nan,  # Ensure NaN values are handled cleanly
                "features": "320GB SATA",
            },
            {
                "index_id": 1,
                "parent_asin": "ASIN_NIKON_002",
                "title": "Bao da máy ảnh Nikon Coolpix",
                "main_category": "Máy ảnh & Nhiếp ảnh",
                "store": "Nikon",
                "tags": "bao da, máy ảnh, nikon",
                "main_image": "https://example.com/nikon.jpg",
                "categories": "Điện tử, Máy ảnh",
                "description": "Bao da màu đen",
                "features": "Da thật",
            },
            {
                "index_id": 2,
                "parent_asin": "ASIN_SONY_003",
                "title": "Tai nghe chụp tai Sony",
                "main_category": "Máy tính",
                "store": "Sony",
                "tags": "tai nghe, sony",
                "main_image": "https://example.com/sony.jpg",
                "categories": "Điện tử, Âm thanh",
                "description": "Chống ồn",
                "features": "Bluetooth",
            },
        ]
    )
    metadata_df.to_csv(db_dir / "metadata.csv", index=False, encoding="utf-8-sig")
    (db_dir / "config.json").write_text(
        '{"embedding_dim": 8, "total_items": 3, "metric": "inner_product (cosine_similarity)"}',
        encoding="utf-8",
    )

    settings = Settings(
        load_on_startup=False,
        faiss_db_dir=str(db_dir),
        device="cpu",
    )
    app = create_app(settings)

    with TestClient(app) as test_client:
        engine = app.state.engine
        engine.load_index_and_metadata()
        # Attach lightweight dummy model/processor & monkeypatch embedders
        engine.model = object()
        engine.processor = object()
        engine.checkpoint_loaded = True
        engine.embed_text = lambda text: v1 if "nikon" in text.lower() else v0
        engine.embed_image = lambda img: v0
        yield test_client


def test_health_and_info(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["total_items"] == 3
    assert body["embedding_dim"] == DIM

    info_resp = client.get("/api/v1/index/info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["total_items"] == 3
    assert info["checkpoint_loaded"] is True


def test_text_search_ranking_and_filters(client: TestClient):
    resp = client.post("/api/v1/search/text", json={"query": "ổ cứng wd", "top_k": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert data["query_type"] == "text"
    assert data["total"] == 3
    assert data["results"][0]["parent_asin"] == "ASIN_WD_001"
    assert data["results"][0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert data["results"][0]["description"] is None  # NaN sanitized to None
    assert data["results"][1]["parent_asin"] == "ASIN_SONY_003"

    # Filter by store
    resp_filtered = client.post(
        "/api/v1/search/text",
        json={"query": "ổ cứng wd", "top_k": 3, "store": "sony"},
    )
    assert resp_filtered.status_code == 200
    filtered = resp_filtered.json()
    assert filtered["total"] == 1
    assert filtered["results"][0]["parent_asin"] == "ASIN_SONY_003"

    # Filter by min_score
    resp_min = client.post(
        "/api/v1/search/text",
        json={"query": "ổ cứng wd", "top_k": 3, "min_score": 0.9},
    )
    assert resp_min.status_code == 200
    assert resp_min.json()["total"] == 1


def test_image_upload_search_and_validation(client: TestClient):
    png = _make_png_bytes()
    resp = client.post(
        "/api/v1/search/image",
        files={"file": ("sample.png", png, "image/png")},
        data={"top_k": "2"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["query_type"] == "image"
    assert data["total"] == 2
    assert data["results"][0]["parent_asin"] == "ASIN_WD_001"

    # Invalid image bytes -> 400
    bad_resp = client.post(
        "/api/v1/search/image",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert bad_resp.status_code == 400


def test_embeddings_endpoints(client: TestClient):
    text_resp = client.post("/api/v1/embeddings/text", json={"text": "nikon"})
    assert text_resp.status_code == 200
    body = text_resp.json()
    assert body["dimension"] == DIM
    assert len(body["embedding"]) == DIM
    assert body["embedding"][1] == pytest.approx(1.0, abs=1e-4)

    img_resp = client.post(
        "/api/v1/embeddings/image",
        files={"file": ("img.png", _make_png_bytes(), "image/png")},
    )
    assert img_resp.status_code == 200
    assert img_resp.json()["dimension"] == DIM


def test_add_product_and_reload(client: TestClient):
    add_resp = client.post(
        "/api/v1/index/add",
        files={"file": ("new.png", _make_png_bytes((0, 255, 0)), "image/png")},
        data={
            "parent_asin": "ASIN_NEW_004",
            "title": "Chuột Logitech MX Master",
            "main_category": "Máy tính",
            "store": "Logitech",
            "persist": "true",
        },
    )
    assert add_resp.status_code == 200
    added = add_resp.json()
    assert added["index_id"] == 3
    assert added["total_items"] == 4
    assert added["persisted"] is True

    # Reload from disk and verify persisted item remains
    reload_resp = client.post("/api/v1/index/reload")
    assert reload_resp.status_code == 200
    assert reload_resp.json()["total_items"] == 4

