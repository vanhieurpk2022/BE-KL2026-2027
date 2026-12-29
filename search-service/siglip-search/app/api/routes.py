"""REST API routes for SigLIP 2 multimodal search, embeddings, and index management."""

import io
import logging
import time
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from PIL import Image, UnidentifiedImageError

from app.config import Settings, get_settings
from app.schemas.search import (
    AddProductResponse,
    EmbeddingResponse,
    HealthResponse,
    ImageUrlSearchRequest,
    IndexInfoResponse,
    ReloadResponse,
    SearchResponse,
    TextEmbeddingRequest,
    TextSearchRequest,
)
from app.services.search_engine import SigLIP2SearchEngine

logger = logging.getLogger(__name__)

router = APIRouter()


def get_engine(request: Request) -> SigLIP2SearchEngine:
    engine: Optional[SigLIP2SearchEngine] = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not initialized.",
        )
    return engine


def _open_image_bytes(raw_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image file: {exc}",
        ) from exc


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(engine: SigLIP2SearchEngine = Depends(get_engine)) -> HealthResponse:
    return HealthResponse(
        status="ok" if engine.is_ready else "initializing",
        ready=engine.is_ready,
        device=engine.device,
        total_items=engine.total_items,
        embedding_dim=engine.embedding_dim,
    )


@router.get("/api/v1/index/info", response_model=IndexInfoResponse, tags=["Index"])
def index_info(engine: SigLIP2SearchEngine = Depends(get_engine)) -> IndexInfoResponse:
    return IndexInfoResponse(**engine.get_info())


@router.post("/api/v1/search/text", response_model=SearchResponse, tags=["Search"])
def search_by_text(
    payload: TextSearchRequest,
    engine: SigLIP2SearchEngine = Depends(get_engine),
) -> SearchResponse:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not ready.",
        )

    start = time.perf_counter()
    results = engine.search_by_text(
        query=payload.query,
        top_k=payload.top_k,
        min_score=payload.min_score,
        category=payload.category,
        store=payload.store,
    )
    took_ms = round((time.perf_counter() - start) * 1000, 2)
    return SearchResponse(
        query_type="text",
        total=len(results),
        took_ms=took_ms,
        results=results,
    )


@router.post("/api/v1/search/image", response_model=SearchResponse, tags=["Search"])
async def search_by_image(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, ...)"),
    top_k: int = Form(default=10, ge=1, le=100),
    min_score: Optional[float] = Form(default=None, ge=-1.0, le=1.0),
    category: Optional[str] = Form(default=None),
    store: Optional[str] = Form(default=None),
    engine: SigLIP2SearchEngine = Depends(get_engine),
) -> SearchResponse:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not ready.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    image = _open_image_bytes(raw_bytes)
    start = time.perf_counter()
    results = engine.search_by_image(
        image=image,
        top_k=top_k,
        min_score=min_score,
        category=category,
        store=store,
    )
    took_ms = round((time.perf_counter() - start) * 1000, 2)
    return SearchResponse(
        query_type="image",
        total=len(results),
        took_ms=took_ms,
        results=results,
    )


@router.post("/api/v1/search/image-url", response_model=SearchResponse, tags=["Search"])
async def search_by_image_url(
    payload: ImageUrlSearchRequest,
    engine: SigLIP2SearchEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> SearchResponse:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not ready.",
        )

    try:
        async with httpx.AsyncClient(
            timeout=settings.image_download_timeout,
            follow_redirects=True,
        ) as client:
            resp = await client.get(str(payload.image_url))
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to download image from URL: {exc}",
        ) from exc

    image = _open_image_bytes(resp.content)
    start = time.perf_counter()
    results = engine.search_by_image(
        image=image,
        top_k=payload.top_k,
        min_score=payload.min_score,
        category=payload.category,
        store=payload.store,
    )
    took_ms = round((time.perf_counter() - start) * 1000, 2)
    return SearchResponse(
        query_type="image_url",
        total=len(results),
        took_ms=took_ms,
        results=results,
    )


@router.post("/api/v1/embeddings/text", response_model=EmbeddingResponse, tags=["Embeddings"])
def embed_text(
    payload: TextEmbeddingRequest,
    engine: SigLIP2SearchEngine = Depends(get_engine),
) -> EmbeddingResponse:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not ready.",
        )

    start = time.perf_counter()
    vec = engine.embed_text(payload.text)[0].tolist()
    took_ms = round((time.perf_counter() - start) * 1000, 2)
    return EmbeddingResponse(dimension=len(vec), embedding=vec, took_ms=took_ms)


@router.post("/api/v1/embeddings/image", response_model=EmbeddingResponse, tags=["Embeddings"])
async def embed_image(
    file: UploadFile = File(..., description="Image file to encode"),
    engine: SigLIP2SearchEngine = Depends(get_engine),
) -> EmbeddingResponse:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not ready.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    image = _open_image_bytes(raw_bytes)
    start = time.perf_counter()
    vec = engine.embed_image(image)[0].tolist()
    took_ms = round((time.perf_counter() - start) * 1000, 2)
    return EmbeddingResponse(dimension=len(vec), embedding=vec, took_ms=took_ms)


@router.post("/api/v1/index/reload", response_model=ReloadResponse, tags=["Index"])
def reload_index(engine: SigLIP2SearchEngine = Depends(get_engine)) -> ReloadResponse:
    start = time.perf_counter()
    try:
        engine.load_index_and_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    took_ms = round((time.perf_counter() - start) * 1000, 2)
    return ReloadResponse(
        status="reloaded",
        total_items=engine.total_items,
        embedding_dim=engine.embedding_dim,
        took_ms=took_ms,
    )


@router.post("/api/v1/index/add", response_model=AddProductResponse, tags=["Index"])
async def add_product(
    file: UploadFile = File(..., description="Product image file"),
    parent_asin: str = Form(..., description="Unique product identifier"),
    title: str = Form(..., description="Product title"),
    main_category: Optional[str] = Form(default=None),
    store: Optional[str] = Form(default=None),
    tags: Optional[str] = Form(default=None),
    main_image: Optional[str] = Form(default=None),
    categories: Optional[str] = Form(default=None),
    description: Optional[str] = Form(default=None),
    features: Optional[str] = Form(default=None),
    persist: bool = Form(default=False, description="Persist updated FAISS index & metadata to disk"),
    engine: SigLIP2SearchEngine = Depends(get_engine),
) -> AddProductResponse:
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search engine is not ready.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    image = _open_image_bytes(raw_bytes)
    new_index_id, total_items = engine.add_product(
        image=image,
        metadata={
            "parent_asin": parent_asin,
            "title": title,
            "main_category": main_category,
            "store": store,
            "tags": tags,
            "main_image": main_image,
            "categories": categories,
            "description": description,
            "features": features,
        },
        persist=persist,
    )
    return AddProductResponse(
        status="added",
        index_id=new_index_id,
        parent_asin=parent_asin,
        total_items=total_items,
        persisted=persist,
    )

