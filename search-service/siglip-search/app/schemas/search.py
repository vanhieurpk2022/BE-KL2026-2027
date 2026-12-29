"""Request and response schemas for search, embeddings, and index endpoints."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl


class TextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Text query (Vietnamese or English)")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of top results to return")
    min_score: Optional[float] = Field(
        default=None, ge=-1.0, le=1.0, description="Minimum cosine similarity threshold"
    )
    category: Optional[str] = Field(default=None, description="Filter by main_category (case-insensitive substring)")
    store: Optional[str] = Field(default=None, description="Filter by store name (case-insensitive substring)")


class ImageUrlSearchRequest(BaseModel):
    image_url: HttpUrl = Field(..., description="Publicly accessible URL of the query image")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of top results to return")
    min_score: Optional[float] = Field(
        default=None, ge=-1.0, le=1.0, description="Minimum cosine similarity threshold"
    )
    category: Optional[str] = Field(default=None, description="Filter by main_category (case-insensitive substring)")
    store: Optional[str] = Field(default=None, description="Filter by store name (case-insensitive substring)")


class ProductSearchItem(BaseModel):
    rank: int
    score: float
    index_id: int
    parent_asin: str
    title: str
    main_category: Optional[str] = None
    store: Optional[str] = None
    tags: Optional[str] = None
    main_image: Optional[str] = None
    categories: Optional[str] = None
    description: Optional[str] = None
    features: Optional[str] = None


class SearchResponse(BaseModel):
    query_type: str
    total: int
    took_ms: float
    results: List[ProductSearchItem]


class TextEmbeddingRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to encode")


class EmbeddingResponse(BaseModel):
    dimension: int
    embedding: List[float]
    took_ms: float


class HealthResponse(BaseModel):
    status: str
    ready: bool
    device: str
    total_items: int
    embedding_dim: int


class IndexInfoResponse(BaseModel):
    ready: bool
    total_items: int
    embedding_dim: int
    metric: str
    device: str
    base_model: str
    checkpoint_loaded: bool
    db_config: Dict[str, Any]


class ReloadResponse(BaseModel):
    status: str
    total_items: int
    embedding_dim: int
    took_ms: float


class AddProductResponse(BaseModel):
    status: str
    index_id: int
    parent_asin: str
    total_items: int
    persisted: bool

