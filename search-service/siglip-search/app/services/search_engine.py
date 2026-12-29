"""Thread-safe SigLIP 2 + FAISS search engine."""

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from PIL import Image

from app.config import Settings
from app.services.model_loader import (
    encode_images,
    encode_texts,
    load_siglip2_model,
    resolve_device,
)

logger = logging.getLogger(__name__)


def _clean_value(value: Any) -> Optional[str]:
    """Convert pandas NaN/None to None and non-empty values to str."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


class SigLIP2SearchEngine:
    """Manages the SigLIP 2 model, FAISS IndexFlatIP, and product metadata."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        self._lock = threading.RLock()

        self.index: Optional[faiss.Index] = None
        self.metadata_df: Optional[pd.DataFrame] = None
        self.db_config: Dict[str, Any] = {}
        self.model: Any = None
        self.processor: Any = None
        self.base_model_name: str = settings.base_model_name
        self.checkpoint_loaded: bool = False

    @property
    def is_ready(self) -> bool:
        return (
            self.index is not None
            and self.metadata_df is not None
            and self.model is not None
            and self.processor is not None
        )

    @property
    def total_items(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    @property
    def embedding_dim(self) -> int:
        return int(self.index.d) if self.index is not None else 0

    def _get_db_paths(self) -> Tuple[Path, Path, Path]:
        db_dir = self.settings.resolve_path(self.settings.faiss_db_dir)
        index_path = db_dir / self.settings.faiss_index_filename
        metadata_path = db_dir / self.settings.metadata_csv_filename
        config_path = db_dir / self.settings.db_config_filename
        return index_path, metadata_path, config_path

    def load_index_and_metadata(self) -> None:
        """Load or reload the FAISS index, metadata CSV, and config JSON."""
        index_path, metadata_path, config_path = self._get_db_paths()

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata CSV file not found: {metadata_path}")

        db_config: Dict[str, Any] = {}
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                db_config = json.load(f)

        logger.info("Loading FAISS index from %s", index_path)
        index = faiss.read_index(str(index_path))

        logger.info("Loading product metadata from %s", metadata_path)
        metadata_df = pd.read_csv(metadata_path)

        with self._lock:
            self.index = index
            self.metadata_df = metadata_df
            self.db_config = db_config

        logger.info(
            "Loaded FAISS DB: %d items, dim=%d",
            int(index.ntotal),
            int(index.d),
        )

    def load(self) -> None:
        """Initialize FAISS index, metadata, and SigLIP 2 model."""
        start = time.perf_counter()
        self.load_index_and_metadata()

        base_model_name = self.settings.base_model_name or self.db_config.get(
            "base_model", "google/siglip2-so400m-patch14-224"
        )
        checkpoint_cfg = self.settings.checkpoint_path or self.db_config.get(
            "checkpoint_path", ""
        )
        checkpoint_path = (
            str(self.settings.resolve_path(checkpoint_cfg)) if checkpoint_cfg else None
        )

        model, processor, checkpoint_loaded = load_siglip2_model(
            base_model_name=base_model_name,
            checkpoint_path=checkpoint_path,
            device=self.device,
            lora_r=self.settings.lora_r,
            lora_alpha=self.settings.lora_alpha,
            lora_target_modules=self.settings.lora_target_modules,
        )

        with self._lock:
            self.model = model
            self.processor = processor
            self.base_model_name = base_model_name
            self.checkpoint_loaded = checkpoint_loaded

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "SigLIP2SearchEngine ready in %.1f ms (device=%s, items=%d, dim=%d)",
            elapsed,
            self.device,
            self.total_items,
            self.embedding_dim,
        )

    def _ensure_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError("SigLIP2SearchEngine is not initialized yet.")

    def embed_text(self, text: str) -> np.ndarray:
        """Encode a single text query into a (1, D) float32 normalized vector."""
        self._ensure_ready()
        return encode_texts(self.model, self.processor, [text.strip()], self.device)

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Encode a single PIL image into a (1, D) float32 normalized vector."""
        self._ensure_ready()
        return encode_images(self.model, self.processor, [image], self.device)

    def search_by_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        min_score: Optional[float] = None,
        category: Optional[str] = None,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search FAISS index with a normalized query vector and optional metadata filters."""
        self._ensure_ready()
        with self._lock:
            total = int(self.index.ntotal)
            if total == 0:
                return []

            has_filters = any(v is not None for v in (min_score, category, store))
            fetch_k = min(total, max(top_k * 5, 50)) if has_filters else min(total, top_k)

            scores_arr, indices_arr = self.index.search(query_vec, fetch_k)
            scores = scores_arr[0].tolist()
            indices = indices_arr[0].tolist()

            cat_filter = category.strip().lower() if category else None
            store_filter = store.strip().lower() if store else None

            results: List[Dict[str, Any]] = []
            for idx, score in zip(indices, scores):
                if idx < 0 or idx >= len(self.metadata_df):
                    continue
                if min_score is not None and score < min_score:
                    continue

                row = self.metadata_df.iloc[idx]
                row_category = _clean_value(row.get("main_category"))
                row_store = _clean_value(row.get("store"))

                if cat_filter and (not row_category or cat_filter not in row_category.lower()):
                    continue
                if store_filter and (not row_store or store_filter not in row_store.lower()):
                    continue

                results.append(
                    {
                        "rank": len(results) + 1,
                        "score": round(float(score), 6),
                        "index_id": int(row.get("index_id", idx)),
                        "parent_asin": _clean_value(row.get("parent_asin")) or "",
                        "title": _clean_value(row.get("title")) or "",
                        "main_category": row_category,
                        "store": row_store,
                        "tags": _clean_value(row.get("tags")),
                        "main_image": _clean_value(row.get("main_image")),
                        "categories": _clean_value(row.get("categories")),
                        "description": _clean_value(row.get("description")),
                        "features": _clean_value(row.get("features")),
                    }
                )
                if len(results) >= top_k:
                    break

            return results

    def search_by_text(
        self,
        query: str,
        top_k: int = 10,
        min_score: Optional[float] = None,
        category: Optional[str] = None,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_vec = self.embed_text(query)
        return self.search_by_vector(
            query_vec=query_vec,
            top_k=top_k,
            min_score=min_score,
            category=category,
            store=store,
        )

    def search_by_image(
        self,
        image: Image.Image,
        top_k: int = 10,
        min_score: Optional[float] = None,
        category: Optional[str] = None,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_vec = self.embed_image(image)
        return self.search_by_vector(
            query_vec=query_vec,
            top_k=top_k,
            min_score=min_score,
            category=category,
            store=store,
        )

    def add_product(
        self,
        image: Image.Image,
        metadata: Dict[str, Any],
        persist: bool = False,
    ) -> Tuple[int, int]:
        """Encode a product image and append it to the FAISS index and metadata table.

        Returns:
            (new_index_id, total_items)
        """
        self._ensure_ready()
        vector = self.embed_image(image)

        with self._lock:
            new_index_id = int(self.index.ntotal)
            self.index.add(vector)

            row_data = {
                "main_category": metadata.get("main_category"),
                "title": metadata.get("title", ""),
                "features": metadata.get("features"),
                "description": metadata.get("description"),
                "store": metadata.get("store"),
                "categories": metadata.get("categories"),
                "details": metadata.get("details"),
                "parent_asin": metadata.get("parent_asin", ""),
                "main_image": metadata.get("main_image"),
                "text": metadata.get("text"),
                "tags": metadata.get("tags"),
                "image_path": metadata.get("image_path", ""),
                "index_id": new_index_id,
            }
            new_row_df = pd.DataFrame([row_data])
            self.metadata_df = pd.concat([self.metadata_df, new_row_df], ignore_index=True)

            if persist:
                index_path, metadata_path, config_path = self._get_db_paths()
                faiss.write_index(self.index, str(index_path))
                self.metadata_df.to_csv(metadata_path, index=False, encoding="utf-8-sig")
                self.db_config["total_items"] = int(self.index.ntotal)
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(self.db_config, f, ensure_ascii=False, indent=2)

            return new_index_id, int(self.index.ntotal)

    def get_info(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ready": self.is_ready,
                "total_items": self.total_items,
                "embedding_dim": self.embedding_dim,
                "metric": self.db_config.get("metric", "inner_product (cosine_similarity)"),
                "device": self.device,
                "base_model": self.base_model_name,
                "checkpoint_loaded": self.checkpoint_loaded,
                "db_config": self.db_config,
            }

