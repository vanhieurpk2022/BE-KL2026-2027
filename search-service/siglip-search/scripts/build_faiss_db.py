#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CLI script to build the FAISS vector database from product metadata CSV and images
using the fine-tuned SigLIP 2 (LoRA) model.
"""

import argparse
import glob
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Ensure service root is on sys.path when invoked as `python scripts/build_faiss_db.py`
SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.services.model_loader import (  # noqa: E402
    encode_images,
    encode_texts,
    load_siglip2_model,
    resolve_device,
)

if sys.platform.startswith("win"):
    import io

    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("SigLIP2_FaissBuilder")


class ProductImageDataset(Dataset):
    """Dataset reading product images and metadata records."""

    def __init__(self, records: List[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        item = self.records[idx]
        img_path = item["image_path"]
        try:
            with Image.open(img_path) as img:
                image = img.convert("RGB")
        except Exception as exc:
            logger.warning("Failed to read image %s: %s", img_path, exc)
            image = None

        return {
            "index_id": idx,
            "parent_asin": item["parent_asin"],
            "image": image,
            "image_path": img_path,
            "tags": item.get("tags", ""),
            "title": item.get("title", ""),
        }


def collate_product_batch(batch: List[dict]):
    valid_items = [b for b in batch if b["image"] is not None]
    if not valid_items:
        return None
    return {
        "index_ids": [b["index_id"] for b in valid_items],
        "parent_asins": [b["parent_asin"] for b in valid_items],
        "images": [b["image"] for b in valid_items],
        "image_paths": [b["image_path"] for b in valid_items],
        "tags": [b["tags"] for b in valid_items],
        "titles": [b["title"] for b in valid_items],
    }


def scan_dataset(
    csv_path: str,
    img_dir: str,
    split_csv: Optional[str] = None,
    split_filter: str = "all",
) -> pd.DataFrame:
    """Scan image directory and match product images against metadata CSV."""
    logger.info("Reading metadata CSV: %s", csv_path)
    df = pd.read_csv(csv_path)
    logger.info("Total rows in CSV: %d", len(df))

    if split_csv and os.path.exists(split_csv) and split_filter != "all":
        split_df = pd.read_csv(split_csv)
        valid_asins = split_df[split_df["split"] == split_filter]["parent_asin"].unique()
        df = df[df["parent_asin"].isin(valid_asins)].copy()
        logger.info("Filtered split='%s': %d rows remaining", split_filter, len(df))

    logger.info("Scanning images in: %s", img_dir)
    image_files = glob.glob(os.path.join(img_dir, "**", "*.jpg"), recursive=True)
    image_files += glob.glob(os.path.join(img_dir, "**", "*.png"), recursive=True)
    image_files += glob.glob(os.path.join(img_dir, "**", "*.jpeg"), recursive=True)

    asin_to_img_path = {
        os.path.splitext(os.path.basename(p))[0]: os.path.abspath(p)
        for p in image_files
    }
    logger.info("Found %d image files on disk.", len(asin_to_img_path))

    df["image_path"] = df["parent_asin"].map(asin_to_img_path)
    matched_df = df[df["image_path"].notna()].copy().reset_index(drop=True)
    matched_df["index_id"] = matched_df.index

    logger.info("Matched %d/%d products with valid image files.", len(matched_df), len(df))
    return matched_df


def extract_image_embeddings(
    model: torch.nn.Module,
    processor,
    dataset: ProductImageDataset,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[np.ndarray, List[int]]:
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_product_batch,
    )

    all_embeddings = []
    processed_indices: List[int] = []

    logger.info("Extracting L2-normalized image embeddings...")
    for batch in tqdm(dataloader, desc="Extracting Image Embeddings"):
        if batch is None:
            continue
        batch_emb = encode_images(model, processor, batch["images"], device)
        all_embeddings.append(batch_emb)
        processed_indices.extend(batch["index_ids"])

    return np.vstack(all_embeddings), processed_indices


def build_and_save_faiss(
    embeddings: np.ndarray,
    metadata_df: pd.DataFrame,
    output_dir: str,
    base_model_name: str,
    checkpoint_path: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    dimension = int(embeddings.shape[1])
    total_vectors = int(embeddings.shape[0])

    logger.info("Building FAISS IndexFlatIP (d=%d, N=%d)", dimension, total_vectors)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    index_path = os.path.join(output_dir, "product_siglip2.index")
    faiss.write_index(index, index_path)
    np.save(os.path.join(output_dir, "embeddings.npy"), embeddings)

    metadata_csv_path = os.path.join(output_dir, "metadata.csv")
    metadata_json_path = os.path.join(output_dir, "metadata.json")
    metadata_df.to_csv(metadata_csv_path, index=False, encoding="utf-8-sig")
    metadata_df.to_json(metadata_json_path, orient="records", force_ascii=False, indent=2)

    config = {
        "embedding_dim": dimension,
        "total_items": total_vectors,
        "metric": "inner_product (cosine_similarity)",
        "base_model": base_model_name,
        "checkpoint_path": checkpoint_path,
        "index_type": "IndexFlatIP",
    }
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    logger.info("Saved FAISS DB bundle to: %s", output_dir)


def run_test_query(
    query_text: str,
    model: torch.nn.Module,
    processor,
    index_path: str,
    metadata_csv_path: str,
    top_k: int = 5,
    device: str = "cuda",
) -> None:
    logger.info("Running verification text query: '%s'", query_text)
    index = faiss.read_index(index_path)
    metadata_df = pd.read_csv(metadata_csv_path)

    q_emb = encode_texts(model, processor, [query_text], device)
    scores, indices = index.search(q_emb, top_k)

    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
        product = metadata_df.iloc[idx]
        print(f"\n[Top {rank}] Cosine: {score:.4f}")
        print(f"  - ASIN    : {product.get('parent_asin')}")
        print(f"  - Title   : {product.get('title')}")
        print(f"  - Category: {product.get('main_category')}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FAISS Vector Database using SigLIP 2 + LoRA checkpoint"
    )
    parser.add_argument("--csv_path", type=str, required=True, help="Path to products CSV")
    parser.add_argument("--img_dir", type=str, required=True, help="Root folder containing product images")
    parser.add_argument("--split_csv", type=str, default="model/split.csv")
    parser.add_argument("--split_filter", type=str, default="all", choices=["all", "train", "val", "test"])
    parser.add_argument("--checkpoint", type=str, default="model/best_seed43.pt")
    parser.add_argument("--base_model", type=str, default="google/siglip2-so400m-patch14-224")
    parser.add_argument("--output_dir", type=str, default="faiss_db")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--test_query", type=str, default="ổ cứng di động western digital")
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    device = resolve_device(args.device)

    matched_df = scan_dataset(
        csv_path=args.csv_path,
        img_dir=args.img_dir,
        split_csv=args.split_csv,
        split_filter=args.split_filter,
    )
    if len(matched_df) == 0:
        logger.error("No matched products found. Exiting.")
        return

    if args.limit and args.limit > 0:
        matched_df = matched_df.iloc[: args.limit].copy().reset_index(drop=True)
        matched_df["index_id"] = matched_df.index

    dataset = ProductImageDataset(matched_df.to_dict("records"))
    model, processor, _ = load_siglip2_model(
        base_model_name=args.base_model,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    embeddings, valid_indices = extract_image_embeddings(
        model=model,
        processor=processor,
        dataset=dataset,
        batch_size=args.batch_size,
        device=device,
    )

    final_metadata = matched_df.iloc[valid_indices].copy().reset_index(drop=True)
    final_metadata["index_id"] = final_metadata.index

    build_and_save_faiss(
        embeddings=embeddings,
        metadata_df=final_metadata,
        output_dir=args.output_dir,
        base_model_name=args.base_model,
        checkpoint_path=args.checkpoint,
    )

    if args.test_query:
        run_test_query(
            query_text=args.test_query,
            model=model,
            processor=processor,
            index_path=os.path.join(args.output_dir, "product_siglip2.index"),
            metadata_csv_path=os.path.join(args.output_dir, "metadata.csv"),
            top_k=5,
            device=device,
        )


if __name__ == "__main__":
    main()

