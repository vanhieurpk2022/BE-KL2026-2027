"""SigLIP 2 model loading (base + LoRA adapter) and multimodal embedding utilities."""

import logging
import os
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

logger = logging.getLogger(__name__)


def resolve_device(device: str = "auto") -> str:
    """Resolve compute device ('cuda' or 'cpu')."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def to_feature_tensor(output) -> torch.Tensor:
    """Extract embedding tensor from SigLIP / SigLIP 2 model output."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if isinstance(output, (tuple, list)):
        return output[0]
    raise TypeError(f"Cannot extract feature tensor from output type {type(output)}")


def l2_normalize(features: torch.Tensor) -> torch.Tensor:
    """Apply L2 normalization so inner product equals cosine similarity."""
    return features / (features.norm(p=2, dim=-1, keepdim=True) + 1e-12)


def load_siglip2_model(
    base_model_name: str,
    checkpoint_path: Optional[str] = None,
    device: str = "auto",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_target_modules: Optional[List[str]] = None,
) -> Tuple[torch.nn.Module, Any, bool]:
    """Load SigLIP 2 base model, processor, and optional LoRA fine-tuned checkpoint.

    Returns:
        (model, processor, checkpoint_loaded)
    """
    from transformers import AutoModel, AutoProcessor

    resolved_device = resolve_device(device)
    target_modules = lora_target_modules or [
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "fc1",
        "fc2",
    ]

    logger.info("Loading SigLIP 2 processor & base model: %s", base_model_name)
    processor = AutoProcessor.from_pretrained(base_model_name)
    base_model = AutoModel.from_pretrained(base_model_name)

    checkpoint_loaded = False
    if checkpoint_path and os.path.exists(checkpoint_path):
        from peft import LoraConfig, get_peft_model

        logger.info("Loading LoRA adapter checkpoint from: %s", checkpoint_path)
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            bias="none",
        )
        peft_model = get_peft_model(base_model, lora_config)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state", ckpt)
        load_result = peft_model.load_state_dict(state_dict, strict=False)
        logger.info(
            "LoRA checkpoint loaded (missing=%d, unexpected=%d)",
            len(load_result.missing_keys),
            len(load_result.unexpected_keys),
        )

        # Restore logit_scale and logit_bias if present in checkpoint
        if "base_model.model.logit_scale" in state_dict:
            peft_model.base_model.model.logit_scale.data.copy_(
                state_dict["base_model.model.logit_scale"]
            )
        if "base_model.model.logit_bias" in state_dict:
            peft_model.base_model.model.logit_bias.data.copy_(
                state_dict["base_model.model.logit_bias"]
            )

        model = peft_model
        checkpoint_loaded = True
    else:
        logger.warning(
            "Checkpoint not found at '%s'; falling back to base model '%s'.",
            checkpoint_path,
            base_model_name,
        )
        model = base_model

    model.to(resolved_device)
    model.eval()
    return model, processor, checkpoint_loaded


def encode_texts(
    model: torch.nn.Module,
    processor: Any,
    texts: List[str],
    device: str,
) -> np.ndarray:
    """Encode a batch of texts into L2-normalized float32 embeddings."""
    inputs = processor(
        text=texts,
        padding="max_length",
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        if hasattr(model, "get_text_features"):
            raw_features = model.get_text_features(**inputs)
        elif hasattr(model, "base_model") and hasattr(model.base_model, "get_text_features"):
            raw_features = model.base_model.get_text_features(**inputs)
        else:
            raw_features = model(**inputs)

        embeddings = l2_normalize(to_feature_tensor(raw_features))
        return embeddings.cpu().numpy().astype(np.float32)


def encode_images(
    model: torch.nn.Module,
    processor: Any,
    images: List[Image.Image],
    device: str,
) -> np.ndarray:
    """Encode a batch of PIL images into L2-normalized float32 embeddings."""
    rgb_images = [img.convert("RGB") for img in images]
    inputs = processor(images=rgb_images, return_tensors="pt").to(device)

    with torch.inference_mode():
        if hasattr(model, "get_image_features"):
            raw_features = model.get_image_features(**inputs)
        elif hasattr(model, "base_model") and hasattr(model.base_model, "get_image_features"):
            raw_features = model.base_model.get_image_features(**inputs)
        else:
            raw_features = model(**inputs)

        embeddings = l2_normalize(to_feature_tensor(raw_features))
        return embeddings.cpu().numpy().astype(np.float32)
