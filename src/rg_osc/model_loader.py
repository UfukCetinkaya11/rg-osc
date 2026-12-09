"""Windows-native pure PyTorch + Transformers model loader in bfloat16."""

from __future__ import annotations

import os
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def configure_hf_env() -> None:
    """Configure Hugging Face environment flags for clean Windows execution."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if not os.environ.get("RG_OSC_HF_TOKEN"):
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def resolve_hf_token() -> bool | str:
    """Return an explicit HF token if configured, else False for public models."""
    token = os.environ.get("RG_OSC_HF_TOKEN")
    return token if token else False


def load_model_and_tokenizer(
    model_id: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM and tokenizer in pure PyTorch bf16 without vLLM or hub kernels."""
    configure_hf_env()
    token = resolve_hf_token()

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        model_id,
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "token": token,
        "use_kernels": False,
        "attn_implementation": "sdpa",
    }
    if device == "cuda" and torch.cuda.is_available():
        load_kwargs["device_map"] = "cuda"
    else:
        load_kwargs["device_map"] = "cpu"

    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()  # type: ignore[no-untyped-call]
    return model, tokenizer
