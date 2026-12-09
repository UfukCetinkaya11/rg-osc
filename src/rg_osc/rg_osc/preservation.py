"""Chat-aligned, domain-balanced preservation corpus builder & deterministic cache."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from datasets import load_dataset
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.perplexity import render_chat_prompt
from rg_osc.eval.prompts import format_gsm8k_prompt
from rg_osc.model_loader import configure_hf_env, resolve_hf_token

PreservationDomain = Literal["wikitext", "chat_gsm8k", "chat_instruct", "prior_tasks"]

_DISJOINT_INSTRUCTIONS: tuple[str, ...] = (
    "Explain the water cycle in three concise sentences.",
    "List three differences between mammals and reptiles in plain English.",
    "Write a polite two-sentence email confirming a Tuesday meeting at 10 AM.",
    "Summarize why photosynthesis is important for Earth's atmosphere.",
    "Explain the difference between a virus and a bacterium in two sentences.",
    "Describe how a lever reduces the force needed to lift a heavy object.",
    "Give three practical tips for organizing a cluttered desk.",
    "Briefly explain why seasons occur on Earth.",
    "Write a short thank-you note to a colleague who helped debug a script.",
    "Contrast renewable and non-renewable energy sources in two sentences.",
    "Explain what a prime number is and give four examples.",
    "Summarize the role of mitochondria inside a eukaryotic cell.",
    "Explain how HTTPS protects data sent over a public network.",
    "Describe two advantages of public transit in dense cities.",
    "Write a clear one-sentence definition of supply and demand.",
    "Explain why ice floats on liquid water.",
    # 6 disjoint general JSON-formatting examples (disjoint from 32-item IFEval & schema_transform)
    'Return ONLY a valid JSON object with keys "planet" and "moons" for Mars.',
    'Output ONLY a valid JSON object with keys "element" and "symbol" for Gold.',
    'Return ONLY a valid JSON object with keys "ocean" and "depth_category" for the Pacific Ocean.',
    'Output ONLY a valid JSON object with keys "instrument" and "family" for the violin.',
    'Return ONLY a valid JSON object with keys "currency" and "code" for the United Kingdom.',
    'Output ONLY a valid JSON object with keys "language" and "creator" for Python.',
)


@dataclass(frozen=True)
class PreservationSample:
    """Single tokenized preservation sequence with assistant-turn mask boundaries."""

    domain: PreservationDomain
    input_ids: list[int]
    cov_mask_start: int  # First token index included in C_l
    kl_mask_start: int  # First logit index included in KL anchor
    task_tag: str = ""  # Optional sub-bucket (e.g. installed task name) for stratified KL replay


def find_assistant_prefix_start(
    tokenizer: PreTrainedTokenizerBase,
    rendered_prompt: str,
    prompt_ids: list[int],
) -> int:
    """Locate token index where the assistant turn prefix (`<|im_start|>assistant...`) starts."""
    marker = "<|im_start|>assistant"
    pos = rendered_prompt.rfind(marker)
    if pos >= 0:
        before_ids = tokenizer.encode(rendered_prompt[:pos], add_special_tokens=False)
        return min(len(before_ids), max(len(prompt_ids) - 1, 0))
    return max(len(prompt_ids) - 4, 0)


def _generate_base_completions(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    rendered_prompts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int = 16,
    device: torch.device,
) -> list[str]:
    """Deterministically generate greedy base-model assistant completions."""
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    outputs: list[str] = []
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(rendered_prompts), batch_size):
                batch = rendered_prompts[start : start + batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
                p_len = int(enc["input_ids"].shape[1])
                gen = model.generate(  # type: ignore[operator]
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for i in range(len(batch)):
                    txt = str(tokenizer.decode(gen[i, p_len:], skip_special_tokens=True))
                    outputs.append(txt.strip())
    finally:
        tokenizer.padding_side = prev_side
    return outputs


def build_chat_sample(
    tokenizer: PreTrainedTokenizerBase,
    domain: PreservationDomain,
    user_prompt: str,
    assistant_completion: str,
    *,
    max_seq_len: int = 256,
    enable_thinking: bool = False,
) -> PreservationSample:
    """Build a chat-rendered PreservationSample covering assistant prefix + response tokens."""
    rendered = render_chat_prompt(tokenizer, user_prompt, enable_thinking=enable_thinking)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    cov_start = find_assistant_prefix_start(tokenizer, rendered, prompt_ids)
    eos_id = tokenizer.eos_token_id
    eos_list = [int(eos_id)] if isinstance(eos_id, int) else []
    comp_ids = tokenizer.encode(assistant_completion, add_special_tokens=False) + eos_list
    full_ids = (prompt_ids + comp_ids)[:max_seq_len]
    # Logit at index (len(prompt_ids) - 1) predicts the very first assistant response token
    kl_start = min(max(len(prompt_ids) - 1, 0), max(len(full_ids) - 2, 0))
    cov_start = min(cov_start, max(len(full_ids) - 1, 0))
    return PreservationSample(
        domain=domain,
        input_ids=full_ids,
        cov_mask_start=cov_start,
        kl_mask_start=kl_start,
    )


def build_chat_preservation_corpus(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_wiki_docs: int = 16,
    num_gsm8k_train: int = 24,
    max_seq_len: int = 256,
    enable_thinking: bool = False,
    device: str = "cuda",
    cache_path: Path | None = None,
) -> list[PreservationSample]:
    """Build or load cached domain-balanced raw WikiText + base chat-completion samples.

    Strictly disjoint from WikiText-2 test, GSM8K test, Wall A support/test
    (uses GSM8K train offset 200..224), and the 8 IFEval checks.
    """
    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return [
            PreservationSample(
                domain=row["domain"],
                input_ids=[int(x) for x in row["input_ids"]],
                cov_mask_start=int(row["cov_mask_start"]),
                kl_mask_start=int(row["kl_mask_start"]),
            )
            for row in raw
        ]

    configure_hf_env()
    token = resolve_hf_token()
    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    samples: list[PreservationSample] = []

    # (a) WikiText-2 validation raw docs
    ds_wiki = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", token=token
    )
    wiki_count = 0
    for row in ds_wiki:
        line = str(row["text"]).strip()
        if len(line) >= 80 and not line.startswith("="):
            ids = tokenizer.encode(line[:600], add_special_tokens=False)[:max_seq_len]
            if len(ids) >= 8:
                samples.append(
                    PreservationSample(
                        domain="wikitext", input_ids=ids, cov_mask_start=0, kl_mask_start=0
                    )
                )
                wiki_count += 1
                if wiki_count >= max_wiki_docs:
                    break

    # (b) 24 disjoint GSM8K-train prompts (offset 200..224) + frozen base completions
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train", token=token)
    gsm_user_prompts: list[str] = []
    for i in range(200, min(200 + num_gsm8k_train, len(ds_gsm))):
        q = str(ds_gsm[i]["question"]).strip()
        gsm_user_prompts.append(format_gsm8k_prompt(q, "standard"))

    gsm_rendered = [
        render_chat_prompt(tokenizer, p, enable_thinking=enable_thinking)
        for p in gsm_user_prompts
    ]
    gsm_comps = _generate_base_completions(
        model, tokenizer, gsm_rendered, max_new_tokens=192, batch_size=16, device=target_device
    )
    for up, comp in zip(gsm_user_prompts, gsm_comps, strict=True):
        samples.append(
            build_chat_sample(
                tokenizer,
                "chat_gsm8k",
                up,
                comp,
                max_seq_len=max_seq_len,
                enable_thinking=enable_thinking,
            )
        )

    # (c) 16 disjoint general instruction prompts + frozen base completions
    inst_prompts = list(_DISJOINT_INSTRUCTIONS)
    inst_rendered = [
        render_chat_prompt(tokenizer, p, enable_thinking=enable_thinking) for p in inst_prompts
    ]
    inst_comps = _generate_base_completions(
        model, tokenizer, inst_rendered, max_new_tokens=128, batch_size=16, device=target_device
    )
    for up, comp in zip(inst_prompts, inst_comps, strict=True):
        samples.append(
            build_chat_sample(
                tokenizer,
                "chat_instruct",
                up,
                comp,
                max_seq_len=max_seq_len,
                enable_thinking=enable_thinking,
            )
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps([asdict(s) for s in samples], indent=2) + "\n", encoding="utf-8"
        )
    return samples
