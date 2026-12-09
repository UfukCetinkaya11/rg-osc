"""Practice-set rollout helper for Zero-Gradient WSP."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.answers import answers_match, extract_predicted_answer
from rg_osc.eval.datasets import EvalProblem
from rg_osc.eval.decoding import DecodingConfig, build_generate_kwargs
from rg_osc.eval.perplexity import render_chat_prompt
from rg_osc.eval.prompts import format_gsm8k_prompt, format_math_prompt
from rg_osc.methods.wsp_math import detect_token_loop_spans


def _format_practice(item: EvalProblem) -> str:
    if item.benchmark == "gsm8k":
        return format_gsm8k_prompt(item.prompt_text, "standard")
    return format_math_prompt(item.prompt_text, "standard")


def rollout_practice(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    practice_problems: Sequence[EvalProblem],
    cfg: DecodingConfig,
    batch_size: int,
    target_device: torch.device,
) -> tuple[list[torch.Tensor], list[int], list[list[int]], float, float, float, float]:
    """Generate traces on the disjoint practice set and return loop/truncation stats."""
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
    pad_id = tokenizer.pad_token_id

    sequences: list[torch.Tensor] = []
    prompt_lens: list[int] = []
    gen_id_lists: list[list[int]] = []
    correct_cnt = trunc_cnt = loop_cnt = total_gen = 0

    model.eval()
    with torch.no_grad():
        for start in range(0, len(practice_problems), batch_size):
            batch = practice_problems[start : start + batch_size]
            rendered = [
                render_chat_prompt(
                    tokenizer, _format_practice(item), enable_thinking=cfg.enable_thinking
                )
                for item in batch
            ]
            enc = tokenizer(rendered, return_tensors="pt", padding=True).to(target_device)
            p_len = int(enc["input_ids"].shape[1])
            gen_kwargs = build_generate_kwargs(cfg, prompt_len=p_len, pad_token_id=pad_id)
            gen_out = model.generate(**enc, **gen_kwargs)  # type: ignore[operator]

            for i, item in enumerate(batch):
                full_seq = gen_out[i].detach().cpu()
                toks = full_seq[p_len:].tolist()
                n_gen = len(toks)
                hit_eos = False
                for idx, tok in enumerate(toks):
                    if tok in eos_ids:
                        n_gen, hit_eos = idx + 1, True
                        break
                    if pad_id is not None and tok == pad_id:
                        n_gen, hit_eos = idx, True
                        break

                gen_ids = [int(t) for t in toks[:n_gen]]
                total_gen += n_gen
                if (not hit_eos) and (n_gen >= cfg.max_new_tokens):
                    trunc_cnt += 1
                if detect_token_loop_spans(gen_ids)[1]:
                    loop_cnt += 1

                text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
                pred = extract_predicted_answer(text, prefer_numeric=(item.benchmark == "gsm8k"))
                if answers_match(pred, item.gold_answer):
                    correct_cnt += 1

                attn_mask = enc["attention_mask"][i].detach().cpu()
                first_non_pad = int((attn_mask == 1).nonzero(as_tuple=False)[0].item())
                sequences.append(full_seq[first_non_pad : p_len + n_gen])
                prompt_lens.append(p_len - first_non_pad)
                gen_id_lists.append(gen_ids)

    n = max(len(practice_problems), 1)
    return (
        sequences,
        prompt_lens,
        gen_id_lists,
        correct_cnt / n,
        trunc_cnt / n,
        loop_cnt / n,
        total_gen / n,
    )
