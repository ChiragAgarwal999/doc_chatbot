import importlib.util
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_LOCAL_MODEL = os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEFAULT_MAX_CONTEXT_TOKENS = int(os.getenv("LOCAL_LLM_MAX_CONTEXT_TOKENS", "1800"))
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("LOCAL_LLM_MAX_NEW_TOKENS", "512"))
NOT_FOUND_REPLY = "I don't know based on the provided document."


def _get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_dtype(device):
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.bfloat16


def _load_pretrained_with_dtype(model_name, dtype, extra_kwargs):
    """Pass `dtype` on modern transformers and fall back to `torch_dtype` on older versions."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **extra_kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **extra_kwargs)


def load_local_llm(model_name=None):
    """Load an open-weight Hugging Face causal LLM locally with no API key required."""
    selected_model = model_name or DEFAULT_LOCAL_MODEL
    device = _get_device()
    dtype = _get_dtype(device)

    tokenizer = AutoTokenizer.from_pretrained(selected_model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {}
    if importlib.util.find_spec("accelerate") is not None:
        load_kwargs["low_cpu_mem_usage"] = True

    model = _load_pretrained_with_dtype(selected_model, dtype, load_kwargs)
    model.to(device)
    model.eval()
    return tokenizer, model, device, selected_model


def _build_context(context_chunks, tokenizer, max_context_tokens):
    """Pack top-ranked chunks up to the token budget without overflowing the model."""
    if not context_chunks:
        return ""

    selected_blocks = []
    used_tokens = 0

    for idx, chunk in enumerate(context_chunks, 1):
        block = f"Context {idx}:\n{str(chunk).strip()}"
        block_tokens = len(tokenizer.encode(block, add_special_tokens=False))

        if used_tokens + block_tokens > max_context_tokens:
            if not selected_blocks:
                # Guarantee at least a truncated slice of the highest-ranked chunk.
                encoded = tokenizer.encode(block, add_special_tokens=False)[:max_context_tokens]
                selected_blocks.append(tokenizer.decode(encoded, skip_special_tokens=True))
            break

        selected_blocks.append(block)
        used_tokens += block_tokens

    return "\n\n".join(selected_blocks)


def _strip_thinking_tags(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def generate_answer(
    question,
    context_chunks,
    tokenizer,
    model,
    device=None,
    max_context_tokens=None,
    max_new_tokens=None,
):
    """Generate a grounded answer from retrieved document chunks using the local LLM."""
    if device is None:
        device = next(model.parameters()).device
    if max_context_tokens is None:
        max_context_tokens = DEFAULT_MAX_CONTEXT_TOKENS
    if max_new_tokens is None:
        max_new_tokens = DEFAULT_MAX_NEW_TOKENS

    combined_context = _build_context(context_chunks, tokenizer, max_context_tokens)
    if not combined_context.strip():
        return NOT_FOUND_REPLY

    messages = [
        {
            "role": "system",
            "content": (
                "You are an accurate document QA assistant. Answer the user's question using ONLY "
                "facts explicitly stated in the provided document context. "
                "Do NOT use external knowledge, do NOT add outside definitions, and do NOT make assumptions. "
                "Be specific: cite exact names, model names, skills, numbers, and dates from the context. "
                "Use short headings or bullet points when helpful. "
                f'If the answer cannot be found in the context, reply exactly with: "{NOT_FOUND_REPLY}"'
            ),
        },
        {
            "role": "user",
            "content": (
                f"DOCUMENT CONTEXT:\n{combined_context}\n\n"
                f"USER QUESTION:\n{question}\n\n"
                "Answer:"
            ),
        },
    ]

    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
    # Disable reasoning blocks when a Qwen3 model is configured via LOCAL_LLM_MODEL.
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            enable_thinking=False,
            **template_kwargs,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(messages, **template_kwargs)

    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][input_length:]
    raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return _strip_thinking_tags(raw_answer)
