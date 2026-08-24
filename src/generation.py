from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models import MinimalSource

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 256
MAX_CONTENT_CHARS = 12000

SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase. "
    "Use only the excerpts provided. "
    "If they do not contain the answer, say so plainly. "
    "Be concise: two or three sentences."
)


def read_source(source: MinimalSource) -> str:
    """Read back the text a source points at, from the corpus"""
    try:
        text = Path(source.file_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    return text[source.first_character_index : source.last_character_index]


def build_prompt(
    question: str,
    sources: list[MinimalSource],
    max_chars: int = MAX_CONTENT_CHARS,
) -> str:
    """Lay the retrieved pieces out above the question"""
    pieces: list[str] = []
    used: int = 0
    for number, source in enumerate(sources, start=1):
        text = read_source(source).strip()
        if not text:
            continue
        if used + len(text) > max_chars:
            break
        pieces.append(f"[{number}] {source.file_path}\n{text}")
        used += len(text)

    if not pieces:
        return f"Question: {question}"
    return "\n\n".join(pieces) + f"\n\nQuestion: {question}"


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    """Load the tokenizer and the model once, and keep them"""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    # Evaluation Mode
    model.eval()
    return tokenizer, model


def generate(question: str, sources: list[MinimalSource]) -> str:
    tokenizer, model = load_model()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, sources)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
