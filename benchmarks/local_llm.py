"""LLM and embedding functions for the benchmarks: two local llama.cpp servers.

    llama-server -m Qwen3.5-9B-Q8_0.gguf --port 8181 ...      # chat (entity extraction, answers)
    llama-server -m bge-m3-f16.gguf --embedding --port 8182   # embeddings (1024-d)

Override with BENCH_LLM_URL / BENCH_LLM_MODEL / BENCH_EMBED_URL / BENCH_EMBED_MODEL / BENCH_EMBED_DIM.
``make_embedding_func`` is also what ``emeans-lightrag dedup --apply --embedding-func local_llm:make_embedding_func``
loads (with ``PYTHONPATH=benchmarks``).
"""

from __future__ import annotations

import os
from functools import partial

from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

LLM_URL = os.getenv("BENCH_LLM_URL", "http://127.0.0.1:8181/v1")
LLM_MODEL = os.getenv("BENCH_LLM_MODEL", "qwen3.5-9b")
EMBED_URL = os.getenv("BENCH_EMBED_URL", "http://127.0.0.1:8182/v1")
EMBED_MODEL = os.getenv("BENCH_EMBED_MODEL", "bge-m3")
EMBED_DIM = int(os.getenv("BENCH_EMBED_DIM", "1024"))
# Cap per call: Qwen3.5-9B sometimes degenerates into repeated records on LaTeX-heavy
# chunks (one call reached 12 445 tokens). p90 of extraction outputs is ~5k tokens,
# so the cap truncates the tail of ~10 % of extraction outputs; truncated last
# records are dropped by LightRAG's parser.
MAX_TOKENS = int(os.getenv("BENCH_LLM_MAX_TOKENS", "4096"))


async def llm_model_func(prompt, system_prompt=None, history_messages=None, keyword_extraction=False, **kwargs) -> str:
    kwargs.pop("hashing_kv", None)
    kwargs.setdefault("max_tokens", MAX_TOKENS)
    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key="local",
        base_url=LLM_URL,
        **kwargs,
    )


def make_embedding_func() -> EmbeddingFunc:
    return EmbeddingFunc(
        embedding_dim=EMBED_DIM,
        max_token_size=8192,
        func=partial(openai_embed.func, model=EMBED_MODEL, base_url=EMBED_URL, api_key="local"),
    )
