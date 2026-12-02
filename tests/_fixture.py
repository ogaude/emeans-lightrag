"""Offline LightRAG fixture: a small knowledge graph with known spelling variants.

The embedding is a deterministic hashed character-trigram bag, so two names
that differ by spacing, case or a suffix get similar vectors without any model.
No LLM is called: the graph is written with ``ainsert_custom_kg``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

EMBED_DIM = 256

# (canonical, variants, type, chunk ids of canonical). Variants get one chunk each.
DUPLICATES = [
    ("OpenAI", ["Open AI", "OpenAI Inc"], "ORGANIZATION"),
    ("Marie Curie", ["Marie Curie-Sklodowska", "Mme Marie Curie"], "PERSON"),
    ("Paris", ["PARIS"], "LOCATION"),
    ("Large Language Model", ["Large Language Models"], "CONCEPT"),
]
DISTINCT = [
    ("Berlin", "LOCATION"),
    ("Albert Einstein", "PERSON"),
    ("Graph Database", "CONCEPT"),
    ("Mistral AI", "ORGANIZATION"),
    ("Tokyo", "LOCATION"),
    ("Neural Network", "CONCEPT"),
]
# Same surface name family, different type: must not merge without --cross-type.
CROSS_TYPE = [("Jaguar", "ANIMAL"), ("Jaguar Cars", "ORGANIZATION")]


def _trigrams(text: str) -> list[str]:
    t = f"  {text.lower()}  "
    return [t[i : i + 3] for i in range(len(t) - 2)]


def embed_texts(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        # Only the name (first line of LightRAG's entity vector content) is embedded,
        # so the fixture's similarity is a pure name similarity.
        name = text.split("\n", 1)[0]
        for g in _trigrams(name):
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            out[row, h % EMBED_DIM] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(out[row])
        if n:
            out[row] /= n
    return out


async def _embed(texts: list[str], **_kwargs) -> np.ndarray:
    return embed_texts(texts)


async def _no_llm(*_args, **_kwargs) -> str:
    raise RuntimeError("the fixture never calls the LLM")


def make_embedding_func():
    from lightrag.utils import EmbeddingFunc

    return EmbeddingFunc(embedding_dim=EMBED_DIM, max_token_size=8192, func=_embed)


def make_wide_embedding_func():
    """Same similarities in another dimension (2x), standing in for a second embedding model."""
    from lightrag.utils import EmbeddingFunc

    async def wide(texts, **kw):
        v = await _embed(texts, **kw)
        return np.concatenate([v, v], axis=1)

    return EmbeddingFunc(embedding_dim=2 * EMBED_DIM, max_token_size=8192, func=wide)


def make_rag(working_dir: str | Path):
    from lightrag import LightRAG

    return LightRAG(
        working_dir=str(working_dir),
        llm_model_func=_no_llm,
        embedding_func=make_embedding_func(),
    )


def custom_kg() -> dict:
    chunks, entities, relations = [], [], []
    n_chunk = 0

    def chunk(text: str) -> str:
        nonlocal n_chunk
        n_chunk += 1
        cid = f"chunk-{n_chunk:03d}"
        chunks.append({"content": text, "source_id": cid, "file_path": "fixture.txt"})
        return cid

    for canonical, variants, etype in DUPLICATES:
        canon_chunks = [chunk(f"{canonical} is mentioned here ({i}).") for i in range(3)]
        entities.append(
            {
                "entity_name": canonical,
                "entity_type": etype,
                "description": f"{canonical} description.",
                "source_id": canon_chunks[0],
            }
        )
        # Relations add chunk references to the canonical name (3 chunks in total),
        # so the target choice "most chunk references" picks it.
        for cid in canon_chunks[1:]:
            relations.append(
                {
                    "src_id": canonical,
                    "tgt_id": "Tokyo",
                    "description": f"{canonical} and Tokyo.",
                    "keywords": "fixture",
                    "weight": 1.0,
                    "source_id": cid,
                }
            )
        for v in variants:
            cid = chunk(f"{v} is mentioned once.")
            entities.append(
                {"entity_name": v, "entity_type": etype, "description": f"{v} description.", "source_id": cid}
            )
            # A relation on the variant, so a merge has an edge to redirect.
            relations.append(
                {
                    "src_id": v,
                    "tgt_id": "Berlin",
                    "description": f"{v} relates to Berlin.",
                    "keywords": "fixture",
                    "weight": 1.0,
                    "source_id": cid,
                }
            )
    for name, etype in DISTINCT + CROSS_TYPE:
        cid = chunk(f"{name} appears here.")
        entities.append(
            {"entity_name": name, "entity_type": etype, "description": f"{name} description.", "source_id": cid}
        )
    return {"chunks": chunks, "entities": entities, "relationships": relations}


async def build_fixture(working_dir: str | Path):
    """Create the fixture working dir and return an initialized LightRAG."""
    rag = make_rag(working_dir)
    await rag.initialize_storages()
    await rag.ainsert_custom_kg(custom_kg())
    return rag
