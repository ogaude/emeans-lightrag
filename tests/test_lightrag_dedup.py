"""End to end on a real LightRAG working dir (file backends, no LLM, no network)."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from _fixture import CROSS_TYPE, DUPLICATES, make_rag

from emeans_lightrag import DedupConfig, DedupPlan, apply_plan, collect_entities, plan_dedup
from emeans_lightrag.cli import main
from emeans_lightrag.entity_dedup import embed_names

THRESHOLD = 0.58  # the fixture's weakest true pair is ~0.60 (hashed trigrams of the name)
EXPECTED = {canonical: sorted(variants) for canonical, variants, _ in DUPLICATES}
# Compared as member sets: lightrag-hku 1.4.x does not count relation chunks for an
# entity in ainsert_custom_kg, so chunk counts can tie and the target differs by
# version (the target rule itself is unit-tested in test_blocking.py).
EXPECTED_MEMBERS = {frozenset([c, *v]) for c, v in EXPECTED.items()}


def members(groups):
    return {frozenset([g.target, *g.sources]) for g in groups}


async def _open(working_dir):
    rag = make_rag(working_dir)
    await rag.initialize_storages()
    return rag


async def test_collect_reads_types_counts_and_vectors(working_dir):
    rag = await _open(working_dir)
    try:
        records, vectors, missing = await collect_entities(rag, batch_size=4)  # several batches
    finally:
        await rag.finalize_storages()
    by_name = {r.name: r for r in records}
    assert missing == []
    assert vectors.shape == (len(records), 256)
    assert by_name["Jaguar"].entity_type == "ANIMAL"
    assert by_name["OpenAI"].chunk_count >= by_name["Open AI"].chunk_count >= 1


@pytest.mark.parametrize("cluster_size", [1000, 3])  # one cluster (exhaustive) and real blocking
async def test_plan_finds_exactly_the_planted_groups(working_dir, cluster_size):
    rag = await _open(working_dir)
    try:
        plan = await plan_dedup(
            rag, DedupConfig(threshold=THRESHOLD, cluster_size=cluster_size, neighbor_clusters=2, backend="numpy")
        )
    finally:
        await rag.finalize_storages()
    assert members(plan.groups) == EXPECTED_MEMBERS
    jaguars = {name for name, _ in CROSS_TYPE}
    assert not any(jaguars & {g.target, *g.sources} for g in plan.groups)


async def test_cross_type_merges_jaguars(working_dir):
    rag = await _open(working_dir)
    try:
        plan = await plan_dedup(rag, DedupConfig(threshold=0.5, k=1, cross_type=True, backend="numpy"))
    finally:
        await rag.finalize_storages()
    assert any({"Jaguar", "Jaguar Cars"} <= {g.target, *g.sources} for g in plan.groups)


@pytest.mark.parametrize(
    "mode_args",
    [
        ["--vectors", "stored"],
        ["--embedding-func", "_fixture:make_embedding_func"],
        ["--name-embedding-func", "_fixture:make_wide_embedding_func"],
    ],
    ids=["stored-vectors-no-embedding", "name-vectors", "names-other-model-other-dim"],
)
def test_cli_dry_run_changes_nothing(working_dir, tmp_path, capsys, mode_args):
    before = (working_dir / "graph_chunk_entity_relation.graphml").read_bytes()
    out, csv = tmp_path / "plan.json", tmp_path / "plan.csv"
    code = main(
        [
            "dedup",
            "--working-dir",
            str(working_dir),
            "--threshold",
            str(THRESHOLD),
            "--backend",
            "numpy",
            "--cluster-size",
            "3",
            "--out",
            str(out),
            "--csv",
            str(csv),
            *mode_args,
        ]
    )
    assert code == 0
    assert "dry run" in capsys.readouterr().out
    assert (working_dir / "graph_chunk_entity_relation.graphml").read_bytes() == before
    data = json.loads(out.read_text())
    assert data["n_merges"] == sum(len(v) for v in EXPECTED.values())
    assert data["config"]["vectors"] == ("stored" if "stored" in mode_args else "names")


async def test_name_embeddings_are_cached(tmp_path):
    from _fixture import embed_texts

    calls = []

    async def embed(texts):
        calls.append(len(texts))
        return embed_texts(texts)

    cache = tmp_path / "names.npz"
    first = await embed_names(embed, ["OpenAI", "Open AI"], batch_size=1, cache_path=cache)
    second = await embed_names(embed, ["Open AI", "OpenAI", "Paris"], cache_path=cache)
    assert calls == [1, 1, 1]  # two names in batches of one, then only the new name
    assert np.allclose(second[1], first[0]) and np.allclose(second[0], first[1])


def test_apply_merges_and_resumes(working_dir, tmp_path):
    plan_path, log = tmp_path / "plan.json", tmp_path / "log.jsonl"
    assert (
        main(
            [
                "dedup",
                "--working-dir",
                str(working_dir),
                "--threshold",
                str(THRESHOLD),
                "--backend",
                "numpy",
                "--out",
                str(plan_path),
                "--embedding-func",
                "_fixture:make_embedding_func",
            ]
        )
        == 0
    )
    plan = DedupPlan.read_json(plan_path)

    # Simulate an interrupted run: apply only the first group, through the library.
    first = DedupPlan.read_json(plan_path)
    first.groups = first.groups[:1]

    async def apply_first():
        rag = await _open(working_dir)
        try:
            return await apply_plan(rag, first, log)
        finally:
            await rag.finalize_storages()

    assert asyncio.run(apply_first())["done"] == 1

    # The CLI picks up the log and does the rest.
    assert (
        main(
            [
                "dedup",
                "--working-dir",
                str(working_dir),
                "--apply",
                "--from-report",
                str(plan_path),
                "--log",
                str(log),
                "--embedding-func",
                "_fixture:make_embedding_func",
            ]
        )
        == 0
    )
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["status"] for e in entries] == ["done"] * len(plan.groups)
    assert len({e["group_id"] for e in entries}) == len(plan.groups)

    async def check():
        rag = await _open(working_dir)
        try:
            graph = rag.chunk_entity_relation_graph
            for g in plan.groups:
                assert await graph.has_node(g.target)
                for s in g.sources:
                    assert not await graph.has_node(s)
            # The variants' edges to Berlin now hang off the targets.
            assert await graph.has_edge("OpenAI", "Berlin") or await graph.has_edge("Berlin", "OpenAI")
            # A third run is a no-op.
            return await apply_plan(rag, plan, log)
        finally:
            await rag.finalize_storages()

    counts = asyncio.run(check())
    assert counts["already_done"] == len(plan.groups) and counts["done"] == 0


async def test_apply_skips_groups_whose_sources_are_gone(working_dir, tmp_path):
    rag = await _open(working_dir)
    try:
        plan = await plan_dedup(rag, DedupConfig(threshold=THRESHOLD, k=1, backend="numpy"))
        paris = next(g for g in plan.groups if "Paris" in {g.target, *g.sources})
        for source in paris.sources:
            await rag.adelete_by_entity(source)
        plan.groups = [paris]
        counts = await apply_plan(rag, plan, tmp_path / "log.jsonl")
    finally:
        await rag.finalize_storages()
    assert counts["skipped"] == 1
