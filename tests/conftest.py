from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _fixture import build_fixture  # noqa: E402


@pytest.fixture(scope="session")
def fixture_template(tmp_path_factory) -> Path:
    """A LightRAG working dir built once per session; copy it before writing."""
    path = tmp_path_factory.mktemp("template") / "rag_storage"

    async def build() -> None:
        rag = await build_fixture(path)
        await rag.finalize_storages()

    asyncio.run(build())
    return path


@pytest.fixture
def working_dir(fixture_template, tmp_path) -> Path:
    dest = tmp_path / "rag_storage"
    shutil.copytree(fixture_template, dest, ignore=shutil.ignore_patterns("*.lock"))
    return dest
