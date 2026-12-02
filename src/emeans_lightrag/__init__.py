"""e-means for LightRAG: entity deduplication and a diversity reranker."""

from ._backend import BACKENDS, ClusterResult, cluster, gpu_available, resolve_backend
from .entity_dedup import (
    DedupConfig,
    DedupPlan,
    EntityRecord,
    MergeGroup,
    apply_plan,
    blocking_recall,
    collect_entities,
    plan_dedup,
    plan_from_vectors,
)
from .reranker import EmeansDiversityReranker

__version__ = "0.1.0.dev0"

__all__ = [
    "BACKENDS",
    "ClusterResult",
    "DedupConfig",
    "DedupPlan",
    "EmeansDiversityReranker",
    "EntityRecord",
    "MergeGroup",
    "apply_plan",
    "blocking_recall",
    "cluster",
    "collect_entities",
    "gpu_available",
    "plan_dedup",
    "plan_from_vectors",
    "resolve_backend",
]
