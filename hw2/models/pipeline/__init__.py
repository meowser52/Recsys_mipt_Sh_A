"""Stage functions that glue the experiment together (called from ``experiments.ipynb``)."""

from models.pipeline.attract_stage import (
    AttractStage,
    attract_features,
    group_metrics,
    part4_groups,
    run_attractiveness,
)
from models.pipeline.context import Context, build_lists, fit_sources, part_sizes, setup, with_candidates
from models.pipeline.lists_stage import (
    fusion_selection,
    list_topk,
    order_values,
    pad_with,
    popular_fallback,
    position_values,
    reachable,
    recall_at,
    source_table,
    user_pool,
    world_popular,
)
from models.pipeline.ranker_stage import PoolVariant, make_variant, rank_world, train_ranker, user_models, variant_frame
from models.pipeline.relevance_stage import RelevanceStage, run_relevance
from models.pipeline.report import catalog_table, exclusion_table, holm, step_table

__all__ = [
    "AttractStage",
    "Context",
    "PoolVariant",
    "RelevanceStage",
    "attract_features",
    "build_lists",
    "catalog_table",
    "exclusion_table",
    "fit_sources",
    "fusion_selection",
    "group_metrics",
    "holm",
    "list_topk",
    "make_variant",
    "order_values",
    "pad_with",
    "part4_groups",
    "part_sizes",
    "popular_fallback",
    "position_values",
    "rank_world",
    "reachable",
    "recall_at",
    "run_attractiveness",
    "run_relevance",
    "setup",
    "source_table",
    "step_table",
    "train_ranker",
    "user_models",
    "user_pool",
    "variant_frame",
    "with_candidates",
    "world_popular",
]
