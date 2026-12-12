"""Development run of the whole pipeline with small settings (integration check on the server).

Usage (from ``hw2/``)::

    python -m scripts.dev_pipeline [--quick]
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from models.pipeline import (
    attract_features,
    build_lists,
    catalog_table,
    exclusion_table,
    fit_sources,
    fusion_selection,
    group_metrics,
    list_topk,
    make_variant,
    order_values,
    part4_groups,
    popular_fallback,
    rank_world,
    reachable,
    recall_at,
    run_attractiveness,
    run_relevance,
    setup,
    source_table,
    train_ranker,
    user_models,
    user_pool,
)
from models.relevance_report import filter_by_stratum, label_free_check, report_fold_quality, threshold_sweep
from utils.config import PipelineConfig
from utils.evaluation import evaluate_topk, summary_table

logger = logging.getLogger("dev_pipeline")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def show(name: str, frame: pd.DataFrame) -> None:
    logger.info("%s\n%s", name, frame.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="few LightGCN epochs, small samples, short boosting")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    cfg = PipelineConfig()
    if args.quick:
        cfg = replace(
            cfg,
            lightgcn=replace(cfg.lightgcn, max_epochs=4),
            eval=replace(cfg.eval, select_users=5000, n_boot=200),
            relevance=replace(cfg.relevance, n_rounds=200, max_train_pairs=1_000_000),
            attract=replace(cfg.attract, n_rounds=200),
            ranker=replace(cfg.ranker, n_rounds=100),
            candidates=replace(cfg.candidates, rrf_k_grid=(20.0,), agg_k_grid=(5.0, 20.0)),
        )
    t0 = time.time()
    ctx = setup(cfg)
    for w in ("valid", "test"):
        show(f"exclusions {w}", exclusion_table(ctx.worlds[w]))
    fit_sources(ctx, recompute=args.recompute)
    lists = build_lists(ctx, recompute=args.recompute)
    logger.info("lists ready: %d pairs (%.0fs)", lists.n_pairs, time.time() - t0)
    sel = fusion_selection(ctx, lists, ctx.users["select"])
    show("fusion selection", sel)
    best = sel.sort_values(f"recall@{cfg.candidates.pool_size}", ascending=False).iloc[0]
    ctx.cfg = replace(cfg, candidates=replace(cfg.candidates, rrf_k=float(best["rrf_k"]), agg_k=float(best["agg_k"])))
    lists = build_lists(ctx)  # recompute base with the chosen rrf_k
    valid, test = ctx.worlds["valid"], ctx.worlds["test"]
    rep_users = ctx.users["valid_g2"][:: (4 if args.quick else 1)]
    show("sources", source_table(ctx, lists, rep_users, valid, (50, 200, 500)))
    rel = run_relevance(ctx, lists, recompute=args.recompute)
    keep = rel.keep
    logger.info("tau %.4f, kept %.3f", rel.tau, keep.mean())
    show("fold metrics", rel.fold_metrics)
    show("by stratum", filter_by_stratum(rel.labels, keep, rel.strata))
    show("label free", label_free_check(lists.pairs, keep, rel.thresholds))
    show(
        "report fold",
        pd.Series(
            report_fold_quality(rel.labels, rel.p_rel, rel.fold == cfg.relevance.report_fold, rel.tau)
        ).to_frame(),
    )
    show(
        "sweep", threshold_sweep(rel.p_rel, rel.labels, lists.indptr, np.quantile(rel.p_rel, [0.1, 0.2, 0.3, 0.5, 0.7]))
    )
    pairs = lists.pairs
    pairs["p_rel"] = rel.p_rel
    base = pairs["base"].to_numpy()
    agg_k = ctx.cfg.candidates.agg_k
    m = ctx.cfg.candidates.pool_size
    for label, k_mask in (("unfiltered", None), ("filtered", keep)):
        cand, _ = user_pool(ctx, valid, rep_users, lists, order_values(lists, base, k_mask, agg_k), k_mask, 500)
        rec = recall_at(cand, valid, rep_users, (50, 100, 200, 500))
        reach = reachable(ctx, valid, rep_users, lists, k_mask)
        logger.info(
            "%s pool: %s; uncut size mean %.0f, reachable %.4f",
            label,
            {k: round(float(v.mean()), 4) for k, v in rec.items()},
            reach["candidates"].mean(),
            reach["reachable_recall"].mean(),
        )
    att = run_attractiveness(ctx, lists)
    logger.info("attractiveness top features\n%s", att.model.importance().head(15).round(1).to_string())
    groups = part4_groups(ctx, lists, keep, "valid", rep_users)
    logger.info("part4 counts %s", {k: v for k, v in groups["counts"].items() if k != "size_hist"})
    table, _ = group_metrics(
        groups["rows"],
        {"relevance": rel.p_rel, "attractiveness": att.attr, "base": base},
        cfg.eval.random_orders,
        cfg.eval.n_boot,
        cfg.eval.seed,
    )
    show("part 4", table)
    models = user_models(ctx)
    test_users = ctx.users["test"][:: (8 if args.quick else 1)]
    fallback = popular_fallback(ctx, test, test_users)
    results, topks = {}, {}
    topks["popular"] = fallback[:, : cfg.eval.k]
    for label, k_mask in (("i2i unfiltered, base", None), ("i2i filtered, base", keep)):
        topks[label], _ = list_topk(
            ctx, test, test_users, lists, order_values(lists, base, k_mask, agg_k), k_mask, fallback
        )
    topks["i2i filtered, relevance"], _ = list_topk(
        ctx, test, test_users, lists, order_values(lists, rel.p_rel, keep, agg_k), keep, fallback
    )
    topks["i2i filtered, attractiveness"], _ = list_topk(
        ctx, test, test_users, lists, order_values(lists, att.attr, keep, agg_k), keep, fallback
    )
    for label, k_mask in (("GBDT filtered", keep), ("GBDT unfiltered", None)):
        variant = make_variant(ctx, lists, label, k_mask, rel.p_rel, att.attr)
        model, summary = train_ranker(ctx, lists, variant, models)
        show(f"ranker {label}", summary)
        logger.info("ranker importance\n%s", model.importance().head(15).round(1).to_string())
        out = rank_world(ctx, "test", test_users, lists, variant, models, model, fallback)
        topks[label] = out["topk"]
        logger.info("%s pool recall@%d %.4f, padded users %d", label, m, out["pool_recall"].mean(), out["n_padded"])
    for name, top in topks.items():
        results[name] = evaluate_topk(top, test, test_users)
    show("final (dev)", summary_table(results, topks, ctx.data.n_items, n_boot=cfg.eval.n_boot, seed=cfg.eval.seed))
    show("catalog", catalog_table(ctx.data.n_items, ctx.stats.likes, lists, keep, test, test_users))
    logger.info("features used by attractiveness: %s", attract_features(pairs))
    logger.info("total %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
