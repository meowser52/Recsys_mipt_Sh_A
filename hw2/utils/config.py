"""Experiment configuration: one frozen dataclass per pipeline stage.

The main hyperparameters live here; the notebook prints the full config and every module
receives only its own section. A few feature-smoothing and sampling constants are set where
they are used (models/pair_features.py, models/ranker.py, models/lightgcn.py,
models/text_signals.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "AttractConfig",
    "CandidatesConfig",
    "ColikeConfig",
    "ContentConfig",
    "EvalConfig",
    "IALSConfig",
    "LightGCNConfig",
    "PathsConfig",
    "PipelineConfig",
    "RankerConfig",
    "RelevanceConfig",
    "SplitConfig",
]


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: str = "data/raw/zen_dataset"
    processed_dir: str = "data/processed"
    cache_dir: str = "data/cache"
    results_dir: str = "results"
    encoder_dir: str = "intfloat/multilingual-e5-base"  # HF id or local snapshot path


@dataclass(frozen=True)
class SplitConfig:
    history_frac: float = 0.70  # H: lists, CF models, statistics
    attract_frac: float = 0.15  # A: labels (G1 -> attractiveness, G2 -> ranker); the rest is V
    ranker_user_frac: float = 0.5  # share of users in G2
    seed: int = 42


@dataclass(frozen=True)
class ColikeConfig:
    """Item-based kNN on H likes: cosine with shrinkage."""

    shrink: float = 10.0
    block: int = 1024


@dataclass(frozen=True)
class IALSConfig:
    factors: int = 128
    alpha: float = 10.0
    l2: float = 1.0
    n_iters: int = 15
    cg_steps: int = 3
    init_std: float = 0.01
    seed: int = 42


@dataclass(frozen=True)
class LightGCNConfig:
    dim: int = 64
    n_layers: int = 3
    # lr sweep on V likes of the selection sample S (scripts/dev_lightgcn.py, 10 epochs, Recall@50):
    # 1e-3 -> 0.075, 3e-3 -> 0.121, 1e-2 -> 0.170 (still rising), 3e-2 -> 0.165 (plateau)
    lr: float = 1e-2
    l2: float = 1e-4
    batch_size: int = 16384
    max_epochs: int = 60
    patience: int = 4  # evaluations without improvement of the validation Recall@50
    eval_every: int = 2
    dislike_neg_share: float = 0.0  # share of negatives drawn from the user's own H dislikes
    seed: int = 42


@dataclass(frozen=True)
class ContentConfig:
    max_chars: int = 3000  # body characters used by TF-IDF and the encoder
    encoder_max_length: int = 512
    title_max_length: int = 64
    batch_size: int = 64
    tfidf_min_df: int = 3
    tfidf_max_df: float = 0.3
    title_min_df: int = 2


@dataclass(frozen=True)
class CandidatesConfig:
    """i2i lists and the user candidate pool.

    The per-anchor *base* order is reciprocal-rank fusion of the sources,
    ``sum_s 1 / (rrf_k + rank_s + 1)``. A user's candidates are scored by their positions
    in the lists of the known likes, ``sum_a 1 / (agg_k + pos(a, c))`` (the same rule for
    the base, relevance and attractiveness orders); the top ``pool_size`` form the pool.
    ``rrf_k`` and ``agg_k`` are chosen on validation users of G1 from the grids.
    """

    k_per_source: int = 50
    sources: tuple = ("colike", "ials", "lightgcn", "content")
    rrf_k: float = 20.0
    agg_k: float = 10.0
    rrf_k_grid: tuple = (5.0, 20.0, 60.0)
    agg_k_grid: tuple = (1.0, 5.0, 20.0, 60.0)
    pool_size: int = 200  # M: the same M for part 3 and for the ranker pool
    pool_size_grid: tuple = (50, 100, 200, 300, 500, 1000)
    max_block_users: int = 1024
    max_block_triples: int = 15_000_000  # (user, anchor, candidate) triples per GPU block


@dataclass(frozen=True)
class RelevanceConfig:
    n_random_pairs: int = 2_000_000  # null distribution of the teacher similarities
    pos_quantile: float = 0.99  # related: both similarities above this random-pair quantile
    neg_quantile: float = 0.90  # unrelated: both below this quantile
    min_text_chars: int = 200  # pairs with a shorter article (title + body) stay unlabelled
    n_folds: int = 5  # cross-fitting folds over unordered pairs {a, c}
    report_fold: int = 4  # fold kept out of the threshold choice (reported in part 3)
    max_train_pairs: int = 3_000_000
    monotone: tuple = (  # +1 constraints: more collaborative / title similarity never lowers p_rel
        "sim_colike",
        "sim_ials",
        "sim_lightgcn",
        "colike",
        "p_like_given_a",
        "cond_like",
        "lift",
        "jaccard",
        "tfidf_title",
        "e5_title",
    )
    params: dict = field(
        default_factory=lambda: {
            "max_depth": 8,
            "learning_rate": 0.1,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
    )
    n_rounds: int = 1000
    early_stopping: int = 50
    seed: int = 42


@dataclass(frozen=True)
class AttractConfig:
    max_anchors_per_user: int = 30  # caps heavy users when building (user, anchor, candidate) examples
    user_weight_cap: float = 200.0  # a user's rated candidates weigh at most this much in total
    holdout_user_frac: float = 0.1  # early stopping inside G1
    params: dict = field(
        default_factory=lambda: {
            "max_depth": 8,
            "learning_rate": 0.05,
            "min_child_weight": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
    )
    n_rounds: int = 2000
    early_stopping: int = 50
    seed: int = 42


@dataclass(frozen=True)
class RankerConfig:
    holdout_user_frac: float = 0.1  # G2 users for early stopping
    params: dict = field(
        default_factory=lambda: {
            "max_depth": 8,
            "learning_rate": 0.05,
            "min_child_weight": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "lambdarank_pair_method": "topk",
            "lambdarank_num_pair_per_sample": 16,
        }
    )
    n_rounds: int = 2000
    early_stopping: int = 50
    predict_block_users: int = 8192
    seed: int = 42


@dataclass(frozen=True)
class EvalConfig:
    k: int = 10
    n_boot: int = 2000  # bootstrap resamples of users (paired across variants)
    select_users: int = 20_000  # validation users of G1 used for hyperparameter selection
    random_orders: int = 20  # random permutations for the random-order reference in part 4
    seed: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    colike: ColikeConfig = field(default_factory=ColikeConfig)
    ials: IALSConfig = field(default_factory=IALSConfig)
    lightgcn: LightGCNConfig = field(default_factory=LightGCNConfig)
    content: ContentConfig = field(default_factory=ContentConfig)
    candidates: CandidatesConfig = field(default_factory=CandidatesConfig)
    relevance: RelevanceConfig = field(default_factory=RelevanceConfig)
    attract: AttractConfig = field(default_factory=AttractConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 42
    device: str = "cuda"
