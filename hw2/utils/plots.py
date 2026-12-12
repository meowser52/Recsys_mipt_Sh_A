"""Small matplotlib helpers for the notebook figures."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "plot_gbdt_history",
    "plot_history_lengths",
    "plot_item_popularity",
    "plot_lightgcn_history",
    "plot_null_distribution",
    "plot_position_deciles",
    "plot_rating_distribution",
    "plot_recall_curves",
]


def plot_rating_distribution(ax: plt.Axes, inter: pd.DataFrame) -> None:
    counts = inter.groupby(["is_test", "rating"]).size().unstack("rating")
    counts.index = ["train" if not t else "test" for t in counts.index]
    counts.columns = ["0 (не понравилось)", "1 (лайк)"]
    (counts / 1e6).plot.bar(ax=ax, rot=0)
    for i, (_, row) in enumerate(counts.iterrows()):
        ax.text(i, row.sum() / 1e6 * 0.02 + row.iloc[0] / 1e6, f"лайков {row.iloc[1] / row.sum():.1%}", ha="center")
    ax.set_ylabel("оценок, млн")
    ax.set_title("Распределение оценок")


def plot_history_lengths(ax: plt.Axes, inter: pd.DataFrame, n_users: int) -> None:
    train = inter[~inter["is_test"]]
    rated = np.bincount(train["user"].to_numpy(), minlength=n_users)
    liked = np.bincount(train["user"].to_numpy(), weights=train["rating"].to_numpy(), minlength=n_users)
    bins = np.logspace(0, np.log10(max(rated.max(), 10)), 50)
    ax.hist(rated[rated > 0], bins=bins, alpha=0.6, label="оценок в train")
    ax.hist(liked[liked > 0], bins=bins, alpha=0.6, label="лайков в train")
    ax.set_xscale("log")
    ax.set_xlabel("длина истории пользователя")
    ax.set_ylabel("пользователей")
    ax.set_title(f"Длины историй (медиана оценок {np.median(rated):.0f}, лайков {np.median(liked):.0f})")
    ax.legend()


def plot_item_popularity(ax: plt.Axes, inter: pd.DataFrame, n_items: int) -> None:
    train = inter[~inter["is_test"]]
    rated = np.sort(np.bincount(train["item"].to_numpy(), minlength=n_items))[::-1]
    liked = np.sort(np.bincount(train["item"].to_numpy(), weights=train["rating"].to_numpy(), minlength=n_items))[::-1]
    rank = np.arange(1, n_items + 1)
    ax.loglog(rank, rated, label="оценок")
    ax.loglog(rank, np.maximum(liked, 0.5), label="лайков")
    top = liked[: n_items // 100].sum() / liked.sum()
    ax.set_xlabel("ранг статьи")
    ax.set_ylabel("взаимодействий в train")
    ax.set_title(f"Популярность статей (топ-1% собирает {top:.0%} лайков)")
    ax.legend()


def plot_position_deciles(ax: plt.Axes, deciles: pd.DataFrame) -> None:
    deciles.plot(ax=ax, marker="o")
    ax.set_xlabel("дециль позиции в словаре оценок пользователя")
    ax.set_ylabel("доля лайков")
    ax.set_title("Доля лайков по позиции в словаре")


def plot_lightgcn_history(ax: plt.Axes, history: Sequence) -> None:
    hist = pd.DataFrame(list(history), columns=["epoch", "loss", "recall"])
    ax.plot(hist["epoch"], hist["loss"], color="tab:blue", label="BPR loss")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("loss", color="tab:blue")
    ax2 = ax.twinx()
    ok = hist["recall"].notna()
    label = "Recall@50 (V, выборка S)"
    ax2.plot(hist.loc[ok, "epoch"], hist.loc[ok, "recall"], color="tab:red", marker="o", label=label)
    ax2.set_ylabel("Recall@50 на V (выборка S)", color="tab:red")
    ax.set_title("LightGCN: обучение и ранняя остановка")


def plot_null_distribution(
    axes: Sequence[plt.Axes], null: Mapping[str, np.ndarray], pos: Mapping[str, float], neg: Mapping[str, float]
) -> None:
    for ax, (name, values) in zip(axes, null.items(), strict=True):
        ax.hist(values, bins=100, color="gray", alpha=0.7)
        ax.axvline(neg[name], color="tab:blue", label=f"q_neg = {neg[name]:.3f}")
        ax.axvline(pos[name], color="tab:red", label=f"q_pos = {pos[name]:.3f}")
        ax.set_yscale("log")
        ax.set_title(f"{name}: случайные пары")
        ax.legend()


def plot_recall_curves(ax: plt.Axes, curves: Dict[str, Dict[int, float]]) -> None:
    for name, curve in curves.items():
        m = sorted(curve)
        ax.plot(m, [curve[x] for x in m], marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("M (размер пула)")
    ax.set_ylabel("Recall@M")
    ax.set_title("Полнота пула кандидатов")
    ax.legend()


def plot_gbdt_history(ax: plt.Axes, history: Dict[str, Dict[str, list]], title: str) -> None:
    for split, metrics in history.items():
        for metric, values in metrics.items():
            ax.plot(values, label=f"{split} {metric}")
    ax.set_xlabel("итерация бустинга")
    ax.set_title(title)
    ax.legend()
