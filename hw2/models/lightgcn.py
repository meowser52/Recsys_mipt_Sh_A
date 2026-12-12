"""LightGCN (He et al., SIGIR 2020) on the user-item graph of H likes.

Embeddings are propagated over the symmetrically normalised bipartite adjacency
``D^-1/2 A D^-1/2`` without weights or non-linearities; the final representation is the
mean over layers 0..L. Training: BPR with one negative per positive. Negatives are uniform
over items, optionally partly drawn from the user's own H dislikes (explicit negatives of
the Zen data). Early stopping on Recall@50 of V likes for a fixed user sample.
"""

from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch

from models.base import EmbeddingSource, HistoryData, register_source
from utils.gpu_ops import csr_to_torch, dense_rows, iter_blocks

logger = logging.getLogger(__name__)

__all__ = ["LightGCNSource", "normalized_adjacency"]


def normalized_adjacency(likes: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    """Sparse CSR ``D^-1/2 A D^-1/2`` of the bipartite graph (users first, then items)."""
    n_users, n_items = likes.shape
    coo = likes.tocoo()
    rows = np.concatenate([coo.row, coo.col + n_users])
    cols = np.concatenate([coo.col + n_users, coo.row])
    deg = np.bincount(rows, minlength=n_users + n_items).astype(np.float64)
    inv = np.zeros_like(deg)
    inv[deg > 0] = deg[deg > 0] ** -0.5
    vals = (inv[rows] * inv[cols]).astype(np.float32)
    adj = sp.csr_matrix((vals, (rows, cols)), shape=(n_users + n_items, n_users + n_items))
    adj.sort_indices()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_csr_tensor(
            torch.from_numpy(adj.indptr.astype(np.int64)),
            torch.from_numpy(adj.indices.astype(np.int64)),
            torch.from_numpy(adj.data),
            size=adj.shape,
        ).to(device)


@register_source("lightgcn")
class LightGCNSource(EmbeddingSource):
    def _propagate(self) -> torch.Tensor:
        layer = self.embedding.weight
        total = layer
        for _ in range(self.cfg.n_layers):
            layer = self.adj @ layer
            total = total + layer
        return total / (self.cfg.n_layers + 1)

    def _recall_at(self, data: HistoryData, users: np.ndarray, k: int = 50, block: int = 1024) -> float:
        recalls = []
        with torch.no_grad():
            final = self._propagate()
            u_emb, i_emb = final[: data.n_users], final[data.n_users :]
            for start, end in iter_blocks(len(users), block):
                batch = users[start:end]
                scores = u_emb[torch.from_numpy(batch).to(u_emb.device)] @ i_emb.T
                scores.masked_fill_(dense_rows(data.valid_exclude, batch, scores.device) > 0, -torch.inf)
                top = torch.topk(scores, k, dim=1).indices
                target = dense_rows(data.valid_likes, batch, scores.device)
                hits = target.gather(1, top).sum(1)
                recalls.append((hits / target.sum(1).clamp_min(1)).cpu().numpy())
        return float(np.concatenate(recalls).mean())

    def fit(self, data: HistoryData) -> "LightGCNSource":
        cfg = self.cfg
        device = torch.device(data.device)
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.n_users = data.n_users
        self.adj = normalized_adjacency(data.likes, device)
        self.embedding = torch.nn.Embedding(data.n_users + data.n_items, cfg.dim).to(device)
        torch.nn.init.normal_(self.embedding.weight, std=0.1)
        opt = torch.optim.Adam(self.embedding.parameters(), lr=cfg.lr)
        coo = data.likes.tocoo()
        pos_u = torch.from_numpy(coo.row.astype(np.int64)).to(device)
        pos_i = torch.from_numpy(coo.col.astype(np.int64)).to(device)
        dis = data.dislikes.tocsr()
        dis_ptr = torch.from_numpy(dis.indptr.astype(np.int64)).to(device)
        dis_idx = torch.from_numpy(dis.indices.astype(np.int64)).to(device)
        n_pos = len(pos_u)
        eval_users = np.flatnonzero(np.diff(data.valid_likes.indptr) > 0)
        eval_users = np.sort(rng.choice(eval_users, min(10000, len(eval_users)), replace=False))
        best, best_state, bad = -1.0, None, 0
        self.history = []  # (epoch, mean loss, valid Recall@50 or NaN)
        gen = torch.Generator(device=device).manual_seed(cfg.seed)
        for epoch in range(1, cfg.max_epochs + 1):
            start = time.time()
            perm = torch.randperm(n_pos, device=device, generator=gen)
            total_loss = 0.0
            for b in range(0, n_pos, cfg.batch_size):
                idx = perm[b : b + cfg.batch_size]
                u, i = pos_u[idx], pos_i[idx]
                j = torch.randint(0, data.n_items, (len(idx),), device=device, generator=gen)
                if cfg.dislike_neg_share > 0:
                    cnt = dis_ptr[u + 1] - dis_ptr[u]
                    use = (torch.rand(len(idx), device=device, generator=gen) < cfg.dislike_neg_share) & (cnt > 0)
                    pick = dis_ptr[u] + (torch.rand(len(idx), device=device, generator=gen) * cnt.clamp_min(1)).long()
                    j = torch.where(use, dis_idx[pick.clamp_max(len(dis_idx) - 1)], j)
                final = self._propagate()
                eu, ei, ej = final[u], final[self.n_users + i], final[self.n_users + j]
                loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
                ego = self.embedding.weight
                reg = (
                    ego[u].square().sum() + ego[self.n_users + i].square().sum() + ego[self.n_users + j].square().sum()
                )
                loss = loss + cfg.l2 * reg / (2 * len(idx))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss.detach()) * len(idx)
            msg = f"LightGCN epoch {epoch}: loss {total_loss / n_pos:.4f} ({time.time() - start:.0f}s)"
            rec = float("nan")
            if epoch % cfg.eval_every == 0 or epoch == cfg.max_epochs:
                rec = self._recall_at(data, eval_users)
                msg += f", valid Recall@50 {rec:.4f}"
                if rec > best:
                    best, bad = rec, 0
                    best_state = self.embedding.weight.detach().clone()
                else:
                    bad += 1
            logger.info(msg)
            self.history.append((epoch, total_loss / n_pos, rec))
            if bad >= cfg.patience:
                break
        if best_state is not None:
            self.embedding.weight.data.copy_(best_state)
        self.best_recall = best
        self._finalize(data)
        logger.info("LightGCN done: best valid Recall@50 %.4f", best)
        return self

    def _finalize(self, data: HistoryData) -> None:
        with torch.no_grad():
            final = self._propagate()
        self.user_vectors = final[: data.n_users].detach()
        self.item_raw = final[data.n_users :].detach()
        self.item_vectors = torch.nn.functional.normalize(self.item_raw, dim=1)
        self.valid_items = torch.from_numpy(np.diff(data.likes.tocsc().indptr) > 0).to(self.item_raw.device)

    def save(self, path: str) -> None:
        torch.save(
            {
                "embedding": self.embedding.weight.detach().cpu(),
                "best_recall": self.best_recall,
                "history": self.history,
            },
            path,
        )

    def load(self, path: str, data: HistoryData) -> "LightGCNSource":
        state = torch.load(path, map_location="cpu")
        device = torch.device(data.device)
        self.n_users = data.n_users
        self.adj = normalized_adjacency(data.likes, device)
        self.embedding = torch.nn.Embedding.from_pretrained(state["embedding"].to(device), freeze=True)
        self.best_recall = float(state["best_recall"])
        self.history = list(state.get("history", []))
        self._finalize(data)
        logger.info("LightGCN loaded from %s (valid Recall@50 %.4f)", path, self.best_recall)
        return self

    def fold_in(self, likes: sp.csr_matrix) -> torch.Tensor:
        """User vector as the mean final embedding of the liked items (same in every world)."""
        deg = np.maximum(np.diff(likes.indptr), 1).astype(np.float32)
        norm = sp.diags(1.0 / deg) @ likes
        return csr_to_torch(norm.tocsr(), self.item_raw.device) @ self.item_raw
