"""Implicit ALS (Hu, Koren & Volinsky, 2008) with a conjugate-gradient solver (from HW1).

Preference ``p_ui = 1`` for H likes, confidence ``c_ui = 1 + alpha`` on them and 1 elsewhere::

    min_{X,Y} sum_{u,i} c_ui (p_ui - x_u^T y_i)^2 + l2 (||X||^2 + ||Y||^2)

Every half-step solves the per-row normal equations approximately with a few
warm-started CG steps (Takács, Pilászy & Tikk, 2011), vectorised over all rows.
The i2i similarity is the cosine of item factors; ``fold_in`` gives the exact user
vector for any set of liked items (used for the user-level ranker feature).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch

from models.base import EmbeddingSource, HistoryData, register_source

logger = logging.getLogger(__name__)

__all__ = ["IALSSource", "conjugate_gradient_solve"]


def conjugate_gradient_solve(
    conf: sp.csr_matrix, fixed: torch.Tensor, init: torch.Tensor, l2: float, steps: int, chunk: int = 1 << 20
) -> torch.Tensor:
    """Solve ``(F^T F + l2 I + F^T diag(conf_u) F) x_u = F^T (1 + conf_u)`` for every row of ``conf``.

    ``conf`` holds ``c_ui - 1`` on the observed entries of each row (CSR), ``fixed`` is the
    factor matrix of the other side and ``init`` the warm start. The sparse part of the
    matrix-vector product is accumulated in chunks of ``chunk`` observed entries, so the
    peak memory does not grow with the number of interactions.
    """
    device = fixed.device
    gram = fixed.T @ fixed + l2 * torch.eye(fixed.shape[1], dtype=fixed.dtype, device=device)
    cols = torch.from_numpy(conf.indices.astype(np.int64)).to(device)
    rows = torch.from_numpy(np.repeat(np.arange(conf.shape[0]), np.diff(conf.indptr))).to(device)
    extra = torch.from_numpy(conf.data.astype(np.float32)).to(device)
    nnz = len(cols)

    def sparse_part(v: torch.Tensor | None) -> torch.Tensor:
        """``sum_i w_ui f_i`` with ``w = extra * <f_i, v_u>`` (or ``w = 1 + extra`` when ``v`` is None)."""
        out = torch.zeros((conf.shape[0], fixed.shape[1]), dtype=fixed.dtype, device=device)
        for start in range(0, nnz, chunk):
            r, c, e = rows[start : start + chunk], cols[start : start + chunk], extra[start : start + chunk]
            f = fixed[c]
            w = (1.0 + e) if v is None else (f * v[r]).sum(dim=1) * e
            out.index_add_(0, r, f * w[:, None])
        return out

    def matvec(v: torch.Tensor) -> torch.Tensor:
        return v @ gram + sparse_part(v)

    rhs = sparse_part(None)
    x = init.clone()
    resid = rhs - matvec(x)
    direction = resid.clone()
    rs_old = (resid * resid).sum(dim=1)
    for _ in range(steps):
        a_dir = matvec(direction)
        step = rs_old / (direction * a_dir).sum(dim=1).clamp_min(1e-20)
        x += step[:, None] * direction
        resid -= step[:, None] * a_dir
        rs_new = (resid * resid).sum(dim=1)
        direction = resid + (rs_new / rs_old.clamp_min(1e-20))[:, None] * direction
        rs_old = rs_new
    return x


@register_source("ials")
class IALSSource(EmbeddingSource):
    def fit(self, data: HistoryData) -> "IALSSource":
        cfg = self.cfg
        device = torch.device(data.device)
        conf_users = data.likes.copy().astype(np.float32)
        conf_users.data[:] = cfg.alpha
        conf_items = conf_users.T.tocsr()
        conf_items.sort_indices()
        gen = torch.Generator().manual_seed(cfg.seed)
        self.user_factors = (torch.randn((data.n_users, cfg.factors), generator=gen) * cfg.init_std).to(device)
        self.item_factors = (torch.randn((data.n_items, cfg.factors), generator=gen) * cfg.init_std).to(device)
        for it in range(cfg.n_iters):
            self.user_factors = conjugate_gradient_solve(
                conf_users, self.item_factors, self.user_factors, cfg.l2, cfg.cg_steps
            )
            self.item_factors = conjugate_gradient_solve(
                conf_items, self.user_factors, self.item_factors, cfg.l2, cfg.cg_steps
            )
            logger.debug("iALS iteration %d done", it + 1)
        self.item_vectors = torch.nn.functional.normalize(self.item_factors, dim=1)
        self.valid_items = torch.from_numpy(np.diff(conf_items.indptr) > 0).to(device)
        logger.info("iALS fitted: %d factors, %d iterations", cfg.factors, cfg.n_iters)
        return self

    def fold_in(self, likes: sp.csr_matrix, init: Optional[torch.Tensor] = None, steps: int = 8) -> torch.Tensor:
        """User factors for arbitrary like sets with the item factors fixed."""
        conf = likes.copy().astype(np.float32)
        conf.data[:] = self.cfg.alpha
        if init is None:
            init = torch.zeros((likes.shape[0], self.cfg.factors), device=self.item_factors.device)
        return conjugate_gradient_solve(conf, self.item_factors, init, self.cfg.l2, steps)
