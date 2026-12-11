"""
src/baselines/base.py
=====================

Shared contract for the Phase-6 state-of-the-art comparison baselines
(BP1 - BP4).  Every baseline subclasses :class:`BaselineModel` and therefore
exposes exactly the same public surface:

    fit(X, y)                       -> self
    predict_proba(X)                -> np.ndarray (N, 2), rows sum to 1
    predict(X)                      -> np.ndarray (N,), values in {0, 1}
    measure_latency(X, n_runs=100)  -> {"p50", "p95", "p99", ...} in ms

The base class also owns everything that must be *identical* across baselines
so that the comparison against MG-ECFM is fair:

* reproducibility (SEED = 42 for Python / NumPy / PyTorch, deterministic ops);
* input validation (2-D finite float matrix, binary labels, fixed width);
* the shared heavy-tail preprocessing ``z = standardise(sign(x) log1p|x|)``
  fitted on training rows only (no look-ahead);
* the chronological tail hold-out used for early stopping / calibration:
  rows are assumed to arrive in time order (Phase-1 frames are sorted by
  ``step``) so the *last* ``fraction`` of the training rows is used and no
  future row ever trains a model evaluated on an earlier one;
* cost-sensitive class weights and the single-transaction latency harness.
"""
from __future__ import annotations

import math
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, fields
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from src.utils.device import resolve_device

SEED = 42
EPS = 1e-12


# --------------------------------------------------------------------------- #
# Reproducibility                                                             #
# --------------------------------------------------------------------------- #
def seed_everything(seed: int = SEED) -> None:
    """Fix Python, NumPy and PyTorch RNGs and request deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def config_from_mapping(cls, mapping: Optional[Mapping[str, Any]]):
    """Build dataclass ``cls`` from a (possibly partial / superset) mapping.

    Unknown keys raise ``KeyError`` so that typos in experiment configs are
    caught instead of silently ignored.
    """
    if mapping is None:
        return cls()
    if isinstance(mapping, cls):
        return mapping
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise KeyError(f"Unknown {cls.__name__} keys: {unknown}")
    return cls(**dict(mapping))


# --------------------------------------------------------------------------- #
# Validation & preprocessing                                                  #
# --------------------------------------------------------------------------- #
def check_X(X: Any, n_features: Optional[int] = None) -> np.ndarray:
    """Return ``X`` as a C-contiguous float64 2-D array or raise ``ValueError``."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("X has no rows")
    if arr.shape[1] == 0:
        raise ValueError("X has no feature columns")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X contains NaN or infinite values")
    if n_features is not None and arr.shape[1] != n_features:
        raise ValueError(
            f"X has {arr.shape[1]} features but the model was fitted with {n_features}"
        )
    return np.ascontiguousarray(arr)


def check_y(y: Any, n_rows: int) -> np.ndarray:
    """Binary {0, 1} label vector of length ``n_rows`` with both classes present."""
    arr = np.asarray(y).reshape(-1)
    if arr.shape[0] != n_rows:
        raise ValueError(f"y has {arr.shape[0]} labels for {n_rows} rows")
    if not np.all(np.isin(arr, (0, 1))):
        raise ValueError("y must contain only 0 (legitimate) and 1 (fraud)")
    arr = arr.astype(np.int64)
    if arr.min() == arr.max():
        raise ValueError("y must contain both classes to train a fraud classifier")
    return arr


class SignedLogStandardScaler:
    """``z = clip((sign(x) log1p|x| - mu) / sigma, -c, c)`` fitted on training rows.

    PaySim / IEEE-CIS amounts and velocity aggregates span 6+ orders of
    magnitude; the signed log compresses them while preserving sign
    (balance deltas can be negative).  Constant columns get ``sigma = 1``.
    """

    def __init__(self, clip: float = 10.0) -> None:
        self.clip = float(clip)
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    @staticmethod
    def _slog(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, X: np.ndarray) -> "SignedLogStandardScaler":
        s = self._slog(X)
        self.mean_ = s.mean(axis=0)
        std = s.std(axis=0)
        self.scale_ = np.where(std > 1e-9, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("SignedLogStandardScaler is not fitted")
        z = (self._slog(X) - self.mean_) / self.scale_
        return np.clip(z, -self.clip, self.clip).astype(np.float32)


def chronological_holdout(n: int, fraction: float, min_rows: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Indices ``(head, tail)``: the last ``fraction`` of ``n`` time-ordered rows.

    If ``fraction <= 0`` the tail is empty.  The head always keeps at least
    ``min_rows`` rows.
    """
    if fraction <= 0.0:
        return np.arange(n), np.arange(0)
    n_tail = int(round(n * fraction))
    n_tail = min(max(n_tail, 1), max(n - min_rows, 0))
    cut = n - n_tail
    return np.arange(cut), np.arange(cut, n)


def stratified_tail_ok(y_tail: np.ndarray) -> bool:
    """A hold-out is usable for validation only if it holds both classes."""
    return y_tail.size > 0 and 0 < int(y_tail.sum()) < y_tail.size


def cost_sensitive_class_weights(y: np.ndarray, fn_cost: float, fp_cost: float,
                                 balance: bool = True) -> np.ndarray:
    """Per-class loss weights ``[w_0, w_1]``.

    With ``balance=True`` the inverse-frequency balance factor is multiplied by
    the asymmetric misclassification costs (missing a fraud costs ``fn_cost``,
    a false alarm ``fp_cost``); weights are normalised so that the mean
    per-sample weight on the training set is 1.
    """
    n = y.size
    n1 = max(int(y.sum()), 1)
    n0 = max(n - n1, 1)
    w0 = float(fp_cost)
    w1 = float(fn_cost)
    if balance:
        w0 *= n / (2.0 * n0)
        w1 *= n / (2.0 * n1)
    mean_w = (w0 * n0 + w1 * n1) / n
    return np.array([w0 / mean_w, w1 / mean_w], dtype=np.float32)


def two_column_proba(p_fraud: np.ndarray) -> np.ndarray:
    """``[1 - p, p]`` with ``p`` clipped into [0, 1] (guards float round-off)."""
    p = np.clip(np.asarray(p_fraud, dtype=np.float64).reshape(-1), 0.0, 1.0)
    return np.column_stack([1.0 - p, p])


def iterate_minibatches(n: int, batch_size: int, rng: np.random.Generator,
                        shuffle: bool = True):
    """Yield index arrays covering ``range(n)`` in mini-batches."""
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


# --------------------------------------------------------------------------- #
# Base class                                                                  #
# --------------------------------------------------------------------------- #
class BaselineModel(ABC):
    """Abstract unified-interface baseline.

    Subclasses implement :meth:`_fit` (on already validated arrays) and
    :meth:`_predict_fraud_proba` (returning ``P(y = 1 | x)`` of shape ``(N,)``).
    """

    #: short identifier used by the factory / reports (e.g. ``"bp1"``)
    name: str = "baseline"
    #: bibliographic reference reproduced by the subclass
    reference: str = ""

    def __init__(self, config: Any = None, seed: int = SEED) -> None:
        self.seed = int(seed)
        self.config = config
        self.threshold_: float = 0.5
        self.n_features_in_: Optional[int] = None
        self.is_fitted_: bool = False
        self.fit_report_: Dict[str, Any] = {}
        self.device = resolve_device()

    # ------------------------------------------------------------ public API
    def fit(self, X: Any, y: Any) -> "BaselineModel":
        """Train on time-ordered rows ``X`` with binary labels ``y``."""
        X_arr = check_X(X)
        y_arr = check_y(y, X_arr.shape[0])
        seed_everything(self.seed)
        self.n_features_in_ = X_arr.shape[1]
        t0 = time.perf_counter()
        self._fit(X_arr, y_arr)
        self.is_fitted_ = True
        self.fit_report_["fit_seconds"] = time.perf_counter() - t0
        self.fit_report_["n_train"] = int(X_arr.shape[0])
        self.fit_report_["n_features"] = int(X_arr.shape[1])
        self.fit_report_["fraud_rate"] = float(y_arr.mean())
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """``(N, 2)`` array ``[P(legit), P(fraud)]``; every row sums to 1."""
        self._check_fitted()
        X_arr = check_X(X, self.n_features_in_)
        p = self._predict_fraud_proba(X_arr)
        return two_column_proba(p)

    def predict(self, X: Any) -> np.ndarray:
        """Hard decision ``1{P(fraud) >= threshold_}`` as int64 ``(N,)``."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= self.threshold_).astype(np.int64)

    def measure_latency(self, X: Any, n_runs: int = 100, batch_size: int = 1,
                        warmup: int = 5) -> Dict[str, float]:
        """Wall-clock latency of ``predict_proba`` on ``batch_size`` rows.

        Rows are taken cyclically from ``X`` so each timed call scores a
        different transaction, mimicking a real-time authorisation stream.
        Returns milliseconds: ``p50``, ``p95``, ``p99``, ``mean``, ``max`` plus
        the run metadata.
        """
        self._check_fitted()
        X_arr = check_X(X, self.n_features_in_)
        if n_runs < 1:
            raise ValueError("n_runs must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        n = X_arr.shape[0]

        def rows(i: int) -> np.ndarray:
            idx = (np.arange(batch_size) + i * batch_size) % n
            return X_arr[idx]

        for i in range(max(int(warmup), 0)):
            self.predict_proba(rows(i))
        timings = np.empty(n_runs, dtype=np.float64)
        for i in range(n_runs):
            batch = rows(i)
            t0 = time.perf_counter()
            self.predict_proba(batch)
            timings[i] = (time.perf_counter() - t0) * 1000.0
        return {
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
            "p99": float(np.percentile(timings, 99)),
            "mean": float(timings.mean()),
            "max": float(timings.max()),
            "n_runs": int(n_runs),
            "batch_size": int(batch_size),
        }

    def get_config(self) -> Dict[str, Any]:
        """Plain-dict view of the (dataclass) configuration."""
        return asdict(self.config) if self.config is not None else {}

    def count_parameters(self) -> int:
        """Number of trainable PyTorch parameters (0 for non-neural parts)."""
        total = 0
        for value in vars(self).values():
            if isinstance(value, nn.Module):
                total += sum(p.numel() for p in value.parameters() if p.requires_grad)
        return int(total)

    # --------------------------------------------------------------- hooks
    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train on validated arrays."""

    @abstractmethod
    def _predict_fraud_proba(self, X: np.ndarray) -> np.ndarray:
        """Return ``P(fraud)`` with shape ``(N,)``."""

    # ------------------------------------------------------------- helpers
    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit(X, y) first")

    def _rng(self, offset: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed + offset)

    def _to_tensor(self, a: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)


class EarlyStopper:
    """Keep the best ``state_dict`` by validation loss; signal after ``patience``."""

    def __init__(self, patience: int) -> None:
        self.patience = int(patience)
        self.best = math.inf
        self.bad_epochs = 0
        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.best_epoch = -1

    def step(self, loss: float, module: nn.Module, epoch: int) -> bool:
        """Record ``loss``; return ``True`` when training should stop."""
        if loss < self.best - 1e-6:
            self.best = loss
            self.bad_epochs = 0
            self.best_epoch = epoch
            self.best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
            return False
        self.bad_epochs += 1
        return self.patience > 0 and self.bad_epochs >= self.patience

    def restore(self, module: nn.Module) -> None:
        if self.best_state is not None:
            module.load_state_dict(self.best_state)


# --------------------------------------------------------------------------- #
# Inductive k-NN neighbourhoods (BP2 / BP3 graph construction)                #
# --------------------------------------------------------------------------- #
class KNNNeighborIndex:
    """Euclidean k-NN graph over a fixed *reference* (training) node set.

    ``train_neighbors()`` returns, for every reference node, its ``k`` nearest
    *other* reference nodes; ``query(Z)`` links unseen transactions to their
    ``k`` nearest reference nodes, which is how the graph baselines score a new
    transaction inductively in O(k) message passing without re-training.

    The search is exact on both backends.  On a CUDA device the distances are
    computed by brute force in float32 blocks, the ``k + margin`` best
    candidates are kept, and they are re-ranked in float64 on the CPU, ties
    broken by reference id.  ``MG_ECFM_KNN_BACKEND=cpu`` forces the sklearn
    search (all cores, ``MG_ECFM_KNN_JOBS``).  The two backends return the same
    neighbour distances; among exactly equidistant points (duplicate rows) they
    may pick different, equally near, ids.
    """

    MARGIN = 16

    def __init__(self, k: int) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k_requested = int(k)
        self.k: int = int(k)
        self._nn = None
        self.n_ref: int = 0
        self._gpu = None            # (R_gpu, r2_gpu, mean) on the CUDA backend
        self._Z_ref = None          # reference rows (CPU) for float64 re-ranking
        self._self_cache = None     # (k+1) neighbours of the reference rows

    @staticmethod
    def _backend() -> str:
        default = "cpu" if os.environ.get("MG_ECFM_DEVICE", "").strip().lower() == "cpu" else "auto"
        backend = os.environ.get("MG_ECFM_KNN_BACKEND", default).strip().lower()
        if backend == "cpu":
            return "cpu"
        if not torch.cuda.is_available():
            if backend in ("gpu", "cuda"):
                print("[knn] GPU requested but CUDA unavailable; using CPU", flush=True)
            return "cpu"
        return "gpu" if backend in ("gpu", "cuda") else "auto"

    def _fit_cpu(self, Z_ref: np.ndarray) -> None:
        from sklearn.neighbors import NearestNeighbors

        # Exact search; queries run on all cores (MG_ECFM_KNN_JOBS=1 restores one thread).
        # The neighbours do not depend on the number of threads.
        jobs = int(os.environ.get("MG_ECFM_KNN_JOBS", "-1"))
        self._nn = NearestNeighbors(n_neighbors=self.k + 1, algorithm="auto", n_jobs=jobs).fit(Z_ref)

    def _fit_gpu(self, Z_ref: np.ndarray) -> None:
        mean = Z_ref.mean(axis=0, dtype=np.float64)
        R = torch.as_tensor(np.ascontiguousarray(Z_ref - mean, dtype=np.float32), device="cuda")
        self._gpu = (R, (R * R).sum(dim=1), mean)

    def fit(self, Z_ref: np.ndarray) -> "KNNNeighborIndex":
        self.n_ref = int(Z_ref.shape[0])
        if self.n_ref < 2:
            raise ValueError("a k-NN graph needs at least two reference nodes")
        self.k = min(self.k_requested, self.n_ref - 1)
        self._self_cache, self._Z_ref, self._nn, self._gpu = None, Z_ref, None, None
        backend = self._backend()
        if backend == "cpu" or (backend == "auto" and self.n_ref < 200_000):
            self._fit_cpu(Z_ref)
            return self
        try:
            self._fit_gpu(Z_ref)
            if backend == "auto":
                # Both searches are exact; keep whichever is faster on this data.  The
                # tree search is fast for some low-dimensional views and very slow for
                # others (many near-equidistant points), the GPU cost is predictable.
                self._fit_cpu(Z_ref)
                probe = Z_ref[np.random.default_rng(0).choice(self.n_ref, 2048, replace=False)]
                t = time.perf_counter(); self._nn.kneighbors(probe[:512], n_neighbors=self.k + 1, return_distance=False)
                t_cpu = (time.perf_counter() - t) / 512
                t = time.perf_counter(); self._gpu_kneighbors(probe, self.k + 1); torch.cuda.synchronize()
                t_gpu = (time.perf_counter() - t) / 2048
                if t_cpu <= t_gpu:
                    self._gpu = None
                    torch.cuda.empty_cache()
                else:
                    self._nn = None
                print(f"[knn] n={self.n_ref} d={Z_ref.shape[1]}: cpu {t_cpu * 1e3:.2f} ms/row, "
                      f"gpu {t_gpu * 1e3:.2f} ms/row -> {'gpu' if self._gpu is not None else 'cpu'}", flush=True)
        except torch.OutOfMemoryError:
            print("[knn] GPU out of memory during fit; using CPU", flush=True)
            self._gpu = None
            torch.cuda.empty_cache()
            if self._nn is None:
                self._fit_cpu(Z_ref)
        return self

    # ------------------------------------------------------------------ search
    @torch.no_grad()
    def _gpu_kneighbors(self, Z: np.ndarray, n: int) -> np.ndarray:
        R, r2, mean = self._gpu
        n_ref = R.shape[0]
        cand = min(n + self.MARGIN, n_ref)
        bq = int(os.environ.get("MG_ECFM_KNN_QCHUNK", "2048"))
        br = int(os.environ.get("MG_ECFM_KNN_RCHUNK", "65536"))
        Zr = self._Z_ref
        out = np.empty((Z.shape[0], n), dtype=np.int64)
        for qs in range(0, Z.shape[0], bq):
            Zq = np.asarray(Z[qs:qs + bq], dtype=np.float64)
            q = torch.as_tensor(Zq - mean, dtype=torch.float32, device="cuda")
            best_d = torch.full((q.shape[0], 0), float("inf"), device="cuda")
            best_i = torch.empty((q.shape[0], 0), dtype=torch.long, device="cuda")
            for rs in range(0, n_ref, br):
                d = torch.addmm(r2[rs:rs + br].unsqueeze(0), q, R[rs:rs + br].T, alpha=-2.0)
                dv, di = self._block_topk(d, cand)
                best_d = torch.cat([best_d, dv], dim=1)
                best_i = torch.cat([best_i, di + rs], dim=1)
                if best_d.shape[1] > cand:
                    best_d, sel = torch.topk(best_d, cand, dim=1, largest=False, sorted=False)
                    best_i = torch.gather(best_i, 1, sel)
            ids = best_i.cpu().numpy()
            # exact float64 re-rank of the candidates, ties broken by reference id
            exact = ((np.asarray(Zr[ids], dtype=np.float64) - Zq[:, None, :]) ** 2).sum(axis=2)
            order = np.lexsort((ids, exact), axis=1)[:, :n]
            out[qs:qs + bq] = np.take_along_axis(ids, order, axis=1)
        return out

    GROUP = 128

    @classmethod
    def _block_topk(cls, d: torch.Tensor, c: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact ``c`` smallest entries per row of ``d`` (unsorted).

        The columns are cut into groups of ``GROUP``; the ``c`` groups with the
        smallest minima must hold every one of the ``c`` smallest entries (any
        other group's minimum is beaten by ``c`` entries from distinct groups),
        so a full top-k over the row is replaced by a cheap group minimum, a
        top-k over the group minima and a top-k over ``c * GROUP`` entries.
        """
        rows, cols = d.shape
        g = cls.GROUP
        if cols <= c * g * 2:
            return torch.topk(d, min(c, cols), dim=1, largest=False, sorted=False)
        pad = (-cols) % g
        if pad:
            d = torch.cat([d, d.new_full((rows, pad), float("inf"))], dim=1)
        n_groups = d.shape[1] // g
        gmin = d.view(rows, n_groups, g).amin(dim=2)
        _, gsel = torch.topk(gmin, c, dim=1, largest=False, sorted=False)
        cols_sel = (gsel.unsqueeze(2) * g + torch.arange(g, device=d.device)).reshape(rows, -1)
        vals = torch.gather(d, 1, cols_sel)
        dv, pos = torch.topk(vals, c, dim=1, largest=False, sorted=False)
        return dv, torch.gather(cols_sel, 1, pos)

    def _kneighbors(self, Z: np.ndarray, n: int) -> np.ndarray:
        if self._gpu is not None:
            try:
                return self._gpu_kneighbors(Z, n)
            except torch.OutOfMemoryError:
                # same exact search on the CPU rather than failing a long run
                print("[knn] GPU out of memory; switching this index to the CPU", flush=True)
                self._gpu = None
                torch.cuda.empty_cache()
                if self._nn is None:
                    self._fit_cpu(self._Z_ref)
        return self._nn.kneighbors(Z, n_neighbors=n, return_distance=False)

    def _is_reference(self, Z: np.ndarray) -> bool:
        R = self._Z_ref
        return R is not None and (Z is R or (Z.shape == R.shape and np.array_equal(Z, R)))

    def _self_neighbors(self) -> np.ndarray:
        if self._self_cache is None:
            self._self_cache = np.asarray(self._kneighbors(self._Z_ref, self.k + 1))
        return self._self_cache

    def train_neighbors(self, Z_ref: np.ndarray) -> np.ndarray:
        """``(n_ref, k)`` neighbour ids excluding each node itself."""
        if self._is_reference(Z_ref):
            nbrs = self._self_neighbors()
        else:
            nbrs = self._kneighbors(Z_ref, self.k + 1)
        own = nbrs == np.arange(nbrs.shape[0])[:, None]
        no_self = ~own.any(axis=1)
        own[no_self, -1] = True              # duplicates hid self: drop farthest
        first = np.argmax(own, axis=1)       # keep exactly one dropped entry per row
        drop = np.zeros_like(own)
        drop[np.arange(own.shape[0]), first] = True
        return nbrs[~drop].reshape(nbrs.shape[0], self.k).astype(np.int64)

    def query(self, Z: np.ndarray) -> np.ndarray:
        """``(M, k)`` reference-node ids nearest to each row of ``Z``."""
        if self._is_reference(Z):            # same search as train_neighbors: reuse it
            return self._self_neighbors()[:, :self.k].astype(np.int64)
        return np.asarray(self._kneighbors(Z, self.k)).astype(np.int64)
