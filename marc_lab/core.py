"""Toy model of residual-energy compression for adaptive optimizers.

Inspired by Marc (arXiv:2612.20521): keep dense momentum, but compress
the *squared gradient-prediction errors* (innovation energy) with a
row+column structure instead of compressing the Adam second moment
directly.  State drops from 2mn scalars (Adam) to mn + m + n.

This is a mechanism toy, not a reproduction of the paper's training
numbers.  Three layers:

1. Static approximation: a scale matrix v = mu^2 + s, where mu is the
   (dense, known) momentum mean and s is innovation energy.  Direct
   compression approximates v by its row+column reconstruction; Marc
   approximates only s that way and adds mu^2 back exactly.
2. Spectrum: in log domain, row+column compression is a projection
   onto an (m+n-1)-dimensional subspace, so the captured variance is
   governed by how the log-scale covariance spectrum aligns with that
   subspace; the first omitted eigenvalue sets the leading error.
3. Dynamics: Adam vs Marc vs direct row+column vs SGD-momentum on a
   heterogeneous quadratic with per-entry curvature and gradient noise,
   including a mid-training permutation of the noise scales (drift).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- fields

def log_field(rng: np.random.Generator, m: int, n: int, amp: float,
              entry_share: float) -> np.ndarray:
    """Log-scale field: row + column components plus entry-level noise.

    ``entry_share`` is the fraction of variance that is entry-level
    (invisible to any row+column summary); the rest splits evenly
    between row and column effects.  Total variance is amp**2.
    """
    if not 0.0 <= entry_share <= 1.0:
        raise ValueError("entry_share must be in [0, 1]")
    a = np.sqrt(1.0 - entry_share) * amp / np.sqrt(2.0)
    b = np.sqrt(entry_share) * amp
    return (a * rng.standard_normal((m, 1))
            + a * rng.standard_normal((1, n))
            + b * rng.standard_normal((m, n)))


def rc_reconstruct(s: np.ndarray) -> np.ndarray:
    """Multiplicative row+column reconstruction r_i * c_j / mean.

    Exact iff s is rank-1 multiplicative (s_ij = a_i b_j).  Preserves
    every row mean and column mean of s.
    """
    s = np.asarray(s, dtype=float)
    if s.ndim != 2 or np.any(s < 0):
        raise ValueError("s must be a nonnegative matrix")
    total = s.mean()
    if total <= 0:
        return np.zeros_like(s)
    return s.mean(axis=1, keepdims=True) * s.mean(axis=0, keepdims=True) / total


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a)
    return float(np.linalg.norm(a - b) / denom) if denom > 0 else 0.0


# ------------------------------------------------------- static layer

def static_errors(rho: float, entry_share: float, amp: float = 1.2,
                  m: int = 64, n: int = 64, trials: int = 60,
                  seed: int = 1, sample_window: float | None = None) -> dict:
    """Mean relative errors of direct vs residual (Marc) compression.

    rho = share of E[v] explained by the predictable part mu^2.
    ``sample_window`` optionally adds finite-sample EMA noise: the
    compressed quantity is first multiplied by chi2_T / T entrywise,
    T = effective window 1/(1-beta2), mimicking a second-moment EMA
    that has only seen T effective samples.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("direct_v", "marc_v", "direct_u", "marc_u")}
    for _ in range(trials):
        mu2 = np.exp(log_field(rng, m, n, amp, 0.3))
        mu2 *= rho / mu2.mean() if rho > 0 else 0.0
        s = np.exp(log_field(rng, m, n, amp, entry_share))
        s *= (1.0 - rho) / s.mean() if rho < 1 else 0.0
        v = mu2 + s
        if sample_window is not None:
            t = float(sample_window)
            noise_v = rng.chisquare(t, size=(m, n)) / t
            noise_s = rng.chisquare(t, size=(m, n)) / t
            v_hat_direct = rc_reconstruct(v * noise_v)
            v_hat_marc = mu2 + rc_reconstruct(s * noise_s)
        else:
            v_hat_direct = rc_reconstruct(v)
            v_hat_marc = mu2 + rc_reconstruct(s)
        u = np.sqrt(mu2 / np.maximum(v, 1e-300))  # |update| up to lr
        out["direct_v"].append(rel_err(v, v_hat_direct))
        out["marc_v"].append(rel_err(v, v_hat_marc))
        out["direct_u"].append(rel_err(u, np.sqrt(mu2 / np.maximum(v_hat_direct, 1e-300))))
        out["marc_u"].append(rel_err(u, np.sqrt(mu2 / np.maximum(v_hat_marc, 1e-300))))
    return {k: float(np.mean(v_)) for k, v_ in out.items()}


# ----------------------------------------------------- spectrum layer

def rowcol_basis(m: int, n: int) -> np.ndarray:
    """Orthonormal basis (mn x (m+n-1)) of the row+column subspace."""
    cols = []
    # constant + row contrasts + column contrasts, via QR of indicators
    ind = np.zeros((m * n, m + n))
    for i in range(m):
        ind[i * n:(i + 1) * n, i] = 1.0
    for j in range(n):
        ind[j::n, m + j] = 1.0
    q, r = np.linalg.qr(ind)
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10))
    return q[:, :rank]


def spectrum_capture(m: int = 16, n: int = 16, decay: float = 1.0,
                     seed: int = 0) -> dict:
    """Variance of a log-scale field captured by row+column projection.

    The field covariance has eigenvalues lambda_k ~ k^-decay in either
    (a) a basis aligned with the row+column subspace first, or (b) a
    uniformly random rotation.  Returns captured fraction and the
    first omitted eigenvalue (the leading-order minimax error scale).
    """
    rng = np.random.default_rng(seed)
    d = m * n
    lam = 1.0 / np.arange(1, d + 1) ** decay
    lam /= lam.sum()
    q = rowcol_basis(m, n)
    k = q.shape[1]
    # (a) aligned: top-k eigenvectors span the row+column subspace
    aligned_capture = float(lam[:k].sum())
    # (b) random rotation: expected capture = k/d regardless of decay;
    # measure one draw for concreteness.
    g = rng.standard_normal((d, d))
    rot, _ = np.linalg.qr(g)
    proj = rot.T @ q  # coordinates of subspace in eigenbasis
    weights = np.sum(proj ** 2, axis=1)
    random_capture = float(np.sum(lam * weights))
    return {
        "subspace_dim": k,
        "ambient_dim": d,
        "aligned_capture": aligned_capture,
        "random_capture": random_capture,
        "random_expected": k / d,
        "first_omitted_eigenvalue": float(lam[k]),
        "tail_mass": float(lam[k:].sum()),
    }


def projection_error(amplitude: float, m: int = 16, n: int = 16,
                     decay: float = 1.0, trials: int = 200,
                     seed: int = 2) -> float:
    """E||x - P x||^2 for x ~ amplitude * N(0, Sigma), Sigma aligned.

    With eigenvectors aligned to the row+column subspace, this equals
    amplitude^2 * (tail mass); the *worst-case* direction at the same
    energy is governed by the first omitted eigenvalue instead.
    """
    rng = np.random.default_rng(seed)
    d = m * n
    lam = 1.0 / np.arange(1, d + 1) ** decay
    lam /= lam.sum()
    q = rowcol_basis(m, n)
    # complete basis: aligned eigenvectors = [q, complement]
    full, _ = np.linalg.qr(np.hstack([q, rng.standard_normal((d, d - q.shape[1]))]))
    errs = []
    for _ in range(trials):
        x = full @ (amplitude * np.sqrt(lam) * rng.standard_normal(d))
        errs.append(np.sum((x - q @ (q.T @ x)) ** 2))
    return float(np.mean(errs))


# ----------------------------------------------------- dynamics layer

def state_scalars(kind: str, m: int, n: int) -> int:
    """Recurrent optimizer-state scalars for an m x n parameter matrix."""
    if kind == "adam":
        return 2 * m * n
    if kind == "marc":
        return m * n + m + n
    if kind == "direct":
        return m * n + m + n
    if kind == "sgd":
        return m * n
    raise ValueError(f"unknown kind {kind!r}")


def run_quadratic(kind: str, seed: int = 0, steps: int = 600,
                  lr: float = 0.05, beta1: float = 0.9, beta2: float = 0.999,
                  m: int = 48, n: int = 48, noise: float = 0.5,
                  amp: float = 1.5, entry_share: float = 0.4,
                  drift: bool = False) -> list[float]:
    """Loss trace (every 100 steps) on a heterogeneous quadratic.

    loss = 0.5 * mean(h * w^2); gradient = h*w + sigma * eps with
    log-normal per-entry curvature h and noise scale sigma.
    ``drift`` permutes sigma's rows/columns halfway through.
    Variants share the same seed, hence the same h, sigma and noise
    stream up to the drift permutation.
    """
    if kind not in ("adam", "marc", "direct", "sgd"):
        raise ValueError(f"unknown kind {kind!r}")
    rng = np.random.default_rng(seed)
    h = np.exp(log_field(rng, m, n, amp, entry_share))
    h /= h.mean()
    sigma = np.exp(log_field(rng, m, n, amp, entry_share))
    sigma *= noise / np.sqrt((sigma ** 2).mean())
    w = np.ones((m, n))
    mom = np.zeros((m, n))
    v = np.zeros((m, n))
    r = np.zeros(m)
    c = np.zeros(n)
    s_mean = 0.0
    trace = []
    for t in range(1, steps + 1):
        if drift and t == steps // 2:
            sigma = sigma[rng.permutation(m)][:, rng.permutation(n)]
        g = h * w + sigma * rng.standard_normal((m, n))
        innov = g - mom  # prediction error vs previous momentum
        mom = beta1 * mom + (1 - beta1) * g
        m_hat = mom / (1 - beta1 ** t)
        if kind == "sgd":
            w = w - lr * m_hat
        else:
            if kind == "adam":
                v = beta2 * v + (1 - beta2) * g * g
                scale = np.sqrt(v / (1 - beta2 ** t))
            elif kind == "direct":
                v = beta2 * v + (1 - beta2) * g * g
                scale = np.sqrt(rc_reconstruct(v) / (1 - beta2 ** t))
            else:  # marc: compress innovation energy, add m_hat^2 back
                s = innov * innov
                r = beta2 * r + (1 - beta2) * s.mean(axis=1)
                c = beta2 * c + (1 - beta2) * s.mean(axis=0)
                s_mean = beta2 * s_mean + (1 - beta2) * s.mean()
                s_hat = (r[:, None] * c[None, :] / max(s_mean, 1e-300)) \
                    / (1 - beta2 ** t)
                scale = np.sqrt(m_hat ** 2 + s_hat)
            w = w - lr * m_hat / (scale + 1e-8)
        if t % 100 == 0:
            trace.append(float(0.5 * np.mean(h * w * w)))
    return trace


def final_loss(kind: str, seeds: range = range(8), **kw) -> float:
    return float(np.mean([run_quadratic(kind, seed=s, **kw)[-1] for s in seeds]))


# -------------------------------------------------------- memory layer

def memory_saving(m: int, n: int, state_fraction: float) -> dict:
    """Peak-memory saving if optimizer state is ``state_fraction`` of peak.

    Marc halves the second-moment state (mn -> m+n), so the saving is
    state_fraction * (mn - m - n) / (2mn) of total peak memory.
    """
    adam = state_scalars("adam", m, n)
    marc = state_scalars("marc", m, n)
    return {
        "adam_scalars": adam,
        "marc_scalars": marc,
        "state_reduction": 1.0 - marc / adam,
        "peak_saving": state_fraction * (1.0 - marc / adam),
    }
