"""Reference estimators used for comparison in the paper.

mi_nearest_neighbors   Kraskov, Stoegbauer and Grassberger (2004), first algorithm
te_nearest_neighbors   the corresponding conditional estimate (Frenzel and Pompe, 2007)
ball_mutual_information, ball_transfer_entropy   the fixed-resolution quantities that the return-time estimators
                       target, obtained by counting matches on a long orbit
All use the sup norm and return nats."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

__all__ = ["mi_nearest_neighbors", "te_nearest_neighbors", "ball_mutual_information", "ball_transfer_entropy"]

_windows = np.lib.stride_tricks.sliding_window_view


def _jitter(v, seed, size=1e-8):
    return np.asarray(v, dtype=float) + size * np.random.default_rng(seed).standard_normal(len(v))


def _kth_radius(z, n_neighbors, w):
    """distance from each point to its n_neighbors-th neighbor among the points at least w apart in time"""
    n = len(z); d, idx = cKDTree(z).query(z, n_neighbors + 2 * (w - 1) + 1, p=np.inf)
    far = np.abs(idx - np.arange(n)[:, None]) >= w
    return d[np.arange(n), np.argmax(np.cumsum(far, axis=1) >= n_neighbors, axis=1)]


def _count(p, r, w):
    """number of points strictly within r of each point, excluding points closer than w in time"""
    c = cKDTree(p).query_ball_point(p, r * (1 - 1e-10), p=np.inf, return_length=True) - 1
    for lag in range(1, w):
        near = np.abs(p[lag:] - p[:-lag]).max(axis=1); c[:-lag] -= near < r[:-lag]; c[lag:] -= near < r[lag:]
    return np.maximum(c, 0)


def mi_nearest_neighbors(x, y, k, n_neighbors=4, w=2):
    """I(X_1^k ; Y_1^k) / k for 1-D series x and y. Neighbors closer than w in time are excluded.
    A jitter of 1e-8 breaks ties."""
    ex, ey = _windows(_jitter(x, 1), k), _windows(_jitter(y, 2), k)
    r = _kth_radius(np.hstack([ex, ey]), n_neighbors, w)
    return (digamma(n_neighbors) + digamma(len(ex))
            - np.mean(digamma(_count(ex, r, w) + 1) + digamma(_count(ey, r, w) + 1))) / k


def te_nearest_neighbors(source, target, past, future=None, n_neighbors=4, w=2):
    """I(target future ; source past | target past), not divided by the block length.
    future defaults to past (total transfer entropy); future = 1 is Schreiber's transfer entropy."""
    future = past if future is None else future
    s, t = _jitter(source, 1), _jitter(target, 2); n = len(s) - past - future + 1
    sp = _windows(s, past)[:n]; tp = _windows(t, past)[:n]; tf = _windows(t, future)[past:past + n]
    r = _kth_radius(np.hstack([sp, tp, tf]), n_neighbors, w)
    return digamma(n_neighbors) - np.mean(digamma(_count(np.hstack([sp, tp]), r, w) + 1)
                                          + digamma(_count(np.hstack([tp, tf]), r, w) + 1)
                                          - digamma(_count(tp, r, w) + 1))


def _log_ball(p, refs, eps):
    return np.log(cKDTree(p).query_ball_point(p[refs], eps * (1 - 1e-9), p=np.inf, return_length=True) / len(p))


def ball_mutual_information(x, y, k, eps, n_refs=8000, seed=0):
    """(1/k) E[log P(joint ball) - log P(ball of x) - log P(ball of y)] with ball probabilities obtained by counting
    all matches of n_refs reference windows. Use a long orbit (10^5 samples or more)."""
    ex, ey = _windows(np.asarray(x, float), k), _windows(np.asarray(y, float), k)
    refs = np.random.default_rng(seed).choice(len(ex), min(n_refs, len(ex)), replace=False)
    return np.mean(_log_ball(np.hstack([ex, ey]), refs, eps) - _log_ball(ex, refs, eps) - _log_ball(ey, refs, eps)) / k


def ball_transfer_entropy(source, target, past, eps, future=None, n_refs=8000, seed=0):
    """Fixed-resolution transfer entropy by counting, with the same block structure as the return-time estimator."""
    future = past if future is None else future
    s, t = np.asarray(source, float), np.asarray(target, float); n = len(s) - past - future + 1
    sp = _windows(s, past)[:n]; tp = _windows(t, past)[:n]; tall = _windows(t, past + future)[:n]
    refs = np.random.default_rng(seed).choice(n, min(n_refs, n), replace=False)
    return np.mean(_log_ball(np.hstack([sp, tall]), refs, eps) + _log_ball(tp, refs, eps)
                   - _log_ball(tall, refs, eps) - _log_ball(np.hstack([sp, tp]), refs, eps))
