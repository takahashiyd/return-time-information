"""One-call analyses with automatic settings.

    rt.mi_test(x, y)       mutual information between x and y, with its significance
    rt.te_test(x, y)       total transfer entropy in both directions, with their significance

Each process is prepared separately. A process whose values are all integers with at most `max_symbols` distinct
values is treated as symbolic and matched exactly (tolerance 0.5). Any other process is standardized, and its
tolerance is the smallest value of a grid at which at most 2% of the windows of the largest block never return.
The smallest lag searched, w, is the longest correlation time of the two processes. Significance comes from
circular time shifts of the source.
"""
import numpy as np
from .estimators import mutual_information, total_transfer_entropy, choose_tolerance, surrogate_test

__all__ = ["is_symbolic", "correlation_time", "mi_test", "te_test"]

GRID = (0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)


def _as_2d(x):
    x = np.asarray(x, dtype=float)
    return x[:, None] if x.ndim == 1 else x


def is_symbolic(x, max_symbols=32):
    """True if every value is an integer and there are at most max_symbols distinct values."""
    x = np.asarray(x, dtype=float)
    return bool(np.all(x == np.round(x)) and len(np.unique(x)) <= max_symbols)


def correlation_time(x, max_lag=None):
    """Smallest lag at which the autocorrelation of every column of x falls below 1/e (at least 1)."""
    x = _as_2d(x); n = len(x); max_lag = max_lag or max(1, n // 20); out = 1
    for col in x.T:
        c = col - col.mean()
        if not c.any():
            continue
        f = np.fft.rfft(c, 2 * n); acf = np.fft.irfft(f * np.conj(f))[:max_lag + 1]; acf = acf / acf[0]
        below = np.nonzero(acf < 1 / np.e)[0]
        out = max(out, int(below[0]) if len(below) else max_lag)
    return out


def _prepare(x, max_symbols):
    x = _as_2d(x)
    if is_symbolic(x, max_symbols):
        return x, True
    sd = x.std(axis=0); sd[sd == 0] = 1
    return (x - x.mean(axis=0)) / sd, False


def _settings(a, b, lengths, max_symbols, w, refs, max_refs):
    a, sa = _prepare(a, max_symbols); b, sb = _prepare(b, max_symbols); n = len(a)
    if len(b) != n:
        raise ValueError("the two processes must have the same length")
    if w is None:
        w = max(2, correlation_time(a), correlation_time(b))
    if refs is None and n > max_refs:
        refs = np.linspace(0, n - 1, max_refs).astype(np.int64)
    if sa and sb:
        eps = 0.5
    else:
        eps = choose_tolerance(a, b, lengths, grid=GRID, w=w, refs=refs,
                               fixed=(0.5 if sa else None, 0.5 if sb else None))
    return a, b, eps, w, refs, ("symbolic" if sa else "continuous", "symbolic" if sb else "continuous")


def _test(stat, a, b, k, eps, w, refs, n_surrogates, seed, J):
    r = surrogate_test(stat, a, b, k, eps, n_surrogates=n_surrogates, seed=seed,
                       min_shift=max(len(a) // 10, 5 * w), J=J, w=w, refs=refs)
    return dict(value=r["value"], z=r["z"], p_rank=r["p_rank"], null=r["null"], never_return=r["never_return"])


def mi_test(x, y, k=2, n_surrogates=20, seed=0, J=8, w=None, refs=None, max_refs=5000, max_symbols=32):
    """Mutual information per symbol between blocks of k samples of x and y, with time-shift surrogates.

    Returns a dict with the value (nats per symbol), the z-score against the surrogates, the fraction p_rank of
    surrogates at or above the value, the surrogate values, the fraction of joint windows that never return, and
    the settings used (k, eps, w, types). Recordings longer than max_refs samples use max_refs evenly spaced
    reference windows."""
    a, b, eps, w, refs, types = _settings(x, y, (k, k), max_symbols, w, refs, max_refs)
    out = _test(mutual_information, a, b, k, eps, w, refs, n_surrogates, seed, J)
    out.update(k=k, eps=eps, w=w, types=types)
    return out


def te_test(x, y, k=2, n_surrogates=20, seed=0, J=8, w=None, refs=None, max_refs=5000, max_symbols=32):
    """Total transfer entropy from x to y and from y to x, with past and future blocks of k samples.

    Returns {"x->y": ..., "y->x": ...}, each a dict as in mi_test with the value in nats. The tolerance of each
    direction is chosen from its own largest block (k samples of the source and 2k of the target)."""
    out = {}
    for name, (s, t) in (("x->y", (x, y)), ("y->x", (y, x))):
        a, b, eps, ww, rr, types = _settings(s, t, (k, 2 * k), max_symbols, w, refs, max_refs)
        r = _test(total_transfer_entropy, a, b, k, eps, ww, rr, n_surrogates, seed, J)
        r.update(k=k, eps=eps, w=ww, types=types)
        out[name] = r
    return out
