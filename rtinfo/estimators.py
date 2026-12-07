"""Return-time estimators of the mutual information and of the total transfer entropy from a single orbit.

Every block (a window of consecutive samples of one process, or of both) enters through the time its window takes to
return, for the J-th time, into its own dynamical (Bowen) ball of radius eps in the sup norm:

    h_B(t) = psi(T_J(t) - w + 1) - psi(J)        estimates   -log P(ball of block B around the window starting at t)

where psi is the digamma function, T_J(t) is the lag of the J-th return and w is the smallest lag searched.
Returns are searched circularly, so every window is watched for the same C = N - 2w + 1 lags.

    mutual information (per symbol)   (1/k) mean_t [ h_X + h_Y - h_XY ]
    total transfer entropy  S -> T    mean_t [ h_{T,2k} + h_{S,T;k} - h_{T,k} - h_{S,T;k,2k} ]

Windows that complete fewer than J returns use their number of returns n over the whole orbit, psi(C+1) - psi(n+1).
Windows that never return are right-censored observations. By default they receive the mean of h under an
exponential tail whose rate is the right-censored maximum-likelihood estimate (option censored="tail").

Data format: a process is a 1-D array of length N, or a 2-D array of shape (N, D) with one column per descriptor.
A block matches when every coordinate of every sample matches within the tolerance.
Tolerances: eps is a number, or a pair (eps_first, eps_second), each a number or one number per descriptor.
All values are in nats. Only numpy and scipy are required.
"""
import numpy as np
from scipy.special import digamma as psi

__all__ = ["mutual_information", "total_transfer_entropy", "transfer_entropy", "never_return_fraction",
           "choose_tolerance", "surrogate_test"]

EULER_GAMMA = 0.5772156649015329
_CHUNK_BYTES = 2e8          # memory used by one match matrix (chunk of reference windows x N lags)


# ----------------------------------------------------------------------------------------------------------------
# matching
# ----------------------------------------------------------------------------------------------------------------
def _as_process(x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("a process must be a 1-D array or a 2-D array of shape (N, D)")
    return x


def _as_eps(eps, d):
    e = np.atleast_1d(np.asarray(eps, dtype=float))
    if e.size == 1:
        e = np.repeat(e, d)
    if e.size != d:
        raise ValueError(f"expected one tolerance or {d} tolerances, got {e.size}")
    return e


def _split_eps(eps, da, db):
    """eps -> (per-descriptor tolerances of the first process, of the second process)"""
    if np.isscalar(eps):
        return _as_eps(eps, da), _as_eps(eps, db)
    if len(eps) != 2:
        raise ValueError("eps must be a number or a pair (eps_first, eps_second)")
    return _as_eps(eps[0], da), _as_eps(eps[1], db)


def _match(x, eps, length, w, rows):
    """M[i, l] is True when the window of `length` samples starting at rows[i] recurs at lag l (circularly):
    every coordinate of every sample differs by less than its tolerance. Lags below w and above N - w are excluded."""
    n = len(x); m = np.ones((len(rows), n), dtype=bool); lag = np.arange(n)
    for col, e in zip(x.T, eps):
        for i in range(length):
            a = col[(rows + i) % n]
            for s in range(0, len(rows), 512):
                idx = (rows[s:s + 512, None] + i + lag[None, :]) % n
                m[s:s + 512] &= np.abs(col[idx] - a[s:s + 512, None]) < e
    m[:, :w] = False; m[:, n - w + 1:] = False
    return m


def _row_stats(m, J):
    """per reference window: lag index of the J-th return (-1 if fewer than J), number of returns,
    lag index of the first return (-1 if none)"""
    c = np.cumsum(m, axis=1, dtype=np.int32); n = c[:, -1].astype(np.int64)
    ij = np.argmax(c >= J, axis=1); ij[n < J] = -1
    i1 = np.argmax(m, axis=1); i1[n == 0] = -1
    return ij, n, i1


# ----------------------------------------------------------------------------------------------------------------
# from return times to h = -log P(ball)
# ----------------------------------------------------------------------------------------------------------------
def _tail_rate(r1, returned, t0):
    """right-censored maximum-likelihood rate of an exponential tail beyond t0: number of first returns observed
    beyond t0 divided by the total time at risk beyond t0 (windows that never return included)"""
    exposure = np.clip(r1 - t0, 0, None).sum(); events = np.count_nonzero(returned & (r1 > t0))
    return events / exposure if events > 0 and exposure > 0 else None


def _h(stats, J, w, n, censored):
    """h for every reference window, and the fraction of windows that never return"""
    ij, cnt, i1 = stats; C = n - 2 * w + 1; ok = ij >= 0; out = np.empty(len(cnt))
    out[ok] = psi(ij[ok] - w + 1) - psi(J)
    out[~ok] = psi(C + 1) - psi(cnt[~ok] + 1)
    never = cnt == 0
    if censored == "tail" and never.any() and (~never).sum() >= 3:
        r1 = np.where(never, C, i1 - w + 1).astype(float); t0 = np.median(r1[~never])
        rate = _tail_rate(r1, ~never, t0) or (~never).sum() / r1.sum()
        x = np.linspace(0, 40 / rate, 20000); pdf = rate * np.exp(-rate * x)
        out[never] = np.trapezoid(psi(C + x) * pdf, x) / np.trapezoid(pdf, x) + EULER_GAMMA
    return out, never.mean()


# ----------------------------------------------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------------------------------------------
def _run(a, b, eps, terms, largest, J, w, refs, censored, shifts, chunk):
    """Average over reference windows of sum_i sign_i * h(block_i), for the data and for circular shifts of `a`.
    terms: list of (sign, length of the block of a or 0, length of the block of b or 0).
    largest: index of the term whose never-returning windows define the censored fraction.
    Returns (values, never-return fractions), one entry for shift 0 followed by one per shift."""
    if censored not in ("tail", "count", "discard"):
        raise ValueError('censored must be "tail", "count" or "discard"')
    a = _as_process(a); b = _as_process(b); n = len(a)
    if len(b) != n:
        raise ValueError("the two processes must have the same length")
    ea, eb = _split_eps(eps, a.shape[1], b.shape[1])
    refs = np.arange(n) if refs is None else np.asarray(refs, dtype=np.int64)
    sh = [0] + [int(s) for s in ([] if shifts is None else shifts)]
    if chunk is None:
        chunk = max(1, int(_CHUNK_BYTES // n))
    la = sorted({t[1] for t in terms if t[1]}); lb = sorted({t[2] for t in terms if t[2]})
    b_only = [i for i, t in enumerate(terms) if not t[1]]
    store = {(i, s): [np.empty(len(refs), np.int64) for _ in range(3)]
             for i, t in enumerate(terms) for s in (range(len(sh)) if t[1] else [0])}
    for c0 in range(0, len(refs), chunk):
        rows = refs[c0:c0 + chunk]; sl = slice(c0, c0 + chunk)
        mb = {L: _match(b, eb, L, w, rows) for L in lb}
        for i in b_only:
            for q, v in zip(store[(i, 0)], _row_stats(mb[terms[i][2]], J)): q[sl] = v
        for si, s in enumerate(sh):
            ma = {L: _match(a, ea, L, w, (rows - s) % n) for L in la}      # window t of the shifted a is window t-s
            for i, (_, ka, kb) in enumerate(terms):
                if ka:
                    m = ma[ka] & mb[kb] if kb else ma[ka]
                    for q, v in zip(store[(i, si)], _row_stats(m, J)): q[sl] = v
    values, never = [], []
    mode = "count" if censored == "discard" else censored
    for si in range(len(sh)):
        total = np.zeros(len(refs)); frac = 0.0; keep = None
        for i, (sign, ka, _) in enumerate(terms):
            st = store[(i, si if ka else 0)]; h, f = _h(st, J, w, n, mode); total += sign * h
            if i == largest:
                frac = f; keep = st[1] > 0
        values.append(total[keep].mean() if censored == "discard" else total.mean()); never.append(frac)
    return np.array(values), np.array(never)


def _mi_terms(k):
    return [(+1, k, 0), (+1, 0, k), (-1, k, k)], 2


def _te_terms(past, future):
    # source = a, target = b:   h(T, past+future) + h(S_past, T_past) - h(T_past) - h(S_past, T_{past+future})
    return [(+1, 0, past + future), (+1, past, past), (-1, 0, past), (-1, past, past + future)], 3


def _finish(values, never, scale, shifts, return_never):
    values = values * scale
    if shifts is None:
        return (values[0], never[0]) if return_never else values[0]
    return (values, never) if return_never else values


# ----------------------------------------------------------------------------------------------------------------
# public functions
# ----------------------------------------------------------------------------------------------------------------
def mutual_information(x, y, k, eps, J=8, w=2, refs=None, censored="tail", shifts=None, return_never=False,
                       chunk=None):
    """Mutual information per symbol between blocks of k samples of x and of y, at resolution eps (nats).

    x, y      processes of equal length N: 1-D arrays, or arrays (N, D) with one column per descriptor
    k         block length
    eps       tolerance of the dynamical balls: a number, or (eps_x, eps_y), in the units of the data
    J         index of the return that is recorded (J = 1 is the first return)
    w         smallest lag searched; lags below w are skipped so that a window does not match itself
    refs      start times of the reference windows (default: all N windows)
    censored  treatment of windows that never return: "tail" (censoring-calibrated exponential tail, default),
              "count" (a return placed at the end of the orbit) or "discard"
    shifts    optional circular time shifts of x. If given, the result is an array whose first entry is the
              estimate for the data and whose other entries are the estimates for x shifted by each value
    return_never  also return the fraction of windows whose joint block never returns
    """
    terms, largest = _mi_terms(k)
    v, c = _run(x, y, eps, terms, largest, J, w, refs, censored, shifts, chunk)
    return _finish(v, c, 1.0 / k, shifts, return_never)


def transfer_entropy(source, target, past, future, eps, J=8, w=2, refs=None, censored="tail", shifts=None,
                     return_never=False, chunk=None):
    """Information that `past` samples of the source give about the next `future` samples of the target, beyond
    the same `past` samples of the target (nats, not divided by the block length).
    future = 1 is Schreiber's transfer entropy with history `past`; future = past is the total transfer entropy.
    Other arguments as in mutual_information; shifts are applied to the source."""
    terms, largest = _te_terms(past, future)
    v, c = _run(source, target, eps, terms, largest, J, w, refs, censored, shifts, chunk)
    return _finish(v, c, 1.0, shifts, return_never)


def total_transfer_entropy(source, target, k, eps, **kwargs):
    """Total transfer entropy from source to target with past and future blocks of k samples (nats).
    Same as transfer_entropy(source, target, past=k, future=k, eps)."""
    return transfer_entropy(source, target, k, k, eps, **kwargs)


def never_return_fraction(x, y, lengths, eps, w=2, refs=None, chunk=None):
    """Fraction of reference windows whose joint block (lengths[0] samples of x and lengths[1] of y) never returns."""
    terms = [(+1, lengths[0], lengths[1])]
    return _run(x, y, eps, terms, 0, 1, w, refs, "count", None, chunk)[1][0]


def choose_tolerance(x, y, lengths, grid=(0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5), max_never=0.02, w=2, refs=None,
                     fixed=(None, None)):
    """Smallest tolerance of the grid at which at most max_never of the windows of the largest block never return.

    lengths   (samples of x, samples of y) in the largest block: (k, k) for the mutual information with blocks of k,
              (k, 2k) for the total transfer entropy from x to y
    fixed     (eps_x, None) or (None, eps_y) keeps a preset tolerance for one process and scans the other, for
              instance 0.5 for integer-coded symbols
    The grid is in the units of the data, so continuous series should be standardized first.
    Returns the tolerance in the form accepted by the estimators. If no value of the grid qualifies, the largest
    one is returned."""
    def form(e):
        return e if fixed == (None, None) else tuple(e if f is None else f for f in fixed)
    for e in grid:
        if never_return_fraction(x, y, lengths, form(e), w, refs) <= max_never:
            return form(e)
    return form(grid[-1])


def surrogate_test(statistic, x, y, *args, n_surrogates=20, shifts=None, min_shift=None, seed=0, **kwargs):
    """Significance of a statistic against time-shift surrogates.

    statistic   mutual_information, total_transfer_entropy or transfer_entropy
    x, y, *args, **kwargs   its arguments. The first process (the source, for a directed statistic) is shifted
    n_surrogates, seed      number of random circular shifts and the seed that draws them
    min_shift               shifts are drawn uniformly between min_shift and N - min_shift. It should exceed the
                            correlation times of both processes (default N // 10)
    shifts                  explicit shifts, used in place of random ones

    Returns a dict with the value for the data, the surrogate values `null`, the z-score
    (value - mean(null)) / std(null), the fraction p_rank of surrogates at or above the value, and the fraction
    never_return of windows whose largest block never returns in the data."""
    n = len(x)
    if shifts is None:
        lo = n // 10 if min_shift is None else int(min_shift)
        shifts = np.random.default_rng(seed).integers(lo, n - lo, n_surrogates)
    v, c = statistic(x, y, *args, shifts=shifts, return_never=True, **kwargs)
    null = v[1:]
    return dict(value=float(v[0]), null=null, z=float((v[0] - null.mean()) / null.std()),
                p_rank=float(np.mean(null >= v[0])), never_return=float(c[0]), shifts=np.asarray(shifts))
