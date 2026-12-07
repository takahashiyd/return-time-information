"""Test models used in the paper, with their exact information rates where these are known (nats)."""
import numpy as np

__all__ = ["standardize", "two_tap", "two_tap_values", "hidden_mediator", "hidden_mediator_values", "henon"]


def standardize(v):
    """zero mean and unit variance"""
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / v.std()


def two_tap(n, seed=0, a=0.1, b=0.9, s=0.6, burn=100):
    """Two-tap Gaussian model: X_t i.i.d. N(0,1), Y_t = a X_t + b X_{t-1} + s xi_t. Returns standardized (X, Y)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n + burn + 1); xi = rng.standard_normal(n + burn + 1)
    y = np.empty(n + burn + 1); y[0] = a * x[0] + s * xi[0]; y[1:] = a * x[1:] + b * x[:-1] + s * xi[1:]
    return standardize(x[burn + 1:burn + 1 + n]), standardize(y[burn + 1:burn + 1 + n])


def two_tap_values(a=0.1, b=0.9, s=0.6):
    """Exact mutual information rate, Schreiber transfer entropy and total transfer entropy X -> Y of two_tap.
    The transfer entropies Y -> X are zero."""
    A = a * a + b * b + s * s; B = 2 * a * b; root = np.sqrt(A * A - B * B)
    sigma2 = 0.5 * (A + root)                                   # innovation variance of Y
    return dict(mi=0.5 * np.log(sigma2 / s ** 2), schreiber=0.5 * np.log(sigma2 / (a * a + s * s)),
                total=0.5 * np.log((1 - a * a / sigma2) * root / s ** 2))


def hidden_mediator(n, seed=0, phi=0.9, s=2.0, burn=500):
    """X drives Y only through a hidden variable: Z_t = phi Z_{t-1} + X_{t-1}, Y_t = Z_t + s xi_t, with X and xi
    i.i.d. N(0,1). Returns standardized (X, Y); Z is not returned."""
    rng = np.random.default_rng(seed); m = n + burn
    x = rng.standard_normal(m); z = np.zeros(m)
    for t in range(1, m):
        z[t] = phi * z[t - 1] + x[t - 1]
    y = z + s * rng.standard_normal(m)
    return standardize(x[burn:]), standardize(y[burn:])


def hidden_mediator_values(phi=0.9, s=2.0):
    """Exact Schreiber and total transfer entropy X -> Y of hidden_mediator (infinite pasts)."""
    c = s * s * (1 - phi * phi) - 1
    P = 0.5 * (-c + np.sqrt(c * c + 4 * s * s))                 # prediction variance of Z given the past of Y
    Pf = P * s * s / (P + s * s)                                # filtered variance
    g = phi * Pf / P
    Ps = (Pf - g * g * P) / (1 - g * g)                         # two-sided smoothing variance
    return dict(schreiber=0.5 * np.log(P / Pf), total=0.5 * np.log(P / Ps))


def henon(n, seed=0, c=0.3, burn=500):
    """Unidirectionally coupled Henon maps, X driving Y with coupling c:
    x_{t+1} = 1.4 - x_t^2 + 0.3 x_{t-1},   y_{t+1} = 1.4 - (c x_t + (1-c) y_t) y_t + 0.3 y_{t-1}.
    Returns standardized (X, Y)."""
    rng = np.random.default_rng(seed); m = n + burn + 2; x = np.zeros(m); y = np.zeros(m)
    x[0], x[1] = rng.uniform(-.1, .1, 2); y[0], y[1] = rng.uniform(-.1, .1, 2)
    for t in range(1, m - 1):
        x[t + 1] = 1.4 - x[t] ** 2 + 0.3 * x[t - 1]
        y[t + 1] = 1.4 - (c * x[t] + (1 - c) * y[t]) * y[t] + 0.3 * y[t - 1]
    return standardize(x[burn + 2:burn + 2 + n]), standardize(y[burn + 2:burn + 2 + n])
