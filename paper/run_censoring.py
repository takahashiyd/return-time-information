"""Three treatments of the windows that never return (supplemental figure), on the two-tap Gaussian model at
eps = 0.5, where censoring is heavy.
  disc   windows whose largest block never returns are discarded
  count  a return is placed at the end of the orbit
  tail   censoring-calibrated exponential tail (used everywhere else in the paper)

Usage:  python run_censoring.py PANEL N SEED        writes results/gain_{PANEL}_N{N}_s{SEED}.npz
  PANEL = mi   mutual information, k = 3;      te   total transfer entropy in both directions, k = 2
Paper:  mi with N in 1000, 2000, 4000, 8000, 16000 and SEED in 0..9;  te with N in 2000, 4000, 8000 and SEED in 0..4."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rtinfo as rt
from rtinfo import models

J, W, N_SURR, EPS = 8, 2, 20, 0.5
MODES = (("disc", "discard"), ("count", "count"), ("tail", "tail"))


def run(statistic, a, b, k, rng):
    shifts = rng.integers(W + 3 * k, len(a) - 3 * k, N_SURR); res = {}
    for key, mode in MODES:
        v, never = statistic(a, b, k, EPS, J=J, w=W, shifts=shifts, censored=mode, return_never=True)
        res[f"{key}_value"] = v[0]; res[f"{key}_null"] = v[1:]; res["cens"] = never[0]
    return res


if __name__ == "__main__":
    panel, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(20_000 + 97 * seed + N)
    X, Y = models.two_tap(N, seed)
    out = dict(N=N, seed=seed, J=J, w=W, n_surr=N_SURR, eps=EPS)
    if panel == "mi":
        out.update(k=3, **run(rt.mutual_information, X, Y, 3, rng))
    else:
        out.update(k=2, **{f"xy_{a}": v for a, v in run(rt.total_transfer_entropy, X, Y, 2, rng).items()},
                   **{f"yx_{a}": v for a, v in run(rt.total_transfer_entropy, Y, X, 2, rng).items()})
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    np.savez(os.path.join(HERE, "results", f"gain_{panel}_N{N}_s{seed}.npz"), **out)
    print(panel, N, seed, "done", flush=True)
