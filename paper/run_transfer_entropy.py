"""Total transfer entropy in both directions (panels c and d of the simulation figure), and the independence control.

Usage:  python run_transfer_entropy.py PANEL N SEED        writes results/fig1_{PANEL}_N{N}_s{SEED}.npz
  PANEL = gte   two-tap Gaussian model, k = 2, eps = 1.0
          hte   coupled Henon maps, k = 2, eps = 0.4
          ind   independence control: mutual information of independent Gaussian sequences, k = 3, eps = 0.5
Paper:  gte and hte with N in 2000, 3000, 4000, 6000, 8000 and SEED in 0..4;
        ind with N in 2000, 8000, 32000 and SEED in 0..9.
All windows are reference windows up to N = 4000; 4000 random windows are used for longer orbits."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rtinfo as rt
from rtinfo import models

J, W, N_SURR, M_MAX = 8, 2, 20, 4000

if __name__ == "__main__":
    panel, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(10_000 + 97 * seed + N)
    refs = np.arange(N) if N <= M_MAX else np.sort(rng.choice(N, M_MAX, replace=False))
    out = dict(N=N, seed=seed, J=J, w=W, n_surr=N_SURR, m=len(refs))
    if panel == "ind":
        k, eps = 3, 0.5
        X, Y = models.two_tap(N, seed, a=0.0, b=0.0)                    # Y = s xi, independent of X
        shifts = rng.integers(W + 3 * k, N - 3 * k, N_SURR)
        tail, never = rt.mutual_information(X, Y, k, eps, J=J, w=W, refs=refs, shifts=shifts, return_never=True)
        disc = rt.mutual_information(X, Y, k, eps, J=J, w=W, refs=refs, shifts=shifts, censored="discard")
        out.update(k=k, eps=eps, tail=tail[0], disc=disc[0], cens=never[0], null_tail=tail[1:], null_disc=disc[1:])
    else:
        k, eps = 2, (1.0 if panel == "gte" else 0.4)
        X, Y = models.two_tap(N, seed) if panel == "gte" else models.henon(N, seed)
        out.update(k=k, eps=eps)
        for tag, (S, T) in (("xy", (X, Y)), ("yx", (Y, X))):
            shifts = rng.integers(W + 3 * k, N - 3 * k, N_SURR)        # the hypothesized source is shifted
            v, never = rt.total_transfer_entropy(S, T, k, eps, J=J, w=W, refs=refs, shifts=shifts, return_never=True)
            out.update({f"{tag}_value": v[0], f"{tag}_cens": never[0], f"{tag}_null": v[1:]})
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    np.savez(os.path.join(HERE, "results", f"fig1_{panel}_N{N}_s{seed}.npz"), **out)
    print(panel, N, seed, "done", flush=True)
