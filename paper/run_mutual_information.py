"""Mutual information of the two-tap Gaussian model (panels a and b of the simulation figure).

For one orbit of length N, computes the return-time estimate at every tolerance of a grid and the nearest-neighbor
estimate, each with the same 20 time-shift surrogates.

Usage:  python run_mutual_information.py N SEED        writes results/mi_N{N}_s{SEED}.npz
Paper:  N in 500, 1000, 2000, 4000, 8000, 16000 and SEED in 0..7."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rtinfo as rt
from rtinfo import models, baselines

K, J, W, N_SURR = 3, 8, 2, 20
GRID = (0.5, 0.6, 0.75, 0.9, 1.0, 1.25)

if __name__ == "__main__":
    N, seed = int(sys.argv[1]), int(sys.argv[2])
    X, Y = models.two_tap(N, seed)
    shifts = np.random.default_rng(31_000 + 131 * seed + N).integers(W + 3 * K, N - 3 * K, N_SURR)
    out = dict(N=N, seed=seed)
    for eps in GRID:
        v, never = rt.mutual_information(X, Y, K, eps, J=J, w=W, shifts=shifts, return_never=True)
        out[f"rt{eps}_value"] = v[0]; out[f"rt{eps}_null"] = v[1:]; out[f"rt{eps}_never"] = never[0]
    out["ksg_value"] = baselines.mi_nearest_neighbors(X, Y, K, w=W)
    out["ksg_null"] = np.array([baselines.mi_nearest_neighbors(np.roll(X, int(s)), Y, K, w=W) for s in shifts])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    np.savez(os.path.join(HERE, "results", f"mi_N{N}_s{seed}.npz"), **out)
    print("mutual information", N, seed, "done", flush=True)
