"""Audio-visual mutual information in a feature film (panel e of the simulation figure).

Reads film/citizen_kane_descriptors.npz: Fv (N x 6 image descriptors per frame) and Fa (N x 4 sound descriptors).
Each descriptor is smoothed over 12 frames (0.5 s), replaced by its normal scores and standardized. The mutual
information between single frames (k = 1) is estimated on one set of 4000 reference windows and compared with the
same 50 surrogates, in which the soundtrack is circularly shifted by 60 to 360 s.

Usage:  python run_film.py --eps 0.8 --set 1 [--reverse]
        writes results/film/rs12_b{SET}_eps{EPS}.npz   (rev_rs12_... with --reverse)
Paper:  eps in 0.6, 0.7, 0.8, 0.9, 1.0;  sets 1..6;  sets 1..3 with --reverse (soundtrack reversed in time).
One run takes of the order of an hour on a desktop computer."""
import os, sys, time, argparse
import numpy as np
from scipy.stats import norm, rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rtinfo as rt

FPS, SMOOTH, N_REFS, N_SHIFTS, J, W = 23.976, 12, 4000, 50, 8, 72


def prepare(x):
    """12-frame centered moving average, normal scores, standardization"""
    x = np.convolve(np.pad(x.astype(float), (SMOOTH // 2, SMOOTH - 1 - SMOOTH // 2), mode="edge"),
                    np.ones(SMOOTH) / SMOOTH, "valid")
    x = norm.ppf((rankdata(x) - 0.5) / len(x))
    return (x - x.mean()) / (x.std() + 1e-9)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eps", type=float, required=True); p.add_argument("--set", type=int, default=1, choices=range(1, 7))
    p.add_argument("--reverse", action="store_true", help="reverse the soundtrack in time (control)")
    a = p.parse_args()
    d = np.load(os.path.join(HERE, "film", "citizen_kane_descriptors.npz"))
    image = np.column_stack([prepare(d["Fv"][:, j]) for j in range(d["Fv"].shape[1])])
    sound = np.column_stack([prepare(d["Fa"][:, j]) for j in range(d["Fa"].shape[1])])
    if a.reverse:
        sound = sound[::-1].copy()
    N = len(image); rng = np.random.default_rng(1)
    first = np.sort(rng.choice(N, N_REFS, replace=False))                 # windows excluded from the six sets below   
    shifts = rng.integers(int(60 * FPS), int(360 * FPS), N_SHIFTS)
    rest = np.random.default_rng(1001).permutation(np.setdiff1d(np.arange(N), first))
    refs = np.sort(rest[(a.set - 1) * N_REFS: a.set * N_REFS])           # disjoint sets of reference windows
    t0 = time.time()
    r = rt.surrogate_test(rt.mutual_information, sound, image, 1, a.eps, J=J, w=W, refs=refs, shifts=shifts)
    name = f"{'rev_' if a.reverse else ''}rs12_b{a.set}_eps{a.eps}.npz"
    os.makedirs(os.path.join(HERE, "results", "film"), exist_ok=True)
    np.savez(os.path.join(HERE, "results", "film", name), value=r["value"], null=r["null"], z=r["z"],
             nr=r["never_return"], refs=refs, shifts=shifts)
    print(f"{name}: value {r['value']:.4f}, surrogates {r['null'].mean():.4f} +- {r['null'].std():.4f}, z = {r['z']:.2f}, "
          f"never return {100 * r['never_return']:.1f}%, {time.time() - t0:.0f} s", flush=True)
