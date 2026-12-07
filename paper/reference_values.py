"""Reference values quoted in the paper: exact rates of the models, and the fixed-resolution values of the
statistics obtained by counting matches on long orbits (about half an hour).

Usage:  python reference_values.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from rtinfo import models
from rtinfo.baselines import ball_mutual_information, ball_transfer_entropy

if __name__ == "__main__":
    v = models.two_tap_values()
    print(f"two-tap model, exact: MI rate {v['mi']:.4f}, Schreiber {v['schreiber']:.4f}, total {v['total']:.4f} nats")
    for s in (1.0, 4.0):
        v = models.hidden_mediator_values(0.9, s)
        print(f"hidden mediator, phi = 0.9, s = {s:g}, exact: Schreiber {v['schreiber']:.4f}, total {v['total']:.4f} nats")
    print("fixed-resolution mutual information, two-tap model, k = 3 (mean of two orbits of 400 000 samples)")
    orbits = [models.two_tap(400_000, seed) for seed in (123, 456)]
    for eps in (0.5, 0.6, 0.75, 0.9, 1.0, 1.25):
        print(f"  eps = {eps:<5g} {np.mean([ball_mutual_information(X, Y, 3, eps, seed=i) for i, (X, Y) in enumerate(orbits)]):.3f}")
    print("fixed-resolution total transfer entropy, k = 2 (one orbit of 300 000 samples)")
    X, Y = models.two_tap(300_000, 77)
    print(f"  two-tap, eps = 1.0   X->Y {ball_transfer_entropy(X, Y, 2, 1.0):.3f}   Y->X {ball_transfer_entropy(Y, X, 2, 1.0):+.3f}")
    X, Y = models.henon(300_000, 77)
    print(f"  Henon,   eps = 0.4   X->Y {ball_transfer_entropy(X, Y, 2, 0.4):.3f}   Y->X {ball_transfer_entropy(Y, X, 2, 0.4):+.3f}")
