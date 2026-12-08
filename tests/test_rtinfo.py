"""Tests of the estimators.  Run with:  python -m pytest tests   (or:  python tests/test_rtinfo.py)"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
import rtinfo as rt
from rtinfo import models, baselines


def test_exact_values():
    v = models.two_tap_values()
    assert abs(v["mi"] - 0.5906) < 1e-4 and abs(v["schreiber"] - 0.5769) < 1e-4 and abs(v["total"] - 0.5834) < 1e-4
    v = models.hidden_mediator_values(0.9, 4.0)
    assert abs(v["schreiber"] - 0.0888) < 1e-4 and abs(v["total"] - 0.2362) < 1e-4
    v = models.hidden_mediator_values(0.0, 1.0)                       # memoryless mediator: the two measures coincide
    assert abs(v["schreiber"] - v["total"]) < 1e-12


def test_shifts_equal_rolled_series():
    X, Y = models.two_tap(400, 1); shifts = [60, 150]
    v = rt.mutual_information(X, Y, 2, 0.75, shifts=shifts)
    w = [rt.mutual_information(np.roll(X, s), Y, 2, 0.75) for s in [0] + shifts]
    assert np.allclose(v, w, atol=1e-12)
    v = rt.total_transfer_entropy(X, Y, 2, 1.0, shifts=shifts)
    w = [rt.total_transfer_entropy(np.roll(X, s), Y, 2, 1.0) for s in [0] + shifts]
    assert np.allclose(v, w, atol=1e-12)


def test_chunking_and_formats():
    X, Y = models.two_tap(400, 2)
    a = rt.mutual_information(X, Y, 2, 0.75); b = rt.mutual_information(X, Y, 2, 0.75, chunk=37)
    c = rt.mutual_information(X[:, None], Y[:, None], 2, (0.75, 0.75))
    assert abs(a - b) < 1e-12 and abs(a - c) < 1e-12
    assert abs(rt.total_transfer_entropy(X, Y, 2, 1.0) - rt.transfer_entropy(X, Y, 2, 2, 1.0)) < 1e-12


def test_stored_result_of_the_paper():
    f = os.path.join(ROOT, "paper", "results", "mi_N500_s0.npz")
    if not os.path.exists(f):
        return
    d = np.load(f); X, Y = models.two_tap(500, 0)
    shifts = np.random.default_rng(31_000 + 500).integers(2 + 9, 500 - 9, 20)
    v, never = rt.mutual_information(X, Y, 3, 1.0, shifts=shifts, return_never=True)
    assert abs(v[0] - d["rt1.0_value"]) < 1e-10 and np.allclose(v[1:], d["rt1.0_null"], atol=1e-10)
    assert abs(never[0] - d["rt1.0_never"]) < 1e-12
    assert abs(baselines.mi_nearest_neighbors(X, Y, 3) - d["ksg_value"]) < 1e-10


def test_detection_and_direction():
    X, Y = models.two_tap(1500, 3)
    assert rt.surrogate_test(rt.mutual_information, X, Y, 3, 1.0, n_surrogates=10)["z"] > 10
    assert rt.surrogate_test(rt.total_transfer_entropy, X, Y, 2, 1.0, n_surrogates=10)["z"] > 10
    assert abs(rt.surrogate_test(rt.total_transfer_entropy, Y, X, 2, 1.0, n_surrogates=10)["z"]) < 4


def test_fixed_resolution_value():
    X, Y = models.two_tap(6000, 4)                                    # fewer than 2% of the windows never return
    v, never = rt.mutual_information(X, Y, 3, 1.0, refs=np.arange(0, 6000, 3), return_never=True)
    assert never < 0.02 and abs(v - 0.260) < 0.02


def test_symbolic_and_tolerance_choice():
    rng = np.random.default_rng(0); x = rng.integers(0, 3, 1501)
    y = np.where(rng.random(1500) < 0.5, x[:-1], rng.integers(0, 3, 1500)).astype(float); x = x[1:].astype(float)
    assert rt.surrogate_test(rt.mutual_information, x, y, 2, 0.5, n_surrogates=10)["z"] > 8      # exact matching
    X, Y = models.two_tap(1000, 5)
    eps = rt.choose_tolerance(X, Y, (3, 3))
    assert rt.never_return_fraction(X, Y, (3, 3), eps) <= 0.02


def test_one_call_analyses():
    rng = np.random.default_rng(1); n = 1500
    s = (rng.random(n) < 0.1).astype(int); v = np.zeros(n)
    for t in range(1, n):
        v[t] = 0.8 * v[t - 1] + 2 * s[t - 1] + rng.standard_normal()
    assert rt.is_symbolic(s) and not rt.is_symbolic(v) and rt.correlation_time(v) > 1
    r = rt.te_test(s, v, n_surrogates=10)
    assert r["x->y"]["types"] == ("symbolic", "continuous") and r["x->y"]["z"] > 5 and r["y->x"]["z"] < 3
    X, Y = models.two_tap(800, 3)
    r = rt.mi_test(X, Y, k=2, n_surrogates=10)
    assert r["z"] > 5 and r["never_return"] <= 0.02


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok  ", name)
