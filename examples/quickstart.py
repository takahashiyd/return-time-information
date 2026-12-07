"""Quick start: mutual information and total transfer entropy from a single orbit (about half a minute).

Usage:  python examples/quickstart.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rtinfo as rt
from rtinfo import models

# One orbit of a model in which X drives Y with a one-step delay (both series are standardized).
X, Y = models.two_tap(2000, seed=0)
exact = models.two_tap_values()

# ---- mutual information between blocks of k samples --------------------------------------------------------------
k = 3
eps = rt.choose_tolerance(X, Y, (k, k))                     # smallest tolerance with at most 2% never-returning windows
test = rt.surrogate_test(rt.mutual_information, X, Y, k, eps)
print(f"mutual information, k = {k}, eps = {eps}")
print(f"  estimate {test['value']:.3f} nats per symbol (rate of the model {exact['mi']:.3f}; the estimate is the value")
print(f"  at this block length and resolution, which is smaller)")
print(f"  surrogates {test['null'].mean():.3f} +- {test['null'].std():.3f},  z = {test['z']:.1f},  "
      f"windows that never return {100 * test['never_return']:.1f}%")

# ---- total transfer entropy in both directions ---------------------------------------------------------------------
k = 2
for name, (source, target) in (("X -> Y", (X, Y)), ("Y -> X", (Y, X))):
    eps = rt.choose_tolerance(source, target, (k, 2 * k))   # the largest block has k samples of the source, 2k of the target
    test = rt.surrogate_test(rt.total_transfer_entropy, source, target, k, eps)
    print(f"total transfer entropy {name}, k = {k}, eps = {eps}:  estimate {test['value']:+.3f} nats,  z = {test['z']:.1f}")
print(f"  (exact values of the model: {exact['total']:.3f} nats for X -> Y and 0 for Y -> X)")

# ---- Schreiber's single-step transfer entropy with the same estimator ---------------------------------------------
value = rt.transfer_entropy(X, Y, past=2, future=1, eps=1.0)
print(f"single-step transfer entropy X -> Y, history 2, eps = 1.0:  {value:.3f} nats")
