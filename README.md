# rtinfo: mutual information and total transfer entropy from return times

Code for the paper

> J.-R. Chazottes, S. Gallo and D. Y. Takahashi, *Mutual information and total transfer entropy from return times*.

The estimators use one orbit of two processes. They measure how long a block of consecutive samples takes to
recur, and combine the return times of joint and marginal blocks.

- **Mutual information** between blocks of `k` samples of two processes.
- **Total transfer entropy**, the information that the past of one process gives about the whole future block of
  the other beyond the other's own past. Schreiber's single-step transfer entropy is available with the same
  estimator.
- **Continuous, symbolic and mixed data.** A block recurs when it comes back within a tolerance `eps` (a dynamical,
  or Bowen, ball). Each process can have its own tolerance and several descriptors. With integer-coded symbols and
  `eps = 0.5` the match is exact.
- **Significance** from time-shift surrogates.

## Installation

Python 3.9 or later with NumPy 2.0 or later and SciPy. Matplotlib is needed only for the figures of the paper.

```
git clone https://github.com/takahashiyd/return-time-information.git
cd return-time-information
pip install -e .
```

Without installing, run the scripts from the repository folder; they find the package by themselves.

## Quick start

One call per analysis, with every setting chosen automatically:

```python
import rtinfo as rt

r = rt.mi_test(x, y)          # mutual information between x and y
print(r["value"], r["z"])     # estimate (nats per symbol) and z-score against time-shift surrogates

r = rt.te_test(x, y)          # total transfer entropy in both directions
print(r["x->y"]["z"], r["y->x"]["z"])
```

Each process is prepared on its own. Integer-valued series with few distinct values (spike trains, symbols,
behavioural states) are matched exactly. Other series are standardized, and their tolerance is the smallest one
at which at most 2% of the windows never return. The smallest lag searched is the longest correlation time of the
two series. The result also reports these settings (`eps`, `w`, `types`) and the fraction of windows that never
return. The block length is `k=2` by default.

The same analysis with every setting given explicitly:

```python
import rtinfo as rt
from rtinfo import models

X, Y = models.two_tap(2000, seed=0)          # X drives Y; both series are standardized

# mutual information between blocks of 3 samples
eps = rt.choose_tolerance(X, Y, (3, 3))      # smallest tolerance with at most 2% of windows never returning
test = rt.surrogate_test(rt.mutual_information, X, Y, 3, eps)
print(test["value"], test["z"])

# total transfer entropy in each direction, blocks of 2 samples
test = rt.surrogate_test(rt.total_transfer_entropy, X, Y, 2, 1.0)    # X -> Y
test = rt.surrogate_test(rt.total_transfer_entropy, Y, X, 2, 1.0)    # Y -> X
```

`python examples/quickstart.py` runs this example and prints the results (under a minute).

## Interactive demos

`docs/index.html` is a self-contained page with three simulations that run the estimators in the browser
(returns of a window, mutual information against surrogates, direction of the flow). Open it in any browser.

## Using it on your own data

1. **Format.** A process is a 1-D array of length `N`, or an array of shape `(N, D)` with one column per
   descriptor. Both processes must have the same length and sampling.
2. **Scale.** Tolerances are in the units of the data. Standardize continuous series (`models.standardize`), or
   replace them by normal scores if they have heavy tails. Code symbols as integers and use `eps = 0.5` for them;
   a pair `(eps_x, eps_y)` sets a different tolerance for each process.
3. **Block length `k`.** Start with 1 to 3. Longer blocks capture more structure but recur more rarely.
4. **Tolerance.** `choose_tolerance` returns the smallest tolerance at which at most 2% of the windows of the
   largest block never return. If many windows never return, the orbit is too short for that `k` and `eps`.
5. **Significance.** `surrogate_test` shifts the first process (the source, for a directed statistic) circularly
   in time and returns the value, the surrogate values, the z-score and the fraction of windows that never
   return. Set `min_shift` larger than the correlation times of the data.

## Functions

| Function | Purpose |
|---|---|
| `mi_test(x, y, k=2)` | mutual information with automatic settings and its significance |
| `te_test(x, y, k=2)` | total transfer entropy in both directions with automatic settings |
| `mutual_information(x, y, k, eps)` | mutual information per symbol between blocks of `k` samples (nats) |
| `total_transfer_entropy(source, target, k, eps)` | total transfer entropy with past and future blocks of `k` samples (nats) |
| `transfer_entropy(source, target, past, future, eps)` | general form; `future=1` is Schreiber's transfer entropy |
| `choose_tolerance(x, y, lengths)` | tolerance from the fraction of windows that never return |
| `never_return_fraction(x, y, lengths, eps)` | that fraction, for a joint block |
| `surrogate_test(statistic, x, y, ...)` | value, time-shift surrogates and z-score |
| `rtinfo.models` | test models and their exact information rates |
| `rtinfo.baselines` | nearest-neighbor estimators and fixed-resolution reference values |

Common options: `J` (which return is recorded, default 8), `w` (smallest lag searched, default 2; use a value
above the autocorrelation time for smooth signals), `refs` (start times of the reference windows, default all),
`censored` (`"tail"`, `"count"` or `"discard"` for windows that never return). Every function has a docstring.

**What the numbers mean.** The estimates are the values of the quantities at block length `k` and resolution
`eps`, in nats. They are below the limiting rates in general, and they should be compared with surrogates or
across conditions at the same `k` and `eps`.

**Cost.** Time and memory grow as the number of reference windows times `N`. An orbit of 2000 samples takes about
a second per evaluation. For long recordings pass a subset of reference windows with `refs`; memory is bounded by
processing the windows in chunks.

## Reproducing the paper

Everything is in `paper/`. The stored results are in `paper/results/`, so the figures can be redrawn without
rerunning the simulations.

```
cd paper
python make_figures.py          # writes figures/ and prints the numbers quoted in the text
python reference_values.py      # exact rates and fixed-resolution reference values
```

To recompute the results, run each script for the values listed in its header, for example

```
python run_mutual_information.py 2000 0      # one orbit of length 2000, seed 0
python run_transfer_entropy.py hte 4000 2    # coupled Henon maps
python run_censoring.py mi 1000 0
python run_film.py --eps 0.8 --set 1
python run_climate.py                        # downloads the climate records on first use
```

| Script | Figure |
|---|---|
| `run_mutual_information.py` | simulations figure, panels (a) and (b) |
| `run_transfer_entropy.py` | panels (c) and (d), and the independence control of the Supplemental Material |
| `run_film.py` | panel (e) |
| `run_climate.py` | climate figure (ENSO and global mean temperature) |
| `run_censoring.py` | supplemental figure on the windows that never return |
| `make_figures.py` | all figures, including the hidden-mediator figure, which is computed from exact formulas |

The random seeds are fixed, so the scripts reproduce the stored results exactly.

**Film data.** `paper/film/citizen_kane_descriptors.npz` contains, for each of the 171 761 frames of
*Citizen Kane* (1941, 23.976 frames per second), six image descriptors (`Fv`: mean luminance, luminance contrast,
motion energy, frame-to-frame change of luminance, horizontal and vertical components of the mean motion) and four
sound descriptors (`Fa`: logarithm of the RMS loudness, its frame-to-frame change, spectral centroid, logarithmic
spectral level). The film itself is not distributed.

## Tests

```
python -m pytest tests          # or: python tests/test_rtinfo.py
```

## Citation

If you use this code, please cite the paper above.

## License

MIT, see `LICENSE`.
