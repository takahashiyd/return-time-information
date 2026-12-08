"""Directed coupling between ENSO and the global mean surface temperature (climate figure of the paper).

Downloads, if not present in climate/, the monthly Nino3.4 index of NOAA ERSSTv5 (KNMI Climate Explorer) and the
HadCRUT5 global monthly temperature anomaly (version 5.0.2.0, Met Office Hadley Centre). Uses the months common to
both from January 1880 on. The warming trend is removed from the temperature by subtracting its centered running
mean over 121 months (reflected at the ends). For block lengths k = 1..4 the total transfer entropy is tested in both
directions with rt.te_test (tolerance by the 2% rule, minimum return lag equal to the correlation time, J = 8) against
100 time-shift surrogates.

Usage:  python run_climate.py        writes results/climate.json
One run takes a few minutes on a desktop computer."""
import os, sys, json, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rtinfo as rt

URLS = {"iersst_nino3.4a.dat": "https://climexp.knmi.nl/data/iersst_nino3.4a.dat",
        "hadcrut5_global_monthly.csv": "https://www.metoffice.gov.uk/hadobs/hadcrut5/data/HadCRUT.5.0.2.0/analysis/"
                                       "diagnostics/HadCRUT.5.0.2.0.analysis.summary_series.global.monthly.csv"}
N_SURROGATES, HALF_WINDOW = 100, 60


def load(folder):
    os.makedirs(folder, exist_ok=True)
    for name, url in URLS.items():
        if not os.path.exists(os.path.join(folder, name)):
            urllib.request.urlretrieve(url, os.path.join(folder, name))
    n34 = np.loadtxt(os.path.join(folder, "iersst_nino3.4a.dat"), comments="#")
    t34 = np.round((n34[:, 0] - 1854) * 12).astype(int) + 1854 * 12
    g = np.genfromtxt(os.path.join(folder, "hadcrut5_global_monthly.csv"), delimiter=",", skip_header=1,
                      dtype=None, encoding=None)
    tg = np.array([int(s[:4]) * 12 + int(s[5:7]) - 1 for s in g["f0"]]); temp = g["f1"].astype(float)
    common = np.intersect1d(t34, tg); common = common[common >= 1880 * 12]
    x = n34[np.searchsorted(t34, common), 1]; temp = temp[np.searchsorted(tg, common)]
    h = HALF_WINDOW
    padded = np.concatenate([temp[h:0:-1], temp, temp[-2:-h - 2:-1]])
    y = temp - np.convolve(padded, np.ones(2 * h + 1) / (2 * h + 1), "valid")
    return x, y, common


if __name__ == "__main__":
    os.chdir(HERE); os.makedirs("results", exist_ok=True)
    x, y, months = load("climate")
    out = dict(months=len(x), start=f"{months[0] // 12}-{months[0] % 12 + 1:02d}",
               end=f"{months[-1] // 12}-{months[-1] % 12 + 1:02d}", te={})
    keys = ("value", "z", "p_rank", "eps", "w", "never_return")
    for k in (1, 2, 3, 4):
        te = rt.te_test(x, y, k=k, n_surrogates=N_SURROGATES)
        out["te"][k] = {"enso->gmst": {a: te["x->y"][a] for a in keys}, "gmst->enso": {a: te["y->x"][a] for a in keys}}
        print(k, json.dumps(out["te"][k], default=float), flush=True)
    json.dump(out, open("results/climate.json", "w"), default=float, indent=1)
