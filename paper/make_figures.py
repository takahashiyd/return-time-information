"""Figures of the paper from the stored results.

Reads results/ and writes figures/fig_simulations.pdf (mutual information, total transfer entropy, film),
figures/fig_censoring.pdf (three treatments of the windows that never return) and figures/fig_hidden_mediator.pdf
(exact total and single-step transfer entropy of the hidden-mediator channel) and, if results/climate.json exists,
figures/fig_climate.pdf (ENSO and global temperature). Prints the numbers quoted in the text.

Usage:  python make_figures.py"""
import os, sys, glob, re, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from rtinfo import models
os.chdir(HERE); os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm",
                     "lines.linewidth": 1.3, "errorbar.capsize": 2})
ORANGE, GREEN, NAVY, LIGHT, GREY, BAND = "#c0622b", "#2a7f62", "#1f3a68", "#8fa9cf", "#7a7a7a", "0.9"
TARGET_MI = 0.379            # fixed-resolution value, k=3, eps=0.5 (reference_values.py)
TARGET_TE = {"gte": (0.482, 0.0), "hte": (0.583, 0.012)}


def load(panel):
    rows = {}
    for f in glob.glob(f"results/fig1_{panel}_N*_s*.npz"):
        d = dict(np.load(f)); rows.setdefault(int(d["N"]), []).append(d)
    return dict(sorted(rows.items()))


def zof(v, null): return (v - null.mean()) / null.std()


def nfmt(x, _): return f"{int(x/1000)}k" if x >= 1000 else f"{int(x)}"


def logN(ax, Ns):
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(Ns)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(nfmt)); ax.set_xlabel(r"orbit length $N$")
    ax.set_xlim(Ns[0] / 1.3, Ns[-1] * 1.3)


def band(ax, lo=-2, hi=2):
    ax.axhspan(lo, hi, color=BAND, zorder=0, lw=0)


def pct_row(ax, xs, cs, color=GREY, y=0.035, label="never return"):
    """never-returning fractions as a row of small labels along the bottom of the panel"""
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for x, c in zip(xs, cs):
        ax.text(x, y, f"{100*c:.0f}%", transform=tr, ha="center", va="bottom", fontsize=6.5, color=color)
    if label:
        ax.text(0.01, y + 0.075, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=color)


MI_EPS = [0.5, 0.6, 0.75, 0.9, 1.0, 1.25]              # tolerance grid (run_mutual_information.py)
MI_REF = [0.379, 0.356, 0.325, 0.284, 0.260, 0.195]    # fixed-resolution values, k=3 (reference_values.py)
MI_FRAC = 0.02                                         # largest admitted fraction of windows that never return


def mi_load():
    rows = {}
    for f in glob.glob("results/mi_N*_s*.npz"):
        d = np.load(f); rows.setdefault(int(d["N"]), []).append(d)
    return dict(sorted(rows.items()))


def mi_sel(d):
    """smallest tolerance of the grid at which at most MI_FRAC of the joint windows never return"""
    for e in MI_EPS:
        if float(d[f"rt{e}_never"]) <= MI_FRAC: return e
    return MI_EPS[-1]


def mi_panels(a, b):
    rows = mi_load(); Ns = list(rows); zk = lambda d, key: zof(float(d[key + "_value"]), d[key + "_null"])
    a.plot(MI_EPS, MI_REF, "k--", lw=0.9, label="fixed-resolution value", zorder=1)
    for N, col in zip((Ns[0], 2000, Ns[-1]), (LIGHT, ORANGE, NAVY)):
        m = np.array([np.mean([float(d[f"rt{e}_value"]) for d in rows[N]]) for e in MI_EPS])
        s = np.array([np.std([float(d[f"rt{e}_value"]) for d in rows[N]]) for e in MI_EPS])
        ok = np.array([np.mean([float(d[f"rt{e}_never"]) for d in rows[N]]) for e in MI_EPS]) <= MI_FRAC
        a.errorbar(MI_EPS, m, s, fmt="-", color=col, lw=1.0, zorder=2)
        a.plot(np.array(MI_EPS)[ok], m[ok], "o", color=col, ms=4.5, label=fr"$N={N}$", zorder=3)
        a.plot(np.array(MI_EPS)[~ok], m[~ok], "o", color=col, mfc="white", ms=4.5, zorder=3)
    a.plot([], [], "o", color=GREY, mfc="white", ms=4.5, label=r"more than $2\%$ never return")
    a.set_xticks(MI_EPS); a.set_xticklabels([f"{e:g}" for e in MI_EPS]); a.set_xlabel(r"tolerance $\epsilon$")
    a.set_ylabel(r"$\widehat{\mathrm{MI}}{}^{\epsilon}_k$ (nats)"); a.legend(frameon=False, loc="upper right")
    a.set_title("(a) mutual information, Gaussian")
    zs = [[zk(d, f"rt{mi_sel(d)}") for d in rows[N]] for N in Ns]; z5 = [[zk(d, "rt0.5") for d in rows[N]] for N in Ns]
    zn = [[zk(d, "ksg") for d in rows[N]] for N in Ns]
    for zz, col, mk, lab in ((zs, GREEN, "o-", r"$\epsilon$ chosen from the orbit"), (z5, ORANGE, "s-", r"$\epsilon=0.5$"),
                             (zn, GREY, "^--", "nearest neighbors")):
        b.errorbar(Ns, [np.mean(v) for v in zz], [np.std(v) for v in zz], fmt=mk, color=col, ms=4, label=lab)
    chosen = [max(set(c), key=c.count) for c in ([mi_sel(d) for d in rows[N]] for N in Ns)]
    tr = matplotlib.transforms.blended_transform_factory(b.transData, b.transAxes)
    for N, e in zip(Ns, chosen): b.text(N, 0.035, f"{e:g}", transform=tr, ha="center", va="bottom", fontsize=6.5, color=GREEN)
    b.text(0.01, 0.11, r"chosen $\epsilon$", transform=b.transAxes, ha="left", va="bottom", fontsize=6.5, color=GREEN)
    logN(b, Ns); b.set_yscale("log"); b.set_ylim(1.2, 600); b.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    b.set_ylabel(r"detection $z$"); b.legend(frameon=False, loc="upper left"); b.set_title("(b) detection, Gaussian")
    return Ns, rows, zs, z5, zn, chosen


def te_panel(ax, panel, title):
    rows = load(panel); Ns = list(rows); res = {}
    for dirn, col, mk, ls, lab in [("xy", NAVY, "o", "-", r"$X\!\to\!Y$"), ("yx", LIGHT, "o", "--", r"$Y\!\to\!X$")]:
        z = [[zof(d[f"{dirn}_value"], d[f"{dirn}_null"]) for d in rows[N]] for N in Ns]
        ax.errorbar(Ns, [np.mean(x) for x in z], [np.std(x) for x in z], fmt=mk + ls, color=col, ms=4, label=lab)
        res[dirn] = dict(z=z, v=[[float(d[f"{dirn}_value"]) for d in rows[N]] for N in Ns],
                         c=[[float(d[f"{dirn}_cens"]) for d in rows[N]] for N in Ns])
    band(ax); ax.axhline(0, color=GREY, lw=0.5)
    ax.set_ylabel(r"directed $z$"); logN(ax, Ns); ax.legend(frameon=False, loc="upper left"); ax.set_title(title)
    return Ns, res


def conf(name):
    """results/film/<name>.npz from run_film.py"""
    f = f"results/film/{name}.npz"
    if not os.path.exists(f): return None
    d = np.load(f); return dict(value=float(d["value"]), null=d["null"], nr=float(d["nr"]), z=zof(float(d["value"]), d["null"]))


def film_panel(ax):
    """Pooled z over disjoint sets of 4000 reference windows (same 50 shifts), single-set z as dots, reversed control."""
    EPS = (0.6, 0.7, 0.8, 0.9, 1.0)
    def pool(tag, nb):
        out = {}
        for e in EPS:
            bl = [conf(f"{tag}_b{b}_eps{e}") for b in range(1, nb + 1)]
            if all(bl):
                v = np.mean([x["value"] for x in bl]); n = np.mean([x["null"] for x in bl], axis=0)
                out[e] = dict(z=zof(v, n), zs=[x["z"] for x in bl], nr=np.mean([x["nr"] for x in bl]))
        return out
    main, rev = pool("rs12", 6), pool("rev_rs12", 3)
    eps = sorted(main)
    for i, e in enumerate(eps):
        ax.plot([e] * len(main[e]["zs"]), main[e]["zs"], "o", color=ORANGE, alpha=0.35, ms=3, mew=0,
                label="single set" if i == 0 else None)
    ax.plot(eps, [main[e]["z"] for e in eps], "o-", color=ORANGE, ms=4.5, label=r"$6$ sets pooled", zorder=5)
    if rev:
        er = sorted(rev)
        ax.plot(er, [rev[e]["z"] for e in er], "x:", color=GREY, ms=5, label="reversed audio")
    print("film pooled z:", {e: round(main[e]["z"], 2) for e in eps}, "rev:", {e: round(rev[e]["z"], 2) for e in rev},
          "single min-max:", {e: (round(min(main[e]["zs"]), 2), round(max(main[e]["zs"]), 2)) for e in eps},
          "nr:", {e: round(main[e]["nr"], 3) for e in eps})
    band(ax); ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xlim(0.55, 1.05); ax.set_ylim(-4.5, 14.5); pct_row(ax, eps, [main[e]["nr"] for e in eps])
    ax.set_xlabel(r"tolerance $\epsilon$"); ax.set_ylabel(r"detection $z$")
    ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.8, handletextpad=0.4, labelspacing=0.25)
    ax.set_title(r"(e) $\it{Citizen\ Kane}$")
    return main, rev


fig = plt.figure(figsize=(7.0, 4.9)); gs = fig.add_gridspec(2, 6)
mi = mi_panels(fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]))
gte = te_panel(fig.add_subplot(gs[1, 0:2]), "gte", "(c) total TE, Gaussian")
hte = te_panel(fig.add_subplot(gs[1, 2:4]), "hte", "(d) total TE, Hénon")
film = film_panel(fig.add_subplot(gs[1, 4:6]))
fig.tight_layout(w_pad=0.9, h_pad=1.4)
fig.savefig("figures/fig_simulations.pdf"); fig.savefig("figures/fig_simulations.png", dpi=140)

# ---- three treatments of the windows that never return (run_censoring.py) ----
def gload(panel):
    rows = {}
    for f in glob.glob(f"results/gain_{panel}_N*_s*.npz"):
        d = dict(np.load(f)); rows.setdefault(int(d["N"]), []).append(d)
    return dict(sorted(rows.items()))


VARS = [("disc", "#4a7fc1", "o", "discard"), ("count", "#8a8a8a", "D", "whole-orbit count"), ("tail", ORANGE, "s", "calibrated tail")]
gmi, gte_ = gload("mi"), gload("te")
gain_table = {}
if gmi:
    fg, (b1, b2, b3) = plt.subplots(1, 3, figsize=(7.0, 2.6))
    Ns = list(gmi)
    for key, col, mk, lab in VARS:
        vals = [[float(d[f"{key}_value"]) for d in gmi[N]] for N in Ns]
        zz = [[zof(d[f"{key}_value"], d[f"{key}_null"]) for d in gmi[N]] for N in Ns]
        gain_table[("mi", key)] = (vals, zz)
        b1.errorbar(Ns, [np.mean(x) for x in vals], [np.std(x) for x in vals], fmt=mk + "-", color=col, ms=3.5, label=lab)
        b2.errorbar(Ns, [np.mean(x) for x in zz], [np.std(x) for x in zz], fmt=mk + "-", color=col, ms=3.5, label=lab)
    b1.axhline(TARGET_MI, color="k", ls="--", lw=0.8, label="ball-level value")
    b1.set_ylim(0.33, None); pct_row(b1, Ns, [np.mean([d["cens"] for d in gmi[N]]) for N in Ns])
    b1.set_ylabel(r"$\widehat{\mathrm{MI}}{}^{\epsilon}_k$ (nats)"); b1.set_title("(a) MI magnitude"); logN(b1, Ns)
    b1.legend(frameon=False, loc="upper right")
    band(b2); b2.set_ylabel(r"detection $z$"); b2.set_title("(b) MI detection"); logN(b2, Ns)
    if gte_:
        Nt = list(gte_)
        for key, col, mk, lab in VARS:
            for dirn, ls, fill in [("xy", "-", col), ("yx", "--", "white")]:
                zz = [[zof(d[f"{dirn}_{key}_value"], d[f"{dirn}_{key}_null"]) for d in gte_[N]] for N in Nt]
                gain_table[("te", dirn, key)] = zz
                b3.errorbar(Nt, [np.mean(x) for x in zz], [np.std(x) for x in zz], fmt=mk + ls, color=col, mfc=fill, ms=3.5)
        band(b3); b3.axhline(0, color=GREY, lw=0.5)
        b3.set_ylabel(r"directed $z$"); b3.set_title("(c) total TE detection"); logN(b3, Nt)
        b3.text(0.03, 0.97, r"filled: $X\!\to\!Y$" "\n" r"open: $Y\!\to\!X$", transform=b3.transAxes, va="top", fontsize=7)
    fg.tight_layout(w_pad=1.2)
    fg.savefig("figures/fig_censoring.pdf"); fg.savefig("figures/fig_censoring.png", dpi=140)

# ---- numbers for the text ----
print("MI (a,b): N, orbits, chosen eps, z chosen, z eps=0.5, z nearest neighbors, never-return at 0.5 and at chosen eps, value minus reference")
for i, N in enumerate(mi[0]):
    L = mi[1][N]
    print(f"  {N:6d} {len(L)} {mi[5][i]:g}  {np.mean(mi[2][i]):6.1f}+-{np.std(mi[2][i]):.1f}  {np.mean(mi[3][i]):6.1f}+-{np.std(mi[3][i]):.1f}  {np.mean(mi[4][i]):6.1f}+-{np.std(mi[4][i]):.1f}"
          f"  {np.mean([float(d['rt0.5_never']) for d in L]):.3f} {np.mean([float(d[f'rt{mi_sel(d)}_never']) for d in L]):.3f}"
          f"  {np.mean([float(d[f'rt{mi_sel(d)}_value']) - MI_REF[MI_EPS.index(mi_sel(d))] for d in L]):+.4f}")
for name, (Ns2, res) in [("Gaussian total transfer entropy (c)", gte), ("Henon total transfer entropy (d)", hte)]:
    print(name)
    for i, N in enumerate(Ns2):
        print(f"  {N:6d} X->Y v {np.mean(res['xy']['v'][i]):.3f} z {np.mean(res['xy']['z'][i]):6.1f}±{np.std(res['xy']['z'][i]):.1f} nr {np.mean(res['xy']['c'][i]):.3f}"
              f" | Y->X v {np.mean(res['yx']['v'][i]):+.3f} z {np.mean(res['yx']['z'][i]):5.1f}±{np.std(res['yx']['z'][i]):.1f} nr {np.mean(res['yx']['c'][i]):.3f}")
if gmi:
    print("censoring figure, MI: N, never-return, then value/z for disc, count, tail")
    for i, N in enumerate(gmi):
        print(f"  {N:6d} {np.mean([d['cens'] for d in gmi[N]]):.3f}  " + "  ".join(
            f"{k}: {np.mean(gain_table[('mi', k)][0][i]):.4f}/{np.mean(gain_table[('mi', k)][1][i]):5.1f}" for k, *_ in VARS))
if gte_:
    print("censoring figure, TE (eps=0.5): N, never-return xy/yx, then z for disc, count, tail (X->Y | Y->X)")
    for i, N in enumerate(gte_):
        print(f"  {N:6d} {np.mean([d['xy_cens'] for d in gte_[N]]):.3f}/{np.mean([d['yx_cens'] for d in gte_[N]]):.3f}  " + "  ".join(
            f"{k}: {np.mean(gain_table[('te', 'xy', k)][i]):5.1f} | {np.mean(gain_table[('te', 'yx', k)][i]):5.1f}" for k, *_ in VARS))
ind = load("ind")
print("independence control: N, value, null mean, z")
for N, r in ind.items():
    print(f"  {N:6d} {np.mean([d['tail'] for d in r]):.4f} {np.mean([d['null_tail'].mean() for d in r]):.4f} "
          f"z {np.mean([zof(d['tail'], d['null_tail']) for d in r]):+.2f} (range {min(zof(d['tail'], d['null_tail']) for d in r):+.2f}..{max(zof(d['tail'], d['null_tail']) for d in r):+.2f})")

# ---- hidden-mediator channel: exact total and single-step transfer entropy ----
fl, ax = plt.subplots(figsize=(3.4, 2.7)); phi = np.linspace(0, 0.97, 200)
for sn, col, shade in ((1.0, "#1f5fbf", "#1f5fbf"), (4.0, "#c1121f", "#c1121f")):
    v = [models.hidden_mediator_values(p, sn) for p in phi]
    tot = np.array([q["total"] for q in v]); ts = np.array([q["schreiber"] for q in v])
    ax.plot(phi, tot, "-", color=col, lw=1.8, label=fr"$\mathrm{{T}}$, $s={sn:g}$")
    ax.plot(phi, ts, "--", color=col, lw=1.3, label=fr"$\mathrm{{T}}_{{\mathrm{{S}}}}$, $s={sn:g}$")
    ax.fill_between(phi, ts, tot, color=shade, alpha=0.13, lw=0)
ax.set_xlim(0, 0.97); ax.set_ylim(0, None); ax.set_xlabel(r"hidden memory $\phi$"); ax.set_ylabel("directed transfer entropy (nats)")
ax.legend(frameon=False, ncol=2, loc="upper left", columnspacing=1.0, handlelength=1.6)
fl.tight_layout(); fl.savefig("figures/fig_hidden_mediator.pdf"); fl.savefig("figures/fig_hidden_mediator.png", dpi=140)


# climate: total transfer entropy between ENSO and the detrended global temperature (run_climate.py)
if os.path.exists("results/climate.json"):
    import json
    cl = json.load(open("results/climate.json")); K = sorted(int(k) for k in cl["te"])
    fc, ax = plt.subplots(figsize=(3.4, 2.3)); band(ax); ax.axhline(0, color=GREY, lw=0.5)
    for key, col, ls, lab in (("enso->gmst", NAVY, "-", r"ENSO$\to$GMST"), ("gmst->enso", LIGHT, "--", r"GMST$\to$ENSO")):
        ax.plot(K, [cl["te"][str(k)][key]["z"] for k in K], "o" + ls, color=col, ms=4.5, label=lab)
    ax.set_xticks(K); ax.set_xlim(0.7, K[-1] + 0.3); ax.set_ylim(-2.5, 7.5)
    ax.set_xlabel(r"block length $k$ (months)"); ax.set_ylabel(r"directed $z$"); ax.legend(frameon=False, loc="upper left")
    fc.tight_layout(); fc.savefig("figures/fig_climate.pdf"); fc.savefig("figures/fig_climate.png", dpi=140)
    print("climate z:", {k: (round(cl["te"][str(k)]["enso->gmst"]["z"], 1), round(cl["te"][str(k)]["gmst->enso"]["z"], 1)) for k in K})
