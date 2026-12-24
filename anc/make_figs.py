"""Draw the figures of the paper from run_output.txt, the printed output of
experiments.py, and, for the rate figure, from the exact formulas. The figures
are written to the folder above this one.

    python make_figs.py rate spread rank block rot
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOG = os.path.join(HERE, "run_output.txt")

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "axes.linewidth": 0.7, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(os.path.join(ROOT, name), bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def rows(tag):
    out = []
    with open(LOG, encoding="utf-8") as f:
        for line in f:
            if line.startswith(tag + " "):
                out.append(line[len(tag) + 1:].strip())
    return out


def h4(r):
    if r <= 0:
        return 0.0
    return -r * math.log2(r) - (1 - r) * math.log2(1 - r) + r * math.log2(3)


def r_f(f):
    return 0.75 * (1 - math.sqrt(1 - 4 * f / 3))


def fig_rate():
    f = np.linspace(0, 0.5, 2001)
    single = 1 - 2 * f
    cliff = np.array([1 - h4(r_f(x)) for x in f])
    gv = np.array([1 - h4(x) for x in f])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.fill_between(f, np.clip(cliff, 0, None), single, where=single > np.clip(cliff, 0, None),
                    color="#f2c9a0", lw=0)
    ax.plot(f, single, color="#1f4e79", lw=1.6, label=r"$R=1-2f$")
    ax.plot(f[cliff >= 0], cliff[cliff >= 0], color="#a23b16", lw=1.6, ls="--", label=r"$R=1-h_4(r_f)$")
    ax.plot(f[gv >= 0], gv[gv >= 0], color="#3b6e3b", lw=1.6, ls=":", label=r"$R=1-h_4(f)$")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"observed fraction $f$")
    ax.set_ylabel(r"message rate $R$")
    ax.legend()
    save(fig, "fig_rate.pdf")
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if h4(r_f(mid)) < 1:
            lo = mid
        else:
            hi = mid
    print("Clifford limit at R=0: f = %.6f; h4(r_f)-1 at f=.49: %.6f" % (lo, h4(r_f(0.49)) - 1))


def fig_spread():
    d = json.loads(rows("SPREAD")[0])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    cols = ["#9ecae1", "#6baed6", "#2171b5", "#08306b"]
    for (n, v), c in zip(sorted(((int(k), v) for k, v in d.items())), cols):
        t = range(len(v["median"]))
        ax.plot(t, v["median"], color=c, lw=1.5, label=r"$n=10^{%d}$" % round(math.log10(n)))
        ax.fill_between(t, v["lo"], v["hi"], color=c, alpha=0.25, lw=0)
    ax.axhline(0.5, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("layers $t$")
    ax.set_ylabel("weight / $n$")
    ax.set_ylim(0, 0.56)
    ax.legend(loc="center left")
    save(fig, "fig_spread.pdf")
    for k, v in d.items():
        med = v["median"]
        print(k, "trials", v["trials"], "first t with median>.25:",
              next(i for i, x in enumerate(med) if x > 0.25), "final median", med[-1])


def fig_rank():
    recs = [json.loads(x) for x in rows("EXCESSROW")]
    recs.sort(key=lambda r: r["n"])
    ns = [r["n"] for r in recs]
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    styles = zip(["0.35", "0.45", "0.55", "0.65", "0.75"], ["o", "s", "^", "D", "v"],
                 ["#08306b", "#2171b5", "#6baed6", "#a23b16", "#3b6e3b"])
    for frac, mk, c in styles:
        ax.plot(ns, [r["sparse"][frac]["max_excess"] / r["n"] for r in recs], marker=mk, ms=4.5,
                color=c, lw=1.0, label=r"$s/n=%s$" % frac)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"largest excess / $n$")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5)
    save(fig, "fig_rank.pdf")
    for r in recs:
        print(r["n"], {k: v["max_excess"] for k, v in r["sparse"].items()})


def fig_block():
    blocks = json.loads(rows("BLOCKPART")[-1])
    marg = [json.loads(x) for x in rows("MARGROW")]
    fig, (a, c) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    bs = [d["b"] for d in blocks]
    a.plot(bs, [max(d["worst"]) for d in blocks], "o-", color="#a23b16", label="product vector found")
    a.plot(bs, [max(d["zero_input"]) for d in blocks], "s--", color="#1f4e79", label=r"$\psi=|0\cdots0\rangle$")
    a.set_yscale("log")
    a.set_xlabel(r"block size $l$")
    a.set_ylabel(r"largest $|\langle\psi|U^*PU|\psi\rangle|$")
    a.legend(fontsize=8.5)
    for b, col, mk in [(1, "#a23b16", "o"), (3, "#1f4e79", "s"), (6, "#3b6e3b", "^")]:
        sel = sorted((r for r in marg if r["b"] == b), key=lambda r: r["n"])
        n = [r["n"] for r in sel]
        c.plot(n, [r["random"]["max_tr"] for r in sel], marker=mk, color=col, ms=4, lw=1.1, label=r"$l=%d$" % b)
        if b == 1:
            # exact: the input which every block sends to |0> gives the output |0...0>
            worst = [2 * (1 - 2.0 ** (-r["e"])) for r in sel]
        else:
            worst = [r["adversarial"]["max_tr"] for r in sel]
        c.plot(n, worst, marker=mk, mfc="white", color=col, ms=4, lw=1.0, ls="--")
    sel = sorted((r for r in marg if r["b"] == 1), key=lambda r: r["n"])
    c.plot([r["n"] for r in sel], [r["haar_pred"] for r in sel], color="0.3", ls=":", lw=1.3, label="Haar value")
    c.set_yscale("log")
    c.set_xlabel(r"number of qubits $n$")
    c.set_ylabel(r"largest $\|\rho_E-d_E^{-1}I\|_1$")
    c.legend(fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_block.pdf")
    for d in blocks:
        print("b", d["b"], "worst", max(d["worst"]), "zero", max(d["zero_input"]), "samples", len(d["worst"]))
    for r in marg:
        print("b=%d n=%d e=%d rand %.3g adv %.3g haar %.3g" % (
            r["b"], r["n"], r["e"], r["random"]["max_tr"], r["adversarial"]["max_tr"], r["haar_pred"]))


def fig_rot():
    d = json.loads(rows("ROT")[0])
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.axhspan(min(h["min_eig"] for h in d["haar"]), max(h["max_eig"] for h in d["haar"]), color="0.85", lw=0)
    cols = ["#08306b", "#a23b16", "#3b6e3b", "#7b3294"]
    for i, run in enumerate(d["runs"]):
        th = [r["theta"] for r in run]
        ax.plot(th, [r["max_eig"] for r in run], marker="o", ms=3.5, lw=1.0, color=cols[i])
        ax.plot(th, [r["min_eig"] for r in run], marker="s", ms=3.5, lw=1.0, color=cols[i], mfc="white")
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.5)
    ax.set_yticks([0, 0.5, 1, 2, 4, 8, 16], ["0", "0.5", "1", "2", "4", "8", "16"])
    ax.set_ylim(bottom=-0.05)
    ax.set_xlabel(r"rotation angle $\theta$")
    ax.set_ylabel(r"extreme eigenvalues of $2^{|E|}\rho_E$")
    save(fig, "fig_rot.pdf")
    for run in d["runs"]:
        print([(r["theta"], round(r["min_eig"], 3), round(r["max_eig"], 3)) for r in run])
    print("haar", d["haar"])


if __name__ == "__main__":
    for w in sys.argv[1:] or ["rate", "spread", "rank", "block", "rot"]:
        globals()["fig_" + w]()
