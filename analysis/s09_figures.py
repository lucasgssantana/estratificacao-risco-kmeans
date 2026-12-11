"""Step 9. Figures, drawn only from the published aggregated results."""
import json

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from erprofiles import style as S  # noqa: E402
from erprofiles.data import load_config  # noqa: E402

INKBLACK = "#1B1F23"
SCENARIOS = {"main_22": "All 22 dimensions", "without_duration_21": "Without Duration (21)",
             "alpha_ge_050_16": "Alpha ≥ .50 only (16)", "less_factors_13": "LESS-II as 5 factors (13)",
             "ders_erq_8": "DERS and ERQ only (8)"}
CONTRASTS = {"M2-M1": "PC1 vs DERS", "M4-M1": "DERS + profile vs DERS", "M3-M1": "Profile vs DERS",
             "M6-M1": "DERS + LESS-II total vs DERS", "M7-M1": "DERS + LESS-II factors vs DERS"}
OUTCOMES = {"depression": ("o", INKBLACK), "anxiety": ("s", S.SLATE), "stress": ("^", "#9AA5B1")}


def _json(ctx, name):
    return json.loads((ctx.out / f"{name}.json").read_text(encoding="utf-8"))


def _fmt_p(p):
    return "< .001" if p < .001 else f"= {p:.3f}".replace("0.", ".")


def hero(ctx):
    hist = pd.read_csv(ctx.out / "tables" / "pc1_histogram.csv")
    part = _json(ctx, "01_partition")
    thr = part["pca"]["proportional_cut"]["threshold"]
    n_low, n_high = part["sizes"]["2"]
    x0, x1 = hist.bin_left.min(), hist.bin_right.max()
    width_in = S.PAGE_IN
    ax_w = width_in * 0.94
    step_in = 0.25 * ax_w / (x1 - x0)
    tallest = int((hist.lower_profile + hist.higher_profile).max())
    ax_h = step_in * (tallest + 1.2)
    fig = plt.figure(figsize=(width_in, ax_h + 0.95))
    ax = fig.add_axes([0.03, 0.40 / (ax_h + 0.95), 0.94, ax_h / (ax_h + 0.95)])
    diam_pt = step_in * 72 * 0.86
    for _, r in hist.iterrows():
        cx = (r.bin_left + r.bin_right) / 2
        colours = [S.INK] * int(r.lower_profile) + [S.AMBER] * int(r.higher_profile)
        for j, c in enumerate(colours):
            ax.scatter(cx, j + 0.5, s=diam_pt ** 2, color=c, linewidths=0, zorder=3)
    ax.axvline(thr, color=INKBLACK, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(thr, tallest + 0.9, "  K-Means boundary", color=INKBLACK, ha="left", va="top",
            fontsize=S.SIZES[1])
    ax.text(x0 + 0.1, tallest * 0.95, f"Lower-distress profile\nn = {n_low}", color=S.INK, va="top",
            fontsize=S.SIZES[0])
    ax.text(x1 - 0.1, tallest * 0.95, f"Higher-distress profile\nn = {n_high}", color=S.AMBER, va="top",
            ha="right", fontsize=S.SIZES[0])
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, tallest + 1.2)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Overall emotion dysregulation, first principal component of 22 dimensions  →",
                  fontsize=S.SIZES[0])
    ax.set_title("Two profiles, one gradient: the K-Means split falls on a single severity axis "
                 "(each dot is one participant)", fontsize=S.SIZES[0], loc="left")
    return fig


def null_models(ctx):
    nm = _json(ctx, "02_null_models")
    main = nm["scenarios"]["main_22"]
    obs = main["observed"]["k2"]
    vec = {c: np.load(ctx.out / "null_distributions" / f"main_22__{c}.npy") for c in ("gaussian_k2", "copula_k2")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.PAGE_IN, 2.7), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.82})
    g, c = main["tests"]["gaussian_k2"], main["tests"]["copula_k2"]
    bins = np.linspace(min(v.min() for v in vec.values()), max(max(v.max() for v in vec.values()), obs) + 0.003, 60)
    a.hist(vec["copula_k2"], bins=bins, color=S.MIST, label=f"Copula null\np {_fmt_p(c['p'])}", zorder=1)
    a.hist(vec["gaussian_k2"], bins=bins, histtype="step", color=S.SLATE, lw=1.1,
           label=f"Gaussian null\np {_fmt_p(g['p'])}", zorder=2)
    a.axvline(obs, color=INKBLACK, lw=1.3, zorder=3)
    a.set_xlim(bins[0], 0.285)
    top = a.get_ylim()[1]
    a.text(obs + 0.002, top * 0.98, f"Observed\n{obs:.3f}", va="top", fontsize=S.SIZES[1], color=INKBLACK)
    a.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), handlelength=1.2, labelspacing=0.9)
    a.set_xlabel("Silhouette of K = 2 in data with no clusters")
    a.set_ylabel(f"Simulated data sets (of {g['replicates']:,})".replace(",", " "))
    a.set_title("Copula null covers the observed value")
    S.letter(a, "a", dx=-0.16)

    rows = [(SCENARIOS[k], nm["scenarios"][k]["tests"]["copula_k2"]) for k in SCENARIOS]
    ys = np.arange(len(rows))[::-1]
    for y, (lab, t) in zip(ys, rows):
        m = t["margin_over_p95"]
        filled = t["p"] < 0.05
        b.plot([0, m], [y, y], color=S.MIST, lw=1.2, zorder=1)
        b.scatter(m, y, s=36, color=S.SLATE if filled else S.PAPER, edgecolor=S.SLATE, lw=1.1, zorder=3)
        b.text(1.02, y, f"p {_fmt_p(t['p'])}", va="center", fontsize=S.SIZES[1], color=S.SLATE,
               transform=b.get_yaxis_transform())
    b.axvline(0, color=INKBLACK, lw=0.8)
    b.set_yticks(ys, [r[0] for r in rows])
    b.set_xlim(-0.012, 0.014)
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xlabel("Observed silhouette minus null 95th percentile")
    b.set_title("Margins stay small whichever dimensions enter")
    b.tick_params(axis="y", length=0)
    fig.canvas.draw()
    left = a.get_position().x1 + 0.045
    fig.text(left, b.get_position().y1 + 0.02, "b", fontweight="bold", fontsize=S.SIZES[0] + 1, va="bottom", ha="left")
    return fig


def detectability(ctx):
    det = _json(ctx, "08_detectability")
    cells = pd.DataFrame(det["cells"])
    bench = det["benchmark_split_of_one_normal_d"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.PAGE_IN, 2.7), gridspec_kw={"wspace": 0.35})
    styles = {"level": (S.AMBER, "o", "-", "Severity differs\n(level)"),
              "shape": (S.SLATE, "s", "--", "Pattern differs\n(shape)")}
    for direction, (c, mk, ls, lab) in styles.items():
        d = cells[cells.direction == direction].sort_values("d")
        half = 1.96 * d.detection_rate_mc_se
        err = [np.minimum(half, d.detection_rate), np.minimum(half, 1 - d.detection_rate)]
        a.errorbar(d.d, d.detection_rate, yerr=err, color=c, marker=mk, ls=ls,
                   ms=4, lw=1.2, capsize=0, elinewidth=0.8, label=lab)
        b.plot(d.d, d.median_ARI_true_vs_kmeans, color=c, marker=mk, ls=ls, ms=4, lw=1.2)
        b.fill_between(d.d, d.q25_ARI, d.q75_ARI, color=c, alpha=0.15, lw=0)
    for ax in (a, b):
        ax.axvline(bench, color=S.MIST, lw=1.0, zorder=0)
        ax.set_xlabel("True group separation (Mahalanobis d)")
        ax.margins(x=0.03)
    a.axhline(0.05, color=S.SLATE, lw=0.6, ls=":")
    b.text(bench + 0.12, 0.30, "d produced by splitting\none normal distribution", fontsize=S.SIZES[1],
           color=S.SLATE, va="center", ha="left")
    a.set_ylim(-0.03, 1.03)
    b.set_ylim(-0.05, 1.03)
    a.set_ylabel("Share detected (copula null, p < .05)")
    b.set_ylabel("Recovery of true groups (ARI)")
    a.set_title("Only very large severity gaps are detected")
    b.set_title("Pattern differences are never recovered")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.97), handlelength=1.6, labelspacing=0.8)
    S.letter(a, "a", dx=-0.16)
    S.letter(b, "b", dx=-0.16)
    return fig


def cross_validation(ctx):
    cv = _json(ctx, "06_cross_validation")
    fig, axes = plt.subplots(1, 2, figsize=(S.PAGE_IN, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    labels = list(CONTRASTS)
    base = np.arange(len(labels))[::-1]
    offs = {"depression": 0.2, "anxiety": 0.0, "stress": -0.2}
    for ax, metric, title in ((axes[0], "r2", "Out-of-sample ΔR² (95% CI)"), (axes[1], "auc", "Out-of-sample ΔAUC (95% CI)")):
        for out, (mk, col) in OUTCOMES.items():
            for y, key in zip(base, labels):
                c = cv[out]["contrasts"][key][f"nadeau_bengio_{metric}"]
                ax.plot(c["ci95"], [y + offs[out]] * 2, color=col, lw=1.1)
                ax.scatter(c["mean"], y + offs[out], marker=mk, color=col, s=18, zorder=3)
        ax.axvline(0, color=INKBLACK, lw=0.8)
        ax.set_xlabel(title)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.margins(x=0.06)
    axes[0].set_yticks(base, [CONTRASTS[k] for k in labels])
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_title("A continuous score outperforms the profile")
    handles = [Line2D([], [], marker=m, color=c, ls="-", lw=1.1, ms=4, label=o.capitalize()) for o, (m, c) in OUTCOMES.items()]
    axes[1].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handlelength=1.6,
                   columnspacing=1.0)
    return fig


def profiles(ctx):
    part = _json(ctx, "01_partition")
    cfg = load_config()["instruments"]
    labels = {n: s["label"] for i in ("ders", "eqr", "less") for n, s in cfg[i]["subscales"].items()}
    dims = cfg["clustering_dimensions"]
    cent = np.asarray(part["centroids_z"]["2"])
    rrb = {d: part["profiles"]["2"][d]["r_rb"] for d in dims}
    order = sorted(dims, key=lambda d: rrb[d])
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ys = np.arange(len(order))
    for y, d in zip(ys, order):
        i = dims.index(d)
        ax.plot([cent[0, i], cent[1, i]], [y, y], color=S.MIST, lw=1.6, zorder=1)
    ax.scatter(cent[0, [dims.index(d) for d in order]], ys, color=S.INK, s=20, zorder=3, label="Lower-distress (n = 135)")
    ax.scatter(cent[1, [dims.index(d) for d in order]], ys, color=S.AMBER, s=20, zorder=3, label="Higher-distress (n = 103)")
    ax.axvline(0, color=S.SLATE, lw=0.6)
    ax.set_yticks(ys, [labels[d] for d in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Mean standardised score (z)")
    ax.set_title("The profiles differ in level on almost every dimension")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.11), ncol=2, handletextpad=0.2, columnspacing=1.2)
    ax.margins(y=0.02, x=0.06)
    return fig


def participant_flow(ctx):
    f = _json(ctx, "04_stability")["multiple_imputation"]["flow"]
    fig, ax = plt.subplots(figsize=(S.PAGE_IN, 4.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, text, edge=S.SLATE, face=S.PAPER, weight="normal"):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                     boxstyle="round,pad=0.02,rounding_size=0.12", linewidth=0.9, edgecolor=edge, facecolor=face))
        ax.text(x, y, text, ha="center", va="center", fontsize=S.SIZES[1], fontweight=weight, color=INKBLACK,
                linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=S.SLATE))

    box(2.4, 9.3, 4.4, 0.9, f"Survey export: {f['export_rows']} rows")
    box(2.4, 7.6, 4.4, 1.4, f"Unique records: {f['union_ids']}\n({f['historical']} main database,\n{f['usp_only']} second source only)")
    box(2.4, 5.4, 4.4, 1.4, f"Main database: {f['historical_valid']} valid\n(1 removed for misaligned columns)")
    box(7.6, 5.4, 4.2, 1.4, f"Second source only: {f['usp_only']}\n{f['usp_only_eligible']} with at least one\nemotion-regulation item")
    box(5.1, 3.3, 2.6, 1.1, "Excluded: 3 with\nmissing items")
    box(2.4, 1.0, 4.4, 1.1, f"Analysed (complete cases)\nn = {f['complete_cases']}", edge=INKBLACK, weight="bold")
    box(7.6, 1.0, 4.2, 1.5, f"Multiple-imputation pool\nn = {f['imputation_pool']}\n({f['historical_valid']} main + {f['usp_only_eligible']} second source)",
        face="#F4F6F8")
    arrow(2.4, 8.85, 2.4, 8.3)
    arrow(2.4, 6.9, 2.4, 6.1)
    arrow(4.6, 7.4, 5.5, 6.1)
    arrow(2.4, 4.7, 2.4, 1.55)
    arrow(2.4, 3.3, 3.75, 3.3)
    arrow(7.6, 4.7, 7.6, 1.75)
    return fig

FIGURES = {"participant_flow": participant_flow, "hero_severity_axis": hero, "null_models": null_models, "detectability": detectability,
           "cross_validation": cross_validation, "profile_means": profiles}


def run(ctx, names=None):
    S.apply()
    folder = ctx.out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    made = {}
    for name in names or FIGURES:
        fig = FIGURES[name](ctx)
        path = folder / f"{name}.svg"
        fig.savefig(path, metadata={"Date": None, "Creator": None})
        made[name] = fig
    return made
