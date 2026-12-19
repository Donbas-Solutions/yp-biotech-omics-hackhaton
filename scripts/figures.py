#!/usr/bin/env python
"""Draw the figures of README.md and docs/ into docs/assets/ (light and dark SVG).

    python scripts/figures.py data pools
    python scripts/figures.py results differences actives --oof reports/local/oof_ensemble.csv

``data`` and ``pools`` read the organizer training table. ``results`` reads reports/cv_ensemble.json
and the held-out predictions written by ``ires-screen evaluate --save-oof``. ``differences`` and
``actives`` read the held-out predictions and the training table.

Every figure that depends on held-out predictions first rescores them with ``score_oof`` and stops
if any total, per-cell score or pairwise correlation differs from the report, so a plot cannot
drift away from the numbers quoted in the documentation. Needs the ``plots`` extra.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_curve

from ires_screen.config import Config
from ires_screen.constants import CELL_PAIRS, CELL_TYPES, LOG2_COLS, R_HI
from ires_screen.data import log2_targets, read_train
from ires_screen.evaluation import PRIMARY_REPORT, evaluation_split, score_oof
from ires_screen.models.pools import discover_pools
from ires_screen.paths import train_path

FIGURES = ("data", "pools", "results", "differences", "actives")
NEEDS_PREDICTIONS = {"results", "differences", "actives"}
CELL_NAMES = {"mtubes": "Myotubes", "tcell": "CD8+ T cells", "hepa": "Hepatocytes"}
BLOCKS = (
    ("S1", "Detection", 21),
    ("S2", "Ranking of actives", 18),
    ("S3", "Magnitude", 15),
    ("S4", "Cell-type differences", 21),
)
MODELS = (
    ("kernel_pool_calibrated_leaflet_rhi", "Kernel/pool stack", "grey"),
    ("tree_heads_calibrated_leaflet_rhi", "Tree heads", "amber"),
    ("lgbm_heads_raw_leaflet_rhi", "LightGBM heads", "slate"),
    (PRIMARY_REPORT, "Ensemble", "accent"),
)
PALETTES = {
    "light": {
        "fg": "#171717",
        "muted": "#6b6b66",
        "grid": "#e6e6e1",
        "accent": "#006860",
        "amber": "#b8862b",
        "slate": "#475a82",
        "grey": "#8f9a98",
        "pool_lo": "#d3e6e2",
        "faint": "#c4c4be",
    },
    "dark": {
        "fg": "#ececea",
        "muted": "#9a9a95",
        "grid": "#3a3a38",
        "accent": "#5ccfba",
        "amber": "#e0b25a",
        "slate": "#8fa6d6",
        "grey": "#8c9694",
        "pool_lo": "#2a4a45",
        "faint": "#565652",
    },
}


def apply_theme(theme: str) -> dict[str, str]:
    c = PALETTES[theme]
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
            "svg.fonttype": "path",
            "font.size": 9,
            "text.color": c["fg"],
            "axes.labelcolor": c["muted"],
            "axes.edgecolor": c["muted"],
            "xtick.color": c["muted"],
            "ytick.color": c["muted"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": c["grid"],
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": c["fg"],
        }
    )
    return c


def cell_colors(c: dict[str, str]) -> dict[str, str]:
    return {"mtubes": c["accent"], "tcell": c["amber"], "hepa": c["slate"]}


def save(fig, out: Path, name: str, theme: str) -> None:
    fig.savefig(out / f"{name}-{theme}.svg", bbox_inches="tight", dpi=220, metadata={"Date": None})
    plt.close(fig)


def verify_predictions(df, Y, oof: np.ndarray, report: dict) -> None:
    """Rescore the held-out predictions and compare them with the committed report."""
    expected = report["reports"][PRIMARY_REPORT]
    got = score_oof(Y, oof).as_dict()
    checks = [("total", got["total"], expected["total"])]
    checks += [(b, got[b], expected[b]) for b in ("S1", "S2", "S3", "S4")]
    for cell in CELL_TYPES:
        for key in ("auprc", "rho_active", "rmse_active", "prevalence"):
            checks.append((f"{cell}.{key}", got["cells"][cell][key], expected["cells"][cell][key]))
    for pair, value in expected["delta_rho"].items():
        checks.append((pair, got["delta_rho"][pair], value))
    bad = [(n, a, b) for n, a, b in checks if not np.isclose(a, b, rtol=0, atol=1e-6)]
    if bad:
        lines = "\n".join(f"  {n}: predictions {a:.6f}, report {b:.6f}" for n, a, b in bad)
        raise SystemExit(f"held-out predictions do not reproduce the report:\n{lines}")
    split = evaluation_split(df, report["n_splits"])
    if split.fingerprint != report["split_sha256"]:
        raise SystemExit("the training table does not match the split of the report")
    print(f"verified: {len(checks)} numbers reproduce the report (total {got['total']:.2f})")


def fig_data(df, Y, c, out, theme) -> None:
    colors = cell_colors(c)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    bins = np.linspace(-9, 4, 66)
    for j, cell in enumerate(CELL_TYPES):
        values = Y[np.isfinite(Y[:, j]), j]
        counts, _ = np.histogram(values, bins=bins)
        a.stairs(
            counts, bins, color=colors[cell], lw=1.6, label=f"{CELL_NAMES[cell]} (n={len(values)})"
        )
    a.axvline(0, color=c["fg"], lw=0.8)
    a.set(xlabel="log2 activity relative to the PV IRES", ylabel="sequences")
    a.set_title("Activity distribution")
    a.set_ylim(0, 300)
    a.legend(loc="upper left")
    fam = df["family"].fillna("NA").to_numpy()
    pic = fam == "Picornaviridae"
    ok = np.isfinite(Y[:, 0]) & np.isfinite(Y[:, 1])
    b.scatter(
        Y[ok & ~pic, 0],
        Y[ok & ~pic, 1],
        s=6,
        color=c["grey"],
        alpha=0.55,
        lw=0,
        rasterized=True,
        label=f"other or unknown family (n={int((ok & ~pic).sum())})",
    )
    b.scatter(
        Y[ok & pic, 0],
        Y[ok & pic, 1],
        s=6,
        color=c["accent"],
        alpha=0.55,
        lw=0,
        rasterized=True,
        label=f"Picornaviridae (n={int((ok & pic).sum())})",
    )
    b.axhline(0, color=c["fg"], lw=0.8)
    b.axvline(0, color=c["fg"], lw=0.8)
    b.set(xlabel="log2 myotubes", ylabel="log2 T cells")
    rho = spearmanr(Y[ok, 0], Y[ok, 1]).statistic
    b.set_title(f"Myotubes against T cells, Spearman {rho:.2f}")
    legend = b.legend(loc="lower right", markerscale=2.2)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.tight_layout()
    save(fig, out, "data", theme)


def fig_pools(df, Y, c, out, theme, cfg: Config) -> None:
    labels = discover_pools(Y, cfg.pools)
    length = df["length"].to_numpy()
    rng = np.random.default_rng(0)
    pool_ids = np.unique(labels[labels >= 0])
    cmap = LinearSegmentedColormap.from_list("pool", [c["pool_lo"], c["accent"]])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharex=True)
    for ax, j in zip(axes, (0, 1), strict=True):
        free = labels < 0
        ax.scatter(
            length[free],
            Y[free, j],
            s=5,
            color=c["faint"],
            lw=0,
            rasterized=True,
            label="not in a pool",
        )
        means = {p: np.nanmean(Y[labels == p, j]) for p in pool_ids}
        order = {p: r for r, p in enumerate(sorted(pool_ids, key=means.get))}
        for p in pool_ids:
            m = labels == p
            ax.scatter(
                length[m] + rng.uniform(-2, 2, m.sum()),
                Y[m, j],
                s=7,
                lw=0,
                rasterized=True,
                color=cmap(order[p] / max(len(pool_ids) - 1, 1)),
            )
        ax.set(xlabel="sequence length (nt)", ylabel=LOG2_COLS[j].replace("log2_", "log2 "))
        ax.set_title(CELL_NAMES[CELL_TYPES[j]])
    axes[0].scatter([], [], s=14, color=c["accent"], label="inactive, assigned to a pool")
    legend = axes[0].legend(loc="upper left", markerscale=1.4)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.suptitle(
        f"{len(pool_ids)} clusters of inactive sequences (DBSCAN), "
        f"{int((labels >= 0).sum())} of {len(labels)} sequences",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=c["fg"],
        y=1.03,
    )
    fig.tight_layout()
    save(fig, out, "pools", theme)
    print(f"pools: {len(pool_ids)} levels, {int((labels >= 0).sum())} rows assigned")


def fig_results(report, oof, Y, c, out, theme) -> None:
    colors = {"grey": c["grey"], "amber": c["amber"], "slate": c["slate"], "accent": c["accent"]}
    cells = cell_colors(c)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(BLOCKS))
    width = 0.2
    a.bar(x, [m for _, _, m in BLOCKS], width=0.86, color=c["grid"], zorder=0)
    for k, (key, label, color) in enumerate(MODELS):
        rep = report["reports"][key]
        values = [rep[block] for block, _, _ in BLOCKS]
        offset = (k - (len(MODELS) - 1) / 2) * width
        a.bar(
            x + offset,
            values,
            width=width * 0.92,
            color=colors[color],
            label=f"{label}  {rep['total']:.2f}",
        )
        for xi, v in zip(x + offset, values, strict=True):
            a.text(
                xi,
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=c["fg"] if key == PRIMARY_REPORT else c["muted"],
                fontweight="bold" if key == PRIMARY_REPORT else "normal",
            )
    a.set_xticks(x, [f"{blk}\n{name}\n(max {m})" for blk, name, m in BLOCKS], fontsize=8)
    a.set_ylim(0, 30)
    a.grid(axis="x", visible=False)
    a.set_ylabel("points")
    a.set_title("Points by scoring block, total of 75")
    a.legend(loc="upper center", ncols=2, fontsize=7.5, columnspacing=1.0, handlelength=1.2)
    for j, cell in enumerate(CELL_TYPES):
        m = np.isfinite(Y[:, j])
        active = (Y[m, j] > 0).astype(int)
        precision, recall, _ = precision_recall_curve(active, oof[m, j])
        stats = report["reports"][PRIMARY_REPORT]["cells"][cell]
        b.step(
            recall,
            precision,
            where="post",
            color=cells[cell],
            lw=1.8,
            label=f"{CELL_NAMES[cell]}: AUPRC {stats['auprc']:.2f}",
        )
        b.axhline(stats["prevalence"], color=cells[cell], lw=0.9, ls=(0, (3, 3)), alpha=0.8)
    b.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    b.set_title("Detecting actives (dashed: share of actives)")
    b.legend(loc="center left", bbox_to_anchor=(0.0, 0.32))
    fig.tight_layout()
    save(fig, out, "results", theme)


def fig_differences(report, oof, Y, c, out, theme) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    rho = report["reports"][PRIMARY_REPORT]["delta_rho"]
    for ax, ((i, j), key) in zip(axes, zip(CELL_PAIRS, rho, strict=True), strict=True):
        m = np.isfinite(Y[:, i]) & np.isfinite(Y[:, j])
        both = m & (Y[:, i] > 0) & (Y[:, j] > 0)
        d_true, d_pred = Y[:, i] - Y[:, j], oof[:, i] - oof[:, j]
        ax.scatter(
            d_true[m & ~both],
            d_pred[m & ~both],
            s=6,
            color=c["grey"],
            alpha=0.5,
            lw=0,
            rasterized=True,
            label="inactive in at least one",
        )
        ax.scatter(
            d_true[both],
            d_pred[both],
            s=7,
            color=c["accent"],
            alpha=0.65,
            lw=0,
            rasterized=True,
            label=f"active in both (n={int(both.sum())})",
        )
        ax.axhline(0, color=c["muted"], lw=0.6)
        ax.axvline(0, color=c["muted"], lw=0.6)
        inner = spearmanr(d_true[both], d_pred[both]).statistic
        names = " minus ".join(CELL_NAMES[CELL_TYPES[k]] for k in (i, j))
        ax.set_title(
            f"{names}\nSpearman {rho[key]:.2f} (all), {inner:.2f} (active in both)", fontsize=8.5
        )
        ax.set(xlabel="measured difference (log2)")
        print(f"{key}: all {rho[key]:.3f}, active in both {inner:.3f}, n={int(both.sum())}")
        legend = ax.legend(loc="upper left", fontsize=7.5, markerscale=2)
        for handle in legend.legend_handles:
            handle.set_alpha(1)
    axes[0].set_ylabel("predicted difference (log2)")
    fig.tight_layout()
    save(fig, out, "differences", theme)


def fig_actives(report, oof, Y, c, out, theme) -> None:
    cells = cell_colors(c)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, (j, cell) in zip(axes, enumerate(CELL_TYPES), strict=True):
        m = np.isfinite(Y[:, j]) & (Y[:, j] > 0)
        stats = report["reports"][PRIMARY_REPORT]["cells"][cell]
        ax.scatter(Y[m, j], oof[m, j], s=7, color=cells[cell], alpha=0.5, lw=0, rasterized=True)
        lim = (-0.1, float(Y[m, j].max()) + 0.2)
        ax.plot(lim, lim, color=c["muted"], lw=0.8, ls=(0, (4, 3)))
        ax.set(
            xlim=lim,
            ylim=(min(lim[0], float(oof[m, j].min()) - 0.1), lim[1]),
            xlabel="measured log2",
        )
        assert int(m.sum()) == stats["n_active"]
        ax.set_title(
            f"{CELL_NAMES[cell]}, {stats['n_active']} actives\n"
            f"Spearman {stats['rho_active']:.2f}, RMSE {stats['rmse_active']:.3f}\n"
            f"(S3 is 0 above RMSE {R_HI[cell]:.3f})",
            fontsize=9,
        )
    axes[0].set_ylabel("predicted log2")
    fig.tight_layout()
    save(fig, out, "actives", theme)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "figures",
        nargs="*",
        metavar="figure",
        default=list(FIGURES),
        help=f"any of {', '.join(FIGURES)} (default: all)",
    )
    ap.add_argument("--train", type=Path, help="organizer training table")
    ap.add_argument("--oof", type=Path, help="held-out predictions CSV from evaluate --save-oof")
    ap.add_argument("--report", type=Path, default=Path("reports/cv_ensemble.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = ap.parse_args()
    wanted = list(dict.fromkeys(args.figures))
    unknown = set(wanted) - set(FIGURES)
    if unknown:
        ap.error(f"unknown figure: {', '.join(sorted(unknown))}")
    cfg = Config()
    df = read_train(train_path(args.train, cfg.data.train_path))
    Y = log2_targets(df)
    report = oof = None
    if NEEDS_PREDICTIONS & set(wanted):
        if args.oof is None:
            raise SystemExit("this figure needs --oof (run evaluate --save-oof first)")
        report = json.loads(args.report.read_text(encoding="utf-8"))
        frame = pd.read_csv(args.oof, keep_default_na=False, dtype={"guid": str})
        oof = evaluation_split(df, report["n_splits"]).align_predictions(frame)
        verify_predictions(df, Y, oof, report)
    args.out.mkdir(parents=True, exist_ok=True)
    for theme in PALETTES:
        c = apply_theme(theme)
        if "data" in wanted:
            fig_data(df, Y, c, args.out, theme)
        if "pools" in wanted:
            fig_pools(df, Y, c, args.out, theme, cfg)
        if "results" in wanted:
            fig_results(report, oof, Y, c, args.out, theme)
        if "differences" in wanted:
            fig_differences(report, oof, Y, c, args.out, theme)
        if "actives" in wanted:
            fig_actives(report, oof, Y, c, args.out, theme)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
