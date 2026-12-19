#!/usr/bin/env python
"""Regenerate the EDA figures used in docs/eda_findings.md -> reports/figures/.

    python scripts/eda_figures.py [--train PATH] [--out reports/figures]

Needs the ``plots`` extra (matplotlib) and the organizer training table (not redistributed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ires_screen.config import Config
from ires_screen.constants import CELL_TYPES, LOG2_COLS
from ires_screen.data import log2_targets, read_train
from ires_screen.models.pools import discover_pools
from ires_screen.paths import train_path

PIC, OTHER, UNKNOWN = "tab:red", "tab:blue", "lightgray"


def _groups(df):
    fam = df["family"].fillna("NA")
    pic, na = (fam == "Picornaviridae").to_numpy(), (fam == "NA").to_numpy()
    return [
        (~pic & ~na, OTHER, "other families"),
        (na, UNKNOWN, "family unknown"),
        (pic, PIC, "Picornaviridae"),
    ]


def overview(df, Y, out: Path) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, (i, j) in zip(ax[0], [(0, 1), (0, 2), (1, 2)], strict=True):
        for m, col, lab in _groups(df):
            a.scatter(Y[m, i], Y[m, j], s=7, c=col, alpha=0.55, lw=0, label=lab)
        a.axhline(0, c="k", lw=0.5)
        a.axvline(0, c="k", lw=0.5)
        a.set_xlabel(LOG2_COLS[i])
        a.set_ylabel(LOG2_COLS[j])
    ax[0, 0].legend(markerscale=2)
    for j, cell in enumerate(CELL_TYPES):
        ax[1, 0].hist(Y[np.isfinite(Y[:, j]), j], bins=70, alpha=0.5, label=cell)
    ax[1, 0].set(xlabel="log2 activity vs PV IRES", title="distribution")
    ax[1, 0].legend()
    rng = np.random.default_rng(0)
    length = df["length"].to_numpy()
    for a, j in zip(ax[1, 1:], (0, 2), strict=True):
        for m, col, _ in _groups(df):
            a.scatter(length[m] + rng.uniform(-3, 3, m.sum()), Y[m, j], s=7, c=col, alpha=0.5, lw=0)
        a.set(xlabel="length (nt)", ylabel=LOG2_COLS[j])
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=110)
    plt.close(fig)


def pools(df, Y, cfg: Config, out: Path) -> None:
    labels = discover_pools(Y, cfg.pools)
    length = df["length"].to_numpy()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    cmap = plt.get_cmap("tab20")
    for a, j in zip(ax, (0, 1), strict=True):
        a.scatter(
            length[labels < 0], Y[labels < 0, j], s=5, c="lightgray", lw=0, label="not in a pool"
        )
        for k, lab in enumerate(np.unique(labels[labels >= 0])):
            m = labels == lab
            a.scatter(
                length[m] + rng.uniform(-2, 2, m.sum()), Y[m, j], s=9, color=cmap(k % 20), lw=0
            )
        a.set(xlabel="length (nt)", ylabel=LOG2_COLS[j], title="inactive background = pools")
    ax[0].legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(out / "pools.png", dpi=110)
    plt.close(fig)
    print(
        f"{(np.unique(labels[labels >= 0])).size} pools; {int((labels >= 0).sum())} rows in pools"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/figures"))
    args = ap.parse_args()
    cfg = Config()
    df = read_train(train_path(args.train, cfg.data.train_path))
    Y = log2_targets(df)
    args.out.mkdir(parents=True, exist_ok=True)
    overview(df, Y, args.out)
    pools(df, Y, cfg, args.out)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
