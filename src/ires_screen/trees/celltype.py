"""Cell-type descriptors from the bulk RNA-seq extension dataset.

IRES activity is reported *relative to the poliovirus (PV) IRES*, so it depends on the cell's
IRES trans-acting factors (ITAFs) for both the query element and the PV reference. We summarise each
cell type by the (library-size normalised, log2) expression of a curated ITAF / initiation-factor
panel. With only three cell types these descriptors are a (low-rank) cell embedding, **not** a
quantitative regressor: they cannot be extrapolated to an unseen cell type.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ires_screen.constants import CELL_TYPES as CELLS
from ires_screen.paths import REPO_ROOT

#: Organizer RNA-seq extension; only the optional shared head reads it.
RNASEQ_DIR = (
    REPO_ROOT
    / "data"
    / "raw"
    / "KSEWinOmicsHackathon2026"
    / "Extension datasets"
    / "extension_rnaseq"
)
CELL_OF_SERIES = {"myotubes": "mtubes", "cd8_tcells": "tcell", "hepatocytes": "hepa"}

# ITAFs with literature evidence for picornavirus / HCV-like / cellular IRES, plus the core
# initiation machinery they hook into.
ITAF_PANEL = (
    "PCBP1",
    "PCBP2",
    "PTBP1",
    "PTBP2",
    "HNRNPA1",
    "HNRNPC",
    "HNRNPK",
    "HNRNPL",
    "HNRNPD",
    "SYNCRIP",
    "ELAVL1",
    "LARP1",
    "LARP4",
    "YBX1",
    "DDX3X",
    "EIF4G1",
    "EIF4G2",
    "EIF4G3",
    "EIF4A1",
    "EIF4A2",
    "EIF4B",
    "EIF4E",
    "EIF3A",
    "EIF3B",
    "EIF2S1",
    "EIF5B",
    "DHX29",
    "DHX9",
    "NCL",
    "G3BP1",
    "PABPC1",
    "RACK1",
    "SSB",
    "CSDE1",
    "TARDBP",
    "FUS",
    "RBM4",
    "SRSF3",
)
MARKERS = ("ACTA1", "MYH2", "ALB", "APOA1", "CD8A", "CD3E")  # sanity check of cell identity only


def load_expression(rnaseq_dir: Path | str = RNASEQ_DIR) -> pd.DataFrame:
    """log2(CPM + 1) per gene symbol and cell type (mean over samples), columns = CELLS."""
    d = Path(rnaseq_dir)
    counts = pd.read_csv(d / "counts_all_celltypes.tsv", sep="\t", index_col=0)
    meta = pd.read_csv(d / "sample_metadata.tsv", sep="\t").set_index("sample_id")
    genes = pd.read_csv(d / "gene_info.tsv", sep="\t").dropna(subset=["symbol"])
    genes = genes.drop_duplicates("symbol", keep="first").set_index("GeneID")["symbol"]
    cpm = counts / counts.sum(axis=0) * 1e6
    lc = np.log2(cpm + 1.0)
    cell = meta.loc[lc.columns, "cell_type"].map(CELL_OF_SERIES)
    per_cell = lc.T.groupby(cell.values).mean().T[list(CELLS)]
    per_cell.index = per_cell.index.map(genes)
    per_cell = per_cell[per_cell.index.notna()]
    return per_cell[~per_cell.index.duplicated()]


def descriptors(rnaseq_dir: Path | str = RNASEQ_DIR, panel=ITAF_PANEL) -> pd.DataFrame:
    """(3 cell types x genes) matrix, z-scored per gene across the three cell types.

    Genes that do not vary across the three cell types (or are missing) are dropped.
    """
    expr = load_expression(rnaseq_dir)
    sub = expr.loc[[g for g in panel if g in expr.index]].T  # cells x genes
    sub = sub.loc[:, sub.std(axis=0) > 0.25]
    z = (sub - sub.mean(axis=0)) / sub.std(axis=0, ddof=0)
    return z.loc[list(CELLS)]
