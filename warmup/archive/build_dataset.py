"""Warm-up: assemble training set, features, composition table and plots.
Needs: numpy, pandas, matplotlib, ViennaRNA (pip install ViennaRNA). Fixed seed.
Run from OMNI: python warmup/build_dataset.py
"""
import gzip
import random
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import RNA

SEED = 42
RFAM_CAP = 100          # max sequences per Rfam family (limits family dominance)
here = Path(__file__).resolve().parent
mpra_path = here.parent / "repo/KSEWinOmicsHackathon2026/Data/WinOmicsHack_YP_IRES_train.tsv"
iresite_path = here / "data_iresite" / "iresite.fa"   # optional, see README


def read_fasta(text):
    name, seq = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if name:
                yield name, "".join(seq)
            name, seq = line[1:].split()[0], []
        elif line.strip():
            seq.append(line.strip())
    if name:
        yield name, "".join(seq)


def clean(s):
    return s.upper().replace("U", "T")


def dinuc_shuffle(seq, rng):
    """Altschul-Erickson dinucleotide-preserving shuffle (random Eulerian path)."""
    if len(seq) < 4:
        return seq
    last = seq[-1]
    edges = {}
    for a, b in zip(seq, seq[1:]):
        edges.setdefault(a, []).append(b)
    while True:
        # random last-exit edge for each vertex except `last` must form a tree rooted at `last`
        lastedge = {v: rng.choice(e) for v, e in edges.items() if v != last}
        ok = True
        for v in lastedge:
            seen, u = set(), v
            while u != last and u not in seen:
                seen.add(u)
                u = lastedge[u]
            if u != last:
                ok = False
                break
        if ok:
            break
    order = {}
    for v, e in edges.items():
        rest = list(e)
        if v != last:
            rest.remove(lastedge[v])
        rng.shuffle(rest)
        if v != last:
            rest.append(lastedge[v])
        order[v] = rest
    out, v = [seq[0]], seq[0]
    for _ in range(len(seq) - 1):
        v = order[v].pop(0)
        out.append(v)
    return "".join(out)


def features(seq):
    rna = seq.replace("T", "U")
    struct, mfe = RNA.fold(rna)
    n = len(seq)
    return (round((seq.count("G") + seq.count("C")) / n, 4), round(mfe, 2),
            round(mfe / n, 4), round(1 - struct.count(".") / n, 4))


def main():
    rng = random.Random(SEED)
    rows = []

    # --- MPRA (YP Biotech) ---
    mpra = pd.read_csv(mpra_path, sep="\t")
    for r in mpra.itertuples():
        rows.append(dict(id=r.guid, source="MPRA", label=int(r.n_celltypes_active >= 1),
                         kind="measured", family=r.family if isinstance(r.family, str) else "",
                         sequence=clean(r.sequence), cluster=r.cluster))

    # --- Rfam IRES families (positives) ---
    seen = {row["sequence"] for row in rows}
    for f in sorted((here / "data_rfam" / "fasta").glob("RF*.fa.gz")):
        fam = f.name.split(".")[0]
        recs = []
        for name, s in read_fasta(gzip.open(f, "rt").read()):
            s = clean(s)
            if set(s) <= set("ACGT") and len(s) >= 30 and s not in seen:
                seen.add(s)
                recs.append((name, s))
        rng.shuffle(recs)
        for name, s in recs[:RFAM_CAP]:
            rows.append(dict(id=f"{fam}|{name}", source="Rfam", label=1, kind="natural",
                             family=fam, sequence=s, cluster=-1))

    # --- IRESite (optional; the site was unreachable when this was built) ---
    if iresite_path.exists():
        for name, s in read_fasta(iresite_path.read_text()):
            s = clean(s)
            if set(s) <= set("ACGT") and s not in seen:
                seen.add(s)
                rows.append(dict(id=f"IRESite|{name}", source="IRESite", label=1,
                                 kind="natural", family="", sequence=s, cluster=-1))

    # --- Negatives: one dinucleotide-shuffled, length-matched copy per Rfam/IRESite positive ---
    for row in [r for r in rows if r["source"] in ("Rfam", "IRESite")]:
        rows.append(dict(id="SHUF|" + row["id"], source="Shuffled", label=0, kind="shuffled",
                         family=row["family"], sequence=dinuc_shuffle(row["sequence"], rng),
                         cluster=-1))

    df = pd.DataFrame(rows)
    df["length"] = df.sequence.str.len()
    with Pool() as p:
        feats = p.map(features, df.sequence.tolist(), chunksize=50)
    df[["gc", "mfe", "mfe_per_nt", "paired_frac"]] = pd.DataFrame(feats, index=df.index)
    df.to_csv(here / "warmup_dataset.tsv", sep="\t", index=False)

    # --- composition table ---
    def grp(r):
        if r.source == "MPRA":
            return "MPRA"
        return r.source
    df["group"] = df.apply(grp, axis=1)
    comp = []
    for src in ["IRESite", "Rfam", "MPRA", "Shuffled"]:
        sub = df[df.group == src]
        comp.append((src, int((sub.label == 1).sum()), int((sub.label == 0).sum()), len(sub)))
    comp_df = pd.DataFrame(comp, columns=["source", "pos", "neg", "total"])
    comp_df.to_csv(here / "composition.csv", index=False)

    # --- plots ---
    df["cls"] = df.apply(lambda r: {("MPRA", 1): "MPRA active", ("MPRA", 0): "MPRA inactive",
                                    ("Rfam", 1): "Rfam IRES", ("IRESite", 1): "IRESite",
                                    ("Shuffled", 0): "Shuffled neg"}[(r.source, r.label)], axis=1)
    colors = {"MPRA active": "#1b9e77", "MPRA inactive": "#d95f02", "Rfam IRES": "#7570b3",
              "IRESite": "#e7298a", "Shuffled neg": "#999999"}
    panels = [("length", "Довжина, нт", 40), ("gc", "Частка GC", 40),
              ("mfe_per_nt", "MFE на нуклеотид, ккал/моль", 40), ("paired_frac", "Частка спарених основ", 40)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (col, label, bins) in zip(axes.ravel(), panels):
        lo, hi = df[col].min(), df[col].max()
        for cls in colors:
            sub = df[df.cls == cls][col]
            if len(sub):
                ax.hist(sub, bins=bins, range=(lo, hi), density=True, histtype="step",
                        lw=1.6, color=colors[cls], ls="--" if cls == "Shuffled neg" else "-", label=f"{cls} (n={len(sub)})")
        ax.set_xlabel(label)
        ax.set_ylabel("Щільність")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(here / "distributions.png", dpi=150)

    # --- stats ---
    stats = df.groupby("cls")[["length", "gc", "mfe_per_nt", "paired_frac"]].agg(["median", "mean"]).round(3)
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.insert(0, "n", df.groupby("cls").size())
    stats.to_csv(here / "feature_stats.csv")
    print(comp_df.to_string(index=False))
    print(stats.to_string())


if __name__ == "__main__":
    main()
