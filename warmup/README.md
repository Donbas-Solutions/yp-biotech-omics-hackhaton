# Warm-up report

[Українська версія](README.uk.md) · [Main solution](../README.md) · [Data](../data/README.md) · [Task](https://github.com/YP-Biotech/KSEWinOmicsHackathon2026/tree/main/Task)

Artem (ArtemNCM) prepared the report and summary tables. This directory combines the material
from `350d9a7` with the audit corrections from `0517677`. The main model uses only the organizer table.

**IRESite is optional.** The team clarified that Warm-up does not require this source.
It was unavailable during collection, so its row contains zero records. We did not test
its effect on the score.

## Organizer MPRA table

The [audit](audit.md) covers 1,686 unique identifiers and 1,686 distinct sequences in 1,522 similarity
clusters. All rows have 19 fields. Populated numeric fields passed format checks. Every recorded
length matches the sequence, with a range of 300–1,000 nt and a median of 619 nt.
The largest GC bin contains 515 rows with at least 45% and less than 50% GC.
The organizer table contains no secondary structure annotations or measurements.

| Measurement coverage | Rows | Share |
|---|---:|---:|
| All three cell types | 1,598 | 94.78% |
| Myotubes and T cells only | 88 | 5.22% |
| Total | 1,686 | 100% |

Missing values denote unknown measurements. An `active_*` value of zero means activity at or below
the PV reference. The table lacks `family` for 594 rows and `taxonomy` for 389. The groups can overlap.
The organizers describe the taxonomy as approximate. We did not independently verify it.

| Fields | Meaning |
|---|---|
| `guid`, `sequence`, `length`, `cluster` | Identifier, DNA notation, length and similarity group |
| `rel_*`, `log2_*`, `active_*` | Ratio to PV, log₂ ratio and indicator of a ratio above 1 |
| `n_celltypes_measured`, `n_celltypes_active` | Counts of cell types measured and above PV |
| `organism`, `approx_organism`, `family`, `taxonomy` | Organism and classification annotations |

The suffixes `mtubes`, `tcell` and `hepa` refer to myotubes, T cells and hepatocytes respectively.

## Warm-up composition

The original report describes 6,000 distinct sequences in `warmup_dataset.tsv`.
[Composition by source](composition.csv) summarizes the labels.

| Source | Positive | Negative | Total |
|---|---:|---:|---:|
| IRESite | 0 | 0 | 0 |
| Rfam (32 families) | 2,157 | 0 | 2,157 |
| MPRA | 1,091 | 595 | 1,686 |
| Shuffled controls | 0 | 2,157 | 2,157 |
| Total | 3,248 | 2,752 | 6,000 |

**Positive labels.** The MPRA positives exceeded PV in at least one measured cell type.
The Rfam labels come from family annotations and carry less evidence for activity in this assay.

**Negative labels.** The MPRA negatives never exceeded PV where measured. The matched shuffled
controls retain length and composition. Their activity is unknown. Neither group establishes
absence of activity. A `cluster` value of −1 outside MPRA denotes unavailable group information.

## Distributions and structure

![Length, GC fraction, free energy per nucleotide and paired fraction](distributions.png)

The [median statistics](feature_stats.csv) include computational predictions from ViennaRNA 2.8.0
at 37 °C. These values are separate from the organizer measurements.

| Group | Count | Length (nt) | GC fraction | MFE per nt (kcal/mol) | Paired fraction |
|---|---:|---:|---:|---:|---:|
| MPRA active | 1,091 | 689 | 0.486 | −0.324 | 0.625 |
| MPRA inactive | 595 | 576 | 0.485 | −0.326 | 0.627 |
| Rfam IRES | 2,157 | 252 | 0.641 | −0.382 | 0.633 |
| Shuffled controls | 2,157 | 252 | 0.641 | −0.376 | 0.627 |

Source groups differ sharply in length and GC fraction. A classifier could learn source identity.
Within MPRA, the median lengths differ by 113 nt while GC and structural medians are close.
Rfam and shuffled controls also have similar median free energies per nucleotide.
The shares above PV vary by cell type, at about 12% in myotubes, 18% in T cells and 56% in hepatocytes.

## Verification and scope

From the repository root, run the synthetic audit, validator and link tests with Python 3.11+.

```shell
python -m unittest discover -s tests -p "test_warmup_checks.py" -v
```

With the [local organizer table](../data/README.md), compare it with the saved audit.

```shell
python warmup/audit.py --check
```

The audit searches `--train`, `IRES_TRAIN_PATH` and the default location under `data/raw/` in that order.
The check is read-only and normalizes CRLF to LF for hashing. Omitting `--check` overwrites `audit.md`.
The [supplementary audit in Ukrainian](source_audit.md) covers MPRA only.

The [archived script](archive/build_dataset.py) retains the author's original paths and dependencies.
The figure and summary tables come from the author's run. We have not reproduced the full dataset
build here. The audit checks the organizer table only.

Git tracks aggregate tables, figures and reports. Source files and individual records stay local.
Review the [organizers' terms](https://github.com/YP-Biotech/KSEWinOmicsHackathon2026#license--data-use)
before sharing materials.
