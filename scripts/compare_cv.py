"""Check matched nested CV reports and summarize paired fold scores, using aggregates only."""

from __future__ import annotations

import argparse
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "reports" / "evaluation_split.json"
BLOCKS = ("S1", "S2", "S3", "S4")
METRICS = (*BLOCKS, "total")
PRIMARY = "all_calibrated_leaflet_rhi"


def require_close(actual: float, expected: float, label: str) -> None:
    if not isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def check_scores(scores: dict, thresholds: dict) -> None:
    """Check that cell-level diagnostics reproduce both score components."""
    cells = scores["cells"]
    if cells.keys() != thresholds["r_hi"].keys():
        raise ValueError("Cell types do not match")
    for key, cell in cells.items():
        rho, rmse = cell["rho_active"], cell["rmse_active"]
        if not (-1 <= rho <= 1 and isfinite(rmse) and rmse >= 0 and cell["n_active"] > 0):
            raise ValueError(f"Invalid active-set diagnostic for {key}")
        hi, lo = thresholds["r_hi"][key], thresholds["r_lo"]
        require_close(cell["s2"], 6 * max(0, rho), f"{key} S2")
        require_close(cell["s3"], 5 * max(0, min(1, (hi - rmse) / (hi - lo))), f"{key} S3")
    for block in ("S1", "S2", "S3"):
        require_close(scores[block], sum(c[block.lower()] for c in cells.values()), block)
    require_close(scores["S4"], 21 * max(0, mean(scores["delta_rho"].values())), "S4")
    require_close(scores["total"], sum(scores[k] for k in BLOCKS), "total")


def validate(report: dict, reference: dict) -> tuple[dict, list[dict]]:
    """Refuse different partitions, thresholds, input files or pooled score conventions."""
    for key in (
        "protocol",
        "split_seed",
        "n_splits",
        "aggregation",
        "split_sha256",
        "input_sha256",
        "thresholds",
    ):
        if report[key] != reference[key]:
            raise ValueError(f"Different {key}")
    if report["primary_report"] != PRIMARY:
        raise ValueError("Unexpected primary score")
    pooled = report["reports"][PRIMARY]
    folds = sorted(report["folds"], key=lambda f: f["fold"])
    for part, expected in zip(folds, reference["folds"], strict=True):
        if any(part[k] != expected[k] for k in ("fold", "n_train", "n_test")):
            raise ValueError(f"Invalid fold {part['fold']}")
        check_scores(part["scores"], reference["thresholds"])
    check_scores(pooled, reference["thresholds"])
    parts = [part["scores"] for part in folds]
    for name, cell in pooled["cells"].items():
        diagnostics = [p["cells"][name] for p in parts]
        n = sum(c["n_active"] for c in diagnostics)
        require_close(cell["n_active"], n, f"{name} active count")
        rmse = sqrt(sum(c["n_active"] * c["rmse_active"] ** 2 for c in diagnostics) / n)
        require_close(cell["rmse_active"], rmse, f"{name} pooled RMSE")
    return pooled, parts


def compare(left: dict, right: dict, reference: dict) -> str:
    first, a = validate(left, reference)
    second, b = validate(right, reference)
    for x, y in zip(a, b, strict=True):
        for name, c in x["cells"].items():
            if c["n_active"] != y["cells"][name]["n_active"]:
                raise ValueError(f"Different active counts for {name}")
    lines = ["Score   Pooled A   Pooled B     A - B    A wins / ties / B wins"]
    for key in METRICS:
        diffs = [x[key] - y[key] for x, y in zip(a, b, strict=True)]
        wins = sum(d > 1e-10 for d in diffs)
        losses = sum(d < -1e-10 for d in diffs)
        lines.append(
            f"{key:6} {first[key]:10.4f} {second[key]:10.4f} {first[key] - second[key]:+9.4f}"
            f"    {wins} / {len(diffs) - wins - losses} / {losses}"
        )
    lines.append("Fold variation (mean, sample SD, range, individual scores)")
    for key in ("S2", "S3"):
        for label, parts in (("A", a), ("B", b)):
            values = [part[key] for part in parts]
            lines.append(
                f"{key} {label}  {mean(values):.4f}  {stdev(values):.4f}  "
                f"[{min(values):.4f}, {max(values):.4f}]  " + " ".join(f"{v:.4f}" for v in values)
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    try:
        result = compare(
            *(json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b, SPLIT))
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(result)


if __name__ == "__main__":
    main()
