"""Print the common evaluation split or verify an external held-out prediction table."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires_screen.data import log2_targets, read_train
from ires_screen.evaluation import PRIMARY_REPORT, evaluation_split, score_oof
from ires_screen.paths import train_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Organizer TSV (defaults to IRES_TRAIN_PATH)")
    parser.add_argument("--export-folds", type=Path, help="Create a new local guid,fold CSV")
    parser.add_argument("--oof", type=Path, help="CSV of held-out log2 predictions")
    args = parser.parse_args()
    try:
        df = read_train(train_path(args.train))
        split = evaluation_split(df)
        groups = df.cluster.to_numpy()
        result = {
            **split.metadata(),
            "input_sha256": df.attrs["input_sha256"],
            "folds": [
                {
                    "fold": i,
                    "n_train": len(tr),
                    "n_test": len(te),
                    "held_out_clusters": len(set(groups[te])),
                }
                for i, (tr, te) in enumerate(split.folds, start=1)
            ],
        }
        if args.oof:
            frame = pd.read_csv(args.oof, keep_default_na=False, dtype={"guid": str})
            predictions = split.align_predictions(frame)
            report = score_oof(log2_targets(df), predictions)
            result["primary_report"] = PRIMARY_REPORT
            result["reports"] = {
                PRIMARY_REPORT: {
                    key: getattr(report, key.lower()) for key in ("S1", "S2", "S3", "S4", "total")
                }
            }
        if args.export_folds:
            if args.export_folds.suffix.lower() != ".csv":
                parser.error("--export-folds requires a local .csv file")
            args.export_folds.parent.mkdir(parents=True, exist_ok=True)
            split.manifest.to_csv(args.export_folds, index=False, mode="x")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
