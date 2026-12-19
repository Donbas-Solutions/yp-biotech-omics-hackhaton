"""Hepatocyte-only bonus model. Run with python -m ires_screen.bonus."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ires_screen.config import TreesConfig
from ires_screen.constants import DEFAULT_SEED, SUBMISSION_COLS
from ires_screen.csv_contract import INPUT_COLS, read_rows
from ires_screen.data import normalize_sequence
from ires_screen.ensemble import DEFAULT_CACHE
from ires_screen.paths import REPO_ROOT, train_path
from ires_screen.trees.model import IRESModel

DEFAULT_MODEL = REPO_ROOT / "models" / "bonus_hepa.joblib"
BONUS_COLS = (*INPUT_COLS, "rel_hepa")


def read_hepa(path: Path) -> pd.DataFrame:
    """Exclude all other measurements, precomputed flags and summary columns at read time."""
    keys = ["guid", "sequence", "cluster"]
    frame = (
        pd.read_csv(
            path,
            sep="\t",
            usecols=[*keys, "rel_hepa"],
            dtype={"guid": str, "sequence": str},
            keep_default_na=False,
            na_values={"rel_hepa": ["", "NA", "NaN", "nan"]},
        )
        .dropna(subset=["rel_hepa"])
        .reset_index(drop=True)
    )
    ratio = pd.to_numeric(frame.pop("rel_hepa"), errors="raise").to_numpy(dtype=float)
    if not len(ratio) or not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("Expected finite, positive rel_hepa measurements")
    frame["sequence"] = frame["sequence"].map(normalize_sequence)
    if frame[keys].eq("").any().any() or frame.guid.duplicated().any():
        raise ValueError("Missing key or duplicate guid")
    frame["log2_hepa"] = np.log2(ratio)
    frame["active_hepa"] = (ratio > 1).astype(int)
    return frame


def specialist(config: TreesConfig | None = None) -> IRESModel:
    return IRESModel(seed=DEFAULT_SEED, cells=("hepa",), use_shared=False, config=config)


def predict(model: IRESModel, source: Path, output: Path, main_csv: Path | None = None) -> int:
    """Write a separate specialist CSV, optionally retaining the main file's other columns."""
    if not isinstance(model, IRESModel) or model.cells != ("hepa",) or model.use_shared:
        raise ValueError("Expected a hepatocyte specialist")
    keys = [row[:2] for row in read_rows(source, reference=True, columns=BONUS_COLS)]
    columns = BONUS_COLS
    frame = pd.DataFrame(keys, columns=INPUT_COLS)
    if main_csv is not None:
        rows = list(read_rows(main_csv, reference=False))
        if [row[:2] for row in rows] != keys:
            raise ValueError("Main submission keys or order differ from the benchmark")
        columns = SUBMISSION_COLS
        frame = pd.DataFrame(rows, columns=columns)
    frame["rel_hepa"] = model.predict_sequences(frame.sequence.tolist())["rel_hepa"].to_numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / "bonus.csv"
        frame.to_csv(temp, index=False)
        if [r[:2] for r in read_rows(temp, reference=False, columns=columns)] != keys:
            raise ValueError("Benchmark keys changed during export")
        temp.replace(output)
    return len(keys)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--train", type=Path)
    train.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    infer = commands.add_parser("predict")
    infer.add_argument("--input", required=True, type=Path)
    infer.add_argument("--output", required=True, type=Path)
    infer.add_argument("--main-submission", type=Path, help="retain other columns for 5-column CSV")
    for cmd in (train, infer):
        cmd.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    if args.command == "train":
        path = train_path(args.train)
        if args.model.resolve() == path.resolve():
            parser.error("Refusing to overwrite training data")
        frame = read_hepa(path)
        model = specialist().fit(frame, cache_dir=args.cache)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.model)
        print(f"Saved {args.model} using {len(frame)} hepatocyte measurements")
        return
    sources = (args.input, args.model, args.main_submission)
    if args.output.resolve() in {p.resolve() for p in sources if p is not None}:
        parser.error("Refusing to overwrite the input, model or main submission")
    count = predict(IRESModel.load(args.model), args.input, args.output, args.main_submission)
    print(f"Wrote {count} hepatocyte predictions to {args.output}")


if __name__ == "__main__":
    main()
