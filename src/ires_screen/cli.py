"""Command line interface: ``ires-screen {train,predict,evaluate}``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ires_screen import __version__
from ires_screen.config import Config, load_config
from ires_screen.data import read_input, read_train, write_submission
from ires_screen.paths import default_model_path, train_path
from ires_screen.pipeline import IRESPipeline, cross_validate
from ires_screen.utils import configure_logging, get_logger

log = get_logger("ires_screen.cli")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, help="YAML config (default: built-in defaults)")
    p.add_argument(
        "--train", type=Path, help="training TSV (default: $IRES_TRAIN_PATH, then config)"
    )
    p.add_argument("--seed", type=int, help="override the config seed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ires-screen",
        description="Predict IRES activity ratios (myotubes, CD8 T cells, hepatocytes).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more logging")
    parser.add_argument("-q", "--quiet", action="store_true", help="warnings only")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="fit the model on the training table and save it")
    _add_common(t)
    t.add_argument(
        "--model", type=Path, help="output model file (default: models/ires_screen.joblib)"
    )
    t.add_argument("--no-calibration", action="store_true", help="skip CV-based calibration")

    p = sub.add_parser("predict", help="write a submission CSV for an input without predictions")
    _add_common(p)
    p.add_argument("--input", type=Path, required=True, help="CSV with guid and sequence columns")
    p.add_argument("--output", type=Path, required=True, help="submission CSV to write")
    p.add_argument("--model", type=Path, help="trained model (default: models/ires_screen.joblib)")
    p.add_argument("--retrain", action="store_true", help="ignore a saved model and train first")

    e = sub.add_parser("evaluate", help="cluster-grouped cross-validation with leaflet scoring")
    _add_common(e)
    e.add_argument("--report", type=Path, default=Path("reports/cv_metrics.json"))
    return parser


def _config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg = dataclasses.replace(cfg, seed=args.seed)
    return cfg


def _load_train(args: argparse.Namespace, cfg: Config):
    path = train_path(args.train, cfg.data.train_path)
    if not path.exists():
        raise SystemExit(
            f"training table not found: {path}\n"
            "Set --train, or $IRES_TRAIN_PATH, or run `make data` (see data/README.md)."
        )
    log.info("reading %s", path)
    return read_train(path)


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _config(args)
    if args.no_calibration:
        cfg = dataclasses.replace(
            cfg, calibration=dataclasses.replace(cfg.calibration, enabled=False)
        )
    model = IRESPipeline(cfg).fit(_load_train(args, cfg))
    out = model.save(args.model or default_model_path())
    print(f"model saved to {out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    cfg = _config(args)
    model_path = args.model or default_model_path()
    if args.retrain or not model_path.exists():
        log.info("no saved model at %s (or --retrain): training first", model_path)
        model = IRESPipeline(cfg).fit(_load_train(args, cfg))
        model.save(model_path)
    else:
        model = IRESPipeline.load(model_path)
    df_in = read_input(args.input)
    out = write_submission(model.predict_submission(df_in), args.output)
    print(f"wrote {len(df_in)} predictions to {out}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _config(args)
    df = _load_train(args, cfg)
    result = cross_validate(df, cfg)
    for name, report in result.reports.items():
        print(f"\n== {name} ==\n{report.format()}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result.to_dict(cfg), indent=2) + "\n", encoding="utf-8")
    print(f"\nmetrics written to {args.report}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(-1 if args.quiet else args.verbose)
    handlers = {"train": _cmd_train, "predict": _cmd_predict, "evaluate": _cmd_evaluate}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
