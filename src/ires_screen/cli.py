"""Command line interface: ``ires-screen {train,predict,evaluate}``.

All three commands use the ensemble (kernel/pool stack, tree heads and LightGBM heads) unless
``--model-type base`` selects the kernel/pool stack alone.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ires_screen import __version__
from ires_screen.config import Config, load_config
from ires_screen.data import read_input, read_train, write_submission
from ires_screen.ensemble import DEFAULT_CACHE, EnsemblePipeline
from ires_screen.ensemble import cross_validate as ensemble_cross_validate
from ires_screen.evaluation import PRIMARY_REPORT
from ires_screen.paths import DEFAULT_MODEL_KIND, MODEL_KINDS, default_model_path, train_path
from ires_screen.pipeline import IRESPipeline, cross_validate
from ires_screen.utils import configure_logging, get_logger

log = get_logger("ires_screen.cli")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, help="YAML config (default: built-in defaults)")
    p.add_argument(
        "--train", type=Path, help="training TSV (default: $IRES_TRAIN_PATH, then config)"
    )
    p.add_argument("--seed", type=int, help="override the config seed")


def _add_model_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model-type",
        choices=MODEL_KINDS,
        default=DEFAULT_MODEL_KIND,
        help="ensemble: kernel/pool stack blended with tree and LightGBM heads "
        "(needs ViennaRNA, default); base: kernel/pool stack alone",
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help="folding-feature cache of the ensemble (default: models/feature_cache)",
    )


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
    _add_model_options(t)
    t.add_argument(
        "--model",
        type=Path,
        help="output model file (default: models/ires_ensemble.joblib, or ires_screen.joblib "
        "for --model-type base)",
    )
    t.add_argument("--no-calibration", action="store_true", help="skip CV-based calibration")

    p = sub.add_parser("predict", help="write a submission CSV for an input without predictions")
    _add_common(p)
    p.add_argument("--input", type=Path, required=True, help="CSV with guid and sequence columns")
    p.add_argument("--output", type=Path, required=True, help="submission CSV to write")
    _add_model_options(p)
    p.add_argument(
        "--model",
        type=Path,
        help="trained model (default: models/ires_ensemble.joblib, or ires_screen.joblib "
        "for --model-type base)",
    )
    p.add_argument("--retrain", action="store_true", help="ignore a saved model and train first")

    e = sub.add_parser(
        "evaluate",
        help="cluster-grouped nested cross-validation with leaflet scoring (common outer split)",
    )
    _add_common(e)
    _add_model_options(e)
    e.add_argument(
        "--report",
        type=Path,
        help="metrics JSON (default: reports/local/cv_<model-type>.json)",
    )
    e.add_argument(
        "--save-oof",
        type=Path,
        help="also write the held-out log2 predictions as guid,fold,log2_* CSV "
        "(readable by scripts/check_cv.py --oof)",
    )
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


def _require_structure_features(kind: str) -> None:
    """Fail before any long computation if the ensemble cannot fold sequences."""
    if kind == "ensemble" and importlib.util.find_spec("RNA") is None:
        raise SystemExit(
            "The ensemble needs ViennaRNA (installed by environment.yml and by "
            "`pip install -e .`).\n"
            "Use --model-type base for the kernel/pool model alone."
        )


def _fit(kind: str, cfg: Config, df, args: argparse.Namespace):
    _require_structure_features(kind)
    if kind == "ensemble":
        return EnsemblePipeline(cfg).fit(df, args.cache)
    return IRESPipeline(cfg).fit(df)


def _load(kind: str, path: Path):
    return (EnsemblePipeline if kind == "ensemble" else IRESPipeline).load(path)


def _protect_destination(destination: Path, **sources: Path | None) -> None:
    for name, path in sources.items():
        if path is None:
            continue
        if destination.resolve() == path.resolve() or (
            destination.exists() and path.exists() and destination.samefile(path)
        ):
            raise SystemExit(f"Refusing to overwrite --{name}: {path}")


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _config(args)
    destination = args.model or default_model_path(args.model_type)
    _protect_destination(
        destination, config=args.config, train=train_path(args.train, cfg.data.train_path)
    )
    if args.no_calibration:
        cfg = dataclasses.replace(
            cfg, calibration=dataclasses.replace(cfg.calibration, enabled=False)
        )
    df = _load_train(args, cfg)
    out = _fit(args.model_type, cfg, df, args).save(destination)
    print(f"model saved to {out}")
    return 0


def _describe_saved_model(
    model: IRESPipeline | EnsemblePipeline, path: Path, args: argparse.Namespace, cfg: Config
) -> None:
    core = model.base_ if isinstance(model, EnsemblePipeline) else model
    meta = core.meta_
    log.info(
        "Loaded %s (format=%s, seed=%s, commit=%s, trained_at=%s)",
        path,
        meta["format"],
        core.config.seed,
        meta.get("git_commit") or "unknown",
        meta.get("trained_at", "unknown"),
    )
    ignored = []
    if args.seed is not None and args.seed != core.config.seed:
        ignored.append(f"--seed={args.seed} (saved seed={core.config.seed})")
    if args.config is not None and cfg != core.config:
        ignored.append(f"--config={args.config}")
    if args.train is not None:
        ignored.append(f"--train={args.train}")
    if ignored:
        log.warning(
            "Using saved model %s. Ignoring %s. Use --retrain to apply training options.",
            path,
            ", ".join(ignored),
        )


def _cmd_predict(args: argparse.Namespace) -> int:
    cfg = _config(args)
    model_path = args.model or default_model_path(args.model_type)
    training = train_path(args.train, cfg.data.train_path)
    _protect_destination(
        args.output, input=args.input, model=model_path, config=args.config, train=training
    )
    _protect_destination(model_path, input=args.input, config=args.config, train=training)
    try:
        df_in = read_input(args.input)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.retrain or not model_path.exists():
        log.info("no saved model at %s (or --retrain): training first", model_path)
        model = _fit(args.model_type, cfg, _load_train(args, cfg), args)
        model.save(model_path)
    else:
        _require_structure_features(args.model_type)
        try:
            model = _load(args.model_type, model_path)
        except TypeError as exc:
            raise SystemExit(f"{exc}\nPass --model-type to match the saved model.") from exc
        _describe_saved_model(model, model_path, args, cfg)
    submission = model.predict_submission(df_in)
    if not submission[["guid", "sequence"]].equals(df_in[["guid", "sequence"]]):
        raise SystemExit("Submission keys differ from the input CSV")
    out = write_submission(submission, args.output)
    print(f"wrote {len(df_in)} predictions to {out}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _config(args)
    report_path = args.report or Path("reports/local") / f"cv_{args.model_type}.json"
    _protect_destination(
        report_path, config=args.config, train=train_path(args.train, cfg.data.train_path)
    )
    df = _load_train(args, cfg)
    _require_structure_features(args.model_type)
    if args.model_type == "ensemble":
        result = ensemble_cross_validate(df, cfg, args.cache)
    else:
        result = cross_validate(df, cfg)
    payload = result.to_dict(cfg)
    print(payload["note"])
    print(
        f"Outer split: {payload['protocol']} seed={payload['split_seed']} "
        f"sha256={payload['split_sha256']}"
    )
    summary = payload["fold_summary"]
    print(f"Fold mean {summary['mean']:.2f}, SD {summary['sd_over_folds']:.2f}")
    for name, report in result.reports.items():
        label = "Primary CV (official thresholds)" if name == PRIMARY_REPORT else "Experimental CV"
        print(f"\n== {label} / {name} ==\n{report.format()}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nmetrics written to {report_path}")
    if args.save_oof:
        _protect_destination(args.save_oof, train=train_path(args.train, cfg.data.train_path))
        args.save_oof.parent.mkdir(parents=True, exist_ok=True)
        result.oof_table().to_csv(args.save_oof, index=False)
        print(f"held-out predictions written to {args.save_oof}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(-1 if args.quiet else args.verbose)
    handlers = {"train": _cmd_train, "predict": _cmd_predict, "evaluate": _cmd_evaluate}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
