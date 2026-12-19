"""Paired cluster CV for the hepatocyte specialist and both main-task predictors."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config

from ires_screen.bonus import read_hepa, specialist
from ires_screen.config import load_config
from ires_screen.constants import DEFAULT_SEED
from ires_screen.cv import make_folds
from ires_screen.data import read_train
from ires_screen.ensemble import DEFAULT_CACHE, EnsemblePipeline, attach_lgbm_features
from ires_screen.paths import train_path
from ires_screen.scoring import bonus_score
from ires_screen.trees.data import cached_features
from ires_screen.trees.model import strata
from ires_screen.utils import git_commit, package_versions


def compare_fold(index, tr, te, hepa, main, features, positions):
    # The specialist sees only measured hepatocyte rows. Exclude entire test
    # clusters from the main models, including rows without a hepa measurement.
    test = hepa.iloc[te]
    keep = np.flatnonzero(~main.cluster.isin(test.cluster))
    held = features.take(positions[te])
    model = specialist().fit(hepa.iloc[tr], fs=features.take(positions[tr]))
    ensemble = EnsemblePipeline(load_config(None)).fit(
        main.iloc[keep], features=features.take(keep)
    )
    seqs = test.sequence.tolist()
    preds = {
        "specialist": model.predict_log2(held)[:, 0],
        "ensemble": ensemble.predict_log2(seqs, features=held)[:, 2],
        "default": ensemble.base_.predict_log2(seqs)[:, 2],
    }
    print(f"Completed fold {index}", file=sys.stderr, flush=True)
    return te, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--output", type=Path, help="Save aggregate metrics as JSON")
    args = ap.parse_args()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    clock = time.perf_counter()
    path = train_path(args.train)
    if args.output and args.output.resolve() == path.resolve():
        ap.error("Refusing to overwrite training data")
    hepa = read_hepa(path)
    y_hepa = hepa[["log2_hepa"]].to_numpy()
    splits = make_folds(y_hepa, hepa.cluster.to_numpy(), 4, DEFAULT_SEED, labels=strata(y_hepa))
    general = read_train(path)
    positions = general.set_index("guid").index.get_indexer(hepa.guid)
    if (positions < 0).any() or general.sequence.iloc[positions].tolist() != hepa.sequence.tolist():
        raise ValueError("Cannot align training tables")
    features = attach_lgbm_features(
        cached_features(general.sequence.tolist(), DEFAULT_CACHE, ks=(1,)), DEFAULT_CACHE
    )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.jobs)(
            delayed(compare_fold)(i, tr, te, hepa, general, features, positions)
            for i, (tr, te) in enumerate(splits, 1)
        )
    y = hepa.log2_hepa.to_numpy()
    pooled = {name: np.full(len(y), np.nan) for name in results[0][1]}
    folds = []
    for te, predictions in results:
        folds.append({name: bonus_score(y[te], p) for name, p in predictions.items()})
        for name, p in predictions.items():
            pooled[name][te] = p
    report = {
        "seed": DEFAULT_SEED,
        "rows": len(y),
        "clusters": hepa.cluster.nunique(),
        "pooled": {name: bonus_score(y, p) for name, p in pooled.items()},
        "folds": folds,
        "started_at": started_at,
        "seconds": round(time.perf_counter() - clock, 1),
        "git_commit": git_commit(),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "config": load_config(None).to_dict(),
        "versions": package_versions(),
    }
    summary = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
