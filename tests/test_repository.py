"""Exercise the same path guard used by pre-commit and CI in an isolated repository."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts" / "check_repository.py"


def test_guard_catches_forced_adds_and_deleted_history(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    def guard(*args):
        return subprocess.run(
            [sys.executable, GUARD, *args], cwd=tmp_path, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.name", "Repository test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "core.hooksPath", "no-hooks")
    shutil.copy(ROOT / ".gitignore", tmp_path)
    allowed = [
        "data/raw/.gitkeep",
        "data/README.md",
        "models/.gitkeep",
        "src/ires_screen/models/stack.py",
        "warmup/composition.csv",
        "warmup/feature_stats.csv",
        "reports/cv_metrics.json",
    ]
    blocked = [
        "data/raw/anything",
        "data/processed/table.parquet",
        "data/export.xlsx",
        "exports/benchmark file.zip",
        "results/data.jsonl",
        "models/latest.bin",
        "warmup/warmup_dataset.tsv",
        "submission_Team.csv",
        "model.joblib",
        "outputs/cv_summary_cluster.json",
        "cache/features.dat",
        "reports/local/cv_metrics.json",
        "rehearsal.log",
        "warmup/data_rfam/source.fa.gz",
        "backup/DATA.CSV",
    ]
    for name in allowed + blocked:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")
    git("add", ".gitignore", *allowed)
    assert guard().returncode == 0
    git("add", "-f", *blocked)
    result = guard()
    assert result.returncode == 1
    for name in blocked:
        assert name in result.stderr
    git("commit", "-qm", "fixture with blocked filenames")
    git("rm", "--cached", "--", *blocked)
    git("commit", "-qm", "remove blocked filenames")
    assert guard().returncode == 0
    history = guard("--history")
    assert history.returncode == 1
    assert "exports/benchmark file.zip" in history.stderr
