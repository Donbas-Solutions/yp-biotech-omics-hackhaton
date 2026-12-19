"""Repository and CSV checks with synthetic text fixtures only."""

import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ["guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"]
ROWS = [["001", "first", "1", "0.25", "3"], ["002", "second", "2", "1", "1e-4"]]


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="CSV review ")
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.out = self.folder / "result.csv"
        self.ref = self.folder / "input.csv"

    @staticmethod
    def write(path, rows, header=HEADER):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows([header, *rows])

    def cli(self, *args, expected=0):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_submission.py"), *args],
            cwd=self.folder,
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_valid_export_and_reference_formats(self):
        self.write(self.out, ROWS)
        original = self.out.read_bytes()
        self.cli(self.out)
        for padding in ([], ["", "", ""]):
            with self.subTest(width=2 + len(padding)):
                self.write(
                    self.ref, [r[:2] + padding for r in reversed(ROWS)], HEADER[: 2 + len(padding)]
                )
                self.cli("--input-only", self.ref)
                self.cli(self.out, "--reference", self.ref)
        self.assertEqual(self.out.read_bytes(), original)

    def test_invalid_numbers(self):
        for value in ("", "0", "-1", "NaN", "inf", "1_000", "bad"):
            with self.subTest(value=value):
                self.write(self.out, [ROWS[0][:4] + [value]])
                self.cli(self.out, expected=1)

    def test_invalid_layout_or_keys(self):
        for rows in (
            [],
            ROWS * 2,
            [ROWS[0][:-1]],
            [["", *ROWS[0][1:]]],
            [["001", " ", "1", "2", "3"]],
        ):
            with self.subTest(rows=rows):
                self.write(self.out, rows)
                self.cli(self.out, expected=1)
        self.write(self.out, ROWS, HEADER[::-1])
        self.cli(self.out, expected=1)

    def test_missing_extra_or_changed_rows(self):
        self.write(self.ref, ROWS)
        for rows in (
            ROWS[:1],
            ROWS + [["003", *ROWS[0][1:]]],
            [ROWS[0], ["002", "other", "1", "1", "1"]],
        ):
            with self.subTest(rows=rows):
                self.write(self.out, rows)
                self.cli(self.out, "--reference", self.ref, expected=1)


class AuditTests(unittest.TestCase):
    def test_check_is_read_only_and_detects_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = shutil.copy(ROOT / "warmup" / "audit.py", root)
            table = root / "input.tsv"
            columns = ["guid", "sequence", "length", "n_celltypes_measured"]
            columns.extend(
                f"{field}_{cell}"
                for field in ("rel", "log2", "active")
                for cell in ("mtubes", "tcell", "hepa")
            )
            values = ["example", "text", "4", "0"] + [""] * 9
            data = ("\t".join(columns) + "\n" + "\t".join(values) + "\n").encode()
            table.write_bytes(data)
            cmd = [sys.executable, script, "--train", table]
            options = {
                "cwd": root,
                "env": {**os.environ, "PYTHONPATH": str(ROOT / "src")},
                "timeout": 15,
                "capture_output": True,
            }
            subprocess.run(cmd, check=True, **options)
            report = root / "audit.md"
            original = report.read_bytes()
            table.write_bytes(data.replace(b"\n", b"\r\n"))
            subprocess.run(cmd + ["--check"], check=True, **options)
            table.write_bytes(data.replace(b"example", b"other"))
            result = subprocess.run(cmd + ["--check"], **options)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(report.read_bytes(), original)


class DocumentationTests(unittest.TestCase):
    def test_local_links_resolve_inside_checkout(self):
        for doc in ROOT.glob("*.md"):
            self.check_links(doc)
        for folder in ("docs", "warmup", "data"):
            for doc in (ROOT / folder).glob("*.md"):
                self.check_links(doc)

    def check_links(self, doc):
        for link in re.findall(r"\]\(([^)#]+)", doc.read_text(encoding="utf-8")):
            if link.startswith(("http://", "https://")):
                continue
            with self.subTest(doc=doc.name, link=link):
                target = (doc.parent / link).resolve()
                self.assertTrue(target.is_relative_to(ROOT))
                self.assertTrue(target.exists())
