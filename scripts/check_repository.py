"""Check the Git index and, optionally, the history reachable from HEAD."""

import argparse
import os
import subprocess
import sys


def git_paths(*args: str) -> set[bytes]:
    output = subprocess.check_output(["git", *args])
    return set(output.split(b"\0")) - {b""}


def blocked_paths(paths: set[bytes]) -> list[bytes]:
    """Apply the checkout's ignore rules even to force-added files."""
    if not paths:
        return []
    result = subprocess.run(
        ["git", "-c", "core.ignoreCase=true", "check-ignore", "--no-index", "--stdin", "-z", "-v"],
        input=b"\0".join(paths) + b"\0",
        stdout=subprocess.PIPE,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise SystemExit(result.returncode)
    # With -v -z each match is four NUL-separated fields, including negations.
    fields = iter(result.stdout.split(b"\0")[:-1])
    return sorted(
        path
        for source, _, pattern, path in zip(fields, fields, fields, fields, strict=True)
        if source == b".gitignore" and not pattern.startswith(b"!")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Also check earlier filenames")
    args = parser.parse_args()
    if subprocess.check_output(["git", "rev-parse", "--show-prefix"]).strip():
        parser.error("Run from the repository root")
    paths = git_paths("ls-files", "--cached", "-z")
    if args.history:
        if (
            subprocess.check_output(["git", "rev-parse", "--is-shallow-repository"]).strip()
            == b"true"
        ):
            parser.error("Full history required. Use a complete checkout.")
        paths.update(
            git_paths("log", "-m", "--no-renames", "--format=", "--name-only", "-z", "HEAD")
        )
    blocked = blocked_paths(paths)
    for path in blocked:
        print(f"Blocked by .gitignore: {os.fsdecode(path)!r}", file=sys.stderr)
    if blocked:
        return 1
    print(f"Checked {len(paths)} distinct paths.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
