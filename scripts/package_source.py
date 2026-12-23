"""Create a verified source archive without renderer-specific payload rules."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

EXCLUDED = {
    "__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".venv",
    "node_modules", "build", "dist", ".mypy_cache",
}


def include(relative: Path) -> bool:
    return relative.suffix not in {".pyc", ".pyo"} and not any(
        part in EXCLUDED for part in relative.parts
    )


def package(root: Path, destination: Path) -> None:
    root = root.resolve()
    destination = destination.resolve()
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in root.rglob("*"):
            relative = path.relative_to(root)
            if path.is_file() and include(relative) and path.resolve() != destination:
                archive.write(path, Path("medview") / relative)
    with ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt archive entry: {bad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    package(args.root, args.destination)
    print(f"Created and verified: {args.destination}")
