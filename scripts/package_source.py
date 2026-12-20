"""Package MedView while preserving vendored Three.js runtime build files."""
from __future__ import annotations
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

EXCLUDED = {'__pycache__','.pytest_cache','.ruff_cache','.git','.venv',
            'node_modules','build','dist'}
VENDOR_RUNTIME = ('medview','resources','threejs','vendor','three','build')
REQUIRED = ('medview/resources/threejs/viewer.bundle.js',
            'medview/resources/threejs/vendor/three/build/three.module.js',
            'medview/resources/threejs/vendor/three/build/three.core.js')


def include(relative: Path) -> bool:
    parts = relative.parts
    vendor_build = parts[:len(VENDOR_RUNTIME)] == VENDOR_RUNTIME
    return (relative.suffix not in {'.pyc','.pyo'} and
            not any(x in EXCLUDED and not (x == 'build' and vendor_build)
                    for x in parts))


def package(root: Path, destination: Path) -> None:
    root = root.resolve()
    for required in REQUIRED:
        if not (root / required).is_file():
            raise FileNotFoundError(f'Required Three.js runtime file missing: {required}')
    with ZipFile(destination, 'w', ZIP_DEFLATED, compresslevel=6) as archive:
        for path in root.rglob('*'):
            relative = path.relative_to(root)
            if path.is_file() and include(relative) and path.resolve() != destination.resolve():
                archive.write(path, Path('medview') / relative)
    with ZipFile(destination) as archive:
        names = set(archive.namelist())
        for required in REQUIRED:
            if f'medview/{required}' not in names:
                raise ValueError(f'Required Three.js file omitted from archive: {required}')
        bad = archive.testzip()
        if bad:
            raise ValueError(f'Corrupt archive entry: {bad}')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    package(args.root, args.destination)
    print(f'Created and verified: {args.destination}')
