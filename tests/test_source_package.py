"""Source archives contain the project while excluding build/cache artifacts."""
from pathlib import Path
from zipfile import ZipFile

from scripts.package_source import package


def test_source_archive_skips_build_artifacts_and_is_valid(tmp_path):
    root = tmp_path / "source"
    (root / "medview").mkdir(parents=True)
    (root / "medview" / "main.py").write_text("print('ok')", encoding="utf-8")
    junk = root / "build" / "generated.tmp"
    junk.parent.mkdir()
    junk.write_text("junk", encoding="utf-8")
    cache = root / "medview" / "__pycache__" / "module.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"cache")

    output = tmp_path / "release.zip"
    package(root, output)
    with ZipFile(output) as archive:
        names = set(archive.namelist())
        assert "medview/medview/main.py" in names
        assert "medview/build/generated.tmp" not in names
        assert "medview/medview/__pycache__/module.pyc" not in names
        assert archive.testzip() is None
