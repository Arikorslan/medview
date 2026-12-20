"""The released ZIP must include Three.js vendor runtime even inside build/."""
from pathlib import Path
from zipfile import ZipFile
from scripts.package_source import package, REQUIRED


def test_release_archive_preserves_vendored_runtime_and_skips_build_artifacts(tmp_path):
    root=tmp_path/'source'
    for name in REQUIRED:
        file=root/name
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text('runtime',encoding='utf-8')
    junk=root/'build'/'generated.tmp'
    junk.parent.mkdir();junk.write_text('junk')
    output=tmp_path/'release.zip';package(root,output)
    with ZipFile(output) as archive:
        names=set(archive.namelist())
        assert all(f'medview/{name}' in names for name in REQUIRED)
        assert 'medview/build/generated.tmp' not in names
        assert archive.testzip() is None
