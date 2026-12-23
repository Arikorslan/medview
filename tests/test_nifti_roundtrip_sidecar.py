import json

from medview.segmentation.io.nifti_io import _attach_medview_sidecars


def test_medview_labelmap_summary_sidecar_is_attached(tmp_path):
    nifti = tmp_path / "total_segmentation.nii.gz"
    summary = {
        "medview_export_summary": {"version": 1, "kind": "mask_nifti"},
        "labels": [
            {"label": 1, "name": "Liver", "color": "#c0392b", "visible": True, "locked": False},
            {"label": 2, "name": "Kidney", "color": "#2980b9", "visible": False, "locked": True},
        ],
    }
    (tmp_path / "total_segmentation.nii.gz.summary.json").write_text(json.dumps(summary))
    meta = {}

    _attach_medview_sidecars(nifti, meta)

    assert meta["medview_summary"] == summary
    assert [segment["name"] for segment in meta["medview_summary"]["labels"]] == ["Liver", "Kidney"]
