# Round-#3 measurement probes

Each script reproduces one measured number quoted in
[`../SCAN_ROUND3_FINDINGS.md`](../SCAN_ROUND3_FINDINGS.md). Run from the repo
root with the viewer environment (PySide6 not required for these):

```bash
python docs/scan_reports/probes/probe_seg_payload_memory.py old    # 2x peak (pre-fix)
python docs/scan_reports/probes/probe_seg_payload_memory.py new    # 1x peak (post-fix)
python docs/scan_reports/probes/probe_release_pixels.py 120        # buffers released + re-decoded
python docs/scan_reports/probes/probe_volume_memory.py 120 512 512 1.0 1.0 1.0   # 2.00x duplication
python docs/scan_reports/probes/probe_spacing_e2e.py               # invalid PixelSpacing -> px units
python docs/scan_reports/probes/probe_geometry_fuzz.py             # 10 degenerate geometry inputs
```
