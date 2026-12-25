"""Engine version shared by the AI service and the viewer.

The viewer cannot import ``ai_service`` (it runs in a separate environment), so
the expected value lives here and both sides import it. A mismatch means the
service process is older than the code on disk - the usual reason a newly added
model is missing from the AI tab's dropdown.
"""

ENGINE_VERSION = "2026-12-25-nnunet-v2-renal-masses-v5"
