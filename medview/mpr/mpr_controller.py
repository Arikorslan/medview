"""MPR controller (UI-facing orchestration).

Currently the MPRWorkstation widget owns interaction state directly.
This module exists as the integration point for future controller extraction
(e.g. shared crosshair state, multiple linked workspaces, undo/redo).
"""
from __future__ import annotations

from .mpr_engine import MPREngine


class MPRController:
    def __init__(self, engine: MPREngine):
        self.engine = engine

    def reset(self) -> None:
        self.engine.reset_crosshair()
