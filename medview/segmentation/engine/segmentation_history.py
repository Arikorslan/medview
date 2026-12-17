"""Legacy synchronous undo/redo history for small, non-GUI mask workflows.

The SegmentationDialog uses its own revision-checked worker-backed snapshot
service for medical-volume data. Do not call these copy methods for large masks
from the GUI thread; this utility is retained for small arrays and tests.
"""
from __future__ import annotations
import numpy as np


class MaskHistory:
    def __init__(self, limit: int = 30):
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []
        self.limit = limit

    def push(self, mask: np.ndarray) -> None:
        self._undo.append(np.array(mask, copy=True))
        if len(self._undo) > self.limit:
            self._undo = self._undo[-self.limit:]
        self._redo.clear()

    def undo(self, current: np.ndarray) -> np.ndarray | None:
        if not self._undo:
            return None
        self._redo.append(np.array(current, copy=True))
        return self._undo.pop()

    def redo(self, current: np.ndarray) -> np.ndarray | None:
        if not self._redo:
            return None
        self._undo.append(np.array(current, copy=True))
        return self._redo.pop()
