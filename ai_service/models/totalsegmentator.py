"""Optional TotalSegmentator capability discovery.

The upstream package is not imported at service startup. This module keeps the
base AI service usable without PyTorch/TotalSegmentator installed.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
from typing import Any


def is_installed() -> bool:
    try:
        return importlib.util.find_spec("totalsegmentator") is not None
    except (ImportError, ValueError):
        return False


def package_version() -> str:
    try:
        return importlib.metadata.version("TotalSegmentator")
    except importlib.metadata.PackageNotFoundError:
        return ""
    except Exception:
        return ""


def task_labels(task_name: str) -> dict[str, str]:
    """Return the upstream task's label-index map without inventing labels."""
    if not task_name:
        return {}
    classes: Any
    try:
        from totalsegmentator.registry import get_task_classes  # type: ignore

        classes = get_task_classes(task_name)
    except Exception:
        # Compatibility with older supported TotalSegmentator versions.
        try:
            from totalsegmentator.map_to_binary import class_map  # type: ignore

            classes = class_map[task_name]
        except Exception:
            return {}
    if not isinstance(classes, dict):
        return {}
    return {str(key): str(value) for key, value in classes.items()}
