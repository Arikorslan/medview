"""Device/GPU detection and selection."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class DeviceStatus:
    cuda_available: bool = False
    device_count: int = 0
    devices: list[dict[str, Any]] = None
    selected_device: str = "cpu"
    torch_available: bool = False
    monai_available: bool = False
    simpleitk_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["devices"] is None:
            d["devices"] = []
        return d


def detect_environment(preferred: str = "auto") -> DeviceStatus:
    status = DeviceStatus(devices=[])

    # torch
    try:
        import torch  # type: ignore
        status.torch_available = True
        status.cuda_available = bool(torch.cuda.is_available())
        status.device_count = int(torch.cuda.device_count()) if status.cuda_available else 0
        devices = []
        for i in range(status.device_count):
            try:
                props = torch.cuda.get_device_properties(i)
                devices.append({
                    "index": i,
                    "name": props.name,
                    "total_memory_mb": int(getattr(props, "total_memory", 0) / (1024 * 1024)),
                    "major": int(getattr(props, "major", 0)),
                    "minor": int(getattr(props, "minor", 0)),
                })
            except Exception as e:
                devices.append({"index": i, "name": f"cuda:{i}", "error": str(e)})
        status.devices = devices
    except Exception:
        status.torch_available = False
        status.cuda_available = False
        status.device_count = 0
        status.devices = []

    # monai
    try:
        import monai  # type: ignore  # noqa: F401
        status.monai_available = True
    except Exception:
        status.monai_available = False

    # SimpleITK
    try:
        import SimpleITK  # type: ignore  # noqa: F401
        status.simpleitk_available = True
    except Exception:
        status.simpleitk_available = False

    # select
    pref = (preferred or "auto").lower()
    if pref == "cpu":
        status.selected_device = "cpu"
    elif pref.startswith("cuda"):
        status.selected_device = pref if status.cuda_available else "cpu"
    else:
        status.selected_device = "cuda:0" if status.cuda_available else "cpu"

    return status
