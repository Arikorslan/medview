"""Oblique MPR reconstruction helpers."""
from ..mpr_engine import MPREngine

def oblique(engine: MPREngine):
    return engine.make_oblique_plane()
