"""Standard orthogonal MPR helpers (axial/coronal/sagittal)."""
from ..mpr_engine import MPREngine

def axial(engine: MPREngine):
    return engine.make_axial_plane()

def coronal(engine: MPREngine):
    return engine.make_coronal_plane()

def sagittal(engine: MPREngine):
    return engine.make_sagittal_plane()
