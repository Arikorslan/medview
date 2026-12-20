"""Apply one display material to an existing GLB without changing geometry."""
from __future__ import annotations
import json
import re
import struct


def color_glb(payload: bytes, color: str, opacity: float) -> bytes:
    """Return GLB with PBR base color/opacity; preserve binary geometry bytes.

    The source viewer's numeric Y-up millimetre coordinates are unchanged.
    """
    if not re.fullmatch(r'#[0-9a-fA-F]{6}',str(color)):
        raise ValueError('Color must be #RRGGBB')
    alpha=float(opacity)
    if not 0 <= alpha <= 1:
        raise ValueError('Opacity must be between 0 and 1')
    data=bytes(payload)
    if len(data)<20:
        raise ValueError('Invalid GLB')
    magic,version,total=struct.unpack_from('<4sII',data)
    length,kind=struct.unpack_from('<I4s',data,12)
    if magic!=b'glTF' or version!=2 or total!=len(data) or kind!=b'JSON' or length%4 or 20+length>len(data):
        raise ValueError('Invalid GLB header')
    doc=json.loads(data[20:20+length].decode('utf-8'))
    if not doc.get('meshes'):
        raise ValueError('GLB has no mesh')
    rgb=[int(color[i:i+2],16)/255 for i in (1,3,5)]
    # Qt / CSS colors are sRGB, but glTF baseColorFactor is linear.
    rgb=[x/12.92 if x<=0.04045 else ((x+0.055)/1.055)**2.4 for x in rgb]
    material={'name':'MedView display color','pbrMetallicRoughness':{
        'baseColorFactor':rgb+[alpha],'metallicFactor':0.0,'roughnessFactor':0.65},
        'alphaMode':'BLEND' if alpha<1 else 'OPAQUE','doubleSided':True}
    materials=doc.setdefault('materials',[]);index=len(materials);materials.append(material)
    for mesh in doc['meshes']:
        for primitive in mesh.get('primitives',[]):
            primitive['material']=index
            # Keep authored per-vertex grayscale image modulation, when present;
            # the selected base color deliberately multiplies it.
    text=json.dumps(doc,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf-8')
    text+=b' '*((-len(text))%4)
    rest=data[20+length:]
    return struct.pack('<4sII',b'glTF',2,20+len(text)+len(rest))+struct.pack('<I4s',len(text),b'JSON')+text+rest
