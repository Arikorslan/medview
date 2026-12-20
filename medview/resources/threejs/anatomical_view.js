// Anatomical view directions in the glTF scene: LPS (L,P,S) -> (L,S,A).
// Direction is center-to-camera, not a transformation of patient coordinates.
export const ANATOMICAL_VIEWS = Object.freeze({
  anterior:  {direction:[0,0,1],  up:[0,1,0], label:'Anterior'},
  posterior: {direction:[0,0,-1], up:[0,1,0], label:'Posterior'},
  left:      {direction:[1,0,0],  up:[0,1,0], label:'Left'},
  right:     {direction:[-1,0,0], up:[0,1,0], label:'Right'},
  superior:  {direction:[0,1,0],  up:[0,0,1], label:'Superior'},
  inferior:  {direction:[0,-1,0], up:[0,0,-1], label:'Inferior'},
});

export function enclosingView(sizeXYZ, aspect, verticalFovDegrees=34, margin=1.15) {
  const [x,y,z] = sizeXYZ.map((value) => Math.max(0, Number(value) || 0));
  const radius = Math.max(Math.hypot(x,y,z) / 2, 0.5);
  const safeAspect = Math.max(0.02, Number(aspect) || 1);
  const halfVertical = Math.max(0.01, Math.min(1.5, Number(verticalFovDegrees) * Math.PI / 360));
  const halfHorizontal = Math.atan(Math.tan(halfVertical) * safeAspect);
  const limitingHalfAngle = Math.max(0.005, Math.min(halfVertical, halfHorizontal));
  return {
    radius,
    distance: radius / Math.sin(limitingHalfAngle) * margin,
    orthographicHalfHeight: radius / Math.min(1, safeAspect) * margin,
  };
}
