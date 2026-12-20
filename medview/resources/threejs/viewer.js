import * as THREE from './vendor/three/build/three.module.js';
import { OrbitControls } from './vendor/three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from './vendor/three/examples/jsm/loaders/GLTFLoader.js';
import { OrganSceneRegistry, disposeThreeObject, disposeMaterial } from './organ_registry.js';
import { OrganLoadCoordinator } from './load_coordinator.js';
import { ANATOMICAL_VIEWS, enclosingView } from './anatomical_view.js';

window.__medviewModuleStarted = true;

const canvas = document.getElementById('scene-canvas');
const viewport = document.getElementById('viewport');
const badge = document.getElementById('webgl-badge');
const statusLine = document.getElementById('scene-status');
const coordinateLine = document.getElementById('selected-coordinate');
const errorPanel = document.getElementById('webgl-error');
const errorMessage = document.getElementById('webgl-error-message');
const toast = document.getElementById('scene-toast');
const organList = document.getElementById('organ-list');
const emptyState = document.getElementById('empty-state');
const organCount = document.getElementById('organ-count');

let organs = new Map();
const ghostOriginalOpacity = new Map();
let ghostFocusId = null;
const organLoads = new OrganLoadCoordinator();
const overlayLoads = new OrganLoadCoordinator();
let bridge = null;
let scene = null;
let organRegistry = null;
let camera = null;
let renderer = null;
let renderFrameRequest = 0;
let controls = null;
let loader = null;
let axesHelper = null;
let gridHelper = null;
let toastTimer = 0;
let userMovedCamera = false;
let lastCameraPreset = 'anterior';
let orthographicHalfHeight = 100;
let rendererStatus = null;
let rendererFailure = null;
let cutaway = null;
let cutawayGeneration = 0;
let cutawayPlane = null;
window.__medviewCutawayStatus = {enabled:false};

function applyCutawayClipping() {
  if (!renderer) return;
  renderer.localClippingEnabled = Boolean(cutawayPlane);
  let clippedMeshes = 0;
  for (const record of organs.values()) record.root.traverse(node => {
    if (!node.isMesh || !node.material) return;
    if (cutawayPlane) clippedMeshes += 1;
    for (const material of (Array.isArray(node.material) ? node.material : [node.material])) {
      material.clippingPlanes = cutawayPlane ? [cutawayPlane] : [];
      material.needsUpdate = true;
    }
  });
  window.__medviewCutawayStatus.clippedMeshes = clippedMeshes;
}

function setAxialCutaway(payload) {
  const generation = ++cutawayGeneration;
  if (cutaway) { scene.remove(cutaway); disposeThreeObject(cutaway); cutaway = null; }
  cutawayPlane = null; window.__medviewCutawayStatus = {enabled:false}; applyCutawayClipping();
  if (!payload || !payload.enabled) { renderOnce(); return; }
  const corners = payload.corners_yup;
  const normal = payload.normal_yup;
  if (!Array.isArray(corners) || corners.length !== 4 || !Array.isArray(normal) || normal.length !== 3
      || !String(payload.image || '').startsWith('data:image/png;base64,')) {
    showToast('Cutaway data invalid'); renderOnce(); return;
  }
  const points = corners.map(p => new THREE.Vector3(...p));
  const n = new THREE.Vector3(...normal).normalize();
  if (![...corners.flat(),...normal].every(Number.isFinite) || n.lengthSq() < 0.5) return;
  const image = new Image();
  image.onload = () => {
    if (generation !== cutawayGeneration || !scene) return;
    const texture = new THREE.Texture(image); texture.colorSpace = THREE.SRGBColorSpace;
    texture.magFilter = THREE.NearestFilter; texture.minFilter = THREE.LinearFilter;
    texture.generateMipmaps = false; texture.needsUpdate = true;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(points.flatMap(p=>p.toArray()),3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute([0,1,1,1,1,0,0,0],2));
    geo.setIndex([0,1,2,0,2,3]); geo.computeVertexNormals();
    const material = new THREE.MeshBasicMaterial({map:texture,transparent:true,alphaTest:0.5,side:THREE.DoubleSide,depthWrite:true});
    cutaway = new THREE.Mesh(geo,material); cutaway.name='Source image cutaway';
    scene.add(cutaway);
    cutawayPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(n,points[0]);
    window.__medviewCutawayStatus = {enabled:true, sliceIndex:Number(payload.slice_index)};
    applyCutawayClipping(); renderOnce();
  };
  image.onerror = () => { if (generation === cutawayGeneration) showToast('Cutaway image failed to load'); };
  image.src = payload.image;
}


let intensityVolume = null;
let intensityToken = 0;
let intensityUniforms = null;
window.__medviewIntensityVolume = {enabled:false};
function reportIntensityStatus(result) {
  window.__medviewIntensityVolume = result;
  if (bridge) bridge.reportIntensityVolumeStatus(JSON.stringify(result));
}
function clearIntensityVolume() {
  ++intensityToken;
  if (intensityVolume) {
    scene.remove(intensityVolume);
    intensityVolume.geometry.dispose(); intensityVolume.material.dispose();
    intensityUniforms.uImage.value.dispose(); intensityUniforms.uMask.value.dispose();
    intensityVolume = null; intensityUniforms = null;
  }
  reportIntensityStatus({enabled:false}); renderOnce();
}
const intensityVertex = `
out vec3 vLocal;
void main() {
  vLocal = position + vec3(0.5);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const intensityFragment = `
precision highp float;
precision highp sampler3D;
in vec3 vLocal;
uniform sampler3D uImage;
uniform sampler3D uMask;
uniform mat4 uInverseWorld;
uniform vec3 uDims;
uniform float uCenter;
uniform float uWidth;
uniform float uThreshold;
uniform float uOpacity;
uniform bool uInvert;
out vec4 outColor;
void main() {
  vec3 eye = (uInverseWorld * vec4(cameraPosition,1.0)).xyz + vec3(0.5);
  vec3 direction = normalize(vLocal-eye);
  vec3 safeDir = vec3(abs(direction.x)<1e-8 ? 1e-8 : direction.x,
                      abs(direction.y)<1e-8 ? 1e-8 : direction.y,
                      abs(direction.z)<1e-8 ? 1e-8 : direction.z);
  vec3 a=(vec3(0.0)-eye)/safeDir;
  vec3 b=(vec3(1.0)-eye)/safeDir;
  vec3 tmin=min(a,b), tmax=max(a,b);
  float start=max(max(max(tmin.x,tmin.y),tmin.z),0.0);
  float end=min(min(tmax.x,tmax.y),tmax.z);
  if (end<=start) discard;
  vec3 delta=direction*(end-start);
  float steps=max(1.0,ceil(2.0*max(max(abs(delta.x)*uDims.x,abs(delta.y)*uDims.y),abs(delta.z)*uDims.z)));
  // Native dimensions are capped at 512, so 1024 samples cover each ray at <=0.5 voxel per axis.
  float maximum=-1.0;
  for(int i=0;i<1024;i++) {
    if(float(i)>=steps)break;
    vec3 p=eye+direction*(start+(float(i)+0.5)*(end-start)/steps);
    if(texture(uMask,p).r<0.5)continue;
    float value=texture(uImage,p).r;
    float brightness = uWidth<=1.0 ? (value<=uCenter-0.5 ? 0.0:1.0)
      : clamp((value-(uCenter-0.5-(uWidth-1.0)*0.5))/(uWidth-1.0),0.0,1.0);
    if(uInvert)brightness=1.0-brightness;
    maximum=max(maximum,brightness);
  }
  if(maximum<uThreshold || maximum<0.0)discard;
  outColor=vec4(vec3(maximum),uOpacity);
}`;
function setIntensityControls(payload) {
  if (!intensityUniforms || !payload) return;
  const finite=(x,def)=>Number.isFinite(Number(x))?Number(x):def;
  intensityUniforms.uCenter.value=finite(payload.center,40);
  intensityUniforms.uWidth.value=Math.max(1,finite(payload.width,400));
  intensityUniforms.uThreshold.value=THREE.MathUtils.clamp(finite(payload.threshold,0.65),0,1);
  intensityUniforms.uOpacity.value=THREE.MathUtils.clamp(finite(payload.opacity,0.7),0,1);
  intensityUniforms.uInvert.value=Boolean(payload.invert); renderOnce();
}
function setOrganIntensityVolume(payload) {
  clearIntensityVolume();
  if (!payload || !payload.enabled) return;
  const token=intensityToken;
  if (!renderer?.capabilities?.isWebGL2) { reportIntensityStatus({enabled:false,error:'Internal intensity projection requires WebGL 2.'}); return; }
  const gl=renderer.getContext(); const size=gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
  const dims=payload.shape_xyz; const matrix=payload.matrix_column_major;
  if (!Array.isArray(dims) || dims.length!==3 || dims.some(d=>!Number.isInteger(d)||d<=0||d>512||d>size)
      || !Array.isArray(matrix) || matrix.length!==16 || !matrix.every(Number.isFinite)
      || !/^\/__volume\/[A-Za-z0-9_-]+\.bin$/.test(String(payload.path))) {
    reportIntensityStatus({enabled:false,error:'Invalid volume data or texture exceeds device limit; no lower resolution was substituted.'}); return;
  }
  const count=dims[0]*dims[1]*dims[2];
  if (count>24000000) {reportIntensityStatus({enabled:false,error:'Volume exceeds native-resolution budget.'});return;}
  fetch(payload.path,{cache:'no-store',credentials:'same-origin'}).then(r=>{
    if(!r.ok)throw new Error(`Image transfer failed (HTTP ${r.status})`);return r.arrayBuffer();
  }).then(buffer=>{
    if(token!==intensityToken)return;
    if(buffer.byteLength!==count*5)throw new Error('Image transfer length mismatch.');
    const image=new THREE.Data3DTexture(new Float32Array(buffer,0,count),...dims);
    image.format=THREE.RedFormat;image.type=THREE.FloatType;image.internalFormat='R32F';
    // Nearest-neighbor image and mask samples use the same source voxel.
    // Linear filtering would mix adjacent OUTSIDE-organ voxels into a
    // masked sample, potentially fabricating bright boundary signal.
    const linear=false;
    image.minFilter=THREE.NearestFilter;
    image.magFilter=THREE.NearestFilter;
    image.generateMipmaps=false;image.unpackAlignment=1;image.needsUpdate=true;
    const mask=new THREE.Data3DTexture(new Uint8Array(buffer,count*4,count),...dims);
    mask.format=THREE.RedFormat;mask.type=THREE.UnsignedByteType;mask.internalFormat='R8';
    mask.minFilter=THREE.NearestFilter;mask.magFilter=THREE.NearestFilter;
    mask.generateMipmaps=false;mask.unpackAlignment=1;mask.needsUpdate=true;
    const transform=new THREE.Matrix4().fromArray(matrix);
    const inverse=transform.clone().invert();
    intensityUniforms={uImage:{value:image},uMask:{value:mask},uInverseWorld:{value:inverse},
      uDims:{value:new THREE.Vector3(...dims)},uCenter:{value:40},uWidth:{value:400},
      uThreshold:{value:0.65},uOpacity:{value:0.7},uInvert:{value:false}};
    const material=new THREE.ShaderMaterial({glslVersion:THREE.GLSL3,vertexShader:intensityVertex,
      fragmentShader:intensityFragment,uniforms:intensityUniforms,transparent:true,
      side:THREE.BackSide,depthWrite:false,depthTest:false});
    intensityVolume=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),material);
    intensityVolume.matrixAutoUpdate=false;intensityVolume.matrix.copy(transform);
    intensityVolume.frustumCulled=false;intensityVolume.renderOrder=5;
    intensityVolume.name='Experimental source intensity MIP';scene.add(intensityVolume);
    setIntensityControls(payload);
    reportIntensityStatus({enabled:true,shape:dims,interpolation:linear?'linear':'nearest',invalidInside:Number(payload.invalid_inside_mask || 0),
      note:'Maximum-intensity projection; bright voxels are not classified lesions.'});renderOnce();
  }).catch(error=>{ if(token===intensityToken) {clearIntensityVolume();reportIntensityStatus({enabled:false,error:String(error?.message || error)});} });
}

function setBadge(kind, message) {
  badge.className = `status-badge status-${kind}`;
  badge.querySelector('span').textContent = message;
}

function showToast(message, duration = 2800) {
  toast.textContent = String(message || '');
  toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => { toast.hidden = true; }, duration);
}

function showWebGLError(message) {
  const text = String(message || 'WebGL initialization failed.');
  errorMessage.textContent = text;
  errorPanel.hidden = false;
  setBadge('error', '3D renderer unavailable');
  rendererFailure = text;
  statusLine.textContent = text;
  if (bridge) bridge.reportRendererStatus(JSON.stringify({ webgl: false, error: text }));
}

function reportHardware(rendererInstance) {
  const gl = rendererInstance.getContext();
  const debugExtension = gl.getExtension('WEBGL_debug_renderer_info');
  const rendererName = debugExtension
    ? String(gl.getParameter(debugExtension.UNMASKED_RENDERER_WEBGL) || 'Unknown WebGL renderer')
    : 'Renderer identity not exposed by the browser';
  const vendorName = debugExtension
    ? String(gl.getParameter(debugExtension.UNMASKED_VENDOR_WEBGL) || 'Unknown vendor')
    : 'Vendor identity not exposed';
  const softwareLike = /swiftshader|llvmpipe|softpipe|software raster|warp|basic render/i.test(rendererName);
  const details = {
    webgl: true,
    webglVersion: String(gl.getParameter(gl.VERSION) || ''),
    shadingLanguageVersion: String(gl.getParameter(gl.SHADING_LANGUAGE_VERSION) || ''),
    userAgent: String(navigator.userAgent || ''),
    platform: String(navigator.platform || ''),
    vendor: vendorName,
    renderer: rendererName,
    softwareLike,
    maxTextureSize: Number(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 0),
    maxVertexAttribs: Number(gl.getParameter(gl.MAX_VERTEX_ATTRIBS) || 0),
    powerPreference: 'high-performance',
  };
  rendererStatus = details;
  if (bridge) bridge.reportRendererStatus(JSON.stringify(details));
  if (softwareLike) {
    // Avoid rendering millions of unnecessary software-rasterized pixels on
    // machines where Chromium has no hardware WebGL acceleration.
    rendererInstance.setPixelRatio(1);
    setBadge('warning', 'Software WebGL reported');
    showToast('The browser reports a software WebGL renderer. No CPU 3D substitute is being used.', 7000);
  } else if (debugExtension) {
    setBadge('ready', 'WebGL active');
  } else {
    setBadge('warning', 'WebGL active · GPU unknown');
  }
}

function initScene() {
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
  } catch (error) {
    showWebGLError(`Could not create a WebGL renderer: ${error?.message || error}`);
    return false;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(Math.max(1, viewport.clientWidth), Math.max(1, viewport.clientHeight), false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = false;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  scene = new THREE.Scene();
  organRegistry = new OrganSceneRegistry(scene);
  organs = organRegistry.organs;
  scene.background = new THREE.Color(0x263343);

  camera = new THREE.PerspectiveCamera(34, 1, 0.05, 10000);
  camera.up.set(0, 1, 0); // glTF Y-up; +Y is patient Superior.
  camera.position.set(0, 0, 420);

  resetOrbitControls(new THREE.Vector3());

  const hemisphere = new THREE.HemisphereLight(0xd8e8fb, 0x283443, 1.55);
  scene.add(hemisphere);
  const ambient = new THREE.AmbientLight(0xffffff, 0.36);
  scene.add(ambient);

  const key = new THREE.DirectionalLight(0xfff3e8, 2.35);
  key.position.set(-260, 360, 430);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  key.shadow.camera.near = 0.1;
  key.shadow.camera.far = 2200;
  key.shadow.bias = -0.00015;
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xc6dcff, 0.85);
  fill.position.set(320, 120, -300);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffdac6, 0.78);
  rim.position.set(100, -260, 280);
  scene.add(rim);

  axesHelper = new THREE.AxesHelper(80);
  axesHelper.visible = false;
  scene.add(axesHelper);
  gridHelper = new THREE.GridHelper(300, 30, 0x70879d, 0x44586a);
  gridHelper.visible = false;
  gridHelper.position.y = 0;
  scene.add(gridHelper);

  loader = new GLTFLoader();
  reportHardware(renderer);
  resize();
  return true;
}

function resetOrbitControls(target) {
  if (controls) controls.dispose();
  // OrbitControls caches camera.up when it is constructed. Recreating it when
  // switching superior/inferior views keeps subsequent mouse rotation correct.
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.minDistance = 0.02;
  controls.maxDistance = 1000000;
  controls.minZoom = 0.01;
  controls.maxZoom = 1000;
  controls.addEventListener('start', () => { userMovedCamera = true; });
  controls.addEventListener('change', requestRender);
  controls.update();
}

function updateProjection(width, height) {
  if (!camera) return;
  const aspect = Math.max(1, width) / Math.max(1, height);
  if (camera.isOrthographicCamera) {
    camera.left = -orthographicHalfHeight * aspect;
    camera.right = orthographicHalfHeight * aspect;
    camera.top = orthographicHalfHeight;
    camera.bottom = -orthographicHalfHeight;
  } else {
    camera.aspect = aspect;
  }
  camera.updateProjectionMatrix();
}

function setProjection(mode) {
  if (!camera || !controls) return;
  const orthographic = mode === 'orthographic';
  if (orthographic === Boolean(camera.isOrthographicCamera)) return;
  const target = controls.target.clone();
  const oldCamera = camera;
  const direction = oldCamera.position.clone().sub(target).normalize();
  const aspect = Math.max(1, viewport.clientWidth) / Math.max(1, viewport.clientHeight);
  const fov = 34;
  const halfAngle = THREE.MathUtils.degToRad(fov / 2);
  if (orthographic) {
    orthographicHalfHeight = Math.max(0.01, oldCamera.position.distanceTo(target) * Math.tan(halfAngle) / oldCamera.zoom);
    camera = new THREE.OrthographicCamera(-orthographicHalfHeight * aspect, orthographicHalfHeight * aspect,
                                           orthographicHalfHeight, -orthographicHalfHeight, 0.01, 10000000);
    camera.position.copy(oldCamera.position);
  } else {
    const distance = Math.max(0.1, orthographicHalfHeight / oldCamera.zoom / Math.tan(halfAngle));
    camera = new THREE.PerspectiveCamera(fov, aspect, Math.max(0.01, distance / 10000), Math.max(10000, distance * 30));
    camera.position.copy(target).addScaledVector(direction, distance);
  }
  camera.up.copy(oldCamera.up);
  camera.lookAt(target);
  updateProjection(viewport.clientWidth, viewport.clientHeight);
  resetOrbitControls(target);
  userMovedCamera = true;
  statusLine.textContent = orthographic
    ? 'Orthographic view · no perspective scaling · display only, not a validated measurement'
    : 'Perspective view · camera moves; organ coordinates remain unchanged';
  renderOnce();
}

function navigationAction(action) {
  if (!controls) return;
  userMovedCamera = true;
  const angle = THREE.MathUtils.degToRad(15);
  const actions = {
    'rotate-left': () => controls.rotateLeft(angle),
    'rotate-right': () => controls.rotateLeft(-angle),
    'rotate-up': () => controls.rotateUp(angle),
    'rotate-down': () => controls.rotateUp(-angle),
    'pan-left': () => controls.pan(-60, 0),
    'pan-right': () => controls.pan(60, 0),
    'pan-up': () => controls.pan(0, 60),
    'pan-down': () => controls.pan(0, -60),
    'zoom-in': () => controls.dollyIn(0.8),
    'zoom-out': () => controls.dollyOut(0.8),
  };
  actions[action]?.();
  requestRender();
}

function resize() {
  if (!renderer || !camera) return;
  const width = Math.max(1, viewport.clientWidth);
  const height = Math.max(1, viewport.clientHeight);
  renderer.setSize(width, height, false);
  updateProjection(width, height);
  renderOnce();
}

function updateOrientationMarker() {
  if (!camera) return;
  const inverse = camera.quaternion.clone().invert();
  const axisVectors = {
    left: new THREE.Vector3(1, 0, 0),
    right: new THREE.Vector3(-1, 0, 0),
    superior: new THREE.Vector3(0, 1, 0),
    inferior: new THREE.Vector3(0, -1, 0),
    anterior: new THREE.Vector3(0, 0, 1),
    posterior: new THREE.Vector3(0, 0, -1),
  };
  for (const marker of document.querySelectorAll('[data-axis]')) {
    const direction = axisVectors[marker.dataset.axis]?.clone();
    if (!direction) continue;
    direction.applyQuaternion(inverse).normalize();
    let screenX = direction.x;
    let screenY = -direction.y;
    if (Math.hypot(screenX, screenY) < 0.25) {
      screenY = direction.z >= 0 ? -0.42 : 0.42;
    }
    marker.style.left = `${27 + screenX * 21}px`;
    marker.style.right = 'auto';
    marker.style.top = `${27 + screenY * 21}px`;
    marker.style.bottom = 'auto';
    marker.style.transform = 'translate(-50%, -50%)';
    marker.style.opacity = String(0.56 + 0.44 * ((direction.z + 1) * 0.5));
  }
}

function renderOnce() {
  if (renderer && scene && camera) {
    renderer.render(scene, camera);
    updateOrientationMarker();
  }
}

function requestRender() {
  if (!renderer || !scene || !camera || renderFrameRequest) return;
  renderFrameRequest = requestAnimationFrame(animate);
}

function animate() {
  renderFrameRequest = 0;
  if (!renderer || !scene || !camera) return;
  // OrbitControls.update() reports whether damping still has motion to settle.
  // Render only for a user interaction or scene change instead of burning CPU
  // continuously on a static anatomy view.
  const moving = controls?.update() || false;
  renderer.render(scene, camera);
  updateOrientationMarker();
  if (moving) requestRender();
}

function removeOrganInternal(organId) {
  if (ghostOriginalOpacity.size) restoreGhostOpacity();
  const id = String(organId);
  organLoads.invalidate(id);
  overlayLoads.invalidate(id);
  if (!organRegistry?.remove(id)) return false;
  selectedOrganId = organRegistry.selectedId;
  renderOrganList();
  renderOnce();
  return true;
}

let selectedOrganId = null;

function loadOrgan(organId, name, meshPath, color, opacity, visible, metadataJson) {
  if (ghostOriginalOpacity.size) restoreGhostOpacity();
  if (!renderer || !loader) {
    showWebGLError('The WebGL renderer is not available; GLB assets cannot be displayed.');
    return;
  }
  const id = String(organId);
  overlayLoads.invalidate(id);
  statusLine.textContent = `Loading ${name || id} GLB…`;
  let metadata = {};
  try { metadata = JSON.parse(metadataJson || '{}'); } catch (_) { metadata = {}; }
  const token = organLoads.begin(id, { color, opacity, visible });
  const failed = (error) => {
    if (!organLoads.take(id, token)) return;
    const message = error?.message || String(error || 'unknown GLB parse error');
    statusLine.textContent = `Could not load ${name || id}: ${message}`;
    const record = organs.get(id);
    if (record) { delete record.pendingProfile; delete record.pendingComparison; delete record.pendingSigma; delete record.pendingBackend; renderOrganList(); }
    if (bridge) bridge.reportViewerError(`${id}: ${message}`);
    showToast(`GLB load failed for ${name || id}`);
  };
  try {
    if (!/^\/__mesh\/[A-Za-z0-9_-]+\.glb$/.test(String(meshPath))) {
      throw new Error('Invalid local mesh path');
    }
    fetch(meshPath, { cache: 'no-store', credentials: 'same-origin' })
      .then((response) => {
        if (!response.ok) throw new Error(`Local mesh transfer failed (HTTP ${response.status})`);
        return response.arrayBuffer();
      })
      .then((arrayBuffer) => loader.parse(
    arrayBuffer,
    '',
    (gltf) => {
      const root = gltf.scene || gltf.scenes?.[0];
      const pending = organLoads.take(id, token);
      if (!pending) {
        // The asset was superseded or removed before parsing completed.
        if (root) disposeThreeObject(root);
        return;
      }
      if (!root) {
        const message = `GLB has no scene: ${name || id}`;
        if (bridge) bridge.reportViewerError(message);
        showToast(message);
        return;
      }
      let record;
      const replacing = organs.has(id);
      try {
        record = organRegistry.add({
          id,
          name: String(name || id),
          root,
          color: String(pending.color || '#d47a61'),
          opacity: pending.opacity,
          visible: pending.visible,
          metadata,
        });
      } catch (error) {
        disposeThreeObject(root);
        const message = error?.message || String(error || 'invalid GLB scene');
        if (bridge) bridge.reportViewerError(`${id}: ${message}`);
        showToast(`GLB scene rejected for ${name || id}`);
        return;
      }
      selectedOrganId = organRegistry.selectedId;
      renderOrganList();
      if (!replacing && !userMovedCamera) fitAll();
      else renderOnce();
      statusLine.textContent = `${organs.size} organ surface${organs.size === 1 ? '' : 's'} active · ${record.metadata.mesh_face_count || '—'} faces (${record.metadata.cache_hit ? 'cache' : 'new GLB'})`;
      applyCutawayClipping();
      if (bridge) bridge.reportMeshLoaded(id, Number(record.metadata.mesh_face_count || 0), Number(record.metadata.mesh_vertex_count || 0));
    },
    failed,
    ))
      .catch(failed);
  } catch (error) {
    failed(error);
  }
}

// Load the original mask surface as a separate translucent cyan surface. Both GLBs
// share the exact same patient-space basis; no recentering or scaling is used.
function setReferenceOverlay(organId, meshPath, enabled) {
  const id = String(organId);
  const record = organs.get(id);
  overlayLoads.invalidate(id);
  if (!record) return;
  if (record.referenceOverlay) {
    record.root.remove(record.referenceOverlay);
    disposeThreeObject(record.referenceOverlay);
    delete record.referenceOverlay;
  }
  if (!enabled) {
    delete record.pendingOverlay;
    renderOrganList(); renderOnce();
    return;
  }
  if (record.metadata.comparison_mode === 'reference' || !loader || !/^\/__mesh\/[A-Za-z0-9_-]+\.glb$/.test(String(meshPath))) {
    delete record.pendingOverlay; renderOrganList();
    showToast('Reference overlay is unavailable'); return;
  }
  const token = overlayLoads.begin(id, {});
  const fail = (error) => {
    if (!overlayLoads.take(id, token) || organs.get(id) !== record) return;
    delete record.pendingOverlay;
    renderOrganList();
    statusLine.textContent = `Could not load original overlay: ${error?.message || error}`;
    showToast('Original surface overlay could not be loaded');
  };
  fetch(meshPath, {cache:'no-store', credentials:'same-origin'})
    .then(response => {
      if (!response.ok) throw new Error(`Local transfer failed (HTTP ${response.status})`);
      return response.arrayBuffer();
    })
    .then(buffer => loader.parse(buffer, '', gltf => {
      const root = gltf.scene || gltf.scenes?.[0];
      if (!overlayLoads.take(id, token) || organs.get(id) !== record) {
        if (root) disposeThreeObject(root);
        return;
      }
      if (!root) { delete record.pendingOverlay; renderOrganList(); showToast('Reference GLB has no scene'); return; }
      let meshes = 0;
      root.traverse(node => {
        if (!node.isMesh) return;
        meshes++;
        disposeMaterial(node.material);
        node.material = new THREE.MeshBasicMaterial({color:0x56e6ff, wireframe:false,
          transparent:true, opacity:0.18, depthTest:false, depthWrite:false});
        node.userData.medviewReferenceOverlay = true;
        node.raycast = () => {}; // Surface picking remains on the refined mesh.
        node.renderOrder = 10;
      });
      if (!meshes) { disposeThreeObject(root); delete record.pendingOverlay; renderOrganList(); showToast('Reference GLB has no mesh'); return; }
      record.referenceOverlay = root;
      record.root.add(root);
      applyCutawayClipping();
      delete record.pendingOverlay;
      renderOrganList(); renderOnce();
      statusLine.textContent = 'Cyan x-ray surface: original mask, shown through the refined surface';
    }, fail))
    .catch(fail);
}

function organCategory(record) {
  const text = `${record.name || ''} ${record.metadata?.input?.structure || ''}`
    .toLowerCase().replaceAll('_', ' ').replaceAll('-', ' ');
  const has = (terms) => terms.some((term) => text.includes(term));
  if (has(['vertebr', 'spine', 'spinal', 'sacrum', 'sacral', 'coccyx', 'atlas', 'axis'])) return 'Spine';
  if (has(['skull', 'cranium', 'bone', 'rib', 'sternum', 'clavicle', 'scapula', 'humerus', 'radius', 'ulna', 'femur', 'tibia', 'fibula', 'patella', 'pelvis', 'mandible'])) return 'Bone';
  if (has(['arter', 'vein', 'aorta', 'vascular', 'vessel'])) return 'Vessels';
  if (has(['muscle', 'tendon', 'ligament'])) return 'Muscle & connective tissue';
  return 'Soft tissue';
}

function renderOrganList() {
  const drawer = document.getElementById('scene-controls');
  const savedScrollTop = drawer?.scrollTop || 0;
  organList.querySelectorAll('.organ-card').forEach((card) => card.remove());
  emptyState.hidden = organs.size > 0;
  organCount.textContent = String(organs.size);
  const searchText = String(document.getElementById('organ-search')?.value || '').trim().toLowerCase();
  const categoryFilter = document.getElementById('organ-category-filter');
  const previousCategory = categoryFilter?.value || 'all';
  if (categoryFilter) {
    const categories = [...new Set([...organs.values()].map(organCategory))].sort();
    categoryFilter.replaceChildren(new Option('All categories', 'all'));
    for (const category of categories) {
      const count = [...organs.values()].filter((record) => organCategory(record) === category).length;
      categoryFilter.add(new Option(`${category} (${count})`, category));
    }
    categoryFilter.value = categories.includes(previousCategory) ? previousCategory : 'all';
  }
  const activeCategory = categoryFilter?.value || 'all';
  let rendered = 0;
  for (const record of organs.values()) {
    const category = organCategory(record);
    if (activeCategory !== 'all' && category !== activeCategory) continue;
    if (searchText && !String(record.name || '').toLowerCase().includes(searchText)) continue;
    rendered += 1;
    const card = document.createElement('div');
    card.className = `organ-card${selectedOrganId === record.id ? ' selected' : ''}`;
    card.dataset.organId = record.id;

    const top = document.createElement('div');
    top.className = 'organ-top';
    const visible = document.createElement('input');
    visible.type = 'checkbox';
    visible.className = 'organ-visible';
    visible.checked = record.visible;
    visible.title = 'Show or hide this surface';
    visible.addEventListener('change', () => setVisibility(record.id, visible.checked, true));

    const title = document.createElement('button');
    title.className = 'organ-name';
    title.type = 'button';
    title.textContent = record.name;
    title.title = `Select ${record.name}`;
    title.addEventListener('click', () => selectOrgan(record.id, true));
    const categoryBadge = document.createElement('span');
    categoryBadge.className = 'category-badge';
    categoryBadge.textContent = category;
    categoryBadge.title = `Auto-classified category: ${category}`;

    const actions = document.createElement('div');
    actions.className = 'organ-actions';
    const remove = document.createElement('button');
    remove.className = 'icon-button';
    remove.type = 'button';
    remove.textContent = '×';
    remove.title = 'Remove from this 3D scene';
    remove.addEventListener('click', () => {
      if (bridge) bridge.reportRemoveRequested(record.id);
      removeOrganInternal(record.id);
    });
    actions.append(remove);
    top.append(visible, title, categoryBadge, actions);

    const details = document.createElement('div');
    details.className = 'organ-details';
    const color = document.createElement('input');
    color.type = 'color';
    color.className = 'organ-color';
    color.value = record.color;
    color.title = 'Surface color';
    color.addEventListener('input', () => setStyle(record.id, color.value, record.opacity, true));
    const opacityRow = document.createElement('label');
    opacityRow.className = 'opacity-control';
    const opacityText = document.createElement('span');
    opacityText.textContent = 'Opacity';
    const opacity = document.createElement('input');
    opacity.type = 'range';
    opacity.min = '0.05';
    opacity.max = '1';
    opacity.step = '0.01';
    opacity.value = String(record.opacity);
    opacity.addEventListener('input', () => setStyle(record.id, record.color, Number(opacity.value), true));
    opacityRow.append(opacityText, opacity);
    const exportButton = document.createElement('button');
    exportButton.type = 'button'; exportButton.className = 'export-glb';
    exportButton.textContent = 'Export colored GLB';
    exportButton.title = 'Export this displayed surface and color';
    exportButton.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend || record.pendingSmoothing !== undefined);
    exportButton.addEventListener('click', () => {
      if (bridge) bridge.reportExportRequested(record.id, record.metadata.comparison_mode === 'reference' ? 'reference' : 'refined');
    });
    details.append(color, opacityRow, exportButton);

    const metadata = document.createElement('div');
    metadata.className = 'organ-meta';
    const faces = Number(record.metadata.mesh_face_count || 0);
    const voxels = Number(record.metadata.source_voxel_count || 0);
    metadata.textContent = `${voxels.toLocaleString()} source voxels · ${faces.toLocaleString()} triangles`;
    card.append(top, details, metadata);
    const movement = Number(record.metadata.smoothing_displacement_p95_mm);
    if (record.metadata.smoothing_displacement_p95_mm != null && Number.isFinite(movement)) {
      const delta = document.createElement('div');
      delta.className = 'organ-meta';
      delta.textContent = `95% of display vertices ≤ ${movement.toFixed(2)} mm from nearest original vertex (approx.)`;
      card.append(delta);
    }

    const currentProfile = String(record.metadata.pipeline_profile || 'legacy');
    const profileRow = document.createElement('label');
    profileRow.className = 'smooth-control';
    const profileText = document.createElement('span');
    profileText.textContent = 'Reconstruction';
    const profileSelect = document.createElement('select');
    profileSelect.className = 'profile-select';
    profileSelect.setAttribute('aria-label', `Reconstruction profile for ${record.name}`);
    for (const [value, label] of [['legacy','Current smoothing'], ['preview','SDF preview'],
      ['high_quality','SDF high quality'], ['ultra_quality','SDF ultra quality']]) {
      const option = document.createElement('option'); option.value = value; option.textContent = label;
      profileSelect.append(option);
    }
    profileSelect.value = record.pendingProfile || currentProfile;
    profileSelect.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend);
    profileSelect.addEventListener('change', () => {
      if (!bridge) { showToast('Viewer connection is not ready'); return; }
      record.pendingProfile = profileSelect.value;
      statusLine.textContent = `Reconstructing ${record.name}; the previous surface remains visible…`;
      bridge.reportProfileRequested(record.id, profileSelect.value);
      renderOrganList();
    });
    profileRow.append(profileText, profileSelect); card.append(profileRow);
    if (currentProfile !== 'legacy') {
      const qa = record.metadata.sdf_qa || {};
      const backendRow = document.createElement('label'); backendRow.className = 'smooth-control';
      const backendLabel = document.createElement('span'); backendLabel.textContent = 'SDF compute';
      const backend = document.createElement('select'); backend.className = 'compute-backend-select';
      for (const [value, text] of [['cpu','CPU · bounded preview'],['cuda','NVIDIA CUDA · native grid + full component count']]) {
        const option=document.createElement('option'); option.value=value; option.textContent=text; backend.append(option);
      }
      backend.value = record.pendingBackend || record.metadata.compute_backend || 'cpu';
      backend.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend);
      backend.setAttribute('aria-label', `SDF compute backend for ${record.name}`);
      backend.addEventListener('change', () => {
        if (!bridge) return;
        record.pendingBackend = backend.value;
        statusLine.textContent = `Checking ${backend.value.toUpperCase()} compute and rebuilding ${record.name}…`;
        bridge.reportComputeBackendRequested(record.id, backend.value);
        renderOrganList();
      });
      const backendNote = document.createElement('div'); backendNote.className='smooth-note';
      backendNote.textContent = 'CUDA requires NVIDIA, a compatible driver and optional CuPy. If unavailable or memory is insufficient, the current surface stays; no silent CPU fallback.';
      backendRow.append(backendLabel, backend, backendNote); card.append(backendRow);
      const sigmaRow = document.createElement('label'); sigmaRow.className = 'smooth-control';
      const sigmaHeading = document.createElement('div'); sigmaHeading.className = 'smooth-heading';
      const sigmaText = document.createElement('span'); sigmaText.textContent = 'SDF smoothing';
      const sigmaValue = document.createElement('strong');
      const sigma = document.createElement('input'); sigma.className = 'sdf-sigma-slider';
      sigma.type = 'range'; sigma.min = '0'; sigma.max = '3'; sigma.step = '0.1';
      sigma.value = String(record.pendingSigma ?? qa.sigma_mm ?? 0);
      sigmaValue.textContent = `${Number(sigma.value).toFixed(1)} mm`;
      sigma.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend);
      sigma.setAttribute('aria-label', `SDF smoothing in millimetres for ${record.name}`);
      let sigmaInputTimer = null;
      const requestSigma = () => {
        const value = Number(sigma.value);
        if (!sigma.isConnected || !bridge || Math.abs(value - Number(qa.sigma_mm)) < 0.001
            || Math.abs(value - Number(record.pendingSigma)) < 0.001) return;
        record.pendingSigma = value;
        statusLine.textContent = `Rebuilding ${record.name} with SDF σ ${value.toFixed(1)} mm…`;
        bridge.reportSdfSigmaRequested(record.id, value);
        renderOrganList();
      };
      sigma.addEventListener('input', () => {
        sigmaValue.textContent = `${Number(sigma.value).toFixed(1)} mm`;
        clearTimeout(sigmaInputTimer);
        sigmaInputTimer = setTimeout(requestSigma, 600);
      });
      sigma.addEventListener('change', () => {
        clearTimeout(sigmaInputTimer);
        requestSigma();
      });
      sigmaHeading.append(sigmaText, sigmaValue); sigmaRow.append(sigmaHeading, sigma);
      const sigmaNote = document.createElement('div'); sigmaNote.className = 'smooth-note';
      sigmaNote.textContent = 'Above 0.8 mm is stronger than the conservative starting range and may erase or merge detail.';
      sigmaRow.append(sigmaNote); card.append(sigmaRow);
      const info = document.createElement('div'); info.className = 'organ-meta sdf-qa';
      const spacing = Array.isArray(qa.target_spacing_xyz_mm) ? qa.target_spacing_xyz_mm.map(x => Number(x).toFixed(2)).join(' × ') : '—';
      const duration = Number.isFinite(Number(qa.duration_seconds)) ? Number(qa.duration_seconds).toFixed(1) : '—';
      const dice = Number.isFinite(Number(qa.voxel_center_dice)) ? Number(qa.voxel_center_dice).toFixed(3) : '—';
      const p95 = Number.isFinite(Number(qa.symmetric_nearest_vertex_p95_mm)) ? Number(qa.symmetric_nearest_vertex_p95_mm).toFixed(2) : '—';
      const volumeChange = qa.refined_vs_source_volume_change_percent == null ? 'unavailable' : `${Number(qa.refined_vs_source_volume_change_percent).toFixed(1)}%`;
      const components = qa.component_qa_available ? `${qa.source_components_6_connected} → ${qa.reconstructed_components_6_connected} (${qa.component_qa_backend})` : 'not checked';
      info.textContent = `${String(qa.compute_backend || 'cpu').toUpperCase()}${qa.cuda_device_name ? ` · ${qa.cuda_device_name}` : ''} · components ${components} · SDF σ ${Number(qa.sigma_mm).toFixed(2)} mm · mesh ${Number(qa.mesh_smoothing_iterations || 0)} passes · target ${spacing} mm · ${duration} s · field Dice ${dice} · approx. vertex p95 ${p95} mm · mesh volume vs mask ${volumeChange} · QA: experimental`;
      card.append(info);
      const compare = document.createElement('label'); compare.className = 'smooth-control';
      const label = document.createElement('span'); label.textContent = 'Compare surface';
      const select = document.createElement('select'); select.className = 'comparison-select';
      for (const [value, text] of [['refined','SDF refined'],['reference','Original mask surface']]) {
        const option = document.createElement('option'); option.value = value; option.textContent = text; select.append(option);
      }
      select.value = record.pendingComparison || record.metadata.comparison_mode || 'refined';
      select.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend);
      select.setAttribute('aria-label', `Reference comparison for ${record.name}`);
      select.addEventListener('change', () => {
        if (!bridge) return;
        record.pendingComparison = select.value;
        bridge.reportComparisonRequested(record.id, select.value);
        renderOrganList();
      });
      compare.append(label, select); card.append(compare);
      const overlayRow = document.createElement('label'); overlayRow.className = 'reference-overlay-row';
      const overlay = document.createElement('input'); overlay.type = 'checkbox'; overlay.className = 'reference-overlay';
      overlay.checked = Boolean(record.referenceOverlay || record.pendingOverlay);
      overlay.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend || record.pendingOverlay || (record.metadata.comparison_mode || 'refined') !== 'refined');
      overlay.setAttribute('aria-label', `Overlay original surface for ${record.name}`);
      const overlayLabel = document.createElement('span'); overlayLabel.textContent = 'Overlay original (cyan x-ray surface)';
      overlay.addEventListener('change', () => {
        if (!bridge) return;
        record.pendingOverlay = Boolean(overlay.checked);
        bridge.reportOverlayRequested(record.id, Boolean(overlay.checked));
        renderOrganList();
      });
      overlayRow.append(overlay, overlayLabel); card.append(overlayRow);
    }

    if (currentProfile === 'legacy') {
    // Regenerate this organ from its original mask, not from its previous mesh.
    const smoothRow = document.createElement('label');
    smoothRow.className = 'smooth-control';
    const smoothLabel = document.createElement('span');
    const smoothValue = document.createElement('strong');
    const smoothSlider = document.createElement('input');
    const currentPasses = Number(record.metadata.options?.smoothing_iterations ?? 22);
    const shownPasses = Number(record.pendingSmoothing ?? currentPasses);
    smoothLabel.textContent = 'Surface smoothing';
    smoothValue.textContent = `${shownPasses} / 30`;
    smoothSlider.type = 'range';
    smoothSlider.min = '0';
    smoothSlider.max = '30';
    smoothSlider.step = '1';
    smoothSlider.value = String(shownPasses);
    smoothSlider.className = 'smooth-slider';
    smoothSlider.setAttribute('aria-label', `Surface smoothing for ${record.name}`);
    smoothSlider.title = 'Release to rebuild. Higher smoothing can move or remove anatomical detail.';
    let smoothingInputTimer = null;
    const requestSmoothing = () => {
      const passes = Number(smoothSlider.value);
      if (!smoothSlider.isConnected) return;
      if (!bridge) { showToast('Viewer connection is not ready'); return; }
      if (passes === Number(record.pendingSmoothing ?? currentPasses)) return;
      record.pendingSmoothing = passes;
      statusLine.textContent = `Rebuilding ${record.name} surface (smoothing ${passes}/30)…`;
      bridge.reportSmoothingRequested(record.id, passes);
    };
    smoothSlider.addEventListener('input', () => {
      smoothValue.textContent = `${smoothSlider.value} / 30`;
      clearTimeout(smoothingInputTimer);
      smoothingInputTimer = setTimeout(requestSmoothing, 600);
    });
    smoothSlider.addEventListener('change', () => {
      clearTimeout(smoothingInputTimer);
      requestSmoothing();
    });
    const smoothHeading = document.createElement('div');
    smoothHeading.className = 'smooth-heading';
    smoothHeading.append(smoothLabel, smoothValue);
    smoothRow.append(smoothHeading, smoothSlider);
    const caution = document.createElement('div');
    caution.className = 'smooth-note';
    caution.textContent = record.metadata.options?.detail_protection ? 'Display only. Detail guard limits smoothing and rejects some topology or volume changes; it cannot guarantee boundary preservation. Compare with original slices.' : 'Display only. Gaussian-field plus Taubin surface smoothing is applied without the automatic detail guard; it can change boundaries, small components, or topology. Original segmentation data is unchanged; inspect QA warnings and compare with source slices.';
    smoothRow.append(caution);
    smoothSlider.disabled = Boolean(record.pendingProfile || record.pendingComparison || record.pendingSigma !== undefined || record.pendingBackend);
    card.append(smoothRow);
    }
    const warnings = Array.isArray(record.metadata.warnings) ? record.metadata.warnings : [];
    if (warnings.length) {
      const warning = document.createElement('div');
      warning.className = 'organ-warning';
      warning.setAttribute('role', 'status');
      warning.textContent = warnings.map((item) => String(item)).join(' ');
      card.append(warning);
    }
    organList.append(card);
  }
  const filterEmpty = document.getElementById('organ-filter-empty');
  if (filterEmpty) filterEmpty.hidden = organs.size === 0 || rendered > 0;
  if (drawer) drawer.scrollTop = savedScrollTop;
}

function selectOrgan(organId, notifyPython = false) {
  const record = organs.get(String(organId));
  if (!record) return;
  organRegistry?.select(record.id);
  selectedOrganId = record.id;
  renderOrganList();
  statusLine.textContent = `Selected ${record.name}`;
  if (notifyPython && bridge) bridge.reportOrganSelected(record.id);
}

function syncOrganCard(record) {
  for (const card of organList.querySelectorAll('.organ-card')) {
    if (card.dataset.organId !== record.id) continue;
    const visible = card.querySelector('.organ-visible');
    const color = card.querySelector('.organ-color');
    const opacity = card.querySelector('.opacity-control input');
    if (visible) visible.checked = record.visible;
    if (color) color.value = record.color;
    if (opacity) opacity.value = String(record.opacity);
    break;
  }
}

function setCategoryVisibility(visible) {
  if (ghostOriginalOpacity.size) restoreGhostOpacity();
  const selected = document.getElementById('organ-category-filter')?.value || 'all';
  for (const record of organs.values()) {
    if (selected !== 'all' && organCategory(record) !== selected) continue;
    record.visible = Boolean(visible);
    organLoads.setVisibility(record.id, record.visible);
    organRegistry?.setVisibility(record.id, record.visible);
    if (bridge) bridge.reportVisibilityChanged(record.id, record.visible);
  }
  renderOrganList(); renderOnce();
  statusLine.textContent = `${visible ? 'Showing' : 'Hiding'} ${selected === 'all' ? 'all organs' : selected + ' organs'}`;
}

function applyCategoryColor() {
  if (ghostOriginalOpacity.size) restoreGhostOpacity();
  const selected = document.getElementById('organ-category-filter')?.value || 'all';
  if (selected === 'all') { showToast('Choose one category before applying a common color.'); return; }
  const color = document.getElementById('category-color')?.value || '#72a9d5';
  let changed = 0;
  for (const record of organs.values()) {
    if (organCategory(record) !== selected) continue;
    record.color = color;
    organLoads.setStyle(record.id, color, record.opacity);
    organRegistry?.setStyle(record.id, color, record.opacity);
    if (bridge) bridge.reportStyleChanged(record.id, color, record.opacity);
    changed += 1;
  }
  renderOrganList(); renderOnce();
  statusLine.textContent = `Applied common color to ${changed} ${selected} structure(s); individual colors can still be changed separately.`;
}

function setVisibility(organId, visible, notifyPython = false) {
  if (ghostOriginalOpacity.size) restoreGhostOpacity();
  organLoads.setVisibility(organId, visible);
  const record = organs.get(String(organId));
  if (!record || !organRegistry?.setVisibility(record.id, visible)) return;
  syncOrganCard(record);
  renderOnce();
  if (notifyPython && bridge) bridge.reportVisibilityChanged(record.id, record.visible);
}

function restoreGhostOpacity() {
  for (const [id, opacity] of ghostOriginalOpacity) {
    const record = organs.get(id);
    if (record) { organRegistry?.setStyle(id, record.color, opacity); syncOrganCard(record); }
  }
  ghostOriginalOpacity.clear();
  ghostFocusId = null;
  const button = document.getElementById('scene-ghost-others');
  const note = document.getElementById('scene-ghost-note');
  if (button) button.textContent = 'Ghost others';
  if (note) note.hidden = true;
}

function showAllStructures() {
  restoreGhostOpacity();
  for (const record of organs.values()) {
    record.visible = true;
    organRegistry?.setVisibility(record.id, true);
    if (bridge) bridge.reportVisibilityChanged(record.id, true);
  }
  renderOrganList();
  fitAll();
  statusLine.textContent = `Showing all ${organs.size} loaded organ surfaces`;
}

function ghostOtherStructures() {
  if (ghostOriginalOpacity.size) {
    restoreGhostOpacity();
    renderOrganList(); renderOnce();
    statusLine.textContent = 'Restored original organ opacities';
    return;
  }
  const focus = organs.get(String(selectedOrganId));
  if (!focus) { showToast('Select an organ first, then choose Ghost others.'); return; }
  for (const record of organs.values()) {
    record.visible = true;
    organRegistry?.setVisibility(record.id, true);
    if (bridge) bridge.reportVisibilityChanged(record.id, true);
    ghostOriginalOpacity.set(record.id, record.opacity);
    if (record.id !== focus.id) organRegistry?.setStyle(record.id, record.color, 0.14);
  }
  ghostFocusId = focus.id;
  const button = document.getElementById('scene-ghost-others');
  const note = document.getElementById('scene-ghost-note');
  if (button) button.textContent = 'Restore opacities';
  if (note) { note.hidden = false; note.textContent = `Focused: ${focus.name}. Other organs remain visible at 14% opacity; click Restore opacities to revert.`; }
  focusOrgan(focus.id, false);
  renderOrganList(); renderOnce();
  statusLine.textContent = `Focused ${focus.name}; other organs shown transparently`;
}

function setStyle(organId, color, opacity, notifyPython = false) {
  if (ghostOriginalOpacity.size) restoreGhostOpacity();
  organLoads.setStyle(organId, color, opacity);
  const record = organs.get(String(organId));
  if (!record || !organRegistry?.setStyle(record.id, color, opacity)) return;
  syncOrganCard(record);
  renderOnce();
  if (notifyPython && bridge) bridge.reportStyleChanged(record.id, record.color, record.opacity);
}

function removeOrgan(organId) {
  removeOrganInternal(organId);
  statusLine.textContent = `${organs.size} organ surface${organs.size === 1 ? '' : 's'} active`;
}

function allVisibleBounds() {
  return organRegistry?.getBounds() || null;
}

function fitBounds(bounds, viewName = 'anterior') {
  if (!bounds || bounds.isEmpty() || !camera || !controls) return;
  const view = ANATOMICAL_VIEWS[String(viewName).toLowerCase()];
  if (!view) return;
  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3());
  const aspect = Math.max(1, viewport.clientWidth) / Math.max(1, viewport.clientHeight);
  const fit = enclosingView(size.toArray(), aspect, 34);
  camera.up.fromArray(view.up);
  camera.position.copy(center).addScaledVector(new THREE.Vector3(...view.direction), fit.distance);
  camera.near = Math.max(0.01, fit.distance / 10000);
  camera.far = Math.max(10000, fit.distance * 30);
  if (camera.isOrthographicCamera) {
    orthographicHalfHeight = fit.orthographicHalfHeight;
    camera.zoom = 1;
  }
  updateProjection(viewport.clientWidth, viewport.clientHeight);
  camera.lookAt(center);
  resetOrbitControls(center);
  axesHelper.position.copy(center);
  gridHelper.position.set(center.x, center.y - size.y * 0.55, center.z);
  lastCameraPreset = String(viewName).toLowerCase();
  statusLine.textContent = `${view.label} view · LPS patient-space preview; verify CT alignment`;
  renderOnce();
}

function fitAll() {
  const bounds = allVisibleBounds();
  if (!bounds) {
    showToast('No visible surfaces to fit.');
    return;
  }
  fitBounds(bounds, 'anterior');
  userMovedCamera = false;
}

function focusOrgan(organId, notifyPython = false) {
  const record = organs.get(String(organId));
  if (!record) return;
  if (!record.visible) setVisibility(record.id, true, false);
  fitBounds(organRegistry?.getBounds(record.id) || null, lastCameraPreset);
  organRegistry?.select(record.id);
  selectedOrganId = record.id;
  renderOrganList();
  if (notifyPython && bridge) bridge.reportOrganSelected(record.id);
}

function cameraPreset(preset) {
  const bounds = allVisibleBounds();
  if (!bounds) return;
  fitBounds(bounds, String(preset).toLowerCase());
  userMovedCamera = true;
}

function updateControlsFromPython() {
  if (!bridge) return;
  bridge.setOrganVisibility.connect((organId, visible) => setVisibility(organId, visible, false));
  bridge.setOrganStyle.connect((organId, color, opacity) => setStyle(organId, color, opacity, false));
  bridge.selectOrgan.connect((organId) => selectOrgan(organId, false));
  bridge.removeOrgan.connect(removeOrgan);
  bridge.focusOrgan.connect((organId) => focusOrgan(organId, false));
  bridge.resetCamera.connect(fitAll);
  bridge.setCameraPreset.connect(cameraPreset);
  bridge.setAxesVisible.connect((visible) => { if (axesHelper) { axesHelper.visible = Boolean(visible); renderOnce(); } });
  bridge.setGridVisible.connect((visible) => { if (gridHelper) { gridHelper.visible = Boolean(visible); renderOnce(); } });
  bridge.setShadowsEnabled.connect((visible) => {
    if (!renderer) return;
    renderer.shadowMap.enabled = Boolean(visible);
    renderer.shadowMap.needsUpdate = true;
    renderOnce();
  });
  bridge.setAxialCutaway.connect((payload) => { try { setAxialCutaway(JSON.parse(payload)); } catch (_e) { setAxialCutaway(null); } });
  bridge.setOrganIntensityVolume.connect((payload) => { try { setOrganIntensityVolume(JSON.parse(payload)); } catch (e) { reportIntensityStatus({enabled:false,error:String(e)}); } });
  bridge.setOrganIntensityControls.connect((payload) => { try { setIntensityControls(JSON.parse(payload)); } catch (_e) {} });
  bridge.invalidateOrganLoad.connect((organId) => organLoads.invalidate(String(organId)));
  bridge.smoothingBuildFailed.connect((organId, message) => {
    const record = organs.get(String(organId));
    if (record) { delete record.pendingSmoothing; delete record.pendingProfile; delete record.pendingComparison; delete record.pendingSigma; delete record.pendingBackend; }
    renderOrganList();
    statusLine.textContent = `Surface update failed; previous surface retained: ${message}`;
    showToast('Surface update failed; previous surface retained', 5000);
  });
  bridge.setReferenceOverlay.connect(setReferenceOverlay);
  bridge.loadOrgan.connect(loadOrgan);
  window.__medviewViewerReady = true;
  if (!rendererFailure && window.__medviewClearStartupError) window.__medviewClearStartupError();
  bridge.reportPageReady();
  if (rendererStatus) bridge.reportRendererStatus(JSON.stringify(rendererStatus));
  else if (rendererFailure) bridge.reportRendererStatus(JSON.stringify({ webgl: false, error: rendererFailure }));
}

function onSurfacePick(event) {
  if (!renderer || !camera || !scene || !bridge) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const pointer = new THREE.Vector2(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -((event.clientY - rect.top) / rect.height) * 2 + 1,
  );
  const raycaster = new THREE.Raycaster();
  raycaster.setFromCamera(pointer, camera);
  const roots = [...organs.values()].filter((item) => item.visible).map((item) => item.root);
  const intersections = raycaster.intersectObjects(roots, true);
  if (!intersections.length) return;
  const intersection = intersections[0];
  const organId = intersection.object.userData.organId;
  const record = organs.get(String(organId));
  if (record) {
    selectOrgan(record.id, true);
    // Inverse of the fixed LPS -> glTF Y-up rotation: (x,y,z)=(X,-Z,Y).
    const point = intersection.point;
    bridge.reportPointSelected(point.x, -point.z, point.y);
    coordinateLine.textContent = `LPS ${point.x.toFixed(1)}, ${(-point.z).toFixed(1)}, ${point.y.toFixed(1)} mm`;
  }
}

document.getElementById('organ-search').addEventListener('input', renderOrganList);
document.getElementById('organ-category-filter').addEventListener('change', renderOrganList);
document.getElementById('apply-category-color').addEventListener('click', applyCategoryColor);
document.getElementById('show-category').addEventListener('click', () => setCategoryVisibility(true));
document.getElementById('hide-category').addEventListener('click', () => setCategoryVisibility(false));
document.getElementById('scene-show-all').addEventListener('click', showAllStructures);
document.getElementById('scene-focus-selected').addEventListener('click', () => {
  if (!selectedOrganId) { showToast('Select an organ first.'); return; }
  focusOrgan(selectedOrganId, true);
  statusLine.textContent = `Focused ${organs.get(selectedOrganId)?.name || 'selected organ'}`;
});
document.getElementById('scene-ghost-others').addEventListener('click', ghostOtherStructures);
for (const button of document.querySelectorAll('[data-camera]')) {
  button.addEventListener('click', () => cameraPreset(button.dataset.camera));
}
document.getElementById('camera-projection').addEventListener('change', (event) => setProjection(event.target.value));
for (const button of document.querySelectorAll('[data-navigation]')) {
  button.addEventListener('click', () => navigationAction(button.dataset.navigation));
}
document.getElementById('axes-toggle').addEventListener('change', (event) => {
  if (axesHelper) { axesHelper.visible = event.target.checked; renderOnce(); }
});
document.getElementById('grid-toggle').addEventListener('change', (event) => {
  if (gridHelper) { gridHelper.visible = event.target.checked; renderOnce(); }
});
document.getElementById('shadows-toggle').addEventListener('change', (event) => {
  if (!renderer) return;
  renderer.shadowMap.enabled = event.target.checked; renderer.shadowMap.needsUpdate = true; renderOnce();
});
// A camera drag is not a surface selection. Without this guard a rotation
// would inadvertently move the linked MPR crosshair on pointer release.
let pickGesture = null;
canvas.addEventListener('pointerdown', (event) => {
  pickGesture = event.button === 0 ? {id:event.pointerId, x:event.clientX, y:event.clientY, moved:false} : null;
});
canvas.addEventListener('pointermove', (event) => {
  if (!pickGesture || pickGesture.id !== event.pointerId) return;
  if (Math.hypot(event.clientX - pickGesture.x, event.clientY - pickGesture.y) > 5) pickGesture.moved = true;
});
canvas.addEventListener('pointercancel', () => { pickGesture = null; });
canvas.addEventListener('pointerup', (event) => {
  const click = pickGesture && pickGesture.id === event.pointerId && !pickGesture.moved
    && Math.hypot(event.clientX - pickGesture.x, event.clientY - pickGesture.y) <= 5;
  pickGesture = null;
  if (click) onSurfacePick(event);
});
canvas.addEventListener('webglcontextlost', (event) => {
  event.preventDefault();
  showWebGLError('The WebGL context was lost. No software renderer was substituted; close and reopen the experimental viewer after checking the graphics driver.');
});
canvas.addEventListener('webglcontextrestored', () => {
  setBadge('warning', 'WebGL restored · reload recommended');
  statusLine.textContent = 'The GPU context was restored; reopen this viewer to rebuild and validate scene resources.';
});
window.addEventListener('resize', resize);
window.addEventListener('beforeunload', () => {
  organRegistry?.clear();
  controls?.dispose();
  renderer?.dispose();
});
window.addEventListener('error', (event) => {
  statusLine.textContent = `Viewer script error: ${event.message || 'unknown error'}`;
  if (bridge) bridge.reportViewerError(statusLine.textContent);
});

const sceneAvailable = initScene();
if (typeof qt === 'undefined' || typeof QWebChannel === 'undefined') {
  showWebGLError('Qt WebChannel is unavailable. Open this viewer through the MedView desktop application.');
} else {
  new QWebChannel(qt.webChannelTransport, (channel) => {
    bridge = channel.objects.bridge;
    updateControlsFromPython();
    if (!sceneAvailable && !rendererFailure) {
      showWebGLError('WebGL initialization failed; no software/CPU renderer was substituted.');
    }
  });
}
