import * as THREE from './vendor/three/build/three.module.js';

function normalizedOpacity(value) {
  const opacity = Number(value);
  if (!Number.isFinite(opacity)) throw new TypeError('Organ opacity must be finite.');
  return THREE.MathUtils.clamp(opacity, 0, 1);
}

export function disposeMaterial(material) {
  if (!material) return;
  const materials = Array.isArray(material) ? material : [material];
  for (const item of materials) {
    if (!item) continue;
    for (const value of Object.values(item)) {
      if (value?.isTexture) value.dispose();
    }
    item.dispose();
  }
}

export function disposeThreeObject(root) {
  if (!root) return;
  root.traverse((node) => {
    node.geometry?.dispose?.();
    disposeMaterial(node.material);
  });
}

export class OrganSceneRegistry {
  constructor(scene) {
    if (!scene?.isScene) throw new TypeError('OrganSceneRegistry requires a THREE.Scene.');
    this.scene = scene;
    this.organs = new Map();
    this.selectedId = null;
  }

  add({ id, name, root, color = '#d47a61', opacity = 0.95, visible = true, metadata = {} }) {
    const organId = String(id || '').trim();
    if (!organId) throw new TypeError('An organ id is required.');
    if (!root?.isObject3D) throw new TypeError('An organ GLB must provide a THREE.Object3D root.');
    const alpha = normalizedOpacity(opacity);
    const organColor = String(color || '#d47a61');
    let meshCount = 0;
    root.traverse((node) => {
      if (!node.isMesh) return;
      meshCount += 1;
      if (node.geometry && !node.geometry.getAttribute('normal')) node.geometry.computeVertexNormals();
      // GLB may include authored materials; the scene style is deliberately
      // applied per organ so controls remain consistent after replacement.
      disposeMaterial(node.material);
      node.material = this.createMaterial(organColor, alpha);
      node.material.vertexColors = Boolean(node.geometry?.getAttribute('color'));
      node.userData.organId = organId;
      node.castShadow = true;
      node.receiveShadow = true;
      node.frustumCulled = true;
    });
    if (meshCount === 0) {
      disposeThreeObject(root);
      throw new TypeError(`GLB contains no triangle meshes for ${organId}.`);
    }

    const wasSelected = this.selectedId === organId;
    this.remove(organId);
    const record = {
      id: organId,
      name: String(name || organId),
      root,
      color: organColor,
      opacity: alpha,
      visible: Boolean(visible),
      metadata: metadata && typeof metadata === 'object' ? metadata : {},
      meshCount,
      bounds: new THREE.Box3(),
    };
    root.visible = record.visible;
    this.scene.add(root);
    root.updateMatrixWorld(true);
    record.bounds.setFromObject(root);
    this.organs.set(organId, record);
    if (wasSelected) this.selectedId = organId;
    return record;
  }

  createMaterial(color, opacity) {
    const alpha = normalizedOpacity(opacity);
    return new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(color || '#d47a61'),
      roughness: 0.48,
      metalness: 0.015,
      clearcoat: 0.2,
      clearcoatRoughness: 0.34,
      opacity: alpha,
      transparent: alpha < 0.999,
      depthWrite: alpha >= 0.999,
      side: THREE.FrontSide,
    });
  }

  setVisibility(id, visible) {
    const record = this.organs.get(String(id));
    if (!record) return false;
    record.visible = Boolean(visible);
    record.root.visible = record.visible;
    return true;
  }

  setStyle(id, color, opacity) {
    const record = this.organs.get(String(id));
    if (!record) return false;
    if (color !== undefined && color !== null) record.color = String(color);
    if (opacity !== undefined && opacity !== null) record.opacity = normalizedOpacity(opacity);
    record.root.traverse((node) => {
      if (!node.isMesh || !node.material || node.userData.medviewReferenceOverlay) return;
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      for (const material of materials) {
        material.color.set(record.color);
        material.opacity = record.opacity;
        material.transparent = record.opacity < 0.999;
        material.depthWrite = record.opacity >= 0.999;
        material.needsUpdate = true;
      }
    });
    return true;
  }

  select(id) {
    const key = String(id);
    if (!this.organs.has(key)) return false;
    this.selectedId = key;
    return true;
  }

  isolate(id = null) {
    const selected = id === null || id === undefined ? null : String(id);
    if (selected !== null && !this.organs.has(selected)) return false;
    for (const record of this.organs.values()) this.setVisibility(record.id, selected === null || record.id === selected);
    return true;
  }

  getBounds(id = null) {
    const key = id === null || id === undefined ? null : String(id);
    const combined = new THREE.Box3();
    let any = false;
    const records = key === null
      ? [...this.organs.values()].filter((record) => record.visible)
      : [this.organs.get(key)].filter(Boolean);
    for (const record of records) {
      if (key === null && !record.visible) continue;
      record.root.updateMatrixWorld(true);
      const bounds = new THREE.Box3().setFromObject(record.root);
      if (bounds.isEmpty()) continue;
      if (!any) { combined.copy(bounds); any = true; }
      else combined.union(bounds);
    }
    return any ? combined : null;
  }

  remove(id) {
    const key = String(id);
    const record = this.organs.get(key);
    if (!record) return false;
    this.scene.remove(record.root);
    disposeThreeObject(record.root);
    this.organs.delete(key);
    if (this.selectedId === key) this.selectedId = null;
    return true;
  }

  clear() {
    for (const key of [...this.organs.keys()]) this.remove(key);
  }
}
