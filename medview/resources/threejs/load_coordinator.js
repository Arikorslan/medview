// Tracks asynchronous GLB parses by organ. A stale completion must never
// replace a newer mesh or resurrect an organ removed while parsing.
export class OrganLoadCoordinator {
  constructor() {
    this.pending = new Map();
  }

  begin(id, style) {
    const key = String(id);
    const token = {};
    this.pending.set(key, { token, ...style });
    return token;
  }

  setVisibility(id, visible) {
    const request = this.pending.get(String(id));
    if (request) request.visible = Boolean(visible);
  }

  setStyle(id, color, opacity) {
    const request = this.pending.get(String(id));
    if (!request) return;
    request.color = color;
    request.opacity = opacity;
  }

  take(id, token) {
    const key = String(id);
    const request = this.pending.get(key);
    if (!request || request.token !== token) return null;
    this.pending.delete(key);
    return request;
  }

  invalidate(id) {
    this.pending.delete(String(id));
  }
}
