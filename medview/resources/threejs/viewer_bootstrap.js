/* Startup diagnostics must run before loading the ES-module dependency graph. */
(function () {
  var toggle = document.getElementById('scene-menu-toggle');
  var drawer = document.getElementById('scene-controls');
  var close = document.getElementById('scene-menu-close');
  function setDrawer(open, restoreFocus) {
    drawer.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    toggle.setAttribute('aria-label', open ? 'Close 3D scene controls' : 'Open 3D scene controls');
    if (restoreFocus) toggle.focus();
  }
  toggle.addEventListener('click', function () { setDrawer(drawer.hidden, false); });
  close.addEventListener('click', function () { setDrawer(false, true); });
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape' && !drawer.hidden) { event.preventDefault(); setDrawer(false, true); }
  });
  document.getElementById('scene-canvas').addEventListener('pointerdown', function () {
    if (!drawer.hidden) setDrawer(false, false);
  });
  var startupErrorShown = false;
  var bundleRequestedAt = Date.now();
  function fail(message) {
    startupErrorShown = true;
    var text = String(message || 'Unknown viewer startup error');
    var status = document.getElementById('scene-status');
    var badge = document.getElementById('webgl-badge');
    var panel = document.getElementById('webgl-error');
    var detail = document.getElementById('webgl-error-message');
    if (status) status.textContent = '3D startup failed: ' + text;
    if (detail) detail.textContent = text;
    if (panel) panel.hidden = false;
    if (badge) {
      badge.className = 'status-badge status-error';
      var label = badge.querySelector('span');
      if (label) label.textContent = '3D startup failed';
    }
    console.error('MedView 3D startup failed: ' + text);
  }
  window.__medviewClearStartupError = function () {
    if (!startupErrorShown) return;
    startupErrorShown = false;
    var panel = document.getElementById('webgl-error');
    if (panel) panel.hidden = true;
  };
  window.addEventListener('error', function (event) {
    if (!window.__medviewViewerReady) {
      fail(event.message || 'A viewer script or local asset failed to load.');
    }
  }, true);
  window.addEventListener('unhandledrejection', function (event) {
    var reason = event.reason;
    fail(reason && reason.message ? reason.message : String(reason || 'Unknown module error'));
  });
  window.setTimeout(function () {
    if (!window.__medviewViewerReady) {
      fail(window.__medviewModuleStarted
        ? 'Viewer script started, but WebChannel did not become ready. Check Qt WebEngine diagnostics.'
        : 'Viewer bundle did not start after ' + Math.round((Date.now() - bundleRequestedAt) / 1000) + ' seconds. ' + navigator.userAgent);
    }
  }, 12000);
  // One pre-bundled classic script avoids import maps and the ES-module
  // dependency graph that can stall in some embedded Chromium environments.
  var viewer = document.createElement('script');
  viewer.src = './viewer.bundle.js';
  var starting = document.getElementById('scene-status');
  if (starting) starting.textContent = 'Loading the bundled 3D viewer…';
  viewer.onerror = function () {
    fail('Could not load the local Three.js viewer bundle (viewer.bundle.js).');
  };
  document.head.appendChild(viewer);
}());
