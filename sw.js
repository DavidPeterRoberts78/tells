// Tells service worker: caches the app and face model so it opens offline and loads fast.
const CACHE = 'tells-v2.2';
const CORE = [
  './', 'index.html', 'engine.js', 'manifest.webmanifest',
  'icons/icon-192.png', 'icons/icon-512.png',
  'vendor/face_mesh.js', 'vendor/face_mesh.binarypb',
  'vendor/face_mesh_solution_packed_assets.data', 'vendor/face_mesh_solution_packed_assets_loader.js',
  'vendor/face_mesh_solution_simd_wasm_bin.js', 'vendor/face_mesh_solution_simd_wasm_bin.wasm',
  'vendor/face_mesh_solution_wasm_bin.js', 'vendor/face_mesh_solution_wasm_bin.wasm'
];
self.addEventListener('install', e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(CORE)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  // app files: network first so updates arrive; model files: cache first (large, never change)
  if (u.pathname.includes('/vendor/')) e.respondWith(caches.match(e.request).then(r => r || fetch(e.request)));
  else e.respondWith(fetch(e.request).then(r => { const c = r.clone(); caches.open(CACHE).then(ca => ca.put(e.request, c)); return r; }).catch(() => caches.match(e.request)));
});
