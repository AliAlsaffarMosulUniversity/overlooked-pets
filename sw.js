// Overlooked: opens without a connection after the first visit
const PREFIX="overlooked-",CACHE=PREFIX+"v2";
const PRE=["./","index.html","manifest.json","icons/icon-192.png","icons/icon-512.png","icons/apple-touch-icon.png"];
self.addEventListener("install",e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(PRE)).then(()=>self.skipWaiting())));
// Other apps share this domain, so remove only this app's old caches.
self.addEventListener("activate",e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith(PREFIX)&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
const keep=(r,res)=>{if(res.ok||res.type==="opaque"){const cp=res.clone();caches.open(CACHE).then(c=>c.put(r,cp))}return res};
self.addEventListener("fetch",e=>{const r=e.request;if(r.method!=="GET")return;const u=new URL(r.url);
  if(r.mode==="navigate"){e.respondWith(fetch(r).then(x=>keep("./",x)).catch(()=>caches.match("./")));return}
  if(u.origin===location.origin||/(gstatic|googleapis)\.com$/.test(u.hostname))e.respondWith(caches.match(r).then(h=>h||fetch(r).then(x=>keep(r,x))));
});
