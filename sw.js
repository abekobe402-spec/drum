// 電波がない所でも開けるように、アプリ本体をこの端末に残す（AIの部品と曲は別に保存している）
const C='drum-v25',F=['./','core.js','worker.js','score.js','ort17.js','silence.mp3','voice.wav','inter.woff2','icon-180.png'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(F.map(f=>new Request(f,{cache:'reload'})))).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('drum-')&&x!==C).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);
  if(e.request.method!=='GET'||u.origin!==location.origin||e.request.headers.has('range')||/\.(onnx|wasm)(\.\d)?$/.test(u.pathname)||/sw\.js$/.test(u.pathname))return;
  // 毎回、公開先に「変わっていないか」を確かめてから使う（10分間は前の版のまま、を防ぐ）
  e.respondWith(fetch(e.request.url,{cache:'no-cache',credentials:'same-origin'}).then(r=>{if(r.status===200){const c=r.clone();caches.open(C).then(k=>k.put(e.request,c))}return r}).catch(()=>caches.match(e.request,{ignoreSearch:true})))});
