import{separate,makeRunner}from'./core.js';
// 計算係（net）と、まとめ役（main）のどちらにもなる
postMessage({k:'ready'});
const err=(at,x)=>postMessage({k:'error',v:at+' '+String(x&&x.message||x)});
onmessage=async e=>{const d=e.data;
  if(d.k==='net'){
    try{const run=await makeRunner(d.wasm,d.models),pt=d.port;let q=Promise.resolve();
      pt.onmessage=({data:m})=>{q=q.then(async()=>{try{const r=await run(m.j,m.x);pt.postMessage({id:m.id,m:r},[r.buffer])}catch(x){pt.postMessage({id:m.id,e:String(x&&x.message||x)})}})};
      postMessage({k:'up'})}catch(x){err('準備',x)}
    return}
  try{const wait=new Map(),load=d.ports.map(()=>0);let id=0;
    d.ports.forEach((p,i)=>{p.onmessage=({data:m})=>{const w=wait.get(m.id);wait.delete(m.id);load[i]--;m.e?w[1](new Error(m.e)):w[0](m.m)}});
    const run=(j,x)=>new Promise((ok,no)=>{let b=-1;d.who[j].forEach(i=>{if(b<0||load[i]<load[b])b=i});load[b]++;wait.set(++id,[ok,no]);d.ports[b].postMessage({id,j,x})}); // すいている係に渡す
    await separate(d.mode,d.L,d.R,(k,v,s,z)=>postMessage({k,v,s,z}),run,d.ahead,d.from,(c,p,a)=>postMessage({k:'part',c,p,a},a.map(x=>x.buffer)));
    postMessage({k:'done'});
  }catch(x){err('計算',x)}};
