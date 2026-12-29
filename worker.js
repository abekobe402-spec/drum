import{separate}from'./core.js';
postMessage({k:'ready'});
onmessage=async e=>{let at='準備';try{
  const d=e.data,r=await separate(d.mode,d.L,d.R,(k,v,s)=>{at=k==='run'?'計算':'準備';postMessage({k,v,s})},d.files);
  postMessage({k:'done',out:r},r.map(a=>a.buffer));
}catch(x){postMessage({k:'error',v:at+' '+String(x&&x.message||x)})}};
