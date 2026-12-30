// 曲を聴いて、拍・小節の頭と、ドラムの打った所を見つける（裏側＝Workerで動く）
// 拍：Beat This! small0（CPJKU, MIT）　打音：Onsets and Frames E-GMD（Magenta, Apache-2.0）
import * as ort from './ort17.js';
const post=(k,o)=>postMessage({k,...o});
function fftN(N){const lb=Math.log2(N),rev=new Uint16Array(N),cs=new Float32Array(N/2),sn=new Float32Array(N/2);for(let i=0;i<N;i++){let r=0;for(let b=0;b<lb;b++)if(i>>b&1)r|=1<<(lb-1-b);rev[i]=r}for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=Math.sin(2*Math.PI*i/N)}
  return(a,b)=>{for(let i=0;i<N;i++){const r=rev[i];if(r>i){let t=a[i];a[i]=a[r];a[r]=t;t=b[i];b[i]=b[r];b[r]=t}}for(let s=2;s<=N;s*=2){const h=s/2,st=N/s;for(let i=0;i<N;i+=s)for(let j=0;j<h;j++){const c=cs[j*st],d=-sn[j*st],p=i+j,q=p+h,x=a[q]*c-b[q]*d,y=a[q]*d+b[q]*c;a[q]=a[p]-x;b[q]=b[p]-y;a[p]+=x;b[p]+=y}}}}
const SL={f:h=>h<1000?h/(200/3):15+Math.log(h/1000)*27/Math.log(6.4),i:m=>m<15?m*200/3:1000*Math.exp((m-15)*Math.log(6.4)/27)},HT={f:h=>2595*Math.log10(1+h/700),i:m=>700*(10**(m/2595)-1)};
// 高さごとのまとめ方。area：帯の広さで割る
function bank(sc,sr,n,m,lo,hi,area){const a=sc.f(lo),b=sc.f(hi),p=Array.from({length:m+2},(_,i)=>sc.i(a+(b-a)*i/(m+1))),o=[];for(let k=0;k<m;k++){const w=[];let s=-1;for(let j=0;j<=n/2;j++){const f=j*sr/n,v=Math.max(0,Math.min((f-p[k])/(p[k+1]-p[k]),(p[k+2]-f)/(p[k+2]-p[k+1])));if(v>0){if(s<0)s=j;w.push(area?v*2/(p[k+2]-p[k]):v)}else if(s>=0)break}o.push([Math.max(0,s),w])}return o}
// 2つのフレームを1回の計算で済ませる
function mel(x,n,hop,bk,pow,scale,reflect){const T=1+Math.floor(x.length/hop),M=bk.length,o=new Float32Array(T*M),F=fftN(n),a=new Float32Array(n),b=new Float32Array(n),w=new Float32Array(n).map((_,i)=>.5-.5*Math.cos(2*Math.PI*i/n)),L=x.length,at=i=>i<0?(reflect?x[-i]||0:0):i>=L?(reflect?x[2*L-2-i]||0:0):x[i],m1=new Float32Array(n/2+1),m2=new Float32Array(n/2+1);
  for(let t=0;t<T;t+=2){const p=t*hop-n/2;for(let i=0;i<n;i++){a[i]=at(p+i)*w[i];b[i]=t+1<T?at(p+hop+i)*w[i]:0}F(a,b);
    for(let k=0;k<=n/2;k++){const q=(n-k)&(n-1),lr=(a[k]+a[q])/2,li=(b[k]-b[q])/2,rr=(b[k]+b[q])/2,ri=(a[q]-a[k])/2;let u=lr*lr+li*li,v=rr*rr+ri*ri;if(pow===1){u=Math.sqrt(u);v=Math.sqrt(v)}m1[k]=u*scale;m2[k]=v*scale}
    for(let c=0;c<M;c++){const[s,g]=bk[c];let u=0,v=0;for(let j=0;j<g.length;j++){u+=m1[s+j]*g[j];v+=m2[s+j]*g[j]}o[t*M+c]=u;if(t+1<T)o[(t+1)*M+c]=v}}
  return{o,T}}
async function open1(wasm,buf){const g=globalThis,old=g.fetch;g.fetch=(u,...r)=>String(u&&u.url||u).includes('ort-wasm')?Promise.resolve(new Response(wasm,{headers:{'content-type':'application/wasm'}})):old.call(g,u,...r);
  try{ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;ort.env.wasm.simd=true;ort.env.wasm.wasmPaths=new URL('./',import.meta.url).href;return await ort.InferenceSession.create(new Uint8Array(buf),{executionProviders:['wasm']})}finally{g.fetch=old}}
/* 拍 */
async function beats(s,L,R,on){
  // 44.1kHz→22.05kHz（折り返しを防ぐ63点のフィルター）
  const K=63,h=new Float32Array(K);let sm=0;for(let i=0;i<K;i++){const t=i-31,v=(t?Math.sin(Math.PI*t*.485)/(Math.PI*t):.485)*(.42-.5*Math.cos(2*Math.PI*i/62)+.08*Math.cos(4*Math.PI*i/62));h[i]=v;sm+=v}for(let i=0;i<K;i++)h[i]/=sm;
  const n=Math.ceil(L.length/2),x=new Float32Array(n);for(let i=0;i<n;i++){let v=0;for(let j=0;j<K;j++){const q=2*i+j-31;if(q>=0&&q<L.length)v+=(L[q]+R[q])*h[j]}x[i]=v/65536}
  const{o,T}=mel(x,1024,441,bank(SL,22050,1024,128,30,11000,false),1,1/32,true);for(let i=0;i<o.length;i++)o[i]=Math.log1p(1000*o[i]);
  const C=1500,B=6,b=new Float32Array(T).fill(-1000),d=new Float32Array(T).fill(-1000),st=[];for(let p=-B;p<T-B;p+=C-2*B)st.push(p);if(T>C-2*B)st[st.length-1]=T-(C-B);
  for(let q=st.length-1;q>=0;q--){const p=st[q],z=new Float32Array(C*128);for(let t=0;t<C;t++){const u=p+t;if(u>=0&&u<T)z.set(o.subarray(u*128,u*128+128),t*128)}const r=await s.run({x:new ort.Tensor('float32',z,[1,C,128])}),rb=r.b.data,rd=r.d.data;for(let t=B;t<C-B;t++){const u=p+t;if(u>=0&&u<T){b[u]=rb[t];d[u]=rd[t]}}on((st.length-q)/st.length)}
  const pk=a=>{const r=[];for(let i=0;i<T;i++){if(a[i]<=0)continue;let m=true;for(let k=-3;k<=3;k++)if(a[i+k]>a[i]){m=false;break}if(m){if(r.length&&i-r[r.length-1]<=1)r[r.length-1]=(r[r.length-1]+i)/2;else r.push(i)}}return r},pb=pk(b),pd=pk(d),db=new Set();
  for(const v of pd){let k=0;pb.forEach((u,i)=>{if(Math.abs(u-v)<Math.abs(pb[k]-v))k=i});if(pb.length)db.add(k)}
  return{t:pb.map(v=>v*.02),d:pb.map((v,i)=>db.has(i)?+Math.min(9,d[Math.round(v)]).toFixed(2):0)}}
/* 打音。y1：分けたドラム、y2：曲全体 */
async function hits(s,dL,dR,L,R,on){
  const bk=bank(HT,44100,2048,250,30,22050,true),run1=async(A,B,f)=>{const n=A.length,x=new Float32Array(n);for(let i=0;i<n;i++)x[i]=(A[i]+B[i])/65536;
      // 大きい所の強さをそろえる
      const e=new Float32Array(Math.ceil(n/16));let j=0;for(let i=0;i<n;i+=16)e[j++]=x[i]*x[i];const so=e.slice().sort();let m=0;const q=Math.floor(so.length/10);for(let i=so.length-q;i<so.length;i++)m+=so[i];const g=.1/(Math.sqrt(m/Math.max(1,q))+1e-6);for(let i=0;i<n;i++)x[i]*=g;
      const{o,T}=mel(x,2048,512,bk,2,1,false);let mx=-200;for(let i=0;i<o.length;i++){o[i]=10*Math.log10(Math.max(1e-10,o[i]));if(o[i]>mx)mx=o[i]}for(let i=0;i<o.length;i++)if(o[i]<mx-80)o[i]=mx-80;
      const P=new Float32Array(T*8),V=new Float32Array(T*8),C=1000,Q=60;for(let p=0;p<T;p+=C-2*Q){const a=Math.max(0,p-Q),z=Math.min(T,a+C),r=await s.run({x:new ort.Tensor('float32',o.slice(a*250,z*250),[1,z-a,250])});for(let t=p;t<Math.min(T,z===T?T:z-Q);t++)for(let c=0;c<8;c++){P[t*8+c]=r.on.data[(t-a)*8+c];V[t*8+c]=r.vel.data[(t-a)*8+c]}f(Math.min(1,z/T));if(z===T)break}
      return{P,V,T}};
  const a=await run1(dL,dR,v=>on(v/2)),b=await run1(L,R,v=>on(.5+v/2)),T=a.T,P=a.P,V=a.V;for(let i=0;i<P.length;i++){P[i]=P[i]*.7+(b.P[i]||0)*.3;V[i]=V[i]*.7+(b.V[i]||0)*.3}
  for(let t=0;t<T;t++)P[t*8+4]=Math.max(P[t*8+4],P[t*8+5]);
  const pk=(c,th)=>{const r=[];for(let i=0;i<T;i++){const v=P[i*8+c];if(v<=th)continue;let m=true;for(let k=-3;k<=3;k++)if(i+k>=0&&i+k<T&&P[(i+k)*8+c]>v){m=false;break}if(m&&(!r.length||i-r[r.length-1]>3))r.push(i)}return r},top=(c,i)=>{let m=0;for(let k=-3;k<=3;k++)if(i+k>=0&&i+k<T)m=Math.max(m,P[(i+k)*8+c]);return m};
  let pd=[],hh=pk(3,.28),rd=pk(4,.16);const sh=hh.reduce((q,i)=>q+top(3,i),0),sr=rd.reduce((q,i)=>q+top(4,i),0);
  if(sr/(sh+sr+1e-6)<.4){hh=hh.concat(rd.filter(i=>!hh.some(j=>Math.abs(i-j)<5)));rd=[]}else{rd=rd.filter(i=>top(4,i)>.5*top(3,i));pd=hh.filter(i=>rd.some(j=>Math.abs(i-j)<=3));hh=hh.filter(i=>!rd.some(j=>Math.abs(i-j)<=3))}
  const o=[],put=(l,k,c)=>l.forEach(i=>o.push([+(i*512/44100).toFixed(3),k,+Math.max(0,Math.min(1,V[i*8+c])).toFixed(2),+P[i*8+c].toFixed(2)]));
  put(pk(0,.28),0,0);put(pk(1,.28),1,1);put(pk(2,.56),2,2);put(hh,3,3);put(rd,4,4);put(pk(6,.07),5,6);put(pd,6,3);o.sort((x,y)=>x[0]-y[0]);
  // クラッシュと同時のハイハット・ライドは、クラッシュにまとめる
  const cr=o.filter(q=>q[1]===5).map(q=>q[0]),r=o.filter(q=>!((q[1]===3||q[1]===4)&&cr.some(t=>Math.abs(t-q[0])<.04)));openHat(r,dL,dR);
  // ライドで刻んでいる間のハイハットは、足で踏んだ音とみなす（6番）
  const rt=r.filter(q=>q[1]===4).map(q=>q[0]);for(const q of r)if(q[1]===3&&!q[4]&&rt.filter(t=>Math.abs(t-q[0])<1).length>1)q[1]=6;return r}
/* ハイハットの開け閉め：叩いたあと、高い音（6kHzより上）がどれだけ伸びているかで見分ける。開いていれば5番目に1 */
function openHat(o,L,R){const bq=(f,Q)=>{const w=2*Math.PI*f/44100,c=Math.cos(w),a=Math.sin(w)/2/Q,g=1+a;return[(1+c)/2/g,-(1+c)/g,(1+c)/2/g,-2*c/g,(1-a)/g,0,0]},st=(q,x)=>{const y=q[0]*x+q[5];q[5]=q[1]*x-q[3]*y+q[6];q[6]=q[2]*x-q[4]*y;return y},a=bq(6000,.5412),b=bq(6000,1.3066),m=Math.floor(L.length/441),e=new Float32Array(m);
  for(let i=0;i<m;i++){let v=0;for(let j=i*441,z=j+441;j<z;j++){const y=st(b,st(a,(L[j]+R[j])/65536));v+=y*y}e[i]=Math.sqrt(v/441)+1e-6}
  const avg=k=>{let v=0,n=0;for(let j=k;j<k+3&&j<m;j++){v+=e[j];n++}return n?v/n:1e-6};
  for(const q of o){if(q[1]!==3)continue;const k=Math.round(q[0]*100);let g=9,sn=false;for(const u of o){const d=u[0]-q[0];if(d>.04&&d<g)g=d;if(u[1]===1&&Math.abs(d)<.03)sn=true}let t=1e-6;for(let j=Math.max(0,k-2);j<k+4&&j<m;j++)t=Math.max(t,e[j]);if(g<=.1)continue;
    const d1=20*Math.log10(avg(k+9)/t),d2=g>.18?20*Math.log10(avg(k+16)/t):0;if(d1>(sn?-4:-7)&&d2>(sn?-10:-13))q[4]=1}}
onmessage=async e=>{const d=e.data;try{
  let b=null,h=null;const nb=d.beat?.5:0;
  if(d.beat){const s=await open1(d.wasm.slice(0),d.beat);b=await beats(s,d.L,d.R,v=>post('run',{v:v*(d.hits?.6:1)}));try{await s.release()}catch{}post('beats',{b})}
  if(d.hits){const s=await open1(d.wasm.slice(0),d.hits);h=await hits(s,d.dL,d.dR,d.L,d.R,v=>post('run',{v:d.beat?.6+v*.4:v}));post('hits',{h})}
  post('done',{})}catch(x){post('error',{v:String(x&&x.message||x)})}};
post('ready',{});
