// 曲を聴いて、拍・小節の頭と、ドラムの打った所を見つける（裏側＝Workerで動く）
// 拍：Beat This! final0（CPJKU, MIT）　打音：自作（adt/model.py）
import * as ort from './ort17.js';
const post=(k,o)=>postMessage({k,...o});
let have={};const step=async(key,f)=>{if(have[key])return have[key];const r=await f(),v={};for(const k in r)v[k]=new Float32Array(r[k].data);post('piece',{key,v});return v};
function fftN(N){const lb=Math.log2(N),rev=new Uint16Array(N),cs=new Float32Array(N/2),sn=new Float32Array(N/2);for(let i=0;i<N;i++){let r=0;for(let b=0;b<lb;b++)if(i>>b&1)r|=1<<(lb-1-b);rev[i]=r}for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=Math.sin(2*Math.PI*i/N)}
  return(a,b)=>{for(let i=0;i<N;i++){const r=rev[i];if(r>i){let t=a[i];a[i]=a[r];a[r]=t;t=b[i];b[i]=b[r];b[r]=t}}for(let s=2;s<=N;s*=2){const h=s/2,st=N/s;for(let i=0;i<N;i+=s)for(let j=0;j<h;j++){const c=cs[j*st],d=-sn[j*st],p=i+j,q=p+h,x=a[q]*c-b[q]*d,y=a[q]*d+b[q]*c;a[q]=a[p]-x;b[q]=b[p]-y;a[p]+=x;b[p]+=y}}}}
const SL={f:h=>h<1000?h/(200/3):15+Math.log(h/1000)*27/Math.log(6.4),i:m=>m<15?m*200/3:1000*Math.exp((m-15)*Math.log(6.4)/27)},HT={f:h=>2595*Math.log10(1+h/700),i:m=>700*(10**(m/2595)-1)};
// 高さごとのまとめ方。area：帯の広さで割る
function bank(sc,sr,n,m,lo,hi,area){const a=sc.f(lo),b=sc.f(hi),p=Array.from({length:m+2},(_,i)=>sc.i(a+(b-a)*i/(m+1))),o=[];for(let k=0;k<m;k++){const w=[];let s=-1;for(let j=0;j<=n/2;j++){const f=j*sr/n,v=Math.max(0,Math.min((f-p[k])/(p[k+1]-p[k]),(p[k+2]-f)/(p[k+2]-p[k+1])));if(v>0){if(s<0)s=j;w.push(area?v*2/(p[k+2]-p[k]):v)}else if(s>=0)break}o.push([Math.max(0,s),w])}return o}
// 長い曲でも記憶を食わないように、使う所だけをその場で計算する（65536個ずつ、3つまで覚える）
function lazy(length,f){const B=65536,c=[[-1,null],[-1,null],[-1,null]];let u=0;const block=k=>{for(const e of c)if(e[0]===k)return e[1];const e=c[u=(u+1)%3],a=e[1]||new Float32Array(B);e[0]=-1;f(a,k*B,Math.min(length,k*B+B));e[0]=k;e[1]=a;return a};let lk=-1,lb=null;return{length,at:i=>{const k=i>>>16;if(k!==lk){lb=block(k);lk=k}return lb[i&65535]}}}
// 2つのフレームを1回の計算で済ませる
function mel(x,n,hop,bk,pow,scale,reflect){const T=1+Math.floor(x.length/hop),M=bk.length,o=new Float32Array(T*M),F=fftN(n),a=new Float32Array(n),b=new Float32Array(n),w=new Float32Array(n).map((_,i)=>.5-.5*Math.cos(2*Math.PI*i/n)),L=x.length,g0=i=>i>=0&&i<L?x.at(i):0,at=i=>i<0?(reflect?g0(-i):0):i>=L?(reflect?g0(2*L-2-i):0):x.at(i),m1=new Float32Array(n/2+1),m2=new Float32Array(n/2+1);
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
  const n=Math.ceil(L.length/2),x=lazy(n,(o,a,z)=>{for(let i=a;i<z;i++){let v=0;for(let j=0;j<K;j++){const q=2*i+j-31;if(q>=0&&q<L.length)v+=(L[q]+R[q])*h[j]}o[i-a]=v/65536}});
  const{o,T}=mel(x,1024,441,bank(SL,22050,1024,128,30,11000,false),1,1/32,true);for(let i=0;i<o.length;i++)o[i]=Math.log1p(1000*o[i]);
  const C=1500,B=6,b=new Float32Array(T).fill(-1000),d=new Float32Array(T).fill(-1000),st=[];for(let p=-B;p<T-B;p+=C-2*B)st.push(p);if(T>C-2*B)st[st.length-1]=T-(C-B);
  for(let q=st.length-1;q>=0;q--){const p=st[q],z=new Float32Array(C*128);for(let t=0;t<C;t++){const u=p+t;if(u>=0&&u<T)z.set(o.subarray(u*128,u*128+128),t*128)}const r=await step('B'+q,()=>s.run({x:new ort.Tensor('float32',z,[1,C,128])})),rb=r.b,rd=r.d;for(let t=B;t<C-B;t++){const u=p+t;if(u>=0&&u<T){b[u]=rb[t];d[u]=rd[t]}}on((st.length-q)/st.length)}
  F0=follow(b);return finish(b,d,level(F0,b))}
let F0=null;
// 長い拍の区間で、打音が3つ割りに乗っていれば8分の6とみて、2つに割らない
const six=(sn,kd)=>v=>{let a=0,h=0;const e=[...sn,...kd];for(let i=0;i+1<v.length;i++){const s=v[i]*.02,g=v[i+1]*.02-s;for(const x of e){const f=(x-s)/g;if(f<.12||f>.88)continue;if(Math.abs(f-.5)<.08)h++;else if(Math.abs(f-1/3)<.08||Math.abs(f-2/3)<.08)a++}}return a>=8&&a>h*2.5};
// 拍の並び → 小節の頭と仕上げ。dr：打音が分かったあと、スネアとバスドラを目印にやり直す
let last=null;
function finish(b,d,q,dr){const T=b.length;let up=0,fr=free(q,b).map(([a,z])=>[q[a],q[z-1]]);
  // ドラムが拍に合わせて鳴っている所は、テンポがあるので FREE にしない
  if(dr){const h=[...dr.sn,...dr.kd].sort((x,y)=>x-y),q0=q;fr=fr.filter(([a,z])=>{const v=q0.filter(x=>x>=a&&x<=z).map(x=>x*.02);let c=0;for(const t of v)if(h.some(x=>Math.abs(x-t)<.06))c++;return c<v.length*.4})}
  const inF=v=>fr.some(f=>v>=f[0]&&v<=f[1]);if(dr){const k=rock(q,dr.sn,dr.kd);q=k.q;up=k.up}else last={b,d,q,q0:F0};const ld=up?{q,a:0,z:q.length}:lead(q,b);q=ld.q;const near=i=>{let m=-9;for(let k=-2;k<3;k++)if(i+k>=0&&i+k<T)m=Math.max(m,d[i+k]);return m};let dl=q.map((v,i)=>i<ld.a||i>=ld.z?-1:near(Math.round(v)));let bk=0;const g0=dl;if(dr){const e=back(q,dr.sn,dl);bk=e.filter((x,i)=>x!==dl[i]).length/Math.max(1,q.length);dl=e}let B0=bk>.4?bars(q,dl,{p:45,b:3,c:9,t:.15,t2:99}):bars(q,dl);if(B0.M>2)B0=bars2(q,dl,{fz:q.map(inF)});if(dr&&B0.M===4)B0.r=half(B0.r,g0,q.length,{a:4,k:4,m:15});
  // 2拍ずつの頭がはっきり出る遅い拍＝本当は倍の速さ（速いジャズなど）。間に拍を足して4拍子にする
  if(B0.M===2){const g=q.slice(1).map((x,i)=>x-q[i]).sort((x,y)=>x-y)[q.length>>1];if(g>=22){const r=[];q.forEach((x,i)=>{r.push(x);if(i+1<q.length)r.push((x+q[i+1])/2)});B0={M:4,r:B0.r.map(x=>x*2)};q=r}}
  const hs=new Set(B0.r),fine=i=>{const k=Math.round(i),a=b[k-1],c=b[k+1],m=b[k];return i===k&&m>a&&m>c&&m>-2?k+.5*(a-c)/(a-2*m+c):i};
  return{t:q.map(v=>+(fine(v)*.02).toFixed(3)),d:q.map(v=>{const m=near(Math.round(v));return m>0?+Math.min(9,m).toFixed(2):0}),h:q.map((_,i)=>hs.has(i)?1:0),M:B0.M,v:3,fr:fr.map(([a,z],i)=>[q.filter(x=>x<a).length<16?0:+(a*.02-.03).toFixed(3),z>=q[q.length-1]-1?1e6:+(z*.02+.03).toFixed(3)])}}
// 出だしと終わり：拍の自信が低い所（自由なテンポのイントロなど）は、はっきりした所の速さで逆算する
function lead(q,b){const n=q.length,sg=x=>1/(1+Math.exp(-x)),p=q.map(v=>{const i=Math.round(v);return sg(Math.max(b[i-1]??-9,b[i]??-9,b[i+1]??-9))}),av=(a,z)=>{let s=0;for(let i=a;i<z;i++)s+=p[i];return s/Math.max(1,z-a)},W=16,none={q,a:0,z:n};if(n<48)return none;
  const med=(a,z)=>{const g=[];for(let i=a;i+1<z;i++)g.push(q[i+1]-q[i]);g.sort((x,y)=>x-y);return(q[z-1]-q[a])/(z-1-a)*0+g[g.length>>1]};
  const sure=i=>av(i,i+W)>=.8&&Math.max(...q.slice(i,i+W).map((v,k)=>k?Math.abs((v-q[i+k-1])/med(i,i+W)-1):0))<.2;
  let a=0;while(a+W<=n&&!sure(a))a++;let z=n;while(z-W>=0&&!sure(z-W))z--;if(a+W>n||z<=a)return none;while(a<n&&p[a]<.6)a++;while(z>a&&p[z-1]<.6)z--;
  const o=q.slice(a,z),avg=(i,j)=>(q[j]-q[i])/(j-i);let A=0,Z=o.length;
  if(a>=8&&av(0,a)<.6){const d=avg(a,Math.min(z-1,a+32)),h=[];for(let t=q[a]-d;t>=0;t-=d)h.unshift(Math.round(t));A=h.length;o.unshift(...h)}else{o.unshift(...q.slice(0,a))}
  Z=o.length;if(n-z>=8&&av(z,n)<.6){const d=avg(Math.max(a,z-33),z-1);for(let t=q[z-1]+d;t<b.length-2;t+=d)o.push(Math.round(t))}else{o.push(...q.slice(z));Z=o.length}
  return{q:o,a:A,z:Z}}
// 数え方（半分・倍）が途中で変わったら、長いほうに全体をそろえる
function level(q,b,keep){const n=q.length;if(n<16)return q;const g=q.slice(1).map((x,i)=>x-q[i]),md=i=>{const a=g.slice(Math.max(0,i-2),i+3).sort((x,y)=>x-y);return a[a.length>>1]},k=[],w={};let r=md(4);
  for(let i=0;i<g.length;i++){const m=md(i),c=Math.max(-2,Math.min(2,Math.round(Math.log2(m/r)))),e=Math.abs(Math.log2(m/r)-c);if(e<.3)r=r*.85+m/2**c*.15;k.push(c);w[c]=(w[c]||0)+g[i]}
  const K=+Object.entries(w).sort((x,y)=>y[1]-x[1])[0][0];if(k.every(c=>c===K))return q;
  // 短い区間（4秒未満）は、曲の切れ目の乱れとみて、さわらない
  const o=[];let i=0;while(i<g.length){let j=i;while(j<g.length&&k[j]===k[i])j++;const c=k[i]-K,l=q[j]-q[i];if(!c||l<200||c>0&&keep&&keep(q.slice(i,j+1)))for(let t=i;t<j;t++)o.push(q[t]);else if(c>0)for(let t=i;t<j;t++){const z=2**c;for(let u=0;u<z;u++){let p=Math.round(q[t]+g[t]*u/z);if(u){let m=p;for(const d of[-1,1,-2,2])if(b[p+d]>b[m]+1)m=p+d;p=m}o.push(p)}}else{const z=2**-c;for(let t=i;t<j;t+=z)o.push(q[t])}i=j}
  o.push(q[n-1]);return o.filter((x,i)=>!i||x-o[i-1]>7)}
// 拍AIの出力から、速さが急に飛ばない1本の拍の並びを選ぶ（ビタビ法）
function follow(b,o={lam:90,w:.5,bn:1,pr:.3}){const F=50,n=b.length,lam=o.lam??60,lo=o.lo??11,hi=o.hi??60,K=hi-lo+1,sg=x=>1/(1+Math.exp(-x)),eps=1e-3;
  const on=new Float32Array(n),off=new Float32Array(n);for(let i=0;i<n;i++){const p=Math.max(eps,Math.min(1-eps,sg(b[i])));on[i]=Math.log(p);off[i]=Math.log(1-p)}
  // cs：拍でないコマの合計
  const cs=new Float64Array(n+1);for(let i=0;i<n;i++)cs[i+1]=cs[i]+off[i]*(o.w??.35);
  // S[t][k]：コマtに拍があり、直前の間隔が k のときの最良点
  const S=new Float32Array(n*K).fill(-1e9),bk=new Uint8Array(n*K),T=[];for(let k=0;k<K;k++){T.push(new Float32Array(K));for(let j=0;j<K;j++)T[k][j]=-lam*Math.abs(Math.log((k+lo)/(j+lo)))-(o.pr??0)*Math.log((k+lo)/25)**2}
  for(let t=0;t<n;t++)for(let k=0;k<K;k++){const p=t-(k+lo);let v,a=255;if(p<0){v=cs[t]-0}else{v=-1e9;for(let j=Math.max(0,k-6);j<=Math.min(K-1,k+6);j++){const z=S[p*K+j]+T[k][j];if(z>v){v=z;a=j}}if(o.jump){let m=-1e9,q=0;for(let j=0;j<K;j++)if(S[p*K+j]>m){m=S[p*K+j];q=j}if(m-o.jump>v){v=m-o.jump;a=q}}v+=cs[t]-cs[p+1]}S[t*K+k]=v+on[t]+(o.bn??0);bk[t*K+k]=a}
  let bv=-1e9,bt=0,q=0;for(let t=Math.max(0,n-hi);t<n;t++)for(let k=0;k<K;k++){const v=S[t*K+k]+cs[n]-cs[t+1];if(v>bv){bv=v;bt=t;q=k}}
  const r=[];while(bt>=0){r.push(bt);const a=bk[bt*K+q],p=bt-(q+lo);if(a===255||p<0)break;bt=p;q=a}r.reverse();return r}
// 拍の並びと頭の確からしさ → 小節の頭。拍子は1つを土台に、たまの余り・不足だけ許す
function bars(t,dl,o={p:45,b:3,c:9,t:.15,t2:1}){const n=t.length,cl=x=>Math.max(-(o.c??5),Math.min(o.c??5,x)),g=dl.map(x=>cl(x+(o.b??1))),P=o.p??9,one=M=>{const S=new Float64Array(n+8).fill(-1e9),bk=new Int32Array(n+8).fill(-1);for(let i=0;i<Math.min(M,n);i++)S[i]=g[i];
    for(let i=0;i<n;i++)for(let L=1;L<=7;L++){const e=i+L;if(e>n+6)break;let v=S[i];for(let k=1;k<L&&i+k<n;k++)v-=.25*Math.max(0,g[i+k]);if(L!==M)v-=P+(L<2?4:0);if(e<n)v+=g[e];if(v>S[e]){S[e]=v;bk[e]=i}}
    let e=n;for(let k=n;k<n+Math.min(M,7);k++)if(S[k]>S[e])e=k;const r=[];let i=bk[e];while(i>=0){r.push(i);i=bk[i]}return{s:S[e]/n*(1),r:r.reverse(),M}};
  const c=[4,3,2].map(one);c[1].s-=(o.t??.15);c[2].s-=(o.t2??.5);c.sort((a,b)=>b.s-a.s);return c[0]}
// 2拍4拍のスネアを目印に、数える速さ（半分になっていないか）と小節の頭を曲全体から決める
function rock(q,sn,kd){const n=q.length;if(n<32)return{q,up:0};const nr=(L,x)=>{let l=0,h=L.length-1;if(h<0)return 9;while(l<h){const m=l+h>>1;L[m]<x?l=m+1:h=m}return Math.min(Math.abs(L[l]-x),l?Math.abs(L[l-1]-x):9)};
  const t=q.map(v=>v*.02),md=i=>(t[i]+t[i+1])/2,s0=[],s1=[],k0=[],k1=[];for(let i=0;i+1<n;i++){const e=Math.min(.06,(t[i+1]-t[i])*.12);s0.push(nr(sn,t[i])<e?1:0);s1.push(nr(sn,md(i))<e?1:0);k0.push(nr(kd,t[i])<e?1:0);k1.push(nr(kd,md(i))<e?1:0)}
  // 16拍ずつの区間で、スネアが「拍と拍の間」か「毎拍」に続くか数える
  let yes=0,all=0;const W=16,av=(a,i)=>{let s=0;for(let j=i;j<i+W;j++)s+=a[j];return s/W};for(let i=0;i+W<=s0.length;i+=8){const a=av(s0,i),m=av(s1,i),x=av(k0,i),y=av(k1,i);if(a+m<.3)continue;all++;if(m>=.7&&a<=.3&&x>.3||a>=.75&&m<=.25&&y>=.4&&y>x)yes++}
  const g=t.slice(1).map((v,i)=>v-t[i]).sort((a,b)=>a-b)[n>>1];
  if(!(all>=3&&yes/all>=.6&&g>=.44))return{q,up:0,r:yes/Math.max(1,all)};const o=[];q.forEach((v,i)=>{o.push(v);if(i+1<n)o.push((v+q[i+1])/2)});return{q:o,up:1,r:yes/all}}
// 小節の頭の目印：前後8拍で、スネアが1拍おきに続く所は、スネアでない拍のほうを頭にする
function back(q,sn,dl){const nr=(L,x)=>{let l=0,h=L.length-1;if(h<0)return 9;while(l<h){const m=l+h>>1;L[m]<x?l=m+1:h=m}return Math.min(Math.abs(L[l]-x),l?Math.abs(L[l-1]-x):9)},on=q.map(v=>nr(sn,v*.02)<.06?1:0);
  return dl.map((e,i)=>{let a=0,na=0,c=0,nc=0;for(let j=Math.max(0,i-8);j<=Math.min(on.length-1,i+8);j++)if((j-i)&1){c+=on[j];nc++}else{a+=on[j];na++}const r=c/Math.max(1,nc)-a/Math.max(1,na);return Math.abs(r)>.7?e+7*Math.sign(r):e})}
// 拍の並びと頭の確からしさ → 小節の頭。曲全体を見て、途中で拍子が変わる所（8分の6など）は3拍ずつに切り替える
function bars2(t,dl,o={}){const n=t.length,C=9,cl=x=>Math.max(-C,Math.min(C,x)),g=dl.map(x=>cl(x+3)),P=o.p??45,Q=o.q??60,ms=o.ms||[4,3],fz=o.fz,pr=o.pr||[0,.15*4];
  const K=ms.length,N=n+8,S=ms.map(()=>new Float64Array(N).fill(-1e9)),bi=ms.map(()=>new Int32Array(N).fill(-1)),bm=ms.map(()=>new Int8Array(N).fill(-1));
  for(let k=0;k<K;k++)for(let i=0;i<Math.min(ms[k],n);i++)S[k][i]=g[i];
  for(let i=0;i<n;i++){for(let k=0;k<K;k++)for(let j=0;j<K;j++)if(j!==k&&S[j][i]-Q>S[k][i]&&!(bm[j][i]===k&&bi[j][i]===i)){S[k][i]=S[j][i]-Q;bi[k][i]=i;bm[k][i]=j}
    for(let k=0;k<K;k++){if(S[k][i]<-1e8)continue;for(let L=1;L<=7;L++){const e=i+L;if(e>=N)break;let v=S[k][i]-pr[k]*L/4;for(let u=1;u<L&&i+u<n;u++)v-=.25*Math.max(0,g[i+u]);if(L!==ms[k])v-=fz&&fz[i]?1:P+(L<2?4:0);if(e<n)v+=g[e];if(v>S[k][e]){S[k][e]=v;bi[k][e]=i;bm[k][e]=k}}}}
  let bs=-1e9,k=0,i=n;for(let a=0;a<K;a++)for(let e=n;e<N;e++)if(S[a][e]>bs){bs=S[a][e];k=a;i=e}
  const r=[],m=[];let first=1;while(i>=0){if(!first&&r[r.length-1]!==i){r.push(i);m.push(k)}first=0;const a=bi[k][i],c=bm[k][i];if(a<0)break;k=c;i=a}r.reverse();m.reverse();
  const w={};m.forEach((v,j)=>{w[ms[v]]=(w[ms[v]]||0)+((r[j+1]??n)-r[j])});const M=+Object.entries(w).sort((a,b)=>b[1]-a[1])[0][0];return{s:bs/n,r,M,w}}
// テンポのない所（自由な前奏・拍手など）を探す。拍AIの反応が続かない区間は FREE とし、小節線を引かない
function free(q,b){const n=q.length,sg=x=>1/(1+Math.exp(-x)),W=16;if(n<48)return[];const p=q.map(v=>{const i=Math.round(v);return sg(Math.max(b[i-1]??-9,b[i]??-9,b[i+1]??-9))}),av=i=>{const a=Math.max(0,Math.min(n-W,i-W/2));let s=0;for(let j=a;j<a+W;j++)s+=p[j];return s/W};
  const m=q.map((_,i)=>av(i)),o=[];let i=0;while(i<n){if(m[i]>=.4){i++;continue}let a=i,z=i;while(a>0&&m[a-1]<.65)a--;while(z<n&&m[z]<.65)z++;
    // 端は、拍の反応が続き始める所まで寄せる
    while(a<z&&p[a]>.6)a++;while(z>a&&p[z-1]>.6)z--;if(z-a>=12)o.push([a,z]);i=Math.max(z,i+1);while(i<n&&m[i]<.65)i++}
  const r=[];for(const x of o){const l=r[r.length-1];if(l&&x[0]-l[1]<24)l[1]=x[1];else r.push(x)}if(r.length&&r[0][0]<8)r[0][0]=0;if(r.length&&n-r[r.length-1][1]<8)r[r.length-1][1]=n;return r}
// 1拍目が2拍ずれた状態が何小節もはっきり続く所は、そこに2拍だけの小節があるとみて数え直す。g：頭の確からしさ（目印を足す前）
function half(r,g,n,c={}){const A=c.a??5,K=c.k??6,R=[...r];const at=i=>i>=0&&i<n?Math.max(-12,Math.min(12,g[i])):-3;let guard=0;
  while(guard++<12){let best=null;const L=R.length,df=R.map((x,i)=>at(x+2)-at(x));
    // ずらしたほうが得な区間で、いちばん得な所（1小節ごとに A より大きく勝っている分を足す）
    let s=0,a=0;for(let i=0;i<L;i++){const ok=(R[i+1]??R[i]+4)-R[i]===4||i===L-1;if(!ok){s=0;a=i+1;continue}const v=df[i]-A;if(s<=0){s=0;a=i}s+=v;if(i-a+1>=K&&s>(c.m??0)&&(!best||s>best.s))best={s,a,z:i}}
    if(!best)break;for(let i=best.a;i<=best.z;i++)R[i]+=2;
    const o=[];for(const x of R)if(x<n&&(!o.length||x>o[o.length-1]))o.push(x);R.length=0;R.push(...o);
    // 手前に空いた6拍は、4拍＋2拍に分ける
    const q=[];R.forEach((x,i)=>{if(i&&x-R[i-1]===6){const p=R[i-1]+4,p2=R[i-1]+2;q.push(at(p)>=at(p2)?p:p2)}q.push(x)});R.length=0;R.push(...q)}
  return R}
/* 打音。分けたドラムと曲全体の2枚を重ねて、1回で8種類を読む */
let ver='';const stamp=b=>{const u=new Uint8Array(b);let h=u.length;for(let i=0;i<u.length;i+=61)h=(h*31+u[i])>>>0;return h.toString(36)};
async function hits(s,dL,dR,L,R,on,bt){
  const bk=bank(HT,44100,2048,250,30,22050,true),img=(A,B)=>{const n=A.length,f0=Math.fround;
      // 大きい所の強さをそろえる
      const e=new Float32Array(Math.ceil(n/16));let j=0;for(let i=0;i<n;i+=16){const v=f0((A[i]+B[i])/65536);e[j++]=v*v}e.sort();let m=0;const q=Math.max(1,Math.ceil(e.length/10));for(let i=e.length-q;i<e.length;i++)m+=e[i];const g=.1/(Math.sqrt(m/q)+1e-6);const x=lazy(n,(o,a,z)=>{for(let i=a;i<z;i++)o[i-a]=f0((A[i]+B[i])/65536)*g});
      const{o,T}=mel(x,2048,512,bk,2,1,false);let mx=-200;for(let i=0;i<o.length;i++){o[i]=10*Math.log10(Math.max(1e-10,o[i]));if(o[i]>mx)mx=o[i]}
      // 学習のときと同じ256段階にして、記憶を4分の1に
      const u=new Uint8Array(o.length);for(let i=0;i<o.length;i++)u[i]=Math.max(0,(o[i]-mx+80)*3.1875);return{u,mx,T}};
  const a=img(dL,dR);on(.08);const b=img(L,R);on(.16);const T=Math.min(a.T,b.T),P=new Float32Array(T*8),V=new Float32Array(T*8),C=1000,Q=60;
  for(let p=0;p<T;p+=C-2*Q){const f=Math.max(0,p-Q),z=Math.min(T,f+C),N=z-f,r=await step('k'+ver+'_'+p,()=>{const x=new Float32Array(2*N*250);[a,b].forEach((m,c)=>{for(let i=0,j=f*250,k=c*N*250;i<N*250;i++)x[k+i]=m.u[j+i]/3.1875+m.mx-80});return s.run({x:new ort.Tensor('float32',x,[1,2,N,250])})});
    for(let t=p;t<(z===T?T:z-Q);t++)for(let c=0;c<8;c++){P[t*8+c]=r.on[(t-f)*8+c];V[t*8+c]=r.vel[(t-f)*8+c]}on(.16+.84*z/T);if(z===T)break}
  let hd=null;
  // 曲全体の打音が出そろったので、2拍4拍のスネアを目印に拍をもう一度確かめる
  if(last){const at=(c,th)=>{const r=[];for(let i=2;i<T-2;i++){const v=P[i*8+c];if(v>th&&v>=P[i*8-8+c]&&v>=P[i*8+8+c]&&(!r.length||i*512/44100-r[r.length-1]>.05))r.push(i*512/44100)}return r},S0=at(1,.6),K0=at(0,.6),f=finish(last.b,last.d,level(last.q0,last.b,six(S0,K0)),{sn:S0,kd:K0});post('beats',{b:f});bt=f.t;hd=f.h}
  return crash(feet(hand(notes(P,V,T,bt,high(dL,dR)),P,T,{b:3.5,k:.7,nf:1}),P,T,bt||[],hd,{c:.25}),P,T)}
// 左足のハイハット：ドラマーが実際に踏む型（2・4拍／4拍全部／裏拍／1・3拍）に当てはまる分だけ残す。ライドと一緒に8分が全部出るのは聞き違い
function feet(o,P,T,bt,hd,c={}){const C0=c.c??.15,I0=c.i??.35,F0=c.f??.4,W=c.w??8,n=bt.length;if(n<8)return o;const top=t=>{const i=Math.round(t*44100/512);let m=0;for(let d=-3;d<=3;d++)if(i+d>=0&&i+d<T)m=Math.max(m,P[(i+d)*8+5]);return m};
  const no=new Int8Array(n);let k=0;for(let i=0;i<n;i++){if(hd&&hd[i])k=0;no[i]=k%4;k++}
  const a=[],b=[];for(let i=0;i<n;i++){a.push(top(bt[i]));b.push(top(i+1<n?(bt[i]+bt[i+1])/2:bt[i]+.3))}
  const TY=[[0,1,0,1,0,0,0,0],[1,1,1,1,0,0,0,0],[0,0,0,0,1,1,1,1],[1,0,1,0,0,0,0,0]],pat=[];
  for(let i=0;i<n;i++){const s=new Float64Array(8),q=new Float64Array(8);for(let j=Math.max(0,i-W);j<Math.min(n,i+W);j++){s[no[j]]+=a[j];q[no[j]]++;s[4+no[j]]+=b[j];q[4+no[j]]++}
    let bs=0,bi=-1;TY.forEach((t,y)=>{let u=0,uc=0,v=0,vc=0,mn=1;for(let z=0;z<8;z++){if(!q[z])continue;const m=s[z]/q[z];if(t[z]){u+=m;uc++;mn=Math.min(mn,m)}else{v+=m;vc++}}if(!uc||!vc)return;u/=uc;v/=vc;const d=u-v;if(u>=I0&&d>=C0&&mn>=I0*.7&&d>bs){bs=d;bi=y}});pat.push(bi)}
  const ok=t=>{let l=0,h=n-1;while(l<h){const m=l+h+1>>1;bt[m]<=t+.001?l=m:h=m-1}const g=(bt[l+1]??bt[l]+.5)-bt[l],x=(t-bt[l])/g;let i=l,z;if(x<.25)z=no[l];else if(x<.75)z=4+no[l];else{i=Math.min(n-1,l+1);z=no[i]}const p=pat[i],e=Math.abs(t-(z<4?bt[i]:bt[l]+g/2));return p<0?-1:TY[p][z]&&e<Math.max(.06,g*.18)?1:0};
  const near=(t,f)=>o.some(q=>f(q)&&Math.abs(q[0]-t)<.045),r=o.filter(q=>{if(q[1]!==6)return 1;const v=ok(q[0]);return v===1||v<0&&!near(q[0],z=>z[1]===3||z[1]===4)});
  // 型に合う所で、足が鳴っているのに書かれていない分を足す（手がハイハットにいる所は除く）
  for(let i=0;i<n;i++)for(const h of[0,1]){const p=pat[i],z=h*4+no[i];if(p<0||!TY[p][z]||(h?b[i]:a[i])<F0)continue;const t=h?(i+1<n?(bt[i]+bt[i+1])/2:bt[i]+.3):bt[i];if(r.some(q=>q[1]===6&&Math.abs(q[0]-t)<.08))continue;let hh=0,rd=0;for(const q of o){if(q[0]>t+2)break;if(q[0]>t-2){if(q[1]===3)hh++;else if(q[1]===4)rd++}}if(rd<hh*1.5||rd<3)continue;const f=Math.round(t*44100/512);let bi=f;for(let d=-4;d<=4;d++)if((P[(f+d)*8+5]||0)>(P[bi*8+5]||0))bi=f+d;r.push([+(bi*512/44100).toFixed(3),6,.5,+(P[bi*8+5]||0).toFixed(2)])}
  return r.sort((x,y)=>x[0]-y[0])}
// クラッシュ：バスドラかスネアと同時で、流れの中で単発の「開いたハット・ライド」は、クラッシュの確からしさがあればクラッシュにする
function crash(o,P,T){const top=t=>{const i=Math.round(t*44100/512);let m=0;for(let d=-3;d<=3;d++)if(i+d>=0&&i+d<T)m=Math.max(m,P[(i+d)*8+7]);return m},K=o.filter(q=>q[1]<2).map(q=>q[0]),C=o.filter(q=>q[1]===5).map(q=>q[0]);
  return o.map(q=>{if(!(q[1]===4||q[1]===3&&q[4])||top(q[0])<.35||!K.some(t=>Math.abs(t-q[0])<.04)||C.some(t=>Math.abs(t-q[0])<.35))return q;let n=0;for(const z of o)if(z!==q&&z[1]===q[1]&&!!z[4]===!!q[4]&&Math.abs(z[0]-q[0])<1.2)n++;return n>2?q:[q[0],5,q[2],q[3]]})}
// 右手はハイハットかライドか：前後の流れ（±w秒の確からしさ）と、足のハイハットが規則的に踏まれているかで決める
function hand(o,P,T,c={}){const w=c.w??4,b=c.b??2,k0=c.k??.5,lg=x=>Math.log(Math.max(.01,Math.min(.99,x))/(1-Math.max(.01,Math.min(.99,x)))),top=(i,ch)=>{let m=0;for(let d=-3;d<=3;d++)if(i+d>=0&&i+d<T)m=Math.max(m,P[(i+d)*8+ch]);return m};
  const fi=[];for(let i=3;i<T-3;i++){const v=P[i*8+5];if(v>(c.f??.5)&&v>=P[i*8-3]&&v>=P[i*8+13]&&(!fi.length||i-fi[fi.length-1]>5))fi.push(i)}const ft=fi.map(i=>i*512/44100),e=o.filter(q=>(q[1]===3&&!q[4])||q[1]===4),L=e.map(q=>{const i=Math.round(q[0]*44100/512);return Math.max(-4,Math.min(4,lg(top(i,6))-lg(top(i,3))))});let a=0,z=0,s=0,fa=0,fz=0;const O=new Map(),RG=[];
  e.forEach((q,i)=>{while(z<e.length&&e[z][0]<=q[0]+w)s+=L[z++];while(e[a][0]<q[0]-w)s-=L[a++];while(fz<ft.length&&ft[fz]<=q[0]+w)fz++;while(fa<fz&&ft[fa]<q[0]-w)fa++;const n=fz-fa;let rg=0;if(n>=5){const g=[];for(let j=fa+1;j<fz;j++)g.push(ft[j]-ft[j-1]);g.sort((x,y)=>x-y);const m=g[g.length>>1];rg=g.filter(x=>Math.abs(x/m-Math.round(x/m))<.15&&x>m*.7).length>=g.length*.75?1:0}
    RG.push(rg);const m=s/(z-a)+(rg?b:0),v=m*(1-k0)*2+L[i]*k0;if(z-a>=(c.n??8)&&Math.abs(m)>(c.t??.3)){const r=v>0;if(r!==(q[1]===4))O.set(q,r?4:3)}});
  const r=o.map(q=>O.has(q)?[q[0],O.get(q),q[2],q[3]]:q);if(c.nf)return r;
  // 手がライドにいて、足が規則的な所：足のハイハットを書き足す（手のハイハットと取り違えた分は足に直す）
  const rd=r.filter(q=>q[1]===4),h=r.filter(q=>q[1]===3||q[1]===6),nr=(L,t,d)=>L.find(q=>Math.abs(q[0]-t)<d),G=e.map(q=>q[0]);
  fi.forEach((i,k)=>{const t=ft[k];let j=0;while(j<G.length-1&&G[j]<t)j++;if(!RG[j])return;const n=rd.filter(q=>Math.abs(q[0]-t)<w).length,m=r.filter(q=>q[1]===3&&Math.abs(q[0]-t)<w).length;if(n<m*1.5||n<4)return;const x=nr(h,t,.045);if(x){if(x[1]===3&&P[i*8+5]>P[i*8+3])x[1]=6;return}r.push([+t.toFixed(3),6,.5,+P[i*8+5].toFixed(2)])});
  return r.sort((x,y)=>x[0]-y[0])}

/*NOTES*/
// 種類ごとの「打った」とみなす確からしさ。V0〜V7は、これより弱い音を捨てる境目（ほかの楽器の音をタムとまちがえるのを防ぐ）。ここだけ直せばよい（tune.js が書き換える）
const TH={AH:0.85,RF:2.8,F2:0.2,KD:0.65,SD:0.72,TT:0.7,HH:0.68,OP:0.75,FT:0.65,RD:0.5,CR:0.8,CL:0.65,CS:-9,OS:-9,RN:3,RS:0.5,FN:3,flow:2,V0:0.3,V1:0,V2:0,V6:0,V7:0,TD:0.08,TN:14,TS:0};
/* 確からしさ → 音符 [秒, 種類, 強さ, 確率, 開なら1] */
function notes(P,V,T,bt,hz,H=TH){
  const col=f=>{const x=new Float32Array(T);for(let t=0;t<T;t++)x[t]=f(t*8);return x},K=c=>col(i=>P[i+c]),pk=(X,th)=>{const r=[];for(let i=0;i<T;i++){const v=X[i];if(v<=th)continue;let m=true;for(let k=-3;k<=3;k++)if(i+k>=0&&i+k<T&&X[i+k]>v){m=false;break}if(m&&(!r.length||i-r[r.length-1]>3))r.push(i)}return r},
    top=(c,i)=>{let m=0;for(let k=-3;k<=3;k++)if(i+k>=0&&i+k<T)m=Math.max(m,P[(i+k)*8+c]);return m},ps=(c,th)=>pk(K(c),th).filter(i=>V[i*8+c]>=(H['V'+c]||0)),near=(l,i,w=4)=>l.some(j=>Math.abs(i-j)<=w),cnt=(l,i,w)=>l.filter(j=>j!==i&&Math.abs(i-j)<=w).length,
    sus=(i,x,y)=>{const t=i*512/44100;return hz.lev(t,x,y)-hz.pk(t)}; // 叩いた瞬間とくらべた、あとの響き（6kHzより上、dB）
  // クラッシュ：確からしさが低めでも長く響いていれば採る。ライド：続けて刻んでいる所だけ
  const tq=pk(K(2),.45),cr=ps(7,Math.min(H.CL,H.CR)).filter(i=>top(7,i)>H.CR||sus(i,.25,.3)>H.CS),r0=ps(6,H.RD),rd=r0.filter(i=>!near(cr,i)&&cnt(r0,i,172)>=H.RN),o=[],put=(l,k,c,op)=>l.forEach(i=>{const q=[+(i*512/44100).toFixed(3),k,+Math.max(0,Math.min(1,V[i*8+c])).toFixed(2),+top(c,i).toFixed(2)];if(op)q[4]=1;o.push(q)});
  // 手のハイハット（閉・開）は1本の流れとして拾い、そのあと開け閉めを決める
  const ua=pk(col(i=>1-(1-P[i+3])*(1-P[i+4])*(1-P[i+5])),.45),flow=i=>cnt(ua,i,345)<8*(H.RF||3),X=new Float32Array(T);for(let t=0;t<T;t++){let v=Math.max(P[t*8+3]/H.HH,P[t*8+4]/H.OP);if(H.AH){const u=1-(1-P[t*8+3])*(1-P[t*8+4])*(1-P[t*8+5]);if(u>.05&&!flow(t))v=Math.max(v,u/H.AH)}X[t]=Math.min(1,v*.28)}const h8=i=>{const t=i*512/44100;let l=0,h=bt.length-1;if(t<bt[0]||t>=bt[h])return false;while(h-l>1){const m=l+h>>1;bt[m]<=t?l=m:h=m}const f=(t-bt[l])/(bt[h]-bt[l])*2;return Math.abs(f-Math.round(f))<.17},hh=(H.flow&&bt&&bt.length>8?H.flow>1?[...new Set([...pk(X,.28),...hats(X,T,bt).filter(i=>!flow(i)&&X[i]>(H.F2||.1)&&h8(i))])].sort((x,y)=>x-y).filter((i,k,l)=>!k||i-l[k-1]>3):hats(X,T,bt):pk(X,.28)).filter(i=>!near(cr,i)&&!(near(rd,i)&&top(6,i)/H.RD>Math.max(top(3,i)/H.HH,top(4,i)/H.OP)));
  const op=hh.filter(i=>top(4,i)>H.OP&&top(4,i)/H.OP>top(3,i)/H.HH&&sus(i,.09,.12)>H.OS),ft=pk(K(5),H.FT),f2=ft.filter(i=>!near(hh,i)||(!H.AH||flow(i))&&top(5,i)/H.FT>Math.max(top(3,i)/H.HH,top(4,i)/H.OP)),h2=hh.filter(i=>!near(f2,i));
  put(ps(0,H.KD),0,0);put(ps(1,H.SD),1,1);put(ps(2,H.TT).filter(i=>{if(!H.TD)return true;const n=cnt(tq,i,862),p=top(2,i),r=Math.max(top(1,i),top(0,i));return p>H.TT+H.TD*Math.max(0,n-H.TN)/10+H.TS*Math.max(0,r-.5)}),2,2);put(h2.filter(i=>!op.includes(i)),3,3);put(h2.filter(i=>op.includes(i)),3,4,1);put(rd.filter(i=>!near(h2,i)),4,6);put(cr,5,7);put(f2.filter(i=>!H.AH||flow(i)),6,5);if(H.AH)put(f2.filter(i=>!flow(i)&&!near(cr,i)&&!near(rd,i)),3,5);
  o.sort((x,y)=>x[0]-y[0]);
  // まわり（前後3秒）の流れと合わせる：少しだけ混じったライドはハイハットに、ぽつんと出た足のハイハットは捨てる
  const W=o.filter(q=>q[1]===4||q[1]===3).map(q=>[q[0],q[1]]),F=o.filter(q=>q[1]===6).map(q=>q[0]);
  return o.filter(q=>{if(q[1]===4&&H.RS){let r=0,n=0;for(const[t,k]of W)if(Math.abs(t-q[0])<3){n++;if(k===4)r++}if(r/n<H.RS)q[1]=3}else if(q[1]===6&&H.FN&&F.filter(t=>Math.abs(t-q[0])<4).length<=H.FN)return false;return true})}
/* ハイハット：まわりの刻み（前後の半拍・1拍・1小節）と見比べて、弱い音は拾い、流れに合わない音は捨てる */
function hats(X,T,b){const hop=512/44100,c=[];for(let i=0;i<T;i++){const v=X[i];if(v<=.03)continue;let m=true;for(let k=-3;k<=3;k++)if(i+k>=0&&i+k<T&&X[i+k]>v){m=false;break}if(m&&(!c.length||i-c[c.length-1]>3))c.push(i)}
  if(!b||b.length<9)return c.filter(i=>X[i]>.28);
  const d=b.slice(1).map((x,i)=>x-b[i]).sort((x,y)=>x-y),md=d[d.length>>1],N=b.length-1,f=t=>{if(t<=b[0])return(t-b[0])/md;if(t>=b[N])return N+(t-b[N])/md;let l=0,h=N;while(h-l>1){const m=l+h>>1;b[m]<=t?l=m:h=m}return l+(t-b[l])/(b[h]-b[l])},g=x=>x<0?b[0]+x*md:x>=N?b[N]+(x-N)*md:(i=>b[i]+(b[i+1]-b[i])*(x-i))(Math.floor(x)),
    at=(t,w)=>{const i=Math.round(t/hop);let m=0;for(let k=-w;k<=w;k++)if(i+k>=0&&i+k<T)m=Math.max(m,X[i+k]);return m};
  const o=c.filter(i=>{const x=f(i*hop);let m=0,n=0;for(const s of[-8,-4,-2,-1,-.5,.5,1,2,4,8]){const t=g(x+s);if(t<0||t>=T*hop)continue;m+=Math.log(Math.max(.02,Math.min(.5,at(t,2))));n++}return Math.log(X[i])+(n?1.5*(m/n-Math.log(.2)):0)>Math.log(.11)});
  return o}
/* 6kHzより上の強さ（10msごと、dB） */
let hiC=null;function high(L,R){if(hiC)return hiC;const bq=(f,Q)=>{const w=2*Math.PI*f/44100,c=Math.cos(w),a=Math.sin(w)/2/Q,g=1+a;return[(1+c)/2/g,-(1+c)/g,(1+c)/2/g,-2*c/g,(1-a)/g,0,0]},st=(q,x)=>{const y=q[0]*x+q[5];q[5]=q[1]*x-q[3]*y+q[6];q[6]=q[2]*x-q[4]*y;return y},a=bq(6000,.5412),b=bq(6000,1.3066),m=Math.floor(L.length/441),e=new Float32Array(m);
  for(let i=0;i<m;i++){let v=0;for(let j=i*441,z=j+441;j<z;j++){const y=st(b,st(a,(L[j]+R[j])/65536));v+=y*y}e[i]=20*Math.log10(Math.sqrt(v/441)+1e-6)}
  const ref=e.slice().sort()[Math.floor(m*.95)]||0,pk=t=>{const k=Math.round(t*100);let v=-120;for(let j=Math.max(0,k-2);j<k+4&&j<m;j++)v=Math.max(v,e[j]);return v},lev=(t,x,y)=>{const i=Math.round((t+x)*100),j=Math.round((t+y)*100);if(j>=m)return-100;let v=0;for(let k=i;k<j;k++)v+=e[k];return v/(j-i)};return hiC={ref,pk,lev}}
onmessage=async e=>{const d=e.data;have=d.have||{};try{
  let b=null,h=null;const nb=d.beat?.5:0;
  last=null;if(d.beat){const s=await open1(d.wasm.slice(0),d.beat);b=await beats(s,d.L,d.R,v=>post('run',{v:v*(d.hits?.6:1)}));try{await s.release()}catch{}post('beats',{b})}
  if(d.hits){ver=stamp(d.hits);const s=await open1(d.wasm.slice(0),d.hits);h=await hits(s,d.dL,d.dR,d.L,d.R,v=>post('run',{v:d.beat?.6+v*.4:v}),b?b.t:d.bt);post('hits',{h})}
  post('done',{})}catch(x){post('error',{v:String(x&&x.message||x)})}};
post('ready',{});
