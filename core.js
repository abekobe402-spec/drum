// ドラム分離の本体。画面側・裏側（Worker）のどちらからでも呼べる
import * as ort from './ort17.js';
const N=4096,H=1024,F=640,T=512,M=32;
const win=new Float32Array(N).map((_,i)=>.5-.5*Math.cos(2*Math.PI*i/N));
const rev=new Uint16Array(N),cs=new Float32Array(N/2),sn=new Float32Array(N/2);
for(let i=0;i<N;i++){let r=0;for(let b=0;b<12;b++)if(i>>b&1)r|=1<<(11-b);rev[i]=r}
for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=Math.sin(2*Math.PI*i/N)}
function fft(a,b,inv){
  for(let i=0;i<N;i++){const r=rev[i];if(r>i){let t=a[i];a[i]=a[r];a[r]=t;t=b[i];b[i]=b[r];b[r]=t}}
  for(let s=2;s<=N;s*=2){const h=s/2,st=N/s;
    for(let i=0;i<N;i+=s)for(let j=0;j<h;j++){
      const c=cs[j*st],d=inv?sn[j*st]:-sn[j*st],p=i+j,q=p+h,x=a[q]*c-b[q]*d,y=a[q]*d+b[q]*c;
      a[q]=a[p]-x;b[q]=b[p]-y;a[p]+=x;b[p]+=y}}
}
// AIに渡すのは約6.9kHzまで。計算が約4割減り、それより上は近くの割合で補う
const TOP=420;
export const NETS={two:1,five:5};
let ready=false;
async function open1(wasm,model){
  const g=globalThis,old=g.fetch;
  // 計算エンジンは画面側で読み込み済みのものを渡す（iPhoneで動く、共有メモリを使わない版）
  if(!ready)g.fetch=(u,...r)=>String(u&&u.url||u).includes('ort-wasm')?Promise.resolve(new Response(wasm,{headers:{'content-type':'application/wasm'}})):old.call(g,u,...r);
  try{
    ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;ort.env.wasm.simd=true;ort.env.wasm.wasmPaths=new URL('./',import.meta.url).href;
    const b=new Uint8Array(model);let n=0;for(let k=b.length-200;k<b.length-2;k++)if(b[k]===8&&b[k+1]===128&&b[k+2]===8){b[k+2]=F>>7;n++}
    if(n!==1)throw new Error('部品の形が違います '+n);
    const s=await ort.InferenceSession.create(b,{executionProviders:['wasm']});ready=true;return s;
  }finally{g.fetch=old}
}
// 1人ぶんの計算係。models: [{j,buf}]
export async function makeRunner(wasm,models){
  const m={};for(const x of models){m[x.j]=await open1(wasm,x.buf);x.buf=null}
  return async(j,x)=>{const r=await m[j].run({x:new ort.Tensor('float32',x,[1,2,T,F])});return r.m.data.slice()};
}
// run(j,x): j番目のAIに計算させる関数。ahead: 同時に進めるかたまりの数
// mode two: ドラムだけを返す（伴奏は元の音から引いて作る）
// mode five: 歌・ドラム・ベース・ピアノを返す（その他は元の音から引いて作る）
// from: 何番目のかたまりから書き出すか（途中からの再開用）。emit(番号,位置,[音…]) で、できた分から順に渡す
export async function separate(mode,L,R,on,run,ahead,from,emit){
  const five=mode==='five',NN=NETS[mode],K=five?4:1,len=L.length,frames=Math.ceil((len+N)/H)+1,step=T-2*M,t0=performance.now();
  const ac=Array.from({length:K*2},()=>new Float32Array(T*H+N)),A=new Float32Array(N),B=new Float32Array(N),pool=[];
  const chunks=Math.ceil(frames/step),total=chunks*NN,c0=Math.max(0,Math.min(from,chunks)-1),v0=c0/chunks;let cnt=c0*NN,base=c0*step; // acの先頭が指すフレーム番号
  const prep=f=>{
    const z=pool.pop()||{re:Array.from({length:T},()=>new Float32Array(N)),im:Array.from({length:T},()=>new Float32Array(N))},{re,im}=z,x=new Float32Array(2*T*F),s0=f-M; // 前後に余白をつけて継ぎ目を消す
    for(let t=0;t<T;t++){
      const a=re[t],b=im[t],fr=s0+t;
      if(fr<0||fr>=frames){a.fill(0);b.fill(0);continue}
      const p=fr*H-N;
      for(let i=0;i<N;i++){const k=p+i;if(k>=0&&k<len){a[i]=L[k]/32768*win[i];b[i]=R[k]/32768*win[i]}else a[i]=b[i]=0}
      fft(a,b,false);
      for(let k=0;k<F;k++){const q=(N-k)&(N-1);
        const lr=(a[k]+a[q])/2,li=(b[k]-b[q])/2,rr=(b[k]+b[q])/2,ri=(a[q]-a[k])/2;
        x[t*F+k]=Math.hypot(lr,li);x[(T+t)*F+k]=Math.hypot(rr,ri)}
    }
    z.f=f;z.ms=Promise.all(Array.from({length:NN},(_,j)=>run(j,x).then(m=>{cnt++;on('run',Math.min(1,cnt/total),(performance.now()-t0)/1000,v0);return m})));z.ms.catch(()=>{});
    return z;
  };
  const q=[];let nf=c0*step; // 前のかたまりの余韻が要るので、1つ手前から計算し直す
  if(from<chunks)for(let f=c0*step;f<frames;f+=step){
    while(q.length<ahead&&nf<frames){q.push(prep(nf));nf+=step;await new Promise(r=>setTimeout(r))}
    const z=q.shift(),{re,im}=z,ms=await z.ms,s0=f-M;
    if(five){const dm=ms[1],o4=[ms[0],ms[2],ms[3],ms[4]]; // ドラムは専用のAIで先に決め、残りを4つで分け合う（合計は元の音と同じ）
      for(let i=0,n=dm.length;i<n;i++){
        let m=-Infinity,s=0;for(const v of o4)if(v[i]>m)m=v[i];
        for(const v of o4)s+=v[i]=Math.exp(v[i]-m);const g=(1-dm[i])/s;for(const v of o4)v[i]*=g}}
    for(let j=0;j<K;j++){const m=ms[j],oL=ac[j*2],oR=ac[j*2+1];
      for(let t=M;t<T-M;t++){
        const fr=s0+t;if(fr>=frames)break;
        const a=re[t],b=im[t],ml=t*F,mr=(T+t)*F;let hl=0,hr=0;
        for(let k=TOP;k<F;k++){hl+=m[ml+k];hr+=m[mr+k]}hl/=F-TOP;hr/=F-TOP;
        for(let k=0;k<=N/2;k++){const q=(N-k)&(N-1),gl=k<F?m[ml+k]:hl,gr=k<F?m[mr+k]:hr;
          const lr=(a[k]+a[q])/2*gl,li=(b[k]-b[q])/2*gl,rr=(b[k]+b[q])/2*gr,ri=(a[q]-a[k])/2*gr;
          A[k]=lr-ri;B[k]=li+rr;if(q!==k){A[q]=lr+ri;B[q]=rr-li}}
        fft(A,B,true);
        const o=(fr-base)*H,g=1/(1.5*N);
        for(let i=0;i<N;i++){const w=win[i]*g;oL[o+i]+=A[i]*w;oR[o+i]+=B[i]*w}
      }
    }
    // 確定した分を書き出して、残りを前へ詰める
    const done=step*H,p=base*H-N,i0=Math.max(0,-p),i1=Math.min(done,len-p);
    const w=Math.max(0,i1-i0),cs=ac.map(c=>{const o=new Int16Array(w);for(let i=0;i<w;i++)o[i]=Math.max(-1,Math.min(1,c[i0+i]))*32767;c.copyWithin(0,done);c.fill(0,c.length-done);return o});
    if(f/step>=from)emit(f/step,p+i0,cs);
    base+=step;pool.push(z);
    await new Promise(r=>setTimeout(r));
  }
}
