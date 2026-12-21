// Topic 3 — Deep learning.
// Neural networks from one neuron to the intuition behind depth, with a hand-built autograd, live labs and verified code.
import {css,col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ================= shared helpers (private to this topic) ================= */
const rng=seed=>{let a=(seed>>>0)||1;return()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}};
const gauss=r=>Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r());
const rgb=(()=>{let c2;return s=>{c2=c2||document.createElement('canvas');c2.width=c2.height=1;const g=c2.getContext('2d',{willReadFrequently:true});g.clearRect(0,0,1,1);g.fillStyle=s;g.fillRect(0,0,1,1);const d=g.getImageData(0,0,1,1).data;return[d[0],d[1],d[2]]}})();
const mix3=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t];
const setv=(root,id,v)=>{const e=root.querySelector('#'+id);e.value=v;root.querySelector('#'+id+'v').textContent=(+v).toFixed(2).replace(/\.?0+$/,'')};
const sel=(id,label,opts,def)=>`<label>${label} <select id="${id}">${opts.map(o=>{const[v,t]=Array.isArray(o)?o:[o,o];return`<option value="${v}"${String(v)===String(def)?' selected':''}>${t}</option>`}).join('')}</select></label>`;
const frame=(root,fn)=>{let on=false,id=0;const loop=()=>{if(!on)return;if(!root.isConnected){on=false;return}fn();id=requestAnimationFrame(loop)};return{start(){if(!on){on=true;loop()}},stop(){on=false;cancelAnimationFrame(id)},get on(){return on}}};
const fmt=(v,d=3)=>!isFinite(v)?'∞':Math.abs(v)>=1e4||(Math.abs(v)<1e-3&&v!==0)?v.toExponential(2):v.toFixed(d);

/* ---- a small MLP engine used by several labs: dense layers, backprop by hand, SGD or Adam ---- */
const ACT={tanh:{f:Math.tanh,d:a=>1-a*a},relu:{f:z=>z>0?z:0,d:a=>a>0?1:0},sigmoid:{f:z=>1/(1+Math.exp(-z)),d:a=>a*(1-a)},linear:{f:z=>z,d:()=>1}};
class Net{
 constructor(sizes,act='tanh',seed=1,task='cls'){
  const r=rng(seed);Object.assign(this,{sz:sizes,A:ACT[act],task,L:sizes.length-1,t:0});this.W=[];this.b=[];
  for(let l=0;l<this.L;l++){const n=sizes[l],m=sizes[l+1],s=Math.sqrt((act==='relu'?2:1)/n);
   this.W.push(Float64Array.from({length:n*m},()=>gauss(r)*s));this.b.push(new Float64Array(m))}
  const z=a=>a.map(x=>new Float64Array(x.length));
  this.gW=z(this.W);this.gb=z(this.b);this.mW=z(this.W);this.mb=z(this.b);this.vW=z(this.W);this.vb=z(this.b)}
 fwd(x){const H=[Float64Array.from(x)];
  for(let l=0;l<this.L;l++){const n=this.sz[l],m=this.sz[l+1],W=this.W[l],b=this.b[l],a=H[l],o=new Float64Array(m);
   for(let j=0;j<m;j++){let s=b[j];for(let i=0;i<n;i++)s+=W[j*n+i]*a[i];o[j]=l<this.L-1?this.A.f(s):(this.task==='cls'?1/(1+Math.exp(-s)):s)}
   H.push(o)}
  this.H=H;return H[this.L][0]}
 acc(x,y){const p=this.fwd(x),H=this.H,e=1e-12;let d=new Float64Array([this.task==='cls'?p-y:2*(p-y)]);
  const loss=this.task==='cls'?-(y*Math.log(p+e)+(1-y)*Math.log(1-p+e)):(p-y)*(p-y);
  for(let l=this.L-1;l>=0;l--){const n=this.sz[l],m=this.sz[l+1],W=this.W[l],a=H[l],gW=this.gW[l],gb=this.gb[l],nd=new Float64Array(n);
   for(let j=0;j<m;j++){const dz=d[j];gb[j]+=dz;for(let i=0;i<n;i++){gW[j*n+i]+=dz*a[i];nd[i]+=dz*W[j*n+i]}}
   if(l>0)for(let i=0;i<n;i++)nd[i]*=this.A.d(a[i]);
   d=nd}
  return loss}
 zero(){this.gW.forEach(a=>a.fill(0));this.gb.forEach(a=>a.fill(0))}
 step(opt,lr,n){this.t++;const b1=.9,b2=.999,t=this.t;
  const upd=(P,G,M,V)=>{for(let l=0;l<P.length;l++){const p=P[l],g=G[l],m=M[l],v=V[l];for(let i=0;i<p.length;i++){const gi=g[i]/n;
   if(opt==='adam'){m[i]=b1*m[i]+(1-b1)*gi;v[i]=b2*v[i]+(1-b2)*gi*gi;p[i]-=lr*(m[i]/(1-b1**t))/(Math.sqrt(v[i]/(1-b2**t))+1e-8)}else p[i]-=lr*gi}}};
  upd(this.W,this.gW,this.mW,this.vW);upd(this.b,this.gb,this.mb,this.vb)}
 train(X,Y,idx,opt,lr,zero=true){if(zero)this.zero();let L=0;for(const i of idx)L+=this.acc(X[i],Y[i]);this.step(opt,lr,idx.length);return L/idx.length}
 eval(X,Y){let L=0,c=0;const e=1e-12;for(let i=0;i<X.length;i++){const p=this.fwd(X[i]),y=Y[i];
   if(this.task==='cls'){L-=y*Math.log(p+e)+(1-y)*Math.log(1-p+e);c+=(p>.5)===(y>.5)?1:0}else L+=(p-y)*(p-y)}
  return{loss:L/X.length,acc:c/X.length}}
}
/* 2-D toy datasets on [-1,1]²; labels 0/1 */
function makeData(kind,n,noise,seed){const r=rng(seed),X=[],Y=[];
 for(let i=0;i<n;i++){let x,y,c=i%2;
  if(kind==='circle'){const t=r()*6.2832,rad=c?.05+r()*.45:.7+r()*.28;x=rad*Math.cos(t);y=rad*Math.sin(t)}
  else if(kind==='xor'){const sx=r()<.5?-1:1;x=sx*(.22+.78*r());y=sx*(c?1:-1)*(.22+.78*r())}
  else if(kind==='gauss'){x=(c?.45:-.45)+gauss(r)*.22;y=(c?.4:-.4)+gauss(r)*.22}
  else if(kind==='moons'){const t=r()*Math.PI;if(c){x=.55*Math.cos(t)-.25;y=.55*Math.sin(t)-.12}else{x=.55*Math.cos(t)+.25;y=-.55*Math.sin(t)+.12}}
  else{const t=Math.sqrt(r()),a=t*3.4*Math.PI+c*Math.PI;x=.95*t*Math.cos(a);y=.95*t*Math.sin(a)}
  x+=gauss(r)*noise*.12;y+=gauss(r)*noise*.12;X.push([Math.max(-1.05,Math.min(1.05,x)),Math.max(-1.05,Math.min(1.05,y))]);Y.push(c)}
 return{X,Y}}
const FEAT=[['x',(x,y)=>x],['y',(x,y)=>y],['x²',(x,y)=>x*x],['y²',(x,y)=>y*y],['xy',(x,y)=>x*y]];

const labs={};

/* ---------- section 0: one neuron = one straight line ---------- */
labs.neuron={html:`<div class="lab"><h3>Lab · One neuron draws one straight line</h3><p class="hint">A neuron computes <b>z = w₁·x₁ + w₂·x₂ + b</b> and answers 1 when z &gt; 0, otherwise 0. The <b class="c-red">red line</b> is where z = 0; its normal arrow is the weight vector. Drag the sliders, or press <i>Run one epoch</i> to let the perceptron learning rule nudge the weights after every mistake. Switch the task to XOR and try to get 4/4: no straight line can.</p><canvas></canvas>
<div class="ctl">${sel('g','task',[['and','AND'],['or','OR'],['nand','NAND'],['xor','XOR']],'and')}${slider('w1','w₁',-3,3,.1,1)}${slider('w2','w₂',-3,3,.1,1)}${slider('b','bias b',-4,4,.1,-1.5)}</div>
<div class="ctl"><button id="ep">Run one epoch</button><button class="ghost" id="rs">Reset weights to 0</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,330),G={and:[0,0,0,1],or:[0,1,1,1],nand:[1,1,1,0],xor:[0,1,1,0]},PTS=[[0,0],[0,1],[1,0],[1,1]];
 const g=()=>G[root.querySelector('#g').value],w=()=>[val(root,'w1'),val(root,'w2'),val(root,'b')];
 const S=300,px=u=>16+(u+.4)/1.8*S,py=v=>S+16-(v+.4)/1.8*S;
 function draw(){const c=col(),[w1,w2,b]=w(),T=g();x.clearRect(0,0,x.W,x.H);
  for(let i=0;i<30;i++)for(let j=0;j<30;j++){const u=-.4+(i+.5)/30*1.8,v=-.4+(j+.5)/30*1.8;x.fillStyle=alpha(w1*u+w2*v+b>0?c.org:c.acc,.16);x.fillRect(16+i*S/30,16+(29-j)*S/30,S/30+.6,S/30+.6)}
  line(x,px(-.4),py(0),px(1.4),py(0),c.axis);line(x,px(0),py(-.4),px(0),py(1.4),c.axis);
  const L=Math.hypot(w1,w2);
  if(L>1e-6){const pts=[];[[-.4,null],[1.4,null]].forEach(([u])=>{if(Math.abs(w2)>1e-6)pts.push([u,-(w1*u+b)/w2])});
   if(Math.abs(w2)>1e-6)line(x,px(pts[0][0]),py(pts[0][1]),px(pts[1][0]),py(pts[1][1]),c.red,3);else line(x,px(-b/w1),py(-.4),px(-b/w1),py(1.4),c.red,3);
   const n=[w1/L,w2/L],mid=Math.abs(w2)>1e-6?[.5,-(w1*.5+b)/w2]:[-b/w1,.5];if(isFinite(mid[1]))arrow(x,px(mid[0]),py(mid[1]),px(mid[0]+n[0]*.3),py(mid[1]+n[1]*.3),c.red,2)}
  let ok=0;PTS.forEach((p,i)=>{const z=w1*p[0]+w2*p[1]+b,out=z>0?1:0,good=out===T[i];ok+=good;
   dot(x,px(p[0]),py(p[1]),13,T[i]?c.org:c.acc);x.lineWidth=3;x.strokeStyle=good?c.grn:c.red;x.beginPath();x.arc(px(p[0]),py(p[1]),16,0,7);x.stroke();
   txt(x,String(T[i]),px(p[0])-4,py(p[1])+5,'#fff','bold 14px sans-serif')});
  txt(x,'x₁ →',px(1.4)-34,py(0)-8,c.mut);txt(x,'x₂ ↑',px(0)+8,py(1.4)+10,c.mut);
  const X0=352;txt(x,'x₁  x₂ │    z     out  target',X0,34,c.mut,'12px ui-monospace,Menlo,monospace');
  PTS.forEach((p,i)=>{const z=w1*p[0]+w2*p[1]+b,out=z>0?1:0,good=out===T[i],y0=66+i*34;
   txt(x,`${p[0]}   ${p[1]}  │ ${z.toFixed(1).padStart(5)}    ${out}      ${T[i]}   ${good?'✓':'✗'}`,X0,y0,good?c.txt:c.red,'14px ui-monospace,Menlo,monospace')});
  txt(x,`z = ${w1.toFixed(1)}·x₁ + ${w2.toFixed(1)}·x₂ + ${b.toFixed(1)}`,X0,224,c.acc,'bold 14px ui-monospace,Menlo,monospace');
  txt(x,`${ok} / 4 correct`,X0,256,ok===4?c.grn:c.org,'bold 18px sans-serif');
  if(root.querySelector('#g').value==='xor'&&ok<4)txt(x,'no line separates XOR',X0,284,c.mut,'13px sans-serif');
  read(root,`<span class="${ok===4?'c-grn':'c-org'}">${ok}/4 correct</span><span>line: ${w1.toFixed(1)}x₁ + ${w2.toFixed(1)}x₂ + ${b.toFixed(1)} = 0</span><span>shaded <b class="c-org">orange</b> side → output 1, <b class="c-acc">teal</b> side → output 0</span>`)}
 bind(root,draw);root.querySelector('#g').onchange=draw;
 root.querySelector('#ep').onclick=()=>{let[w1,w2,b]=w();const T=g();PTS.forEach((p,i)=>{const e=T[i]-((w1*p[0]+w2*p[1]+b)>0?1:0);if(e){w1+=e*p[0];w2+=e*p[1];b+=e}});
  setv(root,'w1',Math.max(-3,Math.min(3,w1)));setv(root,'w2',Math.max(-3,Math.min(3,w2)));setv(root,'b',Math.max(-4,Math.min(4,b)));draw()};
 root.querySelector('#rs').onclick=()=>{setv(root,'w1',0);setv(root,'w2',0);setv(root,'b',0);draw()};
 reg(draw);draw()}};

/* ---------- section 1: backprop on the worked 2-2-1 network ---------- */
labs.mlpback={html:`<div class="lab"><h3>Lab · Backpropagation on a 2 → 2 → 1 network</h3><p class="hint">The same network as the worked example: input <b>x = (1, 2)</b>, target <b>y = 0.5</b>, tanh hidden units, loss <b>L = (ŷ − y)²</b>. <b class="c-grn">Green</b> = forward values, <b class="c-red">red</b> = ∂L/∂(that quantity) flowing backwards; each edge label shows the weight and its gradient, and thick edges are the ones the loss is most sensitive to. Pick a parameter and nudge it by hand, or press <i>Gradient step</i>. The last readout compares backprop with a numerical nudge.</p><canvas></canvas>
<div class="ctl">${sel('p','parameter',[['0','w₁₁ (x₁→h₁)'],['1','w₁₂ (x₂→h₁)'],['2','w₂₁ (x₁→h₂)'],['3','w₂₂ (x₂→h₂)'],['4','b₁'],['5','b₂'],['6','v₁ (h₁→ŷ)'],['7','v₂ (h₂→ŷ)'],['8','c (output bias)']],0)}<button class="ghost" id="dn">− 0.1</button><button class="ghost" id="up">+ 0.1</button>${slider('lr','learning rate',.01,.3,.01,.1)}</div>
<div class="ctl"><button id="st">Gradient step</button><button class="ghost" id="rs">Reset</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,340),P0=[.5,-1,1,.5,0,0,1,-1,0];let P=P0.slice();const X=[1,2],Y=.5,N=['w₁₁','w₁₂','w₂₁','w₂₂','b₁','b₂','v₁','v₂','c'];
 const calc=P=>{const z=[P[0]*X[0]+P[1]*X[1]+P[4],P[2]*X[0]+P[3]*X[1]+P[5]],h=z.map(Math.tanh),yh=P[6]*h[0]+P[7]*h[1]+P[8],L=(yh-Y)**2,dy=2*(yh-Y),dh=[dy*P[6],dy*P[7]],dz=[dh[0]*(1-h[0]**2),dh[1]*(1-h[1]**2)];
  const g=[dz[0]*X[0],dz[0]*X[1],dz[1]*X[0],dz[1]*X[1],dz[0],dz[1],dy*h[0],dy*h[1],dy];return{z,h,yh,L,dy,dh,dz,g}};
 function draw(){const c=col(),t=calc(P),k=+root.querySelector('#p').value;x.clearRect(0,0,x.W,x.H);
  const I=[[70,80],[70,260]],H=[[320,80],[320,260]],O=[560,170],gm=Math.max(...t.g.map(Math.abs),1e-9);
  const E=[[I[0],H[0],0,.3],[I[1],H[0],1,.3],[I[0],H[1],2,.3],[I[1],H[1],3,.3],[H[0],O,6,.5],[H[1],O,7,.5]],bgc=alpha(css('--surface'),.92);
  E.forEach(([a,b,pi])=>{const w=.8+5*Math.abs(t.g[pi])/gm;line(x,a[0],a[1],b[0],b[1],pi===k?c.org:alpha(c.acc,.7),pi===k?w+2:w)});
  E.forEach(([a,b,pi,f])=>{const mx=a[0]+(b[0]-a[0])*f,my=a[1]+(b[1]-a[1])*f;x.fillStyle=bgc;x.beginPath();x.roundRect(mx-34,my-14,68,30,6);x.fill();
   txt(x,`${N[pi]}=${P[pi].toFixed(2)}`,mx-30,my-2,c.txt,'11px ui-monospace,Menlo,monospace');txt(x,`∂=${t.g[pi].toFixed(2)}`,mx-30,my+11,c.red,'bold 11px ui-monospace,Menlo,monospace')});
  const nd=(p,lab,v,gr,color)=>{dot(x,p[0],p[1],27,color);x.textAlign='center';txt(x,lab,p[0],p[1]-6,'#fff','600 11px ui-monospace,Menlo,monospace');txt(x,v.toFixed(3),p[0],p[1]+10,'#fff','bold 13px ui-monospace,Menlo,monospace');if(gr!=null)txt(x,'∂L/∂='+gr.toFixed(2),p[0],p[1]+46,c.red,'bold 11px ui-monospace,Menlo,monospace');x.textAlign='left'};
  nd(I[0],'x₁',X[0],null,c.mut);nd(I[1],'x₂',X[1],null,c.mut);nd(H[0],'h₁=tanh',t.h[0],t.dh[0],c.grn);nd(H[1],'h₂=tanh',t.h[1],t.dh[1],c.grn);nd(O,'ŷ',t.yh,t.dy,c.pur);
  txt(x,`b₁=${P[4].toFixed(2)}  ∂=${t.g[4].toFixed(2)}`,H[0][0]-50,H[0][1]-42,c.mut,'11px ui-monospace,Menlo,monospace');txt(x,`b₂=${P[5].toFixed(2)}  ∂=${t.g[5].toFixed(2)}`,H[1][0]-50,H[1][1]-42,c.mut,'11px ui-monospace,Menlo,monospace');
  txt(x,`c=${P[8].toFixed(2)}  ∂=${t.g[8].toFixed(2)}`,O[0]-50,O[1]-42,c.mut,'11px ui-monospace,Menlo,monospace');
  txt(x,`L = (ŷ − y)² = (${t.yh.toFixed(3)} − ${Y})² = ${t.L.toFixed(4)}`,16,x.H-14,c.org,'bold 14px ui-monospace,Menlo,monospace');
  const e=1e-5,Q=P.slice(),R2=P.slice();Q[k]+=e;R2[k]-=e;const num=(calc(Q).L-calc(R2).L)/(2*e);
  read(root,`<span class="c-org">loss L = ${t.L.toFixed(4)}</span><span class="c-red">backprop ∂L/∂${N[k]} = ${t.g[k].toFixed(5)}</span><span>numerical (L(p+ε)−L(p−ε))/2ε = ${num.toFixed(5)}</span>`)}
 const sh=d=>{P[+root.querySelector('#p').value]+=d;draw()};
 root.querySelector('#dn').onclick=()=>sh(-.1);root.querySelector('#up').onclick=()=>sh(.1);
 root.querySelector('#p').onchange=draw;bind(root,draw);
 root.querySelector('#st').onclick=()=>{const t=calc(P),lr=val(root,'lr');P=P.map((v,i)=>v-lr*t.g[i]);draw()};
 root.querySelector('#rs').onclick=()=>{P=P0.slice();draw()};
 reg(draw);draw()}};

/* ---------- section 1: a TensorFlow-Playground-style live classifier ---------- */
labs.playground={html:`<div class="lab"><h3>Lab · A neural network learning live</h3><p class="hint">Points belong to <b class="c-acc">class 0</b> or <b class="c-org">class 1</b>; the background shows what the network currently believes at every location, and the dots with a white ring are held-out test points it never trains on. Press ▶ and watch the boundary form. Try the <b>circle</b> with 0 hidden layers (it cannot), then tick the <b>x²</b> and <b>y²</b> features, or give it one hidden layer of 4 neurons. Set the activation to <b>linear</b> and notice that extra layers then add nothing. The spiral needs more depth.</p><canvas></canvas>
<div class="ctl">${sel('ds','data',[['circle','circle'],['xor','XOR'],['gauss','two blobs'],['moons','two moons'],['spiral','spiral']],'circle')}${slider('nz','noise',0,5,.5,1)}<span id="ft" style="display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mut)"></span></div>
<div class="ctl">${sel('hl','hidden layers',[0,1,2,3],1)}${slider('hn','neurons per layer',1,8,1,4)}${sel('ac','activation',[['tanh','tanh'],['relu','ReLU'],['sigmoid','sigmoid'],['linear','linear (none)']],'tanh')}${sel('op','optimiser',[['adam','Adam'],['sgd','SGD']],'adam')}${sel('lr','learning rate',[.003,.01,.03,.1,.3],.03)}</div>
<div class="ctl"><button id="go">▶ Train</button><button class="ghost" id="one">One step</button><button class="ghost" id="rs">Re-initialise</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,420),hm=document.createElement('canvas');hm.width=hm.height=44;const hx=hm.getContext('2d');
 const ft=root.querySelector('#ft');ft.innerHTML='features: '+FEAT.map((f,i)=>`<label style="display:flex;gap:4px;align-items:center"><input type="checkbox" data-f="${i}" ${i<2?'checked':''}>${f[0]}</label>`).join('');
 let net,tr,te,F=[0,1],hist=[],steps=0,seed=3,rs=rng(5);const NTR=210;
 const fv=p=>F.map(i=>FEAT[i][1](p[0],p[1])),$=id=>root.querySelector('#'+id);
 function build(regen=true){F=[...ft.querySelectorAll('input')].filter(i=>i.checked).map(i=>+i.dataset.f);if(!F.length){F=[0,1];ft.querySelectorAll('input').forEach((i,k)=>i.checked=k<2)}
  if(regen){const d=makeData($('ds').value,300,val(root,'nz'),7);tr={X:d.X.slice(0,NTR).map(fv),Y:d.Y.slice(0,NTR),P:d.X.slice(0,NTR)};te={X:d.X.slice(NTR).map(fv),Y:d.Y.slice(NTR),P:d.X.slice(NTR)}}
  const hl=+$('hl').value;net=new Net([F.length,...Array(hl).fill(val(root,'hn')),1],$('ac').value,seed++);hist=[];steps=0;draw()}
 const T=frame(root,()=>{for(let k=0;k<6;k++)net.train(tr.X,tr.Y,Array.from({length:20},()=>Math.floor(rs()*NTR)),$('op').value,+$('lr').value);steps+=6;rec();draw()});
 function rec(){hist.push([net.eval(tr.X,tr.Y).loss,net.eval(te.X,te.Y).loss]);if(hist.length>1500)hist.splice(0,2)}
 function draw(){const c=col(),bg=rgb(css('--canvas')),c0=rgb(c.acc),c1=rgb(c.org);x.clearRect(0,0,x.W,x.H);
  const img=hx.createImageData(44,44);for(let j=0;j<44;j++)for(let i=0;i<44;i++){const u=-1.1+(i+.5)/44*2.2,v=1.1-(j+.5)/44*2.2,p=net.fwd(fv([u,v])),m=mix3(bg,mix3(c0,c1,p),.62),k=(j*44+i)*4;img.data.set([m[0],m[1],m[2],255],k)}
  hx.putImageData(img,0,0);x.imageSmoothingEnabled=true;x.drawImage(hm,10,10,400,400);x.strokeStyle=c.axis;x.lineWidth=1;x.strokeRect(10,10,400,400);
  const P=(u,v)=>[10+(u+1.1)/2.2*400,10+(1.1-v)/2.2*400];
  [[tr,false],[te,true]].forEach(([d,t])=>d.P.forEach((p,i)=>{const q=P(p[0],p[1]);dot(x,q[0],q[1],t?5.5:4.5,d.Y[i]?c.org:c.acc);x.lineWidth=t?2:1;x.strokeStyle=t?'#fff':alpha(c.txt,.45);x.beginPath();x.arc(q[0],q[1],t?5.5:4.5,0,7);x.stroke()}));
  /* network diagram */
  const cols=net.sz,X0=452,X1=618,ys=n=>Array.from({length:n},(_,i)=>20+(i+.5)*(210/n));
  const pos2=cols.map((n,l)=>ys(n).map(y=>[X0+l*(X1-X0)/(cols.length-1),y]));
  let wmax=.01;net.W.forEach(W=>W.forEach(w=>wmax=Math.max(wmax,Math.abs(w))));
  for(let l=0;l<net.L;l++){const n=net.sz[l],m=net.sz[l+1];for(let j=0;j<m;j++)for(let i=0;i<n;i++){const w=net.W[l][j*n+i];line(x,...pos2[l][i],...pos2[l+1][j],alpha(w>0?c.acc:c.org,.35+.55*Math.min(1,Math.abs(w)/wmax)),.4+3.2*Math.min(1,Math.abs(w)/wmax))}}
  pos2.forEach((L,l)=>L.forEach((q,i)=>{const r=Math.max(4,Math.min(9,90/L.length/2.4));dot(x,q[0],q[1],r,l===0?c.mut:l===net.L?c.pur:c.txt);if(l===0)txt(x,FEAT[F[i]][0],q[0]-22,q[1]+4,c.mut,'11px ui-monospace,Menlo,monospace')}));
  txt(x,'weights: teal = positive, amber = negative',X0-4,246,c.mut,'10px sans-serif');
  /* loss curve */
  const lx=452,ly=272,lw=170,lh=124;line(x,lx,ly+lh,lx+lw,ly+lh,c.axis);line(x,lx,ly,lx,ly+lh,c.axis);txt(x,'loss',lx+8,ly+4,c.mut,'11px sans-serif');
  const ymax=Math.max(.75,Math.min(2.5,Math.max(0,...hist.map(h=>Math.max(h[0],h[1])))));
  [[0,c.acc],[1,c.org]].forEach(([k,color])=>{if(hist.length<2)return;x.beginPath();hist.forEach((h,i)=>{const X=lx+i/(Math.max(hist.length-1,60))*lw,Y=ly+lh-Math.min(h[k]/ymax,1)*lh;i?x.lineTo(X,Y):x.moveTo(X,Y)});x.strokeStyle=color;x.lineWidth=2;x.stroke()});
  txt(x,'train',lx+lw-60,ly+14,c.acc,'11px sans-serif');txt(x,'test',lx+lw-60,ly+28,c.org,'11px sans-serif');txt(x,'steps →',lx+lw-52,ly+lh+14,c.mut,'11px sans-serif');
  const a=net.eval(tr.X,tr.Y),b=net.eval(te.X,te.Y);
  read(root,`<span>steps=${steps}</span><span>parameters=${net.W.reduce((s,w)=>s+w.length,0)+net.b.reduce((s,w)=>s+w.length,0)}</span><span class="c-acc">train loss ${a.loss.toFixed(3)} · acc ${(a.acc*100).toFixed(0)}%</span><span class="c-org">test loss ${b.loss.toFixed(3)} · acc ${(b.acc*100).toFixed(0)}%</span>`)}
 const stop=()=>{T.stop();$('go').textContent='▶ Train'};
 ['ds','hl','ac'].forEach(id=>$(id).onchange=()=>{stop();build(id==='ds')});
 ft.onchange=()=>{stop();build(true)};
 bind(root,()=>{stop();build(true)});
 $('go').onclick=()=>{if(T.on){T.stop();$('go').textContent='▶ Train'}else{T.start();$('go').textContent='⏸ Pause'}};
 $('one').onclick=()=>{T.stop();$('go').textContent='▶ Train';net.train(tr.X,tr.Y,Array.from({length:20},()=>Math.floor(rs()*NTR)),$('op').value,+$('lr').value);steps++;rec();draw()};
 $('rs').onclick=()=>{T.stop();$('go').textContent='▶ Train';build(false)};
 reg(draw);build()}};

/* ---------- section 2: the computation graph behind micrograd ---------- */
labs.graph={html:`<div class="lab"><h3>Lab · A computation graph, forwards and backwards</h3><p class="hint">This is one neuron, <b>o = tanh(x₁w₁ + x₂w₂ + b)</b>, exactly the graph a <code>Value</code> object builds as you write the expression. Each box shows its <b>data</b> (computed left → right when the expression ran) and its <b class="c-red">grad</b> = ∂o/∂(this node). Press <i>Backward ▸ one step</i> to replay <code>backward()</code>: it visits nodes in reverse order and each node passes gradient to its inputs by multiplying the <b>local derivative</b>. Change any input and the whole thing recomputes.</p><canvas></canvas>
<div class="ctl">${slider('x1','x₁',-3,3,.1,2)}${slider('w1','w₁',-3,3,.1,-3)}${slider('x2','x₂',-3,3,.1,0)}${slider('w2','w₂',-3,3,.1,1)}${slider('b','b',-2,8,'any',6.8813735870195432)}</div>
<div class="ctl"><button id="st">Backward ▸ one step</button><button class="ghost" id="all">Run all</button><button class="ghost" id="rs">Reset gradients</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,336);let k=0;
 const N=[['x₁',0,0,[62,44]],['w₁',0,0,[62,104]],['x₂',0,0,[62,184]],['w₂',0,0,[62,244]],['b',0,0,[62,304]],['x₁·w₁','×',[0,1],[225,74]],['x₂·w₂','×',[2,3],[225,214]],['sum','+',[5,6],[350,144]],['n','+',[7,4],[470,232]],['o','tanh',[8],[580,232]]];
 const ids=['x1','w1','x2','w2','b'];
 function run(){const v=ids.map(i=>val(root,i));const d=[...v];d[5]=d[0]*d[1];d[6]=d[2]*d[3];d[7]=d[5]+d[6];d[8]=d[7]+d[4];d[9]=Math.tanh(d[8]);
  const g=Array(10).fill(0),log=[];const steps=[()=>{g[9]=1;return'seed: o.grad = 1  (the derivative of o with respect to itself)'},
   ()=>{const l=1-d[9]**2;g[8]+=l*g[9];return`o = tanh(n): local slope 1 − o² = ${l.toFixed(4)}  ⇒  n.grad += ${l.toFixed(4)} × ${g[9].toFixed(2)} = ${g[8].toFixed(4)}`},
   ()=>{g[7]+=g[8];g[4]+=g[8];return`n = sum + b: a plus node copies the gradient to both inputs  ⇒  sum.grad = b.grad = ${g[8].toFixed(4)}`},
   ()=>{g[5]+=g[7];g[6]+=g[7];return`sum = x₁w₁ + x₂w₂: again a plus node  ⇒  both products receive ${g[7].toFixed(4)}`},
   ()=>{g[2]+=d[3]*g[6];g[3]+=d[2]*g[6];return`x₂·w₂ is a times node: x₂.grad += w₂ × ${g[6].toFixed(4)} = ${g[2].toFixed(4)},  w₂.grad += x₂ × ${g[6].toFixed(4)} = ${g[3].toFixed(4)}`},
   ()=>{g[0]+=d[1]*g[5];g[1]+=d[0]*g[5];return`x₁·w₁ is a times node: x₁.grad += w₁ × ${g[5].toFixed(4)} = ${g[0].toFixed(4)},  w₁.grad += x₁ × ${g[5].toFixed(4)} = ${g[1].toFixed(4)}`}];
  for(let i=0;i<Math.min(k,6);i++)log.push(steps[i]());return{d,g,log}}
 function draw(){const c=col(),{d,g,log}=run();x.clearRect(0,0,x.W,x.H);const act=k>=2?[null,null,9,8,7,6,5][k]:null,W=96,H=50;
  N.forEach((n,i)=>{if(!n[2])return;n[2].forEach(p=>{const a=N[p][3],b=n[3],hot=act===i;(hot?arrow:line)(x,hot?b[0]-W/2:a[0]+W/2,hot?b[1]:a[1],hot?a[0]+W/2:b[0]-W/2,hot?a[1]:b[1],hot?c.red:c.axis,hot?2.5:1.5)})});
  N.forEach((n,i)=>{const[X,Y]=n[3],hot=act===i;x.fillStyle=hot?alpha(c.org,.28):alpha(c.acc,.14);x.beginPath();x.roundRect(X-W/2,Y-H/2,W,H,10);x.fill();x.lineWidth=hot?2.5:1.2;x.strokeStyle=hot?c.org:alpha(c.acc,.6);x.stroke();
   txt(x,n[0]+(n[1]?'  ('+n[1]+')':''),X-W/2+8,Y-H/2+14,c.mut,'600 11px ui-monospace,Menlo,monospace');txt(x,'data '+d[i].toFixed(3),X-W/2+8,Y+3,c.txt,'12px ui-monospace,Menlo,monospace');
   txt(x,'grad '+g[i].toFixed(3),X-W/2+8,Y+18,k>0&&Math.abs(g[i])>0?c.red:c.mut,'bold 12px ui-monospace,Menlo,monospace')});
  read(root,`<span>step ${Math.min(k,6)} / 6</span><span class="c-grn">forward: o = ${d[9].toFixed(4)}</span>`+(log.length?`<span class="c-red" style="flex-basis:100%">${log[log.length-1]}</span>`:'<span>gradients are all 0 until backward() runs</span>'))}
 bind(root,()=>{k=0;draw()});
 root.querySelector('#st').onclick=()=>{k=Math.min(6,k+1);draw()};root.querySelector('#all').onclick=()=>{k=6;draw()};root.querySelector('#rs').onclick=()=>{k=0;draw()};
 reg(draw);draw()}};

/* ---------- section 3: activation functions, initialisation, normalisation, dropout ---------- */
const erf=z=>{const t=1/(1+.3275911*Math.abs(z)),y=1-((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);return z>=0?y:-y};
const AF={sigmoid:v=>1/(1+Math.exp(-v)),tanh:Math.tanh,relu:v=>Math.max(0,v),leaky:v=>v>0?v:.01*v,gelu:v=>v*.5*(1+erf(v/Math.SQRT2)),silu:v=>v/(1+Math.exp(-v))};
labs.acts={html:`<div class="lab"><h3>Lab · Activation functions and their slopes</h3><p class="hint"><b class="c-acc">Teal</b> = the activation f(x), <b class="c-org">orange</b> = its slope f′(x), which is what backprop multiplies by at every layer. The <b class="c-red">red zones</b> are where the slope is below 0.05: gradient there is almost wiped out ("saturated"). Slide x and read off what ten stacked layers would do to a gradient that sits at that slope.</p><canvas></canvas>
<div class="ctl">${sel('a','activation',[['sigmoid','sigmoid'],['tanh','tanh'],['relu','ReLU'],['leaky','leaky ReLU (0.01)'],['gelu','GELU'],['silu','SiLU / Swish']],'sigmoid')}${slider('x','x',-6,6,.05,2)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,320),L=34,B=28,T=12,Rr=14,x0=-6,x1=6,y0=-1.6,y1=3.6;
 const px=v=>L+(v-x0)/(x1-x0)*(x.W-L-Rr),py=v=>x.H-B-(v-y0)/(y1-y0)*(x.H-B-T),D=(f,v)=>(f(v+1e-4)-f(v-1e-4))/2e-4;
 function draw(){const c=col(),name=root.querySelector('#a').value,f=AF[name],X=val(root,'x');x.clearRect(0,0,x.W,x.H);
  for(let v=-6;v<6;v+=.05)if(Math.abs(D(f,v))<.05)x.fillStyle=alpha(c.red,.13),x.fillRect(px(v),T,px(v+.05)-px(v)+.5,x.H-B-T);
  for(let k=-6;k<=6;k+=2){line(x,px(k),T,px(k),x.H-B,c.grid);txt(x,String(k),px(k)-4,x.H-10,c.mut,'11px sans-serif')}
  for(let k=-1;k<=3;k++){line(x,L,py(k),x.W-Rr,py(k),k?c.grid:c.axis);txt(x,String(k),8,py(k)+4,c.mut,'11px sans-serif')}
  line(x,px(0),T,px(0),x.H-B,c.axis);
  [[v=>D(f,v),c.org,2.5],[f,c.acc,3.5]].forEach(([g,color,w])=>{x.beginPath();for(let v=-6;v<=6.001;v+=.05){const Y=Math.max(T-4,Math.min(x.H,py(g(v))));v<-5.99?x.moveTo(px(v),Y):x.lineTo(px(v),Y)}x.strokeStyle=color;x.lineWidth=w;x.stroke()});
  const y=f(X),m=D(f,X);dot(x,px(X),Math.max(T,Math.min(x.H-B,py(y))),7,c.acc);dot(x,px(X),Math.max(T,Math.min(x.H-B,py(m))),7,c.org);
  txt(x,'f(x)',px(-5.8),py(f(-5.8))-8>T?py(f(-5.8))-8:T+14,c.acc,'bold 13px sans-serif');txt(x,"f′(x)",px(4.7),py(D(f,4.7))-8,c.org,'bold 13px sans-serif');
  const note=Math.abs(m)<.05?(name==='relu'&&X<0?'dead: output 0 and slope 0, no learning signal':'saturated: the gradient is almost wiped out'):'healthy slope';
  read(root,`<span class="c-acc">f(${X.toFixed(2)}) = ${y.toFixed(4)}</span><span class="c-org">f′ = ${m.toFixed(4)}</span><span>slope¹⁰ = ${fmt(Math.abs(m)**10)}</span><span class="${Math.abs(m)<.05?'c-red':'c-grn'}">${note}</span>`)}
 bind(root,draw);root.querySelector('#a').onchange=draw;reg(draw);draw()}};

/* ---------- initial weight scale vs. activation histograms ---------- */
labs.initlab={html:`<div class="lab"><h3>Lab · Does the signal survive ten layers? Weight scale and activations</h3><p class="hint">A 10-layer network (128 units per layer) receives random input of spread 1. Each panel is a histogram of one layer's outputs; the number is their standard deviation. The weights are random with standard deviation <b>scale × 1/√n</b>, where n = 128 is the number of inputs to a layer. Too small and the signal withers to zero (nothing to learn from); too large and tanh units saturate at ±1 (slopes die) or ReLU activations blow up. The presets are the standard recipes.</p><canvas></canvas>
<div class="ctl">${sel('a','activation',[['tanh','tanh'],['relu','ReLU']],'tanh')}${slider('s','scale',.05,4,.01,1)}</div>
<div class="ctl"><button class="ghost" data-s="0.1">too small (0.1×)</button><button class="ghost" id="xav" data-s="1">Xavier (1×)</button><button class="ghost" id="he" data-s="1.414">He for ReLU (√2×)</button><button class="ghost" data-s="3">too large (3×)</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,330),n=128,B=128,Ln=10,r=rng(11),G=Array.from({length:Ln},()=>Float64Array.from({length:n*n},()=>gauss(r))),X0=Float64Array.from({length:B*n},()=>gauss(r));
 function draw(){const c=col(),relu=root.querySelector('#a').value==='relu',s=val(root,'s')/Math.sqrt(n);x.clearRect(0,0,x.W,x.H);
  let A=X0;const bins=28,lo=relu?0:-1.6,hi=relu?4:1.6;const sts=[];
  for(let l=0;l<Ln;l++){const O=new Float64Array(B*n),W=G[l];for(let b=0;b<B;b++)for(let j=0;j<n;j++){let z=0;for(let i=0;i<n;i++)z+=A[b*n+i]*W[j*n+i];z*=s;O[b*n+j]=relu?Math.max(0,z):Math.tanh(z)}
   A=O;let m=0,v=0;for(const q of A)m+=q;m/=A.length;for(const q of A)v+=(q-m)**2;const sd=Math.sqrt(v/A.length);
   const h=new Array(bins).fill(0);for(const q of A){const k=Math.floor((q-lo)/(hi-lo)*bins);h[Math.max(0,Math.min(bins-1,k))]++}sts.push([sd,h])}
  const pw=120,ph=100;sts.forEach(([sd,h],l)=>{const ox=12+(l%5)*126,oy=10+Math.floor(l/5)*152,mx=Math.max(...h);
   h.forEach((q,i)=>{const bh=Math.sqrt(q/mx)*ph;x.fillStyle=alpha(sd<.05?c.red:(relu?sd>3:sd>.9)?c.org:c.acc,.85);x.fillRect(ox+i*pw/bins,oy+ph-bh,pw/bins-1,bh)});
   line(x,ox,oy+ph,ox+pw,oy+ph,c.axis);txt(x,`layer ${l+1}`,ox,oy+ph+16,c.mut,'11px sans-serif');txt(x,'σ = '+fmt(sd,3),ox+52,oy+ph+16,sd<.05?c.red:c.txt,'bold 11px ui-monospace,Menlo,monospace');
   if(!relu)txt(x,'−1',ox,oy+ph+30,c.mut,'10px sans-serif'),txt(x,'+1',ox+pw-10,oy+ph+30,c.mut,'10px sans-serif')});
  const last=sts[Ln-1][0];
  read(root,`<span>weight std = ${(s).toFixed(4)}</span><span class="${last<.05?'c-red':last>(relu?3:.9)?'c-org':'c-grn'}">layer-10 spread σ = ${fmt(last,3)}</span><span>${last<.05?'signal vanished: every output ≈ 0':relu?(last>3?'activations exploding':'signal preserved'):(last>.85?'tanh saturated at ±1: slopes ≈ 0':'signal preserved (some shrinkage)')}</span>`)}
 bind(root,draw);root.querySelector('#a').onchange=draw;
 root.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>{setv(root,'s',b.dataset.s);draw()});
 reg(draw);draw()}};

/* ---------- dropout ---------- */
labs.dropout={html:`<div class="lab"><h3>Lab · Dropout: randomly silence units during training</h3><p class="hint">16 hidden units produce the activations shown as pale bars. In <b>training</b> mode each unit is dropped (set to 0) with probability p, and the survivors are scaled up by 1/(1 − p) so the layer's <i>average</i> output does not change. In <b>evaluation</b> mode nothing is dropped. Press <i>New mask</i> to see how different each training step's "thinned" network is, and untick the scaling box to see what goes wrong without it.</p><canvas></canvas>
<div class="ctl">${sel('m','mode',[['train','training'],['eval','evaluation']],'train')}${slider('p','drop probability p',0,.9,.05,.5)}<label><input type="checkbox" id="sc" checked> scale survivors by 1/(1−p)</label><button id="nm">New mask</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,290),n=16,r0=rng(4),A=Array.from({length:n},()=>.3+r0()*1.7);let seed=100,mask=[];
 const roll=()=>{const r=rng(seed++),p=val(root,'p');mask=A.map(()=>r()>=p)};
 function draw(){const c=col(),p=val(root,'p'),train=root.querySelector('#m').value==='train',sc=root.querySelector('#sc').checked,k=sc?1/(1-p):1,bw=34,H=170,oy=40;x.clearRect(0,0,x.W,x.H);
  line(x,14,oy+H,x.W-14,oy+H,c.axis);let s0=0,s1=0;
  A.forEach((a,i)=>{const X=24+i*38,keep=!train||mask[i],o=keep?a*(train?k:1):0;s0+=a;s1+=o;
   x.fillStyle=alpha(c.acc,.25);x.fillRect(X,oy+H-a*40,bw,a*40);
   if(keep){x.fillStyle=c.acc;x.fillRect(X+6,oy+H-o*40,bw-12,Math.min(o*40,H+30));txt(x,o.toFixed(1),X+6,oy+H-Math.min(o*40,H+30)-5,c.txt,'11px ui-monospace,Menlo,monospace')}
   else{x.strokeStyle=c.red;x.lineWidth=2.5;x.beginPath();x.moveTo(X+6,oy+H-18);x.lineTo(X+bw-6,oy+H-4);x.moveTo(X+bw-6,oy+H-18);x.lineTo(X+6,oy+H-4);x.stroke()}
   txt(x,'u'+(i+1),X+6,oy+H+16,c.mut,'11px sans-serif')});
  txt(x,'pale bar = activation without dropout · solid bar = what the next layer receives',14,22,c.mut,'12px sans-serif');
  let avg=0;const r=rng(77),T=2000;for(let t=0;t<T;t++)A.forEach(a=>{if(r()>=p)avg+=a*k});avg/=T;
  const drop=mask.filter(m=>!m).length;
  read(root,`<span>Σ activations (no dropout) = ${s0.toFixed(2)}</span><span class="c-org">Σ received this step = ${s1.toFixed(2)}</span><span class="${Math.abs(avg-s0)/s0<.03?'c-grn':'c-red'}">average over 2000 masks = ${avg.toFixed(2)}</span><span>${train?`${drop} of 16 units dropped`:'evaluation: all units active'}</span>`)}
 bind(root,()=>{roll();draw()});root.querySelector('#m').onchange=draw;root.querySelector('#sc').onchange=draw;root.querySelector('#nm').onclick=()=>{roll();draw()};
 roll();reg(draw);draw()}};

/* ---------- batch norm vs layer norm vs RMSNorm ---------- */
labs.norm={html:`<div class="lab"><h3>Lab · Which numbers get normalised together?</h3><p class="hint">Rows are <b>samples</b> (a mini-batch of 5), columns are <b>features</b> (6 numbers describing each sample, on wildly different scales). <b>BatchNorm</b> standardises each <i>column</i> across the batch; <b>LayerNorm</b> standardises each <i>row</i> across its features; <b>RMSNorm</b> only divides each row by its root-mean-square (no re-centering). Switch modes and watch the mean and standard deviation columns on the right and the rows underneath.</p><canvas></canvas>
<div class="ctl">${sel('m','normalisation',[['raw','none (raw)'],['bn','BatchNorm (per column)'],['ln','LayerNorm (per row)'],['rms','RMSNorm (per row)']],'raw')}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300),Bn=5,Fn=6,off=[0,50,-5,200,3,1],sc=[1,10,.5,40,2,.2],r=rng(21),D=Array.from({length:Bn},()=>off.map((o,j)=>o+sc[j]*gauss(r)));
 const stat=a=>{const m=a.reduce((s,v)=>s+v,0)/a.length;return[m,Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/a.length)]};
 function make(mode){const M=D.map(r=>r.slice());
  if(mode==='bn')for(let j=0;j<Fn;j++){const[m,s]=stat(D.map(r=>r[j]));for(let i=0;i<Bn;i++)M[i][j]=(D[i][j]-m)/Math.sqrt(s*s+1e-5)}
  if(mode==='ln')for(let i=0;i<Bn;i++){const[m,s]=stat(D[i]);for(let j=0;j<Fn;j++)M[i][j]=(D[i][j]-m)/Math.sqrt(s*s+1e-5)}
  if(mode==='rms')for(let i=0;i<Bn;i++){const q=Math.sqrt(D[i].reduce((s,v)=>s+v*v,0)/Fn+1e-6);for(let j=0;j<Fn;j++)M[i][j]=D[i][j]/q}
  return M}
 function draw(){const c=col(),mode=root.querySelector('#m').value,M=make(mode);x.clearRect(0,0,x.W,x.H);const cw=64,ch=36,ox=64,oy=40,mx=mode==='raw'?Math.max(...M.flat().map(Math.abs)):2.5;
  M.forEach((row,i)=>row.forEach((v,j)=>{const a=Math.min(1,Math.abs(v)/mx);x.fillStyle=alpha(v>=0?c.acc:c.org,.12+.6*a);x.fillRect(ox+j*cw,oy+i*ch,cw-3,ch-3);txt(x,(r=>r==='-0.0'?'0.0':r)(v.toFixed(Math.abs(v)>=100?0:1)),ox+j*cw+6,oy+i*ch+23,c.txt,'12px ui-monospace,Menlo,monospace')}));
  for(let j=0;j<Fn;j++)txt(x,'feat '+(j+1),ox+j*cw+8,oy-10,c.mut,'11px sans-serif');
  for(let i=0;i<Bn;i++)txt(x,'sample '+(i+1),4,oy+i*ch+23,c.mut,'11px sans-serif');
  const cx=ox+Fn*cw+14;txt(x,'row mean',cx,oy-22,c.mut,'11px sans-serif');txt(x,'row std',cx+70,oy-22,c.mut,'11px sans-serif');
  const rowGood=mode==='ln',colGood=mode==='bn';
  const z0=v=>(Math.abs(v)<.005?0:v).toFixed(2);M.forEach((row,i)=>{const[m,s]=stat(row);txt(x,z0(m),cx,oy+i*ch+23,rowGood?c.grn:c.mut,'12px ui-monospace,Menlo,monospace');txt(x,z0(s),cx+70,oy+i*ch+23,rowGood?c.grn:c.mut,'12px ui-monospace,Menlo,monospace')});
  const by=oy+Bn*ch+14;txt(x,'col mean',4,by+12,c.mut,'11px sans-serif');txt(x,'col std',4,by+32,c.mut,'11px sans-serif');
  for(let j=0;j<Fn;j++){const[m,s]=stat(M.map(r=>r[j]));txt(x,z0(m),ox+j*cw+6,by+12,colGood?c.grn:c.mut,'12px ui-monospace,Menlo,monospace');txt(x,z0(s),ox+j*cw+6,by+32,colGood?c.grn:c.mut,'12px ui-monospace,Menlo,monospace')}
  if(colGood)for(let j=0;j<Fn;j++){x.strokeStyle=c.grn;x.lineWidth=1.5;x.strokeRect(ox+j*cw-1,oy-1,cw-1,Bn*ch)}
  if(rowGood||mode==='rms')for(let i=0;i<Bn;i++){x.strokeStyle=c.grn;x.lineWidth=1.5;x.strokeRect(ox-1,oy+i*ch-1,Fn*cw-1,ch-1)}
  read(root,{raw:'<span>raw numbers: columns have very different means and spreads, which makes a poorly-scaled loss surface</span>',bn:'<span class="c-grn">every column now has mean 0, std 1 — but the numbers depend on which other samples are in the batch</span>',ln:'<span class="c-grn">every row now has mean 0, std 1 — each sample is normalised alone, batch size does not matter</span>',rms:'<span class="c-grn">each row divided by its RMS (= √mean of squares), so its RMS is 1; the mean is not removed</span>'}[mode])}
 root.querySelector('#m').onchange=draw;reg(draw);draw()}};

/* ---------- section 4: learning-rate schedules and gradient clipping ---------- */
labs.sched={html:`<div class="lab"><h3>Lab · Learning-rate schedules</h3><p class="hint">The learning rate is rarely constant. Every schedule starts with a short linear <b>warm-up</b> from 0 to the peak, then holds or decays. The bold curve is the chosen schedule, pale ones are the others for comparison. Move the marker to read the rate at any point of training.</p><canvas></canvas>
<div class="ctl">${sel('k','schedule',[['cos','cosine decay'],['lin','linear decay'],['wsd','warm-up · stable · decay (WSD)'],['step','step decay (÷10 twice)'],['const','constant']],'cos')}${slider('pk','peak lr (×10⁻⁴)',1,20,.5,6)}${slider('wu','warm-up (% of steps)',0,20,1,4)}${slider('fl','final lr (% of peak)',0,50,5,10)}${slider('at','marker (% of training)',0,100,1,50)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300),L=48,B=34,T=14,Rr=14;
 const sch=(k,u,pk,wu,fl)=>{if(u<wu)return pk*u/wu;const p=wu>=1?1:(u-wu)/(1-wu),f=pk*fl;
  return k==='cos'?f+.5*(pk-f)*(1+Math.cos(Math.PI*p)):k==='lin'?pk-(pk-f)*p:k==='wsd'?(p<.8?pk:pk-(pk-f)*(p-.8)/.2):k==='step'?pk*(p<.5?1:p<.75?.1:.01):pk};
 function draw(){const c=col(),k=root.querySelector('#k').value,pk=val(root,'pk')*1e-4,wu=val(root,'wu')/100,fl=val(root,'fl')/100,at=val(root,'at')/100;x.clearRect(0,0,x.W,x.H);
  const px=u=>L+u*(x.W-L-Rr-14),ymax=pk*1.25,py=v=>x.H-B-v/ymax*(x.H-B-T);
  for(let i=0;i<=4;i++){const v=i*ymax/4;line(x,L,py(v),x.W-Rr,py(v),c.grid);txt(x,(v*1e4).toFixed(1)+'e-4',2,py(v)+4,c.mut,'10px ui-monospace,monospace')}
  [0,.25,.5,.75,1].forEach(u=>txt(x,(u*10000).toFixed(0),px(u)-10,x.H-12,c.mut,'11px sans-serif'));txt(x,'training step →',x.W-110,x.H-14-12,c.mut,'11px sans-serif');
  ['cos','lin','wsd','step','const'].forEach(q=>{if(q===k)return;x.beginPath();for(let i=0;i<=400;i++){const u=i/400,Y=py(sch(q,u,pk,wu,fl));i?x.lineTo(px(u),Y):x.moveTo(px(u),Y)}x.strokeStyle=alpha(c.mut,.45);x.lineWidth=1.5;x.stroke()});
  x.beginPath();for(let i=0;i<=400;i++){const u=i/400,Y=py(sch(k,u,pk,wu,fl));i?x.lineTo(px(u),Y):x.moveTo(px(u),Y)}x.strokeStyle=c.acc;x.lineWidth=3.5;x.stroke();
  const v=sch(k,at,pk,wu,fl);line(x,px(at),T,px(at),x.H-B,c.org,1.5,[5,4]);dot(x,px(at),py(v),7,c.org);
  read(root,`<span>step ${(at*10000).toFixed(0)} of 10,000</span><span class="c-org">lr = ${(v*1e4).toFixed(2)}×10⁻⁴</span><span>${at<wu?'warm-up: Adam’s estimates are still noisy, so take small steps':at>.8&&k==='wsd'?'decay phase: settle into a minimum':'peak / decay region'}</span>`)}
 bind(root,draw);root.querySelector('#k').onchange=draw;reg(draw);draw()}};

labs.clip={html:`<div class="lab"><h3>Lab · Gradient clipping tames occasional spikes</h3><p class="hint">A real simulation of training a single weight w on the loss ½w² (so the true gradient is w). Each step's gradient is w plus ordinary noise, and with small probability a <b>spike</b>: one bad batch whose gradient is huge. The same noise is fed to both runs. <b class="c-red">Red</b> = plain SGD, <b class="c-grn">green</b> = the same run with the gradient's length capped at the threshold before the update. Loss is on a log scale; watch how far one spike throws the unclipped run and how long recovery takes.</p><canvas></canvas>
<div class="ctl">${slider('c','clip threshold',.2,3,.1,1)}${slider('q','spike probability %',0,10,.5,3)}${slider('lr','learning rate',.02,.3,.01,.1)}<button id="nz">New random run</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300),L=44,B=26,T=12,Rr=14,N=160;let seed=5;
 function sim(){const q=val(root,'q')/100,c=val(root,'c'),lr=val(root,'lr'),r=rng(seed);let a=1,b=1;const A=[],Bb=[];let ua=0,ub=0,ns=0;
  for(let t=0;t<N;t++){const xi=gauss(r),sp=r()<q,sg=r()<.5?-1:1,mag=12+r()*8;
   const ga=a+.3*xi+(sp?sg*mag:0);let gb=b+.3*xi+(sp?sg*mag:0);const n=Math.abs(gb);if(n>c)gb*=c/n;ns+=sp?1:0;
   a-=lr*ga;b-=lr*gb;ua=Math.max(ua,Math.abs(lr*ga));ub=Math.max(ub,Math.abs(lr*gb));A.push(.5*a*a);Bb.push(.5*b*b)}
  return{A,Bb,ua,ub,ns}}
 function draw(){const c=col(),{A,Bb,ua,ub,ns}=sim();x.clearRect(0,0,x.W,x.H);const lo=-5,hi=2,px=i=>L+i/(N-1)*(x.W-L-Rr),py=v=>T+(hi-Math.log10(Math.max(v,1e-9)))/(hi-lo)*(x.H-B-T);
  for(let e=lo;e<=hi;e+=1){line(x,L,py(10**e),x.W-Rr,py(10**e),c.grid);txt(x,'1e'+e,6,py(10**e)+4,c.mut,'10px ui-monospace,monospace')}
  [[A,c.red],[Bb,c.grn]].forEach(([S,color])=>{x.beginPath();S.forEach((v,i)=>{const Y=Math.max(T,Math.min(x.H-B,py(v)));i?x.lineTo(px(i),Y):x.moveTo(px(i),Y)});x.strokeStyle=color;x.lineWidth=2.2;x.stroke()});
  txt(x,'step →',x.W-60,x.H-8,c.mut,'11px sans-serif');txt(x,'loss ½w²',L+6,T+12,c.mut,'11px sans-serif');
  read(root,`<span>${ns} spike${ns===1?'':'s'} in ${N} steps</span><span class="c-red">largest unclipped update ${ua.toFixed(2)}</span><span class="c-grn">largest clipped update ${ub.toFixed(2)}</span><span>final loss: <b class="c-red">${fmt(A[N-1])}</b> vs <b class="c-grn">${fmt(Bb[N-1])}</b></span>`)}
 bind(root,draw);root.querySelector('#nz').onclick=()=>{seed+=7;draw()};reg(draw);draw()}};

/* ---------- section 5: convolution, recurrence ---------- */
const IMGS={seven:['..........','.########.','.......##.','......##..','.....##...','....##....','...##.....','...##.....','...##.....','..........'],plus:['..........','....##....','....##....','....##....','.########.','.########.','....##....','....##....','....##....','..........'],box:['..........','.########.','.#......#.','.#......#.','.#......#.','.#......#.','.#......#.','.#......#.','.########.','..........'],blank:Array(10).fill('..........')};
const KERN={vert:[1,0,-1,1,0,-1,1,0,-1],horiz:[1,1,1,0,0,0,-1,-1,-1],blur:Array(9).fill(+(1/9).toFixed(3)),sharp:[0,-1,0,-1,5,-1,0,-1,0],ident:[0,0,0,0,1,0,0,0,0]};
labs.conv={html:`<div class="lab"><h3>Lab · A convolution kernel sliding over an image</h3><p class="hint">The left grid is a 10 × 10 image (1 = bright pixel). The 3 × 3 <b>kernel</b> is a tiny set of learnable weights: at every position it multiplies the 9 pixels under it by the 9 weights and adds them up, producing <i>one</i> output number. The <b class="c-org">orange window</b> shows where the kernel is, the <b class="c-acc">outlined output cell</b> is the number it just produced. Same 9 weights are reused everywhere ("weight sharing"). Click pixels to draw, edit the kernel, or pick a preset: the vertical-edge kernel lights up exactly where the brightness changes from left to right.</p><canvas></canvas>
<div class="ctl">${sel('im','image',[['seven','digit 7'],['plus','plus sign'],['box','square'],['blank','blank (draw!)']],'seven')}${sel('kn','kernel preset',[['vert','vertical edges'],['horiz','horizontal edges'],['blur','blur'],['sharp','sharpen'],['ident','identity']],'vert')}${sel('sd','stride',[1,2],1)}${sel('pd','padding',[0,1],0)}</div>
<div class="ctl"><span style="display:grid;grid-template-columns:repeat(3,54px);gap:4px" id="kg">${Array.from({length:9},(_,i)=>`<input type="number" step="0.1" data-k="${i}" style="width:54px;padding:5px;border-radius:7px;border:1px solid var(--line);background:var(--surface2);color:var(--txt);font:13px ui-monospace,monospace">`).join('')}</span>${slider('ps','window position',0,63,1,0)}<button id="pl">▶ Slide</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,340),Z=30,OX=10,OY=24,PX=350;let img=[],tm=null,painting=null;
 const $=id=>root.querySelector('#'+id),K=()=>[...root.querySelectorAll('#kg input')].map(i=>+i.value||0);
 const setK=k=>root.querySelectorAll('#kg input').forEach((i,j)=>i.value=k[j]);
 const loadImg=n=>{img=IMGS[n].map(r=>[...r].map(ch=>ch==='#'?1:0))};
 const geom=()=>{const s=+$('sd').value,p=+$('pd').value,o=Math.floor((10+2*p-3)/s)+1;return{s,p,o}};
 function out(){const{s,p,o}=geom(),k=K(),O=[];for(let i=0;i<o;i++){O.push([]);for(let j=0;j<o;j++){let t=0;for(let a=0;a<3;a++)for(let b=0;b<3;b++){const r=i*s-p+a,q=j*s-p+b;t+=(r>=0&&r<10&&q>=0&&q<10?img[r][q]:0)*k[a*3+b]}O[i].push(t)}}return O}
 function draw(){const c=col(),{s,p,o}=geom(),k=K(),O=out(),mx=Math.max(1e-6,...O.flat().map(Math.abs));x.clearRect(0,0,x.W,x.H);
  $('ps').max=o*o-1;if(+$('ps').value>o*o-1)setv(root,'ps',o*o-1);const pi=+$('ps').value,oi=Math.floor(pi/o),oj=pi%o;
  txt(x,'input image',OX,16,c.mut,'12px sans-serif');txt(x,`output feature map (${o}×${o})`,PX,16,c.mut,'12px sans-serif');
  for(let i=0;i<10;i++)for(let j=0;j<10;j++){x.fillStyle=img[i][j]?c.acc:alpha(c.mut,.12);x.fillRect(OX+j*Z,OY+i*Z,Z-1,Z-1);if(img[i][j])txt(x,'1',OX+j*Z+11,OY+i*Z+19,'#fff','12px ui-monospace,monospace')}
  const osz=Math.min(Z,300/o);
  for(let i=0;i<o;i++)for(let j=0;j<o;j++){const v=O[i][j],a=Math.min(1,Math.abs(v)/mx);x.fillStyle=alpha(v>=0?c.acc:c.org,.08+.8*a);x.fillRect(PX+j*osz,OY+i*osz,osz-1,osz-1);if(osz>=26)txt(x,Math.abs(v)<.005?'0':Number.isInteger(v)?String(v):v.toFixed(1),PX+j*osz+4,OY+i*osz+osz/2+4,c.txt,'11px ui-monospace,monospace')}
  const r0=oi*s-p,q0=oj*s-p;x.strokeStyle=c.org;x.lineWidth=3;x.strokeRect(OX+q0*Z,OY+r0*Z,3*Z-1,3*Z-1);x.strokeStyle=c.txt;x.lineWidth=2.5;x.strokeRect(PX+oj*osz,OY+oi*osz,osz-1,osz-1);
  let terms=[],tot=0;for(let a=0;a<3;a++)for(let b=0;b<3;b++){const r=r0+a,q=q0+b,v=r>=0&&r<10&&q>=0&&q<10?img[r][q]:0;tot+=v*k[a*3+b];if(v)terms.push(`${v}×${k[a*3+b]}`)}
  read(root,`<span>window at row ${r0}, col ${q0}</span><span class="c-org">Σ pixel × weight = ${terms.length?terms.join(' + '):'0'} = ${tot.toFixed(2)}</span><span>output size = ⌊(10 + 2·${p} − 3)/${s}⌋ + 1 = ${o}</span><span>learnable parameters: 9 (shared by all ${o*o} positions)</span>`)}
 $('im').onchange=()=>{loadImg($('im').value);draw()};
 $('kn').onchange=()=>{setK(KERN[$('kn').value]);draw()};
 $('sd').onchange=$('pd').onchange=draw;root.querySelectorAll('#kg input').forEach(i=>i.oninput=draw);bind(root,draw);
 $('pl').onclick=()=>{clearInterval(tm);const o=geom().o;setv(root,'ps',0);draw();tm=setInterval(()=>{if(!root.isConnected||+$('ps').value>=o*o-1){clearInterval(tm);return}setv(root,'ps',+$('ps').value+1);draw()},260)};
 x.c.onpointerdown=e=>{const[a,b]=pos(x.c,e,x.W,x.H),j=Math.floor((a-OX)/Z),i=Math.floor((b-OY)/Z);if(i>=0&&i<10&&j>=0&&j<10){painting=1-img[i][j];img[i][j]=painting;x.c.setPointerCapture(e.pointerId);draw()}};
 x.c.onpointermove=e=>{if(painting===null)return;const[a,b]=pos(x.c,e,x.W,x.H),j=Math.floor((a-OX)/Z),i=Math.floor((b-OY)/Z);if(i>=0&&i<10&&j>=0&&j<10&&img[i][j]!==painting){img[i][j]=painting;draw()}};
 x.c.onpointerup=()=>painting=null;
 loadImg('seven');setK(KERN.vert);reg(draw);draw()}};

labs.rnn={html:`<div class="lab"><h3>Lab · Unrolling a recurrent network: does the gradient reach the past?</h3><p class="hint">A one-number RNN reads 14 inputs: <b>h<sub>t</sub> = tanh(w·h<sub>t−1</sub> + x<sub>t</sub>)</b>. To learn from the first input, the loss gradient at the end must travel back through every step, and at each step it is multiplied by <b>w·(1 − h<sub>t</sub>²)</b>. The bars show how much of the final gradient survives to reach each earlier step (log scale; the line at 1 is "unchanged"). <b class="c-pur">Purple dots</b> are an LSTM-style memory path where the gradient is multiplied by a forget gate f instead. Try w &lt; 1, w &gt; 1, and strong inputs (which saturate tanh).</p><canvas></canvas>
<div class="ctl">${slider('w','recurrent weight w',.2,2.5,.05,.8)}${slider('a','input strength',0,3,.1,.3)}${slider('f','LSTM forget gate f',.5,1,.01,.95)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,340),T=14;
 function draw(){const c=col(),w=val(root,'w'),a=val(root,'a'),f=val(root,'f');x.clearRect(0,0,x.W,x.H);
  const h=[0],fac=[1];for(let t=1;t<=T;t++){h[t]=Math.tanh(w*h[t-1]+a*Math.sin(1.9*t+.5));fac[t]=w*(1-h[t]**2)}
  const g=Array(T+2).fill(1);for(let t=T-1;t>=1;t--)g[t]=g[t+1]*fac[t+1];
  const cw=(x.W-40)/T;for(let t=1;t<=T;t++){const X=26+(t-.5)*cw,sat=Math.abs(h[t]);if(t>1)arrow(x,X-cw+13,60,X-13,60,Math.abs(fac[t])<1?c.red:c.org,1.5);
   dot(x,X,60,13,alpha(c.acc,.2+.7*sat));txt(x,h[t].toFixed(1),X-10,64,c.txt,'10px ui-monospace,monospace');txt(x,'t='+t,X-10,90,c.mut,'10px sans-serif')}
  txt(x,'hidden state h (darker = saturated, tanh slope ≈ 0)  ·  arrows: red if the step shrinks the gradient, orange if it grows it',10,24,c.mut,'11px sans-serif');
  const oy=110,H=190,lo=-6,hi=4,py=v=>oy+(hi-Math.max(lo,Math.min(hi,Math.log10(Math.max(v,1e-12)))))/(hi-lo)*H;
  for(let e=lo;e<=hi;e+=2){line(x,26,py(10**e),x.W-14,py(10**e),e===1?c.grid:c.grid);txt(x,'1e'+e,0,py(10**e)+4,c.mut,'9px ui-monospace,monospace')}
  line(x,26,py(1),x.W-14,py(1),c.axis,1.5,[5,4]);
  for(let t=1;t<=T;t++){const X=26+(t-.5)*cw,v=g[t],Y=py(v),col2=v<.1?c.red:v>3?c.org:c.grn;x.fillStyle=alpha(col2,.8);x.fillRect(X-cw*.3,Math.min(Y,py(1)),cw*.6,Math.max(2,Math.abs(py(1)-Y)));
   dot(x,X,py(f**(T-t)),4.5,c.pur)}
  txt(x,'gradient reaching step t (relative to the last step)',30,oy-4,c.mut,'11px sans-serif');
  read(root,`<span class="${g[1]<.1?'c-red':g[1]>3?'c-org':'c-grn'}">RNN: gradient at t=1 is ${fmt(g[1])} × the final one</span><span class="c-pur">LSTM path f^${T-1} = ${fmt(f**(T-1))}</span><span>${g[1]<.1?'vanishing: the first input can hardly influence learning':g[1]>3?'growing or exploding: unstable updates':'roughly balanced (hard to keep for long sequences)'}</span>`)}
 bind(root,draw);reg(draw);draw()}};

/* ---------- section 6: memory needed to train ---------- */
labs.mem={html:`<div class="lab"><h3>Lab · Will it fit on the GPU? Memory for weights, gradients and optimiser state</h3><p class="hint">Training stores <b>more than the weights</b>: one gradient per weight, plus whatever the optimiser remembers (Adam keeps two numbers per weight). Pick a model size and compare recipes. Bars show gigabytes of <i>persistent state</i> only; the activations saved for backpropagation come on top and grow with batch size and sequence length. Dashed lines mark common GPU memory sizes.</p><canvas></canvas>
<div class="ctl">${sel('m','parameters',[[.125,'125 M'],[1,'1 B'],[7,'7 B'],[13,'13 B'],[70,'70 B'],[405,'405 B']],7)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,330);
 const REC=[['AdamW, everything in fp32',[['weights',4],['gradients',4],['Adam m, v',8]]],['Mixed precision (bf16 + fp32 master)',[['bf16 weights',2],['bf16 gradients',2],['fp32 master weights',4],['Adam m, v',8]]],['Pure bf16 AdamW',[['weights',2],['gradients',2],['Adam m, v',4]]],['SGD + momentum, fp32',[['weights',4],['gradients',4],['momentum',4]]],['Inference only, bf16',[['weights',2]]],['Inference only, 4-bit',[['weights',.5]]]];
 const COL=['acc','org','pur','grn'];
 function draw(){const c=col(),P=+root.querySelector('#m').value,tot=REC.map(r=>r[1].reduce((s,q)=>s+q[1],0)*P),mx=Math.max(...tot)*1.04,L=210,Rr=84,px=g=>L+g/mx*(x.W-L-Rr);x.clearRect(0,0,x.W,x.H);
  [24,80,640].forEach(g=>{if(g<mx){line(x,px(g),8,px(g),x.H-26,c.axis,1.2,[5,4]);txt(x,g+' GB',px(g)-18,x.H-10,c.mut,'11px sans-serif')}});
  REC.forEach((r,i)=>{const y=14+i*50;let g0=0;txt(x,r[0],6,y+17,c.txt,'12px sans-serif');
   r[1].forEach((q,k)=>{const w=q[1]*P,wp=px(g0+w)-px(g0);x.fillStyle=c[COL[k]];x.fillRect(px(g0),y,Math.max(1,wp-1),24);if(wp>58)txt(x,q[0],px(g0)+5,y+16,'#fff','10px sans-serif');g0+=w});
   txt(x,`${tot[i]>=100?tot[i].toFixed(0):tot[i].toFixed(1)} GB`,Math.min(px(tot[i])+6,x.W-70),y+17,c.txt,'bold 12px ui-monospace,monospace')});
  const t=tot[1];read(root,`<span>${REC[1][1].reduce((s,q)=>s+q[1],0)} bytes per parameter when training with AdamW</span><span class="c-org">mixed-precision training of ${P>=1?P+' B':P*1000+' M'} ⇒ ${t.toFixed(t<10?1:0)} GB (≥ ${Math.ceil(t/80)} × 80 GB GPU${Math.ceil(t/80)>1?'s':''} before activations)</span><span>bf16 inference: ${(2*P).toFixed(P<5?1:0)} GB</span>`)}
 root.querySelector('#m').onchange=draw;reg(draw);draw()}};

/* ---------- section 7: debugging — real training curves under different mistakes ---------- */
const SC={
 healthy:{n:80,noise:1,hl:[8,8],opt:'sgd',lr:.3,bs:16,steps:400,zero:true,msg:'<b>Healthy.</b> Both curves fall together and flatten; validation sits a little above training. Nothing to fix.'},
 high:{n:80,noise:1,hl:[8,8],opt:'sgd',lr:5,bs:16,steps:400,zero:true,msg:'<b>Learning rate too high.</b> The loss jumps far above its starting value and bounces or stays high. Divide the learning rate by 3–10, add warm-up, clip gradients.'},
 low:{n:80,noise:1,hl:[8,8],opt:'sgd',lr:.003,bs:16,steps:400,zero:true,msg:'<b>Learning rate too low.</b> The loss is falling, but so slowly that after 400 steps it has barely moved from where it started (≈ 0.7). Raise the learning rate until it drops quickly but still smoothly.'},
 overfit:{n:24,noise:3,hl:[32,32],opt:'adam',lr:.01,bs:24,steps:400,zero:true,msg:'<b>Overfitting.</b> Training loss goes to ≈ 0 while validation loss turns around and climbs: the network memorised 24 noisy points. Get more data, add weight decay or dropout, shrink the model, or stop at the validation minimum.'},
 nozero:{n:80,noise:1,hl:[8,8],opt:'sgd',lr:.3,bs:16,steps:400,zero:false,msg:'<b>Forgot to zero the gradients.</b> Every step now uses the <i>sum of all earlier gradients</i>, an uncontrolled, ever-growing step: loss lurches around instead of settling. Zero the gradients once per step.'},
 shuffled:{n:80,noise:1,hl:[8,8],opt:'sgd',lr:.3,bs:16,steps:400,zero:true,shuffle:true,msg:'<b>Inputs and labels no longer match.</b> Loss hovers around ln 2 ≈ 0.69, a coin flip on every point, and validation never genuinely improves: the model has nothing real to learn. Look for a data-pipeline bug (misaligned labels, shuffling X without y).'},
 onebatch:{n:8,noise:1,hl:[16,16],opt:'adam',lr:.01,bs:8,steps:300,zero:true,msg:'<b>Overfit-one-batch test passed.</b> With only 8 examples, training loss falls to ≈ 0, so the forward pass, loss, backward pass and update all work. (Validation is irrelevant here: the goal is just to prove the plumbing.) Failing this test means a bug, not a hard problem.'}};
labs.curves={html:`<div class="lab"><h3>Lab · Reading loss curves</h3><p class="hint">Each button trains a small real network (2 → 8 → 8 → 1, tanh) on the circle dataset, with one deliberate mistake, and plots <b class="c-acc">training loss</b> and <b class="c-org">validation loss</b> (loss on 200 held-out points). Learn what each failure looks like, then check it against the diagnosis underneath.</p><canvas></canvas>
<div class="ctl">${sel('sc','scenario',[['healthy','healthy run'],['high','learning rate too high'],['low','learning rate too low'],['overfit','overfitting a tiny dataset'],['nozero','forgot to zero gradients'],['shuffled','labels misaligned (bug)'],['onebatch','overfit-one-batch test']],'healthy')}<button id="go">▶ Train</button></div><div class="read"></div><div class="callout" id="dx" style="margin-top:12px"></div></div>`,
init(root,reg){const x=cv(root,640,300),L=44,B=26,T=14,Rr=14;let hist=[],cfg=SC.healthy,T0=null;
 const $=id=>root.querySelector('#'+id),F=frame(root,()=>{step()});let net,trX,trY,vaX,vaY,r,t=0;
 function setup(){cfg=SC[$('sc').value];const d=makeData('circle',cfg.n,cfg.noise,5),v=makeData('circle',200,cfg.noise,105);trX=d.X;trY=d.Y.slice();vaX=v.X;vaY=v.Y;
  if(cfg.shuffle){const q=rng(9);for(let i=trY.length-1;i>0;i--){const j=Math.floor(q()*(i+1));[trY[i],trY[j]]=[trY[j],trY[i]]}}
  net=new Net([2,...cfg.hl,1],'tanh',3);r=rng(4);t=0;hist=[];$('dx').innerHTML='Press ▶ Train.';rec()}
 function rec(){const a=net.eval(trX,trY),b=net.eval(vaX,vaY);hist.push([t,a.loss,b.loss,a.acc,b.acc])}
 function step(){for(let k=0;k<8&&t<cfg.steps;k++){const idx=cfg.bs>=cfg.n?[...Array(cfg.n).keys()]:Array.from({length:cfg.bs},()=>Math.floor(r()*cfg.n));net.train(trX,trY,idx,cfg.opt,cfg.lr,cfg.zero);t++}
  rec();if(t>=cfg.steps){F.stop();$('go').textContent='▶ Train again';$('dx').innerHTML=cfg.msg}draw()}
 function draw(){const c=col();x.clearRect(0,0,x.W,x.H);const ymax=Math.max(1,Math.min(4,...[Math.max(...hist.map(h=>Math.max(h[1],h[2])))])),px=s=>L+s/cfg.steps*(x.W-L-Rr),py=v=>T+(1-Math.min(v,ymax)/ymax)*(x.H-B-T);
  for(let k=0;k<=ymax+.01;k+=ymax>2?1:.5){line(x,L,py(k),x.W-Rr,py(k),c.grid);txt(x,k.toFixed(1),10,py(k)+4,c.mut,'11px sans-serif')}
  line(x,L,py(Math.log(2)),x.W-Rr,py(Math.log(2)),alpha(c.mut,.7),1.2,[4,4]);txt(x,'ln 2 = coin flip',x.W-110,py(Math.log(2))-5,c.mut,'10px sans-serif');
  [[1,c.acc],[2,c.org]].forEach(([k,color])=>{x.beginPath();hist.forEach((h,i)=>{const X=px(h[0]),Y=py(h[k]);i?x.lineTo(X,Y):x.moveTo(X,Y)});x.strokeStyle=color;x.lineWidth=2.4;x.stroke()});
  txt(x,'training step →',x.W-100,x.H-8,c.mut,'11px sans-serif');txt(x,'loss',L+6,T+12,c.mut,'11px sans-serif');
  const h=hist[hist.length-1];read(root,`<span>step ${h[0]} / ${cfg.steps}</span><span class="c-acc">train loss ${fmt(h[1])} · acc ${(h[3]*100).toFixed(0)}%</span><span class="c-org">validation loss ${fmt(h[2])} · acc ${(h[4]*100).toFixed(0)}%</span>`)}
 $('sc').onchange=()=>{F.stop();$('go').textContent='▶ Train';setup();draw()};
 $('go').onclick=()=>{if(F.on){F.stop();$('go').textContent='▶ Train';return}if(t>=cfg.steps){setup()}F.start();$('go').textContent='⏸ Pause'};
 reg(draw);setup();draw()}};

/* ---------- section 8: why depth helps, representations, landscapes ---------- */
labs.approx={html:`<div class="lab"><h3>Lab · Universal approximation: bending a line with ReLU hinges</h3><p class="hint">A hidden layer of N ReLU neurons computes N "hinges" max(0, x − kᵢ) (flat, then rising). Adding hinges with the right weights gives a <b class="c-acc">piecewise-linear curve with N straight segments</b> that can hug any smooth <b>target</b> (grey). Here the weights are chosen by simple interpolation so you can see the principle; training would find similar ones. Add neurons and watch the maximum error fall.</p><canvas></canvas>
<div class="ctl">${sel('f','target function',[['sin','sin(4x)'],['sq','x²'],['bump','bump e^(−8x²)'],['abs','|x|·sin(6x)']],'sin')}${slider('n','hidden ReLU neurons N',1,24,1,3)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300),F={sin:v=>Math.sin(4*v),sq:v=>v*v,bump:v=>Math.exp(-8*v*v),abs:v=>Math.abs(v)*Math.sin(6*v)},pad=30;
 function draw(){const c=col(),f=F[root.querySelector('#f').value],n=val(root,'n');x.clearRect(0,0,x.W,x.H);
  const ys=[];for(let i=0;i<=200;i++)ys.push(f(-1+i/100));const lo=Math.min(...ys)-.1,hi=Math.max(...ys)+.1,px=u=>pad+(u+1)/2*(x.W-2*pad),py=v=>x.H-pad-(v-lo)/(hi-lo)*(x.H-2*pad);
  line(x,px(-1),py(0),px(1),py(0),c.axis);line(x,px(0),py(lo),px(0),py(hi),c.axis);
  const K=Array.from({length:n+1},(_,k)=>-1+2*k/n),V=K.map(f),ap=u=>{const k=Math.min(n-1,Math.max(0,Math.floor((u+1)/2*n)));return V[k]+(V[k+1]-V[k])*(u-K[k])/(K[k+1]-K[k])};
  x.beginPath();for(let i=0;i<=400;i++){const u=-1+i/200;i?x.lineTo(px(u),py(f(u))):x.moveTo(px(u),py(f(u)))}x.strokeStyle=alpha(c.mut,.8);x.lineWidth=5;x.stroke();
  x.beginPath();for(let i=0;i<=400;i++){const u=-1+i/200;i?x.lineTo(px(u),py(ap(u))):x.moveTo(px(u),py(ap(u)))}x.strokeStyle=c.acc;x.lineWidth=2.5;x.stroke();
  K.forEach((k,i)=>dot(x,px(k),py(V[i]),4,c.org));
  let err=0;for(let i=0;i<=800;i++){const u=-1+i/400;err=Math.max(err,Math.abs(ap(u)-f(u)))}
  txt(x,'target',pad+4,16,c.mut,'bold 12px sans-serif');txt(x,'network output',pad+60,16,c.acc,'bold 12px sans-serif');txt(x,'● kinks (where a hinge bends the line)',pad+170,16,c.org,'12px sans-serif');
  read(root,`<span>${n} hidden neurons → ${n} straight segments</span><span>parameters: ${3*n+1}</span><span class="${err<.05?'c-grn':'c-org'}">max error ${err.toFixed(4)}</span>`)}
 bind(root,draw);root.querySelector('#f').onchange=draw;reg(draw);draw()}};

labs.fold={html:`<div class="lab"><h3>Lab · Depth folds space: 2L neurons, 2<sup>L</sup> pieces</h3><p class="hint">One tiny layer of two ReLU units computes the "tent" function: a ramp up to the middle, then a ramp down. Feed its output into another identical layer and the tent is applied to itself: the graph folds over again. Each extra layer <b>doubles</b> the number of linear pieces but adds only 2 neurons. A <i>single</i> wide layer needs about one neuron per extra piece. Slide the depth and count the pieces.</p><canvas></canvas>
<div class="ctl">${slider('L','layers L',1,7,1,3)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300),pad=36,tent=v=>2*Math.max(v,0)-4*Math.max(v-.5,0);
 const g=(v,L)=>{for(let i=0;i<L;i++)v=tent(v);return v};
 function draw(){const c=col(),L=val(root,'L'),W=x.W-2*pad,H=x.H-2*pad,px=u=>pad+u*W,py=v=>pad+H-v*H;x.clearRect(0,0,x.W,x.H);
  line(x,px(0),py(0),px(1),py(0),c.axis);line(x,px(0),py(0),px(0),py(1),c.axis);[0,.5,1].forEach(v=>{txt(x,String(v),4,py(v)+4,c.mut,'11px sans-serif');txt(x,String(v),px(v)-4,x.H-12,c.mut,'11px sans-serif')});
  if(L>1){x.beginPath();for(let i=0;i<=1600;i++){const u=i/1600;i?x.lineTo(px(u),py(g(u,L-1))):x.moveTo(px(u),py(g(u,L-1)))}x.strokeStyle=alpha(c.mut,.5);x.lineWidth=1.5;x.stroke()}
  x.beginPath();for(let i=0;i<=1600;i++){const u=i/1600;i?x.lineTo(px(u),py(g(u,L))):x.moveTo(px(u),py(g(u,L)))}x.strokeStyle=c.acc;x.lineWidth=3;x.stroke();
  for(let k=0;k<=2**L;k++){const u=k/2**L;dot(x,px(u),py(k%2?1:0),k%2?3.5:3,k%2?c.org:c.red)}
  read(root,`<span class="c-acc">${L} layer${L>1?'s':''} × 2 units = ${2*L} ReLU neurons</span><span class="c-org">${2**L} linear pieces</span><span>one hidden layer with ${2*L} neurons: at most ${2*L+1} pieces</span>`)}
 bind(root,draw);reg(draw);draw()}};

labs.manifold={html:`<div class="lab"><h3>Lab · What the hidden layer learns: untangling the data</h3><p class="hint">A 2 → 2 → 1 network is trained live. <b>Left</b>: the original plane with the data and the network's overall decision regions. <b>Right</b>: the same points after the hidden layer, plotted at their new coordinates (h₁, h₂). In this new space a <i>single straight line</i> (the output neuron) separates the classes, which was impossible in the original plane. That is what hidden layers do: they learn a representation in which the problem becomes easy. If it ever gets stuck at a lower accuracy, press Re-initialise: two hidden neurons leave very little slack, so some starting points are unlucky.</p><canvas></canvas>
<div class="ctl">${sel('ds','data',[['xor','XOR'],['moons','two moons']],'xor')}<button id="go">▶ Train</button><button class="ghost" id="rs">Re-initialise</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,350),$=id=>root.querySelector('#'+id),hm=document.createElement('canvas');hm.width=hm.height=40;const hx=hm.getContext('2d');
 let net,d,seed=0,steps=0,r=rng(8);const GOOD=[4,6,11,12,13,15,16,17,19,20,22,25];const S=290,A=[10,40],Bx=[340,40];
 const F=frame(root,()=>{for(let k=0;k<5;k++)net.train(d.X,d.Y,Array.from({length:20},()=>Math.floor(r()*d.X.length)),'adam',.05);steps+=5;draw()});
 function build(){F.stop();$('go').textContent='▶ Train';d=makeData($('ds').value,160,1,7);net=new Net([2,2,1],'tanh',GOOD[seed++%GOOD.length]);steps=0;draw()}
 function draw(){const c=col(),bg=rgb(css('--canvas')),c0=rgb(c.acc),c1=rgb(c.org);x.clearRect(0,0,x.W,x.H);
  const img=hx.createImageData(40,40);for(let j=0;j<40;j++)for(let i=0;i<40;i++){const u=-1.1+(i+.5)/40*2.2,v=1.1-(j+.5)/40*2.2,p=net.fwd([u,v]);img.data.set([...mix3(bg,mix3(c0,c1,p),.6),255],(j*40+i)*4)}
  hx.putImageData(img,0,0);x.imageSmoothingEnabled=true;x.drawImage(hm,A[0],A[1],S,S);
  const V=net.W[1],cb=net.b[1][0],img2=hx.createImageData(40,40);
  for(let j=0;j<40;j++)for(let i=0;i<40;i++){const u=-1.1+(i+.5)/40*2.2,v=1.1-(j+.5)/40*2.2,p=1/(1+Math.exp(-(V[0]*u+V[1]*v+cb)));img2.data.set([...mix3(bg,mix3(c0,c1,p),.6),255],(j*40+i)*4)}
  hx.putImageData(img2,0,0);x.drawImage(hm,Bx[0],Bx[1],S,S);
  [A,Bx].forEach(o=>{x.strokeStyle=c.axis;x.lineWidth=1;x.strokeRect(o[0],o[1],S,S)});
  txt(x,'input plane (x, y)',A[0],28,c.mut,'12px sans-serif');txt(x,'hidden plane (h₁, h₂): a straight line separates',Bx[0]-30,28,c.mut,'12px sans-serif');
  d.X.forEach((p,i)=>{net.fwd(p);const h=net.H[1],a=[A[0]+(p[0]+1.1)/2.2*S,A[1]+(1.1-p[1])/2.2*S],b=[Bx[0]+(h[0]+1.1)/2.2*S,Bx[1]+(1.1-h[1])/2.2*S],color=d.Y[i]?c.org:c.acc;
   [a,b].forEach(q=>{dot(x,q[0],q[1],4.2,color);x.lineWidth=1;x.strokeStyle=alpha(c.txt,.5);x.beginPath();x.arc(q[0],q[1],4.2,0,7);x.stroke()})});
  if(Math.abs(V[1])>1e-6){const y=u=>-(V[0]*u+cb)/V[1],q=u=>[Bx[0]+(u+1.1)/2.2*S,Bx[1]+(1.1-y(u))/2.2*S];const a=q(-1.1),b=q(1.1);x.save();x.beginPath();x.rect(Bx[0],Bx[1],S,S);x.clip();line(x,a[0],a[1],b[0],b[1],c.red,2.5);x.restore()}
  const e=net.eval(d.X,d.Y);read(root,`<span>steps=${steps}</span><span class="c-acc">loss ${e.loss.toFixed(3)}</span><span class="${e.acc>.97?'c-grn':'c-org'}">accuracy ${(e.acc*100).toFixed(0)}%</span><span>parameters: 9</span>`)}
 $('ds').onchange=build;$('rs').onclick=build;$('go').onclick=()=>{if(F.on){F.stop();$('go').textContent='▶ Train'}else{F.start();$('go').textContent='⏸ Pause'}};
 reg(draw);build()}};

labs.landscape={html:`<div class="lab"><h3>Lab · A non-convex loss landscape and noisy SGD</h3><p class="hint">Unlike the single bowl of linear regression, this two-parameter loss has <b>two valleys</b> (the left one is deeper), a <b>saddle</b> between them and small bumps. Click the surface to choose a start, then press <i>Run</i>. SGD noise (random gradient error from mini-batches) and momentum change where the ball ends up. <i>Run 4 random starts</i> shows that different initialisations settle into different valleys. Orbit with the mouse and follow the thin coloured paths.</p><div class="three"></div>
<div class="ctl">${slider('lr','learning rate',.01,.2,.005,.05)}${slider('nz','gradient noise σ',0,2,.05,.4)}${slider('mo','momentum β',0,.95,.05,.5)}</div>
<div class="ctl"><button id="run">▶ Run from marker</button><button class="ghost" id="r4">Run 4 random starts</button><button class="ghost" id="clr">Clear</button><button class="ghost" id="top">Top view</button></div><div class="read"></div></div>`,
init(root,reg){import('../assets/three-lab.js').then(({surface3d,palette})=>{
 const f=(x,y)=>(x*x-1)**2+.35*y*y+.15*x*y+.18*x+.05*Math.sin(4*x)*Math.sin(4*y);
 const gr=(x,y)=>[4*x*(x*x-1)+.15*y+.18+.2*Math.cos(4*x)*Math.sin(4*y),.7*y+.15*x+.2*Math.sin(4*x)*Math.cos(4*y)];
 let start=[1.6,1.4],runs=[],tm=null;const cl=q=>[Math.max(-2,Math.min(2,q[0])),Math.max(-2,Math.min(2,q[1]))];
 const S=surface3d(root.querySelector('.three'),{f,xr:[-2,2],yr:[-2,2],height:4,curve:'sqrt',onPick:(x,y)=>{clearInterval(tm);start=cl([x,y]);runs=[];show()}});
 const T=S.THREE,names=['acc','org','pur','grn'],pal=()=>palette(),balls=names.map(n=>S.ball(pal()[n],.22)),trs=names.map(n=>S.trail(pal()[n],420)),sb=S.ball(pal().red,.3);
 const lift=p=>S.P(...cl(p)).add(new T.Vector3(0,.18,0));
 function show(){sb.position.copy(lift(start));balls.forEach((b,i)=>{b.visible=!!runs[i]});
  runs.forEach((r,i)=>{trs[i].set(r.path.map(q=>S.P(...cl(q))));balls[i].position.copy(lift(r.w))});for(let i=runs.length;i<4;i++)trs[i].set([]);
  read(root,runs.length?runs.map((r,i)=>`<span class="c-${names[i]}">run ${i+1}: (${r.w[0].toFixed(2)}, ${r.w[1].toFixed(2)}) loss ${f(...cl(r.w)).toFixed(3)}</span>`).join(''):`<span>start = (${start[0].toFixed(2)}, ${start[1].toFixed(2)}) · loss ${f(...start).toFixed(3)}</span><span>valleys near (−1, 0.2) [deeper] and (1, −0.2)</span>`)}
 function go(starts){clearInterval(tm);const rr=rng(Date.now()%100000),lr=val(root,'lr'),sg=val(root,'nz'),b=val(root,'mo');runs=starts.map(s=>({w:[...s],v:[0,0],path:[[...s]]}));let t=0;
  tm=setInterval(()=>{t++;runs.forEach(r=>{const g=gr(...cl(r.w));r.v=[b*r.v[0]+g[0]+sg*gauss(rr),b*r.v[1]+g[1]+sg*gauss(rr)];r.w=cl([r.w[0]-lr*r.v[0],r.w[1]-lr*r.v[1]]);r.path.push([...r.w])});show();if(t>260)clearInterval(tm)},40)}
 root.querySelector('#run').onclick=()=>go([start]);
 root.querySelector('#r4').onclick=()=>{const rr=rng(Date.now()%9973);go(Array.from({length:4},()=>[rr()*3.6-1.8,rr()*3.6-1.8]))};
 root.querySelector('#clr').onclick=()=>{clearInterval(tm);runs=[];show()};
 root.querySelector('#top').onclick=()=>{S.camera.position.set(0,17,.01);S.controls.target.set(0,0,0)};
 bind(root,()=>{});
 reg(()=>{S.recolor();const c=pal();balls.forEach((b,i)=>b.material.color.set(c[names[i]]));trs.forEach((t,i)=>t.color(c[names[i]]));sb.material.color.set(c.red)});
 show()})}};

export default {
  id: 'deep-learning',
  startAt: 0,
  title: 'Deep learning',
  summary: 'From a single neuron to modern networks: perceptrons, MLPs and backpropagation by hand, a working autograd engine, activations, initialisation, normalisation and dropout, optimisers and schedules, CNNs/RNNs/LSTMs, PyTorch training loops, debugging, and the intuition behind depth and loss landscapes.',
  labs,
  sections: [
  /* ------------------------------------------------------------------ 0 */
  {id:'neuron', title:'From neuron to network',
   hook:'A neural network is a very large pile of very simple voters. Meet one voter, see exactly what it can and cannot do, and see why stacking voters, with one crucial twist, changes everything.',
   blocks:[
    {h:'What "deep learning" means', html:R`
      <p><b>Machine learning</b> is the idea of <em>not</em> writing the rules yourself. Instead you show the computer many examples of inputs with the right answers, and let it adjust its own internal numbers until its answers match. A program that works this way has two parts: a fixed <b>shape</b> (a formula with blanks) and the <b>parameters</b> (the numbers that fill the blanks). <b>Training</b> is the search for good parameters.</p>
      <p>A <b>neural network</b> is one particular, very flexible shape built by wiring together many copies of one tiny unit, the <b>neuron</b>, in <b>layers</b>. <b>Deep learning</b> just means networks with many layers. Layer after layer, the network turns raw input (pixels, characters, tokens) into more and more useful descriptions of it. Those intermediate descriptions are called <b>features</b> or <b>representations</b>, and the central surprise of the field is that the network <i>learns them itself</i> instead of a human designing them.</p>
      <div class="analogy"><b>Picture it:</b> a huge mixing console with millions of knobs. The wiring (the shape) is fixed; training is the process of nudging every knob a tiny bit, over and over, in whichever direction makes the output sound closer to the recording you wanted.</div>
      <div class="callout"><b>In LLMs:</b> a large language model is exactly this: a deep network with billions of knobs (parameters), trained by the loop from the Math for AI topic (predict, score, find the direction, nudge). Everything on this page is the machinery inside that loop.</div>`},
    {h:'One neuron: a weighted vote', html:R`
      <p>A <b>neuron</b> takes several numbers in, decides how much each one matters, adds them up, and produces one number out. It has two kinds of parameters:</p>
      <ul><li><b>weights</b> $w_1,w_2,\dots$: one per input, saying how much that input matters and in which direction (a negative weight votes <i>against</i>);</li><li>a <b>bias</b> $b$: a baseline that is added regardless of the inputs (how easily the neuron says "yes").</li></ul>
      $$z=w_1x_1+w_2x_2+\dots+w_nx_n+b=\mathbf{w}\cdot\mathbf{x}+b\qquad\qquad \hat y=f(z)$$
      <p>$z$ is the neuron's <b>pre-activation</b> (its raw score), $f$ is the <b>activation function</b> that turns the score into the output $\hat y$ ("y-hat": a prediction). The earliest neuron, the <b>perceptron</b> (Rosenblatt, 1958), uses the <b>step function</b>: output 1 if $z>0$, otherwise 0. Notice $z$ is exactly the dot product from the Math for AI topic plus a constant: the neuron asks "how much does this input point in the direction I have learned to detect?".</p>
      <div class="analogy"><b>Picture it:</b> deciding whether to go to a party. Inputs: "friends are going" ($x_1$), "it is raining" ($x_2$), each 0 or 1. Weights: how much each matters to <i>you</i> (+2 for friends, −1 for rain). Bias: your baseline mood (−1.5: you are lazy by default). Go if the total score is above zero.</div>
      <p><b>Geometry.</b> With two inputs, the equation $w_1x_1+w_2x_2+b=0$ is a straight line in the $(x_1,x_2)$ plane. The weights $(w_1,w_2)$ point perpendicular to the line, towards the "output 1" side; the bias slides the line away from the origin. So <b>one neuron can only cut the plane with one straight line</b>. Play with it:</p>`},
    {kind:'example', h:'An AND gate as one neuron', html:R`
      <p>AND outputs 1 only when both inputs are 1. Choose $w=(1,1)$ and $b=-1.5$ (the neuron needs both votes to overcome a lazy baseline):</p>
      <table><tr><th>$x_1$</th><th>$x_2$</th><th>$z=x_1+x_2-1.5$</th><th>output (step)</th><th>wanted</th></tr>
      <tr><td>0</td><td>0</td><td>−1.5</td><td>0</td><td>0 ✓</td></tr><tr><td>0</td><td>1</td><td>−0.5</td><td>0</td><td>0 ✓</td></tr>
      <tr><td>1</td><td>0</td><td>−0.5</td><td>0</td><td>0 ✓</td></tr><tr><td>1</td><td>1</td><td>+0.5</td><td>1</td><td>1 ✓</td></tr></table>
      <p>One vote is worth 1, two votes are worth 2, and the threshold sits at 1.5, so only both together pass. In code:</p>
      ~~~python
import numpy as np

def neuron(x, w, b):
    z = np.dot(w, x) + b        # weighted vote
    return 1 if z > 0 else 0    # step activation

w, b = np.array([1.0, 1.0]), -1.5
for x in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    print(x, '->', neuron(np.array(x), w, b))
~~~
      ~~~out
(0, 0) -> 0
(0, 1) -> 0
(1, 0) -> 0
(1, 1) -> 1
~~~`},
    {lab:'neuron'},
    {h:'Learning the weights: the perceptron rule', html:R`
      <p>Choosing weights by hand does not scale. The perceptron comes with a learning rule: go through the examples; whenever the neuron is <b>wrong</b>, nudge the weights so it would have been closer for that example.</p>
      $$\mathbf{w}\leftarrow\mathbf{w}+\eta\,(y-\hat y)\,\mathbf{x}\qquad\qquad b\leftarrow b+\eta\,(y-\hat y)$$
      <p>$y$ is the true answer, $\hat y$ the prediction and $\eta$ ("eta") the learning rate (here 1). Read it as: the error $y-\hat y$ is $+1$ (said 0, should be 1), $-1$ (said 1, should be 0) or $0$ (correct, no change). If the neuron said 0 but should say 1, <i>add the input to the weights</i>: next time the same input produces a larger $z$. If it said 1 wrongly, subtract.</p>
      ~~~python
import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])                       # AND
w, b = np.zeros(2), 0.0
for epoch in range(1, 21):                       # one epoch = one pass over all examples
    mistakes = 0
    for xi, yi in zip(X, y):
        pred = 1 if w @ xi + b > 0 else 0
        e = yi - pred                            # +1, 0 or -1
        if e != 0:
            w = w + e * xi
            b = b + e
            mistakes += 1
    print(epoch, w, b, mistakes)
    if mistakes == 0:
        break
~~~
      ~~~out
1 [1. 1.] 1.0 1
2 [2. 1.] 0.0 3
3 [2. 1.] -1.0 3
4 [2. 2.] -1.0 2
5 [2. 1.] -2.0 1
6 [2. 1.] -2.0 0
~~~
      <p>Starting from all zeros, it makes 1, 3, 3, 2, 1 mistakes and then none: the final neuron is $z=2x_1+x_2-2$, which really is an AND gate (check $(1,0)$: $z=0$, not above 0, so output 0 ✓). The <b>Run one epoch</b> button in the lab above does exactly this.</p>`},
    {kind:'example', h:'The wall: XOR cannot be drawn with one line', html:R`
      <p><b>XOR</b> ("exclusive or") answers 1 when the two inputs <i>differ</i>: $(0,1)$ and $(1,0)$ give 1, while $(0,0)$ and $(1,1)$ give 0. On the plane, the two 1s sit on one diagonal and the two 0s on the other. No single straight line puts both 1s on one side and both 0s on the other (try it in the lab: choose XOR and hunt for 4/4). In 1969 Minsky and Papert pointed out this limitation, and enthusiasm for neural networks collapsed for years.</p>
      <p>The escape is to use <b>two layers</b>. Let two neurons look at the input and each compute something simple, then let a third neuron combine them: $h_1=\text{OR}(x_1,x_2)$ ("at least one is 1"), $h_2=\text{NAND}(x_1,x_2)$ ("not both are 1"), and output $=\text{AND}(h_1,h_2)$. "At least one, but not both" is exactly XOR.</p>
      ~~~python
import numpy as np
step = lambda z: (z > 0).astype(int)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
h1 = step(X @ np.array([1, 1]) - 0.5)        # OR  : fires if x1 + x2 > 0.5
h2 = step(X @ np.array([-1, -1]) + 1.5)      # NAND: fires unless both are 1
out = step(h1 + h2 - 1.5)                    # AND of the two hidden neurons
for x, a, b, o in zip(X, h1, h2, out):
    print(x, 'hidden =', (int(a), int(b)), '-> XOR =', o)
~~~
      ~~~out
[0 0] hidden = (0, 1) -> XOR = 0
[0 1] hidden = (1, 1) -> XOR = 1
[1 0] hidden = (1, 1) -> XOR = 1
[1 1] hidden = (1, 0) -> XOR = 0
~~~
      <p>Look at the hidden pairs: $(0,1),(1,1),(1,1),(1,0)$. In the new coordinates $(h_1,h_2)$ the two XOR=1 inputs both land on $(1,1)$ and the two XOR=0 inputs land on $(0,1)$ and $(1,0)$, which <i>can</i> be separated by one line ($h_1+h_2>1.5$). The hidden layer did not solve the problem: it <b>re-described the inputs</b> so that the last neuron's job became easy. That is the whole point of depth.</p>`},
    {h:'Why layers need a non-linearity', html:R`
      <p>A natural worry: if each layer just computes weighted sums, couldn't we merge all layers into one? Yes, and that is precisely what happens <b>if the activation is linear</b> (the identity). A layer is a matrix multiplication, $\mathbf{x}\mapsto W\mathbf{x}$; two of them in a row are $W_2(W_1\mathbf{x})=(W_2W_1)\mathbf{x}$, which is one matrix. Depth without a non-linearity buys nothing; all the power of the XOR network came from the step function between its layers.</p>
      ~~~python
import numpy as np
relu = lambda z: np.maximum(z, 0)
W1 = np.array([[1., 2.], [0., -1.], [3., 1.]])     # layer 1: 2 inputs -> 3 numbers
W2 = np.array([[1., 0., 2.], [-1., 1., 0.]])       # layer 2: 3 numbers -> 2 outputs
x  = np.array([1., 2.])

print('two linear layers :', W2 @ (W1 @ x))
print('one merged matrix :', (W2 @ W1) @ x)
print('merged matrix W2W1:\n', W2 @ W1)

x2 = -x                                            # the opposite input
print('linear   f(-x)    :', W2 @ (W1 @ x2), '= -f(x)')
print('with ReLU f(x)    :', W2 @ relu(W1 @ x))
print('with ReLU f(-x)   :', W2 @ relu(W1 @ x2), '(not -f(x) = [-15.  5.])')
~~~
      ~~~out
two linear layers : [15. -7.]
one merged matrix : [15. -7.]
merged matrix W2W1:
 [[ 7.  4.]
 [-1. -3.]]
linear   f(-x)    : [-15.   7.] = -f(x)
with ReLU f(x)    : [15. -5.]
with ReLU f(-x)   : [0. 2.] (not -f(x) = [-15.  5.])
~~~
      <p>The two linear layers equal one $2\times2$ matrix, and a purely linear map must respond to $-\mathbf{x}$ with exactly $-f(\mathbf{x})$. Inserting a ReLU ($\max(0,z)$) between them breaks that rigid behaviour: the network is now free to bend. <b>Rule of thumb: every learned linear layer is followed by a simple non-linear function, otherwise the stack collapses.</b> Section 3 surveys the choices.</p>
      <div class="callout"><b>In LLMs:</b> inside every Transformer block sits a small two-layer network (the "MLP block") whose hidden layer has an activation function (GELU or a gated variant). Remove those activations and the block's two matrices would merge into one, wasting most of the parameters.</div>`},
    {h:'Going deeper: does the perceptron rule always finish?', html:R`
      <p>If the examples <b>can</b> be separated by some line (they are <i>linearly separable</i>), the perceptron rule is guaranteed to stop after finitely many mistakes (Novikoff, 1962). The bound: if every input lies within distance $R$ of the origin and some perfect line has <b>margin</b> $\gamma$ (every point is at least $\gamma$ from it, with the weight vector of length 1), the rule makes at most $(R/\gamma)^2$ mistakes, <i>regardless of how many examples there are</i>.</p>
      <p><b>Worked:</b> inputs inside the unit circle ($R=1$) and a perfect separator with margin $\gamma=0.1$: at most $(1/0.1)^2=100$ mistakes in total. Halve the margin to 0.05 and the bound quadruples to 400: tightly packed classes are harder. If the data are <i>not</i> separable (XOR, or just noisy labels), the rule never settles. This is one reason modern training does not look at one mistake at a time, but measures a smooth <b>loss</b> over a batch and follows its gradient (sections 1 and 4).</p>`}
   ],
   terms:[
    ['Parameters','The adjustable numbers (weights and biases) that training changes.'],
    ['Neuron','Computes $z=\\mathbf{w}\\cdot\\mathbf{x}+b$ and passes it through an activation function.'],
    ['Weight / bias','Weight: importance of one input. Bias: baseline offset that shifts the decision boundary.'],
    ['Activation function','The simple function applied to $z$ (step, ReLU, tanh, …). Non-linear, so layers cannot collapse.'],
    ['Perceptron','The first neuron model: a weighted vote followed by a step function.'],
    ['Layer','A group of neurons that all read the same inputs; deep = many layers.'],
    ['Linearly separable','Classes that one straight line (or flat plane) can split perfectly.'],
    ['Representation / feature','An intermediate description of the input that a hidden layer computes.']],
   takeaways:[
    'A neuron is a weighted vote: $z=\\mathbf{w}\\cdot\\mathbf{x}+b$, then an activation function. With two inputs it draws one straight line.',
    'The perceptron rule adds the input to the weights when the neuron is wrongly low, and subtracts it when wrongly high; it converges when the data are linearly separable.',
    'XOR needs a hidden layer: the hidden neurons re-describe the inputs so the last neuron\'s job becomes linearly separable.',
    'Without a non-linear activation, any number of layers collapses into one matrix; the activation is what makes depth useful.'],
   links:[['3Blue1Brown — But what is a neural network?','https://www.3blue1brown.com/lessons/neural-networks'],['TensorFlow Playground','https://playground.tensorflow.org/'],['Michael Nielsen — Using neural nets to recognize handwritten digits','http://neuralnetworksanddeeplearning.com/chap1.html'],['Wikipedia — Perceptron','https://en.wikipedia.org/wiki/Perceptron']],
   check:[
    [R`A neuron has $w=(2,-1)$, $b=-1$ and a step activation. What does it output for $x=(1,0)$ and for $x=(1,2)$?`, R`<p>For $(1,0)$: $z=2\cdot1-1\cdot0-1=1>0$ → output <b>1</b>. For $(1,2)$: $z=2-2-1=-1\le0$ → output <b>0</b>. The negative weight on $x_2$ means a large $x_2$ votes against.</p>`],
    [R`The perceptron currently has $w=(1,1)$, $b=0$ and sees the example $x=(1,0)$ with true label $y=0$. What is the update?`, R`<p>Prediction: $z=1>0$ so $\hat y=1$, but $y=0$: error $y-\hat y=-1$. Update: $w\leftarrow(1,1)-1\cdot(1,0)=(0,1)$ and $b\leftarrow0-1=-1$. Check the same example again: $z=0\cdot1+1\cdot0-1=-1$ → output 0 ✓.</p>`],
    [R`Why can't a single neuron compute XOR, and what does the hidden layer in the OR/NAND/AND construction actually do?`, R`<p>One neuron's decision boundary is one straight line, and XOR's 1s and 0s sit on opposite diagonals, so no line separates them. The hidden layer maps the four inputs to new coordinates $(h_1,h_2)$ in which both XOR=1 points coincide at $(1,1)$ and the XOR=0 points sit at $(0,1)$ and $(1,0)$; there a single line works. Hidden layers learn a <b>new representation</b> that makes the task linearly separable.</p>`],
    [R`Two layers with the identity activation: $W_1=\begin{pmatrix}1&0\\0&2\end{pmatrix}$, $W_2=\begin{pmatrix}3&0\\0&1\end{pmatrix}$. Which single matrix is equivalent?`, R`<p>$W_2W_1=\begin{pmatrix}3&0\\0&1\end{pmatrix}\begin{pmatrix}1&0\\0&2\end{pmatrix}=\begin{pmatrix}3&0\\0&2\end{pmatrix}$. Any stack of linear layers equals the product of its matrices, which is one matrix, so depth adds no expressive power without a non-linearity.</p>`],
    [R`A perceptron learns a task whose classes are separable with margin $\gamma=0.2$ inside a region of radius $R=1$. What is the largest number of mistakes it can make?`, R`<p>The bound is $(R/\gamma)^2=(1/0.2)^2=25$ mistakes, no matter how large the dataset is.</p>`]]},

  /* ------------------------------------------------------------------ 1 */
  {id:'mlp', title:'MLP, forward pass & backprop by hand',
   hook:'Stack layers of neurons into a network, push an input through to get a prediction (the forward pass), score it, then send the blame backwards to every weight (backpropagation). Do it once by hand and you will never find it mysterious again.',
   blocks:[
    {h:'A layer is a matrix; a network is layers in a row', html:R`
      <p>Put several neurons side by side, all reading the same input vector $\mathbf{x}$: that is a <b>layer</b>. Each neuron has its own weight vector, and stacking those vectors as the rows of a matrix $W$ lets the whole layer be computed at once:</p>
      $$\mathbf{h}=f(W\mathbf{x}+\mathbf{b})$$
      <p>If $\mathbf{x}$ has $n_\text{in}$ numbers and the layer has $n_\text{out}$ neurons, then $W$ is $n_\text{out}\times n_\text{in}$, $\mathbf{b}$ has $n_\text{out}$ numbers, and $f$ is applied to each entry separately. A <b>multi-layer perceptron (MLP)</b>, also called a <b>fully connected</b> or <b>dense</b> network, is a chain of such layers: the <b>input layer</b> is just $\mathbf{x}$, the layers in between are <b>hidden layers</b> (hidden because we never directly specify what they should output), and the final <b>output layer</b> produces the prediction. Running the input through the chain is the <b>forward pass</b>.</p>
      <p><b>Counting parameters.</b> A layer has $n_\text{in}\cdot n_\text{out}$ weights plus $n_\text{out}$ biases. For a network reading a $28\times28$ image (784 numbers) with one hidden layer of 128 neurons and 10 outputs: $784\cdot128+128+128\cdot10+10=100{,}480+128+1{,}290=\mathbf{101{,}770}$ parameters. Each of those is one knob that training can turn.</p>
      <div class="callout"><b>In LLMs:</b> the "MLP block" in every Transformer layer is exactly this: expand the vector from $d$ to $4d$ numbers, apply GELU, project back to $d$. That is $2\cdot d\cdot 4d=8d^2$ weights per block: about 4.7 million for $d=768$ (GPT-2 small) and 134,217,728 for $d=4096$. These blocks hold roughly two thirds of a Transformer's parameters (attention holds the other $4d^2$ per block).</div>`},
    {kind:'example', h:'Forward pass by hand: a 2 → 2 → 1 network', html:R`
      <p>Input $\mathbf{x}=(1,2)$, target $y=0.5$. Hidden layer ($\tanh$ activation): $W_1=\begin{pmatrix}0.5&-1\\1&0.5\end{pmatrix}$, $\mathbf{b}_1=(0,0)$. Output layer (no activation): $W_2=(1,\,-1)$, $b_2=0$. The <b>loss</b> (how wrong the prediction is) is the squared error $L=(\hat y-y)^2$.</p>
      <ul><li>Pre-activations: $\mathbf{z}_1=W_1\mathbf{x}+\mathbf{b}_1=(0.5\cdot1-1\cdot2,\;1\cdot1+0.5\cdot2)=(-1.5,\;2.0)$.</li>
      <li>Hidden values: $\mathbf{h}=\tanh(\mathbf{z}_1)=(-0.9051,\;0.9640)$. ($\tanh$ squashes any number into $(-1,1)$.)</li>
      <li>Prediction: $\hat y=1\cdot(-0.9051)-1\cdot0.9640=-1.8692$.</li>
      <li>Loss: $L=(-1.8692-0.5)^2=5.613$. A poor prediction: we wanted 0.5.</li></ul>
      <p>The next question is the whole point of training: <i>for each of the 9 parameters, if I nudge it up slightly, does $L$ go up or down, and by how much?</i> That list of sensitivities is the <b>gradient</b>.</p>`},
    {h:'Backpropagation: the chain rule, applied from the end', html:R`
      <p>Recall the chain rule from Math for AI: if $L$ depends on $\hat y$, which depends on $h$, which depends on $w$, then $\frac{\partial L}{\partial w}=\frac{\partial L}{\partial \hat y}\cdot\frac{\partial \hat y}{\partial h}\cdot\frac{\partial h}{\partial w}$: <b>multiply the local slopes along the path</b>. A network has many paths, but they share most of their factors. <b>Backpropagation</b> exploits that: start at the loss, compute its slope with respect to the last thing computed, and walk backwards one operation at a time, reusing the running product ("the upstream gradient"). At each step:</p>
      $$\underbrace{\frac{\partial L}{\partial\,\text{input of this step}}}_{\text{passed further back}}=\underbrace{\frac{\partial L}{\partial\,\text{output of this step}}}_{\text{upstream gradient}}\times\underbrace{\frac{\partial\,\text{output}}{\partial\,\text{input}}}_{\text{local slope}}$$
      <p>The local slopes you need are few: for $\hat y=\mathbf{w}\cdot\mathbf{h}+b$ they are $\mathbf{h}$ (for $\mathbf{w}$), $\mathbf{w}$ (for $\mathbf{h}$) and 1 (for $b$); for $\tanh$ it is $1-\tanh^2$; for $(\hat y-y)^2$ it is $2(\hat y-y)$. Applying them to the example, last to first:</p>
      <table><tr><th>step</th><th>computation</th><th>value</th></tr>
      <tr><td>loss</td><td>$\partial L/\partial\hat y=2(\hat y-y)$</td><td>−4.7384</td></tr>
      <tr><td>output weights</td><td>$\partial L/\partial W_2=\frac{\partial L}{\partial\hat y}\,\mathbf{h}$</td><td>(4.2889, −4.5679)</td></tr>
      <tr><td>output bias</td><td>$\partial L/\partial b_2=\frac{\partial L}{\partial\hat y}\cdot1$</td><td>−4.7384</td></tr>
      <tr><td>hidden values</td><td>$\partial L/\partial\mathbf{h}=\frac{\partial L}{\partial\hat y}\,W_2$</td><td>(−4.7384, 4.7384)</td></tr>
      <tr><td>through tanh</td><td>$\partial L/\partial\mathbf{z}_1=\frac{\partial L}{\partial\mathbf{h}}\odot(1-\mathbf{h}^2)$, with $1-\mathbf{h}^2=(0.1807,0.0707)$</td><td>(−0.8563, 0.3348)</td></tr>
      <tr><td>hidden weights</td><td>$\partial L/\partial W_1=\frac{\partial L}{\partial\mathbf{z}_1}\,\mathbf{x}^{\!\top}$ (outer product)</td><td>[[−0.8563, −1.7125], [0.3348, 0.6695]]</td></tr>
      <tr><td>hidden bias</td><td>$\partial L/\partial\mathbf{b}_1=\frac{\partial L}{\partial\mathbf{z}_1}$</td><td>(−0.8563, 0.3348)</td></tr></table>
      <p>Two habits that prevent most errors. <b>Shape check:</b> a gradient always has the same shape as the thing it is the gradient of ($\partial L/\partial W_1$ is $2\times2$ like $W_1$). <b>Numerical check:</b> nudge one weight by a tiny $\epsilon$ and compare $\frac{L(w+\epsilon)-L(w-\epsilon)}{2\epsilon}$ with your formula. Both are in the code (and in the lab below):</p>
      ~~~python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
x, y = np.array([1.0, 2.0]), 0.5
W1, b1 = np.array([[0.5, -1.0], [1.0, 0.5]]), np.zeros(2)
W2, b2 = np.array([1.0, -1.0]), 0.0

def forward(W1, b1, W2, b2):
    h = np.tanh(W1 @ x + b1)
    return h, W2 @ h + b2

h, yhat = forward(W1, b1, W2, b2)
L = (yhat - y) ** 2
print('h', h, ' yhat', round(yhat, 4), ' L', round(L, 4))

# backward: one line per forward operation, last to first
dyhat = 2 * (yhat - y)
dW2, db2 = dyhat * h, dyhat
dh  = dyhat * W2
dz1 = dh * (1 - h ** 2)                 # tanh'(z) = 1 - tanh(z)^2
dW1, db1 = np.outer(dz1, x), dz1
print('dW2', dW2, ' db2', round(db2, 4))
print('dz1', dz1)
print('dW1\n', dW1)

# numerical check of dW1
eps, num = 1e-5, np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        P, M = W1.copy(), W1.copy()
        P[i, j] += eps; M[i, j] -= eps
        num[i, j] = ((forward(P, b1, W2, b2)[1] - y) ** 2 - (forward(M, b1, W2, b2)[1] - y) ** 2) / (2 * eps)
print('numerical dW1\n', num)

# one gradient-descent step with learning rate 0.1
lr = 0.1
h2, yhat2 = forward(W1 - lr * dW1, b1 - lr * db1, W2 - lr * dW2, b2 - lr * db2)
print('loss before', round(L, 4), ' after one step', round((yhat2 - y) ** 2, 4))
~~~
      ~~~out
h [-0.9051  0.964 ]  yhat -1.8692  L 5.613
dW2 [ 4.2889 -4.5679]  db2 -4.7384
dz1 [-0.8563  0.3348]
dW1
 [[-0.8563 -1.7125]
 [ 0.3348  0.6695]]
numerical dW1
 [[-0.8563 -1.7125]
 [ 0.3348  0.6695]]
loss before 5.613  after one step 0.9449
~~~
      <p>The hand-derived gradient matches the numerical one to four decimals, and a single step of size 0.1 against the gradient cuts the loss from 5.61 to 0.94. <b>Significance of the signs:</b> $\partial L/\partial w_{11}=-0.86$ is negative, so <i>increasing</i> $w_{11}$ would <i>decrease</i> the loss; gradient descent subtracts the gradient and therefore pushes it up. Large entries mark the weights the loss is most sensitive to.</p>`},
    {lab:'mlpback'},
    {h:'Training on a whole dataset: vectors and batches', html:R`
      <p>Real training processes many examples at once. Stack the inputs as the rows of a matrix $X$ ($N$ examples $\times$ features) and every formula above becomes a matrix product; the gradients for the weights then <b>sum over the examples</b> automatically, and we divide by $N$ because the loss is an average. The vectorised rules, with $\delta$ meaning "gradient with respect to this layer's pre-activation":</p>
      $$Z=XW+\mathbf{b},\quad H=f(Z)\qquad\Longrightarrow\qquad \frac{\partial L}{\partial W}=X^{\!\top}\delta_Z,\quad \frac{\partial L}{\partial \mathbf{b}}=\textstyle\sum_{\text{rows}}\delta_Z,\quad \frac{\partial L}{\partial X}=\delta_Z\,W^{\!\top},\quad \delta_Z=\delta_H\odot f'(Z)$$
      <p>(Here $W$ is stored as inputs $\times$ outputs, the NumPy convention; PyTorch stores the transpose.) Below, the whole network that solves XOR, forward and backward, in a dozen lines. The loss is binary cross-entropy, explained in the next block; the output neuron's gradient simply is $(P-Y)/N$.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
Y = np.array([[0], [1], [1], [0]], float)
W1, b1 = rng.normal(0, 1, (2, 4)), np.zeros(4)       # 2 inputs -> 4 hidden tanh units
W2, b2 = rng.normal(0, 1, (4, 1)), np.zeros(1)       # 4 hidden -> 1 output
lr = 0.5
for step in range(2001):
    H = np.tanh(X @ W1 + b1)                         # forward
    P = 1 / (1 + np.exp(-(H @ W2 + b2)))             # sigmoid -> probability of class 1
    loss = -np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P))
    dZ2 = (P - Y) / len(X)                           # backward
    dW2, db2 = H.T @ dZ2, dZ2.sum(0)
    dZ1 = (dZ2 @ W2.T) * (1 - H ** 2)
    dW1, db1 = X.T @ dZ1, dZ1.sum(0)
    W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
    if step in (0, 100, 500, 2000):
        print(step, round(loss, 4))
print(P.round(3).ravel())
~~~
      ~~~out
0 0.6712
100 0.1231
500 0.0114
2000 0.0024
[0.    0.997 0.997 0.004]
~~~
      <p>The loss falls from 0.67 (a coin flip is $\ln2=0.693$) to 0.002 and the predictions are $\approx(0,1,1,0)$: the network has learned XOR. Now watch the same thing happen live, on harder shapes, with a network you configure:</p>`},
    {lab:'playground'},
    {h:'Probabilities out, cross-entropy in', html:R`
      <p>For <b>classification</b> the output layer produces one raw score (a <b>logit</b>) per class, and <b>softmax</b> turns the scores into probabilities: $p_i=e^{z_i}/\sum_j e^{z_j}$ (non-negative, summing to 1). For two classes this is the sigmoid. The loss is the <b>cross-entropy</b> from Math for AI: minus the log of the probability given to the correct class, $L=-\ln p_{\text{correct}}$.</p>
      <p>The payoff of this particular pairing is a strikingly clean gradient: $\partial L/\partial z_i=p_i-t_i$, where $t$ is the one-hot target (1 for the correct class, 0 elsewhere). "Predicted probability minus what should have been": push down the classes that got too much probability, push up the correct one.</p>
      <p><b>Worked:</b> logits $\mathbf{z}=(2.0,\,1.0,\,0.1)$, correct class 0. Then $p=(0.659,\,0.242,\,0.099)$, loss $=-\ln0.659=0.417$ and gradient $p-t=(-0.341,\;0.242,\;0.099)$. The correct logit is told to increase (negative gradient, since we subtract), the wrong ones to decrease, and the pushes sum to zero.</p>
      ~~~python
import numpy as np
z = np.array([2.0, 1.0, 0.1]); t = np.array([1, 0, 0])
p = np.exp(z - z.max()); p /= p.sum()            # subtracting the max avoids overflow
print('p', p.round(4), ' loss', round(-np.log(p[0]), 4))
print('gradient p - t        ', (p - t).round(4))

def ce(z):
    q = np.exp(z - z.max()); q /= q.sum(); return -np.log(q[0])
eps = 1e-5
num = [(ce(z + eps * np.eye(3)[i]) - ce(z - eps * np.eye(3)[i])) / (2 * eps) for i in range(3)]
print('numerical gradient    ', np.round(num, 4))
~~~
      ~~~out
p [0.659  0.2424 0.0986]  loss 0.417
gradient p - t         [-0.341   0.2424  0.0986]
numerical gradient     [-0.341   0.2424  0.0986]
~~~
      <p><b>Why not squared error for classification?</b> With a sigmoid output, squared error's gradient contains the factor $\sigma'(z)=p(1-p)$, which is almost 0 when the network is confidently <i>wrong</i> ($p\approx0$ or 1), so learning stalls exactly when it should react most. Cross-entropy cancels that factor, leaving $p-t$.</p>
      <div class="callout"><b>In LLMs:</b> the output layer has one logit per vocabulary token (tens of thousands) and the training loss is exactly this softmax cross-entropy on the true next token; its gradient $p-t$ is what starts the backward pass through the whole model.</div>`},
    {h:'Why not start with all weights equal?', html:R`
      <p>If every weight in a layer starts with the same value, every neuron in that layer computes the same thing and receives the <i>same</i> gradient, so they stay identical forever: ten neurons behave like one. Random initial weights <b>break the symmetry</b>.</p>
      ~~~python
import numpy as np
x, y = np.array([1.0, 2.0]), 0.5
W1, W2 = np.full((3, 2), 0.5), np.full(3, 1.0)       # 3 hidden neurons, all weights identical
h = np.tanh(W1 @ x)
dyhat = 2 * (W2 @ h - y)
dW1 = np.outer(dyhat * W2 * (1 - h ** 2), x)
print(dW1.round(4))
~~~
      ~~~out
[[0.8007 1.6014]
 [0.8007 1.6014]
 [0.8007 1.6014]]
~~~
      <p>All three rows of the gradient are identical, so after every update the three neurons are still copies of each other. (Biases may start at 0, since the weights already break the symmetry.) How large the random numbers should be is the subject of section 3.</p>`},
    {h:'Going deeper: how expensive is backprop, really?', html:R`
      <p>Why not skip the calculus and estimate every gradient by nudging each weight and re-running the network (the numerical check above)? That costs one full forward pass <i>per parameter</i>. For a 7-billion-parameter model that is 7 billion forward passes for <i>one</i> update. Backpropagation delivers all 7 billion gradient entries for the price of <b>one backward pass</b>, which costs about <b>twice</b> a forward pass.</p>
      <p><b>Worked (compute budget).</b> A forward pass costs about 2 floating-point operations per parameter per token (one multiply, one add), so $2N$ for a model with $N$ parameters; the backward pass is about $4N$. Training therefore costs about $6N$ FLOPs per token. For $N=7\times10^9$ parameters and $10^{12}$ training tokens: $6\cdot7\times10^9\cdot10^{12}=4.2\times10^{22}$ FLOPs. This "$6ND$" rule is how people estimate the cost of a training run before buying GPUs.</p>
      <p><b>The catch is memory:</b> to apply the local slopes backwards, backprop needs the forward values ($\mathbf{h}$, $\mathbf{x}$, …), so they are all kept until the backward pass uses them. Those saved <b>activations</b> are why training needs far more memory than inference (section 6).</p>`}
   ],
   terms:[
    ['MLP / dense network','Layers of neurons where every neuron reads every output of the previous layer.'],
    ['Hidden layer','A layer between input and output whose values are learned representations.'],
    ['Forward pass','Computing the prediction (and loss) from input to output.'],
    ['Loss','One number scoring the prediction; training minimises its average.'],
    ['Backpropagation','Computing the gradient of the loss for every parameter by walking backwards, multiplying local slopes (chain rule).'],
    ['Upstream gradient','The gradient of the loss with respect to the output of the current step; passed in from the later steps.'],
    ['Logit / softmax','Raw class scores / the function turning them into probabilities.'],
    ['Cross-entropy','$-\\ln p_\\text{correct}$; with softmax its gradient is $p-t$.'],
    ['Symmetry breaking','Using random initial weights so neurons in a layer learn different things.']],
   takeaways:[
    'A layer is $f(W\\mathbf{x}+\\mathbf{b})$; an MLP is a chain of layers; parameters per layer = $n_\\text{in}n_\\text{out}+n_\\text{out}$.',
    'Backprop = chain rule from the loss backwards: at each node, multiply the upstream gradient by the local slope. Gradients have the same shape as their parameters.',
    'Always sanity-check a hand-derived gradient numerically with $(L(w+\\epsilon)-L(w-\\epsilon))/2\\epsilon$.',
    'Softmax + cross-entropy gives the clean output gradient $p-t$; all-equal initial weights keep neurons identical, so initialise randomly.',
    'Training costs ≈ $6N$ FLOPs per token for $N$ parameters; backprop needs the saved forward activations, which is where training memory goes.'],
   links:[['3Blue1Brown — Backpropagation, intuitively','https://www.3blue1brown.com/lessons/backpropagation'],['Michael Nielsen — How the backpropagation algorithm works','http://neuralnetworksanddeeplearning.com/chap2.html'],['Karpathy — Yes you should understand backprop','https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b'],['CS231n — Backpropagation, intuitions','https://cs231n.github.io/optimization-2/']],
   check:[
    [R`A layer maps 512 inputs to 2048 outputs. How many parameters does it have? What is the shape of $W$ and of $\partial L/\partial W$?`, R`<p>Weights $512\times2048=1{,}048{,}576$ plus 2048 biases $=1{,}050{,}624$. In the $\mathbf{h}=f(W\mathbf{x}+\mathbf{b})$ convention $W$ is $2048\times512$ and the gradient $\partial L/\partial W$ has the <b>same shape</b>.</p>`],
    [R`In the worked network, suppose $\partial L/\partial\hat y=-4.7384$ and $h_2=0.9640$. What are $\partial L/\partial v_2$ (the weight from $h_2$ to $\hat y$) and $\partial L/\partial h_2$ if $v_2=-1$?`, R`<p>Since $\hat y=v_1h_1+v_2h_2+c$: $\partial L/\partial v_2=\frac{\partial L}{\partial\hat y}\cdot h_2=-4.7384\cdot0.9640=-4.568$ and $\partial L/\partial h_2=\frac{\partial L}{\partial\hat y}\cdot v_2=-4.7384\cdot(-1)=+4.738$. Both match the table.</p>`],
    [R`Logits are $(1,1,1)$ and the correct class is 2. What is the loss and the gradient with respect to the logits?`, R`<p>Softmax of equal logits is uniform: $p=(\tfrac13,\tfrac13,\tfrac13)$. Loss $=-\ln\tfrac13=\ln3\approx1.099$. Gradient $p-t=(\tfrac13,\tfrac13,\tfrac13-1)=(0.333,\;0.333,\;-0.667)$: lower classes 0 and 1, raise class 2. The entries sum to 0.</p>`],
    [R`The numerical gradient of a weight disagrees with your backprop value by a factor of about 2. What is the most likely cause?`, R`<p>A dropped or doubled local factor in the hand-derived formula, most often forgetting the factor 2 in $\partial(\hat y-y)^2/\partial\hat y=2(\hat y-y)$, or forgetting to sum or average over the batch. The numerical check is almost always right because it uses only the forward pass.</p>`],
    [R`Why does a network whose hidden weights all start at the same value never learn different features, even with a good learning rate?`, R`<p>Each hidden neuron computes identical outputs and receives identical gradients, so every update changes them identically (see the identical rows of $\partial L/\partial W_1$ above). Random initialisation makes the neurons different from the start so they can specialise.</p>`]]},

  /* ------------------------------------------------------------------ 2 */
  {id:'autograd', title:'Autograd: build micrograd',
   hook:'Deriving gradients by hand does not scale to a billion parameters. Autograd records every operation as you compute and replays the chain rule backwards automatically. You will build the whole engine in about 60 lines.',
   blocks:[
    {h:'The idea: record the computation, then replay it backwards', html:R`
      <p><b>Automatic differentiation</b> ("autograd") means: you write the forward computation in ordinary code, and the library works out all the derivatives for you. It works because any computation, however long, is a sequence of tiny operations (add, multiply, tanh, …) whose local derivatives are trivial. Record the sequence while running it forwards, then replay it in reverse, multiplying the local slopes: that is backpropagation from the previous section, but for <i>any</i> program.</p>
      <p>The record is a <b>computation graph</b>: every number produced is a <b>node</b>, and an arrow runs from each input of an operation to its result. Our engine, <b>micrograd</b> (after Andrej Karpathy's teaching project), wraps each number in a small object called <code>Value</code> that stores:</p>
      <ul><li><code>data</code>: the number itself;</li><li><code>grad</code>: the derivative of the final output with respect to this node (starts at 0);</li><li><code>_prev</code>: the nodes it was computed from (its inputs);</li><li><code>_backward</code>: a small function that knows this one operation's local derivative and pushes <code>grad</code> to the inputs.</li></ul>
      <div class="analogy"><b>Picture it:</b> a cooking receipt. As you cook you write down each step ("flour × 2 → dough"). Later, if the cake is too sweet, you walk the receipt backwards asking of each step, "how much did you contribute to the sweetness?". The receipt is the graph; walking it backwards is <code>backward()</code>.</div>`},
    {h:'Local derivatives and the rule "+=" ', html:R`
      <p>Each operation only needs its own local derivative. If the output of an operation has already received the gradient <code>out.grad</code> from the nodes after it, the chain rule says each input receives <code>out.grad</code> times the local slope:</p>
      <table><tr><th>operation</th><th>local slopes</th><th>what <code>_backward</code> does</th></tr>
      <tr><td>$c=a+b$</td><td>$\partial c/\partial a=1,\ \partial c/\partial b=1$</td><td>a.grad += c.grad; b.grad += c.grad</td></tr>
      <tr><td>$c=a\cdot b$</td><td>$\partial c/\partial a=b,\ \partial c/\partial b=a$</td><td>a.grad += b.data·c.grad; b.grad += a.data·c.grad</td></tr>
      <tr><td>$c=a^k$</td><td>$k\,a^{k-1}$</td><td>a.grad += k·a.data**(k−1)·c.grad</td></tr>
      <tr><td>$c=\tanh a$</td><td>$1-c^2$</td><td>a.grad += (1 − c.data²)·c.grad</td></tr>
      <tr><td>$c=\max(0,a)$</td><td>1 if $a>0$ else 0</td><td>a.grad += (c.data > 0)·c.grad</td></tr></table>
      <p>Why <b>+=</b> and not <b>=</b>? A value can be used in several places. In $b=a+a$, $a$ feeds the sum twice; changing $a$ by $\epsilon$ changes $b$ by $2\epsilon$, so $\partial b/\partial a=2$: the contributions of the separate paths must be <b>added</b>. (This is the multivariable chain rule: sum over all paths.) With <code>=</code> the second contribution would overwrite the first.</p>`},
    {h:'The Value class', html:R`
      <p>Here is the complete engine. Save it as <code>micrograd.py</code>; the next blocks import it. Read each <code>_backward</code> against the table above: it is the table, in code.</p>
      ~~~python
# micrograd.py
import math

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0                        # d(final output)/d(this value)
        self._backward = lambda: None          # leaves have nothing to propagate
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f'**{k}')
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward
        return out

    def backward(self):
        topo, seen = [], set()
        def build(v):                          # depth-first: children before parents
            if v not in seen:
                seen.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0                        # d(output)/d(output) = 1
        for v in reversed(topo):               # walk the graph backwards
            v._backward()

    # everything else is built from the operations above
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * other ** -1
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rsub__(self, other): return other + (-self)
    def __repr__(self): return f'Value(data={self.data:.4f}, grad={self.grad:.4f})'
~~~
      <p>Notice how little there is. <code>backward()</code> first sorts the graph so that every node comes <i>after</i> all nodes it was computed from (a <b>topological order</b>), sets the output's own gradient to 1, then visits the nodes in reverse so that each node's <code>grad</code> is complete (all its consumers have already pushed into it) before it pushes further. Subtraction, division and so on need no new backward code: they are expressed with the operations that have one.</p>`},
    {kind:'example', h:'One neuron, checked against calculus and the diamond case', html:R`
      <p>Take a two-input neuron $o=\tanh(x_1w_1+x_2w_2+b)$ with $x_1=2,\ w_1=-3,\ x_2=0,\ w_2=1,\ b=6.8813736$ (a value chosen so the answer comes out neatly). Forward: $n=-6+0+6.8813736=0.8813736$ and $o=\tanh(0.8814)=0.7071$. Backward by hand: $\partial o/\partial n=1-o^2=0.5$; the plus nodes pass that 0.5 unchanged to $b$ and to both products; each product sends $w\cdot0.5$ to its $x$ and $x\cdot0.5$ to its $w$: $x_1.\text{grad}=-3\cdot0.5=-1.5$, $w_1.\text{grad}=2\cdot0.5=1.0$, $x_2.\text{grad}=1\cdot0.5=0.5$, $w_2.\text{grad}=0\cdot0.5=0$. Now let the engine do it:</p>
      ~~~python
from micrograd import Value

x1, x2 = Value(2.0), Value(0.0)
w1, w2 = Value(-3.0), Value(1.0)
b = Value(6.8813735870195432)
n = x1 * w1 + x2 * w2 + b
o = n.tanh()
o.backward()
print(o)
for name, v in [('x1', x1), ('w1', w1), ('x2', x2), ('w2', w2), ('b', b)]:
    print(name, round(v.grad, 4))

# the "diamond": a feeds two paths that meet again
a, c = Value(-2.0), Value(3.0)
f = (a * c) * (a + c)
f.backward()
print('f =', f.data, ' df/da =', a.grad, ' df/dc =', c.grad)
~~~
      ~~~out
Value(data=0.7071, grad=1.0000)
x1 -1.5
w1 1.0
x2 0.5
w2 0.0
b 0.5
f = -6.0  df/da = -3.0  df/dc = -8.0
~~~
      <p>The engine reproduces the hand result (up to floating-point dust). The diamond case checks the <code>+=</code> rule: with $f=(ac)(a+c)$ at $a=-2,\,c=3$, $a$ affects $f$ along two paths: through $ac$ (slope $c\cdot(a+c)=3\cdot1=3$) and through $a+c$ (slope $ac\cdot1=-6$); the total is $3-6=-3$ ✓. Likewise $\partial f/\partial c=a(a+c)+ac=-2-6=-8$ ✓. Step through the same neuron's backward pass below, one node at a time:</p>`},
    {lab:'graph'},
    {h:'A neural network on top of Value', html:R`
      <p>A <code>Value</code> engine knows nothing about neurons. We build them with ordinary Python classes whose weights are <code>Value</code> objects, so every forward pass automatically builds a graph:</p>
      ~~~python
import random
from micrograd import Value

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
    def __call__(self, x):
        return (sum((wi * xi for wi, xi in zip(self.w, x)), self.b)).tanh()
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

random.seed(42)
net = MLP(3, [4, 4, 1])                      # 3 inputs, two hidden layers of 4, 1 output
print(len(net.parameters()), 'parameters')   # 4*(3+1) + 4*(4+1) + 1*(4+1)
for step in range(101):
    preds = [net(x) for x in xs]                                  # forward
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))           # sum of squared errors
    for p in net.parameters():                                    # zero the gradients
        p.grad = 0.0
    loss.backward()                                               # backward
    for p in net.parameters():                                    # gradient-descent update
        p.data -= 0.05 * p.grad
    if step in (0, 5, 10, 20, 100):
        print(step, round(loss.data, 4))
print([round(net(x).data, 3) for x in xs], 'targets', ys)
~~~
      ~~~out
41 parameters
0 5.2788
5 1.3731
10 0.3966
20 0.1106
100 0.0109
[0.965, -0.938, -0.957, 0.938] targets [1.0, -1.0, -1.0, 1.0]
~~~
      <p>41 parameters, four examples, and the loss falls from 5.3 to 0.01: the predictions have moved to about $(0.97,-0.94,-0.96,0.94)$, i.e. the right signs. This loop (<b>forward, zero the gradients, backward, update</b>) is the same one PyTorch uses for a 70-billion-parameter model. The four steps are always in this order.</p>`},
    {h:'The zero_grad question', html:R`
      <p>Why is there a "zero the gradients" step? Because every <code>_backward</code> uses <code>+=</code>: gradients <b>accumulate</b> into <code>.grad</code> and are never cleared automatically. This is deliberate (it lets you sum gradients over several mini-batches, section 6), but if you forget to reset them, step 2's gradient is added on top of step 1's, step 3's on top of both, and the update uses the <b>sum of all gradients so far</b>, which is no longer the gradient of your loss.</p>
      <p>Try it. Same network, same seed, with and without the reset:</p>
      ~~~python
import random
from micrograd import Value

def make_mlp():                               # a compact copy of the classes above
    class Neuron:
        def __init__(s, nin): s.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]; s.b = Value(0.0)
        def __call__(s, x): return (sum((wi * xi for wi, xi in zip(s.w, x)), s.b)).tanh()
    sizes = [3, 4, 4, 1]
    layers = [[Neuron(sizes[i]) for _ in range(sizes[i + 1])] for i in range(3)]
    def net(x):
        for layer in layers:
            x = [n(x) for n in layer]
        return x[0]
    return net, [p for layer in layers for n in layer for p in n.w + [n.b]]

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

def train(zero, steps=20, lr=0.05):
    random.seed(42)
    net, params = make_mlp()
    hist = []
    for step in range(steps):
        loss = sum((net(x) - y) ** 2 for x, y in zip(xs, ys))
        if zero:
            for p in params: p.grad = 0.0
        loss.backward()
        for p in params: p.data -= lr * p.grad
        hist.append(round(loss.data, 3))
    return hist[::4]

print('with zeroing   ', train(True))
print('without zeroing', train(False))
~~~
      ~~~out
with zeroing    [5.279, 1.784, 0.615, 0.278, 0.163]
without zeroing [5.279, 1.162, 0.186, 0.001, 0.0]
~~~
      <p>Surprise: on this tiny problem the forgetful version learns <i>faster</i>. The accumulated gradient behaves like an extremely strong <b>momentum</b> (a running sum that never forgets), and with four examples and a gentle learning rate that happens to help. It is still a bug: the step now grows with the number of steps taken, it no longer corresponds to any loss you defined, and with noisy mini-batches it makes training erratic or divergent (try the "forgot to zero gradients" scenario in the debugging section). The rule is simple: <b>zero once per update, before <code>backward()</code></b> (PyTorch: <code>optimizer.zero_grad()</code>).</p>`},
    {h:'PyTorch does exactly this, on tensors', html:R`
      <p>PyTorch's <code>torch.Tensor</code> is micrograd's <code>Value</code> grown up: it holds a whole array instead of one number, records its operations in a graph when you set <code>requires_grad=True</code>, and <code>.backward()</code> fills each tensor's <code>.grad</code>. The same neuron and the same accumulation behaviour:</p>
      ~~~python
import torch

x1, x2 = torch.tensor(2.0, requires_grad=True), torch.tensor(0.0, requires_grad=True)
w1, w2 = torch.tensor(-3.0, requires_grad=True), torch.tensor(1.0, requires_grad=True)
b = torch.tensor(6.8813735870195432, requires_grad=True)
o = torch.tanh(x1 * w1 + x2 * w2 + b)
o.backward()
print(round(o.item(), 4), [round(t.grad.item(), 4) for t in (x1, w1, x2, w2, b)])

w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    loss = (3 * w) ** 2 / 9                  # = w**2, so d(loss)/dw = 2w = 2
    loss.backward()
    print('step', i, 'w.grad =', w.grad.item())
w.grad = None                                # what optimizer.zero_grad() does
loss = (3 * w) ** 2 / 9
loss.backward()
print('after reset', w.grad.item())
~~~
      ~~~out
0.7071 [-1.5, 1.0, 0.5, 0.0, 0.5]
step 0 w.grad = 2.0
step 1 w.grad = 4.0
step 2 w.grad = 6.0
after reset 2.0
~~~
      <p>Same numbers as micrograd, and the same accumulation (2, 4, 6) until the gradient is cleared. Everything PyTorch adds is engineering: thousands of operations with hand-written fast backward code, GPU kernels, and <b>no 60-line cap on cleverness</b>.</p>`},
    {h:'Going deeper: why reverse mode, and the memory price', html:R`
      <p>There are two ways to push derivatives through a graph. <b>Forward mode</b> carries "how does this value change if input $i$ changes" along with every value: one sweep per <i>input</i>. <b>Reverse mode</b> (what we built) carries "how does the output change if this value changes": one sweep per <i>output</i>. A network has billions of inputs (weights) and exactly one output (the loss), so reverse mode costs one sweep instead of billions. That asymmetry is the reason deep learning is practical at all.</p>
      <p>The price is memory: the backward sweep needs the forward values, so the graph and every intermediate result are kept alive until <code>backward()</code> runs and then discarded. Practical consequences you will meet in PyTorch:</p>
      <ul><li><b><code>torch.no_grad()</code></b> (inference, evaluation) skips building the graph entirely, saving memory and time.</li><li><b><code>.detach()</code></b> cuts a tensor out of the graph, so no gradient flows through it. Logging a loss as <code>loss.item()</code> (a plain Python number) rather than keeping <code>loss</code> avoids accidentally retaining every step's graph.</li><li><b>Activation (gradient) checkpointing</b> keeps only some forward values and recomputes the rest during the backward pass: about a third more compute for a large cut in memory.</li></ul>
      <p><b>Worked:</b> with $N=10^9$ parameters, forward-mode would need about $10^9$ sweeps per gradient; reverse mode needs one forward plus one backward sweep, roughly 3 forward-equivalents. That is a speed-up of about $3\times10^8$.</p>`}
   ],
   terms:[
    ['Autograd / automatic differentiation','Computing exact derivatives of a program by recording operations and applying the chain rule.'],
    ['Computation graph','Nodes = intermediate values, arrows = which values each operation used.'],
    ['Local derivative','The slope of a single operation\'s output with respect to its inputs.'],
    ['Topological order','An ordering where every node appears after all the nodes it depends on; reversed, it is the order for backward().'],
    ['Gradient accumulation','Gradients are added (+=) into .grad, so they must be zeroed between updates.'],
    ['Reverse mode','One backward sweep gives the derivative of one output with respect to all inputs: ideal for a scalar loss.'],
    ['requires_grad / no_grad / detach','PyTorch controls for whether a tensor is tracked in the graph.']],
   takeaways:[
    'Autograd = record operations forward, then replay local derivatives backward. Each operation only needs its own local slope.',
    'Use += in backward because a value can feed several operations; the contributions of all paths add.',
    'A training step is forward → zero gradients → backward → update. Forgetting the zeroing makes gradients accumulate.',
    'Reverse mode costs about one extra pass for gradients of all parameters; the price is keeping the forward values in memory.'],
   links:[['Karpathy — micrograd (GitHub)','https://github.com/karpathy/micrograd'],['Karpathy — Neural Networks: Zero to Hero','https://karpathy.ai/zero-to-hero.html'],['PyTorch — Autograd mechanics','https://pytorch.org/docs/stable/notes/autograd.html'],['Baydin et al. — Automatic differentiation in machine learning: a survey','https://arxiv.org/abs/1502.05767']],
   check:[
    [R`Let $f=a\cdot c+a$ with $a=2$, $c=3$. Find $\partial f/\partial a$ and $\partial f/\partial c$ by hand, then say what <code>a.grad</code> would contain after <code>f.backward()</code> in micrograd and why.`, R`<p>$f=ac+a=8$. $\partial f/\partial a=c+1=4$ (the product contributes $c=3$ and the lone $+a$ contributes 1) and $\partial f/\partial c=a=2$. In micrograd <code>a</code> is used twice (inside the product and in the plus), so its <code>_backward</code> contributions $3$ and $1$ are <b>added</b> by <code>+=</code>: <code>a.grad == 4.0</code>, <code>c.grad == 2.0</code>.</p>`],
    [R`If every <code>_backward</code> used <code>self.grad = ...</code> instead of <code>+=</code>, what would <code>b = a + a; b.backward()</code> give for <code>a.grad</code>, and what is correct?`, R`<p>It would give 1: the second assignment overwrites the first. The correct value is 2, since $\partial(a+a)/\partial a=2$. Assignment loses all but one of the paths; accumulation sums them.</p>`],
    [R`A training loop forgets <code>zero_grad()</code>. Describe what the gradient that is applied at step $k$ actually equals, and name one effect.`, R`<p>It equals $g_1+g_2+\dots+g_k$: the sum of all the gradients computed so far, not just the current one. Effects: the effective step keeps growing (like momentum that never decays), it is not the gradient of your loss, and on noisy mini-batches the loss becomes erratic or diverges; occasionally on tiny problems it "works", which hides the bug.</p>`],
    [R`Why must <code>backward()</code> visit nodes in reverse topological order? Give a failure example.`, R`<p>A node's <code>grad</code> must be <b>complete</b>, with contributions from every node that consumes it, before it pushes gradient to its own inputs. In the diamond $f=(ac)(a+c)$, node $a$ has two consumers. If $a$'s <code>_backward</code> ran before the second consumer had contributed, only part of its gradient would be propagated and the nodes below it would receive a wrong, too-small value. Reverse topological order guarantees all consumers run first.</p>`],
    [R`In the single-neuron example, $o=\tanh(n)$ with $o=0.7071$ and $o.\text{grad}=1$. What does the tanh node pass to $n$?`, R`<p>Local slope $1-o^2=1-0.7071^2=1-0.5=0.5$, so $n.\text{grad}\mathrel{+}=0.5\cdot1=0.5$. The two plus nodes then copy this 0.5 to $b$ and to both products, as in the lab.</p>`]]},

  /* ------------------------------------------------------------------ 3 */
  {id:'stability', title:'Activations, initialisation, normalisation, dropout',
   hook:'A network that is mathematically able to learn will still fail to train if its numbers drift to zero or infinity as they pass through the layers. This section is the toolkit that keeps the signal healthy and the model honest.',
   blocks:[
    {h:'Activation functions: the bend between layers', html:R`
      <p>Section 0 showed that the activation function is what stops layers from collapsing into one. Which bend you choose matters for how well gradients flow. The common ones, with $\sigma(z)=1/(1+e^{-z})$:</p>
      <table><tr><th>name</th><th>formula</th><th>range</th><th>slope</th><th>notes</th></tr>
      <tr><td>sigmoid</td><td>$\sigma(z)$</td><td>(0, 1)</td><td>$\sigma(1-\sigma)$, at most 0.25</td><td>a probability; saturates both ends; mostly used for output gates</td></tr>
      <tr><td>tanh</td><td>$\tanh z$</td><td>(−1, 1)</td><td>$1-\tanh^2z$, at most 1</td><td>zero-centred; still saturates</td></tr>
      <tr><td>ReLU</td><td>$\max(0,z)$</td><td>[0, ∞)</td><td>1 if $z>0$, else 0</td><td>cheap; no saturation for $z>0$; units can "die"</td></tr>
      <tr><td>leaky ReLU</td><td>$z$ if $z>0$ else $0.01z$</td><td>(−∞, ∞)</td><td>1 or 0.01</td><td>never exactly 0 slope</td></tr>
      <tr><td>GELU</td><td>$z\,\Phi(z)$ ($\Phi$ = normal CDF)</td><td>≈ [−0.17, ∞)</td><td>smooth</td><td>a smooth ReLU; BERT, GPT-2</td></tr>
      <tr><td>SiLU / Swish</td><td>$z\,\sigma(z)$</td><td>≈ [−0.28, ∞)</td><td>smooth</td><td>ingredient of SwiGLU (Llama and friends)</td></tr></table>
      <p>"<b>Slope</b>" is the derivative: backprop multiplies it into the gradient at every layer, so it controls how much learning signal survives. Values at three points, computed:</p>
      ~~~python
import math
import numpy as np
sigmoid = lambda x: 1 / (1 + np.exp(-x))
gelu = lambda x: x * 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
silu = lambda x: x * sigmoid(x)
x = np.array([-2.0, 0.0, 2.0])
for name, f in [('sigmoid', sigmoid), ('tanh', np.tanh), ('relu', lambda v: np.maximum(v, 0)),
                ('gelu', gelu), ('silu', silu)]:
    print(f'{name:8s}', f(x).round(4))
~~~
      ~~~out
sigmoid  [0.1192 0.5    0.8808]
tanh     [-0.964  0.     0.964]
relu     [0. 0. 2.]
gelu     [-0.0455  0.      1.9545]
silu     [-0.2384  0.      1.7616]
~~~
      <p>Note how GELU and SiLU treat $z=-2$: instead of the hard 0 of ReLU they let a small negative value through, and they are smooth at 0. In practice the difference between them is modest; the big step in history was moving from sigmoid/tanh to ReLU-like functions, because of the next problem.</p>
      <div class="callout"><b>In LLMs:</b> GPT-2/BERT use GELU in the MLP block. Llama, Mistral and most recent open models use <b>SwiGLU</b>: the block computes $\big(\text{SiLU}(\mathbf{x}W_1)\odot\mathbf{x}W_3\big)W_2$, a second linear path that <i>gates</i> the first. It gives slightly better quality per parameter, at the cost of a third weight matrix.</div>`},
    {lab:'acts'},
    {h:'Vanishing gradients, saturation and dead ReLUs', html:R`
      <p>Backprop multiplies one slope per layer. If those slopes are below 1, the product shrinks exponentially with depth; if above 1, it explodes. The sigmoid's slope is never larger than 0.25, so through 10 layers the gradient reaching the first layer is at most $0.25^{10}\approx9.5\times10^{-7}$ of what the last layer saw: the early layers receive essentially no learning signal. This is the <b>vanishing gradient</b> problem. It also bites when a unit is <b>saturated</b>: far from 0, sigmoid and tanh are flat, and a flat spot passes on almost nothing.</p>
      ~~~python
import numpy as np
s = lambda x: 1 / (1 + np.exp(-x))
slope = lambda x: s(x) * (1 - s(x))
print('sigmoid slope at 0  :', slope(0.0))
print('sigmoid slope at 5  :', round(slope(5.0), 5))
print('sigmoid slope at -10:', slope(-10.0))
print('ten layers at 0.25  :', 0.25 ** 10)
print('tanh slope at 2     :', round(1 - np.tanh(2.0) ** 2, 4))
~~~
      ~~~out
sigmoid slope at 0  : 0.25
sigmoid slope at 5  : 0.00665
sigmoid slope at -10: 4.5395807735951673e-05
ten layers at 0.25  : 9.5367431640625e-07
tanh slope at 2     : 0.0707
~~~
      <p>ReLU's slope is exactly 1 wherever the unit is active, so it does not shrink the gradient, which is the main reason it made much deeper networks trainable. Its own failure is the <b>dead ReLU</b>: a unit whose input is negative for every training example has slope 0 everywhere, so it receives no gradient and can never recover (a large learning rate that pushes a bias far negative is the usual cause). Leaky ReLU, GELU and SiLU avoid exactly-zero slopes.</p>
      <p>Depth has one more remedy that you will meet in section 5: the <b>residual connection</b> $\mathbf{x}\leftarrow\mathbf{x}+F(\mathbf{x})$ adds a path on which the slope is exactly 1, so gradients can bypass the layers' multiplications altogether.</p>`},
    {h:'Initialisation: choosing the scale of the random weights', html:R`
      <p>Section 1 showed that weights must start random. <b>How large</b> they are is just as important. A neuron computes $z=\sum_{i=1}^{n}w_ix_i$ with $n$ inputs. If the weights and inputs are independent with mean 0, then</p>
      $$\operatorname{Var}(z)=n\cdot\operatorname{Var}(w)\cdot\operatorname{Var}(x)$$
      <p>(variance = the spread squared). Each layer multiplies the signal's variance by $n\operatorname{Var}(w)$. To keep the signal steady through many layers that factor must be about 1, i.e. $\operatorname{Var}(w)=1/n$, standard deviation $1/\sqrt{n}$ (<b>Xavier/Glorot</b> initialisation, derived for tanh-like units; some variants use $2/(n_\text{in}+n_\text{out})$). ReLU zeroes half its inputs, which halves the variance, so it needs twice as much: $\operatorname{Var}(w)=2/n$ (<b>He/Kaiming</b> initialisation).</p>
      <p><b>Worked:</b> $n=256$ inputs. Xavier: std $=1/16=0.0625$. He: $\sqrt{2/256}=0.0884$. With std 0.01 instead, the per-layer variance factor is $256\cdot10^{-4}=0.0256$, so the <i>spread</i> shrinks by $\sqrt{0.0256}=0.16$ per layer; after 20 layers $0.16^{20}\approx10^{-16}$: the signal has vanished. Verify by pushing random data through 20 layers of width 256 (the number printed is the standard deviation of the activations after layers 1, 5, 10 and 20):</p>
      ~~~python
import math
import numpy as np

def run(act, std, L=20, n=256, batch=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (batch, n))                 # input with spread 1
    spreads = []
    for _ in range(L):
        W = rng.normal(0, std, (n, n))
        x = act(x @ W)
        spreads.append(x.std())
    return [spreads[i] for i in (0, 4, 9, 19)]

relu = lambda z: np.maximum(z, 0)
fmt = lambda v: f'{v:.2e}' if v < 1e-3 else f'{v:.3f}'
cases = [('tanh  std=0.01', np.tanh, 0.01),
         ('tanh  std=1/sqrt(n)', np.tanh, 1 / math.sqrt(256)),
         ('tanh  std=0.5', np.tanh, 0.5),
         ('relu  std=1/sqrt(n)', relu, 1 / math.sqrt(256)),
         ('relu  std=sqrt(2/n)', relu, math.sqrt(2 / 256))]
for name, act, std in cases:
    print(f'{name:22s}', [fmt(v) for v in run(act, std)])
~~~
      ~~~out
tanh  std=0.01         ['0.157', '1.02e-04', '1.12e-08', '1.17e-16']
tanh  std=1/sqrt(n)    ['0.629', '0.320', '0.235', '0.155']
tanh  std=0.5          ['0.949', '0.946', '0.947', '0.946']
relu  std=1/sqrt(n)    ['0.588', '0.152', '0.028', '8.55e-04']
relu  std=sqrt(2/n)    ['0.831', '0.860', '0.883', '0.876']
~~~
      <p>Read the rows. <b>Too small</b> (0.01): the signal dies ($10^{-16}$). <b>Too large</b> (0.5): the tanh units saturate at ±1, spread stuck near 0.95 with slopes near 0, so gradients would vanish instead. <b>Xavier</b> keeps tanh alive (it still decays slowly, because tanh's slope is below 1). <b>ReLU with the Xavier scale</b> halves the variance each layer and withers, while <b>He</b> holds it steady at 0.88 across all 20 layers. The lab shows the same thing as histograms of each layer's outputs:</p>`},
    {lab:'initlab'},
    {h:'Normalisation: re-centre and re-scale inside the network', html:R`
      <p>Good initialisation only helps at the start; as the weights change during training, activations can drift again. And if input features live on wildly different scales (house price in the hundreds of thousands, rooms around 3), the loss surface becomes a long narrow valley where gradient descent zig-zags (recall the optimiser lab). <b>Normalisation layers</b> fix both by standardising the numbers at chosen points inside the network:</p>
      $$\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}},\qquad y=\gamma\,\hat x+\beta$$
      <p>$\mu$ and $\sigma^2$ are the mean and variance of a group of numbers; $\varepsilon$ (like $10^{-5}$) prevents division by zero; $\gamma,\beta$ are <b>learnable</b> parameters that let the network undo the normalisation if that is what works best. What differs between the variants is <b>which numbers form the group</b>:</p>
      <ul><li><b>BatchNorm</b> (2015): for each feature, take the mean and variance <i>over the examples in the mini-batch</i> (a column of the batch matrix). Very effective in image models. Drawbacks: the output for one example depends on the other examples in its batch; it is unreliable with small batches; and at inference time there is no batch, so it uses running averages collected during training (a train/eval difference).</li>
      <li><b>LayerNorm</b> (2016): for each example separately, take the mean and variance <i>across its features</i> (a row). No dependence on other examples, identical behaviour in training and inference: the standard choice for sequence models.</li>
      <li><b>RMSNorm</b> (2019): LayerNorm without the mean subtraction, $y=\gamma\,x/\sqrt{\tfrac1n\sum x_i^2+\varepsilon}$. Slightly cheaper and works as well; used by Llama-style models.</li></ul>
      <p><b>Worked.</b> LayerNorm of the vector $(1,2,3,4)$: mean 2.5, variance $\tfrac{(1.5^2+0.5^2+0.5^2+1.5^2)}{4}=1.25$, so $\hat x=(x-2.5)/\sqrt{1.25}=(-1.342,-0.447,0.447,1.342)$. RMSNorm: $\text{RMS}=\sqrt{(1+4+9+16)/4}=2.7386$, giving $(0.365,0.730,1.095,1.461)$ (the mean is not removed). BatchNorm on a batch of 4 examples with two features $(1,2,3,4)$ and $(100,200,300,600)$ standardises each <i>column</i>:</p>
      ~~~python
import numpy as np
eps = 1e-5
v = np.array([1.0, 2.0, 3.0, 4.0])
print('LayerNorm', ((v - v.mean()) / np.sqrt(v.var() + eps)).round(4))
print('RMSNorm  ', (v / np.sqrt((v ** 2).mean() + eps)).round(4))

X = np.array([[1., 100.], [2., 200.], [3., 300.], [4., 600.]])     # 4 examples x 2 features
bn = (X - X.mean(0)) / np.sqrt(X.var(0) + eps)                     # statistics down each column
print('BatchNorm\n', bn.round(4))
print('column means', bn.mean(0).round(4) + 0.0, ' column stds', bn.std(0).round(4))
~~~
      ~~~out
LayerNorm [-1.3416 -0.4472  0.4472  1.3416]
RMSNorm   [0.3651 0.7303 1.0954 1.4606]
BatchNorm
 [[-1.3416 -1.069 ]
 [-0.4472 -0.5345]
 [ 0.4472  0.    ]
 [ 1.3416  1.6036]]
column means [0. 0.]  column stds [1. 1.]
~~~
      <p>Whatever the original scale (feature 2 was a hundred times bigger), both columns now have mean 0 and standard deviation 1. In the lab, switch between the three and watch which block of numbers is normalised together:</p>`},
    {lab:'norm'},
    {h:'Dropout and friends: fighting overfitting', html:R`
      <p>A network with enough parameters can simply <b>memorise</b> its training set: <b>overfitting</b>, where training loss keeps falling while the loss on unseen data rises. <b>Regularisation</b> is any trick that discourages memorising. The classic one for neural networks is <b>dropout</b> (Srivastava et al., 2014): during each training step, silence every hidden unit independently with probability $p$, setting its output to 0. Because the network can never count on any particular unit being present, units cannot co-depend ("co-adapt") and must learn robust, redundant features. Each step trains a different randomly thinned sub-network, and the full network at test time behaves like an average over exponentially many of them.</p>
      <p>To keep the layer's <i>average</i> output the same with and without dropout, the survivors are scaled up by $1/(1-p)$ during training ("inverted dropout"); at evaluation time dropout is simply switched off, with no scaling needed:</p>
      $$\tilde h_i=\frac{m_i}{1-p}\,h_i,\qquad m_i\sim\text{Bernoulli}(1-p)\quad(\text{1 = keep})$$
      ~~~python
import numpy as np
rng = np.random.default_rng(3)
a = np.array([1., 2., 3., 4., 5., 6.])
p = 0.5
mask = rng.random(a.shape) >= p                      # keep each unit with probability 1 - p
print('mask      ', mask.astype(int))
print('dropped   ', a * mask / (1 - p))              # survivors are doubled (1 / 0.5)

trials = 100000
with_scale = np.mean([a * (rng.random(6) >= p) / (1 - p) for _ in range(trials)], axis=0)
no_scale   = np.mean([a * (rng.random(6) >= p) for _ in range(trials)], axis=0)
print('average with 1/(1-p):', with_scale.round(2))
print('average without     :', no_scale.round(2))
~~~
      ~~~out
mask       [0 0 1 1 0 0]
dropped    [0. 0. 6. 8. 0. 0.]
average with 1/(1-p): [1.   2.01 3.01 3.99 5.   6.  ]
average without     : [0.5  1.01 1.49 2.01 2.49 2.98]
~~~
      <p>On a single step half the signal vanishes and the rest is doubled, which looks wild, but averaged over many masks the output equals the original (1, 2, 3, 4, 5, 6): scaling by $1/(1-p)$ makes dropout <b>unbiased</b>. Without it, the training-time average would be half the size of what the network sees at test time, a mismatch the model would silently pay for. In PyTorch <code>nn.Dropout(p)</code> does this and is active only after <code>model.train()</code>; <code>model.eval()</code> switches it off (forgetting <code>eval()</code> at inference time is a classic source of noisy, worse-than-expected predictions).</p>
      <p>Other regularisers: <b>weight decay</b> (shrink weights a little every step, section 4), <b>early stopping</b> (stop when validation loss stops improving), <b>data augmentation</b> (flip, crop, rephrase to create more varied examples) and simply <b>more data</b>, the best cure.</p>
      <div class="callout"><b>In LLMs:</b> models pre-trained on trillions of tokens see most text only about once, so they barely overfit and typically use little or no dropout; weight decay (about 0.1) and normalisation do the heavy lifting. Dropout matters most when fine-tuning on small datasets. Every Transformer block, by contrast, has LayerNorm/RMSNorm: it is always on.</div>`},
    {lab:'dropout'},
    {h:'Going deeper: why do residual models scale the initialisation?', html:R`
      <p>In a residual network each block <i>adds</i> its output to a running vector: $\mathbf{x}_{k+1}=\mathbf{x}_k+F_k(\mathbf{x}_k)$. Adding $L$ independent contributions of variance $v$ each grows the total variance to about $Lv$, so a 48-block model would start with a residual stream about 7 times wider in spread ($\sqrt{48}$) than a 1-block model. GPT-2 counteracts this: weights are drawn with standard deviation 0.02, and the output projection of each residual branch is additionally scaled by $1/\sqrt{N}$, where $N$ is the number of residual layers, so the total variance stays around its starting value.</p>
      <p><b>Worked:</b> with $L=48$ blocks, each adding variance $v=1$, the unscaled stream has variance $48$ (spread $6.9$); scaling each branch by $1/\sqrt{48}$ multiplies its variance by $1/48$, so the sum is $48\cdot\tfrac1{48}=1$. The same logic explains why <b>pre-norm</b> Transformers (normalise <i>before</i> each branch, so the branch always sees a well-scaled input) train more stably than the original post-norm design.</p>`}
   ],
   terms:[
    ['Activation function','The non-linear function applied to each neuron\'s score (sigmoid, tanh, ReLU, GELU, SiLU, …).'],
    ['Vanishing / exploding gradient','Backprop multiplies per-layer slopes; products below 1 shrink to 0, above 1 blow up.'],
    ['Saturation','The flat regions of sigmoid/tanh where the slope is near 0.'],
    ['Dead ReLU','A unit with slope 0 for all inputs; it can never be updated again.'],
    ['Xavier / He initialisation','Weight std $\\sqrt{1/n}$ (tanh-like) or $\\sqrt{2/n}$ (ReLU) so signal variance is preserved layer to layer.'],
    ['BatchNorm / LayerNorm / RMSNorm','Standardise across the batch (per feature), across features (per example), or only rescale by the RMS.'],
    ['Dropout','Randomly zero units during training; scale survivors by $1/(1-p)$; off at evaluation.'],
    ['Overfitting / regularisation','Memorising the training set / any technique that discourages it.']],
   takeaways:[
    'Without an activation function layers collapse; sigmoid/tanh saturate and vanish gradients, ReLU-style functions keep slope 1, GELU/SiLU are smooth variants used in LLMs.',
    'Signal variance multiplies by $n\\operatorname{Var}(w)$ per layer: use std $\\sqrt{1/n}$ (Xavier) or $\\sqrt{2/n}$ (He, for ReLU). Too small vanishes, too large saturates or explodes.',
    'LayerNorm/RMSNorm standardise each example across its features (Transformers); BatchNorm standardises each feature across the batch (CNNs) and needs running statistics at inference.',
    'Dropout zeroes units with probability $p$ in training and rescales by $1/(1-p)$; always call eval() before inference. Big-data LLM pretraining uses little of it.'],
   links:[['CS231n — Neural Networks Part 2: setting up the data and the model','https://cs231n.github.io/neural-networks-2/'],['He et al. — Delving deep into rectifiers (He init)','https://arxiv.org/abs/1502.01852'],['Ioffe & Szegedy — Batch Normalization','https://arxiv.org/abs/1502.03167'],['Ba et al. — Layer Normalization','https://arxiv.org/abs/1607.06450'],['Srivastava et al. — Dropout (JMLR)','https://jmlr.org/papers/v15/srivastava14a.html']],
   check:[
    [R`Why do we need a non-linear activation between layers? Give a numeric illustration.`, R`<p>Two linear layers compute $W_2(W_1\mathbf{x})=(W_2W_1)\mathbf{x}$, a single matrix; e.g. $W_1=\begin{pmatrix}1&0\\0&2\end{pmatrix}$, $W_2=\begin{pmatrix}3&0\\0&1\end{pmatrix}$ equal $\begin{pmatrix}3&0\\0&2\end{pmatrix}$. A deep linear network therefore represents only straight-line relationships and could not even learn XOR. A non-linearity between layers (ReLU, tanh, GELU, …) lets each layer bend space, so depth adds expressive power.</p>`],
    [R`Each of 10 layers has a sigmoid whose slope happens to be at its maximum 0.25. By what factor at most is the gradient scaled by the time it reaches the first layer? What does ReLU change?`, R`<p>$0.25^{10}\approx9.5\times10^{-7}$: the gradient is about a millionth of its original size (and that ignores the weights, which can scale it further). ReLU's slope is exactly 1 for active units, so this shrinking factor disappears; the remaining danger is units that are inactive (slope 0).</p>`],
    [R`A ReLU layer has 512 inputs. What standard deviation does He initialisation use? What would Xavier ($1/\sqrt n$) give, and why is it worse for ReLU?`, R`<p>He: $\sqrt{2/512}=\sqrt{1/256}=0.0625$. Xavier: $1/\sqrt{512}=0.0442$. ReLU zeroes about half the pre-activations, halving the variance each layer; Xavier does not compensate, so after $L$ layers the spread is multiplied by about $(1/\sqrt2)^L$ ($0.7^{20}\approx10^{-3}$ — see the table above), while He's extra factor 2 cancels the loss.</p>`],
    [R`Compute LayerNorm (ignore $\gamma,\beta,\varepsilon$) of $(2,4,6,8)$. Which normalisation would you choose for a sequence model with batch size 1, and why?`, R`<p>Mean $=5$, deviations $(-3,-1,1,3)$, variance $=(9+1+1+9)/4=5$, std $=\sqrt5=2.236$. Normalised: $(-1.342,-0.447,0.447,1.342)$. With batch size 1, BatchNorm would have a single example to compute statistics from (useless), whereas LayerNorm uses only the example's own features and behaves identically in training and inference, so use LayerNorm (or RMSNorm).</p>`],
    [R`Dropout with $p=0.2$: a unit with activation 2.0 survives the mask during training. What value does the next layer see? What at evaluation time? Why scale at all?`, R`<p>Training: $2.0/(1-0.2)=2.0\times1.25=2.5$. Evaluation: dropout is off, so 2.0. The unit survives with probability 0.8, so its expected training-time value is $0.8\cdot2.5+0.2\cdot0=2.0$, the same as the evaluation value; without the 1.25 the expectations would differ (1.6 vs 2.0) and the model would see a systematic shift at test time.</p>`]]},

  /* ------------------------------------------------------------------ 4 */
  {id:'optim', title:'Optimizers & learning-rate schedules',
   hook:'Gradients say which way is downhill; the optimiser decides how far and how smoothly to step, per parameter and over time. Here is what AdamW, warm-up, cosine decay and gradient clipping actually do, and why every LLM run uses all four.',
   blocks:[
    {h:'Where the Math for AI topic left off', html:R`
      <p>You already have the basic move: $w\leftarrow w-\eta\,\nabla L(w)$, estimated on a random <b>mini-batch</b> (stochastic gradient descent, SGD), plus two upgrades: <b>momentum</b> (a running velocity that smooths zig-zags) and <b>Adam</b> (per-parameter step sizes). This section opens the black box: exactly what Adam computes, how AdamW differs, how the learning rate should change during a run, and how to stop one bad batch from wrecking training. Treat the three ingredients of an update separately:</p>
      <ul><li><b>direction</b>: the gradient, averaged over time to cancel noise (momentum);</li><li><b>per-parameter scale</b>: parameters with consistently large gradients take smaller steps (adaptivity);</li><li><b>global step size</b>: the learning rate, which should follow a schedule over training.</li></ul>
      <p>A note on noise: a mini-batch gradient is only an estimate of the true gradient; the more examples in a batch, the less noisy it is (its error shrinks like $1/\sqrt{\text{batch size}}$). That is why the batch size, the learning rate and the schedule are tuned together.</p>`},
    {h:'Adam, step by step', html:R`
      <p>For every parameter, Adam keeps two running averages of what it has seen, with decay rates $\beta_1=0.9$ and $\beta_2=0.999$ by default:</p>
      $$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$
      $$\hat m_t=\frac{m_t}{1-\beta_1^{\,t}}\qquad\hat v_t=\frac{v_t}{1-\beta_2^{\,t}}\qquad w\leftarrow w-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}$$
      <p>$g_t$ is the gradient at step $t$. $m$ is the average <i>direction</i> (momentum). $v$ is the average <i>squared</i> gradient: the typical gradient size. The step is the direction divided by the size, so it is a <b>dimensionless number between about $-1$ and $+1$, multiplied by the learning rate</b>: every parameter moves by roughly $\eta$ per step regardless of whether its raw gradient is $0.005$ or $50$. The hats are the <b>bias correction</b>: $m$ and $v$ start at 0, so in the first steps they underestimate (at $t=1$: $m=0.1\,g$ instead of $g$); dividing by $1-\beta^t$ repairs that. $\varepsilon\approx10^{-8}$ prevents division by zero.</p>
      ~~~python
# adam.py
import numpy as np

def adam_step(w, g, m, v, t, lr=0.1, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
    m = b1 * m + (1 - b1) * g                  # running average of the gradient
    v = b2 * v + (1 - b2) * g * g              # running average of the squared gradient
    m_hat = m / (1 - b1 ** t)                  # bias correction: m and v start at 0
    v_hat = v / (1 - b2 ** t)
    w = w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)    # wd: decoupled weight decay (AdamW)
    return w, m, v

if __name__ == '__main__':
    for g in (0.5, 50.0, 0.005):               # first step, three very different gradient sizes
        w, m, v = adam_step(0.0, g, 0.0, 0.0, 1)
        print(f'g = {g:<6}  step = {-w:.4f}')

    w, m, v = 1.0, 0.0, 0.0
    for t, g in enumerate([0.5, 0.5, -0.5, 0.5], 1):
        w, m, v = adam_step(w, g, m, v, t)
        print(t, 'w =', round(w, 4), ' m =', round(m, 4), ' v =', round(v, 6))
~~~
      ~~~out
g = 0.5     step = 0.1000
g = 50.0    step = 0.1000
g = 0.005   step = 0.1000
1 w = 0.9  m = 0.05  v = 0.00025
2 w = 0.8  m = 0.095  v = 0.0005
3 w = 0.7738  m = 0.0355  v = 0.000749
4 w = 0.7261  m = 0.0819  v = 0.000999
~~~
      <p>The first row of output is the key fact: gradients differing by a factor of 10,000 all produce the same first step, $\eta=0.1$. In the second part the gradient keeps its sign twice ($w$ drops 0.1 per step), then flips sign: $m$ shrinks to 0.0355 and the third step is only $0.026$, because Adam distrusts a direction that just reversed. Consistent gradients move a parameter at full speed; contradictory ones barely move it.</p>`},
    {kind:'example', h:'Going deeper: why Adam is a signal-to-noise filter', html:R`
      <p>Take the ratio $\hat m/\sqrt{\hat v}$ as the step multiplier. If the gradient is <b>constant</b> at $0.5$, then $\hat m=0.5$ and $\hat v=0.25$: ratio $=1$, full step. If the gradient is <b>pure noise</b>, alternating $+0.5,-0.5,\dots$, the average cancels while the size does not: $m$ settles near $\pm0.1/1.9\cdot0.5=\pm0.026$ but $\hat v$ stays $0.25$, so the ratio is about $0.05$: roughly 19 times smaller steps. Adam therefore automatically moves quickly along directions where gradients agree and slowly where they are noise. Check:</p>
      ~~~python
import numpy as np
from adam import adam_step

def multiplier(grads):
    m = v = 0.0
    for t, g in enumerate(grads, 1):
        _, m, v = adam_step(0.0, g, m, v, t)
    t = len(grads)
    return abs(m / (1 - 0.9 ** t)) / np.sqrt(v / (1 - 0.999 ** t))

print('constant gradient   :', round(multiplier([0.5] * 200), 4))
print('alternating gradient:', round(multiplier([0.5, -0.5] * 100), 4))
~~~
      ~~~out
constant gradient   : 1.0
alternating gradient: 0.0526
~~~`},
    {h:'AdamW: weight decay done right', html:R`
      <p><b>Weight decay</b> shrinks every weight slightly each step, $w\leftarrow w-\eta\lambda w$ with a small $\lambda$ (like 0.1): an old regulariser that keeps weights small and models smoother. Classic "L2 regularisation" does it by adding $\lambda w$ to the gradient. Inside Adam that is a mistake: the added term gets divided by $\sqrt{\hat v}$ like any gradient, so the effective decay depends on the gradient scale: it nearly vanishes for parameters with large gradients and is far too strong for those with tiny ones. <b>AdamW</b> (Loshchilov &amp; Hutter, 2017) applies the decay <i>outside</i> the adaptive step: $w\leftarrow w-\eta\big(\hat m/(\sqrt{\hat v}+\varepsilon)+\lambda w\big)$. Every weight then decays by the same fraction $\eta\lambda$ per step. Compare on a weight that has zero data gradient (so only the regulariser acts):</p>
      ~~~python
from adam import adam_step

lr, lam = 0.01, 0.1
for w0 in (2.0, 0.2):
    w_adamw, _, _ = adam_step(w0, 0.0, 0.0, 0.0, 1, lr=lr, wd=lam)      # decay applied outside Adam
    w_l2, _, _    = adam_step(w0, lam * w0, 0.0, 0.0, 1, lr=lr)         # L2: lam*w added to the gradient
    print(f'w = {w0}:  AdamW -> {w_adamw:.4f}   Adam+L2 -> {w_l2:.4f}')
~~~
      ~~~out
w = 2.0:  AdamW -> 1.9980   Adam+L2 -> 1.9900
w = 0.2:  AdamW -> 0.1998   Adam+L2 -> 0.1900
~~~
      <p>AdamW shrinks both weights by the same 0.1% ($\eta\lambda=0.001$), as intended. Adam+L2 moves both by the full step $\eta=0.01$ (the normalisation turns any gradient into $\pm1$), which is a 0.5% shrink of the first but a 5% shrink of the second, depending on gradient size, not on the weight. That mismatch is why AdamW replaced Adam+L2 in practice.</p>
      <div class="callout"><b>In LLMs:</b> the standard recipe is AdamW with $\beta_1=0.9$, $\beta_2=0.95$ (a shorter memory than 0.999, so it reacts faster to the changing data), weight decay 0.1 (usually not applied to biases and norm gains) and $\varepsilon=10^{-8}$. GPT-3 used exactly these $\beta$ values; its learning rates ranged from $6\times10^{-4}$ for the 125M model down to $6\times10^{-5}$ for the 175B one: <b>the bigger the model, the smaller the stable learning rate</b>.</div>`},
    {h:'Why Adam helps: an ill-conditioned valley', html:R`
      <p>Remember the narrow valley from Math for AI: one direction is steep, another is flat. Plain SGD must keep its step small enough not to blow up on the steep direction, so it crawls along the flat one. Below is a loss that is 25 times steeper in $w_2$ than $w_1$, started at $(4,1)$, and run for 60 steps with hand-tuned settings for each method:</p>
      ~~~python
import numpy as np
from adam import adam_step

loss = lambda w: 0.5 * (w[0] ** 2 + 25 * w[1] ** 2)      # curvature 1 in w1 but 25 in w2
grad = lambda w: np.array([w[0], 25 * w[1]])

def run(name, steps=60):
    w, m, v, vel = np.array([4.0, 1.0]), np.zeros(2), np.zeros(2), np.zeros(2)
    for t in range(1, steps + 1):
        g = grad(w)
        if name == 'SGD':
            w = w - 0.03 * g                  # lr must stay below 2/25 = 0.08 or w2 diverges
        elif name == 'SGD+momentum':
            vel = 0.9 * vel + g
            w = w - 0.01 * vel
        else:
            w, m, v = adam_step(w, g, m, v, t, lr=0.3)
    return loss(w)

for name in ('SGD', 'SGD+momentum', 'Adam'):
    print(f'{name:13s} loss after 60 steps: {run(name):.6f}')
~~~
      ~~~out
SGD           loss after 60 steps: 0.206870
SGD+momentum  loss after 60 steps: 0.021452
Adam          loss after 60 steps: 0.002407
~~~
      <p>Same budget of 60 steps: momentum ends about 10 times lower than SGD and Adam about 90 times lower. Adam divides each coordinate by its own typical gradient size, which undoes the 25-fold difference in steepness. (Adam's step is $\pm\eta$-sized, so with a constant $\eta$ it will jitter near the minimum: another reason to <b>decay</b> the learning rate, next.)</p>`},
    {h:'Learning-rate schedules: warm-up, then decay', html:R`
      <p>A single constant learning rate is a compromise: large enough to make fast early progress, yet too large to settle precisely at the end. So the rate changes over the run:</p>
      <ul><li><b>Warm-up</b>: start near 0 and rise linearly to the peak over the first steps. At the very start the weights are random, Adam's averages $m,v$ are based on one or two noisy batches, and big steps can push the model into a bad region from which it never recovers. Warm-up lets the statistics settle first.</li>
      <li><b>Decay</b>: afterwards, lower the rate gradually (<b>cosine</b>: half a cosine wave down to about 10% of the peak, the most popular; <b>linear</b>; or <b>step</b> decay: divide by 10 at fixed milestones). Smaller steps late in training average out the batch noise and let the model sink into a minimum rather than bounce around it.</li>
      <li><b>WSD</b> (warm-up, stable, decay): hold the peak for most of training and decay only over the last ~10–20%. It lets you stop or extend the run flexibly and is increasingly popular.</li></ul>
      ~~~python
import math

def lr_at(step, warmup=100, total=1000, peak=6e-4, floor=6e-5):
    if step < warmup:
        return peak * step / warmup                                          # linear warm-up from 0
    progress = (step - warmup) / (total - warmup)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))  # cosine decay

for s in (0, 50, 100, 325, 550, 775, 1000):
    print(f'step {s:4d}  lr = {lr_at(s):.2e}')
~~~
      ~~~out
step    0  lr = 0.00e+00
step   50  lr = 3.00e-04
step  100  lr = 6.00e-04
step  325  lr = 5.21e-04
step  550  lr = 3.30e-04
step  775  lr = 1.39e-04
step 1000  lr = 6.00e-05
~~~
      <p>Halfway through the decay (step 550, progress 0.5) the cosine is exactly 0: $\text{lr}=\text{floor}+\tfrac12(\text{peak}-\text{floor})=3.3\times10^{-4}$. Draw the curve and compare the shapes yourself:</p>`},
    {lab:'sched'},
    {h:'Batch size and the learning rate', html:R`
      <p>Larger batches give a less noisy gradient, so a larger learning rate becomes safe. A rule of thumb from large-batch image training (Goyal et al., 2017) is the <b>linear scaling rule</b>: multiply the batch size by $k$, multiply the learning rate by $k$ (with a longer warm-up). Example: a good rate of $3\times10^{-4}$ at batch 256 suggests $3\times10^{-4}\cdot\tfrac{4096}{256}=4.8\times10^{-3}$ at batch 4096. It is a starting point, not a law: for Adam a square-root scaling is often a better guess, and beyond a "critical batch size" extra examples stop helping. LLM batches are counted in tokens (often millions per step) and are frequently <i>ramped up</i> during a run. When your GPU cannot hold the batch you want, <b>gradient accumulation</b> (section 6) simulates it.</p>`},
    {h:'Gradient clipping: a seatbelt', html:R`
      <p>Occasionally a batch produces a gigantic gradient (an unusual sequence, a numerical glitch). One update with such a gradient can throw the weights far from where they were and undo hours of progress: a <b>loss spike</b>. <b>Gradient clipping by global norm</b> caps the damage: compute the length of the gradient of <i>all</i> parameters together, $\lVert g\rVert=\sqrt{\sum_i g_i^2}$, and if it exceeds a threshold $c$ rescale the whole gradient to length $c$:</p>
      $$g\leftarrow g\cdot\min\!\Big(1,\ \frac{c}{\lVert g\rVert}\Big)$$
      <p>The <i>direction</i> is untouched; only the length is limited. Normal gradients (below $c$) pass unchanged.</p>
      ~~~python
import numpy as np

def clip_grad_norm(grads, max_norm):
    total = np.sqrt(sum((g ** 2).sum() for g in grads))      # one norm over ALL parameters
    scale = min(1.0, max_norm / (total + 1e-6))
    return [g * scale for g in grads], total

g, n = clip_grad_norm([np.array([3.0, 4.0])], 1.0)
print('norm', n, '->', g[0].round(3))
g, n = clip_grad_norm([np.array([3.0]), np.array([4.0, 12.0])], 1.0)     # two tensors
print('norm', n, '->', [x.round(3).tolist() for x in g])
g, n = clip_grad_norm([np.array([0.3, 0.4])], 1.0)
print('norm', n, '->', g[0].round(3), '(below the limit: unchanged)')
~~~
      ~~~out
norm 5.0 -> [0.6 0.8]
norm 13.0 -> [[0.231], [0.308, 0.923]]
norm 0.5 -> [0.3 0.4] (below the limit: unchanged)
~~~
      <p>$(3,4)$ has length 5, so with $c=1$ it is scaled by $\tfrac15$ to $(0.6,0.8)$ (still pointing the same way, now length 1). In PyTorch: <code>torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)</code> between <code>backward()</code> and <code>step()</code>. Try the simulation: a single weight with occasional spikes, with and without clipping.</p>`},
    {lab:'clip'},
    {h:'Putting it together, and what it costs in memory', html:R`
      <p>A typical LLM pre-training recipe (GPT-3 and its successors, up to small variations): AdamW with $\beta=(0.9,0.95)$, weight decay 0.1; linear warm-up over the first 0.1% or so of training; cosine decay down to 10% of the peak; global-norm clipping at 1.0; peak learning rate smaller for bigger models. Each piece you now understand fixes one specific failure: warm-up (unreliable early statistics), adaptivity (different parameters need different step sizes), decay (settling), clipping (outlier batches), decoupled weight decay (regularisation independent of gradient scale).</p>
      <p><b>The memory cost.</b> Adam stores two extra numbers ($m$ and $v$) for every parameter on top of the weights and the gradients. In the usual mixed-precision recipe each parameter needs 2 bytes (16-bit weight) + 2 (16-bit gradient) + 4 (32-bit master weight) + 4 ($m$) + 4 ($v$) $=16$ bytes. A 7-billion-parameter model therefore needs $7\times10^9\cdot16=112$ GB for weights and optimiser state alone, before activations, which is more than one 80 GB GPU. See the calculator in section 6. Newer optimisers (Lion, Muon, Sophia and others) exist and are an active area, but AdamW remains the default.</p>`}
   ],
   terms:[
    ['Mini-batch / SGD','A small random sample of examples used to estimate the gradient; noisy but cheap.'],
    ['Momentum','A running average of past gradients that smooths direction.'],
    ['Adam','Momentum plus a per-parameter step size obtained by dividing by the running RMS of the gradient.'],
    ['Bias correction','Dividing $m,v$ by $1-\\beta^t$ to undo their start at zero.'],
    ['Weight decay / AdamW','Shrink weights by a fixed fraction every step, applied separately from the adaptive gradient step.'],
    ['Warm-up / cosine decay / WSD','Learning-rate schedules: ramp up, decay along a cosine, or hold then drop at the end.'],
    ['Gradient clipping','Rescale the global gradient to length at most $c$ to limit the damage of outlier batches.'],
    ['Loss spike','A sudden jump in training loss, often from one huge gradient step.']],
   takeaways:[
    'Adam steps by $\\eta\\,\\hat m/\\sqrt{\\hat v}$: about $\\eta$ per parameter for consistent gradients, much less for noisy ones, independent of gradient scale.',
    'Use AdamW: decay the weights outside the adaptive step so the decay does not depend on gradient size.',
    'Learning rate follows a schedule: linear warm-up, then cosine (or linear/WSD) decay to about 10% of the peak.',
    'Clip the global gradient norm (typically 1.0) to survive outlier batches. Adam needs 2 extra numbers per parameter: about 16 bytes/parameter in mixed precision.'],
   links:[['Loshchilov & Hutter — Decoupled Weight Decay Regularization (AdamW)','https://arxiv.org/abs/1711.05101'],['Kingma & Ba — Adam','https://arxiv.org/abs/1412.6980'],['Goyal et al. — Accurate, Large Minibatch SGD','https://arxiv.org/abs/1706.02677'],['Sebastian Ruder — An overview of gradient descent optimization algorithms','https://www.ruder.io/optimizing-gradient-descent/'],['Brown et al. — Language Models are Few-Shot Learners (GPT-3)','https://arxiv.org/abs/2005.14165']],
   check:[
    [R`Adam, first step ($t=1$), gradient $g=2.0$, learning rate $0.01$, defaults for $\beta$. What is the size of the step?`, R`<p>$m=0.1\cdot2=0.2$, $v=0.001\cdot4=0.004$. Corrections: $\hat m=0.2/0.1=2$, $\hat v=0.004/0.001=4$. Step $=0.01\cdot2/\sqrt4=\mathbf{0.01}$: the learning rate itself, independent of $g$.</p>`],
    [R`Why does training use learning-rate warm-up?`, R`<p>At the start the weights are random and Adam's $m$ and $v$ are built from only a few noisy batches, so steps are unreliable; a large learning rate then can send the model into a bad region (or cause a loss spike) from which it recovers poorly. A short linear ramp from 0 to the peak lets the gradient statistics settle before steps become large.</p>`],
    [R`A weight is $0.5$, with learning rate $0.1$ and weight decay $\lambda=0.01$. How much does <b>AdamW</b>'s decay term remove in one step, and why is the amount independent of the gradient?`, R`<p>Decay term: $\eta\lambda w=0.1\cdot0.01\cdot0.5=0.0005$ (a 0.1% shrink, $w\to0.4995$). It is applied directly to the weight, outside the $\hat m/\sqrt{\hat v}$ ratio, so the gradient size never enters; with L2-in-the-gradient the term would be rescaled by $1/\sqrt{\hat v}$.</p>`],
    [R`Gradient clipping with threshold $c=2$ is applied to a gradient $(6,8)$. What is the result and what is preserved?`, R`<p>Norm $=\sqrt{36+64}=10>2$, so scale by $c/\lVert g\rVert=0.2$: $(1.2,1.6)$, of length 2. The <b>direction</b> is preserved; only the magnitude is capped.</p>`],
    [R`Using the cosine schedule from the page (warm-up 100, total 1000, peak $6\times10^{-4}$, floor $6\times10^{-5}$), compute the learning rate at step 325.`, R`<p>Progress $=(325-100)/900=0.25$; $\cos(\pi\cdot0.25)=0.7071$. $\text{lr}=6\times10^{-5}+\tfrac12(5.4\times10^{-4})(1+0.7071)=6\times10^{-5}+4.61\times10^{-4}=\mathbf{5.21\times10^{-4}}$, matching the table.</p>`]]},

  /* ------------------------------------------------------------------ 5 */
  {id:'cnnrnn', title:'CNNs, RNNs and LSTMs (for context)',
   hook:'Before Transformers, two ideas dominated: share weights across space (convolutions, for images) and share weights across time (recurrent networks, for sequences). You will meet their vocabulary everywhere; here is the essence of each, briefly but with real numbers.',
   blocks:[
    {h:'Images: why a plain MLP is the wrong tool', html:R`
      <p>A $32\times32$ colour image is $32\cdot32\cdot3=3072$ numbers. Feed it to a dense layer that outputs a same-sized map of 16 feature channels ($32\cdot32\cdot16=16{,}384$ numbers) and that single layer needs $3072\cdot16{,}384+16{,}384=\mathbf{50{,}348{,}032}$ weights. Worse, it treats pixels as unrelated list entries: a cat in the top-left corner and the same cat in the bottom-right look like completely different inputs and must be learned separately. Two facts about images are ignored:</p>
      <ul><li><b>Locality</b>: what matters for detecting an edge or an eye is a small neighbourhood of pixels, not the whole image.</li><li><b>Translation invariance</b>: the same pattern is worth detecting everywhere in the image.</li></ul>
      <p>A <b>convolutional neural network (CNN)</b> builds both facts into the architecture: use one small set of weights, a <b>kernel</b> (or <b>filter</b>), and <b>slide</b> it across the whole image. At each position, multiply the pixels under the kernel by the kernel's weights and add up: one number of the output <b>feature map</b>.</p>
      <div class="analogy"><b>Picture it:</b> a rubber stamp of a tiny pattern detector that you press over every spot of the picture, writing down how strongly each spot matches the pattern. One stamp, thousands of places: that is "weight sharing".</div>`},
    {kind:'example', h:'A convolution by hand', html:R`
      <p>Image: $6\times6$, dark (0) on the left three columns and bright (1) on the right three. Kernel (a vertical-edge detector): rows $(1,0,-1)$, repeated three times. At each of the $4\times4$ positions compute $\sum_{a,b}K_{ab}\,I_{i+a,\,j+b}$. A window entirely in a flat region gives 0 (left pixels and right pixels cancel). A window straddling the dark→bright boundary has dark pixels on the $+1$ side and bright pixels on the $-1$ side: each of its three rows adds $0\cdot1+1\cdot(-1)=-1$, total $-3$.</p>
      ~~~python
import numpy as np
img = np.array([[0, 0, 0, 1, 1, 1]] * 6, float)             # 6x6: dark left half, bright right half
kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], float)   # vertical-edge detector

def conv2d(img, k, stride=1, pad=0):
    if pad:
        img = np.pad(img, pad)
    kh, kw = k.shape
    oh, ow = (img.shape[0] - kh) // stride + 1, (img.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = img[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = (patch * k).sum()                    # multiply 9 pairs, add up
    return out

print(conv2d(img, kernel))
print('pad=1:', conv2d(img, kernel, pad=1).shape, '  stride=2:', conv2d(img, kernel, stride=2).shape)
print('conv params:', 3 * 3 * 3 * 16 + 16, '  dense layer for the same job:', 3072 * 16384 + 16384)
~~~
      ~~~out
[[ 0. -3. -3.  0.]
 [ 0. -3. -3.  0.]
 [ 0. -3. -3.  0.]
 [ 0. -3. -3.  0.]]
pad=1: (6, 6)   stride=2: (2, 2)
conv params: 448   dense layer for the same job: 50348032
~~~
      <p>The $-3$ column is exactly where the edge lies. The same 9 weights found it at every row. The last line is the punchline: a $3\times3$ convolution from 3 colour channels to 16 feature maps has $3\cdot3\cdot3\cdot16+16=448$ parameters instead of 50 million. <b>Output size:</b> for input width $n$, kernel $k$, padding $p$ (zeros added around the border) and stride $s$ (how many pixels the kernel jumps), the output width is $\big\lfloor\frac{n+2p-k}{s}+1\big\rfloor$. (Strictly this operation is called cross-correlation; deep learning calls it convolution and does not flip the kernel.) Slide it yourself and draw your own image:</p>`},
    {lab:'conv'},
    {h:'Stacking: from edges to objects', html:R`
      <p>One convolution layer with several kernels gives several feature maps (<b>channels</b>). A real CNN stacks blocks of <b>convolution → ReLU → pooling</b>. <b>Max pooling</b> keeps the largest value in each small window (typically $2\times2$), halving the image size so deeper layers see a bigger area with less computation. Because each layer looks at a small patch of the previous layer's output, the region of the original image that can influence one value, its <b>receptive field</b>, grows with depth: after $L$ stacked $3\times3$ convolutions it is $(2L+1)\times(2L+1)$. The learned features form a hierarchy, found by trained networks without anyone programming it: first layers respond to edges and colours, middle layers to textures and parts (wheels, eyes), late layers to whole objects. The final feature maps are flattened and handed to an ordinary dense layer for the class scores.</p>
      ~~~python
import torch, torch.nn as nn

net = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # 1x28x28 -> 8x14x14
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # -> 16x7x7
    nn.Flatten(), nn.Linear(16 * 7 * 7, 10))                         # -> 10 class scores
x = torch.zeros(1, 1, 28, 28)                                        # one 28x28 grey image
for layer in net:
    x = layer(x)
    print(f'{layer.__class__.__name__:10s}', tuple(x.shape))
print(sum(p.numel() for p in net.parameters()), 'parameters')
~~~
      ~~~out
Conv2d     (1, 8, 28, 28)
ReLU       (1, 8, 28, 28)
MaxPool2d  (1, 8, 14, 14)
Conv2d     (1, 16, 14, 14)
ReLU       (1, 16, 14, 14)
MaxPool2d  (1, 16, 7, 7)
Flatten    (1, 784)
Linear     (1, 10)
9098 parameters
~~~
      <p>A complete digit classifier in 9,098 parameters. The first convolution alone has 80; a dense layer producing the same $8\times28\times28$ outputs from 784 pixels would need $784\cdot6272+6272=4{,}923{,}520$. Landmarks: LeNet (1998, digits), <b>AlexNet</b> (2012, the ImageNet win that started the deep-learning boom), VGG, and <b>ResNet</b> (2015), whose <b>residual connections</b> ($\mathbf{x}\leftarrow\mathbf{x}+F(\mathbf{x})$) made 100+ layer networks trainable; Transformers inherited that trick.</p>
      <div class="callout"><b>In LLMs:</b> language models do not use image convolutions, but the ideas survive: Vision Transformers cut an image into patches (like a stride-16 convolution), audio models such as Whisper start with a couple of 1-D convolutions over the sound signal, and "weight sharing" (the same transformation reused at many positions) is exactly how a Transformer applies the same attention and MLP weights to every token.</div>`},
    {h:'Sequences: recurrent networks', html:R`
      <p>Text, audio and time series are <b>sequences</b>: variable length, order matters. A <b>recurrent neural network (RNN)</b> reads one element at a time and carries a <b>hidden state</b> $\mathbf{h}$, its running memory of everything so far, from one step to the next. The same weights are reused at every step:</p>
      $$\mathbf{h}_t=\tanh\!\big(W_{xh}\,\mathbf{x}_t+W_{hh}\,\mathbf{h}_{t-1}+\mathbf{b}\big)$$
      <p>$\mathbf{x}_t$ is the input at step $t$ (for text, an embedding of the current token) and $\mathbf{h}_0=\mathbf{0}$. To predict the next character you attach an output layer to $\mathbf{h}_t$. <b>Unrolled over time</b>, an RNN is an ordinary deep network with one layer per step and all layers sharing the same weights, so we train it with ordinary backprop, called <b>backpropagation through time</b>. Three steps with a 2-number hidden state:</p>
      ~~~python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
Wxh = np.array([[0.5, -0.3], [0.2, 0.8]])
Whh = np.array([[0.1, 0.4], [-0.5, 0.3]])
xs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]
h = np.zeros(2)
for t, x in enumerate(xs, 1):
    h = np.tanh(Wxh @ x + Whh @ h)          # same weights every step; h carries the memory
    print('h', t, '=', h)
~~~
      ~~~out
h 1 = [0.4621 0.1974]
h 2 = [-0.1731  0.5568]
h 3 = [0.3846 0.8493]
~~~
      <p>Step 3's state $\mathbf{h}_3$ depends on all three inputs: $\mathbf{x}_1$ reached it through $\mathbf{h}_1$ and $\mathbf{h}_2$. That is the memory. It is also the problem: to learn from $\mathbf{x}_1$, the gradient must travel back through <i>every</i> step, and at each step it is multiplied by the same matrix ($W_{hh}^{\!\top}$, scaled by the slope of tanh). A product of many factors below 1 shrinks to nothing; above 1 it explodes:</p>
      ~~~python
print('0.9 ** 50 =', round(0.9 ** 50, 5), '   1.1 ** 50 =', round(1.1 ** 50, 1))
~~~
      ~~~out
0.9 ** 50 = 0.00515    1.1 ** 50 = 117.4
~~~
      <p>Over 50 steps a factor of 0.9 leaves half a percent of the gradient, and 1.1 amplifies it 117 times. So vanilla RNNs have trouble remembering more than roughly 10 to 20 steps, and exploding gradients are tamed with gradient clipping (section 4). Explore it, including a strong-input case where tanh saturates and kills the gradient anyway:</p>`},
    {lab:'rnn'},
    {h:'LSTM: a memory with a gradient highway', html:R`
      <p>The <b>LSTM</b> (long short-term memory, 1997) fixes the vanishing problem with one design idea: keep a separate <b>cell state</b> $\mathbf{c}$ that is updated <i>additively</i> and controlled by <b>gates</b>. A gate is a sigmoid output between 0 (closed) and 1 (open) that multiplies a signal. Per step, from the input $\mathbf{x}$ and previous state $\mathbf{h}_{t-1}$:</p>
      $$\begin{aligned}\mathbf{f}&=\sigma(W_f[\mathbf{h}_{t-1},\mathbf{x}]+\mathbf{b}_f)&&\text{forget gate: how much old memory to keep}\\ \mathbf{i}&=\sigma(W_i[\mathbf{h}_{t-1},\mathbf{x}]+\mathbf{b}_i)&&\text{input gate: how much new content to write}\\ \tilde{\mathbf{c}}&=\tanh(W_c[\mathbf{h}_{t-1},\mathbf{x}]+\mathbf{b}_c)&&\text{candidate new content}\\ \mathbf{c}_t&=\mathbf{f}\odot\mathbf{c}_{t-1}+\mathbf{i}\odot\tilde{\mathbf{c}}&&\text{cell state: keep some, add some}\\ \mathbf{o}&=\sigma(W_o[\mathbf{h}_{t-1},\mathbf{x}]+\mathbf{b}_o),\quad\mathbf{h}_t=\mathbf{o}\odot\tanh(\mathbf{c}_t)&&\text{output gate and new hidden state}\end{aligned}$$
      <p>The crucial line is $\mathbf{c}_t=\mathbf{f}\odot\mathbf{c}_{t-1}+\dots$: the derivative of $\mathbf{c}_t$ with respect to $\mathbf{c}_{t-1}$ is simply $\mathbf{f}$, with no weight matrix and no squashing in the way. If the forget gate stays near 1, the gradient flows backward almost unchanged: a <b>gradient highway</b> (the same trick as residual connections). One step with a single memory cell:</p>
      ~~~python
import math
sigmoid = lambda z: 1 / (1 + math.exp(-z))
x, h_prev, c_prev = 1.0, 0.5, 2.0
# (weight on x, weight on h_prev, bias) for each gate
P = {'forget': (0.5, 0.5, 2.0), 'input': (1.0, 0.0, 0.0), 'output': (0.5, 0.5, 0.0), 'candidate': (1.0, 1.0, 0.0)}
z = {k: wx * x + wh * h_prev + b for k, (wx, wh, b) in P.items()}
f, i, o = sigmoid(z['forget']), sigmoid(z['input']), sigmoid(z['output'])
g = math.tanh(z['candidate'])
c = f * c_prev + i * g                       # keep f of the old memory, add i of the candidate
h = o * math.tanh(c)
print({k: round(v, 4) for k, v in z.items()})
print('f', round(f, 4), 'i', round(i, 4), 'o', round(o, 4), 'g', round(g, 4))
print('c', round(c, 4), ' h', round(h, 4), '  dc/dc_prev = f =', round(f, 4))
print('0.95**30 =', round(0.95 ** 30, 4), '  0.999**30 =', round(0.999 ** 30, 4))
~~~
      ~~~out
{'forget': 2.75, 'input': 1.0, 'output': 0.75, 'candidate': 1.5}
f 0.9399 i 0.7311 o 0.6792 g 0.9051
c 2.5415  h 0.6708   dc/dc_prev = f = 0.9399
0.95**30 = 0.2146   0.999**30 = 0.9704
~~~
      <p>A forget bias of $+2$ (a common initialisation) makes $f=0.94$: the old memory 2.0 is mostly kept and only partly overwritten ($c=2.54$). Over 30 steps a gate at 0.95 still passes 21% of the gradient and one at 0.999 passes 97%, versus about $0.5^{30}\approx10^{-9}$ for a plain RNN whose per-step factor is 0.5. The purple dots in the RNN lab are exactly this path. The <b>GRU</b> is a lighter cousin with two gates.</p>`},
    {h:'Why Transformers took over, and what survives', html:R`
      <p>RNNs and LSTMs powered the first generation of neural translation and speech systems, and character-level RNN language models are a classic first project. Their weaknesses: (1) <b>sequential</b>: step $t$ needs step $t-1$, so training cannot be parallelised across the sequence on GPUs; (2) all past information is squeezed into one fixed-size state, an information bottleneck; (3) long-range dependence is still hard. The <b>Transformer</b> (next topic) lets every position look directly at every other through attention and processes all positions at once, which suits GPUs and scales to huge data. Recurrence is not dead, though: newer designs such as state-space models (Mamba) and linear recurrent networks (RWKV) revive it in a parallel-trainable form, aiming at very long contexts.</p>
      <p><b>For your purposes:</b> know the vocabulary (kernel, stride, padding, channel, pooling, hidden state, gate), know that weight sharing is the central idea, and remember that the additive highway ($\mathbf{c}_t=\mathbf{f}\odot\mathbf{c}_{t-1}+\dots$, $\mathbf{x}\leftarrow\mathbf{x}+F(\mathbf{x})$) is what lets gradients cross many layers.</p>`},
    {h:'Going deeper: three small convolutions beat one big one', html:R`
      <p>Receptive field after one $7\times7$ convolution is $7\times7$. Stacking three $3\times3$ convolutions also reaches $7\times7$ ($2\cdot3+1=7$). Compare the weights per input-output channel pair: $7\cdot7=49$ for the big kernel, $3\cdot(3\cdot3)=27$ for the stack: 45% fewer parameters, <b>and</b> three non-linearities instead of one, so the stack can represent more complex functions. This observation (VGG, 2014) is why modern CNNs use almost exclusively small $3\times3$ kernels. The same economy applies to <b>$1\times1$ convolutions</b>: with a kernel of one pixel, the operation is just a dense layer applied independently at every pixel, used to mix channels cheaply.</p>`}
   ],
   terms:[
    ['Convolution / kernel (filter)','Slide a small weight grid over the input; at each position sum pixel × weight. Same weights everywhere.'],
    ['Stride / padding','How far the kernel jumps / zeros added around the border; output width $\\lfloor (n+2p-k)/s\\rfloor+1$.'],
    ['Channel / feature map','One output grid produced by one kernel; layers have many channels.'],
    ['Pooling','Downsample by keeping the max (or mean) of each small window.'],
    ['Receptive field','The patch of the input that can influence one value deep in the network.'],
    ['RNN / hidden state','Network that reuses the same weights at each step and carries a state $\\mathbf{h}$ as memory.'],
    ['BPTT','Backprop through the unrolled sequence; the gradient multiplies by the recurrent matrix at every step.'],
    ['LSTM / gate / cell state','RNN with sigmoid gates and an additive memory $\\mathbf{c}$ that lets gradients flow far.'],
    ['Residual connection','$\\mathbf{x}\\leftarrow\\mathbf{x}+F(\\mathbf{x})$; a slope-1 path through depth.']],
   takeaways:[
    'CNNs exploit locality and translation invariance with weight-shared kernels: a $3\\times3$ conv from 3 to 16 channels has 448 parameters, the dense equivalent 50 million.',
    'Output size = $\\lfloor(n+2p-k)/s\\rfloor+1$; stacked convs grow the receptive field and learn edges → textures → parts → objects.',
    'RNNs reuse one set of weights over time with a hidden state; backprop through time multiplies by the same factor every step, so gradients vanish or explode.',
    'LSTM gates and the additive cell state ($\\partial\\mathbf{c}_t/\\partial\\mathbf{c}_{t-1}=\\mathbf{f}$) create a gradient highway, the same idea as residual connections. Transformers replaced recurrence mainly because attention parallelises over the sequence.'],
   links:[['CNN Explainer (interactive)','https://poloclub.github.io/cnn-explainer/'],['Stanford CS231n — Convolutional Networks','https://cs231n.github.io/convolutional-networks/'],['Chris Olah — Understanding LSTM Networks','https://colah.github.io/posts/2015-08-Understanding-LSTMs/'],['Karpathy — The Unreasonable Effectiveness of RNNs','https://karpathy.github.io/2015/05/21/rnn-effectiveness/'],['He et al. — Deep Residual Learning (ResNet)','https://arxiv.org/abs/1512.03385']],
   check:[
    [R`A $28\times28$ image goes through a $5\times5$ convolution with stride 1. What is the output size with padding 0 and with padding 2? And with a $3\times3$ kernel, padding 1, stride 2?`, R`<p>Formula $\lfloor(n+2p-k)/s\rfloor+1$. Padding 0: $(28-5)/1+1=24$. Padding 2: $(28+4-5)/1+1=28$ (the image keeps its size: "same" padding). $3\times3$, $p=1$, $s=2$: $\lfloor(28+2-3)/2\rfloor+1=\lfloor13.5\rfloor+1=14$.</p>`],
    [R`How many parameters does a $3\times3$ convolution layer with 3 input channels and 64 output channels have? Does the count depend on image size?`, R`<p>Each of the 64 filters has $3\cdot3\cdot3=27$ weights plus one bias: $64\cdot(27+1)=1{,}792$. It does <b>not</b> depend on the image size, because the same kernels slide over any image; that is the benefit of weight sharing.</p>`],
    [R`A vanilla RNN's gradient is multiplied by about 0.8 per step. How much of it survives over 30 steps? What if it is 1.2 per step?`, R`<p>$0.8^{30}\approx1.2\times10^{-3}$ (about a thousandth: vanishing) and $1.2^{30}\approx237$ (exploding). Remedies: gated cells like LSTM for the vanishing case, gradient clipping for the exploding case.</p>`],
    [R`An LSTM's forget gate is 0.9 at every step. How much of the gradient on $\mathbf{c}$ survives over 20 steps? Why is it better than the RNN case?`, R`<p>$\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}=\mathbf{f}=0.9$, so after 20 steps $0.9^{20}\approx0.12$ survives, and the network can <i>learn</i> to push $\mathbf{f}$ towards 1 when it needs a longer memory. In the vanilla RNN the per-step factor includes the recurrent weight matrix and tanh's slope, which the network cannot adjust independently of how it uses the state.</p>`],
    [R`Name one reason to prefer a CNN for a photo and one reason RNNs were replaced by Transformers for language.`, R`<p>Photos have local structure and the same patterns appear anywhere, which convolutions with shared weights exploit using far fewer parameters. RNNs process tokens one after another, so training cannot be parallelised across a sequence and a single fixed-size state limits memory; Transformers use attention to connect any two positions directly and compute all positions in parallel.</p>`]]},

  /* ------------------------------------------------------------------ 6 */
  {id:'pytorch', title:'PyTorch training loops, GPUs, mixed precision',
   hook:'Everything you built by hand, now in the tool everyone uses: tensors, nn.Module, optimizers, the five-line loop, GPUs, 16-bit arithmetic and gradient accumulation, plus a back-of-envelope calculator for "will this fit in memory?".',
   blocks:[
    {h:'From micrograd to PyTorch: the same ideas, industrial strength', html:R`
      <table><tr><th>you built</th><th>PyTorch</th><th>what it adds</th></tr>
      <tr><td><code>Value</code> (one number)</td><td><code>torch.Tensor</code> (an n-dimensional array)</td><td>fast array maths on CPU/GPU, autograd on whole arrays</td></tr>
      <tr><td><code>Neuron / Layer / MLP</code> classes</td><td><code>nn.Module</code>, <code>nn.Linear</code>, <code>nn.Sequential</code></td><td>ready-made layers, parameter registration, save/load</td></tr>
      <tr><td><code>net.parameters()</code></td><td><code>model.parameters()</code></td><td>same idea: every learnable tensor</td></tr>
      <tr><td><code>p.grad = 0</code></td><td><code>optimizer.zero_grad()</code></td><td>clears <code>.grad</code> on every parameter</td></tr>
      <tr><td><code>loss.backward()</code></td><td><code>loss.backward()</code></td><td>identical</td></tr>
      <tr><td><code>p.data -= lr * p.grad</code></td><td><code>optimizer.step()</code></td><td>SGD, Adam, AdamW, schedules</td></tr>
      <tr><td>looping over 4 examples</td><td><code>DataLoader</code></td><td>batching, shuffling, parallel loading</td></tr></table>
      <p>A <b>tensor</b> is an array with three properties you should check habitually: its <b>shape</b> (e.g. <code>(64, 2)</code> = 64 examples, 2 features), its <b>dtype</b> (number format, e.g. <code>float32</code>) and its <b>device</b> (<code>cpu</code>, <code>cuda</code> for NVIDIA GPUs, <code>mps</code> for Apple silicon). Operations need all their tensors on the same device with compatible shapes and dtypes; most PyTorch errors you will ever see are one of those three mismatching.</p>`},
    {h:'The canonical training loop', html:R`
      <p>This is the skeleton of every deep-learning script, from a toy to a frontier model. The task: 2-D points labelled by whether their two coordinates have the same sign (the XOR-like quadrant pattern). Read the loop body as the four steps from section 2: forward, zero the gradients, backward, update, plus a clipping line from section 4.</p>
      ~~~python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(0)
X = torch.randn(1024, 2)
y = ((X[:, 0] * X[:, 1]) > 0).long()                       # 1 if x1 and x2 share a sign
train_ds, val_ds = TensorDataset(X[:768], y[:768]), TensorDataset(X[768:], y[768:])
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=256)

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
print(sum(p.numel() for p in model.parameters()), 'parameters')

for epoch in range(1, 21):                                  # one epoch = one pass over the training set
    model.train()                                           # dropout / BatchNorm in training mode
    for xb, yb in train_dl:                                 # one mini-batch per iteration
        loss = F.cross_entropy(model(xb), yb)               # forward pass and loss
        opt.zero_grad(set_to_none=True)                     # clear the previous gradients
        loss.backward()                                     # backpropagation fills p.grad
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()                                          # AdamW update
    model.eval()                                            # dropout off, BatchNorm uses running stats
    with torch.no_grad():                                   # no graph needed for evaluation
        val_loss = sum(F.cross_entropy(model(xb), yb, reduction='sum').item() for xb, yb in val_dl) / len(val_ds)
        val_acc = sum((model(xb).argmax(1) == yb).sum().item() for xb, yb in val_dl) / len(val_ds)
    if epoch in (1, 5, 10, 20):
        print(f'epoch {epoch:2d}  val loss {val_loss:.4f}  val acc {val_acc:.3f}')
~~~
      ~~~out
354 parameters
epoch  1  val loss 0.6874  val acc 0.508
epoch  5  val loss 0.4338  val acc 0.914
epoch 10  val loss 0.1690  val acc 0.973
epoch 20  val loss 0.0859  val acc 0.988
~~~
      <p>The model has 354 parameters ($2\cdot16+16+16\cdot16+16+16\cdot2+2$) and learns the pattern: validation loss falls from 0.69 (chance, $\ln2$) to 0.09 and accuracy climbs from 51% (a coin flip) to 99%. Things worth knowing about each line:</p>
      <ul><li><b><code>opt.zero_grad()</code></b> is needed because <code>.backward()</code> adds into <code>.grad</code> (section 2). <code>set_to_none=True</code> frees the tensors instead of filling zeros, slightly faster. Put it anywhere between two <code>step()</code> calls and before <code>backward()</code>.</li>
      <li><b><code>model.train()</code> / <code>model.eval()</code></b> flip layers whose behaviour differs (dropout, BatchNorm). They do <i>not</i> turn gradients on or off. <b><code>torch.no_grad()</code></b> does that: it skips building the graph, saving memory and time during evaluation. A correct evaluation loop uses both.</li>
      <li><b>Validation data</b> are never used for updates; they tell you whether the model generalises (section 7).</li>
      <li>Convert a loss to a Python number with <b><code>loss.item()</code></b> before logging or accumulating; keeping the tensor keeps its whole graph alive and leaks memory.</li></ul>`},
    {h:'GPUs: why they matter and how to keep them busy', html:R`
      <p>A neural network is mostly <b>matrix multiplications</b>, and every output of a matrix product can be computed independently. A CPU has a few dozen powerful cores; a GPU has thousands of simpler ones that perform huge numbers of multiply-adds at once, with very fast memory (HBM) attached. A data-centre GPU such as the NVIDIA A100 peaks at roughly 312 trillion 16-bit operations per second, hundreds of times a laptop CPU. That is the practical reason deep learning took off around 2012 (AlexNet trained on two GPUs) and why LLMs are trained on thousands of them.</p>
      ~~~python
import torch
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
model = model.to(device)                      # move all parameters to the GPU once
for xb, yb in train_dl:
    xb, yb = xb.to(device), yb.to(device)     # move each batch too; everything must live on one device
    ...                                       # the rest of the loop is unchanged
~~~
      <p>Practical rules: (1) <b>keep tensors on the GPU</b>; copying between CPU and GPU is slow. (2) Calls like <code>.item()</code> or <code>print(tensor)</code> force the CPU to wait for the GPU ("synchronise"); do them every N steps, not every step. (3) Use a big enough batch to occupy the GPU, and <code>DataLoader(num_workers=…, pin_memory=True)</code> so data preparation does not starve it. (4) For several GPUs, <b>data parallelism</b> (DDP) gives each GPU a copy of the model and a slice of the batch, averaging gradients; when the model does not fit on one GPU, sharding methods (FSDP, ZeRO) split weights, gradients and optimiser states across GPUs.</p>
      <p><b>Will it fit?</b> Memory is usually the binding constraint. Training must hold the weights, one gradient per weight, the optimiser's state, and the saved activations. Choose a model size and compare recipes:</p>`},
    {lab:'mem'},
    {h:'Mixed precision: fewer bits, same learning', html:R`
      <p>Computers store real numbers in a few formats. A float has a <b>sign</b>, an <b>exponent</b> (how big: the range) and a <b>mantissa</b> (the significant digits: the precision):</p>
      <table><tr><th>format</th><th>bits (sign / exponent / mantissa)</th><th>largest</th><th>smallest normal</th><th>precision ($\epsilon$)</th></tr>
      <tr><td>float32 (fp32)</td><td>1 / 8 / 23</td><td>3.4e38</td><td>1.2e-38</td><td>1.2e-7</td></tr>
      <tr><td>float16 (fp16)</td><td>1 / 5 / 10</td><td>65,504</td><td>6.1e-5</td><td>9.8e-4</td></tr>
      <tr><td>bfloat16 (bf16)</td><td>1 / 8 / 7</td><td>3.4e38</td><td>1.2e-38</td><td>7.8e-3</td></tr></table>
      <p>16-bit numbers use half the memory and run several times (up to over ten times) faster on GPU tensor cores, but they cut either range (fp16) or precision (bf16). <b>Mixed precision</b> uses the right format for each job: matrix multiplications in 16-bit, numerically delicate operations (softmax, loss, normalisation, sums) in fp32, and a <b>master copy of the weights in fp32</b> so tiny updates are not lost. See the damage for yourself:</p>
      ~~~python
import torch
for dt in (torch.float32, torch.float16, torch.bfloat16):
    fi = torch.finfo(dt)
    print(f'{str(dt):15s} max {fi.max:.3e}  smallest normal {fi.tiny:.3e}  eps {fi.eps:.2e}')

t = torch.tensor([1 / 3, 65504.0, 70000.0, 1e-8])
show = lambda x: ' '.join(f'{v:.5g}' for v in x.tolist())
print('fp32', show(t))
print('fp16', show(t.half()))
print('bf16', show(t.bfloat16()))

g = torch.tensor(1e-8)                          # a tiny gradient
print('fp16 gradient:', g.half().item(), ' scaled by 1024 first:', f'{(g * 1024).half().item():.3g}')
print('weight 1.0 + update 0.001 -> fp32:', round((torch.tensor(1.0) + 0.001).item(), 4),
      ' bf16:', (torch.tensor(1.0).bfloat16() + 0.001).item())
~~~
      ~~~out
torch.float32   max 3.403e+38  smallest normal 1.175e-38  eps 1.19e-07
torch.float16   max 6.550e+04  smallest normal 6.104e-05  eps 9.77e-04
torch.bfloat16  max 3.390e+38  smallest normal 1.175e-38  eps 7.81e-03
fp32 0.33333 65504 70000 1e-08
fp16 0.33325 65504 inf 0
bf16 0.33398 65536 70144 1.0012e-08
fp16 gradient: 0.0  scaled by 1024 first: 1.03e-05
weight 1.0 + update 0.001 -> fp32: 1.001  bf16: 1.0
~~~
      <p>Read it: fp16 turns 70,000 into <b>infinity</b> (overflow) and the tiny gradient $10^{-8}$ into <b>0</b> (underflow). bf16 keeps fp32's range (it survives both) but only about 3 significant digits: $1/3$ becomes 0.33398, and the weight update of 0.001 on a weight of 1.0 <b>vanishes</b> in bf16 because it is smaller than the format's resolution (0.0078 near 1.0). Hence the recipe: 16-bit for the heavy matrix maths, fp32 master weights and optimiser state for the updates (the "4 bytes" master-weight term in the 16-bytes-per-parameter budget of section 4).</p>
      <p><b>fp16 needs loss scaling.</b> Multiplying the loss by a large factor (e.g. 1024) before <code>backward()</code> shifts every gradient up into fp16's representable range (the last gradient above survives as $1.03\times10^{-5}$); the gradients are divided back before the update. PyTorch's <code>GradScaler</code> automates this and adjusts the factor dynamically. <b>bf16 does not need it</b>, which is why bf16 is the default on modern GPUs (A100 and newer) and TPUs.</p>
      ~~~python
# bf16 (recommended on A100/H100 and newer): autocast alone is enough
for xb, yb in train_dl:
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):      # matmuls run in bf16
        loss = F.cross_entropy(model(xb.to('cuda')), yb.to('cuda'))     # loss/softmax stay fp32
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

# fp16 (older GPUs): add a GradScaler
scaler = torch.amp.GradScaler()
for xb, yb in train_dl:
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        loss = F.cross_entropy(model(xb.to('cuda')), yb.to('cuda'))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()          # backward on the scaled loss
    scaler.unscale_(opt)                   # restore true gradient size before clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)                       # skips the update if gradients overflowed
    scaler.update()                        # adapt the scale factor
~~~
      <div class="callout"><b>In LLMs:</b> virtually all modern LLM training uses bf16 for forward/backward with fp32 optimiser state, and inference commonly drops further to 8-bit or 4-bit integers (quantisation). The memory calculator above shows why: bf16 inference needs 2 bytes per parameter, 4-bit only 0.5.</div>`},
    {h:'Gradient accumulation: a big batch on a small GPU', html:R`
      <p>If the batch you want does not fit in memory, split it into $k$ <b>micro-batches</b>, run forward and backward on each, and update once. Here the <code>+=</code> behaviour from section 2 becomes a feature: the gradients of the micro-batches sum in <code>.grad</code>. Divide each micro-batch loss by $k$ so the sum equals the <i>average</i> over the full batch:</p>
      ~~~python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(1)
m = nn.Linear(4, 1)
Xb, yb = torch.randn(32, 4), torch.randn(32, 1)

F.mse_loss(m(Xb), yb).backward()                          # one batch of 32
big = m.weight.grad.clone()
m.zero_grad()

for i in range(4):                                         # four micro-batches of 8
    xs, ys = Xb[i * 8:(i + 1) * 8], yb[i * 8:(i + 1) * 8]
    (F.mse_loss(m(xs), ys) / 4).backward()                 # /4: average, not sum
print('accumulated gradient equals the big-batch gradient:', torch.allclose(big, m.weight.grad, atol=1e-6))
~~~
      ~~~out
accumulated gradient equals the big-batch gradient: True
~~~
      <p>In a real loop: <code>loss = loss_fn(...) / accum_steps; loss.backward()</code> on every micro-batch, then <code>opt.step(); opt.zero_grad()</code> only every <code>accum_steps</code> micro-batches. Zero <b>after each update</b>, not after each micro-batch. The effective batch size is micro-batch $\times$ accumulation steps $\times$ number of GPUs.</p>`},
    {h:'Habits of a clean training script', html:R`
      <ul><li><b>Seed everything</b> (<code>torch.manual_seed</code>) while debugging, so runs are comparable. GPU runs are not bit-for-bit reproducible by default, because some kernels add numbers in a nondeterministic order.</li>
      <li><b>Log</b> training loss (as <code>loss.item()</code>), validation loss, learning rate, and the <b>gradient norm</b> (<code>clip_grad_norm_</code> returns it) every few steps. A sudden jump in gradient norm usually precedes a loss spike.</li>
      <li><b>Checkpoint</b>: <code>torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step}, 'ckpt.pt')</code>. Save the optimiser too, otherwise resuming restarts Adam's $m,v$ from zero.</li>
      <li><b><code>model = torch.compile(model)</code></b> (PyTorch 2) fuses operations into fewer GPU kernels, often a 1.3-2× speed-up for free, at the cost of a slow first step.</li>
      <li>Check shapes with a <b>single batch before the long run</b>, and print the parameter count so you notice an accidentally huge layer.</li></ul>`},
    {h:'Going deeper: an LLM training memory budget', html:R`
      <p>Put numbers on it. A 7-billion-parameter model trained with mixed-precision AdamW needs $7\times10^9\cdot(2+2+4+4+4)=112$ GB for weights, gradients, master weights and the two Adam states (the "16 bytes per parameter" of section 4). An 80 GB GPU cannot hold that even before the first activation, so the state is <b>sharded</b> across GPUs (ZeRO/FSDP): with 8 GPUs each holds one eighth, $112/8=14$ GB, leaving room for activations. Activations scale with batch size $\times$ sequence length $\times$ layers and are often the larger part for long sequences; <b>activation checkpointing</b> trades about 30% extra compute for storing only a few per-layer values and recomputing the rest. For fine-tuning on a single GPU, <b>LoRA</b> freezes the 7B weights (so they need no gradients or optimiser state, only the 2-byte weights: 14 GB) and trains tiny low-rank matrices, cutting the 112 GB state to roughly 14 GB plus a small extra.</p>`}
   ],
   terms:[
    ['Tensor','An n-dimensional array with a shape, dtype and device, plus autograd tracking.'],
    ['nn.Module','PyTorch\'s building block: holds parameters and a forward() method; layers compose into models.'],
    ['Optimizer','Object that applies the update rule (opt.step()) and clears gradients (opt.zero_grad()).'],
    ['train() / eval() / no_grad()','Switch layer behaviour for training vs evaluation / disable graph building.'],
    ['Mixed precision','16-bit maths for heavy operations with fp32 master weights and sensitive operations.'],
    ['bf16 vs fp16','bf16: fp32\'s range, low precision, no loss scaling. fp16: more precision, small range, needs loss scaling.'],
    ['Gradient accumulation','Sum gradients of several micro-batches before one update to simulate a bigger batch.'],
    ['Activation checkpointing','Recompute some forward values during backward to save memory.']],
   takeaways:[
    'The PyTorch loop is micrograd\'s loop: forward, zero_grad, backward, (clip), step. Use model.train()/eval() and torch.no_grad() correctly.',
    'Everything must be on the same device with matching dtype and shape; copy data to the GPU once and avoid per-step syncs.',
    'Training memory ≈ 16 bytes/parameter for AdamW (mixed or fp32) plus activations; shard, checkpoint or use LoRA when it does not fit.',
    'Use bf16 autocast on modern GPUs (no loss scaling); fp16 needs GradScaler. Keep fp32 master weights because bf16 loses small updates.',
    'Gradient accumulation = divide each micro-batch loss by k, backward k times, then step and zero.'],
   links:[['PyTorch — Quickstart tutorial','https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html'],['PyTorch — Automatic Mixed Precision','https://pytorch.org/docs/stable/amp.html'],['Micikevicius et al. — Mixed Precision Training','https://arxiv.org/abs/1710.03740'],['Rajbhandari et al. — ZeRO: memory optimizations','https://arxiv.org/abs/1910.02054'],['Horace He — Making Deep Learning Go Brrrr From First Principles','https://horace.io/brrr_intro.html']],
   check:[
    [R`List the steps of one PyTorch training iteration in order, and say what goes wrong if <code>zero_grad()</code> is omitted.`, R`<p>Forward pass → loss → <code>zero_grad()</code> (any time before backward) → <code>loss.backward()</code> → optional gradient clipping → <code>optimizer.step()</code>. Without <code>zero_grad()</code> the gradient is added to the previous steps' gradients (accumulation), so each update uses the sum of all gradients so far: an ever-growing, wrong step that makes training erratic or diverge.</p>`],
    [R`How much memory do the weights, gradients and AdamW state of a 13-billion-parameter model need with mixed precision? Does it fit on an 80 GB GPU?`, R`<p>$13\times10^9\cdot16\text{ bytes}=208\text{ GB}$. It does not fit on one 80 GB GPU (activations not even included); you need sharding across at least 3 GPUs (more in practice), or a smaller recipe/LoRA.</p>`],
    [R`Which number format would you use to hold a value of 70,000, and why does fp16 fail?`, R`<p>bf16 (or fp32): bf16 shares fp32's 8-bit exponent and a max of about $3.4\times10^{38}$ (70,000 is stored as 70,144 with its coarse precision). fp16's largest finite value is 65,504, so 70,000 overflows to infinity.</p>`],
    [R`What is the difference between <code>model.eval()</code> and <code>torch.no_grad()</code>?`, R`<p><code>model.eval()</code> changes how layers behave (dropout off, BatchNorm uses running statistics); it does not affect gradient tracking. <code>torch.no_grad()</code> stops autograd from recording operations (saving memory/time); it does not change layer behaviour. For evaluation use both.</p>`],
    [R`Micro-batch 8, 16 accumulation steps, 4 GPUs. What is the effective batch size, and what must you do to the loss of each micro-batch?`, R`<p>$8\times16\times4=512$ examples per optimiser step. Divide each micro-batch loss by the number of accumulation steps (16) so that the summed gradients equal the average over the whole batch (the GPUs' gradients are averaged by DDP). Call <code>opt.step()</code> and <code>zero_grad()</code> once per 16 micro-batches.</p>`]]},

  /* ------------------------------------------------------------------ 7 */
  {id:'debug', title:'Debugging training',
   hook:'Neural-network bugs are silent: the code runs, the loss moves, and the model is quietly wrong. A handful of checks, run in the right order, catches nearly all of them. Learn to read a loss curve like a doctor reads a chart.',
   blocks:[
    {h:'Why training bugs are different', html:R`
      <p>A normal program crashes or returns something obviously wrong. A neural network almost always <b>runs</b>: a misaligned label, a missing <code>eval()</code>, a mis-scaled input still produce a number that goes down a little. The failure shows up weeks later as a model that is "a bit worse than expected". The remedy is a routine of cheap checks that make bugs loud <i>early</i>, on a tiny problem, before you spend GPU hours. The order below is a condensed version of the recipe popularised by Andrej Karpathy:</p>
      <ol><li><b>Look at the data.</b> Print a few raw examples with their labels, check class balance, look for duplicates and junk. Most "model" problems are data problems.</li>
      <li><b>Build the full pipeline small</b>: tiny model, tiny dataset, fixed seed, with training and evaluation both working end to end.</li>
      <li><b>Check the loss at initialisation</b> against what theory predicts.</li>
      <li><b>Overfit a single batch</b> to nearly zero loss.</li>
      <li>Train on the full data; <b>then</b> add capacity, regularisation and tuning, changing <b>one thing at a time</b>.</li></ol>`},
    {h:'Check 1: the loss at step zero', html:R`
      <p>A classifier over $C$ classes that has not learned anything should give every class about the same probability $1/C$, so its loss is $-\ln(1/C)=\ln C$. For 27 characters that is $\ln27=3.296$; for a 50,000-token vocabulary $\ln50000=10.82$. If your first loss is far above that (say 27 for 27 classes), the final layer's outputs are too large: the model starts out confidently <i>wrong</i>, and the first hundred steps are wasted undoing it. (Cure: initialise the last layer's weights small, e.g. multiply by 0.01.) If it is far <i>below</i> $\ln C$, something leaks the answer.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)

def cross_entropy(logits, target):                       # mean of -log p(correct class)
    z = logits - logits.max(1, keepdims=True)
    return -(z[np.arange(len(target)), target] - np.log(np.exp(z).sum(1))).mean()

target = rng.integers(0, 27, 1000)
print('uniform guess ln(27) =', round(np.log(27), 4))
for scale in (0.01, 1, 3, 10):                           # spread of the random output logits
    print(f'logit spread {scale:>5}: initial loss {cross_entropy(rng.normal(0, scale, (1000, 27)), target):.3f}')
~~~
      ~~~out
uniform guess ln(27) = 3.2958
logit spread  0.01: initial loss 3.296
logit spread     1: initial loss 3.845
logit spread     3: initial loss 6.834
logit spread    10: initial loss 20.480
~~~
      <p>With tiny logits the loss is exactly the theoretical 3.296. With a spread of 10, the same untrained model reports a loss of 20.5: the number itself is a bug detector.</p>`},
    {h:'Check 2: overfit one batch', html:R`
      <p>Take <b>one small batch</b> (8–32 examples), train on it repeatedly, and demand that the loss falls to almost zero. A network with enough capacity can memorise a handful of points, so this checks that the entire plumbing works: inputs reach the model, the loss measures the right thing, gradients flow to every parameter, and the optimiser updates them. If it <i>cannot</i> overfit one batch, nothing else matters yet: there is a bug (or a learning rate far off). The labels here are partly random, so only memorisation can drive the loss to 0, which is exactly what we want to see.</p>
      ~~~python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(32, 2)
y = (X[:, 0] + torch.randn(32) > 0).long()               # labels are noisy on purpose
net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for it in range(301):
    loss = F.cross_entropy(net(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
    if it in (0, 25, 100, 300):
        print(it, round(loss.item(), 4))
~~~
      ~~~out
0 0.687
25 0.4056
100 0.1088
300 0.0021
~~~
      <p>Starting at $\ln2=0.69$ (chance for two classes) the loss reaches 0.002: the plumbing works. Note what the test does <i>not</i> tell you: that the model generalises, or that the data are right. It only rules out the "nothing is connected" class of bugs, which are the most common. In the lab, the last scenario runs this test; the others reproduce the failure patterns below with real training runs.</p>`},
    {h:'Reading loss curves: symptoms and likely causes', html:R`
      <p>Plot training loss and validation loss against steps, and compare with the shapes you now know. The most common patterns:</p>
      <table><tr><th>what you see</th><th>likely causes</th><th>what to try</th></tr>
      <tr><td>Loss stays at $\ln C$ (never moves)</td><td>learning rate far too low; parameters not given to the optimiser or <code>requires_grad=False</code>; <code>backward()</code> or <code>step()</code> missing; inputs and labels misaligned; dead units</td><td>overfit-one-batch test; print which parameters have a non-zero <code>.grad</code>; check data pairing</td></tr>
      <tr><td>Loss goes up or bounces wildly</td><td>learning rate too high; no warm-up; missing normalisation; exploding gradients</td><td>divide lr by 3–10, add warm-up and gradient clipping</td></tr>
      <tr><td>Loss becomes <b>NaN</b> or inf</td><td>learning rate too high; $\log(0)$ or division by zero; fp16 overflow; bad values in the data</td><td>use the library's cross-entropy on raw logits; check inputs for NaN; use bf16; lower lr</td></tr>
      <tr><td>Sudden spikes, then recovery</td><td>an outlier batch; peak lr too high; fp16 issues</td><td>gradient clipping, lower peak lr, inspect the batch that preceded the spike</td></tr>
      <tr><td>Train falls, validation rises</td><td>overfitting</td><td>more data, weight decay, dropout, smaller model, early stopping</td></tr>
      <tr><td>Both high and flat</td><td>underfitting: model too small, training too short, lr too low, poor features</td><td>bigger model, longer run, better lr</td></tr>
      <tr><td>Validation <i>better</i> than training</td><td>dropout/augmentation active only in training; or leakage between the sets</td><td>compare in <code>eval()</code> mode; check splits for duplicates</td></tr>
      <tr><td>Loss decent but results poor</td><td>evaluation bug (wrong metric, <code>model.train()</code> left on, label shift)</td><td>evaluate on a few examples by eye</td></tr></table>
      <p>Know your <b>baselines</b>, too. A model that ignores its input and always predicts the class frequencies has loss equal to the labels' entropy: 0.693 for balanced binary data, but only $-(0.9\ln0.9+0.1\ln0.1)=0.325$ if 90% of examples are one class. A "decent-looking" loss of 0.33 on that data means <i>nothing learned</i>. Try each pattern yourself:</p>`},
    {lab:'curves'},
    {h:'Classic silent bugs, with proof', html:R`
      <p><b>Shape bugs.</b> Subtracting a vector of shape <code>(N,)</code> from a column of shape <code>(N,1)</code> does not fail: broadcasting quietly builds an $N\times N$ table, and the "mean squared error" averages $N^2$ wrong comparisons. Always print shapes of predictions and targets side by side.</p>
      <p><b>Double softmax.</b> <code>F.cross_entropy</code> expects raw <i>logits</i> and applies softmax itself. Feeding it probabilities still runs, but the loss is distorted and gradients are weak:</p>
      ~~~python
import numpy as np, torch, torch.nn.functional as F

pred, target = np.zeros(5), np.zeros((5, 1))
print('(N,) - (N,1) ->', (pred - target).shape, ' vs the intended', (pred.reshape(5, 1) - target).shape)

z = torch.tensor([[2.0, 1.0, 0.1]])
t = torch.tensor([0])
print('cross_entropy(logits)         :', round(F.cross_entropy(z, t).item(), 4))
print('cross_entropy(softmax(logits)):', round(F.cross_entropy(F.softmax(z, 1), t).item(), 4))
perfect = torch.tensor([[1.0, 0.0, 0.0]])                  # even a perfect probability vector...
print('loss of a perfect softmax output :', round(F.cross_entropy(perfect, t).item(), 4), '(it can never reach 0)')
~~~
      ~~~out
(N,) - (N,1) -> (5, 5)  vs the intended (5, 1)
cross_entropy(logits)         : 0.417
cross_entropy(softmax(logits)): 0.8021
loss of a perfect softmax output : 0.5514 (it can never reach 0)
~~~
      <p>The double-softmax loss is 0.80 instead of 0.42, and it is <b>bounded below by 0.55</b>, so training plateaus at a loss that looks "okay" while the model is capped. More silent bugs to hunt: forgetting <code>model.eval()</code> before validation (dropout still on); normalising data using statistics of the <i>whole</i> dataset including the validation part (leakage); <b>not shuffling</b> (each epoch ends with the same class sequence, causing sawtooth loss); labels shifted by one position; learning-rate scheduler stepped at the wrong frequency; and in-place tensor edits or <code>.data</code> tricks that break autograd silently.</p>`},
    {h:'What to log and look at', html:R`
      <ul><li><b>Training and validation loss</b> every few hundred steps, on the <i>same fixed</i> validation set so curves are comparable.</li>
      <li><b>Gradient norm</b>: spikes foretell loss spikes; steadily vanishing norms mean the lr or init is off.</li>
      <li><b>Update-to-weight ratio</b>: per parameter tensor, $\frac{\text{lr}\cdot\lVert\text{update}\rVert}{\lVert w\rVert}$. A rule of thumb is around $10^{-3}$: much smaller means the layer barely moves, much larger means it is thrashing. Worked: typical weight magnitude $0.02$ and an Adam step of about the learning rate $3\times10^{-4}$ gives $3\times10^{-4}/0.02=1.5\times10^{-2}$ per element per step, on the high side, a hint to try a smaller lr or longer warm-up.</li>
      <li><b>Activation statistics</b> per layer (mean, standard deviation, fraction of exactly-zero ReLU outputs): they reveal saturation and dead units (section 3).</li>
      <li><b>Samples by eye</b>: for generative models, read actual outputs at checkpoints. Loss alone can hide that every generated name starts with "zzz".</li></ul>
      <p>Finally, <b>reproduce a known result first</b>: if a published recipe's loss curve does not match yours on its own dataset, you have a bug, not a modelling problem.</p>`},
    {h:'Going deeper: where NaNs come from', html:R`
      <p>Floating-point numbers overflow: $e^{1000}$ is larger than any 32-bit float, so it becomes infinity, and infinity divided by infinity is NaN, which then infects every number it touches. The textbook softmax $e^{z_i}/\sum_je^{z_j}$ does exactly this on large logits. The fix is the <b>max-subtraction trick</b>: since softmax is unchanged when the same constant is subtracted from every logit, subtract the maximum first so the largest exponent is $e^0=1$. Library functions (<code>F.cross_entropy</code>, <code>F.log_softmax</code>) do this internally (via "log-sum-exp"), which is also why you should never write <code>log(softmax(x))</code> yourself.</p>
      ~~~python
import numpy as np
z = np.array([1000.0, 1000.5])
with np.errstate(over='ignore', invalid='ignore'):
    naive = np.exp(z) / np.exp(z).sum()                   # exp(1000) = inf -> inf / inf = nan
stable = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print('naive :', naive)
print('stable:', stable.round(4))
~~~
      ~~~out
naive : [nan nan]
stable: [0.3775 0.6225]
~~~
      <p>The stable version gives $(0.3775,\,0.6225)$, exactly what the textbook formula would give with infinite range: the ratio $e^{0.5}/(1+e^{0.5})=0.6225$. When a run goes NaN, find the first step it happens, dump that batch, and check in order: inputs contain NaN/inf? learning rate too high? an operation like <code>log</code>, <code>sqrt</code> or division receiving 0? fp16 overflow? PyTorch's <code>torch.autograd.set_detect_anomaly(True)</code> points at the operation responsible (slowly: use it only while hunting).</p>`}
   ],
   terms:[
    ['Initial loss check','At random init a $C$-class classifier should have loss ≈ $\\ln C$.'],
    ['Overfit one batch','Train on 8–32 examples until loss ≈ 0; proves the training plumbing works.'],
    ['Underfitting / overfitting','Both losses high / training low but validation high or rising.'],
    ['Baseline loss','Loss of a model ignoring the input (e.g. predicting class frequencies); the number to beat.'],
    ['Loss spike','Sudden jump in training loss; often one outlier batch or too high a learning rate.'],
    ['Gradient norm','Length of the full gradient; monitoring it warns of instability.'],
    ['Silent bug','A bug that does not crash: broadcasting, misaligned labels, double softmax, missing eval().'],
    ['Log-sum-exp / max-subtraction','The numerically stable way to compute softmax and cross-entropy.']],
   takeaways:[
    'Check, in order: data by eye → tiny end-to-end pipeline → loss at init ≈ $\\ln C$ → overfit one batch → full run → one change at a time.',
    'Each loss-curve shape points at a cause: flat = lr too low or disconnected; spiky/NaN = lr too high or numerics; diverging train/val = overfitting; both high = underfitting.',
    'Know the baseline: always-predict-the-prior has loss equal to the label entropy; beating it is the first real signal of learning.',
    'Pass raw logits to the loss; use library cross-entropy (stable log-sum-exp); watch shapes, dataset splits and eval() mode.'],
   links:[['Karpathy — A Recipe for Training Neural Networks','https://karpathy.github.io/2019/04/25/recipe/'],['Google Research — Deep Learning Tuning Playbook','https://github.com/google-research/tuning_playbook'],['Full Stack Deep Learning — Troubleshooting','https://fullstackdeeplearning.com/course/2022/lecture-3-troubleshooting-and-testing/'],['Karpathy — Zero to Hero, makemore part 3 (activations, gradients, BatchNorm)','https://www.youtube.com/watch?v=P6sfmUTpUmc']],
   check:[
    [R`Why do we try to overfit a single batch, and which kinds of bug does passing the test rule out? Which does it not?`, R`<p>A model with enough capacity can memorise 8–32 examples, so driving the loss to ≈ 0 proves that data reach the model, the loss measures something real, gradients reach every parameter and the optimiser applies them (it rules out disconnected plumbing, wrong loss wiring, frozen parameters, a hopelessly wrong learning rate). It does <b>not</b> prove the model generalises, that labels are correct, or that the validation split or metric is right.</p>`],
    [R`A 10-class classifier reports an initial loss of 9.4. What should it be, and what is the likely problem?`, R`<p>Expected $\ln10=2.303$. A value of 9.4 means the output logits start large, so the model is confidently wrong at initialisation. Fix: scale down the last layer's initial weights (and bias zero), or check that you are not feeding unnormalised inputs into a large first layer.</p>`],
    [R`Training loss 0.05 and falling while validation loss climbs from 0.6 to 0.9. Diagnose and give two remedies.`, R`<p>Overfitting: the model memorises the training data and generalises worse. Remedies: more (or augmented) data, weight decay, dropout, a smaller model, early stopping at the validation minimum.</p>`],
    [R`The loss turns NaN at step 480. List three things to check, in a sensible order.`, R`<p>(1) Inspect the batch at that step for NaN/inf or extreme values. (2) Look at the learning rate and gradient norm just before (spike → too high, missing warm-up or clipping). (3) Look for unsafe numerics: <code>log</code> of 0, division by zero, hand-written softmax, or fp16 overflow (switch to bf16, use the library's stable loss on raw logits). <code>set_detect_anomaly(True)</code> can then locate the offending operation.</p>`],
    [R`A binary classifier on data where 90% of labels are 0 reports a steady training loss of 0.33. Is it learning? What loss would a perfect model achieve?`, R`<p>The always-predict-the-prior baseline already scores $-(0.9\ln0.9+0.1\ln0.1)=0.325$, so a loss of 0.33 means essentially <b>nothing has been learned</b> beyond the class frequencies. A perfect model would approach 0 (on noise-free labels); you need the loss clearly below 0.325 (and, better, per-class metrics) to claim learning.</p>`]]},

  /* ------------------------------------------------------------------ 8 */
  {id:'intuition', title:'Intuition: landscapes, approximation, depth, representations',
   hook:'Why should any of this work? One hidden layer can in principle draw any curve, depth makes that economical, and hidden layers learn the very features that engineers used to design by hand. And the loss "landscape" is kinder than it looks.',
   blocks:[
    {h:'Universal approximation: what a single hidden layer can do', html:R`
      <p>The <b>universal approximation theorem</b> (Cybenko 1989 for sigmoid units, Hornik 1991 in general) says: a network with <b>one hidden layer</b> and enough neurons, using almost any non-linear activation, can approximate any continuous function on a bounded region as closely as you like. The intuition is easiest with ReLU. One hidden neuron computes a <b>hinge</b> $\max(0,\,x-k)$: flat until $x=k$, then a straight ramp. Adding hinges with chosen weights bends a straight line at chosen places, producing a <b>piecewise-linear</b> curve, and with enough short segments any smooth curve can be traced (just as a polygon with many sides approximates a circle). Slide the neuron count in the lab:</p>`},
    {lab:'approx'},
    {kind:'example', h:'How fast does the error shrink? Approximating x²', html:R`
      <p>On $[0,1]$, replace $f(x)=x^2$ by a chain of $N$ equal straight segments (width $h=1/N$). On each segment the worst error is at the midpoint $m$: the curve is at $m^2$ while the chord is at $\tfrac12\big((m-\tfrac h2)^2+(m+\tfrac h2)^2\big)=m^2+\tfrac{h^2}{4}$, so the error is $h^2/4=1/(4N^2)$. Doubling the neurons divides the error by 4. The hinge weights are simply the <b>changes of slope</b> between neighbouring segments:</p>
      ~~~python
import numpy as np
f = lambda x: x ** 2
x = np.linspace(0, 1, 10001)
for N in (4, 8, 16, 32):
    knots = np.linspace(0, 1, N + 1)
    slopes = np.diff(f(knots)) / np.diff(knots)                 # slope of each segment
    # network: f(0) + slope_0 * relu(x - 0) + sum over later knots of (slope change) * relu(x - knot)
    out = f(0) + slopes[0] * np.maximum(x, 0)
    for k in range(1, N):
        out += (slopes[k] - slopes[k - 1]) * np.maximum(x - knots[k], 0)
    print(f'N = {N:2d} ReLU neurons: max error {np.abs(out - f(x)).max():.6f}   (1/(4N^2) = {1 / (4 * N * N):.6f})')
~~~
      ~~~out
N =  4 ReLU neurons: max error 0.015625   (1/(4N^2) = 0.015625)
N =  8 ReLU neurons: max error 0.003906   (1/(4N^2) = 0.003906)
N = 16 ReLU neurons: max error 0.000977   (1/(4N^2) = 0.000977)
N = 32 ReLU neurons: max error 0.000244   (1/(4N^2) = 0.000244)
~~~
      <p>With $N=4$ hinge neurons the error is 0.0156, and 32 neurons already give 0.0002. <b>What the theorem does not say</b> is as important as what it does: it promises that <i>some</i> weights exist, not that gradient descent will <i>find</i> them, nor how many neurons are needed (for complicated functions it can be astronomically many), nor that the network will <i>generalise</i> to unseen inputs rather than memorise the training points. It tells you a single hidden layer is not too weak in principle; <b>depth</b> and <b>training</b> decide what is practical.</p>`},
    {h:'Why depth helps: reuse by composition', html:R`
      <p>Real-world functions are <b>compositional</b>: letters form words form sentences; edges form shapes form objects. A deep network can reuse sub-results: a later layer builds on earlier layers' outputs instead of re-deriving everything from the raw input. The cleanest demonstration is the <b>tent map</b>: a pair of ReLU units makes a tent (up to 1 at $x=\tfrac12$, back down to 0 at $x=1$). Feed the output through the same pair again: the curve folds, giving two tents. Each extra layer <b>doubles</b> the number of linear pieces while costing only 2 more neurons: $L$ layers give $2^L$ pieces from $2L$ neurons. A single hidden layer with $2L$ neurons gives at most $2L+1$ pieces:</p>
      ~~~python
import numpy as np

def tent(x):                                    # one layer of 2 ReLU units
    return 2 * np.maximum(x, 0) - 4 * np.maximum(x - 0.5, 0)

x = np.linspace(0, 1, 2 ** 14 + 1)
y = x.copy()
for L in range(1, 9):
    y = tent(y)                                 # feed the output back into the same layer
    sign = np.sign(np.diff(y))
    pieces = 1 + np.count_nonzero(sign[1:] != sign[:-1])
    print(f'{L} layers, {2 * L:2d} ReLU units -> {pieces:3d} linear pieces   (one wide layer of {2 * L} units: at most {2 * L + 1})')
~~~
      ~~~out
1 layers,  2 ReLU units ->   2 linear pieces   (one wide layer of 2 units: at most 3)
2 layers,  4 ReLU units ->   4 linear pieces   (one wide layer of 4 units: at most 5)
3 layers,  6 ReLU units ->   8 linear pieces   (one wide layer of 6 units: at most 7)
4 layers,  8 ReLU units ->  16 linear pieces   (one wide layer of 8 units: at most 9)
5 layers, 10 ReLU units ->  32 linear pieces   (one wide layer of 10 units: at most 11)
6 layers, 12 ReLU units ->  64 linear pieces   (one wide layer of 12 units: at most 13)
7 layers, 14 ReLU units -> 128 linear pieces   (one wide layer of 14 units: at most 15)
8 layers, 16 ReLU units -> 256 linear pieces   (one wide layer of 16 units: at most 17)
~~~
      <p>From layer 3 on, depth wins and the gap grows exponentially: 16 neurons in 8 layers produce 256 pieces, where a shallow layer of 16 neurons produces at most 17. (This is a theorem-backed example, Telgarsky 2016; the general statement is that some functions need exponentially more neurons if you keep the network shallow.) Folding is also a good mental picture of a network <i>untangling</i> data, which is the next idea.</p>`},
    {lab:'fold'},
    {h:'Features as learned representations', html:R`
      <p>Section 0 ended with the XOR trick: the hidden layer re-described the four inputs so the last neuron's job became trivial. That is the general story. In classical machine learning, an engineer designs <b>features</b>: to separate points inside a circle from points outside, you hand the model $x^2$ and $y^2$ (in the playground, tick them: the circle becomes solvable with <i>zero</i> hidden layers because the boundary $x^2+y^2=r^2$ is a straight line in those features). In deep learning <b>the hidden layers learn the features themselves</b>, from the raw data and the loss alone. That is why deep learning replaced hand-engineered pipelines in vision, speech and language.</p>
      <p>Watch it happen: the lab trains a 2 → 2 → 1 network on XOR (or two moons) and shows the points before and after the hidden layer. Left, the classes are interleaved; right, in the hidden layer's coordinates, a single straight line separates them. In a deep network each layer does this to the previous layer's output, gradually untangling the classes:</p>`},
    {lab:'manifold'},
    {h:'What deep networks learn at scale', html:R`
      <ul><li><b>Vision.</b> Trained image CNNs develop early filters for edges and colour blobs, mid-level units for textures and parts, and late units for object categories; visualisation studies (Zeiler &amp; Fergus 2013, Olah et al. 2017) show this hierarchy directly. Nobody programmed it; the loss demanded it.</li>
      <li><b>Language.</b> Word and token embeddings place related words near each other, and the hidden states of a language model encode far more than the next word: <i>probes</i> (small classifiers trained on a middle layer's activations) can read out grammar, sentiment and even the board state of a game the model only ever saw as a list of moves.</li>
      <li><b>Geometry of representations.</b> Related ideas become directions: the "gender" difference vector in $\mathbf{king}-\mathbf{man}+\mathbf{woman}\approx\mathbf{queen}$ is a direction in representation space. The Transformer topic builds on exactly this, and the interpretability topic studies how such features are organised.</li></ul>
      <div class="callout"><b>In LLMs:</b> the "residual stream" is a vector per token that every layer reads from and adds to; layer by layer it moves from "which token is this?" towards "what comes next?". Fine-tuning mostly <i>re-uses</i> these learned features and adjusts how they are combined, which is why a pretrained model can be adapted with tiny amounts of data.</div>`},
    {h:'Loss landscapes: valleys, saddles, symmetry', html:R`
      <p>Training moves a point through <b>parameter space</b> (one axis per weight) while the loss is the height. For linear regression the surface is a single bowl. For a neural network it is a landscape in millions or billions of dimensions, full of valleys, plateaus and ridges. Four facts help build the right intuition:</p>
      <ul><li><b>Saddle points, not bad local minima, dominate in high dimensions.</b> A stationary point is a minimum only if the loss curves upward in <i>every</i> direction; with a billion directions that is rare. Most stationary points are saddles (up in some directions, down in others), and noisy SGD with momentum slides off them. In practice, wide networks trained with SGD/Adam almost always reach solutions with low training loss.</li>
      <li><b>There are many equally good minima.</b> Reordering the hidden neurons of a layer gives different weights but exactly the same function, so every solution has many copies (below). Independently trained networks land in different valleys that perform similarly.</li>
      <li><b>Over-parameterisation helps optimisation.</b> With far more parameters than needed there are many directions that lower the loss; wider networks tend to be easier, not harder, to train.</li>
      <li><b>Flat versus sharp.</b> Solutions in wide, flat valleys (where nudging the weights barely changes the loss) tend to generalise better than sharp ones; noisy small-batch SGD, weight decay and learning-rate decay all bias towards flatter regions. (Active research: the exact relationship is debated.)</li></ul>
      ~~~python
import math
import numpy as np
rng = np.random.default_rng(0)
W1, b1, W2 = rng.normal(size=(4, 2)), rng.normal(size=4), rng.normal(size=4)     # 2 inputs, 4 hidden, 1 output
x = np.array([0.3, -1.2])
f = lambda W1, b1, W2: W2 @ np.tanh(W1 @ x + b1)
perm = [2, 0, 3, 1]                                       # re-order the hidden neurons
print('original :', round(f(W1, b1, W2), 6))
print('permuted :', round(f(W1[perm], b1[perm], W2[perm]), 6), '(different weights, identical function)')
print(math.factorial(4), 'equivalent copies for 4 hidden units; 128 units give 128! =', len(str(math.factorial(128))), 'digits long')
~~~
      ~~~out
original : 2.760184
permuted : 2.760184 (different weights, identical function)
24 equivalent copies for 4 hidden units; 128 units give 128! = 216 digits long
~~~
      <p>Explore a small landscape of that kind: two valleys (one deeper), a saddle between them and bumps, with noisy SGD and momentum:</p>`},
    {lab:'landscape'},
    {h:'Going deeper: why not just tabulate? The curse of dimensionality', html:R`
      <p>If universal approximation says hinges can draw anything, why do we need cleverly structured networks at all? Because the price of the "draw it piece by piece" approach explodes with the number of input dimensions. To approximate a function on $d$ inputs with $N=10$ pieces per axis you need about $N^d$ pieces: $10^2=100$ for two inputs, $10^{10}$ for ten, and $10^{784}$ for a $28\times28$ image, more than the number of atoms in the universe ($\sim10^{80}$). Real data occupy a tiny, structured corner of that space (natural images, grammatical sentences), and networks succeed by <b>exploiting structure</b>: weight sharing (convolutions), composition (depth), low-dimensional manifolds, and the fact that the data are simple relative to the space they live in. The theorem guarantees expressiveness; the architecture and the training data supply the <b>inductive bias</b> that makes learning feasible.</p>`}
   ],
   terms:[
    ['Universal approximation','One hidden layer with enough neurons can approximate any continuous function on a bounded set; says nothing about training or generalisation.'],
    ['Hinge / piecewise-linear','A ReLU neuron is a hinge; sums of hinges draw straight-segment curves.'],
    ['Depth efficiency','Some functions need exponentially fewer neurons when the network is deep (reuse by composition).'],
    ['Representation / feature','Hidden-layer coordinates in which the task becomes easy; learned, not designed.'],
    ['Loss landscape','Loss as a function of all parameters; valleys, plateaus, saddle points.'],
    ['Saddle point','A flat spot that is a minimum in some directions and a maximum in others.'],
    ['Permutation symmetry','Re-ordering hidden neurons gives different weights but the same function.'],
    ['Inductive bias','Built-in assumptions (locality, composition, weight sharing) that make learning from finite data feasible.']],
   takeaways:[
    'One hidden layer can approximate any continuous function (hinges add up to a piecewise-linear curve), but the theorem says nothing about how many neurons, whether training finds them, or generalisation.',
    'Depth multiplies expressiveness: $L$ layers of 2 ReLUs make $2^L$ pieces, while a single layer of $2L$ units makes at most $2L+1$.',
    'Hidden layers learn representations that untangle the data; this replaced hand-engineered features. In CNNs: edges → textures → parts → objects.',
    'Loss landscapes are high-dimensional: saddles outnumber bad minima, minima come in huge families of equivalent copies, and over-parameterisation makes optimisation easier.'],
   links:[['Chris Olah — Neural Networks, Manifolds, and Topology','https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/'],['Michael Nielsen — A visual proof that neural nets can compute any function','http://neuralnetworksanddeeplearning.com/chap4.html'],['Telgarsky — Benefits of depth in neural networks','https://arxiv.org/abs/1602.04485'],['Li et al. — Visualizing the Loss Landscape of Neural Nets','https://arxiv.org/abs/1712.09913'],['Distill — Feature Visualization','https://distill.pub/2017/feature-visualization/']],
   check:[
    [R`State the universal approximation theorem in one sentence, and give two things it does not guarantee.`, R`<p>A network with one hidden layer of sufficiently many neurons (with a suitable non-linear activation) can approximate any continuous function on a bounded domain to any desired accuracy. It does <b>not</b> guarantee (a) that gradient descent will find those weights, (b) how many neurons are required (possibly astronomically many), or (c) that the trained network will generalise to inputs it has not seen.</p>`],
    [R`Using the tent-map construction, how many linear pieces do 6 layers (12 ReLU neurons) produce, and what is the most a single hidden layer of 12 ReLU neurons can produce?`, R`<p>$2^6=64$ pieces for the deep version. A single hidden layer of 12 ReLU units adds at most 12 kinks to a line, i.e. at most $12+1=13$ pieces. Depth gives about five times as many pieces from the same neuron budget, and the gap grows exponentially with $L$.</p>`],
    [R`Approximating $x^2$ on $[0,1]$ with $N=10$ equal linear segments, what is the maximum error?`, R`<p>The worst error is at a segment midpoint and equals $h^2/4$ with $h=1/N=0.1$: $0.01/4=\mathbf{0.0025}$ (the same as $1/(4N^2)=1/400$).</p>`],
    [R`A layer has 5 hidden neurons. How many different weight settings give exactly the same function purely by re-ordering them? Why does this not hurt training?`, R`<p>$5!=120$ orderings. It does not hurt: all of them are equally good solutions, so the optimiser can end in any of the equivalent valleys; it only means the loss surface has many symmetric copies of each minimum (and is why the networks' individual neurons are not comparable across independent runs).</p>`],
    [R`In the playground, the circle dataset (class 1 inside radius 0.6) is solved by a single neuron if the features $x^2$ and $y^2$ are supplied. Give a weight setting, and explain what a hidden layer would do instead.`, R`<p>Take $w_{x^2}=w_{y^2}=1$ and $b=-0.36$ with "output 1 when $z<0$" (equivalently negate all three): $x^2+y^2-0.36<0\iff$ radius $<0.6$. That straight line in $(x^2,y^2)$-space is the circle in the original plane. A hidden layer with enough neurons discovers such curved features itself (each neuron contributes one bend), so no one has to hand-engineer $x^2$ and $y^2$: this is "features as learned representations".</p>`]]}
  ],
  next: R`
    <p>Now put it all together. The project has two halves: <b>(1) rebuild the engine</b> that makes backprop automatic, and <b>(2) use it, and PyTorch, to build a character-level language model that invents new names</b>. You already have the pieces from sections 1–7; the code below is a verified starting point, but <b>retype it rather than paste it</b>.</p>
    <p><b>You will need:</b> Python with NumPy, optionally PyTorch (CPU is fine), and the dataset of 32,033 first names from Karpathy's makemore repository: <a href="https://raw.githubusercontent.com/karpathy/makemore/master/names.txt" target="_blank" rel="noopener">names.txt</a>. Watching Karpathy's Zero to Hero videos 1 to 3 alongside is the best companion.</p>
    <ol>
      <li><b>Build the <code>Value</code> class with <code>backward()</code></b> (section 2). Check it: build a small expression, compare every <code>.grad</code> with PyTorch's, and with the numerical slope $(f(x+\epsilon)-f(x-\epsilon))/2\epsilon$. <i>Done when</i> all agree to about 6 decimals, including a case where a value is used twice.</li>
      <li><b>Train a tiny MLP with it</b> on the four-example toy dataset (section 2). Plot loss against step; try learning rates 0.01, 0.05, 0.5 and explain each curve using section 4.</li>
      <li><b>Build the bigram character model.</b> A <i>bigram</i> model predicts each character from only the one before it. Start by counting how often each character follows each other one (27 characters: 26 letters plus a "." marking the start and end of a name), turn counts into probabilities (adding 1 to every count so nothing has probability 0), and measure the average negative log-likelihood (the cross-entropy loss; lower is better):</li>
    </ol>
    ~~~python
import numpy as np
words = open('names.txt').read().split()
chars = sorted(set(''.join(words)))
stoi = {c: i + 1 for i, c in enumerate(chars)}; stoi['.'] = 0           # 27 symbols
itos = {i: c for c, i in stoi.items()}

N = np.zeros((27, 27))
for w in words:
    cs = ['.'] + list(w) + ['.']
    for a, b in zip(cs, cs[1:]):
        N[stoi[a], stoi[b]] += 1                                          # how often b follows a
P = (N + 1) / (N + 1).sum(1, keepdims=True)                              # each row sums to 1

nll, n = 0.0, 0
for w in words:
    cs = ['.'] + list(w) + ['.']
    for a, b in zip(cs, cs[1:]):
        nll -= np.log(P[stoi[a], stoi[b]]); n += 1
print(len(words), 'names,', n, 'bigrams')
print('bigram loss', round(nll / n, 4), ' vs uniform guess', round(np.log(27), 4))

rng = np.random.default_rng(2147483647)
for _ in range(8):                                                        # sample by repeatedly drawing the next char
    ix, out = 0, []
    while True:
        ix = rng.choice(27, p=P[ix])
        if ix == 0: break
        out.append(itos[ix])
    print(''.join(out))
~~~
    ~~~out
32033 names, 228146 bigrams
bigram loss 2.4546  vs uniform guess 3.2958
dulike
zoshan
car
ssloysthierana
alah
jamay
bey
m
~~~
    <p>A loss of 2.455 versus 3.296 for random guessing: the model has learned which letters tend to follow which. The samples are name-ish but poor: a model that only sees one character of context cannot know when a name is long enough.</p>
    <ol start="4">
      <li><b>Make the same model a neural network.</b> Represent the previous character as a one-hot vector, multiply by a weight matrix $W$ ($27\times27$), softmax, and train with gradient descent on the negative log-likelihood. Its gradient is exactly $p-\text{onehot}$ (section 1). It should converge to the counting model's loss, which proves the neural formulation equals the table. Try it first with your own <code>Value</code> class on a few hundred bigrams, then vectorised:</li>
    </ol>
    ~~~python
import numpy as np
words = open('names.txt').read().split()
chars = sorted(set(''.join(words)))
stoi = {c: i + 1 for i, c in enumerate(chars)}; stoi['.'] = 0
xs, ys = [], []
for w in words:
    cs = ['.'] + list(w) + ['.']
    for a, b in zip(cs, cs[1:]):
        xs.append(stoi[a]); ys.append(stoi[b])
xs, ys = np.array(xs), np.array(ys)

W = np.random.default_rng(0).normal(0, 1, (27, 27))
for step in range(501):
    logits = W[xs]                                    # one-hot @ W is just a row lookup
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(ys)), ys]).mean()
    dl = p.copy(); dl[np.arange(len(ys)), ys] -= 1; dl /= len(ys)     # softmax + cross-entropy gradient: p - onehot
    dW = np.zeros_like(W); np.add.at(dW, xs, dl)
    W -= 50 * dW
    if step in (0, 10, 50, 200, 500):
        print(step, round(loss, 4))
~~~
    ~~~out
0 3.708
10 2.6676
50 2.4965
200 2.4624
500 2.4569
~~~
    <p>The loss starts near 3.7 (a random $W$, worse than the uniform 3.296), falls quickly, and creeps towards 2.4546, the counting model's value. (Why 50 as a learning rate? The gradient of a mean over 228,146 rows is tiny; with plain gradient descent big steps are fine here because the surface is a gentle bowl.)</p>
    <ol start="5">
      <li><b>Upgrade to an MLP language model</b> (Bengio et al., 2003): feed the previous <i>three</i> characters, each looked up in a learned embedding table, into a hidden layer with $\tanh$, and output 27 logits. This is the first model in this topic that is genuinely a "language model" with context, and the direct ancestor of the Transformer's embedding and MLP blocks. Split the names 80/10/10 into train, dev and test, and report the dev loss:</li>
    </ol>
    ~~~python
import torch, torch.nn.functional as F, random

words = open('names.txt').read().split()
chars = sorted(set(''.join(words)))
stoi = {c: i + 1 for i, c in enumerate(chars)}; stoi['.'] = 0
itos = {i: c for c, i in stoi.items()}
block = 3                                   # characters of context

def build(ws):
    X, Y = [], []
    for w in ws:
        ctx = [0] * block
        for ch in w + '.':
            ix = stoi[ch]
            X.append(ctx); Y.append(ix)
            ctx = ctx[1:] + [ix]            # slide the window
    return torch.tensor(X), torch.tensor(Y)

random.seed(42); random.shuffle(words)
n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
Xtr, Ytr = build(words[:n1]); Xdev, Ydev = build(words[n1:n2]); Xte, Yte = build(words[n2:])
print(Xtr.shape, Xdev.shape, Xte.shape)

g = torch.Generator().manual_seed(2147483647)
C  = torch.randn(27, 10, generator=g)                          # embedding table: 27 characters x 10 numbers
W1 = torch.randn(30, 200, generator=g) * (5 / 3) / 30 ** 0.5   # 3 chars x 10 dims = 30 inputs
b1 = torch.zeros(200)
W2 = torch.randn(200, 27, generator=g) * 0.01                  # small last layer: initial loss near ln 27
b2 = torch.zeros(27)
params = [C, W1, b1, W2, b2]
for p in params: p.requires_grad_()
print(sum(p.numel() for p in params), "parameters")

def forward(X):
    emb = C[X].view(-1, block * 10)
    h = torch.tanh(emb @ W1 + b1)
    return h @ W2 + b2

for i in range(50001):
    ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)        # a random mini-batch of 32
    loss = F.cross_entropy(forward(Xtr[ix]), Ytr[ix])
    for p in params: p.grad = None
    loss.backward()
    lr = 0.1 if i < 30000 else 0.01                                # simple step decay
    for p in params: p.data -= lr * p.grad
    if i in (0, 1000, 10000, 30000, 50000):
        print(i, round(loss.item(), 4))

with torch.no_grad():
    print("train", round(F.cross_entropy(forward(Xtr), Ytr).item(), 4),
          "dev", round(F.cross_entropy(forward(Xdev), Ydev).item(), 4),
          "test", round(F.cross_entropy(forward(Xte), Yte).item(), 4))
    names = []
    for _ in range(8):
        ctx, s = [0] * block, []
        while True:
            probs = F.softmax(forward(torch.tensor([ctx])), dim=1)
            ix = torch.multinomial(probs, 1, generator=g).item()
            if ix == 0: break
            s.append(itos[ix]); ctx = ctx[1:] + [ix]
        names.append(''.join(s))
    print(names)
~~~
    ~~~out
torch.Size([182625, 3]) torch.Size([22655, 3]) torch.Size([22866, 3])
11897 parameters
0 3.3246
1000 2.4524
10000 2.48
30000 2.1144
50000 1.7201
train 2.0904 dev 2.1309 test 2.1281
['stor', 'aire', 'adristary', 'ley', 'jenahanabel', 'latti', 'aawin', 'jeege']
~~~
    <p>Read the output like section 7 taught you. The first loss, 3.32, is close to $\ln27=3.296$ thanks to the small last layer. The per-step losses jump around (each is a single noisy batch of 32; the later 1.72 is just a lucky batch), so judge the model by the <b>full-dataset</b> numbers: train 2.09, dev 2.13, test 2.13. The dev loss beats the bigram's 2.455 by 0.32 nats, and the samples ("stor", "aire", "jeege") are more name-like. The small train-dev gap (0.04) shows a mild amount of overfitting.</p>
    <ol start="6">
      <li><b>Experiment and diagnose.</b> One change at a time, watching dev loss: embedding size, hidden size, context length (3 → 5), learning rate and decay, a larger batch, weight decay, dropout, BatchNorm or LayerNorm after the hidden layer. For each, predict the effect first, then check; record the dev loss in a small table. Run the overfit-one-batch test and the initial-loss check from section 7 on your model.</li>
      <li><b>Stretch goals:</b> replace <code>F.cross_entropy</code> with your own softmax + NLL built from <code>Value</code> (slow, but you will see every gradient); add a learning-rate schedule (section 4); plot the loss curve and activation histograms of the hidden layer; train for longer and watch where dev loss stops improving.</li>
    </ol>
    <p><b>Done when:</b> your loss curve falls smoothly to about 2.1 on dev (matching the figures above), the sampled names look name-like, and you can explain every line of the training loop. Next up: <b>Transformers and LLM internals</b>, where this embedding table plus MLP grows into attention.</p>`
};
