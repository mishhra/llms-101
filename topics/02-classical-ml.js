// Topic 2 — Classical machine learning.
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ------------------------------------------------------------------ helpers shared by the labs */
const rng=seed=>{let s=(seed>>>0)||1;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}};
const gauss=r=>Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r());
const sig=z=>1/(1+Math.exp(-z));
const clip=(v,a,b)=>Math.max(a,Math.min(b,v));
const erf=x=>{const t=1/(1+.3275911*Math.abs(x)),y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-x*x);return x>=0?y:-y};
const Phi=z=>.5*(1+erf(z/Math.SQRT2));
function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);
 for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(M[r][i])>Math.abs(M[p][i]))p=r;[M[i],M[p]]=[M[p],M[i]];const d=M[i][i]||1e-12;
  for(let r=i+1;r<n;r++){const f=M[r][i]/d;for(let c=i;c<=n;c++)M[r][c]-=f*M[i][c]}}
 const x=Array(n).fill(0);for(let i=n-1;i>=0;i--){let s=M[i][n];for(let c=i+1;c<n;c++)s-=M[i][c]*x[c];x[i]=s/(M[i][i]||1e-12)}return x}
// polynomial least squares in a Chebyshev basis (numerically stable); returns a predictor f(x), x in [0,1]
function polyFit(xs,ys,d,lam=1e-8){
 const phi=x=>{const t=2*x-1,r=[1,t];for(let k=2;k<=d;k++)r.push(2*t*r[k-1]-r[k-2]);return r.slice(0,d+1)};
 const A=Array.from({length:d+1},()=>Array(d+1).fill(0)),b=Array(d+1).fill(0);
 xs.forEach((x,i)=>{const f=phi(x);for(let a=0;a<=d;a++){b[a]+=f[a]*ys[i];for(let c=0;c<=d;c++)A[a][c]+=f[a]*f[c]}});
 for(let a=0;a<=d;a++)A[a][a]+=lam;
 const w=solve(A,b);return x=>{const f=phi(x);let s=0;for(let k=0;k<=d;k++)s+=w[k]*f[k];return s}}
const mse=(f,xs,ys)=>xs.reduce((s,x,i)=>s+(f(x)-ys[i])**2,0)/xs.length;
// batch gradient descent for logistic regression with an L2 penalty; F = rows of features
function logistic(F,y,{lam=1e-3,lr=.5,it=400}={}){
 const n=F.length,m=F[0].length;let w=Array(m).fill(0),b=0;
 for(let k=0;k<it;k++){const g=Array(m).fill(0);let gb=0;
  for(let i=0;i<n;i++){let z=b;for(let j=0;j<m;j++)z+=w[j]*F[i][j];const e=sig(z)-y[i];for(let j=0;j<m;j++)g[j]+=e*F[i][j];gb+=e}
  for(let j=0;j<m;j++)w[j]-=lr*(g[j]/n+lam*w[j]);b-=lr*gb/n}
 return{w,b}}
// colour the plane by P(class 1): teal for class 0, amber for class 1
function heat(x,c,fn,X0,Y0,X1,Y1,step=9,a=.34){
 for(let px=X0;px<X1;px+=step)for(let py=Y0;py<Y1;py+=step){const p=fn(px+step/2,py+step/2);
  x.globalAlpha=(1-p)*a;x.fillStyle=c.acc;x.fillRect(px,py,step,step);x.globalAlpha=p*a;x.fillStyle=c.org;x.fillRect(px,py,step,step)}
 x.globalAlpha=1}
const clusterCols=c=>[c.acc,c.org,c.pur,c.red,c.grn,'#4f8fd0','#c25ba0','#a08040'];

/* ------------------------------------------------------------------ topic-specific labs */
const L={

overfit:{html:`<div class="lab"><h3>Lab · Underfitting, good fit, overfitting</h3><p class="hint">Noisy samples (<b class="c-org">orange dots</b>) come from a hidden wave (dashed). The model is a polynomial of the degree you choose, fitted to the <b>training</b> dots only. The <b class="c-acc">hollow dots</b> are validation points the model never saw. Left: the fitted curve. Right: error against degree — training error only ever falls, validation error falls then climbs back up. That U-shape is the whole game.</p><canvas></canvas><div class="ctl">${slider('d','polynomial degree',1,15,1,3)}${slider('n','training points',10,40,1,16)}<button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,330);let seed=3,D;
 const f0=u=>Math.sin(2*Math.PI*u);
 const mk=()=>{const r=rng(seed*7919+11),n=val(root,'n'),set=(m,jit)=>{const xs=[],ys=[];for(let i=0;i<m;i++){const u=jit?(i+r())/m:r();xs.push(u);ys.push(f0(u)+.3*gauss(r))}return[xs,ys]};D={tr:set(n,1),va:set(60)}};
 function draw(){const c=col(),d=val(root,'d');x.clearRect(0,0,x.W,x.H);
  const px=u=>30+u*400,py=v=>165-v*62;
  line(x,30,py(0),430,py(0),c.axis);line(x,30,20,30,310,c.axis);
  x.beginPath();for(let u=0;u<=1.001;u+=.01)u?x.lineTo(px(u),py(f0(u))):x.moveTo(px(u),py(f0(u)));x.strokeStyle=c.mut;x.setLineDash([5,5]);x.lineWidth=1.5;x.stroke();x.setLineDash([]);
  const fit=polyFit(D.tr[0],D.tr[1],d,1e-12);
  x.save();x.beginPath();x.rect(30,10,400,310);x.clip();
  x.beginPath();for(let u=0;u<=1.001;u+=.004){const v=fit(u);u?x.lineTo(px(u),py(v)):x.moveTo(px(u),py(v))}x.strokeStyle=c.acc;x.lineWidth=3;x.stroke();
  D.va[0].forEach((u,i)=>{x.beginPath();x.arc(px(u),py(D.va[1][i]),4,0,7);x.strokeStyle=c.acc;x.lineWidth=1.5;x.stroke()});
  D.tr[0].forEach((u,i)=>dot(x,px(u),py(D.tr[1][i]),4.5,c.org));x.restore();
  txt(x,'x',436,py(0)+4,c.mut);txt(x,'y',24,14,c.mut);
  // error curves
  const ds=[...Array(15).keys()].map(i=>i+1),E=ds.map(k=>{const g=polyFit(D.tr[0],D.tr[1],k,1e-12);return[mse(g,...D.tr),mse(g,...D.va)]});
  const ox=500,oy=300,w=230,h=250,ex=k=>ox+(k-1)/14*w,ey=v=>oy-Math.min(v,.45)/.45*h;
  line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-h,c.axis);
  line(x,ox,ey(.09),ox+w,ey(.09),c.mut,1,[4,4]);txt(x,'noise floor 0.09',ox+w-118,ey(.09)-5,c.mut,'11px sans-serif');
  [[0,c.org,'train error'],[1,c.red,'validation error']].forEach(([j,color,name])=>{x.beginPath();E.forEach((e,i)=>i?x.lineTo(ex(ds[i]),ey(e[j])):x.moveTo(ex(ds[i]),ey(e[j])));x.strokeStyle=color;x.lineWidth=2.5;x.stroke();txt(x,name,ox+8,j?oy-h+14:oy-h+30,color,'12px sans-serif')});
  const e=E[d-1];dot(x,ex(d),ey(e[0]),5,c.org);dot(x,ex(d),ey(e[1]),5,c.red);line(x,ex(d),oy,ex(d),oy-h,c.axis,1,[3,3]);
  txt(x,'degree →',ox+w-60,oy+16,c.mut,'12px sans-serif');txt(x,'error',ox-6,oy-h-8,c.mut,'12px sans-serif');
  const best=E.reduce((b,v,i)=>v[1]<E[b][1]?i:b,0)+1;
  read(root,`<span class="c-org">train MSE ${e[0].toFixed(3)}</span><span class="c-red">validation MSE ${e[1].toFixed(3)}</span><span>best degree on validation: ${best}</span><span>${e[1]<=1.2*E[best-1][1]?'about right: within 20% of the best validation error':d<best?'underfitting: too simple, both errors high':'overfitting: train error ≪ validation error'}</span>`)}
 bind(root,()=>{mk();draw()});root.querySelector('#new').onclick=()=>{seed++;mk();draw()};mk();reg(draw);draw()}},

leak:{html:`<div class="lab"><h3>Lab · How "tuning on the test set" fools you</h3><p class="hint">Every candidate "model" here is a pure coin flip: it knows nothing, true accuracy 50%. You try <i>N</i> of them and keep the best-scoring one on set A — exactly what happens when you tune hyper-parameters on a test set. The histogram shows all N scores on A; the <b class="c-red">red line</b> is the winner. Then the winner is scored on a fresh set B: it falls back to chance. The more you try, the more flattering the winner looks and the less it means.</p><canvas></canvas><div class="ctl">${slider('N','models tried N',1,500,1,100)}${slider('m','examples in the set',20,400,10,50)}<button class="ghost" id="again">Run again</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,300);let seed=5,h={};
 function sim(r,N,m){const yA=Array.from({length:m},()=>r()<.5),yB=Array.from({length:m},()=>r()<.5);let best=-1,bestB=0,accs=[];
  for(let k=0;k<N;k++){let a=0,b=0;const pr=Array.from({length:m},()=>r()<.5);for(let i=0;i<m;i++){a+=pr[i]===yA[i];b+=pr[i]===yB[i]}a/=m;b/=m;accs.push(a);if(a>best){best=a;bestB=b}}
  return{accs,best,bestB}}
 function draw(){const c=col(),N=val(root,'N'),m=val(root,'m');x.clearRect(0,0,x.W,x.H);
  const r=rng(seed*131+7),run=sim(r,N,m);
  let sa=0,sb=0;const T=60,r2=rng(999+N*3+m);for(let t=0;t<T;t++){const q=sim(r2,N,m);sa+=q.best;sb+=q.bestB}sa/=T;sb/=T;
  const lo=.2,hi=.8,bins=30,cnt=Array(bins).fill(0);run.accs.forEach(a=>cnt[clip(Math.floor((a-lo)/(hi-lo)*bins),0,bins-1)]++);
  const ox=40,oy=250,w=680,hh=190,mx=Math.max(...cnt,1),bw=w/bins;
  cnt.forEach((n,i)=>{x.fillStyle=alpha(c.acc,.55);x.fillRect(ox+i*bw+1,oy-n/mx*hh,bw-2,n/mx*hh)});
  line(x,ox,oy,ox+w,oy,c.axis);
  const X=a=>ox+(a-lo)/(hi-lo)*w;
  for(let a=.2;a<=.801;a+=.1){line(x,X(a),oy,X(a),oy+5,c.axis);txt(x,(a*100).toFixed(0)+'%',X(a)-12,oy+20,c.mut,'12px sans-serif')}
  line(x,X(.5),oy-hh-10,X(.5),oy,c.mut,1.5,[4,4]);txt(x,'true skill: 50%',X(.5)+6,oy-hh-12,c.mut,'12px sans-serif');
  line(x,X(run.best),oy-hh*.55,X(run.best),oy,c.red,3);txt(x,'winner on A: '+(run.best*100).toFixed(0)+'%',Math.min(X(run.best)+8,ox+w-120),oy-hh*.55-6,c.red,'bold 12px sans-serif');
  line(x,X(run.bestB),oy+30,X(run.bestB),oy+8,c.org,3);txt(x,'same model on fresh set B: '+(run.bestB*100).toFixed(0)+'%',clip(X(run.bestB)-70,ox,ox+w-210),oy+46,c.org,'bold 12px sans-serif');
  read(root,`<span class="c-red">best of ${N} on set A: ${(run.best*100).toFixed(1)}%</span><span class="c-org">same model on set B: ${(run.bestB*100).toFixed(1)}%</span><span>averaged over ${T} reruns: A ${(sa*100).toFixed(1)}% → B ${(sb*100).toFixed(1)}%</span>`)}
 bind(root,draw);root.querySelector('#again').onclick=()=>{seed++;draw()};reg(draw);draw()}},

logreg:{html:`<div class="lab"><h3>Lab · Logistic regression: a boundary and a probability map</h3><p class="hint">Two groups of points: <b class="c-acc">class 0</b> and <b class="c-org">class 1</b>. The model scores each location with $z=w_1x_1+w_2x_2+b$ and reports $p=\\sigma(z)$. The background shows $p$ (teal → amber); the line is where $p$ equals the decision threshold. Drag the sliders by hand or press <b>Step</b> to let gradient descent adjust them. Click the canvas to add a point of the chosen class. Increase L2 strength and watch the weights shrink and the map soften.</p><canvas></canvas>
<div class="ctl">${slider('w1','w₁',-4,4,.05,.4)}${slider('w2','w₂',-4,4,.05,-.3)}${slider('b','b',-5,5,.05,.3)}${slider('t','threshold',.05,.95,.05,.5)}${slider('lam','L2 strength λ',0,1,.01,0)}</div>
<div class="ctl"><button id="step">Step</button><button class="ghost" id="run">Run 150 steps</button><button class="ghost" id="rst">Reset weights</button><label>click adds <select id="cls"><option value="0">class 0</option><option value="1">class 1</option></select></label><button class="ghost" id="clr">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,660,380),U=58,O=[330,190];let P=[],seed=2,tm=null;
 const sx=u=>O[0]+u*U,sy=v=>O[1]-v*U,ux=px=>(px-O[0])/U,uy=py=>(O[1]-py)/U;
 const gen=()=>{const r=rng(seed*97+3);P=[];for(let i=0;i<45;i++){P.push({x:-1.5+gauss(r),y:-.8+gauss(r),c:0});P.push({x:1.5+gauss(r),y:1+gauss(r),c:1})}};
 const W=()=>[val(root,'w1'),val(root,'w2'),val(root,'b')];
 const setv=(id,v)=>{const e=root.querySelector('#'+id);e.value=v;root.querySelector('#'+id+'v').textContent=(+v).toFixed(2).replace(/\.?0+$/,'')};
 function draw(){const c=col(),[w1,w2,b]=W(),t=val(root,'t'),lam=val(root,'lam');x.clearRect(0,0,x.W,x.H);
  heat(x,c,(px,py)=>sig(w1*ux(px)+w2*uy(py)+b),0,0,x.W,x.H,10);
  line(x,0,O[1],x.W,O[1],c.axis);line(x,O[0],0,O[0],x.H,c.axis);
  const bd=(lv,color,wd,dash)=>{const pts=[];for(let px=0;px<=x.W;px+=4){const X=ux(px);if(Math.abs(w2)>1e-6){const Y=(lv-b-w1*X)/w2;pts.push([px,sy(Y)])}}
   if(Math.abs(w2)<=1e-6&&Math.abs(w1)>1e-6){const X=(lv-b)/w1;line(x,sx(X),0,sx(X),x.H,color,wd,dash)}else if(pts.length)line(x,pts[0][0],pts[0][1],pts[pts.length-1][0],pts[pts.length-1][1],color,wd,dash)};
  if(Math.abs(t-.5)>.01)bd(0,c.mut,1.5,[6,5]);bd(Math.log(t/(1-t)),c.txt,2.5);
  let ll=0,ok=0;P.forEach(p=>{const q=sig(w1*p.x+w2*p.y+b),yh=q>=t?1:0;ll-=p.c?Math.log(q+1e-12):Math.log(1-q+1e-12);ok+=yh===p.c;
   dot(x,sx(p.x),sy(p.y),6,p.c?c.org:c.acc);if(yh!==p.c){x.beginPath();x.arc(sx(p.x),sy(p.y),10,0,7);x.strokeStyle=c.red;x.lineWidth=2;x.stroke()}});
  ll/=P.length;const pen=lam/2*(w1*w1+w2*w2);
  read(root,`<span>z = ${w1.toFixed(2)}·x₁ + ${w2.toFixed(2)}·x₂ + ${b.toFixed(2)}</span><span class="c-red">log-loss ${ll.toFixed(3)}</span><span class="c-pur">+ penalty ${pen.toFixed(3)}</span><span>accuracy at threshold ${(ok/P.length*100).toFixed(0)}% (red rings = mistakes)</span><span>|w| = ${Math.hypot(w1,w2).toFixed(2)}</span>`)}
 function step(n=1){for(let k=0;k<n;k++){let [w1,w2,b]=W(),lam=val(root,'lam'),g=[0,0,0];
  P.forEach(p=>{const e=sig(w1*p.x+w2*p.y+b)-p.c;g[0]+=e*p.x;g[1]+=e*p.y;g[2]+=e});
  const lr=.4,N=P.length;setv('w1',clip(w1-lr*(g[0]/N+lam*w1),-4,4));setv('w2',clip(w2-lr*(g[1]/N+lam*w2),-4,4));setv('b',clip(b-lr*g[2]/N,-5,5))}draw()}
 bind(root,draw);
 root.querySelector('#step').onclick=()=>step();
 root.querySelector('#run').onclick=()=>{clearInterval(tm);let k=0;tm=setInterval(()=>{step(3);if(++k>=50)clearInterval(tm)},40)};
 root.querySelector('#rst').onclick=()=>{clearInterval(tm);setv('w1',.4);setv('w2',-.3);setv('b',.3);draw()};
 root.querySelector('#clr').onclick=()=>{seed++;gen();draw()};
 x.c.onpointerdown=e=>{const q=pos(x.c,e,x.W,x.H);P.push({x:ux(q[0]),y:uy(q[1]),c:+root.querySelector('#cls').value});draw()};
 gen();reg(draw);draw()}},

regpath:{html:`<div class="lab"><h3>Lab · The regularisation path</h3><p class="hint">8 correlated features, only three of which (x₁ = +3, x₂ = −2, x₅ = +1.5) truly matter; 30 noisy training rows. The penalty strength λ is the dial. Left: every weight as λ grows — <b>ridge (L2)</b> shrinks them smoothly towards 0, <b>lasso (L1)</b> snaps useless ones to exactly 0. Right: training error always rises with λ; error on 400 unseen rows is lowest somewhere in the middle. Slide λ and read the weights below.</p><canvas></canvas>
<div class="ctl"><label>penalty <select id="kind"><option value="ridge">L2 · ridge</option><option value="lasso">L1 · lasso</option></select></label>${slider('lg','log₁₀ λ',-2.5,1,.05,-.5)}<button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,360),P=8,beta=[3,-2,0,0,1.5,0,0,0],LO=-2.5,HI=1;let seed=4,D,paths={};
 const lamGrid=[];for(let g=LO;g<=HI+1e-9;g+=.05)lamGrid.push(g);
 const gen=()=>{const r=rng(seed*313+5);
  const mk=n=>{const X=[],y=[];for(let i=0;i<n;i++){const s=gauss(r),row=[];let t=0;for(let j=0;j<P;j++){const v=Math.sqrt(.5)*gauss(r)+Math.sqrt(.5)*s;row.push(v);t+=beta[j]*v}X.push(row);y.push(t+2.8*gauss(r))}return[X,y]};
  const [X,y]=mk(30),[Xv,yv]=mk(400),n=X.length,mu=[],sd=[];
  for(let j=0;j<P;j++){mu[j]=X.reduce((a,r)=>a+r[j],0)/n;sd[j]=Math.sqrt(X.reduce((a,r)=>a+(r[j]-mu[j])**2,0)/n)}
  const ym=y.reduce((a,b)=>a+b,0)/n,st=M=>M.map(r=>r.map((v,j)=>(v-mu[j])/sd[j]));
  D={X:st(X),y:y.map(v=>v-ym),Xv:st(Xv),yv:yv.map(v=>v-ym)};paths={}};
 const pred=(X,w)=>X.map(r=>r.reduce((a,v,j)=>a+v*w[j],0)),err=(X,y,w)=>pred(X,w).reduce((a,p,i)=>a+(p-y[i])**2,0)/y.length;
 function fit(kind,lam){const n=D.X.length;
  if(kind==='ridge'){const A=Array.from({length:P},(_,a)=>Array.from({length:P},(_,b)=>D.X.reduce((s,r)=>s+r[a]*r[b],0)/n+(a===b?lam:0)));const b=Array.from({length:P},(_,a)=>D.X.reduce((s,r,i)=>s+r[a]*D.y[i],0)/n);return solve(A,b)}
  const w=Array(P).fill(0);for(let sw=0;sw<400;sw++){for(let j=0;j<P;j++){let rho=0;for(let i=0;i<n;i++){let rj=D.y[i];for(let k=0;k<P;k++)if(k!==j)rj-=D.X[i][k]*w[k];rho+=D.X[i][j]*rj}rho/=n;w[j]=Math.sign(rho)*Math.max(Math.abs(rho)-lam,0)}}return w}
 const path=kind=>paths[kind]||(paths[kind]=lamGrid.map(g=>{const w=fit(kind,10**g);return{w,tr:err(D.X,D.y,w),te:err(D.Xv,D.yv,w)}}));
 function draw(){const c=col(),kind=root.querySelector('#kind').value,lg=val(root,'lg'),pa=path(kind),cs=clusterCols(c);x.clearRect(0,0,x.W,x.H);
  const ex=g=>40+(g-LO)/(HI-LO)*370,ox=40;
  // left: coefficient paths
  const ly=v=>180-v*34;line(x,ox,ly(0),410,ly(0),c.axis);line(x,ox,20,ox,340,c.axis);
  [-3,-2,-1,1,2,3].forEach(v=>txt(x,String(v),ox-18,ly(v)+4,c.mut,'11px sans-serif'));
  for(let j=0;j<P;j++){x.beginPath();pa.forEach((q,i)=>i?x.lineTo(ex(lamGrid[i]),ly(clip(q.w[j],-4.5,4.5))):x.moveTo(ex(lamGrid[i]),ly(clip(q.w[j],-4.5,4.5))));x.strokeStyle=cs[j];x.lineWidth=beta[j]?3:1.5;x.setLineDash(beta[j]?[]:[4,3]);x.stroke();x.setLineDash([])}
  {const ord=[...Array(P).keys()].sort((a,b)=>pa[0].w[b]-pa[0].w[a]);let last=-99;ord.forEach(j=>{const yy=Math.max(ly(pa[0].w[j]),last+13);last=yy;txt(x,'x'+(j+1),414,yy+4,cs[j],'bold 12px sans-serif')})}
  txt(x,'weight',ox-6,14,c.mut,'12px sans-serif');txt(x,'log₁₀ λ →',ox+300,352,c.mut,'12px sans-serif');
  [-2,-1,0,1].forEach(g=>{line(x,ex(g),ly(0)-3,ex(g),ly(0)+3,c.axis);txt(x,String(g),ex(g)-4,ly(0)+16,c.mut,'11px sans-serif')});
  line(x,ex(lg),20,ex(lg),340,c.txt,1.5,[4,4]);
  // right: errors
  const rx=g=>490+(g-LO)/(HI-LO)*250,ey=v=>330-clip(v,0,16)/16*290;
  line(x,490,330,740,330,c.axis);line(x,490,330,490,30,c.axis);
  [[0,c.org,'train error'],[1,c.red,'error on unseen rows']].forEach(([k,color,nm])=>{x.beginPath();pa.forEach((q,i)=>{const v=k?q.te:q.tr;i?x.lineTo(rx(lamGrid[i]),ey(v)):x.moveTo(rx(lamGrid[i]),ey(v))});x.strokeStyle=color;x.lineWidth=2.5;x.stroke();txt(x,nm,500,k?44:60,color,'12px sans-serif')});
  const idx=clip(Math.round((lg-LO)/.05),0,lamGrid.length-1),q=pa[idx],bi=pa.reduce((b,v,i)=>v.te<pa[b].te?i:b,0);
  dot(x,rx(lg),ey(q.tr),5,c.org);dot(x,rx(lg),ey(q.te),5,c.red);line(x,rx(lg),30,rx(lg),330,c.txt,1.5,[4,4]);
  x.beginPath();x.arc(rx(lamGrid[bi]),ey(pa[bi].te),9,0,7);x.strokeStyle=c.grn;x.lineWidth=2;x.stroke();txt(x,'best λ',rx(lamGrid[bi])-20,ey(pa[bi].te)+24,c.grn,'11px sans-serif');
  txt(x,'log₁₀ λ →',640,348,c.mut,'12px sans-serif');
  read(root,`<span>λ = ${(10**lg).toPrecision(2)}</span><span>weights: ${q.w.map((v,j)=>`x${j+1} ${v.toFixed(2)}`).join(' · ')}</span><span>${q.w.filter(v=>Math.abs(v)>1e-6).length} of 8 weights non-zero</span><span class="c-red">unseen-row MSE ${q.te.toFixed(2)}</span><span class="c-org">train MSE ${q.tr.toFixed(2)}</span>`)}
 bind(root,draw);root.querySelector('#kind').onchange=draw;root.querySelector('#new').onclick=()=>{seed++;gen();draw()};gen();reg(draw);draw()}},

tree:{html:`<div class="lab"><h3>Lab · How a decision tree carves up the plane</h3><p class="hint">Each split is a straight, axis-aligned cut chosen greedily to make the two sides as <b>pure</b> as possible (lowest weighted Gini impurity). Depth 1 = one cut. Each extra level cuts every region again. Thick lines are early (important) cuts, thin lines are late ones. Raise the depth until the training accuracy hits 100% and look at what happens to the accuracy on unseen points (squares).</p><canvas></canvas>
<div class="ctl">${slider('d','max depth',1,10,1,3)}<label>data <select id="ds"><option value="moons">two moons</option><option value="blobs">overlapping blobs</option><option value="xor">XOR corners</option></select></label><label><input type="checkbox" id="te" checked> show unseen test points</label><button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,620,420);let seed=1,TR,TE;
 const gen=(n,salt)=>{const r=rng(seed*101+n+salt*7777),k=root.querySelector('#ds').value,P=[];
  for(let i=0;i<n;i++){const c=i%2;let u,v;
   if(k==='moons'){const t=Math.PI*r(),nx=.2*gauss(r),ny=.2*gauss(r);u=c?1-Math.cos(t):Math.cos(t);v=c?.5-Math.sin(t):Math.sin(t);u=(u+nx+1.3)/3.6;v=(v+ny+.8)/2.1}
   else if(k==='blobs'){u=(c?.62:.38)+.14*gauss(r);v=(c?.58:.42)+.14*gauss(r)}
   else{const q=r()<.5?0:1;u=(q?.7:.3)+.1*gauss(r);v=((q^c)?.7:.3)+.1*gauss(r)}
   P.push({x:clip(u,.005,.995),y:clip(v,.005,.995),c})}return P};
 const mk=()=>{TR=gen(120,0);TE=gen(120,1)};
 const gini=a=>{const n=a.length;if(!n)return 0;const p=a.filter(q=>q.c).length/n;return 2*p*(1-p)};
 function build(a,d,b,maxD){const n={d,b,g:gini(a),p:a.length?a.filter(q=>q.c).length/a.length:.5,n:a.length};
  if(d>=maxD||n.g===0||a.length<2)return n;let best=null;
  for(const f of['x','y']){const s=[...a].sort((u,v)=>u[f]-v[f]);for(let i=1;i<s.length;i++){if(s[i][f]===s[i-1][f])continue;const L=s.slice(0,i),Rr=s.slice(i),w=(L.length*gini(L)+Rr.length*gini(Rr))/s.length;if(!best||w<best.w-1e-12)best={f,t:(s[i][f]+s[i-1][f])/2,w,L,R:Rr}}}
  if(!best||best.w>=n.g-1e-12)return n;n.f=best.f;n.t=best.t;n.w=best.w;
  const bl={...b},br={...b};if(best.f==='x'){bl.x1=best.t;br.x0=best.t}else{bl.y1=best.t;br.y0=best.t}
  n.l=build(best.L,d+1,bl,maxD);n.r=build(best.R,d+1,br,maxD);return n}
 const pr=(n,p)=>{while(n.f)n=p[n.f]<n.t?n.l:n.r;return n.p>=.5?1:0};
 function draw(){const c=col(),maxD=val(root,'d'),W=x.W,H=x.H,sx=u=>u*W,sy=v=>(1-v)*H;x.clearRect(0,0,W,H);
  const T=build(TR,0,{x0:0,x1:1,y0:0,y1:1},maxD);let leaves=0;
  const walk=n=>{if(!n.f){leaves++;x.globalAlpha=(1-n.p)*.4;x.fillStyle=c.acc;x.fillRect(sx(n.b.x0),sy(n.b.y1),sx(n.b.x1)-sx(n.b.x0),sy(n.b.y0)-sy(n.b.y1));x.globalAlpha=n.p*.4;x.fillStyle=c.org;x.fillRect(sx(n.b.x0),sy(n.b.y1),sx(n.b.x1)-sx(n.b.x0),sy(n.b.y0)-sy(n.b.y1));x.globalAlpha=1;return}
   const b=n.b,wd=Math.max(1,4.2-n.d*.7);if(n.f==='x')line(x,sx(n.t),sy(b.y1),sx(n.t),sy(b.y0),c.txt,wd);else line(x,sx(b.x0),sy(n.t),sx(b.x1),sy(n.t),c.txt,wd);walk(n.l);walk(n.r)};walk(T);
  TR.forEach(q=>dot(x,sx(q.x),sy(q.y),5,q.c?c.org:c.acc));
  if(root.querySelector('#te').checked)TE.forEach(q=>{x.beginPath();x.rect(sx(q.x)-4,sy(q.y)-4,8,8);x.globalAlpha=.35;x.fillStyle=q.c?c.org:c.acc;x.fill();x.globalAlpha=1;x.strokeStyle=q.c?c.org:c.acc;x.lineWidth=2;x.stroke()});
  const acc=P=>P.filter(q=>pr(T,q)===q.c).length/P.length;
  read(root,`<span>${T.f?`root cut: ${T.f==='x'?'x₁':'x₂'} ≤ ${T.t.toFixed(2)} · weighted Gini ${T.g.toFixed(2)} → ${T.w.toFixed(2)}`:'no useful cut'}</span><span>${leaves} leaf regions</span><span class="c-acc">train accuracy ${(acc(TR)*100).toFixed(0)}%</span><span class="c-red">unseen accuracy ${(acc(TE)*100).toFixed(0)}%</span>`)}
 bind(root,draw);root.querySelector('#ds').onchange=()=>{mk();draw()};root.querySelector('#new').onclick=()=>{seed++;mk();draw()};root.querySelector('#te').onchange=draw;mk();reg(draw);draw()}},

ensemble:{html:`<div class="lab"><h3>Lab · One tree, a random forest, or boosting</h3><p class="hint">Same 40 noisy points (<b class="c-org">orange</b>), hidden truth dashed. <b>Single tree</b>: right-hand plot shows error against depth. <b>Random forest</b>: many deep trees, each fitted to a random resample, then <i>averaged</i> (a few individual trees are drawn faintly). <b>Gradient boosting</b>: many shallow trees, each fitted to the <i>remaining error</i> of the sum so far; the red stems are those remaining errors. Right-hand plot: error against the number of trees — forests settle, boosting eventually overfits unless you stop.</p><canvas></canvas>
<div class="ctl"><label>method <select id="mode"><option value="single">single tree</option><option value="rf">random forest</option><option value="gb">gradient boosting</option></select></label>${slider('M','number of trees',1,100,1,30)}${slider('d','tree depth',1,10,1,4)}${slider('lr','learning rate (boosting)',.05,1,.05,.3)}<button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,340);let seed=2,D,C=null;
 const f0=u=>Math.sin(2*Math.PI*u),G=[...Array(101).keys()].map(i=>i/100);
 const gen=()=>{const r=rng(seed*77+1),set=(m,j)=>{const xs=[],ys=[];for(let i=0;i<m;i++){const u=j?(i+r())/m:r();xs.push(u);ys.push(f0(u)+.3*gauss(r))}return[xs,ys]};D={tr:set(40,1),te:set(200)};C=null};
 function regTree(xs,ys,maxD){const idx=xs.map((_,i)=>i).sort((a,b)=>xs[a]-xs[b]),X=idx.map(i=>xs[i]),Y=idx.map(i=>ys[i]);
  const bd=(lo,hi,d)=>{const n=hi-lo;let tot=0,tsq=0;for(let i=lo;i<hi;i++){tot+=Y[i];tsq+=Y[i]*Y[i]}const mean=tot/n;if(d>=maxD||n<2)return{v:mean};
   let best=null,sl=0,sq=0;for(let i=lo;i<hi-1;i++){sl+=Y[i];sq+=Y[i]*Y[i];if(X[i]===X[i+1])continue;const nl=i-lo+1,nr=n-nl,sse=(sq-sl*sl/nl)+((tsq-sq)-(tot-sl)**2/nr);if(!best||sse<best.sse)best={sse,i,t:(X[i]+X[i+1])/2}}
   if(!best)return{v:mean};return{t:best.t,l:bd(lo,best.i+1,d+1),r:bd(best.i+1,hi,d+1)}};
  const root=bd(0,X.length,0);return u=>{let n=root;while(n.t!==undefined)n=u<n.t?n.l:n.r;return n.v}}
 const em=(f,S)=>S[0].reduce((a,u,i)=>a+(f(u)-S[1][i])**2,0)/S[0].length;
 function compute(){const mode=root.querySelector('#mode').value,d=val(root,'d'),lr=val(root,'lr'),[xs,ys]=D.tr;
  if(mode==='single'){C={mode,err:[...Array(10).keys()].map(k=>{const t=regTree(xs,ys,k+1);return[em(t,D.tr),em(t,D.te)]}),fit:regTree(xs,ys,d)};return}
  const N=100,trees=[];const mean=ys.reduce((a,b)=>a+b,0)/ys.length;const err=[],gp=[];let Fg=G.map(()=>mean),Ft=D.te[0].map(()=>mean),Fx=xs.map(()=>mean);
  if(mode==='rf'){const sg=G.map(()=>0),st=D.te[0].map(()=>0),sx=xs.map(()=>0);
   for(let m=0;m<N;m++){const r=rng(m*17+seed*5+3),bx=[],by=[];for(let i=0;i<xs.length;i++){const k=Math.floor(r()*xs.length);bx.push(xs[k]);by.push(ys[k])}
    const t=regTree(bx,by,d);trees.push(t);G.forEach((u,i)=>sg[i]+=t(u));D.te[0].forEach((u,i)=>st[i]+=t(u));xs.forEach((u,i)=>sx[i]+=t(u));
    gp.push(sg.map(v=>v/(m+1)));err.push([xs.reduce((a,u,i)=>a+(sx[i]/(m+1)-ys[i])**2,0)/xs.length,D.te[0].reduce((a,u,i)=>a+(st[i]/(m+1)-D.te[1][i])**2,0)/200])}
   C={mode,trees,gp,err};return}
  for(let m=0;m<N;m++){const res=ys.map((y,i)=>y-Fx[i]),t=regTree(xs,res,d);trees.push(t);
   G.forEach((u,i)=>Fg[i]+=lr*t(u));D.te[0].forEach((u,i)=>Ft[i]+=lr*t(u));xs.forEach((u,i)=>Fx[i]+=lr*t(u));
   gp.push([...Fg]);err.push([xs.reduce((a,u,i)=>a+(Fx[i]-ys[i])**2,0)/xs.length,D.te[0].reduce((a,u,i)=>a+(Ft[i]-D.te[1][i])**2,0)/200]);
}
  C={mode,trees,gp,err};
  // residual stems need the prediction at each training point for every M: recompute cheaply
  const Fm=[xs.map(()=>mean)];for(let m=0;m<N;m++)Fm.push(Fm[m].map((v,i)=>v+lr*trees[m](xs[i])));C.Fm=Fm}
 function draw(){const c=col(),mode=root.querySelector('#mode').value,M=val(root,'M'),d=val(root,'d');if(!C||C.mode!==mode)compute();x.clearRect(0,0,x.W,x.H);
  const px=u=>30+u*430,py=v=>170-v*62;line(x,30,py(0),460,py(0),c.axis);line(x,30,20,30,320,c.axis);
  x.beginPath();G.forEach((u,i)=>i?x.lineTo(px(u),py(f0(u))):x.moveTo(px(u),py(f0(u))));x.strokeStyle=c.mut;x.setLineDash([5,5]);x.lineWidth=1.5;x.stroke();x.setLineDash([]);
  const curve=(arr,color,wd,a=1)=>{x.globalAlpha=a;x.beginPath();G.forEach((u,i)=>i?x.lineTo(px(u),py(arr[i])):x.moveTo(px(u),py(arr[i])));x.strokeStyle=color;x.lineWidth=wd;x.stroke();x.globalAlpha=1};
  let trE,teE;
  if(mode==='single'){curve(G.map(C.fit),c.acc,3);trE=C.err[d-1][0];teE=C.err[d-1][1]}
  else{if(mode==='rf')for(let m=0;m<Math.min(M,12);m++)curve(G.map(C.trees[m]),c.pur,1.2,.35);
   if(mode==='gb')D.tr[0].forEach((u,i)=>line(x,px(u),py(D.tr[1][i]),px(u),py(C.Fm[M][i]),c.red,1.2));
   curve(C.gp[M-1],c.acc,3.2);trE=C.err[M-1][0];teE=C.err[M-1][1]}
  D.tr[0].forEach((u,i)=>dot(x,px(u),py(D.tr[1][i]),4.5,c.org));
  // error panel
  const ox=520,oy=300,w=220,h=240,K=mode==='single'?10:100,ex=k=>ox+(k-1)/(K-1)*w,ey=v=>oy-clip(v,0,.3)/.3*h;
  line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-h,c.axis);line(x,ox,ey(.09),ox+w,ey(.09),c.mut,1,[4,4]);txt(x,'noise floor',ox+w-70,ey(.09)-5,c.mut,'11px sans-serif');
  [[0,c.org,'train error'],[1,c.red,'test error']].forEach(([j,color,nm])=>{x.beginPath();C.err.forEach((e,i)=>{const X=ex(i+1);i?x.lineTo(X,ey(e[j])):x.moveTo(X,ey(e[j]))});x.strokeStyle=color;x.lineWidth=2.4;x.stroke();txt(x,nm,ox+8,j?oy-h+14:oy-h+30,color,'12px sans-serif')});
  const cur=mode==='single'?d:M;dot(x,ex(cur),ey(trE),5,c.org);dot(x,ex(cur),ey(teE),5,c.red);line(x,ex(cur),oy,ex(cur),oy-h,c.axis,1,[3,3]);
  txt(x,mode==='single'?'tree depth →':'number of trees →',ox+w-100,oy+16,c.mut,'12px sans-serif');
  read(root,`<span>${mode==='single'?'1 tree, depth '+d:M+' trees, depth '+d+(mode==='gb'?', learning rate '+val(root,'lr'):'')}</span><span class="c-org">train MSE ${trE.toFixed(3)}</span><span class="c-red">test MSE ${teE.toFixed(3)}</span><span>noise floor 0.09</span>`)}
 const rd=()=>{C=null;draw()};
 // number of trees only changes what is read from the 100 trees built, so it never triggers a rebuild
 const wire=()=>{bind(root,rd);const m=root.querySelector('#M');m.oninput=()=>{root.querySelector('#Mv').textContent=m.value;draw()}};
 const setDefaults=()=>{const S={single:[1,4],rf:[30,8],gb:[30,2]}[root.querySelector('#mode').value];root.querySelector('#M').value=S[0];root.querySelector('#d').value=S[1];wire()};
 root.querySelector('#mode').onchange=()=>{setDefaults();rd()};root.querySelector('#new').onclick=()=>{seed++;gen();draw()};
 gen();setDefaults();reg(draw);draw()}},

kmeans:{html:`<div class="lab"><h3>Lab · k-means, one step at a time</h3><p class="hint">k-means has no labels. It repeats two moves: <b>assign</b> every point to its nearest centre, then <b>update</b> each centre to the mean of its points. Press <b>Next step</b> and watch. The shading shows which centre owns each part of the plane. Re-initialise a few times (without k-means++) — some starting positions end in a worse answer. On "rings" the method fails by design: its clusters can only be round blobs. Right: total squared distance (inertia) as a function of k, the "elbow" plot.</p><canvas></canvas>
<div class="ctl">${slider('k','k (clusters)',1,8,1,4)}<label>data <select id="ds"><option value="blobs">4 blobs</option><option value="uneven">uneven blobs</option><option value="rings">two rings</option></select></label><label><input type="checkbox" id="pp"> k-means++ start</label></div>
<div class="ctl"><button id="next">Next step</button><button class="ghost" id="run">Run to the end</button><button class="ghost" id="init">Re-initialise</button><button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,380);let seed=3,pts=[],C=[],A=null,old=null,phase='init',iter=0,conv=false,elbow=[],tm=null,dseed=1;
 const gen=()=>{const r=rng(dseed*37+5),k=root.querySelector('#ds').value;pts=[];
  if(k==='blobs'){[[2.5,2.5],[7.5,2.8],[3,6.8],[7.5,6.5]].forEach(([a,b])=>{for(let i=0;i<40;i++)pts.push([a+.75*gauss(r),b+.75*gauss(r)])})}
  else if(k==='uneven'){[[2.5,3,70,.6],[7,3,25,1.1],[5,6.8,50,.7]].forEach(([a,b,n,sd])=>{for(let i=0;i<n;i++)pts.push([a+sd*gauss(r),b+sd*gauss(r)])})}
  else{for(let i=0;i<150;i++){const t=2*Math.PI*r(),rad=i%2?1.4:3.6;pts.push([5+rad*Math.cos(t)+.18*gauss(r),4.2+rad*Math.sin(t)+.18*gauss(r)])}}
  pts=pts.map(p=>[clip(p[0],.1,9.9),clip(p[1],.1,8.4)]);
  elbow=[];for(let kk=1;kk<=8;kk++){let best=1e9;for(let s=0;s<6;s++){const q=lloyd(kk,rng(s*11+kk*3+1));best=Math.min(best,q)}elbow.push(best)}};
 const d2=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2,near=(p,Cs)=>{let b=0,bd=1e9;Cs.forEach((c,i)=>{const d=d2(p,c);if(d<bd){bd=d;b=i}});return b};
 function lloyd(k,r){let Cs=seedC(k,r,true);for(let it=0;it<40;it++){const a=pts.map(p=>near(p,Cs)),N=Cs.map((c,j)=>{const m=pts.filter((_,i)=>a[i]===j);return m.length?[m.reduce((s,p)=>s+p[0],0)/m.length,m.reduce((s,p)=>s+p[1],0)/m.length]:c});if(N.every((c,j)=>d2(c,Cs[j])<1e-12))break;Cs=N}
  return pts.reduce((s,p)=>s+d2(p,Cs[near(p,Cs)]),0)}
 function seedC(k,r,pp){const Cs=[pts[Math.floor(r()*pts.length)]];
  while(Cs.length<k){if(pp){const d=pts.map(p=>Math.min(...Cs.map(c=>d2(p,c)))),tot=d.reduce((a,b)=>a+b,0);let u=r()*tot,i=0;while(i<d.length-1&&u>d[i]){u-=d[i];i++}Cs.push(pts[i])}else{const q=pts[Math.floor(r()*pts.length)];if(!Cs.includes(q))Cs.push(q)}}return Cs.map(c=>[...c])}
 function reinit(){clearInterval(tm);const k=val(root,'k');C=seedC(k,rng(seed*91+7),root.querySelector('#pp').checked);A=null;old=null;phase='init';iter=0;conv=false;draw()}
 function step(){if(conv)return;if(phase==='init'||phase==='updated'){A=pts.map(p=>near(p,C));phase='assigned';old=null}
  else{old=C.map(c=>[...c]);C=C.map((c,j)=>{const m=pts.filter((_,i)=>A[i]===j);return m.length?[m.reduce((s,p)=>s+p[0],0)/m.length,m.reduce((s,p)=>s+p[1],0)/m.length]:c});phase='updated';iter++;
   if(C.every((c,j)=>d2(c,old[j])<1e-10))conv=true}draw()}
 function draw(){const c=col(),cs=clusterCols(c),k=C.length,U=45,X0=15,Y0=365;x.clearRect(0,0,x.W,x.H);
  const sx=u=>X0+u*U,sy=v=>Y0-v*U;
  for(let px=X0;px<X0+10*U;px+=9)for(let py=Y0-8.5*U;py<Y0;py+=9){const j=near([(px+4-X0)/U,(Y0-py-4)/U],C);x.globalAlpha=.13;x.fillStyle=cs[j];x.fillRect(px,py,9,9)}x.globalAlpha=1;
  pts.forEach((p,i)=>dot(x,sx(p[0]),sy(p[1]),4.2,A?cs[A[i]]:c.mut));
  C.forEach((m,j)=>{if(old)line(x,sx(old[j][0]),sy(old[j][1]),sx(m[0]),sy(m[1]),c.txt,1.5,[3,3]);x.beginPath();x.arc(sx(m[0]),sy(m[1]),10,0,7);x.fillStyle=cs[j];x.fill();x.strokeStyle=c.txt;x.lineWidth=2.5;x.stroke()});
  const inertia=A?pts.reduce((s,p,i)=>s+d2(p,C[A[i]]),0):null;
  // elbow panel
  const ox=520,oy=330,w=210,h=250,ex=kk=>ox+(kk-1)/7*w,ev=v=>oy-v/Math.max(...elbow)*h;
  line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-h,c.axis);txt(x,'inertia vs k',ox,oy-h-10,c.mut,'12px sans-serif');
  x.beginPath();elbow.forEach((v,i)=>i?x.lineTo(ex(i+1),ev(v)):x.moveTo(ex(i+1),ev(v)));x.strokeStyle=c.acc;x.lineWidth=2.5;x.stroke();
  elbow.forEach((v,i)=>{dot(x,ex(i+1),ev(v),i+1===k?7:3.5,i+1===k?c.red:c.acc);txt(x,String(i+1),ex(i+1)-3,oy+16,c.mut,'11px sans-serif')});
  const msg=phase==='init'?'centres placed — press Next step to assign points':phase==='assigned'?'points assigned to the nearest centre — next: move each centre to its group mean':conv?'converged: assignments no longer change':'centres moved — next: reassign points';
  read(root,`<span>iteration ${iter}</span><span class="c-red">${inertia===null?'inertia: –':'inertia now ≈ '+inertia.toFixed(1)}</span><span>best inertia over 6 restarts at k=${k}: ${elbow[k-1].toFixed(1)}</span><span>${msg}</span>`)}
 root.querySelector('#k').oninput=()=>{root.querySelector('#kv').textContent=root.querySelector('#k').value;reinit()};root.querySelector('#kv').textContent=val(root,'k');
 root.querySelector('#next').onclick=step;
 root.querySelector('#run').onclick=()=>{clearInterval(tm);tm=setInterval(()=>{step();if(conv)clearInterval(tm)},450)};
 root.querySelector('#init').onclick=()=>{seed++;reinit()};
 root.querySelector('#new').onclick=()=>{dseed++;gen();reinit()};root.querySelector('#ds').onchange=()=>{gen();reinit()};root.querySelector('#pp').onchange=reinit;
 gen();reg(draw);reinit()}},

pca:{html:`<div class="lab"><h3>Lab · PCA: find the direction with the most spread</h3><p class="hint">A cloud of 60 points in two dimensions. Turn the line. Each point is dropped onto the line (dashed segments) — its <b class="c-acc">shadow</b> is all that survives if you squash the data to one number. The <b>variance of the shadows</b> measures how much information is kept; the dashed distances are what is lost. Right: kept variance as a function of the angle. The best angle is <b>principal component 1</b>; the worst is perpendicular to it (PC2). Kept + lost is always the same total.</p><canvas></canvas>
<div class="ctl">${slider('a','line angle θ (degrees)',0,180,1,100)}<button class="ghost" id="p1">Snap to PC1</button><button class="ghost" id="p2">Snap to PC2</button><label><input type="checkbox" id="err" checked> show what is lost</label></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,370),r=rng(12),n=60;
 let P=Array.from({length:n},()=>{const a=1.7*gauss(r),b=.55*gauss(r),t=.61;return[a*Math.cos(t)-b*Math.sin(t),a*Math.sin(t)+b*Math.cos(t)]});
 const mx=P.reduce((s,p)=>s+p[0],0)/n,my=P.reduce((s,p)=>s+p[1],0)/n;P=P.map(p=>[p[0]-mx,p[1]-my]);
 const sxx=P.reduce((s,p)=>s+p[0]*p[0],0)/(n-1),syy=P.reduce((s,p)=>s+p[1]*p[1],0)/(n-1),sxy=P.reduce((s,p)=>s+p[0]*p[1],0)/(n-1);
 const tr=sxx+syy,dd=Math.sqrt(((sxx-syy)/2)**2+sxy**2),l1=tr/2+dd,l2=tr/2-dd,t1=.5*Math.atan2(2*sxy,sxx-syy);
 const vAt=th=>sxx*Math.cos(th)**2+2*sxy*Math.sin(th)*Math.cos(th)+syy*Math.sin(th)**2;
 const set=deg=>{root.querySelector('#a').value=deg;root.querySelector('#av').textContent=Math.round(deg);draw()};
 function draw(){const c=col(),deg=val(root,'a'),th=deg*Math.PI/180,U=48,O=[225,185];x.clearRect(0,0,x.W,x.H);
  const sx=u=>O[0]+u*U,sy=v=>O[1]-v*U,ux=Math.cos(th),uy=Math.sin(th);
  line(x,0,O[1],450,O[1],c.grid);line(x,O[0],0,O[0],370,c.grid);
  line(x,sx(-5.4*ux),sy(-5.4*uy),sx(5.4*ux),sy(5.4*uy),c.txt,2);
  const show=root.querySelector('#err').checked;
  P.forEach(p=>{const s=p[0]*ux+p[1]*uy,qx=s*ux,qy=s*uy;if(show)line(x,sx(p[0]),sy(p[1]),sx(qx),sy(qy),c.red,1.2,[3,3]);dot(x,sx(p[0]),sy(p[1]),4.2,c.org);dot(x,sx(qx),sy(qy),3.5,c.acc)});
  const v=vAt(th),lost=tr-v;
  // right panel: kept variance vs angle
  const ox=490,oy=320,w=240,h=250,ex=d=>ox+d/180*w,ey=val=>oy-val/(l1*1.1)*h;
  line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-h,c.axis);txt(x,'kept variance vs θ',ox,oy-h-12,c.mut,'12px sans-serif');
  x.beginPath();for(let d=0;d<=180;d+=2)d?x.lineTo(ex(d),ey(vAt(d*Math.PI/180))):x.moveTo(ex(d),ey(vAt(0)));x.strokeStyle=c.acc;x.lineWidth=2.5;x.stroke();
  [0,45,90,135,180].forEach(d=>txt(x,d+'°',ex(d)-8,oy+16,c.mut,'11px sans-serif'));
  const d1=((t1*180/Math.PI)%180+180)%180,d2=(d1+90)%180;[[d1,'PC1',c.grn],[d2,'PC2',c.red]].forEach(([d,nm,col2])=>{line(x,ex(d),oy,ex(d),oy-h,col2,1,[3,3]);txt(x,nm,ex(d)+4,oy-h+12,col2,'bold 12px sans-serif')});
  dot(x,ex(deg),ey(v),6,c.txt);
  // PC axes
  [[l1,t1,c.grn],[l2,t1+Math.PI/2,c.red]].forEach(([l,t,col2])=>{const L=Math.sqrt(l)*1.6;arrow(x,O[0],O[1],sx(L*Math.cos(t)),sy(L*Math.sin(t)),col2,2)});
  read(root,`<span class="c-acc">variance kept ${v.toFixed(2)} (${(v/tr*100).toFixed(0)}%)</span><span class="c-red">variance lost ${lost.toFixed(2)}</span><span>total ${tr.toFixed(2)} (never changes)</span><span class="c-grn">PC1: ${d1.toFixed(0)}° keeps ${(l1/tr*100).toFixed(0)}%</span><span>PC2: ${d2.toFixed(0)}° keeps ${(l2/tr*100).toFixed(0)}%</span>`)}
 bind(root,draw);root.querySelector('#p1').onclick=()=>set(((t1*180/Math.PI)%180+180)%180);root.querySelector('#p2').onclick=()=>set((((t1*180/Math.PI)+90)%180+180)%180);
 root.querySelector('#err').onchange=draw;reg(draw);draw()}},

pca3d:{html:`<div class="lab"><h3>Lab · PCA in 3-D: flatten a cloud onto its best plane</h3><p class="hint">150 points in three dimensions that mostly lie near a tilted sheet. PCA finds three perpendicular axes ordered by how much the points spread along them: <b class="c-grn">PC1</b> (most), <b class="c-org">PC2</b>, <b class="c-pur">PC3</b> (least). The translucent sheet is the PC1–PC2 plane. Drag to rotate, scroll to zoom. Slide <b>flatten</b> to slide every point along PC3 (or PC2 too) onto the sheet (or the line) — the short dashed segments are the information thrown away. Then "look down PC3" to see the 2-D picture PCA would hand to the next model.</p><div class="three"></div>
<div class="ctl">${slider('t','flatten',0,1,.01,0)}<label>project onto <select id="mode"><option value="plane">PC1–PC2 plane (3 → 2 numbers)</option><option value="line">PC1 line (3 → 1 number)</option></select></label><button class="ghost" id="top">Look down PC3</button><button class="ghost" id="rst">Reset view</button></div><div class="read"></div></div>`,
init(root,reg){Promise.all([import('three'),import('three/addons/controls/OrbitControls.js'),import('../assets/three-lab.js')]).then(([THREE,{OrbitControls},{palette}])=>{
 const host=root.querySelector('.three'),r=rng(21),n=150;
 const nrm=v=>{const l=Math.hypot(...v);return v.map(a=>a/l)},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
 const e1=nrm([.8,.25,.5]),tmp=nrm([0,1,.2]),dp=tmp[0]*e1[0]+tmp[1]*e1[1]+tmp[2]*e1[2],e2=nrm(tmp.map((a,i)=>a-dp*e1[i])),e3=cross(e1,e2);
 let P=Array.from({length:n},()=>{const a=2.5*gauss(r),b=1.3*gauss(r),c=.4*gauss(r);return[0,1,2].map(i=>a*e1[i]+b*e2[i]+c*e3[i])});
 const mu=[0,1,2].map(i=>P.reduce((s,p)=>s+p[i],0)/n);P=P.map(p=>p.map((v,i)=>v-mu[i]));
 const S=[0,1,2].map(i=>[0,1,2].map(j=>P.reduce((s,p)=>s+p[i]*p[j],0)/(n-1)));
 const eig=(()=>{const A=S.map(q=>[...q]),V=[[1,0,0],[0,1,0],[0,0,1]];
  for(let sw=0;sw<40;sw++){let off=0;for(let i=0;i<3;i++)for(let j=i+1;j<3;j++)off+=A[i][j]**2;if(off<1e-18)break;
   for(let p=0;p<2;p++)for(let q=p+1;q<3;q++){if(Math.abs(A[p][q])<1e-16)continue;const th=(A[q][q]-A[p][p])/(2*A[p][q]),t=Math.sign(th||1)/(Math.abs(th)+Math.sqrt(th*th+1)),cc=1/Math.sqrt(t*t+1),ss=t*cc;
    for(let k=0;k<3;k++){const a=A[k][p],b=A[k][q];A[k][p]=cc*a-ss*b;A[k][q]=ss*a+cc*b}
    for(let k=0;k<3;k++){const a=A[p][k],b=A[q][k];A[p][k]=cc*a-ss*b;A[q][k]=ss*a+cc*b}
    for(let k=0;k<3;k++){const a=V[k][p],b=V[k][q];V[k][p]=cc*a-ss*b;V[k][q]=ss*a+cc*b}}}
  const ev=[A[0][0],A[1][1],A[2][2]],o=[0,1,2].sort((a,b)=>ev[b]-ev[a]);return{vals:o.map(i=>ev[i]),vecs:o.map(i=>[V[0][i],V[1][i],V[2][i]])}})();
 const tot=eig.vals.reduce((a,b)=>a+b,0),[u1,u2,u3]=eig.vecs;
 const dotp=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 const W=host.clientWidth||860,H=host.clientHeight||460;
 const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));renderer.setSize(W,H);host.appendChild(renderer.domElement);
 const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(40,W/H,.1,200),V3=(a)=>new THREE.Vector3(...a);
 const home=()=>{camera.position.set(...[0,1,2].map(k=>12*u3[k]+9.5*u1[k]+6*u2[k]));controls.target.set(0,0,0);camera.up.set(0,1,0)};
 const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.08;controls.minDistance=4;controls.maxDistance=40;home();
 scene.add(new THREE.HemisphereLight(0xffffff,0x888888,1.2));const sun=new THREE.DirectionalLight(0xffffff,1);sun.position.set(6,10,5);scene.add(sun);
 const pal=palette();
 const inst=new THREE.InstancedMesh(new THREE.SphereGeometry(.1,14,10),new THREE.MeshStandardMaterial({roughness:.4}),n);scene.add(inst);
 const lg=new THREE.BufferGeometry();lg.setAttribute('position',new THREE.BufferAttribute(new Float32Array(n*6),3));
 const segs=new THREE.LineSegments(lg,new THREE.LineBasicMaterial({color:pal.red,transparent:true,opacity:.55}));segs.frustumCulled=false;scene.add(segs);
 const plane=new THREE.Mesh(new THREE.PlaneGeometry(9,9),new THREE.MeshBasicMaterial({color:pal.acc,transparent:true,opacity:.13,side:THREE.DoubleSide,depthWrite:false}));
 const bm=new THREE.Matrix4().makeBasis(V3(u1),V3(u2),V3(u3));plane.setRotationFromMatrix(bm);scene.add(plane);
 const edge=new THREE.LineSegments(new THREE.EdgesGeometry(plane.geometry),new THREE.LineBasicMaterial({color:pal.acc,transparent:true,opacity:.5}));edge.setRotationFromMatrix(bm);scene.add(edge);
 const axes=[[u1,eig.vals[0],'grn','PC1'],[u2,eig.vals[1],'org','PC2'],[u3,eig.vals[2],'pur','PC3']].map(([u,l,ck,nm])=>{
  const g=new THREE.Group(),L=2.4*Math.sqrt(l)+.8,m=new THREE.MeshStandardMaterial({color:pal[ck],depthTest:false,transparent:true,roughness:.4}),sh=new THREE.Mesh(new THREE.CylinderGeometry(.04,.04,L,10),m),hd=new THREE.Mesh(new THREE.ConeGeometry(.16,.4,16),m);
  sh.position.y=L/2;hd.position.y=L+.2;sh.renderOrder=hd.renderOrder=6;g.add(sh,hd);g.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),V3(u));scene.add(g);
  const cvs=document.createElement('canvas');cvs.width=256;cvs.height=64;const tex=new THREE.CanvasTexture(cvs),sp=new THREE.Sprite(new THREE.SpriteMaterial({map:tex,transparent:true,depthTest:false}));sp.scale.set(2.4,.6,1);sp.renderOrder=7;sp.position.copy(V3(u).multiplyScalar(L+.7));scene.add(sp);
  const paint=()=>{const c2=cvs.getContext('2d');c2.clearRect(0,0,256,64);c2.font='bold 30px sans-serif';c2.fillStyle=palette()[ck];c2.textAlign='center';c2.fillText(nm+' · '+(l/tot*100).toFixed(0)+'%',128,42);tex.needsUpdate=true};paint();
  return{m,paint,ck}});
 const colorPts=()=>{inst.material.color.set(palette().org)};
 const M4=new THREE.Matrix4(),pa=lg.attributes.position;
 function place(){const t=val(root,'t'),line1=root.querySelector('#mode').value==='line';
  P.forEach((p,i)=>{const a=dotp(p,u1),b=dotp(p,u2),c=dotp(p,u3),bb=line1?b*(1-t):b,cc=c*(1-t),q=[0,1,2].map(k=>a*u1[k]+bb*u2[k]+cc*u3[k]);
   M4.setPosition(q[0],q[1],q[2]);inst.setMatrixAt(i,M4);pa.setXYZ(i*2,p[0],p[1],p[2]);pa.setXYZ(i*2+1,q[0],q[1],q[2])});
  inst.instanceMatrix.needsUpdate=true;pa.needsUpdate=true;segs.visible=t>0;
  const kept=line1?eig.vals[0]:eig.vals[0]+eig.vals[1];
  read(root,`<span>λ = ${eig.vals.map(v=>v.toFixed(2)).join(' · ')}</span><span class="c-grn">PC1 ${(eig.vals[0]/tot*100).toFixed(0)}%</span><span class="c-org">PC2 ${(eig.vals[1]/tot*100).toFixed(0)}%</span><span class="c-pur">PC3 ${(eig.vals[2]/tot*100).toFixed(0)}%</span><span>${line1?'PC1 alone':'PC1 + PC2'} keeps ${(kept/tot*100).toFixed(1)}% of the variance</span><span>flatten ${(t*100).toFixed(0)}%</span>`)}
 const recolor=()=>{const c=palette();colorPts();segs.material.color.set(c.red);plane.material.color.set(c.acc);edge.material.color.set(c.acc);axes.forEach(a=>{a.m.color.set(c[a.ck]);a.paint()})};
 colorPts();bind(root,place);root.querySelector('#mode').onchange=place;
 root.querySelector('#top').onclick=()=>{camera.position.copy(V3(u3).multiplyScalar(15));camera.up.copy(V3(u2));controls.target.set(0,0,0)};
 root.querySelector('#rst').onclick=home;
 let vis=true;new IntersectionObserver(es=>{vis=es[0].isIntersecting}).observe(host);
 new ResizeObserver(()=>{const w=host.clientWidth,h=host.clientHeight;if(w&&h){renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix()}}).observe(host);
 const tick=()=>{if(!host.isConnected){renderer.dispose();return}requestAnimationFrame(tick);if(!vis)return;controls.update();renderer.render(scene,camera)};tick();
 reg(recolor);place()})}},

metrics:{html:`<div class="lab"><h3>Lab · Confusion matrix, threshold, ROC — and why accuracy lies</h3><p class="hint">A classifier gives each example a score; everything above the <b>threshold</b> is called positive. <b class="c-grn">Positives</b> tend to score higher than <span style="color:var(--mut)"><b>negatives</b></span>, but the two bell curves overlap. Slide the threshold and watch the four outcomes — and every metric — change together. Drop the prevalence to a few percent (the usual situation: fraud, disease, spam) and see accuracy stay glorious while precision collapses. Press <b>Call everyone negative</b> for the laziest model of all.</p><canvas></canvas>
<div class="ctl">${slider('pi','prevalence of positives %',1,50,1,5)}${slider('d','separation d′',.5,4,.1,2)}${slider('t','threshold',-2,7,.05,1.6)}<label>curve <select id="cur"><option value="roc">ROC (TPR vs FPR)</option><option value="pr">precision vs recall</option></select></label><button class="ghost" id="lazy">Call everyone negative</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,370),N=1000;
 const phi=z=>Math.exp(-z*z/2)/Math.sqrt(2*Math.PI);
 function draw(){const c=col(),pi=val(root,'pi')/100,d=val(root,'d'),t=val(root,'t'),cur=root.querySelector('#cur').value;x.clearRect(0,0,x.W,x.H);
  const tpr=1-Phi(t-d),fpr=1-Phi(t),TP=N*pi*tpr,FN=N*pi-TP,FP=N*(1-pi)*fpr,TN=N*(1-pi)-FP;
  const acc=(TP+TN)/N,prec=TP+FP>=.5?TP/(TP+FP):NaN,rec=tpr,f1=2*TP/(2*TP+FP+FN||1),auc=Phi(d/Math.SQRT2);
  // A: score distributions
  const lo=-3.2,hi=8,ax=s=>20+(s-lo)/(hi-lo)*260,base=290,top=60,mxd=Math.max(N*(1-pi)*phi(0),N*pi*phi(0))||1,ay=v=>base-v/mxd*(base-top)*.95;
  const curve=(mu,w,color,from,to,fill)=>{x.beginPath();x.moveTo(ax(from),base);for(let s=from;s<=to+1e-9;s+=.05)x.lineTo(ax(s),ay(w*phi(s-mu)));x.lineTo(ax(to),base);x.closePath();x.globalAlpha=fill;x.fillStyle=color;x.fill();x.globalAlpha=1;x.beginPath();for(let s=from;s<=to+1e-9;s+=.05)s===from?x.moveTo(ax(s),ay(w*phi(s-mu))):x.lineTo(ax(s),ay(w*phi(s-mu)));x.strokeStyle=color;x.lineWidth=2;x.stroke()};
  const neg=c.mut,posc=c.grn;
  curve(0,N*(1-pi),neg,lo,t,.18);curve(0,N*(1-pi),c.red,t,hi,.5);curve(d,N*pi,posc,lo,t,.2);curve(d,N*pi,posc,t,hi,.6);
  line(x,20,base,280,base,c.axis);line(x,ax(t),base-250,ax(t),base+6,c.txt,2);txt(x,'threshold',ax(t)-28,base-254,c.txt,'11px sans-serif');
  txt(x,'score →',230,base+20,c.mut,'11px sans-serif');txt(x,'negatives',ax(-1.6),ay(N*(1-pi)*phi(1.6))-8,c.mut,'bold 12px sans-serif');txt(x,'positives',ax(d)-16,ay(N*pi*phi(0))-8,c.grn,'bold 12px sans-serif');
  txt(x,'red = false alarms · green = caught positives',16,24,c.mut,'11px sans-serif');
  // B: confusion matrix
  const mx=310,my=70,cw=82,ch=72;txt(x,'predicted',mx+cw-24,my-30,c.mut,'bold 11px sans-serif');txt(x,'positive',mx+10,my-10,c.mut,'11px sans-serif');txt(x,'negative',mx+cw+10,my-10,c.mut,'11px sans-serif');
  [['positive',0],['negative',1]].forEach(([s2,i])=>{x.save();x.translate(mx-10,my+ch*(i+.5)+22);x.rotate(-Math.PI/2);txt(x,s2,0,0,c.mut,'11px sans-serif');x.restore()});x.save();x.translate(mx-26,my+ch+10);x.rotate(-Math.PI/2);txt(x,'actual',0,0,c.mut,'bold 11px sans-serif');x.restore();
  [[TP,'TP',c.grn,0,0],[FN,'FN',c.org,1,0],[FP,'FP',c.red,0,1],[TN,'TN',c.mut,1,1]].forEach(([v,nm,color,i,j])=>{x.fillStyle=alpha(color,.2);x.fillRect(mx+i*cw,my+j*ch,cw-4,ch-4);txt(x,nm,mx+i*cw+8,my+j*ch+18,color,'bold 12px sans-serif');txt(x,v<10?v.toFixed(1):Math.round(v)+'',mx+i*cw+8,my+j*ch+48,c.txt,'bold 20px ui-monospace,monospace')});
  txt(x,'out of '+N+' examples',mx,my+2*ch+22,c.mut,'11px sans-serif');
  // C: curve
  const ox=520,oy=310,w=220,ex=u=>ox+u*w,ey=v=>oy-v*w;line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-w,c.axis);
  let pts=[];for(let s=-3.5;s<=d+4;s+=.05){const tp=1-Phi(s-d),fp=1-Phi(s);pts.push(cur==='roc'?[fp,tp]:[tp,(N*pi*tp+N*(1-pi)*fp)>1e-9?N*pi*tp/(N*pi*tp+N*(1-pi)*fp):1])}
  if(cur==='roc'){line(x,ox,oy,ox+w,oy-w,c.mut,1,[4,4]);x.beginPath();x.moveTo(ex(0),ey(0));pts.slice().reverse().forEach(q=>x.lineTo(ex(q[0]),ey(q[1])));x.lineTo(ex(1),ey(0));x.closePath();x.globalAlpha=.13;x.fillStyle=c.acc;x.fill();x.globalAlpha=1}
  else line(x,ox,ey(pi),ox+w,ey(pi),c.mut,1,[4,4]);
  x.beginPath();pts.forEach((q,i)=>i?x.lineTo(ex(q[0]),ey(q[1])):x.moveTo(ex(q[0]),ey(q[1])));x.strokeStyle=c.acc;x.lineWidth=2.5;x.stroke();
  const op=cur==='roc'?[fpr,tpr]:[tpr,isNaN(prec)?1:prec];dot(x,ex(op[0]),ey(op[1]),6,c.red);
  txt(x,cur==='roc'?'false-positive rate →':'recall →',ox+w-100,oy+16,c.mut,'11px sans-serif');txt(x,cur==='roc'?'true-positive rate (recall)':'precision',ox-4,oy-w-8,c.mut,'11px sans-serif');
  txt(x,cur==='roc'?'AUC = '+auc.toFixed(3):'dashed = prevalence '+(pi*100).toFixed(0)+'%',ox+w-125,oy-40,c.acc,'bold 12px sans-serif');
  const f=v=>isNaN(v)?'undefined (nothing flagged)':(v*100).toFixed(1)+'%';
  read(root,`<span class="c-acc">accuracy ${(acc*100).toFixed(1)}%</span><span class="c-red">precision ${f(prec)}</span><span class="c-grn">recall ${(rec*100).toFixed(1)}%</span><span>F1 ${(f1*100).toFixed(1)}%</span><span>FPR ${(fpr*100).toFixed(1)}%</span><span>“always negative” accuracy ${((1-pi)*100).toFixed(1)}%</span><span>precision = TP/(TP+FP) = ${TP.toFixed(1)}/${(TP+FP).toFixed(1)}; accuracy = (TP+TN)/all</span>`)}
 bind(root,draw);root.querySelector('#cur').onchange=draw;root.querySelector('#lazy').onclick=()=>{root.querySelector('#t').value=7;root.querySelector('#tv').textContent='7';draw()};reg(draw);draw()}},

calib:{html:`<div class="lab"><h3>Lab · Calibration: do "80% sure" answers come true 80% of the time?</h3><p class="hint">4,000 cases whose true chance of being positive is known. The model's reported probability is $q=\\sigma(s\\,z/T)$, where $z$ is the true log-odds, <b>s</b> is how over- (s &gt; 1) or under-confident (s &lt; 1) the model is, and <b>T</b> is a "temperature" you divide by afterwards. Left: <b>reliability diagram</b> — bins of reported probability against how often they were really positive; perfect calibration is the diagonal. Right: how many cases fall in each bin. Notice that accuracy and AUC never move: calibration is about whether the <i>numbers</i> can be trusted, not the ranking.</p><canvas></canvas>
<div class="ctl">${slider('s','model confidence s',.3,3,.05,2.2)}${slider('T','temperature T',.5,5,.05,1)}<button class="ghost" id="fix">Fit T on the data</button><button class="ghost" id="rs">Reset T</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,340),N=4000,r=rng(7),Z=[],Y=[];
 for(let i=0;i<N;i++){const z=1.5*gauss(r);Z.push(z);Y.push(r()<sig(z)?1:0)}
 const acc=Z.reduce((a,z,i)=>a+((z>0?1:0)===Y[i]),0)/N;
 const auc=(()=>{const o=[...Z.keys()].sort((a,b)=>Z[a]-Z[b]);let rk=0,np=0;o.forEach((i,j)=>{if(Y[i]){rk+=j+1;np++}});return(rk-np*(np+1)/2)/(np*(N-np))})();
 const nll=(s,T)=>{let l=0;for(let i=0;i<N;i++){const q=clip(sig(s*Z[i]/T),1e-9,1-1e-9);l-=Y[i]?Math.log(q):Math.log(1-q)}return l/N};
 function draw(){const c=col(),s=val(root,'s'),T=val(root,'T');x.clearRect(0,0,x.W,x.H);
  const B=10,cnt=Array(B).fill(0),sq=Array(B).fill(0),sy=Array(B).fill(0);let brier=0;
  for(let i=0;i<N;i++){const q=sig(s*Z[i]/T),b=Math.min(B-1,Math.floor(q*B));cnt[b]++;sq[b]+=q;sy[b]+=Y[i];brier+=(q-Y[i])**2}
  let ece=0;cnt.forEach((n,b)=>{if(n)ece+=n/N*Math.abs(sq[b]/n-sy[b]/n)});
  const ox=50,oy=300,w=250,px=u=>ox+u*w,py=v=>oy-v*w;
  line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-w,c.axis);line(x,px(0),py(0),px(1),py(1),c.mut,1.5,[5,4]);
  [0,.5,1].forEach(v=>{txt(x,v+'',px(v)-6,oy+16,c.mut,'11px sans-serif');txt(x,v+'',ox-22,py(v)+4,c.mut,'11px sans-serif')});
  txt(x,'reported probability →',ox+60,oy+34,c.mut,'12px sans-serif');txt(x,'how often it really happened',ox-40,oy-w-12,c.mut,'12px sans-serif');
  const P=[];cnt.forEach((n,b)=>{if(n>0)P.push([sq[b]/n,sy[b]/n,n])});
  P.forEach(p=>line(x,px(p[0]),py(p[0]),px(p[0]),py(p[1]),c.red,2));
  x.beginPath();P.forEach((p,i)=>i?x.lineTo(px(p[0]),py(p[1])):x.moveTo(px(p[0]),py(p[1])));x.strokeStyle=c.acc;x.lineWidth=2.5;x.stroke();
  P.forEach(p=>dot(x,px(p[0]),py(p[1]),3+Math.sqrt(p[2])/6,c.acc));
  txt(x,s>T*1.08?'overconfident: curve sags below the diagonal at the right':s<T/1.08?'underconfident: curve rises above the diagonal at the right':'well calibrated',ox+70,oy-10,c.txt,'12px sans-serif');
  // histogram
  const hx=400,hw=330,mxn=Math.max(...cnt);cnt.forEach((n,b)=>{const bw=hw/B;x.fillStyle=alpha(c.org,.6);x.fillRect(hx+b*bw+2,oy-n/mxn*w,bw-4,n/mxn*w);txt(x,String(n),hx+b*bw+4,oy-n/mxn*w-4,c.mut,'10px sans-serif')});
  line(x,hx,oy,hx+hw,oy,c.axis);txt(x,'reported probability (10 bins) — number of cases',hx,oy+34,c.mut,'12px sans-serif');txt(x,'how many cases land in each bin',hx,oy-w-12,c.mut,'12px sans-serif');
  read(root,`<span class="c-red">ECE ${ece.toFixed(3)} (average gap)</span><span>Brier ${(brier/N).toFixed(3)}</span><span>log-loss ${nll(s,T).toFixed(3)}</span><span class="c-acc">accuracy ${(acc*100).toFixed(1)}% · AUC ${auc.toFixed(3)} — unchanged</span><span>mean confidence in the chosen class ${(Z.reduce((a,z)=>a+Math.max(sig(s*z/T),1-sig(s*z/T)),0)/N*100).toFixed(1)}%</span>`)}
 bind(root,draw);
 root.querySelector('#fix').onclick=()=>{const s=val(root,'s');let bt=1,bl=1e9;for(let T=.5;T<=5;T+=.05){const l=nll(s,T);if(l<bl){bl=l;bt=T}}const e=root.querySelector('#T');e.value=bt.toFixed(2);root.querySelector('#Tv').textContent=(+bt.toFixed(2))+'';draw()};
 root.querySelector('#rs').onclick=()=>{root.querySelector('#T').value=1;root.querySelector('#Tv').textContent='1';draw()};
 reg(draw);draw()}},

biasvar:{html:`<div class="lab"><h3>Lab · Bias and variance, measured</h3><p class="hint">Draw many different training sets from the same world (a wave plus noise), fit the same kind of model to each, and compare. <b class="c-pur">Faint curves</b>: the fit from 25 different training sets. <b class="c-acc">Thick curve</b>: their average. <b>Bias</b> = how far the average sits from the truth (dashed); <b>variance</b> = how much individual fits scatter around that average. Right: the total expected squared error splits into bias² + variance + irreducible noise. Low degree: all fits agree but are wrong (bias). High degree: right on average but each fit is wild (variance).</p><canvas></canvas>
<div class="ctl">${slider('d','polynomial degree',1,12,1,3)}${slider('n','training points',10,40,1,20)}${slider('sg','noise σ',.1,.6,.05,.3)}<button class="ghost" id="new">Draw new training sets</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,350),f0=u=>Math.sin(2*Math.PI*u),G=[...Array(101).keys()].map(i=>i/100),RR=100;let seed=1,cache=null,key='';
 function compute(){const n=val(root,'n'),sg=val(root,'sg'),k=n+'|'+sg+'|'+seed;if(k===key)return;key=k;const r=rng(seed*1009+n),xs=[...Array(n).keys()].map(i=>i/(n-1));
  const ys=Array.from({length:RR},()=>xs.map(u=>f0(u)+sg*gauss(r)));cache={xs,ys,deg:[]};
  for(let d=1;d<=12;d++){const P=ys.map(y=>{const f=polyFit(xs,y,d,1e-10);return G.map(u=>f(u))});
   const mean=G.map((_,j)=>P.reduce((a,p)=>a+p[j],0)/RR),b2=G.reduce((a,u,j)=>a+(mean[j]-f0(u))**2,0)/G.length,v=G.reduce((a,_,j)=>a+P.reduce((s,p)=>s+(p[j]-mean[j])**2,0)/RR,0)/G.length;cache.deg.push({P,mean,b2,v})}}
 function draw(){compute();const c=col(),d=val(root,'d'),sg=val(root,'sg'),q=cache.deg[d-1];x.clearRect(0,0,x.W,x.H);
  const px=u=>30+u*400,py=v=>170-v*62;line(x,30,py(0),430,py(0),c.axis);line(x,30,20,30,320,c.axis);
  x.save();x.beginPath();x.rect(30,10,400,320);x.clip();
  for(let i=0;i<25;i++){x.beginPath();q.P[i].forEach((v,j)=>j?x.lineTo(px(G[j]),py(v)):x.moveTo(px(G[j]),py(v)));x.strokeStyle=c.pur;x.globalAlpha=.3;x.lineWidth=1.3;x.stroke()}x.globalAlpha=1;
  x.beginPath();G.forEach((u,j)=>j?x.lineTo(px(u),py(f0(u))):x.moveTo(px(u),py(f0(u))));x.strokeStyle=c.txt;x.setLineDash([5,5]);x.lineWidth=1.5;x.stroke();x.setLineDash([]);
  x.beginPath();q.mean.forEach((v,j)=>j?x.lineTo(px(G[j]),py(v)):x.moveTo(px(G[j]),py(v)));x.strokeStyle=c.acc;x.lineWidth=3.5;x.stroke();
  cache.xs.forEach((u,i)=>dot(x,px(u),py(cache.ys[0][i]),3.5,c.org));x.restore();
  // stacked bars
  const ox=490,oy=310,w=250,h=250,YM=.5,bw=w/12,ey=v=>Math.min(v,YM)/YM*h;line(x,ox,oy,ox+w,oy,c.axis);line(x,ox,oy,ox,oy-h,c.axis);
  cache.deg.forEach((e,i)=>{const X=ox+i*bw+3,on=i+1===d;let y=oy;[[sg*sg,c.mut],[e.v,c.org],[e.b2,c.red]].forEach(([v,color])=>{const hh=Math.max(0,Math.min(ey(v),oy-h-(y-oy)*-1-0));const top=Math.max(oy-h,y-ey(v));x.globalAlpha=on?1:.55;x.fillStyle=color;x.fillRect(X,top,bw-6,y-top);x.globalAlpha=1;y=top});
   if(e.b2+e.v+sg*sg>YM)txt(x,'▲',X+1,oy-h-3,c.txt,'10px sans-serif');txt(x,String(i+1),X+2,oy+14,on?c.txt:c.mut,on?'bold 11px sans-serif':'11px sans-serif')});
  txt(x,'degree →',ox+w-52,oy+30,c.mut,'11px sans-serif');txt(x,'expected squared error',ox,oy-h-14,c.mut,'12px sans-serif');
  [['bias²',c.red,0],['variance',c.org,1],['noise σ²',c.mut,2]].forEach(([nm,color,i])=>txt(x,'■ '+nm,ox+8+i*78,oy-h+16,color,'12px sans-serif'));
  const tot=q.b2+q.v+sg*sg;
  read(root,`<span class="c-red">bias² ${q.b2.toFixed(3)}</span><span class="c-org">variance ${q.v<10?q.v.toFixed(3):q.v.toFixed(0)}</span><span>noise σ² ${(sg*sg).toFixed(3)}</span><span class="c-acc">expected test error ≈ ${tot<10?tot.toFixed(3):tot.toFixed(0)}</span><span>${q.b2+q.v<.25*sg*sg?'bias and variance are both small: almost all remaining error is noise, which no model can remove':q.b2>q.v*2?'bias-dominated → add capacity':q.v>q.b2*2?'variance-dominated → simplify, regularise or add data':'balanced'}</span>`)}
 bind(root,draw);root.querySelector('#new').onclick=()=>{seed++;draw()};reg(draw);draw()}},

feat:{html:`<div class="lab"><h3>Lab · Feature engineering: give a linear model the right shapes</h3><p class="hint">A logistic regression can only draw straight lines in whatever <i>features</i> you hand it. Left: the model's probability map (teal ↔ amber) in the original plane. Start with only x₁ and x₂ — a straight line cannot separate a ring or an XOR pattern. Then tick an engineered feature (a square, a product, the squared distance from the centre r²) and the same model suddenly draws a curved boundary. Right: the learned weight on each (standardised) feature.</p><canvas></canvas>
<div class="ctl"><label>pattern <select id="ds"><option value="ring">ring inside ring</option><option value="xor">XOR quadrants</option></select></label><label><input type="checkbox" id="f2"> x₁², x₂²</label><label><input type="checkbox" id="fx"> x₁·x₂</label><label><input type="checkbox" id="fr"> r² = x₁²+x₂²</label><button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,400),U=100;let seed=1,TR,TE;
 const gen=(n,salt)=>{const r=rng(seed*53+n+salt*7777),k=root.querySelector('#ds').value,P=[];
  for(let i=0;i<n;i++){const c=i%2;let u,v;if(k==='ring'){const t=2*Math.PI*r(),rad=c?.35+.55*r():1.25+.6*r();u=rad*Math.cos(t);v=rad*Math.sin(t)}else{const sx=r()<.5?-1:1;u=sx*(.2+1.6*r());v=(c?sx:-sx)*(.2+1.6*r())}P.push({u:u+.08*gauss(r),v:v+.08*gauss(r),c})}return P};
 const FN=[['x₁',p=>p.u,1],['x₂',p=>p.v,1],['x₁²',p=>p.u*p.u,'f2'],['x₂²',p=>p.v*p.v,'f2'],['x₁·x₂',p=>p.u*p.v,'fx'],['r²',p=>p.u*p.u+p.v*p.v,'fr']];
 const mk=()=>{TR=gen(200,0);TE=gen(200,1)};
 function draw(){const c=col();x.clearRect(0,0,x.W,x.H);
  const on=FN.filter(f=>f[2]===1||root.querySelector('#'+f[2]).checked),mu=on.map(f=>TR.reduce((s,p)=>s+f[1](p),0)/TR.length),sd=on.map((f,j)=>Math.sqrt(TR.reduce((s,p)=>s+(f[1](p)-mu[j])**2,0)/TR.length)||1);
  const feats=p=>on.map((f,j)=>(f[1](p)-mu[j])/sd[j]),m=logistic(TR.map(feats),TR.map(p=>p.c),{lam:1e-3,lr:.8,it:500});
  const prob=p=>{const F=feats(p);return sig(m.b+F.reduce((s,v,j)=>s+v*m.w[j],0))};
  const O=[200,200];heat(x,c,(px,py)=>prob({u:(px-O[0])/U,v:(O[1]-py)/U}),0,0,400,400,8,.36);
  x.strokeStyle=c.axis;x.lineWidth=1;x.strokeRect(.5,.5,399,399);line(x,0,200,400,200,c.axis);line(x,200,0,200,400,c.axis);
  TR.forEach(p=>{dot(x,O[0]+p.u*U,O[1]-p.v*U,4.2,p.c?c.org:c.acc);});
  const acc=P=>P.filter(p=>(prob(p)>=.5?1:0)===p.c).length/P.length;
  // weights
  const bx=560,mw=Math.max(...m.w.map(Math.abs),1);txt(x,'learned weights',bx-90,28,c.mut,'12px sans-serif');line(x,bx,40,bx,40+on.length*40+4,c.axis);
  on.forEach((f,j)=>{const y=60+j*40,wv=m.w[j],L=wv/mw*110;x.fillStyle=alpha(wv>=0?c.org:c.acc,.75);x.fillRect(Math.min(bx,bx+L),y-10,Math.abs(L),20);txt(x,f[0],bx-72,y+5,c.txt,'13px ui-monospace,monospace');txt(x,wv.toFixed(2),wv>=0?bx+L+6:bx+L-42,y+5,c.mut,'11px sans-serif')});
  read(root,`<span>features: ${on.map(f=>f[0]).join(', ')}</span><span class="c-acc">train accuracy ${(acc(TR)*100).toFixed(1)}%</span><span class="c-red">test accuracy ${(acc(TE)*100).toFixed(1)}%</span><span>chance = 50%</span>`)}
 root.querySelectorAll('input[type=checkbox]').forEach(e=>e.onchange=draw);root.querySelector('#ds').onchange=()=>{mk();draw()};root.querySelector('#new').onclick=()=>{seed++;mk();draw()};mk();reg(draw);draw()}},

cvfolds:{html:`<div class="lab"><h3>Lab · k-fold cross-validation</h3><p class="hint">30 labelled points. Each row is one round of k-fold cross-validation: the <b class="c-org">amber cells</b> are held out as the validation fold, the <b class="c-acc">teal cells</b> train the model (a polynomial of the chosen degree). The bar on the right is that round's validation error. Every point is validated exactly once. The <b>mean</b> of the bars is the cross-validated score; their <b>spread</b> shows how much a single lucky or unlucky split could mislead you.</p><canvas></canvas>
<div class="ctl">${slider('k','folds k',2,10,1,5)}${slider('d','polynomial degree',1,12,1,3)}<button class="ghost" id="shuf">Reshuffle folds</button><button class="ghost" id="new">New data</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,310);let seed=1,D,perm;
 const mk=()=>{const r=rng(seed*29+3),xs=[],ys=[];for(let i=0;i<30;i++){const u=(i+r())/30;xs.push(u);ys.push(Math.sin(2*Math.PI*u)+.3*gauss(r))}D={xs,ys}};
 const shuf=()=>{const r=rng(seed*61+9);perm=[...Array(30).keys()];for(let i=29;i>0;i--){const j=Math.floor(r()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]]}};
 function draw(){const c=col(),k=val(root,'k'),d=val(root,'d');x.clearRect(0,0,x.W,x.H);
  const fold=Array(30);perm.forEach((p,i)=>fold[p]=i%k);const rowH=Math.min(30,240/k),cw=15,ox=64,oy=44,errs=[];
  txt(x,'data points in x-order →',ox,oy-18,c.mut,'12px sans-serif');txt(x,'validation error',540,oy-18,c.mut,'12px sans-serif');
  for(let f=0;f<k;f++){const trx=[],try_=[],vx=[],vy=[];D.xs.forEach((u,i)=>{if(fold[i]===f){vx.push(u);vy.push(D.ys[i])}else{trx.push(u);try_.push(D.ys[i])}});
   const g=polyFit(trx,try_,d,1e-9),e=mse(g,vx,vy);errs.push(e);const y=oy+f*rowH;
   D.xs.forEach((u,i)=>{x.fillStyle=fold[i]===f?c.org:alpha(c.acc,.45);x.fillRect(ox+i*cw,y,cw-2,rowH-4)});
   txt(x,'round '+(f+1),8,y+rowH*.6,c.mut,'11px sans-serif');
   const bw=Math.min(e,.3)/.3*140;x.fillStyle=alpha(c.red,.7);x.fillRect(540,y,bw,rowH-4);txt(x,e.toFixed(3)+(e>.3?' ▸':''),690,y+rowH*.6,c.txt,'11px ui-monospace,monospace')}
  const m=errs.reduce((a,b)=>a+b,0)/k,sd=Math.sqrt(errs.reduce((a,b)=>a+(b-m)**2,0)/k);
  const mx=540+Math.min(m,.3)/.3*140;line(x,mx,oy-4,mx,oy+k*rowH,c.txt,2,[4,3]);
  read(root,`<span class="c-red">CV error (mean of ${k} rounds) ${m.toFixed(3)}</span><span>spread between rounds ± ${sd.toFixed(3)}</span><span>best round ${Math.min(...errs).toFixed(3)} · worst round ${Math.max(...errs).toFixed(3)}</span><span>each round trains on ${30-Math.round(30/k)} points, validates on ${Math.round(30/k)}</span>`)}
 bind(root,draw);root.querySelector('#shuf').onclick=()=>{seed++;shuf();draw()};root.querySelector('#new').onclick=()=>{seed++;mk();shuf();draw()};mk();shuf();reg(draw);draw()}},

};

/* ------------------------------------------------------------------ 0 */
const S0={id:'workflow',title:'The ML workflow in one picture',
 hook:'Before any algorithm: what does "learning from data" mean, and what are the steps every project follows — from a spam filter to a frontier language model?',
 blocks:[
  {h:'Learning from examples instead of writing rules', html:R`
    <p>Ordinary programming: a human writes the rules, the computer applies them. <b>Machine learning</b> flips this: you show the computer many <b>examples</b> of inputs together with the right answers, and it works out the rules itself. Nobody can write down a rule that tells a cat from a dog pixel by pixel, or predicts a flat's price exactly — but with thousands of labelled examples a program can find a rule that works well enough.</p>
    <p>A few words appear in every ML conversation. Learn them once:</p>
    <table><tr><th>word</th><th>meaning</th><th>house-price example</th></tr>
    <tr><td><b>example / row</b></td><td>one item the model learns from or is asked about</td><td>one flat</td></tr>
    <tr><td><b>features</b> $\mathbf{x}$</td><td>the numbers describing an example — the model's input</td><td>area, bedrooms, distance to centre</td></tr>
    <tr><td><b>label / target</b> $y$</td><td>the answer we want predicted</td><td>sale price</td></tr>
    <tr><td><b>model</b> $f$</td><td>a function turning features into a prediction $\hat y=f(\mathbf{x})$ (the hat means "estimated")</td><td>"price = 3,000 × area + 12,000 × bedrooms + …"</td></tr>
    <tr><td><b>parameters</b> (weights)</td><td>the adjustable numbers inside the model</td><td>the 3,000 and 12,000</td></tr>
    <tr><td><b>training</b></td><td>searching for the parameters that make predictions on known examples as good as possible</td><td>fit the weights to past sales</td></tr>
    <tr><td><b>hyper-parameter</b></td><td>a setting you choose <i>before</i> training, which training does not learn</td><td>how complex the model may be</td></tr>
    <tr><td><b>inference</b></td><td>using the trained model on new inputs</td><td>price a flat that is not sold yet</td></tr></table>
    <div class="callout"><b>In LLMs:</b> exactly the same vocabulary. The example is a stretch of text, the "label" is the next token, the model is a Transformer with billions of parameters, and training is the loop from Math for AI section 0. Classical ML is the small-scale version where you can see every moving part.</div>`},
  {h:'The workflow, start to finish', html:R`
    <p>Every project follows the same loop. The order matters — most disasters in practice come from skipping or reordering a step.</p>
    <div class="flow"><div class="st"><b>1 · Frame</b><small>what exactly is predicted, and what is a good score?</small></div><i>→</i><div class="st"><b>2 · Split</b><small>lock away a test set first</small></div><i>→</i><div class="st"><b>3 · Baseline</b><small>a dumb model sets the bar</small></div><i>→</i><div class="st"><b>4 · Features</b><small>turn raw data into useful numbers</small></div></div>
    <div class="flow"><div class="st"><b>5 · Train</b><small>fit the parameters</small></div><i>→</i><div class="st"><b>6 · Validate</b><small>score on held-out data</small></div><i>→</i><div class="st"><b>7 · Diagnose</b><small>read the errors, then go back to 4 or 5</small></div><i>↺</i><div class="st"><b>8 · Test once</b><small>the final, honest number</small></div></div>
    <table><tr><th>step</th><th>question it answers</th><th>covered in</th></tr>
    <tr><td>1 Frame</td><td>Regression (a number) or classification (a category)? Is a wrong "yes" as costly as a wrong "no"?</td><td>sections 1 and 5</td></tr>
    <tr><td>2 Split</td><td>How do I get a score I can believe?</td><td>section 1</td></tr>
    <tr><td>3 Baseline</td><td>Is my fancy model actually better than doing almost nothing?</td><td>this section, section 5</td></tr>
    <tr><td>4 Features</td><td>Does the model see the information in a usable form?</td><td>sections 4 and 6</td></tr>
    <tr><td>5 Train</td><td>Which family of model, and what penalty on its complexity?</td><td>sections 2, 3 and 4</td></tr>
    <tr><td>6 Validate</td><td>Which metric? Over- or under-fitting? Is the gap real or noise?</td><td>sections 5 and 6</td></tr>
    <tr><td>7 Diagnose</td><td>Where does it fail, and is that fixable with data, features or model?</td><td>project at the end</td></tr></table>`},
  {kind:'example', h:'The whole loop in ten lines', html:R`
    <p>A toy dataset of 1,000 examples with 10 features each, a 80/20 split, one model, two scores. Run it, then read what the numbers say.</p>
    ~~~python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=1000, n_features=10, n_informative=4, class_sep=1.5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
print(X.shape, y.shape)
model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
print("train accuracy:", round(model.score(X_tr, y_tr), 3))
print("test  accuracy:", round(model.score(X_te, y_te), 3))
~~~
    ~~~out
(1000, 10) (1000,)
train accuracy: 0.748
test  accuracy: 0.745
~~~
    <p><code>X</code> is a table with 1,000 rows (examples) and 10 columns (features); <code>y</code> holds the 1,000 labels (0 or 1). The model was trained on 800 rows and then scored on 200 rows it had never seen. <b>Accuracy</b> = fraction of predictions that were right. The two numbers are nearly equal — so this model is not memorising its training data. If train accuracy were 100% and test accuracy 70%, you would know it was.</p>`},
  {h:'Going deeper: always build the dumb baseline first', html:R`
    <p>A score means nothing without something to compare with. A <b>baseline</b> is the best you can do with almost no intelligence: always predict the most common class (classification) or the average value (regression). In the project at the end the toy data has 52.8% survivors, so "everyone survives" scores about 53% accuracy; a logistic regression reaches 73%. That <b>gap</b> — about 20 points — is the real value of the model.</p>
    <p>Baselines also catch bugs and false hope. If a sophisticated model barely beats the baseline, the features carry little signal (or something is broken). If a model <i>far</i> beats a sensible baseline on a problem that should be hard, suspect leakage (section 1).</p>
    <div class="callout"><b>In LLMs:</b> the same habit appears as "compare against a strong prompt" or "against the previous model checkpoint". A new fine-tune that cannot beat the plain base model on your own eval set has learned nothing worth shipping.</div>`},
 ],
 terms:[
  ['Feature','One measurable input property of an example (a column of the table).'],
  ['Label / target','The answer to predict for each training example.'],
  ['Parameters','Numbers inside the model that training adjusts.'],
  ['Hyper-parameter','A setting chosen before training (model size, penalty strength…); not learned from the data directly.'],
  ['Baseline','A deliberately simple model that sets the minimum bar to beat.'],
  ['Inference','Running the trained model on new inputs.']],
 takeaways:[
  'ML = learn the rule from (input, answer) examples; everything is features → model → prediction → score.',
  'The loop: frame, split, baseline, features, train, validate, diagnose, then touch the test set once.',
  'A score is only meaningful relative to a baseline and on data the model did not train on.'],
 links:[['MLU-Explain — interactive visual essays on core ML ideas','https://mlu-explain.github.io/'],['Google — Machine Learning Crash Course','https://developers.google.com/machine-learning/crash-course'],['Google — Rules of Machine Learning','https://developers.google.com/machine-learning/guides/rules-of-ml']],
 check:[
  ['In the flat-price example, name the features, the label, and say what training changes.', R`<p>Features: area, bedrooms, distance to centre (the model's input). Label: the sale price. Training changes the <b>parameters</b> (the weights multiplying each feature) so predicted prices on the known sales get closer to the real ones. The features, the label and the model family stay fixed.</p>`],
  ['Why is a hyper-parameter not "learned" in the same way as a parameter?', R`<p>Parameters are tuned automatically by the training algorithm to fit the training data. A hyper-parameter (e.g. how deep a tree may grow) <i>controls</i> that algorithm or the model's capacity, and if you let training pick it on the training data it would always choose the most complex setting (which fits the training set best). So it is chosen by comparing candidates on <b>validation</b> data (section 1).</p>`],
  ['A fraud dataset has 1% fraud. A model scores 99% accuracy. Is it good?', R`<p>Not necessarily: "never fraud" also scores 99%. Compare to that baseline and use metrics that look at the rare class (recall, precision — section 5).</p>`],
  ['A model gets 99.9% test accuracy on a task where the baseline gets 60% and careful humans get 85%. First suspicion?', R`<p>Leakage: some feature contains the answer, or test rows leaked into training (section 1). Results far better than the best known performance deserve suspicion before celebration.</p>`]]};

/* ------------------------------------------------------------------ 1 */
const S1={id:'supervised',title:'Supervised vs unsupervised, splits, leakage',
 hook:'What kind of learning problem is this, and — the question that decides whether your result is real — how do you measure a model without fooling yourself?',
 blocks:[
  {h:'Learning with answers, without answers, and from the data itself', html:R`
    <p>The first question for any problem: <b>do you have the right answers for your training examples?</b></p>
    <table><tr><th>kind</th><th>training data</th><th>goal</th><th>examples</th></tr>
    <tr><td><b>Supervised</b></td><td>inputs <i>and</i> labels $(\mathbf{x},y)$</td><td>predict $y$ for new $\mathbf{x}$</td><td>spam or not, house price, will this customer churn</td></tr>
    <tr><td><b>Unsupervised</b></td><td>inputs only</td><td>find structure: groups, directions of variation, odd points</td><td>customer segments, compressing images, spotting anomalies</td></tr>
    <tr><td><b>Self-supervised</b></td><td>inputs only, but the labels are cut from the inputs themselves</td><td>predict one part of the data from another</td><td>hide a word and predict it; predict the next token</td></tr>
    <tr><td><b>Reinforcement</b></td><td>no labels; a reward signal after actions</td><td>choose actions that maximise total reward</td><td>game playing, tuning a chatbot to human preference</td></tr></table>
    <p>Supervised learning splits further by the <i>type</i> of label. <b>Regression</b>: the label is a number on a scale (price, temperature, minutes of delay). <b>Classification</b>: the label is one of a fixed set of categories (spam / not spam, digit 0–9). A classifier usually outputs a <b>probability</b> per class and then picks the largest — or applies a threshold (section 5).</p>
    <div class="analogy"><b>Picture it:</b> supervised learning is studying from a textbook with an answer key. Unsupervised learning is being handed a box of unlabelled photos and asked to sort them into piles that "feel alike". Self-supervised learning is a fill-in-the-blank exercise you make from any book: cover a word, guess it, check against the page.</div>
    <div class="callout"><b>In LLMs:</b> <i>pre-training</i> is self-supervised (predict the next token; the "label" is the next word of the text itself, so no human labelling is needed — which is what let models train on the internet). <i>Supervised fine-tuning</i> then uses human-written (prompt, answer) pairs. <i>RLHF</i> and its relatives are reinforcement-style: reward human-preferred answers.</div>`},
  {h:'Why a model must be graded on data it has never seen', html:R`
    <p>Imagine a student who memorises last year's exam word for word. Asked the <i>same</i> questions, they score 100%. Asked <i>new</i> questions on the same topic, they flounder. Their 100% said nothing about understanding.</p>
    <p>A flexible model can behave the same way. If it has enough adjustable knobs it can bend itself to pass through every training point, <b>noise included</b>. That is <b>overfitting</b>: low error on the training data, high error on new data. The opposite failure is <b>underfitting</b>: a model too simple to capture the real pattern, so it is bad everywhere.</p>
    <p><b>Worked example.</b> 20 training points, 20 validation points and 200 test points are drawn from $y=\sin(2\pi x)+\text{noise}$ with noise standard deviation 0.3 (variance $0.3^2=0.09$). We fit polynomials of increasing degree (a degree-$d$ polynomial has $d+1$ adjustable coefficients) to the training points and measure <b>MSE</b> (mean squared error = average of $(\hat y-y)^2$) on each set.</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(0)
def make(n):
    x = rng.uniform(0, 1, n)
    return x, np.sin(2*np.pi*x) + rng.normal(0, 0.3, n)
x_tr, y_tr = make(20); x_va, y_va = make(20); x_te, y_te = make(200)
print("degree  train_MSE  val_MSE")
for d in [1, 3, 9, 15]:
    c = np.polyfit(x_tr, y_tr, d)
    mse = lambda x, y: np.mean((np.polyval(c, x) - y)**2)
    print(f"{d:>6}  {mse(x_tr,y_tr):9.3f}  {mse(x_va,y_va):7.3f}")
print("noise floor 0.3^2 =", 0.09)
~~~
    ~~~out
degree  train_MSE  val_MSE
     1      0.332    0.348
     3      0.036    0.137
     9      0.020    0.171
    15      0.012    1.101
noise floor 0.3^2 = 0.09
~~~
    <p>Read the table like a doctor. <b>Degree 1</b>: both errors are high (≈0.33–0.35) — a straight line cannot bend like a sine wave: <i>underfitting</i>. <b>Degree 3</b>: train 0.036, validation 0.137 — a good model. <b>Degree 15</b>: training error is nearly nothing (0.012) but validation error explodes to 1.1 — the curve threads through noise. Note that the training error <i>kept falling</i> all the way and would have told us degree 15 is "best". Only held-out data exposes it. Also note the training error of degree 3 (0.036) is <i>below</i> the noise floor 0.09: a model that beats the noise floor on its own training set has already begun memorising noise.</p>
    <p>Try it yourself below: slide the degree, change the number of training points (fewer points → overfitting arrives sooner), and press New data to see that the shape of the U is robust but its exact bottom moves.</p>`},
  {lab:'overfit'},
  {h:'Three data sets, three jobs', html:R`
    <p>The cure is to split the labelled data once, at the start, into three parts with different jobs. The exam analogy fits well:</p>
    <table><tr><th>set</th><th>analogy</th><th>used for</th><th>how often you may look</th></tr>
    <tr><td><b>Training</b></td><td>practice problems</td><td>fitting the parameters</td><td>constantly (the algorithm does)</td></tr>
    <tr><td><b>Validation</b> (dev)</td><td>mock exam</td><td>choosing between models and hyper-parameters, early stopping, diagnosing</td><td>many times — but every look leaks a little</td></tr>
    <tr><td><b>Test</b></td><td>the real exam</td><td>one final, unbiased estimate of future performance</td><td><b>once</b>, at the very end</td></tr></table>
    <p>Typical proportions are 60/20/20 or 80/10/10; with millions of rows even 98/1/1 gives plenty of validation and test data. The key discipline: <b>the test set must not influence any decision</b> — not the features, not the model, not the hyper-parameters, not even the choice of metric. The moment a decision depends on the test score, it has become a second validation set and you no longer own an honest estimate.</p>
    ~~~python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
X, y = make_classification(n_samples=1000, n_features=10, n_informative=4, weights=[0.8], random_state=0)
# 1) lock away 20% as the test set; 2) split the rest into train and validation
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print("train / val / test sizes:", len(X_train), len(X_val), len(X_test))
print("positive rate in each   :", y_train.mean().round(3), y_val.mean().round(3), y_test.mean().round(3))
~~~
    ~~~out
train / val / test sizes: 600 200 200
positive rate in each   : 0.203 0.205 0.205
~~~
    <p><code>stratify=y</code> keeps the class proportions (here 20% positives) the same in every part — essential when one class is rare, or a small split could contain almost none of it. <code>random_state</code> fixes the shuffle so results are reproducible.</p>
    <p><b>Random shuffling is not always right.</b> The split must imitate how the model will be used:</p>
    <ul><li><b>Time series / anything that predicts the future</b>: train on the past, validate and test on later periods. Shuffling lets the model "peek" at the future.</li>
    <li><b>Grouped data</b> (several rows per patient, per user, per document): keep every group entirely in one split, otherwise the model recognises the person instead of learning the disease.</li>
    <li><b>Duplicates and near-duplicates</b>: remove them before splitting, or identical rows land on both sides.</li></ul>`},
  {h:'Leakage: when information from the answer sneaks into training', html:R`
    <p><b>Data leakage</b> means the model had access, during training, to information that will not be available when it is really used — or to the test data itself. It is the most common reason a project "works" in the notebook and fails in production, and the results look <i>great</i>, which is what makes it dangerous.</p>
    <table><tr><th>type</th><th>example</th><th>fix</th></tr>
    <tr><td><b>Target leakage</b></td><td>predicting hospital readmission using a column "discharge-medication-reconciliation done"; predicting churn with "account closed date"</td><td>for each feature ask: <i>would I know this at prediction time?</i></td></tr>
    <tr><td><b>Preprocessing leakage</b></td><td>standardising or imputing using statistics of the <i>whole</i> dataset, then splitting; choosing the best features using all rows</td><td>fit every transformation on the training part only (use a <code>Pipeline</code>)</td></tr>
    <tr><td><b>Train/test contamination</b></td><td>duplicates, the same user in both sets, a test question that also appears in the training text</td><td>de-duplicate, group-aware splits</td></tr>
    <tr><td><b>Temporal leakage</b></td><td>random split of time-ordered data</td><td>split by time</td></tr>
    <tr><td><b>Test-set tuning</b></td><td>trying 30 settings and reporting the best test score</td><td>choose on validation; test once</td></tr></table>
    <p><b>Worked example — preprocessing leakage, in numbers.</b> Make a dataset that is <i>pure noise</i>: 100 rows, 1,000 random features, random 0/1 labels. No model can truly do better than 50%. Now pick the 20 features that correlate best with the label, and cross-validate a logistic regression on them. Doing the selection <i>before</i> the split lets the selector see the validation labels:</p>
    ~~~python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 1000))          # pure noise
y = rng.integers(0, 2, 100)               # labels unrelated to X
# WRONG: pick the 20 best features using ALL rows, then cross-validate
Xs = SelectKBest(f_classif, k=20).fit_transform(X, y)
wrong = cross_val_score(LogisticRegression(), Xs, y, cv=5).mean()
# RIGHT: selection happens inside each training fold
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
right = cross_val_score(pipe, X, y, cv=5).mean()
print("leaky CV accuracy :", round(wrong, 3))
print("honest CV accuracy:", round(right, 3))
~~~
    ~~~out
leaky CV accuracy : 0.88
honest CV accuracy: 0.57
~~~
    <p>The leaky pipeline reports 88% on data that contains <i>no signal at all</i>; the honest one reports 57% — close to the 50% chance level (with only 100 rows even that estimate is noisy). Among 1,000 random features some always correlate with the labels by luck, and selecting on all rows hands those lucky features — with knowledge of the held-out labels — to the model. The general rule: <b>anything that learns from data (scalers, imputers, selectors, encoders, PCA…) must be fitted on training rows only</b>. scikit-learn's <code>Pipeline</code> does this automatically inside cross-validation.</p>`},
  {h:'The sneakiest leak: tuning on the test set', html:R`
    <p>Even with a clean split you can leak <i>by repetition</i>. Each time you look at the test score and change something, information about the test set flows into your choices. After enough rounds the test score is no longer an unbiased estimate; it is the maximum of many noisy attempts.</p>
    <p>To see how strong this is, take <b>100 models that are pure coin flips</b> — true accuracy exactly 50% — and score them on a 50-example test set. By luck some score 60% or more. Keep the best one:</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(1)
n_test, n_models, trials = 50, 100, 2000
best, fresh = [], []
for _ in range(trials):
    y = rng.integers(0, 2, n_test)
    preds = rng.integers(0, 2, (n_models, n_test))   # 100 random "models"
    acc = (preds == y).mean(axis=1)
    best.append(acc.max())
    k = acc.argmax()
    y2 = rng.integers(0, 2, n_test)                  # fresh data for the winner
    fresh.append((preds[k] == y2).mean())
print("best-of-100 accuracy on the reused test set:", round(np.mean(best), 3))
print("same winner on fresh data                  :", round(np.mean(fresh), 3))
~~~
    ~~~out
best-of-100 accuracy on the reused test set: 0.676
same winner on fresh data                  : 0.5
~~~
    <p>On average the winner "has" 67.6% accuracy on the data used to pick it and 50% on new data. Nothing was learned; the maximum of 100 noisy scores was simply reported. Real models are better than coin flips, but the effect is the same in kind: <b>the more you try, the more optimistic the best score is</b>. Slide N in the lab: with N = 1 there is no inflation, with N = 500 the winner on a small set looks like a genuine skill. Larger sets shrink the effect (because luck averages out).</p>`},
  {lab:'leak'},
  {h:'Going deeper: how much should you trust a test score? Its error bar', html:R`
    <p>A test accuracy is itself an estimate, noisy because the test set is a finite sample. If the true accuracy is $p$ and you test on $n$ independent examples, the measured accuracy has <b>standard error</b></p>
    $$\text{SE}=\sqrt{\frac{p(1-p)}{n}}\qquad\text{and a rough 95\% interval is}\quad \hat p\pm1.96\,\text{SE}.$$
    <p><b>Worked:</b> accuracy 0.85 on $n=200$ examples gives $\text{SE}=\sqrt{0.85\cdot0.15/200}=\sqrt{0.0006375}\approx0.0252$, so the interval is about $0.85\pm0.049$, i.e. <b>0.80 to 0.90</b>. Check by brute-force simulation:</p>
    ~~~python
import numpy as np
n, acc = 200, 0.85
se = np.sqrt(acc*(1-acc)/n)
print("standard error:", round(se, 4), " 95% interval:", round(acc-1.96*se, 3), "to", round(acc+1.96*se, 3))
rng = np.random.default_rng(0)
sims = rng.binomial(n, acc, 100000) / n
print("simulated spread of accuracy on 200 test rows:", sims.std().round(4))
for n in (50, 200, 1000, 10000):
    print(f"n={n:5d}: ±{1.96*np.sqrt(0.85*0.15/n):.3f}")
~~~
    ~~~out
standard error: 0.0252  95% interval: 0.801 to 0.899
simulated spread of accuracy on 200 test rows: 0.0252
n=   50: ±0.099
n=  200: ±0.049
n= 1000: ±0.022
n=10000: ±0.007
~~~
    <p><b>Why it matters:</b> if model A scores 0.86 and model B 0.85 on 200 test rows, the 1-point difference is far inside the ±5-point noise — you have learned nothing about which is better. Error bars shrink only like $1/\sqrt n$: 4× more test data halves them. This is why you cannot judge a model on 50 examples, and why a benchmark that differs by a point between two LLMs is often noise.</p>
    <div class="callout"><b>In LLMs:</b> <b>benchmark contamination</b> is train/test contamination at internet scale: if a benchmark's questions (or their answers) appear in the pre-training text, the model can "remember" them and its score overstates its ability. Labs publish decontamination checks (n-gram overlap with the training set) and keep private held-out evals for exactly this reason. And "prompt-tuning until the eval score goes up" is tuning on the test set.</div>`},
 ],
 terms:[
  ['Supervised / unsupervised','Learning with labelled answers / learning structure without any.'],
  ['Self-supervised','Labels are derived from the data itself (e.g. the next word) — no human labelling.'],
  ['Regression / classification','Predict a number / predict a category.'],
  ['Overfitting / underfitting','Memorising training noise (low train error, high validation error) / being too simple to capture the pattern (both errors high).'],
  ['Train / validation / test','Fit parameters / choose models and settings / one final unbiased score.'],
  ['Stratified split','A split that preserves class proportions in each part.'],
  ['Data leakage','Information unavailable at real prediction time (or the test data itself) influencing training.'],
  ['Standard error','Typical size of the noise in a measured score from a finite sample: $\\sqrt{p(1-p)/n}$ for accuracy.']],
 takeaways:[
  'Training error always improves with model flexibility; only error on unseen data tells you whether a model generalises.',
  'Split once, early: train to fit, validation to choose, test once to report. Respect time and group structure.',
  'Anything that learns from data (scaling, imputing, feature selection) must be fit on training rows only — use Pipelines.',
  'Repeatedly tuning against the test set silently turns it into training data; the more you try, the more optimistic the best score.',
  'Every score has an error bar of about $1/\\sqrt n$ — small differences on small test sets are noise.'],
 links:[['scikit-learn — Common pitfalls and recommended practices (data leakage)','https://scikit-learn.org/stable/common_pitfalls.html'],['scikit-learn — Cross-validation: evaluating estimator performance','https://scikit-learn.org/stable/modules/cross_validation.html'],['MLU-Explain — Train, Test, and Validation Sets','https://mlu-explain.github.io/train-test-validation/'],['Wikipedia — Leakage (machine learning)','https://en.wikipedia.org/wiki/Leakage_(machine_learning)']],
 check:[
  ['Classify each as supervised, unsupervised or self-supervised: (a) predicting tomorrow\'s sales from past sales and a label of the real number; (b) grouping news articles into topics with no labels; (c) masking a word in a sentence and predicting it.', R`<p>(a) <b>Supervised</b> (regression: the label is the real sales figure, known later). (b) <b>Unsupervised</b> (clustering). (c) <b>Self-supervised</b>: the label (the masked word) is taken from the input itself.</p>`],
  ['A model has train accuracy 99% and validation accuracy 70%. Diagnose it and name two remedies.', R`<p>A 29-point gap with excellent training performance = <b>overfitting</b> (high variance). Remedies: more training data; a simpler model or a limit on its flexibility (lower tree depth, fewer polynomial degrees); regularisation (section 2); fewer or better features; averaging many models (random forest). Collecting <i>more</i> validation data does not fix it — it only measures it more precisely.</p>`],
  ['You standardise every feature using the mean and standard deviation of the whole dataset, and then split into train and test. Is that leakage? How big a problem is it?', R`<p>Yes — it is mild but real preprocessing leakage: the test rows influenced the mean and standard deviation applied to the training rows, so information about the test distribution reaches training. For plain scaling the effect is usually small; for stronger steps (feature selection, target encoding, imputation with model-based fills) it can be huge, as the 88%-on-noise example shows. The right way: fit the scaler on the training rows only, then <code>transform</code> train and test with those same numbers (a Pipeline does this).</p>`],
  ['You tried 50 hyper-parameter settings, looked at test accuracy each time, and report the best: 91%. Why is 91% optimistic, and what should you have done?', R`<p>The best of 50 noisy measurements is biased upwards (the coin-flip experiment: best of 100 random models scored 67.6% on its own test set but 50% on fresh data). The test set stopped being unseen. Choose settings on the <b>validation</b> set (or by cross-validation on the training data), then evaluate the single chosen model on the untouched test set once.</p>`],
  ['A test set has 400 examples and the measured accuracy is 0.90. Give the standard error and an approximate 95% interval.', R`<p>$\text{SE}=\sqrt{0.9\cdot0.1/400}=\sqrt{0.000225}=0.015$. The interval is $0.90\pm1.96\cdot0.015\approx0.90\pm0.029$, i.e. about <b>0.87 to 0.93</b>. Two models whose accuracies differ by less than roughly 0.03 on this set cannot be told apart.</p>`]]};

/* ------------------------------------------------------------------ 2 */
const S2={id:'linear',title:'Linear & logistic regression, regularization',
 hook:'The two simplest models — a weighted sum of the inputs — are still the backbone of ML, the last layer of every neural network, and the cleanest place to understand overfitting and how a penalty cures it.',
 blocks:[
  {h:'Linear regression: the best straight line', html:R`
    <p>Predict a number as a <b>weighted sum</b> of the features. For one feature: $\hat y=wx+b$, where $w$ (the <b>weight</b> or slope) says how much the prediction rises per unit of $x$, and $b$ (the <b>bias</b> or intercept) is the prediction when $x=0$. With many features, $\hat y=w_1x_1+w_2x_2+\dots+w_dx_d+b=\mathbf{w}\cdot\mathbf{x}+b$ — the dot product from Math for AI.</p>
    <div class="analogy"><b>Picture it:</b> a scatter of dots and a stiff ruler. Each dot is connected to the ruler by a vertical rubber band that pulls with a force proportional to its length (the <b>residual</b> $y-\hat y$). Releasing the ruler, it settles where the total pull — measured by squared lengths — is smallest. That position is the least-squares line.</div>
    <p>"Best" needs a definition. The standard one is the <b>mean squared error</b>: $L(w,b)=\frac1n\sum_i(\hat y_i-y_i)^2$. Squaring makes errors positive, punishes big misses much more than small ones, and gives a smooth bowl-shaped loss with a single bottom (which you met as gradient descent in Math for AI).</p>
    <p>For linear regression the bottom of the bowl has a closed form, the <b>normal equation</b>. Put the features in a matrix $X$ (one row per example, plus a column of 1s for the bias):</p>
    $$\hat{\mathbf{w}}=(X^\top X)^{-1}X^\top\mathbf{y}$$`},
  {kind:'example', h:'Four points, solved by hand', html:R`
    <p>Data: $x=[1,2,3,4]$, $y=[2,3,5,4]$. Build $X$ with columns $x$ and 1. Then</p>
    $$X^\top X=\begin{bmatrix}30&10\\10&4\end{bmatrix},\qquad X^\top\mathbf{y}=\begin{bmatrix}39\\14\end{bmatrix}.$$
    <p>The determinant is $30\cdot4-10\cdot10=20$, so $(X^\top X)^{-1}=\frac1{20}\begin{bmatrix}4&-10\\-10&30\end{bmatrix}$ and</p>
    $$\begin{bmatrix}w\\b\end{bmatrix}=\frac1{20}\begin{bmatrix}4\cdot39-10\cdot14\\-10\cdot39+30\cdot14\end{bmatrix}=\frac1{20}\begin{bmatrix}16\\30\end{bmatrix}=\begin{bmatrix}0.8\\1.5\end{bmatrix}.$$
    <p>Predictions: $2.3,\,3.1,\,3.9,\,4.7$; residuals $-0.3,\,-0.1,\,1.1,\,-0.7$; MSE $=(0.09+0.01+1.21+0.49)/4=0.45$. Verify with NumPy and scikit-learn:</p>
    ~~~python
import numpy as np
from sklearn.linear_model import LinearRegression
x = np.array([1., 2, 3, 4]); y = np.array([2., 3, 5, 4])
X = np.c_[x, np.ones(4)]
w = np.linalg.solve(X.T @ X, X.T @ y)          # solve (X^T X) w = X^T y
print("normal equation  w, b =", w.round(3))
res = y - X @ w
print("predictions:", (X @ w).round(2), " residuals:", res.round(2), " MSE:", round(np.mean(res**2), 3))
m = LinearRegression().fit(x.reshape(-1, 1), y)
print("scikit-learn     w, b =", m.coef_.round(3), round(m.intercept_, 3))
~~~
    ~~~out
normal equation  w, b = [0.8 1.5]
predictions: [2.3 3.1 3.9 4.7]  residuals: [-0.3 -0.1  1.1 -0.7]  MSE: 0.45
scikit-learn     w, b = [0.8] 1.5
~~~
    <p><b>How good is it?</b> $R^2=1-\frac{\text{SSE}}{\text{SST}}$ compares the model's squared errors (SSE = 1.8) with those of the dumbest predictor, the mean $\bar y=3.5$ (SST $=2.25+0.25+2.25+0.25=5$): $R^2=1-1.8/5=0.64$. "The line explains 64% of the variation in $y$." $R^2=0$ means no better than the mean; negative means worse.</p>
    <p>The normal equation needs a matrix inverse, which is slow for huge $d$ and breaks when features are redundant; so large models use <b>gradient descent</b> instead. Press Step below to watch it converge on the same kind of line.</p>`},
  {lab:'fit'},
  {h:'Logistic regression: turning a line into a probability', html:R`
    <p>For <b>classification</b> a plain weighted sum is awkward: it can output $-7$ or $42$, and we want a probability between 0 and 1. The fix is to compute the same weighted sum $z=\mathbf{w}\cdot\mathbf{x}+b$ — called the <b>logit</b> or log-odds — and squash it with the <b>sigmoid</b>:</p>
    $$p=\sigma(z)=\frac{1}{1+e^{-z}}\qquad z=\ln\frac{p}{1-p}$$
    <p>$z=0$ gives $p=0.5$; large positive $z$ gives $p\to1$; large negative gives $p\to0$. <b>Odds</b> $=p/(1-p)$ is the betting ratio ("3 to 1"), and the logit is its logarithm — so a logistic regression is <i>linear in log-odds</i>. Despite the name, it classifies: predict class 1 when $p\ge$ threshold (usually 0.5), i.e. when $z\ge0$. The boundary $\mathbf{w}\cdot\mathbf{x}+b=0$ is a straight line (plane in higher dimensions); $\mathbf{w}$ points toward the "class 1" side and $b$ shifts the line.</p>
    <p>Its loss is the <b>cross-entropy</b> / log-loss from Math for AI: for one example with label $y\in\{0,1\}$,</p>
    $$\ell=-\big[y\ln p+(1-y)\ln(1-p)\big]\qquad L=\frac1n\sum_i\ell_i$$
    <p>When the true label is 1 only the first term survives: $-\ln p$. Confident and right ($p=0.99$) costs $0.01$; confident and wrong ($p=0.01$) costs $4.6$ — the curve below.</p>`},
  {lab:'nll'},
  {kind:'example', h:'One prediction, one loss, one gradient — by hand', html:R`
    <p>Weights $\mathbf{w}=[1.5,-1]$, bias $b=0.5$, input $\mathbf{x}=[2,1]$.</p>
    <p>$z=1.5\cdot2+(-1)\cdot1+0.5=2.5$, so $p=\sigma(2.5)=1/(1+e^{-2.5})\approx0.9241$. The odds are $p/(1-p)\approx12.2$: "12-to-1 for class 1".</p>
    <p>If the true label is $y=1$ the loss is $-\ln0.9241=0.0789$ (small: right and confident). If it is $y=0$ the loss is $-\ln0.0759=2.579$ (large: confidently wrong). The gradient of the loss with respect to the weights is remarkably simple, the same <i>"error × input"</i> shape as linear regression: $\partial\ell/\partial\mathbf{w}=(p-y)\,\mathbf{x}$ and $\partial\ell/\partial b=p-y$. For $y=1$: $(0.9241-1)\cdot[2,1]=[-0.152,-0.076]$ — a small nudge to <i>increase</i> $z$ further. For $y=0$: $0.9241\cdot[2,1]=[1.848,0.924]$ — a big push to <i>decrease</i> $z$.</p>
    ~~~python
import numpy as np
sig = lambda z: 1/(1+np.exp(-z))
w = np.array([1.5, -1.0]); b = 0.5; xx = np.array([2., 1.])
z = w@xx + b; p = sig(z)
print("z =", z, " p =", round(p, 4), " loss(y=1) =", round(-np.log(p), 4), " loss(y=0) =", round(-np.log(1-p), 4))
print("gradient wrt w if y=1:", ((p-1)*xx).round(4), "  b:", round(p-1, 4), "; if y=0:", ((p-0)*xx).round(4), round(p, 4))
print("odds =", round(p/(1-p), 2), " log-odds =", z)
~~~
    ~~~out
z = 2.5  p = 0.9241  loss(y=1) = 0.0789  loss(y=0) = 2.5789
gradient wrt w if y=1: [-0.1517 -0.0759]   b: -0.0759 ; if y=0: [1.8483 0.9241] 0.9241
odds = 12.18  log-odds = 2.5
~~~`},
  {h:'Training it, and reading the weights', html:R`
    <p>Averaging that gradient over all $n$ examples gives $\nabla_{\mathbf{w}}L=\frac1nX^\top(\mathbf{p}-\mathbf{y})$ — the identical formula as for linear regression with $\mathbf{p}$ in place of $\hat{\mathbf{y}}$. So training is the loop you already know: <i>predict → compare → nudge the weights against the gradient</i>. From scratch in NumPy, compared with scikit-learn on two overlapping blobs of points:</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
X, y = make_blobs(n_samples=200, centers=[[0, 0], [2.5, 2]], cluster_std=1.0, random_state=3)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
w, b = np.zeros(2), 0.0
for step in range(20000):
    p = sigmoid(X @ w + b)
    w -= 0.5 * X.T @ (p - y) / len(y)       # w <- w - lr * gradient
    b -= 0.5 * np.mean(p - y)
loss = -np.mean(y*np.log(p) + (1-y)*np.log(1-p))
print("from scratch: w =", w.round(3), " b =", round(b, 3), " loss =", round(loss, 4))
clf = LogisticRegression(alpha=1e-8, max_iter=10000).fit(X, y)   # alpha = penalty strength; ~0 here
print("scikit-learn: w =", clf.coef_[0].round(3), " b =", clf.intercept_.round(3))
~~~
    ~~~out
from scratch: w = [2.373 1.518]  b = -4.335  loss = 0.1481
scikit-learn: w = [2.373 1.518]  b = [-4.335]
~~~
    <p>Identical to three decimals — scikit-learn is doing the same optimisation (with a smarter optimiser). <span class="hint">Version note: scikit-learn 1.10 names the penalty strength <code>alpha</code>; earlier releases used its inverse <code>C=1/alpha</code> (default <code>C=1.0</code>), so <code>alpha=1e-8</code> corresponds to <code>C=1e8</code>.</span></p>
    <p><b>What the weights mean.</b> A weight $w_j$ is the change in <i>log-odds</i> per unit of feature $j$, other features fixed; so $e^{w_j}$ is the factor by which the <b>odds</b> multiply. With $w_1=2.373$ here, each +1 on feature 1 multiplies the odds of class 1 by $e^{2.373}\approx10.7$. A positive weight pushes toward class 1, a negative one toward class 0, and — if the features are on comparable scales — a larger magnitude means more influence. That readability is why logistic regression is still the first model to try. Now play with the boundary below: drag the weights, then let gradient descent find them.</p>`},
  {lab:'logreg'},
  {h:'Many classes: softmax regression', html:R`
    <p>For $K$ classes keep one weight vector per class, compute $K$ scores $z_k=\mathbf{w}_k\cdot\mathbf{x}+b_k$ and turn them into probabilities with <b>softmax</b> $p_k=e^{z_k}/\sum_je^{z_j}$ — the two-class case reduces exactly to the sigmoid. The loss is again $-\ln p_{\text{correct}}$.</p>
    <div class="callout"><b>In LLMs:</b> the <b>final layer of every language model is a softmax regression</b>: the network's last hidden vector $\mathbf{h}$ is multiplied by a matrix with one row per vocabulary token (about 50,000 – 200,000 classes), giving logits, softmax gives next-token probabilities, and the cross-entropy loss is exactly the one above. Everything before that layer is a learned feature extractor. The logit, temperature and softmax lab from Math for AI is this layer; try it again:</div>`},
  {lab:'soft'},
  {h:'Overfitting and the idea of regularization', html:R`
    <p>Give a linear model many features and few rows and it can fit the training data almost perfectly by assigning <b>large, opposing weights</b> to noisy features — the same memorisation we saw with high-degree polynomials. Large weights mean the prediction swings violently when an input changes a little: an unstable, over-confident model.</p>
    <p><b>Regularization</b> means adding a penalty for complexity to the loss, so the optimiser must trade fit against simplicity:</p>
    $$L_{\text{ridge}}=\underbrace{\sum_i(\hat y_i-y_i)^2}_{\text{fit the data}}+\underbrace{\lambda\sum_jw_j^2}_{\text{L2 penalty: keep weights small}}\qquad L_{\text{lasso}}=\text{fit}+\lambda\sum_j|w_j|\ \ (\text{L1})$$
    <p>(Here the data term is a sum over rows, as in scikit-learn's <code>Ridge</code>; dividing it by $n$ just rescales $\lambda$.) $\lambda\ge0$ is a hyper-parameter (the <b>regularisation strength</b>; in scikit-learn <code>alpha</code>). $\lambda=0$: plain least squares. Very large $\lambda$: all weights squeezed to 0 and the model predicts the mean. The bias $b$ is normally <i>not</i> penalised (shifting the whole prediction up or down is not "complexity").</p>
    <table><tr><th></th><th>L2 (ridge, "weight decay")</th><th>L1 (lasso)</th></tr>
    <tr><td>penalty</td><td>$\lambda\sum w_j^2$</td><td>$\lambda\sum|w_j|$</td></tr>
    <tr><td>effect on weights</td><td>shrinks all smoothly toward 0, rarely exactly 0</td><td>drives many weights to <b>exactly 0</b> (feature selection)</td></tr>
    <tr><td>why (geometry)</td><td>the budget region $\sum w^2\le c$ is a round ball: the loss contours touch it at a generic point</td><td>the budget region $\sum|w|\le c$ is a diamond with corners on the axes: contours tend to touch at a corner, where some $w_j=0$</td></tr>
    <tr><td>good when</td><td>many small useful features, correlated features</td><td>few features matter, you want a sparse, readable model</td></tr>
    <tr><td>closed form?</td><td>yes: $\hat{\mathbf{w}}=(X^\top X+\lambda I)^{-1}X^\top\mathbf{y}$</td><td>no (iterative)</td></tr></table>
    <p>The "$+\lambda I$" in the ridge formula also repairs the matrix inverse when features are redundant — another practical reason ridge is popular.</p>`},
  {kind:'example', h:'Ridge on the four points: watching the slope shrink', html:R`
    <p>Centre the data from earlier: $\bar x=2.5$, $\bar y=3.5$. Then $S_{xx}=\sum(x-\bar x)^2=5$ and $S_{xy}=\sum(x-\bar x)(y-\bar y)=4$. For a single feature, ridge (with the intercept unpenalised) has the slope</p>
    $$\hat w_\lambda=\frac{S_{xy}}{S_{xx}+\lambda}$$
    <p>$\lambda=0$: $4/5=0.8$ (ordinary least squares). $\lambda=1$: $4/6=0.667$. $\lambda=5$: $4/10=0.4$. $\lambda=20$: $4/25=0.16$. The penalty pulls the slope toward 0 and the line toward the flat "predict the mean" model. (Objective used: $\sum(\hat y-y)^2+\lambda w^2$, as in scikit-learn's <code>Ridge</code>.) Verify:</p>
    ~~~python
import numpy as np
from sklearn.linear_model import Ridge
x = np.array([1., 2, 3, 4]); y = np.array([2., 3, 5, 4])
for a in [0, 1, 5, 20]:
    m = Ridge(alpha=a).fit(x.reshape(-1, 1), y)
    print("lambda", a, "w =", m.coef_.round(3), "b =", round(m.intercept_, 3), " formula w =", round(4/(5+a), 3))
~~~
    ~~~out
lambda 0 w = [0.8] b = 1.5  formula w = 0.8
lambda 1 w = [0.667] b = 1.833  formula w = 0.667
lambda 5 w = [0.4] b = 2.5  formula w = 0.4
lambda 20 w = [0.16] b = 3.1  formula w = 0.16
~~~
    <p>Notice the intercept rises as the slope falls (so the line still passes through the point of means $(2.5,\,3.5)$ — the unpenalised bias soaks up the average).</p>
    <p><b>Gradient-descent view.</b> Adding $\lambda\sum w_j^2$ adds $2\lambda w_j$ to the gradient, so each step becomes $w\leftarrow w-\eta\,(\nabla L_{\text{data}}+2\lambda w)=(1-2\eta\lambda)\,w-\eta\nabla L_{\text{data}}$: every step first <b>decays</b> each weight by a small factor, then applies the usual update. That is exactly where the name <b>weight decay</b> comes from.</p>
    <div class="callout"><b>In LLMs:</b> weight decay is a standard setting in training (AdamW with decay around 0.1), the neural-network version of L2 regularisation: it keeps weights from growing without bound. Dropout, early stopping and simply having enormous amounts of data are other ways modern models avoid overfitting.</div>`},
  {h:'The regularisation path', html:R`
    <p>Slide $\lambda$ over several orders of magnitude and plot every weight: the <b>regularisation path</b>. Ridge weights glide smoothly down; lasso weights hit 0 one by one, usually the unimportant ones first. The right-hand panel shows why we bother: training error rises monotonically with $\lambda$ (we are handicapping the fit), but error on <i>unseen</i> rows first falls — less overfitting — and then rises again once the penalty starts causing underfitting. The best $\lambda$ sits at the bottom of that curve, found on validation data or by cross-validation (section 6).</p>`},
  {lab:'regpath'},
  {h:'Real numbers: 30 features, 40 training rows', html:R`
    <p>A regression problem with 30 features of which only 3 truly matter, 40 training rows and 100 test rows. Compare ordinary least squares, ridge and lasso:</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
X, y, true_w = make_regression(n_samples=140, n_features=30, n_informative=3, noise=25, coef=True, random_state=0)
X_tr, X_te, y_tr, y_te = X[:40], X[40:], y[:40], y[40:]
print("true non-zero weights:", np.sum(true_w != 0))
for name, m in [("OLS", LinearRegression()), ("Ridge a=10", Ridge(alpha=10)), ("Ridge a=50", Ridge(alpha=50)), ("Ridge a=300", Ridge(alpha=300)), ("Lasso a=3", Lasso(alpha=3.0, max_iter=100000)), ("Lasso a=10", Lasso(alpha=10.0, max_iter=100000))]:
    m.fit(X_tr, y_tr)
    print(f"{name:12s} train R2={m.score(X_tr, y_tr):.3f}  test R2={m.score(X_te, y_te):.3f}  |w|2={np.linalg.norm(m.coef_):7.1f}  nonzero={np.sum(np.abs(m.coef_) > 1e-8)}")
~~~
    ~~~out
true non-zero weights: 3
OLS          train R2=0.985  test R2=0.775  |w|2=  110.4  nonzero=30
Ridge a=10   train R2=0.923  test R2=0.800  |w|2=   73.4  nonzero=30
Ridge a=50   train R2=0.681  test R2=0.505  |w|2=   40.0  nonzero=30
Ridge a=300  train R2=0.256  test R2=0.155  |w|2=   11.8  nonzero=30
Lasso a=3    train R2=0.955  test R2=0.925  |w|2=   94.7  nonzero=13
Lasso a=10   train R2=0.907  test R2=0.881  |w|2=   82.9  nonzero=4
~~~
    <p><b>Reading the table.</b> OLS uses all 30 features and fits the training data best ($R^2=0.985$) but generalises worse (0.775). A moderate ridge ($\alpha=10$) gives up a little training fit and wins slightly on test (0.800). <b>Too much</b> penalty ($\alpha=300$) underfits: both scores collapse — regularisation is a dial with an optimum, not "more is better". Lasso with $\alpha=3$ zeroes out 17 of 30 weights and reaches test $R^2=0.925$; with $\alpha=10$ it keeps just 4 weights (the true number is 3) and still gets 0.881. Because sparse models are easy to read, lasso doubles as feature selection.</p>
    <p><b>Two practical rules.</b> (1) <b>Standardise features first</b> (subtract mean, divide by standard deviation), otherwise the penalty is applied unevenly: a feature measured in millimetres needs a tiny weight and escapes the penalty, while one measured in kilometres needs a huge weight and is crushed. (2) Choose $\lambda$ on validation data, never on the training loss (which always prefers $\lambda=0$).</p>`},
  {h:'Going deeper: shrinkage per direction, and the Bayesian reading', html:R`
    <p><b>Ridge shrinks weak directions the most.</b> In the 1-D example the slope was multiplied by $\dfrac{S_{xx}}{S_{xx}+\lambda}$: with $S_{xx}=5$ and $\lambda=5$ that is $5/10=0.5$, and indeed $0.8\to0.4$. With many features, the same formula applies along each principal direction (section 4) with $S_{xx}$ replaced by that direction's variance: a direction where the data barely varies ($S$ small) is shrunk almost to zero, a high-variance direction is barely touched. Ridge is therefore "trust the directions the data pins down well; distrust the rest" — which is precisely where an unstable, noise-chasing fit would put its large weights.</p>
    <p><b>Bayesian reading.</b> Minimising "squared error $+\lambda\sum w^2$" is the same as finding the most probable weights if you believe <i>before seeing data</i> that each weight is drawn from a bell curve centred on 0 (a Gaussian <b>prior</b>) and the noise in $y$ is Gaussian. A narrow prior (strong belief the weights are small) = large $\lambda$. Lasso corresponds to a Laplace prior, which has a sharp peak at 0 and therefore produces exact zeros. So regularisation is not a hack: it is prior knowledge written as a penalty — an idea that returns throughout ML (data augmentation, pre-trained initialisation, and so on).</p>`},
 ],
 terms:[
  ['Weight / bias','Slope on a feature / the constant added regardless of the features.'],
  ['MSE','Mean squared error, $\\frac1n\\sum(\\hat y-y)^2$: the standard regression loss.'],
  ['$R^2$','Fraction of the variance in $y$ explained by the model (1 = perfect, 0 = no better than the mean).'],
  ['Logit / odds','Log-odds $z=\\ln\\frac p{1-p}$ / the ratio $p/(1-p)$. Logistic regression is linear in the logit.'],
  ['Sigmoid / softmax','Functions that turn a score / a list of scores into probabilities.'],
  ['Log-loss (cross-entropy)','$-\\ln p_{\\text{true class}}$ averaged over examples; heavily punishes confident mistakes.'],
  ['Regularization','A penalty on model complexity added to the loss (L2: squared weights; L1: absolute weights).'],
  ['Weight decay','L2 regularization seen as shrinking each weight a little at every optimisation step.'],
  ['Sparse model','One where most weights are exactly zero (lasso produces these).']],
 takeaways:[
  'Linear/logistic regression = a weighted sum of features; logistic then squashes it to a probability with the sigmoid, so the model is linear in log-odds.',
  'Both are trained by the same recipe: predict, compare, move weights against the gradient $\\frac1nX^\\top(\\text{prediction}-\\text{target})$.',
  '$e^{w_j}$ multiplies the odds per unit of feature $j$ — readable models are a major reason to start here.',
  'The final layer of an LLM is softmax regression over the vocabulary.',
  'Regularization adds $\\lambda\\sum w^2$ (ridge) or $\\lambda\\sum|w|$ (lasso) so the model prefers small weights; too little overfits, too much underfits, so tune $\\lambda$ on validation data and standardise features first.'],
 links:[['StatQuest — Logistic Regression (video series)','https://www.youtube.com/playlist?list=PLblh5JKOoLUKxzEP5HA2d-Li7IJkHfXSe'],['MLU-Explain — Linear Regression','https://mlu-explain.github.io/linear-regression/'],['MLU-Explain — Logistic Regression','https://mlu-explain.github.io/logistic-regression/'],['scikit-learn — Linear models (ridge, lasso, logistic)','https://scikit-learn.org/stable/modules/linear_model.html'],['Distill — Why Momentum Really Works (the optimisation behind training)','https://distill.pub/2017/momentum/']],
 check:[
  ['Using the fitted line $\\hat y=0.8x+1.5$, predict $y$ at $x=5$. If the true value is 6, what is the residual and the squared error?', R`<p>$\hat y=0.8\cdot5+1.5=5.5$. Residual $y-\hat y=6-5.5=0.5$; squared error $0.25$. (The model is extrapolating beyond its training range $x\in[1,4]$, so treat it with care.)</p>`],
  ['A logistic regression gives $z=-1.2$ for a new example. Find $p$, and the predicted class at threshold 0.5 and at threshold 0.2.', R`<p>$p=1/(1+e^{1.2})=1/(1+3.320)=0.2315$. At threshold 0.5: $0.2315<0.5$ → class 0. At threshold 0.2: $0.2315\ge0.2$ → class 1. Lowering the threshold flags more positives (higher recall, lower precision — section 5).</p>`],
  ['A feature has weight $w=0.7$ in a logistic regression. By what factor do the odds change when this feature rises by 1 (others fixed)? And by 2?', R`<p>Odds multiply by $e^{0.7}\approx2.01$ — roughly double — per +1. For +2: $e^{1.4}\approx4.06$ (the effects multiply: $2.01^2$). On the probability scale the effect depends on where you start; on the log-odds scale it is a constant $+0.7$ per unit.</p>`],
  ['Using the four-point data ($S_{xx}=5$, $S_{xy}=4$), what is the ridge slope for $\\lambda=15$? By what fraction has it been shrunk relative to least squares?', R`<p>$\hat w=4/(5+15)=0.2$. Least squares gave 0.8, so it is shrunk by the factor $0.2/0.8=0.25$ — equivalently $S_{xx}/(S_{xx}+\lambda)=5/20=0.25$ ✓.</p>`],
  ['Why must you standardise features before applying ridge or lasso, and why is the bias term left unpenalised?', R`<p>The penalty treats all weights alike, but a weight's natural size depends on the feature's units: a feature measured in small units needs a large weight and would be penalised unfairly, so rescale to a common scale (mean 0, std 1). The bias is not "complexity": it just sets the average level of predictions. Penalising it would drag predictions toward 0 instead of toward the mean of $y$, which is rarely what you want.</p>`]]};

/* ------------------------------------------------------------------ 3 */
const S3={id:'trees',title:'Trees, random forests, gradient boosting',
 hook:'On spreadsheet-style (tabular) data, ensembles of decision trees are still the model to beat. Understand one tree, then why a crowd of them — averaged or built sequentially — works so well.',
 blocks:[
  {h:'A decision tree is a game of twenty questions', html:R`
    <p>A <b>decision tree</b> predicts by asking a chain of yes/no questions about the features, each answer sending you down one branch, until you land in a <b>leaf</b> that holds the prediction. For a loan: <i>"income &gt; 40k? → yes. Existing debt &gt; 10k? → no. → approve (92% of such past applicants repaid)."</i> Each question is a <b>split</b> on one feature and one <b>threshold</b>. Geometrically a tree cuts the feature space into <b>rectangles</b> by straight, axis-aligned cuts and predicts a constant (the majority class, or the mean value) inside each.</p>
    <p>Why people like trees: they are easy to explain, need <b>no feature scaling</b>, handle numbers and categories, capture <b>interactions</b> automatically (a rule like "if A and not B" needs no hand-built feature), and are insensitive to the units or outliers of the inputs.</p>`},
  {h:'How the tree picks a question: impurity', html:R`
    <p>Out of all possible (feature, threshold) pairs, which first question is best? The one that makes the two resulting groups as <b>pure</b> as possible — each group dominated by one class. Purity is measured by the <b>Gini impurity</b> of a group with class fractions $p_1,\dots,p_K$:</p>
    $$G=1-\sum_{k}p_k^2$$
    <p>A group that is all one class has $G=0$ (pure); a 50/50 two-class group has $G=1-(0.25+0.25)=0.5$ (maximally mixed). (An alternative is <b>entropy</b> $-\sum p_k\log_2p_k$ from Math for AI; in practice the two behave almost identically.) A candidate split is scored by the <b>weighted</b> impurity of its two children, and the tree keeps the split with the biggest drop — the <b>gain</b>:</p>
    $$\text{gain}=G_{\text{parent}}-\Big(\tfrac{n_L}{n}G_L+\tfrac{n_R}{n}G_R\Big)$$
    <p>For <b>regression</b> trees the same procedure uses the variance of $y$ inside each group instead of Gini, and a leaf predicts the average $y$ of its group.</p>`},
  {kind:'example', h:'Finding the first split by hand: eight customers', html:R`
    <p>Does a customer buy (1) or not (0), given their age?</p>
    <table><tr><th>age</th><td>22</td><td>25</td><td>30</td><td>35</td><td>40</td><td>45</td><td>50</td><td>55</td></tr><tr><th>buys</th><td>0</td><td>0</td><td>1</td><td>0</td><td>0</td><td>1</td><td>1</td><td>1</td></tr></table>
    <p>Parent: 4 buyers, 4 non-buyers: $G=0.5$. The only sensible thresholds are midpoints between neighbouring ages. Try $\text{age}\le42.5$: left = ages 22–40 → labels $[0,0,1,0,0]$, $G_L=1-(0.8^2+0.2^2)=0.32$; right = ages 45–55 → $[1,1,1]$, $G_R=0$. Weighted: $\frac58\cdot0.32+\frac38\cdot0=0.2$, gain $=0.5-0.2=\mathbf{0.3}$. Try $\text{age}\le27.5$: the left group $[0,0]$ is pure, the right group $[1,0,0,1,1,1]$ has class fractions $\tfrac46,\tfrac26$ so $G=1-(\tfrac{16}{36}+\tfrac4{36})=0.444$; weighted $\frac68\cdot0.444=0.333$, gain $0.167$ — worse. The code tries every midpoint:</p>
    ~~~python
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
age = np.array([22, 25, 30, 35, 40, 45, 50, 55]); buy = np.array([0, 0, 1, 0, 0, 1, 1, 1])
gini = lambda y: 1 - sum((np.mean(y == k))**2 for k in np.unique(y))
print("parent gini:", gini(buy))
for t in (age[:-1] + age[1:]) / 2:
    L, Rr = buy[age < t], buy[age >= t]
    w = (len(L)*gini(L) + len(Rr)*gini(Rr)) / len(buy)
    print(f"threshold {t:5.1f}: left {L.tolist()} right {Rr.tolist()} weighted gini {w:.3f}  gain {gini(buy)-w:.3f}")
tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(age.reshape(-1, 1), buy)
print(export_text(tree, feature_names=["age"]))
~~~
    ~~~out
parent gini: 0.5
threshold  23.5: left [0] right [0, 1, 0, 0, 1, 1, 1] weighted gini 0.429  gain 0.071
threshold  27.5: left [0, 0] right [1, 0, 0, 1, 1, 1] weighted gini 0.333  gain 0.167
threshold  32.5: left [0, 0, 1] right [0, 0, 1, 1, 1] weighted gini 0.467  gain 0.033
threshold  37.5: left [0, 0, 1, 0] right [0, 1, 1, 1] weighted gini 0.375  gain 0.125
threshold  42.5: left [0, 0, 1, 0, 0] right [1, 1, 1] weighted gini 0.200  gain 0.300
threshold  47.5: left [0, 0, 1, 0, 0, 1] right [1, 1] weighted gini 0.333  gain 0.167
threshold  52.5: left [0, 0, 1, 0, 0, 1, 1] right [1] weighted gini 0.429  gain 0.071
|--- age <= 42.50
|   |--- class: 0
|--- age >  42.50
|   |--- class: 1
~~~
    <p>The best gain, 0.300 at 42.5, is exactly what scikit-learn picks. After that first cut the algorithm <b>recurses</b>: it treats each child as a fresh little problem, finds its best split, and so on, until a stopping rule triggers (maximum depth, minimum group size, or the group is pure). Greedy — it never looks ahead, so the final tree is not guaranteed globally optimal — but fast and good. The lab shows the cuts on a 2-D problem; step the depth up one level at a time.</p>`},
  {lab:'tree'},
  {h:'Trees overfit — by design', html:R`
    <p>Left alone, a tree keeps splitting until every leaf is pure, which means it <b>memorises</b> the training set, noise and all. The depth limit is its complexity dial (like the polynomial degree). On a noisy two-moons problem (300 training and 300 test rows):</p>
    ~~~python
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
X, y = make_moons(n_samples=600, noise=0.35, random_state=0)
X_tr, X_te, y_tr, y_te = X[:300], X[300:], y[:300], y[300:]
print("depth  train_acc  test_acc  leaves")
for d in [1, 2, 3, 5, 8, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"{str(d):>5}  {t.score(X_tr, y_tr):9.3f}  {t.score(X_te, y_te):8.3f}  {t.get_n_leaves():6d}")
~~~
    ~~~out
depth  train_acc  test_acc  leaves
    1      0.787     0.777       2
    2      0.873     0.880       4
    3      0.873     0.880       7
    5      0.917     0.850      18
    8      0.967     0.847      42
 None      1.000     0.817      52
~~~
    <p>The unlimited tree reaches 100% training accuracy with 52 leaves — one per little cluster of noise — and is <i>worse</i> on test data (0.817) than a tree of depth 2 or 3 with 4–7 leaves (0.880). Three more weaknesses to know: (1) trees are <b>unstable</b> — a small change to the data can produce a very different tree (high variance); (2) their predictions are piecewise-constant, so they <b>cannot extrapolate</b> — a regression tree never predicts above the largest value it saw; (3) a single tree rarely wins. The cure for (1) and (3) is to use many trees.</p>`},
  {h:'Random forests: a crowd of decorrelated trees', html:R`
    <p>If one tree is unstable, build <b>many</b> and let them vote (classification) or average (regression). A <b>random forest</b> makes the trees different from each other in two ways:</p>
    <ol><li><b>Bagging</b> (bootstrap aggregating): each tree trains on a different <b>bootstrap sample</b> — $n$ rows drawn <i>with replacement</i> from the $n$ training rows, so each tree sees about 63% of the distinct rows.</li>
    <li><b>Random feature subsets</b>: at every split the tree may only consider a random handful of the features (e.g. $\sqrt d$ of them), which stops all the trees from choosing the same dominant feature at the top.</li></ol>
    <p>Each tree on its own is deep, overfit and noisy; but their <i>errors point in different directions</i>, and averaging cancels them. The key quantity is the <b>correlation $\rho$</b> between the trees' predictions. If each tree's prediction has variance $\sigma^2$ and any two trees have correlation $\rho$, the average of $N$ trees has variance</p>
    $$\text{Var}\Big(\frac1N\sum_{t=1}^{N}\hat f_t\Big)=\rho\,\sigma^2+\frac{1-\rho}{N}\,\sigma^2$$
    <p>Two lessons. More trees only shrink the second term; the first term $\rho\sigma^2$ is a floor you cannot average away. So the whole design effort — bootstraps, random feature subsets — goes into <b>lowering $\rho$</b>. (And averaging leaves the <b>bias</b> of the trees unchanged, which is why the individual trees are grown deep, low-bias and high-variance.) Check the formula by simulation, and see how the floor depends on $\rho$:</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(0)
N, sigma2, rho = 100, 1.0, 0.3
shared = rng.normal(size=200000)
own = rng.normal(size=(200000, N))
preds = np.sqrt(rho)*shared[:, None] + np.sqrt(1-rho)*own     # N predictions, pairwise correlation rho
print("variance of one model :", round(preds[:, 0].var(), 3))
print("variance of the mean  :", round(preds.mean(axis=1).var(), 3))
print("formula rho*s2+(1-rho)*s2/N =", rho*sigma2 + (1-rho)*sigma2/N)
for rho in [0.0, 0.3, 0.9]:
    print(f"rho={rho}:", [round(rho + (1-rho)/n, 3) for n in (1, 10, 100, 1000)])
~~~
    ~~~out
variance of one model : 1.0
variance of the mean  : 0.308
formula rho*s2+(1-rho)*s2/N = 0.307
rho=0.0: [1.0, 0.1, 0.01, 0.001]
rho=0.3: [1.0, 0.37, 0.307, 0.301]
rho=0.9: [1.0, 0.91, 0.901, 0.9]
~~~
    <p>With independent models ($\rho=0$) a hundred of them cut variance 100-fold (1.0 → 0.01). With $\rho=0.3$, 100 trees only reach 0.307, and 1,000 trees give 0.301 — the floor. With $\rho=0.9$ the crowd is useless (0.9): <i>100 copies of the same opinion are one opinion</i>. This is the exact reason random forests inject randomness.</p>
    <p><b>Free extras.</b> Each tree never saw about 37% of the rows (its <b>out-of-bag</b>, OOB, rows), so scoring every row only with the trees that did not train on it gives a validation-style estimate with no separate split. And <b>feature importance</b> totals how much each feature's splits reduced impurity (use with caution: it favours high-cardinality and correlated features).</p>`},
  {h:'Gradient boosting: learn from your mistakes', html:R`
    <p>Random forests build trees <i>independently</i> and average. <b>Boosting</b> builds them <b>one after another</b>, each new tree specialising in what the ensemble so far still gets wrong. The trees are deliberately <b>shallow</b> (depth 2–6, even single-split "stumps"): each is a weak model, and the sum becomes strong.</p>
    <p>The idea for squared-error regression is just: <i>predict, measure what's left over, model the leftovers, add a small correction, repeat.</i></p>
    ~~~pseudo
F = mean(y)                                   # start: predict the average for everyone
repeat M times:
    residual = y - F(x)                       # what we still get wrong, per training row
    tree = fit_small_tree(x, residual)        # learn to predict the leftover error
    F = F + learning_rate * tree              # take a SMALL step toward fixing it
predict(x) = F(x)
~~~
    <p>The <b>learning rate</b> (shrinkage, e.g. 0.05–0.3) makes each tree contribute only a fraction of its correction, so no single tree can overfit much and many small steps generalise better than few big ones. <b>Why "gradient"?</b> For squared error $L=\frac12(y-F)^2$ the negative gradient with respect to the prediction is exactly the residual $y-F$. So each tree is one step of <i>gradient descent in function space</i>: instead of nudging parameters we nudge the prediction function in the direction that lowers the loss fastest. For other losses (log-loss for classification, absolute error, ranking losses) you fit the trees to that loss's negative gradient — e.g. $y-p$ for log-loss — and the same machinery applies.</p>`},
  {kind:'example', h:'Boosting by hand: five points, three rounds', html:R`
    <p>Data $x=[1,2,3,4,5]$, $y=[3,5,4,9,10]$; learning rate 0.5; each tree is a single split (a stump).</p>
    <p><b>Start:</b> $F_0=\bar y=6.2$ for everyone. <b>Round 1:</b> residuals $y-F_0=[-3.2,-1.2,-2.2,2.8,3.8]$. The best split is $x<3.5$: left leaf = mean of $[-3.2,-1.2,-2.2]=-2.2$, right leaf = mean of $[2.8,3.8]=3.3$. Update $F_1=F_0+0.5\cdot\text{tree}$: $6.2-1.1=5.1$ on the left, $6.2+1.65=7.85$ on the right; the MSE falls from 7.76 (predicting the mean) to 2.315. <b>Round 2</b> fits the new residuals, and so on:</p>
    ~~~python
import numpy as np
x = np.array([1., 2, 3, 4, 5]); y = np.array([3., 5, 4, 9, 10])
lr = 0.5
F = np.full(5, y.mean()); print("F0 =", F[0], " MSE", round(np.mean((y-F)**2), 3))
def stump(x, r):
    best = None
    for t in (x[:-1] + x[1:]) / 2:
        L, Rr = r[x < t], r[x >= t]
        sse = ((L - L.mean())**2).sum() + ((Rr - Rr.mean())**2).sum()
        if best is None or sse < best[0]: best = (sse, t, L.mean(), Rr.mean())
    return best
for m in range(1, 4):
    r = y - F
    sse, t, lv, rv = stump(x, r)
    pred = np.where(x < t, lv, rv)
    F = F + lr * pred
    print(f"round {m}: residuals {r.round(2)} split x<{t} leaves ({lv:.2f}, {rv:.2f}) -> F {F.round(2)}  MSE {np.mean((y-F)**2):.3f}")
~~~
    ~~~out
F0 = 6.2  MSE 7.76
round 1: residuals [-3.2 -1.2 -2.2  2.8  3.8] split x<3.5 leaves (-2.20, 3.30) -> F [5.1  5.1  5.1  7.85 7.85]  MSE 2.315
round 2: residuals [-2.1  -0.1  -1.1   1.15  2.15] split x<3.5 leaves (-1.10, 1.65) -> F [4.55 4.55 4.55 8.68 8.68]  MSE 0.954
round 3: residuals [-1.55  0.45 -0.55  0.32  1.32] split x<1.5 leaves (-1.55, 0.39) -> F [3.78 4.74 4.74 8.87 8.87]  MSE 0.503
~~~
    <p>The training MSE drops steadily with every round, which is the danger: keep going and the ensemble will start fitting noise. That is why boosting needs a stopping rule, usually <b>early stopping</b> (stop when validation error stops improving).</p>`},
  {h:'Forest versus boosting, side by side', html:R`
    <p>Both ensembles below are fitted to the same 1-D noisy wave and both beat a single tree — but by different routes. In the lab pick <b>single tree</b> first and watch the right-hand error curve: test error is U-shaped in depth. Switch to <b>random forest</b>: deep trees, averaged — the test error falls as trees are added and then <i>flattens</i> (a forest rarely gets worse with more trees). Switch to <b>gradient boosting</b>: error keeps going down on training data while test error bottoms out and creeps back up unless you stop; lowering the learning rate smooths it but needs more rounds.</p>`},
  {lab:'ensemble'},
  {h:'Real numbers: four models, one dataset', html:R`
    <p>3,000 rows, 20 features (6 informative, 2 redundant), a little label noise. 5-fold cross-validated accuracy, then the effect of the number of trees, the OOB score, importances, and early stopping in scikit-learn's <code>HistGradientBoostingClassifier</code> (a fast, XGBoost-style boosted tree model):</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
X, y = make_classification(n_samples=3000, n_features=20, n_informative=6, n_redundant=2, n_clusters_per_class=3, flip_y=0.03, class_sep=1.0, random_state=0)
print("model                      5-fold CV accuracy")
for name, m in [("logistic regression", LogisticRegression(max_iter=2000)),
                ("one deep tree", DecisionTreeClassifier(random_state=0)),
                ("random forest (300)", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)),
                ("gradient boosting", HistGradientBoostingClassifier(random_state=0))]:
    s = cross_val_score(m, X, y, cv=5)
    print(f"{name:26s} {s.mean():.3f} ± {s.std():.3f}")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=1)
print("trees  test_acc")
for n in [1, 5, 25, 100, 400]:
    rf = RandomForestClassifier(n_estimators=n, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
    print(f"{n:5d}  {rf.score(X_te, y_te):.3f}")
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
print("OOB score:", round(rf.oob_score_, 3), " test:", round(rf.score(X_te, y_te), 3))
print("top-3 features by importance:", np.argsort(rf.feature_importances_)[::-1][:3], np.sort(rf.feature_importances_)[::-1][:3].round(3))
hgb = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=0).fit(X_tr, y_tr)
print("boosting stopped at", hgb.n_iter_, "rounds; test acc", round(hgb.score(X_te, y_te), 3))
~~~
    ~~~out
model                      5-fold CV accuracy
logistic regression        0.770 ± 0.008
one deep tree              0.792 ± 0.009
random forest (300)        0.866 ± 0.011
gradient boosting          0.861 ± 0.009
trees  test_acc
    1  0.724
    5  0.809
   25  0.852
  100  0.860
  400  0.854
OOB score: 0.862  test: 0.858
top-3 features by importance: [ 4 18 12] [0.164 0.162 0.093]
boosting stopped at 105 rounds; test acc 0.857
~~~
    <p><b>What to read here.</b> The data's classes are made of several clusters each, so a straight-line model (77%) struggles, one deep tree gets 79%, and the two ensembles reach about <b>86–87%</b>: roughly a 7-point jump from "many trees instead of one". Forest accuracy rises from 72% (1 tree) to 85% by 25 trees and then flattens (85–86% for 100–400): adding trees is safe, with diminishing returns. The OOB score (0.862) predicts the real test score (0.858) almost exactly without a separate validation set. Boosting with early stopping halted at 105 of at most 1,000 rounds. The ± values (≈1%) tell you forest and boosting are statistically tied here; boosting usually wins when tuned, forests are more forgiving out of the box.</p>
    <p><b>Libraries.</b> <b>XGBoost</b>, <b>LightGBM</b> and <b>CatBoost</b> are optimised gradient-boosting libraries (histogram binning, regularised trees, GPU support, native handling of missing values or categories). They dominate tabular-data competitions and much production work. The hyper-parameters that matter most: <code>learning_rate</code> (lower = better but slower), number of trees (set high, use early stopping), <code>max_depth</code> / leaves (3–8), <code>subsample</code> and column subsampling (0.5–0.9; extra randomness reduces variance), and the L2 penalty on leaf values.</p>`},
  {h:'Which model should I reach for?', html:R`
    <table><tr><th>model</th><th>strengths</th><th>weaknesses</th><th>typical use</th></tr>
    <tr><td>Linear / logistic regression</td><td>fast, interpretable, great baseline, extrapolates, works with few rows</td><td>only straight-line relationships unless you engineer features</td><td>first baseline; high-dimensional sparse data (text)</td></tr>
    <tr><td>Single decision tree</td><td>readable rules, no scaling</td><td>overfits, unstable</td><td>explanation, small data</td></tr>
    <tr><td>Random forest</td><td>robust, few knobs, built-in OOB estimate, hard to wreck</td><td>bigger and slower than boosting for the same accuracy; no extrapolation</td><td>strong default on tabular data</td></tr>
    <tr><td>Gradient boosting (XGBoost, LightGBM…)</td><td>usually the most accurate on tabular data</td><td>more tuning, can overfit if run too long</td><td>competitions, ranking, fraud, forecasting features</td></tr>
    <tr><td>Neural network</td><td>images, audio, text, huge data, learned features</td><td>data-hungry; on small tabular data often loses to boosted trees</td><td>section 3 of the roadmap</td></tr></table>
    <div class="callout"><b>In LLMs:</b> trees are not inside Transformers, but the ideas rhyme. <i>Averaging</i> many noisy models reappears in dropout, ensembling checkpoints and self-consistency decoding (sample several answers, take the majority). <i>Boosting's</i> "keep a running sum and add a small learned correction to it" has the shape of a Transformer's residual stream, $\mathbf{x}\leftarrow\mathbf{x}+f(\mathbf{x})$ — an analogy, not an identity, but a useful one. And in applied LLM systems, boosted trees commonly do the unglamorous jobs: ranking retrieved documents, spam and abuse scoring, predicting which requests will need a bigger model.</div>`},
  {h:'Going deeper: where the variance formula comes from', html:R`
    <p>Let $\hat f_1,\dots,\hat f_N$ each have variance $\sigma^2$ and pairwise correlation $\rho$, so $\text{Cov}(\hat f_i,\hat f_j)=\rho\sigma^2$ for $i\ne j$. The variance of the average is</p>
    $$\text{Var}\Big(\frac1N\sum_i\hat f_i\Big)=\frac1{N^2}\Big[\underbrace{N\sigma^2}_{\text{N variances}}+\underbrace{N(N-1)\rho\sigma^2}_{\text{ordered pairs}}\Big]=\frac{\sigma^2}{N}+\frac{N-1}{N}\rho\sigma^2=\rho\sigma^2+\frac{1-\rho}{N}\sigma^2.$$
    <p><b>Worked:</b> $\sigma^2=4$, $\rho=0.5$, $N=100$: $0.5\cdot4+0.5\cdot4/100=2+0.02=2.02$ — the crowd of 100 has about half the variance of one tree, <i>not</i> 1/100th. To make the forest better you must lower $\rho$ (smaller random feature subsets, more distinct bootstrap samples) even at the price of each tree getting a little worse.</p>`},
 ],
 terms:[
  ['Decision tree','Model that predicts by routing an example through yes/no questions on features to a leaf.'],
  ['Split / threshold','One question: "is feature $j$ below value $t$?"'],
  ['Gini impurity','$1-\\sum p_k^2$: 0 for a pure group, 0.5 for a 50/50 two-class group.'],
  ['Information gain','Reduction in (weighted) impurity achieved by a split.'],
  ['Bagging / bootstrap','Training each model on a random sample drawn with replacement, then averaging.'],
  ['Random forest','Bagged deep trees that also use random feature subsets at each split.'],
  ['Out-of-bag (OOB)','Rows a tree did not see in its bootstrap sample; used for a free validation score.'],
  ['Gradient boosting','Adding shallow trees one at a time, each fitted to the current residuals (negative gradient of the loss).'],
  ['Learning rate (shrinkage)','Fraction of each tree\'s correction that is actually added.'],
  ['Early stopping','Stop adding trees when validation error stops improving.']],
 takeaways:[
  'A tree = greedy sequence of axis-aligned splits chosen to reduce impurity; deep trees memorise and are unstable.',
  'Random forest = many deep, decorrelated trees averaged: variance $=\\rho\\sigma^2+\\frac{1-\\rho}{N}\\sigma^2$, so lowering correlation is the whole game; more trees never hurt much.',
  'Gradient boosting = many shallow trees built sequentially, each fitting the remaining error; needs a small learning rate and early stopping.',
  'On tabular data, boosted trees are usually the strongest; always compare with a linear baseline.'],
 links:[['MLU-Explain — Decision Trees','https://mlu-explain.github.io/decision-tree/'],['MLU-Explain — Random Forest','https://mlu-explain.github.io/random-forest/'],['scikit-learn — Ensembles: gradient boosting, random forests, bagging','https://scikit-learn.org/stable/modules/ensemble.html'],['XGBoost documentation — Introduction to Boosted Trees','https://xgboost.readthedocs.io/en/stable/tutorials/model.html'],['Breiman — Random Forests (2001)','https://link.springer.com/article/10.1023/A:1010933404324']],
 check:[
  ['A node holds 3 positive and 1 negative example. Compute its Gini impurity. What would it be if it held 2 and 2?', R`<p>$p=(0.75,0.25)$: $G=1-(0.5625+0.0625)=0.375$. For 2 and 2: $G=1-(0.25+0.25)=0.5$ — the maximum for two classes. For 4 and 0: $G=0$.</p>`],
  ['A parent node with 4 positives and 4 negatives is split into a left child with 3 positives and 1 negative, and a right child with 1 positive and 3 negatives. What is the gain?', R`<p>Parent $G=0.5$. Each child has $G=0.375$ (as above). Weighted children: $\frac48\cdot0.375+\frac48\cdot0.375=0.375$. Gain $=0.5-0.375=0.125$. A split that produced $[4,0]$ and $[0,4]$ would have gain 0.5.</p>`],
  ['Each tree in a forest has prediction variance $\\sigma^2=4$ and pairwise correlation $\\rho=0.5$. What is the variance of the average of 100 trees? Of 10,000 trees? Why does it not reach 0?', R`<p>$N=100$: $0.5\cdot4+\frac{0.5}{100}\cdot4=2.02$. $N=10{,}000$: $2+0.0002=2.0002$. The first term $\rho\sigma^2=2$ does not shrink with $N$: the trees share errors (they see the same data and features), and averaging only removes the part of each tree's error that is independent of the others.</p>`],
  ['Boosting with learning rate 0.5 and stumps. Data $y=[2,4,9]$ at $x=[1,2,3]$. Starting from the mean, what is $F_1$ if the first stump splits $x<1.5$ vs $x\\ge1.5$?', R`<p>$F_0=5$; residuals $[-3,-1,4]$. Left leaf (x=1): $-3$. Right leaf (x=2,3): mean of $[-1,4]=1.5$. $F_1=F_0+0.5\cdot\text{tree}=[5-1.5,\;5+0.75,\;5+0.75]=[3.5,\,5.75,\,5.75]$. MSE falls from $\frac{9+1+16}3=8.67$ to $\frac{2.25+3.0625+10.5625}3=5.29$.</p>`],
  ['Why can a regression tree not predict a house price above the highest price in its training data, and why does a linear model not have this problem?', R`<p>Every leaf predicts the <i>average of the training targets</i> that landed in it, so predictions can never exceed the largest training average. A linear model continues the line: $\hat y=\mathbf{w}\cdot\mathbf{x}+b$ grows with $\mathbf{x}$ without limit — which can be right (a bigger house really is pricier) or silly (extrapolating far outside the data). Trees fail "gracefully flat", linear models fail "gracefully straight".</p>`]]};

/* ------------------------------------------------------------------ 4 */
const S4={id:'unsupervised',title:'k-means, PCA, embeddings intuition',
 hook:'No labels, no problem: find groups (k-means), find the few directions that carry most of the information (PCA), and see how both lead to embeddings — the vectors that represent meaning inside every LLM.',
 blocks:[
  {h:'Structure without labels', html:R`
    <p><b>Unsupervised learning</b> works with inputs only. There is nothing to be "right" about, so what is it good for?</p>
    <ul><li><b>Exploration</b>: do my customers fall into natural segments? are there odd records?</li>
    <li><b>Compression</b>: 1,000 correlated columns often hide 20 real degrees of freedom.</li>
    <li><b>Preparation</b>: cluster IDs or compressed coordinates become features for a supervised model; tidy low-dimensional views make debugging possible.</li>
    <li><b>Representation</b>: learn a vector for each item such that similar items get nearby vectors — embeddings (last part of this section).</li></ul>
    <p>Two workhorses: <b>k-means</b> (group the points) and <b>PCA</b> (re-describe the points with fewer, better coordinates).</p>`},
  {h:'k-means clustering', html:R`
    <p><b>Idea.</b> Pick the number of groups $k$. Each group is represented by a <b>centroid</b> (its average point). A good clustering has every point close to its own group's centroid. The algorithm (<b>Lloyd's algorithm</b>) is two alternating moves:</p>
    ~~~pseudo
choose k starting centroids (e.g. k random data points)
repeat until the assignments stop changing:
    assign: give each point to its NEAREST centroid
    update: move each centroid to the MEAN of the points assigned to it
~~~
    <p>It minimises the <b>inertia</b> (also called within-cluster sum of squares): $\;J=\sum_{i}\lVert\mathbf{x}_i-\boldsymbol{\mu}_{c(i)}\rVert^2$, the total squared distance from each point to its centroid. Each of the two moves can only lower $J$ (assigning to the nearest centroid cannot increase it; the mean is the point minimising squared distance to a group), so the process must settle — in a <i>local</i> minimum, not necessarily the best one.</p>
    <div class="analogy"><b>Picture it:</b> placing $k$ pizza shops in a city. Each resident goes to the nearest shop (assign); each shop then moves to the centre of its customers (update); residents re-pick the nearest shop; repeat until nobody changes their mind.</div>`},
  {kind:'example', h:'k-means by hand: six points, two clusters', html:R`
    <p>Points A(1,1), B(1.5,2), C(3,4), D(5,7), E(3.5,5), F(4.5,5). Start with centroids at A and D.</p>
    <p><b>Assign.</b> Nearest centroid: A and B are clearly closest to centroid 1 (at A), E and F to centroid 2 (at D); C(3,4) is exactly equidistant ($\sqrt{13}$) from both, and the tie goes to the first centroid, so A, B, C form group 1 and D, E, F group 2. <b>Inertia at this point</b> = sum of squared distances to those centroids = 24.75. <b>Update.</b> Centroid 1 = mean of A, B, C $=\big(\tfrac{1+1.5+3}{3},\tfrac{1+2+4}{3}\big)=(1.833,2.333)$. Centroid 2 = mean of D, E, F $=(4.333,5.667)$. <b>Assign again:</b> the same groups — nothing changes, so we have converged; the inertia is now 10.667. Check with code:</p>
    ~~~python
import numpy as np
P = np.array([[1,1],[1.5,2],[3,4],[5,7],[3.5,5],[4.5,5]])
names = "ABCDEF"
C = P[[0, 3]].copy()
print("start centroids:", C.tolist())
for it in range(1, 5):
    d = np.linalg.norm(P[:, None] - C[None], axis=2)
    a = d.argmin(1)
    inertia = (d[np.arange(6), a]**2).sum()
    print(f"iter {it}: assign {[names[i]+'->'+str(a[i]) for i in range(6)]}  inertia (before update) {inertia:.3f}")
    newC = np.array([P[a == k].mean(0) for k in range(2)])
    print("        new centroids:", newC.round(3).tolist())
    if np.allclose(newC, C): print("converged"); break
    C = newC
~~~
    ~~~out
start centroids: [[1.0, 1.0], [5.0, 7.0]]
iter 1: assign ['A->0', 'B->0', 'C->0', 'D->1', 'E->1', 'F->1']  inertia (before update) 24.750
        new centroids: [[1.833, 2.333], [4.333, 5.667]]
iter 2: assign ['A->0', 'B->0', 'C->0', 'D->1', 'E->1', 'F->1']  inertia (before update) 10.667
        new centroids: [[1.833, 2.333], [4.333, 5.667]]
converged
~~~
    <p>Step through the same procedure in the lab. The shaded regions show which centre "owns" each part of the plane (the boundaries are straight lines — perpendicular bisectors between centroids).</p>`},
  {lab:'kmeans'},
  {h:'Choosing k, initialisation, and where k-means breaks', html:R`
    <p><b>Choosing $k$.</b> There is no single right answer. Two common tools: the <b>elbow</b> — plot inertia against $k$; it always falls as $k$ grows (more centroids, shorter distances), but when real structure is exhausted the drop becomes slow, giving a bend; and the <b>silhouette score</b> — for each point compare $a$ = its mean distance to its own cluster with $b$ = its mean distance to the nearest <i>other</i> cluster, score $\frac{b-a}{\max(a,b)}\in[-1,1]$ (near 1: well inside its cluster; near 0: on a border; negative: probably misassigned), then average. Ideally also ask: does a cluster mean something to the business?</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
X, _ = make_blobs(n_samples=600, centers=4, cluster_std=1.1, random_state=7)
def kmeans(X, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = np.linalg.norm(X[:, None] - C[None], axis=2).argmin(1)
        newC = np.array([X[a == j].mean(0) if np.any(a == j) else C[j] for j in range(k)])
        if np.allclose(newC, C): break
        C = newC
    return C, a, ((X - C[a])**2).sum()
C, a, inertia = kmeans(X, 4)
print("from-scratch inertia:", round(inertia, 1))
print("sklearn inertia     :", round(KMeans(4, n_init=10, random_state=0).fit(X).inertia_, 1))
print("k  inertia  silhouette")
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"{k}  {km.inertia_:8.1f}  {silhouette_score(X, km.labels_):.3f}")
bad = [round(KMeans(4, init='random', n_init=1, random_state=s).fit(X).inertia_, 1) for s in range(8)]
print("single random inits (n_init=1):", bad)
~~~
    ~~~out
from-scratch inertia: 1364.2
sklearn inertia     : 1364.2
k  inertia  silhouette
2   18585.9  0.580
3    5486.7  0.751
4    1364.2  0.792
5    1234.2  0.664
6    1109.8  0.545
7     984.8  0.439
8     863.1  0.341
single random inits (n_init=1): [1364.2, 5370.7, 5365.0, 5363.7, 14338.0, 1364.2, 1364.2, 5362.6]
~~~
    <p><b>Reading it.</b> Inertia falls 18,586 → 5,487 → 1,364 from $k=2$ to 4, then barely moves (1,234 at $k=5$): a sharp elbow at the true $k=4$, and the silhouette peaks there too (0.792). <b>Initialisation matters:</b> eight single random starts gave the best answer (1364.2) only 3 times; the others got stuck near 5,365 or even at 14,338 — two centroids sharing one blob while another blob has none. Remedies: run several restarts and keep the lowest inertia (<code>n_init</code>) and use <b>k-means++</b>, which picks the starting centroids spread far apart (the default in scikit-learn).</p>
    <p><b>Where k-means breaks.</b> It assumes clusters are roughly round, similarly sized blobs of similar density (try "two rings" or "uneven blobs" in the lab); it is pulled by outliers (means are not robust); and it uses straight-line distance, so <b>feature scales matter</b>: income in dollars (tens of thousands) versus age (tens) would make income the only thing that counts — standardise first. Alternatives exist (Gaussian mixtures, DBSCAN, hierarchical clustering) but k-means is the fast, standard first try.</p>
    <div class="callout"><b>In LLMs:</b> k-means is a quiet workhorse around LLM systems. <b>Vector search</b> engines (the retrieval half of RAG) cluster millions of embedding vectors with k-means so a query only has to be compared with the nearest few clusters (IVF indexes), and <b>product quantization</b> compresses vectors by running k-means separately on slices of each vector. The same "snap each vector to the nearest of $k$ learned centres" idea (<i>vector quantisation</i>) underlies the discrete image and audio tokens of some generative models.</div>`},
  {h:'PCA: find the directions that matter', html:R`
    <p>Real data with many columns is usually <b>redundant</b>: height and arm length move together, as do the prices of similar stocks or neighbouring pixels. <b>Principal component analysis (PCA)</b> re-expresses the data in a new set of perpendicular axes, ordered by how much the data <b>varies</b> along them, so you can keep the first few and drop the rest with little loss.</p>
    <p><b>Variance as information.</b> A direction along which the points are spread widely distinguishes them well; a direction along which they all sit at nearly the same value tells you almost nothing. PCA seeks the direction (a unit vector $\mathbf{u}$) that maximises the <b>variance of the projections</b> $\mathbf{u}\cdot\mathbf{x}_i$ — the "shadows" of the points on that line (the dot-product-as-shadow idea from Math for AI). That direction is <b>PC1</b>. Then PC2 is the best direction <i>perpendicular</i> to PC1, and so on.</p>
    <p><b>The recipe.</b> (1) <b>Centre</b> the data (subtract each column's mean). (2) Compute the <b>covariance matrix</b> $S=\frac1{n-1}X_c^\top X_c$: entry $S_{jk}$ says how much features $j$ and $k$ vary together (diagonal = each feature's variance). (3) Find the <b>eigenvectors</b> of $S$: directions $\mathbf{u}$ with $S\mathbf{u}=\lambda\mathbf{u}$. The eigenvector with the largest eigenvalue $\lambda_1$ is PC1, and its eigenvalue <i>is</i> the variance along it. Because $S$ is symmetric, the eigenvectors are automatically perpendicular. (4) Project: the new coordinates ("scores") are $X_c\,U$.</p>
    <p>The <b>explained variance ratio</b> $\lambda_k/\sum_j\lambda_j$ tells you what share of the total spread each component carries.</p>`},
  {kind:'example', h:'PCA by hand: five points in 2-D', html:R`
    <p>Points $(1,2),(2,1),(3,4),(4,3),(5,5)$. The mean is $(3,3)$. Centred: $(-2,-1),(-1,-2),(0,1),(1,0),(2,2)$.</p>
    <p>Covariance: $S_{xx}=\frac{4+1+0+1+4}{4}=2.5$, $S_{yy}=\frac{1+4+1+0+4}{4}=2.5$, $S_{xy}=\frac{2+2+0+0+4}{4}=2$. So $S=\begin{bmatrix}2.5&2\\2&2.5\end{bmatrix}$.</p>
    <p>Eigenvalues solve $\det(S-\lambda I)=(2.5-\lambda)^2-4=0\Rightarrow\lambda=2.5\pm2$, i.e. $\lambda_1=4.5,\ \lambda_2=0.5$. Eigenvectors: for 4.5, $(S-4.5I)\mathbf{u}=0$ gives $u_x=u_y$, so $\mathbf{u}_1=\frac1{\sqrt2}(1,1)$; for 0.5, $\mathbf{u}_2=\frac1{\sqrt2}(1,-1)$. Explained variance: $4.5/5=\mathbf{90\%}$ and $10\%$. The data mostly runs along the diagonal $y=x$; PC1 is that diagonal. Projected scores on PC1: $(-2,-1)\to(-3)/\sqrt2=-2.121$, and so on. NumPy agrees, and the SVD route (below) matches too:</p>
    ~~~python
import numpy as np
X = np.array([[1,2],[2,1],[3,4],[4,3],[5,5]], float)
mu = X.mean(0); Xc = X - mu
print("mean:", mu, "\ncentred:\n", Xc)
S = Xc.T @ Xc / (len(X) - 1)
print("covariance:\n", S)
vals, vecs = np.linalg.eigh(S)
print("eigenvalues:", vals[::-1].round(4), " eigenvectors (columns, big first):\n", vecs[:, ::-1].round(4))
print("explained variance ratio:", (vals[::-1] / vals.sum()).round(4))
print("scores on PC1:", (Xc @ vecs[:, -1]).round(3))
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print("SVD: s^2/(n-1) =", (s**2 / (len(X)-1)).round(4), " Vt[0] =", Vt[0].round(4))
~~~
    ~~~out
mean: [3. 3.] 
centred:
 [[-2. -1.]
 [-1. -2.]
 [ 0.  1.]
 [ 1.  0.]
 [ 2.  2.]]
covariance:
 [[2.5 2. ]
 [2.  2.5]]
eigenvalues: [4.5 0.5]  eigenvectors (columns, big first):
 [[ 0.7071 -0.7071]
 [ 0.7071  0.7071]]
explained variance ratio: [0.9 0.1]
scores on PC1: [-2.121 -2.121  0.707  0.707  2.828]
SVD: s^2/(n-1) = [4.5 0.5]  Vt[0] = [0.7071 0.7071]
~~~
    <p>(The sign of an eigenvector is arbitrary — $\mathbf{u}$ and $-\mathbf{u}$ describe the same line — so libraries may print $-0.7071$ where we wrote $+0.7071$.) Use the lab to <i>see</i> what PCA optimises: turn the line, and the "variance kept" curve peaks exactly at PC1.</p>`},
  {lab:'pca'},
  {h:'In three dimensions, and in practice', html:R`
    <p>The same recipe works in any number of dimensions; the picture is a cloud shaped like a flattened ellipsoid. PC1 is its longest axis, PC2 the next, PC3 the thinnest. Keeping the top two means <b>flattening</b> the cloud onto its widest plane. In the lab below the cloud hugs a tilted sheet; slide <b>flatten</b> and see how little the points move (the dashed segments are the discarded PC3 offsets), then "look down PC3" for the 2-D view PCA would give you.</p>`},
  {lab:'pca3d'},
  {h:'PCA on real data: 64 pixels → a handful of numbers', html:R`
    <p>The built-in <i>digits</i> dataset has 1,797 handwritten digits, each an 8×8 grid of grey values = 64 features. How many components do we need?</p>
    ~~~python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
print("digits:", X.shape)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
print("first 5 explained ratios:", pca.explained_variance_ratio_[:5].round(3))
for t in (0.8, 0.9, 0.95):
    print(f"components for {int(t*100)}% variance:", int(np.searchsorted(cum, t) + 1))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
for k in (2, 10, 21, 64):
    p = PCA(k).fit(X_tr)
    clf = LogisticRegression(max_iter=3000).fit(p.transform(X_tr), y_tr)
    print(f"{k:2d} components -> test accuracy {clf.score(p.transform(X_te), y_te):.3f}")
~~~
    ~~~out
digits: (1797, 64)
first 5 explained ratios: [0.149 0.136 0.118 0.084 0.058]
components for 80% variance: 13
components for 90% variance: 21
components for 95% variance: 29
 2 components -> test accuracy 0.580
10 components -> test accuracy 0.924
21 components -> test accuracy 0.943
64 components -> test accuracy 0.954
~~~
    <p>The first component alone carries 15% of all variance, and <b>21 of 64 numbers</b> carry 90%. A classifier fed only 10 components (a sixth of the original inputs) reaches 92.4% accuracy vs 95.4% with all 64; with only 2 components it drops to 58% — a picture in two dimensions cannot hold ten digit classes. (Note PCA was fitted on the <b>training</b> rows only, then applied to the test rows — the leakage rule from section 1.)</p>
    <p><b>Cautions.</b> (1) PCA is sensitive to <b>scale</b>: standardise unless features share units (a column in dollars would dominate the variance). (2) It is <b>linear</b>: it finds flat sheets, not curved surfaces. (3) Components are mixtures of the original features and rarely have a plain name. (4) It is <b>unsupervised</b>: high-variance directions need not be the predictive ones, so a low-variance component can still be exactly what a classifier needs. (5) Check explained variance before throwing components away.</p>`},
  {h:'Embeddings: coordinates where distance means similarity', html:R`
    <p>How do you give a computer the <i>meaning</i> of a word, a sentence, a song or a customer? Not as an ID number — the number 4,182 for "cat" and 4,183 for "cart" suggests a relationship that does not exist. The modern answer: map each item to a <b>vector</b> of a few hundred numbers (an <b>embedding</b>) so that <b>similar items land close together</b>, and "close" is measured by cosine similarity (Math for AI, section 1).</p>
    <p>The progression, from crude to learned:</p>
    <table><tr><th>representation</th><th>how</th><th>similarity</th></tr>
    <tr><td><b>one-hot</b></td><td>a vector as long as the vocabulary, with a single 1</td><td>every word equally unrelated to every other (all dot products 0)</td></tr>
    <tr><td><b>counts / TF-IDF</b></td><td>how often each word appears in a document, down-weighting common words</td><td>two documents match only if they share <i>words</i>; "cat" and "kitten" count as unrelated</td></tr>
    <tr><td><b>PCA/SVD of those counts</b> (LSA)</td><td>compress the counts to a few directions</td><td>words that co-occur get blended into shared directions, so synonyms start to agree</td></tr>
    <tr><td><b>learned embeddings</b></td><td>vectors are parameters, trained so that a prediction task (predict neighbours, predict the next token) goes well</td><td>geometry that captures grammar, topics, analogies</td></tr></table>
    <p><b>A tiny demonstration of the step from counts to compressed vectors.</b> Eight short sentences, four about pets, four about finance. TF-IDF turns each into a 25-dimensional count vector; then SVD (PCA's cousin for sparse data) compresses to just 2 numbers:</p>
    ~~~python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
docs = ["the cat chased the mouse", "a kitten chased a mouse", "dogs and cats are pets", "the dog chased the cat",
        "stocks fell as interest rates rose", "the bank raised interest rates", "investors sold stocks and bonds", "bond yields rose as the bank acted"]
tf = TfidfVectorizer().fit_transform(docs)
print("tf-idf matrix:", tf.shape, "(docs x vocabulary)")
print("cosine(doc0, doc1) raw tf-idf:", cosine_similarity(tf[0], tf[1])[0, 0].round(3), " cosine(doc0, doc3):", cosine_similarity(tf[0], tf[3])[0, 0].round(3))
Z = TruncatedSVD(2, random_state=0).fit_transform(tf)
Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
print("2-D coordinates:"); print(Z.round(2))
S = Zn @ Zn.T
print("cosine in 2-D, doc0 vs others:", S[0].round(2))
print("cosine in 2-D, doc4 vs others:", S[4].round(2))
~~~
    ~~~out
tf-idf matrix: (8, 25) (docs x vocabulary)
cosine(doc0, doc1) raw tf-idf: 0.437  cosine(doc0, doc3): 0.77
2-D coordinates:
[[ 0.88 -0.33]
 [ 0.46 -0.39]
 [ 0.    0.09]
 [ 0.82 -0.26]
 [ 0.26  0.75]
 [ 0.5   0.52]
 [ 0.04  0.27]
 [ 0.43  0.49]]
cosine in 2-D, doc0 vs others: [ 1.    0.94 -0.3   1.   -0.02  0.39 -0.22  0.36]
cosine in 2-D, doc4 vs others: [-0.02 -0.36  0.96  0.03  1.    0.91  0.98  0.93]
~~~
    <p><b>Interpreting the numbers.</b> "the cat chased the mouse" (doc 0) and "a kitten chased a mouse" (doc 1) share only the words <i>chased</i> and <i>mouse</i>, so their raw TF-IDF cosine is just 0.437. After squeezing to two dimensions their cosine is <b>0.94</b>: the compression learned a "pets and chasing" direction from the whole corpus. The other pet sentence about a dog chasing a cat (doc 3) lands at cosine 1.00 with doc 0, while the finance sentences score between −0.02 and 0.39 against it; and the finance sentences agree with each other: doc 4 has cosines 0.91, 0.98 and 0.93 with docs 5, 6, 7. Two topics became two directions — with 2 numbers per sentence instead of 25.</p>
    <p><b>A warning built into the output.</b> Doc 2, "dogs and cats are pets", shares almost no words with the rest, so these two directions barely represent it: its 2-D vector has length 0.09 against 0.27–0.94 for the others. Its cosine with a finance sentence (0.96) is meaningless — cosine ignores length and blows a near-zero vector up to unit size. Small corpora give rough maps, and a tiny vector is a sign that the representation has nothing to say about that item.</p>
    <p>Real embeddings replace this counting with a <i>trained</i> network, hundreds or thousands of dimensions, and billions of examples, but the use is identical: represent, then measure cosine similarity. Explore how cosine and raw dot product behave on a toy embedding space (from Math for AI):</p>`},
  {lab:'embed'},
  {h:'Seeing high-dimensional embeddings: handle with care', html:R`
    <p>To look at 768-dimensional vectors people squash them to 2-D with PCA or non-linear methods such as <b>t-SNE</b> and <b>UMAP</b>. PCA preserves global variance structure faithfully but may overlap clusters. t-SNE and UMAP make neat separated islands, but <b>cluster sizes, distances <i>between</i> islands and shapes are not reliable</b>; the plot depends on settings (perplexity, random seed). Use them to get a feel and to spot obvious problems — never as proof that two groups are or are not similar; measure that in the original space.</p>
    <div class="callout"><b>In LLMs:</b> every token enters a Transformer as an embedding — a row of a learned matrix — and the first layer is exactly "look up a vector". The training signal (predict the next token) is what makes the geometry meaningful. <b>Sentence/document embedding models</b> produce one vector per passage, and RAG retrieval is "embed the question, return the passages with highest cosine similarity". Dimensionality reduction and clustering then help you inspect, de-duplicate and organise those vectors.</div>`},
  {h:'Going deeper: PCA equals SVD, and the price of dropping a component', html:R`
    <p>Take the centred data matrix $X_c$ (rows = points) and compute its <b>singular value decomposition</b> $X_c=U\Sigma V^\top$. The columns of $V$ are the principal directions, and the eigenvalues are $\lambda_k=\sigma_k^2/(n-1)$ — in the example above $s^2/(n-1)=[4.5,\,0.5]$, exactly the eigenvalues found by hand. This is the numerically preferred route (no need to form $X^\top X$) and what libraries use.</p>
    <p><b>Reconstruction error.</b> If you keep only the first $m$ components and rebuild each point, the squared error summed over all points is $(n-1)\sum_{k>m}\lambda_k$ — the discarded variance, exactly. Keep only PC1 in the 5-point example: $4\cdot0.5=2.0$ in total, i.e. $2.0/5=0.4$ per point. Computing it directly:</p>
    ~~~python
import numpy as np
X = np.array([[1,2],[2,1],[3,4],[4,3],[5,5]], float)
Xc = X - X.mean(0)
u = np.array([1, 1]) / np.sqrt(2)
proj = np.outer(Xc @ u, u)
print("reconstruction from PC1 only:\n", (proj + X.mean(0)).round(2))
err = ((Xc - proj)**2).sum(1)
print("squared error per point:", err.round(3), " total:", err.sum().round(3), " mean:", err.mean().round(3))
print("sum of discarded eigenvalue * (n-1):", 0.5 * 4)
~~~
    ~~~out
reconstruction from PC1 only:
 [[1.5 1.5]
 [1.5 1.5]
 [3.5 3.5]
 [3.5 3.5]
 [5.  5. ]]
squared error per point: [0.5 0.5 0.5 0.5 0. ]  total: 2.0  mean: 0.4
sum of discarded eigenvalue * (n-1): 2.0
~~~
    <p>Total error 2.0 = $0.5\times4$ ✓. So "how many components to keep?" is a statement about how much discarded variance you can afford: keep enough to reach, say, 90–95% explained variance, or as many as your downstream model benefits from (validate it!).</p>`},
 ],
 terms:[
  ['Unsupervised learning','Finding structure in unlabelled data.'],
  ['Centroid','The mean point of a cluster.'],
  ['k-means / inertia','Algorithm alternating assign-to-nearest and move-to-mean / the total squared distance to the assigned centroids.'],
  ['Silhouette score','How well a point fits its own cluster relative to the next best: $(b-a)/\\max(a,b)$.'],
  ['k-means++','Initialisation that spreads the starting centroids out.'],
  ['Covariance matrix','Table of how pairs of features vary together; its diagonal holds the variances.'],
  ['Principal component','A direction of maximal variance; eigenvector of the covariance matrix.'],
  ['Explained variance ratio','Share of total variance carried by one component.'],
  ['Embedding','A learned vector for an item such that similar items are near each other.'],
  ['t-SNE / UMAP','Non-linear 2-D visualisation methods; local neighbourhoods are meaningful, global distances are not.']],
 takeaways:[
  'k-means: assign each point to its nearest centroid, move centroids to cluster means, repeat; minimises inertia but only finds a local optimum, so restart or use k-means++, scale features, and expect round clusters.',
  'PCA: centre → covariance → eigenvectors; the top eigenvectors are the directions of maximal variance, and eigenvalues are the variance along them.',
  'Keep enough components to retain e.g. 90–95% of the variance; fit PCA on training data only; standardise first.',
  'An embedding turns "meaning" into geometry: items that are similar get nearby vectors, compared with cosine similarity — the representation inside every LLM and every RAG system.'],
 links:[['StatQuest — PCA step-by-step (video)','https://www.youtube.com/watch?v=FgakZw6K1QQ'],['scikit-learn — Decomposing signals: PCA and friends','https://scikit-learn.org/stable/modules/decomposition.html'],['Wikipedia — Principal component analysis','https://en.wikipedia.org/wiki/Principal_component_analysis'],['Distill — How to Use t-SNE Effectively','https://distill.pub/2016/misread-tsne/'],['scikit-learn — Clustering (k-means and alternatives)','https://scikit-learn.org/stable/modules/clustering.html'],['Google — Embeddings (Machine Learning Crash Course)','https://developers.google.com/machine-learning/crash-course/embeddings']],
 check:[
  ['One-dimensional points $1,2,9,10$ with starting centroids at 1 and 2. Run k-means to convergence and give the final inertia.', R`<p>Assign: 1 → A (distance 0 vs 1); 2 → B; 9, 10 → B. Update: A = 1; B = mean(2, 9, 10) = 7. Assign: 1 → A; 2 is 1 from A and 5 from B → A; 9, 10 → B. Update: A = mean(1, 2) = 1.5; B = mean(9, 10) = 9.5. Assign: unchanged → converged. Inertia $=0.5^2+0.5^2+0.5^2+0.5^2=\mathbf{1.0}$. Note the unlucky start (both centroids in the left blob) still ended well here, but with other data it would get stuck — hence restarts.</p>`],
  ['A 2-D dataset has covariance matrix $\\begin{bmatrix}4&0\\\\0&1\\end{bmatrix}$. What are the principal components and the explained variance ratios?', R`<p>The matrix is already diagonal, so the eigenvectors are the coordinate axes: PC1 = the $x$-axis $(1,0)$ with eigenvalue 4, PC2 = the $y$-axis $(0,1)$ with eigenvalue 1. Ratios $4/5=80\%$ and $1/5=20\%$. (Features uncorrelated, so no rotation helps; PCA only reorders axes by variance.)</p>`],
  ['Why should you standardise features before k-means or PCA? Give a concrete example.', R`<p>Both methods use squared distances/variances, which depend on units. With "income in dollars" (values ≈ 50,000) and "age in years" (values ≈ 40), income's variance is millions of times larger, so PC1 and the k-means distances are essentially just income. After dividing each column by its standard deviation both contribute comparably. (Exception: features already in the same units, e.g. pixels, may be left alone.)</p>`],
  ['In the digits experiment 2 components give 58% accuracy but 21 components give 94.3%, only 1 point below all 64 (95.4%). What does this tell you about choosing the number of components?', R`<p>The first two directions hold only ≈ 29% of the variance (0.149 + 0.136) — far too little to separate ten classes. By 21 components 90% of the variance is kept and almost all the class information with it; beyond that you add 43 more numbers for about a point of accuracy. So choose by explained variance <i>and</i> by validating the downstream task — there is usually a knee where extra components stop paying.</p>`],
  ['Two sentences share almost no words but mean the same. Why do raw word-count vectors fail, and how do embeddings help?', R`<p>Count vectors are zero in most positions and overlap only on shared words, so the cosine similarity is near 0 regardless of meaning. An embedding is learned from context (words appearing in similar contexts get similar vectors) and compressed into dense dimensions in which synonyms and related words share directions, so the two sentences end up with a high cosine similarity even though their words differ — as the 0.437 → 0.94 jump in the example showed.</p>`]]};

/* ------------------------------------------------------------------ 5 */
const S5={id:'metrics',title:'Metrics: precision/recall, ROC-AUC, calibration',
 hook:'"How good is the model?" has no single answer. The right number depends on what errors cost — and on avoiding the most common confusion in all of ML: accuracy and precision are not the same thing.',
 blocks:[
  {h:'The confusion matrix: four kinds of outcome', html:R`
    <p>Take a <b>binary classifier</b> (two outcomes: "positive" = the thing you are hunting for — fraud, disease, spam — and "negative" = everything else). Each prediction falls in one of four cells:</p>
    <table><tr><th></th><th>predicted positive</th><th>predicted negative</th></tr>
    <tr><th>actually positive</th><td><b>TP</b> true positive — correctly flagged</td><td><b>FN</b> false negative — a miss</td></tr>
    <tr><th>actually negative</th><td><b>FP</b> false positive — a false alarm</td><td><b>TN</b> true negative — correctly ignored</td></tr></table>
    <p>Every metric below is a ratio of these four counts. Each answers a <i>different</i> question:</p>
    <table><tr><th>metric</th><th>formula</th><th>the question it answers</th></tr>
    <tr><td><b>Accuracy</b></td><td>$\dfrac{TP+TN}{TP+TN+FP+FN}$</td><td>Of <b>everything</b>, how much did I get right?</td></tr>
    <tr><td><b>Precision</b></td><td>$\dfrac{TP}{TP+FP}$</td><td>When I <b>say "positive"</b>, how often am I right? (the purity of my alarms)</td></tr>
    <tr><td><b>Recall</b> (sensitivity, TPR)</td><td>$\dfrac{TP}{TP+FN}$</td><td>Of all the <b>real positives</b>, how many did I find?</td></tr>
    <tr><td><b>Specificity</b></td><td>$\dfrac{TN}{TN+FP}$</td><td>Of all real negatives, how many did I correctly leave alone? (FPR $=1-$ specificity)</td></tr>
    <tr><td><b>F1</b></td><td>$\dfrac{2PR}{P+R}=\dfrac{2TP}{2TP+FP+FN}$</td><td>One number balancing precision $P$ and recall $R$ (their harmonic mean)</td></tr></table>
    <div class="callout"><b>Precision is not accuracy.</b> In everyday speech and in measurement science "precise" and "accurate" are near-synonyms or mean "consistent" vs "on target". In ML they are two specific and very different ratios. <b>Accuracy</b> has all four cells in its numerator and denominator; <b>precision</b> looks only at the <i>predicted-positive</i> column. A model can have 99% accuracy and 0% precision at the same time (below).</div>`},
  {kind:'example', h:'Disease screening: 1,000 patients, 10 sick', html:R`
    <p>A model flags 20 patients. Of those, 8 are truly sick (TP = 8) and 12 are healthy (FP = 12). It missed 2 sick patients (FN = 2), and correctly cleared 978 healthy ones (TN = 978).</p>
    <p>Accuracy $=\frac{8+978}{1000}=\mathbf{0.986}$. Precision $=\frac{8}{8+12}=\mathbf{0.40}$ — only 40% of the people it flags are sick. Recall $=\frac{8}{8+2}=\mathbf{0.80}$. F1 $=\frac{2\cdot8}{16+12+2}=0.533$. <b>Same model, three very different numbers</b>; "98.6% accurate" says almost nothing here.</p>
    <p>Now the laziest model of all: "<i>nobody is ever sick</i>".</p>
    ~~~python
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
y_true = np.array([1]*10 + [0]*990)
y_pred = np.array([1]*8 + [0]*2 + [1]*12 + [0]*978)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
print("TP, FP, FN, TN =", tp, fp, fn, tn)
print("accuracy :", accuracy_score(y_true, y_pred))
print("precision:", precision_score(y_true, y_pred))
print("recall   :", recall_score(y_true, y_pred))
print("F1       :", round(f1_score(y_true, y_pred), 3))
lazy = np.zeros(1000, int)
print("always-healthy: accuracy", accuracy_score(y_true, lazy), " recall", recall_score(y_true, lazy), " precision", precision_score(y_true, lazy, zero_division=0))
p, r = 0.4, 0.8
print("F1 =", round(2*p*r/(p+r), 3), " arithmetic mean =", round((p+r)/2, 3))
p, r = 1.0, 0.02
print("p=1.0 r=0.02: F1 =", round(2*p*r/(p+r), 3), " mean =", round((p+r)/2, 3))
~~~
    ~~~out
TP, FP, FN, TN = 8 12 2 978
accuracy : 0.986
precision: 0.4
recall   : 0.8
F1       : 0.533
always-healthy: accuracy 0.99  recall 0.0  precision 0.0
F1 = 0.533  arithmetic mean = 0.6
p=1.0 r=0.02: F1 = 0.039  mean = 0.51
~~~
    <p>The "always healthy" model is <b>99% accurate</b>, has <b>0% recall</b> (finds no sick patient), and its precision is undefined (it never says "positive": 0/0, reported as 0). That is the <b>accuracy paradox</b> on imbalanced data: when 99% of cases are negative, accuracy mostly measures how many negatives there are. <b>Why the harmonic mean in F1?</b> It punishes imbalance: a model with precision 1.0 but recall 0.02 (flags one case, correctly) has arithmetic mean 0.51 but F1 only 0.039 — you cannot hide a terrible recall behind perfect precision.</p>
    <p>Open the lab and make the world look like this: set prevalence to 1–5%, leave the model a decent separation, and press <b>Call everyone negative</b>.</p>`},
  {lab:'metrics'},
  {h:'Thresholds: the dial between precision and recall', html:R`
    <p>Most classifiers output a <b>score or probability</b>; the label comes from comparing it with a <b>threshold</b> (default 0.5). That threshold is a dial you control:</p>
    <ul><li><b>Lower</b> it → more cases flagged → recall rises (fewer misses), precision falls (more false alarms).</li><li><b>Raise</b> it → only the most confident cases flagged → precision rises, recall falls.</li></ul>
    <p>There is no free lunch: for a given model you slide <i>along</i> a trade-off curve; to improve both you need a better model. Real numbers: logistic regression on 20,000 rows with 5.5% positives; the 8,000-row test set has 440 positives. Look at how little accuracy moves while precision and recall move enormously — and what a business cost does to the best threshold (a missed positive costs 100, a false alarm costs 5):</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, accuracy_score, confusion_matrix
X, y = make_classification(n_samples=20000, n_features=12, n_informative=5, weights=[0.95], flip_y=0.01, class_sep=1.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
print("test rows:", len(y_te), " positives:", y_te.sum(), " positive rate:", y.mean().round(3))
p = LogisticRegression(max_iter=2000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print("ROC-AUC:", round(roc_auc_score(y_te, p), 3), " PR-AUC (avg precision):", round(average_precision_score(y_te, p), 3), " baseline PR-AUC = prevalence:", y_te.mean().round(3))
print("thr  accuracy precision recall   F1    FP   FN   cost(FN=100, FP=5)")
for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    yh = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, yh).ravel()
    print(f"{t:.2f}  {accuracy_score(y_te, yh):8.3f} {precision_score(y_te, yh, zero_division=0):9.3f} {recall_score(y_te, yh):6.3f} {f1_score(y_te, yh):6.3f} {fp:5d} {fn:4d} {100*fn + 5*fp:9d}")
print("always-negative accuracy:", round(1 - y_te.mean(), 3))
~~~
    ~~~out
test rows: 8000  positives: 440  positive rate: 0.055
ROC-AUC: 0.929  PR-AUC (avg precision): 0.795  baseline PR-AUC = prevalence: 0.055
thr  accuracy precision recall   F1    FP   FN   cost(FN=100, FP=5)
0.05     0.894     0.324  0.857  0.470   788   63     10240
0.10     0.944     0.495  0.818  0.617   367   80      9835
0.20     0.967     0.682  0.759  0.718   156  106     11380
0.30     0.974     0.788  0.711  0.748    84  127     13120
0.50     0.977     0.910  0.643  0.754    28  157     15840
0.70     0.974     0.964  0.541  0.693     9  202     20245
0.90     0.963     0.987  0.336  0.502     2  292     29210
always-negative accuracy: 0.945
~~~
    <p><b>Reading it.</b> Accuracy only ranges between 0.89 and 0.98 over the whole sweep (and never beats "always negative" by much: 0.945 vs 0.977 at best), while precision sweeps 0.32 → 0.99 and recall 0.86 → 0.34. Which threshold is "best" depends on the goal: accuracy and F1 peak at 0.5 (0.977, 0.754); but if a miss costs 20× a false alarm, the <b>total cost is lowest at 0.10</b> (9,835 versus 15,840 at the default threshold): the model should raise many more alarms. Choosing the threshold is a <i>decision</i> problem; do it on validation data with real costs, and never leave it at 0.5 by habit.</p>`},
  {h:'ROC curve, AUC, and precision–recall curves', html:R`
    <p>Rather than pick one threshold, look at <i>all</i> of them. The <b>ROC curve</b> (receiver operating characteristic) plots, for every threshold, the <b>true-positive rate</b> (recall) against the <b>false-positive rate</b> $FPR=FP/(FP+TN)$. A useless random scorer gives the diagonal; a perfect one hugs the top-left corner. The <b>AUC</b> (area under the curve) summarises it in one number between 0.5 (random) and 1 (perfect).</p>
    <p><b>What AUC means in plain words:</b> pick one random positive and one random negative; AUC is the probability that the model scores the positive higher. It measures <b>ranking quality</b>, independent of any threshold and of calibration.</p>`},
  {kind:'example', h:'AUC by counting pairs, and the ROC points', html:R`
    <p>Six examples, scores and truth: $(0.9,\text{pos}),(0.7,\text{pos}),(0.6,\text{neg}),(0.4,\text{pos}),(0.3,\text{neg}),(0.1,\text{neg})$. There are $3\times3=9$ (positive, negative) pairs. Count the pairs where the positive scores higher: pos 0.9 beats all three negatives (3); pos 0.7 beats all three (3); pos 0.4 beats 0.3 and 0.1 but loses to 0.6 (2). Total $8/9=0.889$. Sweeping the threshold from high to low traces the ROC points:</p>
    ~~~python
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
y = np.array([1, 1, 0, 1, 0, 0]); s = np.array([0.9, 0.7, 0.6, 0.4, 0.3, 0.1])
pos, neg = s[y == 1], s[y == 0]
wins = sum((p > n) + 0.5*(p == n) for p in pos for n in neg)
print("pairs won:", wins, "of", len(pos)*len(neg), "-> AUC", round(wins/(len(pos)*len(neg)), 3), " sklearn:", round(roc_auc_score(y, s), 3))
fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
for a, b, t in zip(fpr, tpr, thr): print(f"threshold {t:4.2f}: FPR {a:.2f} TPR {b:.2f}")
~~~
    ~~~out
pairs won: 8.0 of 9 -> AUC 0.889  sklearn: 0.889
threshold  inf: FPR 0.00 TPR 0.00
threshold 0.90: FPR 0.00 TPR 0.33
threshold 0.70: FPR 0.00 TPR 0.67
threshold 0.60: FPR 0.33 TPR 0.67
threshold 0.40: FPR 0.33 TPR 1.00
threshold 0.30: FPR 0.67 TPR 1.00
threshold 0.10: FPR 1.00 TPR 1.00
~~~
    <p>The staircase climbs when a threshold admits a positive (TPR up) and moves right when it admits a negative (FPR up); the area under it is 8/9.</p>`},
  {h:'When ROC misleads: imbalance and the PR curve', html:R`
    <p>The 5.5%-positive experiment above has <b>ROC-AUC 0.929</b> — which sounds superb. But the <b>precision–recall (PR) curve</b>, with <b>average precision (PR-AUC) 0.795</b>, tells a more sober story, and note its baseline: a random scorer's PR-AUC equals the prevalence (0.055), not 0.5. Why do they differ? FPR divides false alarms by the huge pool of negatives, so even thousands of false alarms leave FPR looking tiny; precision divides them by the number of <i>flagged</i> cases, which is what a human reviewing alerts actually experiences. <b>Rule of thumb:</b> ROC-AUC for balanced problems and for comparing ranking quality in general; PR-AUC (and precision at a chosen recall) when positives are rare and you care about them. Use the lab's curve selector to compare the two views as you lower the prevalence.</p>
    <p><b>Beyond two classes.</b> For $K$ classes compute precision/recall per class and average: <b>macro</b> averaging treats every class equally (rare classes count as much as common ones); <b>micro</b> averaging pools all decisions (dominated by frequent classes). Report which one you used. For regression the standard metrics are MAE (mean absolute error), RMSE (root mean squared error; penalises big misses) and $R^2$. On the four-point line of section 2: MAE $=\frac{0.3+0.1+1.1+0.7}{4}=0.55$, MSE 0.45, RMSE $\sqrt{0.45}=0.671$, $R^2=0.64$.</p>
    <div class="callout"><b>In LLMs:</b> language models are scored with several of these ideas. <b>Perplexity</b> is $e^{\text{cross-entropy}}$ — a log-loss on next-token probabilities (Math for AI, section 5). Classification-style evals (toxicity filters, RAG relevance judges, "is this answer correct?") use precision/recall/F1 and thresholds exactly as above. Retrieval quality uses ranking metrics (recall@k, MRR, nDCG) that generalise AUC's "ranking positives above negatives".</div>`},
  {h:'Calibration: can you trust the probabilities?', html:R`
    <p>A model that says "80% sure" should be right about 80% of the time on all the cases where it says that. A model with this property is <b>calibrated</b>. Calibration matters whenever the <i>number</i> is used, not just the ranking: pricing risk, deciding when to escalate to a human ("only auto-approve above 95% confidence"), combining models, or thresholding at a cost-derived value like the 0.10 above.</p>
    <p>You check calibration with a <b>reliability diagram</b>: group predictions into bins by predicted probability (0–0.1, 0.1–0.2, …) and plot, for each bin, the mean predicted probability (x) against the fraction that were really positive (y). Perfect calibration is the diagonal. Curve below the diagonal at the right = <b>over-confident</b> (says 95%, right only 83%); above = under-confident. Summary numbers: <b>ECE</b> (expected calibration error) = average gap between predicted and actual frequency weighted by bin size; <b>Brier score</b> $=\frac1n\sum(p_i-y_i)^2$; and log-loss. Note that accuracy and AUC only care about <i>which side/order</i>, so a model can be accurate and badly calibrated, or vice versa — play with the lab: the accuracy and AUC readouts never change while you distort the probabilities.</p>`},
  {lab:'calib'},
  {kind:'example', h:'An over-confident model, and the one-number fix', html:R`
    <p>Overfit models are classically over-confident. Train an (almost) unregularised logistic regression on only 150 rows with 40 features, then measure calibration on 2,000 unseen rows. The simplest repair is <b>temperature scaling</b>: divide the logits by a single number $T$ ($T>1$ softens the probabilities), choosing $T$ to minimise log-loss on a separate <i>validation</i> set — it cannot change accuracy or ranking because dividing by $T$ does not change which side of 0 a logit is on.</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
X, y = make_classification(n_samples=4000, n_features=40, n_informative=8, n_redundant=0, class_sep=0.8, flip_y=0.05, random_state=2)
X_tr, y_tr = X[:150], y[:150]; X_va, y_va = X[150:2000], y[150:2000]; X_te, y_te = X[2000:], y[2000:]
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins+1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins-1); e = 0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e
m = LogisticRegression(alpha=1e-6, max_iter=20000).fit(X_tr, y_tr)
z_va = m.decision_function(X_va); z_te = m.decision_function(X_te)
p = 1/(1+np.exp(-z_te))
print(f"raw        : acc {((p>.5)==y_te).mean():.3f}  log-loss {log_loss(y_te,p):.3f}  Brier {brier_score_loss(y_te,p):.3f}  ECE {ece(y_te,p):.3f}  mean confidence {np.maximum(p,1-p).mean():.3f}")
Ts = np.linspace(0.5, 40, 800)
T = Ts[np.argmin([log_loss(y_va, 1/(1+np.exp(-z_va/t))) for t in Ts])]     # fit T on validation data
pt = 1/(1+np.exp(-z_te/T))
print(f"T={T:.2f}     : acc {((pt>.5)==y_te).mean():.3f}  log-loss {log_loss(y_te,pt):.3f}  Brier {brier_score_loss(y_te,pt):.3f}  ECE {ece(y_te,pt):.3f}  mean confidence {np.maximum(pt,1-pt).mean():.3f}")
for name, q in (("raw", p), ("scaled", pt)):
    fr, mp = calibration_curve(y_te, q, n_bins=5, strategy="quantile")
    print(name, [f"{a:.2f}->{b:.2f}" for a, b in zip(mp, fr)])
~~~
    ~~~out
raw        : acc 0.691  log-loss 2.655  Brier 0.284  ECE 0.270  mean confidence 0.960
T=13.60     : acc 0.691  log-loss 0.583  Brier 0.199  ECE 0.021  mean confidence 0.686
raw ['0.00->0.16', '0.03->0.41', '0.78->0.51', '1.00->0.67', '1.00->0.81']
scaled ['0.21->0.16', '0.40->0.41', '0.54->0.51', '0.67->0.67', '0.82->0.81']
~~~
    <p><b>Reading it.</b> Accuracy is identical (0.691): the ranking is untouched. But the raw model claims an average confidence of <b>96%</b> while being right only 69% of the time; log-loss is a terrible 2.655 (a few confident wrong answers cost a lot) and ECE is 0.27. After dividing the logits by $T=13.6$ the average confidence is 69%, matching the accuracy, log-loss drops to 0.583 and ECE to 0.02. The last two lines are the reliability curves in (predicted → actual) pairs: raw says "1.00" and is right 67–81% of the time; scaled says 0.82 and is right 81%.</p>
    <div class="callout"><b>In LLMs:</b> calibration is a live issue. Pre-trained models tend to have well-calibrated next-token probabilities; after preference tuning (RLHF) they typically become <b>over-confident</b> — which is why a model's stated certainty ("I'm 95% sure") or even its token probabilities should not be taken at face value without checking against outcomes. The same remedies apply: measure with reliability diagrams on held-out questions, then recalibrate (temperature scaling is literally the "temperature" knob you met in the softmax lab).</div>`},
  {h:'Going deeper: how noisy is recall when positives are rare?', html:R`
    <p>Section 1 gave the standard error $\sqrt{p(1-p)/n}$. For <b>recall</b> the relevant $n$ is the number of real <i>positives</i>, not the size of the dataset. With only 10 sick patients and recall 0.8 the standard error is $\sqrt{0.8\cdot0.2/10}=0.126$: an honest interval runs from about 0.55 to 1.0. Missing 2 of 10 versus 1 of 10 (recall 0.8 vs 0.9) is well within noise. In the threshold experiment above there were 440 positives, so recall has SE $\sqrt{0.64\cdot0.36/440}\approx0.023$ — comfortable. <b>Always ask how many examples of the rare class stand behind a metric.</b> Likewise, precision's relevant $n$ is the number of <i>flagged</i> cases.</p>`},
 ],
 terms:[
  ['Confusion matrix','Table of TP, FP, FN, TN counts.'],
  ['Accuracy','$(TP+TN)/\\text{all}$ — fraction of all predictions that are right.'],
  ['Precision','$TP/(TP+FP)$ — of the cases flagged positive, the fraction truly positive. <b>Not</b> accuracy.'],
  ['Recall / TPR','$TP/(TP+FN)$ — of the real positives, the fraction found.'],
  ['F1','Harmonic mean of precision and recall.'],
  ['Threshold','Cut-off on the score above which a case is called positive.'],
  ['ROC curve / AUC','TPR against FPR over all thresholds / area under it = probability a random positive outscores a random negative.'],
  ['PR curve / average precision','Precision against recall; its baseline is the prevalence.'],
  ['Calibration','Predicted probabilities matching observed frequencies.'],
  ['ECE / Brier / log-loss','Summary measures of calibration/probabilistic quality.'],
  ['Temperature scaling','Dividing logits by a fitted $T$ to repair over/under-confidence without changing the ranking.']],
 takeaways:[
  'Four cells (TP, FP, FN, TN) → many metrics, each answering a different question. Precision ≠ accuracy: precision looks only at what you flagged.',
  'On imbalanced data accuracy is almost meaningless — compare with "always predict the majority" and look at precision, recall, F1, PR-AUC.',
  'The threshold is a decision dial: choose it from validation data and real error costs, not by default.',
  'ROC-AUC = probability a random positive is ranked above a random negative; PR-AUC is more informative when positives are rare.',
  'Calibration asks whether "80%" really means 80%; check with reliability diagrams and fix cheaply with temperature scaling.'],
 links:[['MLU-Explain — Precision and Recall','https://mlu-explain.github.io/precision-recall/'],['MLU-Explain — ROC & AUC','https://mlu-explain.github.io/roc-auc/'],['scikit-learn — Metrics and scoring','https://scikit-learn.org/stable/modules/model_evaluation.html'],['scikit-learn — Probability calibration','https://scikit-learn.org/stable/modules/calibration.html'],['Guo et al. — On Calibration of Modern Neural Networks (temperature scaling)','https://arxiv.org/abs/1706.04599']],
 check:[
  ['TP = 40, FP = 10, FN = 20, TN = 930. Compute accuracy, precision, recall and F1.', R`<p>Total 1,000. Accuracy $=(40+930)/1000=\mathbf{0.97}$. Precision $=40/(40+10)=\mathbf{0.80}$. Recall $=40/(40+20)=\mathbf{0.667}$. F1 $=2\cdot40/(80+10+20)=80/110=\mathbf{0.727}$. Note accuracy (0.97) is much higher than precision or recall — the 930 easy negatives flatter it.</p>`],
  ['A colleague says "my model is 97% precise" and means 97% of its predictions are correct. What are they actually describing, and what question should you ask?', R`<p>They are describing <b>accuracy</b>, not precision. Precision is the fraction of <i>predicted positives</i> that are truly positive. Ask: what is the class balance (what would "always predict the majority class" score?) and what are precision and recall for the rare class?</p>`],
  ['In a cancer-screening tool, would you lower or raise the threshold relative to 0.5? What happens to precision, recall and false-positive rate?', R`<p>Lower it: missing a cancer (FN) is far worse than an extra follow-up test (FP). Lowering the threshold flags more cases: recall (TPR) rises, FPR rises, precision typically falls. The final threshold should come from the costs and from validation data.</p>`],
  ['A model has AUC 0.5; another has AUC 1.0. Interpret both. Then: a model with AUC 0.8 — is it "80% accurate"?', R`<p>AUC 0.5: a random positive outranks a random negative half the time — no ranking skill (a coin flip). AUC 1.0: every positive is ranked above every negative (perfect ranking; a threshold that separates them exists). AUC 0.8 means "a random positive outscores a random negative 80% of the time"; it is <i>not</i> an accuracy and says nothing about any particular threshold or about calibration.</p>`],
  ['On 100 cases a model said 0.9 and 70 of them were truly positive. Is the model calibrated in that bin? What does the gap mean and how would you fix it?', R`<p>Predicted 0.9 but observed frequency 0.7: a gap of 0.2, so it is <b>over-confident</b> in that bin. Probabilities should not be taken at face value there (a "90%" is really ~70%). Fix by recalibrating on a validation set — temperature/Platt scaling or isotonic regression — which preserves the ranking but corrects the numbers.</p>`]]};

/* ------------------------------------------------------------------ 6 */
const S6={id:'biasvar',title:'Bias-variance, cross-validation, feature engineering',
 hook:'The three skills that turn a model that runs into a model that works: diagnose what kind of error you have, measure it reliably, and hand the model the right information.',
 blocks:[
  {h:'Two ways to be wrong: bias and variance', html:R`
    <p>Imagine many different people each fit a model to their <i>own</i> random sample of training data from the same world. Two separate things can go wrong:</p>
    <ul><li><b>Bias</b> — the model family is too rigid to capture the truth, so even <i>averaged over all those samples</i> its predictions are off (a straight line trying to follow a sine wave). Everyone makes the same mistake: systematic error. This is <b>underfitting</b>.</li>
    <li><b>Variance</b> — the model is so flexible that it chases the quirks of whatever sample it saw, so different samples give wildly different models. On average it may be right, but any single fit is unreliable. This is <b>overfitting</b>.</li></ul>
    <div class="analogy"><b>Picture it:</b> archery. High bias = arrows tightly grouped but far from the bullseye. High variance = arrows scattered all around the bullseye. Both miss; you fix them differently. And even a perfect archer is shaken by wind: <b>irreducible noise</b>.</div>
    <p>For squared error these three add up exactly. For a new point $x$ with true value $y=f(x)+\varepsilon$, noise variance $\sigma^2$, and a model $\hat f$ trained on a random training set, the expected squared prediction error is</p>
    $$\mathbb{E}\big[(y-\hat f(x))^2\big]=\underbrace{\big(\mathbb{E}[\hat f(x)]-f(x)\big)^2}_{\text{bias}^2}+\underbrace{\mathbb{E}\Big[\big(\hat f(x)-\mathbb{E}[\hat f(x)]\big)^2\Big]}_{\text{variance}}+\underbrace{\sigma^2}_{\text{noise}}$$
    <p>Flexibility lowers bias but raises variance; the best model sits at the sweet spot, and <b>no model can go below the noise floor</b> $\sigma^2$. Measure it: draw 1,000 training sets of 20 points from $y=\sin(2\pi x)+\text{noise}$ ($\sigma=0.3$, $\sigma^2=0.09$), fit polynomials of several degrees to each, and compute the three terms on a grid of test points.</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(0)
f = lambda x: np.sin(2*np.pi*x)
sigma, n, R = 0.3, 20, 1000
x = np.linspace(0, 1, n)                 # same 20 x-positions every time; only the noise changes
xg = np.linspace(0, 1, 101)
print("degree   bias^2  variance  noise  bias^2+var+noise   measured test MSE")
for d in [1, 3, 6, 9, 12]:
    P = np.empty((R, len(xg))); te = []
    for r in range(R):
        y = f(x) + rng.normal(0, sigma, n)
        p = np.polynomial.Polynomial.fit(x, y, d); P[r] = p(xg)
        yt = f(xg) + rng.normal(0, sigma, len(xg)); te.append(np.mean((P[r] - yt)**2))
    bias2 = np.mean((P.mean(0) - f(xg))**2); var = P.var(0).mean()
    print(f"{d:>6}  {bias2:7.3f}  {var:8.3f}  {sigma**2:5.2f}  {bias2+var+sigma**2:16.3f}   {np.mean(te):10.3f}")
~~~
    ~~~out
degree   bias^2  variance  noise  bias^2+var+noise   measured test MSE
     1    0.207     0.009   0.09             0.307        0.306
     3    0.005     0.016   0.09             0.111        0.112
     6    0.000     0.027   0.09             0.117        0.117
     9    0.000     0.044   0.09             0.134        0.134
    12    0.000     0.075   0.09             0.166        0.165
~~~
    <p><b>Read it.</b> Degree 1: bias² is 0.207 (a line cannot bend), variance tiny 0.009 — <i>underfit</i>, total 0.307. Degree 3: bias² has fallen to 0.005 and variance is 0.016 — total 0.111, close to the unbeatable 0.09 (the "sum" and the directly measured test MSE agree to the third decimal, which is the decomposition working). Past that, bias is 0 but variance keeps climbing: 0.027 at degree 6, 0.044 at 9, 0.075 at 12 — the total creeps from 0.117 to 0.166. Open the lab and watch the faint fits fan out as the degree rises; also lower the number of training points and see variance explode, or raise the noise.</p>`},
  {lab:'biasvar'},
  {h:'Diagnosing which problem you have', html:R`
    <p>You cannot compute bias and variance on real data (you do not know $f$), but you can read their symptoms from <b>training vs validation error</b>:</p>
    <table><tr><th>symptom</th><th>diagnosis</th><th>what helps</th></tr>
    <tr><td>both errors high and close together</td><td><b>high bias</b> (underfitting)</td><td>a more flexible model, better features, less regularisation, train longer; <i>more data will not help</i></td></tr>
    <tr><td>train error low, validation error much higher</td><td><b>high variance</b> (overfitting)</td><td>more data, stronger regularisation, simpler model, fewer features, bagging/ensembles, early stopping</td></tr>
    <tr><td>both low and close</td><td>good fit</td><td>stop (or fix remaining errors with error analysis)</td></tr>
    <tr><td>both stuck at a floor you dislike</td><td>noise floor or missing information</td><td>new features / better labels — not a bigger model</td></tr></table>
    <p>A <b>learning curve</b> makes the diagnosis visual: plot train and validation error against the <i>number of training rows</i>. Real numbers for a rigid model (degree-1 line) and a flexible one (degree 9) on the noisy sine wave (cross-validated):</p>
    ~~~python
import numpy as np
from sklearn.model_selection import learning_curve, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 400); y = np.sin(2*np.pi*x) + rng.normal(0, 0.3, 400)
sizes = [40, 80, 160, 320]
for d in (1, 9):
    pipe = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    n, tr, va = learning_curve(pipe, x.reshape(-1, 1), y, train_sizes=sizes, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error", shuffle=True, random_state=0)
    print(f"degree {d}:  train size -> train MSE / validation MSE")
    for s, a, b in zip(n, -tr.mean(1), -va.mean(1)): print(f"   {s:4d}   {a:6.3f}   {b:6.3f}")
~~~
    ~~~out
degree 1:  train size -> train MSE / validation MSE
     40    0.283    0.316
     80    0.281    0.302
    160    0.294    0.297
    320    0.292    0.294
degree 9:  train size -> train MSE / validation MSE
     40    0.068    0.125
     80    0.079    0.108
    160    0.085    0.099
    320    0.089    0.093
~~~
    <p>The <b>line</b> (degree 1) plateaus at ≈0.29: training and validation error converge to the same high value — pure bias; 8× more data barely moves it. The <b>degree-9 curve</b> has a big gap with 40 rows (0.068 train vs 0.125 validation) that closes as data grows (0.089 vs 0.093 at 320 rows) and heads to the noise floor 0.09: its problem was variance, and data cured it. <b>Rule: if the curves have converged, get a better model; if there is a gap, get more data or constrain the model.</b></p>`},
  {h:'Cross-validation: a more reliable validation score', html:R`
    <p>A single train/validation split has a weakness: the score depends on <i>which</i> rows happened to land in validation — lucky or unlucky — and with small data you "waste" a chunk of rows on validation. <b>$k$-fold cross-validation</b> reuses the data cleverly:</p>
    <ol><li>Shuffle and cut the (training) data into $k$ equal <b>folds</b> (commonly $k=5$ or 10).</li><li>For each fold in turn: train on the other $k-1$ folds, score on the held-out one.</li><li>Report the <b>mean</b> of the $k$ scores — and their <b>spread</b>.</li></ol>
    <p>Every row is used for validation exactly once and for training $k-1$ times. The cost: $k$ trainings. The lab below does this live — each row is one round; amber cells are held out.</p>
    ~~~python
import numpy as np
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=0)
for i, (tr, va) in enumerate(kf.split(np.arange(10))):
    print(f"fold {i+1}: train {tr.tolist()}  validate {va.tolist()}")
~~~
    ~~~out
fold 1: train [0, 1, 3, 4, 5, 6, 7, 9]  validate [2, 8]
fold 2: train [0, 1, 2, 3, 5, 6, 7, 8]  validate [4, 9]
fold 3: train [0, 2, 3, 4, 5, 7, 8, 9]  validate [1, 6]
fold 4: train [0, 1, 2, 4, 5, 6, 8, 9]  validate [3, 7]
fold 5: train [1, 2, 3, 4, 6, 7, 8, 9]  validate [0, 5]
~~~`},
  {lab:'cvfolds'},
  {h:'Using cross-validation to choose a model', html:R`
    <p>Now use it to pick the polynomial degree. 60 noisy points; for each degree, the 5-fold CV error (the spread over the five folds in the last column):</p>
    ~~~python
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 60); y = np.sin(2*np.pi*x) + rng.normal(0, 0.3, 60)
print("degree  CV MSE (5-fold)  std over folds")
for d in [1, 2, 3, 4, 6, 9, 12]:
    pipe = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    s = -cross_val_score(pipe, x.reshape(-1, 1), y, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error")
    print(f"{d:>6}  {s.mean():15.3f}  {s.std():.3f}")
~~~
    ~~~out
degree  CV MSE (5-fold)  std over folds
     1            0.315  0.080
     2            0.319  0.095
     3            0.120  0.030
     4            0.110  0.027
     6            0.100  0.020
     9            0.114  0.047
    12            0.116  0.042
~~~
    <p>The error plunges from 0.32 (degrees 1–2) to ≈0.12 at degree 3 and bottoms around 0.10 at degrees 4–6 before drifting up. Degrees 3, 4, 6 and 9 are within each other's fold-to-fold spread (±0.02–0.05): statistically it is a tie, and the sensible choice is the <b>simplest model that is about as good</b>. Also note the std column: even 5-fold CV carries real noise.</p>
    <p><b>Putting it together properly.</b> The professional pattern is: hold out a test set; do all choices — model family, hyper-parameters, features — by cross-validation <i>inside the remaining data</i>; wrap every preprocessing step in a <code>Pipeline</code> so it is refitted per fold (no leakage); finally refit the winner on all the development data and score it <b>once</b> on the test set. <code>GridSearchCV</code> automates the loop:</p>
    ~~~python
import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 80); y = np.sin(2*np.pi*x) + rng.normal(0, 0.3, 80)
x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
pipe = make_pipeline(PolynomialFeatures(), StandardScaler(), Ridge())
grid = {"polynomialfeatures__degree": [1, 2, 3, 5, 8, 12], "ridge__alpha": [0.001, 0.1, 10]}
gs = GridSearchCV(pipe, grid, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error").fit(x_dev.reshape(-1, 1), y_dev)
print("best settings:", gs.best_params_, " CV MSE:", round(-gs.best_score_, 3))
print("test MSE (touched once):", round(np.mean((gs.predict(x_test.reshape(-1, 1)) - y_test)**2), 3))
~~~
    ~~~out
best settings: {'polynomialfeatures__degree': 8, 'ridge__alpha': 0.001}  CV MSE: 0.089
test MSE (touched once): 0.118
~~~
    <p>The grid search picked its winner from 18 candidates by CV; the test MSE (0.118) is a bit worse than the CV MSE (0.089) — exactly the mild optimism you expect from selecting the best of many, and the reason the untouched test set exists. <b>Variants for special data:</b> <i>stratified</i> k-fold keeps class proportions (use for classification); <i>group</i> k-fold keeps all rows of a person/document together; <i>time-series split</i> trains on the past and validates on the future only. Choose the CV scheme that mimics how the model will be used.</p>`},
  {h:'Feature engineering: give the model the right information', html:R`
    <p>Models only see numbers, and each family can only express certain shapes: a linear model draws straight lines in the features you give it; a tree cuts along axes. <b>Feature engineering</b> is the craft of transforming raw data so the pattern becomes easy for the model. On tabular problems it is often worth more than switching algorithms.</p>
    <table><tr><th>situation</th><th>typical move</th><th>why</th></tr>
    <tr><td>features on different scales</td><td><b>standardise</b>: $(x-\mu)/\sigma$ (mean and std from training data)</td><td>needed by anything distance- or gradient-based (k-means, PCA, regularised/linear models, neural nets); trees do not care</td></tr>
    <tr><td>skewed numbers (prices, counts, durations)</td><td>$\log(1+x)$</td><td>tames outliers, makes ratios additive</td></tr>
    <tr><td>categories (country, colour)</td><td><b>one-hot encoding</b>: one 0/1 column per category</td><td>avoids inventing a false order like red &lt; green &lt; blue</td></tr>
    <tr><td>very many categories (zip code, user id)</td><td>target/frequency encoding (computed <i>inside</i> CV folds!) or learned embeddings</td><td>one-hot becomes huge; careless target encoding leaks the answer</td></tr>
    <tr><td>missing values</td><td>fill with median/mode <i>and add an "is missing" flag</i></td><td>"missing" is often informative</td></tr>
    <tr><td>curved or interacting effects</td><td>squares, products ($x_1x_2$), binning, ratios (debt ÷ income)</td><td>lets a linear model bend (lab below)</td></tr>
    <tr><td>dates/time</td><td>hour, weekday, month, "days since"; cyclic: $\sin,\cos$ of the angle</td><td>23:00 and 01:00 are close, unlike their raw numbers</td></tr>
    <tr><td>text, images</td><td>TF-IDF / learned embeddings / CNN features</td><td>section 4; and — increasingly — a pretrained model does this step</td></tr></table>
    <p>A concrete preprocessing recipe on a four-row table: median-impute the missing age (and flag it), standardise it, log-transform and standardise the fare, one-hot encode sex and class:</p>
    ~~~python
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
df = pd.DataFrame({"age": [22, 38, np.nan, 54], "fare": [7.25, 71.28, 8.05, 512.33], "sex": ["male", "female", "female", "male"], "pclass": [3, 1, 3, 1]})
prep = ColumnTransformer([
    ("age", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), ["age"]),
    ("fare", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), ["fare"]),
    ("cat", OneHotEncoder(), ["sex", "pclass"])])
Z = prep.fit_transform(df)
print(list(prep.get_feature_names_out()))
print(Z.round(2))
~~~
    ~~~out
['age__age', 'age__missingindicator_age', 'fare__fare', 'cat__sex_female', 'cat__sex_male', 'cat__pclass_1', 'cat__pclass_3']
[[-1.41 -0.58 -0.94  0.    1.    0.    1.  ]
 [ 0.   -0.58  0.34  1.    0.    1.    0.  ]
 [ 0.    1.73 -0.89  1.    0.    0.    1.  ]
 [ 1.41 -0.58  1.49  0.    1.    1.    0.  ]]
~~~
    <p>Seven numeric columns from four mixed-type ones. The missing age (row 3) became the median 38 → standardised value 0.00, with the flag column ($1.73$ after scaling) recording that it was imputed. The fare 512.33 would have dwarfed the others; after $\log(1+x)$ and scaling it is 1.49, not a huge outlier. (In a real project this object sits inside the <code>Pipeline</code> so it is fitted on training folds only.)</p>`},
  {h:'Engineered features can turn "impossible" into "easy"', html:R`
    <p>Here is a ring of one class inside a ring of another. No straight line separates them, so a logistic regression on $(x_1,x_2)$ is at chance level. Add <b>one</b> engineered feature, the squared distance from the centre $r^2=x_1^2+x_2^2$, and the same model succeeds — because in the new feature the classes <i>are</i> separable by a threshold:</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = make_circles(n_samples=600, noise=0.12, factor=0.45, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
raw = LogisticRegression().fit(X_tr, y_tr)
print("raw features (x1, x2)           test acc:", round(raw.score(X_te, y_te), 3))
aug = lambda X: np.c_[X, (X**2).sum(1)]
eng = LogisticRegression().fit(aug(X_tr), y_tr)
print("+ engineered x1^2 + x2^2        test acc:", round(eng.score(aug(X_te), y_te), 3))
print("coefficients (x1, x2, r^2):", eng.coef_.round(2))
~~~
    ~~~out
raw features (x1, x2)           test acc: 0.55
+ engineered x1^2 + x2^2        test acc: 0.972
coefficients (x1, x2, r^2): [[-0.05 -0.15 -7.68]]
~~~
    <p>From 55% (a coin flip) to <b>97.2%</b> with one extra column; the weight on $r^2$ is large and negative (−7.68) — "bigger distance from the centre → less likely to be the inner class" — while the weights on $x_1,x_2$ are near 0. Try it in the lab: pick a pattern, tick features, watch the map bend. XOR needs the product $x_1x_2$; the ring needs $r^2$ (or both squares).</p>`},
  {lab:'feat'},
  {h:'Going deeper: from hand-made features to learned ones', html:R`
    <p>Everything in this table — logs, products, one-hots, distances — is a hand-made <b>feature map</b> $\phi(\mathbf{x})$ feeding a simple model. A <b>neural network</b> learns $\phi$ itself: each layer applies $\phi_\ell(\mathbf{x})=\text{nonlinearity}(W_\ell\mathbf{x}+\mathbf{b}_\ell)$ with $W_\ell$ trained by gradient descent, so the "features" are whatever make the final linear/softmax layer's job easy. That is why deep learning replaced manual feature engineering on images, audio and text, where good features are too intricate to write down. For tabular data with a few dozen columns, hand-crafted features plus boosted trees remain hard to beat.</p>
    <p><b>Double descent (a modern footnote).</b> The textbook U-shaped curve says "more flexible past the sweet spot = worse". Very large neural networks complicate it: increase capacity past the point where the model can interpolate the training data and test error can <i>fall again</i> (called <i>double descent</i>; Belkin et al., 2019). Bias–variance still describes what happens, but in that regime the relationship between size and variance is subtler — one reason LLMs with billions of parameters can generalise despite being able to memorise. For the classical models of this topic the U-shape is the right mental model.</p>`},
 ],
 terms:[
  ['Bias','Systematic error from a model too rigid to capture the truth (underfitting).'],
  ['Variance','Sensitivity of the fitted model to the particular training sample (overfitting).'],
  ['Irreducible noise','Randomness in the target that no model can predict; the lower bound on error.'],
  ['Learning curve','Train and validation error plotted against training-set size.'],
  ['k-fold cross-validation','Train on k−1 folds, validate on the remaining one, rotate, average the k scores.'],
  ['Pipeline','A chain of preprocessing steps and a model fitted together, so every step is fit on training folds only.'],
  ['GridSearchCV','Cross-validated search over a grid of hyper-parameter values.'],
  ['One-hot encoding','Representing a category as a vector with a single 1.'],
  ['Feature engineering','Transforming raw inputs into features that make the pattern easy to learn.']],
 takeaways:[
  'Expected squared error = bias² + variance + noise. Flexibility trades the first for the second; the noise floor is fixed.',
  'High train and validation error → bias (richer model/features). Low train, high validation → variance (more data, regularise, simplify, ensemble).',
  'Cross-validation gives a steadier estimate than one split; always look at its spread, pick the simplest model within noise of the best, and keep a final untouched test set.',
  'Preprocessing must live inside the CV pipeline. Feature engineering (scaling, encoding, logs, interactions, distances) often beats a fancier algorithm on tabular data.'],
 links:[['MLU-Explain — The Bias-Variance Tradeoff','https://mlu-explain.github.io/bias-variance/'],['MLU-Explain — Cross Validation','https://mlu-explain.github.io/cross-validation/'],['scikit-learn — Tuning the hyper-parameters of an estimator','https://scikit-learn.org/stable/modules/grid_search.html'],['scikit-learn — Preprocessing data','https://scikit-learn.org/stable/modules/preprocessing.html'],['Belkin et al. — Reconciling modern machine-learning practice and the bias-variance trade-off','https://arxiv.org/abs/1812.11118']],
 check:[
  ['A model has training MSE 0.02 and validation MSE 0.40. Which of bias/variance is the problem? Would collecting 10× more training data likely help?', R`<p>Large gap with tiny training error → <b>high variance</b> (overfitting). More data usually helps: as the learning-curve example showed, the degree-9 model's gap closed from 0.068 vs 0.125 at 40 rows to 0.089 vs 0.093 at 320. (If instead both errors were ≈0.40, more data would not help — that is bias.)</p>`],
  ['In the polynomial simulation, degree 1 had bias² 0.207 and variance 0.009; degree 12 had bias² 0.000 and variance 0.075. Which has the lower expected test error, with noise 0.09?', R`<p>Degree 1: $0.207+0.009+0.09=0.306$. Degree 12: $0.000+0.075+0.09=0.165$. The flexible model wins here (the training sets are not tiny), but degree 3 beat both (0.111) — the sweet spot. Variance grows with flexibility and shrinks with data; bias is fixed by the model family.</p>`],
  ['Five-fold CV on 100 rows: how many rows train and validate in each round, and how many models are fitted in total? Why report the standard deviation of the fold scores too?', R`<p>Each round trains on 80 rows and validates on 20; 5 models are fitted (plus one final refit on all data if you want). The standard deviation shows how much the score moves between different validation chunks — i.e. how much a single split could mislead. If the std is as large as the difference between two candidate models, you cannot tell them apart.</p>`],
  ['You one-hot encode a "country" column with 200 values, and also compute each country\'s average label to use as a feature (target encoding) on the full training set before cross-validation. What goes wrong with the second?', R`<p>The target-encoded value of a row is computed using that row's own label (and those of the validation rows): a leak. The model learns to trust the feature, CV shows great scores, and production performance collapses. Compute target encodings inside each training fold (or with smoothing and out-of-fold estimates), i.e. within the Pipeline.</p>`],
  ['Why does adding $x_1^2+x_2^2$ let a <i>linear</i> model separate a ring from its centre? And would a decision tree need the feature?', R`<p>A linear model separates classes with a line in <i>its input space</i>. In the space $(x_1,x_2,r^2)$ the inner ring has small $r^2$ and the outer ring large $r^2$, so a single threshold on that coordinate separates them — a linear boundary there is a circle in the original plane. A tree approximates the ring with many axis-aligned rectangles; it can do it without the feature but needs many splits and is less smooth, so the engineered feature still helps.</p>`]]};

/* ------------------------------------------------------------------ project */
const NEXT=R`<p>Build the roadmap project, <b>Kaggle Titanic or House Prices with a proper validation split and error analysis</b>. A full dress rehearsal on toy data comes first so you can see every step working; then repeat it on the real file (download <code>train.csv</code> from the Kaggle competition page; pandas reads it directly).</p>
  <ol><li><b>Make a dumb baseline first.</b> Majority class (Titanic) or the mean price (House Prices). Write its score down: it is the number to beat.</li>
  <li><b>Do a proper split.</b> Lock a test set away (stratified for Titanic) and never touch it until step 5. Use 5-fold cross-validation on the rest.</li>
  <li><b>Build the preprocessing as a <code>Pipeline</code></b>: impute missing values, scale numbers, one-hot encode categories (the table in section 6). Fit a logistic/ridge regression and compare with the baseline.</li>
  <li><b>Upgrade to a gradient-boosted model</b> (<code>HistGradientBoostingClassifier</code>/<code>Regressor</code>, or XGBoost/LightGBM). Compare cross-validated scores; keep the simpler model if the difference is within the fold-to-fold spread.</li>
  <li><b>Read the 20 worst errors and write down why.</b> Fit on the development data, sort rows by how wrong the prediction was, and look for patterns: a group the model systematically gets wrong, noisy or mislabelled rows, a missing feature. Then, and only then, score the test set once.</li></ol>
  <p>Here is the whole thing on a toy Titanic-style table generated in the first lines (900 passengers; survival depends on sex, class, age and family size, plus randomness; 20% of ages are missing). It is the code to adapt:</p>
  ~~~python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

# --- toy "Titanic-like" data -------------------------------------------------
rng = np.random.default_rng(42); n = 900
df = pd.DataFrame({"pclass": rng.choice([1, 2, 3], n, p=[.25, .25, .5]),
                   "sex": rng.choice(["female", "male"], n, p=[.35, .65]),
                   "age": rng.normal(30, 13, n).clip(1, 80).round(0),
                   "sibsp": rng.poisson(0.5, n),
                   "fare": rng.lognormal(2.8, 0.9, n).round(2)})
logit = -0.3 + 2.4*(df.sex == "female") - 0.9*(df.pclass - 2) - 0.025*(df.age - 30) - 0.3*df.sibsp + rng.normal(0, 0.6, n)
df["survived"] = (rng.random(n) < 1/(1 + np.exp(-logit))).astype(int)
df.loc[rng.random(n) < 0.2, "age"] = np.nan            # 20% of ages missing

X, y = df.drop(columns="survived"), df["survived"]
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)   # test set: locked away
cv = StratifiedKFold(5, shuffle=True, random_state=0)

prep = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age", "sibsp", "fare"]),
                          ("cat", OneHotEncoder(), ["sex", "pclass"])])
models = {"majority-class baseline": DummyClassifier(strategy="most_frequent"),
          "logistic regression": make_pipeline(prep, LogisticRegression(max_iter=1000)),
          "gradient boosting": make_pipeline(prep, HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0))}
print("model                     CV accuracy        CV ROC-AUC")
for name, m in models.items():
    acc = cross_val_score(m, X_dev, y_dev, cv=cv, scoring="accuracy")
    auc = cross_val_score(m, X_dev, y_dev, cv=cv, scoring="roc_auc")
    print(f"{name:24s}  {acc.mean():.3f} ± {acc.std():.3f}     {auc.mean():.3f} ± {auc.std():.3f}")

# --- error analysis: fit on the dev set, look at the worst mistakes ----------
best = models["logistic regression"].fit(X_dev, y_dev)
p = best.predict_proba(X_dev)[:, 1]
err = X_dev.assign(y=y_dev, p=p.round(2))
err["wrongness"] = np.abs(err.y - err.p)
worst = err.sort_values("wrongness", ascending=False).head(20)
print("\n20 worst errors, by group:")
print(worst.groupby(["sex", "y"]).size())
print(worst.head(5).to_string())
print("\nlocked test set (touch once):")
from sklearn.metrics import roc_auc_score, accuracy_score
pt = best.predict_proba(X_test)[:, 1]
print("test accuracy", round(accuracy_score(y_test, pt > .5), 3), " test ROC-AUC", round(roc_auc_score(y_test, pt), 3))
~~~
  ~~~out
model                     CV accuracy        CV ROC-AUC
majority-class baseline   0.528 ± 0.000     0.500 ± 0.000
logistic regression       0.731 ± 0.056     0.802 ± 0.055
gradient boosting         0.717 ± 0.030     0.779 ± 0.037

20 worst errors, by group:
sex     y
female  0    12
male    1     8
dtype: int64
     pclass     sex   age  sibsp   fare  y     p  wrongness
414       1  female  16.0      0  35.15  0  0.96       0.96
646       1  female   NaN      0   3.54  0  0.94       0.94
257       1  female   NaN      0  21.90  0  0.94       0.94
51        1  female  31.0      1   8.83  0  0.92       0.92
493       2  female   NaN      0  35.27  0  0.90       0.90

locked test set (touch once):
test accuracy 0.694  test ROC-AUC 0.767
~~~
  <p><b>Reading the rehearsal.</b> The baseline gets 52.8% (the share of survivors). Logistic regression reaches 73.1% (AUC 0.80), and gradient boosting does <i>not</i> beat it (71.7%, AUC 0.78) — the spread across folds (±0.03–0.06) is larger than the gap. That is no accident: this toy data was generated from a logistic model, so the simpler model is exactly right. On real data boosting often edges ahead by exploiting interactions, but the lesson is to <b>let cross-validation decide</b>, and prefer the simpler model when they tie. The 20 worst errors are all <i>confident</i> mistakes of two kinds: women the model was sure would survive who did not (12) and men it was sure would die who survived (8). Here that is just the built-in randomness — no feature could fix it. On the real file, this is where you find real structure: look for titles in the names, family groups, cabin decks, tickets shared between passengers, impossible ages, and check whether errors cluster in a class or age band.</p>
  <p>The final score on the locked test rows (accuracy 0.694, AUC 0.767 — each based on only 180 rows, so the standard error of the accuracy is about 0.034) is a bit lower than the cross-validation estimate, as expected for an honest, once-only measurement.</p>
  <p><b>Done when</b> you have (1) a cross-validated metric for baseline, linear model and boosted model on your real data, (2) a single test-set score reported once, and (3) <b>one paragraph</b> explaining the 20 worst errors — what the model got wrong, why you think so, and what feature or data fix you would try next. Then continue to deep learning, where the same ideas (split, validate, regularise, diagnose) apply to neural networks.</p>`;

export default {
  id:'classical-ml',
  startAt:0,
  title:'Classical machine learning',
  summary:'The vocabulary and tools of ML, from first principles: train/validation/test and leakage, linear and logistic regression with regularization, trees, forests and boosting, k-means, PCA and embeddings, metrics and calibration, bias–variance and cross-validation — with worked numbers, verified code and 18 interactive labs.',
  labs:L,
  sections:[S0,S1,S2,S3,S4,S5,S6],
  next:NEXT
};
