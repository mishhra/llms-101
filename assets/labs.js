// Reusable interactive labs. Each lab: {html, init(root, register)}. register(drawFn) re-runs draw on theme change.
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const col=()=>({acc:css('--acc'),grn:css('--grn'),red:css('--red'),org:css('--org'),pur:css('--pur'),mut:css('--mut'),grid:css('--grid'),axis:css('--axis'),txt:css('--txt')});
const alpha=(c,a)=>`color-mix(in srgb,${c} ${a*100}%,transparent)`;

function cv(root,w=640,h=380){const c=root.querySelector('canvas');const d=devicePixelRatio||1;c.width=w*d;c.height=h*d;const x=c.getContext('2d');x.scale(d,d);x.W=w;x.H=h;x.c=c;return x}
function pos(c,e,W,H){const r=c.getBoundingClientRect();return[(e.clientX-r.left)*W/r.width,(e.clientY-r.top)*H/r.height]}
function line(x,a,b,c,d,color,w=1,dash){x.beginPath();x.setLineDash(dash||[]);x.moveTo(a,b);x.lineTo(c,d);x.strokeStyle=color;x.lineWidth=w;x.stroke();x.setLineDash([])}
function arrow(x,a,b,c,d,color,w=3){line(x,a,b,c,d,color,w);const t=Math.atan2(d-b,c-a);x.beginPath();x.moveTo(c,d);x.lineTo(c-12*Math.cos(t-.4),d-12*Math.sin(t-.4));x.lineTo(c-12*Math.cos(t+.4),d-12*Math.sin(t+.4));x.fillStyle=color;x.fill()}
function txt(x,s,a,b,color,f='13px ui-monospace,Menlo,monospace'){x.fillStyle=color;x.font=f;x.fillText(s,a,b)}
function dot(x,a,b,r,color){x.beginPath();x.arc(a,b,r,0,7);x.fillStyle=color;x.fill()}
const slider=(id,label,min,max,step,val)=>`<label>${label}<input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><span class="v" id="${id}v"></span></label>`;
function bind(root,fn){const f=v=>(+v).toFixed(2).replace(/\.?0+$/,'');root.querySelectorAll('input[type=range]').forEach(i=>{i.oninput=()=>{root.querySelector('#'+i.id+'v').textContent=f(i.value);fn()};root.querySelector('#'+i.id+'v').textContent=f(i.value)})}
const val=(root,id)=>+root.querySelector('#'+id).value;
const read=(root,h)=>root.querySelector('.read').innerHTML=h;

export {css,col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read};

export const labs={
vec:{html:`<div class="lab"><h3>Lab · Adding vectors, dot product & cosine</h3><p class="hint">Drag the tips of <b class="c-acc">a</b> and <b class="c-org">b</b>. The <b class="c-grn">green arrow is the resultant a + b</b> (tip-to-tail: walk along a, then along b; the dashed sides complete the parallelogram). The <b class="c-red">red segment is the "shadow" of a on b</b>: how much of a points along b. The dot product equals |b| × that shadow.</p><canvas></canvas>
<div class="ctl"><label><input type="checkbox" id="sum" checked> show resultant a + b</label><label><input type="checkbox" id="proj" checked> show shadow of a on b</label><button class="ghost" id="same">Make a ∥ b</button><button class="ghost" id="perp">Make a ⟂ b</button><button class="ghost" id="long">Make b 3× longer</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root),O=[x.W/2,x.H/2],U=30;let a=[3,1],b=[1,2],drag=null;
 const P=v=>[O[0]+v[0]*U,O[1]-v[1]*U],on=id=>root.querySelector('#'+id).checked;
 const clamp=v=>{v[0]=Math.max(-5,Math.min(5,v[0]));v[1]=Math.max(-3,Math.min(3,v[1]))};
 function draw(){const c=col();x.clearRect(0,0,x.W,x.H);
  for(let i=-11;i<=11;i++){line(x,O[0]+i*U,0,O[0]+i*U,x.H,c.grid);line(x,0,O[1]+i*U,x.W,O[1]+i*U,c.grid)}
  line(x,0,O[1],x.W,O[1],c.axis);line(x,O[0],0,O[0],x.H,c.axis);
  const pa=P(a),pb=P(b),s=[a[0]+b[0],a[1]+b[1]],ps=P(s),na=Math.hypot(...a),nb=Math.hypot(...b),d=a[0]*b[0]+a[1]*b[1],cs=d/((na*nb)||1);
  const t1=Math.atan2(-a[1],a[0]),t2=Math.atan2(-b[1],b[0]);x.beginPath();x.arc(O[0],O[1],30,t1,t2,(((t2-t1+3*Math.PI)%(2*Math.PI))-Math.PI)<0);x.strokeStyle=c.pur;x.lineWidth=2.5;x.stroke();
  if(on('proj')&&nb>.01){const k=d/(nb*nb),pr=P([b[0]*k,b[1]*k]);line(x,pa[0],pa[1],pr[0],pr[1],c.red,1.5,[5,4]);line(x,O[0],O[1],pr[0],pr[1],c.red,7);dot(x,pr[0],pr[1],4,c.red)}
  if(on('sum')){line(x,pa[0],pa[1],ps[0],ps[1],c.org,1.5,[5,5]);line(x,pb[0],pb[1],ps[0],ps[1],c.acc,1.5,[5,5]);arrow(x,O[0],O[1],ps[0],ps[1],c.grn,4);txt(x,'a + b',ps[0]+10,ps[1]-8,c.grn,'bold 15px sans-serif')}
  arrow(x,O[0],O[1],pa[0],pa[1],c.acc);arrow(x,O[0],O[1],pb[0],pb[1],c.org);
  dot(x,pa[0],pa[1],7,c.acc);dot(x,pb[0],pb[1],7,c.org);
  txt(x,'a',pa[0]+10,pa[1]-10,c.acc,'bold 16px sans-serif');txt(x,'b',pb[0]+10,pb[1]-10,c.org,'bold 16px sans-serif');
  read(root,`<span>a=(${a.map(v=>v.toFixed(1))})</span><span>b=(${b.map(v=>v.toFixed(1))})</span><span class="c-grn">a+b=(${s.map(v=>v.toFixed(1))})</span><span>|a|=${na.toFixed(2)}</span><span>|b|=${nb.toFixed(2)}</span><span class="c-red">shadow of a on b=${(d/(nb||1)).toFixed(2)}</span><span class="c-org">a·b=${d.toFixed(2)} (=|b|×shadow)</span><span class="c-pur">cos θ=${cs.toFixed(3)}</span><span>θ=${(Math.acos(Math.max(-1,Math.min(1,cs)))*180/Math.PI).toFixed(0)}°</span>`)}
 x.c.onpointerdown=e=>{const p=pos(x.c,e,x.W,x.H);const d=[a,b].map(v=>Math.hypot(P(v)[0]-p[0],P(v)[1]-p[1]));drag=d[0]<d[1]?(d[0]<34?a:null):(d[1]<34?b:null);if(drag)x.c.setPointerCapture(e.pointerId)};
 x.c.onpointermove=e=>{if(!drag)return;const p=pos(x.c,e,x.W,x.H);drag[0]=(p[0]-O[0])/U;drag[1]=(O[1]-p[1])/U;clamp(drag);draw()};
 x.c.onpointerup=()=>drag=null;
 root.querySelectorAll('input[type=checkbox]').forEach(e=>e.onchange=draw);
 root.querySelector('#same').onclick=()=>{const k=Math.hypot(...a)/(Math.hypot(...b)||1);b=[a[0]/k*.6,a[1]/k*.6];clamp(b);draw()};
 root.querySelector('#perp').onclick=()=>{const k=Math.hypot(...a)/(Math.hypot(...b)||1);b=[-a[1]/k,a[0]/k];clamp(b);draw()};
 root.querySelector('#long').onclick=()=>{b=[b[0]*3,b[1]*3];clamp(b);draw()};
 reg(draw);draw()}},

mat:{html:`<div class="lab"><h3>Lab · A matrix reshapes space</h3><p class="hint">Edit the matrix [[a, b], [c, d]]. Green arrow = where (1,0) lands, red = where (0,1) lands. Dashed lines are eigenvectors (when they exist).</p><canvas></canvas>
<div class="ctl">${slider('a','a',-2,2,.1,1)}${slider('b','b',-2,2,.1,0)}${slider('c','c',-2,2,.1,0)}${slider('d','d',-2,2,.1,1)}</div>
<div class="ctl"><button class="ghost" data-p="1,0,0,1">Identity</button><button class="ghost" data-p="0.7,-0.7,0.7,0.7">Rotate 45°</button><button class="ghost" data-p="2,0,0,0.5">Stretch</button><button class="ghost" data-p="1,1,0,1">Shear</button><button class="ghost" data-p="1,1,1,1">Collapse (det 0)</button><button class="ghost" data-p="2,1,1,2">Symmetric</button></div>
<div class="read"></div></div>`,
init(root,reg){const x=cv(root),O=[x.W/2,x.H/2],U=36;
 function draw(){const c=col(),a=val(root,'a'),b=val(root,'b'),cc=val(root,'c'),d=val(root,'d');x.clearRect(0,0,x.W,x.H);
  const T=(u,v)=>[O[0]+(a*u+b*v)*U,O[1]-(cc*u+d*v)*U];
  for(let i=-9;i<=9;i++){line(x,...T(i,-9),...T(i,9),i?c.grid:c.axis,i?1:1.5);line(x,...T(-9,i),...T(9,i),i?c.grid:c.axis,i?1:1.5)}
  const s=[T(0,0),T(1,0),T(1,1),T(0,1)];x.beginPath();s.forEach((p,i)=>i?x.lineTo(...p):x.moveTo(...p));x.closePath();x.fillStyle=alpha(c.acc,.25);x.fill();
  const tr=a+d,det=a*d-b*cc,disc=tr*tr/4-det;let eg='none (pure rotation)';
  if(disc>=-1e-9){const r=Math.sqrt(Math.max(disc,0)),ls=[tr/2+r,tr/2-r];eg='';
   ls.forEach((l,k)=>{let v=Math.abs(b)>1e-6?[b,l-a]:Math.abs(cc)>1e-6?[l-d,cc]:(k?[0,1]:[1,0]);const n=Math.hypot(...v)||1;v=[v[0]/n,v[1]/n];
    line(x,O[0]-v[0]*320,O[1]+v[1]*320,O[0]+v[0]*320,O[1]-v[1]*320,c.org,2,[7,6]);eg+=`λ${k+1}=${l.toFixed(2)}  `})}
  arrow(x,O[0],O[1],...T(1,0),c.grn);arrow(x,O[0],O[1],...T(0,1),c.red);
  read(root,`<span class="c-org">determinant (area scale)=${det.toFixed(2)}</span><span>eigenvalues: ${eg}</span>`+(Math.abs(det)<.05?'<span class="c-red">space collapsed to a line!</span>':''))}
 bind(root,draw);
 root.querySelectorAll('[data-p]').forEach(bn=>bn.onclick=()=>{bn.dataset.p.split(',').forEach((v,i)=>{root.querySelector('#'+'abcd'[i]).value=v});bind(root,draw);draw()});
 reg(draw);draw()}},

der:{html:`<div class="lab"><h3>Lab · Slope of a curve</h3><p class="hint">Slide x. The orange line is the tangent; its slope is the derivative. Where the slope is 0 the curve is flat — a bottom, a top, or a saddle.</p><canvas></canvas>
<div class="ctl"><label>function <select id="f"><option value="0">x²</option><option value="1">sin(x)</option><option value="2">x³ − 3x</option></select></label>${slider('x','x',-3,3,.05,1)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root),F=[[v=>v*v,v=>2*v],[Math.sin,Math.cos],[v=>v**3-3*v,v=>3*v*v-3]];
 function draw(){const c=col(),[f,df]=F[+root.querySelector('#f').value],X=val(root,'x');x.clearRect(0,0,x.W,x.H);
  const sx=x.W/8,lo=-6,hi=8,sy=x.H/(hi-lo),px=v=>x.W/2+v*sx,py=v=>x.H-(v-lo)*sy;
  line(x,0,py(0),x.W,py(0),c.axis);line(x,px(0),0,px(0),x.H,c.axis);
  x.beginPath();for(let v=-4;v<=4;v+=.02)v===-4?x.moveTo(px(v),py(f(v))):x.lineTo(px(v),py(f(v)));x.strokeStyle=c.acc;x.lineWidth=3;x.stroke();
  const m=df(X),y=f(X);line(x,px(X-2),py(y-2*m),px(X+2),py(y+2*m),c.org,2.5);dot(x,px(X),py(y),7,c.red);
  read(root,`<span>x=${X.toFixed(2)}</span><span>f(x)=${y.toFixed(2)}</span><span class="c-org">slope f′(x)=${m.toFixed(2)}</span><span>${Math.abs(m)<.15?'flat — a candidate minimum/maximum':m>0?'uphill → step left to go down':'downhill → step right to go down'}</span>`)}
 bind(root,draw);root.querySelector('#f').onchange=draw;reg(draw);draw()}},

grad:{html:`<div class="lab"><h3>Lab · The gradient on a 3-D loss landscape</h3><p class="hint">The surface is the loss f(x, y) = x² + 3y². The <b>floor</b> holds the two parameters (x, y); the <b>height</b> is the loss. Drag to rotate, scroll to zoom, click the surface to move the ball. <b class="c-org">Orange</b> = uphill (the gradient), <b class="c-grn">green</b> = the way learning steps. The flat arrows on the floor show the same two directions in parameter space.</p><div class="three" data-pick></div><div class="ctl"><button id="roll">▶ Roll downhill</button><button class="ghost" id="rst">Reset ball</button><button class="ghost" id="top">Top view</button></div><div class="read"></div></div>`,
init(root,reg){import('./three-lab.js').then(({surface3d,palette})=>{
 const f=(x,y)=>x*x+3*y*y;let p=[-2.2,1.3],path=[],tm=null;
 const S=surface3d(root.querySelector('.three'),{f,xr:[-3,3],yr:[-3,3],height:4,onPick:(x,y)=>{clearInterval(tm);p=[Math.max(-3,Math.min(3,x)),Math.max(-3,Math.min(3,y))];path=[];upd()}});
 const T=S.THREE,ball=S.ball(palette().red,.3),up=S.arrow(palette().org),down=S.arrow(palette().grn),fUp=S.arrow(palette().org),fDown=S.arrow(palette().grn),drop=S.dropLine(palette().mut),tr=S.trail(palette().red);
 function upd(){const g=[2*p[0],6*p[1]],n=Math.hypot(...g)||1,P=S.P(p[0],p[1]);ball.position.copy(P).add(new T.Vector3(0,.2,0));
  const e=.05,a=S.P(p[0]+g[0]/n*e,p[1]+g[1]/n*e).sub(P).normalize(),L=Math.min(2.2,.5+n*.18);
  up.userData.set(P.clone().add(new T.Vector3(0,.2,0)),a,L);down.userData.set(P.clone().add(new T.Vector3(0,.2,0)),a.clone().negate(),L);
  const fl=new T.Vector3(g[0]/n,0,g[1]/n),F=new T.Vector3(P.x,.03,P.z);fUp.userData.set(F,fl,L);fDown.userData.set(F,fl.clone().negate(),L);
  drop.userData.set(P);tr.set(path.map(q=>S.P(q[0],q[1])));
  read(root,`<span>point=(${p[0].toFixed(2)}, ${p[1].toFixed(2)})</span><span>loss=${f(...p).toFixed(2)}</span><span class="c-org">∇f=(${g[0].toFixed(2)}, ${g[1].toFixed(2)})</span><span class="c-grn">step direction −∇f</span>`)}
 root.querySelector('#roll').onclick=()=>{clearInterval(tm);path=[[...p]];tm=setInterval(()=>{p=[p[0]-.06*2*p[0],p[1]-.06*6*p[1]];path.push([...p]);upd();if(Math.hypot(p[0],p[1])<.02)clearInterval(tm)},60)};
 root.querySelector('#rst').onclick=()=>{clearInterval(tm);p=[-2.2,1.3];path=[];upd()};
 root.querySelector('#top').onclick=()=>{S.camera.position.set(0,17,.01);S.controls.target.set(0,0,0)};
 reg(()=>{S.recolor();const c=palette();ball.material.color.set(c.red);up.userData.color(c.org);fUp.userData.color(c.org);down.userData.color(c.grn);fDown.userData.color(c.grn);tr.color(c.red)});
 upd()})}},

bayes:{html:`<div class="lab"><h3>Lab · Why base rates matter</h3><p class="hint">1000 people. <b class="c-grn">Green</b> = sick and test positive, <b class="c-red">red</b> = sick but missed, <b class="c-org">orange</b> = healthy but test positive (false alarm), grey = healthy and negative. Among everyone who tests positive, how many are really sick?</p><canvas></canvas>
<div class="ctl">${slider('pv','prevalence %',.1,30,.1,1)}${slider('se','sensitivity %',50,100,1,90)}${slider('fp','false-positive %',0,30,1,9)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300);
 function draw(){const c=col(),pv=val(root,'pv')/100,se=val(root,'se')/100,fp=val(root,'fp')/100;x.clearRect(0,0,x.W,x.H);
  const sick=1000*pv,tp=sick*se,fn=sick-tp,fpn=(1000-sick)*fp;
  const seq=[[tp,c.grn],[fn,c.red],[fpn,c.org]];const cols=50,sz=x.W/cols;let k=0;
  const put=color=>{dot(x,(k%cols+.5)*sz,(Math.floor(k/cols)+.5)*sz*1.02+4,sz*.37,color);k++};
  seq.forEach(([n,color])=>{for(let i=0,r=Math.round(n);i<r&&k<1000;i++)put(color)});
  while(k<1000)put(c.grid==='#ebe8df'?'#d4d0c5':'#3a3a3a');
  read(root,`<span class="c-grn">true positives ${tp.toFixed(1)}</span><span class="c-org">false alarms ${fpn.toFixed(1)}</span><span class="c-acc">P(sick | positive) = ${(tp/(tp+fpn||1)*100).toFixed(1)}%</span>`)}
 bind(root,draw);reg(draw);draw()}},

soft:{html:`<div class="lab"><h3>Lab · Softmax: scores → probabilities</h3><p class="hint">These are a model's raw scores (logits) for four candidate next tokens. Softmax makes them a probability distribution. Lower the temperature to make the model more confident, raise it to make it more random.</p><canvas></canvas>
<div class="ctl">${[0,1,2,3].map((i,k)=>slider('z'+i,['mat','cat','dog','the'][i],-3,5,.1,[2.5,2,0.5,-1][i])).join('')}${slider('T','temperature',.1,3,.05,1)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,240),names=['mat','cat','dog','the'];
 function draw(){const c=col(),T=val(root,'T'),z=[0,1,2,3].map(i=>val(root,'z'+i)/T),m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b),p=e.map(v=>v/s);x.clearRect(0,0,x.W,x.H);
  p.forEach((v,i)=>{const X=50+i*145,h=v*170;x.fillStyle=c.acc;x.fillRect(X,200-h,80,h);txt(x,(v*100).toFixed(1)+'%',X+8,192-h,c.txt,'bold 14px ui-monospace,monospace');txt(x,names[i],X+24,224,c.mut)});
  line(x,30,200,x.W-20,200,c.axis);
  read(root,`<span>sum of probabilities = ${p.reduce((a,b)=>a+b).toFixed(3)}</span><span class="c-acc">entropy = ${(-p.reduce((a,v)=>a+v*Math.log2(v+1e-12),0)).toFixed(2)} bits</span>`)}
 bind(root,draw);reg(draw);draw()}},

ent:{html:`<div class="lab"><h3>Lab · Entropy, cross-entropy, KL</h3><p class="hint"><b class="c-acc">p</b> = what really happens, <b class="c-org">q</b> = what the model believes, over 4 possible next tokens. Drag the q sliders toward p and watch KL fall to 0. That is training.</p><canvas></canvas>
<div class="ctl"><b class="c-acc">p</b>${[0,1,2,3].map(i=>slider('p'+i,'',.01,1,.01,[.5,.25,.15,.1][i])).join('')}</div>
<div class="ctl"><b class="c-org">q</b>${[0,1,2,3].map(i=>slider('q'+i,'',.01,1,.01,.25)).join('')}<button class="ghost" id="m">Set q = p</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,260);const nm=a=>{const s=a.reduce((u,v)=>u+v,0);return a.map(v=>v/s)};
 function draw(){const c=col(),p=nm([0,1,2,3].map(i=>val(root,'p'+i))),q=nm([0,1,2,3].map(i=>val(root,'q'+i)));x.clearRect(0,0,x.W,x.H);
  const H=-p.reduce((s,v)=>s+v*Math.log2(v),0),CE=-p.reduce((s,v,i)=>s+v*Math.log2(q[i]),0);
  p.forEach((v,i)=>{const X=60+i*140;x.fillStyle=c.acc;x.fillRect(X,225-v*190,42,v*190);x.fillStyle=c.org;x.fillRect(X+46,225-q[i]*190,42,q[i]*190);
   txt(x,v.toFixed(2),X,217-v*190,c.acc);txt(x,q[i].toFixed(2),X+46,217-q[i]*190,c.org);txt(x,'token '+(i+1),X+16,248,c.mut)});
  read(root,`<span class="c-acc">entropy H(p)=${H.toFixed(3)} bits</span><span class="c-org">cross-entropy H(p,q)=${CE.toFixed(3)} bits</span><span class="c-red">KL=${(CE-H).toFixed(3)}</span><span>perplexity=${Math.pow(2,CE).toFixed(2)}</span>`)}
 bind(root,draw);
 root.querySelector('#m').onclick=()=>{[0,1,2,3].forEach(i=>root.querySelector('#q'+i).value=root.querySelector('#p'+i).value);bind(root,draw);draw()};reg(draw);draw()}},

gd:{html:`<div class="lab"><h3>Lab · Three optimisers racing down a narrow valley</h3><p class="hint">3-D loss surface of a long narrow valley (height is rescaled to fit). Press Run and watch <b class="c-acc">gradient descent</b>, <b class="c-org">momentum</b> and <b class="c-pur">Adam</b> start from the same point. Raise "valley steepness" to make plain descent zig-zag; push the learning rate up to see divergence. Click the surface to choose a new start.</p><div class="three" data-pick></div>
<div class="ctl">${slider('lr','learning rate',.01,.6,.01,.12)}${slider('k','valley steepness',1,20,1,8)}</div>
<div class="ctl"><button id="run">▶ Run</button><button class="ghost" id="clr">Reset</button><button class="ghost" id="top">Top view</button></div><div class="read"></div></div>`,
init(root,reg){import('./three-lab.js').then(({surface3d,palette})=>{
 let start=[-3.2,2],tm=null,k=val(root,'k');const Lf=()=>(x,y)=>.5*(x*x+k*y*y);
 const S=surface3d(root.querySelector('.three'),{f:Lf(),xr:[-4,4],yr:[-3,3],height:4,curve:'sqrt',onPick:(x,y)=>{reset();start=[Math.max(-4,Math.min(4,x)),Math.max(-3,Math.min(3,y))];show()}});
 const names=[['Gradient descent','acc'],['Momentum','org'],['Adam','pur']];
 const col3=()=>{const c=palette();return names.map(n=>c[n[1]])};
 let paths=[[],[],[]];const cs=col3();
 const balls=cs.map(c=>S.ball(c,.24)),trs=cs.map(c=>S.trail(c,320)),startBall=S.ball(palette().red,.3);
 const clampP=q=>[Math.max(-4.2,Math.min(4.2,q[0])),Math.max(-3.2,Math.min(3.2,q[1]))];
 const loss=q=>.5*(q[0]*q[0]+k*q[1]*q[1]);
 function show(){const f=Lf();startBall.position.copy(S.P(...clampP(start))).add(new S.THREE.Vector3(0,.2,0));
  paths.forEach((pa,i)=>{const pts=pa.map(q=>{const c=clampP(q);return S.P(c[0],c[1])});trs[i].set(pts);
   const last=pa.length?clampP(pa[pa.length-1]):start;balls[i].position.copy(S.P(...last)).add(new S.THREE.Vector3(0,.2,0))});
  read(root,names.map((n,i)=>{const l=paths[i].length?paths[i][paths[i].length-1]:start;const L=loss(l);return `<span class="c-${n[1]}">${n[0]}: loss ${isFinite(L)&&L<1e6?L.toFixed(3):'diverged'}</span>`}).join('')+`<span>steps=${Math.max(0,paths[0].length-1)}</span>`)}
 function reset(){clearInterval(tm);paths=[[],[],[]]}
 function run(){reset();const lr=val(root,'lr'),b1=.9,b2=.999;k=val(root,'k');
  const st=[{w:[...start]},{w:[...start],v:[0,0]},{w:[...start],m:[0,0],s:[0,0]}];paths=st.map(s=>[[...s.w]]);let t=0;
  tm=setInterval(()=>{t++;st.forEach((s,i)=>{if(!isFinite(loss(s.w))||loss(s.w)>1e6)return;const g=[s.w[0],k*s.w[1]];
    if(i===0)s.w=[s.w[0]-lr*g[0],s.w[1]-lr*g[1]];
    else if(i===1){s.v=[b1*s.v[0]+g[0],b1*s.v[1]+g[1]];s.w=[s.w[0]-lr*s.v[0]*.5,s.w[1]-lr*s.v[1]*.5]}
    else{s.m=s.m.map((u,j)=>b1*u+(1-b1)*g[j]);s.s=s.s.map((u,j)=>b2*u+(1-b2)*g[j]**2);s.w=s.w.map((u,j)=>u-lr*(s.m[j]/(1-b1**t))/(Math.sqrt(s.s[j]/(1-b2**t))+1e-8))}
    paths[i].push([...s.w])});show();if(t>300)clearInterval(tm)},45)}
 root.querySelector('#run').onclick=run;root.querySelector('#clr').onclick=()=>{reset();show()};
 root.querySelector('#top').onclick=()=>{S.camera.position.set(0,17,.01);S.controls.target.set(0,0,0)};
 bind(root,()=>{reset();k=val(root,'k');S.setF(Lf());show()});
 reg(()=>{S.recolor();const c=col3();balls.forEach((b,i)=>b.material.color.set(c[i]));trs.forEach((t,i)=>t.color(c[i]));startBall.material.color.set(palette().red)});
 show()})}},

embed:{html:`<div class="lab"><h3>Lab · Why cosine beats the raw dot product</h3><p class="hint">Nine "words" drawn as 2-D vectors (real embeddings have hundreds or thousands of dimensions). Pick a query word and rank the others by dot product or by cosine. Notice how the dot product favours <i>long</i> vectors, while cosine only cares about direction.</p><canvas></canvas>
<div class="ctl"><label>query word <select id="w"></select></label><label>rank by <select id="m"><option value="cos">cosine similarity</option><option value="dot">raw dot product</option></select></label></div><div id="tb"></div></div>`,
init(root,reg){const x=cv(root,640,380),O=[x.W/2,x.H/2],U=46;
 const W=[['king',3,50],['queen',2.6,72],['prince',1.5,58],['apple',2.5,165],['mango',3.2,180],['banana',1.2,150],['car',3,-50],['truck',3.6,-62],['bike',1,-38]]
  .map(([n,r,d])=>({n,v:[r*Math.cos(d*Math.PI/180),r*Math.sin(d*Math.PI/180)]}));
 const sel=root.querySelector('#w');sel.innerHTML=W.map(w=>`<option>${w.n}</option>`).join('');sel.value='banana';
 const P=v=>[O[0]+v[0]*U,O[1]-v[1]*U],nrm=v=>Math.hypot(...v),dotp=(a,b)=>a[0]*b[0]+a[1]*b[1];
 function draw(){const c=col(),q=W.find(w=>w.n===sel.value),mode=root.querySelector('#m').value;x.clearRect(0,0,x.W,x.H);
  for(let i=-7;i<=7;i++){line(x,O[0]+i*U,0,O[0]+i*U,x.H,c.grid);line(x,0,O[1]+i*U,x.W,O[1]+i*U,c.grid)}
  line(x,0,O[1],x.W,O[1],c.axis);line(x,O[0],0,O[0],x.H,c.axis);
  const rows=W.filter(w=>w!==q).map(w=>({n:w.n,dot:dotp(q.v,w.v),cos:dotp(q.v,w.v)/(nrm(q.v)*nrm(w.v))})).sort((a,b)=>b[mode]-a[mode]);
  W.forEach(w=>{const p=P(w.v),isq=w===q,top=rows[0].n===w.n;const color=isq?c.red:top?c.grn:c.mut;arrow(x,O[0],O[1],p[0],p[1],color,isq||top?3:1.5);txt(x,w.n,p[0]+(p[0]>O[0]?8:-8-w.n.length*7.6),p[1]+(p[1]>O[1]?16:-8),color,'bold 13px sans-serif')});
  root.querySelector('#tb').innerHTML=`<table class="tbl"><tr><th>#</th><th>word</th><th>dot product</th><th>cosine</th></tr>${rows.map((r,i)=>`<tr><td>${i+1}</td><td>${r.n}</td><td${mode==='dot'?' class="c-acc"':''}>${r.dot.toFixed(2)}</td><td${mode==='cos'?' class="c-acc"':''}>${r.cos.toFixed(3)}</td></tr>`).join('')}</table>`}
 sel.onchange=draw;root.querySelector('#m').onchange=draw;reg(draw);draw()}},

fit:{html:`<div class="lab"><h3>Lab · Fit a line by gradient descent</h3><p class="hint">30 noisy points were generated from y = 3x + 2. The model is y&#770; = w·x + b. Drag w and b by hand to feel the loss (mean squared error), or press Step to let gradient descent do it. This is the project at the end of this topic, visualised. Below, the same problem as a 3-D <b>loss landscape</b>: the floor is every possible (w, b) pair, height is the loss, and the ball is your current line. Gradient descent rolls it to the bottom of the bowl.</p><canvas></canvas><div class="three" data-pick style="margin-top:14px"></div>
<div class="ctl">${slider('w','w',-2,6,'any',0)}${slider('b','b',-2,5,'any',0)}${slider('lr','learning rate',.01,.6,.01,.1)}</div>
<div class="ctl"><button id="step">Step</button><button id="run" class="ghost">Run 40 steps</button><button id="rst" class="ghost">Reset</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,340);let s=7;const rnd=()=>(s=(s*16807)%2147483647)/2147483647;
 const D=Array.from({length:30},()=>{const u=rnd()*2.2-1.1,n=(rnd()+rnd()+rnd()-1.5)*.5;return[u,3*u+2+n]});
 const sw=root.querySelector('#w'),sb=root.querySelector('#b');let tm=null;
 const px=u=>x.W*(u+1.3)/2.6,py=v=>x.H-(v+2)/9*x.H;
 const setv=(el,v)=>{el.value=v;root.querySelector('#'+el.id+'v').textContent=(+v).toFixed(2)};
 function stats(){const w=+sw.value,b=+sb.value;let L=0,gw=0,gb=0;D.forEach(([u,v])=>{const e=w*u+b-v;L+=e*e;gw+=2*e*u;gb+=2*e});const n=D.length;return{w,b,L:L/n,gw:gw/n,gb:gb/n}}
 function draw(){const c=col(),t=stats();x.clearRect(0,0,x.W,x.H);
  line(x,0,py(0),x.W,py(0),c.axis);line(x,px(0),0,px(0),x.H,c.axis);
  line(x,px(-1.3),py(t.w*-1.3+t.b),px(1.3),py(t.w*1.3+t.b),c.acc,3);
  D.forEach(([u,v])=>{line(x,px(u),py(v),px(u),py(t.w*u+t.b),c.red,1.2,[3,3]);dot(x,px(u),py(v),4.5,c.org)});
  if(S3){const P=S3.P(Math.max(-2,Math.min(6,t.w)),Math.max(-2,Math.min(5,t.b)));ball.position.copy(P).add(new S3.THREE.Vector3(0,.2,0));path.push([t.w,t.b]);if(path.length>200)path.shift();tr.set(path.map(q=>S3.P(Math.max(-2,Math.min(6,q[0])),Math.max(-2,Math.min(5,q[1])))))}
  read(root,`<span>w=${t.w.toFixed(3)}</span><span>b=${t.b.toFixed(3)}</span><span class="c-red">loss (MSE)=${t.L.toFixed(3)}</span><span class="c-acc">∂L/∂w=${t.gw.toFixed(2)}</span><span class="c-acc">∂L/∂b=${t.gb.toFixed(2)}</span><span>target: w≈3, b≈2</span>`)}
 function step(){const t=stats(),lr=val(root,'lr');setv(sw,t.w-lr*t.gw);setv(sb,t.b-lr*t.gb);draw()}
 bind(root,draw);
 root.querySelector('#step').onclick=step;
 root.querySelector('#run').onclick=()=>{clearInterval(tm);let k=0;tm=setInterval(()=>{step();if(++k>=40)clearInterval(tm)},60)};
 root.querySelector('#rst').onclick=()=>{clearInterval(tm);setv(sw,0);setv(sb,0);path=[];draw()};
 let S3=null,ball=null,tr=null,path=[];
 import('./three-lab.js').then(({surface3d,palette})=>{
  const Lw=(w,b)=>{let L=0;D.forEach(([u,v])=>{const e=w*u+b-v;L+=e*e});return L/D.length};
  S3=surface3d(root.querySelector('.three'),{f:Lw,xr:[-2,6],yr:[-2,5],height:4.5,curve:'sqrt',cam:[11,9,12],onPick:(w,b)=>{clearInterval(tm);path=[];setv(sw,Math.max(-2,Math.min(6,w)));setv(sb,Math.max(-2,Math.min(5,b)));draw()}});
  ball=S3.ball(palette().red,.3);tr=S3.trail(palette().red,200);
  reg(()=>{S3.recolor();ball.material.color.set(palette().red);tr.color(palette().red)});draw()});
 reg(draw);draw()}},

pipeline:{html:`<div class="lab"><h3>Lab · The journey of one sentence</h3><p class="hint">Click a stage, or press Play. The example is the same one used below.</p><div class="pipe"></div><div class="pdet"></div><div class="ctl"><button id="play">▶ Play</button></div></div>`,
init(root){
 const arrow='<svg width="18" height="14" viewBox="0 0 18 14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 7h15M10 1l6 6-6 6"/></svg>';
 const chips=a=>a.map(t=>`<span class="chip">${t}</span>`).join('');
 const S=[
  ['Text','The model receives raw text.',()=>chips(['The cat sat on the'])],
  ['Tokens','Text is split into tokens; each token is looked up as an integer id in the vocabulary.',()=>chips(['The→464','␣cat→3797','␣sat→3332','␣on→319','␣the→262'])],
  ['Vectors','Each id becomes an embedding: a learned vector (real models: 768–12,288 numbers).',()=>chips(['cat → [0.21, −0.80, 0.05, 0.47, …]','sat → [−0.33, 0.12, 0.64, −0.09, …]'])+'<p>Section 1</p>'],
  ['Matrix layers','Dozens of layers of matrix multiplications (plus attention) mix information between tokens.',()=>chips(['y = W·x + b','× ~32–100 layers'])+'<p>Section 2</p>'],
  ['Probabilities','The last layer scores every vocabulary token; softmax turns scores into probabilities.',()=>[['mat',.55],['sofa',.25],['roof',.15],['moon',.05]].map(([n,p])=>`<div class="mbar"><span style="width:44px">${n}</span><i style="width:${p*260}px"></i><span>${p.toFixed(2)}</span></div>`).join('')+'<p>Section 4</p>'],
  ['Loss','Training only: compare with the true next token ("mat").',()=>chips(['loss = −ln 0.55 = 0.60'])+'<p>Section 5</p>'],
  ['Gradients','Backpropagation: for every weight, which way and how much does the loss change?',()=>chips(['∂loss/∂w₁','∂loss/∂w₂','… billions'])+'<p>Section 3</p>'],
  ['Update','Nudge every weight a little against its gradient, then repeat on the next batch.',()=>chips(['w ← w − η · ∂loss/∂w'])+'<p>Section 6</p>']];
 const bar=root.querySelector('.pipe'),det=root.querySelector('.pdet');let cur=0,tm=null;
 bar.innerHTML=S.map((s,i)=>`<button class="st" data-i="${i}"><em>${i+1}</em>${s[0]}</button>`+'').join('');
 function show(i){cur=i;bar.querySelectorAll('.st').forEach((b,k)=>b.classList.toggle('on',k===i));det.innerHTML=`<h4>${i+1}. ${S[i][0]}</h4><p>${S[i][1]}</p><div>${S[i][2]()}</div>`}
 bar.onclick=e=>{const b=e.target.closest('.st');if(b){clearInterval(tm);show(+b.dataset.i)}};
 root.querySelector('#play').onclick=()=>{clearInterval(tm);show(0);tm=setInterval(()=>{if(cur>=S.length-1){clearInterval(tm);return}show(cur+1)},1400)};
 show(0)}},

matvec:{html:`<div class="lab"><h3>Lab · Matrix × vector, one row at a time</h3><p class="hint">Edit any number. Hover (or tap) an output to see which row of the matrix produced it: each output is the dot product of one row with the input vector.</p>
<div class="mv"><div class="mat3" id="W" style="grid-template-columns:repeat(3,auto)"></div><span class="op">×</span><div class="mat3" id="X"></div><span class="op">=</span><div class="mat3" id="Y"></div></div><div class="mv-calc"></div></div>`,
init(root){
 const Wv=[[2,0,1],[1,3,0],[0,1,-1]],Xv=[1,2,3];let row=0;
 const W=root.querySelector('#W'),X=root.querySelector('#X'),Y=root.querySelector('#Y'),calc=root.querySelector('.mv-calc');
 W.innerHTML=Wv.map((r,i)=>r.map((v,j)=>`<input type="number" step="0.5" value="${v}" data-i="${i}" data-j="${j}">`).join('')).join('');
 X.innerHTML=Xv.map((v,j)=>`<input type="number" step="0.5" value="${v}" data-j="${j}">`).join('');
 Y.innerHTML=Wv.map((_,i)=>`<output data-i="${i}"></output>`).join('');
 const wi=()=>[...W.querySelectorAll('input')],xi=()=>[...X.querySelectorAll('input')],yo=()=>[...Y.querySelectorAll('output')];
 function upd(){const w=wi().map(e=>+e.value),x=xi().map(e=>+e.value);
  const y=[0,1,2].map(i=>[0,1,2].reduce((s,j)=>s+w[i*3+j]*x[j],0));
  yo().forEach((o,i)=>{o.textContent=+y[i].toFixed(2);o.classList.toggle('hl',i===row)});
  wi().forEach(e=>e.classList.toggle('hl',+e.dataset.i===row));xi().forEach(e=>e.classList.add('hl'));
  const t=[0,1,2].map(j=>`${w[row*3+j]}·${x[j]}`).join(' + ');
  calc.innerHTML=`output ${row+1} = row ${row+1} · x = ${t} = <b class="c-acc">${+y[row].toFixed(2)}</b>`}
 root.addEventListener('input',upd);
 Y.onmouseover=Y.onclick=e=>{const o=e.target.closest('output');if(o){row=+o.dataset.i;upd()}};
 W.onmouseover=e=>{const o=e.target.closest('input');if(o){row=+o.dataset.i;upd()}};
 upd()}},

backprop:{html:`<div class="lab"><h3>Lab · Backpropagation on a tiny graph</h3><p class="hint">L = (w·x + b − y)² with x = 3 and y = 10. Green boxes show forward values (left → right). Red numbers show how much the loss changes per unit change in each node; they flow right → left by multiplying local slopes. Press "Gradient step" and watch the loss fall.</p><canvas></canvas>
<div class="ctl">${slider('w','w',-1,6,.1,2)}${slider('b','b',-3,3,.1,1)}${slider('lr','learning rate',.005,.1,.005,.03)}<button id="st">Gradient step</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,290);const X=3,Y=10;
 const setv=(id,v)=>{const e=root.querySelector('#'+id);e.value=v;root.querySelector('#'+id+'v').textContent=(+v).toFixed(2).replace(/\.?0+$/,'')};
 function calc(){const w=val(root,'w'),b=val(root,'b'),z=w*X,a=z+b,e=a-Y,L=e*e,g=2*e;return{w,b,z,a,e,L,g}}
 function node(c,px,py,label,v,gl,gv,color){const W=78,H=52;x.fillStyle=color;x.beginPath();x.roundRect(px-W/2,py-H/2,W,H,12);x.fill();
  x.fillStyle='#fff';x.textAlign='center';x.font='600 11px ui-monospace,Menlo,monospace';x.fillText(label,px,py-5);x.font='bold 15px ui-monospace,Menlo,monospace';x.fillText(v.toFixed(2),px,py+14);
  x.fillStyle=c.mut;x.font='12px ui-monospace,Menlo,monospace';x.fillText(gl,px,py+H/2+20);x.fillStyle=c.red;x.font='bold 15px ui-monospace,Menlo,monospace';x.fillText(gv,px,py+H/2+38);x.textAlign='left'}
 function draw(){const c=col(),t=calc();x.clearRect(0,0,x.W,x.H);
  const P=[62,192,322,452,582],Yc=110,By=Yc+112;
  const nodes=[['w',t.w,'∂L/∂w',(t.g*X).toFixed(2)],['z = w·x',t.z,'∂L/∂z',t.g.toFixed(2)],['a = z + b',t.a,'∂L/∂a',t.g.toFixed(2)],['e = a − y',t.e,'∂L/∂e',t.g.toFixed(2)],['L = e²',t.L,'∂L/∂L','1']];
  const ops=['× 3','+ b','− 10','( )²'],back=['× x','× 1','× 1','× 2e'];
  for(let i=0;i<4;i++){const x0=P[i]+44,x1=P[i+1]-44;arrow(x,x0,Yc,x1,Yc,c.acc,2.5);
   x.textAlign='center';x.font='12px ui-monospace,Menlo,monospace';x.fillStyle=c.mut;x.fillText(ops[i],(x0+x1)/2,Yc-12);
   arrow(x,x1,By,x0,By,c.red,1.8);x.fillStyle=c.red;x.fillText(back[i],(x0+x1)/2,By+18);x.textAlign='left'}
  nodes.forEach((n,i)=>node(c,P[i],Yc,n[0],n[1],n[2],n[3],i===4?c.org:c.acc));
  const bx=P[2],by=30;x.fillStyle=c.pur;x.beginPath();x.roundRect(bx-42,by-18,84,36,12);x.fill();x.fillStyle='#fff';x.textAlign='center';x.font='bold 14px ui-monospace,Menlo,monospace';x.fillText('b = '+t.b.toFixed(2),bx,by+5);
  line(x,bx,by+18,bx,Yc-26,c.purple||c.pur,2);x.textAlign='left';x.fillStyle=c.red;x.font='bold 14px ui-monospace,Menlo,monospace';x.fillText('∂L/∂b = '+t.g.toFixed(2),bx+60,by+5);
  read(root,`<span class="c-org">loss L=${t.L.toFixed(3)}</span><span class="c-red">∂L/∂w=${(t.g*X).toFixed(2)}</span><span class="c-red">∂L/∂b=${t.g.toFixed(2)}</span><span>${t.g<0?'negative slope → increase w and b':'positive slope → decrease w and b'}</span>`)}
 bind(root,draw);
 root.querySelector('#st').onclick=()=>{const t=calc(),lr=val(root,'lr');setv('w',t.w-lr*t.g*X);setv('b',t.b-lr*t.g);draw()};
 reg(draw);draw()}},

nll:{html:`<div class="lab"><h3>Lab · The loss curve: −ln p</h3><p class="hint">p is the probability the model gave to the <i>correct</i> next token. Slide it: near 1 the loss is almost 0; as p → 0 the loss shoots up, so confident wrong answers are punished hardest.</p><canvas></canvas><div class="ctl">${slider('p','p(correct token)',.01,1,.01,.55)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,300),L=40,B=40,R=20,T=20;
 const px=p=>L+p*(x.W-L-R),py=v=>x.H-B-v/4.8*(x.H-B-T);
 function draw(){const c=col(),p=val(root,'p'),v=-Math.log(p);x.clearRect(0,0,x.W,x.H);
  [0,1,2,3,4].forEach(k=>{line(x,L,py(k),x.W-R,py(k),c.grid);txt(x,String(k),12,py(k)+4,c.mut)});
  [0,.25,.5,.75,1].forEach(k=>{line(x,px(k),T,px(k),x.H-B,c.grid);txt(x,k.toFixed(2),px(k)-12,x.H-B+18,c.mut)});
  line(x,L,x.H-B,x.W-R,x.H-B,c.axis);line(x,L,T,L,x.H-B,c.axis);
  txt(x,'loss = −ln p',L+10,T+14,c.mut);txt(x,'p →',x.W-R-30,x.H-6,c.mut);
  x.beginPath();for(let q=.011;q<=1;q+=.005){const X=px(q),Y=py(Math.min(-Math.log(q),4.8));q<.012?x.moveTo(X,Y):x.lineTo(X,Y)}x.strokeStyle=c.acc;x.lineWidth=3;x.stroke();
  line(x,px(p),py(v),px(p),x.H-B,c.org,1.5,[5,4]);line(x,L,py(v),px(p),py(v),c.org,1.5,[5,4]);dot(x,px(p),py(v),7,c.red);
  read(root,`<span>p=${p.toFixed(2)}</span><span class="c-red">loss=${v.toFixed(3)} nats</span><span>perplexity=${(1/p).toFixed(2)}</span>`)}
 bind(root,draw);reg(draw);draw()}}
};
