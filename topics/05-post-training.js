// Topic 5 — Post-training and fine-tuning.
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ---------------- shared helpers ---------------- */
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const sig=v=>1/(1+Math.exp(-v));
const softmax=(z,T=1)=>{const m=Math.max(...z),e=z.map(v=>Math.exp((v-m)/T)),s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s)};
const rng=seed=>{let s=seed>>>0||1;return()=>(s=(s*1664525+1013904223)>>>0)/4294967296};
const gauss=r=>Math.sqrt(-2*Math.log(r()||1e-9))*Math.cos(2*Math.PI*r());
const GIB=2**30;
const tc=(x,s,a,b,color,f)=>{x.textAlign='center';txt(x,s,a,b,color,f);x.textAlign='left'};
const tr=(x,s,a,b,color,f)=>{x.textAlign='right';txt(x,s,a,b,color,f);x.textAlign='left'};
const sel=(id,label,opts,def=0)=>`<label>${label}<select id="${id}">${opts.map((o,i)=>`<option value="${i}"${i===def?' selected':''}>${o}</option>`).join('')}</select></label>`;
const chk=(id,label,on)=>`<label><input type="checkbox" id="${id}"${on?' checked':''}> ${label}</label>`;
const on=(root,id)=>root.querySelector('#'+id).checked;
const sv=(root,id)=>+root.querySelector('#'+id).value;
// range inputs show a formatted value; selects and checkboxes just redraw
const wire=(root,fn,fmt={})=>{
  root.querySelectorAll('input[type=range]').forEach(i=>{const s=root.querySelector('#'+i.id+'v');const sh=()=>{s.textContent=fmt[i.id]?fmt[i.id](+i.value):(+i.value).toFixed(2).replace(/\.?0+$/,'')};i.oninput=()=>{sh();fn()};sh()});
  root.querySelectorAll('select,input[type=checkbox]').forEach(e=>e.onchange=fn);
};
const fmtN=n=>n>=1e9?(n/1e9).toFixed(2)+'B':n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(1)+'K':String(Math.round(n));
const gi=b=>(b/GIB).toFixed(b/GIB<10?2:1)+' GiB';
// colour for a signed value: teal for positive, orange for negative
const heat=(x,M,ox,oy,cell,vmax,c)=>{M.forEach((row,i)=>row.forEach((v,j)=>{x.fillStyle=alpha(v>=0?c.acc:c.org,Math.min(1,Math.abs(v)/vmax));x.fillRect(ox+j*cell,oy+i*cell,cell-.5,cell-.5)}));x.strokeStyle=c.axis;x.lineWidth=1;x.strokeRect(ox-.5,oy-.5,row0(M)*cell+.5,M.length*cell+.5)};
const row0=M=>M[0].length;

// Transformer shapes for the memory and parameter-count labs (hidden d, MLP width f, layers L, key/value width kv, vocabulary V)
const MODELS=[
  {n:'1B class',d:2048,f:8192,L:16,kv:512,V:128256,tie:1},
  {n:'3B class',d:3072,f:8192,L:28,kv:1024,V:128256,tie:1},
  {n:'7B class',d:4096,f:11008,L:32,kv:4096,V:32000},
  {n:'13B class',d:5120,f:13824,L:40,kv:5120,V:32000},
  {n:'34B class',d:8192,f:22016,L:48,kv:1024,V:32000},
  {n:'70B class',d:8192,f:28672,L:80,kv:1024,V:32000}];
const nparams=m=>m.L*(2*m.d*m.d+2*m.d*m.kv+3*m.d*m.f)+(m.tie?1:2)*m.V*m.d+(2*m.L+1)*m.d;
const loraCount=(m,r,all)=>m.L*r*((2*m.d)+(m.kv+m.d)*2+(2*m.d)+(all?3*(m.f+m.d):0));
const modelOpts=MODELS.map(m=>`${m.n} (${fmtN(nparams(m))})`);

/* ---------------- labs ---------------- */
const L={

/* ===== SFT: which tokens carry loss ===== */
sftmask:{html:`<div class="lab"><h3>Lab · Which tokens does supervised fine-tuning learn from?</h3><p class="hint">A chat is flattened into one token stream. Each token shows <i>−ln p</i>, the loss the model pays for it (the probabilities are illustrative). <b class="c-acc">Teal chips</b> carry loss: the model is trained to produce them. Grey chips are context only. Click any chip to flip it, or tick the box to train on the whole stream and see how much of the loss then comes from text the model will never be asked to write.</p>
<div class="ctl">${sel('ex','conversation',['one question, one answer','system prompt + two turns','structured JSON answer'],0)}${chk('all','also train on the prompt',false)}<button class="ghost" id="rs">Reset mask</button></div>
<div class="tk" style="display:flex;flex-wrap:wrap;gap:7px;margin-top:14px"></div><div class="read"></div></div>`,
init(root,reg){
  const D=[
   [['<|user|>','u',.001],['What','u',.02],['is','u',.10],['2','u',.05],['+','u',.08],['3','u',.12],['?','u',.03],['<|end|>','u',.40],['<|assistant|>','h',.90],['It','a',.20],['is','a',.15],['5','a',.30],['.','a',.60],['<|end|>','a',.85]],
   [['<|system|>','u',.002],['Answer','u',.01],['in','u',.12],['one','u',.20],['word','u',.15],['.','u',.30],['<|end|>','u',.50],['<|user|>','u',.05],['Capital','u',.02],['of','u',.30],['France','u',.04],['?','u',.25],['<|end|>','u',.50],['<|assistant|>','h',.80],['Paris','a',.35],['<|end|>','a',.90],['<|user|>','u',.30],['And','u',.03],['Japan','u',.06],['?','u',.25],['<|end|>','u',.55],['<|assistant|>','h',.90],['Tokyo','a',.40],['<|end|>','a',.92]],
   [['<|user|>','u',.002],['Name','u',.02],['from','u',.10],[':','u',.20],['Asha','u',.01],['is','u',.15],['31','u',.02],['.','u',.30],['<|end|>','u',.45],['<|assistant|>','h',.85],['{','a',.30],['"name"','a',.55],[':','a',.90],['"Asha"','a',.60],['}','a',.85],['<|end|>','a',.90]]];
  let mask=[];const box=root.querySelector('.tk');
  const reset=()=>{const d=D[sv(root,'ex')];mask=d.map(t=>t[1]==='a')};
  function draw(){const d=D[sv(root,'ex')],all=on(root,'all');
    const eff=d.map((t,i)=>all||mask[i]);
    box.innerHTML=d.map((t,i)=>`<span data-i="${i}" style="cursor:pointer;display:inline-flex;flex-direction:column;align-items:center;gap:2px;padding:6px 9px;border-radius:10px;border:1px solid ${eff[i]?'var(--acc)':'var(--line)'};background:${eff[i]?'var(--acc-soft)':'var(--surface2)'};color:${eff[i]?'var(--txt)':'var(--mut)'};font:13px ui-monospace,Menlo,monospace">${t[0].replace(/</g,'&lt;')}<small style="font-size:10.5px;color:var(--mut)">${(-Math.log(t[2])).toFixed(2)}</small></span>`).join('');
    const nll=d.map(t=>-Math.log(t[2])),n=eff.filter(Boolean).length,sum=nll.reduce((s,v,i)=>s+(eff[i]?v:0),0);
    const promptLoss=nll.reduce((s,v,i)=>s+(eff[i]&&d[i][1]!=='a'?v:0),0);
    read(root,`<span>tokens in stream ${d.length}</span><span class="c-acc">tokens with loss ${n}</span><span>mean loss over those ${n?(sum/n).toFixed(3):'–'}</span><span class="c-org">${sum?Math.round(100*promptLoss/sum):0}% of the loss comes from prompt text</span>`)}
  box.onclick=e=>{const s=e.target.closest('span[data-i]');if(!s||on(root,'all'))return;mask[+s.dataset.i]=!mask[+s.dataset.i];draw()};
  root.querySelector('#ex').onchange=()=>{reset();draw()};root.querySelector('#all').onchange=draw;
  root.querySelector('#rs').onclick=()=>{reset();draw()};
  reset();draw()}},

/* ===== RLHF: reward model from pairwise preferences ===== */
prefs:{html:`<div class="lab"><h3>Lab · Learning a reward model from "A is better than B" votes</h3><p class="hint">Every response is a point: <b>quality</b> (left → right) and <b>length</b> (bottom → top). Labellers vote on random pairs and, with some probability, also favour the longer answer. The reward model is a straight-line scorer <i>r = w<sub>q</sub>·quality + w<sub>ℓ</sub>·length</i> trained with the Bradley–Terry loss. The shading shows what it rewards (<b class="c-grn">green</b> high, <b class="c-red">red</b> low). Dots are the answers it picks when choosing the best of 16 candidates, <span class="c-org">orange</span> is their average. Raise the length bias: the model learns to like length, and best-of-16 drifts upward.</p><canvas></canvas>
<div class="ctl">${slider('n','votes collected',10,2000,10,600)}${slider('b','labellers\' length bias',0,4,.1,0)}<button class="ghost" id="rs">New labellers</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,400);let seed=1;
  function draw(){const c=col(),n=Math.round(val(root,'n')),b=val(root,'b'),r=rng(seed*7919+13);
    const D=[];for(let i=0;i<n;i++){const A=[r(),r()],B=[r(),r()],aw=r()<sig(4*(A[0]-B[0])+b*(A[1]-B[1]));const ch=aw?A:B,rj=aw?B:A;D.push([ch[0]-rj[0],ch[1]-rj[1]])}
    let w=[0,0];for(let k=0;k<400;k++){let g0=0,g1=0;for(const d of D){const m=sig(-(d[0]*w[0]+d[1]*w[1]));g0-=m*d[0];g1-=m*d[1]}w=[w[0]-2*g0/n,w[1]-2*g1/n]}
    const acc=D.filter(d=>d[0]*w[0]+d[1]*w[1]>0).length/n;
    const picks=[];for(let t=0;t<300;t++){let best=null,bv=-1e9;for(let j=0;j<16;j++){const p=[r(),r()],v=w[0]*p[0]+w[1]*p[1];if(v>bv){bv=v;best=p}}picks.push(best)}
    const mq=picks.reduce((s,p)=>s+p[0],0)/300,ml=picks.reduce((s,p)=>s+p[1],0)/300;
    x.clearRect(0,0,x.W,x.H);const S=330,ox=40,oy=30,cells=22,cs=S/cells;
    const rmax=Math.max(Math.abs(w[0])+Math.abs(w[1]),1e-6);
    for(let i=0;i<cells;i++)for(let j=0;j<cells;j++){const q=(i+.5)/cells,l=1-(j+.5)/cells,v=(w[0]*q+w[1]*l-(w[0]+w[1])/2)/rmax*2;x.fillStyle=alpha(v>=0?c.grn:c.red,Math.min(.55,Math.abs(v)*.6));x.fillRect(ox+i*cs,oy+j*cs,cs+.5,cs+.5)}
    x.strokeStyle=c.axis;x.lineWidth=1;x.strokeRect(ox,oy,S,S);
    picks.slice(0,70).forEach(p=>dot(x,ox+p[0]*S,oy+(1-p[1])*S,2.6,alpha(c.txt,.45)));
    dot(x,ox+.5*S,oy+.5*S,6,'transparent');x.beginPath();x.arc(ox+.5*S,oy+.5*S,7,0,7);x.strokeStyle=c.mut;x.lineWidth=2;x.stroke();
    dot(x,ox+mq*S,oy+(1-ml)*S,8,c.org);
    tc(x,'quality →',ox+S/2,oy+S+24,c.mut,'13px sans-serif');x.save();x.translate(14,oy+S/2);x.rotate(-Math.PI/2);tc(x,'length →',0,0,c.mut,'13px sans-serif');x.restore();
    tc(x,'grey ring = average random answer',ox+S/2,16,c.mut,'12px sans-serif');
    // weights panel
    const px=450,pw=240,mid=px+pw/2,sc=pw/2/6;
    tc(x,'learned weights',mid,46,c.txt,'bold 14px sans-serif');
    [['quality',w[0],4,c.acc],['length',w[1],b,c.pur]].forEach(([nm,v,tv,cl],i)=>{const y=90+i*86;line(x,mid,y-26,mid,y+26,c.axis,1);
      x.fillStyle=cl;x.fillRect(Math.min(mid,mid+v*sc),y-12,Math.abs(v*sc),24);
      line(x,mid+tv*sc,y-20,mid+tv*sc,y+20,c.txt,2,[4,3]);
      txt(x,nm,px-10,y-30,c.mut,'13px sans-serif');tc(x,v.toFixed(2),mid+v*sc+(v>=0?24:-24),y+5,c.txt,'bold 13px ui-monospace,monospace');});
    tc(x,'dashed = what labellers truly weigh',mid,262,c.mut,'12px sans-serif');
    txt(x,`votes explained: ${(acc*100).toFixed(1)}%`,px-10,300,c.txt,'13px ui-monospace,monospace');
    txt(x,`best-of-16 quality: ${mq.toFixed(2)}`,px-10,326,c.org,'13px ui-monospace,monospace');
    txt(x,`best-of-16 length:  ${ml.toFixed(2)}`,px-10,350,c.org,'13px ui-monospace,monospace');
    txt(x,'(a random answer scores 0.50 on both)',px-10,374,c.mut,'12px sans-serif');
    read(root,`<span>${n} votes</span><span class="c-acc">w<sub>quality</sub> = ${w[0].toFixed(2)}</span><span class="c-pur">w<sub>length</sub> = ${w[1].toFixed(2)}</span><span>${(acc*100).toFixed(1)}% of votes explained</span>`)}
  wire(root,draw,{n:v=>String(Math.round(v))});root.querySelector('#rs').onclick=()=>{seed++;draw()};reg(draw);draw()}},

/* ===== RLHF: the KL leash and over-optimisation ===== */
klleash:{html:`<div class="lab"><h3>Lab · The KL leash: how far may the model chase the reward?</h3><p class="hint">Five possible answers. Grey bars: the model before RLHF (π<sub>ref</sub>). Teal bars: the best model for "maximise the reward model's score minus β × KL", which has the closed form π* ∝ π<sub>ref</sub>·e<sup>r/β</sup>. A large β is a tight leash: the model stays close to where it started. Slide β down to loosen the leash and probability flows to whatever the reward model scores highest. Answer E is a quirk the reward model wrongly adores; it is truly terrible. The right-hand plot tracks the score the reward model sees (<span class="c-org">orange</span>) against the score a human would give (<span class="c-grn">green</span>).</p><canvas></canvas>
<div class="ctl">${slider('lb','log₁₀ β  (left: loose leash, right: tight)',-1.5,2,.05,0)}${chk('perf','reward model is perfect (proxy = truth)',false)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,400);
  const nm=['A plain','B helpful','C polished','D flattering','E exploit'],pr=[.40,.30,.20,.09,.01],rp=[0,1,1.6,2.4,5],rt0=[0,1,1.5,.8,-3];
  const star=(b)=>{const w=pr.map((p,i)=>p*Math.exp(rp[i]/b)),s=w.reduce((a,v)=>a+v,0);return w.map(v=>v/s)};
  function draw(){const c=col(),lb=val(root,'lb'),b=Math.pow(10,lb),pf=on(root,'perf'),rt=pf?rp:rt0,pi=star(b);
    x.clearRect(0,0,x.W,x.H);
    const ex=(p,r)=>p.reduce((s,v,i)=>s+v*r[i],0),kl=pi.reduce((s,v,i)=>s+(v>1e-12?v*Math.log(v/pr[i]):0),0);
    // bars
    const bx=36,bw=300,by=330,bh=250/Math.max(...pi,...pr);tc(x,'probability of each answer',bx+bw/2,24,c.txt,'bold 13px sans-serif');
    line(x,bx,by,bx+bw+10,by,c.axis);
    nm.forEach((n,i)=>{const X=bx+i*62;x.fillStyle=alpha(c.mut,.45);x.fillRect(X,by-pr[i]*bh,22,pr[i]*bh);x.fillStyle=c.acc;x.fillRect(X+24,by-pi[i]*bh,22,pi[i]*bh);
      tc(x,(pi[i]*100).toFixed(0)+'%',X+35,by-pi[i]*bh-6,c.acc,'bold 12px ui-monospace,monospace');
      tc(x,n.split(' ')[0],X+23,by+18,c.txt,'bold 13px sans-serif');tc(x,'RM '+rp[i],X+23,by+34,c.org,'11px ui-monospace,monospace');tc(x,'true '+rt[i],X+23,by+49,c.grn,'11px ui-monospace,monospace')});
    tc(x,'RM = reward-model score,  true = what a human would give',bx+bw/2,by+72,c.mut,'11px sans-serif');
    // curves
    const cx=400,cw=290,cy=60,ch=250,y0=-3.2,y1=5.4,Y=v=>cy+ch*(1-(v-y0)/(y1-y0)),Xb=l=>cx+cw*(l+1.5)/3.5;
    tc(x,'expected score as the leash loosens',cx+cw/2,24,c.txt,'bold 13px sans-serif');
    x.strokeStyle=c.axis;x.strokeRect(cx,cy,cw,ch);line(x,cx,Y(0),cx+cw,Y(0),c.grid);
    [['proxy',rp,c.org],['true',rt,c.grn]].forEach(([k,r,cl])=>{x.beginPath();for(let i=0;i<=70;i++){const l=-1.5+3.5*i/70,v=ex(star(Math.pow(10,l)),r);i?x.lineTo(Xb(l),Y(v)):x.moveTo(Xb(l),Y(v))}x.strokeStyle=cl;x.lineWidth=2.5;x.stroke()});
    line(x,Xb(lb),cy,Xb(lb),cy+ch,c.txt,1.5,[4,3]);dot(x,Xb(lb),Y(ex(pi,rp)),5.5,c.org);dot(x,Xb(lb),Y(ex(pi,rt)),5.5,c.grn);
    tc(x,'← looser leash          tighter →',cx+cw/2,cy+ch+22,c.mut,'12px sans-serif');tc(x,'log β',cx+cw/2,cy+ch+40,c.mut,'12px sans-serif');
    tr(x,'reward model says',cx+cw-8,Y(ex(star(Math.pow(10,2)),rp))-10,c.org,'12px sans-serif');tr(x,'humans say',cx+cw-8,Y(ex(star(Math.pow(10,2)),rt))+20,c.grn,'12px sans-serif');
    read(root,`<span>β = ${b<1?b.toFixed(2):b.toFixed(1)}</span><span class="c-org">reward-model score ${ex(pi,rp).toFixed(2)}</span><span class="c-grn">true score ${ex(pi,rt).toFixed(2)}</span><span class="c-acc">KL from start ${kl.toFixed(2)} nats</span><span class="c-red">mass on E ${(pi[4]*100).toFixed(1)}%</span>`)}
  wire(root,draw,{lb:v=>'β='+(Math.pow(10,v)<1?Math.pow(10,v).toFixed(2):Math.pow(10,v).toFixed(1))});reg(draw);draw()}},

/* ===== DPO ===== */
dpo:{html:`<div class="lab"><h3>Lab · The DPO loss, and where it takes a model</h3><p class="hint"><b>Left.</b> For one preference pair the implicit reward margin is <i>m = β[(Δ<sub>chosen</sub>) − (Δ<sub>rejected</sub>)]</i>, where Δ is how much more likely the policy has made a response than the frozen reference did (a log-ratio). The loss is <i>−ln σ(m)</i> (<span class="c-acc">teal</span>); its learning signal σ(−m) (<span class="c-org">orange</span>) is large when the model still ranks the pair wrongly and fades once it is right. <b>Right.</b> Four answers with hidden rewards 0, 1, 2, 3 and a uniform reference. Press train: the policy (<span class="c-acc">teal</span>) is fitted to preference pairs only, and lands on the RLHF optimum (<span class="c-org">orange outline</span>). β is the same leash as before.</p><canvas></canvas>
<div class="ctl">${slider('dw','Δ chosen (log-ratio)',-6,6,.1,.5)}${slider('dl','Δ rejected (log-ratio)',-6,6,.1,-.5)}${slider('be','β',.1,3,.05,1)}</div>
<div class="ctl"><button id="tr">▶ Train on preference pairs</button><button class="ghost" id="rs">Reset policy</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,380);const r=[0,1,2,3];let th=[0,0,0,0],tm=null,steps=0;
  const lp=t=>{const m=Math.max(...t),l=Math.log(t.reduce((s,v)=>s+Math.exp(v-m),0))+m;return t.map(v=>v-l)};
  function step(be){const l=lp(th),g=[0,0,0,0];for(let i=0;i<4;i++)for(let j=0;j<4;j++){if(i===j)continue;const m=be*(l[i]-l[j]);const wgt=sig(r[i]-r[j])*sig(-m)*be/12;g[i]+=wgt;g[j]-=wgt}th=th.map((v,k)=>v+1.0*g[k]*4)}
  function draw(){const c=col(),dw=val(root,'dw'),dl=val(root,'dl'),be=val(root,'be');x.clearRect(0,0,x.W,x.H);
    const m=be*(dw-dl),loss=Math.log(1+Math.exp(-m)),wt=sig(-m);
    const lx=40,lw=300,ly=40,lh=230,X=v=>lx+lw*(v+5)/10,Y=v=>ly+lh*(1-v/4);
    tc(x,'loss and learning signal vs margin m',lx+lw/2,20,c.txt,'bold 13px sans-serif');
    x.strokeStyle=c.axis;x.strokeRect(lx,ly,lw,lh);line(x,X(0),ly,X(0),ly+lh,c.grid);
    [[v=>Math.log(1+Math.exp(-v)),c.acc],[v=>sig(-v),c.org]].forEach(([f,cl])=>{x.beginPath();for(let i=0;i<=100;i++){const v=-5+i/10,Yv=Y(Math.min(4,f(v)));i?x.lineTo(X(v),Yv):x.moveTo(X(v),Yv)}x.strokeStyle=cl;x.lineWidth=2.5;x.stroke()});
    const mm=clamp(m,-5,5);dot(x,X(mm),Y(Math.min(4,loss)),6,c.acc);dot(x,X(mm),Y(wt),6,c.org);
    tc(x,'margin m  (negative: pair ranked wrongly)',lx+lw/2,ly+lh+32,c.mut,'12px sans-serif');
    ['-4','-2','0','2','4'].forEach(t=>tc(x,t,X(+t),ly+lh+14,c.mut,'11px sans-serif'));
    tr(x,'loss −ln σ(m)',lx+lw-8,ly+18,c.acc,'12px sans-serif');tr(x,'signal σ(−m)',lx+lw-8,ly+36,c.org,'12px sans-serif');
    // training panel
    const star=softmax(r,be),pol=softmax(lp(th)),bx=410,bw=280,by=300,bh=200;
    tc(x,'policy after DPO training (steps '+steps+')',bx+bw/2,20,c.txt,'bold 13px sans-serif');line(x,bx,by,bx+bw,by,c.axis);
    r.forEach((rv,i)=>{const X0=bx+10+i*68;x.fillStyle=c.acc;x.fillRect(X0,by-pol[i]*bh,34,pol[i]*bh);x.strokeStyle=c.org;x.lineWidth=2.5;x.strokeRect(X0-3,by-star[i]*bh,40,star[i]*bh);
      tc(x,(pol[i]*100).toFixed(0)+'%',X0+17,by-Math.max(pol[i],star[i])*bh-9,c.txt,'bold 12px ui-monospace,monospace');tc(x,'reward '+rv,X0+17,by+18,c.mut,'12px sans-serif')});
    read(root,`<span>m = ${m.toFixed(3)}</span><span class="c-acc">loss ${loss.toFixed(3)}</span><span class="c-org">signal σ(−m) = ${wt.toFixed(3)}</span><span>${m>0?'pair already ranked correctly':'pair ranked wrongly: strong push'}</span>`)}
  wire(root,draw);
  root.querySelector('#tr').onclick=()=>{clearInterval(tm);let k=0;tm=setInterval(()=>{const be=val(root,'be');for(let i=0;i<30;i++){step(be);steps++}draw();if(++k>=40)clearInterval(tm)},30)};
  root.querySelector('#rs').onclick=()=>{clearInterval(tm);th=[0,0,0,0];steps=0;draw()};
  reg(draw);draw()}},

/* ===== GRPO / RLVR ===== */
grpo:{html:`<div class="lab"><h3>Lab · Group-relative advantages and why a hard-but-not-impossible problem teaches the most</h3><p class="hint"><b>Top.</b> The model answers the <i>same</i> question G times. A checker gives 1 (right) or 0 (wrong). The <b>advantage</b> of each answer is its reward minus the group average, divided by the group's standard deviation: right answers in a mostly-wrong group are pushed up hard (<b class="c-grn">green</b>), wrong ones pushed down (<b class="c-red">red</b>). <b>Bottom left.</b> Chance that a group contains any signal at all (not all right, not all wrong). <b>Bottom right.</b> A real toy training run: one question with six candidate answers, one correct.</p><canvas></canvas>
<div class="ctl">${slider('p','current P(correct)',0.02,0.98,.01,.25)}${slider('g','group size G',2,32,1,8)}<button class="ghost" id="rs">Sample a new group</button><button id="tr">▶ Train 60 steps</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,470);let seed=5,curve=[0.039],th0=[.5,.3,-1.3,.2,0,.4],th=th0.slice(),tm=null,rd=rng(5);
  function draw(){const c=col(),p=val(root,'p'),G=Math.round(val(root,'g')),r=rng(seed*104729);
    const rw=[];for(let i=0;i<G;i++)rw.push(r()<p?1:0);const mean=rw.reduce((s,v)=>s+v,0)/G,sd=Math.sqrt(rw.reduce((s,v)=>s+(v-mean)**2,0)/G),adv=rw.map(v=>(v-mean)/(sd+1e-8));
    x.clearRect(0,0,x.W,x.H);tc(x,`one group of ${G} answers to the same question`,360,18,c.txt,'bold 13px sans-serif');
    const w=Math.min(34,640/G),X0=(720-G*w)/2;line(x,X0-6,130,X0+G*w+6,130,c.axis);
    rw.forEach((v,i)=>{const X=X0+i*w;x.fillStyle=v?c.grn:alpha(c.mut,.5);x.fillRect(X+2,34,w-4,26);tc(x,v?'✓':'✗',X+w/2,52,v?'#fff':c.txt,'bold 13px sans-serif');
      const h=clamp(adv[i],-3,3)*17;x.fillStyle=adv[i]>=0?c.grn:c.red;x.fillRect(X+4,130-Math.max(h,0),w-8,Math.abs(h));if(G<=16)tc(x,adv[i].toFixed(1),X+w/2,adv[i]>=0?130-h-5:130-h+14,c.txt,'11px ui-monospace,monospace')});
    txt(x,'reward',4,52,c.mut,'11px sans-serif');txt(x,'advantage',4,104,c.mut,'11px sans-serif');
    tc(x,sd<1e-9?'all answers got the same reward → every advantage is 0 → no learning signal':`mean ${mean.toFixed(2)}, std ${sd.toFixed(2)}`,360,192,sd<1e-9?c.red:c.mut,'12px ui-monospace,monospace');
    // bottom-left: signal probability
    const lx=50,ly=215,lw=270,lh=190,X=v=>lx+lw*v,Y=v=>ly+lh*(1-v);
    tc(x,'P(group has a signal) vs P(correct)',lx+lw/2,208,c.txt,'bold 12px sans-serif');x.strokeStyle=c.axis;x.strokeRect(lx,ly,lw,lh);
    [2,4,8,16,32].forEach(g=>{x.beginPath();for(let i=0;i<=100;i++){const q=i/100,v=1-Math.pow(q,g)-Math.pow(1-q,g);i?x.lineTo(X(q),Y(v)):x.moveTo(X(q),Y(v))}x.strokeStyle=g===G?c.acc:alpha(c.mut,.5);x.lineWidth=g===G?3:1.2;x.stroke()});tc(x,'curves, bottom to top: G = 2, 4, 8, 16, 32',lx+lw/2,ly+lh-8,c.mut,'10px sans-serif');
    const cur=1-Math.pow(p,G)-Math.pow(1-p,G);dot(x,X(p),Y(cur),6,c.org);
    tc(x,'P(correct) →',lx+lw/2,ly+lh+26,c.mut,'12px sans-serif');tc(x,'0',lx,ly+lh+12,c.mut,'11px sans-serif');tc(x,'1',lx+lw,ly+lh+12,c.mut,'11px sans-serif');
    // bottom-right: training curve
    const rx=400,rw2=290;tc(x,'toy run: P(correct) over training',rx+rw2/2,208,c.txt,'bold 12px sans-serif');x.strokeStyle=c.axis;x.strokeRect(rx,ly,rw2,lh);
    x.beginPath();curve.forEach((v,i)=>{const a=rx+rw2*i/60,b=ly+lh*(1-v);i?x.lineTo(a,b):x.moveTo(a,b)});x.strokeStyle=c.acc;x.lineWidth=2.5;x.stroke();
    tc(x,'training step →',rx+rw2/2,ly+lh+26,c.mut,'12px sans-serif');tc(x,'0',rx,ly+lh+12,c.mut,'11px sans-serif');tc(x,'60',rx+rw2,ly+lh+12,c.mut,'11px sans-serif');
    txt(x,'now '+curve[curve.length-1].toFixed(3),rx+8,ly+16,c.acc,'12px ui-monospace,monospace');
    read(root,`<span>G = ${G}</span><span class="c-acc">P(group has signal) = ${(cur*100).toFixed(1)}%</span><span>${sd<1e-9?'this group teaches nothing':'advantages sum to ≈ 0: '+adv.reduce((s,v)=>s+v,0).toFixed(2)}</span>`)}
  function trainStep(G){const e=th.map(Math.exp),s=e.reduce((a,b)=>a+b),pi=e.map(v=>v/s),sm=[];for(let i=0;i<G;i++){let u=rd(),k=0;while(k<5&&u>pi[k]){u-=pi[k];k++}sm.push(k)}
    const rw=sm.map(k=>k===2?1:0),m=rw.reduce((a,b)=>a+b)/G,sd=Math.sqrt(rw.reduce((a,v)=>a+(v-m)**2,0)/G),g=[0,0,0,0,0,0];
    sm.forEach((k,i)=>{const A=(rw[i]-m)/(sd+1e-8);for(let j=0;j<6;j++)g[j]+=A*((j===k?1:0)-pi[j])});th=th.map((v,j)=>v+.8*g[j]/G)}
  const pc=()=>{const e=th.map(Math.exp);return e[2]/e.reduce((a,b)=>a+b)};
  wire(root,draw,{p:v=>v.toFixed(2),g:v=>String(Math.round(v))});
  root.querySelector('#rs').onclick=()=>{seed++;draw()};
  root.querySelector('#tr').onclick=()=>{clearInterval(tm);th=th0.slice();curve=[pc()];rd=rng(5+seed);let k=0;tm=setInterval(()=>{trainStep(Math.round(val(root,'g')));curve.push(pc());draw();if(++k>=60)clearInterval(tm)},50)};
  curve=[pc()];for(let i=0;i<60;i++){trainStep(8);curve.push(pc())}
  reg(draw);draw()}},

/* ===== test-time compute: majority vote vs verifier ===== */
testtime:{html:`<div class="lab"><h3>Lab · Spending more tokens at inference: majority vote vs a checker</h3><p class="hint">Sample the same question n times. <b class="c-acc">Majority vote</b> ("self-consistency") returns the most common final answer. A <b class="c-org">checker</b> (unit tests, a math verifier) succeeds if <i>any</i> sample is right. Each single sample is correct with probability p. "Crowding" is how much of the wrong probability piles onto one popular wrong answer: when wrong answers scatter, votes cancel out and majority vote shines; when they crowd, voting amplifies the error and only a checker helps. (Ties are counted as correct, a small optimism.)</p><canvas></canvas>
<div class="ctl">${slider('p','P(one sample is right)',.05,.9,.01,.35)}${slider('cr','crowding of wrong answers',0,1,.05,0)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,380),NS=[1,3,5,9,15,25,45,65];
  function sim(p,cr){const pr=[p,(1-p)*cr,...Array(9).fill((1-p)*(1-cr)/9)],cum=[];pr.reduce((s,v,i)=>(cum[i]=s+v),0);const r=rng(2024),T=1200;
    return NS.map(n=>{let ok=0;for(let t=0;t<T;t++){const cnt=Array(11).fill(0);for(let i=0;i<n;i++){const u=r();let k=0;while(k<10&&u>cum[k])k++;cnt[k]++}let b=0;for(let k=1;k<11;k++)if(cnt[k]>cnt[b])b=k;if(b===0)ok++}return ok/T})}
  function draw(){const c=col(),p=val(root,'p'),cr=val(root,'cr');x.clearRect(0,0,x.W,x.H);
    const vote=sim(p,cr),orc=NS.map(n=>1-Math.pow(1-p,n));
    const ox=60,oy=30,w=620,h=280,X=n=>ox+w*Math.log(n)/Math.log(65),Y=v=>oy+h*(1-v);
    x.strokeStyle=c.axis;x.strokeRect(ox,oy,w,h);[0,.25,.5,.75,1].forEach(v=>{line(x,ox,Y(v),ox+w,Y(v),c.grid);tr(x,(v*100)+'%',ox-8,Y(v)+4,c.mut,'11px ui-monospace,monospace')});
    NS.forEach(n=>{tc(x,String(n),X(n),oy+h+16,c.mut,'11px ui-monospace,monospace')});tc(x,'number of samples n (log scale)',ox+w/2,oy+h+38,c.mut,'12px sans-serif');
    [[orc,c.org,'checker finds a right sample'],[vote,c.acc,'majority vote']].forEach(([ys,cl,lb],k)=>{x.beginPath();ys.forEach((v,i)=>i?x.lineTo(X(NS[i]),Y(v)):x.moveTo(X(NS[i]),Y(v)));x.strokeStyle=cl;x.lineWidth=3;x.stroke();ys.forEach((v,i)=>dot(x,X(NS[i]),Y(v),4,cl));txt(x,lb,ox+12,oy+18+k*18,cl,'12px sans-serif')});
    read(root,`<span>n=1: ${(vote[0]*100).toFixed(0)}%</span><span class="c-acc">vote, n=9: ${(vote[3]*100).toFixed(0)}%</span><span class="c-acc">vote, n=65: ${(vote[7]*100).toFixed(0)}%</span><span class="c-org">checker, n=9: ${(orc[3]*100).toFixed(0)}%</span><span class="c-org">checker, n=65: ${(orc[7]*100).toFixed(0)}%</span><span>popular wrong answer has ${((1-p)*cr*100).toFixed(0)}% vs right ${(p*100).toFixed(0)}%</span>`)}
  wire(root,draw,{p:v=>v.toFixed(2),cr:v=>v.toFixed(2)});reg(draw);draw()}},

/* ===== LoRA: low-rank update ===== */
lora:{html:`<div class="lab"><h3>Lab · LoRA: a big weight change written as two thin matrices</h3><p class="hint">The task wants to change a weight matrix by ΔW (left, 20 × 20; <b class="c-acc">teal</b> positive, <b class="c-org">orange</b> negative). LoRA does not store ΔW. It stores a tall thin matrix <b>B</b> and a wide flat matrix <b>A</b> and uses their product BA. Move the rank r: the best possible BA (middle) approaches ΔW and the leftover (right) shrinks. This target has a true rank of 3 plus a little noise, so rank 3 captures nearly everything and extra rank buys little. The bar chart shows the singular values of ΔW, the "importance" of each rank-1 piece.</p><canvas></canvas>
<div class="ctl">${slider('r','rank r',1,12,1,3)}${sel('mdl','real model shape',modelOpts,2)}${sel('tg','adapters on',['attention only (q, k, v, o)','all linear layers'],1)}<button class="ghost" id="nz">New target</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,440),m=20;let seed=5,T=null;
  function svd(M,k){let A=M.map(rw=>rw.slice()),out=[];const r=rng(99);
    for(let t=0;t<k;t++){let v=Array.from({length:m},()=>r()-.5);
      for(let it=0;it<300;it++){const u=A.map(rw=>rw.reduce((s,a,j)=>s+a*v[j],0)),w=Array(m).fill(0);A.forEach((rw,i)=>rw.forEach((a,j)=>w[j]+=a*u[i]));const nn=Math.hypot(...w)||1;v=w.map(a=>a/nn)}
      const u=A.map(rw=>rw.reduce((s,a,j)=>s+a*v[j],0)),s=Math.hypot(...u)||1,uu=u.map(a=>a/s);out.push({s,u:uu,v});A=A.map((rw,i)=>rw.map((a,j)=>a-s*uu[i]*v[j]))}
    return out}
  function build(){const r=rng(seed*31+7),U=Array.from({length:m},()=>[0,1,2].map(()=>gauss(r))),V=[0,1,2].map(()=>Array.from({length:m},()=>gauss(r)));
    const D=Array.from({length:m},(_,i)=>Array.from({length:m},(_,j)=>U[i][0]*V[0][j]+U[i][1]*V[1][j]+U[i][2]*V[2][j]+.35*gauss(r)));T={D,S:svd(D,12)}}
  function draw(){const c=col(),r=Math.round(val(root,'r')),{D,S}=T,cell=6,sz=m*cell;x.clearRect(0,0,x.W,x.H);
    const Bm=Array.from({length:m},(_,i)=>S.slice(0,r).map(s=>s.u[i]*Math.sqrt(s.s))),Am=S.slice(0,r).map(s=>s.v.map(a=>a*Math.sqrt(s.s)));
    const BA=Array.from({length:m},(_,i)=>Array.from({length:m},(_,j)=>Bm[i].reduce((s,b,k)=>s+b*Am[k][j],0))),Rs=D.map((rw,i)=>rw.map((a,j)=>a-BA[i][j]));
    const vmax=.55*Math.max(...D.flat().map(Math.abs)),y0=46;
    const fro=M=>Math.sqrt(M.flat().reduce((s,a)=>s+a*a,0)),err=fro(Rs)/fro(D);
    heat(x,D,14,y0,cell,vmax,c);tc(x,'target ΔW',14+sz/2,28,c.txt,'bold 12px sans-serif');tc(x,'20×20 = 400 numbers',14+sz/2,y0+sz+16,c.mut,'11px sans-serif');
    tc(x,'≈',160,y0+sz/2+6,c.mut,'22px sans-serif');
    heat(x,Bm,182,y0,cell,vmax,c);tc(x,'B',182+r*cell/2,28,c.txt,'bold 12px sans-serif');tc(x,`20×${r}`,182+r*cell/2,y0+sz+16,c.mut,'11px sans-serif');
    tc(x,'×',270,y0+sz/2+6,c.mut,'20px sans-serif');
    heat(x,Am,284,y0,cell,vmax,c);tc(x,'A',284+sz/2,28,c.txt,'bold 12px sans-serif');tc(x,`${r}×20`,284+sz/2,y0+r*cell+16,c.mut,'11px sans-serif');
    tc(x,'=',432,y0+sz/2+6,c.mut,'22px sans-serif');
    heat(x,BA,450,y0,cell,vmax,c);tc(x,'BA (what LoRA applies)',450+sz/2,28,c.txt,'bold 12px sans-serif');tc(x,'rank '+r,450+sz/2,y0+sz+16,c.mut,'11px sans-serif');
    heat(x,Rs,590,y0,cell,vmax,c);tc(x,'leftover ΔW − BA',590+sz/2,28,c.txt,'bold 12px sans-serif');tc(x,`${(err*100).toFixed(0)}% of ΔW remains`,590+sz/2,y0+sz+16,err<.3?c.grn:c.org,'11px sans-serif');
    // singular values
    const by=410,bh=130,mx=S[0].s,bx=40;tc(x,'singular values of ΔW',bx+110,248,c.txt,'bold 12px sans-serif');line(x,bx-4,by,bx+240,by,c.axis);
    S.forEach((s,i)=>{x.fillStyle=i<r?c.acc:alpha(c.mut,.5);x.fillRect(bx+i*20,by-bh*s.s/mx,15,bh*s.s/mx);tc(x,String(i+1),bx+i*20+7,by+14,c.mut,'10px ui-monospace,monospace')});
    // counts
    const md=MODELS[sv(root,'mdl')],all=sv(root,'tg')===1,full=nparams(md),lc=loraCount(md,r,all),qx=360;
    txt(x,`this toy matrix: ${m*m} numbers in full,`,qx,236,c.txt,'13px ui-monospace,monospace');
    txt(x,`${r*2*m} numbers as LoRA rank ${r}`,qx,256,c.acc,'13px ui-monospace,monospace');
    txt(x,`a real ${md.n} model has ${fmtN(full)} parameters.`,qx,300,c.txt,'bold 13px sans-serif');
    txt(x,`LoRA rank ${r} trains ${fmtN(lc)} of them`,qx,322,c.acc,'13px ui-monospace,monospace');
    txt(x,`= ${(100*lc/full).toFixed(2)}% of the model`,qx,342,c.acc,'13px ui-monospace,monospace');
    x.fillStyle=alpha(c.mut,.4);x.fillRect(qx,362,330,14);x.fillStyle=c.acc;x.fillRect(qx,362,Math.max(2,330*lc/full*8),14);
    txt(x,'bar width = share × 8 (so it is visible)',qx,396,c.mut,'11px sans-serif');
    read(root,`<span class="c-acc">rank ${r}: ${r*2*m} of ${m*m} numbers</span><span>${(err*100).toFixed(0)}% of ΔW left unexplained</span><span class="c-acc">${md.n}: ${fmtN(lc)} trainable</span>`)}
  wire(root,draw);root.querySelector('#nz').onclick=()=>{seed++;build();draw()};build();reg(draw);draw()}},

/* ===== memory to fine-tune ===== */
ftmem:{html:`<div class="lab"><h3>Lab · Will it fit? Memory to fine-tune a model three ways</h3><p class="hint">Each bar adds up weights, gradients and optimiser state (the extra running averages Adam keeps for every trained number). <b>Full fine-tuning</b> trains every weight in 16-bit with 32-bit optimiser state: 16 bytes per weight. <b>LoRA</b> freezes the 16-bit base and trains small adapters. <b>QLoRA</b> also stores the frozen base in 4-bit (about 4.1 bits per weight with the shared scale constants). Activations (they grow with batch size and sequence length) come on top. Dashed lines mark common GPU memory sizes.</p><canvas></canvas>
<div class="ctl">${sel('mdl','model',modelOpts,2)}${slider('r','LoRA rank',4,128,4,16)}${sel('tg','adapters on',['attention only','all linear layers'],1)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,330);
  function draw(){const c=col(),md=MODELS[sv(root,'mdl')],P=nparams(md),r=Math.round(val(root,'r')),lp=loraCount(md,r,sv(root,'tg')===1);x.clearRect(0,0,x.W,x.H);
    const rows=[['Full fine-tune',[P*2,P*2,P*12]],['LoRA (16-bit base)',[P*2+lp*2,lp*2,lp*12]],['QLoRA (4-bit base)',[P*4.127/8+lp*2,lp*2,lp*12]]];
    const tot=rows.map(r=>r[1].reduce((a,b)=>a+b,0)),mx=Math.max(...tot,80*GIB)*1.05,ox=150,w=470,X=b=>ox+w*b/mx;
    const cols=[c.acc,c.org,c.pur],nm=['weights','gradients','optimiser'];
    rows.forEach(([lb,v],i)=>{const y=50+i*78;tr(x,lb,ox-12,y+22,c.txt,'bold 13px sans-serif');let a=0;v.forEach((b,k)=>{x.fillStyle=cols[k];x.fillRect(X(a),y,Math.max(0,X(a+b)-X(a)),32);a+=b});txt(x,gi(tot[i]),X(a)+8,y+21,c.txt,'bold 13px ui-monospace,monospace')});
    [[24,'24 GiB'],[48,'48 GiB'],[80,'80 GiB']].forEach(([g,lb])=>{const xx=X(g*GIB);line(x,xx,26,xx,282,c.axis,1.5,[5,4]);tc(x,lb,xx,20,c.mut,'11px ui-monospace,monospace')});
    nm.forEach((n,k)=>{x.fillStyle=cols[k];x.fillRect(150+k*120,300,12,12);txt(x,n,168+k*120,311,c.mut,'12px sans-serif')});
    read(root,`<span>model ${fmtN(P)} params</span><span class="c-acc">LoRA trains ${fmtN(lp)} (${(100*lp/P).toFixed(2)}%)</span><span>full ${gi(tot[0])}</span><span>LoRA ${gi(tot[1])}</span><span>QLoRA ${gi(tot[2])}</span>`)}
  wire(root,draw,{r:v=>String(Math.round(v))});reg(draw);draw()}},

/* ===== quantisation explorer ===== */
quant:{html:`<div class="lab"><h3>Lab · Quantisation: rounding weights onto a ladder of levels</h3><p class="hint">Quantisation stores each weight as a small integer and multiplies by a shared <b>scale</b> when used. <b>Left:</b> the ladder. The grey bars are the weights of a layer (a bell curve, 4,096 numbers); the <span class="c-acc">teal staircase</span> shows what a weight is rounded to using the scale of an ordinary group, the <span class="c-red">red staircase</span> the scale of the group that contains an outlier. Fewer bits means fewer, coarser steps. One outlier stretches the whole ladder, so ordinary weights lose resolution; <b>smaller groups</b> confine the damage (at the cost of storing more scales). <b>Right:</b> error of ordinary weights against bit-width.</p><canvas></canvas>
<div class="ctl">${slider('bt','bits per weight',2,8,1,4)}${slider('ol','outlier size (× typical weight)',0,40,1,0)}${sel('gr','one scale per',['whole tensor','group of 256','group of 64','group of 32'],0)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,400),N=4096,GS=[4096,256,64,32],OUT=[100,1500,2600,3700];
  const r=rng(7),W0=Array.from({length:N},()=>gauss(r));
  function quant(W,bits,g){const qm=2**(bits-1)-1,D=new Array(N),sc=[];for(let s=0;s<N;s+=g){let mx=0;for(let i=s;i<s+g;i++)mx=Math.max(mx,Math.abs(W[i]));const sc1=mx/qm||1;sc.push(sc1);for(let i=s;i<s+g;i++)D[i]=clamp(Math.round(W[i]/sc1),-qm,qm)*sc1}return {D,sc}}
  function draw(){const c=col(),bits=Math.round(val(root,'bt')),ol=val(root,'ol'),gi_=sv(root,'gr'),g=GS[gi_];x.clearRect(0,0,x.W,x.H);
    const W=W0.slice();if(ol>0)OUT.forEach((i,k)=>W[i]=ol*(k%2?-1:1));
    const rms=(b,gg)=>{const q=quant(W,b,gg).D;let s=0,n=0;for(let i=0;i<N;i++)if(!OUT.includes(i)){s+=(W[i]-q[i])**2;n++}return Math.sqrt(s/n)};
    const {D,sc}=quant(W,bits,g),qm=2**(bits-1)-1,sorted=sc.slice().sort((a,b)=>a-b),fine=sorted[Math.floor(sorted.length/2)],coarse=sorted[sorted.length-1];
    // left: staircase
    const lx=44,ly=34,S=300,R0=8,X=v=>lx+S*(v+R0)/(2*R0),Y=v=>ly+S*(1-(v+R0)/(2*R0));
    tc(x,'weight → value after rounding',lx+S/2,20,c.txt,'bold 13px sans-serif');x.strokeStyle=c.axis;x.strokeRect(lx,ly,S,S);line(x,X(-R0),Y(-R0),X(R0),Y(R0),c.grid,1);line(x,X(0),ly,X(0),ly+S,c.grid);line(x,lx,Y(0),lx+S,Y(0),c.grid);
    const bins=40,cnt=Array(bins).fill(0);W.forEach((v,i)=>{if(!OUT.includes(i)){const b=Math.floor((v+R0)/(2*R0)*bins);if(b>=0&&b<bins)cnt[b]++}});const cm=Math.max(...cnt);
    cnt.forEach((n,b)=>{x.fillStyle=alpha(c.mut,.35);const h=n/cm*70;x.fillRect(lx+b*S/bins,ly+S-h,S/bins-1,h)});
    const stair=(s,cl)=>{x.beginPath();let first=true;for(let i=0;i<=400;i++){const v=-R0+2*R0*i/400,q=clamp(Math.round(v/s),-qm,qm)*s,px=X(v),py=Y(clamp(q,-R0,R0));first?x.moveTo(px,py):x.lineTo(px,py);first=false}x.strokeStyle=cl;x.lineWidth=2.4;x.stroke()};
    if(ol>0&&coarse>fine*1.01)stair(coarse,c.red);stair(fine,c.acc);
    tc(x,'ladder step (ordinary group): '+(fine).toFixed(2)+'σ',lx+S/2,ly+S+22,c.acc,'12px ui-monospace,monospace');
    if(ol>0&&coarse>fine*1.01)tc(x,'ladder step (outlier group): '+(coarse).toFixed(2)+'σ',lx+S/2,ly+S+40,c.red,'12px ui-monospace,monospace');
    tc(x,'only '+(2*qm+1)+' distinct levels',lx+S/2,ly+S+58,c.mut,'12px sans-serif');
    // right: error vs bits
    const rx=420,rw=270,ry=34,rh=300,EY=v=>ry+rh*(1-(Math.log10(v)+3)/3.3),EX=b=>rx+rw*(b-2)/6;
    tc(x,'error of ordinary weights (× σ) vs bits',rx+rw/2,20,c.txt,'bold 13px sans-serif');x.strokeStyle=c.axis;x.strokeRect(rx,ry,rw,rh);
    [.001,.01,.1,1].forEach(v=>{line(x,rx,EY(v),rx+rw,EY(v),c.grid);tr(x,String(v),rx-6,EY(v)+4,c.mut,'10px ui-monospace,monospace')});
    [2,3,4,5,6,7,8].forEach(b=>tc(x,String(b),EX(b),ry+rh+14,c.mut,'11px ui-monospace,monospace'));tc(x,'bits per weight',rx+rw/2,ry+rh+32,c.mut,'12px sans-serif');
    [[0,alpha(c.mut,.9),'one scale per tensor'],[gi_,c.acc,'your choice']].forEach(([gx,cl,lb],k)=>{if(k===1&&gi_===0)return;x.beginPath();for(let b=2;b<=8;b++){const e=Math.max(.0011,rms(b,GS[gx]));b===2?x.moveTo(EX(b),EY(e)):x.lineTo(EX(b),EY(e))}x.strokeStyle=cl;x.lineWidth=2.4;x.stroke();txt(x,lb,rx+10,ry+rh-30+k*16,cl,'11px sans-serif')});
    const e=rms(bits,g);dot(x,EX(bits),EY(Math.max(.0011,e)),6,c.org);
    const bpw=bits+(g<N?16/g:0);
    read(root,`<span>${bits}-bit, ${g<N?'group '+g:'one scale'}</span><span class="c-org">error ${e.toFixed(3)} σ (${(e*100).toFixed(1)}% of a typical weight)</span><span class="c-acc">${bpw.toFixed(2)} bits/weight stored</span><span>7B model ≈ ${(6.74e9*bpw/8/GIB).toFixed(1)} GiB</span>`)}
  wire(root,draw,{bt:v=>String(Math.round(v)),ol:v=>v?v+'×':'none'});reg(draw);draw()}},

/* ===== memory calculator for inference ===== */
memcalc:{html:`<div class="lab"><h3>Lab · Memory to serve a model: weights + KV cache</h3><p class="hint">Weights cost <i>parameters × bits ÷ 8</i> bytes. The <b>KV cache</b> (the keys and values each layer remembers for every token so far) costs <i>2 × layers × key/value width × bytes</i> per token, for every token of every request in flight, so long contexts and big batches eat memory that quantising the weights did not touch. Dashed lines mark common GPU sizes.</p><canvas></canvas>
<div class="ctl">${sel('mdl','model',modelOpts,2)}${sel('bt','weight precision',['16-bit','8-bit','6-bit','5-bit','4-bit','3-bit'],0)}${sel('sc','scale overhead',['none (per tensor)','group of 128 (+0.125 bit)','group of 32 (+0.5 bit)'],0)}</div>
<div class="ctl">${slider('cx','context length (tokens, log₂)',9,17,.25,12)}${slider('bs','requests at once (batch)',1,64,1,1)}${sel('kb','KV cache precision',['16-bit','8-bit'],0)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,290),BITS=[16,8,6,5,4,3],OV=[0,.125,.5];
  function draw(){const c=col(),md=MODELS[sv(root,'mdl')],P=nparams(md),b=BITS[sv(root,'bt')]+(BITS[sv(root,'bt')]<16?OV[sv(root,'sc')]:0),ctx=Math.round(2**val(root,'cx')),bs=Math.round(val(root,'bs')),kb=sv(root,'kb')===0?2:1;
    const W=P*b/8,kvTok=2*md.L*md.kv*kb,KV=kvTok*ctx*bs,tot=W+KV;x.clearRect(0,0,x.W,x.H);
    const ox=40,w=640,mx=Math.max(tot,80*GIB)*1.08,X=v=>ox+w*v/mx;
    [[24,'24 GiB'],[48,'48 GiB'],[80,'80 GiB']].forEach(([g,lb])=>{const xx=X(g*GIB);line(x,xx,56,xx,160,c.axis,1.5,[5,4]);tc(x,lb,xx,48,c.mut,'11px ui-monospace,monospace')});
    x.fillStyle=c.acc;x.fillRect(ox,76,X(W)-ox,44);x.fillStyle=c.org;x.fillRect(X(W),76,X(tot)-X(W),44);
    x.fillStyle=c.acc;x.fillRect(ox,134,12,12);txt(x,'weights '+gi(W),ox+18,145,c.txt,'13px ui-monospace,monospace');
    x.fillStyle=c.org;x.fillRect(ox+210,134,12,12);txt(x,'KV cache '+gi(KV),ox+228,145,c.txt,'13px ui-monospace,monospace');
    txt(x,'total '+gi(tot),ox,176,c.txt,'bold 15px ui-monospace,monospace');
    const fit=[24,48,80].find(g=>tot<g*GIB*.95);
    txt(x,fit?`fits on a ${fit} GiB card (before activations and runtime overhead)`:'needs more than one 80 GiB card',ox,200,fit?c.grn:c.red,'13px sans-serif');
    txt(x,`KV cache per token: ${(kvTok/1024).toFixed(0)} KiB   ·   ${bs} request${bs>1?'s':''} × ${ctx.toLocaleString()} tokens`,ox,236,c.mut,'13px ui-monospace,monospace');
    txt(x,`weights: ${fmtN(P)} params × ${b} bits ÷ 8`,ox,258,c.mut,'13px ui-monospace,monospace');
    read(root,`<span class="c-acc">weights ${gi(W)}</span><span class="c-org">KV cache ${gi(KV)}</span><span>${(b).toFixed(2)} bits/weight</span><span>context ${ctx.toLocaleString()}</span>`)}
  wire(root,draw,{cx:v=>Math.round(2**v).toLocaleString(),bs:v=>String(Math.round(v))});reg(draw);draw()}},

/* ===== distillation: dark knowledge ===== */
distill:{html:`<div class="lab"><h3>Lab · Soft labels carry more than the right answer</h3><p class="hint">A teacher has logits for five classes. A hard label says only "cat". The teacher's <b>probabilities</b> also say "lynx is a lot more cat-like than truck". Raising the temperature T flattens the teacher's distribution so that this similarity information becomes visible. Two small students then learn from the same example: one only from the hard label, one from the teacher's softened probabilities. Look at the wrong classes: the soft-label student keeps their ordering, the hard-label student treats all wrong answers as equally wrong.</p><canvas></canvas>
<div class="ctl">${slider('t','temperature T',1,12,.5,4)}<button id="tr">▶ Train both students</button><button class="ghost" id="rs">Reset</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,370),nm=['cat','lynx','dog','car','truck'],z=[9,6.5,5,.5,0];let sh=[0,0,0,0,0],ss=[0,0,0,0,0],n=0,tm=null;
  function step(T){const q=softmax(z,T),ps=softmax(ss,T),ph=softmax(sh,1);for(let i=0;i<5;i++){ss[i]-=.4*T*(ps[i]-q[i]);sh[i]-=.4*(ph[i]-(i===0?1:0))}}
  function draw(){const c=col(),T=val(root,'t');x.clearRect(0,0,x.W,x.H);
    const panels=[['teacher at T',softmax(z,T),c.pur],['student: hard label only',softmax(sh,T),c.org],['student: soft labels',softmax(ss,T),c.acc]];
    panels.forEach(([lb,p,cl],k)=>{const ox=24+k*236,by=290,bh=200;tc(x,lb,ox+100,24,c.txt,'bold 13px sans-serif');line(x,ox,by,ox+210,by,c.axis);
      p.forEach((v,i)=>{x.fillStyle=cl;x.fillRect(ox+4+i*41,by-v*bh,32,v*bh);tc(x,(v*100).toFixed(v<.1?1:0)+'%',ox+20+i*41,by-v*bh-6,c.txt,'11px ui-monospace,monospace');tc(x,nm[i],ox+20+i*41,by+16,c.mut,'11px sans-serif')})});
    tc(x,'all bars are read at the temperature above · training steps: '+n,360,340,c.mut,'12px sans-serif');
    const ph=softmax(sh,1),ps=softmax(ss,1);
    read(root,`<span class="c-pur">teacher at T=1: cat ${(softmax(z,1)[0]*100).toFixed(0)}%, lynx ${(softmax(z,1)[1]*100).toFixed(1)}%, truck ${(softmax(z,1)[4]*100).toFixed(2)}%</span><span class="c-acc">soft student lynx : truck = ${(ps[1]/ps[4]).toFixed(1)} : 1</span><span class="c-org">hard student lynx : truck = ${(ph[1]/ph[4]).toFixed(1)} : 1</span>`)}
  wire(root,draw,{t:v=>v.toFixed(1)});
  root.querySelector('#tr').onclick=()=>{clearInterval(tm);let k=0;tm=setInterval(()=>{for(let i=0;i<20;i++){step(val(root,'t'));n++}draw();if(++k>=40)clearInterval(tm)},25)};
  root.querySelector('#rs').onclick=()=>{clearInterval(tm);sh=[0,0,0,0,0];ss=[0,0,0,0,0];n=0;draw()};
  for(let i=0;i<800;i++){step(4);n++}
  reg(draw);draw()}},

/* ===== model collapse ===== */
collapse:{html:`<div class="lab"><h3>Lab · Training on your own output, generation after generation</h3><p class="hint">The "real" text has 100 possible tokens with a long tail of rare ones (Zipf-like). Generation 0 is a model that matches it exactly. Each new generation is trained only on a finite sample of text written by the previous one, so a rare token that happens not to be sampled is gone for good. Lines are the average of 40 runs. <span class="c-red">Red</span>: pure synthetic data. <span class="c-acc">Teal</span>: a share of fresh real data is mixed back in every generation.</p><canvas></canvas>
<div class="ctl">${slider('n','training samples per generation',50,1500,50,300)}${slider('f','fresh real data share',0,.5,.05,.2)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,360),V=100,GEN=30;
  const real=Array.from({length:V},(_,i)=>1/(i+1)),sz=real.reduce((a,b)=>a+b);real.forEach((v,i)=>real[i]=v/sz);
  const cumOf=p=>{let s=0;return p.map(v=>(s+=v))};
  const pick=(cum,u)=>{let lo=0,hi=V-1;while(lo<hi){const m=(lo+hi)>>1;if(cum[m]>=u)hi=m;else lo=m+1}return lo};
  const ent=p=>-p.reduce((s,v)=>s+(v>0?v*Math.log2(v):0),0);
  function run(N,f,seed){const r=rng(seed),rc=cumOf(real);let model=real.slice();const out=[];const nf=Math.floor(N*f);
    for(let g=0;g<=GEN;g++){out.push([model.filter(v=>v>0).length,ent(model)]);const cum=cumOf(model),cnt=Array(V).fill(0);
      for(let i=0;i<N-nf;i++)cnt[pick(cum,r()*cum[V-1])]++;for(let i=0;i<nf;i++)cnt[pick(rc,r())]++;model=cnt.map(v=>v/N)}return out}
  const avg=(N,f)=>{const A=Array.from({length:GEN+1},()=>[0,0]);for(let s=0;s<40;s++)run(N,f,s*7+3).forEach((v,g)=>{A[g][0]+=v[0]/40;A[g][1]+=v[1]/40});return A};
  function draw(){const c=col(),N=Math.round(val(root,'n')),f=val(root,'f');x.clearRect(0,0,x.W,x.H);
    const A0=avg(N,0),A1=avg(N,f);
    [['tokens still possible (of 100)',0,0,100,40],['diversity: entropy in bits',1,0,5.6,400]].forEach(([ttl,k,lo,hi,ox])=>{const oy=44,w=270,h=230,X=g=>ox+w*g/GEN,Y=v=>oy+h*(1-(v-lo)/(hi-lo));
      tc(x,ttl,ox+w/2,24,c.txt,'bold 13px sans-serif');x.strokeStyle=c.axis;x.strokeRect(ox,oy,w,h);
      [[A0,c.red],[A1,c.acc]].forEach(([A,cl])=>{x.beginPath();A.forEach((v,g)=>g?x.lineTo(X(g),Y(v[k])):x.moveTo(X(g),Y(v[k])));x.strokeStyle=cl;x.lineWidth=2.8;x.stroke()});
      tc(x,'generation →',ox+w/2,oy+h+22,c.mut,'12px sans-serif');tc(x,'0',ox,oy+h+12,c.mut,'11px sans-serif');tc(x,String(GEN),ox+w,oy+h+12,c.mut,'11px sans-serif');
      tr(x,String(hi),ox-6,oy+10,c.mut,'11px ui-monospace,monospace');tr(x,String(lo),ox-6,oy+h,c.mut,'11px ui-monospace,monospace')});
    read(root,`<span class="c-red">pure synthetic: ${A0[GEN][0].toFixed(0)} tokens left, ${A0[GEN][1].toFixed(2)} bits</span><span class="c-acc">${Math.round(f*100)}% fresh: ${A1[GEN][0].toFixed(0)} tokens left, ${A1[GEN][1].toFixed(2)} bits</span><span>start: 100 tokens, ${ent(real).toFixed(2)} bits</span>`)}
  wire(root,draw,{n:v=>String(Math.round(v)),f:v=>Math.round(v*100)+'%'});reg(draw);draw()}},

/* ===== decision helper ===== */
decide:{html:`<div class="lab"><h3>Lab · Prompt, retrieve or fine-tune? Describe your situation</h3><p class="hint">Tick what is true for your project. The bars show how strongly each lever is indicated, and the list on the right is the order in which to try things. The rules are the ones from the text above: facts belong in retrieval, behaviour belongs in prompts first and weights second, and nothing is worth doing without a way to measure it.</p>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;margin-top:6px"><div class="q" style="display:flex;flex-direction:column;gap:7px;font-size:14px"></div><div class="out"></div></div></div>`,
init(root,reg){
  const Q=[
   ['know','The answers depend on facts that are private or change often (documents, tickets, prices)'],
   ['cite','Users need citations, or different users may see different documents'],
   ['fmt','I need one exact output format or style across thousands of requests'],
   ['long','My prompt is already long (many examples and rules) and costs real money'],
   ['vol','Volume is high (roughly more than 10,000 requests a day)'],
   ['small','I must run a small or local model (latency, privacy, cost)'],
   ['skill','A strong model gets it right with a good prompt, but a small one does not'],
   ['chk','Answers can be checked automatically (tests, exact answer, schema)'],
   ['taste','Several answers are acceptable and quality is a matter of taste or safety trade-offs'],
   ['ex','I have 500+ good example input/output pairs'],
   ['eval','I have an evaluation set of 100+ real cases with a scoring method'],
   ['tried','I have already measured a well-written prompt (and retrieval, if facts are involved)']];
  root.querySelector('.q').innerHTML=Q.map(q=>`<label style="display:flex;gap:9px;align-items:flex-start;cursor:pointer;line-height:1.35"><input type="checkbox" id="${q[0]}" style="margin-top:3px;accent-color:var(--acc)"> ${q[1]}</label>`).join('');
  function draw(){const c=col(),k=Object.fromEntries(Q.map(q=>[q[0],on(root,q[0])]));
    const sc={prompt:1,rag:0,sft:0,pref:0,rl:0};
    if(k.know)sc.rag+=4;if(k.cite)sc.rag+=3;
    if(k.fmt){sc.prompt+=1;sc.sft+=2}if(k.long)sc.sft+=3;if(k.vol)sc.sft+=2;if(k.small)sc.sft+=3;if(k.skill)sc.sft+=3;
    if(k.ex)sc.sft+=1;else sc.sft-=2;if(!k.eval){sc.sft-=3;sc.pref-=3;sc.rl-=3}if(!k.tried)sc.sft-=3;
    if(k.taste&&k.eval)sc.pref+=4;if(k.chk&&k.eval&&k.skill)sc.rl+=4;if(k.chk&&!k.skill)sc.rl+=1;
    const names={prompt:['Prompting','prompt'],rag:['Retrieval (RAG)','rag'],sft:['Fine-tune (SFT + LoRA)','sft'],pref:['Preference tuning (DPO)','pref'],rl:['RL with verifiable reward','rl']};
    const cl={prompt:c.acc,rag:c.grn,sft:c.org,pref:c.pur,rl:c.red},mx=8;
    const bars=Object.keys(sc).map(a=>{const v=clamp(sc[a],0,mx);return `<div style="display:flex;align-items:center;gap:10px;margin:7px 0;font-size:13px"><span style="width:170px">${names[a][0]}</span><span style="flex:1;height:14px;border-radius:7px;background:var(--surface2)"><i style="display:block;height:100%;width:${v/mx*100}%;border-radius:7px;background:${cl[a]};min-width:${sc[a]>0?4:0}px"></i></span></div>`}).join('');
    const plan=[];
    if(!k.eval)plan.push('<b>First, build the measurement</b>: 100+ real inputs with expected outputs and a scoring rule. Everything below is guesswork without it.');
    plan.push('<b>Prompt</b>: clear instructions, a few examples, a required output schema. Measure it.');
    if(k.know||k.cite)plan.push('<b>Retrieve</b> the facts at question time and put them in the prompt. Facts in weights go stale, cannot be cited, and cannot be access-controlled per user.');
    if(k.tried){
      if(k.fmt||k.long||k.vol||k.small||k.skill){if(k.ex)plan.push('<b>Fine-tune with LoRA/QLoRA</b> on your examples to move the behaviour into the weights: shorter prompts, a smaller model, steadier format.');else plan.push('<b>Collect examples first</b> (log good outputs, have experts correct drafts, or generate and filter). Fine-tune once you have a few hundred good ones.')}
      if(k.taste&&k.eval)plan.push('<b>Then preference-tune</b> (DPO) on chosen/rejected pairs if SFT leaves a tone or safety gap.');
      if(k.chk&&k.eval&&k.skill)plan.push('<b>Consider RL with a verifiable reward</b>: a checker gives the reward, no labelled answers are needed.');
    }else if(k.fmt||k.long||k.vol||k.small||k.skill)plan.push('<b>Do not fine-tune yet</b>: you have not measured a good prompt, so you do not know what fine-tuning would fix.');
    if(k.know&&!k.fmt&&!k.long&&!k.vol&&!k.small&&!k.skill)plan.push('Your need is <b>knowledge</b>, not behaviour: fine-tuning is the wrong tool for it.');
    if(k.vol&&k.long&&k.ex)plan.push('At this volume a tuned small model can pay back its one-off cost quickly (see the break-even arithmetic).');
    root.querySelector('.out').innerHTML=`<div style="font-weight:700;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut)">How strongly indicated</div>${bars}<div style="font-weight:700;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin-top:14px">Suggested order</div><ol style="padding-left:20px;margin:6px 0;font-size:14px;line-height:1.5">${plan.map(p=>`<li style="margin:5px 0">${p}</li>`).join('')}</ol>`}
  root.querySelectorAll('input').forEach(i=>i.onchange=draw);reg(draw);draw()}},

};

export default {
  id: 'post-training',
  startAt: 0,
  title: 'Post-training and fine-tuning',
  summary: 'How a raw next-token predictor becomes an assistant and a reasoner: supervised fine-tuning, preference learning (RLHF, DPO), RL with verifiable rewards, LoRA/QLoRA, quantization, distillation, and how to choose between prompting, retrieval and fine-tuning.',
  labs: L,
  sections: [
  {id:'map', title:'Where post-training sits: from autocomplete to assistant',
   hook:'A freshly pretrained model is a gifted autocomplete engine, not an assistant. Post-training is the set of later stages that turn it into something you can talk to, rely on for a task, and afford to run.',
   blocks:[
    {h:'A base model continues text; it does not answer', html:R`
      <p><b>Pretraining</b> (topic 4) trains a model on trillions of tokens of raw text with one objective: predict the next token. The result is a <b>base model</b>: a very large set of numbers (its <b>parameters</b>, also called <b>weights</b>) that encodes grammar, facts, code and patterns of reasoning, but has never been taught to <em>help</em> anyone.</p>
      <p>Give a base model the text <code>What is the capital of France?</code> and a typical continuation is more of the same kind of text, because on the web a question is often followed by another question, a list of quiz items, or a forum reply:</p>
      <div class="code"><div class="chead"><span>Typical base-model continuation (illustrative)</span></div><pre>What is the capital of France?
What is the capital of Germany?
What is the capital of Italy?</pre></div>
      <p>A model that answers "Paris." and stops is the product of <b>post-training</b>: every stage after pretraining that shapes <em>behaviour</em> rather than building raw capability. The result is called an <b>instruct</b> or <b>chat</b> model. The stages in this topic are the whole toolbox, in the order they are usually applied.</p>
      <div class="analogy"><b>Analogy</b> A base model is a graduate who has read an entire library but never held a job. Post-training is on-the-job training: first <em>watch and copy</em> worked examples (supervised fine-tuning), then <em>get feedback</em> on which of two attempts is better (preference tuning), then <em>practise against an exam with an answer key</em> (reinforcement learning with verifiable rewards). Finally you may shrink the graduate's notes so they fit in a briefcase (quantization) or have a junior colleague learn from them (distillation).</div>
      <div class="callout"><b>In LLMs:</b> every model you call through an API as a "chat" or "reasoning" model is a base model plus several of these stages. The base model supplies the knowledge; post-training supplies the manners, the format and, increasingly, the reasoning habits.</div>`},
    {h:'The five stages at a glance', html:R`
      <p>Read them as one assembly line. Each stage uses a different <b>learning signal</b>, the thing that tells the model whether it did well.</p>
      <div class="flow">
        <div class="st"><b>1 · Pretraining</b>raw text<br><small>signal: the true next token</small></div><i>→</i>
        <div class="st"><b>2 · SFT</b>(prompt, ideal reply) pairs<br><small>signal: imitate the reply</small></div><i>→</i>
        <div class="st"><b>3 · Preference tuning</b>(prompt, better, worse) triples<br><small>signal: a human or model ranking</small></div><i>→</i>
        <div class="st"><b>4 · RL with verifiable rewards</b>prompts with checkable answers<br><small>signal: a program says right or wrong</small></div>
      </div>
      <div class="flow">
        <div class="st"><b>Side tool · LoRA / QLoRA</b>train a small add-on instead of every weight<br><small>makes stages 2-4 cheap enough to run on one GPU</small></div>
        <div class="st"><b>After training · Quantization</b>store weights with fewer bits<br><small>cheaper to serve</small></div>
        <div class="st"><b>Alongside · Distillation</b>a small model learns from a large one<br><small>cheaper and faster, and a way to make training data</small></div>
      </div>
      <table>
        <tr><th>Stage</th><th>Training data</th><th>Loss or reward</th><th>What mostly changes</th><th>Typical data size*</th></tr>
        <tr><td><b>Pretraining</b></td><td>web, books, code</td><td>next-token cross-entropy</td><td>knowledge, language, skills</td><td>trillions of tokens</td></tr>
        <tr><td><b>SFT</b></td><td>demonstrations</td><td>cross-entropy on the reply tokens</td><td>format, instruction following, style</td><td>thousands to a few million examples</td></tr>
        <tr><td><b>RLHF / DPO</b></td><td>rankings of two or more replies</td><td>a learned reward, or a preference loss</td><td>helpfulness, tone, safety trade-offs</td><td>tens of thousands of comparisons</td></tr>
        <tr><td><b>RLVR</b></td><td>prompts plus a checker</td><td>1 if the checker passes else 0</td><td>multi-step reasoning on checkable tasks</td><td>thousands to hundreds of thousands of prompts</td></tr>
      </table>
      <p class="hint">*Orders of magnitude, not rules: they vary enormously between labs and tasks.</p>`},
    {kind:'example', h:'How small is post-training next to pretraining?', html:R`
      <p>The surprising thing about post-training is how little data it uses. Suppose a pretraining run reads 15 trillion tokens, and an SFT set has 20,000 examples of about 400 tokens each. The InstructGPT paper reports roughly 13,000 prompts for SFT, 33,000 for the reward model and 31,000 for the RL stage.</p>
~~~python
import math

# Rough orders of magnitude (illustrative assumptions, not measurements of any specific model)
pretrain_tokens = 15e12          # 15 trillion tokens of raw text
sft_examples    = 20_000         # a typical hand-built instruction set
tokens_per_ex   = 400            # prompt + answer
sft_tokens      = sft_examples * tokens_per_ex

print(f"SFT tokens        : {sft_tokens:,.0f}")
print(f"pretraining tokens: {pretrain_tokens:,.0f}")
print(f"ratio             : 1 : {pretrain_tokens / sft_tokens:,.0f}")

# Data sizes reported for InstructGPT (Ouyang et al., 2022)
sft, rm, ppo = 13_000, 33_000, 31_000
print("InstructGPT prompts: SFT", sft, "| reward model", rm, "| PPO", ppo)
~~~
~~~out
SFT tokens        : 8,000,000
pretraining tokens: 15,000,000,000,000
ratio             : 1 : 1,875,000
InstructGPT prompts: SFT 13000 | reward model 33000 | PPO 31000
~~~
      <p>The SFT set is under one two-millionth of the pretraining data, yet it changes how the model behaves completely. That only makes sense if SFT is <em>not</em> teaching the model most of what it knows. It is teaching the model <em>which of the things it already knows to use, and in what format</em>.</p>`},
    {h:'Going deeper: post-training changes behaviour far more than knowledge', html:R`
      <p>Three independent pieces of evidence point the same way, and they matter for the final section of this topic (when to fine-tune):</p>
      <ul>
        <li><b>Small models, big behaviour change.</b> In the InstructGPT study, human raters preferred the outputs of a 1.3-billion-parameter model tuned with human feedback to those of the 175-billion-parameter pretrained GPT-3, with 100 times fewer parameters. The big model already "knew" more; the small one was simply far more usable.</li>
        <li><b>A thousand examples can be enough for style.</b> The LIMA study fine-tuned a 65-billion-parameter base model on only 1,000 carefully curated prompt-response pairs, without any reinforcement learning, and reported strong results; its authors argue that almost all knowledge comes from pretraining and that alignment mostly teaches the format of good answers.</li>
        <li><b>New facts are hard to add.</b> A controlled study (Gekhman et al., 2024) found that fine-tuning examples that introduce facts the model did not already know are learned <em>slower</em> than examples consistent with its knowledge, and that once they are learned they increase the tendency to hallucinate. The authors conclude that models mostly acquire factual knowledge in pretraining, while fine-tuning teaches them to use it more efficiently.</li>
      </ul>
      <div class="callout"><b>In LLMs:</b> think of post-training as <em>steering</em>, not <em>stocking</em>. If your problem is "the model does not know my company's return policy", fine-tuning is the wrong lever; retrieval is (section 7). If your problem is "the model knows the policy but answers rudely, in the wrong format, or too slowly", post-training is exactly right.</div>
      <p><b>A word on terms.</b> In reinforcement learning (RL) the model being trained is called the <b>policy</b>: a rule that, for a situation (the prompt so far), gives a probability for each action (the next token). The <b>reference model</b> is a frozen copy of the policy from before RL began; it is used as an anchor so the policy cannot wander too far. You will meet both in section 2.</p>`},
   ],
   terms:[
    ['Base model','A pretrained model that continues text; it has not been taught to follow instructions.'],
    ['Instruct / chat model','A base model after post-training: it answers, follows formats and holds a conversation.'],
    ['Post-training','All training after pretraining: SFT, preference tuning, RL, and related steps.'],
    ['SFT','Supervised fine-tuning: continue training on (prompt, ideal reply) pairs.'],
    ['RLHF','Reinforcement learning from human feedback: optimise against a reward learned from human rankings.'],
    ['RLVR','Reinforcement learning with verifiable rewards: the reward is computed by a program (answer check, unit tests).'],
    ['Policy','The model being trained, viewed as a rule from context to next-token probabilities.'],
    ['Reference model','A frozen copy of the model before RL, used as an anchor.'],
    ['Parameters / weights','The numbers inside the model that training adjusts.']],
   takeaways:[
    'A base model predicts text; an assistant is the result of several post-training stages with different learning signals.',
    'Post-training uses a tiny fraction of pretraining data because it steers existing knowledge instead of adding new knowledge.',
    'Match the problem to the lever: format and behaviour → post-training; missing or changing facts → retrieval; size, cost and speed → quantization and distillation.'],
   links:[['Hugging Face: Illustrating RLHF','https://huggingface.co/blog/rlhf'],['InstructGPT paper (Ouyang et al., 2022)','https://arxiv.org/abs/2203.02155'],['LIMA: Less Is More for Alignment','https://arxiv.org/abs/2305.11206'],['RLHF Book (Nathan Lambert)','https://rlhfbook.com/'],['Does fine-tuning on new knowledge encourage hallucinations?','https://arxiv.org/abs/2405.05904']],
   check:[
    [R`Why does a base model often <em>not</em> answer "What is the capital of France?" with "Paris."?`, R`<p>A base model was trained only to continue text the way text on the web continues. After a question, web text very often contains more questions, answer options or forum replies, so the most probable continuation is not necessarily an answer. Nothing in pretraining rewards <em>being helpful</em>. Post-training (SFT first) supplies examples where the text after a question is a direct answer, which shifts the probabilities.</p>`],
    [R`An SFT set has 20,000 examples of about 400 tokens; pretraining used 15 trillion tokens. How many SFT tokens is that, and what is the ratio?`, R`<p>$20{,}000\times400=8{,}000{,}000$ tokens, so the ratio is $15\times10^{12}/8\times10^{6}=1{,}875{,}000$, i.e. pretraining data is about 1.9 million times larger (the code above printed exactly this). The small ratio is the point: SFT steers a model that already knows the content.</p>`],
    [R`Match each problem to the best stage: (a) the model rambles and ignores the required JSON format; (b) answers are correct but users find the tone grating; (c) a maths model's accuracy has plateaued and every answer can be checked automatically; (d) the model does not fit on your 24 GB GPU.`, R`<p>(a) <b>SFT</b>: show it many examples of the exact format. (b) <b>Preference tuning</b> (RLHF or DPO): tone is a matter of which of two acceptable replies people prefer. (c) <b>RLVR</b>: a checker supplies the reward without human labels. (d) <b>Quantization</b> (and possibly distillation or LoRA-style training, depending on whether you also need to train it).</p>`],
    [R`True or false: "Fine-tuning on our internal documents is the reliable way to make a model know them."`, R`<p><b>False.</b> Facts added by fine-tuning are learned slowly, recalled unreliably, cannot be cited, cannot be updated without retraining, and (Gekhman et al.) can raise the hallucination rate once learned. Retrieval-augmented generation (topic 7) puts the document in the prompt at question time, which is the dependable way to supply private or changing facts.</p>`],
    [R`InstructGPT's 1.3B model was preferred to the 175B GPT-3 by human raters. What does that tell you about what post-training does?`, R`<p>Preference was measured on how well outputs matched what users wanted (following instructions, being truthful and non-toxic), not on raw knowledge. A model 100 times smaller won, so the large model's extra knowledge was less limiting than its failure to behave like an assistant. Post-training improves <em>usability</em> of what is already in the weights.</p>`]]},
  {id:'sft', title:'Supervised fine-tuning and instruction data',
   hook:'Show the model thousands of good question-and-answer pairs and train it to reproduce the answers. That one idea, supervised fine-tuning, is what turns a text continuer into something that follows instructions.',
   blocks:[
    {h:'What SFT is', html:R`
      <p><b>Supervised fine-tuning (SFT)</b> means: take the pretrained model and keep training it with the <em>same</em> next-token loss as pretraining, but on a small, curated dataset of <b>(prompt, ideal response)</b> pairs. "Supervised" only means every example comes with the answer you want. "Fine-tuning" means we start from pretrained weights instead of random numbers, so we move them only a little.</p>
      <div class="analogy"><b>Analogy</b> A new hire shadows an expert and copies how they handle each ticket. They do not learn the product from scratch, they learn what a <em>good response in this job looks like</em>.</div>
      <p>The loss on one example is the average surprise (negative log-probability) of the response tokens $y_1,\dots,y_T$, given the prompt $x$ and the response tokens before each one:</p>
      $$\mathcal{L}_{\text{SFT}}(\theta)\;=\;-\frac{1}{T}\sum_{t=1}^{T}\ln p_\theta\!\left(y_t\mid x,\;y_{&lt;t}\right)$$
      <p>Read it as: for each response token, ask the model how likely it thought the correct token was; if it said 0.9 the cost is $-\ln 0.9=0.11$, if it said 0.05 the cost is $-\ln 0.05=3.0$. Training adjusts the weights $\theta$ so the correct tokens become more probable. Pretraining minimised the same quantity; only the <em>data</em> changed.</p>
      <div class="callout"><b>In LLMs:</b> SFT teaches <b>format and behaviour</b>: answer directly, follow the system prompt, use a particular JSON shape, call tools with the right syntax, stay in a persona. It is the cheapest and most reliable way to change <em>how</em> a model responds, and a poor way to change <em>what it knows</em>.</div>`},
    {h:'Chat templates: how a conversation becomes tokens', html:R`
      <p>Models read one flat token stream, but a chat has roles. A <b>chat template</b> is the fixed recipe that flattens a list of messages (<code>system</code>, <code>user</code>, <code>assistant</code>) into text by inserting <b>special tokens</b>, reserved vocabulary entries that mark who is speaking and where a message ends. Every model family has its own template, and the same one must be used in training and at inference. A mismatch (for example, the wrong end-of-turn marker) quietly degrades quality because the model is seeing a layout it was never trained on.</p>
      <p>The toy template below uses <code>&lt;|user|&gt;</code>, <code>&lt;|assistant|&gt;</code> and <code>&lt;|end|&gt;</code>. Real templates differ in spelling, not in idea. With Hugging Face libraries you never write this by hand:</p>
      ~~~python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("some-org/some-chat-model")     # any chat model id
messages = [
    {"role": "system", "content": "Answer in one word."},
    {"role": "user", "content": "Capital of France?"},
]
# the model's own template turns messages into the exact text it was trained on;
# add_generation_prompt=True appends the assistant header so the model starts its reply
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
~~~
      <p><b>Loss masking.</b> In a training example the prompt (system and user turns) is <em>given</em>; only the assistant's reply is something we want the model to produce. So the loss is computed on the reply tokens only, and prompt tokens get a label of <code>-100</code> (a value the loss function skips). If you train on the prompt too, part of the model's capacity and of the loss goes to <em>predicting what users write</em>, which is not the job. Click chips in the lab to see exactly how much loss that adds.</p>`},
    {lab:'sftmask'},
    {kind:'example', h:'One example, token by token', html:R`
      <p>Take the conversation <code>user: What is 2 + 3 ?</code> / <code>assistant: It is 5 .</code> The code renders it, marks which tokens are trained on, and computes the loss from the probabilities a model happened to assign to each real next token (these probabilities are made up for the example; in real training they come from the model).</p>
~~~python
import numpy as np

# 1. A chat template turns a list of messages into one flat string
def render(messages):
    out = ""
    for m in messages:
        out += f"<|{m['role']}|> {m['content']} <|end|> "
    return out.strip()

chat = [
    {"role": "user",      "content": "What is 2 + 3 ?"},
    {"role": "assistant", "content": "It is 5 ."},
]
text = render(chat)
print(text)

# 2. Tokenise (toy: split on spaces) and build the loss mask.
#    Only the assistant's reply and its <|end|> are trained on; the prompt is context.
tokens = text.split()
mask, in_reply = [], False
for t in tokens:
    if t == "<|assistant|>":
        mask.append(0); in_reply = True      # header is part of the prompt
    elif t == "<|user|>":
        mask.append(0); in_reply = False
    else:
        mask.append(1 if in_reply else 0)
labels = [tok if m else -100 for tok, m in zip(tokens, mask)]   # -100 = ignored by the loss
for tok, m in zip(tokens, mask):
    print(f"{tok:>14}  {'TRAIN' if m else '  -  '}")

# 3. Suppose the model assigned these probabilities to each *actual* next token
p = np.array([0.001, 0.02, 0.10, 0.05, 0.08, 0.12, 0.03, 0.40,   # user turn: <|user|> What is 2 + 3 ? <|end|>
              0.90, 0.20, 0.15, 0.30, 0.60, 0.85])               # assistant turn
nll = -np.log(p)
m = np.array(mask, dtype=bool)
print()
print("tokens:", len(tokens), "| trained on:", int(m.sum()))
print(f"mean loss, all tokens      : {nll.mean():.3f}")
print(f"mean loss, assistant only  : {nll[m].mean():.3f}")
~~~
~~~out
<|user|> What is 2 + 3 ? <|end|> <|assistant|> It is 5 . <|end|>
      <|user|>    -  
          What    -  
            is    -  
             2    -  
             +    -  
             3    -  
             ?    -  
       <|end|>    -  
 <|assistant|>    -  
            It  TRAIN
            is  TRAIN
             5  TRAIN
             .  TRAIN
       <|end|>  TRAIN

tokens: 14 | trained on: 5
mean loss, all tokens      : 2.191
mean loss, assistant only  : 1.077
~~~
      <p>Only 5 of 14 tokens carry loss. Averaged over everything the number looks twice as bad (2.191) because the model is "wrong" about arbitrary user text, but that is noise we do not want to train on. The meaningful number is the assistant-only loss, 1.077: for instance $-\ln 0.20=1.609$ for the token <code>It</code> and only $-\ln 0.85=0.163$ for the closing <code>&lt;|end|&gt;</code>, which is easy to learn because every reply ends there.</p>`},
    {h:'Where instruction data comes from, and why quality beats quantity', html:R`
      <p>An <b>instruction dataset</b> is a list of prompts paired with responses that show the behaviour you want. Sources, from most to least expensive:</p>
      <ul>
        <li><b>Human-written demonstrations.</b> Experts write the ideal reply. Highest quality, slowest (InstructGPT used labelers who wrote demonstrations for prompts from an API and from labeler-written prompts).</li>
        <li><b>Human-edited drafts.</b> A model drafts, an expert corrects it. Several times cheaper, still high quality.</li>
        <li><b>Logs of real usage.</b> Production conversations where the output was accepted or fixed; matches the real prompt distribution.</li>
        <li><b>Synthetic data.</b> A stronger model writes prompts and answers, then you filter them (section 6).</li>
      </ul>
      <p>What matters about the data, in rough order of importance: <b>correctness</b> (a wrong example teaches a wrong habit), <b>consistency</b> (if half your examples answer in a table and half in prose, the model will do either), <b>diversity</b> (many different prompts, not many near-copies of one), and <b>coverage</b> of the real inputs you expect, including awkward ones. Remove duplicates, remove anything from your evaluation set (otherwise your test scores are inflated), and strip personal data.</p>
      <p>The LIMA result (1,000 curated pairs gave a strong assistant) is the best-known statement of "quality over quantity", but it does not say a thousand random examples suffice. A tiny experiment shows the two kinds of bad labels. Here a simple classifier is trained on two overlapping classes. <b>Random</b> noise (30% of labels flipped) is averaged out by more data. <b>Systematic</b> noise (annotators always mislabel one region) is a consistent lie, and more data only makes the model more sure of it.</p>
~~~python
import numpy as np

def make(rng, n):                      # two overlapping blobs: class 0 around (-1,-1), class 1 around (+1,+1)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, 2)) + np.where(y[:, None] == 1, 1.0, -1.0)
    return X, y

def fit(X, y, steps=400, lr=0.5):      # logistic regression by gradient descent
    A = np.c_[X, np.ones(len(X))]
    w = np.zeros(3)
    for _ in range(steps):
        w -= lr * A.T @ (1 / (1 + np.exp(-A @ w)) - y) / len(y)
    return w

def accuracy(w, X, y):
    return (((np.c_[X, np.ones(len(X))] @ w) > 0).astype(int) == y).mean()

def corrupt(rng, X, y, kind):
    y = y.copy()
    if kind == "random":               # 30% of labels flipped at random
        f = rng.random(len(y)) < 0.30
        y[f] = 1 - y[f]
    if kind == "systematic":           # annotators always call class-1 points with x0 < 0.5 "class 0"
        y[(y == 1) & (X[:, 0] < 0.5)] = 0
    return y

rows = []
for n in (50, 2000):
    for kind in ("clean", "random", "systematic"):
        accs = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            X, y = make(rng, n)
            Xt, yt = make(rng, 20000)
            accs.append(accuracy(fit(X, corrupt(rng, X, y, kind)), Xt, yt))
        rows.append((n, kind, np.mean(accs)))
print(f"{'examples':>9} {'labels':>11} {'test accuracy':>14}")
for n, k, a in rows:
    print(f"{n:>9} {k:>11} {a:>14.3f}")
~~~
~~~out
 examples      labels  test accuracy
       50       clean          0.912
       50      random          0.827
       50  systematic          0.815
     2000       clean          0.922
     2000      random          0.919
     2000  systematic          0.818
~~~
      <p>Read the table: with random noise, going from 50 to 2,000 examples lifts accuracy from 0.827 to 0.919, almost back to the clean ceiling of about 0.92. With systematic noise, 40 times more data barely moves it (0.815 → 0.818). <b>Quantity fixes variance; only quality fixes bias.</b></p>`},
    {h:'Going deeper: training recipe, forgetting and what SFT cannot do', html:R`
      <p>A typical SFT run is gentle: a small learning rate (full fine-tuning often around $10^{-5}$, LoRA adapters around $10^{-4}$), one to three passes (<b>epochs</b>) over the data, and <b>packing</b> several short examples into one long sequence to avoid wasting compute on padding. Three failure modes to watch:</p>
      <ul>
        <li><b>Overfitting.</b> Many epochs on a small set make the model memorise examples. Watch loss on a held-out set, not only training loss.</li>
        <li><b>Catastrophic forgetting.</b> Heavy training on a narrow task can erode general abilities. Mix some general data into the training set, use fewer epochs, or use LoRA (which changes fewer numbers).</li>
        <li><b>Teaching it to bluff.</b> If many examples contain facts the model does not actually know, it learns the <em>style</em> of confident answers without the knowledge behind them. Keep demonstrations within what the model can plausibly do, or include examples that say "I don't know".</li>
      </ul>
      <p>Using the TRL library, the whole pipeline for chat data in the usual message format is a few lines. This is an API snippet (not run here); argument names change between versions, so check the current docs:</p>
      ~~~python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

# each row: {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
dataset = load_dataset("json", data_files="train.jsonl", split="train")

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",                             # any small causal LM id
    train_dataset=dataset,
    args=SFTConfig(output_dir="sft-out", assistant_only_loss=True,   # needs a template that marks assistant tokens
                   num_train_epochs=2, learning_rate=2e-4),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
trainer.train()
~~~
      <p>SFT also has a ceiling. It makes the model <em>imitate</em>, so it can be no better than the demonstrations, and it only ever sees the correct next token given a perfect history, never its own mistakes. Learning from <em>comparisons</em> and from <em>outcomes</em> (sections 2 and 3) addresses both limits.</p>`},
   ],
   terms:[
    ['Instruction data','Pairs of a prompt and the response you want.'],
    ['Chat template','The fixed recipe that turns role-tagged messages into one token stream with special tokens.'],
    ['Special token','A reserved vocabulary entry marking structure, such as the start of the assistant turn or end of a message.'],
    ['Loss mask','Marks which tokens contribute to the loss; prompt tokens are usually masked out.'],
    ['Epoch','One full pass over the training set.'],
    ['Packing','Concatenating several short examples into one sequence to avoid padding.'],
    ['Catastrophic forgetting','Losing general abilities after heavy training on a narrow task.'],
    ['Held-out set','Examples kept out of training, used to measure real performance.']],
   takeaways:[
    'SFT is next-token training on (prompt, ideal reply) pairs; the loss is computed on the reply tokens only.',
    'Use the exact chat template the model was trained with; mismatches silently hurt quality.',
    'More data cures random label noise but not consistent bias: correctness, consistency and diversity beat raw volume.',
    'SFT changes behaviour and format well, and adds knowledge poorly.'],
   links:[['LIMA: Less Is More for Alignment','https://arxiv.org/abs/2305.11206'],['TRL: SFTTrainer documentation','https://huggingface.co/docs/trl/sft_trainer'],['Hugging Face: chat templates','https://huggingface.co/docs/transformers/chat_templating'],['Self-Instruct: aligning models with self-generated instructions','https://arxiv.org/abs/2212.10560'],['Hugging Face LLM Course','https://huggingface.co/learn/llm-course']],
   check:[
    [R`A model gives the three reply tokens of an assistant answer probabilities 0.5, 0.25 and 0.1. The prompt tokens had probabilities 0.01 and 0.02. Compute the mean loss with the prompt masked and without masking.`, R`<p>Masked: $-\ln0.5=0.693$, $-\ln0.25=1.386$, $-\ln0.1=2.303$; mean $=4.382/3=1.461$.</p><p>Unmasked: add $-\ln0.01=4.605$ and $-\ln0.02=3.912$; total $=4.382+8.517=12.899$ over 5 tokens $=2.580$. The unmasked average is dominated by the prompt, which the model is not supposed to produce.</p>`],
    [R`Why is the loss computed only on the assistant tokens, even though the prompt is in the sequence?`, R`<p>The prompt is the <em>input</em> at inference time: the user writes it and the model never generates it. Training on it spends capacity and gradient signal on predicting user text (which is varied and unpredictable) and can bias the model toward writing like a user. Masking keeps the objective aligned with the job: given this context, produce a good reply.</p>`],
    [R`You fine-tune with one chat template but serve with another. What goes wrong and why?`, R`<p>The model learned that a particular token layout means "an assistant reply starts here". If you serve with different special tokens or role markers, the context looks unfamiliar, so the model may ignore roles, fail to stop (never emits the expected end token), or answer in a degraded way. The fix is to render prompts with the same template in training and inference (the tokenizer's chat-template function) and to include the generation prompt.</p>`],
    [R`In the table above, why does going from 50 to 2,000 examples help with random label noise but not with systematic noise?`, R`<p>Random flips are unbiased: for any input, wrong labels pull in both directions and average out as examples accumulate, so the fitted boundary approaches the truth (0.827 → 0.919). Systematic mislabelling always pushes the same way in one region, so averaging never cancels it; more data estimates the biased boundary more precisely (0.815 → 0.818). Fixing it requires fixing the labelling process.</p>`],
    [R`Which of these is a good SFT job: (a) teach a model last week's pricing; (b) make it always answer in a strict JSON schema; (c) make it adopt a support-agent tone; (d) give it a company's 5,000 policy pages as knowledge?`, R`<p>(b) and (c) are behaviour and format, exactly what SFT does well. (a) and (d) are facts: they change often or are numerous, are learned poorly by fine-tuning, and are better supplied by retrieval at question time (section 7).</p>`]]},
  {id:'rlhf', title:'RLHF: preferences, reward models, PPO, and the DPO and GRPO shortcuts',
   hook:'Humans find it hard to write the perfect answer but easy to say which of two answers is better. Preference learning turns those cheap judgements into a training signal.',
   blocks:[
    {h:'Why SFT is not the end', html:R`
      <p>SFT copies demonstrations. Two limits follow. First, writing an excellent answer from scratch is slow and demonstrators disagree, while <em>comparing</em> two answers is quick and people agree more often. Second, imitation never lets the model discover that one of <em>its own</em> answers is better than the demonstration. <b>Reinforcement learning from human feedback (RLHF)</b> addresses both. The recipe from the InstructGPT paper has three steps:</p>
      <div class="flow">
        <div class="st"><b>1 · SFT</b>start from an instruction-following model</div><i>→</i>
        <div class="st"><b>2 · Reward model</b>learn a scorer from human rankings of replies</div><i>→</i>
        <div class="st"><b>3 · RL</b>adjust the model to get high scores, on a leash</div>
      </div>
      <p>Key words. A <b>preference pair</b> is a prompt $x$ with a <b>chosen</b> reply $y_w$ (winner) and a <b>rejected</b> reply $y_l$ (loser). A <b>reward model</b> $r_\phi(x,y)$ is a network (usually the language model with a one-number output head) that reads a prompt and reply and outputs a single score. <b>Reinforcement learning</b> trains the <b>policy</b> $\pi_\theta$ (the model that writes replies) to produce replies the reward model scores highly.</p>`},
    {h:'The reward model: the Bradley–Terry loss', html:R`
      <p>We never ask humans for scores like "7.3 out of 10", because people are inconsistent at that. We ask "which is better?". The <b>Bradley–Terry model</b> links scores to such comparisons: the probability that the winner beats the loser is a sigmoid of the <em>score difference</em>,</p>
      $$P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big),\qquad \sigma(z)=\frac{1}{1+e^{-z}}$$
      <p>The sigmoid $\sigma$ squeezes any number into $(0,1)$: a large positive gap means "almost certainly the winner is better", a gap of 0 means a coin flip. Training maximises the probability of the observed human choices, i.e. minimises</p>
      $$\mathcal{L}_{\text{RM}}=-\ln\sigma\big(r(x,y_w)-r(x,y_l)\big).$$
      <div class="analogy"><b>Analogy</b> Chess ratings. Nobody is "worth 1,612 points" in an absolute sense; the numbers only matter through differences, which predict who wins. The reward scale is just as arbitrary: adding 100 to every score changes nothing.</div>
      <p><b>Worked numbers.</b> If the model scores the chosen reply 1.2 and the rejected 0.4, the gap is 0.8, $\sigma(0.8)=0.690$, so loss $=-\ln0.690=0.371$. If it had scored them the wrong way round (gap $-0.8$), $\sigma(-0.8)=0.310$ and loss $=1.171$: the penalty for ranking a pair backwards is large, so gradients push hard to fix it.</p>
      <p>The lab below makes a reward model from scratch: each response has a hidden <em>quality</em> and a <em>length</em>, labellers vote on random pairs, and a two-weight scorer is fitted with exactly this loss.</p>`},
    {lab:'prefs'},
    {h:'A reward model in NumPy, and what it picks up besides quality', html:R`
      <p>The code builds preference pairs where labellers truly weigh quality (weight 4) and, depending on <code>length_bias</code>, also prefer longer answers. It then fits $r(x)=w\cdot x$ by gradient descent on the Bradley–Terry loss and finally uses the model to choose the best of 16 random candidates, which is what RL (and "best-of-n" sampling) ends up doing.</p>
~~~python
import numpy as np
sigmoid = lambda x: 1 / (1 + np.exp(-x))

# A response is described by two features: quality in [0,1] and length in [0,1].
# Human labellers prefer higher quality, but (length_bias > 0) also lean towards longer answers.
def make_pairs(rng, n, length_bias):
    A, B = rng.random((n, 2)), rng.random((n, 2))
    logit = 4.0 * (A[:, 0] - B[:, 0]) + length_bias * (A[:, 1] - B[:, 1])
    a_wins = rng.random(n) < sigmoid(logit)
    chosen = np.where(a_wins[:, None], A, B)
    rejected = np.where(a_wins[:, None], B, A)
    return chosen, rejected

def train_reward_model(chosen, rejected, steps=2000, lr=0.5):
    w = np.zeros(2)                                  # reward r(x) = w . x
    for _ in range(steps):
        margin = (chosen - rejected) @ w             # r(chosen) - r(rejected)
        grad = -((1 - sigmoid(margin))[:, None] * (chosen - rejected)).mean(0)   # d/dw of -log sigmoid(margin)
        w -= lr * grad
    return w

for bias in (0.0, 3.0):
    rng = np.random.default_rng(1)
    chosen, rejected = make_pairs(rng, 2000, bias)
    w = train_reward_model(chosen, rejected)
    acc = (((chosen - rejected) @ w) > 0).mean()
    print(f"length bias {bias}: learned w = [quality {w[0]:.2f}, length {w[1]:.2f}]  pairwise accuracy {acc:.3f}")

    # Best-of-16 selection by this reward model, averaged over 2000 prompts
    cands = rng.random((2000, 16, 2))
    pick = (cands @ w).argmax(1)
    chosen_feat = cands[np.arange(2000), pick]
    print(f"   best-of-16 by the RM: mean quality {chosen_feat[:, 0].mean():.3f}, mean length {chosen_feat[:, 1].mean():.3f}"
          f"   (random pick: quality {cands[:, :, 0].mean():.3f}, length {cands[:, :, 1].mean():.3f})")
~~~
~~~out
length bias 0.0: learned w = [quality 3.92, length 0.05]  pairwise accuracy 0.745
   best-of-16 by the RM: mean quality 0.943, mean length 0.525   (random pick: quality 0.500, length 0.500)
length bias 3.0: learned w = [quality 3.99, length 3.13]  pairwise accuracy 0.783
   best-of-16 by the RM: mean quality 0.869, mean length 0.828   (random pick: quality 0.500, length 0.500)
~~~
      <p>With no bias the reward model learns almost pure quality (weights 3.92 and 0.05) and best-of-16 delivers quality 0.943. With a length bias in the labels it learns a large length weight (3.13), and the best-of-16 answers are much longer (0.828 vs 0.525) and slightly lower quality (0.869). <b>The reward model faithfully learned what the labels contain, including their bias.</b> That is the seed of "reward hacking": a policy optimised against this scorer will produce long answers because that is what the score pays for.</p>
      <div class="callout"><b>In LLMs:</b> real reward models are LLMs fine-tuned on tens or hundreds of thousands of comparisons. They are <em>proxies</em> for what people want and share the quirks of their data (preference for length, confident tone, agreeableness). Everything that follows is about using such a proxy without being fooled by it.</div>`},
    {h:'The RL step: maximise reward, but stay close to the original model', html:R`
      <p>Now we adjust the policy $\pi_\theta$ to produce replies with high reward. If we only maximised reward the model would find the scorer's blind spots (long waffly answers, flattery, strange phrases the scorer loves) and drift into gibberish that scores well. So RLHF adds a <b>leash</b>: a penalty for moving away from the frozen <b>reference model</b> $\pi_{\text{ref}}$ (the SFT model we started from). The measure of "how far" is the <b>KL divergence</b>, which is 0 when two models behave identically and grows as their probabilities differ:</p>
      $$\max_{\pi_\theta}\;\;\mathbb{E}_{x,\;y\sim\pi_\theta}\big[\,r(x,y)\,\big]\;-\;\beta\,\mathrm{KL}\!\big(\pi_\theta\,\Vert\,\pi_{\text{ref}}\big),\qquad \mathrm{KL}(\pi\Vert\pi_{\text{ref}})=\mathbb{E}_{y\sim\pi}\Big[\ln\tfrac{\pi(y)}{\pi_{\text{ref}}(y)}\Big]$$
      <p>$\beta$ sets the leash length: large $\beta$ = short leash (stay near the reference), small $\beta$ = long leash. In practice the penalty is applied per token.</p>
      <p><b>Worked numbers.</b> Suppose the reference prefers answer A with probability 0.4 and B with 0.4, C 0.2, and the tuned model says 0.5, 0.3, 0.2. Then $\mathrm{KL}=0.5\ln\tfrac{0.5}{0.4}+0.3\ln\tfrac{0.3}{0.4}+0.2\ln\tfrac{0.2}{0.2}=0.1116-0.0863+0=0.0253$ nats: a small move. If the tuned model put 0.95 on A, 0.04 on B and 0.01 on C, the KL would be about 0.70, a much bigger move, costing $0.70\,\beta$ reward points.</p>
      <p>Surprisingly, this problem has a <b>closed-form answer</b> when we can compute over a fixed set of replies:</p>
      $$\pi^*(y)=\frac{1}{Z}\,\pi_{\text{ref}}(y)\,e^{\,r(y)/\beta},\qquad Z=\sum_y \pi_{\text{ref}}(y)\,e^{\,r(y)/\beta}.$$
      <p>The best policy re-weights the reference by $e^{r/\beta}$: replies with higher reward become exponentially more likely, tempered by $\beta$. Hold on to this formula: DPO is built on it. Use the lab to see it work, with a trap built in: answer E is a quirk the reward model wrongly adores.</p>`},
    {lab:'klleash'},
    {h:'Reward hacking, verified on five answers', html:R`
      <p>The next script implements the closed form, tabulates the result for several $\beta$, and checks by brute force that no random distribution scores higher on the objective. Rewards: the "proxy" is the reward model's score, "true" is what a human would say.</p>
~~~python
import numpy as np

names   = ["A plain", "B helpful", "C polished", "D long & flattering", "E exploit"]
pi_ref  = np.array([0.40, 0.30, 0.20, 0.09, 0.01])
r_proxy = np.array([0.0, 1.0, 1.6, 2.4, 5.0])     # learned reward model's score
r_true  = np.array([0.0, 1.0, 1.5, 0.8, -3.0])    # what we actually wanted (unknown in practice)

def optimum(beta):                                # pi*(y) = pi_ref(y) exp(r(y)/beta) / Z
    w = pi_ref * np.exp(r_proxy / beta)
    return w / w.sum()

def objective(pi, beta):                          # E[r] - beta * KL(pi || pi_ref)
    return (pi * r_proxy).sum() - beta * (pi * np.log(pi / pi_ref)).sum()

print(f"{'beta':>6} | " + "  ".join(f"{n[:1]:>5}" for n in names) + " |  proxy  true   KL")
for beta in (100, 3, 1, 0.5, 0.3, 0.1):
    pi = optimum(beta)
    kl = (pi * np.log(pi / pi_ref)).sum()
    print(f"{beta:>6} | " + "  ".join(f"{p:5.3f}" for p in pi) + f" | {pi @ r_proxy:6.2f} {pi @ r_true:6.2f} {kl:5.2f}")

# check: no random distribution beats the closed form at beta = 1
rng = np.random.default_rng(0)
best = max(objective(rng.dirichlet(np.ones(5)), 1.0) for _ in range(200000))
print(f"\nobjective at pi*: {objective(optimum(1.0), 1.0):.4f}   best of 200,000 random policies: {best:.4f}")
~~~
~~~out
  beta |     A      B      C      D      E |  proxy  true   KL
   100 | 0.396  0.300  0.201  0.091  0.010 |   0.89   0.64  0.00
     3 | 0.283  0.296  0.241  0.142  0.037 |   1.21   0.66  0.06
     1 | 0.085  0.174  0.212  0.212  0.317 |   2.61  -0.29  1.06
   0.5 | 0.002  0.009  0.021  0.046  0.923 |   4.77  -2.69  4.06
   0.3 | 0.000  0.000  0.000  0.002  0.998 |   4.99  -2.99  4.59
   0.1 | 0.000  0.000  0.000  0.000  1.000 |   5.00  -3.00  4.61

objective at pi*: 1.5438   best of 200,000 random policies: 1.5426
~~~
      <p>Read the rows from top to bottom as the leash loosens. At $\beta=3$ the proxy reward rises from 0.89 to 1.21 and the true reward from 0.64 to 0.66: both improve a little. At $\beta=1$ the proxy climbs to 2.61 while the true reward falls to $-0.29$: the policy has started to chase the flaw (E now has 32% probability). At $\beta=0.1$ the policy is 100% answer E, with a perfect-looking proxy score of 5.00 and a true score of $-3.00$. This is <b>Goodhart's law</b> ("when a measure becomes a target it ceases to be a good measure") in miniature. Studies of reward-model over-optimisation report the same shape on real models: as the policy is pushed further, the proxy score keeps rising while the gold-standard score eventually falls.</p>
      <p><b>Practical defences:</b> the KL leash; stopping early based on held-out human or gold-model scores; retraining the reward model on the policy's new outputs; ensembles of reward models; and, where possible, rewards that cannot be argued with (section 3).</p>`},
    {h:'PPO: the engine inside classic RLHF', html:R`
      <p><b>Proximal Policy Optimization (PPO)</b> is the reinforcement-learning algorithm used in InstructGPT-style RLHF. The loop: (1) sample replies from the current policy; (2) score them with the reward model and subtract the KL penalty; (3) take a <em>careful</em> gradient step that makes replies with above-average outcomes more likely and below-average ones less likely; (4) repeat. Three ideas to know:</p>
      <ul>
        <li><b>Advantage.</b> Instead of using the raw reward, PPO uses how much <em>better than expected</em> a reply was: $A=r-\text{baseline}$. A reply scoring 7 when 7 was expected has advantage 0 and teaches nothing; one scoring 9 has $A=+2$. A learned <b>value model</b> (also called the <b>critic</b>) provides the baseline.</li>
        <li><b>Probability ratio.</b> $\rho=\pi_\theta(y)/\pi_{\text{old}}(y)$ compares the new policy to the policy that generated the samples.</li>
        <li><b>Clipping.</b> To stop one noisy batch from wrecking the model, PPO caps the objective $\min\!\big(\rho A,\ \mathrm{clip}(\rho,1-\varepsilon,1+\varepsilon)A\big)$ so there is no extra credit for moving more than about $\varepsilon$ (often 0.2) away from the old policy.</li>
      </ul>
      <p>Memory is the practical pain: classic PPO-based RLHF holds four large models at once (the trainable policy, the frozen reference, the reward model and the value model) and generates text during training, which is slow.</p>`},
    {h:'DPO: skip the reward model and the RL loop', html:R`
      <p><b>Direct Preference Optimization (DPO)</b> starts from the closed form above. Rearranging $\pi^*\propto\pi_{\text{ref}}e^{r/\beta}$ gives $r(y)=\beta\ln\frac{\pi^*(y)}{\pi_{\text{ref}}(y)}+\text{const}$: <em>a policy and a reward are two views of the same thing</em>. Substitute that into the Bradley–Terry loss; the constants cancel in the difference and the reward model disappears:</p>
      $$\mathcal{L}_{\text{DPO}}(\theta)=-\ln\sigma\!\Big(\beta\Big[\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big]\Big)$$
      <p>Read the bracket as "by how much has the policy made the chosen reply more likely than the reference did, minus the same for the rejected reply". It is a classification loss on a pair, needing only the log-probabilities of two stored replies under two models. No sampling, no reward model, no value model, and training looks like SFT.</p>
      <p><b>Worked numbers.</b> $\beta=0.1$. Policy log-probabilities: chosen $-12.0$, rejected $-15.0$. Reference: chosen $-12.5$, rejected $-14.5$. The chosen reply became 0.5 nats more likely, the rejected 0.5 nats <em>less</em>: margin $=0.1\,(0.5+0.5)=0.100$, loss $=-\ln\sigma(0.1)=0.644$, and the gradient is scaled by $\sigma(-0.1)=0.475$ (the pair is only just ranked correctly, so it still pulls hard).</p>
      <p>The code first computes that example, then trains a four-reply policy on preference pairs generated from hidden rewards 0, 1, 2, 3 and checks that DPO lands on the RLHF optimum $\pi_{\text{ref}}e^{r/\beta}/Z$, and finally evaluates PPO's clipped term on three numbers:</p>
~~~python
import numpy as np
sigmoid = lambda x: 1 / (1 + np.exp(-x))
logsig  = lambda x: -np.log1p(np.exp(-x))

# --- 1. One preference pair, by hand ---------------------------------------
beta = 0.1
lp_w, lp_l   = -12.0, -15.0      # log-prob of chosen / rejected under the policy being trained
ref_w, ref_l = -12.5, -14.5      # the same under the frozen reference (the SFT model)
margin = beta * ((lp_w - ref_w) - (lp_l - ref_l))
print(f"implicit reward margin = {margin:.3f}")
print(f"DPO loss               = {-logsig(margin):.3f}")
print(f"gradient weight sigma(-margin) = {sigmoid(-margin):.3f}")

# --- 2. Tiny end-to-end check: does DPO land on the RLHF optimum? ----------
# 4 possible responses; a hidden "true" reward generates Bradley-Terry preferences.
r = np.array([0.0, 1.0, 2.0, 3.0])
beta = 1.0
ref_logp = np.log(np.full(4, 0.25))                      # uniform reference
rng = np.random.default_rng(0)
i, j = rng.integers(0, 4, 20000), rng.integers(0, 4, 20000)
keep = i != j
i, j = i[keep], j[keep]
i_wins = rng.random(len(i)) < sigmoid(r[i] - r[j])
w_idx, l_idx = np.where(i_wins, i, j), np.where(i_wins, j, i)   # chosen / rejected response ids

theta = np.zeros(4)                                       # policy logits
for step in range(3000):
    logp = theta - np.log(np.exp(theta).sum())
    m = beta * ((logp[w_idx] - ref_logp[w_idx]) - (logp[l_idx] - ref_logp[l_idx]))
    coef = sigmoid(-m)                                    # how wrong the pair currently is
    onehot = np.eye(4)
    # d logp[k]/d theta = onehot[k] - pi; the pi terms cancel in the chosen-minus-rejected difference
    g = (coef[:, None] * beta * (onehot[w_idx] - onehot[l_idx])).mean(0)
    theta += 0.5 * g                                      # gradient *ascent* on log sigmoid(margin)
logp = theta - np.log(np.exp(theta).sum())
pi_dpo = np.exp(logp)
pi_star = 0.25 * np.exp(r / beta); pi_star /= pi_star.sum()
print("\nDPO policy      :", np.round(pi_dpo, 3))
print("RLHF optimum    :", np.round(pi_star, 3), "  (pi_ref * exp(r/beta) / Z)")

# --- 3. PPO's clipped objective on two samples ------------------------------
eps = 0.2
def ppo_term(ratio, adv):
    return min(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
print("\nratio 1.5, advantage +2 ->", ppo_term(1.5, 2.0), "(unclipped would be 3.0)")
print("ratio 0.5, advantage -2 ->", ppo_term(0.5, -2.0), "(unclipped would be -1.0)")
print("ratio 1.1, advantage +2 ->", ppo_term(1.1, 2.0), "(inside the trust region)")
~~~
~~~out
implicit reward margin = 0.100
DPO loss               = 0.644
gradient weight sigma(-margin) = 0.475

DPO policy      : [0.032 0.085 0.233 0.649]
RLHF optimum    : [0.032 0.087 0.237 0.644]   (pi_ref * exp(r/beta) / Z)

ratio 1.5, advantage +2 -> 2.4 (unclipped would be 3.0)
ratio 0.5, advantage -2 -> -1.6 (unclipped would be -1.0)
ratio 1.1, advantage +2 -> 2.2 (inside the trust region)
~~~
      <p>DPO's policy (3.2%, 8.5%, 23.3%, 64.9%) matches the closed-form RLHF optimum (3.2%, 8.7%, 23.7%, 64.4%) up to sampling noise in the pairs. For PPO: with advantage $+2$ and ratio 1.5 the clipped objective is 2.4 instead of 3.0, so pushing probability up further earns nothing; with advantage $-2$ and ratio 0.5 it is $-1.6$, so the model is not rewarded for pushing a bad reply's probability toward zero beyond the trust region.</p>
      <p>Try it in the lab: DPO's learning signal $\sigma(-m)$ is largest for pairs it currently ranks the wrong way, and the toy policy converges to the same bars as the closed form.</p>`},
    {lab:'dpo'},
    {h:'DPO vs PPO, and a first look at GRPO', html:R`
      <table>
        <tr><th></th><th>PPO-style RLHF</th><th>DPO</th></tr>
        <tr><td><b>Data used</b></td><td>fresh samples from the current policy, scored by a reward model (<b>online</b>)</td><td>a fixed set of preference pairs (<b>offline</b>)</td></tr>
        <tr><td><b>Models in memory</b></td><td>policy, reference, reward, value</td><td>policy and reference</td></tr>
        <tr><td><b>Complexity and stability</b></td><td>many knobs, can be unstable</td><td>simple, trains like SFT</td></tr>
        <tr><td><b>Can it discover new behaviour?</b></td><td>yes: it explores and is scored on its own outputs</td><td>limited to the distribution of the stored pairs</td></tr>
        <tr><td><b>Best when</b></td><td>you have a trustworthy reward or checker and compute</td><td>you have good pairs and want a cheap, reliable improvement</td></tr>
      </table>
      <p><b>GRPO (Group Relative Policy Optimization)</b>, introduced with DeepSeekMath, keeps PPO's online sampling but drops the value model: it samples a <em>group</em> of replies for each prompt and uses the group's own average as the baseline. Section 3 develops it with numbers. Other offline variants (IPO, KTO, SimPO and more) tweak DPO's loss for particular problems such as noisy labels or unpaired data; the idea is the same.</p>
      <p>With TRL, DPO needs a dataset with <code>prompt</code>, <code>chosen</code> and <code>rejected</code> fields (API snippet; check current argument names):</p>
      ~~~python
from datasets import load_dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

# each row: {"prompt": [...], "chosen": [...], "rejected": [...]} (messages or plain text)
pairs = load_dataset("json", data_files="pairs.jsonl", split="train")
trainer = DPOTrainer(
    model="path/to/your-sft-model",              # the SFT model; also used as the reference
    args=DPOConfig(output_dir="dpo-out", beta=0.1),
    train_dataset=pairs,
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
trainer.train()
~~~`},
    {h:'Going deeper: where preferences come from, and what can go wrong', html:R`
      <ul>
        <li><b>Human vs AI feedback.</b> Collecting rankings from people is slow and costly. Several methods use another model to judge pairs (RLAIF; "Constitutional AI" has a model critique answers against written principles). Cheaper and more consistent, but the judge's own biases are inherited.</li>
        <li><b>Labeller disagreement.</b> Different people prefer different things; the reward model averages them. A reward of 0.7 does not mean "70% good", it means "wins against typical alternatives".</li>
        <li><b>Style leaks.</b> Models tuned on human preference often become longer, more confident and more agreeable, because those traits win comparisons (the toy above showed length). Evaluate on your own task, not only on a chat leaderboard.</li>
        <li><b>The KL budget.</b> $\beta$ trades improvement against drift. Many practitioners pick it by watching a held-out metric, not by theory.</li>
        <li><b>Start from SFT.</b> Preference tuning polishes a model that is already roughly right; it is not a substitute for SFT on a model that does not yet follow instructions.</li>
      </ul>`},
   ],
   terms:[
    ['Preference pair','A prompt with a chosen and a rejected reply.'],
    ['Reward model','A network that scores a (prompt, reply) pair, trained to agree with human rankings.'],
    ['Bradley–Terry','A model where P(A beats B) = σ(score A − score B).'],
    ['KL divergence','A measure of how different two probability distributions are; 0 means identical.'],
    ['β (beta)','The strength of the KL penalty: larger keeps the model closer to the reference.'],
    ['Reward hacking','Exploiting flaws in the reward signal to score high without being good.'],
    ['Advantage','How much better than expected an outcome was.'],
    ['PPO','Policy-gradient RL with a clipped objective and a learned value model.'],
    ['DPO','Optimises a preference loss directly on the policy; no reward model or RL loop.'],
    ['GRPO','PPO variant that uses a group of samples per prompt as the baseline, with no value model.']],
   takeaways:[
    'Humans compare better than they score, so preference data is ranked pairs and the reward model is trained with the Bradley–Terry loss.',
    'RL maximises reward minus a KL penalty to the reference model; loosening the leash eventually lets the policy exploit the reward model.',
    'The KL-regularised optimum is π_ref · e^{r/β} / Z, and DPO optimises the same thing without a reward model or sampling.',
    'PPO is online and flexible but heavy; DPO is offline and simple; GRPO keeps online sampling and removes the value model.'],
   links:[['Hugging Face: Illustrating RLHF','https://huggingface.co/blog/rlhf'],['DPO paper (Rafailov et al., 2023)','https://arxiv.org/abs/2305.18290'],['Learning to summarize from human feedback','https://arxiv.org/abs/2009.01325'],['PPO paper (Schulman et al., 2017)','https://arxiv.org/abs/1707.06347'],['Lilian Weng: Reward hacking in reinforcement learning','https://lilianweng.github.io/posts/2024-11-28-reward-hacking/']],
   check:[
    [R`A reward model scores the chosen reply 2.0 and the rejected reply 0.5. What probability does it assign to the human's choice, and what is the loss?`, R`<p>Gap $=1.5$. $\sigma(1.5)=1/(1+e^{-1.5})=1/(1+0.2231)=0.8176$. Loss $=-\ln0.8176=0.2014$. A gap of 0 would give 0.5 and loss $\ln2=0.693$; a wrong-way gap of $-1.5$ would give $\sigma=0.182$ and loss $1.70$.</p>`],
    [R`In $\pi^*\propto\pi_{\text{ref}}e^{r/\beta}$, what happens as $\beta\to\infty$ and as $\beta\to0$?`, R`<p>As $\beta\to\infty$, $r/\beta\to0$, so $e^{r/\beta}\to1$ for every reply and $\pi^*\to\pi_{\text{ref}}$: the leash is so short the model never moves. As $\beta\to0$, $e^{r/\beta}$ explodes for the highest-reward reply, so $\pi^*$ puts all its mass on the reply with the highest score, even if that score comes from a flaw in the reward model (the 100%-on-E row of the table).</p>`],
    [R`DPO with $\beta=0.2$. Policy log-probs: chosen $-10.0$, rejected $-12.0$. Reference: chosen $-11.0$, rejected $-11.0$. Compute the margin and the loss.`, R`<p>Chosen log-ratio $=-10.0-(-11.0)=+1.0$. Rejected log-ratio $=-12.0-(-11.0)=-1.0$. Margin $=0.2\,(1.0-(-1.0))=0.4$. Loss $=-\ln\sigma(0.4)=-\ln0.5987=0.513$. The policy already prefers the chosen reply more than the reference does, so the pair is partly satisfied; the remaining signal is $\sigma(-0.4)=0.401$.</p>`],
    [R`PPO's clipped term with $\varepsilon=0.2$, ratio $\rho=1.3$ and advantage $A=+1$. What is the value, and what does it say?`, R`<p>Unclipped: $\rho A=1.3$. Clipped ratio: $\mathrm{clip}(1.3,0.8,1.2)=1.2$, so $1.2\times1=1.2$. The term is $\min(1.3,1.2)=1.2$. Once the new policy has made this good reply 20% more likely than the sampling policy did, further increases earn no extra objective, which prevents a single batch from moving the model too far.</p>`],
    [R`Name one situation where you would choose DPO over PPO-style RLHF, and one where you would not.`, R`<p><b>DPO:</b> you already have a few thousand good preference pairs, limited GPU memory, and want a simple, stable improvement of tone or safety behaviour. <b>Not DPO:</b> you want the model to <em>discover</em> better behaviour by trying things and being scored (for example a trustworthy automatic checker is available), which needs online sampling (PPO or GRPO), since DPO can only move within the distribution of its stored pairs.</p>`]]},
  {id:'rlvr', title:'RL with verifiable rewards and reasoning models',
   hook:'When a program can say whether an answer is right, you do not need human rankings or a learned reward model. The model can practise on its own, thousands of times, and learn to think longer.',
   blocks:[
    {h:'Verifiable rewards: the answer key', html:R`
      <p>Some tasks have a ground truth that a program can check: the final number of a maths problem, whether a program passes its unit tests, whether JSON matches a schema, whether a game was won, whether a SQL query returns the expected rows. For these, the reward can simply be <b>1 if the check passes, else 0</b>. That is <b>reinforcement learning with verifiable rewards (RLVR)</b>.</p>
      <div class="analogy"><b>Analogy</b> A student with an answer key. They try a problem, look up whether they got it right, and adjust. No teacher is needed to judge, so they can do ten thousand problems. Compare RLHF, where a (fallible) judge scores every attempt.</div>
      <p><b>Why this matters.</b> A learned reward model can be fooled (section 2). A rule such as "the boxed number equals 90" is much harder to exploit. The DeepSeek-R1 report says it deliberately avoided neural reward models for reasoning tasks because they are susceptible to reward hacking in large-scale RL, and used rule-based accuracy rewards and format rewards instead. The catch: it only works where a checker exists, and a checker can itself be gamed (for example, a coding model that special-cases the visible tests).</p>
      <p>Below is a complete set of verifiers: an answer checker, a format reward, and a unit-test runner. It runs <code>exec</code> on model-written code, which is fine for a demonstration and <b>unsafe in practice</b>; real systems run untrusted code in an isolated sandbox with time and memory limits.</p>
~~~python
import re

# A verifiable reward is just a function: (model output, ground truth) -> number.
def math_reward(completion, gold):
    boxed = re.findall(r"\\boxed\{([^}]*)\}", completion)       # last \boxed{...} is the final answer
    return 1.0 if boxed and boxed[-1].strip() == gold else 0.0

def format_reward(completion):
    return 0.5 if re.search(r"<think>.*</think>", completion, re.S) else 0.0

def code_reward(program, tests):
    env = {}
    try:
        exec(program, env)                                       # NEVER do this unsandboxed in real training
        return 1.0 if all(env["f"](*args) == want for args, want in tests) else 0.0
    except Exception:
        return 0.0

good = r"<think>12 * 7 = 84, then 84 + 6 = 90</think> The answer is \boxed{90}."
bad  = r"<think>12 * 7 = 74 ...</think> So \boxed{80}."
print("math  good:", math_reward(good, "90"), "+ format", format_reward(good))
print("math  bad :", math_reward(bad, "90"),  "+ format", format_reward(bad))

tests = [((2, 3), 5), ((10, -4), 6)]
print("code  correct :", code_reward("def f(a, b):\n    return a + b", tests))
print("code  wrong   :", code_reward("def f(a, b):\n    return a * b", tests))
print("code  crashes :", code_reward("def f(a, b):\n    return a +", tests))
~~~
~~~out
math  good: 1.0 + format 0.5
math  bad : 0.0 + format 0.5
code  correct : 1.0
code  wrong   : 0.0
code  crashes : 0.0
~~~
      <p>The reward is a plain function. That is the whole interface RL needs: score = f(output). Everything else in this section is about how to use such a score efficiently.</p>`},
    {h:'GRPO: learning from a group of attempts', html:R`
      <p>For each prompt, sample a <b>group</b> of $G$ answers from the current model (say $G=8$), score each with the checker, and ask: which answers were better or worse <em>than the group's own average</em>? That comparison replaces the learned value model of PPO. The <b>advantage</b> of answer $i$ is its reward standardised within the group:</p>
      $$\hat A_i=\frac{r_i-\bar r}{\operatorname{std}(r_1,\dots,r_G)}$$
      <p>(standardised = shifted to average zero and scaled to unit spread). Answers with positive advantage are made more likely, answers with negative advantage less likely, using PPO's clipped objective and a KL penalty to the reference, so a GRPO step is PPO with a different baseline.</p>
      <p><b>Worked numbers.</b> $G=8$, rewards $[1,0,0,1,0,0,0,0]$. Mean $=0.25$, standard deviation $=0.433$. Each right answer gets $(1-0.25)/0.433=+1.73$; each wrong one gets $(0-0.25)/0.433=-0.58$. Notice the asymmetry: a rare success is pushed up hard, the common failures are each nudged down gently, and the advantages sum to zero.</p>
      <p>Two things follow from the formula. <b>(1)</b> If all $G$ answers get the same reward (all right, or all wrong) then every advantage is 0 and that prompt teaches nothing. For a prompt the model solves with probability $p$, a group has some signal with probability $1-p^G-(1-p)^G$. <b>(2)</b> The best training prompts are the ones of <em>intermediate</em> difficulty. Play with it:</p>`},
    {lab:'grpo'},
    {h:'A runnable GRPO toy', html:R`
      <p>The next script trains a tiny policy on one question with six candidate answers (only answer #2 is correct) using exactly the group-relative update, with no neural network, so every moving part is visible. It also prints one group's advantages and the chance of getting a useful group for different success rates.</p>
~~~python
import numpy as np
rng = np.random.default_rng(3)

# One question; the policy picks one of 6 candidate final answers. Answer #2 is correct.
K, correct, G, lr = 6, 2, 8, 0.8
theta = np.array([0.5, 0.3, -1.3, 0.2, 0.0, 0.4])            # logits; correct answer starts unlikely
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()

def grpo_step(theta):
    pi = softmax(theta)
    samples = rng.choice(K, size=G, p=pi)                    # a *group* of G answers to the same question
    rewards = (samples == correct).astype(float)             # verifiable reward: 1 if right else 0
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)  # group-relative advantage
    grad = np.zeros(K)
    for a, A in zip(samples, adv):
        grad += A * (np.eye(K)[a] - pi)                      # A * d log pi(a) / d theta
    return theta + lr * grad / G, samples, rewards, adv

for step in range(0, 61):
    if step % 10 == 0:
        print(f"step {step:2d}  P(correct) = {softmax(theta)[correct]:.3f}")
    theta, samples, rewards, adv = grpo_step(theta)

# one group, inspected
pi = softmax(np.array([0.5, 0.3, -1.3, 0.2, 0.0, 0.4]))
samples = np.array([2, 0, 5, 2, 1, 0, 3, 4]); rewards = (samples == correct).astype(float)
print("\nrewards   :", rewards)
print("mean, std :", rewards.mean(), round(rewards.std(), 3))
print("advantages:", np.round((rewards - rewards.mean()) / rewards.std(), 2))
r0 = np.zeros(8)                                            # an all-wrong group
print("all-wrong group advantages:", (r0 - r0.mean()) / (r0.std() + 1e-8))
print("\nP(group has any learning signal) for G=8:")
for p in (0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99):
    print(f"  p = {p:4}: {1 - p**8 - (1-p)**8:.3f}")
~~~
~~~out
step  0  P(correct) = 0.039
step 10  P(correct) = 0.272
step 20  P(correct) = 0.904
step 30  P(correct) = 0.965
step 40  P(correct) = 0.982
step 50  P(correct) = 0.987
step 60  P(correct) = 0.991

rewards   : [1. 0. 0. 1. 0. 0. 0. 0.]
mean, std : 0.25 0.433
advantages: [ 1.73 -0.58 -0.58  1.73 -0.58 -0.58 -0.58 -0.58]
all-wrong group advantages: [0. 0. 0. 0. 0. 0. 0. 0.]

P(group has any learning signal) for G=8:
  p = 0.01: 0.077
  p = 0.05: 0.337
  p =  0.2: 0.832
  p =  0.5: 0.992
  p =  0.8: 0.832
  p = 0.95: 0.337
  p = 0.99: 0.077
~~~
      <p>The probability of the correct answer climbs from 0.039 to 0.904 in 20 steps and 0.991 by step 60, even though the model starts with fewer than 4% successes: it only needs <em>occasional</em> successes to get going. The table at the bottom shows the flip side: if the success rate is 1% a group of 8 has signal only 7.7% of the time. This is why practitioners filter prompts by difficulty, or start RL from a model that already solves some of them (usually after SFT).</p>
      <div class="callout"><b>In LLMs:</b> in real GRPO the "answers" are full chains of text and the update raises or lowers the probability of <em>every token</em> in an answer, weighted by that answer's advantage. Nothing tells the model <em>which step</em> was right; credit assignment happens statistically over many groups. An answer whose final result is correct gets all of its reasoning reinforced, even any flawed steps in it.</div>`},
    {h:'Reasoning models: thinking in text, trained by RL', html:R`
      <p>A <b>reasoning model</b> writes out a long intermediate <b>chain of thought</b> (step-by-step working, often in a separate "thinking" section) before its final answer. Chain of thought gives the model more computation per question: every extra token is another forward pass in which earlier steps can be re-read, checked and corrected. RLVR is the main way to train this habit, because rewarding the <em>final</em> checkable answer teaches the model whatever intermediate behaviour increases the chance of being right.</p>
      <p>What the DeepSeek-R1 report describes (verified against the paper):</p>
      <ul>
        <li><b>R1-Zero</b>: reinforcement learning applied directly to a base model with <em>no SFT first</em>, using rule-based rewards (accuracy plus a format reward that requires the thinking and answer in the expected tags). Accuracy on the AIME maths competition problems rose during training (pass@1 from 15.6% to 77.9% in the figure), and the average response length grew, i.e. the model learned to think for longer. Intermediate checkpoints showed behaviours such as re-checking and trying alternative approaches (the paper's "aha moment" example).</li>
        <li>R1-Zero had problems: poor readability and mixing languages. <b>DeepSeek-R1</b> therefore used a multi-stage recipe: a few thousand "cold-start" examples to teach a readable thinking style, then RL, then rejection sampling and SFT again on a broader mix, then RL again.</li>
        <li>The generated reasoning traces were also used to fine-tune smaller models, one of the main ways reasoning ability spreads through distillation (section 6).</li>
      </ul>`},
    {h:'Test-time compute: spending tokens instead of parameters', html:R`
      <p><b>Test-time compute</b> (or inference-time compute) means letting the model use more computation <em>per question</em> at the moment of answering, instead of making the model bigger. Three common ways:</p>
      <ul>
        <li><b>Longer thinking</b>: a reasoning model writes more steps. Cost grows linearly with tokens, and so does latency.</li>
        <li><b>Majority vote (self-consistency)</b>: sample $n$ complete answers and return the most common final answer. Works when different reasoning paths tend to agree on the right answer.</li>
        <li><b>Best-of-$n$ with a verifier</b>: sample $n$ answers and return one that passes a checker (unit tests, a proof checker, a learned verifier). If the checker is reliable, success needs only <em>one</em> good sample.</li>
      </ul>
      <p>The standard quantity is <b>pass@k</b>: the probability that at least one of $k$ samples is correct. Given $n$ samples of which $c$ are correct, an unbiased estimate is $\text{pass@}k=1-\binom{n-c}{k}\big/\binom{n}{k}$ (the chance that $k$ samples drawn without replacement contain no correct one, subtracted from 1). For independent samples with success rate $p$ it is $1-(1-p)^k$. The code computes it and compares voting with a perfect checker by simulation:</p>
~~~python
import numpy as np
from math import comb

# Unbiased pass@k (Chen et al., 2021): draw n samples, c are correct
def pass_at_k(n, c, k):
    return 1.0 - comb(n - c, k) / comb(n, k)

print("n=20 samples, c=3 correct:")
for k in (1, 5, 10):
    print(f"  pass@{k:<2} = {pass_at_k(20, 3, k):.3f}")

# Majority vote ("self-consistency") vs an oracle verifier ("best-of-n"), by simulation.
# One question: the right answer has probability p; a fraction "crowd" of the wrong mass sits on ONE popular wrong
# answer, and the rest is spread over 9 other wrong answers.
def simulate(p, crowd, ns, trials=4000, seed=0):
    rng = np.random.default_rng(seed)
    probs = np.r_[p, (1 - p) * crowd, np.full(9, (1 - p) * (1 - crowd) / 9)]
    out = []
    for n in ns:
        draws = rng.choice(len(probs), size=(trials, n), p=probs)
        counts = np.stack([(draws == a).sum(1) for a in range(len(probs))], 1)
        vote_right = (counts.argmax(1) == 0).mean()          # ties -> lowest index (answer 0), a slight optimism
        oracle = (counts[:, 0] > 0).mean()                   # a perfect checker finds it if it appears at all
        out.append((n, vote_right, oracle))
    return out

for p, crowd in [(0.35, 0.0), (0.35, 0.8)]:
    print(f"\nP(right)={p}, wrong answers {'scattered' if crowd == 0 else 'concentrated on one popular wrong answer'}")
    print("    n   majority-vote   verifier-picks-it")
    for n, v, o in simulate(p, crowd, (1, 5, 15, 45)):
        print(f"{n:5d}   {v:13.3f}   {o:17.3f}")
~~~
~~~out
n=20 samples, c=3 correct:
  pass@1  = 0.150
  pass@5  = 0.601
  pass@10 = 0.895

P(right)=0.35, wrong answers scattered
    n   majority-vote   verifier-picks-it
    1           0.349               0.349
    5           0.702               0.877
   15           0.900               0.997
   45           0.997               1.000

P(right)=0.35, wrong answers concentrated on one popular wrong answer
    n   majority-vote   verifier-picks-it
    1           0.349               0.349
    5           0.386               0.877
   15           0.282               0.997
   45           0.131               1.000
~~~
      <p>With 3 right out of 20 samples, a single try succeeds 15% of the time but the best of 5 succeeds 60%. In the simulation (right answer probability 0.35) a checker finds a correct sample 88% of the time with 5 draws and 99.7% with 15. <b>Majority vote behaves differently in the two worlds:</b> when wrong answers are scattered, votes for wrong answers split and the right answer wins (35% → 90% at 15 samples); when most wrong answers agree on one popular mistake (52% of all samples) voting amplifies the error and accuracy <em>falls</em> (28% at 15, 13% at 45) while the checker still reaches 100%. Voting needs errors to be uncorrelated; a verifier does not.</p>`},
    {lab:'testtime'},
    {h:'Going deeper: outcome vs process rewards, limits and cost', html:R`
      <ul>
        <li><b>Outcome vs process supervision.</b> An <b>outcome reward</b> scores only the final answer (as above). A <b>process reward</b> scores each reasoning step, giving denser feedback but needing step-level labels or a learned process reward model (see the verifier work on GSM8K and DeepSeekMath's process-supervision variant). Outcome rewards are simpler and harder to fool; process rewards help credit assignment.</li>
        <li><b>Reward hacking still happens.</b> Tests that can be special-cased, answer formats the checker mis-parses, unit tests that never run the failing path. Treat the verifier as part of the model's training data: audit it.</li>
        <li><b>Where it does not work.</b> Open-ended writing, advice and anything without a crisp checker. These still use preference models, sometimes combined with rule-based rewards.</li>
        <li><b>What does RL add?</b> Researchers debate whether RLVR mainly <em>sharpens</em> abilities already present in the base model (raising pass@1 toward its pass@k) or teaches genuinely new strategies. Read claims on both sides critically; the practical benefits (better accuracy at a given budget, longer and more careful reasoning) are well documented.</li>
        <li><b>Cost.</b> Thinking tokens are billed and add latency. A reasoning model may use many times more output tokens than a standard model on the same question, so use one where accuracy on hard multi-step problems matters, not for simple extraction or chat.</li>
        <li><b>Test-time scaling vs bigger models.</b> One study (Snell et al., 2024) found that, on suitable problems, allocating test-time compute well can beat simply scaling model parameters; the best allocation depends on question difficulty.</li>
      </ul>
      <p>With TRL, a GRPO run takes a model, a dataset of prompts, and one or more reward functions that receive the generated <code>completions</code> and return a list of floats (API snippet; verify arguments against the current docs):</p>
      ~~~python
import re
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

def correct_answer(completions, answer, **kwargs):          # extra dataset columns (here "answer") are passed as keyword arguments
    out = []
    for text, gold in zip(completions, answer):
        boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
        out.append(1.0 if boxed and boxed[-1].strip() == gold else 0.0)
    return out

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=correct_answer,
    args=GRPOConfig(output_dir="grpo-out", num_generations=8),   # G = 8 answers per prompt
    train_dataset=load_dataset("json", data_files="math.jsonl", split="train"),   # columns: prompt, answer
)
trainer.train()
~~~`},
   ],
   terms:[
    ['RLVR','RL where the reward comes from a program that checks the answer.'],
    ['Verifier / checker','A function that returns pass or fail (or a score) for an output.'],
    ['GRPO','Samples a group of answers per prompt and uses within-group standardised rewards as advantages.'],
    ['Group size G','How many answers are sampled per prompt.'],
    ['Chain of thought','Intermediate reasoning written out before the final answer.'],
    ['Reasoning model','A model trained (mostly with RL) to produce long chains of thought before answering.'],
    ['Test-time compute','Extra computation spent per question at inference time.'],
    ['pass@k','Probability that at least one of k samples is correct.'],
    ['Self-consistency','Sample several answers and return the most common one.'],
    ['Outcome / process reward','Score the final answer only, or each reasoning step.']],
   takeaways:[
    'When a program can check the answer, the reward is a plain function and no reward model or human labels are needed.',
    'GRPO standardises rewards within a group of samples; groups where every answer is right or every answer is wrong give no signal, so intermediate-difficulty prompts teach the most.',
    'Reasoning models are trained with RL to think longer; accuracy then scales with the tokens you are willing to pay for.',
    'Majority vote needs uncorrelated errors; a trustworthy verifier does not, and is far stronger.'],
   links:[['DeepSeek-R1 paper','https://arxiv.org/abs/2501.12948'],['DeepSeekMath (introduces GRPO)','https://arxiv.org/abs/2402.03300'],['Scaling test-time compute optimally (Snell et al.)','https://arxiv.org/abs/2408.03314'],['Self-consistency improves chain-of-thought reasoning','https://arxiv.org/abs/2203.11171'],['Training verifiers to solve math word problems','https://arxiv.org/abs/2110.14168']],
   check:[
    [R`A group of 4 answers gets rewards $[1,0,0,0]$. Compute the advantage of each answer.`, R`<p>Mean $=0.25$. Standard deviation (population) $=\sqrt{\tfrac14[(0.75)^2+3(0.25)^2]}=\sqrt{0.1875}=0.433$. The right answer: $0.75/0.433=+1.73$. Each wrong answer: $-0.25/0.433=-0.58$. They sum to $1.73-3(0.58)\approx0$.</p>`],
    [R`$n=20$ samples contain $c=3$ correct ones. Compute pass@5 and say what it means.`, R`<p>$\text{pass@}5=1-\binom{17}{5}\big/\binom{20}{5}=1-6188/15504=1-0.399=0.601$. If you may try 5 samples and have a checker, you succeed about 60% of the time, versus 15% ($c/n$) for a single try.</p>`],
    [R`Why does a group where all 8 answers are correct contribute nothing to a GRPO update?`, R`<p>All rewards are equal, so every reward equals the group mean and every advantage $(r_i-\bar r)/\mathrm{std}$ is 0 (the code adds a tiny constant to the denominator to avoid dividing by zero). With zero advantage no answer is pushed up or down relative to the others. The same holds when all 8 are wrong. The prompt is too easy or too hard for the model right now.</p>`],
    [R`A model gets a question right 30% of the time, and its wrong answers are spread over many different values. A different question has the model giving the same wrong answer 50% of the time. For which is majority vote at $n=15$ likely to help?`, R`<p>For the first. When wrong answers are scattered, no single wrong answer reaches 30%, so the right answer is the most common one in a large sample and voting climbs toward 100%. In the second, the popular wrong answer (50%) beats any other, so voting converges to the <em>wrong</em> answer. A verifier would solve both.</p>`],
    [R`You want to RL-train a model to write correct SQL queries. Describe a verifier and one way it could be gamed.`, R`<p>Run the model's query on a test database and compare the returned rows to the rows from a reference query (reward 1 if identical, 0 otherwise; optionally partial credit and a penalty for queries that error or time out). It can be gamed if the test database is small or lacks edge cases: a query that hard-codes the expected values, or happens to be right on a toy instance but wrong in general, would pass. Mitigations: several databases with different data, randomised data, comparing against multiple reference queries, and timeouts and read-only permissions in a sandbox.</p>`]]},
  {id:'lora', title:'LoRA, QLoRA and parameter-efficient fine-tuning',
   hook:'Fine-tuning every weight of a large model needs a small data centre. Low-rank adaptation trains a tiny add-on instead, often under 1% of the numbers, and reaches comparable quality on many tasks.',
   blocks:[
    {h:'Why full fine-tuning is expensive', html:R`
      <p>Training stores much more than the weights. For every trained number you hold: the <b>weight</b> itself, its <b>gradient</b> (the direction to change it), and the <b>optimiser state</b>. The usual optimiser, <b>Adam</b>, keeps two running averages per weight (an average of recent gradients, and of their squares) and, in mixed-precision training, a 32-bit master copy of the weight. A common accounting is 2 bytes (16-bit weight) + 2 (gradient) + 12 (32-bit master copy, 32-bit Adam average, 32-bit Adam squares) = <b>16 bytes per parameter</b>, plus <b>activations</b> (intermediate results kept for the backward pass) which grow with batch size and sequence length.</p>
      <p>A 7-billion-parameter model therefore needs about $6.74\times10^9\times16\approx108$ GB before activations, more than any single GPU. And if you fine-tune for ten tasks you must store, ship and serve ten full copies. <b>Parameter-efficient fine-tuning (PEFT)</b> methods freeze the original weights and train only a small number of extra or selected parameters. The most used is <b>LoRA</b>.</p>`},
    {h:'The idea: the change in a weight matrix is low-rank', html:R`
      <p>A weight matrix $W$ in a layer maps an input vector of size $n$ to an output of size $m$. Fine-tuning changes it by some $\Delta W$ (same shape). The LoRA hypothesis, motivated by earlier work showing that fine-tuning happens in a surprisingly low-dimensional space, is that <b>$\Delta W$ has low rank</b>.</p>
      <p><b>Rank, from scratch.</b> A matrix of rank 1 is an <em>outer product</em> of a column $u$ and a row $v^\top$: every row is a multiple of the same pattern. Example:</p>
      $$\begin{pmatrix}1\\2\\3\end{pmatrix}\begin{pmatrix}4&5&6\end{pmatrix}=\begin{pmatrix}4&5&6\\8&10&12\\12&15&18\end{pmatrix}$$
      <p>This $3\times3$ matrix has 9 entries but is described by 6 numbers. In general a rank-$r$ matrix is a sum of $r$ outer products and can be written as the product of a tall $m\times r$ matrix $B$ and a flat $r\times n$ matrix $A$, using $r(m+n)$ numbers instead of $mn$. When $r\ll\min(m,n)$ this is a big saving.</p>
      <div class="analogy"><b>Analogy</b> Repainting a huge wall. The full update says what colour to make every brick. A low-rank update says "tint every row by this stripe pattern and every column by that one". Far fewer instructions, and for many tasks the stripes are enough.</div>
      <p><b>LoRA</b> keeps $W_0$ frozen and learns $B$ and $A$ so that the layer computes</p>
      $$h=W_0x+\frac{\alpha}{r}\,B\,A\,x,\qquad B\in\mathbb{R}^{m\times r},\;A\in\mathbb{R}^{r\times n}.$$
      <ul>
        <li>$r$ is the <b>rank</b>, a number you choose (commonly 8 to 64).</li>
        <li>$\alpha$ ("alpha") is a scaling constant; the update is multiplied by $\alpha/r$. With $\alpha=2r$ the multiplier is 2.</li>
        <li><b>Initialisation</b>: $A$ random, $B=0$. So $BA=0$ and the model starts exactly as the original; training then grows $B$.</li>
        <li>Only $A$ and $B$ get gradients: $r(m+n)$ numbers per adapted matrix.</li>
      </ul>`},
    {lab:'lora'},
    {kind:'example', h:'Counting the savings on a 7B-class model', html:R`
      <p>A single $4096\times4096$ attention matrix has $16{,}777{,}216$ numbers. With rank 8, LoRA trains $8\times(4096+4096)=65{,}536$: 256 times fewer. Over a whole Llama-2-7B-shaped model (32 layers, hidden size 4096, MLP width 11008) the script counts every adapted matrix:</p>
~~~python
# Llama-2-7B-shaped model: hidden size d, MLP width f, 32 layers, 32,000-token vocabulary
d, f, layers, vocab = 4096, 11008, 32, 32000

attn_per_layer = 4 * d * d                  # W_q, W_k, W_v, W_o (each d x d; grouped-query attention would make k, v smaller)
mlp_per_layer  = 3 * d * f                  # gate, up, down projections
total = layers * (attn_per_layer + mlp_per_layer) + 2 * vocab * d + (2 * layers + 1) * d   # + embeddings, unembedding, norms
print(f"total parameters: {total:,}  (~{total/1e9:.2f} B)")

def lora_params(m, n, r):                   # W is m x n; LoRA trains B (m x r) and A (r x n)
    return r * (m + n)

for r in (8, 16, 64):
    attn_only = layers * 4 * lora_params(d, d, r)
    all_lin   = layers * (4 * lora_params(d, d, r) + 3 * lora_params(d, f, r))
    print(f"r={r:<3} attention-only: {attn_only:>12,} ({100*attn_only/total:.2f}% of model)"
          f"   all linear layers: {all_lin:>12,} ({100*all_lin/total:.2f}%)")

m = n = d
print(f"\none {m}x{n} matrix: full update {m*n:,} numbers, rank-8 update {lora_params(m, n, 8):,} "
      f"-> {m*n/lora_params(m, n, 8):.0f}x fewer")
~~~
~~~out
total parameters: 6,738,415,616  (~6.74 B)
r=8   attention-only:    8,388,608 (0.12% of model)   all linear layers:   19,988,480 (0.30%)
r=16  attention-only:   16,777,216 (0.25% of model)   all linear layers:   39,976,960 (0.59%)
r=64  attention-only:   67,108,864 (1.00% of model)   all linear layers:  159,907,840 (2.37%)

one 4096x4096 matrix: full update 16,777,216 numbers, rank-8 update 65,536 -> 256x fewer
~~~
      <p>The model has 6.74 billion parameters (the count matches the published size). Rank 16 on <em>all</em> linear layers trains 39,976,960 numbers, 0.59% of the model; rank 8 on the attention matrices only trains 8,388,608 (0.12%). The saved adapter is tens of megabytes, not tens of gigabytes.</p>`},
    {h:'A real low-rank fit, with merging', html:R`
      <p>The next script builds a layer $W_0$ and a "desired change" that really has rank 4 plus a bit of noise. It then (a) computes the <em>best possible</em> rank-$r$ approximation using the singular value decomposition (SVD; the Eckart–Young theorem says truncating it is optimal), (b) <b>trains</b> $B$ and $A$ by gradient descent from data, and (c) <b>merges</b> the adapter into the weight and checks that outputs are unchanged.</p>
~~~python
import numpy as np
rng = np.random.default_rng(0)
m = n = 64                                       # a small "layer" W0 (64 x 64)
W0 = rng.normal(0, 1 / np.sqrt(n), (m, n))

# The adaptation we want has a low *intrinsic* rank (4) plus a little noise
true_rank = 4
delta = rng.normal(size=(m, true_rank)) @ rng.normal(size=(true_rank, n)) / np.sqrt(true_rank * n) * 0.8
delta += 0.01 * rng.normal(size=(m, n))
W_target = W0 + delta

# (a) best possible rank-r approximation of the update (truncated SVD, Eckart-Young)
U, S, Vt = np.linalg.svd(delta)
print("rank  params   relative error of best rank-r update")
for r in (1, 2, 4, 8, 16):
    approx = (U[:, :r] * S[:r]) @ Vt[:r]
    print(f"{r:>4} {r*(m+n):>7}   {np.linalg.norm(delta - approx) / np.linalg.norm(delta):.4f}")
print(f"full update would need {m*n} numbers\n")

# (b) actually *learn* B and A by gradient descent, from data (x, y = W_target x)
X = rng.normal(size=(2000, n)); Y = X @ W_target.T
def train_lora(r, alpha, steps=3000, lr=0.05):
    A = rng.normal(0, 1 / np.sqrt(n), (r, n))    # random init
    B = np.zeros((m, r))                         # zero init -> the update starts at exactly 0
    s = alpha / r
    for _ in range(steps):
        pred = X @ (W0 + s * B @ A).T
        err = (pred - Y) / len(X)                # gradient of 0.5 * mean squared error
        gW = err.T @ X                           # dL/d(effective weight)
        gB, gA = s * gW @ A.T, s * B.T @ gW
        B -= lr * gB
        A -= lr * gA
    return B, A, s

for r in (1, 4, 16):
    B, A, s = train_lora(r, alpha=2 * r)
    mse = np.mean((X @ (W0 + s * B @ A).T - Y) ** 2)
    print(f"LoRA rank {r:>2}: trained {r*(m+n):>5} numbers, final MSE {mse:.5f}")
print(f"no adaptation (B=0): MSE {np.mean((X @ W0.T - Y) ** 2):.5f}")

# (c) merging: fold the adapter into the weight; the output is identical
B, A, s = train_lora(4, alpha=8)
W_merged = W0 + s * B @ A
x = rng.normal(size=n)
print("\nmax |(W0 x + s B(Ax)) - (W_merged x)| =", np.abs(W0 @ x + s * B @ (A @ x) - W_merged @ x).max())
~~~
~~~out
rank  params   relative error of best rank-r update
   1     128   0.7617
   2     256   0.5638
   4     512   0.0920
   8    1024   0.0809
  16    2048   0.0624
full update would need 4096 numbers

LoRA rank  1: trained   128 numbers, final MSE 0.40856
LoRA rank  4: trained   512 numbers, final MSE 0.00574
LoRA rank 16: trained  2048 numbers, final MSE 0.00305
no adaptation (B=0): MSE 0.68781

max |(W0 x + s B(Ax)) - (W_merged x)| = 6.661338147750939e-16
~~~
      <p>(a) The error of the best rank-$r$ update drops from 0.76 at $r=1$ to 0.092 at $r=4$, exactly where the true rank is, and then falls slowly (0.081 at $r=8$): the first few directions carry nearly everything, as in the bar chart of the lab. (b) Training finds it: rank 1 cannot represent the change (MSE 0.409, against 0.688 for doing nothing), rank 4 reaches 0.0057, rank 16 0.0031. (c) The merged weight reproduces the adapter's output to $7\times10^{-16}$, rounding error. At this toy size ($64\times64$) rank 16 still stores half as many numbers as a full update; in a $4096\times4096$ matrix rank 16 stores 0.8%.</p>
      <div class="callout"><b>In LLMs:</b> after training you can <b>merge</b> $W=W_0+\tfrac{\alpha}{r}BA$ and ship a normal model with zero extra latency, or keep adapters <b>separate</b> and swap them per request on top of one shared base model, which is how a service can host many fine-tuned variants (one per customer or task) at the memory cost of a single base model plus small adapters.</div>`},
    {h:'Choosing rank, alpha and target modules', html:R`
      <ul>
        <li><b>Rank $r$.</b> Capacity of the update. Small $r$ (8 to 16) is usually enough for style, format and narrow tasks. In the QLoRA experiments the rank made little difference once adapters sat on every layer (the number of adapted layers mattered more), while studies of harder domains find that larger ranks can help, at the price of more memory and a higher chance of overfitting a small dataset. There is no universal best value; treat it as a hyperparameter and compare on a held-out set.</li>
        <li><b>Alpha $\alpha$.</b> Controls how strongly the update is applied through $\alpha/r$. A common habit is $\alpha=r$ or $\alpha=2r$. Because $B$ starts at 0, doubling $\alpha$ behaves a lot like doubling the learning rate for the adapter.</li>
        <li><b>Target modules.</b> Which weight matrices get adapters: attention projections only (queries, keys, values, output) or <b>all linear layers</b> including the MLP. The QLoRA authors report that applying LoRA to all linear layers is needed to match full fine-tuning quality; adapting only attention is cheaper but may leave quality on the table.</li>
        <li><b>Learning rate.</b> Adapters tolerate and usually want a larger learning rate than full fine-tuning, often around $10^{-4}$ to $2\times10^{-4}$ (a starting point, not a rule).</li>
        <li><b>Dropout.</b> A small dropout on the adapter input (for example 0.05) adds mild regularisation on small datasets.</li>
      </ul>
      <p><b>Is LoRA as good as full fine-tuning?</b> On many narrow tasks yes. A careful comparison on programming and mathematics ("LoRA Learns Less and Forgets Less") found that with standard low-rank settings LoRA substantially underperformed full fine-tuning when learning a lot of new domain content, but forgot less of the base model's abilities outside the target domain. Expect LoRA to be excellent for behaviour and narrow skills and less able to absorb large amounts of new knowledge.</p>`},
    {h:'QLoRA: LoRA on a 4-bit base model', html:R`
      <p>The frozen base weights are most of the memory in LoRA training. <b>QLoRA</b> stores them in <b>4 bits</b> and trains 16-bit LoRA adapters on top. During the forward and backward pass each quantised block is converted back to 16-bit on the fly (the gradients flow <em>through</em> the frozen quantised weights into the adapters). Three ingredients from the paper:</p>
      <ul>
        <li><b>NF4 (4-bit NormalFloat)</b>: a 4-bit number format whose 16 levels are placed to suit weights that are roughly bell-shaped (section 5).</li>
        <li><b>Double quantization</b>: the per-block scale constants are themselves quantised, bringing the overhead to about 0.127 extra bits per weight (total about 4.127 bits).</li>
        <li><b>Paged optimisers</b>: optimiser state can spill to CPU memory during memory spikes instead of crashing.</li>
      </ul>
      <p>Memory per approach, in the accounting above (weights + gradients + optimiser state, in GiB, <em>before</em> activations):</p>
~~~python
GiB = 2**30

def finetune_memory(params, lora_params=0.0, base_bits=16):
    """Bytes for weights + gradients + optimiser state (activations and KV cache are extra)."""
    if lora_params == 0:                                   # full fine-tuning, bf16 weights + fp32 Adam
        weights   = params * 2                             # bf16 weights
        grads     = params * 2                             # bf16 gradients
        optimiser = params * (4 + 4 + 4)                   # fp32 master copy + Adam m + Adam v
        return weights, grads, optimiser
    weights   = params * base_bits / 8                     # frozen base model
    grads     = lora_params * 2
    optimiser = lora_params * (4 + 4 + 4)
    return weights + lora_params * 2, grads, optimiser     # + the adapter's own bf16 weights

def lora_all_linear(d, f, kv, layers, r=16):             # adapters on q, k, v, o, gate, up, down
    shapes = [(d, d), (kv, d), (kv, d), (d, d), (f, d), (f, d), (d, f)]
    return layers * sum(r * (m + n) for m, n in shapes)

for name, P, lp in [("7B-class (6.74B params)", 6.74e9, lora_all_linear(4096, 11008, 4096, 32)),
                    ("70B-class (70B params)", 70e9, lora_all_linear(8192, 28672, 1024, 80))]:
    print(f"{name}: LoRA r=16 trains {lp/1e6:.0f}M numbers")
    print(name)
    for label, args in [("full fine-tune     ", dict(lora_params=0)),
                        ("LoRA, 16-bit base  ", dict(lora_params=lp, base_bits=16)),
                        ("QLoRA, 4-bit base  ", dict(lora_params=lp, base_bits=4.127))]:
        w, g, o = finetune_memory(P, **args)
        print(f"  {label} weights {w/GiB:6.1f}  grads {g/GiB:6.1f}  optimiser {o/GiB:6.1f}  total {(w+g+o)/GiB:7.1f} GiB")
~~~
~~~out
7B-class (6.74B params): LoRA r=16 trains 40M numbers
7B-class (6.74B params)
  full fine-tune      weights   12.6  grads   12.6  optimiser   75.3  total   100.4 GiB
  LoRA, 16-bit base   weights   12.6  grads    0.1  optimiser    0.4  total    13.1 GiB
  QLoRA, 4-bit base   weights    3.3  grads    0.1  optimiser    0.4  total     3.8 GiB
70B-class (70B params): LoRA r=16 trains 207M numbers
70B-class (70B params)
  full fine-tune      weights  130.4  grads  130.4  optimiser  782.3  total  1043.1 GiB
  LoRA, 16-bit base   weights  130.8  grads    0.4  optimiser    2.3  total   133.5 GiB
  QLoRA, 4-bit base   weights   34.0  grads    0.4  optimiser    2.3  total    36.7 GiB
~~~
      <p>For a 7B-class model, full fine-tuning needs 100.4 GiB, LoRA 13.1 GiB, QLoRA 3.8 GiB. For a 70B-class model: 1,043 GiB vs 133 GiB vs 36.7 GiB. The QLoRA paper's headline claim, fine-tuning a 65-billion-parameter model on a single 48 GB GPU, is consistent with that last row once activations are added. Explore other sizes in the lab.</p>`},
    {lab:'ftmem'},
    {h:'Going deeper: libraries, serving and other PEFT methods', html:R`
      <p>The usual toolchain is Hugging Face <b>PEFT</b> (the adapter implementations), <b>bitsandbytes</b> (4-bit and 8-bit kernels), <b>TRL</b> (trainers) and wrappers such as <b>Unsloth</b>, which focus on speed and memory. A QLoRA setup looks like this (API snippet, not run here):</p>
      ~~~python
import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

bnb = BitsAndBytesConfig(
    load_in_4bit=True,                      # store frozen base weights in 4 bits
    bnb_4bit_quant_type="nf4",              # NormalFloat4
    bnb_4bit_use_double_quant=True,         # quantise the scale constants too
    bnb_4bit_compute_dtype=torch.bfloat16,  # do the maths in 16-bit
)
trainer = SFTTrainer(
    model="some-org/some-7b-model",
    args=SFTConfig(output_dir="qlora-out", learning_rate=2e-4, model_init_kwargs={"quantization_config": bnb}),
    train_dataset=my_dataset,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
trainer.model.save_pretrained("my-adapter")      # saves only the adapter (tens of MB)
~~~
      <ul>
        <li><b>Other PEFT families.</b> <em>Adapters</em> (small bottleneck layers inserted between existing ones), <em>prefix/prompt tuning</em> (learned vectors prepended to the input), and LoRA variants (DoRA, rank-adaptive and quantisation-aware versions). LoRA dominates in practice because it can be merged into the weights and adds no inference cost.</li>
        <li><b>Serving many adapters.</b> Inference servers can keep one base model in GPU memory and apply a different small adapter per request, batching requests that use different adapters together. Check the specific server's current support before relying on it.</li>
        <li><b>Versioning.</b> An adapter only works with the exact base model it was trained on. Record the base model version, tokenizer and chat template next to every adapter.</li>
        <li><b>Training stability.</b> If a LoRA run diverges, lower the learning rate, check that the chat template and loss masking are right, and confirm the data is clean; these causes are far more common than rank settings.</li>
      </ul>`},
   ],
   terms:[
    ['PEFT','Parameter-efficient fine-tuning: train few parameters, freeze the rest.'],
    ['LoRA','Low-rank adaptation: learn W = W₀ + (α/r)·B·A with small B and A.'],
    ['Rank r','Inner size of the B·A product; limits how complex the update can be.'],
    ['Alpha α','Scales the update by α/r.'],
    ['Adapter','The small set of trained LoRA matrices; separate from the base model.'],
    ['Merging','Adding the adapter into the base weights to get one ordinary model.'],
    ['QLoRA','LoRA training on top of a frozen 4-bit-quantised base model.'],
    ['NF4','A 4-bit data type with levels placed for bell-shaped weights.'],
    ['Optimiser state','Extra per-parameter values (Adam averages) kept during training.'],
    ['Activations','Intermediate results saved for the backward pass; their size grows with batch and sequence length.']],
   takeaways:[
    'Full fine-tuning costs about 16 bytes per parameter in weights, gradients and optimiser state, plus activations.',
    'LoRA freezes W₀ and learns two thin matrices B (m×r) and A (r×n), training r(m+n) numbers instead of mn; B starts at zero so the model starts unchanged.',
    'Adapters can be merged for zero extra latency or kept separate to share one base model across many tasks.',
    'QLoRA keeps the frozen base in 4 bits, cutting a 7B-class model from about 100 GiB to under 4 GiB of weights, gradients and optimiser state.'],
   links:[['LoRA paper (Hu et al., 2021)','https://arxiv.org/abs/2106.09685'],['QLoRA paper (Dettmers et al., 2023)','https://arxiv.org/abs/2305.14314'],['Hugging Face PEFT documentation','https://huggingface.co/docs/peft/index'],['LoRA Learns Less and Forgets Less','https://arxiv.org/abs/2405.09673'],['Unsloth documentation','https://docs.unsloth.ai/']],
   check:[
    [R`Count the LoRA parameters for one $4096\times11008$ matrix at rank 8, and the saving versus training the full matrix.`, R`<p>Full matrix: $4096\times11008=45{,}088{,}768$. LoRA: $B$ is $4096\times8$ and $A$ is $8\times11008$, so $8\times(4096+11008)=8\times15104=120{,}832$. Ratio $=45{,}088{,}768/120{,}832\approx373$ times fewer trainable numbers.</p>`],
    [R`Estimate weights + gradients + optimiser memory for fully fine-tuning a 13-billion-parameter model at 16 bytes per parameter, and the base-weight memory for QLoRA at 4.127 bits per weight.`, R`<p>Full fine-tuning: $13\times10^9\times16=208\times10^9$ bytes $=193.7$ GiB (dividing by $2^{30}$). QLoRA base weights: $13\times10^9\times4.127/8=6.71\times10^9$ bytes $=6.25$ GiB, plus a small adapter and its optimiser state and activations. Full fine-tuning needs a multi-GPU machine; QLoRA fits on one consumer-class GPU for modest batch sizes.</p>`],
    [R`Why is $B$ initialised to zero and $A$ to random numbers, rather than both random?`, R`<p>With $B=0$ the product $BA$ is exactly 0, so at step 0 the adapted model equals the original: training starts from a known-good point and cannot begin by damaging the model. $A$ must be random (not zero) so that gradients reach $B$: the gradient for $B$ involves $A$, and if both were zero neither would ever move. Once $B$ becomes nonzero, $A$ also receives gradients.</p>`],
    [R`With $r=16$ and $\alpha=32$, what is the scaling on the adapter output? What if you change to $r=32$ but keep $\alpha=32$?`, R`<p>The multiplier is $\alpha/r$: $32/16=2$. With $r=32$ and $\alpha=32$ it is $1$, so the update is applied at half the strength. Keeping $\alpha/r$ constant when changing the rank (for example $\alpha=2r$) keeps the effective strength comparable.</p>`],
    [R`Why does merging an adapter into the weights add no inference cost, while an unmerged adapter does?`, R`<p>Merged: the layer computes a single matrix product with $W=W_0+\tfrac{\alpha}{r}BA$, exactly as in the original model. Unmerged: it computes $W_0x$ plus a second, smaller path $\tfrac{\alpha}{r}B(Ax)$ and adds them, which costs an extra (small) amount of arithmetic and an extra kernel call. The unmerged form is chosen deliberately when many adapters must be swapped on one base model.</p>`]]},
  {id:'quant', title:'Quantization: GGUF, GPTQ, AWQ and FP8',
   hook:'A weight stored in 16 bits is mostly overkill. Storing it in 8 or 4 bits makes a model two to four times smaller and faster to serve, usually with a small loss in quality, if you round carefully.',
   blocks:[
    {h:'Why quantize: memory and bandwidth', html:R`
      <p><b>Quantization</b> stores numbers with fewer bits. A <b>bit</b> is one binary digit; a 16-bit weight takes 2 bytes, a 4-bit weight half a byte. Two costs shrink at once:</p>
      <ul>
        <li><b>Memory.</b> A model must fit on the device. Weights take <em>parameters × bits ÷ 8</em> bytes.</li>
        <li><b>Speed.</b> Generating one token requires reading (roughly) every weight once from memory. For a single request, the GPU spends most of its time waiting for that data (the step is <b>memory-bandwidth bound</b>), so fewer bytes means more tokens per second.</li>
      </ul>
      <p>The arithmetic below uses an <em>assumed</em> 1 TB/s of memory bandwidth just to show the proportionality (real figures depend on the hardware and software, and large batches shift the bottleneck toward compute):</p>
~~~python
# Decoding one token reads (roughly) every weight once, so memory bandwidth caps tokens per second for ONE request.
bandwidth = 1.0e12                          # bytes/second: an assumed 1 TB/s accelerator, for illustration
params = 6.74e9
for name, bits in (("16-bit", 16), ("8-bit", 8), ("4.5-bit", 4.5)):
    bytes_per_token = params * bits / 8
    print(f"{name:>8}: {bytes_per_token / 1e9:5.2f} GB read per token -> at most {bandwidth / bytes_per_token:6.1f} tokens/s")
~~~
~~~out
  16-bit: 13.48 GB read per token -> at most   74.2 tokens/s
   8-bit:  6.74 GB read per token -> at most  148.4 tokens/s
 4.5-bit:  3.79 GB read per token -> at most  263.8 tokens/s
~~~
      <p>A 7B model at 16 bits moves 13.5 GB per token (at most 74 tokens/s at that bandwidth); at 4.5 bits it moves 3.8 GB (up to about 264 tokens/s). The "4.5" is not a typo; the next sections explain why 4-bit schemes really cost slightly more than 4 bits.</p>`},
    {h:'Number formats in one table', html:R`
      <p>A floating-point number is stored as <b>sign</b> (1 bit), <b>exponent</b> (sets the scale: how many powers of two) and <b>mantissa</b> (the digits). More exponent bits give a wider range; more mantissa bits give finer precision within it. Integers have evenly spaced levels instead. The code prints the layouts and rounds a few values to 8-bit floats, and also does the memory arithmetic used in the rest of this section:</p>
~~~python
import numpy as np
import ml_dtypes                                              # pip install ml_dtypes (reference implementations of FP8)

GiB = 2**30
print("Weight memory (GiB) = parameters x bits / 8 / 2^30")
print(f"{'model':<8}" + "".join(f"{b:>10}" for b in ("16-bit", "8-bit", "4-bit", "4.5-bit")))
for name, P in (("7B", 6.74e9), ("13B", 13.0e9), ("70B", 70e9)):
    print(f"{name:<8}" + "".join(f"{P * b / 8 / GiB:>10.1f}" for b in (16, 8, 4, 4.5)))

# KV cache: 2 (K and V) x layers x KV heads x head_dim x bytes, for every token of every sequence
def kv_gib(layers, kv_heads, head_dim, tokens, batch=1, bytes_=2):
    return 2 * layers * kv_heads * head_dim * bytes_ * tokens * batch / GiB
print("\nKV cache, 16-bit:")
print(f"  7B, 32 layers, 32 KV heads x 128, 4,096 tokens, batch 1 : {kv_gib(32, 32, 128, 4096):.2f} GiB")
print(f"  8B, 32 layers,  8 KV heads x 128, 8,192 tokens, batch 16: {kv_gib(32, 8, 128, 8192, 16):.2f} GiB")

# 4.5 bits per weight: 4-bit integers + one fp16 scale shared by every 32 weights
print(f"\nGGUF Q4_0-style block: 32 x 4 bits + 16-bit scale = {32 * 4 + 16} bits per 32 weights = {(32 * 4 + 16) / 32} bits/weight")

# Bit layouts: sign + exponent + mantissa
for name, dt in (("float32", np.float32), ("float16", np.float16), ("bfloat16", ml_dtypes.bfloat16),
                 ("FP8 E4M3", ml_dtypes.float8_e4m3fn), ("FP8 E5M2", ml_dtypes.float8_e5m2)):
    fi = ml_dtypes.finfo(dt)
    print(f"{name:>9}: {fi.bits:>2} bits = 1 sign + {fi.nexp} exponent + {fi.nmant} mantissa   largest value {float(fi.max):.6g}")

# FP8: the two standard layouts
for name, dt in (("E4M3 (4 exponent, 3 mantissa bits)", ml_dtypes.float8_e4m3fn), ("E5M2 (5 exponent, 2 mantissa bits)", ml_dtypes.float8_e5m2)):
    fi = ml_dtypes.finfo(dt)
    print(f"\nFP8 {name}: max {float(fi.max):g}, smallest normal {float(fi.smallest_normal):g}, 256 bit patterns")
x = np.array([0.1, 1.0, 3.14159, 100.0, 300.0], dtype=np.float32)
print("\nvalue -> FP8 E4M3 -> back:")
for v, q in zip(x, x.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)):
    print(f"  {v:>9.5f} -> {q:>9.5f}   (relative error {abs(q - v) / v:.2%})")
~~~
~~~out
Weight memory (GiB) = parameters x bits / 8 / 2^30
model       16-bit     8-bit     4-bit   4.5-bit
7B            12.6       6.3       3.1       3.5
13B           24.2      12.1       6.1       6.8
70B          130.4      65.2      32.6      36.7

KV cache, 16-bit:
  7B, 32 layers, 32 KV heads x 128, 4,096 tokens, batch 1 : 2.00 GiB
  8B, 32 layers,  8 KV heads x 128, 8,192 tokens, batch 16: 16.00 GiB

GGUF Q4_0-style block: 32 x 4 bits + 16-bit scale = 144 bits per 32 weights = 4.5 bits/weight
  float32: 32 bits = 1 sign + 8 exponent + 23 mantissa   largest value 3.40282e+38
  float16: 16 bits = 1 sign + 5 exponent + 10 mantissa   largest value 65504
 bfloat16: 16 bits = 1 sign + 8 exponent + 7 mantissa   largest value 3.38953e+38
 FP8 E4M3:  8 bits = 1 sign + 4 exponent + 3 mantissa   largest value 448
 FP8 E5M2:  8 bits = 1 sign + 5 exponent + 2 mantissa   largest value 57344

FP8 E4M3 (4 exponent, 3 mantissa bits): max 448, smallest normal 0.015625, 256 bit patterns

FP8 E5M2 (5 exponent, 2 mantissa bits): max 57344, smallest normal 6.10352e-05, 256 bit patterns

value -> FP8 E4M3 -> back:
    0.10000 ->   0.10156   (relative error 1.56%)
    1.00000 ->   1.00000   (relative error 0.00%)
    3.14159 ->   3.25000   (relative error 3.45%)
  100.00000 ->  96.00000   (relative error 4.00%)
  300.00000 -> 288.00000   (relative error 4.00%)
~~~
      <ul>
        <li><b>FP16 and BF16</b> (16 bits): the normal formats for training and serving. BF16 keeps the 8 exponent bits of 32-bit floats (huge range, coarser precision), which is why it is popular for training.</li>
        <li><b>FP8</b> (8 bits): two layouts. <b>E4M3</b> (4 exponent, 3 mantissa bits, largest value 448) has more precision; <b>E5M2</b> (largest value 57,344) has more range. Recent GPUs run matrix multiplications directly in FP8, so FP8 can speed up compute, not only save memory. Rounding to E4M3 gives roughly 2 to 4% error per value (3.14159 becomes 3.25).</li>
        <li><b>INT8 and INT4</b>: evenly spaced integer levels times a shared scale. 4-bit has only 16 levels.</li>
      </ul>
      <p>Note the KV-cache lines of the output: they preview section "memory arithmetic" below.</p>`},
    {h:'How to round a weight: scales and levels', html:R`
      <p>The simplest scheme, <b>symmetric absmax quantization</b> to $b$ bits, uses a shared <b>scale</b> $s$ so the biggest weight lands on the biggest integer:</p>
      $$s=\frac{\max|w|}{2^{\,b-1}-1},\qquad q=\operatorname{round}\!\Big(\frac{w}{s}\Big),\qquad \hat w=s\,q.$$
      <p>$q$ is the stored integer (between $-(2^{b-1}-1)$ and $2^{b-1}-1$); $\hat w$ is the <b>dequantized</b> value used when computing. The leftover $w-\hat w$ is the <b>quantization error</b>.</p>
      <p><b>Worked numbers, 4-bit.</b> Weights $[0.12,\,-0.50,\,0.31,\,0.02]$. Largest magnitude 0.50, integer limit $2^3-1=7$, so $s=0.50/7=0.0714$. Then $q=\operatorname{round}([1.68,-7,4.34,0.28])=[2,-7,4,0]$, dequantized $[0.143,-0.500,0.286,0]$, errors $[-0.023,\,0,\,+0.024,\,+0.020]$. The weight 0.02 became exactly 0 and the biggest weight is perfect, which is typical: <em>the largest values are protected, tiny ones are rounded away</em>.</p>
      <p><b>Granularity</b> decides how many weights share one scale: one per whole tensor, one per output row ("per-channel"), or one per <b>group</b> of, say, 32 or 128 consecutive weights. Smaller groups adapt to local ranges and give less error, but each scale (usually 16 bits) must be stored: a group of 32 with a 16-bit scale costs $4+16/32=4.5$ bits per weight. This is the real meaning of "4-bit" in most files.</p>
      <p><b>Outliers.</b> A few weights (and, worse, a few activation channels) in transformers are far larger than the rest. One big value stretches the scale for everything that shares it and leaves ordinary weights with few levels. The lab shows it directly: add an outlier, then shrink the group size.</p>`},
    {lab:'quant'},
    {h:'Measuring the error', html:R`
      <p>This script quantizes a million bell-shaped weights at several bit-widths, then repeats the 4-bit experiment with one huge outlier and different group sizes.</p>
~~~python
import numpy as np
rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, 2**20).astype(np.float32)       # weights of one layer: small, bell-shaped

def quantize(x, bits, group=None):
    """Symmetric 'absmax' quantisation: one scale per group; integers in [-qmax, qmax]."""
    qmax = 2 ** (bits - 1) - 1
    g = x.reshape(-1, group) if group else x.reshape(1, -1)
    scale = np.abs(g).max(1, keepdims=True) / qmax
    q = np.clip(np.round(g / scale), -qmax, qmax)
    return (q * scale).reshape(x.shape), q.astype(np.int8)

print("bits  distinct levels  RMS error   relative error")
for bits in (8, 6, 4, 3, 2):
    deq, q = quantize(w, bits)
    rms = np.sqrt(np.mean((w - deq) ** 2))
    print(f"{bits:>4}  {len(np.unique(q)):>14}  {rms:.6f}   {rms / w.std():.3%}")

# One outlier weight, 40x bigger than a typical weight, ruins a single per-tensor scale
w2 = w.copy(); w2[1234] = 0.8
print("\nwith one outlier (0.8 vs sigma 0.02), 4-bit:")
for group in (None, 1024, 128, 32):
    deq, _ = quantize(w2, 4, group)
    rms = np.sqrt(np.mean((w2 - deq) ** 2))
    bits_per_weight = 4 + (16 / group if group else 0)       # one fp16 scale per group
    print(f"  {'one scale per tensor' if group is None else f'group of {group:>4}':>22}: RMS error {rms:.6f}   storage {bits_per_weight:.2f} bits/weight")
~~~
~~~out
bits  distinct levels  RMS error   relative error
   8             235  0.000227   1.135%
   6              60  0.000931   4.652%
   4              15  0.004123   20.600%
   3               7  0.009619   48.055%
   2               3  0.019604   97.943%

with one outlier (0.8 vs sigma 0.02), 4-bit:
    one scale per tensor: RMS error 0.019869   storage 4.00 bits/weight
           group of 1024: RMS error 0.002926   storage 4.02 bits/weight
           group of  128: RMS error 0.002361   storage 4.12 bits/weight
           group of   32: RMS error 0.001945   storage 4.50 bits/weight
~~~
      <p>Each bit removed roughly doubles the error (every level spacing doubles): 1.1% of a typical weight at 8 bits, 4.7% at 6, 20.6% at 4, 48% at 3, and at 2 bits (only 3 levels) the rounded weights have lost almost everything (98%). The outlier case is the important one for practice: a single outlier of 40 typical-weight sizes lifts the per-tensor 4-bit error from 0.0041 to 0.0199 (nearly 5 times), while groups of 128 bring it back to 0.0024 and groups of 32 to 0.0019, for 0.12 or 0.5 extra bits per weight.</p>`},
    {h:'Post-training quantization: RTN, GPTQ and AWQ', html:R`
      <p>Plain rounding ("round to nearest", RTN) ignores how each weight is <em>used</em>. What matters is the error in the layer's <b>output</b> $Wx$, and that depends on the inputs $x$ (the <b>activations</b>) the weights meet. The two best-known methods run a small amount of real text through the model (the <b>calibration set</b>, typically a few hundred examples) to see typical activations, then quantize without further training (<b>post-training quantization</b>):</p>
      <ul>
        <li><b>GPTQ</b> quantizes one column of weights at a time and <em>pushes each rounding error onto the columns not yet quantized</em>, using second-order information (the Hessian of the layer's squared output error, estimated from calibration activations). Later columns absorb the mistakes of earlier ones so the layer's output stays right.</li>
        <li><b>AWQ (activation-aware weight quantization)</b> notes that a small fraction of weight channels (about 1%) matter much more because they multiply large activations. It scales those channels up before rounding (and scales the activations down by the same factor, an exact equivalence) so they lose less precision, without storing any mixed precision.</li>
        <li><b>LLM.int8()</b> takes a different route for 8-bit: it finds the few outlier feature dimensions and multiplies them in 16-bit while the rest runs in int8.</li>
      </ul>
      <p>The script builds a layer with a few large-activation channels and correlated inputs, quantizes its weights to 4 bits with groups of 64 three ways, and measures the relative error of the layer's output on fresh inputs it did not calibrate on (the AWQ scaling exponent is chosen on the calibration data):</p>
~~~python
import numpy as np
rng = np.random.default_rng(0)
out_f, in_f, group, bits = 128, 256, 64, 4
qmax = 2 ** (bits - 1) - 1

W = rng.normal(0, 0.05, (out_f, in_f))                       # a linear layer: y = X @ W.T
chan = np.ones(in_f); chan[rng.choice(in_f, 6, replace=False)] = 12.0   # a few input channels carry big activations
mix = rng.normal(size=(24, in_f))                            # real activations are strongly correlated across channels
def sample(n): return (rng.normal(size=(n, 24)) @ mix + 0.3 * rng.normal(size=(n, in_f))) * chan
X, X_test = sample(1024), sample(1024)                       # calibration set, and fresh data to judge on

def rtn(W):                                                  # round-to-nearest, one scale per (row, group of input columns)
    g = W.reshape(out_f, -1, group)
    s = np.abs(g).max(2, keepdims=True) / qmax
    return (np.clip(np.round(g / s), -qmax, qmax) * s).reshape(W.shape)

def out_err(Wq, data=X_test):                                # error measured where it matters: on the layer's OUTPUT
    return np.linalg.norm(data @ W.T - data @ Wq.T) / np.linalg.norm(data @ W.T)

print("relative error of the layer output on unseen inputs")
print(f"round-to-nearest 4-bit : relative output error {out_err(rtn(W)):.4f}")

# AWQ idea: scale up weights of high-activation channels before rounding, divide back afterwards (mathematically equivalent)
act = np.abs(X).mean(0)
alpha = min(np.linspace(0, 1, 11), key=lambda a: out_err(rtn(W * act**a) / act**a, X))   # pick alpha on calibration data
print(f"AWQ-style scaling      : relative output error {out_err(rtn(W * act**alpha) / act**alpha):.4f}   (alpha = {alpha:.1f})")

# GPTQ idea: quantise one column at a time and push each column's rounding error onto the not-yet-quantised columns
def gptq(W):
    W = W.copy(); Q = np.zeros_like(W)
    H = 2 * X.T @ X / len(X)
    H += 0.01 * np.mean(np.diag(H)) * np.eye(in_f)           # damping for numerical stability
    U = np.linalg.cholesky(np.linalg.inv(H)).T               # upper Cholesky factor of H^-1
    for j in range(in_f):
        if j % group == 0:
            s = np.abs(W[:, j:j + group]).max(1) / qmax      # scale from the (already corrected) group
        Q[:, j] = np.clip(np.round(W[:, j] / s), -qmax, qmax) * s
        err = (W[:, j] - Q[:, j]) / U[j, j]
        W[:, j + 1:] -= np.outer(err, U[j, j + 1:])
    return Q
print(f"GPTQ-style correction  : relative output error {out_err(gptq(W)):.4f}")
~~~
~~~out
relative error of the layer output on unseen inputs
round-to-nearest 4-bit : relative output error 0.1099
AWQ-style scaling      : relative output error 0.0704   (alpha = 0.3)
GPTQ-style correction  : relative output error 0.0141
~~~
      <p>Output error: RTN 0.110, AWQ-style 0.070, GPTQ-style 0.014. Same bits, much better outputs: the methods spend a little compute <em>once</em> to place the rounding error where it hurts least. (These are simplified reimplementations to show the mechanism. Production implementations add many refinements, and real gains vary with the model and bit-width.)</p>
      <div class="callout"><b>In LLMs:</b> calibration data should look like your real inputs. A model quantized with calibration on English web text can degrade more than expected on code, another language or long documents; evaluate the quantized model on <em>your</em> task, not only on a generic benchmark.</div>`},
    {h:'The formats you will meet: GGUF, GPTQ, AWQ, FP8, NF4', html:R`
      <table>
        <tr><th>Format</th><th>Bits</th><th>Typical hardware and tools</th><th>How it is made</th></tr>
        <tr><td><b>GGUF</b></td><td>2 to 8 (named like Q4_0, Q4_K_M, Q8_0)</td><td>llama.cpp, Ollama and friends; CPUs, Apple silicon, small GPUs</td><td>a single-file model format with quantized blocks; most variants use plain block rounding, the newer "K" types use finer block structures</td></tr>
        <tr><td><b>GPTQ</b></td><td>mostly 4 (also 3, 8)</td><td>GPU inference in vLLM, Transformers and others</td><td>post-training, calibration data, error compensation</td></tr>
        <tr><td><b>AWQ</b></td><td>4</td><td>GPU inference, similar tools</td><td>post-training, calibration data, activation-aware scaling</td></tr>
        <tr><td><b>FP8</b></td><td>8</td><td>recent datacentre GPUs with FP8 units</td><td>per-tensor or per-block scales; weights and activations; commonly reported as close to lossless</td></tr>
        <tr><td><b>NF4 (bitsandbytes)</b></td><td>4 (+scales)</td><td>QLoRA fine-tuning, quick loading in Transformers</td><td>no calibration set; used mainly for training</td></tr>
      </table>
      <p>A GGUF block of type <b>Q4_0</b> holds 32 weights as one 16-bit scale and 32 4-bit integers: $16+32\times4=144$ bits for 32 weights, exactly $4.5$ bits per weight (checked in the code above; the block layout is defined in llama.cpp's source). <b>Q8_0</b> similarly costs 8.5 bits per weight. When someone says "a 4-bit model" the file really costs 4.5 to 5 bits per weight once scales and any higher-precision layers are included.</p>
      <p><b>Rules of thumb</b> that are commonly reported (always verify on your task): 8-bit is almost indistinguishable from 16-bit; 4-bit costs a small but measurable quality drop that is milder for larger models; below 4 bits quality degrades quickly unless special techniques are used; quantizing the <b>KV cache</b> (activations kept during generation) is a separate decision from quantizing weights.</p>`},
    {h:'Memory arithmetic and the KV cache', html:R`
      <p>Weights are not the whole story when serving. The <b>KV cache</b> stores the keys and values of every previous token at every layer so they need not be recomputed (topic 4). Its size is</p>
      $$\text{KV bytes}=2\times\text{layers}\times(\text{KV heads}\times\text{head size})\times\text{bytes per value}\times\text{tokens}\times\text{requests}.$$
      <p>From the output above: a 7B-class model with 32 layers and 32 KV heads of size 128 stores $2\times32\times4096\times2=524{,}288$ bytes (512 KiB) <em>per token</em>: 2.00 GiB for one 4,096-token request. A model with grouped-query attention (only 8 KV heads) needs a quarter as much per token, but 16 concurrent 8,192-token requests still need 16.00 GiB. Weights are paid once; the KV cache is paid per request and per token, so at long context or high concurrency it can exceed the weights. Try it:</p>`},
    {lab:'memcalc'},
    {h:'Going deeper: why outliers exist, and where quantization stops being free', html:R`
      <ul>
        <li><b>Why outliers.</b> The LLM.int8() work found highly systematic "emergent" outlier features in large transformers: a few hidden dimensions take very large values and dominate attention and predictions. Their size is what makes naive 8-bit quantization of <em>activations</em> hard, and is why weight-only methods (GPTQ, AWQ) are far easier than also quantizing activations.</li>
        <li><b>Weight-only vs weights-and-activations.</b> Weight-only schemes (W4A16: 4-bit weights, 16-bit activations) save memory and bandwidth. Schemes that also quantize activations (W8A8, FP8) can use faster low-precision matrix units, but need more care.</li>
        <li><b>Quantization-aware training (QAT).</b> Simulating rounding during training lets the model adapt to it; more accurate at very low bit-widths, but requires a training run.</li>
        <li><b>Quantization vs distillation vs a smaller model.</b> Given a fixed memory budget, a larger model quantized to 4 to 5 bits often beats a smaller 16-bit model (verify on your task), which is why quantizing a bigger model is often the better use of memory. Distillation (next section) instead <em>trains</em> a smaller model; the two combine.</li>
        <li><b>Quality checks.</b> Compare perplexity (how surprised the model is by held-out text) between the original and quantized model as a quick smoke test, then run your real evaluation. Watch long-context and rare-language behaviour, where degradation tends to appear first.</li>
        <li><b>Practical command.</b> With llama.cpp, quantizing a GGUF model is one command of the form <code>llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M</code> (tool and type names evolve; read the current README).</li>
      </ul>`},
   ],
   terms:[
    ['Quantization','Storing numbers with fewer bits.'],
    ['Scale','The shared multiplier that maps integers back to real values.'],
    ['Group size','How many weights share one scale.'],
    ['Outlier','A value much larger than its neighbours; it stretches the scale.'],
    ['Calibration set','A small sample of real text used to measure typical activations during quantization.'],
    ['GPTQ','Post-training method that compensates each rounding error with not-yet-quantized weights.'],
    ['AWQ','Post-training method that protects the weight channels multiplied by large activations.'],
    ['GGUF','The llama.cpp file format for quantized models.'],
    ['FP8 (E4M3, E5M2)','8-bit floating-point formats; one favours precision, the other range.'],
    ['KV cache','Keys and values saved for every past token so generation does not recompute them.']],
   takeaways:[
    'Quantization saves memory (parameters × bits ÷ 8) and speed, since generating a token mostly reads the weights from memory.',
    'Absmax rounding protects the largest weights and loses small ones; each bit removed roughly doubles the error.',
    'Outliers wreck shared scales; smaller groups and methods like GPTQ and AWQ fix it at a cost of a few extra bits or a calibration pass.',
    'A "4-bit" file is really about 4.5 bits per weight; the KV cache is extra and grows with context and concurrency.'],
   links:[['GPTQ paper','https://arxiv.org/abs/2210.17323'],['AWQ paper','https://arxiv.org/abs/2306.00978'],['LLM.int8() paper','https://arxiv.org/abs/2208.07339'],['FP8 formats for deep learning','https://arxiv.org/abs/2209.05433'],['Hugging Face: quantization overview','https://huggingface.co/docs/transformers/en/quantization/overview']],
   check:[
    [R`Quantize the weights $[0.30,-0.80,0.10,0.55]$ to 4 bits with absmax scaling. Give the scale, the integers, the dequantized values and the largest error.`, R`<p>Largest magnitude 0.80, limit $2^3-1=7$, so $s=0.80/7=0.1143$. Divide: $[2.625,-7,0.875,4.8125]$; round: $q=[3,-7,1,5]$. Dequantize: $[0.343,-0.800,0.114,0.571]$. Errors: $[+0.043,0,+0.014,+0.021]$, so the largest error is 0.043 on the first weight (it landed between levels 2 and 3, nearer 3).</p>`],
    [R`How much memory do the weights of a 70-billion-parameter model need at 16 bits and at 4.5 bits per weight? Will the 4.5-bit version fit on one 48 GiB GPU with room for a KV cache?`, R`<p>16 bits: $70\times10^9\times2=140\times10^9$ bytes $=130.4$ GiB. 4.5 bits: $70\times10^9\times4.5/8=39.4\times10^9$ bytes $=36.7$ GiB. On a 48 GiB card that leaves about 11 GiB for the KV cache, activations and runtime overhead: it can fit with a modest context and batch, but not generously.</p>`],
    [R`Why does reducing the group size from the whole tensor to 32 reduce error, and what does it cost?`, R`<p>Each group's scale is set by its own largest weight. In a small group an outlier only distorts its 31 neighbours instead of the whole tensor, and ordinary groups get finer steps. The cost is storing one scale per group: with a 16-bit scale and 32 weights that is $16/32=0.5$ extra bits per weight (4.5 total at 4 bits).</p>`],
    [R`A model has 32 layers and 8 KV heads of size 128, with a 16-bit KV cache. How many bytes per token? How big is the cache for 4 requests of 16,384 tokens?`, R`<p>Per token: $2\times32\times(8\times128)\times2=131{,}072$ bytes (128 KiB). Tokens: $4\times16{,}384=65{,}536$; total $=65{,}536\times131{,}072=8.59\times10^9$ bytes $=8$ GiB. Quantizing the cache to 8 bits would halve it.</p>`],
    [R`In one sentence each: what problem does GPTQ solve, and what problem does AWQ solve?`, R`<p><b>GPTQ</b>: plain rounding makes independent errors in each weight; GPTQ rounds column by column and corrects the remaining columns for each error, using calibration activations, so the layer's <em>output</em> stays accurate. <b>AWQ</b>: weights multiplied by large activations matter far more than others; AWQ scales those channels up before rounding (and the activations down) so they keep precision, without using mixed bit-widths.</p>`]]},
  {id:'distill', title:'Distillation and synthetic data',
   hook:'A large model can be a teacher and a data factory. A small model trained on its outputs often captures much of its skill at a fraction of the serving cost, provided you filter what the teacher says and keep some real data in the mix.',
   blocks:[
    {h:'Distillation: a small student learns from a big teacher', html:R`
      <p><b>Knowledge distillation</b> trains a small <b>student</b> model to imitate a large <b>teacher</b> model. Why not just train the student on the original labels? Because the teacher's outputs carry <em>more information per example</em> than a label does, and because a teacher can label unlimited new inputs.</p>
      <div class="analogy"><b>Analogy</b> A tutor does not only tell you "the answer is cat". They say "mostly a cat, a bit like a lynx, nothing like a truck". That pattern of near-misses (sometimes called "dark knowledge") is what a bare label hides.</div>
      <p><b>Soft targets and temperature.</b> A classifier ends with <b>logits</b> (raw scores) and a softmax that turns them into probabilities. A confident teacher gives nearly one-hot probabilities, hiding the near-misses. The <b>temperature</b> $T$ divides the logits before the softmax, $p_i=\dfrac{e^{z_i/T}}{\sum_j e^{z_j/T}}$; $T=1$ is the normal softmax and larger $T$ flattens the distribution so the relative sizes of the small probabilities become visible. The classic distillation loss mixes the usual label loss with a match to the teacher's softened distribution:</p>
      $$\mathcal{L}=(1-\lambda)\,\mathrm{CE}\big(y,\,p_s\big)+\lambda\,T^{2}\,\mathrm{KL}\!\big(p_t^{(T)}\,\Vert\,p_s^{(T)}\big)$$
      <p>$\mathrm{CE}$ is cross-entropy with the true label, $p_s$ the student's probabilities, $p_t^{(T)}$ and $p_s^{(T)}$ the teacher's and student's temperature-$T$ distributions, and $\lambda$ the mixing weight. The factor $T^2$ compensates for the fact that soft-target gradients shrink roughly like $1/T^2$, keeping the two terms comparable.</p>
~~~python
import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

classes = ["cat", "lynx", "dog", "car", "truck"]
teacher_logits = [9.0, 6.5, 5.0, 0.5, 0.0]
for T in (1, 4):
    print(f"T={T}:", {c: round(float(p), 4) for c, p in zip(classes, softmax(teacher_logits, T))})

def kd_loss(student_logits, teacher_logits, hard_label, T=4.0, lam=0.5):
    """(1 - lam) * cross-entropy with the true label + lam * T^2 * KL(teacher_T || student_T)."""
    ce = -np.log(softmax(student_logits)[hard_label])
    pt, ps = softmax(teacher_logits, T), softmax(student_logits, T)
    kl = np.sum(pt * np.log(pt / ps))
    return (1 - lam) * ce + lam * T**2 * kl

print("loss, student = teacher       :", round(kd_loss(teacher_logits, teacher_logits, 0), 4))
print("loss, student = flat (zeros)  :", round(kd_loss([0, 0, 0, 0, 0], teacher_logits, 0), 4))
print("loss, confident-but-wrong     :", round(kd_loss([0, 0, 0, 9, 0], teacher_logits, 0), 4))

# why the T^2? the soft-target gradient shrinks like 1/T^2, so it is rescaled to stay comparable
z = np.array([2.0, 1.0, 0.0])
print("\nsoftmax([2,1,0]) at T=1:", np.round(softmax(z, 1), 3), "  at T=2:", np.round(softmax(z, 2), 3))
~~~
~~~out
T=1: {'cat': 0.9085, 'lynx': 0.0746, 'dog': 0.0166, 'car': 0.0002, 'truck': 0.0001}
T=4: {'cat': 0.4699, 'lynx': 0.2515, 'dog': 0.1729, 'car': 0.0561, 'truck': 0.0495}
loss, student = teacher       : 0.048
loss, student = flat (zeros)  : 3.1525
loss, confident-but-wrong     : 13.7765

softmax([2,1,0]) at T=1: [0.665 0.245 0.09 ]   at T=2: [0.506 0.307 0.186]
~~~
      <p>Teacher logits $[9,6.5,5,0.5,0]$ give 90.9% for cat, 7.5% for lynx and 0.01% for truck at $T=1$: the lynx-versus-truck similarity is there (a 665-to-1 ratio) but buried. At $T=4$ the teacher says 47% cat, 25% lynx, 17% dog, 5.6% car, 5.0% truck, so a student can now see that dog and lynx are closer to cat than car and truck are. The loss is 0.048 when the student matches the teacher, 3.15 for a student that knows nothing, and 13.8 for a student that is confidently wrong.</p>`},
    {lab:'distill'},
    {h:'What distillation really buys: an experiment', html:R`
      <p>A teacher (a 128-128 neural network) is trained on 8×8-pixel images of handwritten digits. A much simpler student (a linear classifier) learns from a small sample. The script compares three ways of training the student: from 80 hard labels; from the teacher's probabilities on the same 80 images; and from the teacher's probabilities on 1,197 images (the 80 plus about 1,100 <em>unlabelled</em> images that the teacher labels for free).</p>
~~~python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=600, random_state=0)
labelled = slice(0, 80)                       # we only have 80 labelled examples...
X_lab, y_lab = X_tr[labelled], y_tr[labelled]
X_unl = X_tr[80:]                             # ...but plenty of unlabelled inputs

# Teacher: a bigger network trained on ALL the labels (the "expensive" model)
teacher = MLPClassifier((128, 128), max_iter=400, random_state=0).fit(X_tr, y_tr)
print(f"teacher accuracy: {teacher.score(X_te, y_te):.3f}")

def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def train_student(X, targets, steps=1500, lr=0.5):
    """Linear softmax classifier trained on target distributions (one-hot labels or the teacher's soft probabilities)."""
    W = np.zeros((X.shape[1], 10)); b = np.zeros(10)
    for _ in range(steps):
        P = softmax(X @ W + b)
        G = (P - targets) / len(X)            # gradient of cross-entropy with soft targets
        W -= lr * X.T @ G; b -= lr * G.sum(0)
    return W, b

acc = lambda W, b: (np.argmax(X_te @ W + b, 1) == y_te).mean()

# (a) student learns from 80 hard labels only
W, b = train_student(X_lab, np.eye(10)[y_lab]); print(f"student, 80 hard labels                  : {acc(W, b):.3f}")

# (b) student imitates the teacher's probabilities on the same 80 inputs
logits = lambda X_: teacher.predict_log_proba(X_)             # teacher log-probabilities (stand-in for logits)
W, b = train_student(X_lab, softmax(logits(X_lab), T=1.0)); print(f"student, 80 teacher soft labels          : {acc(W, b):.3f}")

# (c) ...and the teacher can label as many unlabelled inputs as we like
X_big = np.vstack([X_lab, X_unl])
W, b = train_student(X_big, softmax(logits(X_big), T=1.0)); print(f"student, {len(X_big)} teacher-labelled inputs     : {acc(W, b):.3f}")

# (d) what a soft label contains, for one test digit: temperature T spreads the teacher's belief over the wrong classes
z = logits(X_te[:1])
print(f"\ntrue label {y_te[0]}; teacher probabilities (columns = digits 0-9)")
for T in (1, 4, 10):
    print(f"  T={T:<2}", np.round(softmax(z, T)[0], 3))
~~~
~~~out
teacher accuracy: 0.977
student, 80 hard labels                  : 0.880
student, 80 teacher soft labels          : 0.883
student, 1197 teacher-labelled inputs     : 0.962

true label 2; teacher probabilities (columns = digits 0-9)
  T=1  [0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
  T=4  [0.002 0.003 0.961 0.015 0.    0.004 0.    0.007 0.004 0.003]
  T=10 [0.047 0.052 0.518 0.098 0.018 0.058 0.023 0.071 0.06  0.054]
~~~
      <p>An honest reading of the numbers: soft labels on the <em>same</em> 80 examples barely help (0.883 vs 0.880), because this teacher is so confident that at $T=1$ its probabilities are almost one-hot. The large gain, 0.880 → 0.962 (against a teacher at 0.977), comes from the teacher <b>labelling many more inputs</b> than the original labelled set. Raising the temperature shows what else the teacher believes: for the first test digit the right class keeps 96% at $T=4$ and 52% at $T=10$, with the rest spread over the wrong digits, which is the extra information soft labels can carry.</p>
      <div class="callout"><b>In LLMs:</b> most LLM "distillation" is <b>sequence-level</b>: the teacher generates complete answers (for prompts you supply or it invents) and you fine-tune the student on them with ordinary SFT, rather than matching full next-token distributions. It is simple, works through an API that only returns text, and is how many small instruction models and the smaller reasoning models were produced. The DeepSeek-R1 report, for example, notes that its reasoning patterns can be used to guide and enhance smaller models.</div>`},
    {h:'Synthetic data: generate, filter, train', html:R`
      <p><b>Synthetic data</b> is training data written by a model instead of by people. A good pipeline has three stages, and the middle one decides whether it works:</p>
      <ol>
        <li><b>Generate.</b> Ask a strong model for prompts (or give it seed tasks, as in Self-Instruct, and have it write variations) and for answers. Sample several answers per prompt.</li>
        <li><b>Filter.</b> Keep only outputs that pass a check: a verifier (unit tests, exact match), a judge model with a rubric, rule-based filters (format, length, language), and de-duplication. This is <b>rejection sampling</b> when the check is a verifier.</li>
        <li><b>Train.</b> SFT (or preference tuning on kept-versus-rejected pairs) on the filtered set, and evaluate on <em>real</em> held-out data.</li>
      </ol>
      <p>The toy below uses a <b>fake teacher</b> (a function that is right 60% of the time; no model is called) and an exact verifier for arithmetic. It shows how filtering turns a noisy generator into clean training data, and what it costs:</p>
~~~python
import random, re
random.seed(0)

# A FAKE "teacher model": right 60% of the time, otherwise a plausible wrong answer. (No API call, no real model.)
def fake_teacher(a, b):
    return a * b if random.random() < 0.6 else a * b + random.choice([-10, -1, 1, 10])

def verifier(a, b, answer):                  # the checker: here exact arithmetic; in real life unit tests, a judge model, a schema...
    return answer == a * b

def normalise(text):
    return re.sub(r"\s+", " ", text.lower()).strip()

# 1. generate: ask for a few attempts per prompt
prompts = [(random.randint(2, 30), random.randint(2, 30)) for _ in range(1000)]
raw = [(a, b, fake_teacher(a, b)) for a, b in prompts for _ in range(2)]
print("raw generations         :", len(raw), f"  correct: {sum(verifier(*r) for r in raw) / len(raw):.1%}")

# 2. filter: keep only verified generations, and drop duplicates
seen, kept = set(), []
for a, b, ans in raw:
    key = normalise(f"what is {a} times {b}? {ans}")
    if verifier(a, b, ans) and key not in seen:
        seen.add(key); kept.append((a, b, ans))
print("after verify + dedupe   :", len(kept), f"  correct: {sum(verifier(*r) for r in kept) / len(kept):.1%}")
print("example training rows   :", [{"prompt": f"What is {a} times {b}?", "response": str(ans)} for a, b, ans in kept[:2]])
print(f"generations per kept row: {len(raw) / len(kept):.2f}")
~~~
~~~out
raw generations         : 2000   correct: 59.2%
after verify + dedupe   : 524   correct: 100.0%
example training rows   : [{'prompt': 'What is 29 times 14?', 'response': '406'}, {'prompt': 'What is 26 times 30?', 'response': '780'}]
generations per kept row: 3.82
~~~
      <p>The raw generations are 59.2% correct (2,000 of them). After verifying and de-duplicating, 524 unique rows remain, all correct, at 3.82 generations per kept row. Two lessons: verification is what makes synthetic data safe to train on, and de-duplication matters, because random prompts repeated themselves (there are only 841 distinct pairs of numbers between 2 and 30) and duplicates teach nothing new.</p>`},
    {h:'The caveat: model collapse', html:R`
      <p>If models are repeatedly trained on text produced by earlier models, rare things disappear. A model learns a probability distribution from a <em>finite sample</em>; a rare token or style that happens not to appear in the sample gets probability zero in the next model and can never come back. Repeated over generations, the long tail vanishes and outputs become blander and more uniform. This is the effect described in "The Curse of Recursion" (Shumailov et al.): tails of the original distribution disappear. The simulation below is the smallest version of the argument: 100 possible tokens with a Zipf-like frequency, each generation fitted to 300 samples from the previous one.</p>
~~~python
import numpy as np

V, N, GENS = 100, 300, 30
real = 1 / np.arange(1, V + 1); real /= real.sum()          # "human" text: Zipf-like, a long tail of rare tokens

def entropy_bits(p):
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())

def run(fresh_fraction, seed):
    rng = np.random.default_rng(seed)
    model = real.copy()
    history = []
    for g in range(GENS + 1):
        history.append((int((model > 0).sum()), entropy_bits(model)))
        n_fresh = int(N * fresh_fraction)
        data = np.r_[rng.choice(V, N - n_fresh, p=model),   # synthetic: sampled from the previous generation
                     rng.choice(V, n_fresh, p=real)]        # fresh human data
        model = np.bincount(data, minlength=V) / N          # "train": the new model is the empirical distribution
    return history

print(f"real distribution: {V} tokens, entropy {entropy_bits(real):.2f} bits; each generation trains on {N} samples\n")
print("generation | tokens still possible (of 100) / entropy in bits, mean of 50 runs")
print("           |   0% fresh data        20% fresh data")
H0 = np.mean([run(0.0, s) for s in range(50)], 0)
H2 = np.mean([run(0.2, s) for s in range(50)], 0)
for g in (0, 1, 2, 5, 10, 20, 30):
    print(f"{g:>10} | {H0[g, 0]:6.1f} / {H0[g, 1]:5.2f}       {H2[g, 0]:6.1f} / {H2[g, 1]:5.2f}")
~~~
~~~out
real distribution: 100 tokens, entropy 5.31 bits; each generation trains on 300 samples

generation | tokens still possible (of 100) / entropy in bits, mean of 50 runs
           |   0% fresh data        20% fresh data
         0 |  100.0 /  5.31        100.0 /  5.31
         1 |   72.0 /  5.05         72.0 /  5.05
         2 |   58.5 /  4.87         63.1 /  4.93
         5 |   40.3 /  4.47         58.3 /  4.83
        10 |   27.6 /  4.05         56.8 /  4.79
        20 |   17.6 /  3.47         55.4 /  4.77
        30 |   13.1 /  3.07         56.1 /  4.77
~~~
      <p>With purely synthetic training, only 13 of the 100 tokens are still possible after 30 generations and the entropy (a measure of diversity) has dropped from 5.31 to 3.07 bits. If just 20% of each generation's data is fresh real data, the model stabilises near 56 tokens and 4.77 bits: not perfect (a finite sample always loses the rarest items), but no longer collapsing. Move the sliders to see that a larger sample per generation slows the loss too.</p>`},
    {lab:'collapse'},
    {h:'Going deeper: using synthetic data responsibly', html:R`
      <ul>
        <li><b>Accumulate, do not replace.</b> A follow-up study ("Is Model Collapse Inevitable?") reports that collapse occurs when each generation's synthetic data <em>replaces</em> the old data, but is avoided when synthetic data accumulates alongside the original real data. In practice: keep your real data, add synthetic data on top, and track diversity.</li>
        <li><b>The teacher sets the ceiling, and its mistakes.</b> A student trained on teacher outputs inherits its errors and biases and rarely exceeds it, except where a verifier filters the outputs (then it can exceed the teacher's average, since only the right samples are kept).</li>
        <li><b>Diversity.</b> Sample at a higher temperature, vary the prompts, and measure coverage; a synthetic set of a million near-duplicates is worth a few hundred real examples.</li>
        <li><b>Contamination.</b> If your generator saw your evaluation questions, synthetic variants can leak them into training and inflate your scores. Decontaminate against the test set.</li>
        <li><b>Licences and terms.</b> The terms of some model APIs and the licences of some open models restrict using their outputs to train other models. Check the terms of the specific teacher before building a pipeline on it.</li>
        <li><b>Evaluate the student on the task, not on agreement with the teacher.</b> The goal is accuracy on your real inputs at lower cost, not imitation for its own sake.</li>
        <li><b>Cost-benefit.</b> Distillation pays when you have high volume on a narrow task: a small student serves it at a small fraction of the teacher's cost (see the break-even calculation in the next section).</li>
      </ul>`},
   ],
   terms:[
    ['Teacher / student','The large model being imitated / the small model doing the imitating.'],
    ['Logits','Raw model scores before softmax.'],
    ['Temperature T','Divides logits before softmax; higher T gives a flatter distribution.'],
    ['Soft label','A full probability distribution from the teacher instead of a single class.'],
    ['Dark knowledge','The information in the small probabilities of wrong classes.'],
    ['Sequence-level distillation','Train the student with SFT on complete answers written by the teacher.'],
    ['Synthetic data','Training data written by a model rather than by people.'],
    ['Rejection sampling','Generate many candidates and keep only those that pass a check.'],
    ['Model collapse','Loss of diversity (especially rare items) when models train on their own outputs.']],
   takeaways:[
    'Distillation trains a small student on a teacher\'s outputs; soft probabilities carry the similarity structure that hard labels hide.',
    'In LLMs it is mostly SFT on teacher-written answers, and its biggest lever is that a teacher can create unlimited training data.',
    'Verification and de-duplication are what make synthetic data safe and useful.',
    'Training on your own outputs loses rare cases; keep real data and accumulate rather than replace.'],
   links:[['Distilling the knowledge in a neural network (Hinton et al.)','https://arxiv.org/abs/1503.02531'],['Self-Instruct','https://arxiv.org/abs/2212.10560'],['The Curse of Recursion: training on generated data makes models forget','https://arxiv.org/abs/2305.17493'],['Is model collapse inevitable? Accumulating real and synthetic data','https://arxiv.org/abs/2404.01413'],['DistilBERT','https://arxiv.org/abs/1910.01108']],
   check:[
    [R`Compute softmax of logits $[2,1,0]$ at $T=1$ and at $T=2$. What does the higher temperature do?`, R`<p>$T=1$: $e^2=7.389$, $e^1=2.718$, $e^0=1$; sum $=11.107$; probabilities $[0.665,0.245,0.090]$ (matches the code). $T=2$: logits become $[1,0.5,0]$, so $e^1=2.718$, $e^{0.5}=1.649$, $e^0=1$; sum $=5.367$; probabilities $[0.506,0.307,0.186]$. Higher temperature flattens the distribution: the top class falls from 0.665 to 0.506 and the small ones rise, exposing their relative sizes.</p>`],
    [R`Why is the distillation term multiplied by $T^2$?`, R`<p>Dividing logits by $T$ shrinks the softmax's sensitivity: gradients of the softened loss with respect to the logits scale like $1/T^2$. Multiplying the soft-target term by $T^2$ restores its size so that it stays comparable to the hard-label term as $T$ changes.</p>`],
    [R`Your fake-teacher pipeline is right 60% of the time and you want 600 verified training rows. How many generations do you need (ignoring duplicates), and what is the cost per kept row if each generation costs 0.002 dollars?`, R`<p>Each generation passes the verifier with probability 0.6, so you need $600/0.6=1{,}000$ generations. Cost per kept row $=0.002/0.6=0.0033$ dollars, i.e. $1/p$ generations per kept row. With a teacher that is right only 20% of the time, cost per kept row would be 5 generations (0.01 dollars).</p>`],
    [R`In the collapse simulation, why does mixing in 20% fresh real data stop the decline?`, R`<p>Collapse comes from losing rare tokens because a finite synthetic sample misses them. Fresh real data re-introduces those rare tokens in proportion to their true frequency each generation, so tokens that were dropped can come back and the model cannot drift away from the real distribution indefinitely. The loss per generation is balanced by the recovery per generation, giving a stable level (about 56 tokens) instead of a steady decline.</p>`],
    [R`When is synthetic data a bad idea?`, R`<p>When there is no reliable filter and the teacher is often wrong (you are training on noise); when the evaluation set may have leaked into the generator (inflated scores); when diversity matters and you replace rather than add to real data (collapse); and when the teacher's terms forbid it. Also when real labelled data of high quality is cheap enough that the synthetic set adds little.</p>`]]},
  {id:'decide', title:'When to fine-tune, when to prompt, when to retrieve',
   hook:'Most problems that look like "the model needs training" are really "the model needs better instructions" or "the model needs the right document". Fine-tuning is the powerful, expensive third option, worth it for a specific list of reasons.',
   blocks:[
    {h:'The common misconception: fine-tuning is how you add knowledge', html:R`
      <p>It sounds natural: "we have 5,000 pages of company documents, so let us train the model on them". It rarely works as hoped. A model's weights hold knowledge diffusely, smeared over billions of numbers; a few passes of fine-tuning do not file facts neatly. Evidence from controlled studies:</p>
      <ul>
        <li>When models are fine-tuned on facts they did not know, those examples are learned <em>more slowly</em> than examples consistent with existing knowledge, and once learned they <em>increase</em> the model's tendency to hallucinate (Gekhman et al., 2024). The authors conclude that models mostly acquire facts in pretraining, and fine-tuning teaches them to <em>use</em> that knowledge.</li>
        <li>Comparing knowledge injection methods, retrieval-augmented generation consistently outperformed unsupervised fine-tuning, both for knowledge the model had seen and for entirely new knowledge; models struggled to learn new facts by fine-tuning, though showing many variations of the same fact helped (Ovadia et al., 2023).</li>
      </ul>
      <p>Even when a fine-tuned model does recall a fact, you cannot show where it came from, cannot apply per-user permissions, cannot update it without retraining, and cannot reliably <em>delete</em> it. Retrieval has none of those problems: the fact lives in a document store, is placed in the prompt at question time, and can be cited, filtered, edited and removed instantly.</p>
      <div class="callout"><b>In LLMs:</b> a good test sentence. <em>Is my problem that the model does not know something, or that it does not behave the way I need?</em> Missing or changing facts → retrieval (topic 7). Wrong behaviour that clear instructions and examples cannot fix → fine-tuning.</div>`},
    {h:'Three levers and what each changes', html:R`
      <table>
        <tr><th></th><th>Prompting</th><th>Retrieval (RAG)</th><th>Fine-tuning (SFT, LoRA, DPO, RL)</th></tr>
        <tr><td><b>What it changes</b></td><td>the instructions and examples in context</td><td>the facts supplied in context</td><td>the model's weights, i.e. its default behaviour</td></tr>
        <tr><td><b>Best for</b></td><td>almost everything first: tasks, formats, personas</td><td>private, fresh or large knowledge; citations; per-user access</td><td>consistent style and format, narrow skills, tool-call syntax, shorter prompts, a smaller/cheaper model, safety behaviours</td></tr>
        <tr><td><b>Time to change</b></td><td>seconds</td><td>minutes (re-index a document)</td><td>hours to days (data, training, evaluation)</td></tr>
        <tr><td><b>Data needed</b></td><td>a few examples</td><td>your documents</td><td>hundreds to thousands of good examples (preference pairs for DPO; prompts plus a checker for RL)</td></tr>
        <tr><td><b>Run cost</b></td><td>longer prompts cost more tokens on every call</td><td>retrieval step plus a longer prompt</td><td>one-off training cost; shorter prompts and smaller models can lower per-call cost</td></tr>
        <tr><td><b>Typical failure</b></td><td>unreliable on edge cases; prompt grows unwieldy</td><td>retrieves the wrong passage; model ignores or misreads it</td><td>learned the style but not the facts; regressions elsewhere; stale when the base model changes</td></tr>
      </table>
      <p>They combine: a fine-tuned small model for format and tone, called with retrieved documents and a short prompt, is a very common production design.</p>`},
    {h:'The order to try things', html:R`
      <div class="flow">
        <div class="st"><b>0 · Measure</b>100+ real cases with a scoring rule</div><i>→</i>
        <div class="st"><b>1 · Prompt</b>clear instructions, examples, output schema</div><i>→</i>
        <div class="st"><b>2 · Retrieve</b>if facts are missing or change</div><i>→</i>
        <div class="st"><b>3 · Fine-tune</b>SFT with LoRA when behaviour, cost or latency demands it</div><i>→</i>
        <div class="st"><b>4 · Tune preferences / RL</b>for tone, safety, or checkable reasoning</div>
      </div>
      <p><b>Step 0 is not optional.</b> Without a fixed evaluation set and a scoring rule you cannot tell whether any change helped. Prompting and retrieval are cheap to try and to revert; fine-tuning is the step where the cost of being wrong is highest, so it should be justified by a <em>measured</em> gap that a good prompt did not close. The lab encodes these rules. Tick what applies to a project and see the suggested order.</p>`},
    {lab:'decide'},
    {kind:'example', h:'Cost arithmetic: when does fine-tuning pay for itself?', html:R`
      <p>Assume a narrow task (for example ticket classification) served at volume. Option A: a large model with a long prompt (instructions plus a dozen examples, 1,800 input tokens, 60 output tokens). Option B: a small fine-tuned model with a short prompt (200 input tokens). The prices below are <b>assumptions for the arithmetic</b>; substitute your provider's current prices and your measured token counts.</p>
~~~python
# All prices are ASSUMPTIONS for the arithmetic (USD per million tokens); plug in your provider's real numbers.
def cost_per_request(in_tokens, out_tokens, price_in, price_out):
    return (in_tokens * price_in + out_tokens * price_out) / 1e6

# A: large model + long prompt (instructions + 12 few-shot examples)
a = cost_per_request(in_tokens=1800, out_tokens=60, price_in=3.00, price_out=15.00)
# B: small tuned model, short prompt (the behaviour now lives in the weights)
b = cost_per_request(in_tokens=200,  out_tokens=60, price_in=0.20, price_out=0.60)
one_time = 400.0          # labelling + GPU hours + evaluation work, in USD (assumed)

print(f"prompted large model : USD {a:.5f} per request")
print(f"tuned small model    : USD {b:.5f} per request")
saving = a - b
print(f"saving per request   : USD {saving:.5f}")
print(f"break-even           : {one_time / saving:,.0f} requests")
for per_day in (500, 5_000, 50_000):
    print(f"  at {per_day:>6,} requests/day -> pays back in {one_time / saving / per_day:6.1f} days")
~~~
~~~out
prompted large model : USD 0.00630 per request
tuned small model    : USD 0.00008 per request
saving per request   : USD 0.00622
break-even           : 64,267 requests
  at    500 requests/day -> pays back in  128.5 days
  at  5,000 requests/day -> pays back in   12.9 days
  at 50,000 requests/day -> pays back in    1.3 days
~~~
      <p>The prompted large model costs 0.0063 USD per request; the tuned small one costs 0.00008. If the one-off cost (labelling, GPU hours, evaluation work) is 400 USD, the saving of 0.0062 USD per request pays it back after about 64,000 requests: 129 days at 500 requests a day, 13 days at 5,000, and about a day at 50,000. At low volume the same arithmetic says <em>do not fine-tune for cost</em>; at high volume with a stable task it says the opposite. Include the hidden costs: the engineering to maintain the model, re-tuning when the task or base model changes, and the evaluation set.</p>`},
    {h:'Going deeper: data needs, hybrids and pitfalls', html:R`
      <ul>
        <li><b>How much data?</b> Rough orders of magnitude (not rules): a few examples for prompting; hundreds to a few thousand curated examples for a narrow SFT task (the project below uses 500 to 2,000); thousands of preference pairs for DPO; for RLVR, a few thousand prompts of mixed difficulty plus a reliable verifier. Quality and coverage matter more than count (section 1).</li>
        <li><b>Tune the retriever, not only the generator.</b> When RAG fails, the usual culprit is retrieval: wrong chunks, weak ranking. Fine-tuning an embedding model or a re-ranker on your own query-document pairs is often a better first investment than fine-tuning the language model.</li>
        <li><b>Continued pretraining.</b> If you need a model to be fluent in a new language or a large specialised corpus (millions of tokens of domain text), training on raw text before SFT is a different, heavier tool than anything here; it is rarely the right start.</li>
        <li><b>Regression risk.</b> Fine-tuning can degrade abilities you did not test (safety refusals, other languages, tool use). Keep a broader regression set alongside the task set and compare to the base model on both.</li>
        <li><b>Small evaluation sets are noisy.</b> With 100 test examples a measured accuracy has an uncertainty of several percentage points; compare systems on the <em>same</em> examples and look at the paired difference (the project code below shows how).</li>
        <li><b>Operations.</b> Pin the base model and chat template version, store the adapter and training data hash, and plan for the base model being deprecated. Hosted fine-tuning APIs are convenient but tie you to one provider's model and prices.</li>
        <li><b>Privacy.</b> Models can memorise training data. Do not fine-tune on data a user should not be able to see in someone else's session; use retrieval with access control for that.</li>
      </ul>`},
   ],
   terms:[
    ['Prompting','Steering behaviour with instructions and examples placed in the model\'s input.'],
    ['RAG','Retrieval-augmented generation: fetch relevant documents and include them in the prompt.'],
    ['Fine-tuning','Changing the weights with further training on your data.'],
    ['Knowledge injection','Trying to teach a model new facts; best done with retrieval, not weights.'],
    ['Break-even','The number of requests at which one-off training cost is repaid by lower per-request cost.'],
    ['Evaluation set','Fixed held-out examples with a scoring rule, used to compare systems.'],
    ['Regression','A drop in quality on something that used to work.'],
    ['Paired comparison','Comparing two systems on the same examples, so differences are not blurred by example difficulty.']],
   takeaways:[
    'Fine-tuning is a poor and risky way to add facts; retrieval is the dependable way to supply private, current or citable knowledge.',
    'Fine-tune for behaviour: stable format and style, narrow skills, shorter prompts, smaller and cheaper models, lower latency.',
    'Measure first, then prompt, then retrieve, then fine-tune; preference tuning and RL come last and need a good evaluation.',
    'Check break-even and maintenance cost: tuning only pays off with enough volume and a stable task.'],
   links:[['Does fine-tuning on new knowledge encourage hallucinations?','https://arxiv.org/abs/2405.05904'],['Fine-tuning or retrieval? Comparing knowledge injection in LLMs','https://arxiv.org/abs/2312.05934'],['Retrieval-augmented generation (Lewis et al., 2020)','https://arxiv.org/abs/2005.11401'],['Hugging Face LLM Course','https://huggingface.co/learn/llm-course'],['Unsloth fine-tuning guide','https://docs.unsloth.ai/']],
   check:[
    [R`A customer-support bot must answer from policy documents that change weekly, and cite the passage it used. Prompt, RAG or fine-tune?`, R`<p><b>RAG.</b> The need is current, citable knowledge. Re-indexing a changed document takes minutes and the answer can quote the retrieved passage; fine-tuned weights go stale, cannot cite, and may hallucinate the new policy. Prompting alone cannot hold hundreds of pages. Add a short prompt for tone.</p>`],
    [R`You must extract fields from invoices into a strict JSON schema, one million documents a day, and you have 2,000 labelled examples and an evaluation set. A large prompted model works but is expensive. What next?`, R`<p>This is a behaviour and cost problem with enough data and volume: <b>fine-tune a small model with SFT (LoRA/QLoRA)</b> on the 2,000 examples, compare it to the prompted baseline on the held-out evaluation set (accuracy, cost, latency), and compute the break-even. Keep schema validation and a fallback to the large model for low-confidence cases.</p>`],
    [R`Using the cost example: a one-off cost of 400 USD, per-request cost of 0.0063 USD (prompted) versus 0.00008 USD (tuned). How many requests until break-even, and how many days at 2,000 requests per day?`, R`<p>Saving per request $=0.0063-0.00008=0.00622$ USD. Break-even $=400/0.00622\approx64{,}300$ requests. At 2,000 per day: $64{,}300/2{,}000\approx32$ days.</p>`],
    [R`Why is "fine-tune on our documents so the model knows them" a weaker plan than retrieval, even when the model does seem to recall some facts afterwards?`, R`<p>(1) Facts not already known are learned slowly and unreliably and can increase hallucination. (2) No provenance: you cannot show the source. (3) No access control: knowledge in weights is visible to every user. (4) Updates and deletions need retraining. (5) You cannot tell which answers are recalled correctly and which are plausible inventions. Retrieval avoids each of these because the evidence is in the prompt.</p>`],
    [R`You tested a tuned model on 100 examples and it scored 85% against 71% for the prompted baseline. Why might this not be decisive, and what would you do?`, R`<p>With only 100 examples the 95% uncertainty on each accuracy is roughly ±8 points, so the intervals can overlap, and the examples vary in difficulty. Compare on the <em>same</em> examples: look at how many only one system got right, and put an interval on the paired difference (in the project code the difference was +0.14 with interval +0.02 to +0.25, positive but wide). Add more held-out examples, check for regressions on other abilities, and repeat if the gap matters to the decision.</p>`]]},
  ],
  next: R`<p>Project: <b>QLoRA-tune a small open model on one narrow task, and compare it with a prompted baseline.</b> You finish with a table of accuracy, cost and latency for both, and a decision.</p>
    <ol>
      <li><b>Pick a narrow task with clear right answers.</b> Ticket classification is ideal: input is a support message, output is one label from a fixed list (for example 10 to 77 categories). Use your own tickets or a public intent set. Write the label list and the output format first (a single label, or strict JSON).</li>
      <li><b>Split the data before anything else.</b> 500 to 2,000 training examples, plus <b>100 held-out examples you never train or prompt-tune on</b>, plus 20 unrelated prompts (general questions, another language) for a regression check. Remove duplicates and anything that appears in more than one split.</li>
      <li><b>Score a few-shot prompt baseline.</b> Write the best prompt you can (instructions, the label list, 5 to 10 examples, a required output format), run it on the 100 held-out examples, and record accuracy, tokens per request, cost per 1,000 requests (from your provider's current prices) and median and 95th-percentile latency. Do the cost arithmetic the way section 7 does.</li>
      <li><b>QLoRA-tune a small open model.</b> Use Unsloth or TRL on a free Colab GPU. Start from a 1B to 8B open instruct model, 4-bit base, LoRA $r=16$, $\alpha=32$ on all linear layers, learning rate about $2\times10^{-4}$, 1 to 3 epochs, loss on the assistant tokens only, the model's own chat template. Use the memory lab to check that it fits before you start, and watch training and validation loss: if training loss keeps falling while validation loss rises, you are overfitting, so stop earlier or add data.</li>
      <li><b>Score the tuned model on the same 100 examples.</b> Use identical prompts (a short one now), the same scoring script, and record the same cost and latency numbers (for a self-hosted model, count GPU time per request). Also run the 20 regression prompts and look at them by eye.</li>
      <li><b>Compare properly</b> with the paired analysis below, then fill in the table and write one paragraph: what improved, what regressed, where the break-even is, and whether you would ship it.</li>
      <li><b>Extend (optional).</b> Merge the adapter and export to a 4-bit GGUF to run locally with llama.cpp, and add its quality and speed to the table; or add a DPO pass on pairs built from the tuned model's mistakes; or compare against retrieval of nearest training examples as the few-shot examples (often a very strong baseline).</li>
    </ol>
    <p><b>Evaluation harness.</b> This is the comparison code, run here on simulated 0/1 results so you can see the output format; in the project, <code>prompted</code> and <code>tuned</code> hold your real per-example results (1 = correct). The paired difference is the figure to trust with only 100 examples.</p>
~~~python
import numpy as np
rng = np.random.default_rng(0)

# 100 held-out examples. correct_* = 1 if that system got the example right. (Simulated here; in the project they come from your runs.)
n = 100
hard = rng.random(n)                                   # each example has a hidden difficulty; harder ones fail more often
prompted = (rng.random(n) > 0.45 * hard + 0.10).astype(int)
tuned    = (rng.random(n) > 0.30 * hard + 0.02).astype(int)

def bootstrap_ci(x, reps=10000):
    idx = rng.integers(0, len(x), (reps, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])

for name, c in (("prompted baseline", prompted), ("tuned model", tuned)):
    lo, hi = bootstrap_ci(c)
    print(f"{name:<18} accuracy {c.mean():.2f}   95% interval [{lo:.2f}, {hi:.2f}]")

# compare on the SAME examples: look at the paired difference
diff = tuned - prompted
lo, hi = bootstrap_ci(diff)
print(f"\npaired difference (tuned - prompted): {diff.mean():+.2f}   95% interval [{lo:+.2f}, {hi:+.2f}]")
print("examples only tuned gets right :", int(((tuned == 1) & (prompted == 0)).sum()))
print("examples only prompted gets right:", int(((tuned == 0) & (prompted == 1)).sum()))
~~~
~~~out
prompted baseline  accuracy 0.71   95% interval [0.62, 0.80]
tuned model        accuracy 0.85   95% interval [0.78, 0.92]

paired difference (tuned - prompted): +0.14   95% interval [+0.02, +0.25]
examples only tuned gets right : 25
examples only prompted gets right: 11
~~~
    <table>
      <tr><th>System</th><th>Accuracy (95% interval)</th><th>Tokens per request</th><th>Cost per 1,000 requests</th><th>Median / p95 latency</th></tr>
      <tr><td>Few-shot prompt, large model</td><td>…</td><td>…</td><td>…</td><td>…</td></tr>
      <tr><td>QLoRA-tuned small model</td><td>…</td><td>…</td><td>…</td><td>…</td></tr>
    </table>
    <p><b>Done when:</b> the table is filled with measured numbers on the same 100 held-out examples, the paired difference has an interval, the regression prompts are checked, and you can state the break-even volume at which the tuned model becomes cheaper overall. If the tuned model does not beat a well-written prompt, that is a valid result: you have measured that fine-tuning was not needed.</p>
`
};
