// Topic 3 — Deep learning (Intuition mode): the same ground as the deep dive, told as a story of problems and repairs.
import D from './03-deep-learning.js';
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

const rng=seed=>{let a=(seed>>>0)||1;return()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}};
const gauss=r=>Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r());
const sel=(id,label,opts,def)=>`<label>${label} <select id="${id}">${opts.map(o=>{const[v,t]=Array.isArray(o)?o:[o,o];return`<option value="${v}"${String(v)===String(def)?' selected':''}>${t}</option>`}).join('')}</select></label>`;
const setv=(root,id,v)=>{const e=root.querySelector('#'+id);e.value=v;root.querySelector('#'+id+'v').textContent=(+v).toFixed(2).replace(/\.?0+$/,'')};
const f2=(v,d=2)=>(v<0?'−':'')+Math.abs(v).toFixed(d);

/* ================= new narrative labs ================= */
const NEW={};

/* ---- stack layers: straight line vs bend ---- */
NEW.bend={html:`<div class="lab"><h3>Lab · Stack layers: still a straight line, or does it bend?</h3><p class="hint">A tiny network takes one number <b>x</b> and returns one number <b>y</b> (the curve). Every hidden layer has 5 neurons with random weights. With <b>nothing between the layers</b>, stack as many as you like: the curve stays a straight line. Switch to <b>ReLU</b> and every extra layer adds more kinks (the <b class="c-org">orange dots</b>). Shake the weights to meet a different random network.</p><canvas></canvas>
<div class="ctl">${sel('m','between the layers',[['lin','nothing'],['relu','ReLU (the bend)']],'lin')}${slider('L','hidden layers',1,4,1,3)}<button class="ghost" id="sh">Shake the weights</button></div><div class="read"></div></div>`,
init(root,reg){
 const x=cv(root,640,290),W=x.W,H=x.H,PL=44,PR=16,PT=16,PB=28;let seed=2;
 const make=(sd,hid,relu)=>{const r=rng(sd),Ls=[];let nin=1;
  for(let l=0;l<=hid;l++){const m=l===hid?1:5,Wm=[],b=[];for(let j=0;j<m;j++){Wm.push(Array.from({length:nin},()=>gauss(r)*Math.sqrt(2/nin)));b.push(gauss(r)*.5)}Ls.push({Wm,b});nin=m}
  return v=>{let h=[v];Ls.forEach((ly,l)=>{h=ly.Wm.map((w,j)=>{let s=ly.b[j];for(let i=0;i<w.length;i++)s+=w[i]*h[i];return l<hid&&relu?Math.max(0,s):s})});return h[0]}};
 function draw(){const c=col(),relu=root.querySelector('#m').value==='relu',hid=val(root,'L'),f=make(seed,hid,relu),N=400,xs=[],ys=[];
  for(let i=0;i<N;i++){const v=-2+4*i/(N-1);xs.push(v);ys.push(f(v))}
  let lo=Math.min(...ys),hi=Math.max(...ys);if(hi-lo<1e-6){hi+=1;lo-=1}const pd=(hi-lo)*.14;lo-=pd;hi+=pd;
  const px=v=>PL+(v+2)/4*(W-PL-PR),py=v=>PT+(hi-v)/(hi-lo)*(H-PT-PB);
  x.clearRect(0,0,W,H);
  for(let v=-2;v<=2;v++){line(x,px(v),PT,px(v),H-PB,c.grid);txt(x,String(v),px(v)-4,H-10,c.mut,'11px sans-serif')}
  if(lo<0&&hi>0)line(x,PL,py(0),W-PR,py(0),c.axis,1.5);
  x.beginPath();ys.forEach((v,i)=>{i?x.lineTo(px(xs[i]),py(v)):x.moveTo(px(xs[i]),py(v))});x.strokeStyle=c.acc;x.lineWidth=3;x.stroke();
  const dx=4/(N-1),sl=[];for(let i=1;i<N;i++)sl.push((ys[i]-ys[i-1])/dx);
  const mx=Math.max(...sl.map(Math.abs)),thr=.03*(mx+.05),ks=[];let run=null;
  for(let i=1;i<sl.length;i++){if(Math.abs(sl[i]-sl[i-1])>thr){if(run&&i-run.e<=2)run.e=i;else{run={s:i,e:i};ks.push(run)}}}
  ks.forEach(k=>{const v=xs[Math.round((k.s+k.e)/2)];dot(x,px(v),py(f(v)),5.5,c.org)});
  txt(x,'x →',W-PR-30,H-10,c.mut,'11px sans-serif');txt(x,'y',PL+6,PT+12,c.mut,'11px sans-serif');
  const a=(f(1)-f(0)),b=f(0);
  read(root,`<span>${hid} hidden layer${hid>1?'s':''} · ${relu?'ReLU between them':'nothing between them'}</span>`+(relu?`<span class="c-org">kinks: ${ks.length}</span>`:`<span class="c-red">kinks: 0 — the whole stack equals one line: y = ${f2(a)}·x ${b<0?'−':'+'} ${Math.abs(b).toFixed(2)}</span>`))}
 root.querySelector('#m').onchange=draw;root.querySelector('#sh').onclick=()=>{seed+=1;draw()};
 bind(root,draw);reg(draw);draw()}};

/* ---- backprop as blame, on three knobs ---- */
NEW.blame={html:`<div class="lab"><h3>Lab · Who is to blame? Three knobs in a row</h3><p class="hint">One number goes through three knobs with a bend after the first two: <b>x → ×w₁ → tanh → ×w₂ → tanh → ×w₃ → y</b>. The score is the squared miss (y − target)². <b class="c-grn">Green</b> = values travelling forward. <b class="c-red">Red</b> = blame travelling backward: how much the score changes per unit nudge. A knob with <i>negative</i> blame should be turned <i>up</i>. Press <i>Wiggle test</i> to check every blame the slow way (nudge a knob by 0.001, re-run, measure), then <i>Nudge every knob</i> to follow the blame, and watch the score fall.</p><canvas></canvas>
<div class="ctl">${slider('w1','w₁',-2,2,.01,.8)}${slider('w2','w₂',-2,2,.01,1.2)}${slider('w3','w₃',-2,2,.01,.6)}${slider('lr','step size',.05,1,.05,.3)}</div>
<div class="ctl"><button class="ghost" id="wg">Wiggle test</button><button id="st">Nudge every knob</button><button class="ghost" id="rs">Reset</button></div><div class="read"></div></div>`,
init(root,reg){
 const x=cv(root,640,330),W=x.W,T=.9,X0=1;let wig=false;
 const fwd=(w1,w2,w3)=>{const h1=Math.tanh(w1*X0),h2=Math.tanh(w2*h1),y=w3*h2;return{h1,h2,y,L:(y-T)**2}};
 const back=(w1,w2,w3)=>{const f=fwd(w1,w2,w3),dy=2*(f.y-T),dw3=dy*f.h2,dh2=dy*w3,da2=dh2*(1-f.h2**2),dw2=da2*f.h1,dh1=da2*w2,da1=dh1*(1-f.h1**2);return{...f,dy,dh2,dh1,g:[da1*X0,dw2,dw3]}};
 const get=()=>[val(root,'w1'),val(root,'w2'),val(root,'w3')];
 const nx=[72,232,392,552],kx=[152,312,472],ny=66;
 const ct=(s,cx,y,color,font)=>{x.textAlign='center';txt(x,s,cx,y,color,font);x.textAlign='left'};
 function draw(){const c=col(),w=get(),b=back(...w);x.clearRect(0,0,W,x.H);
  const vals=[X0,b.h1,b.h2,b.y],names=['input x','after bend 1','after bend 2','output y'];
  for(let i=0;i<4;i++){x.fillStyle=alpha(c.grn,.14);x.beginPath();x.roundRect(nx[i]-38,ny-20,76,40,9);x.fill();
   ct(f2(vals[i]),nx[i],ny+5,c.grn,'bold 16px ui-monospace,monospace');ct(names[i],nx[i],ny-30,c.mut,'12px sans-serif')}
  ct('target '+T.toFixed(2),nx[3],ny+38,c.mut,'12px sans-serif');
  for(let i=0;i<3;i++){line(x,nx[i]+38,ny,kx[i]-20,ny,c.grn,2);arrow(x,kx[i]+20,ny,nx[i+1]-40,ny,c.grn,2);dot(x,kx[i],ny,19,alpha(c.acc,.2));ct(f2(w[i]),kx[i],ny+5,c.txt,'bold 13px ui-monospace,monospace');ct('knob w'+'₁₂₃'[i],kx[i],ny-30,c.acc,'bold 13px sans-serif')}
  const nb=[null,b.dh1,b.dh2,b.dy];
  for(let i=0;i<3;i++){arrow(x,nx[i+1]-40,ny+62,nx[i]+40,ny+62,c.red,2)}
  for(let i=1;i<4;i++)ct('blame '+f2(nb[i]),nx[i],ny+90,c.red,'13px ui-monospace,monospace');
  let wg=[];if(wig){for(let i=0;i<3;i++){const p=w.slice();p[i]+=.001;wg.push((fwd(...p).L-b.L)/.001)}}
  for(let i=0;i<3;i++){const g=b.g[i],len=Math.min(64,Math.sqrt(Math.abs(g))*70);
   ct('blame on w'+'₁₂₃'[i],kx[i],190,c.mut,'13px sans-serif');ct(f2(g,3),kx[i],214,c.red,'bold 18px ui-monospace,monospace');
   line(x,kx[i],226,kx[i],244,c.axis,1);x.fillStyle=c.red;x.fillRect(g>0?kx[i]:kx[i]-len,229,len,10);
   ct(Math.abs(g)<.005?'leave it':g<0?'↑ turn it up':'↓ turn it down',kx[i],264,c.txt,'14px sans-serif');
   if(wig){const ok=Math.abs(wg[i]-g)<.01;ct('wiggle: '+f2(wg[i],3)+(ok?'  ✓':''),kx[i],288,ok?c.grn:c.org,'13px ui-monospace,monospace')}}
  txt(x,'score (y − target)² = '+b.L.toFixed(4),20,320,c.txt,'bold 14px ui-monospace,monospace');
  read(root,`<span>wiggle test: 1 re-run per knob (3 here)</span><span>blame passed backwards: 1 sweep gives all 3 at once</span><span>with 7 billion knobs: 7,000,000,000 re-runs vs still 1 sweep</span>`)}
 root.querySelector('#wg').onclick=()=>{wig=!wig;draw()};
 root.querySelector('#st').onclick=()=>{const w=get(),b=back(...w),lr=val(root,'lr');['w1','w2','w3'].forEach((id,i)=>setv(root,id,Math.max(-2,Math.min(2,w[i]-lr*b.g[i]))));draw()};
 root.querySelector('#rs').onclick=()=>{setv(root,'w1',.8);setv(root,'w2',1.2);setv(root,'w3',.6);wig=false;draw()};
 bind(root,draw);reg(draw);draw()}};

/* ---- zero_grad ---- */
NEW.zerograd={html:`<div class="lab"><h3>Lab · Wipe the blame notebook, or let it pile up?</h3><p class="hint">One knob <b>w</b> is being trained towards its best value, 0 (the score is ½w², so the true blame is just w, plus some batch noise). <b class="c-grn">Green</b> clears the notebook before every step (<code>zero_grad</code>). <b class="c-red">Red</b> never does, so each step follows the <i>sum of every blame so far</i>. Both runs see the same noise. Try a small step size, then a bigger one.</p><canvas></canvas>
<div class="ctl">${slider('lr','step size',.02,.4,.01,.1)}${slider('nz','batch noise',0,1,.05,.3)}<button class="ghost" id="nw">New noise</button></div><div class="read"></div></div>`,
init(root,reg){
 const x=cv(root,640,270),W=x.W,H=x.H,N=80,PL=44,PR=14,PT=14,PB=24;let seed=3;
 function sim(){const lr=val(root,'lr'),nz=val(root,'nz'),r=rng(seed);let a=3,b=3,acc=0,last=0;const A=[a],B=[b];
  for(let t=0;t<N;t++){const n=nz*gauss(r);a-=lr*(a+n);acc+=b+n;last=acc;b-=lr*acc;A.push(a);B.push(b)}
  return{A,B,last}}
 function draw(){const c=col(),{A,B,last}=sim(),lo=-4,hi=4,px=i=>PL+i/N*(W-PL-PR),py=v=>PT+(hi-Math.max(lo,Math.min(hi,v)))/(hi-lo)*(H-PT-PB);
  x.clearRect(0,0,W,H);
  for(let v=-3;v<=3;v+=1.5)line(x,PL,py(v),W-PR,py(v),c.grid);
  line(x,PL,py(0),W-PR,py(0),c.axis,2,[6,5]);txt(x,'0 = best',W-PR-60,py(0)-7,c.mut,'11px sans-serif');
  [[B,c.red],[A,c.grn]].forEach(([S,color])=>{x.beginPath();S.forEach((v,i)=>{i?x.lineTo(px(i),py(v)):x.moveTo(px(i),py(v))});x.strokeStyle=color;x.lineWidth=2.6;x.stroke()});
  txt(x,'steps →',W-70,H-6,c.mut,'11px sans-serif');txt(x,'knob value w',PL+6,PT+12,c.mut,'11px sans-serif');
  txt(x,'cleared every step',PL+120,PT+12,c.grn,'bold 12px sans-serif');txt(x,'never cleared',PL+270,PT+12,c.red,'bold 12px sans-serif');
  read(root,`<span>final w: <b class="c-grn">${f2(A[N])}</b> vs <b class="c-red">${f2(B[N])}</b></span><span>red's last step followed an accumulated blame of ${f2(last)} while the true blame at that moment was ${f2(B[N])}</span>`)}
 root.querySelector('#nw').onclick=()=>{seed+=7;draw()};
 bind(root,draw);reg(draw);draw()}};

export default {
  id: 'deep-learning',
  startAt: 0,
  title: 'Deep learning',
  summary: 'Neural networks rebuilt from scratch as a chain of problems and repairs: a voting machine, the bend that makes layers worth stacking, learning as blame assignment, autograd as bookkeeping, the fixes that keep deep networks trainable, better steps, CNNs and RNNs for context, PyTorch and GPUs, debugging training, and why any of it works.',
  checkTitle: 'Can you reason about it? Think first, then open the answer',
  termsTitle: 'In plain words',
  labs: {...D.labs, ...NEW},
  sections: [
  /* ------------------------------------------------------------------ 0 */
  {id:'map', title:'The map: a machine that tunes itself',
   hook:'How do you write a program for something you cannot put into rules: "is this a cat", "is this email a scam", "what word comes next"? You stop writing rules and build a machine with knobs that tunes itself. This page invents that machine one repair at a time.',
   blocks:[
    {h:'The puzzle: rules you cannot write', html:R`
      <p>Try writing down the rules for recognising a handwritten 7. A bar on top, then a diagonal stroke? Then someone writes a 7 with a little crossbar, and someone else writes one that looks like a 1. Every rule you add breaks on the next example. You know a 7 when you see one; you just cannot say how.</p>
      <p>So change the question. Do not write the rules. Build a machine with a great many <b>knobs</b>, show it examples with the right answers, and let it turn its own knobs until its answers get closer to the right ones. The fixed wiring is the machine's <b>shape</b>; the knob settings are its <b>parameters</b>; the turning is <b>training</b>. A <b>neural network</b> is one very flexible shape, and <b>deep learning</b> means it has many layers of it. The surprise of the field is that the middle layers invent their own useful descriptions of the input (called <b>features</b> or <b>representations</b>) instead of an engineer designing them.</p>
      <div class="analogy"><b>Picture it:</b> a mixing desk with a billion sliders, wired up so the output is a prediction. Training is nudging every slider a hair in whichever direction makes the output sound closer to the recording you wanted. Where the picture breaks: nobody sits there turning sliders. The machine measures its own error and works out, for every slider at once, which way to push.</div>
      <div class="sdeline"><b>As the engineer</b> a large language model is exactly this thing, with billions of knobs. Almost every cost and failure you will meet later has a home on this page: memory (every knob needs bookkeeping), latency (every token runs the whole machine), and silent bugs (the machine always produces <i>something</i>).</div>`},
    {h:'The whole story is one loop', html:R`
      <p>Everything below is one loop with four moves. First <b>predict</b>: run an example through the machine. Then <b>score</b>: boil the mistake down to one number. Then <b>blame</b>: for every knob, work out how much it contributed to the mistake. Finally <b>nudge</b>: turn each knob a little against its blame. Repeat millions of times.</p>
      ~~~pseudo
repeat many times:
    guess = machine(example)                  # predict
    miss  = how_wrong(guess, right_answer)    # score: one number
    blame = for each knob: its share of miss  # blame
    each knob -= small_step * blame           # nudge
~~~
      <p>Each section that follows is either one of those four moves, or a repair for the moment one of them breaks. That is how the field actually developed: someone tried the simplest thing, watched it fail in a specific way, and invented a fix.</p>
      <table><tr><th>It breaks like this</th><th>The repair we will invent</th><th>Section</th></tr>
      <tr><td>One voter can only draw one straight line</td><td>layers of voters, with a bend between them</td><td>1</td></tr>
      <tr><td>100,000 knobs, no way to know which to turn</td><td>pass the blame backwards (backpropagation)</td><td>2</td></tr>
      <tr><td>Working out the blame by hand for every operation</td><td>let the machine keep receipts (autograd)</td><td>3</td></tr>
      <tr><td>Deep stacks fade, blow up, drift or memorise</td><td>careful starting scales, normalisation, dropout</td><td>4</td></tr>
      <tr><td>Steps too big, too small, too noisy</td><td>momentum, Adam, schedules, clipping</td><td>5</td></tr>
      <tr><td>Images and sequences have structure a plain stack ignores</td><td>convolutions, recurrence (and then attention)</td><td>6</td></tr>
      <tr><td>It has to run on real hardware</td><td>PyTorch, GPUs, lower precision</td><td>7</td></tr>
      <tr><td>It runs, and is quietly wrong</td><td>a debugging routine</td><td>8</td></tr>
      <tr><td>"Why should any of this work?"</td><td>approximation, depth, features, landscapes</td><td>9</td></tr></table>
      <div class="ask"><b>Pause</b> After training, you serve the model to users. Which of the four moves still happens on each request?</div>
      <p>Only the first: predict. There is no right answer to score, so no blame and no nudging. That is why running a model needs only its weights in memory, while training it needs the weights, a blame number per weight, and the optimiser's notes on top (section 7 puts numbers on it). Training is the expensive, fragile part; serving is the cheap, repeatable part.</p>`}
   ],
   terms:[
    ['Parameter (knob)','One adjustable number inside the machine. Training changes parameters; the wiring stays fixed.'],
    ['Training','Repeating predict → score → blame → nudge until the answers are good.'],
    ['Feature / representation','A useful description of the input that a middle layer works out for itself.'],
    ['Deep','Many layers stacked, each building on the one before.'],
    ['Inference','Using a trained machine: only the predict move.']],
   takeaways:[
    'Deep learning replaces hand-written rules with a machine that has many knobs and tunes them from examples.',
    'Every training run is one loop: predict, score, blame, nudge. When something is wrong, ask which of the four moves is broken.',
    'The rest of the topic is a chain of failures and repairs, not a list of facts to memorise.',
    'Serving a model is only the predict move; training also needs memory for blame and optimiser notes.'],
   links:[['3Blue1Brown — But what is a neural network?','https://www.3blue1brown.com/lessons/neural-networks/'],['Jay Alammar — A Visual and Interactive Guide to the Basics of Neural Networks','https://jalammar.github.io/visual-interactive-guide-basics-neural-networks/'],['Karpathy — Neural Networks: Zero to Hero','https://karpathy.ai/zero-to-hero.html']],
   check:[
    [R`A training run's loss sits perfectly flat from the first step. Name the four moves of the loop and one way each could be broken.`, R`<p><b>Predict</b>: the inputs are wrong or constant (for example all zeros after a bad preprocessing step). <b>Score</b>: the loss is computed on something disconnected from the model's output. <b>Blame</b>: nothing is connected to the knobs (frozen parameters, or the blame step was never called), so no knob receives any blame. <b>Nudge</b>: the step size is so tiny that nothing visibly moves, or the optimiser was never given the parameters. Walking the four moves in order is the fastest way to bisect the bug.</p>`],
    [R`Why does the same model need several times more memory to train than to serve?`, R`<p>Serving only predicts, so it needs just the knobs. Training also keeps one blame number per knob, the optimiser's own notes about each knob, and the intermediate values of the forward pass (needed to compute blame later). Section 7 shows the usual total is about 16 bytes per knob against 2 for serving a 16-bit model.</p>`],
    [R`A teammate hand-wrote 40 spam rules. They pass the team's test emails but miss a lot of real spam in production. In the language of this section, what would you change, and what is the catch?`, R`<p>Replace the 40 rules by a machine with knobs trained on many labelled emails, so the machine finds the patterns the rules missed. The catch: you now need plenty of labelled examples that look like production traffic, and a score that measures what you really care about (missed spam vs wrongly blocked mail). If either is wrong, the machine will happily tune its knobs towards the wrong target.</p>`]]},

  /* ------------------------------------------------------------------ 1 */
  {id:'voters', title:'A committee of voters, and why it has to bend',
   hook:'Can you turn "should I go to the party?" into arithmetic? Build the simplest machine you can, find the exact place where it fails, and repair it twice. By the end you will have invented the neural network.',
   blocks:[
    {h:'One voter', html:R`
      <p>Suppose you decide using two facts: are your friends going (1 or 0), and is it raining (1 or 0)? Friends matter a lot, rain puts you off a bit, and by default you are lazy. Turn that into numbers. Friends get a <b>weight</b> of +2, rain gets −1 (a negative weight votes <i>against</i>), and your laziness is a <b>bias</b> of −1.5. Add up the weighted votes plus the bias, and go if the total beats zero.</p>
      ~~~python
import numpy as np
w, b = np.array([2.0, -1.0]), -1.5      # friends going: +2, raining: -1, lazy baseline: -1.5
for friends, rain in [(1, 0), (1, 1), (0, 0)]:
    score = w @ np.array([friends, rain]) + b
    print((friends, rain), 'score', score, '→', 'go' if score > 0 else 'stay')
~~~
      ~~~out
(1, 0) score 0.5 → go
(1, 1) score -0.5 → stay
(0, 0) score -1.5 → stay
~~~
      <p>That is a <b>neuron</b>: multiply each input by its weight, add the bias, and ask whether the total is above zero. (If the dot product from the Math topic comes to mind, yes: it is the dot product of the inputs with the weights, plus a constant.) The total is the neuron's <b>score</b>, and the "above zero?" rule is its <b>activation function</b>. This first kind, with a hard yes/no rule, is the <b>perceptron</b> (1958).</p>
      <p>With two inputs there is a picture. The places where the score is exactly zero form a straight line; one side says "go", the other "stay". The weights tilt the line, the bias slides it. Drag the sliders and see:</p>`},
    {lab:'neuron'},
    {h:'Who picks the weights? Let the voter learn from its mistakes', html:R`
      <p>Hand-picking weights will not scale, so give the voter a rule for fixing itself. Go through the examples; when it is wrong, nudge it. If it said "stay" but should have said "go", <i>add the input to the weights</i> (and 1 to the bias), so the same situation scores higher next time. If it wrongly said "go", subtract. If it was right, touch nothing. Try it on AND ("go only if both are true"), starting from all zeros:</p>
      ~~~python
import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); y = np.array([0, 0, 0, 1])   # AND
w, b = np.zeros(2), 0.0
for epoch in range(1, 20):
    mistakes = 0
    for xi, yi in zip(X, y):
        err = yi - (1 if w @ xi + b > 0 else 0)     # +1: said no, should be yes; -1: the opposite
        if err: w, b, mistakes = w + err * xi, b + err, mistakes + 1
    print(epoch, 'mistakes', mistakes, 'weights', w, 'bias', b)
    if not mistakes: break
~~~
      ~~~out
1 mistakes 1 weights [1. 1.] bias 1.0
2 mistakes 3 weights [2. 1.] bias 0.0
3 mistakes 3 weights [2. 1.] bias -1.0
4 mistakes 2 weights [2. 2.] bias -1.0
5 mistakes 1 weights [2. 1.] bias -2.0
6 mistakes 0 weights [2. 1.] bias -2.0
~~~
      <p>It wobbles (1, 3, 3, 2, 1 mistakes) and then settles with no mistakes at all. The "Run one epoch" button in the lab does exactly this. Two things to remember. If <i>any</i> straight line can separate the answers, this rule is guaranteed to find one eventually. And modern training replaces "count the mistakes" with a smooth score (section 2), but the spirit survives: look at the error, nudge the knobs so it shrinks.</p>`},
    {h:'The wall: "exactly one"', html:R`
      <div class="ask"><b>Pause</b> Can a single voter say "go if <i>exactly one</i> of these two friends is going"? (Both going is awkward, neither is boring.) Put the four cases on the plane and look for a line.</div>
      <p>It cannot. The two cases that should say "go", (1,0) and (0,1), sit on one diagonal; the two that should say "stay", (0,0) and (1,1), sit on the other. Any line that puts both "go" points on one side also catches a "stay" point. This problem is called <b>XOR</b>, and in 1969 Minsky and Papert pointed out that single-layer perceptrons cannot do it. Interest in neural networks collapsed for years.</p>
      <p>The escape: stop asking one voter to do everything. Let two voters each watch the inputs and answer an easier question, then let a boss combine their answers. Voter 1: "is at least one on?" Voter 2: "are they <i>not</i> both on?" Boss: "do both voters say yes?" At least one, but not both: that is exactly "exactly one".</p>
      ~~~python
import numpy as np
step = lambda z: (z > 0).astype(int)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
either = step(X @ [1, 1] - 0.5)         # voter 1: at least one is on (OR)
not_both = step(X @ [-1, -1] + 1.5)     # voter 2: not both on (NAND)
xor = step(either + not_both - 1.5)     # boss: both voters must say yes (AND)
for x, a, b, o in zip(X, either, not_both, xor):
    print(x, 'voters say', (int(a), int(b)), '→ XOR', o)
~~~
      ~~~out
[0 0] voters say (0, 1) → XOR 0
[0 1] voters say (1, 1) → XOR 1
[1 0] voters say (1, 1) → XOR 1
[1 1] voters say (1, 0) → XOR 0
~~~
      <p>Look at what the voters reported: both "go" cases became (1,1), while the "stay" cases became (0,1) and (1,0). In the voters' coordinates the boss only needs one straight line. The middle voters did not solve the problem; they <b>re-described the inputs</b> so that the last step became easy. Hold on to that sentence: it is the whole idea of a hidden layer, and the whole reason deep learning works.</p>
      <div class="sdeline"><b>As the engineer</b> "a linear model on these features" always has this limit: one flat cut. There are two ways out. You hand-craft a feature that makes the cut possible (say, "contains both words"), which is classical machine learning. Or you let hidden layers learn such features, which is deep learning. When a simple model plateaus and the errors look like "it needs an <i>and</i> of two things", this is what is happening.</div>`},
    {h:'The obvious next move: stack more voters', html:R`
      <div class="ask"><b>Pause</b> If two layers helped, why not stack a hundred layers of plain voters, each a weighted sum of the one before? Predict what you would gain.</div>
      <p>Nothing. Convert dollars to euros at 0.9, then euros to yen at 150. Two conversions, but the same as one: dollars to yen at 135. A layer of weighted sums is a matrix multiplication, and two matrices in a row are just one matrix. A hundred layers of weighted sums have exactly the power of one layer, at a hundred times the cost. The numbers:</p>
      ~~~python
import numpy as np
W1 = np.array([[1., 2.], [0., -1.], [3., 1.]])   # layer 1: 2 numbers in, 3 out
W2 = np.array([[1., 0., 2.], [-1., 1., 0.]])     # layer 2: 3 numbers in, 2 out
x = np.array([1., 2.])
print('two layers :', W2 @ (W1 @ x))
print('one matrix :', (W2 @ W1) @ x)
~~~
      ~~~out
two layers : [15. -7.]
one matrix : [15. -7.]
~~~
      <p>So the XOR committee did not work because it had two layers. It worked because of the hard yes/no step <i>between</i> them. Whatever sits between layers must bend, or the stack collapses. Try it with the lab: first with nothing between the layers, then with a bend.</p>`},
    {lab:'bend'},
    {h:'Invent the bend', html:R`
      <p>What is the cheapest possible bend? "Ignore negatives": keep the number if it is positive, otherwise output zero. It is called <b>ReLU</b>, $\max(0,z)$: flat, then a straight ramp, a single hinge in the line. Put it between the two layers above and the machine stops being a plain matrix:</p>
      ~~~python
relu = lambda z: np.maximum(z, 0)
print('with a bend:', W2 @ relu(W1 @ x))
print('flip input :', W2 @ relu(W1 @ -x), '  (no bend: it would be', W2 @ (W1 @ -x), ')')
~~~
      ~~~out
with a bend: [15. -5.]
flip input : [0. 2.]   (no bend: it would be [-15.   7.] )
~~~
      <p>Without the bend, flipping the input flips the output ([15, −7] becomes [−15, 7]); the machine is rigidly proportional. With one bend, it can respond differently to different inputs. That freedom is everything. Each ReLU is one hinge, a network adds many hinges together, and each extra layer bends the already-bent line again, so kinks multiply (you just watched it in the lab). Sigmoid, tanh and GELU are other bends; section 4 compares them. The rule: <b>every learned linear layer is followed by a bend</b>.</p>
      <div class="sdeline"><b>As the engineer</b> the "MLP block" inside every Transformer layer is exactly two layers with a bend between them. Delete the bend and its two big matrices become equivalent to a single one, so most of that block's parameters stop earning their keep. If a change you make quietly removes a non-linearity (a bad refactor, a layer left at "identity"), nothing crashes; the model just gets mysteriously weaker.</div>`},
    {h:'Layers of voters: the MLP', html:R`
      <p>Now we can name the whole thing. A <b>layer</b> is a row of voters that all read the same inputs. A <b>multi-layer perceptron (MLP)</b> chains layers: the input, then one or more <b>hidden</b> layers (hidden because nobody tells them what to output; training decides), then an output layer that produces the answer. Pushing an input through, layer after layer, is the <b>forward pass</b>. Each hidden layer re-describes the data for the next one, exactly as the XOR voters did.</p>
      <p>Counting knobs is a skill worth having. A layer from $n$ inputs to $m$ voters has $n\cdot m$ weights plus $m$ biases. A network that reads a $28\times28$ image (784 numbers), has 128 hidden voters and 10 outputs:</p>
      ~~~python
print(784 * 128 + 128 + 128 * 10 + 10)
~~~
      ~~~out
101770
~~~
      <p>About 100 thousand knobs for a tiny digit reader. The MLP block of a Transformer with width $d$ has $8d^2$ weights: 4,718,592 for $d=768$ (GPT-2 small) and 134,217,728 for $d=4096$, per layer.</p>
      <div class="sdeline"><b>As the engineer</b> parameter count is memory and money. At 2 bytes per knob (16-bit), a 7-billion-knob model is 14 GB before you serve a single token. You will learn to estimate this on a napkin: it is the first question to ask about any model you want to host or fine-tune.</div>`}
   ],
   terms:[
    ['Neuron','A voter: multiplies each input by a weight, adds a bias, then applies an activation function.'],
    ['Weight / bias','Weight: how much one input matters (negative = votes against). Bias: the baseline mood before any input votes.'],
    ['Activation function','The rule applied to a neuron\'s score. It must bend, or stacked layers collapse into one.'],
    ['ReLU','Keep positives, zero out negatives. The cheapest bend, and one hinge per neuron.'],
    ['Hidden layer','A middle layer whose job (what to output) is decided by training, not by us.'],
    ['MLP','A chain of layers of neurons: input → hidden layers → output.']],
   takeaways:[
    'A neuron is a weighted vote: inputs times weights, plus a bias, then a rule. With two inputs it draws one straight line.',
    'XOR shows the wall: no single line works, but a hidden layer re-describes the inputs so one line does.',
    'Stacking weighted sums without a bend is pointless: any number of them equals one. The bend (ReLU) is what gives depth its power.',
    'Parameter count follows from layer sizes: $n\\cdot m+m$ per layer. It decides memory, cost and what hardware you need.'],
   links:[['3Blue1Brown — But what is a neural network?','https://www.3blue1brown.com/lessons/neural-networks/'],['TensorFlow Playground','https://playground.tensorflow.org/'],['Chris Olah — Neural Networks, Manifolds, and Topology','https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/']],
   check:[
    [R`Your spam scorer is a single linear model. It handles "contains <i>winner</i>" and "contains <i>free</i>" well, but badly misjudges mail that contains exactly one of the words <i>refund</i> and <i>invoice</i> (both together is legitimate, neither is harmless). What kind of limit is this, and how do you fix it?`, R`<p>It is the XOR wall: the pattern is "exactly one of two things", which no single straight cut can express. Two fixes. Hand-craft a feature ("contains both"), after which the linear model can use it. Or use a small network with a hidden layer and a bend, so the hidden voters learn "at least one" and "not both" themselves, and the output combines them.</p>`],
    [R`A colleague proposes a 12-layer model "for more expressiveness" in which every layer is a weighted sum with no activation function. What do you tell them?`, R`<p>Twelve weighted sums in a row equal one weighted sum (the matrices multiply into one matrix), as in the two-layer example where W2·W1 reproduced the same outputs. They would pay twelve times the parameters and compute for the power of one layer. Put a bend such as ReLU or GELU between the layers; then each layer genuinely adds expressiveness.</p>`],
    [R`An MLP reads 1,000 inputs, has two hidden layers of 500 and 200 voters, and 10 outputs. How many knobs does it have, and how much memory do they need in 16-bit?`, R`<p>Layer 1: $1000\cdot500+500=500{,}500$. Layer 2: $500\cdot200+200=100{,}200$. Output: $200\cdot10+10=2{,}010$. Total $602{,}710$ knobs. At 2 bytes each that is about 1.2 MB. Tiny, which is why the same arithmetic for 7 billion knobs (14 GB) is the number that drives hardware decisions.</p>`]]},

  /* ------------------------------------------------------------------ 2 */
  {id:'blame', title:'Learning is assigning blame',
   hook:'Your network has 100,000 knobs and has just given a wrong answer. Which knobs should move, in which direction, by how much? Try the obvious method, price it, then find the trick that makes it almost free.',
   blocks:[
    {h:'First, one number for "how wrong"', html:R`
      <p>You cannot improve what you cannot measure, so we need a single number that says how bad an answer was: the <b>loss</b> (also called the score, or cost). For predicting a number, use the squared miss: off by 2 costs 4. For picking a class, the network ends with raw scores, one per class, and <b>softmax</b> turns them into probabilities (all positive, summing to 1). The loss is then the <b>surprise</b> at the truth: $-\ln(p)$, where $p$ is the probability the network gave to the right answer.</p>
      ~~~python
import numpy as np
logits = np.array([2.0, 1.0, 0.1])
p = np.exp(logits) / np.exp(logits).sum()
print(p.round(3), '  loss if class 0 is right:', (-np.log(p[0])).round(3))
~~~
      ~~~out
[0.659 0.242 0.099]   loss if class 0 is right: 0.417
~~~
      <p>It gave the right class 66%, so the surprise is mild (0.417). Had it given the truth 1%, the surprise would be 4.6; at 0.01% it would be 9.2. Being confidently wrong is punished hard. A language model is trained on exactly this loss, one token at a time: "how surprised were you by the word that actually came next?"</p>
      <div class="sdeline"><b>As the engineer</b> a loss value means little alone; compare it with what pure guessing scores. A model that knows nothing about $C$ equally likely classes has loss $\ln C$: 3.30 for 27 characters, 10.8 for a 50,000-token vocabulary. Section 8 turns that into a free bug detector.</div>`},
    {h:'The simplest attempt: wiggle every knob', html:R`
      <p>Now, which knobs should move? The most honest method: nudge one knob a hair, re-run the machine, and see whether the loss went up or down. Do that for every knob. Here is a tiny machine: a number $x=2$ goes through knob $w_1$, then a ReLU, then knob $w_2$, and we want the output to be 1.</p>
      ~~~python
x, target = 2.0, 1.0
def loss(w1, w2):
    h = max(0.0, w1 * x)                   # knob 1, then the bend (ReLU)
    return (w2 * h - target) ** 2          # knob 2, then score
w1, w2 = 0.5, 3.0
print('loss', loss(w1, w2))
eps = 1e-6                                 # wiggle test: nudge one knob, re-run, see the change
print('wiggle w1:', round((loss(w1 + eps, w2) - loss(w1, w2)) / eps, 3))
print('wiggle w2:', round((loss(w1, w2 + eps) - loss(w1, w2)) / eps, 3))
~~~
      ~~~out
loss 4.0
wiggle w1: 24.0
wiggle w2: 4.0
~~~
      <p>Read the result as "blame": nudging $w_1$ up by a hair raises the loss 24 times as fast; nudging $w_2$ raises it 4 times as fast. Both are positive, so both knobs should be turned <i>down</i>.</p>
      <div class="ask"><b>Pause</b> $w_2=3$ is the bigger knob, yet $w_1$ gets six times the blame. Why?</div>
      <p>Because $w_1$'s nudge gets amplified on the way to the answer: it is multiplied by $x=2$, and then the result is multiplied by $w_2=3$. A small change at the start travels through two multiplications. Remember that: blame depends not on how big a knob is, but on how much a nudge to it is magnified before it reaches the loss.</p>
      <p>The wiggle test works, and it is hopeless. It needs one full re-run of the machine <b>per knob</b>. For a 7-billion-knob model that is seven billion re-runs to take <i>one</i> step.</p>`},
    {h:'The trick: pass the blame backwards', html:R`
      <p>Think of a complaint travelling up a company. The customer complains to the last person in the chain: "your output was 2 too high". That person works out their own share and forwards the rest to whoever fed them, scaled by how much that person influenced the result. Do it from the last person to the first, and every person learns their share after a single sweep. Same machine, same numbers:</p>
      ~~~python
x, target, w1, w2 = 2.0, 1.0, 0.5, 3.0
h = max(0.0, w1 * x); y = w2 * h
blame_y  = 2 * (y - target)       # output is 2 too high → blame 4
blame_w2 = blame_y * h            # w2 only acts through h
blame_h  = blame_y * w2           # pass the blame back along the arrow
blame_w1 = blame_h * x            # the ReLU is open (slope 1); w1 acts through x
print(blame_y, blame_w2, blame_h, blame_w1)
~~~
      ~~~out
4.0 4.0 12.0 24.0
~~~
      <p>The same 24 and 4 as the wiggle test, from one sweep and no re-runs. This sweep is called <b>backpropagation</b>. The rule at every step: <b>blame on a thing = blame on what it feeds × how strongly it influences that thing</b>. Each operation only needs to know its own tiny influence rule, which is why the sweep can pass through anything. One more detail: if the ReLU had been closed (its input negative), its influence is zero, so the blame stops dead there and the knobs behind it hear nothing.</p>
      <p>The cost: one backward sweep gives the blame for <i>all</i> knobs at roughly twice the price of the forward pass. Seven billion wiggles became one sweep. Without this, deep learning would not exist. Feel it in the lab: three knobs, blame flowing backward, and the slow wiggle test next to it.</p>`},
    {lab:'blame'},
    {h:'Then nudge, carefully', html:R`
      <p>Blame says which way is uphill for the loss, so move each knob a little the opposite way. "A little" is the <b>learning rate</b> (step size). Using the blames above, from loss 4:</p>
      ~~~python
def loss(w1, w2): return (w2 * max(0.0, w1 * x) - target) ** 2
for lr in (0.01, 0.1):
    n1, n2 = w1 - lr * blame_w1, w2 - lr * blame_w2
    print('step size', lr, '→ new loss', round(loss(n1, n2), 4), ' w1 =', round(n1, 2))
~~~
      ~~~out
step size 0.01 → new loss 0.2907  w1 = 0.26
step size 0.1 → new loss 1.0  w1 = -1.9
~~~
      <p>A gentle step cuts the loss from 4 to 0.29. The bold step also lowers the loss (to 1.0), but look at $w_1=-1.9$: the ReLU's input is now $-1.9\cdot2=-3.8$, so the ReLU is closed for this example and $w_1$'s blame is zero from now on. The step was a little too keen and killed that path: a "dead ReLU". The step size is a real trade-off: too small and you wait forever, too big and you overshoot or break things. Section 5 is about taking better steps.</p>`},
    {h:'Real training: batches, and never start with equal knobs', html:R`
      <p>Real training runs many examples at once. Rather than one example's blame, average the blame over a handful (a <b>mini-batch</b>, say 32 examples). That is a slightly noisy estimate of the "true" blame over the whole dataset, but far cheaper, and the noise averages out over thousands of steps.</p>
      <p>One more trap. If every knob starts at the same value, every voter in a layer sees the same inputs and receives exactly the same blame, so they move identically and stay identical forever: ten voters doing the job of one. In a toy test with two hidden voters started with equal weights, after 500 steps both still had weights (0.745, −1.433), exactly equal. So we start knobs at <b>small random values</b> to break the tie. How large "small" should be turns out to matter a great deal; that is section 4.</p>
      <div class="sdeline"><b>As the engineer</b> the first debugging reflex of a deep-learning engineer is "is every knob receiving blame?". Print the size of the blame (the gradient norm) per layer once. All zeros in one layer means something upstream is cut (a closed ReLU, a detached tensor, a frozen layer); tiny numbers early and large late means blame is fading on its way back (section 4); NaN means numbers overflowed.</div>`}
   ],
   terms:[
    ['Loss','One number that says how wrong the answer was. Training tries to make it small.'],
    ['Softmax / logits','Logits are a network\'s raw class scores; softmax turns them into probabilities that sum to 1.'],
    ['Gradient (blame)','For each knob: how fast the loss rises if you nudge that knob up. The negative of it says which way to turn.'],
    ['Backpropagation','Computing every knob\'s blame in one backward sweep by passing blame back and scaling it at each step.'],
    ['Learning rate','The size of the nudge: how far to move each knob against its blame.'],
    ['Mini-batch','A small handful of examples whose averaged blame is used for one step.']],
   takeaways:[
    'The loss turns "how wrong" into one number; for classes it is the surprise $-\\ln p$ at the right answer.',
    'Wiggling every knob measures blame but costs one forward run per knob. Backpropagation gets all blames in one backward sweep, at about twice the price of a forward pass.',
    'Blame on a thing = blame on what it feeds × how strongly it influences it. A closed ReLU passes zero blame back.',
    'Step against the blame by a small learning rate, use mini-batches, and start knobs at small random values so they do not clone each other.'],
   links:[['3Blue1Brown — Backpropagation, intuitively','https://www.3blue1brown.com/lessons/backpropagation/'],['Chris Olah — Calculus on Computational Graphs: Backpropagation','https://colah.github.io/posts/2015-08-Backprop/'],['Karpathy — Yes you should understand backprop','https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b']],
   check:[
    [R`In the tiny machine above ($x=2$, $w_1=0.5$, $w_2=3$), $w_1$ received a blame of 24. Suppose the ReLU's input had instead been $-1$ (say $w_1=-0.5$). What would $w_1$'s blame be, and what does that mean in a real run?`, R`<p>Zero. A closed ReLU has zero influence, so the blame arriving from the loss is multiplied by zero before it reaches $w_1$. In a real run, a unit that is closed for every training example is a <b>dead unit</b>: it receives no blame, so it can never recover. The symptom is a layer where many activations are exactly 0; measure the fraction of zeros per layer.</p>`],
    [R`A colleague proposes estimating gradients for your 1-billion-parameter model by nudging each parameter and re-running the forward pass. What does that cost per update, and what does backpropagation cost instead?`, R`<p>One billion forward passes per update, versus one backward pass (about the cost of two forward passes) for all billion blames at once. Roughly a billion times cheaper. The price of backprop is memory: it must keep the forward values around until the sweep needs them.</p>`],
    [R`You initialise every weight in a hidden layer to 0.1 and train for hours. All 256 hidden units end up with identical weights. Why, and what is the fix?`, R`<p>With identical weights, every unit computes the same output and therefore receives the same blame, so every update is identical and they never differentiate: 256 copies of one voter. The fix is random initialisation to break the symmetry (with a sensible scale; see the next sections).</p>`]]},

  /* ------------------------------------------------------------------ 3 */
  {id:'autograd', title:'Autograd: blame by bookkeeping',
   hook:'Passing blame backwards by hand was easy on three knobs. A real model has thousands of operations, and nobody writes all those blame formulas by hand. The machine writes them itself, while it runs. How?',
   blocks:[
    {h:'The idea: every operation keeps a receipt', html:R`
      <p>Here is the trick, and it is pure bookkeeping. Every time the machine does an operation (add, multiply, ReLU), it writes a receipt: what went in, what came out, and the operation's own tiny blame rule. Add: pass the blame straight through to both inputs. Multiply: each input gets the blame times the <i>other</i> input. ReLU: pass it if the unit was open, block it if closed. After the forward pass you hold a trail of receipts running from the inputs to the loss. To get all the blames, walk the trail <b>backwards</b>, last receipt first, handing each operation the blame that has accumulated for its output.</p>
      <div class="analogy"><b>Picture it:</b> an accountant's ledger. You record every transaction as it happens, and months later you can audit any outcome by walking the ledger backwards. Where it differs: a ledger can be read in any order; this one must be read last-to-first, so that when you process an entry all the blame flowing into it has already arrived.</div>
      <p>That is the whole of <b>autograd</b> (automatic gradients). Here it is, in full, for add and multiply. Andrej Karpathy's <i>micrograd</i>, the project at the end of this topic, is this plus a few more operations:</p>
      ~~~python
class Value:
    def __init__(s, data, kids=()): s.data, s.grad, s.kids, s.back = data, 0.0, kids, lambda: None
    def __add__(s, o):
        out = Value(s.data + o.data, (s, o))
        def back(): s.grad += out.grad; o.grad += out.grad                  # blame passes straight through
        out.back = back; return out
    def __mul__(s, o):
        out = Value(s.data * o.data, (s, o))
        def back(): s.grad += o.data * out.grad; o.grad += s.data * out.grad   # blame × the other input
        out.back = back; return out
~~~
      <p>Each <code>Value</code> stores its number, its blame (<code>grad</code>), the receipt (<code>kids</code>, what produced it) and its little blame rule (<code>back</code>). The backward walk needs the receipts in order, last first:</p>
      ~~~python
def backward(root):
    order, seen = [], set()
    def visit(v):
        if v not in seen: seen.add(v); [visit(k) for k in v.kids]; order.append(v)
    visit(root); root.grad = 1.0
    for v in reversed(order): v.back()      # last operation first
~~~`},
    {h:'The diamond trap: blame adds up', html:R`
      <div class="ask"><b>Pause</b> Take $a=2$, $b=-3$ and $c=a\cdot b+a$. The number $a$ is used twice. Before reading on, what is the blame on $a$, that is, how fast does $c$ change if $a$ grows?</div>
      ~~~python
a, b = Value(2.0), Value(-3.0)
c = a * b + a                               # 'a' is used twice
backward(c)
print('c =', c.data, '  blame on a:', a.grad, '  blame on b:', b.grad)
~~~
      ~~~out
c = -4.0   blame on a: -2.0   blame on b: 2.0
~~~
      <p>$a$ influences $c$ along two routes. Through the product, a nudge to $a$ changes $c$ at rate $b=-3$. Through the direct add, at rate 1. The total is $-3+1=-2$. Blame arriving by different routes must <b>add</b>, which is why the code says <code>+=</code> and not <code>=</code>. With a plain <code>=</code>, the second route overwrites the first and you get −3: wrong, and silently so.</p>
      <p>PyTorch does precisely this on whole tensors, with every operation you can think of. <code>loss.backward()</code> walks the receipts and fills each parameter's <code>.grad</code>; the optimiser then reads those numbers and nudges the knobs.</p>
      ~~~python
import torch
a = torch.tensor(2.0, requires_grad=True); b = torch.tensor(-3.0, requires_grad=True)
(a * b + a).backward()
print(a.grad.item(), b.grad.item())
~~~
      ~~~out
-2.0 2.0
~~~
      <div class="sdeline"><b>As the engineer</b> the receipts are the reason training needs far more memory than serving: every intermediate value has to stay alive until its backward step runs. Two practical consequences. Evaluate under <code>torch.no_grad()</code> so no receipts are kept. And when you log the loss, log <code>loss.item()</code> (a plain number), never the tensor itself: a stored loss tensor holds the entire receipt trail of its step alive, and GPU memory creeps up until the job runs out of memory hours later.</div>`},
    {h:'The notebook that must be wiped: zero_grad', html:R`
      <div class="ask"><b>Pause</b> You call <code>backward()</code> three times in a row on the same simple expression, without clearing anything. The true blame is 3 each time. What does the stored <code>.grad</code> say after each call?</div>
      ~~~python
import torch
w = torch.tensor(2.0, requires_grad=True)
for step in range(3):
    (3 * w).backward()                      # the true blame on w is 3, every time
    print('step', step, 'w.grad =', w.grad.item())
w.grad.zero_()                              # what optimizer.zero_grad() does
(3 * w).backward(); print('after a reset:', w.grad.item())
~~~
      ~~~out
step 0 w.grad = 3.0
step 1 w.grad = 6.0
step 2 w.grad = 9.0
after a reset: 3.0
~~~
      <p>3, 6, 9. It is the same <code>+=</code> as before: blame is <b>added</b> into <code>.grad</code>, never replaced. That is deliberate (it lets you sum the blame of several small batches before one step), but if you forget to wipe the notebook, step 2 follows the sum of step 1's blame and its own, step 3 follows all three, and so on: the update is no longer the blame for the current mistake. Think of a tally counter you forgot to reset between customers. Watch what it does to a simple training run:</p>`},
    {lab:'zerograd'},
    {h:'What the lab shows', html:R`
      <p>The green run (wiped every step) glides to the best value and then jitters at the noise level. The red run (never wiped) plunges quickly, overshoots, and then swings back and forth indefinitely: the sum of all past blames acts like a heavy ball with no friction. In a tiny experiment this can even look <i>faster</i> at first, which is exactly why the bug survives code review. The routine, in PyTorch: <code>zero_grad()</code> once per update, before the next <code>backward()</code>.</p>
      <div class="sdeline"><b>As the engineer</b> "loss improves, then oscillates and never settles" is the signature to check for a missing <code>zero_grad()</code> (or one placed in the wrong spot, say inside the batch loop of a gradient-accumulation setup). The opposite mistake exists too: if you do <i>want</i> accumulation (a big batch on a small GPU), divide each small batch's loss by the number of batches, call <code>backward()</code> on each, and only then do one <code>step()</code> and one <code>zero_grad()</code>.</div>`}
   ],
   terms:[
    ['Autograd','Software that records each operation as it runs and then walks the record backwards to get every knob\'s blame.'],
    ['Computation graph','The trail of receipts: which operation produced which number, from the inputs up to the loss.'],
    ['.grad','The stored blame on a parameter. It accumulates until you clear it.'],
    ['zero_grad','Wiping the stored blame before computing the next one.'],
    ['Gradient accumulation','Deliberately summing the blame of several small batches before taking one step.']],
   takeaways:[
    'Autograd is bookkeeping: each operation records its inputs and its own tiny blame rule; the backward walk replays the record last-first.',
    'Blame from different routes adds up (<code>+=</code>). Getting this wrong gives silently wrong blame.',
    'Gradients accumulate in <code>.grad</code>. Clear them once per update with <code>zero_grad()</code>, or training follows stale blame.',
    'The receipts cost memory: use <code>no_grad()</code> for evaluation and log <code>loss.item()</code>, not the loss tensor.'],
   links:[['Karpathy — The spelled-out intro to neural networks and backpropagation: building micrograd','https://www.youtube.com/watch?v=VMj-3S1tku0'],['PyTorch — A gentle introduction to torch.autograd','https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html'],['Chris Olah — Calculus on Computational Graphs: Backpropagation','https://colah.github.io/posts/2015-08-Backprop/']],
   check:[
    [R`You log training with <code>losses.append(loss)</code> each step. After a few thousand steps the GPU runs out of memory, although the model is small. What happened, and what is the one-line fix?`, R`<p>Each stored <code>loss</code> is a tensor that still points at the receipt trail (the computation graph) of its step, so every step's intermediate values are kept alive. Memory grows with the number of steps. Store <code>loss.item()</code> (a plain Python number) instead.</p>`],
    [R`A training loop calls <code>loss.backward()</code> and <code>optimizer.step()</code> but never <code>zero_grad()</code>. The loss falls at first, then wobbles forever without settling. Explain, and describe the one situation where skipping the reset is on purpose.`, R`<p>Blame accumulates in <code>.grad</code>, so each update follows the sum of all past blame, like a ball with momentum and no friction: it overshoots the best value and keeps swinging. Skipping the reset is intentional only in gradient accumulation: you run several small batches, each loss divided by their count, add their blame together, and then do one step and one reset.</p>`],
    [R`With micrograd's rules, take $a=3$, $b=5$ and $c=a\cdot b+a$. What are the blames on $a$ and $b$, and what would a version using <code>=</code> instead of <code>+=</code> report for $a$?`, R`<p>Blame on $a$ = (route through the product) $b=5$ plus (direct route) 1 = 6. Blame on $b$ = $a$ = 3. With <code>=</code>, the two routes overwrite each other and $a$ would report 5 (the product route wipes out the direct one) instead of 6.</p>`]]},

  /* ------------------------------------------------------------------ 4 */
  {id:'healthy', title:'Keeping a deep network alive',
   hook:'You stack 20 layers, start training, and the loss will not budge. Nothing crashed. What could possibly be wrong? Deep networks fail in a handful of specific ways, and each classic trick on this page is the repair for exactly one of them.',
   blocks:[
    {h:'Failure 1: the signal fades or explodes', html:R`
      <p>Every layer multiplies the signal passing through it by roughly the same factor. If that factor is a bit under 1, the signal shrinks a little at each layer, and over twenty layers it vanishes; a bit over 1, and it explodes. It is the telephone game: with 20 people in the chain, a message that loses 10% of its volume at each step arrives at 12% of the original, and one that loses 84% per step arrives at about $10^{-16}$.</p>
      <div class="ask"><b>Pause</b> Your layers each read 256 numbers and start with random weights of size 0.01. Each output adds up 256 tiny products. Does the signal grow or shrink from layer to layer, and roughly how bad is it after 20 layers?</div>
      <p>It shrinks hard: the spread multiplies by about "weight size × √(number of inputs)" per layer, here $0.01\times16=0.16$, and $0.16^{20}\approx10^{-16}$. The fix is to choose the starting weight size to cancel the layer's width: about $1/\sqrt{n}$ for $n$ inputs. ReLU switches off half the signal, so it needs a bit more, $\sqrt{2/n}$. These are the Xavier/Glorot and He/Kaiming recipes. Test them on 20 layers of 256 units, measuring the spread of the final layer's output:</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
relu = lambda z: np.maximum(z, 0)
def spread_after_20_layers(act, std, n=256):
    x = rng.normal(0, 1, (1000, n))                  # input with spread 1
    for _ in range(20):
        x = act(x @ rng.normal(0, std, (n, n)))      # one layer of random knobs
    return x.std()
for name, act, std in [('tiny knobs 0.01, tanh', np.tanh, 0.01), ('big knobs 0.5, tanh', np.tanh, 0.5),
                       ('big knobs 0.5, ReLU', relu, 0.5), ('1/sqrt(n), tanh', np.tanh, 1 / 16),
                       ('1/sqrt(n), ReLU', relu, 1 / 16), ('sqrt(2/n), ReLU', relu, (2 / 256) ** 0.5)]:
    print(f'{name:22s} {spread_after_20_layers(act, std):.3g}')
~~~
      ~~~out
tiny knobs 0.01, tanh  1.17e-16
big knobs 0.5, tanh    0.946
big knobs 0.5, ReLU    6.41e+14
1/sqrt(n), tanh        0.167
1/sqrt(n), ReLU        0.000859
sqrt(2/n), ReLU        0.782
~~~
      <p>Tiny knobs: the signal is gone ($10^{-16}$). Big knobs with ReLU: it explodes ($10^{14}$). Big knobs with tanh look "healthy" at 0.95, but that is a trap: the units are pinned at ±1, where tanh is flat, so blame cannot get through (failure 2). With the right recipe the ReLU network holds steady at 0.78 across all twenty layers, while ReLU with the tanh recipe quietly withers.</p>
      <div class="sdeline"><b>As the engineer</b> you rarely pick these numbers yourself, since libraries default to sensible ones, but you meet the failure mode whenever you change width, depth or activation, or write a custom layer. Habit: print each layer's activation spread at step 0. A healthy network has numbers of order 1 all the way up; anything heading to 0 or ∞ is a bug before training even starts.</div>`},
    {h:'Failure 2: the blame signal fades', html:R`
      <p>The same telephone game happens backwards. Blame crosses every layer, and at every layer it is multiplied by the slope of that layer's bend. Sigmoid, the original smooth bend, has a slope of at most 0.25, and almost 0 when it is saturated (stuck at one end). Multiply ten of those:</p>
      ~~~python
import math
slope = lambda x: (lambda s: s * (1 - s))(1 / (1 + math.exp(-x)))      # sigmoid slope
print('sigmoid slope at 0 :', slope(0))
print('sigmoid slope at 5 :', round(slope(5), 5))
print('ten sigmoid layers :', 0.25 ** 10, '   ten ReLU layers:', 1.0 ** 10)
~~~
      ~~~out
sigmoid slope at 0 : 0.25
sigmoid slope at 5 : 0.00665
ten sigmoid layers : 9.5367431640625e-07    ten ReLU layers: 1.0
~~~
      <p>Ten layers of sigmoid leave less than a millionth of the blame for the first layer: the early layers effectively cannot learn. ReLU's slope is exactly 1 wherever the unit is open, so it passes blame through undiminished. That one property is why ReLU-style bends made much deeper networks trainable. Its own weakness we met in section 2: a unit stuck closed for every example gets zero blame and is dead for good.</p>`},
    {h:'The fix and its relatives', html:R`
      <p>Practical picks. <b>ReLU</b>: cheap and simple. <b>Leaky ReLU</b>: a tiny slope on the negative side, so a unit is never completely dead. <b>GELU</b> and <b>SiLU</b>: smooth versions of ReLU that let a little negative signal through; GPT-2 and BERT use GELU, and the Llama family uses SwiGLU, a gated variant built on SiLU (an extra "gate" path multiplies the signal, at the price of a third weight matrix). The differences between these modern bends are modest. The big step in history was leaving sigmoid and tanh behind for ReLU-like functions.</p>
      <p>Depth has a second remedy that you will meet inside every Transformer: the <b>residual connection</b>. Instead of replacing the signal at each layer, the layer <i>adds</i> its contribution to it. That creates an express lane running the whole depth of the network on which the slope is exactly 1, so blame can skip straight past the layers' multiplications.</p>`},
    {h:'Failure 3: the numbers drift', html:R`
      <p>Even with a perfect start, trouble returns while learning. Each layer's knobs keep changing, so the numbers a later layer receives keep changing their scale and offset: it is trying to learn from a moving target. Layers also get fed numbers on wildly different scales (an age of 40 next to an income of 50,000), which makes the step size impossible to choose well.</p>
      <p>Classical machine learning already knows the cure: <b>standardise</b> the numbers, subtracting their average and dividing by their spread. <b>Normalisation</b> layers do this inside the network, at every layer, as part of the machine. For a row of numbers [2, 4, 6, 8] the average is 5 and the spread 2.24, so the standardised row is [−1.34, −0.45, 0.45, 1.34]. And the answer does not care about the original scale:</p>
      ~~~python
import torch
x = torch.tensor([2., 4., 6., 8.])
norm = lambda v: (v - v.mean()) / v.std(unbiased=False)
print(norm(x))
print(norm(x * 1000))
~~~
      ~~~out
tensor([-1.3416, -0.4472,  0.4472,  1.3416])
tensor([-1.3416, -0.4472,  0.4472,  1.3416])
~~~
      <p>Think of auto-gain on a microphone: whatever level comes in, a standard level comes out. (In practice a tiny constant is added to the spread so a row of equal numbers does not divide by zero, and two learned knobs per feature let the network undo the standardisation if it wants to.) The families differ only in <i>which numbers are averaged together</i>. <b>BatchNorm</b> standardises each feature across the examples in the batch. <b>LayerNorm</b> standardises each example across its own features, ignoring the rest of the batch. <b>RMSNorm</b> is LayerNorm without the re-centring, slightly cheaper. See which numbers each one groups:</p>`},
    {lab:'norm'},
    {h:'Why LLMs use LayerNorm, and what that teaches you', html:R`
      <p>BatchNorm lets examples talk to each other: your answer depends slightly on who else was in the batch, and at serving time it falls back on remembered running averages instead. That is awkward for text, where sequences vary in length, batches can be tiny, and generation produces one token at a time. LayerNorm and RMSNorm look only at the example itself, so they behave identically in training and serving. Transformers therefore use LayerNorm (the original and GPT-2) or RMSNorm (Llama and many recent models).</p>
      <div class="sdeline"><b>As the engineer</b> when a model "behaves differently in production than in the notebook", suspect layers whose behaviour depends on a mode switch or on the batch: BatchNorm, dropout. Always call <code>model.eval()</code> before serving or measuring, and <code>model.train()</code> before training.</div>`},
    {h:'Failure 4: it memorises instead of learning', html:R`
      <p>A big network can memorise the training set: units co-adapt, each leaning on a specific partner, and the whole thing works on examples it has seen and falls apart on new ones. <b>Dropout</b> is a blunt, clever repair: during training, silence each unit at random (say half of them) on every step. Survivors are scaled up by $1/(1-p)$ so the layer's <i>average</i> signal is unchanged. No unit can rely on a particular partner being present, so each has to be useful on its own, like a team where anyone might be off sick on any given day.</p>
      ~~~python
import torch
torch.manual_seed(1)
drop = torch.nn.Dropout(p=0.5)
x = torch.ones(8)
print('training:', drop(x))
drop.eval()
print('eval    :', drop(x))
~~~
      ~~~out
training: tensor([2., 2., 2., 2., 0., 2., 2., 0.])
eval    : tensor([1., 1., 1., 1., 1., 1., 1., 1.])
~~~
      <p>In training some units are off and the rest doubled; in evaluation everyone shows up, unscaled. Where the analogy breaks: at test time the whole team works together, which no single training day looked like; the rescaling is what keeps the two behaviours consistent on average.</p>
      <div class="ask"><b>Pause</b> A model with dropout is deployed without calling <code>model.eval()</code>. What would users notice?</div>
      <p>The same prompt would give different outputs on different calls, and the quality would be a bit worse, because random units are being silenced on every request. A classic "works in the notebook, flaky in production" bug.</p>
      <div class="sdeline"><b>As the engineer</b> dropout is one of several answers to "train loss is great, validation loss is rising". The others: more (or more varied) data, a smaller model, weight decay (section 5), and stopping early at the validation minimum. Many large language models are pretrained with dropout off, because each text is seen only about once and there is little to memorise; dropout matters more for small datasets and fine-tuning on a few examples.</div>`}
   ],
   terms:[
    ['Initialisation','The random starting values of the knobs. Their scale decides whether the signal survives the layers.'],
    ['Vanishing / exploding','The signal (or the blame) shrinking towards 0 or growing without bound as it crosses many layers.'],
    ['Saturation / dead unit','A bend stuck in its flat region, passing almost no blame; a ReLU stuck closed passes exactly none.'],
    ['Normalisation','Re-centring and re-scaling numbers inside the network. BatchNorm: per feature across the batch. LayerNorm: per example across features.'],
    ['Residual connection','An express lane that adds a layer\'s output to its input, so blame can bypass the layer.'],
    ['Dropout','Randomly silencing units while training so none can rely on a particular partner.']],
   takeaways:[
    'Deep stacks fail in specific ways. Starting weights scaled to the layer width (about $1/\\sqrt{n}$, or $\\sqrt{2/n}$ for ReLU) keep the forward signal alive.',
    'The blame fades too: it is multiplied by the activation slope at every layer. Sigmoid\'s slope is at most 0.25, so each layer can cut the blame to a quarter or less; ReLU does not. A ReLU stuck closed is dead.',
    'Normalisation re-centres and re-scales numbers inside the network; LayerNorm/RMSNorm (per example) is the one used in LLMs.',
    'Dropout fights memorisation by silencing random units in training; switch it off with <code>model.eval()</code> when you serve.'],
   links:[['Karpathy — Building makemore Part 3: activations, gradients, BatchNorm','https://www.youtube.com/watch?v=P6sfmUTpUmc'],['Distill — Why momentum really works (and the dynamics of training)','https://distill.pub/2017/momentum/'],['Srivastava et al. — Dropout: a simple way to prevent neural networks from overfitting','https://jmlr.org/papers/v15/srivastava14a.html']],
   check:[
    [R`A new 20-layer network's loss is flat from step 0. Printing each layer's output spread shows 1.0 at the input, 0.01 after layer 3, and about 1e-12 at layer 20. What is wrong and what do you change?`, R`<p>The forward signal is fading: each layer shrinks it, so the last layers see essentially zeros and cannot produce anything useful (and blame cannot flow either). The starting weights are too small for the layer width. Use the width-aware recipe (about $1/\sqrt{n}$ for tanh, $\sqrt{2/n}$ for ReLU), or a library's default initialiser, and check that the printed spreads stay of order 1.</p>`],
    [R`After a run with a high learning rate, 60% of the units in one ReLU layer output exactly zero for every example in your validation set. What happened and what could you try?`, R`<p>Those units are dead: a big step pushed their inputs permanently negative, so they are closed for all examples, receive zero blame, and cannot recover. Try a lower learning rate or a warm-up, a leaky ReLU or a smooth bend like GELU, and check the initialisation. To monitor it, log the fraction of exactly-zero activations per layer.</p>`],
    [R`Your model has BatchNorm and dropout. In the notebook (evaluating one big batch) accuracy is 94%. In production, single requests arrive one at a time and answers look noisy and inconsistent. What do you check first?`, R`<p>Whether the model is in evaluation mode (<code>model.eval()</code>): in training mode dropout randomly silences units on every call, and BatchNorm uses the statistics of the current batch (a batch of one is meaningless) instead of its stored running averages. A longer-term answer for text and sequence models is a per-example normalisation (LayerNorm/RMSNorm), which does not depend on batch composition.</p>`]]},

  /* ------------------------------------------------------------------ 5 */
  {id:'steps', title:'Taking better steps',
   hook:'You know which way is downhill. How big a step? Too small and training takes a week; too big and you fly off the hill. The ground is bumpy and your measurements are noisy. Four repairs, in the order they were invented: batches, momentum, a stride per knob, and a schedule.',
   blocks:[
    {h:'Noisy blame, and the price of quieting it', html:R`
      <p>Nudging every knob by its mini-batch blame is called <b>stochastic gradient descent</b> (SGD). The blame from 32 examples is a noisy estimate of the blame over all your data. How noisy, and how does a bigger batch help? Fake a knob whose true blame is 1, with each example adding ±4 of noise:</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
g = rng.normal(1.0, 4.0, (200000, 64))       # per-example blame: true value 1, noise ±4
for B in (1, 4, 16, 64):
    print('batch', B, '→ noise', g[:, :B].mean(1).std().round(2))
~~~
      ~~~out
batch 1 → noise 4.0
batch 4 → noise 2.0
batch 16 → noise 1.0
batch 64 → noise 0.5
~~~
      <p>Four times the batch, half the noise. But four times the compute per step. Returns diminish quickly, which is why there is a sweet spot rather than "as big as possible".</p>
      <div class="sdeline"><b>As the engineer</b> batch size is a hardware and stability decision. A rule of thumb: a much bigger batch gives a cleaner direction, so you can usually take a larger step (re-tune the learning rate when you change it, never assume it carries over). Language-model training uses batches of millions of tokens, assembled from many GPUs; fine-tuning on one GPU often needs gradient accumulation (section 7) to reach a useful size.</div>`},
    {h:'A narrow valley: the zig-zag, and the heavy ball', html:R`
      <p>Picture a long, narrow canyon. The walls are steep, the floor slopes gently towards the exit. At almost any spot, the steepest way down points at the nearest wall, not along the floor. Take a big step and you bounce from wall to wall (and with a bit more, fly out); take a small, safe step and you creep along the floor. The loss surfaces of real networks are full of canyons like this.</p>
      <p>The repair is <b>momentum</b>: do not follow the blame directly; roll a heavy ball. The ball keeps a memory of where it was going, so the sideways kicks (which flip sign every step) cancel out, while the consistent push down the floor builds up speed.</p>
      ~~~pseudo
plain:     knob -= lr * blame
momentum:  velocity = 0.9 * velocity + blame;  knob -= lr * velocity
~~~
      <p>Measured, in a canyon 400 times steeper across than along (stopping when the loss falls below 0.001): plain steps, at the largest size that does not blow up, need 1,102 steps; one notch bigger and they diverge. Momentum needs 108 steps. Race them yourself:</p>`},
    {lab:'gd'},
    {h:'Adam: every knob gets its own stride', html:R`
      <p>Another problem: different knobs live on different terrain. The knob for a rare word's embedding gets blame only occasionally and small; the knob in a normalisation layer gets blame constantly and large. One step size cannot suit them all. <b>Adam</b> gives every knob its own: it keeps a running average of the knob's recent blame (momentum) and of its typical size, and divides one by the other. Steep terrain, short strides; flat terrain, long ones.</p>
      <div class="ask"><b>Pause</b> One knob's first blame is 0.001, another's is 1000. With the same learning rate, how far does Adam move each on its first step?</div>
      <p>The same distance: about one learning rate, for any blame size (try 0.001, 1 and 1000: the first step comes out as exactly 1.0 × the learning rate every time). Adam cares about the <i>direction and consistency</i> of the blame, not its absolute size. Each hiker adjusts their stride to the terrain under their own feet. In the canyon above, Adam (learning rate 0.3) needs 93 steps. Where the analogy breaks: each hiker carries two notebooks (two extra numbers per knob), so Adam needs two numbers of memory per parameter on top of the weight and its blame.</p>
      <p><b>AdamW</b> adds a gentle pull of every weight towards zero on each step ("weight decay"), applied separately so it does not get distorted by the per-knob scaling; it keeps weights small and fights memorisation. AdamW with a learning rate around $3\times10^{-4}$ to $10^{-3}$ is the standard default for transformers.</p>
      <div class="sdeline"><b>As the engineer</b> Adam's notes cost 8 bytes per knob in 32-bit, so a 7-billion-parameter model needs 56 GB just for them. If you ever fine-tune a big model and wonder why memory explodes, this is a large part of the answer (and one motive for methods that train only a few knobs, like LoRA).</div>`},
    {h:'The schedule: warm up, then cool down', html:R`
      <p>Even a good step size should not stay constant. At the very start, the optimiser's notes about each knob are guesses from a handful of noisy batches, and early blame is wild: big steps there do damage. So the learning rate starts at 0 and <b>warms up</b> over the first percent or so of training. Later, once you are near a good valley, large steps just make you jitter around the bottom, so the rate <b>decays</b> smoothly (a cosine-shaped curve is the usual choice) down to a small value. Big strides to travel, small ones to settle, like tuning a radio.</p>
      ~~~python
import math
def lr_at(t, T=1000, peak=6e-4, warm=100, floor=0.1):
    if t < warm: return peak * t / warm                                          # ramp up
    q = (t - warm) / (T - warm)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * q)))      # cosine down
print([f'{lr_at(t):.1e}' for t in (0, 50, 100, 300, 550, 1000)])
~~~
      ~~~out
['0.0e+00', '3.0e-04', '6.0e-04', '5.4e-04', '3.3e-04', '6.0e-05']
~~~
      <p>Zero, half the peak halfway through warm-up, the peak at step 100, then decaying to a tenth of the peak by the end.</p>`},
    {h:'Gradient clipping: a seatbelt', html:R`
      <p>One more problem is rare but nasty. Occasionally a batch is odd (a weird example, a numerical hiccup) and produces a blame vector far larger than usual. One huge step can throw the weights far away and waste thousands of steps recovering. The seatbelt: if the total length of the blame vector exceeds a limit, scale the whole thing down to the limit, keeping its direction. Normal steps are untouched.</p>
      ~~~python
import torch
w = torch.nn.Parameter(torch.zeros(2))
for g in ([30., 40.], [0.3, 0.4]):
    w.grad = torch.tensor(g)
    norm = torch.nn.utils.clip_grad_norm_([w], max_norm=1.0)
    print('length before', norm.item(), '→ after', [round(v, 2) for v in w.grad.tolist()])
~~~
      ~~~out
length before 50.0 → after [0.6, 0.8]
length before 0.5 → after [0.3, 0.4]
~~~
      <div class="sdeline"><b>As the engineer</b> the standard recipe for transformer training is AdamW, warm-up, cosine decay, and clipping at 1.0. Always log the learning rate and the gradient norm next to the loss: a loss spike is almost always preceded by a gradient-norm spike, and the batch at that step is the first thing to inspect. If you can tune only one hyperparameter, tune the learning rate, on a logarithmic grid (for example 1e-4, 3e-4, 1e-3), because it matters more than the rest put together.</div>`}
   ],
   terms:[
    ['SGD','Stochastic gradient descent: nudging the knobs by the blame of a random mini-batch.'],
    ['Momentum','Keeping a memory of the recent direction, like a heavy ball, so wobbles cancel and steady pushes build speed.'],
    ['Adam / AdamW','Gives every knob its own stride from its recent blame; the W adds a gentle pull of weights towards zero.'],
    ['Warm-up / decay','Start with tiny steps, ramp up to the peak, then shrink smoothly towards the end.'],
    ['Gradient clipping','Capping the length of the blame vector so one freak batch cannot throw the weights far away.'],
    ['Weight decay','A small constant pull of every weight towards zero, to keep weights modest.']],
   takeaways:[
    'Mini-batch blame is noisy; four times the batch halves the noise at four times the cost. Re-tune the learning rate when the batch changes.',
    'Momentum (a heavy ball) cancels zig-zag in narrow valleys; in the test canyon it needed 108 steps against 1,102 for plain steps.',
    'Adam gives each knob its own stride (the first step is about one learning rate whatever the blame size), at the cost of two extra numbers per knob.',
    'Use warm-up then decay, and clip the gradient norm. Log learning rate and gradient norm next to the loss.'],
   links:[['Distill — Why momentum really works','https://distill.pub/2017/momentum/'],['Sebastian Ruder — An overview of gradient descent optimization algorithms','https://www.ruder.io/optimizing-gradient-descent/'],['Google Research — Deep Learning Tuning Playbook','https://github.com/google-research/tuning_playbook']],
   check:[
    [R`You launch a transformer run with AdamW, peak learning rate 3e-3 and no warm-up. The loss is fine for 200 steps, then jumps and becomes NaN. Give two likely causes and two changes.`, R`<p>Likely causes: the peak learning rate is too high for this model, and starting at full rate with no warm-up lets the optimiser's still-unreliable notes drive huge early steps; a freak batch with a giant blame vector can finish the job. Changes: add a warm-up of a few hundred steps and lower the peak (try 3e-4 to 1e-3); clip the gradient norm at 1.0; also inspect the batch just before the blow-up and log the gradient norm.</p>`],
    [R`You raise the batch size from 32 to 128 for a stable training run. What happens to the noise in the blame, to the cost per step, and what should you do to the learning rate?`, R`<p>Four times the batch gives about half the noise, at four times the cost per step. The cleaner direction means you can usually take a bigger step, so try a higher learning rate (rules of thumb: roughly double for Adam-style optimisers, up to four times for plain SGD) and verify with a short run; do not assume the old value is still best.</p>`],
    [R`A 7-billion-parameter model uses 32-bit AdamW. How much memory do the optimiser's two extra numbers per knob need, and what does that tell you about fine-tuning on a single 24 GB GPU?`, R`<p>$7\times10^9\times2\times4$ bytes = 56 GB, already more than a 24 GB card, before the weights, blame and saved forward values. So full fine-tuning of such a model on one 24 GB GPU is out of reach; you shrink the problem instead (a smaller model, lower precision, or methods that train only a few extra knobs, like LoRA).</p>`]]},

  /* ------------------------------------------------------------------ 6 */
  {id:'shapes', title:'Shapes for data: images, sequences, and why attention won',
   hook:'An MLP treats a 28×28 image as 784 unrelated numbers. Shift the picture one pixel and, to the MLP, it is a different input entirely. Can we build in what we already know about pictures and sentences? Two classic answers, and the reason a third replaced them.',
   blocks:[
    {h:'Images: one small detector, walked everywhere', html:R`
      <p>Two facts about pictures: what matters is mostly local (an edge is a few neighbouring pixels), and a pattern means the same thing wherever it appears. A cat's ear is an ear in the top-left corner or the bottom-right. A plain MLP knows neither. So build both facts in: take one small grid of weights (a 3×3 <b>kernel</b>), slide it across the whole image, and at each position compute the same weighted sum. This is a <b>convolution</b>, and the same weights being reused everywhere is <b>weight sharing</b>. Here it is in one dimension: a detector that fires when the signal steps up (+1) or down (−1):</p>
      ~~~python
import numpy as np
signal = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0.])
edge = np.array([-1, 1.])                        # +1 where the signal steps up, -1 where it steps down
look = lambda s: np.correlate(s, edge, 'valid')
print(look(signal))
print(look(np.roll(signal, 2)))                  # same picture, shifted right by 2
~~~
      ~~~out
[ 0.  1.  0.  0. -1.  0.  0.  0.]
[ 0.  0.  0.  1.  0.  0. -1.  0.]
~~~
      <p>Shift the input and the pattern of detections shifts with it; nothing needs relearning. The saving is dramatic:</p>
      ~~~python
import torch, torch.nn as nn
dense = nn.Linear(784, 128)                      # an MLP layer reading a 28×28 image
conv = nn.Conv2d(1, 32, kernel_size=3)           # 32 little 3×3 detectors, reused at every position
print('dense layer :', sum(p.numel() for p in dense.parameters()), 'numbers')
print('conv layer  :', sum(p.numel() for p in conv.parameters()), 'numbers')
print('conv output shape:', tuple(conv(torch.zeros(1, 1, 28, 28)).shape))
~~~
      ~~~out
dense layer : 100480 numbers
conv layer  : 320 numbers
conv output shape: (1, 32, 26, 26)
~~~
      <p>Thirty-two different detectors cost 320 numbers, while a single dense layer on the same image costs about 100 thousand. The output is 32 "maps" of 26×26 detections (it shrinks by 2 because the window cannot hang over the border; zero-padding the border keeps it at 28×28; a stride of 2 slides the window two pixels at a time to shrink the map). Stack such layers and the detectors build on each other: edges, then textures and corners, then parts, then objects. Three 3×3 layers in a row see a 7×7 patch using 27 weights, where one 7×7 detector needs 49. Where the analogy "one guard walking every room" breaks: the network learns all 32 guards' checklists itself from the loss, nobody writes them.</p>`},
    {lab:'conv'},
    {h:'Sequences: carry a memory (RNN)', html:R`
      <p>Text, audio and time series are ordered, and what comes later depends on what came earlier. A <b>recurrent network</b> reads one item at a time and keeps a running summary (its <b>hidden state</b>): at each step it combines the new item with the previous summary into a new summary. The same small cell is reused at every step, like a convolution along time.</p>
      <p>It has two painful problems. First, to learn that word 1 affects the output at word 50, blame must travel back through 50 steps, and at each step it is multiplied by about the same factor. We have met this telephone game before:</p>
      ~~~python
for w in (0.9, 1.1):
    print('RNN, factor', w, 'per step → after 50 steps', f'{w**50:.3g}')
~~~
      ~~~out
RNN, factor 0.9 per step → after 50 steps 0.00515
RNN, factor 1.1 per step → after 50 steps 117
~~~
      <p>A hair under 1 and the long-range blame is about 0.5%; a hair over and it is 117 times too big. Second, step 50 cannot be computed before step 49, so you cannot use a GPU's thousands of cores across time.</p>
      <p>The fix for the first problem is the <b>LSTM</b> (long short-term memory). Add a conveyor belt (the cell state) that runs alongside, with small gates that decide what to put on it, what to remove and what to read off. If the "forget" gate stays close to 1, information, and blame, ride the belt almost untouched:</p>
      ~~~python
for f in (0.9, 0.99):
    print('LSTM forget gate', f, '→ after 100 steps', f'{f**100:.3g}')
~~~
      ~~~out
LSTM forget gate 0.9 → after 100 steps 2.66e-05
LSTM forget gate 0.99 → after 100 steps 0.366
~~~
      <p>With a gate at 0.99, over a third of the blame survives 100 steps. It is the same idea as the residual connection from section 4, an express lane for the signal. The second problem (strictly one step at a time) remained.</p>`},
    {h:'Why attention took over, and what survives', html:R`
      <p>The Transformer (next topic) removes the chain altogether: every position can look directly at every other position, so the path from word 1 to word 50 has length one, and all positions are computed at the same time, which is exactly what GPUs are good at. That combination of short paths and parallelism let language models scale to the sizes we see today.</p>
      <p>Much of what you have learned survives inside it: layers with a bend (the MLP block), residual connections, normalisation, the whole backprop-and-AdamW machinery. Convolutions survive in vision (even a Vision Transformer begins by cutting the image into patches with a convolution-like layer) and in audio front-ends. Recurrence is making a comeback in a different form: state-space models such as Mamba carry a fixed-size memory through a long sequence. Whether they will challenge transformers at scale is still an open, active question; do not take anyone's confident prediction either way.</p>
      <div class="sdeline"><b>As the engineer</b> choose the architecture from the shape of the data, and prefer starting from a pretrained model. Tabular data with 50 columns: a gradient-boosted tree baseline first (classical ML topic), a small MLP second. Photos with a couple of thousand labels: fine-tune a pretrained vision model (CNN or ViT), never train from scratch. Text: a pretrained transformer. One serving detail: a recurrent model keeps a fixed-size state per sequence, while attention keeps a growing cache of every previous token, which is a real memory cost for long contexts.</div>
      <div class="ask"><b>Pause</b> Your MLP digit classifier is great on centred digits but collapses when digits are shifted a few pixels. Which idea from this section addresses it, and why?</div>
      <p>The convolution: weight sharing makes a detector work at any position, so a shifted digit produces shifted detections instead of a completely different input vector. (Training with randomly shifted copies of the images, called augmentation, also helps and is often used together.)</p>`}
   ],
   terms:[
    ['Convolution / kernel','Sliding one small grid of weights across the input and computing the same weighted sum at every position.'],
    ['Weight sharing','Reusing the same few weights at every position: fewer knobs, and a pattern works anywhere.'],
    ['RNN / hidden state','Reads items one at a time, carrying a running summary that is updated at each step.'],
    ['LSTM','An RNN with a conveyor belt and gates, so information and blame can travel far without fading.'],
    ['Attention','Every position looks directly at every other: short paths and parallel computation. The next topic.']],
   takeaways:[
    'Convolutions build in "local pattern, same meaning anywhere": a small shared detector slid across the image. 32 detectors cost 320 numbers against about 100,000 for a dense layer.',
    'RNNs carry a memory step by step, but blame must cross every step (0.9 per step leaves 0.5% after 50) and nothing runs in parallel across time.',
    'LSTMs add a conveyor belt with a forget gate near 1; transformers replaced the chain with direct lookups between positions.',
    'Pick the architecture from the data shape, start from pretrained models, and remember the serving costs (state vs growing cache).'],
   links:[['CNN Explainer — an interactive convolutional network in your browser','https://poloclub.github.io/cnn-explainer/'],['Chris Olah — Understanding LSTM Networks','https://colah.github.io/posts/2015-08-Understanding-LSTMs/'],['Karpathy — The Unreasonable Effectiveness of Recurrent Neural Networks','https://karpathy.github.io/2015/05/21/rnn-effectiveness/']],
   check:[
    [R`You need a model that connects a word at position 1 with a word at position 100. With an RNN whose blame factor is 0.9 per step, how much of the blame arrives? What are two ways out?`, R`<p>$0.9^{100}\approx2.7\times10^{-5}$: practically none, so the model cannot learn that long-range link. Ways out: an LSTM, whose forget gate can stay near 1 (0.99 keeps about 37% over 100 steps), or attention, which connects the two positions directly (path length one) and runs in parallel.</p>`],
    [R`Pick an approach for each: (a) predicting customer churn from 50 spreadsheet columns; (b) classifying product photos with 2,000 labelled images; (c) summarising support tickets. Say why.`, R`<p>(a) Start with gradient-boosted trees, then maybe a small MLP: tabular data has no local-pattern structure for a CNN or a transformer to exploit. (b) Fine-tune a pretrained vision model: it already knows edges, textures and parts, and 2,000 labels are far too few to learn those from scratch. (c) Use a pretrained transformer language model (prompted or fine-tuned): language tasks need long-range context and large pretraining.</p>`],
    [R`A dense layer reading a $28\times28$ image has about 100,480 numbers. A convolution layer with 32 detectors of size 3×3 has 320. Where did the saving come from, and what do you give up?`, R`<p>From weight sharing and locality: each detector looks at only 9 pixels at a time and the same 9 weights are reused at every position. What you give up is flexibility: the layer can no longer treat pixels at different places as unrelated, which is a good assumption for images (the same pattern means the same thing anywhere) but a bad one for data without that structure.</p>`]]},

  /* ------------------------------------------------------------------ 7 */
  {id:'torch', title:'Running it for real: PyTorch, GPUs, precision',
   hook:'You understand the loop on three knobs. Now make it run on seven billion without melting the machine. Good news: the loop does not change. What changes is the plumbing around it: tensors, devices, memory and number formats.',
   blocks:[
    {h:'The same four moves, in PyTorch', html:R`
      <p>Everything you built appears under other names. A <b>tensor</b> is an n-dimensional array that also keeps receipts (autograd). A <b>module</b> (<code>nn.Module</code>) holds knobs and a forward recipe; layers compose into models. The optimiser object applies the nudge. Here is the whole loop, with the four moves marked, on a small XOR-like problem:</p>
      ~~~python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(256, 2)
y = ((X[:, 0] * X[:, 1]) > 0).long()               # needs a hidden layer, like XOR
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
for step in range(201):
    loss = F.cross_entropy(model(X), y)            # predict + score
    opt.zero_grad()                                # wipe last step's blame
    loss.backward()                                # assign blame
    opt.step()                                     # nudge every knob
    if step % 50 == 0: print(step, round(loss.item(), 3))
model.eval()
with torch.no_grad(): print('accuracy', (model(X).argmax(1) == y).float().mean().item())
~~~
      ~~~out
0 0.733
50 0.284
100 0.116
150 0.075
200 0.056
accuracy 0.9921875
~~~
      <p>Three habits to build now. <code>cross_entropy</code> takes raw scores (logits) and does the softmax itself, so never apply softmax first. <code>model.train()</code> / <code>model.eval()</code> switch dropout and BatchNorm between their two behaviours. And wrap evaluation in <code>torch.no_grad()</code> so no receipts are kept.</p>`},
    {h:'Why a GPU', html:R`
      <p>A network is mostly matrix multiplication, and every output number of a matrix product can be computed independently of the others. A CPU is a handful of master chefs; a GPU is ten thousand line cooks who each do one tiny, simple task at the same time. For this job the line cooks win by a huge margin: a data-centre GPU does on the order of 300 trillion 16-bit operations per second. That, more than any new idea, is why deep learning took off in the 2010s. The catch: the pantry (the CPU's memory) is far from the kitchen (the GPU's), and carrying ingredients back and forth is slow.</p>
      ~~~python
import torch
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
x = torch.randn(4096, 4096, device=device)       # create the data where the maths happens
print(device, (x @ x).shape)
~~~
      ~~~out
mps torch.Size([4096, 4096])
~~~
      <p>(This output is from an Apple-silicon laptop; on an NVIDIA machine it prints <code>cuda</code>.) The rules that follow: put the model and each batch on the device once, and keep them there; avoid calling <code>.item()</code> or printing tensors on every step, because each forces the CPU to wait for the GPU to catch up; use data-loader workers so the kitchen never waits for ingredients. With several GPUs, <b>data parallelism</b> gives each GPU a copy of the model and a slice of the batch, then averages their blame; when the model does not fit on one GPU, <b>sharding</b> (FSDP, ZeRO) splits the weights, blame and optimiser notes across GPUs.</p>
      <div class="sdeline"><b>As the engineer</b> a GPU sitting at 30% utilisation while the loss looks fine is almost never about the maths. Suspects, in order: data loading, a sync point like <code>.item()</code> every step, a batch too small to fill the chip, repeated copies between CPU and GPU.</div>`},
    {h:'Will it fit?', html:R`
      <div class="ask"><b>Pause</b> You want to train a 7-billion-knob model with AdamW in mixed precision. A 16-bit weight is 2 bytes. Estimate the memory for the knobs, their blame and the optimiser notes before reading on.</div>
      <p>Per knob: a 16-bit weight (2 bytes) and 16-bit blame (2), plus a 32-bit master copy of the weight (4) and Adam's two notes (4 + 4): 16 bytes. Compare with just running the model:</p>
      ~~~python
for n in (7, 13, 70):
    print(n, 'B params:', n * 2, 'GB to just run it (bf16);', n * 16, 'GB to train it (AdamW)')
~~~
      ~~~out
7 B params: 14 GB to just run it (bf16); 112 GB to train it (AdamW)
13 B params: 26 GB to just run it (bf16); 208 GB to train it (AdamW)
70 B params: 140 GB to just run it (bf16); 1120 GB to train it (AdamW)
~~~
      <p>A 7B model needs 112 GB to train, more than an 80 GB GPU, before counting the forward values saved for backprop, which grow with batch size and sequence length. The standard escapes: <b>shard</b> the state across GPUs (8 GPUs hold 14 GB each); <b>activation checkpointing</b> (store only a few forward values and recompute the rest when needed, trading roughly 30% extra compute for a big memory saving); <b>gradient accumulation</b> (run small micro-batches, sum their blame, step once; divide each micro-batch loss by their count), so micro-batch 8 × 16 accumulation steps × 4 GPUs gives an effective batch of 512; or avoid training every knob at all (LoRA, which you will meet in the fine-tuning topic).</p>`},
    {h:'Fewer bits, same learning (mixed precision)', html:R`
      <p>Halving the bits per number halves memory and roughly doubles speed, so most training runs use 16-bit numbers for the heavy matrix maths while keeping a 32-bit master copy of the weights. But there are two 16-bit formats, and they fail differently:</p>
      ~~~python
import torch
print(torch.finfo(torch.float16).max, torch.finfo(torch.bfloat16).max)
print('70000 in fp16:', torch.tensor(70000.).half().item(), ' in bf16:', torch.tensor(70000.).bfloat16().item())
print('1 + 0.001 in bf16:', (torch.tensor(1.).bfloat16() + torch.tensor(0.001).bfloat16()).item())
~~~
      ~~~out
65504.0 3.3895313892515355e+38
70000 in fp16: inf  in bf16: 70144.0
1 + 0.001 in bf16: 1.0
~~~
      <p><b>fp16</b> has finer precision but a small range: its biggest number is 65,504, so 70,000 overflows to infinity (and infinity becomes NaN soon after). <b>bf16</b> has the same huge range as 32-bit but coarse precision: 70,000 becomes 70,144, and adding 0.001 to 1 does nothing at all. That is why the master copy of the weights stays in 32-bit: a tiny nudge would simply vanish in a 16-bit weight. On modern GPUs use bf16 (no extra machinery); fp16 needs "loss scaling" to keep small blame from underflowing.</p>
      <div class="sdeline"><b>As the engineer</b> a quick cost estimate for any training run: about 6 floating-point operations per knob per training token. A 7-billion-knob model on a trillion tokens is $6\times7\times10^{9}\times10^{12}=4.2\times10^{22}$ operations. Divide by what your GPUs really achieve to see whether the run takes days or years, before you rent anything.</div>`}
   ],
   terms:[
    ['Tensor','An n-dimensional array with a shape, a number format and a device, that also records receipts for autograd.'],
    ['nn.Module / optimizer','The module holds knobs and a forward recipe; the optimiser applies the nudge and clears the blame.'],
    ['train() / eval() / no_grad()','Switch layers like dropout between training and serving behaviour; skip the receipts when you do not need blame.'],
    ['Mixed precision','16-bit numbers for heavy maths, 32-bit master weights for the tiny updates. bf16 has fp32\'s range; fp16 needs loss scaling.'],
    ['Sharding / FSDP','Splitting weights, blame and optimiser notes across several GPUs so a big model fits.'],
    ['Activation checkpointing','Recomputing some forward values during the backward pass instead of storing them.']],
   takeaways:[
    'The PyTorch loop is the four moves: loss → <code>zero_grad()</code> → <code>backward()</code> → <code>step()</code>. Use <code>train()</code>/<code>eval()</code> and <code>no_grad()</code> properly.',
    'GPUs win by doing thousands of simple operations at once; keep data on the device and avoid per-step syncs like <code>.item()</code>.',
    'Training costs about 16 bytes per knob (7B → 112 GB) against 2 to run it, before saved forward values. Shard, checkpoint, accumulate, or train fewer knobs.',
    'Use bf16 on modern GPUs; keep 32-bit master weights because a 16-bit weight cannot absorb tiny updates.'],
   links:[['PyTorch — Quickstart tutorial','https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html'],['Horace He — Making deep learning go brrrr from first principles','https://horace.io/brrr_intro.html'],['PyTorch — Automatic mixed precision','https://docs.pytorch.org/docs/stable/amp.html']],
   check:[
    [R`Will a 13-billion-parameter model fit for full training with mixed-precision AdamW on one 80 GB GPU? What are your options if you still need to train it?`, R`<p>No: 13 billion knobs × 16 bytes = 208 GB for weights, blame and optimiser state, before the saved forward values. Options: shard across several GPUs (at least three, in practice more); use activation checkpointing and accumulation to shrink the rest; or avoid training every knob, for example with LoRA, which trains a small set of extra knobs on top of frozen weights.</p>`],
    [R`Your loss goes to NaN a few hundred steps after switching a run from bf16 to fp16. What is the likely reason, and what are your options?`, R`<p>fp16's largest value is 65,504; activations or blame that exceed it overflow to infinity, which then becomes NaN, whereas bf16 shares 32-bit's huge range. Switch back to bf16 if the hardware supports it, or use fp16 with loss scaling and gradient clipping, and keep the master weights in 32-bit.</p>`],
    [R`Training uses a micro-batch of 8, 16 accumulation steps and 4 GPUs. What is the effective batch, what do you do to each micro-batch's loss, and why is the GPU only 30% busy while the loss looks healthy?`, R`<p>Effective batch: $8\times16\times4=512$ examples per update. Divide each micro-batch loss by 16 so the summed blame equals the average over the whole batch, and step and zero once per 16 micro-batches. Low utilisation with healthy loss is a plumbing issue, not a model one: check data loading (workers, pinned memory), a <code>.item()</code> or print on every step forcing syncs, a batch too small to occupy the chip, and unnecessary CPU↔GPU copies.</p>`]]},

  /* ------------------------------------------------------------------ 8 */
  {id:'debug', title:'When training silently goes wrong',
   hook:'In normal software a bug crashes or returns something obviously wrong. In deep learning, the code runs, the loss moves, and the model is quietly bad. How do you hunt a bug that never raises an error? With a routine of cheap checks, run in the right order, on a tiny problem, before you spend GPU hours.',
   blocks:[
    {h:'The routine', html:R`
      <p>Almost every training bug is silent because a network is forgiving: misaligned labels, a missing <code>eval()</code> or a mis-scaled input still gives you a number that goes down a little. The failure shows up weeks later as "the model is a bit worse than expected". The routine, popularised by Andrej Karpathy:</p>
      <ol><li><b>Look at the data.</b> Print raw examples with their labels, check class balance, look for duplicates and junk. Most "model problems" are data problems.</li>
      <li><b>Build the whole pipeline small</b>: tiny model, tiny dataset, fixed seed, training and evaluation both working.</li>
      <li><b>Check the loss at step zero</b> against what theory predicts.</li>
      <li><b>Overfit one batch</b> to nearly zero loss.</li>
      <li>Only then train on everything, and change <b>one thing at a time</b>.</li></ol>`},
    {h:'Checkup 1: the loss at step zero', html:R`
      <p>A network that knows nothing about $C$ equally likely classes should give each class probability $1/C$, so its loss is $\ln C$. If your first loss is far above that, the output layer starts out large, so the model is confidently <i>wrong</i> and the first hundred steps are wasted undoing it. If it is far below, something leaks the answer. The number is a free bug detector:</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
def cross_entropy(logits, target):
    z = logits - logits.max(1, keepdims=True)
    return -(z[np.arange(len(target)), target] - np.log(np.exp(z).sum(1))).mean()
target = rng.integers(0, 27, 1000)
print('expected ln(27) =', round(np.log(27), 3))
for spread in (0.01, 1, 10):
    print('logit spread', spread, '→ loss', round(cross_entropy(rng.normal(0, spread, (1000, 27)), target), 3))
~~~
      ~~~out
expected ln(27) = 3.296
logit spread 0.01 → loss 3.296
logit spread 1 → loss 3.845
logit spread 10 → loss 20.756
~~~
      <p>Tiny starting outputs give exactly the theoretical 3.296. Large ones report a loss of 20.8 on the same untrained model. For a vocabulary of 50,000 tokens the expected figure is $\ln50000=10.82$.</p>`},
    {h:'Checkup 2: overfit one batch', html:R`
      <p>Take one small batch (8 to 32 examples) and train on it repeatedly. A network with enough capacity can memorise a handful of points, so the loss must go to nearly zero. If it cannot, nothing else matters yet. Here the labels are partly random, so only memorisation can win:</p>
      ~~~python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(32, 2)
y = (X[:, 0] + torch.randn(32) > 0).long()             # labels partly random: only memorising can win
net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for it in range(301):
    loss = F.cross_entropy(net(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
    if it in (0, 25, 100, 300): print(it, round(loss.item(), 4))
~~~
      ~~~out
0 0.687
25 0.4056
100 0.1088
300 0.0021
~~~
      <p>It starts at 0.69 (that is $\ln2$, chance for two classes) and reaches 0.002.</p>
      <div class="ask"><b>Pause</b> The loss on one batch stalls at 0.4 and will not go lower. Is the fix "we need more data"?</div>
      <p>No. One batch needs no extra data; it needs a working pipeline. A stall here means a bug (inputs not reaching the model, labels misaligned, a frozen layer, no <code>backward()</code> or <code>step()</code>, a learning rate far off). What passing proves is only that the plumbing is connected: it does not prove the model generalises or that the labels are right.</p>
      <div class="sdeline"><b>As the engineer</b> the same move works for fine-tuning an LLM: before the big run, train on 10 to 20 examples until the loss is near zero and check the model reproduces them. If it cannot, suspect the chat template, the masking of labels, or the tokenizer, not the model size.</div>`},
    {h:'Reading the loss curve', html:R`
      <p>Plot training loss and validation loss against steps and match the shape against the patterns you now know:</p>
      <ul><li><b>Flat at $\ln C$:</b> learning rate far too low, parameters not handed to the optimiser, <code>backward()</code> or <code>step()</code> missing, inputs and labels misaligned, dead units. Run the one-batch test.</li>
      <li><b>Goes up or bounces wildly:</b> learning rate too high, no warm-up, missing normalisation. Divide the rate by 3–10, add warm-up and clipping.</li>
      <li><b>NaN:</b> learning rate too high, $\log(0)$ or division by zero, fp16 overflow, bad values in the data. Use the library's cross-entropy on logits, check inputs, prefer bf16.</li>
      <li><b>Spikes, then recovery:</b> an odd batch or a too-high peak rate. Clip, and inspect the batch just before the spike.</li>
      <li><b>Train falls, validation rises:</b> overfitting (more data, weight decay, dropout, smaller model, stop early).</li>
      <li><b>Both high and flat:</b> underfitting (bigger model, longer run, better rate).</li>
      <li><b>Validation <i>better</i> than training:</b> dropout or augmentation active only in training, or leakage between the sets.</li></ul>
      <p>Know the baseline, too. A model that ignores its input and predicts class frequencies scores the entropy of the labels: 0.693 for balanced binary data, but only 0.325 if 90% of the examples are one class. A "decent" loss of 0.33 there means <i>nothing has been learned</i>. Train each failure yourself and compare its curve with the diagnosis underneath:</p>`},
    {lab:'curves'},
    {h:'Silent bugs, with proof', html:R`
      <p><b>Shape bugs.</b> Subtracting a vector of shape (5,) from a column of shape (5,1) does not fail: broadcasting quietly builds a 5×5 table, and your "mean error" averages 25 wrong comparisons. <b>Double softmax.</b> The loss function applies softmax itself; feed it probabilities and it still runs, but gives a distorted loss that can never reach zero:</p>
      ~~~python
import torch, torch.nn.functional as F
z, t = torch.tensor([[2.0, 1.0, 0.1]]), torch.tensor([0])
print('right  :', round(F.cross_entropy(z, t).item(), 3))
print('softmax twice:', round(F.cross_entropy(F.softmax(z, 1), t).item(), 3))
print('best possible with softmax twice:', round(F.cross_entropy(torch.tensor([[1., 0., 0.]]), t).item(), 3))
print('shapes:', (torch.zeros(5) - torch.zeros(5, 1)).shape)
~~~
      ~~~out
right  : 0.417
softmax twice: 0.802
best possible with softmax twice: 0.551
shapes: torch.Size([5, 5])
~~~
      <p>With the double softmax even a perfect model sits at 0.551, so training plateaus at a loss that looks fine while the model is capped. The rest of the usual suspects: forgetting <code>eval()</code> when validating, statistics computed on the whole dataset including the validation part (leakage), not shuffling the data, labels shifted by one position, and a forgotten <code>zero_grad()</code>.</p>
      <p><b>NaNs</b> deserve their own story. Floats overflow: $e^{1000}$ is bigger than any number a computer can hold, so it becomes infinity, and infinity over infinity is NaN, which then poisons everything it touches. The textbook softmax does exactly that on large scores. The cure is to subtract the biggest score first, which changes nothing mathematically and keeps the largest exponent at $e^0=1$. Library losses do it for you, which is another reason not to write <code>log(softmax(x))</code> yourself.</p>
      ~~~python
import numpy as np
z = np.array([1000.0, 1000.5])
with np.errstate(over='ignore', invalid='ignore'):
    print('naive :', np.exp(z) / np.exp(z).sum())                  # exp(1000) overflows
s = np.exp(z - z.max())                                            # subtract the biggest first
print('stable:', (s / s.sum()).round(4))
~~~
      ~~~out
naive : [nan nan]
stable: [0.3775 0.6225]
~~~
      <div class="sdeline"><b>As the engineer</b> log, next to the loss: validation loss on one <i>fixed</i> set (so curves are comparable), gradient norm, learning rate, the fraction of dead units per layer, and a few generated samples read by eye (a loss can hide that every generated name starts with "zzz"). When a run goes NaN, find the first step it happens, dump that batch, and check inputs, learning rate, risky operations (<code>log</code>, division, hand-written softmax) and the number format, in that order. Finally, if a published recipe's loss curve does not match yours on its own dataset, assume you have a bug, not a modelling problem.</div>`}
   ],
   terms:[
    ['Initial-loss check','At the start, a $C$-class classifier should score about $\\ln C$. Far above or below means a bug.'],
    ['Overfit one batch','Train on 8–32 examples until the loss is near 0. Proves the plumbing is connected.'],
    ['Baseline loss','What a model scores by ignoring its input (predicting class frequencies). The number to beat.'],
    ['Overfitting / underfitting','Training good but validation poor or worsening / both poor.'],
    ['Silent bug','A bug that does not crash: broadcasting, misaligned labels, double softmax, missing eval().'],
    ['Max-subtraction trick','Subtracting the largest score before exponentiating, so softmax never overflows.']],
   takeaways:[
    'Work in order: look at the data → tiny end-to-end pipeline → loss at step zero ≈ $\\ln C$ → overfit one batch → full run → change one thing at a time.',
    'Loss-curve shapes point at causes: flat = rate too low or disconnected; bouncing/NaN = rate too high or numerics; train/validation splitting apart = overfitting.',
    'Know your baseline: predicting the class frequencies already scores the label entropy (0.325 for a 90/10 split).',
    'Pass raw logits to the loss, watch shapes, splits and <code>eval()</code> mode, and log gradient norm and samples, not just loss.'],
   links:[['Karpathy — A Recipe for Training Neural Networks','https://karpathy.github.io/2019/04/25/recipe/'],['Google Research — Deep Learning Tuning Playbook','https://github.com/google-research/tuning_playbook'],['Full Stack Deep Learning — Troubleshooting deep neural networks','https://fullstackdeeplearning.com/course/2022/lecture-3-troubleshooting-and-testing/']],
   check:[
    [R`A 10-class classifier reports an initial loss of 9.4. What should it be, and what is the likely cause?`, R`<p>About $\ln10=2.30$. A loss of 9.4 means the output scores start large, so the model begins confidently wrong. Make the last layer's starting weights small (and its bias zero) and check the input scaling. Fixing it saves the first stretch of training, which would otherwise be spent shrinking the scores.</p>`],
    [R`Training loss is 0.05 and falling while validation loss climbs from 0.6 to 0.9. Diagnose, and give two remedies. Then: what if validation were <i>better</i> than training?`, R`<p>Overfitting: the model is memorising. Remedies: more or more varied data, weight decay, dropout, a smaller model, early stopping at the validation minimum. Validation better than training is suspicious: dropout or augmentation active only during training can explain it (compare in <code>eval()</code> mode), or the two sets leak into each other (duplicates, statistics computed on everything).</p>`],
    [R`A binary classifier on data with 90% negative labels reports a steady training loss of 0.33. Is it learning?`, R`<p>No. Predicting the class frequencies already scores $-(0.9\ln0.9+0.1\ln0.1)=0.325$, so 0.33 means nothing beyond the base rates has been learned. You need a loss clearly below 0.325, and per-class metrics (such as recall on the rare class), to claim learning.</p>`]]},

  /* ------------------------------------------------------------------ 9 */
  {id:'why', title:'Why it works: bending, depth, features, landscapes',
   hook:'We built it, trained it and debugged it. But why should a pile of bent lines learn to read? Four honest answers, and one honest "nobody fully knows".',
   blocks:[
    {h:'One hidden layer can draw any curve', html:R`
      <p>Start with the hinge. A single ReLU neuron is flat, then rises at a chosen point. Add several hinges with chosen weights and you can bend a straight line wherever you like, producing a curve made of straight segments. With enough short segments you can trace any smooth curve, the way a polygon with many sides approximates a circle. That is the <b>universal approximation theorem</b>: one hidden layer with enough neurons can approximate any continuous function on a bounded region as closely as you want. Build $x^2$ out of hinges and watch the error:</p>
      ~~~python
import numpy as np
x = np.linspace(0, 1, 10001); f = lambda t: t ** 2
for N in (4, 8, 16):
    k = np.linspace(0, 1, N + 1); slope = np.diff(f(k)) / np.diff(k)      # straight pieces between knots
    y = slope[0] * x + sum((slope[i] - slope[i - 1]) * np.maximum(x - k[i], 0) for i in range(1, N))
    print(N, 'hinges → worst error', round(np.abs(y - f(x)).max(), 5))
~~~
      ~~~out
4 hinges → worst error 0.01562
8 hinges → worst error 0.00391
16 hinges → worst error 0.00098
~~~
      <p>Doubling the hinges divides the error by 4. Play with the neuron count in the lab and pick different targets:</p>`},
    {lab:'approx'},
    {h:'What the theorem does not say', html:R`
      <p>It is a statement about <i>existence</i>: some set of knobs exists. It says nothing about how many neurons you need (for a complicated function, astronomically many), whether training will <i>find</i> those knobs, or whether the result will <i>generalise</i> to inputs it has not seen. Think of it as "any shape can be built from enough Lego bricks": true, and no help with how many bricks, or where the instructions are.</p>
      <div class="ask"><b>Pause</b> If one hidden layer suffices in principle, why do large language models stack dozens of layers?</div>
      <p>Because a single layer would need an absurd number of neurons, and because a deep stack is easier to train and reuses its own work. That is the next story.</p>`},
    {h:'Depth makes it cheap: fold the paper', html:R`
      <p>Real-world things are built from parts: letters make words, words make sentences; edges make shapes, shapes make objects. A deep network reuses sub-results: each layer builds on the previous layer's output instead of starting from scratch. A clean demonstration is paper folding. Two ReLUs make a tent (up to the middle, then down). Feed the tent into another identical pair and the graph folds in half again, doubling the number of straight pieces for only two more neurons.</p>
      ~~~python
import numpy as np
tent = lambda x: 2 * np.maximum(x, 0) - 4 * np.maximum(x - 0.5, 0)       # two ReLUs make a tent
x = np.linspace(0, 1, 2**14 + 1); y = x.copy()
for L in range(1, 9):
    y = tent(y)                                                          # feed it back in
    s = np.sign(np.diff(y)); pieces = 1 + np.count_nonzero(s[1:] != s[:-1])
    if L in (1, 2, 4, 8): print(L, 'layers,', 2 * L, 'neurons →', pieces, 'straight pieces')
~~~
      ~~~out
1 layers, 2 neurons → 2 straight pieces
2 layers, 4 neurons → 4 straight pieces
4 layers, 8 neurons → 16 straight pieces
8 layers, 16 neurons → 256 straight pieces
~~~
      <p>Sixteen neurons in eight layers make 256 pieces; a single layer of 16 neurons makes at most 17. Depth multiplies, width only adds. That is what "deep" buys: the exponential reuse of earlier work.</p>`},
    {h:'Features: let the layers invent the description', html:R`
      <p>Remember the XOR committee: the hidden voters re-described the inputs so that the last step was a single line. That is the general story. In classical machine learning a person designs the features (to separate points inside a circle from points outside, hand the model $x^2$ and $y^2$). In deep learning the hidden layers <b>learn the features themselves</b> from raw data and the loss alone. In the lab, a tiny network is trained on XOR (or two moons); the left panel shows the original plane with its tangle, the right panel shows the same points in the hidden layer's coordinates, where one straight line separates them.</p>`},
    {lab:'manifold'},
    {h:'What deep networks learn at scale', html:R`
      <p>At scale the same pattern appears. In vision, early layers learn edge and colour detectors, middle layers textures and parts, late layers object categories, a hierarchy nobody programmed. In language models, directions in the internal vectors correspond to ideas: the arrow from "man" to "woman" is roughly the same as from "king" to "queen", and small probe classifiers can read grammar, sentiment and even a game board's state from a middle layer. Interpretability research works to turn these glimpses into a real understanding of what each part is doing. That is a young field: we can often point at a feature, but we cannot yet read a large model like a program.</p>`},
    {h:'The landscape: kinder than feared', html:R`
      <p>Another honest unknown: the <b>loss landscape</b>. With millions or billions of knobs, the landscape lives in that many dimensions, and the old fear was that training would get trapped in bad valleys. Practice and theory suggest something kinder. In very high dimensions, most flat spots are <i>saddles</i> (down in some direction), not traps, and noisy SGD with momentum slides off them. There are also countless equally good solutions, partly because shuffling the hidden neurons of a layer gives different knobs but exactly the same function:</p>
      ~~~python
import math
print(math.factorial(4), len(str(math.factorial(128))))
~~~
      ~~~out
24 216
~~~
      <p>Four hidden units already have 24 equivalent rearrangements; 128 have a number with 216 digits. Two training runs with different seeds will land on different weights that behave the same, which is normal, not a bug. Wide, flat valleys seem to generalise better than sharp ones, and noisy small-batch SGD, weight decay and learning-rate decay all nudge towards flatter regions, but the exact relationship is still debated. Why huge networks that could memorise everything nonetheless generalise is one of the field's open questions.</p>`},
    {h:'Why any of this is feasible: structure', html:R`
      <p>Finally, why is learning feasible at all? A table with only 10 bins per input would need $10^{10}$ cells for 10 inputs and $10^{784}$ for a 28×28 image. Real images occupy a minuscule structured corner of that space, and architectures like convolution, depth and attention (their "inductive bias") exploit that structure. The theorem guarantees expressiveness; structure plus data make learning practical.</p>
      <div class="sdeline"><b>As the engineer</b> "the network can represent anything" is cheap, and a network can also memorise any labels you give it. So never judge a model by training performance; build an evaluation on data it has not seen (the evals topic). If a model aces training and flunks held-out data, no theory will rescue it: it needs more or better data, regularisation, or a smaller model.</div>`},
    {h:'What to take into the build', html:R`
      <p>You now own the vocabulary and the instincts to build the project. Keep these in your head as you code:</p>
      <ul><li>The loop is predict → score → blame → nudge. When something is wrong, ask which move.</li>
      <li>Bend between layers; start knobs random and at a sensible scale; normalise; clip.</li>
      <li>Blame from different routes adds (<code>+=</code>), and the notebook must be wiped (<code>zero_grad</code>).</li>
      <li>Before trusting a run: step-zero loss ≈ $\ln C$, then overfit one batch.</li>
      <li>Read the loss curve like a chart, and change one thing at a time.</li></ul>`}
   ],
   terms:[
    ['Universal approximation','One hidden layer with enough neurons can approximate any continuous function. Says nothing about how many, or whether training finds them.'],
    ['Hinge / piecewise-linear','A ReLU neuron is a hinge; sums of hinges draw curves made of straight pieces.'],
    ['Depth efficiency','Some things need exponentially fewer neurons in a deep stack, because later layers reuse earlier work.'],
    ['Learned feature','A description of the input that a hidden layer works out itself because it makes the task easy.'],
    ['Saddle point','A flat spot that goes down in some directions: slows training, but is not a trap.'],
    ['Inductive bias','Built-in assumptions (local patterns, reuse, composition) that make learning from finite data possible.']],
   takeaways:[
    'A hidden layer of hinges can approximate any curve, but the theorem is silent on size, training and generalisation.',
    'Depth makes it cheap: 8 layers of 2 neurons make 256 pieces; one layer of 16 makes at most 17.',
    'Hidden layers learn the features: they re-describe the data so that the final step is easy. That replaced hand-designed features.',
    'Landscapes are kinder than feared (saddles, many equally good solutions), though why huge models generalise is still open. Always evaluate on unseen data.'],
   links:[['Chris Olah — Neural Networks, Manifolds, and Topology','https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/'],['Michael Nielsen — A visual proof that neural nets can compute any function','https://neuralnetworksanddeeplearning.com/chap4.html'],['Distill — Feature visualization','https://distill.pub/2017/feature-visualization/']],
   check:[
    [R`A teammate says "the universal approximation theorem proves a one-hidden-layer network can solve our problem, so we do not need a deeper one". What do you answer?`, R`<p>The theorem says suitable knobs exist, not that gradient descent will find them, not how many neurons are needed (for complex functions it can be astronomical), and not that the result generalises. Depth reuses earlier work: in the folding example 16 neurons in 8 layers make 256 pieces, where one layer of 16 neurons makes at most 17. In practice depth is what makes rich functions affordable and trainable.</p>`],
    [R`You train the same model twice with different random seeds. The weights differ completely, but both reach 91% validation accuracy. Is something wrong?`, R`<p>No. There are enormous numbers of equivalent solutions, for example any reordering of a layer's hidden neurons gives different knobs but exactly the same function (24 arrangements for 4 neurons, a 216-digit number for 128). Different seeds settle in different, equally good valleys. Only a big gap in quality between seeds would be worth investigating.</p>`],
    [R`Your model reaches 100% training accuracy but only 70% on held-out data. Does universal approximation or the loss-landscape argument say this will fix itself, and what do you do?`, R`<p>No. A network with enough capacity can fit any labels, so fitting the training set shows nothing about unseen data; it is memorisation. Look for more or better data, weight decay, dropout, a smaller model, early stopping, and stronger augmentation; and make sure your held-out set really is separate. Only the held-out measurement tells you whether the model has learned something that transfers.</p>`]]}
  ],
  next: R`
    <p>Build the machine you just read about, in four steps, following Karpathy's <i>Zero to Hero</i> videos 1–3. Python is enough; PyTorch is optional.</p>
    <ol><li><b>A tiny autograd engine.</b> Write a <code>Value</code> class that holds a number and its blame, remembers what produced it, and has a <code>backward()</code> that walks the receipts last-first. Check it on <code>a*b + a</code> (blame on <code>a</code> must be <code>b + 1</code>) and against PyTorch's answers.</li>
    <li><b>Train a tiny MLP on a toy dataset.</b> Wire neurons into layers with a bend between them, then run the loop: forward, wipe the blame, backward, nudge. First prove the plumbing by overfitting a handful of examples to near-zero loss.</li>
    <li><b>Build the bigram character model on names.</b> Predict each letter from the one before. A model that knows nothing should start near $\ln27\approx3.30$ (27 symbols). If the first loss is far above that, fix the starting scale of the output layer.</li>
    <li><b>Sample names from it.</b> Draw one character at a time from the model's probabilities until it says "end". Read the samples yourself.</li></ol>
    <p><b>Done when</b> your loss curve falls the way it does in the video and the names you sample look name-like. If it does not, go back through the routine: data, step-zero loss, overfit one batch, one change at a time.</p>`
};


