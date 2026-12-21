import D from './01-math-for-ai.js';
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ---------- small narrative labs (one idea each) ---------- */
const labs = {
...D.labs,

highdim:{html:`<div class="lab"><h3>Lab · Two random arrows, more and more dimensions</h3><p class="hint">Each bar counts how many of 1,000 random pairs of arrows had that cosine. With 2 numbers per arrow, a random pair can point almost anywhere. With hundreds of numbers, nearly every pair is close to perpendicular. Slide the dimension up and watch the hill shrink toward 0. The dashed line marks a cosine of 0.3.</p><canvas></canvas>
<div class="ctl">${slider('d','dimensions',0,8,1,0)}<button class="ghost" id="re">Draw new pairs</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,270),DIMS=[2,3,5,10,30,100,300,768,1536],N=1000,B=101,L=30,Rr=20,Tp=18,Bt=40;let seed=11,cache={};
 const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
 const gauss=()=>Math.sqrt(-2*Math.log(rnd()||1e-9))*Math.cos(2*Math.PI*rnd());
 function sample(d){if(cache[d])return cache[d];const h=new Array(B).fill(0);let ss=0,near=0;
  for(let n=0;n<N;n++){let p=0,na=0,nb=0;for(let i=0;i<d;i++){const a=gauss(),b=gauss();p+=a*b;na+=a*a;nb+=b*b}
   const c=p/Math.sqrt(na*nb);h[Math.min(B-1,Math.floor((c+1)/2*B))]++;ss+=c*c;if(Math.abs(c)<.1)near++}
  return cache[d]={h,sd:Math.sqrt(ss/N),near:near/N}}
 const px=c=>L+(c+1)/2*(x.W-L-Rr);
 function draw(){const c=col(),d=DIMS[val(root,'d')],S=sample(d),mx=Math.max(...S.h);
  root.querySelector('#dv').textContent=d;x.clearRect(0,0,x.W,x.H);
  const bw=(x.W-L-Rr)/B;S.h.forEach((v,i)=>{const h=v/mx*(x.H-Tp-Bt);x.fillStyle=c.acc;x.fillRect(L+i*bw,x.H-Bt-h,bw-.5,h)});
  line(x,L,x.H-Bt,x.W-Rr,x.H-Bt,c.axis);
  [-1,-.5,0,.5,1].forEach(k=>{line(x,px(k),x.H-Bt,px(k),x.H-Bt+5,c.axis);txt(x,k.toFixed(1),px(k)-10,x.H-Bt+20,c.mut)});
  txt(x,'cosine of the pair →',x.W/2-60,x.H-6,c.mut);
  line(x,px(.3),Tp,px(.3),x.H-Bt,c.org,2,[6,5]);txt(x,'0.3',px(.3)+6,Tp+12,c.org,'bold 13px sans-serif');
  read(root,`<span>${d} numbers per arrow</span><span class="c-acc">typical |cosine| of a random pair ≈ ${S.sd.toFixed(3)}</span><span>pairs within ±0.1 of perpendicular: ${(S.near*100).toFixed(0)}%</span><span class="c-org">a cosine of 0.3 is ${(.3/S.sd).toFixed(1)}× the usual wobble</span>`)}
 bind(root,draw);root.querySelector('#re').onclick=()=>{cache={};draw()};reg(draw);draw()}},

bend:{html:`<div class="lab"><h3>Lab · Why a network needs bends</h3><p class="hint">The dashed grey curve is what we want to copy. The solid line is a tiny network made of "hinge" units. First leave the box unticked and add as many units as you like: the answer is always one straight line. Now tick the box (a ReLU after every unit): each extra unit adds one bend, and the line starts to hug the curve.</p><canvas></canvas>
<div class="ctl">${slider('n','hinge units',1,10,1,4)}<label><input type="checkbox" id="relu"> allow bends (ReLU)</label></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,260),f=t=>1.6*Math.sin(1.5*t),Lm=20,Tm=16,W=x.W-2*Lm,H=x.H-2*Tm;
 const px=t=>Lm+(t+3)/6*W,py=v=>Tm+H/2-v/2.2*H/2;
 function draw(){const c=col(),n=val(root,'n'),on=root.querySelector('#relu').checked,K=Array.from({length:n+1},(_,j)=>-3+6*j/n);
  const s=K.slice(0,n).map((k,j)=>(f(K[j+1])-f(k))/(K[j+1]-k)),cf=s.map((v,j)=>j?v-s[j-1]:v);
  const act=v=>Math.max(0,v),y=t=>on?f(K[0])+cf.reduce((a,ck,j)=>a+ck*act(t-K[j]),0):f(K[0])+(f(K[n])-f(K[0]))/(K[n]-K[0])*(t-K[0]);
  x.clearRect(0,0,x.W,x.H);line(x,Lm,py(0),x.W-Lm,py(0),c.axis);
  x.beginPath();for(let t=-3;t<=3.001;t+=.03)t<-2.99?x.moveTo(px(t),py(f(t))):x.lineTo(px(t),py(f(t)));x.strokeStyle=c.mut;x.lineWidth=2;x.setLineDash([6,5]);x.stroke();x.setLineDash([]);
  x.beginPath();for(let t=-3;t<=3.001;t+=.03)t<-2.99?x.moveTo(px(t),py(y(t))):x.lineTo(px(t),py(y(t)));x.strokeStyle=c.acc;x.lineWidth=4;x.stroke();
  if(on)for(let j=1;j<n;j++)dot(x,px(K[j]),py(y(K[j])),5.5,c.org);
  let gap=0;for(let t=-3;t<=3;t+=.05)gap=Math.max(gap,Math.abs(y(t)-f(t)));
  read(root,`<span>${n} hinge unit${n>1?'s':''}</span><span class="c-org">${on?`bends in the line: ${n-1}`:'bends in the line: 0, always straight'}</span><span>biggest gap from the curve: ${gap.toFixed(2)}</span>`)}
 bind(root,draw);root.querySelector('#relu').onchange=draw;reg(draw);draw()}},

sampler:{html:`<div class="lab"><h3>Lab · Rolling the dice on the next word</h3><p class="hint">A model has scored six candidates for "The cat sat on the ___". Temperature reshapes the odds. Top-k and top-p cut away the unlikely tail (greyed out) before the dice are rolled. Then roll 200 words and see what actually comes out.</p><canvas></canvas>
<div class="ctl">${slider('T','temperature',.1,2.5,.05,1)}${slider('tp','top-p',.1,1,.05,1)}${slider('tk','top-k',1,6,1,6)}<button id="roll">Roll 200 words</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,640,270),names=['mat','sofa','floor','roof','moon','banana'],Z=[3,2.2,1.8,1,.2,-1];let counts=null;
 function model(){const T=val(root,'T'),tp=val(root,'tp'),tk=val(root,'tk'),m=Math.max(...Z),e=Z.map(z=>Math.exp((z-m)/T)),s=e.reduce((a,b)=>a+b),p=e.map(v=>v/s);
  const keep=p.map(()=>false);let cum=0;for(let i=0;i<p.length&&i<tk;i++){keep[i]=true;cum+=p[i];if(cum>=tp-1e-9)break}
  const ks=p.reduce((a,v,i)=>a+(keep[i]?v:0),0);return{p,keep,q:p.map((v,i)=>keep[i]?v/ks:0)}}
 function draw(){const c=col(),M=model();x.clearRect(0,0,x.W,x.H);
  M.p.forEach((v,i)=>{const X=36+i*98,k=M.keep[i],h=(k?M.q[i]:v)*170;
   x.fillStyle=k?c.acc:c.grid;x.fillRect(X,200-h,64,h);
   txt(x,k?(M.q[i]*100).toFixed(1)+'%':'cut',X+(k?8:18),192-h,k?c.txt:c.mut,'bold 14px ui-monospace,monospace');
   txt(x,names[i],X+(32-names[i].length*4.2),222,c.mut,'bold 13px sans-serif');
   if(counts)txt(x,'×'+counts[i],X+14,244,c.org,'bold 13px ui-monospace,monospace')});
  line(x,20,200,x.W-20,200,c.axis);
  read(root,`<span>${M.keep.filter(Boolean).length} of 6 words still in play</span><span class="c-acc">top word: ${(M.q[0]*100).toFixed(1)}%</span>`+(counts?`<span class="c-org">200 rolls → ${counts.map((v,i)=>v?names[i]+' '+v:'').filter(Boolean).join(', ')}</span>`:''))}
 bind(root,()=>{counts=null;draw()});
 root.querySelector('#roll').onclick=()=>{const M=model();counts=names.map(()=>0);for(let n=0;n<200;n++){let r=Math.random(),i=0;for(;i<5&&r>=M.q[i];i++)r-=M.q[i];counts[i]++}draw()};
 reg(draw);draw()}}
};

export default {
  id: 'math-for-ai',
  startAt: 0,
  title: 'Math for AI',
  summary: 'The handful of ideas under every LLM — arrows, matrices, slopes, chances, surprise and downhill steps — rediscovered one puzzle at a time, with what each one means when you build.',
  checkTitle: 'Can you reason about it? Think first, then open the answer',
  termsTitle: 'In plain words',
  labs,

  sections: [
  /* ------------------------------------------------------------------ 0 */
  {id:'map', title:'The map: a guessing game with a scoreboard',
   hook:'Cover the last word of “The cat sat on the ___”. You guessed <i>mat</i>, or <i>sofa</i>. That one skill is all a language model has. What machinery lets a computer do it well?',
   blocks:[
    {h:'The whole trick', html:R`
      <p>You didn’t guess one word: <i>mat</i> felt likely, <i>sofa</i> less, <i>moon</i> absurd. A <b>language model</b> writes that feeling down: for every word-piece it knows (a <b>token</b>; its <b>vocabulary</b> holds 30,000–200,000) it outputs a <b>probability</b>, all summing to 1.</p>
      <div class="ask"><b>Pause</b> If it predicts only <i>one</i> token, how does it write a paragraph?</div>
      <p>It picks one, glues it on, and guesses again: chat and code are that guess in a loop. Press Play; every stage is a chapter below.</p>`},
    {lab:'pipeline'},
    {h:'How do you teach a guesser?', html:R`
      <p>Build a machine with billions of adjustable dials (<b>parameters</b>; GPT-3 had 175 billion), set them randomly, then play on real text where the next word is known (about 300 billion tokens for GPT-3). After every guess:</p>
      ~~~pseudo
for each batch of text:
    probs = model(batch)             # guess: arrows, matrices, softmax
    loss  = -log(probs[true token])  # score: how surprised was it?
    grads = backprop(loss)           # blame: which way would each dial have helped?
    dials = dials - step * grads     # nudge: turn every dial a hair that way
~~~
      <p>Each line is a chapter: <b>§1 arrows</b>, <b>§2 matrices</b>, <b>§3 slopes</b>, <b>§4 chances</b>, <b>§5 surprise</b>, <b>§6 downhill</b>.</p>`},
    {kind:'example', h:'One guess, scored', html:R`
      <p>The model says <code>mat</code> 0.55, <code>sofa</code> 0.25, <code>roof</code> 0.15, <code>moon</code> 0.05; the truth was <code>mat</code>. Score: $-\ln 0.55 \approx 0.60$. Had it said 0.05: $\approx 3.0$, five times worse (why a <i>logarithm</i>? §5). Only a high chance for the real word is rewarded; nothing says “be factual”. The model is trained to be <i>likely</i>, not <i>correct</i>.</p>
      <div class="sdeline"><b>As the engineer</b> An API call is <i>inference</i>: dials frozen, one pass per output token, so latency and price grow with output length. A confident wrong answer is “a likely continuation”, not a bug; retrieval, validation and evals are the cures.</div>`}
   ],
   terms:[
    ['Token / vocabulary','A word-piece, and the model’s fixed list of them.'],
    ['Parameters','The adjustable dials inside the model.'],
    ['Training vs inference','Turning the dials on known text / using the finished model.'],
    ['Loss','How surprised the model was by the truth. Lower is better.']],
   takeaways:[
    'An LLM gives every possible next token a probability, picks one, repeats.',
    'Training is a loop: guess, score, blame, nudge.',
    'It is trained to be probable, not true; hence hallucination.'],
   links:[['3Blue1Brown — But what is a neural network?','https://www.3blue1brown.com/lessons/neural-networks'],['Karpathy — Intro to Large Language Models (video)','https://www.youtube.com/watch?v=zjkBMFhNj_g'],['3Blue1Brown — Transformers, the tech behind LLMs','https://www.3blue1brown.com/lessons/gpt']],
   check:[
    ['Your support bot invents an official-sounding refund policy. Why, and what does it change in the design?', R`<p>Such a policy is a very likely continuation, true or not. Don’t trust the model’s memory for facts that must be right: put the real policy in the prompt, tell it to answer only from it, and run evals.</p>`],
    ['A reply is 500 tokens. Roughly how many model runs, and what does that say about latency?', R`<p>About 500, one per token, so latency and cost scale with output length: “answer briefly” is a performance lever.</p>`],
    ['Same prompt twice, different answers. Broken?', R`<p>No. The model outputs probabilities and the system <i>samples</i> from them (§4).</p>`]]},

  /* ------------------------------------------------------------------ 1 */
  {id:'vectors', title:'Words as arrows',
   hook:'How would you teach a computer that “kitten” is close to “cat” and far from “carburettor”, without writing a dictionary?',
   blocks:[
    {h:'Simplest thing: score every word on a few questions', html:R`
      <table><tr><th></th><th>animal?</th><th>small?</th><th>mechanical?</th></tr>
      <tr><td>cat</td><td>0.9</td><td>0.6</td><td>0.0</td></tr><tr><td>kitten</td><td>0.9</td><td>0.9</td><td>0.0</td></tr><tr><td>carburettor</td><td>0.0</td><td>0.4</td><td>0.9</td></tr></table>
      <p>A list like <code>[0.9, 0.6, 0.0]</code> is a <b>vector</b>: a list, a point, an arrow from the origin. Real models learn the questions themselves: about 768 numbers per token (an <b>embedding</b>), so words used in similar places become similar arrows. Single numbers rarely mean anything; the geometry does. (Arrow arithmetic famously gives <i>king − man + woman ≈ queen</i>: roughly, not exactly.)</p>
      <p>To compare arrows, multiply matching numbers and add: the <b>dot product</b>. <i>cat·kitten</i> $=1.35$; <i>cat·carburettor</i> $=0.24$. It is big when arrows lean the same way, 0 when perpendicular (unrelated), negative when opposed: the shadow one arrow casts on the other, times that arrow’s length. Neurons and attention both run on it.</p>`},
    {h:'The trap: a long arrow is not a different direction', html:R`
      <p>Vocabulary <code>[cat, dog, pizza]</code>; documents as word counts; query “cat dog” $=[1,1,0]$. A: short pet note $[2,1,0]$. B: that note pasted 10 times $[20,10,0]$. C: long pizza review mentioning a cat $[8,0,40]$.</p>
      <div class="ask"><b>Pause</b> B is just A repeated. What does the raw dot product say?</div>
      <p>A 3, B 30, C 8: the pizza review beats the pet note purely for being <i>long</i>. An arrow carries <b>direction</b> (what it’s about) and <b>length</b> (how much stuff); the dot product mixes them. Divide out both lengths and only direction is left: <b>cosine similarity</b>, from −1 (opposite) through 0 (unrelated) to 1 (same).</p>
      ~~~python
def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

for name, d in {"A": [2,1,0], "B": [20,10,0], "C": [8,0,40]}.items():
    print(name, np.array([1,1,0]) @ d, round(cosine([1,1,0], d), 3))
~~~
      ~~~out
A 3 0.949
B 30 0.949
C 8 0.139
~~~
      <p>A and B tie; C drops to 0.139 since most of its words say “pizza”. Try the nine words below.</p>`},
    {lab:'embed'},
    {h:'What does a cosine of 0.3 mean?', html:R`
      <p>In 2-D, random arrows often point somewhat alike; in 768-D almost never. Over 20,000 random pairs the typical wobble around 0 is 0.705 in 2-D, 0.126 in 64-D, 0.036 in 768-D, so 0.3 in 768-D is about eight wobbles from chance: strong. (Same effect makes raw dot products grow like $\sqrt d$ with size, 1.4 → 8.0 → 27.6; attention divides by $\sqrt d$ to compensate.)</p>`},
    {lab:'highdim'},
    {h:'Search by meaning', html:R`
      <p>Embed every document once, embed the question, return the nearest arrows. Pre-scale stored arrows to length 1 and cosine <i>is</i> the dot product: a million documents scored in one matrix multiplication.</p>
      ~~~pseudo
doc_vecs = [embed(doc) for doc in documents]   # once, stored
q        = embed("how do I reset my password?")
return the documents with the top-k of cosine(q, v)
~~~
      <div class="sdeline"><b>As the engineer</b> Use the <i>same</i> embedding model for documents and queries; swapping models means re-embedding everything. A cosine threshold is per-model: calibrate it on your own good and bad pairs. A million 768-number float32 vectors is about 3 GB. And cosine says “same topic”, not “has the answer” (<i>I love it</i> and <i>I hate it</i> score close): measure retrieval separately, consider a reranker.</div>`}
   ],
   terms:[
    ['Vector','A list of numbers; also a point, also an arrow.'],
    ['Embedding','A vector the model learned to stand for a token or text.'],
    ['Dot product','Multiply matching numbers, add: how much two arrows agree, scaled by length.'],
    ['Cosine similarity','Dot product with lengths divided out: pure direction, −1 to 1.']],
   takeaways:[
    'Embeddings turn meaning into geometry: similar meaning, similar direction.',
    'Dot product mixes direction and length; cosine keeps direction only.',
    'Judge a cosine against the model’s usual spread; chance is near 0 in high dimensions.'],
   links:[['3Blue1Brown — Dot products and duality','https://www.3blue1brown.com/lessons/dot-products'],['Jay Alammar — The Illustrated Word2vec','https://jalammar.github.io/illustrated-word2vec/'],['3Blue1Brown — Vectors','https://www.3blue1brown.com/lessons/vectors']],
   check:[
    ['Your vector search ranks long, rambling documents first. What do you check?', R`<p>Whether the score is a raw dot product over unequal lengths, which hands long documents a bonus. Normalise (or use cosine), and confirm query and documents share one embedding model.</p>`],
    ['“Cosine 0.31 means 31% similar.” Respond.', R`<p>Not a percentage. In 768-D random pairs sit near 0 (±0.04), so 0.31 is strong; for a model that squeezes everything into 0.7–0.9 it’s poor. Look at the score distribution on known good and bad pairs.</p>`],
    ['You swap in a new embedding model but keep last month’s stored vectors. Result?', R`<p>Garbage (or a dimension error): each model has its own coordinate system. Re-embed the corpus.</p>`]]},

  /* ------------------------------------------------------------------ 2 */
  {id:'matrices', title:'Matrices: machines that move space',
   hook:'You hold a word as 768 numbers. How do you let the machine <i>change</i> that arrow, say nudge “cat” toward “cat as the subject here”?',
   blocks:[
    {h:'Simplest thing, watch it fail', html:R`
      <p>Add a fixed list? Everything slides the same way. Multiply each number by its own weight? That stretches, but nothing mixes. We want each output to be a weighted vote over <i>all</i> inputs: a dot product with a row of weights. Stack the rows and you have a <b>matrix</b>; matrix × vector is one dot product per row, each row a little detector:</p>
      $$\begin{bmatrix}2&0\\1&3\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}2\cdot1+0\cdot2\\ 1\cdot1+3\cdot2\end{bmatrix}=\begin{bmatrix}2\\7\end{bmatrix}$$
      <div class="analogy"><b>Picture it:</b> a grid on a rubber sheet. A matrix stretches, rotates or leans the whole sheet; lines stay straight, the origin stays put; the two axis arrows land on the matrix’s columns. (It breaks in that a matrix can’t fold the sheet, and real layers have hundreds of dimensions.) Try <b>Collapse</b> below: the grid flattens onto a line and there’s no way back. That’s a <b>determinant</b> of 0: area scaled to zero, information destroyed.</div>`},
    {lab:'mat'},
    {h:'A layer is exactly this', html:R`
      <p>A <b>layer</b> computes $\mathbf{y}=W\mathbf{x}+\mathbf{b}$. With $W=\begin{bmatrix}0.5&-1&2\\1&0&0.5\end{bmatrix}$, $\mathbf x=[1,2,3]$, $\mathbf b=[0.1,-0.2]$: $\mathbf y=[4.6,\,2.3]$. An LLM layer maps 4,096 numbers to 4,096: $4096\times4096=16{,}777{,}216$ dials in one matrix. Shape rule: $(m\times n)$ times $(n\times p)$ needs matching inner numbers and gives $(m\times p)$. A whole batch of tokens is one multiplication, which GPUs are built for.</p>
      ~~~python
X = np.random.randn(32, 768)       # 32 tokens, 768 numbers each
W = np.random.randn(768, 3072)
print((X @ W).shape)
try:
    X @ W.T                        # wrong way round
except ValueError:
    print("shapes", X.shape, "and", W.T.shape, "cannot multiply")
~~~
      ~~~out
(32, 3072)
shapes (32, 768) and (3072, 768) cannot multiply
~~~`},
    {h:'The trap: a stack of matrices is one matrix', html:R`
      <div class="ask"><b>Pause</b> You stack 100 matrix layers. How much more expressive than one? (Not at all.)</div>
      <p>$A$ then $B$ is the single matrix $BA$. The cure is a bend between layers: <b>ReLU</b>, $\max(0,z)$, negatives become 0. With $\mathbf x=[1,2]$, $W_1=\begin{bmatrix}1&-2\\0&1\end{bmatrix}$, $W_2=\begin{bmatrix}1&1\\1&0\end{bmatrix}$: $W_1\mathbf x=[-3,2]$; straight on, $W_2$ gives $[-1,-3]$; with ReLU, $[-3,2]\to[0,2]$ and $W_2$ gives $[2,0]$. The bend lets a network make curved, conditional decisions: “matrix → bend → matrix → bend” is a neural network.</p>`},
    {lab:'bend'},
    {h:'Eigenvectors, rank and LoRA', html:R`
      <p>Some arrows aren’t turned by a matrix, only stretched: <b>eigenvectors</b>. For $\begin{bmatrix}2&1\\1&2\end{bmatrix}$, $(1,1)$ comes out 3× longer and $(1,-1)$ unchanged: the matrix’s natural axes (PCA finds such axes in data). <b>Rank</b> counts how many directions a matrix truly uses (SVD: rotate → stretch → rotate; the stretches say which matter): a 3×4 table made from one column times one row has rank 1, twelve entries but seven numbers of information.</p>
      <p>That is <b>LoRA</b>: rather than change all $4096\times4096$ dials, learn the change as two skinny matrices, $4096\times8$ and $8\times4096$: 65,536 numbers, 0.39% of the original.</p>
      <div class="sdeline"><b>As the engineer</b> Weights are bytes: a 7B model at 2 bytes each is 14 GB (about 3.5 GB at 4 bits), before the conversation’s own memory. On “out of memory”, count parameters × bytes first; read shapes as <code>(batch, tokens, dims)</code>. LoRA is why fine-tuning is affordable: you train and store a sliver, not a copy.</div>`}
   ],
   terms:[
    ['Matrix','A grid of numbers: one dot-product detector per row.'],
    ['ReLU','Negatives become 0: the bend that stops layers collapsing into one.'],
    ['Determinant','How much a matrix scales area; 0 means squashed flat, irreversible.'],
    ['Eigenvector','A direction a matrix only stretches, never turns.'],
    ['Low rank','Few directions matter, so it compresses: the basis of LoRA.']],
   takeaways:[
    'A layer is $W\\mathbf x+\\mathbf b$: many dot products at once. Check shapes first.',
    'Without a bend like ReLU, any stack of layers is one matrix.',
    'Low rank means cheap to fine-tune (LoRA).'],
   links:[['3Blue1Brown — Linear transformations and matrices','https://www.3blue1brown.com/lessons/linear-transformations'],['3Blue1Brown — Eigenvectors and eigenvalues','https://www.3blue1brown.com/lessons/eigenvalues'],['Chris Olah — Neural Networks, Manifolds, and Topology','https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/']],
   check:[
    ['Your code raises “shapes (32,768) and (3072,768) not aligned”. What’s likely wrong?', R`<p>The weight is stored as $(3072\times768)$ but the code needs $(768\times3072)$: inner sizes differ. Transpose it so the result is $(32\times3072)$.</p>`],
    ['Does a 7B model in 16-bit fit on a 16 GB GPU for inference? Options?', R`<p>Weights alone are $7\times10^9\times2$ B = 14 GB: barely, with almost no room to work. At 4 bits it’s about 3.5 GB; measure the accuracy cost on your task.</p>`],
    ['LoRA rank 16 on a $2048\\times2048$ matrix: numbers trained versus full?', R`<p>Full 4,194,304; LoRA $2048\cdot16+16\cdot2048=65{,}536$: 1/64, about 1.6%.</p>`]]},

  /* ------------------------------------------------------------------ 3 */
  {id:'slopes', title:'Slopes: which way is downhill?',
   hook:'You’re blindfolded on a hillside with a billion directions to step in, feeling only the ground under your feet. How do you find the valley?',
   blocks:[
    {h:'One dial first: nudge it and look', html:R`
      <p>Tiniest model: guess $\hat y=w\cdot x$, with $x=3$, truth 10, dial $w=2$. Guess 6, error −4, loss (squared error) 16. Turn $w$ up a hair and the loss <i>falls</i>, by about 24 times the hair. That ratio is the <b>derivative</b>, the slope: −24. Its sign says which way (negative: raise $w$), its size how steep, zero means flat (bottom, top or saddle). You can check any slope by nudging:</p>
      ~~~python
f = lambda w: (w * 3 - 10) ** 2       # the loss as a function of the dial
h = 1e-5
print((f(2 + h) - f(2 - h)) / (2 * h))
~~~
      ~~~out
-24.00000000042368
~~~
      <div class="ask"><b>Pause</b> Slope −24: turn the dial up or down? (Up: always move against the slope’s sign.)</div>`},
    {h:'The chain rule, and why backprop works', html:R`
      <p>The loss is a chain: dial → guess → error → loss. If gear 1 drives gear 2 at 3:1 and gear 2 drives gear 3 at 2:1, gear 1 drives gear 3 at 6:1. Slopes along a chain multiply: $2\cdot(-4)\times3=-24$ ✓. That’s the <b>chain rule</b>.</p>
      <p>A network is an enormously long chain. <b>Backpropagation</b> multiplies local slopes backward from the loss, reusing work, so one backward sweep gives <i>every</i> dial’s slope (for $L=(wx+b-y)^2$ at $w=2,b=1$: loss 9, slopes −18 and −6). Nudging each dial instead costs two model runs per dial: for a billion dials, two billion runs per step.</p>`},
    {h:'A billion dials: the gradient is an uphill arrow', html:R`
      <p>Take each dial’s slope with the others held still (a <b>partial derivative</b>) and list them all: the <b>gradient</b>. Read it as an arrow pointing where the loss climbs fastest, its length the steepness; to lower the loss, walk the other way. For the bowl $x^2+3y^2$ at $(1,1)$ it is $(2,6)$: mostly uphill in $y$. (The foggy hill is 2-D; real landscapes have billions of dimensions, same rule.)</p>`},
    {lab:'grad'},
    {h:'Jacobians and dead dials', html:R`
      <p>With several outputs you need a row of slopes per output: the <b>Jacobian</b>, a table of “each output’s slope against each input”. Bookkeeping for the chain rule, nothing more.</p>
      <div class="ask"><b>Pause</b> One weight’s gradient is exactly 0 on every example. Meaning? (Often a “dead” ReLU that outputs 0 always: the dial has no influence.)</div>
      <div class="sdeline"><b>As the engineer</b> Backprop needs the forward run’s numbers, so training stores them and uses several times the memory of inference (<i>activation checkpointing</i> trades compute for it); inference turns gradients off. Test any custom operation against the nudge check: when they disagree, the hand-derived one is nearly always wrong. With LoRA only the small adapter gets gradients.</div>`}
   ],
   terms:[
    ['Derivative','Change in output per tiny change in input: the slope.'],
    ['Gradient','All the slopes together: an arrow pointing steepest uphill.'],
    ['Chain rule','Along a chain, local slopes multiply.'],
    ['Backpropagation','Chain rule run backwards: every dial’s slope in one sweep.']],
   takeaways:[
    'A slope says which way and how hard to turn a dial; the gradient does it for every dial.',
    'Backprop is the chain rule done backwards once, which makes training feasible.',
    'Nudge-and-look is the best test of gradient code.'],
   links:[['3Blue1Brown — Backpropagation, intuitively','https://www.3blue1brown.com/lessons/backpropagation'],['Chris Olah — Calculus on Computational Graphs: Backpropagation','https://colah.github.io/posts/2015-08-Backprop/'],['Karpathy — Building micrograd (video)','https://www.youtube.com/watch?v=VMj-3S1tku0']],
   check:[
    ['In the one-dial example, what’s the slope at $w=5$ and which way should $w$ move?', R`<p>Guess 15, error 5, slope $2\cdot5\cdot3=30$. Positive: raising $w$ raises the loss, so lower it (toward $10/3\approx3.33$).</p>`],
    ['Your hand-derived gradient says +18; nudging says −18.0000. Conclusion?', R`<p>Magnitude agrees, sign is off: a sign slip in the derivation. Trust the nudge.</p>`],
    ['A teammate wants to train by nudging each weight and re-measuring the loss. Why is that hopeless at 1B parameters?', R`<p>Two forward runs per weight is about two billion runs per step. Backprop needs roughly one forward run and one backward sweep.</p>`]]},

  /* ------------------------------------------------------------------ 4 */
  {id:'probability', title:'Chances: from raw scores to a word',
   hook:'The last layer hands you raw scores: 2.0 for <i>mat</i>, 1.0 for <i>sofa</i>, 0.1 for <i>roof</i>. You need chances that add to 100%. What’s the simplest way?',
   blocks:[
    {h:'Chances, and Bayes by counting people', html:R`
      <p>A <b>probability</b> is a fraction of the time; outcomes add to 1. Independent events <i>multiply</i> (two heads: 0.25). A <b>conditional</b> $P(A\mid B)$ is “among the times $B$ happened, how often $A$?”. Chain them and you get what an LLM models: $P(\text{the cat sat})=P(\text{the})\cdot P(\text{cat}\mid\text{the})\cdot P(\text{sat}\mid\text{the cat})$, each factor one next-token guess.</p>
      <p>A trap: 1% of people have a disease; the test catches 90% of the sick but wrongly flags 9% of the healthy. You test positive; gut says 90%. Count 1,000 people: 10 sick, 9 positive; 990 healthy, about 89 positive. Of 98 positives, 9 are sick: <b>about 9%</b>. How common it was <i>before</i> the evidence (the <b>prior</b>) matters as much as the evidence.</p>`},
    {lab:'bayes'},
    {h:'Scores to chances: simplest thing first', html:R`
      <p>Divide each score by the total? $[2.0,1.0,0.1]$ gives $[0.645,0.323,0.032]$, until a score is negative and you get a negative “probability”. Repair: <b>exponentiate</b> first (always positive, stretches gaps): $e^{2.0}=7.389$, $e^{1.0}=2.718$, $e^{0.1}=1.105$; total 11.21; chances $[0.659,\,0.242,\,0.099]$. That is <b>softmax</b>; raw scores are <b>logits</b>. Only the gaps matter: +1 on a logit multiplies its odds by $e\approx2.7$; +1 on all changes nothing.</p>
      ~~~python
def softmax(z, T=1.0):
    z = np.array(z) / T
    e = np.exp(z - z.max())          # subtracting the max avoids overflow, same answer
    return e / e.sum()

print(softmax([2.0, 1.0, 0.1]).round(3))
print(softmax([2.0, 1.0, 0.1], T=0.5).round(3))
print(softmax([2.0, 1.0, 0.1], T=2).round(3))
~~~
      ~~~out
[0.659 0.242 0.099]
[0.864 0.117 0.019]
[0.502 0.304 0.194]
~~~
      <p><code>T</code> is <b>temperature</b>: divide the scores by it first. Cold: the leader hogs the chance. Hot: flatter, more adventurous. T → 0 always gives the top word; T → ∞ makes all words equally likely.</p>
      <p><b>Greedy</b> takes the top word (steady, repetitive). <b>Sampling</b> rolls a weighted die (varied, but sometimes junk from the tail). So chop the tail first. With $[0.50,\,0.30,\,0.10,\,0.06,\,0.04]$: <b>top-k = 2</b> keeps two, rescaled to $[0.625,\,0.375]$; <b>top-p = 0.9</b> keeps the smallest group adding to 0.9 or more ($0.5+0.3+0.1$), rescaled to $[0.556,\,0.333,\,0.111]$. Top-p adapts: one word when confident, many when unsure.</p>`},
    {lab:'sampler'},
    {h:'Averages and wobble', html:R`
      <p>The <b>expectation</b> is the long-run average (fair die: 3.5); the <b>variance</b> the typical squared wobble (about 2.92). Training’s loss is an average over all possible text, so we estimate it from a small random batch: it wobbles, and bigger batches wobble less. Weights start as small random draws from a bell curve (a <b>Gaussian</b>, centre 0, spread ≈ 0.02).</p>
      <div class="ask"><b>Pause</b> A guardrail catches 95% of attacks and flags 5% of normal requests; attacks are 1% of traffic. A request is flagged: how likely an attack? (Of 1,000: 9.5 caught, 49.5 innocents flagged → 9.5/59 ≈ <b>16%</b>.)</div>
      <div class="sdeline"><b>As the engineer</b> Temperature 0 (or near) for extraction, classification and tool calls; higher for brainstorming. Even at 0, hardware and batching can cause tiny differences. Vendors typically advise changing temperature <i>or</i> top-p, not both. APIs can return <b>log-probabilities</b>, the model’s own chances: a rough confidence signal (it can be confidently wrong). And mind base rates: a “95% good” detector can be wrong most times it fires.</div>`}
   ],
   terms:[
    ['Conditional probability','$P(A\\mid B)$: chance of $A$ among the times $B$ happened.'],
    ['Prior','How likely something was before the evidence.'],
    ['Softmax','Exponentiate scores, divide by the total: chances summing to 1.'],
    ['Temperature','Divides scores first: low predictable, high adventurous.'],
    ['Top-k / top-p','Cut the unlikely tail, rescale, then roll the dice.']],
   takeaways:[
    'An LLM learns the chance of the next token given what came before.',
    'Bayes: count the people; the prior matters as much as the evidence.',
    'Softmax, temperature, top-k and top-p are exactly the knobs in LLM APIs.'],
   links:[['3Blue1Brown — Bayes theorem','https://www.3blue1brown.com/lessons/bayes-theorem'],['Seeing Theory — interactive probability','https://seeing-theory.brown.edu/'],['Jay Alammar — The Illustrated GPT-2 (see top-k sampling)','https://jalammar.github.io/illustrated-gpt2/']],
   check:[
    ['Your pipeline parses model JSON and 1 in 20 outputs fails. Which settings do you look at?', R`<p>Lower temperature and/or top-p so odd tail tokens aren’t picked; use the provider’s structured-output mode if any; keep a retry or repair step, since less randomness reduces failures but doesn’t end them.</p>`],
    ['Logits 5.0 and 4.0: probabilities? What if you add 100 to both?', R`<p>$1/(1+e^{-1})\approx0.731$ and $0.269$. Adding 100 changes nothing: only gaps matter (hence “subtract the max” in code).</p>`],
    ['A report calls your abuse classifier “99% accurate”; 99% of traffic is harmless. Suspicious?', R`<p>Yes: always answering “harmless” is also 99% accurate. Ask for precision and recall, on data where the rare class is well represented.</p>`]]},

  /* ------------------------------------------------------------------ 5 */
  {id:'surprise', title:'Surprise: the score the model trains on',
   hook:'The model said 55% for <i>mat</i>, and <i>mat</i> was right. How do you score a guess so that every improvement, however tiny, shows up on the scoreboard?',
   blocks:[
    {h:'Simplest scoreboards, and why they fail', html:R`
      <p><b>Accuracy</b> (was the top guess right?): two models both miss, one having given the truth 40%, the other 1%. Both score zero, and progress from 1% to 30% is invisible: nothing smooth to follow downhill. <b>Score = 1 − p</b>: smooth, but 40% → 0.6 and 1% → 0.99 barely differ, so saying “that basically never happens” about something that happens costs only 1.65× more. It should hurt <i>far</i> more.</p>
      <p>Two wishes force the answer. One: score 0 at $p=1$, unbounded as $p\to0$. Two: a text’s chance is the <i>product</i> of its tokens’ chances, and we want its score to be the <i>sum</i> (a thousand multiplied 0.01s also round to exactly 0 on a computer). Only logarithms turn products into sums: score $=-\ln p$, called <b>surprise</b>.</p>
      <table><tr><th>chance</th><th>surprise (bits)</th><th>feels like</th></tr><tr><td>1</td><td>0</td><td>no news</td></tr><tr><td>1/2</td><td>1</td><td>a coin lands heads</td></tr><tr><td>1/8</td><td>3</td><td>three heads in a row</td></tr><tr><td>1/1024</td><td>10</td><td>ten heads in a row</td></tr></table>
      <p>The 40%-vs-1% pair now scores 0.92 vs 4.6: five times worse. Slide the dot: confident-and-wrong rockets upward.</p>`},
    {lab:'nll'},
    {h:'Entropy, cross-entropy, KL: one idea, three views', html:R`
      <p><b>Entropy</b> is the <i>average</i> surprise of reality: fair coin 1 bit, a 90%-heads coin 0.47, fair die 2.58, always-heads 0. <b>Cross-entropy</b> is your average surprise judging reality by the <i>model’s</i> chances. For next-token prediction reality is “this one word is right”, so it collapses to $-\ln q(\text{true token})$: <i>the</i> training loss, averaged over all the text. <b>KL divergence</b> is cross-entropy minus entropy: the <i>extra</i> surprise from the model being wrong, never negative, zero only when perfect (a fair coin judged by a 90/10 model costs 0.74 extra bits per flip). The data’s entropy is fixed, so cutting cross-entropy is cutting KL; in RLHF the same KL is the leash that keeps a tuned model near the original. <b>Maximum likelihood</b> is a third phrasing: minimising $-\ln p$ is maximising the probability the model gave the real text.</p>`},
    {h:'Reading the number', html:R`
      <p>ML code uses the natural log, so loss is in <i>nats</i> (1 nat ≈ 1.44 bits). A fresh model is near-uniform over $V$ tokens, so it starts near $\ln V$: 10.8 for 50,000. <b>Perplexity</b> $=e^{\text{loss}}$ reads as “torn between this many equally likely words”: loss 2.0 → 7.4.</p>
      <div class="ask"><b>Pause</b> Model A has perplexity 12, model B 25. Is A better? (Not necessarily; see below.)</div>
      <div class="sdeline"><b>As the engineer</b> A healthy loss curve starts near $\ln V$ and falls; starting near 0 smells like leakage or a setup bug; train falling while validation rises is overfitting. Perplexity compares only across the same tokenizer and data. Lower loss means better next-token prediction, not necessarily more helpful answers: keep task evals. The log-probabilities an API returns are this same quantity.</div>`}
   ],
   terms:[
    ['Surprise','$-\\ln p$: rare means very surprising.'],
    ['Entropy','Average surprise of reality: how unpredictable it is.'],
    ['Cross-entropy','Average surprise judging reality by the model: the LLM loss.'],
    ['KL divergence','Cross-entropy minus entropy: the extra cost of the model being wrong.'],
    ['Perplexity','$e^{\\text{loss}}$: how many equally likely words the model is torn between.']],
   takeaways:[
    'Accuracy is blind to progress; $-\\ln p$ rewards every gain and punishes confident wrongness hardest.',
    'Logs turn products of chances into sums: a text’s score is the sum of its tokens’ scores.',
    'Loss, cross-entropy, negative log-likelihood and maximum likelihood are one thing.'],
   links:[['Chris Olah — Visual Information Theory','https://colah.github.io/posts/2015-09-Visual-Information/'],['Hugging Face — Perplexity of fixed-length models','https://huggingface.co/docs/transformers/perplexity'],['3Blue1Brown — But what is a neural network?','https://www.3blue1brown.com/lessons/neural-networks']],
   check:[
    ['A fine-tune on a 32,000-token vocabulary starts at loss 10.4; another at 0.05. Which is suspicious?', R`<p>$\ln32000\approx10.37$: 10.4 is a normal clueless start. 0.05 means near-certainty on every token: suspect leaked data, an already-trained model or a label bug.</p>`],
    ['Perplexity 12 versus 25 with different tokenizers: is the first better?', R`<p>Not provably: per-token numbers aren’t comparable when tokenizers cut text differently. Compare on one tokenizer, or use a per-character or task metric.</p>`],
    ['Training loss falls, yet users say answers got worse. Possible?', R`<p>Yes: loss measures next-token prediction on the training data, not helpfulness. Keep task evals.</p>`]]},

  /* ------------------------------------------------------------------ 6 */
  {id:'downhill', title:'Downhill: gradient descent and smarter steps',
   hook:'You have an arrow pointing downhill. How big a step do you take, and what if the valley is a long, skinny canyon?',
   blocks:[
    {h:'Take a step', html:R`
      <p>New dial = old dial − (<b>learning rate</b>) × slope. On $(w-3)^2$ from $w=0$ at rate 0.1: 0 → 0.6 → 1.08 → 1.464 → 1.771, closing in on 3, each step cutting the leftover error to 0.8×. At rate 1.1 every step overshoots by more than it started: the error grows 20% per step and flips side. That’s <b>divergence</b>; too small just crawls.</p>
      <div class="ask"><b>Pause</b> A fine-tune’s loss reads 2.3, 2.1, 9.8, NaN. Which dial first? (The learning rate.)</div>
      <p>The exact slope needs every example, trillions of tokens. Instead take a random <b>mini-batch</b>, use its slope as a noisy cheap estimate, step, repeat: polling 1,000 voters instead of a country. That is <b>stochastic gradient descent</b> (SGD). On noisy data around $y=3x+2$ (your project):</p>
      ~~~python
rng = np.random.default_rng(42)
x = rng.uniform(-1, 1, 100);  y = 3 * x + 2 + rng.normal(0, 0.3, 100)
w, b, lr = 0.0, 0.0, 0.1
for step in range(200):
    err = w * x + b - y
    w -= lr * 2 * (err * x).mean()       # slope of the loss w.r.t. w
    b -= lr * 2 * err.mean()             # slope of the loss w.r.t. b
print(round(w, 3), round(b, 3), round((err ** 2).mean(), 3))
~~~
      ~~~out
3.011 1.996 0.086
~~~
      <p>Near $(3,2)$; the leftover loss ≈ $0.3^2$ is noise no line explains.</p>`},
    {h:'The canyon problem', html:R`
      <p>Now a valley 400 times steeper <i>across</i> than <i>along</i>. The steep direction sets the speed limit: step a bit too far and you bounce between walls and blow up; at a safe size you creep along the floor. Same start, same canyon, steps until loss &lt; 0.001:</p>
      <table><tr><th>method</th><th>steps</th></tr><tr><td>plain gradient descent (near-limit safe step; 20% bigger diverges)</td><td>1,046</td></tr><tr><td>with momentum</td><td>80</td></tr><tr><td>Adam</td><td>82</td></tr></table>
      <div class="ask"><b>Pause</b> How could you keep moving along the floor without bouncing across? (Bounces flip sign each step; the floor push never does.)</div>
      <p><b>Momentum</b> is a heavy ball: $v\leftarrow0.9\,v+\text{slope}$. Bounces cancel; the steady push accumulates. <b>Adam</b> adds a second idea: track how large each dial’s recent slopes were and give every dial its own step (steep ground, small steps), plus momentum. Press Run to race them. Honestly: on a simple bowl momentum can match Adam; Adam earns its keep when dials live on very different scales, as in Transformers, and part of why it’s the default is empirical. Its variant <b>AdamW</b> trains most LLMs (rate about $3\times10^{-4}$ for small ones).</p>`},
    {lab:'gd'},
    {h:'Bowls, rugged valleys, schedules', html:R`
      <p>A single bowl (<b>convex</b>) guarantees any downhill path finds the best answer. Neural-network losses are rugged, with many valleys and saddles, yet this recipe finds very good solutions; why is only partly understood. Runs also vary the rate: <b>warm-up</b> from 0 (early gradients are noisy), then decay. Peak $3\times10^{-4}$ over 10,000 steps: $1.5\times10^{-4}$ at step 500, $1.65\times10^{-4}$ at 5,500, $3\times10^{-5}$ at the end.</p>
      <div class="sdeline"><b>As the engineer</b> Learning rate is hyperparameter one: sweep it in log steps (1e-5, 3e-5, 1e-4…) on a short run. Full fine-tunes usually want smaller rates (order $10^{-5}$) than LoRA (order $10^{-4}$). Spikes or NaN: lower the rate, add warm-up, clip gradients. Adam keeps two extra numbers per dial, so training costs about 16 bytes per parameter versus 2 for inference weights: roughly 112 GB to train a 7B model, 14 GB to run it. Hence LoRA.</div>`}
   ],
   terms:[
    ['Learning rate','Step size: too small crawls, too big diverges.'],
    ['SGD / mini-batch','Slope from a small random sample, step, repeat.'],
    ['Momentum','A heavy ball: bounces cancel, steady pushes build up.'],
    ['Adam / AdamW','Momentum plus a separate step size per dial; the usual LLM choice.'],
    ['Convex','One bowl, one best answer; neural nets aren’t.']],
   takeaways:[
    'Training repeats “dial −= rate × slope” on random mini-batches.',
    'Momentum and Adam exist because real loss surfaces are canyons.',
    'Optimiser state dominates training memory, which is why LoRA appeals.'],
   links:[['3Blue1Brown — Gradient descent, how neural networks learn','https://www.3blue1brown.com/lessons/gradient-descent'],['Distill — Why Momentum Really Works','https://distill.pub/2017/momentum/'],['Sebastian Ruder — An overview of gradient descent optimisers','https://www.ruder.io/optimizing-gradient-descent/']],
   check:[
    ['Loss is steady, then NaN at step 40. What do you try, in order?', R`<p>Lower the learning rate; add warm-up; clip gradients; then inspect the data near that step for a corrupted batch.</p>`],
    ['One step on $(w-3)^2$ from $w=5$ at rate 0.25: where do you land?', R`<p>Slope $=2(5-3)=4$, so $w=5-0.25\cdot4=4$: the error halved from 2 to 1.</p>`],
    ['Full fine-tune of a 7B model with Adam: memory needed, and the cheaper route?', R`<p>About 16 bytes per parameter ≈ 112 GB, versus 14 GB to run. LoRA trains a small adapter, so gradients and optimiser state exist only for it.</p>`]]},

  /* ------------------------------------------------------------------ 7 */
  {id:'together', title:'Putting it together: what to take into the build',
   hook:'Close the page. Can you narrate one training step in plain words, and say what each part costs when you build on top of it?',
   blocks:[
    {h:'One step, replayed', html:R`
      <p>Text becomes <b>tokens</b> and <b>embedding arrows</b> (§1); <b>matrix</b> layers with <b>ReLU</b> bends mix them (§2); <b>softmax</b> turns raw scores into chances (§4); the true token’s chance becomes <b>surprise, −ln p</b> (§5); <b>backprop</b> hands every dial a <b>gradient</b> (§3); <b>Adam</b> turns each dial a hair against it, at a warmed-up-then-decaying rate (§6). Repeat for months. Inference is just the first half, on repeat, with a <b>sampler</b> picking each word.</p>
      <div class="ask"><b>Pause</b> When you call an API, which half of the loop are you paying for? (Only the guess: the model is already trained.)</div>`},
    {h:'When you see this in production, think that', html:R`
      <table><tr><th>you see</th><th>think</th></tr>
      <tr><td>retrieval returns long, off-topic documents</td><td>dot product vs cosine; normalise; one embedding model on both sides</td></tr>
      <tr><td>“CUDA out of memory”</td><td>parameters × bytes; training ≈ 16 B/param, inference ≈ 2; 4-bit or LoRA</td></tr>
      <tr><td>loss NaN or spikes</td><td>learning rate too high; warm-up; gradient clipping</td></tr>
      <tr><td>answers differ run to run</td><td>sampling: temperature, top-p; even 0 isn’t bit-exact</td></tr>
      <tr><td>fluent, confident nonsense</td><td>trained to be probable, not true: retrieve, verify, evaluate</td></tr>
      <tr><td>a “95% good” detector fires mostly on innocents</td><td>base rate: count the people</td></tr></table>
      <p>Honest edges of the map: why descent on a rugged, billion-dial loss works so well is only partly explained; why next-token prediction yields reasoning-like behaviour is measured far better than understood; one number inside an embedding usually means “nothing nameable”.</p>
      <div class="sdeline"><b>As the engineer</b> Almost every problem above is one of these ideas misbehaving at scale: map the symptom (cost, latency, flakiness, wrong answers) to the chapter before reaching for a fix.</div>`}
   ],
   terms:[
    ['Forward / backward pass','Text in, probabilities out (all inference does) / slopes flowing back to every dial (training only).'],
    ['Training step','Guess, score, blame, nudge on one batch.'],
    ['Hyperparameter','A setting you choose, not learn: learning rate, temperature.']],
   takeaways:[
    'A training step is guess → score → blame → nudge; each word is a chapter you own.',
    'Inference is only the guess on repeat; training adds the rest, hence the cost.',
    'Map symptoms to chapters; use evals where theory runs out.'],
   links:[['Karpathy — Let’s build GPT: from scratch, in code (video)','https://www.youtube.com/watch?v=kCc8FmEb1nY'],['Jay Alammar — The Illustrated Transformer','https://jalammar.github.io/illustrated-transformer/'],['3Blue1Brown — Transformers, the tech behind LLMs','https://www.3blue1brown.com/lessons/gpt']],
   check:[
    ['Your RAG app returns plausible but irrelevant passages. Three places to look?', R`<p>Normalised vectors/cosine, not raw dot product; one embedding model on both sides, and what a good cosine is on your data (§1); “similar” mistaken for “has the answer”, so add a reranker and measure retrieval alone.</p>`],
    ['Fully fine-tuning a 7B model on one 24 GB GPU: why not, and what instead?', R`<p>Adam training needs about 16 bytes per parameter, roughly 112 GB (§6). Use LoRA (§2), perhaps on a 4-bit base, with a conservative learning rate.</p>`],
    ['“The model is 90% confident, so the answer is 90% likely true.” Take that apart.', R`<p>The 90% is the chance it gave the next token, learned to make text <i>probable</i> (§0). Models can be confidently wrong; check calibration against real outcomes on your task.</p>`]]}
  ],
  next: R`<p>You now hold the vocabulary of the whole field. Build the project so it sticks:</p>
    <p><b>Implement gradient descent for linear <i>and</i> logistic regression in plain NumPy.</b></p>
    <ol><li>Make data: $y = 3x + 2$ plus noise. Type the little loop from §6 yourself.</li>
    <li>Write the loss and its gradient by hand, then check it with the “nudge it and look” test from §3.</li>
    <li>Plot the loss curve. Try learning rates 0.01, 0.1 and 1.0 and say in words what each curve is doing.</li>
    <li>Repeat for yes/no: two blobs of 2-D points, a sigmoid squashing the score into a chance, the surprise score from §5, and a decision boundary.</li></ol>
    <p><b>Done when</b> the loss falls, the weights land near 3 and 2, and you can explain every line in plain words. Then on to classical machine learning.</p>`
};
