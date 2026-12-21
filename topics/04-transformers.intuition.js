import D from './04-transformers.js';
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ---------------- helpers for the two new labs ---------------- */
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const rng=seed=>{let s=seed>>>0||1;return()=>(s=(s*1664525+1013904223)>>>0)/4294967296};
const gauss=r=>Math.sqrt(-2*Math.log(r()||1e-9))*Math.cos(2*Math.PI*r());

const labs={
...D.labs,

/* ---- attention as a soft lookup ---- */
lookup:{html:`<div class="lab"><h3>Lab · Attention is a soft lookup</h3><p class="hint">Each word of the sentence sits on a toy “meaning map” as a <b class="c-acc">■</b> (its <i>key</i>: how it describes itself). The <b class="c-org">orange ●</b> is the <i>question</i> one word is asking. <b>Click or drag on the map</b> to change the question. Every word is scored by how well the question matches its key; the scores become shares that add up to 100% (right). The asking word then takes a blend of what those words hand over. Slide “how picky” up and the blend collapses into one hard pick. Tick the box to hide the words to its right, as the model must when it learns to predict.</p><canvas></canvas>
<div class="ctl"><label>who is asking <select id="who"><option value="it">“it”</option><option value="cross">“cross”</option><option value="street">“street”</option></select></label>${slider('sh','how picky',0.5,8,0.5,3)}<label><input type="checkbox" id="mk"> can’t see later words</label></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,380),$=s=>root.querySelector(s);
 const W=['The','animal','didn’t','cross','the','street','because','it'];
 const K=[[-.7,0],[.8,.35],[-.25,-.55],[.15,-.85],[-.6,.25],[-.35,.8],[-.9,-.4],[.55,.5]];
 const P={it:{i:7,q:[.9,.3]},cross:{i:3,q:[.8,.1]},street:{i:5,q:[0,-.9]}};
 let q=P.it.q.slice();const cx=200,cy=190,U=150,X=v=>cx+v[0]*U,Y=v=>cy-v[1]*U;
 function calc(){const sh=val(root,'sh'),idx=P[$('#who').value].i,vis=W.map((_,j)=>!$('#mk').checked||j<=idx);
  const s=K.map(k=>sh*(q[0]*k[0]+q[1]*k[1])),m=Math.max(...s.filter((_,j)=>vis[j])),e=s.map((v,j)=>vis[j]?Math.exp(v-m):0),z=e.reduce((a,b)=>a+b,0);
  return{w:e.map(v=>v/z),vis,idx}}
 function draw(){const c=col(),{w,vis,idx}=calc();x.clearRect(0,0,x.W,x.H);
  x.strokeStyle=c.grid;x.lineWidth=1;x.strokeRect(20,30,360,320);line(x,200,30,200,350,c.grid);line(x,20,190,380,190,c.grid);
  txt(x,'↑ places and things',26,47,c.mut,'11px system-ui');txt(x,'↓ actions',26,343,c.mut,'11px system-ui');txt(x,'alive →',326,184,c.mut,'11px system-ui');txt(x,'← glue words',26,206,c.mut,'11px system-ui');
  W.forEach((_,j)=>{if(w[j]>.01)line(x,X(q),Y(q),X(K[j]),Y(K[j]),alpha(c.acc,.22+.7*w[j]),1+11*w[j])});
  W.forEach((s,j)=>{const px=X(K[j]),py=Y(K[j]);
   if(vis[j]){x.fillStyle=c.acc;x.fillRect(px-6,py-6,12,12)}else{x.strokeStyle=c.mut;x.lineWidth=1.5;x.strokeRect(px-6,py-6,12,12)}
   if(j===idx){x.strokeStyle=c.red;x.lineWidth=2;x.beginPath();x.arc(px,py,13,0,7);x.stroke()}
   txt(x,s,px+10,py-9,vis[j]?c.txt:c.mut,'600 13px system-ui')});
  dot(x,X(q),Y(q),11,c.org);txt(x,'?',X(q)-4,Y(q)+5,'#fff','700 14px system-ui');
  txt(x,'who gets listened to',420,40,c.txt,'600 13px system-ui');
  W.forEach((s,j)=>{const y=62+j*36;txt(x,s,420,y+15,vis[j]?c.txt:c.mut,'600 13px system-ui');
   x.fillStyle=alpha(c.grid,1);x.fillRect(500,y+3,170,16);
   if(vis[j]){x.fillStyle=c.acc;x.fillRect(500,y+3,170*w[j],16);txt(x,Math.round(w[j]*100)+'%',678,y+16,c.txt,'12px ui-monospace,Menlo,monospace')}else txt(x,'hidden',506,y+16,c.mut,'11px system-ui')});
  const top=W.map((s,j)=>[s,w[j]]).sort((a,b)=>b[1]-a[1]).slice(0,3).filter(a=>a[1]>.005);
  read(root,`<span class="c-org">“${W[idx]}” takes: ${top.map(a=>Math.round(a[1]*100)+'% '+a[0]).join(' + ')}</span><span>shares always add up to 100%</span>`)}
 const set=e=>{const p=pos(x.c,e,x.W,x.H);if(p[0]<20||p[0]>380||p[1]<30||p[1]>350)return;q=[clamp((p[0]-cx)/U,-1.1,1.1),clamp((cy-p[1])/U,-1.1,1.1)];draw()};
 let dn=false;x.c.onpointerdown=e=>{dn=true;x.c.setPointerCapture(e.pointerId);set(e)};x.c.onpointermove=e=>{if(dn)set(e)};x.c.onpointerup=()=>{dn=false};
 $('#who').onchange=()=>{q=P[$('#who').value].q.slice();draw()};$('#mk').onchange=draw;bind(root,draw);reg(draw);draw()}},

/* ---- residual stream: add a note vs rewrite the page ---- */
notebook:{html:`<div class="lab"><h3>Lab · A shared notebook: add a note, or rewrite the page?</h3><p class="hint">One token’s page of numbers (16 cells; <b class="c-acc">teal</b> = positive, <b class="c-org">orange</b> = negative) travels through 12 layers. Each layer reads the page, computes something, then either <b>adds</b> it as a small note (what a Transformer does) or <b>rewrites</b> the whole page from scratch. Left: the page after every layer. Right: how much of the original word can still be read off the page (1 = all of it, 0 = gone). The layers here are random, so only the pattern matters: small added notes leave the original readable; rewriting loses it within a layer or two.</p><canvas></canvas>
<div class="ctl"><label><input type="radio" name="nbm" value="add" checked style="accent-color:var(--acc)"> add a note</label><label><input type="radio" name="nbm" value="over" style="accent-color:var(--acc)"> rewrite the page</label>${slider('ed','size of each note',0.1,1,0.05,0.3)}<button class="ghost" id="nw">New random layers</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,360),$=s=>root.querySelector(s),d=16,L=12;let seed=5,S;
 const cosv=(a,b)=>{let p=0,na=0,nb=0;a.forEach((v,i)=>{p+=v*b[i];na+=v*v;nb+=b[i]*b[i]});return p/Math.sqrt(na*nb)};
 function build(){const r=rng(seed),Ws=Array.from({length:L},()=>Array.from({length:d},()=>Array.from({length:d},()=>gauss(r)/Math.sqrt(d)))),x0=Array.from({length:d},()=>gauss(r)),s=val(root,'ed');
  const go=add=>{let v=x0.slice();const rows=[v.slice()],cs=[1];
   for(let l=0;l<L;l++){const n=Math.sqrt(v.reduce((a,b)=>a+b*b,0)/d),f=Ws[l].map(row=>Math.tanh(row.reduce((a,w,i)=>a+w*v[i]/n,0)));v=add?v.map((e,i)=>e+s*f[i]*n):f.map(e=>e*n);rows.push(v.slice());cs.push(cosv(v,x0))}
   return{rows,cs}};
  S={add:go(true),over:go(false)}}
 function draw(){const c=col(),mode=root.querySelector('input[name=nbm]:checked').value,A=S[mode];x.clearRect(0,0,x.W,x.H);
  const ox=52,oy=52,cw=16,ch=21;txt(x,'the page after each layer',ox,28,c.txt,'600 13px system-ui');txt(x,'cells →',ox,44,c.mut,'11px system-ui');
  A.rows.forEach((row,l)=>{row.forEach((v,j)=>{x.fillStyle=alpha(v>0?c.acc:c.org,Math.min(1,Math.abs(v)/2.2));x.fillRect(ox+j*cw,oy+l*ch,cw-1,ch-1)});txt(x,l?'layer '+l:'word',l?4:10,oy+l*ch+14,c.mut,'10px system-ui')});
  const px=370,py=60,pw=320,ph=250,Y=v=>py+(1-(v+.6)/1.6)*ph,Xl=l=>px+l/L*pw;
  txt(x,'how much of the original is still readable',px,28,c.txt,'600 13px system-ui');
  line(x,px,Y(0),px+pw,Y(0),c.axis,1,[4,4]);line(x,px,py,px,py+ph,c.axis);txt(x,'1',px-12,Y(1)+4,c.mut,'11px ui-monospace');txt(x,'0',px-12,Y(0)+4,c.mut,'11px ui-monospace');txt(x,'layer →',px+pw-44,py+ph+24,c.mut,'11px system-ui');
  [0,3,6,9,12].forEach(l=>txt(x,String(l),Xl(l)-3,py+ph+14,c.mut,'11px ui-monospace'));
  [['add',c.acc,'adding notes'],['over',c.org,'rewriting the page']].forEach(([m,cl,lb],i)=>{const sel=m===mode;x.beginPath();S[m].cs.forEach((v,l)=>l?x.lineTo(Xl(l),Y(v)):x.moveTo(Xl(l),Y(v)));x.strokeStyle=sel?cl:alpha(cl,.35);x.lineWidth=sel?3:1.6;x.setLineDash(sel?[]:[5,4]);x.stroke();x.setLineDash([]);
   dot(x,Xl(L),Y(S[m].cs[L]),sel?6:4,cl);txt(x,lb,px+i*130,py-8,cl,(sel?'700 ':'')+'12px system-ui')});
  read(root,`<span class="c-acc">after 12 layers · adding notes: ${S.add.cs[L].toFixed(2)}</span><span class="c-org">rewriting: ${S.over.cs[L].toFixed(2)}</span><span>${mode==='add'?'try a bigger note size':'every layer starts from scratch'}</span>`)}
 build();$('#nw').onclick=()=>{seed=seed*7+3;build();draw()};
 root.querySelectorAll('input[name=nbm]').forEach(r=>r.onchange=draw);bind(root,()=>{build();draw()});reg(draw);draw()}},
};

export default {
  id:'transformers',
  startAt:0,
  title:'Transformers and LLM internals',
  summary:'How an LLM really works, told as a chain of puzzles: why text is cut into tokens (and billed by them), how words become places on a map, how attention lets words read each other, why layers write notes on a shared notebook, where abilities come from, and what all of it means for the cost, speed and failure modes of the systems you will build.',
  checkTitle:'Can you reason about it? Think first, then open the answer',
  termsTitle:'In plain words',
  labs,
  sections:[
  /* ------------------------------------------------------------------ 0 */
  {id:'map', title:'The map: a machine that guesses the next word',
   hook:'Suppose you had to build something that finishes any sentence. Try the simplest idea, watch it break, and the whole design of an LLM falls out of the wreckage.',
   blocks:[
    {h:'Try the simplest thing: a lookup table', html:R`
      <p>Autocomplete on a phone works by remembering what usually follows the last word. Let's build exactly that and see how far it gets. Count what followed "the" in a tiny text:</p>
      ~~~python
from collections import Counter
text = "the cat sat on the mat the cat ate the fish".split()
after_the = Counter(b for a, b in zip(text, text[1:]) if a == "the")
print(after_the)                  # a "predictor" that only remembers the last word
print(f"{50_257 ** 10:.1e}")      # how many different 10-token sentences exist
~~~
      ~~~out
Counter({'cat': 2, 'mat': 1, 'fish': 1})
1.0e+47
~~~
      <p>After "the" it says <i>cat</i> half the time. Fine for a toy. But to finish <i>"The animal didn't cross the street because it was too…"</i> you must know what "it" refers to, and the clue ("animal") sits seven words back; a table keyed on the last word cannot see it. Remember longer stretches? The second line shows the problem: about $10^{47}$ different ten-token sentences exist, no table can hold them, and most will never have been seen. The machine cannot <i>look up</i> the answer; it has to <i>work it out</i> from patterns it has absorbed.</p>
      <p>So we need a <b>function</b>, not a table: it reads all the text so far and outputs a probability for <i>every</i> possible next piece. We do not write it by hand; a network of adjustable numbers learns it from huge amounts of text. The network shape that works best is the <b>Transformer</b>, and the flavour inside every chat model is the <b>GPT</b>, a "decoder-only" Transformer that reads left to right and only ever guesses what comes next.</p>`},
    {h:'The assembly line', html:R`
      <p>Five stations, in order. Every later section zooms into one of them.</p>
      <div class="flow"><div class="st"><b>1 · Cut</b><small>text → pieces called tokens → integer ids</small></div><i>→</i><div class="st"><b>2 · Place</b><small>each id → a list of numbers (a "vector")</small></div><i>→</i><div class="st"><b>3 · Think, ×L</b><small>blocks of attention + MLP, repeated</small></div><i>→</i><div class="st"><b>4 · Score</b><small>one score per piece the model knows</small></div><i>→</i><div class="st"><b>5 · Pick</b><small>scores → probabilities → one chosen token</small></div></div>
      <p>The <b>vocabulary</b> is the fixed list of pieces (GPT-2 knows 50,257). The <b>logits</b> are the raw scores from station 4, one per piece, which a <b>softmax</b> turns into probabilities that add up to 1. The vocabulary size, the width of each vector (768 numbers in GPT-2 small, 4096 in a 7B model) and the number of repeats (12 and 32) are the numbers on a model's spec sheet: bigger models have bigger numbers, not a different design. In the sections ahead: why you pay in tokens (1), how word order survives (2), how "it" finds "animal" (3), why 96 layers do not turn to mush (4), where the abilities come from (5), what the API dials do (6), why long prompts cost more (7), and what the model knows (8).</p>`},
    {h:'The picture to keep in your head: a shared notebook', html:R`
      <p>Station 3 is where the action is, so here is a picture to carry through the page. Imagine one person per token, each with a notebook page. In every layer, each person does three things: <b>reads</b> the pages of the people on their left (attention), <b>thinks</b> privately about what they now know (the MLP), and <b>writes</b> a short note onto their own page. Notes are always <i>added</i>, never erased. After 12 or 96 rounds the page has gone from "I am the word <i>bank</i>" to "I am a riverbank, in a sentence about fishing, and the next word is probably <i>of</i>".</p>
      <div class="analogy"><b>Picture it</b>A group project in a shared document with tracked changes. <i>Where it breaks:</i> the notes are not sentences. They are lists of numbers whose meaning nobody labelled; researchers have to work out afterwards what a given direction in that space stands for (section 8).</div>
      <p>One consequence follows straight away. Because every token's page is updated at once, one pass over $T$ tokens yields a "what comes next?" guess at <i>every</i> position, which makes training cheap per word; <i>generating</i> is slower, since new text must come one token at a time. Rule of thumb for size: each layer holds about $12\,d^2$ numbers ($d$ = page width), a third in attention and two thirds in the MLP, so a 12-layer, 768-wide GPT-2 small has about 124 million numbers in all (section 4).</p>
      <div class="ask"><b>Pause</b> A document has 1,000 tokens. How many "guess the next token" exercises does one pass over it supply? <i>Answer: 999.</i> Every position except the last has a next token hiding behind it. Section 3 shows the mask that stops the model from cheating.</div>
      <div class="sdeline"><b>As the engineer</b> Three consequences you will use constantly. (1) The model's output is a <i>probability for every token</i>, not an answer; every API dial (temperature, top-p, logprobs, stop sequences) is about what you do with that distribution. (2) The model has <b>no memory between calls</b>: a "conversation" is the app resending the whole transcript each turn, and you pay for it each time. (3) Every new token costs a full pass through the stack, so latency and price grow with how much you read and how much you write.</div>`},
   ],
   terms:[
    ['Token','One piece of text the model reads or writes: a word, part of a word, or a symbol.'],
    ['Vocabulary','The fixed menu of all tokens the model knows (30,000 to 200,000), each with an id number.'],
    ['Logits','The raw score the model gives every possible next token, before they are turned into probabilities.'],
    ['Layer (block)','One round of "read other tokens, think alone, write a note". Models stack 12 to 100+.'],
    ['GPT / decoder-only','A Transformer that reads left to right and only ever guesses the next token.'],
    ['Forward pass','One trip of the text through all the layers.']],
   takeaways:[
    'A lookup table cannot finish sentences; a learned function that outputs a probability for every next token can.',
    'The pipeline is cut → place → repeated think-blocks → score → pick. Model sizes differ in numbers, not in design.',
    'Each layer reads, thinks and <i>adds</i> a note to a shared page per token; one pass supervises every position, but generation is one token at a time.',
    'APIs are stateless: each call resends the transcript, and the output is a probability distribution you choose from.'],
   links:[['3Blue1Brown — Transformers, the tech behind LLMs','https://www.3blue1brown.com/lessons/gpt/'],['Jay Alammar — The Illustrated GPT-2','https://jalammar.github.io/illustrated-gpt2/'],['Karpathy — Deep Dive into LLMs (video)','https://www.youtube.com/watch?v=7xTGNNLPyMI']],
   check:[
    ['A teammate asks the same question twice and gets two different answers. "It must be searching a database that changed," they say. What is really going on?', R`<p>The model produced the <i>same probabilities</i> both times (same input, same weights), but the app then <i>draws</i> a token from them at random. Different draws, different continuations. There is no database lookup at all. You can make runs nearly identical by lowering the temperature (section 6), but not by assuming a hidden data source changed.</p>`],
    ['A chat feature adds about 500 tokens per turn (your message plus the reply). Over a 20-turn conversation, how many input tokens do you pay for in total, compared with 20 independent single questions?', R`<p>The model remembers nothing, so turn $k$ resends everything so far. Input tokens grow $500,1000,1500,\dots,10{,}000$. The sum is $500\times(1+2+\dots+20)=500\times210=105{,}000$ tokens. Twenty independent questions would be about 10,000. A "chatty" product is much more expensive than it looks if you only think per message, which is why history trimming, summaries and prompt caching (section 7) matter.</p>`],
    ['A spec sheet says: 32 layers, width 4096, 128k-token vocabulary, "8B parameters". Roughly check that the 8B is believable.', R`<p>Layers: $12\times32\times4096^2\approx6.4$B. Tables: $128{,}000\times4096\approx0.52$B each for input and output, about 1.05B. Total near 7.5B, in the right neighbourhood of 8B (real models differ a little in layer shapes). Being able to do this in your head tells you quickly whether a number on a model card is plausible.</p>`]]},

  /* ------------------------------------------------------------------ 1 */
  {id:'tokens', title:'Tokens: what the model actually reads (and what you pay for)',
   hook:'You pay per token, context limits are counted in tokens, and the model itself only ever sees tokens. So what is a token, and why is "strawberry" three of them?',
   blocks:[
    {h:'The puzzle: what is the smallest piece?', html:R`
      <p>A network does arithmetic, so text must become numbers: first agree on a fixed menu of pieces, each with an id. <b>Letters?</b> A tiny menu, but long sequences (attention cost grows with length squared, section 3) and the model must learn from scratch that c-a-t is an animal. <b>Whole words?</b> Short sequences, but a menu of millions, and the first typo or new product name is "unknown". The middle path is <b>sub-word pieces</b>: common words are one piece, rare words are assembled from familiar fragments, and anything can still be spelled out letter by letter.</p>
      <div class="analogy"><b>Picture it</b>LEGO. Single studs build anything but take forever; pre-built houses are fast but only the catalogue's houses exist; standard bricks of several sizes build anything quickly, and the most-used shapes are the big bricks. <i>Where it breaks:</i> LEGO pieces are chosen by a designer, these by counting.</div>`},
    {h:'Let the counts choose: byte-pair encoding', html:R`
      <p>Who decides which fragments get to be bricks? Nobody. Try the laziest rule: <b>start with single letters, find the two neighbours that appear together most often, glue them into one new piece, and repeat.</b> This is <b>byte-pair encoding (BPE)</b>. Watch it on five words (counts in the dictionary):</p>
      ~~~python
import re, collections
vocab = {"w a l k": 4, "w a l k e d": 3, "w a l k i n g": 3, "t a l k e d": 2, "t a l k i n g": 3}   # words as letters
for step in range(1, 8):
    pairs = collections.Counter()
    for word, n in vocab.items():
        s = word.split()
        for a, b in zip(s, s[1:]): pairs[a, b] += n
    (a, b), n = pairs.most_common(1)[0]
    print(step, a, "+", b, "->", a + b, f"(seen {n}x)")
    pat = re.compile(r"(?<!\S)" + re.escape(a + " " + b) + r"(?!\S)")           # glue that pair everywhere
    vocab = {pat.sub(a + b, w): n for w, n in vocab.items()}
print(list(vocab))
~~~
      ~~~out
1 a + l -> al (seen 15x)
2 al + k -> alk (seen 15x)
3 w + alk -> walk (seen 10x)
4 i + n -> in (seen 6x)
5 in + g -> ing (seen 6x)
6 e + d -> ed (seen 5x)
7 t + alk -> talk (seen 5x)
['walk', 'walk ed', 'walk ing', 'talk ed', 'talk ing']
~~~
      <p>Nobody told it about verbs, yet it discovered the stems <i>walk</i> and <i>talk</i> and the endings <i>ing</i> and <i>ed</i>. A word it never saw, <i>jumping</i>, is encoded by replaying the same merges in order: <code>j u m p</code> + <code>ing</code>; a word with no familiar pieces, such as <code>qzx</code>, falls back to single letters. That graceful fallback is why "unknown word" is a non-issue. Watch it on your own text:</p>`},
    {lab:'bpe'},
    {h:'Real tokenizers: bytes, spaces and a menu of ~100k', html:R`
      <p>Production tokenizers run the same idea on <b>bytes</b>, so the starting alphabet is 256 symbols and <i>any</i> text, in any language or emoji, can be encoded, and they split text into word-like chunks first so that a space attaches to the <i>front</i> of the next word. <b>SentencePiece</b> is a popular toolkit that does BPE (or a cousin, the unigram model) directly on raw text, treating the space as an ordinary symbol. Different families, same goal: a menu of 30k to 200k pieces learned from data.</p>
      <div class="ask"><b>Pause</b> How many tokens do you expect for "strawberry"? And will <code>hello</code> with and without a leading space be the same token?</div>
      ~~~python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
for s in ["Hello world", "hello", " hello", "strawberry", "9.11", "9.9", "12345678"]:
    ids = enc.encode(s)
    print(repr(s), ids, [enc.decode([i]) for i in ids])
~~~
      ~~~out
'Hello world' [9906, 1917] ['Hello', ' world']
'hello' [15339] ['hello']
' hello' [24748] [' hello']
'strawberry' [496, 675, 15717] ['str', 'aw', 'berry']
'9.11' [24, 13, 806] ['9', '.', '11']
'9.9' [24, 13, 24] ['9', '.', '9']
'12345678' [4513, 10961, 2495] ['123', '456', '78']
~~~
      <p>Three tokens for "strawberry", and the space is part of the token: <code>hello</code> and <code>␣hello</code> are different ids (15339, 24748). The model never sees the ten letters, only three opaque ids, so counting the r's means recalling the spelling of each fragment. Numbers are chopped arbitrarily too: <code>9.11</code> is "9", ".", "11" while <code>9.9</code> is "9", ".", "9", so comparing the pieces can tempt a model into calling 9.11 bigger. Many "dumb at spelling and arithmetic" stories are really "never shown letters and digits".</p>`},
    {h:'The misconception worth fixing: you pay for tokens, not characters', html:R`
      <p>It is natural to think cost follows the length of what you send. It does not. Providers bill <b>tokens</b>, in and out (output usually costs more), and context windows and rate limits are counted in tokens too. The characters-to-tokens exchange rate swings widely. Same sentence in several languages and formats, on an older and a newer real tokenizer, at an illustrative 2.50 USD per million input tokens:</p>
      ~~~python
import tiktoken
cl, o2 = tiktoken.get_encoding("cl100k_base"), tiktoken.get_encoding("o200k_base")
texts = {
  "English":  "The cat sat on the mat and watched the rain fall.",
  "Spanish":  "El gato se sentó en la alfombra y miró caer la lluvia.",
  "Hindi":    "बिल्ली चटाई पर बैठी और बारिश को गिरते हुए देखती रही।",
  "Japanese": "猫はマットの上に座って、雨が降るのを眺めていた。",
  "JSON":     '{"name": "Ann", "age": 31, "tags": ["a", "b"]}',
}
price = 2.50   # dollars per million input tokens (illustrative)
for k, s in texts.items():
    a, b = len(cl.encode(s)), len(o2.encode(s))
    print(f"{k:9} chars {len(s):3}  tokens {a:3} / {b:3}  chars per token {len(s)/a:4.1f}  USD per 1M calls {a*price:7.2f}")
~~~
      ~~~out
English   chars  49  tokens  12 /  12  chars per token  4.1  USD per 1M calls   30.00
Spanish   chars  54  tokens  21 /  16  chars per token  2.6  USD per 1M calls   52.50
Hindi     chars  52  tokens  55 /  19  chars per token  0.9  USD per 1M calls  137.50
Japanese  chars  24  tokens  28 /  22  chars per token  0.9  USD per 1M calls   70.00
JSON      chars  46  tokens  21 /  22  chars per token  2.2  USD per 1M calls   52.50
~~~
      <p>Read the Hindi row: about as many characters as English but 55 tokens instead of 12, so 4.6 times the bill on the older tokenizer. The Japanese sentence has half the characters of the English one and still costs more. The menu was built from mostly-English text, so English words are single bricks and other scripts break into many small ones (a Hindi character is three bytes, and few byte sequences got merged). The newer tokenizer, with a bigger, more multilingual menu, cuts Hindi from 55 to 19. JSON is a quiet cost as well: quotes, braces and commas are tokens, so here it costs nearly twice as much per character as prose.</p>`},
    {lab:'tokcost'},
    {h:'Menu size, special tokens, and what to do about it', html:R`
      <p>A bigger menu gives shorter sequences (cheaper attention, more text per window) but a bigger table of vectors and rarer pieces: at width 4096, 32,000 pieces need 131 million numbers, 128,000 need 525 million. Llama 3 made that trade (its report quotes English going from about 3.2 to 3.9 characters per token). Also worth knowing: <b>special tokens</b> such as end-of-text and the markers separating system, user and assistant messages are real tokens, inserted by the <i>chat template</i>; and <b>glitch tokens</b>, pieces in the menu that almost never appeared in training, have barely trained vectors and can make a model behave bizarrely.</p>
      <div class="sdeline"><b>As the engineer</b> Rules you can apply on Monday. <b>Count, don't guess:</b> use the provider's own tokenizer (they differ between model families, and the wrong one gives wrong counts); never estimate with <code>len(text)/4</code> outside English prose. <b>Budget in tokens:</b> system prompt, tool descriptions, chat template markers, retrieved chunks and the whole history all count, every call. <b>Test the languages you ship:</b> a Hindi or Japanese user can cost 2 to 5 times an English one and also fill the context window sooner. <b>Prefer compact formats</b> for data you send in bulk. <b>When you see</b> "context length exceeded" on text that looks short, suspect tokens (non-English, code, tables); <b>when you see</b> odd failures on spelling, letter counting or digit arithmetic, suspect tokenization and hand that job to code or a tool. Trailing spaces in a prompt template can change the next token the model expects, so trim them.</div>`},
   ],
   terms:[
    ['Token','A piece of text from the model\'s fixed menu: a common word, a word fragment, a symbol, a space-plus-word.'],
    ['BPE','Build the menu by repeatedly gluing the most frequent neighbouring pair into one new piece.'],
    ['Byte-level','Starting from the 256 possible bytes so that any text, in any script, can be encoded.'],
    ['Chars per token','How much text one token carries: about 4 for English prose, often 1 to 3 elsewhere.'],
    ['Special token','A reserved token with a structural job, like "end of text" or "assistant starts here".'],
    ['Glitch token','A menu piece the model barely saw in training, so it behaves unpredictably.']],
   takeaways:[
    'Tokens are sub-word pieces chosen by counting: the most frequent neighbouring pair gets glued, again and again.',
    'The model sees token ids, not letters or digits, which explains many spelling and arithmetic failures.',
    'Cost, context limits and rate limits are measured in tokens, not characters; languages, code and JSON have very different exchange rates.',
    'Measure with the real tokenizer, budget the whole prompt (system, tools, history), and test every language you ship.'],
   links:[['Karpathy — Let\'s build the GPT Tokenizer (video)','https://www.youtube.com/watch?v=zduSFxRajkE'],['Tiktokenizer — see tokens live','https://tiktokenizer.vercel.app/'],['Hugging Face course — Byte-Pair Encoding tokenization','https://huggingface.co/learn/llm-course/chapter6/5']],
   check:[
    ['Your English-only product costs about 3,000 USD per month in input tokens. You launch in Hindi with the same prompts and, per the table, 55 tokens versus 12 on the old tokenizer, 19 on the new one. Estimate the Hindi bill on each.', R`<p>Cost follows tokens: old tokenizer $3000\times55/12\approx13{,}750$ USD; new tokenizer $3000\times19/12\approx4{,}750$ USD. Characters barely differ (52 vs 49), so a character-based estimate would have been wildly wrong. It also shows why picking a model with a better tokenizer for your language can be a bigger saving than shaving words off the prompt.</p>`],
    ['Users complain that your assistant says there are two r\'s in "strawberry" and that 9.11 is larger than 9.9. A manager says "this model is just not smart enough". What is your diagnosis and what do you build?', R`<p>The model reads three fragments (<code>str</code>, <code>aw</code>, <code>berry</code>) and chunks like <code>9</code> <code>.</code> <code>11</code>, not letters and digits, so these tasks are hard for reasons unrelated to general intelligence. Build around it: let code do exact string and number work (a tool call or a small function), and let the model decide <i>when</i> to call it.</p>`],
    ['Your prompt template ends with <code>"Answer: "</code> (a trailing space) and the completions start oddly, sometimes with doubled spaces. Why?', R`<p>The space belongs to the front of the next word's token (<code>␣hello</code>, not <code>hello␣</code>). A template that ends in a space forces the model to continue from a token sequence it rarely saw in training, because normally the space would be glued to the word that follows. Remove trailing and stray whitespace from templates and few-shot examples.</p>`]]},

  /* ------------------------------------------------------------------ 2 */
  {id:'embed', title:'Embeddings and position: meaning as places, order as rotation',
   hook:'Token 3797 is just a label. How do you turn a label into something a machine can compare? And once words are numbers, how does the model know which one came first?',
   blocks:[
    {h:'Give every token a place on a map', html:R`
      <p>The id of a token carries no meaning: 3797 is not "a bit more" than 3796. What we want is a representation where <i>similar things are close</i>. The fix is to give every token a set of coordinates: a <b>vector</b>, a list of numbers. Keep them in a big table with one row per token in the menu; the <b>embedding</b> of token 3797 is simply row 3797. Looking up a row is the entire operation.</p>
      <p>Where do the coordinates come from? They start random and are <i>trained</i> like every other weight, nudged whenever they help the model guess the next token better. Words that are used in the same kinds of places end up with nearby coordinates, because that is the layout which makes guessing easiest. To compare two places we use the <b>dot product</b> (multiply matching numbers, add up): large and positive when two arrows point the same way. Dividing out the lengths gives the <b>cosine</b>, a score between −1 and 1.</p>
      ~~~python
import numpy as np
cat, dog, car = np.array([.9, .1]), np.array([.8, .2]), np.array([.1, .9])   # made-up 2-number "meanings"
cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print("cat~dog %.2f   cat~car %.2f" % (cos(cat, dog), cos(cat, car)))
print("dot products: cat.dog %.2f  cat.car %.2f" % (cat @ dog, cat @ car))
~~~
      ~~~out
cat~dog 0.99   cat~car 0.22
dot products: cat.dog 0.74  cat.car 0.18
~~~
      <div class="analogy"><b>Picture it</b>A city map where shops of the same kind cluster into neighbourhoods. <i>Where it breaks:</i> a real model uses 768 to 12,288 coordinates, not 2, and the axes are not labelled "animal-ness"; useful directions are spread across many axes at once. <i>Differences</i> carry meaning too: the step "man → woman" is nearly the arrow "king → queen" (the lab shows it with hand-built 3-D words; in real models it works only roughly).</div>`},
    {lab:'embed3d'},
    {h:'A starting point, not the final meaning', html:R`
      <p>The word "bank" has one row in the table, yet it can mean a river's edge or a place holding money. The embedding is only the <i>opening note</i> on that token's page; attention (next section) rewrites it using the surrounding words, so "bank" next to "river" ends up very different from "bank" next to "loan". The same table appears at the far end: to score each possible next token, the model compares the final page with every row, and the token whose row points most the same way scores highest. The last page is a prediction of <i>where on the map the next word lives</i>.</p>
      <div class="sdeline"><b>As the engineer</b> This is the idea behind <b>embedding models</b> and vector search (the base of RAG, a later topic): text becomes a vector so that "similar meaning" becomes "nearby". Vectors from different models live on <i>different maps</i> and cannot be compared, so embed documents and queries with the same model and version. Storage is plain numbers: a million chunks at 1,536 numbers of 4 bytes is $10^6\times1536\times4\approx6.1$ GB. And do not build on the famous king − man + woman arithmetic; it is an intuition, not a feature.</div>`},
    {h:'The order problem', html:R`
      <p>Now the catch. Attention (next section) compares words with each other using only their vectors. Nothing in that comparison depends on <i>where</i> a word sits. Test it: shuffle the words, run attention, shuffle the output back, and you get the same answer.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(1)
X = rng.normal(size=(4, 8))                      # 4 "words", 8 numbers each
Wq, Wk, Wv = (rng.normal(size=(8, 8)) / np.sqrt(8) for _ in range(3))
def attend(X):
    S = (X @ Wq) @ (X @ Wk).T / np.sqrt(8)
    A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    return A @ (X @ Wv)
perm = [2, 0, 3, 1]                              # shuffle the words
print(np.allclose(attend(X)[perm], attend(X[perm])))
~~~
      ~~~out
True
~~~
      <p>So "dog bites man" and "man bites dog" would look identical: a bag of words. The model must be <i>told</i> where each word is. How would you do it?</p>
      <div class="ask"><b>Pause</b> Simplest idea: attach the number 1, 2, 3… to each word. Why does that go badly? <i>Answer:</i> the numbers grow without bound (position 50,000 would drown the word's own meaning), and "5 apart" does not look the same near the start of the text as near the end. We want a code that stays small, is unique per position, and makes "nearby" visible.</div>
      <p>Early fix: give every position its own learned vector and <i>add</i> it to the word's vector. GPT-2 did exactly this with a table of 1,024 rows, which also means it cannot go past 1,024 positions. A second fix: the <b>sine-wave clock</b>. Give each position a vector made of waves of many speeds. Like the hands of a clock, the fast ones flicker between neighbours and the slow ones barely move, so together they spell out a unique position, with nearby positions looking similar.</p>`},
    {h:'RoPE: encode position as a turn', html:R`
      <p>Modern open models (Llama, Qwen, Mistral, DeepSeek) use something neater, <b>RoPE</b>. The key observation: attention does not need to know "I am word 57". It needs to know <i>"that word is 3 places before me"</i>. So instead of stamping positions onto the words, rotate the question and the label before they are compared: a word at position $m$ has its query arrow turned by $m$ small angles, and a word at position $n$ has its key arrow turned by $n$ angles. When the two arrows are compared, only the <i>difference</i> in turn remains, which is the gap.</p>
      ~~~python
import numpy as np
turn = np.radians(30)                            # every step of position turns the arrow by 30 degrees
score = lambda m, n: np.cos((m - n) * turn)      # q = k = (1, 0), both rotated, then dot product
for m, n in [(1, 0), (5, 4), (105, 104), (3, 0), (4, 0), (10, 4)]:
    print(f"positions {m:3} and {n:3}: gap {m - n}  score {score(m, n):5.2f}")
~~~
      ~~~out
positions   1 and   0: gap 1  score  0.87
positions   5 and   4: gap 1  score  0.87
positions 105 and 104: gap 1  score  0.87
positions   3 and   0: gap 3  score  0.00
positions   4 and   0: gap 4  score -0.50
positions  10 and   4: gap 6  score -1.00
~~~
      <p>Positions 1 and 0, 5 and 4, or 105 and 104 give the same score because the gap is the same. That is the whole point: "the word right before me" means the same thing anywhere in the text. A real model does this with many pairs of numbers turning at different speeds, a fast hand for telling neighbours apart and a slow one for telling distant words apart, in <i>every</i> attention layer. Move the sliders to see it.</p>`},
    {lab:'rope'},
    {h:'Why this decides how long a context can be', html:R`
      <p>A model trained on texts up to 4,096 tokens has only seen turns up to 4,096 steps' worth. Feed it 16,384 and the arrows reach angles it never met; quality does not fade gently, it falls off a cliff. The standard repairs: <b>squeeze</b> the positions (divide by 4 so 16,384 steps look like 4,096: position interpolation) or <b>slow the slow hands</b> by raising the base (with base 10,000 the slowest hand turns once per 54,410 positions; Llama 3's base of 500,000 gives once per 2,559,196), each followed by a short round of training on longer texts.</p>
      <div class="sdeline"><b>As the engineer</b> A model "supports 128k" because someone trained it that way, not because a setting says so. If you serve an open model beyond its trained length you are betting on a scaling recipe, so <b>measure quality at your real lengths</b> with a handful of your own long examples. Even inside a hosted window, quality can sag toward the middle (section 7).</div>`},
   ],
   terms:[
    ['Embedding','A token\'s row in the big table: a list of numbers that acts as its coordinates on the "map of meaning".'],
    ['Dot product / cosine','How much two arrows point the same way: the basic "are these alike?" score.'],
    ['Positional encoding','Extra information that tells the model where each token sits in the text.'],
    ['RoPE','Rotating queries and keys by position, so what is compared is the gap between two tokens.'],
    ['Position interpolation','Squeezing positions so a longer text maps onto the range the model was trained on.']],
   takeaways:[
    'An embedding is a trained row lookup: similar-in-use tokens get nearby coordinates, and directions can carry relations.',
    'It is a starting point: attention rewrites each token\'s vector using its neighbours.',
    'Attention ignores order by itself (shuffle in, shuffle out), so position has to be injected.',
    'RoPE turns queries and keys so scores depend on the gap; context-length extension means rescaling positions or slowing the turns.'],
   links:[['Jay Alammar — The Illustrated Word2vec','https://jalammar.github.io/illustrated-word2vec/'],['EleutherAI — Rotary Embeddings: a relative revolution','https://blog.eleuther.ai/rotary-embeddings/'],['Chris Olah — Deep Learning, NLP, and Representations','https://colah.github.io/posts/2014-07-NLP-RNNs-Representations/']],
   check:[
    ['Semantic search returns nonsense after a teammate re-embeds the user queries with a newer embedding model but leaves the stored document vectors alone. Why?', R`<p>Each embedding model draws its own map. A point at coordinates (0.2, −0.7, …) in one map has nothing to do with the same coordinates in another, so distances between a query from map B and documents from map A are meaningless. Re-embed everything with the same model and version (and store the model name with the vectors).</p>`],
    ['A model was trained with 4,096-token texts. You feed it 16,384 tokens, nothing changed. What do you expect, and what are two ways to fix it?', R`<p>Expect a cliff, not a slope: the position turns are in a range the model never saw, so attention scores become unreliable. Fixes: squeeze positions by the ratio $16384/4096=4$ (position interpolation), or raise the RoPE base so the slow hands turn more slowly; either is followed by a brief fine-tune on long text. Or simply choose a model that was trained for that length.</p>`],
    ['With 30° of turn per position, what score do two tokens at gap 0, gap 3 and gap 6 get, and why would the same gap near position 5 and near position 5,000 score the same?', R`<p>The score is $\cos(\text{gap}\times30^\circ)$: gap 0 gives 1, gap 3 gives $\cos90^\circ=0$, gap 6 gives $\cos180^\circ=-1$. Only the difference in turn survives the comparison, so where the pair sits in the text is irrelevant, which is exactly the "the word two before me" meaning language needs.</p>`]]},

  /* ------------------------------------------------------------------ 3 */
  {id:'attention', title:'Attention: a soft lookup that lets words read each other',
   hook:'"The animal didn\'t cross the street because it was too tired." What does "it" point to, and how could a pile of arithmetic work that out?',
   blocks:[
    {h:'The need: words must read other words', html:R`
      <p>Up to now each token has its own page and nobody talks to anybody. But the meaning of "it" is <i>defined</i> by another word. What is the simplest way to let tokens share information? Let every token take the <b>average</b> of all the tokens before it. That blurs everything together: "it" would receive a smudge of "the", "didn't", "street" and "animal" in equal parts. What we want is a <i>selective</i> average: "it" listens mostly to "animal", the verb listens to its subject, a closing bracket listens to its opener. And <i>who to listen to has to depend on the word asking.</i></p>
      <p>So let each word ask a question and let every other word advertise what it is. That is attention.</p>`},
    {h:'Ask, advertise, hand over', html:R`
      <p>From each token's vector, three learned recipes produce three smaller vectors:</p>
      <ul><li>a <b>query</b>: what am I looking for? ("it" asks for a living thing that could be tired.)</li>
      <li>a <b>key</b>: how do I describe myself? ("animal" advertises: living thing, noun.)</li>
      <li>a <b>value</b>: what do I give you if you pick me? (what "animal" contributes to the asker's page.)</li></ul>
      <p>The steps are: (1) score every key against the query with a dot product (do the arrows point the same way?); (2) turn the scores into shares that are positive and add up to 100% with a <b>softmax</b>; (3) hand back the <b>blend</b> of the values, weighted by those shares. If you know a Python dictionary, this is one: <code>d[query]</code> finds the entry whose key <i>exactly</i> equals the query. Attention is a <b>soft dictionary</b>: it compares the query to <i>all</i> keys, gives each a share, and returns a blend instead of one entry.</p>
      ~~~python
import numpy as np
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
q = np.array([1., 0.])                           # what this word is looking for
K = np.array([[2., 0.], [0., 1.], [1., 1.]])     # the three labels on offer
V = np.array([[1., 0.], [0., 1.], [1., 1.]])     # what each one hands over if chosen
for sharp in [1.0, 10.0]:
    w = softmax(sharp * (K @ q) / np.sqrt(2))    # match scores -> weights that sum to 1
    print(f"picky x{sharp:<4}", "weights", w.round(3), " answer", (w @ V).round(3))
print("hard lookup (take the best match only):", V[(K @ q).argmax()])
~~~
      ~~~out
picky x1.0  weights [0.576 0.14  0.284]  answer [0.86  0.424]
picky x10.0 weights [0.999 0.    0.001]  answer [1.    0.001]
hard lookup (take the best match only): [1. 0.]
~~~
      <p>The first label matches best (score 2), so it gets 58% of the blend, the third gets 28%, the second 14%, and the answer is a mix of all three. Make the matching "picky" (multiply the scores by 10) and the shares collapse onto one key: attention <i>becomes</i> the hard dictionary lookup. Soft lookups are what make the whole machine trainable: because the shares change smoothly when the numbers change, the network can be nudged, step by step, towards <i>what to ask and what to advertise</i>. Play with it:</p>`},
    {lab:'lookup'},
    {h:'One small detail that matters: the scale', html:R`
      <p>The picky slider hints at a practical problem. The dot product of two random vectors grows with their length: with 64 numbers each, scores typically wander about ±8 (I measured 8.0 over 20,000 random pairs), and after the softmax's exponential one key beats the rest by a factor near 3,000. That is an all-or-nothing pick from the very start, and a saturated softmax barely reacts to small changes, so learning stalls. The cure is the "$/\sqrt{d}$" in every attention diagram: divide the scores by the square root of the vector length (here 8, back to a spread of 1), a volume control that keeps the softmax soft early in training.</p>`},
    {h:'No peeking: the causal mask', html:R`
      <p>The model is trained by guessing the next token. If the word at position 5 could read position 6, it would just copy the answer. So we put up a blindfold: each token may attend to itself and to tokens <i>before</i> it, never after. Implementation: before the softmax, set the scores for forbidden positions to $-\infty$, which makes their shares exactly zero. Picture the grid of "who listens to whom": the upper right triangle is blacked out. Tick the box in the lab above and watch the hidden words drop out.</p>
      <p>This is also the payoff of the earlier Pause: with the blindfold in place the model can read a 1,000-token text <i>once</i> and be graded on 999 guesses at the same time, each position seeing only what was to its left. The same triangle matters later for speed: since old tokens never look at new ones, what they computed never changes, which is what makes the KV cache possible (section 7). Encoder models such as BERT drop the blindfold and read in both directions; great for understanding text, but they cannot be run as a generator.</p>
      <div class="ask"><b>Pause</b> If a query scores exactly 2 against two keys and 0 against a third, what shares do they get? <i>Answer:</i> $e^2=7.39$ twice and $e^0=1$ once, total 15.78, so shares 47%, 47% and 6%. Equal scores, equal shares; the loser still keeps a sliver, which is why the blend is "soft".</div>`},
    {h:'Many questions at once: heads', html:R`
      <p>One question per layer is too few. A token may need to find its previous word, <i>and</i> the matching bracket, <i>and</i> its subject. So each layer runs several small attentions side by side, called <b>heads</b> (12 in GPT-2 small, 32 to 64 in big models). Each head has its own question and label recipes and works with shorter vectors; their outputs are glued back together and mixed. The cost does not rise with the number of heads, because the vectors are simply sliced thinner. Researchers have found heads with recognisable jobs (the previous token, the earlier copy of the current word, quotes, syntax), plus heads that park their attention on the first token as a "nothing to do" resting place. But most heads in a big model are not understood, and "each head has one tidy job" is an idealisation.</p>`},
    {h:'The price of the lookup: everyone against everyone', html:R`
      <p>Every token scores every earlier token, so the table of scores is $n\times n$. Count it, per head, per layer, and then for a whole model:</p>
      ~~~python
for n in [1_000, 10_000, 100_000]:
    print(f"{n:>7,} tokens -> {n*n:>14,} pairs to score per head per layer")
print(f"1,000 tokens, 32 heads, 32 layers: {1000*1000*32*32:,} scores")
~~~
      ~~~out
  1,000 tokens ->      1,000,000 pairs to score per head per layer
 10,000 tokens ->    100,000,000 pairs to score per head per layer
100,000 tokens -> 10,000,000,000 pairs to score per head per layer
1,000 tokens, 32 heads, 32 layers: 1,024,000,000 scores
~~~
      <p>Ten times the text means a hundred times the pairs. Section 7 follows this wall into long context, memory and cost.</p>
      <div class="sdeline"><b>As the engineer</b> Attention is the mechanism behind "the model can only use what is in the context": a fact outside the window cannot be listened to, full stop. Shares must add up to 100%, so every extra token in the prompt takes a slice of the attention budget; an instruction buried in the middle of a very long prompt can get a thinner slice than one near the start or end. <b>When you see</b> an instruction ignored in a long prompt, <b>think</b> "too much competing material, bad position": move it to the end, repeat it, or cut the prompt down with retrieval. Do not read attention shares as a faithful explanation of <i>why</i> the model answered as it did; they show where it looked in one layer, not what it concluded.</div>`},
   ],
   terms:[
    ['Query / key / value','Each token\'s question (what I seek), label (how I can be matched) and cargo (what I hand over if picked).'],
    ['Attention weights','The shares (adding to 100%) a token gives to the tokens it listens to.'],
    ['Softmax','Turns any list of scores into positive shares that add up to 1; bigger scores get bigger shares.'],
    ['Causal mask','The blindfold: a token may only listen to itself and earlier tokens.'],
    ['Head','One of several side-by-side attentions in a layer, each asking its own kind of question.']],
   takeaways:[
    'Attention is a soft dictionary: each token\'s query is matched against every key, and it receives a share-weighted blend of the values.',
    'The causal mask lets one pass train all positions at once and, because old tokens never change, lets you cache them later.',
    'Heads are parallel questions; the cost is the same, but only some heads have jobs we understand.',
    'Every token against every token means cost grows with the square of the length, and shares dilute as the prompt gets longer.'],
   links:[['3Blue1Brown — Visualizing attention','https://www.3blue1brown.com/lessons/attention/'],['Jay Alammar — The Illustrated Transformer','https://jalammar.github.io/illustrated-transformer/'],['Transformer Explainer — run GPT-2 in your browser','https://poloclub.github.io/transformer-explainer/']],
   check:[
    ['Your 8,000-token prompt works. The 32,000-token version of the same task is 4× more text, but its attention work is how many times larger, and why?', R`<p>Attention compares every token with every other, so work scales with $n^2$: $4^2=16$ times larger. The weight computations in the rest of the layers only scale about 4×, so as prompts grow, attention takes a growing share of the time and memory.</p>`],
    ['The instruction "answer in French" sits in the middle of a 50,000-token prompt and the model replies in English. Give two likely reasons and two fixes.', R`<p>Reasons: the instruction competes with a huge amount of other text for a fixed 100% of attention, and positions in the middle of long inputs tend to be used less well than the start and end. Fixes: put the instruction at the end (or the start) and repeat it; and cut the context, for example by retrieving only the relevant passages instead of pasting everything.</p>`],
    ['A model has to predict the word after "I take my coffee with milk and". In training the word "sugar" is actually the next token. Why must "sugar" be hidden from the position that predicts it?', R`<p>If that position could attend to the token it is supposed to predict, the cheapest strategy would be to copy it, the loss would drop to near zero, and nothing useful would be learned. The causal mask blocks every look to the right, so the only way to lower the loss is to learn real patterns from the words on the left.</p>`]]},

  /* ------------------------------------------------------------------ 4 */
  {id:'block', title:'The Transformer block: read, think, write — on a shared notebook',
   hook:'Attention lets words swap notes. But who does the thinking, and how can you stack ninety-six rounds of it without the message turning to mush?',
   blocks:[
    {h:'One layer is three moves', html:R`
      <p>Return to the notebook from the map. Each token owns a page: a vector of, say, 4,096 numbers. One layer, one <b>block</b>, does this to every page at once:</p>
      <div class="flow"><div class="st"><b>1 · Read</b><small>attention: look at the pages on my left</small></div><i>→</i><div class="st"><b>2 · Write</b><small>add what I learned to my page</small></div><i>→</i><div class="st"><b>3 · Think</b><small>the MLP: work on my page alone</small></div><i>→</i><div class="st"><b>4 · Write</b><small>add the result to my page</small></div></div>
      <p>Because the page has the same size going in and coming out, you can chain as many blocks as you like. The running page is called the <b>residual stream</b>. In the early layers it holds something like "this is the word <i>bank</i>"; later it holds "a riverbank in a fishing story, and the next word is probably <i>of</i>". Attention is the <i>only</i> place tokens talk to one another; everything else happens to each token alone.</p>`},
    {h:'Why add, instead of replace?', html:R`
      <p>The tempting design is the opposite: each layer takes the page and writes a fresh one. Why did the designers insist on <i>adding</i>? Run the experiment. Take a random 16-number "word", pass it through 12 random layers, and measure how much of the original is still readable (1 = all of it, 0 = nothing).</p>
      <div class="ask"><b>Pause</b> Predict first: if every layer rewrites the page, how much of the original word survives 12 layers? And if every layer only adds a small note?</div>
      ~~~python
import numpy as np
cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
def run(add, edit, layers=12, d=16, seed=0):
    r = np.random.default_rng(seed)
    x0 = r.normal(size=d); x = x0.copy()
    for _ in range(layers):
        scale = np.sqrt((x ** 2).mean())                              # keep the numbers a sensible size
        f = np.tanh(r.normal(size=(d, d)) / np.sqrt(d) @ (x / scale)) * scale   # this layer's "thinking"
        x = x + edit * f if add else f                                # add a note, or rewrite the page
    return cos(x, x0)                                                 # how much of the original is left?
for add, edit in [(False, 1.0), (True, 1.0), (True, 0.3)]:
    avg = np.mean([run(add, edit, seed=s) for s in range(200)])
    print("add a note" if add else "rewrite   ", "size", edit, "-> similarity to the original after 12 layers: %.2f" % avg)
~~~
      ~~~out
rewrite    size 1.0 -> similarity to the original after 12 layers: -0.01
add a note size 1.0 -> similarity to the original after 12 layers: 0.16
add a note size 0.3 -> similarity to the original after 12 layers: 0.82
~~~
      <p><i>Answer:</i> with rewriting, essentially none (−0.01 on average, averaged over 200 random setups); with small added notes, 0.82. It is the telephone game: rewriting at every step loses the message; adding keeps it and layers only <i>refine</i>. Two more reasons, both important when you ever read about training. First, learning needs a signal to travel from the output back to the early layers; the "add" path is a straight highway for it, while through a chain of rewrites that signal shrinks to almost nothing, which is the reason 100-layer networks were impractical before this trick. Second, at the start of training each layer's note is tiny, so the whole network begins as "pass the page along", a gentle starting point that training then bends. Try it in the lab and drag the note size up.</p>`},
    {lab:'notebook'},
    {h:'Keep the numbers tame: normalisation', html:R`
      <p>If every layer keeps adding, the numbers on a page could drift larger and larger or shrink away. So before a layer reads the page, a <b>normalisation</b> step rescales it to a standard size, like a volume knob on a radio. <b>LayerNorm</b> subtracts the page's average and divides by its spread: the page $[2,4,6,8]$ becomes $[-1.34,-0.45,0.45,1.34]$ (average 0, spread 1). Newer models use a cheaper cousin called RMSNorm. The normalised copy goes <i>into</i> the layer, while the un-normalised page stays on the highway, which keeps the notebook clean. Where the knob sits ("pre-norm") is what made very deep stacks trainable in practice.</p>`},
    {h:'Thinking alone: the MLP', html:R`
      <p>After a token has collected information from its neighbours, it needs to <i>do something</i> with it. The <b>MLP</b> (a small two-layer network from the deep-learning topic) works on one page at a time: expand it to four times the width, apply a non-linear squash such as ReLU (keep positives, zero out negatives), then compress back. The squash is essential: without it, two stacked steps of plain arithmetic collapse into one and depth would buy nothing. Llama-style models use a gated variant (SwiGLU), same job.</p>
      <p>The MLP holds about two thirds of a block's numbers, and a useful (well-supported but not proven for everything) picture is that it works like a <b>memory of facts and patterns</b>: some of its units fire when the page looks like "the capital of France", and write the associated information into the notebook. Attention moves information <i>between</i> tokens; the MLP is where much of the stored knowledge is applied.</p>`},
    {h:'Reading a spec sheet: counting the numbers', html:R`
      <p>Each block holds about $12\,d^2$ numbers ($d$ = page width). GPT-2 small: $12\times12\times768^2\approx85$M in the blocks plus 38.6M in the token table, the famous 124M. Llama-2 7B: $12\times32\times4096^2\approx6.4$B plus about 0.26B in its two token tables, close to its published 6.7B. At 2 bytes per number (the usual 16-bit format) a 7B model's weights take about 14 GB, and generating one token costs roughly 2 operations per weight.</p>`},
    {h:'Mixture of experts: a big hospital, small visits', html:R`
      <p>Parameters usually come with a cost: every token goes through every one. A <b>mixture of experts (MoE)</b> breaks that link. Replace the single MLP in a block by, say, 8 separate MLPs (the <b>experts</b>) and add a tiny <b>router</b> that scores the experts for each token; only the best two run, blended by the router's shares.</p>
      <div class="analogy"><b>Picture it</b>A hospital with eight specialists and a triage nurse. Each patient sees the two most relevant doctors, not all eight. The hospital holds a lot of expertise, but each visit uses only a slice. <i>Where it breaks:</i> the "specialties" are not neat subjects like cardiology; they are whatever split training found useful, and the router has to be nudged to spread patients out, or two favourites get all the work.</div>
      ~~~python
import numpy as np
router = np.array([0.3, 2.4, 0.2, 0.1, 0.9, -0.4, 0.2, 0.0])
top = np.argsort(-router)[:2]
g = np.exp(router[top]) / np.exp(router[top]).sum()
print("experts", top + 1, "gates", g.round(3))
d, L, ff, E, k, V, kv = 4096, 32, 14336, 8, 2, 32000, 1024
attn = 2 * d * d + 2 * d * kv; expert = 3 * d * ff
rest = 2 * V * d + L * (attn + d * E + 2 * d) + d
print(f"total {(rest + L*E*expert)/1e9:.1f}B, active per token {(rest + L*k*expert)/1e9:.1f}B")
~~~
      ~~~out
experts [2 5] gates [0.818 0.182]
total 46.7B, active per token 12.9B
~~~
      <p>The token goes to experts 2 and 5 with weights 82% and 18%. The second line is Mixtral-style arithmetic: 46.7B numbers in total but only 12.9B used per token, which is why "8x7B" is not 56B (attention is shared). It stores like a 47B model and computes like a 13B one. The catch: <b>all experts must sit in memory</b>, so MoE saves computing, not memory, and spreading experts over GPUs adds traffic. Try the router and press Rebalance.</p>`},
    {lab:'moe'},
    {h:'What to take from the block', html:R`
      <div class="sdeline"><b>As the engineer</b> A spec sheet is a recipe for hardware sizing. <b>Total parameters × bytes per weight</b> is the memory just to load the model: 7B at 2 bytes is 14 GB, at half a byte (4-bit) 3.5 GB (section 8). <b>Active parameters</b> set the arithmetic per token, so they drive speed and price per token. Dense models have equal numbers; for MoE they differ ("47B total, 13B active" = the memory of a 47B, the speed of a 13B). <b>When you see</b> a model advertised by its active size, <b>ask</b> what GPU memory the total needs.</div>`},
   ],
   terms:[
    ['Residual stream','The running page of numbers for each token; every layer reads it and adds notes to it.'],
    ['LayerNorm / RMSNorm','Rescales a page to a standard size before a layer reads it, like a volume knob.'],
    ['MLP','The per-token thinking step: widen, squash with a non-linearity such as ReLU, narrow.'],
    ['Mixture of experts','Many alternative MLPs with a router that picks the best two or so for each token.'],
    ['Total vs active parameters','All numbers you must store versus the numbers actually used on one token.']],
   takeaways:[
    'A block is read (attention) → add → think (MLP) → add; same shape in and out, so blocks stack.',
    'Adding keeps the original word readable and gives learning a straight path back; rewriting at every layer loses both.',
    'The MLP is where most numbers, and much stored knowledge, live; a block has about $12d^2$ numbers.',
    'MoE separates memory (all experts) from compute (the few that run); read both numbers on a spec sheet.'],
   links:[['3Blue1Brown — How might LLMs store facts (the MLP layers)','https://www.3blue1brown.com/lessons/mlp/'],['Maarten Grootendorst — A visual guide to Mixture of Experts','https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts'],['Anthropic — A mathematical framework for Transformer circuits (the residual stream)','https://transformer-circuits.pub/2021/framework/index.html']],
   check:[
    ['A vendor offers "an 8x7B mixture-of-experts" and a "13B dense" model. Compare speed per token and GPU memory.', R`<p>Using the Mixtral-style numbers: the MoE uses about 12.9B numbers per token, so it runs at about the speed of a 13B dense model. But all 46.7B numbers must be loaded: about $46.7\times2\approx93$ GB in 16-bit, against $13\times2=26$ GB for the dense one. So similar speed, much more memory (and usually better quality than the 13B, since it holds more knowledge).</p>`],
    ['Someone proposes removing the add-back from every layer "to simplify the network" in a 96-layer model. What do you predict?', R`<p>The page is rewritten 96 times, so the original word information is washed out (the toy experiment: similarity about 0 after 12 layers), and the learning signal from the output has to pass through 96 rewrites on the way back, so it shrinks to nothing. Expect the model to be extremely hard or impossible to train. The additive path is not decoration.</p>`],
    ['You have one 24 GB GPU. Can you run a 13B model in 16-bit? In 4-bit? What else needs memory besides the weights?', R`<p>16-bit: $13\text{B}\times2=26$ GB, which does not fit. 4-bit: $13\text{B}\times0.5=6.5$ GB, which fits with lots of room. Beyond the weights you need the KV cache (grows with conversation length and the number of simultaneous users, section 7) and working space, so "weights fit" is necessary, not sufficient.</p>`]]},

  /* ------------------------------------------------------------------ 5 */
  {id:'pretrain', title:'Pretraining: where the abilities come from',
   hook:'Nobody wrote rules for grammar, facts or code. The model got them from one game, played a few trillion times. What is the game, what does it teach, and how do you spend a budget on it?',
   blocks:[
    {h:'The game: guess the next token, and be surprised', html:R`
      <p>Take any text. Hide each token in turn and ask the model to put probabilities on what it is. Where the model gave the true token a high probability it is rewarded; where it was caught out, it is penalised, and its numbers are nudged a little so the same mistake is less likely. No human labelled anything: the text supplies its own answers, so this is called <b>self-supervised</b> learning. The penalty is the <b>loss</b>, which is best read as <b>surprise</b>:</p>
      ~~~python
import numpy as np
for p in [0.9, 0.5, 0.01]:
    print(f"gave the true next token probability {p:<5} -> surprise (loss) {-np.log(p):.2f}")
print("guessing blindly among 50,257 tokens: %.2f" % np.log(50257))
for loss in [2.0, 1.0]:
    print("loss", loss, "-> perplexity %.1f" % np.exp(loss))
~~~
      ~~~out
gave the true next token probability 0.9   -> surprise (loss) 0.11
gave the true next token probability 0.5   -> surprise (loss) 0.69
gave the true next token probability 0.01  -> surprise (loss) 4.61
guessing blindly among 50,257 tokens: 10.82
loss 2.0 -> perplexity 7.4
loss 1.0 -> perplexity 2.7
~~~
      <p>Being almost sure and right costs 0.11; being nearly clueless (1% on the right answer) costs 4.61. A model that guesses blindly starts at 10.82. <b>Perplexity</b> turns the loss into a friendlier number: "as unsure as picking evenly among that many tokens". Good models land near 2 on web text, about 7 equally likely choices per step.</p>
      <p>Why does such a plain game teach so much? Because to guess "The capital of France is ___" you need the fact; to guess the next line of a program you need to model what the program does; to guess the end of a murder-mystery sentence you need to track who knew what. Prediction forces the model to absorb whatever regularities make prediction easier. The result is a <b>base model</b>: superb at continuing text, not yet an assistant. Turning it into one is the next topic (post-training).</p>
      <p>Notice what the game does <i>not</i> reward: truth. It rewards being <i>probable given the text</i>. Usually probable and true coincide. When they do not, you get fluent, confident, wrong answers (section 8).</p>`},
    {h:'The diet: what goes in', html:R`
      <p>The training text is mostly web pages, plus books, papers, code and encyclopaedias. Raw crawl is messy, so a pipeline <b>extracts</b> readable text, <b>filters</b> for language and quality, <b>deduplicates</b> (repeats get memorised and waste compute), <b>decontaminates</b> (removes copies of benchmark questions so test scores are honest), <b>mixes</b> sources in chosen proportions (Llama 3's reported mix: about 50% general knowledge, 25% maths and reasoning, 17% code, 8% multilingual) and packs everything into fixed-length chunks. The diet has exploded: about 300 billion tokens for GPT-3 (2020), around 15 trillion for Llama 3.</p>
      <div class="sdeline"><b>As the engineer</b> A model's skills mirror its diet: thin multilingual data means weak, token-hungry performance in those languages; heavy code data means strong code. The <b>knowledge cutoff</b> is where the text stops; the model is frozen there. Public benchmarks may have leaked into the diet, so check on a small set of your own real examples (a later topic, evals).</div>`},
    {h:'The bill: a simple rule for compute', html:R`
      <p>Each number takes part in 2 operations per token going forward and about 4 going backward to learn, so training costs about <b>6 operations per parameter per token</b>: compute $\approx6\times N\times D$ ($N$ parameters, $D$ training tokens).</p>
      ~~~python
for name, N, D in [("GPT-3", 175e9, 300e9), ("Chinchilla", 70e9, 1.4e12), ("Llama-3 8B", 8e9, 15e12)]:
    print(f"{name:11} compute 6*N*D = {6*N*D:.2e} FLOPs   tokens per parameter {D/N:,.0f}")
print("16 bytes/param to train a 7B model: %d GB vs %d GB to serve it in fp16" % (7e9*16/1e9, 7e9*2/1e9))
~~~
      ~~~out
GPT-3       compute 6*N*D = 3.15e+23 FLOPs   tokens per parameter 2
Chinchilla  compute 6*N*D = 5.88e+23 FLOPs   tokens per parameter 20
Llama-3 8B  compute 6*N*D = 7.20e+23 FLOPs   tokens per parameter 1,875
16 bytes/param to train a 7B model: 112 GB vs 14 GB to serve it in fp16
~~~
      <p>Those are 23-digit numbers: decades for one top accelerator, so runs use thousands of chips for weeks. Training needs about 16 bytes per parameter (weights, learning signals, optimiser bookkeeping) against 2 to just <i>run</i> the model, which is why you rent clusters to pretrain but can fine-tune on one machine.</p>`},
    {h:'Scaling laws: the shape of the payoff', html:R`
      <p>Researchers noticed something remarkable. Make a model bigger, feed it more tokens, spend more compute, and the loss falls along a <b>smooth, predictable curve</b>. A good mental model has three parts: <b>loss = a floor + a penalty for a model that is too small + a penalty for too little data</b>. The floor is the unpredictability of language itself (no model can know which of two equally good words a writer picked). The other two shrink as you scale, but with <b>diminishing returns</b>.</p>
      <div class="ask"><b>Pause</b> If you make a model ten times bigger (same data), does the loss improve ten times? Look at the numbers below before you answer.</div>
      ~~~python
import numpy as np
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658      # a 2024 refit of the Chinchilla data
L = lambda N, D: E + A / N**a + B / D**b
for N in [1e9, 1e10, 1e11, 1e12]:
    print(f"{N:.0e} parameters, 2T tokens: loss {L(N, 2e12):.3f}   (floor {E})")
for D in [1e11, 1e12, 1e13]:
    print(f"7B parameters, {D:.0e} tokens: loss {L(7e9, D):.3f}")
C = 5.88e23
Ns = np.logspace(8, 12, 40001); l = L(Ns, C / (6 * Ns)); i = l.argmin()
print(f"best split for {C:.2e} FLOPs: {Ns[i]:.2e} params, {C/(6*Ns[i]):.2e} tokens")
~~~
      ~~~out
1e+09 parameters, 2T tokens: loss 2.240   (floor 1.8172)
1e+10 parameters, 2T tokens: loss 2.044   (floor 1.8172)
1e+11 parameters, 2T tokens: loss 1.955   (floor 1.8172)
1e+12 parameters, 2T tokens: loss 1.916   (floor 1.8172)
7B parameters, 1e+11 tokens: loss 2.196
7B parameters, 1e+12 tokens: loss 2.084
7B parameters, 1e+13 tokens: loss 2.035
best split for 5.88e+23 FLOPs: 7.30e+10 params, 1.34e+12 tokens
~~~
      <p>Not even close: 2.240 → 2.044 → 1.955 → 1.916 for each 10× in size, creeping towards the floor of 1.82, and each step removes less than the last. The last line is the key question for anyone with a fixed budget: how big a model and how much data? A bigger model sees fewer tokens in the same budget, so the two penalties pull in opposite directions and there is a best split. The "Chinchilla" study found it near <b>20 tokens of text per parameter</b>, which showed that the first giants (GPT-3: about 2 tokens per parameter) were under-fed. Slide the budget in the lab and find the valley floor.</p>`},
    {lab:'scaling'},
    {h:'Then why are today\'s small models fed 1,875 tokens per parameter?', html:R`
      <p>Llama 3 8B saw about 15 trillion tokens, nearly a hundred times the "optimal" 20 per parameter. Was that a mistake? No: the 20-to-1 rule minimises the cost of <i>training</i> for a target loss, but a released model is trained once and then used billions of times, and every use costs in proportion to its size. If you plan to serve a lot, it pays to over-spend on training to get a <b>small model as good as a bigger one</b>. That is a big part of why a recent 8B model can match an older 70B one.</p>
      <p>What is honestly not settled: the fitted constants are uncertain (the original paper's printed values disagree with its own conclusion, and a 2024 replication re-fit them), so trust the <i>shape</i>, not the third decimal. The loss is smooth, but individual abilities can look flat and then jump, and how much of that "emergence" is real versus an artefact of all-or-nothing scoring is still debated. And the supply of good text is finite, which is why labs are turning to synthetic data and to spending extra compute at answer time.</p>
      <div class="sdeline"><b>As the engineer</b> Do not pretrain; <b>choose</b>. Compare models on <i>your</i> task, because size alone is a weak predictor: newer small models trained on more and better data often beat older big ones, and they are cheaper and faster to serve. Price and speed per token follow active size. And ask how recent the cutoff is and what languages and code the data covered. Fine-tuning (the next topic) adapts a base model on one machine; pretraining is a cluster-scale project.</div>`},
   ],
   terms:[
    ['Pretraining','The first, huge stage: learn to guess the next token on trillions of tokens of text.'],
    ['Base model','The pretrained model before it is taught to behave like an assistant.'],
    ['Loss (surprise)','How unlikely the model thought the true next token was; lower is better.'],
    ['Perplexity','The loss turned into "as unsure as picking evenly among this many choices".'],
    ['Scaling law','The smooth curve showing loss falls as parameters, data and compute grow, with diminishing returns.'],
    ['Compute-optimal','The split of a fixed budget between model size and data that gives the lowest loss (about 20 tokens per parameter).']],
   takeaways:[
    'Pretraining is a plain guessing game whose loss is surprise; to win it the model has to absorb facts, syntax and patterns.',
    'It rewards being probable, not true, which sets up hallucination.',
    'Training costs about $6ND$ operations and 16 bytes per parameter; this is why you choose and adapt models rather than pretrain.',
    'More scale means a smoothly lower loss with diminishing returns; models are over-fed relative to the optimum because serving cost dominates.'],
   links:[['Karpathy — Deep Dive into LLMs (pretraining, from the start)','https://www.youtube.com/watch?v=7xTGNNLPyMI'],['EleutherAI — Transformer Math 101','https://blog.eleuther.ai/transformer-math/'],['Hugging Face — FineWeb: how a pretraining dataset is cleaned','https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1']],
   check:[
    ['A vendor claims its new 7B model matches last year\'s 70B. Is that believable, and what do you ask before believing it?', R`<p>Believable: a small model trained on far more and better tokens can reach the loss of a bigger, under-fed one, and recent small models have done exactly this. Ask how many tokens it was trained on, what the data mix was (languages, code), and how it scores on <i>your own</i> test set rather than the vendor's benchmarks, which may have leaked into training.</p>`],
    ['Your assistant describes a product launched last month with confident, specific, wrong details. What is happening, and what do you change in the app?', R`<p>The model is frozen at its knowledge cutoff and the game it was trained on rewards a plausible continuation, so it fills the gap fluently instead of saying "I don't know". Do not try to fix this in the weights: put the facts in the context (retrieval or a search tool), tell the model to answer only from the supplied text, and require quotes or citations so you can check.</p>`],
    ['Estimate the training compute for a 7B model on 2 trillion tokens, and how long it takes on 1,000 accelerators that each sustain 400 trillion operations per second.', R`<p>$6\times7\times10^9\times2\times10^{12}=8.4\times10^{22}$ operations. The cluster delivers $1000\times4\times10^{14}=4\times10^{17}$ per second, so $8.4\times10^{22}/4\times10^{17}=2.1\times10^5$ s, about 2.4 days at perfect efficiency (real runs lose time to failures, restarts and imperfect utilisation, so allow considerably longer).</p>`]]},

  /* ------------------------------------------------------------------ 6 */
  {id:'decoding', title:'Choosing the next word: temperature, top-p and speculative decoding',
   hook:'The model hands you fifty thousand probabilities. Which one do you pick? The few dials in every API are the answer, and they set the personality of the output.',
   blocks:[
    {h:'Two bad ideas first', html:R`
      <p>The easiest policy is <b>greedy</b>: always take the single most probable token. It is deterministic and boring, and it can loop ("I think that I think that I think…") because the most probable continuation of a repeated phrase is more of the repetition. The opposite is <b>pure sampling</b>: draw a token in proportion to its probability. It is lively, but a 100,000-piece menu has a huge tail of individually unlikely, collectively substantial, mostly nonsensical options. Over a few hundred tokens you will certainly draw some of them, and one odd word can derail the rest of the sentence.</p>
      <p>Practical decoding sits in between with two moves: <b>reshape</b> the probabilities (temperature), then <b>cut the tail</b> (top-p and friends), then draw.</p>`},
    {h:'Temperature: a luck dial', html:R`
      <p>Divide the raw scores by a number $T$ before the softmax. $T=1$ is the model's own opinion. Below 1, the favourite pulls further ahead, and as $T\to0$ you get greedy. Above 1, the shares even out, and very high $T$ approaches a coin toss over the whole menu. Scores for the word after "The capital of France is" (illustrative numbers):</p>
      ~~~python
import numpy as np
words  = [" Paris", " the", " a", " located", " known", " Lyon", " France", " not"]
logits = np.array([8.0, 5.5, 4.9, 4.0, 3.5, 3.0, 2.0, 1.5])
def probs(T=1.0, top_p=None):
    p = np.exp(logits / T); p /= p.sum()
    if top_p:
        order = np.argsort(-p); cum = np.cumsum(p[order])
        p[order[np.searchsorted(cum, top_p) + 1:]] = 0; p /= p.sum()
    return p
for label, p in [("T=1", probs()), ("T=0.5", probs(0.5)), ("T=2", probs(2)), ("T=1, top-p 0.9", probs(top_p=0.9))]:
    print(f"{label:15}", p.round(3))
~~~
      ~~~out
T=1             [0.857 0.07  0.039 0.016 0.01  0.006 0.002 0.001]
T=0.5           [0.991 0.007 0.002 0.    0.    0.    0.    0.   ]
T=2             [0.524 0.15  0.111 0.071 0.055 0.043 0.026 0.02 ]
T=1, top-p 0.9  [0.924 0.076 0.    0.    0.    0.    0.    0.   ]
~~~
      <p>At $T=1$ Paris gets 86%. Halve the temperature and it jumps to 99%; double it and it falls to 52%, with every other word getting a real chance. Notice that temperature never changes the <i>ranking</i>, only how decisively the leader wins.</p>`},
    {lab:'sampler'},
    {h:'Cut the tail: top-k, top-p, min-p', html:R`
      <p>Even at moderate temperature the junk in the tail adds up. So after reshaping, throw the tail away and renormalise what is left. <b>Top-k</b> keeps the $k$ best tokens (say 40), but fixed $k$ is wrong when the model is sure (40 is far too many) or unsure (40 may be too few). <b>Top-p</b> (nucleus) keeps the <i>smallest set whose probabilities add up to p</i>, say 0.9, so the shortlist adapts: one token when the model is confident, many when it is not. In the last row above, Paris (0.857) plus "the" (0.070) make 0.927, which passes 0.9, so only those two survive and are rescaled to 92% and 8%. <b>Min-p</b> keeps tokens whose probability is at least some fraction of the leader's, which also adapts and behaves well at high temperature.</p>
      <div class="ask"><b>Pause</b> You are extracting invoice totals into JSON. Which temperature would you choose, and what about writing ten playful names for a pet shop? <i>Answer:</i> near 0 for the invoice (there is one right answer, variety is a bug) and around 1 with top-p near 0.95 for the names (variety is the point).</div>
      <table><tr><th>job</th><th>typical setting</th><th>why</th></tr>
      <tr><td>extraction, classification, JSON, code that must compile</td><td>$T\approx0$ to 0.3</td><td>one right answer</td></tr>
      <tr><td>chat and Q&amp;A</td><td>$T\approx0.5$–$0.8$, top-p 0.9–0.95</td><td>fluent yet faithful</td></tr>
      <tr><td>brainstorming, fiction</td><td>$T\approx1$, top-p 0.95 or min-p</td><td>diversity matters</td></tr></table>
      <p>Change one dial at a time; temperature and top-p both control randomness, so moving both makes behaviour hard to reason about. Other dials you will meet: <i>max tokens</i> (stop after this many), <i>stop sequences</i> (stop when this text appears), <i>frequency and presence penalties</i> (discourage reusing tokens), <i>seed</i> (reproducible draws) and <i>logprobs</i> (the probabilities of the chosen token and its runners-up). Logprobs are a window into how sure the model was, which makes them useful for confidence checks on classification.</p>
      <p>The same cutting idea gives <b>constrained decoding</b>: to force valid JSON, at every step set the scores of tokens that would break the grammar to $-\infty$ (just like the causal mask), so the output is guaranteed to parse. <b>Beam search</b> keeps the best few whole candidate sequences instead of drawing; it suits translation but tends to give bland prose, so chat models sample.</p>`},
    {h:'Speculative decoding: guess ahead, then check', html:R`
      <p>Each new token needs one full pass, and, as section 7 explains, that pass is slow mostly because the weights must be read from memory, not because the arithmetic is hard. Here is the loophole: <i>checking</i> four tokens in one pass costs about the same as producing one, since the weights are read once either way. So let a small, fast <b>draft model</b> guess the next few tokens, then let the big model score all of them in a single pass. Walk through the guesses left to right and keep each one the big model agrees with; at the first disagreement, swap in the big model's own choice and discard the rest. A clever acceptance rule makes the outcome <b>exactly</b> what the big model would have produced alone; it is a speed trick, not an approximation.</p>
      ~~~python
alpha, k, c = 0.8, 4, 0.1          # chance a drafted token is accepted, tokens drafted, draft cost vs big model
per_pass = (1 - alpha ** (k + 1)) / (1 - alpha)
print("tokens per big-model pass: %.2f" % per_pass, "  speed-up: %.1fx" % (per_pass / (1 + k * c)))
~~~
      ~~~out
tokens per big-model pass: 3.36   speed-up: 2.4x
~~~
      <p>If the draft agrees 80% of the time and drafts 4 tokens, each expensive pass yields about 3.4 tokens, and after paying for the drafts the net gain is about 2.4×. If the draft rarely agrees, the gain disappears (never the correctness). It helps most on predictable text: boilerplate, code, repeated names.</p>
      <div class="sdeline"><b>As the engineer</b> Pick settings by task and <b>log them with every request</b>, so a strange output can be reproduced. <b>Temperature 0 is almost, not exactly, deterministic</b>: floating-point sums depend on how requests are batched on the GPU, and near-ties can flip, so never write tests that demand identical strings; assert on structure and on scores from evals. Need one reliable answer? Use schema-constrained output, not a prayer in the prompt. Need higher accuracy on hard questions? Sampling several answers and taking the majority works but multiplies cost by the number of samples. Speculative decoding is mostly something your serving stack or provider does for you; <b>when you see</b> faster streaming at identical quality, that may be why.</div>`},
   ],
   terms:[
    ['Greedy','Always take the most probable token: deterministic, but dull and loop-prone.'],
    ['Temperature','A dial that divides the scores before the softmax: low is decisive, high is adventurous.'],
    ['Top-p (nucleus)','Keep only the smallest set of tokens whose probabilities add up to p, then draw from them.'],
    ['Logprobs','The model\'s probabilities (in log form) for the chosen token and its runners-up; a confidence signal.'],
    ['Constrained decoding','Blocking tokens that would break a required format, so the output always parses.'],
    ['Speculative decoding','A small model drafts several tokens and the big one verifies them in one pass; same output, faster.']],
   takeaways:[
    'Greedy is dull, pure sampling is erratic; real decoding reshapes with temperature, cuts the tail with top-p or min-p, then draws.',
    'Match the dials to the job: near zero for exact answers, moderate for chat, higher for creative work; change one dial at a time.',
    'Temperature 0 is nearly but not perfectly repeatable; design tests and logic that tolerate variation.',
    'Speculative decoding gives a 2 to 3 times speed-up with the same output distribution when a cheap draft agrees often.'],
   links:[['Hugging Face — How to generate text: decoding methods','https://huggingface.co/blog/how-to-generate'],['Karpathy — Let\'s build GPT (sampling at the end, video)','https://www.youtube.com/watch?v=kCc8FmEb1nY']],
   check:[
    ['Your support bot, at temperature 1 with no other settings, occasionally drops a bizarre word into a long answer. Which dial do you reach for first, and why does the problem exist?', R`<p>Lower the temperature (say 0.5 to 0.7) and add top-p around 0.9 to 0.95. The cause is the long tail: each junk token has tiny probability, but there are tens of thousands of them, so over hundreds of tokens one gets drawn, and the rest of the sentence adapts to it. Cutting the tail removes those options entirely.</p>`],
    ['The same prompt at temperature 0 gives a slightly different answer one run in a hundred. Is the model broken, and what should your tests look like?', R`<p>No. At temperature 0 the choice is the top token, but when two tokens are nearly tied, tiny floating-point differences (caused by batching and the order of additions on the GPU) can swap them, and the rest of the text follows. Assert on structure (valid JSON, required fields) and on aggregate accuracy over many cases, not on exact strings.</p>`],
    ['A draft model agrees with the big model 60% of the time, drafts 4 tokens, and each drafted token costs 10% of a big-model token. What speed-up do you expect? Is it worth it?', R`<p>Tokens per big pass $=\frac{1-0.6^5}{1-0.6}\approx2.31$. Cost per round $=1+4\times0.1=1.4$. Speed-up $\approx2.31/1.4\approx1.65\times$. Still a worthwhile gain, though clearly less than with 80% agreement (2.4×); the output quality is unchanged either way.</p>`]]},

  /* ------------------------------------------------------------------ 7 */
  {id:'serving', title:'Speed and cost of a conversation: KV cache, context windows, FlashAttention',
   hook:'Same model, same question: once with a 200-token prompt, once with a 100,000-token document. Why does the second feel like a different machine? Follow one request and see where the time and the money go.',
   blocks:[
    {h:'The loop and its waste', html:R`
      <p>Generation is a loop: run the model on the text so far, take the prediction for the last position, append the token, run again. Do it naively and step 200 re-reads and re-processes all 199 tokens before it, though nothing about them has changed. The blindfold from section 3 is why: an old token only ever looked leftwards, so what it computed can never be affected by new tokens. Everything the later tokens need from an old token is its <b>key and value</b> (the label and the cargo from section 3).</p>
      <p>So store them. That store is the <b>KV cache</b>: at each step compute the query, key and value of only the <i>new</i> token, append its key and value to the cache, and let the new query look at all the cached keys. You know this trick; here is its size and its price tag.</p>
      ~~~python
P, n = 16, 200                                    # prompt tokens, tokens we generate
without_cache = sum(P + r for r in range(n))      # every step re-reads the whole text so far
with_cache = P + (n - 1)                          # every token is processed exactly once
print(without_cache, with_cache, round(without_cache / with_cache, 1))
~~~
      ~~~out
23100 215 107.4
~~~
      <p>A 16-token prompt and 200 generated tokens: 23,100 token-passes without a cache, 215 with it. Work that grows with the square of the output length becomes work that grows in a straight line. The price is <b>memory</b>: the cache holds a key and a value for every token, in every layer, for every key-value head.</p>
      ~~~python
def kv_bytes(layers, kv_heads, d_head=128, bytes_per=2):
    return 2 * layers * kv_heads * d_head * bytes_per          # keys AND values, every layer
for name, L, kvh in [("Llama-2 7B (full multi-head)", 32, 32), ("Llama-3 8B (grouped-query)", 32, 8)]:
    b = kv_bytes(L, kvh)
    print(f"{name:29}{b/1024:4.0f} KiB/token   4k chat: {b*4096/2**30:.2f} GiB   100 users: {100*b*4096/2**30:5.0f} GiB   128k: {b*131072/2**30:4.0f} GiB")
print("decode ceiling: 14 GB of weights / 1 TB/s = %.0f ms per token = %.0f tokens/s" % (14/1000*1000, 1000/14))
~~~
      ~~~out
Llama-2 7B (full multi-head)  512 KiB/token   4k chat: 2.00 GiB   100 users:   200 GiB   128k:   64 GiB
Llama-3 8B (grouped-query)    128 KiB/token   4k chat: 0.50 GiB   100 users:    50 GiB   128k:   16 GiB
decode ceiling: 14 GB of weights / 1 TB/s = 14 ms per token = 71 tokens/s
~~~
      <p>A 4,000-token chat on the older 7B model needs 2 GiB of cache <i>on top of</i> its 14 GB of weights; a hundred simultaneous users need 200 GiB. <b>Grouped-query attention</b> (GQA) attacks this: many query heads share a few key-value heads, so the newer model keeps a quarter of the cache (128 KiB instead of 512 KiB per token) with little quality loss. The cache, not arithmetic, is often what limits how many people one GPU can serve.</p>`},
    {h:'Two phases with different bottlenecks', html:R`
      <p>A request has two very different parts. <b>Prefill</b> reads your whole prompt in one go, all tokens in parallel, keeping the arithmetic units busy; it is what you wait for before the first word (time to first token) and grows with prompt length. <b>Decode</b> then writes the reply one token at a time, and each token needs a full trip through the model: fetching all the weights from GPU memory to do a small amount of arithmetic with them. The last line above is the ceiling: 14 GB of weights at an illustrative 1 TB/s of memory bandwidth is 14 ms, about 71 tokens per second, however fast the arithmetic is. Serving many users at once shares each weight fetch between them, which is why busy GPUs are efficient and idle ones are not.</p>
      <div class="ask"><b>Pause</b> Users complain that long documents make the first word slow, but once it starts, text streams quickly. Which phase is the problem? <i>Answer: prefill.</i> Its cost scales with the prompt; decode speed depends mostly on model size and how many users share the GPU.</div>`},
    {h:'Why not an infinite context window?', html:R`
      <p>The <b>context window</b> is how many tokens the model can attend to in one request, prompt plus reply. It has grown from 1,024 (GPT-2) to 128,000 and beyond, and three things hold it back. The model must have been trained on positions that long (section 2). Attention compares everything with everything, so work grows with the square (section 3). And the KV cache grows with every token. Compare the cost of the weights (linear in length) with the cost of attention (quadratic): for a 7B-class model they are equal near 26,000 tokens, and beyond that attention dominates; at 131,072 tokens it is about five times the weights' cost. The lab draws these curves.</p>
      <p>There is also the matter of memory if you build the whole score table: one head in one layer at 131,072 tokens would need 32 GiB for the table alone.</p>
      ~~~python
price = 2.50 / 1e6                    # dollars per input token (illustrative)
doc, msgs = 100_000, 20
full = doc * price
print("one call: $%.2f   20 calls: $%.2f" % (full, msgs * full))
cached = full + (msgs - 1) * full * 0.10       # if repeated prefix reads cost 10% (illustrative discount)
print("with prefix caching at 10%% for repeats: $%.2f" % cached)
for n in [4096, 32768, 131072]:
    print(f"{n:>7,} tokens: one attention score table = {n*n*2/2**30:6.3f} GiB (fp16, one head, one layer)")
~~~
      ~~~out
one call: $0.25   20 calls: $5.00
with prefix caching at 10% for repeats: $0.73
  4,096 tokens: one attention score table =  0.031 GiB (fp16, one head, one layer)
 32,768 tokens: one attention score table =  2.000 GiB (fp16, one head, one layer)
131,072 tokens: one attention score table = 32.000 GiB (fp16, one head, one layer)
~~~`},
    {lab:'quad'},
    {h:'FlashAttention: same answer, never build the table', html:R`
      <p>A GPU has a large, slowish memory (HBM) and a tiny, very fast scratchpad on the chip (SRAM). The obvious way to do attention builds the full $n\times n$ table of scores in the big memory, reads it back for the softmax, writes it again, reads it again. The arithmetic is cheap; the <b>shuttling</b> is the bottleneck.</p>
      <div class="analogy"><b>Picture it</b>A cook with a small counter and a big warehouse. The naive recipe lays out every intermediate dish in the warehouse and runs back and forth. FlashAttention works in small batches on the counter: bring a block of queries and a block of keys, finish that block's contribution, and write only the final result. <i>Where it breaks:</i> the real difficulty is the softmax, which needs a total over all keys; the trick is to keep a running total and rescale it as larger scores appear, an "online softmax".</div>
      <p>The result is <b>exactly</b> the same numbers as ordinary attention, with memory that grows in a straight line and far less traffic to the slow memory. It does not remove the quadratic <i>arithmetic</i>; it removes the quadratic <i>memory and shuttling</i>, which is what made 100k-token windows practical.</p>`},
    {h:'Does the model really use a long window?', html:R`
      <p>Accepting 128,000 tokens is not the same as using them well. In the "lost in the middle" study (Liu et al., 2023), accuracy on multi-document questions was highest when the relevant passage was at the very beginning or end of the prompt and dropped when it sat in the middle. "Needle in a haystack" tests (hide one fact, ask for it) are a common check and modern models do well on them, but they test easy retrieval, not reasoning over everything at once. Other ways models cope with length: scaling the position turns (section 2), shrinking the cache (GQA, or compressing keys and values as DeepSeek's latent attention does), storing the cache in fixed-size pages like virtual memory so nothing is wasted (the vLLM system), letting each token look only at a recent window (Mistral 7B), or replacing the all-pairs table by a fixed-size running summary (state-space models such as Mamba, often mixed with a few attention layers).</p>
      <div class="sdeline"><b>As the engineer</b> Four numbers to watch, separately: <b>time to first token</b> (prefill, grows with prompt), <b>tokens per second</b> (decode, falls as many users share a GPU and as the cache grows), <b>cost per call</b> (every input token every time, output tokens at a higher rate), and <b>concurrency</b> (limited by cache memory). Then the moves. <i>Send less</i>: retrieve the relevant chunks instead of pasting the library. <i>Put stable material first</i> (system prompt, instructions, the document) and the changing part last, so the provider's <b>prompt caching</b>, which reuses the stored keys and values of an unchanged beginning at a discount, can kick in: in the example, repeated reads at 10% (an illustrative rate; check your provider) bring 20 messages over a 100,000-token document from 5.00 to 0.73 USD. <i>Cap output length</i>, since decode is the slow, expensive part. <i>Put key evidence at the start or end</i>. And measure quality on your real prompt lengths; a bigger window is a capability and a bill.</div>`},
   ],
   terms:[
    ['KV cache','The saved keys and values of every earlier token, so each new token only computes its own.'],
    ['Prefill','Reading the whole prompt at once, in parallel; sets the time to first token.'],
    ['Decode','Writing the reply one token at a time; limited by how fast weights can be fetched from memory.'],
    ['Context window','The most tokens (prompt plus reply) the model can attend to in one request.'],
    ['FlashAttention','Exact attention computed block by block so the big score table is never stored.'],
    ['Prompt caching','Reusing the stored keys and values of an unchanged prompt beginning, at a discount.']],
   takeaways:[
    'A KV cache turns quadratic regeneration work into linear work, paid for with memory that grows with layers, kv-heads and tokens.',
    'Prefill (parallel, sets time to first token) and decode (sequential, memory-bandwidth-bound) have different bottlenecks.',
    'Context length is limited by trained positions, quadratic attention and cache memory; FlashAttention fixes the memory, not the arithmetic.',
    'A long window is not a guarantee of good use; send less, put stable text first so it can be cached, and test at your real lengths.'],
   links:[['Kipp — Transformer inference arithmetic','https://kipp.ly/p/transformer-inference-arithmetic'],['Hugging Face — KV caching explained','https://huggingface.co/blog/kv-cache'],['Anthropic — Prompt caching (docs)','https://platform.claude.com/docs/en/build-with-claude/prompt-caching']],
   check:[
    ['Streaming speed is fine at 2,000 tokens of context but users who paste 80,000-token documents wait 8 seconds before anything appears. Which phase is slow and what do you try?', R`<p>Prefill: all 80,000 prompt tokens must be processed before the first output token, and attention over them is quadratic. Try: retrieve only the relevant chunks, keep the document at the start of the prompt and the question last so a repeated document can be served from the prompt cache, summarise or pre-process long documents once, and show a progress indicator. Decode speed is not the problem.</p>`],
    ['A GPU has 80 GB. An 8B model in 16-bit takes about 16 GB, and its cache costs 128 KiB per token. Roughly how many 8,000-token conversations can run at once?', R`<p>One 8,000-token conversation needs $128\text{ KiB}\times8192=1$ GiB of cache. With about 64 GB left after the weights, around 60 conversations at best (a bit fewer in practice, because of overheads). Cache memory, not arithmetic, is the limit, so halving the cache (grouped-query attention, 8-bit cache) nearly doubles capacity.</p>`],
    ['You double the context length of a request. What happens to the attention work in prefill, and to the size of the KV cache?', R`<p>Attention work in prefill grows with the square: about 4 times. The cache grows linearly: 2 times. That is why the cost per token of a request rises as prompts get longer, and why memory and time problems appear at different lengths.</p>`]]},

  /* ------------------------------------------------------------------ 8 */
  {id:'landscape', title:'Open models, what a model knows, and a peek inside',
   hook:'Which models can you actually run yourself? Why does a model state some facts perfectly and invent others in the very same confident voice? And what do researchers see when they open the box?',
   blocks:[
    {h:'Which model can you get, and which can you run?', html:R`
      <p>"Open" covers a spectrum. <b>Closed</b> models live behind an API. <b>Open-weights</b> models let you download and run the trained numbers, but usually not the training data or code, and the license may restrict use (company size, field, branding). <b>Fully open</b> releases weights, data and code so a whole run can be inspected (OLMo from the Allen Institute for AI is the flagship). The families you will meet: <b>Llama</b> (Meta; Llama 3 has a 128K vocabulary, dense models up to 405B, up to 128K context, about 15T training tokens, under Meta's own license), <b>Mistral and Mixtral</b> (Mistral 7B used grouped-query and sliding-window attention; Mixtral is an 8-expert MoE, 47B total, 13B active), <b>DeepSeek</b> (V3: 671B total, 37B active per token, compressed KV cache, 14.8T tokens), and <b>Qwen, Gemma and Phi</b> (Alibaba, Google, Microsoft; strong at small sizes).</p>
      <p>Choosing is a checklist, not a leaderboard: the <b>license</b>; the <b>memory</b> it needs; <b>context length and languages</b> (section 1); and above all <b>quality on a small test set from your own inputs</b>, because public scores can be inflated by leaked test questions. Hugging Face for downloads, llama.cpp and Ollama on a laptop, vLLM for serving. Whether a model <i>fits</i> is arithmetic: parameters × bytes per weight, and <b>quantisation</b> stores each weight in fewer bits (16 → 8 → 4) at a small quality cost; add the KV cache from section 7.</p>
      ~~~python
for name, params_b in [("Llama-3 8B", 8.03), ("Llama-2 70B", 68.98)]:
    print(f"{name:12}", "  ".join(f"{bits:>2}-bit {params_b*bits/8:6.1f} GB" for bits in (16, 8, 4)))
print("8B at 4-bit + 32k-token cache: %.1f + %.1f GB" % (8.03*0.5, 131072*32768/1e9))
~~~
      ~~~out
Llama-3 8B   16-bit   16.1 GB   8-bit    8.0 GB   4-bit    4.0 GB
Llama-2 70B  16-bit  138.0 GB   8-bit   69.0 GB   4-bit   34.5 GB
8B at 4-bit + 32k-token cache: 4.0 + 4.3 GB
~~~
      <p>An 8B model at 4 bits plus a 32,000-token conversation is about 8 GB, fine on a modern laptop; a 70B model needs a workstation at 4 bits and a multi-GPU server at 16.</p>`},
    {h:'What the model knows versus what it looks up', html:R`
      <p>Here is the question that decides how you design LLM applications. A language model has <b>no database of facts</b>. What it "knows" is whatever regularity the weights soaked up while guessing trillions of tokens: <b>parametric memory</b>, compressed, frozen at the cutoff, with no sources attached. Your prompt is a completely different channel, the <b>context</b>: text the model can read directly, as fresh as you make it and showable to a user.</p>
      <table><tr><th></th><th>in the weights</th><th>in the context</th></tr>
      <tr><td>how it got there</td><td>compressed from training text</td><td>pasted, retrieved, or returned by a tool</td></tr>
      <tr><td>freshness</td><td>frozen at the cutoff</td><td>as fresh as you make it</td></tr>
      <tr><td>reliability</td><td>solid for things seen thousands of times, blurry for rare ones</td><td>high when the answer is present and clear</td></tr>
      <tr><td>can you audit it?</td><td>no source to cite</td><td>yes, show the passage</td></tr></table>
      <div class="ask"><b>Pause</b> Why would a model invent a plausible-looking reference to a paper that does not exist? <i>Think about the game it was trained on:</i> reward for a likely continuation, never for "I don't know".</div>
      <p>For a very common fact the model's probabilities are sharp (Paris, 86% in section 6). For an obscure one they are spread across several plausible candidates, but decoding still draws one and says it smoothly. The fluency is identical in both cases. Measure how spread out the probabilities are with entropy (bits of uncertainty):</p>
      ~~~python
import math
H = lambda p: -sum(x * math.log2(x) for x in p)
print("sure about a fact: %.2f bits   unsure: %.2f bits" % (H([.90, .05, .03, .02]), H([.30, .25, .20, .15, .10])))
~~~
      ~~~out
sure about a fact: 0.62 bits   unsure: 2.23 bits
~~~
      <div class="analogy"><b>Picture it</b>A very well-read friend answering from memory, versus an open-book exam. The friend is great at skills and general knowledge and sometimes confidently misremembers a date. <i>Where it breaks:</i> a human usually feels unsure when they are; the model's wording sounds equally confident either way. The doubt is only visible in the probabilities (logprobs) or by sampling several answers and seeing them disagree.</div>
      <div class="sdeline"><b>As the engineer</b> The design rule that follows: <b>use the weights for skills, the context for facts.</b> Skills are reading, writing, reasoning patterns, code idioms. Facts (prices, policies, last week's events, anything about <i>your</i> documents) go into the prompt by <b>retrieval</b> (fetch the relevant passages and paste them), by <b>tools</b> (search, database, calculator, code execution) or by being supplied by the user, and you ask for <b>citations or quotes</b> so answers are checkable. Allow "not in the provided text" as a legal answer. These are the next topics' whole subject.</div>`},
    {h:'Looking inside: neurons, directions and features', html:R`
      <p>Can we read what the notebook holds? <b>Mechanistic interpretability</b> tries. The first hope was one neuron per concept; mostly that fails: a single number in a page fires for several unrelated things. The leading explanation is <b>superposition</b>: the model needs more concepts than it has coordinates, so it stores each concept as a <i>direction</i>, and exploits the strange fact that in many dimensions you can fit a huge number of directions that are almost at right angles to each other.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
for d in [16, 64, 1024]:
    F = rng.normal(size=(2000, d)); F /= np.linalg.norm(F, axis=1, keepdims=True)
    C = np.abs(F @ F.T); np.fill_diagonal(C, 0)
    print(f"{d:5} dimensions: 2000 random directions, typical overlap {C.sum()/(2000*1999):.3f}, worst pair {C.max():.2f}")
~~~
      ~~~out
   16 dimensions: 2000 random directions, typical overlap 0.203, worst pair 0.90
   64 dimensions: 2000 random directions, typical overlap 0.100, worst pair 0.60
 1024 dimensions: 2000 random directions, typical overlap 0.025, worst pair 0.15
~~~
      <p>In 1,024 dimensions two random directions overlap by only 0.025, so thousands of concepts can share the space with little interference, as long as only a few are active at once. To pull the concepts apart again, researchers train a <b>sparse autoencoder</b>: a wide dictionary of directions, only a few of which may light up per input, trained to rebuild a layer's activity. Anthropic ran this on a middle layer of Claude 3 Sonnet with up to 34 million features and found ones for specific places, code bugs and abstract notions like deception, and showed that turning one up (a Golden Gate Bridge feature) steers the model's behaviour.</p>
      <p>A <b>circuit</b> is a small group of heads and MLP units that implements a recognisable algorithm. The best understood is the <b>induction head</b>: given "… A B … A", predict B. One head marks "what came before me", another finds an earlier place whose predecessor matches the current token and copies what followed. This is a mechanism behind <b>in-context learning</b>, the ability to pick up a pattern from your prompt without any change to the weights.</p>
      ~~~python
def induction(tokens):                 # find the last time the current word appeared, copy what came next
    for i in range(len(tokens) - 2, -1, -1):
        if tokens[i] == tokens[-1]: return tokens[i + 1]
print(induction("the Quibble Zonk saw the cat and then the Quibble".split()))
~~~
      ~~~out
Zonk
~~~
      <p>The made-up word "Quibble" was never in the training data, yet the model can continue it correctly, because the pattern lives in the prompt. And the honest limit: this field is young. Dictionaries do not reconstruct activity perfectly, most features have not been individually checked, and results on one model do not automatically carry over to another. We can explain some behaviours in detail; we cannot yet read off why a large model gave a particular answer.</p>`},
    {h:'Putting it together: what to take into the build', html:R`
      <p>Every odd behaviour on this page traces back to one of the stations on the map. This is your debugging table: when you see the symptom, suspect the mechanism, then reach for the lever.</p>
      <table><tr><th>when you see…</th><th>think…</th><th>reach for…</th></tr>
      <tr><td>a bill far above the estimate</td><td>tokens: language, JSON, resent history, long system prompt</td><td>count with the real tokenizer; trim; cache prefixes</td></tr>
      <tr><td>a long wait before the first word</td><td>prefill grows with the prompt</td><td>send less; stable text first; retrieval</td></tr>
      <tr><td>slow streaming</td><td>decode is memory-bound; big model, busy GPU</td><td>smaller or MoE model; batching; quantisation; speculative decoding</td></tr>
      <tr><td>failure at spelling, counting, digits</td><td>the model sees tokens, not letters</td><td>do it in code or a tool</td></tr>
      <tr><td>a confident wrong fact</td><td>probable, not true; frozen cutoff</td><td>retrieval, tools, citations, "I don't know" allowed</td></tr>
      <tr><td>an instruction lost in a long prompt</td><td>attention shares dilute; the middle is weak</td><td>move to the end, repeat, cut the context</td></tr>
      <tr><td>different output each run</td><td>sampling from probabilities</td><td>lower temperature and top-p; constrained output; tolerant tests</td></tr>
      <tr><td>quality drops past some length</td><td>trained positions, lost in the middle</td><td>test at your lengths; choose a model trained for them</td></tr>
      <tr><td>the model will not fit your GPU</td><td>weights × bytes + KV cache; MoE needs all experts</td><td>quantise; GQA models; smaller cache; fewer users per GPU</td></tr></table>
      <p>And the project below is how to make all this stick: you will build the machine, add the cache, and watch the stopwatch confirm what section 7 predicted.</p>`},
   ],
   terms:[
    ['Open weights','Trained numbers you can download and run, often without the training data and with a usage license.'],
    ['Quantisation','Storing each weight in fewer bits (8 or 4 instead of 16) to shrink memory.'],
    ['Parametric memory','What the model absorbed into its weights during training: blurry, frozen, no sources.'],
    ['Hallucination','A fluent, confident answer that is probable given the text but not grounded in fact.'],
    ['Superposition','Storing more concepts than there are coordinates, as almost-perpendicular directions.'],
    ['Induction head','A circuit that finds an earlier copy of the current word and copies what came after it.']],
   takeaways:[
    '"Open" is a spectrum; choose by license, memory fit, context and languages, and your own test set.',
    'Weights hold skills and blurry knowledge; put facts in the context through retrieval, tools and citations.',
    'Hallucination is plausibility without grounding; the model\'s uncertainty is visible only in its probabilities, not its tone.',
    'Interpretability can find directions and circuits, but it cannot yet explain individual answers; treat the model as a black box with evals.'],
   links:[['Anthropic — Mapping the Mind of a Large Language Model','https://www.anthropic.com/research/mapping-mind-language-model'],['Anthropic — Toy Models of Superposition','https://transformer-circuits.pub/2022/toy_model/index.html'],['Maarten Grootendorst — A visual guide to quantization','https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization']],
   check:[
    ['You must self-host a 70B model on two 48 GB GPUs (96 GB total). Does it fit at 16-bit, 8-bit, 4-bit? What is left for the KV cache?', R`<p>16-bit needs about 138 GB, no. 8-bit needs about 69 GB, which fits and leaves roughly 27 GB for the cache and working space (for a 70B-class model with grouped-query attention, at 320 KiB per token, that is about 80,000 cached tokens in total across all users). 4-bit needs about 34.5 GB and leaves far more room, so you could serve more users or longer contexts at some quality cost, which you would measure on your own test set.</p>`],
    ['A user asks about a paper published last month and the model produces convincing details. Why, and what do you build?', R`<p>The paper is after the knowledge cutoff, and the model was trained to continue text plausibly, never to refuse, so it fills the gap fluently. Build retrieval or a search tool so the real text is in the context, instruct the model to answer only from supplied material and quote it, and make "not found in the sources" an acceptable answer. Add an eval of questions you know it cannot answer.</p>`],
    ['A research demo shows a "Golden Gate Bridge" feature that can be amplified to steer a model. Does this mean we can now guarantee a model is safe by editing features?', R`<p>No. It shows that some meaningful directions exist and can be manipulated. But the dictionaries do not rebuild the model's activity perfectly, most features have not been individually examined, a behaviour may involve many features and circuits, and results on one model need not transfer. Interpretability is a promising window, not a guarantee; you still need evaluations and monitoring around the system.</p>`]]}
  ],
  next:R`<p>The best way to own all of this is to build a small GPT yourself, make it generate, then add the cache and time it.</p>
    <ol><li><b>Follow a "build GPT from scratch" walkthrough</b> (Karpathy's nanoGPT is the classic) and train a tiny model on a small text file such as the Shakespeare corpus, on PyTorch with a free Colab GPU. Label each part of the code with a section of this page: tokenizer, embeddings, causal attention, the block, the output head.</li>
    <li><b>Make it talk.</b> Write the generation loop and sample from your trained model. Try different temperatures and top-p values, and watch the text go from dull to wild.</li>
    <li><b>Add a KV cache</b> so each new token only computes its own query, key and value and reads the rest from memory.</li>
    <li><b>Time it both ways.</b> Generate 25, 50, 100, 200, 400 tokens with and without the cache and plot the curves: one should bend upward, the other stay close to a straight line. Compute your cache's size in bytes with the formula from section 7 and check it against what you actually stored.</li></ol>
    <p><b>You are done when</b> the model generates text and you have a measured speed-up from the cache. For extra credit, add one change: swap in rotary positions, give keys and values fewer heads, or let a small model draft tokens for a bigger one.</p>`
};
