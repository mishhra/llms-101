import D from './05-post-training.js';
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ---------------- helpers for the two new labs ---------------- */
const tc=(x,s,a,b,color,f)=>{x.textAlign='center';txt(x,s,a,b,color,f);x.textAlign='left'};
const tr=(x,s,a,b,color,f)=>{x.textAlign='right';txt(x,s,a,b,color,f);x.textAlign='left'};
const box=(x,a,b,w,h,r)=>{x.beginPath();if(x.roundRect)x.roundRect(a,b,w,h,r);else x.rect(a,b,w,h)};
const esc=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

const labs={
...D.labs,

/* ---- the same question after each training stage ---- */
stages:{html:`<div class="lab"><h3>Lab · The same question after each stage of training</h3><p class="hint">Pick a stage. The question never changes; only the training does. The replies are hand-written illustrations of the typical <i>shape</i> of each stage's behaviour, not the output of any particular model.</p><canvas></canvas>
<div class="ctl"><button class="ghost" data-i="0">Base model</button><button class="ghost" data-i="1">+ SFT</button><button class="ghost" data-i="2">+ preference tuning</button><button class="ghost" data-i="3">+ RL with a checker</button></div><div class="out"></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,124);let k=0;
 const S=[
  {n:'1 · Base model',sig:['signal: the next token','of raw web text'],reply:'What is 12 × 7 + 6?\nWhat is 15 × 8 − 4?\nWhat is 9 × 9 + 1?\n(Answers at the back of the book.)',note:'Nothing teaches it to help. It does what web text does after a question: carries on with more of the same.'},
  {n:'2 · SFT',sig:['signal: copy these','(prompt, reply) pairs'],reply:'12 × 7 + 6 = 90.',note:'It now answers, directly, in the shape of the examples it copied. Short and plain; no checking of its own work.'},
  {n:'3 · Preference tuning',sig:['signal: which of two','replies people preferred'],reply:'Great question! 12 × 7 is 84, and adding 6 gives 90. Happy to walk through another example if that would help!',note:'Tone, polish and helpfulness improve. It also drifts friendlier and wordier, because those traits win comparisons.'},
  {n:'4 · RL with a checker',sig:['signal: a program says','right or wrong'],reply:'<think>12 × 7 = 84. Then 84 + 6 = 90. Check: 90 − 6 = 84, and 84 ÷ 7 = 12. ✓</think>\n90',note:'It learned to work step by step and double-check, because that raised its pass rate. The price: more tokens, so more cost and delay.'}];
 const bub=(who,body,tint)=>`<div style="background:${tint};border-radius:12px;padding:10px 14px"><div style="font-size:11px;letter-spacing:.07em;text-transform:uppercase;color:var(--mut);margin-bottom:3px">${who}</div><div style="white-space:pre-wrap;font-size:15px">${body}</div></div>`;
 function draw(){const c=col(),s=S[k];x.clearRect(0,0,x.W,x.H);
  const w=156,g=30,ox=(x.W-(4*w+3*g))/2;
  S.forEach((t,i)=>{const px=ox+i*(w+g),on=i===k;
   box(x,px,10,w,38,10);x.fillStyle=on?c.acc:alpha(c.acc,i<k?.25:.08);x.fill();
   if(!on){x.strokeStyle=c.grid;x.lineWidth=1;x.stroke()}
   tc(x,t.n,px+w/2,34,on?'#fff':c.txt,'600 13px system-ui');
   t.sig.forEach((u,j)=>tc(x,u,px+w/2,70+j*17,on?c.txt:c.mut,(on?'600 ':'')+'12px system-ui'));
   if(i<3)arrow(x,px+w+4,29,px+w+g-4,29,c.mut,2)});
  root.querySelectorAll('.ctl button').forEach((b,i)=>b.classList.toggle('ghost',i!==k));
  root.querySelector('.out').innerHTML=`<div style="display:grid;gap:10px;margin-top:14px">${bub('you','What is 12 × 7 + 6?','var(--surface2)')}${bub('model',esc(s.reply),'color-mix(in srgb,var(--acc) 12%,transparent)')}<div class="hint" style="margin:0">${s.note}</div></div>`;
  read(root,`<span>reply length: ${s.reply.trim().split(/\s+/).length} words</span><span>stages applied: ${k+1} of 4</span>`)}
 root.querySelectorAll('.ctl button').forEach(b=>b.onclick=()=>{k=+b.dataset.i;draw()});
 reg(draw);draw()}},

/* ---- which models must be alive at once ---- */
cast:{html:`<div class="lab"><h3>Lab · Who has to be in the room? Models in memory during preference training</h3><p class="hint">Each bar stacks the big models that must be loaded <i>at the same time</i>. The <b class="c-acc">policy</b> is the model being trained (its gradients and optimiser state are counted). The <b>reference</b> is a frozen copy of the starting model. The <b class="c-org">judge</b> is a frozen reward model. The <b class="c-pur">value</b> model is a helper that PPO trains to guess "what score should I expect here?". Dashed lines mark a 24 GiB gaming card and an 80 GiB data-centre card. Only weights, gradients and optimiser state are counted, with every model assumed the same size; real runs need more for generated text and activations.</p><canvas></canvas>
<div class="ctl">${slider('sz','model size (billions of parameters)',1,70,1,7)}<label><input type="checkbox" id="lo"> train the policy with a LoRA adapter</label></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,300),GIB=2**30;
 const ROWS=[
  ['PPO-style RLHF','samples text while it trains',['p','r','j','v']],
  ['DPO','reads stored pairs only',['p','r']],
  ['GRPO + checker','samples groups; checker is code',['p','r']],
  ['GRPO + learned judge','samples groups; judge model',['p','r','j']]];
 const FULL={p:16,r:2,j:2,v:16},LORA={p:2.1,r:0,j:2,v:2.1},NAME={p:'policy',r:'reference',j:'judge',v:'value'};
 const fm=g=>g<10?g.toFixed(1):String(Math.round(g));
 function draw(){const c=col(),n=val(root,'sz')*1e9,lo=root.querySelector('#lo').checked,B=lo?LORA:FULL;
  const FILL={p:c.acc,r:alpha(c.mut,.4),j:c.org,v:c.pur};
  const tot=ROWS.map(r=>r[2].reduce((s,k)=>s+B[k]*n/GIB,0)),mx=Math.max(...tot)*1.18,X0=214,W=470,X=g=>X0+W*g/mx;
  x.clearRect(0,0,x.W,x.H);
  [24,80].forEach((g,i)=>{if(g<mx){line(x,X(g),34,X(g),x.H-30,c.axis,1,[4,4]);if(i===0)tr(x,g+' GiB',X(g)-3,26,c.mut,'11px system-ui');else txt(x,g+' GiB',X(g)+3,26,c.mut,'11px system-ui')}});
  [['policy (trained)',FILL.p],['reference (frozen)',FILL.r],['judge (frozen)',FILL.j],['value (trained)',FILL.v]].forEach(([n,f],i)=>{const lx=X0+i*128;x.fillStyle=f;x.fillRect(lx,x.H-18,11,11);txt(x,n,lx+16,x.H-8,c.mut,'11px system-ui')});
  ROWS.forEach((r,i)=>{const y=46+i*62;
   txt(x,r[0],10,y+14,c.txt,'600 13px system-ui');txt(x,r[1],10,y+31,c.mut,'11px system-ui');
   let g0=0;r[2].forEach(k=>{const g=B[k]*n/GIB;if(g<=0)return;const a=X(g0),w=X(g0+g)-a;
    x.fillStyle=FILL[k];x.fillRect(a,y,Math.max(w-1,1),32);
    if(w>58)tc(x,NAME[k],a+w/2,y+20,k==='r'?c.txt:'#fff','600 12px system-ui');g0+=g});
   txt(x,fm(tot[i])+' GiB',X(tot[i])+8,y+21,c.txt,'12px ui-monospace,Menlo,monospace')});
  read(root,`<span>${val(root,'sz')}B parameters, ${lo?'LoRA':'full fine-tuning'}</span><span class="c-acc">DPO needs ${fm(tot[1])} GiB</span><span class="c-pur">PPO needs ${fm(tot[0])} GiB (${(tot[0]/tot[1]).toFixed(1)}×)</span>${lo?'<span>reference = the same weights with the adapter switched off</span>':''}`)}
 bind(root,draw);root.querySelector('#lo').onchange=draw;reg(draw);draw()}}
};

export default {
  id:'post-training',
  startAt:0,
  title:'Post-training and fine-tuning',
  summary:'How a raw text-continuer becomes an assistant, told as a series of repairs: copy good examples, learn from "which one is better?", practise against an answer key, train a small add-on instead of the whole model, squeeze the model until it fits, let a big model teach a small one, and know when to leave the weights alone and prompt or retrieve instead.',
  checkTitle:'Can you reason about it? Think first, then open the answer',
  termsTitle:'In plain words',
  labs,
  sections:[
  /* ------------------------------------------------------------------ 0 */
  {id:'map', title:'The map: a brilliant reader who has never had a job',
   hook:'Type a question into a freshly pretrained model and it does not answer: it writes more questions. Work out why, and the whole menu of post-training tricks turns into a list of repairs.',
   blocks:[
    {h:'The model that answers a question with more questions', html:R`
      <p>A small puzzle. You have just finished pretraining a language model: you showed it trillions of tokens of web pages, books and code and made it play one game, <i>guess the next token</i>. The result is a <b>base model</b>, a huge pile of adjustable numbers (its <b>weights</b>, also called <b>parameters</b>) that has soaked up grammar, facts, code and patterns of reasoning. Now you type this and press go:</p>
      ~~~pseudo
What is the capital of France?
~~~
      <div class="ask"><b>Pause</b> Think about the web. When a page contains a question, what usually comes right after it? <i>Answer: very often another question</i>, as in a quiz list, a worksheet, a forum thread. The model is doing its job perfectly: it continues text the way the internet would. Nothing in pretraining ever rewarded <i>answering</i>.</div>
      <p>So a base model typically carries on with "What is the capital of Germany? What is the capital of Italy?…" (the typical shape, not a transcript of any model). Getting from there to "Paris." and then <i>stopping</i> is the job of <b>post-training</b>: every stage after pretraining that shapes <i>behaviour</i> rather than building raw ability. A model that went through it is an <b>instruct</b> or <b>chat</b> model. Every chat or reasoning model you call through an API is one.</p>
      <div class="analogy"><b>Picture it</b>A brilliant graduate who has read an entire library and never held a job. Ask a question and they might recite the next paragraph of a textbook. Post-training is on-the-job training: watch and copy good work, hear which of two attempts was better, practise against an answer key. <i>Where it breaks:</i> a real graduate also learns new facts on the job. For a model, post-training adds surprisingly few (see below), and you cannot simply tell it to behave; it is reshaped by changing numbers.</div>`},
    {lab:'stages'},
    {h:'One assembly line, seven repairs', html:R`
      <p>Every stage answers the same question, <i>how does the model find out whether it did well?</i>, with a different <b>learning signal</b>. That is the best way to keep them apart:</p>
      <div class="flow">
        <div class="st"><b>1 · Pretraining</b><small>the true next token of raw text</small></div><i>→</i>
        <div class="st"><b>2 · SFT</b><small>copy ideal (prompt, reply) examples</small></div><i>→</i>
        <div class="st"><b>3 · Preference tuning</b><small>this reply beat that one (RLHF, DPO)</small></div><i>→</i>
        <div class="st"><b>4 · RL with verifiable rewards</b><small>a program says right or wrong</small></div>
      </div>
      <p>Three more tools sit beside that line. <b>LoRA and QLoRA</b> make stages 2 to 4 cheap by training a small add-on instead of every weight. <b>Quantization</b> stores the finished model with fewer bits per number so it fits and runs faster. <b>Distillation</b> lets a small model learn from a big one, and is also a way to manufacture training data. The last piece is not a training method at all but a <b>decision</b>: when to leave the weights alone and use prompting or retrieval instead. Sections 1 to 6 are the tools; section 7 is the judgement.</p>`},
    {kind:'example', h:'How little data does it take?', html:R`
      <p>The surprise of post-training is how <i>small</i> it is next to pretraining. Say a pretraining run reads 15 trillion tokens and a good SFT set has 20,000 examples of about 400 tokens each:</p>
      ~~~python
pretrain = 15e12                 # tokens read during pretraining (illustrative)
sft = 20_000 * 400               # 20,000 examples x about 400 tokens each
print(f"{sft:,} SFT tokens; pretraining read {pretrain / sft:,.0f}x more")
~~~
      ~~~out
8,000,000 SFT tokens; pretraining read 1,875,000x more
~~~
      <p>The InstructGPT paper reports similarly modest sizes: roughly 13,000 prompts for the SFT step, 33,000 for the judge and 31,000 for the final RL step. Yet those few thousand examples change the model completely. That only makes sense if they are <i>not</i> teaching it most of what it knows. They are teaching it <i>which</i> of the things it already knows to reach for, and in what shape. Three pieces of evidence point the same way:</p>
      <ul>
        <li>In the InstructGPT study, human raters preferred the answers of a 1.3-billion-parameter tuned model to those of the raw 175-billion-parameter GPT-3, despite its being about 100 times smaller. The big model knew more; the small one was far more <i>usable</i>.</li>
        <li>The LIMA study tuned a 65-billion-parameter base model on only 1,000 carefully chosen examples and got strong results. Its authors conclude that almost all knowledge comes from pretraining and that tuning mostly teaches the <i>format</i> of a good answer.</li>
        <li>A controlled study (Gekhman et al., 2024) found that fine-tuning examples containing facts the model did not already know were learned <i>more slowly</i> than ones it did know, and that once learned they raised its tendency to make things up.</li>
      </ul>`},
    {h:'Steering, not stocking', html:R`
      <p>Put those together and you get the sentence to carry through this whole topic: <b>post-training steers; it does not stock.</b> Pretraining stocked the shelves. Post-training decides which shelf the model walks to when you ask something, and how it hands you the item.</p>
      <div class="analogy"><b>Picture it</b>A driving instructor, not a university. A good instructor turns someone who "knows" how a car works into someone who drives smoothly, politely and safely. They do not teach geography. <i>Where it breaks:</i> a human can take notes on the way; a tuned model has no notebook unless you hand it documents in the prompt.</div>
      <div class="ask"><b>Pause</b> If post-training barely adds knowledge, what should you reach for when "the model does not know our return policy"? <i>Answer: retrieval</i>, putting the policy text into the prompt at question time. Section 7 builds the full decision guide; hold the thought.</div>
      <div class="sdeline"><b>As the engineer</b> Before touching any training tool, ask one question about every failure: <i>does the model not know it, or does it not behave the way I need?</i> A missing or changing fact points to retrieval. A wrong format, tone or habit that clear instructions do not fix points to post-training. "Too big, slow or expensive for the job" points to quantization or distillation. Also remember that a provider's "new version" of a chat model is usually new post-training on the same knowledge, so behaviour can shift overnight while facts stay put: pin the model version and keep a small test set that you re-run on every change.</div>`},
   ],
   terms:[
    ['Base model','The model straight out of pretraining: it continues text but has not been taught to help.'],
    ['Instruct / chat model','A base model after post-training: it answers, follows formats and holds a conversation.'],
    ['Post-training','Every training stage after pretraining that shapes behaviour: SFT, preference tuning, RL.'],
    ['Weights (parameters)','The adjustable numbers inside the model; training means changing them.'],
    ['Learning signal','How the model finds out whether it did well: a true next token, a copied answer, a ranking, a checker.']],
   takeaways:[
    'A base model continues text; an assistant is that same model after several post-training stages, each using a different learning signal.',
    'Post-training uses a tiny fraction of pretraining data because it steers knowledge the model already has instead of adding knowledge.',
    'Match the problem to the lever: wrong behaviour → post-training; missing or changing facts → retrieval; too big, slow or costly → quantization and distillation.'],
   links:[['Hugging Face: Illustrating RLHF','https://huggingface.co/blog/rlhf'],['Karpathy: Deep Dive into LLMs like ChatGPT (video)','https://www.youtube.com/watch?v=7xTGNNLPyMI'],['Karpathy: State of GPT (video)','https://www.youtube.com/watch?v=bZQun8Y4L2A']],
   check:[
    ['A teammate runs an open "base" checkpoint, asks it "Summarise this ticket in one line", and gets back three more ticket-summarising instructions. They say the model is broken. What do you tell them?', R`<p>It is not broken; it is the wrong kind of model for the job. A base model continues text the way text on the web continues, and after an instruction the web often contains more instructions. Use the instruct or chat variant of the same family, or post-train this one (SFT first) on examples where an instruction is followed by a direct answer.</p>`],
    ['A product manager wants to "fine-tune on our 3,000 support articles so the bot knows our policies". Using what you have just seen, how do you respond?', R`<p>Fine-tuning mostly teaches behaviour, not facts: new facts are learned slowly and unreliably, and can even raise the rate of confident invention. The articles also change, and a tuned model cannot cite or forget them. The dependable plan is retrieval: look up the right article at question time and put it in the prompt. Fine-tuning can still help with <i>how</i> the bot answers (tone, structure), which is a separate question.</p>`],
    ['Match each symptom to the stage that fixes it: (a) the model rambles instead of returning the required JSON; (b) answers are correct but users find the tone grating; (c) a maths assistant has plateaued and every answer can be checked by a program; (d) the model will not fit on your 24 GiB GPU.', R`<p>(a) <b>SFT</b>: show it many examples of exactly the format. (b) <b>Preference tuning</b> (RLHF or DPO): tone is a matter of which of two acceptable replies people like better. (c) <b>RL with verifiable rewards</b>: the checker supplies the signal with no human labelling. (d) <b>Quantization</b> (and possibly a smaller or distilled model).</p>`]]},

  /* ------------------------------------------------------------------ 1 */
  {id:'sft', title:'Show it how: supervised fine-tuning',
   hook:'You need the model to always answer in one strict JSON shape. You can beg in the prompt, or you can show it two thousand perfect examples until it simply does. The second idea is supervised fine-tuning.',
   blocks:[
    {h:'The simplest thing: keep training, with a different textbook', html:R`
      <p>Start with the obvious attempt: ask nicely. "Reply only with JSON matching this schema." It works 19 times in 20. The twentieth time you get a friendly sentence before the JSON and your parser crashes. You also pay to resend that long instruction on every single call. What you really want is for the right behaviour to be the model's <i>default</i>.</p>
      <p>So try the second-simplest thing: keep training the model exactly as before, same game (guess the next token), but swap the textbook. Instead of the internet, use a small hand-picked collection of <b>(prompt, ideal reply)</b> pairs. That is <b>supervised fine-tuning (SFT)</b>. "Supervised" only means every example comes with the answer you want. "Fine-tuning" means you start from the pretrained numbers instead of random ones, so you nudge them rather than rebuild them.</p>
      <p>How does the model learn it is wrong? Exactly as in pretraining. For each token of the ideal reply it checks how likely it thought that very token was. If it said 90%, the cost is small ($-\ln 0.9\approx0.11$). If it said 5%, the cost is large ($-\ln 0.05\approx3.0$). The average of those costs is the <b>loss</b>, and training nudges the weights so the right tokens become less surprising. After a few thousand examples the model knows what a good reply to <i>this kind of prompt</i> looks like.</p>
      <div class="analogy"><b>Picture it</b>A new hire shadows an expert for a week and copies how each ticket is handled. They do not learn the product from scratch; they learn what a good response looks like in this job. <i>Where it breaks:</i> the hire understands <i>why</i> the expert acted. The model copies patterns, so it can be no better than its demonstrations, and it copies their mistakes too.</div>
      <div class="callout"><b>In LLMs:</b> SFT is how a base model first learns to act like an assistant, and it is the workhorse for narrow jobs: a strict output shape, a persona, the right tool-call syntax. It changes <i>how</i> a model answers far more reliably than it changes <i>what</i> it knows.</div>`},
    {h:'A conversation is just one long stream: chat templates', html:R`
      <p>A wrinkle. The model reads one flat stream of tokens, but a chat has roles: system, user, assistant. How does it tell them apart? A <b>chat template</b> is a fixed recipe that flattens the conversation into one stream, inserting reserved <b>special tokens</b> that mean "the user speaks now", "the assistant speaks now" and "this message ends here". The toy template below uses <code>&lt;|user|&gt;</code>, <code>&lt;|assistant|&gt;</code> and <code>&lt;|end|&gt;</code>. Real model families spell them differently but the idea is identical, and libraries apply the right one for you.</p>
      <p>That last marker matters more than it looks. It is part of the reply the model is trained to write, so the model learns to emit "end" when it is finished. That is how it knows to <i>stop</i>.</p>
      <div class="ask"><b>Pause</b> You fine-tune with one template but serve with another (a different end marker). What do you expect to see? <i>Answer: odd behaviour with no error message</i>: roles ignored, a strange style, or a reply that never stops and invents the user's next turn. The model is looking at a layout it never trained on.</div>
      <p>Which brings up a second wrinkle. In a training example the prompt is <i>given</i>; only the reply is what we want the model to write. If we grade the model on predicting the prompt too, it spends effort learning to guess what users type, a job it will never be asked to do. So we <b>mask</b> the prompt: its tokens stay in the stream as context but carry no loss. A two-turn toy, with made-up probabilities for each real next token:</p>
      ~~~python
import math
chat = [("user", "What is 2 + 3 ?"), ("assistant", "It is 5 .")]
tokens, trained = [], []
for role, text in chat:
    for t in [f"<|{role}|>"] + text.split() + ["<|end|>"]:
        tokens.append(t)
        # only the reply is trained on; the prompt (and the assistant header) is context
        trained.append(role == "assistant" and t != "<|assistant|>")
print(" ".join(f"[{t}]" if m else t for t, m in zip(tokens, trained)))

# made-up probabilities the model gave to each real next token
p = [.001, .02, .10, .05, .08, .12, .03, .40, .90, .20, .15, .30, .60, .85]
loss = [-math.log(q) for q in p]
print(f"loss over every token : {sum(loss) / len(loss):.3f}")
print(f"loss over the reply   : {sum(l for l, m in zip(loss, trained) if m) / sum(trained):.3f}")
~~~
      ~~~out
<|user|> What is 2 + 3 ? <|end|> <|assistant|> [It] [is] [5] [.] [<|end|>]
loss over every token : 2.191
loss over the reply   : 1.077
~~~
      <p>Only 5 of 14 tokens count. Averaged over everything the loss looks twice as bad (2.191) just because the model cannot predict arbitrary user text, which is noise we do not want to train on. The honest number is the reply-only 1.077. Notice the cheap token at the end: the closing marker costs only $-\ln0.85\approx0.16$, because every reply ends there. Click chips in the lab to flip them and watch where the loss comes from.</p>`},
    {lab:'sftmask'},
    {h:'What goes in the textbook: quality beats quantity', html:R`
      <p>An <b>instruction dataset</b> is just a list of prompts with replies that show the behaviour you want. It can come from experts who write the ideal reply (best, slowest), from a model draft that an expert corrects (several times cheaper), from real production conversations that were accepted or fixed (they match your true inputs), or from a stronger model that writes them for you (section 6). What matters, roughly in this order: <b>correct</b> (a wrong example teaches a wrong habit), <b>consistent</b> (if half the examples answer in a table and half in prose, you get a coin flip at serving time), <b>diverse</b> (many different prompts, not many copies of one) and <b>covering</b> the awkward inputs you will really see.</p>
      <p>"Quality over quantity" is easy to say, so here is the cleanest way to see why. A toy classifier learns to separate two overlapping groups. In one run 30% of the labels are flipped at random (annotators slip). In another, annotators <i>consistently</i> mislabel one region. Test accuracy:</p>
      <table>
        <tr><th>examples</th><th>clean labels</th><th>30% random flips</th><th>consistent mislabelling</th></tr>
        <tr><td>50</td><td>0.912</td><td>0.827</td><td>0.815</td></tr>
        <tr><td>2,000</td><td>0.922</td><td>0.919</td><td>0.818</td></tr>
      </table>
      <p>Random slips average out: forty times more data lifts accuracy from 0.827 almost back to the clean ceiling. A consistent lie does not average out: forty times more data moves it from 0.815 to 0.818, because the extra examples only make the model more sure of the wrong boundary. <b>Quantity cures random noise; only quality cures a consistent bias.</b> That is why the LIMA study could get a strong assistant from 1,000 curated examples, and also why 1,000 <i>random</i> examples would not be the same thing.</p>
      <div class="ask"><b>Pause</b> Every one of your 500 training replies ends with "Thanks for contacting support!". What will the tuned model say at the end of every answer, including "Which city is Paris in?" <i>Answer: exactly that.</i> Consistency cuts both ways: the model learns every regularity in your data, intended or not. Read a random sample of your own training set before you train on it.</div>`},
    {h:'How it goes wrong, and where it runs out', html:R`
      <p>A typical SFT run is gentle: a small learning rate, one to three passes (<b>epochs</b>) over the data, and <b>packing</b> several short examples into one long sequence so no compute is wasted on padding. Three ways it goes wrong are worth recognising on sight:</p>
      <ul>
        <li><b>Overfitting.</b> Too many passes over a small set and the model memorises the examples instead of learning the pattern. Watch the loss on a held-out set (examples never trained on), not just the training loss.</li>
        <li><b>Forgetting.</b> Heavy training on a narrow task can erode abilities you did not train, such as other languages or general reasoning. Mix in some general data, use fewer epochs, or change fewer weights (LoRA, section 4).</li>
        <li><b>Bluffing.</b> If many examples contain facts the model does not truly know, it learns the <i>style</i> of confident answers without the knowledge behind them. Keep demonstrations within what the model can plausibly do, and include some "I don't know" examples.</li>
      </ul>
      <p>SFT also has a built-in ceiling. It teaches the model to <i>imitate</i>, so it cannot beat its demonstrators, and it only ever sees the correct next token after a perfect history, never what happens after one of its <i>own</i> slips. Two cures follow in the next sections: learning from <i>comparisons</i> (the model can find that one of its own answers beats the demonstration) and from <i>outcomes</i> (a checker says whether the answer worked).</p>
      <div class="sdeline"><b>As the engineer</b> Treat the dataset as the product: version it, split off a held-out set before you start, de-duplicate, strip personal data, and make sure nothing from your evaluation set leaks in (it inflates every score you measure later). Most of the cost is <i>creating good examples</i>, not GPU time. When you see a tuned model that never stops, echoes role tags or ignores the system prompt, suspect the chat template or end marker first. When you see a model that sounds sure but is wrong, ask whether the training set contained facts it could not have known. And before any training, try the cheaper options for output shape, such as clear instructions with examples or constrained decoding (topic 6): they cost nothing to revert.</div>`},
   ],
   terms:[
    ['SFT (supervised fine-tuning)','Keep training a pretrained model on (prompt, ideal reply) pairs, using the same next-token loss as pretraining.'],
    ['Chat template','The fixed recipe that flattens role-tagged messages into one token stream using special tokens.'],
    ['Loss mask','Marks which tokens count toward the loss; prompt tokens are normally masked out.'],
    ['Epoch','One full pass over the training set.'],
    ['Held-out set','Examples kept out of training, used to measure how well the model really generalises.'],
    ['Catastrophic forgetting','Losing general abilities after heavy training on a narrow task.']],
   takeaways:[
    'SFT is ordinary next-token training on (prompt, ideal reply) pairs, with the loss counted on the reply only.',
    'Use the exact chat template the model was trained with; a mismatch quietly breaks roles and stopping.',
    'More data cures random label noise but not a consistent bias: correctness, consistency and diversity come first.',
    'SFT changes format and behaviour reliably and adds facts poorly; it can only imitate, never beat, its examples.'],
   links:[['Hugging Face: chat templates','https://huggingface.co/docs/transformers/chat_templating'],['TRL: SFTTrainer documentation','https://huggingface.co/docs/trl/sft_trainer'],['LIMA: Less Is More for Alignment','https://arxiv.org/abs/2305.11206']],
   check:[
    ['A fine-tuned support model answers correctly, then keeps writing and invents a new "User:" turn. What do you check first, and why?', R`<p>The end-of-turn marker and chat template. The model learns to stop by emitting the end marker that closes the reply in its training examples. If training data lacked it, or serving uses a different template or stop setting, the model never sees the cue to stop and carries on in the pattern of a conversation. Render a training example and a serving prompt with the same tokenizer function and compare them token by token.</p>`],
    ['Vendor A offers 5,000 labelled examples with about 30% random labelling slips, cheap. Vendor B offers 800 careful examples, but their annotators consistently file every invoice-related ticket under "billing" when it belongs under "refunds". Which do you worry about more?', R`<p>Vendor B's bias. Random slips average out as data grows (in the toy, 0.827 → 0.919 from 50 to 2,000 examples), so a large noisy set can still teach the right boundary. A consistent mislabel is a consistent lie: more of it (0.815 → 0.818) just makes the model more confident in the wrong answer, and it will misroute invoice tickets in production. Spot-check B's labels, fix the rule, or relabel that slice; you may also clean A's worst slips cheaply.</p>`],
    ['A model gives the three reply tokens of an answer probabilities 0.5, 0.25 and 0.1. What is the mean loss on the reply, and why not also average over the prompt tokens?', R`<p>The costs are $-\ln0.5=0.693$, $-\ln0.25=1.386$ and $-\ln0.1=2.303$. Their mean is $4.382/3\approx1.461$. The prompt is something the user writes; the model is never asked to generate it. Including it would spend training signal on predicting varied, unpredictable user text and could push the model to imitate users. Masking keeps the objective aligned with the job: given this context, produce a good reply.</p>`]]},

  /* ------------------------------------------------------------------ 2 */
  {id:'prefs', title:'Which one is better? Reward models, RLHF, PPO and DPO',
   hook:'You cannot write a formula for "a helpful, polite, honest answer". But show a person two answers and they point at the better one in seconds. Can that be turned into training?',
   blocks:[
    {h:'Judging is easier than writing', html:R`
      <p>SFT needs someone to <i>write</i> the ideal reply, which is slow, and experts disagree about what ideal means. It also never lets the model discover that one of its <i>own</i> answers is better than the demonstration. But <b>comparing</b> is fast and people agree far more often: given two replies, which is better? Collect many such votes and you have a <b>preference pair</b>: a prompt, a <b>chosen</b> reply and a <b>rejected</b> one.</p>
      <p>The classic recipe, <b>reinforcement learning from human feedback (RLHF)</b>, has three steps. First, start from an SFT model. Second, train a <b>reward model</b>: a judge network that reads a prompt and a reply and outputs one score, trained so that the chosen reply outscores the rejected one. Third, let the model practise: it writes replies, the judge scores them, and the model is nudged toward whatever scores high.</p>
      <p>The judge only needs to get <i>differences</i> right. The chance that the human's pick wins is a squashed version of the score gap: a big positive gap means "almost surely the winner", a gap of zero means a coin flip. Scores are like chess ratings: nobody is worth "1,612 points" in absolute terms, the numbers only predict who beats whom. If the judge scored the chosen reply 1.2 and the rejected one 0.4, the gap is 0.8 and it gives the human's pick a 69% chance; it is penalised more heavily the more confidently it ranks a pair backwards.</p>
      <div class="analogy"><b>Picture it</b>A wine judge trained on thousands of blind "this glass or that one?" tastings. Eventually the judge can score a glass nobody has compared. <i>Where it breaks:</i> the judge is a <i>proxy</i> trained on a finite set of opinions, so it inherits their quirks. Everything below is about using a proxy without being fooled by it.</div>`},
    {h:'The judge has opinions of its own', html:R`
      <p>How could a proxy be quirky? Build a toy. Every reply has a hidden <i>quality</i> and a <i>length</i>. Simulated voters pick between two replies, mostly on quality. In the second run they also lean toward the longer reply. Fit a judge on 2,000 such votes, then let it choose the best of 16 candidate replies for each of 2,000 prompts, which is what RL ends up doing at scale:</p>
      <table>
        <tr><th>Do the votes favour length?</th><th>What the judge learned to care about (quality, length)</th><th>Average of the replies it picks (quality, length)</th></tr>
        <tr><td>no</td><td>3.92, 0.05</td><td>0.94, 0.53</td></tr>
        <tr><td>yes, mildly</td><td>3.65, 2.92</td><td>0.86, 0.82</td></tr>
      </table>
      <p>With unbiased votes the judge cares almost only about quality. With a mild length bias in the votes it learns a large length weight, and its favourites become much longer (0.82 against 0.53) and a bit worse (0.86 against 0.94). <b>The judge faithfully learned what the labels contained, bias included.</b> Real reward models are language models trained on tens of thousands of comparisons, and they share the quirks of their data: a taste for length, confident tone and agreeableness.</p>`},
    {h:'Practising against the judge, on a leash', html:R`
      <p>Now the third step. The model (called the <b>policy</b> in this setting) writes replies, the judge scores them, and training raises the odds of high-scoring replies. If you let that run unchecked, the model will find the judge's blind spots: very long waffle, flattery, odd phrases the judge happens to love. The judge's score soars while real quality collapses. This is <b>reward hacking</b>, or Goodhart's law: when a measure becomes the target, it stops being a good measure.</p>
      <p>The repair is a <b>leash</b>. Keep a frozen copy of the starting model, the <b>reference</b>, and charge a penalty for drifting away from it. The standard measure of "how far" is the <b>KL divergence</b> (zero when two models behave identically, bigger as they differ), and a knob <b>β</b> sets the leash length: large β is a short leash, small β a long one. In a five-answer toy where answer E is a quirk the judge adores but humans find terrible, the best policy under the leash simply re-weights the reference by how well each answer scores, tempered by β:</p>
      ~~~python
import numpy as np
ref   = np.array([.40, .30, .20, .09, .01])   # how likely answers A..E were before tuning
proxy = np.array([0, 1, 1.6, 2.4, 5.0])        # the reward model's score for A..E (it adores E)
true  = np.array([0, 1, 1.5, 0.8, -3.0])       # what a careful human would say (E is awful)
for beta in (100, 3, 1, 0.3):                  # big beta = short leash
    pi = ref * np.exp(proxy / beta)            # re-weight by reward, tempered by beta
    pi /= pi.sum()
    print(f"beta {beta:>5}: P(E) {pi[4]:.2f}  judge {pi @ proxy:5.2f}  true {pi @ true:5.2f}")
~~~
      ~~~out
beta   100: P(E) 0.01  judge  0.89  true  0.64
beta     3: P(E) 0.04  judge  1.21  true  0.66
beta     1: P(E) 0.32  judge  2.61  true -0.29
beta   0.3: P(E) 1.00  judge  4.99  true -2.99
~~~
      <p>Read the rows as the leash loosens. At β = 3 both scores creep up: real improvement. At β = 1 the judge's score has climbed to 2.61 while the true score has fallen below zero: the model has started to chase the flaw. At β = 0.3 it says answer E every time, with a near-perfect judge score and a terrible real one. <b>The signature of reward hacking is a proxy score that keeps rising while true quality falls.</b></p>`},
    {lab:'klleash'},
    {h:'PPO: the heavy way to do it', html:R`
      <p>The algorithm that classically runs this loop is <b>PPO (proximal policy optimisation)</b>. In plain words: sample replies from the current model, score them with the judge (minus the leash penalty), then nudge the model so that replies that did <i>better than expected</i> become more likely and ones that did worse become less likely. Two ideas keep it from going haywire. The <b>advantage</b> is "how much better than expected was this reply", where the expectation comes from a fourth model, the <b>value model</b>, trained alongside. And <b>clipping</b> says: do not move the model too far on the strength of one batch of samples, however good it looked.</p>
      <p>The price is bulk. PPO-style RLHF keeps four large models alive at once (the trainable policy, the frozen reference, the judge and the value model) and must generate fresh text during training, which is slow. It has many knobs and can be unstable. In exchange it is <b>online</b>: the model learns from its own current outputs and can discover behaviour no stored example showed it.</p>
      <div class="analogy"><b>Picture it</b>A chef cooking new dishes every evening with a taster scoring each plate on the spot. The chef adjusts the recipe, cooks again, gets scored again. <i>Where it breaks:</i> the taster here is a model that can be charmed; a bad taster teaches the chef to serve salt.</div>`},
    {h:'DPO: skip the judge and skip the cooking', html:R`
      <p>Here is the clever part. Under the leash, the best policy is just the reference re-weighted by reward, as in the toy above. Turn that around and you can read the reward <i>off the policy</i>: a model that has become more likely than the reference to produce a reply is, implicitly, saying that reply deserves a high reward. A policy and a reward are two views of the same thing. So instead of training a judge and then running RL against it, you train the policy <b>directly on the preference pairs</b>. That is <b>DPO (direct preference optimisation)</b>.</p>
      <p>What the training does is simple to say: for each pair, compared with the frozen reference, <i>make the chosen reply more likely and the rejected reply less likely</i>, and do not stray far. There is no judge, no value model, no sampling and no RL loop; it looks like SFT with pairs. The numbers for one pair (β = 0.1; log-probabilities are logs of the model's probability of the whole reply):</p>
      ~~~python
import math
sigmoid = lambda z: 1 / (1 + math.exp(-z))

# Reward model: the judge scored the human's pick 1.2 and the other reply 0.4
gap = 1.2 - 0.4
print(f"judge gives the human's pick {sigmoid(gap):.3f}; loss {-math.log(sigmoid(gap)):.3f}")

# DPO: versus the frozen reference, is the chosen reply likelier and the rejected one less likely?
beta = 0.1
up   = -12.0 - (-12.5)       # chosen reply, log-prob now minus reference: +0.5
down = -15.0 - (-14.5)       # rejected reply, log-prob now minus reference: -0.5
margin = beta * (up - down)
print(f"DPO margin {margin:.3f}; loss {-math.log(sigmoid(margin)):.3f}")
~~~
      ~~~out
judge gives the human's pick 0.690; loss 0.371
DPO margin 0.100; loss 0.644
~~~
      <p>The chosen reply became half a unit more likely and the rejected one half a unit less; the margin is 0.1 and the loss 0.644. Pairs the model still ranks the wrong way produce the biggest push, and as it satisfies them the push fades.</p>
      <div class="analogy"><b>Picture it</b>The chef no longer cooks. Instead they study a notebook of past tastings, "dish A beat dish B", and adjust the recipe to match, never firing up the stove. <i>Where it breaks:</i> the notebook is fixed. If the chef's current dishes look nothing like those in the notebook, the advice gets stale, and the chef can never find a trick the notebook did not contain.</div>`},
    {lab:'cast'},
    {h:'DPO or PPO? A rule you can use', html:R`
      <table>
        <tr><th></th><th>PPO-style RLHF</th><th>DPO</th></tr>
        <tr><td><b>Learns from</b></td><td>fresh replies from the current model, scored by a judge (<b>online</b>)</td><td>a fixed set of stored preference pairs (<b>offline</b>)</td></tr>
        <tr><td><b>Models in memory</b></td><td>four: policy, reference, judge, value</td><td>two: policy and reference</td></tr>
        <tr><td><b>Effort and stability</b></td><td>many knobs, can be unstable</td><td>simple, trains like SFT</td></tr>
        <tr><td><b>Can it discover something new?</b></td><td>yes, it explores and is scored on its own outputs</td><td>only within what the stored pairs cover</td></tr>
        <tr><td><b>Reach for it when</b></td><td>you have a trustworthy reward or checker, and compute</td><td>you have good pairs and want a cheap, reliable polish</td></tr>
      </table>
      <p>A third relative, <b>GRPO</b>, keeps PPO's practising-on-your-own-answers but throws away the value model by comparing each answer with the average of a <i>group</i> of answers to the same question. It is the workhorse of the next section. Other offline variants (IPO, KTO, SimPO) tweak DPO's loss for noisy labels or unpaired thumbs-up data; the idea is the same.</p>
      <div class="ask"><b>Pause</b> You have 5,000 pairs from users' thumbs-up and thumbs-down on a support bot and want a warmer tone. Which one? <i>Answer: DPO.</i> It needs only the stored pairs, no judge and no live sampling, and a small team can run it with an adapter on one GPU. Now suppose instead you have a unit-test suite and want the model to write code that passes it. Which one? <i>Answer: online RL with that checker</i> (PPO or, more likely, GRPO), because the model has to try things and be scored on its own attempts.</div>
      <div class="sdeline"><b>As the engineer</b> You will almost never run PPO yourself; you will read about it, and use DPO-style tuning for tone, style and safety behaviour when you have good pairs. Data is the real work. Pairs come from thumbs up/down logs (biased toward people who click), from human review, or from a strong model acting as judge (cheap and consistent, but it carries its own taste for long, confident answers and for the position it sees first). When you see answers getting longer, friendlier and more agreeable after a tuning round, think <b>length bias or flattery</b>, and measure it: compare old and new on blind pairwise votes, track average length, and check disagreement rate. Pick β and the stopping point by watching a held-out metric from a source other than the one you trained against, since the trained-against score will always look good.</div>`},
   ],
   terms:[
    ['Preference pair','A prompt with a chosen reply and a rejected reply.'],
    ['Reward model (judge)','A network that scores a prompt and reply, trained so that human-preferred replies score higher.'],
    ['Reward hacking','Exploiting flaws in the scorer to get a high score without actually being good.'],
    ['KL leash (β)','A penalty for drifting from the frozen reference model; larger β means a shorter leash.'],
    ['PPO','The classic online RL method: sample, score, nudge toward better-than-expected, with clipping and a value model.'],
    ['DPO','Trains the model directly on preference pairs, with no judge model and no sampling.']],
   takeaways:[
    'People compare better than they score, so preference data is ranked pairs, and the reward model is a judge trained to agree with those rankings.',
    'RL maximises the judge\'s score minus a leash to the starting model; loosen the leash far enough and the model exploits the judge.',
    'PPO is online and flexible but heavy; DPO is offline and simple because a policy and a reward are two views of the same thing.',
    'Preference tuning drifts toward whatever wins votes (longer, friendlier, more agreeable), so measure it on your own task.'],
   links:[['Hugging Face: Illustrating RLHF','https://huggingface.co/blog/rlhf'],['Lilian Weng: Reward hacking in reinforcement learning','https://lilianweng.github.io/posts/2024-11-28-reward-hacking/'],['Sebastian Raschka: LLM training, RLHF and its alternatives','https://magazine.sebastianraschka.com/p/llm-training-rlhf-and-its-alternatives']],
   check:[
    ['After a preference-tuning round, your support bot\'s answers are about 40% longer and open with "Great question!". Users complain about padding, yet your automatic quality score went up. Diagnose it and name two fixes.', R`<p>Classic length bias and flattery: the preference signal (human votes or a judge model) rewarded longer, friendlier replies, and an automatic score built on the same kind of judge agrees with it, so it cannot catch the problem. Fixes: add a length-controlled or blind pairwise comparison against the old model on your own tasks; rebuild the pairs so that the shorter good answer is sometimes the chosen one; shorten the leash (raise β) or stop earlier; and penalise length or filler openers directly. Track average length as a metric in every release.</p>`],
    ['Team 1 has 5,000 good preference pairs, one 24 GiB GPU and wants a more neutral tone. Team 2 has a test-suite checker and wants better code. Which method for each, and why?', R`<p>Team 1: DPO (with a LoRA adapter). It needs only the stored pairs and two models in memory, with no judge and no live generation. Team 2: online RL against the checker, in practice GRPO (no value model): the model must try solutions, get scored on its own attempts and discover new strategies, which an offline stored-pairs method cannot do. The checker also avoids the learned judge's blind spots.</p>`],
    ['During tuning, the proxy score keeps climbing but a held-out human review gets worse after step 400. What is happening and what do you do?', R`<p>Reward hacking: past step 400 the model is exploiting the proxy rather than improving. Roll back to the step-400 checkpoint (stop early), shorten the leash (raise β), and retrain or ensemble the judge on the model's new outputs so the blind spots it found get corrected. Keep a held-out gold-standard check that the tuning never sees, since the trained-against score will always look good.</p>`]]},

  /* ------------------------------------------------------------------ 3 */
  {id:'rlvr', title:'Practising against an answer key: verifiable rewards and reasoning models',
   hook:'A judge model can be charmed. A unit test is much harder to charm. What happens if a model practises thousands of times against a checker that only ever says right or wrong?',
   blocks:[
    {h:'When the judge is a program', html:R`
      <p>Some tasks have answers a program can check: the final number of a maths problem, whether code passes its unit tests, whether JSON matches a schema, whether a SQL query returns the expected rows, whether a game was won. For these the reward can simply be <b>1 if the check passes, otherwise 0</b>. That is <b>reinforcement learning with verifiable rewards (RLVR)</b>, and the "judge" is a few lines of ordinary code:</p>
      ~~~python
import re
def reward(text, gold):                 # a verifier is just a function: output in, 1 or 0 out
    numbers = re.findall(r"-?\d+", text)
    return 1.0 if numbers and numbers[-1] == gold else 0.0

def passes_tests(code, tests):          # unit tests as a reward (real systems use a sandbox!)
    env = {}
    try:
        exec(code, env)
        return float(all(env["f"](*a) == want for a, want in tests))
    except Exception:
        return 0.0

print(reward("12*7 = 84, 84 + 6 = 90. Answer: 90", "90"))
print(reward("12*7 = 74, so Answer: 80", "90"))
good, bad = "def f(a, b): return a + b", "def f(a, b): return a +"
print(passes_tests(good, [((2, 3), 5)]), passes_tests(bad, [((2, 3), 5)]))
~~~
      ~~~out
1.0
0.0
1.0 0.0
~~~
      <p>The first two lines score a right and a wrong maths answer; the last scores working code and code that does not even parse. That is the whole interface RL needs: output in, score out.</p>
      <div class="analogy"><b>Picture it</b>A student with the answer key at the back of the book. They try a problem, check, adjust, and can do ten thousand problems without a teacher. <i>Where it breaks:</i> the key says <i>whether</i> they were right, never <i>why</i>, and a key can be wrong or cheated (a student who memorises "problem 7 is 42").</div>
      <p>Why bother when we already have learned judges? Because a rule such as "the boxed number equals 90" is far harder to exploit than a neural scorer. The DeepSeek-R1 report says it deliberately avoided neural reward models for its reasoning training because of reward-hacking risk at scale, and used rule-based accuracy and format rewards. The limits are real: it only works where a checker exists, and a checker can be gamed, for example by code that special-cases the visible tests.</p>`},
    {h:'Credit for a whole essay: learning from a group of attempts', html:R`
      <p>Here is the puzzle. The model writes a 500-token solution and gets one bit of feedback at the end. Which words deserve the credit? The simplest attempt: push up every answer that scored 1. But "better than what?" matters. If the model is right 90% of the time, another right answer is not news. If it is right 1% of the time, a right answer is a rare treasure. We need a baseline of what to expect. PPO learns a whole separate value model for that, which is heavy.</p>
      <p>The cheaper trick, <b>GRPO (group relative policy optimisation)</b>: ask the <i>same</i> question several times, say 8, and compare each answer with the <i>group's own average</i>. The <b>advantage</b> of an answer is how far its reward sits above or below that average (scaled by the group's spread). Eight attempts, two right:</p>
      ~~~python
import numpy as np
groups = {"mostly wrong": [1, 0, 0, 1, 0, 0, 0, 0], "all wrong": [0] * 8, "all right": [1] * 8}
for name, rewards in groups.items():
    r = np.array(rewards, float)
    adv = (r - r.mean()) / (r.std() + 1e-8)     # better than the group's own average?
    print(f"{name:>12}: {adv.round(2)}")
~~~
      ~~~out
mostly wrong: [ 1.73 -0.58 -0.58  1.73 -0.58 -0.58 -0.58 -0.58]
   all wrong: [0. 0. 0. 0. 0. 0. 0. 0.]
   all right: [0. 0. 0. 0. 0. 0. 0. 0.]
~~~
      <p>A rare success is pushed up hard (+1.73) and each common failure is nudged down gently (−0.58). Then the catch: if every answer in the group is wrong, or every one is right, all the advantages are zero and the question teaches nothing. A problem that is far too hard or far too easy for the model right now is wasted compute. With 8 answers per question, a group carries a learning signal only 8% of the time if the model solves 1% of the time, but 99% of the time if it solves half. Questions of <b>intermediate difficulty</b> teach the most.</p>`},
    {lab:'grpo'},
    {h:'Credit is crude, and what gets reinforced', html:R`
      <p>One more honest detail. In real GRPO the "answers" are long chains of text, and the update raises or lowers the probability of <i>every token</i> in an answer, weighted by that answer's advantage. Nothing tells the model <i>which step</i> was the clever one. Credit is sorted out statistically over many groups. An answer with the right final result has all of its reasoning reinforced, including any flawed step that happened to be in it.</p>
      <div class="ask"><b>Pause</b> A problem the model already solves 8 times out of 8. What does training on it add? <i>Answer: nothing.</i> All eight advantages are zero. This is why practitioners filter problems by difficulty or start RL from a model that already solves some of them, usually after SFT.</div>`},
    {h:'Reasoning models: paying for thinking', html:R`
      <p>A <b>reasoning model</b> writes a long <b>chain of thought</b>, step-by-step working, often in a separate "thinking" section, before its final answer. Why does that help? Each extra token is another pass through the network in which earlier steps can be re-read, checked and corrected, so the model gets more computation per question. RLVR is the main way to train that habit: reward only the final checkable answer, and the model discovers whatever intermediate behaviour raises its pass rate.</p>
      <p>The DeepSeek-R1 report is the clearest public story. Its <b>R1-Zero</b> model applied RL straight to a base model with no SFT first, using rule-based rewards. Accuracy on a hard maths competition (AIME 2024, single-attempt score) rose from about 16% to over 70% during training, and the average answer grew longer: the model learned to think for longer. Intermediate checkpoints showed behaviours like re-checking and trying a different approach. But R1-Zero was hard to read and mixed languages, so the full <b>DeepSeek-R1</b> recipe added a little SFT on a few thousand "cold-start" examples, then RL, then more SFT on filtered samples, then RL again. The reasoning traces were also used to teach smaller models, one reason reasoning ability spread so quickly (section 6).</p>
      <p>An honest caveat: researchers still argue about whether RLVR mostly <i>sharpens</i> what the base model could already do (pulling its best-of-many ability into its first try) or teaches genuinely new strategies. The practical gains, better accuracy at a given budget and more careful reasoning, are well documented either way.</p>`},
    {h:'Spending tokens at answer time', html:R`
      <p><b>Test-time compute</b> means using more computation per question at the moment of answering rather than making the model bigger. Three common forms: <b>think longer</b> (more steps in one answer), <b>majority vote</b> (sample many answers and return the most common final answer), and <b>best-of-n with a checker</b> (sample many and return one that passes the tests). The measure for the last is <b>pass@k</b>: the chance that at least one of k tries is correct. If 3 of 20 samples were right, one try succeeds 15% of the time but the best of 5 succeeds 60%. Now put voting and a checker side by side. The right answer has probability 0.35 each time; in one world the wrong answers are scattered, in the other 80% of the wrong mass piles onto one popular mistake:</p>
      ~~~python
import numpy as np
from math import comb
n, c = 20, 3                                   # 20 samples drawn; 3 were correct
for k in (1, 5, 10):                           # chance that k tries include a right one
    print(f"pass@{k:<2} = {1 - comb(n - c, k) / comb(n, k):.3f}")

rng = np.random.default_rng(0)
def vote_vs_checker(p, crowd, n, trials=4000):
    # right answer / one popular wrong answer / nine scattered wrong answers
    probs = np.r_[p, (1 - p) * crowd, np.full(9, (1 - p) * (1 - crowd) / 9)]
    d = rng.choice(11, size=(trials, n), p=probs)
    counts = np.stack([(d == a).sum(1) for a in range(11)], 1)
    return (counts.argmax(1) == 0).mean(), (counts[:, 0] > 0).mean()
for crowd in (0.0, 0.8):
    for n in (1, 5, 15, 45):
        v, ch = vote_vs_checker(0.35, crowd, n)
        print(f"crowd {crowd}, n={n:>2}: majority vote {v:.2f}   checker {ch:.2f}")
~~~
      ~~~out
pass@1  = 0.150
pass@5  = 0.601
pass@10 = 0.895
crowd 0.0, n= 1: majority vote 0.35   checker 0.35
crowd 0.0, n= 5: majority vote 0.70   checker 0.88
crowd 0.0, n=15: majority vote 0.90   checker 1.00
crowd 0.0, n=45: majority vote 1.00   checker 1.00
crowd 0.8, n= 1: majority vote 0.34   checker 0.34
crowd 0.8, n= 5: majority vote 0.41   checker 0.89
crowd 0.8, n=15: majority vote 0.27   checker 1.00
crowd 0.8, n=45: majority vote 0.12   checker 1.00
~~~
      <p>When mistakes are scattered, votes for wrong answers split and the right one wins: 35% at one sample becomes 90% at fifteen. When most mistakes agree on one popular wrong answer, voting <i>amplifies the error</i>: accuracy falls to 27% at fifteen samples and 12% at forty-five, while a checker still reaches nearly 100%. <b>Voting needs the mistakes to be independent; a trustworthy checker does not.</b></p>`},
    {lab:'testtime'},
    {h:'What this means for your build', html:R`
      <div class="ask"><b>Pause</b> Your extraction prompt returns the same wrong option about half the time on one tricky document type. Does "ask 15 times and take the majority" help? <i>Answer: it makes it worse</i>, because the popular wrong answer wins the vote. Change the prompt, use a different model for a second opinion, or add a real check.</div>
      <div class="sdeline"><b>As the engineer</b> Thinking tokens are billed and add latency: a reasoning model can use many times more output tokens than a standard model on the same question. Use one where accuracy on hard multi-step problems pays for it (planning, tricky code, maths) and not for extraction, classification or chit-chat; cap the thinking budget where your provider allows it (the dial differs by provider). The most useful idea to steal needs <i>no training at all</i>: <b>best-of-n with a checker</b>. If your task has any cheap automatic test (unit tests for generated code, schema validation for JSON, a SQL dry run), sample a few answers and keep one that passes. When you see code that passes your visible tests but fails in production, think <b>gamed verifier</b>: add hidden tests and run untrusted code in a sandbox with time and memory limits. When you see accuracy refusing to improve with more votes, think <b>correlated errors</b>.</div>`},
   ],
   terms:[
    ['RLVR','Reinforcement learning where the reward comes from a program that checks the answer.'],
    ['Verifier (checker)','A function that returns pass or fail for an output: an answer match, unit tests, a schema check.'],
    ['GRPO','Sample a group of answers to one question and score each against the group average, with no value model.'],
    ['Advantage','How much better or worse than expected an answer scored.'],
    ['Chain of thought','Step-by-step working written out before the final answer.'],
    ['Test-time compute / pass@k','Extra computation spent per question at answer time / the chance that at least one of k tries is right.']],
   takeaways:[
    'When a program can check the answer, the reward is a plain function: no human labels and no learned judge to charm.',
    'GRPO compares each answer with its own group; groups that are all right or all wrong teach nothing, so medium-hard problems teach the most.',
    'Reasoning models are trained with RL to think longer; accuracy then scales with the tokens you are willing to pay for.',
    'Majority vote needs independent mistakes; a trustworthy checker does not, and is the stronger tool.'],
   links:[['DeepSeek-R1 paper','https://arxiv.org/abs/2501.12948'],['Maarten Grootendorst: A visual guide to reasoning LLMs','https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-reasoning-llms'],['Sebastian Raschka: Understanding reasoning LLMs','https://magazine.sebastianraschka.com/p/understanding-reasoning-llms']],
   check:[
    ['In a group of 8 attempts, 7 are right and 1 is wrong. What are the advantages, and what does it tell you about how GRPO treats a rare failure?', R`<p>The mean reward is 0.875 and the spread 0.331. Each right answer gets $(1-0.875)/0.331\approx+0.38$; the wrong one gets $(0-0.875)/0.331\approx-2.65$. A rare failure in an otherwise good group is pushed down hard, while each success is nudged up only a little: the update concentrates on what is unusual about this group.</p>`],
    ['You are building a code assistant and cannot retrain the model. Hard tasks pass the tests 15% of the time on one try. What can you do with a test suite, and what is the risk?', R`<p>Best-of-n with a checker. If 3 of 20 samples pass, trying 5 and keeping one that passes succeeds about 60% of the time (pass@5 = 0.601), and 10 tries about 90%. The cost is n times the tokens and latency (parallel sampling hides some of the latency). The risk is a gamed verifier: a solution that special-cases the visible tests passes but is wrong. Use hidden tests too, and sandbox the execution.</p>`],
    ['A classifier is run 15 times and the majority label is used. On one document type 50% of runs return the same wrong label. What happens, and what would you do instead?', R`<p>The popular wrong label wins the vote almost every time, so the majority answer converges on the error instead of fixing it (in the simulation, accuracy fell from 0.35 to about 0.12 as samples grew). Voting only helps when mistakes are independent. Fix the prompt or examples for that document type, route those documents to a different model for a second opinion, or add a deterministic check (a lookup, a rule, a schema constraint).</p>`]]},

  /* ------------------------------------------------------------------ 4 */
  {id:'lora', title:'Training a sticky note, not the whole book: LoRA and QLoRA',
   hook:'Fully fine-tuning a 7-billion-parameter model needs about 100 GiB of memory just for bookkeeping, and you own one 24 GiB GPU. What is the cheapest change that still changes the behaviour?',
   blocks:[
    {h:'Why training costs so much more than running', html:R`
      <p>To <i>run</i> a model you store its weights: 2 bytes each in 16-bit. To <i>train</i> a number you must also keep its <b>gradient</b> (which way to change it) and the <b>optimiser state</b>. The usual optimiser, <b>Adam</b>, keeps two running averages per weight, and mixed-precision training keeps a 32-bit master copy too. Add it up: 2 (weight) + 2 (gradient) + 12 (master copy and two averages) = <b>16 bytes per parameter</b>, eight times the cost of just serving, before counting the intermediate results ("activations") that grow with batch size and text length.</p>
      <div class="ask"><b>Pause</b> A 7B-class model has 6.74 billion parameters. How much memory does fully fine-tuning it need, roughly? <i>Answer: about 100 GiB</i> (6.74 × 10⁹ × 16 bytes). No single GPU has that. And if you tune it for ten tasks you must store, ship and serve ten full copies.</div>
      <p>The easy attempts only half work. Freeze most of the layers and train just the last few: cheaper, but you have limited what can change. Insert small extra layers and train only those: it works, but the extra layers add delay to every request forever. What we want is to change <i>few numbers</i> with <i>big effect</i>, and leave the model's shape alone.</p>`},
    {h:'The insight: the change you need is simple', html:R`
      <p>Here is the observation that makes it possible. When you adapt a big weight matrix $W$ to a narrow task, the <i>change</i> $\Delta W$ turns out to be surprisingly simple: it lives in a handful of directions, not in billions of independent ones. Mathematicians call that <b>low rank</b>. The smallest example of a rank-1 matrix is a tall column times a wide row:</p>
      ~~~pseudo
[1]            [ 4   5   6]
[2] × [4 5 6] = [ 8  10  12]
[3]            [12  15  18]
~~~
      <p>Nine numbers in the grid, but you only needed six to write it down. For a big matrix the saving is dramatic: a $4096\times4096$ grid has 16.8 million cells, and a tall $4096\times8$ matrix times a wide $8\times4096$ one rebuilds a rank-8 grid from only 65,536 numbers.</p>
      <div class="analogy"><b>Picture it</b>Repainting a huge wall. The full update says what colour to make every single brick. A low-rank update says "tint each row with this stripe, then each column with that stripe". Far fewer instructions, and for many jobs the stripes are enough. <i>Where it breaks:</i> a real update is only <i>approximately</i> stripe-like, and a job that needs lots of genuinely new content needs more stripes. Why such small changes suffice is explained only partly; it is an empirical finding that works well.</div>
      <p><b>LoRA (low-rank adaptation)</b> turns this into a method. Freeze the original $W$. Add two thin matrices: $A$ (short and wide) and $B$ (tall and thin), with a small inner size $r$ called the <b>rank</b> (commonly 8 to 64). The layer now computes $W x + \tfrac{\alpha}{r}\,B(Ax)$, where $\alpha$ just sets how strongly the add-on counts. Only $A$ and $B$ are trained. $B$ starts at zero, so at step 0 the model is <i>exactly</i> the original and cannot begin by damaging it.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
m = n = 4096; r = 8
W = rng.normal(size=(m, n)) * 0.02                  # a frozen layer of the big model
A = rng.normal(size=(r, n)) * 0.02                  # LoRA: a short, wide matrix...
B = np.zeros((m, r))                                # ...and a tall, thin one that starts at zero
x = rng.normal(size=n)
print(f"full update {m*n:,} numbers; LoRA {r*(m+n):,} -> {m*n // (r*(m+n))}x fewer")
print("before training the adapter changes nothing:", np.allclose(W @ x + B @ (A @ x), W @ x))
B = rng.normal(size=(m, r)) * 0.01                  # pretend training has moved B
merged = W + B @ A
print("merging it into W gives the same answer:", np.allclose(merged @ x, W @ x + B @ (A @ x)))
~~~
      ~~~out
full update 16,777,216 numbers; LoRA 65,536 -> 256x fewer
before training the adapter changes nothing: True
merging it into W gives the same answer: True
~~~
      <p>Scale it up: a whole 7B-class model with rank-16 adapters on every linear layer trains 39,976,960 numbers, about 0.59% of the model. The saved adapter is tens of megabytes, not tens of gigabytes. Play with the rank below: the best possible add-on approaches the target change quickly, then extra rank buys little.</p>`},
    {lab:'lora'},
    {h:'The knobs, and what they really mean', html:R`
      <ul>
        <li><b>Rank $r$</b> is the add-on's capacity. Small values (8 to 16) are usually enough for style, format and narrow tasks; harder domains can benefit from more, at the price of memory and a higher risk of overfitting a small set. There is no universal best value: compare on a held-out set.</li>
        <li><b>Alpha $\alpha$</b> scales the add-on by $\alpha/r$. Habit: $\alpha=r$ or $2r$. If you change the rank, keep $\alpha/r$ comparable.</li>
        <li><b>Which layers.</b> Adapting only the attention matrices is cheapest; adapting <b>all linear layers</b> (including the MLP) is the common default and matched full fine-tuning more closely in the QLoRA experiments.</li>
        <li><b>Learning rate.</b> Adapters tolerate and usually want a bigger step than full fine-tuning (around $10^{-4}$ to $2\times10^{-4}$ is a typical starting point, not a rule).</li>
      </ul>
      <p><b>Is it as good as full fine-tuning?</b> For behaviour, format and narrow skills, often yes. A careful study on code and maths ("LoRA Learns Less and Forgets Less") found that with standard settings LoRA fell clearly short of full fine-tuning when learning lots of new domain content, but it also forgot less of what the base model could do elsewhere. That is exactly the "steering, not stocking" message again.</p>`},
    {h:'Merge it, or keep it on the side', html:R`
      <p>The last line of the code above is a practical gift. After training you can <b>merge</b> the add-on into the weights, $W+\tfrac{\alpha}{r}BA$, and ship an ordinary model with zero extra delay. Or you can keep adapters <b>separate</b> and swap them per request on top of one shared base model: a service can then host a tuned variant per customer or task for the memory cost of one base model plus a few tens of megabytes each. The catch is that an adapter only works with the exact base model, tokenizer and chat template it was trained on, so record all three beside it.</p>`},
    {h:'QLoRA: shrink the book as well', html:R`
      <p>Now the frozen base is the biggest thing left in memory. <b>QLoRA</b> squeezes it into about 4 bits per weight and trains ordinary 16-bit adapters on top. During each step a small block of the 4-bit base is expanded to 16-bit on the fly; the learning signal flows <i>through</i> the frozen base into the adapters. Three ingredients: <b>NF4</b>, a 4-bit number format whose 16 levels are spaced to suit bell-shaped weights; <b>double quantization</b>, which also compresses the per-block scale numbers (about 4.13 bits per weight in all); and <b>paged optimisers</b> that spill to CPU memory during spikes instead of crashing. Memory for a 7B-class model, before activations:</p>
      ~~~python
P, GiB = 6.74e9, 2**30          # a 7B-class model
adapter = 40e6                  # LoRA rank 16 on every linear layer: about 40 million numbers
full = P * (2 + 2 + 12) / GiB   # weight + gradient + fp32 master copy and two Adam averages
lora = (P * 2 + adapter * 16) / GiB             # frozen 16-bit base; the adapter has the full training state
qlora = (P * 4.127 / 8 + adapter * 16) / GiB    # frozen base squeezed to about 4 bits
print(f"full fine-tune {full:.1f} GiB | LoRA {lora:.1f} GiB | QLoRA {qlora:.1f} GiB  (before activations)")
~~~
      ~~~out
full fine-tune 100.4 GiB | LoRA 13.2 GiB | QLoRA 3.8 GiB  (before activations)
~~~
      <p>One hundred GiB becomes 13 and then under 4. The same accounting for a 70B-class model gives about 1,043, 134 and 37 GiB, which is why the QLoRA authors could tune a 65-billion-parameter model on a single 48 GB GPU once activations fit in the headroom.</p>
      <div class="sdeline"><b>As the engineer</b> Run the "will it fit?" arithmetic before you rent a GPU: weights, adapter state, then activations that grow with batch size and sequence length. If a LoRA run diverges or produces nonsense, the cause is almost always the data, the chat template or the loss mask, much more rarely the rank. QLoRA saves memory but is usually somewhat slower per step because of the on-the-fly expansion. A tuned adapter is a build artefact: store it with the base-model version, tokenizer, chat template, training-data hash and your evaluation scores. For serving, ask your inference stack whether it can hold one base model and swap adapters per request (many can; check the version you use). And always test against the <i>untuned</i> base on a few unrelated prompts, since regressions (forgetting) show up outside the task you trained.</div>`},
   ],
   terms:[
    ['PEFT','Parameter-efficient fine-tuning: freeze the model and train only a small number of extra parameters.'],
    ['LoRA','Learn a small correction written as a product of two thin matrices, added to a frozen weight matrix.'],
    ['Rank (r)','The inner size of that product; it limits how rich the correction can be.'],
    ['Adapter','The small set of trained LoRA matrices, stored separately from the base model.'],
    ['Merging','Adding the adapter into the base weights to get one ordinary model with no extra delay.'],
    ['QLoRA','LoRA training on top of a frozen base model stored in about 4 bits.']],
   takeaways:[
    'Full fine-tuning costs about 16 bytes per parameter of weights, gradients and optimiser state, plus activations.',
    'LoRA freezes the weights and trains two thin matrices per layer, a fraction of a percent of the numbers; B starts at zero so the model starts unchanged.',
    'Merge the adapter for zero extra delay, or keep it separate to share one base across many tasks or customers.',
    'QLoRA stores the frozen base in 4 bits: a 7B-class model drops from about 100 GiB to under 4 GiB of training memory (before activations).'],
   links:[['Hugging Face PEFT: LoRA conceptual guide','https://huggingface.co/docs/peft/conceptual_guides/lora'],['Hugging Face: 4-bit transformers, bitsandbytes and QLoRA','https://huggingface.co/blog/4bit-transformers-bitsandbytes'],['Unsloth documentation (fine-tuning guides)','https://docs.unsloth.ai/']],
   check:[
    ['You want rank-8 adapters on one 4096 × 11008 MLP matrix. How many numbers do you train, and how does that compare with training the whole matrix?', R`<p>The adapter is a $4096\times8$ matrix plus an $8\times11008$ matrix: $8\times(4096+11008)=120{,}832$ numbers. The full matrix has $4096\times11008=45{,}088{,}768$. That is about 373 times fewer trainable numbers for this one matrix.</p>`],
    ['A SaaS has 200 customers who each want a model tuned to their tone. Compare the memory of 200 full copies of a 7B-class model with one base plus 200 adapters of about 40 million numbers each (16-bit).', R`<p>Full copies: $200\times12.6$ GiB $\approx2{,}500$ GiB, about 2.4 TiB. One base (12.6 GiB) plus 200 adapters: each is $40\times10^6\times2$ bytes $=80$ MB, so 200 adapters are about 15 GiB, total roughly 27 GiB. That is why adapters are the standard way to serve many tuned variants. The design requirement is a server that can apply a different adapter per request, and strict tracking that each adapter matches the base it was trained on.</p>`],
    ['After a LoRA run the training loss looks fine, but the served model produces nonsense or never stops. List what you check, in order.', R`<p>(1) That serving uses the same chat template and end marker as training, with the generation prompt added. (2) That the adapter is loaded on the exact base model and tokenizer it was trained against (and merged correctly if merged). (3) The loss mask: was the loss computed on the reply only? (4) The data: read a few rendered training examples. (5) Only then the learning rate and rank. Template, base mismatch and data are far more common causes than the hyperparameters.</p>`]]},

  /* ------------------------------------------------------------------ 5 */
  {id:'quant', title:'Fewer bits per number: quantization',
   hook:'A 70-billion-parameter model stored in 16 bits takes 130 GiB. Your GPU has 48. Something has to give. What is the least harmful thing to throw away?',
   blocks:[
    {h:'The simplest thing: round every number', html:R`
      <p>Each weight is stored as a number with 16 bits of detail. Most of that detail is overkill: nudge a weight by a tiny amount and the model's answers barely change. So store fewer bits. That is all <b>quantization</b> means: keeping the same numbers at a coarser resolution. Two things shrink together. <b>Memory</b>: weights cost parameters × bits ÷ 8 bytes. <b>Time</b>: generating one token means reading, roughly, every weight once from memory, and for a single request the chip mostly waits for that data (the step is limited by <b>memory bandwidth</b>), so fewer bytes per weight means more tokens per second.</p>
      ~~~python
for bits in (16, 8, 4.5):                     # memory = parameters x bits / 8
    print(f"70B model at {bits:>4} bits: {70e9 * bits / 8 / 2**30:6.1f} GiB")
bandwidth = 1e12                              # ASSUMED 1 TB/s; one token reads every weight once
for bits in (16, 4.5):
    tokens_per_s = bandwidth / (6.74e9 * bits / 8)
    print(f"7B at {bits:>4} bits: at most {tokens_per_s:5.0f} tokens/s for one request")
~~~
      ~~~out
70B model at   16 bits:  130.4 GiB
70B model at    8 bits:   65.2 GiB
70B model at  4.5 bits:   36.7 GiB
7B at   16 bits: at most    74 tokens/s for one request
7B at  4.5 bits: at most   264 tokens/s for one request
~~~
      <p>The 70B model now fits on the 48 GiB card with room left over, and the 7B model's ceiling rises about 3.6 times (the bandwidth figure is an assumption to show the proportion; real speed depends on the hardware and software, and big batches shift the bottleneck toward arithmetic). Why "4.5" bits when we said 4? Hold that question for two blocks.</p>
      <div class="ask"><b>Pause</b> Suppose you round every weight to just 3 bits, with 7 levels. Do you expect the model to be a little worse or a lot worse? <i>Answer: a lot.</i> Each bit you remove roughly doubles the rounding error, so the damage accelerates as you go below 4 bits.</div>`},
    {h:'Rounding onto a ladder: a scale and some rungs', html:R`
      <p>How exactly do you round? Picture a ladder with a few rungs. For 4-bit signed numbers the rungs are the integers −7 to 7. To use it, pick a <b>scale</b> so that your biggest weight lands on the top rung, divide every weight by the scale, round to the nearest rung, and store the rung number. At run time multiply back. Worked example, weights 0.12, −0.50, 0.31, 0.02: the biggest magnitude is 0.50, so the scale is 0.50 ÷ 7 = 0.0714. The rungs come out as 2, −7, 4, 0, which turn back into 0.143, −0.500, 0.286, 0.000. The biggest weight is perfect, the 0.31 is off by 0.024, and the tiny 0.02 has been rounded to exactly zero. <b>The largest values are protected; the tiny ones are rounded away.</b> The code in the next block reproduces these numbers.</p>
      <p>The lab shows the ladder on a real-looking bell-shaped layer. Drag the bits down and watch the steps get coarse. Then add an outlier.</p>`},
    {lab:'quant'},
    {h:'One giant weight ruins the ladder: groups', html:R`
      <p>You will have noticed the catch: the scale is set by the <i>biggest</i> weight. Imagine rounding the height of everyone in a room onto 15 evenly spaced marks from zero to the tallest person. If a 2.3 m giant walks in, the marks spread wide and every child gets rounded onto the same two marks. Real networks have a few such giants (a handful of weights and, worse, some activations are far bigger than the rest). The fix is the obvious one: give each table its own ruler. Instead of one scale for a whole layer, use one per <b>group</b> of 32 or 128 weights, so a giant only spoils its own group's neighbours.</p>
      ~~~python
import numpy as np
w = np.array([0.12, -0.50, 0.31, 0.02])
s = np.abs(w).max() / 7              # 4-bit signed ints run -7..7; the biggest weight lands on 7
q = np.round(w / s).astype(int)
print("scale", round(s, 4), "| ints", q, "| back", (q * s).round(3), "| error", (w - q * s).round(3))

rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, 2**20); w[1234] = 0.8       # a million ordinary weights and ONE outlier
def error(group):                                    # 4-bit, one scale per group of weights
    g = w.reshape(-1, group); s = np.abs(g).max(1, keepdims=True) / 7
    return np.sqrt(np.mean((g - np.round(g / s) * s) ** 2))
for group in (2**20, 128, 32):
    print(f"one scale per {group:>7,} weights: typical error {error(group):.4f}")
~~~
      ~~~out
scale 0.0714 | ints [ 2 -7  4  0] | back [ 0.143 -0.5    0.286  0.   ] | error [-0.023  0.     0.024  0.02 ]
one scale per 1,048,576 weights: typical error 0.0199
one scale per     128 weights: typical error 0.0024
one scale per      32 weights: typical error 0.0019
~~~
      <p>A single outlier 40 times bigger than a typical weight makes the typical rounding error about eight to ten times worse with one scale for everything (0.0199 against about 0.002); groups of 128 or 32 bring it back. The cost: every group stores its own scale, usually 16 bits. A group of 32 four-bit weights plus a 16-bit scale is 144 bits, which is <b>4.5 bits per weight</b>. That is the answer to the earlier question: almost every "4-bit" file really costs about 4.5 bits per weight, plus a few layers kept at higher precision.</p>`},
    {h:'Smarter rounding: judge by what comes out', html:R`
      <p>Plain round-to-nearest judges each weight by its own error. But what the model cares about is the error in each layer's <i>output</i>, and that depends on the inputs the weights usually meet. So the best-known methods run a few hundred real text samples through the model, the <b>calibration set</b>, to see typical inputs, and then quantize cleverly <i>without further training</i>:</p>
      <ul>
        <li><b>GPTQ</b> rounds one column of weights at a time and pushes each rounding error onto the columns not yet rounded. Picture an accountant rounding every line of a bill: instead of letting the cents pile up, they adjust the next line so the <i>total</i> stays right.</li>
        <li><b>AWQ</b> notices that about 1% of weight channels matter far more, because they multiply large activations. It scales those channels up before rounding (and the activations down by the same factor, an exact swap), so the important weights keep more precision without mixed bit widths.</li>
      </ul>
      <p>In a small toy layer built to show the mechanism (a few big-activation channels, correlated inputs, 4-bit groups of 64), the relative error of the layer's output on fresh inputs was about 0.110 for plain rounding, 0.070 with AWQ-style scaling and 0.014 with GPTQ-style correction. Same bits, much better output. These are simplified reimplementations; production versions add many refinements and the gains vary by model.</p>
      <p>You will meet these labels in the wild. Treat the table as a map, and check current tool support, since it changes quickly:</p>
      <table>
        <tr><th>Label</th><th>Bits</th><th>Typically used with</th><th>What it is</th></tr>
        <tr><td><b>GGUF</b> (names like Q4_K_M, Q8_0)</td><td>2 to 8</td><td>llama.cpp, Ollama; laptops, Apple silicon, small GPUs</td><td>a single-file format holding quantized blocks</td></tr>
        <tr><td><b>GPTQ</b></td><td>mostly 4</td><td>GPU inference servers and Transformers</td><td>post-training, with calibration and error correction</td></tr>
        <tr><td><b>AWQ</b></td><td>4</td><td>GPU inference servers</td><td>post-training, with calibration and protected channels</td></tr>
        <tr><td><b>FP8</b></td><td>8</td><td>recent data-centre GPUs</td><td>8-bit <i>floating-point</i> numbers; the chip can also compute in FP8, so it can speed up arithmetic and not only save memory; commonly reported as close to lossless</td></tr>
        <tr><td><b>NF4</b></td><td>4</td><td>QLoRA training with bitsandbytes</td><td>a 4-bit format for bell-shaped weights, no calibration</td></tr>
      </table>
      <p>Commonly reported rules of thumb (always verify on <i>your</i> task): 8-bit is almost indistinguishable from 16-bit; 4-bit costs a small but measurable drop, milder for larger models; below 4 bits quality falls off quickly unless special techniques are used.</p>`},
    {h:'The other memory hog: the KV cache', html:R`
      <p>Weights are not the whole bill when you serve. While generating, the model keeps the <b>keys and values</b> of every earlier token at every layer, the <b>KV cache</b> (topic 4), so it need not recompute them. The weights are paid for once; the cache is paid for <i>per request and per token</i>:</p>
      ~~~python
def kv_gib(layers, kv_heads, head_dim, tokens, requests, bytes_per=2):
    # keys + values, for every layer, every token, every request
    return 2 * layers * kv_heads * head_dim * bytes_per * tokens * requests / 2**30

print("7B-class, one 4k-token chat :", kv_gib(32, 32, 128, 4096, 1), "GiB of KV cache")
print("16 chats x 8k, grouped-query:", kv_gib(32, 8, 128, 8192, 16), "GiB of KV cache")
~~~
      ~~~out
7B-class, one 4k-token chat : 2.0 GiB of KV cache
16 chats x 8k, grouped-query: 16.0 GiB of KV cache
~~~
      <p>One 4,096-token chat on a 7B-class model with full attention heads holds 2 GiB of cache; a model that shares keys and values across heads (grouped-query attention) needs a quarter as much per token, yet sixteen 8,192-token chats still hold 16 GiB. At long context or high concurrency the cache can outgrow the weights. Quantizing the cache is a separate decision from quantizing the weights.</p>
      <div class="ask"><b>Pause</b> Your service starts fine but runs out of memory only when many users are connected at once. Weights or cache? <i>Answer: the cache.</i> Weights are fixed at startup; the cache grows with every extra user and token.</div>
      <div class="sdeline"><b>As the engineer</b> Pick the format by what runs it: GGUF for laptops and local tools, GPTQ, AWQ or FP8 for GPU servers (check what your inference stack supports today), NF4 for QLoRA training. <i>Evaluate the quantized model on your own task</i>, not just a generic benchmark; degradation tends to appear first in long context, code, non-English text and strict-JSON or tool-call reliability, and a calibration set that does not look like your data hurts. Given a fixed memory budget, a bigger model at 4 to 5 bits often beats a smaller 16-bit one (verify on your task), so quantizing up is frequently the better use of memory. When you see out-of-memory errors under load but not at startup, think KV cache; when you see speed gains smaller than the bit savings suggest, think batch size and compute. Record the quantization method, group size and calibration data next to the model version.</div>`},
   ],
   terms:[
    ['Quantization','Storing numbers with fewer bits so a model is smaller and faster to run.'],
    ['Scale and group','The multiplier that maps rungs back to real values, and how many weights share one.'],
    ['Outlier','A value far bigger than its neighbours; it stretches the scale and wrecks everyone else\'s precision.'],
    ['Calibration set','A few hundred real text samples used to see typical inputs while quantizing.'],
    ['GGUF / GPTQ / AWQ / FP8','A file format for local use / two GPU post-training methods / an 8-bit floating-point format.'],
    ['KV cache','The saved keys and values of every earlier token; it grows with context length and number of users.']],
   takeaways:[
    'Quantization saves memory (parameters × bits ÷ 8) and time, since generating a token mostly reads the weights from memory.',
    'Absmax rounding protects the biggest weights and loses the tiniest; each bit removed roughly doubles the error.',
    'Outliers spoil a shared scale; small groups, calibration (GPTQ, AWQ) or higher precision fix it, and "4-bit" really costs about 4.5 bits.',
    'The KV cache is extra, per user and per token: budget for it, and always evaluate the quantized model on your own task.'],
   links:[['Maarten Grootendorst: A visual guide to quantization','https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization'],['Hugging Face: quantization overview','https://huggingface.co/docs/transformers/en/quantization/overview'],['AWQ paper','https://arxiv.org/abs/2306.00978']],
   check:[
    ['Quantize the weights 0.30, −0.80, 0.10, 0.55 to 4 bits with absmax scaling. What scale and stored integers do you get, and what is the biggest error?', R`<p>The largest magnitude is 0.80 and the top rung is 7, so the scale is $0.80/7=0.1143$. Dividing gives 2.625, −7, 0.875, 4.81, which round to 3, −7, 1, 5. Converting back gives 0.343, −0.800, 0.114, 0.571. The errors are +0.043, 0, +0.014 and +0.021, so the biggest is 0.043, on the first weight (it fell between rungs 2 and 3).</p>`],
    ['You plan to serve a 70B model quantized to 4.5 bits on one 48 GiB GPU, for 8 concurrent chats of 8,192 tokens. The model has 80 layers and 8 KV heads of size 128, with a 16-bit cache. Does it fit? What are your options?', R`<p>Weights: $70\times10^9\times4.5/8\approx36.7$ GiB. KV cache per token: $2\times80\times(8\times128)\times2$ bytes $=320$ KiB. Tokens: $8\times8192=65{,}536$, so the cache is 20 GiB. Total about 56.7 GiB, more than 48, before any runtime overhead. Options: an 8-bit cache (10 GiB, about 46.7 GiB in all, still tight), fewer concurrent chats or shorter context, a smaller or more aggressively quantized model, or two GPUs.</p>`],
    ['After quantizing a model to 4 bits, a generic benchmark score barely moved, but your JSON tool calls fail about 3% more often on long documents. What do you do?', R`<p>Trust your own measurement: the generic benchmark does not exercise long inputs or strict structure. Build a test set of your long documents and tool calls and compare the original and quantized models on it. Then try 8-bit or FP8, a smaller group size, a calibration set that resembles your documents, or keeping the most sensitive layers at higher precision. Constrained decoding or schema validation with a retry can also catch the failures regardless of quantization.</p>`]]},

  /* ------------------------------------------------------------------ 6 */
  {id:'distill', title:'A big model as teacher and data factory: distillation and synthetic data',
   hook:'The big model gets your task right but costs far more per call. Can a small model learn to behave like it on your one narrow job, and where do you find enough training data to teach it?',
   blocks:[
    {h:'The simplest thing, and the trick that beats it', html:R`
      <p>Run a small experiment. A <b>teacher</b>, a fairly large neural network, is trained on thousands of labelled 8×8 pixel pictures of digits. A <b>student</b>, a plain linear classifier that is much cheaper to run, only has 80 hand-labelled pictures but also has more than a thousand <i>unlabelled</i> ones. Three ways to train the student, scored on 600 fresh pictures:</p>
      <table>
        <tr><th>How the student is trained</th><th>Accuracy</th></tr>
        <tr><td>on its 80 hand labels</td><td>0.880</td></tr>
        <tr><td>on the same 80 pictures, using the teacher's probabilities as labels</td><td>0.883</td></tr>
        <tr><td>on all 1,197 pictures, labelled by the teacher</td><td>0.962</td></tr>
        <tr><td>(the teacher itself)</td><td>0.977</td></tr>
      </table>
      <p>Read it honestly. Swapping hard labels for the teacher's probabilities on the <i>same</i> 80 pictures barely helps. The big jump comes from something simpler: <b>the teacher can label as many inputs as you like</b>. The student gets within a whisker of the teacher at a fraction of the running cost. That is <b>knowledge distillation</b>: a small student learns to imitate a large teacher.</p>
      <p>The probabilities do carry something extra. A confident teacher's output is nearly one-hot, which hides what it believes about the wrong answers. Dividing the raw scores by a <b>temperature</b> before the softmax flattens them and reveals it:</p>
      ~~~python
import numpy as np
def softmax(z, T=1.0):
    e = np.exp(np.array(z) / T - max(z) / T)
    return e / e.sum()
teacher = {"cat": 9.0, "lynx": 6.5, "dog": 5.0, "car": 0.5, "truck": 0.0}   # raw scores
for T in (1, 4):
    probs = softmax(list(teacher.values()), T).round(3)
    print(f"T={T}:", dict(zip(teacher, map(float, probs))))
~~~
      ~~~out
T=1: {'cat': 0.908, 'lynx': 0.075, 'dog': 0.017, 'car': 0.0, 'truck': 0.0}
T=4: {'cat': 0.47, 'lynx': 0.252, 'dog': 0.173, 'car': 0.056, 'truck': 0.05}
~~~
      <p>At the normal setting the teacher says "cat, 91%". At temperature 4 you can see that it thinks a lynx or a dog is a closer call than a car or a truck. A tutor who says "mostly a cat, a bit like a lynx, nothing like a truck" teaches more than one who only says "cat". Sometimes called <i>dark knowledge</i>. <i>Where it breaks for LLMs:</i> a hosted API usually hands you text, not the full probability list, so you rarely get this part.</p>`},
    {h:'Distilling a language model: just SFT on the teacher\'s answers', html:R`
      <p>For LLMs, distillation is usually much plainer: have the teacher write complete answers (to prompts you supply, or that it invents), then fine-tune the student on them with ordinary SFT (section 1). It works through a text-only API and is how many small instruction-following models were made. The DeepSeek-R1 report, for example, notes that its reasoning traces were used to teach smaller models. Two consequences to keep in mind: the student inherits the teacher's mistakes and biases and rarely beats it, and the teacher's terms matter, because some model APIs and licences restrict using their outputs to train other models.</p>`},
    {h:'Synthetic data: generate, filter, train', html:R`
      <p><b>Synthetic data</b> is training data written by a model instead of by people, and a good pipeline has three stages. <b>Generate</b>: ask a strong model for prompts and for several candidate answers each. <b>Filter</b>: keep only outputs that pass a check (unit tests or exact match, a judge model with a rubric, format and length rules) and drop duplicates; when the check is a verifier this is called <b>rejection sampling</b>. <b>Train</b>: SFT on the survivors, then evaluate on <i>real</i> held-out data. The middle stage decides whether it works. A toy with a <b>fake</b> teacher (a function that is right 60% of the time; no model is called):</p>
      ~~~python
import random
random.seed(0)
def fake_teacher(a, b):         # a FAKE model: right 60% of the time, otherwise plausibly wrong
    return a * b if random.random() < 0.6 else a * b + random.choice([-10, -1, 1, 10])

prompts = [(random.randint(2, 30), random.randint(2, 30)) for _ in range(1000)]
raw = [(a, b, fake_teacher(a, b)) for a, b in prompts for _ in range(2)]   # generate: 2 tries each
kept = {(a, b, ans) for a, b, ans in raw if ans == a * b}   # filter: verify, and de-duplicate
right = sum(ans == a * b for a, b, ans in raw)
print(f"raw: {len(raw)} rows, {right / len(raw):.0%} correct")
print(f"kept: {len(kept)} rows, all correct; {len(raw) / len(kept):.1f} generations per kept row")
~~~
      ~~~out
raw: 2000 rows, 59% correct
kept: 524 rows, all correct; 3.8 generations per kept row
~~~
      <p>A noisy generator that is 59% correct turns into a clean set of 524 rows, all correct, at about 3.8 generations per kept row. Two points: <b>verification is what makes synthetic data safe to train on</b>, and de-duplication matters, because random prompts repeat (there are only 841 distinct pairs of numbers from 2 to 30) and a duplicate teaches nothing new.</p>
      <div class="ask"><b>Pause</b> Why can a student trained on a verified synthetic set sometimes beat the teacher's <i>average</i> accuracy? <i>Answer: because only the correct samples were kept.</i> The filter, not the teacher, supplies the extra quality. The same is true of best-of-n and RL against a checker (section 3).</div>`},
    {h:'The trap: models eating their own output', html:R`
      <p>Now the danger. Suppose you retrain a model on text written by the previous model, then again on that model's text, and so on. Each generation learns from a <i>finite sample</i>. A rare word or style that happens not to be sampled gets probability zero in the next model, and it can never come back. It is a photocopy of a photocopy: each pass loses the faint details first. Over generations the long tail of rare things vanishes and everything becomes blander. This is the effect studied as <b>model collapse</b>.</p>
      <p>The smallest version of the argument: 100 possible tokens with a long tail of rare ones, each generation fitted to just 300 samples from the previous. Averaged over 50 runs, with pure synthetic data only 13 of the 100 tokens are still possible after 30 generations and the diversity (entropy) has fallen from 5.31 to 3.07 bits. If just 20% of each generation's data is fresh real data, it settles at about 56 tokens and 4.77 bits: not perfect, but no longer collapsing. Try it, and notice that a larger sample per generation slows the loss.</p>`},
    {lab:'collapse'},
    {h:'Using it responsibly', html:R`
      <p>A follow-up study found that collapse happens when each generation's synthetic data <i>replaces</i> the old data, but is avoided when synthetic data <i>accumulates alongside</i> the original real data. How much real data is enough for a given task is not settled, so treat the mix as something to measure.</p>
      <div class="sdeline"><b>As the engineer</b> Distillation pays when you have <i>high volume on a narrow, stable task</i>: a small student serves it at a small fraction of the teacher's price (the break-even sum is in section 7). Check the teacher's terms and licence before building a pipeline on its outputs. Keep your evaluation questions out of the generator's prompts, or synthetic variants of them leak into training and inflate your scores. Judge the student on accuracy on <i>real</i> inputs, not on how closely it agrees with the teacher. Budget by cost per kept row: if the teacher passes the filter with probability <i>p</i>, you pay about 1/<i>p</i> generations per row, so reaching 600 kept rows at 0.002 USD per generation costs about 6 USD with a 20%-correct teacher and 2 USD with a 60%-correct one (the price is an assumption). Measure diversity, vary your prompts, and keep real production data as the fresh share. When you see outputs getting bland and repetitive after you retrain on your own logs, think <b>collapse</b>: mix real data back in.</div>`},
   ],
   terms:[
    ['Teacher / student','The large model being imitated / the small model doing the imitating.'],
    ['Soft label and temperature','The teacher\'s full probability list instead of one answer; temperature flattens it so the small probabilities become visible.'],
    ['Sequence-level distillation','Fine-tune the student with SFT on complete answers written by the teacher.'],
    ['Synthetic data','Training data written by a model rather than by people.'],
    ['Rejection sampling','Generate many candidates and keep only the ones that pass a check.'],
    ['Model collapse','Loss of diversity, especially rare cases, when models keep training on their own output.']],
   takeaways:[
    'A teacher can label unlimited inputs, which is the biggest reason a small student gets close to it on a narrow task.',
    'For LLMs, distillation is mostly SFT on teacher-written answers; the student inherits the teacher\'s mistakes and its terms of use.',
    'The filter makes synthetic data useful: verify, de-duplicate and evaluate on real held-out data.',
    'Retraining only on your own output loses rare cases; accumulate real data instead of replacing it.'],
   links:[['Hinton et al.: Distilling the knowledge in a neural network','https://arxiv.org/abs/1503.02531'],['The Curse of Recursion: training on generated data makes models forget','https://arxiv.org/abs/2305.17493'],['Is model collapse inevitable? Accumulating real and synthetic data','https://arxiv.org/abs/2404.01413']],
   check:[
    ['You need 600 verified training rows. Your teacher passes the filter 20% of the time and a generation costs 0.002 USD. How many generations and what cost? What if a better prompt lifts the pass rate to 60%?', R`<p>At 20%: $600/0.2=3{,}000$ generations, costing $3{,}000\times0.002=6$ USD. At 60%: $600/0.6=1{,}000$ generations, 2 USD. In general you pay about $1/p$ generations per kept row, so improving the pass rate (a better prompt, a stronger teacher, an easier task) cuts the bill. Add the cost of the filter itself if it is a judge model.</p>`],
    ['A team retrains its support bot every week on the previous week\'s bot-written replies, with no new human data. What do you expect over several months, and what is the fix?', R`<p>Gradual collapse: rare question types and unusual phrasings drop out first, answers get blander and more uniform, and mistakes get copied and reinforced. Fix: keep a growing pool of real, human-verified data and train on it plus the synthetic data (accumulate, do not replace), filter the synthetic part with a verifier or reviewer, and track diversity and a fixed real-world evaluation set so decline shows up early.</p>`],
    ['A product lead says "let us distill a big commercial model\'s answers into our open-source model to save money." What do you check before building it?', R`<p>First, the provider's terms and the licence: some forbid using outputs to train competing models. Then whether the task has enough volume and is stable enough for the savings to cover the effort (the break-even sum in section 7). Plan the filter (a verifier or a rubric judge), a real held-out evaluation set that never touched the generator, and a comparison of the student against the teacher on your actual inputs, with cost and latency. Expect the student to approach but rarely exceed the teacher.</p>`]]},

  /* ------------------------------------------------------------------ 7 */
  {id:'decide', title:'Prompt, retrieve or fine-tune? The decision guide',
   hook:'Your boss says: "let us train the model on our documents so it knows our business." Before you open a GPU account, work out whether that sentence even describes the right fix.',
   blocks:[
    {h:'The idea that sounds right and mostly is not', html:R`
      <p>It sounds natural: we have 5,000 pages of company documents, so train the model on them and it will know them. Try it in your head. A model's knowledge is smeared across billions of numbers; a few passes of fine-tuning over your pages do not file facts neatly into drawers. Controlled studies agree. When models are fine-tuned on facts they did not already know, those examples are learned <i>more slowly</i> than ones consistent with what they knew, and once learned they <i>raise</i> the tendency to invent things (Gekhman et al., 2024). When knowledge-injection methods were compared head to head, retrieval consistently beat fine-tuning on raw documents, for facts the model had seen and for brand-new ones (Ovadia et al., 2023).</p>
      <p>And even if a tuned model does recall a fact, you are stuck. You cannot show where it came from. You cannot give different users different permissions. You cannot update the fact without retraining, nor reliably delete it, and you cannot tell a correct recall from a plausible invention. <b>Retrieval</b> has none of those problems: the fact stays in a document store, is placed into the prompt at question time, and can be cited, filtered by permission, edited and removed instantly.</p>
      <p>So the thing fine-tuning is <i>good</i> at is the thing the earlier sections kept saying: <b>behaviour</b>. A consistent format, a house style, the right tool-call syntax, a narrow skill, a shorter prompt, a smaller and cheaper model.</p>
      <div class="analogy"><b>Picture it</b>A new employee. A training course teaches them how we write reports and talk to customers (fine-tuning). The handbook on their desk holds this week's refund policy (retrieval). You would never try to teach them this week's policy only through the course, since it will be out of date by Friday. <i>Where it breaks:</i> a person looks things up on their own; a model only "consults the handbook" if your application puts the right page in front of it, every single time.</div>
      <div class="ask"><b>Pause</b> Which lever for each? (a) "Always answer as a patient support agent, in our house tone." (b) "Answer from the returns policy PDF that changed last Tuesday." <i>Answer: (a) behaviour, so prompt first, tuning if the prompt cannot hold it. (b) knowledge, so retrieval.</i> Most real products need both, for different parts of the job.</div>`},
    {h:'Three levers, and what each one changes', html:R`
      <table>
        <tr><th></th><th>Prompting</th><th>Retrieval (RAG)</th><th>Fine-tuning (SFT, LoRA, DPO, RL)</th></tr>
        <tr><td><b>Changes</b></td><td>the instructions and examples in the input</td><td>the facts supplied in the input</td><td>the weights, i.e. default behaviour</td></tr>
        <tr><td><b>Time to change</b></td><td>seconds</td><td>minutes (re-index a document)</td><td>hours to days</td></tr>
        <tr><td><b>Data needed</b></td><td>a few examples</td><td>your documents</td><td>hundreds to thousands of good examples</td></tr>
        <tr><td><b>Cost shape</b></td><td>long prompts cost tokens on every call</td><td>a retrieval step plus a longer prompt</td><td>one-off training; shorter prompts and smaller models can cut per-call cost</td></tr>
        <tr><td><b>Typical failure</b></td><td>flaky on edge cases; the prompt grows unwieldy</td><td>fetches the wrong passage, or the model misreads it</td><td>learns style but not facts; regressions elsewhere; stale when the base model changes</td></tr>
      </table>
      <p>They combine. A common production shape is a small tuned model for format and tone, called with retrieved documents and a short prompt.</p>`},
    {h:'A decision guide you can reuse', html:R`
      <table>
        <tr><th>What you are seeing</th><th>Reach for</th><th>Why</th></tr>
        <tr><td>It does not know our facts, they change often, or users need citations</td><td><b>Retrieval</b></td><td>facts live in documents you can update, cite, permission and delete</td></tr>
        <tr><td>It knows enough but format, tone or steps vary run to run</td><td><b>Prompting first</b> (clear instructions, a few examples, a schema or structured output); then SFT if still inconsistent</td><td>cheapest to try and to revert</td></tr>
        <tr><td>Strict, consistent output on a narrow task at high volume, or the prompt has grown huge</td><td><b>SFT a small model</b> with LoRA or QLoRA</td><td>behaviour moves into the weights: shorter prompt, cheaper and faster per call</td></tr>
        <tr><td>Tone or safety trade-offs that rules cannot capture, and you have good preference pairs</td><td><b>DPO</b> (or another preference method)</td><td>cheap, stable polish from ranked examples</td></tr>
        <tr><td>Hard multi-step problems with a checkable answer</td><td>a <b>reasoning model</b>, best-of-n with a checker, or RL with verifiable rewards if you train</td><td>more thinking and a reliable check beat a bigger prompt</td></tr>
        <tr><td>Retrieval keeps returning the wrong passages</td><td><b>Fix retrieval</b>: chunking, ranking, a tuned embedding model or re-ranker</td><td>the generator is rarely the weak link</td></tr>
        <tr><td>It does not fit the hardware or the budget</td><td><b>Quantize</b>, or distil into a smaller model</td><td>same behaviour, fewer bytes</td></tr>
        <tr><td>You cannot tell whether a change helped</td><td><b>Build the evaluation set first</b></td><td>nothing else here is safe without it</td></tr>
      </table>
      <p>Read it as an <b>order of attempts</b>. Step 0 is measuring: 100 or more real cases with a scoring rule. Then prompt, then retrieve if facts are missing, then fine-tune when behaviour, cost or speed demands it, and preference tuning or RL last, for tone, safety or checkable reasoning. Prompting and retrieval are cheap to try and to undo; fine-tuning is where being wrong is most expensive, so it should be justified by a <i>measured</i> gap that a good prompt did not close. Tick what is true for a project below and see the suggested order.</p>`},
    {lab:'decide'},
    {kind:'example', h:'Does it pay for itself? The break-even sum', html:R`
      <p>Take a narrow task at volume, such as ticket classification. Option A: a large model with a long prompt (instructions plus a dozen examples, 1,800 tokens in, 60 out). Option B: a small tuned model with a short prompt (200 tokens in). The prices below are <b>assumptions for the arithmetic</b>; put in your provider's current prices and your measured token counts.</p>
      ~~~python
def cost(tokens_in, tokens_out, price_in, price_out):    # prices: USD per million tokens
    return (tokens_in * price_in + tokens_out * price_out) / 1e6

# ASSUMED prices. A large model with a long prompt (instructions + a dozen examples):
big = cost(1800, 60, 3.00, 15.00)
# A small tuned model with a short prompt:
small = cost(200, 60, 0.20, 0.60)
one_off = 400.0              # labelling + GPU hours + evaluation work (assumed)
print(f"per request: big {big:.5f}  small {small:.5f}  saving {big - small:.5f}")
print(f"break-even after {one_off / (big - small):,.0f} requests")
for per_day in (500, 5_000, 50_000):
    print(f"  {per_day:>6,} requests/day -> {one_off / (big - small) / per_day:6.1f} days")
~~~
      ~~~out
per request: big 0.00630  small 0.00008  saving 0.00622
break-even after 64,267 requests
     500 requests/day ->  128.5 days
   5,000 requests/day ->   12.9 days
  50,000 requests/day ->    1.3 days
~~~
      <p>The one-off cost is repaid after about 64,000 requests: 129 days at 500 requests a day, 13 at 5,000, about one day at 50,000. At low volume the same sum says <i>do not fine-tune for cost</i>; at high volume with a stable task it says the opposite. Add the hidden costs: maintaining the model, re-tuning when the task or base model changes, and keeping the evaluation set alive.</p>
      <div class="ask"><b>Pause</b> The sum assumes the tuned small model is as accurate as the big prompted one. What if it is not? <i>Answer: the saving is fiction until you measure accuracy on the same held-out examples</i> (section 8 shows how).</div>`},
    {h:'Watch-outs', html:R`
      <ul>
        <li><b>Regressions.</b> Tuning can quietly damage abilities you did not test: other languages, refusals, tool use. Keep a small general test set beside the task set and compare against the base model on both.</li>
        <li><b>Noisy small tests.</b> With 100 examples a measured accuracy wobbles by several points either way. Compare systems on the <i>same</i> examples (next section).</li>
        <li><b>Privacy.</b> Models can memorise training data. Never tune on something one user must not see in another's session; use retrieval with access control for that.</li>
        <li><b>Tune the finder, not only the writer.</b> When RAG fails, it is usually retrieval. Fine-tuning an embedding model or re-ranker on your own query–document pairs is often a better first investment than tuning the language model.</li>
        <li><b>A heavier tool exists.</b> If you need a model fluent in a new language or a vast specialist corpus, that is <i>continued pretraining</i>, a different and much bigger job than anything here.</li>
      </ul>
      <div class="sdeline"><b>As the engineer</b> The fastest way to look senior in this area is to ask "what is the measured gap, and what is the cheapest lever that closes it?" before anyone proposes training. Pin the base model, chat template and adapter versions; store the data hash and eval scores; and plan for the day the provider retires the base model you tuned on (hosted fine-tuning is convenient but ties you to one provider's models and prices, so keep your training data and scripts portable). When you see a tuned model answer confidently with stale facts, think <b>knowledge in weights</b>; when you see RAG answers that ignore the retrieved text, think prompt and context order, not training; when the bill is dominated by a huge repeated prompt, think <b>tuning or caching</b>.</div>`},
   ],
   terms:[
    ['Prompting','Steering behaviour with instructions and examples placed in the model\'s input.'],
    ['RAG (retrieval-augmented generation)','Fetch relevant documents at question time and put them in the prompt.'],
    ['Fine-tuning','Changing the weights with further training on your data.'],
    ['Knowledge injection','Trying to teach a model new facts; retrieval is the dependable route, not weights.'],
    ['Break-even','The number of requests at which the one-off training cost is repaid by lower cost per request.'],
    ['Regression','A drop in quality on something that used to work.']],
   takeaways:[
    'Fine-tuning is a poor and risky way to add facts; retrieval is the dependable way to supply private, current or citable knowledge.',
    'Fine-tune for behaviour: stable format and style, narrow skills, shorter prompts, smaller and cheaper models.',
    'Measure first, then prompt, then retrieve, then fine-tune; preference tuning and RL come last and need good evaluation.',
    'Check break-even and maintenance cost: tuning pays off only with enough volume and a stable task.'],
   links:[['Gekhman et al.: Does fine-tuning on new knowledge encourage hallucinations?','https://arxiv.org/abs/2405.05904'],['Ovadia et al.: Fine-tuning or retrieval? Comparing knowledge injection in LLMs','https://arxiv.org/abs/2312.05934'],['Hugging Face LLM Course','https://huggingface.co/learn/llm-course']],
   check:[
    ['A customer-support bot must answer from policy documents that change weekly and show which passage it used. Prompt, retrieval or fine-tune?', R`<p><b>Retrieval.</b> The need is current, citable knowledge. Re-indexing a changed document takes minutes and the answer can quote the retrieved passage; fine-tuned weights go stale, cannot cite and may confidently invent the new policy. A short prompt handles tone. Prompting alone cannot hold hundreds of pages, and fine-tuning is the wrong tool for the facts.</p>`],
    ['You must extract fields from invoices into a strict JSON schema, a million documents a day. A large prompted model works but costs a lot. You have 2,000 labelled invoices. What next?', R`<p>This is a behaviour-and-cost problem with enough data and volume. Build the held-out evaluation set first, record the prompted baseline's accuracy, cost and latency, then SFT a small model with LoRA or QLoRA on the 2,000 examples and compare on the same held-out set, including the break-even sum. Keep schema validation and a fallback to the large model for low-confidence cases, and check regressions on unusual invoice layouts.</p>`],
    ['"Fine-tune on our documents so the model knows them." Even if the tuned model does seem to recall some facts, give three reasons retrieval is the better plan.', R`<p>(1) No provenance: you cannot show which source an answer came from, so you cannot tell a real recall from a plausible invention. (2) No access control: knowledge in the weights is visible to every user. (3) Updates and deletions need retraining, while a retrieved document can be edited or removed instantly. Also: new facts are learned slowly and can raise the hallucination rate.</p>`]]},

  /* ------------------------------------------------------------------ 8 */
  {id:'together', title:'Putting it together: what to take into the build',
   hook:'You now own seven tools. The skill is not knowing them; it is knowing which to reach for first, in what order, and how to tell that it worked.',
   blocks:[
    {h:'One walk-through: a ticket classifier', html:R`
      <p>Say you must route support tickets into one of 20 categories. Here is the sensible path, and every step is something from the earlier sections.</p>
      <ol>
        <li><b>Measure first.</b> Collect real tickets, split off 100 as a held-out set you will never train or prompt-tune on, and write the scoring rule (exact category match).</li>
        <li><b>Prompt baseline.</b> The best few-shot prompt you can write. Record accuracy, tokens per request, cost per thousand requests and median and slow-tail latency.</li>
        <li><b>Is the gap about knowledge or behaviour?</b> Mistakes caused by missing facts point to retrieval; mistakes of consistency or format point to tuning.</li>
        <li><b>QLoRA a small open model</b> on 500 to 2,000 labelled tickets: 4-bit base, adapter rank 16, all linear layers, learning rate around $2\times10^{-4}$, one to three epochs, loss on the replies only, the model's own chat template.</li>
        <li><b>Score the tuned model on the same 100</b> and compare properly, below.</li>
        <li><b>Check regressions</b> on a few unrelated prompts, then do the break-even sum.</li>
        <li><b>Serve it:</b> merged for zero extra delay, or as an adapter on a shared base, possibly quantized.</li>
      </ol>
      <p>Step 5 deserves care, because 100 examples is a small test. Instead of comparing two accuracies, compare the systems <i>example by example</i>. The "interval" below comes from resampling the 100 examples many times to see how much the average wobbles (simulated results here; in the project they come from your runs):</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
n = 100                                   # 100 held-out examples; 1 = the system got it right
hard = rng.random(n)                      # (simulated here; in the project these come from your runs)
prompted = (rng.random(n) > 0.45 * hard + 0.10).astype(int)
tuned    = (rng.random(n) > 0.30 * hard + 0.02).astype(int)

def interval(x, reps=10_000):             # bootstrap: resample the examples, see how the average moves
    return np.percentile(x[rng.integers(0, len(x), (reps, len(x)))].mean(1), [2.5, 97.5])
for name, r in (("prompted", prompted), ("tuned", tuned)):
    print(f"{name:>8}: {r.mean():.2f}  range {interval(r).round(2)}")
d = tuned - prompted                      # compare on the SAME examples
print(f"paired difference {d.mean():+.2f}  range {interval(d).round(2)}")
print(f"only tuned right: {(d == 1).sum()}, only prompted right: {(d == -1).sum()}")
~~~
      ~~~out
prompted: 0.71  range [0.62 0.8 ]
   tuned: 0.85  range [0.78 0.92]
paired difference +0.14  range [0.02 0.25]
only tuned right: 25, only prompted right: 11
~~~
      <p>The two accuracy ranges overlap (0.62 to 0.80 against 0.78 to 0.92), which looks inconclusive. But the paired view is sharper: the tuned model got 25 examples right that the prompt missed, and the reverse happened 11 times, a difference of +0.14 whose range (+0.02 to +0.25) stays above zero. Positive, but wide: if the decision is expensive, collect more held-out examples.</p>
      <div class="ask"><b>Pause</b> The tuned model scores 78% against 74% for the prompt, at a tenth of the cost, on 100 examples. Ship it? <i>Answer: probably yes, with eyes open.</i> Four points is inside the noise, so you cannot claim it is <i>better</i>; but if the paired difference is not negative, regressions look fine and the cost saving is large, "equally good and much cheaper" is exactly the win this method promises.</div>`},
    {h:'Symptom → likely cause → first move', html:R`
      <table>
        <tr><th>You see in production</th><th>Think</th><th>First move</th></tr>
        <tr><td>Right answers, but the format drifts</td><td>behaviour not locked in</td><td>structured outputs and examples; then SFT</td></tr>
        <tr><td>Wrong or out-of-date facts</td><td>knowledge not in context</td><td>retrieval; fix chunking and ranking</td></tr>
        <tr><td>Reply never stops, or echoes role tags</td><td>chat template or end-marker mismatch</td><td>render training and serving prompts and diff them</td></tr>
        <tr><td>Answers got longer and more flattering after an update</td><td>length bias from preference tuning</td><td>blind pairwise tests; track length; adjust the leash or the pairs</td></tr>
        <tr><td>Fine on benchmarks, worse on your long documents or language after quantizing</td><td>quantization or calibration mismatch</td><td>evaluate on your data; try 8-bit, smaller groups, better calibration</td></tr>
        <tr><td>Reasoning model slow and expensive on simple jobs</td><td>thinking tokens on easy tasks</td><td>route easy tasks to a cheaper model; cap the budget</td></tr>
        <tr><td>Passes your tests, fails real users</td><td>gamed or thin verifier</td><td>hidden tests; sandbox; wider cases</td></tr>
        <tr><td>Out of memory under load, not at startup</td><td>KV cache growth</td><td>limit concurrency or context; quantize the cache</td></tr>
        <tr><td>Tuned model worse at unrelated tasks</td><td>forgetting</td><td>mix in general data; fewer epochs; LoRA; keep a regression set</td></tr>
        <tr><td>Outputs getting bland after retraining on your own logs</td><td>collapse</td><td>mix real data back in; filter synthetic data</td></tr>
      </table>`},
    {h:'What is still not known', html:R`
      <p>Honesty about the edges will serve you better than confidence. Researchers still debate whether RL with verifiable rewards teaches genuinely new strategies or mostly sharpens what the base model could already do. Why such small low-rank changes capture most of what a task needs is only partly understood. There is no theory for the best leash length β, how much real data prevents collapse, or exactly how much quantization hurts rare abilities; these are tuned by measurement. The consistent lesson: <b>measure on your own task</b>. You do not need to implement PPO or write a quantizer. You do need to know which lever fits which problem, what each costs, and how to tell it worked.</p>`},
   ],
   terms:[
    ['Held-out set','Examples never used for training or prompt tuning, kept only for measuring.'],
    ['Baseline','The simple, cheap system (here, a good prompt) that any fancier option must beat.'],
    ['Paired comparison','Comparing two systems on the same examples, so the difference is not blurred by which examples were hard.'],
    ['Bootstrap interval','A range from resampling your examples many times, showing how much the measured score might wobble.']],
   takeaways:[
    'Start with measurement and a prompt baseline; escalate only against a measured gap, and in the order prompt, retrieve, fine-tune, preference or RL.',
    'Compare systems on the same examples; with 100 test cases, a paired difference with an interval is the figure to trust.',
    'Most production failures map to a known cause: templates, length bias, quantization mismatch, a thin verifier, KV cache, forgetting or collapse.',
    'Know the levers and their costs; you do not need to implement them.'],
   links:[['Hugging Face LLM Course','https://huggingface.co/learn/llm-course'],['TRL documentation (SFT, DPO, GRPO trainers)','https://huggingface.co/docs/trl/index'],['Nathan Lambert: RLHF Book','https://rlhfbook.com/']],
   check:[
    ['Leadership wants an HR-policy chat widget and has asked you to "fine-tune a model on our handbook". Outline your plan in order.', R`<p>Build a small evaluation set of real HR questions with correct answers and citations. Baseline: a good prompt with retrieval over the handbook (facts come from documents). Measure accuracy, citation correctness, cost and latency. If the gap is about tone or format rather than facts, add examples or a light SFT or DPO stage for style; if retrieval returns wrong passages, fix chunking and ranking first. Propose fine-tuning for facts only if you can show a measured gap that nothing else closes, and say why it would be worse (stale, uncitable, no access control).</p>`],
    ['Your tuned small model scores 0.78 against 0.74 for the prompt on 100 held-out tickets, at about a tenth of the cost. Describe how you decide.', R`<p>The four-point gap is within the noise of 100 examples, so do not claim it is better. Compute the paired difference with an interval, check that regression prompts look fine, and gather more held-out examples if the decision is large. If the paired difference is not negative and the cost saving is large, "equally good, much cheaper" is a sound reason to ship, together with monitoring and a fallback to the big model for uncertain cases.</p>`],
    ['The provider announces it will retire the base model your adapters were trained on. What should you already have saved, and what do you do?', R`<p>The training data (and its version or hash), the held-out and regression evaluation sets, the training scripts and settings, the chat template and the old scores. Then re-run the same recipe on the new base model and compare the result against the old system on the same evaluation set before switching. Adapters are tied to the exact base they were trained on, so they cannot simply be moved over.</p>`]]},
  ],
  next: R`<p><b>Project: tune a small open model on one narrow task and compare it with a prompted baseline.</b> You finish with a short table of accuracy, cost and speed for both, and a decision.</p>
    <ol>
      <li><b>Pick a narrow task with clear right answers.</b> Sorting support tickets into a fixed list of categories is ideal. Decide the list of labels and the output format (one label, or strict JSON) before anything else.</li>
      <li><b>Split your data first.</b> 500 to 2,000 examples to train on, plus 100 examples you never train or prompt-tune on, plus about 20 unrelated prompts (other topics, another language) to spot regressions. Remove duplicates and anything that appears in two splits.</li>
      <li><b>Score a few-shot prompt baseline</b> on the 100: write the best prompt you can (instructions, the label list, 5 to 10 examples, a fixed output format), then record accuracy, tokens per request, cost per 1,000 requests (use your provider's current prices) and typical and slow-tail latency.</li>
      <li><b>QLoRA-tune a small open model</b> using Unsloth or TRL on a free GPU notebook. A 1B to 8B instruct model, a 4-bit base, adapter rank 16, all linear layers, learning rate about $2\times10^{-4}$, one to three epochs, loss on the replies only, and the model's own chat template. Use the memory lab ideas to check it fits, and watch training against validation loss: if training loss keeps falling while validation loss rises, stop earlier or add data.</li>
      <li><b>Score the tuned model on the same 100</b>, with a short prompt this time, and record the same cost and speed numbers. Also look at the 20 unrelated prompts by eye.</li>
      <li><b>Compare example by example</b> as in section 8, fill the table below, and write one paragraph: what improved, what got worse, where the break-even is, and whether you would ship it.</li>
      <li><b>Stretch ideas.</b> Merge the adapter and export a 4-bit GGUF to run locally and add its speed and quality to the table; or add a DPO pass using pairs built from the tuned model's mistakes; or try choosing the few-shot examples by similarity to each ticket, which is often a surprisingly strong baseline.</li>
    </ol>
    <table>
      <tr><th>System</th><th>Accuracy (with range)</th><th>Tokens per request</th><th>Cost per 1,000 requests</th><th>Typical / slow-tail latency</th></tr>
      <tr><td>Few-shot prompt, large model</td><td>…</td><td>…</td><td>…</td><td>…</td></tr>
      <tr><td>QLoRA-tuned small model</td><td>…</td><td>…</td><td>…</td><td>…</td></tr>
    </table>
    <p><b>Done when</b> the table holds measured numbers on the same 100 held-out examples, the paired difference has a range, the unrelated prompts have been checked, and you can state the volume at which the tuned model becomes cheaper overall. If the tuned model does not beat a well-written prompt, that is a valid result: you have measured that fine-tuning was not needed.</p>`
};
