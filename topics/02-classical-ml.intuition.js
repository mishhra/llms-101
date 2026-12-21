// Topic 2 — Classical machine learning (Intuition).
import D from './02-classical-ml.js';
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

const rng=seed=>{let s=(seed>>>0)||1;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}};
const gauss=r=>Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r());
const shuffle=(n,r)=>{const a=[...Array(n).keys()];for(let i=n-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};

/* ------------------------------------------------------------------ new narrative labs */
const L={

crowd:{html:`<div class="lab"><h3>Lab · Guessing the jar: a crowd that shares a mistake</h3><p class="hint">The jar really holds <b>100</b> jelly beans and every guesser is off by about ±20. <b>Top strip:</b> 400 different people, one guess each. <b>Bottom strip:</b> 400 different crowds, each dot is one crowd's <i>average</i>. Grow the crowd and the bottom strip tightens around 100 — unless the guessers copy each other (they were all shown the same misleading photo). Then part of the mistake is shared, and no crowd size can average it away.</p><canvas></canvas><div class="ctl">${slider('n','people in each crowd',1,200,1,30)}${slider('r','how much they copy each other',0,.95,.05,0)}<button class="ghost" id="again">New crowds</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,270),T=400,M=200;let seed=1,sh,ow;
 const gen=()=>{const r=rng(seed*977+3);sh=Array.from({length:T},()=>gauss(r));ow=Array.from({length:T},()=>Array.from({length:M},()=>gauss(r)))};
 const px=v=>40+(Math.max(40,Math.min(160,v))-40)/120*680;
 function strip(x,vals,y0,color,label,c){
  vals.forEach((v,t)=>{const j=((t*7919)%97)/97;dot(x,px(v),y0+(j-.5)*58,2.6,alpha(color,.55))});
  const sd=Math.sqrt(vals.reduce((s,v)=>s+(v-100)**2,0)/vals.length);
  line(x,px(100-sd),y0+40,px(100+sd),y0+40,color,3);txt(x,label,42,y0-38,color,'bold 12px sans-serif');
  return sd}
 function draw(){const c=col(),n=val(root,'n'),rho=val(root,'r');x.clearRect(0,0,x.W,x.H);
  const a=Math.sqrt(rho),b=Math.sqrt(1-rho),one=[],avg=[];
  for(let t=0;t<T;t++){one.push(100+20*(a*sh[t]+b*ow[t][0]));let s=0;for(let i=0;i<n;i++)s+=ow[t][i];avg.push(100+20*(a*sh[t]+b*s/n))}
  line(x,40,235,720,235,c.axis);for(let v=40;v<=160;v+=20){line(x,px(v),235,px(v),240,c.axis);txt(x,v+'',px(v)-9,254,c.mut,'11px sans-serif')}
  line(x,px(100),24,px(100),235,c.txt,1.5,[5,5]);txt(x,'true count: 100',px(100)+6,22,c.txt,'11px sans-serif');
  const s1=strip(x,one,75,c.mut,'one person, one guess',c),s2=strip(x,avg,170,c.acc,'the average of a whole crowd',c);
  read(root,`<span>one person typically misses by ±${s1.toFixed(1)}</span><span class="c-acc">a crowd of ${n} misses by ±${s2.toFixed(1)}</span><span>if nobody copied: 20/√${n} = ${(20/Math.sqrt(n)).toFixed(1)}</span><span class="c-red">shared-mistake floor: 20·√${rho.toFixed(2)} = ${(20*a).toFixed(1)}</span>`)}
 bind(root,draw);root.querySelector('#again').onclick=()=>{seed++;gen();draw()};gen();reg(draw);draw()}},

fraudgrid:{html:`<div class="lab"><h3>Lab · 1,000 payments: who raised the alarm?</h3><p class="hint">Every dot is one payment. <b class="c-org">Orange</b> = really fraud, grey = honest. A <b>ring</b> means your model flagged it. Build a model with the sliders and compare three different questions: how many calls were right (accuracy), how many rings were real fraud (precision), how much of the fraud got a ring (recall). Start with the button “Flag nothing”.</p><canvas></canvas><div class="ctl">${slider('f','share of payments that are fraud %',1,20,1,2)}${slider('c','fraud the model catches %',0,100,5,80)}${slider('a','honest payments it flags by mistake %',0,30,.5,5)}<button class="ghost" id="none">Flag nothing</button><button class="ghost" id="ok">Catches 80%, 5% false alarms</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,760,340),N=1000,r=rng(11),pf=shuffle(N,r),ph=shuffle(N,r);
 const set=(id,v)=>{root.querySelector('#'+id).value=v;root.querySelector('#'+id+'v').textContent=(+v).toFixed(2).replace(/\.?0+$/,'')};
 function draw(){const c=col(),fr=val(root,'f')/100,cr=val(root,'c')/100,fa=val(root,'a')/100;x.clearRect(0,0,x.W,x.H);
  const F=Math.round(N*fr),TP=Math.round(F*cr),FP=Math.round((N-F)*fa),isF=new Set(pf.slice(0,F)),caught=new Set(pf.slice(0,TP));
  const flagged=new Set(caught);let k=0;for(const i of ph){if(k>=FP)break;if(!isF.has(i)){flagged.add(i);k++}}
  for(let i=0;i<N;i++){const cx=38+(i%50)*14,cy=20+Math.floor(i/50)*14;
   if(isF.has(i))dot(x,cx,cy,4.6,c.org);else dot(x,cx,cy,3.6,alpha(c.mut,.45));
   if(flagged.has(i)){x.beginPath();x.arc(cx,cy,6.6,0,7);x.strokeStyle=c.acc;x.lineWidth=2;x.stroke()}}
  dot(x,40,320,4.6,c.org);txt(x,'really fraud',52,324,c.mut,'12px sans-serif');dot(x,170,320,3.6,alpha(c.mut,.45));txt(x,'honest',181,324,c.mut,'12px sans-serif');
  x.beginPath();x.arc(262,320,6.6,0,7);x.strokeStyle=c.acc;x.lineWidth=2;x.stroke();txt(x,'flagged by the model',276,324,c.mut,'12px sans-serif');
  const nf=flagged.size,right=N-F-(nf-TP)+TP,pc=v=>(v*100).toFixed(1)+'%';
  read(root,`<span class="c-acc">accuracy: ${right} of ${N} calls right = ${pc(right/N)}</span><span class="c-red">precision: ${TP} of the ${nf} rings are fraud = ${nf?pc(TP/nf):'n/a — nothing flagged'}</span><span class="c-grn">recall: ${TP} of ${F} frauds caught = ${pc(TP/F)}</span><span>“flag nothing” would score ${pc((N-F)/N)} accuracy</span>`)}
 bind(root,draw);root.querySelector('#none').onclick=()=>{set('c',0);set('a',0);draw()};root.querySelector('#ok').onclick=()=>{set('f',2);set('c',80);set('a',5);draw()};reg(draw);draw()}}

};

/* ------------------------------------------------------------------ 0 */
const S0={id:'map',title:'The map: teaching a machine by example',
 hook:'You need a spam filter, and you already have 10,000 old emails that people sorted by hand. Could you ever write down the rules for “spam”? What if you did not have to?',
 blocks:[
  {h:'Rules versus examples', html:R`
    <p>The simplest thing is to write rules: <i>if the email says “free money”, it is spam.</i> That works for a day. Then spammers write “fr33 m0ney”, and your colleague’s real email about a “free lunch” lands in the bin. Every patch opens two new holes. You are playing whack-a-mole against the world.</p>
    <p>So flip the problem. You have thousands of emails with the right answer attached. Hand them to a program and let <i>it</i> find the rules. That flip is <b>machine learning</b>: you supply examples and answers, the machine supplies the rule. Nobody can write down the rule that tells a cat from a dog pixel by pixel, but with enough labelled photos a program finds one that works.</p>
    <p>The vocabulary is small, and it is exactly the vocabulary used for the biggest language models, so get it into your fingers now.</p>
    <table><tr><th>word</th><th>plain meaning</th><th>in the spam filter</th></tr>
    <tr><td><b>example</b> (row)</td><td>one thing the model learns from or is asked about</td><td>one email</td></tr>
    <tr><td><b>features</b></td><td>the numbers that describe an example</td><td>how many links, how many “!”, was the sender known</td></tr>
    <tr><td><b>label</b></td><td>the right answer we want predicted</td><td>spam / not spam</td></tr>
    <tr><td><b>model</b></td><td>a machine with adjustable dials that turns features into a prediction</td><td>“weigh the features, add up, decide”</td></tr>
    <tr><td><b>parameters</b></td><td>the dials themselves</td><td>how much each feature counts</td></tr>
    <tr><td><b>training</b></td><td>twisting the dials until the known answers come out right</td><td>run through the 10,000 emails</td></tr>
    <tr><td><b>hyper-parameter</b></td><td>a setting for the twisting that you choose <i>before</i> training</td><td>how many dials the model gets</td></tr>
    <tr><td><b>inference</b></td><td>using the trained model on something new</td><td>an email just arrived</td></tr></table>
    <div class="analogy"><b>Picture it</b> a mixing desk with a thousand knobs, and a recording whose correct sound you know. Training is twiddling knobs until the output matches. The picture breaks in one place: a real model has thousands to billions of knobs, and no human ever touches one.</div>
    <div class="sdeline"><b>As the engineer</b> Training is the expensive, occasional job; inference is the thing you pay for on every request. Hyper-parameters are where your judgement lives, and also where you can fool yourself, which is the story of sections 1 and 2.</div>`},
  {h:'Four ways to learn', html:R`
    <p>The first question about any problem is: <b>do I have the right answers for my examples?</b></p>
    <ul><li><b>With an answer key (supervised).</b> Each example comes with its label. Predicting a number (a price, minutes of delay) is <b>regression</b>; predicting a category (spam or not, which digit) is <b>classification</b>. A classifier usually outputs a probability, and you decide where to draw the line (section 6).</li>
    <li><b>Without answers (unsupervised).</b> A box of unlabelled photos and the request “sort them into piles that feel alike”. Groups, odd ones out, compression (section 5).</li>
    <li><b>Answers cut from the data itself (self-supervised).</b> Take any text, cover one word, guess it, check against the page. The label is free because it was already there.</li>
    <li><b>Treats after the fact (reinforcement).</b> No answer key; you only get a reward after a sequence of actions, like training a dog.</li></ul>
    <div class="ask"><b>Pause</b> A chatbot is trained to predict the next word of a billion web pages. Which kind of learning is that?</div>
    <p>Self-supervised. The “answer” (the next word) sits right there in the text, so no human had to label anything, which is why it could scale to the whole internet. Afterwards come two more stages: <i>supervised</i> fine-tuning on human-written question→answer pairs, and reward-style tuning on which answers people preferred.</p>
    <div class="sdeline"><b>As the engineer</b> When someone says “let’s fine-tune on our data”, ask <i>“what is the label?”</i> Raw documents give you self-supervised training; if you want the model to behave in a specific way you need (prompt, good answer) pairs, and producing those is usually the real cost.</div>`},
  {h:'Every project walks the same eight steps', html:R`
    <p>Whatever the algorithm, the project has one shape. The order matters, because most disasters come from skipping a step or doing two of them backwards.</p>
    <div class="flow"><div class="st"><b>1 · Frame</b><small>what is predicted, and what is a good score?</small></div><i>→</i><div class="st"><b>2 · Split</b><small>lock a test set away first</small></div><i>→</i><div class="st"><b>3 · Baseline</b><small>a dumb model sets the bar</small></div><i>→</i><div class="st"><b>4 · Features</b><small>turn raw data into useful numbers</small></div></div>
    <div class="flow"><div class="st"><b>5 · Train</b><small>twist the dials</small></div><i>→</i><div class="st"><b>6 · Validate</b><small>score on data it has not seen</small></div><i>→</i><div class="st"><b>7 · Diagnose</b><small>read the errors, go back to 4 or 5</small></div><i>↺</i><div class="st"><b>8 · Test once</b><small>the final, honest number</small></div></div>
    <p>The rest of this page is those steps told as stories. Sections 1–2 are about steps 2 and 6: how not to fool yourself. Sections 3–4 are the first two real model families (a line, and trees). Section 5 is learning without answers. Section 6 is step 1 in disguise, because choosing a metric means deciding what a mistake costs. Section 7 is diagnosis, section 8 is features and what to carry into LLM work.</p>
    <div class="ask"><b>Pause</b> What is the first number you should write down on a new project?</div>
    <p>The baseline: the score of the dumbest thing that could possibly work. Without it, “82%” means nothing.</p>
    <div class="sdeline"><b>As the engineer</b> This is also the loop for LLM apps, with different names: write the task and the score, build an eval set you will not tune against, try the plain prompt first, improve, read the failures, ship. People who skip straight to “which model is best?” are skipping steps 1–3.</div>`}],
 terms:[
  ['Features / label','The numbers describing an example / the right answer you want predicted.'],
  ['Parameters','The dials inside the model that training adjusts.'],
  ['Hyper-parameter','A choice you make before training (how complex, how strongly to restrain it).'],
  ['Inference','Using the finished model on new input.'],
  ['Self-supervised','Learning where the answer is cut out of the data itself, like hiding a word.']],
 takeaways:[
  'Machine learning swaps “write the rules” for “show examples with answers and let the machine find the rules”.',
  'Ask first whether you have answers: with them it is supervised, without them it is structure-finding, and cut-out answers (the next word) are self-supervised.',
  'The project loop is always frame, split, baseline, features, train, validate, diagnose, test once. Order matters.'],
 links:[['MLU-Explain — interactive visual essays on core ML ideas','https://mlu-explain.github.io/'],['Google — Machine Learning Crash Course','https://developers.google.com/machine-learning/crash-course'],['Karpathy — A Recipe for Training Neural Networks','http://karpathy.github.io/2019/04/25/recipe/']],
 check:[
  ['Your team has 50,000 past support tickets (customer question plus the full conversation) but no record of which replies were good. What kind of learning can you do right now, and what extra data would you need to train a model to write <i>good</i> replies?', R`<p>With only the text you can do self-supervised learning (predict the next word of tickets), which teaches style and vocabulary but not quality. To teach “good”, you need labels: pairs of (question, reply) marked as good or ranked against each other, ideally by people who know the product. Producing those answers is the expensive part, so decide that before promising a fine-tune.</p>`],
  ['A colleague wants 400 hand-written if-statements for fraud instead of ML. Name one situation where the rules win and one where examples win.', R`<p>Rules win when the rule is known, exact and must be auditable: “reject any payment to an account on the sanctions list”, “transactions over the legal limit need approval”. Examples win when the pattern is fuzzy and keeps changing: which combination of amount, time, device and history looks like a fraud ring. In practice systems use both: rules for the hard lines, a model for the grey zone.</p>`],
  ['One model scores 73% on a task where “always answer the most common class” scores 53%. Another team reports 99% on a task where careful humans reach 85%. How do you react to each?', R`<p>The first is real but modest: the model adds about 20 points over doing nothing, and that gap is its true value. The second is a red flag, not a victory: results far better than people usually mean something leaked (a feature that contains the answer, test rows that were also in training) until proven otherwise. Look for the leak before you celebrate.</p>`]]};

/* ------------------------------------------------------------------ 1 */
const S1={id:'honest',title:'A score you can believe',
 hook:'A student scores 100% on an exam. Did they learn the subject, or find last year’s paper? From the score alone you cannot tell. Everything in this section is about telling the difference.',
 blocks:[
  {h:'The student who memorised the answer key', html:R`
    <p>Give a model enough dials and it can bend itself through every single training example, <i>noise included</i>. Try it: take 20 points from a gentle wave plus some measurement noise, and fit curves with more and more flexibility (a “degree-d” curve has d+1 dials). Score each curve twice: on the 20 points it trained on, and on 20 fresh points from the same world. The noise puts an unbeatable floor of 0.09 under the error.</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(0)
def make(n):
    x = rng.uniform(0, 1, n)
    return x, np.sin(2*np.pi*x) + rng.normal(0, 0.3, n)
x_tr, y_tr = make(20); x_va, y_va = make(20)
for d in [1, 3, 15]:
    c = np.polyfit(x_tr, y_tr, d)
    mse = lambda x, y: np.mean((np.polyval(c, x) - y)**2)
    print(f"degree {d:>2}: train {mse(x_tr,y_tr):.3f}  validation {mse(x_va,y_va):.3f}")
~~~
    ~~~out
degree  1: train 0.332  validation 0.348
degree  3: train 0.036  validation 0.137
degree 15: train 0.012  validation 1.101
~~~
    <p>Read it like a doctor. The straight line is bad on both, 0.33 and 0.35: it is too simple to bend with the wave. That is <b>underfitting</b>. Fifteen dials get training error down to 0.012 but are eight times worse on fresh points than the middle model: the curve threaded through the noise. That is <b>overfitting</b>. The two failures look different on the scoreboard: underfit is bad everywhere; overfit is great on the practice set and bad on new data.</p>
    <p>Notice the trap. Training error only ever went <i>down</i> as we added dials, so if you crowned the winner by training score you would ship degree 15. Only data the model never saw tells the truth. (A small giveaway: degree 3’s training error, 0.036, is already below the noise floor of 0.09. A model that beats the noise on its own homework has started memorising it.)</p>`},
  {lab:'overfit'},
  {h:'Three sets, three jobs', html:R`
    <div class="ask"><b>Pause</b> Which would you ship: the model with training error 0.012, or the one with 0.036?</div>
    <p>You cannot answer from those numbers, because both are homework scores. The cure is to cut the labelled data into three piles <i>once, at the start</i>, each with a different job. The exam analogy fits well:</p>
    <ul><li><b>Training set = practice problems.</b> The model twists its dials on these, as often as it likes.</li>
    <li><b>Validation set = the mock exam.</b> You use it to choose between models and settings. You can look many times, but every look leaks a little of it into your decisions.</li>
    <li><b>Test set = the real exam.</b> One look, at the very end, for an honest estimate of the future.</li></ul>
    <p>Typical proportions are 60/20/20 or 80/10/10; with millions of rows even 98/1/1 is plenty. The discipline that matters: <b>the test set may not influence any decision</b>, not the features, not the model, not the settings, not even the choice of metric. The moment a choice depends on the test score, it has quietly become a second validation set and you no longer own an honest number.</p>
    <p>The split must also copy how the model will really be used. Predicting the future? Train on the past and test on later data, because shuffling lets the model peek at tomorrow. Several rows per person or per document? Keep each person entirely on one side, or the model learns to recognise the person instead of the disease. Rare class? Split so each pile has the same share of it (“stratified”), or a small pile may hold almost none.</p>
    <div class="ask"><b>Pause</b> You have 10,000 chat sessions from 2,000 users. You pick 20% of the <i>sessions</i> at random as your test set. What goes wrong?</div>
    <p>The same user appears on both sides. The model has seen their habits, their phrasing and their typos, so the test score is flattering. Split by user, not by session.</p>
    <div class="sdeline"><b>As the engineer</b> Your eval set for an LLM app <i>is</i> a test set, and your prompt, retrieval settings and model choice are hyper-parameters. Each time you read the failures and then tweak the prompt, you took a peek. Keep a quarantined set you only look at before a release, and refresh it when it has been used up.</div>`},
  {h:'The dumb baseline', html:R`
    <p>A score only means something next to another score. The <b>baseline</b> is the best you can do with almost no intelligence: always answer the most common class, or always predict the average. On the toy Titanic-style data in the project at the end, 52.8% of passengers survive, so “everyone survives” scores 52.8%. A logistic regression reaches 73.1%. That 20-point gap, not the 73, is what the model is worth.</p>
    <p>Baselines catch both kinds of false hope. A fancy model barely above the baseline means the features carry little signal, or something is broken. A model <i>far</i> above a sensible baseline on a problem that should be hard means look for a leak (next section).</p>
    <div class="sdeline"><b>As the engineer</b> The LLM-app baselines are boring on purpose: the plainest prompt, a keyword search, a regular expression, the previous model version. A retrieval pipeline that cannot beat plain keyword search, or a fine-tune that cannot beat the base model on your own eval set, has not earned its complexity or its cost.</div>`}],
 terms:[
  ['Overfitting','Memorising the training set, noise included: great on practice data, bad on new data.'],
  ['Underfitting','Being too simple to capture the pattern: bad on everything.'],
  ['Train / validation / test','Practice problems / mock exam used to choose / the one real exam at the end.'],
  ['Stratified split','A split that keeps the share of each class the same in every pile.'],
  ['Baseline','The score of the dumbest sensible model; the bar to beat.']],
 takeaways:[
  'Training error always improves as a model gets more flexible, so it cannot tell you whether the model generalises. Only unseen data can.',
  'Split once, early: train to fit, validation to choose, test once to report. Make the split copy real use (time, people, groups).',
  'Underfit is bad everywhere; overfit is good on training and bad on new data. Different symptoms, different fixes.',
  'Always compare with a dumb baseline; the gap is the model’s real value.'],
 links:[['MLU-Explain — Train, Test, and Validation Sets','https://mlu-explain.github.io/train-test-validation/'],['Google — Rules of Machine Learning','https://developers.google.com/machine-learning/guides/rules-of-ml'],['scikit-learn — Cross-validation and common pitfalls','https://scikit-learn.org/stable/common_pitfalls.html']],
 check:[
  ['A model has 99% accuracy on its training data and 70% on validation. What is wrong, and name two things you might try. Would collecting a bigger validation set help?', R`<p>A 29-point gap with excellent training performance is overfitting: it memorised. Remedies: more training data, a simpler model or a limit on its flexibility, a penalty on big weights (section 3), fewer or better features, or averaging many models (section 4). A bigger validation set does <i>not</i> fix it; it only measures the problem more precisely.</p>`],
  ['A teammate shuffles ten years of daily sales, splits 80/20 at random, and reports a superb forecast. Why do you distrust it, and how should the split be done?', R`<p>With a random split, training days sit on both sides of every test day, so the model has effectively seen the future around each day it is tested on. Real use predicts days it has never seen, all later than anything in training. Split by time: train on the first years, validate on the next stretch, test on the most recent.</p>`],
  ['A medical model trained on 3 scans per patient across 500 patients scores 97% on a random hold-out of scans, and 71% on brand-new patients. Explain the gap.', R`<p>Scans of the same patient are near-copies of each other. A random split put some of a patient’s scans in training and others in the test set, so the model scored well by recognising the patient. New patients have no such shortcut. The fix is a group split: all of a patient’s scans on the same side.</p>`]]};

/* ------------------------------------------------------------------ 2 */
const S2={id:'fooled',title:'How a score fools you: leaks, lucky winners, error bars',
 hook:'Your model scores 88% on a problem where the labels are literally random coin flips. How? If you cannot answer that, you will one day ship that bug.',
 blocks:[
  {h:'Leakage: the answer sneaks into the question', html:R`
    <p>Imagine an exam where the answer is printed faintly in the margin of the question. Everyone scores great, and nobody has learned anything. <b>Data leakage</b> is exactly that: during training the model had access to information it will <i>not</i> have when it is really used, or to the test data itself. It is the most common reason a project works in the notebook and fails in production, and it is nasty because the results look <i>wonderful</i>.</p>
    <ul><li><b>Target leakage.</b> A feature that is only known after the outcome: predicting churn with “date the account was closed”, predicting readmission with a column filled in at discharge. Test every feature with one question: <i>would I know this at the moment of prediction?</i></li>
    <li><b>Preprocessing leakage.</b> Computing averages, scaling, or choosing “the best features” on <i>all</i> the rows, then splitting. The test rows have already shaped the model.</li>
    <li><b>Contamination.</b> The same row, person, or near-duplicate on both sides of the split.</li>
    <li><b>Time leakage.</b> Random splits of data that has an order.</li></ul>
    <p>To feel how strong the preprocessing kind is, build a dataset that is <i>pure noise</i>: 100 rows, 1,000 random columns, random 0/1 labels. Nothing can predict it, so the honest score is about 50%. Now pick the 20 columns that correlate best with the labels and cross-validate on them. Do the picking before the split, and the picker sees the validation labels; do it inside each training fold, and it cannot.</p>
    ~~~python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 1000))          # pure noise
y = rng.integers(0, 2, 100)               # labels unrelated to X
Xs = SelectKBest(f_classif, k=20).fit_transform(X, y)      # picks "best" features using ALL rows
print("leaky :", round(cross_val_score(LogisticRegression(), Xs, y, cv=5).mean(), 2))
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())   # picks inside each fold
print("honest:", round(cross_val_score(pipe, X, y, cv=5).mean(), 2))
~~~
    ~~~out
leaky : 0.88
honest: 0.57
~~~
    <p>88% on data with no signal, versus a believable 57%. Why? Among a thousand random columns, a few always line up with the labels by luck. Picking them using all rows hands those lucky columns, <i>chosen with knowledge of the held-out answers</i>, to the model. The rule that prevents this: <b>anything that learns from data (a scaler, a gap-filler, a feature picker, PCA) is part of the model</b>, so fit it on the training rows only. A scikit-learn <code>Pipeline</code> enforces this automatically inside cross-validation.</p>
    <div class="sdeline"><b>As the engineer</b> “It works suspiciously well” is a bug report. For LLM evals the leaks wear different clothes: the eval answer appears in a few-shot example, the retrieved document <i>is</i> the answer sheet, the test question sits in the model’s training text (benchmark contamination), or the judge prompt reveals the expected answer. When a number jumps, hunt for the leak before you celebrate.</div>`},
  {h:'The lucky winner', html:R`
    <div class="ask"><b>Pause</b> Take 100 models that are pure coin flips: true accuracy exactly 50%. Score each on the same 50 test questions and keep the best. What score do you expect the winner to show?</div>
    <p>Some coin-flippers get lucky; the best of a hundred reaches about two-thirds. Running it many times:</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(1)
best, fresh = [], []
for _ in range(2000):
    y = rng.integers(0, 2, 50)
    preds = rng.integers(0, 2, (100, 50))      # 100 coin-flip "models", 50 test questions
    acc = (preds == y).mean(axis=1)
    best.append(acc.max())
    fresh.append((preds[acc.argmax()] == rng.integers(0, 2, 50)).mean())
print("winner on the test set we picked it on:", round(np.mean(best), 3))
print("same winner on fresh data             :", round(np.mean(fresh), 3))
~~~
    ~~~out
winner on the test set we picked it on: 0.676
same winner on fresh data             : 0.5
~~~
    <p>The winner “has” 67.6% on the data that picked it and 50% on anything new. Nothing was learned; the <i>maximum of a hundred noisy scores</i> was reported. Real models are better than coins, but the effect is the same in kind: every time you look at the test score and change something, you are choosing a winner among noisy measurements. <b>The more you try, the more optimistic the best score.</b> Slide N in the lab: with one candidate there is no inflation; with hundreds, a coin looks like a genius.</p>`},
  {lab:'leak'},
  {h:'How big is the wobble?', html:R`
    <p>Even a clean score is only an estimate, because the test set is a finite sample. The wobble in an accuracy measured on $n$ examples is roughly $1/\sqrt n$ (more exactly, a 95% range of about $\pm1.96\sqrt{p(1-p)/n}$). Accuracy 0.85 on 200 questions:</p>
    ~~~python
import numpy as np
for n in (50, 200, 1000, 10000):
    print(f"{n:5d} test examples: 0.85 ± {1.96*np.sqrt(0.85*0.15/n):.3f}")
~~~
    ~~~out
   50 test examples: 0.85 ± 0.099
  200 test examples: 0.85 ± 0.049
 1000 test examples: 0.85 ± 0.022
10000 test examples: 0.85 ± 0.007
~~~
    <p>So “model A 86%, model B 85%” on 200 questions is a tie wearing a costume: the one-point gap sits inside a ±5-point fog. And because the fog shrinks only with the square root, you need four times the data to halve it.</p>
    <div class="sdeline"><b>As the engineer</b> An eval set of 50 questions gives you ±10 points of fog. If you are about to pick between two prompts or two models on 50 cases, you are choosing by noise. Either collect more cases, or only trust gaps that are clearly larger than the fog, or run each candidate several times and look at the spread. And never report the best of thirty prompt variants as your result: that is the lucky-winner effect with an expensive label on it.</div>`}],
 terms:[
  ['Data leakage','Information the model should not have had (the answer, or the test data) influenced training.'],
  ['Target leakage','A feature that is only known after the outcome you are predicting.'],
  ['Pipeline','A chain of preprocessing steps plus a model, fitted together so nothing is learned from held-out rows.'],
  ['Contamination','The same or near-identical examples appearing in both training and test data.'],
  ['Error bar','How much a measured score would wobble if you re-sampled the test set; about 1/√n for accuracy.']],
 takeaways:[
  'Ask of every feature: would I know this when the prediction is actually made? If not, it is a leak.',
  'Anything that learns from data (scalers, feature pickers, PCA) belongs inside the pipeline and must be fitted on training rows only.',
  'Tuning against the same test set repeatedly turns it into training data: the best of many noisy scores is optimistic.',
  'Every score has an error bar of about 1/√n. Differences smaller than that are noise.'],
 links:[['scikit-learn — Common pitfalls (data leakage)','https://scikit-learn.org/stable/common_pitfalls.html'],['Wikipedia — Leakage (machine learning)','https://en.wikipedia.org/wiki/Leakage_(machine_learning)'],['Hamel Husain — Your AI Product Needs Evals','https://hamel.dev/blog/posts/evals/']],
 check:[
  ['Your cross-validated model gets 88% on what you later discover is random-label data. Explain how, and say how to get an honest number.', R`<p>The 20 “best” features were picked using all rows, including the rows later used for validation. With 1,000 random features, some correlate with the labels by luck, and the picker, knowing the held-out answers, chose exactly those. The honest number needs the feature selection inside each training fold (a Pipeline): then the model scores about 57%, near the 50% chance level.</p>`],
  ['You try 30 prompt variants on the same 50 held-out questions and report the best one, 84%. What is wrong with that, what is the rough error bar, and what would you do instead?', R`<p>Two problems. The best of 30 noisy measurements is biased upward (the coin-flip experiment: best of 100 chance models looked like 68%). And 50 questions give a wobble of about $\pm1.96\sqrt{0.84\cdot0.16/50}\approx\pm0.10$, so 84% could be anywhere from about 74% to 94%. Choose the prompt on a validation set, then score the single chosen prompt once on a fresh set, with more questions if you can.</p>`],
  ['Model A scores 86% and model B 85% on a 200-question test set. Your manager says ship A. What do you answer?', R`<p>The error bar on 200 questions is about ±5 points, so a one-point gap is well inside the noise: the data cannot say which is better. Decide on other grounds (cost, latency, simplicity), or gather many more test cases. To reliably see a one-point difference you would need on the order of ten thousand examples.</p>`]]};

/* ------------------------------------------------------------------ 3 */
const S3={id:'linear',title:'A line, a probability, and a leash',
 hook:'Predict a flat’s price from its size. Draw one straight line through the dots. Which line? And how would you turn a line into a yes/no with a confidence attached?',
 blocks:[
  {h:'The best straight line', html:R`
    <p>Picture dots on a page and a stiff ruler. Tie each dot to the ruler with a vertical rubber band. A band pulls harder the more it is stretched, and we make it pull with the <i>square</i> of its length, so one huge miss hurts far more than several small ones. Let go: the ruler settles where the total pull is smallest. That is the <b>least-squares line</b>, and the total pull is the <b>loss</b> (mean squared error). The picture is honest except in one place: real rubber bands pull in proportion to length; squaring is a choice we make because it punishes big misses and gives a smooth bowl with a single bottom.</p>
    <p>With many features the “line” becomes a <b>weighted sum</b>: price = w₁·area + w₂·bedrooms + … + b. Each weight says how far the prediction moves per unit of that feature. (A weighted sum is just a dot product, the same one from the Math topic.) On the four points $x=1,2,3,4$ with $y=2,3,5,4$ the ruler settles at $y=0.8x+1.5$. Small problems have a formula that jumps straight to the bottom of the bowl; big problems do what you saw in the Math topic: roll downhill. Everything below is trained that way.</p>`},
  {h:'From a line to a probability', html:R`
    <p>A line happily answers 42 or −7. For yes/no we want something between 0 and 1. So keep the same weighted sum, call it the <b>score</b> $z$, and squash it through the <b>sigmoid</b>: very negative scores become almost 0, a score of 0 becomes 0.5, very positive scores become almost 1. That model is <b>logistic regression</b>. Despite the name it classifies, and the place where the score crosses 0 is a straight line (a flat plane in more dimensions) that separates the two classes.</p>
    <p>How do you grade a probability? Not just right or wrong, but by how <i>surprised</i> the model should be. The standard grade is $-\ln p$ where $p$ is the probability it gave to the true answer. Run one case: score 2.5.</p>
    ~~~python
import numpy as np
sig = lambda z: 1/(1+np.exp(-z))
z = 1.5*2 + (-1.0)*1 + 0.5          # weights 1.5, -1 on features 2, 1; bias 0.5
p = sig(z)
print("score z =", z, " probability =", round(p, 4), " odds =", round(p/(1-p), 1))
print("loss if truth=1:", round(-np.log(p), 3), " loss if truth=0:", round(-np.log(1-p), 3))
~~~
    ~~~out
score z = 2.5  probability = 0.9241  odds = 12.2
loss if truth=1: 0.079  loss if truth=0: 2.579
~~~
    <p>“12 to 1 for yes”. If yes was right, the loss is a tiny 0.079; if the truth was no, the loss is 2.58, thirty times larger.</p>
    <div class="ask"><b>Pause</b> Which hurts more: being 99% sure and wrong, or 60% sure and wrong?</div>
    <p>Being 99% sure of the wrong answer gives the truth only 1%, a loss of $-\ln0.01=4.6$. Being 60% sure of the wrong answer gives the truth 40%, a loss of 0.92. The confident mistake is five times worse, so training teaches the model humility. A positive weight pushes toward “yes”, a negative one toward “no”, and you can read the weights like a rulebook, which is why this is the first model worth trying.</p>
    <p>For many classes, keep one score per class and turn the list into probabilities with <b>softmax</b>; the grade is the same $-\ln p$.</p>
    <div class="callout"><b>In LLMs</b> The final step of every language model is exactly this: a vector of numbers becomes about 100,000 scores, one per possible next word, softmax turns them into probabilities, and training minimises the same $-\ln p$ of the true next word. Everything before that step is a learned feature extractor feeding a softmax regression.</div>
    <div class="sdeline"><b>As the engineer</b> Logistic regression on top of text embeddings is a strong, cheap baseline for routing, intent detection and spam. It trains in seconds, answers in microseconds, and its weights are inspectable. Prove an LLM call beats it before you pay per request.</div>`},
  {h:'Thirty dials, forty rows: why you need a leash', html:R`
    <p>Give a linear model many features and few rows and the memoriser returns in a new costume. To fit the training data it assigns huge, opposing weights to noise features that happen to line up with the answer, so the prediction lurches whenever an input wiggles. Test it: 30 features of which only 3 really matter, 40 rows to learn from, 100 fresh rows to test on. R² is the share of the variation explained (1 = perfect, 0 = no better than guessing the average).</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
X, y, w = make_regression(n_samples=140, n_features=30, n_informative=3, noise=25, coef=True, random_state=0)
Xtr, Xte, ytr, yte = X[:40], X[40:], y[:40], y[40:]      # only 40 rows to learn from, 30 knobs
models = [("no leash", LinearRegression()), ("ridge 10", Ridge(alpha=10)),
          ("ridge 300", Ridge(alpha=300)), ("lasso 3", Lasso(alpha=3, max_iter=100000))]
for name, m in models:
    m.fit(Xtr, ytr)
    print(f"{name:9s} train R2 {m.score(Xtr, ytr):.3f}  test R2 {m.score(Xte, yte):.3f}  "
          f"weights != 0: {np.sum(np.abs(m.coef_) > 1e-8)}")
~~~
    ~~~out
no leash  train R2 0.985  test R2 0.775  weights != 0: 30
ridge 10  train R2 0.923  test R2 0.800  weights != 0: 30
ridge 300 train R2 0.256  test R2 0.155  weights != 0: 30
lasso 3   train R2 0.955  test R2 0.925  weights != 0: 13
~~~
    <p>The unrestrained model fits its homework best (0.985) and does worst on new rows (0.775). The cure is <b>regularization</b>: add a penalty for big weights to the loss, “keep every weight small unless the data insists”. A strength dial sets how short the leash is. Two flavours:</p>
    <ul><li><b>L2 (ridge)</b> penalises the <i>squares</i> of the weights. Every weight is pulled smoothly toward zero, none quite reaching it.</li>
    <li><b>L1 (lasso)</b> penalises the <i>absolute sizes</i>. It pushes useless weights all the way to exactly zero, so it doubles as feature selection: it kept 13 of the 30 and scored best (0.925).</li></ul>
    <p>Watch the leash at work on the tiny four-point line. Slope with no leash: 0.8. Leash strength 1, 5, 20: slopes 0.667, 0.4, 0.16. The tighter the leash, the flatter the line, until it only says “predict the average”: at strength 20 the four predictions have shrunk from 2.3, 3.1, 3.9, 4.7 to 3.26, 3.42, 3.58, 3.74, all huddled around the average of 3.5.</p>
    <div class="analogy"><b>Picture it</b> a dog on a leash. Each weight is a dog straining toward whatever noise smells interesting; the leash limits how far any of them can pull. No leash: chaos. A very short leash: nobody moves, and you underfit (ridge 300 collapsed to 0.155). Where it breaks: a real penalty restrains all the weights together, not one dog at a time, and the L1 leash has a sharp corner that is what produces exact zeros.</div>
    <p>Two practical rules. <b>Standardise features first</b> (rescale each to a common spread), otherwise the leash is unfair: a feature measured in millimetres needs a tiny weight and escapes, one in kilometres needs a huge weight and is crushed. And <b>choose the leash strength on validation data</b>, never on training error, because training always votes for no leash at all. Finally, a name you will meet again: shrinking weights a little at every training step is called <b>weight decay</b>, and it is a standard setting when training LLMs.</p>`},
  {lab:'regpath'},
  {h:'Reading the path', html:R`
    <p>Slide the strength along the path: ridge weights glide smoothly down, lasso weights hit zero one by one, usually the unimportant ones first. On the right, training error only rises as the leash tightens, but error on <i>unseen</i> rows falls first (less memorising) and then rises (now underfitting). The best leash is at the bottom of that valley, which you find on validation data.</p>
    <div class="sdeline"><b>As the engineer</b> “Big train–validation gap, plus a few giant weights” is the signature of a missing leash. The same idea wears other clothes in LLM work: fewer training epochs, a smaller learning rate, low-rank adapters (LoRA), dropout, and most of all <i>more data</i> are all ways of restraining a model that could otherwise memorise your small fine-tuning set.</div>`}],
 terms:[
  ['Weighted sum','Multiply each feature by its weight and add up: the core of linear and logistic regression.'],
  ['Loss','A single number measuring how wrong the model is; training lowers it.'],
  ['Sigmoid / softmax','Squash one score / a list of scores into probabilities.'],
  ['Regularization','A penalty for big weights that restrains the model (L2 shrinks, L1 zeroes out).'],
  ['Weight decay','L2 regularization seen as shrinking each weight a little at every training step.']],
 takeaways:[
  'Linear and logistic regression are a weighted sum of features; logistic squashes the sum into a probability.',
  'Probabilities are graded by −ln(probability given to the truth): confident mistakes are punished hardest.',
  'With many features and few rows, a model memorises through huge weights; a penalty (the leash) trades a little training fit for much better new-data fit.',
  'The leash strength is a dial with a sweet spot. Too loose overfits, too tight underfits; set it on validation data.'],
 links:[['MLU-Explain — Linear Regression','https://mlu-explain.github.io/linear-regression/'],['MLU-Explain — Logistic Regression','https://mlu-explain.github.io/logistic-regression/'],['3Blue1Brown — Neural networks (the same loop, scaled up)','https://www.3blue1brown.com/topics/neural-networks']],
 check:[
  ['A model says it is 99% sure an email is spam, and it is not. Another model says 60% sure, and it is not. Which gets the bigger loss and why does that shape how models behave after training?', R`<p>The 99% model: it gave the true answer (not spam) only 1%, loss $-\ln0.01=4.6$. The 60% model gave the truth 40%, loss $-\ln0.4=0.92$. Because confident mistakes are punished so heavily, training pushes models away from reckless certainty, and calibration (section 6) later checks whether their stated confidence is honest.</p>`],
  ['You have 30 features and 40 rows; training R² is 0.98 and test R² 0.78. What do you try, and what do you watch out for when picking the strength?', R`<p>This is overfitting by too many dials: add a leash (ridge, or lasso if you want few features), standardise features first, and pick the strength on validation data or cross-validation. Watch both directions: moderate ridge raised test R² to 0.80 and lasso to 0.925, but a very strong ridge (300) collapsed both scores to 0.26 and 0.16: too tight is underfitting.</p>`],
  ['A regulator asks which few inputs drive your credit decisions, and you must justify each. Ridge or lasso, and why?', R`<p>Lasso. Its penalty drives unhelpful weights to exactly zero, leaving a short list of features that carry weight, which is far easier to explain and audit than a model where all 30 features have small non-zero weights. (Ridge may predict equally well; it just does not give you the short list.)</p>`]]};

/* ------------------------------------------------------------------ 4 */
const S4={id:'trees',title:'Twenty questions, a crowd, and an apprentice',
 hook:'You must decide whether a customer will buy, and you may ask yes/no questions about them. Which question should you ask first?',
 blocks:[
  {h:'A tree is a game of twenty questions', html:R`
    <p>Ask the question whose two answers leave the most one-sided groups. Eight customers, ages 22, 25, 30, 35, 40, 45, 50, 55; the ones who bought are 30, 45, 50 and 55 (4 of 8). Ask “is the age 42.5 or less?”. On the left: five customers, one buyer. On the right: three customers, all buyers. The right group is perfectly <b>pure</b>; the left is still mixed.</p>
    <p>To compare questions you need a number for “how mixed”. The <b>Gini impurity</b> is 0 for a pure group and 0.5 for a 50/50 group. Score a question by the size-weighted mixedness of the two groups it creates, and keep the question with the biggest drop. The parent group scores 0.5; after “age ≤ 42.5” the weighted score is $\tfrac58\cdot0.32+\tfrac38\cdot0=0.2$, a drop of <b>0.3</b>. Trying all seven possible cut points, none beats that (the runner-up drops 0.167).</p>
    <p>Then the tree does the same thing again inside each group, then inside those, until a stopping rule says enough. It is <b>greedy</b>: it picks the best question right now and never looks ahead. In a 2-D picture the result is a set of rectangles, each with its own answer. Trees need no feature scaling, mix numbers and categories freely, and catch “if A and not B” interactions without anyone engineering them. Step through the cuts below.</p>`},
  {lab:'tree'},
  {h:'Left alone, a tree memorises', html:R`
    <div class="ask"><b>Pause</b> You let a tree keep asking questions until every leaf is pure. What is its training accuracy? And its accuracy on new data?</div>
    <p>Perfect on training, of course: it has one leaf per little cluster of noise. On a noisy two-moons problem (300 training rows, 300 test rows) a tree limited to depth 2 has 4 leaves and scores 0.873 on training and 0.880 on test. Let it grow without limit and it has 52 leaves, scores 1.000 on training and only 0.817 on test. (Depth 8: 42 leaves, 0.967 and 0.847.) The depth limit is the tree’s version of the leash. Two more weaknesses worth knowing: trees are <b>unstable</b> (nudge the data and the first question can change, rebuilding everything below it), and they <b>cannot extrapolate</b>: a leaf predicts the average of the training answers that landed in it, so a tree trained on houses up to £2M can never say £5M.</p>`},
  {h:'A crowd of trees: the random forest', html:R`
    <p>One tree is jumpy, so ask a hundred and take a vote. Everyone has seen this: guess the jelly beans in a jar, average the guesses, and the average beats almost everyone. But try the experiment in the lab before you trust it. The average only cancels the part of each mistake that is <i>individual</i>. If every guesser was shown the same misleading photo, that shared part is still in the average, however big the crowd.</p>`},
  {lab:'crowd'},
  {h:'The same experiment, in numbers', html:R`
    <p>The lab’s punchline: a forest works because its trees make <i>different</i> mistakes. Here is the same experiment with numbers. Each guesser has a spread of 1; “copying” is how much of that error is shared. The line shows how wide the average of 100 guessers is:</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(0)
N = 100
shared = rng.normal(size=100000)               # the mistake everybody shares
own = rng.normal(size=(100000, N))             # each guesser's private mistake
for rho in (0.0, 0.3, 0.9):
    guesses = np.sqrt(rho)*shared[:, None] + np.sqrt(1-rho)*own
    print(f"copying {rho}: one guesser's error spread {guesses[:,0].std():.2f}, "
          f"average of {N} -> {guesses.mean(1).std():.2f}")
~~~
    ~~~out
copying 0.0: one guesser's error spread 1.00, average of 100 -> 0.10
copying 0.3: one guesser's error spread 1.00, average of 100 -> 0.55
copying 0.9: one guesser's error spread 1.00, average of 100 -> 0.95
~~~
    <p>Independent guessers: a hundred of them shrink the spread tenfold. With 30% copying, the crowd of 100 only gets down to 0.55 (the formula is $\sqrt{\rho+(1-\rho)/N}$, so the floor is $\sqrt\rho$ however many you add). With 90% copying the crowd is nearly useless: <i>a hundred copies of one opinion are one opinion</i>. That is why random forests spend all their effort lowering the correlation between trees, in two ways: each tree trains on a different random re-draw of the rows (with replacement, so a tree sees about 63% of the distinct rows), and at every question each tree may only look at a random handful of the features, so they cannot all open with the same dominant question. Averaging also leaves each tree’s systematic bias untouched, which is why the trees are grown deep: low bias, high variance, and the crowd averages the variance away.</p>
    <p>Two free extras. Every tree never saw about a third of the rows, so scoring each row only with the trees that did not train on it gives an honest validation-style estimate without a separate split (“out-of-bag”). And a forest can tell you which features its questions used most, but treat that as a hint rather than proof: it favours features with many distinct values and splits credit between correlated ones.</p>
    <div class="sdeline"><b>As the engineer</b> The LLM version of a forest is self-consistency: sample several answers and take the majority. It only helps if the samples differ. At temperature 0 you get one opinion five times, and if all samples share the same misconception, voting cannot fix it. That is also why mixing different models or different prompts often helps more than sampling one model many times.</div>`},
  {h:'An apprentice: gradient boosting', html:R`
    <p>A forest hires its trees all at once and averages. <b>Boosting</b> hires them one at a time, like an apprentice. The first guess is the average for everyone. Measure what is still wrong for each row (the leftovers). Hire a tiny tree, one or two questions deep, to predict those leftovers. Add <i>half</i> of its advice (the “learning rate” keeps each step timid). Measure the new leftovers and repeat. Five points, three rounds:</p>
    ~~~python
import numpy as np
x = np.array([1., 2, 3, 4, 5]); y = np.array([3., 5, 4, 9, 10])
F = np.full(5, y.mean())                      # round 0: everybody gets the average
print("start      ", F, " error", round(np.mean((y - F)**2), 2))
for rnd in range(3):
    r = y - F                                 # what is still wrong
    sse = lambda t: ((r[x<t]-r[x<t].mean())**2).sum() + ((r[x>=t]-r[x>=t].mean())**2).sum()
    best = min((x[:-1] + x[1:]) / 2, key=sse)         # the cut that leaves the least error
    step = np.where(x < best, r[x < best].mean(), r[x >= best].mean())   # a one-question tree
    F = F + 0.5 * step                        # take half of the suggested fix
    print(f"after tree {rnd+1}", F.round(2), " error", round(np.mean((y - F)**2), 2))
~~~
    ~~~out
start       [6.2 6.2 6.2 6.2 6.2]  error 7.76
after tree 1 [5.1  5.1  5.1  7.85 7.85]  error 2.32
after tree 2 [4.55 4.55 4.55 8.68 8.68]  error 0.95
after tree 3 [3.78 4.74 4.74 8.87 8.87]  error 0.5
~~~
    <p>The error falls every round (7.76 → 2.32 → 0.95 → 0.50), and that is also the danger: keep going and the apprentice starts fitting noise. So boosting needs a stopping rule, usually <b>early stopping</b>: watch the validation error and stop when it stops improving. The word “gradient” is there because the leftovers are exactly the direction in which the loss falls fastest; each tree is one downhill step, taken in the space of predictions instead of in the space of dials. XGBoost, LightGBM and CatBoost are fast, careful implementations of this idea.</p>
    <p>Which to reach for? On a table of numbers with curved boundaries (3,000 rows, 20 features), 5-fold cross-validated accuracy:</p>
    ~~~python
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
X, y = make_classification(n_samples=3000, n_features=20, n_informative=6, n_redundant=2,
                           n_clusters_per_class=3, flip_y=0.03, class_sep=1.0, random_state=0)
forest = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
models = [("straight line (logistic)", LogisticRegression(max_iter=2000)),
          ("one deep tree", DecisionTreeClassifier(random_state=0)),
          ("random forest, 300 trees", forest),
          ("gradient boosting", HistGradientBoostingClassifier(random_state=0))]
for name, m in models:
    print(f"{name:25s} {cross_val_score(m, X, y, cv=5).mean():.3f}")
~~~
    ~~~out
straight line (logistic)  0.770
one deep tree             0.792
random forest, 300 trees  0.866
gradient boosting         0.861
~~~
    <p>Seven points from “many trees instead of one”, and the forest and boosting are tied (their fold-to-fold wobble is about one point). A sensible habit: start with a straight-line baseline, try a forest as a robust default that is hard to wreck, move to boosting when you want the last bit of accuracy and are willing to tune it. On images, audio and text, neural networks take over; on spreadsheet-style data, boosted trees still usually win.</p>
    <div class="sdeline"><b>As the engineer</b> In LLM systems boosted trees do the unglamorous jobs: re-ranking retrieved documents, scoring abuse or spam, predicting which requests need the big expensive model. They are fast, cheap, need little data and train in seconds, so “can a small tree model on request features do this?” is a question worth asking before another LLM call.</div>`}],
 terms:[
  ['Decision tree','A chain of yes/no questions that routes an example to a leaf holding the answer.'],
  ['Gini impurity','How mixed a group is: 0 when pure, 0.5 when 50/50.'],
  ['Random forest','Many deep trees, each trained on a different re-draw of the rows and limited to random features, then averaged.'],
  ['Out-of-bag','The rows a particular tree never saw; scoring on them gives a free validation estimate.'],
  ['Gradient boosting','Adding small trees one after another, each predicting what is still wrong.'],
  ['Early stopping','Stop adding rounds when validation error stops improving.']],
 takeaways:[
  'A tree asks greedy yes/no questions that make groups as pure as possible; left alone it memorises.',
  'A forest averages many deep trees. It works because their mistakes differ: the correlation between trees sets a floor that more trees cannot lower.',
  'Boosting builds small trees in sequence, each fixing the leftovers; it needs a small learning rate and early stopping.',
  'On table-shaped data try a linear baseline, then a forest, then boosting; always compare on held-out data.'],
 links:[['MLU-Explain — Random Forest','https://mlu-explain.github.io/random-forest/'],['MLU-Explain — Decision Trees','https://mlu-explain.github.io/decision-tree/'],['scikit-learn — Ensembles: forests, boosting, bagging','https://scikit-learn.org/stable/modules/ensemble.html']],
 check:[
  ['You average 100 forecasts from services that all use the same data and the same model. Then you average 100 forecasts from services using different data and different methods. Which average helps more over a single forecast, and why?', R`<p>The second. Forecasts built from the same data and model make nearly the same mistakes (high correlation), so the average keeps most of the shared error: 100 copies of one opinion. Different data and methods make different mistakes, and averaging cancels them. How much a crowd helps is set by how correlated its members are, not by how many there are.</p>`],
  ['You run boosting for 1,000 rounds. Training error keeps falling, but validation error bottoms out around round 105 and then creeps up. What do you do?', R`<p>Stop at about round 105 (early stopping), because after that the trees are fitting noise. A smaller learning rate usually lets you ride the validation curve more smoothly, at the price of more rounds. Then score the chosen model once on the untouched test set.</p>`],
  ['A tree trained on houses priced up to £2M is asked about a £5M house. What does it answer, and would a straight-line model behave differently?', R`<p>It will answer at most the average price of the largest training houses in its top leaf, so around £2M: a tree’s predictions can never go outside the range of answers it saw. A straight-line model keeps extending the line, so it can say £5M. That could be right (bigger really is pricier) or absurd; either way, check whether your inputs will leave the training range.</p>`]]};

/* ------------------------------------------------------------------ 5 */
const S5={id:'structure',title:'Finding structure without answers: groups, shadows, meaning',
 hook:'You have 10,000 customers and not a single label. Can a machine tell you “you have four kinds of customer” without ever being told what a kind is?',
 blocks:[
  {h:'k-means: where do you put the pizza shops?', html:R`
    <p>Say you want to open $k$ pizza shops in a city. Drop them anywhere. Every resident walks to the nearest shop (<b>assign</b>). Each shop then moves to the centre of the people who chose it (<b>move</b>). Now some residents are closer to a different shop, so they switch, the shops move again, and so on until nobody changes their mind. That is <b>k-means</b>. A shop is a <b>centroid</b>, a cluster is the set of people who use it, and the quality score is the total squared walking distance (called <b>inertia</b>; smaller is better). Each move can only shorten the total walk, so the process must settle, though it may settle in a mediocre place.</p>
    <p>Tiny case: points at 1, 2, 9, 10, with both shops unluckily starting on the left, at 1 and 2. Assign: the points 1 and 2 go to their own shops, but 9 and 10 are closer to the shop at 2, so that shop owns 2, 9, 10. Move: that shop jumps to their mean, 7. Assign again: 2 is now closer to the shop at 1, so it switches. Move: shops go to 1.5 and 9.5. Nobody switches. Total squared walk: 1.0. Even a bad start recovered here; the next numbers show it does not always.</p>
    <p>You must choose $k$ yourself. The total distance always falls as $k$ grows (more shops, shorter walks), so look for the <b>elbow</b>: the point where adding another shop stops helping much. Another yardstick is the <b>silhouette</b>: for each point, how much closer is it to its own cluster than to the next-nearest one (1 is clearly inside, 0 is on a border, negative is probably in the wrong cluster).</p>
    ~~~python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
X, _ = make_blobs(n_samples=600, centers=4, cluster_std=1.1, random_state=7)   # four real blobs
for k in range(2, 7):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"k={k}: total squared distance to centres {km.inertia_:8.0f}   "
          f"silhouette {silhouette_score(X, km.labels_):.2f}")
tries = [round(KMeans(4, init='random', n_init=1, random_state=s).fit(X).inertia_)
         for s in range(8)]
print("one random start each time:", tries)
~~~
    ~~~out
k=2: total squared distance to centres    18586   silhouette 0.58
k=3: total squared distance to centres     5487   silhouette 0.75
k=4: total squared distance to centres     1364   silhouette 0.79
k=5: total squared distance to centres     1234   silhouette 0.66
k=6: total squared distance to centres     1110   silhouette 0.54
one random start each time: [1364, 5371, 5365, 5364, 14338, 1364, 1364, 5363]
~~~
    <p>The distance collapses from 18,586 to 5,487 to 1,364 and then barely moves: a sharp elbow at 4, exactly the number of real blobs, and the silhouette peaks there too (0.79). The last line is the warning. With a single random start, only 3 of 8 runs found the best answer (1,364); the others got stuck at about 5,365, or even at 14,338, where two shops share one blob and another blob has none. The remedies are to run several starts and keep the best (<code>n_init</code>) and to use <b>k-means++</b>, which spreads the starting shops far apart (scikit-learn’s default).</p>
    <p>Know where it breaks. k-means assumes round blobs of similar size; it is dragged around by outliers (a mean is not robust); and because it uses straight-line distance, <b>units matter</b>: with income in dollars (tens of thousands) next to age in years (tens), income is the only thing that counts. Standardise first.</p>`},
  {lab:'kmeans'},
  {h:'Why this matters for vector search', html:R`
    <div class="sdeline"><b>As the engineer</b> k-means quietly powers vector search. To avoid comparing a query with a million embeddings, the index groups the vectors into clusters and compares the query only with the few clusters nearest to it. That is fast, but approximate: if retrieval misses a document you know exists, one cause is that it lives in a cluster that was not searched. “How many clusters do I probe?” is a recall-versus-latency dial you will meet in every vector database.</div>`},
  {h:'PCA: the best shadow', html:R`
    <p>Real data is usually <b>redundant</b>: height and arm length rise together, so do the prices of similar stocks, and so do neighbouring pixels. A table with 64 columns may really have 20 independent things going on. <b>Principal component analysis (PCA)</b> finds them.</p>
    <p>Hold a 3-D object under a lamp. The shadow on the wall depends on the angle, and some angles give a flat blob while others show you the shape. PCA chooses the angle where the shadow is <i>most spread out</i>, because spread is where points can be told apart. That first direction is <b>PC1</b>. The next best direction at right angles to it is PC2, then PC3, and so on. Each direction is a mixture of the original columns, ordered by how much of the total spread it holds (its <b>explained variance</b>). The recipe, in a line: centre the data, measure how the columns vary together, and take the directions that this table of variations stretches most. Five points that hug the diagonal, $(1,2),(2,1),(3,4),(4,3),(5,5)$, have 90% of their spread along the diagonal and 10% across it, so keeping only PC1 loses little.</p>
    <p>On real data: 1,797 handwritten digits, each an 8×8 image, so 64 numbers per picture.</p>
    ~~~python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
cum = np.cumsum(PCA().fit(X).explained_variance_ratio_)
print("numbers needed to keep 90% of the variation:", int(np.searchsorted(cum, 0.9) + 1), "of", X.shape[1])
for k in (2, 10, 64):
    p = PCA(k).fit(Xtr)                                    # learned from training rows only
    acc = LogisticRegression(max_iter=3000).fit(p.transform(Xtr), ytr).score(p.transform(Xte), yte)
    print(f"{k:2d} numbers per image -> test accuracy {acc:.3f}")
~~~
    ~~~out
numbers needed to keep 90% of the variation: 21 of 64
 2 numbers per image -> test accuracy 0.580
10 numbers per image -> test accuracy 0.924
64 numbers per image -> test accuracy 0.954
~~~
    <p>21 of the 64 numbers carry 90% of the variation. Ten numbers per image (a sixth of the input) give 92.4% accuracy against 95.4% for all 64, while two numbers give only 58%: a flat 2-D picture cannot hold ten digit classes. Notice the comment: PCA was learned from the <i>training</i> rows only. It learns from data, so by the rule of section 2 it belongs inside the pipeline.</p>
    <p>Four cautions. PCA is sensitive to scale (standardise unless columns share units). It is linear: it finds flat sheets, not curved surfaces. Its directions are mixtures that rarely have a name. And it is unsupervised, so “most spread” is not necessarily “most useful for predicting”: a low-spread direction can be exactly the one a classifier needs.</p>`},
  {lab:'pca'},
  {h:'Embeddings: meaning as position', html:R`
    <div class="ask"><b>Pause</b> Two sentences share no words but mean the same thing. What similarity would word counts report, and what would you want?</div>
    <p>Counts report almost zero; you want it high. How do you give a computer the <i>meaning</i> of a word? Not as an ID number: if “cat” is 4182 and “cart” is 4183, you have invented a closeness that does not exist. A one-hot vector (a 1 in the word’s own slot) fixes that but makes every word equally unrelated to every other. Counting which words appear in a document is better, but two documents only match if they share <i>words</i>: “the cat chased the mouse” and “a kitten chased a mouse” share just two.</p>
    <p>Now squeeze those counts into two numbers per sentence, the way PCA squeezes pixels (a cousin of PCA that suits counts). The squeeze forces the method to find directions shared across the whole collection of eight sentences, four about pets and four about money.</p>
    ~~~python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
docs = ["the cat chased the mouse", "a kitten chased a mouse", "dogs and cats are pets",
        "the dog chased the cat", "stocks fell as interest rates rose",
        "the bank raised interest rates", "investors sold stocks and bonds",
        "bond yields rose as the bank acted"]
tf = TfidfVectorizer().fit_transform(docs)
print("word-count similarity, cat-sentence vs kitten-sentence:",
      cosine_similarity(tf[0], tf[1])[0, 0].round(2))
Z = TruncatedSVD(2, random_state=0).fit_transform(tf)
Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
print("after squeezing to 2 numbers each                    :", (Zn[0] @ Zn[1]).round(2))
print("cat-sentence vs a finance sentence                   :", (Zn[0] @ Zn[4]).round(2))
~~~
    ~~~out
word-count similarity, cat-sentence vs kitten-sentence: 0.44
after squeezing to 2 numbers each                    : 0.94
cat-sentence vs a finance sentence                   : -0.02
~~~
    <p>Similarity here is <b>cosine</b>: do the two arrows point the same way, ignoring their length? It went from 0.44 to 0.94 for the two pet sentences, while the pet-versus-money pair sits near 0. Two topics became two directions. A real <b>embedding</b> replaces the counting with a trained neural network, hundreds or thousands of directions and billions of examples, but the use is identical: turn an item into a vector so that similar items point the same way, then compare with cosine.</p>
    <p>To <i>look</i> at such vectors people squash them to 2-D with PCA, t-SNE or UMAP. PCA is faithful about overall spread; t-SNE and UMAP draw neat separate islands, but the size of an island and the gaps between islands are not reliable and change with the settings. Use them to get a feel and spot obvious problems, never as proof that two groups are or are not similar. Measure that in the original space.</p>
    <div class="callout"><b>In LLMs</b> Every token enters a Transformer as an embedding (a row of a learned table), and the training task, predicting the next word, is what gives the geometry its meaning. Sentence-embedding models produce one vector per passage, and RAG retrieval is “embed the question, return the passages that point the same way”.</div>
    <div class="sdeline"><b>As the engineer</b> Embedding quality is domain-specific, so judge it on your own questions: for a set of real queries with known right documents, how often does the right one appear in the top 5 (recall@5)? Scores from different embedding models are not comparable, switching models means re-embedding everything, and a gap like 0.71 versus 0.69 is usually noise. Debug with plots, but decide with measurements.</div>`}],
 terms:[
  ['Centroid','The average point of a cluster; the “pizza shop”.'],
  ['k-means','Repeat: assign each point to its nearest centroid, then move each centroid to the mean of its points.'],
  ['Inertia','Total squared distance from points to their centroids; lower means tighter clusters.'],
  ['PCA','Finds the directions along which the data is most spread out, ordered by how much spread each holds.'],
  ['Embedding','A vector for an item, learned so that similar items point the same way.'],
  ['Cosine similarity','How closely two vectors point in the same direction, ignoring length.']],
 takeaways:[
  'k-means alternates “assign to the nearest centre” and “move the centre to the mean”; it finds a local optimum, so use several starts or k-means++, standardise features, and expect round clusters.',
  'Choose k with the elbow and silhouette, and ask whether the clusters mean anything to the business.',
  'PCA re-describes data with a few directions of greatest spread; keep enough to retain most of the variation, and fit it on training rows only.',
  'An embedding turns meaning into geometry: similar items point the same way. That is the representation under every LLM and every RAG system.'],
 links:[['Naftali Harris — Visualizing K-Means Clustering','https://www.naftaliharris.com/blog/visualizing-k-means-clustering/'],['Setosa — Principal Component Analysis explained visually','https://setosa.io/ev/principal-component-analysis/'],['Distill — How to Use t-SNE Effectively','https://distill.pub/2016/misread-tsne/'],['Jay Alammar — The Illustrated Word2vec','https://jalammar.github.io/illustrated-word2vec/']],
 check:[
  ['You run k-means on customers described by (yearly income in dollars, age in years) and the clusters turn out to be just income bands. Why, and what do you change?', R`<p>k-means uses straight-line distance, and income values (tens of thousands) dwarf age values (tens), so distance is almost entirely income. Standardise both columns (subtract the mean, divide by the spread) so each contributes comparably, then re-cluster. The same warning applies to PCA.</p>`],
  ['You run k-means eight times with different random starts and the total distances are 1,364 and 5,365 and 14,338 among others. Which do you keep, and what do you change in the code?', R`<p>Keep the run with the smallest total distance (1,364): all the runs are local optima of the same objective, so lower is better. Make that automatic with several restarts (<code>n_init</code>) and k-means++ initialisation, so one unlucky start cannot trap you. The 14,338 run probably had two centres sharing one blob and another blob left with none.</p>`],
  ['Your RAG system returns a passage with cosine 0.71 and misses the correct one at 0.69. A colleague says the embedding model is “worse than expected”. How do you decide?', R`<p>A 0.02 gap by itself is not evidence. Build a small set of real queries with known right passages and measure how often the right one appears in the top few results (recall@k), for each embedding model you consider, on your own data. If the right passage is frequently outside the top 5, the model or the chunking is the problem; if it is usually there and only occasionally narrowly beaten, the system is fine and a re-ranker could fix the ordering.</p>`]]};

/* ------------------------------------------------------------------ 6 */
const S6={id:'metrics',title:'Precision, recall, and the cost of being wrong',
 hook:'A fraud model is 99.3% accurate. A model that never flags anything is 99.5% accurate. Which would you ship?',
 blocks:[
  {h:'Accuracy is a trap when something is rare', html:R`
    <p>Out of 10,000 payments, 50 are fraud. The laziest possible “model” says <i>nothing is ever fraud</i>. It is right on 9,950 payments: <b>99.5% accurate</b>, and it catches zero fraud. A real fraud model flags 100 payments; 40 of those are truly fraud and 60 are innocent, and it misses the other 10. It gets 40 + 9,890 = 9,930 right: <b>99.3% accurate</b>. By accuracy the useless model wins.</p>
    <p>Accuracy answers one question, “of everything, how much did I get right?”, and when 99.5% of everything is boring, that question measures how boring the data is. We need questions that look at the rare thing. Play with it before reading on: press “Flag nothing”, then “Catches 80%, 5% false alarms”, and slide the fraud rate up and down.</p>`},
  {lab:'fraudgrid'},
  {h:'Four boxes, three questions', html:R`
    <p>Every decision on a yes/no problem lands in one of four boxes. Call the rare thing you hunt “positive” (fraud, spam, disease).</p>
    <table><tr><th></th><th>model says “positive”</th><th>model says “negative”</th></tr>
    <tr><th>really positive</th><td><b>TP</b> caught it</td><td><b>FN</b> missed it</td></tr>
    <tr><th>really negative</th><td><b>FP</b> false alarm</td><td><b>TN</b> rightly ignored</td></tr></table>
    <p>Three questions, three numbers, and they are <b>not</b> the same thing:</p>
    <ul><li><b>Accuracy</b>: of <i>all</i> the calls, how many were right? (Counts all four boxes.)</li>
    <li><b>Precision</b>: of the things I <i>flagged</i>, how many were really positive? It only looks at the “model says positive” column. It is the hit-rate of your alarms.</li>
    <li><b>Recall</b>: of the things that were <i>really</i> positive, how many did I find? It only looks at the “really positive” row.</li></ul>
    <p>Make the difference unmissable with a second story, a spam filter on 1,000 emails of which 200 are spam. It puts 100 emails in the spam folder and 95 of them are truly spam. Precision 95%: when it says spam, it is almost always right. Recall 47.5%: it found fewer than half the spam. Accuracy 89%: sounds fine, but a filter that flags nothing scores 80%, so most of that 89% was free.</p>
    ~~~python
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score
y = np.array([1]*50 + [0]*9950)                          # 10,000 payments, 50 fraudulent
never = np.zeros(10000, int)                             # "nothing is ever fraud"
model = np.array([1]*40 + [0]*10 + [1]*60 + [0]*9890)   # flags 100: 40 real frauds, 60 innocent
for name, p in [("never flags", never), ("fraud model", model)]:
    print(f"{name:12s} accuracy {accuracy_score(y, p):.3f}  "
          f"precision {precision_score(y, p, zero_division=0):.2f}  recall {recall_score(y, p):.2f}")
y = np.array([1]*200 + [0]*800)                          # spam filter: 1,000 emails, 200 spam
p = np.array([1]*95 + [0]*105 + [1]*5 + [0]*795)         # 100 sent to the spam folder, 95 really spam
print(f"spam filter  accuracy {accuracy_score(y, p):.3f}  precision {precision_score(y, p):.2f}  "
      f"recall {recall_score(y, p):.3f}   (flag-nothing accuracy {1-y.mean():.2f})")
~~~
    ~~~out
never flags  accuracy 0.995  precision 0.00  recall 0.00
fraud model  accuracy 0.993  precision 0.40  recall 0.80
spam filter  accuracy 0.890  precision 0.95  recall 0.475   (flag-nothing accuracy 0.80)
~~~
    <p>The fraud model is the useful one: it finds 80% of the fraud, at the price that 60% of its alarms are false. Which of the two numbers matters depends on what each mistake costs. For a spam filter, a false alarm hides a real email (a job offer, a bill), so you want high <b>precision</b>. For fraud or cancer screening, a miss is far costlier than an extra check, so you want high <b>recall</b>. There is also <b>F1</b>, one number that blends the two, and it punishes lopsidedness: precision 1.0 with recall 0.02 gives F1 of 0.04, not the 0.51 an ordinary average would suggest.</p>
    <div class="ask"><b>Pause</b> A colleague says “my model is 97% precise” and means that 97% of its predictions are correct. What did they actually describe?</div>
    <p>Accuracy, not precision. In everyday speech “precise” and “accurate” are near-synonyms; in ML they are two different ratios. The right follow-up questions are: what is the share of positives (the base rate), what does the flag-nothing baseline score, and what are precision and recall for the rare class?</p>
    <div class="sdeline"><b>As the engineer</b> Whenever someone quotes “accuracy” for an LLM guardrail, a hallucination detector or an abuse classifier, translate it. Is the thing rare? What does always-say-no score? How many positives stand behind the number? (Recall measured on 10 real positives wobbles by about ±0.13.) Your on-call team experiences precision (how many alerts are worth reading), your risk owner experiences recall (what slipped through).</div>`},
  {h:'The threshold is a dial you own', html:R`
    <p>Most classifiers output a probability, and a <b>threshold</b> turns it into a call. The default 0.5 is a habit, not a law. Lower it and you flag more: recall rises, precision falls. Raise it and you flag only the confident cases: precision rises, recall falls. For one model you slide along a trade-off; to improve both you need a better model. Here is a model on 20,000 rows with 5.5% positives (440 in the test set), and a made-up price list: a miss costs 100, a false alarm costs 5.</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, confusion_matrix
from sklearn.metrics import roc_auc_score, average_precision_score
X, y = make_classification(n_samples=20000, n_features=12, n_informative=5, weights=[0.95],
                           flip_y=0.01, class_sep=1.0, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
p = LogisticRegression(max_iter=2000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
print("ROC-AUC", round(roc_auc_score(yte, p), 3), " PR-AUC", round(average_precision_score(yte, p), 3),
      " positive rate", yte.mean().round(3))
print("threshold  precision  recall  missed  false-alarms  cost(miss=100, alarm=5)")
for t in [0.1, 0.3, 0.5, 0.9]:
    h = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(yte, h).ravel()
    print(f"{t:8.1f}  {precision_score(yte, h):9.2f}  {recall_score(yte, h):6.2f}  "
          f"{fn:6d}  {fp:12d}  {100*fn + 5*fp:8d}")
~~~
    ~~~out
ROC-AUC 0.929  PR-AUC 0.795  positive rate 0.055
threshold  precision  recall  missed  false-alarms  cost(miss=100, alarm=5)
     0.1       0.50    0.82      80           367      9835
     0.3       0.79    0.71     127            84     13120
     0.5       0.91    0.64     157            28     15840
     0.9       0.99    0.34     292             2     29210
~~~
    <p>Same model, four very different behaviours. At 0.9 it is nearly always right when it speaks (precision 0.99) but misses two-thirds of the positives. With these prices the <i>cheapest</i> setting is 0.1, not the default 0.5: the model should raise many more alarms, because a miss costs twenty false alarms. Pick the threshold on validation data with real costs, and revisit it when the world changes. Slide the threshold in the lab and watch the four boxes move, then switch the curve view to see all thresholds at once.</p>`},
  {lab:'metrics'},
  {h:'One curve for every threshold: ROC, AUC, and when it flatters you', html:R`
    <p>Rather than pick a threshold, sweep all of them. The <b>ROC curve</b> plots recall (true-positive rate) against the false-positive rate as the threshold slides; a useless scorer lies on the diagonal, a perfect one hugs the top-left corner. Its area, <b>AUC</b>, has a lovely plain meaning: <i>pick one random positive and one random negative; AUC is the probability the model scores the positive higher.</i> It judges ranking, independent of any threshold. Six examples make it concrete.</p>
    ~~~python
import numpy as np
from sklearn.metrics import roc_auc_score
y = np.array([1, 1, 0, 1, 0, 0]); s = np.array([0.9, 0.7, 0.6, 0.4, 0.3, 0.1])
pairs = [(a > b) for a in s[y==1] for b in s[y==0]]
print("positive outscores negative in", sum(pairs), "of", len(pairs), "pairs ->",
      round(sum(pairs)/len(pairs), 3), round(roc_auc_score(y, s), 3))
~~~
    ~~~out
positive outscores negative in 8 of 9 pairs -> 0.889 0.889
~~~
    <p>Now the catch. The 5.5%-positive model above has ROC-AUC 0.929, which sounds superb, but its <b>precision–recall</b> summary (PR-AUC) is a sober 0.795, and the baseline for PR-AUC is the positive rate (0.055), not 0.5. They disagree because the false-positive rate divides false alarms by the huge pool of negatives, so thousands of false alarms still look tiny; precision divides them by the alerts a human actually has to read. With rare positives, trust the precision–recall view.</p>`},
  {h:'Can you trust the number? Calibration', html:R`
    <p>When a model says “80% sure”, is it right about 80% of the time on all the cases where it says that? If yes it is <b>calibrated</b>. Calibration matters whenever the <i>number</i> is used, not just the order: “auto-approve above 95% confidence”, “escalate to a human below 60%”, or picking a threshold from costs as above. You check it by grouping predictions into bins (0–10%, 10–20%, …) and comparing the average claim in each bin with how often it came true. Accuracy and AUC do not care about this at all, so a model can be accurate and badly calibrated.</p>
    <p>Overfit models are classically over-confident. Train a nearly unrestrained model on only 150 rows with 40 features, then check it on 2,000 other rows. The one-number repair is <b>temperature scaling</b>: divide the scores by a single number $T$ (chosen on validation data), which softens the probabilities without changing which side of 0.5 any case falls on.</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
X, y = make_classification(n_samples=4000, n_features=40, n_informative=8, n_redundant=0,
                           class_sep=0.8, flip_y=0.05, random_state=2)
# 150 rows, 40 features, almost no leash
m = LogisticRegression(alpha=1e-6, max_iter=20000).fit(X[:150], y[:150])
z_val, z_te = m.decision_function(X[150:2000]), m.decision_function(X[2000:])
p = 1 / (1 + np.exp(-z_te))
print(f"claims {np.maximum(p, 1-p).mean():.0%} confident, "
      f"is right {((p > .5) == y[2000:]).mean():.0%} of the time")
# one number T, fitted on validation data
T = min(np.linspace(0.5, 40, 800), key=lambda t: log_loss(y[150:2000], 1/(1+np.exp(-z_val/t))))
q = 1 / (1 + np.exp(-z_te / T))
print(f"after dividing the scores by T={T:.1f}: claims {np.maximum(q, 1-q).mean():.0%}, "
      f"still right {((q > .5) == y[2000:]).mean():.0%}")
~~~
    ~~~out
claims 96% confident, is right 69% of the time
after dividing the scores by T=13.6: claims 69%, still right 69%
~~~
    <p>The raw model claims 96% and is right 69%; after one fitted number its claim matches its record, with identical accuracy. The ranking never changed, only the honesty of the confidence.</p>
    <div class="callout"><b>In LLMs</b> The “temperature” knob you met in the softmax lab is this same idea. Pre-trained language models tend to have decent next-word probabilities; after preference tuning they usually become over-confident. A model that says “I am 95% sure” in words should be checked the same way: collect held-out questions, group by stated confidence, and see how often it was right.</div>
    <div class="sdeline"><b>As the engineer</b> If your app acts on confidence (abstain, escalate, auto-send), calibrate that confidence on a held-out set first. Then re-check after every model or prompt change, because the calibration does not carry over.</div>`}],
 terms:[
  ['Confusion matrix','The four boxes: caught (TP), false alarm (FP), missed (FN), rightly ignored (TN).'],
  ['Accuracy','Share of all calls that were right. Misleading when the positive class is rare.'],
  ['Precision','Of the cases I flagged, the share that were really positive. Not accuracy.'],
  ['Recall','Of the really positive cases, the share I found.'],
  ['Threshold','The probability cut-off above which a case is called positive.'],
  ['AUC','The chance that a random positive is scored higher than a random negative.'],
  ['Calibration','Whether “80% sure” really means right 80% of the time.']],
 takeaways:[
  'Accuracy counts every box; precision looks only at what you flagged; recall looks only at what was really positive. They answer different questions.',
  'When the positive class is rare, always compare with “flag nothing” and report precision and recall.',
  'The threshold is a product decision: choose it from validation data and real costs of each kind of mistake.',
  'A confidence number is only useful if it is calibrated, and calibration is checked separately from accuracy.'],
 links:[['MLU-Explain — Precision and Recall','https://mlu-explain.github.io/precision-recall/'],['MLU-Explain — ROC and AUC','https://mlu-explain.github.io/roc-auc/'],['scikit-learn — Probability calibration','https://scikit-learn.org/stable/modules/calibration.html']],
 check:[
  ['Your alerting model flags 200 events a day. 30 are real incidents; 10 other real incidents were not flagged. Compute precision and recall, and say which one the on-call engineers feel.', R`<p>Precision $=30/200=15\%$; recall $=30/(30+10)=75\%$. The on-call team feels precision: 85% of what wakes them is noise, which breeds alert fatigue. The risk owner feels recall: a quarter of real incidents slipped through. To fix the first you raise the threshold or improve the model; to fix the second you lower it. Decide using the cost of a missed incident against the cost of wasted attention.</p>`],
  ['A fraud model has ROC-AUC 0.95 on data with 0.5% positives, yet reviewers say they drown in false alarms. How can both be true, and what number would you look at?', R`<p>ROC divides false alarms by the huge number of negatives, so even thousands of false alarms leave the false-positive rate tiny and AUC high. Reviewers experience precision: false alarms divided by what they have to read. With 0.5% positives, a good-looking ROC can still come with single-digit precision at the recall you need. Look at the precision–recall curve (PR-AUC) and precision at the recall you need.</p>`],
  ['A support bot says “90% confident” on 100 cases you have checked, and 70 are right. Is it calibrated, and what do you do?', R`<p>No: it says 0.9 but is right 0.7 of the time, so it is over-confident in that range and its “90%” should not be trusted as a probability. Collect enough held-out cases across all confidence levels, then recalibrate (temperature scaling or isotonic regression) so a stated 90% comes true about 90% of the time. The ranking of cases is unaffected; only the numbers are corrected. Do this before wiring any threshold such as “auto-send above 90%”.</p>`]]};

/* ------------------------------------------------------------------ 7 */
const S7={id:'diagnose',title:'Bias, variance, and validating honestly',
 hook:'Your model is not good enough. More data? A bigger model? Better features? Each guess costs a week. Is there a cheap experiment that tells you which lever to pull?',
 blocks:[
  {h:'Two ways to miss a target', html:R`
    <p>Imagine a thousand people, each handed their own random training set from the same world, each fitting the same kind of model. Lay all thousand fitted curves on top of each other and look at one spot. Two different things can be wrong, plus a third you cannot touch.</p>
    <ul><li><b>Bias.</b> Even the <i>average</i> of the thousand curves is off, because the model family is too rigid for the truth (a straight line chasing a wave). Everyone misses the same way. In archery: arrows in a tight group, but not on the bullseye. This is <b>underfitting</b>.</li>
    <li><b>Variance.</b> The curves scatter wildly depending on which sample they saw; the model chases the quirks of its own sample. In archery: arrows spread all around the bullseye. This is <b>overfitting</b>.</li>
    <li><b>Noise.</b> Wind. The answer itself is partly random, and no archer, however skilled, shoots below that floor.</li></ul>
    <p>For squared error, the three simply add: <b>error = bias² + variance + noise</b>. You can measure all three in a simulation, because there you know the truth. A wave plus noise of 0.09, 1,000 training sets of 20 points each, curves of increasing flexibility:</p>
    ~~~python
import numpy as np
rng = np.random.default_rng(0)
f = lambda x: np.sin(2*np.pi*x)
sigma, n, R = 0.3, 20, 1000
x = np.linspace(0, 1, n); xg = np.linspace(0, 1, 101)
for d in [1, 3, 12]:
    P = np.empty((R, len(xg)))
    for r in range(R):
        y = f(x) + rng.normal(0, sigma, n)                 # a fresh training set from the same world
        P[r] = np.polynomial.Polynomial.fit(x, y, d)(xg)
    print(f"degree {d:>2}: bias^2 {np.mean((P.mean(0) - f(xg))**2):.3f}  "
          f"variance {P.var(0).mean():.3f}  noise {sigma**2:.2f}")
~~~
    ~~~out
degree  1: bias^2 0.207  variance 0.008  noise 0.09
degree  3: bias^2 0.005  variance 0.016  noise 0.09
degree 12: bias^2 0.000  variance 0.074  noise 0.09
~~~
    <p>The straight line is nearly all bias (0.207 + 0.008 + 0.09 ≈ 0.31 in total). Three bends cut the bias to almost nothing for a small rise in variance: total 0.11, close to the unbeatable 0.09. Twelve bends have no bias left but the variance has climbed to 0.074 (total 0.16). More flexibility buys less bias and costs more variance; the best model sits at the sweet spot, and nothing beats the noise floor.</p>`},
  {h:'Reading the symptoms: learning curves', html:R`
    <p>On real data you do not know the truth, so you cannot compute bias and variance. But you can read their symptoms from <b>training error versus validation error as the amount of training data grows</b>. Same noisy wave, a rigid model (a line) and a flexible one (degree 9):</p>
    ~~~python
import numpy as np
from sklearn.model_selection import learning_curve, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 400); y = np.sin(2*np.pi*x) + rng.normal(0, 0.3, 400)
for d in (1, 9):
    pipe = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    n, tr, va = learning_curve(pipe, x.reshape(-1, 1), y, train_sizes=[40, 320],
                               cv=KFold(5, shuffle=True, random_state=0),
                               scoring="neg_mean_squared_error", shuffle=True, random_state=0)
    for s, a, b in zip(n, -tr.mean(1), -va.mean(1)):
        print(f"degree {d}, {s:3d} rows: train error {a:.3f}  validation error {b:.3f}")
~~~
    ~~~out
degree 1,  40 rows: train error 0.283  validation error 0.316
degree 1, 320 rows: train error 0.292  validation error 0.294
degree 9,  40 rows: train error 0.068  validation error 0.125
degree 9, 320 rows: train error 0.089  validation error 0.093
~~~
    <p>The <b>line</b> has both errors meeting at a high value (about 0.29) and eight times more data barely moves them: that is bias, and no amount of data fixes it. The <b>degree-9 curve</b> starts with a gap (0.068 against 0.125 with 40 rows) that closes as data grows (0.089 against 0.093 at 320), heading for the noise floor 0.09: its problem was variance, and data cured it.</p>
    <div class="ask"><b>Pause</b> Training error 0.02, validation error 0.40. Do you get more data, or build a richer model?</div>
    <p>More data, or a leash, or a simpler model, because a big gap with tiny training error is variance. A richer model would only memorise harder. If instead both errors were stuck near 0.40, you would do the opposite: richer model or better features, because more data of the same kind would not help.</p>
    <p>The cheat sheet: <b>curves converged and high → bias</b> (richer model, better features, a looser leash). <b>Big gap → variance</b> (more data, a tighter leash, a simpler model, fewer features, averaging many models, early stopping). <b>Both low and close → done.</b> <b>Stuck above a floor you dislike → the information is missing</b>: new features or better labels, not a bigger model.</p>
    <div class="sdeline"><b>As the engineer</b> The LLM-app version: if the system fails on a <i>kind</i> of question however you re-prompt (the model cannot do the task, or retrieval never fetches the fact), that is bias-like, and needs a stronger model, better retrieval or a tool. If it shines on the examples you tuned the prompt on and wobbles on paraphrases or from run to run, that is variance-like, and needs more varied examples, lower temperature or averaging.</div>`},
  {h:'Cross-validation: many mock exams', html:R`
    <p>One validation split has a weakness: its score depends on <i>which</i> rows happened to land in it, lucky or unlucky, and you spend a chunk of your data on it. <b>k-fold cross-validation</b> fixes both. Cut the training data into $k$ piles (say 5). Take pile 1 as the mock exam, train on piles 2–5, score. Then pile 2 is the exam, train on the rest; and so on. Every row gets to be an exam question exactly once and a study page four times. Report the <b>average and the spread</b> of the five scores. The cost is $k$ trainings.</p>
    <p>Use it to choose the flexibility of the curve on 60 noisy points:</p>
    ~~~python
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 60); y = np.sin(2*np.pi*x) + rng.normal(0, 0.3, 60)
for d in [1, 3, 6, 12]:
    pipe = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    cv = KFold(5, shuffle=True, random_state=0)
    s = -cross_val_score(pipe, x.reshape(-1, 1), y, cv=cv, scoring="neg_mean_squared_error")
    print(f"degree {d:>2}: error {s.mean():.3f} ± {s.std():.3f} across the 5 folds")
~~~
    ~~~out
degree  1: error 0.315 ± 0.080 across the 5 folds
degree  3: error 0.120 ± 0.030 across the 5 folds
degree  6: error 0.100 ± 0.020 across the 5 folds
degree 12: error 0.116 ± 0.042 across the 5 folds
~~~
    <p>The error plunges from 0.32 to about 0.12 by degree 3 and bottoms near 0.10, then drifts up. Degrees 3, 6 and 12 differ by less than the fold-to-fold wobble, so statistically it is a tie, and the sensible choice is the <b>simplest model that is about as good</b>. The spread column is a reminder that even cross-validation is noisy.</p>
    <p>The professional pattern, which ties sections 1, 2 and 7 together: lock a test set away; make <i>every</i> choice (model family, settings, features) by cross-validation inside the rest; put each preprocessing step in a pipeline so it is refitted inside every fold; refit the winner on all the development data; touch the test set <b>once</b>. For classification, split by class share (stratified); for people or documents, keep each group in one pile; for anything with time, always validate on the future of what you trained on.</p>`},
  {h:'Read the mistakes: error analysis', html:R`
    <p>Numbers tell you <i>whether</i> the model is wrong; only reading tells you <i>why</i>. After the metric, sort the validation rows by how badly the model missed and read the worst twenty with your own eyes. Put each into a bucket:</p>
    <ul><li><b>The label is wrong or ambiguous.</b> Fix the data, and be suspicious of the metric too.</li>
    <li><b>The information was never in the features.</b> No model can fix that; get a new feature or source.</li>
    <li><b>A systematic pocket.</b> The model fails on one kind of case (one region, one length, one language). That is a lead: a feature, more data of that kind, or a separate model.</li>
    <li><b>Just noise.</b> Some cases are genuinely unpredictable; know where that floor is.</li></ul>
    <p>The project at the end runs this on a toy table: the worst twenty errors turn out to be confident mistakes of two kinds, and since that data was generated with built-in randomness, no feature could fix them. On the real Titanic file the same reading finds actual structure to exploit.</p>
    <div class="sdeline"><b>As the engineer</b> This is the highest-value habit to carry into LLM work. Metric first, to know <i>if</i> it got better; then read about twenty failing traces, to know <i>why</i>. Bucket them (retrieval missed the document, prompt was ambiguous, label was wrong, genuine model limit), count, and fix the biggest bucket. Teams often get more from one afternoon of this than from swapping the model.</div>`}],
 terms:[
  ['Bias','Systematic error from a model too rigid for the truth: everyone misses the same way.'],
  ['Variance','How much the fitted model changes with the particular sample it saw.'],
  ['Noise floor','The randomness in the answer itself; no model can score below it.'],
  ['Learning curve','Training and validation error plotted against the amount of training data.'],
  ['Cross-validation','Rotate which pile is the mock exam, train on the rest, average the scores.'],
  ['Error analysis','Reading the worst mistakes and sorting them into causes.']],
 takeaways:[
  'Error = bias² + variance + noise. Flexibility trades bias for variance; the noise floor is fixed.',
  'Both errors high and converged → bias (richer model or features). Big train–validation gap → variance (data, leash, simpler model, ensemble).',
  'Cross-validation gives a steadier estimate than one split; read its spread and prefer the simplest model within the noise of the best.',
  'After the metric, read the worst errors: that is where the next improvement comes from.'],
 links:[['MLU-Explain — The Bias-Variance Tradeoff','https://mlu-explain.github.io/bias-variance/'],['MLU-Explain — Cross Validation','https://mlu-explain.github.io/cross-validation/'],['Karpathy — A Recipe for Training Neural Networks','http://karpathy.github.io/2019/04/25/recipe/']],
 check:[
  ['Training error is 0.02 and validation error is 0.40. Which of bias or variance is the problem? Would ten times more training data likely help?', R`<p>Variance: a tiny training error with a huge gap is memorising. More data usually helps, as the degree-9 learning curve showed (gap 0.068 vs 0.125 at 40 rows shrinking to 0.089 vs 0.093 at 320). If both errors had been stuck near 0.40, it would be bias, and more data of the same kind would not help.</p>`],
  ['Cross-validated errors: model A 0.100 ± 0.020, model B 0.116 ± 0.042, model C 0.120 ± 0.030 (C is by far the simplest). Which do you choose?', R`<p>The differences (0.016 and 0.020) are smaller than the fold-to-fold wobble, so the data cannot separate them. Choose the simplest, C: it is about as good and has the least room to overfit, is cheaper to run and easier to explain. Only prefer A if you have a reason beyond a gap that small.</p>`],
  ['You read your worst 20 validation errors and 14 turn out to be mislabelled training or validation examples. What do you do, and what does it say about your metric?', R`<p>Fix or clean the labels first: a better model cannot beat bad answers, and it may even be learning the wrong thing. It also means your metric understates the model, and may mislead comparisons, because part of the “error” is in the answer key. Re-label that bucket (and look for the same problem elsewhere), then re-measure before touching the model.</p>`]]};

/* ------------------------------------------------------------------ 8 */
const S8={id:'features',title:'What the model sees, and what to carry into the build',
 hook:'Same data, same kind of model. One teammate scores 55%, which is a coin flip, and another scores 97%, only by changing which columns go in. What did she do?',
 blocks:[
  {h:'Give the model shapes it can use', html:R`
    <p>A logistic regression draws a straight line. Put one class as a ring around the other and no straight line separates them, so it is stuck at chance. Now add <b>one</b> column, the squared distance from the centre, and try again:</p>
    ~~~python
import numpy as np
from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = make_circles(n_samples=600, noise=0.12, factor=0.45, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
aug = lambda X: np.c_[X, (X**2).sum(1)]       # extra column: squared distance from the centre
print("raw (x1, x2)         :", round(LogisticRegression().fit(Xtr, ytr).score(Xte, yte), 3))
print("plus distance column :",
      round(LogisticRegression().fit(aug(Xtr), ytr).score(aug(Xte), yte), 3))
~~~
    ~~~out
raw (x1, x2)         : 0.55
plus distance column : 0.972
~~~
    <p>From 55% to 97.2% with one extra column. In the new coordinate the inner ring has small values and the outer ring large ones, so a single cut separates them, and a straight cut in the new space is a circle in the old one. The model did not get smarter; it got a better view. (A class defined by “x₁ and x₂ have the same sign” is the same story: it is hopeless for a line, and the product x₁·x₂ makes it easy.) Try it below: choose a pattern, tick features, and watch the probability map bend.</p>`},
  {lab:'feat'},
  {h:'The everyday moves', html:R`
    <p>Most feature engineering is a short list of moves, each fixing a specific mismatch between data and model:</p>
    <ul><li><b>Different scales</b> (dollars next to years): standardise. Anything built on distances or penalties (k-means, PCA, ridge, neural nets) needs it; trees do not care.</li>
    <li><b>Skewed numbers</b> (prices, counts, durations): take a logarithm, so one huge value stops dominating.</li>
    <li><b>Categories</b> (country, colour): one-hot encode (one 0/1 column per category), so you do not invent an order such as red &lt; green &lt; blue. With thousands of categories (zip code, user id) use learned embeddings, or target encoding done <i>inside</i> each training fold, because computing it on all rows is a leak.</li>
    <li><b>Missing values:</b> fill with a typical value <i>and</i> add a “was missing” flag, because missingness is often informative.</li>
    <li><b>Curves and interactions:</b> squares, products, ratios (debt ÷ income), bins.</li>
    <li><b>Dates:</b> hour, weekday, month; and for cycles use a sine and cosine, since 23:00 and 01:00 are close even though 23 and 1 are not.</li>
    <li><b>Text and images:</b> embeddings from a pretrained model do this step for you.</li></ul>
    <p>A neural network learns this transformation itself, layer by layer, which is why deep learning replaced hand-made features for images, sound and text. For a table with a few dozen columns, good hand-made features plus boosted trees remain very hard to beat.</p>
    <div class="sdeline"><b>As the engineer</b> What the model sees is all it can know. In an LLM app the equivalent of feature engineering is <i>context engineering</i>: what you retrieve and put in the prompt is the feature set. If the fact is not in the context, the model cannot use it, and if a field would not exist at the moment of the real request, it must not be in your eval context either (the leak rule of section 2).</div>`},
  {h:'Putting it together: the habits that transfer', html:R`
    <p>Models change every year; the habits below do not. Each classical habit has a direct twin in LLM-app work.</p>
    <table><tr><th>when building a classical model</th><th>when building an LLM app</th></tr>
    <tr><td>Lock a test set away; choose on validation</td><td>A quarantined eval set you do not tune against; refresh it when it is worn out</td></tr>
    <tr><td>Dumb baseline first</td><td>Plainest prompt, keyword search, a regex, the previous model</td></tr>
    <tr><td>Check for leakage</td><td>Is the answer in a few-shot example, in the retrieved context, in the judge prompt, or in the model’s training text?</td></tr>
    <tr><td>Error bars (~1/√n)</td><td>50 cases give about ±10 points: collect more, or only trust big gaps, and repeat runs</td></tr>
    <tr><td>Precision and recall, not accuracy</td><td>Hallucination, abuse and PII detectors; retrieval recall@k against noise in the context</td></tr>
    <tr><td>Threshold from real costs</td><td>When to answer, abstain, escalate to a human, or call the bigger model</td></tr>
    <tr><td>Calibration</td><td>Is “I am 90% sure”, or a token probability, actually right 90% of the time?</td></tr>
    <tr><td>Bias vs variance, learning curves</td><td>Can’t do the task (needs a better model, retrieval, tool) vs unstable across runs and phrasings</td></tr>
    <tr><td>Error analysis</td><td>Read twenty failing traces, bucket, fix the biggest bucket</td></tr></table>
    <div class="ask"><b>Pause</b> You inherit an LLM app that has never been evaluated. What do you do on Monday?</div>
    <p>Collect 50 to 100 real inputs, write down what a good answer looks like, score the plainest possible baseline, then read the failures. Everything else, including model choice, comes after you can measure.</p>`}],
 terms:[
  ['Feature engineering','Transforming raw data into inputs that make the pattern easy for the model.'],
  ['One-hot encoding','Turning a category into a row of 0/1 columns, one per category.'],
  ['Standardising','Rescaling a column to mean 0 and a spread of 1 so units stop dominating.'],
  ['Target encoding','Replacing a category by the average answer for it. Leaks unless done inside each training fold.'],
  ['Context engineering','Choosing what information goes into an LLM prompt: the feature set of an LLM app.']],
 takeaways:[
  'A model can only use what it is shown, in a form it can express; one well-chosen column can turn chance into 97%.',
  'Scale, log, one-hot, flag missing values, add interactions and dates: a short list of moves covers most tables.',
  'Anything computed from the answer, or from the test rows, is a leak; put it inside the pipeline.',
  'The classical habits (locked test set, baseline, leak hunt, error bars, precision and recall, calibration, error analysis) are exactly the habits of evaluating LLM apps.'],
 links:[['scikit-learn — Preprocessing data','https://scikit-learn.org/stable/modules/preprocessing.html'],['Chris Olah — Neural Networks, Manifolds, and Topology','https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/'],['Eugene Yan — Patterns for Building LLM-based Systems and Products','https://eugeneyan.com/writing/llm-patterns/']],
 check:[
  ['A linear model is at chance on data where the class depends on whether two inputs have the same sign. Which engineered feature rescues it, and why?', R`<p>The product of the two inputs. It is positive when the signs match and negative when they differ, so in that new column a single threshold at 0 separates the classes, which a straight line in the original two inputs cannot do. (On a test run the model went from about 50% to about 97%.)</p>`],
  ['You compute each country’s average label (target encoding) on the whole training set and then cross-validate. CV shows 95%, production 70%. What happened and how do you fix it?', R`<p>Each row’s encoded value was computed using its own label (and the labels of the rows that were later “held out”), so the feature leaks the answer and CV is flattering. Compute the encoding inside each training fold only, from that fold’s rows, ideally with smoothing for rare countries, which a Pipeline does automatically.</p>`],
  ['Your RAG eval is 50 questions written by the engineer who built the prompt, who has since tweaked it 30 times against that set and reports 91%. Name the classical mistakes and a better plan.', R`<p>Tuning on the test set (30 peeks make it a validation set that is now over-used, so the best of 30 is optimistic), a tiny sample (±8 points on 50 cases), and likely leakage (the author wrote the questions with knowledge of what the prompt and documents contain). Better: split off a quarantined set written by someone else and drawn from real traffic, tune on a separate dev set, report the quarantined score once with an error bar, then read the failures.</p>`]]};

const NEXT=R`<p>Build the roadmap project: <b>Titanic or House Prices, with a proper validation split and error analysis</b>. Download <code>train.csv</code> from the Kaggle competition page and read it with pandas. Below is the whole recipe on a toy Titanic-like table, so you can see every step run before you swap in the real file.</p>
  <ol><li><b>Make a dumb baseline first.</b> “Everyone survives” (or the average price). Write its score down: it is the bar.</li>
  <li><b>Split properly.</b> Lock a test set away and do not touch it until step 5. Use 5-fold cross-validation on the rest, keeping class shares equal.</li>
  <li><b>Put the cleaning in a pipeline:</b> fill missing values, scale numbers, one-hot encode categories, all fitted only on training folds. Try a logistic (or ridge) regression and compare it with the baseline.</li>
  <li><b>Upgrade to gradient-boosted trees.</b> Compare cross-validated scores, and keep the simpler model unless the boosted one wins by more than the fold-to-fold wobble.</li>
  <li><b>Read the 20 worst errors and write down why.</b> Sort by how wrong the prediction was, bucket the cases (bad labels, missing information, a systematic pocket, plain noise), then score the test set once.</li></ol>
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

# a toy Titanic-like table: 900 passengers, 20% of ages missing (swap in the real train.csv later)
rng = np.random.default_rng(42); n = 900
df = pd.DataFrame({"pclass": rng.choice([1, 2, 3], n, p=[.25, .25, .5]),
                   "sex": rng.choice(["female", "male"], n, p=[.35, .65]),
                   "age": rng.normal(30, 13, n).clip(1, 80).round(0),
                   "sibsp": rng.poisson(0.5, n),
                   "fare": rng.lognormal(2.8, 0.9, n).round(2)})
logit = (-0.3 + 2.4*(df.sex == "female") - 0.9*(df.pclass - 2)
         - 0.025*(df.age - 30) - 0.3*df.sibsp + rng.normal(0, 0.6, n))
df["survived"] = (rng.random(n) < 1/(1 + np.exp(-logit))).astype(int)
df.loc[rng.random(n) < 0.2, "age"] = np.nan
X, y = df.drop(columns="survived"), df["survived"]
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                random_state=0)   # the test set: locked away
cv = StratifiedKFold(5, shuffle=True, random_state=0)
num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
prep = ColumnTransformer([("num", num, ["age", "sibsp", "fare"]),
                          ("cat", OneHotEncoder(), ["sex", "pclass"])])
models = {"dumb baseline": DummyClassifier(strategy="most_frequent"),
          "logistic": make_pipeline(prep, LogisticRegression(max_iter=1000)),
          "boosted trees": make_pipeline(prep, HistGradientBoostingClassifier(
              max_depth=3, learning_rate=0.05, max_iter=150, random_state=0))}
for name, m in models.items():
    s = cross_val_score(m, X_dev, y_dev, cv=cv)
    print(f"{name:14s} {s.mean():.3f} ± {s.std():.3f}")
# error analysis: how wrong was each dev row? read the worst 20
p = models["logistic"].fit(X_dev, y_dev).predict_proba(X_dev)[:, 1]
worst = X_dev.assign(survived=y_dev, p_survive=p.round(2), wrong_by=np.abs(y_dev - p))
worst = worst.sort_values("wrong_by", ascending=False).head(20)
print(worst.groupby(["sex", "survived"]).size())
print(worst.head(3).to_string())
print("test set, touched once:", round(models["logistic"].score(X_test, y_test), 3))
~~~
  ~~~out
dumb baseline  0.528 ± 0.000
logistic       0.731 ± 0.056
boosted trees  0.717 ± 0.030
sex     survived
female  0           12
male    1            8
dtype: int64
     pclass     sex   age  sibsp   fare  survived  p_survive  wrong_by
414       1  female  16.0      0  35.15         0       0.96  0.962740
257       1  female   NaN      0  21.90         0       0.94  0.942405
646       1  female   NaN      0   3.54         0       0.94  0.937338
test set, touched once: 0.694
~~~
  <p><b>Reading the rehearsal.</b> The baseline gets 52.8%; logistic regression reaches 73.1%, and boosted trees do <i>not</i> beat it (71.7%): the gap is smaller than the fold-to-fold wobble (±0.03 to ±0.06). That is no accident: this toy data was generated from a logistic model, so the simple model is exactly right. On real data boosting often edges ahead, but the lesson is to let cross-validation decide and prefer the simpler model when they tie. The worst twenty are all confident mistakes of two kinds, women it was sure would survive who did not (12) and men it was sure would die who survived (8); in this toy data that is just built-in randomness. On the real file, look for titles in the names, family groups, cabin decks, shared tickets, impossible ages, and whether the errors cluster in a class or an age band. The final test score (69.4% on only 180 rows, so about ±7 points) is a little below the cross-validation estimate, as an honest once-only number often is.</p>
  <p><b>Done when</b> you have a cross-validated score for the baseline, a linear model and a boosted model on your real data, one test-set score reported once, and <b>one paragraph</b> explaining the 20 worst errors: what the model got wrong, why you think so, and what you would try next. Then on to deep learning, where the same habits (split, validate, restrain, diagnose) apply to neural networks.</p>`;

export default {
  id:'classical-ml',
  startAt:0,
  title:'Classical machine learning',
  summary:'How machines learn from examples, told as a story: how to tell a real result from a lucky one, lines and probabilities, trees and crowds, finding structure without answers, precision versus recall, and the habits of honest evaluation that carry straight over to LLM apps.',
  checkTitle:'Can you reason about it? Think first, then open the answer',
  termsTitle:'In plain words',
  labs:{...D.labs,...L},
  sections:[S0,S1,S2,S3,S4,S5,S6,S7,S8],
  next:NEXT
};
