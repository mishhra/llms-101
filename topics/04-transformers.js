// Topic 4 — Transformers and LLM internals.
import {col,alpha,cv,pos,line,arrow,txt,dot,slider,bind,val,read} from '../assets/labs.js';
const R = String.raw;

/* ---------------- shared helpers and data used by several labs ---------------- */
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const softmax=z=>{const m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s)};
const fmt=n=>n>=1e12?(n/1e12).toFixed(2)+'T':n>=1e9?(n/1e9).toFixed(2)+'B':n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(1)+'K':String(Math.round(n));
const gib=b=>b>=2**30?(b/2**30).toFixed(b>=2**34?0:2)+' GiB':b>=2**20?(b/2**20).toFixed(1)+' MiB':b>=2**10?(b/2**10).toFixed(1)+' KiB':Math.round(b)+' B';
const rng=seed=>{let s=seed>>>0||1;return()=>(s=(s*1664525+1013904223)>>>0)/4294967296};
const gauss=r=>Math.sqrt(-2*Math.log(r()||1e-9))*Math.cos(2*Math.PI*r());
const INP='background:var(--surface2);color:var(--txt);border:1px solid var(--line);border-radius:10px;padding:7px 10px;font:13px ui-monospace,Menlo,monospace';

// Parameter count of a decoder-only Transformer; fam 'gpt2' (biases, LayerNorm, learned positions, tied output) or 'llama' (no biases, RMSNorm, SwiGLU, untied output, optional grouped K/V heads).
function countParams(c){
  const {V,d,L,ff,fam}=c,kv=(c.kvH||c.H)*d/c.H;
  if(fam==='gpt2'){
    const attn=d*3*d+3*d+d*d+d, mlp=d*ff+ff+ff*d+d, bn=4*d;
    const o={emb:V*d,pos:c.ctx*d,attn:L*attn,mlp:L*mlp,blockNorm:L*bn,finalNorm:2*d,head:0};
    o.total=o.emb+o.pos+o.attn+o.mlp+o.blockNorm+o.finalNorm;return o;
  }
  const attn=2*d*d+2*d*kv, mlp=3*d*ff;
  const o={emb:V*d,pos:0,attn:L*attn,mlp:L*mlp,blockNorm:L*2*d,finalNorm:d,head:V*d};
  o.total=o.emb+o.attn+o.mlp+o.blockNorm+o.finalNorm+o.head;return o;
}
const kvBytesPerToken=(c,bytes=2)=>2*c.L*(c.kvH||c.H)*(c.d/c.H)*bytes;
const MODELS={
  gpt2s:{name:'GPT-2 small',fam:'gpt2',V:50257,ctx:1024,d:768,L:12,H:12,ff:3072},
  gpt2m:{name:'GPT-2 medium',fam:'gpt2',V:50257,ctx:1024,d:1024,L:24,H:16,ff:4096},
  gpt2l:{name:'GPT-2 large',fam:'gpt2',V:50257,ctx:1024,d:1280,L:36,H:20,ff:5120},
  gpt2xl:{name:'GPT-2 XL',fam:'gpt2',V:50257,ctx:1024,d:1600,L:48,H:25,ff:6400},
  l2_7:{name:'Llama-2 7B',fam:'llama',V:32000,d:4096,L:32,H:32,kvH:32,ff:11008},
  l3_8:{name:'Llama-3 8B',fam:'llama',V:128256,d:4096,L:32,H:32,kvH:8,ff:14336},
  l2_70:{name:'Llama-2 70B',fam:'llama',V:32000,d:8192,L:80,H:64,kvH:8,ff:28672}
};

// Real token pieces from tiktoken (cl100k_base and o200k_base). \xNN = a raw byte that is only a fragment of a multi-byte character.
const TOK=JSON.parse(R`[["English", "The cat sat on the mat and watched the rain fall.", 49, ["The", " cat", " sat", " on", " the", " mat", " and", " watched", " the", " rain", " fall", "."], ["The", " cat", " sat", " on", " the", " mat", " and", " watched", " the", " rain", " fall", "."]], ["Spanish", "El gato se sentó en la alfombra y miró caer la lluvia.", 56, ["El", " g", "ato", " se", " sent", "ó", " en", " la", " alf", "omb", "ra", " y", " mir", "ó", " ca", "er", " la", " ll", "uv", "ia", "."], ["El", " gato", " se", " sent", "ó", " en", " la", " alf", "ombra", " y", " mir", "ó", " caer", " la", " lluvia", "."]], ["Hindi", "बिल्ली चटाई पर बैठी और बारिश को गिरते हुए देखती रही।", 136, ["\\xE0\\xA4", "\\xAC", "\\xE0\\xA4\\xBF\\xE0\\xA4", "\\xB2", "\\xE0\\xA5\\x8D\\xE0\\xA4", "\\xB2", "ी", "\\x20\\xE0\\xA4", "\\x9A", "\\xE0\\xA4", "\\x9F", "\\xE0\\xA4\\xBE\\xE0\\xA4", "\\x88", " प", "र", "\\x20\\xE0\\xA4", "\\xAC", "\\xE0\\xA5", "\\x88", "\\xE0\\xA4", "\\xA0", "ी", "\\x20\\xE0\\xA4", "\\x94", "र", "\\x20\\xE0\\xA4", "\\xAC", "\\xE0\\xA4\\xBE\\xE0\\xA4", "\\xB0", "\\xE0\\xA4\\xBF\\xE0\\xA4", "\\xB6", " क", "ो", "\\x20\\xE0\\xA4", "\\x97", "\\xE0\\xA4\\xBF\\xE0\\xA4", "\\xB0", "त", "े", " ह", "ु", "\\xE0\\xA4", "\\x8F", "\\x20\\xE0\\xA4", "\\xA6", "\\xE0\\xA5\\x87\\xE0\\xA4", "\\x96", "त", "ी", "\\x20\\xE0\\xA4", "\\xB0", "ह", "ी", "\\xE0\\xA5", "\\xA4"], ["ब", "िल", "्ली", " च", "ट", "ाई", " पर", " बैठ", "ी", " और", " बारिश", " को", " गिर", "ते", " हुए", " देख", "ती", " रही", "।"]], ["Japanese", "猫はマットの上に座って、雨が降るのを眺めていた。", 72, ["\\xE7", "\\x8C", "\\xAB", "は", "マ", "ット", "の", "上", "に", "\\xE5\\xBA", "\\xA7", "って", "、", "\\xE9\\x9B", "\\xA8", "が", "\\xE9\\x99", "\\x8D", "る", "の", "を", "\\xE7\\x9C", "\\xBA", "め", "て", "い", "た", "。"], ["猫", "は", "マ", "ット", "の", "上", "に", "座", "って", "、", "雨", "が", "降", "る", "の", "を", "\\xE7\\x9C", "\\xBA", "め", "て", "いた", "。"]], ["Python", "def add(a, b):\n    return a + b\n\nprint(add(2, 3))", 49, ["def", " add", "(a", ",", " b", "):\n", "   ", " return", " a", " +", " b", "\n\n", "print", "(add", "(", "2", ",", " ", "3", "))"], ["def", " add", "(a", ",", " b", "):\n", "   ", " return", " a", " +", " b", "\n\n", "print", "(add", "(", "2", ",", " ", "3", "))"]], ["JSON", "{\"name\": \"Asha\", \"age\": 31, \"tags\": [\"ml\", \"llm\"]}", 50, ["{\"", "name", "\":", " \"", "A", "sha", "\",", " \"", "age", "\":", " ", "31", ",", " \"", "tags", "\":", " [\"", "ml", "\",", " \"", "ll", "m", "\"]}"], ["{\"", "name", "\":", " \"", "A", "sha", "\",", " \"", "age", "\":", " ", "31", ",", " \"", "tags", "\":", " [\"", "ml", "\",", " \"", "ll", "m", "\"]", "}"]], ["Digits", "3141592653589793238462643383279", 31, ["314", "159", "265", "358", "979", "323", "846", "264", "338", "327", "9"], ["314", "159", "265", "358", "979", "323", "846", "264", "338", "327", "9"]], ["Emoji", "I love it 😀🔥🚀", 22, ["I", " love", " it", " 😀", "\\xF0\\x9F", "\\x94", "\\xA5", "\\xF0\\x9F", "\\x9A", "\\x80"], ["I", " love", " it", " 😀", "🔥", "\\xF0\\x9F\\x9A", "\\x80"]]]`);

/* three.js scene helper for point-cloud labs */
async function scene3(host,cam=[5.5,4,7.5],target=[0,0,0]){
  const THREE=await import('three');const {OrbitControls}=await import('three/addons/controls/OrbitControls.js');
  const W=host.clientWidth||860,H=host.clientHeight||440;
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));renderer.setSize(W,H);host.appendChild(renderer.domElement);
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(40,W/H,.1,200);camera.position.set(...cam);
  const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.08;controls.target.set(...target);
  scene.add(new THREE.HemisphereLight(0xffffff,0x888888,1.2));const sun=new THREE.DirectionalLight(0xffffff,1);sun.position.set(5,9,6);scene.add(sun);
  let vis=true;new IntersectionObserver(es=>{vis=es[0].isIntersecting}).observe(host);
  const tick=()=>{if(!host.isConnected){renderer.dispose();renderer.forceContextLoss();return}requestAnimationFrame(tick);if(!vis)return;controls.update();renderer.render(scene,camera)};
  new ResizeObserver(()=>{const w=host.clientWidth,h=host.clientHeight;if(w&&h){renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix()}}).observe(host);
  requestAnimationFrame(tick);
  const label=(s,color,size=.42)=>{const c=document.createElement('canvas');c.width=256;c.height=64;const g=c.getContext('2d');g.font='600 34px system-ui,sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillStyle=color;g.fillText(s,128,34);
    const sp=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),transparent:true,depthTest:false}));sp.scale.set(size*4,size,1);sp.renderOrder=6;return sp};
  const seg=(a,b,color,r=.025)=>{const d=new THREE.Vector3().subVectors(b,a),m=new THREE.Mesh(new THREE.CylinderGeometry(r,r,d.length(),8),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.95,depthTest:false}));
    m.position.copy(a).addScaledVector(d,.5);m.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),d.normalize());m.renderOrder=4;return m};
  const ball=(p,color,r=.09)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(r,20,14),new THREE.MeshStandardMaterial({color,roughness:.35}));m.position.copy(p);return m};
  return {THREE,scene,camera,controls,renderer,label,seg,ball};
}

const labs={
gptmap:{html:`<div class="lab"><h3>Lab · Follow one prompt through a GPT</h3><p class="hint">Pick a real model configuration and a prompt length. The text under each stage is the <b>shape</b> of the tensor (a grid of numbers) leaving it; the bar underneath shows where the model's parameters live. Every Transformer LLM is this same assembly line with different sizes.</p><canvas></canvas>
<div class="ctl"><label>model <select id="m"></select></label>${slider('T','prompt length T',1,1024,1,5)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,330),sel=root.querySelector('#m');
 sel.innerHTML=Object.entries(MODELS).map(([k,m])=>`<option value="${k}">${m.name}</option>`).join('');
 function draw(){const c=col(),M=MODELS[sel.value],T=val(root,'T'),P=countParams(M);x.clearRect(0,0,x.W,x.H);
  const blk=P.attn+P.mlp+P.blockNorm,tied=M.fam==='gpt2';
  const S=[['Token ids',`(${T})`,'integers',0,c.mut],['Embedding',`(${T}, ${M.d})`,fmt(P.emb+P.pos),P.emb+P.pos,c.acc],['Block × '+M.L,`(${T}, ${M.d})`,fmt(blk),blk,c.org],['Final norm',`(${T}, ${M.d})`,fmt(P.finalNorm),P.finalNorm,c.mut],['Unembed',`(${T}, ${fmt(M.V)})`,tied?'tied to embed':fmt(P.head),P.head,c.red],['Softmax','last row → (V)','probabilities',0,c.pur]];
  const bw=98,gap=22,x0=12;
  S.forEach((s,i)=>{const X=x0+i*(bw+gap),big=i===2,y=big?40:62,h=big?120:76;
   x.fillStyle=alpha(s[4],.16);x.strokeStyle=s[4];x.lineWidth=1.6;x.beginPath();x.roundRect(X,y,bw,h,12);x.fill();x.stroke();
   x.textAlign='center';txt(x,s[0],X+bw/2,big?58:y+30,c.txt,'600 13px system-ui,sans-serif');
   if(big){[['Attention',72],['MLP',108]].forEach(([n,yy])=>{x.fillStyle=alpha(c.org,.3);x.beginPath();x.roundRect(X+10,yy+4,bw-20,26,8);x.fill();txt(x,n,X+bw/2,yy+22,c.txt,'12px system-ui,sans-serif')})}
   txt(x,s[1],X+bw/2,184,c.txt,'12px ui-monospace,Menlo,monospace');txt(x,s[2],X+bw/2,202,c.mut,'11.5px system-ui,sans-serif');x.textAlign='left';
   if(i<5)arrow(x,X+bw+3,100,X+bw+gap-3,100,c.axis,2)});
  const bx=x0+2*(bw+gap);x.beginPath();x.moveTo(bx+8,40);x.bezierCurveTo(bx+8,8,bx+bw-8,8,bx+bw-8,40);x.strokeStyle=c.grn;x.lineWidth=2;x.setLineDash([5,4]);x.stroke();x.setLineDash([]);txt(x,'+ skip',bx+bw-2,24,c.grn,'11px system-ui,sans-serif');
  const seg=[['embeddings',P.emb+P.pos,c.acc],['attention',P.attn,c.org],['MLP',P.mlp,c.pur],['norms',P.blockNorm+P.finalNorm,c.mut],['output head',P.head,c.red]];let X=14,ty=240;
  seg.forEach(s=>{const w=(x.W-28)*s[1]/P.total;x.fillStyle=s[2];x.fillRect(X,ty,Math.max(w,0),22);X+=w});
  let lx=14;seg.forEach(s=>{dot(x,lx+5,ty+46,5,s[2]);const t=`${s[0]} ${(s[1]/P.total*100).toFixed(1)}%`;txt(x,t,lx+14,ty+50,c.txt,'12px system-ui,sans-serif');lx+=14+t.length*6.6+16});
  read(root,`<span class="c-acc">total ${fmt(P.total)} parameters</span><span>per-layer attention matrices: (${M.H}, ${T}, ${T}) = ${fmt(M.H*T*T)} scores</span><span>K/V stored per token: ${gib(kvBytesPerToken(M))} (fp16)</span>`)}
 bind(root,draw);sel.onchange=draw;reg(draw);draw()}},

bpe:{html:`<div class="lab"><h3>Lab · Watch byte-pair encoding learn a vocabulary</h3><p class="hint">Type any text. Every word starts as single characters plus an end-of-word marker <code>_</code>. Each step finds the most frequent <b>adjacent pair</b> across the whole text and fuses it into one new token. Press Step repeatedly: frequent chunks become single tokens and the token count falls. The table on the left shows the competing pairs and their counts.</p>
<textarea id="txt" rows="2" style="width:100%;${INP}">low low low low low lower lower newest newest newest newest newest newest widest widest widest</textarea>
<div class="ctl"><button id="step">Step: merge the best pair</button><button class="ghost" id="r5">+5 merges</button><button class="ghost" id="r20">+20 merges</button><button class="ghost" id="rst">Reset</button><label>tokenise a new word <input id="nw" type="text" value="lowest" style="width:120px;${INP}"></label></div>
<div style="display:grid;grid-template-columns:minmax(210px,1fr) 2fr;gap:18px;margin-top:14px"><div id="pairs"></div><div id="toks"></div></div><div class="read"></div></div>`,
init(root,reg){let words=[],merges=[],base=0;const $=s=>root.querySelector(s);
 function reset(){const t=$('#txt').value.trim().split(/\s+/).filter(Boolean),m=new Map();t.forEach(w=>m.set(w,(m.get(w)||0)+1));words=[...m].map(([w,f])=>({s:[...w,'_'],f}));merges=[];base=new Set(words.flatMap(w=>w.s)).size;draw()}
 const pairs=()=>{const m=new Map();words.forEach(w=>{for(let i=0;i<w.s.length-1;i++){const k=w.s[i]+'\u0001'+w.s[i+1];m.set(k,(m.get(k)||0)+w.f)}});return [...m].map(([k,f])=>[k.split('\u0001'),f])};
 const best=ps=>ps.reduce((b,p)=>!b||p[1]>b[1]?p:b,null);
 const apply=(s,a,b)=>{const o=[];for(let i=0;i<s.length;i++){if(i<s.length-1&&s[i]===a&&s[i+1]===b){o.push(a+b);i++}else o.push(s[i])}return o};
 function step(){const b=best(pairs());if(!b)return false;merges.push([b[0][0],b[0][1],b[1]]);words.forEach(w=>w.s=apply(w.s,b[0][0],b[0][1]));return true}
 function draw(){const c=col(),ps=pairs().sort((a,b)=>b[1]-a[1]),bs=best(pairs()),pal=[c.acc,c.org,c.pur,c.grn,c.red];
  const chip=(t,i)=>`<span class="chip" style="background:${alpha(pal[i%5],.2)}">${t.replace(/_/g,'␣')}</span>`;
  $('#pairs').innerHTML=`<h4 style="margin:0 0 6px;font-size:13px;color:var(--mut)">PAIR COUNTS (top 7)</h4><table class="tbl">${ps.slice(0,7).map((p,i)=>`<tr><td><code>${p[0][0]}</code> + <code>${p[0][1]}</code></td><td>${p[1]}</td><td class="c-grn">${bs&&p[0][0]===bs[0][0]&&p[0][1]===bs[0][1]?'← next':''}</td></tr>`).join('')||'<tr><td>nothing left to merge</td></tr>'}</table>
   <h4 style="margin:10px 0 6px;font-size:13px;color:var(--mut)">MERGES LEARNED</h4><div style="font:12.5px ui-monospace,Menlo,monospace;line-height:1.7">${merges.map((m,i)=>`${i+1}. ${m[0]} + ${m[1]} → <b>${m[0]+m[1]}</b> <span style="color:var(--mut)">(${m[2]})</span>`).join('<br>')||'<span style="color:var(--mut)">none yet</span>'}</div>`;
  const ids=new Map();let n=0;words.forEach(w=>w.s.forEach(t=>{if(!ids.has(t))ids.set(t,n++)}));
  $('#toks').innerHTML=`<h4 style="margin:0 0 6px;font-size:13px;color:var(--mut)">CURRENT TOKENISATION (word × count)</h4>`+words.map(w=>`<div style="margin:4px 0"><span style="display:inline-block;min-width:78px;color:var(--mut);font:12.5px ui-monospace,Menlo,monospace">${w.s.join('').replace(/_$/,'')} ×${w.f}</span>${w.s.map(t=>chip(t,ids.get(t))).join('')}</div>`).join('');
  let enc=[...($('#nw').value.trim().split(/\s+/)[0]||'')].concat('_');merges.forEach(m=>{enc=apply(enc,m[0],m[1])});
  const cnt=words.reduce((a,w)=>a+w.s.length*w.f,0),start=words.reduce((a,w)=>a+(w.s.join('').length)*w.f,0);
  read(root,`<span>merges: ${merges.length}</span><span>vocabulary: ${base} characters + ${merges.length} merges = ${base+merges.length}</span><span class="c-acc">tokens in text: ${start} → ${cnt}</span><span class="c-org">new word → ${enc.map(t=>t.replace(/_/g,'␣')).join(' | ')}</span>`)}
 $('#step').onclick=()=>{step();draw()};$('#r5').onclick=()=>{for(let i=0;i<5&&step();i++);draw()};$('#r20').onclick=()=>{for(let i=0;i<20&&step();i++);draw()};
 $('#rst').onclick=reset;$('#txt').oninput=reset;$('#nw').oninput=draw;reg(draw);reset()}},

tokcost:{html:`<div class="lab"><h3>Lab · What a request really costs: tokens, not characters</h3><p class="hint">These are <b>real token splits</b> produced by two OpenAI tokenizers (<code>cl100k_base</code> and the newer <code>o200k_base</code>). The first four rows are the same sentence in four languages. Pick a sample, flip the tokenizer, and set a price: an API bills by <b>tokens</b>, so equal-looking text can cost very different amounts. A <code>·</code> marks a leading space; <code>\\xNN</code> is a raw byte that is only a <i>fragment</i> of a multi-byte character.</p>
<div class="ctl"><label>sample <select id="s"></select></label><label>tokenizer <select id="t"><option value="3">cl100k_base (GPT-3.5/4)</option><option value="4">o200k_base (GPT-4o family)</option></select></label>${slider('p','price (USD per 1M tokens)',.1,20,.1,2.5)}${slider('q','requests per month (millions)',.1,20,.1,1)}</div>
<div id="chips" style="margin-top:12px;line-height:2.2"></div><div id="bars" style="margin-top:10px"></div><div class="read"></div></div>`,
init(root,reg){const $=s=>root.querySelector(s);$('#s').innerHTML=TOK.map((r,i)=>`<option value="${i}">${r[0]}</option>`).join('');
 const show=p=>p.replace(/\\x20/g,'·').replace(/ /g,'·').replace(/\n/g,'↵');
 function draw(){const c=col(),i=+$('#s').value,k=+$('#t').value,r=TOK[i],toks=r[k],chars=[...r[1]].length,pal=[c.acc,c.org,c.pur,c.grn,c.red];
  $('#chips').innerHTML=toks.map((t,j)=>`<span class="chip" style="background:${alpha(pal[j%5],.2)};white-space:pre">${show(t)}</span>`).join('');
  const per=TOK.map(s=>s[k].length*100/[...s[1]].length),mx=Math.max(...per),P=val(root,'p'),Q=val(root,'q');
  $('#bars').innerHTML=`<div style="font-size:12px;color:var(--mut);margin-bottom:4px">TOKENS PER 100 CHARACTERS (higher = more expensive per character)</div>`+TOK.map((s,j)=>`<div class="mbar"><span style="width:70px">${s[0]}</span><i style="width:${per[j]/mx*300}px;background:${j===i?c.org:c.acc};opacity:${j===i?1:.55}"></i><span>${per[j].toFixed(0)}</span></div>`).join('');
  const en=TOK[0][k].length;
  read(root,`<span>${chars} characters</span><span>${r[2]} UTF-8 bytes</span><span class="c-acc">${toks.length} tokens</span><span>${(chars/toks.length).toFixed(2)} chars/token</span>`+(i<4?`<span class="c-org">${(toks.length/en).toFixed(1)}× the English token count</span>`:'')+`<span class="c-red">cost per request ${(toks.length*P/1e6).toFixed(6)} USD</span><span class="c-red">${Q.toFixed(1)}M requests/month ≈ ${(toks.length*P*Q).toFixed(0)} USD</span>`)}
 bind(root,draw);['#s','#t'].forEach(s=>$(s).onchange=draw);reg(draw);draw()}},
embed3d:{html:`<div class="lab"><h3>Lab · Meaning as geometry: an embedding space you can walk around</h3><p class="hint">Toy 3-D word vectors, built by hand so the structure is visible (real embeddings have thousands of unlabelled dimensions). The people words differ along gender, royalty and age; each country sits next to its capital, shifted by the <i>same</i> "capital-of" offset. Choose a − b + c: the arrow b → a (orange) is a <i>relationship</i>; adding it to c lands the <b class="c-red">red ball</b> near the answer. Drag to orbit, scroll to zoom.</p><div class="three"></div>
<div class="ctl"><label>a <select id="a"></select></label><label>− b <select id="b"></select></label><label>+ c <select id="c"></select></label><button class="ghost" data-p="king,man,woman">king − man + woman</button><button class="ghost" data-p="Paris,France,Japan">Paris − France + Japan</button><button class="ghost" data-p="girl,boy,prince">girl − boy + prince</button></div><div class="read"></div></div>`,
init(root,reg){const host=root.querySelector('.three');
 const W={man:[-1,0,.5,'p'],woman:[1,0,.5,'p'],boy:[-1,0,-.8,'p'],girl:[1,0,-.8,'p'],king:[-1,1.7,.6,'r'],queen:[1,1.7,.6,'r'],prince:[-1,1.7,-.6,'r'],princess:[1,1.7,-.6,'r'],
  France:[-3.2,-1.4,-1.0,'c'],Japan:[-4.0,-2.3,.4,'c'],Germany:[-2.4,-2.6,1.1,'c']};const off=[.8,1.8,.6],r=rng(5);
 [['Paris','France'],['Tokyo','Japan'],['Berlin','Germany']].forEach(([cap,cn])=>{W[cap]=W[cn].slice(0,3).map((v,i)=>v+off[i]+(r()-.5)*.14).concat('k')});
 Object.keys(W).forEach(k=>{if(W[k].length===4&&W[k][3]!=='k'){W[k]=W[k].map((v,i)=>i<3?v+(r()-.5)*.1:v)}});
 const names=Object.keys(W),$=s=>root.querySelector(s);['a','b','c'].forEach(i=>$('#'+i).innerHTML=names.map(n=>`<option>${n}</option>`).join(''));
 const setSel=(a,b,c)=>{$('#a').value=a;$('#b').value=b;$('#c').value=c};setSel('king','man','woman');
 scene3(host,[4.6,2.9,5.8],[-1.2,.3,0]).then(S=>{const T=S.THREE,G=new T.Group();S.scene.add(G);
  const V=n=>new T.Vector3(W[n][0],W[n][2],W[n][1]),gcol=g=>({p:col().acc,r:col().pur,c:col().org,k:col().grn})[g];
  const clear=()=>{while(G.children.length){const o=G.children.pop();o.geometry&&o.geometry.dispose();o.material&&(o.material.map&&o.material.map.dispose(),o.material.dispose())}};
  function build(){clear();const c=col(),a=$('#a').value,b=$('#b').value,cc=$('#c').value;
   [[4,0,0],[0,2,0],[0,0,4]].forEach(e=>G.add(S.seg(new T.Vector3(-e[0],-e[1],-e[2]),new T.Vector3(e[0],e[1],e[2]),c.axis,.008)));
   names.forEach(n=>{const p=V(n);G.add(S.ball(p,gcol(W[n][3])));const l=S.label(n,c.txt);l.position.copy(p).add(new T.Vector3(0,.3,0));G.add(l)});
   const t=V(a).clone().sub(V(b)).add(V(cc)),tv=[t.x,t.z,t.y];
   G.add(S.seg(V(b),V(a),c.org,.03),S.seg(V(cc),t,c.org,.03),S.seg(V(a),t,c.mut,.012),S.seg(V(b),V(cc),c.mut,.012));
   const rb=S.ball(t,c.red,.15);G.add(rb);
   const rows=names.filter(n=>![a,b,cc].includes(n)).map(n=>{const v=V(n),d=v.distanceTo(t),cs=v.dot(t)/(v.length()*t.length()||1);return {n,d,cs}}).sort((p,q)=>p.d-q.d);
   const nn=V(rows[0].n);const halo=new T.Mesh(new T.SphereGeometry(.22,20,14),new T.MeshBasicMaterial({color:c.grn,transparent:true,opacity:.35,depthTest:false}));halo.position.copy(nn);halo.renderOrder=3;G.add(halo);
   read(root,`<span>${a} − ${b} + ${cc} = (${tv.map(v=>v.toFixed(2))})</span><span class="c-grn">nearest word: ${rows[0].n} (distance ${rows[0].d.toFixed(2)})</span><span>runner-up: ${rows[1].n} (${rows[1].d.toFixed(2)})</span><span>cosine to ${rows[0].n}: ${rows[0].cs.toFixed(3)}</span>`)}
  ['#a','#b','#c'].forEach(s=>$(s).onchange=build);root.querySelectorAll('[data-p]').forEach(bn=>bn.onclick=()=>{setSel(...bn.dataset.p.split(','));build()});
  reg(build);build()})}},

sinpe:{html:`<div class="lab"><h3>Lab · Sinusoidal position codes</h3><p class="hint">Left: the position-code matrix for 64 positions (rows) and <i>d</i> dimensions (columns); <b class="c-acc">teal</b> = positive, <b class="c-org">orange</b> = negative. Early columns flip fast (fine position), late columns barely change (coarse position), like the hands of a clock. Right: how similar position <i>p</i> is to every other position. The code is unique per position, and nearby positions look alike.</p><canvas></canvas><div class="ctl">${slider('d','embedding size d',16,128,16,64)}${slider('p','selected position p',0,63,1,10)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,330);
 const pe=(p,d)=>Array.from({length:d},(_,j)=>{const i=j>>1,a=p/Math.pow(10000,2*i/d);return j%2?Math.cos(a):Math.sin(a)});
 function draw(){const c=col(),d=val(root,'d'),p=val(root,'p');x.clearRect(0,0,x.W,x.H);const T=64,cw=300/d,ch=290/T,ox=20,oy=24;
  for(let t=0;t<T;t++){const v=pe(t,d);for(let j=0;j<d;j++){x.fillStyle=alpha(v[j]>0?c.acc:c.org,Math.abs(v[j]));x.fillRect(ox+j*cw,oy+t*ch,cw+.5,ch+.5)}}
  x.strokeStyle=c.red;x.lineWidth=1.8;x.strokeRect(ox-1,oy+p*ch-1,300+2,ch+2);txt(x,'dimension →',ox,16,c.mut,'11px system-ui');txt(x,'position ↓',ox+104,oy+290+14,c.mut,'11px system-ui');
  const px0=390,py0=40,pw=310,ph=250,pp=pe(p,d),sim=Array.from({length:T},(_,q)=>{const v=pe(q,d);return v.reduce((s,e,j)=>s+e*pp[j],0)/(d/2)});
  line(x,px0,py0+ph/2,px0+pw,py0+ph/2,c.axis);line(x,px0,py0,px0,py0+ph,c.axis);txt(x,'1',px0-14,py0+8,c.mut,'11px ui-monospace');txt(x,'0',px0-14,py0+ph/2+4,c.mut,'11px ui-monospace');txt(x,'−1',px0-20,py0+ph+4,c.mut,'11px ui-monospace');
  x.beginPath();sim.forEach((s,q)=>{const X=px0+q/(T-1)*pw,Y=py0+(1-(s+1)/2)*ph;q?x.lineTo(X,Y):x.moveTo(X,Y)});x.strokeStyle=c.acc;x.lineWidth=2.6;x.stroke();
  dot(x,px0+p/(T-1)*pw,py0+(1-(sim[p]+1)/2)*ph,6,c.red);txt(x,'similarity of position '+p+' to position q',px0,py0-14,c.txt,'600 12px system-ui');txt(x,'q →',px0+pw-24,py0+ph+22,c.mut,'11px system-ui');
  const s=k=>sim[clamp(p+k,0,T-1)];
  read(root,`<span>sim(p, p±1) = ${s(1).toFixed(3)}</span><span>sim(p, p±5) = ${s(5).toFixed(3)}</span><span>sim(p, p±20) = ${s(20).toFixed(3)}</span><span class="c-acc">sim(p, p) = ${sim[p].toFixed(3)} (always 1)</span>`)}
 bind(root,draw);reg(draw);draw()}},

rope:{html:`<div class="lab"><h3>Lab · Rotary position embedding (RoPE): positions as rotations</h3><p class="hint">RoPE splits a query or key vector into 2-D pairs and <b>rotates</b> each pair by (position × a frequency). Three pairs are shown, fast to slow. The <b class="c-acc">query q</b> sits at position <i>m</i>, the <b class="c-org">key k</b> at position <i>n</i>. Their dot product depends only on the <b>gap m − n</b>, never on where they sit: press "shift both" and the score does not move. Bottom: the total score as the gap changes.</p><canvas></canvas>
<div class="ctl">${slider('m','query position m',0,40,1,12)}${slider('n','key position n',0,40,1,9)}${slider('th','fastest rotation θ (rad per position)',.05,1.5,.05,.6)}<button class="ghost" id="sh">Shift both by +7</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,400),fq=[.9,2.2,.3],fk=[.2,1.1,-.5],ratio=[1,.3,.09];
 const S=(g,th)=>fq.reduce((s,a,i)=>s+Math.cos(g*th*ratio[i]+fq[i]-fk[i]),0);
 function draw(){const c=col(),m=val(root,'m'),n=val(root,'n'),th=val(root,'th');x.clearRect(0,0,x.W,x.H);
  const g=m-n,R0=62;let cs=[];
  for(let i=0;i<3;i++){const cx=120+i*240,cy=88,aq=fq[i]+m*th*ratio[i],ak=fk[i]+n*th*ratio[i];
   x.beginPath();x.arc(cx,cy,R0,0,7);x.strokeStyle=c.grid;x.lineWidth=1.5;x.stroke();line(x,cx-R0-8,cy,cx+R0+8,cy,c.grid);line(x,cx,cy-R0-8,cx,cy+R0+8,c.grid);
   const A=(a,k)=>[cx+Math.cos(a)*R0*k,cy-Math.sin(a)*R0*k];
   x.beginPath();x.arc(cx,cy,24,-aq,-ak,Math.sin(aq-ak)<0);x.strokeStyle=c.pur;x.lineWidth=2.4;x.stroke();
   arrow(x,cx,cy,...A(aq,1),c.acc,3);arrow(x,cx,cy,...A(ak,.9),c.org,3);
   const cc=Math.cos(aq-ak);cs.push(cc);txt(x,`pair ${i+1}  θ=${(th*ratio[i]).toFixed(3)}`,cx-52,cy-R0-16,c.txt,'600 12px ui-monospace,monospace');txt(x,'cos = '+cc.toFixed(2),cx-30,cy+R0+22,c.pur,'12px ui-monospace,monospace')}
  const px0=44,py0=205,pw=640,ph=150,Lm=40;line(x,px0,py0,px0,py0+ph,c.axis);const ym=3.2,Y=v=>py0+(1-(v+ym)/(2*ym))*ph,X=v=>px0+(v+Lm)/(2*Lm)*pw;
  line(x,px0,Y(0),px0+pw,Y(0),c.axis);line(x,X(0),py0,X(0),py0+ph,c.grid);
  x.beginPath();for(let v=-Lm;v<=Lm;v+=.25){const a=X(v),b=Y(S(v,th));v===-Lm?x.moveTo(a,b):x.lineTo(a,b)}x.strokeStyle=c.acc;x.lineWidth=2.4;x.stroke();
  line(x,X(g),py0,X(g),py0+ph,c.red,1.5,[4,4]);dot(x,X(g),Y(S(g,th)),6,c.red);
  txt(x,'total score q·k (sum of the three pairs) vs gap m − n',px0,py0-10,c.txt,'600 12px system-ui');txt(x,'gap −40',px0,py0+ph+16,c.mut,'11px system-ui');txt(x,'0',X(0)-3,py0+ph+16,c.mut,'11px system-ui');txt(x,'+40',px0+pw-24,py0+ph+16,c.mut,'11px system-ui');
  read(root,`<span>gap m − n = ${g}</span><span>pair scores: ${cs.map(v=>v.toFixed(2)).join(' + ')}</span><span class="c-red">total q·k = ${S(g,th).toFixed(3)}</span><span class="c-grn">depends on ${g}, not on (${m}, ${n}) individually</span>`)}
 bind(root,draw);root.querySelector('#sh').onclick=()=>{const mm=root.querySelector('#m'),nn=root.querySelector('#n');if(+mm.value+7<=40&&+nn.value+7<=40){mm.value=+mm.value+7;nn.value=+nn.value+7}else{mm.value=Math.max(0,+mm.value-33);nn.value=Math.max(0,+nn.value-33)}bind(root,draw);draw()};
 reg(draw);draw()}},
attn:{html:`<div class="lab"><h3>Lab · Build an attention pattern by hand</h3><p class="hint">Every token has a <b class="c-acc">query</b> ● (what it is looking for) and a <b class="c-org">key</b> ■ (what it offers), drawn here as 2-D points: <b>drag them</b>. Cell (<i>i</i>, <i>j</i>) of the grid is how much token <i>i</i> attends to token <i>j</i>: a softmax over the dot products q<sub>i</sub>·k<sub>j</sub>. Output<sub><i>i</i></sub> = Σ<sub><i>j</i></sub> weight × value<sub><i>j</i></sub>. Click a row to see its arithmetic; try the presets, then switch the causal mask on.</p><canvas></canvas>
<div class="ctl"><label>sentence <input id="sent" type="text" value="The cat sat on mat" style="width:210px;${INP}"></label><label><input type="checkbox" id="cm"> causal mask</label><label><input type="checkbox" id="sc" checked> divide by √d (d = 2)</label></div>
<div class="ctl"><button class="ghost" data-pr="prev">Previous-token head</button><button class="ghost" data-pr="self">Self head</button><button class="ghost" data-pr="first">First-token sink</button><button class="ghost" data-pr="flat">Uniform</button><label>values v<sub>j</sub> <span id="vs" style="display:flex;gap:4px"></span></label></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,410),$=s=>root.querySelector(s),r=rng(11);
 let toks=[],Q=[],K=[],V=[1,2,3,4,5,6],sel=1,drag=null;const cx=176,cy=214,U=64,ox=392,oy=84,cell=42;
 for(let i=0;i<6;i++){const s=document.createElement('input');s.type='number';s.step='0.5';s.value=V[i];s.style.cssText=INP+';width:52px;padding:4px 6px';s.oninput=()=>{V[i]=+s.value||0;draw()};$('#vs').appendChild(s)}
 const rnd=()=>[(r()-.5)*3,(r()-.5)*3];
 function setToks(){const w=$('#sent').value.trim().split(/\s+/).filter(Boolean).slice(0,6);toks=w.length<2?['a','b']:w;while(Q.length<toks.length){Q.push(rnd());K.push(rnd())}Q.length=K.length=toks.length;sel=Math.min(sel,toks.length-1);$('#vs').childNodes.forEach((e,i)=>e.style.display=i<toks.length?'':'none')}
 function preset(p){const n=toks.length,a=Math.PI/3;for(let i=0;i<n;i++){
   if(p==='prev'){K[i]=[1.9*Math.cos(i*a),1.9*Math.sin(i*a)];Q[i]=[1.9*Math.cos((i-1)*a),1.9*Math.sin((i-1)*a)]}
   if(p==='self'){const t=2*Math.PI*i/n;Q[i]=[1.7*Math.cos(t),1.7*Math.sin(t)];K[i]=[1.7*Math.cos(t),1.7*Math.sin(t)]}
   if(p==='first'){K[i]=i?[.25*Math.cos(i*2),.25*Math.sin(i*2)]:[1.9,0];Q[i]=[1.5,.35*(i-n/2)/n*2]}
   if(p==='flat'){Q[i]=[.1,0];K[i]=[.1,0]}}}
 function calc(){const n=toks.length,sc=$('#sc').checked?1/Math.SQRT2:1,cm=$('#cm').checked,D=[],S=[],A=[],O=[];
  for(let i=0;i<n;i++){const d=[],s=[];for(let j=0;j<n;j++){const q=Q[i][0]*K[j][0]+Q[i][1]*K[j][1];d.push(q);s.push(cm&&j>i?-Infinity:q*sc)}D.push(d);S.push(s);const a=softmax(s);A.push(a);O.push(a.reduce((u,w,j)=>u+w*V[j],0))}
  return{n,D,S,A,O,cm}}
 const P=v=>[cx+v[0]*U,cy-v[1]*U];
 function draw(){const c=col(),{n,D,A,O,cm}=calc();x.clearRect(0,0,x.W,x.H);
  for(let i=-2;i<=2;i++){line(x,cx+i*U,cy-2.2*U,cx+i*U,cy+2.2*U,c.grid);line(x,cx-2.2*U,cy+i*U,cx+2.2*U,cy+i*U,c.grid)}line(x,cx-2.2*U,cy,cx+2.2*U,cy,c.axis);line(x,cx,cy-2.2*U,cx,cy+2.2*U,c.axis);
  txt(x,'query / key space (d = 2)',cx-88,36,c.txt,'600 12px system-ui');
  toks.forEach((t,i)=>{const q=P(Q[i]),k=P(K[i]);line(x,cx,cy,...q,alpha(c.acc,i===sel?.9:.28),i===sel?2:1);line(x,cx,cy,...k,alpha(c.org,i===sel?.9:.28),i===sel?2:1)});
  toks.forEach((t,i)=>{const q=P(Q[i]),k=P(K[i]);dot(x,q[0],q[1],i===sel?8:6,c.acc);x.fillStyle=c.org;x.fillRect(k[0]-6,k[1]-6,12,12);txt(x,'q·'+t,q[0]+9,q[1]-8,c.acc,'11px ui-monospace,monospace');txt(x,'k·'+t,k[0]+9,k[1]+16,c.org,'11px ui-monospace,monospace')});
  txt(x,'attention weights: row looks at column',ox-14,34,c.txt,'600 12px system-ui');
  toks.forEach((t,j)=>{x.save();x.translate(ox+j*cell+cell/2,oy-8);x.rotate(-.5);txt(x,t,0,0,c.mut,'11.5px system-ui');x.restore()});
  toks.forEach((t,i)=>{x.textAlign='right';txt(x,t,ox-8,oy+i*cell+cell/2+4,i===sel?c.red:c.mut,'12px system-ui');x.textAlign='left';
   for(let j=0;j<n;j++){const X=ox+j*cell,Y=oy+i*cell;x.fillStyle=cm&&j>i?alpha(c.mut,.1):alpha(c.acc,A[i][j]);x.fillRect(X+1,Y+1,cell-2,cell-2);
    x.textAlign='center';txt(x,cm&&j>i?'–':A[i][j].toFixed(2),X+cell/2,Y+cell/2+4,A[i][j]>.55?'#fff':c.txt,'11px ui-monospace,monospace');x.textAlign='left'}
   if(i===sel){x.strokeStyle=c.red;x.lineWidth=2;x.strokeRect(ox-1,oy+i*cell,n*cell+2,cell)}});
  const ex=ox+n*cell+16;txt(x,'output',ex,oy-8,c.mut,'11.5px system-ui');toks.forEach((t,i)=>txt(x,O[i].toFixed(2),ex,oy+i*cell+cell/2+4,i===sel?c.red:c.txt,'12px ui-monospace,monospace'));
  const ty=oy+n*cell+26,f1=a=>a.map(v=>v.toFixed(1).padStart(5)).join(''),f2=a=>a.map(v=>v.toFixed(2).padStart(5)).join('');
  txt(x,`q·k     ${f1(D[sel])}`,ox-14,ty,c.txt,'11px ui-monospace,monospace');
  txt(x,`softmax ${f2(A[sel])}`,ox-14,ty+18,c.acc,'11px ui-monospace,monospace');
  txt(x,`output  Σ weight·v = ${O[sel].toFixed(2)}`,ox-14,ty+36,c.org,'11px ui-monospace,monospace');
  const ent=A[sel].reduce((s,w)=>s-(w>0?w*Math.log2(w):0),0);
  read(root,`<span>query token: ${toks[sel]}</span><span class="c-acc">strongest attention → ${toks[A[sel].indexOf(Math.max(...A[sel]))]} (${Math.max(...A[sel]).toFixed(2)})</span><span>entropy ${ent.toFixed(2)} bits (0 = one-hot, ${Math.log2(cm?sel+1:n).toFixed(2)} = uniform)</span><span>each row sums to 1</span>`)}
 const hit=e=>{const p=pos(x.c,e,x.W,x.H);let best=null,bd=22;toks.forEach((t,i)=>{[['Q',Q],['K',K]].forEach(([nm,arr])=>{const q=P(arr[i]),d=Math.hypot(q[0]-p[0],q[1]-p[1]);if(d<bd){bd=d;best=[arr,i]}})});return{p,best}};
 x.c.onpointerdown=e=>{const{p,best}=hit(e);if(best){drag=best;x.c.setPointerCapture(e.pointerId);sel=best[1];draw();return}
  if(p[0]>ox){const i=Math.floor((p[1]-oy)/cell);if(i>=0&&i<toks.length){sel=i;draw()}}};
 x.c.onpointermove=e=>{if(!drag)return;const p=pos(x.c,e,x.W,x.H);drag[0][drag[1]]=[clamp((p[0]-cx)/U,-2.1,2.1),clamp((cy-p[1])/U,-2.1,2.1)];draw()};
 x.c.onpointerup=()=>drag=null;
 root.querySelectorAll('[data-pr]').forEach(b=>b.onclick=()=>{preset(b.dataset.pr);draw()});
 $('#sent').oninput=()=>{setToks();draw()};['#cm','#sc'].forEach(s=>$(s).onchange=draw);
 setToks();preset('prev');reg(draw);draw()}},

attnscale:{html:`<div class="lab"><h3>Lab · Why attention divides by √d</h3><p class="hint">Take random queries and keys with <i>d</i> numbers each. The dot product of two such vectors has a spread that grows like √<i>d</i>. Left: how those scores are distributed. Right: the softmax over 8 keys for one random query. Without the 1/√<i>d</i> factor, large heads produce huge scores and softmax collapses to a one-hot (all attention on one key, and almost no gradient to learn from).</p><canvas></canvas>
<div class="ctl">${slider('e','head size d = 2^',0,9,1,6)}<label><input type="checkbox" id="sc" checked> divide scores by √d</label><button class="ghost" id="rs">New random vectors</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,300);let seed=7;
 function draw(){const c=col(),d=2**val(root,'e'),sc=root.querySelector('#sc').checked,k=sc?1/Math.sqrt(d):1,r=rng(seed);x.clearRect(0,0,x.W,x.H);
  const N=1000,xs=[];for(let t=0;t<N;t++){let s=0;for(let i=0;i<d;i++)s+=gauss(r)*gauss(r);xs.push(s*k)}
  const mean=xs.reduce((a,b)=>a+b,0)/N,sd=Math.sqrt(xs.reduce((a,b)=>a+(b-mean)**2,0)/N),R=30,B=60,h=new Array(B).fill(0);xs.forEach(v=>{const b=Math.floor((v+R)/(2*R)*B);if(b>=0&&b<B)h[b]++});
  const hx=24,hy=50,hw=320,hh=190,hm=Math.max(...h);line(x,hx,hy+hh,hx+hw,hy+hh,c.axis);
  h.forEach((v,i)=>{x.fillStyle=alpha(c.acc,.8);x.fillRect(hx+i*hw/B,hy+hh-v/hm*hh,hw/B-1,v/hm*hh)});
  [-R,-20,-10,0,10,20,R].forEach(v=>{const X=hx+(v+R)/(2*R)*hw;line(x,X,hy+hh,X,hy+hh+5,c.axis);txt(x,String(v),X-8,hy+hh+18,c.mut,'11px ui-monospace')});
  txt(x,'distribution of the score q·k'+(sc?' / √d':''),hx,36,c.txt,'600 12px system-ui');
  const q=Array.from({length:d},()=>gauss(r)),keys=8,sk=Array.from({length:keys},()=>{let s=0;for(let i=0;i<d;i++)s+=q[i]*gauss(r);return s*k}),w=softmax(sk);
  const bx=410,by=50,bw=290,bh=190;line(x,bx,by+bh,bx+bw,by+bh,c.axis);txt(x,'softmax over 8 keys for one query',bx,36,c.txt,'600 12px system-ui');
  w.forEach((v,i)=>{const X=bx+8+i*(bw/keys);x.fillStyle=c.org;x.fillRect(X,by+bh-v*bh,bw/keys-10,v*bh);txt(x,v.toFixed(2),X,by+bh-v*bh-5,c.txt,'11px ui-monospace');txt(x,'k'+(i+1),X+8,by+bh+16,c.mut,'11px ui-monospace')});
  let mm=0;const r2=rng(seed+1),T=150;for(let t=0;t<T;t++){const qq=Array.from({length:d},()=>gauss(r2));mm+=Math.max(...softmax(Array.from({length:keys},()=>{let s=0;for(let i=0;i<d;i++)s+=qq[i]*gauss(r2);return s*k})))}
  read(root,`<span>d = ${d}</span><span class="c-acc">std of scores = ${sd.toFixed(2)} (√d = ${Math.sqrt(d).toFixed(2)})</span><span class="c-org">average largest attention weight = ${(mm/T).toFixed(2)}</span><span>${(mm/T)>.8?'saturated: nearly one-hot':'healthy: spread over several keys'}</span>`)}
 bind(root,draw);root.querySelector('#sc').onchange=draw;root.querySelector('#rs').onclick=()=>{seed++;draw()};reg(draw);draw()}},

kvcache:{html:`<div class="lab"><h3>Lab · KV cache: recompute everything, or remember?</h3><p class="hint">Each row is one generation step; each column is a token position whose <b>keys and values (K, V)</b> the attention layers need. <b class="c-red">Red</b> = K, V computed in this step; <b class="c-grn">green</b> = read back from the cache. Left, no cache: every step redoes the whole history (a triangle). Right, with a cache: each step computes only the newest token (a diagonal). The chart is the running total of K, V computations. Move the sliders, or press Play.</p><canvas></canvas>
<div class="ctl">${slider('P','prompt tokens',2,10,1,5)}${slider('G','tokens to generate',2,14,1,10)}${slider('t','steps taken',1,14,1,6)}<button id="play">▶ Play</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,370);let tm=null;
 function draw(){const c=col(),P=val(root,'P'),G=val(root,'G'),ts=root.querySelector('#t');ts.max=G;if(+ts.value>G)ts.value=G;const t=+ts.value,cols=P+G,cell=Math.min(15,210/cols);x.clearRect(0,0,x.W,x.H);
  const y0=62,panel=(X0,cache,title)=>{txt(x,title,X0,34,c.txt,'600 12px system-ui');txt(x,'token position →',X0,50,c.mut,'11px system-ui');
   for(let r=0;r<G;r++){for(let j=0;j<cols;j++){const L=P+r;let f=null;
     if(r<t&&j<L)f=!cache||r===0?c.red:(j===L-1?c.red:c.grn);
     if(f){x.fillStyle=alpha(f,.85);x.fillRect(X0+j*cell,y0+r*cell,cell-1.5,cell-1.5)}else{x.strokeStyle=c.grid;x.lineWidth=1;x.strokeRect(X0+j*cell+.5,y0+r*cell+.5,cell-2,cell-2)}}}
   x.strokeStyle=c.txt;x.lineWidth=1.6;x.strokeRect(X0-2,y0+(t-1)*cell-2,cols*cell+2,cell+2)};
  panel(14,false,'Without cache');panel(14+cols*cell+34,true,'With KV cache');
  txt(x,'step ↓',14,y0+G*cell+16,c.mut,'11px system-ui');
  const nc=[],cc=[];let a=0;for(let r=0;r<G;r++){a+=P+r;nc.push(a);cc.push(P+r)}
  const gx=500,gy=56,gw=200,gh=240,mx=nc[G-1];line(x,gx,gy+gh,gx+gw,gy+gh,c.axis);line(x,gx,gy,gx,gy+gh,c.axis);txt(x,'running total of K,V computations',gx-12,38,c.txt,'600 12px system-ui');
  [[nc,c.red,'no cache'],[cc,c.grn,'cache']].forEach(([arr,color,nm])=>{x.beginPath();arr.forEach((v,i)=>{const X=gx+(i+1)/G*gw,Y=gy+gh-v/mx*gh;i?x.lineTo(X,Y):x.moveTo(X,Y)});x.strokeStyle=alpha(color,.35);x.lineWidth=2;x.stroke();
   x.beginPath();arr.slice(0,t).forEach((v,i)=>{const X=gx+(i+1)/G*gw,Y=gy+gh-v/mx*gh;i?x.lineTo(X,Y):x.moveTo(X,Y)});x.strokeStyle=color;x.lineWidth=3;x.stroke();
   dot(x,gx+t/G*gw,gy+gh-arr[t-1]/mx*gh,5,color);txt(x,nm+' '+arr[t-1],gx+t/G*gw-(nm==='cache'?10:80),gy+gh-arr[t-1]/mx*gh-8,color,'11.5px ui-monospace')});
  txt(x,'steps →',gx+gw-44,gy+gh+16,c.mut,'11px system-ui');
  const M=MODELS.l2_7,bytes=kvBytesPerToken(M)*(P+t-1);
  read(root,`<span class="c-red">no cache: ${nc[t-1]} token computations</span><span class="c-grn">cache: ${cc[t-1]}</span><span class="c-acc">${(nc[t-1]/cc[t-1]).toFixed(1)}× less work</span><span>cache size for a ${M.name}-sized model at ${P+t-1} tokens: ${gib(bytes)}</span><span>(the cached run still <i>reads</i> all ${P+t-1} stored keys each step)</span>`)}
 bind(root,draw);root.querySelector('#play').onclick=()=>{clearInterval(tm);const ts=root.querySelector('#t');ts.value=1;bind(root,draw);draw();tm=setInterval(()=>{if(+ts.value>=val(root,'G')){clearInterval(tm);return}ts.value=+ts.value+1;bind(root,draw);draw()},600)};
 reg(draw);draw()}},
moe:{html:`<div class="lab"><h3>Lab · A Mixture-of-Experts router</h3><p class="hint">A small <b>router</b> scores 8 experts (separate MLPs) for every token and sends the token only to the top-<i>k</i>; their outputs are blended with the re-normalised scores. Left: choose a token and edit its router scores with the sliders. Right: where a batch of 64 tokens lands. Left alone, routers overload a few favourites; training adds a balancing pressure. Press <b>Rebalance</b> to nudge a per-expert bias against the overloaded experts and watch the load flatten.</p><canvas></canvas>
<div class="ctl"><span id="tk" style="display:flex;gap:6px;flex-wrap:wrap"></span>${slider('k','experts per token k',1,4,1,2)}<button class="ghost" id="rb">Rebalance (one step)</button><button class="ghost" id="rr">Reset bias</button></div>
<div class="ctl" id="sl"></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,330),$=s=>root.querySelector(s),E=8;
 const T=[['the',[.3,2.4,.2,.1,.9,-.4,.2,0]],['def',[.1,.4,.2,2.6,.5,0,1.2,-.3]],['Paris',[1.9,.3,1.4,.2,0,.8,.1,.4]],['7',[0,.9,.1,.3,2.2,1.1,.2,0]],['photosynthesis',[.4,0,2.3,.6,.2,1.8,.1,.5]],['return',[.2,.3,.1,2.1,0,.1,1.7,.3]]];
 let cur=0,bias=new Array(E).fill(0);const r=rng(21),pop=[.04,.28,.05,.25,.07,.1,.15,.06];
 const batch=Array.from({length:64},()=>{let u=r(),f=0;while(f<E-1&&u>pop[f]){u-=pop[f];f++}const l=Array.from({length:E},()=>gauss(r)*.55);l[f]+=2.2;l[(f+1+Math.floor(r()*(E-1)))%E]+=.7;return l});
 $('#sl').innerHTML=Array.from({length:E},(_,i)=>slider('e'+i,'E'+(i+1),-3,3,.1,0)).join('');
 $('#tk').innerHTML=T.map((t,i)=>`<button class="ghost" data-i="${i}">${t[0]}</button>`).join('');
 const topk=(l,k)=>l.map((v,i)=>[v+bias[i],i]).sort((a,b)=>b[0]-a[0]).slice(0,k).map(e=>e[1]);
 function load(k){const L=new Array(E).fill(0);batch.forEach(l=>topk(l,k).forEach(i=>L[i]++));return L}
 function sync(){T[cur][1].forEach((v,i)=>{$('#e'+i).value=v});bind(root,onIn);$('#tk').querySelectorAll('button').forEach((b,i)=>b.classList.toggle('ghost',i!==cur));draw()}
 function onIn(){for(let i=0;i<E;i++)T[cur][1][i]=val(root,'e'+i);draw()}
 const tot=46702792704,ex=3*4096*14336*32,shared=tot-8*ex;
 function draw(){const c=col(),k=val(root,'k'),lg=T[cur][1],p=softmax(lg),sel=topk(lg,k),g=softmax(sel.map(i=>lg[i])),L=load(k);x.clearRect(0,0,x.W,x.H);
  const bx=24,by=50,bh=150,bw=300;txt(x,`router for the token "${T[cur][0]}"`,bx,30,c.txt,'600 12px system-ui');line(x,bx,by+bh,bx+bw,by+bh,c.axis);
  p.forEach((v,i)=>{const X=bx+6+i*(bw/E),on=sel.includes(i);x.fillStyle=on?c.acc:alpha(c.mut,.45);x.fillRect(X,by+bh-v*bh,bw/E-10,v*bh);txt(x,v.toFixed(2),X,by+bh-v*bh-5,c.txt,'11px ui-monospace');txt(x,'E'+(i+1),X+6,by+bh+16,on?c.acc:c.mut,'12px ui-monospace');
   if(on)txt(x,'g='+g[sel.indexOf(i)].toFixed(2),X-2,by+bh+34,c.org,'11.5px ui-monospace')});
  txt(x,'softmax of router scores; g = re-normalised gate',bx,by+bh+58,c.mut,'11px system-ui');
  txt(x,'output = '+sel.map(i=>`${g[sel.indexOf(i)].toFixed(2)}·E${i+1}(x)`).join(' + '),bx,by+bh+78,c.org,'12px ui-monospace,monospace');
  const cx=400,cw=300,mx=Math.max(...L,64*k/E*2);txt(x,'tokens per expert, batch of 64 (dashed = even)',cx,30,c.txt,'600 12px system-ui');line(x,cx,by+bh,cx+cw,by+bh,c.axis);
  L.forEach((v,i)=>{const X=cx+6+i*(cw/E),h=v/mx*bh;x.fillStyle=v>1.6*64*k/E?c.red:c.pur;x.fillRect(X,by+bh-h,cw/E-10,h);txt(x,String(v),X+4,by+bh-h-5,c.txt,'11px ui-monospace');txt(x,'E'+(i+1),X+6,by+bh+16,c.mut,'12px ui-monospace')});
  const yy=by+bh-(64*k/E)/mx*bh;line(x,cx,yy,cx+cw,yy,c.grn,1.6,[5,4]);
  txt(x,'bias: '+bias.map(b=>(b>=0?'+':'')+b.toFixed(1)).join(' '),cx,by+bh+40,c.mut,'11px ui-monospace');
  const act=shared+k*ex;
  read(root,`<span>routed tokens: ${64*k} slots</span><span class="c-red">busiest expert gets ${Math.max(...L)} (even would be ${(64*k/E).toFixed(0)})</span><span class="c-acc">Mixtral-8x7B-sized: ${fmt(tot)} total params, ${fmt(act)} used per token at k=${k}</span>`)}
 $('#tk').onclick=e=>{const b=e.target.closest('button');if(b){cur=+b.dataset.i;sync()}};
 $('#rb').onclick=()=>{const k=val(root,'k'),L=load(k),m=64*k/E;L.forEach((v,i)=>bias[i]-=.35*(v-m)/m);draw()};$('#rr').onclick=()=>{bias.fill(0);draw()};
 reg(draw);sync()}},

params:{html:`<div class="lab"><h3>Lab · Parameter calculator: where do an LLM's weights live?</h3><p class="hint">Choose a real model or set the dials yourself. The bar splits the parameters into <b>embeddings</b>, <b>attention</b>, the <b>MLP</b>, the <b>norm layers</b> and a separate <b>output head</b>. The totals reproduce the published sizes exactly (GPT-2 small = 124,439,808; Llama-2 7B = 6,738,415,616).</p><canvas></canvas>
<div class="ctl"><label>preset <select id="pr"></select></label><label>style <select id="fam"><option value="gpt2">GPT-2 (LayerNorm, biases, 4× MLP, tied output)</option><option value="llama">Llama (RMSNorm, SwiGLU, untied output)</option></select></label><label>shared K/V groups <select id="g"><option>1</option><option>2</option><option>4</option><option>8</option></select></label></div>
<div class="ctl">${slider('L','layers',1,96,1,12)}${slider('d','model width d',128,12288,64,768)}${slider('V','vocabulary',8000,260000,1,50257)}${slider('r','MLP width ÷ d',.5,6,.0625,4)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,200),$=s=>root.querySelector(s);
 $('#pr').innerHTML=Object.entries(MODELS).map(([k,m])=>`<option value="${k}">${m.name}</option>`).join('');
 const set=(id,v)=>{$('#'+id).value=v};
 function load(k){const M=MODELS[k];set('fam',M.fam);set('L',M.L);set('d',M.d);set('V',M.V);set('r',M.ff/M.d);set('g',M.H/(M.kvH||M.H));bind(root,draw);draw()}
 const cfg=()=>{const fam=$('#fam').value,d=val(root,'d'),H=Math.max(1,Math.round(d/(fam==='gpt2'?64:128))),g=+$('#g').value;return{fam,V:val(root,'V'),ctx:1024,d,L:val(root,'L'),H,kvH:Math.max(1,Math.round(H/g)),ff:Math.round(val(root,'r')*d)}};
 function draw(){const c=col(),M=cfg(),P=countParams(M);x.clearRect(0,0,x.W,x.H);
  const seg=[['embeddings',P.emb+P.pos,c.acc],['attention',P.attn,c.org],['MLP',P.mlp,c.pur],['norms',P.blockNorm+P.finalNorm,c.mut],['output head',P.head,c.red]];let X=14;
  seg.forEach(s=>{const w=(x.W-28)*s[1]/P.total;x.fillStyle=s[2];x.fillRect(X,40,w,50);if(w>70){x.textAlign='center';txt(x,(s[1]/P.total*100).toFixed(1)+'%',X+w/2,70,'#fff','600 14px system-ui');x.textAlign='left'}X+=w});
  txt(x,fmt(P.total)+' parameters',14,26,c.txt,'600 15px system-ui');txt(x,`${M.L} layers · d = ${M.d} · ${M.H} heads (${M.kvH} K/V) · MLP width ${M.ff}`,260,26,c.mut,'12px system-ui');
  let lx=14;seg.forEach(s=>{dot(x,lx+5,120,5,s[2]);const t=`${s[0]} ${fmt(s[1])}`;txt(x,t,lx+14,124,c.txt,'12px system-ui');lx+=14+t.length*6.8+14});
  txt(x,'per layer: attention '+fmt(P.attn/M.L)+'  ·  MLP '+fmt(P.mlp/M.L),14,160,c.mut,'12px system-ui');
  read(root,`<span class="c-acc">N = ${P.total.toLocaleString()}</span><span>fp16 weights: ${gib(P.total*2)}</span><span>4-bit weights: ${gib(P.total/2)}</span><span>train ≈ 6N = ${fmt(6*P.total)} FLOPs/token</span><span>generate ≈ 2N = ${fmt(2*P.total)} FLOPs/token</span><span class="c-org">KV cache: ${gib(kvBytesPerToken(M))}/token</span>`)}
 bind(root,draw);['#fam','#g'].forEach(s=>$(s).onchange=draw);$('#pr').onchange=()=>load($('#pr').value);reg(draw);load('gpt2s')}},

scaling:{html:`<div class="lab"><h3>Lab · Scaling laws: how to spend a compute budget</h3><p class="hint">The fitted law is <b>L(N, D) = E + A/N<sup>α</sup> + B/D<sup>β</sup></b> with <i>N</i> parameters and <i>D</i> training tokens; compute is about 6·N·D FLOPs. Left: for a fixed budget <i>C</i>, trade model size against data (a bigger model sees fewer tokens). The valley bottom is the <b class="c-grn">compute-optimal</b> split. Right: the best achievable loss as <i>C</i> grows; dots are real models. Constants are the 2024 refit of the Chinchilla data (see the text).</p><canvas></canvas>
<div class="ctl">${slider('c','log₁₀ compute C (FLOPs)',18,26,.05,23.77)}${slider('n','log₁₀ parameters N',7,12.5,.05,10.85)}<button class="ghost" data-m="gpt3">GPT-3</button><button class="ghost" data-m="chin">Chinchilla</button><button class="ghost" data-m="l3">Llama-3 8B</button><button class="ghost" data-m="opt">Snap to optimal N</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,370),E=1.8172,A=482.01,B=2085.43,a=.3478,b=.3658,Lf=(N,D)=>E+A/Math.pow(N,a)+B/Math.pow(D,b);
 const opt=C=>{let best=[1e7,1e9,9];for(let u=7;u<=12.8;u+=.005){const N=Math.pow(10,u),l=Lf(N,C/(6*N));if(l<best[2])best=[N,C/(6*N),l]}return best};
 const MD=[['GPT-3',175e9,300e9],['Gopher',280e9,300e9],['Chinchilla',70e9,1.4e12],['Llama-2 7B',7e9,2e12],['Llama-3 8B',8e9,15e12]];
 const sl=(id,v)=>{const e=root.querySelector('#'+id);e.value=v};
 function draw(){const c=col(),lc=val(root,'c'),ln=val(root,'n'),C=Math.pow(10,lc),N=Math.pow(10,ln),D=C/(6*N),L=Lf(N,D),O=opt(C);x.clearRect(0,0,x.W,x.H);
  const p1={x:44,y:44,w:300,h:250},p2={x:410,y:44,w:290,h:250},lo=1.7,hi=3.6,Y=v=>p1.y+p1.h-(clamp(v,lo,hi)-lo)/(hi-lo)*p1.h;
  line(x,p1.x,p1.y+p1.h,p1.x+p1.w,p1.y+p1.h,c.axis);line(x,p1.x,p1.y,p1.x,p1.y+p1.h,c.axis);txt(x,`same budget C = 10^${lc.toFixed(2)}: loss vs model size N`,p1.x-10,30,c.txt,'600 12px system-ui');
  [2,2.5,3,3.5].forEach(v=>{line(x,p1.x,Y(v),p1.x+p1.w,Y(v),c.grid);txt(x,String(v),p1.x-28,Y(v)+4,c.mut,'11px ui-monospace')});line(x,p1.x,Y(E),p1.x+p1.w,Y(E),c.red,1.2,[5,4]);txt(x,'irreducible E',p1.x+p1.w-84,Y(E)-5,c.red,'11px system-ui');
  const X1=u=>p1.x+(u-7)/5.5*p1.w;for(let u=7;u<=12;u++){line(x,X1(u),p1.y+p1.h,X1(u),p1.y+p1.h+5,c.axis);txt(x,'1e'+u,X1(u)-10,p1.y+p1.h+18,c.mut,'11px ui-monospace')}
  x.beginPath();for(let u=7;u<=12.5;u+=.02){const l=Lf(Math.pow(10,u),C/(6*Math.pow(10,u)));u===7?x.moveTo(X1(u),Y(l)):x.lineTo(X1(u),Y(l))}x.strokeStyle=c.acc;x.lineWidth=2.8;x.stroke();
  dot(x,X1(Math.log10(O[0])),Y(O[2]),7,c.grn);dot(x,X1(ln),Y(L),7,c.org);txt(x,'N →',p1.x+p1.w-24,p1.y+p1.h+34,c.mut,'11px system-ui');
  const lo2=1.8,hi2=3.4,Y2=v=>p2.y+p2.h-(clamp(v,lo2,hi2)-lo2)/(hi2-lo2)*p2.h,X2=u=>p2.x+(u-18)/8*p2.w;
  line(x,p2.x,p2.y+p2.h,p2.x+p2.w,p2.y+p2.h,c.axis);line(x,p2.x,p2.y,p2.x,p2.y+p2.h,c.axis);txt(x,'best loss reachable vs compute',p2.x-10,30,c.txt,'600 12px system-ui');
  [2,2.5,3].forEach(v=>{line(x,p2.x,Y2(v),p2.x+p2.w,Y2(v),c.grid);txt(x,String(v),p2.x-28,Y2(v)+4,c.mut,'11px ui-monospace')});for(let u=18;u<=26;u+=2){line(x,X2(u),p2.y+p2.h,X2(u),p2.y+p2.h+5,c.axis);txt(x,'1e'+u,X2(u)-10,p2.y+p2.h+18,c.mut,'11px ui-monospace')}
  line(x,p2.x,Y2(E),p2.x+p2.w,Y2(E),c.red,1.2,[5,4]);x.beginPath();for(let u=18;u<=26;u+=.1){const l=opt(Math.pow(10,u))[2];u===18?x.moveTo(X2(u),Y2(l)):x.lineTo(X2(u),Y2(l))}x.strokeStyle=c.grn;x.lineWidth=2.8;x.stroke();
  MD.forEach(([n,N0,D0],i)=>{const u=Math.log10(6*N0*D0);dot(x,X2(u),Y2(Lf(N0,D0)),4.5,c.pur);dot(x,p2.x+p2.w-118,p2.y+14+i*15-4,4,c.pur);txt(x,`${n}  loss ${Lf(N0,D0).toFixed(2)}`,p2.x+p2.w-108,p2.y+14+i*15,c.pur,'10.5px system-ui')});
  line(x,X2(lc),p2.y,X2(lc),p2.y+p2.h,c.org,1.4,[4,4]);dot(x,X2(lc),Y2(O[2]),6,c.grn);txt(x,'C →',p2.x+p2.w-24,p2.y+p2.h+34,c.mut,'11px system-ui');
  read(root,`<span>D = C/6N = ${fmt(D)} tokens (${(D/N).toFixed(1)} per parameter)</span><span class="c-org">your loss ${L.toFixed(3)}</span><span class="c-grn">optimum: N* = ${fmt(O[0])}, D* = ${fmt(O[1])} (${(O[1]/O[0]).toFixed(0)} tok/param), loss ${O[2].toFixed(3)}</span><span>loss terms: E ${E.toFixed(2)} + params ${(A/Math.pow(N,a)).toFixed(3)} + data ${(B/Math.pow(D,b)).toFixed(3)}</span>`)}
 bind(root,draw);
 root.querySelectorAll('[data-m]').forEach(bn=>bn.onclick=()=>{const m=bn.dataset.m;if(m==='opt'){sl('n',Math.log10(opt(Math.pow(10,val(root,'c')))[0]).toFixed(2))}else{const [,N0,D0]=m==='gpt3'?MD[0]:m==='chin'?MD[2]:MD[4];sl('c',Math.log10(6*N0*D0).toFixed(2));sl('n',Math.log10(N0).toFixed(2))}bind(root,draw);draw()});
 reg(draw);draw()}},

sampler:{html:`<div class="lab"><h3>Lab · Sampling: from raw scores to the next word</h3><p class="hint">The model has produced scores (logits) for the word after “The capital of France is”. <b>Temperature</b> reshapes them; <b>top-k</b>, <b>top-p</b> and <b>min-p</b> then cut the unlikely tail and the survivors are re-normalised. Faint bars = the plain distribution (T = 1), solid = what is actually sampled from. The logits are illustrative.</p><canvas></canvas>
<div class="ctl">${slider('T','temperature',.1,2.5,.05,1)}${slider('k','top-k (12 = off)',1,12,1,12)}${slider('p','top-p',.05,1,.01,1)}${slider('m','min-p',0,.5,.01,0)}</div>
<div class="ctl"><button id="d1">Draw 1 word</button><button class="ghost" id="d1k">Draw 1000 and compare</button><button class="ghost" id="cl">Clear</button></div><div id="out" style="margin-top:8px;font:13px ui-monospace,Menlo,monospace;color:var(--mut)"></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,300),N=[' Paris',' the',' a',' located',' known',' Lyon',' France',' not',' also',' one',' home',' called'],Z=[8,5.5,4.9,4,3.5,3,2,1.5,1,.6,.2,-.5];
 let emp=null,line1=[];const rr=rng(99);
 function dist(){const T=val(root,'T'),k=val(root,'k'),pp=val(root,'p'),mp=val(root,'m'),p=softmax(Z.map(v=>v/T)),ord=p.map((v,i)=>i).sort((a,b)=>p[b]-p[a]),keep=p.map(()=>true);
  ord.slice(k).forEach(i=>keep[i]=false);let cum=0,cut=ord.length;for(let i=0;i<ord.length;i++){cum+=p[ord[i]];if(cum>=pp-1e-12){cut=i+1;break}}ord.slice(cut).forEach(i=>keep[i]=false);
  p.forEach((v,i)=>{if(v<mp*Math.max(...p))keep[i]=false});const m=p.reduce((s,v,i)=>s+(keep[i]?v:0),0);return{p,keep,q:p.map((v,i)=>keep[i]?v/m:0),m}}
 function draw(){const c=col(),{p,keep,q,m}=dist(),base=softmax(Z);x.clearRect(0,0,x.W,x.H);const bx=26,by=30,bw=670,bh=200,n=N.length,w=bw/n;line(x,bx,by+bh,bx+bw,by+bh,c.axis);
  q.forEach((v,i)=>{const X=bx+i*w+6;x.fillStyle=alpha(c.mut,.28);x.fillRect(X,by+bh-base[i]*bh,w-12,base[i]*bh);if(keep[i]){x.fillStyle=c.acc;x.fillRect(X+4,by+bh-v*bh,w-20,v*bh)}
   txt(x,(v*100).toFixed(1)+'%',X-1,by+bh-Math.max(v,base[i])*bh-6,keep[i]?c.txt:c.mut,'11px ui-monospace');x.save();x.translate(X+12,by+bh+14);x.rotate(.5);txt(x,N[i],0,0,keep[i]?c.txt:c.mut,'12px ui-monospace');x.restore();
   if(emp){dot(x,X+w/2-6,by+bh-emp[i]*bh,4.5,c.org)}});
  const H=-q.reduce((s,v)=>s+(v>0?v*Math.log2(v):0),0);
  $s('#out').innerHTML=line1.length?'sampled: '+line1.map(t=>`<span style="color:var(--acc)">${t.trim()}</span>`).join(' · '):'';
  read(root,`<span>kept ${keep.filter(Boolean).length} of ${N.length} words</span><span>probability mass kept ${(m*100).toFixed(1)}%</span><span class="c-acc">entropy ${H.toFixed(2)} bits ≈ ${Math.pow(2,H).toFixed(2)} effective choices</span><span class="c-org">${emp?'orange dots = 1000 draws':'press “Draw 1000” to check the sampler'}</span>`)}
 const $s=s=>root.querySelector(s),pick=q=>{let u=rr(),i=0;while(i<q.length-1&&u>q[i]){u-=q[i];i++}return i};
 $s('#d1').onclick=()=>{const{q}=dist();line1.push(N[pick(q)]);if(line1.length>14)line1.shift();draw()};
 $s('#d1k').onclick=()=>{const{q}=dist(),cnt=new Array(N.length).fill(0);for(let t=0;t<1000;t++)cnt[pick(q)]++;emp=cnt.map(v=>v/1000);draw()};
 $s('#cl').onclick=()=>{emp=null;line1=[];draw()};
 bind(root,()=>{emp=null;draw()});reg(draw);draw()}},

quad:{html:`<div class="lab"><h3>Lab · Why long context is expensive: the n² wall</h3><p class="hint">Move the context length <i>n</i> (log scale). Left: compute. The weights cost grows <b>linearly</b> with <i>n</i> (2·N FLOPs per token), attention grows with <b>n²</b> (every token looks at every other). Right: memory. The KV cache grows linearly; a naively <i>materialised</i> attention-score matrix grows as n², which is what FlashAttention avoids by never writing it out. Both axes are logarithmic.</p><canvas></canvas>
<div class="ctl"><label>model <select id="m"></select></label>${slider('e','context n = 2^',7,20,.5,12)}</div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,350),$=s=>root.querySelector(s);$('#m').innerHTML=['l2_7','l3_8','l2_70'].map(k=>`<option value="${k}">${MODELS[k].name}</option>`).join('');
 function draw(){const c=col(),M=MODELS[$('#m').value],e=val(root,'e'),n=Math.pow(2,e),P=countParams(M).total;x.clearRect(0,0,x.W,x.H);
  const wf=n=>2*P*n,af=n=>4*M.L*n*n*M.d,kv=n=>n*kvBytesPerToken(M),sc=n=>M.H*n*n*2,nstar=P/(2*M.L*M.d);
  const panel=(X0,title,lo,hi,curves,ylab)=>{const W=300,H=220,Y0=50,Xf=v=>X0+(v-7)/13*W,Yf=v=>Y0+H-(Math.log10(clamp(v,10**lo,10**hi))-lo)/(hi-lo)*H;
   line(x,X0,Y0+H,X0+W,Y0+H,c.axis);line(x,X0,Y0,X0,Y0+H,c.axis);txt(x,title,X0,34,c.txt,'600 12px system-ui');
   for(let u=lo;u<=hi;u+=2){line(x,X0,Yf(10**u),X0+W,Yf(10**u),c.grid);txt(x,'1e'+u,X0-30,Yf(10**u)+4,c.mut,'10.5px ui-monospace')}
   for(let u=7;u<=20;u+=3){txt(x,'2^'+u,Xf(u)-10,Y0+H+16,c.mut,'10.5px ui-monospace')}
   curves.forEach(([f,color,nm],ci)=>{x.beginPath();for(let u=7;u<=20;u+=.25){const X=Xf(u),Y=Yf(f(2**u));u===7?x.moveTo(X,Y):x.lineTo(X,Y)}x.strokeStyle=color;x.lineWidth=2.6;x.stroke();dot(x,Xf(e),Yf(f(n)),5.5,color);dot(x,X0+14,Y0+12+ci*16,4.5,color);txt(x,nm,X0+24,Y0+16+ci*16,color,'11.5px system-ui')});
   line(x,Xf(e),Y0,Xf(e),Y0+H,c.mut,1,[4,4]);txt(x,ylab,X0,Y0+H+34,c.mut,'11px system-ui');return Xf};
  panel(44,'compute for one pass over n tokens (FLOPs)',10,20,[[wf,c.acc,'weights ∝ n'],[af,c.org,'attention ∝ n²']],'dashed line = your n');
  panel(404,'memory (bytes, fp16)',4,14,[[kv,c.grn,'KV cache ∝ n'],[sc,c.red,'score matrix ∝ n² (one layer)']],'FlashAttention avoids the red curve');
  read(root,`<span class="c-org">attention ${(af(n)/wf(n)).toFixed(2)}× the weight FLOPs (crossover at n ≈ ${fmt(nstar)})</span><span class="c-grn">KV cache ${gib(kv(n))}</span><span class="c-red">score matrix, one layer, all heads: ${gib(sc(n))}</span><span>n = ${fmt(n)} tokens</span>`)}
 bind(root,draw);$('#m').onchange=draw;reg(draw);draw()}},

superpos:{html:`<div class="lab"><h3>Lab · Superposition: more features than dimensions</h3><p class="hint">A model with only <b>2</b> dimensions of space tries to store <i>n</i> different features, each as its own direction. Click a feature (or its bar) to switch it on. The red arrow is the stored vector (the sum of the active directions); each bar on the right is what a reader would decode for that feature. With few features switched on, the clean answers (1 for on, 0 for off) survive; switch on too many and interference appears. Tick the filter to see how a threshold rescues sparse cases.</p><canvas></canvas>
<div class="ctl">${slider('n','features n',2,8,1,5)}<label><input type="checkbox" id="rl"> ReLU readout with threshold 0.4</label><button class="ghost" id="clr">Switch all off</button></div><div class="read"></div></div>`,
init(root,reg){const x=cv(root,720,320);let on=[true,false,false,false,false,false,false,false];const cx=170,cy=165,U=110,bx=390,bw=300;
 const W=n=>Array.from({length:n},(_,i)=>[Math.cos(2*Math.PI*i/n),Math.sin(2*Math.PI*i/n)]);
 function stat(){const n=val(root,'n'),w=W(n),h=w.reduce((s,v,i)=>on[i]?[s[0]+v[0],s[1]+v[1]]:s,[0,0]),rl=root.querySelector('#rl').checked;
  const rd=w.map(v=>{const r=v[0]*h[0]+v[1]*h[1];return rl?Math.max(0,r-.4):r});return{n,w,h,rd}}
 function draw(){const c=col(),{n,w,h,rd}=stat();x.clearRect(0,0,x.W,x.H);
  x.beginPath();x.arc(cx,cy,U,0,7);x.strokeStyle=c.grid;x.lineWidth=1.5;x.stroke();line(x,cx-U-14,cy,cx+U+14,cy,c.grid);line(x,cx,cy-U-14,cx,cy+U+14,c.grid);
  w.forEach((v,i)=>{const col_=on[i]?c.acc:alpha(c.mut,.55);arrow(x,cx,cy,cx+v[0]*U,cy-v[1]*U,col_,on[i]?3:1.5);dot(x,cx+v[0]*(U+16),cy-v[1]*(U+16),9,on[i]?c.acc:c.surface||c.grid);txt(x,String(i+1),cx+v[0]*(U+16)-3.5,cy-v[1]*(U+16)+4,on[i]?'#fff':c.txt,'600 12px system-ui')});
  arrow(x,cx,cy,cx+h[0]*U*.9,cy-h[1]*U*.9,c.red,3.5);txt(x,'stored vector (2 numbers)',cx-70,28,c.txt,'600 12px system-ui');
  txt(x,'decoded value of each feature',bx,28,c.txt,'600 12px system-ui');const base=150,sc=45;line(x,bx,base,bx+bw,base,c.axis);
  rd.forEach((v,i)=>{const X=bx+6+i*(bw/n);x.fillStyle=on[i]?c.acc:c.org;const H=v*sc;x.fillRect(X,v>=0?base-H:base,bw/n-10,Math.abs(H));txt(x,v.toFixed(2),X-1,v>=0?base-H-5:base-H+14,c.txt,'11px ui-monospace');txt(x,String(i+1),X+6,base+100,on[i]?c.acc:c.mut,'600 12px system-ui');
   if(on[i])dot(x,X+(bw/n-10)/2,base+112,4,c.acc)});
  txt(x,'target: 1.00 for switched-on features, 0.00 for the rest',bx,base+138,c.mut,'11px system-ui');
  const err=rd.reduce((s,v,i)=>s+Math.abs(v-(on[i]?1:0)),0),k=on.slice(0,n).filter(Boolean).length;
  read(root,`<span>${n} features in 2 dimensions</span><span>${k} switched on</span><span class="c-red">total decoding error = ${err.toFixed(2)}</span><span>${k===0?'click a feature number or its bar to switch it on':k===1?'one active feature decodes well (the others still read non-zero until thresholded)':k*2>n+1?'dense: interference swamps the signal':'sparse enough to tolerate'}</span>`)}
 x.c.onpointerdown=e=>{const p=pos(x.c,e,x.W,x.H),{n,w}=stat();let hit=-1;w.forEach((v,i)=>{if(Math.hypot(cx+v[0]*(U+16)-p[0],cy-v[1]*(U+16)-p[1])<16)hit=i});
  if(p[0]>bx&&p[1]>110){const i=Math.floor((p[0]-bx)/(bw/n));if(i>=0&&i<n)hit=i}if(hit>=0){on[hit]=!on[hit];draw()}};
 bind(root,draw);root.querySelector('#rl').onchange=draw;root.querySelector('#clr').onclick=()=>{on=on.map(()=>false);draw()};reg(draw);draw()}},
/*@LABS@*/
};

export default {
  id:'transformers',
  startAt:0,
  title:'Transformers and LLM internals',
  summary:'How an LLM really works, from first principles: tokens and their cost, embeddings, attention and the KV cache, the Transformer block, pretraining and scaling laws, decoding, long context, and the open-model landscape. Every idea comes with worked numbers, verified code and an interactive lab.',
  labs,
  sections:[
  /* ------------------------------------------------------------------ 0 */
  {id:'map', title:'The map: what a GPT is',
   hook:'Before any detail, the whole machine on one page: text goes in, a probability for every possible next token comes out, and in between sit a few repeated blocks.',
   blocks:[
    {h:'A GPT in one picture', html:R`
      <p>A <b>Transformer</b> is a neural-network design introduced in the 2017 paper <i>Attention Is All You Need</i>. A <b>GPT</b> ("Generative Pre-trained Transformer") is the version used by almost every chat model today. It is <b>decoder-only</b>: it reads tokens from left to right and its single job is to output a probability for every possible <i>next</i> token. Everything else on this page is detail about how it does that well.</p>
      <p>The six stages, in order:</p>
      <div class="flow"><div class="st"><b>1 Tokenise</b><small>text → integer ids</small></div><i>→</i><div class="st"><b>2 Embed</b><small>id → vector of $d$ numbers (+ position)</small></div><i>→</i><div class="st"><b>3 Blocks ×L</b><small>attention + MLP, repeated</small></div><i>→</i><div class="st"><b>4 Final norm</b><small>tidy the vectors</small></div><i>→</i><div class="st"><b>5 Unembed</b><small>vector → one score per vocabulary token</small></div><i>→</i><div class="st"><b>6 Softmax</b><small>scores → probabilities</small></div></div>
      <p>Four words used throughout. A <b>token</b> is a piece of text (a word or word fragment) and the <b>vocabulary</b> is the fixed list of all pieces the model knows (GPT-2: 50,257). A <b>vector</b> is a list of numbers; $d$ (the <b>model width</b>, 768 in GPT-2 small) is how long each token's vector is. The <b>logits</b> are the raw scores from stage 5, one per vocabulary token; softmax (topic 1) turns them into probabilities that sum to 1.</p>
      <p>Try the lab: switch model size and prompt length and watch how the shapes change while the structure stays identical. Real models differ in <i>numbers</i> (more layers, wider vectors), not in design.</p>`},
    {lab:'gptmap'},
    {kind:'example', h:'The sentence "The cat sat on the" as numbers', html:R`
      <p>Using GPT-2's real tokenizer, then following the shapes through GPT-2 small ($d=768$, 12 layers, 12 heads). Rows are tokens, columns are numbers per token.</p>
      ~~~python
import numpy as np, tiktoken
enc = tiktoken.get_encoding("gpt2")
ids = enc.encode("The cat sat on the")
print(ids, [enc.decode([i]) for i in ids])

V, d, L, H, T = 50257, 768, 12, 12, len(ids)      # GPT-2 small
print("token ids          ", (T,))
print("after embedding    ", (T, d))
print("per-head dimension ", d // H)
print("attention scores   ", (H, T, T))
print("MLP hidden layer   ", (T, 4 * d))
print("logits             ", (T, V))
~~~
      ~~~out
[464, 3797, 3332, 319, 262] ['The', ' cat', ' sat', ' on', ' the']
token ids           (5,)
after embedding     (5, 768)
per-head dimension  64
attention scores    (12, 5, 5)
MLP hidden layer    (5, 3072)
logits              (5, 50257)
~~~
      <p>Notice the space: <code>" cat"</code> (with a leading space) is one token, different from <code>"cat"</code> without it. Notice also that the last stage outputs <b>one row of 50,257 scores for every input position</b>. For generation only the <i>last</i> row matters (it predicts the word after "the"); the earlier rows predict "cat", "sat", … and become useful during training.</p>`},
    {h:'Three jobs, repeated L times', html:R`
      <p>Inside the block stack, each token keeps one vector that gets refined layer by layer. Picture a team of people at desks, one per token, sharing a whiteboard that each person can read and add to:</p>
      <div class="analogy"><b>Analogy</b>Each layer has two phases. <b>Attention</b> is a round of questions across the room: every person asks "who has information I need?" and copies relevant notes from colleagues <i>to their left</i> (earlier tokens). <b>The MLP</b> is private thinking time: each person processes what they now know on their own. The <b>residual connection</b> is the whiteboard: updates are <i>added</i> to it, never overwriting what is already there.</div>
      <p>This running per-token vector is called the <b>residual stream</b>. Attention is the <i>only</i> place tokens exchange information; the MLP works on each token independently. Stack 12 to 100+ such layers and the stream goes from "which word is this?" in the early layers towards "what word should come next?" in the late ones.</p>
      <div class="callout"><b>In LLMs:</b> every number in a model's name or spec sheet maps onto this picture: <i>layers</i> = how many repeats, <i>hidden size</i> = $d$, <i>heads</i> = parallel attention patterns per layer, <i>vocabulary</i> = rows of the embedding table.</div>`},
    {h:'One sequence, many training examples', html:R`
      <p>A key reason GPTs train efficiently: because tokens only look <i>left</i> (the causal mask, section 3), a single pass over a sequence yields a prediction at <b>every</b> position at once. Take the 5 tokens above:</p>
      <table><tr><th>reads</th><th>must predict</th></tr><tr><td><code>The</code></td><td><code>cat</code></td></tr><tr><td><code>The cat</code></td><td><code>sat</code></td></tr><tr><td><code>The cat sat</code></td><td><code>on</code></td></tr><tr><td><code>The cat sat on</code></td><td><code>the</code></td></tr></table>
      <p>That is 4 training examples from one forward pass. The loss (topic 1) is the average over positions: $$\mathcal L=-\frac{1}{T-1}\sum_{t=1}^{T-1}\log p_\theta\!\left(x_{t+1}\mid x_1,\dots,x_t\right).$$ A 1,000-token document supplies 999 such examples in the same time one would otherwise spend on one. Generation, by contrast, is inherently sequential: one new token per pass (which is why section 3's KV cache matters).</p>`},
    {h:'Going deeper: where the parameters are', html:R`
      <p>Per layer, attention uses four $d\times d$ matrices (query, key, value, output) and the MLP uses two matrices of $d\times4d$ and $4d\times d$ in the classic design:</p>
      $$\underbrace{4d^2}_{\text{attention}}+\underbrace{8d^2}_{\text{MLP}}=12\,d^2\ \text{per layer}.$$
      <p>For GPT-2 small, $12\cdot768^2=7{,}077{,}888$ per layer, times 12 layers $=84.9$M, plus the 38.6M-entry embedding table and 0.8M position table ≈ 124M (section 4 does this exactly). So about <b>one third of a block is attention and two thirds is MLP</b>, and the embedding table is a surprisingly large share of small models but a rounding error in big ones. Use the rule of thumb $N\approx12\,L\,d^2$ for the "core" size of any standard Transformer.</p>
      <p><b>Why decoder-only won.</b> The original Transformer had an <i>encoder</i> (reads the whole input two-way) and a <i>decoder</i> (writes the output). BERT kept only the encoder (good for classification), GPT only the decoder. Decoder-only models scale cleanly, train on any raw text with the next-token objective, and handle every task as "continue this text" — so the industry converged on them.</p>`},
   ],
   terms:[
    ['Transformer','Neural-network design built from repeated attention + MLP blocks with residual connections.'],
    ['Decoder-only / GPT','A Transformer that reads left to right and predicts the next token.'],
    ['Model width $d$','Length of each token vector (768 for GPT-2 small, 4096 for a 7B model).'],
    ['Layer / block','One repeat of attention + MLP; models stack 12 to 100+.'],
    ['Residual stream','The per-token vector that every layer reads and adds updates to.'],
    ['Logits','Raw scores, one per vocabulary token, before softmax.'],
    ['Causal mask','Rule that a token may look only at itself and earlier tokens.']],
   takeaways:[
    'A GPT maps token ids → vectors → L blocks → one score per vocabulary token → probabilities.',
    'Attention moves information between tokens; the MLP processes each token alone; residuals add rather than replace.',
    'One forward pass on a $T$-token sequence gives $T-1$ training signals, but generation produces one token per pass.',
    'Rule of thumb: a block has $\\approx12d^2$ parameters, a third in attention and two thirds in the MLP.'],
   links:[['3Blue1Brown — Transformers, the tech behind LLMs','https://www.3blue1brown.com/lessons/gpt'],['Jay Alammar — The Illustrated GPT-2','https://jalammar.github.io/illustrated-gpt2/'],['Attention Is All You Need (the original paper)','https://arxiv.org/abs/1706.03762'],['Karpathy — Let\'s build GPT from scratch (video)','https://www.youtube.com/watch?v=kCc8FmEb1nY'],['Karpathy — nanoGPT','https://github.com/karpathy/nanoGPT']],
   check:[
    ['A prompt has $T=7$ tokens and the vocabulary has $V=50{,}257$. What is the shape of the logits and which row predicts the next word?', R`<p>Shape $(7, 50257)$: one row of $V$ scores per input position. Row 7 (the last) scores the word that comes <i>after</i> the prompt — the one generation uses. Rows 1–6 score tokens 2–7, which already exist; during training they are compared with the real tokens to form the loss.</p>`],
    ['Name the two sub-layers of a block and say what each does in one sentence.', R`<p><b>Attention</b> lets each token read information from earlier tokens (the only place tokens interact). The <b>MLP</b> transforms each token's vector independently, adding computed features. Both write their result <i>added</i> to the residual stream.</p>`],
    ['A training document is 1,000 tokens long. How many next-token predictions does one forward pass supervise?', R`<p>999: positions 1–999 each predict the following token (the 1000th token has no successor in this document). This is why a decoder-only model is so data-efficient per pass.</p>`],
    ['Using $N\approx12Ld^2$, estimate the core parameter count of a model with $L=32$ and $d=4096$.', R`<p>$12\times32\times4096^2=12\times32\times16{,}777{,}216=6{,}442{,}450{,}944\approx6.4$B. Adding the embedding tables (32,000 × 4096 twice ≈ 0.26B) and the fact that the real MLP is a bit narrower and uses 3 matrices gives the published 6.74B of Llama-2 7B (section 4 computes it exactly).</p>`],
    ['In the lab, how many attention scores does one layer of a 12-head model compute for a 100-token prompt?', R`<p>Each head has a $T\times T$ score grid: $12\times100\times100=120{,}000$ per layer. The $T^2$ growth is the root of the long-context cost in section 7.</p>`]]},

/*@S1*/
  /* ------------------------------------------------------------------ 1 */
  {id:'tokens', title:'Tokenization: text becomes integers',
   hook:'The model never sees letters or words, only integer ids of sub-word pieces. How those pieces are chosen explains odd model behaviour and, importantly, what you are billed for.',
   blocks:[
    {h:'Why not just letters, or just words?', html:R`
      <p>A computer needs a fixed menu of symbols it can turn into numbers. There are three natural choices:</p>
      <table><tr><th>unit</th><th>menu size</th><th>sequence length</th><th>problem</th></tr>
      <tr><td>characters / bytes</td><td>~256–1,000</td><td>very long (every letter is a step)</td><td>attention cost grows with length$^2$; the model must learn spelling → meaning from scratch</td></tr>
      <tr><td>whole words</td><td>millions</td><td>short</td><td>huge table; any unseen word, typo or name is "unknown"</td></tr>
      <tr><td><b>sub-words</b></td><td><b>30,000–200,000</b></td><td>moderate</td><td>common words are one piece, rare words split into familiar pieces, anything can be spelled</td></tr></table>
      <div class="analogy"><b>Analogy</b>Think of LEGO. Single studs (characters) can build anything but take forever. Pre-built whole houses (words) are quick but you can only build the houses in the catalogue. Standard bricks of several sizes (sub-words) build anything reasonably fast, and the most-used shapes are the most common bricks.</div>
      <p>The dominant method for choosing the bricks is <b>byte-pair encoding (BPE)</b>: start from single characters and repeatedly fuse the most frequent neighbouring pair. Frequent chunks (<code>the</code>, <code>ing</code>, <code>tion</code>, <code>def </code>) end up as single tokens <i>automatically</i>, with no linguist involved.</p>`},
    {h:'Byte-pair encoding, step by step', html:R`
      <p><b>Training the tokenizer</b> (done once, before the model is trained, on a big text sample):</p>
      <ol><li>Split the text into words and write each word as single characters plus an end-of-word marker <code>_</code> (so a word's ending is distinguishable from the same letters mid-word).</li>
      <li>Count every <b>adjacent pair</b> of symbols, weighting by how often each word occurs.</li>
      <li>Pick the most frequent pair and <b>merge</b> it into a new single symbol everywhere. Record the merge.</li>
      <li>Repeat from step 2 until the vocabulary reaches the target size (<i>base characters + number of merges</i>).</li></ol>
      <p><b>Using the tokenizer</b> on any new text: split into characters, then replay the recorded merges <i>in the order they were learned</i>. The order matters: earlier merges are more frequent and take priority.</p>`},
    {kind:'example', h:'Worked example: the classic "low / lower / newest / widest" corpus', html:R`
      <p>Corpus: <code>low</code> ×5, <code>lower</code> ×2, <code>newest</code> ×6, <code>widest</code> ×3. As symbols: <code>l o w _</code> (×5), <code>l o w e r _</code> (×2), <code>n e w e s t _</code> (×6), <code>w i d e s t _</code> (×3). Counting pairs, weighted by word frequency: <code>(e,s)</code> appears in <i>newest</i> (6) and <i>widest</i> (3) = <b>9</b>; <code>(s,t)</code> = 9; <code>(t,_)</code> = 9; <code>(w,e)</code> = 2 + 6 = 8; <code>(l,o)</code> = 5 + 2 = 7. Three pairs tie at 9, so we take the first seen, <code>(e,s)</code> → <code>es</code>. Next round <code>(es,t)</code> now has count 9 and wins, then <code>(est,_)</code>, and so on. The code below does exactly this and then tokenises <i>words it has never seen</i>.</p>
      ~~~python
from collections import Counter

def pair_counts(words):                      # words: {tuple_of_symbols: frequency}
    c = Counter()
    for w, f in words.items():
        for a, b in zip(w, w[1:]):
            c[(a, b)] += f
    return c

def merge(words, pair):
    a, b = pair
    out = {}
    for w, f in words.items():
        new, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i + 1]) == pair:
                new.append(a + b); i += 2
            else:
                new.append(w[i]); i += 1
        out[tuple(new)] = f
    return out

corpus = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
words = {tuple(w) + ("_",): f for w, f in Counter(corpus.split()).items()}   # "_" marks end of word
print(pair_counts(words).most_common(6))

merges = []
for _ in range(10):
    pc = pair_counts(words)
    best = max(pc, key=pc.get)               # most frequent adjacent pair (first one on ties)
    merges.append(best)
    words = merge(words, best)

print(merges)
print(words)

def encode(word):                            # replay the merges, in order, on a NEW word
    sym = list(word) + ["_"]
    for pair in merges:
        i = 0
        while i < len(sym) - 1:
            if (sym[i], sym[i + 1]) == pair:
                sym[i:i + 2] = [sym[i] + sym[i + 1]]
            else:
                i += 1
    return sym

for w in ["lowest", "newer", "wider", "zebra"]:
    print(w, "->", encode(w))
~~~
      ~~~out
[(('e', 's'), 9), (('s', 't'), 9), (('t', '_'), 9), (('w', 'e'), 8), (('l', 'o'), 7), (('o', 'w'), 7)]
[('e', 's'), ('es', 't'), ('est', '_'), ('l', 'o'), ('lo', 'w'), ('n', 'e'), ('ne', 'w'), ('new', 'est_'), ('low', '_'), ('w', 'i')]
{('low_',): 5, ('low', 'e', 'r', '_'): 2, ('newest_',): 6, ('wi', 'd', 'est_'): 3}
lowest -> ['low', 'est_']
newer -> ['new', 'e', 'r', '_']
wider -> ['wi', 'd', 'e', 'r', '_']
zebra -> ['z', 'e', 'b', 'r', 'a', '_']
~~~
      <p><b>Reading the result.</b> "lowest" never appeared in the corpus, yet it tokenises into two meaningful pieces <code>low</code> + <code>est_</code> because both are learned chunks. "zebra" shares nothing with the corpus, so it falls all the way back to single characters: <b>it can still be encoded</b>, just expensively (6 tokens for 5 letters). That graceful fallback is why sub-word tokenizers never need an "unknown word" token.</p>`},
    {lab:'bpe'},
    {h:'Byte-level BPE and real tokenizers', html:R`
      <p>Production tokenizers (GPT-2 onward, Llama 3, and others) run BPE on <b>bytes</b> rather than characters. Every text is first encoded as UTF-8 bytes, so the base alphabet is exactly 256 symbols and <i>any</i> string in <i>any</i> language or emoji is representable. GPT-2's vocabulary is $256$ bytes $+\,50{,}000$ learned merges $+\,1$ special token $=50{,}257$. Before BPE runs, a <b>pre-tokenisation</b> pattern splits text into word-like chunks, so merges never cross word boundaries and a space is attached to the <i>start</i> of the next word (<code>" cat"</code>, not <code>"cat "</code>).</p>
      <p>Try the real thing with OpenAI's <code>tiktoken</code> library (<code>pip install tiktoken</code>). Every id and split below is produced by running the code.</p>
      ~~~python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")          # the GPT-3.5 / GPT-4 tokenizer
for s in ["Hello world", "hello", " hello", "strawberry", "tokenization", "12345678", "9.11", "9.9"]:
    ids = enc.encode(s)
    print(repr(s), ids, [enc.decode([i]) for i in ids])

g2 = tiktoken.get_encoding("gpt2")
print(g2.n_vocab, g2.eot_token, g2.n_vocab - 256 - 1)   # vocabulary, end-of-text id, learned merges
~~~
      ~~~out
'Hello world' [9906, 1917] ['Hello', ' world']
'hello' [15339] ['hello']
' hello' [24748] [' hello']
'strawberry' [496, 675, 15717] ['str', 'aw', 'berry']
'tokenization' [5963, 2065] ['token', 'ization']
'12345678' [4513, 10961, 2495] ['123', '456', '78']
'9.11' [24, 13, 806] ['9', '.', '11']
'9.9' [24, 13, 24] ['9', '.', '9']
50257 50256 50000
~~~
      <p>Four consequences to remember:</p>
      <ul><li><code>"hello"</code> and <code>" hello"</code> are <b>different tokens with different ids</b> (15339 vs 24748). A prompt that ends with a stray space can push the model off its usual path.</li>
      <li><code>"strawberry"</code> is three tokens, <code>str</code> + <code>aw</code> + <code>berry</code>. The model sees three opaque ids, not ten letters, which is why letter-counting and spelling tasks are genuinely hard for it.</li>
      <li>Numbers are chopped into arbitrary chunks (<code>123</code>, <code>456</code>, <code>78</code>); <code>9.11</code> is <code>9</code> <code>.</code> <code>11</code> while <code>9.9</code> is <code>9</code> <code>.</code> <code>9</code>, so the model compares "11" with "9" and is tempted to say 9.11 is bigger. Arithmetic weakness is partly a tokenizer artefact.</li>
      <li>The tokenizer is a <b>fixed, separate artefact</b> shipped with the model. Using the wrong one produces garbage, as if reading a book with the wrong alphabet.</li></ul>`},
    {h:'Tokens are what you pay for (not characters)', html:R`
      <p>A common assumption: "API cost depends on how many characters or words I send." <b>It does not.</b> Providers meter and bill by <b>tokens</b>, both the ones you send (input) and the ones the model writes (output, normally priced higher). Context-window limits and rate limits are also counted in tokens. Characters only matter indirectly through how many tokens they turn into, and that ratio varies enormously with <b>language, script, content type and tokenizer</b>:</p>
      <ul><li><b>English prose</b> averages about 4 characters per token (in the sample below, 49 characters → 12 tokens).</li>
      <li><b>Other languages</b> are usually split more finely because the tokenizer's training text was mostly English. The same sentence in Hindi cost 55 tokens on <code>cl100k_base</code>, about 4.6× the English count, even though it is about the same length in characters.</li>
      <li><b>Code and JSON</b> are token-hungry: quotes, brackets, indentation and punctuation are often tokens of their own. Minified or compact formats cost less than pretty-printed ones.</li>
      <li><b>Digits, emoji and rare words</b> fragment into several tokens.</li>
      <li>Newer tokenizers help: the same Hindi sentence is 19 tokens on <code>o200k_base</code> (the larger 200k vocabulary was trained on more multilingual text).</li></ul>
      <p>Use the lab to see the actual split and cost: the first four samples are the same sentence in four languages.</p>`},
    {lab:'tokcost'},
    {kind:'example', h:'Worked example: the same sentence, four languages, a million requests', html:R`
      <p>Take an illustrative price of 2.50 USD per 1,000,000 input tokens. Cost of one message = tokens × price ÷ 1,000,000. For a million messages the "÷ 1,000,000" cancels, leaving <b>tokens × price</b> in USD:</p>
      ~~~python
import tiktoken
cl, o2 = tiktoken.get_encoding("cl100k_base"), tiktoken.get_encoding("o200k_base")
texts = {
  "English":  "The cat sat on the mat and watched the rain fall.",
  "Spanish":  "El gato se sentó en la alfombra y miró caer la lluvia.",
  "Hindi":    "बिल्ली चटाई पर बैठी और बारिश को गिरते हुए देखती रही।",
  "Japanese": "猫はマットの上に座って、雨が降るのを眺めていた。",
}
price = 2.50                                   # illustrative dollars per 1M input tokens
print(f"{'':9}{'chars':>6}{'bytes':>7}{'cl100k':>8}{'o200k':>7}   USD per 1M messages (cl100k / o200k)")
for k, s in texts.items():
    a, b = len(cl.encode(s)), len(o2.encode(s))
    print(f"{k:9}{len(s):6}{len(s.encode()):7}{a:8}{b:7}   {a * price:7.2f} / {b * price:7.2f}")
~~~
      ~~~out
          chars  bytes  cl100k  o200k   USD per 1M messages (cl100k / o200k)
English      49     49      12     12     30.00 /   30.00
Spanish      54     56      21     16     52.50 /   40.00
Hindi        52    136      55     19    137.50 /   47.50
Japanese     24     72      28     22     70.00 /   55.00
~~~
      <p><b>What to take away.</b> Japanese has the <i>fewest</i> characters yet costs more than English, so characters are clearly not the unit that matters. Hindi on <code>cl100k</code> is 4.6× English, and switching to the newer tokenizer cuts it to 1.6×. Before launching a product in another language, measure its token counts; do not extrapolate from English. The bytes column explains why: Hindi needs 3 UTF-8 bytes per character, and an older tokenizer may have learned few merges for those byte sequences (the <code>\xE0\xA4</code> fragments in the lab).</p>`},
    {h:'Going deeper: vocabulary size is a trade-off', html:R`
      <p>A larger vocabulary means <b>shorter sequences</b> (cheaper attention, more text per context window) but a <b>bigger embedding table</b> and rarer tokens that get few training examples. The table has $V\times d$ numbers:</p>
      ~~~python
d = 4096
for name, V in [("Llama-2 (32k vocab)", 32000), ("Llama-3 (128k vocab)", 128256)]:
    print(f"{name:22} embedding table = {V * d:,} parameters")
~~~
      ~~~out
Llama-2 (32k vocab)    embedding table = 131,072,000 parameters
Llama-3 (128k vocab)   embedding table = 525,336,576 parameters
~~~
      <p>Quadrupling the vocabulary added about 0.4B parameters per table (the input embedding and the output head are separate in these models). The payoff, as the Llama 3 report puts it: its 128K vocabulary (100K tokens from the tiktoken tokenizer plus 28K for non-English languages) raised English compression from 3.17 to 3.94 characters per token, so the same context window and the same training compute cover more text.</p>
      <p><b>Odd corners worth knowing.</b> (1) <i>Glitch tokens</i>: strings that made it into the vocabulary but almost never appear in the model's training data have barely trained embeddings, so the model reacts erratically to them. (2) <i>Special tokens</i> such as <code>&lt;|endoftext|&gt;</code> mark document ends; chat models add role markers (system / user / assistant) that the chat template inserts around your messages, and they cost tokens too. (3) Alternatives to BPE exist (WordPiece in BERT, the Unigram model in SentencePiece), with the same goal: a sub-word menu learned from data.</p>`},
   ],
   terms:[
    ['Token','One piece of text the model reads or writes; typically a word or sub-word.'],
    ['Vocabulary','The fixed list of all tokens (30k–200k) with their integer ids.'],
    ['BPE','Byte-pair encoding: repeatedly merge the most frequent adjacent pair to build the vocabulary.'],
    ['Byte-level','Working on UTF-8 bytes so every possible text can be encoded.'],
    ['Pre-tokenisation','Rule that splits text into word-like chunks before BPE merges are applied.'],
    ['Special token','Reserved token with a structural role, e.g. end-of-text or a chat role marker.'],
    ['Compression ratio','Characters per token; higher means cheaper text.']],
   takeaways:[
    'BPE learns its vocabulary from data by merging the most frequent adjacent pair, repeatedly; encoding replays the merges in order.',
    'Byte-level BPE can encode any text, but unfamiliar scripts and rare strings split into many tokens.',
    'API cost, context limits and rate limits are measured in <b>tokens</b>, not characters; languages, code and numbers tokenise very differently.',
    'Spelling, counting letters and digit arithmetic are hard partly because the model sees token ids, not characters.'],
   links:[['Karpathy — Let\'s build the GPT Tokenizer (video)','https://www.youtube.com/watch?v=zduSFxRajkE'],['Sennrich et al. — Neural Machine Translation of Rare Words with Subword Units (BPE paper)','https://arxiv.org/abs/1508.07909'],['Hugging Face course — Byte-Pair Encoding tokenization','https://huggingface.co/learn/llm-course/chapter6/5'],['openai/tiktoken','https://github.com/openai/tiktoken'],['Petrov et al. — Language model tokenizers introduce unfairness between languages','https://arxiv.org/abs/2305.15425']],
   check:[
    ['Corpus: <code>hug</code> ×10, <code>pug</code> ×5, <code>pun</code> ×12, <code>bun</code> ×4, <code>hugs</code> ×5, written as single letters (no end marker). What are the first two BPE merges?', R`<p>Count weighted pairs: <code>(u,g)</code> = hug 10 + pug 5 + hugs 5 = <b>20</b>; <code>(p,u)</code> = 5 + 12 = 17; <code>(u,n)</code> = 12 + 4 = 16; <code>(h,u)</code> = 10 + 5 = 15. The winner is <code>(u,g)</code> → <code>ug</code>.</p><p>Words become <code>h ug</code> ×10, <code>p ug</code> ×5, <code>p u n</code> ×12, <code>b u n</code> ×4, <code>h ug s</code> ×5. Recount: <code>(u,n)</code> = 16, <code>(h,ug)</code> = 15, <code>(p,u)</code> = 12, <code>(p,ug)</code> = 5. Second merge: <code>(u,n)</code> → <code>un</code>.</p>`],
    ['Your English prompt costs about 30 USD per million calls. The same sentence in Hindi, measured at 55 tokens against 12 for English on the same tokenizer, is sent a million times. Estimate the cost and explain why characters don\'t explain it.', R`<p>Cost scales with tokens: 30 × 55/12 ≈ 137.50 USD. The two sentences have about the same number of characters (49 vs 52), but Hindi characters take 3 UTF-8 bytes each and the tokenizer learned few merges for them, so each sentence breaks into many short fragments. Billing counts tokens, not characters.</p>`],
    ['Why do language models often miscount the letter "r" in "strawberry"?', R`<p>The tokenizer turns it into three tokens, <code>str</code> + <code>aw</code> + <code>berry</code> (ids 496, 675, 15717). The model operates on those ids and their embeddings; the individual letters are never directly visible. It must have memorised the spelling of each piece to count, which it does unreliably.</p>`],
    ['<code>"hello"</code> and <code>" hello"</code> have ids 15339 and 24748. What practical mistake does this warn against?', R`<p>Whitespace is part of the token. If a prompt template ends with a trailing space, the model sees a different token sequence than it saw in training (where a space normally begins the <i>next</i> word's token) and may continue unnaturally. Avoid stray leading and trailing spaces in prompts and few-shot examples.</p>`],
    ['Compute the embedding-table size for $V=128{,}256$ and $d=4096$, and say how it compares with $V=32{,}000$.', R`<p>$128{,}256\times4096=525{,}336{,}576$ parameters versus $32{,}000\times4096=131{,}072{,}000$: about <b>4.0×</b> larger (an extra 394M). The trade is a longer-reaching vocabulary (shorter sequences) for a heavier table.</p>`]]},

/*@S2*/
  /* ------------------------------------------------------------------ 2 */
  {id:'embed', title:'Embeddings and positional encodings',
   hook:'Integers carry no meaning, so each token id is swapped for a learned vector. But attention alone cannot tell "dog bites man" from "man bites dog", so position must be injected too.',
   blocks:[
    {h:'An embedding is a learned lookup table', html:R`
      <p>A token id like 3797 is just a label: 3797 is not "more" than 3796 in any sense. The model needs a representation where <i>meaning can be compared</i>. The fix is an <b>embedding matrix</b> $E$ with one row per vocabulary entry and $d$ columns. Token $i$ is represented by row $i$, a vector of $d$ numbers:</p>
      $$\mathbf{x}_i=E[i]\qquad\Longleftrightarrow\qquad \mathbf{x}_i=\text{onehot}(i)\cdot E.$$
      <p>The right-hand form shows an embedding is just a matrix product with a one-hot vector (all zeros, a single 1 at position $i$), which "selects" row $i$. Implementations use the lookup because it is faster. The entries of $E$ are ordinary <b>trainable weights</b>: they start random and are adjusted by gradient descent like every other weight, so that tokens used in similar contexts end up with similar vectors.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(0)
V, d = 6, 4                                  # tiny vocabulary of 6 tokens, 4 numbers each
E = rng.normal(size=(V, d)).round(2)         # the embedding table: one row per token id
tok = 3
onehot = np.eye(V)[tok]                      # [0, 0, 0, 1, 0, 0]
print(E[tok])                                # table lookup
print(onehot @ E)                            # the same thing as a matrix product
print(np.allclose(E[tok], onehot @ E))
~~~
      ~~~out
[-2.33 -0.22 -1.25 -0.73]
[-2.33 -0.22 -1.25 -0.73]
True
~~~
      <p><b>Size.</b> GPT-2 small has $50{,}257\times768=38{,}597{,}376$ embedding parameters, about 31% of the whole 124M model. For big models the table is a few percent. The <b>output head</b> (unembedding) is a second $d\times V$ matrix that turns the final vector into one score per token; GPT-2 <b>ties</b> it to $E$ (logit of token $j$ = dot product of the final vector with $E[j]$), which is natural: a vector that points towards token $j$'s embedding scores token $j$ highly.</p>
      <div class="callout"><b>In LLMs:</b> an embedding is <i>not</i> the final meaning of a word. It is the starting point. The word "bank" has one input vector; the attention layers then rewrite it using the surrounding words (river vs money), so by the late layers each token's vector is contextual. The same table also puts related tokens near each other, which is what the lab below shows in miniature.</div>`},
    {h:'Meaning as geometry', html:R`
      <p>Using the dot product and cosine similarity from topic 1: two tokens whose vectors point the same way are used similarly. Better still, <i>differences</i> between vectors can encode relationships. In the classic word2vec experiments, "king − man + woman" lands near "queen", because the offset man → woman (gender) and the offset king → queen are nearly the same arrow. The lab uses hand-built 3-D vectors to make this visible: people words are arranged along gender, royalty and age; each country has its capital at the <i>same offset</i> from it.</p>
      <p><b>Reality check.</b> Real embeddings have 768–12,288 dimensions whose individual axes are not labelled; relationships such as these are directions that are usually spread across many dimensions. The analogy arithmetic works only approximately and only for some relations. Treat it as intuition for "directions carry meaning", not as something to rely on in a product.</p>`},
    {lab:'embed3d'},
    {h:'Why position must be added', html:R`
      <p>Attention (section 3) compares every token with every other using only their <i>vectors</i>. Nothing in that operation depends on <i>where</i> a token sits. The consequence is exact: <b>shuffle the inputs and the outputs are the same rows, shuffled</b>. Without extra information, "dog bites man" and "man bites dog" are indistinguishable bags of words. The code below checks this with a bare attention layer (explained fully in section 3; here only the shuffling behaviour matters).</p>
      ~~~python
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def attn(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    A = softmax(Q @ K.T / np.sqrt(K.shape[1]))
    return A @ V

rng = np.random.default_rng(1)
T, d = 4, 8
X = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
perm = [2, 0, 3, 1]
out, out_perm = attn(X, Wq, Wk, Wv), attn(X[perm], Wq, Wk, Wv)
print("shuffling the input just shuffles the output:", np.allclose(out[perm], out_perm))
~~~
      ~~~out
shuffling the input just shuffles the output: True
~~~
      <p>So the model must be told each token's position. Four approaches, in order of historical appearance:</p>
      <table><tr><th>method</th><th>how</th><th>used by</th></tr>
      <tr><td><b>Learned absolute</b></td><td>a second table $P[\text{position}]$ added to the token embedding; GPT-2: $1024\times768=786{,}432$ weights</td><td>GPT-2, BERT; cannot go past its trained length</td></tr>
      <tr><td><b>Sinusoidal</b></td><td>a fixed formula of sines and cosines added to the embedding</td><td>the original Transformer</td></tr>
      <tr><td><b>RoPE</b> (rotary)</td><td>rotate query and key vectors by an angle proportional to position, inside attention</td><td>Llama, Mistral, Qwen, DeepSeek and most open models</td></tr>
      <tr><td><b>ALiBi</b></td><td>subtract a penalty proportional to distance from each attention score</td><td>BLOOM, MPT</td></tr></table>`},
    {h:'Sinusoidal codes: a clock with many hands', html:R`
      <p>The original recipe gives position $pos$ a vector whose entries are sines and cosines of different speeds:</p>
      $$PE_{pos,\,2i}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),\qquad PE_{pos,\,2i+1}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right).$$
      <div class="analogy"><b>Analogy</b>Reading a clock: the second hand spins fast, the minute hand slower, the hour hand slowest. Together the three angles identify the time uniquely even though each hand repeats. Early dimensions here are the "second hand" (they change every position), late dimensions the "hour hand" (they barely move), and the combination is a unique fingerprint for each position. It is also like writing numbers in binary, where low bits flip fast and high bits flip slowly.</div>
      <p>The result is simply added to the token embedding. Why it works: (1) every position gets a distinct vector with no training and no length limit in principle; (2) nearby positions get similar vectors; (3) the code for position $pos+k$ is a fixed linear function of the code for $pos$, so a network can learn to read "k steps away".</p>
      ~~~python
def sinusoidal(T, d):
    pos = np.arange(T)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / 10000 ** (i / d)
    pe = np.zeros((T, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angle), np.cos(angle)
    return pe

np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sinusoidal(4, 8))                       # positions 0..3, d = 8
pe = sinusoidal(64, 64)
sim = pe @ pe.T / 32                          # divide by d/2 so that sim(p, p) = 1
print("sim(10,10)=%.2f  sim(10,11)=%.2f  sim(10,20)=%.2f  sim(10,50)=%.2f" % (sim[10, 10], sim[10, 11], sim[10, 20], sim[10, 50]))
~~~
      ~~~out
[[ 0.     1.     0.     1.     0.     1.     0.     1.   ]
 [ 0.841  0.54   0.1    0.995  0.01   1.     0.001  1.   ]
 [ 0.909 -0.416  0.199  0.98   0.02   1.     0.002  1.   ]
 [ 0.141 -0.99   0.296  0.955  0.03   1.     0.003  1.   ]]
sim(10,10)=1.00  sim(10,11)=0.97  sim(10,20)=0.66  sim(10,50)=0.48
~~~
      <p><b>Read the table.</b> Position 0 is $[0,1,0,1,\dots]$ (sin 0 = 0, cos 0 = 1). In position 1, the first pair is $(\sin1,\cos1)=(0.841,0.540)$ and the next pairs change ten times more slowly ($\sin(1/10)=0.100$, $\sin(1/100)=0.010$, …). The similarity row shows the locality: position 10 resembles 11 (0.97), less so 20 (0.66), and 50 only weakly (0.48).</p>`},
    {lab:'sinpe'},
    {h:'RoPE: encode position as rotation', html:R`
      <p>Modern models mostly use <b>rotary position embedding (RoPE)</b>. Instead of adding something to the input, it <i>rotates</i> the query and key vectors inside attention. Treat a $d$-long vector as $d/2$ two-dimensional pairs. A 2-D rotation by angle $\phi$ is the matrix $R(\phi)=\begin{pmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{pmatrix}$. A token at position $m$ gets its pair rotated by $m\theta$, where each pair $i$ has its own speed $\theta_i=10000^{-2i/d}$ (fast to slow, like the clock hands above).</p>
      <p>The magic is in the dot product that attention computes. For a query at position $m$ and a key at position $n$:</p>
      $$\big(R(m\theta)\,\mathbf q\big)^{\!\top}\big(R(n\theta)\,\mathbf k\big)=\mathbf q^{\top}R(m\theta)^{\top}R(n\theta)\,\mathbf k=\mathbf q^{\top}R\big((n-m)\theta\big)\,\mathbf k,$$
      <p>because rotating by $-m\theta$ then $n\theta$ is one rotation by $(n-m)\theta$. <b>The score depends only on the gap $n-m$</b>, never on absolute positions. That is exactly what language needs: "the word two before me" means the same thing anywhere in the text.</p>
      <p><b>Worked example (2-D, one pair).</b> Let $\mathbf q=\mathbf k=(1,0)$ and $\theta=1$ rad per position. The rotated dot product is $\cos((m-n)\theta)$: for $(m,n)=(1,0)$ it is $\cos1=0.540$; for $(5,4)$ it is again $0.540$; for $(10,7)$ it is $\cos3=-0.990$. Same gap, same score; bigger gap, different score. The code verifies the property on random 8-dimensional vectors with four pairs:</p>
      ~~~python
def rot(x, pos, base=10000.0):
    d = x.shape[-1]
    theta = base ** (-np.arange(0, d, 2) / d)       # one speed per 2-D pair
    a = pos * theta
    x1, x2 = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2] = x1 * np.cos(a) - x2 * np.sin(a)
    out[1::2] = x1 * np.sin(a) + x2 * np.cos(a)
    return out

rng = np.random.default_rng(2)
q, k = rng.normal(size=8), rng.normal(size=8)
for m, n in [(3, 1), (10, 8), (103, 101), (500, 498)]:
    print(m, n, "gap", m - n, "-> q.k =", round(float(rot(q, m) @ rot(k, n)), 6))
~~~
      ~~~out
3 1 gap 2 -> q.k = -1.001413
10 8 gap 2 -> q.k = -1.001413
103 101 gap 2 -> q.k = -1.001413
500 498 gap 2 -> q.k = -1.001413
~~~
      <p>Positions from 3 to 500, identical score whenever the gap is 2. RoPE is applied to queries and keys (never values) in <b>every attention layer</b>, so position is available throughout the network instead of only at the input. Play with it:</p>`},
    {lab:'rope'},
    {h:'Going deeper: wavelengths, and stretching the context', html:R`
      <p>Each pair completes one full turn every $2\pi/\theta_i$ positions (its <b>wavelength</b>). With head size 128 and base 10,000, the fastest pair turns every 6.3 positions and the slowest every 54,410. Fast pairs separate neighbours; slow pairs separate distant tokens.</p>
      ~~~python
for d_head, base in [(128, 10000), (128, 500000)]:
    theta = base ** (-np.arange(0, d_head, 2) / d_head)
    print(f"base {base:>6}: fastest pair turns every {2*np.pi/theta[0]:.1f} positions, slowest every {2*np.pi/theta[-1]:,.0f}")
~~~
      ~~~out
base  10000: fastest pair turns every 6.3 positions, slowest every 54,410
base 500000: fastest pair turns every 6.3 positions, slowest every 2,559,196
~~~
      <p><b>Why this matters for long context.</b> A model trained on 4,096-token texts has only ever seen angles up to $4096\theta_i$. Asked to read 16,384 tokens, the angles go into territory it never saw and quality collapses. Two standard fixes: <b>position interpolation</b> (divide every position by a scale $s=16384/4096=4$ so the angles stay in the trained range, then fine-tune briefly) and <b>raising the base</b> so the slow pairs rotate even more slowly (Llama 3 uses base 500,000, per its technical report; the table above shows the slowest wavelength growing 47×). YaRN and related methods refine both ideas. Section 7 returns to this.</p>
      <p><b>Why only queries and keys?</b> Attention weights are where relative order is needed. Values carry <i>content</i> to be mixed; rotating them would make the output depend on absolute position and scramble the content.</p>`},
   ],
   terms:[
    ['Embedding matrix','Trainable table with one $d$-long row per vocabulary token.'],
    ['One-hot','A vector with a single 1; multiplying by it selects a row.'],
    ['Tied embeddings','Using the same matrix for the input embedding and the output head.'],
    ['Positional encoding','Information telling the model where each token sits in the sequence.'],
    ['Sinusoidal encoding','Fixed sine/cosine codes of many frequencies, added to embeddings.'],
    ['RoPE','Rotary embedding: rotate query/key pairs by position-dependent angles so scores depend on the gap.'],
    ['Position interpolation','Rescale positions so a longer text maps into the trained angle range.']],
   takeaways:[
    'An embedding is a trainable row lookup (equivalently one-hot × matrix); it is the starting point, not the final meaning.',
    'Attention ignores order by itself: shuffling inputs just shuffles outputs, so position must be injected.',
    'Sinusoidal codes give each position a unique, locally smooth fingerprint; RoPE rotates $q$ and $k$ so that $q\\cdot k$ depends only on the gap.',
    'RoPE\'s angles define what lengths the model has seen; extending context means rescaling positions or raising the base.'],
   links:[['Jay Alammar — The Illustrated Word2vec','https://jalammar.github.io/illustrated-word2vec/'],['RoFormer: Enhanced Transformer with Rotary Position Embedding','https://arxiv.org/abs/2104.09864'],['Kazemnejad — Transformer positional encoding, explained','https://kazemnejad.com/blog/transformer_architecture_positional_encoding/'],['EleutherAI — Rotary Embeddings: a relative revolution','https://blog.eleuther.ai/rotary-embeddings/'],['Mikolov et al. — Efficient Estimation of Word Representations (word2vec)','https://arxiv.org/abs/1301.3781']],
   check:[
    ['With $E=\\begin{bmatrix}1&2\\\\3&4\\\\5&6\\end{bmatrix}$ and token id 1 (rows numbered from 0), what are $E[1]$ and onehot$\\cdot E$?', R`<p>The one-hot vector is $[0,1,0]$. Multiplying: $0\cdot[1,2]+1\cdot[3,4]+0\cdot[5,6]=[3,4]$, the same as reading row 1 directly.</p>`],
    ['Why would a model with no positional information treat "dog bites man" and "man bites dog" identically?', R`<p>Self-attention compares vectors only; no step uses the index of a token. Reordering the input merely reorders the output rows (verified in the code above), so the information "who bit whom" is not present. Position codes add the missing ordering signal.</p>`],
    ['From the printed table, what is the sinusoidal code (first two entries) at position 2, and why do the entries after them change so little?', R`<p>Position 2, first pair: $(\sin2,\cos2)=(0.909,-0.416)$. Later pairs use angle $2/10^{2i/d}$, which for $i=3$, $d=8$ is $2/1000=0.002$, so $\sin\approx0.002$ and $\cos\approx1$: the slow "hour hand" dimensions barely move across nearby positions.</p>`],
    ['RoPE with one pair, $\\mathbf q=\\mathbf k=(1,0)$, $\\theta=0.5$. What score do positions $(m,n)=(6,2)$ give, and $(106,102)$?', R`<p>Score $=\cos((m-n)\theta)$. For both, $m-n=4$, so $\cos(4\cdot0.5)=\cos2=-0.416$. Equal because only the gap matters.</p>`],
    ['Why is RoPE applied to queries and keys but not to values?', R`<p>Position is needed to decide <i>how much</i> to attend (the score $q\cdot k$). Values are the <i>content</i> being averaged; rotating them would inject absolute-position artefacts into the content and make the output depend on where a token sits rather than what it says.</p>`]]},

/*@S3*/
  /* ------------------------------------------------------------------ 3 */
  {id:'attention', title:'Self-attention, multi-head attention and the KV cache',
   hook:'The one operation that lets tokens read each other. Understand softmax(QKᵀ/√d)V and the causal mask, and the KV cache (the trick that makes generation affordable) follows naturally.',
   blocks:[
    {h:'The question attention answers', html:R`
      <p>Consider: <i>"The animal didn't cross the street because <b>it</b> was too tired."</i> To process "it", the model must work out that "it" means "animal" (not "street"). More generally, every token's meaning depends on <b>other tokens</b>, and which ones matters depends on the token. <b>Self-attention</b> is the mechanism that lets each token look at the others, decide how relevant each is, and pull in a blend of their information.</p>
      <p>Each token's vector $\mathbf x$ is turned, by three learned matrices, into three different vectors:</p>
      <ul><li>a <b>query</b> $\mathbf q=\mathbf x W_Q$: "what am I looking for?"</li>
      <li>a <b>key</b> $\mathbf k=\mathbf x W_K$: "what do I offer / how should I be matched?"</li>
      <li>a <b>value</b> $\mathbf v=\mathbf x W_V$: "what I hand over if you choose me."</li></ul>
      <div class="analogy"><b>Analogy</b>A library with soft matching. You walk in with a question (query). Every book has a spine label (key) and contents (value). You compare your question with every label, giving each book a relevance score; then, instead of reading only the best match, you <i>blend</i> the contents of all books in proportion to relevance. Different tokens ask different questions, so each one blends a different mixture.</div>
      <p>Keys and queries are separate because "what I am searching for" and "what I advertise" are different jobs. A verb may search for its subject, while a noun advertises "I am a subject-like noun". The value is separate again: what you retrieve need not be what you matched on.</p>`},
    {h:'The formula', html:R`
      <p>Stack all tokens' queries, keys and values into matrices $Q,K,V$ with one row per token ($T$ tokens, $d_k$ numbers each). Then</p>
      $$\text{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V.$$
      <ol><li><b>Scores.</b> $QK^\top$ is a $T\times T$ grid; entry $(i,j)$ is the dot product $\mathbf q_i\cdot\mathbf k_j$ (topic 1): how well token $i$'s question matches token $j$'s label.</li>
      <li><b>Scale.</b> Divide by $\sqrt{d_k}$ (explained below) to keep scores in a sensible range.</li>
      <li><b>Mask.</b> $M$ adds $-\infty$ to forbidden entries (the future) so they become zero weight after softmax.</li>
      <li><b>Softmax</b> each <i>row</i> to get weights that are positive and sum to 1 (row $i$ = how token $i$ spreads its attention).</li>
      <li><b>Mix values.</b> Multiplying by $V$ makes output $i$ equal to $\sum_j \text{weight}_{ij}\,\mathbf v_j$, a weighted average of value vectors.</li></ol>`},
    {kind:'example', h:'Worked example: three tokens, 2-D vectors', html:R`
      <p>Suppose the projections already produced these rows (one per token):</p>
      <table><tr><th>token</th><th>query $\mathbf q$</th><th>key $\mathbf k$</th><th>value $\mathbf v$</th></tr><tr><td>1</td><td>(1, 0)</td><td>(2, 0)</td><td>(1, 0)</td></tr><tr><td>2</td><td>(0, 2)</td><td>(0, 1)</td><td>(0, 1)</td></tr><tr><td>3</td><td>(1, 1)</td><td>(1, 1)</td><td>(1, 1)</td></tr></table>
      <p><b>Token 1's row by hand.</b> Dot products with the three keys: $(1,0)\cdot(2,0)=2$; $(1,0)\cdot(0,1)=0$; $(1,0)\cdot(1,1)=1$. Scale by $\sqrt{d_k}=\sqrt2\approx1.414$: $[1.414,\ 0,\ 0.707]$. Exponentials: $[4.113,\ 1,\ 2.028]$, sum $7.141$. Weights: $[0.576,\ 0.140,\ 0.284]$. Output $=0.576\,(1,0)+0.140\,(0,1)+0.284\,(1,1)=(0.860,\ 0.424)$. Token 1 mostly copies the value of token 1 (best match), with some of token 3 and a little of token 2. The code does all three rows at once:</p>
      ~~~python
import numpy as np
np.set_printoptions(precision=3, suppress=True)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

Q = np.array([[1., 0.], [0., 2.], [1., 1.]])      # one row per token
K = np.array([[2., 0.], [0., 1.], [1., 1.]])
V = np.array([[1., 0.], [0., 1.], [1., 1.]])
S = Q @ K.T                                       # raw scores: S[i, j] = q_i . k_j
print(S)
A = softmax(S / np.sqrt(2))                       # scale by sqrt(d_k) = sqrt(2), softmax each row
print(A, A.sum(axis=1))
print(A @ V)                                      # each output = weighted mix of value rows
~~~
      ~~~out
[[2. 0. 1.]
 [0. 2. 2.]
 [2. 1. 2.]]
[[0.576 0.14  0.284]
 [0.108 0.446 0.446]
 [0.401 0.198 0.401]] [1. 1. 1.]
[[0.86  0.424]
 [0.554 0.892]
 [0.802 0.599]]
~~~
      <p>Row 2 has equal scores for tokens 2 and 3 (both 2), so it splits its attention equally (0.446 each). Each row sums to 1, as promised. Now drag the query and key points in the lab: moving a query towards a key raises that cell, and the output column shows the blended values.</p>`},
    {lab:'attn'},
    {h:'Why divide by √d? (and what goes wrong without it)', html:R`
      <p>If the entries of $\mathbf q$ and $\mathbf k$ are roughly independent with mean 0 and variance 1, the dot product $\sum_{i=1}^{d_k}q_ik_i$ is a sum of $d_k$ terms each with variance 1, so its variance is $d_k$ and its <b>standard deviation is $\sqrt{d_k}$</b>. With head size 64, typical scores are around $\pm8$, so after $\exp$ one key beats the others by factors like $e^{8}\approx3000$. Softmax then becomes nearly one-hot, and a saturated softmax has <b>vanishing gradient</b>: the model can hardly learn to shift attention. Dividing by $\sqrt{d_k}$ puts the scores back at standard deviation 1 whatever the head size.</p>
      ~~~python
rng = np.random.default_rng(0)
for d in [4, 64, 512]:
    q, k = rng.normal(size=(20000, d)), rng.normal(size=(20000, d))
    s = (q * k).sum(axis=1)                        # 20,000 random dot products
    print(f"d={d:4}  std of q.k = {s.std():5.2f}   after /sqrt(d): {(s / np.sqrt(d)).std():.2f}")

for d in [64, 512]:
    raw, scaled = [], []
    for _ in range(2000):
        q, keys = rng.normal(size=d), rng.normal(size=(10, d))   # one query, ten keys
        s = keys @ q
        raw.append(softmax(s).max()); scaled.append(softmax(s / np.sqrt(d)).max())
    print(f"d={d:3}  average largest attention weight over 10 keys: unscaled {np.mean(raw):.3f}, scaled {np.mean(scaled):.3f}")
~~~
      ~~~out
d=   4  std of q.k =  2.00   after /sqrt(d): 1.00
d=  64  std of q.k =  8.03   after /sqrt(d): 1.00
d= 512  std of q.k = 22.54   after /sqrt(d): 1.00
d= 64  average largest attention weight over 10 keys: unscaled 0.862, scaled 0.318
d=512  average largest attention weight over 10 keys: unscaled 0.953, scaled 0.319
~~~
      <p>Unscaled, the biggest weight is close to 1 (almost a hard choice of one key); scaled, it hovers near 0.3, a healthy spread over ten keys. The lab lets you see the same thing on histograms: raise the head size with scaling off, then switch it on.</p>`},
    {lab:'attnscale'},
    {h:'The causal mask', html:R`
      <p>A language model must predict token $t+1$ from tokens $1..t$ only. If token $t$ could attend to token $t+1$ during training, it could simply copy the answer. The <b>causal mask</b> forbids this: scores for future positions are set to $-\infty$ before the softmax, which makes their weights exactly 0. The score grid becomes lower-triangular. Redo the example with the mask:</p>
      ~~~python
mask = np.triu(np.ones((3, 3), bool), 1)          # True above the diagonal = the future
Sm = np.where(mask, -np.inf, S / np.sqrt(2))
Am = softmax(Sm)
print(Am)
print(Am @ V)
~~~
      ~~~out
[[1.    0.    0.   ]
 [0.196 0.804 0.   ]
 [0.401 0.198 0.401]]
[[1.    0.   ]
 [0.196 0.804]
 [0.802 0.599]]
~~~
      <p>Token 1 can only see itself, so its weight is 1 and its output equals its own value $(1,0)$. Token 2 splits between 1 and 2 only. The last row is unchanged because token 3 was already allowed to see everyone before it. Tick "causal mask" in the lab above to watch the upper triangle go dark.</p>
      <div class="callout"><b>In LLMs:</b> this triangular structure is what lets one training pass supervise every position at once (section 0), and it is why a token's keys and values never change once computed, which makes the KV cache below possible. Encoder models such as BERT omit the mask so tokens see both directions; they are good at understanding, but they cannot generate text token by token.</div>`},
    {h:'Multi-head attention: several questions at once', html:R`
      <p>One attention pattern per layer is too limiting: a token may need to look at the previous word <i>and</i> find the matching bracket <i>and</i> locate its subject. <b>Multi-head attention</b> runs $h$ attention operations in parallel, each with its own $W_Q,W_K,W_V$ and a smaller size $d_k=d/h$ (GPT-2 small: $768/12=64$). Their outputs are concatenated back to length $d$ and mixed by one more matrix $W_O$:</p>
      $$\text{MHA}(X)=\big[\text{head}_1;\dots;\text{head}_h\big]W_O,\qquad \text{head}_i=\text{Attention}(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)}).$$
      <p>The cost does not grow with $h$: the four big matrices $W_Q,W_K,W_V,W_O$ total $4d^2$ weights however you slice them. Implementation trick: do one big matrix multiply for all heads, then <i>reshape</i> the result so "head" becomes an extra axis.</p>
      ~~~python
T, d_model, H = 5, 768, 12
x = rng.normal(size=(T, d_model))
Wqkv = rng.normal(size=(d_model, 3 * d_model)) * 0.02
q, k, v = np.split(x @ Wqkv, 3, axis=-1)                         # each (5, 768)
heads = lambda a: a.reshape(T, H, d_model // H).transpose(1, 0, 2)   # (12, 5, 64)
q, k, v = heads(q), heads(k), heads(v)
S = q @ k.transpose(0, 2, 1) / np.sqrt(d_model // H)             # (12, 5, 5): one score grid per head
print(q.shape, S.shape)
out = (softmax(S) @ v).transpose(1, 0, 2).reshape(T, d_model)    # merge the heads back
print(out.shape)
~~~
      ~~~out
(12, 5, 64) (12, 5, 5)
(5, 768)
~~~
      <p><b>What heads learn.</b> Researchers who inspect trained models find specialised heads: some attend to the <i>previous token</i>, some to the matching earlier occurrence of the current word (the "induction heads" of section 8), some track syntax or quotes, and many put weight on the <b>first token</b> as a "do nothing" resting place (an <i>attention sink</i>, because weights must sum to 1 and sometimes no key is relevant). The lab's presets imitate three of these patterns.</p>`},
    {h:'The KV cache: remember, don\'t recompute', html:R`
      <p><b>The problem.</b> Generating text is a loop: run the model on the whole sequence, take the last row's prediction, append the token, repeat. Naively, step $t$ re-processes all $t$ tokens from scratch. Almost all of that work is repeated: because of the causal mask, the keys and values of old tokens depend only on tokens before them, and those never change.</p>
      <p><b>The idea.</b> In every layer, store each token's $\mathbf k$ and $\mathbf v$ the first time they are computed (the <b>KV cache</b>). At each new step compute only the <i>newest</i> token's query, key and value, append its key and value to the cache, and let the new query attend over <b>all cached keys</b>. Nothing else is recomputed. The first step over the whole prompt is called <b>prefill</b> (parallel, all prompt tokens at once); every later step is <b>decode</b> (one token).</p>
      <p>The code implements a single attention head both ways and proves they agree exactly:</p>
      ~~~python
def causal_attention(X, Wq, Wk, Wv):             # full recomputation
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(K.shape[1])
    S = np.where(np.triu(np.ones(S.shape, bool), 1), -np.inf, S)
    return softmax(S) @ V

class CachedAttention:
    def __init__(s, Wq, Wk, Wv):
        s.Wq, s.Wk, s.Wv = Wq, Wk, Wv
        s.K, s.V = np.empty((0, Wk.shape[1])), np.empty((0, Wv.shape[1]))
        s.computed = 0                            # how many tokens we ran the K/V projections on
    def step(s, x):                               # x: embedding of ONE new token, shape (d,)
        s.K = np.vstack([s.K, x @ s.Wk])          # compute K, V for the new token only ...
        s.V = np.vstack([s.V, x @ s.Wv])          # ... and append them to the cache
        s.computed += 1
        q = x @ s.Wq
        w = softmax(q @ s.K.T / np.sqrt(s.K.shape[1]))   # new query vs ALL cached keys
        return w @ s.V

rng = np.random.default_rng(3)
T, d = 12, 16
X = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
full = causal_attention(X, Wq, Wk, Wv)
cache = CachedAttention(Wq, Wk, Wv)
inc = np.array([cache.step(x) for x in X])
print("max difference, cached vs recomputed:", np.abs(full - inc).max())
print("K,V projections: cached", cache.computed, "vs recomputing every step", sum(range(1, T + 1)))
~~~
      ~~~out
max difference, cached vs recomputed: 4.440892098500626e-16
K,V projections: cached 12 vs recomputing every step 78
~~~
      <p><b>How big is the saving?</b> With a prompt of $P$ tokens and $n$ generated tokens, step $r$ sees $P+r$ tokens. Without a cache the K/V work is $\sum_{r=0}^{n-1}(P+r)=nP+\tfrac{n(n-1)}{2}$ token-passes, which grows like $n^2$. With a cache it is $P+(n-1)$, which grows like $n$.</p>
      ~~~python
P, n = 16, 200
no_cache = sum(P + r for r in range(n))
with_cache = P + (n - 1)
print(no_cache, with_cache, round(no_cache / with_cache, 1))
~~~
      ~~~out
23100 215 107.4
~~~
      <p>A 16-token prompt generating 200 tokens: <b>23,100 token-passes without the cache, 215 with it, a 107× reduction</b> (a full measured speed-up on a real model is in the project at the end). Step through it:</p>`},
    {lab:'kvcache'},
    {h:'The price of the cache: memory', html:R`
      <p>The cache is not free: it stores keys and values for <b>every layer, every kv-head and every token</b>. Bytes per token $=2\times L\times n_{kv}\times d_{head}\times\text{bytes per number}$ (the 2 is for keys <i>and</i> values; fp16 is 2 bytes).</p>
      ~~~python
def kv_bytes_per_token(layers, kv_heads, d_head, bytes_per=2):
    return 2 * layers * kv_heads * d_head * bytes_per          # 2 = keys and values

rows = [("Llama-2 7B (32 kv heads)", 32, 32), ("Llama-3 8B (8 kv heads)", 32, 8),
        ("Llama-2 70B (8 kv heads)", 80, 8), ("70B if it had 64 kv heads", 80, 64)]
for name, L, kvh in rows:
    b = kv_bytes_per_token(L, kvh, 128)
    print(f"{name:27}{b/1024:6.0f} KiB/token   4k tokens: {b*4096/2**30:5.2f} GiB   128k tokens: {b*131072/2**30:6.1f} GiB")
~~~
      ~~~out
Llama-2 7B (32 kv heads)      512 KiB/token   4k tokens:  2.00 GiB   128k tokens:   64.0 GiB
Llama-3 8B (8 kv heads)       128 KiB/token   4k tokens:  0.50 GiB   128k tokens:   16.0 GiB
Llama-2 70B (8 kv heads)      320 KiB/token   4k tokens:  1.25 GiB   128k tokens:   40.0 GiB
70B if it had 64 kv heads    2560 KiB/token   4k tokens: 10.00 GiB   128k tokens:  320.0 GiB
~~~
      <p>Why it matters: a 7B model at 4,096 tokens needs <b>2 GiB of cache per conversation</b>, on top of its 14 GB of weights; 100 simultaneous users need 200 GiB. Serving cost is dominated by this memory. The fix used by Llama 2 70B, Llama 3 and Mistral is <b>grouped-query attention (GQA)</b>: many query heads share a small number of key/value heads (64 query heads sharing 8 kv heads), cutting the cache 8× (the last two rows: 2,560 → 320 KiB per token) with little quality loss.</p>
      <p><b>Why decoding is slow.</b> At each decode step the GPU must read <i>all the weights</i> (14 GB for a 7B fp16 model) plus the whole cache to produce a single token. With, say, 1 TB/s of memory bandwidth (an illustrative figure) that is 14 ms per token, about 71 tokens per second at best, no matter how many arithmetic units sit idle. Decoding is limited by <b>memory bandwidth</b>, while prefill (many tokens per weight read) is limited by arithmetic. This asymmetry motivates batching many users together, GQA, quantisation and speculative decoding (section 6).</p>`},
    {h:'Going deeper: cost and what attention really is', html:R`
      <p><b>Cost.</b> The $T\times T$ score grid means attention work grows as $O(T^2\,d)$ for a full pass and memory for the scores as $O(T^2)$: doubling the text quadruples this part. Even with a KV cache, each decode step still reads all $t$ cached keys, so the <i>per-token</i> attention cost grows linearly with context. Section 7 quantifies this and shows how FlashAttention avoids materialising the grid.</p>
      <p><b>Soft dictionary lookup.</b> Attention is a differentiable dictionary: a hard lookup returns the value whose key matches the query exactly; attention returns a <i>blend</i> over all values, weighted by softmax of key-query similarity, so gradients can flow and the model can learn <i>what to match on</i>. With sharp scores it behaves like a hard lookup; with flat scores like an average over everything.</p>
      <p><b>Self vs cross.</b> In <i>self</i>-attention queries, keys and values all come from the same sequence (GPT). In <i>cross</i>-attention the queries come from one sequence and the keys/values from another (translation decoders reading an encoder, image models reading text).</p>`},
   ],
   terms:[
    ['Query / key / value','Three learned projections of a token: what it seeks, how it can be matched, and what it contributes.'],
    ['Attention weights','Softmax of scaled query–key scores; each row sums to 1.'],
    ['$\\sqrt{d_k}$ scaling','Division that keeps score variance at 1 so softmax does not saturate.'],
    ['Causal mask','$-\\infty$ on future positions, so each token sees only earlier tokens.'],
    ['Multi-head attention','Several smaller attentions in parallel, concatenated and mixed by $W_O$.'],
    ['KV cache','Stored keys and values of all earlier tokens, reused at every decode step.'],
    ['Prefill / decode','Processing the prompt in parallel / generating one token at a time.'],
    ['GQA / MQA','Sharing key/value heads across several query heads to shrink the cache.']],
   takeaways:[
    'Attention output = softmax(QKᵀ/√d_k + mask)·V: a relevance-weighted average of value vectors, recomputed for every token.',
    'Scores have standard deviation √d_k; without dividing by it softmax saturates and learning stalls.',
    'The causal mask makes each token see only the past, enabling training on every position at once and the KV cache at generation time.',
    'The KV cache turns quadratic recomputation into linear work (107× fewer token-passes in the example) at the price of memory that grows with layers × kv-heads × tokens.',
    'Decoding is memory-bandwidth-bound; GQA, quantisation and batching exist to relieve that.'],
   links:[['Jay Alammar — The Illustrated Transformer','https://jalammar.github.io/illustrated-transformer/'],['3Blue1Brown — Visualizing attention','https://www.3blue1brown.com/lessons/attention'],['Lilian Weng — Attention? Attention!','https://lilianweng.github.io/posts/2018-06-24-attention/'],['Anthropic — A mathematical framework for Transformer circuits','https://transformer-circuits.pub/2021/framework/index.html'],['Ainslie et al. — GQA: grouped-query attention','https://arxiv.org/abs/2305.13245']],
   check:[
    ['Two tokens have raw scores $[1,\\,3]$ and $d_k=4$. Compute the attention weights.', R`<p>Scale by $\sqrt4=2$: $[0.5,\,1.5]$. Exponentials: $e^{0.5}=1.649$, $e^{1.5}=4.482$; sum $6.130$. Weights: $[0.269,\,0.731]$. (Without the scale the weights would be $[0.119,\,0.881]$, noticeably sharper.)</p>`],
    ['In the causal example, token 2 has scaled scores $[0,\\,1.414]$ for tokens 1 and 2. What are its weights, and what is its output given values $(1,0)$ and $(0,1)$?', R`<p>$e^0=1$ and $e^{1.414}=4.113$, sum $5.113$: weights $[0.196,\,0.804]$. Output $=0.196\,(1,0)+0.804\,(0,1)=(0.196,\,0.804)$, matching the printed second row.</p>`],
    ['A head of size $d_k=64$ computes scores of typical size $\\pm8$ without scaling. Why is that a problem for learning?', R`<p>Scores differing by 8 become weight ratios of $e^{8}\approx3000$, so softmax is almost one-hot. A saturated softmax has tiny gradients with respect to its inputs, so the model can barely adjust which token it attends to. Dividing by $\sqrt{64}=8$ restores scores of size about 1. The measured average largest weight over 10 keys drops from about 0.86 to 0.32.</p>`],
    ['How many parameters do the four attention matrices have for $d=768$ with 12 heads (ignoring biases)? What if there were 24 heads?', R`<p>$4d^2=4\times768^2=2{,}359{,}296$ in both cases. The number of heads only changes how the same $d$ columns are partitioned ($d_k=64$ vs 32), not the matrix sizes.</p>`],
    ['A model has 32 layers, 8 kv-heads, head size 128, fp16. How large is the KV cache for one 32,768-token conversation? And for a 100-token prompt followed by 50 generated tokens, how many token-passes with and without a cache?', R`<p>Per token: $2\times32\times8\times128\times2=131{,}072$ bytes $=128$ KiB. For 32,768 tokens: $128\text{ KiB}\times32768=4$ GiB.</p><p>Without a cache: $\sum_{r=0}^{49}(100+r)=50\cdot100+\tfrac{49\cdot50}{2}=6225$. With a cache: $100+49=149$. Ratio $\approx41.8\times$.</p>`]]},

/*@S4*/
  /* ------------------------------------------------------------------ 4 */
  {id:'block', title:'The Transformer block, Mixture-of-Experts, and counting parameters',
   hook:'Residual stream, normalisation and the MLP: the parts that make a deep stack trainable. Then MoE routing, and an exact parameter count of GPT-2 small to prove you can read a model spec.',
   blocks:[
    {h:'One block, step by step', html:R`
      <p>Section 3 covered attention. A <b>Transformer block</b> wraps it with three more ingredients. The modern ("pre-norm") layout is:</p>
      <div class="flow"><div class="st"><b>x</b><small>residual stream in</small></div><i>→</i><div class="st"><b>LayerNorm</b><small>rescale</small></div><i>→</i><div class="st"><b>Attention</b><small>mix tokens</small></div><i>→ +x →</i><div class="st"><b>LayerNorm</b><small>rescale</small></div><i>→</i><div class="st"><b>MLP</b><small>per-token features</small></div><i>→ +x →</i><div class="st"><b>x′</b><small>stream out</small></div></div>
      $$\mathbf x\leftarrow\mathbf x+\text{Attention}\big(\text{LN}(\mathbf x)\big),\qquad \mathbf x\leftarrow\mathbf x+\text{MLP}\big(\text{LN}(\mathbf x)\big).$$
      <p>Each sub-layer reads a normalised copy of the stream and <b>adds</b> its result back. The shapes in and out are identical $(T,d)$, which is why blocks can be stacked as many times as you like.</p>`},
    {h:'Residual connections: add, don\'t replace', html:R`
      <p>The "$\mathbf x+\dots$" is a <b>residual connection</b> (or skip connection). Instead of each layer computing a brand-new representation, it computes a <i>correction</i> that is added to what is already there.</p>
      <div class="analogy"><b>Analogy</b>Editing a shared document with tracked changes rather than retyping it each time. Every editor (layer) makes small additions; nothing written earlier is lost unless a later edit deliberately cancels it. A 96-layer model is 96 rounds of small edits to the same page.</div>
      <p><b>Why it matters, in three points.</b> (1) <i>Gradients flow.</i> For $\mathbf y=\mathbf x+f(\mathbf x)$ the derivative is $1+f'$. The constant 1 is a direct highway from the loss back to early layers. Without it the gradient is a product of many factors, and if each is below 1 it vanishes exponentially. (2) <i>Easy start.</i> At initialisation the sub-layers add small values, so each block is close to the identity and the network starts as a gentle perturbation of "pass the input through"; training only needs to learn useful corrections. (3) <i>Shared workspace.</i> Different layers can read what earlier ones wrote, which is what makes circuits spanning many layers possible (section 8). The experiment shows how stark the gradient effect is on a 50-layer toy network ($\tanh$ units, weights scaled 0.5):</p>
      ~~~python
import numpy as np
def grad_norms(L, residual, gain, d=64, seed=0):
    r = np.random.default_rng(seed)
    Ws = [r.normal(0, gain / np.sqrt(d), (d, d)) for _ in range(L)]
    xs, zs = [r.normal(size=d)], []
    for W in Ws:                                       # forward pass, remember pre-activations
        z = W @ xs[-1]; zs.append(z)
        xs.append(xs[-1] + np.tanh(z) if residual else np.tanh(z))
    g = np.ones(d); norms = [np.linalg.norm(g)]        # gradient of the loss wrt the final output
    for l in range(L - 1, -1, -1):                     # backward pass
        gin = Ws[l].T @ (g * (1 - np.tanh(zs[l]) ** 2))
        g = g + gin if residual else gin               # residual adds the straight-through path
        norms.append(np.linalg.norm(g))
    return norms[::-1]                                 # norms[l] = |gradient| at the input of layer l

for residual in [False, True]:
    n = grad_norms(50, residual, gain=0.5)
    print("residual" if residual else "plain   ", "| gradient size at output: %.3g   layer 25: %.3g   layer 0: %.3g" % (n[50], n[25], n[0]))
~~~
      ~~~out
plain    | gradient size at output: 8   layer 25: 1.31e-07   layer 0: 2.64e-15
residual | gradient size at output: 8   layer 25: 17.8   layer 0: 62
~~~
      <p>In the plain stack the gradient reaching layer 0 is about $3\times10^{-16}$ of the output's: nothing to learn from. With residuals it is <i>not</i> vanishing (it even grows in this toy; real models tame that with normalisation and careful initialisation). This is the single reason models can be 100 layers deep.</p>`},
    {h:'Layer normalisation', html:R`
      <p>Values in a deep network can drift to very large or very small scales, making training erratic. <b>LayerNorm</b> fixes the scale of each token's vector independently: subtract its mean, divide by its standard deviation, then apply a learned per-feature scale $\gamma$ and shift $\beta$:</p>
      $$\text{LN}(\mathbf x)=\gamma\odot\frac{\mathbf x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta,\qquad \mu=\tfrac1d\sum_i x_i,\quad \sigma^2=\tfrac1d\sum_i(x_i-\mu)^2.$$
      <p><b>Worked example.</b> $\mathbf x=[2,4,6,8]$: $\mu=5$, $\sigma^2=\frac{9+1+1+9}{4}=5$, so the normalised vector is $[-3,-1,1,3]/\sqrt5=[-1.342,-0.447,0.447,1.342]$ (mean 0, variance 1). Modern models (Llama and others) use <b>RMSNorm</b>, which skips the mean subtraction and divides by the root-mean-square: cheaper and just as good in practice.</p>
      ~~~python
np.set_printoptions(precision=3, suppress=True)
x = np.array([2., 4., 6., 8.])
mu, var = x.mean(), x.var()
print(mu, var)
print((x - mu) / np.sqrt(var + 1e-5))            # LayerNorm (gamma = 1, beta = 0)
print(x / np.sqrt((x ** 2).mean()))               # RMSNorm: no mean subtraction
~~~
      ~~~out
5.0 5.0
[-1.342 -0.447  0.447  1.342]
[0.365 0.73  1.095 1.461]
~~~
      <div class="callout"><b>In LLMs:</b> where the norm sits matters. The original Transformer normalised <i>after</i> adding ("post-norm"), which makes very deep stacks hard to train without careful warm-up. GPT-2 and nearly all later models normalise <i>before</i> each sub-layer and leave the residual path untouched ("pre-norm"), as drawn above; training is much more stable.</div>`},
    {h:'The MLP: where most parameters and "knowledge" live', html:R`
      <p>The <b>MLP</b> (multi-layer perceptron, topic 3) is applied to each token's vector separately: expand to a wider layer, apply a non-linearity, project back.</p>
      $$\text{MLP}(\mathbf x)=W_2\,\text{GELU}(W_1\mathbf x+\mathbf b_1)+\mathbf b_2,\qquad W_1:d\to4d,\quad W_2:4d\to d.$$
      <p>The non-linearity (GELU, a smooth version of ReLU: roughly $x$ when positive, about 0 when negative) is essential: without it, two stacked linear maps collapse into a single one and depth would add nothing. Llama-style models replace it with <b>SwiGLU</b>, $W_2\big(\text{SiLU}(W_g\mathbf x)\odot W_u\mathbf x\big)$: one linear map "gates" another. It has three matrices, so the hidden width is shrunk to about $\tfrac83d$ to keep the parameter count similar (Llama-2 7B: 11,008 ≈ 2.69 × 4096).</p>
      <p><b>Significance.</b> The MLP holds about two thirds of a block's parameters. A useful picture (supported by interpretability studies of GPT-style models) is that it works like a <b>key–value memory</b>: each row of $W_1$ is a pattern detector that fires when the input looks like "the capital of France", and the matching column of $W_2$ writes the associated information (Paris-like features) into the stream. Attention moves information <i>between</i> positions; the MLP is where a lot of stored knowledge and per-token computation happens.</p>`},
    {h:'The whole block in NumPy', html:R`
      <p>Everything so far, in about fifteen lines (multi-head causal attention from section 3, pre-norm, residual adds, GELU MLP). At the small random initialisation the block changes the stream only slightly, which illustrates the "starts near identity" point:</p>
      ~~~python
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(x, g, b, eps=1e-5):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def block(x, p, H):
    T, d = x.shape
    h = layer_norm(x, p["g1"], p["b1"])                          # 1. normalise
    q, k, v = np.split(h @ p["Wqkv"], 3, axis=-1)                # 2. multi-head causal attention
    sp = lambda a: a.reshape(T, H, d // H).transpose(1, 0, 2)
    q, k, v = sp(q), sp(k), sp(v)
    S = q @ k.transpose(0, 2, 1) / np.sqrt(d // H)
    S = np.where(np.triu(np.ones((T, T), bool), 1), -1e9, S)
    a = (softmax(S) @ v).transpose(1, 0, 2).reshape(T, d) @ p["Wo"]
    x = x + a                                                    # 3. add to the residual stream
    h = layer_norm(x, p["g2"], p["b2"])                          # 4. normalise again
    return x + gelu(h @ p["W1"]) @ p["W2"]                       # 5. MLP (d -> 4d -> d), add back

rng = np.random.default_rng(0)
d, H, T = 64, 4, 10
w = lambda *s: rng.normal(0, 0.02, s)
p = dict(g1=np.ones(d), b1=np.zeros(d), Wqkv=w(d, 3 * d), Wo=w(d, d),
         g2=np.ones(d), b2=np.zeros(d), W1=w(d, 4 * d), W2=w(4 * d, d))
x = rng.normal(size=(T, d))
y = block(x, p, H)
print(x.shape, "->", y.shape)
print("relative change of the stream: %.3f" % (np.linalg.norm(y - x) / np.linalg.norm(x)))
~~~
      ~~~out
(10, 64) -> (10, 64)
relative change of the stream: 0.031
~~~`},
    {h:'Mixture-of-Experts: more knowledge, same compute', html:R`
      <p>Parameters and compute are normally the same thing in a dense model: every token goes through every weight. A <b>Mixture-of-Experts (MoE)</b> layer breaks that link. It replaces the single MLP by $E$ separate MLPs called <b>experts</b>, plus a tiny <b>router</b> (one linear layer $d\to E$) that scores the experts for each token. Only the top-$k$ experts run for that token and their outputs are blended with the re-normalised scores:</p>
      $$\text{MoE}(\mathbf x)=\sum_{i\in\text{top-}k}g_i\,\text{Expert}_i(\mathbf x),\qquad g=\operatorname{softmax}\big(\text{router scores of the top-}k\big).$$
      <div class="analogy"><b>Analogy</b>A hospital with eight specialists. A triage nurse (the router) sends each patient (token) to the two most relevant doctors, not all eight. The hospital holds a huge amount of expertise (total parameters) but each patient only uses a slice of it (active parameters).</div>
      <p><b>Worked example.</b> Router scores for one token over 8 experts: $[0.3,2.4,0.2,0.1,0.9,-0.4,0.2,0.0]$. Top-2 are experts 2 (2.4) and 5 (0.9). Softmax over just those two: $e^{2.4}=11.02$, $e^{0.9}=2.46$, so $g=[0.818,0.182]$. The token's MLP output is $0.818\cdot\text{Expert}_2(\mathbf x)+0.182\cdot\text{Expert}_5(\mathbf x)$.</p>
      ~~~python
logits = np.array([0.3, 2.4, 0.2, 0.1, 0.9, -0.4, 0.2, 0.0])    # router scores, 8 experts
top2 = np.argsort(-logits)[:2]
print(top2 + 1, softmax(logits[top2]).round(3))                 # experts 2 and 5, and their gates

# Mixtral-8x7B-like: total vs active parameters
d, L, ff, E, k, V, kv = 4096, 32, 14336, 8, 2, 32000, 1024
attn = 2 * d * d + 2 * d * kv                  # q, o full size; k, v shared (8 kv heads x 128)
expert = 3 * d * ff                            # one SwiGLU MLP
rest = 2 * V * d + L * (attn + d * E + 2 * d) + d   # embeddings, attention, routers, norms
print(f"total {(rest + L * E * expert) / 1e9:.1f}B parameters, active per token {(rest + L * k * expert) / 1e9:.1f}B")
~~~
      ~~~out
[2 5] [0.818 0.182]
total 46.7B parameters, active per token 12.9B
~~~
      <p>The result matches Mixtral's published figures (about 47B total, 13B active): it holds as much knowledge as a 47B model but costs, per token, about as much arithmetic as a 13B one. DeepSeek-V3 pushes the same idea to 671B total with 37B active. The catch: <b>all experts must sit in memory</b> even though few run, so MoE saves compute, not memory, and routing across many GPUs adds communication.</p>
      <p><b>Load balancing.</b> Left to itself the router collapses onto a few favourite experts while others never train. Training therefore adds a balancing pressure, either an auxiliary loss that penalises uneven usage or (as in DeepSeek-V3) a per-expert bias that is nudged against overloaded experts. The lab lets you see the mechanism:</p>`},
    {lab:'moe'},
    {h:'Putting it together: counting every parameter', html:R`
      <p>A complete GPT is: token embedding $\to$ (add positions, if learned) $\to$ $L$ blocks $\to$ final norm $\to$ output head. Counting weights shows where the size comes from. For <b>GPT-2 small</b> ($V=50{,}257$, context 1024, $d=768$, $L=12$, 12 heads), per block: attention $=768\times2304+2304$ (fused Q,K,V weights and biases) $+\,768\times768+768$ (output); MLP $=768\times3072+3072+3072\times768+768$; two LayerNorms $=4\times768$.</p>
      ~~~python
V, ctx, d, L = 50257, 1024, 768, 12
emb, pos = V * d, ctx * d
attn = d * 3 * d + 3 * d + d * d + d              # fused Wqkv + bias, Wo + bias
mlp = d * 4 * d + 4 * d + 4 * d * d + d
norms = 2 * (2 * d)                               # two LayerNorms, each with scale and shift
block = attn + mlp + norms
total = emb + pos + L * block + 2 * d             # + final LayerNorm; output head is tied to emb
print(f"embeddings {emb:,}   positions {pos:,}")
print(f"per block: attention {attn:,}   MLP {mlp:,}   norms {norms:,}   = {block:,}")
print(f"all {L} blocks {L * block:,}   TOTAL {total:,}")
print("12*L*d^2 rule of thumb:", f"{12 * L * d * d:,}")
~~~
      ~~~out
embeddings 38,597,376   positions 786,432
per block: attention 2,362,368   MLP 4,722,432   norms 3,072   = 7,087,872
all 12 blocks 85,054,464   TOTAL 124,439,808
12*L*d^2 rule of thumb: 84,934,656
~~~
      <p><b>124,439,808</b>: GPT-2 small's "124M". The rule of thumb $12Ld^2$ gets the block stack within 0.2%. Check a modern design too (Llama-2 7B: no biases, SwiGLU, separate input and output tables, RMSNorm):</p>
      ~~~python
V, d, L, ff = 32000, 4096, 32, 11008
attn = 4 * d * d                      # q, k, v, o projections (32 kv heads, no biases)
mlp = 3 * d * ff                      # gate, up and down projections (SwiGLU)
total = 2 * V * d + L * (attn + mlp + 2 * d) + d      # two embedding tables, 2 RMSNorms/layer, final norm
print(f"{total:,}")
~~~
      ~~~out
6,738,415,616
~~~
      <p>Exactly Llama-2 7B's published 6.74B. Use the calculator to see how the split shifts with depth, width, vocabulary and the Llama-style options. Notice that in small models the embedding table is a big slice, while in large ones the MLP and attention dominate.</p>`},
    {lab:'params'},
    {h:'Going deeper: from parameters to hardware', html:R`
      <p>Parameter counts translate directly into the numbers that decide whether a model fits and how fast it runs:</p>
      <ul><li><b>Memory for weights</b> $=N\times$ bytes per weight: 7B at fp16 is 14 GB; 4-bit quantisation brings it to 3.5 GB (section 8).</li>
      <li><b>FLOPs per generated token</b> $\approx2N$ (each weight takes part in one multiply and one add); for training $\approx6N$ per token (forward $2N$, backward $4N$), the "6ND" rule behind scaling laws in section 5.</li>
      <li><b>MoE</b> breaks the equality: memory follows total parameters, compute follows <i>active</i> parameters.</li></ul>
      <p>Attention's extra cost (the $T^2$ term) is not in $N$ at all, because it has no weights: it depends on context length. That is why long context needs its own treatment (section 7).</p>`},
   ],
   terms:[
    ['Residual connection','Adding a sub-layer\'s output to its input: $\\mathbf x+f(\\mathbf x)$.'],
    ['Residual stream','The sequence of per-token vectors passed up the stack, edited additively by each layer.'],
    ['LayerNorm / RMSNorm','Per-token rescaling to a stable size (RMSNorm skips mean subtraction).'],
    ['Pre-norm','Normalising before each sub-layer, leaving the residual path clean.'],
    ['MLP / FFN','Two-layer per-token network, expand to $4d$ then project back.'],
    ['SwiGLU','Gated MLP variant used by Llama-style models.'],
    ['Mixture-of-Experts','Many MLP "experts" with a router that runs only the top-$k$ per token.'],
    ['Active parameters','Weights actually used per token (smaller than total for MoE).']],
   takeaways:[
    'A block is x ← x + Attention(LN(x)), then x ← x + MLP(LN(x)); shapes in and out match, so blocks stack.',
    'Residual connections give gradients a straight-through path; without them a 50-layer toy net has gradients shrunk by about $10^{-16}$.',
    'The MLP holds roughly two thirds of the parameters and much of the stored knowledge; attention moves information between tokens.',
    'MoE decouples total parameters (memory) from active parameters (compute) using a router and top-$k$ experts.',
    'GPT-2 small = 124,439,808 parameters; the $12Ld^2$ rule gets the block stack to within a fraction of a percent.'],
   links:[['Xiong et al. — On Layer Normalization in the Transformer Architecture (pre-norm)','https://arxiv.org/abs/2002.04745'],['Shazeer — GLU Variants Improve Transformer (SwiGLU)','https://arxiv.org/abs/2002.05202'],['Jiang et al. — Mixtral of Experts','https://arxiv.org/abs/2401.04088'],['EleutherAI — Transformer Math 101','https://blog.eleuther.ai/transformer-math/'],['Geva et al. — Transformer feed-forward layers are key-value memories','https://arxiv.org/abs/2012.14913']],
   check:[
    ['Apply LayerNorm (ignore $\\varepsilon,\\gamma,\\beta$) to $[1,3]$.', R`<p>$\mu=2$, $\sigma^2=\frac{(1-2)^2+(3-2)^2}{2}=1$. Normalised: $[(1-2)/1,\,(3-2)/1]=[-1,\,1]$: mean 0, variance 1.</p>`],
    ['Suppose each layer of a plain 20-layer stack multiplies the gradient by 0.5 on the way back. What reaches layer 0? How does a residual connection change the picture?', R`<p>Plain: $0.5^{20}\approx9.5\times10^{-7}$, essentially nothing. With $\mathbf y=\mathbf x+f(\mathbf x)$ each layer multiplies the gradient by $1+f'$ instead of $f'$; the "1" is a direct path, so the signal reaching early layers is never forced to shrink geometrically (in the experiment above the gradient at layer 0 was $\sim62$ rather than $\sim10^{-15}$).</p>`],
    ['How many weights (ignoring biases) are in the MLP of a block with $d=1024$ and the classic $4\\times$ expansion?', R`<p>$W_1$ is $1024\times4096$ and $W_2$ is $4096\times1024$: $2\times4\times1024^2=8{,}388{,}608$ (with biases, $+4096+1024=5120$). Compare attention's $4d^2=4{,}194{,}304$: the MLP is exactly twice as large.</p>`],
    ['A MoE model has 1B shared parameters (embeddings, attention) and 16 experts of 100M each; the router uses top-2. Total and active parameters?', R`<p>Total $=1\text{B}+16\times0.1\text{B}=2.6$B. Active per token $=1\text{B}+2\times0.1\text{B}=1.2$B. It needs memory for 2.6B parameters but only does the arithmetic of a 1.2B model per token.</p>`],
    ['Estimate GPT-2 XL ($L=48$, $d=1600$, $V=50{,}257$, context 1024) with $12Ld^2$ plus embeddings, and compare with its true 1,557,611,200.', R`<p>$12\times48\times1600^2=1{,}474{,}560{,}000$. Embeddings: $50{,}257\times1600=80{,}411{,}200$; positions $1024\times1600=1{,}638{,}400$. Sum $=1{,}556{,}609{,}600$. True value $1{,}557{,}611{,}200$: the estimate is within 0.07%; the gap (about 1M) is biases and norm parameters.</p>`]]},

/*@S5*/
  /* ------------------------------------------------------------------ 5 */
  {id:'pretrain', title:'Pretraining: data, objective and scaling laws',
   hook:'Where a base model\'s abilities come from: a single objective (predict the next token) applied to trillions of tokens, and the empirical laws that tell you how to spend a compute budget.',
   blocks:[
    {h:'The objective: predict the next token, everywhere', html:R`
      <p><b>Pretraining</b> is the first and by far the most expensive stage of building an LLM. The model reads huge quantities of raw text and, at every position, is scored on how much probability it gave to the token that actually came next (cross-entropy, topic 1). No human labels are needed because the text itself provides the answers; this is called <b>self-supervised</b> learning. The result is a <b>base model</b>: excellent at continuing any text, but not yet an assistant (that comes from post-training: instruction tuning and preference learning, a later topic).</p>
      <p>The loss is reported in <b>nats</b> (using natural log). Its exponential is the <b>perplexity</b>, which has an intuitive reading: "the model is as uncertain as if it were choosing uniformly among that many tokens". A random model over a 50,257-token vocabulary has loss $\ln50257\approx10.82$ (perplexity 50,257); good modern models reach about 2 on web text (the exact value depends on the data and tokenizer), i.e. effectively choosing among about 7 plausible tokens at each step.</p>
      ~~~python
import numpy as np
print("random guessing over 50,257 tokens: loss = ln(50257) = %.2f" % np.log(50257))
for loss in [3.0, 2.0, 1.0]:
    print("loss %.1f nats -> perplexity %.1f" % (loss, np.exp(loss)))
~~~
      ~~~out
random guessing over 50,257 tokens: loss = ln(50257) = 10.82
loss 3.0 nats -> perplexity 20.1
loss 2.0 nats -> perplexity 7.4
loss 1.0 nats -> perplexity 2.7
~~~
      <div class="callout"><b>In LLMs:</b> a falling pretraining loss is a very smooth curve even though the abilities it buys (arithmetic, code, translation) seem to arrive suddenly. The model is trained to be <i>probable</i>, not <i>true</i>, which is why it can fluently state falsehoods (section 8).</div>`},
    {h:'The data: what goes in, and how it is cleaned', html:R`
      <p>Pretraining data is mostly web text (Common Crawl and similar), plus books, scientific papers, code repositories, Wikipedia and curated sources. Raw crawl is noisy, so a pipeline runs before training:</p>
      <ol><li><b>Extract</b> readable text from HTML; drop boilerplate such as menus and ads.</li>
      <li><b>Filter</b> by language, length and quality (heuristics and small classifier models that score "does this look like good text?"); remove personal data and unsafe content.</li>
      <li><b>Deduplicate</b>: remove exact and near-duplicate documents (otherwise the model memorises repeated text and wastes compute).</li>
      <li><b>Decontaminate</b>: remove copies of benchmark questions, so test scores are honest.</li>
      <li><b>Mix</b>: choose proportions of each source. Llama 3's final mix was roughly 50% general knowledge, 25% mathematical and reasoning, 17% code and 8% multilingual tokens, per its technical report.</li>
      <li><b>Tokenise and pack</b>: concatenate documents separated by an end-of-text token and cut into fixed-length sequences (for example 4,096 tokens) that fill the training batches.</li></ol>
      <p><b>Scale.</b> Token budgets have grown by two orders of magnitude: GPT-3 (2020) trained on 300 billion tokens; Llama 2 on 2 trillion; the Llama 3 family on about 15 trillion; DeepSeek-V3 on 14.8 trillion. Quality filtering often matters more than raw quantity, and the supply of high-quality public text is finite, which pushes teams towards synthetic data and repeated passes.</p>`},
    {h:'Training mechanics and the 6ND rule', html:R`
      <p>The loop is topic 1's: forward pass, loss, backpropagation, AdamW step, with practical additions. Batches are huge (millions of tokens), the learning rate warms up then decays (cosine), gradients are clipped, and arithmetic uses 16-bit formats (bf16) with 32-bit accumulation. No single GPU can hold or compute a large model, so the work is split in combination: <b>data parallelism</b> (copies of the model, different batch slices), <b>tensor parallelism</b> (each matrix split across GPUs), <b>pipeline parallelism</b> (different layers on different GPUs) and <b>sharding</b> of optimiser state (ZeRO/FSDP).</p>
      <p><b>Why training needs so much more memory than inference.</b> With mixed-precision AdamW each parameter costs about 2 bytes (weights) + 2 (gradient) + 12 (fp32 weight copy, momentum and variance) $=16$ bytes, so a 7B model needs about $7\text{B}\times16=112$ GB for training state alone, against 14 GB of fp16 weights for inference.</p>
      <p><b>Compute.</b> Each weight takes part in one multiply and one add per token in the forward pass (2 FLOPs) and about twice that in the backward pass (4 FLOPs), so training costs about $6$ FLOPs per parameter per token:</p>
      $$C\approx6\,N\,D\quad\text{FLOPs}\qquad(N=\text{parameters},\ D=\text{training tokens}).$$
      ~~~python
def flops(N, D): return 6 * N * D
for name, N, D in [("GPT-3", 175e9, 300e9), ("Chinchilla", 70e9, 1.4e12), ("Llama-3 8B", 8e9, 15e12)]:
    print(f"{name:11} N={N:.3g}  D={D:.3g}  6ND = {flops(N, D):.3g} FLOPs   tokens per parameter = {D / N:.0f}")
C = flops(175e9, 300e9)
rate = 4e14                      # illustrative sustained FLOP/s of ONE accelerator
secs = C / rate
print(f"GPT-3 at {rate:.0e} FLOP/s: {secs / 3.156e7:.1f} accelerator-years = {secs / 86400 / 1000:.1f} days on 1000 accelerators")
~~~
      ~~~out
GPT-3       N=1.75e+11  D=3e+11  6ND = 3.15e+23 FLOPs   tokens per parameter = 2
Chinchilla  N=7e+10  D=1.4e+12  6ND = 5.88e+23 FLOPs   tokens per parameter = 20
Llama-3 8B  N=8e+09  D=1.5e+13  6ND = 7.2e+23 FLOPs   tokens per parameter = 1875
GPT-3 at 4e+14 FLOP/s: 25.0 accelerator-years = 9.1 days on 1000 accelerators
~~~
      <p>The rate used is an illustrative round number, not a measurement of any specific chip; the point is scale: a GPT-3-class run is decades of single-accelerator time, so it needs a cluster for weeks.</p>`},
    {h:'Scaling laws: how loss falls with size, data and compute', html:R`
      <p>Researchers discovered that, for Transformers, the final loss follows <b>smooth power laws</b> in model size, data and compute (Kaplan et al., 2020). The cleanest form, from DeepMind's "Chinchilla" study (Hoffmann et al., 2022), models the loss as three additive pieces:</p>
      $$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}.$$
      <ul><li>$E$ is the <b>irreducible loss</b>: even a perfect model cannot predict genuinely random text (the true entropy of language).</li>
      <li>$A/N^\alpha$ is the <b>capacity penalty</b>: a small model cannot represent everything it reads. It shrinks as $N$ grows, with diminishing returns (each 10× in $N$ multiplies this term by $10^{-\alpha}\approx0.45$).</li>
      <li>$B/D^\beta$ is the <b>data penalty</b>: not enough examples to learn from. It shrinks as $D$ grows.</li></ul>
      <p>The practical question: given a fixed compute budget $C=6ND$, how big a model and how much data? A bigger model sees fewer tokens in the same budget, so the two penalties pull in opposite directions and there is a best split. Chinchilla found that parameters and tokens should grow <b>together</b>, roughly <b>20 tokens per parameter</b> (their 70B model was trained on 1.4T tokens), and that the earlier giants (GPT-3: 175B on 300B tokens, about 2 tokens per parameter) were under-trained. The lab uses the constants from a 2024 replication of the Chinchilla fit ($E=1.8172$, $A=482.01$, $B=2085.43$, $\alpha=0.3478$, $\beta=0.3658$). Slide the budget, choose a model size, and look for the green valley bottom:</p>`},
    {lab:'scaling'},
    {kind:'example', h:'Worked example: using the fitted law', html:R`
      <p>Predicted losses for well-known models, then the best split of several budgets (a grid search over model size with $D=C/6N$):</p>
      ~~~python
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658      # 2024 refit of the Chinchilla data
L = lambda N, D: E + A / N**a + B / D**b
models = [("GPT-3", 175e9, 300e9), ("Gopher", 280e9, 300e9), ("Chinchilla", 70e9, 1.4e12),
          ("Llama-2 7B", 7e9, 2e12), ("Llama-3 8B", 8e9, 15e12)]
for name, N, D in models:
    print(f"{name:11} predicted loss {L(N, D):.3f}")

def optimum(C):
    Ns = np.logspace(7, 13, 40001)
    l = L(Ns, C / (6 * Ns)); i = l.argmin()
    return Ns[i], C / (6 * Ns[i]), l[i]
for C in [1e19, 1e21, 5.88e23, 1e25]:
    N, D, l = optimum(C)
    print(f"C={C:.3g}: best N = {N:.3g}, D = {D:.3g} ({D / N:.0f} tokens/param), loss {l:.3f}")
~~~
      ~~~out
GPT-3       predicted loss 2.009
Gopher      predicted loss 2.000
Chinchilla  predicted loss 1.974
Llama-2 7B  predicted loss 2.065
Llama-3 8B  predicted loss 2.022
C=1e+19: best N = 2.62e+08, D = 6.36e+09 (24 tokens/param), loss 2.927
C=1e+21: best N = 2.78e+09, D = 6e+10 (22 tokens/param), loss 2.306
C=5.88e+23: best N = 7.3e+10, D = 1.34e+12 (18 tokens/param), loss 1.974
C=1e+25: best N = 3.12e+11, D = 5.34e+12 (17 tokens/param), loss 1.912
~~~
      <p><b>Reading it.</b> Chinchilla (70B, 1.4T) is predicted to beat the four-times-larger Gopher (280B, 300B) by 0.026 nats at a similar budget. For the budget $5.88\times10^{23}$ FLOPs the search recommends about 73B parameters and 1.3T tokens, essentially Chinchilla's own choice, about 18 tokens per parameter. A $10^{25}$-FLOP budget calls for a 312B-parameter model on 5.3T tokens.</p>
      <p><b>Why modern small models are "over-trained".</b> Llama 3 8B saw about 15T tokens, roughly 1,875 per parameter, far beyond the compute-optimal 20 or so. Not a mistake: compute-optimal minimises <i>training</i> cost for a target loss, but a model is trained once and then <b>served billions of times</b>. A smaller model trained for longer reaches a good loss and then costs less on every inference. Once inference is counted, the best choice moves towards smaller, longer-trained models.</p>`},
    {h:'Going deeper: caveats and what comes next', html:R`
      <ul><li><b>The constants are estimates.</b> The numbers printed in the original paper ($A=406.4$, $B=410.7$, $\alpha=0.34$, $\beta=0.28$) imply an optimum of about 70 tokens per parameter, which contradicts the 20 that the authors actually used to train Chinchilla; a 2024 replication re-fit the same data, recovered a ratio near 20–26, and used the constants above. Takeaway: trust the <i>shape</i> (power laws, balance data and parameters), not the third decimal.</li>
      <li><b>Loss is smooth; abilities are not always.</b> Loss falls predictably with scale, but a specific benchmark can look flat and then jump when measured with an all-or-nothing metric. Apparent "emergence" is partly an artefact of how success is scored.</li>
      <li><b>Data is the next limit.</b> Chinchilla-style scaling needs more <i>high-quality</i> tokens as models grow. Teams respond with better filtering, code and maths data, synthetic data, and repeating data a few times.</li>
      <li><b>Spending compute elsewhere.</b> After pretraining, post-training (instruction tuning and reinforcement learning from feedback) turns the base model into an assistant, and <i>inference-time</i> compute (letting a model "think" longer) is a second scaling axis, both covered in later topics.</li></ul>`},
   ],
   terms:[
    ['Pretraining','Self-supervised training on raw text to predict the next token.'],
    ['Base model','The pretrained model before instruction and preference tuning.'],
    ['Perplexity','$e^{\\text{loss}}$: the effective number of equally likely choices per token.'],
    ['Deduplication','Removing repeated documents so the model does not just memorise them.'],
    ['$6ND$','Rule of thumb for training FLOPs: $6\\times$ parameters $\\times$ tokens.'],
    ['Scaling law','Empirical power-law relationship between loss and parameters, data or compute.'],
    ['Compute-optimal','The split of a fixed budget between model size and data that minimises loss (≈20 tokens/parameter).'],
    ['Irreducible loss $E$','The part of the loss no model can remove because text is inherently unpredictable.']],
   takeaways:[
    'Pretraining = next-token cross-entropy on trillions of cleaned, deduplicated, mixed tokens; the result is a base model, not yet an assistant.',
    'Training costs about $6ND$ FLOPs and about 16 bytes of memory per parameter with mixed-precision AdamW.',
    'Loss follows $E+A/N^\\alpha+B/D^\\beta$: both model size and data matter, and the best split grows both together (≈20 tokens per parameter).',
    'Practical models are trained far past that ratio because inference cost, not training cost, dominates their lifetime.'],
   links:[['Hoffmann et al. — Training Compute-Optimal Large Language Models (Chinchilla)','https://arxiv.org/abs/2203.15556'],['Kaplan et al. — Scaling Laws for Neural Language Models','https://arxiv.org/abs/2001.08361'],['Besiroglu et al. — Chinchilla Scaling: a replication attempt','https://arxiv.org/abs/2404.10102'],['Hugging Face — FineWeb: decanting the web for the finest text data','https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1'],['Rajbhandari et al. — ZeRO: memory optimizations for training trillion-parameter models','https://arxiv.org/abs/1910.02054']],
   check:[
    ['A model\'s training loss is 2.3 nats. What is the perplexity and what does it mean?', R`<p>$e^{2.3}\approx9.97\approx10$. On average the model is as uncertain as if it were picking uniformly among about 10 equally likely next tokens.</p>`],
    ['Estimate the training compute of a 7B model trained on 2T tokens, and the wall-clock time on 1,000 accelerators each sustaining $4\\times10^{14}$ FLOP/s.', R`<p>$C=6ND=6\times7\times10^{9}\times2\times10^{12}=8.4\times10^{22}$ FLOPs. Cluster throughput $=1000\times4\times10^{14}=4\times10^{17}$ FLOP/s, so time $=8.4\times10^{22}/4\times10^{17}=2.1\times10^{5}$ s $\approx2.4$ days (in practice utilisation, failures and restarts stretch this).</p>`],
    ['Roughly how much memory does the training state of a 7B-parameter model need with mixed-precision AdamW, versus holding it for inference?', R`<p>About 16 bytes per parameter: $7\times10^{9}\times16=112$ GB, against $7\times10^{9}\times2=14$ GB of fp16 weights for inference: 8× more, which is why training spans many GPUs and needs sharding.</p>`],
    ['Using "20 tokens per parameter", how many tokens are compute-optimal for 70B and for 13B parameters?', R`<p>70B: $20\times70\text{B}=1.4$T (what Chinchilla used). 13B: $20\times13\text{B}=260$B tokens.</p>`],
    ['Llama 3 8B was trained on about 15T tokens. Why is that sensible although the compute-optimal figure is roughly 160B tokens?', R`<p>Compute-optimal minimises the cost of <i>training</i> for a given loss. But a released model is used for billions of inferences, and inference cost per token scales with model size. Spending extra, one-off training compute to make a <i>small</i> model as good as a larger one pays back over its serving lifetime. The loss still improves with more tokens, though with diminishing returns.</p>`]]},

/*@S6*/
  /* ------------------------------------------------------------------ 6 */
  {id:'decoding', title:'Decoding: from probabilities to text',
   hook:'The model hands you a probability for every token. How you pick from it (greedy, temperature, top-k, top-p) shapes the personality of the output, and speculative decoding makes the picking faster without changing it.',
   blocks:[
    {h:'Choosing one token', html:R`
      <p>After the final softmax, the model has a probability for every vocabulary token. <b>Decoding</b> is the policy that turns that distribution into a single chosen token, which is appended to the text and fed back in (section 3's loop). The two extremes both fail:</p>
      <ul><li><b>Greedy</b> (always take the most probable token) is deterministic but tends to be bland and can loop: "I think that I think that I think…". Likelihood is a good <i>training</i> objective but a poor <i>generation</i> objective.</li>
      <li><b>Pure sampling</b> (draw from the full distribution) is varied, but a vocabulary of 100k tokens has a long tail of individually unlikely, collectively substantial, mostly nonsensical options. Draw from it for hundreds of tokens and something odd surely gets picked.</li></ul>
      <p>Practical decoding sits in between: <b>reshape</b> the distribution with temperature, then <b>cut the tail</b> before sampling.</p>`},
    {h:'Temperature', html:R`
      <p>The logits $z_i$ (raw scores) become probabilities by softmax (topic 1). <b>Temperature</b> $T$ divides the logits first:</p>
      $$p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.$$
      <p>$T=1$ is the model's own belief. $T<1$ <b>sharpens</b> the distribution (the leader gets even more probable; as $T\to0$ it becomes greedy). $T>1$ <b>flattens</b> it (more randomness; as $T\to\infty$ it becomes uniform). Playing with the scores in the lab below shows the effect directly; the sampler lab after it adds the tail-cutting methods.</p>`},
    {lab:'soft'},
    {h:'Top-k, top-p (nucleus) and min-p', html:R`
      <p>After temperature, truncate the tail and re-normalise what remains:</p>
      <ul><li><b>Top-k</b>: keep only the $k$ most probable tokens (e.g. $k=40$). Simple, but $k$ is the wrong size whenever the model is very sure (keeping 40 is too many) or very unsure (keeping 40 is too few).</li>
      <li><b>Top-p / nucleus</b> (Holtzman et al., 2019): keep the <i>smallest set whose probabilities add up to at least $p$</i> (e.g. 0.9). The set size adapts: one token when the model is confident, many when it is not.</li>
      <li><b>Min-p</b>: keep every token whose probability is at least a fraction of the <i>top</i> token's probability (e.g. $\ge0.05\times p_{\max}$). It also adapts, and stays sensible at high temperatures.</li></ul>
      <p><b>Worked example.</b> Illustrative logits for the word after "The capital of France is": Paris 8.0, the 5.5, a 4.9, located 4.0, known 3.5, Lyon 3.0, France 2.0, not 1.5. At $T=1$ the probabilities are 0.857, 0.070, 0.039, 0.016, … Cumulative: 0.857, 0.927. For top-$p=0.9$ the smallest prefix reaching 0.9 is <i>two</i> tokens, so Paris and "the" remain and are re-normalised to 0.924 and 0.076. At $T=0.5$ Paris jumps to 0.991; at $T=2$ it falls to 0.524. The code:</p>
      ~~~python
import numpy as np
np.set_printoptions(precision=3, suppress=True)
def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

words  = [" Paris", " the", " a", " located", " known", " Lyon", " France", " not"]
logits = np.array([8.0, 5.5, 4.9, 4.0, 3.5, 3.0, 2.0, 1.5])     # illustrative scores

def probs(logits, T=1.0, top_k=None, top_p=None, min_p=None):
    p = softmax(logits / T)                           # temperature first
    keep = np.ones_like(p, bool)
    order = np.argsort(-p)                            # most likely first
    if top_k:
        keep[order[top_k:]] = False
    if top_p:
        cum = np.cumsum(p[order])
        cut = np.searchsorted(cum, top_p) + 1         # smallest prefix whose mass reaches top_p
        keep[order[cut:]] = False
    if min_p:
        keep &= p >= min_p * p.max()
    q = np.where(keep, p, 0.0)
    return q / q.sum()                                # renormalise the survivors

print("T=1       ", probs(logits))
print("T=0.5     ", probs(logits, T=0.5))
print("T=2       ", probs(logits, T=2.0))
print("top_k=3   ", probs(logits, top_k=3))
print("top_p=0.9 ", probs(logits, top_p=0.9))
print("min_p=0.04", probs(logits, min_p=0.04))

H = lambda p: -(p[p > 0] * np.log2(p[p > 0])).sum()
print("entropy (bits): T=1 %.2f   T=0.5 %.2f   T=2 %.2f" % (H(probs(logits)), H(probs(logits, T=.5)), H(probs(logits, T=2))))
rng = np.random.default_rng(0)
draws = rng.choice(len(words), size=10000, p=probs(logits, top_p=0.9))
print("10,000 draws with top_p=0.9:", np.bincount(draws, minlength=len(words)) / 10000)
~~~
      ~~~out
T=1        [0.857 0.07  0.039 0.016 0.01  0.006 0.002 0.001]
T=0.5      [0.991 0.007 0.002 0.    0.    0.    0.    0.   ]
T=2        [0.524 0.15  0.111 0.071 0.055 0.043 0.026 0.02 ]
top_k=3    [0.887 0.073 0.04  0.    0.    0.    0.    0.   ]
top_p=0.9  [0.924 0.076 0.    0.    0.    0.    0.    0.   ]
min_p=0.04 [0.887 0.073 0.04  0.    0.    0.    0.    0.   ]
entropy (bits): T=1 0.87   T=0.5 0.09   T=2 2.20
10,000 draws with top_p=0.9: [0.926 0.074 0.    0.    0.    0.    0.    0.   ]
~~~
      <p><b>Entropy</b> (topic 1) summarises how spread out the distribution is: 0.87 bits at $T=1$, 0.09 at $T=0.5$, 2.20 at $T=2$. The empirical frequencies after 10,000 draws match the truncated distribution.</p>`},
    {lab:'sampler'},
    {h:'Which settings for which job', html:R`
      <table><tr><th>task</th><th>typical setting</th><th>why</th></tr>
      <tr><td>data extraction, classification, JSON, code that must compile</td><td>$T\approx0$ (greedy) or $\le0.3$</td><td>one right answer; variety is a bug</td></tr>
      <tr><td>chat and Q&amp;A</td><td>$T\approx0.5$–$0.8$, top-p 0.9–0.95</td><td>fluent but faithful</td></tr>
      <tr><td>brainstorming, fiction, name ideas</td><td>$T\approx1$, top-p 0.95 or min-p</td><td>diversity matters</td></tr></table>
      <p>Adjust one knob at a time; temperature and top-p both control randomness, so changing both makes behaviour hard to reason about. <b>Other controls you will meet in APIs:</b> <i>max tokens</i> (stop after that many), <i>stop sequences</i> (stop when this string appears), <i>frequency and presence penalties</i> (subtract from the logits of tokens already used, to reduce repetition), <i>seed</i> (reproducible sampling), and <i>logprobs</i> (return the probabilities of the chosen and runner-up tokens, handy for measuring confidence).</p>
      <div class="callout"><b>In LLMs:</b> "temperature 0" is <i>almost</i> deterministic. In practice results can still vary slightly between runs because floating-point sums depend on how requests are batched on the GPU, and near-ties in the logits can flip. Do not build logic that assumes bit-identical outputs.</div>
      <p><b>Constrained decoding</b> uses the same cutting idea with rules: to force valid JSON, at every step set the logits of tokens that would break the grammar to $-\infty$ before the softmax (exactly like the causal mask in section 3). The output is guaranteed to parse. <b>Beam search</b> instead keeps the $B$ best partial sequences by total log-probability; it suits translation and summarisation with one right answer, but gives bland, repetitive prose, so chat systems sample.</p>`},
    {h:'Speculative decoding: faster without changing the answer', html:R`
      <p>Section 3 showed that decoding is limited by <i>memory bandwidth</i>: each token needs one full pass that reads all the weights, however little arithmetic it does. <b>Speculative decoding</b> exploits a mismatch: checking $k$ tokens in one pass costs about the same as generating one, because the pass is memory-bound, and the model can process $k$ positions in parallel exactly like prefill.</p>
      <ol><li>A small, fast <b>draft model</b> guesses the next $k$ tokens (cheap, sequential).</li>
      <li>The big <b>target model</b> scores all $k$ guesses in <i>one</i> forward pass, giving its own probability $p(x)$ at every position; the draft's probability was $q(x)$.</li>
      <li>Walk left to right. Accept draft token $x$ with probability $\min\!\big(1,\,p(x)/q(x)\big)$. At the first rejection, discard the rest and sample a replacement from the "leftover" distribution $\propto\max(0,\,p-q)$. If all $k$ are accepted, the target pass has also produced one extra token for free.</li></ol>
      <p><b>Why the output distribution is exactly the target's.</b> For any token $x$, the probability of emitting it is: proposed and accepted, $q(x)\min(1,p/q)=\min(p,q)(x)$, plus rejected overall (probability $1-\alpha$, where $\alpha=\sum_x\min(p,q)(x)$ is the acceptance rate) and then resampled to $x$, which has probability $\max(0,p-q)(x)/(1-\alpha)$. Total $=\min(p,q)+\max(0,p-q)=p(x)$. So it is a speed trick, not an approximation (Leviathan et al. report 2–3× faster with identical outputs). The more the draft agrees with the target, the more it pays: expected tokens per target pass is</p>
      $$\mathbb E[\text{tokens}]=\frac{1-\alpha^{k+1}}{1-\alpha},\qquad\text{speed-up}\approx\frac{\mathbb E[\text{tokens}]}{1+k\,c}\ \ (c=\text{draft cost}/\text{target cost per token}).$$
      <p>The simulation below uses two toy 5-word distributions that overlap substantially. It checks both claims: the first output token follows the <i>target</i> distribution, and the tokens per pass match the formula.</p>
      ~~~python
rng = np.random.default_rng(1)
target = np.array([.5, .2, .15, .1, .05])      # what the big model would say
draft  = np.array([.4, .3, .1, .15, .05])      # what the small, cheap model says
alpha = np.minimum(target, draft).sum()        # probability that a drafted token is accepted
print("acceptance rate alpha =", round(alpha, 2))

def spec_round(k):
    out = []
    for _ in range(k):
        x = rng.choice(5, p=draft)                          # draft model proposes a token
        if rng.random() < min(1, target[x] / draft[x]):     # target model verifies it
            out.append(x)
        else:                                               # rejected: resample from the leftover mass
            resid = np.maximum(target - draft, 0); resid /= resid.sum()
            out.append(rng.choice(5, p=resid))
            return out
    out.append(rng.choice(5, p=target))                     # all accepted: one bonus token
    return out

N = 100000
first = np.bincount([spec_round(4)[0] for _ in range(N)], minlength=5) / N
print("first token  target:", target, " speculative:", first.round(2))
for k in [1, 2, 4, 8]:
    sim = np.mean([len(spec_round(k)) for _ in range(20000)])
    print(f"k={k}: tokens per target pass: simulated {sim:.2f}, formula {(1 - alpha ** (k + 1)) / (1 - alpha):.2f}")
c = 0.1
print("speed-up for k=4, draft cost c=0.1: %.2fx" % (((1 - alpha ** 5) / (1 - alpha)) / (1 + 4 * c)))
~~~
      ~~~out
acceptance rate alpha = 0.85
first token  target: [0.5  0.2  0.15 0.1  0.05]  speculative: [0.5  0.2  0.15 0.1  0.05]
k=1: tokens per target pass: simulated 1.84, formula 1.85
k=2: tokens per target pass: simulated 2.57, formula 2.57
k=4: tokens per target pass: simulated 3.71, formula 3.71
k=8: tokens per target pass: simulated 5.13, formula 5.12
speed-up for k=4, draft cost c=0.1: 2.65x
~~~
      <p>With an 85% acceptance rate and 4 drafted tokens, each expensive pass yields about 3.7 tokens instead of 1; after paying for the drafts the net speed-up is about 2.65×. If the draft model disagrees often ($\alpha$ small) the gain vanishes, though correctness never suffers.</p>`},
    {h:'Going deeper: probabilities as a tool', html:R`
      <p>The probabilities are useful beyond sampling. <b>Log-probabilities</b> of the generated tokens measure the model's confidence: a classifier answer whose top token has probability 0.51 is not the same as one at 0.99. <b>Perplexity</b> of a text under a model (section 5) detects unusual or machine-written text. <b>Self-consistency</b> and best-of-$n$ sample several answers at moderate temperature and keep the majority or the best-scored one, trading compute for accuracy. And the same machinery of "reshape the distribution before choosing" underlies guided generation, watermarking and several safety techniques.</p>`},
   ],
   terms:[
    ['Decoding','The rule that picks the next token from the model\'s distribution.'],
    ['Greedy','Always pick the most probable token.'],
    ['Temperature $T$','Divides logits before softmax: $<1$ sharper, $>1$ flatter.'],
    ['Top-k / top-p / min-p','Truncating the tail to the $k$ best / smallest set reaching probability $p$ / tokens above a fraction of the top probability.'],
    ['Beam search','Keeping the $B$ best partial sequences by total log-probability.'],
    ['Constrained decoding','Masking tokens that would violate a grammar by setting their logits to $-\\infty$.'],
    ['Speculative decoding','A draft model proposes $k$ tokens, the target verifies them in one pass; outputs stay exactly target-distributed.']],
   takeaways:[
    'Decoding turns probabilities into text; greedy is bland, pure sampling is erratic, so combine temperature with tail-cutting (top-p or min-p).',
    'Temperature $T$ rescales logits; $T\\to0$ is greedy, large $T$ is near-uniform. Top-p adapts the candidate count to the model\'s confidence.',
    'Pick settings by task: near-zero temperature for extraction and code, moderate for chat, higher for creative work.',
    'Speculative decoding gives a 2–3× speed-up with <i>identical</i> output distribution by verifying drafted tokens in parallel.'],
   links:[['Holtzman et al. — The Curious Case of Neural Text Degeneration (nucleus sampling)','https://arxiv.org/abs/1904.09751'],['Hugging Face — How to generate text','https://huggingface.co/blog/how-to-generate'],['Leviathan et al. — Fast Inference from Transformers via Speculative Decoding','https://arxiv.org/abs/2211.17192'],['Chen et al. — Accelerating LLM decoding with speculative sampling','https://arxiv.org/abs/2302.01318'],['Nguyen et al. — Turning Up the Heat: Min-p Sampling','https://arxiv.org/abs/2407.01082']],
   check:[
    ['Logits $[2,1,0]$: give the softmax probabilities at $T=1$ and at $T=0.5$.', R`<p>$T=1$: $e^2=7.389$, $e^1=2.718$, $e^0=1$, sum $11.107$: $[0.665,\,0.245,\,0.090]$. $T=0.5$: logits become $[4,2,0]$: $e^4=54.60$, $e^2=7.389$, $1$, sum $62.99$: $[0.867,\,0.117,\,0.016]$. Lower temperature concentrates probability on the leader.</p>`],
    ['Probabilities $[0.5,\\,0.3,\\,0.15,\\,0.05]$ with top-$p=0.9$: which tokens remain and what are the new probabilities?', R`<p>Cumulative sums: 0.5, 0.8, 0.95. The smallest prefix reaching at least 0.9 has <b>three</b> tokens (0.95). Keep them, drop the fourth, re-normalise by 0.95: $[0.526,\,0.316,\,0.158,\,0]$.</p>`],
    ['Why does top-p usually behave better than a fixed top-k?', R`<p>Confidence varies from token to token. When the model is sure (one token at 0.97), top-p keeps just that token; a fixed $k=40$ would keep 39 pointless ones. When the model is unsure (many plausible continuations), top-p keeps many; a small fixed $k$ would cut good options. Top-p sizes the candidate set to the situation.</p>`],
    ['A draft model has acceptance rate $\\alpha=0.8$ and drafts $k=4$ tokens; each drafted token costs 10% of a target token. Expected tokens per target pass and the speed-up?', R`<p>$\frac{1-0.8^5}{1-0.8}=\frac{1-0.32768}{0.2}=3.36$ tokens per pass. Cost per round $=1+4\times0.1=1.4$ target-token equivalents, so speed-up $\approx3.36/1.4=2.4\times$.</p>`],
    ['Why is the output of speculative decoding exactly the target distribution and not merely close?', R`<p>A token $x$ is emitted either by being proposed and accepted, with probability $q(x)\min(1,p(x)/q(x))=\min(p,q)(x)$, or after a rejection and a resample from $\max(0,p-q)/(1-\alpha)$; rejection happens with total probability $1-\alpha$, so this branch contributes $\max(0,p-q)(x)$. Adding: $\min(p,q)+\max(0,p-q)=p(x)$ for every $x$. The simulation above shows the same: the first token follows the target's $[.5,.2,.15,.1,.05]$.</p>`]]},

/*@S7*/
  /* ------------------------------------------------------------------ 7 */
  {id:'context', title:'Context windows, long context and FlashAttention',
   hook:'Why a model can read 128,000 tokens but not infinity, what the quadratic cost really means in memory and money, and the algorithmic trick that makes long context practical.',
   blocks:[
    {h:'What the context window is, and why it is limited', html:R`
      <p>The <b>context window</b> is the maximum number of tokens the model can attend to in one request: <i>prompt plus everything it generates</i>. It has grown from 1,024 tokens (GPT-2) and 4,096 (early Llama 2-era models) to 128,000 (Llama 3.1) and beyond. Three separate things limit it:</p>
      <ol><li><b>Position training.</b> Position encodings (section 2) only cover the lengths seen in training; beyond that, quality collapses unless the encoding is extended.</li>
      <li><b>Compute.</b> Attention compares every token with every other, so the work grows with the <i>square</i> of the length.</li>
      <li><b>Memory.</b> The KV cache (section 3) grows linearly with length and the naive score matrix quadratically.</li></ol>
      <p>Everything in the window is also paid for, token by token, on every request. A longer window is a capability <i>and</i> a cost.</p>`},
    {h:'The n² wall, in numbers', html:R`
      <p>For one attention head the score matrix has $n\times n$ entries. Stored in fp16 (2 bytes each), $n=32{,}768$ tokens already needs 2 GiB <i>per head per layer</i>, and 131,072 tokens needs 32 GiB. Meanwhile the weight computation grows only linearly. Compare the two: processing $n$ tokens costs about $2Nn$ FLOPs for the weights ($N$ parameters) and about $4\,L\,n^{2}d$ FLOPs for attention (two matrix products, each $2n^2d$ per layer). They are equal when $n=\dfrac{N}{2Ld}$.</p>
      ~~~python
import numpy as np
print("        n   score matrix, 1 head, 1 layer, fp16")
for n in [1024, 4096, 32768, 131072, 1_000_000]:
    print(f"{n:>9,}   {n * n * 2 / 2**30:10.3f} GiB")

d, L, N = 4096, 32, 6.74e9                      # a 7B-class model
print("attention FLOPs overtake weight FLOPs at n =", round(N / (2 * L * d)))
for n in [4096, 32768, 131072]:
    print(f"n={n:>7,}: weights {2 * N * n:.2e} FLOPs, attention {4 * L * n * n * d:.2e} FLOPs")
~~~
      ~~~out
        n   score matrix, 1 head, 1 layer, fp16
    1,024        0.002 GiB
    4,096        0.031 GiB
   32,768        2.000 GiB
  131,072       32.000 GiB
1,000,000     1862.645 GiB
attention FLOPs overtake weight FLOPs at n = 25711
n=  4,096: weights 5.52e+13 FLOPs, attention 8.80e+12 FLOPs
n= 32,768: weights 4.42e+14 FLOPs, attention 5.63e+14 FLOPs
n=131,072: weights 1.77e+15 FLOPs, attention 9.01e+15 FLOPs
~~~
      <p>Short prompts are dominated by the weights; beyond about 26,000 tokens the attention term takes over, and at 131,072 tokens it is about five times the weight cost. Use the lab to compare the curves for three real configurations.</p>`},
    {lab:'quad'},
    {h:'FlashAttention: exact attention without the big matrix', html:R`
      <p>A GPU has two kinds of memory: a large but relatively slow pool (<b>HBM</b>, tens of GB) and a tiny, very fast on-chip cache (<b>SRAM</b>, a few MB). Standard attention computes the whole $n\times n$ score matrix, <i>writes it to HBM</i>, reads it back for the softmax, writes the result, and reads it again for the multiplication with $V$. The arithmetic is cheap; the <b>traffic to and from slow memory</b> is the bottleneck.</p>
      <div class="analogy"><b>Analogy</b>A cook with a small counter (SRAM) and a big warehouse (HBM). The naive recipe fetches everything, lays out all $n^2$ intermediate dishes in the warehouse, and shuttles back and forth. FlashAttention works in small batches on the counter: it loads a block of queries and a block of keys/values, finishes that block's contribution completely, and only writes the final result.</div>
      <p>The obstacle is the softmax, which needs a sum over <i>all</i> keys. The trick is an <b>online softmax</b>: process keys block by block while keeping, per query, a running maximum $m$ and running denominator $\ell$. When a new block raises the maximum, rescale the old sum by $e^{m_{\text{old}}-m_{\text{new}}}$ and carry on; the output accumulator is rescaled the same way. At the end divide by $\ell$. The result is <b>exactly</b> standard attention (no approximation), with memory linear in $n$ and far fewer slow-memory accesses; the FlashAttention paper reports about a 3× wall-clock speed-up on GPT-2 training at sequence length 1K, with larger gains on longer sequences.</p>
      <p><b>Worked mini-example.</b> Scores for one query: $[2,1,3,0]$, processed as blocks $[2,1]$ and $[3,0]$. Block 1: $m=2$, $\ell=e^{0}+e^{-1}=1.3679$. Block 2 raises the maximum to 3, so rescale: $\ell=1.3679\,e^{2-3}+e^{0}+e^{-3}=0.5032+1+0.0498=1.553$, identical to the full sum $\sum e^{s-3}=1.553$ computed in one go. The code does this on real matrices:</p>
      ~~~python
def naive(Q, K, V):
    S = Q @ K.T / np.sqrt(Q.shape[1]); S -= S.max(1, keepdims=True)
    P = np.exp(S); P /= P.sum(1, keepdims=True)
    return P @ V

def flash(Q, K, V, block=16):
    T, d = Q.shape
    m = np.full(T, -np.inf); l = np.zeros(T); O = np.zeros((T, d))
    for j in range(0, K.shape[0], block):
        Kj, Vj = K[j:j + block], V[j:j + block]
        S = Q @ Kj.T / np.sqrt(d)                  # only a (T, block) tile exists at once
        m_new = np.maximum(m, S.max(1))
        scale = np.exp(m - m_new)                  # rescale what we accumulated so far
        P = np.exp(S - m_new[:, None])
        l = l * scale + P.sum(1)
        O = O * scale[:, None] + P @ Vj
        m = m_new
    return O / l[:, None]

rng = np.random.default_rng(0)
Q, K, V = (rng.normal(size=(100, 32)) for _ in range(3))
print("max |naive - flash| = %.2e" % np.abs(naive(Q, K, V) - flash(Q, K, V)).max())

s = np.array([2., 1., 3., 0.])
m1, l1 = 2., np.exp(s[:2] - 2.).sum()                 # block 1: running max and denominator
m2 = max(m1, s[2:].max())
l2 = l1 * np.exp(m1 - m2) + np.exp(s[2:] - m2).sum()  # rescale old sum, add the new block
print(round(l1, 4), m2, round(l2, 4), round(np.exp(s - s.max()).sum(), 4))
~~~
      ~~~out
max |naive - flash| = 6.66e-16
1.3679 3.0 1.553 1.553
~~~
      <div class="callout"><b>In LLMs:</b> FlashAttention is why 100k-token contexts are feasible at all: it does not change the $O(n^2)$ <i>arithmetic</i>, but it removes the $O(n^2)$ <i>memory</i> and most of the slow-memory traffic. Every serious inference and training stack now uses it (or a successor such as FlashAttention-2).</div>`},
    {h:'Making a model actually handle long inputs', html:R`
      <ul><li><b>Extend the position encoding.</b> Scale RoPE positions down (position interpolation), raise the base frequency, or use refinements such as YaRN, then train briefly on long documents (section 2).</li>
      <li><b>Shrink the cache.</b> Grouped-query attention (section 3) cuts it 4–8×. DeepSeek's multi-head latent attention compresses keys and values into a small latent vector. Paged KV caches (the vLLM system) store it in fixed-size blocks like operating-system memory pages, so nothing is wasted on fragmentation and requests can share a common prefix.</li>
      <li><b>Limit what each token sees.</b> <i>Sliding-window attention</i> (Mistral 7B) lets each token attend only to the previous $W=4096$ tokens; because layers stack, information can still travel $k\times W$ tokens through $k$ layers, a theoretical reach of about 131,000 tokens with 32 layers.</li>
      <li><b>Change the architecture.</b> Linear-attention and state-space models (Mamba and relatives) replace the $n\times n$ grid with a fixed-size running state, giving $O(n)$ cost at some cost in recall; hybrids mix them with a few attention layers.</li></ul>`},
    {h:'Does the model actually use a long context?', html:R`
      <p>A model that <i>accepts</i> 128k tokens does not necessarily <i>use</i> them well. In the "lost in the middle" study (Liu et al., 2023), accuracy on multi-document question answering was highest when the relevant passage was at the very beginning or end of the input and dropped markedly when it sat in the middle. "Needle-in-a-haystack" tests (hide one fact in a long text and ask for it) are a common check, and newer models do much better on them, but they test easy retrieval, not reasoning over everything at once.</p>
      <p><b>Practical guidance.</b> Put instructions and the most important evidence at the start or end; retrieve only the relevant chunks instead of pasting everything (RAG, a later topic); and remember that cost scales with what you send, every turn.</p>
      <div class="analogy"><b>Worked cost.</b> A chat app resends a 100,000-token document with every message. At an illustrative 2.50 USD per million input tokens, one call costs $100{,}000\times2.50/10^{6}=0.25$ USD; a 20-message conversation costs 5.00 USD, and the 20 calls each pay prefill compute on the same 100k tokens. Providers therefore offer <b>prompt caching</b> (reusing the KV cache of an unchanged prefix at a discount), which works best when the static material comes first.</div>`},
    {h:'Going deeper: prefill, decode and where time goes', html:R`
      <p>Latency has two parts. <b>Time to first token</b> is prefill: all $n$ prompt tokens go through in parallel, arithmetic-bound, with attention costing $O(n^2)$, so a 100k prompt can take many seconds. <b>Time per output token</b> is decode, memory-bound (section 3): it grows slowly with context because each step reads the whole KV cache. For a Llama-3-8B-sized model the cache at 128k tokens is 16 GiB (section 3's table) before the weights, which is why long-context serving is memory-limited, and why batching long requests is hard.</p>`},
   ],
   terms:[
    ['Context window','Maximum tokens (prompt + output) a model can attend to in one request.'],
    ['Quadratic cost','Attention work and score-matrix memory growing with $n^2$.'],
    ['HBM / SRAM','A GPU\'s large slow memory / its tiny fast on-chip cache.'],
    ['FlashAttention','Exact attention computed in tiles with an online softmax, never storing the $n\\times n$ matrix.'],
    ['Online softmax','Softmax computed block by block using a running max and denominator.'],
    ['Sliding-window attention','Each token attends only to the last $W$ tokens.'],
    ['Prompt caching','Reusing stored K/V for an unchanged prompt prefix.'],
    ['Lost in the middle','Models use information at the start and end of a long input better than in the middle.']],
   takeaways:[
    'Context is limited by trained position range, $n^2$ attention compute and KV-cache memory; all of it is billed in tokens.',
    'Attention FLOPs overtake weight FLOPs near $n=N/(2Ld)$ (≈26k tokens for a 7B model).',
    'FlashAttention gives the same answer with linear memory by tiling and an online softmax; it fixes memory traffic, not the $n^2$ arithmetic.',
    'A long window is not a guarantee of good use: place key content at the start or end, retrieve rather than stuff, and cache stable prefixes.'],
   links:[['Dao et al. — FlashAttention: fast and memory-efficient exact attention','https://arxiv.org/abs/2205.14135'],['Dao — FlashAttention-2','https://arxiv.org/abs/2307.08691'],['Liu et al. — Lost in the Middle','https://arxiv.org/abs/2307.03172'],['Peng et al. — YaRN: efficient context window extension','https://arxiv.org/abs/2309.00071'],['Kwon et al. — PagedAttention / vLLM','https://arxiv.org/abs/2309.06180']],
   check:[
    ['How much memory does one fp16 attention-score matrix (one head, one layer) need at $n=65{,}536$?', R`<p>$65{,}536^2\times2$ bytes $=8{,}589{,}934{,}592$ bytes $=8$ GiB. Doubling $n$ from 32,768 (2 GiB) quadruples it, as expected from $n^2$.</p>`],
    ['If you double the context length, what happens to (a) the weight FLOPs and (b) the attention FLOPs for one forward pass?', R`<p>(a) Weight cost is linear in $n$, so it doubles. (b) Attention cost is quadratic, so it quadruples. The attention share therefore keeps growing as context grows.</p>`],
    ['Scores $[1,2,3,4]$ are processed in blocks $[1,2]$ and $[3,4]$ with an online softmax. Show that the final denominator (relative to the maximum 4) matches the one-shot value.', R`<p>Block 1: $m=2$, $\ell=e^{-1}+1=1.3679$. Block 2: new max $4$; rescale $\ell=1.3679\,e^{2-4}+e^{-1}+e^{0}=0.1851+0.3679+1=1.5530$. One shot: $e^{-3}+e^{-2}+e^{-1}+1=0.0498+0.1353+0.3679+1=1.5530$ ✓.</p>`],
    ['A 100-token prompt vs a 100,000-token prompt both ask for one short answer. Which is bound by what, and roughly how do their costs compare?', R`<p>Prefill processes every prompt token, so cost grows at least linearly (about 1000× the weight work) and attention adds a quadratic term; the 100k prompt is dominated by attention and the KV cache, while the 100-token prompt is dominated by reading the weights. You pay for every input token too: at 2.50 USD per million, 100 tokens cost 0.00025 USD and 100,000 tokens cost 0.25 USD.</p>`],
    ['An app sends 50,000 input tokens per request at 3 USD per million tokens, 10,000 requests per day. Daily input cost? What reduces it?', R`<p>$50{,}000\times3/10^{6}=0.15$ USD per request, $\times10{,}000=1{,}500$ USD per day. Reduce it with retrieval (send only the relevant chunks), shorter prompts, and prompt caching of the unchanging prefix.</p>`]]},

  /* ------------------------------------------------------------------ 8 */
  {id:'landscape', title:'Open models, what a model "knows", and looking inside',
   hook:'Which models you can actually download and run, why a model is confident about some facts and invents others, and what researchers can currently see when they open the box.',
   blocks:[
    {h:'The open-model landscape', html:R`
      <p>Models differ in <i>how much you get</i>:</p>
      <ul><li><b>Closed (API-only)</b>: you send text to a hosted service; the weights stay private.</li>
      <li><b>Open-weights</b>: the trained weights can be downloaded and run anywhere. Training data and code are usually <i>not</i> released, and the license can restrict use (size of company, field of use, naming).</li>
      <li><b>Open source (in the full sense)</b>: weights, training code <i>and</i> data are released so the whole run can be inspected and reproduced. The Open Source Initiative has published a definition for this; OLMo from the Allen Institute for AI is a flagship example.</li></ul>
      <p>The families you will meet most, with facts taken from their technical reports:</p>
      <table><tr><th>family</th><th>what to know</th></tr>
      <tr><td><b>Llama</b> (Meta)</td><td>Llama 2: 7B–70B, trained on 2T tokens, grouped-query attention in the large models. Llama 3: 128K-token vocabulary, a dense model up to 405B parameters, up to 128K context, about 15T training tokens; released under Meta's own community license, not an OSI license.</td></tr>
      <tr><td><b>Mistral / Mixtral</b></td><td>Mistral 7B: grouped-query attention plus sliding-window attention, Apache 2.0. Mixtral 8x7B: a Mixture-of-Experts with 8 experts per layer, about 47B total and 13B active parameters, 32k context.</td></tr>
      <tr><td><b>DeepSeek</b></td><td>DeepSeek-V3: 671B total parameters but only 37B active per token (MoE), multi-head latent attention to shrink the KV cache, trained on 14.8T tokens.</td></tr>
      <tr><td><b>Qwen, Gemma, Phi</b></td><td>Further widely used open-weight families (Alibaba, Google, Microsoft), strong at small sizes.</td></tr>
      <tr><td><b>OLMo</b></td><td>Fully open: weights, data, code and training logs.</td></tr></table>
      <p><b>Choosing one.</b> Check (1) the <i>license</i> against your use; (2) whether the <i>size fits your hardware</i> (next block); (3) context length and language coverage; (4) quality on <i>your own</i> task, not just a leaderboard. Public benchmark scores can be inflated by test questions leaking into training data, and a leaderboard average hides weaknesses. Build a small evaluation set from your real inputs (a later topic). Tooling is mature: Hugging Face for downloads, <code>llama.cpp</code> and Ollama for running on a laptop, vLLM for serving.</p>`},
    {h:'Will it fit? Memory and quantisation', html:R`
      <p>The weights dominate memory: bytes $=N\times$ bytes per weight. <b>Quantisation</b> stores each weight in fewer bits (16 → 8 → 4) together with a few scale factors per small group of weights, shrinking the model 2–4× with usually small quality loss. Formats you will see include GGUF (used by <code>llama.cpp</code>), GPTQ and AWQ; QLoRA fine-tunes on top of a 4-bit model. On top of the weights you need the KV cache (section 3) plus some working memory.</p>
      ~~~python
models = [("Llama-3 8B", 8.03, 131072), ("Llama-2 70B", 68.98, 327680)]   # (billions of params, KV bytes per token)
print(f"{'model':12}{'fp16':>9}{'int8':>9}{'int4':>9}   KV cache @32k tokens")
for name, pb, kv in models:
    print(f"{name:12}" + "".join(f"{pb * bits / 8:8.1f}G" for bits in (16, 8, 4)) + f"   {kv * 32768 / 1e9:6.1f} GB")
~~~
      ~~~out
model            fp16     int8     int4   KV cache @32k tokens
Llama-3 8B      16.1G     8.0G     4.0G      4.3 GB
Llama-2 70B    138.0G    69.0G    34.5G     10.7 GB
~~~
      <p>So an 8B model at 4 bits needs about 4 GB for weights plus 4.3 GB of cache for a 32k-token conversation: about 8 GB, comfortable on a modern laptop. A 70B model at 4 bits is about 34.5 GB of weights, which needs a workstation or a high-memory laptop, and at fp16 (138 GB) a multi-GPU server.</p>`},
    {h:'What a model "knows" versus what it retrieves', html:R`
      <p>A language model has no database of facts and no lookup. Its "knowledge" is whatever statistical regularity the weights absorbed while predicting trillions of tokens: <b>parametric memory</b>. The prompt is a second, separate source, the <b>context</b> (<i>in-context</i> information the model can read directly). The two behave very differently:</p>
      <table><tr><th></th><th>parametric (in the weights)</th><th>context (in the prompt)</th></tr>
      <tr><td>how it got there</td><td>compressed from training text</td><td>pasted, retrieved, or produced by a tool</td></tr>
      <tr><td>freshness</td><td>frozen at the <b>knowledge cutoff</b></td><td>as fresh as you make it</td></tr>
      <tr><td>reliability</td><td>good for facts seen thousands of times, blurry for rare ones</td><td>very high when the answer is present and clear</td></tr>
      <tr><td>auditability</td><td>none: no source to cite</td><td>you can show the passage used</td></tr></table>
      <p><b>Why hallucinations happen.</b> The training objective rewards a <i>plausible next token</i>, never "I don't know". For a very common fact the model's distribution is sharp (the Paris example in section 6: 0.857). For an obscure fact the distribution over candidate answers is flat, yet decoding still picks a fluent one. The resulting text is grammatical, confident-sounding and wrong. Entropy captures the difference:</p>
      ~~~python
import numpy as np
H = lambda p: -(np.array(p) * np.log2(p)).sum()
print("well-known fact  [.90 .05 .03 .02]:           %.2f bits" % H([.90, .05, .03, .02]))
print("obscure fact     [.30 .25 .20 .15 .10]:       %.2f bits" % H([.30, .25, .20, .15, .10]))
~~~
      ~~~out
well-known fact  [.90 .05 .03 .02]:           0.62 bits
obscure fact     [.30 .25 .20 .15 .10]:       2.23 bits
~~~
      <p>The model does not <i>announce</i> that second case; it only shows up if you look at logprobs (section 6) or ask for several samples and see them disagree.</p>
      <div class="callout"><b>In LLMs:</b> the practical rule: use the model's weights for <i>skills</i> (language, reasoning patterns, code idioms) and put <i>facts</i> in the context. Three standard ways: <b>retrieval-augmented generation</b> (fetch relevant passages from your documents and paste them in), <b>tools</b> (search, calculators, code execution, database queries) and <b>citations/verification</b> (require quotes from the supplied text). These are the subjects of later topics.</div>`},
    {h:'Looking inside: neurons, features and superposition', html:R`
      <p><b>Mechanistic interpretability</b> tries to reverse-engineer what the learned weights compute. A first hope was that each <b>neuron</b> (one number in a hidden vector) stands for one human concept. Mostly it does not: a single neuron often fires for several unrelated things (it is <b>polysemantic</b>). The leading explanation is <b>superposition</b>: a model needs to represent far more concepts ("features") than it has dimensions, so it stores each feature as a <i>direction</i> in the space, and uses the fact that in high dimensions many directions are almost perpendicular.</p>
      <p>The geometry is checkable. Draw 2,000 random unit vectors in $d$ dimensions and measure how aligned any two are (cosine; 0 = perfectly perpendicular):</p>
      ~~~python
rng = np.random.default_rng(0)
for d in [16, 64, 256, 1024]:
    F = rng.normal(size=(2000, d)); F /= np.linalg.norm(F, axis=1, keepdims=True)   # 2000 random unit directions
    C = np.abs(F @ F.T); np.fill_diagonal(C, 0)
    print(f"d={d:4}: mean |cos| = {C.sum() / (2000 * 1999):.3f}   worst pair = {C.max():.3f}")

n = 5; ang = 2 * np.pi * np.arange(n) / n
W = np.stack([np.cos(ang), np.sin(ang)], 1)                 # 5 feature directions squeezed into 2-D
for active in [[0], [0, 2]]:
    x = np.zeros(n); x[active] = 1                          # switch these features on
    print("on:", [a + 1 for a in active], "decoded:", (W @ (x @ W)).round(2))
~~~
      ~~~out
d=  16: mean |cos| = 0.203   worst pair = 0.899
d=  64: mean |cos| = 0.100   worst pair = 0.597
d= 256: mean |cos| = 0.050   worst pair = 0.310
d=1024: mean |cos| = 0.025   worst pair = 0.157
on: [1] decoded: [ 1.    0.31 -0.81 -0.81  0.31]
on: [1, 3] decoded: [ 0.19  0.62  0.19 -0.5  -0.5 ]
~~~
      <p><b>Reading it.</b> In 1,024 dimensions, 2,000 random directions are typically 0.025 apart in cosine (the typical value shrinks like $1/\sqrt d$), so thousands of features coexist with small interference. In 2 dimensions with 5 features, one active feature decodes cleanly (1.00) with ghosts of 0.31 and −0.81 on the others; with two active (features 1 and 3) the picture blurs: the active ones read only 0.19 instead of 1, while the switched-off feature 2 reads 0.62, <i>more</i> than either. Superposition works when features are <b>sparse</b>: rarely more than a few are active at once, so interference stays tolerable and a threshold can clean it up. Try it:</p>`},
    {lab:'superpos'},
    {h:'Features, circuits and induction heads', html:R`
      <p>To pull concepts apart again, researchers train a <b>sparse autoencoder (SAE)</b> on a layer's activations: a wide dictionary of directions, only a few of which may be active per input, trained to reconstruct the activation. Anthropic trained SAEs with about 1 million, 4 million and 34 million features on a middle layer of Claude 3 Sonnet and found features for concrete and abstract ideas (a specific bridge, code with security bugs, deception) that respond across languages and even images. Clamping such a feature to a high value steers the model's behaviour, which Anthropic showed with a demo model obsessed with the Golden Gate Bridge. <b>Caveats:</b> the dictionaries do not reconstruct activations perfectly, most features are not individually inspected, and conclusions from one model do not automatically transfer.</p>
      <p>Beyond single features, a <b>circuit</b> is a small subnetwork of heads and MLP units implementing an algorithm. The best-understood example is the <b>induction head</b>: given a pattern <code>... A B ... A</code>, predict <code>B</code>. It takes two attention heads working across layers (one head copies "what token came before me" into each position; a later head looks for an earlier position whose previous token matches the current one and copies the token that followed). Induction heads appear in small Transformers during a sudden phase of training and are a main mechanism behind <b>in-context learning</b>: the ability to pick up a pattern from the prompt without any weight changes. Here is the algorithm itself:</p>
      ~~~python
def induction_predict(tokens):
    """What an induction circuit computes: find the previous occurrence of the current token and copy what followed it."""
    last = tokens[-1]
    for i in range(len(tokens) - 2, -1, -1):          # scan backwards for an earlier occurrence
        if tokens[i] == last:
            return tokens[i + 1]
    return None

print(induction_predict("the Quibble Zonk saw the cat and then the Quibble".split()))

rng = np.random.default_rng(0)
x = list(rng.permutation(50)[:20])                    # 20 distinct random tokens, then the same 20 again
seq = x + x
hits = sum(induction_predict(seq[:t]) == seq[t] for t in range(20, 39))
print(hits, "of 19 next-token predictions correct on the repeated half")
~~~
      ~~~out
Zonk
18 of 19 next-token predictions correct on the repeated half
~~~
      <p>A model with induction heads gets the second copy of a random sequence almost for free (its loss drops sharply), even though a random sequence cannot be predicted from general knowledge. The one miss in the output above is the very first token of the repeat, which cannot be known before the repetition begins. Other tools: the <b>logit lens</b> (decode the residual stream with the output head after each layer to watch the prediction form), <b>activation patching</b> (swap an internal activation between two prompts to find which components carry a fact), and <b>probes</b> (small classifiers that test what a layer encodes). The field is young: it explains some behaviours in detail, but we cannot yet read off why a large model gave a particular answer.</p>`},
   ],
   terms:[
    ['Open weights','Downloadable trained weights, often without training data or code and with a custom license.'],
    ['Quantisation','Storing weights in fewer bits (8 or 4) to save memory.'],
    ['Parametric memory','Knowledge stored in the weights during training.'],
    ['Knowledge cutoff','The date after which the model saw no training data.'],
    ['Hallucination','Fluent output not grounded in fact, produced because the model optimises plausibility.'],
    ['Superposition','Storing more features than dimensions as nearly perpendicular directions.'],
    ['Sparse autoencoder','A wide, sparse dictionary trained to decompose activations into interpretable features.'],
    ['Induction head','An attention circuit that copies the token that followed an earlier occurrence of the current token.']],
   takeaways:[
    '"Open" ranges from API-only to open-weights to fully open (weights + data + code); check the license and evaluate on your own task.',
    'Weight memory = parameters × bits ÷ 8; add the KV cache. An 8B model at 4 bits plus a 32k-token cache is about 8 GB.',
    'Weights hold skills and statistical knowledge; facts belong in the context (retrieval, tools, citations). Hallucination is plausibility without grounding.',
    'Superposition packs many nearly-orthogonal feature directions into few dimensions; sparse autoencoders and circuit analysis (induction heads) are how researchers pull them apart.'],
   links:[['Llama Team — The Llama 3 Herd of Models','https://arxiv.org/abs/2407.21783'],['Groeneveld et al. — OLMo: accelerating the science of language models','https://arxiv.org/abs/2402.00838'],['Elhage et al. — Toy Models of Superposition','https://transformer-circuits.pub/2022/toy_model/index.html'],['Olsson et al. — In-context learning and induction heads','https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html'],['Templeton et al. — Scaling Monosemanticity','https://transformer-circuits.pub/2024/scaling-monosemanticity/']],
   check:[
    ['How much memory do the weights of a 13B-parameter model need at fp16 and at 4 bits?', R`<p>fp16: $13\times10^{9}\times2$ bytes $=26$ GB. 4-bit: $13\times10^{9}\times0.5=6.5$ GB (plus a little for scale factors, and the KV cache on top).</p>`],
    ['What is the difference between open-weights and open-source models, and why does it matter to you?', R`<p>Open-weights releases the trained parameters (you can run and fine-tune them) but typically not the training data or code, and the license may restrict commercial use or large deployments. Open-source in the full sense also releases data and code so the training can be inspected and reproduced. It matters for legal use, for auditing what the model was trained on, and for research reproducibility.</p>`],
    ['Why does a model state a well-known fact reliably but sometimes invent an obscure one with the same confidence?', R`<p>Common facts appear many times in training, so the next-token distribution is sharp (low entropy; the 0.90 case is 0.62 bits). For an obscure fact the distribution is spread over several plausible candidates (2.23 bits in the example), but the objective and decoding still produce a fluent token. Nothing in the loss rewards saying "I don't know", so the uncertainty is hidden in the text and visible only in the probabilities.</p>`],
    ['In 64 dimensions, two random unit vectors have a typical $|\\cos|$ around 0.1 (measured above). What does this suggest about packing many features into a layer?', R`<p>Random directions are nearly perpendicular, so you can store far more than 64 features in 64 dimensions as long as only a few are active at once; each extra active feature adds interference of order $1/\sqrt{64}=0.125$ to the others. That is superposition: capacity bought with sparsity.</p>`],
    ['Apply the induction rule to the sequence <code>A B C D A</code>. What is predicted next, and what two sub-steps does an induction circuit need?', R`<p>The current token is <code>A</code>; its earlier occurrence was followed by <code>B</code>, so the prediction is <code>B</code>. The circuit needs (1) a previous-token head that writes "my predecessor was X" into each position, and (2) an induction head that attends to the position whose predecessor equals the current token, then copies that position's token.</p>`]]}
  ],
  next:R`<p>Build the bridge from reading to owning this material: <b>a small GPT with a KV cache, from scratch.</b></p>
    <ol><li><b>Read nanoGPT end to end</b> (<code>model.py</code>, about 300 lines) and label every part with a section from this page: tokenizer, embeddings, causal attention, block, MLP, output head, sampling.</li>
    <li><b>Implement the NumPy reference below</b> (retype it, don't paste). It is a complete multi-layer GPT forward pass with causal multi-head attention and a KV cache. Check that cached and uncached generation produce <i>identical</i> tokens and logits, then <b>measure</b> the speed-up.</li>
    <li><b>Graph it.</b> Time generating 25, 50, 100, 200, 400 tokens with and without the cache and plot both curves; one should be a parabola and the other nearly a line (section 3). Compute the cache's size in bytes for your model with the formula from section 3 and confirm it against <code>sum(a.nbytes for a in cache)</code>.</li>
    <li><b>Port it to PyTorch</b> (second listing), reproduce the equality test, then train the model on a small text file (character-level, as nanoGPT's Shakespeare example does, about 65 distinct characters). The loss should start near $\ln V$ and fall steadily; sample from it with temperature, top-k and top-p from section 6.</li>
    <li><b>Extend one thing.</b> Choices: replace learned positions with RoPE (verify the "score depends only on the gap" property from section 2); give the K/V fewer heads than Q (grouped-query attention) and measure the cache shrinking; add a sliding window; store the cache in 8-bit; or use a small model to speculatively draft for a larger one (section 6).</li></ol>
    <p><b>Reference 1: NumPy GPT with a KV cache</b> (verified: the two modes give the same tokens; timings vary by machine).</p>
    ~~~python
import numpy as np, time

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(x, g, b, eps=1e-5):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

class GPT:
    def __init__(s, V=100, d=256, H=8, L=4, ctx=512, seed=0):
        r = np.random.default_rng(seed)
        w = lambda *shape: r.normal(0, 0.02, shape)
        s.V, s.d, s.H, s.L = V, d, H, L
        s.wte, s.wpe = w(V, d), w(ctx, d)                  # token + position embeddings
        s.blocks = [dict(g1=np.ones(d), b1=np.zeros(d), Wqkv=w(d, 3 * d), Wo=w(d, d),
                         g2=np.ones(d), b2=np.zeros(d), W1=w(d, 4 * d), W2=w(4 * d, d))
                    for _ in range(L)]
        s.gf, s.bf = np.ones(d), np.zeros(d)

    def attention(s, p, x, cache):                         # x: (T_new, d)
        T, d, H = x.shape[0], s.d, s.H
        q, k, v = np.split(x @ p["Wqkv"], 3, axis=-1)
        heads = lambda a: a.reshape(T, H, d // H).transpose(1, 0, 2)   # (H, T, d_head)
        q, k, v = heads(q), heads(k), heads(v)
        if cache is not None:                              # append the new keys/values to the cache
            if "k" in cache:
                k, v = np.concatenate([cache["k"], k], 1), np.concatenate([cache["v"], v], 1)
            cache["k"], cache["v"] = k, v
        S = q @ k.transpose(0, 2, 1) / np.sqrt(d // H)     # (H, T_new, T_total)
        past = k.shape[1] - T                              # how many tokens came before x
        too_far = np.arange(k.shape[1])[None, :] > (past + np.arange(T))[:, None]
        S = np.where(too_far, -1e9, S)                     # causal mask
        out = (softmax(S) @ v).transpose(1, 0, 2).reshape(T, d)
        return out @ p["Wo"]

    def forward(s, ids, caches=None, start=0):
        x = s.wte[ids] + s.wpe[start:start + len(ids)]
        for l, p in enumerate(s.blocks):
            x = x + s.attention(p, layer_norm(x, p["g1"], p["b1"]), None if caches is None else caches[l])
            x = x + gelu(layer_norm(x, p["g2"], p["b2"]) @ p["W1"]) @ p["W2"]
        return layer_norm(x, s.gf, s.bf) @ s.wte.T          # logits (T_new, V), tied embeddings

def generate(m, prompt, n_new, use_cache):
    ids, calls, log = list(prompt), 0, []
    caches = [dict() for _ in range(m.L)] if use_cache else None
    for step in range(n_new):
        if use_cache and step > 0:
            x_in, start = ids[-1:], len(ids) - 1           # only the newest token
        else:
            x_in, start = ids, 0                           # whole sequence (prefill, or no cache)
        calls += len(x_in)
        logits = m.forward(np.array(x_in), caches, start)[-1]
        log.append(logits)
        ids.append(int(logits.argmax()))                   # greedy decoding
    return ids, np.array(log), calls

m = GPT()
prompt = list(range(1, 17))
t0 = time.perf_counter(); a, la, ca = generate(m, prompt, 200, use_cache=False); t1 = time.perf_counter()
b, lb, cb = generate(m, prompt, 200, use_cache=True);  t2 = time.perf_counter()
print("same tokens:", a == b)
print("max |logit difference|: %.2e" % np.abs(la - lb).max())
print("token-forwards  without cache: %d   with cache: %d   ratio %.1f" % (ca, cb, ca / cb))
print("wall time       without cache: %.2fs  with cache: %.2fs  speedup %.1fx" % (t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1)))
~~~
    ~~~out
same tokens: True
max |logit difference|: 2.05e-15
token-forwards  without cache: 23100   with cache: 215   ratio 107.4
wall time       without cache: 1.97s  with cache: 0.13s  speedup 15.4x
~~~
    <p>The 23,100 vs 215 token-forwards are exactly the counts derived in section 3; the measured wall-clock speed-up is smaller than the 107× count ratio because attention over the cached keys still costs something and NumPy has per-call overhead, but it grows with length. <b>Reference 2: the same model in PyTorch</b>, with the cache as a plain dictionary per layer and the mask offset by the number of cached tokens (verified against the cache-free path):</p>
    ~~~python
import torch, torch.nn as nn, torch.nn.functional as F

class Attn(nn.Module):
    def __init__(s, d, H):
        super().__init__(); s.H = H; s.qkv = nn.Linear(d, 3 * d); s.out = nn.Linear(d, d)
    def forward(s, x, cache=None):                              # x: (B, T_new, d)
        B, T, d = x.shape
        q, k, v = s.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, s.H, d // s.H).transpose(1, 2) for t in (q, k, v))   # (B, H, T, d_head)
        if cache is not None:                                   # append new keys/values to the cache
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        past = k.shape[2] - T                                   # tokens that came before x
        mask = torch.ones(T, k.shape[2], dtype=torch.bool).tril(diagonal=past)   # new token i sees keys <= past + i
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return s.out(y.transpose(1, 2).reshape(B, T, d))

class Block(nn.Module):
    def __init__(s, d, H):
        super().__init__()
        s.ln1, s.ln2, s.attn = nn.LayerNorm(d), nn.LayerNorm(d), Attn(d, H)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, cache=None):
        x = x + s.attn(s.ln1(x), cache)
        return x + s.mlp(s.ln2(x))

class GPT(nn.Module):
    def __init__(s, V=100, d=128, H=4, L=2, ctx=512):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(V, d), nn.Embedding(ctx, d)
        s.blocks, s.lnf = nn.ModuleList(Block(d, H) for _ in range(L)), nn.LayerNorm(d)
    def forward(s, ids, caches=None, start=0):
        x = s.wte(ids) + s.wpe(torch.arange(start, start + ids.shape[1]))
        for l, b in enumerate(s.blocks):
            x = b(x, None if caches is None else caches[l])
        return s.lnf(x) @ s.wte.weight.T                        # tied output head

@torch.no_grad()
def generate(m, prompt, n_new, use_cache):
    ids, caches, out = prompt.clone(), ([dict() for _ in m.blocks] if use_cache else None), []
    for step in range(n_new):
        x, start = (ids[:, -1:], ids.shape[1] - 1) if use_cache and step else (ids, 0)
        logits = m(x, caches, start)[:, -1]
        out.append(logits)
        ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], 1)
    return ids, torch.stack(out)

torch.manual_seed(0)
m = GPT().eval()
prompt = torch.arange(1, 17)[None]
a, la = generate(m, prompt, 100, use_cache=False)
b, lb = generate(m, prompt, 100, use_cache=True)
print("same tokens:", torch.equal(a, b), "| max |logit difference| = %.1e" % (la - lb).abs().max().item())
~~~
    ~~~out
same tokens: True | max |logit difference| = 3.8e-05
~~~
    <p><b>Done when</b> cached and uncached generation agree token for token in both implementations, you can explain every line of the attention method, your timing plot shows the cached curve flattening, and your small model's samples look like its training text. Then move on to topic 5.</p>`
};
