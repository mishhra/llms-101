import {labs as sharedLabs} from './labs.js';

const $=(s,r=document)=>r.querySelector(s);
const PKEY='llm101.progress';
const prog=()=>JSON.parse(localStorage.getItem(PKEY)||'{}');
const saveProg=p=>localStorage.setItem(PKEY,JSON.stringify(p));
const redraws=[];
const cache={};
let manifest,current=null,spy=null;
const getMode=()=>localStorage.getItem('llm101.mode')||'intuition';
const pk=meta=>getMode()==='intuition'?meta.id+'~i':meta.id;
const ck=meta=>pk(meta);


/* ---------- content formatting: ~~~lang fenced code, $math$ ---------- */
const esc=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const KW='def|return|for|in|import|from|as|if|elif|else|while|lambda|class|print|None|True|False|and|or|not|range|with|break|continue|each|until';
function highlight(code,lang){
  const c=esc(code);
  if(lang==='out')return c;
  const re=new RegExp(`(#.*$)|("[^"\\n]*"|'[^'\\n]*')|\\b(${KW})\\b|\\b(\\d+\\.?\\d*(?:e-?\\d+)?)\\b`,'gm');
  return c.replace(re,(m,cm,str,kw,num)=>cm?`<i class="hc">${cm}</i>`:str?`<i class="hs">${str}</i>`:kw?`<i class="hk">${kw}</i>`:`<i class="hn">${num}</i>`);
}
let codeId=0;
function fmt(h){
  return h.replace(/~~~(\w+)\n([\s\S]*?)~~~/g,(m,lang,code)=>{
    const label={python:'Python',pseudo:'Pseudocode',out:'Output'}[lang]||lang;
    const id='c'+(codeId++);
    return `<div class="code ${lang}"><div class="chead"><span>${label}</span>${lang==='out'?'':`<button class="ghost cp" data-copy="${id}">Copy</button>`}</div><pre id="${id}">${highlight(code.replace(/\n+$/,''),lang)}</pre></div>`;
  });
}
function math(el){
  if(window.renderMathInElement)renderMathInElement(el,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});
}

/* ---------- boot / routing ---------- */
async function boot(){
  try{manifest=await (await fetch('topics/manifest.json')).json()}
  catch(e){$('#main').innerHTML='<div class="block"><h3>Run this with a local server</h3><p>Browsers block module loading from <code>file://</code>. Start VS Code Live Server on <code>learn/index.html</code> or run <code>python3 -m http.server</code> inside <code>learn/</code>.</p></div>';return}
  const setSide=c=>{document.body.classList.toggle('collapsed',c);localStorage.setItem('llm101.side',c?'0':'1')};
  const saved=localStorage.getItem('llm101.side');
  setSide(saved?saved==='0':innerWidth<900);
  $('#close').onclick=()=>setSide(true);$('#open').onclick=()=>setSide(false);
  document.addEventListener('keydown',e=>{if(e.key==='b'&&(e.metaKey||e.ctrlKey)){e.preventDefault();setSide(!document.body.classList.contains('collapsed'))}});
  const syncMode=()=>document.querySelectorAll('#mode button').forEach(b=>b.classList.toggle('on',b.dataset.m===getMode()));
  syncMode();
  $('#mode').onclick=e=>{const m=e.target.closest('button')?.dataset.m;if(!m||m===getMode())return;localStorage.setItem('llm101.mode',m);syncMode();current=null;route()};
  $('#theme').onclick=()=>{const t=document.documentElement.dataset.theme==='dark'?'light':'dark';document.documentElement.dataset.theme=t;localStorage.setItem('llm101.theme',t);redraws.forEach(f=>f())};
  document.addEventListener('click',e=>{const id=e.target.dataset.copy;if(id){navigator.clipboard?.writeText($('#'+id).textContent);e.target.textContent='Copied ✓';setTimeout(()=>e.target.textContent='Copy',1200)}});
  addEventListener('hashchange',route);route();
}
async function loadTopic(meta){
  const k=ck(meta),f=getMode()==='intuition'&&meta.intuition?meta.intuition:meta.file;
  if(!cache[k])cache[k]=(await import('../topics/'+f)).default;
  return cache[k];
}
async function route(){
  const [,tid,sid]=location.hash.split('/');
  const meta=manifest.topics.find(t=>t.id===tid&&t.file);
  if(!meta){current=null;home();return}
  if(current!==tid){current=tid;await showTopic(meta)}
  renderNav();
  if(sid)document.getElementById('s-'+sid)?.scrollIntoView();else scrollTo(0,0);
}
const pct=(meta,T)=>{const p=prog()[pk(meta)]||{};return Math.round(T.sections.filter(s=>p[s.id]).length/T.sections.length*100)};

function home(){
  redraws.length=0;spy?.disconnect();
  $('#main').innerHTML=`<div class="wrap"><div class="eyebrow">Your learning hub</div><h1>LLM-101</h1>
  <p class="lead">Your AI-engineering roadmap, one topic at a time.</p>
  <div class="grid">${manifest.topics.map(t=>`<a class="tcard ${t.file?'':'soon'}" href="#/${t.id}"><div class="e">${t.emoji}</div><h3>${t.num}. ${t.title}</h3><p>${t.file?t.summary:'Coming soon'}</p></a>`).join('')}</div></div>`;
  renderNav();
}
function renderNav(){
  const p=prog();
  $('#nav').innerHTML=manifest.topics.map(t=>{
    const on=t.id===current,tp=cache[ck(t)];
    const pc=tp?pct(t,tp):0;
    let h=`<a class="t-item ${on?'active':''} ${t.file?'':'soon'}" href="#/${t.id}"><span class="n">${t.num}</span>${t.title}${t.file?`<span class="pct">${pc}%</span>`:''}</a>`;
    if(on&&tp)h+=`<div class="sub-nav">${tp.sections.map(s=>`<a href="#/${t.id}/${s.id}" data-sec="${s.id}" class="${(p[pk(t)]||{})[s.id]?'done':''}"><i></i>${s.title}</a>`).join('')}</div>`;
    return h}).join('');
}

/* ---------- topic rendering ---------- */
function blockHTML(b,i){
  if(b.lab)return `<div class="labslot" data-lab="${b.lab}"></div>`;
  const cls=b.kind==='example'?'block example':'block';
  const tag=b.kind==='example'?'<span class="tag ex">Worked example</span>':b.tag?`<span class="tag">${b.tag}</span>`:'';
  return `<div class="${cls}"><h3>${b.h}${tag}</h3>${fmt(b.html)}</div>`;
}
async function showTopic(meta){
  const T=await loadTopic(meta);
  redraws.length=0;spy?.disconnect();
  const p=prog()[pk(meta)]||{};
  $('#main').innerHTML=`<div class="wrap"><div class="eyebrow">Topic ${meta.num} · ${getMode()==='intuition'&&meta.intuition?'Intuition':'Deep dive'}</div><h1>${meta.emoji} ${T.title}</h1><p class="lead">${T.summary}</p>
  <div class="progress"><i id="pbar"></i></div><div class="hint" id="ptxt"></div>
  ${T.sections.map((s,i)=>`<section id="s-${s.id}"><header><span class="num">${i+(T.startAt??1)}</span><h2>${s.title}</h2></header>
    <p class="hook">${s.hook}</p>
    ${s.blocks.map(blockHTML).join('')}
    ${s.terms?`<div class="terms"><h4>${T.termsTitle||'Key terms'}</h4><dl>${s.terms.map(t=>`<div><dt>${t[0]}</dt><dd>${t[1]}</dd></div>`).join('')}</dl></div>`:''}
    ${s.takeaways?`<div class="take"><h4>Takeaways</h4><ul>${s.takeaways.map(t=>`<li>${t}</li>`).join('')}</ul></div>`:''}
    ${s.links?`<p class="more">Further reading · ${s.links.map(l=>`<a href="${l[1]}" target="_blank" rel="noopener">${l[0]}</a>`).join(' · ')}</p>`:''}
    ${s.check?`<div class="check"><h4>${T.checkTitle||'Self-check — try it on paper first, then open the worked solution'}</h4>${s.check.map(c=>`<details><summary>${c[0]}</summary><div class="ans">${fmt(c[1])}</div></details>`).join('')}</div>`:''}
    <div class="fin"><button class="ghost ${p[s.id]?'done':''}" data-done="${s.id}">${p[s.id]?'✓ Completed':'Mark complete'}</button></div></section>`).join('')}
  ${T.next?`<div class="block next"><h3>🚀 What next?</h3>${fmt(T.next)}</div>`:''}</div>`;
  const main=$('#main');
  main.querySelectorAll('.labslot').forEach(slot=>{
    const L=(T.labs&&T.labs[slot.dataset.lab])||sharedLabs[slot.dataset.lab];
    slot.innerHTML=L.html;L.init(slot,f=>redraws.push(f));
  });
  math(main);
  main.onclick=e=>{const id=e.target.dataset.done;if(!id)return;
    const all=prog(),K=pk(meta);all[K]=all[K]||{};all[K][id]=!all[K][id];saveProg(all);
    e.target.classList.toggle('done',all[K][id]);e.target.textContent=all[K][id]?'✓ Completed':'Mark complete';updateProgress(meta,T);renderNav()};
  updateProgress(meta,T);
  spy=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)document.querySelectorAll('.sub-nav a').forEach(a=>a.classList.toggle('on','s-'+a.dataset.sec===e.target.id))}),{rootMargin:'-20% 0px -70% 0px'});
  main.querySelectorAll('section').forEach(s=>spy.observe(s));
}
function updateProgress(meta,T){const v=pct(meta,T);$('#pbar').style.width=v+'%';$('#ptxt').textContent=`${v}% complete`}

boot();
