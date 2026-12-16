const $ = s=>document.querySelector(s)
const esc = v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const num = (x,k=3)=> x==null?'—':Number(x.toFixed(k)).toLocaleString('en-US',{maximumFractionDigits:k})
const pct = x=> x==null?'—':num(x*100,1)+'%'
const pval = x=>x<.001?'&lt;0.001':num(x,5)
const nice = x=>esc(x.replaceAll('_',' ').replace(/^./,s=>s.toUpperCase()))
const pages = {Overview:'grid',Features:'drivers',Validation:'check',Report:'report','New analysis':'database'}
const windows = ['W1 · Summer 2019','W2 · Autumn 2019','W3 · Spring 2020']
const titles = {mimic:'MIMIC-IV Demo',pandemic:'Pandemic onset',control:'Seasonal control',custom:'Uploaded profiles',experiment:'Injected shift'}
const modelNames = {logreg:'Logistic regression',tree:'Decision tree',hgb:'Gradient boosting'}
const historyRuns=[]
let d,study,page='Overview',domain='',pending=false
const flagged = ()=>d.features.filter(f=>f.drift_holm)
const alarm = ()=>Object.values(d.models).some(([,p])=>p<d.alpha)
const detectorVerdict = run=>run.features.some(f=>f.drift_holm)?'Marginal drift':Object.values(run.models).some(([,p])=>p<run.alpha)?'Dependency signal':'No drift detected'
const verdict = ()=>detectorVerdict(d)
const source = ()=>d.cached?'Computed sample':d.saved?'Archive':'Live'
const title = ()=>titles[d.key]+(d.version===2?' · v2 · α '+d.alpha:'')+(d.log?' · '+nice(d.shift)+' · L'+d.level:'')
const batches = ()=>d.files|| (d.log?['W1 reference','W1 simulated']:windows.slice(d.key==='control'?0:1))
const icon = id=>`<svg aria-hidden="true"><use href="/static/icons.svg#${id}"/></svg>`
const panel = (name,body,action='')=>`<section><div class="row"><h2>${name}</h2>${action}</div>${body}</section>`
const btn = (label,action)=>`<button data-go="${action}">${label}</button>`
const table = (heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.split('|').map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>'<tr>'+r.map(cell=>`<td>${cell}</td>`).join('')+'</tr>').join('')}</tbody></table></div>`
const metric = (label,value,sub)=>`<section><small>${label}</small><strong>${value}</strong><small>${sub}</small></section>`
const bar = (x,color='')=>`<div class="track"><i class="${color}" style="width:${100*Math.max(0,Math.min(x,1))}%"></i></div>`
const tag = yes=>`<span class="tag ${yes?'warm':''}">${yes?'Detected':'Clear'}</span>`
const showValue = (f,x)=>f.kind==='numeric'?num(x,2):pct(x)
const change = f=>f.missingness_drift?`Missing · ${pct(f.missing_ref)} → ${pct(f.missing_cur)}`:`${nice(f.summary_kind)} · ${showValue(f,f.ref_summary)} → ${showValue(f,f.cur_summary)}`
const link = f=>`<button class="link" data-feature="${f.rank}">${esc(f.name)}</button>`
const domains = ()=>[...new Set(d.features.map(f=>f.domain))].sort()
function byDomain(){
 return domains().map((name,i)=>{
  const list=d.features.filter(f=>f.domain===name), n=list.filter(f=>f.drift_holm).length
  return `<button class="domain" data-domain="${i}"><span>${nice(name)}</span>${bar(n/list.length)}<b>${n} / ${list.length}</b> ›</button>`
 }).join('')
}
function models(){
 return table('Classifier|Held-out AUC|p-value|Signal',Object.entries(d.models).map(([m,[auc,p]])=>[modelNames[m],num(auc),pval(p),tag(p<d.alpha)]))+
 '<small>AUC near 0.5 means chance separation. Higher AUC means the model can distinguish the batches. Each one-sided test uses α = '+d.alpha+'.</small>'
}
function chooseSource(key){
 if(key==='custom'){render('New analysis');$('#custom').scrollIntoView({block:'center'});return}
 domain=''
 d=historyRuns.find(r=>r.key===key)
 render('Overview')
}
function provenance(){
 return d.key==='mimic'?`<div class="notice"><div><b>Real clinical records &middot; 100 deidentified patients</b><br>First recorded admission per patient. Groups use anchor years, not actual admission dates. Small cohorts and sparse categories limit inference. <a href="https://physionet.org/content/mimic-iv-demo/2.2/" target="_blank" rel="noopener">Johnson et al. &middot; PhysioNet 2.2</a> &middot; <a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL</a></div><button data-run="mimic">Run live</button></div>`:''
}
function overview(){
 const n=flagged().length, top=flagged()[0]
 const lead=top?`${link(top)}<p>${change(top)}</p>`:alarm()?'A classifier can distinguish the batches. No individual feature passed Holm. Inspect permutation importance.':'No individual feature or classifier crossed the significance threshold.'
 return `<div class="metrics">${metric('Batch verdict',verdict(),n?'Holm signal':alarm()?'Classifier only':'All four tests clear')}
 ${metric('Flagged features',n+' / '+d.features.length,'Holm · '+pct(n/d.features.length))}
 ${metric('Feature coverage',pct(d.features.length/d.eligible),d.features.length+' of '+d.eligible+' eligible columns')}
 ${metric('Analysis time',num(d.seconds,2)+' s',source())}</div>
 ${panel('What changed',esc(automaticSummary(d)),btn('Review report','Report'))}${chartCards()}<div class="pair">${panel('Drift by domain' ,byDomain()+'<small>Flagged / tested · select a domain to explore</small>')}
 ${panel(n?'Top drift drivers':'Feature evidence',n?flagged().slice(0,5).map(f=>`<div class="driver"><b>${f.rank}</b><div>${link(f)}<small>${change(f)}</small></div><small>PSI ${num(f.psi,2)}</small></div>`).join(''):lead,btn('All features →','Features'))}</div>
 ${d.log?truth():''}<details class="advanced"><summary>Technical details · classifier tests</summary>${models()}</details>`
}
function features(){
 return panel('Feature explorer',`<div class="tools"><input type="search" placeholder="Search name or code" aria-label="Search features" id="search">
 <select aria-label="Domain" id="domain"><option value="">All domains</option>${domains().map(x=>`<option value="${esc(x)}" ${domain===x?'selected':''}>${nice(x)}</option>`).join('')}</select>
 <select aria-label="Evidence" id="filter"><option value="">All features</option><option value="drift_holm">Holm flagged</option><option value="drift_bh">BH flagged</option><option value="missingness_drift">Missingness drift</option><option value="flag_importance">HGB flagged</option></select>
 <select id="sort" aria-label="Order"><option value="rank">By rank</option><option value="psi">Highest PSI</option><option value="importance_mean">Highest AUC drop</option></select></div>
 <div id="rows"></div><details><summary>How to read this table</summary>Holm controls family-wise error. BH controls false discovery rate. Both use α = ${d.alpha}. Rank puts Holm flags first, then larger population stability index (PSI), then stronger evidence. AUC drop measures the effect of permuting one variable in gradient boosting. Select any feature for distributions and missingness.</details>`,'<button data-save="csv">Export view ↓</button>')
}
function filtered(){
 const query=$('#search').value.toLowerCase(), filter=$('#filter').value, order=$('#sort').value
 return d.features.filter(f=>(!domain||f.domain===domain)&&(!filter||f[filter])&&(f.name+' '+f.feature).toLowerCase().includes(query)).sort((a,b)=>order==='rank'?a.rank-b.rank:b[order]-a[order])
}
function updateRows(){
 const list=filtered()
 $('#rows').innerHTML=`<small>${list.length} of ${d.features.length} features</small>`+(list.length?table('#|Feature|Reference → Current|PSI|Holm p|AUC drop|Holm',list.map(f=>[f.rank,link(f)+`<small>${nice(f.domain)}</small>`,change(f),num(f.psi),pval(f.p_holm),num(f.importance_mean,4),tag(f.drift_holm)])):'<p>No matches. Try another domain or clear the search.</p>')
}
function detail(f){
 const labels=f.labels||f.edges.slice(1).map((end,i)=>`[${num(f.edges[i],5)}, ${num(end,5)}${i===f.edges.length-2?']':')'}`)
 const shares=f.bins.map((bins,i)=>bins.map(n=>n/d.sizes[i]))
 $('#detail').innerHTML=`<small>${nice(f.domain)} · ${esc(f.feature)} · ${f.kind}</small><h2>${esc(f.name)}</h2><p>${change(f)}</p>
 ${table('Distribution|Reference|Current',labels.map((x,i)=>[esc(x),...shares.map((s,k)=>pct(s[i])+bar(s[i],k?'teal':''))]).concat([['Missing',pct(f.missing_ref),pct(f.missing_cur)]]))}
 <small>Shares of all profiles in each batch. ${f.edges?'Intervals include the left edge.':''}</small>
 ${table('Test|Raw p|Holm p|BH p',d.tests.filter(t=>t.feature===f.feature).map(t=>[t.test,pval(t.p_value),pval(t.p_holm),pval(t.p_bh)]))}
 <p>PSI ${num(f.psi)} · ${f.kind==='categorical'?'JS distance '+num(f.js_distance):'SMD '+num(f.smd)} · Permutation AUC drop ${num(f.importance_mean,5)} ± ${num(f.importance_std,5)}</p>`
 $('dialog').showModal()
}

function truth(){
 const truthSet=new Set(d.log.map(r=>r.feature)),tp=flagged().filter(f=>truthSet.has(f.feature)).length
 return panel('Injected features · Holm',`<p>Precision <b>${pct(flagged().length?tp/flagged().length:null)}</b> · Recall <b>${pct(truthSet.size?tp/truthSet.size:null)}</b> · ${tp} true positives · ${flagged().length-tp} false positives · ${truthSet.size-tp} false negatives</p>`+
 (d.log.length?table('Feature|Injection|Magnitude|Detected',d.log.map(r=>{const f=d.features.find(x=>x.feature===r.feature);return [link(f),nice(r.shift),pct(r.magnitude),tag(f.drift_holm)]})):'Null control · no changes injected.')+
 '<small>— means undefined. Dependency shuffling preserves marginal distributions. Check the classifiers for joint changes.</small>')
}
function validation(){
 return panel('Run a controlled shift',`<p>Draw two disjoint W1 samples. Change only the current batch, then compare the detections with known targets.</p>
 <form id="experiment" class="tools"><label>Shift<select name="shift">${['mixed',...study.shifts,'none'].map(x=>`<option value="${x}">${nice(x)}</option>`).join('')}</select></label>
 <label>Strength<select name="level"><option>1</option><option>2</option><option selected>3</option><option>4</option></select></label>
 <details><summary>Advanced settings</summary><label>Per batch<select name="n"><option>250</option><option>500</option><option selected>1000</option><option>2000</option></select></label>
 <label>Seed<input name="seed" required type="number" value="7" min="0" max="999999"></label></details><button class="primary">Run experiment</button></form>`)+
 (d.log?truth():'')
}
function setup(){
 return panel('PhysioNet &middot; MIMIC-IV Demo','<p>Explore 100 real deidentified profiles, grouped by anchor year. Includes admission type, length of stay, prescriptions and coded procedures.</p>','<button data-source="mimic">Explore real data</button>')+panel('Synthea comparisons' ,`<p>Recompute all four detectors and permutation importance using the same settings. Patients shared between windows are assigned to just one batch.</p>${['control','pandemic'].map((key,i)=>`<div class="row choice"><div><b>${titles[key]}</b><small>${windows[i]} → ${windows[i+1]}</small></div><button data-run="${key}">Run live →</button></div>`).join('')}`)+
 panel('Compare two CSV files',`<p>Use only synthetic or authorized deidentified profiles with matching columns, a unique patient_id per row and at least 30 patients per batch after separating shared IDs. UTF-8 · 16 MB combined · up to 15,000 rows each and 100 features.</p><form class="tools" id="custom"><label>Reference<input required type="file" accept=".csv" name="reference"></label><label>Current<input required type="file" accept=".csv" name="current"></label><button class="primary">Analyze files</button></form>
 <small>Sample profiles · ${['W1_2019_summer','W2_2019_autumn','W3_2020_spring'].map((x,i)=>`<a href="/sample/${x}">${windows[i]}</a>`).join(' · ')}</small><small>Files are processed in server memory.  Use dx_ and rx_ for binary codes.</small>`)
}
function render(next=page){
 clearPlots()
 page=next
 const active=page==='New analysis'||d.key==='custom'?'custom':d.key==='mimic'?'mimic':'pandemic'
 $('#sources').innerHTML=[['pandemic','Synthetic'],['mimic','Real data'],['custom','My CSV']].map(([key,name])=>`<button data-source="${key}" aria-pressed="${key===active}">${name}</button>`).join('')

 $('nav').innerHTML=Object.entries(pages).map(([name,id])=>`<button class="${page===name?'active':''}" data-go="${name}">${icon(id)}${name}</button>`).join('')
 $('#runs').innerHTML=historyRuns.map((r,i)=>`<option value="${i}" ${r===d?'selected':''}>${r.cached?'Real data':r.saved?'Synthetic':'Run '+(i-2)} · ${titles[r.key]} ${r.shift?nice(r.shift):''}${r.version===2?' · Re-analysis v2 (α '+r.alpha+')':''}${r.decisions?' · '+reviewState(r).status:''}</option>`).join('')
 const body={Overview:overview,Features:features,Validation:validation,Report:report,'New analysis':setup}[page]()
 $('article').innerHTML=`<h1>${page==='Overview'?'Drift overview':page}</h1>`+(['Validation','New analysis'].includes(page)?'':`<p class="subtitle">${title()} &nbsp; / &nbsp; ${batches().map((x,i)=>esc(x)+' ('+num(d.sizes[i])+')').join(' → ')}</p>`+provenance())+body
 if(page==='Features')updateRows()
 if(page==='Report'&&!d.agent&&!tasks.has(d)&&!errors.has(d)&&study.agents&&d.key!=='custom')reviewTask(d)
 drawPlots()
 window.scrollTo(0,0)
}
function serialize(kind){
 let content
 if(kind==='csv'){
  const cols=Object.keys(d.features[0]).filter(k=>!['bins','edges','labels'].includes(k))
  const quote=x=>'"'+String(x??'').replace(/^(?=\s*[=+@-])/,typeof x==='string'?"'":'').replaceAll('"','""')+'"'
  content=[cols.join(','),...(page==='Features'?filtered():d.features).map(f=>cols.map(k=>quote(f[k])).join(','))].join('\r\n')
 }else content=JSON.stringify({...d,review:reviewState(d).status,version:reviewState(d).revision,summary:summaryText(d)},null,2)
 return content
}
function save(kind){
 if(kind==='print')return reviewState(d).status==='Approved'&&window.print()
 const content=kind==="md"?d.markdown:serialize(kind)
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([content],{type:'text/plain;charset=utf-8'}))
 a.download='drift-'+d.key+'-v'+(d.version||1)+'.'+kind
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
async function get(path,params){
 const res=await fetch('/api/'+path,params)
 if(!res.headers.get('content-type')?.includes('json'))throw Error('Server unavailable or file too large. Check the server and CSV limits.')
 const data=await res.json()
 if(!res.ok)throw Error(data.error)
 return data
}
async function run(key,body=new FormData()){
 if(pending)return
 pending=true; $('#runs').disabled=true
 body.set('key',key)
 $('#message').textContent='Running statistical tests and three classifiers…'
 try{
  d=await get('run',{method:'POST',headers:{'X-Analyzer':'1'},body})
  inputs.set(d,body)
  historyRuns.push(d)
  domain=''
  $('#message').textContent=''
  render('Overview')
 }catch(e){$('#message').textContent=e.message}
 finally{pending=false; $('#runs').disabled=false}
}
document.onclick=e=>{
 const b=e.target.closest('button')
 if(!b||b.form||pending)return
 if(b.id==='close')return $('dialog').close()
 if(b.id==='about'){
  $('#detail').innerHTML='<h2>How it works</h2><p>01 &nbsp; Choose two cohorts</p>Open a Synthea or MIMIC-IV comparison, or upload two matching CSVs with one profile per patient. Use only synthetic or authorized deidentified data.<p>02 &nbsp; Inspect the evidence</p>Compare distributions, missing values and three classifiers. Select any feature in the drift map to inspect its tests.<p>03 &nbsp; Review and export</p>Report sends aggregate evidence to Gemini. Approve the findings, request one targeted investigation or close the report. Changes in inputs alone cannot establish that a predictive model has lost accuracy.'
  return $('dialog').showModal()
 }
 if(b.id==='home'&&!pending){
  document.body.classList.add('welcome')
  window.scrollTo(0,0)
  window.dispatchEvent(new Event('herochange'))
  return
 }
 if(b.dataset.start){
  if(!d){$('#startup').textContent='Loading cohort comparisons...';return}
  document.body.classList.remove('welcome')
  window.dispatchEvent(new Event('herochange'))
  if(b.dataset.start==='resume')return render('Overview')
  return chooseSource(b.dataset.start)
 }
 if(!d||pending)return
 $('#message').textContent=''
 const x=b.dataset
 if(x.source||b.id==='new')return chooseSource(x.source||'custom')
 if(x.go){domain='';render(x.go)}
 if(x.domain!=null){domain=domains()[x.domain];render('Features')}
 if(x.feature)detail(d.features.find(f=>f.rank==x.feature))
 if(x.agent){
  if(d.agent){
   const old=d
   const root=historyRuns.find(r=>old.version===2&&r.decisions?.[0]===old.decisions?.[0]&&r.key===old.key)||old
   d={...root,agent:undefined,decisions:undefined,version:1,markdown:undefined}
   if(inputs.has(old))inputs.set(d,inputs.get(old))
   historyRuns.push(d)
  }
  reviewTask(d)
 }
 if(x.save)save(x.save)
 if(x.run)run(x.run)
}
document.oninput=e=>{
 if(['search','domain','filter','sort'].includes(e.target.id)){domain=$('#domain').value;updateRows()}
 if(e.target.form?.id==='review'&&e.target.name!=='name')revisionControls(e.target)
 if(e.target.id==='measure')drawCurve()
 if(e.target.id==='mix')drawRing()
 if(e.target.id==='mapMode')drawMap()
}
$('#runs').onchange=e=>{d=historyRuns[e.target.value];domain='';render('Overview')}
document.onsubmit=e=>{
 e.preventDefault()
 const form=e.target, body=new FormData(form)
 if(form.id==='review'){
  reviewTask(d,Object.fromEntries(body))
 }else run(form.id,body)
}
Promise.all(['example/pandemic','example/control','studies','example/mimic'].map(x=>get(x))).then(([a,b,s,m])=>{
 study=s; historyRuns.push(a,b,m); d=a;$('#startup').textContent=''
}).catch(e=>$('#startup').textContent=e.message+' Reload to retry.')



