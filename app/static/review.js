function automaticSummary(run){
 const hits=run.features.filter(f=>f.drift_holm)
 const signals=Object.values(run.models).filter(([,p])=>p<run.alpha).length
 const first=hits[0]
 const lead=first?`The highest-ranked change was ${first.name} (${first.missingness_drift?'missing values':first.summary_kind} ${first.missingness_drift?pct(first.missing_ref):showValue(first,first.ref_summary)} → ${first.missingness_drift?pct(first.missing_cur):showValue(first,first.cur_summary)}).`:
 signals?'Check for changes in relationships between features.':'No statistically significant change was detected.'
 return `${hits.length} of ${run.features.length} features changed after Holm correction. ${signals} of 3 classifiers distinguished the cohorts at α = ${run.alpha}. ${lead}`
}

const inputs=new WeakMap(), handles=new WeakMap(), tasks=new WeakMap(), errors=new WeakMap()
const routes={
 threshold:'Verify significance',feature:'Inspect a feature',dependency:'Test a dependency',
 subgroup:'Compare subgroups',interpretation:'Revise interpretation'
}
const actions={approve:'Approve',revise:'Reject & re-analyze',close:'Reject & close'}
const revisionFocus={limits:'Explain limits on predictive accuracy',evidence:'Explain the evidence without causal claims',plain:'Use plain language'}
const groups={age_band:'Age group',insurance:'Insurance',gender:'Gender'}
function reviewState(run){
 const revision=run.version||1, history=run.decisions||[]
 return {revision,history,status:history.find(h=>h.revision===revision)?.status||'Pending review'}
}
function summaryText(run){return run.agent?.findings?.summary||''}
function tiles(name,items){
 return `<div class="reviewTiles">${Object.entries(items).map(([v,label])=>`<label><input required type="radio" name="${name}" value="${v}"><span>${esc(label)}</span></label>`).join('')}</div>`
}
function revisionControls(el){
 const form=el.form, spec=$('#spec'), params=$('#params'), preview=$('#plan')
 if(el.name==='choice'){
  spec.innerHTML=params.innerHTML=preview.innerHTML=''
  if(el.value==='revise'){
   const allowed={...routes}
   if(!d.agent.groups.length)delete allowed.subgroup
   if(d.features.length<2)delete allowed.dependency
   spec.innerHTML='<h3>What should Gemini investigate?</h3>'+tiles('kind',allowed)
  }else preview.textContent=el.value==='approve'?'Finalize this version and enable PDF export.':'Close this report permanently without another run.'
  return
 }
 const kind=form.elements.kind.value
 if(el.name==='kind'){
  preview.textContent=''
  const options={threshold:{bonferroni:'Bonferroni · α = 0.0125',strict:'Strict · α = 0.01'},interpretation:revisionFocus,
   subgroup:Object.fromEntries(d.agent.groups.map(g=>[g,groups[g]]))}
  params.innerHTML=options[kind]?tiles('target',options[kind]):`<label>Feature<select name="target" required><option value="">Choose a feature</option>${d.features.map(f=>`<option value="${esc(f.feature)}">${esc(f.name)} · ${esc(f.feature)}</option>`).join('')}</select></label>`
  return
 }
 const target=el.value
 const task={threshold:'Repeat the four detectors on the same cohorts and seed. Compare both verdicts.',
  subgroup:'Run Holm tests by group. Each group needs 200 profiles per cohort. Smaller groups are marked insufficient.',
  dependency:'Refit gradient boosting without the selected feature and compare held-out AUC.',
  feature:'Inspect missing values, test results and both distributions.',interpretation:revisionFocus[target]}
 preview.textContent=target?task[kind]+(kind==='threshold'?'':' Keep α = '+d.alpha+'.')+' Gemini will revise the summary and review the evidence.':''
}
function investigation(a){
 if(!a)return ''
 const evidence=a.actions.map(({tool,result:r})=>{
  if(tool==='subgroup_drift')return table('Group|Reference|Current|Holm flags',r.groups.map(g=>[esc(g.group),g.n_ref,g.n_cur,g.insufficient?'Insufficient data':g.n_drifted_holm]))
  if(tool==='c2st_without_feature')return table('Full AUC|Without feature|AUC drop',[[r.auc_full,r.auc_without,r.auc_drop]])
  if(tool==='get_feature_detail')return table('Test|Holm p|Missing · reference|Missing · current',[[esc(r.test),pval(r.p_holm),pct(r.missing_ref),pct(r.missing_cur)]])
  if(tool==='compare_distribution'){
   const f=d.features.find(f=>f.feature===a.target)
   let distribution=''
   if(r.shares)distribution=table('Category|Reference|Current',r.shares.map(x=>[esc(x.category),pct(x.ref_share),pct(x.cur_share)]))
   else if(r.ref)distribution=table('Statistic|Reference|Current',Object.keys(r.ref).map(k=>[esc(k),num(r.ref[k]),num(r.cur[k])]))
   else distribution=table('Statistic|Reference|Current',[['Prevalence',pct(r.ref_prevalence),pct(r.cur_prevalence)]])
   return `<p>${esc(f.name)} · ${change(f)}</p>`+distribution
  }
  if(tool==='core_analysis')return models()
  return '<p>'+esc(r.focus)+'</p>'
 }).join('')
 const prior=d.decisions[0]
 const resolution=a.coverage==='Insufficient data'?'Unable to investigate':a.coverage==='Partial'?'Partially addressed':
 d.agent.status==='approved_by_reviewer'&&!d.agent.issues.length?'Addressed · reviewer passed':'Review issues remain'
 return panel('What changed',`<p>${esc(a.instruction)}</p><p>${resolution} · α ${a.before} → ${a.after}</p>
 <small>${a.actions.map(x=>nice(x.tool)).join(' · ')}</small>${evidence}
 <details><summary>Previous Gemini summary</summary><p>${esc(prior.findings?.summary||'')}</p></details>`)
}
function reviewPanel(){
 const {status,revision,history}=reviewState(d)
 const rows=history.map(h=>[`v${h.revision}`,h.alpha,`${h.count}/${h.total} · ${h.verdict}`,esc(h.action),esc(h.name)+'<br>'+h.time,esc(h.reason)])
 if(status==='Pending review')rows.push(['v'+revision,d.alpha,flagged().length+'/'+d.features.length+' · '+verdict(),status,'—','—'])
 const allowed={}
 if(d.agent.status==='approved_by_reviewer'&&!d.agent.issues.length)allowed.approve=actions.approve
 if(revision===1)allowed.revise=actions.revise
 allowed.close=actions.close
 return panel('Human review',`<div class="reviewStatus" data-state="${status}">${status} · v${revision} · α = ${d.alpha}</div>
 ${table('Version|α|Holm · result|Decision|Reviewer · UTC|Request',rows)}
 ${status==='Pending review'?`<form id="review">
 <label>Reviewer<input name="name" required maxlength="80" autocomplete="off"></label>
 <p>${revision===1?'One targeted revision is available.':'Final review · no further revisions.'} ${allowed.approve?'':'Approval unavailable while reviewer checks are unresolved.'}</p>
 ${tiles('choice',allowed)}<div id="spec"></div><div id="params"></div><p id="plan" aria-live="polite"></p>
 <button class="primary">Confirm decision</button></form>`:''}
 <small class="sessionTip">Export before refreshing. Review sessions expire 30 minutes after each completed stage.</small>`)
}
function report(){
 if(tasks.has(d))return panel('Gemini · '+tasks.get(d),'<p role="status">Processing this comparison. You can explore other pages while Gemini works.</p>')
 if(errors.has(d)||!d.agent){
  const upload=d.key==='custom'
  const note=errors.get(d)||(!study.agents?'Gemini is required. Check app/.env, GOOGLE_API_KEY, installed dependencies and the local server.':'')
  return panel('Gemini report',`<p role="alert">${esc(note)}</p><p>Gemini receives aggregate statistics, labels, category values and tool results. API charges may apply.</p>
  ${upload?'<p>Only proceed if these data are deidentified and authorized for external processing.</p>':''}
  <button data-agent="start" class="primary">${d.agent?'Start new Gemini review (v1)':upload?'Authorize & generate with Gemini':'Retry with Gemini'}</button>`)
 }
 const {status,revision}=reviewState(d)
 const a=d.agent,f=a.findings
 return `<div class="tools actions">${status==='Approved'?'<button class="primary" data-save="print">Save approved PDF</button>':''}
 <button data-save="csv">Features CSV</button><button data-save="json">Evidence JSON</button>
 ${d.markdown?'<button data-save="md">Agent report ↓</button>':''}</div>`+
 panel('Gemini · '+nice(f.verdict||'unverified'),`<p>${esc(summaryText(d))}</p><small>Detector verdict · ${verdict()} · α ${d.alpha} · Input drift alone cannot establish predictive accuracy loss.</small>
 <p>Reviewer · ${nice(a.status)} · ${a.issues.length} open issues</p>
 ${a.issues.map(x=>`<p>${esc(x.code)} · ${esc(x.message)}</p>`).join('')}${(f.subgroup_notes||[]).map(x=>`<p>${esc(x)}</p>`).join('')}`,`<b>${status} · v${revision}</b>`)+
 investigation(a.investigation)+
 (f.drivers?.length?panel('Agent findings',f.drivers.map(x=>`<p><b>${esc(x.feature)}</b> · ${esc(x.explanation)}</p>`).join('')):'')+
 (d.log?truth():'')+panel('Flagged features by domain',byDomain())+reviewPanel()
}
const apiAgent=(path,data)=>get('agents/'+path,{method:'POST',headers:{'X-Analyzer':'1','Content-Type':'application/json'},body:JSON.stringify(data)})
async function reviewTask(run,fields){
 if(tasks.has(run))return
 const active=()=>page==='Report'&&d===run
 tasks.set(run,fields?'Processing decision':'Analyzing evidence')
 errors.delete(run)
 if(active())render('Report')
 let next=run
 try{
  let token
  if(!fields){
   const body=inputs.get(run)||new FormData()
   body.set('key',run.key)
   if(run.key==='custom')body.set('consent','yes')
   token=(await get('agents/start',{method:'POST',headers:{'X-Analyzer':'1'},body})).token
  }else{
   const revision=fields.choice==='revise'?{kind:fields.kind,target:fields.target}:undefined
   token=(await apiAgent('decision',{token:handles.get(run),version:run.version||1,choice:fields.choice,name:fields.name,revision})).token
  }
  let result
  do{
   await new Promise(resolve=>setTimeout(resolve,1200))
   result=await apiAgent('status',{token})
  }while(result.phase==='running')
  if(result.phase==='failed')throw Error(result.reason)
  const {statistics,...agent}=result
  if(fields){
   const h=result.history.at(-1)
   const record={name:h.reviewer_name,time:h.timestamp,action:actions[fields.choice],reason:h.comment,
    revision:run.version||1,alpha:run.alpha,status:fields.choice==='approve'?'Approved':'Rejected',
    count:run.features.filter(f=>f.drift_holm).length,total:run.features.length,verdict:detectorVerdict(run),findings:h.findings}
   run.decisions=[...(run.decisions||[]),record]
   if(fields.choice==='revise'){
    next={...run,version:2,saved:false,cached:false,decisions:[...run.decisions]}
    if(inputs.has(run))inputs.set(next,inputs.get(run))
    historyRuns.push(next)
   }
  }
  Object.assign(next,statistics,{agent})
  handles.set(next,token)
  if(result.done)next.markdown=await apiAgent('report',{token}).then(x=>x.report).catch(()=>null)
 }catch(e){errors.set(run,e.message)}
 finally{
  tasks.delete(run)
  if(active()){d=next;render('Report')}
  else if(!pending){
   if(next!==run)$('#runs').add(new Option('Re-analysis v2 · '+titles[next.key],String(historyRuns.indexOf(next))))
   $('#message').textContent=errors.get(run)||'Gemini · '+titles[run.key]+' · '+(next!==run?'v2 ready in the comparison selector':'Report updated')
  }
 }
}
