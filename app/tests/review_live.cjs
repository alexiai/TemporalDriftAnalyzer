// From app/, with dashboard.py running locally: node tests/review_live.cjs
const fs=require('node:fs')
const assert=require('node:assert/strict')
const code=['review','dashboard'].map(x=>fs.readFileSync('static/'+x+'.js','utf8')).join('\n').split('document.onclick=')[0]
const elements={}
const document={querySelector:key=>key==='#review'?null:(elements[key]??={})}
const localFetch=(path,params)=>fetch('http://127.0.0.1:8051'+path,params)
const test=new Function('document','fetch','assert',code+`
const clearPlots=()=>{},drawPlots=()=>{},window={scrollTo(){}}
return (async()=>{
 study=await get('studies')
 assert.ok(study.agents)
 d=await get('example/control')
 historyRuns.push(d)
 const initial=d
 render('Report')
 while(tasks.has(initial))await new Promise(r=>setTimeout(r,500))
 assert.ok(initial.agent,errors.get(initial))
 console.log("Gemini v1:",initial.agent.status)
 await reviewTask(initial,{choice:'revise',kind:'threshold',target:'bonferroni',name:'Test'})
 assert.equal(d.version,2,errors.get(initial))
 assert.equal(d.alpha,.0125)
 assert.equal(reviewState(initial).status,'Rejected')
 assert.ok(report().includes('What changed'))
 console.log("Gemini v2:",d.agent.status)
 const approve=d.agent.status==='approved_by_reviewer'
 await reviewTask(d,{choice:approve?'approve':'close',name:'Test'})
 assert.equal(JSON.parse(serialize('json')).decisions.length,2,errors.get(d))
 assert.ok(d.markdown.includes('Revision evidence'))
 assert.equal(report().includes('Save approved PDF'),approve)
 console.log('Gemini HTTP review passed')
})()`)
test(document,localFetch,assert).catch(e=>{console.error(e.message);process.exitCode=1})
