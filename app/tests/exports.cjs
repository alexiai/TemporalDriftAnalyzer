const fs = require('node:fs')
const assert = require('node:assert/strict')
const code = ['review','dashboard'].map(f=>fs.readFileSync('static/'+f+'.js','utf8')).join('\n').split('document.onclick=')[0]
const controls={'#spec':{},'#params':{},'#plan':{}}
const {load,serialize,reviewState,report,automaticSummary,revisionControls}=new Function('document',code+'\nreturn {load:r=>{study={agents:false};d=r;page="Report"},serialize,reviewState,report,automaticSummary,revisionControls}')({querySelector:k=>controls[k]})
const data = {alpha:.05,features:[{feature:'A, "B"',name:'=1+2',psi:0.25,bins:[1]}],models:{hgb:[.51,.3]},seconds:1}
load(data)
assert.equal(serialize('csv'), 'feature,name,psi\r\n"A, ""B""","\'=1+2","0.25"')
data.features[0].domain='other'
assert.ok(!report().includes('Confirm decision'))
data.agent={findings:{summary:'Gemini <text>',verdict:'no_drift'},groups:[],status:'approved_by_reviewer',issues:[]}
assert.ok(report().includes('Gemini &lt;text&gt;'))
assert.ok(!report().includes('data-save="print"'))
assert.ok(report().includes('Reject &amp; re-analyze'))
data.agent.groups=['age_band','gender']
data.features.push({...data.features[0],feature:'age_years',name:'Age'})
revisionControls({name:'choice',value:'revise'})
assert.ok(controls['#spec'].innerHTML.includes('Compare subgroups'))
for(const [kind,value,expected] of [['threshold','strict','four detectors'],['feature','age_years','missing values'],['dependency','age_years','AUC'],['subgroup','gender','200 profiles'],['interpretation','plain','plain language']]){
 const form={elements:{kind:{value:kind}}}
 revisionControls({name:'kind',form})
 assert.ok(controls['#params'].innerHTML.includes(value))
 revisionControls({name:'target',value,form})
 assert.ok(controls['#plan'].textContent.includes(expected))
}
data.decisions=[{revision:1,action:'Reject & re-analyze',status:'Rejected',reason:'Check <signal>'}]
assert.ok(report().includes('Check &lt;signal&gt;'))
data.version=2
data.alpha=.0125
assert.equal(reviewState(data).status,'Pending review')
assert.ok(automaticSummary(data).includes('0.0125'))
assert.ok(report().includes('Final review'))
data.decisions.push({revision:2,action:'Approve',status:'Approved'})
assert.ok(report().includes('data-save="print"'))
const result=JSON.parse(serialize('json'))
assert.equal(result.version,2)
assert.equal(result.review,'Approved')
assert.equal(result.decisions.length,2)
console.log('Exports and review transitions passed')
