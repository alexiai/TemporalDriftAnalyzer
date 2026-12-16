// Charts are derived exclusively from aggregate evidence returned by dashboard.py.
const installed = new Map()
const palette = ['#b59afa','#68ead1','#f6a0ad','#f4bd7a','#75baff','#e9ed99','#acc5c8']
const resizePlots = new ResizeObserver(items=>items.forEach(({target})=>installed.get(target)?.resize()))
function clearPlots(){
 for(const [el,plot] of installed){resizePlots.unobserve(el);plot.dispose()}
 installed.clear()
}
function mount(id,options,click){
 const node=document.getElementById(id)
 if(!node||!window.echarts)return
 let plot=installed.get(node)
 if(!plot){
  plot=echarts.init(node,'dark',{renderer:'svg'})
  resizePlots.observe(node)
  installed.set(node,plot)
 }
 plot.setOption({backgroundColor:'transparent',color:palette,textStyle:{fontFamily:'Segoe UI, sans-serif'},animationDuration:matchMedia('(prefers-reduced-motion: reduce)').matches?0:750,
  animationDurationUpdate:350,aria:{enabled:true},...options},true)
 plot.off('click')
 if(click)plot.on('click',click)
}
const tip={renderMode:'richText',confine:true,backgroundColor:'#12213c',borderWidth:0,textStyle:{color:'#fff',fontSize:12}}
const axis={axisLine:{show:false},axisTick:{show:false},splitLine:{lineStyle:{color:'#35383f',type:'dashed'}},axisLabel:{color:'#afb3c0'}}
function chartCards(){
 const first=d.key==='mimic'?'admission_type':d.features.some(f=>f.feature==='n_active_conditions')?'n_active_conditions':d.features[0].feature
 return `<div class="visuals"><section class="shape"><div class="row"><h2>Compare distributions</h2>
 <select id="measure" aria-label="Chart feature">${d.features.map(f=>`<option value="${f.rank}" ${f.feature===first?'selected':''}>${esc(f.name)}</option>`).join('')}</select></div>
 <div id="curve" class="plot"></div><div id="chartNote"></div></section>
 <section class="composition"><div class="row"><h2>Domain mix</h2><select aria-label="Domain measure" id="mix"><option>Tested</option><option>Flagged</option></select></div>
 <div class="plot" id="ring"></div><small>Select a segment to inspect the domain.</small></section></div>
 <section><div class="row"><h2>Drift map</h2><select id="mapMode" aria-label="Drift map view"><option>Feature tiles</option><option>Evidence scatter</option></select></div>
 <div id="map"></div><small id="mapNote"></small></section>`
}
function drawCurve(){
 const f=d.features.find(r=>r.rank==$('#measure').value)
 const line=f.kind==='numeric'&&f.quantiles
 const labels=line?Array.from({length:21},(_,i)=>i*5+'%'):f.labels
 const series=['Reference','Current'].map((name,k)=>({
  name,type:line?'line':'bar',data:line?f.quantiles[k]:f.bins[k].map(n=>+(100*n/d.sizes[k]).toFixed(2)),
  showSymbol:false,symbolSize:9,step:line?'middle':false,barMaxWidth:45,
  itemStyle:{borderRadius:[5,5,0,0]},lineStyle:{width:3},
  areaStyle:line?{color:new echarts.graphic.LinearGradient(0,0,0,1,[{offset:0,color:palette[k]+'66'},{offset:1,color:palette[k]+'03'}])}:undefined
 }))
 mount('curve',{legend:{left:4,top:2,icon:'roundRect',itemHeight:8,itemWidth:16},
  grid:{left:8,right:22,top:45,bottom:labels.length>5&&!line?52:20,containLabel:true},
  tooltip:{...tip,trigger:'axis',valueFormatter:v=>v==null?'—':num(v,3)+(line?'':'%')},
  xAxis:{...axis,type:'category',data:labels,boundaryGap:!line,splitLine:{show:false},axisLabel:line?{hideOverlap:true}:{width:Math.max(28,Math.min(96,(document.getElementById("curve").clientWidth-85)/Math.min(5,labels.length)-6)),interval:0,overflow:'truncate'}},
  yAxis:{...axis,type:'value',axisLabel:{formatter:line?'{value}':'{value}%'}},
  dataZoom:!line&&labels.length>5?[{type:'slider',height:18,bottom:6,endValue:4,showDetail:false}]:[],series},()=>detail(f))
 $('#chartNote').innerHTML=`<small>${line?'Percentile across observed values · 50% is the median':'Share of each cohort · hover for values'} · ${link(f)}</small>`
}
function openDomain(name){
 domain=name
 render('Features')
}
function drawRing(){
 const flaggedOnly=$('#mix').selectedIndex===1
 const list=flaggedOnly?flagged():d.features
 const data=domains().map((name,i)=>({name:nice(name),key:name,value:list.filter(f=>f.domain===name).length,itemStyle:{color:palette[i%palette.length]}})).filter(o=>o.value)
 mount('ring',{title:{text:String(list.length),subtext:flaggedOnly?'Holm flags':'features',left:'center',top:'28%',itemGap:2,textStyle:{fontSize:32,color:'#f6f7fa'}},
  tooltip:{...tip,formatter:'{b}   {c}  ({d}%)'},legend:{bottom:0,left:'center',type:'plain',icon:'circle',itemWidth:9,itemHeight:9,selectedMode:false},
  series:[{type:'pie',radius:['43%','63%'],center:['50%','39%'],label:{show:false},itemStyle:{borderColor:'#17191f',borderWidth:3,borderRadius:6},data}]},
  x=>openDomain(x.data.key))
}
function drawMap(){
 const map=$('#map'),tiles=$('#mapMode').selectedIndex===0
 if(tiles){
  const old=installed.get(map)
  if(old){resizePlots.unobserve(map);old.dispose();installed.delete(map)}
  map.className='tiles'
  map.innerHTML=domains().map((name,i)=>`<div><button class="link" data-domain="${i}">${nice(name)}</button><div class="cells">${d.features.filter(f=>f.domain===name).map(f=>`<button data-feature="${f.rank}" class="tile ${f.drift_holm?f.psi>.25?'hot':'mid':'cool'}" title="${esc(f.name)} · PSI ${num(f.psi)}" aria-label="${esc(f.name)} · rank ${f.rank}">${f.rank}</button>`).join('')}</div></div>`).join('')
  $('#mapNote').innerHTML='<b class="dot hot"></b> Holm + PSI above 0.25 &nbsp; <b class="dot mid"></b> Other Holm flags &nbsp; <b class="dot cool"></b> No Holm flag · select a rank for details'
 }else{
  map.className='plot'
  if(!installed.has(map))map.innerHTML=''
  mount('map',{grid:{top:34,left:50,right:35,bottom:45},xAxis:{...axis,name:'PSI',nameLocation:'middle',nameGap:25,type:'value'},
   yAxis:{...axis,name:'−log₁₀ p (Holm)',type:'value'},
   tooltip:{...tip,formatter:x=>x.data.name+'\nPSI '+num(x.value[0])+' · Holm p '+(x.data.f.p_holm<.001?'<0.001':num(x.data.f.p_holm))},
   series:[{type:'scatter',symbolSize:14,emphasis:{scale:1.55},data:d.features.map(f=>({name:f.name,f,value:[f.psi,-Math.log10(Math.max(1e-12,f.p_holm))],itemStyle:{color:f.drift_holm?'#fd9baf':'#6fe9d2'}})),
    markLine:{silent:true,symbol:'none',label:{formatter:'α '+d.alpha,position:'insideEndTop'},data:[{yAxis:-Math.log10(d.alpha)}]}}]},x=>detail(x.data.f))
  $('#mapNote').textContent='Each point is a feature. Higher points have stronger evidence, farther right means larger PSI. Evidence capped at 12. Overlapping features are individually accessible in tiles.'
 }
}
function drawPlots(){
 if(page==='Overview'){drawCurve();drawRing();drawMap()}
}
