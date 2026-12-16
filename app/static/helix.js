// Parametric twin tubes and transverse bonds, rotated about their common axis.
(()=>{
const canvas=document.querySelector('#dna'),pause=document.querySelector('#pause')
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
let angle=.36,playing=!reduced.matches,drag=null,frame=0,last=0,aspect=1
const tau=2*Math.PI,R=.204,pitch=1.14, tilt=.43
const gl=canvas.getContext('webgl',{alpha:true,antialias:true,premultipliedAlpha:false})
function renderer(){
 const program=gl.createProgram()
 function shader(type,source){
  const sh=gl.createShader(type)
  gl.shaderSource(sh,source)
  gl.compileShader(sh)
  if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh))
  gl.attachShader(program,sh)
 }
 shader(gl.VERTEX_SHADER,`
 attribute vec3 position,normal;
 uniform float angle,aspect;
 varying vec3 n,p;
 vec3 turn(vec3 v){
  float c=cos(angle),s=sin(angle);
  vec3 q=vec3(c*v.x-s*v.z,v.y,s*v.x+c*v.z);
  return vec3(.909*q.x+.417*q.y,-.417*q.x+.909*q.y,q.z);
 }
 void main(){
  n=turn(normal);p=turn(position);
  float zoom=min(1.,aspect*1.35);
  gl_Position=vec4(2.*p.x*zoom/aspect,2.*p.y*zoom,-p.z,1.-p.z*.48);
 }`)
 shader(gl.FRAGMENT_SHADER,`
 precision highp float;
 varying vec3 n,p;
 float band(float x,float w){return exp(-x*x/(w*w));}
 vec3 light(vec3 v){
  float a=v.x+.32*v.y+.15*sin(v.z*7.);
  float b=v.y-.38*v.z+.15*v.x;
  vec3 hue=.52+.48*cos(vec3(0.,2.1,4.2)+v.z*5.+v.y*3.+p.y*8.);
  vec3 col=vec3(.035,.044,.08)+.19*hue;
  col+=vec3(.76,.87,1.)*(band(a-.52,.11)+.85*band(a+.64,.04));
  col+=vec3(1.,.75,.65)*band(b-.4,.19)*.74;
  col+=vec3(.65,1.,1.)*band(b+.56,.045);
  col+=hue*band(a+.27,.15)*1.25;
  col+=vec3(1.)*(band(a-.22,.026)+band(b-.1,.029)*.74);
  return col;
 }
 void main(){
  vec3 N=normalize(n),V=normalize(vec3(0.,0.,2.08)-p);
  float f=clamp(dot(N,V),0.,1.);
  vec3 reflected=reflect(-V,N);
  vec3 refracted=refract(-V,N,.69);
  vec3 color=light(reflected)*(.44+.48*pow(1.-f,2.));
  color+=light(refracted*1.3+N*.28)*.34;
  color+=vec3(.95,.95,1.)*(.92*pow(1.-f,3.)+.39*band(f-.53,.032));
  color+=vec3(.69,.85,1.)*band(reflected.x+.15,.018);
  color*=.59+.56*smoothstep(-.19,.18,p.z);
  gl_FragColor=vec4(color,1.);
 }`)
 gl.linkProgram(program)
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program))
 gl.useProgram(program)
 const vertices=[],indices=[]
 function tube(steps,sides,point){
  const start=vertices.length/6
  for(let i=0;i<=steps;i++)for(let j=0;j<sides;j++){
   vertices.push(...point(i/steps,tau*j/sides))
   if(i===steps)continue
   const a=start+i*sides+j,b=start+i*sides+(j+1)%sides
   indices.push(a,b,a+sides,b,b+sides,a+sides)
  }
 }
 for(const sign of [-1,1])tube(330,40,(t,u)=>{
  const y=2*t-1,q=y*tau/pitch,c=sign*Math.cos(q),s=sign*Math.sin(q)
  const k=tau*R/pitch,l=Math.sqrt(1+k*k)
  const x=c*Math.cos(u)-s*Math.sin(u)/l,z=s*Math.cos(u)+c*Math.sin(u)/l,h=-k*Math.sin(u)/l
  return [R*c+.033*x,y+.033*h,R*s+.033*z,x,h,z]
 })
 for(let i=-16;i<=16;i++){
  const y=i*pitch/18,q=y*tau/pitch,c=Math.cos(q),s=Math.sin(q)
  tube(12,24,(t,u)=>{
   const r=.009+.006*Math.pow(2*t-1,8),a=(2*t-1)*R
   const x=-s*Math.cos(u),h=Math.sin(u),z=c*Math.cos(u)
   return [a*c+r*x,y+r*h,a*s+r*z,x,h,z]
  })
 }
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
 gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(vertices),gl.STATIC_DRAW)
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer())
 gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(indices),gl.STATIC_DRAW)
 for(const [attr,offset] of [['position',0],['normal',12]]){
  const id=gl.getAttribLocation(program,attr)
  gl.enableVertexAttribArray(id)
  gl.vertexAttribPointer(id,3,gl.FLOAT,false,24,offset)
 }
 gl.enable(gl.DEPTH_TEST)
 const phase=gl.getUniformLocation(program,'angle'),ratio=gl.getUniformLocation(program,'aspect')
 return ()=>{
  gl.viewport(0,0,canvas.width,canvas.height)
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
  gl.uniform1f(phase,angle);gl.uniform1f(ratio,aspect)
  gl.drawElements(gl.TRIANGLES,indices.length,gl.UNSIGNED_SHORT,0)
 }
}
// Software projection for machines without WebGL.
function software(){
 const ctx=canvas.getContext('2d')
 return ()=>{
  const w=canvas.width,h=canvas.height,scale=Math.min(h,w*1.35),lines=[]
  function pos(y,r){
   const q=angle+y*tau/pitch,x=r*Math.cos(q),z=r*Math.sin(q),k=scale/(1-z*.48)
   return [w/2+k*(x*Math.cos(tilt)+y*Math.sin(tilt)),h/2+k*(x*Math.sin(tilt)-y*Math.cos(tilt)),z,k]
  }
  ctx.clearRect(0,0,w,h)
  for(const sign of [-1,1])for(let i=-220;i<220;i++)lines.push([pos(i/260,R*sign),pos((i+1)/260,R*sign),.066])
  for(let i=-14;i<=14;i++)for(let j=-15;j<15;j++)lines.push([pos(i*pitch/18,j*R/15),pos(i*pitch/18,(j+1)*R/15),.019])
  lines.sort((a,b)=>a[0][2]-b[0][2])
  ctx.lineCap='round'
  for(const [[x,y,z,k],[a,b],size] of lines){
   const width=k*size,dx=a-x,dy=b-y,l=width/Math.hypot(dx,dy)/2
   const g=ctx.createLinearGradient(x-dy*l,y+dx*l,x+dy*l,y-dx*l)
   const hue=210+135*Math.sin(y/h*6+z*9)
   ;['#efffff','#91b9cf','#212035','hsl('+hue+',75%,74%)','#383142','#ffe2d8','#fff','#536886','#bffaf8'].forEach((v,i)=>g.addColorStop(i/8,v))
   ctx.globalAlpha=.72+z;ctx.strokeStyle=g;ctx.lineWidth=width
   ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke()
  }
 }
}
const draw=gl?renderer():software()
function tick(now){
 frame=0
 if(!canvas.clientWidth||document.hidden)return
 if(playing&&drag===null)angle+=Math.min(50,now-last)*.00031
 last=now;draw()
 if(playing&&drag===null)frame=requestAnimationFrame(tick)
}
function update(){
 cancelAnimationFrame(frame)
 pause.textContent=playing?'Ⅱ':'▶'
 pause.setAttribute('aria-label',playing?'Pause rotation':'Play rotation')
 if(!canvas.clientWidth)return
 const ratio=Math.min(devicePixelRatio,1.65)
 canvas.width=Math.round(canvas.clientWidth*ratio);canvas.height=Math.round(canvas.clientHeight*ratio)
 aspect=canvas.width/canvas.height;last=performance.now();tick(last)
}
pause.onclick=()=>{playing=!playing;update()}
canvas.onpointerdown=e=>{drag=e.clientX;canvas.setPointerCapture(e.pointerId)}
canvas.onpointermove=e=>{if(drag!==null){angle+=(e.clientX-drag)*.012;drag=e.clientX;draw()}}
canvas.onlostpointercapture=()=>{drag=null;update()}
window.addEventListener('herochange',update)
document.addEventListener('visibilitychange',update)
new ResizeObserver(update).observe(canvas)
update()
})()
