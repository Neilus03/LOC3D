const $ = id => document.getElementById(id)
const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d')
const info = {
  features: ['Features', 'Explore the representation', 'Colors show the first three principal components. Select a point for cosine similarity. Warmer colors mean more similar features.'],
  instances: ['Instances', 'Automatic segmentation', 'Each detected instance has a distinct color. Adjust confidence to filter the displayed queries. Export retains overlapping masks.'],
  interactive: ['Interactive', 'Select an object', 'Click inside the target, then add green foreground or red background points to refine its mask.']
}
let scene, mode, token, busy = false, result = {}, rgb = false, positive = true
let yaw, pitch, zoom, dx, dy, center, span, projected = [], ordered = [], drag
const tell = (s, error=false) => { $('status').textContent = s; $('status').classList.toggle('error', error) }

async function post(route, data, headers={}) {
  const res = await fetch('/'+route, { method:'POST', body:data, headers:{ 'X-LOC3D':token, ...headers } })
  if (!res.ok) throw Error((await res.json()).error || res.statusText)
  return route === 'export' ? res.blob() : res.json()
}
function state() {
  $('save').disabled = busy || !(result.pca || result.labels)
  $('undo').disabled = $('clear').disabled = busy || !result.clicks?.length
  $('rgb').disabled = busy || !(result.pca || result.labels)
  $('rgb').textContent = rgb ? 'Show prediction' : 'Show RGB'
  $('fixed').disabled = $('file').disabled = $('example').disabled = $('cut').querySelector('input').disabled = busy
  document.querySelectorAll('nav button').forEach(b => b.disabled = busy)
}
async function perform(work) {
  if (busy) return
  busy = true; state()
  try { await work() } catch (e) { tell(e.message, true) }
  finally { busy = false; state(); paint() }
}
async function infer(clicks=[], example=false) {
  if (mode === 'interactive' && !clicks.length && !example) {
    result = {}; rgb = false; tell('Waiting for a foreground click.'); return
  }
  tell('Computing on the local GPU…')
  result = await post('predict', JSON.stringify({mode, clicks, example, threshold:+document.querySelector('#cut input').value/100}))
  rgb = false
  const n = result.clicks.length
  tell(mode === 'features' ? (n ? 'Similarity to point ' + result.clicks[0].point_index : 'Feature PCA · 5 cm grid') :
      mode === 'instances' ? result.objects + ' visible instances' : n + (n === 1 ? ' click' : ' clicks') + ' · Green shows the selection.')
}
function choose(next) {
  mode=next; result={}; rgb=false; positive=true
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed', b.dataset.mode===mode))
  $('title').textContent=info[mode][1]; $('help').textContent=info[mode][2]
  $('id').textContent=scene.modes.find(m=>m.mode===mode).model
  $('cut').hidden=mode!=='instances'; $('sign').hidden=mode!=='interactive'
  $('tools').hidden=mode==='instances'; $('fixed').hidden=!scene.example
  $('fixed').textContent=mode==='features'?'Try query':'Try clicks'
  document.querySelectorAll('#sign button').forEach(b=>b.setAttribute('aria-pressed', b.dataset.sign==='1'))
  paint()
  return infer()
}
function setup(s) {
  scene=s
  $('scene').textContent=s.name; $('count').textContent=s.point_count.toLocaleString()+' points'
  const lo=[Infinity,Infinity,Infinity], hi=lo.map(v=>-v)
  for (const p of scene.points) for (let j=0;j<3;j++) { lo[j]=Math.min(lo[j],p[j]); hi[j]=Math.max(hi[j],p[j]) }
  center=hi.map((v,i)=>(v+lo[i])/2)
  span=Math.max(.01,...hi.map((v,i)=>v-lo[i]))
  home()
  return choose(mode || s.mode)
}
function home(){ yaw=-.34; pitch=.43; zoom=1; dx=dy=0; paint() }
function paint() {
  if(!scene) return
  const w=canvas.clientWidth, h=canvas.clientHeight, ratio=Math.min(devicePixelRatio,2)
  canvas.width=w*ratio;canvas.height=h*ratio;ctx.scale(ratio,ratio)
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch)
  const scale=zoom*Math.min(w*.76,h*.93)/span
  function map(p) {
    const x=p[0]-center[0], y=p[1]-center[1], z=p[2]-center[2], t=x*sy+y*cy
    return [w/2+dx+scale*(x*cy-y*sy), h*.49+dy+scale*(-t*sp-z*cp), t*cp-z*sp]
  }
  projected=scene.points.map(map)
  ordered=projected.map((_,i)=>i).sort((a,b)=>projected[b][2]-projected[a][2])
  const size=Math.max(1.9,Math.min(12,scale*.038))
  for (const i of ordered) {
    const [x,y]=projected[i]
    if (x<0 || y<0 || x>w || y>h) continue
    let color='rgb('+scene.colors[i]+')'
    if (!rgb) {
      if (result.similarity) {
        const v=Math.min(1,Math.max(0,(result.similarity[i]+.1)/1.1))
        color='hsl('+(228-222*v)+' 79% '+(39+17*Math.sin(v*Math.PI))+'%)'
      } else if (result.pca) color='rgb('+result.pca[i]+')'
      else if (result.labels) {
        const id=result.labels[i]
        color=id ? (mode==='interactive'?'#17ad79':'hsl('+(id*137.508%360)+' 65% 52%)') :
          'rgb('+scene.colors[i].map(v=>Math.round(130+v*.39))+')'
      }
    }
    ctx.fillStyle=color;ctx.fillRect(x-size/2,y-size/2,size,size)
  }
  for (const [i,p] of (result.markers||[]).entries()) {
    const [x,y]=map(p)
    ctx.fillStyle=result.clicks[i].positive===false?'#da3b31':'#006746'
    ctx.strokeStyle='white';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.fill();ctx.stroke()
    ctx.fillStyle='white';ctx.textAlign='center';ctx.font='bold 11px system-ui';ctx.fillText(i+1,x,y+4)
  }
}
canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId)
  drag={x:e.clientX,y:e.clientY,yaw,pitch,dx,dy}
}
let frame
function repaint(){ cancelAnimationFrame(frame);frame=requestAnimationFrame(paint) }
canvas.onpointermove=e=>{
  if (!drag) return
  const a=e.clientX-drag.x,b=e.clientY-drag.y
  if(e.shiftKey){ dx=drag.dx+a;dy=drag.dy+b }
  else { yaw=drag.yaw+a*.009;pitch=Math.min(1.5,Math.max(-1.5,drag.pitch+b*.009)) }
  repaint()
}
canvas.onpointercancel=()=>{drag=null}
canvas.onpointerup=e=>{
  if (!drag) return
  const moved=Math.hypot(drag.x-e.clientX,drag.y-e.clientY);drag=null
  if (moved>4 || mode==='instances' || busy) return
  const box=canvas.getBoundingClientRect()
  let selected, distance=13
  for(const i of ordered){
    const [x,y]=projected[i], d=Math.hypot(x+box.left-e.clientX,y+box.top-e.clientY)
    if(d<distance || (d<4 && distance<4)) {distance=d;selected=i}
  }
  if(selected===undefined){tell('Select a point in the scene.');return}
  const click={point_index:scene.point_ids[selected],positive}
  perform(()=>infer(mode==='features'?[click]:[...(result.clicks||[]),click]))
}
canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(12,Math.max(.25,zoom*Math.exp(-e.deltaY*.0015)));repaint()}
$('home').onclick=home
$('rgb').onclick=()=>{rgb=!rgb;paint();state()}
$('undo').onclick=()=>perform(()=>infer(result.clicks.slice(0,-1)))
$('clear').onclick=()=>perform(()=>infer())
$('fixed').onclick=()=>perform(()=>infer([],true))
$('example').onclick=()=>perform(async()=>setup(await post('room')))
$('file').onchange=e=>{
  const file=e.target.files[0]
  if (file) perform(async()=>setup(await post('upload',file,{'X-Name':file.name.replace(/[^a-zA-Z0-9_.-]/g,'_')})))
  e.target.value=''
}
$('save').onclick=()=>perform(async()=>{
  const url=URL.createObjectURL(await post('export')), link=document.createElement('a')
  link.href=url;link.download='loc3d-'+mode+'.npz';link.click();setTimeout(()=>URL.revokeObjectURL(url),2000)
})
document.querySelectorAll('#sign button').forEach(b=>b.onclick=()=>{
  positive=b.dataset.sign==='1'
  document.querySelectorAll('#sign button').forEach(el=>el.setAttribute('aria-pressed',el===b))
})
const slider=document.querySelector('#cut input')
slider.oninput=()=>document.querySelector('output').textContent=(+slider.value/100).toFixed(2)
slider.onchange=()=>perform(()=>infer())
new ResizeObserver(repaint).observe(canvas)
perform(async()=>{
  const data=await (await fetch('/scene')).json();token=data.token
  for (const {mode:m} of data.modes) {
    const b=document.createElement('button');b.textContent=info[m][0];b.dataset.mode=m
    b.onclick=()=>perform(()=>choose(m));document.querySelector('nav').append(b)
  }
  return setup(data)
})
