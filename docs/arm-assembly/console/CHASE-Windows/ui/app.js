const $=id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)]
const names=['Base','Shoulder','Elbow','Wrist flex','Wrist roll','Gripper','X axis','Y axis','Z axis']
const pairs=['AD','SW','RF','TG','QE','ZX','WS','AD','RF']
const paths=['M4 19h24v6H4z M10 18V9h12v9 M5 10Q16 -1 27 10l-6 -1','M5 27h22 M10 26V12a6 6 0 0 1 12 0v14 M14 12a2 2 0 1 0 4 0a2 2 0 1 0 -4 0','M4 25L12 9Q15 4 20 8L29 18L24 23L17 16L11 28Z M14 11h2','M5 27V13h9v14z M14 13L21 5L28 12L17 22 M6 9Q10 4 16 4','M5 13h22v8H5z M13 25C18 35 24 4 16 4Q13 4 12 9l-2 -4','M12 28v-8L4 13V4l6 7 6 3 6-3 6-7v9l-8 7v8Z']
let stableSince=null,streamReady=false
let actPress=null,actNote="",actLoading=false
let jointSpeed=22,cartSpeed=10
let s,seq=Date.now()*1000,selected=2,cart=false,held=null,fine=false,preview=null,saving=false,slot=0,last=0,req=0,seen=0,pending=false
let draw=()=>{}, fresh=()=>s && performance.now()-last<450, ready=()=>fresh()&&s.mode==='on'
const speed=()=>Number($('speed').value)
async function post(action,extra={},keepalive=false){
 const num=++req
 try{
  const r=await fetch('/api',{method:'POST',keepalive,headers:{'Content-Type':'application/json','X-Session':location.hash.slice(1)},body:JSON.stringify({action,seq:++seq,epoch:s?.epoch,speed:speed(),...extra})})
  if(!r.ok)throw Error()
  const data=await r.json()
  if(num<=seen)return
  seen=num
  if(!s && data.hw)$('speed').value=5
  s=data;last=performance.now()
  if(tab===2 && s.mode!=='off' && !s.offline){tab=0;document.body.classList.remove('compare');$('timeline').hidden=true;$('studio').hidden=true;$('scene').hidden=false;all('#tabs button').forEach((b,i)=>b.classList.toggle('active',i===0))}
  if(s.offline&&!offlineInit){offlineInit=true;document.body.classList.add('offline');all('#tabs button')[2].click()}
  if(held && held.epoch!==s.epoch)held=null
  if(s.mode!=='on'){held=null;preview=null;saving=false}
  render()
 }catch(err){if(!fresh())lost()}
}
let browserWarning=''
function lost(){
 stableSince=null;streamReady=false;actPress=null;$('trialGo').disabled=true
 if($('trialBox').open){$('trialText').textContent='Connection lost · Arm state unknown';showChanges(false)}
 all('#angles b').forEach(b=>b.textContent='—')
 if(!browserWarning||$('source').textContent!=='Offline')browserWarning=new Date().toLocaleTimeString()+' · Browser lost contact with local server'
 held=null;preview=null;saving=false
 $('source').textContent='Offline';$('message').textContent='Local server response overdue · Arm state unknown'
 $('torque').textContent='Torque unknown';$('message').className='bad'
 for(const id of ['left','right','apply','power','home','set'])$(id).disabled=true
}
function pulse(){
 if(s&&!fresh())lost()
 if(pending)return
 pending=true
 const a=held
 ;(a&&ready()&&document.hasFocus()&&!document.hidden?sendMoves():post(s?.job==='pose'?'pose_speed':undefined)).finally(()=>pending=false)
}
function halt(action='hold',cause='manual'){
 actPress=null
 held=null;preview=null;saving=false;fine=false
 if(action==='off')all('dialog[open]').forEach(x=>x.close())
 post(action,{cause},true)
 if(s)render()
}
function sendMoves(){
 return post('jog',{epoch:held.epoch,moves:held.keys.map(k=>[k.index,k.sign]),fine})
}
function release(code){
 if(!held?.keys.some(k=>k.code===code))return
 held.keys=held.keys.filter(k=>k.code!==code)
 if(!held.keys.length){held=null;post('release',{},true)}
 else if(ready()&&document.hasFocus()&&!document.hidden)sendMoves()
 else halt()
 render()
}
function start(index,sign,code){
 if(blockJog()||!ready()||preview||saving||s.job==='pose'||!document.hasFocus())return
 if(held){
  if(cart||index>=6||held.keys.some(k=>k.code===code))return
  const prior=held.keys.find(k=>k.index===index)
  if(prior){
   if(prior.sign!==sign)release(prior.code)
   return
  }
 }else{
  if(selected!==index)choose(index)
  if(selected!==index)return
  held={keys:[],epoch:s.epoch}
 }
 held.keys.push({index,sign,code})
 sendMoves();render()
}
function choose(i){
 if(held||preview||saving||s?.job)return
 const switching=cart!==(i>=6)
 if(switching){if(cart)cartSpeed=speed();else jointSpeed=speed()}
 selected=i;cart=i>=6
 $('speed').max=cart?30:90
 if(switching)$('speed').value=cart?cartSpeed:jointSpeed
 all('#mode button').forEach((b,k)=>b.classList.toggle('active',k===Number(cart)))
 $('options').replaceChildren()
 for(let j=cart?6:0;j<(cart?9:6);j++){
  const b=document.createElement('button')
  b.innerHTML='<svg viewBox="0 0 32 32"><path d="'+(paths[j]||'M5 16h22m-6-6 6 6-6 6')+'"/></svg><div><span>'+(cart?'XYZ':'0'+(j+1))+' · '+pairs[j].split('').join(' ')+'</span>'+names[j]+'</div>'
  b.classList.toggle('active',j===i)
  b.onclick=()=>choose(j);$('options').append(b)
 }
 if(s)render()
}
all('#mode button').forEach((b,i)=>b.onclick=()=>choose(i?6:2))
for(const [id,sign] of [['left',-1],['right',1]]){
 const b=$(id)
 b.oncontextmenu=e=>e.preventDefault()
 b.onpointerdown=e=>{
  if(e.button!==0||!e.isPrimary)return
  e.preventDefault();b.setPointerCapture(e.pointerId);fine=e.shiftKey;start(selected,sign,e.pointerId)
 }
 b.onpointerup=b.onpointercancel=b.onlostpointercapture=e=>release(e.pointerId)
}
$('hold').onclick=()=>halt()
$('stop').onclick=()=>halt('off','stop')
$('power').onclick=()=>s.hw?$('confirm').showModal():post('power')
$('yes').onclick=()=>{$('confirm').close();post('power')}
$('no').onclick=()=>$('confirm').close()
$('keys').onclick=()=>{halt();$('help').showModal()}
$('help').querySelector('button').onclick=()=>$('help').close()
$('diag').onclick=()=>$('drawer').hidden=!$('drawer').hidden
$('hide').onclick=()=>$('drawer').hidden=true
$('speed').oninput=()=>render()
$('list').innerHTML=[['1 – 6','Select joint'],['← / →','Hold to decrease / increase'],['↑ / ↓','Change speed'],['Shift','Jog at 20%'],['W + R','Combine joint keys · W increases shoulder, S decreases'],['A D · S W · R F','Base · Shoulder · Elbow'],['T G · Q E · Z X','Wrist flex · Roll · Gripper'],['Cartesian W S · A D · R F','X · Y · Z'],['Shift + 1 / 2 / 3','Preview preset'],['Space · Esc','Hold · Release torque']].map(([a,b])=>'<div><b>'+a+'</b>'+b+'</div>').join('')
function showPose(i){
 if(tab!==0)return
 if(!ready()||held||s.job)return
 if(saving&&i>=0){
  slot=i;saving=false;$('nameheading').textContent='Save preset '+(i+1)
  $('name').value=s.slots[i]?.name||'';$('naming').showModal();$('name').select()
 }else{
  const dest=i===-1?{name:'Power-on pose',p:s.home}:s.slots[i]
  if(dest?.p){if(cart)choose(2);preview={...dest,slot:i}}
 }
 render()
}
$('home').onclick=()=>showPose(-1)
$('set').onclick=()=>{saving=!saving;preview=null;render()}
all('[data-slot]').forEach((b,i)=>b.onclick=()=>showPose(i))
$('discard').onclick=()=>$('naming').close()
$('save').onclick=()=>{$('naming').close();post('save',{slot,name:$('name').value})}
$('cancel').onclick=()=>{preview=null;render()}
$('apply').onclick=()=>{
 if(!preview||!ready())return
 const i=preview.slot;preview=null;post(i<0?'home':'recall',{slot:i});render()
}
window.onkeydown=e=>{
 const k=e.code
 if(k==='Escape'){e.preventDefault();if(!e.repeat)halt('off','escape');return}
 if(k==='Space'&&$('trialBox').open){e.preventDefault();halt();return}
 if(e.target===$('task'))return
 if(e.target.closest('#studio') && ['SELECT','INPUT'].includes(e.target.tagName) && k!=='Space')return
 if(document.querySelector('dialog[open]')){
  if(k==='Enter'&&e.target===$('name'))$('save').click()
  return
 }
 if(tab===2){if(k==='Space'){e.preventDefault();if(!e.repeat)$('playback').click()}return}
 if(k==='Space'){e.preventDefault();if(!e.repeat)halt();return}
 if(e.ctrlKey||e.altKey||e.metaKey||!s)return
 if(e.key==='Shift'){fine=e.shiftKey;render();return}
 fine=e.shiftKey
 if(k.startsWith('Arrow'))e.preventDefault()
 if(k==='ArrowUp'||k==='ArrowDown'){$('speed').value=speed()+(k==='ArrowUp'?1:-1);render();return}
 if(e.repeat)return
 if(/^Digit[1-6]$/.test(k)){
  const i=Number(k.slice(-1))-1
  if((fine||saving)&&i<3)showPose(i)
  else choose(i)
 }
 if(k==='ArrowLeft'||k==='ArrowRight')start(selected,k==='ArrowLeft'?-1:1,k)
 if(k.startsWith('Key')){
  const c=k.slice(-1),i=pairs.findIndex((p,n)=>(cart?n>=6:n<6)&&p.includes(c))
  if(i>=0 && (!cart||s.xyz))start(i,pairs[i][0]===c?-1:1,k)
 }
}
window.onkeyup=e=>{fine=e.shiftKey;release(e.code)}
window.onblur=()=>halt('hold','focus')
document.onvisibilitychange=()=>{if(document.hidden)halt('hold','hidden')}
window.onpagehide=()=>halt('off','page')
const ticks=[]
for(let i=0;i<=60;i++){
 const a=(i*4.5-225)*Math.PI/180,x=Math.cos(a),y=Math.sin(a),r=i%5?78:73
 $('dial').insertAdjacentHTML('beforeend','<line x1="'+(90+x*r)+'" y1="'+(90+y*r)+'" x2="'+(90+x*85)+'" y2="'+(90+y*85)+'"/>')
 ticks.push($('dial').lastChild)
}
function render(){
 const i=selected,v=cart?s.tip[i-6]:s.p[i],f=cart?.5+v/1000:(v-s.lo[i])/(s.hi[i]-s.lo[i])
 renderTrial()
 $('source').textContent=s.offline?'Review only · use Start CHASE for hardware':s.hw?'USB · SO-101':'Simulation'
 $('source').className=s.hw?'':'warn'
 $('power').disabled=s.thermal||s.mode!=='off'||!!s.blocked.length
 $('power').textContent=s.thermal&&s.mode==='off'?'Thermal lock':({on:'Powered',off:'Power on',starting:'Starting…',fault:'Fault'})[s.mode]
 $('torque').textContent=(s.offline?'Motors · ':s.hw?'Torque ':'Sim · ')+s.mode.toUpperCase()
 $('message').textContent=s.mode==='fault'||s.thermal?s.msg:s.blocked.length?'Out of range · '+s.blocked.join(', '):s.msg
 all('#angles b').forEach((b,n)=>{
  b.textContent=s.mode==='fault'?'—':((s.p[n]-2048)*360/4096).toFixed(1)+'°'
  b.parentElement.classList.toggle('moving',!!held?.keys.some(k=>k.index===n))
 })
 const history=[...(s.history||[])].reverse()
 if(s.log_error)history.unshift(s.log_error)
 if(browserWarning)history.push(browserWarning)
 const log=history.join('\n')||'No events yet'
 if($('events').textContent!==log)$('events').textContent=log
 if(s.mode==='fault')$('source').textContent='Controller fault'
 $('message').className=s.thermal||s.blocked.length||s.mode==='fault'||/error|limit|fault|stalled|pacing/i.test(s.msg)?'warn':''
 if(tab!==2)$('coord').textContent=s.tip.map((n,j)=>'XYZ'[j]+' '+Math.round(n)).join('   ')+' mm'
 $('readout').textContent=cart?Math.round(v)+'':i===5?Math.round(f*100)+'%':((v-2048)*360/4096).toFixed(1)+'°'
 $('joint').textContent=names[i]+(cart?' · mm':'')
 ticks.forEach((l,j)=>l.setAttribute('stroke',j<=f*60?'#44e8da':'#455468'))
 const pose=!!preview||s.job==='pose'
 $('rate').textContent=+(speed()*(fine && !pose ? 0.2 : 1)).toFixed(1)+(cart&&!pose?' mm/s':'°/s')
 all('#options button').forEach((b,n)=>b.classList.toggle('active',held?held.keys.some(k=>k.index===n+(cart?6:0)):n===i-(cart?6:0)))
 const busy=!!held||!!s.job,lock=!ready()||busy
 $("apply").disabled=lock||!preview
 for(const id of ['left','right']){
  $(id).disabled=blockJog()||!ready()||s.job==='pose'||!!preview||saving||(cart&&!s.xyz)
  $(id).classList.toggle('down',held?.keys.find(k=>k.index===selected)?.sign===(id==='left'?-1:1))
 }
 $('holdtip').textContent=blockJog()?'Manual movement paused · Return to live control':cart&&!s.xyz?'XYZ locked · Check model alignment first':pose?'Pose · '+speed()+'°/s max · Check full path':held?.keys.length>1?held.keys.map(k=>names[k.index]+(k.sign>0?' +':' −')).join(' · '):fine?'Precision · 20% speed':'Hold to move · Release to hold'
 $('home').disabled=tab!==0||lock||saving||!s.home
 $('set').disabled=lock||tab!==0;$('set').classList.toggle('active',saving)
 $('savehint').textContent=saving?'Choose 1, 2 or 3 to save this pose':'Choose a saved pose to preview'
 all('[data-slot]').forEach((b,j)=>{
  b.textContent=(j+1)+(s.slots[j]?' · '+s.slots[j].name:'')
  b.disabled=tab!==0||lock||(!saving&&!s.slots[j]);b.classList.toggle('active',preview?.slot===j)
 })
 $('preview').hidden=!preview
 $('prtitle').textContent=preview?.name||''
 if(!$('drawer').hidden)$('table').innerHTML='<table><tr>'+['Joint','Actual','Goal','Limits','V','°C','Load','Current'].map(x=>'<th>'+x+'</th>').join('')+'</tr>'+s.stat.map((m,j)=>'<tr class="'+(m.temp>=60||Math.abs(s.cmd[j]-s.p[j])>60?'warn':'')+'">'+[names[j],s.p[j],Math.round(s.cmd[j]),s.lo[j]+'–'+s.hi[j],...(s.hw?[m.volts,m.temp,m.load+'%',m.current]:Array(4).fill('—'))].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'
 draw()
}
let tab=0,report=null,idx=0,activeRun='',busyCompare=false,reviewPlaying=false,slow=false,nextAt=0,revision=0,offlineInit=false,camReset=()=>{},liveGuess=null
choose(2);pulse();setInterval(pulse,65)

async function setup3D(){
 const [T,{OrbitControls},model,bin]=await Promise.all([import('./three.js'),import('./orbit.js'),fetch('model.json').then(r=>r.json()),fetch('parts.bin').then(r=>r.arrayBuffer())])
 const box=$('canvas'),scene=new T.Scene(),camera=new T.PerspectiveCamera(34,1,.005,8)
 const renderer=new T.WebGLRenderer({antialias:true,alpha:true})
 renderer.setPixelRatio(Math.min(2,devicePixelRatio));box.append(renderer.domElement)
 camera.up.set(0,0,1)
 const orbit=new OrbitControls(camera,renderer.domElement)
 orbit.minDistance=.18;orbit.maxDistance=2
 const grid=new T.GridHelper(2,50,0x7296ad,0x55718b)
 grid.rotation.x=Math.PI/2;grid.position.z=-.004;grid.material.transparent=true;grid.material.opacity=.31
 scene.add(grid,new T.HemisphereLight(0xe2f1ff,0x7087a2,1.65))
 for(const [x,y,z,c,p] of [[-1,2,3,0xfff2dd,2.2],[2,-2,1,0xb9ecff,2.4],[-2,-2,0,0x99bbff,1]]){
  const light=new T.DirectionalLight(c,p);light.position.set(x,y,z);scene.add(light)
 }
 const tex=document.createElement('canvas');tex.width=tex.height=128
 const ctx=tex.getContext('2d'),gradient=ctx.createRadialGradient(64,64,4,64,64,64)
 gradient.addColorStop(0,'#010611');gradient.addColorStop(1,'#01061100');ctx.fillStyle=gradient;ctx.fillRect(0,0,128,128)
 const shadow=new T.Mesh(new T.PlaneGeometry(.3,.23),new T.MeshBasicMaterial({map:new T.CanvasTexture(tex),transparent:true,depthWrite:false}))
 shadow.position.z=-.003;scene.add(shadow)
 const parts=[],axes=[],geos=new Map()
 function place(m,a){m.position.set(...a.slice(0,3));m.rotation.set(...a.slice(3),'ZYX')}
 function assemble(ghost){
  const links=[]
  model.forEach((d,i)=>{
   const pivot=new T.Group(),rot=new T.Group()
   place(pivot,d.origin);(links[d.parent]||scene).add(pivot);pivot.add(rot);links.push(rot)
   if(!ghost)axes.push(pivot)
   for(const p of d.parts){
    if(!geos.has(p)){
     const g=new T.BufferGeometry()
     g.setAttribute('position',new T.BufferAttribute(new Float32Array(bin,p.offset,3*p.vertices),3))
     g.setIndex(new T.BufferAttribute(new Uint32Array(bin,p.offset+12*p.vertices,p.count),1))
     g.computeVertexNormals();geos.set(p,g)
    }
    const mat=ghost?new T.MeshBasicMaterial({color:0x36ffeb,transparent:true,opacity:.21,depthWrite:false}):new T.MeshStandardMaterial({color:p.metal?0x192331:0xe0e1dd,roughness:.55,metalness:p.metal?.42:.09})
    const m=new T.Mesh(geos.get(p),mat);place(m,p.origin);rot.add(m)
    if(!ghost){m.userData.id=Math.max(0,i-1);parts.push(m)}
   }
  })
  return links
 }
 const arm=assemble(false),ghost=assemble(true)
 const ring=new T.Mesh(new T.TorusGeometry(.043,.0018,10,80,Math.PI*1.65),new T.MeshBasicMaterial({color:0x40ffee,transparent:true,opacity:.95,depthTest:false}))
 ring.renderOrder=4
 function paint(){
  if(!s)return
  const sample=tab===2?report?.frames[idx]:null
  const ref=sample?.goal||s.p, pred=tab===2?(sample?.pred||liveGuess):preview?.p
  arm[0].visible=tab!==2||!!sample||!!liveGuess
  for(let i=1;i<=6;i++){
   arm[i].rotation.z=(ref[i-1]-2048)*Math.PI/2048
   if(pred)ghost[i].rotation.z=(pred[i-1]-2048)*Math.PI/2048
  }
  ghost[0].visible=!!pred
  ring.visible=tab!==2
  const origin=axes[cart?7:selected+1]
  if(ring.parent!==origin)origin.add(ring)
  ring.rotation.z=cart?0:arm[selected+1].rotation.z
  for(const m of parts)m.material.emissive.setHex(tab!==2&&m.userData.id===selected?0x064b4b:0)
  renderer.render(scene,camera)
  const v=origin.getWorldPosition(new T.Vector3()).project(camera)
  $('call').hidden=Math.abs(v.x)>.75||Math.abs(v.y)>.8||v.z>1
  $('call').style.left=(box.clientWidth*(1+v.x)/2+23)+'px'
  $('call').style.top=(box.clientHeight*(1-v.y)/2-49)+'px'
  $('call').textContent=cart?'Tool':names[selected]
 }
 let prev=''
 draw=()=>{
  const signature=tab===2?[tab,revision,idx,liveGuess].join():[tab,...s.p,selected,preview?.slot].join()
  if(prev!==signature){prev=signature;paint()}
 }
 function view(i){
  orbit.target.set(.13,0,.135)
  if(tab===2&&report){
   const bounds=new T.Box3()
   for(const f of report.frames){
    for(const [links,values] of [[arm,f.goal],[ghost,f.pred]]){
     for(let j=1;j<=6;j++)links[j].rotation.z=(values[j-1]-2048)*Math.PI/2048
     scene.updateMatrixWorld(true)
     for(const l of links)bounds.expandByPoint(l.getWorldPosition(new T.Vector3()))
    }
   }
   bounds.getCenter(orbit.target)
   camera.zoom=Math.min(1.15,.34/(bounds.getBoundingSphere(new T.Sphere()).radius+.10))
  }else camera.zoom=1
  camera.updateProjectionMatrix()
  camera.position.set(...[[.32,.76,.2],[0,.83,0],[.83,0,0],[0,.0001,.83]][i]).add(orbit.target)
  orbit.update();paint()
  all('#views button').forEach((b,j)=>b.classList.toggle('active',i===j))
 }
 function resize(){
  camera.aspect=box.clientWidth/box.clientHeight;camera.updateProjectionMatrix()
  renderer.setSize(box.clientWidth,box.clientHeight,false);paint()
 }
 new ResizeObserver(resize).observe(box)
 orbit.addEventListener('change',paint)
 all('#views button').forEach((b,i)=>b.onclick=()=>view(i))
 $('reset').onclick=box.ondblclick=()=>view(0)
 for(const id of ['plus','minus'])$(id).onclick=()=>{
  camera.position.sub(orbit.target).multiplyScalar(id==='plus'?.84:1.19).add(orbit.target);orbit.update()
 }
 let down
 box.onpointerdown=e=>down=[e.clientX,e.clientY]
 box.onpointerup=e=>{
  if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return
  const r=box.getBoundingClientRect(),ray=new T.Raycaster()
  ray.setFromCamera(new T.Vector2((e.clientX-r.left)*2/r.width-1,1-(e.clientY-r.top)*2/r.height),camera)
  const hit=ray.intersectObjects(parts,false)[0]
  if(hit&&tab!==2)choose(hit.object.userData.id)
 }
 camReset=()=>view(0);resize();view(0)
}
setup3D().catch(err=>{console.error(err);$('hint').textContent='3D unavailable · Use a WebGL 2 browser';$('call').hidden=true})

let info,playing=false,take=null,frame=0,imgBusy=false,loading=false,lastImage='',stamp='',modelStamp='',lastPlay=0,flash='',until=0
const format=m=>m.task+' · '+m.seconds+'s'
function tell(msg){flash=msg;until=performance.now()+5000}
async function api(studio,data={}){
 const r=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Session':location.hash.slice(1)},body:JSON.stringify({studio,...data})})
 if(!r.ok)throw Error('Connection unavailable')
 return studio==='picture'?r.blob():r.json()
}
function live(){take=null;playing=false;frame=0;$('library').value='';$('scrub').value=0}
function blockJog(){return tab===2 || (tab===1 && (!!take||!!info?.review||!info?.fresh))}
function inspect(m){if(held||s?.job)halt();playing=false;take=m;frame=0;$('scrub').max=m.count-1;$('scrub').value=0}
async function action(a){
 if(loading&&a==='status')return
 const id=++requestId
 loading=true
 try{
  const d=await api(a,{task:$('task').value,steps:$('steps').value,model:$('models').value})
  if(id!==requestId)return
  if(d.error){tell(d.error);return}
  if(!info)$('task').value=d.task
  if(!d.fresh && held && tab===1)halt('hold','video')
  if(d.review && d.review.id!==info?.review?.id)inspect(d.review)
  if(!d.review&&info?.review||d.recording||a==='shadow')live()
  info=d;refresh();if(tab===2)syncReport(d)
 }catch(e){tell(String(e))}finally{if(id===requestId)loading=false}
}
let requestId=0
function refresh(){
 const d=info;if(!d||!s)return
 const rev=d.review,r=d.recording,w=d.working,off=s.mode==='off'
 const items=d.takes.filter(m=>m.task===$('task').value.trim())
 if(tab!==2)$('feed').textContent=d.camera
 if(tab!==2)$('counter').textContent=r?d.seconds.toFixed(1)+'s · '+d.frames+' frames':items.length+' takes · current task'
 $('badge').className=r?'rec':''
 if(tab!==2)$('badge').textContent=take?'REPLAY · '+(frame+1)+' / '+take.count:r?'● REC':d.fresh?'LIVE':'NO SIGNAL'
 $('note').textContent=d.note+(rev?' · '+rev.seconds+'s · '+rev.fps+' fps · '+rev.max_skew_ms+' ms max skew':'')
 $('note').className=rev?.error?'warn':''
 $('record').textContent=r?'End take':'● Record'
 $('record').className=r?'red':'bright'
 $('record').disabled=!r&&(!!rev||w||!ready()||!d.fresh||!!s.job||!!take)
 $('task').disabled=r||!!rev||w
 $('accept').disabled=!rev||!!rev.error||d.busy
 $('discardTake').disabled=!rev||d.busy
 $('replay').textContent=playing?'Pause':'▶ Replay'
 $('replay').disabled=(!take&&!rev)||r
 $('goLive').disabled=!take
 $('scrub').disabled=!take
 $('library').disabled=r||!!rev
 $('train').disabled=w||!off||!!rev||items.length<2
 $('endJob').disabled=$('endShadow').disabled=!w
 $('predict').disabled=w||!off||!d.fresh||!d.models.length||!!rev
 $('progress').textContent=w?d.progress:(d.progress==='Idle'?'':d.progress+' · ')+(!off?'Training and prediction require torque off. Support the arm before Stop.':tab===1&&items.length<2?'Save at least two takes for this task.':'')
 $('feedback').textContent=performance.now()<until?flash:''
 $('guess').textContent=d.prediction?d.prediction.map((v,k)=>names[k]+' '+v).join('   ·   '):'No live prediction · preview only'
 if(stamp!==String(d.takes.length)){
  stamp=String(d.takes.length)
  $('library').replaceChildren(new Option('Saved takes ('+stamp+')',''))
  for(const m of [...d.takes].reverse())$('library').add(new Option(format(m)+' · '+m.id.slice(14,20),m.id))
 }
 if(modelStamp!==JSON.stringify(d.models)){
  modelStamp=JSON.stringify(d.models);$('models').replaceChildren()
  for(const name of d.models)$('models').add(new Option(name,name))
  if(!d.models.length)$('models').add(new Option('No trained model',''))
 }
}
all('#tabs button').forEach((b,i)=>b.onclick=()=>{
 if(held||s?.job||info?.recording||info?.review||preview||saving){tell('Finish movement or review first');return}
 if(i===2 && s?.mode!=="off") {alert("Support the arm and switch torque off before opening review.");return}
 activeRun=""
 tab=i;live();reviewPlaying=false;document.body.classList.toggle('compare',i===2)
 $('timeline').hidden=i!==2;$('scene').hidden=i===1
 $('sceneTitle').textContent=i===2?'Recorded target':'Live view'
 $('coord').textContent=i===2?'ACT prediction':''
 $('hint').textContent=i===2?'White · recorded     /     Teal · model     /     Drag to orbit':'Drag to orbit · Pinch to zoom · Click a joint'
 if(i===2||i===0)requestAnimationFrame(camReset)
 $('studio').hidden=i===0
 $('training').hidden=i!==1;$('shadow').hidden=i!==2
 all('#tabs button').forEach((x,k)=>x.classList.toggle('active',k===i))
 if(s)render()
 if(i)action('status')
})
$('task').onfocus=()=>halt()
$('record').onclick=()=>action(info?.recording?'finish':'record')
$('accept').onclick=()=>action('accept')
$('discardTake').onclick=()=>action('discard')
$('train').onclick=()=>action('train')
$('predict').onclick=()=>{resetReport();action('shadow')}
$('endJob').onclick=$('endShadow').onclick=()=>action('cancelJob')
$('library').onchange=()=>{const m=info.takes.find(x=>x.id===$('library').value);if(m){inspect(m);$('task').value=m.task}else live()}
$('goLive').onclick=live
$('scrub').oninput=()=>{playing=false;frame=Number($('scrub').value)}
$('replay').onclick=()=>{if(!take&&info.review)inspect(info.review);playing=!playing;if(frame>=take.count-1)frame=0;lastPlay=performance.now()-frame*1000/take.fps}
setInterval(()=>{if(tab||info?.working)action('status')},250)
setInterval(async()=>{
 if((tab===2&&!info?.prediction)||!tab||imgBusy||!info||document.hidden)return
 imgBusy=true
 try{
  if(take&&playing){
   frame=Math.min(take.count-1,Math.floor((performance.now()-lastPlay)*take.fps/1000))
   if(frame===take.count-1)playing=false
   $('scrub').value=frame
  }
  const t=take
  const blob=await api('picture',t?{take:t.id===info.review?.id?'review':t.id,i:frame}:{})
  if(t!==take||tab===2&&!info?.prediction)return
  if(!blob.size){$('video').removeAttribute('src');return}
  const url=URL.createObjectURL(blob)
  $('video').src=url
  if(lastImage)URL.revokeObjectURL(lastImage)
  lastImage=url
 }catch(e){tell('Video unavailable')}finally{imgBusy=false}
},75)

const avg=a=>a.reduce((x,y)=>x+y,0)/a.length
const errs=(f,key='pred')=>f.goal.map((v,k)=>Math.abs(v-f[key][k])*360/4096)
let readToken=0,drawing=false
function resetReport(){
 report=null;liveGuess=null;reviewPlaying=false;idx=0;revision++;readToken++
 $('video').removeAttribute('src')
 $('summary').textContent='Compare the model with your demonstration'
 $('detail').textContent='Analyze the take set aside during training. No motor commands are sent.'
 $('trace').disabled=true; $('errors').replaceChildren();$('plot').getContext('2d').clearRect(0,0,1500,90);$('clock').textContent='–'
 $('reviewTitle').textContent='Held-out demonstration'
 $('video').alt='Choose Analyze take to load the recording';$('feed').textContent='Recorded RGB';$('counter').textContent='';$('badge').textContent='REVIEW'
 for(const id of ['worst','playback','slow'])$(id).disabled=true
 draw()
}
function syncReport(d){
 const name=$('models').value
 $('models').disabled=d.working
 $('compare').disabled=!name||d.working||s.mode!=='off'
 $('rangeHistory').textContent=d.working&&d.lastRange?'Last rejected target · '+d.lastRange:''
 if(d.prediction){
  liveGuess=d.prediction;$('feed').textContent='Live prediction';$('badge').textContent='LIVE'
  $('sceneTitle').textContent='Measured pose';$('coord').textContent='ACT prediction';draw()
 }
 if(d.working){busyCompare=true;return}
 if(name!==activeRun||busyCompare){
  busyCompare=false;activeRun=name;resetReport()
  if(name)loadReport(name)
 }
}
async function loadReport(name){
 const n=revision
 try{
  const d=await api('report',{model:name})
  if(n!==revision||!d.frames?.length||tab!==2)return
  report=d;revision++
  $('sceneTitle').textContent='Recorded target';$('coord').textContent='ACT prediction'
  $('reviewTitle').textContent=d.task+' · '+d.steps+' training steps'
  $('feed').textContent='Held-out recording';$('counter').textContent=d.take.slice(5,20)
  const a=avg(d.frames.map(f=>avg(errs(f)))),b=avg(d.frames.map(f=>avg(errs(f,'hold'))))
  $('summary').textContent=(a<b?'ACT was closer':'Holding still was as close or closer')+'   ·   ACT '+a.toFixed(1)+'°   /   Hold '+b.toFixed(1)+'°'
  const ranges=names.slice(0,6).map((_,j)=>span(d.frames,'goal',j))
  $('trace').value=String(ranges.indexOf(Math.max(...ranges)))
  $('trace').disabled=false
  for(const id of ['worst','playback','slow'])$(id).disabled=false
  camReset();seek(0)
 }catch(e){tell('Could not load comparison')}
}
function span(fs,key,j){
 const v=fs.map(f=>f[key][j])
 return (Math.max(...v)-Math.min(...v))*360/4096
}
$('trace').onchange=()=>{if(report)paintChart()}
function paintChart(){
 const fs=report.frames,y=fs.map(f=>avg(errs(f))),max=Math.max(.01,...y)
 const ctx=$('plot').getContext('2d'),dx=1500/fs.length
 ctx.clearRect(0,0,1500,90)
 const joint=Number($('trace').value)
 if(joint>=0){
  const recorded=span(fs,'goal',joint),model=span(fs,'pred',joint)
  $('detail').textContent=names[joint]+' travel · White '+recorded.toFixed(1)+'° recorded · Teal '+model.toFixed(1)+'° ACT'+(recorded>=10&&model<recorded*.1?' · Model barely moved':'')
  const values=fs.flatMap(f=>[f.goal[joint],f.pred[joint]])
  const lo=Math.min(...values),hi=Math.max(...values),mid=(lo+hi)/2,range=Math.max(hi-lo,114)
  for(const [key,color] of [['goal','#f2f6ff'],['pred','#44e8da']]){
   ctx.strokeStyle=color;ctx.lineWidth=3;ctx.beginPath()
   fs.forEach((f,j)=>ctx.lineTo((j+.5)*dx,45-75*(f[key][joint]-mid)/range))
   ctx.stroke()
  }
  ctx.fillStyle='#ffab6c';ctx.fillRect((idx+.5)*dx-2,0,4,90)
  return
 }
 $('detail').textContent='Mean absolute joint error, 0.48 s ahead. Taller bars show larger misses.'
 y.forEach((v,k)=>{
  const h=Math.max(2,78*v/max)
  ctx.fillStyle=v>max*.8?'#ff9569':'#4090ac';ctx.fillRect(k*dx,87-h,Math.max(1,dx-.8),h)
 })
 ctx.fillStyle='#fff';ctx.fillRect(idx*dx,0,4,90)
}
async function seek(i){
 if(!report)return
 const n=++readToken,r=report,f=r.frames[i]
 try{
  const blob=await api('picture',{take:r.take,i:f.i})
  if(n!==readToken||r!==report||tab!==2||!blob.size)return
  const url=URL.createObjectURL(blob)
  $('video').src=url;if(lastImage)URL.revokeObjectURL(lastImage);lastImage=url
  idx=i;paintChart();draw()
  $('clock').textContent=f.t.toFixed(1)+' / '+r.frames.at(-1).t.toFixed(1)+' s'
  $('badge').textContent='REPLAY · '+(f.i+1)
  $('errors').replaceChildren(...errs(f).map((v,j)=>{
   const box=document.createElement('div')
   box.innerHTML=names[j]+'<b>'+v.toFixed(1)+'°</b>'
   box.style.borderImage='linear-gradient(to right,#ff9760 '+Math.min(100,v/30*100)+'%,#334354 0) 1'
   box.onclick=()=>{$('trace').value=String(j);paintChart()}
   box.title='Recorded goal '+f.goal[j]+' · ACT '+Math.round(f.pred[j])+' · Encoder '+f.actual[j]
   return box
  }))
 }catch(e){reviewPlaying=false;tell('Frame unavailable')}
}
$('models').onchange=()=>{activeRun='';resetReport();syncReport(info)}
$('compare').onclick=()=>{resetReport();busyCompare=true;action('compare')}
$('worst').onclick=()=>{
 if(!report)return
 reviewPlaying=false
 const j=Number($('trace').value)
 const y=report.frames.map(f=>j<0?avg(errs(f)):errs(f)[j])
 seek(y.indexOf(Math.max(...y)))
}
function scrubPlot(e){
 if(!report)return
 reviewPlaying=false
 const b=$('plot').getBoundingClientRect()
 seek(Math.max(0,Math.min(report.frames.length-1,Math.floor((e.clientX-b.left)/b.width*report.frames.length))))
}
$('plot').onpointerdown=e=>{$('plot').setPointerCapture(e.pointerId);scrubPlot(e)}
$('plot').onpointermove=e=>{if(e.buttons===1)scrubPlot(e)}
$('playback').onclick=()=>{
 if(!report)return
 reviewPlaying=!reviewPlaying
 if(reviewPlaying&&idx===report.frames.length-1)seek(0)
 nextAt=performance.now()+130
}
$('slow').onclick=()=>{slow=!slow;$('slow').textContent=slow?'¼×':'1×'}
setInterval(async()=>{
 if(tab!==2)return
 $('playback').textContent=reviewPlaying?'Pause':'▶ Play'
 if(!report||drawing||!reviewPlaying||performance.now()<nextAt)return
 if(idx>=report.frames.length-1){reviewPlaying=false;return}
 nextAt=performance.now()+1000*(report.frames[idx+1].t-report.frames[idx].t)*(slow?4:1)
 drawing=true;try{await seek(idx+1)}finally{drawing=false}
},25)

function renderTrial(){
 const box=$('trialBox')
 $('trialOpen').hidden=tab!==0||s.offline
 $('trialOpen').disabled=!ready()||!!s.job||!!held||!!preview||saving||s.thermal
 if(!box.open)return
 if(actPress&&(!ready()||s.epoch!==actPress.epoch||!s.trial)){actPress=null;actNote=s.msg}
 const ok=!s.hw||$('resolved').checked
 $('trialRun').disabled=!!s.trial||actLoading
 $('resolved').disabled=!!s.trial||actLoading
 $('master').disabled=!!s.trial||actLoading
 if(s.trial)$('master').checked=!!s.master
 const note=s.master&&s.lastAdjustment?'Last adjustment · '+s.lastAdjustment+' counts':
   $('master').checked?'Keeps the 8-count margin. Over 20 counts blocks motion.':'Strict mode · Rejects any target inside the margin.'
 if($('adjustment').textContent!==note)$('adjustment').textContent=note
 $('trialLoad').disabled=!!s.trial||actLoading||!ready()||!ok||!$('trialRun').value
 const valid=ready()&&s.trial&&ok&&s.actTarget&&!s.actReason
 if(!valid)stableSince=null
 else if(stableSince===null)stableSince=performance.now()
 streamReady=!!valid&&performance.now()-stableSince>=400
 if(actPress&&!valid)endPress()
 $('trialGo').disabled=!streamReady
 const waiting=!s.actReason||s.actReason==='Waiting for fresh ACT output'
 const text=!ready()?s.msg:actNote||(!s.trial?'Load a model to see live targets.':
   !waiting?s.actReason:!streamReady?'Waiting for steady ACT output · Motion blocked':
   s.job==='act'?s.msg:'Live prediction · Check changes before holding')
 const latest=s.lastRange
 const intermittent=waiting||s.actReason===latest
 $('trialText').textContent=ready()&&s.trial&&!streamReady&&latest&&intermittent&&!actNote?
    'Blocked · Last rejection · '+latest:text
 $('trialAge').textContent=Number.isFinite(s.actAge)?'Prediction age '+s.actAge+' ms · Limit 250 ms':'Prediction age — · Limit 250 ms'
 showChanges(streamReady)
}
function showChanges(live){
 const grid=$('trialValues')
 if(!grid.children.length)grid.innerHTML=names.slice(0,6).map(n=>'<div>'+n+'<b>—</b></div>').join('')
 Array.from(grid.children).forEach((cell,i)=>{
  const value=live?((s.actTarget[i]-s.p[i])*360/4096).toFixed(1)+'°':'—'
  if(cell.lastChild.textContent!==value)cell.lastChild.textContent=value
 })
}
$('trialOpen').onclick=async()=>{
 if(!ready()||s.job||held||preview||saving)return
 stableSince=null;streamReady=false;showChanges(false)
 $('trialGo').disabled=true
 $('trialRun').replaceChildren()
 $('trialTitle').textContent=s.hw?'ACT · Physical arm':'ACT · Simulation'
 $('trialCheck').hidden=!s.hw
 $('master').checked=false
 $('resolved').checked=false
 $('trialBox').showModal()
 actNote='Reading checkpoints…'
 try{
  const data=await api('status')
  for(const name of data.models)$('trialRun').add(new Option(name,name))
  actNote=data.models.length?'Choose the checked run. Values show predicted changes.':'No checkpoints for this calibration and camera.'
 }catch(e){actNote=String(e)}
}
$('trialLoad').onclick=async()=>{
 if(actLoading||!ready()||s.trial)return
 actLoading=true;actNote='Loading ACT…'
 try{
  const d=await api('trial',{task:'',model:$('trialRun').value,resolved:$('resolved').checked,master:$('master').checked})
  actNote=d.error||''
  if(!$('trialBox').open&&d.trial)await api('endTrial')
 }catch(e){actNote=String(e)}finally{actLoading=false}
}
function endPress(){
 if(!actPress)return
 actPress=null
 post('act_end',{},true)
}
const follow=$('trialGo')
follow.oncontextmenu=e=>e.preventDefault()
follow.onpointerdown=e=>{
 if(!streamReady||e.button!==0||!e.isPrimary||actPress||!s.trial||!s.actTarget||!ready()||s.job||!document.hasFocus())return
 e.preventDefault()
 follow.setPointerCapture(e.pointerId)
 actNote=''
 actPress={epoch:s.epoch,press:++seq,run:s.trial,pointer:e.pointerId}
 post('act_start',{...actPress,stamp:s.stamp})
}
follow.onpointerup=follow.onpointercancel=follow.onlostpointercapture=endPress
follow.onpointermove=e=>{
 if(!actPress||e.pointerId!==actPress.pointer)return
 const r=follow.getBoundingClientRect()
 if(!e.buttons||e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)endPress()
}
setInterval(()=>{
 if(!actPress)return
 if(!ready()||!document.hasFocus()||document.hidden||!$('trialBox').open||s.epoch!==actPress.epoch){endPress();return}
 post('act_tick',{...actPress,stamp:s.stamp})
},60)
$('trialStop').onclick=()=>halt('off','stop')
$('trialExit').onclick=()=>{endPress();$('trialBox').close()}
$('trialBox').onclose=()=>{endPress();api('endTrial').catch(()=>{})}
