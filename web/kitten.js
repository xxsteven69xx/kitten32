'use strict';
const localApp = window.offlineKitten;
const $ = selector => document.querySelector(selector);
const go = $('#go'), form = $('#controls'), past = $('#past'), detail = $('#detail');
const seed = $('#seed'), slider = $('#steps'), field = $('#stepNum');
let current, index, timer, busy = false;
const num = i => String(i+1).padStart(2,'0');
const imgURL = (run,i,large=false) => localApp?localApp.image(run,i,large):'/runs/'+run.id+'/cat-'+num(i)+(large?'-large':'')+'.png';
const countLabel = r => r.count+' kitten'+(r.count===1?'':'s');
const stepLabel = r => r.steps+' step'+(r.steps===1?'':'s');
function notify(msg){
  clearTimeout(timer);
  $('#notice').textContent = msg;
  $('#notice').hidden = false;
  timer = setTimeout(()=>$('#notice').hidden=true,3300);
}
async function api(path,options={}){
  if(localApp)return path==='history'?localApp.history():localApp.generate(JSON.parse(options.body));
  const r = await fetch('/api/'+path, {signal:AbortSignal.timeout(90000),...options});
  if (!r.ok) throw Error((await r.json()).error || 'Request failed.');
  return await r.json();
}
function setSteps(n){
  slider.value = n;
  slider.style.setProperty('--position',(slider.value-1)*100/99+'%');
}
slider.oninput = () => { field.value=slider.value; setSteps(slider.value); };
field.oninput = () => setSteps(field.value || 1);
field.onchange = () => {field.value=slider.value;};
seed.oninput = () => seed.setCustomValidity(Number(seed.value)>4294967295?'Largest seed is 4294967295.':'');
$('#roll').onclick = () => {
  seed.value = crypto.getRandomValues(new Uint32Array(1))[0];
  seed.oninput();
};
function show(run,restore=false){
  current = run;
  if (restore){
    const radio=$('input[name="size"][value="'+run.count+'"]');
    if (radio) radio.checked=true;
    seed.value=run.seed;
    seed.oninput();
    field.value=run.steps;
    setSteps(run.steps);
  }
  const grid = $('#grid');
  if(!restore && run.id!=='preview'){
    const opt=$('input[name="size"][value="'+run.count+'"]');
    if(opt)opt.checked=true;
    field.value=run.steps;
    setSteps(run.steps);
  }
  grid.className='n'+run.count;
  grid.replaceChildren();
  for(let i=0; i<run.count; i++){
    const tile=document.createElement('button');
    tile.className='tile';
    tile.setAttribute('aria-label','View kitten '+(i+1));
    tile.innerHTML='<img alt=""><svg aria-hidden="true"><use href="#expand"/></svg>';
    tile.firstChild.src=imgURL(run,i);
    tile.onclick=()=>openCat(i);
    grid.append(tile);
  }
  $('#seedValue').textContent='Seed '+run.seed;
  $('#summary').textContent=stepLabel(run);
  $('#timing').textContent=countLabel(run)+(run.seconds?' · '+run.seconds.toFixed(2)+'s':'');
  const gridSave=$('#gridSave'),zip=$('#zip');
  if (localApp){
    gridSave.removeAttribute('href');zip.removeAttribute('href');
    localApp.downloads(run).then(links=>{
      if(run!==current)return;
      gridSave.href=links.grid;
      zip.href=links.zip;
      zip.download='kitten32-'+run.seed+'.zip';
    }).catch(handleError);
  }else{
    gridSave.href='/runs/'+run.id+'/grid.png';
    zip.href='/runs/'+run.id+'/litter.zip';
  }
  $('#gridSave').download='kitten32-'+run.seed+'-grid.png';

}
function openCat(i){
  index=(i+current.count)%current.count;
  $('#catTitle').textContent='Kitten '+(index+1)+' of '+current.count;
  $('#large img').src=imgURL(current,index);
  $('#prev').hidden=$('#next').hidden=current.count===1;
  for (const large of [false,true]){
    const link=$(large?'#upscaled':'#original');
    link.href=imgURL(current,index,large);
    link.download='kitten32-'+current.seed+'-'+num(index)+(large?'-512':'')+'.png';
  }
  if (!detail.open) detail.showModal();
}
$('#next').onclick=()=>openCat(index+1);
$('#prev').onclick=()=>openCat(index-1);
detail.onkeydown=e=>{
  if(e.key==='ArrowLeft')openCat(index-1);
  if(e.key==='ArrowRight')openCat(index+1);
};
for(const dialog of [past,detail]){
  dialog.querySelector('.close').onclick=()=>dialog.close();
  dialog.addEventListener('click',e=>{
    const r=dialog.getBoundingClientRect();
    if(e.target===dialog && (e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))dialog.close();
  });
}
$('#copySeed').onclick=async()=>{
  if (!current) return;
  try { await navigator.clipboard.writeText(String(current.seed)); notify('Seed copied'); }
  catch {seed.value=current.seed;seed.oninput();seed.select();notify('Seed loaded into settings');}
};
function online(device){
  $('#device').textContent=localApp?device:device==='CPU'?'Local CPU':'Local GPU · '+device.replace(/^NVIDIA GeForce | Laptop GPU$/g,'');
  document.body.classList.remove('offline');
}
function handleError(error){
  if (!localApp && error instanceof TypeError){
    document.body.classList.add('offline');
    $('#device').textContent='Offline';
    notify('Kitten32 is offline. Restart the local server and reload.');
  } else notify(error.message);
}
async function refresh(openHistory=false){
  try{
    const data=await api('history');
    online(data.device);
    if (!current && data.runs.length) show(data.runs[0]);
    go.disabled=busy;
    if (!openHistory || busy) return;
    const list=$('#list');
    list.replaceChildren();
    for (const run of data.runs){
      const card=document.createElement('button');
      const when=new Date(run.created_utc).toLocaleString(undefined,{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
      card.setAttribute('aria-current',String(run.id===current?.id));
      const first=document.createElement('img');
      first.src=imgURL(run,0);first.loading='lazy';first.alt='';
      const info=document.createElement('span');
      info.textContent='Seed '+run.seed;
      const more=document.createElement('small');
      more.textContent=[countLabel(run),stepLabel(run),run.id==='preview'?'Original preview':when].join(' · ');
      info.append(more);card.append(first,info);
      card.onclick=()=>{show(run,true);past.close();};
      list.append(card);
    }
    past.showModal();
  } catch(e){ handleError(e); }
}
$('#history').onclick=()=>refresh(true);
form.onsubmit=async e=>{
  e.preventDefault();
  if(busy) return;
  const params={seed:seed.value===''?null:Number(seed.value),steps:Number(slider.value),count:Number(form.elements.size.value)};
  busy=true;
  if(detail.open)detail.close();
  go.disabled=$('#history').disabled=true;
  $('#grid').inert=true;
  document.body.classList.add('busy');
  $('#go span').textContent='Generating…';
  try{
    const run=await api('generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(params)});
    show(run);
    if(matchMedia('(max-width:820px)').matches)$('#result').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(error){handleError(error);}
  finally{
    busy=false;
    $('#grid').inert=false;
    go.disabled=$('#history').disabled=false;
    document.body.classList.remove('busy');
    $('#go span').textContent='Generate kittens';
  }
};
setSteps(40);
refresh();
