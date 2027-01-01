// The single-file build embeds all dependencies, weights and preview images.
window.offlineKitten=(()=>{
  const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const unpack=s=>fflate.gunzipSync(bytes(s));
  const pngBytes=url=>bytes(url.split(',')[1]);
  const source=str=>URL.createObjectURL(new Blob([str],{type:'text/javascript'}));
  const archiveKey='Kitten32.offline.v1';
  const device='Offline · CPU';
  const preview=embedded.preview;
  let previous=[];
  try{
    const saved=JSON.parse(localStorage.getItem(archiveKey)||'[]');
    previous=saved.filter(r=>Array.isArray(r.images)&&r.images.length===r.count&&Number.isInteger(r.seed));
  }catch{}
  const lookup=id=>id==='preview'?preview:previous.find(r=>r.id===id);
  let urls=[];
  let pool=[],assets=null;
  function clearPool(){
    pool.forEach(w=>w.terminate());
    pool=[];
  }
  function message(worker,data,progress){
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(Error('Browser inference timed out. Try a smaller batch.')),120000);
      worker.onerror=e=>{clearTimeout(timer);reject(Error(e.message||'The browser could not start the offline model.'));};
      worker.onmessage=({data})=>{
        if(data.progress){progress?.(data.progress);return;}
        clearTimeout(timer);
        if(data.error)reject(Error(data.error));
        else resolve(data.x);
      };
      worker.postMessage(data);
    });
  }
  async function prepare(n){
    if(!assets) {
      const url=source(embedded.runtime+'\n'+embedded.worker);
      assets={url,model:bytes(embedded.model),wasm:unpack(embedded.wasm)};
    }
    const added=[];
    while(pool.length<n){
      const w=new Worker(assets.url);
      pool.push(w);
      added.push(message(w,{model:assets.model,wasm:assets.wasm}));
    }
    await Promise.all(added);
  }

  // PyTorch's CPU seed convention uses MT19937 and 16-value Box–Muller blocks.
  function noise(seed){
    const state=new Uint32Array(624);
    state[0]=seed;
    for(let i=1;i<624;i++){
      const x=state[i-1];
      state[i]=Math.imul(1812433253,x^(x>>>30))+i;
    }
    let ptr=624;
    function random(){
      if(ptr>=624){
        for(let j=0;j<624;j++){
          const v=(state[j]&0x80000000)|(state[(j+1)%624]&0x7fffffff);
          state[j]=state[(j+397)%624]^(v>>>1)^((v&1)?0x9908b0df:0);
        }
        ptr=0;
      }
      let v=state[ptr++];
      v^=v>>>11;
      v^=(v<<7)&0x9d2c5680;
      v^=(v<<15)&0xefc60000;
      v^=v>>>18;
      return (v&0xffffff)/16777216;
    }
    return ()=>{
      const x=new Float32Array(3072);
      for(let i=0;i<x.length;i+=16){
        for(let j=0;j<8;j++)x[i+j]=Math.sqrt(-2*Math.log(1-random()));
        for(let j=0;j<8;j++){
          const angle=2*Math.PI*random(),r=x[i+j];
          x[i+j]=r*Math.cos(angle);
          x[i+j+8]=r*Math.sin(angle);
        }
      }
      return x;
    };
  }
  function canvas(width,height){
    const c=document.createElement('canvas');
    c.width=width;c.height=height;
    const ctx=c.getContext('2d');
    ctx.imageSmoothingEnabled=false;
    return ctx;
  }
  function paint(x){
    const ctx=canvas(32,32);
    const img=ctx.createImageData(32,32);
    for(let i=0;i<1024;i++){
      for(let j=0;j<3;j++)img.data[i*4+j]=127.5+80*x[i+1024*j];
      img.data[4*i+3]=255;
    }
    ctx.putImageData(img,0,0);
    return ctx.canvas.toDataURL();
  }
  async function generate({seed,count,steps}){
    seed??=crypto.getRandomValues(new Uint32Array(1))[0];
    const noiseForCat=noise(seed);
    const all=Array.from({length:count},noiseForCat);
    const images=new Array(count);
    const progress=new Array(count).fill(0);
    const n=Math.min(count,4,Math.max(1,Math.floor((navigator.hardwareConcurrency||4)/2)));
    const start=performance.now();
    let next=0;
    try{
      await prepare(n);
      await Promise.all(pool.slice(0,n).map(async w=>{
        while(next<count){
          const i=next++;
          const report=done=>{
            progress[i]=done;
            const pct=Math.floor(progress.reduce((a,b)=>a+b,0)*100/(steps*count));
            document.querySelector('#go span').textContent='Generating · '+pct+'%';
          };
          images[i]=paint(await message(w,{x:all[i],steps},report));
          report(steps);
        }
      }));
    }catch(e){clearPool();throw e;}
    const run={id:Date.now()+'-'+seed,model:'Kitten32 v1',source:'AI-generated image',seed,count,steps,
      seconds:(performance.now()-start)/1000,device:'wasm',created_utc:new Date().toISOString(),images};
    previous=[run,...previous].slice(0,20);
    try{localStorage.setItem(archiveKey,JSON.stringify(previous));}catch{
      notify('History is in memory only. Save your favorites before closing.');
    }
    return run;
  }
  async function downloads(run){
    const images=run.images||lookup(run.id).images;
    const tiles=await Promise.all(images.map(async src=>{
      const i=new Image();i.src=src;await i.decode();return i;
    }));
    const cols=Math.sqrt(tiles.length);
    const grid=canvas(cols*165+5,cols*165+5);
    grid.fillStyle='#191819';
    grid.fillRect(0,0,grid.canvas.width,grid.canvas.height);
    tiles.forEach((tile,i)=>grid.drawImage(tile,5+(i%cols)*165,5+Math.floor(i/cols)*165,160,160));
    const {images:unused,...info}=run;
    const files={'grid.png':pngBytes(grid.canvas.toDataURL()),'run.json':fflate.strToU8(JSON.stringify(info,null,2))};
    images.forEach((url,i)=>files['cat-'+String(i+1).padStart(2,'0')+'.png']=pngBytes(url));
    const blob=URL.createObjectURL(new Blob([fflate.zipSync(files,{level:0})],{type:'application/zip'}));
    urls.push(blob);
    if(urls.length>2)URL.revokeObjectURL(urls.shift());
    return {grid:grid.canvas.toDataURL(),zip:blob};
  }
  function image(run,i,large){
    const url=(run.images||lookup(run.id).images)[i];
    if(!large)return url;
    const ctx=canvas(512,512);
    ctx.drawImage(document.querySelectorAll('#grid img')[i],0,0,512,512);
    return ctx.canvas.toDataURL();
  }
  return {generate,image,downloads,history:()=>({device,runs:[...previous,preview]})};
})();
