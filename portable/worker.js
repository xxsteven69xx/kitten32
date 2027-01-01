// One single-threaded WASM session per worker. No cross-origin isolation needed.
let session;
self.onmessage = async ({data})=>{
  try {
    if(data.model){
      ort.env.wasm.numThreads=1;
      ort.env.wasm.wasmBinary=data.wasm;
      ort.env.logLevel='error';
      session=await ort.InferenceSession.create(data.model,{executionProviders:['wasm']});
      self.postMessage({ready:true});
      return;
    }
    const {x,steps}=data;
    const t=new Float32Array(1);
    const inputs={x:new ort.Tensor('float32',x,[1,3,32,32]),t:new ort.Tensor('float32',t,[1])};
    const c=Math.cos(Math.PI/(2*steps)),s=Math.sin(Math.PI/(2*steps));
    for(let i=steps;i>0;i--){
      t[0]=i/steps;
      const result=await session.run(inputs);
      const v=result.velocity.data;
      for(let j=0;j<x.length;j++) x[j]=x[j]*c-v[j]*s;
      result.velocity.dispose();
      if(i%4===0) self.postMessage({progress:steps-i+1});
    }
    self.postMessage({x},[x.buffer]);
  }catch(e){self.postMessage({error:String(e.message||e)});}
};
