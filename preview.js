// Route the static portfolio to the bundled, read-only experiment archive.
(() => {
  const jobs = window.recordings;
  const summaries = jobs.map(({result, ...job}) => job);
  const byId = new Map(jobs.map(job => [job.id,job]));
  const dt = Array.from({length:121},(_,i)=>i-60);
  const resources = new Map([
    ['/api/jobs', summaries],
    ['/api/system', {mode:'Recorded experiments',cuda:false,torch:jobs.find(j=>j.kind==='training').result.torch}],
    ['/api/stdp', {delta_ms:dt,weight_update:dt.map(t=>Math.sign(t)*.015*Math.exp(-Math.abs(t)/20))}],
    ['/api/datasets', [
      ['digits','Digits','8 × 8','scikit-learn'],
      ['mnist','MNIST','28 × 28','torchvision'],
      ['fashion','Fashion-MNIST','28 × 28','torchvision']
    ].map(([id,name,shape,source])=>({id,name,shape,source,description:'Recorded classification experiments'}))]
  ]);
  document.body.classList.add('preview');
  const networkFetch = window.fetch.bind(window);
  window.fetch = async (url, options={}) => {
    if(typeof url !== 'string' || !url.startsWith('/api/')) return networkFetch(url,options);
    if(options.method && options.method!=='GET')
      return new Response('Recorded preview. Run python serve.py locally to compute new experiments.',{status:405});
    const data = resources.get(url) ?? byId.get(url.split('/')[3]);
    return data ? Response.json(data) : new Response('Run unavailable',{status:404});
  };
  document.addEventListener('click', event => {
    const link=event.target.closest('a[href^="/api/jobs/"]');
    if(!link) return;
    event.preventDefault();
    const [, , ,id,action,kind] = link.pathname.split('/');
    const job=byId.get(id);
    if(!job || action!=='export') return;
    const json=JSON.stringify(job,null,2);
    let content=json,ext='json';
    if(kind==='csv'){
      ext='csv';
      const csv=v=>'"'+String(v).replaceAll('"','""')+'"';
      content='id,experiment,status,configuration,result\n'+
        [id,job.kind,job.status,JSON.stringify(job.config),JSON.stringify(job.result)].map(csv).join(',');
    } else if(kind==='report'){
      ext='html';
      content='<!doctype html><meta charset="utf-8"><title>NeuroSpike</title><style>body{font:16px system-ui;margin:5%}pre{white-space:pre-wrap}</style><h1>NeuroSpike · '+job.kind+'</h1><pre>'+
        json.replaceAll('&','&amp;').replaceAll('<','&lt;')+'</pre>';
    }
    const file=document.createElement('a');
    file.href=URL.createObjectURL(new Blob([content]));
    file.download='neurospike-'+id+'.'+ext;
    file.click();
    setTimeout(()=>URL.revokeObjectURL(file.href),10000);
  });
})();
