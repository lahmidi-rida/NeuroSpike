import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const read = name => readFileSync(name,'utf8');
const context = {window:{fetch:globalThis.fetch},Response,document:{body:{classList:{add(){}}},addEventListener(){}}};
for(const name of ['recordings.js','preview.js'])vm.runInNewContext(read(name),context);
const fetch = context.window.fetch;
const jobs = await (await fetch('/api/jobs')).json();
assert.equal(jobs.length,11);
for (const job of jobs) {
  const detail=await (await fetch('/api/jobs/'+job.id)).json();
  assert.equal(detail.status,'completed');
  if(job.kind==='simulation'){
    for(const frame of detail.result.frames)
      assert.deepEqual(frame.spikes.map(layer=>layer.length),detail.result.widths);
  }
  if(job.kind==='replication'){
    const {runs,summary}=detail.result;
    for(const model of ['ANN','SNN']){
      const average=runs.reduce((sum,r)=>sum+r.models[model].accuracy,0)/runs.length;
      assert(Math.abs(average-summary[model].accuracy.mean)<1e-9);
    }
  }
}
assert.equal((await fetch('/api/training',{method:'POST'})).status,405);
for(const [,file] of read('index.html').matchAll(/(?:src|href)="\.\/([^"]+)"/g)) assert(read(file).length);
assert(read('app.min.js').includes('Early exit study'));
console.log('Archive, layer dimensions, paired means and preview routes passed.');

