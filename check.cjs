// Optional parity test. Requires Node.js, no packages.
const fs = require('node:fs');
const vm = require('node:vm');
const read = name => fs.readFileSync(__dirname+'/'+name,'utf8');
const code = read('model.js')+'\n'+read('app.js').split('const review=')[0];
const results = vm.runInNewContext(code+'\nMODEL.predictions.map(r=>[r,classify(r.text)])');
let delta = 0;
for (const [r,out] of results){
  delta=Math.max(delta,Math.abs(Number(r.score)-out.score));
  if(out.label!==r.top_label || out.decision!==r.decision || delta>1e-6) throw Error(r.text);
}
console.log('Matched',results.length,'held-out predictions. Maximum score difference',delta);
