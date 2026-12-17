'use strict';
const $ = id => document.getElementById(id);
const vocab = new Map(MODEL.terms.map((term,i)=>[term,i]));

// Mirror scikit-learn char_wb padding, including short words, then L2 normalization.
function classify(text) {
  const counts = new Map();
  for (const token of text.toLowerCase().trim().split(/\s+/).filter(Boolean)) {
    const word = Array.from(' '+token+' ');
    for(let n=3;n<=5;n++) {
      for(let j=0;j<=Math.max(0,word.length-n);j++) {
        const id=vocab.get(word.slice(j,j+n).join(''));
        if(id!==undefined) counts.set(id,(counts.get(id)||0)+1);
      }
      if(word.length<=n) break;
    }
  }
  const logits=MODEL.bias.slice();
  let norm=0;
  for(const [id,count] of counts) {
    const weight=(1+Math.log(count))*MODEL.idf[id];
    norm+=weight*weight;
    counts.set(id,weight);
  }
  for (const [id,w] of counts)
    logits.forEach((_,k)=>logits[k]+=MODEL.weights[k][id]*w/Math.sqrt(norm));
  const exp=logits.map(v=>Math.exp(v-Math.max(...logits)));
  const sum=exp.reduce((a,b)=>a+b,0);
  const probs=exp.map(v=>v/sum), score=Math.max(...probs);
  const label=MODEL.labels[probs.indexOf(score)];
  return {probs,score,label,decision:score>=MODEL.threshold?label:'REVIEW'};
}
const review=$('review');
function update(){
  $('count').textContent=review.value.length+' / 500';
  $('submit').disabled=!review.value.trim();
  $('result').innerHTML='<small>ROUTING DECISION</small><h3>Waiting for a review</h3><p>Enter text and select Classify review to see scores for all four teams.</p>';
}
function show(){
  if(!review.value.trim()) return update();
  const {probs,score,decision}=classify(review.value);
  const unsure=decision==='REVIEW', color=unsure?'#ffcb80':'var(--mint)';
  $('result').innerHTML=`<small style="color:${color}">${unsure?'BELOW THRESHOLD':'SUGGESTED TEAM'}</small>
  <div class="row big"><span>${unsure?'Human review':decision}</span><span style="color:${color}">${(score*100).toFixed(1)}%</span></div>
  <p>Top score ${unsure?'below':'meets'} the ${MODEL.threshold*100}% threshold. Scores are uncalibrated.</p>`+
  probs.map((v,i)=>`<div class="bar"><span>${MODEL.labels[i]}</span><div class="track"><div style="width:${100*v}%;${v===score?'background:'+color:''}"></div></div><b>${(v*100).toFixed(1)}%</b></div>`).join('');
}
function loadReview(text){review.value=text;update();show()}
const examples=[review.value,'crd sy pse kat gaye ordr fail hy','samajh nahi aa raha','delivery jaldi hui magar phone kharab hai'];
document.querySelectorAll('.examples button').forEach((b,i)=>b.onclick=()=>loadReview(examples[i]));
$('clear').onclick=()=>{review.value='';update();review.focus()};
review.oninput=update;
$('form').onsubmit=e=>{e.preventDefault();show()};
update();show();

const percent=x=>x==='NA'?'—':(100*Number(x)).toFixed(2)+'%';
function table(headers,rows){
  return '<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(r=>'<tr>'+r+'</tr>').join('')+'</tbody></table>';
}
function dashboard(){
  const slice=$('slice').value, method=$('method').value;
  const [base,raw,sel]=MODEL.summary.filter(r=>r.slice===slice);
  $('sample').textContent=raw.total+' synthetic texts from 28 source reviews. '+sel.routed+' routed, '+sel.reviewed+' deferred, '+sel.wrong+' incorrect routes.';
  $('metrics').innerHTML=[['Baseline accuracy',base.accuracy],['All predictions',raw.accuracy],['Routing coverage',sel.coverage],['Routed accuracy',sel.accuracy]]
    .map(([key,value])=>'<div class="stat">'+key+'<b>'+percent(value)+'</b></div>').join('');
  const matches=r=>r.slice===slice&&r.method===method;
  const cols=MODEL.labels.slice();
  if(method==='selective')cols.push('REVIEW');
  $('heat').innerHTML=table(['Actual',...cols.map(c=>c==='REVIEW'?'Review':c.slice(0,3))],
    MODEL.confusion.filter(matches).map(r=>'<th>'+r.actual+'</th>'+cols.map(c=>{
      const a=Number(r[c])/(raw.total/4);
      return `<td style="background:rgba(${r.actual===c?'37,165,137':c==='REVIEW'?'111,124,172':'208,114,70'},${.07+.72*a})">${r[c]}</td>`;
    }).join('')));
  $('scope').textContent=method==='selective'?'Accepted reviews only. Deferred cases appear in the matrix.':'All texts in the selected group. Undefined scores count as zero.';
  $('classes').innerHTML=table(['Team','Precision','Recall','F1'],MODEL.per_class.filter(matches).map(r=>
    '<th>'+r.topic+'</th>'+[r.precision,r.recall,r.f1].map(x=>'<td>'+percent(x)+'</td>').join('')));
}
$('slice').onchange=$('method').onchange=dashboard;dashboard();
for (const [family,form,why] of [
  ['D04','noisy','The short spelling trkng loses the tracking cue. The failure phrase resembles a broken button complaint.'],
  ['D22','original','A promise from support resembles a refund promise in training. The key clue is ghar aa jayega.'],
  ['D24','original','Nobody arrived, but the message leaves out the rider. The ending also fits an unanswered complaint.'],
  ['P21','original','Fast delivery is praise. The problem comes after magar, where the customer reports a defective phone.'],
  ['P28','original','Order suggests shipping, but comparing neela with kala reveals the wrong colour.']
]){
  const r=MODEL.predictions.find(x=>x.family===family&&x.form===form);
  const el=document.createElement('details');
  el.innerHTML=`<summary><span>${family}</span>${r.text}</summary><p>Actual team <strong>${r.truth}</strong> · Top guess <strong>${r.top_label}</strong> (${percent(r.score)}) · ${r.decision==='REVIEW'?'Deferred':'Misrouted'}</p><p>${why}</p><button>Try this review ↑</button>`;
  el.querySelector('button').onclick=()=>{loadReview(r.text);$('form').scrollIntoView({block:'center'})};
  $('errors').append(el);
}
const links=[...document.querySelectorAll('nav a')];
function highlight(){
  let active=$('card').getBoundingClientRect().top<200||innerHeight+scrollY>=document.body.offsetHeight-2?2:$('evaluation').getBoundingClientRect().top<200?1:0;
  links.forEach((a,i)=>a.classList.toggle('on',i===active));
}
addEventListener('scroll',highlight);highlight();

// Flowing point cloud, paused when offscreen or reduced motion is requested.
const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
const still=matchMedia('(prefers-reduced-motion: reduce)');
let last=-100;
function draw(time){
  if(!still.matches)requestAnimationFrame(draw);
  if(time-last<45||canvas.getBoundingClientRect().bottom<0)return;
  last=time;
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2);
  if(canvas.width!==Math.floor(w*d)||canvas.height!==Math.floor(h*d)){canvas.width=w*d;canvas.height=h*d}
  ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);
  const t=time/2200;
  for(let i=0;i<126;i++){
    const u=i/125,x=u*w;
    ctx.fillStyle='hsl('+(168+93*u)+',90%,72%)';
    for(let j=0;j<35;j++){
      const z=j/34-.5;
      const y=h*(.49+.16*Math.sin(8*u+z*3+t)+.09*Math.cos(13*u-t+z*2)+z*.36*Math.cos(6*u+t));
      ctx.globalAlpha=.25+.64*Math.pow(Math.cos(z*4+u*5+t),2);
      ctx.beginPath();ctx.arc(x,y,1.08+.5*Math.sin(z*6+u*10),0,Math.PI*2);ctx.fill();
    }
  }
}
requestAnimationFrame(draw);
addEventListener('resize',()=>{if(still.matches){last=-100;draw(0)}});
