const el = id => document.getElementById(id);
let source, imported, result, runs = [], busy = false;
async function api(path, payload) {
  const response = await fetch('/api/' + path, {method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || '请求失败');
  return data;
}
async function action(fn) {
  if (busy) return;
  busy = true;
  document.querySelectorAll('button,input,select,textarea').forEach(x=>x.dataset.wasDisabled=x.disabled?'1':'0');
  document.querySelectorAll('button,input,select,textarea').forEach(x=>x.disabled=true);
  el('status').textContent='正在处理…';
  try { await fn(); el('status').textContent='就绪'; }
  catch (e) { el('status').textContent=e.message; }
  finally {
    busy=false;
    document.querySelectorAll('button,input,select,textarea').forEach(x=>x.disabled=x.dataset.wasDisabled==='1');
    el('model').disabled=!imported?.llm; el('run').disabled=!imported?.connected;
    ['ask','record','export','history'].forEach(id=>el(id).disabled=!result);
  }
}
async function load(text,kind,name) {
  const graph=await api('import',{text,kind});
  source={text,kind}; imported=graph; result=null; runs=[];
  el('name').textContent=name; el('meta').textContent=`${graph.labels.length} 个节点 · ${graph.view.edges.length} 条边 · ${graph.parts} 个连通分量`;
  el('history').replaceChildren(new Option('尚无运行','')); el('moves').replaceChildren();
  el('screeningRounds').hidden=true; el('rounds').replaceChildren();
  el('answer').textContent=''; el('summary').textContent=''; el('step').max=graph.labels.length; el('step').value=0;
  el('model').checked=graph.llm; el('note').textContent=graph.llm?'已连接模型配置，解析后请核对设置。':'本地模式可直接优化。配置模型后可启用自然语言解读。';
  render();
}
const sample = () => action(async () => {
  const selection = el('family').selectedOptions[0];
  const data = await api('sample', {family: selection.value});
  await load(data.text, 'edges', selection.textContent);
});
el('sample').onclick=sample;
el('file').onchange=()=>action(async()=>{const f=el('file').files[0]; if(f){if(f.size>1000000)throw Error('请选择小于 1 MB 的文件'); await load(await f.text(),el('kind').value,f.name);} el('file').value='';});
el('plan').onclick=()=>action(async()=>{const p=await api('plan',{request:el('request').value,model:el('model').checked}); el('budget').value=p.budget; el('note').textContent=p.note;});
function updateMethod() {
  const method=el('method').value;
  el('modelOptions').hidden=!method.startsWith('graph_transformer');
  el('screeningNote').textContent=method==='graph_transformer_llm'
    ? '每轮由图 Transformer 初筛至多 16 个候选，向大模型发送候选边与结构特征，请它选 4 个。服务不可用时采用图模型前 4 名。'
    : '每轮评估图 Transformer 排名前 4 的候选。';
}
el('method').onchange=updateMethod;
updateMethod();
el('run').onclick=()=>action(async()=>{
  const run=await api('run',{...source,budget:Number(el('budget').value),method:el('method').value,objective:el('objective').value});
  run.request=el('request').value;
  run.name=el('name').textContent;
  runs.push(run);
  el('history').replaceChildren(...runs.map((x,i)=>new Option(`运行 ${i+1} · ${x.method_name} · 预算 ${x.budget} 次 · R ${(x.objective_after ?? x.after.r).toFixed(5)}`,i)));
  el('history').value=runs.length-1;
  selectRun();
});
function selectRun(){
  result=runs[Number(el('history').value)];
  el('step').value=0;
  el('answer').textContent='';
  const random=result.objective==='random_failure';
  const before=result.objective_before ?? result.before.r;
  const after=result.objective_after ?? result.after.r;
  const validation=result.validation;
  const independent=validation ? `独立 ${validation.sequences} 条随机序列复评 R ${validation.before.toFixed(5)} → ${validation.after.toFixed(5)}。失效曲线继续展示动态最高度失效。` : '';
  el('summary').textContent=`${random?'随机失效（24 条序列）':'动态最高度失效'} R ${before.toFixed(5)} → ${after.toFixed(5)}，采用 ${result.moves.length} 次换边，评估 ${result.evaluations} 个候选，耗时 ${result.seconds.toFixed(3)} 秒。`+(result.moves.length?'':'本次搜索未找到正收益动作。')+independent;
  const screening=el('screeningRounds');
  screening.hidden=!result.rounds;
  const labels={graph_transformer:'图 Transformer 排序',llm:'大模型复选',shortlist_small:'候选不超过 4 个，全部评估',no_key:'未配置大模型，采用图模型排序',invalid_reply:'大模型回复不合规，采用图模型排序',service_error:'大模型服务请求失败，采用图模型排序'};
  el('rounds').replaceChildren(...(result.rounds ?? []).map((round,index)=>{
    const item=document.createElement('li');
    item.textContent=`第 ${index+1} 轮 · ${labels[round.selection]} · ${round.pool_size} 个合法候选 → ${round.shortlist_size} 个入围 → ${round.evaluated.length} 个实测 · ${round.accepted?'已换边':'未换边'}`+(round.llm_seconds?` · 大模型耗时 ${round.llm_seconds.toFixed(2)} 秒`:'');
    return item;
  }));
  const edge=e=>e.map(i=>result.labels[i]).join('—');
  el('moves').replaceChildren(...result.moves.map(m=>{const li=document.createElement('li'); li.textContent=`删除 ${m.removed.map(edge).join('、')}，加入 ${m.added.map(edge).join('、')}，ΔR ${m.gain>=0?'+':''}${m.gain.toFixed(5)}`; return li;})); render();}
el('history').onchange=selectRun;
function draw(id,view,other,removed){
  const c=el(id), ctx=c.getContext('2d'); ctx.clearRect(0,0,c.width,c.height); const info=el(id+'Info');
  if(!view){info.textContent='运行优化后显示';return;}
  const n=imported.labels.length, alive=new Set(view.order.slice(removed));
  const pts=Array.from({length:n},(_,i)=>[300+238*Math.cos(2*Math.PI*i/n-Math.PI/2),200+165*Math.sin(2*Math.PI*i/n-Math.PI/2)]);
  const adj=Array.from({length:n},()=>[]); view.edges.forEach(([u,v])=>{adj[u].push(v);adj[v].push(u);});
  const colors=new Map();let groups=0;
  for(const i of alive){if(colors.has(i))continue; const color=`hsl(${(172+groups++*83)%360} 60% 38%)`; const stack=[i];colors.set(i,color);while(stack.length){for(const j of adj[stack.pop()])if(alive.has(j)&&!colors.has(j)){stack.push(j);colors.set(j,color);}}}
  const keys=new Set((other?.edges||[]).map(e=>e.join(',')));
  for(const [u,v] of view.edges){if(!alive.has(u)||!alive.has(v))continue;const diff=other&&!keys.has([u,v].join(','));ctx.strokeStyle=diff?(id==='left'?'#ce7534':'#168667'):'#c1d1dc';ctx.lineWidth=diff?3:1;ctx.setLineDash(diff&&id==='left'?[5,3]:[]);ctx.beginPath();ctx.moveTo(...pts[u]);ctx.lineTo(...pts[v]);ctx.stroke();}
  ctx.setLineDash([]);pts.forEach(([x,y],i)=>{ctx.fillStyle=colors.get(i)||'#ced5d9';ctx.beginPath();ctx.arc(x,y,n<=60?4:2.5,0,2*Math.PI);ctx.fill();if(n<=45){ctx.fillStyle='#304759';ctx.font='12px sans-serif';ctx.fillText(imported.labels[i].slice(0,8),x+5,y-4);}});
  info.textContent=`第 ${removed} 步 · ${groups} 个分量 · 最大分量 ${view.curve[removed]} 个节点`;}
function render(){if(!imported)return;const before=imported.view,after=result?.after,q=Number(el('step').value),n=imported.labels.length;el('stepText').textContent=`${q} / ${n}`;draw('left',before,after,q);draw('right',after,before,q);
 const c=el('chart'),ctx=c.getContext('2d');ctx.clearRect(0,0,960,150);
 for(const [v,color] of [[before,'#44729a'],[after,'#098578']]){if(!v)continue;ctx.beginPath();v.curve.forEach((size,i)=>{const x=10+940*i/n,y=140-130*size/n;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.stroke();}
 ctx.strokeStyle='#909da8';const x=10+940*q/n;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,145);ctx.stroke();}
el('step').oninput=render;el('chart').onclick=e=>{if(!imported||busy)return;const rect=e.target.getBoundingClientRect();el('step').value=Math.round(((e.clientX-rect.left)*960/rect.width-10)/940*imported.labels.length);render();};
function download(name,text){const url=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'})); const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
el('export').onclick=()=>download('optimized_edges.txt',[...result.labels,...result.after.edges.map(e=>e.map(i=>result.labels[i]).join(' '))].join('\n'));
el('record').onclick=()=>download('optimization_run.json',JSON.stringify(result,null,2));
el('ask').onclick=()=>action(async()=>{const q=Number(el('step').value),b=result.before,a=result.after;const gaps=b.curve.map((x,i)=>a.curve[i]-x),max=Math.max(...gaps),peak=gaps.indexOf(max);
 const facts={summary:el('summary').textContent,step:q,originalSize:b.curve[q],optimizedSize:a.curve[q],largestGain:max,firstPeakStep:peak,moves:el('moves').innerText,curveBefore:b.curve,curveAfter:a.curve};
 el('answer').textContent=el('model').checked?(await api('explain',{question:el('question').value,measurements:facts})).answer:`本地运行摘要：最大连通分量的改善在第 ${peak} 步首次达到最大值，多保留 ${max} 个节点。当前第 ${q} 步，原图和优化图的最大分量分别有 ${b.curve[q]} 和 ${a.curve[q]} 个节点。`;});
sample();