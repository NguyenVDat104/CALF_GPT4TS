'use strict';
const $ = id => document.getElementById(id);
const en = localStorage.calfLang === 'en';
const t = (vi,eng) => en ? eng : vi;
const labels = {'Dự báo':'Forecast','Đánh giá':'Evaluation','Phân tích chuỗi thời gian':'Time series analysis','Xuất CSV':'Export CSV','Cấu hình':'Configuration','Tập dữ liệu':'Dataset','+ Tải CSV lên':'+ Upload CSV','Biến mục tiêu':'Target','Mô hình':'Model','Chế độ':'Mode','Kiểm thử lịch sử':'Backtest','Dự báo tương lai':'Future forecast','Lịch sử':'History','Chạy dự báo':'Run forecast','Đến biểu đồ':'Skip to chart'};
if(en){
  document.documentElement.lang='en';
  const tree=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
  while(tree.nextNode()) {
    const node=tree.currentNode;
    if(labels[node.data]) node.data=labels[node.data];
  }
  $('lang').textContent='VI';
}
$('lang').onclick=()=>{localStorage.calfLang=en?'vi':'en';location.reload()};
const fmt=x=>x==null?'—':x.toLocaleString(en?'en-US':'vi-VN',{maximumFractionDigits:2});
const actual=t('Thực tế','Observed'), forecast=t('Dự báo','Forecast'), band=t('Dải sai số 95%','95% error band');
const colors=['#008579','#dd681e','#52667a','#306ed4','#90a6b9'];
let catalog=[], series, result, generation=0, zoom=2, view=false, rows=[], lines=[], hidden=new Set();
const choice=()=>series?.models.find(m=>m.id===$('model').value);
const isReport=()=>!!series?.recording && $('model').value==='report';
const runLabel=()=>isReport()?t('Xem kết quả đã lưu','View saved results'):t('Chạy dự báo','Run forecast');
const future=()=>$('mode').value==='future';
const notify=msg=>{$('notice').hidden=!msg;$('notice').textContent=msg};
const demoDataset='BTCUSDT_15m_calf.csv';
$('demo').textContent=t('Đặt lại','Reset');
$('markets').ariaLabel=t('Thị trường và khung thời gian','Markets and timeframes');
const datasetInfo=()=>catalog.find(d=>d.id===$('dataset').value);
const pairLabel=d=>d.pair.replace(/USDT$/,'/USDT');
const intervalLabel=d=>({
  '15m':t('15 phút','15 min'),'1h':t('1 giờ','1 hour'),
  '4h':t('4 giờ','4 hours'),'1d':t('1 ngày','1 day')
})[d.interval];
const datasetLabel=d=>d.pair?pairLabel(d)+' · '+intervalLabel(d):d.name.replace('_calf.csv','');
if(!['localhost','127.0.0.1','[::1]'].includes(location.hostname)){
  $('uploadNote').textContent=t('CSV tải lên có thể được người khác xem. Chỉ dùng dữ liệu công khai.','Uploads may be visible to others. Use public data only.');
  $('uploadNote').hidden=false;
}
async function api(url,options){
  const resp=await fetch('/api/'+url,options);
  const obj=await resp.json();
  if(!resp.ok) throw Error(typeof obj.detail==='string'?obj.detail:t('Cấu hình không hợp lệ','Invalid configuration'));
  return obj;
}
function reset(){
  generation++;result=null;notify('');$('run').disabled=!series;
  $('context').textContent='';
  $('run').textContent=runLabel();
  $('timing').textContent='';$('results').hidden=true;$('export').disabled=true;
  $('legend').replaceChildren();lines=[];draw();
}
async function init(selected){
  try{
    catalog=(await api('datasets')).datasets;
    $('demo').disabled=!catalog.some(d=>d.id===demoDataset);
    $('status').textContent=t('Đã kết nối','Connected'); $('status').className='ok';
    $('dataset').replaceChildren(...catalog.map(d=>new Option(datasetLabel(d),d.id)));
    $('markets').replaceChildren(...catalog.filter(d=>d.pair).map(d=>{
      const button=document.createElement('button'),time=document.createElement('span');
      button.value=d.id;
      time.textContent=intervalLabel(d);
      button.append(pairLabel(d),time);
      button.onclick=()=>{$('dataset').value=d.id;return datasetChanged()};
      return button;
    }));
    if(selected) $('dataset').value=selected;
    if(!catalog.length) throw Error(t('Chưa có CSV hợp lệ','No valid CSV'));
    await datasetChanged();
  }catch(e){notify(e.message)}
}
async function datasetChanged(){
  const d=datasetInfo();
  for(const button of $('markets').children)button.setAttribute('aria-pressed',String(button.value===d.id));
  $('variable').replaceChildren(...d.variables.map(c=>new Option(c,c)));
  $('variable').value=d.default_var;
  await refresh();
}
async function refresh(){
  series=null;reset();const ticket=generation;
  for(const id of ['seq','pred','mode','model']) $(id).disabled=true;
  $('price').textContent='';$('symbol').textContent=t('Đang tải…','Loading…');
  $('model').replaceChildren();$('details').textContent='';
  try{
    const params=new URLSearchParams({dataset:$('dataset').value,variable:$('variable').value});
    const data=await api('series?'+params);
    if(ticket!==generation)return;
    series=data;
    $('mode').disabled=$('model').disabled=false;
    $('model').replaceChildren(...data.models.map(m=>new Option('CALF · '+(m.backbone==='dinov3'?'CustomDINOv3ViT':'GPT-2')+' · '+m.label,m.id)),new Option('Naive · '+t('Giá trị cuối','Last value'),'naive'));
    if(data.recording){
      $('model').prepend(new Option(t('CALF · Kết quả đã lưu','CALF · Saved results'),'report'));
      $('model').value='report';
    }
    $('symbol').textContent=datasetLabel(datasetInfo())+' · '+$('variable').value;
    $('price').textContent=fmt(data.values.at(-1));
    const caption=document.createElement('small');
    caption.textContent=t('Mốc cuối CSV ','Last CSV record ')+data.dates.at(-1)+'  ·  '+fmt(data.count)+t(' dòng',' rows');
    $('price').append(caption);
    modelChanged();
    if(choice()||isReport()) await run();
  }catch(e){if(ticket===generation){notify(e.message);$('symbol').textContent='CALF'}}
}
function modelChanged(){
  const m=choice();
  $('seq').disabled=$('pred').disabled=!!m||isReport();
  if(m){$('seq').value=m.seq_len;$('pred').value=m.pred_len}
  $('details').textContent=m?(m.runtime==='onnx'?'ONNX Runtime':'PyTorch')+' · '+m.encoder.toUpperCase()+' · '+(m.backbone==='dinov3'?t('DINO tự huấn luyện','Custom DINO trained from scratch'):m.label):
    (series?.models.length?t('Lặp lại quan sát cuối','Repeat the last observation'):t('Chưa có checkpoint CALF phù hợp. Chỉ có Naive.','No matching CALF checkpoint. Only Naive is available.'));
  if(isReport()){
    $('seq').value=$('pred').value=96;
    $('details').textContent=t('Báo cáo CustomDINOv3ViT từ lần chạy trên máy. Máy chủ chưa có trọng số để chạy CALF trực tiếp.','Saved CustomDINOv3ViT report from a local run. Live CALF weights are unavailable on this server.');
  }
  reset();if(series)render();
}
async function run(){
  if(!series||!$('seq').reportValidity()||!$('pred').reportValidity())return;
  if(isReport()){
    reset();
    result=series.recording[$('mode').value];
    $('timing').textContent=t('Kết quả đã lưu','Saved results');
    setView(false);
    return;
  }
  reset();const ticket=generation,m=choice();
  $('run').disabled=true;$('run').textContent=t('Đang chạy…','Running…');
  const payload={dataset:$('dataset').value,variable:$('variable').value,seq_len:+$('seq').value,pred_len:+$('pred').value,
    checkpoint:m?.id||'',backbone:m?.backbone||'naive',mode:$('mode').value};
  try{
    const reply=await api('forecast',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    if(ticket!==generation)return;
    result=reply.data;$('timing').textContent=reply.elapsed_ms+' ms';
    setView(false);
  }catch(e){if(ticket===generation){notify(e.message);render()}}
  finally{if(ticket===generation){$('run').disabled=false;$('run').textContent=runLabel()}}
}
function setView(evaluation){
  view=evaluation;
  $('bench').classList.toggle('selected',view);$('work').classList.toggle('selected',!view);
  if(series)render();
  if(view)$('results').scrollIntoView({block:'nearest'});
}
function render(){
  lines=[actual];
  const calf=!!choice()||isReport();
  const market=datasetInfo();
  const description=market.pair?t('Binance Spot · UTC · Dữ liệu lịch sử','Binance Spot · UTC · Historical data'):t('Dữ liệu từ CSV','CSV data');
  $('context').textContent=description;
  if(result){
    $('context').textContent+=' · '+(future()?t('Sau mốc cuối CSV','After CSV end'):t('Kiểm thử','Backtest'))+' '+result.timestamps[0]+' → '+result.timestamps.at(-1);
    lines.push(calf?forecast:'Naive');
    if(calf)lines.push('Naive');
    if(result.teacher_guidance)lines.push('Teacher');
    if(result.margin!=null)lines.push(band);
  }
  $('legend').replaceChildren(...lines.map((name,i)=>{
    const label=document.createElement('label'),input=document.createElement('input');
    input.type='checkbox';input.checked=!hidden.has(name);input.style.accentColor=colors[i];
    input.onchange=()=>{if(input.checked)hidden.delete(name);else hidden.add(name);draw()};
    label.append(input,name);return label;
  }));
  draw();
  $('results').hidden=!view&&!result;
  $('export').disabled=true;
  const area=$('metrics');area.replaceChildren();
  document.querySelector('thead').replaceChildren();document.querySelector('tbody').replaceChildren();
  $('timing').hidden=view;
  const keys=['mae','rmse','mape','mda'];
  const metrics=['MAE','RMSE','MAPE (%)','MDA (%)'];
  if(view){
    const ev=isReport()?series.recording.evaluation:choice()?.evaluation,score=ev?.variables[$('variable').value];
    $('resultTitle').textContent=t('Đánh giá tập test','Test evaluation')+' · '+datasetLabel(market);
    if(!score){area.textContent=t('Chưa có báo cáo cho cấu hình này.','No report for this configuration.');return}
    area.style.display='block';
    area.textContent=ev.test_windows+t(' cửa sổ không chồng lấn · Độ phủ thực tế ',' non-overlapping windows · Actual coverage ')+fmt(score.coverage*100)+'%';
    if(score.naive.mae!==score.calf.mae){
      area.textContent+=' · '+(score.naive.mae<score.calf.mae?'Naive':'CALF')+t(' có MAE thấp hơn trên tập test.',' has lower test MAE.');
    }
    rows=[[t('Mô hình','Model'),...metrics],...['calf','naive'].map(k=>[k.toUpperCase(),...keys.map(key=>score[k][key])])];
  }else if(result){
    const r=result;
    area.style.display='';
    const hours=({'15m':.25,'1h':1,'4h':4,'1d':24})[market.interval]*r.prediction.length;
    const duration=hours?(market.interval==='1d'?hours/24+t(' ngày',' days'):hours+t(' giờ',' hours')):null;
    $('resultTitle').textContent=(future()?t('Dự báo sau mốc cuối','After the last observation'):t('Kiểm thử lịch sử','Backtest'))+' · '+r.prediction.length+t(' bước',' steps')+(duration?' ('+duration+')':'')+' · '+(calf?'CALF':'Naive');
    if(future())area.textContent=t('CSV chưa có giá trị thực tế cho khoảng này nên chưa thể tính sai số.','No observations in the CSV for this interval, so errors are unavailable.');
    if(r.metrics)keys.forEach((key,i)=>{
      const el=document.createElement('div'),title=document.createElement('small'),val=document.createElement('b');
      title.textContent=metrics[i];val.textContent=fmt(r.metrics[key]);el.append(title,val);area.append(el);
    });
    rows=[[t('Thời gian','Time'),...(future()?[]:[actual]),calf?'CALF':'Naive',...(calf?['Naive']:[]),...(future()?[]:[t('Sai số tuyệt đối','Absolute error')])],
      ...r.prediction.map((v,i)=>[r.timestamps[i],...(future()?[]:[r.ground_truth[i]]),v,...(calf?[r.naive_baseline[i]]:[]),...(future()?[]:[Math.abs(v-r.ground_truth[i])])])];
  }else return;
  rows.forEach((row,i)=>{
    const tr=document.createElement('tr');
    row.forEach(value=>{const td=document.createElement(i?'td':'th');td.textContent=typeof value==='number'?fmt(value):value??'—';tr.append(td)});
    document.querySelector(i?'tbody':'thead').append(tr);
  });
  $('export').disabled=false;
}
const canvas=document.querySelector('canvas'),tip=document.querySelector('output');
function draw(mouse){
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
  if(!w||!h)return;
  canvas.width=w*dpr;canvas.height=h*dpr;
  const c=canvas.getContext('2d');c.scale(dpr,dpr);tip.hidden=true;
  if(!series)return;
  const r=result, horizon=r?.prediction.length||0;
  const cut=series.values.length-(r&&!future()?horizon:0);
  const start=Math.max(0,cut-Math.max(2,Math.min(4096,(+$('seq').value||96)*zoom)));
  const n=cut-start, total=n+horizon;
  const dates=series.dates.slice(start,cut).concat(r?.timestamps||[]);
  const values=series.values.slice(start,cut).concat(r?.ground_truth||[]);
  const sets=[values,r?.prediction,(choice()||isReport())?r?.naive_baseline:null,r?.teacher_guidance];
  const range=sets.flatMap((s,i)=>s&&!hidden.has(lines[i])?s:[]);
  const margin=hidden.has(band)?0:r?.margin||0;
  if(margin)range.push(...r.prediction.map(v=>v-margin),...r.prediction.map(v=>v+margin));
  if(!range.length||total<2)return;
  const low=Math.min(...range),high=Math.max(...range),pad=(high-low)*.09||1;
  const top=high+pad,bottom=low-pad;
  c.font='12px Segoe UI, Arial';const left=Math.max(...[top,bottom].map(v=>c.measureText(fmt(v)).width))+10;
  const x=i=>left+i*(w-left-10)/(total-1),y=v=>12+(top-v)*(h-45)/(top-bottom);
  c.fillStyle='#596d80';c.textAlign='right';
  for(let i=0;i<6;i++){
    const v=bottom+(top-bottom)*i/5;
    c.fillText(fmt(v),left-9,y(v)+4);c.fillStyle='#e6edf1';c.fillRect(left,y(v),w-left,1);c.fillStyle='#596d80';
  }
  const ticks=w<500?3:6;
  for(let j=0;j<ticks;j++){
    const i=Math.round(j*(total-1)/(ticks-1));c.textAlign=j===0?'left':j===ticks-1?'right':'center';
    const d=dates[i];c.fillText(total>400?d.slice(5,10):d.slice(5,16),x(i),h-6);
  }
  if(horizon){
    c.fillStyle='#ffad4311';c.fillRect(x(n),10,w-x(n),h-43);
    c.fillStyle='#e6ac70';c.fillRect(x(n),10,1,h-43);
    if(margin){
      c.beginPath();r.prediction.forEach((v,i)=>c.lineTo(x(n+i),y(v+margin)));
      for(let i=horizon-1;i>=0;i--)c.lineTo(x(n+i),y(r.prediction[i]-margin));
      c.fillStyle='#e99a3726';c.fill();
    }
  }
  sets.forEach((s,j)=>{
    if(!s||hidden.has(lines[j]))return;
    c.beginPath();c.strokeStyle=colors[j];c.lineWidth=j<2?2:1.4;c.lineJoin='round';c.setLineDash(j===2?[5,4]:[]);
    if(j)c.moveTo(x(n-1),y(values[n-1]));
    s.forEach((v,i)=>c.lineTo(x(i+(j?n:0)),y(v)));c.stroke();
    if(!j){
      c.lineTo(x(s.length-1),h-33);c.lineTo(left,h-33);
      const g=c.createLinearGradient(0,0,0,h);g.addColorStop(0,'#06a58a38');g.addColorStop(1,'#06a58a00');c.fillStyle=g;c.fill();
    }
  });
  if(mouse!=null){
    const i=Math.min(total-1,Math.max(0,Math.round((mouse-left)/(x(1)-left))));
    c.fillStyle='#6e8495';c.fillRect(x(i),10,1,h-43);
    tip.textContent=[dates[i],...sets.map((s,j)=>s?.[i-(j?n:0)]!=null&&!hidden.has(lines[j])?lines[j]+'  '+fmt(s[i-(j?n:0)]):'').filter(Boolean)].join('\n');
    tip.hidden=false;tip.style.top='10px';tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(i)+12))+'px';
  }
}
canvas.onpointermove=e=>draw(e.offsetX);canvas.onpointerleave=()=>draw();
new ResizeObserver(()=>draw()).observe($('plot'));
document.querySelectorAll('[data-range]').forEach(btn=>{
  btn.title=t('Độ dài lịch sử hiển thị','Visible history length');
  btn.onclick=()=>{zoom=+btn.dataset.range;document.querySelector('.range .active').classList.remove('active');btn.classList.add('active');draw()};
});
$('export').onclick=()=>{
  const content=rows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\uFEFF',content],{type:'text/csv'}));
  const d=datasetInfo();
  a.download='CALF-'+(d.pair?d.pair+'-'+d.interval+'-':'')+(isReport()?'saved-':'')+(view?'test':$('mode').value)+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$('upload').onclick=()=>$('file').click();
$('demo').onclick=async()=>{
  $('dataset').value=demoDataset;
  $('mode').value='backtest';
  $('seq').value=$('pred').value=96;
  view=false;
  $('work').classList.add('selected');$('bench').classList.remove('selected');
  hidden=new Set(['Teacher',band]);
  await datasetChanged();
};
$('file').onchange=async()=>{
  if(!$('file').files.length)return;
  const body=new FormData();body.append('file',$('file').files[0]);
  try{await init((await api('upload_dataset',{method:'POST',body})).filename)}
  catch(e){notify(e.message)}finally{$('file').value=''}
};
$('dataset').onchange=datasetChanged;$('variable').onchange=refresh;$('model').onchange=modelChanged;
for(const key of ['mode','seq','pred'])$(key).oninput=()=>{reset();if(series)render()};
$('run').onclick=run;$('work').onclick=()=>setView(false);$('bench').onclick=()=>setView(true);
hidden.add('Teacher');hidden.add(band);reset();init();
