const API='/api';let exams=[],stream=null,scanTimer=null,busy=false;const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const $=(s)=>document.querySelector(s);
let batchId=null,papers=[],reviewIndex=0;

const headers=['Roll Number','Q1(a)','Q1(b)','Q1(c)','Q1(d)','Q1(e)','Part A Total','Q2(a)','Q2(b)','Q2 Total','Q3(a)','Q3(b)','Q3 Total','Q3 Best Marks','Q4(a)','Q4(b)','Q4 Total','Q5(a)','Q5(b)','Q5 Total','Q5 Best Marks','Q6(a)','Q6(b)','Q6 Total','Q7(a)','Q7(b)','Q7 Total','Q7 Best Marks','Part B Total','Part A + B Total'];
function esc(value=''){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function api(path,options={}){const r=await fetch('/api'+path,options);let data={};try{data=await r.json()}catch{}if(!r.ok)throw Error(data.error||'Request failed');return data}

const input=$('#fileInput'),box=$('#uploadBox'),selected=$('#selectedFiles'),button=$('#uploadButton');
input.onchange=()=>showFiles(input.files);
function showFiles(files){const list=[...files];selected.hidden=!list.length;selected.textContent=list.map(f=>`${f.name} (${Math.round(f.size/1024)} KB)`).join(' · ');button.disabled=!list.length}
box.ondragover=e=>{e.preventDefault();box.classList.add('drag')};box.ondragleave=()=>box.classList.remove('drag');box.ondrop=e=>{e.preventDefault();box.classList.remove('drag');const dt=new DataTransfer();[...e.dataTransfer.files].forEach(f=>{if(/\.(jpe?g|png|pdf)$/i.test(f.name))dt.items.add(f)});input.files=dt.files;showFiles(input.files)};

button.onclick=async()=>{if(!input.files.length)return;const fd=new FormData();[...input.files].forEach(f=>fd.append('files',f));button.disabled=true;$('#progress').hidden=false;$('#progressBar').style.width='8%';$('#uploadStatus').textContent='Uploading and processing pages…';try{const result=await api('/upload',{method:'POST',body:fd});batchId=result.batch_id;$('#progressBar').style.width='100%';$('#uploadStatus').textContent=`Processed ${result.processed.length} file/page item(s).`;$('#batchToolbar').hidden=false;$('#batchTitle').textContent=`Bundle ${batchId} · ${result.total} paper(s)`}catch(err){$('#uploadStatus').textContent=err.message}finally{button.disabled=false}};
$('#openMarksheet').onclick=()=>openMarksheet();
async function openMarksheet(){if(!batchId)return;$('#scan-section').classList.remove('active');$('#marksheet-section').classList.add('active');await loadPapers()}
async function loadPapers(){if(!batchId)return;try{papers=await api(`/batches/${batchId}/papers`);renderTable();renderReview()}catch(err){$('#exportStatus').textContent=err.message}}
function renderTable(){
  $('#marksheetHead').innerHTML=`<tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr>`;
  $('#marksheetBody').innerHTML=papers.map(p=>{const val=p.values||{};const cells=headers.map(h=>{if(h==='Roll Number')return `<td>${esc(p.roll_number||'')}</td>`;const v=val[h];return `<td><input data-id="${p.id}" data-field="${esc(h)}" type="number" step="0.5" value="${v==null?'':esc(v)}"></td>`}).join('');return `<tr>${cells}</tr>`}).join('')||'<tr><td colspan="28">No papers processed.</td></tr>';
  [...document.querySelectorAll('#marksheetBody input')].forEach(input=>input.onchange=async()=>{try{await api(`/papers/${input.dataset.id}/values`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({field:input.dataset.field,value:input.value})})}catch(err){alert(err.message)}});
}
function renderReview(){
  const needs=papers.filter(p=>p.status==='REVIEW');const panel=$('#reviewPanel');panel.hidden=!needs.length;$('#reviewCount').textContent=needs.length?`${needs.length} paper(s) need correction`:'No papers need correction';
  if(!needs.length){$('#downloadButton').disabled=false;return}$('#downloadButton').disabled=true;if(reviewIndex>=needs.length)reviewIndex=0;
  const p=needs[reviewIndex],val=p.values||{},flags=p.flags||[];
  $('#reviewCard').innerHTML=`<div class="review-image"><img src="/api/papers/${p.id}/image" alt="Original scanned paper"></div><form class="review-form"><h2>Paper ${p.page} · ${esc(p.source_name)}</h2><div class="review-roll"><label>Roll number<input name="roll" value="${esc(p.roll_number||'')}" required></label></div><div class="review-fields">${headers.filter(h=>h!=='Roll Number').map(h=>`<div class="field"><label>${esc(h)}${flags.some(f=>f.startsWith(h+':'))?' · attention':''}</label><input type="number" step="0.5" value="${val[h]==null?'':esc(val[h])}" data-field="${esc(h)}"></div>`).join('')}</div><div class="review-actions"><button class="button" type="submit">Confirm and save</button></div></form>`;
  const form=$('.review-form');form.onsubmit=async e=>{e.preventDefault();const values={};form.querySelectorAll('[data-field]').forEach(i=>values[i.dataset.field]=i.value);try{await api(`/papers/${p.id}/resolve`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({roll_number:form.elements.roll.value.trim(),values})});await loadPapers()}catch(err){alert(err.message)}};
}
$('#downloadButton').onclick=async()=>{if(!batchId)return;try{const r=await fetch(`/api/batches/${batchId}/export`);if(!r.ok){const d=await r.json();throw Error(d.error||'Export failed')}const blob=await r.blob();const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`marksheet_bundle_${batchId}.xlsx`;a.click();URL.revokeObjectURL(url)}catch(err){$('#exportStatus').textContent=err.message}};
async function init(){try{await api('/health');const batches=await api('/batches');if(batches.length)batchId=batches[0].id}catch{}}init();
