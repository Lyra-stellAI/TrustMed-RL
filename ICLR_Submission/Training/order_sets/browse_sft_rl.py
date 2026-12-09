"""Build a self-contained reader with chunked access to every original training row."""
import base64
import gzip
import json

from build_sft_rl import OUT

PAGE="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TrustMed training decisions</title>
<style>
:root{color-scheme:light;font:15px/1.5 Inter,"Segoe UI",Arial,sans-serif;color:#172c35;background:#f5f7f6}
*{box-sizing:border-box}body{max-width:1320px;margin:auto;padding:2.5rem 3vw}h1,h2,h3,p{margin:.3rem 0 .8rem}
h1{letter-spacing:-.035em;font-size:2.15rem}h2{font-size:1.35rem}h3,summary{font-size:1rem;font-weight:650}
header{margin-bottom:1.2rem}header p,#count,#meta{color:#465c63}main{display:grid;grid-template-columns:minmax(230px,32%) minmax(0,1fr);gap:1.2rem}
nav,article{border:1px solid #c9d4d1;border-radius:10px;background:white;padding:1.2rem;align-self:start}
label{font-size:.83rem;font-weight:650}input,select,button{font:inherit;border:1px solid #99aaa7;border-radius:5px;padding:.42rem;background:white;color:inherit}
input{width:100%;margin:.2rem 0 .7rem}select{max-width:100%}.filters,.pager{display:flex;gap:.4rem;flex-wrap:wrap;align-items:center}
.pager{margin:.75rem 0}button{cursor:pointer}button:hover,.active{background:#e6f1eb}button:disabled{opacity:.45;cursor:default}
#hits{max-height:52vh;overflow:auto;border-top:1px solid #d7e2dd}#hits button{display:block;border:0;border-bottom:1px solid #e6ede8;width:100%;text-align:left;border-radius:0;padding:.38rem .45rem}
ul{padding-inline-start:1.3rem}#target{background:#eef5f0;border-left:3px solid #39664d;padding:.7rem 1rem;margin:1rem 0}
.text{white-space:pre-wrap;overflow-wrap:anywhere;margin:.3rem 0 .9rem}details{border-top:1px solid #d7e2dd;padding:.7rem 0}
summary{cursor:pointer}a{color:#225d42}#trace{overflow-wrap:anywhere}#error{color:#902c20}
@media(max-width:730px){main{grid-template-columns:1fr}body{padding:1rem}#hits{max-height:8rem}}
</style>
<header><h1>Order-agent training decisions</h1><p id="summary"></p></header>
<main><nav aria-label="Find a training turn"><label for="find">Find a case, category or training row</label><input id="find" type="search" placeholder="PMC5177716 or Laboratory/Hematology">
<div class="filters"><select id="origin" aria-label="Training source"><option value="">All sources</option><option>SFT</option><option>RL</option></select>
<select id="status" aria-label="Label completeness"><option value="">All labels</option><option value="1">Complete</option><option value="0">Partial</option></select>
<select id="size" aria-label="Number of positives"><option value="">All sets</option><option value="multi">Multiple orders</option><option value="one">One order</option><option value="empty">Empty set</option></select></div>
<div class="pager"><button id="prev" type="button">Previous</button><button id="next" type="button">Next</button><span id="count" aria-live="polite"></span></div><div id="hits"></div>
</nav><article aria-live="polite"><h2 id="title">Loading</h2><p id="meta"></p>
<section id="target"><h3>Training target Y</h3><ul id="labels"></ul><p id="mask"></p></section>
<h3>Doctor reasoning</h3><p id="reason" class="text"></p>
<details><summary id="worktitle">Previous workup</summary><div id="work" class="text"></div></details>
<details><summary>History available at this turn</summary><div id="history" class="text"></div></details>
<details><summary>Logged action and label source</summary><div id="raw" class="text"></div><div id="trace"></div></details>
<p id="error"></p></article></main>
<p><a href="dataset.md">Dataset and loss</a> · <a href="train.jsonl">Full JSONL</a> · <a href="training_index.csv">Training index</a> · <a href="actions.json">Action menu</a></p>
"""

JS="""
const $=id=>document.getElementById(id);
const perPage=25;
let matches=[],page=0,selected=-1,chunkId=-1,chunkData=null,request=0;
function element(tag,text){const e=document.createElement(tag);e.textContent=text;return e;}
function results(){
  const query=$('find').value.trim().toLowerCase();
  const source=$('origin').value, status=$('status').value, size=$('size').value;
  matches=[];
  entries.forEach(([pmc,t,src,ok,ys],i)=>{
    if(source&&source!==src||status!==''&&Number(status)!==ok) return;
    if(size==='multi'&&ys.length<2||size==='one'&&ys.length!==1||size==='empty'&&ys.length) return;
    if(query&&String(i+1)!==query&&!pmc.toLowerCase().includes(query)&&!ys.some(j=>menu[j].toLowerCase().includes(query))) return;
    matches.push(i);
  });
  page=0;
  if(!matches.includes(selected)) selected=matches.length?matches[0]:-1;
  if(selected>=0) page=Math.floor(matches.indexOf(selected)/perPage);
  list();
  if(selected>=0) show(selected);
  else {request++;$('title').textContent='No matching turns';for(const id of ['meta','mask','reason','work','history','raw','trace','labels','error']) $(id).replaceChildren();$('worktitle').textContent='Previous workup';}
}
function list(){
  $('count').textContent=matches.length?(page*perPage+1)+'–'+Math.min((page+1)*perPage,matches.length)+' of '+matches.length.toLocaleString():'0 turns';
  $('prev').disabled=page===0;$('next').disabled=(page+1)*perPage>=matches.length;
  const buttons=matches.slice(page*perPage,(page+1)*perPage).map(i=>{
    const [pmc,t,src]=entries[i];const b=element('button',pmc+' · turn '+t+' · '+src);
    if(i===selected){b.classList.add('active');b.setAttribute('aria-current','true');}
    b.onclick=()=>{selected=i;list();show(i);};return b;});
  $('hits').replaceChildren(...buttons);
}
async function show(i){
  const id=++request;
  try{
    const n=Math.floor(i/chunkSize);
    let data=chunkData;
    if(n!==chunkId){
      const str=atob($('block'+n).textContent);
      const bytes=Uint8Array.from(str,c=>c.charCodeAt(0));
      const input=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      const unpacked=await new Response(input).text();
      data=unpacked.trimEnd().split('\\n').map(l=>JSON.parse(l));
      if(id!==request) return;
      chunkId=n;chunkData=data;
    }
    const r=data[i%chunkSize],o=r.origin;
    $('title').textContent=r.pmcid+' / turn '+r.turn;
    $('meta').textContent='Training row '+(i+1).toLocaleString()+' · '+(o.kind==='RL'?o.run+' · step '+o.global_step:'SFT teacher');
    $('labels').replaceChildren(...(r.target.length?r.target:['Empty set']).map(a=>element('li',a)));
    $('mask').textContent=r.complete?'Complete mapping. All other categories have label 0.':'Partial mapping. Unlisted categories are masked.';
    $('reason').textContent=r.reasoning;$('history').textContent=r.history;
    $('worktitle').textContent='Previous workup ('+r.prior_workup.length+')';
    $('work').textContent=r.prior_workup.map(s=>'Turn '+s.turn+'  '+s.orders.join(', ')+'\\n'+s.result).join('\\n\\n')||'No prior workup.';
    $('raw').textContent=r.logged_verb+' '+JSON.stringify(r.logged_payload)+'\\nLabel rule: '+r.source+(r.unresolved.length?'\\nUnresolved: '+r.unresolved.join(', '):'');
    const link=element('a',o.episode_file+' · line '+o.episode_line);link.href='../../'+o.episode_file;
    $('trace').replaceChildren(link);$('error').textContent='';
  }catch(error){if(id===request)$('error').textContent=String(error);}
}
for(const id of ['find','origin','status','size']) $(id).addEventListener('input',results);
$('prev').onclick=()=>{page--;list();};$('next').onclick=()=>{page++;list();};
$('summary').textContent=entries.length.toLocaleString()+' training turns across 3,719 published cases. Targets encode the immediate written plan.';
selected=entries.findIndex(e=>e[0]==='PMC5177716'&&e[1]===11);results();
"""


def main():
    menu=json.loads((OUT/"actions.json").read_bytes())
    index={a:i for i,a in enumerate(menu)}
    data=OUT/"training_dataset.html"
    temp=data.with_suffix(".html.tmp")
    entries=[]
    chunk_size=128
    with temp.open("w",encoding="utf-8",newline="\n") as dest, (OUT/"train.jsonl").open("rb") as f:
        dest.write(PAGE)
        block=0
        while True:
            lines=[line for _,line in zip(range(chunk_size),f)]
            if not lines:
                break
            for line in lines:
                r=json.loads(line)
                entries.append([r["pmcid"],r["turn"],r["origin"]["kind"],int(r["complete"]),[index[a] for a in r["target"]]])
            data64=base64.b64encode(gzip.compress(b"".join(lines),compresslevel=5,mtime=0)).decode("ascii")
            dest.write(f'<script id="block{block}" type="application/octet-stream">{data64}</script>\n')
            block+=1
        dest.write('<script>const menu='+json.dumps(menu)+',chunkSize='+str(chunk_size)+',entries='+json.dumps(entries,separators=(",",":"))+';\n')
        dest.write(JS+'</script></html>\n')
    temp.replace(data)
    print(f"{len(entries)} training rows in {block} blocks, {data.stat().st_size:,} bytes",flush=True)


if __name__=="__main__":
    main()
