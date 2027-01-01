"""Make the offline HTML figure, starting from the REI-VLA repo root."""
import csv
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
pub = Path('results/joint-libero/final')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


rows = read(folder / 'pairs_by_rule.csv')
new = read(pub / 'val_sr_pairs.csv')
for row, sr in zip(rows, new, strict=True):
    assert (row['seed'], row['backbone']) == (sr['seed'], sr['backbone'])
    for arm, col in [('dense', 'dense_pct'), ('rei', 'rei_pct'), ('delta', 'delta_pp')]:
        row['best_sr_' + arm] = sr[col]
data = {'pairs': rows, 'curve': read(folder / 'common_history.csv')}
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>REI-VLA · Сравнение на Joint LIBERO</title>
<style>
*{box-sizing:border-box}body{max-width:1020px;margin:auto;background:#f6f7f5;color:#142d37;font:16px/1.48 -apple-system,BlinkMacSystemFont,Arial,sans-serif;padding:4vw}
h1{font-size:clamp(28px,5vw,43px);line-height:1.13;margin:14px 0;letter-spacing:-.03em}p{margin:8px 0 16px}
.tag,small{font-size:13px;color:#51636a}article{padding:clamp(12px,3vw,26px);background:white;border:1px solid #dce5e3;border-radius:16px;margin:20px 0}
nav{display:flex;flex-wrap:wrap;gap:6px}button{font:inherit;font-weight:600;cursor:pointer;background:white;padding:8px 13px;border:1px solid #ccd7d7;border-radius:8px;color:#244351}
button[aria-pressed=true]{color:white;background:#163e49;border-color:#163e49}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-top:1px solid #e5e9e9;padding:7px 4px;white-space:nowrap}th{font-size:13px;color:#51636a}td:first-child, th:first-child{text-align:left}
td:nth-child(3),.a{color:#175fa0}td:nth-child(4),.b{color:#00725c}
.spark{width:32%;background:linear-gradient(to right,transparent 49.6%,#809396 49.6% 50.4%,transparent 50.4%);position:relative}
i{background:currentColor;position:absolute;top:31%;height:38%;border-radius:1px}.note{font-weight:600;font-size:20px;margin-top:20px}h2{font-size:22px;margin:0 0 10px}
.charts{display:flex;gap:1em}.charts>div{flex:1;min-width:0}svg{display:block;width:100%;font-size:13px}text{fill:#4a636e}.wrap{overflow-x:auto}
@media(max-width:680px){.charts{display:block}.spark{display:none}body{font-size:14px}td{padding:7px 3px}button{font-size:13px}.note{font-size:17px}}
</style>
<main><b class="tag">JOINT LIBERO &nbsp; / &nbsp; 18 ОБУЧЕНИЙ &nbsp; / &nbsp; 40 ЗАДАЧ</b>
<h1>Как выбор весов меняет результат</h1>
<p>В каждой паре совпадают бэкбон, seed и 2 000 тестовых стартов. Переключите правило. Для каждой модели выбираются веса из её собственной истории обучения.</p>
<article><nav id="controls"></nav><div aria-live="polite"><div id="summary" class="note"></div><p id="desc"></p></div>
<div class="wrap"><table><thead><tr><th>Бэкбон</th><th>Seed</th><th class="a">Dense AE</th><th class="b">REI-VLA</th><th>Δ, п. п.</th><th class="spark"> </th></tr></thead><tbody id="scores"></tbody></table></div>
<p><small>Δ = REI-VLA − Dense AE. Разница рассчитана до округления. Синий отрезок показывает преимущество Dense AE, зелёный — REI-VLA. Всего 34 разных чекпойнта, результаты некоторых используются повторно.</small></p></article>
<article><h2>Проверки на протяжении шести эпох</h2>
<p>Среднее по девяти парам на всех 12 общих проверках. <b class="a">Dense AE</b> и <b class="b">REI-VLA + FFN</b>.</p>
<div class="charts"><div><b>Val FM · пунктиром Train FM</b><svg id="fm" viewBox="0 0 410 242"></svg></div>
<div><b>Val SR, % · больше лучше</b><svg id="sr" viewBox="0 0 410 242"></svg></div></div>
<p>Начиная с 2,5 эпохи у Dense AE ниже Val FM во всех девяти парах на каждой из восьми проверок. В 57 из этих 72 сравнений у REI-VLA выше Val SR. Это повторные измерения на тех же 80 стартах.</p>
</article>
<p class="tag">Исходный критерий — минимум Val FM за запуск. Остальные сравнения ретроспективны. Различаются расписания, бюджеты параметров и dropout между seed. Диапазон по задачам рассчитан для фиксированных весов. Данные REI-VLA · b1d77d5.</p>
</main>
<script>
const data=DATASET;
const rules=[
['full_min','Min FM за запуск','Каждая модель выбирает свой минимум за всё обучение. Во всех девяти парах Dense AE выбрала более поздние веса.',-8.82,-2.58],
['capped_min','Min FM до 4 эпох','Одинаковый предел в восемь проверок. Все девять Dense AE выбрали шаг 114 819, пять REI-VLA выбрали более ранние веса.',-2.67,4.39],
['fixed','Ровно 4 эпохи','Одинаковые 114 819 обновлений и 918 552 обучающих примера. На этом шаге Val FM у Dense AE ниже в девяти парах.',1.65,8.68],
['best_sr','Best SR до 4 эпох','Лучший SR на 80 валидационных стартах. При равенстве брали ранние веса. 14 из 18 выборов совпали со срезом на четвёртой эпохе.',1.52,8.08]];
const fmt=x=>Number(x).toFixed(2).replace('.',','), signed=x=>(x>0?'+':'')+fmt(x);
const el=id=>document.getElementById(id);
function draw(k){
 const [r,_,msg,lo,hi]=rules[k];
 const mean=key=>data.pairs.reduce((s,p)=>s+Number(p[r+'_'+key]),0)/data.pairs.length;
 const wins=data.pairs.filter(p=>p[r+'_delta']>0).length;
 el('summary').textContent='Dense AE '+fmt(mean('dense'))+'% · REI-VLA '+fmt(mean('rei'))+'% · Δ '+signed(mean('delta'))+' п. п.';
 el('desc').textContent=msg+' Победы REI-VLA — '+wins+'/9. 95% интервал по задачам от '+signed(lo)+' до '+signed(hi)+' п. п.';
 el('scores').innerHTML=data.pairs.map(p=>{
  const d=+p[r+'_delta'],x=2.8*d;
  return '<tr><td>'+p.backbone+'</td><td>'+p.seed+'</td><td>'+fmt(p[r+'_dense'])+'%</td><td>'+fmt(p[r+'_rei'])+'%</td><td>'+signed(d)+'</td><td class="spark"><i class="'+(d>0?'b':'a')+'" style="left:'+Math.min(50,50+x)+'%;width:'+Math.abs(x)+'%"></i></td></tr>';
 }).join('');
 Array.from(el('controls').children).forEach((b,j)=>b.setAttribute('aria-pressed',j===k));
}
rules.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s[1];b.onclick=()=>draw(i);el('controls').append(b)});draw(0);
function chart(id,metric,lo,hi){
 const x=i=>42+(i+1)*29,y=v=>202-180*(v-lo)/(hi-lo);
 let s='';
 for(let i=0;i<5;i++){
  const v=lo+i*(hi-lo)/4;
  s+='<path d="M42 '+y(v)+' H390" stroke="#e2e8e9"/><text x="35" y="'+(y(v)+4)+'" text-anchor="end">'+(hi<1?fmt(v):v)+'</text>';
 }
 for(let i=1;i<12;i+=2)s+='<text x="'+x(i)+'" y="221" text-anchor="middle">'+(i+1)/2+'</text>';
 s+='<text x="207" y="239" text-anchor="middle">Эпохи</text>';
 for(const [key,c] of [['dense','#175fa0'],['lora','#00725c']]){
  if(id==='fm'){
   const train=data.curve.map((p,i)=>x(i)+','+y(+p[key+'_train_fm'])).join(' ');
   s+='<polyline points="'+train+'" fill="none" stroke="'+c+'" stroke-dasharray="4 4" stroke-width="2" opacity=".8"/>';
  }
  let pts=data.curve.map((p,i)=>[x(i),y(+p[key+'_'+metric])]);
  s+='<polyline points="'+pts.map(p=>p.join(',')).join(' ')+'" fill="none" stroke="'+c+'" stroke-width="2.6"/>';
  pts.forEach(([a,b],i)=>{s+='<circle cx="'+a+'" cy="'+b+'" r="3.3" fill="'+c+'"><title>'+data.curve[i].step+' · '+fmt(data.curve[i][key+'_'+metric])+'</title></circle>'});
 }
 el(id).innerHTML=s;
}
chart('fm','val_fm',.2,.8);chart('sr','val_sr_pct',0,80);
</script></html>"""
(folder / "compare.html").write_text(page.replace("DATASET", json.dumps(data)), encoding='utf8')
