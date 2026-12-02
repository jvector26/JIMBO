"""Session 64 (2026-12-02, user request, display only): player page restructure.
Tabs This season | Projection | Career -> This season | Rating.
- Header: Overall (rank), Season rating (in season, once he has one), Adds to team. Other cards move into Rating.
- Rating tab, top to bottom: rating cards (box/lineup splits, minutes) -> Strengths and weaknesses -> Rating by season
  chart (Show: Total / Offense vs defense / Lineup effect, plus the skill picked from a skill drill-down) -> Comps
  (closest comps + next three seasons together, always shown) -> folded: How the rating is built, Season by season
  table, Where the rookie baseline comes from.
- Skill drill-down gets "See <skill> by season" which switches the chart to that skill and scrolls to it.
Applies to work/code/dash_v2.html and site/index.html. Run once; refuses to reapply."""
import sys
FILES = ["work/code/dash_v2.html", "site/index.html"]
R = []  # (old, new) exact, each must occur once

# --- header: three cards; the rest go to the Rating tab
R.append(("""  ${injCard(r)}<div class="cards">
    <div class="card"><div class="k">Overall</div><div class="v ${r.o.r!=null?'ov':cls(r.tot)}">${fmt(r.tot)}</div><div class="s">${rank?`#${rank} of ${rostered.length}`:'not on a roster'}</div></div>
    ${[""",
"""  ${injCard(r)}<div class="cards pvhc">
    <div class="card"><div class="k">Overall</div><div class="v ${r.o.r!=null?'ov':cls(r.tot)}">${fmt(r.tot)}</div><div class="s">${rank?`#${rank} of ${rostered.length}`:'not on a roster'}</div></div>
    ${(()=>{ const z=SEASON&&ZP?ZP.get(k):null; if(!z||z.sr==null) return ''; const rk=(typeof seasonRank==='function')?seasonRank().get(k):null;
      return `<div class="card"><div class="k">Season rating</div><div class="v ${cls(z.sr)}">${fmt(z.sr)}</div><div class="s">${rk?`#${rk} by points added`:'this season, pure'}</div></div>`; })()}
    ${r.t!=='FA'?`<div class="card"><div class="k">Adds to team</div><div class="v ${cls(gv.add)}">${fmt(gv.add,2)}</div><div class="s">net rating points</div></div>`:''}
  </div>`;
  const hTop=h; h=`<div class="cards">${["""))
R.append(("""    <div class="card"><div class="k">${SEASON&&ANYPLAYED?'Minutes left':'Projected minutes'}</div><div class="v">${Math.round(r.min).toLocaleString()}</div><div class="s">${Math.round(g)} games × ${mpg.toFixed(1)} min</div></div>
    ${r.t!=='FA'?`<div class="card"><div class="k">Adds to team</div><div class="v ${cls(gv.add)}">${fmt(gv.add,2)}</div><div class="s">net rating points</div></div>`:''}
  </div>""",
"""    <div class="card"><div class="k">${SEASON&&ANYPLAYED?'Minutes left':'Projected minutes'}</div><div class="v">${Math.round(r.min).toLocaleString()}</div><div class="s">${Math.round(g)} games × ${mpg.toFixed(1)} min</div></div>
  </div>"""))
R.append(("""`<p class="fivenote">Overall also includes: ${fr.join(' · ')}.</p>`:''; })()}`;
  const hTop=h; h='';""",
"""`<p class="fivenote">Overall also includes: ${fr.join(' · ')}.</p>`:''; })()}`;
  const hCards=h; h='';"""))

# --- build table goes into a fold; skill bars get their own section
R.append(("""  h+=`<div class="pvsec"><h3>How the 2026-27 rating is built</h3><p class="note">Points per 100 possessions over an average player.${p.fx==null?` Box-score, lineup and age parts include the ×${M.slope.toFixed(3)} calibration.`:''}</p><table class="build"><tbody>${rowsB}</tbody></table>`;
  if(p.fx==null) h+=skillBars(pa,p);
  h+=`</div>`;
  h+=compsHTML(k,p);""",
"""  const hSkills=p.fx==null?`<div class="pvsec pvsk">${skillBars(pa,p)}</div>`:'';
  const hBuild=fold('build','How the 2026-27 rating is built',`<p class="note">Points per 100 possessions over an average player.${p.fx==null?` Box-score, lineup and age parts include the ×${M.slope.toFixed(3)} calibration.`:''}</p><table class="build"><tbody>${rowsB}</tbody></table>`);
  const hCmp=compsHTML(k,p), hOut=p.fx==null&&D.cmp&&D.cmp[k]&&D.cmp[k].fut.some(Boolean)?outlookHTML(D.cmp[k].fut,r.mtot):'';
  const hComps=hCmp||hOut?`<div class="pvsec"><h3>Comps</h3>${hCmp}${hOut}</div>`:'';"""))
# rookie college profile -> fold
R.append(("""      h+=`<div class="pvsec"><h3>Where the rookie baseline comes from</h3><p class="note">Pick ${rook.pick}. His last college season""",
"""      h+=fold('rook','Where the rookie baseline comes from',`<p class="note">Pick ${rook.pick}. His last college season"""))
R.append(("""then ×${M.slope.toFixed(3)} calibration. An average first-round rookie comes out near ${(+RV.col_a).toFixed(2)}.</p></div>`;
    } else h+=`<div class="pvsec"><h3>Where the rookie baseline comes from</h3><p class="note">Pick ${rook.pick}, no college data (international or other path): baseline from draft slot and draft age.</p></div>`;
  }
  const hProj=h; h='';""",
"""then ×${M.slope.toFixed(3)} calibration. An average first-round rookie comes out near ${(+RV.col_a).toFixed(2)}.</p>`);
    } else h+=fold('rook','Where the rookie baseline comes from',`<p class="note">Pick ${rook.pick}, no college data (international or other path): baseline from draft slot and draft age.</p>`);
  }
  const hRook=h; h='';"""))

# --- chart: fewer Show options; split chart and table; outlook moved to Comps
R.append(("""    const opts=[['all','All components'],['od','Offense vs defense'],['lineup','Lineup effect'],['aging','Age adjustment']].concat(M.components.map(c=>[c,LABEL[c]]));""",
"""    if(!['all','od','lineup'].includes(pvMode)&&!M.components.includes(pvMode)) pvMode='all';
    const opts=[['all','Total'],['od','Offense vs defense'],['lineup','Lineup effect']].concat(M.components.includes(pvMode)?[[pvMode,LABEL[pvMode]]]:[]);"""))
R.append(("""    h+=`<div class="pvsec"><h3>Career by season</h3><p class="note">""",
"""    h+=`<div class="pvsec" id="pvChart"><h3>Rating by season</h3><p class="note">"""))
R.append(("""The dashed bar is the 2026-27 projection${pvMode==='all'||pvMode==='od'?', which uses the 3-season lineup average and adds age':''}.</p>""",
"""The dashed bar is the 2026-27 projection${pvMode==='all'||pvMode==='od'?', which uses the 3-season lineup average and adds age; grey bars after it are the outlook from his comps (see Comps)':''}.${M.components.includes(pvMode)?' To see another skill, open it under Strengths and weaknesses.':''}</p>"""))
R.append(("""      ${(pvMode==='all'||pvMode==='od')&&p.fx==null&&D.cmp&&D.cmp[k]&&D.cmp[k].fut.some(Boolean)?outlookHTML(D.cmp[k].fut,proj.net):''}
      ${pvMode==='aging'?`<p class="note" style="margin-top:4px">The league-wide age curve, not measured for him: the average extra change players of that age showed beyond their recent ratings. The projection uses his age group for 2026-27.</p>`:''}
      <div class="tbl" style="margin:10px 0 4px">""",
"""</div>`;
    h+=fold('ctab','Season by season',`${pvMode!=='all'?`<p class="note">Columns follow the chart's Show setting (${esc((opts.find(o=>o[0]===pvMode)||[0,''])[1])}).</p>`:''}<div class="tbl" style="margin:4px 0 4px">"""))
R.append(("""and league re-centering.</p></div>`;
  } else h+=`<div class="pvsec"><h3>Career by season</h3><p class="note">No NBA seasons yet.</p></div>`;
  const hCareer=h;""",
"""and league re-centering.</p>`);
  } else h+=`<div class="pvsec"><h3>Rating by season</h3><p class="note">No NBA seasons yet.</p></div>`;
  const hChart=h;
  const hRating=hCards+hSkills+hChart.replace(/<details[\\s\\S]*$/,'')+hComps+hBuild+(hChart.match(/<details[\\s\\S]*$/)||[''])[0]+hRook;"""))

# --- tabs
R.append(("""    if(!pvTab) pvTab=((ZP&&ZP.get(k)||{}).gp>0)?'season':'proj';
    const T=[['season','This season'],['proj','Projection'],['career','Career']];""",
"""    if(pvTab!=='season'&&pvTab!=='rating') pvTab=((ZP&&ZP.get(k)||{}).gp>0)?'season':'rating';
    const T=[['season','This season'],['rating','Rating']];"""))
R.append(("""      `<div class="pvpane" role="tabpanel" id="pvp-proj" aria-labelledby="pvt-proj"${pvTab!=='proj'?' hidden':''}>${hProj}</div>`+
      `<div class="pvpane" role="tabpanel" id="pvp-career" aria-labelledby="pvt-career"${pvTab!=='career'?' hidden':''}>${hCareer}</div>`;""",
"""      `<div class="pvpane" role="tabpanel" id="pvp-rating" aria-labelledby="pvt-rating"${pvTab!=='rating'?' hidden':''}>${hRating}</div>`;"""))
R.append(("""  } else h=hTop+hProj+hCareer;""", """  } else h=hTop+hRating;"""))

# --- comps section pieces become sub-blocks of one "Comps" section
R.append(("""  return `<div class="pvsec" style="margin-top:8px"><h3>Next three seasons, from his comps</h3><p class="note">""",
"""  return `<div class="cmpblk"><h4>Next three seasons</h4><p class="note">"""))
R.append(("""  return `<div class="pvsec"><h3>Closest comps</h3><p class="note">""",
"""  return `<div class="cmpblk"><h4>Closest comps</h4><p class="note">"""))
R.append(("""<p class="note">How his 50 closest comps changed from their first season to their second, third and fourth, added to today's rating. In the chart, the light band""",
"""<p class="note">How his 50 closest comps changed from their first season to their second, third and fourth, added to today's rating. In the Rating by season chart (Total or Offense vs defense), the light band"""))

# --- skill drill-down: jump to the chart for that skill
R.append(("""  return `<table><colgroup><col class="c1"><col class="c2"><col class="c3"><col class="c4"></colgroup><thead><tr><th>Stat</th><th>Projection</th><th>${yl}</th>""",
"""  const byS=h&&h.s&&h.s.length?`<p class="skby"><button class="linkbtn" data-pvmode="${c}">See ${LABEL[c].toLowerCase()} by season ↓</button></p>`:'';
  return byS+`<table><colgroup><col class="c1"><col class="c2"><col class="c3"><col class="c4"></colgroup><thead><tr><th>Stat</th><th>Projection</th><th>${yl}</th>"""))

# --- events
R.append(("""    if(pvTab==='career'){ const cc=$('pv').querySelector('.cchart'); if(cc) cc.scrollLeft=cc.scrollWidth; } return; }""",
"""    if(pvTab==='rating'){ const cc=$('pv').querySelector('.cchart'); if(cc) cc.scrollLeft=cc.scrollWidth; } return; }
  const pm=e.target.closest('[data-pvmode]');
  if(pm){ pvMode=pm.dataset.pvmode; renderPV(); const ch=$('pvChart'); if(ch) ch.scrollIntoView({behavior:'smooth',block:'start'}); return; }"""))
R.append(("""$('pv').addEventListener('change',e=>{ if(e.target.id==='pvMode'){ pvMode=e.target.value; renderPV(); } });""",
"""$('pv').addEventListener('change',e=>{ if(e.target.id==='pvMode'){ pvMode=e.target.value; renderPV(); } });
$('pv').addEventListener('toggle',e=>{ const d=e.target; if(d.dataset&&d.dataset.fold) d.open?pvFold.add(d.dataset.fold):pvFold.delete(d.dataset.fold); },true);"""))

# --- fold helper + state (next to the skill drill-down state)
R.append(("""const pvSkOpen=new Set();\n""",
"""const pvSkOpen=new Set(), pvFold=new Set();   // pvFold: which folded Rating sections are open (2026-12-02)
function fold(id,title,body){ return `<details class="pvsec pvfold" data-fold="${id}"${pvFold.has(id)?' open':''}><summary><h3>${title}</h3><span class="chev" aria-hidden="true">▸</span></summary>${body}</details>`; }
"""))
# reset per player: chart mode + folds
R.append(("""if(pvKey!==k){ pvSkOpen.clear();""", """if(pvKey!==k){ pvSkOpen.clear(); pvFold.clear(); pvMode='all';"""))

CSS_ANCHOR = ".skhd{"
CSS = (".pvfold>summary{list-style:none;cursor:pointer;display:flex;align-items:center;justify-content:space-between;gap:10px;min-height:32px}"
       " .pvfold>summary::-webkit-details-marker{display:none} .pvfold>summary h3{margin:0}"
       " .pvfold>summary .chev{color:var(--muted);transition:transform .15s} .pvfold[open]>summary .chev{transform:rotate(90deg)}"
       " .pvfold[open]>summary{margin-bottom:6px} .pvfold:not([open]){padding-bottom:12px}"
       " .pvsk .skhd{margin-top:0} .cmpblk+.cmpblk{margin-top:14px;padding-top:12px;border-top:1px solid var(--rule)} .cmpblk h4{margin:4px 0 2px;font-size:15px}"
       " .skby{margin:2px 0 8px} .skby .linkbtn{min-height:32px}"
       " .cards.pvhc{grid-template-columns:repeat(auto-fit,minmax(100px,1fr))}\n")

for fn in FILES:
    s = open(fn).read()
    if "pvFold" in s: sys.exit(f"{fn}: already patched")
    for old, new in R:
        n = s.count(old)
        assert n == 1, (fn, n, old[:120])
        s = s.replace(old, new)
    i = s.index(CSS_ANCHOR); s = s[:i] + CSS + s[i:]
    open(fn, "w").write(s); print("patched", fn)
