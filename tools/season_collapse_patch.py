"""Session 63 (2026-12-01, user request, display only): collapse "What's in his season rating" (This season tab) into
skill bars like the projection's "Strengths and weaknesses" (best to worst, points per 100), with an Offense / Defense
line above, and tap-to-open per-stat tables (his season, league, pts per 100) underneath each bar.
Applies to work/code/dash_v2.html and site/index.html. Run once; refuses to reapply."""
import sys
FILES = ["work/code/dash_v2.html", "site/index.html"]
START = "    const cell=v=>`<td class=\"num ${cls(v)}\">${fmt(v,2)}</td>`;\n    let rows='', tot=0;\n    GROUPS.slice(0,2)"
END = "    // season totals: the counting stats behind it\n"
NEW = r"""    const cell=v=>`<td class="num ${cls(v)}">${fmt(v,2)}</td>`;
    // collapsed view (2026-12-01): one bar per skill, best to worst; tap a bar for the stats behind it
    const sk=[], gsum={};
    GROUPS.slice(0,2).forEach(([gname,cs])=>{ gsum[gname]=0;
      cs.forEach(c=>{ const fs=F.filter(f=>M.comp_of[f]===c); if(!fs.length) return; const v=fs.reduce((a,f)=>a+scv[f],0); gsum[gname]+=v; sk.push({c,fs,v}); }); });
    sk.sort((a,b)=>b.v-a.v);
    const mp=Math.max(0,...sk.map(s=>s.v)), mn=Math.max(0,...sk.map(s=>-s.v)), span=(mp+mn)||1, zz=mn/span*100;
    const ACC=['o_3eff','o_rimeff','o_mideff','o_fteff'];
    let prevPos=null;
    const bars=sk.map(({c,fs,v})=>{ const w=Math.abs(v)/span*100, pos=v>0, brk=prevPos===true&&!pos?' brk':''; prevPos=pos;
      const op=pvSeaSkOpen.has(c);
      let tr='';
      fs.forEach(f=>{ tr+=`<tr><td>${SKS[f]||SKF[f]}</td><td class="num">${RW[f][0]}<small>${esc(RW[f][1])}</small></td><td class="num">${RW[f][2]}</td>${cell(scv[f])}</tr>`; });
      if(fs.length>1) tr+=`<tr class="tot"><td colspan="3">${LABEL[c]}</td>${cell(v)}</tr>`;
      const nt=[];
      if(fs.some(f=>ACC.includes(f))) nt.push('Accuracy counts makes above the league rate on his attempts, so few attempts add little either way.');
      if(fs.includes('o_midvol')) nt.push('Volume can be negative: shooting more non-rim 2s costs a little even before the makes.');
      if(fs.some(f=>f==='d_opprim'||f==='d_oppxq')) nt.push('On-court rows are how opponents shoot while he plays, vs average (lower is better for him).');
      const det=`<li class="skd sbx" data-sskd="${c}"${op?'':' hidden'}><table><colgroup><col><col class="c2"><col class="c3"><col class="c4"></colgroup>
        <thead><tr><th>Stat</th><th>His season<small>per 100</small></th><th>League</th><th>Pts per 100</th></tr></thead><tbody>${tr}</tbody></table>${nt.length?`<p class="note">${nt.join(' ')}</p>`:''}</li>`;
      return `<li class="skr tap${brk}${op?' open':''}" data-ssk="${c}" role="button" tabindex="0" aria-expanded="${op}"><span class="skl">${LABEL[c]}<span class="chev" aria-hidden="true">▸</span></span><span class="skb"><span class="skz" style="left:${zz}%"></span><span class="skf" style="${pos?`left:${zz}%`:`left:${zz-w}%`};width:${Math.max(w,0.6)}%;background:var(--c-${c})"></span></span><b class="skv ${cls(v)}">${fmt(v,2)}</b></li>${det}`; }).join('');
    const gl=Object.entries(gsum).map(([g,v])=>`<span>${g} <b class="num ${cls(v)}">${fmt(v,2)}</b></span>`).join('')
      +(Math.abs(XL.k)>=0.005?`<span>League re-centering <b class="num ${cls(XL.k)}">${fmt(XL.k,2)}</b></span>`:'');
    out+=sec("What's in his season rating",`<div class="sbsum">${gl}</div><ol class="sk">${bars}</ol>
      <p class="note" style="margin:8px 0 0">Points per 100 each skill adds this season vs an average player, best to worst; tap a skill for the box stats behind it. Whole season box score (${Math.round(x.poss_off)} off / ${Math.round(x.poss_def)} def possessions), not the game filter above; same weights as his projection.</p>`,
      `<span class="num ${cls(z.sr)}" style="font-size:18px;font-weight:700">${fmt(z.sr,2)}</span>`);
"""
CSS_ANCHOR = ".sbx .sw{"
CSS = (".sbsum{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13.5px;color:var(--muted);margin:2px 0 6px}"
       " .sbsum b{font-family:var(--cond);font-size:16px;margin-left:4px;color:var(--ink)} .sbsum b.pos{color:var(--pos)} .sbsum b.neg{color:var(--neg)}"
       " .skd.sbx{max-width:760px} .skd.sbx tr.tot td{font-weight:700}\n")
TOG_OLD = "function skToggle(li){ const c=li.dataset.sk, p=byKey.get(pvKey); if(!c||!p) return;\n"
TOG_NEW = ("const pvSeaSkOpen=new Set();\n"
           "function skToggle(li){ const sc=li.dataset.ssk; if(sc){ const d=li.nextElementSibling; if(!d||d.dataset.sskd!==sc) return;\n"
           "    const op=d.hidden; d.hidden=!op; op?pvSeaSkOpen.add(sc):pvSeaSkOpen.delete(sc); li.classList.toggle('open',op); li.setAttribute('aria-expanded',String(op)); return; }\n"
           "  const c=li.dataset.sk, p=byKey.get(pvKey); if(!c||!p) return;\n")
CLR_OLD = "if(pvKey!==k){ pvSkOpen.clear();"
CLR_NEW = "if(pvKey!==k){ pvSkOpen.clear(); pvSeaSkOpen.clear();"
for fn in FILES:
    s = open(fn).read()
    if "pvSeaSkOpen" in s: sys.exit(f"{fn}: already patched")
    a = s.index(START); b = s.index(END, a)
    s = s[:a] + NEW + s[b:]
    for old, new in [(TOG_OLD, TOG_NEW), (CLR_OLD, CLR_NEW)]:
        assert s.count(old) == 1, (fn, old); s = s.replace(old, new)
    i = s.index(CSS_ANCHOR); s = s[:i] + CSS + s[i:]
    open(fn, "w").write(s); print("patched", fn)
