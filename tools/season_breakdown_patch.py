"""Session 61 (2026-11-29, user request, display only): player page > This season gets
  "What's in his season rating": every box stat behind the season rating, grouped by skill, his number vs league and the
  points per 100 it adds (rows add up to the season rating), and
  "Season totals": the counting stats (totals + per game) the rating is built from.
Data: latest.json players[].sc (18 feature contributions), .sx (season counts), top-level sxl (cols, feats, league rates, k).
Applies the same edits to the template (work/code/dash_v2.html) and the built page (site/index.html). Run once; refuses to reapply."""
import sys
FILES = ["work/code/dash_v2.html", "site/index.html"]
CSS = (".gld div{display:flex;flex-direction:column} .gld span{font-size:11px;color:var(--muted)} .gld b{font-family:var(--cond);font-size:17px;font-weight:600}")
JS_ANCHOR = "  // 4. game log, newest first\n"
JS = r"""  // 3b. what's in the season rating (2026-11-29): every box stat behind it, by skill (latest.json sc / sx / sxl)
  const XL=SZ&&SZ.sxl;
  if(XL&&z.sc&&z.sx){
    const x={}; XL.cols.forEach((c,i)=>x[c]=z.sx[i]); const L=XL.lg, F=XL.feats, scv={}; F.forEach((f,i)=>scv[f]=z.sc[i]);
    const po=x.poss_off/100, pdf=x.poss_def/100, r1=v=>v==null||!isFinite(v)?'–':v.toFixed(1);
    const pc=(m,a)=>a>0?(m/a*100).toFixed(1)+'%':'–';
    const RW={o_3eff:[pc(x.fg3m,x.fg3a),`${x.fg3m}-${x.fg3a}`,(L.p3*100).toFixed(1)+'%'], o_3vol:[r1(x.fg3a/po),`${x.fg3a} attempts`,r1(L.fg3a)],
      o_rimeff:[pc(x.rim_fgm,x.rim_fga),`${x.rim_fgm}-${x.rim_fga}`,(L.prim*100).toFixed(1)+'%'], o_rimvol:[r1(x.rim_fga/po),`${x.rim_fga} attempts`,r1(L.rim_fga)],
      o_mideff:[pc(x.mid_fgm,x.mid_fga),`${x.mid_fgm}-${x.mid_fga}`,(L.pmid*100).toFixed(1)+'%'], o_midvol:[r1(x.mid_fga/po),`${x.mid_fga} attempts`,r1(L.mid_fga)],
      o_fteff:[pc(x.ftm,x.fta),`${x.ftm}-${x.fta}`,(L.pft*100).toFixed(1)+'%'], o_ftvol:[r1(x.fta/po),`${x.fta} attempts`,r1(L.fta)],
      o_unast:[r1((x.fgm-x.astd_fgm)/po),`${x.fgm-x.astd_fgm} of ${x.fgm} makes`,r1(L.fgm-L.astd_fgm)], o_ast:[r1(x.ast/po),`${x.ast} total`,r1(L.ast)],
      o_tov:[r1(x.tov/po),`${x.tov} total`,r1(L.tov)], o_oreb:[r1(x.oreb/po),`${x.oreb} total`,r1(L.oreb)],
      d_dreb:[r1(x.dreb/pdf),`${x.dreb} total`,r1(L.dreb)], d_blk:[r1(x.blk/pdf),`${x.blk} total`,r1(L.blk)],
      d_opprim:[fmt(x.d_opprim,1),'vs average','0.0'], d_stl:[r1(x.stl/pdf),`${x.stl} total`,r1(L.stl)],
      d_pf:[r1(x.pf/pdf),`${x.pf} total`,r1(L.pf)], d_oppxq:[fmt(x.d_oppxq,1),'vs average','0.0']};
    const SKS={d_opprim:'Opp. rim finishing, on court',d_oppxq:'Opp. shot quality, on court',o_mideff:'Non-rim 2s accuracy',o_fteff:'FT accuracy',o_ftvol:'FT volume'};
    const cell=v=>`<td class="num ${cls(v)}">${fmt(v,2)}</td>`;
    let rows='', tot=0;
    GROUPS.slice(0,2).forEach(([gname,cs])=>{ let gs=0, gr='';
      cs.forEach(c=>{ const fs=F.filter(f=>M.comp_of[f]===c), sub=fs.reduce((a,f)=>a+scv[f],0); gs+=sub;
        const one=fs.length===1, st=f=>`<td class="num">${RW[f][0]}<small>${esc(RW[f][1])}</small></td><td class="num">${RW[f][2]}</td>`;
        if(one){ const f=fs[0]; gr+=`<tr class="sb1"><td><span class="sw" style="background:var(--c-${c})"></span>${LABEL[c]}<small>${SKF[f]}</small></td>${st(f)}${cell(sub)}</tr>`; }
        else { gr+=`<tr class="sbh"><td colspan="3"><span class="sw" style="background:var(--c-${c})"></span>${LABEL[c]}</td>${cell(sub)}</tr>`;
          fs.forEach(f=>{ gr+=`<tr class="sbf"><td>${SKS[f]||SKF[f]}</td>${st(f)}${cell(scv[f])}</tr>`; }); } });
      tot+=gs; rows+=`<tr class="grp"><td colspan="3">${gname}</td>${cell(gs)}</tr>${gr}`; });
    if(Math.abs(XL.k)>=0.005) rows+=`<tr class="sbf"><td>League re-centering</td><td></td><td></td>${cell(XL.k)}</tr>`;
    rows+=`<tr class="grp tot"><td colspan="3">Season rating</td>${cell(z.sr)}</tr>`;
    out+=sec("What's in his season rating",`<div class="sbx"><table><colgroup><col><col class="c2"><col class="c3"><col class="c4"></colgroup>
      <thead><tr><th>Stat</th><th>His season<small>per 100</small></th><th>League</th><th>Pts per 100</th></tr></thead><tbody>${rows}</tbody></table></div>
      <p class="note" style="margin:8px 0 0">Every box stat in the season rating, grouped by skill, with the points per 100 possessions it adds vs an average player (same weights as his projection; rows add up to the season rating, give or take rounding). Rates are per 100 of his offensive or defensive possessions (${Math.round(x.poss_off)} / ${Math.round(x.poss_def)} so far). Accuracy counts makes above the league rate on his attempts, so few attempts add little either way. Volume rows can be negative: shooting more non-rim 2s costs a little even before the makes. The two on-court rows are how opponents shoot while he plays (lower is better for him). Whole season (same games as the totals below), not the game filter above; hustle stats and lineup results aren't in it.</p>`,
      `<span class="num ${cls(z.sr)}" style="font-size:18px;font-weight:700">${fmt(z.sr,2)}</span>`);
    // season totals: the counting stats behind it
    const gp=x.gp, T=(l,v,pg=true,sub='')=>`<div><span>${l}</span><b>${v}</b><small>${sub||(pg&&gp?(+v/gp).toFixed(1)+' per game':'&nbsp;')}</small></div>`;
    const mk=(m,a)=>`${m}-${a}`, pcs=(m,a)=>a>0?(m/a*100).toFixed(1)+'%':'–';
    const tsa=x.fga+0.44*x.fta, lagN=n0-gp;
    out+=sec('Season totals',`<div class="stot">${[
      T('Games',gp,false,`${x.gs} start${x.gs===1?'':'s'}`), T('Minutes',x.min), T('Points',x.pts), T('TS%',tsa>0?(x.pts/(2*tsa)*100).toFixed(1):'–',false),
      T('FG',mk(x.fgm,x.fga),false,pcs(x.fgm,x.fga)), T('3P',mk(x.fg3m,x.fg3a),false,pcs(x.fg3m,x.fg3a)), T('At the rim',mk(x.rim_fgm,x.rim_fga),false,pcs(x.rim_fgm,x.rim_fga)), T('Non-rim 2s',mk(x.mid_fgm,x.mid_fga),false,pcs(x.mid_fgm,x.mid_fga)),
      T('FT',mk(x.ftm,x.fta),false,pcs(x.ftm,x.fta)), T('Unassisted makes',x.fgm-x.astd_fgm,false,`of ${x.fgm} makes`), T('Assists',x.ast), T('Turnovers',x.tov),
      T('Off. rebounds',x.oreb), T('Def. rebounds',x.dreb), T('Steals',x.stl), T('Blocks',x.blk),
      T('Fouls',x.pf), T('+/−',(x.pm>0?'+':x.pm<0?'−':'')+Math.abs(x.pm),false,gp?`${fmt(x.pm/gp)} per game`:''), T('Possessions',Math.round((x.poss_off+x.poss_def)/2),false,`${Math.round(x.poss_off)} off · ${Math.round(x.poss_def)} def`)].join('')}</div>
      <p class="note" style="margin:8px 0 0">Whole season${lagN>0?`, through the last nightly rating update (the game log above already has ${lagN} more game${lagN>1?'s':''})`:''}. Shot zones from play-by-play: at the rim = within about 4 feet; non-rim 2s = everything else inside the arc. Rim, non-rim and 3P add up to FG.</p>`);
  }
"""
EDITS = [
 (CSS, CSS + "\n"
  ".sbx{max-width:640px} .sbx table{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed}\n"
  ".sbx col.c2{width:6.6rem} .sbx col.c3{width:4.4rem} .sbx col.c4{width:4.6rem}\n"
  ".sbx th{background:none;color:var(--muted);font-weight:600;text-align:right;padding:2px 4px 4px;font-size:11.5px;vertical-align:bottom;border-bottom:1px solid var(--rule);white-space:normal}\n"
  ".sbx th:first-child,.sbx td:first-child{text-align:left;padding-left:0}\n"
  ".sbx td{padding:5px 4px 4px;text-align:right;border-top:1px solid var(--rule);vertical-align:top;background:none;white-space:normal;overflow-wrap:anywhere;font-family:var(--text);letter-spacing:0}\n"
  ".sbx th small{display:block;font-weight:400} .sbx td small{display:block;color:var(--muted);font-size:11px;font-weight:400}\n"
  ".sbx tr.grp td{font-weight:700;background:var(--soft);padding-top:6px} .sbx tr.grp td:first-child{padding-left:4px} .sbx tr.tot td{font-size:14px}\n"
  ".sbx tr.sbh td{font-weight:600;border-bottom:0} .sbx tr.sb1 td:first-child{font-weight:600}\n"
  ".sbx tr.sbf td{border-top:0;padding-top:1px} .sbx tr.sbf td:first-child{padding-left:16px}\n"
  ".sbx .sw{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;vertical-align:0}\n"
  ".stot{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px 10px;max-width:640px}\n"
  ".stot div{display:flex;flex-direction:column;min-width:0} .stot span{font-size:11px;color:var(--muted)} .stot b{font-family:var(--cond);font-size:18px;font-weight:600}\n"
  ".stot small{font-size:11px;color:var(--muted)}\n"
  "@media (max-width:430px){ .stot{grid-template-columns:repeat(3,minmax(0,1fr))} .sbx col.c2{width:5.9rem} .sbx col.c3{width:3.9rem} .sbx col.c4{width:4.1rem} .sbx table{font-size:12.5px} }"),
 (JS_ANCHOR, JS + JS_ANCHOR),
]
for f in FILES:
    s = open(f).read()
    if "What's in his season rating" in s: sys.exit(f"{f}: already patched")
    for a, b in EDITS:
        if s.count(a) != 1: sys.exit(f"{f}: anchor count {s.count(a)}: {a[:60]}")
        s = s.replace(a, b)
    open(f, "w").write(s); print("patched", f)
