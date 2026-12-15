"""Players tab: 'Rookies' toggle (2026-12-15, session 66). Display only.
Rookie = no earlier NBA season in D.hist and not a returner (p.rt): the same rule as the player page's nbaPast.
Works in Projection, This season and Top games; stacks with team / position / search.
Turning it on sets the minutes filter to 'Any minutes' (restored on turning it off if left untouched).
Usage: python3 tools/rookie_filter_patch.py site/index.html work/code/dash_v2.html   (apply once)
"""
import sys

REPL = [
    ("  SZ.players.forEach(z=>{ if(have.has(z.k)) return;\n    D.players.push({k:z.k, n:z.n||z.k, t:z.t, r:'L', a:null, mm:0, note:'joined in season', ps:z.pos||3, fx:z.r_pre, g:0, mpg:z.me||0}); });",
     "  // every player with no NBA record gets the same flat unrated pre-rating: the most common r_pre (rookie filter)\n  const cnt=new Map(); SZ.players.forEach(z=>cnt.set(z.r_pre,(cnt.get(z.r_pre)||0)+1));\n  const unr=[...cnt].sort((a,b)=>b[1]-a[1])[0]; const UNR=unr&&unr[1]>=5?unr[0]:null;\n  SZ.players.forEach(z=>{ if(have.has(z.k)) return;\n    D.players.push({k:z.k, n:z.n||z.k, t:z.t, r:'L', a:null, mm:0, note:'joined in season', ps:z.pos||3, fx:z.r_pre, g:0, mpg:z.me||0, nr:UNR!=null&&z.r_pre===UNR}); });"),
    ('<span class="count" id="count"></span>',
     '<button class="rkf" id="rkf" type="button" aria-pressed="false" title="First NBA season only">Rookies</button>\n'
     '        <span class="count" id="count"></span>'),
    ('.seg button[aria-pressed="true"]{background:var(--black);color:#fff}',
     '.seg button[aria-pressed="true"]{background:var(--black);color:#fff}\n'
     '.rkf{font:inherit;font-size:14px;font-weight:600;padding:7px 12px;border:1.5px solid var(--black);border-radius:4px;'
     'background:var(--surface);color:var(--ink);cursor:pointer}\n'
     '.rkf[aria-pressed="true"]{background:var(--black);color:#fff}'),
    ("const byKey=new Map(D.players.map(p=>[p.k,p]));",
     "const byKey=new Map(D.players.map(p=>[p.k,p]));\n"
     "// rookie = no earlier NBA season and not a returner (same rule as nbaPast on the player page)\n"
     "const isRook=p=>!!p&&(p.note==='joined in season'?!!p.nr:!(D.hist&&D.hist[p.k]&&D.hist[p.k].s&&D.hist[p.k].s.length)&&!p.rt);  // in-season signings: rookie only if unrated (no NBA record)\n"
     "let rkOn=false, rkMin=null;"),
    ("let list=P.rows.filter(r=>(team?r.t===team:r.t!=='FA') && r.min>=minf && posOk(r) && (!q||r.p.n.toLowerCase().includes(q)));",
     "let list=P.rows.filter(r=>(team?r.t===team:r.t!=='FA') && r.min>=minf && posOk(r) && (!rkOn||isRook(r.p)) && (!q||r.p.n.toLowerCase().includes(q)));"),
    ("if(q&&!team) list=P.rows.filter(r=>r.p.n.toLowerCase().includes(q));",
     "if(q&&!team) list=P.rows.filter(r=>r.p.n.toLowerCase().includes(q)&&(!rkOn||isRook(r.p)));"),
    ("let list=P.rows.filter(r=>r.z&&r.z.sr!=null&&(!team||r.t===team)&&posOk(r)&&(!q||r.p.n.toLowerCase().includes(q)))",
     "let list=P.rows.filter(r=>r.z&&r.z.sr!=null&&(!team||r.t===team)&&posOk(r)&&(!rkOn||isRook(r.p))&&(!q||r.p.n.toLowerCase().includes(q)))"),
    ("const list=L.filter(e=>{ const r=byKey.get(e.k); return r&&(!team||e.tm===team)&&posOk({p:r})&&(!q||r.n.toLowerCase().includes(q)); })",
     "const list=L.filter(e=>{ const r=byKey.get(e.k); return r&&(!team||e.tm===team)&&posOk({p:r})&&(!rkOn||isRook(r))&&(!q||r.n.toLowerCase().includes(q)); })"),
    ("$('posf').addEventListener('change',()=>{ shown=50; renderPlayers(); });",
     "$('posf').addEventListener('change',()=>{ shown=50; renderPlayers(); });\n"
     "$('rkf').addEventListener('click',()=>{ rkOn=!rkOn; $('rkf').setAttribute('aria-pressed',rkOn); const mf=$('minf');\n"
     "  if(rkOn){ rkMin=mf.value; mf.value='0'; } else if(rkMin!=null&&mf.value==='0'){ mf.value=rkMin; }\n"
     "  if(!rkOn) rkMin=null; shown=50; renderPlayers(); });"),
]

for f in sys.argv[1:]:
    s = open(f).read()
    if 'id="rkf"' in s:
        sys.exit(f'{f}: already patched')
    for a, b in REPL:
        assert s.count(a) == 1, (f, a[:60], s.count(a))
        s = s.replace(a, b)
    open(f, 'w').write(s)
    print('patched', f)
