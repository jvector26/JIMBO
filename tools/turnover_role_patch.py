"""Turnover cost rename + 'Ball security for his role' (2026-12-29, session 72). Display only, ratings unchanged.
Role stat = expected minus actual turnovers per 100. Expected = league + .080 x (FGA + .44 FTA vs league) + .190 x (AST vs league),
per 100 off possessions; fitted on 2021-25 player-seasons with 1500+ poss (work/code/tovtouch/role_fit.py, R2 .62, year to year r .74).
Usage: python3 tools/turnover_role_patch.py site/index.html work/code/dash_v2.html   (apply once)
"""
import sys
FN = r'''// ball security for his role (2026-12-29): turnovers vs what his shots and assists predict; display only, not in the rating
const ROLEB={load:0.080, ast:0.190}, rolePools={};
function roleTov(cols,row,L){ const x={}; cols.forEach((c,i)=>x[c]=row[i]); const po=x.poss_off/100; if(!(po>0)) return null;
  const load=(x.fg3a+x.rim_fga+x.mid_fga+0.44*x.fta)/po, ll=L.fg3a+L.rim_fga+L.mid_fga+0.44*L.fta;
  const act=x.tov/po, exp=Math.max(0,L.tov+ROLEB.load*(load-ll)+ROLEB.ast*(x.ast/po-L.ast)); return {act,exp,d:exp-act,poss:x.poss_off}; }
function rolePool(kind){ if(rolePools[kind]) return rolePools[kind]; const min=kind==='sea'?500:1500;
  const all=kind==='sea'?SZ.players.filter(q=>q.sx).map(q=>roleTov(SZ.sxl.cols,q.sx,SZ.sxl.lg)):Object.values(D.hist).filter(h=>h.raw).map(h=>roleTov(M.raw.cols,h.raw,M.raw.lg));
  return rolePools[kind]=all.filter(q=>q&&q.poss>=min).map(q=>q.d); }
function roleHTML(kind,o,when){ if(!o) return ''; const pool=rolePool(kind), min=kind==='sea'?500:1500, small=o.poss<min;
  const pc=pool.length?Math.round(pool.filter(v=>v<o.d).length/pool.length*100):null, a=Math.abs(o.d).toFixed(1);
  const say=a==='0.0'?'About what you would expect':`${a} ${o.d>0?'fewer':'more'} than expected`;
  return `<div class="rolel" data-role="${kind}"><div><b>Ball security for his role</b><b class="num ${a==='0.0'?'':cls(o.d)}">${a==='0.0'?'0.0':fmt(o.d)}</b></div>
    <p class="note">${say}: ${o.act.toFixed(1)} turnovers per 100 ${when}, ${o.exp.toFixed(1)} expected from his shots and assists. ${small?'Small sample, so no ranking yet.':pc!=null?`Better than ${pc}% of players.`:''} Doesn't count toward his rating.</p></div>`; }
'''
REPL = [
    ("playmaking:'Playmaking', ball_security:'Ball security', off_rebounding:'Offensive rebounding'", "playmaking:'Playmaking', ball_security:'Turnover cost', off_rebounding:'Offensive rebounding'"),
    ("playmaking:'Playmaking', ball_security:'Ball security', off_rebounding:'Off rebounding'", "playmaking:'Playmaking', ball_security:'Turnover cost', off_rebounding:'Off rebounding'"),
    ("function skDetail(c,p){", FN + "function skDetail(c,p){"),
    ("newest counts most. ${yl}: that season alone.${acc}${n3}${nl}</p>`;", "newest counts most. ${yl}: that season alone.${acc}${n3}${nl}</p>${c==='ball_security'&&li>=0&&h.raw&&R?roleHTML('last',roleTov(R.cols,h.raw,R.lg),`in ${yl}`):''}`;"),
    ('<div class="sbsum">${gl}</div><ol class="sk">${bars}</ol>\n', '<div class="sbsum">${gl}</div><ol class="sk">${bars}</ol>${roleHTML(\'sea\',roleTov(XL.cols,z.sx,L),\'this season\')}\n'),
    ('.rkf[aria-pressed="true"]{background:var(--black);color:#fff}', '.rkf[aria-pressed="true"]{background:var(--black);color:#fff}\n.rolel{margin-top:12px;padding-top:10px;border-top:1.5px solid var(--black)}\n.rolel>div{display:flex;justify-content:space-between;gap:12px}\n.rolel .note{margin:4px 0 0}'),
]
for f in sys.argv[1:]:
    s = open(f).read()
    if "function roleTov" in s: sys.exit(f"{f}: already patched")
    for a, b in REPL:
        assert s.count(a) == 1, (f, a[:70], s.count(a)); s = s.replace(a, b)
    open(f, "w").write(s); print("patched", f)
