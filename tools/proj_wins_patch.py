"""Players tab, Projection view: 'Proj wins added' replaces the Season column and is the default sort (2026-12-22, session 69, user).
= Overall rating x projected minutes (in season: minutes left) / 48 x pace / 100 / 36.7, vs an average player. Display only.
Usage: python3 tools/proj_wins_patch.py site/index.html work/code/dash_v2.html   (apply once)
"""
import re, sys
def one(s, a, b):
    assert s.count(a) == 1, (a[:70], s.count(a)); return s.replace(a, b)
for f in sys.argv[1:]:
    s = open(f).read()
    if 'data-sort="wa"' in s: sys.exit(f"{f}: already patched")
    s, n = re.subn(r'<th class="sznc"><button data-sort="sr".*?</th>',
        '<th><button data-sort="wa" id="waH" aria-sort="descending" title="Overall rating × projected minutes, in wins, vs an average player in the same minutes">Proj wins<br>added</button></th>', s); assert n == 1
    s = one(s, '<th><button data-sort="tot" aria-sort="descending" ', '<th><button data-sort="tot" ')
    s = one(s, "let sortKey='tot', sortAsc=false", "let sortKey='wa', sortAsc=false")
    s = one(s, "r.tw=tw; r.sq=srQual(r); });", "r.tw=tw; r.wa=projWins(r); });")
    s = one(s, "case 'age': return r.p.a; case 'sr': return r.z&&r.z.sr!=null?r.z.sr:null;", "case 'age': return r.p.a;")
    s = one(s, "if(sortKey==='sr'&&a.sq!==b.sq) return a.sq?-1:1;\n", "\n")
    s, n = re.subn(r"\n    const sz=z&&z\.sr!=null\?`<td class=\"num sznc[^\n]*",
        "\n    const sz=`<td class=\"num ${cls(r.wa)}\">${fmt(r.wa)}</td>`;", s); assert n == 1
    s = one(s, "function srQual(r){", "// projected wins added (2026-12-22, user): Overall x projected minutes (minutes left in season), vs average; same points per win as Wins added\n"
        "function projWins(r){ return r.tot*r.min/48*(SEASON?SZ.pace:M.pace)/100/PPW; }\nfunction srQual(r){")
    s = one(s, '<p class="note" id="gNote" hidden>', '<p class="note" id="pNote">Proj wins added = Overall rating × projected minutes<span id="pNoteS"></span>, turned into wins and compared with an average player in the same minutes. Overall is per possession; this adds workload.</p>\n      <p class="note" id="gNote" hidden>')
    s = one(s, "$('gNote').hidden=!g_;", "$('gNote').hidden=!g_; $('pNote').hidden=s_||g_;")
    s = one(s, "$('minH').textContent='Min left';", "{ $('minH').textContent='Min left'; $('pNoteS').textContent=' for the rest of the season, injuries included'; }")
    s = s.replace("Build 12-15", "Build 12-22")
    open(f, "w").write(s); print("patched", f)
