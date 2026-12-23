# vs Vegas log with JIMBO rounded to the nearest X.5 (user request 2026-12-23)
import json,math,sys
import numpy as np
from collections import Counter
from math import comb
g=[r for r in json.load(open('site/data/vegas.json'))['games']]
print('rows',len(g),'no line',sum(r[4] is None for r in g),'no model',sum(r[3] is None for r in g),'no final',sum(r[5] is None for r in g))
g=[r for r in g if None not in (r[3],r[4],r[5])]
d=np.array([r[0] for r in g]);m=np.array([r[3] for r in g],float);l=np.array([r[4] for r in g],float);f=np.array([r[5] for r in g],float)
n=len(g);print('games',n,'integer lines',int((l%1==0).sum()),Counter(l[l%1==0]),'integer model',int((np.round(m,1)%1==0).sum()), 'final 0:',int((f==0).sum()),'dups',n-len({r[8] for r in g}))
def rnd(m,l,rule):
    out=[]
    for a,b in zip(np.round(m,1),l):
        lo=math.floor(a)+.5
        if a%1==0:
            c=[a-.5,a+.5]
            if rule=='toward': lo=min(c,key=lambda x:abs(x-b))
            elif rule=='away': lo=max(c,key=lambda x:abs(x-b))
            elif rule=='up': lo=c[1]
            elif rule=='down': lo=c[0]
            elif rule=='zero': lo=min(c,key=abs)
        out.append(lo)
    return np.array(out)
def p2(w,k):
    t=max(w,k-w);return min(1,2*sum(comb(k,i) for i in range(t,k+1))/2**k)
def score(x,l,f,tag):
    e=abs(x-f);v=abs(l-f);dd=np.round(e-v,6)
    w=(dd<0).sum();L=(dd>0).sum();t=(dd==0).sum();same=(x==l).sum()
    s=np.sign(np.round(x-l,6));o=np.sign(np.round(f-l,6));aw=((s*o)>0).sum();al=((s*o)<0).sum()
    pr=(s*o==0).sum()
    q=dd
    print(f'{tag:24s} n{len(x)} J {w} V {L} T {t} (same number {same}) | dec {w/(w+L):.1%} p {p2(int(w),int(w+L)):.2f} | miss {e.mean():.2f} v {v.mean():.2f} diff {q.mean():+.3f} se {q.std(ddof=1)/len(q)**.5:.3f} | rmse {((x-f)**2).mean()**.5:.2f} v {((l-f)**2).mean()**.5:.2f} | ATS {aw}-{al}-{pr}')
score(m,l,f,'raw')
for r in ('toward','away','up','down','zero'): score(rnd(m,l,r),l,f,'round '+r)
x=rnd(m,l,'toward')
gap=np.round(abs(x-l),1);print('rounded gap dist',sorted(Counter(gap).items()))
for a,b in ((1,1),(2,2),(3,3),(4,99),(1,2),(3,99)):
    k=(gap>=a)&(gap<=b);score(x[k],l[k],f[k],f'gap {a}-{b}')
print('raw results of the games that become same number');k=gap==0;score(m[k],l[k],f[k],'  raw, tied games')
for t,k in (('before 11-10',d<20261110),('since 11-10',d>=20261110),('Oct',d<20261101),('Nov',(d>=20261101)&(d<20261201)),('Dec',d>=20261201)):
    score(m[k],l[k],f[k],t+' raw');score(x[k],l[k],f[k],t+' rnd')
