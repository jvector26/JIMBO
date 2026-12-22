import json,pandas as pd,numpy as np
d=json.load(open('gh/site/data/latest.json'));F=d['sxl']['feats'];P=d['players']
df=pd.DataFrame([{**{k:p.get(k) for k in('k','n','t','gp','mpg','sr','r','r_pre','sp')},**dict(zip(F,p['sc'])),**{'x_'+c:v for c,v in zip(d['sxl']['cols'],p['sx'])}} for p in P if p.get('sc')])
df['three']=df.o_3eff+df.o_3vol
al=pd.DataFrame(P)[['k','r']].set_index('k').r.rank(ascending=False);df['r_rk']=df.k.map(al)
df['p3']=df.x_fg3m/df.x_fg3a.clip(lower=1);df['v']=100*df.x_fg3a/df.sp
g=df.t.map(df.groupby('t').gp.max());q=df[(df.mpg>=15)&(df.gp>=g/2)].copy();q['sr_rk']=q.sr.rank(ascending=False)
