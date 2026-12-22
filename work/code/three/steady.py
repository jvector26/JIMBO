"""Illustration: rest-of-season box rating expected from the season so far. Per skill: b0 + b1*a*po/(po+k) + b2*mpg, fit on 2014-25 at 28 games."""
import numpy as np,pandas as pd
from lib3 import q,df
P=pd.read_parquet("/home/claude/three_P.parquet");p=P[(P.cp==28)&(P.w=="prod")&(P.po1>=150)&(P.po2>=300)].copy()
K=[c[2:] for c in P if c.startswith("a_") and c!="a_tot"]
M={"3PT volume":["o_3vol"],"3PT accuracy":["o_3eff"],"Rim":["o_rimeff","o_rimvol"],"Mid":["o_mideff","o_midvol"],"Fouls drawn":["o_fteff","o_ftvol"],"Self-creation":["o_unast"],"Assists":["o_ast"],"Turnovers":["o_tov"],"Off reb":["o_oreb"],"Def reb":["d_dreb"],"Rim prot":["d_blk","d_opprim"],"Perimeter D":["d_stl","d_pf","d_oppxq"]}
def D(a,po,m,k): return np.c_[np.ones(len(a)),a*po/(po+k),m]
def fit(t):
    B={}
    for s in K:
        best=None
        for k in(0,100,250,500,1000,2000,4000,8000,16000):
            X=D(t["a_"+s].values,t.po1.values,t.mpg1.values,k);w=np.sqrt(t.po2.values);b,*_=np.linalg.lstsq(X*w[:,None],t["b_"+s].values*w,rcond=None);e=((X@b-t["b_"+s].values)**2*t.po2).sum()
            if best is None or e<best[0]:best=(e,k,b)
        B[s]=best[1:]
    return B
def ap(B,A,po,m): return {s:D(A[s].values,po,m,B[s][0])@B[s][1] for s in K}
p["hat"]=np.nan
for S in p.S.unique():
    te=p.S==S;A=p[te][["a_"+s for s in K]].set_axis(K,axis=1);p.loc[te,"hat"]=sum(ap(fit(p[~te]),A,p[te].po1.values,p[te].mpg1.values).values())
w=p.po2;r=lambda x:np.sqrt((w*(x-p.b_tot)**2).sum()/w.sum())
print("rest-of-season RMSE: raw",round(r(p.a_tot),3),"steadied",round(r(p.hat),3),"| corr",round(p.a_tot.corr(p.b_tot),3),round(p.hat.corr(p.b_tot),3))
B=fit(p);A=pd.DataFrame({s:q[c].sum(axis=1) for s,c in M.items()});h=pd.DataFrame(ap(B,A,q.sp.values.astype(float),q.mpg.values.astype(float)),index=q.index);q["steady"]=h.sum(axis=1);q["st_rk"]=q.steady.rank(ascending=False)
i=q.index[q.n=="Bones Hyland"][0];print(pd.DataFrame({"now":A.loc[i],"exp":h.loc[i]}).round(2).T.to_string());print(q.loc[i,["sr","steady","sr_rk","st_rk","r"]].to_dict())
m=p.mpg1.between(14,21)&p.po1.between(700,1300);print("bench resid sd",round((p.b_tot-p.hat)[m].std(),2),m.sum())
print(q.sort_values("steady",ascending=False).head(25)[["n","mpg","sr","sr_rk","steady","st_rk","r_rk"]].round(2).to_string())
a=(73+400*.3555)/(169+400);print("k400 one-season 3P%",a)
