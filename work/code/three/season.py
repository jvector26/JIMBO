"""Tests B and C: does the raw season rating's 3PT part hold up over the rest of the season? (PREREG.md)"""
import sys,json,numpy as np,pandas as pd
sys.path.insert(0,"code");sys.path.insert(0,"gh/model")
import inseason_bt as IB, jimbo_update as U
OF,DF=U.OFF_FEATS,U.DEF_FEATS;FE=OF+DF
SK={"3PT volume":["o_3vol"],"3PT accuracy":["o_3eff"],"Rim":["o_rimeff","o_rimvol"],"Mid":["o_mideff","o_midvol"],"Fouls drawn":["o_fteff","o_ftvol"],"Self-creation":["o_unast"],"Assists":["o_ast"],"Turnovers":["o_tov"],"Off reb":["o_oreb"],"Def reb":["d_dreb"],"Rim prot":["d_blk","d_opprim"],"Perimeter D":["d_stl","d_pf","d_oppxq"]}
def wts(n):
    W=json.load(open(f"data/{n}.json"));return pd.Series({k:v*.5*1.05 for d in("Wo","Wd") for k,v in W[d].items()})[FE]
WT={"bt":wts("weights_bt"),"prod":wts("weights_prod")}
P=[];G=[]
for S in range(2014,2026):
    g=pd.read_parquet(f"data/games_{S}.parquet").sort_values(["date","game"]);pg=pd.read_parquet(f"data/player_games_{S}.parquet");pg=pg[pg["min"]>0].copy()
    for c in("player","game","team"): pg[c]=pg[c].astype("int64")
    st=pd.read_parquet(f"data/stints_{S}.parquet")
    tg=pd.concat([g[["date","home_team"]].set_axis(["date","t"],axis=1),g[["date","away_team"]].set_axis(["date","t"],axis=1)])
    ds=np.sort(g.date.unique());med=pd.Series({d:tg[tg.date<d].groupby("t").size().reindex(tg.t.unique()).fillna(0).median() for d in ds})
    pre=pd.read_parquet(f"data/pre_P_{S}.parquet").drop_duplicates("player").set_index("player").rating
    pace=96.
    for cp in(15,28,41):
        d=med.index[med>=cp][0];a=set(g.game[g.date<d]);
        f1=U.partial_features(pg[pg.game.isin(a)],st[st.game.isin(a)],shrink=False);f2=U.partial_features(pg[~pg.game.isin(a)],st[~st.game.isin(a)],shrink=False)
        q=pg[pg.game.isin(a)].groupby("player").agg(m=("min","sum"),n=("game","nunique"));q2=pg[~pg.game.isin(a)].groupby("player").agg(m=("min","sum"),n=("game","nunique"))
        for wn,w in WT.items():
            x1=f1[FE]*w;x2=f2[FE]*w
            r=pd.DataFrame({**{"a_"+k:x1[v].sum(axis=1) for k,v in SK.items()},**{"b_"+k:x2[v].sum(axis=1).reindex(x1.index) for k,v in SK.items()}})
            r["a_tot"]=x1.sum(axis=1);r["b_tot"]=x2.sum(axis=1).reindex(r.index);r["po1"]=f1.poss_off;r["po2"]=f2.poss_off.reindex(r.index)
            r["mpg1"]=q.m/q.n;r["gp1"]=q.n;r["mpg2"]=q2.m/q2.n;r["pre"]=pre.reindex(r.index);r["S"]=S;r["cp"]=cp;r["w"]=wn
            r["att1"]=f1.fg3a;r["p31"]=f1.fg3m/f1.fg3a;r["p32"]=(f2.fg3m/f2.fg3a).reindex(r.index);P.append(r.reset_index())
            # rest-of-season games, actual minutes
            z=pd.DataFrame({"vol":r["a_3PT volume"],"acc":r["a_3PT accuracy"]});z["rest"]=r.a_tot-z.vol-z.acc
            thin=r.po1<400;z=z.where(~thin,0.0);z["thin"]=thin.astype(float)
            t3=z.vol+z.acc;z["hot"]=(t3-2.5).clip(lower=0);lm=(r.mpg1<20)&~thin;z["t3low"]=t3*lm;z["restlow"]=z.rest*lm;z["low"]=lm.astype(float)
            z["h15"]=(t3-1.5).clip(lower=0)
            z["pre"]=pre.reindex(z.index)
            fut=pg[~pg.game.isin(a)];Z=z.reindex(fut.player);Z["pre"]=fut.player.map(pre).values
            Z["nopre"]=Z.pre.isna().astype(float);Z["pre"]=Z.pre.fillna(0)
            miss=Z.vol.isna();Z.loc[miss,"thin"]=1.;Z=Z.fillna(0).mul(fut["min"].values/48,axis=0)
            Z.index=pd.MultiIndex.from_arrays([fut.game,fut.team]);Z=Z.groupby(level=[0,1]).sum();gg=g[~g.game.isin(a)]
            D=(Z.reindex(pd.MultiIndex.from_arrays([gg.game,gg.home_team])).to_numpy()-Z.reindex(pd.MultiIndex.from_arrays([gg.game,gg.away_team])).to_numpy())*pace/100
            D=pd.DataFrame(D,columns=Z.columns);D["y"]=(gg.home_pts-gg.away_pts).values;D["S"]=S;D["cp"]=cp;D["w"]=wn;G.append(D)
P=pd.concat(P);G=pd.concat(G);P.to_parquet("/home/claude/three_P.parquet");G.to_parquet("/home/claude/three_G.parquet")
