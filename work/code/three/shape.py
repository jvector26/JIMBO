"""Test A: is the 3PT part of the forecasting model linear? (PREREG.md)"""
import sys,json,numpy as np,pandas as pd
sys.path.insert(0,"code")
import impact as I, shooting as SH
from features import OFF_FEATS,DEF_FEATS
W=json.load(open("data/weights_bt.json"));Wa={k:v*.5 for d in("Wo","Wd") for k,v in W[d].items()}
f=I.feats();f=f.reset_index() if "player" not in f.columns else f
gm=pd.read_parquet("data/games_all.parquet");ps=pd.read_parquet("data/player_seasons.parquet").groupby(["season","player"]).agg(min=("min","sum"),gp=("gp","sum")).reset_index()
out=[]
for N in range(2014,2025):
    fw=f[f.season.between(N-2,N)].copy();d=fw.season.map({N-2:.1,N-1:.4,N:1.})
    V={}
    for x in OFF_FEATS+DEF_FEATS:
        wt=(fw.poss_off if x[0]=="o" else fw.poss_def)*d
        V[x]=(fw[x].fillna(0)*Wa[x]*wt).groupby(fw.player).sum()/wt.groupby(fw.player).sum()
    V=pd.DataFrame(V).fillna(0);V["o_3eff"]=SH.MULT*Wa["o_3eff"]*V.index.to_series().map(SH.talent_feature(N)).fillna(0)
    p=ps[ps.season==N].set_index("player");mpg=(p["min"]/p.gp).reindex(V.index);mn=p["min"].reindex(V.index).fillna(0)
    rot=mn>=1000;three=V.o_3eff+V.o_3vol;tot=V[OFF_FEATS+DEF_FEATS].sum(axis=1)
    U=pd.DataFrame({"vol":V.o_3vol,"eff":V.o_3eff,"chk":V.o_ast})
    for q in(.8,.9): U[f"h_vol{int(q*100)}"]=(V.o_3vol-V.o_3vol[rot].quantile(q)).clip(lower=0);U[f"h_three{int(q*100)}"]=(three-three[rot].quantile(q)).clip(lower=0)
    U["h_eff80"]=(V.o_3eff-V.o_3eff[rot].quantile(.8)).clip(lower=0)
    U["low_three"]=(V.o_3vol.where(V.o_3vol<V.o_3vol[rot].quantile(.2),V.o_3vol[rot].quantile(.2))-V.o_3vol[rot].quantile(.2))
    lm=(mpg.fillna(0)<20);U["three_lowmin"]=three*lm;U["box_lowmin"]=tot*lm;U["lowmin"]=lm.astype(float)
    U["h_three80_lowmin"]=U.h_three80*lm
    U["effxvol"]=V.o_3eff*V.o_3vol
    pace=(I.load_rows([N-2,N-1,N]).groupby("game").poss.sum()/2).mean()
    pg=pd.read_parquet(f"data/player_games_{N+1}.parquet")[["game","player","team","min"]];g=gm[gm.season==N+1]
    t=U.reindex(pg.player.astype("int64")).fillna(0).mul(pg["min"].values/48,axis=0);t.index=pd.MultiIndex.from_arrays([pg.game,pg.team]);t=t.groupby(level=[0,1]).sum()
    h=pd.MultiIndex.from_arrays([g.game,g.home_team]);a=pd.MultiIndex.from_arrays([g.game,g.away_team])
    dd=pd.DataFrame((t.reindex(h).to_numpy()-t.reindex(a).to_numpy())*pace/100,columns=["u_"+c for c in U]);dd["game"]=g.game.values;out.append(dd)
B=pd.read_parquet("data/backtest_components.parquet").merge(pd.read_parquet("data/bt_split.parquet"),on=["game","home_team","away_team"]).merge(pd.concat(out),on="game")
print("check vs shipped: vol",abs(B.u_vol-B["f:o_3vol"]).max(),"eff",abs(B.u_eff-B["f:o_3eff"]).max(),"ast",abs(B.u_chk-B["f:o_ast"]).max(),len(B))
B.to_parquet("/home/claude/three_shape.parquet")
y=B.margin.values;s=B.season.values
base=(B[[c for c in B if c.startswith("f:")]].sum(axis=1)+B.unrated+.6*B.res_o+.8*B.res_d).values
def loso(X):
    X=np.c_[np.ones(len(y)),X];e=np.zeros(len(y))
    for k in np.unique(s):
        b=np.linalg.lstsq(X[s!=k],y[s!=k],rcond=None)[0];e[s==k]=(y[s==k]-X[s==k]@b)**2
    return e
def cl(X,m):
    X=np.c_[np.ones(m.sum()),X[m]];b=np.linalg.lstsq(X,y[m],rcond=None)[0];r=y[m]-X@b;A=np.linalg.inv(X.T@X);S=s[m]
    M=sum(np.outer(X[S==k].T@r[S==k],X[S==k].T@r[S==k]) for k in np.unique(S));return b,np.sqrt(np.diag(A@M@A))
e0=loso(base[:,None]);print("base",round(np.sqrt(e0.mean()),4));al=np.ones(len(y),bool)
def rep(n,cols,extra=()):
    T=np.c_[tuple(B[c].values for c in cols)];X=np.c_[base,T];e=loso(X);b,se=cl(X,al);b1,s1=cl(X,s<=2019);b2,s2=cl(X,s>=2020)
    dd=pd.Series(e-e0).groupby(s).mean();pt=dd.mean()/(dd.std(ddof=1)/len(dd)**.5)
    print(f"{n:34s} dLOSO {np.sqrt(e.mean())-np.sqrt(e0.mean()):+.4f} pt {pt:+.1f} | "+" ; ".join(f"{c}: {b[i+2]:+.2f} se {se[i+2]:.2f} t {b[i+2]/se[i+2]:+.1f} halves {b1[i+2]:+.2f}/{b2[i+2]:+.2f}" for i,c in enumerate(cols)))
rep("MAIN hinge vol 80",["u_h_vol80"]);rep("hinge vol 90",["u_h_vol90"]);rep("hinge 3pt total 80",["u_h_three80"]);rep("hinge 3pt total 90",["u_h_three90"])
rep("hinge accuracy 80",["u_h_eff80"]);rep("low-volume end",["u_low_three"]);rep("acc x vol",["u_effxvol"])
rep("free vol & acc (added mult)",["u_vol","u_eff"]);rep("3PT of <20mpg",["u_three_lowmin","u_lowmin"]);rep("hinge80 of <20mpg",["u_h_three80_lowmin","u_lowmin"]);rep("3PT vs whole box, <20mpg",["u_three_lowmin","u_box_lowmin","u_lowmin"])
