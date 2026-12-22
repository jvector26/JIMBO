import numpy as np,pandas as pd
P=pd.read_parquet("/home/claude/three_P.parquet");G=pd.read_parquet("/home/claude/three_G.parquet")
def wls(X,y,w,s):
    X=np.c_[np.ones(len(y)),X];b=np.linalg.solve(X.T@(X*w[:,None]),X.T@(w*y));r=y-X@b;A=np.linalg.inv(X.T@(X*w[:,None]))
    M=sum(np.outer(X[s==k].T@(w*r)[s==k],X[s==k].T@(w*r)[s==k]) for k in np.unique(s));return b,A@M@A
K=[c[2:] for c in P if c.startswith("a_") and c!="a_tot"]
p=P[(P.cp==28)&(P.w=="prod")&(P.po1>=400)&(P.po2>=400)];print("B: n",len(p))
for k in K+["tot"]:
    o=[]
    for m in(p.mpg1>0,(p.mpg1>=12)&(p.mpg1<20),p.mpg1>=28):
        q=p[m];b,V=wls(q[["a_"+k]].values,q["b_"+k].values,np.ones(len(q)),q.S.values);o.append(f"{b[1]:.2f} ({V[1,1]**.5:.2f})")
    print(f"  {k:14s} keeps: all {o[0]} | 12-20 mpg {o[1]} | 28+ {o[2]}")
p=p.assign(t1=p["a_3PT volume"]+p["a_3PT accuracy"],t2=p["b_3PT volume"]+p["b_3PT accuracy"])
def show(n,q): print(f"{n}: n {len(q)} | total {q.a_tot.mean():.2f} -> {q.b_tot.mean():.2f} | vol {q['a_3PT volume'].mean():.2f} -> {q['b_3PT volume'].mean():.2f} | acc {q['a_3PT accuracy'].mean():.2f} -> {q['b_3PT accuracy'].mean():.2f} | rest {(q.a_tot-q.t1).mean():.2f} -> {(q.b_tot-q.t2).mean():.2f} | 3P% {q.p31.mean():.3f} -> {q.p32.mean():.3f}")
show("3PT part >= 2.5",p[p.t1>=2.5]);show("  of those <20 mpg",p[(p.t1>=2.5)&p.mpg1.between(12,20)])
show("15-20 mpg, rating >= 3",p[p.mpg1.between(15,20)&(p.a_tot>=3)]);show("28+ mpg, rating >= 3",p[(p.mpg1>=28)&(p.a_tot>=3)])
show("rating>=3, 3PT>=2",p[(p.a_tot>=3)&(p.t1>=2)]);show("rating>=3, 3PT<0.5",p[(p.a_tot>=3)&(p.t1<.5)])
print("\nC: rest-of-season margin, value of each raw point")
def run(cols,cp,w,m=None,sh=None):
    g=G[(G.cp==cp)&(G.w==w)]
    if m is not None:g=g[m(g)]
    b,V=wls(g[cols].values,g.y.values,np.ones(len(g)),g.S.values);se=V.diagonal()**.5
    txt=" ".join(f"{c} {b[i+1]:+.2f} ({se[i+1]:.2f})" for i,c in enumerate(cols) if c not in("thin","nopre","low"));
    def dif(a,c):
        i,j=cols.index(a)+1,cols.index(c)+1;return f"{a}-{c} {b[i]-b[j]:+.2f} t {(b[i]-b[j])/(V[i,i]+V[j,j]-2*V[i,j])**.5:+.1f}"
    print(f"  cp{cp} {w:4s} n{len(g)} {sh or ''} {txt} | {dif('vol','rest')} ; {dif('acc','rest')}")
B0=["vol","acc","rest","thin"];h1=lambda g:g.S<=2019;h2=lambda g:g.S>=2020
for w in("bt","prod"):
    for cp in(15,28,41): run(B0,cp,w)
    run(B0,28,w,h1,"2014-19");run(B0,28,w,h2,"2020-25")
    run(B0+["hot"],28,w,sh="+hinge2.5");run(B0+["h15"],28,w,sh="+hinge1.5");run(B0+["h15"],28,w,h1,"+hinge1.5 h1");run(B0+["h15"],28,w,h2,"+hinge1.5 h2");run(B0+["t3low","restlow","low"],28,w,sh="+low-min");run(B0+["pre","nopre"],28,w,sh="+preseason")
