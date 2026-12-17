"""Check 1: is the open-3 preseason veto beyond chance? Needs /tmp/pre_A_cur.parquet and /tmp/pre_A_o3_.parquet
(age_eval.py with a line saving A.assign(blend=p) before its print)."""
import numpy as np, pandas as pd
a = pd.read_parquet("/tmp/pre_A_cur.parquet"); b = pd.read_parquet("/tmp/pre_A_o3_.parquet")
m = a.merge(b, on=["season", "team"], suffixes=("", "_o3"))
for col in ("mod", "blend"):
    m[f"d_{col}"] = (m.y - m[f"{col}_o3"]) ** 2 - (m.y - m[col]) ** 2
for era, q in [("all 2014-25", m), ("2018-25 only", m[m.season >= 2018])]:
    print(era)
    for col in ("mod", "blend"):
        ds = q.groupby("season")[f"d_{col}"].mean()
        t = ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds)))
        print(f"  {col:5s} RMSE {np.sqrt(((q.y - q[col]) ** 2).mean()):.3f} -> {np.sqrt(((q.y - q[col + '_o3']) ** 2).mean()):.3f}"
              f"  season-paired t {t:+.2f}, worse in {(ds > 0).sum()}/{len(ds)} seasons")
print("biggest team moves (wins, model col):")
m["mv"] = m.mod_o3 - m["mod"]; m["helped"] = (m.y - m["mod"]).abs() - (m.y - m.mod_o3).abs()
print(m.reindex(m.mv.abs().sort_values(ascending=False).index)[["season", "team", "mv", "helped"]].head(8).round(2).to_string(index=False))
