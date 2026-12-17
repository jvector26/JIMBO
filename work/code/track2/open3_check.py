"""Follow-up on the open-3 share lead (post hoc diagnostics, not a new test)."""
import numpy as np, pandas as pd
x = pd.read_parquet("/tmp/track2_x.parquet"); D = "/home/claude/data"
f = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "name", "teams", "o_3vol", "o_3eff", "o_ast", "o_unast"]]
x = x.merge(f, on=["season", "player"], how="left")
q = x[(x.season.between(2013, 2025)) & (x.a3 >= 150)].copy(); q["sh"] = q.open3 / q.a3
# 1 is it a player trait? year-to-year, all vs players who changed team
nx = q[["season", "player", "sh", "teams"]].copy(); nx["season"] -= 1
p = q.merge(nx, on=["season", "player"], suffixes=("", "_n"))
mv = p.teams.astype(str) != p.teams_n.astype(str)
print(f"yr-to-yr corr of open-3 share: all {p.sh.corr(p.sh_n):.2f} (n {len(p)}), team changers {p[mv].sh.corr(p[mv].sh_n):.2f} (n {mv.sum()})")
# 2 what it lines up with (player-season, 150+ 3PA)
print(q[["sh", "o_3vol", "o_3eff", "o_ast", "o_unast", "drives_1000", "top_1000"]].corr().round(2).iloc[0])
# 3 who is high / low (2025-26, 300+ 3PA)
r = q[(q.season == 2025) & (q.a3 >= 300)].sort_values("sh")
print("lowest open share:", ", ".join(f"{n} {s:.0%}" for n, s in zip(r.name.head(8), r.sh.head(8))))
print("highest open share:", ", ".join(f"{n} {s:.0%}" for n, s in zip(r.name.tail(8), r.sh.tail(8))))
print(f"league open/wide-open share of 3PA by season:", q.groupby("season").apply(lambda d: d.open3.sum() / d.a3.sum()).round(3).to_dict())
