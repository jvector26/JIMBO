"""Current-team rules (session 70). Usage from the repo root: python3 work/code/tests/rosters_test.py"""
import os, sys
import pandas as pd
R0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
sys.path[:0] = [os.path.join(R0, "pipeline"), os.path.join(R0, "model")]
import rosters as RO
POR = [f"A{chr(97+i)} P{chr(97+i)}x" for i in range(15)]; MIL = [f"M{chr(97+i)} Q{chr(97+i)}y" for i in range(15)]
P = pd.DataFrame([dict(pid=i, name=n, team="POR", rostered=True, gp=5) for i, n in enumerate(POR)] +
                 [dict(pid=100+i, name=n, team="MIL", rostered=True, gp=5) for i, n in enumerate(MIL)] +
                 [dict(pid=50, name="Gary Trent Jr.", team="MIL", rostered=True, gp=14)])
def bx(d2): return pd.DataFrame([dict(game=1, player=50, name="Gary Trent Jr.", abbr="MIL", date=20261220)] +
                                ([dict(game=2, player=50, name="Gary Trent Jr.", abbr="POR", date=d2)] if d2 else []))
def es(por, mil):
    d = pd.DataFrame([("POR", n) for n in por] + [("MIL", n) for n in mil], columns=["team", "name"]); d["nk"] = d.name.map(RO.nk); return d
def go(b, e): t, _, l = RO.assign(P, b, e, 20261226); return t.iloc[-1], l
T = "Gary Trent Jr."
assert go(bx(None), es(POR + [T], MIL))[0] == "POR"            # signed, not played yet
assert go(bx(20261226), None)[0] == "POR"                      # ESPN down: today's box
assert go(bx(20261226), es(POR, MIL + [T]))[0] == "POR"        # ESPN still has the old team
assert go(bx(20261226), es(POR, MIL))[0] == "POR"              # ESPN lists him nowhere, but he just joined
assert go(bx(None), es(POR, MIL))[0] == "FA"                   # released
t, l = go(bx(None), es(POR[:4], MIL + [T])); assert not l["released"] and l["bad_teams"], l      # gutted list releases nobody
t, l = go(bx(None), es(POR[:14] + ["Zed Pox"], MIL + [T])); assert not l["released"], l           # nickname, same last name
print("rosters_test: all passed")
