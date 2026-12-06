"""
P12: tarmens kärnor (`tarm_karna.py`) mot `Agent`-vägen, per djur och tick.

Tömningen (0442): före varje anrop av `tom_kernel` körs `Agent.tarm_tom` på
grunda kopior av djuren (egen rad, delad kropp), och efter kärnan jämförs
`_tarm_F` bitvis.

    tarmkoll.py SCENARIO DYGN FRÖ [START_DYGN]
"""
import sys, os, copy, struct
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nd, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P, tarm_karna as tk, world as _w
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
stat = {"djurtick": 0, "fel": 0, "tomda": 0}
orig = tk.tom_kernel


def omsluten(T, rr, *arg):
    dt = float(pop.WP.dt)
    facit = []
    for a in pop.agents:
        a2 = copy.copy(a)
        a2.tarm_tom(dt)
        facit.append(a2._tarm_F)
    fore = [a._tarm_F for a in pop.agents]
    orig(T, rr, *arg)
    for a, f, f0 in zip(pop.agents, facit, fore):
        stat["djurtick"] += 1
        stat["tomda"] += f != f0
        if struct.pack("<d", a._tarm_F) != struct.pack("<d", f):
            stat["fel"] += 1
            if stat["fel"] <= 5:
                print("FEL djur", a.id, a._tarm_F, f)


TPD = int(round(_w.DYGN / float(pop.WP.dt)))
for _ in range(TPD * s0):
    pop.step()
tk.tom_kernel = omsluten
for _ in range(TPD * nd):
    pop.step()
print(f"{scen} frö {seed} dygn {s0}–{s0+nd}: tömningen {stat['djurtick']} djurtick, "
      f"därav tömda {stat['tomda']}, fel {stat['fel']}")
