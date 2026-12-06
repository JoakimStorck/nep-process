"""
P12 E3: tuggkärnan mot numpyvägen i _consume_flora_from_store, tugga för tugga.
tuggkoll.py SCENARIO TICK FRÖ

Före varje tugga kopieras fälten som tuggan skriver. Numpyvägen körs på
kopiorna (BETE_I_KARNA = False), fälten byts tillbaka och kärnvägen körs.
Svar och fält jämförs bitvis. Döda plantor släpps i båda vägarna; tuggor
som dödar en planta räknas och hoppas över i jämförelsen av fälten efter
släppet.
"""
import sys, os
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nt, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import struct
import numpy as np
import run_headless as rh
import population as popmod
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
FALT = ("mass", "flora_leaf_deficit", "energy", "flora_cell_mass")
orig = popmod.Population._consume_flora_from_store
stat = {"tuggor": 0, "fel": 0, "doda": 0}
def b(v): return struct.pack("<d", float(v))
def kollad(self, *a, **k):
    st = self.store
    fore = {f: getattr(st, f).copy() for f in FALT}
    rel = popmod.Population._release_flora_slot
    doda = []
    popmod.Population._release_flora_slot = lambda s, sl: doda.append(sl)
    popmod.BETE_I_KARNA = False
    try:
        r_np = orig(self, *a, **k)
    finally:
        popmod.BETE_I_KARNA = True
    efter_np = {f: getattr(st, f).copy() for f in FALT}
    plats_np = getattr(self, "_betesplats", None)
    for f in FALT:
        getattr(st, f)[:] = fore[f]
    d_np = list(doda); doda.clear()
    try:
        r_k = orig(self, *a, **k)
    finally:
        popmod.Population._release_flora_slot = rel
    stat["tuggor"] += 1
    fel = []
    if b(r_np[0]) != b(r_k[0]) or b(r_np[1]) != b(r_k[1]):
        fel.append(("svar", r_np, r_k))
    if plats_np != getattr(self, "_betesplats", None):   # 0418
        fel.append(("betesplats", plats_np, getattr(self, "_betesplats", None)))
    for f in FALT:
        x, y = efter_np[f], getattr(st, f)
        if x.tobytes() != y.tobytes():
            i = np.flatnonzero(x.view(np.uint32) != y.view(np.uint32))
            fel.append((f, len(i), i[:3], x[i[:3]], y[i[:3]]))
    if d_np != doda:
        fel.append(("döda", d_np, doda))
    if fel:
        stat["fel"] += 1
        if stat["fel"] <= 6:
            print("FEL", fel)
    for s_ in doda:
        stat["doda"] += 1
        rel(self, int(s_))
    return r_k
popmod.Population._consume_flora_from_store = kollad
# Kroken ser bara tuggorna djur för djur (0431).
if hasattr(popmod, "BETE_ALLA_I_KARNA"):
    popmod.BETE_ALLA_I_KARNA = False
for _ in range(nt):
    pop.step()
print(f"{scen} frö {seed} {nt} tick: {stat['tuggor']} tuggor, fel {stat['fel']}, döda {stat['doda']}")
