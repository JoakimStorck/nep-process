"""
Läsningar och skrivningar per attribut och djurtick på `Agent` och `Body`
(P12, underlag för ägarskapets flytt, 6 december). Räknar genom
`__getattribute__` och `__setattr__`; ingen ändring i modellen. Kärnornas
skrivningar genom `__dict__` syns inte som skrivningar.

    lasningar.py SCENARIO TICK
"""
import os, sys, collections, dataclasses
R = "/home/joc/code/nep-process"; sys.path.insert(0, R); os.chdir(R)
scen, nt = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", "1", "--quiet"]
import run_headless as rh, agent as AG
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, 1)
for _ in range(30): pop.step()
L = {"Agent": collections.Counter(), "Body": collections.Counter()}
S = {"Agent": collections.Counter(), "Body": collections.Counter()}
for kl in (AG.Agent, AG.Body):
    n = kl.__name__; og = object.__getattribute__; os_ = object.__setattr__
    def g(self, namn, _c=L[n], _og=og):
        _c[namn] += 1; return _og(self, namn)
    def s(self, namn, v, _c=S[n], _os=os_):
        _c[namn] += 1; _os(self, namn, v)
    kl.__getattribute__ = g; kl.__setattr__ = s
dj = 0
for _ in range(nt):
    dj += len(pop.agents); pop.step()
for n in ("Agent", "Body"):
    kl = getattr(AG, n)
    falt = {f.name for f in dataclasses.fields(kl)} | set(S[n])
    data = {k: v for k, v in L[n].items() if k in falt}
    met = {k: v for k, v in L[n].items() if k not in falt}
    print(f"\n{n}: {sum(data.values())/dj:.0f} fältläsningar, {sum(met.values())/dj:.0f} metod-/klassuppslag, "
          f"{sum(S[n].values())/dj:.0f} skrivningar per djurtick; {len(data)} lästa fält")
    print(" lästa fält:", ", ".join(f"{k} {v/dj:.1f}" for k, v in sorted(data.items(), key=lambda kv: -kv[1])[:45]))
    print(" skrivna:", ", ".join(f"{k} {v/dj:.1f}" for k, v in sorted(S[n].items(), key=lambda kv: -kv[1])[:30]))
    print(" uppslag:", ", ".join(f"{k} {v/dj:.1f}" for k, v in sorted(met.items(), key=lambda kv: -kv[1])[:25]))
