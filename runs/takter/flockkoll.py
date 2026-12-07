"""
P12 E4d: flockslingan i kärna (`Population._flockslinga_karna`, 0464) mot
`_flockslinga_python`, på samma tillstånd vid varje synrunda.

Före kärnan sparas faunans tabell, flockens kanttabell och den löpande
ordningen; Pythonvägen går, dess utfall fångas (hela tabellen och varje
sensande djurs `_flock` och `_flock_sett` i ordning), tillståndet läggs
tillbaka och kärnan går. Tabellen jämförs bitvis, ordböckerna som listor
av (id, värde) i ordning. Originalet går vidare på kärnvägen.

    flockkoll.py SCENARIO DYGN FRÖ [START_DYGN]
"""
import sys, os, struct
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nd, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P, fauna_tabell as ft, world as _w
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
stat = {"synrundor": 0, "djur": 0, "kanter": 0, "fel": 0}
orig_k = P.Population._flockslinga_karna


def _bitar(v):
    return [(k, struct.pack("<3d", *x) if isinstance(x, tuple) else struct.pack("<d", x))
            for k, x in v.items()]


def omsluten(self, alive, idx, rr_sub, *rest):
    # Bredden som kärnan behöver, före ögonblicksbilden.
    T0 = self.ft.T.copy()
    FB0 = {k: getattr(self.ft.FB, k).copy() for k in ft.Flockblock.__slots__}
    ord0 = ft._ORDNING[0]
    self._flockslinga_python(alive, idx, rr_sub, *rest)
    T_py = self.ft.T.copy()
    fl_py = [(_bitar(alive[i]._flock), _bitar(alive[i]._flock_sett)) for i in idx]
    self.ft.T[:] = T0
    FB = self.ft.FB
    for k, v in FB0.items():
        a = getattr(FB, k)
        if a.shape != v.shape:  # Pythonvägen vidgade; lägg tillbaka i samma bredd
            a[...] = 0
            a[:, :v.shape[1]] = v
        else:
            a[...] = v
    ft._ORDNING[0] = ord0
    orig_k(self, alive, idx, rr_sub, *rest)
    stat["synrundor"] += 1
    fel_t = np.flatnonzero((self.ft.T.view(np.int64) != T_py.view(np.int64)).any(axis=1))
    for q, i in enumerate(idx):
        stat["djur"] += 1
        stat["kanter"] += len(fl_py[q][0])
        f_k = (_bitar(alive[i]._flock), _bitar(alive[i]._flock_sett))
        if f_k != fl_py[q]:
            stat["fel"] += 1
            if stat["fel"] <= 5:
                print("FEL ordböcker djur", alive[i].id, fl_py[q], f_k)
    if fel_t.size:
        stat["fel"] += int(fel_t.size)
        if stat["fel"] <= 5:
            r = int(fel_t[0])
            print("FEL tabellrad", r, np.flatnonzero(self.ft.T[r] != T_py[r]))


TPD = int(round(_w.DYGN / float(pop.WP.dt)))
for _ in range(TPD * s0):
    pop.step()
P.Population._flockslinga_karna = omsluten
for _ in range(TPD * nd):
    pop.step()
print(f"{scen} frö {seed} dygn {s0}–{s0+nd}: {stat['synrundor']} synrundor, "
      f"{stat['djur']} djur, {stat['kanter']} kanter, fel {stat['fel']}")
