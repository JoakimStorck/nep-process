"""
P12: sinnenas cacheväg i svep (`Population._sinnenas_cachevag`, 0459) mot
`Agent._build_inputs_from_cache`, per djur och tick.

Före varje svep körs `_build_inputs_from_cache` på grunda kopior av djuren
(egen rad i `T` och `X`, delad kropp). Efter svepet jämförs nätets indata,
nedräkningen och födans och kadavrens signal bitvis.

    sinnekoll.py SCENARIO DYGN FRÖ [START_DYGN]
"""
import sys, os, copy
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nd, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P, fauna_tabell as ft, world as _w
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
stat = {"djurtick": 0, "fel": 0, "svep": 0}
orig = P.Population._sinnenas_cachevag


def omsluten(self, rc):
    facit = []
    for r in rc.tolist():
        a2 = copy.copy(self.ft.agare[r])
        x, b0, c0 = a2._build_inputs_from_cache()
        facit.append((x, b0, c0, a2._sense_cd))
    orig(self, rc)
    stat["svep"] += 1
    T, X = self.ft.T, self.ft.X
    for r, (x, b0, c0, cd) in zip(rc.tolist(), facit):
        stat["djurtick"] += 1
        lika = (X[r].tobytes() == x.tobytes()
                and T[r, ft.K_CACHED_B0] == b0 and T[r, ft.K_CACHED_C0] == c0
                and int(T[r, ft.K_SENSE_CD]) == cd)
        if not lika:
            stat["fel"] += 1
            if stat["fel"] <= 5:
                print("FEL djur", self.ft.agare[r].id, np.flatnonzero(X[r] != x), cd,
                      T[r, ft.K_SENSE_CD])


TPD = int(round(_w.DYGN / float(pop.WP.dt)))
for _ in range(TPD * s0):
    pop.step()
P.Population._sinnenas_cachevag = omsluten
for _ in range(TPD * nd):
    pop.step()
print(f"{scen} frö {seed} dygn {s0}–{s0+nd}: cachevägen {stat['djurtick']} djurtick "
      f"i {stat['svep']} svep, fel {stat['fel']}")
