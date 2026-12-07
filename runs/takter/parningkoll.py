"""
P12: parningsläget i svep (`Population._parningslaget_i_svep`, 0460) mot
`_mating_mode_slot` djur för djur, per djur och tick.

Före varje svep räknas facit som den gamla slingan i sinnespasset gjorde
det: grinden, avsvalningen ur store och upplåsningen av sinnena. Efter
svepet jämförs djurens kolumner bitvis.

    parningkoll.py SCENARIO DYGN FRÖ [START_DYGN]
"""
import sys, os
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nd, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import run_headless as rh, population as P, world as _w
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
stat = {"djurtick": 0, "fel": 0, "parning": 0, "laste_upp": 0}
orig = P.Population._parningslaget_i_svep


def omsluten(self, alive, alive_slots):
    facit = []
    for a in alive:
        mm = self._mating_mode_slot(a.store_slot)
        cd = float(self.store.repro_cd[int(a.store_slot)])
        sense = 0 if (mm and not a._vilar) else a._sense_cd
        lookup = self._agent_for_slot(a.store_slot) is a
        facit.append((mm, cd, sense, lookup))
    orig(self, alive, alive_slots)
    for a, (mm, cd, sense, lookup) in zip(alive, facit):
        stat["djurtick"] += 1
        stat["parning"] += mm
        stat["laste_upp"] += mm and not a._vilar
        if not (a._mating_mode == mm and a._repro_cd_s == cd
                and a._sense_cd == sense and lookup):
            stat["fel"] += 1
            if stat["fel"] <= 5:
                print("FEL djur", a.id, (a._mating_mode, mm), (a._repro_cd_s, cd),
                      (a._sense_cd, sense), lookup)


TPD = int(round(_w.DYGN / float(pop.WP.dt)))
for _ in range(TPD * s0):
    pop.step()
P.Population._parningslaget_i_svep = omsluten
for _ in range(TPD * nd):
    pop.step()
print(f"{scen} frö {seed} dygn {s0}–{s0+nd}: {stat['djurtick']} djurtick, "
      f"i parningsläge {stat['parning']}, sinnena upplåsta {stat['laste_upp']}, "
      f"fel {stat['fel']}")
