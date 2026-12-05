"""
P12 E0: kärnan mot Body.step per djur och tick, på verkligt tillstånd.
kroppkoll.py SCENARIO DYGN FRÖ [START_DYGN]

Före varje kroppspass körs Body.step på grunda kopior av kropparna, i djurens
ordning, med en klon av slumpgeneratorn. Sedan kör passet genom kärnan, och
varje fält, diagnostiktupel och dödsorsak jämförs bitvis, liksom
slumpgeneratorns tillstånd efteråt.
"""
import sys, os, copy, math, struct
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nd, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np
import run_headless as rh
import population as popmod
import kropp_karna as kk

a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)

def bit(v):
    if isinstance(v, float):
        return struct.pack("<d", v)
    if isinstance(v, (tuple, list)):
        return tuple(bit(x) for x in v)
    if isinstance(v, dict):
        return tuple((k, bit(x)) for k, x in v.items())
    if isinstance(v, (np.floating,)):
        return struct.pack("<d", float(v))
    return (type(v).__name__, v)

FALT = [f for f in kk.S_NAMN] + ["alive", "death_cause", "_d_damage", "_d_repair",
        "_d_ledger", "_d_flux", "_d_ledger_worst", "guard_last"]
stat = {"djurtick": 0, "fel": 0, "doda": 0, "rng_fel": 0, "typer": set()}
orig = popmod.Population._step_body_system

def omsluten(self, ctx, body_batch):
    rng2 = copy.deepcopy(ctx.rng)
    import dataclasses
    ctx2 = dataclasses.replace(ctx, rng=rng2)
    kopior = []
    for i, (a, body_in) in enumerate(body_batch.body_inputs):
        if not a.body.alive:
            continue
        b2 = copy.copy(a.body)
        for f in kk.S_NAMN:
            stat["typer"].add((f, type(getattr(a.body, f)).__name__))
        slot = int(body_batch.body_slots[i])
        age_s = float(self.store.age[slot]) if slot >= 0 else 0.0
        buren = float(self._diande_per_mor.get(int(a.id), 0.0)) if self._diande_per_mor else 0.0
        b2.step(ctx2, speed=body_in.speed, activity=body_in.activity,
                food_bio_kg=body_in.food_bio_kg, food_carcass_kg=body_in.food_carcass_kg,
                food_bio_J=body_in.food_bio_J, food_carcass_J=body_in.food_carcass_J,
                assim_bio_kg=body_in.assim_bio_kg, assim_carcass_kg=body_in.assim_carcass_kg,
                assim_bio_J=body_in.assim_bio_J, assim_carcass_J=body_in.assim_carcass_J,
                assim_bio_N=body_in.assim_bio_N, assim_carcass_N=body_in.assim_carcass_N,
                pheno=a.pheno, extra_drain=body_in.E_move, T_env=body_in.Tloc,
                submersion=a._water_factor(), age_s=age_s, carried_kg=buren)
        kopior.append((a, b2))
    # Utflödena töms av passet; jämför före tömningen genom att läsa dem nu.
    ut2 = [(b2.out_nutrient_kg, b2.out_excreta_kg) for _, b2 in kopior]
    fore_ut = {id(a): a.body.out_nutrient_kg for a, _ in kopior}
    # Kör kärnvägen utan efterarbetets tömning för jämförelsen: fånga utflödet.
    fangat = {}
    of = self._flush_body_outputs
    def fanga(a):
        fangat[id(a)] = (a.body.out_nutrient_kg, a.body.out_excreta_kg)
        return of(a)
    self._flush_body_outputs = fanga
    try:
        orig(self, ctx, body_batch)
    finally:
        del self._flush_body_outputs
    for (a, b2), u2 in zip(kopior, ut2):
        stat["djurtick"] += 1
        b = a.body
        if not b.alive:
            stat["doda"] += 1
        fel = []
        for f in FALT:
            if f in ("out_nutrient_kg",):
                continue
            if bit(getattr(b, f)) != bit(getattr(b2, f)):
                fel.append((f, getattr(b, f), getattr(b2, f)))
        if bit(fangat[id(a)]) != bit(u2):
            fel.append(("utflöde", fangat[id(a)], u2))
        if fel:
            stat["fel"] += 1
            if stat["fel"] <= 5:
                print("FEL djur", a.id, [(f, x, y) if not isinstance(x, tuple) else
                      (f, [(j, p, q) for j, (p, q) in enumerate(zip(x, y)) if bit(p) != bit(q)][:4])
                      for f, x, y in fel][:6])
    if ctx.rng is not None and ctx.rng.bit_generator.state != rng2.bit_generator.state:
        stat["rng_fel"] += 1

import world as _w
TPD = int(round(_w.DYGN / float(pop.WP.dt)))
for _ in range(TPD * s0):
    pop.step()
popmod.Population._step_body_system = omsluten
for d in range(nd):
    for _ in range(TPD):
        pop.step()
print(f"{scen} frö {seed} dygn {s0}–{s0+nd}: {stat['djurtick']} djurtick, fel {stat['fel']}, "
      f"döda {stat['doda']}, rng-fel {stat['rng_fel']}")
print("typer:", sorted(t for t in stat["typer"] if t[1] not in ("float",)))
