"""
P12 E2: rörelsekärnan mot Agent._integrate_motion per djur och tick.
rorelsekoll.py SCENARIO DYGN FRÖ [START_DYGN]

Före varje rörelsepass körs rörelsedelen av `execute_action_plan` på grunda
kopior av djuren, med en klon av slumpgeneratorn. När passet sedan anropar
`_efter_rorelsen` för ett djur jämförs dess rörelsefält och fart och
rörelsekostnad bitvis med kopians. Slumpgeneratorns tillstånd jämförs efter
passet.
"""
import sys, os, copy, struct, dataclasses
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nd, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np
import run_headless as rh
import population as popmod
import agent as agmod
import world as _w

a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
# Efterarbetet går referensvägen (0446), så att `_efter_rorelsen` anropas
# per djur och kan jämföra rörelsens fält innan betet flyttar djuret.
popmod.EFTER_I_KARNA = False
FALT = ("x", "y", "heading", "last_speed", "_v_egen", "_mv_dir", "_mv_sd", "_mv_step",
        "path_len", "disp_x", "disp_y", "_drift_dx", "_drift_dy", "utvandrad")

def bit(v):
    if isinstance(v, (float, np.floating)):
        return struct.pack("<d", float(v))
    return (type(v).__name__, v)

stat = {"djurtick": 0, "fel": 0, "rng_fel": 0, "mal": 0, "vatten": 0, "utv": 0}
orig = popmod.Population._rorelse_i_karna
orig_efter = agmod.Agent._efter_rorelsen

def omsluten(self, ctx, plans, plan_slots, _mor, body_inputs, body_slots):
    ctx2 = dataclasses.replace(ctx, rng=copy.deepcopy(ctx.rng))
    facit = {}
    for i, (a, plan) in enumerate(plans):
        if not a.body.alive:
            continue
        a2 = copy.copy(a)
        x0, y0 = float(a2.x), float(a2.y)
        if getattr(a2, "_mal", None) is not None:
            stat["mal"] += 1
        if a2._water_factor() > 0.0:
            stat["vatten"] += 1
        sp, E = a2._integrate_motion(ctx=ctx2, turn=float(plan.turn), thrust=float(plan.thrust),
                                     allow_move=float(plan.allow_move),
                                     explore_drive=float(plan.explore_drive))
        if int(a2.grid.cell_of(float(a2.x), float(a2.y))) < 0:
            a2.utvandrad = True
            a2.x, a2.y = x0, y0
            stat["utv"] += 1
        facit[id(a)] = (a2, sp, E)

    def efter(a, world, ctx_, plan, speed, E_move, **kw):
        f = facit.get(id(a))
        if f is not None:
            a2, sp, E = f
            stat["djurtick"] += 1
            fel = [(n, getattr(a, n), getattr(a2, n)) for n in FALT
                   if bit(getattr(a, n)) != bit(getattr(a2, n))]
            if bit(speed) != bit(sp):
                fel.append(("speed", speed, sp))
            if bit(E_move) != bit(E):
                fel.append(("E_move", E_move, E))
            if fel:
                stat["fel"] += 1
                if stat["fel"] <= 8:
                    print("FEL djur", a.id, fel[:6])
        return orig_efter(a, world, ctx_, plan, speed, E_move, **kw)

    agmod.Agent._efter_rorelsen = efter
    try:
        orig(self, ctx, plans, plan_slots, _mor, body_inputs, body_slots)
    finally:
        agmod.Agent._efter_rorelsen = orig_efter
    if ctx.rng.bit_generator.state != ctx2.rng.bit_generator.state:
        stat["rng_fel"] += 1

TPD = int(round(_w.DYGN / float(pop.WP.dt)))
for _ in range(TPD * s0):
    pop.step()
popmod.Population._rorelse_i_karna = omsluten
for d in range(nd):
    for _ in range(TPD):
        pop.step()
print(f"{scen} frö {seed} dygn {s0}–{s0+nd}: {stat['djurtick']} djurtick, fel {stat['fel']}, "
      f"rng-fel {stat['rng_fel']}, med mål {stat['mal']}, i vatten {stat['vatten']}, utvandrade {stat['utv']}")
