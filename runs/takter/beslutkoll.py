"""
P12 E4a: valet och efterarbetet i kärnan (0433) mot `Agent.plan_actions`
djur för djur, på samma tillstånd (E0-verktyget för besluten).

Före varje prövat steg kopieras populationen. Kopian går steget med
`BESLUT_I_KARNA = False`, alltså genom `plan_actions`, och originalet med
kärnan. Direkt efter beslutspasset fångas planen och det beslutet skriver i
djuret, och de jämförs bitvis och med typ, fält för fält:
- planen (`ActionPlan`);
- valet: `_sittande`, `_bunden_*`, `_dir_prof`, `_vackt`, `_dir_food`,
  `_dir_vinnare`;
- det `_plan_fore_valet` skriver: `_mate_search`, `_nb_mem`,
  `_sallskapsbehov`, `_hort`, `last_mate_terms`, och nätets minne `_h`.
Efter steget jämförs djurens läge och kropp och slumpgeneratorn.

Originalet går vidare på kärnvägen, så en avvikelse följer med och syns i
alla senare prov.

Utskriften räknar grenarna som faktiskt prövades: vinnare per anspråk,
utan vinnare, vilande, väckta, bunden bäring som kandidat, bunden bäring
som stod kvar, parningssök, vinnare utan sektorer, djur utan `_dir_food`
och krokens anrop.

Kroken `agent.EFTER_VALET` (0432) fångar dessutom vad ett instrument ser
när valet är gjort (`_dir_prof`, `_dir_food`, `_vackt`, `_sittande`), och
följden jämförs mellan vägarna.

Med `STOR=1` störs båda sidor lika, så att de sällsynta grenarna prövas:
- var sjunde djurtick får ett påhittat anspråk på flykt, jakt eller
  parning, med slumpad styrka och bäring (andra nivåer, `thrust_min` och
  `explore_mult` än vardagens, och väckaren flykt hos den vilande);
- djur med id delbart med 13 tappar ibland sektorernas vinklar (valet utan
  kandidater), och de med id delbart med 11 sitt födoaggregat (olika långa
  sektorfält, `_dir_food` tomt).
Störningen görs efter att djuret har samlat sina anspråk, så den ändrar
banan men lika för båda vägarna.

    REPO=<träd> beslutkoll.py SCENARIO FRÖ VARM PROV [VAR]

VARM är antal tick före första provet, PROV antal prövade steg, VAR
avståndet mellan dem i tick (förval 1). Med `SJALV=1` går båda sidor
referensvägen, som kontroll av verktyget självt.
"""
import copy, gc, os, struct, sys
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, seed, varm, prov = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
var = int(sys.argv[5]) if len(sys.argv) > 5 else 1
# Kontroll av verktyget: SJALV=1 kör referensvägen på båda sidor.
SJALV = bool(int(os.environ.get("SJALV", "0")))
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P, organism_store as OS
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)

PLAN = ("turn", "thrust", "allow_move", "allow_eat", "explore_drive", "B0", "C0", "Tloc")
FALT = ("_sittande", "_bunden_baring", "_bunden_namn", "_bunden_heading", "_dir_prof",
        "_vackt", "_dir_food", "_dir_vinnare", "_mate_search", "_nb_mem",
        "_sallskapsbehov", "_hort", "last_mate_terms", "_h")


def bit(v):
    """Värdet som jämförbar form: flyttal bitvis, och typen med."""
    if isinstance(v, (bool, np.bool_)):
        return ("bool", bool(v))
    if isinstance(v, float):
        return ("float", struct.pack("<d", v))
    if isinstance(v, np.floating):
        return (type(v).__name__, v.tobytes())
    if isinstance(v, np.ndarray):
        return ("ndarray", str(v.dtype), v.shape, v.tobytes())
    if isinstance(v, (tuple, list)):
        return (type(v).__name__,) + tuple(bit(x) for x in v)
    if isinstance(v, dict):
        return ("dict",) + tuple((k, bit(x)) for k, x in v.items())
    return (type(v).__name__, v)


STOR = bool(int(os.environ.get("STOR", "0")))
provnr = [0]
if STOR:
    from agent import Agent
    _fore = Agent._plan_fore_valet

    def stord(self, world, ctx, turn, explore_drive, *extra):
        anskrav, Tloc = _fore(self, world, ctx, turn, explore_drive, *extra)
        u = np.random.default_rng((int(self.id), provnr[0])).random(5).tolist()
        if u[0] < 1.0 / 7.0:
            namn, niva, tak, tmin, emult = (
                ("flykt", 1, 0.08, 0.95, 0.10), ("jakt", 4, 0.6, 0.85, 0.25),
                ("parning", 5, 1.0, 0.95, 0.0))[int(u[1] * 3.0)]
            anskrav.append((namn, niva, u[2] * tak, 2.0 * u[3] - 1.0, tmin, emult))
        sn = self.sensors
        if int(self.id) % 13 == 0 and u[4] < 0.5:
            sn._acc_dir_ang = None
            self._skriv_sektorer()
        if int(self.id) % 11 == 0 and u[4] > 0.5:
            sn._acc_dir_B = None
            self._skriv_sektorer()
        return anskrav, Tloc

    Agent._plan_fore_valet = stord
    # Störningen görs i `_plan_fore_valet`, så alla djur ska gå den vägen
    # (0457); anspråkens kärna prövas av `anspravkkoll.py`.
    P.ANSPRAK_I_KARNA = False

import agent as AG
kroklogg = []


def krok(a, namn):
    kroklogg.append((int(a.id), namn, bit(a._sittande), bit(a._dir_prof),
                     bit(a._dir_food), bit(a._vackt)))


AG.EFTER_VALET = krok

fangst = {}
orig = P.Population._step_decision_system


def omsluten(self, ctx, sense_batch):
    ut = orig(self, ctx, sense_batch)
    rad = []
    for (a, plan), slot in zip(ut.plans, ut.plan_slots.tolist()):
        d = {"plan." + k: bit(getattr(plan, k)) for k in PLAN}
        d["slot"] = bit(slot)
        for f in FALT:
            d[f] = bit(getattr(a, f, "saknas"))
        rad.append((int(a.id), d, a))
    fangst[id(self)] = rad
    return ut


P.Population._step_decision_system = omsluten


def efter(p):
    rad = [(a.id, a.x, a.y, a.heading, a.path_len, a.body.M, a.body.E_total(),
            float(a.body.alive)) for a in p.agents]
    d = {"antal": len(rad), "id": [r[0] for r in rad],
         "djur": np.array([r[1:] for r in rad], dtype=np.float64).tobytes()}
    for namn in ("rng", "_rng"):
        g = getattr(p, namn, None)
        if g is not None and hasattr(g, "bit_generator"):
            d[namn] = repr(g.bit_generator.state)
    return d


stat = {"djurtick": 0, "fel": 0, "stegfel": 0, "utan": 0, "vilar": 0, "vackt": 0,
        "bunden_kand": 0, "bunden_kvar": 0, "sok": 0, "utan_sektor": 0, "utan_foda": 0,
        "krok": 0}
vinnare = {}
for _ in range(varm):
    pop.step()
for t in range(prov):
    ref = copy.deepcopy(pop)
    # Id-räknaren är global: kopians nya djur ska få samma id som originalets.
    rakn = copy.copy(OS._organism_id_counter)
    provnr[0] = t
    del kroklogg[:]
    P.BESLUT_I_KARNA = False; ref.step()
    OS._organism_id_counter = rakn
    krok_ref = list(kroklogg); del kroklogg[:]
    P.BESLUT_I_KARNA = not SJALV; pop.step()
    if krok_ref != kroklogg:
        stat["stegfel"] += 1
        print(f"prov {t}: kroken såg olika ({len(krok_ref)} mot {len(kroklogg)} anrop)",
              flush=True)
    stat["krok"] += len(kroklogg)
    A = fangst.pop(id(ref), []); B = fangst.pop(id(pop), [])
    if [r[0] for r in A] != [r[0] for r in B]:
        stat["stegfel"] += 1
        print(f"prov {t}: olika djur i passet ({len(A)} mot {len(B)})", flush=True)
    for (ida, da, _), (idb, db, a) in zip(A, B):
        stat["djurtick"] += 1
        olika = [k for k in da if da[k] != db[k]]
        if olika:
            stat["fel"] += 1
            if stat["fel"] <= 5:
                print(f"FEL prov {t} djur {idb}:",
                      [(k, da[k], db[k]) for k in olika][:4], flush=True)
        namn = a._dir_vinnare
        vinnare[namn or "—"] = vinnare.get(namn or "—", 0) + 1
        stat["utan"] += not namn
        stat["vilar"] += bool(a._vilar)
        stat["vackt"] += bool(a._vackt)
        stat["sok"] += bool(a._mate_search)
        stat["utan_foda"] += a._dir_food is None
        pr = a._dir_prof
        if pr is not None:
            if len(pr[0]) == pr[3] + 2:
                stat["bunden_kand"] += 1
                stat["bunden_kvar"] += a._bunden_baring == pr[0][-1]
        elif namn:
            stat["utan_sektor"] += 1
    ea, eb = efter(ref), efter(pop)
    if ea != eb:
        stat["stegfel"] += 1
        print(f"prov {t}: tillståndet efter steget skiljer i",
              [k for k in ea if ea[k] != eb.get(k)], flush=True)
    # Kopian släpps genast (0447): den bär hela världen och floran, och
    # utan det växer minnet för varje prov tills maskinen tar slut.
    del ref, A, B, ea, eb, krok_ref
    _ = None
    gc.collect()
    for _ in range(var - 1):
        pop.step()
print(f"{scen} frö {seed}, {prov} prov från tick {varm}, var {var}:e: "
      f"{stat['djurtick']} djurtick, fel {stat['fel']}, stegfel {stat['stegfel']}")
print("vinnare:", dict(sorted(vinnare.items(), key=lambda kv: -kv[1])))
print("grenar:", {k: int(v) for k, v in stat.items() if k not in ("djurtick", "fel", "stegfel")})
print("SLUT", "fel", stat["fel"] + stat["stegfel"])
