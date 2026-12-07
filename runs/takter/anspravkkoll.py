"""
P12 E4b–E4c: anspråken i kärnan (0457) mot `Agent._plan_fore_valet`, på
samma tillstånd.

Före varje prövat steg kopieras populationen. Kopian går steget med
`ANSPRAK_I_KARNA = False`, alltså alla djur genom `_plan_fore_valet`, och
originalet med kärnan. Vid valet fångas det båda vägarna lämnar:
- anspråken (`A`, djur × anspråk × fält) och antalet per djur, bitvis;
- djurens hela rader i faunans tabell efter anspråken, bitvis (grannminnet,
  sällskapsbehovet, `_mate_search` och allt annat);
och efter steget flockens ordböcker (`_flock`, `_flock_sett`), det hörda
ropet, `last_mate_terms` och slumpgeneratorn.

Originalet går vidare på kärnvägen, så en avvikelse följer med.

Utskriften räknar hur många djurtick kärnan tog och hur många som gick
genom Python, och anspråken per namn bland kärnans djur.

    REPO=<träd> anspravkkoll.py SCENARIO FRÖ VARM PROV [VAR]
"""
import copy, gc, os, sys
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, seed, varm, prov = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
var = int(sys.argv[5]) if len(sys.argv) > 5 else 1
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P, beslut_karna as bk
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)

fangst = []
_valj = bk.valj_alla


def omsluten(world, alive, A, nA, BC, T4, rad, *resten):
    fangst.append(([int(a.id) for a in alive], A.copy(), nA.copy(), rad.copy()))
    return _valj(world, alive, A, nA, BC, T4, rad, *resten)


bk.valj_alla = omsluten


def efter(p):
    d = {}
    for a in p.agents:
        d[int(a.id)] = (repr(sorted((a._flock or {}).items())),
                        repr(sorted((a._flock_sett or {}).items())),
                        repr(a._hort), repr(getattr(a, "last_mate_terms", None)),
                        repr(a._nb_mem), repr(a._sallskapsbehov))
    g = getattr(p, "rng", None)
    return d, (repr(g.bit_generator.state) if g is not None else "")


for _ in range(varm):
    pop.step()
fel = 0; djurtick = 0; karnans = 0; per_namn = {}
for nr in range(prov):
    ref = copy.deepcopy(pop)
    fangst.clear()
    P.ANSPRAK_I_KARNA = False
    ref.step()
    P.ANSPRAK_I_KARNA = True
    pop.step()
    if len(fangst) != 2:
        print(f"prov {nr}: {len(fangst)} val fångade (väntade 2)"); fel += 1
    else:
        (ia, Aa, na, ra), (ib, Ab, nb, rb) = fangst
        spec = pop._anspravk_spec
        djurtick += len(ib); karnans += int((~spec).sum())
        if ia != ib:
            print(f"prov {nr}: olika djur"); fel += 1
        else:
            for i in range(len(ia)):
                olika = []
                if na[i] != nb[i] or Aa[i, :na[i]].tobytes() != Ab[i, :nb[i]].tobytes():
                    olika.append(("anspråk", [tuple(x) for x in Aa[i, :na[i]].tolist()],
                                  [tuple(x) for x in Ab[i, :nb[i]].tolist()]))
                if ra[i].tobytes() != rb[i].tobytes():
                    k = np.flatnonzero((ra[i] != rb[i]) & ~(np.isnan(ra[i]) & np.isnan(rb[i])))
                    olika.append(("rad", [(int(q), float(ra[i, q]), float(rb[i, q])) for q in k]))
                if olika:
                    fel += 1
                    if fel <= 6:
                        print(f"FEL prov {nr} djur {ia[i]} (kärnan: {not spec[i]}): {olika}")
                if not spec[i]:
                    for q in range(nb[i]):
                        n_ = bk.NAMN[int(Ab[i, q, 0])]
                        per_namn[n_] = per_namn.get(n_, 0) + 1
        # Djur som föds eller vandrar in under steget får olika id i kopian
        # och originalet (räknaren är gemensam); bara de som fanns före
        # jämförs, och antalet.
        ea, eb = efter(ref), efter(pop)
        skilj = [k for k in ia if ea[0].get(k) != eb[0].get(k)]
        if skilj or ea[1] != eb[1] or len(ea[0]) != len(eb[0]):
            fel += 1
            if fel <= 6:
                print(f"FEL prov {nr} efter steget: djur {skilj[:3]}, rng lika "
                      f"{ea[1] == eb[1]}, antal {len(ea[0])} mot {len(eb[0])}")
    del ref
    gc.collect()
    for _ in range(var - 1):
        pop.step()
print(f"{scen} frö {seed}, {prov} prov från tick {varm}, var {var}:e: {djurtick} djurtick, "
      f"kärnan {karnans}, Python {djurtick - karnans}, fel {fel}")
print("kärnans anspråk:", per_namn)
print("SLUT fel", fel)
