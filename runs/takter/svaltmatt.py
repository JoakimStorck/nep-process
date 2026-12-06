"""
Vem svälter och varför (natten 6 december). Ingen ändring i modellen;
skriptet kopplar in sig i en körning och för en ringbuffert per djur över
de senaste 168 tickarna (en vecka):

  anspråk  det vinnande anspråket (`_sittande`) och budgetens beslut
           (`_mal`: ingen, stå, gå)
  vill     aptiten (`onskat_intag_kg`) när djuret betade, annars 0
  fick     det som togs ur floran
  hunger   `Body.hunger`
  fyllnad  reservens fyllnad E/Ecap
  svält    `_svalt_andel`
  vaken    inte `_vilar`

Vid varje dödsfall i svält sammanfattas veckan. Som jämförelse
sammanfattas samma vecka för ett slumpvis valt levande djur vid samma tick.

    REPO=<träd> svaltmatt.py SCENARIO TICK FRÖ UT.json
"""
import json
import os
import sys
from collections import deque

R = os.environ.get("REPO", "/home/joc/code/nep-process")
sys.path.insert(0, R)
os.chdir(R)
scen, nt, seed, ut = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np                      # noqa: E402
import run_headless as rh               # noqa: E402
import population as popmod             # noqa: E402
import agent as A                       # noqa: E402

a_ = rh.parse_args()
rh.apply_scenario(a_)
pop = rh.build_population(a_, seed)
rng = np.random.default_rng(12345 + seed)

L = 168
buf: dict = {}
tick_vill: dict = {}
tick_fick: dict = {}
cur = [None]

of = A.Agent._perform_feeding


def pf(self, *a, **k):
    cur[0] = self
    try:
        return of(self, *a, **k)
    finally:
        cur[0] = None


A.Agent._perform_feeding = pf
ot = popmod.Population._consume_flora_from_store


def tg(self, x, y, amount, *a, **k):
    g, e = ot(self, x, y, amount, *a, **k)
    ag = cur[0]
    if ag is not None:
        i = int(ag.id)
        tick_vill[i] = tick_vill.get(i, 0.0) + float(amount)
        tick_fick[i] = tick_fick.get(i, 0.0) + float(g)
    return g, e


popmod.Population._consume_flora_from_store = tg
# Kroken ser bara tuggorna djur för djur (0431).
if hasattr(popmod, "BETE_ALLA_I_KARNA"):
    popmod.BETE_ALLA_I_KARNA = False

DODA = []
JFR = []


def sammanfatta(rader):
    n = len(rader)
    if n == 0:
        return None
    ansp = {}
    for r in rader:
        ansp[r[0]] = ansp.get(r[0], 0) + 1
    vill = sum(r[1] for r in rader)
    fick = sum(r[2] for r in rader)
    vaken = [r for r in rader if r[6]]
    # Intaget genom aptiten per anspråk, bara tick då djuret betade.
    per = {}
    for r in rader:
        if r[1] > 0.0:
            p = per.setdefault(r[0], [0.0, 0.0])
            p[0] += r[1]
            p[1] += r[2]
    return {
        "tick": n,
        "anspråk": {k: v / n for k, v in sorted(ansp.items(), key=lambda kv: -kv[1])},
        "fick_genom_vill": fick / vill if vill > 0 else None,
        "fick_g_per_dygn": 1000.0 * fick / n * 24.0,
        "fick_genom_vill_per_anspråk": {k: v[1] / v[0] for k, v in per.items() if v[0] > 0},
        "hunger": [float(np.mean([r[3] for r in rader[:24]])), float(np.mean([r[3] for r in rader[-24:]]))],
        "fyllnad": [float(np.mean([r[4] for r in rader[:24]])), float(np.mean([r[4] for r in rader[-24:]]))],
        "svält": float(np.mean([r[5] for r in rader[-24:]])),
        "andel_vaken": len(vaken) / n,
        "betade_andel_av_vaken": (sum(1 for r in vaken if r[1] > 0.0) / len(vaken)) if vaken else 0.0,
    }


od = popmod.Population._step_deaths


def deaths(self):
    levande = [a for a in self.agents if a.body.alive]
    for a in self.agents:
        if not a.body.alive and str(getattr(a.body, "death_cause", "")) == "starvation":
            b = buf.get(int(a.id))
            s = sammanfatta(list(b)) if b else None
            if s is not None:
                s["massa_kg"] = float(a.body.M_wet())
                s["ålder_dygn"] = float(getattr(a, "age", 0.0)) * 30.4375 if hasattr(a, "age") else None
                DODA.append(s)
                if levande:
                    j = levande[int(rng.integers(len(levande)))]
                    bj = buf.get(int(j.id))
                    sj = sammanfatta(list(bj)) if bj else None
                    if sj is not None:
                        sj["massa_kg"] = float(j.body.M_wet())
                        JFR.append(sj)
    return od(self)


popmod.Population._step_deaths = deaths

for k in range(nt):
    tick_vill.clear()
    tick_fick.clear()
    pop.step()
    for a in pop.agents:
        if not a.body.alive:
            continue
        i = int(a.id)
        mal = getattr(a, "_mal", None)
        mk = "ingen" if mal is None else ("stå" if mal == () else "gå")
        b = a.body
        Ecap = float(b.E_cap())
        rad = (mk + "/" + str(getattr(a, "_sittande", "") or "-"),
               tick_vill.get(i, 0.0), tick_fick.get(i, 0.0), float(b.hunger()),
               float(b.E_total()) / Ecap if Ecap > 0 else 0.0,
               float(getattr(b, "_svalt_andel", 0.0)), not bool(getattr(a, "_vilar", False)))
        q = buf.get(i)
        if q is None:
            q = deque(maxlen=L)
            buf[i] = q
        q.append(rad)
    if k % 720 == 0:
        levande_id = {int(a.id) for a in pop.agents}
        for i in list(buf):
            if i not in levande_id:
                del buf[i]


def medel(lst, f):
    v = [f(x) for x in lst if f(x) is not None]
    return float(np.mean(v)) if v else None


def anspr_medel(lst):
    tot = {}
    for x in lst:
        for k, v in x["anspråk"].items():
            tot[k] = tot.get(k, 0.0) + v
    return {k: v / max(1, len(lst)) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:8]}


def per_anspr(lst):
    tot = {}
    for x in lst:
        for k, v in x["fick_genom_vill_per_anspråk"].items():
            tot.setdefault(k, []).append(v)
    return {k: float(np.median(v)) for k, v in tot.items() if len(v) >= 5}


res = {"svältdöda": len(DODA)}
for namn, lst in (("döda", DODA), ("jämförelse", JFR)):
    res[namn] = {
        "n": len(lst),
        "anspråk": anspr_medel(lst),
        "fick_genom_vill": medel(lst, lambda x: x["fick_genom_vill"]),
        "fick_g_per_dygn": medel(lst, lambda x: x["fick_g_per_dygn"]),
        "fick_genom_vill_per_anspråk_median": per_anspr(lst),
        "hunger_först_sist": [medel(lst, lambda x: x["hunger"][0]), medel(lst, lambda x: x["hunger"][1])],
        "fyllnad_först_sist": [medel(lst, lambda x: x["fyllnad"][0]), medel(lst, lambda x: x["fyllnad"][1])],
        "svält_sista_dygnet": medel(lst, lambda x: x["svält"]),
        "andel_vaken": medel(lst, lambda x: x["andel_vaken"]),
        "betade_andel_av_vaken": medel(lst, lambda x: x["betade_andel_av_vaken"]),
        "massa_kg_median": float(np.median([x["massa_kg"] for x in lst])) if lst else None,
    }
json.dump(res, open(ut, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
