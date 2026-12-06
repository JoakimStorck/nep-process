"""
Betets mätning: varför svälten föll i 0418. Ingen ändring i modellen;
skriptet kopplar in sig i en körning och mäter per djur och tick.

    REPO=<träd> betesmatt.py SCENARIO TICK FRÖ UT.json

Per tugga (`_consume_flora_from_store`):
  vill   den begärda mängden (aptiten, `amount`)
  tak    tuggans tak: Hollings med svept yta före 0424, Shipleys
         intagstakt i egna cellen gånger betestiden från 0424
  ätbart bladen ovanför meristemrefugen i betesfönstret
  fick   det som togs
  gräns  'mätt' (fick ≥ 0,99 vill), 'tak' (taket < vill och fick ≥ 0,99 tak),
         annars 'ätbart' (fönstret tömt före taket)
Per tick och djur: rörelsens förflyttning (positionen före och efter
`_step_move_system`) och tidsbudgetens beslut (`_mal`: None, stå, gå).
Per djur och dygn: summan av det som togs.
"""
import json
import math
import os
import sys

R = os.environ.get("REPO", "/home/joc/code/nep-process")
sys.path.insert(0, R)
os.chdir(R)
scen, nt, seed, ut = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np                      # noqa: E402
import run_headless as rh               # noqa: E402
import population as popmod             # noqa: E402

a_ = rh.parse_args()
rh.apply_scenario(a_)
pop = rh.build_population(a_, seed)

T = {"vill": [], "tak": [], "atbart": [], "fick": [], "grans": {"mätt": 0, "tak": 0, "ätbart": 0}}
M = {"steg": [], "mal": {"ingen": 0, "stå": 0, "gå": 0}}
dygn_fick = {}

orig_tugga = popmod.Population._consume_flora_from_store


def tugga(self, x, y, amount, max_radius=1, M_kg=0.0, t_bete_min=0.0, svept=None):
    st = self.store
    cell0 = int(self.grid.cell_of(float(x), float(y)))
    cells = np.asarray(self.grid.cells_within(cell0, int(max_radius)), dtype=np.int64)
    keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))

    def atbart(cc):
        fl = np.asarray(st.flora_slots_in_cells(np.asarray(cc, dtype=np.int64)), dtype=np.int64)
        fl = fl[st.alive[fl] & (st.kind[fl] == 1)]
        m = st.mass[fl].astype(np.float64)
        r = st.flora_root_mass[fl].astype(np.float64)
        bl = np.maximum(0.0, np.maximum(0.0, m - np.minimum(m, r)) * (1.0 - st.structure[fl])
                        - st.flora_leaf_deficit[fl])
        return float(np.maximum(0.0, bl - (keep - 1.0) * r).sum())
    if svept is not None:
        # Före 0424: Hollings tak ur grannskapets skottmassa och den svepta ytan.
        av = st.flora_cell_mass[cells]
        B = float(av.mean()) * float(svept) if (svept > 0.0 and av.size) else float(av.sum())
        AP = self.AP
        phi, h_t = float(AP.graze_take_frac), float(AP.graze_handle_h)
        dt_ = max(1e-12, float(self.WP.dt))
        tak = phi * B / (1.0 + h_t * phi * B / dt_) if B > 0.0 else 0.0
        kw = {"svept": svept}
    else:
        # 0424: Shipleys intagstakt i den egna cellen gånger betestiden.
        import phenotype as _ph
        rho = atbart([cell0]) / (_ph.LENGTH_UNIT_M ** 2)
        tak = float(_ph.intagstakt_kg_min(max(1e-6, M_kg), rho)) * max(0.0, t_bete_min)
        T.setdefault("rho_g_m2", []).append(1000.0 * rho)
        T.setdefault("t_bete", []).append(t_bete_min)
        kw = {"M_kg": M_kg, "t_bete_min": t_bete_min}
    atb = atbart(cells)
    got, e = orig_tugga(self, x, y, amount, max_radius=max_radius, **kw)
    vill = float(amount)
    T["vill"].append(vill); T["tak"].append(tak); T["atbart"].append(atb); T["fick"].append(float(got))
    if got >= 0.99 * vill:
        T["grans"]["mätt"] += 1
    elif tak < vill and got >= 0.99 * tak:
        T["grans"]["tak"] += 1
    else:
        T["grans"]["ätbart"] += 1
        T.setdefault("atbart_vid_brist", []).append(atb)
        T.setdefault("cell0_vid_brist", []).append(cell0)
    return got, e


popmod.Population._consume_flora_from_store = tugga
# Kroken ser bara tuggorna djur för djur (0431).
if hasattr(popmod, "BETE_ALLA_I_KARNA"):
    popmod.BETE_ALLA_I_KARNA = False

orig_move = popmod.Population._step_move_system


def move(self, ctx, decision_batch):
    fore = {}
    for a in self.agents:
        mal = getattr(a, "_mal", None)
        mk = "ingen" if mal is None else ("stå" if mal == () else "gå")
        M["mal"][mk] += 1
        fore[id(a)] = (a.x, a.y, mk + "/" + str(getattr(a, "_sittande", "") or "-"))
    for a, plan in decision_batch.plans:
        p = fore.get(id(a))
        if p is not None and plan is not None:
            k = M.setdefault("plan", {}).setdefault(p[2], [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            k[0] += 1
            k[1] += float(getattr(plan, "thrust", 0.0))
            k[2] += float(getattr(plan, "allow_move", 0.0))
            k[3] += float(a.body.Fg)
            k[4] += float(a.body.move_factor())
            k[5] += float(a._water_factor())
            k[6] += float(a.body.marschfart())
    out = orig_move(self, ctx, decision_batch)
    for a in self.agents:
        p = fore.get(id(a))
        if p is not None:
            d = math.hypot(a.x - p[0], a.y - p[1])
            M["steg"].append(d)
            k = M.setdefault("per_klass", {}).setdefault(p[2], [0, 0.0])
            k[0] += 1
            k[1] += d
            M.setdefault("noll", {}).setdefault(p[2], [0, 0])
            M["noll"][p[2]][0] += 1
            M["noll"][p[2]][1] += int(d < 1e-9)
            M.setdefault("steg_klass", {}).setdefault(p[2], []).append(d)
    return out


popmod.Population._step_move_system = move

F = {"tick": 0, "uppbrott": 0, "foljare": 0, "grupp": []}
if hasattr(popmod.Population, "_folj_uppbrotten"):
    orig_folj = popmod.Population._folj_uppbrotten

    def folj(self, ctx):
        fore = {id(a): getattr(a, "_mal", None) for a in self.agents}
        n_gar = sum(1 for m in fore.values() if isinstance(m, tuple) and len(m) == 2)
        out = orig_folj(self, ctx)
        n_f = sum(1 for a in self.agents
                  if isinstance(getattr(a, "_mal", None), tuple) and len(a._mal) == 2
                  and not (isinstance(fore.get(id(a)), tuple) and len(fore[id(a)]) == 2))
        F["tick"] += 1; F["uppbrott"] += n_gar; F["foljare"] += n_f
        return out
    popmod.Population._folj_uppbrotten = folj


def narhet(pop):
    """Var 24:e tick: avståndet till närmaste artfrände och till närmaste kamrat (affinitet ≥ 0,5), m."""
    ag = [a for a in pop.agents if a.body.alive]
    if len(ag) < 2:
        return
    x = np.array([a.x for a in ag]); y = np.array([a.y for a in ag])
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]) * 10.0
    np.fill_diagonal(d, np.inf)
    ids = [int(a.id) for a in ag]
    for i, a in enumerate(ag):
        fl = getattr(a, "_flock", None) or {}
        km = [j for j, b in enumerate(ids) if fl.get(b, 0.0) >= 0.5]
        F["grupp"].append((float(d[i].min()), float(d[i, km].min()) if km else float("inf")))


D = {}
orig_deaths = popmod.Population._step_deaths


def deaths(self):
    for a in self.agents:
        if not a.body.alive:
            c = str(getattr(a.body, "death_cause", "") or "okänd")
            D[c] = D.get(c, 0) + 1
    return orig_deaths(self)


popmod.Population._step_deaths = deaths

summa_fick = 0.0
n_djurtick = 0
for k in range(nt):
    n0 = len(T["fick"])
    pop.step()
    if k % 24 == 0:
        narhet(pop)
    summa_fick += sum(T["fick"][n0:])
    n_djurtick += len(pop.agents)


def kv(a, ps=(10, 50, 90)):
    a = np.asarray(a, dtype=np.float64)
    return [float(np.percentile(a, p)) for p in ps] if a.size else []


v = np.asarray(T["vill"]); f = np.asarray(T["fick"]); tk = np.asarray(T["tak"]); at = np.asarray(T["atbart"])
res = {
    "tuggor": int(v.size),
    "djurtick": int(n_djurtick),
    "fick_per_djurtick_g": 1000.0 * summa_fick / max(1, n_djurtick),
    "fick_genom_vill": kv(f / np.maximum(v, 1e-12)),
    "andel_fick_under_halva": float(np.mean(f < 0.5 * v)) if v.size else 0.0,
    "vill_g": kv(1000 * v), "fick_g": kv(1000 * f), "tak_g": kv(1000 * tk), "atbart_g": kv(1000 * at),
    "grans": T["grans"],
    "steg": kv(M["steg"], (50, 90, 99)),
    "steg_medel": float(np.mean(M["steg"])) if M["steg"] else 0.0,
    "mal": M["mal"],
    "dodsorsaker": D,
    "plan": {k: [v[0]] + [x / max(1, v[0]) for x in v[1:]] for k, v in sorted(M.get("plan", {}).items())},
    "noll": {k: v[1] / max(1, v[0]) for k, v in sorted(M.get("noll", {}).items())},
    "steg_klass_kv": {k: kv(v, (25, 50, 75, 90)) for k, v in sorted(M.get("steg_klass", {}).items())},
    "per_klass": {k: [v[0], v[1] / max(1, v[0])] for k, v in sorted(M.get("per_klass", {}).items())},
    "atbart_vid_brist_g": kv(1000 * np.asarray(T.get("atbart_vid_brist", [0.0]))),
    "brist_utanfor": int(sum(1 for c in T.get("cell0_vid_brist", []) if c < 0)),
    "djur_slut": len(pop.agents),
    "rho_g_m2": kv(T.get("rho_g_m2", [])),
    "uppbrott_per_tick": F["uppbrott"] / max(1, F["tick"]),
    "foljare_per_tick": F["foljare"] / max(1, F["tick"]),
    "narmaste_m": kv([g[0] for g in F["grupp"]], (25, 50, 75)),
    "kamrat_inom_10m": float(np.mean([g[1] <= 10.0 for g in F["grupp"]])) if F["grupp"] else 0.0,
    "artfrande_inom_10m": float(np.mean([g[0] <= 10.0 for g in F["grupp"]])) if F["grupp"] else 0.0,
    "t_bete_min": kv(T.get("t_bete", [])),
}
json.dump(res, open(ut, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
