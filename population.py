from __future__ import annotations

import math
import operator
import random
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import numpy as np

from world import World, WorldParams, DYGN
from mlp import MLPGenome
from agent import (Agent, AgentParams, DIAG_FLUX_INDEX, DIAG_LEDGER_INDEX, BETE_INGEN,
                   ActionPlan, NATTENS_VACKARE)
import agent as _agentmod
import styrning
import kropp_karna as kk
import sinne_karna as sk
import flock_karna as fk
import rorelse_karna as rk
import beslut_karna as bk
import anspravk_karna as ak
import tarm_karna as tk
import fauna_tabell as _ft_mod
from fauna_tabell import (FaunaTabell, K_X, K_Y, K_HEAD, K_SITTANDE, K_VACKT,
                          K_BUNDEN_NAMN, K_BUNDEN_BARING, K_BUNDEN_HEADING)
import grid as _grid_mod
from genetics import (
    child_genome_from_parent,
    recombine,
    MutationConfig,
    genetic_compatibility,
    flora_init_draws,
    init_flora_traits_batch,
    init_organism_traits,
    mutate_trait_vector,
)
import flora_growth
import json
import time as _time

import phenotype as _ph
import jordar as _jordar
from frobank import Frobank
from fauna_karnor import (bete_uttag_kernel, bete_tugga_kernel, genomslapp_kernel,
                          torr_vag_kernel, bete_alla_kernel)
import world as _world_mod
from grid_karnor import plantans_plats, plantplatser_kernel
from phenotype import (
    _T_SOC,
    _T_DIET,
    diet_vaxtatargrans,
    u_diet_for,
    E_GLYCOGEN_J_PER_KG,
    E_LIPID_J_PER_KG,
    skada_per_anfall,
    skott_hojd,
    skott_tabell,
    flora_struktur,
    LEAN_DM_FRAC,
    N_PER_KG_PROTEIN,
    MILK_DM_PROTEIN,
    MILK_DM_FAT,
    MILK_DM_CARB,
    MILK_EFF,
    MILK_MAX_X_BASAL,
    MILK_MOTHER_FLOOR,
    MILK_RADIUS_CELLS,
    WEAN_FRAC_OF_A_MATURE,
    E_LIPID_J_PER_KG,
    E_GLYCOGEN_J_PER_KG,
    milk_energy_per_kg_dm,
    milk_reserve_energy_per_kg_dm,
    derive_pheno,
    flora_adult_mass,
    dispersal_scale,
    establish_p,
    establish_halv,
    establish_p_ur_halv,
    FLORA_REPRO_MASS_MULT,
    SEED_STRUCTURE,
    flora_apparatus,
    flora_lifespan,
    flora_seed_mass,
    flora_repro_alloc,
    flora_maturity_frac,
    flora_root_alloc,
    flora_turnover_rate,
    flora_repro_capacity,
    flora_temp_opt,
    flora_temp_width,
    buoyancy_from_structure,
    nutrient_content,
    nutrient_content_array,
    diet_efficiency,
    assimilated_fraction,
    NUTRIENT_PER_KG_LABILE,
    NUTRIENT_PER_KG_STRUCT,
)

from organism_store import OrganismStore, next_organism_id
from grid import Grid

# new logging
from simlog.events import Event, EventName
from simlog.sinks import EventHub
from simlog import records


_NAN_DICT = {
    "mean": float("nan"), "median": float("nan"),
    "p10":  float("nan"), "p25":    float("nan"),
    "p75":  float("nan"), "p90":    float("nan"),
}

def _stats_1d(x: np.ndarray) -> dict[str, float]:
    """
    Snabb statistik för små arrayer (typiskt n=10–100).
    Använder sort+indexering istf np.percentile — 17× snabbare för n=50.
    """
    if x.size == 0:
        return dict(_NAN_DICT)

    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return dict(_NAN_DICT)

    xs = np.sort(x)
    mean = float(xs.sum()) / n
    mid  = n >> 1
    median = float(xs[mid]) if n & 1 else float(xs[mid - 1] + xs[mid]) * 0.5

    # Linjär interpolation för percentiler (matchar np.percentile default)
    def _pct(p: float) -> float:
        idx = p * (n - 1)
        lo  = int(idx)
        hi  = lo + 1
        if hi >= n:
            return float(xs[n - 1])
        frac = idx - lo
        return float(xs[lo]) + frac * float(xs[hi] - xs[lo])

    return {
        "mean":   mean,
        "median": median,
        "p10":    _pct(0.10),
        "p25":    _pct(0.25),
        "p75":    _pct(0.75),
        "p90":    _pct(0.90),
    }

def _occupied_cells(store, fl) -> int:
    """
    Antal celler med minst en levande planta.

    Bincount och inte unique: unique sorterar, och vid trehundratusen plantor
    kostar det 13,3 ms mot 0,60 ms — tjugotvå gånger. Funktionen anropas två
    gånger per florasammanfattning.
    """
    if fl.size == 0:
        return 0
    c = store.cell_idx[fl]
    c = c[c >= 0]
    if c.size == 0:
        return 0
    return int(np.count_nonzero(np.bincount(c, minlength=int(store.n_cells))))


# Golv för höjden i ljusets skikt, m. En planta utan stjälk har ingen blad-
# täthet att dela ljuset efter; golvet håller `blad / H` ändligt.
LJUS_HOJD_MIN = 1e-9


def _ljus_i_skikt(cells: np.ndarray, hojd: np.ndarray, blad: np.ndarray,
                  k: float) -> np.ndarray:
    """
    Andelen av cellens ljus som varje planta fångar, med höjden i meter
    (0342, docs/vaxternas-livscykel.md 3.6).

    Bladen ligger jämnt från marken till plantans höjd `H`, med tätheten
    `d = blad / H` per meter (10.3: utan kronans bas är varje planta en buske
    med blad från marken). Ljuset släcks ut enligt Beer i bladarean ovanför,
    `exp(−k Λ(z))` (Monsi & Saeki 1953, refs/monsi-1953.pdf). Mellan två
    plantors höjder är tätheten konstant, `ρ = Σ d` över plantorna som når
    upp dit, och skiktet fångar `exp(−k Λ_topp) · (1 − exp(−k ρ Δh))`. Fångsten
    delas efter varje plantas täthet i skiktet. Plantan får alltså
    `a = d · Σ g` över skikten från sin topp ned till marken, där
    `g = exp(−k Λ_topp) · (1 − exp(−k ρ Δh)) / ρ`.

    Summan över cellen blir exakt `1 − exp(−k Σ blad)`, cellens fångst i 3.6,
    eftersom skikten teleskoperar. Lika höga plantor ger ett skikt med
    tjockleken noll och påverkar inte resultatet.

    Summorna går i samma ordning som i kärnan (`flora_growth`): per cell,
    efter fallande höjd och stabilt efter plantans ordning. Numpy-vägen tar
    rang för rang, vektoriserat över cellerna.
    """
    n = cells.size
    a = np.zeros(n, dtype=np.float64)
    if n == 0:
        return a
    H = np.maximum(hojd, LJUS_HOJD_MIN)
    d = blad / H
    o = np.lexsort((-H, cells))
    c_s = cells[o]
    H_s, d_s, b_s = H[o], d[o], blad[o]
    start = np.ones(n, dtype=bool)
    start[1:] = c_s[1:] != c_s[:-1]
    first = np.flatnonzero(start)
    cnt = np.diff(np.append(first, n))
    seg = np.cumsum(start) - 1
    last = np.append(first[1:] - 1, n - 1)

    # Nedåt: bladarean ovanför varje plantas topp och tätheten i skiktet
    # under den.
    lam_top = np.empty(n, dtype=np.float64)
    rho = np.empty(n, dtype=np.float64)
    D = np.zeros(first.size, dtype=np.float64)
    B = np.zeros(first.size, dtype=np.float64)
    for r in range(int(cnt.max())):
        sg = np.flatnonzero(cnt > r)
        p = first[sg] + r
        lam_top[p] = np.maximum(0.0, B[sg] - H_s[p] * D[sg])
        D[sg] += d_s[p]
        B[sg] += b_s[p]
        rho[p] = D[sg]

    nxt = np.zeros(n, dtype=np.float64)
    nxt[:-1] = H_s[1:]
    nxt[last] = 0.0
    dh = H_s - nxt
    g = np.zeros(n, dtype=np.float64)
    ok = rho > 0.0
    g[ok] = np.exp(-k * lam_top[ok]) * (-np.expm1(-k * rho[ok] * dh[ok])) / rho[ok]

    # Uppåt: summan av skikten från varje plantas topp till marken.
    S = np.zeros(first.size, dtype=np.float64)
    a_s = np.empty(n, dtype=np.float64)
    for r in range(int(cnt.max()) - 1, -1, -1):
        sg = np.flatnonzero(cnt > r)
        p = first[sg] + r
        S[sg] += g[p]
        a_s[p] = d_s[p] * S[sg]
    a[o] = a_s
    return a


@dataclass
class PopParams:
    init_pop: int = 12
    # Tick då faunan sätts in. 0 = vid start.
    #
    # Floran behöver omkring 15 000 tick för att nå jämvikt från sådd. Sätts
    # faunan in före det möter den en halvfärdig värld: sådden ger 56 procent
    # av jämviktens stående gröda, produktionen skalar med den, och ett bestånd
    # som ligger under bärkraften i den färdiga världen ligger över den i den
    # halvfärdiga.
    fauna_at: int = 0
    # Radie i kontinuerliga enheter för insättningsfläcken. 0 = jämn
    # utspridning över hela världen. Se `_fauna_spawn_pos`.
    fauna_spawn_radius: float = 0.0
    fauna_spawn_patches: int = 1
    # Omlandets randband (0371, varldens-skala 5.3 punkt 5). `invandring_
    # fonster_man` är τ, bandets tidskonstant mot landskapet längre ut, i
    # månader; den avgör också bandets bredd w = √(4·D·τ) och fönstret för
    # förflyttningens medel. Valt, inte uppmätt: en månad är långt över
    # dygnets brus och kort mot årstiden. `landskap_tau_man` är fönstret för
    # landskapets täthet, regionens och bandets tillsammans (användarens val
    # 4 december: ett år).
    invandring_fonster_man: float = 1.0
    landskap_tau_man: float = 12.0
    # Grupperna i traitrymden. `founder_group_sep` är avståndet mellan
    # gruppernas tyngdpunkter i logit-rymden, `founder_group_spread` en skala
    # på spridningen inom gruppen. 0 = alla ur samma fördelning.
    founder_group_sep: float = 0.0
    founder_group_spread: float = 1.0
    # Grundarnas kost ur scenariot (`FaunaSpec.kost`, 0370): "likformig"
    # eller "vaxtatare".
    founder_kost: str = "likformig"
    # Jämviktsdetektion för fördröjd insättning. Se `_fauna_release_now`.
    flora_eq_window: int = 1000
    flora_eq_tol: float = 0.01
    flora_eq_max_ticks: int = 40000
    # Flockmedlemskap som relation i tid (0379, `docs/varldens-skala.md` 2.3):
    # medan kamraten ses växer affiniteten mot 1 med tidskonstanten
    # `flock_tau_upp_dygn`, och medan den inte ses avtar den med
    # `flock_tau_ned_dygn`, båda räknade på tiden sedan djurets förra
    # synrunda. Före 0379 var det +0,25 per observation och ×0,90 per
    # synrunda, så att banden berodde på hur ofta djuret tittade.
    # *Kalibrerade* mot de talen vid den uppmätta synrundan, 2,0–2,2 dygn i
    # medel (`oppen6-256` frö 2–3, 0378): 0,90 per 2,0 dygn ger
    # τ = 2,0 / ln(1/0,90) = 19 dygn, och 0,25 per 2,2 dygn ger
    # τ = 2,2 / ln(1/0,75) = 7,6 dygn. Ingen källa.
    flock_tau_upp_dygn: float = 7.6
    flock_tau_ned_dygn: float = 19.0
    # Startvärde för `sociability` hos grundarna. None = normal slumpning.
    #
    # Reflexen använder `soc_bias = 2·soc − 1`, så nollpunkten ligger vid 0,5:
    # halva en uniformt slumpad startpopulation styr *bort* från artfränder.
    # Med detektion i storleksordningen tre procent av agenttickarna uttrycks
    # driften sällan nog att selektionen ska hinna verka, så egenskapen driver
    # i praktiken neutralt medan beståndet avgörs.
    #
    # Sätts värdet får alla grundare samma. Locus muteras normalt vidare, så
    # avkomman kan avvika — det är startfördelningen som styrs, inte taket.
    sociability_init: float | None = None
    # Spridning kring `sociability_init`, i logit-rymden. 0 = alla identiska.
    # Förvalet motsvarar ungefär ±0,08 i fenotyp kring 0,8 — samma
    # storleksordning som den stående variation en verklig grundarpopulation
    # bär, och drygt hundra gånger den effektiva mutations-sd:n per generation.
    sociability_init_sd: float = 0.5
    max_pop: int = 500
    # Initial floramassa som multipel av faunans initiala massa.
    #
    # Talet hör ihop med B_K och måste följa med när den ändras: såddet är
    # massastyrt, så större växter ger färre av dem. Med B_K på 11 och kvoten
    # kvar på 10 sås ett trettiotal jätteväxter i hela världen.
    #
    # Nivån 2000 är kalibrerad, inte härledd. Masslagret visade att
    # assimilerat och förbränt låg inom två procent av varandra, medan en
    # växande population kräver att intaget täcker underhåll plus egen
    # tillväxt plus avkomma — omkring fyra procent ovanpå underhållet.
    # Glappet på sex procent satt i primärproduktionen. En ekologi
    # har mer primärproduktion än konsumenter; modellen hade förhållandet
    # omvänt med faktor 138. Talet sätter utgångsläget, inte jämvikten —
    # om dynamiken inte bär det faller floran tillbaka, och då är det den
    # dynamiken som ska rättas.
    # Måltotal för sådden i kg. None = markens bördighet, alltså så tills den
    # fria näringspoolen är förbrukad. Sätts av scenariots `flora.sadd`.
    flora_init_target_kg: float | None = None
    # Starten ur modellen för jämvikten (0272, `flora.sadd: jamvikt`): varje
    # landcell får sin skattade massa, sina plantor, sin förna och sin fria
    # näring, dragna slumpvis kring skattningen. Se `_seed_flora_jamvikt`.
    flora_start_jamvikt: bool = False
    # Medelmassa per sådd planta. Antalet faller ut ur måltotalen dividerat med
    # det här talet, i stället för ur världens cellantal.
    #
    # 1,32 kg är den uppmätta jämviktsmassan per individ: 118 104 kg fördelat
    # på 89 319 plantor i en floraköring utan fauna över 30 000 tick. Sådden
    # hamnar därmed nära den struktur som ändå uppstår, i stället för att
    # behöva växa dit från fel håll.
    #
    # Tätheten är dessutom självbegränsande sedan sådden betalas ur marken: en
    # cell med `nutrient_init` = 0,117 kg fri näring (värdet före 0202)
    # räckte till omkring fem plantor av den här storleken, vilket är samma
    # storleksordning som jämviktens 5,45 per cell. Plantor som inte får
    # betalt krymps.
    flora_init_plant_mass: float = 1.32
    #
    # Efter Steg 4b betyder talet vad det säger. Bördigheten ligger i
    # `WorldParams.nutrient_init` och sådden debiteras marken, så det här är en
    # starttäthet och inte längre världens näringsmängd i förklädnad. Vid
    # M_1 = B_K är jämviktens stående biomassa omkring 180 000 kg, så 2000 sår
    # ungefär en sjundedel av den och låter världen växa in i resten.

    # `flora_mortality` och `flora_seedling_mort_mult` är borta. Livslängden
    # härleds nu ur strukturandelen — se phenotype.flora_lifespan — och
    # groddplantor som inte får näring försvinner av att förnafallet äter upp
    # dem, inte av en påslagen risk. Båda var postulat där det nu finns
    # mekanism.
    # Massa under vilken en planta räknas som död. Förnafallet är
    # multiplikativt och når därför aldrig noll av sig självt.
    flora_min_mass_frac: float = 1.0e-4
    # Tak på antal frön per planta och tick. Bara en beräkningsgräns: med
    # propagulmassa ner till 1e-4 kg kan en full pool annars ge tusentals frön
    # i ett svep, och etableringsutfallet dras ändå innan slots allokeras.
    flora_max_seeds_per_tick: int = 64
    # Fröpaket per moder och florapass (P13 F1): en moders frön landar i
    # K = min(antal frön, K_max) paket. Ett beräkningsval, inte biologi:
    # medelvärdet av etableringarna beror inte på K. Mätt mot spridningen frö
    # för frö över 40 år med tre frön (0498): K_max 1, 4, 16 och 64 låg alla
    # inom bruset mellan frön. 4 är valt som marginal inför blomningen (B1),
    # som samlar fröfallet till några veckor; då prövas talet igen.
    flora_fro_paket_max: int = 4
    # Fröbankens genotypplatser per cell och kull (P13 F2, beslut 3b,
    # användaren 7 december). Begränsar mångfalden lokalt, inte i
    # populationen; scenariofilens `flora.frobank_platser`.
    flora_frobank_platser: int = 5
    # Florans takt (P8 steg 2, variant a): tillväxt- och spridningspasset
    # körs var `flora_takt_dygn`:e dygn, för alla plantor samtidigt, med
    # passets tid som tidssteg. Sedan 0377 räknas takten i dygn och översätts
    # till tick (`Population._takt_tick`); vid dygnstick är det samma tal.
    # 1 är dygnstakten. Taket på frön "per tick" ovan är ett tak per dygn
    # och skalas med takten i dygn, så att fröflödet per tid står kvar.
    #
    # Förval veckotakt sedan 0288 (användarens beslut 1 december), uppmätt i
    # runs/takt (docs/varldens-skala.md 2.4): 2,2 gånger snabbare; vattnet,
    # egenskaperna och årstiden inom frönas spridning, men produktionen 5 %
    # och kvävet 10 % lägre än med dygnstakt. Milstolpar och mätningar av
    # kvävets nivå körs med dygnstakt (`--flora-takt 1`).
    flora_takt_dygn: int = 7
    # Inkomstens takt (0385, `docs/varldens-skala.md` 2.3): anspråken,
    # upptaget, ljuset, vattnet och andningen till kolförrådet går var
    # `flora_inkomst_takt_dygn`:e dygn; förnafallet, döden, allokeringen och
    # spridningen i `flora_takt_dygn` ovan. Förval en vecka, som
    # tillväxten, så att floran inte räknas oftare än före delningen
    # (användaren 5 december). Dygnstakt (1) tar ned veckotaktens
    # förskjutning i kvävet och produktionen och kan väljas vid milstolparna.
    flora_inkomst_takt_dygn: int = 7
    # Världens takt i dygn (0377, `docs/varldens-skala.md` 2.3): vattnet,
    # näringen, förnan och temperaturen. Passet går var `takt_varld_dygn`:e
    # dygn med passets tid som tidssteg; vid dygnstick är det varje tick.
    takt_varld_dygn: int = 1
    # Andel av propagulmassan under vilken en groddplanta räknas som förlorad.
    flora_seedling_floor: float = 0.5

    # Tillväxtpassets väg. "numba" kompilerar kärnan vid första anropet;
    # "numpy" kör referensvägen. Båda ska ge samma utfall — flaggan finns för
    # att kunna jämföra dem elementvis på samma tillstånd, vilket är den enda
    # verifiering som säger något. Faller tillbaka på numpy om numba saknas.
    flora_growth_backend: str = "numba"

    store_growth_min_chunk: int = 256
    store_growth_factor: float = 2.0
    
    n_traits: int = 51   # +2: vattengrindens loci 49–50 (0559); 49 sedan blomningen (0505)

    spawn_jitter_r: float = 1.5

    carcass_yield: float = 0.65  # currently unused (carcass mass = remaining M)
    carcass_rad: int = 2

    # Andel av rotmassan som betning inte når. Betningshorisonten stannade
    # tidigare vid roten, och eftersom tuggan normalt är större än
    # medianplantans skott hamnade plantan på exakt skott = 0. Då är bladarean
    # noll, ljuset noll och `can_grow` falskt — plantan kunde aldrig växa igen.
    # Uppmätt: 83 procent av floran stod på skott = 0, de höll 66 procent av
    # all rotmassa, och av 2 693 följda plantor fick ingen enda tillbaka ett
    # skott på 1 000 tick.
    #
    # Refugen mäts mot roten och inte mot skottet. En andel av skottet krymper
    # geometriskt vid upprepade passager och rundas till noll i float32 — med
    # den varianten föll skott = 0 bara till 67 procent. Mot rotmassan är golvet
    # stabilt och representerbart.
    flora_meristem_frac: float = 0.10

    # Takt för rotens återgång mot `flora_root_alloc` när plantan betats ner.
    # Utan den behåller en nedbetad planta hela sitt näringsanspråk: anspråket
    # räknas ur rotmassan, och betningen rör inte roten. Nedbetade plantor blev
    # anspråkshållare som blockerade nyrekrytering. Vid 0,5 är återgången för
    # hård och floran faller till en fjärdedel; 0,1 sänker rotandelen från 0,85
    # till 0,66 och ger flest djur.
    flora_root_dieback: float = 0.1
    # Kväveåtertagning vid bladens förnafall (0291): andelen av bladens labila
    # kväve som plantan drar tillbaka till reserven innan bladet fälls. 62,1 %
    # är det globala medlet över 948 observationer (Vergutz m.fl. 2012,
    # refs/vergutz-2012.pdf, s. 211; gräs 74,6 %). Rötterna återtar knappt
    # något (Gordon & Jackson 2000: levande och döda fina rötter har samma N).
    flora_kvave_atertagning: float = 0.621
    # Stående döda (0361): andelen av plantans stående döda som faller till
    # förnan per månad. Skottets förnafall står kvar som döda blad och strån
    # tills det vittrar och faller. **Konvention**, inte förankrad i en källa:
    # 0,1 per månad ger en uppehållstid på tio månader, så att det som dör på
    # hösten står kvar genom vintern. Storleksordningen ska prövas mot
    # mätningar av stående dött i gräsmark (TODO.md).
    flora_dod_fall: float = 0.1

    # sampling
    sample_dt: float = 1.0
    sample_avoid_repeat_k: int = 0

    warm_age_max_s: float = 60.0
    warm_cd_max_s: float = 8.0

    mating_radius: float = 3.0   # var 1.5 — vid 50 agenter på 64×64 gav det bara ~9% chans att mötas; 3.0 ger ~35%

    # --- Rekurrent minnesdimension ---
    # Varje agent bär en h-vektor av denna storlek mellan stegen.
    # 0 = ingen rekurrens (bakåtkompatibelt).
    # Rekommendation: 8–16 för ett balanserat minne/kostnad-förhållande.
    h_dim: int = 8

    # --- Genetisk kompatibilitet (reproduktiv isolering) ---
    # Parningssannolikhet P = exp(-d2_norm / 2*sigma2) dar d ar normaliserat
    # avstand i trait-rymden. Se genetics.genetic_compatibility() for detaljer.
    #
    # Rekommenderat flode: borja med compat_sigma=2.0 (permissivt) tills
    # populationen ar stabil, sank sedan mot 0.5-1.0 for artbildning.
    compat_sigma: float = 2.0    # bredden pa kompatibilitetsklockan
    compat_enabled: bool = True  # False = alla kan para sig med alla (debug)


@dataclass
class SenseBatch:
    alive: list[Agent]
    alive_slots: np.ndarray
    X: np.ndarray
    BC_list: list[tuple[float, float]]


@dataclass
class DecisionBatch:
    plans: list[tuple[Agent, object]]
    plan_slots: np.ndarray


@dataclass
class BodyBatch:
    body_inputs: list[tuple[Agent, object]]
    body_slots: np.ndarray
    
# Antal omförsök när en lottad position hamnar i vatten. Åtta räcker för att
# en fläck som till nio tiondelar ligger torrt aldrig ska misslyckas, och gör
# ändå ingen skada när fläcken är en ö.
_TORR_FORSOK = 8

# Faunans energiflöden i poploggen (0210): kroppens egna flöden ur `last_flux`,
# summerade över loggintervallet för varje djur som fullföljde sitt steg.
_EFL_FLOW_KEYS = (
    "food_bio_kg", "food_carcass_kg", "E_in_bio", "E_in_carcass", "E_in_total",
    "E_loss_digest_bio", "E_loss_digest_carcass", "E_loss_basal", "E_loss_compute",
    "E_loss_sense", "E_loss_loco", "E_loss_thermo", "E_loss_gest_overhead",
    "E_build_growth", "E_build_gestation", "E_loss_repair", "E_from_catabolism",
    "E_loss_catabolism", "dM_growth", "dM_gestation", "dM_catabolism",
)
# Ledgerns egna termer, som `last_flux` saknar: energin som lagrades ur
# intaget, dräneringarna som helhet, materialet som flyttades ur reserven in i
# vävnad och foster, och överskottet över reservtaket. Med dem stänger
# `E_step_store` mot kroppens ledger:
#   E_step_store = E_store + E_from_catabolism − E_out_drain − E_build_gestation
#                  − E_loss_repair − E_material − E_overflow − E_build_growth
_EFL_LEDGER_KEYS = ("E_store", "E_out_drain", "E_material", "E_overflow")
# **Kroppens pass i kärnan (0406).** `False` kör `Body.step` djur för djur,
# referensvägen; kärnan är bitlik med den.
KROPP_I_KARNA = True
# **Rörelsen i kärnan (0408).** `False` kör `Agent.execute_action_plan` djur
# för djur, referensvägen.
RORELSE_I_KARNA = True
# **Tuggan i kärnan (0410).** `False` kör numpyvägen i
# `_consume_flora_from_store`, referensvägen.
BETE_I_KARNA = True
# Tuggorna för alla djur i en kärna (0431). `False` tar dem djur för djur
# genom `Agent._perform_feeding`, som äger semantiken. Instrument som kopplar
# in sig i `_consume_flora_from_store` ska sätta `False`.
BETE_ALLA_I_KARNA = True
# **Nätets utdata avkodas samlat (0411).** `False` avkodar djur för djur i
# `Agent.plan_actions`, referensvägen.
AVKODA_SAMLAT = True
# **Valet och efterarbetet i kärnan (P12 E4a, 0433).** `False` går djur för
# djur genom `Agent.plan_actions`, referensvägen, som äger semantiken.
# Kärnvägen går förbi `Agent._valj_anspravk` och `Agent._kostnad_vag`:
# verktyg som lindar dem ska sätta `False`. Instrument som bara bokför valet
# använder kroken `agent.EFTER_VALET`, som båda vägarna anropar.
BESLUT_I_KARNA = True
# Anspråken i kärna över tabellen (0457) för de djur vars väg går att
# räkna ur kolumner; False låter alla gå genom `Agent._plan_fore_valet`,
# som äger semantiken. Gäller bara när `BESLUT_I_KARNA` är på.
ANSPRAK_I_KARNA = True
# Tarmens tömning i kärna över tabellen (0442); False går djur för djur
# genom `Agent.tarm_tom`, som äger semantiken.
TARM_I_KARNA = True
# Efterarbetet efter rörelsen i kärna (0446): smältningen, tarmens
# bokföring, aktiviteten och kroppens indata. False går djur för djur genom
# `Agent._efter_rorelsen`, som äger semantiken.
EFTER_I_KARNA = True
# Betets begäran i kärna (0448); False går djur för djur genom
# `Agent._bete_begaran`, som äger semantiken.
BEGARAN_I_KARNA = True
# Sinnenas cacheväg i svep över tabellen (0459): djuren som inte har en
# synrunda den här ticken får hungern, tröttheten, skadan och spåret i
# nätets indata skrivna för alla på en gång. False går djur för djur genom
# `Agent.build_inputs`, som äger semantiken.
SINNEN_I_SVEP = True
# Parningsläget i svep (0460): den mjuka grinden, avsvalningen och
# sinnenas upplåsning för alla djur på en gång. False går djur för djur
# genom `_mating_mode_slot`, som äger semantiken.
PARNING_I_SVEP = True
# Flockens relation vid synrundan i kärna över kanttabellen (0464); False
# går djur för djur genom `_flockslinga_python`, som äger semantiken.
FLOCK_I_KARNA = True
# Instrumentet för reservuttagen (`run_headless.instrument_reserv`) sätter en
# funktion `(etikett, begärt, givet, reserven före)` här; kärnan bokför då
# uttagen och passet lämnar dem i stegets ordning.
KROPP_RESERV_MATT = None
_KROPP_S_HAMTA = operator.attrgetter(*kk.S_NAMN)
# Kroppens indata i tabellen ligger i kroppskärnans ordning (0445).
_NI_TAB = len(_ft_mod.INDATA)
assert tuple(kk.I_NAMN[:_NI_TAB - 1]) == _ft_mod.INDATA[:-1]
assert (kk.I_EXTRA, kk.I_TENV, kk.I_SUBM, kk.I_AGE, kk.I_CARRIED) == (12, 13, 14, 15, 16)
# Parametermatrisens kolumner (`FaunaTabell.P`, 0441): kroppskärnans
# parametrar, rörelsekärnans, och sällskapligheten.
_PK0, _PK1 = 0, kk.NP
_PR0, _PR1 = kk.NP, kk.NP + rk.NR
_P_SOC = kk.NP + rk.NR
# Kostpreferensen och betets räckvidd i celler (0448).
_P_DIET = _P_SOC + 1
_P_REACH = _P_SOC + 2
# Vägkostnadens tal för valet (0451): vikten, bäringens marginal och
# antalet prov längs vägen.
_P_KVIKT = _P_SOC + 3
_P_MARG = _P_SOC + 4
_P_NPROV = _P_SOC + 5
# Anspråkens parametrar (0457), i `anspravk_karna.R_*`:s ordning efter
# sällskapligheten och kosten: jaktförmågan och dess exponent, trösklarna
# för hot och byte, grannminnets längd i tick, synvidden,
# sällskapsbehovets tidskonstant, kroppstemperaturens gränser och
# köldaversionen.
_P_ANSP = _P_SOC + 6
# Parningslägets grind (0460): massan som krävs, i store:s torra massa,
# och säsongsgrindens skärpa.
_P_MREPRO = _P_ANSP + 10
_P_BSYNC = _P_ANSP + 11
# Häckningsfasens dragning mot flocken (0464).
_P_BPULL = _P_ANSP + 12
# Parningens anspråk (0466): massan som krävs, våt (`max(M_min,
# M_repro_min)`), motivationens tidskonstant, och närhetens gränser
# (`attack_range`, `mate_search_radius`).
_P_MREQ = _P_ANSP + 13
_P_RTAU = _P_ANSP + 14
_P_ARANGE = _P_ANSP + 15
_P_MRAD = _P_ANSP + 16
_NPAR = _P_ANSP + 17
_ANSP_R = np.zeros(ak.NR, dtype=np.int64)
_ANSP_R[ak.R_SOC] = _P_SOC
_ANSP_R[ak.R_DIET] = _P_DIET
_ANSP_R[ak.R_HUNT_EFF:ak.R_COLD + 1] = np.arange(_P_ANSP, _P_ANSP + 10)
_ANSP_R[ak.R_MREQ:ak.R_MRAD + 1] = np.arange(_P_MREQ, _P_MRAD + 1)
_ANSP_R[ak.R_ECAP] = _PK0 + kk.P_E_CAP_PER_M
assert ak.R_COLD - ak.R_HUNT_EFF == 9
_ANSP_Q = np.zeros(ak.NQ, dtype=np.int64)
for _q, _k in (
        (ak.Q_X, _ft_mod.K_X), (ak.Q_Y, _ft_mod.K_Y), (ak.Q_HEAD, _ft_mod.K_HEAD),
        (ak.Q_VILAR, _ft_mod.K_VILAR), (ak.Q_LAST_SPEED, _ft_mod.K_LAST_SPEED),
        (ak.Q_MATE_SEARCH, _ft_mod.K_MATE_SEARCH),
        (ak.Q_HIT_N, _ft_mod.K_HIT_N), (ak.Q_HIT_NU, _ft_mod.K_HIT_NU),
        (ak.Q_HIT_ND, _ft_mod.K_HIT_ND), (ak.Q_HIT_SLOT, _ft_mod.K_HIT_SLOT),
        (ak.Q_HIT_ID, _ft_mod.K_HIT_ID),
        (ak.Q_NB_X, _ft_mod.K_NB_X), (ak.Q_NB_Y, _ft_mod.K_NB_Y),
        (ak.Q_NB_H, _ft_mod.K_NB_H), (ak.Q_NB_ALDER, _ft_mod.K_NB_ALDER),
        (ak.Q_NB_FINNS, _ft_mod.K_NB_FINNS),
        (ak.Q_SALL_K, _ft_mod.K_SALL_K), (ak.Q_SALL_X, _ft_mod.K_SALL_X),
        (ak.Q_SALL_Y, _ft_mod.K_SALL_Y), (ak.Q_SALL_FINNS, _ft_mod.K_SALL_FINNS),
        (ak.Q_FA_X, _ft_mod.K_FA_X), (ak.Q_FA_Y, _ft_mod.K_FA_Y),
        (ak.Q_FA_FINNS, _ft_mod.K_FA_FINNS),
        (ak.Q_HORT_FINNS, _ft_mod.K_HORT_FINNS), (ak.Q_SBEHOV, _ft_mod.K_SBEHOV),
        (ak.Q_SEK_NB, _ft_mod.K_SEK_NB), (ak.Q_SEK_NC, _ft_mod.K_SEK_NC),
        (ak.Q_SEK_NANG, _ft_mod.K_SEK_NANG), (ak.Q_SEK_B, _ft_mod.K_SEK_B),
        (ak.Q_SEK_C, _ft_mod.K_SEK_C), (ak.Q_SEK_ANG, _ft_mod.K_SEK_ANG),
        (ak.Q_SVALT, _ft_mod.KB0 + kk.S_SVALT), (ak.Q_TB, _ft_mod.KB0 + kk.S_TB),
        (ak.Q_VG_N, _ft_mod.K_VG_N), (ak.Q_VG_X, _ft_mod.K_VG_X),
        (ak.Q_VG_Y, _ft_mod.K_VG_Y),
        (ak.Q_SS_N, _ft_mod.K_SS_N), (ak.Q_SS_CX, _ft_mod.K_SS_CX),
        (ak.Q_SS_CY, _ft_mod.K_SS_CY), (ak.Q_SS_HX, _ft_mod.K_SS_HX),
        (ak.Q_SS_HY, _ft_mod.K_SS_HY),
        (ak.Q_HORT_X, _ft_mod.K_HORT_X), (ak.Q_HORT_Y, _ft_mod.K_HORT_Y),
        (ak.Q_HORT_ID, _ft_mod.K_HORT_ID),
        (ak.Q_BM, _ft_mod.KB0 + kk.S_M), (ak.Q_BM_FAST, _ft_mod.KB0 + kk.S_M_FAST),
        (ak.Q_BM_SLOW, _ft_mod.KB0 + kk.S_M_SLOW),
        (ak.Q_RES_CAP, _ft_mod.KB0 + kk.S_RES_CAP),
        (ak.Q_REPRO_CD, _ft_mod.K_REPRO_CD_S),
        (ak.Q_MATING, _ft_mod.K_MATING_MODE), (ak.Q_BEARARE, _ft_mod.K_BEARARE)):
    _ANSP_Q[_q] = _k
del _q, _k
assert (bk.X_REF, bk.X_HIND, bk.X_VIKT, bk.X_MARG, bk.X_RACK, bk.X_NPROV,
        bk.X_HUNGER, bk.X_DIET) == tuple(range(bk.X_REF, bk.X_REF + 8))
# Efterarbetets kärna (0446): kolumnerna och konstanterna den läser.
_EFTER_KOL = np.zeros(tk.NQ, dtype=np.int64)
_EFTER_KOL[tk.Q_M] = _ft_mod.KB0 + kk.S_M
_EFTER_KOL[tk.Q_MFAST] = _ft_mod.KB0 + kk.S_M_FAST
_EFTER_KOL[tk.Q_MSLOW] = _ft_mod.KB0 + kk.S_M_SLOW
_EFTER_KOL[tk.Q_NPOOL] = _ft_mod.KB0 + kk.S_N_POOL
_EFTER_KOL[tk.Q_TARM_F] = _ft_mod.K_TARM_F
_EFTER_KOL[tk.Q_ASSIM] = _ft_mod.K_ASSIM
_EFTER_KOL[tk.Q_ALLOW_EAT] = _ft_mod.K_P_ALLOW_EAT
_EFTER_KOL[tk.Q_KI0] = _ft_mod.KI0
_EFTER_KOL[tk.Q_P_ELAB] = _PK0 + kk.P_E_LAB
_EFTER_KOL[tk.Q_P_PRED] = _PK0 + kk.P_PREDATION
_EFTER_KOL[tk.Q_P_VREF] = _PK0 + kk.P_V_REF
_EFTER_KOL[tk.Q_P_VREF_M] = _PK0 + kk.P_V_REF_M
_EFTER_KOL[tk.Q_P_VEXP] = _PK0 + kk.P_V_EXP


def _efter_konstanter() -> np.ndarray:
    """Efterarbetets konstanter i `tarm_karna.C_*`:s ordning, lästa nu."""
    C = np.empty(tk.NC, dtype=np.float64)
    C[tk.C_LEAN] = _ph.LEAN_DM_FRAC
    C[tk.C_GLYC_W] = _ph.GLYCOGEN_WATER_PER_KG
    C[tk.C_ADIPOSE] = _ph.ADIPOSE_LIPID_FRAC
    C[tk.C_RET_COEF] = _ph.RETENTION_H_COEF
    C[tk.C_RET_EXP] = _ph.RETENTION_EXP
    C[tk.C_FERM_RATE] = _ph.FERM_RATE_PER_H
    C[tk.C_E_LABILE] = _ph.E_FOOD_LABILE_J_PER_KG
    C[tk.C_E_FIBER] = _ph.E_FIBER_J_PER_KG
    C[tk.C_FERM_LOSS] = _ph.FERMENTATION_LOSS
    C[tk.C_LIGNIN] = _ph.LIGNIN_SHARE_MAX
    C[tk.C_N_LAB] = _ph.NUTRIENT_PER_KG_LABILE
    C[tk.C_N_STRUCT] = _ph.NUTRIENT_PER_KG_STRUCT
    return C


# Betets begäran i kärna (0448): kolumnerna och konstanterna den läser.
_BEG_KOL = np.zeros(tk.NRB, dtype=np.int64)
_BEG_KOL[tk.R_M] = _ft_mod.KB0 + kk.S_M
_BEG_KOL[tk.R_MFAST] = _ft_mod.KB0 + kk.S_M_FAST
_BEG_KOL[tk.R_MSLOW] = _ft_mod.KB0 + kk.S_M_SLOW
_BEG_KOL[tk.R_NPOOL] = _ft_mod.KB0 + kk.S_N_POOL
_BEG_KOL[tk.R_TARM_F] = _ft_mod.K_TARM_F
_BEG_KOL[tk.R_ASSIM] = _ft_mod.K_ASSIM
_BEG_KOL[tk.R_ALLOW_EAT] = _ft_mod.K_P_ALLOW_EAT
_BEG_KOL[tk.R_RES_CAP] = _ft_mod.KB0 + kk.S_RES_CAP
_BEG_KOL[tk.R_KG_UT] = _ft_mod.KB0 + kk.S_KG_UT
_BEG_KOL[tk.R_P_ELAB] = _PK0 + kk.P_E_LAB
_BEG_KOL[tk.R_P_CAP] = _PK0 + kk.P_E_CAP_PER_M
_BEG_KOL[tk.R_P_DIET] = _P_DIET


def _begarans_konstanter() -> np.ndarray:
    """Begärans konstanter i `tarm_karna.B_*`:s ordning, lästa nu."""
    C = np.empty(tk.NB, dtype=np.float64)
    C[tk.B_LEAN] = _ph.LEAN_DM_FRAC
    C[tk.B_GLYC_W] = _ph.GLYCOGEN_WATER_PER_KG
    C[tk.B_ADIPOSE] = _ph.ADIPOSE_LIPID_FRAC
    C[tk.B_E_GLY] = _ph.E_GLYCOGEN_J_PER_KG
    C[tk.B_E_LIP] = _ph.E_LIPID_J_PER_KG
    C[tk.B_TARM_COEF] = _ph.TARM_DMC_COEF
    C[tk.B_TARM_EXP] = _ph.TARM_DMC_EXP
    C[tk.B_FARD_REF] = _ph.FARD_M_S_REF
    C[tk.B_FARD_EXP] = _ph.FARD_EXP
    C[tk.B_LENGTH_UNIT] = _ph.LENGTH_UNIT_M
    C[tk.B_DIET_EXP] = _ph.DIET_EFF_EXP
    C[tk.B_MUN_REF] = _ph.MUN_MM_REF
    C[tk.B_MUN_EXP] = _ph.MUN_EXP
    C[tk.B_TACKA] = _ph.TACKA_KG
    C[tk.B_TAK_REF] = _ph.TUGG_TAK_KG_REF
    C[tk.B_TAK_EXP] = _ph.TUGG_TAK_EXP
    C[tk.B_TUGG_REF] = _ph.TUGGNING_KG_MIN_REF
    C[tk.B_TUGG_EXP] = _ph.TUGGNING_EXP
    return C


# Planens fem första kolumner ligger i beslutskärnans ordning (0439).
assert (bk.U_TURN, bk.U_THRUST, bk.U_ALLOW_MOVE, bk.U_ALLOW_EAT,
        bk.U_EXPLORE) == (0, 1, 2, 3, 4)
assert _ft_mod.PLANENS[:5] == ("turn", "thrust", "allow_move", "allow_eat",
                               "explore_drive")
# Rörelsekärnans indata och utdata som tabellens kolumner (0438).
_RK_IN = (
    (rk.X_X, _ft_mod.K_X), (rk.X_Y, _ft_mod.K_Y), (rk.X_HEAD, _ft_mod.K_HEAD),
    (rk.X_FG, _ft_mod.KB0 + kk.S_NAMN.index("Fg")),
    (rk.X_M, _ft_mod.KB0 + kk.S_NAMN.index("M")),
    (rk.X_M_PEAK, _ft_mod.KB0 + kk.S_NAMN.index("_M_peak")),
    (rk.X_D, _ft_mod.KB0 + kk.S_NAMN.index("D")),
    (rk.X_A, _ft_mod.KB0 + kk.S_NAMN.index("A")),
    (rk.X_DRIFT_DX, _ft_mod.K_DRIFT_DX), (rk.X_DRIFT_DY, _ft_mod.K_DRIFT_DY),
    (rk.X_PATH, _ft_mod.K_PATH_LEN), (rk.X_DISP_X, _ft_mod.K_DISP_X),
    (rk.X_DISP_Y, _ft_mod.K_DISP_Y),
    # planen (0439)
    (rk.X_TURN, _ft_mod.K_P_TURN), (rk.X_THRUST, _ft_mod.K_P_THRUST),
    (rk.X_ALLOW, _ft_mod.K_P_ALLOW_MOVE), (rk.X_EXPLORE, _ft_mod.K_P_EXPLORE),
)
_RK_X_IN = np.array([x for x, _ in _RK_IN], dtype=np.intp)
_RK_K_IN = np.array([k for _, k in _RK_IN], dtype=np.intp)
_RK_UT = (
    (rk.U_X, _ft_mod.K_X), (rk.U_Y, _ft_mod.K_Y), (rk.U_HEAD, _ft_mod.K_HEAD),
    (rk.U_SPEED, _ft_mod.K_LAST_SPEED), (rk.U_V_EGEN, _ft_mod.K_V_EGEN),
    (rk.U_MV_DIR, _ft_mod.K_MV_DIR), (rk.U_MV_SD, _ft_mod.K_MV_SD),
    (rk.U_MV_STEP, _ft_mod.K_MV_STEP), (rk.U_PATH, _ft_mod.K_PATH_LEN),
    (rk.U_DISP_X, _ft_mod.K_DISP_X), (rk.U_DISP_Y, _ft_mod.K_DISP_Y),
)
_RK_U_UT = np.array([u for u, _ in _RK_UT], dtype=np.intp)
_RK_K_UT = np.array([k for _, k in _RK_UT], dtype=np.intp)
# Kroppens kolumner i faunans tabell ligger i kärnans ordning (0437).
assert tuple(n for n, _ in _ft_mod.KROPPENS) == kk.S_NAMN
# Kolumnerna kärnan skriver: alla utom de tre sista, som den bara läser.
_KB_SKRIV = slice(_ft_mod.KB0, _ft_mod.KB1 - 3)
assert kk.S_NAMN[-3:] == ("gestating", "gest_M_target", "_n_pool_cap_frac")
_KROPP_K = kk.konstanter()
_KROPP_DODSORSAK = {kk.ST_DAMAGE: "damage", kk.ST_STARVATION: "starvation",
                    kk.ST_HAZARD: "hazard"}

# Nycklarnas plats i kroppens diagnostiktupler (0405).
_EFL_FLOW_INDEX = tuple((k, DIAG_FLUX_INDEX[k]) for k in _EFL_FLOW_KEYS)
_EFL_LEDGER_INDEX = tuple((k, DIAG_LEDGER_INDEX[k]) for k in _EFL_LEDGER_KEYS)
# Kärnans väg summerar flödena kolumnvis (0407): nycklarna i den ordning
# `_efter_kroppen` lägger till dem, och kolumnerna i kärnans diagnostik.
_EFL_LEVANDE = ("E_step_store",) + _EFL_FLOW_KEYS + _EFL_LEDGER_KEYS
_EFL_DOENDE = ("E_step_store_dying",)
_EFL_ALLA = _EFL_LEVANDE + _EFL_DOENDE
_EFL_FLOW_KOL = np.array([j for _, j in _EFL_FLOW_INDEX], dtype=np.int64)
_EFL_LEDGER_KOL = np.array([j for _, j in _EFL_LEDGER_INDEX], dtype=np.int64)
# Reservens förändringar, i J, som tillsammans ska vara lika med förändringen
# av `E_store_sum` mellan två poster. Tecknet är reservens: negativt är uttag.
#   E_step_store        Body.step för djur som fullföljde steget
#   E_step_store_dying  Body.step för djur som dog i steget (odelat)
#   E_mating            parningskostnaden, partnern
#   E_birth_parent      bäraren vid födseln: påfyllning, gåva, reproduktionskostnad
#   E_newborn           ungarnas startreserv
#   E_attack            angriparens kostnad
#   E_founders          startdjurens reserv vid insättning
#   E_death             reserven som lämnar beståndet vid döden (till kadavret)
# `E_unaccounted` är förändringen minus posternas summa och ska vara noll på
# avrundning när; allt annat är en väg som inte bokförs.
#   E_milk_mor          moderns reserv, mjölken och dess syntesarbete
#   E_milk_unge         ungens reserv, mjölkens fett och laktos
_EFL_POSTS = (
    "E_step_store", "E_step_store_dying", "E_mating", "E_birth_parent",
    "E_newborn", "E_attack", "E_founders", "E_death",
    "E_milk_mor", "E_milk_unge",
)


def _lamnar_flacken(forlorare, vinnare, plan):
    """
    Förloraren lämnar fläcken (0248). Returnerar en ny plan.

    Att beta efter vinnaren kostade nästan inget: uppmätt i 0246 betade
    vinnare och förlorare lika mycket per kilo kropp, eftersom fläcken sällan
    var uppäten när förloraren kom fram. I naturen är det inte förturen som gör
    en förlust dyr, utan att den underlägsna **måste lämna** och söka bete
    någon annanstans. Det är också den minsta formen av täthetsberoende
    utvandring (mekanism 5 i `docs/design-regleringen.md`): trängda,
    underlägsna individer sprids ut.

    Planen får rubriken bort från vinnaren och flyktens fart, `thrust` minst
    0,95 som flyktanspråkets minimum. Förloraren betar sedan där den hamnar,
    eftersom betet sker efter förflyttningen i samma tick. Står de på samma
    punkt behålls den egna rubriken.
    """
    dx, dy, d = vinnare._torus_delta_to(forlorare)
    if d > 1e-9:
        bort = math.atan2(dy, dx)
        turn = forlorare._signed_angle(bort - float(forlorare.heading)) / math.pi
        turn = max(-1.0, min(1.0, turn))
    else:
        turn = 0.0
    # Planen är en vy över djurets rad (0439) och skrivs om på plats.
    plan.turn = float(turn)
    plan.allow_move = 1.0
    plan.thrust = max(float(plan.thrust), 0.95)
    return plan


def _rangminne(a) -> dict:
    """
    Djurets minne av utfallet mot varje motståndare, keyat på id (0247).

    `"vinst"` eller `"förlust"`. Avtar inte; en rangordning i naturen står sig
    tills den utmanas. Id återanvänds aldrig, så en död motståndares post kan
    inte förväxlas med en levande — den rensas bara för att minnet inte ska
    växa, se `_minns`.
    """
    m = getattr(a, "_rang", None)
    if m is None:
        m = {}
        a._rang = m
    return m


def _minns(a, motstandare, utfall: str, levande_id: set) -> None:
    """
    Skriv in utfallet i `a`s minne. Växer minnet över 64 poster rensas de om
    motståndare som inte längre lever; det påverkar inget utfall, eftersom en
    död motståndare aldrig möts igen.
    """
    m = _rangminne(a)
    m[int(motstandare.id)] = utfall
    if len(m) > 64:
        for k in [k for k in m if k not in levande_id]:
            del m[k]


# Ögats plats kvantiseras till den här längden när siktlinjens tal dras
# (0384): flyttar ögat mindre än så ser det samma blad, mer ger ett nytt
# mönster. *Storleksordning:* en plantas krona i ängen, decimeter till meter.
# Vid dygnstick rör sig djuren 6–28 m per tick, långt över längden, så talet
# är inte känsligt för den.
SIKT_KORR_M = 1.0


# Följandet vid ett uppbrott (0425, `docs/synens-axlar.md` 11, steg c).
# Pillot m.fl. 2011 (`refs/pillot-2011.pdf`), ekvation 1 och figur 3G: takten
# att följa är `μ(D, S) = α · D^β / S^γ` per sekund, där D är antalet som
# gått och S antalet som står kvar, den som väljer medräknad. Får i grupper
# om 2–8; 95 % följde inom tolv sekunder.
FOLJ_ALFA_PER_S = 0.19
FOLJ_BETA = 1.16
FOLJ_GAMMA = 0.6


# Den torra vägens kedja i en numbakärna (0429). `False` kör numpyvägen,
# som äger semantiken.
TORR_VAG_I_KARNA = True


def _folj_tal(seed: int, ids: np.ndarray, tick: int) -> np.ndarray:
    """
    Ett fast tal i [0, 1) per djur och tick för följandet (0425). Splitmix64
    över (frö, id, tick), så att dragningen inte tar ur populationens
    slumpström.
    """
    i = np.asarray(ids, dtype=np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (np.uint64(int(seed) & 0xFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)
             + i * np.uint64(0xBF58476D1CE4E5B9)
             + np.uint64(int(tick) & 0xFFFFFFFF) * np.uint64(0x94D049BB133111EB)
             + np.uint64(0x5851F42D4C957F2D))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def _ogats_kod(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Heltalskod för ögats plats kvantiserad till `SIKT_KORR_M` (0384)."""
    s = float(_ph.LENGTH_UNIT_M) / SIKT_KORR_M
    qx = np.floor(np.asarray(x, dtype=np.float64) * s).astype(np.int64) & 0xFFFFF
    qy = np.floor(np.asarray(y, dtype=np.float64) * s).astype(np.int64) & 0xFFFFF
    return qx | (qy << 20) | (1 << 41)


def _siktlinjens_tal(seed: int, ca: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """
    Ett fast tal i [0, 1) för siktlinjen mellan ändpunkterna `ca` och `cb`
    (0384, `docs/synens-axlar.md` 4). Genomsläppet τ räknas ur bladen i
    cellerna längs linjen, men var bladen sitter inom cellerna är okänt.
    Talet står för den okända placeringen: linjen är öppen när talet är
    under τ. En ändpunkt är ett öga (`_ogats_kod`, platsen på
    `SIKT_KORR_M`) eller en cell (cellindex). Talet är detsamma åt båda
    hållen och ändras bara när någon ändpunkt flyttar, så synen hänger på
    växterna och rörelsen, inte på hur ofta djuret tittar. Splitmix64 över
    (frö, minsta ändpunkten, största).
    """
    a = np.asarray(ca, dtype=np.int64).astype(np.uint64)
    b = np.asarray(cb, dtype=np.int64).astype(np.uint64)
    lo = np.minimum(a, b); hi = np.maximum(a, b)
    with np.errstate(over="ignore"):
        x = (np.uint64(int(seed) & 0xFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)
             + lo * np.uint64(0xBF58476D1CE4E5B9) + hi * np.uint64(0x94D049BB133111EB))
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def anspravkens_parametrar(a) -> tuple:
    """
    Anspråkens parametrar för ett djur (0457), i `anspravk_karna.R_HUNT_EFF`
    … `R_COLD`:s ordning, med samma förval och uttryck som
    `Agent._plan_fore_valet` och `Agent._samla_anspravk` läser dem med.
    """
    AP = a.AP
    ph = a.pheno
    hunt_exp = float(getattr(AP, "hunt_diet_exp", 1.5))
    pred = float(getattr(ph, "predation", 0.0))
    diet = float(getattr(ph, "diet", 0.5))
    return (
        pred * (diet ** hunt_exp), hunt_exp,
        float(AP.threat_predation_min), float(AP.predator_trait_min),
        float(AP.tick_av(getattr(AP, "social_memory_dygn", 0.0))),
        float(AP.ray_len_front), float(AP.sallskapsbehov_tau_dygn),
        float(AP.Tb_min), float(AP.Tb_set),
        float(getattr(ph, "cold_aversion", 0.0)),
    )


@dataclass
class Population:
    # Skyddsnät för vandringen längs dräneringsnätet. Nätet är acykliskt, så
    # gränsen kan bara nås om budgeten räcker längre än världen är stor.
    _DRIFT_MAX_CELLER = 4096

    WP: WorldParams
    AP: AgentParams
    PP: PopParams
    MC: MutationConfig = field(default_factory=MutationConfig)
    seed: int = 0

    store: OrganismStore = field(init=False)
    grid: Grid = field(init=False)
    
    # optional: pass from runner; if None, no logging
    hub: Optional[EventHub] = None

    # optional: only emit "step" events for this id (keeps logging cheap)
    track_step_id: Optional[int] = None

    world: World = field(init=False)
    agents: List[Agent] = field(init=False, default_factory=list)

    t: float = 0.0
    rng: np.random.Generator = field(init=False)

    _banks: dict[tuple, "ParamBank"] = field(init=False, default_factory=dict)

    _slot_to_agent: list[Agent | None] = field(init=False, default_factory=list)

    # agent sampling
    _next_sample_t: float = 0.0
    _recent_sample_ids: List[int] = field(default_factory=list)

    # Kumulativa totaler (aldrig nollställda) — samma semantik som konsolutskriften.
    # Analysverktyg kan diffa konsekutiva poster för att få per-period-värden.
    _births_total: int = 0
    _deaths_total: int = 0

    _last_flora_growth: float = 0.0
    # Skuggan av Monteiths inkomst (0265, docs/vaxternas-livscykel.md 10.2):
    # integraler sedan förra världsposten, nollställs när posten skrivs.
    _skugga_tid: float = 0.0
    _skugga_produktion: float = 0.0
    _skugga_par: float = 0.0
    _skugga_apar_modell: float = 0.0
    _skugga_apar_wright: float = 0.0
    _last_flora_established: int = 0
    _last_flora_dispersed_mass: float = 0.0
    # Flöden och dödsorsaker per tick. De finns för att kunna läsas i
    # world-loggen: utan dem syns förnafallet bara indirekt som att detritus
    # växer, och dödsorsakerna inte alls.
    _last_flora_shed: float = 0.0
    _last_flora_died_age: int = 0
    _last_flora_died_starve: int = 0
    _last_flora_seeds: int = 0
    # Var fröna landar och vilka som etablerar sig. Trängseln i
    # landningscellerna är den storhet etableringens halvmättnad växer med,
    # och utan kvantilerna går selektionen på frömassan inte att attribuera:
    # medeltätheten i världen säger ingenting om tätheten där fröregnet
    # faktiskt faller. `est_seed_mass` är summan av etablerarnas frömassa,
    # så att etableringsviktad frömassa kan ställas mot flödesviktad
    # (`dispersed_mass / seeds`) och beståndsmedlet (`mean_seed_mass`).
    _last_flora_seed_crowd_p10: float = 0.0
    _last_flora_seed_crowd_med: float = 0.0
    _last_flora_seed_crowd_p90: float = 0.0
    _last_flora_est_seed_mass: float = 0.0
    # Andel växande plantor där ljuset är den knappare resursen. Är den nära
    # noll eller ett är den ena resursen inert och kalibreringen fel.
    _last_flora_light_limited: float = 0.0
    _last_flora_water_limited: float = 0.0
    # Plantdygn med kolinkomst, och de av dem som vattnet satte, sedan förra
    # tillväxtpasset (0385, `_satt_begransning`).
    _flora_n_pos: int = 0
    _flora_n_vatten: int = 0
    # Samma andelar summerade över tillväxtpassen sedan världsloggens förra
    # post, vägda med de växande plantorna (0471): loggens medel över
    # intervallet i stället för det senaste passet (rapportens A12).
    _begr_acc_ljus: float = 0.0
    _begr_acc_vatten: float = 0.0
    _begr_acc_n: float = 0.0
    # Moderns ålder vid varje etablerad avkomma, summerad sedan världsloggens
    # förra post (0483): generationstiden som medel över intervallet.
    _gen_acc_alder: float = 0.0
    _gen_acc_n: int = 0
    # Hur många plantor som passerar varje reproduktionsgrind var för sig.
    # Summan av poolen kan inte skilja en tom median från en annan flaskhals.
    _last_gate_alive: int = 0
    _last_gate_nutrient: int = 0
    _last_gate_carbon: int = 0
    _last_gate_size: int = 0
    _last_gate_all: int = 0
    _flora_slots_cache: object = None
    _fauna_slots_cache: object = None
    # Vald väg för tillväxtpasset, avgjord vid första anropet, och de
    # cellindexerade skrivbuffertar kärnan strör ut i. Buffertarna återanvänds
    # mellan tick: fyra allokeringar med längd n_cells per tick är gratis vid
    # sextontusen celler men inte vid en miljon.
    _flora_growth_mode: object = None
    _flora_cell_buf: object = None
    # Bladens normerade transpiration (0511): markpassets löpande summa
    # Σ Tr/ET₀ vid florans förra läsning, och skillnaden sedan dess, som
    # inkomstpasset gör kol av (`_transpirationens_vecka`).
    _tr_norm_forra: object = None
    _tr_norm_vecka: object = None
    # Rötterna (0515): plantornas del av cellens transpiration per lager,
    # satt i förra inkomstpasset (slot, id, andel[planta, lager]), vattnets
    # kol per planta för passet, och ljusets andel `eff` ur vägen.
    _rot_andel: object = None
    _w_kol: object = None
    _eff_vecka: object = None
    
    _flora_summary_cache: dict[str, float] | None = field(init=False, default=None)

    world_log_with_percentiles: bool = True

    @property
    def tick(self) -> int:
        """
        Antal fullbordade tick. Läsning av `_tick`, som `step` äger och räknar
        upp sist i ticken (0302: bildrutan läste `tick` och fick alltid 0).
        """
        return self._tick

    def __post_init__(self) -> None:
        random.seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        # Vädret får ett eget frö ur populationens (0277).
        if getattr(self.WP, "vader_fro", None) is None:
            self.WP.vader_fro = int(self.seed)
        self.world = World(self.WP)
        # Geometrin är en enda: dela världens Grid i stället för att instansiera
        # en andra med samma parametrar. Grid bär förberäknade tabeller och ska
        # inte finnas i två exemplar.
        self.grid = self.world.grid
        self._banks = {}

        self.world.consume_food_hook = self.consume_food
        self.world.sample_flora_local_hook = self.sample_flora_local
        self.world.sample_flora_rays_hook = self.sample_flora_rays        
        self._sector_cache: dict = {}
        
        self.store = OrganismStore(
            capacity=int(self.PP.max_pop),
            n_cells=int(self.grid.n_cells),
            n_traits=int(self.PP.n_traits),
        )
        self._slot_to_agent = [None] * int(self.PP.max_pop)        
        # Fröbanken (P13 F2 och G1, frobank.py). Skrivs bara av florapasset.
        self.frobank = Frobank(
            int(self.grid.n_cells), int(self.PP.flora_frobank_platser),
            int(self.PP.n_traits), self.world.groning_psi,
            float(self.world.t), int(self.PP.max_pop),
            float(nutrient_content(SEED_STRUCTURE)),
        )
        # Faunans tillstånd i en tabell (P12 E5, 0434).
        self.ft = FaunaTabell(
            npar=_NPAR, nx=int(Agent.OBS_DIM) + max(0, int(self.PP.h_dim)))

        self._next_sample_t = 0.0
        self._recent_sample_ids = []
        self._births_total = 0
        self._deaths_total = 0
        # Faunans energiflöden sedan förra levererade poploggposten (0210).
        # Posten byggdes av `last_flux`, alltså av den senaste tickens flöden,
        # och såg ut som ett flöde över loggintervallet utan att vara det.
        # Här summeras varje tick, och reservens förändringar utanför
        # `Body.step` bokförs som egna poster, så att populationens energi
        # kan stängas: se `_emit_population`.
        # Diande ungars massa per mor, för bördan i `M_carry` (0218).
        self._diande_per_mor: dict[int, float] = {}
        self._efl: dict[str, float] = {}
        self._efl_ticks = 0
        # Parningsanspråkets faktorer, summerade per tick sedan förra posten.
        self._mate_acc: dict[str, float] = {}
        self._efl_E_prev = 0.0
        # Kumulativt antal dödsfall där ingen dödsorsak sattes. Ska förbli noll;
        # se check_death_cause_set i invariants.py.
        self._deaths_without_cause = 0
        # Djur som gått ut över den öppna regionens rand (P10 steg 6), och
        # omlandets randband (0371): bandets täthet, landskapets täthet,
        # förflyttningens glidande medel och regionens mallar för invandrare.
        self._n_utvandrare = 0
        self._n_invandrare = 0
        self._natt_aktiv = False      # har `_nattens_lage` satt någon vila (0391)
        self._utv_tick = 0
        self._rho_ute = None          # bandets täthet, djur per längdenhet²
        self._rho_land = None         # landskapets täthet, långsamt medel
        self._band_yta = 0.0          # A_ute, längdenheter²
        self._steg_d = 0.0            # glidande medel av förflyttningen per tick
        self._steg_d2 = 0.0           # och av dess kvadrat
        self._steg_vikt = 0.0         # biaskorrektionens vikt
        self._steg_forra = None       # (id, x, y) per slot förra ticken
        self._mallar: list = []       # regionens djur, ett per tick, för en tom region
        self._randceller = None
        self._rand_inat = None        # inåtnormalens vinkel per randcell

        self._flora_summary_cache = None

        # Driftens utfall, kumulativt över körningen. Hur en drift **slutade**
        # är det som skiljer uppehållstidsformen från den gamla farten: en
        # vandring som bryter i havsmynningen, på en strand eller i lugnvatten
        # är tre olika fysiska utfall, och alla tre var osynliga när steget var
        # ett rakt streck med ett tak.
        self._drift_slut = {"hav": 0, "strand": 0, "lugn": 0,
                            "budget": 0, "tak": 0, "max_celler": 0}

        # ensure MC uses PP.n_traits (single source of truth for this run)
        if int(self.MC.n_traits) != int(self.PP.n_traits):
            self.MC = replace(self.MC, n_traits=int(self.PP.n_traits))

        # IO dims: obs/act är rena bio-dimensioner; nätverket får h_dim extra i/o.
        _h_dim  = max(0, int(self.PP.h_dim))
        in_dim  = int(Agent.OBS_DIM) + _h_dim
        out_dim = int(Agent.OUT_DIM) + _h_dim

        self.agents = []
        self._tick = 0
        self._n_rop = 0        # rop och hörda rop (0376), för mätningen
        self._n_hort = 0
        self._fauna_spawn_centre = None
        # Hur många lottningar som hamnade i vatten och gjordes om. Måttet på
        # om hypotesen bar: nära noll betyder att placeringen aldrig var
        # problemet, en betydande andel att en del av dödligheten var lotteri.
        self._vatten_lott = 0
        self._flora_eq_prev = None
        self._founder_centroids = None
        # Faunan kan hållas tillbaka tills floran nått jämvikt.
        self._fauna_pending = int(self.PP.init_pop) if int(self.PP.fauna_at) != 0 else 0
        if self._fauna_pending == 0:
            self.seed_fauna(int(self.PP.init_pop))

        # Sådden skalas mot **markens bördighet**, inte mot konsumenterna.
        #
        # Kopplingen till `fauna_mass0` har brustit fem gånger: vid fördröjd
        # fauna, vid ändrad världsstorlek, vid ändrad init_pop, vid
        # `--init_pop 0` där en floraköring sådde en enda planta på 7,64 kg —
        # och senast när insättning vid tick 0 i stället för vid jämvikt gav en
        # fjärdedels värld, eftersom grundarna då hann bli till före sådden och
        # den andra grenen därmed togs.
        #
        # Det var vilseledande på ett värre sätt än de fyra tidigare: samtliga
        # körningar från p114 till p126 sätter in faunan vid jämvikt och hade
        # alltså **noll** agenter vid sådden. De använde redan bördighetsmålet.
        # Kvoten gällde i praktiken bara körningar med fauna från start, alltså
        # rökproven — två olika världar för samma scenario, beroende på en
        # flagga som inte handlar om floran.
        #
        # Rätt storhet fanns hela tiden. Sedan 0087 köps sådden ur den fria
        # näringspoolen, så taket är redan bördigheten — det här gör det till
        # *målet* i stället för till en spärr. En värld med `nutrient_init` =
        # 0,117 och 16 384 celler bär 1 917 kg näring, vilket vid typisk
        # stökiometri räcker till omkring 108 000 kg vävnad mot jämviktens
        # uppmätta 118 100.
        if bool(getattr(self.PP, "flora_start_jamvikt", False)):
            self._seed_flora_jamvikt()
        else:
            target = self.PP.flora_init_target_kg
            if target is None:
                free_n = float(np.sum(np.asarray(self.world.nutrient), dtype=np.float64))
                target = free_n / max(1e-9, nutrient_content(0.5))
            _ = self._seed_initial_flora(target_mass=float(target))
        self.store.rebuild_spatial_index()
        self._blomningens_grundare()

        self._book_initial_nutrient()

    def _book_initial_nutrient(self) -> None:
        """
        Bokför näringen i utgångstillståndet som tillförd.

        Sådd flora och warm-startad fauna får sin massa gratis vid t=0. Utan
        den här posten startar ledgern med ett konstant glapp som ser ut som
        en läcka men bara är initialvillkoret. Efter den här raden ska
        `nutrient_balance()['unaccounted']` vara noll vid tick 0.
        """
        world = self.world
        store = self.store

        total = float(np.sum(np.asarray(world.nutrient), dtype=np.float64))

        # Sådd förna bär näring och måste bokföras som tillförd, precis som den
        # fria poolen. Posten var noll så länge `detritus_init` var det, och
        # blev synlig först när världen började sås vid sin jämviktsfördelning:
        # 1 454 kg av 3 371 låg i marken och såg ut som en läcka på 43 procent.
        # Förnans och kadavrens kväve är egna fält sedan 0289.
        total += float(np.sum(np.asarray(world.detritus_n), dtype=np.float64))
        total += float(np.sum(np.asarray(world.carcass_n), dtype=np.float64))

        # Floran bär näring efter strukturandelen; faunans vävnad bär
        # proteinets kväve, `0,16·(1 − s)`, och dess reserv inget alls (0216).
        for slot in range(int(store.n)):
            if not bool(store.alive[slot]):
                continue
            m = float(store.mass[slot])
            st = float(store.structure[slot])
            if int(store.kind[slot]) == 1:
                total += m * nutrient_content(st) - float(store.flora_leaf_deficit[slot]) * (
                    NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT)
            else:
                total += m * N_PER_KG_PROTEIN * (1.0 - min(1.0, max(0.0, st)))

        for a in self.agents:
            if not a.body.alive:
                continue
            slot = int(getattr(a, "store_slot", -1))
            st = float(store.structure[slot]) if slot >= 0 else 0.25
            _p = 1.0 - min(1.0, max(0.0, st))
            total += float(a.body.N_pool) * N_PER_KG_PROTEIN
            total += float(a.body.gest_M) * N_PER_KG_PROTEIN * _p

        world._nutrient_added_total += total

    # -----------------------
    # logging helpers
    # -----------------------
    def _emit(self, name: EventName, t: float, payload: dict) -> None:
        if self.hub is None:
            return
        self.hub.emit(Event(name=name, t=float(t), payload=payload))

    def _emit_wanted(self, name: EventName, t: float) -> bool:
        """
        Skulle någon lyssnare ta emot det här eventet nu?

        Frågan finns för poster som är dyra att bygga. Den ska ställas före
        nyttolasten, inte efter — det var hela felet med världsposten.
        """
        hub = self.hub
        if hub is None:
            return False
        w = getattr(hub, "wants", None)
        return True if w is None else bool(w(name, float(t)))

    def _emit_birth(self, t: float, child: Agent, parent: Optional[Agent]) -> None:
        self._emit("birth", t, records.birth_record(t, child, parent))

    def _emit_death(
        self,
        t: float,
        agent: Agent,
        carcass_amount: float,  # kg
        carcass_rad: int,
        M_reserve: float = 0.0,
        M_fetus: float = 0.0,
    ) -> None:
        self._emit(
            "death",
            t,
            records.death_record(
                t=t,
                agent=agent,
                carcass_amount=float(carcass_amount),
                carcass_rad=int(carcass_rad),
                M_reserve=float(M_reserve),
                M_fetus=float(M_fetus),
            ),
        )

    def _efl_add(self, key: str, value: float) -> None:
        self._efl[key] = self._efl.get(key, 0.0) + float(value)

    def _emit_population(self, t: float, births: int, deaths: int) -> None:
        # Energiflödena ackumuleras tills posten faktiskt levereras; byggs den
        # inte nu fortsätter summeringen till nästa gång någon vill ha den.
        self._efl_ticks += 1

        # **Parningsanspråkets faktorer ackumuleras per tick (0233).**
        # Anspråket är närvarande i 0,7 procent av agenttickarna, så en
        # ögonblicksbild vid loggtillfället skulle ge ett par observationer per
        # post. Summorna byggs därför varje tick, som energiflödena, och töms
        # när posten levereras. Kostar ingenting utan hub.
        if self.hub is not None:
            _acc = self._mate_acc
            for a in self.agents:
                _mt = getattr(a, "last_mate_terms", None)
                if isinstance(_mt, dict):
                    for _k, _v in _mt.items():
                        _acc[_k] = _acc.get(_k, 0.0) + float(_v)
                    a.last_mate_terms = None

        if not self._emit_wanted("population", t):
            return
        # Räkna bara levande för statistik + pop (mer semantiskt korrekt)
        alive = [a for a in self.agents if a.body.alive]
        pop_n = int(len(alive))
    
        E = np.fromiter((float(a.body.E_total()) for a in alive), dtype=np.float64, count=pop_n)
        D = np.fromiter((float(a.body.D) for a in alive),       dtype=np.float64, count=pop_n)
        M = np.fromiter((float(a.body.M) for a in alive),       dtype=np.float64, count=pop_n)
        G = np.fromiter((float(getattr(a.body, "gest_M", 0.0)) for a in alive), dtype=np.float64, count=pop_n)
        R = np.fromiter(
            (
                float(a.body.E_total()) / max(float(a.body.E_cap()), 1e-12)
                for a in alive
            ),
            dtype=np.float64,
            count=pop_n,
        )
    
        sE = _stats_1d(E)
        sD = _stats_1d(D)
        sM = _stats_1d(M)
        sR = _stats_1d(R)

        M_sum = float(np.nansum(M)) if pop_n > 0 else 0.0
        gest_M_sum = float(np.nansum(G)) if pop_n > 0 else 0.0
        E_store_sum = float(np.nansum(E)) if pop_n > 0 else 0.0

        # **Mot individens egen sammansättning, inte mot en global konstant.**
        # Posten var `E_body_J_per_kg · M_sum` med 7,0e6, alltså kroppsenergin
        # vid en antagen strukturandel 0,25. 0175 ersatte det antagandet med
        # `(1 − s)·E_labile`, och vid den strukturandel populationen faktiskt
        # bär — uppmätt median 0,44 till 0,64 i p189m — överskattade den gamla
        # formen kroppsenergin drygt två gånger. Fostret är labilt tills
        # födseln och bär därför hela `E_labile`.
        e_lab = float(self.AP.E_labile_J_per_kg)
        if pop_n > 0:
            S = np.fromiter(
                (
                    float(self.store.structure[int(a.store_slot)])
                    if int(getattr(a, "store_slot", -1)) >= 0 else 0.25
                    for a in alive
                ),
                dtype=np.float64,
                count=pop_n,
            )
            E_body_equiv = float(np.nansum(M * (1.0 - S) * e_lab))
        else:
            E_body_equiv = 0.0
        E_gest_equiv = e_lab * gest_M_sum

        # Flöden summerade över alla tick sedan förra levererade posten, inte
        # den senaste tickens (0210). Posterna utanför `Body.step` och resten
        # beskrivs vid `_EFL_POSTS`.
        flow_sums = {k: self._efl.get(k, 0.0) for k in _EFL_FLOW_KEYS}
        for k in _EFL_LEDGER_KEYS:
            flow_sums[k] = self._efl.get(k, 0.0)
        posts = {k: self._efl.get(k, 0.0) for k in _EFL_POSTS}
        dE_store = E_store_sum - self._efl_E_prev
        flow_sums.update(posts)
        flow_sums["E_store_delta"] = dE_store
        flow_sums["E_unaccounted"] = dE_store - sum(posts.values())
        flow_sums["flow_ticks"] = float(self._efl_ticks)
        self._efl = {}
        self._efl_ticks = 0
        self._efl_E_prev = E_store_sum

        # Skadeinflödets termer, summerade över levande. Att veta vilken term
        # som faktiskt bygger skadan är förutsättningen för att kunna byta
        # `effort`-normeringen mot något mätt: den går i dag mot `v_max = 100`,
        # som är en klampningsgräns och ingen biologisk fart.
        dmg_keys = ["dD_eff", "dD_met", "dD_age", "dD_starve", "dD_cold",
                    "dA", "flode_oms", "u_oms",
                    "effort", "rest", "speed_n"]
        dmg_sums = {k: 0.0 for k in dmg_keys}
        for a in alive:
            dm = getattr(getattr(a, "body", None), "last_damage_terms", None)
            if isinstance(dm, dict):
                for k in dmg_keys:
                    try:
                        dmg_sums[k] += float(dm.get(k, 0.0))
                    except Exception:
                        pass
        if pop_n > 0:
            # De tre sista är tillstånd och inte flöden; de rapporteras som
            # medelvärde över beståndet.
            for k in ("effort", "rest", "speed_n", "flode_oms", "u_oms"):
                dmg_sums[k] /= float(pop_n)
        flow_sums.update(dmg_sums)

        # **Parningsanspråkets faktorer (0233).** Summor över beståndet sedan
        # förra posten; medelvärden fås genom att dela med `parning_n`
        # respektive `parning_ensam`. Anspråket har median 0,032 och vinner
        # 0,1 % av tickarna i varje version sedan p219 — uppdelningen ska visa
        # om det är närheten, kapaciteten eller tiden som stryper.
        for _k in ("n", "t_beredd", "massoverskott", "reservandel",
                   "drift", "narhet", "dist", "styrka", "ensam",
                   "d_inom3", "d_3_5", "d_5_8", "d_over8"):
            flow_sums["parning_" + _k] = float(self._mate_acc.get(_k, 0.0))
        self._mate_acc = {}

        # **Reparationens och slitagets diagnostik, per massakvintil (0225).**
        #
        # Steg 1 i `docs/arkiv/aldrandet.md`. Mätningen efter 0224 visade att `D` har
        # medianen 0,0000 genom 150 månader och att skadan dödar fyra djur av
        # 3 192 — men loggen kunde inte säga varför, och den bar inte `W` alls.
        #
        # Kvintilerna är nödvändiga för allometrin: åldrandets klocka ska gå
        # som `M^−0,25`, alltså snabbare hos små kroppar, och det syns bara om
        # `D` och `W` bryts ned på massa. Aggregatet över ett bestånd som
        # domineras av nyfödda döljer det.
        #
        # Rent additivt: inga tillstånd läses destruktivt och ingenting skrivs
        # tillbaka till kropparna.
        if pop_n > 0:
            _ord = np.argsort(M, kind="stable")
            _kvint = np.array_split(_ord, 5)
            _W = np.fromiter((float(getattr(a.body, "W", 0.0)) for a in alive),
                             dtype=np.float64, count=pop_n)
            _Dv = np.fromiter((float(getattr(a.body, "D", 0.0)) for a in alive),
                              dtype=np.float64, count=pop_n)
            _Av = np.fromiter((float(getattr(a.body, "A", 0.0)) for a in alive),
                              dtype=np.float64, count=pop_n)
            _alder = np.fromiter(
                (max(0.0, float(t) - float(getattr(a, "birth_t", 0.0))) for a in alive),
                dtype=np.float64, count=pop_n)
            for _i, _idx in enumerate(_kvint):
                if _idx.size == 0:
                    continue
                _pre = f"q{_i + 1}_"
                flow_sums[_pre + "n"] = float(_idx.size)
                flow_sums[_pre + "M"] = float(np.median(M[_idx]))
                flow_sums[_pre + "D"] = float(np.median(_Dv[_idx]))
                flow_sums[_pre + "W"] = float(np.median(_W[_idx]))
                flow_sums[_pre + "alder"] = float(np.median(_alder[_idx]))
                flow_sums[_pre + "A"] = float(np.median(_Av[_idx]))
                _dsum = {k: 0.0 for k in ("dD_eff", "dD_met", "dD_age",
                                          "dD_starve", "dD_cold", "dA")}
                for _j in _idx:
                    _dm = getattr(alive[int(_j)].body, "last_damage_terms", None)
                    if isinstance(_dm, dict):
                        for _k in _dsum:
                            _dsum[_k] += float(_dm.get(_k, 0.0))
                for _k, _v in _dsum.items():
                    flow_sums[_pre + _k] = float(_v)

            # Slitaget över hela beståndet — fältet saknades i loggen.
            flow_sums["median_A"] = float(np.median(_Av))
            flow_sums["p90_A"] = float(np.percentile(_Av, 90.0))
            flow_sums["median_W"] = float(np.median(_W))
            flow_sums["p10_W"] = float(np.percentile(_W, 10.0))
            flow_sums["p90_W"] = float(np.percentile(_W, 90.0))

            # Reparationen: varför lagas ingenting? Tre fall att skilja åt —
            # ingen efterfrågan, taket binder, eller energin räcker inte.
            _rep = {k: 0.0 for k in ("R_onskad", "R_max_dt", "R_gjord",
                                     "E_behov", "E_betald", "tak_band",
                                     "skada_band")}
            _n_rep = 0
            for a in alive:
                _rt = getattr(a.body, "last_repair_terms", None)
                if isinstance(_rt, dict):
                    _n_rep += 1
                    for _k in _rep:
                        _rep[_k] += float(_rt.get(_k, 0.0))
            if _n_rep > 0:
                for _k in ("tak_band", "skada_band"):
                    _rep[_k] /= float(_n_rep)
                for _k, _v in _rep.items():
                    flow_sums["rep_" + _k] = float(_v)

    
        # Backward compatible: mean_* som tidigare
        # Nya fält: median_* och pXX_* + mass/energy ledgers.
        payload = records.population_record(
            t=t,
            pop_n=pop_n,
            births=int(births),
            deaths=int(deaths),
        
            mean_E=sE["mean"],
            mean_D=sD["mean"],
            mean_M=sM["mean"],
            mean_R=sR["mean"],
        
            median_E=sE["median"],
            p10_E=sE["p10"],
            p25_E=sE["p25"],
            p75_E=sE["p75"],
            p90_E=sE["p90"],
        
            median_D=sD["median"],
            p10_D=sD["p10"],
            p25_D=sD["p25"],
            p75_D=sD["p75"],
            p90_D=sD["p90"],
        
            median_M=sM["median"],
            p10_M=sM["p10"],
            p25_M=sM["p25"],
            p75_M=sM["p75"],
            p90_M=sM["p90"],
        )
        if isinstance(payload, dict):
            payload.update({
                "M_sum": float(M_sum),
                "gest_M_sum": float(gest_M_sum),
                "E_store_sum": float(E_store_sum),
                "E_body_equiv": float(E_body_equiv),
                "E_gest_equiv": float(E_gest_equiv),
                **{k: float(v) for k, v in flow_sums.items()},
            })
    
        self._emit("population", t, payload)

    def _emit_sample(self, t: float, a: Agent) -> None:
        self._emit("sample", t, records.sample_record(t, a, pop_n=len(self.agents)))

    def _emit_world(self, t: float) -> None:
        # Fråga först. Posten kostar en full florasammanfattning med kvantiler
        # plus två svep över cell- och floravektorerna, och byggdes varje tick
        # oavsett om någon världslogg fanns kopplad — vid 256x256 en fjärdedel
        # av takten, kastad i `_emit`. Världsloggen skriver dessutom i sin egen
        # kadens, som standard var annan simulerad sekund, alltså vart
        # hundrade tick.
        #
        # Gatningen i 0113 lade percentilerna bakom `_flora_want_quantiles`;
        # den här raden slog på flaggan igen varje tick och tog tillbaka det
        # mesta av den vinsten.
        if not self._emit_wanted("world", t):
            return

        # Kvantilerna behövs bara här, och bara när posten faktiskt skrivs.
        # Cachen byggs om i samma anrop nedan om den är ogiltig.
        self._flora_want_quantiles = True
        self._flora_summary_cache = None
        payload = records.world_record(
            t,
            self.world,
            with_percentiles=self.world_log_with_percentiles,
        )
        if isinstance(payload, dict):
            litter_sum = float(np.nansum(self.world.detritus))
            carcass_sum = float(np.nansum(self.world.carcass))
            # `M_C` är summan av båda dödpoolerna och behålls som totalsiffra;
            # `M_detritus` och `M_carcass` är de två var för sig. Poolerna har
            # olika strukturandel, olika nedbrytningstakt och olika roll i
            # födovalet, så en gemensam kurva döljer det som är intressant.
            detritus_sum = litter_sum + carcass_sum
            # Ledgerns energiskalor: nominell labil energitäthet vid
            # respektive ontologis initierade medelstrukturandel. Diagnostik,
            # inte fysik — den verkliga omvandlingen sker per organism.
            e_lab = float(self.WP.E_labile_J_per_kg)
            e_plant = e_lab * (1.0 - 0.57)
            e_carc = e_lab * (1.0 - 0.25)
            wf = getattr(self.world, "last_flux", {})
    
            flora_info = self._flora_summary()
            flora_n = int(flora_info["flora_n"])
            flora_mass = float(flora_info["flora_mass_store"])
            flora_energy = float(flora_info["flora_energy_store"])
    
            payload.update({
                # Flora-store är source of truth
                "E_B": e_plant * flora_mass,
                "E_C": e_carc * detritus_sum,
                "BC_sum": flora_mass + detritus_sum,
                "M_B": flora_mass,
                "M_C": detritus_sum,
                "M_detritus": litter_sum,
                "M_carcass": carcass_sum,
    
                "flora_n": flora_n,
                "flora_mass_store": flora_mass,
                "flora_energy_store": flora_energy,
    
                "flora_mean_repro_alloc": float(flora_info["flora_mean_repro_alloc"]),
                "flora_mean_adult_mass": float(flora_info["flora_mean_adult_mass"]),
                "flora_mean_temp_opt": float(flora_info["flora_mean_temp_opt"]),
                "flora_mean_temp_width": float(flora_info["flora_mean_temp_width"]),
                "flora_mean_apparatus": float(flora_info["flora_mean_apparatus"]),
                "flora_mean_seed_mass": float(flora_info["flora_mean_seed_mass"]),
    
                "E_in_growth": float(wf.get("E_in_growth", 0.0)),
                "E_loss_wither": float(wf.get("E_loss_wither", 0.0)),
                "E_loss_decay": float(wf.get("E_loss_decay", 0.0)),
                "dM_growth": float(wf.get("dM_growth", 0.0)),
                "dM_wither": float(wf.get("dM_wither", 0.0)),
                "dM_decay": float(wf.get("dM_decay", 0.0)),
                "flora_dM_growth": float(getattr(self, "_last_flora_growth", 0.0)),
                # Skuggan (0265): integraler sedan förra posten.
                "skugga_tid_man": float(self._skugga_tid),
                "skugga_produktion_kg": float(self._skugga_produktion),
                "skugga_par_MJ_m2": float(self._skugga_par),
                "skugga_apar_modell_MJ": float(self._skugga_apar_modell),
                "skugga_apar_wright_MJ": float(self._skugga_apar_wright),
                "flora_established": int(getattr(self, "_last_flora_established", 0)),
                "flora_dispersed_mass": float(getattr(self, "_last_flora_dispersed_mass", 0.0)),
                "flora_shed": float(getattr(self, "_last_flora_shed", 0.0)),
                "flora_died_age": int(getattr(self, "_last_flora_died_age", 0)),
                "flora_died_starve": int(getattr(self, "_last_flora_died_starve", 0)),
                "flora_seeds": int(getattr(self, "_last_flora_seeds", 0)),
                "gate_alive": int(getattr(self, "_last_gate_alive", 0)),
                "gate_nutrient": int(getattr(self, "_last_gate_nutrient", 0)),
                "gate_carbon": int(getattr(self, "_last_gate_carbon", 0)),
                "gate_size": int(getattr(self, "_last_gate_size", 0)),
                "gate_all": int(getattr(self, "_last_gate_all", 0)),
                "flora_light_limited": float(getattr(self, "_last_flora_light_limited", 0.0)),
                "flora_water_limited": float(getattr(self, "_last_flora_water_limited", 0.0)),
                # Medlet över tillväxtpassen sedan förra posten (0471), vägt
                # med de växande plantorna; ögonblicksbilden ovan är bara
                # det senaste passet.
                "flora_light_limited_medel": (self._begr_acc_ljus / self._begr_acc_n
                                              if self._begr_acc_n > 0.0 else 0.0),
                "flora_water_limited_medel": (self._begr_acc_vatten / self._begr_acc_n
                                              if self._begr_acc_n > 0.0 else 0.0),
                "flora_tillvaxtpass_plantor": float(self._begr_acc_n),
                # Florans ålder (0483), månader. Generationstiden är moderns
                # medelålder vid de etableringar som skett sedan förra posten.
                # Grundarna börjar på noll, så den är för låg tills de
                # bytts ut.
                "flora_generationstid": (self._gen_acc_alder / self._gen_acc_n
                                         if self._gen_acc_n > 0 else 0.0),
                "flora_etableringar_intervall": int(self._gen_acc_n),
                **self._florans_alder(),
                "flora_mean_structure": float(flora_info["flora_mean_structure"]),
                "flora_cells_occupied": float(flora_info["flora_cells_occupied"]),
                "flora_per_cell": float(flora_info["flora_per_cell"]),
                "flora_reserve_total": float(flora_info["flora_reserve_total"]),
                "flora_pool_p25": float(flora_info["flora_pool_p25"]),
                "flora_pool_median": float(flora_info["flora_pool_median"]),
                "flora_pool_p75": float(flora_info["flora_pool_p75"]),
                "flora_carbon_median": float(flora_info["flora_carbon_median"]),
                "flora_mass_median": float(flora_info["flora_mass_median"]),
                "flora_mass_p90": float(flora_info["flora_mass_p90"]),
                "flora_pool_total": float(flora_info["flora_pool_total"]),
                "flora_carbon_pool_total": float(flora_info["flora_carbon_pool_total"]),
                "flora_pool_immature": float(flora_info["flora_pool_immature"]),
                "flora_reserve_immature": float(flora_info["flora_reserve_immature"]),
                "flora_carbon_immature": float(flora_info["flora_carbon_immature"]),
                "flora_est_seed_mass": float(getattr(self, "_last_flora_est_seed_mass", 0.0)),
                "flora_seed_crowd_p10": float(getattr(self, "_last_flora_seed_crowd_p10", 0.0)),
                "flora_seed_crowd_median": float(getattr(self, "_last_flora_seed_crowd_med", 0.0)),
                "flora_seed_crowd_p90": float(getattr(self, "_last_flora_seed_crowd_p90", 0.0)),
                "flora_mean_root_alloc": float(flora_info["flora_mean_root_alloc"]),
                "flora_mean_maturity": float(flora_info["flora_mean_maturity"]),
                "flora_mature_frac": float(flora_info["flora_mature_frac"]),
                "flora_mean_root_frac": float(flora_info["flora_mean_root_frac"]),
                "flora_mean_seed_mass": float(flora_info["flora_mean_seed_mass"]),
            })
            # Intervallets medel är skrivet; nästa post börjar om (0471).
            self._begr_acc_ljus = 0.0
            self._begr_acc_vatten = 0.0
            self._begr_acc_n = 0.0
            self._gen_acc_alder = 0.0
            self._gen_acc_n = 0

            # Näringskretsloppet. Näringen är modellens bevarade valuta och det
            # som begränsar floran, men den fanns inte i loggen alls — det gick
            # alltså inte att följa den utan att köra invariantsviten separat.
            # Sveparna är O(celler + flora) och sker i world-loggens kadens,
            # alltså tiotals tick isär.
            fl = self._flora_slots()
            det = np.asarray(self.world.detritus, dtype=np.float64)
            det_s = np.asarray(self.world.detritus_structure, dtype=np.float64)
            car = np.asarray(self.world.carcass, dtype=np.float64)
            car_s = np.asarray(self.world.carcass_structure, dtype=np.float64)
            payload.update({
                "nutrient_free": float(np.sum(self.world.nutrient, dtype=np.float64)),
                # Vävnaden, och sedan 0469 också reserven, reproduktionspoolen
                # och de stående döda, som i invariantsvitens balans
                # (`check_nutrient_balance`); före 0469 saknades omkring
                # hälften av florans näring (p201).
                "nutrient_in_flora": (float(np.sum(
                    self.store.mass[fl].astype(np.float64)
                    * nutrient_content_array(self.store.structure[fl])
                    - self.store.flora_leaf_deficit[fl].astype(np.float64)
                    * (NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT),
                    dtype=np.float64,
                )) + float(np.sum(self.store.flora_reserve[fl], dtype=np.float64))
                  + float(np.sum(self.store.flora_repro_pool[fl], dtype=np.float64))
                  + float(np.sum(self.store.flora_dod_n[fl], dtype=np.float64))
                  + self._bundna_naring(fl)
                ) if fl.size else 0.0,
                # `nutrient_in_detritus` är fortfarande båda poolerna, så att
                # summan fri + flora + fauna + detritus stänger som förut för
                # läsare som inte känner till delningen. `nutrient_in_litter`
                # och `nutrient_in_carcass` är de två var för sig.
                "nutrient_in_detritus": float(np.sum(
                    self.world.detritus_n, dtype=np.float64
                )) + float(np.sum(
                    self.world.carcass_n, dtype=np.float64
                )),
                "nutrient_in_litter": float(np.sum(
                    self.world.detritus_n, dtype=np.float64
                )),
                "nutrient_in_carcass": float(np.sum(
                    self.world.carcass_n, dtype=np.float64
                )),
                "carcass_cells": int(np.count_nonzero(car)),
                "detritus_cells": int(np.count_nonzero(det)),
                "nutrient_added": float(getattr(self.world, "_nutrient_added_total", 0.0)),
                "nutrient_lost": float(getattr(self.world, "_nutrient_lost_total", 0.0)),
                "nutrient_lost_dissolved": float(getattr(self.world, "_nutrient_lost_dissolved", 0.0)),
                "nutrient_lost_sediment": float(getattr(self.world, "_nutrient_lost_sediment", 0.0)),
                "nutrient_lost_mineral": float(getattr(self.world, "_nutrient_lost_mineral", 0.0)),
            })
        self._emit("world", t, payload)
        # Skuggans integraler gäller sedan förra posten (0265).
        self._skugga_tid = 0.0
        self._skugga_produktion = 0.0
        self._skugga_par = 0.0
        self._skugga_apar_modell = 0.0
        self._skugga_apar_wright = 0.0

        self._flora_want_quantiles = False

    def _emit_step_if_tracked(self, t: float, a: Agent, B0: float, C0: float) -> None:
        if self.track_step_id is None:
            return
        if int(getattr(a, "id", -1)) != int(self.track_step_id):
            return
        # NOTE: records.step_record must be updated accordingly (no F0)
        self._emit("step", t, records.step_record(t, a, B0, C0))

    # -----------------------
    # policy net batch
    # -----------------------
    @staticmethod
    def _act_hidden(x: np.ndarray, act: str) -> np.ndarray:
        if act == "softsign":
            return x / (1.0 + np.abs(x))
        return np.tanh(x)
        
    # -----------------------
    # look-up
    # -----------------------
    def _agent_for_slot(self, slot: int) -> Agent | None:
        s = int(slot)
        if s < 0 or s >= len(self._slot_to_agent):
            return None
    
        ag = self._slot_to_agent[s]
        if ag is None:
            return None
        if ag.store_slot != s:
            return None
        if not ag.body.alive:
            return None
    
        return ag

    def _ensure_store_capacity(self, extra_slots: int = 1) -> None:
        """
        Säkerställ att OrganismStore har minst `extra_slots` lediga slots.
    
        Detta växer bara den tekniska store-kapaciteten för flora + fauna.
        Det ändrar inte djurtaket PP.max_pop.
        """
        need = int(extra_slots)
        if need <= 0:
            return
    
        free_now = len(self.store.free_slots)
        if free_now >= need:
            return
    
        old_cap = int(self.store.capacity)
        min_chunk = int(self.PP.store_growth_min_chunk)
        growth_factor = max(1.1, float(self.PP.store_growth_factor))
    
        target = max(
            old_cap + min_chunk,
            int(math.ceil(old_cap * growth_factor)),
            old_cap + (need - free_now),
        )
    
        self.store.grow(target)
    
        if len(self._slot_to_agent) < target:
            self._slot_to_agent.extend([None] * (target - len(self._slot_to_agent)))
            
    def _slot_distance(self, slot_a: int, slot_b: int, *, squared: bool = False) -> float:
        """
        Store-first geometrihjälpare för fauna-interaktioner.
    
        Interaction-systemet ska läsa position från OrganismStore, inte från wrapperns
        x/y. Wrapperposition finns tills vidare kvar för agentintern logik.
        """
        sa = int(slot_a)
        sb = int(slot_b)
        store = self.store
    
        if sa < 0 or sb < 0:
            return float("inf")
        if sa >= int(store.n) or sb >= int(store.n):
            return float("inf")
        if not bool(store.alive[sa]) or not bool(store.alive[sb]):
            return float("inf")
    
        xa = float(store.pos_x[sa])
        ya = float(store.pos_y[sa])
        xb = float(store.pos_x[sb])
        yb = float(store.pos_y[sb])
    
        if squared:
            return float(self.grid.distance2_pos(xa, ya, xb, yb))
        return float(self.grid.distance_pos(xa, ya, xb, yb))

    def _write_spatial_to_store(self, slot: int, x: float, y: float) -> None:
        """
        Uppdatera den rumsliga fauna-klungan direkt i store.
    
        Detta gör store till source of truth för position/cell efter move_system.
        Wrappern hålls tills vidare kvar som kompatibilitetsyta.
        """
        s = int(slot)
        if s < 0 or s >= int(self.store.n):
            return
    
        self.store.pos_x[s] = np.float32(float(x))
        self.store.pos_y[s] = np.float32(float(y))
        # Bara ett verkligt cellbyte smutsar indexet. Ett djur som rör sig
        # inom sin cell ändrar ingenting i medlemskapet, och det är det
        # vanliga fallet: en tick räcker sällan över en cellbredd.
        c = np.int32(self.grid.cell_of(float(x), float(y)))
        if c != self.store.cell_idx[s]:
            self.store.cell_idx[s] = c
            self.store.mark_index_dirty()

    def _write_alive_to_store(self, slot: int, alive: bool) -> None:
        """
        Uppdatera levande-status direkt i store.
    
        Detta gör store.alive till omedelbar sanning under ticken, i stället för att
        vänta på senare writeback eller slot-release.
        """
        s = int(slot)
        if s < 0 or s >= int(self.store.n):
            return
        self.store.alive[s] = bool(alive)

    def _write_body_surface_to_store(self, slot: int, a: Agent) -> None:
        """
        Uppdatera kroppens yttre store-state direkt från wrappern.
    
        Detta omfattar nu den fysiologiska surface som andra pass kan läsa:
          - mass
          - total energy
          - energy capacity
          - damage
          - wear
        """
        s = int(slot)
        if s < 0 or s >= int(self.store.n):
            return
    
        # Store:ns massa speglar `body.M` exakt — invarianten
        # `body_store_mirror` prövar det. Vad spegeln ska bära när `M` blir
        # torrsubstans avgörs i 1b, tillsammans med invarianten.
        self.store.mass[s] = np.float32(float(a.body.M))
        self.store.energy[s] = np.float32(float(a.body.E_total()))
        self.store.energy_cap[s] = np.float32(float(a.body.E_cap()))
        self.store.damage[s] = np.float32(float(a.body.D))
        self.store.wear[s] = np.float32(float(a.body.W))

    def _write_gestation_to_store(self, slot: int, a: Agent) -> None:
        """
        Uppdatera store:ns gestationscache från Body.

        Ägarskapet är entydigt: Body är source of truth för gestating, gest_M,
        gest_E_J och gest_M_target fram till Steg 5, eftersom gest_M ackumuleras
        inne i Body.step():s energibudget och fostermassan belastar buren massa
        i samma beräkning. Store-fälten finns för att reproduktionsgrindarna ska
        kunna arbeta slotbaserat utan att gå via wrapperobjektet.

        Skrivriktningen är alltid Body -> store. Ingen kod får skriva åt andra
        hållet; divergens fångas av invariants.check_body_store_mirror().
        """
        s = int(slot)
        if s < 0 or s >= int(self.store.n):
            return

        body = a.body
        self.store.gestating[s] = bool(body.gestating)
        self.store.gest_M[s] = np.float32(body.gest_M)
        self.store.gest_E_J[s] = np.float32(body.gest_E_J)
        self.store.gest_M_target[s] = np.float32(body.gest_M_target)

    def _ready_to_reproduce_slot(self, slot: int) -> bool:
        """
        Store-first reproduktionsgate för fauna.
    
        Detta är nu den enda reproduktionsreadiness-källan i den heta loopen.
        """
        s = int(slot)
        store = self.store
    
        if s < 0 or s >= int(store.n):
            return False
        if not bool(store.alive[s]):
            return False
        if int(store.kind[s]) != 0:
            return False
    
        ag = self._agent_for_slot(s)
        if ag is None:
            return False
    
        if bool(store.gestating[s]):
            return False
        if float(store.repro_cd[s]) > 0.0:
            return False
    
        # **Mognaden är ett utfall, inte en ålder.**
        #
        # Villkoret var `age >= A_mature`. Det gjorde tidig mognad **gratis**:
        # den gav tidigare reproduktion utan att kräva att kroppen faktiskt
        # vuxit, och selektionen tog den affären varje gång. Uppmätt föll
        # `A_mature` mot golvet 5,0 i två frön av tre i p179 — och igen i p181,
        # efter att 0180 tagit bort *straffet* för ett obetalt tillväxtlöfte men
        # låtit *belöningen* stå kvar.
        #
        # Massan är kvar som grind, och den är sedan 0181 allometrisk:
        # `M_repro_frac · M_target`. Att mogna tidigt kräver därmed att ha vuxit
        # fort, och att växa fort kräver mat. En kropp som svultit som ung mognar
        # sent och får färre kullar — kostnaden är fysisk i stället för
        # deklarerad, och den betalas när den uppstår.
        #
        # `A_mature` styr efter detta bara tillväxtkurvans branthet via
        # `growth_k`. En brant kurva är fortfarande en fördel, men bara i den mån
        # kroppen kan finansiera den.
        M = float(store.mass[s])
        # `store.mass` är torrsubstans sedan 0216; kraven är våt massa.
        Mreq = max(float(ag.AP.M_min), float(ag.pheno.M_repro_min)) * LEAN_DM_FRAC
        if M < Mreq:
            return False
    
        E = float(store.energy[s])
        Ecap = max(float(store.energy_cap[s]), 1e-12)
        efrac = E / Ecap
        if efrac < float(ag.pheno.E_repro_min):
            return False

        # Säsongsgrind. Beredskapen var asynkron: varje individ blev redo på
        # sin egen tidtabell, och två djur måste vara det samtidigt. Uppmätt i
        # p97 var 14,8 procent klara vid en given tick, alltså 2,2 procents
        # sannolikhet att båda är det — innan de ens ska hitta varandra.
        #
        # Grinden är von Mises-liknande: exp(k·(cos Δ − 1)), som är ett vid
        # fasens topp och avtar med skärpan k. Vid k = 0 är den konstant ett,
        # så det asynkrona beteendet är bevarat som specialfall och inte
        # borttaget.
        #
        # Kuen är årscykeln som redan finns — `year_len` med sinusformad
        # temperatur — så ingen ny perception behövs.
        if not self._i_parningssasong(ag):
            return False

        return True

    def _i_parningssasong(self, ag) -> bool:
        """
        Säsongsgrinden, bruten ut så att **styrningen och biologin läser samma
        villkor**.

        Beredskapen var asynkron: varje individ blev redo på sin egen tidtabell,
        och två djur måste vara det samtidigt. Uppmätt i p97 var 14,8 procent
        klara vid en given tick, alltså 2,2 procents sannolikhet att båda är
        det — innan de ens ska hitta varandra.

        Grinden är von Mises-liknande: `exp(k·(cos Δ − 1))`, som är ett vid
        fasens topp och avtar med skärpan `k`. Vid `k = 0` är den konstant ett,
        så det asynkrona beteendet är bevarat som specialfall och inte
        borttaget.

        Fasen mäts mot årets **temperaturtopp**, inte mot en absolut punkt i
        cykeln. Signalen är gemensam för alla på samma latitud, så
        synkroniseringen uppstår ur världen i stället för ur delad genetik.
        `breed_phase` är individens förskjutning mot toppen.

        **Den låg tidigare bara i den hårda grinden.** Följden var att
        styrningen motiverade något biologin inte tillät: uppmätt gick
        `_mating_mode_slot` på 23,4 procent av agenttickarna mot den hårda
        grindens 7,7, och av de djur som styrde mot en partner föll **65,4
        procent på säsongen** — mot 8,9 på massan och 0,0 på energin.

        Två av tre djur som sökte partner kunde alltså inte para sig, och
        säsongen är det enda av villkoren som är helt känt i förväg och inte
        kan ändras under ticken. Ett djur ska inte vara motiverat till det som
        är omöjligt.
        """
        k = float(getattr(ag.pheno, "breed_sync", 0.0))
        if k <= 1e-6:
            return True
        yl = max(1e-9, float(getattr(self.WP, "year_len", 12.0)))
        ph0 = float(getattr(self.WP, "season_phase0", 0.0))
        frac = ((float(self.t) / yl) - ph0) % 1.0
        _bp = float(getattr(ag, "_breed_phase_real", ag.pheno.breed_phase))
        d = 2.0 * math.pi * (frac - 0.25 - _bp)
        return math.exp(k * (math.cos(d) - 1.0)) >= 0.5

    def _kullstorlek(self, ag) -> int:
        """
        Antal ungar i nästa kull, avrundat **stokastiskt** ur `pheno.litter`.

        Genomet bär ett kontinuerligt tal; kullen är ett heltal. Att avrunda
        till närmaste skulle göra axeln till en trappa där mutationer mellan
        heltalen inte syns för selektionen. Stokastisk avrundning bevarar
        väntevärdet — 2,3 ger tvåor sjuttio procent av gångerna och treor
        trettio — och gör axeln kontinuerlig i det som räknas.
        """
        v = max(1.0, float(getattr(ag.pheno, "litter", 1.0)))
        lo = int(v)
        return lo + (1 if float(self.rng.random()) < (v - lo) else 0)

    def _avsvalning(self, ag) -> float:
        """
        Avsvalningstiden i månader: dräktighet plus laktation.

        Dräktigheten är redan härledd — `child_M / Body.gest_rate()` — så tiden
        behöver ingen egen konstant. Laktationen läggs till som en multipel av
        dräktigheten; se `AgentParams.lactation_k`.

        Takten är massberoende sedan 0224, så avsvalningen måste läsa samma
        storhet som fosterbygget. Gjorde den inte det skulle en liten hona få
        en avsvalning räknad på en kropp hon inte har.

        Det gör avsvalningen till en **följd av ungens storlek**, som är
        ärftlig. En förälder som bygger en stor unge betalar inte bara i massa
        utan också i tid, och det är den avvägningen som gör `child_M` till en
        verklig axel i stället för en ren kostnad.

        Se `AgentParams.repro_cooldown_s` för de tre storheter det gamla talet
        bar och varför de skiljs åt.
        """
        cm = max(1e-6, float(getattr(ag.pheno, "child_M", 0.2)))
        rate = max(1e-9, float(ag.body.gest_rate()))
        drakt = cm / rate
        return float(drakt * (1.0 + max(0.0, float(ag.AP.lactation_k))))

    def _mating_mode_slot(self, slot: int) -> bool:
        """
        Mjuk store-baserad signal för mating-orienterat beteende.
    
        Detta används för sensing/steering, inte som slutlig biologisk gate.
        Den hårda gaten ligger i _ready_to_reproduce_slot().
        """
        s = int(slot)
        store = self.store
    
        if s < 0 or s >= int(store.n):
            return False
        if not bool(store.alive[s]):
            return False
        if int(store.kind[s]) != 0:
            return False
    
        ag = self._agent_for_slot(s)
        if ag is None:
            return False
    
        if bool(store.gestating[s]):
            return False
        if float(store.repro_cd[s]) > 0.0:
            return False

        # Mognaden är massa och inte ålder; se `_ready_to_reproduce_slot`. Den
        # mjuka grinden läser samma villkor som den hårda, av samma skäl som i
        # 0177: ett djur ska inte vara motiverat till det som är omöjligt.
        if float(store.mass[s]) < max(float(ag.AP.M_min),
                                      float(ag.pheno.M_repro_min)) * LEAN_DM_FRAC:
            return False

        # Samma säsongsvillkor som den hårda grinden; se `_i_parningssasong`.
        if not self._i_parningssasong(ag):
            return False

        return True
        
    # -----------------------
    # births
    # -----------------------
    def _spawn_child(
        self,
        parent: Agent,
        ctx: StepCtx,
        child_M_from_parent: float,
        child_E_fast_J: float,
        child_E_slow_J: float,
        other_parent: Optional[Agent] = None,
    ) -> Agent:
        dx = float(self.rng.normal(0.0, float(self.PP.spawn_jitter_r)))
        dy = float(self.rng.normal(0.0, float(self.PP.spawn_jitter_r)))

        if other_parent is not None:
            g_child = recombine(parent.genome, other_parent.genome, rng=self.rng, cfg=self.MC)
        else:
            g_child = child_genome_from_parent(parent.genome, rng=self.rng, cfg=self.MC)

        # Avkomman placeras nära föräldern, men inte i vatten. Står föräldern
        # vid en strand kan spridningen annars lägga barnet i sjön, och ett
        # nyfött djur har varken massa eller reserv att bära tjugofem gånger
        # värmeledning. Misslyckas alla försök läggs barnet på förälderns egen
        # position — den är per definition beboelig, eftersom föräldern lever.
        x_child, y_child = self.grid.wrap_pos(
            float(parent.x) + dx,
            float(parent.y) + dy,
        )
        for _ in range(_TORR_FORSOK):
            if not self._ar_vatten(x_child, y_child):
                break
            self._vatten_lott += 1
            dx = float(self.rng.normal(0.0, float(self.PP.spawn_jitter_r)))
            dy = float(self.rng.normal(0.0, float(self.PP.spawn_jitter_r)))
            x_child, y_child = self.grid.wrap_pos(
                float(parent.x) + dx, float(parent.y) + dy)
        else:
            x_child, y_child = float(parent.x), float(parent.y)
        child = Agent(
            AP=self.AP,
            genome=g_child,
            x=x_child,
            y=y_child,
            heading=float(self.rng.uniform(-math.pi, math.pi)),
        )
        child.bind_grid(self.grid)
        child.bind_world(self.world)
        child.bind_store(self.store)        
        child.bind_wrapper_lookup(self._agent_for_slot)

        child.birth_t = float(self.t)

        key = (tuple(g_child.layer_sizes), str(g_child.act))
        bank = self._banks.get(key)
        if bank is None:
            bank = ParamBank.create(key[0], key[1], capacity=int(self.PP.max_pop))
            self._banks[key] = bank

        slot = bank.alloc()
        bank.write_genome(slot, g_child)

        child._policy_key = key
        child._policy_slot = slot

        child.init_newborn_state(
            parent.pheno,
            child_M_from_parent=child_M_from_parent,
            child_E_fast_J=child_E_fast_J,
            child_E_slow_J=child_E_slow_J,
        )

        self._ensure_store_capacity(1)
        store_slot = self.store.alloc_slot()
        # **Könet dras genom mendelsk nedärvning (0239).** Den heterogametiska
        # föräldern lämnar vardera könsanlaget med sannolikheten ½, så varje
        # unge får sitt kön genom ett eget myntkast, oberoende av föräldrarnas
        # gener. Kvoten är 1:1 med binomialt brus och kan varken ärvas eller
        # driva.
        #
        # Två tidigare regler föll. Massregeln, att den tyngre bär, var en
        # runaway: att vara lättare än partnern slapp alltid dräktigheten, och
        # `M_target` kollapsade mot golvet (0187). Den ärftliga benägenheten
        # `bearer_p` som ersatte den stängde runawayen, men locuset drev fritt
        # genom flaskhalsarna och gav andelar bärare från 0 till 0,80 i samma
        # frö (`runs/konskvot`). Myntkastet behåller det som stängde runawayen —
        # man kan inte ärva sig fri från sin roll — utan något att driva.
        child._bearare = bool(float(self.rng.random()) < 0.5)
        child.store_slot = int(store_slot)
        self.store.write_agent(store_slot, child, self.grid)
        self._write_spatial_to_store(store_slot, child.x, child.y)
        self.store.age[store_slot] = np.float32(0.0)
        self._slot_to_agent[int(store_slot)] = child
        self.ft.ta(child)

        # **Ingen avsvalning på en nyfödd.** Mognaden avgörs av massan sedan
        # 0182 och av `A_mature` dessförinnan; en avsvalning på åtta månader
        # band mot båda. Se `AgentParams.repro_cooldown_s`.
        self.store.repro_cd[store_slot] = np.float32(0.0)
        self.store.gestating[store_slot] = False
        self.store.gest_M[store_slot] = np.float32(0.0)
        self.store.gest_E_J[store_slot] = np.float32(0.0)
        self.store.gest_M_target[store_slot] = np.float32(0.0)

        self._emit_birth(self.t, child, parent)
        return child

    def _try_mating(self, agent: Agent, ctx: StepCtx, candidates: list | None = None) -> None:
        """
        Sexuell reproduktion: verkställer parning med den agent som apply_outputs()
        lokalt detekterade och markerade via sensing-cachen.
        Ingen global sökning — agenten kan bara para sig med någon den uppfattat via sensing.
        """
        if not agent.body.alive:
            return
        
        a_slot = int(agent.store_slot)
        if a_slot < 0:
            return
        
        store = self.store
        
        if not self._ready_to_reproduce_slot(a_slot):
            return
    
        hit = getattr(agent, "_cached_agent_hit", None)
        if not isinstance(hit, tuple) or len(hit) < 5:
            return
    
        _, _, _, hit_slot, desired_id = hit[:5]
        if int(hit_slot) < 0 or int(desired_id) <= 0:
            return
    
        store = self.store
        s = int(hit_slot)
        if s >= int(store.n):
            return
        if not bool(store.alive[s]) or int(store.kind[s]) != 0:
            return
        if int(store.id[s]) != int(desired_id):
            return
    
        best = self._agent_for_slot(s)
        if best is None or best is agent:
            return
        
        b_slot = int(best.store_slot)
        if b_slot < 0:
            return
        if not self._ready_to_reproduce_slot(b_slot):
            return
        # Ingen parning under natten (0391): båda är lugna eller sover.
        if agent._vilar or best._vilar:
            return
    
        if self._slot_distance(a_slot, b_slot, squared=True) > float(self.PP.mating_radius) ** 2:
            return

        # **Två kön (0238).** Rollerna dras vid födseln och är komplementära,
        # men parningen läste dem aldrig. Uppmätt skedde 52–64 procent av
        # parningarna inom samma roll, och när två icke-bärare parade sig blev
        # initiativtagaren dräktig. Bärarrollen var därmed en styrsignal och
        # inget kön. Se `docs/arkiv/sensingen-mot-rorelsen.md`.
        if bool(getattr(agent, "_bearare", False)) == bool(getattr(best, "_bearare", False)):
            return
    
        if self.PP.compat_enabled:
            compat = genetic_compatibility(
                agent.genome, best.genome, sigma=float(self.PP.compat_sigma)
            )
            if self.rng.random() > compat:
                return
    
        # Den tyngre bär fostret. Regeln är rimlig i en modell utan kön — den
        # som bäst orkar bära gör det — men den blir **en väg ut ur
        # reproduktionens kostnad** nu när partnern inte längre låses: ett djur
        # som håller sig lätt hamnar alltid i partnerrollen, för sina gener
        # vidare för priset av fem procent av energitaket, och blir aldrig
        # dräktigt.
        #
        # Selektionen mot `M_target` är därmed något att mäta och inte att anta.
        # Ett villkor som beror på **kondition** i stället för på ärftlig massa
        # skulle stänga vägen, eftersom kondition fluktuerar och inte går att
        # ärva sig fri från. Se `TODO.md`.
        # Rollerna är dragna vid födseln och komplementära; spärren ovan
        # släpper bara igenom par där de skiljer sig. Se födseln i
        # `_spawn_child` för hur könet dras och varför massregeln — den tyngre
        # bär — var en runaway utan jämvikt.
        if bool(getattr(best, "_bearare", False)):
            bearer, partner = best, agent
        else:
            bearer, partner = agent, best
    
        bearer._mating_partner = partner
        bearer.start_gestation(self._kullstorlek(bearer))
        
        b_slot = int(bearer.store_slot)
        p_slot = int(partner.store_slot)
        
        if b_slot >= 0:
            self._write_gestation_to_store(b_slot, bearer)
        
        # **Partnern får ingen avsvalning.** Den bär inget foster och ammar
        # inte, så det finns ingen fysiologisk motsvarighet till en spärr på
        # månader — den som inte är dräktig kan para sig igen så snart den vill.
        # Dess kostnad är energin nedan, och den är redan tagen.
        #
        # Den låg tidigare på åtta månader, alltså samma tal som den dräktiga
        # förälderns. Följden var att **båda parterna låstes ute** vid varje
        # parning, och eftersom parningen kräver att två samtidigt är klara
        # kvadrerades effekten på hur ofta det kan ske.
        mating_cost = 0.05 * partner.body.E_cap()
        _E_pre = float(partner.body.E_total())
        partner.pay_repro_cost(mating_cost, dt=float(ctx.dt))
        self._efl_add("E_mating", float(partner.body.E_total()) - _E_pre)
        
        if p_slot >= 0:
            self._write_body_surface_to_store(p_slot, partner)
        
    def _try_birth(self, parent: Agent, ctx: StepCtx) -> list:
        """
        Föder kullen. Returnerar noll eller flera ungar.

        Var `Optional[Agent]` — en unge per parning, alltså ett hårdkodat
        livshistorieval och det som satte det demografiska taket. Se
        `phenotype._T_LITTER`.
        """
        if not parent.body.alive:
            return []

        p_slot = int(parent.store_slot)
        if p_slot < 0:
            return []
        
        store = self.store
        b = parent.body
        
        # Ägarskap: Body äger gestationstillståndet fram till Steg 5, eftersom
        # gest_M ackumuleras inne i Body.step():s energibudget. Store-fälten är
        # en envägscache som uppdateras efter body-passet och efter parning.
        # Grinden nedan läser cachen; själva värdena tas ur Body, som är källan.
        if not bool(store.gestating[p_slot]):
            return []
        if not (float(store.gest_M[p_slot]) >= float(store.gest_M_target[p_slot]) > 0.0):
            return []
        
        # Den burna massan delas lika mellan kullens ungar. `child_M` är
        # totalen; `litter` är delningen.
        n_kull = max(1, int(getattr(b, "gest_n", 1)))
        child_M = float(b.gest_M) / n_kull

        # **Golvet skapade massa ur ingenting.** `init_newborn_state` klämde upp
        # massan till `M_birth_min` utan att någon betalade mellanskillnaden —
        # exakt det fel som kommentaren till `M_birth_min` säger att `M_min`
        # gjorde, bara flyttat en rad ner. Med `litter` delas investeringen, och
        # klämman slog i 12 till 41 procent av födslarna i p189m.
        #
        # Det syntes bara i näringsbalansen, och där dolde det sig i
        # storleksordningen. På `f6-256` med 76 378 födslar blev det 5,52 kg
        # obokförd näring och en monoton drift till 1,09e-04 relativt — hundra
        # gånger toleransen, och sex invariantbrott per körning. Läckan skalar
        # med födslarna, vilket är varför den var osynlig i de korta magra
        # körningarna och dominerande i de långa täta.
        #
        # Golvet är rimligt som livskraftsgräns, men det måste ha en betalare.
        # Bäraren fyller på med **protein ur sin kvävepool** (0216) — samma
        # material som fostret byggdes av — och betalar syntesarbetet ur
        # reserven. Räcker poolen inte föds ungen på den massa som faktiskt
        # byggdes, och fysiologin får avgöra om den är livskraftig.
        #
        # Massorna är torrsubstans; `M_birth_min` är våt levande massa.
        # 0210 mäter förälderns reserv; påfyllningen nedan läser poolen.
        _E_parent_pre = float(b.E_total())
        brist = float(self.AP.M_birth_min) * LEAN_DM_FRAC - child_M
        if brist > 0.0:
            s_mor = float(store.structure[p_slot])
            p_per_kg = max(0.0, 1.0 - min(1.0, max(0.0, s_mor)))
            want = brist * n_kull
            if p_per_kg > 0.0:
                want = min(want, float(b.N_pool) / p_per_kg)
            _ana = max(1e-9, float(getattr(self.AP, "anabolism_eff", 0.7)))
            build_E_kg = float(self.AP.E_labile_J_per_kg) * (1.0 / _ana - 1.0)
            if build_E_kg > 0.0 and want > 0.0:
                paid = float(b.take_energy(want * build_E_kg, dt=float(ctx.dt)))
                want = min(want, paid / build_E_kg)
            if want > 0.0:
                b.N_pool = max(0.0, float(b.N_pool) - want * p_per_kg)
                child_M += want / n_kull

        b.abort_gestation()
        
        store.gestating[p_slot] = False
        store.gest_M[p_slot] = np.float32(0.0)
        store.gest_E_J[p_slot] = np.float32(0.0)
        store.gest_M_target[p_slot] = np.float32(0.0)

        # --- 1.4: Energi till barnet (dras från föräldern) ---
        # child_E_fast/slow är fraktioner av barnets energikapacitet — en livshistoriestrategi.
        # Barnets Ecap beräknas från dess massa och den delade AP-konstanten.
        # `E_cap_per_M` är J per kg **våt** mager massa (0216).
        child_Ecap = float(self.AP.E_cap_per_M) * max(
            child_M / LEAN_DM_FRAC, float(self.AP.M_birth_min))
        child_E_fast_J = float(parent.pheno.child_E_fast) * child_Ecap
        child_E_slow_J = float(parent.pheno.child_E_slow) * child_Ecap
        # Startenergin begärs för hela kullen; skalningen nedan fördelar det
        # föräldern faktiskt hade råd med jämnt över ungarna.
        child_E_fast_J *= n_kull
        child_E_slow_J *= n_kull

        # Föräldern betalar barnenergin ur sina egna buffrar.
        # pay_repro_cost() anropar body.take_energy() — aldrig mer än vad som finns.
        total_child_E = child_E_fast_J + child_E_slow_J
        # Överföring, inte förbränning: massan lämnar föräldern och hamnar i
        # barnet. Att bokföra den som bränd vore att utsöndra den två gånger.
        paid_to_child = float(parent.pay_repro_cost(total_child_E, transfer=True,
                                                    dt=float(ctx.dt)))
        
        if total_child_E > 1e-12:
            scale = paid_to_child / total_child_E
        else:
            scale = 0.0
        child_E_fast_J *= scale / n_kull
        child_E_slow_J *= scale / n_kull
        
        repro_cost_J = float(parent.pheno.repro_cost) * float(parent.body.E_cap())
        parent.pay_repro_cost(repro_cost_J, dt=float(ctx.dt))
        self._efl_add("E_birth_parent", float(b.E_total()) - _E_parent_pre)
        
        self._write_body_surface_to_store(p_slot, parent)

        other_parent = getattr(parent, "_mating_partner", None)
        # Rensa referensen så den inte hänger kvar
        parent._mating_partner = None

        ungar: list = []
        for _ in range(n_kull):
            try:
                child = self._spawn_child(
                    parent,
                    ctx,
                    child_M_from_parent=child_M,
                    child_E_fast_J=child_E_fast_J,
                    child_E_slow_J=child_E_slow_J,
                    other_parent=other_parent,
                )
            except RuntimeError:
                # Store full. Florasspridningen fångar detta sedan länge;
                # födseln gjorde det inte, och en full store kraschade körningen
                # i stället för att begränsa kullen.
                break
            ungar.append(child)
            self._efl_add("E_newborn", float(child.body.E_total()))
            # Laktationen: ungen dias tills den är avvand, och avvänjningen
            # härleds ur moderns mognadsålder (0218).
            child.mother_id = int(getattr(parent, "id", -1))
            child.wean_t = float(ctx.t) + WEAN_FRAC_OF_A_MATURE * float(
                getattr(parent.pheno, "A_mature", 1.0))

            # Fostret bars med moderns askandel. Vid födseln får barnet sin
            # egen, och kvävet per kilo ändras därmed (0216). Mellanskillnaden
            # utsöndras till, eller tas ur, moderns cell.
            s_child = float(getattr(child.pheno, "structure", 0.25))
            s_mor = float(store.structure[p_slot])
            d_nut = float(child_M) * N_PER_KG_PROTEIN * (
                (1.0 - min(1.0, max(0.0, s_mor)))
                - (1.0 - min(1.0, max(0.0, s_child))))
            _cell_b = int(self.grid.cell_of(float(parent.x), float(parent.y)))
            if d_nut > 0.0:
                self.world.add_nutrient(_cell_b, d_nut)
            elif d_nut < 0.0:
                # Ungen är mindre askrik än modern och bär därför mer kväve per
                # kilo än materialet gjorde. Skillnaden tas ur cellen; räcker
                # den inte krymps ungen, precis som floran krymper en planta
                # vars cell inte kan betala.
                behov = -d_nut
                fick = float(self.world.take_nutrient(_cell_b, behov))
                brist_n = behov - fick
                if brist_n > 1e-15:
                    nc = max(1e-12, N_PER_KG_PROTEIN
                             * (1.0 - min(1.0, max(0.0, s_child))))
                    krymp = min(float(child.body.M), brist_n / nc)
                    child.body.M = float(child.body.M) - krymp
                    # Spegeln: store:n fick massan när ungen skapades, och
                    # `_flush_body_outputs` skriver bara utflödena (0251).
                    self._write_body_surface_to_store(int(child.store_slot), child)
            self._flush_body_outputs(child)

        self._flush_body_outputs(parent)

        store.repro_cd[p_slot] = np.float32(self._avsvalning(parent))
        return ungar


    def _slot_energy_per_kg(self, slot: int) -> float:
        """
        Användbar energi per kilo för en organism, given dess strukturandel.

        Samma tal styr organismens egen reserv och vad en betare får ut per
        kilo — den som är seg att äta har också mindre att tära på själv.
        """
        struct = float(self.store.structure[int(slot)])
        return float(self.WP.E_labile_J_per_kg) * (1.0 - struct)

    def _blomningens_start(self, slots, cells, dsd, troskel, fonster, vikt, torrgrans) -> None:
        """
        Blomningens fält för nya plantor (P13 B1, docs/vaxternas-livscykel.md
        4.2): de ärftliga talen, vegetativ fas, inga bundna frön, och klockan
        startad vid groningen, alltså vid världens summor i cellen nu
        (Wilczek m.fl. 2009: klockan räknas från sådden). Vattengrindens
        vikt och torrgräns sedan 0559; plantan börjar inte torr.
        """
        st = self.store
        st.flora_blom_dsd[slots] = np.asarray(dsd, dtype=np.float32)
        st.flora_blom_troskel[slots] = np.asarray(troskel, dtype=np.float32)
        st.flora_blom_fonster[slots] = np.asarray(fonster, dtype=np.float32)
        st.flora_blom_vikt[slots] = np.asarray(vikt, dtype=np.float32)
        st.flora_blom_torrgrans[slots] = np.asarray(torrgrans, dtype=np.float32)
        st.flora_torr[slots] = False
        st.flora_slapp[slots] = 0
        st.flora_fas[slots] = 0
        st.flora_fas_ref[slots] = 0.0
        st.flora_bundna[slots] = 0
        c = np.asarray(cells, dtype=np.int64)
        st.flora_klocka_a[slots] = self.world.blom_a[c]
        st.flora_klocka_b[slots] = self.world.blom_b[c]

    def _blomningens_grundare(self) -> None:
        """
        Grundarna står i olika faser av sin klocka. En grundare är en
        etablerad planta vars groning ligger okänt långt bak; utan detta
        blommade alla samtidigt första året. Klockan ställs så att en
        likformig andel u av tröskeln redan är avverkad: båda referenserna
        flyttas bakåt med u · tröskel, och framsteget
        `D_SD · ΔA + (1 − D_SD) · ΔB` blir då u · tröskel.
        """
        fl = self._flora_slots(rebuild=True)
        if fl.size == 0:
            return
        st = self.store
        u = self.rng.random(fl.size)
        off = u * st.flora_blom_troskel[fl].astype(np.float64)
        st.flora_klocka_a[fl] -= off
        st.flora_klocka_b[fl] -= off

    def _init_flora_slots(
        self,
        cells: np.ndarray,
        mass: np.ndarray,
        traits: np.ndarray,
        ph: dict[str, np.ndarray],
        slots: np.ndarray | None = None,
        plats: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """
        `_init_flora_slot` för många plantor på en gång (0300). Returnerar slotarna.

        Slotarna tas ur fria listan i samma ordning, och lagret växer med samma
        steg, som när plantorna allokerades en och en; id:na delas ut i
        plantornas ordning. Varje fält skrivs med samma omvandlingar som den
        skalära vägen, så att store:n blir bit för bit densamma. `ph` är
        `phenotype.flora_fenotyp_batch` för `traits`.

        Spridningen (0487) allokerar sina slotar själv, en och en mellan
        mutationerna, och ger dem som `slots`; `plats` är då fröets
        landningspunkt (x, y) per planta i stället för platsen ur id.
        """
        st = self.store
        N = int(cells.shape[0])
        if slots is None:
            slots = np.empty(N, dtype=np.int64)
            k = 0
            while k < N:
                if not st.free_slots:
                    self._ensure_store_capacity(1)
                take = min(N - k, len(st.free_slots))
                for j in range(take):
                    slots[k + j] = st.alloc_slot()
                k += take
        else:
            slots = np.asarray(slots, dtype=np.int64)
        ids = np.fromiter((next_organism_id() for _ in range(N)), dtype=np.int64, count=N)

        st.id[slots] = ids
        st.alive[slots] = True
        st.kind[slots] = 1
        st.cell_idx[slots] = cells
        st.mark_flora_index_dirty()
        # Plantor utan förälder står likformigt i cellen, ur id (0417).
        _c = np.asarray(cells, dtype=np.int64)
        if plats is None:
            _cx, _cy, _CS = self._cellmitter()
            _x, _y = plantplatser_kernel(ids, _c, _cx, _cy, _CS)
        else:
            _x = np.asarray(plats[0], dtype=np.float64)
            _y = np.asarray(plats[1], dtype=np.float64)
        st.pos_x[slots], st.pos_y[slots] = self._flora_plats32(_c, _x, _y)

        m = np.asarray(mass, dtype=np.float64)
        st.mass[slots] = m.astype(np.float32)
        st.energy[slots] = (m * ph["energy_density"]).astype(np.float32)
        st.age[slots] = np.float32(0.0)
        st.genome_idx[slots] = -1
        st.traits[slots, :] = np.asarray(traits, dtype=np.float32)

        rho = ph["root_alloc"].astype(np.float32)
        st.flora_repro_alloc[slots] = ph["repro_alloc"].astype(np.float32)
        st.flora_root_alloc[slots] = rho
        st.flora_maturity[slots] = ph["maturity"].astype(np.float32)
        st.flora_root_mass[slots] = (m * rho.astype(np.float64)).astype(np.float32)
        st.flora_leaf_deficit[slots] = 0.0
        st.flora_adult_mass[slots] = ph["adult_mass"].astype(np.float32)
        st.flora_reserve[slots] = 0.0
        st.flora_repro_pool[slots] = 0.0
        st.flora_carbon_pool[slots] = 0.0
        st.flora_kol[slots] = 0.0
        st.flora_temp_opt[slots] = ph["temp_opt"].astype(np.float32)
        st.flora_temp_width[slots] = ph["temp_width"].astype(np.float32)
        appar = ph["apparatus"].astype(np.float32)
        st.flora_apparatus[slots] = appar
        st.flora_seed_mass[slots] = ph["seed_mass"].astype(np.float32)
        self._blomningens_start(slots, _c, ph["blom_dsd"], ph["blom_troskel"],
                                ph["blom_fonster"], ph["blom_vikt"], ph["blom_torrgrans"])
        st.growth_capacity[slots] = np.float32(0.0)
        st.dispersal_capacity[slots] = appar
        st.mobility[slots] = np.float32(0.0)
        st.attack_capacity[slots] = np.float32(0.0)
        st.repair_capacity[slots] = np.float32(0.0)
        st.repro_capacity[slots] = ph["repro_capacity"].astype(np.float32)
        st.structure[slots] = ph["structure"].astype(np.float32)
        st.flora_lifespan[slots] = flora_growth.lifespan_of_stored_array(st.structure[slots])
        st.buoyancy[slots] = ph["buoyancy"].astype(np.float32)
        return slots

    def _cellmitter(self):
        """Cellernas mittpunkter i float64 och kolumnavståndet, för
        `grid_karnor.plantans_plats`. Cachade; rutnätet ändras inte."""
        c = getattr(self, "_cellmitter_c", None)
        if c is None:
            g = self.grid
            c = (np.ascontiguousarray(g.cell_center_x, dtype=np.float64),
                 np.ascontiguousarray(g.cell_center_y, dtype=np.float64),
                 float(g.COL_SPACING))
            self._cellmitter_c = c
        return c

    def _flora_plats32(self, cells, x, y):
        """
        Plantornas platser som `store.pos_x`/`pos_y` lagrar dem, i float32,
        i sina celler (0417). Avrundningen till float32 kan flytta en punkt
        som ligger på en cellgräns över den; en sådan dras mot cellens mitt
        tills `Grid.cell_of` ger den egna cellen igen (invarianten
        `check_cell_idx`). Det rör punkter inom ~1e-5 längdenheter från
        gränsen.
        """
        cells = np.asarray(cells, dtype=np.int64)
        cx, cy, _ = self._cellmitter()
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x32 = x.astype(np.float32)
        y32 = y.astype(np.float32)
        f = 1.0
        for _ in range(8):
            fel = np.flatnonzero(self.grid.cell_of_many(x32, y32) != cells)
            if fel.size == 0:
                break
            f *= 0.999
            c = cells[fel]
            x32[fel] = (cx[c] + f * (x[fel] - cx[c])).astype(np.float32)
            y32[fel] = (cy[c] + f * (y[fel] - cy[c])).astype(np.float32)
        return x32, y32

    def _init_flora_slot(
        self,
        slot: int,
        cell: int,
        mass: float,
        traits: np.ndarray,
        plats: tuple[float, float] | None = None,
    ) -> None:
        """`plats` är fröets landningspunkt (0417); utan den står plantan
        likformigt i cellen ur id (`grid_karnor.plantans_plats`)."""
        # Strukturandelen följer av skottets höjd (0344), och energin sitter i
        # den labila delen, som i `flora_fenotyp_batch`.
        struct = flora_struktur(traits)
        e_per_kg = float(self.WP.E_labile_J_per_kg) * (1.0 - struct)

        r_alloc = np.float32(flora_repro_alloc(traits))
        rho = np.float32(flora_root_alloc(traits))
        mat = np.float32(flora_maturity_frac(traits))
        a_mass = np.float32(flora_adult_mass(traits, mass_scale=float(self.WP.B_K)))
        t_opt = np.float32(flora_temp_opt(traits))
        t_width = np.float32(flora_temp_width(traits))
        appar = np.float32(flora_apparatus(traits))
        s_mass = np.float32(flora_seed_mass(traits))

        self.store.id[slot] = int(next_organism_id())
    
        self.store.alive[slot] = True
        self.store.kind[slot] = 1
        self.store.cell_idx[slot] = int(cell)
        self.store.mark_flora_index_dirty()
        if plats is None:
            _cx, _cy, _CS = self._cellmitter()
            plats = plantans_plats(int(self.store.id[slot]), _cx[int(cell)],
                                   _cy[int(cell)], _CS)
        _x, _y = self._flora_plats32(np.array([int(cell)]), np.array([plats[0]]),
                                     np.array([plats[1]]))
        self.store.pos_x[slot] = _x[0]
        self.store.pos_y[slot] = _y[0]
    
        m = float(mass)
        self.store.mass[slot] = np.float32(m)
        self.store.energy[slot] = np.float32(m * e_per_kg)
        self.store.age[slot] = np.float32(0.0)
        self.store.genome_idx[slot] = -1
        self.store.traits[slot, :] = np.asarray(traits, dtype=np.float32)
    
        self.store.flora_repro_alloc[slot] = r_alloc
        self.store.flora_root_alloc[slot] = rho
        self.store.flora_maturity[slot] = mat
        self.store.flora_root_mass[slot] = np.float32(float(mass) * float(rho))
        self.store.flora_leaf_deficit[slot] = 0.0
        self.store.flora_adult_mass[slot] = a_mass
        self.store.flora_reserve[slot] = 0.0
        self.store.flora_repro_pool[slot] = 0.0
        self.store.flora_carbon_pool[slot] = 0.0
        self.store.flora_kol[slot] = 0.0
        self.store.flora_temp_opt[slot] = t_opt
        self.store.flora_temp_width[slot] = t_width
        self.store.flora_apparatus[slot] = appar
        self.store.flora_seed_mass[slot] = s_mass
        self._blomningens_start(np.array([slot], dtype=np.int64),
                                np.array([int(cell)], dtype=np.int64),
                                *_ph.flora_blom_cols(np.asarray(traits)[None, :]),
                                *_ph.flora_vattengrind_cols(np.asarray(traits)[None, :]))
        
        # Härled enkla store-kapaciteter från traits istället för hårdkodade 1.0/0.0
        # growth_capacity har ingen läsare och sedan tillväxten blev
        # inkomstbegränsad inte heller något locus. Den hör till Steg 6b, där
        # kapacitetsfälten får läsare och kostnader.
        self.store.growth_capacity[slot] = np.float32(0.0)
        self.store.dispersal_capacity[slot] = appar

        self.store.mobility[slot] = np.float32(0.0)
        self.store.attack_capacity[slot] = np.float32(0.0)
        self.store.repair_capacity[slot] = np.float32(0.0)
        self.store.repro_capacity[slot] = np.float32(flora_repro_capacity(traits))
        self.store.structure[slot] = np.float32(struct)
        self.store.flora_lifespan[slot] = flora_growth.lifespan_of_stored(
            self.store.structure[slot]
        )
    
        # Härledd ur strukturandelen, som för faunan. Floran rör sig inte, så
        # fältet har ingen läsare för den — men det ska inte ljuga: en vedartad
        # stam flyter inte bättre än ett djurskelett gör.
        self.store.buoyancy[slot] = np.float32(buoyancy_from_structure(struct))
        
    def _fauna_release_now(self) -> bool:
        """
        Är världen redo att ta emot faunan?

        `fauna_at >= 0` är ett tickvärde. `fauna_at < 0` betyder **jämvikt**:
        sätt in djuren när floramassan slutat förändras.

        Skälet att detektera i stället för att gissa: faunan mätt mot en
        halvfärdig flora mäter fel sak. Sådden ger omkring hälften av
        jämviktens stående gröda, produktionen skalar med den, och ett bestånd
        som ligger under bärkraften i den färdiga världen ligger över den i den
        halvfärdiga. Det gjorde både p87 och p97 ogiltiga.

        Ett fast tal räcker inte heller, eftersom jämvikten infaller olika sent
        vid olika bördighet: sådden ligger närmare målet ju rikare marken är,
        men gallringen tar också längre tid när plantorna är fler. Det tal som
        låg i `scenario.py` var mätt vid faktor 1 och 4 och var en gissning
        utanför det intervallet.

        Kriteriet är relativ förändring per fönster. Vid `flora_eq_tol = 0,01`
        och `flora_eq_window = 1000` krävs att floramassan rör sig mindre än en
        procent per tusen tick — uppmätt låg den på 2,5 procent per 5 000 tick
        vid tick 30 000, alltså långt under, medan den under uppbyggnaden
        ändras tiotals procent per fönster.
        """
        want = int(self.PP.fauna_at)
        if want >= 0:
            return self._tick >= want

        win = max(1, int(self.PP.flora_eq_window))
        if self._tick < win or (self._tick % win) != 0:
            return False

        n_ = int(self.store.n)
        fl = (self.store.alive[:n_]) & (self.store.kind[:n_] == 1)
        m = float(np.sum(self.store.mass[:n_][fl], dtype=np.float64))
        cnt = float(np.count_nonzero(fl))

        prev = self._flora_eq_prev
        self._flora_eq_prev = (m, cnt)
        if prev is None or m <= 0.0 or cnt <= 0.0:
            return False
        pm, pc = prev

        # **Båda** måste stå still. Massan ensam räcker inte: under
        # gallringsfasen dör många små plantor bort medan de överlevande växer
        # lika mycket som de döda tappar, så massan passerar en platå mitt i
        # förloppet. I p107 utlöste detektorn vid tick 4 000 på 0,45 procents
        # massändring — medan antalet samtidigt föll nitton procent, och den
        # verkliga jämvikten låg trettio procent högre i massa.
        #
        # Antalet är monotont under gallringen och avslöjar den direkt.
        rel_m = abs(m - pm) / max(m, 1e-9)
        rel_c = abs(cnt - pc) / max(cnt, 1e-9)
        rel = max(rel_m, rel_c)
        hard = int(self.PP.flora_eq_max_ticks)
        if rel <= float(self.PP.flora_eq_tol) or (hard > 0 and self._tick >= hard):
            print(f"[flora] jämvikt vid tick {self._tick}: {m:.0f} kg i "
                  f"{int(cnt)} plantor, ändring {100*rel_m:.2f} % massa / "
                  f"{100*rel_c:.2f} % antal per {win} tick",
                  flush=True)
            return True
        return False

    def _fauna_spawn_pos(self) -> tuple[float, float]:
        """
        Var ett insatt djur hamnar.

        Jämn utspridning garanterar Allee-fällan från tick noll. Synellipsen
        täcker 38 celler av 16 384 — 0,23 procent — så tjugo djur utspridda
        över hela världen ser varandra fyra procent av tickarna. Uppmätt i
        rökprovet: 99,3 procent av agenttickarna utan en enda artfrände i
        sikte, och reproduktionen upphör under omkring tio individer.

        Ett grundarbestånd anländer tillsammans. Med `fauna_spawn_radius` satt
        sätts djuren i en fläck, och den lokala tätheten blir världens täthet
        gånger kvoten mellan världsarea och fläckarea. Tjugo djur i tusen
        celler ger ungefär femtio procents mötesfrekvens i stället för fyra.

        Fläcken köper ett etableringsfönster, inte en lösning: tusen celler
        producerar omkring 3 400 kg per år och bär ett par individer, så
        beståndet måste sprida ut sig och möter då samma geometri igen. Vad
        den gör är att skilja de två felen åt — dör beståndet trots parningar
        under fönstret är det spridningen och inte fodret.

        Radie <= 0 ger jämn utspridning över hela världen.

        **Ingen placeras i vatten.** Ett djur som *väljer* att gå i sjön är ett
        styrningsproblem; ett som vaknar där har aldrig fått välja. `f6-256`
        har tjugo procents hav plus sjöar och floder, och fläckcentrum lottades
        utan att någon såg efter vad som fanns där — hamnade en fläck över
        vatten dog en tredjedel av beståndet innan det tagit ett steg.
        Nedsänkning ger tjugofem gånger värmeledning, så marginalen är kort.

        De två felen måste hållas isär, annars går det inte att avgöra om en
        styrningsändring hjälpte eller om beståndet bara råkade lottas torrt.
        """
        r = float(self.PP.fauna_spawn_radius)
        if r <= 0.0:
            return self._torr_position()

        # Flera grundargrupper. En enda fläck ger en enda linje: mätt i p91
        # tog två grundarlinjer av tjugo 73 procent av avkommorna, och den
        # effektiva populationsstorleken låg på fem. Skilda fläckar ger
        # genetisk struktur från start.
        nfl = max(1, int(getattr(self.PP, "fauna_spawn_patches", 1)))
        if self._fauna_spawn_centre is None:
            self._fauna_spawn_centre = [self.grid.random_position(self.rng)
                                        for _ in range(nfl)]
        cent = self._fauna_spawn_centre
        cx, cy = cent[int(self.rng.integers(0, len(cent)))]

        # Likformigt i skivan, inte i polära koordinater — sqrt-transformen
        # hindrar klumpning mot centrum.
        for _ in range(_TORR_FORSOK):
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            rad = r * math.sqrt(float(self.rng.uniform(0.0, 1.0)))
            x, y = self.grid.wrap_pos(cx + rad * math.cos(ang),
                                      cy + rad * math.sin(ang))
            if not self._ar_vatten(x, y):
                return x, y
            self._vatten_lott += 1
        # Fläcken ligger till övervägande del i vatten. Hellre torr mark
        # någon annanstans än ett djur som föds i sjön.
        return self._torr_position()

    def _ar_vatten(self, x: float, y: float) -> bool:
        """
        Står positionen under vatten? Falskt i en värld utan hydrologi.
        Utanför den öppna regionen är svaret sant: ingen plats där är
        beboelig, och den som letar en plats för ett nytt djur försöker igen.
        """
        c = int(self.grid.cell_of(float(x), float(y)))
        if c < 0:
            return True
        w = self.world
        if getattr(w, "drainage", None) is None:
            return False
        return bool(float(w.water[c]) > float(w.WP.submerged_threshold))

    def _torr_position(self) -> tuple[float, float]:
        """Lotta tills marken är torr. Ger upp efter `_TORR_FORSOK` försök."""
        for _ in range(_TORR_FORSOK):
            x, y = self.grid.random_position(self.rng)
            if not self._ar_vatten(x, y):
                return x, y
            self._vatten_lott += 1
        return x, y

    def seed_fauna(self, n: int) -> int:
        """
        Skapa `n` djur och sätt in dem i världen. Returnerar antalet skapade.

        Bruten ut ur `__init__` för att insättningen ska kunna fördröjas.
        Faunan mätt mot en halvfärdig flora mäter fel sak: sådden gav 56
        procent av jämviktens stående gröda, produktionen skalar med den, och
        tjugo djur låg därför över bärkraften just då fastän de legat under
        den i den färdiga världen.
        """
        _h_dim = max(0, int(self.PP.h_dim))
        in_dim = int(Agent.OBS_DIM) + _h_dim
        out_dim = int(Agent.OUT_DIM) + _h_dim
        made = 0
        for _ in range(int(n)):
            # Initiera traits först, härleda fenotyp för att få rätt arkitektur,
            # skapa sedan nätverket med korrekt form.
            import numpy as _np
            # Initiera traits med uniform fördelning i FENOTYPRYMDEN (u-domänen).
            # Standardmetoden uniform(-1,1) + sigmoid komprimerar till u∈(0.27,0.73)
            # och gör extremfenotyper (litet nätverk, hög reparation, etc.) praktiskt
            # omöjliga vid start. Med logit-transformationen är alla fenotypvärden
            # lika sannolika, vilket ger en verkligt diversifierad startpopulation.
            #
            # u ~ uniform(eps, 1-eps)  →  trait = logit(u) = log(u/(1-u))
            # sigmoid(trait) = u  →  lerp(min, max, u) är uniformt fördelat i [min,max]
            _eps = 0.02   # marginaler för att undvika logit(0) och logit(1)
            _u   = self.rng.uniform(_eps, 1.0 - _eps, int(self.PP.n_traits)).astype(_np.float64)
            raw_traits = _np.log(_u / (1.0 - _u)).astype(_np.float32)  # logit

            # Grupper med egen tyngdpunkt i traitrymden.
            #
            # Varje grundares genom slumpades oberoende, så tre fläckar
            # innehöll tre stickprov ur samma fördelning: geografiskt åtskilda
            # men genetiskt identiska. Med en egen tyngdpunkt per grupp och
            # liten spridning inom den får man verkliga raser redan vid
            # introduktionen.
            #
            # Kvoten mellan `grupp_avstand` och `grupp_spridning` avgör om det
            # blir raser eller arter, och det är just den kvoten som är
            # intressant att variera: den säger när grupperna slutar utbyta
            # gener. Kombinerat med den sociala fassynkroniseringen blir
            # isoleringen dubbel — grupperna skiljs både genetiskt och
            # reproduktivt, eftersom varje flock drar mot sin egen säsong.
            # Det är ungefär så artbildning faktiskt börjar.
            _gsep = float(getattr(self.PP, "founder_group_sep", 0.0))
            _gspr = float(getattr(self.PP, "founder_group_spread", 1.0))
            _ngrp = max(1, int(getattr(self.PP, "fauna_spawn_patches", 1)))
            if _gsep > 0.0 and _ngrp > 1:
                if self._founder_centroids is None:
                    self._founder_centroids = [
                        self.rng.normal(0.0, _gsep, int(self.PP.n_traits)).astype(_np.float32)
                        for _ in range(_ngrp)
                    ]
                _g = int(len(self.agents)) % _ngrp
                raw_traits = (self._founder_centroids[_g]
                              + raw_traits * _gspr).astype(_np.float32)

            # Grundarnas sociability kan sättas explicit. Reflexen använder
            # `soc_bias = 2·soc − 1`, så nollpunkten ligger vid 0,5: halva en
            # uniformt slumpad startpopulation styr *bort* från artfränder.
            # Vid detektion i storleksordningen tre procent av agenttickarna
            # uttrycks driften för sällan för att selektionen ska hinna verka
            # innan beståndets öde avgjorts, så locus driver neutralt.
            #
            # Samma logit-invers som ovan. Locus muteras normalt vidare, så
            # avkomman kan avvika — det är startfördelningen som styrs.
            # Grundarnas sociability kan styras. Reflexen använder
            # `soc_bias = 2·soc − 1`, så nollpunkten ligger vid 0,5: halva en
            # uniformt slumpad startpopulation styr *bort* från artfränder.
            #
            # Värdet sätter **medelvärdet**, inte alla individers värde. Att ge
            # varje grundare samma tal var fel: i p91 mättes standardavvikelsen
            # bland 264 avkommor till 0,0017 efter hundra år, och de tre
            # nivåerna i experimentet var därmed tre konstanter snarare än tre
            # startfördelningar. Selektionen hade ingenting att arbeta på.
            #
            # `sociability_init_sd` är spridningen i **logit-rymden**, samma
            # skala som mutationssteget. En grundarpopulation har en stående
            # genetisk variation som speglar artens historia, och den ska vara
            # väsentligt större än vad mutation hinner skapa: uppmätt effektiv
            # mutations-sd är σ√p per generation, och startspridningen bör ligga
            # en till två tiopotenser över.
            _soc0 = self.PP.sociability_init
            if _soc0 is not None:
                _us = min(max(float(_soc0), 1e-4), 1.0 - 1e-4)
                _sd = max(0.0, float(self.PP.sociability_init_sd))
                _l = math.log(_us / (1.0 - _us))
                if _sd > 0.0:
                    _l += float(self.rng.normal(0.0, _sd))
                raw_traits[_T_SOC] = _np.float32(_l)

            # Grundarnas kost (0370). Som växtätare dras `diet` likformigt i
            # fenotyprummet under gränsen där växtföda tas upp bättre än
            # kadaver; samma logit-invers som ovan. Övriga drag är orörda.
            if str(self.PP.founder_kost) == "vaxtatare":
                _ug = u_diet_for(diet_vaxtatargrans())
                _ud = float(self.rng.uniform(_eps, max(_eps, _ug - _eps)))
                raw_traits[_T_DIET] = _np.float32(math.log(_ud / (1.0 - _ud)))

            pheno_tmp  = derive_pheno(raw_traits)
            h1 = int(pheno_tmp.hidden_1)
            h2 = int(pheno_tmp.hidden_2)

            g = MLPGenome(
                layer_sizes=[in_dim, h1, h2, out_dim],
                act="tanh",
                h_dim=_h_dim,
            )
            g.traits = raw_traits
            g.init_random(self.rng, init_traits_if_missing=False)

            x, y = self._fauna_spawn_pos()

            a = Agent(
                AP=self.AP,
                genome=g,
                x=x,
                y=y,
                heading=float(self.rng.uniform(-math.pi, math.pi)),
            )
            a.bind_grid(self.grid)
            a.bind_world(self.world)
            a.bind_store(self.store)
            a.bind_wrapper_lookup(self._agent_for_slot)

            # --- Warm start: åldersstrukturerad population ---
            # Ålder uniform från nyfödd till 3× mognadsåldern —
            # ger realistisk blandning av unga, vuxna och gamla.
            A_mature  = float(a.pheno.A_mature)
            age_s     = float(self.rng.uniform(0.0, 3.0 * A_mature))
            a.birth_t = float(self.t - age_s)

            # Massa korrelerad med ålder och M_target
            child_M_mid = 0.12
            # Vuxenmassa hämtas från agentens genetiska program
            adult_M = float(getattr(a.pheno, "M_target", float(self.AP.M0)))
            adult_M *= float(self.rng.uniform(0.7, 1.0))  # lite variation
            if age_s < A_mature:
                frac = age_s / max(A_mature, 1e-9)
                M0   = child_M_mid + frac * (adult_M - child_M_mid)
            elif age_s < 2.0 * A_mature:
                M0 = adult_M
            else:
                shrink = (age_s - 2.0 * A_mature) / max(A_mature, 1e-9)
                M0     = adult_M * max(0.5, 1.0 - 0.2 * shrink)
            # Massorna här är våt levande massa; tillståndet är torrsubstans.
            a.body.M = max(float(self.AP.M_min),
                           M0 * float(self.rng.uniform(0.9, 1.1))) * LEAN_DM_FRAC
            # Startdjuren har ätit: kvävepoolen är full.
            a.body.N_pool = a.body.N_pool_cap()

            # Slitage W: ackumulerat vid denna ålder
            a.body.W = (float(self.AP.wear_a0) * age_s
                        * float(self.rng.uniform(0.8, 1.2)))

            # Skada D: låg för unga, stigande för gamla
            import math as _math
            R_frac = _math.exp(-float(self.AP.repair_W_decay) * a.body.W)
            D_bg   = max(0.0, 1.0 - R_frac) * float(self.rng.uniform(0.0, 0.5))
            a.body.D = min(float(self.AP.D_max) * 0.8, D_bg)

            # Reserven: en andel 0,4–0,95 av grundarens eget tak (konvention:
            # varierat), fördelad på glykogen och fett efter dess egen
            # `fast_frac`, räknat i energi. Det är regeln `Body.step` lägger
            # intaget i reserven med, så grundaren bär den reserv dess kropp
            # hade byggt (0369). Tidigare fick varje grundare `AP.E0` = 1,4 MJ
            # oavsett storlek, 85 % glykogen, klämt mot förvalstaket
            # `E_cap_per_M` eftersom fenotypens tak sätts först i `step`:
            # grundarna höll 5–20 % av sitt eget tak och tömde det på två dygn
            # (mätt 4 december, docs/scenariers-anatomi.md 2).
            _f_res = float(self.rng.uniform(0.4, 0.95))
            a.body._reserve_cap = float(a.pheno.reserve_cap)
            _E_res = _f_res * float(a.body.E_cap())
            _fs = float(a.pheno.fast_frac)
            a.body.M_fast = _fs * _E_res / E_GLYCOGEN_J_PER_KG
            a.body.M_slow = (1.0 - _fs) * _E_res / E_LIPID_J_PER_KG
            a.body.clamp_energy_to_cap()

            # Ingen avsvalning (0372). Avsvalningen är dräktighet plus
            # laktation och följer en kull; en grundare har ingen unge med
            # sig, och den som inte bär får aldrig avsvalning av en parning.
            # Förut drogs den likformigt över en hel avsvalning, båda
            # rollerna, för att beredskapen inte skulle vara synkron vid tick
            # 0; säsongsgrinden (`_i_parningssasong`) samordnar den i stället.
            # Draget ur slumpströmmen står kvar, så att resten av insättningen
            # drar samma tal som förut.
            self.rng.uniform(0.0, self._avsvalning(a))
            init_repro_cd = 0.0

            # allocate slot in bank and write genome params once
            key = (tuple(g.layer_sizes), str(g.act))
            bank = self._banks.get(key)
            if bank is None:
                bank = ParamBank.create(key[0], key[1], capacity=int(self.PP.max_pop))
                self._banks[key] = bank

            slot = bank.alloc()
            bank.write_genome(slot, g)

            a._policy_key = key
            a._policy_slot = slot

            self._ensure_store_capacity(1)
            store_slot = self.store.alloc_slot()
            a.store_slot = int(store_slot)
            self.store.write_agent(store_slot, a, self.grid)
            self._write_spatial_to_store(store_slot, a.x, a.y)
            self.store.age[store_slot] = np.float32(age_s)
            # Grundarnas kön dras som ungarnas: ett myntkast (0239).
            a._bearare = bool(float(self.rng.random()) < 0.5)
            self._slot_to_agent[int(store_slot)] = a
            self.ft.ta(a)

            self.store.repro_cd[store_slot] = np.float32(init_repro_cd)
            self._write_gestation_to_store(store_slot, a)

            self._emit_birth(self.t, a, parent=None)
            self.agents.append(a)
            self._efl_add("E_founders", float(a.body.E_total()))
            made += 1

        if made > 0 and int(getattr(self, "_tick", 0)) > 0:
            # Djur som sätts in efter tick noll får sin massa gratis, precis
            # som utgångstillståndet gör. Utan den här posten ser insättningen
            # ut som en läcka i näringsbalansen — invariantsviten fångade det
            # på 2,2e-4 relativt första gången.
            add = 0.0
            for a in self.agents[-made:]:
                if not a.body.alive:
                    continue
                slot = int(getattr(a, "store_slot", -1))
                st = float(self.store.structure[slot]) if slot >= 0 else 0.25
                _p = 1.0 - min(1.0, max(0.0, st))
                add += float(a.body.M) * N_PER_KG_PROTEIN * _p
                add += float(a.body.N_pool) * N_PER_KG_PROTEIN
                add += float(a.body.gest_M) * N_PER_KG_PROTEIN * _p
            self.world._nutrient_added_total += add

        return made

    def _seed_initial_flora(
        self,
        n_flora: int | None = None,
        target_mass: float | None = None,
        init_mass_frac_lo: float = 0.4,
        init_mass_frac_hi: float = 1.0,
    ) -> int:
        """
        Skapa initial diskret flora direkt i OrganismStore.

        Med `target_mass` sås individer tills den totala floramassan nås, i
        stället för till ett fast antal. Det gör utgångsläget till en
        ekologisk storhet — primärproduktion relativt konsumenter — och håller
        det invariant när `B_K` eller `init_pop` ändras. Antalet faller ut ur
        massaskalan i stället för att sättas separat.
        """
        n_cells = int(self.grid.n_cells)
        BK = float(self.WP.B_K)
        if BK <= 0.0:
            return 0

        spread_mean = 0.0
        if target_mass is not None:
            want = max(0.0, float(target_mass))
            # Sprid över **alla** celler och låt massan per individ falla ut,
            # i stället för tvärtom. Med fast massandel 0,4–1,0 av B_K blev
            # plantorna 7,7 kg och rymdes i 4 172 celler av 16 384: tre
            # fjärdedelar av världen fångade inget ljus alls, medan varje sådd
            # planta hade bladarea 3,0 i en cell som mättas vid 1,0 och därmed
            # kastade bort två tredjedelar av sitt eget.
            #
            # Men steget stannade vid en planta per cell, och det är en planta
            # för lite. Antalet sattes då av världens storlek och massan per
            # individ föll ut som kvot — vid 130 170 kg blev plantorna 7,94 kg
            # mot jämviktens 1,32, alltså sextusen jättar där det borde stå
            # nittiotusen småplantor. Betningshorisonten verkar per planta, så
            # en betare mötte en helt annan värld än den som faktiskt uppstår.
            #
            # Hur många plantor en cell rymmer ska avgöras av konkurrensen
            # mellan rotsystemen, inte av sådden. Den mekanismen finns redan:
            # anspråket är rotarea mot cellarea 1, överskott spiller till de
            # sex grannarna, och summan skalas ner där marken är slut. Sådden
            # sätter därför bara en rimlig plantstorlek och låter antalet följa.
            per_plant = max(1e-9, float(self.PP.flora_init_plant_mass))
            n_flora = max(1, int(round(want / per_plant)))

            # Allokera inte plantor marken inte kan betala för. Sådden köps ur
            # den fria näringspoolen, så taket är känt i förväg: fri näring
            # dividerat med vad en planta av den här storleken binder. Utan
            # kapet allokerades 333 333 slots för en sådd som marken sänkte
            # till 82 885 plantor, och store:n växte till en halv miljon.
            free = float(np.sum(np.asarray(self.world.nutrient), dtype=np.float64))
            cost_each = per_plant * nutrient_content(0.5)
            if cost_each > 0.0:
                n_flora = min(n_flora, max(1, int(free / cost_each)))
            spread_mean = want / n_flora
        elif n_flora is None:
            n_flora = max(16, int(self.PP.max_pop) // 2)

        n_flora = max(0, int(n_flora))
        if n_flora <= 0:
            return 0

        # Med återläggning. Utan den kunde en cell få högst en planta, vilket
        # var hela begränsningen. Cellerna blir olika täta av slumpen, vilket
        # är rimligare än exakt en var — och rotkonkurrensen sorterar det inom
        # några hundra tick, precis som den gör med spridningen i drift.
        cells = self.rng.choice(n_cells, size=n_flora, replace=True)

        created = 0
        placed = 0.0
        for cell in cells:
            self._ensure_store_capacity(1)
            slot = self.store.alloc_slot()

            traits = init_organism_traits(
                self.rng,
                int(self.PP.n_traits),
                mode="flora",
            )

            if spread_mean > 0.0:
                # Spridning kring medelvärdet behålls, så att sådden inte är
                # en klon av identiska individer.
                mass = spread_mean * float(self.rng.uniform(0.7, 1.3))
            else:
                mass = BK * float(self.rng.uniform(init_mass_frac_lo, init_mass_frac_hi))
            self._init_flora_slot(int(slot), int(cell), float(mass), traits)
            self._rotdjup_vid_sadd(np.array([int(slot)], dtype=np.int64))

            # Sådden betalas ur marken. Tidigare myntade den näring: hela
            # stocken kom in i världen som vävnad i den sådda floran, vilket
            # gjorde sådden till ett bördighetsreglage. Nu bär
            # `nutrient_init` bördigheten och sådden är en starttäthet.
            need = float(self.store.mass[slot]) * nutrient_content(
                float(self.store.structure[slot])
            )
            paid = self.world.take_nutrient(int(cell), need)
            if paid < need:
                # Cellen kunde inte betala. Krymp plantan så att bunden näring
                # svarar mot vad som faktiskt fanns.
                nc = max(1e-12, nutrient_content(float(self.store.structure[slot])))
                self.store.mass[slot] = np.float32(paid / nc)
                self.store.energy[slot] = np.float32(max(
                    0.0,
                    float(self.store.mass[slot]) * self._slot_energy_per_kg(int(slot)),
                ))

            created += 1
            placed += float(self.store.mass[slot])

        if target_mass is not None and placed < float(target_mass) * 0.999:
            # Marken kunde inte betala. Sedan sådden köps ur den fria
            # näringspoolen är det budgeten och inte cellrymden som sätter
            # taket, och taket är då världens verkliga bördighet. Tyst
            # avvikelse här vore ett dolt designfel; hellre en synlig
            # anmärkning.
            print(f"[flora] sådd nådde {placed:.3f} kg av begärda "
                  f"{float(target_mass):.3f} kg i {created} plantor — "
                  f"marken hade inte näring för mer")

        return created
        
            
    def _seed_flora_jamvikt(self) -> int:
        """
        Starten ur modellen för jämvikten (0272, docs/vaxternas-livscykel.md 10.4).

        Drivarna räknas ur världen (`jamvikt.drivare`), och väntevärdena per
        cell ur de anpassade parametrarna (`jamvikt.skatta`). Varje landcell
        som inte är sjö får sedan:

          plantor   Poisson kring väntevärdet; massorna dragna ur den
                    uppmätta fördelningen (kvantiler av massa / medel), med
                    medel = massa / plantor, klämda till [golvet, vuxenmassan]
          förna     väntevärdet, med den anpassade strukturandelen
          fri näring väntevärdet

        Massan i en enskild cell går inte att förutsäga (0,02 mellan frön),
        så starten drar slumpvis kring väntevärdet i stället för att sätta det.
        Plantornas egenskaper dras som vid vanlig sådd; modellen skattar inte
        egenskaperna. Näringen betalas inte ur marken: startläget bokförs som
        tillfört av `_book_initial_nutrient`, som vid all start.
        """
        from jamvikt import drivare, las_parametrar, skatta

        w = self.world
        est = skatta(drivare(w), las_parametrar())
        land = est["land"]
        w.nutrient[land] = est["fri_naring"][land]
        w.detritus[land] = est["forna"][land]
        w.detritus_structure[land] = est["forna_struktur"]
        # Förnans kväve följer massan och strukturandelen (0289).
        w.detritus_n[land] = w.detritus[land] * nutrient_content_array(w.detritus_structure[land])

        celler = np.flatnonzero(land & (est["massa"] > 0.0))
        lam = est["plantor"][celler]
        antal = self.rng.poisson(np.maximum(lam, 1e-9))
        kv = est["plantmassa_kvantiler"]
        kv_p = np.linspace(0.0, 1.0, kv.size)
        golv = float(self.PP.flora_min_mass_frac) * float(self.WP.B_K)
        # Plantorna sås i block av celler, som arrayer (0300). Slumptalen dras
        # i exakt samma ordning som när plantorna såddes en och en: per cell
        # först massornas n tal, sedan varje plantas traitdragning. Ett enda
        # `random` över blocket ger samma `next_double`-följd, och
        # `init_flora_traits_batch` räknar `uniform` med samma uttryck som
        # numpy. Blocken håller minnet nere: 57 tal per planta.
        n_tr = int(self.PP.n_traits)
        per_planta = flora_init_draws(n_tr)
        BLOCK = 250_000
        keep = antal > 0
        c_cell = celler[keep].astype(np.int64)
        c_n = antal[keep].astype(np.int64)
        c_medel = est["massa"][celler][keep] / np.maximum(lam[keep], 1e-9)
        created = 0
        massor: list[np.ndarray] = []
        i0 = 0
        while i0 < c_n.size:
            # Så många hela celler som ryms i blocket, minst en.
            cum = np.cumsum(c_n[i0:])
            i1 = i0 + max(1, int(np.searchsorted(cum, BLOCK, side="right")))
            bn = c_n[i0:i1]
            N = int(bn.sum())
            d = self.rng.random(N * (1 + per_planta))
            start = np.zeros(bn.size, dtype=np.int64)
            np.cumsum(bn[:-1] * (1 + per_planta), out=start[1:])
            plant_c = np.repeat(np.arange(bn.size), bn)
            first = np.zeros(bn.size, dtype=np.int64)
            np.cumsum(bn[:-1], out=first[1:])
            lokal = np.arange(N, dtype=np.int64) - first[plant_c]
            bas = start[plant_c]
            m = c_medel[i0:i1][plant_c] * np.interp(d[bas + lokal], kv_p, kv)
            t0 = bas + bn[plant_c] + lokal * per_planta
            traits = init_flora_traits_batch(d[t0[:, None] + np.arange(per_planta)[None, :]], n_tr)
            ph = _ph.flora_fenotyp_batch(traits, float(self.WP.B_K),
                                         float(self.WP.E_labile_J_per_kg))
            mass = np.minimum(np.maximum(m, golv), np.maximum(golv, ph["adult_mass"]))
            slots = self._init_flora_slots(c_cell[i0:i1][plant_c], mass, traits, ph)
            self._rotdjup_vid_sadd(slots)
            massor.append(self.store.mass[slots])
            created += N
            i0 = i1
        # Summan i plantornas ordning, som när den räknades en planta i taget.
        placed = sum(np.concatenate(massor).astype(np.float64).tolist()) if massor else 0.0
        print(f"[flora] start ur jämviktsskattningen: {created} plantor, {placed:.0f} kg "
              f"(skattat {float(est['massa'].sum()):.0f}), förna {float(w.detritus[land].sum()):.0f} kg, "
              f"fri näring {float(w.nutrient[land].sum()):.0f} kg på land", flush=True)
        return created

    def _consume_flora_from_store(self, x: float, y: float, amount: float,
                                  max_radius: int = 1, M_kg: float = 0.0,
                                  t_bete_min: float = 0.0) -> tuple[float, float]:
        """
        Konsumera växtmassa från diskret flora i OrganismStore via gemensamt spatialindex.

        Returnerar (kg, energi_J). Varje betad individ bidrar med energi enligt
        sin egen strukturandel, så en seg växt ger mindre per kilo än en mjuk.

        **Betet ur tuggan** (0424, `docs/synens-axlar.md` 10, "Ätandet").
        Uttaget är högst Shipleys intagstakt `I(M, ρ_åtk)` gånger betestiden
        `t_bete_min`, där `ρ_åtk` är bladen ovanför meristemrefugen i den cell
        djuret står i, per m². Det är samma täthet och samma intagstakt som
        tidsbudgeten väljer målet med (`_budget_mal`).

        Plantorna betas närmast först, och platsen för den sista plantan som
        djuret betade läggs i `self._betesplats` (0418); `consume_food` lämnar
        den vidare till djuret. Utan tugga är den None.
        """
        self._betesplats = None
        amt = float(amount)
        if not math.isfinite(amt) or amt <= 0.0:
            return 0.0, 0.0
    
        cell0 = int(self.grid.cell_of(float(x), float(y)))
        got = 0.0
        energy = 0.0

        # Betesgrannskapet: den egna cellen och det organismen **når ut till**.
        # `cells_within` ger ringarna i ordning utan dubbletter.
        ordered_cells = self.grid.cells_within(cell0, int(max_radius))

        cells = np.asarray(ordered_cells, dtype=np.int64)
        st_ = self.store
        # Refugen ligger i skottet men mäts mot roten; se
        # `PopParams.flora_meristem_frac`.
        meristem_keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))

        # **Tuggans tak** (0424). Ersätter Hollings typ II med svept yta
        # (0171–0172), vars konstanter var kalibrerade mot en sjucellsskiva
        # och en median­massa. Shipleys form har källor för varje del: tuggan
        # är det munnen når i den glesa regimen och munnens tak i den täta,
        # tiden per tugga bitet plus tuggningen (`phenotype.intagstakt_kg_min`).
        # Tätheten läses färsk vid varje tugga, så djur som betat cellen
        # tidigare i ticken har redan sänkt den.
        _fc = np.asarray(st_.flora_slots_in_cells(np.array([cell0], dtype=np.int64)),
                         dtype=np.int64)
        _fc = _fc[st_.alive[_fc] & (st_.kind[_fc] == 1)]
        if _fc.size:
            _m = st_.mass[_fc].astype(np.float64)
            _r = st_.flora_root_mass[_fc].astype(np.float64)
            _bl = np.maximum(0.0, np.maximum(0.0, _m - np.minimum(_m, _r))
                             * (1.0 - st_.structure[_fc].astype(np.float64))
                             - st_.flora_leaf_deficit[_fc].astype(np.float64))
            rho = float(np.maximum(0.0, _bl - (meristem_keep - 1.0) * _r).sum()) \
                / (_ph.LENGTH_UNIT_M ** 2)
        else:
            rho = 0.0
        cap = float(_ph.intagstakt_kg_min(max(1e-6, float(M_kg)), rho)) \
            * max(0.0, float(t_bete_min))
        if cap < amt:
            amt = cap
        if amt <= 1e-12:
            return 0.0, 0.0

        # **Uttaget görs cellvis och vektoriserat.**
        #
        # Loopen tog `min(edible, amt)` per planta i den ordning cellindexet
        # gav dem, med ett tiotal `float()`-omvandlingar per besök. Så länge
        # betet var glest räckte det: kommentaren nedan noterade 1,22 plantor
        # per anrop.
        #
        # Den siffran gäller inte längre. När betestrycket stiger ligger
        # plantorna vid sin meristemrefug, `edible` är noll, och loopen
        # **skannar hela grannskapet utan att ta något** — uppmätt 140
        # växtbesök per djur och tick, 356 mikrosekunder per anrop och tjugotvå
        # procent av hela tickens tid vid tusentals djur. Kostnaden växte alltså
        # med betestrycket, vilket är precis fel håll.
        #
        # `cell_avail` kan inte fånga det, eftersom den bär skottmassan
        # `max(0, m − rot)` medan det ätbara är `m − rot · meristem_keep`.
        # En cell kan alltså ha skott men inget ätbart.
        #
        # Samma ordning, samma `min(edible, amt)`, men som en `cumsum` över
        # cellens slotar. Utfallet är identiskt så när som på
        # flyttalsavrundning.
        # Hela grannskapet i ett svep. Cellvis vektorisering prövades och gav
        # bara en tredjedel: med ett tjugotal plantor per cell är numpy-anropens
        # fasta kostnad, omkring trettiofem mikrosekunder, större än arbetet.
        # `slots_in_cells` slår upp alla cellerna med ett `searchsorted` och en
        # konkatenering, så de sju cellernas hundrafyrtio plantor blir en
        # array-operation i stället för sjuttio små.
        E_lab = float(self.WP.E_labile_J_per_kg)
        # **Betet tar bladen** (0261, docs/vaxternas-livscykel.md 10.1). Det
        # ätbara är bladen, `skott · (1 − s) − D`, minus refugen `meristem ·
        # rot`, som ligger kvar i skottets bas. Stammen äts inte.
        #
        # Girigheten i samma ordning som förut: fyll tuggan ur den första
        # plantan, sedan nästa, tills den är full. `slots_in_cells` bevarar
        # cellernas ordning, och `cells_within` ger ringarna inifrån och ut, så
        # ordningen är densamma som den gamla nästlade loopens.
        #
        # Uppslaget, det ätbara och tuggan räknas i en numbakärna (0397,
        # prestanda, bitlik): ett tjugotal numpyanrop på ett hundratal plantor
        # kostade 0,076 ms per anrop vid timtick. Summorna och skrivningarna
        # nedan står kvar i numpy.
        if BETE_I_KARNA:
            # Hela tuggan i en kärna (0410, prestanda, bitlik med numpyvägen
            # nedan, som står kvar som referens).
            got, energy, doda, skrev, bx, by = bete_tugga_kernel(
                cells, st_.flora_idx_cells, st_.flora_idx_starts,
                st_.flora_cell_slots, st_.fauna_idx_cells, st_.fauna_idx_starts,
                st_.fauna_cell_slots, st_.alive, st_.kind, st_.mass,
                st_.flora_root_mass, st_.structure, st_.flora_leaf_deficit,
                float(amt), float(meristem_keep), E_lab, st_.cell_idx,
                st_.flora_cell_mass, st_.energy,
                float(x), float(y), st_.pos_x, st_.pos_y)
            if not skrev:
                return 0.0, 0.0
            self._betesplats = (float(bx), float(by))
            if doda.size:
                self._staende_dod_faller(doda)
            for s_dead in doda:
                self._release_flora_slot(int(s_dead))
            if got > 0.0:
                self._flora_summary_cache = None
            return float(got), float(energy)
        sl, m, _st, _D0, take, n_ed = bete_uttag_kernel(
            cells, st_.flora_idx_cells, st_.flora_idx_starts, st_.flora_cell_slots,
            st_.fauna_idx_cells, st_.fauna_idx_starts, st_.fauna_cell_slots, st_.alive,
            st_.kind, st_.mass, st_.flora_root_mass, st_.structure,
            st_.flora_leaf_deficit, float(amt), float(meristem_keep),
            float(x), float(y), st_.pos_x, st_.pos_y)
        if sl.size == 0 or n_ed == 0:
            return 0.0, 0.0

        tot_take = float(take.sum())
        if tot_take <= 1e-12:
            return 0.0, 0.0
        _sista = np.flatnonzero(take > 0.0)
        if _sista.size:
            _j = int(sl[_sista[-1]])
            self._betesplats = (float(st_.pos_x[_j]), float(st_.pos_y[_j]))

        new_m = m - take
        # Bara plantornas slotar skrivs (0481): följden bär också djurens,
        # vars fält kroppens spegling äger.
        _vx = st_.kind[sl] == 1
        _slv = sl[_vx]
        self.store.mass[_slv] = new_m[_vx].astype(np.float32, copy=False)
        # Bladen var labil vävnad, så plantans strukturandel stiger: D växer med
        # `uttag · s`. Födans sammansättning räknas ur det lagrade D, så att
        # näringen som lämnar plantan är exakt den som djuret får:
        # labilt i födan = uttag · (1 − s) + ΔD.
        _D1 = (_D0 + take * _st).astype(np.float32)
        self.store.flora_leaf_deficit[_slv] = _D1[_vx]
        _labilt = take * (1.0 - _st) + (_D1.astype(np.float64) - _D0)
        e_kg = E_lab * (1.0 - _st)
        self.store.energy[_slv] = np.maximum(0.0, new_m[_vx] * e_kg[_vx]
                                             ).astype(np.float32, copy=False)
        got = tot_take
        energy = float((np.maximum(0.0, _labilt) * E_lab).sum())

        # Cellernas skottförråd skrivs av direkt, annars ser nästa betare inom
        # samma tick massa som redan är uppäten. `add.at` eftersom flera slotar
        # delar cell.
        tagna = take > 0.0
        if tagna.any():
            _fcm = self.store.flora_cell_mass
            _ci = self.store.cell_idx[sl[tagna]]
            np.add.at(_fcm, _ci, -take[tagna].astype(np.float32, copy=False))
            # Klämningen mot noll gäller bara de tuggade cellerna (0409).
            # Den gick över hela fältet, ~65 000 celler i `oppen6-256`, per
            # tugga. Övriga celler är redan ≥ 0 eller NaN: fältet skrivs bara
            # av ombyggnaden ur floran (summor av icke-negativa blad) och av
            # den här raden, och `np.maximum(x, 0)` lämnar dem orörda.
            _fcm[_ci] = np.maximum(_fcm[_ci], 0.0)

        # Nås numera bara av plantor utan rotmassa alls. Betning kan inte längre
        # döda en planta med rot; svältdöden i tillväxtpasset tar den som betats
        # under sitt golv.
        doda = sl[(new_m <= 1e-12) & tagna]
        if doda.size:
            self._staende_dod_faller(doda)
        for s_dead in doda:
            self._release_flora_slot(int(s_dead))

        if got > 0.0:
            self._flora_summary_cache = None
    
        return float(got), float(energy)

    def _add_or_create_flora_in_cell(
        self,
        cell: int,
        add_mass: float,
        traits: np.ndarray | None = None,
        plats: tuple[float, float] | None = None,
    ) -> int:
        """Returnerar den nya individens slot, eller -1 om den inte kunde skapas.
        `plats` är fröets landningspunkt i cellen (0417)."""
        dm = float(add_mass)
        if not math.isfinite(dm) or dm <= 0.0:
            return -1

        # Varje frö blir en egen individ, även om cellen redan är bebodd.
        #
        # Tidigare slogs ny massa ihop med befintlig flora i målcellen, vilket
        # gjorde varje cell till en enda organism. Då fanns ingen konkurrens:
        # individen hade cellens hela näringspool för sig själv, och
        # uptake_capacity kunde inte selekteras eftersom snabbare upptag inte
        # vann något från någon.
        #
        # Antalet begränsas inte här utan av näringen. En groddplanta som inte
        # får näring växer inte, tappar mot senescensen och försvinner.
        if len(self.store.free_slots) < 2:
            self._ensure_store_capacity(1)
        try:
            slot = self.store.alloc_slot()
        except RuntimeError:
            return -1

        if traits is None:
            traits = init_organism_traits(
                self.rng,
                int(self.PP.n_traits),
                mode="flora",
            )

        self._init_flora_slot(slot, int(cell), dm, traits, plats=plats)
        self._flora_summary_cache = None
        return int(slot)

    def _fauna_slots(self, rebuild: bool = False) -> np.ndarray:
        """
        Aktiv delmängd: slotindex för levande fauna.

        Fauna och flora delar store, så en fauna-loop över `range(store.n)`
        kostar efter florans antal. Vid tiotusen växter och tolv djur betalade
        metabolismpasset tusen gånger för lite arbete.
        """
        if rebuild or self._fauna_slots_cache is None:
            n = int(self.store.n)
            if n <= 0:
                self._fauna_slots_cache = np.empty(0, dtype=np.int64)
            else:
                self._fauna_slots_cache = np.flatnonzero(
                    self.store.alive[:n] & (self.store.kind[:n] == 0)
                ).astype(np.int64, copy=False)
        return self._fauna_slots_cache

    def _takt_tick(self, dygn) -> int:
        """
        En takt i dygn som ett antal tick (0377, `docs/varldens-skala.md`
        2.3): passet går var n:e tick med tidssteget `n · dt`. Vid dygnstick
        är n lika med antalet dygn.
        """
        return max(1, int(round(max(1, int(dygn)) * float(DYGN) / float(self.WP.dt))))

    def _dt_flora(self) -> float:
        """Florapassens tidssteg: `dt` gånger florans takt i tick (P8, 0377)."""
        return float(self.WP.dt) * self._takt_tick(self.PP.flora_takt_dygn)

    def _dt_flora_inkomst(self) -> float:
        """Det snabba florapassets tidssteg (0385): `dt` gånger dess takt i tick."""
        return float(self.WP.dt) * self._takt_tick(self.PP.flora_inkomst_takt_dygn)

    def _fro_tak(self) -> float:
        """Taket på frön per planta och florapass: taket per tick gånger
        florans takt, så att fröflödet per tid inte beror på takten."""
        return float(self.PP.flora_max_seeds_per_tick) * max(1, int(self.PP.flora_takt_dygn))

    def _flora_slots(self, rebuild: bool = False) -> np.ndarray:
        """
        Aktiv delmängd: slotindex för levande flora.

        Byggs en gång per tick och betraktas som immutabel under ticken, enligt
        manifestets ticksemantik. Senescens och spridning under ticken ändrar
        inte delmängden — de pass som körs efter maskar i stället bort de
        slotar som hunnit dö.
        """
        if rebuild or self._flora_slots_cache is None:
            n = int(self.store.n)
            if n <= 0:
                self._flora_slots_cache = np.empty(0, dtype=np.int64)
            else:
                live = self.store.alive[:n]
                self._flora_slots_cache = np.flatnonzero(
                    live & (self.store.kind[:n] == 1)
                ).astype(np.int64, copy=False)
        return self._flora_slots_cache

    def _tillvaxt_flora_numpy(self) -> tuple[float, float, float]:
        """
        Florans långsamma pass (0385, `docs/varldens-skala.md` 2.3):
        förnafall, kolskulden, åldrande och svält, och allokeringen ur
        kolförrådet. Går i veckotakt (`flora_takt_dygn`); inkomsten till
        förrådet räknas av `_inkomst_flora_numpy` i sin egen takt.

        Referensimplementationen. `_tillvaxt_flora_numba` gör samma sak med en
        kompilerad kärna och ska ge samma utfall; se `flora_growth.py`.

        **Förnafallet** är underhållsflödet: en levande planta fäller förna i
        en takt som avtar med strukturandelen, så att näring cirkulerar utan
        att någon behöver dö och `structure` blir en verklig långsam–snabb-axel.

        **Kolskulden** (0385): det inkomstpassen andades mer än ljuset gav, och
        som förrådet inte räckte till, står som negativt förråd. Den betalas
        här med vävnad, som svälten i 0294.

        **Döden** har två vägar. Åldrandet är en risk ur `flora_lifespan`,
        gånger förnans klimat i cellen (0295). Svälten är emergent: den som
        inte kan växa snabbare än sitt förnafall och sin andning krymper, och
        under svältgolvet räknas den som död.

        **Allokeringen** delar kolförrådet: andelen `flora_repro_alloc` till
        kolpoolen som fröna betalas ur, upp till dess tak, och resten till
        kroppen, så långt reserven och vuxenmassan räcker. Det som blir över
        står kvar i förrådet, högst `kolforrad_tak` gånger massan.

        Ordningen är förnafall, kolskuld, åldrande och svält, allokering.

        Returnerar (producerad kg, använd näring kg, död massa kg).
        """
        dt = self._dt_flora()
        BK = float(self.WP.B_K)
        if BK <= 0.0 or dt <= 0.0:
            return 0.0, 0.0, 0.0

        fl = self._flora_slots(rebuild=True)
        if fl.size == 0:
            return 0.0, 0.0, 0.0

        world = self.world
        store = self.store
        # Svältgolvet är relativt fröet plantan kom ur, inte bara absolut.
        m_floor_abs = float(self.PP.flora_min_mass_frac) * BK

        m = store.mass[fl].astype(np.float64, copy=False)
        struct = store.structure[fl].astype(np.float64, copy=False)
        m_adult = np.maximum(1e-12, store.flora_adult_mass[fl].astype(np.float64, copy=False))
        cells = store.cell_idx[fl].astype(np.int64, copy=False)
        cost = nutrient_content_array(struct)

        died = 0.0

        # --- 1. förnafall -----------------------------------------------------
        # Massan lagras i float32. Avrundningen görs nedåt och det faktiskt
        # fällda beräknas ur den lagrade massan, så att detritus får exakt det
        # plantan förlorade — varken mer eller mindre.
        shed_want = np.minimum(m, flora_turnover_rate(struct) * dt * m)
        m_after = m - shed_want
        # Förnafallet fäller proportionellt ur båda facken, så sammansättningen
        # är oförändrad. Fina rötter omsätts i verkligheten ungefär lika fort
        # som blad, så förenklingen håller hyggligt.
        keep_frac = np.where(m > 0.0, m_after / np.maximum(m, 1e-30), 1.0)
        root0 = store.flora_root_mass[fl].astype(np.float64, copy=False)
        root_t = root0 * keep_frac
        # Bladunderskottet följer förnafallet i proportion (0261): det fällda
        # har plantans faktiska sammansättning, `s + D / m`. Det lagrade D avgör
        # förnans strukturandel, så att näringen stämmer exakt.
        D_old = store.flora_leaf_deficit[fl].astype(np.float64)
        D_new32 = (D_old * keep_frac).astype(np.float32)
        store.flora_leaf_deficit[fl] = D_new32
        D_new = D_new32.astype(np.float64)
        D_rem = D_old - D_new
        # Kväveåtertagning vid bladens förnafall (0291): skottets andel av det
        # proportionella förnafallet, labil del minus bladunderskottet som
        # följde med, gånger återtagningen, till reserven.
        sh0 = np.maximum(0.0, m - root0)
        blad_lab = np.maximum(
            0.0,
            np.where(m > 0.0, shed_want * sh0 / np.maximum(m, 1e-300), 0.0) * (1.0 - struct) - D_rem,
        )
        resorb = float(self.PP.flora_kvave_atertagning) * blad_lab * NUTRIENT_PER_KG_LABILE
        store.flora_reserve[fl] += resorb

        # Rotens återgång mot plantans egen `flora_root_alloc`. Den exakta
        # återställningen är (rot - rho*m)/(1 - rho), vilket för en hårt betad
        # planta är merparten av den, så takten begränsar steget.
        rho = np.clip(
            store.flora_root_alloc[fl].astype(np.float64, copy=False), 0.0, 1.0
        )
        excess = np.maximum(0.0, root_t - rho * m_after)
        die_back = np.minimum(
            excess / np.maximum(1e-6, 1.0 - rho),
            float(self.PP.flora_root_dieback) * dt * root_t,
        )
        m_left = np.maximum(0.0, m_after - die_back)
        stored_left = m_left.astype(np.float32)
        # Samma konvertering användes fyra gånger. Varje `astype` från float32
        # till float64 kopierar hela arrayen — vid 300 000 plantor är det 2,4 MB
        # per anrop, och tillväxtpasset gjorde 29 sådana per tick. Att hissa den
        # hit ger identiskt resultat och sparar tre fulla genomgångar av minnet.
        stored_left64 = stored_left.astype(np.float64)
        up = stored_left64 > m_left
        if np.any(up):
            stored_left[up] = np.nextafter(stored_left[up], np.float32(0.0))
            stored_left64 = stored_left.astype(np.float64)
        shed = m - stored_left64
        # Det som faktiskt lämnade plantan efter float32-rundningen dras ur
        # rotfacket, eftersom återgången fäller därifrån.
        store.flora_root_mass[fl] = np.maximum(
            0.0, root_t - (m_after - stored_left64)
        ).astype(np.float32)
        shedding = shed > 0.0
        self._last_flora_shed = float(shed[shedding].sum()) if np.any(shedding) else 0.0
        if np.any(shedding):
            store.mass[fl[shedding]] = stored_left[shedding]
        # Skottets del av förnafallet blir stående döda, resten går till
        # förnan tillsammans med det som faller av de döda (0361).
        sh_fall = np.where(m > 0.0, shed_want * sh0 / np.maximum(m, 1e-300), 0.0)
        self._forna_och_staende_dod(fl, cells, shed, D_rem, resorb, sh_fall, struct)
        m = stored_left64

        # --- 2. kolskulden (0385) ---------------------------------------------
        # Samma uttryck som svälten i 0294 och som kärnan: plantan krymper
        # proportionellt i alla fack, strukturandelen står kvar, och den
        # förbrukade vävnadens kväve går till reserven.
        kol = store.flora_kol[fl].copy()
        skuld = kol < 0.0
        under = skuld & (m > 0.0)
        self._last_flora_svalt = 0.0
        if np.any(under):
            ui = np.flatnonzero(under)
            m_u = m[ui]
            ny = np.maximum(0.0, m_u + kol[ui])
            ny32 = ny.astype(np.float32)
            upp = ny32.astype(np.float64) > ny
            if np.any(upp):
                ny32[upp] = np.nextafter(ny32[upp], np.float32(0.0))
            ny64 = ny32.astype(np.float64)
            f = (m_u - ny64) / m_u
            sl_u = fl[ui]
            Dk = store.flora_leaf_deficit[sl_u].astype(np.float64)
            n_vav = np.maximum(0.0, m_u * cost[ui] - Dk * (NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT))
            store.flora_reserve[sl_u] += f * n_vav
            store.flora_root_mass[sl_u] = (store.flora_root_mass[sl_u].astype(np.float64) * (1.0 - f)).astype(np.float32)
            store.flora_leaf_deficit[sl_u] = (Dk * (1.0 - f)).astype(np.float32)
            store.mass[sl_u] = ny32
            store.energy[sl_u] = (ny64 * float(self.WP.E_labile_J_per_kg)
                                  * (1.0 - struct[ui])).astype(np.float32)
            self._last_flora_svalt = float((m_u - ny64).sum())
            m = m.copy()
            m[ui] = ny64
        if np.any(skuld):
            kol[skuld] = 0.0
            store.flora_kol[fl] = kol

        # --- 3. åldrande och svält -------------------------------------------
        # Röterisken (0295): referensrisken gånger klimatet i plantans cell.
        hazard = (dt / np.maximum(1e-6, flora_lifespan(struct))
                  * self._rot_klimat(cells))
        draws = self.rng.random(fl.size)
        m_floor = np.maximum(
            m_floor_abs,
            float(self.PP.flora_seedling_floor)
            * store.flora_seed_mass[fl].astype(np.float64, copy=False),
        )
        by_age = draws < hazard
        by_starve = (~by_age) & (m <= m_floor)
        dying = np.flatnonzero(by_age | by_starve)
        self._last_flora_died_age = int(np.count_nonzero(by_age))
        self._last_flora_died_starve = int(np.count_nonzero(by_starve))

        # Dödsfallen är få per tick och varje deponering blandar strukturandelar
        # massviktat, så de hanteras individuellt efter det vektoriserade urvalet.
        if dying.size:
            # Deponeringen görs i ett svep. Ett anrop per döende planta gav
            # tolvtusen anrop på femtonhundra tick, var och en med en egen
            # aggregering över en enda rad.
            dm = store.mass[fl[dying]].astype(np.float64, copy=False)
            keep = dm > 0.0
            if np.any(keep):
                # Den döda plantans faktiska sammansättning, `s + D / m` (0261).
                world.excrete_cells(
                    cells[dying][keep], dm[keep],
                    struct[dying][keep]
                    + store.flora_leaf_deficit[fl[dying]][keep].astype(np.float64) / dm[keep],
                )
                died += float(dm[keep].sum())
            self._staende_dod_faller(fl[dying])
            for slot in fl[dying]:
                self._release_flora_slot(int(slot))

        alive_mask = np.ones(fl.size, dtype=bool)
        alive_mask[dying] = False

        # --- 4. allokeringen ur kolförrådet (0385) ----------------------------
        holds = alive_mask & (cells >= 0) & (m > 0.0)
        alloc = np.clip(store.flora_repro_alloc[fl].astype(np.float64, copy=False)
                        * store.repro_capacity[fl].astype(np.float64, copy=False), 0.0, 1.0)
        C = np.where(holds, np.maximum(store.flora_kol[fl], 0.0), 0.0)
        c_cap = self._fro_tak() * store.flora_seed_mass[fl].astype(
            np.float64, copy=False
        )
        head_c = np.maximum(0.0, c_cap - store.flora_carbon_pool[fl])
        to_carbon = np.where(holds, np.minimum(C * alloc, head_c), 0.0)
        store.flora_carbon_pool[fl] += to_carbon
        kol_vaxt = C - to_carbon
        reserve = store.flora_reserve[fl].copy()
        root = np.minimum(m, store.flora_root_mass[fl].astype(np.float64, copy=False))

        # --- 5. tillväxt: min() över resurser ---------------------------------
        # Näring ur reserven och kol ur förrådet. Liebigs minimumlag: den
        # knappaste sätter takten. Det kol som inte byggs in står kvar i
        # förrådet upp till taket (0385).
        can_grow = (holds & (m < m_adult) & (reserve > 0.0)
                    & (kol_vaxt > 0.0))
        room = np.where(can_grow, m_adult - m, 0.0)
        # Återväxten går till bladen först (0262): så länge bladunderskottet
        # finns byggs skottets del som blad, som kostar `(1 − ρ) · s · ΔN` mer
        # näring per kilo. Samma uttryck som kärnan.
        _dN = NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT
        _Dg = store.flora_leaf_deficit[fl].astype(np.float64)
        _rho_all = np.clip(store.flora_root_alloc[fl].astype(np.float64), 0.0, 1.0)
        cost_eff = np.where(_Dg > 0.0, cost + (1.0 - _rho_all) * struct * _dN, cost)
        dm_nutrient = np.where(can_grow, reserve / np.maximum(cost_eff, 1e-12), 0.0)
        dm_want = np.minimum(
            room,
            np.minimum(dm_nutrient, np.where(can_grow, kol_vaxt, 0.0)),
        )

        target = m + dm_want
        stored = target.astype(np.float32)
        up = stored.astype(np.float64) > target
        if np.any(up):
            stored[up] = np.nextafter(stored[up], np.float32(0.0))

        dm = np.where(can_grow, stored.astype(np.float64) - m, 0.0)
        grew = dm > 0.0
        # Bladunderskottet minskar med skottets tillskott gånger s; det lagrade
        # värdet avrundas uppåt, så att bokförda blad aldrig överstiger det
        # reserven betalade för.
        _dD = np.minimum(_Dg, (1.0 - _rho_all) * np.where(grew, dm, 0.0) * struct)
        _Dn = _Dg - _dD
        _Dn32 = _Dn.astype(np.float32)
        _lo = _Dn32.astype(np.float64) < _Dn
        if np.any(_lo):
            _Dn32[_lo] = np.nextafter(_Dn32[_lo], np.float32(np.inf))
        _chg = grew & (_Dg > 0.0)
        if np.any(_chg):
            store.flora_leaf_deficit[fl[_chg]] = _Dn32[_chg]
        spent = np.where(grew, dm * cost, 0.0) + np.where(
            _chg, (_Dg - _Dn32.astype(np.float64)) * _dN, 0.0)
        reserve = reserve - spent

        store.flora_reserve[fl] = reserve
        if np.any(grew):
            g = np.flatnonzero(grew)
            g_slots = fl[g]
            # Tillskottet fördelas enligt locuset; kroppens sammansättning är
            # integralen av besluten. `ρ` gäller alltså tillväxten, inte
            # kroppen retroaktivt — det är formen plasticitet senare kräver.
            rho_g = store.flora_root_alloc[g_slots].astype(np.float64, copy=False)
            store.flora_root_mass[g_slots] = (
                root[g] + rho_g * dm[g]
            ).astype(np.float32)
            store.mass[g_slots] = stored[g]
            store.energy[g_slots] = (
                stored[g].astype(np.float64)
                * float(self.WP.E_labile_J_per_kg)
                * (1.0 - struct[g])
            ).astype(np.float32)

        # Det kol som inte byggdes in står kvar i förrådet, högst taket.
        kvar = np.where(grew, kol_vaxt - dm, kol_vaxt)
        m_ny = np.where(grew, stored.astype(np.float64), m)
        kt = float(self.WP.kolforrad_tak) * m_ny
        if np.any(holds):
            hi = np.flatnonzero(holds)
            store.flora_kol[fl[hi]] = np.where(kvar[hi] < kt[hi], kvar[hi], kt[hi])

        n_grow = int(np.count_nonzero(can_grow))
        n_kol = int(np.count_nonzero(can_grow & (kol_vaxt < dm_nutrient)))
        self._satt_begransning(n_grow, n_kol)

        produced = float(dm[grew].sum()) if np.any(grew) else 0.0
        taken = float(spent.sum())
        self._skugga_produktion += produced

        if produced > 0.0 or died > 0.0 or np.any(shedding):
            self._flora_summary_cache = None

        return float(produced), float(taken), float(died)

    def _satt_begransning(self, n_grow: int, n_kol: int) -> None:
        """
        Andelen av de växande plantorna som ljuset respektive vattnet band
        (0385). Tillväxtpasset vet vilka kolet band; inkomstpassen räknar hur stor
        andel av plantdygnen med kolinkomst som vattnet satte, och den andelen
        delar kolets plantor mellan ljus och vatten. Diagnostik, inget i banan.
        """
        pos = int(self._flora_n_pos)
        fw = float(self._flora_n_vatten) / pos if pos > 0 else 0.0
        if n_grow > 0:
            k = float(n_kol) / float(n_grow)
            self._last_flora_light_limited = k * (1.0 - fw)
            self._last_flora_water_limited = k * fw
            self._begr_acc_ljus += float(n_kol) * (1.0 - fw)
            self._begr_acc_vatten += float(n_kol) * fw
            self._begr_acc_n += float(n_grow)
        else:
            self._last_flora_light_limited = 0.0
            self._last_flora_water_limited = 0.0
        self._flora_n_pos = 0
        self._flora_n_vatten = 0

    def _inkomst_flora_numpy(self) -> None:
        """
        Florans snabba pass (0385, `docs/varldens-skala.md` 2.3): anspråken på
        marken, näringsupptaget, ljuset i skikt, vattnet och
        underhållsrespirationen. Går i `flora_inkomst_takt_dygn`, förval en vecka.
        Kolet går till kolförrådet `flora_kol`; vävnaden ändras inte här, så
        spatialindexets florafält står still mellan tillväxtpassen.

        Referensimplementationen; `_inkomst_flora_numba` är samma pass i en
        kompilerad kärna.

        **Inkomst skild från allokering.** Näringen går till reserven, och en
        andel `flora_repro_alloc` viks av till `flora_repro_pool`, som
        spridningen betalar ur. Kolet går till förrådet, och tillväxtpasset
        allokerar det.

        **Förrådet** (0385) är plantans icke-strukturella kolhydrater: i
        medel omkring 10 % av torrvikten och sällan tömt (Martínez-Vilalta
        m.fl. 2016, `refs/martinezvilalta-2016.pdf`). Nettot `ljus −
        andning` går dit, gånger `1/(1 + tillväxtrespirationen)` när det är
        positivt och begränsat av vattnet; ett underskott dras ur förrådet,
        och det som förrådet inte räcker till blir en skuld som tillväxtpasset
        betalar med vävnad. Taket är `kolforrad_tak` gånger massan.
        """
        dt = self._dt_flora_inkomst()
        BK = float(self.WP.B_K)
        if BK <= 0.0 or dt <= 0.0:
            self.store.clear_flora_claims()
            return

        fl = self._flora_slots(rebuild=True)
        if fl.size == 0:
            self.store.clear_flora_claims()
            return

        world = self.world
        store = self.store
        grid = self.grid

        m = store.mass[fl].astype(np.float64, copy=False)
        struct = store.structure[fl].astype(np.float64, copy=False)
        m_adult = np.maximum(1e-12, store.flora_adult_mass[fl].astype(np.float64, copy=False))
        cells = store.cell_idx[fl].astype(np.int64, copy=False)
        cost = nutrient_content_array(struct)

        # --- 1. anspråk: en rad per planta och berörd cell ---------------------
        # Rotarean följer aktuell massa och är härledd varje pass. Fullvuxna
        # plantor ingår men tar ingenting: marken är upptagen även av den som
        # slutat växa.
        holds = (cells >= 0) & (m > 0.0)
        vi = np.flatnonzero(holds)
        if vi.size == 0:
            store.clear_flora_claims()
            return

        T = world.temperature_of_cells(cells).astype(np.float64, copy=False)
        Topt = store.flora_temp_opt[fl].astype(np.float64, copy=False)
        Twid = np.maximum(1e-6, store.flora_temp_width[fl].astype(np.float64, copy=False))
        gate = np.exp(-0.5 * ((T - Topt) / Twid) ** 2)

        n_cells = int(world.nutrient.shape[0])

        # Kroppen har en sammansättning. Ytorna följer av vad den består av,
        # och båda skalas med (1 − s): grov rot absorberar lika lite som ved
        # fotosyntetiserar. Strukturandelen får därmed sin andra nedsida.
        root = np.minimum(m, store.flora_root_mass[fl].astype(np.float64, copy=False))
        shoot = np.maximum(0.0, m - root)
        sra = float(self.WP.root_area_per_kg)
        a_root = sra * root * (1.0 - struct) / BK

        A = a_root[vi]

        row_plant = vi
        row_cell = cells[vi]
        row_claim = np.minimum(A, 1.0)

        # Överskjutande area fördelas jämnt över de sex grannarna. Att en enda
        # ring räcker följer av FloraRanges.adult_mass_k_max: med taket 4,0
        # blir A högst 4, alltså ett överskott på 3 mot ringens kapacitet 6.
        big = np.flatnonzero(A > 1.0)
        if big.size:
            nb = grid.neighbor_idx_spegel[row_cell[big]].astype(np.int64, copy=False)
            per = np.minimum(1.0, (A[big] - 1.0) / float(nb.shape[1]))
            row_plant = np.concatenate((row_plant, np.repeat(vi[big], nb.shape[1])))
            row_cell = np.concatenate((row_cell, nb.reshape(-1)))
            row_claim = np.concatenate((row_claim, np.repeat(per, nb.shape[1])))

        claimed = np.bincount(row_cell, weights=row_claim, minlength=n_cells)[:n_cells]
        # Marginalen på en ulp håller summan strikt under det som finns, så att
        # poolen aldrig kan bli negativ av avrundning.
        share_row = row_claim / np.maximum(1.0, claimed)[row_cell] * (1.0 - 1e-12)

        # Ytfördelningen behålls i stället för att kastas. `claimed` säger var
        # marken är full och `share_row` vad varje planta faktiskt håller —
        # samma tal som näringsandelen räknas ur nedan. Ingen annan kod ska
        # härleda dem på nytt; se OrganismStore.set_flora_claims.
        store.set_flora_claims(claimed, fl[row_plant], row_cell, share_row)

        # --- 2. inkomst -------------------------------------------------------
        # Sedan 0552 (beslut 14) räknas näringen ur rotlängden och vattnet,
        # inte ur rotarean (`_naringens_upptag`); anspråken ovan står kvar som
        # marken bilden ritar. Efterfrågan är vad reserven ännu har plats för
        # — en planta som redan står vid vuxenmassa med full reserv tar inget.
        reserve = store.flora_reserve[fl].copy()
        head = np.maximum(0.0, (m_adult - m) * cost - reserve)
        take = self._naringens_upptag(fl, cells, holds, gate, head, dt)

        # --- 3. inkomstens delning ------------------------------------------
        # Andelen viks av från inkomsten, inte från reserven. Den som avsätter
        # mycket får därför mindre kvar att växa och underhålla sig med.
        alloc = np.clip(store.flora_repro_alloc[fl].astype(np.float64, copy=False)
                        * store.repro_capacity[fl].astype(np.float64, copy=False), 0.0, 1.0)
        to_pool = take * alloc
        store.flora_reserve[fl] = reserve + (take - to_pool)
        store.flora_repro_pool[fl] += to_pool

        # --- 4. ljuset i skikt -----------------------------------------------
        #
        # Bara labil vävnad fotosyntetiserar, så bladarean följer m · (1 − s)
        # medan rotarean följer hela massan. Höjden är stjälkens höjd ur
        # mekaniken (0341), och skuggan är Beer–Lambert i bladarean ovanför
        # varje höjd (0342).
        k_ext = float(self.WP.light_extinction)
        # Cellens inkomst vid full ljusfångst, kg vävnad per tick (0267).
        I_full = self._ljus_full_cell(dt)

        sla = float(self.WP.leaf_area_per_kg)
        # Bladen är skottets labila del minus bladunderskottet (10.1). Termen
        # dras av efteråt, så att en planta med D = 0 får exakt samma tal som
        # före fältet.
        leaf = np.maximum(
            0.0,
            sla * shoot * (1.0 - struct) / BK
            - sla * store.flora_leaf_deficit[fl].astype(np.float64, copy=False) / BK,
        )
        # Höjden i meter ur skottets mekanik (0344, `phenotype.skott_hojd`):
        # skottets ärvda höjd, eller lägre så länge plantan inte väger ett helt
        # skott. Ljuset delas efter den i skikt (0342, `_ljus_i_skikt`): varje
        # planta får det som bladen ovanför släpper igenom. `eff` är plantans
        # andel av cellens ljus, och summan per cell är fångsten `1 − exp(−k Λ)`.
        height = skott_hojd(shoot, struct)
        # Krontaket som siktlinjen ser (0375): samma blad och höjd som ljuset.
        self._kron = (cells[vi], leaf[vi], height[vi])

        lam = np.bincount(cells[vi], weights=leaf[vi], minlength=n_cells)[:n_cells]
        eff = np.zeros(fl.size, dtype=np.float64)
        eff[vi] = _ljus_i_skikt(cells[vi], height[vi], leaf[vi], k_ext)

        # Ljuset ur instrålningen (0267, Monteith): cellen fångar
        # `1 − exp(−k Λ)` av PAR, och fångsten delas efter blad · skugga.
        eff_cell = np.bincount(cells[vi], weights=eff[vi], minlength=n_cells)[:n_cells]
        fang = 1.0 - np.exp(-k_ext * lam)
        light = np.where(
            holds & (eff_cell[cells] > 0.0),
            I_full * fang[cells] * eff / np.where(eff_cell > 0.0, eff_cell, 1.0)[cells]
            * (1.0 - 1e-12),
            0.0,
        )

        # --- 5. vattnet ------------------------------------------------------
        # Transpirationen ur bladtäckningen (0285; FAO-56 dubbla Kc, ekv. 69
        # och 84, och AquaCrop, refs/allen-1998.pdf, refs/steduto-2012.pdf)
        # dras sedan 0511 i markpasset, varje pass med dygnets ET₀ och Ks
        # (hydro.soil_pass). Här läses cellens summa av Tr/ET₀ sedan förra
        # inkomstpasset (`_transpirationens_vecka`), och plantans del följer
        # blad · skugga, som ljuset. Kolet den räcker till är AquaCrops
        # `WP* · Σ Tr/ET₀` (0270, 0279).
        #
        # Vattnet begränsar kolets inkomst, inte bara tillväxten (0270,
        # docs/vaxternas-livscykel.md 10.6). Klyvöppningarna släpper ut vatten
        # för varje kol de tar in, så kolet plantan får är det mindre av vad
        # ljuset ger och vad vattnet räcker till: `A = min(ljus, vatten /
        # vattnets pris)`. A går till kolförrådet (0385) och därifrån till
        # kolpoolen och kroppen, så en vattenbunden planta får också färre
        # frön. Noll i `w_per_kg` betyder att vatten inte är en resurs i den
        # här världen — se `_water_per_kg_effective`.
        # Sedan 0515 per lager: plantans kol ur vattnet är räknat före passet
        # (`_rotternas_vecka_fore`) ur cellens transpiration per lager och
        # plantans andel av varje lager.
        self._eff_vecka = eff
        w_kol = self._w_kol
        if w_kol is not None:
            w_cap = np.where(holds, w_kol, 0.0)
        else:
            w_cap = np.full(fl.size, np.inf, dtype=np.float64)

        # --- 6. nettot till kolförrådet (0385) -------------------------------
        # Underhållsrespirationen (0293) dras från ljuset. Ett underskott dras
        # ur förrådet och kan göra det negativt; ett överskott går dit gånger
        # 1/(1 + tillväxtrespirationen), begränsat av vattnet. Samma uttryck
        # som kärnan.
        blad_m = np.maximum(0.0, shoot * (1.0 - struct)
                            - store.flora_leaf_deficit[fl].astype(np.float64, copy=False))
        resp = np.where(holds, self._respiration(blad_m, root * (1.0 - struct), T, dt), 0.0)
        self._last_flora_resp = float(resp.sum())
        kol = store.flora_kol[fl].copy()
        netto_r = light - resp
        neg = holds & (netto_r < 0.0)
        kol[neg] = kol[neg] + netto_r[neg]
        pos = holds & ~(netto_r < 0.0)
        netto = netto_r / (1.0 + float(self.WP.tillvaxtresp_andel))
        vatten_satte = w_cap < netto
        kol_in = np.minimum(netto, w_cap)
        ny = kol + kol_in
        kt = float(self.WP.kolforrad_tak) * m
        ny = np.where(ny > kt, np.where(kt > kol, kt, kol), ny)
        kol = np.where(pos, ny, kol)
        store.flora_kol[fl] = kol
        rakna = pos & (netto > 0.0)
        self._flora_n_pos += int(np.count_nonzero(rakna))
        self._flora_n_vatten += int(np.count_nonzero(rakna & vatten_satte))

        self._skugga_monteith(lam, 0.0, dt)
        self._skriv_bladtackning(lam)

    # Skuggans enda antagande (0265): Wrights bladyta, 20 m² per kg blad, LMA
    # ~50 g/m² för örter (Wright m.fl. 2004, refs/wright-2004.pdf; medianen per
    # växtform står i tilläggsmaterialet). PAR, solskenskvoten och PAR-andelen
    # kommer sedan 0266 ur klimat.py.
    SKUGGA_SLA_WRIGHT_M2 = 20.0

    def _skriv_bladtackning(self, lam: np.ndarray) -> None:
        """
        Bladens ljusfångst per cell, `1 − exp(−k Λ)`, till världen (0276).

        Markpasset avdunstar bara från den bara marken. Floran är fältets enda
        skrivare. Λ gäller ticken som just räknats, och markpasset läser det
        nästa tick.
        """
        k = float(self.WP.light_extinction)
        np.subtract(1.0, np.exp(-k * np.asarray(lam, dtype=np.float64)), out=self.world.bladtackning)

    def _ljus_full_cell(self, dt: float) -> float:
        """
        Kg vävnad som en cell bygger vid full ljusfångst under ticken (0267):
        `ε · PAR · dygn · cellarea / 1000`, med PAR ur `klimat.par_dygn` för
        världens läge och tiden vid tickens början.
        """
        from klimat import par_dygn
        WP = self.WP
        cell_m2 = float(_ph.LENGTH_UNIT_M) ** 2
        par = par_dygn(float(WP.latitud), float(WP.kontinentalitet),
                       float(self.t), float(WP.year_len))
        # Bruttoproduktionen vid full fångst (0293, MOD17): εmax i g C per MJ
        # gånger dämpningen, omräknad till vävnad med kolandelen.
        eps_ts = (float(WP.gpp_epsilon_max_gC_MJ) / max(1e-9, float(WP.kolandel_ts))
                  * float(getattr(self.world, "gpp_faktor", 1.0)))
        return (eps_ts * par * (float(dt) / float(DYGN))
                * cell_m2 / 1000.0)

    def _rot_klimat(self, cells: np.ndarray) -> np.ndarray:
        """Röteriskens klimatfaktor per planta (0295): förnans f(T) · f(W)."""
        c = np.asarray(cells, dtype=np.int64)
        ut = np.ones(c.shape, dtype=np.float64)
        ok = c >= 0
        if np.any(ok):
            ut[ok] = self.world._nedbrytningens_klimat(c[ok])
        return ut

    def _respiration(self, blad: np.ndarray, rot_lab: np.ndarray, T: np.ndarray,
                     dt: float) -> np.ndarray:
        """
        Underhållsrespirationen per planta under ticken, kg vävnad (0293,
        MOD17 ekv. 1.6–1.7, 1.11): bladen med Q10 = 3,22 − 0,046 T, de fina
        rötterna med Q10 2,0, båda vid 20 °C som bas. Samma uttryck som kärnan.
        """
        WP = self.WP
        dygn = float(dt) / float(DYGN)
        q_l = np.maximum(1.0, 3.22 - 0.046 * T)
        return (blad * float(WP.rm_blad_20) * q_l ** ((T - 20.0) / 10.0)
                + rot_lab * float(WP.rm_rot_20) * float(WP.rm_rot_q10) ** ((T - 20.0) / 10.0)) * dygn

    def _skugga_monteith(self, lam: np.ndarray, produced: float, dt: float) -> None:
        """
        Monteiths inkomst i skugga, bredvid dagens ljuspass (0265).

        Integrerar sedan förra världsposten: den infallande PAR per m², den
        absorberade PAR över alla celler, `PAR · (1 − exp(−k Λ)) · cellarea`,
        med modellens bladyta och med Wrights, och florans faktiska tillväxt.
        Inkomsten enligt Monteith är `ε` gånger den absorberade PAR, så ε kan
        sättas i efterhand. `lam` är cellens bladarealindex: ljuspassets Λ i
        cellareor, alltså m² blad per m² mark. Läser bara; skriver inget som
        dynamiken ser, så banan är bitidentisk.
        """
        from klimat import par_dygn
        WP = self.WP
        cell_m2 = float(_ph.LENGTH_UNIT_M) ** 2
        dygn = float(dt) / float(DYGN)
        par = par_dygn(float(WP.latitud), float(WP.kontinentalitet),
                       float(self.t), float(WP.year_len))
        k = float(WP.light_extinction)
        sla_cell = float(WP.leaf_area_per_kg)
        sla_m2 = sla_cell * cell_m2 / float(WP.B_K)
        skala_w = self.SKUGGA_SLA_WRIGHT_M2 / max(1e-12, sla_m2)
        fang_m = float(np.sum(-np.expm1(-k * lam)))
        fang_w = float(np.sum(-np.expm1(-k * skala_w * lam)))
        self._skugga_tid += float(dt)
        self._skugga_produktion += float(produced)
        self._skugga_par += par * dygn
        self._skugga_apar_modell += par * dygn * fang_m * cell_m2
        self._skugga_apar_wright += par * dygn * fang_w * cell_m2

    def _water_per_kg_effective(self) -> float:
        """
        Vattenbehovet, eller noll när vatten inte är en resurs.

        En värld utan terräng har ingen hydrologi: `soil_water` allokeras men
        fylls aldrig på. Läser tillväxten det fältet ändå stannar floran helt —
        uppmätt tappade f4-start20 sextio procent av sin biomassa. Vatten
        begränsar därför bara där det faktiskt modelleras, på samma sätt som
        `hydro_pass` faller tillbaka på sitt gamla uttryck.
        """
        if getattr(self.world, "drainage", None) is None:
            return 0.0
        # mm vattenpelare över cellen per kg vävnad: transpirationskvoten
        # `ET₀ · 1000 / WP*` i kg per kg (0279) delad med cellens 100 kg per mm.
        cell_m2 = float(_ph.LENGTH_UNIT_M) ** 2
        kvot = (float(self.world.et0_mm_dygn) * 1000.0
                / max(1e-9, float(self.WP.vattenproduktivitet_g_m2)))
        return max(0.0, kvot / cell_m2)

    def _flora_cell_buffers(self, n_cells: int) -> tuple:
        """Tre återanvända cellindexerade skrivbuffertar åt tillväxtkärnan."""
        buf = self._flora_cell_buf
        if buf is None or int(buf[0].shape[0]) != int(n_cells):
            buf = tuple(np.zeros(int(n_cells), dtype=np.float64) for _ in range(3))
            self._flora_cell_buf = buf
        return buf

    def _flora_vag(self) -> str:
        """Vald väg för florans pass, numpy eller numba, en gång per körning."""
        if self._flora_growth_mode is None:
            want = str(getattr(self.PP, "flora_growth_backend", "numba")).strip().lower()
            ok = flora_growth.available_backends()
            self._flora_growth_mode = want if want in ok else ok[-1]
        return self._flora_growth_mode

    def _growth_system_flora(self) -> tuple[float, float, float]:
        """
        Florans tillväxtpass (0385): förnafall, kolskuld, död och
        allokering. Väljer väg och delegerar.

        Semantiken ägs av `_tillvaxt_flora_numpy`; `_tillvaxt_flora_numba` är samma
        pass med aritmetiken i en kompilerad kärna. Valet faller tillbaka på
        den snabbaste byggda vägen om den begärda saknas i miljön — se
        `flora_growth.available_backends`.
        """
        if self._flora_vag() == "numpy":
            return self._tillvaxt_flora_numpy()
        return self._tillvaxt_flora_numba()

    def _inkomst_system_flora(self) -> None:
        """
        Florans inkomstpass (0385): anspråk, upptag, ljus, vatten
        och andning till kolförrådet. Väljer väg som `_growth_system_flora`.
        """
        self._transpirationens_vecka()
        self._rotternas_vecka_fore()
        self._eff_vecka = None
        if self._flora_vag() == "numpy":
            self._inkomst_flora_numpy()
        else:
            self._inkomst_flora_numba()
        self._rotternas_vecka_efter()

    def _rotdjup_vid_sadd(self, slots) -> None:
        """
        Sådda plantor börjar med rotdjupet vid sitt mål ur skottets höjd (0515):
        de står där som om de vuxit upp. Groddplantor ur fröbanken och
        spridningen börjar på noll (`OrganismStore`).
        """
        st = self.store
        slots = np.asarray(slots, dtype=np.int64)
        if slots.size == 0:
            return
        m = st.mass[slots].astype(np.float64)
        root = np.minimum(m, st.flora_root_mass[slots].astype(np.float64))
        H = skott_hojd(np.maximum(0.0, m - root), st.structure[slots].astype(np.float64))
        mal = _ph.rotdjup_mal(H)
        zr = getattr(self.world, "rotzonens_djup_m", None)
        if zr is not None:
            c = st.cell_idx[slots].astype(np.int64)
            mal = np.minimum(mal, np.where(c >= 0, zr[np.maximum(c, 0)], 0.0))
        st.flora_rotdjup[slots] = mal.astype(np.float32)

    def _rotternas_vecka_fore(self) -> None:
        """
        Rötterna före inkomstpasset (0515, docs/vaxternas-livscykel.md 10.12
        punkt 2 och 5):
        - rotdjupet växer mot målet ur skottets höjd med
          `ROTDJUP_TAKT_M_DYGN`, högst till rotzonens botten, och minskar
          aldrig;
        - vattnets kol per planta: plantans egen normerade transpiration
          sedan förra passet, summerad över lagren av markpasset i
          `world.rot_tr` (0539; före 0539 cellens per lager gånger plantans
          andel). En planta som inte fanns i förra passets utdrag har inte
          transpirerat.
        Båda vägarna läser `_w_kol`.
        """
        self._w_kol = None
        store, world = self.store, self.world
        fl = self._flora_slots(rebuild=True)
        if fl.size == 0:
            return
        cells = store.cell_idx[fl].astype(np.int64, copy=False)
        ok = cells >= 0
        m = store.mass[fl].astype(np.float64, copy=False)
        root = np.minimum(m, store.flora_root_mass[fl].astype(np.float64, copy=False))
        struct = store.structure[fl].astype(np.float64, copy=False)
        H = skott_hojd(np.maximum(0.0, m - root), struct)
        zr = getattr(world, "rotzonens_djup_m", None)
        mal = _ph.rotdjup_mal(H)
        if zr is not None:
            mal = np.minimum(mal, np.where(ok, zr[np.where(ok, cells, 0)], 0.0))
        dygn = self._dt_flora_inkomst() / float(DYGN)
        D = store.flora_rotdjup[fl].astype(np.float64)
        ny = np.maximum(D, np.minimum(mal, D + _ph.ROTDJUP_TAKT_M_DYGN * dygn))
        store.flora_rotdjup[fl] = ny.astype(np.float32)

        tr_v = self._tr_norm_vecka
        if tr_v is None or self._water_per_kg_effective() <= 0.0:
            return
        w_kol = np.zeros(fl.size, dtype=np.float64)
        ra = self._rot_andel
        if ra is not None:
            slots_f, ids_f, andel_f = ra
            pos = np.full(max(int(store.capacity), int(slots_f.max()) + 1 if slots_f.size else 0), -1,
                          dtype=np.int64)
            pos[slots_f] = np.arange(slots_f.size)
            jx = pos[fl]
            same = (jx >= 0) & ok
            same[same] = ids_f[jx[same]] == store.id[fl[same]]
            if np.any(same):
                w_kol[same] = world.rot_tr[jx[same]].sum(axis=1)
        self._w_kol = w_kol * self._kol_per_tr_norm() * (1.0 - 1e-12)

    def _rotternas_vecka_efter(self) -> None:
        """
        Rötterna efter inkomstpasset (0515): plantans rotandel per lager ur
        rotdjupet (Gale & Grigal, `phenotype.rotprofil`) gånger dess andel av
        cellens ljus, `eff`, som är dess andel av bladens transpiration (3.7).
        Cellens rotvikt per lager skrivs till världen för markpasset (Feddes
        per lager), och plantans andel av varje lager sparas till nästa pass.

        Sedan 0539 lämnas också ett utdrag per planta till markpasset
        (`World.satt_rotternas_utdrag`), sorterat efter cell: andelen och
        Gardners ledningstal `G_jk = 2π L_jk / ln(r_s,k / r_r)` per lager
        (docs/vaxternas-livscykel.md 10.12, beslut 12 (a) och byggets tal i
        0535):
        - L_jk är plantans finrotslängd gånger rotandelen i lagret
          (`phenotype.finrotslangd_m`);
        - r_s,k = (π L_v,k)^−½ ur cellens samlade rotlängd i lagret delad
          med lagrets volym, cellens yta gånger lagrets tjocklek (Sperry
          m.fl. 1998 ekv. 8, refs/sperry-1998.pdf);
        - r_r är finrotens radie (`phenotype.rotradie_m`).
        `ln(r_s/r_r)` hålls över ln 2. Det är ett numeriskt skydd: r_s når 2 r_r
        först när L_v = 1/(4π r_r²), 950 km/m³ för träd och 6 600 km/m³ för
        gräs, och 90:e percentilen per lager var högst 29 km/m³ i 0537.
        Bara plantor med cell och ljusandel kommer med; de andra hade andelen
        noll förut och transpirerade inte.
        """
        world, store = self.world, self.store
        rv = getattr(world, "rotvikt", None)
        if rv is None:
            return
        # Vattensignalen ur det gamla utdraget till plantorna, innan det
        # ersätts (B2, 0559).
        self._vattensignalen_till_plantorna()
        rv[...] = 0.0
        fl = self._flora_slots(rebuild=True)
        eff = self._eff_vecka
        if fl.size == 0 or eff is None:
            self._rot_andel = None
            self._rot_poster = None
            world.satt_rotternas_utdrag(np.zeros(rv.shape[1] + 1, dtype=np.int64),
                                        np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                                        np.zeros((0, rv.shape[0])), np.zeros((0, rv.shape[0])), 0)
            return
        n_cells = rv.shape[1]
        cells = store.cell_idx[fl].astype(np.int64, copy=False)
        ok = (cells >= 0) & (eff > 0.0)
        frac = _ph.rotprofil(store.flora_rotdjup[fl], world.lagergranser_m)
        w = frac * np.where(ok, eff, 0.0)[:, None]
        c = np.where(ok, cells, 0)
        E = np.bincount(c, weights=np.where(ok, eff, 0.0), minlength=n_cells)[:n_cells]
        andel = np.zeros_like(w)
        for k in range(rv.shape[0]):
            S = np.bincount(c, weights=w[:, k], minlength=n_cells)[:n_cells]
            rv[k] = np.where(E > 0.0, S / np.where(E > 0.0, E, 1.0), 0.0)
            andel[:, k] = np.where(ok & (S[c] > 0.0), w[:, k] / np.where(S[c] > 0.0, S[c], 1.0), 0.0)

        # Utdraget till markpasset (0539), med plantorna sorterade efter
        # cell; sedan 0540 en post per planta och cell där den har rötter.
        sel = np.flatnonzero(ok)
        o = sel[np.argsort(cells[sel], kind="stable")]
        c_o = cells[o]
        n_p = o.size
        m = store.mass[fl[o]].astype(np.float64)
        rm = np.minimum(m, store.flora_root_mass[fl[o]].astype(np.float64))
        s_o = store.structure[fl[o]].astype(np.float64)
        Lj = _ph.finrotslangd_m(rm, s_o)[:, None] * frac[o]
        rr = _ph.rotradie_m(s_o)
        andel_o = andel[o]

        # Rötterna i sidled (0540): andelen av plantans rotlängd bortom varje
        # kant, och posterna per planta och cell.
        H = skott_hojd(np.maximum(0.0, m - rm), s_o)
        f_kant, granne = self._rotternas_sidled(fl[o], c_o, _ph.rotternas_radie_m(H))
        f_egen = 1.0 - f_kant.sum(axis=1)
        ut = f_kant > 0.0
        e_planta = np.concatenate([np.arange(n_p, dtype=np.int64),
                                   np.broadcast_to(np.arange(n_p)[:, None], ut.shape)[ut]])
        e_cell = np.concatenate([c_o, granne[ut].astype(np.int64)])
        e_f = np.concatenate([f_egen, f_kant[ut]])
        eo = np.lexsort((e_planta, e_cell))
        e_planta, e_cell, e_f = e_planta[eo], e_cell[eo], e_f[eo]
        e_L = Lj[e_planta] * e_f[:, None]

        cell_m2 = float(_ph.LENGTH_UNIT_M) ** 2
        tjock = world.lagrens_tjocklek_j[world.jord_id[e_cell]]       # [post, lager]
        Lc = np.empty((rv.shape[0], n_cells))
        for k in range(rv.shape[0]):
            Lc[k] = np.bincount(e_cell, weights=e_L[:, k], minlength=n_cells)[:n_cells]
        Lv = Lc.T[e_cell] / (cell_m2 * tjock)                          # m/m³
        har = e_L > 0.0
        lnq = np.full_like(e_L, 1.0)
        lnq[har] = np.log((np.pi * Lv[har]) ** -0.5
                          / np.broadcast_to(rr[e_planta][:, None], e_L.shape)[har])
        lnq = np.maximum(lnq, math.log(2.0))
        G = np.where(har, 2.0 * np.pi * e_L / lnq, 0.0)
        start = np.zeros(n_cells + 1, dtype=np.int64)
        np.cumsum(np.bincount(e_cell, minlength=n_cells)[:n_cells], out=start[1:])
        world.satt_rotternas_utdrag(start, e_planta, c_o[e_planta],
                                    andel_o[e_planta] * e_f[:, None], G, n_p)
        self._rot_andel = (fl[o].copy(), store.id[fl[o]].copy(), andel_o)
        world.satt_vattensignalen(store.flora_torr[fl[o]], store.flora_blom_torrgrans[fl[o]])
        # Posternas planta, cell och andel av plantans rotlängd (0552), i
        # utdragets ordning, för näringens upptag i nästa inkomstpass.
        self._rot_poster = (e_planta, e_cell, e_f)

    def _vattensignalen_till_plantorna(self) -> None:
        """
        Blomningens vattensignal ur världen till plantorna (B2, 0559): läget
        `torr` och släppen sedan förra fällningen, ur utdragets rader
        (`World._vattensignalen`) till `flora_torr` och `flora_slapp`.
        Släppen nollställs i världen. Rader vars planta dött eller vars plats
        återanvänts hoppas över (id).
        """
        ra = self._rot_andel
        w, st = self.world, self.store
        rs = getattr(w, "rot_slapp", None)
        if ra is None or rs is None or rs.shape[0] != ra[0].shape[0] or rs.shape[0] == 0:
            return
        slots, ids = ra[0], ra[1]
        ok = st.alive[slots] & (st.id[slots] == ids)
        s = slots[ok]
        st.flora_torr[s] = w.rot_torr[ok]
        st.flora_slapp[s] += rs[ok]
        rs[:] = 0

    def _naringens_tillgang(self, fl, cells, holds, dt):
        """
        Näringen plantorna kan ta under passet (0552, beslut 14,
        docs/vaxternas-livscykel.md 3.4 och 10.12). En rad per planta och
        cell där den har rötter: förra utdragets poster för plantor som finns
        kvar (rötterna i sidled, 0540), annars hela rotlängden i den egna
        cellen. Två delar per rad, i kg:
        - **Diffusionen** till cellens rötter som nollsänkor (de Willigen &
          van Noordwijk 1987): cellens pool avtar med takten
          `k = D / (R₀² Θβ G(ρ,0))` (`jordar.nollsankans_takt`), så att
          cellen under passet kan ge `(1 − exp(−k Δt)) · pool`. L_v är
          cellens finrotslängd (`phenotype.finrotslangd_m`, plantornas
          aktuella rötter) delad med rotzonens volym, och R₀ den
          längdvägda rotradien. Plantan får sin andel av rotlängden.
        - **Massflödet** (Fisher m.fl. 2010 ekv. 2a): vattnet posten tagit
          sedan utdraget (`world.rot_wp`, mm) gånger poolens koncentration,
          pool / markvattnet, där markvattnet är `soil_water` plus vattnet
          under vissningsgränsen.
        Blir cellens summa av de två andelarna över 1 skalas de ned, så att
        poolen aldrig överdras. Returnerar `(rad_planta, rad_cell, diff,
        mf)`; `rad_planta` är index i `fl`.
        """
        world, store = self.world, self.store
        n_cells = int(world.nutrient.shape[0])
        nf = fl.size
        m = store.mass[fl].astype(np.float64, copy=False)
        rm = np.minimum(m, store.flora_root_mass[fl].astype(np.float64, copy=False))
        s = store.structure[fl].astype(np.float64, copy=False)
        Lp = np.where(holds, _ph.finrotslangd_m(rm, s), 0.0)
        r0_cm = _ph.rotradie_m(s) * 100.0

        rp = np.zeros(0, dtype=np.int64)
        rc = np.zeros(0, dtype=np.int64)
        rf = np.zeros(0, dtype=np.float64)
        rw = np.zeros(0, dtype=np.float64)
        ra = self._rot_andel
        po = getattr(self, "_rot_poster", None)
        if ra is not None and po is not None and po[0].size:
            slots_f, ids_f, _ = ra
            e_pl, e_c, e_f = po
            sl_e = slots_f[e_pl]
            pos = np.full(max(int(store.capacity), int(sl_e.max()) + 1, int(fl.max()) + 1), -1,
                          dtype=np.int64)
            pos[fl] = np.arange(nf)
            i_e = pos[sl_e]
            ok = (i_e >= 0) & (store.id[sl_e] == ids_f[e_pl])
            ok[ok] = holds[i_e[ok]]
            rp, rc, rf = i_e[ok], e_c[ok].astype(np.int64), e_f[ok]
            wp = getattr(world, "rot_wp", None)
            rw = wp[ok] if wp is not None and wp.shape[0] == ok.shape[0] else np.zeros(rp.size)
        tackt = np.zeros(nf, dtype=bool)
        tackt[rp] = True
        ny = np.flatnonzero(holds & ~tackt)
        rp = np.concatenate([rp, ny])
        rc = np.concatenate([rc, cells[ny]])
        rf = np.concatenate([rf, np.ones(ny.size)])
        rw = np.concatenate([rw, np.zeros(ny.size)])

        rL = Lp[rp] * rf
        Lc = np.bincount(rc, weights=rL, minlength=n_cells)[:n_cells]
        Rc = np.bincount(rc, weights=rL * r0_cm[rp], minlength=n_cells)[:n_cells]
        zr = world.lagrens_tjocklek_j[world.jord_id].sum(axis=1)
        cell_m2 = float(_ph.LENGTH_UNIT_M) ** 2
        k = np.zeros(n_cells)
        har = Lc > 0.0
        # L_v i cm/cm³: m/m³ gånger 1e-4.
        k[har] = _jordar.nollsankans_takt(Lc[har] / (cell_m2 * zr[har]) * 1e-4,
                                          Rc[har] / Lc[har])
        f_diff = -np.expm1(-k * (float(dt) / float(DYGN)))
        S = world.soil_water + world.vatten_under_vissning_j[world.jord_id]
        Wc = np.bincount(rc, weights=rw, minlength=n_cells)[:n_cells]
        f_mf = np.where(S > 0.0, Wc / np.where(S > 0.0, S, 1.0), 0.0)
        F = f_diff + f_mf
        skala = np.where(F > 1.0, 1.0 / np.where(F > 1.0, F, 1.0), 1.0) * (1.0 - 1e-12)
        pool = world.nutrient
        diff = (np.where(Lc[rc] > 0.0, rL / np.where(Lc[rc] > 0.0, Lc[rc], 1.0), 0.0)
                * f_diff[rc] * skala[rc] * pool[rc])
        mf = (np.where(S[rc] > 0.0, rw / np.where(S[rc] > 0.0, S[rc], 1.0), 0.0)
              * skala[rc] * pool[rc])
        return rp, rc, diff, mf

    def _naringens_upptag(self, fl, cells, holds, gate, head, dt):
        """
        Plantornas näringsupptag i passet (0552, beslut 14): det minsta av
        tillgången ur `_naringens_tillgang` gånger temperaturgrinden och
        behovet `head`. Grinden står kvar från rotareans tak (3.4) och
        verkar nu på hela tillgången. Dras ur cellernas pool i proportion
        till raderna. Returnerar upptaget per planta i `fl`-ordning. Båda
        inkomstvägarna anropar den.
        """
        world = self.world
        n_cells = int(world.nutrient.shape[0])
        rp, rc, diff, mf = self._naringens_tillgang(fl, cells, holds, dt)
        amt = diff + mf
        access = np.bincount(rp, weights=amt, minlength=fl.size)[:fl.size]
        take = np.where(holds & (gate > 1e-6),
                        np.minimum(gate * access, np.maximum(head, 0.0)), 0.0)
        if np.any(take > 0.0):
            fr = np.zeros(fl.size, dtype=np.float64)
            ok = access > 0.0
            fr[ok] = np.minimum(1.0, take[ok] / access[ok])
            world.nutrient -= np.bincount(rc, weights=fr[rp] * amt, minlength=n_cells)[:n_cells]
        return take

    # Provpunkter per planta i ett hörn (0540): andelen räknas ned till 1/256.
    SIDLED_PUNKTER = 256

    def _rotternas_sidled(self, slots, cells, radie_m):
        """
        Rötterna i sidled (0540, docs/vaxternas-livscykel.md 10.12, tal 1 i
        0535): plantans verksamma rotzon är en skiva med radien R kring dess
        plats, och den del som ligger bortom en kant hör till grannen bakom
        kanten. Andelen bortom kanten är cirkelsegmentets area delad med
        skivans, `(R² acos(x/R) − x √(R² − x²)) / (π R²)`, där x är plantans
        avstånd till kanten. Kanten mot en granne ligger mitt emellan de två
        cellmitterna och vinkelrätt mot linjen mellan dem.

        Vid ett hörn, där skivan når över två kanter, räknas två segment
        överlappet två gånger: en planta i hörnet fick 0,5 + 0,49 i stället
        för en tredjedel till var och en av cellerna (mätt i 0540). Där
        räknas andelarna i stället med provpunkter: sexhörningarna är
        Voronoiceller kring cellmitterna, så varje punkt hör till den
        närmaste av den egna mitten och grannarnas. Punkterna ligger jämnt
        över skivan i en solrosspiral, `SIDLED_PUNKTER` stycken, och andelen
        är räknad ned till 1/256.

        Grannar utanför regionen eller i havet får ingen del; den stannar i
        den egna cellen. Returnerar `(f, granne)`, båda `[planta, 6]`, med
        f = 0 där ingen del går över.
        """
        g = self.grid
        cx, cy, _ = self._cellmitter()
        R = np.asarray(radie_m, dtype=np.float64) / float(_ph.LENGTH_UNIT_M)
        nb = g.neighbor_idx[cells].astype(np.int64)
        n_c = cx.size
        giltig = g.neighbor_mask[cells] & (nb >= 0) & (nb < n_c)
        sea = getattr(getattr(self.world, "drainage", None), "sea", None)
        nbc = np.where(giltig, nb, 0)
        if sea is not None:
            giltig &= ~np.asarray(sea, dtype=bool)[nbc]
        ux = cx[nbc] - cx[cells][:, None]
        uy = cy[nbc] - cy[cells][:, None]
        d = np.hypot(ux, uy)
        giltig &= (d > 0.0) & (d < 1.5 * float(g.COL_SPACING))
        d = np.where(giltig, d, 1.0)
        px = self.store.pos_x[slots].astype(np.float64) - cx[cells]
        py = self.store.pos_y[slots].astype(np.float64) - cy[cells]
        x = 0.5 * d - (px[:, None] * ux + py[:, None] * uy) / d
        Rb = np.broadcast_to(R[:, None], x.shape)
        inne = giltig & (x < Rb) & (Rb > 0.0)
        f = np.zeros_like(x)
        xi = np.maximum(x[inne], -Rb[inne])
        ri = Rb[inne]
        f[inne] = (ri * ri * np.arccos(xi / ri) - xi * np.sqrt(np.maximum(ri * ri - xi * xi, 0.0))) \
            / (np.pi * ri * ri)
        # Hörnen: provpunkter till närmaste mitt.
        h = np.flatnonzero((x < Rb).sum(axis=1) >= 2)
        if h.size:
            N = self.SIDLED_PUNKTER
            k = np.arange(N, dtype=np.float64)
            rad = np.sqrt((k + 0.5) / N)
            vink = k * (math.pi * (3.0 - math.sqrt(5.0)))
            qx = px[h, None] + R[h, None] * (rad * np.cos(vink))[None, :]   # [hörn, punkt]
            qy = py[h, None] + R[h, None] * (rad * np.sin(vink))[None, :]
            d2 = np.empty((h.size, 7, N))
            d2[:, 0] = qx * qx + qy * qy
            for j in range(6):
                d2[:, j + 1] = (qx - ux[h, j, None]) ** 2 + (qy - uy[h, j, None]) ** 2
                d2[~giltig[h, j], j + 1] = np.inf
            narm = np.argmin(d2, axis=1)
            for j in range(6):
                f[h, j] = (narm == j + 1).sum(axis=1) / N
        return f, nb

    def _transpirationens_vecka(self) -> None:
        """
        Cellens normerade transpiration sedan förra inkomstpasset, Σ Tr/ET₀ i
        dygn (0511, docs/vaxternas-livscykel.md 10.12 steg 1). Markpasset
        drar transpirationen varje pass och summerar; här läses skillnaden
        mot förra läsningen, som fröbanken läser groningens summor. Läses en
        gång per inkomstpass, före vägvalet, så att båda vägarna ser samma tal.
        """
        summa = getattr(self.world, "transpiration_norm", None)
        if summa is None:
            self._tr_norm_vecka = None
            return
        if self._tr_norm_forra is None or self._tr_norm_forra.shape != summa.shape:
            self._tr_norm_forra = np.zeros_like(summa)
        self._tr_norm_vecka = summa - self._tr_norm_forra
        self._tr_norm_forra[...] = summa

    def _kol_per_tr_norm(self) -> float:
        """
        Kg torrsubstans per cell och dygn normerad transpiration (0511):
        AquaCrops `B = WP* · Σ Tr/ET₀` (refs/steduto-2012.pdf, ekv. 5), med
        WP* i g/m² omräknat till kg över cellens yta. Samma pris som
        `_water_per_kg_effective`, men räknat med varje dygns ET₀ i stället
        för inkomstpassets.
        """
        cell_m2 = float(_ph.LENGTH_UNIT_M) ** 2
        return float(self.WP.vattenproduktivitet_g_m2) / 1000.0 * cell_m2

    def _tillvaxt_flora_numba(self) -> tuple[float, float, float]:
        """
        Tillväxtpasset som skal, kärna och efterspel.

        Skalet plockar ut slots, kärnan i `flora_growth.py` räknar per
        planta, och efterspelet deponerar till detritus och skriver tillbaka.
        `world.excrete_cells()` skjuts till efterspelet; det är säkert
        eftersom passet aldrig läser `detritus`, bara `nutrient`, som kärnan
        muterar på plats i den ordning numpy-vägen gör det.

        Returnerar (producerad kg, använd näring kg, död massa kg).
        """
        dt = self._dt_flora()
        BK = float(self.WP.B_K)
        if BK <= 0.0 or dt <= 0.0:
            return 0.0, 0.0, 0.0

        fl = self._flora_slots(rebuild=True)
        if fl.size == 0:
            return 0.0, 0.0, 0.0

        world = self.world
        store = self.store
        n = int(fl.size)

        cells = store.cell_idx[fl].astype(np.int64, copy=False)
        struct32 = store.structure[fl]
        draws = self.rng.random(n)
        # Skottets del av förnafallet, ur massan före kärnan och med samma
        # uttryck som numpy-vägen, för de stående döda (0361).
        m_fore = store.mass[fl].astype(np.float64)
        st_fore = struct32.astype(np.float64)
        sh0_fore = np.maximum(0.0, m_fore - store.flora_root_mass[fl].astype(np.float64))
        sw_fore = np.minimum(m_fore, flora_turnover_rate(st_fore) * dt * m_fore)
        sh_fall = np.where(m_fore > 0.0, sw_fore * sh0_fore / np.maximum(m_fore, 1e-300), 0.0)

        shed_out = np.empty(n, dtype=np.float64)
        dying_out = np.zeros(n, dtype=np.uint8)
        dm_out = np.empty(n, dtype=np.float64)
        grow_out = np.zeros(n, dtype=np.uint8)
        # Det bladunderskott förnafallet tar, per planta (0261, 0262).
        dshed_out = np.zeros(n, dtype=np.float64)
        # Det kväve plantan återtog vid förnafallet (0291).
        resorb_out = np.zeros(n, dtype=np.float64)
        # Vävnad som andades bort i kolskulden (0294, 0385).
        svalt_out = np.zeros(n, dtype=np.float64)

        (shed_total, n_age, n_starve, produced, taken, died,
         n_grow, n_kol) = flora_growth.tillvaxt_kernel(
            fl,
            store.mass, store.structure, store.flora_adult_mass,
            store.flora_root_mass, store.flora_leaf_deficit,
            store.flora_seed_mass, store.energy,
            store.flora_repro_alloc, store.repro_capacity, store.flora_root_alloc,
            store.flora_reserve, store.flora_repro_pool,
            store.flora_carbon_pool, store.flora_lifespan, store.flora_kol,
            cells, draws, self._rot_klimat(cells),
            world.nutrient,
            dt,
            float(self.PP.flora_min_mass_frac) * BK,
            float(self.PP.flora_seedling_floor),
            self._fro_tak(),
            float(self.WP.E_labile_J_per_kg),
            float(self.PP.flora_root_dieback),
            float(self.PP.flora_kvave_atertagning),
            float(self.WP.kolforrad_tak),
            shed_out, dying_out, dm_out, grow_out, dshed_out, resorb_out, svalt_out,
        )
        self._last_flora_svalt = float(svalt_out.sum())

        # Förnafallet först, kadavret sedan: strukturandelen blandas massviktat
        # per cell, och ordningen mellan de två deponeringarna följer med.
        D_new_k = store.flora_leaf_deficit[fl].astype(np.float64)
        self._forna_och_staende_dod(fl, cells, shed_out, dshed_out, resorb_out, sh_fall, st_fore)
        self._last_flora_shed = float(shed_total)
        self._last_flora_died_age = int(n_age)
        self._last_flora_died_starve = int(n_starve)

        dyi = np.flatnonzero(dying_out)
        if dyi.size:
            m_dy = store.mass[fl[dyi]].astype(np.float64)
            world.excrete_cells(
                cells[dyi], m_dy,
                struct32[dyi].astype(np.float64)
                + np.where(m_dy > 0.0, D_new_k[dyi] / np.maximum(m_dy, 1e-300), 0.0),
            )
            self._staende_dod_faller(fl[dyi])
            for slot in fl[dyi]:
                # Reserven, poolen och förrådet är redan återförda eller
                # nollade av kärnan. Här återstår bokföringen i store:n.
                self._release_flora_slot(int(slot), return_nutrient=False)

        self._satt_begransning(int(n_grow), int(n_kol))
        self._skugga_produktion += float(produced)

        if produced > 0.0 or died > 0.0 or shed_total > 0.0:
            self._flora_summary_cache = None

        return float(produced), float(taken), float(died)

    def _inkomst_flora_numba(self) -> None:
        """
        Inkomstpasset som skal och kärna. `world.temperature_of_cells()` hissas
        hit, eftersom kärnan inte får göra världsanrop.
        """
        dt = self._dt_flora_inkomst()
        BK = float(self.WP.B_K)
        if BK <= 0.0 or dt <= 0.0:
            self.store.clear_flora_claims()
            return

        fl = self._flora_slots(rebuild=True)
        if fl.size == 0:
            self.store.clear_flora_claims()
            return

        world = self.world
        store = self.store
        n_cells = int(world.nutrient.shape[0])
        cells = store.cell_idx[fl].astype(np.int64, copy=False)
        temp = world.temperature_of_cells(cells).astype(np.float64, copy=False)
        claimed, lam, cellacc = self._flora_cell_buffers(n_cells)

        # Näringen (0552, beslut 14) räknas i skalet med samma funktion som
        # numpy-vägen, och kärnan får upptaget per planta.
        m = store.mass[fl].astype(np.float64, copy=False)
        m_adult = np.maximum(1e-12, store.flora_adult_mass[fl].astype(np.float64, copy=False))
        cost = nutrient_content_array(store.structure[fl].astype(np.float64, copy=False))
        holds = (cells >= 0) & (m > 0.0)
        Twid = np.maximum(1e-6, store.flora_temp_width[fl].astype(np.float64, copy=False))
        gate = np.exp(-0.5 * ((temp - store.flora_temp_opt[fl].astype(np.float64, copy=False))
                              / Twid) ** 2)
        head = np.maximum(0.0, (m_adult - m) * cost
                          - store.flora_reserve[fl].astype(np.float64, copy=False))
        take_in = self._naringens_upptag(fl, cells, holds, gate, head, dt)

        skott_ln_h, skott_s, skott_ln_m = skott_tabell()
        w_kol = self._w_kol
        if w_kol is None:
            w_per_kg = 0.0
            w_kol = np.zeros(fl.size, dtype=np.float64)
        else:
            w_per_kg = 1.0
        (n_pos, n_vatten,
         row_plant, row_cell, row_share, k_leaf, k_height, k_eff) = flora_growth.inkomst_kernel(
            fl,
            store.mass, store.structure, store.flora_adult_mass,
            store.flora_root_mass, store.flora_leaf_deficit,
            store.flora_temp_opt, store.flora_temp_width,
            take_in, store.flora_repro_alloc, store.repro_capacity,
            store.flora_reserve, store.flora_repro_pool, store.flora_kol,
            cells, temp,
            world.nutrient, self.grid.neighbor_idx_spegel, w_kol,
            dt, BK,
            float(self.WP.root_area_per_kg),
            float(self.WP.leaf_area_per_kg),
            float(self.WP.light_extinction),
            self._ljus_full_cell(dt),
            w_per_kg,
            float(self.WP.rm_blad_20) * float(dt) / float(DYGN),
            float(self.WP.rm_rot_20) * float(dt) / float(DYGN),
            float(self.WP.rm_rot_q10),
            1.0 / (1.0 + float(self.WP.tillvaxtresp_andel)),
            float(self.WP.kolforrad_tak),
            claimed, lam, cellacc,
            skott_s, skott_ln_h, skott_ln_m,
        )
        self._eff_vecka = k_eff
        if row_plant.size == 0:
            store.clear_flora_claims()
            return
        # Krontaket som siktlinjen ser (0375): samma blad och höjd som ljuset.
        _v = (k_leaf > 0.0) & (cells >= 0)
        self._kron = (cells[_v], k_leaf[_v], k_height[_v])

        store.set_flora_claims(claimed, fl[row_plant], row_cell, row_share)
        self._flora_n_pos += int(n_pos)
        self._flora_n_vatten += int(n_vatten)
        self._skugga_monteith(lam, 0.0, dt)
        self._skriv_bladtackning(lam)

    def _forna_och_staende_dod(self, fl, cells, shed, d_rem, resorb, sh_fall, struct) -> None:
        """
        Förnafallet delat mellan förnan och de stående döda (0361).

        `shed` är allt plantan fällde i tickens förnafall (rot, skott, rotens
        återgång och float32-rundningen), `d_rem` det bladunderskott som följde
        med, `resorb` det kväve plantan återtog ur bladen, och `sh_fall`
        skottets del av det proportionella förnafallet. Skottets del står kvar
        som döda blad och strån: dess struktur är `s · x + d_rem`, eftersom
        underskottet är blad som saknas, och dess kväve `x · nc(s_x) − resorb`.
        Resten är rot och går till förnan som förut, tillsammans med andelen
        `flora_dod_fall · dt` av det som redan stod dött. Summan av kvävet är
        densamma som när allt gick till förnan, eftersom nc är linjär i s.
        Båda vägarna anropar den med samma tal, så de ger samma resultat.
        """
        store, world = self.store, self.world
        dt = self._dt_flora()
        x = np.where(shed > 0.0, np.minimum(sh_fall, shed), 0.0)
        s_x = np.minimum(1.0, struct + np.where(x > 0.0, d_rem / np.maximum(x, 1e-300), 0.0))
        n_x = np.maximum(0.0, x * nutrient_content_array(s_x) - resorb)
        r = np.maximum(0.0, shed - x)
        f = min(1.0, float(self.PP.flora_dod_fall) * dt)
        d0 = store.flora_dod[fl]
        ds0 = store.flora_dod_struktur[fl]
        dn0 = store.flora_dod_n[fl]
        fall, fall_s, fall_n = d0 * f, ds0 * f, dn0 * f
        store.flora_dod[fl] = d0 - fall + x
        store.flora_dod_struktur[fl] = ds0 - fall_s + x * s_x
        store.flora_dod_n[fl] = dn0 - fall_n + n_x
        ut = r + fall
        s_ut = np.where(ut > 0.0, (r * struct + fall_s) / np.maximum(ut, 1e-300), 0.0)
        world.excrete_cells(cells, ut, s_ut, r * nutrient_content_array(struct) + fall_n)

    def _staende_dod_faller(self, slots, uppskjut: list | None = None) -> None:
        """
        De stående döda faller till förnan när plantan dör (0361).

        Med `uppskjut` läggs skrivningen till förnan i listan i stället för att
        göras, och anroparen gör den senare i rätt ordning (betet över alla
        djur, 0431).
        """
        store = self.store
        slots = np.asarray(slots, dtype=np.int64)
        d = store.flora_dod[slots]
        har = d > 0.0
        if np.any(har):
            sl = slots[har]
            args = (store.cell_idx[sl].astype(np.int64), d[har],
                    np.minimum(1.0, store.flora_dod_struktur[sl] / d[har]),
                    store.flora_dod_n[sl])
            if uppskjut is None:
                self.world.excrete_cells(*args)
            else:
                uppskjut.append((self.world.excrete_cells, args))
        store.flora_dod[slots] = 0.0
        store.flora_dod_struktur[slots] = 0.0
        store.flora_dod_n[slots] = 0.0

    def _release_flora_slot(self, slot: int, return_nutrient: bool = True,
                            uppskjut: list | None = None) -> None:
        """
        Avregistrera en floraindivid och frigör dess slot.

        Reserven och reproduktionspoolen är löst näring i plantans vävnader och
        återförs till cellen. Utan det försvinner de ur balansen, och sedan
        reserven finns är det den vanligaste vägen ut ur systemet.

        `return_nutrient=False` när återföringen redan skett på annat håll.
        Tillväxtkärnan gör den inuti passet, före anspråksberäkningen, eftersom
        det är där numpy-vägen gör den — näringen ska hinna bli tillgänglig för
        grannarna samma tick.

        Med `uppskjut` läggs återföringen i listan i stället för att göras,
        som i `_staende_dod_faller` (0431).
        """
        s = int(slot)
        # Bundna frön (P13 B1) dör med modern och blir förna i hennes cell,
        # med fröets strukturandel; deras näring är redan dragen ur poolen.
        nb = int(self.store.flora_bundna[s])
        if nb > 0:
            cell_b = int(self.store.cell_idx[s])
            if cell_b >= 0:
                args = (np.array([cell_b], dtype=np.int64),
                        np.array([nb * max(1e-9, float(self.store.flora_seed_mass[s]))]),
                        np.array([SEED_STRUCTURE], dtype=np.float64))
                if uppskjut is None:
                    self.world.excrete_cells(*args)
                else:
                    uppskjut.append((self.world.excrete_cells, args))
            self.store.flora_bundna[s] = 0
        if return_nutrient:
            held = (float(self.store.flora_reserve[s])
                    + float(self.store.flora_repro_pool[s]))
            cell = int(self.store.cell_idx[s])
            if held > 0.0 and cell >= 0:
                if uppskjut is None:
                    self.world.add_nutrient(cell, held)
                else:
                    uppskjut.append((self.world.add_nutrient, (cell, held)))
        self.store.flora_reserve[s] = 0.0
        self.store.flora_repro_pool[s] = 0.0
        # Kolpoolen och kolförrådet är inte näring och har ingen ledger att
        # återföras till.
        self.store.flora_carbon_pool[s] = 0.0
        self.store.flora_kol[s] = 0.0
        # De stående döda har redan fallit (`_staende_dod_faller`).
        self.store.flora_dod[s] = 0.0
        self.store.flora_dod_struktur[s] = 0.0
        self.store.flora_dod_n[s] = 0.0
        self.store.alive[s] = False
        self.store.mass[s] = np.float32(0.0)
        self.store.energy[s] = np.float32(0.0)
        self.store.release_slot(s)

    def _dispersal_system_flora(self) -> tuple[int, float]:
        """
        Fröproduktion, spridning och etablering.

        Tre saker byter form här. **Propagulmassan** är en egen absolut axel i
        stället för tio procent av moderns vuxenmassa — den gamla regeln gav ett
        träd på 44 kg ett frö på 4,4, och var dessutom skalfri, så att en mindre
        planta nådde sin egen tröskel snabbare och fröet krympte med henne.
        Storleksaxeln kunde bara falla.

        **Antalet** följer av poolen dividerad med propagulmassan, så "många små
        eller få stora" blir ett val i stället för en konstant.

        **Etableringen** är en Hillfunktion med exponent två på fröets förråd.
        Formen är inte fri: fitness går som f(m)/m, och en vanlig mättande
        funktion har inget inre optimum — då vinner alltid det minsta fröet.
        Halvmättnaden växer med målcellens anspråkade area, så stort frö vinner
        där det är trångt och många små där det är öppet. Utan den kopplingen
        konvergerar axeln i stället för att differentiera.

        Utfallet dras **innan** sloten allokeras. Frön som inte etablerar sig
        blir detritus i sin målcell — fröregn föder marken — och antalet slots
        får ett tak utan att antalet frön behöver begränsas.

        Avståndet dras ur en tungsvansad kärna i kontinuerligt rum och slås upp
        med `grid.cell_of_many()`. O(1) per frö, vektoriserbart och
        geometriagnostiskt. Det ersätter en BFS per händelse över en skiva med
        två diskreta radier.

        Returnerar (antal etableringar, totalt utspridd massa i kg).
        """
        dt = self._dt_flora()
        BK = float(self.WP.B_K)

        # Nollställs varje anrop, till skillnad från de äldre `_last_`-fälten:
        # ett tick utan frön ska läsas som noll frön, inte som förra tickens.
        self._last_flora_seed_crowd_p10 = 0.0
        self._last_flora_seed_crowd_med = 0.0
        self._last_flora_seed_crowd_p90 = 0.0
        self._last_flora_est_seed_mass = 0.0

        if BK <= 0.0 or dt <= 0.0:
            return 0, 0.0

        store = self.store
        grid = self.grid
        fl = self._flora_slots()
        if fl.size == 0:
            return 0, 0.0

        # Grindarna och trängseln gäller hela floran; resten av passet bara de
        # fåtal mödrar som sår. Med numba görs helsvepen i en kärna var (0208),
        # annars i numpy-vägen nedan — resultaten är desamma.
        seed_nut_per_kg = nutrient_content(SEED_STRUCTURE)
        if flora_growth.HAVE_NUMBA:
            chosen, gates = flora_growth.dispersal_gates(
                fl, store.alive, store.mass, store.flora_adult_mass,
                store.flora_seed_mass, store.flora_maturity,
                store.flora_repro_pool, store.flora_carbon_pool,
                float(seed_nut_per_kg), float(FLORA_REPRO_MASS_MULT),
            )
            (self._last_gate_alive, self._last_gate_nutrient,
             self._last_gate_carbon, self._last_gate_size,
             self._last_gate_all) = (int(x) for x in gates)
        else:
            m_all = store.mass[fl].astype(np.float64, copy=False)
            cap_all = np.maximum(1e-12, store.flora_adult_mass[fl].astype(np.float64, copy=False))
            pool_all = store.flora_repro_pool[fl]
            seed_all = np.maximum(1e-9, store.flora_seed_mass[fl].astype(np.float64, copy=False))
            carbon_all = store.flora_carbon_pool[fl]
            seed_cost_all = seed_all * seed_nut_per_kg
            # Grindredovisning. Hundrasextio frön per månad från 92 590 plantor
            # med i genomsnitt mer pool än ett frö kostar är tre tiopotenser fel,
            # och summan kan inte skilja "poolen är tom hos de flesta" från "en
            # annan grind stoppar dem". Här räknas varje villkor för sig.
            g_alive = store.alive[fl]
            g_nut = g_alive & (pool_all >= seed_cost_all)
            g_carbon = g_alive & (carbon_all >= seed_all)
            g_size = g_alive & (m_all >= np.maximum(
                FLORA_REPRO_MASS_MULT * seed_all,
                store.flora_maturity[fl].astype(np.float64, copy=False) * cap_all,
            ))
            eligible = g_nut & g_carbon & g_size
            self._last_gate_alive = int(np.count_nonzero(g_alive))
            self._last_gate_nutrient = int(np.count_nonzero(g_nut))
            self._last_gate_carbon = int(np.count_nonzero(g_carbon))
            self._last_gate_size = int(np.count_nonzero(g_size))
            self._last_gate_all = int(np.count_nonzero(eligible))
            chosen = np.flatnonzero(eligible)

        # Blomningen (P13 B1, docs/vaxternas-livscykel.md 4.2). Grindarna
        # ovan avgör vem som *kan* sätta frö; fasen avgör vem som gör det.
        # Plantor i blomningsfönstret binder frön ur poolerna varje vecka.
        # Fröna faller samlat när mognaden är klar, och bara då sprids de.
        fall = self._blomningens_vecka(fl)
        satt = chosen[store.flora_fas[fl[chosen]] == 1]
        if satt.size:
            sc = fl[satt]
            seed_s = np.maximum(1e-9, store.flora_seed_mass[sc].astype(np.float64, copy=False))
            cost_s = seed_s * seed_nut_per_kg
            n_set = np.minimum(
                int(self._fro_tak()),
                np.minimum(
                    (store.flora_repro_pool[sc] / np.maximum(1e-30, cost_s)).astype(np.int64),
                    (store.flora_carbon_pool[sc] / np.maximum(1e-30, seed_s)).astype(np.int64),
                ),
            )
            store.flora_repro_pool[sc] -= n_set * cost_s
            store.flora_carbon_pool[sc] -= n_set * seed_s
            store.flora_bundna[sc] += n_set
            self._last_blom["satta"] = int(n_set.sum())
        chosen = fall
        if chosen.size == 0:
            return 0, 0.0

        # Fröet kostar i båda valutorna. Näringen räknas ur fröets egen
        # sammansättning och inte ur moderns: ett frö är näringsrikt förråd
        # oavsett om föräldern är vedartad, och att använda moderns struktur gav
        # den vedartade 4,5 gångers rabatt. Kolkostnaden är fröets massa, samma
        # växelkurs som när ljus bygger kropp — ett frö är alltså exakt lika
        # dyrt som lika mycket vävnad, vilket gör att samma resurs begränsar
        # reproduktion som tillväxt.
        #
        # Allt nedan läser bara de behöriga mödrarna, i `fl`-ordning.
        fc = fl[chosen]
        n_bundna = store.flora_bundna[fc].copy()
        store.flora_bundna[fc] = 0
        seed_c = np.maximum(1e-9, store.flora_seed_mass[fc].astype(np.float64, copy=False))
        seed_cost_c = seed_c * seed_nut_per_kg
        cap_c = np.maximum(1e-12, store.flora_adult_mass[fc].astype(np.float64, copy=False))
        appar_c = store.flora_apparatus[fc].astype(np.float64, copy=False)

        # Cellernas anspråkade area, för etableringens trängselterm. Samma
        # storhet som upptaget delas efter, alltså samma trängsel.
        n_cells = int(grid.n_cells)
        if flora_growth.HAVE_NUMBA:
            crowd = flora_growth.flora_crowd(
                store.alive, store.kind, store.cell_idx, store.mass, BK, n_cells,
            )
        else:
            live = np.flatnonzero(store.alive & (store.kind == 1))
            crowd = np.zeros(n_cells, dtype=np.float64)
            if live.size:
                lc = store.cell_idx[live].astype(np.int64, copy=False)
                ok = lc >= 0
                crowd = np.bincount(
                    lc[ok],
                    weights=np.minimum(1.0, store.mass[live][ok].astype(np.float64) / BK),
                    minlength=n_cells,
                )[:n_cells]

        # Allt utom slotallokeringen görs över alla frön på en gång. En loop
        # per moder kostade 348 ms per tick vid trettontusen plantor: femton
        # numpy-anrop på 64-elementsarrayer, tusentals gånger. Den serielle
        # delen är bara etableringarna, och de är få.
        # Fröfallet: de bundna fröna, redan betalda när de sattes.
        n_seed = n_bundna
        keep = n_seed > 0
        n_seed = n_seed[keep]
        if n_seed.size == 0:
            return 0, 0.0

        # Paketen (P13 F1, docs/vaxternas-livscykel.md 10.13). Varje moders
        # frön delas i K = min(antal frön, K_max) paket som landar var för sig
        # enligt spridningskärnan; ett paket är de frön ur kullen som landade
        # i samma cell. Varje paket landar enligt samma kärna som ett frö, så
        # det väntade antalet etableringar per moder beror inte på K; K ändrar
        # bara hur syskonens öden hänger ihop. Före F1 landade varje frö för
        # sig (omkring två miljoner per vecka i `oppen6-256`).
        #
        # Delningen är jämn och utan slump: de första `n mod K` paketen får
        # ett frö extra. `mc` indexerar de behörigas arrayer, ett element per
        # paket, och `npk` är paketets antal frön.
        kidx = np.flatnonzero(keep)
        K = np.minimum(n_seed, max(1, int(self.PP.flora_fro_paket_max)))
        n_pkt = int(K.sum())
        forsta = np.repeat(np.cumsum(K) - K, K)
        ordn = np.arange(n_pkt, dtype=np.int64) - forsta
        npk = np.repeat(n_seed // K, K) + (ordn < np.repeat(n_seed % K, K))

        # Landningspunkten per paket: avståndet ur den stretchade
        # exponentialkärnan och vinkeln. Med numba räknas punkten i
        # `fro_platser` (0486), i samma ordning och med samma tal som
        # numpy-vägen, som äger semantiken.
        L_m = dispersal_scale(cap_c, appar_c, seed_c)
        Ep = self.rng.standard_exponential(n_pkt) ** (1.0 / 0.7)
        th = self.rng.uniform(0.0, 2.0 * np.pi, n_pkt)
        if flora_growth.HAVE_NUMBA:
            mc, px, py = flora_growth.fro_platser(
                kidx, K, L_m, fc, store.pos_x, store.pos_y, Ep, np.cos(th), np.sin(th))
        else:
            mc = np.repeat(kidx, K)
            s_m = fc[mc]
            d = L_m[mc] * Ep
            px = store.pos_x[s_m].astype(np.float64) + d * np.cos(th)
            py = store.pos_y[s_m].astype(np.float64) + d * np.sin(th)
        del Ep, th
        targets = grid.cell_of_many_speglad(px, py).astype(np.int64, copy=False)

        # Trängseln fröregnet möter, som kvantiler viktade med paketens frön.
        tc = crowd[targets]
        if tc.size:
            o = np.argsort(tc, kind="stable")
            cw = np.cumsum(npk[o])
            for f, namn in ((0.1, "p10"), (0.5, "med"), (0.9, "p90")):
                i = min(int(np.searchsorted(cw, f * float(cw[-1]))), o.size - 1)
                setattr(self, f"_last_flora_seed_crowd_{namn}", float(tc[o[i]]))

        # Paketen in i fröbanken (P13 F2, docs/vaxternas-livscykel.md 4.1).
        # Ingen etablering vid landningen: fröna gror ur banken när
        # ytan varit våt och varm nog (`_frobankens_vecka`).
        # Poolerna debiterades när fröna sattes i blomningsfönstret.
        seed_pk = seed_c[mc]
        dispersed_mass = float(np.sum(npk * seed_pk))
        self._last_flora_seeds = int(npk.sum())
        bank = self.frobank
        rad_beh = np.full(fc.size, -1, dtype=np.int64)
        rad_beh[kidx] = bank.rader(store, fc[kidx], float(self.world.t))
        bank.lagg_in(targets, npk, rad_beh[mc], npk * seed_pk, self.rng)

        if dispersed_mass > 0.0:
            self._flora_summary_cache = None

        return 0, float(dispersed_mass)

    def _bundna_naring(self, fl: np.ndarray) -> float:
        """Kvävet i de bundna fröna (P13 B1), kg: frön gånger fröets massa
        gånger fröets näringshalt, samma tal som drogs ur poolen."""
        st = self.store
        b = st.flora_bundna[fl]
        if not b.any():
            return 0.0
        m = np.maximum(1e-9, st.flora_seed_mass[fl].astype(np.float64, copy=False))
        return float(np.sum(b * m, dtype=np.float64)) * float(nutrient_content(SEED_STRUCTURE))

    def _blomningens_vecka(self, fl: np.ndarray) -> np.ndarray:
        """
        Blomningens faser för veckan (P13 B1, docs/vaxternas-livscykel.md 4.2).
        Varje planta byter högst en fas, räknat på fasen vid veckans början:
        - vegetativ → blommar, när klockans framsteg
          `D_SD · (A − a0) + (1 − D_SD) · (B − b0)` når den ärftliga tröskeln
          och plantan är mogen (samma storleksgrind som fröna);
        - blommar → mognar, när fönstrets ärftliga längd har gått;
        - mognar → fröfall, när `A − A_mognad ≥ MOGNAD_GRADDYGN`. Klockan
          startar då om, och plantan är vegetativ igen.
        A och B är världens summor i plantans cell (hydro.groningens_summor).

        Vattengrinden (B2, beslut 9a, 0559): när klockan når tröskeln är
        knoppen anlagd. Med sannolikheten w (ärftlig, locus 49) vilar den då
        (fas 3) tills vattnet släpper den, annars slår den ut direkt. Den
        vilande knoppen slår ut den vecka plantan har ett släpp: Ψ_p har
        legat under torrgränsen S och sedan stigit över −0,2 MPa
        (`World._vattensignalen`). Bara släpp efter veckan då knoppen
        anlades räknas, och bara det första.
        Returnerar indexen i `fl` för plantorna vars frön faller nu.
        """
        st = self.store
        w = self.world
        self._vattensignalen_till_plantorna()
        c = st.cell_idx[fl].astype(np.int64, copy=False)
        A = w.blom_a[c]
        B = w.blom_b[c]
        fas = st.flora_fas[fl]
        t = float(w.t)

        dsd = st.flora_blom_dsd[fl].astype(np.float64, copy=False)
        prog = dsd * (A - st.flora_klocka_a[fl]) + (1.0 - dsd) * (B - st.flora_klocka_b[fl])
        seed = np.maximum(1e-9, st.flora_seed_mass[fl].astype(np.float64, copy=False))
        mogen = st.mass[fl] >= np.maximum(
            FLORA_REPRO_MASS_MULT * seed,
            st.flora_maturity[fl].astype(np.float64, copy=False)
            * st.flora_adult_mass[fl].astype(np.float64, copy=False),
        )
        anlagd = (fas == 0) & mogen & (prog >= st.flora_blom_troskel[fl])
        vilar = np.zeros(fl.size, dtype=bool)
        if anlagd.any():
            u = self.rng.random(int(np.count_nonzero(anlagd)))
            vilar[anlagd] = u < st.flora_blom_vikt[fl[anlagd]]
        slapps = (fas == 3) & (st.flora_slapp[fl] > 0)
        oppna = (anlagd & ~vilar) | slapps
        stang = (fas == 1) & (
            t - st.flora_fas_ref[fl]
            >= st.flora_blom_fonster[fl].astype(np.float64) * float(DYGN))
        faller = (fas == 2) & (A - st.flora_fas_ref[fl] >= _ph.MOGNAD_GRADDYGN)

        s = fl[oppna]
        st.flora_fas[s] = 1
        st.flora_fas_ref[s] = t
        st.flora_fas[fl[anlagd & vilar]] = 3
        st.flora_slapp[fl] = 0
        s = fl[stang]
        st.flora_fas[s] = 2
        st.flora_fas_ref[s] = A[stang]
        s = fl[faller]
        st.flora_fas[s] = 0
        st.flora_klocka_a[s] = A[faller]
        st.flora_klocka_b[s] = B[faller]

        ny = st.flora_fas[fl]
        self._last_blom = dict(
            vegetativa=int(np.count_nonzero(ny == 0)),
            blommar=int(np.count_nonzero(ny == 1)),
            mognar=int(np.count_nonzero(ny == 2)),
            vilar=int(np.count_nonzero(ny == 3)),
            oppnade=int(np.count_nonzero(oppna)),
            anlagda=int(np.count_nonzero(anlagd)),
            slappta=int(np.count_nonzero(slapps)),
            foll=int(np.count_nonzero(faller)),
            satta=0,
            bundna=int(st.flora_bundna[fl].sum()),
        )
        return np.flatnonzero(faller)

    def _frobankens_vecka(self) -> int:
        """
        Fröbankens vecka (P13 F2 och G1, docs/vaxternas-livscykel.md 4.1):
        dödligheten, groningen och etableringen av de
        grodda. De döda och de grodda som inte etablerar sig blir förna i sin
        cell med fröets strukturandel. Returnerar antalet etableringar.
        """
        bank = self.frobank
        store = self.store
        doda_c, doda_m, g_c, g_n, g_rad, g_m = bank.vecka(self.world, self._dt_flora(), self.rng)
        if doda_c.size:
            self.world.excrete_cells(doda_c, doda_m, np.full(doda_c.size, SEED_STRUCTURE))
        bank.senast["etablerade"] = 0
        if g_c.size == 0:
            return 0

        # Etableringen: varje grott frö med dagens chans `p = r²/(r² + h²)`,
        # fröets förråd r mot cellens halvmättnad h (0475).
        BK = float(self.WP.B_K)
        n_cells = int(self.grid.n_cells)
        if flora_growth.HAVE_NUMBA:
            crowd = flora_growth.flora_crowd(
                store.alive, store.kind, store.cell_idx, store.mass, BK, n_cells,
            )
        else:
            live = np.flatnonzero(store.alive & (store.kind == 1))
            crowd = np.zeros(n_cells, dtype=np.float64)
            if live.size:
                lc = store.cell_idx[live].astype(np.int64, copy=False)
                ok = lc >= 0
                crowd = np.bincount(
                    lc[ok],
                    weights=np.minimum(1.0, store.mass[live][ok].astype(np.float64) / BK),
                    minlength=n_cells,
                )[:n_cells]
        # Fröets massa är platsens medel, vingandelen moderns.
        prov = g_m * (1.0 - bank.r_app[g_rad])
        pr = establish_p_ur_halv(prov, establish_halv(crowd)[g_c])
        vinster = self.rng.binomial(g_n, pr)
        forlorade = g_n - vinster
        if np.any(forlorade > 0):
            self.world.excrete_cells(g_c, forlorade * g_m,
                                     np.full(g_c.size, SEED_STRUCTURE))

        # Plantorna i tre steg (0487): först, en och en, moderns mutation och
        # sloten; sedan initieras alla på en gång; sist balanseras näringen per
        # barn. Modern kan vara död: generna och fröets tal läses ur bankens
        # rad. Plantan står likformigt i cellen, ur sitt id (beslut 2b).
        clip = float(self.MC.traits_clip)
        e_cell: list[int] = []
        e_rad: list[int] = []
        e_m: list[float] = []
        e_slot: list[int] = []
        e_traits: list[np.ndarray] = []
        for j in np.repeat(np.arange(g_c.size, dtype=np.int64), vinster).tolist():
            r = int(g_rad[j])
            child_traits = mutate_trait_vector(
                bank.r_traits[r, :], self.rng, sigma=0.05, p=0.10, clip=clip,
            )
            if len(store.free_slots) < 2:
                self._ensure_store_capacity(1)
            try:
                e_slot.append(int(store.alloc_slot()))
            except RuntimeError:
                continue
            e_cell.append(int(g_c[j]))
            e_rad.append(r)
            e_m.append(float(g_m[j]))
            e_traits.append(child_traits)

        if e_slot:
            ec = np.asarray(e_cell, dtype=np.int64)
            tr = np.stack(e_traits)
            ph = _ph.flora_fenotyp_batch(tr, float(self.WP.B_K), float(self.WP.E_labile_J_per_kg))
            self._init_flora_slots(
                ec, np.asarray(e_m, dtype=np.float64), tr, ph,
                slots=np.asarray(e_slot, dtype=np.int64),
            )
            self._flora_summary_cache = None

        established = 0
        t_nu = float(self.world.t)
        for target, r, mf, child_slot in zip(e_cell, e_rad, e_m, e_slot):
            paid_each = mf * bank.naring_per_kg
            # Näringen balanseras mot cellen: fröet ärver muterad struktur, så
            # dess innehåll per kilo är inte moderns.
            nut_chi = float(store.mass[child_slot]) * nutrient_content(
                float(store.structure[child_slot])
            )
            d_nut = paid_each - nut_chi
            if d_nut > 0.0:
                self.world.add_nutrient(target, d_nut)
            elif d_nut < 0.0:
                got_n = self.world.take_nutrient(target, -d_nut)
                if got_n < -d_nut:
                    deficit = -d_nut - got_n
                    nc = max(1e-12, nutrient_content(float(store.structure[child_slot])))
                    shrink = min(float(store.mass[child_slot]), deficit / nc)
                    store.mass[child_slot] = np.float32(
                        float(store.mass[child_slot]) - shrink
                    )
                    if float(store.flora_root_mass[child_slot]) > float(store.mass[child_slot]):
                        store.flora_root_mass[child_slot] = store.mass[child_slot]
                    store.energy[child_slot] = np.float32(max(
                        0.0,
                        float(store.mass[child_slot]) * self._slot_energy_per_kg(child_slot),
                    ))
            established += 1
            self._last_flora_est_seed_mass += mf
            # Generationstiden: moderns ålder när barnet etablerar sig, alltså
            # tiden i banken inräknad.
            self._gen_acc_alder += t_nu - float(bank.r_fodd[r])
            self._gen_acc_n += 1

        bank.senast["etablerade"] = int(established)
        if established > 0:
            self._flora_summary_cache = None
        return int(established)
    def sample_flora_local(self, x: float, y: float) -> float:
        """
        Lokal flora-sampling från härlett perceptionsfält.
        
        Detta läser `store.flora_cell_mass`, som byggs om från levande flora i
        OrganismStore. Source of truth för flora ligger fortfarande i store-slotsen.
        Bortom den öppna regionens rand läses spegelcellen.
        """
        cell = int(self.grid.cell_of_spegel(float(x), float(y)))
        return float(self.store.flora_cell_mass[cell])

    def sample_flora_rays(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """
        Ray-sampling av flora från härlett perceptionsfält.
        
        Returnerar flora-massa per punkt via celllookup mot `store.flora_cell_mass`.
        Detta är en sensing-cache; source of truth för flora ligger i store-slotsen.
        """
        xs = np.asarray(xs, dtype=np.float32)
        ys = np.asarray(ys, dtype=np.float32)
        if xs.shape != ys.shape:
            raise ValueError("xs and ys must have same shape")
    
        out = np.empty(xs.shape, dtype=np.float32)
    
        cells = self.grid.cell_of_many_spegel(xs, ys)
        out[:] = self.store.flora_cell_mass[cells]
    
        return out
        
    def consume_food(self, x: float, y: float, amount: float,
                     diet: float = 0.5, reach: int = 1, M_kg: float = 0.0,
                     t_bete_min: float = 0.0) -> tuple[float, float, float, float]:
        """
        Konsumera upp till `amount` kg, från det mest värdefulla först.

        Returnerar (kg_levande, kg_detritus, energi_levande_J, energi_detritus_J).

        Värdet är `assimilated_fraction(struktur, verkningsgrad) × E_labile`,
        alltså joule per ingesterat kilo — för det här djuret och det här
        substratet. Talet finns redan i modellen; det som saknades var att
        någon läste det innan valet gjordes.

        Ordningen är maximerande, inte blandande: den bästa födan tas först,
        och den näst bästa rörs bara med det som återstår när den första inte
        räcker. Det är skillnaden mot en preferensvikt, som alltid äter en
        andel av det sämre alternativet även när det bättre står bredvid.

        Preferensen behöver därmed inte lagras. En asätare och en betare får
        olika tal ur samma föda genom sina verkningsgrader, och valet följer.
        `diet` är alltså bara en avvägning mellan verkningsgrader, inte
        dessutom en smakriktning.

        `reach` är betesgrannskapets radie i celler. `M_kg` och `t_bete_min`
        är djurets magra massa och betestiden under ticken; de sätter tuggans
        tak på växtmassan (0424, `_consume_flora_from_store`).

        **Förnan är inte föda.** `detritus` är nedbrytningssubstrat: dött
        organiskt material på väg mot `nutrient`, och dess konsumenter är
        nedbrytare som modellen inte har. Kadaver är något annat — asätande är
        en verklig nisch och `carcass` är dess resurs.

        De två delade en gång fält. `prefer_detritus=True` var rimligt när
        `detritus` betydde kadaver; sedan floran fick mortalitet och exkretionen
        började koncentrera strukturmaterial blev poolen förna, och matgrenen
        följde med utan att någon prövade om den hörde hemma. `b7ecd09` skilde
        kadavret från förnan och löste asätarnischen, men lämnade uttryckligen
        förnan ätbar — *"felet var att kadavret drunknade i den"*.

        Uppdelningen levande/dött finns kvar därför att den är verklig i
        anskaffningen: levande vävnad tillhör en organism som växer tillbaka
        och senare kan försvara sig, medan ett kadaver bara sönderfaller. Den
        finns inte i energiomvandlingen — där avgör strukturandelen, oavsett
        varifrån materialet kom.
        """
        self._betesplats = None
        amt = float(amount)
        if not math.isfinite(amt) or amt <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, None

        cell = int(self.grid.cell_of(float(x), float(y)))
        herb_eff, scav_eff = diet_efficiency(float(diet))

        v_carcass = assimilated_fraction(
            float(self.world.carcass_structure[cell]), scav_eff
        )
        v_flora = assimilated_fraction(
            0.0, herb_eff   # bladen är labil vävnad (0261)
        )

        got_l = got_d = e_l = e_d = 0.0

        def take_pool(field, want: float) -> float:
            nonlocal got_d, e_d
            if want <= 0.0:
                return 0.0
            g, e = self.world._consume_from_field(field, x, y, want)
            got_d += g
            e_d += e
            return float(g)

        def take_carcass(want: float) -> float:
            return take_pool(self.world.carcass, want)

        def take_flora(want: float) -> float:
            nonlocal got_l, e_l
            if want <= 0.0:
                return 0.0
            g, e = self._consume_flora_from_store(x, y, want, max_radius=int(reach),
                                                  M_kg=float(M_kg),
                                                  t_bete_min=float(t_bete_min))
            got_l += g
            e_l += e
            return float(g)

        # Två källor, tagna i värdeordning. Uppmätt är kadavret värt 0,533 per
        # ingesterat kilo i median mot florans 0,195, så en asätare väljer det
        # när det finns — men det är fläckvis, kortlivat och beror av andras
        # död, vilket är nischens egen avvägning.
        order = sorted(
            ((v_flora, take_flora), (v_carcass, take_carcass)),
            key=lambda kv: kv[0], reverse=True,
        )
        left = amt
        for _, take in order:
            if left <= 1e-15:
                break
            left -= take(left)

        return float(got_l), float(got_d), float(e_l), float(e_d), self._betesplats

    def _florans_alder(self) -> dict:
        """Florans ålder i månader (0483): median, p90 och största."""
        fl = self._flora_slots()
        if fl.size == 0:
            return {"flora_alder_median": 0.0, "flora_alder_p90": 0.0, "flora_alder_max": 0.0}
        a = self.store.age[fl].astype(np.float64)
        q50, q90 = np.percentile(a, (50.0, 90.0))
        return {"flora_alder_median": float(q50), "flora_alder_p90": float(q90),
                "flora_alder_max": float(a.max())}

    @staticmethod
    def _flora_quantiles(store, fl) -> dict:
        """
        Kvartiler och median, inte bara summan. En pool på 667 kg kan ligga
        jämnt hos alla eller samlad hos några få stora plantor, och skillnaden
        avgör om reproduktionen är strypt eller normal.

        Dyr: varje anrop partitionerar hela floravektorn. Anropas bara när
        `_flora_want_quantiles` är satt, alltså när diagnostiken efterfrågas.
        """
        return {
            "flora_pool_p25": float(np.percentile(store.flora_repro_pool[fl], 25)),
            "flora_pool_median": float(np.median(store.flora_repro_pool[fl])),
            "flora_pool_p75": float(np.percentile(store.flora_repro_pool[fl], 75)),
            "flora_carbon_median": float(np.median(store.flora_carbon_pool[fl])),
            "flora_mass_median": float(np.median(store.mass[fl])),
            "flora_mass_p90": float(np.percentile(store.mass[fl], 90)),
        }

    def _rebuild_flora_summary(self) -> None:
        """
        Bygg flora-summary-cache för loggning och diagnostik.
        Spatialt uppslag sker via store.spatial_index, inte via separat cache.

        Vektoriserad över den aktiva floradelmängden. Loopen som fanns här
        kostade efter store-kapacitet i stället för efter antal levande, och
        kördes varje tick oavsett om något ändrats.
        """
        fl = self._flora_slots()
        if fl.size == 0:
            nan = float("nan")
            self._flora_summary_cache = {
                "flora_n": 0,
                "flora_mass_store": 0.0,
                "flora_energy_store": 0.0,
                "flora_mean_repro_alloc": nan,
                "flora_mean_adult_mass": nan,
                "flora_mean_temp_opt": nan,
                "flora_mean_temp_width": nan,
                "flora_mean_structure": nan,
                "flora_cells_occupied": 0.0,
                "flora_per_cell": nan,
                "flora_reserve_total": 0.0,
                "flora_pool_p25": 0.0,
                "flora_pool_median": 0.0,
                "flora_pool_p75": 0.0,
                "flora_carbon_median": 0.0,
                "flora_mass_median": 0.0,
                "flora_mass_p90": 0.0,
                "flora_pool_total": 0.0,
                "flora_carbon_pool_total": 0.0,
                "flora_pool_immature": 0.0,
                "flora_reserve_immature": 0.0,
                "flora_carbon_immature": 0.0,
                "flora_mean_root_alloc": nan,
                "flora_mean_maturity": nan,
                "flora_mature_frac": nan,
                "flora_mean_root_frac": nan,
                "flora_mean_apparatus": nan,
                "flora_mean_seed_mass": nan,
            }
            return

        store = self.store
        self._flora_summary_cache = {
            "flora_n": int(fl.size),
            "flora_mass_store": float(np.sum(store.mass[fl], dtype=np.float64)),
            "flora_energy_store": float(np.sum(store.energy[fl], dtype=np.float64)),
            "flora_mean_repro_alloc": float(np.mean(store.flora_repro_alloc[fl], dtype=np.float64)),
            "flora_mean_adult_mass": float(np.mean(store.flora_adult_mass[fl], dtype=np.float64)),
            "flora_mean_temp_opt": float(np.mean(store.flora_temp_opt[fl], dtype=np.float64)),
            "flora_mean_temp_width": float(np.mean(store.flora_temp_width[fl], dtype=np.float64)),
            "flora_mean_structure": float(np.mean(store.structure[fl], dtype=np.float64)),
            "flora_cells_occupied": float(_occupied_cells(store, fl)),
            "flora_per_cell": float(fl.size / max(1.0, _occupied_cells(store, fl))),
            "flora_reserve_total": float(np.sum(store.flora_reserve[fl], dtype=np.float64)),
            "flora_pool_total": float(np.sum(store.flora_repro_pool[fl], dtype=np.float64)),
            # Kvartiler och median, inte bara summan. En pool på 667 kg kan
            # ligga jämnt hos alla eller samlad hos några få stora plantor, och
            # skillnaden avgör om reproduktionen är strypt eller normal.
            # Kvantilerna beräknas bara när någon faktiskt läser dem.
            #
            # Sex percentiler är sex fulla partitioneringar av hela
            # floravektorn. Vid 292 459 plantor mätte cProfile 240 anrop till
            # `ndarray.partition` över 30 tick — 0,68 sekunder, alltså sju
            # procent av takten — för statistik som bara skrivs vid
            # rapportintervall. Summorna och medelvärdena är enkla genomgångar
            # och kostar en bråkdel; det är sorteringen som är dyr.
            **(self._flora_quantiles(store, fl) if getattr(self, "_flora_want_quantiles", False) else {}),
            "flora_carbon_pool_total": float(np.sum(store.flora_carbon_pool[fl], dtype=np.float64)),
            # Poolerna hos plantor som ännu inte kan reproducera sig. Masken
            # är reproduktionsgrindens egen storleksgren, med båda leden —
            # `flora_mature_frac` ovan bär bara mognadströskeln och behålls
            # oförändrad för seriens skull. Allokeringen viks av från
            # inkomsten oavsett mognad, så det som ligger här är avsatt
            # kapital ägaren inte kan använda: det tar sig ut ur systemet
            # antingen genom att plantan hinner växa förbi grinden eller
            # genom att det återförs till cellen vid hennes död. Hur stor
            # andel av poolstocken som står så avgör om förmogen allokering
            # är en detalj eller en näringsshunt.
            **(lambda _imm: {
                "flora_pool_immature": float(np.sum(
                    store.flora_repro_pool[fl][_imm], dtype=np.float64)),
                "flora_reserve_immature": float(np.sum(
                    store.flora_reserve[fl][_imm], dtype=np.float64)),
                "flora_carbon_immature": float(np.sum(
                    store.flora_carbon_pool[fl][_imm], dtype=np.float64)),
            })(store.mass[fl].astype(np.float64) < np.maximum(
                FLORA_REPRO_MASS_MULT
                * store.flora_seed_mass[fl].astype(np.float64),
                store.flora_maturity[fl].astype(np.float64)
                * np.maximum(1e-12,
                             store.flora_adult_mass[fl].astype(np.float64)),
            )),
            "flora_mean_root_alloc": float(np.mean(store.flora_root_alloc[fl], dtype=np.float64)),
            "flora_mean_maturity": float(np.mean(store.flora_maturity[fl], dtype=np.float64)),
            "flora_mature_frac": float(np.mean(
                store.mass[fl].astype(np.float64)
                >= store.flora_maturity[fl].astype(np.float64)
                * np.maximum(1e-12, store.flora_adult_mass[fl].astype(np.float64))
            )),
            "flora_mean_root_frac": float(
                np.sum(store.flora_root_mass[fl], dtype=np.float64)
                / max(1e-12, np.sum(store.mass[fl], dtype=np.float64))
            ),
            "flora_mean_apparatus": float(np.mean(store.flora_apparatus[fl], dtype=np.float64)),
            "flora_mean_seed_mass": float(np.mean(store.flora_seed_mass[fl], dtype=np.float64)),
        }

    def _flora_summary(self) -> dict[str, float]:
        if self._flora_summary_cache is None:
            # Delmängden byggs om här: senescens och spridning har hunnit
            # ändra beståndet sedan tickens början, och summeringen ska visa
            # läget som det är, inte som det var.
            self._flora_slots(rebuild=True)
            self._rebuild_flora_summary()
        return self._flora_summary_cache
        
    # -----------------------------
    # step-methods
    # -----------------------------
    def _drift_system(self) -> float:
        """
        Passiv drift: flytande organismer förs med strömmen längs
        dräneringsnätet.

        Direkt efter hydro och **före** sensing och beslut, som manifestet
        kräver. Det håller isär rörelse som fysik från rörelse som beteende.

        **Uppehållstid i stället för hastighet.** Tidigare räknades en fart
        `Q/djup` och multiplicerades med ett tidssteg. Den formen har tre fel
        som alla följer av varandra: den är obegränsad när djupet går mot noll,
        den kräver därför ett tak, och taket är inte en parameter utan en
        förbindelse. Uppmätt gav den 51 106 cellbredder per tick vid en
        sjökant, och taket band i *varje* fårhändelse — formeln bidrog med
        ingenting utom sin mättnad.

        Värre var att steget lades ut som ett **rakt streck** mot nedströms-
        cellens centrum. Riktningen gäller en cell, längden gällde hundra, och
        det är den kombinationen som slängde djuren rakt ut i havet flera celler
        från land. Havet var aldrig med i flödesgrafen — `flow_to` är -1 där —
        så de hamnade utanför nätet i en riktning nätet inte pekade.

        Här är storheten i stället cellens **uppehållstid**, `τ = V/Q`, med
        `V = djup · area` och cellarean 1. `discharge` är en volym per tick, så
        τ är ett antal tick och behöver ingen omräkning. Kroppen tilldelas en
        tidsbudget och vandrar längs `flow_to` medan budgeten räcker:

          * en **fåra** har litet djup mot stort genomflöde, alltså kort τ, och
            kroppen passerar många celler
          * en **sjö** har stort magasin mot måttligt genomflöde, alltså lång
            τ, och budgeten tar slut nästan direkt — lugnvatten utan att kodas
          * en **sjökant** kan inte längre bli en singularitet: går djupet mot
            noll flyter kroppen inte där, och driften upphör i stället för att
            växa

        Tre saker faller ut och behöver inte längre finnas:

          * **`drift_max` är borta.** Det finns ingen obegränsad storhet kvar
            att hålla tillbaka. Vandringen slutar där strömmen slutar, och "till
            vägens ände" är inte en magnitud.
          * **Slutpunkten ligger på flödesvägen.** En kropp som når havet gör det
            vid mynningen, inte trettio celler ut, eftersom vandringen bryter
            när `flow_to` är -1.
          * **Strandning uppstår av sig själv.** Blir fåran grundare än kroppen
            nedströms slutar den flyta och lämnas där. En kropp sköljs i land
            utan att en regel om det skrivs.

        `buoyancy` skalar budgeten och inte farten: en kropp med halv flytförmåga
        följer med halva vägen. `drift_gain` är kvar som dimensionslös skala —
        1,0 är fysisk, 0 stänger av — och inte längre som enhetsomräkning.

        Returnerar summan av tillryggalagd sträcka, som diagnostik.
        """
        world = self.world
        dr = getattr(world, "drainage", None)
        if dr is None or float(self.AP.drift_gain) <= 0.0:
            return 0.0
        alive = [a for a in self.agents if a.body.alive]
        if not alive:
            return 0.0

        grid = self.grid
        xs = self.ft.T[self.ft.rader(alive), K_X]
        ys = self.ft.T[self.ft.rader(alive), K_Y]
        cells = grid.cell_of_many(xs, ys).astype(np.int64, copy=False)

        vatten = np.asarray(world.water, dtype=np.float64)
        depth = vatten[cells]
        # **Grinden är flytkraft, inte väta.** Under kroppens eget djup står
        # djuret på botten och vadar, vilket transportkostnadens vattenterm
        # prissätter, och strömmen har inget att bära. Se 7023 och 0174.
        kroppsdjup = np.fromiter((a._body_depth() for a in alive),
                                 dtype=np.float64, count=len(alive))
        wet = depth > kroppsdjup
        _rr = self.ft.rader(alive)
        if not wet.any():
            self.ft.T[_rr, _ft_mod.K_DRIFT_DX:_ft_mod.K_DRIFT_DY + 1] = 0.0
            return 0.0

        flow_to = np.asarray(dr.flow_to)
        to = flow_to[cells]
        ok = wet & (to >= 0)

        self.ft.T[_rr, _ft_mod.K_DRIFT_DX:_ft_mod.K_DRIFT_DY + 1] = 0.0
        if not ok.any():
            return 0.0

        q_all = np.asarray(world.discharge, dtype=np.float64)
        cx = np.asarray(grid.cell_center_x, dtype=np.float64)
        cy = np.asarray(grid.cell_center_y, dtype=np.float64)
        slut = self._drift_slut
        moved = 0.0

        for i in np.flatnonzero(ok):
            a = alive[i]
            budget = float(self.AP.drift_gain) * float(a.pheno.buoyancy)
            if budget <= 0.0:
                continue
            djup_kropp = float(kroppsdjup[i])
            px, py = float(a.x), float(a.y)
            c = int(cells[i])
            dx = dy = 0.0
            steg_celler = 0
            varfor = "budget"

            while True:
                q = q_all[c]
                d = vatten[c]
                if q <= 0.0:
                    # Stillastående vatten. Uppehållstiden är oändlig och
                    # kroppen stannar; sjöar hamnar här av sig själva.
                    varfor = "lugn"
                    break
                tau = d / q
                t = int(flow_to[c])
                if t < 0:
                    # Havet är hydrologins sänka och nätets ände. Kroppen når
                    # mynningen och inte längre.
                    varfor = "hav"
                    break
                if budget < tau:
                    # Budgeten tar slut inne i cellen: en andel av vägen mot
                    # nästa centrum.
                    f = budget / tau
                    ex, ey = grid.torus_delta_pos(px, py, cx[t], cy[t])
                    dx += f * ex
                    dy += f * ey
                    break
                budget -= tau
                if vatten[t] <= djup_kropp:
                    # Nedströms är grundare än kroppen. Den strandar här.
                    varfor = "strand"
                    break
                ex, ey = grid.torus_delta_pos(px, py, cx[t], cy[t])
                dx += ex
                dy += ey
                px, py = cx[t], cy[t]
                c = t
                steg_celler += 1
                if steg_celler > self._DRIFT_MAX_CELLER:
                    # Nätet är acykliskt, så det här kan bara inträffa om
                    # budgeten räcker längre än världen är stor. Räknaren är ett
                    # skyddsnät och inte en fysisk gräns; slår den ofta är det
                    # ett fynd och inte en detalj.
                    varfor = "tak"
                    break

            if dx == 0.0 and dy == 0.0:
                slut[varfor] = slut.get(varfor, 0) + 1
                continue
            a._drift_dx = dx
            a._drift_dy = dy
            moved += math.hypot(dx, dy)
            slut[varfor] = slut.get(varfor, 0) + 1
            if steg_celler > slut["max_celler"]:
                slut["max_celler"] = steg_celler
        return moved

    def _step_world_and_flora(self) -> tuple[float, int, float]:
        """
        Kör världspass + florapass och bygger avledda store-index.
        Returnerar:
          (dM_growth_flora, flora_established, flora_dispersed_mass)
        """
        # Världens takt (0377): var n:e tick med n ticks tidssteg.
        n_varld = self._takt_tick(self.PP.takt_varld_dygn)
        if n_varld == 1 or (self._tick - 1) % n_varld == 0:
            self.world.step(dt=float(self.WP.dt) * n_varld)
        self._drift_system()

        # Florans takt (P8): florapassen var `flora_takt_dygn`:e dygn, med
        # det längre tidssteget. Mellan passen står floran still; indexets
        # härledda florafält ändras då bara av betningen, som håller det
        # uppdaterat själv, så indexet byggs bara om när floran har rört sig.
        n_takt = self._takt_tick(self.PP.flora_takt_dygn)
        if n_takt == 1 or (self._tick - 1) % n_takt == 0:
            dM_growth_flora, dM_uptake, dM_flora_death = self._growth_system_flora()
            # Florans ålder (0483, rapportens A10): de levande plantorna åldras
            # med passets tidssteg, före spridningen, så att moderns ålder vid
            # fröet räknar passet hon sådde i. Bara loggen läser den.
            _fl = self._flora_slots()
            _lev = _fl[self.store.alive[_fl]]
            self.store.age[_lev] = (self.store.age[_lev].astype(np.float64, copy=False)
                                    + self._dt_flora()).astype(np.float32)
            # Fröbanken före spridningen (P13 F2): veckans frön läggs i banken
            # efter att de som redan låg där fått gro.
            flora_established = self._frobankens_vecka()
            _e, flora_dispersed_mass = self._dispersal_system_flora()
            flora_established += _e
            self.store.rebuild_spatial_index()
        else:
            dM_growth_flora, flora_established, flora_dispersed_mass = 0.0, 0, 0.0
        # Det snabba passet (0385) efter det långsamma, så att plantorna som
        # dog släppt sin mark och näring och de nya plantorna gör anspråk
        # samma dygn. Det ändrar ingen vävnad, så indexet står kvar.
        n_dygn = self._takt_tick(self.PP.flora_inkomst_takt_dygn)
        if n_dygn == 1 or (self._tick - 1) % n_dygn == 0:
            self._inkomst_system_flora()

        self._flora_summary_cache = None
    
        return float(dM_growth_flora), int(flora_established), float(flora_dispersed_mass)
        
    def _build_sector_percept(
        self,
        alive: list,
        n_sectors: int = 6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Perceptionens världskanaler som sektoraggregat, för alla djur på en gång.

        Strålarna sampladeepunkter: tolv riktningar gånger sju avståndssteg, med
        `grid.cell_of` per punkt i en nästlad Python-loop. De översamplade nära —
        alla tolv strålarna landar i samma sex celler vid avstånd ett — och
        undersamplade långt, där grannskapet är brett och strålarna glesa.

        Här aggregeras i stället *varje* cell inom räckvidden till sin
        riktningssektor. Räckvidden är oförändrad; det är täckningen inom den
        som blir hel. Sex sektorer, en per hexgranne.

        Aggregeringen sker i världsram med en gemensam offsettabell och roteras
        sedan till kroppsram per djur. Rotationen är en viktad blandning mellan
        grannsektorer — samma operation som en akuitetsoskärpa, och de
        komponerar därför när den kommer.

        Mättnaden `x / (x + K)` tillämpas per cell före medelvärdet, precis som
        strålarna gjorde per samplingspunkt. Vikten faller med avståndet så att
        närmare celler väger tyngre, vilket strålarnas viktprofil också gjorde.

        Returnerar `(B_u, C_u)`, båda `(n, n_sectors)` i kroppsram.
        """
        S = int(n_sectors)
        n = len(alive)
        if n == 0:
            z = np.zeros((0, S), dtype=np.float32)
            return z, z, z, z, z, z

        # Varje djur ser till sin egen synvidd (0476). Grannskapet hämtas ut
        # till den största, och cellerna bortom djurets egen radie får vikten
        # noll. Offsettabellen är bredden först, så den mindre radiens
        # tabell är ett prefix av den större, och siktkedjans föräldrar
        # ligger innanför: aggregatet är detsamma som med djurets egen radie.
        # Före 0476 gällde det första djurets radie för alla.
        r_egen = np.fromiter(
            (max(1, int(round(float(a.AP.ray_len_front)))) for a in alive),
            dtype=np.int64, count=n,
        )
        r_max = int(r_egen.max())
        dq, dr, dist, sec, w = self._sector_tables(r_max, S)

        xs = self.ft.T[self.ft.rader(alive), K_X]
        ys = self.ft.T[self.ft.rader(alive), K_Y]
        cell0 = self.grid.cell_of_many(xs, ys).astype(np.int64, copy=False)
        cells = self.grid.cells_within_many(cell0, r_max, spegel=True).astype(np.int64, copy=False)

        Kb = float(getattr(self.WP, "B_sense_K", 0.0))
        Kc = float(getattr(self.WP, "C_sense_K", 0.0))

        def sat(field: np.ndarray, K: float) -> np.ndarray:
            # `K` är halvmättnadsvärdet och hör till `WorldParams`; se
            # `B_sense_K` för vad som händer när det ligger fel. Grenen för
            # `K <= 0` ger binär närvaro och är ett uttalat val för en värld
            # utan mängdsinne, inte ett förval att falla tillbaka på.
            v = np.maximum(field[cells].astype(np.float32, copy=False), np.float32(0.0))
            if K <= 0.0:
                return (v > 0.0).astype(np.float32, copy=False)
            return v / (v + np.float32(K))

        Bu = sat(self.store.flora_cell_mass, Kb)
        Cu = sat(np.asarray(self.world.detritus)
                 + np.asarray(self.world.carcass), Kc)

        # Tredje världskanal: temperatur. Samma gather, ingen mättnad —
        # temperaturen är inte en mängd utan ett värde, och det som ska styra
        # är skillnaden mellan sektorerna.
        #
        # `cold_aversion` fanns som ärftlig egenskap men hade noll läsare:
        # fem förekomster i phenotype.py, alla deklaration eller export. Djuren
        # kunde alltså inte söka värme. Uppmätt i p89 dog 68 procent kallare än
        # de föddes, median 11,5 -> 3,8 grader, och svältdöden hade median
        # 2,6 grader mot världens 12,2. Vid noll grader kostar termoregleringen
        # mer än hela basalmetabolismen; i de varmaste banden 43 procent mindre.
        Tw_cells = np.asarray(self.world.temperature_of_cells(cells.ravel()),
                              dtype=np.float32).reshape(cells.shape)

        # Artfränder som täta per-cell-fält: antal och hastighetssumma.
        #
        # Reynolds tre regler verkar på ett *grannskap*, inte på en granne, och
        # skälet är riktningen. En enskild granne kan bara ge riktningen mot
        # den grannen — djur som svänger mot närmaste artfrände roterar runt
        # varandra. Ett aggregat ger riktningen mot gruppens tyngdpunkt, och
        # det är en annan storhet: den konvergerar.
        #
        # 0099 stabiliserade målvalet — grannbyte 32,9 -> 8,6 procent — utan att
        # kohesionskvoten rörde sig från 1,0. Stabiliteten var nödvändig men
        # inte tillräcklig, och det som återstår är just tyngdpunkten.
        #
        # Fälten byggs med bincount över fauna_slots, samma mönster som
        # flora_cell_mass. Nollställningen är O(n_cells) och försumbar vid
        # 16 384; vid en miljon celler bör samma glesningstrick användas.
        nc = int(self.grid.n_cells)
        fslots = np.asarray(self._fauna_slots(), dtype=np.int64)
        f_cnt = np.zeros(nc, dtype=np.float32)
        f_vx = np.zeros(nc, dtype=np.float32)
        f_vy = np.zeros(nc, dtype=np.float32)
        if fslots.size:
            fc = self.store.cell_idx[fslots].astype(np.int64, copy=False)
            f_cnt += np.bincount(fc, minlength=nc).astype(np.float32, copy=False)
            hd = np.zeros(fslots.size, dtype=np.float64)
            by_slot = {}
            for a in self.agents:
                sl = int(getattr(a, "store_slot", -1))
                if sl >= 0 and a.body.alive:
                    by_slot[sl] = float(a.heading)
            for j, sv in enumerate(fslots):
                hd[j] = by_slot.get(int(sv), 0.0)
            f_vx += np.bincount(fc, weights=np.cos(hd), minlength=nc).astype(np.float32, copy=False)
            f_vy += np.bincount(fc, weights=np.sin(hd), minlength=nc).astype(np.float32, copy=False)

        # Egen cell är B0/C0 och hör inte till någon sektor.
        m = sec >= 0
        base = np.arange(n, dtype=np.int64)[:, None] * S
        flat = (base + sec[None, :])[:, m].ravel()
        # Det djuret ser väger med siktlinjens genomsläpp (0375): en dold cell
        # bidrar inte, och en sektor där inget syns blir noll.
        tau = self._genomslapp(cells, self._ogon(alive), r_max)
        if int(r_egen.min()) < r_max:
            tau = tau * (dist[None, :] <= r_egen[:, None])
        wm = w[m][None, :] * tau[:, m]
        wsum = np.bincount(flat, weights=wm.ravel(),
                           minlength=n * S).reshape(n, S)
        np.maximum(wsum, 1e-9, out=wsum)

        def agg(u: np.ndarray) -> np.ndarray:
            acc = np.bincount(flat, weights=(u[:, m] * wm).ravel(),
                              minlength=n * S).reshape(n, S)
            return acc / wsum

        Bw = agg(Bu)
        Cw = agg(Cu)
        Tw = agg(Tw_cells)
        Fw = agg(f_cnt[cells])
        Hx = agg(f_vx[cells])
        Hy = agg(f_vy[cells])

        # Rotation till kroppsram: fraktionell cirkulär förskjutning.
        head = self.ft.T[self.ft.rader(alive), K_HEAD]
        shift = head / (2.0 * math.pi / S)
        i0 = np.floor(shift).astype(np.int64)
        frac = (shift - i0)[:, None].astype(np.float32)
        k = np.arange(S, dtype=np.int64)[None, :]
        a0 = (k + i0[:, None]) % S
        a1 = (a0 + 1) % S
        rows = np.arange(n, dtype=np.int64)[:, None]

        B_out = ((1.0 - frac) * Bw[rows, a0] + frac * Bw[rows, a1]).astype(np.float32, copy=False)
        C_out = ((1.0 - frac) * Cw[rows, a0] + frac * Cw[rows, a1]).astype(np.float32, copy=False)
        T_out = ((1.0 - frac) * Tw[rows, a0] + frac * Tw[rows, a1]).astype(np.float32, copy=False)
        F_out = ((1.0 - frac) * Fw[rows, a0] + frac * Fw[rows, a1]).astype(np.float32, copy=False)
        # Kurserna roteras inte som sektorer utan som vektorer: kroppsram
        # betyder att egen kurs dras av.
        HX = ((1.0 - frac) * Hx[rows, a0] + frac * Hx[rows, a1]).astype(np.float64, copy=False)
        HY = ((1.0 - frac) * Hy[rows, a0] + frac * Hy[rows, a1]).astype(np.float64, copy=False)
        ch = np.cos(-head)[:, None]; sh = np.sin(-head)[:, None]
        HXb = (HX * ch - HY * sh).astype(np.float32, copy=False)
        HYb = (HX * sh + HY * ch).astype(np.float32, copy=False)
        return B_out, C_out, T_out, F_out, HXb, HYb

    # --- Sikten genom växterna och terrängen (0375) --------------------------

    _SIKT_KANTER = np.exp(np.linspace(np.log(0.04), np.log(2.5), 25))

    def _torr_vag(self, cells: np.ndarray, djup: np.ndarray, r_max: int) -> np.ndarray:
        """
        Om djuret når varje cell i grannskapet utan att vada djupare än sig
        självt (0427, `docs/synens-axlar.md` 10b, "Målet väljs av budgeten").
        `cells` är `(n, m)` i offsettabellens ordning, `djup` kroppens djup
        per djur (`Agent._body_depth`), i samma enhet som `world.water`.

        Vägen är siktlinjens kedja (`_sikt_kedja`): en cell nås när den själv
        och föräldern på ringen innanför nås. Djuret ser vattnet mellan sig
        och målet, och rörelsen stannar där vattnet blir djupare än kroppen
        (`Agent._integrate_motion`, 0219). Den egna cellen nås alltid.
        """
        par, ring, _ = self._sikt_kedja(r_max)
        w = np.asarray(self.world.water, dtype=np.float64)
        cc = np.clip(cells, 0, w.size - 1)
        torr = (w[cc] <= np.asarray(djup, dtype=np.float64)[:, None]) & (cells >= 0)
        key = ("sikt_ordning", int(r_max))
        ordning = self._sector_cache.get(key)
        if ordning is None:
            ordning = np.argsort(ring, kind="stable").astype(np.int64)
            self._sector_cache[key] = ordning
        if TORR_VAG_I_KARNA:
            # Kedjan i en numbakärna (0429, prestanda, bitlik med slingan
            # nedan, som står kvar som referens): 0,27 ms per anrop.
            return torr_vag_kernel(np.ascontiguousarray(torr), par, ring, ordning)
        nar = np.ones(cells.shape, dtype=bool)
        for i in ordning:
            if ring[i] == 0:
                continue
            nar[:, i] = torr[:, i] & nar[:, par[i]]
        return nar

    def _sikt_kedja(self, r_max: int):
        """
        Siktlinjernas kedja i grannskapets offsettabell (`_sector_tables`
        ordning): för varje cell föräldern, cellen på ringen innanför som
        ligger närmast den raka linjen mot djuret (kubavrundning av punkten
        vid andelen (d − 1)/d), ringens nummer och avståndet i meter. Cachad.
        """
        key = ("sikt", int(r_max))
        c = self._sector_cache.get(key)
        if c is not None:
            return c
        dq, dr, dist, _, _ = self._sector_tables(r_max, 6)
        idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(dq, dr))}
        par = np.zeros(dq.size, dtype=np.int64)
        for i in range(dq.size):
            d = int(dist[i])
            if d == 0:
                continue
            f = (d - 1) / d
            x, z = dq[i] * f, dr[i] * f
            y = -x - z
            rx, ry, rz = round(x), round(y), round(z)
            ddx, ddy, ddz = abs(rx - x), abs(ry - y), abs(rz - z)
            if ddx > ddy and ddx > ddz:
                rx = -ry - rz
            elif ddy > ddz:
                ry = -rx - rz
            else:
                rz = -rx - ry
            par[i] = idx[(int(rx), int(rz))]
        gx = float(self.grid.COL_SPACING) * (dq + 0.5 * dr)
        gy = float(self.grid.ROW_SPACING) * dr
        d_m = np.hypot(gx, gy) * _ph.LENGTH_UNIT_M
        c = (par, dist.astype(np.int64), d_m)
        self._sector_cache[key] = c
        return c

    def _lad_vid(self, j: int) -> np.ndarray:
        """
        Bladytetätheten (m² blad per m³) per cell i höjden `_SIKT_KANTER[j]`:
        `Σ blad_i / h_i` över plantor högre än höjden, med bladen jämnt fördelade
        från marken till plantans höjd. Bladen och höjden är tillväxtpassets
        (`self._kron`), alltså krontaket som ljusmodellen delade ljuset i; det
        står still mellan florapassen, och tabellerna räknas om när passet har
        gått. Före första passet räknas krontaket ur lagret.
        """
        kron = getattr(self, "_kron", None)
        if kron is None:
            store = self.store
            n = int(store.n)
            fl = np.flatnonzero(store.alive[:n] & (store.kind[:n] == 1))
            m = store.mass[fl].astype(np.float64)
            r = store.flora_root_mass[fl].astype(np.float64)
            shoot = np.maximum(0.0, m - np.minimum(m, r))
            st = store.structure[fl].astype(np.float64)
            sla = float(self.WP.leaf_area_per_kg)
            BK = float(self.WP.B_K)
            leaf = np.maximum(0.0, sla * shoot * (1.0 - st) / BK
                              - sla * store.flora_leaf_deficit[fl].astype(np.float64) / BK)
            c = store.cell_idx[fl].astype(np.int64)
            ok = (c >= 0) & (leaf > 0.0)
            kron = self._kron = (c[ok], leaf[ok], _ph.skott_hojd(shoot[ok], st[ok]))
        if getattr(self, "_lad_kron", None) is not kron:
            c, lf, h = kron
            h = np.maximum(1e-3, h)
            ok = lf > 0.0
            self._lad_kron = kron
            self._lad_pl = (np.asarray(c, dtype=np.int64)[ok], lf[ok] / h[ok], h[ok])
            self._lad_cache = {}
        L = self._lad_cache.get(j)
        if L is None:
            nc = int(self.grid.n_cells)
            c, w, h = self._lad_pl
            sel = h > self._SIKT_KANTER[j]
            L = np.bincount(c[sel], weights=w[sel], minlength=nc)[:nc]
            self._lad_cache[j] = L
        return L

    def _ogon(self, ag: list) -> np.ndarray:
        """
        Ögonhöjden per djur (`phenotype.ogonhojd_m`). Den som vid förra
        synrundan inte såg någon artfrände spanar: reser sig och ser från
        den högre höjden (0375).
        """
        M = np.fromiter((max(1e-6, a.body.M_wet()) for a in ag), dtype=np.float64, count=len(ag))
        sp = np.fromiter((int(getattr(a, "_cached_agent_hit", (0, 0, 0, -1, 0))[4]) <= 0 for a in ag),
                         dtype=bool, count=len(ag))
        return _ph.ogonhojd_m(M, sp)

    def _genomslapp(self, cells: np.ndarray, eyes: np.ndarray, r_max: int) -> np.ndarray:
        """
        Sannolikheten att en siktlinje i ögonhöjd når varje cell i grannskapet
        (0375, `docs/synens-axlar.md` 4). `cells` är `(n, m)` i offsettabellens
        ordning, med spegel mot randen.

        **Växterna** dämpar som de skuggar: genom en cell faller genomsläppet
        med `exp(−k · LAD(ögat) · L)`, med ljusmodellens `light_extinction` och
        cellens bredd `L` (halva i djurets egen cell). Målcellen räknas inte.
        **Terrängen** stänger linjen där marken längs vägen reser sig över den:
        målet, i ögonhöjd, syns om lutningen dit är minst den största lutningen
        till marken i cellerna emellan.
        """
        par, ring, d_m = self._sikt_kedja(r_max)
        n, m = cells.shape
        cc = np.clip(cells, 0, int(self.grid.n_cells) - 1)
        j = np.clip(np.searchsorted(self._SIKT_KANTER, eyes, side="right") - 1, 0,
                    self._SIKT_KANTER.size - 1)
        lad = np.empty((n, m), dtype=np.float64)
        for jj in np.unique(j):
            rows = np.flatnonzero(j == jj)
            lad[rows] = self._lad_vid(int(jj))[cc[rows]]
        L = float(self.grid.COL_SPACING) * _ph.LENGTH_UNIT_M
        k = float(self.WP.light_extinction)
        t_cell = np.exp(-k * lad * L)
        t_cell[:, ring == 0] = np.exp(-k * lad[:, ring == 0] * 0.5 * L)
        el = self.world.elevation
        if np.ndim(el):
            elev = np.asarray(el, dtype=np.float64)[cc] * _ph.LENGTH_UNIT_M
        else:
            elev = np.zeros((n, m))
        # Kedjan ring för ring i en numbakärna (0402, prestanda, bitlik med
        # den tidigare numpyvägen, som förde ut alla djur ring för ring med
        # fancy indexing över (n, m): 0,13 ms per anrop).
        key = ("sikt_ordning", int(r_max))
        ordning = self._sector_cache.get(key)
        if ordning is None:
            ordning = np.argsort(ring, kind="stable").astype(np.int64)
            self._sector_cache[key] = ordning
        return genomslapp_kernel(
            np.ascontiguousarray(t_cell), np.ascontiguousarray(elev),
            np.ascontiguousarray(np.asarray(eyes, dtype=np.float64)),
            np.asarray(d_m, dtype=np.float64), np.asarray(par, dtype=np.int64),
            np.asarray(ring, dtype=np.int64), ordning)

    def _sector_tables(self, r_max: int, S: int):
        """Offset, avstånd, sektorindex och vikt per cell i grannskapet. Cachad."""
        key = (int(r_max), int(S))
        cached = self._sector_cache.get(key)
        if cached is not None:
            return cached
        dq, dr = self.grid._within_offsets(int(r_max))
        dist = (np.abs(dq) + np.abs(dq + dr) + np.abs(dr)) // 2
        gx = float(self.grid.COL_SPACING) * (dq + 0.5 * dr)
        gy = float(self.grid.ROW_SPACING) * dr
        ang = np.arctan2(gy, gx) % (2.0 * math.pi)
        sec = np.floor(ang / (2.0 * math.pi) * S).astype(np.int64) % S
        sec[dist == 0] = -1
        w = (1.0 / (1.0 + dist.astype(np.float32))).astype(np.float32)
        cached = (dq, dr, dist, sec, w)
        self._sector_cache[key] = cached
        return cached

    def _nattens_lage(self, ctx: "StepCtx") -> None:
        """
        Vila och sömn efter solen (0391, användarens beslut 5 december,
        `docs/varldens-skala.md` 2.3). Klockan är soltid ur modellens tid,
        med dygnets början vid midnatt, läst i tickens mitt. Soluppgången och
        solnedgången ur dagslängden (`klimat.solens_upp_och_nedgang`).

        Sömnen ur tvåprocessmodellen (0393, `phenotype.somn_steg`): trycket
        per djur, tröskeln kalibrerad mot `somn_h_per_dygn` (mager våt massa),
        natten som sänker tröskeln och gryningen som väcker. Djuret vilar på
        natten och medan det sover. Ett djur som träder in i världen får
        jämviktens tryck för klockslaget (`somn_jamvikt`).

        Gäller bara när ticken är kortare än ett dygn. Vid dygnstick ryms
        natten i ticken som förut, och inget djur vilar: banan är bitlik.
        """
        dt = float(ctx.dt)
        if dt >= float(DYGN) * (1.0 - 1e-9) or not self.agents:
            if self._natt_aktiv:
                for a in self.agents:
                    a._vilar = False
                    a._sover = False
                self._natt_aktiv = False
            return
        import klimat as _kl
        t_mitt = float(ctx.t) - 0.5 * dt
        timme = ((t_mitt / float(DYGN)) % 1.0) * 24.0
        upp, ned = _kl.solens_upp_och_nedgang(
            float(self.WP.latitud), t_mitt, float(self.WP.year_len))
        natt = not (upp <= timme < ned)
        ag = self.agents
        M = np.array([a.body.M_lean_wet() for a in ag], dtype=np.float64)
        T = _ph.somn_h_per_dygn(M)
        tv, ts = _ph.somn_tau_h(M)
        H = _ph.somn_troskel(T, tv, ts)
        S = np.array([a._somn_S for a in ag], dtype=np.float64)
        sov = np.array([a._sover for a in ag], dtype=bool)
        vackt = np.array([a._vackt for a in ag], dtype=bool)
        S, sov = _ph.somn_steg(np.maximum(S, 0.0), sov, vackt, natt,
                               dt / float(DYGN) * 24.0, tv, ts, H)
        ny = np.array([a._somn_S < 0.0 for a in ag], dtype=bool)
        if ny.any():
            S0, sov0 = _ph.somn_jamvikt((timme - upp) % 24.0, ned - upp,
                                        T[ny], tv[ny], ts[ny], H[ny])
            S[ny] = S0
            sov[ny] = sov0
        for a, s_, v_ in zip(ag, S.tolist(), sov.tolist()):
            a._somn_S = s_
            a._sover = v_
            a._vilar = v_ or natt
        self._natt_aktiv = True

    def _kontaktrop(self, alive: list, sensing: list, nb_row: dict) -> None:
        """
        Kontaktkanalen (0376, `docs/synens-axlar.md` 4): ett sällskapligt djur
        som i synrundan inte ser någon artfrände har ropat sedan sin förra
        synrunda med sannolikheten `1 − exp(−soc_bias · ROP_TAKT_PER_DYGN ·
        Δt)`, Δt i dygn (0383; före 0383 `soc_bias` per synrunda), där
        `soc_bias = 2·sociability − 1`; ett asocialt ropar inte. Ropet hörs av
        varje annat djur där nivån (`phenotype.rop_niva_db`: sfärisk spridning
        och markens överdämpning) når hörseltröskeln. Den som hör flera rop
        tar det starkaste. Lyssnaren minns platsen i `_hort` tills den ser en
        artfrände, når platsen eller hör ett nytt rop.
        """
        rop = []
        t_nu = float(self.t)
        takt = float(_ph.ROP_TAKT_PER_DYGN) / float(DYGN)    # per månad
        for i in sensing:
            a = alive[i]
            t_forra = getattr(a, "_rop_t", None)
            dt_r = (t_nu - t_forra) if t_forra is not None else float(self.WP.dt)
            a._rop_t = t_nu
            if nb_row.get(i) is not None:
                continue
            # Det lugna eller sovande djuret ropar inte (0391).
            if a._vilar:
                continue
            sb = 2.0 * float(getattr(a.pheno, "sociability", 0.0)) - 1.0
            if sb > 0.0 and self.rng.random() < 1.0 - math.exp(-sb * takt * dt_r):
                rop.append(a)
        if not rop:
            return
        rx = self.ft.T[self.ft.rader(rop), K_X]; ry = self.ft.T[self.ft.rader(rop), K_Y]
        rid = np.array([int(a.id) for a in rop])
        lx = self.ft.T[self.ft.rader(alive), K_X]; ly = self.ft.T[self.ft.rader(alive), K_Y]
        lid = np.array([int(a.id) for a in alive])
        dx = rx[None, :] - lx[:, None]
        dy = ry[None, :] - ly[:, None]
        if self.grid.torus:
            ex, ey = float(self.grid.extent_x), float(self.grid.extent_y)
            dx -= ex * np.round(dx / ex)
            dy -= ey * np.round(dy / ey)
        r_m = np.hypot(dx, dy) * _ph.LENGTH_UNIT_M
        L = _ph.rop_niva_db(r_m)
        L[lid[:, None] == rid[None, :]] = -np.inf
        b = np.argmax(L, axis=1)
        hor = L[np.arange(len(alive)), b] >= _ph.HORSEL_TROSKEL_DB
        self._n_rop += len(rop)
        self._n_hort += int(hor.sum())
        for k in np.flatnonzero(hor):
            # Det lugna eller sovande djuret svarar inte (0391).
            if alive[k]._vilar:
                continue
            alive[k]._hort = (float(rx[b[k]]), float(ry[b[k]]), int(rid[b[k]]))

    def _acquire_neighbours(self, alive: list, idx: list,
                            alive_slots: np.ndarray | None = None) -> dict:
        """
        Närmaste synliga artfrände för varje sensande djur, i ett svep.

        Strålmarschen gick avståndssteg för avståndssteg och stråle för stråle
        med `grid.cell_of` per punkt. Den kostade mest när den *inte* hittade
        något, eftersom den då gick hela vägen ut — alltså mest i den glesa
        regim modellen ska lämna. Vid 200 djur var den 176 av sensingens 246
        mikrosekunder per djur.

        Här slås grannskapet upp mot ett faunaeget cellindex. Faunan är hundratal
        mot florans tiotusental, så ett eget index är litet och gör att uppslaget
        inte behöver sålla bort växter en och en. Kandidaterna är typiskt noll
        eller ett par per grannskap.

        Lokaliteten är oförändrad: kandidater hämtas ur celler inom
        synellipsens räckvidd, aldrig ur en global lista. Räckvidden är samma
        ellips som strålarna hade — r(θ) = r_front (1-e) / (1 - e cos θ) — så
        synfältet är fortsatt framåtriktat och den bakre blindzonen består.

        Skillnaden mot strålmarschen är att träffen nu är den *verkligt* närmaste
        inom räckhåll, inte den första som råkade ligga på en stråle. Strålarna
        hade hål mellan sig som växte med avståndet.
        """
        out: dict = {}
        if not idx:
            return out
        # Kontakten genom synen (0382): nollställs för varje sensande djur och
        # sätts i flockslingan nedan för dem som ser någon.
        for i in idx:
            alive[i]._sallskap = None

        fslots = np.asarray(self._fauna_slots(), dtype=np.int64)
        if fslots.size == 0:
            return out

        st = self.store
        fcells = st.cell_idx[fslots].astype(np.int64, copy=False)
        order = np.argsort(fcells, kind="stable")
        fcells_s = fcells[order]
        fslots_s = fslots[order]
        counts = np.bincount(fcells_s, minlength=int(self.grid.n_cells))

        AP0 = alive[idx[0]].AP
        step = float(AP0.ray_step)
        # Varje djur ser till sin egen synvidd (0235); kandidaterna hämtas ut
        # till den största (0476; före 0476 det första djurets, så att ett
        # djur med längre syn än det kapades).
        r_egen = np.fromiter(
            (float(alive[i].AP.ray_len_front) for i in idx), dtype=np.float64,
            count=len(idx),
        )
        r_top = max(1, int(round(float(r_egen.max()))))

        sub = [alive[i] for i in idx]
        n = len(sub)
        xs = self.ft.T[self.ft.rader(sub), K_X]
        ys = self.ft.T[self.ft.rader(sub), K_Y]
        # Djurens rader per slot (0462): parningskanalen, kurserna och
        # häckningsfasen läses ur tabellen per kandidat, i stället för ur
        # ordböcker byggda över alla levande djur varje tick. −1 för en slot
        # utan levande djur i passet.
        FT = self.ft.T
        rr_alla = self.ft.rader(alive)
        if alive_slots is None:
            alive_slots = np.fromiter((int(getattr(a, "store_slot", -1)) for a in alive),
                                      dtype=np.int64, count=len(alive))
        _sl_alla = np.asarray(alive_slots, dtype=np.int64)
        rad_slot = np.full(int(st.alive.shape[0]), -1, dtype=np.int64)
        _har = _sl_alla >= 0
        rad_slot[_sl_alla[_har]] = rr_alla[_har]
        rr_sub = rr_alla[np.asarray(idx, dtype=np.intp)]
        cell0 = self.grid.cell_of_many(xs, ys).astype(np.int64, copy=False)
        # Klippt och inte speglat: artfränden är en individ som går att möta,
        # och en spegelbild bortom randen är ingen (P10 steg 6). Sektorfälten
        # ser däremot omlandet speglat.
        cells = self.grid.cells_within_many(cell0, r_top).astype(np.int64, copy=False)

        occ = (cells >= 0) & (counts[np.maximum(cells, 0)] > 0)
        rows, cols = np.nonzero(occ)
        if rows.size == 0:
            return out

        # Ragged uppslag av de få bebodda cellerna.
        cc = cells[rows, cols]
        lo = np.searchsorted(fcells_s, cc, side="left")
        hi = np.searchsorted(fcells_s, cc, side="right")
        cnt = hi - lo
        tot = int(cnt.sum())
        if tot == 0:
            return out
        starts = np.zeros(cnt.size + 1, dtype=np.int64)
        np.cumsum(cnt, out=starts[1:])
        flat = np.repeat(lo - starts[:-1], cnt) + np.arange(tot, dtype=np.int64)
        cand_slot = fslots_s[flat]
        cand_row = np.repeat(rows, cnt)
        # Siktlinjen (0375): en kandidat syns när siktlinjens fasta tal är
        # under genomsläppet till dess cell (0384; före 0384 en ny dragning
        # per synrunda).
        cand_col = np.repeat(cols, cnt)
        _cs = self.grid.cells_within_many(cell0, r_top, spegel=True).astype(np.int64, copy=False)
        _tau = self._genomslapp(_cs, self._ogon(sub), r_top)
        _oga = _ogats_kod(xs, ys)
        _bx = st.pos_x[cand_slot].astype(np.float64, copy=False)
        _by = st.pos_y[cand_slot].astype(np.float64, copy=False)
        cand_syns = (_siktlinjens_tal(self.seed, _oga[cand_row], _ogats_kod(_bx, _by))
                     < _tau[cand_row, cand_col])

        ax = xs[cand_row]
        ay = ys[cand_row]
        bx = st.pos_x[cand_slot].astype(np.float64, copy=False)
        by = st.pos_y[cand_slot].astype(np.float64, copy=False)
        ex = float(self.grid.extent_x)
        ey = float(self.grid.extent_y)
        if self.grid.torus:
            dx = (bx - ax) % ex
            dy = (by - ay) % ey
            dx = np.where(dx > 0.5 * ex, dx - ex, dx)
            dy = np.where(dy > 0.5 * ey, dy - ey, dy)
        else:
            dx = bx - ax
            dy = by - ay
        dist = np.sqrt(dx * dx + dy * dy)

        heads = self.ft.T[self.ft.rader(sub), K_HEAD]
        self_ids = np.fromiter((int(a.id) for a in sub), dtype=np.int64, count=n)
        rel = (np.arctan2(dy, dx) - heads[cand_row]) % (2.0 * math.pi)

        # Ett synfält, inte två. Individidentifieringen ärvde strålmodellens
        # ellips från 0085, medan världskanalerna sedan 0084 läser en cirkel
        # via `cells_within_many`. Samma djur hade därmed två olika synfält för
        # artfränder: aggregatet såg dem i en cirkel med radie tio, identiteten
        # bara i ellipsen — tio framåt, sju åt sidan, 5,4 bakåt. Ett djur kunde
        # känna att det fanns artfränder rakt bakom sig utan att kunna
        # identifiera någon av dem, och de två kanalerna gick inte att jämföra.
        #
        # Den framåtriktade biasen var motiverad för jakt och födosök, men
        # födosöket använder den inte längre. Ellipsen påverkade i praktiken
        # ingenting utom vilka artfränder som kunde identifieras, och för
        # flockning är den aktivt skadlig: en flockkamrat färdas jämsides, och
        # där var räckvidden kortast.
        #
        # Kvar är en enda parameter för synvidd; `ray_eccentricity` togs bort
        # med strålmodellens övriga rester i 0479.

        # **Varje djur ser till sin egen synvidd (0235).**
        #
        # Här låg ett räckviddstak, `_sense_m_eff`, ärvt från strålmodellen där
        # det sparade strålmarsch: `j_det + 3` celler när en artfrände var nära
        # och **tre celler så fort föda fanns nära** — alltså nästan jämt.
        # Uppmätt hade 71 procent av pingarna det läget, och av alla episoder
        # där ett djur var inom ett annats synvidd fick bara 24 procent en ping
        # som nådde det. Se `docs/arkiv/sensingen-mot-rorelsen.md`.
        #
        # Taket sparade ingen beräkning: kandidaterna hämtas ut till `r_top`
        # oavsett och filtreras här. Kvar är djurets egen `ray_len_front`,
        # samma tal som taket gav i tomgångsläget (`m_full · ray_step`).
        r_lim = r_egen[cand_row]

        # Parningsvillig som egen sökkanal.
        #
        # Detektionen var odiskriminerande: närmaste artfrände oavsett
        # tillstånd, och filtret på parningsvillighet kom först efteråt i
        # `_resolve_detected_agent`. Var den närmaste ovillig hade djuret ingen
        # partner alls — även om en villig stod tio procent längre bort. Det är
        # defekten `docs/arkiv/rorelsens-arkitektur.md` beskriver: fel granne närmast
        # blockerar parningsdriften.
        #
        # Med 32,7 procent grannbyten mellan på varandra följande detektioner
        # byttes målet dessutom under approachen. En villig partner byter inte
        # tillstånd varje tick, så en egen kanal ger något stabilt att hålla
        # fast vid under de åtta till fyrtio tick det tar att sluta avståndet.
        #
        # Biologiskt är det en separat perceptuell kanal och inte en genväg:
        # läten, dofter och uppvisning är evolverade just för att vara märkbara
        # på avstånd. Lokaliteten är orörd — samma celler, samma synellips.
        #
        # **Villig räcker inte; rollen ska vara den andra (0237).** Kanalen
        # prioriterade närmaste villiga oavsett roll. Uppmätt pekade träffen på
        # en komplementär partner i 7 procent av redo-tickarna, mot 36 procent
        # då en sådan fanns inom synhåll — djuret låste på en artfrände med
        # samma roll, som det inte kan para sig med. Samma princip som 0177:
        # ett djur ska inte styra mot det omöjliga. Se
        # `docs/arkiv/sensingen-mot-rorelsen.md`.
        want_mate = FT[rr_sub, _ft_mod.K_MATING_MODE] != 0.0
        seeker_role = FT[rr_sub, _ft_mod.K_BEARARE] != 0.0
        cand_ready = np.zeros(cand_slot.size, dtype=bool)
        if want_mate.any():
            _cr = rad_slot[cand_slot]
            _ch = _cr >= 0
            cand_role = np.zeros(cand_slot.size, dtype=bool)
            cand_ready[_ch] = FT[_cr[_ch], _ft_mod.K_MATING_MODE] != 0.0
            cand_role[_ch] = FT[_cr[_ch], _ft_mod.K_BEARARE] != 0.0
            cand_ready &= cand_role != seeker_role[cand_row]

        ok = (
            cand_syns
            & (dist > 0.0)
            & (dist <= r_lim)
            & (st.id[cand_slot].astype(np.int64, copy=False) != self_ids[cand_row])
            & (st.id[cand_slot] > 0)
            & (st.alive[cand_slot])
            & (st.kind[cand_slot] == 0)
        )
        if not np.any(ok):
            return out

        cand_row = cand_row[ok]
        cand_slot = cand_slot[ok]
        dist = dist[ok]
        rel = rel[ok]
        cand_ready = cand_ready[ok]

        # Ett parningsberett djur söker närmaste **villiga av den andra
        # rollen**; övriga söker närmaste artfrände. Sorteringsnyckeln gör det
        # utan en andra gather: övriga kandidater läggs efter de villiga
        # komplementära för sökare i parningsläge.
        prio = np.zeros(dist.size, dtype=np.float64)
        seeker_ready = want_mate[cand_row]
        prio[seeker_ready & ~cand_ready] = 1.0

        # Följ samma individ. Valet var alltid "närmaste artfrände", och
        # närmaste granne är en instabil referens: två djur på snarlikt avstånd
        # byter plats i rangordningen vid minsta rörelse.
        #
        # Uppmätt: 32,8 procent grannbyte mellan på varandra följande
        # detektioner vid fart 37,5, och 32,9 procent vid 23,2 — helt
        # oberoende av samplingstätheten, som samtidigt förbättrades en
        # tredjedel. Det är alltså inte perceptionen som är för gles utan
        # måttet som är instabilt.
        #
        # Följden är att den sociala reflexen svänger mot A, sedan B, sedan A.
        # Amplituden är stor — median 0,128 i styrkommandot, aldrig mättad —
        # men riktningen inkoherent, och kohesionskvoten mot Poisson har legat
        # på 1,0 genom fyra patchar.
        #
        # Ändringen gör den tidigare följda individen till förstahandsval så
        # länge den är synlig. Målet blir stabilt över hela mötet i stället för
        # att bytas var tredje gång. Ballerini m.fl. 2008 visade att starar
        # följer bestämda grannar över tid snarare än de närmaste.
        #
        # Ingen global koordination: samma celler, samma synellips, samma
        # gather. Bara valet inom grannskapet ändras.
        prev = np.zeros(n, dtype=np.int64)
        for k, i in enumerate(idx):
            prev[k] = int(getattr(alive[i], "_follow_id", 0) or 0)
        if np.any(prev > 0):
            same = st.id[cand_slot].astype(np.int64, copy=False) == prev[cand_row]
            # Halvt steg: går före andra kandidater med samma parningsprioritet,
            # men parningsvillighet väger tyngre än vanan.
            prio[same] -= 0.5

        # Flocken som relation, inte som ögonblicksurval.
        #
        # "Alla inom synhåll" ger en flock som byter medlemmar varje gång någon
        # passerar: två flockar som möts smälter omedelbart samman, och en
        # ensam vandrare fångas av den första grupp den korsar. Det finns ingen
        # identitet över tid.
        #
        # Med minne byggs medlemskapet upp — affiniteten stiger vid varaktig
        # närhet och avtar när man skiljs åt. En främling som passerar får låg
        # vikt tills den varit där ett tag. Det ger flockar som håller ihop
        # genom möten, delas när de dras isär och gradvis blandas i stället för
        # att slås samman. Medlemskapsmatrisen *är* flocken och går att mäta.
        #
        # Kohesionen behåller det täta per-cell-fältet — att dras mot där det
        # finns artfränder alls är rimligt även för icke-medlemmar — medan
        # alignment blir medlemsviktad. Det ger en naturlig asymmetri: man dras
        # mot främlingar men följer bara sina egna.
        #
        # Aggregatet i `_build_sector_percept` kan inte viktas per observatör,
        # eftersom alla läser samma fält. Därför räknas alignment här, över
        # varje djurs egna kandidater — listan finns redan.
        # Kandidatens rad och kurs (0462); raden −1 för en kandidat utan
        # levande djur i passet, som förut saknades i `head_of`.
        _c_rad = rad_slot[cand_slot]
        c_rad = _c_rad.tolist()
        c_head = FT[np.maximum(_c_rad, 0), K_HEAD].tolist()

        self._flockslinga(alive, idx, rr_sub, cand_slot, cand_row, c_rad,
                          c_head, n)

        # Närmaste per djur: sortera på (rad, prioritet, avstånd).
        srt = np.lexsort((dist, prio, cand_row))
        cand_row = cand_row[srt]
        cand_slot = cand_slot[srt]
        dist = dist[srt]
        rel = rel[srt]
        first = np.ones(cand_row.size, dtype=bool)
        first[1:] = cand_row[1:] != cand_row[:-1]
        sel = np.flatnonzero(first)

        for k in sel:
            r = int(cand_row[k])
            s_ = int(cand_slot[k])
            d = float(dist[k])
            j = min(int(d / max(step, 1e-9)), 10_000)
            alive[idx[r]]._follow_id = int(st.id[s_])
            out[idx[r]] = (
                1.0,
                float(rel[k] / (2.0 * math.pi)),
                float(d / max(float(r_egen[r]), 1e-9)),
                int(j),
                s_,
                int(st.id[s_]),
            )
        return out

    def _flockslinga(self, alive, idx, rr_sub, cand_slot, cand_row, c_rad,
                     c_head, n) -> None:
        """
        Flockens relation vid synrundan (0373, 0379, 0382, häckningsfasen):
        affiniteten och var kamraterna sågs, kontakten och flockens kurs,
        och dragningen mot kamraternas fas, för varje sensande djur i ordning.

        Pythonslingan (`_flockslinga_python`) äger semantiken; kärnan
        (`flock_karna.flock_kernel`, 0464) gör samma steg över flockens
        kanttabell när `FLOCK_I_KARNA` är på och världen inte är en torus.
        `runs/takter/flockkoll.py` jämför dem.
        """
        if FLOCK_I_KARNA and not self.grid.torus:
            self._flockslinga_karna(alive, idx, rr_sub, cand_slot, cand_row,
                                    c_rad, c_head, n)
        else:
            self._flockslinga_python(alive, idx, rr_sub, cand_slot, cand_row,
                                     c_rad, c_head, n)

    def _flockslinga_karna(self, alive, idx, rr_sub, cand_slot, cand_row,
                           c_rad, c_head, n) -> None:
        """`_flockslinga_python` i `flock_karna.flock_kernel` (0464)."""
        st = self.store
        order_r = np.argsort(cand_row, kind="stable")
        bounds = np.searchsorted(cand_row[order_r], np.arange(n + 1))
        lo = np.ascontiguousarray(bounds[:-1], dtype=np.int64)
        hi = np.ascontiguousarray(bounds[1:], dtype=np.int64)
        c_slot = cand_slot[order_r]
        c_id = st.id[c_slot].astype(np.int64)
        c_px = st.pos_x[c_slot].astype(np.float64)
        c_py = st.pos_y[c_slot].astype(np.float64)
        c_rad_o = np.ascontiguousarray(np.asarray(c_rad, dtype=np.int64)[order_r])
        c_head_o = np.ascontiguousarray(np.asarray(c_head, dtype=np.float64)[order_r])
        P = self._parametrar(alive, self.ft.rader(alive))
        pull = np.ascontiguousarray(P[rr_sub, _P_BPULL])
        # Bredden räcker för en ny kant per kandidat som inte redan är en
        # kamrat. Inte vidare än så: varje svep över kanterna betalar för
        # bredden (mätt: ett bredare block gjorde beslutet och följandet
        # 2 ms långsammare vardera).
        FB = self.ft.FB
        upptagna = ((FB.OF[rr_sub] > 0) | (FB.OS[rr_sub] > 0)).sum(axis=1)
        c_r = np.repeat(np.arange(rr_sub.size), hi - lo)
        ny = ~(FB.ID[rr_sub[c_r]] == c_id[:, None]).any(axis=1)
        behov = int((upptagna + np.bincount(c_r[ny], minlength=rr_sub.size)).max()) \
            if rr_sub.size else 0
        if behov > FB.bredd:
            b = FB.bredd
            while b < behov:
                b *= 2
            self.ft.vidga_flock(b)
            FB = self.ft.FB
        seq = np.array([_ft_mod._ORDNING[0]], dtype=np.int64)
        fk.flock_kernel(
            self.ft.T, np.ascontiguousarray(rr_sub, dtype=np.int64), lo, hi,
            c_id, c_px, c_py, c_rad_o, c_head_o, pull,
            FB.ID, FB.W, FB.S, FB.OF, FB.OS, seq,
            K_X, K_Y, K_HEAD, _ft_mod.K_BREED_PHASE, _ft_mod.K_FLOCK_T,
            _ft_mod.K_SALL_K, _ft_mod.K_SALL_X, _ft_mod.K_SALL_Y,
            _ft_mod.K_SALL_FINNS, _ft_mod.K_FA_X, _ft_mod.K_FA_Y,
            _ft_mod.K_FA_FINNS,
            float(self.t), float(self.WP.dt),
            float(self.PP.flock_tau_upp_dygn) * float(DYGN),
            float(self.PP.flock_tau_ned_dygn) * float(DYGN), 0.05)
        _ft_mod._ORDNING[0] = int(seq[0])

    def _flockslinga_python(self, alive, idx, rr_sub, cand_slot, cand_row,
                            c_rad, c_head, n) -> None:
        """Flockens relation vid synrundan, djur för djur; äger semantiken."""
        st = self.store
        FT = self.ft.T
        tau_upp = float(self.PP.flock_tau_upp_dygn) * float(DYGN)
        tau_ned = float(self.PP.flock_tau_ned_dygn) * float(DYGN)
        t_nu = float(self.t)
        floor = 0.05
        order_r = np.argsort(cand_row, kind="stable")
        bounds = np.searchsorted(cand_row[order_r], np.arange(n + 1))
        for r in range(n):
            a = alive[idx[r]]
            fl = getattr(a, "_flock", None)
            if fl is None:
                fl = {}
                a._flock = fl
            # Var kamraten sågs senast och vart den gick (0373): flockens
            # minne, med samma livslängd som affiniteten.
            sett = getattr(a, "_flock_sett", None)
            if sett is None:
                sett = {}
                a._flock_sett = sett
            # Tiden sedan djurets förra synrunda (0379); vid den första en tick.
            t_forra = getattr(a, "_flock_t", None)
            dt_r = (t_nu - t_forra) if t_forra is not None else float(self.WP.dt)
            a._flock_t = t_nu
            rad = order_r[bounds[r]:bounds[r + 1]]
            sedda = {int(st.id[int(cand_slot[t])]) for t in rad}
            f_ned = math.exp(-dt_r / tau_ned)
            f_upp = math.exp(-dt_r / tau_upp)
            for k in list(fl):
                if k in sedda:
                    continue
                v = fl[k] * f_ned
                if v < floor:
                    del fl[k]
                    sett.pop(k, None)
                else:
                    fl[k] = v
            hx = hy = 0.0
            # Kontakten (0382, `docs/synens-axlar.md` 11, steg b): summan av
            # affiniteten till dem djuret ser, och platsen de står på viktad
            # med den. En främling väger lite, en kamrat mycket.
            s_kont = 0.0
            kx = ky = 0.0
            for t in rad:
                sl = int(cand_slot[t])
                cid = int(st.id[sl])
                w = 1.0 - (1.0 - fl.get(cid, 0.0)) * f_upp
                fl[cid] = w
                h = c_head[t] if c_rad[t] >= 0 else None
                sett[cid] = (float(st.pos_x[sl]), float(st.pos_y[sl]),
                             float(h) if h is not None else float("nan"))
                if h is not None:
                    hx += w * math.cos(h)
                    hy += w * math.sin(h)
                ddx = float(st.pos_x[sl]) - float(a.x)
                ddy = float(st.pos_y[sl]) - float(a.y)
                if self.grid.torus:
                    _ex, _ey = float(self.grid.extent_x), float(self.grid.extent_y)
                    ddx -= _ex * round(ddx / _ex)
                    ddy -= _ey * round(ddy / _ey)
                s_kont += w
                kx += w * ddx
                ky += w * ddy
            if s_kont > 0.0:
                a._sallskap = (min(1.0, s_kont), float(a.x) + kx / s_kont,
                               float(a.y) + ky / s_kont)
            ch = math.cos(-float(a.heading)); sh_ = math.sin(-float(a.heading))
            a._flock_align = (hx * ch - hy * sh_, hx * sh_ + hy * ch)

            # Social synkronisering av häckningsfasen, viktad med samma
            # affinitet. Faser är cirkulära och måste medelvärdesbildas som
            # vektorer. Dragningen sker mot dem djuret verkligen umgås med,
            # så varje flock konvergerar mot sin egen fas — vilket ger
            # reproduktiv isolering mellan grupper utan att koda den.
            pull = float(getattr(a.pheno, "breed_pull", 0.0))
            if pull > 1e-6:
                px = py = 0.0
                for t in order_r[bounds[r]:bounds[r + 1]]:
                    sl = int(cand_slot[t])
                    # Fasen läses levande ur tabellen: dragningen ovan har
                    # kanske redan flyttat kamratens fas i den här synrundan.
                    ro = c_rad[t]
                    if ro < 0:
                        continue
                    w = fl.get(int(st.id[sl]), 0.0)
                    if w <= 0.0:
                        continue
                    ang = 2.0 * math.pi * FT.item(ro, _ft_mod.K_BREED_PHASE)
                    px += w * math.cos(ang)
                    py += w * math.sin(ang)
                if abs(px) + abs(py) > 1e-12:
                    own = float(getattr(a, "_breed_phase_real", a.pheno.breed_phase))
                    tgt = math.atan2(py, px) / (2.0 * math.pi)
                    d_ = (tgt - own + 0.5) % 1.0 - 0.5      # kortaste vägen runt
                    a._breed_phase_real = (own + pull * d_) % 1.0


    def _step_sense_system(
        self,
        ctx: "StepCtx",
    ) -> SenseBatch:
        """
        Kör sensing/input-byggande för alla levande agenter.
    
        Returnerar ett explicit batch-objekt för nästa pass.
        """
        alive: list[Agent] = [a for a in self.agents if a.body.alive]
        alive_slots = np.asarray([int(a.store_slot) for a in alive], dtype=np.int32)

        if PARNING_I_SVEP and alive:
            self._parningslaget_i_svep(alive, alive_slots)
        for a in (() if PARNING_I_SVEP else alive):
            a._mating_mode = self._mating_mode_slot(a.store_slot)
            a._repro_cd_s = float(self.store.repro_cd[int(a.store_slot)])
            # Parningsläget låser på när djuret är vaket (0401): ett djur som
            # vaknar i parningsläge pingar direkt, i stället för att vänta ut
            # schemat från natten (`Agent._update_sensing_schedule`).
            if a._mating_mode and not a._vilar:
                a._sense_cd = 0
        
        if not alive:
            return SenseBatch(
                alive=[],
                alive_slots=np.zeros((0,), dtype=np.int32),
                X=np.zeros((0, 0), dtype=np.float32),
                BC_list=[],
            )
    
        n = len(alive)
        in_dim = int(alive[0].genome.layer_sizes[0])
        X = np.empty((n, in_dim), dtype=np.float32)
    
        BC_list: list[tuple[float, float]] = [(0.0, 0.0)] * n
    
        # Sektorpercepten byggs bara för dem som faktiskt sensar den här
        # ticken. Cachevägen rör den inte, och att räkna för alla vore tre
        # gånger för mycket arbete vid nuvarande sensingfrekvens.
        sensing = [i for i, a in enumerate(alive) if int(a._sense_cd) <= 0]
        secB = secC = None
        if sensing:
            secB, secC, secT, secF, secHX, secHY = self._build_sector_percept(
                [alive[i] for i in sensing])
        sec_row = {}
        for k, i in enumerate(sensing):
            sec_row[i] = (secB[k], secC[k])
            alive[i]._temp_sectors = secT[k]
            alive[i]._soc_sectors = (secF[k], secHX[k], secHY[k])
        if sensing:
            # Sektorernas summor (0457), en gång per synrunda: värmens
            # gradient och sällskapets tyngdpunkt och kurs, samma tal som
            # djuret cachar i `_varme_grad` och `_soc_summa`, i svep.
            # Summorna radvis ger samma bitar som djur för djur (prövat för
            # 1–33 sektorer); `anspravkkoll.py` vaktar det.
            _rs = self.ft.rader([alive[i] for i in sensing])
            _FTs = self.ft.T
            _St = int(secT.shape[1])
            _FTs[_rs, _ft_mod.K_VG_N] = _St
            if _St:
                _angT = (np.arange(_St) + 0.5) * (2.0 * math.pi / _St)
                _dev = (np.asarray(secT, dtype=np.float64)
                        - np.mean(secT, axis=1).astype(np.float64)[:, None])
                _FTs[_rs, _ft_mod.K_VG_X] = np.sum(_dev * np.cos(_angT), axis=1)
                _FTs[_rs, _ft_mod.K_VG_Y] = np.sum(_dev * np.sin(_angT), axis=1)
            _Ss = int(secF.shape[1])
            _FTs[_rs, _ft_mod.K_SS_N] = _Ss
            if _Ss:
                _angS = (np.arange(_Ss) + 0.5) * (2.0 * math.pi / _Ss)
                _wS = np.asarray(secF, dtype=np.float64)
                _FTs[_rs, _ft_mod.K_SS_CX] = np.sum(_wS * np.cos(_angS), axis=1)
                _FTs[_rs, _ft_mod.K_SS_CY] = np.sum(_wS * np.sin(_angS), axis=1)
                _FTs[_rs, _ft_mod.K_SS_HX] = np.sum(secHX, axis=1)
                _FTs[_rs, _ft_mod.K_SS_HY] = np.sum(secHY, axis=1)
            # Sällskapet syns (0440): summan av sektorfältet är positiv, som
            # rörelsen prövar det. Fältet är icke-negativt, så summans
            # ordning spelar ingen roll.
            self.ft.T[self.ft.rader([alive[i] for i in sensing]),
                      _ft_mod.K_SOC_SER] = secF.sum(axis=1) > 0.0
        # Tomt uppslag betyder "ingen artfrände inom räckhåll", inte "ej
        # beräknat". Utan den skillnaden faller just de djur som inget ser
        # tillbaka på strålmarschen — och det är precis de dyraste fallen.
        nb_row = {i: None for i in sensing}
        if sensing:
            nb_row.update(self._acquire_neighbours(alive, sensing, alive_slots))
            self._kontaktrop(alive, sensing, nb_row)

        if SINNEN_I_SVEP:
            return self._sinnen_i_svep(alive, alive_slots, sensing,
                                       sec_row, nb_row)

        for i, a in enumerate(alive):
            x_in, B0, C0 = a.build_inputs(self.world, rng=self.rng,
                                          sectors=sec_row.get(i),
                                          neighbour=nb_row.get(i, False))
    
            if x_in is None:
                X[i] = 0.0
                BC_list[i] = (0.0, 0.0)
                self._emit_step_if_tracked(self.t, a, 0.0, 0.0)
                continue
    
            X[i] = x_in
            BC_list[i] = (float(B0), float(C0))
            self._emit_step_if_tracked(self.t, a, float(B0), float(C0))
    
        return SenseBatch(
            alive=alive,
            alive_slots=alive_slots,
            X=X,
            BC_list=BC_list,
        )
        
    def _parningslaget_i_svep(self, alive, alive_slots) -> None:
        """
        Början av sinnespasset för alla djur på en gång (0460, prestanda,
        bitlik med `_mating_mode_slot` djur för djur): parningsläget,
        avsvalningen som djuret ser den, och upplåsningen av sinnena för
        det vakna djuret i parningsläge.

        Villkoren är `_mating_mode_slot`:s, läst ur store över djurens
        slotar: levande fauna, inte dräktig, avsvalningen ute och massan
        över mognadens gräns (parametermatrisen). Säsongsgrinden räknas i
        `sinne_karna.sasong_kernel`. Uppslaget av djuret ur sloten
        (`_agent_for_slot`) görs inte: djuren i passet är levande och
        sitter på sin slot, vilket `runs/takter/parningkoll.py` prövar.
        """
        st = self.store
        FT = self.ft.T
        rr = self.ft.rader(alive)
        P = self._parametrar(alive, rr)
        sl = alive_slots.astype(np.intp)
        ok = (sl >= 0) & (sl < int(st.n))
        sl = np.where(ok, sl, 0)
        rcd = st.repro_cd[sl]
        ok &= st.alive[sl].astype(np.bool_)
        ok &= st.kind[sl] == 0
        ok &= ~st.gestating[sl].astype(np.bool_)
        ok &= ~(rcd > 0.0)
        ok &= ~(st.mass[sl] < P[rr, _P_MREPRO])
        yl = max(1e-9, float(getattr(self.WP, "year_len", 12.0)))
        ph0 = float(getattr(self.WP, "season_phase0", 0.0))
        frac = ((float(self.t) / yl) - ph0) % 1.0
        mm = np.empty(len(alive), dtype=np.bool_)
        sk.sasong_kernel(ok, np.ascontiguousarray(P[rr, _P_BSYNC]),
                         np.ascontiguousarray(FT[rr, _ft_mod.K_BREED_PHASE]),
                         frac, mm)
        FT[rr, _ft_mod.K_MATING_MODE] = mm
        FT[rr, _ft_mod.K_REPRO_CD_S] = st.repro_cd[alive_slots]
        las = rr[mm & (FT[rr, _ft_mod.K_VILAR] == 0.0)]
        FT[las, _ft_mod.K_SENSE_CD] = 0.0

    def _sinnen_i_svep(self, alive, alive_slots, sensing, sec_row,
                       nb_row) -> SenseBatch:
        """
        Slutet av sinnespasset med cachevägen i svep (0459, prestanda,
        bitlik med `Agent.build_inputs` djur för djur).

        De djur som har en synrunda (`sensing`) går genom `build_inputs` i
        djurens ordning, som förut: bara de drar slumptal. De andra tar
        cachevägen, som bara läser och skriver djurets egen rad och därför
        kan göras före dem, för alla på en gång (`_sinnenas_cachevag`).
        Nätets indata är sedan raderna i `FaunaTabell.X`.
        """
        rr = self.ft.rader(alive)
        hit = np.zeros(len(alive), dtype=np.bool_)
        if sensing:
            hit[np.asarray(sensing, dtype=np.intp)] = True
        rc = rr[~hit]
        if rc.size:
            # Hungerns kärna läser parametermatrisen; nya djur får sin rad
            # räknad här i stället för i beslutspasset. Talen beror bara på
            # fenotypen och `AP`.
            self._parametrar(alive, rr)
            self._sinnenas_cachevag(rc)
        for i in sensing:
            alive[i].build_inputs(self.world, rng=self.rng,
                                  sectors=sec_row.get(i),
                                  neighbour=nb_row.get(i, False))
        FT = self.ft.T
        B0 = FT[rr, _ft_mod.K_CACHED_B0].tolist()
        C0 = FT[rr, _ft_mod.K_CACHED_C0].tolist()
        if self.track_step_id is not None:
            for i, a in enumerate(alive):
                self._emit_step_if_tracked(self.t, a, B0[i], C0[i])
        return SenseBatch(
            alive=alive,
            alive_slots=alive_slots,
            X=self.ft.X[rr],
            BC_list=list(zip(B0, C0)),
        )

    def _sinnenas_cachevag(self, rc: np.ndarray) -> None:
        """
        `Agent._build_inputs_from_cache` för raderna `rc` på en gång
        (0459): nedräkningen, hungern (`kropp_karna.hunger_kernel`, som
        beslutspasset sedan 0451), tröttheten och skadan på sina platser i
        nätets indata, och spåret med samma float32-uttryck som djuret
        räknar. Minnet (`_h`) ligger redan i raden.
        """
        FT = self.ft.T
        FX = self.ft.X
        P = self.ft.P
        FT[rc, _ft_mod.K_SENSE_CD] -= 1.0
        hu = np.empty(rc.size, dtype=np.float64)
        kk.hunger_kernel(np.ascontiguousarray(FT[rc, _ft_mod.KB0:_ft_mod.KB1]),
                         np.ascontiguousarray(P[rc, _PK0:_PK1]), _KROPP_K, hu)
        Xc = FX[rc]
        Xc[:, 6] = hu
        Xc[:, 7] = FT[rc, _ft_mod.KB0 + kk.S_FG]
        Xc[:, 20] = FT[rc, _ft_mod.KB0 + kk.S_D]
        a = 0.06
        Xc[:, _ft_mod.X_SPAR0:_ft_mod.X_SPAR1] = (
            (1.0 - a) * Xc[:, _ft_mod.X_SPAR0:_ft_mod.X_SPAR1] + a * Xc[:, :8])
        FX[rc] = Xc

    def _step_decision_system(
        self,
        ctx: "StepCtx",
        sense_batch: SenseBatch,
    ) -> DecisionBatch:
        """
        Kör decision-systemet för de agenter som redan passerat sensing:
          - policy-forward
          - action planning
    
        Returnerar ett explicit batch-objekt för move_system.
        """
        alive = sense_batch.alive
        X = sense_batch.X
        BC_list = sense_batch.BC_list
        alive_slots = sense_batch.alive_slots
    
        if not alive:
            return DecisionBatch(
                plans=[],
                plan_slots=np.zeros((0,), dtype=np.int32),
            )
    
        groups: dict[tuple, list[int]] = {}
        for i, a in enumerate(alive):
            groups.setdefault(a._policy_key, []).append(i)
    
        out_dim = int(alive[0].genome.layer_sizes[-1])
        Y = np.zeros((X.shape[0], out_dim), dtype=np.float32)
    
        for key, idxs in groups.items():
            bank = self._banks[key]
            idxs_arr = np.asarray(idxs, dtype=np.int32)
            H = X[idxs_arr]
            slots = np.asarray([alive[i]._policy_slot for i in idxs], dtype=np.int32)
    
            L = len(bank.W)
            for li in range(L):
                W = bank.W[li][slots]
                b = bank.b[li][slots]
                Z = np.einsum("noi,ni->no", W, H) + b
                H = self._act_hidden(Z, bank.act) if li < L - 1 else Z
    
            Y[idxs_arr] = H

        plans = []
        plan_slots: list[int] = []

        if not AVKODA_SAMLAT:
            for i, a in enumerate(alive):
                B0, C0 = BC_list[i]
                plan = a.plan_actions(self.world, ctx, Y[i], B0, C0)
                plans.append((a, plan))
                plan_slots.append(int(alive_slots[i]))
            return DecisionBatch(
                plans=plans,
                plan_slots=np.asarray(plan_slots, dtype=np.int32),
            )

        # Nätets utdata avkodas för alla djur på en gång (0411, prestanda,
        # bitlik): samma tanh och sigmoider som `_split_recurrent_output` och
        # `_decode_action_outputs` gör rad för rad. Numpys float32-tanh och
        # float64-exp ger samma bitar för en matris som för ett tal (prövat
        # på 5 000 slumpade rader, numpy 2.4.2); bitprovet vaktar resten.
        _T = np.tanh(Y)
        _Sa = 1.0 / (1.0 + np.exp(-Y[:, 1:5].astype(np.float64)))
        _S = _Sa.tolist()
        _turn = _T[:, 0].tolist()
        if (BESLUT_I_KARNA and not self.grid.torus
                and getattr(self.world, "drainage", None) is not None):
            return self._beslut_i_karna(ctx, alive, alive_slots, BC_list,
                                        _T, _Sa, _S, _turn)
        for i, a in enumerate(alive):
            B0, C0 = BC_list[i]
            _h_dim = int(a._h.shape[0])
            if _h_dim > 0:
                _o = int(a.OUT_DIM)
                a._h = _T[i, _o:_o + _h_dim].copy()
            _s = _S[i]
            avkodat = (_turn[i], _s[0], 1.0 - _s[1], 1.0 - _s[2], _s[3])
            plan = a.plan_actions(self.world, ctx, Y[i], B0, C0, avkodat=avkodat)
            plans.append((a, plan))
            plan_slots.append(int(alive_slots[i]))
        
        return DecisionBatch(
            plans=plans,
            plan_slots=np.asarray(plan_slots, dtype=np.int32),
        )

    def _beslut_i_karna(self, ctx: "StepCtx", alive, alive_slots, BC_list,
                        _T, _Sa, _S, _turn) -> DecisionBatch:
        """
        Beslutspasset med valet och efterarbetet i kärnan (P12 E4a, 0433,
        prestanda, bitlik med `Agent.plan_actions` djur för djur).

        1. Varje djur samlar sina anspråk i `Agent._plan_fore_valet`, i
           djurens ordning. Inget där läser ett annat djurs val, så valen kan
           göras efteråt.
        2. `beslut_karna.valj_alla` väljer vinnaren, vägen och gör
           efterarbetet för alla djur.
        3. Utfallet skrivs i djuren i deras ordning, i samma följd som
           `plan_actions` skriver: först valet (`_dir_prof`, `_sittande`,
           `_bunden_*`), sedan instrumentens krok, sedan `_vackt`,
           `_dir_food` och `_dir_vinnare`.

        `_dir_food` är en vy i en matris som är ny varje tick; ingen skriver
        i den.
        """
        w = self.world
        # Temperaturen där djuren står och hungern, i svep (0452). Inget i
        # `_plan_fore_valet` ändrar läget eller kroppen, så talen är de som
        # djuren hade räknat ett och ett.
        FT = self.ft.T
        rr = self.ft.rader(alive)
        _n = len(alive)
        P = self._parametrar(alive, rr)
        _cl = self.grid.cell_of_many_spegel(FT[rr, K_X], FT[rr, K_Y])
        _off = w._T_offset
        if isinstance(_off, np.ndarray):
            _tloc = float(w.T_air) + _off[_cl].astype(np.float64)
        else:
            _tloc = np.full(_n, float(w.T_air) + float(_off), dtype=np.float64)
        _hu = np.empty(_n, dtype=np.float64)
        kk.hunger_kernel(np.ascontiguousarray(FT[rr, _ft_mod.KB0:_ft_mod.KB1]),
                         np.ascontiguousarray(P[rr, _PK0:_PK1]), _KROPP_K, _hu)
        for i, a in enumerate(alive):
            _h_dim = int(a._h.shape[0])
            if _h_dim > 0:
                _o = int(a.OUT_DIM)
                a._h = _T[i, _o:_o + _h_dim].copy()
        A, nA = self._anspravk_i_svep(ctx, alive, alive_slots, rr, P, _tloc,
                                      _hu, _turn, _S)

        # Nätets avkodade utdata som `plan_actions` får dem:
        # (thrust, allow_move, allow_eat, explore_drive).
        T4 = np.empty((len(alive), 4), dtype=np.float64)
        T4[:, 0] = _Sa[:, 0]
        T4[:, 1] = 1.0 - _Sa[:, 1]
        T4[:, 2] = 1.0 - _Sa[:, 2]
        T4[:, 3] = _Sa[:, 3]
        # Djurens rader ur tabellen (0435–0436): läget, kursen och beslutens
        # tillstånd. Läses efter att anspråken är samlade, som skriver
        # `_mate_search`.
        # Valets indata i svep ur tabellen (0451): kroppens djup och hungern
        # i kärnor, vägkostnadens tal ur parametermatrisen. Läses efter att
        # anspråken är samlade, som `valj_alla` läste dem per djur.
        XP = np.empty((_n, 8), dtype=np.float64)
        _dj = np.empty(_n, dtype=np.float64)
        rk.djup_kernel(FT, P, rr, _ft_mod.KB0 + kk.S_M, _PR0 + rk.R_RHO,
                       _PR0 + rk.R_DEPTH_FLOOR, _ph.LEAN_DM_FRAC,
                       _ph.LENGTH_UNIT_M, _dj)
        XP[:, 0] = _dj
        XP[:, 1] = 1.0 - P[rr, _PR0 + rk.R_BUOY]
        XP[:, 2] = P[rr, _P_KVIKT]
        XP[:, 3] = P[rr, _P_MARG]
        XP[:, 4] = P[rr, _PR0 + rk.R_KOST_RACK]
        XP[:, 5] = P[rr, _P_NPROV]
        XP[:, 6] = _hu
        XP[:, 7] = P[rr, _P_DIET]
        BC = np.array([(float(B0), float(C0)) for B0, C0 in BC_list],
                      dtype=np.float64).reshape(_n, 2)
        VIN, VKOD, U, KAND, PROF, NK, BIAS, DF, nfood, nang = bk.valj_alla(
            w, alive, A, nA, BC, T4, FT[rr], XP, NATTENS_VACKARE, styrning.LAMBDA,
            styrning.N_NIVAER, styrning.HYSTERES)
        # Valet skrivs i kolumnerna för alla djur. `_vackt` skrivs efter
        # slingan, så att instrumentens krok ser förra tickens värde, som i
        # `plan_actions`.
        FT[rr, K_SITTANDE] = VKOD
        _b = NK > 0
        _rb = rr[_b]
        FT[_rb, K_BUNDEN_BARING] = BIAS[_b]
        FT[_rb, K_BUNDEN_NAMN] = VKOD[_b]
        FT[_rb, K_BUNDEN_HEADING] = FT[_rb, K_HEAD]

        # Planen skrivs i kolumnerna för alla djur (0439): kärnans fem tal,
        # födan och kadavren i cellen, och temperaturen där djuret står.
        FT[rr, _ft_mod.KP0:_ft_mod.KP0 + 5] = U[:, :5]
        FT[rr, _ft_mod.K_P_B0:_ft_mod.K_P_C0 + 1] = BC
        FT[rr, _ft_mod.K_P_TLOC] = _tloc

        vin = VIN.tolist()
        nk_l = NK.tolist()
        kand_l = KAND.tolist()
        prof_l = PROF.tolist()
        nf_l = nfood.tolist()
        na_l = nang.tolist()
        _rad_i = np.arange(_n)
        _vv = np.maximum(VIN, 0)
        _namn = bk.NAMN
        vkod_l = A[_rad_i, _vv, bk.A_KOD].astype(np.int64).tolist()
        vst_l = A[_rad_i, _vv, bk.A_STYRKA].tolist()
        krok = _agentmod.EFTER_VALET
        plans = []
        for i, a in enumerate(alive):
            v = vin[i]
            if v < 0:
                namn = ""
                a._dir_prof = None
            else:
                namn = _namn[vkod_l[i]]
                nk = nk_l[i]
                if nk:
                    a._dir_prof = (tuple(kand_l[i][:nk]), tuple(prof_l[i][:nk]),
                                   vst_l[i], int(na_l[i]))
                else:
                    a._dir_prof = None
            if krok is not None:
                krok(a, namn)
            nf = nf_l[i]
            a._dir_food = DF[i, :nf] if nf else None
            a._dir_vinnare = namn
            plans.append((a, a._plan))
        FT[rr, K_VACKT] = U[:, bk.U_VACKT]
        return DecisionBatch(
            plans=plans,
            plan_slots=np.asarray([int(s) for s in alive_slots], dtype=np.int32),
        )

    def _bete_alla(self, ctx: "StepCtx", rader, Ul) -> tuple[list, list] | None:
        """
        Betet för alla djur på en gång (P12, 0431, prestanda, bitlik med
        tuggan djur för djur i `Agent._perform_feeding`).

        Varje djurs begäran (`Agent._bete_begaran`) läser bara den egna
        kroppen och räknas först. Sedan tar `fauna_karnor.bete_alla_kernel`
        tuggorna, bladen och kadavret, i djurens ordning, så att den som betar
        efter ser det som redan är uppätet. Smältningen och resten görs sedan
        djur för djur (`Agent._bete_efter`).

        Ordningen kan delas därför att tuggan bara läser och skriver bladen,
        cellernas skottförråd och kadavret, medan smältningen skriver förnan
        och den fria näringen. Där de möts, när en planta dör av betet och
        faller till förnan, skjuts skrivningen upp till djurets tur
        (`uppskjut`). Plantorna frigörs däremot genast: kärnan stannar efter
        tuggan och fortsätter när de är frigjorda.

        Returnerar `(tuggor, uppskjutet)` per rad, där en tugga är
        `(diet, got_l, got_d, e_l, e_d, betesplats)` eller `BETE_INGEN`, eller
        None när betet ska tas djur för djur (ingen tuggkrok från floran,
        olika räckvidd).
        """
        w = self.world
        if getattr(w, "consume_food_hook", None) != self.consume_food or not BETE_I_KARNA:
            return None
        dt = float(ctx.dt)
        G = self.grid
        n = len(rader)
        tuggor: list = [BETE_INGEN] * n
        upp: list = [None] * n
        kort = dt < float(DYGN) * (1.0 - 1e-9)
        if BEGARAN_I_KARNA and kort and n:
            # Begäran för alla djur i kärnan (0448), som slingan nedan.
            djur = [r[1] for r in rader]
            rr = self.ft.rader(djur)
            P = self._parametrar(djur, rr)
            Gm = np.zeros((n, tk.NG), dtype=np.float64)
            tk.begaran_kernel(
                self.ft.T, P, rr,
                np.array([u[rk.U_SPEED] for u in Ul], dtype=np.float64),
                np.fromiter((a.utvandrad for a in djur), dtype=np.bool_, count=n),
                _BEG_KOL, _begarans_konstanter(), dt,
                dt / float(DYGN) * 1440.0, Gm)
            at = np.flatnonzero(Gm[:, tk.G_AT] != 0.0)
            m = int(at.size)
            if m == 0:
                _tom = np.zeros(0, dtype=np.float64)
                return tuggor, upp, (np.zeros(0, dtype=np.int64),
                                     np.zeros((0, 7), dtype=np.float64), _tom, _tom)
            # Olika räckvidd bland de betande: djur för djur, som förut.
            _rv = P[rr[at], _P_REACH]
            if (_rv != _rv[0]).any():
                return None
            reach = int(_rv[0])
            djur_k = at.tolist()
            Ga = Gm[at]
            xy = self.ft.T[rr[at], :2]
            xs = np.ascontiguousarray(xy[:, 0])
            ys = np.ascontiguousarray(xy[:, 1])
            amts = np.ascontiguousarray(Ga[:, tk.G_WANT])
            c0s = G.cell_of_many(xs, ys).astype(np.int64)
            h_eff = np.ascontiguousarray(Ga[:, tk.G_H_EFF])
            s_eff = np.ascontiguousarray(Ga[:, tk.G_S_EFF])
            b_m = np.ascontiguousarray(Ga[:, tk.G_B])
            tak = np.ascontiguousarray(Ga[:, tk.G_TAK])
            Rt = np.ascontiguousarray(Ga[:, tk.G_R])
            tbm = np.ascontiguousarray(Ga[:, tk.G_TBETE])
            dieter = Ga[:, tk.G_DIET].tolist()
        else:
            djur_k: list = []
            beg: list = []
            reach = None
            for k, (i, a, plan) in enumerate(rader):
                if a.utvandrad:
                    continue
                r = a._bete_begaran(dt, float(plan.allow_eat), float(Ul[k][rk.U_SPEED]))
                if r is None:
                    continue
                ra = int(a.AP.graze_reach_cells)
                if reach is None:
                    reach = ra
                elif ra != reach:
                    return None
                djur_k.append(k)
                beg.append(r)
            m = len(djur_k)
            if m == 0:
                _tom = np.zeros(0, dtype=np.float64)
                return tuggor, upp, (np.zeros(0, dtype=np.int64),
                                     np.zeros((0, 7), dtype=np.float64), _tom, _tom)
            xs = np.empty(m, dtype=np.float64)
            ys = np.empty(m, dtype=np.float64)
            amts = np.empty(m, dtype=np.float64)
            c0s = np.empty(m, dtype=np.int64)
            h_eff = np.empty(m, dtype=np.float64)
            s_eff = np.empty(m, dtype=np.float64)
            b_m = np.empty(m, dtype=np.float64)
            tak = np.empty(m, dtype=np.float64)
            Rt = np.empty(m, dtype=np.float64)
            tbm = np.empty(m, dtype=np.float64)
            # Läget ur tabellen (0435); inget i slingan flyttar ett djur.
            _lage = self.ft.T[self.ft.rader([rader[k][1] for k in djur_k]), :2].tolist()
            for q, k in enumerate(djur_k):
                a = rader[k][1]
                want_kg, diet, M_kg, t_bete = beg[q]
                x, y = _lage[q]
                xs[q] = x
                ys[q] = y
                amts[q] = float(want_kg)
                c0s[q] = int(G.cell_of(x, y))
                h_eff[q], s_eff[q] = diet_efficiency(float(diet))
                b_m[q], tak[q], Rt[q] = _ph.tuggans_matt(max(1e-6, float(M_kg)))
                tbm[q] = max(0.0, float(t_bete))
            dieter = [float(b_[1]) for b_ in beg]
        nb = np.asarray(G.cells_within_many(c0s, int(reach)), dtype=np.int64)
        st_ = self.store
        meristem_keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))
        E_lab = float(self.WP.E_labile_J_per_kg)
        E_lab_v = float(w.WP.E_labile_J_per_kg)
        L2 = _ph.LENGTH_UNIT_M ** 2
        ut = np.zeros((m, 7), dtype=np.float64)
        start = 0
        avakt_alla = False
        while start < m:
            nasta, doda, avakt = bete_alla_kernel(
                start, xs, ys, amts, c0s, nb, h_eff, s_eff, b_m, tak, Rt, tbm,
                st_.flora_idx_cells, st_.flora_idx_starts, st_.flora_cell_slots,
                st_.fauna_idx_cells, st_.fauna_idx_starts, st_.fauna_cell_slots,
                st_.alive, st_.kind, st_.mass, st_.flora_root_mass, st_.structure,
                st_.flora_leaf_deficit, st_.cell_idx, st_.flora_cell_mass,
                st_.energy, st_.pos_x, st_.pos_y,
                w.carcass, w.carcass_n, w.carcass_structure, w._carcass_member,
                float(meristem_keep), E_lab, E_lab_v, float(L2),
                float(_ph.T_BIT_MIN), float(_ph.DIGEST_EFF_LABILE),
                float(_world_mod._DETRITUS_EPS), ut)
            avakt_alla = avakt_alla or bool(avakt)
            if doda.size:
                # Djuret före `nasta` dödade plantor med sin tugga.
                lista: list = []
                self._staende_dod_faller(doda, uppskjut=lista)
                for s_dead in doda:
                    self._release_flora_slot(int(s_dead), uppskjut=lista)
                upp[djur_k[int(nasta) - 1]] = lista
            start = int(nasta)
        if avakt_alla:
            w._carcass_dirty = True
        if np.any(ut[:, 0] > 0.0):
            self._flora_summary_cache = None
        Ut = ut.tolist()
        for q, k in enumerate(djur_k):
            u = Ut[q]
            bp = (u[5], u[6]) if u[4] != 0.0 else None
            tuggor[k] = (dieter[q], u[0], u[1], u[2], u[3], bp)
        # Betets fält följer med till efterarbetets kärna (0446).
        return tuggor, upp, (np.asarray(djur_k, dtype=np.int64), ut, h_eff, s_eff)

    def _anspravk_i_svep(self, ctx: "StepCtx", alive, alive_slots, rr, P,
                         tloc, hunger, turn, S, bredd: int = 10):
        """
        Anspråken för alla djur som en array (0457, P12 E4b–E4c): `A` med
        form (djur, anspråk, fält) och antalet per djur.

        Kärnan (`anspravk_karna`) räknar de djur vars väg går att räkna ur
        kolumner och pekar ut de andra, som går genom
        `Agent._plan_fore_valet` i djurens ordning. Inget i den vägen
        läser något ett annat djurs anspråk skriver, så ordningen mellan
        kärnans djur och de andra spelar ingen roll. Med
        `ANSPRAK_I_KARNA = False` går alla genom Python.
        """
        n = len(alive)
        FT = self.ft.T
        w = self.world
        A = np.zeros((n, bredd, bk.NA), dtype=np.float64)
        nA = np.zeros(n, dtype=np.int64)
        SPEC = np.ones(n, dtype=np.bool_)
        if ANSPRAK_I_KARNA:
            st = self.store
            ns = int(st.n)
            sl = np.asarray(alive_slots, dtype=np.int64)
            rad_av_slot = np.full(ns, -1, dtype=np.int64)
            _ok = (sl >= 0) & (sl < ns)
            rad_av_slot[sl[_ok]] = rr[_ok]
            _kb = _ft_mod.KB0
            # Den våta massan som `Body.M_wet`: mager, reserv, kväveförråd.
            Mw = (FT[rr, _kb + kk.S_M] / _ph.LEAN_DM_FRAC
                  + (FT[rr, _kb + kk.S_M_FAST] * (1.0 + _ph.GLYCOGEN_WATER_PER_KG)
                     + FT[rr, _kb + kk.S_M_SLOW] / _ph.ADIPOSE_LIPID_FRAC)
                  + FT[rr, _kb + kk.S_N_POOL] / _ph.LEAN_DM_FRAC)
            BAL = np.ascontiguousarray(
                _ph.balens_langd_m(np.maximum(1e-6, Mw)), dtype=np.float64)
            IDS = np.fromiter((a.id for a in alive), dtype=np.int64, count=n)
            MM = FT[rr, _ft_mod.K_MATING_MODE] != 0.0
            # Flockminnet finns (båda ordböckerna icke-tomma), ur kanterna
            # (0463).
            _FB = self.ft.FB
            FM = (_FB.OS[rr] > 0).any(axis=1) & (_FB.OF[rr] > 0).any(axis=1)
            C = np.zeros(ak.NC, dtype=np.float64)
            C[ak.C_DT] = float(ctx.dt)
            C[ak.C_DYGN] = float(DYGN)
            C[ak.C_LU] = _ph.LENGTH_UNIT_M
            C[ak.C_NIVA_SVALT] = styrning.NIVA_SVALT
            C[ak.C_NIVA_NEDKYLNING] = styrning.NIVA_NEDKYLNING
            C[ak.C_NIVA_VARDAG] = styrning.NIVA_VARDAG
            C[ak.C_KOD_SVALT] = bk.KOD["svält"]
            C[ak.C_KOD_NEDKYLNING] = bk.KOD["nedkylning"]
            C[ak.C_KOD_FODOSOK] = bk.KOD["födosök"]
            C[ak.C_KOD_TERMO] = bk.KOD["termoreglering"]
            C[ak.C_KOD_FLOCK] = bk.KOD["flock"]
            C[ak.C_KOD_SALLSKAP] = bk.KOD["sällskap"]
            C[ak.C_LEAN_DM] = _ph.LEAN_DM_FRAC
            C[ak.C_E_GLY] = _ph.E_GLYCOGEN_J_PER_KG
            C[ak.C_E_LIP] = _ph.E_LIPID_J_PER_KG
            C[ak.C_NIVA_PARNING] = styrning.NIVA_PARNING
            C[ak.C_KOD_PARNING] = bk.KOD["parning"]
            MT = np.empty((n, ak.NMT), dtype=np.float64)
            ak.anspravk_kernel(
                FT, P, rr, _ANSP_Q, _ANSP_R, C, tloc, hunger, BAL, IDS, MM, FM,
                np.ascontiguousarray(st.alive[:ns], dtype=np.bool_),
                np.ascontiguousarray(st.kind[:ns]),
                np.ascontiguousarray(st.id[:ns]), rad_av_slot, A, nA, SPEC,
                _FB.ID, _FB.W, _FB.OF, MT)
            # Parningstermerna som `_samla_anspravk` lämnar dem (0233, 0466).
            _mt = np.flatnonzero((MT[:, ak.MT_FINNS] != 0.0) & ~SPEC)
            if _mt.size:
                _namn = ak.MT_NAMN
                for i, rad_mt in zip(_mt.tolist(), MT[_mt, :ak.MT_FINNS].tolist()):
                    alive[i].last_mate_terms = dict(zip(_namn, rad_mt))
        KOD = bk.KOD
        tl = tloc.tolist()
        hl = hunger.tolist()
        for i in np.flatnonzero(SPEC).tolist():
            anskrav, _ = alive[i]._plan_fore_valet(w, ctx, turn[i], S[i][3],
                                                   tl[i], hl[i])
            m = len(anskrav)
            if m > A.shape[1]:
                A2 = np.zeros((n, m, bk.NA), dtype=np.float64)
                A2[:, :A.shape[1]] = A
                A = A2
            for j, k in enumerate(anskrav):
                A[i, j] = (KOD[k[0]], k[1], k[2], k[3], k[4], k[5])
            nA[i] = m
        # Instrumentens krokar (0456) för kärnans djur: samma lista av
        # anspråk som `_samla_anspravk` hade lämnat. De andra djuren har
        # anropat krokarna själva i `_plan_fore_valet`. Bara när ett
        # instrument är inkopplat.
        _krokar = _agentmod.ANSPRAKENS_KROKAR
        if _krokar:
            _namn = bk.NAMN
            _Al = A.tolist()
            _nl = nA.tolist()
            for i in np.flatnonzero(~SPEC).tolist():
                lst = [(_namn[int(k[0])], int(k[1]), k[2], k[3], k[4], k[5])
                       for k in _Al[i][:_nl[i]]]
                for _krok in _krokar:
                    _krok(alive[i], w, lst)
        # Diagnostik för jämförelseverktygen: vilka som gick genom Python.
        self._anspravk_spec = SPEC
        return A, nA

    def _parametrar(self, djur, rr) -> np.ndarray:
        """
        Parametermatrisen (`FaunaTabell.P`), med raderna för `djur` giltiga.

        En rad räknas om när `K_PAR_OK` är 0: djuret är nytt i tabellen,
        eller `Agent.apply_traits` har gett det en ny fenotyp. Före 0441
        prövades fenotypens och `AP`:s identitet per djur och tick; nu
        gäller att den som byter dem nollar flaggan
        (`fauna_tabell.ogiltiga_parametrar`).
        Talen är de `kropp_karna.parametrar` och `rorelse_karna.parametrar`
        ger, och sällskapligheten som rörelsen läser den. Per djur bara för
        de ogiltiga, alltså vid födsel och invandring.
        """
        FT = self.ft.T
        P = self.ft.P
        gamla = np.flatnonzero(FT[rr, _ft_mod.K_PAR_OK] == 0.0)
        for k in gamla.tolist():
            a = djur[k]
            r = rr[k]
            P[r, _PK0:_PK1] = kk.parametrar(a.body, a.pheno)
            P[r, _PR0:_PR1] = rk.parametrar(a)
            P[r, _P_SOC] = float(getattr(a.pheno, "sociability", 0.0))
            P[r, _P_DIET] = float(getattr(a.pheno, "diet", 0.5))
            P[r, _P_REACH] = float(int(a.AP.graze_reach_cells))
            P[r, _P_KVIKT] = float(a.AP.kostnad_vikt)
            P[r, _P_MARG] = float(a.AP.baring_marginal)
            P[r, _P_NPROV] = float(max(1, int(a.AP.kostnad_prov)))
            P[r, _P_ANSP:_P_ANSP + 10] = anspravkens_parametrar(a)
            P[r, _P_MREPRO] = max(float(a.AP.M_min),
                                  float(a.pheno.M_repro_min)) * LEAN_DM_FRAC
            P[r, _P_BSYNC] = float(getattr(a.pheno, "breed_sync", 0.0))
            P[r, _P_BPULL] = float(getattr(a.pheno, "breed_pull", 0.0))
            P[r, _P_MREQ] = max(float(a.AP.M_min),
                                float(getattr(a.pheno, "M_repro_min", 0.0)))
            P[r, _P_RTAU] = float(a.AP.repro_motivation_tau)
            P[r, _P_ARANGE] = float(a.AP.attack_range)
            P[r, _P_MRAD] = float(a.AP.mate_search_radius)
            FT[r, _ft_mod.K_PAR_OK] = 1.0
        return P

    def _rorelse_i_karna(self, ctx: "StepCtx", plans, plan_slots, _mor,
                         body_inputs: list, body_slots: list) -> None:
        """
        Rörelsepasset med rörelsen i en numbakärna (P12 E2, 0408).

        `Agent.execute_action_plan` äger semantiken och körs fortfarande när
        `RORELSE_I_KARNA` är `False`. Här räknas först rörelsen för alla djur
        i `rorelse_karna.rorelse_kernel`. Sedan går passet djur för djur som
        förut genom betet (`Agent._efter_rorelsen`), den diande ungens
        position och store.

        Ordningen kan delas så därför att rörelsen inte läser något som betet
        eller ett annat djurs rörelse skriver, och betet varken flyttar djur
        eller drar slumptal. Brusets slumptal dras på en gång i djurens
        ordning. Det enda som binder djuren är den diande ungen: den tar
        moderns position som den var vid ungens tur, alltså före moderns
        rörelse om modern kommer senare i passet.
        """
        rader = [(i, a, plan) for i, (a, plan) in enumerate(plans)
                 if a.body.alive]
        n = len(rader)
        if n == 0:
            return
        X = np.empty((n, rk.NX), dtype=np.float64)
        # Det tabellen äger fylls ur djurens rader (0435, 0438, 0439):
        # läget, kursen, kroppens fem tal, driften, vägens summor och planen.
        FT = self.ft.T
        rr = self.ft.rader([r[1] for r in rader])
        _R = FT[rr]
        X[:, _RK_X_IN] = _R[:, _RK_K_IN]
        _lage = _R[:, :2].tolist()
        # Målet (0440): slaget ur kolumnen, och avståndet och bäringen för
        # dem som går mot en punkt, räknade med `math` som i
        # `_integrate_motion`.
        _mt = _R[:, _ft_mod.K_MAL_TYP]
        X[:, rk.X_MAL_TYP] = _mt
        X[:, rk.X_MAL_LANGD] = 0.0
        X[:, rk.X_MAL_HEAD] = 0.0
        _gar = np.flatnonzero(_mt == _ft_mod.MAL_GA)
        if _gar.size:
            _punkt = _R[_gar, _ft_mod.K_MAL_X:_ft_mod.K_MAL_Y + 1].tolist()
            for k, (mx, my) in zip(_gar.tolist(), _punkt):
                x, y = _lage[k]
                _tx, _ty = mx - x, my - y
                ml = math.hypot(_tx, _ty)
                X[k, rk.X_MAL_LANGD] = ml
                if ml > 0.0:
                    X[k, rk.X_MAL_HEAD] = math.atan2(_ty, _tx)
        # Parametrarna och sällskapligheten ur parametermatrisen (0441).
        _P = self._parametrar([r[1] for r in rader], rr)
        Rm = np.ascontiguousarray(_P[rr, _PR0:_PR1])
        _soc = _P[rr, _P_SOC]
        X[:, rk.X_SOC] = _soc
        X[:, rk.X_SOC_FLAGGA] = (_R[:, _ft_mod.K_SOC_SER] != 0.0) & (_soc > 0.5)
        Z = ctx.rng.normal(0.0, 1.0, size=n)
        w = self.world
        har_dran = getattr(w, "drainage", None) is not None
        gx = getattr(w, "_grad_x", None)
        har_grad = isinstance(gx, np.ndarray)
        if har_grad:
            gy = w._grad_y
        else:
            gx = np.zeros(1, dtype=np.float32)
            gy = gx
        g = self.grid
        C = np.array([
            float(ctx.dt), _ph.LEAN_DM_FRAC, _ph.LENGTH_UNIT_M,
            float(w.WP.submerged_threshold), g.COL_SPACING, g.ROW_SPACING,
            _grid_mod._SQRT3, float(g.width), float(g.height),
            1.0 if har_dran else 0.0, 1.0 if har_grad else 0.0,
        ], dtype=np.float64)
        U = np.empty((n, rk.NU), dtype=np.float64)
        rk.rorelse_kernel(X, Rm, Z, C, g.rc_cell, np.asarray(w.water), gx, gy, U)

        # Utdata till tabellen, alla djur i ett svep (0438). Inget läser
        # djuren mellan kärnan och betet nedan.
        Ul = U.tolist()
        FT[rr[:, None], _RK_K_UT] = U[:, _RK_U_UT]
        _noll = U[:, rk.U_DRIFT_NOLL] != 0.0
        if _noll.any():
            FT[rr[_noll], _ft_mod.K_DRIFT_DX:_ft_mod.K_DRIFT_DY + 1] = 0.0
        for k in np.flatnonzero(U[:, rk.U_UTVANDRAD] != 0.0).tolist():
            rader[k][1].utvandrad = True
        # Läget före rörelsen, för den diande ungen.
        fore = {id(r[1]): (xy[0], xy[1]) for r, xy in zip(rader, _lage)}

        # Tuggorna för alla djur på en gång (0431).
        alla = self._bete_alla(ctx, rader, Ul) if BETE_ALLA_I_KARNA else None

        # Betet och resten, djur för djur i samma ordning som förut.
        t = float(ctx.t)
        gjord = set()
        i_karna = alla is not None and EFTER_I_KARNA
        if i_karna:
            # Smältningen, tarmens bokföring, aktiviteten och kroppens indata
            # för alla djur (0446). Världsanropen görs i slingan nedan, i
            # djurens ordning.
            _dk, _ut, _he, _se = alla[2]
            _eat = np.full(n, -1, dtype=np.int64)
            _eat[_dk] = np.arange(_dk.shape[0], dtype=np.int64)
            SE = np.zeros((_dk.shape[0], 6), dtype=np.float64)
            tk.efter_kernel(
                FT, _P, rr, np.ascontiguousarray(U[:, rk.U_SPEED]),
                np.ascontiguousarray(U[:, rk.U_E_MOVE]), _eat, _ut, _he, _se,
                _EFTER_KOL, _efter_konstanter(),
                float(ctx.dt) < float(DYGN) * (1.0 - 1e-9), SE)
            _eat_l = _eat.tolist()
            _Ut = _ut.tolist()
            _SEl = SE.tolist()
            _upp = alla[1]
        for k, (i, a, plan) in enumerate(rader):
            u = Ul[k]
            if alla is None:
                body_in = a._efter_rorelsen(self.world, ctx, plan,
                                            u[rk.U_SPEED], u[rk.U_E_MOVE])
            elif i_karna:
                lista = _upp[k]
                if lista is not None:
                    for f, args in lista:
                        f(*args)
                q = _eat_l[k]
                if q >= 0:
                    # Som `Agent._bete_efter`: det stående djuret går till
                    # betet, sedan exkrementen och kväveresten, växtfödan
                    # före kadavret.
                    bu = _Ut[q]
                    if bu[4] != 0.0 and not u[rk.U_SPEED] > 0.0:
                        a._ga_till_betet(bu[5], bu[6])
                    se = _SEl[q]
                    if se[0] > 0.0:
                        w.excrete_at(a.x, a.y, se[0], se[1])
                    if se[2] != 0.0:
                        a.out_nutrient_kg_pending(w, se[2])
                    if se[3] > 0.0:
                        w.excrete_at(a.x, a.y, se[3], se[4])
                    if se[5] != 0.0:
                        a.out_nutrient_kg_pending(w, se[5])
                body_in = a._indata
            else:
                lista = alla[1][k]
                if lista is not None:
                    for f, args in lista:
                        f(*args)
                body_in = a._efter_rorelsen(self.world, ctx, plan,
                                            u[rk.U_SPEED], u[rk.U_E_MOVE],
                                            tugga=alla[0][k])
            if a.dias(t):
                m = _mor.get(int(a.mother_id))
                if m is not None and m is not a:
                    if id(m) in fore and id(m) not in gjord:
                        a.x, a.y = fore[id(m)]
                    else:
                        a.x, a.y = float(m.x), float(m.y)
            gjord.add(id(a))
            if alla is None:
                self._write_spatial_to_store(a.store_slot, a.x, a.y)
            body_inputs.append((a, body_in))
            body_slots.append(int(plan_slots[i]))
        if alla is not None:
            # Läget till store för alla djur i ett svep (0444), som
            # `_write_spatial_to_store` gör det djur för djur. När betet är
            # taget i förväg läser inget i slingan ovan faunans läge i
            # store. Utan förtagna tuggor (`alla is None`) betar djuren i
            # slingan och läget skrivs där, som förut.
            st = self.store
            sl = np.fromiter((r[1].store_slot for r in rader),
                             dtype=np.int64, count=n)
            ok = (sl >= 0) & (sl < int(st.n))
            sl = sl[ok]
            if sl.size:
                xy = FT[rr[ok], :2]
                st.pos_x[sl] = xy[:, 0]
                st.pos_y[sl] = xy[:, 1]
                c = g.cell_of_many(xy[:, 0], xy[:, 1])
                if (c != st.cell_idx[sl]).any():
                    st.cell_idx[sl] = c
                    st.mark_index_dirty()

    def _step_move_system(
        self,
        ctx: "StepCtx",
        decision_batch: DecisionBatch,
    ) -> BodyBatch:
        """
        Verkställ rörelse och feeding för planerade agenter.
    
        Returnerar ett explicit batch-objekt för body_system.
        """
        plans = decision_batch.plans
        plan_slots = decision_batch.plan_slots
        if not plans:
            return BodyBatch(
                body_inputs=[],
                body_slots=np.zeros((0,), dtype=np.int32),
            )
    
        plans, plan_slots = self._strid_om_betet(ctx, plans, plan_slots)

        body_inputs = []
        body_slots: list[int] = []
        
        # Diande ungar bärs av modern (0218). Uppmätt utan detta: modern rör
        # sig 5,0 cellbredder per tick och ungen 0,93, så ungen hamnar utanför
        # mjölkradien inom ett par tick — bara 14 procent av de diande tickarna
        # skedde inom radien. Ett litet däggdjur håller inte jämna steg med sin
        # mor; det bärs eller ligger i ett bo hon återvänder till. Här bärs
        # det, och hon betalar med dess massa i `M_carry`.
        _mor = {int(a.id): a for a in self.agents if a.body.alive}

        if RORELSE_I_KARNA and not self.grid.torus:
            self._rorelse_i_karna(ctx, plans, plan_slots, _mor,
                                  body_inputs, body_slots)
        else:
            for i, (a, plan) in enumerate(plans):
                if not a.body.alive:
                    continue
        
                body_in = a.execute_action_plan(self.world, ctx, plan)
                if a.dias(float(ctx.t)):
                    m = _mor.get(int(a.mother_id))
                    if m is not None and m is not a:
                        a.x, a.y = float(m.x), float(m.y)
                self._write_spatial_to_store(a.store_slot, a.x, a.y)
        
                body_inputs.append((a, body_in))
                body_slots.append(int(plan_slots[i]))

        # Utvandrarna lämnar modellen efter rörelsen (P10 steg 6). En diande
        # unge följer med sin mor.
        if not self.grid.torus:
            ut = {int(a.id) for a, _ in body_inputs if a.utvandrad}
            if ut:
                t_nu = float(ctx.t)
                for a, _ in body_inputs:
                    if not a.utvandrad and a.dias(t_nu) and int(a.mother_id) in ut:
                        a.utvandrad = True
                keep = [k for k, (a, _) in enumerate(body_inputs) if not a.utvandrad]
                for a, _ in body_inputs:
                    if a.utvandrad:
                        self._utvandra(a)
                body_inputs = [body_inputs[k] for k in keep]
                body_slots = [body_slots[k] for k in keep]
        
        return BodyBatch(
            body_inputs=body_inputs,
            body_slots=np.asarray(body_slots, dtype=np.int32),
        )

    def _strid_om_betet(self, ctx: "StepCtx", plans, plan_slots):
        """
        Strid om betet mellan artfränder (0246). Returnerar planerna i den
        ordning djuren ska röra sig och beta.

        **Vem som möts.** Två levande djur inom `attack_range` som båda betar
        den här ticken, alltså där födosök eller svält vann arbitreringen. Varje
        djur strider med högst en motståndare, den närmaste; paren paras ihop
        girigt i stigande avstånd och är disjunkta. Striden avgörs på
        positionerna före rörelsen, eftersom djuren rör sig och betar i tur och
        ordning i loopen efter.

        **Uthållighetskriget.** Djur `i` tar skada i takten
        `r_i = skada_per_anfall(vapen_j, M_j, M_i)`, samma fysik som
        predationen, räknat per anfall. Det är berett att ta skada upp till
        betets värde i samma valuta: `θ_i = betets_varde_J / reparationskostnad
        per D`. Den som först når sin gräns, `t_i = θ_i / r_i`, ger upp. **Båda**
        får den skada som hann uppstå, `r · min(t_i, t_j)`, och båda betalar
        rusningens energi för samma tid. Inga nya konstanter: värdet, skadan och
        reparationens kostnad finns redan.

        Tre egenskaper faller ut: den större eller bättre beväpnade vinner
        oftast; den hungrigare står ut längre, eftersom betet är värt mer för
        den; och striden kostar även vinnaren.

        **Vinnaren betar först.** Förloraren flyttas direkt efter vinnaren i
        ordningen och får det som återstår av fläcken. Utan minne blir varje
        möte en strid; minnet och utmaningen kommer i nästa steg.

        **Tre gränser.** Diande ungar strider inte; ingen accepterar mer skada
        än den har kvar till `D_max`; och striden förkortas med hur olikvärdiga
        djuren är, så att bara jämbördiga trappar upp.

        **Minne och utmaning (0247).** Har paret mötts förut viker den som
        förlorade utan strid, om den inte bedömer att den nu skulle vinna. Då
        utmanar den, och utfallet skrivs in på nytt.

        **Förloraren lämnar fläcken (0248).** Både den som förlorar en strid och
        den som viker utan strid går bort från vinnaren; se `_lamnar_flacken`.

        **Den uppenbart underlägsna underordnar sig direkt (0249).** Vid ett
        första möte tar den inte strid som skulle förlora även med full insats.

        Se `docs/design-regleringen.md`, mekanism 1.
        """
        n = len(plans)
        if n < 2:
            return plans, plan_slots
        dt = float(ctx.dt)
        t_nu = float(ctx.t)
        betar = ("födosök", "svält")
        # Diande ungar strider inte: de bärs av modern och står på hennes
        # position (0218), så utan undantaget blev modern och kullsyskonen
        # deras närmaste motståndare. Uppmätt i första versionen av 0246 var
        # strid 40–63 procent av dödsfallen, med medianåldern tre dygn.
        kand = [i for i, (a, _p) in enumerate(plans)
                if a.body.alive and getattr(a, "_sittande", "") in betar
                and not a.dias(t_nu)]
        if len(kand) < 2:
            return plans, plan_slots

        from scipy.spatial import cKDTree
        ex = float(self.grid.extent_x)
        ey = float(self.grid.extent_y)
        pos = np.empty((len(kand), 2), dtype=np.float64)
        torus = bool(self.grid.torus)
        for k, i in enumerate(kand):
            a = plans[i][0]
            pos[k, 0] = float(a.x) % ex if torus else float(a.x)
            pos[k, 1] = float(a.y) % ey if torus else float(a.y)
        rng_ = float(self.AP.attack_range)
        par = cKDTree(pos, boxsize=[ex, ey] if torus else None).query_pairs(
            rng_, output_type="ndarray")
        if par.size == 0:
            return plans, plan_slots
        d = pos[par[:, 0]] - pos[par[:, 1]]
        d[:, 0] -= ex * np.round(d[:, 0] / ex)
        d[:, 1] -= ey * np.round(d[:, 1] / ey)
        avst = np.hypot(d[:, 0], d[:, 1])
        ordn = np.lexsort((par[:, 1], par[:, 0], avst))

        upptagen = np.zeros(len(kand), dtype=bool)
        nyckel = np.arange(n, dtype=np.float64)
        plans = list(plans)
        levande_id = {int(p[0].id) for p in plans if p[0].body.alive}
        for q in ordn:
            ka, kb = int(par[q, 0]), int(par[q, 1])
            if upptagen[ka] or upptagen[kb]:
                continue
            upptagen[ka] = upptagen[kb] = True
            ia, ib = kand[ka], kand[kb]
            a, b = plans[ia][0], plans[ib][0]

            Ma = float(a.body.M_lean_wet())
            Mb = float(b.body.M_lean_wet())
            r_a = skada_per_anfall(float(getattr(b.pheno, "predation", 0.0)), Mb, Ma,
                                   float(a.body.AP.D_max))
            r_b = skada_per_anfall(float(getattr(a.pheno, "predation", 0.0)), Ma, Mb,
                                   float(b.body.AP.D_max))
            # **Ingen slåss till döden om en måltid.** Gränsen är betets värde i
            # reparationsenergi, men kapad vid den skada djuret har kvar till
            # `D_max`: skadan värderades annars bara som energi att laga, och en
            # liten kropp med billig reparation stod hellre ut till döden än
            # avstod ett mål. Det är den enklaste formen av dödens kostnad; att
            # även nedsatt funktion kostar är en senare fråga.
            varde_a = a.betets_varde_J(dt) / a.body.reparationskostnad_per_D()
            varde_b = b.betets_varde_J(dt) / b.body.reparationskostnad_per_D()
            marg_a = max(0.0, float(a.body.AP.D_max) - float(a.body.D))
            marg_b = max(0.0, float(b.body.AP.D_max) - float(b.body.D))
            th_a = min(varde_a, marg_a)
            th_b = min(varde_b, marg_b)
            t_a = th_a / max(r_a, 1e-12)
            t_b = th_b / max(r_b, 1e-12)

            # **Minnet ger rangordningen (0247).** Har de mötts förut viker den
            # som förlorade utan strid, och ingen tar skada. Det är därför en
            # rangordning är billig: de flesta konflikter avgörs innan de börjar.
            #
            # **Utom när den underordnade ser en chans.** Den bedömer på det som
            # syns — storlek, vapen och skada — men inte motståndarens hunger.
            # Den antar att motståndaren värderar betet som den själv per kilo
            # kropp; då blir motståndarens gräns densamma som den egna, kapad vid
            # motståndarens synliga marginal till `D_max`. Tror den sig vinna
            # uthållighetskriget utmanar den, och striden avgörs som vid ett
            # första möte.
            rang_a = _rangminne(a).get(int(b.id))
            rang_b = _rangminne(b).get(int(a.id))
            if rang_a == "förlust" or rang_b == "vinst":
                under, dom, t_under, r_under, r_dom, th_under = a, b, t_a, r_a, r_b, th_a
            elif rang_b == "förlust" or rang_a == "vinst":
                under, dom, t_under, r_under, r_dom, th_under = b, a, t_b, r_b, r_a, th_b
            else:
                under = None
                # **Den uppenbart underlägsna underordnar sig direkt (0249).**
                # Vid ett första möte bedömer båda den andra på det som syns,
                # som vid en utmaning: storlek, vapen och skada, med
                # motståndarens värdering antagen lika med den egna per kilo.
                # Den som skulle förlora **även om den stod ut till hela sin
                # marginal** mot `D_max` tar inte strid. Det är de stora
                # skillnaderna, och det är fysiken som avgör var de börjar, inte
                # ett tröskelvärde. Jämbördiga, där full insats kan räcka,
                # strider som förut. Den som underordnar sig minns det som en
                # förlust, så att rangen står sig vid nästa möte.
                a_chanslos = (marg_a / max(r_a, 1e-12)
                              < min(varde_a, marg_b) / max(r_b, 1e-12))
                b_chanslos = (marg_b / max(r_b, 1e-12)
                              < min(varde_b, marg_a) / max(r_a, 1e-12))
                if a_chanslos or b_chanslos:
                    if a_chanslos and b_chanslos:
                        # Båda ser sig underlägsna: den med minst chans viker.
                        a_viker = (marg_a / max(r_a, 1e-12)) <= (marg_b / max(r_b, 1e-12))
                    else:
                        a_viker = a_chanslos
                    und, dom = (a, b) if a_viker else (b, a)
                    idom = ib if a_viker else ia
                    iund = ia if a_viker else ib
                    nyckel[iund] = float(idom) + 0.5
                    plans[iund] = (und, _lamnar_flacken(und, dom, plans[iund][1]))
                    _minns(dom, und, "vinst", levande_id)
                    _minns(und, dom, "förlust", levande_id)
                    continue
            if under is not None:
                th_dom_bedomd = min(th_under,
                                    max(0.0, float(dom.body.AP.D_max) - float(dom.body.D)))
                if t_under <= th_dom_bedomd / max(r_dom, 1e-12):
                    # Viker utan strid: den dominanta betar först.
                    idom = ia if dom is a else ib
                    iund = ib if dom is a else ia
                    nyckel[iund] = float(idom) + 0.5
                    plans[iund] = (under, _lamnar_flacken(under, dom, plans[iund][1]))
                    continue

            if t_a >= t_b:
                vinnare, forlorare, iv, il = a, b, ia, ib
            else:
                vinnare, forlorare, iv, il = b, a, ib, ia
            # **Bedömning förkortar striden.** Den svagare behöver tid för att
            # inse att den är svagare, och tiden växer ju svårare skillnaden är
            # att se: jämbördiga strider fullt ut, olikvärdiga avgör det nästan
            # direkt (Enquist och Leimar, den sekventiella bedömningen). Formen
            # `t_min · (t_min / t_max)` är ett modellantagande som ger samma
            # kvalitativa mönster, inte en härledning.
            t_min = min(t_a, t_b)
            t_max = max(t_a, t_b)
            t_str = t_min * (t_min / t_max) if t_max > 0.0 else 0.0

            for djur, r in ((a, r_a), (b, r_b)):
                _E_pre = float(djur.body.E_total())
                djur.body.take_energy(djur.anfallets_energi_J() * t_str, dt=dt)
                self._efl_add("E_attack", float(djur.body.E_total()) - _E_pre)
                self._tillfor_skada(djur, r * t_str, "strid")

            nyckel[il] = float(iv) + 0.5
            plans[il] = (forlorare, _lamnar_flacken(forlorare, vinnare, plans[il][1]))
            _minns(vinnare, forlorare, "vinst", levande_id)
            _minns(forlorare, vinnare, "förlust", levande_id)

        ny = np.argsort(nyckel, kind="stable")
        return [plans[int(i)] for i in ny], np.asarray(plan_slots)[ny]

    def _utvandra(self, a: Agent) -> None:
        """
        Ett djur som gått ut över den öppna regionens rand lämnar modellen
        (P10 steg 6, varldens-skala 5.3 punkt 5). Det dör inte, så det lämnar
        inget kadaver. Kroppens kväve bokförs som förlorat över randen
        (`World._nutrient_utvandrat`, en del av `_nutrient_lost_total`), med
        samma halter som invariantsviten räknar en levande kropp med.
        Utflödena som kroppen samlat under ticken töms först, där djuret
        stod sist i regionen.
        """
        self._flush_body_outputs(a)
        b = a.body
        slot = int(a.store_slot)
        s = float(self.store.structure[slot]) if slot >= 0 else 0.25
        # Utvandraren går till omlandets randband (`_step_invandring`).
        self._utv_tick += 1
        p = 1.0 - min(1.0, max(0.0, s))
        N_body = float(b.M) * N_PER_KG_PROTEIN * p
        N_body += float(getattr(b, "N_pool", 0.0)) * N_PER_KG_PROTEIN
        if bool(b.gestating):
            N_body += float(b.gest_M) * N_PER_KG_PROTEIN * p
        w = self.world
        w._nutrient_lost_total += N_body
        w._nutrient_utvandrat += N_body
        self._efl_add("E_utvandrat", -float(b.E_total()))
        self._n_utvandrare += 1

        self._banks[a._policy_key].release(a._policy_slot)
        if slot >= 0:
            self._write_alive_to_store(slot, False)
            self._slot_to_agent[slot] = None
            self.store.release_slot(slot)
        a.store_slot = -1
        self.ft.slapp(a)
        b.alive = False
        b.death_cause = "utvandrad"
        b.M = 0.0
        b.M_fast = 0.0
        b.M_slow = 0.0
        b.gest_M = 0.0
        b.gestating = False
        if hasattr(b, "N_pool"):
            b.N_pool = 0.0
        self.agents = [x for x in self.agents if x is not a]
        self._fauna_slots(rebuild=True)

    def _step_invandring(self, ctx: "StepCtx") -> int:
        """
        Invandringen över den öppna regionens rand, ur omlandets randband
        (0371, beslutad 4 december, varldens-skala 5.3 punkt 5). Returnerar
        antalet invandrare.

        **Omlandet är en population.** Utanför randen ligger ett band med
        ytan `A_ute = L · w` och tätheten `ρ_ute`. Randen är sluten: varje
        utvandrare läggs till bandet och varje invandrare tas ur det. Bandet
        är inte slutet: dess födslar, dödsfall och utbyte med landskapet
        längre ut syns inte och står som en relaxation mot landskapets
        täthet `ρ_land` med tidskonstanten τ = `invandring_fonster_man`.

        **Landskapets täthet** är ett långsamt medel (`landskap_tau_man`, ett
        år) av regionens och bandets täthet tillsammans,
        `(N_inne + ρ_ute·A_ute) / (A_inne + A_ute)`. En utvandring flyttar
        bara ett djur från regionen till bandet och ändrar inte skattningen;
        födslar och dödsfall gör det. Antagandet är att det osynliga
        landskapet i medel och på lång sikt är som regionen och bandet.

        **Inströmningen** är flödet över en linje från djur med slumpvis
        riktning: `J = ρ_ute · d̄ / π` per längdenhet rand och tick, där `d̄`
        är förflyttningen per tick i medel över alla djur, stillastående
        inräknade. Hela randen får Poisson(`J · L`) invandrare. Utflödet
        följer samma lag med regionens täthet, så med lika täthet på båda
        sidor balanserar flödena utan någon regel som säger det.

        **Bandets bredd** är sträckan djuren sprider sig över på τ,
        `w = √(4·D·τ)` med `D = ⟨d²⟩ / (4·dt)`. Det antar att ticksens steg
        är oberoende; med kursens persistens sprider sig djuren längre, och
        `w` är då en underskattning. `L` är omkretsen av den regelbundna
        sexhörning som har regionens yta.

        **Invandraren** är en ny individ med nytt id, mallad på en slumpvis
        vald levande individ i regionen: arvsmassan som hos en avkomma
        (mutation som vid födsel), kroppens massa, reserv, slitage, skada och
        ålder. Är regionen tom tas mallen ur de senaste årets dagliga
        stickprov. Platsen är en randcell vald jämnt längs randen, en ny om
        cellen står under vatten. Kursen är inåt: ett djur som korsar en
        linje har kursen cosinusfördelad runt linjens inåtnormal, så vinkeln
        mot normalen dras som `arcsin(2u − 1)`. Kroppens kväve bokförs som
        tillfört över randen (`World._nutrient_invandrat`).
        """
        if self.grid.torus:
            return 0
        G = self.grid
        S = self.store
        dt = float(ctx.dt)
        tau = max(dt, float(self.PP.invandring_fonster_man))
        tau_land = max(dt, float(self.PP.landskap_tau_man))
        t_nu = float(self.t)

        # (1) Förflyttningen per tick, för de djur som fanns förra ticken.
        fs = np.asarray(self._fauna_slots(), dtype=np.int64)
        ids = S.id[fs].astype(np.int64)
        xs = S.pos_x[fs].astype(np.float64)
        ys = S.pos_y[fs].astype(np.float64)
        if self._steg_forra is not None and fs.size and self._steg_forra[0].size:
            pid, px, py = self._steg_forra
            j = np.minimum(np.searchsorted(pid, ids), pid.size - 1)
            hit = pid[j] == ids
            if hit.any():
                d = np.hypot(xs[hit] - px[j[hit]], ys[hit] - py[j[hit]])
                a_s = 1.0 - math.exp(-dt / tau)
                self._steg_d += (float(d.mean()) - self._steg_d) * a_s
                self._steg_d2 += (float((d * d).mean()) - self._steg_d2) * a_s
                self._steg_vikt += (1.0 - self._steg_vikt) * a_s
        o = np.argsort(ids)
        self._steg_forra = (ids[o], xs[o], ys[o])

        # Regionens mallar: ett stickprov per tick, för en tom region.
        if self.agents:
            m = self.agents[int(self.rng.integers(len(self.agents)))]
            self._mallar.append(self._mall_ur(m))
        self._mallar = [f for f in self._mallar if t_nu - f["t"] <= tau_land]

        # (2) Geometrin: randens längd och bandets yta.
        n = int(G.n_cells)
        A_inne = float(n) * float(G.COL_SPACING) * float(G.ROW_SPACING)
        L = 6.0 * math.sqrt(2.0 * A_inne / (3.0 * math.sqrt(3.0)))
        if self._steg_vikt <= 0.0:
            return 0          # ingen förflyttning mätt än; utvandrarna väntar
        d_med = self._steg_d / self._steg_vikt
        d2_med = self._steg_d2 / self._steg_vikt
        w = math.sqrt(max(0.0, d2_med) * tau / dt)
        A_ute = L * w
        self._band_yta = A_ute
        if A_ute <= 0.0:
            return 0

        # (3) Tätheterna. Bandet startar i regionens täthet när det första
        # djuret finns: landskapet runt en region är som regionen.
        N_inne = float(len(self.agents))
        if self._rho_land is None:
            if N_inne <= 0.0 and self._utv_tick == 0:
                return 0
            self._rho_land = self._rho_ute = N_inne / A_inne
        e = int(self._utv_tick)
        self._utv_tick = 0
        self._rho_ute += e / A_ute
        x_land = (N_inne + self._rho_ute * A_ute) / (A_inne + A_ute)
        self._rho_land += (x_land - self._rho_land) * (1.0 - math.exp(-dt / tau_land))
        self._rho_ute += (self._rho_land - self._rho_ute) * (1.0 - math.exp(-dt / tau))

        # (4) Inströmningen.
        lam = max(0.0, self._rho_ute) * d_med * L / math.pi
        k = int(self.rng.poisson(lam)) if lam > 0.0 else 0
        k = min(k, int(max(0.0, self._rho_ute) * A_ute))
        if k <= 0:
            return 0
        if self._randceller is None:
            nb = np.asarray(G.neighbor_idx)
            rc = np.flatnonzero((nb >= n).any(axis=1)).astype(np.int64)
            ux = np.zeros(rc.size)
            uy = np.zeros(rc.size)
            for kk in range(nb.shape[1]):
                ute = nb[rc, kk] >= n
                ri = nb[rc[ute], kk] - n
                ux[ute] += np.asarray(G.ring_center_x)[ri] - np.asarray(G.cell_center_x)[rc[ute]]
                uy[ute] += np.asarray(G.ring_center_y)[ri] - np.asarray(G.cell_center_y)[rc[ute]]
            self._randceller = rc
            self._rand_inat = np.arctan2(-uy, -ux)
        rc = self._randceller
        made = 0
        # **Invandring i grupp** (0390, användarens beslut 4 december,
        # `docs/varldens-skala.md` 5.3 punkt 5): en flock korsar linjen
        # tillsammans. Mallen är en levande individ och dess flock
        # (`_grupp_ur`), och gruppen kommer in vid samma randcell med samma
        # kurs. Antalet `k` är individer som förut, och den sista gruppen
        # kortas till det som återstår, så att bandets bokföring är
        # oförändrad: varje medlem tas ur bandet. Ett varv per grupp; ett
        # varv där randcellen står under vatten är förbrukat, som förut.
        for _ in range(k):
            if made >= k or len(self.agents) >= int(self.PP.max_pop):
                break
            if self.agents:
                grupp = self._grupp_ur(self.agents[int(self.rng.integers(len(self.agents)))])
                mallar = [self._mall_ur(g) for g in grupp]
            elif self._mallar:
                # En tom region har bara stickproven, och deras flockar finns
                # inte kvar: gruppen är en individ.
                grupp = None
                mallar = [self._mallar[int(self.rng.integers(len(self._mallar)))]]
            else:
                break
            mallar = mallar[:k - made]
            for _ in range(_TORR_FORSOK):
                ii = int(self.rng.integers(rc.size))
                c = int(rc[ii])
                x = float(G.cell_center_x[c])
                y = float(G.cell_center_y[c])
                if not self._ar_vatten(x, y):
                    break
            else:
                continue
            kurs = float(self._rand_inat[ii]) + math.asin(2.0 * float(self.rng.random()) - 1.0)
            nya = []
            for j, f in enumerate(mallar):
                if len(self.agents) >= int(self.PP.max_pop):
                    break
                xj, yj = x, y
                if j > 0:
                    # Medlemmarna står inom randcellen kring den första: en
                    # skiva med cellens inre radie, som ryms i cellen.
                    rr = 0.5 * float(G.COL_SPACING) * math.sqrt(float(self.rng.random()))
                    th = 2.0 * math.pi * float(self.rng.random())
                    xj = x + rr * math.cos(th)
                    yj = y + rr * math.sin(th)
                nya.append(self._invandra(f, xj, yj, kurs))
                self._rho_ute -= 1.0 / A_ute
                made += 1
            if grupp is not None and len(nya) > 1:
                self._knyt_grupp(grupp[:len(nya)], nya)
        return made

    def _grupp_ur(self, mall: Agent) -> list:
        """
        Mallen och dess flock (0390). Varje levande kamrat i mallens
        `_flock` följer med sannolikheten lika med mallens affinitet till
        den: bandet är lika starkt som sannolikheten att gå tillsammans, och
        ingen tröskel behöver väljas. Kamraterna dras i id-ordning, så att
        samma frö ger samma grupp. Mallen står först.
        """
        fl = getattr(mall, "_flock", None) or {}
        if not fl:
            return [mall]
        av_id = {int(q.id): q for q in self.agents if q.body.alive}
        grupp = [mall]
        for cid in sorted(fl):
            q = av_id.get(int(cid))
            if q is None or q is mall:
                continue
            if float(self.rng.random()) < float(fl[cid]):
                grupp.append(q)
        return grupp

    def _knyt_grupp(self, forlagor: list, nya: list) -> None:
        """
        De nya i en grupp känner varandra som förlagorna gjorde (0390):
        affiniteten från `nya[i]` till `nya[j]` är förlagornas, och var
        kamraten sågs senast är platsen där gruppen kom in. Utan det vore
        gruppen främlingar som råkar stå i samma cell.
        """
        for i, a in enumerate(nya):
            fl_o = getattr(forlagor[i], "_flock", None) or {}
            fl = getattr(a, "_flock", None)
            if fl is None:
                fl = {}
                a._flock = fl
            sett = getattr(a, "_flock_sett", None)
            if sett is None:
                sett = {}
                a._flock_sett = sett
            for j, b in enumerate(nya):
                if j == i:
                    continue
                w = float(fl_o.get(int(forlagor[j].id), 0.0))
                if w <= 0.0:
                    continue
                fl[int(b.id)] = w
                sett[int(b.id)] = (float(b.x), float(b.y), float(b.heading))

    def _mall_ur(self, a: Agent) -> dict:
        """Mallen för en invandrare: arvsmassan och kroppens tillstånd hos `a`."""
        b = a.body
        return dict(t=float(self.t), genome=a.genome, M=float(b.M), M_fast=float(b.M_fast),
                    M_slow=float(b.M_slow), N_pool=float(getattr(b, "N_pool", 0.0)),
                    W=float(b.W), D=float(b.D), alder=float(self.t) - float(a.birth_t))

    def _invandra(self, f: dict, x: float, y: float, kurs: float) -> Agent:
        """Skapa en invandrare ur mallen `f` på platsen (x, y) med kursen `kurs`."""
        g = child_genome_from_parent(f["genome"], rng=self.rng, cfg=self.MC)
        a = Agent(AP=self.AP, genome=g, x=x, y=y, heading=float(kurs))
        a.bind_grid(self.grid)
        a.bind_world(self.world)
        a.bind_store(self.store)
        a.bind_wrapper_lookup(self._agent_for_slot)
        alder = float(f["alder"])
        a.birth_t = float(self.t) - alder
        b = a.body
        b.M = float(f["M"])
        b.M_fast = float(f["M_fast"])
        b.M_slow = float(f["M_slow"])
        b.N_pool = min(float(f["N_pool"]), float(b.N_pool_cap()))
        b.W = float(f["W"])
        b.D = float(f["D"])
        b.clamp_energy_to_cap()

        key = (tuple(g.layer_sizes), str(g.act))
        bank = self._banks.get(key)
        if bank is None:
            bank = ParamBank.create(key[0], key[1], capacity=int(self.PP.max_pop))
            self._banks[key] = bank
        pslot = bank.alloc()
        bank.write_genome(pslot, g)
        a._policy_key = key
        a._policy_slot = pslot

        self._ensure_store_capacity(1)
        s = self.store.alloc_slot()
        a.store_slot = int(s)
        self.store.write_agent(s, a, self.grid)
        self._write_spatial_to_store(s, a.x, a.y)
        self.store.age[s] = np.float32(alder)
        a._bearare = bool(float(self.rng.random()) < 0.5)
        self._slot_to_agent[int(s)] = a
        self.ft.ta(a)
        # Ingen avsvalning: ingen unge följer med invandraren (0372). Draget
        # ur slumpströmmen står kvar.
        self.rng.uniform(0.0, self._avsvalning(a))
        self.store.repro_cd[s] = np.float32(0.0)
        self._write_gestation_to_store(s, a)

        st = float(self.store.structure[s])
        p = 1.0 - min(1.0, max(0.0, st))
        N_body = float(b.M) * N_PER_KG_PROTEIN * p + float(b.N_pool) * N_PER_KG_PROTEIN
        self.world._nutrient_added_total += N_body
        self.world._nutrient_invandrat += N_body
        self._efl_add("E_invandrat", float(b.E_total()))
        self._emit_birth(self.t, a, parent=None)
        self.agents.append(a)
        self._n_invandrare += 1
        self._fauna_slots(rebuild=True)
        return a

    def _flush_body_outputs(self, a: Agent) -> None:
        """
        Töm kroppens ackumulerade utflöden till den cell agenten står i.

        `Body` har ingen världsreferens och ska inte få en — fysiologikärnan
        bokför vad som lämnat kroppen, passet placerar det i världen. Exkrement
        går till detritus och måste brytas ner innan det blir tillgängligt;
        förbränningens kväve går direkt till den fria näringspoolen.
        """
        b = a.body

        out_kg = float(b.out_excreta_kg)
        if out_kg > 1e-15:
            s_out = float(b.out_excreta_struct_kg) / out_kg
            self.world.excrete_at(float(a.x), float(a.y), out_kg, s_out)
        b.out_excreta_kg = 0.0
        b.out_excreta_struct_kg = 0.0

        out_n = float(b.out_nutrient_kg)
        if out_n > 1e-18:
            self.world.add_nutrient(int(self.grid.cell_of(float(a.x), float(a.y))), out_n)
        b.out_nutrient_kg = 0.0

    def _uppdatera_diande(self, ctx: "StepCtx") -> None:
        """Summera de diande ungarnas våta massa per mor, för `M_carry`."""
        t = float(ctx.t)
        d: dict[int, float] = {}
        for a in self.agents:
            if not a.body.alive:
                continue
            if not a.dias(t):
                continue
            d[int(a.mother_id)] = d.get(int(a.mother_id), 0.0) + a.body.M_wet()
        self._diande_per_mor = d

    def _step_body_system(
        self,
        ctx: "StepCtx",
        body_batch: BodyBatch,
    ) -> None:
        """
        Kroppens pass över alla djur i en numbakärna (P12 E1, 0406).

        `Body.step` äger semantiken och körs fortfarande av
        `_step_body_system_python`; kärnan i `kropp_karna.py` gör samma räkning
        för alla djur på en gång och är bitlik med den. Tillståndet samlas
        från kropparna till arrayer, kärnan räknar, och resultatet skrivs
        tillbaka djur för djur i samma ordning som förut, följt av samma
        efterarbete (`_efter_kroppen`).

        Djuren är oberoende av varandra i steget: inget djur läser något ett
        annat djurs steg skrivit. Det enda som binder dem är slumpströmmen för
        den slumpmässiga döden, och den dras här i djurens ordning efter
        kärnan. Ett djur som kärnans vakter stoppar före räkningen (icke-ändligt
        tillstånd eller indata) går genom `Body.step` som förut.
        """
        if not KROPP_I_KARNA or bool(getattr(self.AP, "assert_ledger", False)):
            return self._step_body_system_python(ctx, body_batch)
        body_inputs = body_batch.body_inputs
        body_slots = body_batch.body_slots
        if not body_inputs:
            return

        rader = []
        for i, (a, body_in) in enumerate(body_inputs):
            if not a.body.alive:
                continue
            rader.append((i, a, body_in))
        n = len(rader)
        if n == 0:
            return

        dpm = self._diande_per_mor
        store_age = self.store.age
        # Kroppens tillstånd ur tabellen (0437): ett block av djurens rader.
        FT = self.ft.T
        rr = self.ft.rader([r[1] for r in rader])
        S = np.ascontiguousarray(FT[rr, _ft_mod.KB0:_ft_mod.KB1])
        K_ = _KROPP_K
        # Reservens energi före steget, som `Body.E_total`.
        E_pre = S[:, kk.S_M_FAST] * K_[kk.K_E_GLY] + S[:, kk.S_M_SLOW] * K_[kk.K_E_LIP]
        Pm = np.ascontiguousarray(
            self._parametrar([r[1] for r in rader], rr)[rr, _PK0:_PK1])
        # Indata ur tabellen (0445): de tretton första ur rörelsepasset och
        # temperaturen ur planen. Nedsänkningen, åldern och den burna
        # massan fylls per djur nedan.
        I = np.empty((n, kk.NI), dtype=np.float64)
        I[:, :_NI_TAB] = FT[rr, _ft_mod.KI0:_ft_mod.KI1]
        I[:, kk.I_TENV] = FT[rr, _ft_mod.K_P_TLOC]
        # Nedsänkningen, åldern och den burna massan i svep (0447).
        _sl = np.asarray(body_slots, dtype=np.int64)[[r[0] for r in rader]]
        slots = _sl.tolist()
        I[:, kk.I_AGE] = np.where(_sl >= 0, store_age[np.where(_sl >= 0, _sl, 0)], 0.0)
        if dpm:
            I[:, kk.I_CARRIED] = [float(dpm.get(int(r[1].id), 0.0)) for r in rader]
        else:
            I[:, kk.I_CARRIED] = 0.0
        _w = self.world
        _g = self.grid
        if getattr(_w, "drainage", None) is None:
            I[:, kk.I_SUBM] = 0.0
        elif _g.torus:
            I[:, kk.I_SUBM] = [r[1]._water_factor() for r in rader]
        else:
            _C = np.zeros(rk.NC, dtype=np.float64)
            _C[rk.C_LEAN] = _ph.LEAN_DM_FRAC
            _C[rk.C_LENGTH_UNIT] = _ph.LENGTH_UNIT_M
            _C[rk.C_SUBM] = float(_w.WP.submerged_threshold)
            _C[rk.C_CW] = _g.COL_SPACING
            _C[rk.C_RH] = _g.ROW_SPACING
            _C[rk.C_SQRT3] = _grid_mod._SQRT3
            _C[rk.C_W] = float(_g.width)
            _C[rk.C_H] = float(_g.height)
            _vf = np.empty(n, dtype=np.float64)
            rk.vatten_kernel(
                FT, self.ft.P, rr, _ft_mod.K_X, _ft_mod.K_Y,
                _ft_mod.KB0 + kk.S_M, _PR0 + rk.R_RHO, _PR0 + rk.R_DEPTH_FLOOR,
                _PR0 + rk.R_BUOY, _C, _g.rc_cell, np.asarray(_w.water), _vf)
            I[:, kk.I_SUBM] = _vf

        T = np.empty_like(S)
        status = np.empty(n, dtype=np.int64)
        p_haz = np.empty(n, dtype=np.float64)
        dra = np.empty(n, dtype=np.bool_)
        klamp = np.empty(n, dtype=np.bool_)
        varst = np.empty(n, dtype=np.bool_)
        DMG = np.zeros((n, kk.NDMG), dtype=np.float64)
        REP = np.zeros((n, kk.NREP), dtype=np.float64)
        LED = np.zeros((n, kk.NLED), dtype=np.float64)
        FLX = np.zeros((n, kk.NFLX), dtype=np.float64)
        rng = ctx.rng
        matt = KROPP_RESERV_MATT is not None
        RM = np.zeros((n if matt else 1, kk.NRES, 4), dtype=np.float64)
        kk.kropp_kernel(S, Pm, I, _KROPP_K, float(ctx.dt), rng is not None,
                        T, status, p_haz, dra, klamp, varst,
                        DMG, REP, LED, FLX, matt, RM)

        # Den slumpmässiga döden: ett drag per flaggat djur som klarat den
        # bestämda döden, i djurens ordning, som i `Body.step`.
        if rng is not None:
            idx = np.flatnonzero(dra & ((status == kk.ST_KLAR)
                                        | (status == kk.ST_GUARD_POST)))
            if idx.size:
                u = rng.random(idx.size)
                dog = idx[u < p_haz[idx]]
                status[dog] = kk.ST_HAZARD

        # Kärnans tillstånd skrivs i tabellen för alla djur som inte går
        # genom `Body.step` (0437): raden före svansen för den som dog av
        # slumpen, annars kärnans rad. De tre sista kolumnerna läser kärnan
        # bara.
        _ut = S.copy()
        _haz = status == kk.ST_HAZARD
        if _haz.any():
            _ut[_haz] = T[_haz]
        _karn = ~((status == kk.ST_GUARD_PRE) | (status == kk.ST_GUARD_IN))
        FT[rr[_karn], _KB_SKRIV] = _ut[_karn, :kk.NS - 3]
        st_l = status.tolist()
        for k, (i, a, body_in) in enumerate(rader):
            b = a.body
            st = st_l[k]
            if st == kk.ST_GUARD_PRE or st == kk.ST_GUARD_IN:
                b.step(
                    ctx,
                    speed=body_in.speed,
                    activity=body_in.activity,
                    food_bio_kg=body_in.food_bio_kg,
                    food_carcass_kg=body_in.food_carcass_kg,
                    food_bio_J=body_in.food_bio_J,
                    food_carcass_J=body_in.food_carcass_J,
                    assim_bio_kg=body_in.assim_bio_kg,
                    assim_carcass_kg=body_in.assim_carcass_kg,
                    assim_bio_J=body_in.assim_bio_J,
                    assim_carcass_J=body_in.assim_carcass_J,
                    assim_bio_N=body_in.assim_bio_N,
                    assim_carcass_N=body_in.assim_carcass_N,
                    pheno=a.pheno,
                    extra_drain=body_in.E_move,
                    T_env=body_in.Tloc,
                    submersion=float(I[k, kk.I_SUBM]),
                    age_s=float(I[k, kk.I_AGE]),
                    carried_kg=float(I[k, kk.I_CARRIED]),
                )
            else:
                if matt:
                    for c in range(kk.NRES):
                        if RM[k, c, 0] != 0.0:
                            KROPP_RESERV_MATT(kk.RES_ETIKETT[c],
                                              float(RM[k, c, 1]),
                                              float(RM[k, c, 2]),
                                              float(RM[k, c, 3]))
                b._d_damage = tuple(DMG[k].tolist())
                b._d_repair = tuple(REP[k].tolist())
                if st == kk.ST_KLAR or st == kk.ST_GUARD_POST:
                    if klamp[k]:
                        b.guard_last = b._guard_snapshot("post_clamp")
                if st == kk.ST_KLAR:
                    led = LED[k].tolist()
                    led[0] = led[0] != 0.0
                    led[36] = led[36] != 0.0
                    b._d_ledger = tuple(led)
                    b._d_flux = tuple(FLX[k].tolist())
                    if varst[k]:
                        b._d_ledger_worst = b._d_ledger
                elif st == kk.ST_GUARD_POST:
                    b.guard_last = b._guard_snapshot("post_state")
                    b.death_cause = "guard_post"
                    b.alive = False
                else:
                    b.death_cause = _KROPP_DODSORSAK[st]
                    b.alive = False
            self._flush_body_outputs(a)
            a.last_B0 = float(body_in.B0)
            a.last_C0 = float(body_in.C0)

        self._efter_kropparna(rader, slots, S, T, status, Pm, E_pre, LED, FLX)

    def _efter_kropparna(self, rader, slots, S, T, status, Pm, E_pre,
                         LED, FLX) -> None:
        """
        `_efter_kroppen` över alla djur på en gång, för kärnans väg (0407):
        energiflödena och store. Utflödet till cellen och `last_B0`/`last_C0`
        görs djur för djur i passet.

        **Energiflödena** summeras per nyckel i djurens ordning med
        `np.add.accumulate`, som är en löpande summa, `((acc + v1) + v2) …`,
        alltså samma tal som `_efl_add` djur för djur. Nycklar som saknas
        läggs in med noll i den ordning djuren först rör dem, så att
        ordbokens ordning blir densamma. **Store** skrivs med index; varje
        djur har sin egen slot, och inget i passet läser det som skrivs.
        """
        n = len(rader)
        # Sluttillståndet per djur: kärnans rad, raden före svansen för den
        # som dog av slumpen, och kroppen själv för den som gick genom
        # `Body.step`.
        F = S.copy()
        haz = status == kk.ST_HAZARD
        if haz.any():
            F[haz] = T[haz]
        fall = (status == kk.ST_GUARD_PRE) | (status == kk.ST_GUARD_IN)
        levande = status == kk.ST_KLAR
        if fall.any():
            for k in np.flatnonzero(fall).tolist():
                b = rader[k][1].body
                F[k] = _KROPP_S_HAMTA(b)
                levande[k] = bool(b.alive)
        K = _KROPP_K
        E_tot = F[:, kk.S_M_FAST] * K[kk.K_E_GLY] + F[:, kk.S_M_SLOW] * K[kk.K_E_LIP]

        # Energiflödena.
        efl = self._efl
        dE = E_tot - E_pre
        if not all(k in efl for k in _EFL_ALLA):
            for k in range(n):
                for nyckel in (_EFL_LEVANDE if levande[k] else _EFL_DOENDE):
                    if nyckel not in efl:
                        efl[nyckel] = 0.0
        iv = np.flatnonzero(levande)
        if iv.size:
            V = np.empty((iv.size + 1, len(_EFL_LEVANDE)), dtype=np.float64)
            V[0] = [efl[nyckel] for nyckel in _EFL_LEVANDE]
            V[1:, 0] = dE[iv]
            V[1:, 1:1 + len(_EFL_FLOW_INDEX)] = FLX[iv][:, _EFL_FLOW_KOL]
            V[1:, 1 + len(_EFL_FLOW_INDEX):] = LED[iv][:, _EFL_LEDGER_KOL]
            summa = np.add.accumulate(V, axis=0)[-1].tolist()
            for nyckel, v in zip(_EFL_LEVANDE, summa):
                efl[nyckel] = v
        idd = np.flatnonzero(~levande)
        if idd.size:
            V = np.empty(idd.size + 1, dtype=np.float64)
            V[0] = efl["E_step_store_dying"]
            V[1:] = dE[idd]
            efl["E_step_store_dying"] = float(np.add.accumulate(V)[-1])

        # Store.
        st = self.store
        sl = np.asarray(slots, dtype=np.int64)
        ok = (sl >= 0) & (sl < int(st.n))
        if not ok.all():
            sl = sl[ok]
            F = F[ok]
            E_tot = E_tot[ok]
            levande = levande[ok]
            Pm = Pm[ok]
        M_l = F[:, kk.S_M] / K[kk.K_LEAN]
        rc = F[:, kk.S_RES_CAP]
        cap = np.where(rc != 0.0, rc, Pm[:, kk.P_E_CAP_PER_M])
        E_cap = cap * np.where(M_l > 1e-9, M_l, 1e-9)
        st.alive[sl] = levande
        st.mass[sl] = F[:, kk.S_M].astype(np.float32)
        st.energy[sl] = E_tot.astype(np.float32)
        st.energy_cap[sl] = E_cap.astype(np.float32)
        st.damage[sl] = F[:, kk.S_D].astype(np.float32)
        st.wear[sl] = F[:, kk.S_W].astype(np.float32)
        st.gestating[sl] = F[:, kk.S_GESTATING] != 0.0
        st.gest_M[sl] = F[:, kk.S_GEST_M].astype(np.float32)
        st.gest_E_J[sl] = F[:, kk.S_GEST_E].astype(np.float32)
        st.gest_M_target[sl] = F[:, kk.S_GEST_TGT].astype(np.float32)

    def _step_body_system_python(
        self,
        ctx: "StepCtx",
        body_batch: BodyBatch,
    ) -> None:
        """
        Kroppens pass i Python, djur för djur: referensvägen som äger
        semantiken (0406). `_step_body_system` går genom kärnan.

        Kör fysiologisk kroppsdynamik som eget pass efter move_system.
    
        Detta håller fortfarande Body.step() intakt, men flyttar subsystemgränsen
        ut ur move_system så att rörelse och fysiologi inte längre är samma pass.
        """
        body_inputs = body_batch.body_inputs
        body_slots = body_batch.body_slots
        if not body_inputs:
            return
    
        for i, (a, body_in) in enumerate(body_inputs):
            if not a.body.alive:
                continue
        
            slot = int(body_slots[i])
            age_s = float(self.store.age[slot]) if slot >= 0 else 0.0
            _E_pre = float(a.body.E_total())
            # Modern bär sina diande ungar: deras våta massa belastar hennes
            # basal, värmeledning och rörelse som all annan massa (0218).
            buren = 0.0
            if self._diande_per_mor:
                buren = float(self._diande_per_mor.get(int(a.id), 0.0))
            
            a.body.step(
                ctx,
                speed=body_in.speed,
                activity=body_in.activity,
                food_bio_kg=body_in.food_bio_kg,
                food_carcass_kg=body_in.food_carcass_kg,
                food_bio_J=body_in.food_bio_J,
                food_carcass_J=body_in.food_carcass_J,
                assim_bio_kg=body_in.assim_bio_kg,
                assim_carcass_kg=body_in.assim_carcass_kg,
                assim_bio_J=body_in.assim_bio_J,
                assim_carcass_J=body_in.assim_carcass_J,
                assim_bio_N=body_in.assim_bio_N,
                assim_carcass_N=body_in.assim_carcass_N,
                pheno=a.pheno,
                extra_drain=body_in.E_move,
                T_env=body_in.Tloc,
                submersion=a._water_factor(),
                age_s=age_s,
                carried_kg=buren,
            )

            self._efter_kroppen(a, slot, body_in, _E_pre)

    def _efter_kroppen(self, a: Agent, slot: int, body_in, _E_pre: float) -> None:
        """
        Det som följer på kroppens steg för ett djur: utflödena till cellen,
        energiflödena, store och dräktigheten. Gemensamt för kärnan och
        Python-vägen (0406), i samma ordning som förut.
        """
        self._flush_body_outputs(a)

        # Ett djur som dör i steget lämnar det före ledgern, och dess
        # `last_flux` är då förra tickens. Reservens förändring bokförs
        # ändå, men odelad.
        _dE = float(a.body.E_total()) - _E_pre
        if a.body.alive:
            self._efl_add("E_step_store", _dE)
            # Kroppens diagnostik är en tupel i nycklarnas ordning sedan
            # 0405 och läses utan att ordboken byggs.
            fl = a.body._d_flux
            if isinstance(fl, tuple):
                for k, j in _EFL_FLOW_INDEX:
                    self._efl_add(k, float(fl[j]))
            elif isinstance(fl, dict):
                for k in _EFL_FLOW_KEYS:
                    self._efl_add(k, float(fl.get(k, 0.0)))
            led = a.body._d_ledger
            if isinstance(led, tuple):
                for k, j in _EFL_LEDGER_INDEX:
                    self._efl_add(k, float(led[j]))
            elif isinstance(led, dict):
                for k in _EFL_LEDGER_KEYS:
                    self._efl_add(k, float(led.get(k, 0.0)))
        else:
            self._efl_add("E_step_store_dying", _dE)

        self._write_alive_to_store(slot, a.body.alive)
        self._write_body_surface_to_store(slot, a)
        
        a.last_B0 = float(body_in.B0)
        a.last_C0 = float(body_in.C0)
        
        if slot >= 0:
            self._write_gestation_to_store(slot, a)

    def _step_interaction_system(self, ctx: "StepCtx") -> None:
        """
        Hantera organism–organism-interaktioner efter movement/body:
          - predation
          - mating-initiering
    
        Detta pass ska innehålla sådant som kräver att individerna redan har
        uppdaterat position och kroppstillstånd för ticken, men ännu inte har
        städats bort via death/birth-pass.
        """
        # Interaction-systemets geometri ska nu läsas store-first via slotar.
        # Wrapperobjekten används här främst för kvarvarande intern biologilogik.
        self._step_predation(ctx)
    
        for a in self.agents:
            if not a.body.alive:
                continue
            self._try_mating(a, ctx)
            
    def _step_predation(self, ctx: "StepCtx") -> None:
        """
        Verkställ predation mot lokalt detekterade mål.
        """
        dt = float(ctx.dt)
    
        attack_range = float(self.AP.attack_range)
    
        attack_score_min = float(getattr(self.AP, "attack_score_min", 0.18))
        predator_trait_min = float(getattr(self.AP, "predator_trait_min", 0.20))
    
        for predator in self.agents:
            if not predator.body.alive:
                continue
    
            pred_trait = float(getattr(predator.pheno, "predation", 0.0))
            pred_diet = float(getattr(predator.pheno, "diet", 0.5))
            hunt_diet_exp = float(getattr(predator.AP, "hunt_diet_exp", 1.5))
            hunt_eff = pred_trait * (pred_diet ** hunt_diet_exp)
            if hunt_eff < predator_trait_min:
                continue
    
            hit = getattr(predator, "_cached_agent_hit", None)
            if not isinstance(hit, tuple) or len(hit) < 5:
                continue
    
            _, _, _, hit_slot, hit_id = hit[:5]
            if int(hit_slot) < 0:
                continue
    
            store = self.store
            s = int(hit_slot)
            if s >= int(store.n):
                continue
            if not bool(store.alive[s]) or int(store.kind[s]) != 0:
                continue
            if int(store.id[s]) != int(hit_id):
                continue
    
            prey = self._agent_for_slot(s)
            if prey is None or prey is predator:
                continue
            
            pred_slot = int(predator.store_slot)
            prey_slot = int(prey.store_slot)
            
            dist = self._slot_distance(pred_slot, prey_slot)
            if dist > attack_range:
                continue
    
            score = predator.attack_score(prey, dist)
            if score <= attack_score_min:
                continue
    
            # **Anfallet kostar en rusning (0243).** Rusningens effekt gånger
            # dess längd, räknad på angriparens basal; se
            # `AgentParams.anfall_effektfaktor`. Straffet för att jaga med
            # växtätarkost, `hunt_mismatch_cost`, är borttaget: det saknade
            # mekanism, och efter 0240–0242 finns en — ett trubbigt vapen betalar
            # rusningen men skadar nästan inget.
            _E_anfall = predator.anfallets_energi_J()
            _E_pre = float(predator.body.E_total())
            predator.body.take_energy(_E_anfall, dt=dt)
            self._efl_add("E_attack", float(predator.body.E_total()) - _E_pre)
            self._write_body_surface_to_store(predator.store_slot, predator)
    
            # **Skadan följer arbetet i stöten (0242).**
            #
            # Muskelkraften är ∝ M^(2/3), muskeltvärsnittet, och slaglängden ∝
            # M^(1/3), kroppens längd; arbetet i en stöt är deras produkt och
            # därmed ∝ angriparens massa. Vapnet koncentrerar arbetet till ett
            # tryck som får vävnaden att brista, och skadan `D` är en *andel* av
            # mottagarens vävnad. Alltså
            #
            #     dD = D_max · (1 + k·vapen) / (1 + k) · M_angripare / M_mottagare
            #
            # per anfall, där knuffen är grunden och vapnet en förstärkning
            # (0245); se `phenotype.skada_per_anfall`. Ett rovdjur dödar ett mindre byte lätt, ett jämstort
            # bara med fullt vapen, och ett större kräver flera anfall.
            #
            # **Skalan är förankrad i beteendet:** ett fullt beväpnat rovdjur
            # dödar ett jämstort byte i ett anfall. Ett anfall tar minuter och
            # ryms i en tick, så skadan tillämpas en gång per anfall och inte per
            # tidsenhet.
            #
            # Den gamla formen var `0,3 · max(0,25; poäng) · jaktförmåga ·
            # M^0,5 · dt`. Konstanten hette "per sekund" men gällde per månad,
            # så ett helt tick av anfall gav bytet under en procent skada:
            # predationen dödade ingen i någon mätning sedan p219. Poängen är
            # dessutom ett beslutsvärde, inte fysik, och bytets storlek saknades.
            # Se `docs/design-regleringen.md`, mekanism 1.
            dD = skada_per_anfall(pred_trait,
                                  float(predator.body.M_lean_wet()),
                                  float(prey.body.M_lean_wet()),
                                  float(prey.body.AP.D_max))
            # Dödsorsaken måste sättas här. Det här är den enda av sex
            # dödsvägar som dödar utanför `Body.step()`, och den satte
            # tidigare ingenting — `records.death_record` föll då tillbaka
            # på "unknown". Följden var att predationen var osynlig i
            # life-loggen och felaktigt beskrevs som död kod i tre
            # statusanalyser. Signaturen är entydig: samtliga 38 `unknown`
            # över p75, p77 och p78 har D = 1,000000 exakt, vilket bara
            # `min(D + dD, D_max)` producerar.
            self._tillfor_skada(prey, dD, "predation")

            # **Bytet slår tillbaka (0244).** Samma fysik åt andra hållet: bytets
            # arbete i sina stötar, gånger dess vapens verkan (0245), delat med
            # angriparens massa. Anfallet är ett utbyte och inte en ensidig
            # handling; ett byte med horn eller klor skadar den som anfaller
            # det, och ett jämstort byte med fullt vapen dödar angriparen lika
            # säkert som omvänt. Skadan tas även av ett byte som dör i samma
            # anfall, eftersom stötarna växlas under minuterna anfallet varar.
            #
            # Förenkling: båda slår fullt under hela anfallet. Att det ena
            # djuret ger upp eller flyr innan det andra är färdigt är
            # uthållighetskriget, som kommer med striden mellan artfränder.
            dD_angr = skada_per_anfall(float(getattr(prey.pheno, "predation", 0.0)),
                                       float(prey.body.M_lean_wet()),
                                       float(predator.body.M_lean_wet()),
                                       float(predator.body.AP.D_max))
            # Egen orsak, så att det syns i life-loggen vem som dog av att
            # anfalla och vem som dog av att bli anfallen.
            self._tillfor_skada(predator, dD_angr, "försvar")

    def _tillfor_skada(self, djur, dD: float, orsak: str) -> None:
        """
        Skada från ett annat djur: `D` ökar med `dD` till högst `D_max`, ytan
        skrivs till store:n, och når skadan taket dör djuret med `orsak` som
        dödsorsak. Gemensam för striden om betet och anfallets båda sidor
        (0257); de dödar utanför `Body.step()` och måste därför själva sätta
        orsaken och spegla `alive` till store:n.
        """
        D_max = float(djur.body.AP.D_max)
        djur.body.D = min(float(djur.body.D) + dD, D_max)
        self._write_body_surface_to_store(djur.store_slot, djur)
        if float(djur.body.D) >= D_max:
            djur.body.death_cause = orsak
            djur.body.alive = False
            self._write_alive_to_store(djur.store_slot, False)
    
    
    def _step_lactation(self, ctx: "StepCtx") -> None:
        """
        Modern mjölkar sina ungar (0218).

        **Varför en överföring per tick och inte en gåva vid födseln.** Ungens
        reservtak är `reserve_cap · mager våt massa`, och en unge på fyrtio
        gram kan inte bära veckors energi — det är därför laktation finns.
        Mätningen efter 0217 visade vad följden blev utan den: nyfödda tappade
        1,9 % av kroppsmassan per tick och dog på tio tick, eftersom den
        obligatoriska kväveförlusten måste tas ur den egna vävnaden.

        **Mjölken bär både energi och protein.** Det andra är det som
        mätningen pekade ut: ungen föds med tom kvävepool.

        **Radien är liten.** Kommer ungen utanför får den ingen mjölk, vilket
        ger ett verkligt selektionstryck på att hålla ihop — flockdriften
        finns redan som bärare. Dör modern upphör mjölken.

        Modern betalar materialet och syntesarbetet ur sin reserv och sin
        kvävepool, och mjölkar inte under `MILK_MOTHER_FLOOR` av sitt
        reservtak: kullen får inte tömma hennes sista buffert.
        """
        t = float(ctx.t)
        dt = float(ctx.dt)
        ungar = [a for a in self.agents if a.body.alive and a.dias(t)]
        if not ungar:
            return
        levande = {int(a.id): a for a in self.agents if a.body.alive}

        E_dm = milk_energy_per_kg_dm()
        E_res_dm = milk_reserve_energy_per_kg_dm()
        # Moderns kostnad per kilo mjölktorrsubstans: fettets och laktosens
        # energi plus syntesarbetet på hela mjölken. Proteinet tas ur hennes
        # kvävepool och räknas därför inte här.
        kostnad_dm = E_res_dm + E_dm * (1.0 / MILK_EFF - 1.0)
        k_basal = float(self.AP.k_basal)

        for ung in ungar:
            mor = levande.get(int(ung.mother_id))
            if mor is None or mor is ung:
                continue
            _, _, dist = ung._torus_delta_to(mor)
            if dist > MILK_RADIUS_CELLS:
                continue

            b = mor.body
            u = ung.body
            P_basal = k_basal * (b.M_wet() ** 0.75)
            spar = max(0.0, b.E_total() - MILK_MOTHER_FLOOR * b.E_cap())
            m = min(
                MILK_MAX_X_BASAL * P_basal * dt / E_dm,   # hennes takt
                spar / max(1e-30, kostnad_dm),            # hennes reserv
                float(b.N_pool) / MILK_DM_PROTEIN,        # hennes kväve
                max(0.0, u.E_cap() - u.E_total()) / max(1e-30, E_res_dm),
                max(0.0, u.N_pool_cap() - float(u.N_pool)) / MILK_DM_PROTEIN,
            )
            if m <= 1e-15:
                continue

            _E_mor_pre = float(b.E_total())
            betalt = float(b.take_energy(m * kostnad_dm, dt=dt, strypt=False))
            if kostnad_dm > 0.0:
                m = min(m, betalt / kostnad_dm)
            if m <= 1e-15:
                continue
            b.N_pool = max(0.0, float(b.N_pool) - m * MILK_DM_PROTEIN)

            _E_ung_pre = float(u.E_total())
            u.N_pool = float(u.N_pool) + m * MILK_DM_PROTEIN
            u.M_slow = float(u.M_slow) + m * MILK_DM_FAT
            u.M_fast = float(u.M_fast) + m * MILK_DM_CARB

            self._efl_add("E_milk_mor", float(b.E_total()) - _E_mor_pre)
            self._efl_add("E_milk_unge", float(u.E_total()) - _E_ung_pre)

            if int(getattr(mor, "store_slot", -1)) >= 0:
                self._write_body_surface_to_store(int(mor.store_slot), mor)
            if int(getattr(ung, "store_slot", -1)) >= 0:
                self._write_body_surface_to_store(int(ung.store_slot), ung)

    def _step_deaths(self) -> int:
        """
        Hantera död, carcass, slot-release och death events.
        Returnerar antal döda denna tick.
        """
        deaths = 0
        survivors: list[Agent] = []
    
        for a in self.agents:
            if not a.body.alive:
                # En död utan orsak betyder att någon väg dödar utanför de sex
                # kända, och den vägen är per definition oinstrumenterad.
                # Räknaren läses av check_death_cause_set i invariantsviten.
                if not str(getattr(a.body, "death_cause", "") or ""):
                    self._deaths_without_cause += 1

                self._banks[a._policy_key].release(a._policy_slot)
    
                # Strukturandelen måste läsas innan sloten frigörs; kadavret
                # ärver den från organismen som dog.
                struct = (
                    float(self.store.structure[int(a.store_slot)])
                    if a.store_slot >= 0
                    else 0.45
                )

                if a.store_slot >= 0:
                    self._write_alive_to_store(a.store_slot, False)
                    self._slot_to_agent[int(a.store_slot)] = None
                    self.store.release_slot(a.store_slot)
                a.store_slot = -1
                self.ft.slapp(a)
    
                body = a.body

                # Töm kroppens utflöden innan den nollställs, annars går
                # exkrement och kväve från sista ticken förlorade.
                self._flush_body_outputs(a)

                # **Kadavret är torrsubstans (0216).** Världens pooler räknar
                # torrt, som floran och förnan; kroppens vatten lämnar med
                # dess massa och bokförs först när vattnet blir en storhet
                # (steg 4 i docs/arkiv/sammansattning-och-vatten.md).
                M_tissue = float(body.M)
                M_res = float(body.M_fast) + float(body.M_slow)
                M_fetus = float(body.gest_M) if bool(body.gestating) else 0.0
                M_npool = float(getattr(body, "N_pool", 0.0))
                carcass_kg = M_tissue + M_res + M_fetus + M_npool

                # Reserven och fostret är labil vävnad; bara den committade
                # massan bär strukturmaterial. Kadavrets strukturandel blir
                # därmed massviktad, och en välgödd kropp lämnar ett mjukare
                # kadaver än en utsvulten. Den tidigare divisionen med
                # (1 - struktur) skalade upp reserven till kadaverekvivalenter
                # och skapade massa vid varje dödsfall.
                if carcass_kg > 1e-15:
                    # Askan sitter i vävnaden och i fostret; reserven och
                    # kvävepoolen är rena.
                    s_carc = min(1.0, max(0.0,
                                          (M_tissue + M_fetus) * struct / carcass_kg))
                    self.world.add_carcass(
                        float(a.x),
                        float(a.y),
                        amount_kg=carcass_kg,
                        rad=int(self.PP.carcass_rad),
                        structure=s_carc,
                    )
                    # **Kväveöverskottet mineraliseras (0216).** Kadaverpoolen
                    # härleder sitt kväve ur strukturandelen med växternas
                    # konstanter och kan bära högst 3,3 % per kilo; djurens
                    # magra torrsubstans bär ~13 %. Skillnaden går direkt till
                    # cellens fria näring, vilket är vad ett verkligt kadaver
                    # gör: det ger snabbt en kväverik fläck i marken. Kvar att
                    # rätta i steg 2 är att kadavrets *energi* för asätare
                    # räknas med förnans konstant och därför underskattar
                    # fettet.
                    _p = 1.0 - min(1.0, max(0.0, struct))
                    N_body = (N_PER_KG_PROTEIN * _p * (M_tissue + M_fetus)
                              + N_PER_KG_PROTEIN * M_npool)
                    N_pool_world = carcass_kg * nutrient_content(s_carc)
                    d_nut_death = N_body - N_pool_world
                    _cell = int(self.grid.cell_of(float(a.x), float(a.y)))
                    if d_nut_death > 0.0:
                        self.world.add_nutrient(_cell, d_nut_death)
                    elif d_nut_death < 0.0:
                        self.world.take_nutrient(_cell, -d_nut_death)

                # **Posten skrivs före nollställningen.** `death_record` läser
                # `body.M` och `body.E_total()`, och de raderades på raderna
                # nedan innan posten skrevs. Följden var att `M` och `E` var
                # exakt 0,0 i varje dödsfall i varje körning — 748 av 748 över
                # p189m:s tre frön. Ett instrument som tyst rapporterar noll är
                # värre än inget instrument, eftersom posten såg fullständig ut.
                deaths += 1

                self._efl_add("E_death", -float(body.E_total()))
                self._emit_death(
                    self.t,
                    a,
                    carcass_amount=carcass_kg,
                    carcass_rad=int(self.PP.carcass_rad),
                    M_reserve=M_res,
                    M_fetus=M_fetus,
                )

                body.M = 0.0
                body.M_fast = 0.0
                body.M_slow = 0.0
                body.gest_M = 0.0
                body.gestating = False
            else:
                survivors.append(a)
    
        self.agents = survivors
        return int(deaths)
    
    
    def _step_births(self, ctx: "StepCtx") -> int:
        """
        Hantera enbart födslar från redan etablerad gestation.
        Returnerar antal födda denna tick.
        """
        births = 0
        if len(self.agents) >= int(self.PP.max_pop):
            return 0
    
        children: list[Agent] = []
        cap = int(self.PP.max_pop)
    
        for a in self.agents:
            if len(self.agents) + len(children) >= cap:
                break
            if not a.body.alive:
                continue
    
            children.extend(self._try_birth(a, ctx))
    
        if children:
            self.agents.extend(children)
        births = len(children)
        return int(births)
    
    def _step_metabolism_system(self, ctx: StepCtx) -> None:
        """
        Store-first metabolism-pass för enkel fauna-state.
        
        I detta steg ägs nu:
          - store.age
          - store.repro_cd
        
        Båda uppdateras direkt här och läses senare från store av övriga pass.
        """
        dt = float(ctx.dt)
        if dt <= 0.0:
            return
    
        store = self.store
        fa = self._fauna_slots(rebuild=True)
        if fa.size == 0:
            return

        store.age[fa] = (store.age[fa].astype(np.float64, copy=False) + dt).astype(np.float32)
        # Klockan stannar inte vid noll. Positivt värde är tid kvar till
        # beredskap; negativt är tid *sedan* beredskapen inföll, och det är
        # parningsdriftens tidsfaktor. En storhet, en klocka — i stället för
        # ett andra ackumulerande fält som ska hållas i synk med det här.
        #
        # Samtliga läsare testar `> 0.0` och är därmed oberörda; se
        # `_ready_to_reproduce_slot`, `_mating_mode_slot` och `logstats`.
        # Fältet nollställs vid födsel och sätts om till `repro_cooldown_s`
        # vid varje reproduktion, så det driver inte iväg.
        store.repro_cd[fa] = (
            store.repro_cd[fa].astype(np.float64, copy=False) - dt
        ).astype(np.float32)
            
            
    def _step_sampling(self) -> None:
        """
        Emit sample event enligt samplinginställningar.
        """
        sd = float(self.PP.sample_dt)
        if not (sd > 0.0 and self.t + 1e-12 >= self._next_sample_t):
            return
    
        alive_now = [a for a in self.agents if a.body.alive]
        if alive_now:
            if int(self.PP.sample_avoid_repeat_k) > 0 and self._recent_sample_ids:
                k = int(self.PP.sample_avoid_repeat_k)
                recent = set(self._recent_sample_ids[-k:])
                pool = [a for a in alive_now if int(a.id) not in recent]
                if pool:
                    alive_now = pool
    
            a_pick = alive_now[int(self.rng.integers(0, len(alive_now)))]
            self._emit_sample(self.t, a_pick)
    
            if int(self.PP.sample_avoid_repeat_k) > 0:
                self._recent_sample_ids.append(int(a_pick.id))
    
        while self._next_sample_t <= self.t + 1e-12:
            self._next_sample_t += sd
    
    
    def _finalize_store_and_emit(
        self,
        *,
        dM_growth_flora: float,
        flora_established: int,
        flora_dispersed_mass: float,
        births: int,
        deaths: int,
    ) -> None:
        """
        Skriv tillbaka fauna till store, rebuild derived fields och emit loggar.
        """
        # OBS:
        # Faunas löpande store-state skrivs nu i subsystempassen:
        #   - spatial state i move_system
        #   - alive i body/interaction/death
        #   - mass/energy/damage/wear i body_system samt relevanta händelsepass
        # Därför görs ingen generell fauna-writeback här längre.
    
        # Efter faunapassen har bara medlemskapet kunnat ändras: djur som bytt
        # cell, födslar och dödsfall. Florans massa ändras i tillväxtpasset,
        # alltså före det första bygget, och betningen håller de härledda
        # fälten uppdaterade inkrementellt medan den äter. Andra bygget behöver
        # dem därför inte — och har ingen flyttat blir anropet en no-op.
        self.store.rebuild_spatial_index(with_flora_fields=False)
        self._flora_summary_cache = None
    
        self._last_flora_growth = float(dM_growth_flora)
        self._last_flora_established = int(flora_established)
        self._last_flora_dispersed_mass = float(flora_dispersed_mass)
    
        self._emit_world(self.t)
        self._emit_population(self.t, births=self._births_total, deaths=self._deaths_total)
        
    # -----------------------
    # main loop
    # -----------------------
    # --- Tidsbudgeten i skugga (0252) ------------------------------------------

    def budget_logg_oppna(self, path: str) -> None:
        """Slå på budgeten i skugga och skriv en JSON-rad per månad till `path`."""
        self._budget_fil = open(path, "w")
        self._budget_man = None
        self._budget_rad = None

    def budget_logg_stang(self) -> None:
        f = getattr(self, "_budget_fil", None)
        if f is None:
            return
        self._budget_skriv()
        f.close()
        self._budget_fil = None

    def _budget_skriv(self) -> None:
        R = self._budget_rad
        if not R or not R["n"]:
            return

        def q(v, ps=(10, 50, 90)):
            v = np.asarray(v, dtype=np.float64)
            v = v[np.isfinite(v)]
            return [round(float(x), 6) for x in np.percentile(v, ps)] if v.size else None

        n = R["n"]
        ut = {
            "manad": self._budget_man, "djurtick": n,
            "ms_per_tick": round(1e3 * R["sek"] / max(1, R["tick"]), 3),
            "somn_h_q": q(R["somn_h"]),
            "behov_g_q": q(np.asarray(R["behov_kg"]) * 1e3),
            "rho_atk_g_m2_q": q(np.asarray(R["rho"]) * 1e3),
            "tugga_mg_q": q(np.asarray(R["tugga"]) * 1e6),
            "intag_g_min_q": q(np.asarray(R["intag"]) * 1e3),
            "t_bete_h_q": q(np.asarray(R["t_bete"]) / 60.0),
            "vaken_h_q": q(np.asarray(R["vaken"]) / 60.0),
            "andel_bete_ryms_ej": round(float(np.mean(np.asarray(R["t_bete"]) > np.asarray(R["vaken"]))), 4),
            "strovfart_m_min_q": q(R["strov"]),
            "vinnare": {k: int(v) for k, v in R["vinnare"].items()},
        }
        if R["tarm_kg"]:
            # Aptiten ur tarmen (0259), i skugga.
            tb_t = np.asarray(R["t_bete_t"]); vk_all = np.asarray(R["vaken"])
            ut["tarm"] = {
                "tak_g_q": q(np.asarray(R["tarm_kg"]) * 1e3),
                "behov_g_q": q(np.asarray(R["behov_t_kg"]) * 1e3),
                "andel_kropp_per_dygn_q": q(R["per_kg_dygn"]),
                "andel_tarmen_binder": round(float(np.mean(R["tarm_binder"])), 4),
                "t_bete_h_q": q(tb_t / 60.0),
                "andel_bete_ryms_ej": round(float(np.mean(tb_t > vk_all)), 4),
            }
        if R["mal_d"]:
            d = np.asarray(R["mal_d"]); tf = np.asarray(R["mal_tfard"]); tb = np.asarray(R["mal_tbete"])
            vk = np.asarray(R["mal_vaken"])
            ut["foda"] = {
                "n": int(d.size),
                "andel_mal_egen_cell": round(float(np.mean(d == 0.0)), 4),
                "mal_avstand_m_q": q(d),
                "t_fard_min_q": q(tf),
                "t_bete_vid_malet_h_q": q(tb / 60.0),
                "andel_fard_och_bete_ryms_ej": round(float(np.mean(tf + tb > vk)), 4),
            }
            if R["mal_tbete_t"]:
                ut["foda"]["andel_fard_och_bete_ryms_ej_tarm"] = round(
                    float(np.mean(np.asarray(R["mal_tbete_t"]) > vk)), 4)
        self._budget_fil.write(json.dumps(ut, ensure_ascii=False) + "\n")
        self._budget_fil.flush()

    def _budget_mal(self, ctx: "StepCtx") -> None:
        """
        Tidsbudgetens mål för födan (0374, `docs/synens-axlar.md` 10b, "Målet
        väljs av budgeten"). Körs efter besluten och före rörelsen.

        För djur där födosöket eller svälten vinner väljs målet fritt inom
        synvidden (beslutat 25 september) som den cell där färd plus bete tar
        kortast tid:

            mål = argmin_c  d(c) / v_färd(M)  +  behov / I(M, ρ_åtk(c))

        `behov` är aptiten ur tarmen (`onskat_intag_kg`), `I` Shipleys
        intagstakt (`phenotype.intagstakt_kg_min`) och `ρ_åtk` bladen ovanför
        meristemrefugen per m², samma storheter som budgeten i skugga (0252)
        räknade. Den egna cellen har `d = 0`. Blir den bäst står djuret kvar och
        betar där: det rör sig inte medan det betar (användaren 4 december).
        Annars går det till målcellens mitt och betar där. Är betet oändligt
        långt i varje cell, eller är djuret mätt, gäller dagens rörelse
        respektive stillastående.

        **Målet är en planta** (0418). Djuret går inte till målcellens mitt
        utan till den planta i målcellen som har något ätbart ovanför
        meristemrefugen och står närmast djuret. Väl där betar det de
        närmaste plantorna först (`_consume_flora_from_store`). För en
        speglad cell läggs plantans läge relativt cellens mitt på den
        speglade cellens plats, som djuret ser den.

        **Vägen ska vara torr** (0427). En cell bortom vatten djupare än
        djuret självt kan inte bli mål (`_torr_vag`). Förut valdes den, och
        rörelsen stannade vid stranden: av hungriga djur med ett mål hade
        72 % vatten på linjen, och av dem stod 99,6 % still, tick efter tick.

        Skriver `Agent._mal`: None (budgeten styr inte), `()` (står kvar) eller
        `(x, y)`. Ägare: det här passet; läsare: rörelsen i `Agent`.
        Intaget räknas med samma intagstakt där djuret står (0424).
        """
        ag = [a for a in self.agents if a.body.alive]
        if ag:
            self.ft.T[self.ft.rader(ag), _ft_mod.K_MAL_TYP] = _ft_mod.MAL_INGET
        ag = [a for a in ag if getattr(a, "_sittande", "") in ("födosök", "svält")]
        if not ag:
            return
        store = self.store
        G = self.grid
        nc = int(G.n_cells)
        dt = float(ctx.dt)
        steg_m = _ph.LENGTH_UNIT_M
        xs = self.ft.T[self.ft.rader(ag), K_X]; ys = self.ft.T[self.ft.rader(ag), K_Y]
        c0 = G.cell_of_many(xs, ys).astype(np.int64)
        per_r: dict = {}
        for i, a in enumerate(ag):
            if c0[i] < 0:
                continue
            r = max(1, int(round(float(a.AP.ray_len_front))))
            per_r.setdefault(r, []).append(i)
        cells_r = {r: G.cells_within_many(c0[np.asarray(ii, dtype=np.int64)], r,
                                          spegel=True).astype(np.int64)
                   for r, ii in per_r.items()}
        # Bladtätheten bara i cellerna inom synvidden (prestanda, bitlikt).
        # Förut räknades den för hela floran varje tick, 272 000 plantor i
        # `oppen6-256` och 2–3 ms per tick vid timtick. Plantorna i de
        # behövda cellerna tas ur spatialindexet och sorteras på slot, så att
        # `bincount` summerar varje cell i samma ordning som förut.
        if cells_r:
            behov_c = np.unique(np.concatenate([c.ravel() for c in cells_r.values()]))
            behov_c = behov_c[behov_c >= 0]
        else:
            behov_c = np.zeros((0,), dtype=np.int64)
        fl = np.asarray(store.flora_slots_in_cells(behov_c), dtype=np.int64)
        fl = np.sort(fl[store.alive[fl] & (store.kind[fl] == 1)])
        keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))
        _m = store.mass[fl].astype(np.float64)
        _r = store.flora_root_mass[fl].astype(np.float64)
        _bl = np.maximum(0.0, np.maximum(0.0, _m - np.minimum(_m, _r))
                         * (1.0 - store.structure[fl].astype(np.float64))
                         - store.flora_leaf_deficit[fl].astype(np.float64))
        atk = np.maximum(0.0, _bl - (keep - 1.0) * _r)
        ci = store.cell_idx[fl].astype(np.int64)
        ok = ci >= 0
        rho_cell = np.bincount(ci[ok], weights=atk[ok], minlength=nc)[:nc] \
            / (_ph.LENGTH_UNIT_M ** 2)
        cx_all = np.asarray(G.cell_center_x, dtype=np.float64)
        cy_all = np.asarray(G.cell_center_y, dtype=np.float64)
        # De ätbara plantorna per cell, för målets planta (0418).
        _ed = ok & (atk > 0.0)
        _ord = np.argsort(ci[_ed], kind="stable")
        _p_c = ci[_ed][_ord]
        _p_x = store.pos_x[fl[_ed][_ord]].astype(np.float64)
        _p_y = store.pos_y[fl[_ed][_ord]].astype(np.float64)
        for r, ii in per_r.items():
            ii = np.asarray(ii, dtype=np.int64)
            dq, dr, dist, _, _ = self._sector_tables(r, 6)
            gx = float(G.COL_SPACING) * (dq + 0.5 * dr)
            gy = float(G.ROW_SPACING) * dr
            d_m = np.hypot(gx, gy) * steg_m
            cells = cells_r[r]
            # Bara det djuret ser kan bli mål (0375); den egna cellen ses alltid.
            _tau = self._genomslapp(cells, self._ogon([ag[i] for i in ii]), r)
            _syns = _siktlinjens_tal(self.seed, _ogats_kod(xs[ii], ys[ii])[:, None],
                                     np.maximum(cells, 0)) < _tau
            _syns[:, dist == 0] = True
            # Bara det djuret når torrskodd kan bli mål (0427).
            _nar = self._torr_vag(cells, np.array([ag[i]._body_depth() for i in ii]), r)
            M = np.array([max(1e-6, ag[i].body.M_lean_wet()) for i in ii])[:, None]
            behov = np.array([ag[i].onskat_intag_kg(dt) for i in ii])[:, None]
            Ic = _ph.intagstakt_kg_min(M, rho_cell[np.clip(cells, 0, nc - 1)])
            Ic = np.where((cells >= 0) & _syns & _nar, Ic, 0.0)
            tf = d_m[None, :] / _ph.fardfart_m_min(M)
            tb = np.where(Ic > 0.0, behov / np.maximum(Ic, 1e-30), np.inf)
            tb = np.where(behov <= 0.0, 0.0, tb)
            tot = tf + tb
            j = np.argmin(tot, axis=1)
            for k, i in enumerate(ii):
                jj = int(j[k])
                if not np.isfinite(tot[k, jj]):
                    continue
                if dist[jj] == 0:
                    ag[i]._mal = ()
                else:
                    c = int(c0[i])
                    mx = float(cx_all[c] + gx[jj])
                    my = float(cy_all[c] + gy[jj])
                    tc = int(cells[k, jj])
                    a0 = int(np.searchsorted(_p_c, tc, side="left"))
                    a1 = int(np.searchsorted(_p_c, tc, side="right"))
                    if a1 > a0:
                        ox = _p_x[a0:a1] - cx_all[tc]
                        oy = _p_y[a0:a1] - cy_all[tc]
                        q = int(np.argmin((mx + ox - xs[i]) ** 2 + (my + oy - ys[i]) ** 2))
                        mx += float(ox[q])
                        my += float(oy[q])
                    ag[i]._mal = (mx, my)

    def _budget_mal_varme(self, ctx: "StepCtx") -> None:
        """
        Tidsbudgetens mål för värmen (0426, `docs/synens-axlar.md` 10b, "Målet
        väljs av budgeten"). Körs efter födans mål och före följandet.

        För djur där termoregleringen eller nedkylningen vinner väljs målet
        fritt inom synvidden (beslutat 25 september) som den cell där
        värmens vinst under resten av ticken överstiger färdens kostnad mest:

            mål = argmax_c  G(c) − E_färd(c)
            G(c)      = min(P_gen, K · max(0, T_c − T_0)) · (dt − d(c) / v_färd)
            P_gen     = max(0, K · (Tb_set − T_0) − P_basal)
            E_färd(c) = cot(M) · M · d(c)

        `K` och `P_basal` är kroppens värmeledning och basalvärme med samma
        uttryck som `Body.step` (värmeledningen genom späckets isolering,
        Kleiber), räknade på den våta massan; fostret och vapnet, som
        kroppen räknar in i den burna massan, är inte med. Vinsten är alltså
        den värme djuret slipper producera, och den är noll när
        basalvärmen redan täcker förlusten. `cot` och `v_färd` är rörelsens
        (`AgentParams.cot_k`, `phenotype.fardfart_m_min`).

        Är ingen cell bättre än den egna står djuret kvar (`_mal = ()`), och
        betar där det står. Vid modellens temperaturskillnader, tusendelar
        till hundradelar av en grad inom synvidden, är det så nästan alltid:
        en grad på 50 m behövs innan färden lönar sig för ett djur på 1 kg.

        Bara det djuret ser (0375) och når torrskodd (0427, `_torr_vag`) kan
        bli mål. Skriver `Agent._mal`.
        """
        ag = [a for a in self.agents if a.body.alive
              and getattr(a, "_mal", None) is None
              and getattr(a, "_sittande", "") in ("termoreglering", "nedkylning")]
        if not ag:
            return
        G = self.grid
        nc = int(G.n_cells)
        dt = float(ctx.dt)
        dt_min = dt / float(DYGN) * 1440.0
        steg_m = _ph.LENGTH_UNIT_M
        xs = self.ft.T[self.ft.rader(ag), K_X]; ys = self.ft.T[self.ft.rader(ag), K_Y]
        c0 = G.cell_of_many(xs, ys).astype(np.int64)
        per_r: dict = {}
        for i, a in enumerate(ag):
            if c0[i] < 0:
                continue
            per_r.setdefault(max(1, int(round(float(a.AP.ray_len_front)))), []).append(i)
        cx_all = np.asarray(G.cell_center_x, dtype=np.float64)
        cy_all = np.asarray(G.cell_center_y, dtype=np.float64)
        for r, ii in per_r.items():
            ii = np.asarray(ii, dtype=np.int64)
            dq, dr, dist, _, _ = self._sector_tables(r, 6)
            gx = float(G.COL_SPACING) * (dq + 0.5 * dr)
            gy = float(G.ROW_SPACING) * dr
            d_m = np.hypot(gx, gy) * steg_m
            cells = G.cells_within_many(c0[ii], r, spegel=True).astype(np.int64)
            _tau = self._genomslapp(cells, self._ogon([ag[i] for i in ii]), r)
            _syns = _siktlinjens_tal(self.seed, _ogats_kod(xs[ii], ys[ii])[:, None],
                                     np.maximum(cells, 0)) < _tau
            _syns[:, dist == 0] = True
            _syns &= self._torr_vag(cells, np.array([ag[int(i)]._body_depth() for i in ii]), r)
            T = np.asarray(self.world.temperature_of_cells(
                np.clip(cells, 0, nc - 1).ravel()), dtype=np.float64).reshape(cells.shape)
            T0 = np.asarray(self.world.temperature_of_cells(c0[ii]), dtype=np.float64)
            for k, i in enumerate(ii):
                a = ag[int(i)]
                b = a.body
                AP = a.AP
                M = max(1e-9, float(b.M_wet()))
                M_l = max(1e-9, float(b.M_lean_wet()))
                spack = float(b.M_slow) / M
                fh = max(1e-9, float(getattr(AP, "isolering_halv", 0.15)))
                isol = float(getattr(AP, "isolering_max", 0.0)) * spack / (spack + fh)
                K = float(AP.thermo_k_W_per_C) * M ** float(AP.thermo_mass_exp) * (1.0 - isol)
                P_bas = float(a.pheno.metabolism_scale) * M ** 0.75 * float(AP.k_basal)
                P_gen = max(0.0, K * (float(AP.Tb_set) - T0[k]) - P_bas)
                t_fard = d_m / float(_ph.fardfart_m_min(M_l))
                t_rest = np.maximum(0.0, dt_min - t_fard) / dt_min * dt
                vinst = np.minimum(P_gen, K * np.maximum(0.0, T[k] - T0[k])) * t_rest
                cot = float(AP.cot_k) * M_l ** float(AP.cot_mass_exp)
                netto = vinst - cot * M_l * d_m
                netto = np.where((cells[k] >= 0) & _syns[k], netto, -np.inf)
                netto[dist == 0] = 0.0
                j = int(np.argmax(netto))
                if dist[j] == 0 or not netto[j] > 0.0:
                    a._mal = ()
                else:
                    c = int(c0[int(i)])
                    a._mal = (float(cx_all[c] + gx[j]), float(cy_all[c] + gy[j]))

    # Anspråk som lämnar djuret fritt att följa ett uppbrott (0425): vardagens.
    # Flykt, svält, nedkylning och parning går före.
    _FOLJ_ANSPRAK = frozenset(("", "födosök", "termoreglering", "flock", "sällskap"))

    def _folj_uppbrotten(self, ctx: "StepCtx") -> None:
        """
        Flocken följer ett uppbrott (0425, `docs/synens-axlar.md` 11, steg c,
        punkt 4–5).

        **Uppbrottet** kommer ur det egna behovet: ett djur som budgeten
        skickar till en annan cell (`_mal = (x, y)`, `_budget_mal`) bryter upp.
        Den hungrigaste går först (Rands m.fl. 2008, Fischhoff m.fl. 2007).

        **Följandet** är Pillots regel. Ett djur som ser kamrater bryta upp
        följer med takten `μ = α · D^β / S^γ` per sekund, där D är summan av
        affiniteten till de kamrater det ser gå och S är ett (djuret självt)
        plus affiniteten till dem det ser stå kvar. Viktningen med
        affiniteten är vårt tillägg, inte källans. Sannolikheten att ha följt
        inom ticken är `1 − exp(−μ · Δt)`. Takten är i sekunder, så inom en
        timtick följer i praktiken varje kamrat som ser uppbrottet.

        Den som följer blir själv en som gått, så följandet sprider sig genom
        gruppen tills ingen ny följer. Talet djuret drar är fast under ticken
        (`_folj_tal`), och sannolikheten växer med D och sjunker med S, så
        utfallet är fixpunkten av kedjan.

        **Vart.** Den som följer går mot den kamrat det har starkast
        affinitet till bland dem det ser gå och vars målcell det når
        torrskodd (0428, `_torr_vag`), inte efter en medelkurs. Når det
        ingen av målen står det kvar, också när takten säger följ. Målet är
        den ätbara planta i den kamratens målcell som står närmast följaren
        (som budgeten, 0418); saknas en sådan, kamratens mål.

        **Vem kan följa:** ett vaket, sällskapligt djur (`sociability > 0,5`)
        som inte själv bryter upp och vars vinnande anspråk är vardagens
        (`_FOLJ_ANSPRAK`). Kontakten är synen i ögonblicket: kamraten står
        inom djurets synvidd och siktlinjen är öppen (`_genomslapp`,
        `_siktlinjens_tal`, samma prov som synrundan). Kamraterna är de
        djuret har affinitet till (`_flock`); en främling följs inte.

        Skriver `Agent._mal` för följarna. Ägare: det här passet efter
        `_budget_mal`; läsare: rörelsen.
        """
        ag = [a for a in self.agents if a.body.alive and not getattr(a, "utvandrad", False)]
        if not ag:
            return
        gar = {int(a.id): a for a in ag
               if isinstance(getattr(a, "_mal", None), tuple) and len(a._mal) == 2}
        if not gar:
            return
        # Djurens id och rader, sorterade på id, för kamraternas uppslag;
        # och vilka som har någon kamrat alls, ur flockens kanter (0463).
        FB = self.ft.FB
        rr_ag = self.ft.rader(ag)
        id_ag = np.fromiter((int(a.id) for a in ag), dtype=np.int64, count=len(ag))
        _o_id = np.argsort(id_ag, kind="stable")
        id_sort = id_ag[_o_id]
        rad_sort = rr_ag[_o_id]
        har_fl = (FB.OF[rr_ag] > 0).any(axis=1).tolist()
        kand = [a for a, h in zip(ag, har_fl)
                if h
                and int(a.id) not in gar
                and not a._vilar
                and float(getattr(a.pheno, "sociability", 0.0)) > 0.5
                and getattr(a, "_sittande", "") in self._FOLJ_ANSPRAK]
        if not kand:
            return
        G = self.grid
        # Kamraterna varje kandidat ser just nu: (kamrat-id, affinitet).
        ser: list = [[] for _ in kand]
        xs = self.ft.T[self.ft.rader(kand), K_X]
        ys = self.ft.T[self.ft.rader(kand), K_Y]
        c0 = G.cell_of_many(xs, ys).astype(np.int64)
        per_r: dict = {}
        for k, a in enumerate(kand):
            if c0[k] >= 0:
                per_r.setdefault(max(1, int(round(float(a.AP.ray_len_front)))), []).append(k)
        # Cellerna kandidaten når torrskodd (0428, `_torr_vag`).
        # Mängden byggs först när en kandidat ska följa (0453): före det
        # byggdes den för alla kandidater varje tick.
        nas: list = [frozenset() for _ in kand]
        nas_kalla: list = [None] * len(kand)
        for r, kk in per_r.items():
            kk = np.asarray(kk, dtype=np.int64)
            cells = G.cells_within_many(c0[kk], r, spegel=True).astype(np.int64)
            tau = self._genomslapp(cells, self._ogon([kand[k] for k in kk]), r)
            nar = self._torr_vag(cells, np.array([kand[k]._body_depth() for k in kk]), r)
            for q, k in enumerate(kk.tolist()):
                nas_kalla[k] = (cells, nar, q)
            # Paren (kandidat, kamrat) för hela gruppen på en gång (0430,
            # prestanda, bitlik med provet par för par: varje steg räknas
            # element för element, och paren läggs till i samma ordning).
            pq: list = []
            pid: list = []
            pw: list = []
            pb: list = []
            # Ur flockens kanter (0463): varje kandidats kanter i ordbokens
            # ordning, raderna i kandidaternas ordning, och bara kamrater som
            # är med i passet, som `per_id.get` gav dem.
            rk = self.ft.rader([kand[int(k)] for k in kk])
            OFm = FB.OF[rk]
            _o = np.argsort(np.where(OFm > 0, OFm, np.iinfo(np.int64).max),
                            axis=1, kind="stable")
            OFm = np.take_along_axis(OFm, _o, axis=1)
            IDm = np.take_along_axis(FB.ID[rk], _o, axis=1)
            Wm = np.take_along_axis(FB.W[rk], _o, axis=1)
            _q, _j = np.nonzero(OFm > 0)
            _cid = IDm[_q, _j]
            _pos = np.minimum(np.searchsorted(id_sort, _cid), max(0, id_sort.size - 1))
            _finns = id_sort[_pos] == _cid if id_sort.size else np.zeros(_cid.size, bool)
            pq = _q[_finns]
            pid = _cid[_finns].tolist()
            pw = Wm[_q, _j][_finns]
            pb_rad = rad_sort[_pos[_finns]]
            if not pq.size:
                continue
            pqa = pq.astype(np.int64)
            pk = kk[pqa]
            bx = self.ft.T[pb_rad, K_X]
            by = self.ft.T[pb_rad, K_Y]
            r_eg = np.fromiter((float(kand[int(k)].AP.ray_len_front) for k in kk),
                               dtype=np.float64, count=kk.size)[pqa]
            d = np.hypot(bx - xs[pk], by - ys[pk])
            cb = G.cell_of_many(bx, by).astype(np.int64)
            traff = cells[pqa] == cb[:, None]
            col = traff.argmax(axis=1)
            ok = (d <= r_eg) & (cb >= 0) & traff.any(axis=1)
            t_ = _siktlinjens_tal(self.seed, _ogats_kod(xs[pk], ys[pk]), _ogats_kod(bx, by))
            ok &= t_ < tau[pqa, col]
            for i in np.flatnonzero(ok).tolist():
                ser[int(pk[i])].append((pid[i], float(pw[i])))
        u = _folj_tal(self.seed, np.array([int(a.id) for a in kand], dtype=np.int64),
                      int(self._tick))
        dt_s = float(ctx.dt) / float(DYGN) * 86400.0
        mal_cell = {cid: a._mal for cid, a in gar.items()}
        mal_c = {cid: int(G.cell_of(float(m[0]), float(m[1]))) for cid, m in mal_cell.items()}
        foljer: dict = {}
        andrad = True
        while andrad:
            andrad = False
            for k, a in enumerate(kand):
                aid = int(a.id)
                if aid in foljer or not ser[k]:
                    continue
                D = sum(w for cid, w in ser[k] if cid in mal_cell)
                if D <= 0.0:
                    continue
                S = 1.0 + sum(w for cid, w in ser[k] if cid not in mal_cell)
                mu = FOLJ_ALFA_PER_S * D ** FOLJ_BETA / S ** FOLJ_GAMMA
                if u[k] < 1.0 - math.exp(-mu * dt_s):
                    # Bara en kamrat vars mål djuret når torrskodd kan
                    # följas (0428).
                    _nk = nas_kalla[k]
                    if _nk is not None:
                        nas[k] = frozenset(_nk[0][_nk[2]][_nk[1][_nk[2]]].tolist())
                        nas_kalla[k] = None
                    led_ok = [t for t in ser[k] if t[0] in mal_cell and mal_c[t[0]] in nas[k]]
                    if not led_ok:
                        continue
                    led = max(led_ok, key=lambda t: t[1])[0]
                    foljer[aid] = (k, led)
                    mal_cell[aid] = mal_cell[led]
                    mal_c[aid] = mal_c[led]
                    andrad = True
        if not foljer:
            return
        st = self.store
        keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))
        for aid, (k, led) in foljer.items():
            a = kand[k]
            mx, my = mal_cell[aid]
            tc = int(G.cell_of(float(mx), float(my)))
            if tc >= 0:
                fl = np.asarray(st.flora_slots_in_cells(np.array([tc], dtype=np.int64)),
                                dtype=np.int64)
                fl = fl[st.alive[fl] & (st.kind[fl] == 1)]
                if fl.size:
                    _m = st.mass[fl].astype(np.float64)
                    _r = st.flora_root_mass[fl].astype(np.float64)
                    _bl = np.maximum(0.0, np.maximum(0.0, _m - np.minimum(_m, _r))
                                     * (1.0 - st.structure[fl].astype(np.float64))
                                     - st.flora_leaf_deficit[fl].astype(np.float64))
                    ed = fl[np.maximum(0.0, _bl - (keep - 1.0) * _r) > 0.0]
                    if ed.size:
                        px = st.pos_x[ed].astype(np.float64)
                        py = st.pos_y[ed].astype(np.float64)
                        q = int(np.argmin((px - float(a.x)) ** 2 + (py - float(a.y)) ** 2))
                        mx, my = float(px[q]), float(py[q])
            a._mal = (float(mx), float(my))

    def _budget_i_skugga(self, ctx: "StepCtx") -> None:
        """
        Räkna fram varje djurs tidsbudget utan att tillämpa den (0252).

        Instrument, bitidentiskt: läser store:n, världen och djuren, skriver
        bara till loggfilen. Körs efter besluten och före rörelsen, så att
        vinnaren och ståplatsen är tickens. Storheterna ägs av `phenotype`;
        formen står i `docs/synens-axlar.md` §10b.

        Per djur: sömn, vaken tid, behovet (`onskat_intag_kg`), den åtkomliga
        biomassan i egen cell — plantans massa ovanför meristemrefugen,
        `m − rot · (1 + flora_meristem_frac)`, per 100 m² — tuggan,
        intagstakten, betestiden till mättnad och strövfarten. För djur där
        födosök eller svält vinner väljs målet fritt inom synvidden som den cell
        där färd plus bete tar kortast tid.
        """
        if getattr(self, "_budget_fil", None) is None:
            return
        t0 = _time.perf_counter()
        man = int(float(ctx.t))
        if self._budget_man != man:
            self._budget_skriv()
            self._budget_man = man
            self._budget_rad = {k: [] for k in (
                "somn_h", "behov_kg", "rho", "tugga", "intag", "t_bete", "vaken", "strov",
                "mal_d", "mal_tfard", "mal_tbete", "mal_vaken",
                "tarm_kg", "behov_t_kg", "t_bete_t", "per_kg_dygn", "tarm_binder",
                "mal_tbete_t")}
            self._budget_rad.update(n=0, sek=0.0, tick=0, vinnare={})
        R = self._budget_rad

        ag = [a for a in self.agents if a.body.alive]
        if not ag:
            R["sek"] += _time.perf_counter() - t0
            R["tick"] += 1
            return
        dt = float(self.WP.dt)
        store = self.store
        nc = int(self.grid.n_cells)
        n = int(store.n)
        fl = np.flatnonzero(store.alive[:n] & (store.kind[:n] == 1))
        keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))
        _m = store.mass[fl].astype(np.float64)
        _r = store.flora_root_mass[fl].astype(np.float64)
        _bl = np.maximum(0.0, np.maximum(0.0, _m - np.minimum(_m, _r))
                         * (1.0 - store.structure[fl].astype(np.float64))
                         - store.flora_leaf_deficit[fl].astype(np.float64))
        atk = np.maximum(0.0, _bl - (keep - 1.0) * _r)   # bladen ovanför refugen (0261)
        cell_m2 = _ph.LENGTH_UNIT_M ** 2
        rho_cell = np.bincount(store.cell_idx[fl].astype(np.int64), weights=atk,
                               minlength=nc) / cell_m2

        M = np.array([max(1e-6, a.body.M_lean_wet()) for a in ag])
        xs = self.ft.T[self.ft.rader(ag), K_X]; ys = self.ft.T[self.ft.rader(ag), K_Y]
        c0 = self.grid.cell_of_many(xs, ys).astype(np.int64)
        tick_min = dt * 30.436875 * 24.0 * 60.0
        somn = _ph.somn_h_per_dygn(M)
        vaken = tick_min * np.maximum(0.0, 1.0 - somn / 24.0)
        behov = np.array([a.onskat_intag_kg(dt) for a in ag])
        rho = rho_cell[c0]
        I = _ph.intagstakt_kg_min(M, rho)
        t_bete = np.where(I > 0.0, behov / np.maximum(I, 1e-30), np.inf)
        t_bete = np.where(behov <= 0.0, 0.0, t_bete)
        # Aptiten ur tarmen (0259): tarmens genomflöde under ticken, med den
        # senast uppmätta skenbara smältbarheten (`_assim_ratio`, assimilerad
        # massa per intagen), mot energibehovet utan munnens tak `eat_rate`.
        Mw = np.array([max(1e-6, a.body.M_wet()) for a in ag])
        tarm = np.array([a.tarmtak_kg(dt) for a in ag])
        energi = np.array([a.energibehov_kg() for a in ag])
        behov_t = np.minimum(tarm, energi)
        t_bete_t = np.where(I > 0.0, behov_t / np.maximum(I, 1e-30), np.inf)
        t_bete_t = np.where(behov_t <= 0.0, 0.0, t_bete_t)
        R["tarm_kg"].extend(tarm.tolist()); R["behov_t_kg"].extend(behov_t.tolist())
        R["t_bete_t"].extend(t_bete_t.tolist())
        R["per_kg_dygn"].extend((behov_t / Mw / (dt * 30.436875)).tolist())
        R["tarm_binder"].extend((tarm < energi).tolist())

        R["somn_h"].extend(somn.tolist()); R["behov_kg"].extend(behov.tolist())
        R["rho"].extend(rho.tolist()); R["tugga"].extend(_ph.tugga_kg(M, rho).tolist())
        R["intag"].extend(I.tolist()); R["t_bete"].extend(t_bete.tolist())
        R["vaken"].extend(vaken.tolist()); R["strov"].extend(_ph.strovfart_m_min(M, rho).tolist())
        R["n"] += len(ag)
        for a in ag:
            k = getattr(a, "_sittande", "") or "—"
            R["vinnare"][k] = R["vinnare"].get(k, 0) + 1

        # Målet för föda: fritt inom synvidden, kortast färd plus bete.
        steg_m = float(self.grid.COL_SPACING) * _ph.LENGTH_UNIT_M
        idx = [i for i, a in enumerate(ag) if getattr(a, "_sittande", "") in ("födosök", "svält")]
        if idx:
            per_r = {}
            for i in idx:
                r = max(1, int(round(float(ag[i].AP.ray_len_front))))
                per_r.setdefault(r, []).append(i)
            for r, ii in per_r.items():
                ii = np.asarray(ii, dtype=np.int64)
                _, _, dist, _, _ = self._sector_tables(r, 6)
                cells = self.grid.cells_within_many(c0[ii], r, spegel=True).astype(np.int64)
                d_m = dist.astype(np.float64)[None, :] * steg_m
                Mi = M[ii][:, None]
                Ic = _ph.intagstakt_kg_min(Mi, rho_cell[cells])
                tf = d_m / _ph.fardfart_m_min(Mi)
                tb = np.where(Ic > 0.0, behov[ii][:, None] / np.maximum(Ic, 1e-30), np.inf)
                tb = np.where(behov[ii][:, None] <= 0.0, 0.0, tb)
                tot = tf + tb
                j = np.argmin(tot, axis=1)
                rows = np.arange(ii.size)
                # Samma mål med behovet ur tarmen (0259): målet väljs om.
                bt = behov_t[ii][:, None]
                tbt = np.where(Ic > 0.0, bt / np.maximum(Ic, 1e-30), np.inf)
                tbt = np.where(bt <= 0.0, 0.0, tbt)
                jt = np.argmin(tf + tbt, axis=1)
                R["mal_tbete_t"].extend((tf[rows, jt] + tbt[rows, jt]).tolist())
                R["mal_d"].extend(d_m[0, j].tolist())
                R["mal_tfard"].extend(tf[rows, j].tolist())
                R["mal_tbete"].extend(tb[rows, j].tolist())
                R["mal_vaken"].extend(vaken[ii].tolist())
        R["sek"] += _time.perf_counter() - t0
        R["tick"] += 1


    def step(self) -> Tuple[int, int]:
        dt = float(self.WP.dt)
        self.t += dt
        ctx = StepCtx(t=float(self.t), dt=dt, rng=self.rng)

        # Fördröjd insättning. Sker före världspasset, så att djuren möter en
        # värld i samma tillstånd som om de stått där hela tiden.
        if self._fauna_pending > 0 and self._fauna_release_now():
            n = self._fauna_pending
            self._fauna_pending = 0
            made = self.seed_fauna(n)
            print(f"[fauna] {made} djur insatta vid tick {self._tick}"
                  + (f" i en fläck med radie {float(self.PP.fauna_spawn_radius):.1f}"
                     if float(self.PP.fauna_spawn_radius) > 0.0 else " jämnt utspridda"))
        self._tick += 1

        self._uppdatera_diande(ctx)
        dM_growth_flora, flora_established, flora_dispersed_mass = self._step_world_and_flora()

        self._step_metabolism_system(ctx)
        self._nattens_lage(ctx)
        # Tarmens tömning (0392), före allt som läser intagets tak.
        if float(ctx.dt) < float(DYGN) * (1.0 - 1e-9) and self.agents:
            if TARM_I_KARNA:
                _kb = _ft_mod.KB0
                tk.tom_kernel(
                    self.ft.T, self.ft.rader(self.agents),
                    _ft_mod.K_TARM_F, _ft_mod.K_ASSIM,
                    _kb + kk.S_M, _kb + kk.S_M_FAST, _kb + kk.S_M_SLOW,
                    _kb + kk.S_N_POOL,
                    _ph.LEAN_DM_FRAC, _ph.GLYCOGEN_WATER_PER_KG,
                    _ph.ADIPOSE_LIPID_FRAC, _ph.RETENTION_H_COEF,
                    _ph.RETENTION_EXP, float(ctx.dt) / DYGN * 24.0)
            else:
                for a in self.agents:
                    a.tarm_tom(float(ctx.dt))
        sense_batch = self._step_sense_system(ctx)
        decision_batch = self._step_decision_system(ctx, sense_batch)
        self._budget_mal(ctx)
        self._budget_mal_varme(ctx)
        self._folj_uppbrotten(ctx)
        self._budget_i_skugga(ctx)
        body_batch = self._step_move_system(ctx, decision_batch)
        self._step_body_system(ctx, body_batch)
        self._step_interaction_system(ctx)
    
        deaths = self._step_deaths()
        births = self._step_births(ctx)
        self._step_lactation(ctx)
        self._step_invandring(ctx)
    
        self._births_total += births
        self._deaths_total += deaths
    
        self._step_sampling()
    
        self._finalize_store_and_emit(
            dM_growth_flora=dM_growth_flora,
            flora_established=flora_established,
            flora_dispersed_mass=flora_dispersed_mass,
            births=births,
            deaths=deaths,
        )
    
        return births, deaths

    def mean_stats(self) -> tuple[float, float, float, float, float]:
        if not self.agents:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        Es: list[float] = []
        Ds: list[float] = []
        Ms: list[float] = []
        Ecs: list[float] = []
        Rs: list[float] = []

        for a in self.agents:
            body = a.body
            Et = float(body.E_total())
            Ecap = float(body.E_cap())
            M = float(body.M)
            D = float(body.D)

            Es.append(Et)
            Ds.append(D)
            Ms.append(M)
            Ecs.append(Ecap)
            Rs.append(Et / max(Ecap, 1e-12))

        n = float(len(Es))
        return (
            float(sum(Es) / n),
            float(sum(Ds) / n),
            float(sum(Ms) / n),
            float(sum(Ecs) / n),
            float(sum(Rs) / n),
        )


@dataclass
class ParamBank:
    layer_sizes: tuple[int, ...]
    act: str
    capacity: int

    W: list[np.ndarray]
    b: list[np.ndarray]
    free: list[int]

    @classmethod
    def create(cls, layer_sizes: tuple[int, ...], act: str, capacity: int) -> "ParamBank":
        Ls = list(layer_sizes)
        W: list[np.ndarray] = []
        b: list[np.ndarray] = []
        for a, o in zip(Ls[:-1], Ls[1:]):
            W.append(np.zeros((capacity, o, a), dtype=np.float32))
            b.append(np.zeros((capacity, o), dtype=np.float32))
        free = list(range(capacity - 1, -1, -1))
        return cls(layer_sizes=layer_sizes, act=act, capacity=capacity, W=W, b=b, free=free)

    def alloc(self) -> int:
        if not self.free:
            raise RuntimeError("ParamBank full (increase capacity or handle growth).")
        return self.free.pop()

    def release(self, slot: int) -> None:
        self.free.append(int(slot))

    def write_genome(self, slot: int, g: MLPGenome) -> None:
        assert g.weights is not None and g.biases is not None
        for i in range(len(self.W)):
            self.W[i][slot] = g.weights[i]
            self.b[i][slot] = g.biases[i]


@dataclass(frozen=True)
class StepCtx:
    t: float
    dt: float
    rng: np.random.Generator