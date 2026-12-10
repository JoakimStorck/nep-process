from __future__ import annotations

from dataclasses import dataclass, field, fields
   
from typing import Iterable

import numpy as np

from phenotype import buoyancy_from_structure, structure_fraction

# Numba är valfri. Finns den byggs CSR-layouten och florafälten i en kärna
# (`_csr_and_flora_fields`); annars faller koden tillbaka på numpy med stabil
# argsort och reduceat. Resultaten är bitidentiska, så fallbacken ger samma
# bana — bara långsammare.
try:
    from numba import njit as _njit

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - beror på miljön
    _HAVE_NUMBA = False

    def _njit(*a, **k):  # type: ignore[misc]
        def deco(f):
            return f
        return deco

import itertools as _itertools


# ---------------------------------------------------------------------------
# Biologisk identitet
# ---------------------------------------------------------------------------
# Manifestet: `id` är en stabil unik biologisk identitet — ett monotont ökande
# heltal som tilldelas vid birth och aldrig återanvänds. Det gäller ALLA
# organismer, inte en klass av dem. Flora och fauna måste därför dela samma
# id-rymd; två separata räknare ger kollisioner som korrumperar id->slot-
# uppslag, härstamningsloggar och all framtida kod som refererar en individ
# över tid.
_organism_id_counter = _itertools.count(1)


# ---------------------------------------------------------------------------
# Arrayernas indexdomäner
# ---------------------------------------------------------------------------
# Store:n innehåller arrayer i tre olika indexdomäner. Bara den första växer
# med slotkapaciteten.
#
#   slotindexerade   längd = capacity   (id, alive, mass, flora_cell_slots, ...)
#   cellindexerade   längd = n_cells    (flora_cell_mass)
#   glest cellvisa   längd = bebodda     (flora_idx_cells, flora_idx_starts,
#                                         fauna_idx_*, fauna_cell_slots)
#   id-indexerade    egen tillväxt      (id_to_slot_arr)
#
# Nya fält som inte är slotindexerade MÅSTE läggas till här.
_NON_SLOT_ARRAYS = frozenset({
    "id_to_slot_arr",
    "flora_idx_cells",
    "flora_idx_starts",
    "fauna_idx_cells",
    "fauna_idx_starts",
    "fauna_cell_slots",
    "flora_cell_mass",
    "flora_cell_claimed",
    "flora_claim_slot",
    "flora_claim_cell",
    "flora_claim_share",
    "_flora_cells_prev",
    "_ids_prev",
    "_csr_cursor",
})


@_njit(cache=True, nogil=True)
def _pairwise_sum(a, lo, n):
    """
    `numpy`:s `pairwise_sum` för float64 med steg ett, återskapad exakt.

    Under åtta element sekventiellt från noll; upp till 128 med åtta
    ackumulatorer som slås ihop parvis; större block halveras rekursivt på en
    multipel av åtta. Det är den ordning `np.add.reduce` och `reduceat`
    summerar sammanhängande float64 i, och den måste följas bit för bit för
    att indexbygget ska ge samma florafält som numpy-vägen. Verifierad mot
    numpy 2.4.2 på 460 000 segment om 1–1 000 element; en framtida numpy som
    byter ordning fångas av bitprovet, inte av den här koden.
    """
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[lo + i]
        return res
    if n <= 128:
        r0 = a[lo]
        r1 = a[lo + 1]
        r2 = a[lo + 2]
        r3 = a[lo + 3]
        r4 = a[lo + 4]
        r5 = a[lo + 5]
        r6 = a[lo + 6]
        r7 = a[lo + 7]
        i = 8
        end = n - (n % 8)
        while i < end:
            r0 += a[lo + i]
            r1 += a[lo + i + 1]
            r2 += a[lo + i + 2]
            r3 += a[lo + i + 3]
            r4 += a[lo + i + 4]
            r5 += a[lo + i + 5]
            r6 += a[lo + i + 6]
            r7 += a[lo + i + 7]
            i += 8
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[lo + i]
            i += 1
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return _pairwise_sum(a, lo, n2) + _pairwise_sum(a, lo + n2, n - n2)


@_njit(cache=True, nogil=True)
def _csr_and_flora_fields(live, cell_idx, kind, mass, root_mass, structure,
                          leaf_deficit, cursor, cell_slots, flora_cell_mass,
                          with_flora):
    """
    Celltillhörigheten och de härledda florafälten i ett svep per steg (0207).

    Samma resultat som numpy-vägen i `rebuild_spatial_index` — gathers,
    counting sort, gruppgränser, två `reduceat` och scatter — men utan de
    femton mellanliggande arrayerna över alla levande organismer:

    - counting sort direkt över `live` med `cell_idx` som nyckel; slotarna
      besöks i stigande ordning, så grupperingen är stabil och skrivs rakt in
      i `cell_slots`;
    - grupperna läses i stigande cellordning ur räknarna;
    - florans bladmassa (0261; före det skottmassa och massa gånger
      struktur) summeras per cell med `np.add.reduceat`:s ordning — första elementet plus `_pairwise_sum` av
      resten — så att fälten blir bitidentiska.

    Returnerar (idx_cells, idx_starts, flora_cells). `m == 0` ger tomma
    arrayer; anroparen behåller då sina standardvärden.
    """
    nl = live.shape[0]
    nc = cursor.shape[0]
    for c in range(nc):
        cursor[c] = 0
    m = 0
    for k in range(nl):
        c = cell_idx[live[k]]
        if c >= 0:
            cursor[c] += 1
            m += 1
    n_groups = 0
    for c in range(nc):
        if cursor[c] > 0:
            n_groups += 1
    idx_cells = np.empty(n_groups, np.int64)
    idx_starts = np.empty(n_groups + 1, np.int64)
    run = 0
    g = 0
    for c in range(nc):
        cnt = cursor[c]
        cursor[c] = run
        if cnt > 0:
            idx_cells[g] = c
            idx_starts[g] = run
            g += 1
        run += cnt
    idx_starts[n_groups] = m
    for k in range(nl):
        sl = live[k]
        c = cell_idx[sl]
        if c >= 0:
            cell_slots[cursor[c]] = sl
            cursor[c] += 1

    if not with_flora or m == 0:
        return idx_cells, idx_starts, np.empty(0, np.int64)

    # Florans värden i sorterad ordning, som numpy-vägens maskade gathers.
    fm = np.empty(m, np.float64)
    nf = 0
    n_fc = 0
    for gi in range(n_groups):
        had = False
        for t in range(idx_starts[gi], idx_starts[gi + 1]):
            sl = cell_slots[t]
            if kind[sl] == 1:
                d = np.float64(mass[sl]) - np.float64(root_mass[sl])
                # np.maximum(0.0, d): noll vid d <= 0, NaN släpps igenom.
                if not (d > 0.0 or d != d):
                    d = 0.0
                # Bladen, skottets labila del minus bladunderskottet (0261).
                lf = d * (1.0 - np.float64(structure[sl])) - np.float64(leaf_deficit[sl])
                if not (lf > 0.0 or lf != lf):
                    lf = 0.0
                fm[nf] = lf
                nf += 1
                had = True
        if had:
            n_fc += 1
    flora_cells = np.empty(n_fc, np.int64)
    lo = 0
    f = 0
    for gi in range(n_groups):
        cnt = 0
        for t in range(idx_starts[gi], idx_starts[gi + 1]):
            if kind[cell_slots[t]] == 1:
                cnt += 1
        if cnt == 0:
            continue
        msum = fm[lo] + _pairwise_sum(fm, lo + 1, cnt - 1)
        c = idx_cells[gi]
        flora_cell_mass[c] = np.float32(msum)
        flora_cells[f] = c
        f += 1
        lo += cnt
    return idx_cells, idx_starts, flora_cells


def _group_starts(sorted_keys: np.ndarray) -> np.ndarray:
    """Startindex för varje grupp i en redan sorterad nyckelföljd."""
    if sorted_keys.size == 0:
        return np.zeros(0, dtype=np.int64)
    bounds = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    out = np.empty(bounds.size + 1, dtype=np.int64)
    out[0] = 0
    out[1:] = bounds
    return out


def next_organism_id() -> int:
    """Allokera nästa biologiska organism-id. Återanvänds aldrig."""
    return next(_organism_id_counter)


def reset_organism_ids(start: int = 1) -> None:
    """
    Nollställ id-räknaren. Avsedd för tester och reproducerbara körningar
    inom samma process — inte för produktionsbruk under pågående simulering.
    """
    global _organism_id_counter
    _organism_id_counter = _itertools.count(int(start))


@dataclass
class OrganismStore:
    """
    Kärnstore för organismer och härledda spatiala cachefält.
    
    Store-slot är den primära interna identiteten i store:n.
    Biologiskt organism-id lagras separat i `id`.
    
    Nuvarande läge:
    - flora har source of truth direkt i OrganismStore
    - fauna bär fortfarande sitt fulla dynamiska tillstånd i Agent/Body
    - store används redan för spatial indexering, lokal lookup och härledda
      perceptionsrepresentationer
    
    Härledda strukturer som byggs från store per tick:
    - spatialindex: florans och faunans glesa CSR (`flora_idx_*`,
      `fauna_idx_*`, 0399)
    - id->slot-lookup: `id_to_slot_arr`, byggd när den läses
    - flora_cell_mass: summa flora-massa per cell, härledd från levande flora
    
    `flora_cell_mass` är inte source of truth.
    Det är ett avlett perceptionsfält för sensingoptimering.
    Source of truth för flora ligger i store-slotsen (`alive`, `kind`, `cell_idx`,
    `mass`, `energy`, traits och härledda kapaciteter).
    """

    capacity: int
    n_cells: int
    n_traits: int = 32

    free_slots: list[int] = field(init=False, default_factory=list)
    
    id: np.ndarray = field(init=False)
    alive: np.ndarray = field(init=False)

    pos_x: np.ndarray = field(init=False)
    pos_y: np.ndarray = field(init=False)
    cell_idx: np.ndarray = field(init=False)

    # Glest CSR, ett index per rike (0399): `*_idx_cells` är de bebodda
    # cellerna i stigande ordning och `*_idx_starts` deras startpositioner i
    # `*_cell_slots`, med en avslutande totalsumma. Inom en cell står
    # slotarna i stigande ordning. Uppslag sker med `searchsorted` i stället
    # för direkt indexering, vilket tar bort n_cells-termen ur bygget.
    #
    # Florans index byggs om när floran ändras (florapasset, nya plantor,
    # döda), faunans när någon har ändrats alls. Faunans är litet och kostar
    # 0,03 ms, florans 270 000 plantor omkring en millisekund.
    flora_idx_cells: np.ndarray = field(init=False)
    flora_idx_starts: np.ndarray = field(init=False)
    fauna_idx_cells: np.ndarray = field(init=False)
    fauna_idx_starts: np.ndarray = field(init=False)
    fauna_cell_slots: np.ndarray = field(init=False)
    # Cellens anspråkade rotarea, summerad över de plantor som når in i den.
    # Cellarean är 1, så värdet är direkt jämförbart med 1: under betyder
    # bar mark, över betyder att marken är översökt och att varje planta
    # bara får en andel av det den gör anspråk på.
    flora_cell_claimed: np.ndarray = field(init=False)

    # Anspråkstabellen: en rad per (planta, berörd cell). En planta med
    # rotarea över 1 når in i sina sex grannar och har därför flera rader.
    # `flora_claim_share` är plantans faktiska andel av cellen efter
    # konkurrensen — summan över en cell är cellens utnyttjade andel, och
    # resten är bar mark. Tabellen är ragged och byggs om varje tick.
    flora_claim_slot: np.ndarray = field(init=False)
    flora_claim_cell: np.ndarray = field(init=False)
    flora_claim_share: np.ndarray = field(init=False)
    _flora_cells_prev: np.ndarray = field(init=False)
    _ids_prev: np.ndarray = field(init=False)
    # Cellmedlemskapet har ändrats sedan senaste indexbygge. Sätts av
    # alloc/clear och av rörelse som faktiskt byter cell. `_flora_index_dirty`
    # är delmängden där florans medlemskap ändrats: en planta har kommit
    # till eller släppts.
    _index_dirty: bool = field(init=False, default=True)
    _flora_index_dirty: bool = field(init=False, default=True)
    # `id_to_slot_arr` byggs när den läses (0399). Dess enda läsare är
    # invariantsviten.
    _id_uppslag_inaktuellt: bool = field(init=False, default=True)
    _csr_cursor: np.ndarray = field(init=False)
    flora_cell_slots: np.ndarray = field(init=False)

    # Härlett perceptionsfält: summa flora-massa per cell.
    # Source of truth för flora ligger i levande store-slots.
    flora_cell_mass: np.ndarray = field(init=False)

    id_to_slot_arr: np.ndarray = field(init=False)
    id_lookup_cap: int = field(init=False, default=0)

    energy: np.ndarray = field(init=False)
    energy_cap: np.ndarray = field(init=False)
    mass: np.ndarray = field(init=False)
    age: np.ndarray = field(init=False)
    damage: np.ndarray = field(init=False)
    wear: np.ndarray = field(init=False)    

    repro_cd: np.ndarray = field(init=False)
    
    gestating: np.ndarray = field(init=False)
    gest_M: np.ndarray = field(init=False)
    gest_E_J: np.ndarray = field(init=False)
    gest_M_target: np.ndarray = field(init=False)

    genome_idx: np.ndarray = field(init=False)
    traits: np.ndarray = field(init=False)

    # Subsystemkapaciteter (fas 2: ännu skrivna från agentfenotyp)
    growth_capacity: np.ndarray = field(init=False)
    dispersal_capacity: np.ndarray = field(init=False)
    mobility: np.ndarray = field(init=False)
    attack_capacity: np.ndarray = field(init=False)
    repair_capacity: np.ndarray = field(init=False)
    repro_capacity: np.ndarray = field(init=False)

    # Andel segt bärande material i vävnaden. Gemensam för flora och fauna:
    # samma tal beskriver ved och ben. Styr energitäthet, betningsutbyte och
    # nedbrytningstakt — se docs/arkiv/substratets-struktur.md.
    structure: np.ndarray = field(init=False)

    # Mediumkapaciteter
    buoyancy: np.ndarray = field(init=False)

    flora_adult_mass: np.ndarray = field(init=False)
    flora_repro_alloc: np.ndarray = field(init=False)
    flora_root_alloc: np.ndarray = field(init=False)
    flora_maturity: np.ndarray = field(init=False)
    # Rotmassa i kg. Kroppens sammansättning är integralen av tidigare
    # allokeringsbeslut, inte en andel som räknas om retroaktivt. Det gör
    # representationen redo för plasticitet utan att byta form.
    flora_root_mass: np.ndarray = field(init=False)
    # Bladunderskott i kg: hur mycket bladmassa som fattas mot `skott · (1 − s)`.
    # Bladen är `max(0, skott · (1 − s) − D)`, plantans labila massa
    # `m · (1 − s) − D` och den faktiska strukturandelen `s + D / m`. En planta
    # som inte betats har D = 0. Ägare: betningen (ökar) och tillväxtpasset.
    # Se docs/vaxternas-livscykel.md 10.1.
    flora_leaf_deficit: np.ndarray = field(init=False)
    # Näringsreserv och reproduktionspool, i kg näring. float64 av
    # bokföringsskäl: reserven är källa och sänka i näringsbalansen, och
    # float32 skulle kräva samma nedåtavrundningsdans som massan.
    flora_reserve: np.ndarray = field(init=False)
    flora_repro_pool: np.ndarray = field(init=False)
    flora_carbon_pool: np.ndarray = field(init=False)
    # Kolförrådet (0385): icke-strukturella kolhydrater, kg vävnad. Inkomstpasset
    # lägger till nettot, tillväxtpasset allokerar det; negativt är en kolskuld
    # som tillväxtpasset betalar med vävnad. Utanför `mass`.
    flora_kol: np.ndarray = field(init=False)
    # Stående döda (0361): skottets förnafall som står kvar på plantan innan det
    # faller till förnan. Massa, strukturmassa och kväve i kg; utanför `mass`.
    flora_dod: np.ndarray = field(init=False)
    flora_dod_struktur: np.ndarray = field(init=False)
    flora_dod_n: np.ndarray = field(init=False)
    flora_temp_opt: np.ndarray = field(init=False)
    flora_temp_width: np.ndarray = field(init=False)
    flora_apparatus: np.ndarray = field(init=False)
    # Blomningen (P13 B1, 0505, docs/vaxternas-livscykel.md 4.2). Ärftliga
    # tal ur loci 46–48, skrivna vid födseln: `flora_blom_dsd`, tröskeln i
    # graddygn dagtid och fönstret i dygn. Tillstånd, skrivet bara av
    # florapassets blomningssteg:
    # - `flora_fas`: 0 vegetativ, 1 blommar, 2 fröna mognar, 3 knoppen vilar
    #   och väntar på vattnet (B2, 0559);
    # - `flora_klocka_a`, `flora_klocka_b`: världens summor `blom_a`, `blom_b`
    #   i plantans cell när klockan startade (groningen eller förra fröfallet);
    # - `flora_fas_ref`: i fas 1 tiden fönstret öppnade (månader), i fas 2
    #   `blom_a` när mognaden började;
    # - `flora_bundna`: frön som satts i fönstret och väntar på fröfallet.
    #   Deras näring och kol är redan dragna ur poolerna.
    flora_blom_dsd: np.ndarray = field(init=False)
    flora_blom_troskel: np.ndarray = field(init=False)
    flora_blom_fonster: np.ndarray = field(init=False)
    # Vattengrinden (B2, beslut 9a, 0559): ärftliga `flora_blom_vikt` (w) och
    # `flora_blom_torrgrans` (S, MPa) ur loci 49–50. Tillstånd, skrivet bara
    # av florapassets fällning av världens signal
    # (`Population._vattensignalen_till_plantorna`): `flora_torr`, plantan
    # har varit under S sedan den senast var över −0,2 MPa, och
    # `flora_slapp`, antalet släpp sedan blomningens förra vecka.
    flora_blom_vikt: np.ndarray = field(init=False)
    flora_blom_torrgrans: np.ndarray = field(init=False)
    flora_torr: np.ndarray = field(init=False)
    flora_slapp: np.ndarray = field(init=False)
    flora_fas: np.ndarray = field(init=False)
    flora_klocka_a: np.ndarray = field(init=False)
    flora_klocka_b: np.ndarray = field(init=False)
    flora_fas_ref: np.ndarray = field(init=False)
    flora_bundna: np.ndarray = field(init=False)
    # Rotdjupet i meter (0515, docs/vaxternas-livscykel.md 10.12): växer mot
    # målet ur skottets höjd och minskar aldrig. Skrivs bara av florans
    # inkomstpass; groddplantan börjar på noll, sådden på målet.
    flora_rotdjup: np.ndarray = field(init=False)
    flora_seed_mass: np.ndarray = field(init=False)
    # Livslängden i månader, härledd ur strukturandelen när plantan skapas
    # (0209). Strukturandelen är fast under en plantas liv, så `pow` i
    # `flora_lifespan` behöver inte räknas om varje tick. Skrivs bara av
    # `Population._init_flora_slot`; läses av tillväxtkärnan.
    flora_lifespan: np.ndarray = field(init=False)

    # Tillfällig migrationsflagga: 0=djur/nuvarande agent, 1=flora
    kind: np.ndarray = field(init=False)
    
    n: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        cap = int(self.capacity)

        n_cells = int(self.n_cells)
        self.free_slots = list(range(cap - 1, -1, -1))

        self.id = np.full(cap, -1, dtype=np.int32)
        self.alive = np.zeros(cap, dtype=np.bool_)

        self.pos_x = np.zeros(cap, dtype=np.float32)
        self.pos_y = np.zeros(cap, dtype=np.float32)
        self.cell_idx = np.full(cap, -1, dtype=np.int32)

        self.energy = np.zeros(cap, dtype=np.float32)
        self.energy_cap = np.zeros(cap, dtype=np.float32)
        self.mass = np.zeros(cap, dtype=np.float32)
        self.age = np.zeros(cap, dtype=np.float32)
        self.damage = np.zeros(cap, dtype=np.float32)
        self.wear = np.zeros(cap, dtype=np.float32)

        self.repro_cd = np.zeros((self.capacity,), dtype=np.float32)
        
        self.gestating = np.zeros((self.capacity,), dtype=bool)
        self.gest_M = np.zeros((self.capacity,), dtype=np.float32)
        self.gest_E_J = np.zeros((self.capacity,), dtype=np.float32)
        self.gest_M_target = np.zeros((self.capacity,), dtype=np.float32)

        # Fas 0: ännu ingen riktig genomstore.
        self.genome_idx = np.full(cap, -1, dtype=np.int32)
        self.traits = np.zeros((cap, int(self.n_traits)), dtype=np.float32)

        self.growth_capacity = np.zeros(cap, dtype=np.float32)
        self.dispersal_capacity = np.zeros(cap, dtype=np.float32)
        self.mobility = np.zeros(cap, dtype=np.float32)
        self.attack_capacity = np.zeros(cap, dtype=np.float32)
        self.repair_capacity = np.zeros(cap, dtype=np.float32)
        self.repro_capacity = np.zeros(cap, dtype=np.float32)
        self.structure = np.zeros(cap, dtype=np.float32)

        self.buoyancy = np.zeros(cap, dtype=np.float32)

        self.flora_adult_mass = np.zeros(cap, dtype=np.float32)
        self.flora_repro_alloc = np.zeros(cap, dtype=np.float32)
        self.flora_root_alloc = np.zeros(cap, dtype=np.float32)
        self.flora_maturity = np.zeros(cap, dtype=np.float32)
        self.flora_root_mass = np.zeros(cap, dtype=np.float32)
        self.flora_leaf_deficit = np.zeros(cap, dtype=np.float32)
        self.flora_reserve = np.zeros(cap, dtype=np.float64)
        self.flora_repro_pool = np.zeros(cap, dtype=np.float64)
        self.flora_carbon_pool = np.zeros(cap, dtype=np.float64)
        self.flora_kol = np.zeros(cap, dtype=np.float64)
        self.flora_dod = np.zeros(cap, dtype=np.float64)
        self.flora_dod_struktur = np.zeros(cap, dtype=np.float64)
        self.flora_dod_n = np.zeros(cap, dtype=np.float64)
        self.flora_temp_opt = np.zeros(cap, dtype=np.float32)
        self.flora_temp_width = np.zeros(cap, dtype=np.float32)
        self.flora_apparatus = np.zeros(cap, dtype=np.float32)
        self.flora_blom_dsd = np.zeros(cap, dtype=np.float32)
        self.flora_blom_troskel = np.zeros(cap, dtype=np.float32)
        self.flora_blom_fonster = np.zeros(cap, dtype=np.float32)
        self.flora_blom_vikt = np.zeros(cap, dtype=np.float32)
        self.flora_blom_torrgrans = np.zeros(cap, dtype=np.float32)
        self.flora_torr = np.zeros(cap, dtype=np.bool_)
        self.flora_slapp = np.zeros(cap, dtype=np.int32)
        self.flora_fas = np.zeros(cap, dtype=np.int8)
        self.flora_klocka_a = np.zeros(cap, dtype=np.float64)
        self.flora_klocka_b = np.zeros(cap, dtype=np.float64)
        self.flora_fas_ref = np.zeros(cap, dtype=np.float64)
        self.flora_bundna = np.zeros(cap, dtype=np.int64)
        self.flora_rotdjup = np.zeros(cap, dtype=np.float32)
        self.flora_seed_mass = np.zeros(cap, dtype=np.float32)
        self.flora_lifespan = np.zeros(cap, dtype=np.float64)

        self.kind = np.zeros(cap, dtype=np.int8)

        self.flora_idx_cells = np.zeros(0, dtype=np.int64)
        self.flora_idx_starts = np.zeros(1, dtype=np.int64)
        self.fauna_idx_cells = np.zeros(0, dtype=np.int64)
        self.fauna_idx_starts = np.zeros(1, dtype=np.int64)
        self.fauna_cell_slots = np.zeros(0, dtype=np.int64)
        self.flora_cell_claimed = np.zeros(n_cells, dtype=np.float32)
        self.flora_claim_slot = np.zeros(0, dtype=np.int32)
        self.flora_claim_cell = np.zeros(0, dtype=np.int32)
        self.flora_claim_share = np.zeros(0, dtype=np.float32)
        self._flora_cells_prev = np.zeros(0, dtype=np.int64)
        self._index_dirty = True
        self._flora_index_dirty = True
        self._id_uppslag_inaktuellt = True
        self._csr_cursor = np.zeros(n_cells, dtype=np.int64)
        self.flora_cell_slots = np.zeros(cap, dtype=np.int32)
        self.flora_cell_mass = np.zeros(n_cells, dtype=np.float32)

        self.id_lookup_cap = cap + 1
        self.id_to_slot_arr = np.full(self.id_lookup_cap, -1, dtype=np.int32)
        self._ids_prev = np.zeros(0, dtype=np.int64)

        self.n = 0

    def _clear_prev_id_entries(self) -> None:
        """
        Nolla förra byggets poster i `id_to_slot_arr` och glöm listan.

        Motstycket till florafältens `_flora_cells_prev`: uppslagsvidden är
        högsta id någonsin och får inte bestämma byggkostnaden. Posterna som
        nollas är exakt de som skrevs förra gången, så tabellen är -1 överallt
        utom hos de levande — se induktionsresonemanget vid anropsplatsen.

        Valet av metod är uppmätt, inte principiellt. Sekventiell `fill` går
        i minnesbandbredd och växer med tabellvidden: ~0,35 ms per miljon id
        i sandlådan. Riktad nollning är spridda skrivningar i slotordning och
        kostar per post oavsett vidd: ~2,4 ms vid 350 000 poster, flat upp
        till 20 miljoner id. Kurvorna korsas därmed vid ungefär tjugo gånger
        posterna, och det är tröskeln. Båda grenarna lämnar tabellen bitlik,
        så valet är enbart en kostnadsfråga — och den avgörande egenskapen är
        inte millisekunderna i dag utan att kostnaden får ett tak: utan den
        riktade grenen växte varje bygge linjärt med ackumulerade födslar,
        utan gräns, körningen igenom.
        """
        if self.id_lookup_cap <= 20 * max(1, self._ids_prev.size):
            self.id_to_slot_arr.fill(-1)
        elif self._ids_prev.size:
            self.id_to_slot_arr[self._ids_prev] = np.int32(-1)
        self._ids_prev = np.zeros(0, dtype=np.int64)

    def _ensure_id_lookup_capacity(self, max_id_needed: int) -> None:
        if max_id_needed < self.id_lookup_cap:
            return
    
        new_cap = int(self.id_lookup_cap)
        while new_cap <= max_id_needed:
            new_cap = max(2 * new_cap, max_id_needed + 1)
    
        new_arr = np.full(new_cap, -1, dtype=np.int32)
        new_arr[:self.id_lookup_cap] = self.id_to_slot_arr
        self.id_to_slot_arr = new_arr
        self.id_lookup_cap = new_cap

    def _grow_array(self, arr: np.ndarray, new_cap: int) -> np.ndarray:
        """
        Allokera större array med samma dtype och trailing shape, och kopiera över innehåll.
        """
        old_cap = int(arr.shape[0])
        if new_cap <= old_cap:
            return arr
    
        new_shape = (int(new_cap),) + tuple(arr.shape[1:])
        out = np.zeros(new_shape, dtype=arr.dtype)
        out[:old_cap] = arr
        return out

    def grow(self, new_capacity: int) -> None:
        """
        Utöka store:ns slotkapacitet.

        Endast slotindexerade arrayer växer. Arrayer med annan indexdomän —
        per cell eller per organism-id — får aldrig växa med kapaciteten, och
        identifieras med namn i _NON_SLOT_ARRAYS. Att i stället gissa på
        `shape[0] == old_cap` är osäkert: när capacity råkar sammanfalla med
        n_cells blir per-cell-arrayerna felaktigt förstorade och nästa
        rebuild_spatial_index() kraschar.
        """
        old_cap = int(self.capacity)
        new_cap = int(new_capacity)
    
        if new_cap <= old_cap:
            return
    
        for f in fields(self):
            name = f.name
            if name in _NON_SLOT_ARRAYS:
                continue
    
            arr = getattr(self, name, None)
            if not isinstance(arr, np.ndarray):
                continue
    
            if arr.ndim < 1:
                continue
    
            if int(arr.shape[0]) != old_cap:
                continue
    
            setattr(self, name, self._grow_array(arr, new_cap))
    
        self.free_slots.extend(range(new_cap - 1, old_cap - 1, -1))
        self.capacity = new_cap
    
        self._assert_array_domains()

    def _assert_array_domains(self) -> None:
        """
        Kontrollera att varje array ligger i rätt indexdomän. Billig nog att
        köra efter varje grow() och fångar den vanligaste regressionen:
        ett nytt fält som läggs till utan att klassificeras.
        """
        cap = int(self.capacity)
        n_cells = int(self.n_cells)

        for _name in ("flora_cell_mass", "flora_cell_claimed"):
            _got = int(getattr(self, _name).shape[0])
            if _got != n_cells:
                raise AssertionError(
                    f"{_name} har längd {_got}, förväntat n_cells={n_cells}"
                )

        # Det glesa indexet har inte n_cells som längd — dess arrayer är lika
        # långa som antalet bebodda celler. Det som ska hålla är relationen
        # mellan dem.
        # Anspråkstabellens tre kolumner hör till samma rader och måste
        # därför vara lika långa. Längden i sig är fri.
        _cl = (int(self.flora_claim_slot.shape[0]),
               int(self.flora_claim_cell.shape[0]),
               int(self.flora_claim_share.shape[0]))
        if len(set(_cl)) != 1:
            raise AssertionError(
                f"anspråkstabellens kolumner har olika längd: "
                f"slot={_cl[0]}, cell={_cl[1]}, share={_cl[2]}"
            )

        for _rike in ("flora", "fauna"):
            _c = getattr(self, f"{_rike}_idx_cells")
            _s = getattr(self, f"{_rike}_idx_starts")
            if int(_s.shape[0]) != int(_c.shape[0]) + 1:
                raise AssertionError(
                    f"{_rike}_idx_starts har längd {int(_s.shape[0])}, "
                    f"förväntat {_rike}_idx_cells + 1 = {int(_c.shape[0]) + 1}"
                )
    
        for f in fields(self):
            name = f.name
            if name in _NON_SLOT_ARRAYS:
                continue
            arr = getattr(self, name, None)
            if not isinstance(arr, np.ndarray) or arr.ndim < 1:
                continue
            if int(arr.shape[0]) != cap:
                raise AssertionError(f"{name} har längd {int(arr.shape[0])}, förväntat capacity={cap}")
        
    def mark_index_dirty(self) -> None:
        """
        Något har flyttat, fötts eller dött sedan senaste indexbygge.

        Flaggan gäller *cellmedlemskapet*, inte de härledda florafälten. Florans
        massa ändras varje tick i tillväxtpasset, så en flagga som också täckte
        dem hade alltid varit satt och därmed varit meningslös. Det som ändras
        sällan är vem som ligger i vilken cell.
        """
        self._index_dirty = True

    def mark_flora_index_dirty(self) -> None:
        """
        En planta har kommit till: florans index måste byggas om (0399).
        Plantor flyttar inte, så det är det enda utöver `clear_slot` som
        ändrar florans medlemskap.
        """
        self._index_dirty = True
        self._flora_index_dirty = True

    def alloc_slot(self) -> int:
        if not self.free_slots:
            raise RuntimeError("OrganismStore has no free slots; caller must grow store before alloc_slot().")
        slot = self.free_slots.pop()
        if slot >= self.n:
            self.n = slot + 1
        self._index_dirty = True
        return slot
    
    def write_agent(self, slot: int, a, grid) -> None:
        """
        Init/write-once-ish store population for fauna wrappers.
    
        Denna metod används nu främst vid initialisering och spawn för att skriva
        statisk eller långlivad metadata. Löpande fauna-state skrivs i subsystempassen
        och inte via central tick-writeback.
        """
        body = a.body

        self.id[slot] = int(a.id)
        self.alive[slot] = bool(body.alive)
        
        self.energy[slot] = float(body.E_total())
        self.energy_cap[slot] = float(body.E_cap())
        self.mass[slot] = float(body.M)
        self.damage[slot] = float(body.D)
        self.wear[slot] = float(body.W)

        self.genome_idx[slot] = slot
    
        ph = a.pheno
        self.growth_capacity[slot] = 0.0
        self.dispersal_capacity[slot] = 0.0
    
        # Rörelsekapaciteten är kroppens marschfart (0220). Fältet speglade
        # tidigare `AP.v_max`, ett arkitektoniskt tak som togs bort med
        # kraftbalansen; det har fortfarande ingen läsare och hör till Steg 6b,
        # där kapacitetsfälten får sina kostnader och konsumenter.
        self.mobility[slot] = float(a.body.marschfart())
        self.attack_capacity[slot] = float(getattr(ph, "predation", 0.0))
        self.repair_capacity[slot] = float(getattr(ph, "repair_capacity", 0.0))
        self.repro_capacity[slot] = float(getattr(ph, "repro_rate", 0.0))

        # Strukturandel: samma axel som för flora. Kadaver ärver den, och den
        # styr både energitäthet och nedbrytningstakt.
        traits = getattr(getattr(a, "genome", None), "traits", None)
        self.structure[slot] = np.float32(structure_fraction(traits))
        if traits is not None:
            n = min(int(self.traits.shape[1]), int(np.size(traits)))
            self.traits[slot, :n] = np.asarray(traits, dtype=np.float32).ravel()[:n]
    
        # Flytförmågan är härledd ur strukturandelen och är därmed den första
        # mediumkapaciteten med både skrivare och läsare. Se
        # phenotype.buoyancy_from_structure och Agent._water_factor.
        self.buoyancy[slot] = np.float32(
            buoyancy_from_structure(float(self.structure[slot]))
        )
        self.kind[slot] = 0

    def release_slot(self, slot: int) -> None:
        self.clear_slot(slot)
        self.free_slots.append(int(slot))
        
    def clear_slot(self, slot: int) -> None:
        self._index_dirty = True
        # En planta som släpps ändrar florans medlemskap, levande eller ej
        # (`_release_flora_slot` sätter `alive` innan den släpper).
        if int(self.kind[slot]) == 1:
            self._flora_index_dirty = True
        self.id[slot] = -1
        self.alive[slot] = False
        self.pos_x[slot] = 0.0
        self.pos_y[slot] = 0.0
        self.cell_idx[slot] = -1
        self.genome_idx[slot] = -1
        self.traits[slot, :] = 0.0
        
        self.energy[slot] = 0.0
        self.energy_cap[slot] = 0.0
        self.mass[slot] = 0.0
        self.age[slot] = 0.0
        self.damage[slot] = 0.0
        self.wear[slot] = 0.0

        self.repro_cd[slot] = np.float32(0.0)
        
        self.gestating[slot] = False
        self.gest_M[slot] = np.float32(0.0)
        self.gest_E_J[slot] = np.float32(0.0)
        self.gest_M_target[slot] = np.float32(0.0)

        self.growth_capacity[slot] = 0.0
        self.dispersal_capacity[slot] = 0.0
        self.mobility[slot] = 0.0
        self.attack_capacity[slot] = 0.0
        self.repair_capacity[slot] = 0.0
        self.repro_capacity[slot] = 0.0
        self.buoyancy[slot] = 0.0
    
        self.flora_adult_mass[slot] = 0.0
        self.flora_repro_alloc[slot] = 0.0
        self.flora_root_alloc[slot] = 0.0
        self.flora_maturity[slot] = 0.0
        self.flora_root_mass[slot] = 0.0
        self.flora_leaf_deficit[slot] = 0.0
        self.flora_reserve[slot] = 0.0
        self.flora_repro_pool[slot] = 0.0
        self.flora_carbon_pool[slot] = 0.0
        self.flora_kol[slot] = 0.0
        self.flora_dod[slot] = 0.0
        self.flora_dod_struktur[slot] = 0.0
        self.flora_dod_n[slot] = 0.0
        self.flora_temp_opt[slot] = 0.0
        self.flora_temp_width[slot] = 0.0
        self.flora_apparatus[slot] = 0.0
        self.flora_blom_dsd[slot] = 0.0
        self.flora_blom_troskel[slot] = 0.0
        self.flora_blom_fonster[slot] = 0.0
        self.flora_blom_vikt[slot] = 0.0
        self.flora_blom_torrgrans[slot] = 0.0
        self.flora_torr[slot] = False
        self.flora_slapp[slot] = 0
        self.flora_fas[slot] = 0
        self.flora_klocka_a[slot] = 0.0
        self.flora_klocka_b[slot] = 0.0
        self.flora_fas_ref[slot] = 0.0
        self.flora_bundna[slot] = 0
        self.flora_rotdjup[slot] = 0.0
        self.flora_seed_mass[slot] = 0.0
        self.flora_lifespan[slot] = 0.0
    
        self.kind[slot] = 0
        
    def set_flora_claims(self, claimed, slots, cells, share) -> None:
        """
        Skriv upptagspassets ytfördelning som härlett tillstånd.

        Passet räknar redan ut både cellens totala anspråk och varje plantas
        andel av den — det är så konkurrensen om marken avgörs. Att behålla
        resultatet i stället för att kasta det gör fördelningen läsbar för
        viewern och för diagnostik utan att någon annan kod behöver räkna om
        formeln. En andra implementation av samma semantik är precis den
        divergens som `_flora_*` i population.py redan orsakat mot
        phenotype.py.

        Ägarskapet är entydigt: `_growth_system_flora` är enda skrivare, och
        fälten är giltiga från upptagspassets slut till nästa tick.
        """
        self.flora_cell_claimed[:] = np.asarray(claimed, dtype=np.float32)
        self.flora_claim_slot = np.asarray(slots, dtype=np.int32)
        self.flora_claim_cell = np.asarray(cells, dtype=np.int32)
        self.flora_claim_share = np.asarray(share, dtype=np.float32)

    def clear_flora_claims(self) -> None:
        """Nolla ytfördelningen. Anropas när upptagspasset inte gör anspråk."""
        self.flora_cell_claimed.fill(np.float32(0.0))
        self.flora_claim_slot = np.zeros(0, dtype=np.int32)
        self.flora_claim_cell = np.zeros(0, dtype=np.int32)
        self.flora_claim_share = np.zeros(0, dtype=np.float32)

    def rebuild_spatial_index(self, with_flora_fields: bool = True) -> None:
        """
        Bygg spatialindexen för de levande organismerna: ett för floran och
        ett för faunan (0399).

        Bygget gör tre saker med olika kadensbehov, och det var det som gjorde
        det till trettiotvå procent av takten vid 256x256: det kördes två
        gånger per tick och gjorde allt tre båda gångerna.

        CSR-layouten ändras när någon föds, dör eller byter cell. Det härledda
        florafältet `flora_cell_mass` (bladen sedan 0261) ändras i
        florapasset, och betningen håller det uppdaterat inkrementellt medan
        den äter. `id -> slot` byggs när den läses (`slot_for_id`).

        Andra anropet per tick, efter faunapassen, behöver därför bara
        medlemskapet: `with_flora_fields=False`. Och har ingen flyttat sedan
        förra bygget är det anropet en ren no-op — vilket är hela ticken i en
        värld utan fauna.

        **Två index** (0399). Med timtick byter något djur cell varannan tick,
        och ett gemensamt index sorterade då om 270 000 plantor för ett
        hundratal djurs skull: 1,3 ms per bygge. Florans index byggs nu bara
        när florans medlemskap har ändrats (`_flora_index_dirty`) eller när
        florafälten ska räknas om. Faunans byggs vid varje bygge som det
        gemensamma indexet gjorde, så båda är vid varje tidpunkt exakt
        florans respektive faunans del av det gemensamma: slotarna inom en
        cell står i stigande ordning i båda, och sammanfogade per cell ger de
        det gemensamma indexets följd (det som betets uttag läser,
        `fauna_karnor.bete_uttag_kernel`).

        Glest CSR-liknande layout:
          - *_idx_cells[k]   = bebodda cell-ID, stigande
          - *_idx_starts[k]  = startindex i *_cell_slots, med totalsumma sist
          - *_cell_slots[..] = platt lista av slotindex, grupperade per cell

        Ingenting här skalar med n_cells. Den täta formen räknade och
        kumulerade över hela cellrymden, vilket vid en miljon celler och
        femtontusen organismer betydde att indexet nästan uteslutande
        arbetade med tomrum. `flora_cell_mass` är fortfarande tät, eftersom
        perceptionen läser den med fancy indexing över många celler samtidigt
        — men bara de celler som faktiskt var satta nollställs.

        Den stabila sorteringen bevarar slotordningen inom varje cell.
        """
        if not with_flora_fields and not self._index_dirty:
            return
        bygg_flora = bool(with_flora_fields or self._flora_index_dirty)
        self._index_dirty = False
        self._id_uppslag_inaktuellt = True

        n = int(self.n)
        if bygg_flora:
            self._flora_index_dirty = False
            self._bygg_florans_index(n, bool(with_flora_fields))
        self._bygg_faunans_index(n)

    def _bygg_faunans_index(self, n: int) -> None:
        """Faunans CSR: stabil argsort av de levande djurens celler."""
        if n > 0:
            fa = np.flatnonzero(self.alive[:n] & (self.kind[:n] == 0))
            cells = self.cell_idx[fa].astype(np.int64, copy=False)
            placed = cells >= 0
            fa = fa[placed]
            cells = cells[placed]
        else:
            fa = np.zeros(0, dtype=np.int64)
            cells = fa
        if fa.size == 0:
            self.fauna_idx_cells = np.zeros(0, dtype=np.int64)
            self.fauna_idx_starts = np.zeros(1, dtype=np.int64)
            self.fauna_cell_slots = np.zeros(0, dtype=np.int64)
            return
        order = np.argsort(cells, kind="stable")
        sorted_cells = cells[order]
        self.fauna_cell_slots = fa[order].astype(np.int64, copy=False)
        starts = _group_starts(sorted_cells)
        self.fauna_idx_cells = sorted_cells[starts]
        self.fauna_idx_starts = np.append(starts, np.int64(fa.size))

    def _bygg_florans_index(self, n: int, with_flora_fields: bool) -> None:
        """Florans CSR och, med `with_flora_fields`, florafälten."""
        empty_i64 = np.zeros(0, dtype=np.int64)

        # Nollställ bara det som var satt förra bygget.
        if with_flora_fields and self._flora_cells_prev.size:
            self.flora_cell_mass[self._flora_cells_prev] = np.float32(0.0)
            self._flora_cells_prev = empty_i64

        self.flora_idx_cells = empty_i64
        self.flora_idx_starts = np.zeros(1, dtype=np.int64)

        if n <= 0:
            return
        live = np.flatnonzero(self.alive[:n] & (self.kind[:n] == 1))
        if live.size == 0:
            return

        if _HAVE_NUMBA:
            idx_cells, idx_starts, fu = _csr_and_flora_fields(
                live, self.cell_idx, self.kind, self.mass, self.flora_root_mass,
                self.structure, self.flora_leaf_deficit, self._csr_cursor,
                self.flora_cell_slots, self.flora_cell_mass,
                bool(with_flora_fields),
            )
            if idx_starts.size > 1:
                self.flora_idx_cells = idx_cells
                self.flora_idx_starts = idx_starts
                if with_flora_fields and fu.size:
                    self._flora_cells_prev = fu
            return

        # Numpy-vägen: samma resultat utan numba.
        cells = self.cell_idx[live].astype(np.int64, copy=False)
        placed = cells >= 0
        if not np.any(placed):
            return

        live_c = live[placed]
        cells_c = cells[placed]

        # Stabil argsort ger samma permutation som counting sort i kärnan.
        order = np.argsort(cells_c, kind="stable")
        sorted_cells = cells_c[order]
        sorted_slots = live_c[order]
        m = int(sorted_slots.size)
        self.flora_cell_slots[:m] = sorted_slots.astype(self.flora_cell_slots.dtype, copy=False)

        # Gruppgränserna läses ur den redan sorterade följden. `np.unique`
        # hade sorterat om, alltså gjort samma arbete en gång till.
        starts = _group_starts(sorted_cells)
        self.flora_idx_cells = sorted_cells[starts]
        self.flora_idx_starts = np.append(starts, np.int64(m))

        # --- härlett florafält ---
        if not with_flora_fields:
            return
        fcells = sorted_cells
        # Skottmassa, inte total. Rötterna är under jord: de kan varken
        # ses eller ätas. Att fältet summerade hela växten betydde att
        # sensorn rapporterade något fysiskt osynligt — och sedan 0071, då
        # betningen stannar vid roten, att djuret såg två till tre gånger
        # mer mat än det kunde få i sig. Det är inte en fråga om att
        # sensorn ska bedöma ätbarhet; samma horisont definierar både vad
        # som syns och vad som går att äta.
        _fm_all = self.mass[sorted_slots].astype(np.float64, copy=False)
        _fr_all = self.flora_root_mass[sorted_slots].astype(np.float64, copy=False)
        fmass = np.maximum(0.0, _fm_all - _fr_all)
        fstruct = self.structure[sorted_slots].astype(np.float64, copy=False)
        _fd_all = self.flora_leaf_deficit[sorted_slots].astype(np.float64, copy=False)
        # Bladen, inte hela skottet (0261): stammen äts inte och syns inte
        # som föda.
        fleaf = np.maximum(0.0, fmass * (1.0 - fstruct) - _fd_all)
        fstarts = _group_starts(fcells)
        fu = fcells[fstarts]
        msum = np.add.reduceat(fleaf, fstarts)
        self.flora_cell_mass[fu] = msum.astype(np.float32, copy=False)
        self._flora_cells_prev = fu

    def _bygg_id_uppslag(self) -> None:
        """
        `id -> slot` för de levande (0399: byggs när den läses, inte vid
        varje indexbygge; den enda läsaren är invariantsviten).
        """
        self._id_uppslag_inaktuellt = False
        n = int(self.n)
        # Nollställ bara det som sattes förra bygget. `fill(-1)` gick över
        # hela uppslagsvidden, och den dimensioneras efter högsta id någonsin:
        # id återanvänds aldrig, så kostnaden växte med ackumulerade födslar i
        # stället för med de levande — 0,30 ms per bygge vid 1,5 miljoner
        # utdelade id, 2,05 vid tio, utan tak. Induktionen som gör det riktigt:
        # varje bygge nollar exakt förra byggets poster innan det skriver sina
        # egna, så allt utanför den aktuella mängden är -1 — antingen orört
        # sedan allokeringen (kapacitetsväxten fyller sin svans med -1), eller
        # nollat av bygget efter det som satte det. Ingen annan kod skriver
        # tabellen.
        self._clear_prev_id_entries()
        if n <= 0:
            return
        live = np.flatnonzero(self.alive[:n])
        if live.size == 0:
            return
        ids = self.id[live].astype(np.int64, copy=False)
        max_live_id = int(ids.max())
        if max_live_id >= 0:
            self._ensure_id_lookup_capacity(max_live_id)
        ok_id = ids >= 0
        if np.any(ok_id):
            set_ids = ids[ok_id]
            self.id_to_slot_arr[set_ids] = live[ok_id].astype(
                self.id_to_slot_arr.dtype, copy=False
            )
            self._ids_prev = set_ids

    @staticmethod
    def _slots_in_cells(idx, starts, cell_slots, cells: np.ndarray) -> np.ndarray:
        """
        Slotarna i flera celler ur ett CSR-index, sammanslagna i cellernas
        ordning.

        Ett `searchsorted` för hela mängden och en enda konkatenering. Skälet
        är mätt: betningen arbetade cell för cell, och med ett tjugotal
        plantor per cell blev numpy-anropens fasta kostnad — omkring
        trettiofem mikrosekunder per cell — större än arbetet. Sju celler i
        ett svep gör den kostnaden till en sjundedel.
        """
        c = np.asarray(cells, dtype=np.int64).ravel()
        if c.size == 0 or idx.size == 0:
            return cell_slots[0:0]
        i = np.searchsorted(idx, c)
        ok = (i < idx.size)
        i_ok = np.where(ok, i, 0)
        ok &= (idx[i_ok] == c)
        if not ok.any():
            return cell_slots[0:0]
        i = i[ok]
        a = starts[i]
        b = starts[i + 1]
        n = b - a
        keep = n > 0
        if not keep.any():
            return cell_slots[0:0]
        a = a[keep]
        n = n[keep]
        # Bygg indexvektorn utan Python-loop: repetera varje start och lägg på
        # en löpande position inom sitt block.
        tot = int(n.sum())
        rep = np.repeat(a.astype(np.int64), n)
        offs = np.arange(tot, dtype=np.int64) - np.repeat(
            np.concatenate(([0], np.cumsum(n)[:-1])).astype(np.int64), n)
        return cell_slots[rep + offs]

    def flora_slots_in_cells(self, cells: np.ndarray) -> np.ndarray:
        """Plantorna i flera celler, i cellernas ordning (florans index)."""
        return self._slots_in_cells(self.flora_idx_cells, self.flora_idx_starts,
                                    self.flora_cell_slots, cells)

    def fauna_slots_in_cell(self, cell: int) -> np.ndarray:
        """
        Djuren i en cell (faunans index). Tom array om cellen saknar djur.

        Uppslaget går via `searchsorted` i listan över bebodda celler i
        stället för direkt indexering i en array av världens längd.
        """
        cells = self.fauna_idx_cells
        if cells.size == 0:
            return self.fauna_cell_slots[0:0]
        i = int(np.searchsorted(cells, int(cell)))
        if i >= cells.size or int(cells[i]) != int(cell):
            return self.fauna_cell_slots[0:0]
        return self.fauna_cell_slots[int(self.fauna_idx_starts[i]):int(self.fauna_idx_starts[i + 1])]

    def slot_for_id(self, id_: int) -> int:
        if self._id_uppslag_inaktuellt:
            self._bygg_id_uppslag()
        oid = int(id_)
        if oid < 0 or oid >= self.id_lookup_cap:
            return -1
        return int(self.id_to_slot_arr[oid])
    
    def slots_for_ids(self, ids: np.ndarray) -> np.ndarray:
        """
        Vektoriserad lookup: biologiska id -> slotindex.
        Ogiltiga eller okända id ger -1.
        """
        if self._id_uppslag_inaktuellt:
            self._bygg_id_uppslag()
        ids = np.asarray(ids, dtype=np.int32)
        out = np.full(ids.shape, -1, dtype=np.int32)
    
        if ids.size == 0:
            return out
    
        mask = (ids >= 0) & (ids < self.id_lookup_cap)
        if np.any(mask):
            out[mask] = self.id_to_slot_arr[ids[mask]]
    
        return out