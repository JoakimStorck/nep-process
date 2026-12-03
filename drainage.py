"""
Dräneringsnätet: terrängens statiska konsekvens.

Allt här beror bara på `elevation` och `Grid`s grannrelation, och terrängen
ändras inte under normala tick. Nätet byggs därför en gång vid världens
tillkomst och rörs aldrig därefter — vilket är det grepp som gör hydro billig.
Se `docs/geologin-och-vattnet.md`.

Fyra ting beräknas, i ordning:

**Fylld höjd.** Prioritetsflod från havet och inåt. Resultatet är den lägsta
höjd varje cell kan ha och ändå ha en icke-stigande väg till havet. Där den
fyllda höjden överstiger den verkliga ligger en sänka, alltså en sjö.

**Flödesriktning.** Brantaste fallet bland de sex grannarna, räknat i *fylld*
höjd. Att räkna i verklig höjd vore fel: inne i en sänka är den verkliga höjden
inte monoton mot utloppet, och nätet skulle få cykler.

**Topologisk ordning.** Kahns algoritm på trädet, källa mot mynning. Att svepa
`discharge` i den ordningen ackumulerar hela avrinningen i ett enda pass utan
att någon cell rörs mer än en gång.

**Sjöarnas hypsometri.** Cellerna i varje sänka sorterade efter höjd, med
kumulativ volym. Det gör sjönivån till en funktion av magasinet som slås upp med
`searchsorted` — och därmed sjöar som är exakt bevarande och exakt stabila, utan
per-cell-tillstånd som kan darra.

**Den öppna regionen** (P10, `docs/geologin-och-vattnet.md` 2.1). När
`Grid` är öppen bär randcellerna höjd ur terrängfältet, och prioritetsfloden
startar i havet *och* i randcellerna. En cell vars väg går in i ringen är en
**mynning**: `flow_to` är -1, `mynning` är sann, och det som når den lämnar
regionen och bokförs. Havet är det som ligger under havsnivån och hänger ihop
med en randcell under havsnivån. Fälten har regionens längd; ringen finns
bara under bygget.

**Omlandet** (P10 3b). Utan det är randcellen mynning på sin egen höjd, och
randen dränerar bassänger som i landskapet är slutna. `omland` kör
prioritetsfloden över ett större fönster i samma fält, `TerrainParams.omland`
celler bredare åt alla håll. Randcellerna får därur sin **bräddhöjd**: den
lägsta höjd vattnet måste nå för att komma vidare ut. Regionens hav blir det
som ligger under noll och hänger ihop med omlandets yttre rand. Den fyllda
höjden i regionen är då bitvis den omlandets flod ger, eftersom varje väg ut
ur regionen passerar en randcell och dess bräddhöjd redan räknar resten av
vägen. Vatten som lämnar regionen och kommer tillbaka längre bort räknas inte
tillbaka; tillflödet över randen är en egen fråga (P10).

**Vad som inte finns här.** Ingen erosion. Terrängen är statisk, och att låta
vattnet forma höjden skulle göra `flow_order` dynamisk och riva hela
kostnadsargumentet.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit as _njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - beror på miljön
    HAVE_NUMBA = False

    def _njit(*a, **k):  # type: ignore[misc]
        def deco(f):
            return f

        return deco


# En sänka räknas som sjö först när den är djupare än så. Utan tröskel blir
# varje avrundningsartefakt i den fyllda höjden en sjö med noll volym.
LAKE_EPS = 1e-6


@dataclass
class Drainage:
    """
    Terrängens statiska hydrologiska struktur.

    filled       f32[n]   fylld höjd; över `elevation` inne i en sänka
    flow_to      i32[n]   granne nedströms; -1 i havet, i en mynning och i en
                          sänka utan utlopp
    slope        f32[n]   **gradient** mot flow_to: höjdfall genom grannavstånd,
                          alltså dimensionslös. 0,05 betyder fem procents lutning
    flow_order   i32[n]   topologisk ordning, källa -> mynning
    sea          bool[n]  under havsnivån
    lake_id      i32[n]   -1 utanför sjö
    outlet_lake  i32[n]   sjöns index om cellen är dess utlopp, annars -1
    lake_cells   i32[]    sjöarnas celler, sorterade efter höjd, sjö för sjö
    lake_start   i32[]    startindex per sjö i lake_cells, med slutvakt
    lake_vol     f64[]    kumulativ volym vid varje celltröskel
    lake_cap     f64[]    volym vid brädden; däröver spiller sjön
    lake_outlet  i32[]    utloppscell per sjö; dit spillet går
    upslope      f32[n]   uppströms cellantal vid enhetsavrinning
    mynning      bool[n]  vattnet lämnar regionen över randen härifrån (bara
                          på den öppna regionen; tom på torusen)
    """

    filled: np.ndarray
    flow_to: np.ndarray
    slope: np.ndarray
    flow_order: np.ndarray
    sea: np.ndarray
    lake_id: np.ndarray
    outlet_lake: np.ndarray
    lake_cells: np.ndarray
    lake_start: np.ndarray
    lake_vol: np.ndarray
    lake_cap: np.ndarray
    lake_outlet: np.ndarray
    upslope: np.ndarray
    mynning: np.ndarray | None = None

    @property
    def n_lakes(self) -> int:
        return int(self.lake_start.shape[0]) - 1


@dataclass
class Omland:
    """
    Vad omlandet ger regionens nät (P10 3b).

    niva_rand  f64[n_ring]  randcellens bräddhöjd: dess fyllda höjd i omlandets
                            flod, i fältets enhet
    sea        bool[n]      regionens hav: under havsnivån och sammanhängande
                            med omlandets yttre rand
    bredd      int          omlandets bredd i celler
    hojd       f32[Hb·Wb]   hela fönstrets höjd, rad för rad, (W + 2m) × (H + 2m)
    fylld      f32[Hb·Wb]   dess fyllda höjd: sjöarnas och havets yta
    hav        bool[Hb·Wb]  dess hav

    De tre sista läses av bilden (P10 steg 7, `viewframe`): terrängen och
    vattnet bortom randen.
    """

    niva_rand: np.ndarray
    sea: np.ndarray
    bredd: int
    hojd: np.ndarray | None = None
    fylld: np.ndarray | None = None
    hav: np.ndarray | None = None


def _ocean_mask(below: np.ndarray, neighbor_idx: np.ndarray) -> np.ndarray:
    """
    Havet är den största sammanhängande mängden under havsnivån, inte varje
    cell under den.

    Utan sammanhangstestet blir varje inlandssänka som råkar nå under noll ett
    fantomhav: dränerad på näring som lämnar modellen, utan markvatten och
    därmed obeboelig. Kaspiska havet och Döda havet ligger båda under
    havsnivån och är sjöar; det är sammanhanget med oceanen som avgör, inte
    höjden.

    Felet fanns latent så länge havet bara skapades av polarsänkan, som är
    sammanhängande av konstruktion. Det blev synligt först när terrängen fick
    placerade former: en bassäng på djup 2,0 gav *mindre* sjöyta än en på 1,2,
    eftersom botten föll under noll och omklassades till hav.

    Det som ligger under noll men inte i oceanen lämnas åt prioritetsfloden,
    som fyller det till sin tröskel — alltså till en sjö.
    """
    n = int(below.shape[0])
    k = int(neighbor_idx.shape[1])
    lab = np.full(n, -1, dtype=np.int32)
    best = -1
    best_size = 0
    nlab = 0
    for s0 in np.flatnonzero(below):
        s0 = int(s0)
        if lab[s0] >= 0:
            continue
        stack = [s0]
        lab[s0] = nlab
        size = 0
        while stack:
            c = stack.pop()
            size += 1
            row = neighbor_idx[c]
            for j in range(k):
                nb = int(row[j])
                if nb >= n:
                    continue
                if below[nb] and lab[nb] < 0:
                    lab[nb] = nlab
                    stack.append(nb)
        if size > best_size:
            best_size = size
            best = nlab
        nlab += 1
    if best < 0:
        return np.zeros(n, dtype=bool)
    return lab == best


def _priority_flood(elev: np.ndarray, neighbor_idx: np.ndarray,
                    sea: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Fyller sänkor så att varje cell har en icke-stigande väg till havet, och
    lämnar samtidigt trädet den byggde.

    Trädet behövs. Efter fyllningen är sjöns yta platt, och brantaste fallet
    hittar då **ingen** riktning alls inne i en sänka: alla grannar ligger på
    samma fyllda nivå, och tröskelcellen utanför likaså. Utan trädet blev varje
    sjö en ändstation — uppmätt strandade 88 procent av all avrinning där, och
    vattenbalansen fattades 27 procent.

    Floden går från havet och uppåt, så den cell en granne först nås ifrån
    ligger alltid nedströms. Trädet är rotat i havet och därmed acykliskt av
    konstruktion.

    Heapen bär cellindex som andra nyckel, så att lika höjder bryts
    deterministiskt. Utan det beror utfallet på heapens interna ordning och
    samma frö skulle kunna ge två olika världar.
    """
    n = int(elev.shape[0])
    k = int(neighbor_idx.shape[1])
    filled = np.full(n, np.inf, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int32)
    seen = np.zeros(n, dtype=bool)

    heap: list[tuple[float, int]] = []
    for c in np.flatnonzero(sea):
        ci = int(c)
        filled[ci] = float(elev[ci])
        seen[ci] = True
        heap.append((float(elev[ci]), ci))
    if not heap:
        # Ingen havsrand: världens lägsta cell blir ändstation, annars vore
        # dräneringen odefinierad.
        ci = int(np.argmin(elev))
        filled[ci] = float(elev[ci])
        seen[ci] = True
        heap.append((float(elev[ci]), ci))
    heapq.heapify(heap)

    while heap:
        lv, c = heapq.heappop(heap)
        if lv > filled[c]:
            continue
        row = neighbor_idx[c]
        for j in range(k):
            nb = int(row[j])
            if seen[nb]:
                continue
            e = float(elev[nb])
            cand = lv if e < lv else e
            filled[nb] = cand
            parent[nb] = c
            seen[nb] = True
            heapq.heappush(heap, (cand, nb))
    return filled, parent


@_njit(cache=True)
def _flow_dirs(filled, neighbor_idx, sea, parent, nb_dist):
    """
    Brantaste fallet där ett fall finns, flodträdet där det inte gör det.

    Sluttningar dräneras därmed efter sin egen gradient, medan plana ytor —
    sjöar och utfyllda sänkor — följer trädet till tröskeln.

    `slope` är en verklig gradient: höjdfallet delat med grannavståndet. Utan
    delningen är talet en höjdskillnad och inte en lutning, och varje
    parameter som läser det tappar sin dimensionslöshet. På hex är delningen
    gratis eftersom alla sex grannar ligger på exakt samma avstånd. Blandningen är
    acyklisk: den fyllda höjden avtar aldrig längs en väg, och de plana
    partierna följer ett träd rotat i havet.
    """
    n = neighbor_idx.shape[0]
    k = neighbor_idx.shape[1]
    to = np.full(n, -1, dtype=np.int32)
    slope = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if sea[i]:
            continue
        best = -1
        bestd = 0.0
        for j in range(k):
            nb = neighbor_idx[i, j]
            d = filled[i] - filled[nb]
            if d > bestd:
                bestd = d
                best = nb
        if best < 0:
            best = parent[i]
            bestd = 0.0
        to[i] = best
        slope[i] = bestd / nb_dist
    return to, slope


@_njit(cache=True)
def _topo_order(to):
    """Kahns algoritm. Returnerar ordningen och hur många celler den täckte."""
    n = to.shape[0]
    indeg = np.zeros(n, dtype=np.int32)
    for i in range(n):
        t = to[i]
        if t >= 0:
            indeg[t] += 1
    order = np.empty(n, dtype=np.int32)
    stack = np.empty(n, dtype=np.int32)
    top = 0
    for i in range(n):
        if indeg[i] == 0:
            stack[top] = i
            top += 1
    m = 0
    while top > 0:
        top -= 1
        c = stack[top]
        order[m] = c
        m += 1
        t = to[c]
        if t >= 0:
            indeg[t] -= 1
            if indeg[t] == 0:
                stack[top] = t
                top += 1
    return order, m


@_njit(cache=True)
def route(supply, to, order, out):
    """
    Ackumulera nedströms i ett svep. Nätverkskadensens kärna: varje cell rörs
    exakt en gång, i en ordning som geometrin och terrängen bestämt en gång.
    """
    n = out.shape[0]
    for i in range(n):
        out[i] = supply[i]
    for m in range(order.shape[0]):
        c = order[m]
        t = to[c]
        if t >= 0:
            out[t] += out[c]


def _label_lakes(filled, elev, neighbor_idx, sea):
    """
    Sammanhängande sänkor med samma fyllnadsnivå bildar en sjö. Etiketten sätts
    med en flodfyllning i grannmatrisen.
    """
    n = int(elev.shape[0])
    k = int(neighbor_idx.shape[1])
    depth = filled - elev
    is_lake = (depth > LAKE_EPS) & (~sea)
    lake_id = np.full(n, -1, dtype=np.int32)

    groups: list[list[int]] = []
    stack: list[int] = []
    for c in np.flatnonzero(is_lake):
        ci = int(c)
        if lake_id[ci] >= 0:
            continue
        gid = len(groups)
        members: list[int] = []
        lake_id[ci] = gid
        stack.append(ci)
        level = float(filled[ci])
        while stack:
            a = stack.pop()
            members.append(a)
            row = neighbor_idx[a]
            for j in range(k):
                nb = int(row[j])
                if nb >= n:
                    continue
                if lake_id[nb] >= 0 or not is_lake[nb]:
                    continue
                if abs(float(filled[nb]) - level) > LAKE_EPS:
                    continue
                lake_id[nb] = gid
                stack.append(nb)
        groups.append(members)

    return lake_id, groups


# Motsatt grannplats i grannmatrisens ordning (väst, öst, nordväst, nordost,
# sydväst, sydost): grannen i riktning j har mig i riktning _MOTSATT[j].
_MOTSATT = (1, 0, 5, 4, 3, 2)


def _ring_rader(idx: np.ndarray, n: int, n_tot: int) -> np.ndarray:
    """
    Grannmatrisen utvidgad med en rad per randcell, för floden. En randcell
    har sina grannar i regionen på motsatt plats; övriga platser pekar på
    randcellen själv, som floden redan sett. Grannar i ringen behövs inte:
    floden startar i varje randcell.
    """
    k = int(idx.shape[1])
    ring = np.repeat(np.arange(n, n_tot, dtype=np.int32)[:, None], k, axis=1)
    c, j = np.nonzero(idx >= n)
    ring[idx[c, j] - n, np.asarray(_MOTSATT)[j]] = c
    return np.concatenate((idx, ring), axis=0)


def _ocean_mask_open(below: np.ndarray, below_ring: np.ndarray,
                     idx: np.ndarray) -> np.ndarray:
    """
    Havet på den öppna regionen: celler under havsnivån som hänger ihop med en
    randcell under havsnivån, alltså med havet utanför. En sänka under
    havsnivån utan den förbindelsen är en sjö, som Kaspiska havet.
    """
    n = int(below.shape[0])
    sea = np.zeros(n, dtype=bool)
    rader, platser = np.nonzero(idx >= n)
    start = rader[below[rader] & below_ring[idx[rader, platser] - n]]
    stack = [int(c) for c in np.unique(start)]
    for c in stack:
        sea[c] = True
    while stack:
        c = stack.pop()
        for nb in idx[c]:
            nb = int(nb)
            if nb < n and below[nb] and not sea[nb]:
                sea[nb] = True
                stack.append(nb)
    return sea


def omland(grid, tp, sea_level: float = 0.0,
           elevation_all: np.ndarray | None = None) -> Omland:
    """
    Prioritetsfloden över regionen och `tp.omland` celler runt den, i samma
    fält över planet. Kostar ett större fält och en flod, men inga riktningar
    och inga sjöar: bara bräddhöjden vid regionens rand och havet.

    Ges `elevation_all` (regionens höjd följd av randens, som
    `generate_elevation` ger den) prövas att det större fönstret har samma
    höjd i samma celler. Annars vore omlandet ett annat landskap.
    """
    import dataclasses
    from grid import Grid
    from terrain import generate_elevation

    m = int(tp.omland)
    if m <= 0 or m % 2 != 0:
        raise ValueError(f"omlandet måste vara positivt och jämnt, fick {m}")
    W, H = int(grid.width), int(grid.height)
    Wb, Hb = W + 2 * m, H + 2 * m
    stor = Grid(width=Wb, height=Hb, rand="oppen")
    tpb = dataclasses.replace(tp, fonster_rad=int(tp.fonster_rad) - m,
                              fonster_kol=int(tp.fonster_kol) - m)
    zb = np.asarray(generate_elevation(stor, tpb), dtype=np.float64)
    N = int(stor.n_cells)
    n = int(grid.n_cells)

    # Regionens celler och randceller i det större fönstret. Fönstret är en
    # rektangel också kring en sexhörnig region: dess hörn utanför
    # sexhörningen är omland som allt annat bortom randen.
    r = np.asarray(grid.cell_row, dtype=np.int64)
    c = np.asarray(grid.cell_col, dtype=np.int64)
    i_reg = (r + m) * Wb + (c + m)
    i_rand = (np.asarray(grid.ring_row, dtype=np.int64) + m) * Wb + (
        np.asarray(grid.ring_col, dtype=np.int64) + m)
    if elevation_all is not None:
        ea = np.asarray(elevation_all, dtype=np.float64)
        if not (np.array_equal(ea[:n], zb[i_reg]) and np.array_equal(ea[n:], zb[i_rand])):
            raise RuntimeError("omlandets fält har inte regionens höjd i regionens celler")

    idx = np.ascontiguousarray(stor.neighbor_idx, dtype=np.int32)
    N_tot = int(stor.n_total)
    sl = float(sea_level)
    sea_b = _ocean_mask_open(zb[:N] < sl, zb[N:] < sl, idx)
    fro = np.concatenate((sea_b, np.ones(N_tot - N, dtype=bool)))
    filled_b, _ = _priority_flood(zb, _ring_rader(idx, N, N_tot), fro)
    return Omland(niva_rand=filled_b[i_rand].astype(np.float64),
                  sea=sea_b[i_reg].copy(), bredd=m,
                  hojd=zb[:N].astype(np.float32), fylld=filled_b[:N].astype(np.float32),
                  hav=sea_b.copy())


def build(grid, elevation: np.ndarray, sea_level: float = 0.0,
          elevation_rand: np.ndarray | None = None,
          omland: Omland | None = None) -> Drainage:
    """
    Bygg hela nätet. O(n log n) en gång; se `docs/geologin-och-vattnet.md` för
    uppmätta tider.

    På den öppna regionen krävs randcellernas höjd, `elevation_rand`. Med ett
    `omland` startar floden i randcellerna på deras bräddhöjd i stället, och
    havet är omlandets.
    """
    elev = np.asarray(elevation, dtype=np.float64).ravel()
    n = int(elev.shape[0])
    if n != int(grid.n_cells):
        raise ValueError(f"elevation har längd {n}, förväntat {int(grid.n_cells)}")
    idx = np.ascontiguousarray(grid.neighbor_idx, dtype=np.int32)
    oppen = not bool(getattr(grid, "torus", True))

    if oppen:
        if elevation_rand is None:
            raise ValueError("den öppna regionen kräver randcellernas höjd (elevation_rand)")
        er = np.asarray(elevation_rand, dtype=np.float64).ravel()
        n_tot = int(grid.n_total)
        if er.shape[0] != n_tot - n:
            raise ValueError(f"elevation_rand har längd {er.shape[0]}, förväntat {n_tot - n}")
        if omland is None:
            sea = _ocean_mask_open(elev < float(sea_level), er < float(sea_level), idx)
        else:
            if omland.niva_rand.shape[0] != n_tot - n or omland.sea.shape[0] != n:
                raise ValueError("omlandet hör inte till den här regionen")
            sea = np.asarray(omland.sea, dtype=bool).copy()
            # Randcellen är mynning på sin bräddhöjd: under den ligger en sjö
            # som når utanför regionen, och vattnet når inte randen förrän
            # sjön står där.
            er = np.asarray(omland.niva_rand, dtype=np.float64)
        elev_all = np.concatenate((elev, er))
        fro = np.concatenate((sea, np.ones(n_tot - n, dtype=bool)))
        filled_all, parent = _priority_flood(elev_all, _ring_rader(idx, n, n_tot), fro)
        to, slope = _flow_dirs(filled_all, idx, sea, parent,
                               float(np.asarray(grid.neighbor_dist)[0]))
        mynning = to >= n
        to[mynning] = -1
        filled = filled_all[:n]
    else:
        if elevation_rand is not None or omland is not None:
            raise ValueError("torusen har ingen rand att ge höjd")
        sea = _ocean_mask(elev < float(sea_level), idx)
        filled, parent = _priority_flood(elev, idx, sea)
        to, slope = _flow_dirs(filled, idx, sea, parent,
                               float(np.asarray(grid.neighbor_dist)[0]))
        mynning = np.zeros(n, dtype=bool)

    lake_id, groups = _label_lakes(filled, elev, idx, sea)

    # Inne i en sjö bär inte cell-till-cell-flödet någon fysik — hela bassängen
    # är ett magasin. Men avrinningen som faller *på* sjön måste nå magasinet,
    # och magasinet ligger vid utloppscellen. Flodträdet ger den vägen gratis:
    # eftersom floden går nedifrån och upp pekar varje sjöcell mot den granne
    # som ligger närmare tröskeln, och exakt en cell per sjö pekar ut ur den.
    lake_cells_l: list[np.ndarray] = []
    lake_start_l: list[int] = [0]
    lake_vol_l: list[np.ndarray] = []
    lake_cap_l: list[float] = []
    lake_outlet_l: list[int] = []
    outlet_lake = np.full(n, -1, dtype=np.int32)

    def _lamnar_sjon(c: int, gid: int, niva: float) -> bool:
        # Följer vägen nedströms från kandidatens mål så länge den ligger på
        # sjöns nivå. Den fyllda höjden avtar aldrig längs `to`, så en väg som
        # väl kommit under nivån kan inte vända tillbaka. En cell en
        # float32-ULP under brädden är inte sjö (`LAKE_EPS`), men floden
        # behandlar den som en del av samma platta yta, och dess väg kan leda
        # in i sjön igen. Ett utlopp på en sådan väg ger en cykel (P8 0,
        # funnen vid 2048²).
        a = int(to[c])
        steg = 0
        while a >= 0 and float(filled[a]) >= niva - LAKE_EPS:
            if lake_id[a] == gid or steg > n:
                return False
            a = int(to[a])
            steg += 1
        return True

    for gid, members in enumerate(groups):
        mem = np.asarray(members, dtype=np.int32)
        niva = float(filled[int(mem[0])])
        ut = [int(c) for c in mem
              if mynning[c] or (int(to[c]) >= 0 and lake_id[int(to[c])] != gid)]
        outs = [c for c in ut if _lamnar_sjon(c, gid, niva)]
        if ut and not outs:
            raise RuntimeError(
                f"sjö {gid}: alla {len(ut)} utloppskandidater leder tillbaka in i sjön"
            )
        if len(outs) == 0:
            # Sänkan har ingen väg ut — bara möjligt om prioritetsfloden inte
            # nådde havet. Låt lägsta cellen bli ändstation.
            outlet = int(mem[np.argmin(filled[mem])])
            to[outlet] = -1
        else:
            # Flera tröskelceller på exakt samma nivå är en verklig
            # oavgjordhet: bassängen skulle spilla åt två håll. Magasinet kan
            # bara ha ett utlopp, så det brantaste vinner och cellindex bryter
            # lika — determinism före realism, eftersom skillnaden är en
            # flyttalstie.
            outlet = min(outs, key=lambda c: (-float(slope[c]), c))

        # Cellerna dräneras till utloppet med ett bredden-först-träd i
        # grannmatrisen. Utan det kan en sjöcell peka ut ur sjön förbi
        # magasinet, och tillflödet räknas två gånger.
        in_lake = set(int(c) for c in mem)
        seen_l = {outlet}
        queue = [outlet]
        qi = 0
        while qi < len(queue):
            a = queue[qi]
            qi += 1
            row = idx[a]
            for j in range(int(idx.shape[1])):
                nb = int(row[j])
                if nb in in_lake and nb not in seen_l:
                    seen_l.add(nb)
                    to[nb] = a
                    slope[nb] = 0.0
                    mynning[nb] = False
                    queue.append(nb)
        if len(seen_l) != mem.size:
            raise RuntimeError(
                f"sjö {gid} är inte sammanhängande i grannmatrisen: "
                f"{len(seen_l)} av {mem.size} celler nåddes från utloppet"
            )

        order_by_z = mem[np.argsort(elev[mem], kind="stable")]
        z = elev[order_by_z]
        # Volym när ytan står vid tröskel i: summan av (z_i - z_j) för j < i.
        # Cellarean är 1, så volym och djup delar enhet.
        vol = np.concatenate(([0.0], np.cumsum(np.arange(1, z.size) * np.diff(z))))
        # Brädden är den fyllda nivån: däröver spiller sjön genom utloppet.
        cap = float(np.sum(filled[order_by_z] - z))

        lake_cells_l.append(order_by_z)
        lake_vol_l.append(vol)
        lake_cap_l.append(cap)
        lake_start_l.append(lake_start_l[-1] + int(order_by_z.size))
        lake_outlet_l.append(outlet)
        outlet_lake[outlet] = gid

    lake_cells = (np.concatenate(lake_cells_l).astype(np.int32, copy=False)
                  if lake_cells_l else np.zeros(0, dtype=np.int32))
    lake_vol = (np.concatenate(lake_vol_l).astype(np.float64, copy=False)
                if lake_vol_l else np.zeros(0, dtype=np.float64))
    lake_start = np.asarray(lake_start_l, dtype=np.int32)
    lake_outlet = np.asarray(lake_outlet_l, dtype=np.int32)
    lake_cap = np.asarray(lake_cap_l, dtype=np.float64)

    order, m = _topo_order(to)
    if m != n:
        raise RuntimeError(
            f"dräneringsnätet har en cykel: topologisk ordning täckte {m} av {n} celler"
        )

    upslope = np.empty(n, dtype=np.float64)
    route(np.ones(n, dtype=np.float64), to, order, upslope)

    return Drainage(
        filled=filled.astype(np.float32, copy=False),
        flow_to=to,
        slope=slope,
        flow_order=order,
        sea=sea,
        lake_id=lake_id,
        outlet_lake=outlet_lake,
        lake_cells=lake_cells,
        lake_start=lake_start,
        lake_vol=lake_vol,
        lake_cap=lake_cap,
        lake_outlet=lake_outlet,
        upslope=upslope.astype(np.float32, copy=False),
        mynning=mynning,
    )


def describe(dr: Drainage) -> dict:
    """Sammanfattning. Underlag för loggrad och gallring av frön."""
    lake = dr.lake_id >= 0
    land = (~dr.sea) & (~lake)
    n = float(dr.sea.shape[0])
    return {
        "sea_frac": float(dr.sea.mean()),
        "lake_frac": float(lake.mean()),
        "land_frac": float(land.mean()),
        "n_lakes": int(dr.n_lakes),
        "largest_lake": (int(np.bincount(dr.lake_id[lake]).max()) if lake.any() else 0),
        "max_upslope": float(dr.upslope.max()),
        "upslope_p99": float(np.quantile(dr.upslope[land], 0.99)) if land.any() else 0.0,
        "n_mynning": int(dr.mynning.sum()) if dr.mynning is not None else 0,
    }
