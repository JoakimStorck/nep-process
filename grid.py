from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar
import math

_SQRT3 = math.sqrt(3.0)

# Högst så många punkter speglas element för element i ren Python i stället
# för i arrayvägen (0388). Mätt på den här maskinen, punkter upp till två
# radier utanför: 6 punkter 3,7 mot 46 µs, 64 punkter 24 mot 84 µs.
# Vägkostnadens och temperaturens uppslag har under tio punkter utanför
# regionen. Sedan 0400 går `cell_of_many_spegel` i en numbakärna
# (`grid_karnor`), och den här vägen läses bara av `cells_within_many` och
# numpyvägen `_cell_of_many_spegel_numpy`.
_SPEGLA_SMA = 64

import numpy as np

from grid_karnor import celler_spegel_kernel, grannskap_spegel_kernel

# Grannskapens spegling i en numbakärna (0450, prestanda, bitlik).
# Numpyvägen i `cells_within_many` äger semantiken och går när flaggan är av.
GRANNSKAP_I_KARNA = True


@dataclass(frozen=True)
class Grid:
    """
    Världens geometri: en hexagonal region, med torus eller öppen rand.

    Enda plats i systemet där cellform, grannrelationer och kopplingen mellan
    kontinuerlig position och cell-ID är känd. Allt utanför ser bara cell-ID.

    Utöver de topologiska metoderna exponeras förberäknade tabeller som gör
    topologiska pass vektoriserbara utan Python-loop:

        n_cells         antal celler i regionen
        n_ring          antal randceller (0 på torusen)
        n_total         n_cells + n_ring; randcellerna har index n_cells och uppåt
        neighbor_idx    (n_cells, 6) int32 — grannarnas cell-ID, randceller inräknade
        neighbor_mask   (n_cells, 6) bool  — vilka grannplatser som är giltiga
        cell_lat        (n_cells,) float32 — normerad latitud i [-1, +1]
        cell_center_x   (n_cells,) float32 — cellcentrums kontinuerliga position
        cell_center_y   (n_cells,) float32
        ring_center_x   (n_ring,) float32 — randcellernas centrum
        ring_center_y   (n_ring,) float32
        ring_row        (n_ring,) int32 — randcellernas rad och kolumn, -1 till
        ring_col        (n_ring,) int32   height respektive width
        cell_row        (n_cells,) int32 — cellens rad och kolumn i rutan
        cell_col        (n_cells,) int32
        rc_cell         (height·width,) int32 — rutans plats r·width + c till
                        cell-ID, -1 utanför regionen
        region_mask     (height·width,) bool — rutans platser i regionen

    **Formen** (beslutat 3 december, `docs/varldens-skala.md` 5.3). Den öppna
    regionen är en **sexhörning**: cellerna inom hexavståndet `radie` R från
    mittcellen, 3R² + 3R + 1 celler, i en omslutande ruta om (2R + 1)² platser.
    Dess sex sidor följer gittrets tre radriktningar, så en spegling över
    vilken sida som helst avbildar cell på cell. Rektangelns sidor möttes i
    sicksack, där speglingen lämnade ±9 % (0334). Utan `radie` är regionen
    rutan själv, och det är fallet för torusen och för omlandets fönster
    (`drainage.omland`). Cell-ID räknas radvis genom regionens celler, så
    ordningen följer rutans; `rc_cell` och `cell_row`/`cell_col` översätter.

    **Randen** (`rand`, `docs/varldens-skala.md` 5). `"torus"` wrappar i båda
    led och är den byggda världen. `"oppen"` är regionen som ett utsnitt ur ett
    landskap som fortsätter (beslutat 3 december, P10): den omges av en
    **spökring** av randceller, en cell bred, som ligger i grannmatrisen men
    inte simuleras. Varje cell i regionen har därmed fortfarande sex grannar,
    och de heta passen behöver ingen mask. Randcellerna har inga egna rader i
    `neighbor_idx`; ett fält som läses genom grannmatrisen har längden
    `n_total`, alla andra `n_cells`. En position eller cell utanför regionen
    är `-1` i `cell_of`, `cell_of_many`, `cell_from_rowcol` och
    `cells_within_many`, och `cells_within` klipps vid regionen: randen är
    inte livsmiljö. Ingenting wrappar. Torusen tas bort när den öppna regionen
    är byggd i alla pass (P10 steg 8).

    **Layout.** Spetsig hexagon med radoffset: udda rader förskjutna en halv
    cellbredd åt höger. Alternativet, en romb med axialkoordinater som wrappar
    i q och r var för sig, är topologiskt enklare men skevar den kontinuerliga
    inbäddningen — att gå rakt uppåt och wrappa skulle förflytta en i sidled.
    Eftersom organismer rör sig i kontinuerligt rum vore det en osynlig drift
    utan biologisk motsvarighet.

    Invändningen gäller wrap och faller med den öppna randen.

    **Villkor.** På torusen måste antalet rader vara jämnt. Halvcellsförskjutningen
    matchar annars inte vid sömmen, och radparitet — som grannrelationerna beror
    på — blir inkonsistent över wrap. Den öppna regionen har ingen söm.

    **Skala.** Cellarean är 1, samma som den kvadratiska cellen. Det bevarar
    alla täthetsstorheter: flora per cell, näring per cell, kadaver per cell.
    För radoffset är arean per cell exakt `w * h`, och för spetsig hexagon är
    `h / w = sqrt(3) / 2`. Världen blir därmed inte kvadratisk i kontinuerliga
    enheter även när cellantalet är det.

    **Avstånd.** `distance()` använder kubkoordinater och prövar på torusen
    dess nio translationskandidater. `cells_within()` byggs med
    bredden-först-sökning i grannmatrisen, vilket är korrekt på torus utan
    specialfall och ger serien 1, 7, 19, 37 automatiskt. De två valideras mot
    varandra i `invariants.check_grid_reference`.
    """

    size: int = 0
    width: int = 0
    height: int = 0
    rand: str = "torus"
    radie: int = 0

    n_cells: int = field(init=False, repr=False, compare=False)
    n_ring: int = field(init=False, repr=False, compare=False)
    n_total: int = field(init=False, repr=False, compare=False)
    ring_center_x: np.ndarray = field(init=False, repr=False, compare=False)
    ring_center_y: np.ndarray = field(init=False, repr=False, compare=False)
    ring_row: np.ndarray = field(init=False, repr=False, compare=False)
    ring_col: np.ndarray = field(init=False, repr=False, compare=False)
    cell_row: np.ndarray = field(init=False, repr=False, compare=False)
    cell_col: np.ndarray = field(init=False, repr=False, compare=False)
    rc_cell: np.ndarray = field(init=False, repr=False, compare=False)
    region_mask: np.ndarray = field(init=False, repr=False, compare=False)
    _mitt_xz: tuple = field(init=False, repr=False, compare=False)
    neighbor_idx: np.ndarray = field(init=False, repr=False, compare=False)
    neighbor_idx_spegel: np.ndarray = field(init=False, repr=False, compare=False)
    neighbor_mask: np.ndarray = field(init=False, repr=False, compare=False)
    cell_lat: np.ndarray = field(init=False, repr=False, compare=False)
    band_lat: np.ndarray = field(init=False, repr=False, compare=False)
    neighbor_dx: np.ndarray = field(init=False, repr=False, compare=False)
    neighbor_dy: np.ndarray = field(init=False, repr=False, compare=False)
    neighbor_dist: np.ndarray = field(init=False, repr=False, compare=False)
    cell_center_x: np.ndarray = field(init=False, repr=False, compare=False)
    cell_center_y: np.ndarray = field(init=False, repr=False, compare=False)
    _within_cache: dict = field(init=False, repr=False, compare=False)

    # Cellgeometri: w * h = 1 ger cellarea 1; h / w = sqrt(3)/2 ger regelbunden
    # spetsig hexagon.
    COL_SPACING: ClassVar[float] = math.sqrt(2.0 / math.sqrt(3.0))
    ROW_SPACING: ClassVar[float] = math.sqrt(2.0 / math.sqrt(3.0)) * math.sqrt(3.0) / 2.0

    def __post_init__(self) -> None:
        R = int(self.radie)
        rand = str(self.rand)
        if R > 0:
            if rand != "oppen":
                raise ValueError("Grid: en sexhörnig region (radie) kräver rand='oppen'")
            object.__setattr__(self, "width", 2 * R + 1)
            object.__setattr__(self, "height", 2 * R + 1)
        w = int(self.width) if int(self.width) > 0 else int(self.size)
        h = int(self.height) if int(self.height) > 0 else int(self.size)
        if w <= 0 or h <= 0:
            raise ValueError("Grid kräver size, width och height, eller radie")
        if rand not in ("torus", "oppen"):
            raise ValueError(f"Grid: rand måste vara 'torus' eller 'oppen', fick {rand!r}")
        torus = rand == "torus"
        if torus and h % 2 != 0:
            raise ValueError(
                f"Grid kräver jämnt radantal, fick height={h}. "
                "Udda radantal gör halvcellsförskjutningen inkonsistent över sömmen."
            )

        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "size", w if w == h else 0)

        # Rutans platser och regionens celler bland dem. Sexhörningen är
        # cellerna inom hexavståndet R från mittcellen (R, R), i kubkoordinater
        # (`_cube`). Utan radie är hela rutan regionen.
        plats = np.arange(w * h, dtype=np.int64)
        prad = plats // w
        pkol = plats % w
        xm = R - ((R - (R & 1)) // 2)
        object.__setattr__(self, "_mitt_xz", (int(xm), int(R)))
        if R > 0:
            dx = pkol - ((prad - (prad & 1)) // 2) - xm
            dz = prad - R
            medlem = np.maximum(np.maximum(np.abs(dx), np.abs(dz)), np.abs(dx + dz)) <= R
        else:
            medlem = np.ones(w * h, dtype=np.bool_)
        n = int(np.count_nonzero(medlem))
        rc_cell = np.full(w * h, -1, dtype=np.int64)
        rc_cell[medlem] = np.arange(n, dtype=np.int64)
        row = prad[medlem]
        col = pkol[medlem]
        odd = (row & 1).astype(np.int64)

        # odd-r offset: udda rader förskjutna åt höger.
        #   jämn rad: NW=(r-1,c-1) NE=(r-1,c) SW=(r+1,c-1) SE=(r+1,c)
        #   udda rad: NW=(r-1,c)   NE=(r-1,c+1) SW=(r+1,c) SE=(r+1,c+1)
        grann_rc = (
            (row, col - 1),               # väst
            (row, col + 1),               # öst
            (row - 1, col - 1 + odd),     # nordväst
            (row - 1, col + odd),         # nordost
            (row + 1, col - 1 + odd),     # sydväst
            (row + 1, col + odd),         # sydost
        )
        if torus:
            def cid(rr, cc):
                return (rr % h) * w + (cc % w)

            neighbor_idx = np.stack([cid(rr, cc) for rr, cc in grann_rc],
                                    axis=1).astype(np.int32, copy=False)
            ring_r = np.zeros(0, dtype=np.int64)
            ring_c = np.zeros(0, dtype=np.int64)
        else:
            # Spökringen: varje grannplats utanför regionen är en randcell. En
            # granne skiljer sig högst en rad och en kolumn, så alla ligger i
            # ramen rad -1..h, kolumn -1..w. Randcellerna numreras radvis i
            # ramen, efter regionens celler.
            fw = w + 2

            def i_regionen(rr, cc):
                i_rutan = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                p = np.where(i_rutan, rr * w + cc, 0)
                return i_rutan & medlem[p], p

            utanfor = np.zeros((h + 2) * fw, dtype=np.bool_)
            for rr, cc in grann_rc:
                ute = ~i_regionen(rr, cc)[0]
                utanfor[(rr[ute] + 1) * fw + (cc[ute] + 1)] = True
            ram = np.flatnonzero(utanfor)
            ring_r = ram // fw - 1
            ring_c = ram % fw - 1
            ram_id = np.full((h + 2) * fw, -1, dtype=np.int64)
            ram_id[ram] = n + np.arange(ram.size, dtype=np.int64)

            def cid(rr, cc):
                inne, p = i_regionen(rr, cc)
                return np.where(inne, rc_cell[p], ram_id[(rr + 1) * fw + (cc + 1)])

            neighbor_idx = np.stack([cid(rr, cc) for rr, cc in grann_rc],
                                    axis=1).astype(np.int32, copy=False)
        neighbor_mask = np.ones(neighbor_idx.shape, dtype=np.bool_)

        # Latitud är en bandegenskap: alla celler i samma band delar den. Bandet
        # är den enhet klimatet varierar över, och att lagra profilen per band i
        # stället för per cell är skillnaden mellan O(H) och O(H*W) arbete varje
        # tick. cell_lat materialiseras för de anropare som behöver hela fältet.
        # Latitud som **en** cykel över världen, med noll vid ekvatorn och ett
        # vid polbandet.
        #
        # Tidigare: `-cos(2π·row/h)`, alltså -1 → +1 → -1. Klimatet läser
        # `|lat|`, och absolutbeloppet dubblar frekvensen — resultatet blev två
        # varma och två kalla band i stället för ett av varje. Uppmätt profil
        # över 256 rader hade period 128.
        #
        # Det är inte jordlikt, och konsekvensen är värre än estetisk: de två
        # kalla banden delade den beboeliga världen i två frånskilda remsor.
        # Djur i den ena nådde inte den andra utan att korsa en zon där
        # termokostnaden överstiger basalmetabolismen, och populationen
        # fragmenterades i två delbestånd — i en modell där den effektiva
        # populationsstorleken redan mätts till fem.
        #
        # Formen nedan ger `|lat|` en enda cykel: noll vid rad 0, ett vid rad
        # h/2, tillbaka till noll vid rad h. Ett sammanhängande varmt bälte och
        # ett sammanhängande kallt, båda hela vägen runt torusen. Det är den
        # närmaste analogin till jordens ekvator och poler som en torus tillåter.
        # Kall vid kanterna, varm i mitten: två poler med en kontinent emellan.
        # Formen `(1 − cos)/2` gav det omvända — varmt vid rad 0 och rad h,
        # kallt i mitten — vilket blev en kall zon tvärs över kartans mitt.
        # Torusen gör rad 0 och rad h−1 till grannar, så de två kalla halvorna
        # möts och bildar ett enda smalt polband.
        _u = np.arange(h, dtype=np.float64) / float(h)
        band_lat = ((1.0 + np.cos(2.0 * np.pi * _u)) * 0.5).astype(np.float32)
        lat = band_lat[row]

        # Grannarnas riktningar som enhetsvektorer, i grannmatrisens ordning.
        # Geometrin äger dem: att en granne ligger i en viss riktning är ett
        # geometriskt faktum, och en anropare som räknade ut det själv skulle
        # göra ett antagande om cellformen. Med dem går en gradient över ett
        # cellfält att ta utan att veta vad en rad är.
        _dx = np.array([-1.0, 1.0, -0.5, 0.5, -0.5, 0.5]) * self.COL_SPACING
        _dy = np.array([0.0, 0.0, -1.0, -1.0, 1.0, 1.0]) * self.ROW_SPACING
        _dlen = np.hypot(_dx, _dy)
        object.__setattr__(self, "neighbor_dx", (_dx / _dlen).astype(np.float32))
        object.__setattr__(self, "neighbor_dy", (_dy / _dlen).astype(np.float32))
        object.__setattr__(self, "neighbor_dist", _dlen.astype(np.float32))

        cx = ((col.astype(np.float64) + 0.5 + 0.5 * odd) * self.COL_SPACING).astype(np.float32)
        cy = ((row.astype(np.float64) + 0.5) * self.ROW_SPACING).astype(np.float32)
        # Rad -1 är udda (`-1 & 1 == 1`), precis som raden före rad 0 på en
        # torus med jämnt radantal.
        ring_odd = (ring_r & 1).astype(np.float64)
        rcx = ((ring_c.astype(np.float64) + 0.5 + 0.5 * ring_odd) * self.COL_SPACING).astype(np.float32)
        rcy = ((ring_r.astype(np.float64) + 0.5) * self.ROW_SPACING).astype(np.float32)

        object.__setattr__(self, "rand", rand)
        object.__setattr__(self, "n_cells", int(n))
        object.__setattr__(self, "n_ring", int(ring_r.size))
        object.__setattr__(self, "n_total", int(n + ring_r.size))
        object.__setattr__(self, "ring_center_x", rcx)
        object.__setattr__(self, "ring_center_y", rcy)
        object.__setattr__(self, "ring_row", ring_r.astype(np.int32))
        object.__setattr__(self, "ring_col", ring_c.astype(np.int32))
        object.__setattr__(self, "cell_row", row.astype(np.int32))
        object.__setattr__(self, "cell_col", col.astype(np.int32))
        object.__setattr__(self, "rc_cell", rc_cell.astype(np.int32))
        object.__setattr__(self, "region_mask", medlem)
        object.__setattr__(self, "neighbor_idx", neighbor_idx)
        # Grannmatrisen med spegel mot randen (P10 steg 5, varldens-skala 5.3
        # punkt 5): en randgranne ersätts av cellen själv. Randcellen är
        # cellens spegelbild över randen och har samma halt (som diffusionens
        # nollgradient), så den som når ut över randen når sin egen cell. Det
        # är samma sak som ett omland där randbandets plantor står spegelvända
        # och når in. Ringen blir därmed aldrig livsmiljö. På torusen är den
        # grannmatrisen själv.
        if torus:
            spegel = neighbor_idx
        else:
            spegel = neighbor_idx.copy()
            ut = spegel >= n
            spegel[ut] = np.broadcast_to(
                np.arange(n, dtype=spegel.dtype)[:, None], spegel.shape)[ut]
        object.__setattr__(self, "neighbor_idx_spegel", spegel)
        object.__setattr__(self, "neighbor_mask", neighbor_mask)
        object.__setattr__(self, "cell_lat", lat)
        object.__setattr__(self, "band_lat", band_lat)
        object.__setattr__(self, "cell_center_x", cx)
        object.__setattr__(self, "cell_center_y", cy)
        object.__setattr__(self, "_within_cache", {})

    # -- form och utsträckning -------------------------------------------

    @property
    def torus(self) -> bool:
        return self.rand == "torus"

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.height), int(self.width)

    @property
    def extent_x(self) -> float:
        return float(self.width) * self.COL_SPACING

    @property
    def extent_y(self) -> float:
        return float(self.height) * self.ROW_SPACING

    @property
    def neighbor_count(self) -> int:
        return 6

    @property
    def n_bands(self) -> int:
        """
        Antal latitudband. Celler i samma band har identisk latitud och därmed
        identiskt klimat, vilket låter världen lagra klimatfält per band i
        stället för per cell.
        """
        return int(self.height)

    def band_of_cell(self, cell: int) -> int:
        """Bandindex för en cell. Skalär, ren Python — anropas i heta vägar."""
        return int(self.cell_row[int(cell) % int(self.n_cells)])

    def bands_of_cells(self, cells: object) -> np.ndarray:
        """
        Vektoriserad bandindexering. Materialiserar avsiktligt ingen array med
        längd n_cells: bandindex räknas ut ur cell-ID vid behov.
        """
        c = np.asarray(cells, dtype=np.int64) % np.int64(self.n_cells)
        return self.cell_row[c].astype(np.int32, copy=False)

    def random_position(self, rng) -> tuple[float, float]:
        while True:
            x = float(rng.uniform(0.0, self.extent_x))
            y = float(rng.uniform(0.0, self.extent_y))
            # Regionens hexagoner fyller inte rektangeln exakt: vid den vänstra
            # och högra kanten ligger halva celler i ringen. Torusen har ingen
            # sådan kant, och där dras punkten precis som förut.
            if self.torus or self.cell_of(x, y) >= 0:
                return x, y

    # -- wrap -------------------------------------------------------------

    # På den öppna regionen wrappar ingenting: positionen lämnas orörd, och den
    # som flyttar något över randen ser det som `cell_of(...) == -1`.

    def wrap_pos(self, x: float, y: float) -> tuple[float, float]:
        if not self.torus:
            return x, y
        return x % self.extent_x, y % self.extent_y

    def wrap_pos_inplace(self, xs: np.ndarray, ys: np.ndarray) -> None:
        if not self.torus:
            return
        np.mod(xs, np.float32(self.extent_x), out=xs)
        np.mod(ys, np.float32(self.extent_y), out=ys)

    def wrap_cell(self, cell: int) -> int:
        if not self.torus:
            return int(cell)
        return int(cell) % int(self.n_cells)

    def torus_delta_pos(self, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
        """Vektorn från punkt 1 till punkt 2; på torusen den kortaste vägen."""
        if not self.torus:
            return x2 - x1, y2 - y1
        ex, ey = self.extent_x, self.extent_y
        dx = (x2 - x1) % ex
        dy = (y2 - y1) % ey
        if dx > 0.5 * ex:
            dx -= ex
        if dy > 0.5 * ey:
            dy -= ey
        return dx, dy

    # -- position <-> cell -------------------------------------------------

    def _axial_round(self, qf, rf):
        """Kubavrundning. Skalär eller array."""
        xf = np.asarray(qf, dtype=np.float64)
        zf = np.asarray(rf, dtype=np.float64)
        yf = -xf - zf
        rx, ry, rz = np.round(xf), np.round(yf), np.round(zf)
        dx, dy, dz = np.abs(rx - xf), np.abs(ry - yf), np.abs(rz - zf)
        fix_x = (dx > dy) & (dx > dz)
        fix_z = (~fix_x) & (dz > dy)
        rx = np.where(fix_x, -ry - rz, rx)
        rz = np.where(fix_z, -rx - ry, rz)
        return rx.astype(np.int64), rz.astype(np.int64)

    def _pos_to_rowcol(self, xs, ys):
        # Cellcentrum ligger en halv cell in från origo, så att hela världen
        # ryms i [0, extent). Axialformeln utgår från centrum i origo, därför
        # dras förskjutningen av före konverteringen.
        xs = np.asarray(xs, dtype=np.float64) - 0.5 * self.COL_SPACING
        ys = np.asarray(ys, dtype=np.float64) - 0.5 * self.ROW_SPACING
        if self.torus:
            xs = xs % self.extent_x
            ys = ys % self.extent_y
        R = self.COL_SPACING / math.sqrt(3.0)          # omkretsradie
        qf = (math.sqrt(3.0) / 3.0 * xs - ys / 3.0) / R
        rf = (2.0 / 3.0 * ys) / R
        q, r = self._axial_round(qf, rf)
        # axial -> odd-r offset
        col = q + ((r - (r & 1)) // 2)
        if not self.torus:
            return r, col
        return r % int(self.height), col % int(self.width)

    def cell_of(self, x: float, y: float) -> int:
        """
        Position -> cell-ID, skalär.

        Egen implementation i ren Python i stället för att gå via
        _pos_to_rowcol(). Numpys overhead per anrop dominerar fullständigt för
        skalärer, och den här metoden anropas i storleksordningen hundratals
        gånger per tick i sensing och interaktion.
        """
        W = int(self.width)
        H = int(self.height)
        cw = self.COL_SPACING
        rh = self.ROW_SPACING

        xs = float(x) - 0.5 * cw
        ys = float(y) - 0.5 * rh
        torus = self.rand == "torus"
        if torus:
            xs = xs % (W * cw)
            ys = ys % (H * rh)

        R = cw / _SQRT3
        qf = (_SQRT3 / 3.0 * xs - ys / 3.0) / R
        rf = (2.0 / 3.0 * ys) / R

        yf = -qf - rf
        rx = round(qf)
        ry = round(yf)
        rz = round(rf)
        dx = abs(rx - qf)
        dy = abs(ry - yf)
        dz = abs(rz - rf)
        if dx > dy and dx > dz:
            rx = -ry - rz
        elif dz > dy:
            rz = -rx - ry

        q = int(rx)
        r = int(rz)
        col = q + ((r - (r & 1)) // 2)
        if not torus:
            if 0 <= r < H and 0 <= col < W:
                return int(self.rc_cell[r * W + col])
            return -1
        return (r % H) * W + (col % W)

    def _i_rutan(self, r, c) -> np.ndarray:
        """Cell-ID för rutans platser (r, c); -1 utanför regionen."""
        r = np.asarray(r, dtype=np.int64)
        c = np.asarray(c, dtype=np.int64)
        W, H = int(self.width), int(self.height)
        i_rutan = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        p = np.where(i_rutan, r * W + c, 0)
        return np.where(i_rutan, self.rc_cell[p], -1)

    def _spegla_rc(self, r, c):
        """
        Rad och kolumn speglade in i regionen över randen, cell för cell.

        Rektangeln speglar raden och kolumnen var för sig (`_spegla_index`).
        Sexhörningen speglar i kubkoordinater kring mittcellen, (x, y, z) med
        x + y + z = 0 och regionen max(|x|, |y|, |z|) <= R. Sidan x = R
        speglas med glidspeglingen

            (x, y, z) -> (2R + 1 - x, -z - R - 1, -y - R),

        som avbildar raden x = R + k på raden x = R + 1 - k, cell på cell,
        precis som rektangelns -1 -> 0: randcellen motsvarar randradens cell
        och spegelaxeln går mellan raderna. De andra sidorna får samma
        avbildning med koordinaterna permuterade cykliskt och med ombytt
        tecken. En punkt utanför ett hörn kan behöva två speglingar; den
        koordinat som ligger längst ut speglas först.

        Hörnen är 120° och inte 90°, så speglingarna bildar ingen sluten
        grupp där, som de gör i rektangelns hörn. Hur mycket det ändrar
        fröregnet nära hörnen är mätt i 0339 (`varldens-skala` 5.3).
        """
        r = np.asarray(r, dtype=np.int64)
        c = np.asarray(c, dtype=np.int64)
        R = int(self.radie)
        if R <= 0:
            return (self._spegla_index(r, int(self.height)),
                    self._spegla_index(c, int(self.width)))
        xm, zm = self._mitt_xz
        if r.size <= _SPEGLA_SMA:
            return self._spegla_rc_sma(r, c, R, int(xm), int(zm))
        x = c - ((r - (r & 1)) // 2) - xm
        z = r - zm
        v = [x, -x - z, z]
        for _ in range(256):
            a = np.stack([np.abs(v[0]), np.abs(v[1]), np.abs(v[2])])
            k = np.argmax(a, axis=0)
            ute = a.max(axis=0) > R
            if not ute.any():
                break
            for kk in range(3):
                ia, ib, ic = kk, (kk + 1) % 3, (kk + 2) % 3
                A, B, C = v[ia], v[ib], v[ic]
                pos = ute & (k == kk) & (A > 0)
                neg = ute & (k == kk) & (A < 0)
                v[ia] = np.where(pos, 2 * R + 1 - A, np.where(neg, -2 * R - 1 - A, A))
                v[ib] = np.where(pos, -C - R - 1, np.where(neg, -C + R + 1, B))
                v[ic] = np.where(pos, -B - R, np.where(neg, -B + R, C))
        else:
            raise RuntimeError("_spegla_rc: speglingen konvergerade inte")
        z2 = v[2] + zm
        r2 = z2
        c2 = v[0] + xm + ((r2 - (r2 & 1)) // 2)
        return r2, c2

    @staticmethod
    def _spegla_rc_sma(r, c, R: int, xm: int, zm: int):
        """
        `_spegla_rc` element för element i ren Python, för få punkter (0388).
        Samma heltalsräkning: den koordinat som ligger längst ut speglas
        först (den första vid lika, som `argmax`), en spegling per varv, och
        varje element för sig, som i arrayvägen. Numpys omkostnad per varv
        dominerade för de få punkter utanför regionen som vägkostnaden och
        temperaturen slår upp.
        """
        rr = r.ravel().tolist()
        cc = c.ravel().tolist()
        ut_r = []
        ut_c = []
        for ri, ci in zip(rr, cc):
            x = ci - ((ri - (ri & 1)) // 2) - xm
            z = ri - zm
            v0, v1, v2 = x, -x - z, z
            for _ in range(256):
                a0, a1, a2 = abs(v0), abs(v1), abs(v2)
                if a0 >= a1 and a0 >= a2:
                    k, m = 0, a0
                elif a1 >= a2:
                    k, m = 1, a1
                else:
                    k, m = 2, a2
                if m <= R:
                    break
                # (A, B, C) = (v[k], v[k+1], v[k+2]) cykliskt
                if k == 0:
                    A, B, C = v0, v1, v2
                elif k == 1:
                    A, B, C = v1, v2, v0
                else:
                    A, B, C = v2, v0, v1
                if A > 0:
                    A2, B2, C2 = 2 * R + 1 - A, -C - R - 1, -B - R
                else:
                    A2, B2, C2 = -2 * R - 1 - A, -C + R + 1, -B + R
                if k == 0:
                    v0, v1, v2 = A2, B2, C2
                elif k == 1:
                    v1, v2, v0 = A2, B2, C2
                else:
                    v2, v0, v1 = A2, B2, C2
            else:
                raise RuntimeError("_spegla_rc: speglingen konvergerade inte")
            r2 = v2 + zm
            ut_r.append(r2)
            ut_c.append(v0 + xm + ((r2 - (r2 & 1)) // 2))
        return (np.asarray(ut_r, dtype=np.int64).reshape(r.shape),
                np.asarray(ut_c, dtype=np.int64).reshape(r.shape))

    @staticmethod
    def _spegla_index(i, n: int):
        """
        Rad- eller kolumnindex speglat in i 0..n-1 över regionens kant:
        −1 blir 0, −2 blir 1, n blir n − 1, och så vidare (triangelvåg för
        långa avstånd). Cellen utanför motsvarar exakt en cell innanför, på
        samma avstånd från kanten.
        """
        m = np.mod(i, 2 * n)
        return np.where(m < n, m, 2 * n - 1 - m)

    def cell_of_many_spegel(self, xs, ys) -> np.ndarray:
        """
        Som `cell_of_many`, men en punkt utanför den öppna regionen ger sin
        spegelcell över randen i stället för −1 (`_spegla_index`). Det är vad
        ett djur ser bortom randen: omlandet är statistiskt likt randbandet
        (varldens-skala 5.3 punkt 5). Punkterna ändras inte. På torusen är
        den `cell_of_many`.
        """
        if self.torus:
            return self.cell_of_many(xs, ys)
        # I en numbakärna (0400, prestanda, bitlik med numpyvägen nedan):
        # punkterna görs om till float64 först, som `_pos_to_rowcol` gör.
        xa = np.asarray(xs, dtype=np.float64)
        ya = np.asarray(ys, dtype=np.float64)
        if xa.shape != ya.shape:
            xa, ya = np.broadcast_arrays(xa, ya)
        xm, zm = self._mitt_xz
        ut = celler_spegel_kernel(
            np.ascontiguousarray(xa).ravel(), np.ascontiguousarray(ya).ravel(),
            float(self.COL_SPACING), float(self.ROW_SPACING), int(self.width),
            int(self.height), self.rc_cell, int(self.radie), int(xm), int(zm))
        return ut.reshape(xa.shape)

    def _cell_of_many_spegel_numpy(self, xs, ys) -> np.ndarray:
        """Numpyvägen för `cell_of_many_spegel`: semantiken som kärnan följer."""
        r, c = self._pos_to_rowcol(xs, ys)
        # Speglingen är identiteten för en cell i regionen (uppmätt för alla
        # celler i `oppen6` och `oppen6-256`: `rc_cell ≥ 0` precis där
        # `_spegla_rc` inte flyttar cellen), och den räknas element för
        # element. Bara punkterna utanför behöver den (0387).
        cell = np.asarray(self._i_rutan(r, c))
        ute = cell < 0
        if ute.any():
            if cell.ndim == 0:
                r, c = self._spegla_rc(r, c)
                cell = np.asarray(self._i_rutan(r, c))
            else:
                r2, c2 = self._spegla_rc(r[ute], c[ute])
                cell[ute] = self._i_rutan(r2, c2)
        return cell.astype(np.int32, copy=False)

    def cell_of_spegel(self, x: float, y: float) -> int:
        """
        `cell_of_many_spegel` för en punkt. En punkt i regionen tas med
        `cell_of` i ren Python, som räknar samma tal som `_pos_to_rowcol`
        (samma uttryck och samma avrundning till jämnt); bara en punkt
        utanför går vägen över arrayerna och speglingen (0387).
        """
        if self.torus:
            return int(self.cell_of(x, y))
        c = self.cell_of(x, y)
        if c >= 0:
            return c
        return int(self.cell_of_many_spegel(np.asarray([float(x)]), np.asarray([float(y)]))[0])

    def cell_of_many_speglad(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """
        Cellen där en slumpvis spridd punkt landar. På torusen viks punkten
        runt (`xs` och `ys` ändras på plats). På den öppna regionen speglas
        den in, varldens-skala 5.3 punkt 5: ett frö som landar utanför
        motsvarar ett frö från omlandets spegelvända plantor som landar
        innanför.

        Speglingen görs på **cellen** och inte på punkten. Punkten får sin
        cell i det obegränsade rutnätet, och cellen speglas
        över randen (`_spegla_rc`). Varje cell utanför motsvarar då exakt
        en cell innanför, och ett jämnt bestånd får samma fröregn vid randen
        som inne i regionen. Att spegla punkten i en rektangel gav uppmätt
        1,14 frön per moder i vänsterkantens udda rader och 0,71 i
        högerkantens, mot 1,00 inne i regionen, eftersom varannan rad är
        förskjuten en halv cell och raderna möts i sicksack.
        """
        if self.torus:
            self.wrap_pos_inplace(xs, ys)
            return self.cell_of_many(xs, ys)
        # Samma räkning som `cell_of_many_spegel`, som speglar bara punkterna
        # utanför regionen (0387). Fröregnet speglade alla frön, och det tog
        # 4,8 av spridningens 11,6 sekunder (0389).
        return self.cell_of_many_spegel(xs, ys)

    def cell_of_many(self, xs: object, ys: object) -> np.ndarray:
        r, c = self._pos_to_rowcol(xs, ys)
        if not self.torus:
            return self._i_rutan(r, c).astype(np.int32, copy=False)
        cells = r * np.int64(self.width) + c
        return cells.astype(np.int32, copy=False)

    def rowcol_of(self, cell: int) -> tuple[int, int]:
        w = int(self.width)
        cell = int(cell)
        if self.torus:
            cell = cell % int(self.n_cells)
        elif not 0 <= cell < int(self.n_cells):
            raise ValueError(f"rowcol_of: cell {cell} ligger inte i regionen")
        else:
            return int(self.cell_row[cell]), int(self.cell_col[cell])
        return divmod(cell, w)

    def cell_from_rowcol(self, row: int, col: int) -> int:
        w = int(self.width)
        if not self.torus:
            return int(self._i_rutan(int(row), int(col)))
        return (int(row) % int(self.height)) * w + (int(col) % w)

    # -- topologi ----------------------------------------------------------

    def neighbors(self, cell: int) -> tuple[int, ...]:
        c = int(cell) % int(self.n_cells) if self.torus else int(cell)
        return tuple(int(v) for v in self.neighbor_idx[c])

    def _cube(self, cell: int):
        r, c = self.rowcol_of(cell)
        x = c - ((r - (r & 1)) // 2)
        z = r
        return x, -x - z, z

    def distance(self, cell_a: int, cell_b: int) -> int:
        """
        Hexavstånd. På torusen prövas de nio translationskandidaterna som
        genereras av världens wrap: W kolumner ger kubvektorn (W, -W, 0), och
        H rader ger (-H/2, -H/2, H) eftersom radoffseten förskjuter x med H/2
        över ett helt varv. Att H är jämnt är vad som gör det heltaligt. Den
        öppna regionen har bara den direkta vägen.
        """
        W = int(self.width)
        H = int(self.height)
        ax, ay, az = self._cube(cell_a)
        bx, by, bz = self._cube(cell_b)
        dx0, dy0, dz0 = bx - ax, by - ay, bz - az
        if not self.torus:
            return int((abs(dx0) + abs(dy0) + abs(dz0)) // 2)

        best = None
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                dx = dx0 + i * W + j * (-(H // 2))
                dz = dz0 + j * H
                dy = -dx - dz
                d = (abs(dx) + abs(dy) + abs(dz)) // 2
                if best is None or d < best:
                    best = d
        return int(best)

    def distance_pos(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Euklidiskt avstånd i kontinuerligt rum; på torusen kortaste vägen."""
        dx, dy = self.torus_delta_pos(x1, y1, x2, y2)
        return math.hypot(dx, dy)

    def distance2_pos(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Kvadrerat avstånd i kontinuerligt rum. Undviker roten i heta vägar."""
        dx, dy = self.torus_delta_pos(x1, y1, x2, y2)
        return dx * dx + dy * dy

    def _bfs_within(self, cell: int, r: int) -> list[int]:
        """
        Bredden-först-sökning i grannmatrisen. Definitionen av ordningen.

        På den öppna regionen går sökningen bara genom regionens celler:
        randcellerna har inga rader i grannmatrisen och är inte livsmiljö.
        """
        n = int(self.n_cells)
        start = int(cell) % n if self.torus else int(cell)
        seen = {start}
        frontier = [start]
        out = [start]
        for _ in range(int(r)):
            nxt = []
            for c in frontier:
                for nb in self.neighbor_idx[c]:
                    nb = int(nb)
                    if nb >= n:
                        continue
                    if nb not in seen:
                        seen.add(nb)
                        nxt.append(nb)
                        out.append(nb)
            frontier = nxt
            if not frontier:
                break
        return out

    def _within_offsets(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Grannskapet som axialoffset `(dq, dr)`, i bredden-först-ordning.

        Grannrelationen är translationsinvariant i axialrum: samma sekvens av
        offset gäller från varje cell, oavsett radparitet och oavsett var i
        torusen cellen ligger. Det är verifierat mot `_bfs_within()` i
        invariantsviten. Därför räcker det att köra sökningen en gång per
        radie och sedan lägga till offseten till vilken cell som helst.

        Poängen är att uppslaget slutar vara en Python-sökning med mängd och
        frontier. `cells_within()` anropades en gång per betande djur och tick
        och kostade 21 mikrosekunder av betningens 106.
        """
        rr = int(r)
        cached = self._within_cache.get(rr)
        if cached is not None:
            return cached

        if not self.torus:
            # Utan wrap och utan rand i vägen: sökningen görs direkt i
            # axialrummet, med grannarna i grannmatrisens ordning (väst, öst,
            # nordväst, nordost, sydväst, sydost). Ordningen blir densamma som
            # torusens så länge torusens sökning inte når runt världen.
            steg = ((-1, 0), (1, 0), (0, -1), (1, -1), (-1, 1), (0, 1))
            seen = {(0, 0)}
            frontier = [(0, 0)]
            dq_l = [0]
            dr_l = [0]
            for _ in range(rr):
                nxt = []
                for q0, r0 in frontier:
                    for sq, sr in steg:
                        p = (q0 + sq, r0 + sr)
                        if p not in seen:
                            seen.add(p)
                            nxt.append(p)
                            dq_l.append(p[0])
                            dr_l.append(p[1])
                frontier = nxt
            cached = (
                np.asarray(dq_l, dtype=np.int64),
                np.asarray(dr_l, dtype=np.int64),
            )
            self._within_cache[rr] = cached
            return cached

        W = int(self.width)
        H = int(self.height)
        # Startcell mitt i världen, så att sökningen inte råkar wrappa i
        # närheten av sömmen medan offseten härleds.
        c0 = (H // 2) * W + (W // 2)
        r0 = c0 // W
        q0 = (c0 % W) - ((r0 - (r0 & 1)) // 2)

        dq_l: list[int] = []
        dr_l: list[int] = []
        for cell in self._bfs_within(c0, rr):
            row = cell // W
            col = cell % W
            dq_l.append(col - ((row - (row & 1)) // 2) - q0)
            dr_l.append(row - r0)
        cached = (
            np.asarray(dq_l, dtype=np.int64),
            np.asarray(dr_l, dtype=np.int64),
        )
        self._within_cache[rr] = cached
        return cached

    def cells_in_rect(self, cx: float, cy: float, hw: float, hh: float,
                      step: float = 0.5) -> np.ndarray:
        """
        Cellerna inom en rektangel i kontinuerligt rum, centrerad i (cx, cy).

        Rektangeln får wrappa på torusen; punkterna viks av `cell_of_many`.
        På den öppna regionen faller punkter utanför regionen bort. Rutnätet
        samplas med `step` cellbredder, alltså tätare än en cell, så inget
        hål uppstår mellan sampelpunkterna. Approximationen ligger i kanten:
        en cell som bara nuddas kan missas, vilket är ofarligt för en viewer
        som ändå har marginal utanför fönstret.

        Geometrin bor här och inte hos viewern, så en hexövergång ändrar
        utsnittsberäkningen på ett ställe.
        """
        st = max(0.05, float(step))
        nx = max(1, int(2.0 * float(hw) / st) + 1)
        ny = max(1, int(2.0 * float(hh) / st) + 1)
        xs = np.linspace(cx - hw, cx + hw, nx)
        ys = np.linspace(cy - hh, cy + hh, ny)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        cells = np.unique(np.asarray(self.cell_of_many(gx.ravel(), gy.ravel()),
                                     dtype=np.int64))
        if not self.torus:
            cells = cells[cells >= 0]
        return cells

    def cells_in_circle(self, cx: float, cy: float, r: float) -> np.ndarray:
        """
        Cellerna vars centrum ligger inom radien `r` från (cx, cy), kortaste
        vägen kring torusen. Samplas som `cells_in_rect` och sållas sedan på
        centrums avstånd.
        """
        c = self.cells_in_rect(cx, cy, r, r)
        dx = np.asarray(self.cell_center_x)[c] - cx
        dy = np.asarray(self.cell_center_y)[c] - cy
        if self.torus:
            ex, ey = float(self.extent_x), float(self.extent_y)
            dx = (dx + 0.5 * ex) % ex - 0.5 * ex
            dy = (dy + 0.5 * ey) % ey - 0.5 * ey
        return c[dx * dx + dy * dy <= float(r) * float(r)]

    def cells_within_many(self, cells: object, r: int, spegel: bool = False) -> np.ndarray:
        """
        Grannskapen kring många celler på en gång.

        `cells` med form `(n,)` ger `(n, K)` med samma cellordning per rad som
        `cells_within()`. Skalär `cells` ger `(K,)`.

        På den öppna regionen är en plats utanför regionen `-1`, så att formen
        består. **Anroparen måste sålla bort dem**: ett negativt index läser
        tyst den sista cellen i en numpyarray. Med `spegel` ges i stället
        spegelcellen över randen (`_spegla_index`), som för synen.

        Det är den vektoriserade formen av samma topologi — inte en annan
        geometri. Geometrin bor fortfarande bara här.
        """
        rr = int(r)
        c = np.asarray(cells, dtype=np.int64)
        scalar = c.ndim == 0
        c = np.atleast_1d(c)
        if self.torus:
            c = c % np.int64(self.n_cells)
        if rr < 0:
            out = np.zeros((c.size, 0), dtype=np.int32)
            return out[0] if scalar else out

        dq, dr = self._within_offsets(rr)
        W = np.int64(self.width)
        H = np.int64(self.height)

        row = self.cell_row[c].astype(np.int64)
        col = self.cell_col[c].astype(np.int64)
        q = col - ((row - (row & 1)) // 2)

        # Raden får inte wrappas före kolumnomvandlingen. Axialrummet är inte
        # globalt konsistent på torus i radled: varje rad förskjuter kolumnen
        # med en halv, så ett varv runt världen förskjuter den med H/2. Wrappas
        # raden först försvinner den förskjutningen och grannskapet hamnar fel
        # vid sömmen — osynligt när (H/2) % W == 0, vilket 64x256 råkar uppfylla.
        row2 = row[:, None] + dr[None, :]
        q2 = q[:, None] + dq[None, :]
        if not self.torus:
            if spegel and GRANNSKAP_I_KARNA:
                xm, zm = self._mitt_xz
                out, fel = grannskap_spegel_kernel(
                    row, col, np.ascontiguousarray(dq, dtype=np.int64),
                    np.ascontiguousarray(dr, dtype=np.int64),
                    int(self.width), int(self.height), self.rc_cell,
                    int(self.radie), int(xm), int(zm))
                if fel:
                    raise RuntimeError("_spegla_rc: speglingen konvergerade inte")
                return out[0] if scalar else out
            col2 = q2 + ((row2 - (row2 & 1)) // 2)
            if spegel:
                r3, c3 = self._spegla_rc(row2, col2)
                out = self._i_rutan(r3, c3).astype(np.int32, copy=False)
                return out[0] if scalar else out
            out = self._i_rutan(row2, col2).astype(np.int32, copy=False)
            return out[0] if scalar else out
        c2 = (q2 + ((row2 - (row2 & 1)) // 2)) % W
        out = ((row2 % H) * W + c2).astype(np.int32, copy=False)
        return out[0] if scalar else out

    def cells_within(self, cell: int, r: int) -> tuple[int, ...]:
        """
        Alla celler inom topologiskt avstånd <= r. Ger 1, 7, 19, 37 … celler
        och är korrekt på torus utan specialfall vid sömmarna. På den öppna
        regionen klipps grannskapet vid randen, i samma ordning.

        Byggs numera ur den cachade offsettabellen i stället för en sökning per
        anrop. Ordningen är oförändrad: tabellen härleds ur `_bfs_within()`.
        """
        rr = int(r)
        if rr < 0:
            return ()
        dq, dr = self._within_offsets(rr)
        key = ("py", rr)
        pairs = self._within_cache.get(key)
        if pairs is None:
            pairs = list(zip(dq.tolist(), dr.tolist()))
            self._within_cache[key] = pairs

        W = int(self.width)
        H = int(self.height)
        if not self.torus:
            c = int(cell)
            row = int(self.cell_row[c])
            q = int(self.cell_col[c]) - ((row - (row & 1)) // 2)
            rc = self.rc_cell
            out = []
            for ddq, ddr in pairs:
                row2 = row + ddr
                col2 = q + ddq + ((row2 - (row2 & 1)) // 2)
                if 0 <= row2 < H and 0 <= col2 < W:
                    i = int(rc[row2 * W + col2])
                    if i >= 0:
                        out.append(i)
            return tuple(out)
        c = int(cell) % int(self.n_cells)
        row = c // W
        q = (c % W) - ((row - (row & 1)) // 2)
        out = []
        for ddq, ddr in pairs:
            row2 = row + ddr
            out.append((row2 % H) * W + ((q + ddq + ((row2 - (row2 & 1)) // 2)) % W))
        return tuple(out)
