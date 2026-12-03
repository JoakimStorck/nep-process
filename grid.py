from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar
import math

_SQRT3 = math.sqrt(3.0)

import numpy as np


@dataclass(frozen=True)
class Grid:
    """
    Världens geometri: hexagonal torus.

    Enda plats i systemet där cellform, grannrelationer och kopplingen mellan
    kontinuerlig position och cell-ID är känd. Allt utanför ser bara cell-ID.

    Utöver de topologiska metoderna exponeras förberäknade tabeller som gör
    topologiska pass vektoriserbara utan Python-loop:

        n_cells         antal celler
        neighbor_idx    (n_cells, 6) int32 — grannarnas cell-ID
        neighbor_mask   (n_cells, 6) bool  — vilka grannplatser som är giltiga
        cell_lat        (n_cells,) float32 — normerad latitud i [-1, +1]
        cell_center_x   (n_cells,) float32 — cellcentrums kontinuerliga position
        cell_center_y   (n_cells,) float32

    **Layout.** Spetsig hexagon med radoffset: udda rader förskjutna en halv
    cellbredd åt höger. Alternativet, en romb med axialkoordinater som wrappar
    i q och r var för sig, är topologiskt enklare men skevar den kontinuerliga
    inbäddningen — att gå rakt uppåt och wrappa skulle förflytta en i sidled.
    Eftersom organismer rör sig i kontinuerligt rum vore det en osynlig drift
    utan biologisk motsvarighet.

    **Villkor.** Antalet rader måste vara jämnt. Halvcellsförskjutningen matchar
    annars inte vid sömmen, och radparitet — som grannrelationerna beror på —
    blir inkonsistent över wrap.

    **Skala.** Cellarean är 1, samma som den kvadratiska cellen. Det bevarar
    alla täthetsstorheter: flora per cell, näring per cell, kadaver per cell.
    För radoffset är arean per cell exakt `w * h`, och för spetsig hexagon är
    `h / w = sqrt(3) / 2`. Världen blir därmed inte kvadratisk i kontinuerliga
    enheter även när cellantalet är det.

    **Avstånd.** `distance()` använder kubkoordinater och prövar torusens nio
    translationskandidater. `cells_within()` byggs med bredden-först-sökning i
    grannmatrisen, vilket är korrekt på torus utan specialfall och ger serien
    1, 7, 19, 37 automatiskt. De två valideras mot varandra i tester.
    """

    size: int = 0
    width: int = 0
    height: int = 0

    n_cells: int = field(init=False, repr=False, compare=False)
    neighbor_idx: np.ndarray = field(init=False, repr=False, compare=False)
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
        w = int(self.width) if int(self.width) > 0 else int(self.size)
        h = int(self.height) if int(self.height) > 0 else int(self.size)
        if w <= 0 or h <= 0:
            raise ValueError("Grid kräver size, eller width och height")
        if h % 2 != 0:
            raise ValueError(
                f"Grid kräver jämnt radantal, fick height={h}. "
                "Udda radantal gör halvcellsförskjutningen inkonsistent över sömmen."
            )

        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "size", w if w == h else 0)

        n = w * h
        cells = np.arange(n, dtype=np.int64)
        row = cells // w
        col = cells % w
        odd = (row & 1).astype(np.int64)

        # odd-r offset: udda rader förskjutna åt höger.
        #   jämn rad: NW=(r-1,c-1) NE=(r-1,c) SW=(r+1,c-1) SE=(r+1,c)
        #   udda rad: NW=(r-1,c)   NE=(r-1,c+1) SW=(r+1,c) SE=(r+1,c+1)
        def cid(rr, cc):
            return (rr % h) * w + (cc % w)

        west = cid(row, col - 1)
        east = cid(row, col + 1)
        nw = cid(row - 1, col - 1 + odd)
        ne = cid(row - 1, col + odd)
        sw = cid(row + 1, col - 1 + odd)
        se = cid(row + 1, col + odd)

        neighbor_idx = np.stack((west, east, nw, ne, sw, se), axis=1).astype(np.int32, copy=False)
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

        object.__setattr__(self, "n_cells", int(n))
        object.__setattr__(self, "neighbor_idx", neighbor_idx)
        object.__setattr__(self, "neighbor_mask", neighbor_mask)
        object.__setattr__(self, "cell_lat", lat)
        object.__setattr__(self, "band_lat", band_lat)
        object.__setattr__(self, "cell_center_x", cx)
        object.__setattr__(self, "cell_center_y", cy)
        object.__setattr__(self, "_within_cache", {})

    # -- form och utsträckning -------------------------------------------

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
        return (int(cell) % int(self.n_cells)) // int(self.width)

    def bands_of_cells(self, cells: object) -> np.ndarray:
        """
        Vektoriserad bandindexering. Materialiserar avsiktligt ingen array med
        längd n_cells: bandindex räknas ut ur cell-ID vid behov.
        """
        c = np.asarray(cells, dtype=np.int64) % np.int64(self.n_cells)
        return (c // np.int64(self.width)).astype(np.int32, copy=False)

    def random_position(self, rng) -> tuple[float, float]:
        return (float(rng.uniform(0.0, self.extent_x)),
                float(rng.uniform(0.0, self.extent_y)))

    # -- wrap -------------------------------------------------------------

    def wrap_pos(self, x: float, y: float) -> tuple[float, float]:
        return x % self.extent_x, y % self.extent_y

    def wrap_pos_inplace(self, xs: np.ndarray, ys: np.ndarray) -> None:
        np.mod(xs, np.float32(self.extent_x), out=xs)
        np.mod(ys, np.float32(self.extent_y), out=ys)

    def wrap_cell(self, cell: int) -> int:
        return int(cell) % int(self.n_cells)

    def torus_delta_pos(self, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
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
        xs = (np.asarray(xs, dtype=np.float64) - 0.5 * self.COL_SPACING) % self.extent_x
        ys = (np.asarray(ys, dtype=np.float64) - 0.5 * self.ROW_SPACING) % self.extent_y
        R = self.COL_SPACING / math.sqrt(3.0)          # omkretsradie
        qf = (math.sqrt(3.0) / 3.0 * xs - ys / 3.0) / R
        rf = (2.0 / 3.0 * ys) / R
        q, r = self._axial_round(qf, rf)
        # axial -> odd-r offset
        col = q + ((r - (r & 1)) // 2)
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

        xs = (float(x) - 0.5 * cw) % (W * cw)
        ys = (float(y) - 0.5 * rh) % (H * rh)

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
        return (r % H) * W + (col % W)

    def cell_of_many(self, xs: object, ys: object) -> np.ndarray:
        r, c = self._pos_to_rowcol(xs, ys)
        return (r * np.int64(self.width) + c).astype(np.int32, copy=False)

    def rowcol_of(self, cell: int) -> tuple[int, int]:
        w = int(self.width)
        cell = int(cell) % int(self.n_cells)
        return divmod(cell, w)

    def cell_from_rowcol(self, row: int, col: int) -> int:
        w = int(self.width)
        return (int(row) % int(self.height)) * w + (int(col) % w)

    # -- topologi ----------------------------------------------------------

    def neighbors(self, cell: int) -> tuple[int, ...]:
        return tuple(int(v) for v in self.neighbor_idx[int(cell) % int(self.n_cells)])

    def _cube(self, cell: int):
        r, c = self.rowcol_of(cell)
        x = c - ((r - (r & 1)) // 2)
        z = r
        return x, -x - z, z

    def distance(self, cell_a: int, cell_b: int) -> int:
        """
        Hexavstånd på torus. Prövar de nio translationskandidaterna som
        genereras av världens wrap: W kolumner ger kubvektorn (W, -W, 0), och
        H rader ger (-H/2, -H/2, H) eftersom radoffseten förskjuter x med H/2
        över ett helt varv. Att H är jämnt är vad som gör det heltaligt.
        """
        W = int(self.width)
        H = int(self.height)
        ax, ay, az = self._cube(cell_a)
        bx, by, bz = self._cube(cell_b)
        dx0, dy0, dz0 = bx - ax, by - ay, bz - az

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
        """Euklidiskt avstånd i kontinuerligt rum under toroidal wrap."""
        dx, dy = self.torus_delta_pos(x1, y1, x2, y2)
        return math.hypot(dx, dy)

    def distance2_pos(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Kvadrerat avstånd i kontinuerligt rum. Undviker roten i heta vägar."""
        dx, dy = self.torus_delta_pos(x1, y1, x2, y2)
        return dx * dx + dy * dy

    def _bfs_within(self, cell: int, r: int) -> list[int]:
        """Bredden-först-sökning i grannmatrisen. Definitionen av ordningen."""
        start = int(cell) % int(self.n_cells)
        seen = {start}
        frontier = [start]
        out = [start]
        for _ in range(int(r)):
            nxt = []
            for c in frontier:
                for nb in self.neighbor_idx[c]:
                    nb = int(nb)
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

        Rektangeln får wrappa; punkterna vикas av `cell_of_many`. Rutnätet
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
        cells = self.cell_of_many(gx.ravel(), gy.ravel())
        return np.unique(np.asarray(cells, dtype=np.int64))

    def cells_in_circle(self, cx: float, cy: float, r: float) -> np.ndarray:
        """
        Cellerna vars centrum ligger inom radien `r` från (cx, cy), kortaste
        vägen kring torusen. Samplas som `cells_in_rect` och sållas sedan på
        centrums avstånd.
        """
        c = self.cells_in_rect(cx, cy, r, r)
        ex, ey = float(self.extent_x), float(self.extent_y)
        dx = (np.asarray(self.cell_center_x)[c] - cx + 0.5 * ex) % ex - 0.5 * ex
        dy = (np.asarray(self.cell_center_y)[c] - cy + 0.5 * ey) % ey - 0.5 * ey
        return c[dx * dx + dy * dy <= float(r) * float(r)]

    def cells_within_many(self, cells: object, r: int) -> np.ndarray:
        """
        Grannskapen kring många celler på en gång.

        `cells` med form `(n,)` ger `(n, K)` med samma cellordning per rad som
        `cells_within()`. Skalär `cells` ger `(K,)`.

        Det är den vektoriserade formen av samma topologi — inte en annan
        geometri. Geometrin bor fortfarande bara här.
        """
        rr = int(r)
        c = np.asarray(cells, dtype=np.int64)
        scalar = c.ndim == 0
        c = np.atleast_1d(c) % np.int64(self.n_cells)
        if rr < 0:
            out = np.zeros((c.size, 0), dtype=np.int32)
            return out[0] if scalar else out

        dq, dr = self._within_offsets(rr)
        W = np.int64(self.width)
        H = np.int64(self.height)

        row = c // W
        col = c % W
        q = col - ((row - (row & 1)) // 2)

        # Raden får inte wrappas före kolumnomvandlingen. Axialrummet är inte
        # globalt konsistent på torus i radled: varje rad förskjuter kolumnen
        # med en halv, så ett varv runt världen förskjuter den med H/2. Wrappas
        # raden först försvinner den förskjutningen och grannskapet hamnar fel
        # vid sömmen — osynligt när (H/2) % W == 0, vilket 64x256 råkar uppfylla.
        row2 = row[:, None] + dr[None, :]
        q2 = q[:, None] + dq[None, :]
        c2 = (q2 + ((row2 - (row2 & 1)) // 2)) % W
        out = ((row2 % H) * W + c2).astype(np.int32, copy=False)
        return out[0] if scalar else out

    def cells_within(self, cell: int, r: int) -> tuple[int, ...]:
        """
        Alla celler inom topologiskt avstånd <= r. Ger 1, 7, 19, 37 … celler
        och är korrekt på torus utan specialfall vid sömmarna.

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
        c = int(cell) % int(self.n_cells)
        row = c // W
        q = (c % W) - ((row - (row & 1)) // 2)
        out = []
        for ddq, ddr in pairs:
            row2 = row + ddr
            out.append((row2 % H) * W + ((q + ddq + ((row2 - (row2 & 1)) // 2)) % W))
        return tuple(out)
