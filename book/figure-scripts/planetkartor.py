# Planetens kartor för figurerna 13-1 och 14-11: skorpans höjd och klimatet för
# en region på varje plats, ur `planetkarta.py` (0526), för scenariots frö.
# Kartorna ritas i Mollweides ytriktiga projektion med 0° Ö i mitten.
#
# Platserna:
#   regionen     oppen6, 30,0° N 8,5° Ö (scenariot);
#   kust, inland, inre   de tre provplatserna för skorpan och erosionsförsöket
#                (P10, 0330–0331; `runs/oppen-vatten/skorpa.py`, `runs/erosion/`),
#                56, 284 och 947 km från kusten (geologin 2.2);
#   tropik, hav, syd     de tre platserna i 0525 (`rapporter/2026-12-09-
#                klimatet-pa-fyra-platser.md`).

from __future__ import annotations

import numpy as np

import stil  # noqa: F401  (projektets rot på sökvägen)
import planetkarta
from scenario import Scenario

SCENARIO = stil.ROT / "scenarios" / "oppen6.yaml"

REGIONEN = ("the region", 30.0, 8.5)
PROVPLATSER = [("coast", -40.25, 73.75), ("inland", -44.75, -65.25), ("interior", -46.75, 89.75)]
KLIMATPLATSER = [("tropics", 2.8, 355.4), ("ocean side", 41.5, 275.6), ("south", -41.5, 292.5)]


def terrang():
    return Scenario.load(str(SCENARIO)).terrain


def hojd(rader: int = 512):
    """(lat, lon −180..180, höjd m) med kolumnerna i stigande longitud från −180°."""
    lat, lon, z = planetkarta.hojdkarta(terrang(), rader)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    o = np.argsort(lon)
    return lat, lon[o], z[:, o]


def klimat(lat, lon):
    """Årsregn (mm) och årsmedel vid havsnivå (°C) i punkterna lat × lon."""
    k = planetkarta.klimatkarta(terrang())
    regn = planetkarta.till_rutnat(k["regn_mm_ar"], k["lat"], k["lon"], lat, lon % 360.0)
    t = planetkarta.till_rutnat(k["t_hav_c"], k["lat"], k["lon"], lat, lon % 360.0)
    return regn, t


def karta(ax):
    """Mollweide-axlar utan rutnätets text, med en tunn ram."""
    ax.grid(True, color="#FFFFFF", linewidth=0.3, alpha=0.6)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
        s.set_edgecolor(stil.TEXT2)


def xy(lat, lon):
    """Grader → Mollweide-axlarnas radianer, longituden i −180..180."""
    lo = ((lon + 180.0) % 360.0) - 180.0
    return np.radians(lo), np.radians(lat)


def kust(ax, lat, lon, z):
    LO, LA = np.meshgrid(np.radians(lon), np.radians(lat))
    ax.contour(LO, LA, z, levels=[0.0], colors=[stil.TEXT2], linewidths=0.35)


def plats(ax, namn, lat, lon, fylld=False, dx=4, dy=3, ha="left"):
    x, y = xy(lat, lon)
    ax.plot([x], [y], marker="o", ms=3.6, mfc=stil.KALLA if fylld else "white",
            mec=stil.KALLA, mew=0.7, zorder=5)
    ax.annotate(namn, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3,
                color=stil.TEXT, ha=ha, va="bottom", zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
