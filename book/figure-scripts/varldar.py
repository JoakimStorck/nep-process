# Världen utan terräng, för figurerna som läser årstidens tal ur världens
# egna metoder (`_update_temperature`, `_rain_now`). Objektet skapas utan
# __init__, så att varken terräng eller dränering byggs; utan dränering är
# orografin 1, alltså regnet före höjdens lyft, och läget är havsnivån.
# Medel, amplitud och eftersläpning sätts ur klimat som världen sätter dem
# när den skapas. Läses av 14-3, 14-10 och 15-12. `planetens(lat, lon)` ger
# planetens klimat på en plats för oppen6:s frö (0522–0524), som 14-10 läser.
#
# `klimatfaktor` är nedbrytningens klimat, f(T) · f(W), ur världens metod
# `_nedbrytningens_klimat` på ett objekt som bara har de fält metoden läser:
# cellernas temperatur, markvattnet, cellernas TAW (`taw_mm`, per cell sedan
# 0494) och ett hav utan celler. W är andelen av TAW, så kapacitetens storlek
# påverkar inte faktorn. Läses av 16-4 och 19-10 (röterisken skalas som
# nedbrytningen, Population._rot_klimat).

from types import SimpleNamespace

import numpy as np

import klimat
from world import World, WorldParams, DYGN


def varld(lat: float, **over) -> World:
    """`over` är WorldParams-fält, till exempel planetens klimat på en plats
    (`klimat_planet.klimat_for_plats`), som världen då läser i stället för
    förvalen: regnet, regndagarna, fuktigheten, temperaturen per månad och
    kontinentaliteten."""
    w = World.__new__(World)
    w.WP = WorldParams(latitud=lat, **over)
    w.drainage = None
    w._oro = None
    k = w.WP.kontinentalitet
    w.T_mean = float(klimat.arsmedeltemperatur(lat, k))
    w.T_amp = float(klimat.arsamplitud(lat, k)) * klimat.halvklotstecken(lat)
    w.season_lag = float(klimat.faseftersläpning(lat, k))
    w.t = 0.0
    return w


def modelltid(dag: float) -> float:
    """Kalenderdag → modellens tid i månader, t = 0 vid vårdagjämningen."""
    return ((dag - klimat._VARDAGJAMNING_J) % 365.0) / 365.0 * 12.0


def et0_och_regn_per_manad(lat: float, **over):
    """ET₀ och regn i mm per kalendermånad, ur dygnsvärden mitt på dygnet."""
    w = varld(lat, **over)
    et0 = np.zeros(12)
    regn = np.zeros(12)
    for dag in range(365):
        w.t = modelltid(dag + 0.5)
        w._update_temperature()
        m = min(11, int(dag / 365.0 * 12.0))
        et0[m] += w.et0_mm_dygn
        regn[m] += w._rain_now() * DYGN        # mm per månad → mm per dygn
    return et0, regn


def klimatfaktor(T, W):
    """f(T) · f(W) per punkt, ur världens metod."""
    T = np.asarray(T, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    n = T.size
    WP = WorldParams()
    taw = np.full(n, float(WP.soil_capacity))
    w = SimpleNamespace(
        WP=WP,
        temperature_of_cells=lambda c: T[c],
        taw_mm=taw,
        soil_water=W * taw,
        water=np.zeros(n, dtype=np.float32),
        drainage=SimpleNamespace(sea=np.zeros(n, dtype=bool)),
    )
    return World._nedbrytningens_klimat(w, np.arange(n))


def planetens(lat: float, lon: float) -> dict:
    """Planetens klimat på platsen, för frö 1 (scenarierna oppen6), som
    WorldParams-fält."""
    import klimat_planet
    from scenario import Scenario
    from stil import ROT
    tp = Scenario.load(str(ROT / "scenarios" / "oppen6.yaml")).terrain
    return klimat_planet.klimat_for_plats(tp, lat, lon)
