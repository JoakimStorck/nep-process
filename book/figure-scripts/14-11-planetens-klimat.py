# Figur 14-11: planetens klimat för frö 1, så som en region på platsen skulle
# få det. (a) Årsregnet före orografin, (b) årsmedeltemperaturen på ytans höjd.
# Talen är `klimat_planet.klimat_for_plats` i var och en av GCM:ens T21-noder
# (ExoPlaSim, rättad mot CRU CL 2.0; `planetkarta.klimatkarta`), linjärt
# mellan noderna, och temperaturen sänkt med 6,5 °C/km till skorpans höjd.
# Över havet visas inga tal: rättelsen är anpassad på land. Platserna är
# regionen och de tre andra platserna i 0525.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

import stil
import planetkartor as pk

plt.rcParams["savefig.dpi"] = 300

lat, lon, z = pk.hojd(360)
regn, t_hav = pk.klimat(lat, lon)
t = t_hav - 6.5e-3 * np.maximum(z, 0.0)
land = z > 0.0
w = np.cos(np.radians(lat))[:, None] * np.ones_like(z)
print(f"land: regn median {np.median(regn[land]):.0f} mm, "
      f"{np.percentile(regn[land], 5):.0f}–{np.percentile(regn[land], 95):.0f} (p5–p95); "
      f"temperatur ytviktat medel {float((w * t)[land].sum() / w[land].sum()):.1f} °C, "
      f"{t[land].min():.1f}..{t[land].max():.1f}")
for namn, la, lo in [pk.REGIONEN] + pk.KLIMATPLATSER:
    i = int(np.argmin(np.abs(lat - la)))
    j = int(np.argmin(np.abs(((lon - lo + 180) % 360) - 180)))
    print(f"  {namn}: regn {regn[i, j]:.0f} mm, T {t[i, j]:.1f} °C, höjd {z[i, j]:.0f} m")

regn_cmap = LinearSegmentedColormap.from_list("regn", ["#F1F5F9", "#9EBFDB", "#3E79B0", "#163E6E"])
temp_cmap = LinearSegmentedColormap.from_list(
    "temp", [(0.0, "#24508F"), (0.5, "#DADADA"), (1.0, "#A3341E")])
HAV = "#ECECEC"

fig = plt.figure(figsize=(stil.BRED, 62 * stil.MM))
LO, LA = np.meshgrid(np.radians(lon), np.radians(lat))
paneler = [
    ("a", np.ma.masked_where(~land, regn), regn_cmap, LogNorm(vmin=100, vmax=3000),
     [100, 300, 1000, 3000], ["100", "300", "1 000", "3 000"], "rain, millimetres a year"),
    ("b", np.ma.masked_where(~land, t), temp_cmap, TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30),
     [-30, -15, 0, 15, 30], ["−30", "−15", "0", "15", "30"], "mean temperature, °C"),
]
for k, (bok, data, cmap, norm, ticks, tl, etikett) in enumerate(paneler):
    x0 = 0.0 + 0.5 * k
    ax = fig.add_axes([x0 + 0.005, 0.2, 0.49, 0.78], projection="mollweide")
    ax.set_facecolor(HAV)
    m = ax.pcolormesh(LO, LA, data, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    pk.kust(ax, lat, lon, z)
    pk.karta(ax)
    ax.grid(True, color="#FFFFFF", linewidth=0.25, alpha=0.8)
    pk.plats(ax, "region", *pk.REGIONEN[1:], fylld=True, dx=4, dy=2)
    for namn, la, lo in pk.KLIMATPLATSER:
        pk.plats(ax, namn, la, lo, dx=-4, dy=2, ha="right")
    stil.panelbokstav(ax, bok)
    cax = fig.add_axes([x0 + 0.13, 0.1, 0.24, 0.035])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.set_ticklabels(tl)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2, width=0.4)
    cb.set_label(etikett, labelpad=2)
stil.spara(fig, "14-11")
