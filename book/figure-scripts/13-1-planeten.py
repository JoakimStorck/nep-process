# Figur 13-1: planeten för frö 1, skorpans höjd i Mollweides ytriktiga
# projektion, med regionen och de tre provplatserna för skorpan och
# erosionsförsöket. Höjden är `terrain.skorpans_hojd` i 512 × 1 024 rutor
# (planetkarta.hojdkarta); det fraktala fältet ger meter på den skalan och
# syns inte. Färgen divergerar kring havsnivån: blått under, ockra över.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import stil
import planetkartor as pk

plt.rcParams["savefig.dpi"] = 300

lat, lon, z = pk.hojd(512)
w = np.cos(np.radians(lat))[:, None] * np.ones_like(z)
land = float((w * (z > 0)).sum() / w.sum())
print(f"land {100 * land:.1f} %, {z.min():.0f}..{z.max():.0f} m")

hav = ["#17365C", "#3E6E9E", "#A9C6DE"]
torr = ["#E9E2CF", "#C9A86A", "#7A5530"]
cmap = LinearSegmentedColormap.from_list("hojd", list(zip(
    [0.0, 0.35, 0.499, 0.501, 0.75, 1.0], hav + torr)))
norm = TwoSlopeNorm(vmin=-7000.0, vcenter=0.0, vmax=5000.0)

fig = plt.figure(figsize=(stil.BRED, 98 * stil.MM))
ax = fig.add_axes([0.0, 0.08, 1.0, 0.9], projection="mollweide")
LO, LA = np.meshgrid(np.radians(lon), np.radians(lat))
m = ax.pcolormesh(LO, LA, z, cmap=cmap, norm=norm, shading="auto", rasterized=True)
pk.kust(ax, lat, lon, z)
pk.karta(ax)
pk.plats(ax, "the region, 30° N", *pk.REGIONEN[1:], fylld=True, dx=5, dy=3)
for namn, la, lo in pk.PROVPLATSER:
    pk.plats(ax, namn, la, lo, dx=4, dy=3)

cax = fig.add_axes([0.3, 0.05, 0.4, 0.022])
cb = fig.colorbar(m, cax=cax, orientation="horizontal")
cb.set_ticks([-6000, -4000, -2000, 0, 2000, 4000])
cb.set_ticklabels(["−6", "−4", "−2", "0", "2", "4"])
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(length=2, width=0.4)
cb.set_label("height above sea level, kilometres", labelpad=2)
stil.spara(fig, "13-1")
