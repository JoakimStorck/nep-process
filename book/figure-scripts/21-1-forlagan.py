# Figur 21-1: djurets förlaga vid 2 kg med sina mått. Modellens storheter i
# modellgrönt (steget, höften, munnen, räckvidden, vapnets massa, fettet och
# fostret), konventionerna i grått (bålens och huvudets proportioner, benets
# segment och vinklar, svansen, öronen, färgen).
#
# Allt räknas och formas av djurets_forlaga.py, samma modul som ritar
# docs/djurets-forlaga.svg och som modellen läser bålens längd och ögats höjd
# ur: kropp() ger måtten, hallning() lederna och huvudets läge, former_*()
# delarnas konturer. Panelerna är förlagans A–D i bokens stil:
#   (a) stående, med bålen, höften (Pontzer 2007) och steget (Heglund &
#       Taylor 1988)
#   (b) betande: munnen når marken på räckvidden; halsen följer av det
#   (c) bålens tvärsnitt: längden följer ramen, omfånget det som finns nu
#   (d) huvudet ovanifrån: munnen (Illius & Gordon 1987) och vapnet
#
# Varje panel har sin egen skala i millimeter per meter och sin skalstock.

import math

from matplotlib.patches import Circle, Ellipse, Polygon

import stil
import djurets_forlaga as F

plt = stil.plt
MM = stil.MM
M = 2.0
FYLL = "#D9D2C5"
BORT = "#BDB3A2"
KANT = stil.KALLA
GRON = stil.MODELL
GRA = stil.TEXT2
FS = 6.0

BREDD_MM, HOJD_MM = 178.0, 112.0
fig = plt.figure(figsize=(BREDD_MM * MM, HOJD_MM * MM))


def panel(x_mm, y_mm, w_mm, h_mm, S, x0, y0):
    """Axlar på (x_mm, y_mm) nerifrån vänster med S mm per meter; (x0, y0) i
    meter är panelens nedre vänstra hörn."""
    ax = fig.add_axes((x_mm / BREDD_MM, y_mm / HOJD_MM, w_mm / BREDD_MM, h_mm / HOJD_MM))
    ax.set_xlim(x0, x0 + w_mm / S)
    ax.set_ylim(y0, y0 + h_mm / S)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def form(f, **kw):
    if f[0] == "poly":
        return Polygon(f[1], closed=True, **kw)
    if f[0] == "cirkel":
        return Circle(f[1], f[2], **kw)
    return Ellipse(f[1], 2 * f[2], 2 * f[3], angle=f[4], **kw)


def rita(ax, former, fyll, z=2.0, lw=0.9):
    """Först konturen av alla delar, sedan fyllningen ovanpå, så att delarna
    flyter ihop till en siluett (som förlagans rita_former)."""
    for f in former:
        ax.add_patch(form(f, fc=KANT, ec=KANT, lw=lw, zorder=z))
    for f in former:
        ax.add_patch(form(f, fc=fyll, ec="none", lw=0, zorder=z + 0.1))


def djur(ax, k, slag):
    p = F.hallning(k, slag)
    sk = 0.10 * k["lam"]
    bort = (F.former_ben([(x - sk, y) for x, y in p["fram"]], p["qf"], p["pf"])
            + F.former_ben([(x + sk, y) for x, y in p["bak"]], p["qb"], p["pb"]))
    rita(ax, bort, BORT, z=1.0)
    huv, oga = F.former_huvud(k, p)
    nara = (F.former_svans(k, p) + F.former_bal(k, p) + F.former_hals(k, p)
            + F.former_ben(p["bak"], p["qb"], p["pb"]) + F.former_ben(p["fram"], p["qf"], p["pf"])
            + huv)
    rita(ax, nara, FYLL, z=2.0)
    ax.add_patch(Circle(oga, max(0.0018, 0.045 * k["L_huv"]), fc=KANT, ec="none", zorder=3))
    return p


def matt(ax, p0, p1, farg, z=6):
    ax.annotate("", p1, p0, zorder=z,
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=farg, shrinkA=0, shrinkB=0,
                                mutation_scale=5))


def text(ax, x, y, s, farg=stil.TEXT, **kw):
    kw.setdefault("fontsize", FS)
    kw.setdefault("linespacing", 1.15)
    stil.etikett(ax, x, y, s, farg=farg, **kw)


def ledare(ax, p0, p1):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=stil.SVAG, lw=0.4, zorder=5)


def skalstock(ax, x, y, cm):
    ax.plot([x, x + cm / 100], [y, y], color=KANT, lw=1.4, solid_capstyle="butt")
    text(ax, x + cm / 200, y + 0.008, f"{cm} cm", ha="center", va="bottom")


def rubrik(ax, bokstav, s):
    ax.text(0.0, 1.0, bokstav, transform=ax.transAxes, fontweight="bold", fontsize=7.5,
            ha="left", va="top", color=stil.TEXT)
    ax.text(0.035, 1.0, s, transform=ax.transAxes, fontsize=6.5, ha="left", va="top",
            color=stil.TEXT)


k = F.kropp(M)
print(f"2 kg: bål {k['L_bal'] * 100:.1f} cm, höft {k['h'] * 100:.1f}, steg {k['lam'] * 100:.1f}, "
      f"hals {k['L_hals'] * 100:.1f}, räckvidd {k['r'] * 100:.1f} cm, mun {k['mun'] * 1000:.1f} mm")

# --- (a) stående --------------------------------------------------------------
S_AB = 150.0
a = panel(0, 46, 108, 60, S_AB, -0.48, -0.075)
rubrik(a, "a", "Standing, 2 kg")
p = djur(a, k, "star")
a.plot([-0.45, 0.24], [0, 0], color=KANT, lw=0.6, zorder=0)
L, Hb = k["L_bal"], k["H"]
yt = p["cy"] + 0.5 * Hb + 0.022
matt(a, (p["cx"] - 0.5 * L, yt), (p["cx"] + 0.5 * L, yt), GRA)
text(a, p["cx"], yt + 0.008, f"trunk {L * 100:.1f} cm, its shape a convention", GRA,
     ha="center", va="bottom")
hx, hy = p["hoft"]
xa = hx - 0.075
matt(a, (xa, 0), (xa, hy), GRON)
a.plot([xa, hx], [hy, hy], color=GRON, lw=0.4, ls=(0, (2, 1.5)), zorder=5)
a.add_patch(Circle((hx, hy), 0.0035, fc=GRON, ec="none", zorder=7))
text(a, xa - 0.01, 0.5 * hy, f"hip height\n{k['h'] * 100:.1f} cm\n(Pontzer)", GRON, ha="right")
ys = -0.03
matt(a, (-k["lam"], ys), (0.0, ys), GRON)
a.plot([0, 0], [ys - 0.006, 0], color=GRON, lw=0.4, ls=(0, (2, 1.5)), zorder=5)
text(a, -0.5 * k["lam"], ys - 0.008, f"stride {k['lam'] * 100:.1f} cm at the preferred trot "
     "(Heglund & Taylor)", GRON, ha="center", va="top")
# konventionerna, med ledare
fram = p["fram"]
led = fram[2]
ledare(a, led, (led[0] + 0.04, led[1] + 0.012))
text(a, led[0] + 0.043, led[1] + 0.012, "three leg segments,\nangles fixed", GRA, ha="left")
svans_spets = (p["cx"] - 0.47 * L - 0.9 * k["svans"], p["cy"] + 0.18 * Hb - 0.30 * k["svans"])
text(a, svans_spets[0] - 0.008, svans_spets[1] + 0.03, "tail", GRA, ha="center", va="bottom")
C, psi = p["C"], p["psi"]
w = (math.cos(psi), math.sin(psi))
nrm = (-w[1], w[0])
ora = (C[0] - 0.30 * k["L_huv"] * w[0] + 0.85 * k["huv_b"] * nrm[0],
       C[1] - 0.30 * k["L_huv"] * w[1] + 0.85 * k["huv_b"] * nrm[1])
ledare(a, ora, (ora[0] - 0.02, ora[1] + 0.02))
text(a, ora[0] - 0.022, ora[1] + 0.022, "ear", GRA, ha="right", va="bottom")
skalstock(a, 0.10, -0.06, 10)

# --- (b) betande ----------------------------------------------------------------
b = panel(110, 46, 68, 60, S_AB, -0.32, -0.075)
rubrik(b, "b", "Grazing: the mouth at the reach")
pb = djur(b, k, "betar")
b.plot([-0.31, 0.12], [0, 0], color=KANT, lw=0.6, zorder=0)
cx = pb["cx"]
yr = -0.022
b.plot([cx, cx], [yr - 0.006, pb["cy"]], color=GRON, lw=0.4, ls=(0, (2, 1.5)), zorder=5)
matt(b, (cx, yr), (cx + k["r"], yr), GRON)
text(b, cx + 0.5 * k["r"], yr - 0.008, f"reach {k['r'] * 100:.1f} cm", GRON, ha="center",
     va="top")
hb_, ne = pb["hb"], pb["ne"]
mitt = (0.5 * (hb_[0] + ne[0]), 0.5 * (hb_[1] + ne[1]))
ledare(b, mitt, (mitt[0] + 0.01, mitt[1] + 0.07))
text(b, mitt[0] + 0.03, mitt[1] + 0.072, f"neck {k['L_hals'] * 100:.1f} cm, just long\nenough "
     "to reach the ground", GRON, ha="right", va="bottom")
text(b, -0.30, 0.255, f"legs bent to {F.KONV['bete_huk']:.1f} of hip height,\n"
     f"head {abs(math.degrees(F.KONV['bete_psi'])):.0f}° down", GRA, ha="left", va="top")
text(b, cx - 0.004, yr - 0.008, "standing\npoint", GRA, ha="right", va="top")

# --- (c) bålens tvärsnitt -----------------------------------------------------
S_C = 150.0
c = panel(0, 0, 108, 42, S_C, -0.07, -0.085)
rubrik(c, "c", "The trunk in cross-section: length from the frame, girth from what it holds")
fall = [
    (F.kropp(M, mager=0.65, fett=0.02), "emaciated", "lean 0.65 of peak"),
    (F.kropp(M, fett=0.04), "lean", "fat 4%"),
    (k, "reference", f"fat {F.REF_FETT * 100:.0f}%"),
    (F.kropp(M, fett=0.25), "fat", "fat 25%"),
    (F.kropp(M, foster=0.3 * M), "pregnant", f"foetus {0.3 * M:.1f} kg"),
]
for i, (kk, namn, rad) in enumerate(fall):
    x, y = 0.0 + i * 0.142, 0.085
    c.add_patch(Ellipse((x, y), kk["W_ref"], kk["H_ref"], fc="none", ec=GRA, lw=0.5,
                        ls=(0, (2, 1.5)), zorder=3))
    dy = 0.5 * (kk["H"] - kk["H_ref"]) if kk["foster"] > 0 else 0.0
    c.add_patch(Ellipse((x, y - dy), kk["W"], kk["H"], fc=FYLL, ec=KANT, lw=0.5, zorder=2))
    text(c, x, 0.005, namn, ha="center", va="top", fontsize=6.5)
    text(c, x, -0.012, rad, GRON, ha="center", va="top")
text(c, -0.065, -0.042, "Dashed: the reference cross-section. A starving animal grows thinner but "
     "not shorter; the foetus swells the belly downwards.", GRA, ha="left", va="top")
skalstock(c, 0.55, 0.15, 10)

# --- (d) huvudet ovanifrån ------------------------------------------------------
S_D = 250.0
d = panel(110, 0, 68, 42, S_D, -0.05, -0.01)
rubrik(d, "d", "The head from above: mouth and weapon")
for pred, y0 in ((0.0, 0.103), (1.0, 0.035)):
    kk = F.kropp(M, predation=pred)
    Lh, hb = kk["L_huv"], kk["huv_b"]
    nos = 0.62 * Lh
    former = [("ellips", (0.0, y0), 0.42 * Lh, 0.5 * hb, 0.0),
              ("poly", [(0.0, y0 + 0.45 * hb), (nos, y0 + 0.5 * kk["mun"]),
                        (nos + 0.015 * Lh, y0), (nos, y0 - 0.5 * kk["mun"]),
                        (0.0, y0 - 0.45 * hb)])]
    rita(d, former, FYLL)
    xm = nos + 0.008
    matt(d, (xm, y0 - 0.5 * kk["mun"]), (xm, y0 + 0.5 * kk["mun"]), GRON)
    vapen = F.VAPEN_ANDEL * pred * (1 - F.REF_FETT) * M * 1000
    text(d, xm + 0.005, y0 + 0.006, f"mouth {kk['mun'] * 1000:.0f} mm\n"
         + (f"weapon {vapen:.0f} g" if pred else "no weapon"), GRON, ha="left", va="bottom")
    text(d, xm + 0.005, y0 - 0.002, f"skull {hb * 100:.1f} cm wide"
         + (",\nwider with the weapon:\na convention" if pred else ""), GRA, ha="left", va="top")
skalstock(d, 0.17, 0.0, 5)

text(a, 0.235, 0.322, "green: quantities of the model", GRON, ha="right", va="top")
text(a, 0.235, 0.307, "grey: conventions of the drawing, its colour among them", GRA,
     ha="right", va="top")
stil.spara(fig, "21-1")
