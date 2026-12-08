# Figur 21-8: giraffen, elanden och "elaffen" (Seymour & Snelling 2025,
# refs/seymour-2025.txt, omritad). (a) De tre djuren i samma skala med
# hjärtat utmärkt; (b) vänsterkammarens kostnad mot hjärtats höjd, räknad om
# ur artikelns egen modell (avsnitten "Model values for MAP and CO" och
# "Effect of heart elevation on energy expenditure", fig. 2):
#
#   giraffen 651 kg, stående höjd H = 3,88 m, hjärtat 1,94 m över marken
#   blodtrycket vid hjärtat MAP = 214 mmHg; varje meter blodpelare 77 mmHg,
#     så trycket vid huvudet är 214 − 77 · (3,88 − 1,94) = 64,6 mmHg (artikeln: 64)
#   MAP(hjärtats höjd y) = 64,6 + 77 · (H − y)
#   yttre arbetet = MAP · 0,133 J/l per mmHg · CO; CO 18,4 / 41,8 / 71,4 l/min
#   hjärtmuskelns verkningsgrad η = 32 · M^−0,06 %, 22 % vid 651 kg
#   vilometabolismen 1 683 ml O2/min · 0,348 W = 586 W, artikelns tal (dess
#     ekvation 12,41 · M^0,76 ger 1 706 ml/min; konstanten är avrundad)
#   kostnaden = arbetet / η / vilometabolismen
#   elanden 8,9 % = 4,08 · M^0,12 % (Snelling & Seymour 2024, enligt artikeln),
#     mankhöjden 1,53 m och hjärtat omkring 1 m över marken
#   elaffen: elandens kropp och ben, giraffens hals upp till samma höjd: 286 mmHg, 21 %
#   ben kort nog att dricka utan att sära dem: hjärtat 0,24 m lägre, 232 mmHg, 17 %
#
# Ritningen i (a) är schematisk: djurens höjder, hjärtats läge och elandens
# mankhöjd är källans; kroppens, halsens och huvudets former är ritade efter
# ögonmått, inte mätta.

import math

import numpy as np
from matplotlib.patches import Ellipse, Polygon

import stil

M = 651.0
H = 3.88
Y_GIRAFF = 1.94
Y_ELAND = 1.0
MAP_GIRAFF = 214.0
MMHG_PER_M = 77.0
J_PER_L_MMHG = 0.133
ETA = 32.0 * M ** -0.06 / 100.0
VILA_W = 1683.0 * 0.348
CO = (18.4, 41.8, 71.4)
MAP_HUVUD = MAP_GIRAFF - MMHG_PER_M * (H - Y_GIRAFF)


def map_vid(y):
    return MAP_HUVUD + MMHG_PER_M * (H - y)


def kostnad(y, co):
    """Vänsterkammarens andel av vilometabolismen, %."""
    return 100.0 * map_vid(y) * J_PER_L_MMHG * co / 60.0 / ETA / VILA_W


ELAND = 4.08 * M ** 0.12
fall = {
    "giraffe": (Y_GIRAFF, kostnad(Y_GIRAFF, 41.8)),
    "elaffe": (Y_ELAND, kostnad(Y_ELAND, 41.8)),
    "drinking without splaying": (Y_GIRAFF - 0.24, kostnad(Y_GIRAFF - 0.24, 41.8)),
}
print(f"η {ETA * 100:.1f} %, vila {VILA_W:.0f} W, trycket vid huvudet {MAP_HUVUD:.1f} mmHg")
for n, (y, c) in fall.items():
    print(f"  {n}: hjärtat {y:.2f} m, MAP {map_vid(y):.0f} mmHg, {c:.1f} %")
print(f"  eland (allometri): {ELAND:.1f} %")

FYLL = "#D9D2C5"
HJARTA = stil.SERIE3

# Axlarna läggs för hand: djuren i (a) får hela spaltens bredd, diagrammet i
# (b) lämnar plats för etiketterna till vänster och höger.
fig = stil.plt.figure(figsize=(72 * stil.MM, 84 * stil.MM))
a1 = fig.add_axes((-0.01, 0.585, 1.06, 0.415))
a2 = fig.add_axes((0.17, 0.085, 0.70, 0.43))


# --- (a) de tre djuren ------------------------------------------------------

def ellips(ax, c, b, h, vinkel=0.0, z=3):
    ax.add_patch(Ellipse(c, b, h, angle=vinkel, fc=FYLL, ec=stil.KALLA, lw=0.5, zorder=z))


def lem(ax, p0, p1, b0, b1, z=4):
    """En avsmalnande del från p0 till p1, bredd b0 och b1, i meter."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy)
    nx, ny = -dy / n, dx / n
    pts = [(p0[0] + nx * b0 / 2, p0[1] + ny * b0 / 2), (p1[0] + nx * b1 / 2, p1[1] + ny * b1 / 2),
           (p1[0] - nx * b1 / 2, p1[1] - ny * b1 / 2), (p0[0] - nx * b0 / 2, p0[1] - ny * b0 / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=FYLL, ec=stil.KALLA, lw=0.5, zorder=z,
                         joinstyle="round"))


def linje(ax, xs, ys, farg=stil.KALLA, lw=1.4, z=2):
    ax.plot(xs, ys, color=farg, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)


def benpar(ax, x_bak, y_bak, x_fram, y_fram):
    """Fyra ben som i 21-7: de nära svarta, de bortre grå och förskjutna.
    Bakbenet har hasen bakåt, frambenet är rakt."""
    for dx, farg, z in ((0.14, stil.SVAG, 1), (0.0, stil.KALLA, 2)):
        xb = x_bak + dx
        linje(ax, [xb, xb + 0.10, xb - 0.06, xb - 0.02], [y_bak, 0.62 * y_bak, 0.30 * y_bak, 0.0],
              farg, z=z)
        xf = x_fram + dx
        linje(ax, [xf, xf - 0.02, xf], [y_fram, 0.45 * y_fram, 0.0], farg, z=z)


def giraffhuvud(ax, x, topp):
    """Giraffens huvud med nacken i (x, topp − 0,14) och ossikonerna upp till `topp`."""
    lem(ax, (x - 0.04, topp - 0.16), (x + 0.56, topp - 0.46), 0.27, 0.12, z=5)
    for dx in (-0.04, 0.05):
        linje(ax, [x + dx, x + dx - 0.02], [topp - 0.12, topp], lw=0.9, z=6)


def hjarta(ax, x, y):
    ax.plot(x, y, "o", ms=3.4, color=HJARTA, mec=stil.KALLA, mew=0.4, zorder=8)


def hojdpil(ax, x, y0, y1, text):
    ax.annotate("", (x, y1), (x, y0), zorder=7,
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=stil.TEXT2,
                                shrinkA=0, shrinkB=0, mutation_scale=5))
    stil.etikett(ax, x + 0.08, 0.5 * (y0 + y1), text, ha="left", farg=stil.TEXT2, fontsize=6.0)


def streck(ax, x0, x1, y):
    ax.plot([x0, x1], [y, y], color=stil.SVAG, lw=0.4, ls=(0, (2, 2)), zorder=0)


# Giraffen: bålen sluttar bakåt, hjärtat vid axelleden halvvägs upp.
gx = 1.0
benpar(a1, gx - 0.62, 1.90, gx + 0.50, 2.02)
ellips(a1, (gx, 2.18), 1.70, 0.70, vinkel=12)
linje(a1, [gx - 0.80, gx - 0.98], [2.08, 1.40], lw=0.8, z=1)
lem(a1, (gx + 0.60, 2.38), (gx + 1.34, H - 0.18), 0.36, 0.15)
giraffhuvud(a1, gx + 1.32, H)
hjarta(a1, gx + 0.55, Y_GIRAFF)
streck(a1, gx + 0.55, gx + 1.95, Y_GIRAFF)
hojdpil(a1, gx + 1.95, Y_GIRAFF, H, "1.94 m")


# Elanden: djup bål på kortare ben, kort hals, hjärtat omkring 1 m upp.
def elandkropp(ax, x):
    benpar(ax, x - 0.72, 0.98, x + 0.60, 0.98)
    ellips(ax, (x, 1.20), 2.05, 0.76, vinkel=2)
    linje(ax, [x - 1.0, x - 1.10], [1.34, 0.72], lw=0.8, z=1)


ex = 4.75
elandkropp(a1, ex)
lem(a1, (ex + 0.78, 1.30), (ex + 1.16, 1.70), 0.46, 0.28)
lem(a1, (ex + 1.12, 1.74), (ex + 1.62, 1.44), 0.28, 0.13, z=5)
for dx in (0.0, 0.08):
    linje(a1, [ex + 1.08 + dx, ex + 0.93 + dx], [1.80, 2.30], lw=0.9, z=6)
hjarta(a1, ex + 0.62, Y_ELAND)

# Elaffen: elandens kropp och ben, giraffens hals upp till giraffens höjd.
fx = 8.2
elandkropp(a1, fx)
lem(a1, (fx + 0.80, 1.40), (fx + 1.77, H - 0.18), 0.40, 0.15)
giraffhuvud(a1, fx + 1.75, H)
hjarta(a1, fx + 0.62, Y_ELAND)
streck(a1, fx + 0.62, fx + 2.40, Y_ELAND)
hojdpil(a1, fx + 2.40, Y_ELAND, H, "2.9 m")

a1.axhline(0.0, color=stil.KALLA, lw=0.6)
streck(a1, gx + 1.40, fx + 2.40, H)
for x, namn, rad in ((gx + 0.15, "giraffe", f"{map_vid(Y_GIRAFF):.0f} mmHg, {fall['giraffe'][1]:.0f}%"),
                     (ex + 0.1, "eland", f"{ELAND:.1f}%"),
                     (fx + 0.25, "elaffe", f"{map_vid(Y_ELAND):.0f} mmHg, {fall['elaffe'][1]:.0f}%")):
    stil.etikett(a1, x, -0.18, namn, ha="center", va="top", fontsize=6.5)
    stil.etikett(a1, x, -0.62, rad, ha="center", va="top", farg=stil.TEXT2, fontsize=6.0)
# skalstock och hjärtats tecken
a1.plot([-0.75, -0.75], [0.0, 1.0], color=stil.KALLA, lw=1.4, solid_capstyle="butt")
stil.etikett(a1, -0.85, 0.5, "1 m", ha="right", fontsize=6.0)
hjarta(a1, 4.45, 3.35)
stil.etikett(a1, 4.6, 3.35, "heart", ha="left", farg=stil.TEXT2, fontsize=6.0)
a1.set_xlim(-1.5, 11.2)
a1.set_ylim(-1.05, 4.0)
a1.set_aspect("equal")
a1.axis("off")
stil.panelbokstav(a1, "a")

# --- (b) kostnaden mot hjärtats höjd ----------------------------------------

y = np.linspace(0.6, 2.6, 50)
for co in CO:
    huvud = co == 41.8
    a2.plot(y, kostnad(y, co), color=stil.KALLA if huvud else stil.SVAG,
            lw=1.1 if huvud else 0.8, ls="-" if huvud else (0, (3, 2)), zorder=2)
    stil.etikett(a2, 2.63, kostnad(2.6, co), f"{co:g} l/min", ha="left", fontsize=6.0,
                 farg=stil.TEXT if huvud else stil.TEXT2)
stil.etikett(a2, 2.63, kostnad(2.6, 71.4) + 5.5, "cardiac output", ha="left", fontsize=6.0,
             farg=stil.TEXT2)
for n, (yy, c) in fall.items():
    a2.plot(yy, c, "o", ms=3.4, color=stil.KALLA, zorder=4)
a2.plot(Y_ELAND, ELAND, "o", ms=3.4, mfc="white", mec=stil.KALLA, mew=0.7, zorder=4)
stil.etikett(a2, Y_GIRAFF + 0.04, fall["giraffe"][1] + 1.0, "giraffe", ha="left", va="bottom",
             fontsize=6.0)
stil.etikett(a2, Y_ELAND + 0.06, fall["elaffe"][1] + 0.8, "elaffe", ha="left", va="bottom",
             fontsize=6.0)
stil.etikett(a2, Y_GIRAFF - 0.30, fall["drinking without splaying"][1] + 1.6,
             "legs short enough\nto drink unsplayed", ha="center", va="bottom", fontsize=6.0,
             linespacing=1.1)
stil.etikett(a2, Y_ELAND + 0.04, ELAND - 1.3, "eland, from allometry", ha="left", va="top",
             fontsize=6.0, farg=stil.TEXT2)
a2.set_xlim(0.6, 2.6)
a2.set_ylim(0, 40)
a2.set_yticks([0, 10, 20, 30, 40])
a2.set_xticks([0.6, 1.0, 1.4, 1.8, 2.2, 2.6])
a2.set_xlabel("height of the heart above the ground (m)", labelpad=1)
a2.set_ylabel("left ventricle, % of\nresting metabolism")
stil.panelbokstav(a2, "b")

stil.spara(fig, "21-8")
