# djurets_forlaga.py — djurets förlaga som SVG (docs/bilden.md 13.2).
#
#     python djurets_forlaga.py            # skriver docs/djurets-forlaga.svg
#
# Förlagan är för djuren vad gräsplantans schema är för floran: den ger
# delarna och hur de mäts. Delarna följer katten i Wikimedia Commons schema
# "Scheme cat anatomy" (CC BY-SA 2.5). Varje mått är antingen en storhet i
# modellen, med sin ägare, eller en konvention, och förlagan säger vilket.
# Geometrin räknas här och inte för hand, så att klienten (web/js/djur.js)
# kan prövas mot samma tal när kroppen byggs.
#
# Modellens storheter (ägare inom parentes):
#   M          våt massa, kg (Body.M_wet)
#   M_peak     kroppens topp, kg; skelettet följer den, inte dagens massa
#              (Body._M_peak, metabolismen 8)
#   fett       reservens andel av den våta massan (Body.M_slow / 0,85)
#   foster     fostrets våta massa, gest_M / 0,20 (metabolismen 2, 9)
#   predation  vapnet, 0,03 · predation · M_mager våt (metabolismen 11)
#   steget     v / f vid föredragen trav, 0,325 · M^0,352 m, räknat ur
#              Heglund & Taylor 1988 ekv. 1 och tabell 3 (refs/heglund-1988.pdf)
#   munnen     8,6 · M^0,36 mm (Illius & Gordon 1987, phenotype.munbredd_m)
#   räckvidden 0,5 · (M/60 kg)^⅓ m (phenotype.rackvidd_m, svagt förankrad)
#
# Konventioner (KONV nedan): densiteten, volymens fördelning på delarna,
# bålens och huvudets proportioner, benets svängvinkel och stödfas, benets
# tre segment, svansen, öronen och färgen.

from __future__ import annotations

import math
from pathlib import Path

# --- modellens formler -----------------------------------------------------

def steg_m(M):
    """Steglängden vid föredragen trav, m (Heglund & Taylor 1988)."""
    return (1.09 * M ** 0.222) / (3.35 * M ** -0.130)


def munbredd_m(M):
    """Munnens bredd, m (Illius & Gordon 1987; phenotype.munbredd_m)."""
    return 8.6e-3 * M ** 0.36


def rackvidd_m(M):
    """Huvudets räckvidd från ståplatsen, m (phenotype.rackvidd_m)."""
    return 0.5 * (M / 60.0) ** (1.0 / 3.0)


VAPEN_ANDEL = 0.03          # metabolismen 11
LEAN_VAT_ANDEL = 0.90       # mager våt massa / våt massa i förlagans exempel

# --- konventioner ----------------------------------------------------------

KONV = dict(
    densitet=1000.0,        # kg/m³, kroppen som vatten
    andel_bal=0.74,         # volymens fördelning på delarna, efter katten
    andel_huvud=0.07,
    andel_hals=0.03,
    andel_ben=0.14,         # fyra ben tillsammans
    andel_svans=0.02,
    bal_hojd=0.40,          # bålens höjd och bredd mot dess längd
    bal_bredd=0.36,
    huvud_bredd=0.60,       # huvudets bredd och höjd mot dess längd
    svang=math.radians(30), # benets svängvinkel från lodlinjen i stödfasen
    stod=0.5,               # stödfasens andel av steget i trav
    svans_langd=0.45,       # svansen mot bålens längd
    hals_langd=0.30,        # halsen mot bålens längd
)

# Höftens höjd: under stödfasen flyttar kroppen stod · λ, och benet svänger
# ±svang kring lodlinjen, så stod · λ = 2 h sin(svang). Med 0,5 och 30°
# blir h = λ/2.

def hoft_hojd(lam):
    return KONV["stod"] * lam / (2.0 * math.sin(KONV["svang"]))


def kropp(M, M_peak=None, fett=0.08, foster=0.0, predation=0.0):
    """Delarnas mått i meter för ett djur, efter förlagans regler."""
    if M_peak is None:
        M_peak = M
    rho = KONV["densitet"]
    V_peak = M_peak / rho
    # Skelettet: längden följer toppen och ändras inte när djuret magrar.
    L_bal = (KONV["andel_bal"] * V_peak
             / (math.pi / 6 * KONV["bal_hojd"] * KONV["bal_bredd"])) ** (1 / 3)
    # Omfånget följer det som finns i bålen nu: dagens massa, fettet
    # mot exemplets 8 %, och fostret.
    V_bal = KONV["andel_bal"] * M / rho * (1 + (fett - 0.08)) + foster / rho
    V_hals = KONV["andel_hals"] * V_peak
    L_hals = KONV["hals_langd"] * L_bal
    V_bal_ref = KONV["andel_bal"] * V_peak
    omf = math.sqrt(V_bal / V_bal_ref)
    H = KONV["bal_hojd"] * L_bal * omf
    W = KONV["bal_bredd"] * L_bal * omf
    lam = steg_m(M_peak)
    h = hoft_hojd(lam)
    V_ben = KONV["andel_ben"] * V_peak / 4
    V_huv = (KONV["andel_huvud"] * V_peak
             + VAPEN_ANDEL * predation * LEAN_VAT_ANDEL * M_peak / rho)
    hb = KONV["huvud_bredd"] * (1 + 0.15 * predation)   # rovdjurets bredare skalle
    L_huv = (V_huv / (math.pi / 6 * hb * hb)) ** (1 / 3)
    return dict(M=M, M_peak=M_peak, fett=fett, foster=foster, predation=predation,
                L_bal=L_bal, H=H, W=W, H_ref=KONV["bal_hojd"] * L_bal,
                W_ref=KONV["bal_bredd"] * L_bal, lam=lam, h=h, V_ben=V_ben,
                L_huv=L_huv, huv_b=hb * L_huv, mun=munbredd_m(M_peak),
                r=rackvidd_m(M_peak), svans=KONV["svans_langd"] * L_bal,
                L_hals=L_hals, d_hals=math.sqrt(4 * V_hals / (math.pi * L_hals)))


# --- hållningen -------------------------------------------------------------

BAK = (math.radians(35), math.radians(-40), math.radians(15))   # lår, underben, mellanfot
FRAM = (math.radians(-28), math.radians(10), math.radians(2))   # överarm, underarm, mellanhand
BAK_PROFIL = (1.3, 0.36, 0.22, 0.17)      # bredden vid leder, höft → tå (konvention)
FRAM_PROFIL = (1.0, 0.32, 0.20, 0.17)


def segment_langd(h):
    """Bakbenets och frambenets segment i stående: summan av lodräta delar är h."""
    return (h / sum(math.cos(v) for v in BAK), h / sum(math.cos(v) for v in FRAM))


def zick(led, seg, vink, hc):
    """
    Benets punkter från leden till foten med fasta segment. Hukar djuret böjs
    lederna mer: vinklarna skalas med en faktor så att lodsumman blir hc.
    """
    lo, hi = 0.0, 3.0
    for _ in range(60):
        f = 0.5 * (lo + hi)
        y = seg * sum(math.cos(min(1.5, f * abs(v))) for v in vink)
        if y > hc:
            lo = f
        else:
            hi = f
    pts = [led]
    x, y = led
    for v in vink:
        a = math.copysign(min(1.5, f * abs(v)), v)
        x += seg * math.sin(a)
        y -= seg * math.cos(a)
        pts.append((x, y))
    return pts


def benbredd(k, seg, profil):
    """Skalan q så att benet (tre stympade koner) får volymen V_ben."""
    s = sum(math.pi / 12 * seg * (a * a + a * b + b * b) for a, b in zip(profil, profil[1:]))
    return math.sqrt(k["V_ben"] / s)


def hallning(k, slag="star"):
    """Delarnas läge i meter, x framåt och y uppåt, framfoten vid x = 0."""
    L, H, h = k["L_bal"], k["H"], k["h"]
    sb, sf = segment_langd(h)
    Lh, nl = k["L_huv"], k["L_hals"]
    nos = (0.62 - 0.18 * k["predation"]) * Lh

    def bygg(hc, phi, psi):
        cy = hc + 0.05 * k["H_ref"]
        cx = 0.0
        bog = (cx + 0.30 * L, hc)
        hoft = (cx - 0.34 * L, hc)
        fram = zick(bog, sf, FRAM, hc)
        bak = zick(hoft, sb, BAK, hc)
        hb = (cx + 0.40 * L, cy + 0.15 * H)
        u = (math.cos(phi), math.sin(phi))
        ne = (hb[0] + nl * u[0], hb[1] + nl * u[1])
        w = (math.cos(psi), math.sin(psi))
        C = (ne[0] + 0.2 * Lh * w[0], ne[1] + 0.2 * Lh * w[1])
        mun = (C[0] + nos * w[0], C[1] + nos * w[1])
        return dict(cx=cx, cy=cy, bog=bog, hoft=hoft, fram=fram, bak=bak, hb=hb,
                    ne=ne, C=C, psi=psi, mun=mun, hc=hc, nos=nos, sb=sb, sf=sf)

    if slag == "star":
        p = bygg(h, math.radians(25), math.radians(-12))
    else:
        # Betande: munnen på marken, räckvidden r från ståplatsen, som är
        # djurets punkt i modellen och bålens mitt i förlagan
        # (phenotype.rackvidd_m). Räcker halsen inte ned med raka ben hukar
        # djuret (konvention); segmenten behåller sin längd. Av lösningarna
        # väljs den där djuret hukar minst.
        bast = None
        for j in range(9):
            psi = math.radians(-50 - 5 * j)
            for i in range(121):
                phi = math.radians(-75 + 0.5 * i)
                lo, hi = 0.4 * h, h
                if bygg(hi, phi, psi)["mun"][1] <= 0.004:
                    lo = hi
                else:
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        if bygg(mid, phi, psi)["mun"][1] > 0.004:
                            hi = mid
                        else:
                            lo = mid
                q = bygg(lo, phi, psi)
                if abs(q["mun"][1] - 0.004) > 0.002:
                    continue
                fel = abs(q["mun"][0] - q["cx"] - k["r"])
                if fel > 0.005:
                    continue
                if bast is None or q["hc"] > bast[1]["hc"]:
                    bast = (fel, q)
        p = bast[1]
        p["fel_r"] = bast[0]
    # Framfoten vid x = 0.
    dx = -p["fram"][-1][0]
    flytta = lambda q: (q[0] + dx, q[1])
    for n in ("bog", "hoft", "hb", "ne", "C", "mun"):
        p[n] = flytta(p[n])
    p["fram"] = [flytta(q) for q in p["fram"]]
    p["bak"] = [flytta(q) for q in p["bak"]]
    p["cx"] += dx
    p["qb"] = benbredd(k, p["sb"], BAK_PROFIL)
    p["qf"] = benbredd(k, p["sf"], FRAM_PROFIL)
    return p


# --- ritningen -------------------------------------------------------------

BLA = "#1f5fa8"      # modellens storheter
GRA = "#6b6b6b"      # konventioner
FARG = "#b08a63"     # kroppen i förlagan; bildens färg är en annan konvention
BORT = "#cdb497"     # benen på andra sidan
KANT = "#3d2a1a"


def tal(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


class Ritning:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.d: list[str] = []

    def add(self, s):
        self.d.append(s)

    def text(self, x, y, s, size=13, fill="#222", anchor="start", weight="normal",
             style="normal"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">{s}</text>')

    def matt(self, x0, y0, x1, y1, etikett, farg=BLA, sida=1, size=12):
        """Måttlinje med pilar och etikett."""
        self.add(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                 f'stroke="{farg}" stroke-width="1.2" marker-start="url(#pil-{farg[1:]})" '
                 f'marker-end="url(#pil-{farg[1:]})"/>')
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        if abs(x1 - x0) >= abs(y1 - y0):
            self.text(mx, my - 6 if sida > 0 else my + 15, etikett, size, farg, "middle")
        else:
            self.text(mx + 7 * sida, my + 4, etikett, size, farg, "start" if sida > 0 else "end")

    def skalstock(self, x, y, S, cm=10):
        w = cm / 100 * S
        self.add(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + w:.1f}" y2="{y:.1f}" stroke="#222" stroke-width="3"/>')
        self.text(x + w / 2, y - 6, f"{cm} cm", 11, "#222", "middle")

    def svg(self):
        pilar = "".join(
            f'<marker id="pil-{f[1:]}" viewBox="0 0 10 10" refX="5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,1 L9,5 L0,9" fill="none" stroke="{f}" stroke-width="1.5"/></marker>'
            for f in (BLA, GRA))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">\n'
                f'<defs>{pilar}</defs>\n<rect width="100%" height="100%" fill="#fbfaf7"/>\n'
                + "\n".join(self.d) + "\n</svg>\n")


def kon(p0, p1, w0, w1):
    """En avsmalnande del från p0 till p1 som polygon, i meter."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy) or 1e-9
    nx, ny = -dy / n, dx / n
    return [(p0[0] + nx * w0 / 2, p0[1] + ny * w0 / 2), (p1[0] + nx * w1 / 2, p1[1] + ny * w1 / 2),
            (p1[0] - nx * w1 / 2, p1[1] - ny * w1 / 2), (p0[0] - nx * w0 / 2, p0[1] - ny * w0 / 2)]


def former_ben(pts, q, profil):
    """Benet som stympade koner och runda leder: lista av former."""
    ut = []
    for i in range(3):
        ut.append(("poly", kon(pts[i], pts[i + 1], q * profil[i], q * profil[i + 1])))
    for i in range(4):
        ut.append(("cirkel", pts[i], q * profil[i] / 2))
    # tassen: en kort platta framåt från foten
    fx, fy = pts[3]
    ut.append(("ellips", (fx + 0.6 * q * profil[3], fy + 0.25 * q * profil[3]), 1.0 * q * profil[3],
               0.35 * q * profil[3], 0.0))
    return ut


def former_bal(k, p, n=48):
    """Bålen: djupare vid bröstet, indragen mot ljumsken (konvention)."""
    L, H = k["L_bal"], k["H"]
    dr = 0.0
    if k["foster"] > 0:
        dr = (k["H"] - k["H_ref"]) / k["H_ref"]
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        c, s = math.cos(t), math.sin(t)
        b = 0.5 * H
        if s < 0:
            b *= 1 + 0.14 * c - 0.04 + 1.2 * dr * math.exp(-((c + 0.15) / 0.55) ** 2)
        else:
            b *= 1 - 0.06 * c
        pts.append((p["cx"] + 0.5 * L * c, p["cy"] + b * s))
    return [("poly", pts)]


def former_huvud(k, p):
    Lh, hb = k["L_huv"], k["huv_b"]
    w = (math.cos(p["psi"]), math.sin(p["psi"]))
    nrm = (-w[1], w[0])
    C, nos = p["C"], p["nos"]
    tip_h = 0.32 * hb
    def P(a, b):
        return (C[0] + a * w[0] + b * nrm[0], C[1] + a * w[1] + b * nrm[1])
    nosen = [P(0.0, 0.45 * hb), P(nos, 0.5 * tip_h), P(nos + 0.02 * Lh, 0.0),
             P(nos, -0.5 * tip_h), P(0.0, -0.45 * hb)]
    ora = [P(-0.30 * Lh, 0.30 * hb), P(-0.30 * Lh, 0.85 * hb), P(-0.08 * Lh, 0.42 * hb)]
    return ([("ellips", C, 0.42 * Lh, 0.5 * hb, math.degrees(p["psi"])), ("poly", nosen), ("poly", ora)],
            P(0.10 * Lh, 0.12 * hb))


def former_hals(k, p):
    w0 = 1.5 * k["d_hals"]
    w1 = 0.75 * k["d_hals"]
    return [("poly", kon(p["hb"], p["ne"], w0, w1)), ("cirkel", p["ne"], w1 / 2)]


def former_svans(k, p, n=12):
    L, sl = k["L_bal"], k["svans"]
    V = KONV["andel_svans"] * k["M_peak"] / KONV["densitet"]
    dm = math.sqrt(4 * V / (math.pi * sl))
    b0 = (p["cx"] - 0.47 * L, p["cy"] + 0.18 * k["H"])
    c1 = (b0[0] - 0.55 * sl, b0[1] + 0.05 * sl)
    b1 = (b0[0] - 0.9 * sl, b0[1] - 0.30 * sl)
    pts = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * b0[0] + 2 * (1 - t) * t * c1[0] + t * t * b1[0]
        y = (1 - t) ** 2 * b0[1] + 2 * (1 - t) * t * c1[1] + t * t * b1[1]
        pts.append((x, y, dm * (1.5 - 1.0 * t)))
    vanster, hoger = [], []
    for i, (x, y, w) in enumerate(pts):
        j = min(i + 1, n)
        i0 = max(i - 1, 0)
        dx, dy = pts[j][0] - pts[i0][0], pts[j][1] - pts[i0][1]
        nn = math.hypot(dx, dy) or 1e-9
        vanster.append((x - dy / nn * w / 2, y + dx / nn * w / 2))
        hoger.append((x + dy / nn * w / 2, y - dx / nn * w / 2))
    return [("poly", vanster + hoger[::-1]), ("cirkel", pts[-1][:2], pts[-1][2] / 2)]


def rita_former(R, former, T, fyll, kant=None, kantbredd=2.0):
    """T: meter → px. Med kant ritas först en kontur och sedan fyllningen."""
    def el(f, fill, stroke):
        st = f' stroke="{stroke}" stroke-width="{kantbredd}" stroke-linejoin="round"' if stroke else ""
        if f[0] == "poly":
            pts = " ".join(f"{T(*q)[0]:.1f},{T(*q)[1]:.1f}" for q in f[1])
            R.add(f'<polygon points="{pts}" fill="{fill}"{st}/>')
        elif f[0] == "cirkel":
            x, y = T(*f[1]); r = f[2] * T.S
            R.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}"{st}/>')
        else:
            x, y = T(*f[1])
            R.add(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{f[2] * T.S:.1f}" ry="{f[3] * T.S:.1f}" '
                  f'transform="rotate({-f[4]:.1f} {x:.1f} {y:.1f})" fill="{fill}"{st}/>')
    if kant:
        for f in former:
            el(f, kant, kant)
    for f in former:
        el(f, fill=fyll, stroke=None)


class Till:
    """Meter → px med origo (ox, oy) och skalan S px/m; y uppåt i meter."""
    def __init__(self, ox, oy, S):
        self.ox, self.oy, self.S = ox, oy, S

    def __call__(self, x, y):
        return (self.ox + x * self.S, self.oy - y * self.S)


def djur(R, k, ox, oy, S, slag="star"):
    p = hallning(k, slag)
    T = Till(ox, oy, S)
    # benen på andra sidan, förskjutna som i trav
    sk = 0.10 * k["lam"]
    bort = (former_ben([(x - sk, y) for x, y in p["fram"]], p["qf"], FRAM_PROFIL)
            + former_ben([(x + sk, y) for x, y in p["bak"]], p["qb"], BAK_PROFIL))
    rita_former(R, bort, T, BORT, KANT, 1.2)
    nara = (former_svans(k, p) + former_bal(k, p) + former_hals(k, p)
            + former_ben(p["bak"], p["qb"], BAK_PROFIL) + former_ben(p["fram"], p["qf"], FRAM_PROFIL))
    huv, oga = former_huvud(k, p)
    nara += huv
    rita_former(R, nara, T, FARG, KANT, 2.2)
    x, y = T(*oga)
    R.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{max(1.3, 0.045 * k["L_huv"] * S):.1f}" fill="{KANT}"/>')
    # lederna, svagt
    for q in p["bak"][1:] + p["fram"][1:]:
        x, y = T(*q)
        R.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" fill="{KANT}" fill-opacity="0.35"/>')
    return p, T


def panel(R, x, y, w, h, rubrik):
    R.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#d6d1c7" rx="6"/>')
    R.text(x + 14, y + 24, rubrik, 15, "#222", weight="bold")


def utstrackning(k, slag="star"):
    """Djurets vågräta utsträckning bakåt och framåt från framfoten, m."""
    p = hallning(k, slag)
    bak = p["cx"] - 0.47 * k["L_bal"] - 0.95 * k["svans"]
    fram = max(p["mun"][0], p["C"][0] + 0.45 * k["L_huv"])
    return -bak, fram


def main():
    M = 2.0
    R = Ritning(1500, 1360)
    R.text(30, 42, "Djurets förlaga — kroppen ur modellens delar", 24, "#222", weight="bold")
    R.text(30, 66, "docs/bilden.md 13.2 · genererad av djurets_forlaga.py · delarna efter katten i "
           "Wikimedia Commons ”Scheme cat anatomy” (CC BY-SA 2.5)", 13, GRA)
    R.text(30, 88, "Blått: modellens storhet, med ägare och källa.", 13, BLA)
    R.text(360, 88, "Grått: konvention, vald för förlagan.", 13, GRA)
    R.text(640, 88, "Färgen här är förlagans, inte bildens.", 13, GRA, style="italic")

    k = kropp(M)

    # A: stående, med mått
    panel(R, 20, 110, 900, 520, f"A. Stående, M = {tal(M, 0)} kg")
    S = 1150.0
    p, T = djur(R, k, 640, 500, S, "star")
    R.add(f'<line x1="70" y1="500" x2="860" y2="500" stroke="#8a7d6b" stroke-width="1.5"/>')
    L, H = k["L_bal"], k["H"]
    x0, _ = T(p["cx"] - 0.5 * L, 0)
    x1, _ = T(p["cx"] + 0.5 * L, 0)
    _, ytop = T(0, p["cy"] + 0.5 * H + 0.03)
    R.matt(x0, ytop, x1, ytop, f"bålen {tal(L * 100, 1)} cm: volymen ur M_peak", BLA)
    hx, hy = T(*p["hoft"])
    R.matt(hx - 70, 500, hx - 70, hy, f"h = λ/2 = {tal(k['h'] * 100, 1)} cm", GRA, sida=-1)
    R.add(f'<line x1="{hx - 76:.1f}" y1="{hy:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="{GRA}" stroke-dasharray="3 3"/>')
    R.matt(640 - k["lam"] * S, 532, 640, 532, f"steget λ = 0,325·M^0,352 = {tal(k['lam'] * 100, 1)} cm", BLA, sida=-1)
    R.skalstock(780, 590, S)
    R.text(40, 588, f"Densitet {tal(KONV['densitet'], 0)} kg/m³. Volymen: bål {int(KONV['andel_bal'] * 100)} %, "
           f"ben {int(KONV['andel_ben'] * 100)} %, huvud {int(KONV['andel_huvud'] * 100)} %, "
           f"hals {int(KONV['andel_hals'] * 100)} %, svans {int(KONV['andel_svans'] * 100)} %.", 12, GRA)
    R.text(40, 605, f"Bålen {tal(KONV['bal_hojd'])} hög och {tal(KONV['bal_bredd'])} bred mot längden; "
           f"halsen {tal(KONV['hals_langd'])} och svansen {tal(KONV['svans_langd'])} av bålen; "
           "öra, öga och tass: konvention.", 12, GRA)

    # B: betande
    panel(R, 930, 110, 550, 520, "B. Betande: munnen vid räckvidden")
    Sb = 900.0
    pb, Tb = djur(R, k, 1270, 470, Sb, "betar")
    R.add(f'<line x1="950" y1="470" x2="1460" y2="470" stroke="#8a7d6b" stroke-width="1.5"/>')
    sx, _ = Tb(pb["cx"], 0)
    R.add(f'<line x1="{sx:.1f}" y1="470" x2="{sx:.1f}" y2="500" stroke="{BLA}" stroke-dasharray="3 3"/>')
    R.matt(sx, 492, sx + k["r"] * Sb, 492, f"r = {tal(k['r'] * 100, 1)} cm", BLA, sida=-1)
    R.text(950, 538, f"Räckvidden r = 0,5·(M/60 kg)^⅓ m (phenotype.rackvidd_m, svagt förankrad).", 12, BLA)
    R.text(950, 555, "Ståplatsen är djurets punkt i modellen, här bålens mitt (streckad).", 12, GRA)
    R.text(950, 572, f"Halsen når inte ned med raka ben: djuret hukar till {tal(pb['hc'] / k['h'] * 100, 0)} % av h,", 12, GRA)
    R.text(950, 589, "med segmenten oförändrade och lederna mer böjda (konvention).", 12, GRA)
    R.skalstock(1350, 610, Sb)

    # C: tvärsnitt av bålen
    panel(R, 20, 640, 900, 330, "C. Bålens tvärsnitt: längden ur toppen, omfånget ur det som finns nu")
    fall = [
        (kropp(0.65 * M, M_peak=M, fett=0.04), "avmagrad", ["M = 0,65·M_peak", "dödströskeln (metab. 8)"]),
        (kropp(M, fett=0.04), "mager", ["fett 4 %", "Body.M_slow"]),
        (k, "exemplet", ["fett 8 %"]),
        (kropp(M, fett=0.12), "fet", ["fett 12 %", "mätta taket (0216)"]),
        (kropp(M, foster=0.3 * M), "dräktig", ["foster 0,3·M", "gest_M / 0,20"]),
    ]
    Sc = 1400.0
    for i, (kk, namn, under) in enumerate(fall):
        cx, cy = 110 + i * 175, 770
        R.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{0.5 * kk["W_ref"] * Sc:.1f}" ry="{0.5 * kk["H_ref"] * Sc:.1f}" '
              f'fill="none" stroke="{GRA}" stroke-dasharray="4 3"/>')
        dy = 0.5 * (kk["H"] - kk["H_ref"]) * Sc if kk["foster"] > 0 else 0.0
        R.add(f'<ellipse cx="{cx}" cy="{cy + dy:.1f}" rx="{0.5 * kk["W"] * Sc:.1f}" ry="{0.5 * kk["H"] * Sc:.1f}" '
              f'fill="{FARG}" fill-opacity="0.9" stroke="{KANT}"/>')
        R.text(cx, 892, namn, 13, "#222", "middle", "bold")
        for j, s in enumerate(under):
            R.text(cx, 910 + 16 * j, s, 12, BLA, "middle")
    R.text(40, 958, "Streckat: exemplets tvärsnitt. Längden följer M_peak, så ett avmagrat djur blir smalare men inte "
           "kortare. Fostret sväller nedåt (konvention).", 12, GRA)

    # D: huvudet ovanifrån
    panel(R, 930, 640, 550, 330, "D. Huvudet ovanifrån: munnen och vapnet")
    Sd = 1500.0
    for i, pred in enumerate((0.0, 1.0)):
        kk = kropp(M, predation=pred)
        Lh, hb = kk["L_huv"], kk["huv_b"]
        nos = (0.62 - 0.18 * pred) * Lh
        cx, cy = 1040 + i * 250, 780
        T2 = Till(cx, cy, Sd)
        former = [("ellips", (0, 0), 0.42 * Lh, 0.5 * hb, 0.0),
                  ("poly", [(0, 0.45 * hb), (nos, 0.5 * kk["mun"]), (nos + 0.015 * Lh, 0),
                            (nos, -0.5 * kk["mun"]), (0, -0.45 * hb)])]
        rita_former(R, former, T2, FARG, KANT, 2.0)
        mx = cx + nos * Sd
        R.matt(mx + 14, cy - 0.5 * kk["mun"] * Sd, mx + 14, cy + 0.5 * kk["mun"] * Sd, "", BLA)
        R.text(mx + 22, cy + 4, f"{tal(kk['mun'] * 1000, 0)} mm", 11, BLA)
        R.text(cx + 20, 880, f"predation = {tal(pred, 0)}", 13, "#222", "middle", "bold")
        R.text(cx + 20, 898, f"huvudet {tal(Lh * 100, 1)} × {tal(hb * 100, 1)} cm, vapnet "
               f"{tal(VAPEN_ANDEL * pred * LEAN_VAT_ANDEL * M * 1000, 0)} g", 12, BLA, "middle")
    R.text(945, 930, "Munnen 8,6·M^0,36 mm (Illius &amp; Gordon 1987). Vapnet 0,03·predation·M_mager", 12, BLA)
    R.text(945, 946, "(metabolismen 11). Bredare skalle och kortare nos med vapnet: konvention.", 12, GRA)
    R.text(945, 962, "diet ger ingen form.", 12, GRA)

    # E: benet och steget
    panel(R, 20, 980, 900, 360, "E. Benet: tre segment i sicksack, steget ur farten")
    Se = 1000.0
    oy = 1290
    sb, sf = segment_langd(k["h"])
    for fx, namn, vink, seg, prof in ((150, "bakben", BAK, sb, BAK_PROFIL), (310, "framben", FRAM, sf, FRAM_PROFIL)):
        pts = zick((0.0, k["h"]), seg, vink, k["h"])
        pts = [(x - pts[-1][0], y) for x, y in pts]
        q = benbredd(k, seg, prof)
        T3 = Till(fx, oy, Se)
        rita_former(R, former_ben(pts, q, prof), T3, FARG, KANT, 2.0)
        for x, y in pts:
            a, b = T3(x, y)
            R.add(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.5" fill="{KANT}"/>')
        R.text(fx, oy + 22, namn, 13, "#222", "middle", "bold")
        R.text(fx, oy + 38, f"segmenten {tal(seg * 100, 1)} cm", 12, GRA, "middle")
    R.add(f'<line x1="50" y1="{oy}" x2="640" y2="{oy}" stroke="#8a7d6b" stroke-width="1.5"/>')
    hx, hy = 510, oy - k["h"] * Se
    sw = k["h"] * math.tan(KONV["svang"]) * Se
    for v in (-1, 1):
        R.add(f'<line x1="{hx}" y1="{hy:.1f}" x2="{hx + v * sw:.1f}" y2="{oy}" stroke="{GRA}" stroke-dasharray="5 3"/>')
    R.add(f'<line x1="{hx}" y1="{hy:.1f}" x2="{hx}" y2="{oy}" stroke="{GRA}" stroke-width="0.8"/>')
    R.add(f'<circle cx="{hx}" cy="{hy:.1f}" r="4" fill="{KANT}"/>')
    R.text(hx + 6, hy + 46, "±30°", 12, GRA)
    R.matt(hx - sw, oy + 24, hx + sw, oy + 24, f"0,5·λ = {tal(0.5 * k['lam'] * 100, 1)} cm", GRA, sida=-1)
    tx = 660
    for i, (s, f) in enumerate((
            ("Stödfasen: kroppen flyttar 0,5·λ", GRA), ("medan benet svänger ±30°,", GRA),
            ("så h = λ/2 (konvention).", GRA), ("", GRA),
            ("λ = v/f, Heglund &amp; Taylor 1988:", BLA), ("v = 1,09·M^0,222 m/s (ekv. 1)", BLA),
            ("f = 3,35·M^−0,130 steg/s (tab. 3)", BLA), ("", GRA),
            ("Benets volym ger bredden;", GRA), ("profilen och vinklarna är", GRA),
            ("konvention. Gångcykeln drivs", GRA), ("av sträckan, λ(v) = v/f(v).", GRA))):
        R.text(tx, 1030 + 17 * i, s, 12, f)
    R.skalstock(60, 1030, Se)

    # F: storleksserien
    panel(R, 930, 980, 550, 360, "F. Storleken: 0,5, 2 och 5 kg i samma skala")
    serie = [kropp(Mi) for Mi in (0.5, 2.0, 5.0)]
    bredd = sum(sum(utstrackning(ki)) for ki in serie) + 2 * 0.04
    Sf = min(420.0, 500.0 / bredd)
    x = 955.0
    for ki in serie:
        bak, fram = utstrackning(ki)
        x += bak * Sf
        djur(R, ki, x, 1250, Sf, "star")
        R.text(x - 0.2 * ki["L_bal"] * Sf, 1276, f"{tal(ki['M'], 1)} kg", 13, "#222", "middle", "bold")
        R.text(x - 0.2 * ki["L_bal"] * Sf, 1293, f"λ {tal(ki['lam'] * 100, 0)}, h {tal(ki['h'] * 100, 0)} cm",
               12, BLA, "middle")
        x += fram * Sf + 0.04 * Sf
    R.add(f'<line x1="950" y1="1250" x2="1465" y2="1250" stroke="#8a7d6b" stroke-width="1.5"/>')
    R.text(950, 1320, "Benen växer med steget (M^0,352), bålen med M^⅓.", 12, GRA)
    R.skalstock(1380, 1030, Sf)

    ut = Path(__file__).with_name("docs") / "djurets-forlaga.svg"
    ut.write_text(R.svg(), encoding="utf-8")
    print(f"skrev {ut}")
    print("2 kg:", {n: round(v, 4) for n, v in k.items() if isinstance(v, float)})
    print("betande: hukar till", round(pb["hc"] / k["h"], 3), "av h; fel mot r", round(pb["fel_r"] * 100, 2), "cm")
    print("benbredd q bak/fram:", round(p["qb"] * 100, 2), round(p["qf"] * 100, 2), "cm")


if __name__ == "__main__":
    main()
