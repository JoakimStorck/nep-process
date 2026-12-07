# stil.py — bokens gemensamma figurstil.
#
# Varje figurskript importerar den här modulen först. Den lägger projektets
# rot på sökvägen, så att skripten kan läsa modellens egna funktioner
# (klimat, phenotype, world …) i stället för att skriva av formlerna, och den
# ger måtten, typsnittet och färgerna.
#
# Måtten följer book.tex: en spalt är 85 mm, båda spalterna 178 mm.
# Typsnittet är Latin Modern Sans, som bokens rutor och bildtexter använder
# (\sffamily), i 7 punkter mot brödtextens 9.
#
# Färgernas roller (prövade för färgblindhet med Machado 2009 och avståndet
# i OKLab: minst 12 mellan varje par under protanopi, deuteranopi och
# tritanopi, minst 18 för normalt seende, utom modellen mot grått som
# skiljs av markeringen):
#   MODELL  modellens egen kurva — bokens modellgrön (#3D6B4F i book.tex)
#   KALLA   källor, mätningar och naturen — nästan svart, gärna som punkter
#   SERIE2  en andra serie (blå), SERIE3 en tredje (ockra)
#   SVAG    hjälplinjer, gränser och skuggning
# Identiteten bärs aldrig av färgen ensam: linjerna har etiketter vid sig.

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BOK = Path(__file__).resolve().parents[1]
ROT = BOK.parent
if str(ROT) not in sys.path:
    sys.path.insert(0, str(ROT))

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

MM = 1.0 / 25.4
SPALT = 85.0 * MM
BRED = 178.0 * MM

MODELL = "#3D6B4F"
KALLA = "#1A1A1A"
SERIE2 = "#2F7FC8"
SERIE3 = "#C0812E"
SVAG = "#9A9A9A"
SKUGGA = "#ECECEC"
TEXT = "#1A1A1A"
TEXT2 = "#555555"


def _typsnitt() -> str:
    """Latin Modern Sans ur TeX-installationen, annars DejaVu Sans."""
    namn = "DejaVu Sans"
    for stil in ("regular", "bold", "oblique"):
        try:
            p = subprocess.run(["kpsewhich", f"lmsans10-{stil}.otf"],
                               capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            p = ""
        if p:
            font_manager.fontManager.addfont(p)
            namn = "Latin Modern Sans"
    return namn


_FONT = _typsnitt()

plt.rcParams.update({
    "font.family": _FONT,
    "font.size": 7.0,
    "axes.titlesize": 7.0,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "mathtext.fontset": "custom",
    "mathtext.rm": _FONT,
    "mathtext.it": f"{_FONT}:italic",
    "mathtext.bf": f"{_FONT}:bold",
    "mathtext.sf": _FONT,
    "mathtext.cal": _FONT,
    "axes.linewidth": 0.5,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def figur(bredd: float = SPALT, hojd_mm: float = 60.0, **kw):
    """En figur med bokens bredd och den givna höjden i millimeter."""
    return plt.subplots(figsize=(bredd, hojd_mm * MM), **kw)


def etikett(ax, x, y, text, farg=TEXT, **kw):
    """En direkt etikett vid en kurva, i textfärg (inte seriens)."""
    kw.setdefault("fontsize", 6.5)
    kw.setdefault("va", "center")
    ax.text(x, y, text, color=farg, **kw)


def panelbokstav(ax, bokstav: str):
    ax.text(-0.02, 1.02, bokstav, transform=ax.transAxes, fontweight="bold",
            ha="right", va="bottom", fontsize=7.5, color=TEXT)


MANADER = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def manadsaxel(ax):
    """X-axeln i kalendermånader, 0–12 med etiketten mitt i månaden."""
    ax.set_xlim(0, 12)
    ax.set_xticks(range(13))
    ax.set_xticklabels([""] * 13)
    ax.set_xticks([m + 0.5 for m in range(12)], minor=True)
    ax.set_xticklabels(MANADER, minor=True)
    ax.tick_params(axis="x", which="minor", length=0)


def spara(fig, fig_id: str) -> Path:
    """Skriver figures/<id>.pdf utan datum i metadata, så att filen bara
    ändras när figuren gör det."""
    ut = BOK / "figures" / f"{fig_id}.pdf"
    ut.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ut, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"skrev {ut.relative_to(BOK)}")
    return ut
