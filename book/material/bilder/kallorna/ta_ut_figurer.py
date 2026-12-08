"""Tar ut kandidatfigurerna ur pdf:erna i refs/ till en katalog, som jpg.

Inbäddade rasterbilder tas ut som de är (pdfimages, största bilden på
sidan); vektorfigurer och skanningar renderas som hel sida (pdftoppm).
Bilderna skalas till högst 1 800 px bredd och sparas som jpg (kvalitet 85).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

REFS = Path(__file__).resolve().parents[4] / "refs"
UT = Path(sys.argv[1])
UT.mkdir(parents=True, exist_ok=True)
MAXB = 1800

# (nyckel, figur, sida, sätt)  sätt: "bild" = inbäddad, "sida" = rendera sidan
JOBB = [
    ("dick-2017", "fig2", 4, "bild"), ("dick-2017", "fig3", 5, "bild"),
    ("dick-2017", "fig4", 7, "bild"),
    ("hutchinson-2021", "fig2", 7, "sida"), ("hutchinson-2021", "fig3", 8, "sida"),
    ("basu-2021", "fig1", 22, "bild"), ("basu-2021", "fig2", 23, "bild"),
    ("danowitz-2015", "fig1", 3, "bild"), ("danowitz-2015", "fig2", 4, "bild"),
    ("danowitz-2015", "fig3", 5, "bild"), ("danowitz-2015", "fig4", 6, "bild"),
    ("danowitz-2015", "fig5", 7, "bild"),
    ("varelalasheras-2011", "fig1", 3, "sida"), ("varelalasheras-2011", "fig6", 17, "bild"),
    ("varelalasheras-2011", "fig7", 18, "bild"), ("varelalasheras-2011", "fig8", 20, "bild"),
    ("kilbourne-2013", "fig1", 2, "sida"),
    ("tennant-2014", "fig2", 6, "bild"),
    ("moralesgarcia-2021", "fig2", 5, "bild"), ("moralesgarcia-2021", "fig6", 9, "bild"),
    ("galilei-1638", "fig27-s165", 165, "sida"),
] + [("thompson-1917", f"s{p}", p, "sida") for p in (720, 721, 749, 759, 760, 766, 767, 768,
                                                      769, 770, 771, 785, 786)]


def spara(bild: Image.Image, namn: str):
    if bild.mode not in ("RGB", "L"):
        bild = bild.convert("RGB")
    if bild.width > MAXB:
        bild = bild.resize((MAXB, round(bild.height * MAXB / bild.width)), Image.LANCZOS)
    ut = UT / f"{namn}.jpg"
    bild.save(ut, quality=85, optimize=True)
    print(f"{ut.name}: {bild.width}x{bild.height}, {ut.stat().st_size // 1024} kB")


for nyckel, fig, sida, satt in JOBB:
    pdf = REFS / f"{nyckel}.pdf"
    with tempfile.TemporaryDirectory() as t:
        if satt == "bild":
            subprocess.run(["pdfimages", "-f", str(sida), "-l", str(sida), "-png", str(pdf),
                            f"{t}/b"], check=True)
            filer = sorted(Path(t).glob("b-*.png"), key=lambda p: -Image.open(p).size[0]
                           * Image.open(p).size[1])
            if not filer:
                print(f"{nyckel} {fig}: ingen bild på sidan {sida}")
                continue
            spara(Image.open(filer[0]), f"{nyckel}-{fig}")
        else:
            dpi = "200" if nyckel in ("galilei-1638", "thompson-1917") else "150"
            subprocess.run(["pdftoppm", "-f", str(sida), "-l", str(sida), "-r", dpi, "-png",
                            "-singlefile", str(pdf), f"{t}/s"], check=True,
                           stderr=subprocess.DEVNULL)
            spara(Image.open(f"{t}/s.png"), f"{nyckel}-{fig}")
