#!/usr/bin/env python3
"""Bygger bokens index (book.ind) ur ordlistan indexwords.txt.

Metoden är avhandlingens, utan uppmärkning i kapitlen: orden i listan söks
i den satta bokens sidor (pdftotext på book.pdf, sidhuvud och sidfot
bortskurna), och träffarna blir sidhänvisningar. Bara huvudtexten läses,
från \\mainmatter till litteraturlistan; gränserna skriver book.tex till
book.idxmap. Indexet ligger sist i boken och flyttar inga sidor, så ett
bygge, det här skriptet och ett bygge till ger ett index som stämmer.

Ordlistans rader (tomma rader och rader som börjar med # hoppas över):

    ord                          uppslagsord = ordet
    ord -> huvudord              träffar samlas under huvudord
    ord -> huvudord!underord     grupperat under ett huvudord
    ord; variant; variant -> …   flera sökformer för samma uppslag
    huvudord => annat ord        "see"-hänvisning, söks inte

Sökregler: gemener söks utan hänsyn till skiftläge, ett ord med versal
kräver exakt skiftläge (egennamn). Sista ordet får ändelsen s, es eller 's.
En asterisk sist (decompos*) matchar alla ändelser. Mellanrum matchar även
radbrytning och bindestreck, och avstavningar vid radslut läks.

Körs av make. Med --kontroll skrivs antal sidor per uppslag och de ord som
inte gav någon träff; inget skrivs till book.ind.
"""
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

BOK = Path(__file__).resolve().parent.parent
ORDLISTA = BOK / "indexwords.txt"
PDF = BOK / "book.pdf"
KARTA = BOK / "book.idxmap"
UT = BOK / "book.ind"

# Textytan i punkter (sidan är 609 × 737): sidhuvudet ligger över y = 50,
# sidnumret under y = 690.
BESKAR = ["-x", "0", "-y", "50", "-W", "610", "-H", "640"]


def sidor():
    """Huvudtextens sidor: {tryckt sidnummer: (text läkt, text med streck)}."""
    karta = dict(rad.split() for rad in KARTA.read_text().splitlines() if rad.strip())
    forsta, sista = int(karta["main"]), int(karta["back"])
    ra = subprocess.run(["pdftotext", *BESKAR, str(PDF), "-"],
                        capture_output=True, text=True, check=True).stdout
    ut = {}
    for fys, text in enumerate(ra.split("\f"), start=1):
        if not (forsta < fys <= sista):
            continue
        text = text.replace("­", "").replace("’", "'")
        lakt = re.sub(r"\s+", " ", re.sub(r"-\n", "", text))
        streck = re.sub(r"\s+", " ", re.sub(r"-\n", "-", text))
        ut[fys - forsta] = (lakt, streck)
    return ut


def monster(form):
    """Reguljärt uttryck för en sökform."""
    form = form.strip()
    stam = form.endswith("*")
    if stam:
        form = form[:-1]
    delar = [re.escape(d) for d in re.split(r"[\s\-]+", form) if d]
    kropp = r"[\s\-–]+".join(delar)
    slut = r"\w*" if stam else r"(?:e?s|'s)?"
    flaggor = 0 if any(c.isupper() for c in form) else re.IGNORECASE
    return re.compile(r"(?<![\w])" + kropp + slut + r"(?![\w])", flaggor)


def ordlista():
    uppslag = defaultdict(list)   # (huvudord, underord) -> [mönster]
    se = []                       # (huvudord, mål)
    for nr, rad in enumerate(ORDLISTA.read_text(encoding="utf-8").splitlines(), 1):
        rad = rad.strip()
        if not rad or rad.startswith("#"):
            continue
        if "=>" in rad:
            a, b = (d.strip() for d in rad.split("=>", 1))
            se.append((a, b))
            continue
        if "->" in rad:
            former, mal = (d.strip() for d in rad.split("->", 1))
        else:
            former, mal = rad, rad.split(";")[0].strip().rstrip("*")
        huvud, _, under = (d.strip() for d in mal.partition("!"))
        if not huvud:
            sys.exit(f"indexwords.txt rad {nr}: uppslagsord saknas")
        for form in former.split(";"):
            if form.strip():
                uppslag[(huvud, under)].append(monster(form))
    return uppslag, se


def spann(nummer):
    """[3, 4, 5, 9] -> '\\hyperpage{3--5}, \\hyperpage{9}'."""
    ut, i = [], 0
    nummer = sorted(nummer)
    while i < len(nummer):
        j = i
        while j + 1 < len(nummer) and nummer[j + 1] == nummer[j] + 1:
            j += 1
        if j == i:
            ut.append(f"\\hyperpage{{{nummer[i]}}}")
        elif j == i + 1:
            ut.append(f"\\hyperpage{{{nummer[i]}}}, \\hyperpage{{{nummer[j]}}}")
        else:
            ut.append(f"\\hyperpage{{{nummer[i]}--{nummer[j]}}}")
        i = j + 1
    return ", ".join(ut)


def nyckel(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", "", s.lower()), s


def tex(s):
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def main():
    kontroll = "--kontroll" in sys.argv
    if not (ORDLISTA.exists() and PDF.exists() and KARTA.exists()):
        print("index: ordlista, pdf eller sidkarta saknas; inget index")
        return 0
    text = sidor()
    uppslag, se = ordlista()
    traffar = {}
    for nyck, mons in uppslag.items():
        traffar[nyck] = [n for n, (a, b) in text.items()
                         if any(m.search(a) or m.search(b) for m in mons)]
    tomma = sorted(k for k, v in traffar.items() if not v)

    if kontroll:
        for (h, u), v in sorted(traffar.items(), key=lambda kv: nyckel(kv[0][0] + kv[0][1])):
            print(f"{len(v):4d}  {h}{'!' + u if u else ''}")
        print(f"\n{len(tomma)} utan träff:")
        for h, u in tomma:
            print(f"      {h}{'!' + u if u else ''}")
        return 0

    huvud = defaultdict(lambda: {"sidor": [], "under": {}, "se": []})
    for (h, u), v in traffar.items():
        if not v:
            continue
        if u:
            huvud[h]["under"][u] = v
        else:
            huvud[h]["sidor"] = v
    for a, b in se:
        if b.partition("!")[0] in huvud:
            huvud[a]["se"].append(b.replace("!", ", "))

    rader = ["% Skrivs av tools/gor_index.py ur indexwords.txt. Ändra inte för hand.",
             "\\begin{bokindex}"]
    bokstav = None
    for h in sorted(huvud, key=nyckel):
        b = (nyckel(h)[0][:1] or "#").upper()
        if b != bokstav:
            if bokstav is not None:
                rader.append("\\idxspace")
            bokstav = b
        post = huvud[h]
        delar = [spann(post["sidor"])] if post["sidor"] else []
        if post["se"]:
            delar.append("\\idxsee{" + tex("; ".join(post["se"])) + "}")
        rader.append(f"\\idxentry{{{tex(h)}}}{{{', '.join(delar)}}}")
        for u in sorted(post["under"], key=nyckel):
            rader.append(f"\\idxsub{{{tex(u)}}}{{{spann(post['under'][u])}}}")
    rader.append("\\end{bokindex}")
    nytt = "\n".join(rader) + "\n"

    antal = sum(1 + len(p["under"]) for p in huvud.values())
    print(f"index: {len(huvud)} huvudord, {antal} uppslag, {len(tomma)} utan träff")
    if UT.exists() and UT.read_text(encoding="utf-8") == nytt:
        return 0
    UT.write_text(nytt, encoding="utf-8")
    return 3   # ändrat: boken ska sättas en gång till


if __name__ == "__main__":
    sys.exit(main())
