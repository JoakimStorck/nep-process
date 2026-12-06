"""Källornas läge: vad boken citerar, och vad som är hämtat och granskat.

Kör från book/:  python3 tools/kallstatus.py   (görs av `make`)

Ägare och härlett:
  - `kallor.tsv` äger läsnivån och granskningen för posterna i
    `book-extra.bib`. Den redigeras för hand (eller av ett källpass).
  - Om fulltexten finns avgörs av filerna: `../refs/<nyckel>.pdf|.txt`
    (hämtad och införd) eller `../refs/inkommande/<nyckel>.pdf|.txt`
    (hämtad, inte genomgången).
  - `KALLOR.md` och `kallstatus.tex` är härledda och skrivs om helt här.

Märket i utkastet (kallstatus.tex):
  †  ingen fulltext i refs/
  ‡  fulltext finns, men stället är inte granskat mot den
  inget märke: fulltext i refs/ och granskad. Källorna i references.bib
  (modellens, ur refs/README.md) räknas som granskade när filen finns.
"""
import glob
import os
import re

REFS = "../refs"
NIVAER = ("fulltext", "hamtverktyg", "sammanfattning", "post", "okand")


def poster(fil):
    text = open(fil, encoding="utf-8").read()
    ut = {}
    for nyckel, kropp in re.findall(r"^@\w+\{([^,\s]+),(.*?)^\}", text, re.M | re.S):
        falt = {}
        for namn, varde in re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", kropp, re.M):
            falt[namn.lower()] = varde
        ut[nyckel] = falt
    return ut


def citeringar():
    """nyckel -> sorterad lista av kapitelnummer som citerar den."""
    ut = {}
    for fil in sorted(glob.glob("chapters/*.tex")):
        kap = os.path.basename(fil).split("-")[0]
        text = open(fil, encoding="utf-8").read()
        for m in re.finditer(r"\\(?:paren|text)cites?\*?((?:\[[^\]]*\])*\{[^}]*\})+", text):
            for grupp in re.findall(r"\{([^}]*)\}", m.group(0)):
                for nyckel in grupp.split(","):
                    ut.setdefault(nyckel.strip(), set()).add(kap)
    return {k: sorted(v) for k, v in ut.items()}


def filer(katalog):
    if not os.path.isdir(katalog):
        return set()
    return {os.path.splitext(f)[0] for f in os.listdir(katalog)
            if f.endswith((".pdf", ".txt"))}


def tsv():
    ut = {}
    if os.path.exists("kallor.tsv"):
        for rad in open("kallor.tsv", encoding="utf-8"):
            if rad.startswith("#") or not rad.strip():
                continue
            d = rad.rstrip("\n").split("\t") + [""] * 5
            ut[d[0]] = dict(niva=d[1] or "okand", ursprung=d[2], granskad=d[3], anm=d[4])
    return ut


def kort(falt):
    forf = re.sub(r"[{}\\\"']", "", falt.get("author", falt.get("editor", "")))
    delar = [d.strip() for d in forf.split(" and ")]
    forst = delar[0].split(",")[0] if "," in delar[0] else delar[0].split(" ")[-1]
    if len(delar) == 2:
        forst += " & " + (delar[1].split(",")[0] if "," in delar[1] else delar[1].split(" ")[-1])
    elif len(delar) > 2:
        forst += " m.fl."
    ar = falt.get("year", falt.get("date", "u.å."))[:4]
    titel = re.sub(r"[{}\\]", "", falt.get("title", ""))
    if len(titel) > 70:
        titel = titel[:67] + "…"
    return f"{forst} ({ar}). {titel}".replace("|", "/")


def lank(falt):
    if falt.get("doi"):
        return f"[doi](https://doi.org/{falt['doi']})"
    if falt.get("url"):
        return f"[url]({falt['url']})"
    return ""


def main():
    modell = poster("references.bib")
    boken = poster("book-extra.bib")
    cit = citeringar()
    inne, inkommande = filer(REFS), filer(os.path.join(REFS, "inkommande"))
    lage = tsv()

    rader, marken = [], {}
    for nyckel in sorted(set(cit) | set(boken)):
        ar_modell = nyckel in modell and nyckel not in boken
        falt = modell.get(nyckel) or boken.get(nyckel) or {}
        l = lage.get(nyckel, dict(niva="okand", ursprung="", granskad="", anm=""))
        fil = "refs" if nyckel in inne else ("inkommande" if nyckel in inkommande else "")
        if ar_modell:
            niva, granskad = ("fulltext" if fil == "refs" else "post"), ("modellen" if fil == "refs" else "")
        else:
            niva, granskad = l["niva"], l["granskad"]
        if fil == "refs" and granskad:
            marke = ""
        elif fil:
            marke = "‡"
        else:
            marke = "†"
        if nyckel in cit and marke:
            marken[nyckel] = marke
        rader.append(dict(nyckel=nyckel, kap=cit.get(nyckel, []), kort=kort(falt), niva=niva,
                          fil=fil, granskad=granskad, marke=marke, lank=lank(falt),
                          vem="modellen" if ar_modell else "boken", anm=l["anm"],
                          ursprung="" if ar_modell else l["ursprung"]))

    cite = [r for r in rader if r["kap"]]
    with open("KALLOR.md", "w", encoding="utf-8") as ut:
        w = lambda s="": ut.write(s + "\n")
        w("# Bokens källor: läget")
        w()
        w("*Härledd fil. Skrivs om av `tools/kallstatus.py` vid varje `make`; redigera")
        w("`kallor.tsv` (läsnivå, granskning) eller lägg filen i `refs/`. Arbetsgången")
        w("står i `README.md` under Källor.*")
        w()
        w("## Sammanfattning")
        w()
        w("| | antal |")
        w("|---|---|")
        w(f"| citerade källor | {len(cite)} |")
        w(f"| … granskade mot fulltext i `refs/` (inget märke) | {sum(1 for r in cite if not r['marke'])} |")
        w(f"| … fulltext finns, inte granskad (‡) | {sum(1 for r in cite if r['marke'] == '‡')} |")
        w(f"| … ingen fulltext hos oss (†) | {sum(1 for r in cite if r['marke'] == '†')} |")
        w(f"| poster i `book-extra.bib` som ingen text citerar | {sum(1 for r in rader if not r['kap'])} |")
        w()
        w("Läsnivån hos de citerade källor som saknar fil (vad ett källpass har läst")
        w("på nätet; ingen fil är sparad och ingen människa har sett texten):")
        w()
        w("| läsnivå | antal |")
        w("|---|---|")
        for n in NIVAER:
            w(f"| {n} | {sum(1 for r in cite if r['marke'] == '†' and r['niva'] == n)} |")
        w()
        w("## Per kapitel")
        w()
        w("| kapitel | citerade | utan märke | ‡ | † |")
        w("|---|---|---|---|---|")
        for kap in sorted({k for r in cite for k in r["kap"]}):
            mina = [r for r in cite if kap in r["kap"]]
            w(f"| {kap} | {len(mina)} | {sum(1 for r in mina if not r['marke'])} | "
              f"{sum(1 for r in mina if r['marke'] == '‡')} | {sum(1 for r in mina if r['marke'] == '†')} |")
        w()
        w("## Att hämta och granska: citerade källor med märke")
        w()
        w("Sorterade så att de som bär mest kommer först: flest kapitel, sedan nyckel.")
        w()
        w("| | nyckel | kapitel | källa | läsnivå | fil | länk | anm. |")
        w("|---|---|---|---|---|---|---|---|")
        for r in sorted((r for r in cite if r["marke"]), key=lambda r: (-len(r["kap"]), r["nyckel"])):
            niva = r["niva"] + (" (gissad)" if r["ursprung"] == "gissad" else "")
            w(f"| {r['marke']} | `{r['nyckel']}` | {', '.join(r['kap'])} | {r['kort']} | {niva} | "
              f"{r['fil'] or '–'} | {r['lank']} | {r['anm']} |")
        w()
        w("## Granskade")
        w()
        w("| nyckel | kapitel | källa | granskad |")
        w("|---|---|---|---|")
        for r in cite:
            if not r["marke"]:
                w(f"| `{r['nyckel']}` | {', '.join(r['kap'])} | {r['kort']} | {r['granskad']} |")
        w()
        w("## Poster som ingen text citerar")
        w()
        w(", ".join(f"`{r['nyckel']}`" for r in rader if not r["kap"]) or "Inga.")

    with open("kallstatus.tex", "w", encoding="utf-8") as ut:
        ut.write("% Härledd av tools/kallstatus.py. Redigera inte.\n")
        for nyckel in sorted(marken):
            ut.write("\\csdef{kalla@%s}{%s}\n" % (nyckel, "\\dag" if marken[nyckel] == "†" else "\\ddag"))

    saknar_rad = sorted(k for k in boken if k not in lage)
    print(f"källor: {len(cite)} citerade, {sum(1 for r in cite if not r['marke'])} granskade, "
          f"{sum(1 for r in cite if r['marke'] == '‡')} ‡, {sum(1 for r in cite if r['marke'] == '†')} †")
    if saknar_rad:
        print(f"  {len(saknar_rad)} poster i book-extra.bib saknar rad i kallor.tsv: {', '.join(saknar_rad[:8])}"
              + (" …" if len(saknar_rad) > 8 else ""))


if __name__ == "__main__":
    main()
