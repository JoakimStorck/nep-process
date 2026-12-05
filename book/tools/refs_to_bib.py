"""Genererar book/references.bib ur refs/README.md.

Kör från book/:  python3 tools/refs_to_bib.py

refs/README.md är källförteckningen och förblir sanningen om källorna; bib-
filen är härledd och skrivs om helt vid varje körning. Redigera därför inte
references.bib för hand: rätta raden i refs/README.md, eller lägg en källa som
bara boken behöver (del II) i book-extra.bib.

Nyckeln är refs-filens namn utan ändelse (`refs/muller-2013.pdf` →
`muller-2013`). En källa utan fil får en nyckel efter samma namngivningsregel
(förstaförfattare-år, gemener, ASCII). Fältet `keywords` bär `finns` när
fulltexten ligger i refs/, annars `saknas`.

Tolkningen är heuristisk: referensen förväntas ha formen
`Författare (År). Titel. *Tidskrift* volym: sidor`, eller med boktiteln i
kursiv direkt efter året. Rader som inte passar rapporteras på stderr och
hoppas över.
"""
import re
import sys
import unicodedata

KALLA = "../refs/README.md"
UT = "references.bib"


def engelsk_not(text):
    """Boknoten ur refs/README.md utan svenska kommentarer: parenteser bort,
    upplaga och sidor till engelsk form. Svenska anteckningar om filen (hur den
    hämtades, om den är skannad) hör inte hemma i bokens litteraturlista."""
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"(\d+):a uppl\.", lambda m: f"{m.group(1)}{'nd' if m.group(1) == '2' else 'th'} edn.", text)
    text = re.sub(r"\bs\. (\d)", r"pp. \1", text)
    text = re.sub(r"\bRom\b", "Rome", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.;")
    return text

RAD = re.compile(r"^\|\s*(`(?P<fil>[^`]+)`|—|-)\s*\|\s*(?P<ref>[^|]+?)\s*\|\s*(?P<forankrar>[^|]*?)\s*\|\s*(?P<status>[^|]*?)\s*\|\s*$")
REF = re.compile(r"^(?P<forf>.+?)\s*\((?P<ar>\d{4})[a-z]?\)\.\s*(?P<rest>.+)$")
VOLSID = re.compile(r"(?P<vol>\d+)(?:\((?P<nr>[^)]+)\))?:\s*(?P<sid>[A-Za-z]*\d+(?:[–-]\d+)?)")


def ascii_nyckel(text):
    text = text.lower().replace("å", "a").replace("ä", "a").replace("ö", "o").replace("ü", "o")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text)


def initialer(tok):
    """'DWH' → 'D. W. H.', 'J-S' → 'J.-S.', 'RMcN' → 'R. McN.'"""
    delar = re.findall(r"[A-ZÅÄÖÉ][a-z]*|-", tok)
    ut = ""
    for d in delar:
        if d == "-":
            ut = ut.rstrip() + "-"
        else:
            ut += d + ". "
    return ut.strip()


def ar_initialer(tok):
    return bool(re.fullmatch(r"[A-ZÅÄÖÉ](?:[A-ZÅÄÖÉ]|-[A-ZÅÄÖÉ]|Mc[A-Z])*", tok))


def forfattare(text):
    andra = False
    text = text.strip().rstrip(",")
    if text.endswith("m.fl."):
        andra, text = True, text[:-5].strip().rstrip(",")
    namn = []
    for del_ in [d.strip() for d in text.split(",") if d.strip()]:
        tok = del_.split()
        if len(tok) >= 2 and ar_initialer(tok[-1]):
            namn.append(f"{' '.join(tok[:-1])}, {initialer(tok[-1])}")
        else:
            namn.append("{" + del_ + "}")
    if andra:
        namn.append("others")
    return " and ".join(namn)


def latex(text):
    text = text.replace("\\", "").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")
    return re.sub(r"\*([^*]+)\*", r"\\emph{\1}", text)


def tolka(ref):
    m = REF.match(ref)
    if not m:
        return None
    forf, ar, rest = m.group("forf"), m.group("ar"), m.group("rest")
    post = {"author": forfattare(forf), "year": ar}
    if rest.startswith("*"):  # bok eller rapport: titeln i kursiv
        t = re.match(r"\*(?P<titel>[^*]+)\*[.,]?\s*(?P<resten>.*)$", rest)
        post["title"] = t.group("titel").rstrip(".")
        post["note"] = engelsk_not(t.group("resten"))
        return "book", post
    t = re.match(r"(?P<titel>.+?)\.\s+(?:I\s+(?P<red>.+?)\s+)?\*(?P<tidskrift>[^*]+)\*\s*(?P<resten>.*)$", rest)
    if not t:
        post["title"] = rest
        return "misc", post
    post["title"] = t.group("titel")
    resten = t.group("resten")
    if t.group("red"):  # kapitel i en bok
        post["booktitle"] = t.group("tidskrift")
        post["editor"] = t.group("red").replace("(red.)", "").strip()
        post["note"] = engelsk_not(resten.lstrip(", "))
        return "incollection", post
    post["journaltitle"] = t.group("tidskrift").strip().rstrip(",")
    v = VOLSID.search(resten)
    if v:
        post["volume"] = v.group("vol")
        if v.group("nr"):
            post["number"] = v.group("nr")
        post["pages"] = v.group("sid").replace("-", "--").replace("–", "--")
    doi = re.search(r"doi:\s*(10\.\S+?)[),;]?(?:\s|$)", resten)
    if doi:
        post["doi"] = doi.group(1)
    return "article", post


def main():
    poster, sedda = [], set()
    for nr, rad in enumerate(open(KALLA, encoding="utf-8"), 1):
        m = RAD.match(rad.strip())
        if not m or m.group("ref") in ("referens",) or set(m.group("ref")) <= set("-|"):
            continue
        tolkat = tolka(m.group("ref"))
        if not tolkat:
            print(f"rad {nr}: tolkas inte: {m.group('ref')[:80]}", file=sys.stderr)
            continue
        typ, post = tolkat
        if m.group("fil"):
            nyckel = re.sub(r"\.(pdf|txt)$", "", m.group("fil"))
        else:
            forsta = post["author"].split(",")[0].strip("{} ")
            nyckel = f"{ascii_nyckel(forsta)}-{post['year']}"
        if nyckel in sedda:
            continue
        sedda.add(nyckel)
        post["keywords"] = "finns" if "finns" in m.group("status") else "saknas"
        falt = ",\n".join(f"  {k} = {{{latex(v) if k not in ('author', 'doi') else v}}}"
                          for k, v in post.items() if v)
        poster.append(f"@{typ}{{{nyckel},\n{falt}\n}}")
    with open(UT, "w", encoding="utf-8") as f:
        f.write("% Generated by tools/refs_to_bib.py from refs/README.md. Do not edit by hand.\n\n")
        f.write("\n\n".join(poster) + "\n")
    print(f"{len(poster)} poster till {UT}", file=sys.stderr)


if __name__ == "__main__":
    main()
