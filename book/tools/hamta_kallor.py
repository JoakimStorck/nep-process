"""Hämtar fritt tillgängliga fulltexter till ../refs/inkommande/.

Kör från book/:  python3 tools/hamta_kallor.py [nyckel ...]

För varje citerad källa utan fil (i refs/ eller refs/inkommande/) slås
DOI:n upp i OpenAlex, som anger om en fri version finns och var. Pdf:en
sparas som ../refs/inkommande/<nyckel>.pdf om svaret verkligen är en pdf.
Poster utan DOI prövas mot sin url om den pekar på en pdf. Utfallet per
nyckel skrivs till ../refs/inkommande/hamtlogg.tsv (läggs till, skrivs
aldrig över), så att en omkörning hoppar över det som redan prövats.

Ingenting annat än DOI och url skickas ut. En hämtad fil är inte granskad:
den får märket ‡ i utkastet tills stället lästs mot den.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
import kallstatus as K

UT = "../refs/inkommande"
LOGG = os.path.join(UT, "hamtlogg.tsv")
AGENT = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) reference-fetcher/1.0"}


def hamta(url, tak=60_000_000):
    req = urllib.request.Request(url, headers=AGENT)
    with urllib.request.urlopen(req, timeout=40) as svar:
        return svar.read(tak)


def oa_adresser(doi):
    url = "https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi, safe="/")
    post = json.loads(hamta(url))
    ut = []
    for plats in [post.get("best_oa_location")] + (post.get("locations") or []):
        if plats and plats.get("is_oa") and plats.get("pdf_url") and plats["pdf_url"] not in ut:
            ut.append(plats["pdf_url"])
    return ut


def main():
    boken, modell, cit = K.poster("book-extra.bib"), K.poster("references.bib"), K.citeringar()
    finns = K.filer(K.REFS) | K.filer(UT)
    provade = set()
    if os.path.exists(LOGG):
        provade = {rad.split("\t")[0] for rad in open(LOGG, encoding="utf-8")}
    vill = sys.argv[1:] or sorted(k for k in cit if k not in finns and k not in provade)
    with open(LOGG, "a", encoding="utf-8") as logg:
        for nyckel in vill:
            falt = boken.get(nyckel) or modell.get(nyckel) or {}
            adresser, utfall = [], "ingen fri version funnen"
            try:
                if falt.get("doi"):
                    adresser = oa_adresser(falt["doi"])
                elif falt.get("url", "").lower().split("?")[0].endswith(".pdf"):
                    adresser = [falt["url"]]
                else:
                    utfall = "ingen doi och ingen pdf-url"
            except Exception as fel:
                utfall = f"uppslaget misslyckades: {type(fel).__name__}"
            for adress in adresser[:4]:
                try:
                    data = hamta(adress)
                    if data[:5] == b"%PDF-" and len(data) > 20_000:
                        with open(os.path.join(UT, nyckel + ".pdf"), "wb") as f:
                            f.write(data)
                        utfall = f"hämtad\t{adress}"
                        break
                    utfall = "svaret var inte en pdf"
                except Exception as fel:
                    utfall = f"hämtningen misslyckades: {type(fel).__name__}"
                time.sleep(1)
            logg.write(f"{nyckel}\t{utfall}\n")
            logg.flush()
            print(nyckel, utfall.split("\t")[0], flush=True)
            time.sleep(0.5)


if __name__ == "__main__":
    main()
