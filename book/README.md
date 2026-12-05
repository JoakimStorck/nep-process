# Boken

En populärvetenskaplig bok om nep-process: simulering och metod (del I),
konstgjort liv från von Neumann till i dag (del II), modellens värld och den
verklighet den bygger på (del III), och hur världen byggdes — den icke-linjära
iterationen och arbetet med AI-stöd (del IV). Dispositionen står i
`DISPOSITION.md`.

## Principer

- **Det som blev.** Boken beskriver modellen som den är, inte krönikan över
  dess ändringar. Historik tas med bara där den förklarar ett vägval; en och
  annan återvändsgränd får plats. `KRONIKA.md` är råmaterial, inte förlaga.
- **En bildningsresa.** Varje del av modellen beskrivs tillsammans med en
  initierad genomgång av hur motsvarande fenomen fungerar i naturen.
- **Populärvetenskap, inte dokumentation.** Centrala formler får stå i
  löptexten, sparsamt. Modellens fullständiga beskrivning finns i `docs/`.
- **Författarens röst.** All löptext skrivs av författaren. Underlaget är
  material, inte text.
- **Läget.** Modellen ändras medan boken skrivs. Varje kapitel märker vilken
  patch det beskriver (`\laget{0417}`), och statusorden från grunddokumenten
  (Byggt, Mätt, Beslutat, Förslag, Falsifierat) får följa med in i boken
  (`\status{Förslag}`).

## Katalogerna

| sökväg | innehåll |
|---|---|
| `bok.tex` | huvudfilen: KOMA `scrbook`, LuaLaTeX, babel svenska, biblatex/biber |
| `kapitel/` | en `.tex` per kapitel (författarens text); `innehall.tex` binder ihop dem |
| `underlag/` | en `.md` per kapitel: material ur grunddokument, kod och källor (mallen i `underlag/README.md`) |
| `litteratur.bib` | **genererad** ur `refs/README.md` av `verktyg/refs_till_bib.py`; redigeras inte för hand |
| `bok-egen.bib` | källor som bara boken behöver (främst del II) |
| `figurer/` | färdiga figurer som boken inkluderar |
| `figurskript/` | skripten som gör figurerna ur `runs/` och koden, ett per figur, namngivna efter figurens id (`17-1-ljuset-i-bestandet.py`) |
| `verktyg/` | `skapa_skelett.py` (dispositionen → kapitelfiler), `refs_till_bib.py` |

## Bygga

    cd book && make          # latexmk -lualatex; bib-filen görs om när refs/README.md ändrats
    make bib                 # bara bib-filen
    make rent                # ta bort byggfiler

Allt som behövs finns i TeX Live på referensmaskinen (lualatex, biber,
KOMA-Script). `\utkastfalse` i `bok.tex` döljer arbetsanteckningarna (`\anm{…}`).

## Källor och citat

Nyckeln är refs-filens namn utan ändelse: `\textcite{muller-2013}`,
`\parencite[tabell 5]{muller-2013}`. Källor som förankrar något i modellen
hör hemma i `refs/` och `refs/README.md` enligt regeln där; källor som bara
boken behöver läggs i `bok-egen.bib`.

## Figurer

Figurer ur modellen görs av skript, så att de kan göras om när modellen
ändras. Ett skript läser körningar i `runs/` (som inte versionshanteras)
eller anropar modellens egna funktioner, och skriver till `figurer/`.
Skisser och scheman som ritas för hand läggs direkt i `figurer/` med källfilen
bredvid (svg). Bilder ur webbklienten kräver ett fotoläge utan HUD-text;
det finns inte ännu.
