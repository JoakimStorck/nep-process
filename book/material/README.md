# Underlaget

**Boken skrivs på engelska.** Underlaget är svenskt arbetsmaterial; kapitelutkasten i `chapters/` skrivs på engelska ur det. I utkasten står "I modellen" i miljön `inmodel` (tonad ruta med statusordet i rubriken), och figurerna anges i en eller två spalters bredd; se `book/README.md`.

En fil per kapitel, med samma namn som kapitlets textfil i `chapters/`.
Underlaget är **material för författaren**, inte bokens text och inte
modellens sanning. Där underlaget och ett grunddokument i `docs/` säger olika
saker gäller grunddokumentet, och underlaget rättas. Varje fil bär i huvudet
vilken patch den sammanställdes vid (`läget vid 0417`; i boken `\asof{0417}`); modellen fortsätter att
ändras, och det som står här kan bli inaktuellt.

Boken är populärvetenskaplig. Underlaget skrivs därför som förklarande prosa
och punktlistor, inte som formeldokumentation. Formler samlas i en avskild
ruta per avsnitt, och högst en eller två per kapitel märks som värda att bära
in i löptexten.

## Mall

```markdown
# NN Kapitlets titel — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

En eller två meningar: vad läsaren ska förstå efter kapitlet.

## X.Y Avsnittets rubrik   (samma rubriker som i chapters/NN-….tex)

**I naturen.** Initierad genomgång av hur fenomenet eller processen fungerar
i verkligheten: mekanismen, storleksordningar, klassiska fynd och namn.
Varje sakpåstående bär källa: refs-nyckel + var (`muller-2013`, tabell 5),
eller märket [allmän kunskap — källa behövs] när det inte kommer ur refs/.

**I modellen.** Hur modellen bygger det, i ord: vad som är tillstånd, vad som
räknas, i vilken takt, vad det ger. Fil och funktion inom parentes. Status
(Byggt / Mätt / Beslutat / Förslag / Falsifierat) enligt grunddokumentet.

**Förankring.** Vilka tal och former som kommer ur vilken källa
(refs-nyckel, tabell/ekvation/sida), och hur väl modellen träffar facit.

**Friheter.** Tekniska förenklingar, kalibrerade konstanter (mot vad),
valda tal utan källa, och konstnärliga konventioner.

**Vägval.** Bara när historien förklarar varför det blev som det blev:
högst ett par meningar, med patchnummer. Ingen krönika.

> **Formler för referens.** De som hör till avsnittet, med enheter.
> Märk med ★ den som kan stå i löptexten.

## Figurer

| id | figur | typ | bredd | underlag i repot | läge |
|---|---|---|---|---|---|
| 17.1 | … | schema / diagram / bild | 1 spalt / 2 spalter | skript, data eller körning | finns / går att göra / måste ritas |

## Ännu inte i modellen

Kort: vad kapitlets område saknar, enligt grunddokumentens Förslag och
"Vad som inte görs".

## Källor i kapitlet

Refs-nycklarna som används, och källor som saknas men behövs.
```

## Citeringsnycklar

Nyckeln i `references.bib` är refs-filens namn utan ändelse:
`refs/muller-2013.pdf` → `\cite{muller-2013}`. Källor utan fil får en nyckel
efter samma regel (`förstaförfattare-år`). Bib-filen genereras av
`tools/refs_to_bib.py` ur `refs/README.md`.
