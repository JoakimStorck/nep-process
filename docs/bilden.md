# Bilden — landskapet sett från en plats

Grunddokument för visningen som mätinstrument: stillbilder av landskapet och
floran från en vald kameraposition. Viewerns karta ovanifrån
(`viewer_pygame.py`, `viewframe.py`) har sin historik i KRONIKA.md under
"ögat"; det här dokumentet gäller bilden från marken och från godtycklig
kamera.

Status per avsnitt: *Byggt*, *Mätt*, *Beslutat*, *Förslag*, *Falsifierat*.

---

## 1. Syfte — *Beslutat* (28 november)

**Bilden är ett mätinstrument.** Tabellerna säger hur mycket som står i en
cell; bilden säger om det ser ut som en flora. "Ser det ut som en gräsmark,
med buskar i det öppna och stam under kronan i beståndet?" är en prövning
som ingen kvantil ger, och den fångar fel i proportionerna — höjd mot bredd,
bladyta mot massa, hur tätt det står — som syns direkt för ögat men gömmer
sig i en medelvärdesrad.

**Nu: stillbilder från valda platser.** Ett fristående skript,
`platsbild.py`, kör ett scenario, sparar ett underlag och ritar bilder ur
det från en eller flera kameror. Det läser simuleringen men skriver inget i
den: banan är bitidentisk med och utan bilden.

**Senare, inte nu: in i viewern.** Ett perspektiv i realtid kräver nytt
protokoll i `viewframe.py`, plantrader över tråden och en ritare som klarar
femton bildrutor i sekunden. Det är inte värt kraften förrän bilden har visat
vad den kan mäta. Det som ska återanvändas då är plantans geometri (avsnitt
3), och den hålls därför som en egen funktion.

---

## 2. Vad bilden får visa — *Beslutat*

**Bara modellens storheter, och konventionerna utskrivna.** Bilden får inte
försköna: det modellen inte har ritas efter en uttalad konvention, och
bildens textrad räknar upp de konventioner som gällde.

| det som ritas | källa | status |
|---|---|---|
| terrängens höjd | `world.elevation`, längdenheten 10 m | modellens |
| sjö, fåra, hav | `wet_kind` (samma klassning som viewern), yta = botten + vattendjup | modellens |
| markens färg | markfukt och förna per cell | modellens |
| plantorna en och en | massa, rotmassa, strukturandel, bladunderskott | modellens |
| täckningen | `1 − exp(−k Λ)` per cell ur ljuspassets `Λ` och `k` | modellens |
| djuren | position och kroppsmassa | modellens |
| plantans höjd | Niklas & Enquist 2001 | **konvention** tills steg 4 |
| kronans bas | noll: allt är buske eller tuva | **konvention** tills kronan |
| buske eller tuva | `s ≥ 0,5` | **konvention**, styr bara ritningen |
| plats inom cellen | utströdd ur organismens id | **konvention**; modellen har ingen |
| djurets kroppsform | ellips, längd `0,33 · M^(1/3)` m | **konvention** |
| sol, himmel, dis | fast sol, dis med skalan 2,5 km | **konvention** |

---

## 3. Plantans geometri — *Förslag*, byggd som ritkonvention

`platsbild.vaxtgeometri` ger höjd, kronradie och bladandel per planta:

- **Höjden** `L = 2,58 · M^0,264` m (Niklas & Enquist 2001,
  `refs/niklas-2001.pdf`, alla växter), med `M` plantans massa i kg.
  Modellens egen höjd i ljuspasset, `m · s`, har ingen längdenhet. När steg 4
  bygger höjden i `phenotype.py` läser bilden den i stället.
- **Kronans yta** är plantans bladandel av cellens täckta yta:
  `A = (1 − exp(−k Λ_cell)) · 100 m² · Λ_p / Λ_cell`, med `Λ` i cellareor som
  i ljuspasset. Det är modellens egen storhet — andelen ljus som inte når
  marken — så bilden visar täckningen modellen räknar med, inte en uppfunnen
  krondiameter. Med `--sla-m2` går samma tillstånd att rita med en annan
  specifik bladarea, till exempel Wrights 20 m²/kg mot modellens 182, för att
  se vad steg 6 ändrar.
- **Formen**: styv stam ritas som buske med blad från marken, böjlig som tuva
  av strån. Betade plantor ritas glesare och brunare efter bladandelen
  `blad / (skott · (1 − s))`.

Klasserna buske och tuva finns bara i bilden. Dynamiken har dem inte, i
enlighet med `docs/vaxternas-livscykel.md` 10.3 och 11.

---

## 4. Ritaren — *Byggt* (0264)

- **Kamera**: cell (rad, kolumn), ögonhöjd över marken i meter, riktning i
  kompassgrader i rutnätet (0 mot ökande rad), lutning över horisonten,
  vågrät bildvinkel. Från marken eller uppifrån med samma parametrar.
- **Terrängen** trianguleras mellan cellcentrum (Delaunay) inom 48 % av
  världens minsta utsträckning; torusen vecklas ut kring kameran.
- **Detaljnivå**: inom 160 m ritas plantorna en och en och marken visar jord
  och förna; längre bort bär markens färg cellens täckning.
- **Målarordning** med delade triangler nära kameran, så att plantorna inte
  försvinner bakom marken de står på. Inget djupbuffert — fel i ordningen
  kan förekomma vid branta kanter.
- **En liten karta** i hörnet visar kamerans plats och riktning.

---

## 5. Vad bilderna ska pröva — *Förslag*

- Florans proportioner med dagens tal: höjd, täckning och hur tätt det står.
  Förutsägelse ur `vaxternas-livscykel.md` 10.1–10.2: plantor på en dryg kilo
  med höjd på 2–3 m och en täckning nära ett, alltså ett buskage snarare än
  en gräsmark.
- Samma tillstånd med `--sla-m2 20`: vad Wrights bladekonomi gör med bilden
  innan steg 6 byggs.
- Var betet syns: glesa, bruna plantor kring djuren.
- Floran i fåror och sjökanter.

### 5.1 Första bilderna — *Mätt* (0264)

`f6-256` frö 1, månad 150 (mitt på året), utan djur, som dog ut kring tick
3 000 i det fröet. Bilderna ligger i `runs/bild/`.

- **Uppifrån** ser landet ut som ett glest buskland eller en torr savann:
  spridda kronor över bar jord. Median 3 plantor och 23 g/m² per landcell.
  Förutsägelsen om ett slutet buskage höll alltså inte, för massan är för
  låg. Det är bladytan, inte massan, som får landet att se bevuxet ut.
- **Från marken** står kronor på 2–6 m, upp till tio meter breda och
  platta. En planta på 37 kg tar 95 % av sin cell.
- **Med Wrights 20 m²/kg** faller täckningen till 3–4 %: smala pelare i bar
  jord. Det är inte steg 6:s jämvikt, där massan väntas stiga, men det visar
  att dagens grönska bärs av den uppblåsta bladytan.

### 5.2 Med verklig bladyta — *Mätt* (29 november, efter 0268)

Samma scenario, frö och månad som 5.1, med ljuset ur instrålningen (0267)
och Wrights bladyta (0268). Bilderna ligger i `runs/bild/f6-0268-*.png`.

```
                      5.1 (före steg 6)   5.2 (efter 0268)
plantor                   196 000             201 000
plantor per landcell        3 (median)          3
stående g/m², median        23                  19
stående g/m², medel         48                  46
täckning, medel landcell    0,32                0,05
djur vid månad 150           0                 164
```

- **Uppifrån** syns bar jord med glest strödda, smala kronor. Det liknar en
  halvöken eller en gles buskstäpp, inte en gräsmark. Den gröna ton som
  bilden i 5.1 hade var den uppblåsta bladytan.
- **Från marken** står några få kronor på 2–6 m med långt emellan. Ljusfångsten
  kring kameran är 10–15 %.
- **Faunan lever** i det här fröet, med 164 djur, mot noll i 5.1.

Bilden bekräftar 10.2a med ögat. Med verkliga proportioner har floran en
tiondel av en gräsmarks massa, och det är näringen som håller den där.

---

## 6. Vad som inte görs

- **Realtid och integrering i viewern**, tills stillbilden har visat sitt
  värde (avsnitt 1).
- **Nya fält i världen eller i store:n för bildens skull.** Bilden läser det
  som finns; det som saknas ritas som konvention eller byggs i dynamiken av
  egna skäl.
- **Försköning.** Ingen textur, inget gräs eller löv som modellen inte har.
