# Topografins statistik: fyra typlandskap, sextio slumpvisa rutor och modellens fält

*Försöksrapport. nep-process, P10 steg 3c (`docs/geologin-och-vattnet.md`
2.2). Skriptet är `topografi_analys.py`, och data och utskrifter ligger i
`runs/topografi/` (`typ.log`, `slump.log`, `typ.json`, `slump-60-1.json`,
`modell.json`, `spektra.png`). **Status: slutlig för den här omgången.**
Rapporten är inte gällande sanning. Det som håller står i geologin 2.2.*

---

## Sammanfattning

Planetens terräng ska vara skorpans nivå plus ett fraktalt fält (geologin
2.2). Fältets band och spektrala form skulle avgöras av en analys av verklig
topografi. Vi mätte därför jordens höjdmodell Copernicus DEM i fyra
typlandskap (30 m) och sextio slumpvis valda landrutor (90 m). Måtten var
spektrum, relief mot skala, strukturfunktioner, sjöandel och slutna
sänkor. Modellens fält, med dagens konstanter, mättes på samma sätt.

- **Hurstexponenten håller.** Reliefen växer med skalan som L^H med H =
  0,66 i median (10–90 %: 0,43–0,82). Det är samma som Gagnon m.fl. 2006
  fann för kontinenterna (0,66) och nära modellens 0,64.
- **Spektrumet fortsätter förbi 5 km.** Effekten följer en potenslag ut till
  rutans storlek, 50–100 km, utan brott. Modellen har ingenting bortom
  `lambda_max`, och dess relief planar ut vid 8 m.
- **Knäcken går åt andra hållet.** Verkliga spektra är brantare under 1 km
  (γ 3,7, modellens `beta` 1,85) än över (γ 2,8, `beta` 1,4). Modellen har
  `beta` 2,4 för de långa vågorna och 1,4 för de korta, alltså omvänt, och
  dess långa vågor är mycket brantare än landskapets.
- **Amplituden varierar, men formen nästan inte.** Reliefen på 10 km
  skiljer sig 22 gånger mellan tionde och nittionde percentilen. Inom en
  ruta är reliefens variationskoefficient på 1 km 0,74 i median, mot 0,30
  i modellens gaussiska fält. Den spektrala lutningen 1–10 km är
  okorrelerad med amplituden (r = 0,03). Multifraktaliteten i
  strukturfunktionerna är svag (ξ(1) − ξ(3)/3 = 0,05 i median).
- **Sjöarna och sänkorna.** Vattenmasken ger 2,9 % sjö i medel över rutorna
  (median 0,1 %), och 9,6 % i Bergslagen, vilket stämmer med källorna. Slutna
  sänkor djupare än 1 m täcker 3,8 % i median. I modellens fält är det 35 %.

Ett riktigt spektrum räcker troligen inte för sjöarna. Verkliga landskap är
organiserade av avrinningen, och det syns inte i ett spektrum.

---

## 1. Inledning

Mätningen i 0327 visade att det fraktala fältet, fyllt mot ett tillräckligt
brett omland, blir ungefär halva ytan sjö och saknar hav. Användaren beslöt
3 december att världen är en planet, med en skorpkomponent och ett fraktalt
fält ovanpå (`docs/varldens-skala.md` 5.4, geologin 2.2). Fältets band och
form skulle avgöras av en analys av verklig topografi.

Användaren påpekade att Sverige ensamt inte räcker, eftersom olika landskap
har olika karaktär, och godkände ett upplägg med typlandskap. Copernicus
höjdmodell finns fritt i rutor om en grad, så vi lade till ett slumpvis
urval. Frågorna var:

1. Fortsätter spektrumet förbi 5 km, och med vilken lutning?
2. Har spektrumet en knäck, och åt vilket håll?
3. Skiljer sig landskapstyperna i spektral form eller bara i amplitud?
4. Hur stor är sjöandelen och andelen slutna sänkor, jämfört med modellen?

## 2. Metod

**Data.** Copernicus DEM GLO-30 och GLO-90 hämtades från AWS (`refs/README.md`
12), en ruta om 1°×1° i taget, med vattenmasken (WBM: 1 hav, 2 sjö, 3
vattendrag). Pixeln räknas om till meter vid rutans mittlatitud. Läsningen
prövades genom att jämföra 30 m och 90 m för samma ruta: korrelationen
mellan blockmedel var 0,9995 och rms-skillnaden 2,3 m.

**Typlandskapen**, 30 m, en ruta vardera utan hav:

| typ | ruta |
|---|---|
| nedisat urberg | Bergslagen, 59° N 15° Ö |
| aktivt bergsområde | Berner Oberland och Valais, 46° N 7° Ö |
| nednött bergland, ej nedisat | Appalacherna i West Virginia, 37° N 81° V |
| sedimentslätt | High Plains i Kansas, 38° N 100° V |

**Det slumpvisa urvalet**: sextio rutor i 90 m, dragna med frö 1 ur
Copernicus rutlista. Uteslutna var Antarktis (söder om 56° S), Grönland,
rutor norr om 70° N, och rutor med mer än 1 % hav.

**Måtten** (`topografi_analys.py`):

- **Spektrum** enligt Perron m.fl. 2008 (`refs/perron-2008.pdf`, avsnitt 2):
  planet dras av, Hann-fönster, normerat så att integralen är variansen,
  och medel över logaritmiska ringar i |k|. Lutningen γ (P ∝ k^−γ) anpassas
  i tre band: 0,1 (0,18 i 90 m) till 1 km, 1–10 km och 10–50 km. Omräkningen
  till modellen: `beta` = γ/2, H = γ/2 − 1.
- **Relief mot skala**: standardavvikelsen i kvadratiska fönster med sidan
  0,3–30 km, efter att varje fönsters plan dragits av, i medel över
  fönstren. Lutningen i log-log är H. Variationskoefficienten över fönstren
  på 1 km mäter hur mycket amplituden varierar inom rutan.
- **Strukturfunktioner** S_q(r) = ⟨|Δh|^q⟩ längs rader och kolumner, med
  ξ(q) ur lutningen över 100 m – 5 km. För ett gaussiskt fält är ξ(q)/q
  konstant. Om ξ(q)/q faller med q är fältet multifraktalt (Gagnon m.fl. 2006).
- **Vatten**: sjöandelen ur vattenmasken. **Slutna sänkor**: andelen av
  ytan som ligger mer än 1 m under den fyllda höjden, med prioritetsflod
  mot rutans kant, åtta grannar.

**Modellens fält**: `terrain._modes_plan` och `_synth_plan` med de
konstanter som mättes i 0326–0327 (frö 1, `lambda_max` 5 km, `beta` 2,4,
`beta_kort` 1,4 under 240 m, `hurst` 0,64). Fältet samplades var tredje cell
(30 m) i 2048², alltså 61 km, och normerades som i
`generate_elevation_plan`.

## 3. Resultat

### 3.1 Typlandskapen (30 m)

| | Bergslagen | Alperna | Appalacherna | Kansas | modellen |
|---|---|---|---|---|---|
| γ 0,1–1 km | 2,78 | 4,37 | 4,12 | 3,55 | 4,15 |
| γ 1–10 km | 2,72 | 3,59 | 3,32 | 2,94 | (bandets slut) |
| γ 10–50 km | 2,01 | 1,60 | 2,80 | 3,36 | 5,68 (läckage) |
| relief 1 km | 6 m | 42 m | 23 m | 2 m | 2 m |
| relief 10 km | 18 m | 277 m | 90 m | 8 m | 8 m |
| relief 30 km | 37 m | 364 m | 119 m | 17 m | 8 m |
| H ur reliefen | 0,53 | 0,78 | 0,59 | 0,62 | 0,67 |
| variationskoeff., 1 km | 0,49 | 0,64 | 0,49 | 0,55 | 0,30 |
| ξ(q)/q, q = 0,5 / 3 | 0,50 / 0,49 | 0,74 / 0,73 | 0,55 / 0,57 | 0,59 / 0,50 | 0,61 / 0,61 |
| sjö | 9,6 % | 1,4 % | 0,1 % | 0,2 % | — |
| slutna sänkor > 1 m | 15,2 % | 1,8 % | 5,1 % | 1,4 % | 34,9 % |

Modellens γ i banden 1–10 och 10–50 km är inte en lutning. Bandet slutar
vid 5 km, och det som syns där är fönstrets läckage från toppen. Spektra
och relief mot skala står i `runs/topografi/spektra.png`.

Reliefen skiljer sig omkring 50 gånger mellan Alperna och Kansas, men H
ligger mellan 0,53 och 0,78. Modellens relief på 1 km är densamma som
slättens, och den växer inte över 5 km.

### 3.2 Sextio slumpvisa rutor (90 m)

| mått | median | 10–90 % |
|---|---|---|
| γ 0,18–1 km | 3,70 (`beta` 1,85, H 0,85) | 2,82–4,66 |
| γ 1–10 km | 2,79 (`beta` 1,39, H 0,39) | 2,18–3,40 |
| γ 10–50 km | 2,72 (`beta` 1,36, H 0,36) | 1,78–3,78 |
| relief 1 km | 5,3 m | 0,9–24,9 m |
| relief 10 km | 18,3 m | 4,7–100,9 m |
| H ur reliefen | 0,66 | 0,43–0,82 |
| variationskoeff., 1 km | 0,74 | 0,46–1,35 |
| ξ(0,5)/0,5 / ξ(1) / ξ(3)/3 | 0,61 / 0,58 / 0,51 | — |
| ξ(1) − ξ(3)/3 | 0,05 | −0,01–0,15 |
| sjö | 0,12 % (medel 2,94 %) | 0–3,7 % |
| slutna sänkor > 1 m | 3,8 % | 0,3–12,5 % |

Mellan rutorna korrelerar log reliefen på 1 km inte med γ i 1–10 km (r =
0,03), men väl med H ur reliefen (r = 0,56). Sjöandelen är 3,9 % i de femton
rutorna norr om 50° och 2,6 % i de övriga.

## 4. Diskussion

**H är landskapets mest robusta tal.** Median 0,66 över sextio rutor, samma
som Gagnons globala värde för kontinenterna och nära modellens `hurst` 0,64.
Reliefens normering i `terrain.py` behöver inte ändras i exponenten. Den
behöver däremot gälla utan övre gräns.

**Bandet ska inte sluta vid 5 km.** Alla rutor fortsätter som potenslag ut
till rutans storlek, och Gagnon fann skalning ända till planetens. Att
spektrumet klipptes vid `lambda_max` var en modellgräns som gjorde den
regionala reliefen för liten: 8 m på 30 km, mot 17–364 m i typlandskapen.
Fältet bör alltså gå kontinuerligt mot skorpans skala. Då blir det
skorpkomponenten som tar över vid de största skalorna, inte ett klipp.

**Knäcken är omvänd i modellen.** I landskapet är de korta vågorna branta
(γ 3,7 under 1 km): sluttningarna är släta under dalavståndet, och det är
den karakteristiska skala Perron m.fl. beskriver. Över 1 km är spektrumet
flackare (γ 2,8). Modellen gör tvärtom, med `beta` 2,4 (γ 4,8) över 240 m
och 1,4 (γ 2,8) under. Valet gjordes för att dräneringen skulle samla sig
och kustlinjen bli fransig (`terrain.py`, vid `beta_kort`), alltså för att
nå ett utfall. Mätningen visar att det inte är landskapets form. Det är
också förklaringen till spänningen mellan `beta` 2,4 (H 1,4) och `hurst`
0,64, som stått öppen sedan 0324.

**En form, en amplitud som varierar.** Formen (γ 1–10 km) är okorrelerad
med amplituden, medan amplituden spänner över mer än en storleksordning
mellan landskap och varierar starkt inom ett (variationskoefficient 0,74 mot
modellens 0,30). Det talar för ett spektrum med fast form och en amplitud
som är ett eget, långsamt varierande fält, med en mekanism: tektonisk
aktivitet och ålder, som plattorna senare kan bära. Multifraktaliteten i
strukturfunktionerna är svag i det här måttet. Gagnons C1 = 0,12 kommer
från en känsligare metod (trace moments), och vi har inte upprepat den.
Om amplitudfältet ska vara multifraktalt (Gagnons FIF-modell) eller ett
gaussiskt fält med modulerad amplitud går därför inte att avgöra här. Det
senare är enklare och fångar variationskoefficienten.

**Sänkorna är avrinningens signatur, inte spektrumets.** Verkliga landskap
har 3,8 % slutna sänkor i median, och glaciala sköldar som Bergslagen fler
(15 %, varav en del är artefakter, se nedan). Modellens fält har 35 %, och
det med ett spektrum vars korta vågor är för flacka. Ett gaussiskt fält med
rätt spektrum har fortfarande slutna sänkor överallt, eftersom inget i det
leder vatten. I verkligheten har floderna skurit ut trösklarna. Skorpans
regionala lutning hjälper (geologin 2.2), men det är inte säkert att den
räcker. Det öppna valet är om terrängen ska konditioneras hydrologiskt,
till exempel genom att trösklar skärs ut längs avrinningsvägarna med en
fysiskt motiverad regel, eller om sjöandelen får avgöras av lutningen
ensam. Det mäts när planeten är byggd.

**Förbehåll.**

- **Copernicus är en ytmodell (DSM)**, inte en markmodell. Skogens kronor och
  byggnader ingår. Det lägger till kortvågig ojämnhet och falska sänkor i
  hyggen och gläntor. Bergslagens flacka korta band (γ 2,78) och dess 15 %
  sänkor, liksom regnskogsrutan vid ekvatorn (γ 2,42, 12 % sänkor), är
  troligen delvis kronornas verk. Brantningen under 1 km i övriga rutor är
  därför snarare underskattad än överskattad. En kontroll mot en markmodell
  (FABDEM, där skog och byggnader tagits bort, eller Lantmäteriets
  laserskannade markmodell för Sverige) återstår.
- **Rutan begränsar det långa bandet** till 50–100 km, och bandet 10–50 km
  vilar på få ringar. Planetens skala, hundratals till tusentals km, är
  inte mätt här. Den kräver ETOPO 2022 och hör till skorpans kalibrering.
- **90 m-data** täcker bara 180 m – 1 km i det korta bandet.
- **Sextio rutor** ger medianer och spridning, inte en klassning efter
  landskapstyp. Urvalet är likformigt i rutor, så höga latituder, där en
  ruta är mindre, är något överrepresenterade per ytenhet.
- **Sjöarna är plana** i höjdmodellen och fylls inte av floden. Sänkorna är
  därför andelen utöver de kartlagda sjöarna.

## 5. Föreslagna åtgärder

Åtgärderna förs in i TODO P10 3c. Det som håller står i geologin 2.2.

1. **Fältets spektrum på klotet:** potenslag utan klipp vid 5 km, upp till
   skorpans skala; H 0,65; knäcken vänd, med γ omkring 3,7 under ~1 km och
   2,8 över (`beta` 1,85 och 1,4).
2. **Amplituden som eget fält**, långsamt varierande över planeten, med en
   spridning som ger reliefens 22-faldiga spännvidd mellan landskap och
   variationskoefficienten 0,7 inom ett. Mekanismen, alltså tektonik och ålder, kopplas
   till plattorna när de byggs.
3. **Kontroll mot en markmodell** för några av rutorna (FABDEM), innan
   konstanterna låses.
4. **Sänkorna och sjöarna som prov** när planeten är byggd: slutna sänkor
   mot 3,8 % (0,3–12 %) och sjöandel mot 2–4 % utan istid. Hydrologisk
   konditionering av terrängen är en fråga för användaren om provet inte
   klaras.
