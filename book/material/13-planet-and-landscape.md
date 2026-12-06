# 13 Planeten och landskapet — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Hur får en simulering på några kvadratkilometer en mark att stå på som
beter sig som en verklig: en plats på ett klot, med hav och land där
jordskorpan säger det, och en ojämnhet som har jordens statistik? Och varför
räcker inte statistiken: ett landskap är också något vattnet har skurit ut.

## 13.1 Ett utsnitt ur en planet

**I naturen.** Ett landskap är aldrig avgränsat. Vattnet i en bäck har regnat
utanför kartbladet, temperaturen bestäms av breddgraden och av havets
avstånd, och en flod får sin basnivå från ett hav som kan ligga hundratals
kilometer bort. Jordens yta har struktur på alla skalor samtidigt:
kontinenter och oceaner på tusentals kilometer, bergskedjor och slätter på
hundratals, dalgångar och åsar på kilometer, sluttningar på hundratals meter.
Gagnon, Lovejoy & Schertzer (2006) analyserade höjddata från planetens skala
ned till 50 cm och fann att samma skalningslag håller från de största skalorna
ned till omkring 40 m, utan något naturligt brott däremellan
(`gagnon-2006`, sammanfattningen). Det betyder att varje utsnitt är ett
godtyckligt fönster i en struktur som fortsätter.

Jorden är rund, men för vatten och växter är den nästan plan på en
landskapsskala. Höjden mäts mot havsytan (geoiden), som följer krökningen, så
att jorden "sjunker undan" omkring 200 m på 50 km från en tangentpunkt har
ingen betydelse för hur vattnet rinner [allmän kunskap — källa behövs].
Klimatets storskaliga gradienter är svaga på den här skalan: jordens
temperatur faller i medel med storleksordningen några tusendels grader per
kilometer mot polerna, så en region på några kilometer har i praktiken ett
klimat (`docs/varldens-skala.md` 3.1 anger 0,003 °C/km; [allmän kunskap —
källa behövs]).

**I modellen.** Världen är en planet som *beskrivs* men inte simuleras
(`docs/varldens-skala.md` 5.4, *Beslutat*; byggt i 0329–0330). Tre nivåer:

- **Klotet.** Ett terrängfrö bestämmer en hel planet med jordens radie,
  6 371 km (`terrain.KLOTETS_RADIE`, i längdenheten 10 m). Höjden är en
  funktion av punkten på klotet och räknas där den behövs; ingenting på
  planeten förändras under en körning. "Ett frö är en planet": två regioner
  med samma frö ligger på samma klot och visar samma topografi där de
  överlappar, bit för bit (mätt i 0324 och 0329).
- **Regionen.** Det som simuleras är en sexhörning av celler i
  tangentplanet vid en position (latitud, longitud) ur scenariot
  (`terrain.klot_punkter`, centralprojektion). En cell är 100 m² (en ar), och
  längdenheten är 10 m (`docs/varldens-skala.md` 1, *Beslutat*). De gällande
  scenarierna är `oppen6` (radie 36, 3 997 celler, 0,40 km²), `oppen6-256`
  (radie 147, 65 269 celler, 6,5 km²) och `oppen6-1024-utan-fauna` (radie
  591, ungefär 105 km²), alla kring samma punkt på planeten med frö 1, 30° N
  och 8,5° O.
- **Randen och omlandet.** Regionen omges av en spökring av randceller som
  bär höjd men inget liv (`Grid(rand="oppen")`, 0323), och bortom den ett
  omland där bara avrinningens bräddhöjder räknas (`drainage.omland`, 0327).
  Det som rinner ut över randen lämnar regionen och bokförs; det som sprids
  över randen (frön, rotanspråk, synfält) speglas tillbaka (0333–0335).

Klimatet läser positionens latitud som en skalär för hela regionen
(kapitel 14). Longituden läses inte av klimatet, bara av terrängen.

*Uppmätt vid 0417 för underlaget* (ur `terrain.generate_elevation` och
`drainage.build` med scenariernas parametrar, 5 december): `oppen6-256`
ligger 118–175 m över havet (median 148 m), utan hav, med 15,2 % sjö i 515
sjöar (den största 1 600 celler, 16 ha), median lutning 6,7 % och 335
mynningar ut över randen. `oppen6` ligger 138–169 m över havet med 18 % sjö.

**Förankring.** Radien är jordens. Projektionens fel är av storleksordningen
(d/R)², omkring 10⁻⁴ på 100 km (`docs/varldens-skala.md` 5.4). Gagnons
skalning utan brott (ovan) är skälet att fältets band får gå långt bortom
regionen.

**Friheter.**
- Planeten är en matematisk funktion, inte resultatet av en historia:
  plattektonik simuleras inte, och plattorna är inte byggda (*Beslutat*,
  "planeten är resultatet, inte rörelsen").
- Regionens storlek är vald efter vad maskinen orkar med fauna
  (`oppen6-256` är det största som körts med djur), inte efter något
  ekologiskt mått.
- Omlandet är 128 celler (1,4 km) i alla gällande scenarier, fast mätningen i
  0327 visade att sjöarna konvergerar först vid omkring 512 celler. Det
  fullständiga omlandet tar ungefär en minut i uppstart (0329).
- Positionen 30° N, 8,5° O är vald ur atlasen över frö 1, inte efter ett
  klimatmål. Klimatets indata för nederbörd, fukt och vind är däremot satta
  för 46–50° N (kapitel 14), så regionen bär två lägen samtidigt.
- Inget inflöde över randen: en flod kan aldrig bli större än regionens egen
  nederbörd (`docs/geologin-och-vattnet.md` 9, *Förslag* i
  `docs/varldens-skala.md` 6).

**Vägval.** Världen var först en torus, där kanterna möts. Mätningen i 5.2
(3 december) visade att sömmen blev en vattendelare och hela världen ett
slutet avrinningsområde. Torusen ersattes av ett öppet utsnitt (0323–0327),
och när ett fraktalt fält över ett oändligt plan visade sig ge varken hav
eller rimliga sjöar (0327) blev världen en planet (0329–0330).

> **Formler för referens.**
> Cellens centrumavstånd ur arean: `d = √(2A/√3)` = 10,746 m för A = 100 m².
> Sexhörningens cellantal: `3R(R + 1) + 1`.
> Krökningens nedsjunkning från en tangentplan: `h ≈ d²/(2R)` (≈ 200 m vid
> 50 km) — påverkar inte vattnet, eftersom höjden räknas mot havsytan.

## 13.2 Jordskorpan och havet

**I naturen.** Jordens höjdfördelning har två toppar: kontinenterna några
hundra meter över havet och djuphavsslätterna omkring 4 300 m under, vilket
visar att havsbottnens skorpa är av ett annat slag än kontinenternas
(Eakins & Sharman 2012, `eakins-2012`, s. 1). Förklaringen är isostasi:
skorpan flyter på manteln som is på vatten. Kontinental skorpa är tjock
(omkring 35–40 km) och lätt (granitisk, omkring 2,7 g/cm³) och flyter högt;
oceanisk skorpa är tunn (omkring 7 km) och tung (basaltisk, omkring 3,0
g/cm³) och ligger lågt [allmän kunskap — källa behövs]. Andelen land är
29 % (Eakins & Sharman, tabell 1, enligt `docs/geologin-och-vattnet.md` 2.2:
29,05 %). Mellan land och djuphav ligger kontinentalsockeln, ner till 130–200
m, och kontinentalsluttningen. Kurvans branta ändar — bergstoppar och
djuphavsgravar — kan bara hållas uppe av en dynamisk jord; på geologisk tid
skulle de eroderas bort eller fyllas med sediment (`eakins-2012`, s. 1).
Kurvan beräknas ur den globala höjdmodellen ETOPO (`amante-2009`).

**I modellen.** Höjden är summan av två fält (`terrain.generate_elevation_klot`,
*Byggt* 0330):

    höjd(p) = skorpans nivå(p) + det fraktala fältet(p)

- **Skorpans nivå** (`terrain.skorpans_hojd`) är ett mycket långvågigt fält
  på klotet, våglängder 3 000–20 000 km med amplituden ∝ λ² per mod, 512
  moder med en egen slumpföljd ur fröet. Fältets fördelning över klotets yta
  räknas i 200 000 jämnt spridda punkter (ett Fibonaccigitter), och varje
  punkt slås upp kvantil för kvantil på jordens hypsografiska kurva
  (`data/hypsometri-etopo2022.csv`). Den punkt som har 71 % av klotets yta
  under sig hamnar där 71 % av jordens yta ligger under, alltså vid kusten.
  Varje planet får därmed jordens höjdfördelning, och fröet bestämmer bara
  var kontinenterna ligger.
- **Havet är planetens.** Allt under noll som hänger ihop med omlandets
  yttre rand är hav; en sänka under noll inne på land är en sjö, som
  Kaspiska havet. Havet är världens slutliga sänka: det som når det är
  begravt.
- **Landet lutar mot kusten** av sig självt, eftersom skorpfältet växer inåt
  land. Ingen regel lägger lutningen.

*Mätt (0330), frö 1:* fem kontinenter med socklar och djuphav, 28,6 % land.
Kurvans översta procent (där jordens isar ingår) blir en högplatå i den
största kontinentens inre. Den regionala lutningen mot kusten är 0,4–2,2 m/km
vid tre platser 56–947 km från kusten.

**Förankring.** Kurvan räknades ur ETOPO 2022 (60 bågsekunder, ytan med
isarna, cellernas area ∝ cos latitud; `topografi_analys.py hypsometri`): land
29,09 % mot källans 29,05 %, landets medelhöjd 794 m. Fördelningen följer
jorden per konstruktion.

**Friheter.**
- Skorpans band (3 000–20 000 km), lutning (2) och antalet moder är valda,
  inte uppmätta (`docs/geologin-och-vattnet.md` 2.2: "Bandet och lutningen är
  valda och inte uppmätta").
- Isostasin är inte modellerad som fysik. Den är inbakad i kurvan: modellen
  lånar jordens resultat i stället för att räkna ut det ur skorpans tjocklek
  och täthet.
- Mekanismen lägger den tjockaste skorpan längst in i kontinenten, medan
  jordens bergskedjor ligger vid plattgränserna. Plattorna är beslutade som
  ett senare steg och ska bara ge relief längs gränserna (*Beslutat*, inte
  byggt).
- Om `kontinentalitet` ska härledas ur avståndet till havet är öppet; i dag
  är den en fri scenarioparameter (0,55).

**Vägval.** Ett fraktalt fält ensamt har en topp i höjdfördelningen, oavsett
hur många våglängder det har; det ger varken kontinenter eller ett hav som
hänger ihop. Utan skorpan avgjorde slumpen om en region blev land eller hav
(0329: de långa vågorna förskjuter höjden omkring 100 m). Därför delades
höjden i två fält (användarens beslut 3 december).

> **Formler för referens.**
> ★ `höjd = skorpa(p) + fält(p)`, med skorpan avbildad på den hypsografiska
> kurvan: `skorpa(p) = H_jord( andel av klotets yta under skorpfältets värde i p )`.
> Isostasi (Airy) för jämförelse, inte i modellen:
> `h = t · (ρ_mantel − ρ_skorpa) / ρ_mantel` för en skorpa av tjockleken t
> [allmän kunskap — källa behövs].

## 13.3 Landskapets ojämnhet

**I naturen.** Topografi är *självaffin*: en bit landskap ser statistiskt
likadan ut i olika förstoring om man skalar höjden svagare än längden.
Reliefen (höjdens spridning) växer med fönstrets storlek som L^H, där H är
Hurstexponenten; H < 1 betyder att landskapet blir flackare ju större bit man
ser. Gagnon m.fl. fann H = 0,66 för kontinenterna, 0,77 för
kontinentalranden och 0,46 för havsbottnen, och att topografin är
*multifraktal*: amplituden varierar från plats till plats mer än ett gaussiskt
fält medger (α 1,79, C1 0,12) (`gagnon-2006`, sammanfattningen). Perron,
Kirchner & Dietrich (2008) visade att verkliga landskap ändå har
karakteristiska skalor: effektspektrumet faller brant under en våglängd som
ungefär motsvarar sluttningens längd, så att landskapet är slätt i fin skala,
och dalar och åsar kan ligga med en nästan regelbunden våglängd som inte
uppstår i en slumpyta (`perron-2008`, sammanfattningen och s. 1). Där
landskapet slutar vara skalfritt syns de processer som format det: där
floderna börjar, där sluttningarna tar vid.

Ett effektspektrum P(k) beskriver hur höjdens varians fördelar sig på
våglängder; en potenslag P ∝ k^−γ är fraktal, och lutningen γ hänger ihop med
H (för en yta i två dimensioner γ = 2H + 2) [allmän kunskap — källa behövs;
omräkningen står i `rapporter/2026-12-03-topografins-statistik.md` 2].

**I modellen.** Det fraktala fältet (`terrain.hojd_klot`, *Byggt* 0329) är en
summa av 8 192 plana vågor (cosinus) med vågvektorer i rummet, riktning och
fas slumpvis och våglängd log-likformig i bandet 30 m–1 000 km. Varje vågs
amplitud följer ett knäckt potensspektrum: β = 1,4 över 1 km och β = 1,85
under (amplituden ∝ λ^β, alltså γ = 2β = 2,8 respektive 3,7). Amplituden
normeras så att höjdens standardavvikelse i våglängderna 200 m–1 km är 4,4 m
(`sd_ref` 0,443). Fältet är en funktion som räknas punkt för punkt, inte en
karta; därför beror ingenting på fönstret.

Konstanterna kommer ur en egen mätning av verklig topografi
(`rapporter/2026-12-03-topografins-statistik.md`, 0328, *Mätt*): fyra
typlandskap i 30 m (Bergslagen, Alperna, Appalacherna, Kansas) och sextio
slumpvis valda landrutor i 90 m ur Copernicus höjdmodell, analyserade med
Perrons metod (fönstring, trendavdrag, radiellt spektrum).

| mått | fältet (0329) | landskapens median (0328) |
|---|---|---|
| spektrallutning γ 0,1–1 / 1–10 / 10–50 km | 3,76 / 2,89 / 2,62 | 3,70 / 2,79 / 2,72 |
| relief på 1 / 10 / 30 km | 5 / 16 / 26 m | 5,3 / 18,3 / — m |
| H ur relief mot skala | 0,56 | 0,66 (10–90 %: 0,43–0,82) |
| variationskoefficient för reliefen på 1 km | 0,20 | 0,74 |
| slutna sänkor djupare än 1 m | 32 % | 3,8 % (0,3–12 %) |

Fynden i rapporten som är värda att bära in i boken:

- **H är det robustaste talet**: 0,66 i median över sextio rutor, samma som
  Gagnons kontinenter.
- **Spektrumet fortsätter som potenslag** ut till rutans storlek, 50–100 km,
  utan brott.
- **Knäcken går åt det håll Perron beskriver**: brantare under 1 km (släta
  sluttningar) än över.
- **Formen är fast, amplituden varierar**: reliefen på 10 km spänner 22
  gånger mellan tionde och nittionde percentilen, men spektrallutningen är
  okorrelerad med amplituden (r = 0,03). Alperna och Kansas skiljer sig 50
  gånger i relief men bara 0,53–0,78 i H.

**Förankring.** Spektrum, relief och H träffar landskapets median (tabellen).
Variationen *inom* ett landskap gör det inte (0,20 mot 0,74), eftersom ett
amplitudfält saknas. Förbehåll i rapporten: Copernicus är en ytmodell med
skogens kronor, vilket ger falska sänkor och kortvågig ojämnhet; kontroll mot
en markmodell (FABDEM) återstår. Planetens skala, hundratals till tusentals
km, är inte mätt.

**Friheter.**
- Fältet är gaussiskt, inte multifraktalt; amplitudens variation mellan
  platser (Gagnons multifraktalitet, rapportens variationskoefficient) saknas.
  Ett amplitudfält är föreslaget (TODO P11.5), inte byggt.
- 8 192 moder är ett kostnadsval.
- Bandets nedre ände, 3 längdenheter (30 m), är upplösningens gräns, inte
  landskapets.
- `sd_ref` 4,4 m är medianen över jordens rutor; ett verkligt landskap ligger
  någonstans mellan 0,9 och 25 m.

**Vägval.** I den tidigare torusvärlden hade spektret den motsatta knäcken
(β 2,4 för de långa vågorna), vald för att dräneringen skulle samla sig och
kustlinjen bli fransig — alltså för att nå ett utfall. Mätningen 0328 visade
att det inte var landskapets form och vände knäcken.

> **Formler för referens.**
> ★ Relief mot skala: `σ(L) ∝ L^H`, H ≈ 0,66 för kontinenterna.
> Fältet: `z(p) = Σ_j a_j · cos(k_j · p + φ_j)`, med `a_j ∝ λ_j^β · k_j`
> (faktorn k ger rätt spektrum vid log-likformigt urval), β 1,4 över 1 km och
> 1,85 under. Effektspektrum `P(k) ∝ k^(−2β)`.

## 13.4 Vattnet ristar landskapet

**I naturen.** Det som skiljer ett verkligt landskap från ett slumpfält med
samma spektrum är att vattnet har organiserat det. Floder skär sig ned i
berget i en takt som växer med vattenflödet och lutningen; den vanligaste
beskrivningen är strömkraftslagen, där nedskärningen är proportionell mot
avrinningsområdets area upphöjd till omkring 0,5 och lutningen
[allmän kunskap — källa behövs; Braun & Willett 2013 citeras i
`docs/geologin-och-vattnet.md` 2.2 men finns inte i refs/]. Sluttningarna
däremellan rundas av jordkrypning, som beter sig som diffusion
[allmän kunskap — källa behövs]. Kanaler börjar först på en viss skala, mycket
grövre än jordkornen, och det ger landskapet dess karakteristiska dalavstånd
(Gilbert, Horton, Montgomery & Dietrich, citerade i `perron-2008`, s. 1).
Där tektoniken lyfter och floderna skär ned uppstår en dynamisk jämvikt.
Därför har verkliga landskap få slutna sänkor: floderna har skurit ut
trösklarna. Undantagen är unga eller nedisade landskap: inlandsisen har skurit
ut bassänger i urberget, och Sverige har omkring 9 % sjö (siffran saknar källa
i refs/; Copernicus vattenmask ger 9,6 % i Bergslagen, rapporten 0328), mot
1,8 % av jordens landyta i sjöar över 10 ha (Messager m.fl. 2016,
`messager-2016`, sammanfattningen) och 3,7 % med de allra minsta sjöarna
(Verpoorter m.fl. 2014, `verpoorter-2014`, sammanfattningen). Vattnets
signatur syns inte i ett effektspektrum (rapporten 0328, Diskussion).

**I modellen.** *Terrängen är statisk*: höjden räknas en gång när världen
skapas, och ingenting eroderar under en körning (`docs/geologin-och-vattnet.md`
8, beslut 2; `drainage.py`: "Ingen erosion"). Därför har modellens landskap
för många sänkor: 32 % av ytan i slutna sänkor mot verklighetens 3,8 %, och
regionerna blir 15–38 % sjö (0330; `oppen6-256` 15,2 %, `oppen6-1024` 29,5 %).
Skorpans lutning mot kusten (0,4–2,2 m/km) är för svag mot fältets bassänger.

**Erosionsförsöket — *Mätt*, inte byggt** (0331, `erosion_forsok.py`, loggar
och höjdfält i `runs/erosion/`). Vid sidan av modellen, i 2048² punkter om
30 m (61 km) med åtta grannar, vid tre platser på planeten:

- Strömkraftslagen `dh/dt = −K · A^0,5 · S`, löst implicit i flödesordningen
  (Braun & Willett 2013), med K = 10⁻⁵ per år; sluttningsdiffusion D = 0,005
  m²/år; steg om 20 000 år. En sjös yta är basnivå för det som rinner ut i
  den.
- **Utan lyftning** töms sänkorna (kusten 20,5 → 2,3 % på en miljon år) men
  reliefen nöts ned till hälften.
- **Med lyftning**, där det fraktala fältet får vara tektoniken och lyfts in
  under två miljoner år medan erosionen verkar, träffar resultatet samtidigt
  landskapets sänkor (kust 1,9 %, inland 11,9 %, kontinentens inre 5,3 % mot
  3,8 % i median), relief (6–7 m på 1 km, 18–22 m på 10 km, mot 5,3 och 18,3)
  och spektrum (γ 3,8–3,9 under 1 km mot 3,7).
- Läget är inte i jämvikt efter två miljoner år, medelhöjden flyttar sig
  40–170 m (planeten följer då inte längre jordens kurva exakt), och det korta
  bandet blir något för brant.
- Om erosionen byggs in blir landskapet beroende av utsnittet, eftersom
  erosion inte är lokal; två överlappande regioner får då inte samma höjd. Det
  kan lösas med en cache per region eller rutor i ett fast rutnät på planeten.

Beslutet är pausat (TODO P11, 3 december): bygga in en erosionshistoria vid
världens tillkomst, konditionera terrängen på annat sätt, eller låta sjöarna
stå.

**Förankring.** Försöket mäts mot rapporten 0328 med samma mått. K, D,
lyftningens styrka och tiden är *valda, inte kalibrerade*, och bara ett frö
är kört.

**Friheter.**
- I modellen: ingen erosion, ingen sedimentation som ändrar höjden, ingen
  jordbildning (kapitel 16.1). Allt vatten rinner över en färdig yta.
- I försöket: åtta grannar i stället för modellens hexgitter, K och D utan
  källa, fältet som tektonik (en konstnärlig och praktisk genväg: lyftningen
  har samma statistik som slutresultatet borde ha).

**Vägval.** Erosion under körningen är uttryckligen utesluten: den skulle
göra avrinningsnätet dynamiskt och riva kostnadsargumentet för att lösa
vattnet till jämvikt (kapitel 15.5). En erosion*historia* före start, som
försöket, rör inte det beslutet.

> **Formler för referens.**
> ★ Strömkraftslagen med diffusion och lyftning:
> `∂h/∂t = U − K · A^m · S^n + D · ∇²h`, med m = 0,5, n = 1 i försöket.
> h höjd (m), U lyftning (m/år), A uppströms area (m²), S lutning, K (år⁻¹ ·
> m^(1−2m)), D (m²/år).

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 13.1 | Planeten frö 1: karta över kontinenter, socklar och djuphav, med de tre provplatserna (kust, inland, kontinentens inre) | bild | `runs/oppen-vatten/planet-1.png`, `runs/oppen-vatten/skorpa.py` | finns |
| 13.2 | Skalornas hierarki: klotet → omlandet → regionen → cellen (en ar) | schema | — | måste ritas |
| 13.3 | Jordens hypsografiska kurva och histogram, två toppar; samma kurva för modellens planet | diagram | `data/hypsometri-etopo2022.csv`; planetens fördelning ur `terrain.skorpans_hojd` i Fibonaccipunkter | går att göra |
| 13.4 | Isostasi: tjock lätt kontinentalskorpa mot tunn tung oceanskorpa | schema | — | måste ritas |
| 13.5 | Effektspektrum och relief mot skala: fyra typlandskap och modellen | diagram | `runs/topografi/spektra.png` (`spektra.py`, `typ.json`); visar fältet före 0329 — rita om med `runs/topografi/modell-klot.json` | finns / går att göra |
| 13.6 | Fyra typlandskap sida vid sida (Bergslagen, Alperna, Appalacherna, Kansas) i skuggad relief | bild | `runs/topografi/data/*.tif` | går att göra |
| 13.7 | Samma frö, olika fönster: tre överlappande regioner med bitvis lika höjd | bild | `runs/terrang-plan/fonster.py`, `runs/oppen-vatten/klot.py` | går att göra |
| 13.8 | Bandets övre ände: landskapet vid 1,9, 5, 10 och 20 km (torusens tid) | bild | `runs/terrang-plan/lambda-max.png` | finns |
| 13.9 | Regionen `oppen6-256` sedd uppifrån: höjd, sjöar, fåror, mynningar | bild | `runs/oppen-vatten/bild.py` (använder borttagna parametrar, `medelhojd`; måste anpassas) eller `platsbild.py` | går att göra |
| 13.10 | Erosionsförsöket: samma plats vid 0, 0,5, 1 och 2 miljoner år, med och utan lyftning; sänkornas andel över tid | bild + diagram | `runs/erosion/*_t0.npy` … `*_t2Ma.npy`, `*.json`, loggar | går att göra |
| 13.11 | Slutna sänkor: modellens fält (32 %) mot ett verkligt landskap (3,8 %) | bild | `topografi_analys.py` (prioritetsflod), `runs/topografi/data` | går att göra |

## Ännu inte i modellen

- Plattor och bergskedjor vid plattgränserna (*Beslutat* som senare steg).
- Ett amplitudfält som låter reliefen variera mellan platser (TODO P11.5).
- Erosionshistorien, eller annan hydrologisk konditionering av terrängen
  (P11, beslut väntar).
- Omlandets upplösningsnivåer ända till kusten, och inflöde över randen
  (`docs/varldens-skala.md` 6, *Förslag*).
- Kontinentaliteten ur avståndet till havet (öppen, 5.4).
- Atlasverktyget som föreslår platser (P11.4).
- Kontroll av typlandskapen mot en markmodell utan skog (FABDEM).

## Källor i kapitlet

I refs/: `eakins-2012`, `amante-2009`, `gagnon-2006`, `perron-2008`,
`messager-2016`, `verpoorter-2014`.

Saknas men behövs: en lärobokskälla för isostasi och skorpans tjocklek och
täthet; Braun & Willett (2013) för den implicita lösningen av
strömkraftslagen; en källa för strömkraftslagen och sluttningsdiffusionen
(t.ex. en översikt i geomorfologi); en källa för Sveriges sjöandel; FABDEM
och Copernicus DEM som dataset (de är data, inte källor, enligt
`refs/README.md` 12).

---

# Kapitel 13, fördjupning 6 december: källunderlag

*Källpass för kapitlets fördjupning (planeten och landskapet). BibLaTeX-posterna står i `kap13.bib` i samma katalog, 63 nya poster; ingen krockar med nycklarna i `book-extra.bib` eller `references.bib`.*

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst, ur Crossref eller OpenAlex. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref eller motsvarande, men ingen text är läst. [ej verifierat mot källan] = sakpåståendet är gängse uppgift eller minneskunskap som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa formler och tal.

**Återanvända nycklar** (finns redan, ingen ny post): `eakins-2012`, `amante-2009`, `gagnon-2006`, `perron-2008`, `messager-2016`, `verpoorter-2014` i `references.bib`; `horton-1945`, `perlin-1985`, `jenson-1988`, `ocallaghan-1984`, `planchon-2002` i `book-extra.bib`. De lokala pdf:erna `gagnon-2006`, `perron-2008`, `eakins-2012`, `messager-2016` och `verpoorter-2014` i `refs/` är lästa på nytt för det här passet.

**Åtkomst.** Wiley/AGU, ACM, Nature, HAL, ScienceDirect och BCcampus släppte inte in maskinell hämtning. Därför är många tidskriftsartiklar bara lästa i sammanfattning. Det som är läst i fulltext är i första hand USGS-, NASA- och NOAA-material, GSA Today, och artiklar som låg i öppna arkiv.

---

## 1. Jordens form, havsnivån och horisonten

**Geoiden.** NOAA beskriver geoiden så här: om man tog bort tidvatten och strömmar skulle havet lägga sig i en mjukt böljande form, högre där tyngdkraften är starkare och lägre där den är svagare. Den ytan är geoiden, och den definierar höjden noll. På land förlängs den med tyngdkraftsmätningar under kontinenterna (`noaa-nd`) [läst i fulltext]. "Höjd över havet" är alltså höjden över geoiden, inte över någon geometrisk figur.

**Ellipsoiden.** Jorden liknar en rotationsellipsoid vars ekvatorsradie är omkring 21 km större än polradien, och geoidens avvikelser anges som höjd över eller under ellipsoiden. Geoiden ligger som lägst 106 m under ellipsoiden och som högst 85 m över (`csr-nd`) [läst i fulltext; sidan är odaterad och nämner inte vilken modell talen kommer ur]. Var extremvärdena ligger (gängse: söder om Indien respektive vid Nya Guinea) står inte på sidan [ej verifierat mot källan]. EGM96-rapporten ger sambandet H = h − N mellan höjd över geoiden H, höjd över ellipsoiden h (det GPS mäter) och geoidhöjden N (`lemoine-1998`, ekv. 11.1–4) [läst i fulltext, avsnitt 11]. Samma avsnitt anger att havets verkliga medelyta avviker från geoiden med en standardavvikelse på omkring 62 cm och extremvärden från ungefär +80 till −213 cm. EGM2008 träffar oberoende GPS- och avvägningsmätningar inom ±5 till ±10 cm där tyngdkraftsdata är bra (`pavlis-2012`) [läst sammanfattningen]. `li-2001` är en handledning om skillnaden mellan höjd över geoiden och höjd över ellipsoiden [läst sammanfattningen].

**Radien.** WGS84 har ekvatorsradien 6 378,137 km och excentriciteten 0,08181919 (`eakins-2012`, s. 2, under ekvation 1) [läst i fulltext]. Ur dem följer polradien 6 356,752 km, skillnaden 21,4 km och medelradien (2a + b)/3 = 6 371,009 km [egen räkning]. Modellens 6 371 km stämmer. `moritz-2000` (GRS80) är den gängse källan för talet 6 371,0088 km [bara bibliografiskt belagd; talet ej verifierat mot källan].

**Horisonten.** Utan ljusbrytning ger Pythagoras avståndet till horisonten d = √(2Rh + h²) ≈ √(2Rh). Med R = 6 378 km blir det 3,57 km gånger roten ur ögonhöjden i meter. Luften bryter normalt ljuset nedåt med ungefär en sjundedel av jordens krökning, vilket motsvarar en effektiv radie på 7/6 R och ger 3,86 km · √h. Brytningen varierar starkt från dag till dag, särskilt över vatten (`young-nd`) [läst i fulltext]. Tal [egen räkning med R = 6 371 km, utan brytning]: ögonhöjd 1 m ger 3,6 km, 1,7 m ger 4,7 km, 10 m ger 11,3 km, 30 m ger 19,5 km, 100 m ger 35,7 km. Samma geometri ger kapitlets "200 m på 50 km": d²/(2R) = 196 m [egen räkning].

Källor: `noaa-nd`, `csr-nd`, `lemoine-1998`, `pavlis-2012`, `li-2001`, `moritz-2000`, `young-nd`, `eakins-2012`.

---

## 2. Den meridionala temperaturgradienten

North, Cahalan och Coakley beskriver årsmedeltemperaturen vid havsytans nivå som funktion av latituden med två termer: T(x) = T₀ + T₂ · P₂(x), där x = sin φ och P₂ är det andra Legendrepolynomet. T₀ = 14,97 °C är planetens medelvärde, och det observerade T₂ för norra halvklotet är −28,0 °C. Formen kallas tvåmodsapproximationen eller den paraboliska (`north-1981`; i förhandsutgåvan ekvation 32 med texten närmast före) [läst i fulltext i förhandsutgåvan NASA TM-82047; ekvationsnumret kan avvika i tidskriften]. De skriver också att (3/2)·T₂ är ett grovt mått på skillnaden mellan pol och ekvator.

Ur formeln [egen räkning]: P₂(x) = (3x² − 1)/2 ger dT/dφ = 1,5 · T₂ · sin 2φ per radian.

| latitud | °C per breddgrad | °C per 1 000 km | °C per km |
|---|---|---|---|
| 15° | −0,37 | −3,3 | −0,0033 |
| 30° (modellens region) | −0,63 | −5,7 | −0,0057 |
| 45° | −0,73 | −6,6 | −0,0066 |
| 60° | −0,63 | −5,7 | −0,0057 |
| medel ekvator–pol (42 °C på 10 002 km) | −0,47 | −4,2 | −0,0042 |

Formeln ger ekvatorn 29,0 °C och polen −13,0 °C [egen räkning]. Den är en utjämning: den verkliga gradienten är flackare i tropikerna och brantare på mellanbredderna än parabeln, och skiljer sig mellan halvkloten [ej verifierat mot källan]. Att gradienten är flack i tropikerna står i `colwell-2008` ("the shallow latitudinal temperature gradient") [läst sammanfattningen]. Det gängse talet 6,9 °C per 1 000 km vid 45° ur samma artikel har jag inte kunnat läsa [ej verifierat mot källan].

För kapitlet: en region som är 3 km i nord–sydlig led vid 30° N spänner 0,017 °C, och en på 11 km spänner 0,06 °C [egen räkning]. "Ett klimat för hela regionen" håller alltså med god marginal.

Källor: `north-1981`, `colwell-2008`.

---

## 3. Varför jorden har kontinenter och havsbassänger

**Två toppar.** Histogrammet över jordens höjder har två grupper: kontinenterna "several hundred meters above sea level" och djuphavsslätterna "roughly 4,300 meters below sea level" (`eakins-2012`, s. 1) [läst i fulltext]. Källan ger inget tal för kontinenttoppens läge. Talet "+0,8 km" som ofta nämns är landets *medelhöjd* (projektets egen räkning ur ETOPO 2022 gav 794 m), inte histogrammets topp. Toppens läge har jag inte kunnat belägga [ej verifierat mot källan]. Tabell 1 i den lokala pdf:en går inte att läsa ur textlagret, så 29,05 % land är inte kontrollerat i det här passet.

**Isostasi.** Skorpan flyter på manteln som en flotte, inte som en flotte på betong; ordet betyder "lika stillastående". Skorpans medeltäthet är omkring 2,6 g/cm³ och mantelns omkring 3,4 g/cm³ nära ytan (`earle-2019`, avsnitt 9.4) [läst i fulltext]. Samma avsnitt har en räkneövning där granit (kontinental skorpa) blir 2,70 g/cm³; med övningens mineralandelar blir basalt (oceanisk skorpa) 3,05 och peridotit (manteln) 3,35 g/cm³ [egen räkning ur tabell 9.1–9.2]. Grönlands is är över 2 500 m tjock och har tryckt ned skorpan under havsnivån; full återhämtning efter avsmältning tar mer än 10 000 år (samma avsnitt).

**Airy och Pratt.** Pratt räknade 1855 ut Himalayas dragning på lodlinjen i Indien; triangelmätning och astronomisk mätning skilde sig 5,236 bågsekunder mellan Kalianpur och Kaliana (`pratt-1855`, inledningen) [läst inledningen]. Airy påpekade samma år att den uträknade dragningen var betydligt större än den observerade avvikelsen, och att man borde vänta sig ingen eller till och med en svagt negativ verkan av ett avlägset bergsmassiv (`airy-1855`, inledningen) [läst inledningen]. Att Airy förklarar det med lätta rötter under bergen (varierande tjocklek, samma täthet) och Pratt med varierande täthet till ett gemensamt djup är lärobokens framställning [ej verifierat mot källan; `turcotte-2002` är standardreferensen, bara bibliografiskt belagd].

**Tjocklek.** Kontinental skorpa är i arealvägt medel 41,1 km tjock, 30,5 km i uttänjd skorpa och 46,3 km i bergskedjor (`christensen-1995`) [läst sammanfattningen]. Oceanisk skorpa är 7,1 ± 0,8 km, med yttergränserna 5,0–8,5 km, bort från sprickzoner och heta fläckar (`white-1992`) [läst sammanfattningen]. USGS populärskrift anger "about 5 km" under haven och "about 30 km" i medel under kontinenterna, upp till 100 km under stora bergskedjor (`kious-1996`, "Inside the Earth") [läst i fulltext]. De två källorna för kontinenten skiljer sig alltså med en tredjedel. `mooney-1998` (CRUST 5.1) och `carlson-1984` (oceanskorpans täthet) är stödkällor [sammanfattningen respektive bara bibliografiskt belagd].

**Varning för en egen isostasiräkning.** En enkel tvålagersbalans med avrundade tal (41 km à 2,70 mot 7 km à 3,05 över mantel à 3,35, landet 0,8 km över havet) ger ett havsdjup på omkring 9 km; med 2,83, 2,9 och 3,3 g/cm³ omkring 6 km [egen räkning]. Det observerade är 4,3 km. Riktningen och storleksordningen är rätt, men svaret flyttar sig flera kilometer när en täthet ändras i andra decimalen. Boken bör inte visa ett eget räkneexempel som om det träffade.

**Venus och Mars.** Venus höjder är unimodala: mer än 80 % av ytan ligger inom 1 km från medelradien 6 051,84 km (`ford-1992`) [läst sammanfattningen]. Venus topp sammanfaller nära med jordens *oceaniska* topp när de läggs mot en gemensam referensnivå (`rosenblatt-1994`) [läst sammanfattningen]. Mars är däremot *bimodal* mätt mot masscentrum: låglandstoppen ligger omkring 5,5 km under höglandets. Fördelningen blir unimodal först när man räknar mot figurens geometriska centrum, medan jordens förblir bimodal även då (`aharonson-2001`, avsnitt 3 och figur 1; efter `smith-1999`) [läst i fulltext]. Jordens tvåtoppighet är alltså inte en förskjutning av planetens figur utan två slags skorpa.

Källor: `eakins-2012`, `earle-2019`, `kious-1996`, `christensen-1995`, `white-1992`, `mooney-1998`, `carlson-1984`, `airy-1855`, `pratt-1855`, `turcotte-2002`, `ford-1992`, `rosenblatt-1994`, `aharonson-2001`, `smith-1999`.

---

## 4. Landskapets skrovlighet som fraktal

**Historien.** Vening Meinesz visade 1951, ur en klotfunktionsutveckling av jordens topografi, att effektspektret ungefär följer en potenslag med exponenten 2. Bell (1975) fick samma exponent över fyra tiopotenser på havsbottnen, och Sayles och Thomas (1978) över åtta tiopotenser för en blandning av naturliga och tillverkade ytor, vilket Berry och Hannay kritiserade samma år (`gagnon-2006`, avsnitt 1.2) [läst i fulltext hos Gagnon; originalen `sayles-1978` och `berry-1978` bara bibliografiskt belagda]. Richardson fann 1961 att kustlinjers längd växer som en potens av mätstickans korthet, och Mandelbrot tolkade 1967 exponenten som en fraktal dimension (`gagnon-2006`, avsnitt 1.2). Mandelbrots egen sammanfattning: geografiska kurvors längd är ofta "infinite or, rather, undefinable"; många är statistiskt självlika, och graden av krånglighet beskrivs av ett tal D som överstiger 1 (`mandelbrot-1967`) [läst sammanfattningen]. Fraktionell brownsk rörelse definierades av `mandelbrot-1968` [bara bibliografiskt belagd] och blev terrängmodell hos Mandelbrot 1975 (`gagnon-2006`, avsnitt 1.2–1.3).

**Spektrum, H och D.** För en yta, med det tvådimensionella spektret hopslaget till en kurva mot frekvensen, gäller D = (8 − β)/2, så att en fraktal yta (2 ≤ D ≤ 3) har 2 ≤ β ≤ 4. β = 3 betyder självlikhet: höjden står i fast proportion till våglängden (`perron-2008`, ekvation 14 och stycke 34–35) [läst i fulltext]. Med D = 3 − H (`galin-2019`, s. 556) [läst i fulltext] blir β = 2H + 2 [egen räkning ur de två]. För en profil, eller för det vinkelintegrerade spektret, är β = 1 + 2H, och det vinkel*medelvärderade* spektret har en exponent som är en enhet större (`gagnon-2006`, avsnitt 1.2 och ekvation 11) [läst i fulltext]. Det är samma samband i två skrivsätt. Källorna Perron själv hänvisar till är Voss (1988) och Huang och Turcotte (1990); `voss-1988` och `turcotte-1997` är bara bibliografiskt belagda.

**Sambandet gäller bara en ren fraktal.** För en multifraktal yta är β = 1 + 2H − K(2), där K(2) är en korrektion för intermittensen. För kontinenterna ger H = 0,66 och de globala parametrarna β = 2,10 i stället för 2,32 (`gagnon-2006`, ekvation 11 och avsnitt 6.2.3) [läst i fulltext].

**Uppmätta tal.**

| källa | område | mått | H som följer [egen räkning] |
|---|---|---|---|
| `gagnon-2006`, tabell 4 | kontinenter / hav / kontinentalrand | H = 0,66 ± 0,04 / 0,46 ± 0,03 / 0,77 ± 0,02 | — |
| `gagnon-2006`, avsnitt 6.2.3 | fyra höjdmodeller, 20 000 km till meter | β ≈ 2,10 (vinkelintegrerat) | (β − 1)/2 = 0,55 för andra momentet |
| `huang-1989` | Arizona, 7 punkter/km | D = 2,09 ur tvådimensionellt spektrum; D = 1,52 ur profiler | 0,91 respektive 0,48 |
| `perron-2008`, stycke 36 | Gabilan Mesa / Eel River, över brytpunkten | β = 2,8 / 3,1 | 0,40 / 0,55 |
| `perron-2008`, stycke 36 | samma, under brytpunkten (180 / 250 m) | β = 5,2 / 4,5 | utanför det fraktala intervallet |

`huang-1989` drar själv slutsatsen att man inte får dra ett från ytans dimension för att få profilens [läst sammanfattningen]. Spännvidden i tabellen, H från 0,4 till 0,9 för landyta, beror till stor del på metoden.

**Kritiken.** (1) Topografin är multifraktal: hos en ren fraktal beror inte boxdimensionen på vilken höjdnivå man skär vid, men för Frankrikes topografi faller den från 2 till 0 när nivån höjs (`gagnon-2006`, avsnitt 1.2, efter Lovejoy och Schertzer 1990). (2) Skalningen har ett slut: effekten faller brant under 180 respektive 250 m i två kaliforniska landskap, med β över 4, så att landet där är slätare än en fraktal yta kan vara; brytpunkten ligger nära den kortaste våglängd en 30-metersmodell kan lösa upp (60 m), vilket kan vara skälet att den förbisetts (`perron-2008`, stycke 24, 36–38) [läst i fulltext]. (3) Dalarna ligger med jämnt avstånd, vilket koncentrerar varians till vissa frekvensband på ett sätt en slumpyta inte gör (stycke 39). (4) Perron reserverar sig: två områden visar inte att den fraktala modellen är oförenlig med alla landskap (stycke 41). (5) På havsbottnen delar sig spektra i två räta segment, tolkade som en sedimentär och en tektonisk-vulkanisk regim (`fox-1985`) [läst sammanfattningen]. `mark-1984` är en tidig studie av skalberoende fraktal dimension [bara bibliografiskt belagd; citeras av Perron stycke 3].

Källor: `gagnon-2006`, `perron-2008`, `mandelbrot-1967`, `mandelbrot-1968`, `mandelbrot-1982`, `sayles-1978`, `berry-1978`, `huang-1989`, `turcotte-1997`, `voss-1988`, `mark-1984`, `fox-1985`, `galin-2019`.

---

## 5. Hur vatten formar land

**Strömkraftslagen.** Flodens nedskärningstakt skrivs I = K · A^m · S^n, där K kallas eroderbarhet, A är uppströms area och S lutningen (`lague-2014`, ekvation 1, s. 38) [läst i fulltext]. Ursprunget är Howard och Kerbys mätningar i en avskalad yta i Virginia som blev ett snabbt växande badland: i fåror med berg i botten var erosionstakten proportionell mot arean upphöjd till 4/9 och lutningen upphöjd till 2/3, vilket stämmer med att takten följer skjuvspänningen mot bottnen vid höga flöden (`howard-1983`) [läst sammanfattningen]. De gängse exponenterna m = 0,5 och n = 1 kommer ur ett energiresonemang (energiomsättning per ytenhet bädd), inte ur de mätningarna (`lague-2014`, s. 39) [läst i fulltext].

**Vad som är belagt och inte.** Kvoten m/n omkring 0,5 återger hur lutningen avtar nedströms, och 0,45 används som referensvärde (`lague-2014`, s. 39–40). Men n är inte 1 i allmänhet: lutningens skalning mot erosionstakten kräver i de flesta fall n omkring 2 och m omkring 1, medan knickpunkternas vandring kräver n omkring 1 och m omkring 0,5, "a fundamental inconsistency" (`lague-2014`, s. 41 och 44) [läst i fulltext]. Whipple och Tucker kallar n "a fundamental unknown" (`whipple-1999`) [läst sammanfattningen]. Stock och Montgomery fann KA^(0,3–0,5)·S för australiska floder med stabil basnivå, och K som spänner fem tiopotenser med bergarten: 10⁻⁷–10⁻⁶ för granit och metamorfa bergarter, 10⁻⁵–10⁻⁴ för vulkanoklastiska och 10⁻⁴–10⁻² för lersten (enhet m^0,2 per år, med m = 0,4) (`stock-1999`) [läst sammanfattningen]. Erosionsförsökets K = 10⁻⁵ per år ligger alltså i det vulkanoklastiska intervallet, två tiopotenser över granit; enheten skiljer sig något eftersom försöket har m = 0,5. `harel-2016` är en global sammanställning av exponenterna [bara bibliografiskt belagd]. `braun-2013` är den implicita lösningsmetoden försöket använder [bara bibliografiskt belagd; titeln bekräftar "O(n), implicit and parallel"].

**Sluttningarna.** Culling byggde 1960 en matematisk erosionsteori efter mönster av Fouriers teori för värmeledning (`culling-1960`) [läst sammanfattningen]. I de flesta landskapsmodeller är transporten proportionell mot lutningen (linjär diffusion), vilket ger jämviktssluttningar med konstant krökning. Verkliga jordtäckta sluttningar är konvexa vid krönet och allt planare nedåt, så transporten måste växa snabbare än linjärt när lutningen närmar sig ett kritiskt värde (`roering-1999`) [läst sammanfattningen]. Typiska värden på diffusiviteten har jag inte kunnat läsa [ej verifierat mot källan].

**Dalarnas avstånd.** Ur massbalans och transportlagar härleds en längdskala där tidsskalorna för krypning och för flodens nedskärning är lika. Den är proportionell mot dalavståndet i en numerisk modell och mot uppmätt dalavstånd på fem fältplatser (`perron-2009`) [läst sammanfattningen]. Längdskalans uttryck och talen för platserna står i artikeln, som jag inte nått [ej verifierat mot källan]. Uppmätta avstånd i den lokala `perron-2008`: 163 ± 11 m i Gabilan Mesa för de finaste dalarna [läst i fulltext, stycke 28].

**Hacks lag.** L = 1,4 · A^0,6, med L flodens längd i miles från källan längs den längsta fåran och A arean i kvadratmiles, uppmätt på över hundra platser i Virginia och Maryland med areor mellan 0,12 och 375 kvadratmiles, och oberoende av berggrunden (`hack-1957`, sammanfattningen s. 45 och ekvation 3 s. 63) [läst i fulltext]. I metriska enheter L ≈ 1,27 · A^0,6 km [egen räkning]. Exponenten över 0,5 betyder att avrinningsområden blir mer långsträckta ju större de är (`rigon-1996`) [läst sammanfattningen].

**Hortons lagar.** Antalet vattendrag och deras medellängd bildar geometriska följder mot ordningstalet; kvoterna (bifurkationskvoten, längdkvoten) är dimensionslösa och lika för geometriskt likformiga områden oavsett storlek (`strahler-1957`) [läst sammanfattningen]; originalet är `horton-1945` [finns redan; ej läst]. Typiska värden på kvoterna har jag inte läst [ej verifierat mot källan].

**Gilbert 1877.** Lutningen är den enda av erosionens betingelser som själv bestäms av erosionstakten, så att varje lokalt överskott av erosionskraft "is steadily diminished by the reaction of rate of erosion upon declivity"; han kallar det en tendens "to the establishment of a dynamic equilibrium" (`gilbert-1877`, s. 123–124; lagen om vattendelarna s. 116) [läst i fulltext]. **Hack 1960** gjorde dynamisk jämvikt till ett allmänt begrepp för landskap: formerna är i anpassning till de processer som verkar nu, utan antaganden om tidigare topografi [artikeln ej läst; innehållet efter Hacks egen återgivning i USGS Professional Paper 524-C och GSA:s minnesteckning, se `hack-1960`].

Källor: `lague-2014`, `howard-1983`, `howard-1994`, `whipple-1999`, `stock-1999`, `harel-2016`, `braun-2013`, `culling-1960`, `roering-1999`, `perron-2009`, `perron-2008`, `hack-1957`, `hack-1960`, `rigon-1996`, `strahler-1957`, `horton-1945`, `gilbert-1877`.

---

## 6. Sjöar och sänkor

**Basnivå.** Powell: "We may consider the level of the sea to be a grand base level, below which the dry lands cannot be eroded; but we may also have, for local and temporary purposes, other base levels of erosion", nämligen nivån i de huvudfåror som för bort materialet. Hårda lager som floden korsar bildar tillfälliga dammar, och ovanför dem kan även mjukt berg inte nötas ned (`powell-1875`, s. 203–204) [läst i fulltext]. En sjötröskel är en sådan lokal basnivå, vilket är precis vad erosionsförsöket antar.

**Varför eroderade landskap har få sänkor.** Det här är kapitlets svagast belagda påstående. Ingen källa jag har läst säger det rakt ut. Det som är belagt: i detaljerad lasermätning av två fluvialt formade landskap dominerar dalnät med jämnt avstånd (`perron-2008`); Gilberts återkoppling (ovan) innebär att en tröskel som dämmer ger brantare lutning nedströms och därmed snabbare nedskärning; och sänkor i höjdmodeller behandlas i hydrologisk praxis till största delen som mätfel som ska fyllas (`jenson-1988`, `planchon-2002`; `lindsay-2006` handlar om att skilja verkliga sänkor från artefakter) [alla tre ej lästa i det här passet]. Slutledningen att floderna "har skurit igenom trösklarna" är alltså en rimlig följd, inte ett citat [ej verifierat mot källan].

**Varför nedisade landskap har många.** Områdena med hög sjötäthet ligger nästan alla innanför den senaste istidens största utbredning, i norra Kanada och Skandinavien, och grunda sjöar bildades av inlandsisar, till exempel på Kanadensiska skölden (`messager-2016`, s. 3–4) [läst i fulltext]. Flest och störst sjöyta finns på boreala och arktiska breddgrader, 45–75° N (`verpoorter-2014`, s. 6398) [läst i fulltext]. SMHI: berggrunden har många sprickor och fördjupningar "tack vare inlandsisens framfart" (`smhi-nd`) [läst].

**Sverige.** Landareal 407 272 km², inlandsvatten utom de fyra stora sjöarna 31 325 km², de fyra stora (Vänern, Vättern, Mälaren, Hjälmaren) 8 831 km², havsvatten 81 433 km² (`scb-2025`, riket, 1 januari 2024) [läst]. Inlandsvattnet är alltså 40 156 km² eller 9,0 % av land plus inlandsvatten [egen räkning]. Talet omfattar vattendrag, inte bara sjöar. Sjöar över 10 ha täcker 7,7 % (`messager-2016`, tabell 1) [läst i fulltext]. Sverige har nära 100 000 sjöar över en hektar, varav omkring 80 000 mellan en och tio hektar (`smhi-nd`).

**Finland.** Land 304 000 km², sötvatten 34 491 km², tillsammans 338 491 km² (1 januari 2025); uppskattningsvis 168 000 sjöar (`statfi-2025`, s. 2) [läst i fulltext]. Sötvattnet är 10,2 % [egen räkning]. Storleksgränsen för sjöräkningen (gängse 500 m²) står inte i tabellen som jag läste den [ej verifierat mot källan].

**Globalt.** Naturliga sjöar över 10 ha: 2,67 miljoner km², 1,8 % av landytan; över 1 ha: 2,2 %. Kanada 8,6 %, Ryssland 4,0 %, Norge 4,3 % (`messager-2016`, tabell 1) [läst i fulltext]. Sjöar över 0,002 km²: 117 miljoner stycken, 5,0 miljoner km², 3,7 % av den isfria landytan (`verpoorter-2014`, sammanfattningen) [läst i fulltext]. En äldre statistisk extrapolation gav 304 miljoner sjöar och 4,2 miljoner km² (`downing-2006`) [läst sammanfattningen]; Verpoorter räknar direkt och får färre.

Källor: `powell-1875`, `messager-2016`, `verpoorter-2014`, `scb-2025`, `smhi-nd`, `statfi-2025`, `downing-2006`, `lindsay-2006`, `jenson-1988`, `planchon-2002`.

---

## 7. Erosionstakter

En meter per miljon år är detsamma som en millimeter per tusen år. Portenga och Bierman sammanställde 1 599 mätningar med kosmogent ¹⁰Be, som ger medeltakten över den tid det tar att nöta bort några meter, typiskt 10³ till 10⁶ år (`portenga-2011`, s. 4–5) [läst i fulltext]:

| | medel, mm per 1 000 år | median |
|---|---|---|
| berghällar (n = 450) | 12 ± 1,3 | 5,4 |
| avrinningsområden (n = 1 149) | 218 ± 35 | 54 |
| avrinningsområden, seismiskt inaktiva (n = 928) | 182 ± 30 | — |
| avrinningsområden, seismiskt aktiva (n = 221) | 367 ± 55 | — |
| avrinningsområden, torra klimat (n = 229) | 100 ± 17 | — |
| hällar, polarklimat (n = 31) | 3,9 ± 0,4 | — |

Fördelningen är mycket sned, därav skillnaden mellan medel och median. Områdets medellutning är den starkaste enskilda förklaringsvariabeln. Hällar nöts långsammare än hela områden, troligen för att berg vittrar snabbare under jord (s. 4). Urvalet är inte slumpmässigt över jorden.

Montgomery och Brandon ger sambandet mot relief: i tektoniskt lugna områden E = 0,2 · R, med E i mm per år och R medelreliefen i km inom en cirkel på 10 km (figur 2), med en bakgrundstakt på 0,01 mm per år från kemisk denudation. I aktiva bergskedjor ligger reliefen på 1 000–1 500 m och takten växer brant utan att reliefen ökar, eftersom sluttningarna når en gräns och svarar med fler skred. I Olympic Mountains är bakgrundstakten från kemisk vittring 0,016–0,059 mm per år i sex stora avrinningsområden, och under 25° medellutning följer den långsiktiga erosionstakten E = 0,04 + 0,02 · S (mm per år, S i grader) (`montgomery-2002`, s. 482–485) [läst i fulltext]. `koppes-2009` jämför flod- och glaciärerosion [bara bibliografiskt belagd].

**Vad det betyder för modellen** [egen räkning]. Med mediantakten 54 mm per tusen år sänks ett landskap 5 mm på hundra år och 5 cm på tusen. En berghäll förlorar en halv millimeter på hundra år. Ett lågrelieflandskap med 100 m relief ger enligt Montgomerys linje 20 mm per tusen år. En körning på 150 simulerade år motsvarar alltså någon centimeter, mot cellens tio meter: att terrängen står stilla under en körning är väl belagt. Erosionsförsökets förskjutning av medelhöjden, 40–170 m på två miljoner år, är 20–85 m per miljon år och ligger kring Portengas median.

Källor: `portenga-2011`, `montgomery-2002`, `koppes-2009`.

---

## 8. Syntetisk terräng i datorgrafik och modeller

**Mandelbrot och Voss.** Fraktionell brownsk rörelse som terrängmodell kommer från Mandelbrot 1975, och genomslaget kom med simuleringarna i hans böcker från 1975 och 1983 (`gagnon-2006`, avsnitt 1.3; `mandelbrot-1982` bara bibliografiskt belagd). Bilderna gjordes av Richard Voss [ej verifierat mot källan; `voss-1985` och `voss-1988` är bara bibliografiskt belagda]. Perron citerar Voss (1988) för att β = 3 i ett tvådimensionellt spektrum betyder självlikhet (`perron-2008`, stycke 34).

**Fournier, Fussell och Carpenter 1982.** De modellerar naturliga oregelbundna föremål som stickprov ur stokastiska processer, pekar ut Mandelbrots fraktionella brownska rörelse som modell för terräng, och inför en algoritm som ger en "realistic, visually satisfactory approximation" snabbare än exakt beräkning, och som kan räkna ytan till godtycklig detaljnivå utan att databasen växer (`fournier-1982`) [läst sammanfattningen]. Metoden är rekursiv mittpunktsförskjutning: nya punkter läggs som medelvärde av grannarna plus ett slumptal vars standardavvikelse minskar för varje nivå, med en faktor som bestämmer den fraktala dimensionen. Varianten "diamond-square" är den mest spridda, trots synliga artefakter i de första delningarna (`galin-2019`, s. 556) [läst i fulltext]. Miller fann 1986 fel i de två befintliga delningsmetoderna och föreslog en tredje (`miller-1986`) [läst sammanfattningen]. Perron använder diamond-square för sina tusen slumpytor (`perron-2008`, stycke 25).

**Perlin 1985.** Brusfunktioner används som basfunktioner för obegränsade terränger, definierade över hela planet: flera brus med olika skala och amplitud summeras till fraktionell brownsk rörelse, och summan fanns redan i Perlins "turbulence" (`galin-2019`, s. 557; `perlin-1985` finns redan) [läst i fulltext hos Galin]. Det är samma tanke som modellens fält: en funktion som räknas punkt för punkt, inte en lagrad karta.

**Musgrave, Kolb och Mace 1989.** I fraktala terrängmodeller är ytans statistiska karaktär "by design, the same everywhere". De inför "noise synthesis" med lokal kontroll över frekvensinnehållet och därmed över den fraktala dimensionen, till exempel som funktion av höjden, och en enkel fysisk erosionsmodell med hydraulisk och termisk erosion som ger dalnät och rasbranter (`musgrave-1989`) [läst sammanfattningen]. Den hydrauliska delen flyttar material mellan celler efter vattnets volym och sedimentlast; "termisk" erosion står för alla andra nedbrytande processer (`galin-2019`, s. 561 och 563) [läst i fulltext]. Kelley, Malin och Nielson gick 1988 åt andra hållet: de skapade först ett flodnät ur empiriska modeller och formade sedan ytan kring det (`kelley-1988`) [läst sammanfattningen].

**Bedömningen i dag.** Brusfunktioner ger monofraktaler, "which does not conform to real landscapes" (`galin-2019`, s. 557) [läst i fulltext]. Cordonnier m.fl. 2016 är enligt egen uppgift den första metoden i datorgrafik som förenar tektonisk lyftning med strömkraftslagen; en av författarna är Jean Braun (`cordonnier-2016`) [läst sammanfattningen]. Det är samma uppställning som projektets erosionsförsök, vilket bör nämnas.

Källor: `fournier-1982`, `miller-1986`, `perlin-1985`, `musgrave-1989`, `kelley-1988`, `galin-2019`, `cordonnier-2016`, `mandelbrot-1982`, `voss-1985`, `voss-1988`.

---

## Alla nycklar

**Lästa i fulltext (hela eller de angivna delarna):** `noaa-nd`, `csr-nd`, `lemoine-1998` (avsnitt 11), `young-nd`, `north-1981` (förhandsutgåvan), `earle-2019` (avsnitt 9.4, i spegel), `kious-1996` (ett avsnitt), `aharonson-2001`, `gilbert-1877` (s. 115–124), `powell-1875` (s. 203–204), `hack-1957` (s. 45, 63), `lague-2014` (s. 38–44), `scb-2025` (tabellen), `smhi-nd` (i utdrag), `statfi-2025` (s. 2), `portenga-2011`, `montgomery-2002`, `galin-2019` (s. 556–563). Återanvända och lästa: `gagnon-2006`, `perron-2008`, `eakins-2012`, `messager-2016`, `verpoorter-2014`.

**Bara sammanfattningen eller inledningen läst:** `pavlis-2012`, `li-2001`, `colwell-2008`, `christensen-1995`, `white-1992`, `mooney-1998`, `airy-1855`, `pratt-1855`, `smith-1999`, `ford-1992`, `rosenblatt-1994`, `mandelbrot-1967`, `huang-1989`, `fox-1985`, `culling-1960`, `strahler-1957`, `howard-1983`, `howard-1994`, `whipple-1999`, `stock-1999`, `roering-1999`, `perron-2009`, `rigon-1996`, `downing-2006`, `fournier-1982`, `musgrave-1989`, `miller-1986`, `kelley-1988`, `cordonnier-2016`.

**Bara bibliografiskt belagda, ej lästa:** `moritz-2000`, `carlson-1984`, `turcotte-2002`, `mandelbrot-1968`, `mandelbrot-1982`, `sayles-1978`, `berry-1978`, `turcotte-1997`, `voss-1985`, `voss-1988`, `mark-1984`, `hack-1960`, `harel-2016`, `braun-2013`, `lindsay-2006`, `koppes-2009`. Återanvända och ej lästa i det här passet: `amante-2009`, `horton-1945`, `perlin-1985`, `jenson-1988`, `ocallaghan-1984`, `planchon-2002`.

**Svagheter i posterna.** `hack-1960` saknar DOI och är belagd genom Hacks egen litteraturlista, inte genom tidskriften. `howard-1983` har slutsidan 752 ur gängse citering. `csr-nd`, `noaa-nd`, `young-nd` och `smhi-nd` är webbsidor utan fast utgivningsår. `voss-1985`: Crossref daterar boken 1991 (nytryck) men kapitlet 1985. `earle-2019` är läst i LibreTexts-spegeln, inte hos förlaget. Flera äldre poster har bara initialer där Crossref inte ger förnamn.

## Kapitlets `\note{source needed ...}` som nu kan lösas

| not | nyckel | anmärkning |
|---|---|---|
| geoid and sea level as the reference for height | `noaa-nd` (definitionen), `csr-nd` (−106 till +85 m), `lemoine-1998` (H = h − N) | löst |
| the mean meridional temperature gradient, about 0.003 °C per km | `north-1981` | löst, men talet bör ändras: 0,004 i medel ekvator–pol, 0,006 vid 30° N, se nedan |
| a textbook for isostasy and the thickness and density of the crust | `earle-2019` (isostasi, tätheter), `christensen-1995` (41 km), `white-1992` (7,1 km), `kious-1996` | löst för tjocklek och täthet; Airy och Prattmodellerna som sådana står bara i `turcotte-2002`, som inte är läst |
| the relation between spectral slope and Hurst exponent | `perron-2008` ekv. 14 tillsammans med `galin-2019` s. 556 (D = 3 − H); `gagnon-2006` ekv. 11 | löst; förbehållet om multifraktalitet bör med |
| the stream power law and hillslope diffusion, e.g. a review | `lague-2014` (översikt, läst), `howard-1983`, `whipple-1999`, `culling-1960`, `roering-1999` | löst, men "n about 1" bör mildras, se nedan |
| lake share of Sweden | `scb-2025` (9,0 % inlandsvatten), `messager-2016` tabell 1 (7,7 % sjöar över 10 ha) | löst |
| Braun and Willett (2013) for the implicit solution | `braun-2013` | bibliografiskt löst; artikeln är inte läst |

## Påståenden jag inte lyckades belägga

- Att kontinenttoppen i höjdhistogrammet ligger vid +0,8 km och havstoppen vid −4 km. `eakins-2012` säger "several hundred meters" och "roughly 4,300 meters". 0,8 km är landets medelhöjd.
- Var geoidens extremvärden ligger, och vilken modell −106 och +85 m kommer ur.
- Medelradien 6 371,0088 km i `moritz-2000` (min egen räkning ur WGS84 ger 6 371,009).
- Temperaturgradienten 6,9 °C per 1 000 km vid 45° ur `colwell-2008`; och att den verkliga gradienten avviker från parabeln.
- Airys och Pratts modeller i sak (rötter mot täthetsvariation), och ett räkneexempel som träffar havsdjupet.
- Oceanskorpans täthet ur primärkälla (`carlson-1984` ej läst). Talet 3,05 är min räkning ur en läroboksövning.
- Sayles och Thomas egna tal, Berry och Hannays invändning i sak, Mandelbrot och Van Ness definition av H, och Voss bidrag i sak.
- Typiska värden på sluttningarnas diffusivitet (försökets 0,005 m² per år står utan källa), Hortonkvoternas typiska värden, och längdskalans uttryck och fältvärdena i `perron-2009`.
- De globala exponenterna i `harel-2016`.
- En källa som rakt ut säger att fluvialt eroderade landskap har få slutna sänkor därför att floderna skär igenom trösklarna.
- Hack (1960) i original.
- Storleksgränsen bakom Finlands 168 000 sjöar.

## Där kapitlets nuvarande text inte stöds av källorna

1. **"about 0.003 °C per km"** (noten i avsnitt 1, och `docs/varldens-skala.md` 3.1). `north-1981` ger 0,0042 °C/km i medel från ekvator till pol och 0,0057 vid modellens 30° N. "A few thousandths of a degree per kilometre" i löptexten håller; talet i noten är för lågt med ungefär en faktor två för regionens läge. Slutsatsen (ett klimat per region) ändras inte.

2. **H = 0,66 och σ(L) ∝ L^H.** Gagnons H är exponenten för *medelbeloppet* av höjdskillnaden (första momentet; ekvation 10, ξ(q) = qH − K(q)). Spridningen, som kapitlets formel beskriver, skalar med ξ(2)/2 = 0,55 med Gagnons egna tal [egen räkning ur β = 2,10]. Två saker följer. Kapitlet bör inte sätta Gagnons 0,66 i formeln för σ(L) utan att säga vilket moment som avses. Och "its median over the sixty tiles was 0.66, the same as Gagnon's continents" jämför två olika definierade exponenter, om projektets H är mätt ur reliefens spridning mot skala; likheten kan vara en tillfällighet. Modellens 0,56 ligger för övrigt nära Gagnons andramomentsvärde 0,55. Det här bör redas ut mot `rapporter/2026-12-03-topografins-statistik.md` innan meningen står kvar.

3. **Tabellens spektrallutningar och H hänger inte ihop som en ren fraktal.** Med β = 2H + 2 motsvarar landskapens 3,70 / 2,79 / 2,72 H = 0,85 / 0,40 / 0,36, inte 0,66 [egen räkning]. Det är inget fel i mätningen, men kapitlets mening att lutningen "is tied to H" bör få förbehållet att sambandet bara gäller en monofraktal yta (`gagnon-2006`: β = 1 + 2H − K(2)).

4. **"steepens below about a kilometre, as Perron describes".** Perrons brytpunkter ligger vid 180 och 250 m, och lutningen under dem är 5,2 och 4,5, alltså över 4 och utanför det en fraktal yta kan ha. Projektets brytpunkt ligger vid en kilometer med lutningen 3,7, som fortfarande är inom det fraktala intervallet. Riktningen är densamma; skalan och styrkan är det inte. Perron påpekar dessutom att en 30-metersmodell knappt kan se hans brytpunkt.

5. **"with m about 0.5 and n about 1".** Det är den gängse förenklingen, inte ett mätresultat. Howard och Kerby mätte 4/9 och 2/3. `lague-2014` visar att data för lutning mot erosionstakt i de flesta fall kräver n omkring 2. Belagt är kvoten m/n omkring 0,5. Förslag: skriv att kvoten är omkring en halv och att n är omstritt, och att försöket valde n = 1.

6. **"the continents a few hundred metres above sea level"** stämmer med `eakins-2012`. Uppdragets tal +0,8 km för toppen stöds däremot inte, se ovan. Tabellhänvisningen `[table~1]{eakins-2012}` för 29 % land gick inte att kontrollera i pdf:ens textlager.

7. **Skorpans tjocklek "some 35 to 40 kilometres".** `christensen-1995` ger 41,1 km som arealvägt medel och skriver att tidigare uppskattningar var 10–20 % för låga; USGS populärskrift säger omkring 30. "About 40" är bättre belagt än "35 to 40".

8. **Jämförelsen med andra planeter**, om den förs in: Venus är unimodal, men Mars är bimodal mot masscentrum (`aharonson-2001`). "Venus eller Mars unimodala fördelning" stämmer alltså bara för Venus.

9. **"Gagnon ... no natural break in between".** Källan säger att skalningen för moment upp till ordning två håller inom ±45 % ned till omkring 40 m, och att brottet vid 40 m i den finaste höjdmodellen troligen beror på träd. Kapitlets mening är förenlig med det, men "a single scaling law" bör förstås som en multifraktal skalning, inte en enda exponent; samma artikel visar att en enda exponent inte räcker.

10. **"This is why real landscapes have few closed hollows: the rivers have cut through the sills"** står utan källa och jag har inte hittat någon som säger det rakt ut (avsnitt 6 ovan). Meningen är rimlig men bör antingen få en källa eller formuleras som kapitlets egen slutsats ur Gilbert och ur erosionsförsöket.
