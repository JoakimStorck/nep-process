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
