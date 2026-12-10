# Bilden — landskapet sett från en plats

Grunddokument för visningen som mätinstrument: stillbilder av landskapet och
floran från en vald kameraposition. Viewerns karta ovanifrån
(`viewer_pygame.py`, `viewframe.py`) har sin historik i KRONIKA.md under
"ögat"; det här dokumentet gäller bilden från marken och från godtycklig
kamera.

**Pygame-viewern är utfasad** (användarens beslut 4 december). Webbklienten
i `web/` (three.js, avsnitt 10.5) är viewern. Pygame-viewern underhålls inte
längre och ska tas bort (TODO P9). Det som här står om viewern ovanifrån är
historik.

Del I (avsnitt 1–6) är stillbilden, byggd och mätt. Del II (avsnitt 7–17)
är ett whitepaper om landskapet i realtid: en vy man rör sig igenom i
förstaperson, med simuleringen på en server och ritningen i en klient, för
världar upp till 2048² celler. Del II är *Beslutad* (2 december) och
byggs enligt avsnitt 18; ingenting i den är byggt än.

Status per avsnitt: *Byggt*, *Mätt*, *Beslutat*, *Förslag*, *Falsifierat*.

---

# Del I — Stillbilden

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

**In i en vy i realtid.** *Beslutat 2 december, se del II.* Beslutet den 28
november var att vänta med realtid tills stillbilden visat vad den kan mäta.
Användaren vill kunna röra sig genom världen i förstaperson, och del II
beskriver hur och i vilken ordning det byggs. Det som återanvänds är
plantans geometri (avsnitt 3), som därför hålls som en egen funktion.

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
| plantans höjd | skottets mekanik, `phenotype.skott_hojd` (0344): skottets ärvda höjd, lägre tills plantan väger ett helt skott | **modellens storhet**; ljuset delas efter den (0342) |
| kronans bas | noll: bladen från marken till höjden, som ljuspasset lägger dem (0342) | **modellens**, tills kronan |
| antalet skott | skottmassan delad med ett skotts massa vid plantans höjd (`viewframe.skott_antal`, 0345) | **modellens storhet** |
| skottets bladyta och stjälk | bladytan 20 m²/kg · M(h) · (1 − s(h)), stjälkens diameter ur tvärsnittet S / (ρ_torr · h) (`viewframe.skott_form`, 0350) | **modellens storhet** |
| buske eller tuva | stillbilden: `s ≥ 0,5`; webbläsaren: skottens form följer styvheten steglöst, bladens ställning, kvot och böjning (9.12) | **konvention**, styr bara ritningen |
| plats inom cellen | utströdd ur organismens id | **konvention**; modellen har ingen |
| djurets kroppsform | ellips, längd `0,33 · M^(1/3)` m | **konvention** |
| sol, himmel, dis | fast sol, dis med skalan 2,5 km | **konvention** |

---

## 3. Plantans geometri — *Förslag*, byggd som ritkonvention

`viewframe.vaxtgeometri` ger höjd, kronradie och bladandel per planta (i
`platsbild.py` till 0298, flyttad så att stillbilden och vyn i realtid har
samma ägare):

- **Höjden** är skottets höjd, `phenotype.skott_hojd` (0344; floran
  10.11b–c): den ärvda höjd ett skott byggs för, eller lägre så länge plantan
  väger mindre än ett skott. Det är samma höjd som ljuspasset delar ljuset
  efter. Före 0344 var höjden Greenhills pelare av hela plantans
  strukturmassa (0341), som gjorde varje tung planta hög.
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

- ~~Realtid och integrering i viewern~~ — omprövat, se del II.
- **Nya fält i världen eller i store:n för bildens skull.** Bilden läser det
  som finns; det som saknas ritas som konvention eller byggs i dynamiken av
  egna skäl. Del II håller regeln: sammandrag per cell räknas i `viewframe.py`
  ur befintliga fält och skrivs aldrig tillbaka.
- **Försköning.** Ingen textur, inget gräs eller löv som modellen inte har.
  Del II preciserar gränsen i avsnitt 9: modellens *statistik* får ritas med
  en *placering* som är konvention, men ingenting får ritas som modellen inte
  har en storhet för.

---

# Del II — Landskapet i realtid (whitepaper)

*Status: skriven som förslag 2 december 2026 och beslutad samma dag av
användaren ("vi genomför dem"). Bygginstruktionen är avsnitt 18 och
arbetspaketet P9 i TODO.md. Ingenting är byggt; ett avsnitt blir* Byggt
*eller* Mätt *först när dess patch finns i KRONIKA.md.*

## 7. Sammanfattning — *Beslutat* (2 december)

Vi föreslår en vy i förstaperson där man går, klättrar eller flyger genom
den simulerade världen medan simuleringen kör på en server. Klienten är en
webbsida med WebGL2, serverad av simuleringen själv, och kameran rör sig
helt lokalt. Servern skickar världens tillstånd i **rutor** i flera
upplösningar, och klienten hämtar bara det den ser. Trafiken och ritningen
beror då på vad som syns, inte på världens storlek, och samma konstruktion
bär 256² och 2048² celler.

Bilden förblir ett mätinstrument. Varje sak som ritas är antingen en storhet
i modellen eller en uttalad konvention (avsnitt 15). Det som gör landskapet
vackert ska komma ur ljuset, luften och modellens egen variation, inte ur
tillägg. Den svåraste delen, och den som avgör om bilden ser ut som ett
landskap, är mellanavståndet 300 m – 2 km. Avsnitt 9 beskriver hur ett
landskap faktiskt ser ut där och hur vi fångar det.

## 8. Problemet — *Mätt* (2 december)

### 8.1 Dagens två ritare räcker inte

- **Viewern ovanifrån** ritar en karta pixel för pixel med numpy på
  processorn. Bildrutan är ett JSON-huvud och råa arrayer, kvantiserade och
  zlib-komprimerade; höjden skickas en gång per anslutning.
- **Stillbilden** (del I) ritar på processorn med PIL, i målarordning utan
  djupbuffert. En bild tar sekunder. Den visar hexagonfacetter, sågtandade
  stränder och plantor som platta klickar.

### 8.2 Dagens bildruta skalar med världen

Syntetisk bildruta med 2048² celler, cellfälten men inga plantrader eller
djur, packad med dagens `pack()`:

| | okomprimerad | komprimerad | packning | uppackning |
|---|---|---|---|---|
| demovärldens fält upprepade 8×8 | 41,9 MB | 1,7 MB | 325 ms | 79 ms |
| slumpbrus (övre gräns) | 41,9 MB | 22,4 MB | 552 ms | 69 ms |

Upprepningen komprimeras orealistiskt väl, eftersom samma 256 celler
återkommer inom zlibs fönster; en verklig värld ligger mellan raderna.

*Mätt i verklig skala (0296):* vid 1024² är rutan 2,08 MB komprimerad (10,5
okomprimerad), `frame_from_pop` 15 ms och `pack` 58 ms, mot 2,8–3,8 s per
tick. Det pekar på omkring 8 MB vid 2048². 2048² gick inte att starta
(cykel i avrinningsnätet, öppen punkt i KRONIKA).
Packningen sker i simuleringens tråd (`publish` i tickloopen). Servern
bygger dock högst en ruta per tick, och vid 1024² är det 2–3 % av ticken
(0296). `claim_starts` är
16,8 MB även när den är tom. Den gamla viewern har alltså samma problem vid
2048², oberoende av 3D-vyn.

### 8.3 Höjden kvantiseras till 8 bitar — *rättat i 0297*

Höjdspannet i demovärlden (`f6-s1-t4566-0268.npz`) är 34 m, alltså 0,13 m
per steg. En värld med berg och hav kan ha 1–2 km spann, och då blir stegen
4–8 m: terrasser. Höjden skickas en gång, så 16 bitar kostar nästan inget.

### 8.4 Det som syns kring kameran skalar med tätheten, inte med världen

Plantor kring en kamera i demovärlden (201 135 plantor, månad 150 efter
0268): 3 172 inom 160 m, 11 252 inom 300 m, 27 237 inom 500 m och 92 861
inom 1 km. Vid toppen på 12,5 plantor per cell blir det omkring fyra gånger
fler. P8 räknar med omkring 25 miljoner plantor vid 2048².

## 9. Landskapet på avstånd — *Beslutat* (2 december)

Formen är beslutad. Talen i 9.1 och 9.3 är egna räkningar; påståendena i
9.2 och reflektanserna väntar på källorna i avsnitt 17 och märks när de
belagts.

### 9.1 Vad som syns: geometrin

En skärm på 1 920 pixlar med 90° bildvinkel har 8,2·10⁻⁴ rad per pixel,
omkring tre gånger grövre än ögats upplösning på en bågminut. Skärmen är
alltså gränsen. En pixel täcker på marken:

| ögonhöjd | avstånd | bredd per pixel | djup per pixel |
|---|---|---|---|
| 1,7 m | 300 m | 0,25 m | 43 m |
| 1,7 m | 1 km | 0,82 m | 480 m |
| 1,7 m | 2 km | 1,6 m | 1,9 km |
| 50 m | 1 km | 0,82 m | 16 m |
| 50 m | 2 km | 1,6 m | 65 m |
| 300 m | 1 km | 0,82 m | 2,7 m |
| 300 m | 2 km | 1,6 m | 11 m |

Tre följder bestämmer karaktären:

1. **Från marken klappar markplanet ihop.** På 1 km från ögonhöjd täcker en
   pixelrad 480 m mark i djupled, alltså ett femtiotal celler. Markens yta
   syns inte längre. Det man ser är det som **står upp**: ett träd på 15 m är
   18 pixlar högt på 1 km och 9 på 2 km, en buske på 1 m en pixel på 1 km och
   ett grässtrå på 0,3 m en pixel på 300 m. Landskapet blir en följd av
   **profiler**: skogsbryn, åsar, enstaka träd mot himlen. Fälten blir smala
   vågräta band. Markens färg betyder nästan ingenting bortom några hundra
   meter.
2. **Vegetationen sluter sig mot horisonten.** En siktlinje från 1,7 m som
   når marken på avståndet D går genom ett vegetationsskikt av höjden h
   under de sista h·D/H metrarna. Med λ plantor per m², kronradie r och den
   sträckan blir chansen att se bar mark ungefär exp(−λ·2r·h·D/H). Det är en
   geometrisk uppskattning, och formen ska tas ur Li & Strahler 1992 vid
   bygget. Med demovärldens tal (0,03 plantor per m², r ≈ 0,5 m, h ≈ 0,5 m)
   blir den omkring 7 % på 300 m och 10⁻⁴ på 1 km. **Även en gles stäpp ser
   sluten ut på avstånd.** Det är därför ett glest gräsland ser grönt eller
   gyllene ut mot horisonten men brunt under fötterna. Det är modellens egen
   täthet som avgör var övergången sker.
3. **Uppifrån öppnar sig mosaiken.** Från 50 m höjd täcker en pixel 16 m i
   djupled på 1 km, alltså ungefär en cell, och från 300 m upplöses enskilda
   kronor. Där syns landskapets **mönster**: fläckar av skog och öppen mark,
   skarpa bryn, stråk längs fåror och sjökanter, och skillnader mellan dal
   och höjd.

### 9.2 Vad som syns: ljuset

- **Skog är mörk.** En krontäckning fångar ljuset i sina egna skuggor och
  luckor, så skog reflekterar ungefär hälften så mycket som gräsmark. Det är
  storleksordningen i litteraturen och ska beläggas med källa (avsnitt 17).
  Mörkret kommer ur strukturen, inte ur bladens färg.
- **Riktningen mot solen avgör mer än något annat.** Med solen i ryggen göms
  skuggorna bakom det som kastar dem, och vegetationen lyser upp i en
  **hotspot** kring ens egen skuggas riktning; färgerna blir ljusa och
  platta. Mot solen är samma landskap mörka siluetter med ljusa kanter. En
  kronas reflektans beror starkt på vinkeln (BRDF), och det är den som ger
  landskapet djup. MODIS använder en etablerad modell för det, Ross-Thick
  och Li-Sparse (Wanner m.fl. 1995, Lucht m.fl. 2000), och dess parametrar är
  kronans höjd, form och täthet, alltså storheter modellen har.
- **Låg sol ger relief.** Långa skuggor gör böljande terräng läsbar. Solens
  höjd följer modellens latitud och årstid (`klimat.py`), så den är modellens
  och inte en konvention.

### 9.3 Vad som syns: luften

Kontrasten mot horisonten avtar som `C = C₀ · exp(−σ d)`, och sikten är
`V = 3,912/σ` (Koschmieder 1924). Vid 30 km sikt finns 88 % av kontrasten
kvar på 1 km, 77 % på 2 km och 52 % på 5 km. Vid 10 km sikt, ungefär
stillbildens dis på 2,5 km, är det 68, 46 och 14 %. Ljuset som sprids in
längs siktlinjen är blått (Rayleigh) och vitt (aerosol). Därför blir
avlägsen skog blågrå och avlägsna fält bleka, och kulisserna skiljs åt av
luften mellan dem. I en värld på 22 km avgör sikten hur mycket av världen
som syns från en topp.

### 9.4 Vad som syns: årstiden

Bladens tillstånd ändrar landskapets färg mer än något annat över året:
grönt i tillväxten, gult och brunt när bladen dras in, blek och fuktmörk jord
där det är glest. Modellen har bladandelen, bladunderskottet, markfukten och
förnan per cell. Molnigheten per månad finns ur CRU, och den kan bära
molnskuggor (formen är konvention, andelen modellens).

### 9.5 Vad det betyder för bilden

Mellanavståndet kan inte ritas som "en planta per cell" och inte heller som
en målad markyta. Det som ska bäras är:

- **profilen:** vegetationens höjd och dess skarpa övre kant mot himlen och
  mot nästa kuliss;
- **slutningen:** att vegetationen blir tät mot horisonten i den takt
  modellens täthet ger;
- **strukturens ljus:** mörk skog, ljusa fält, hotspot och motljus ur
  kronornas form och täthet;
- **mosaiken** sett uppifrån: fläckar, bryn och stråk ur modellens fält;
- **luften:** kontrast och färg mot avståndet;
- **årstiden:** bladens och markens tillstånd.

### 9.6 Tre band, en sanning

Alla tre banden ritas ur samma plantor och samma geometri (avsnitt 3), så
att medelvärdet över en cell blir detsamma oavsett band.

| band | avstånd (riktvärde) | ritas som | data |
|---|---|---|---|
| nära | 0–300 m | varje planta som en egen modell med skugga | plantrader i en cirkel kring kameran |
| mellan | 300 m – ~1,5 km | **varje planta som en impostor**: en bild av samma modell, sedd från rätt håll, på plantans plats, skalad och färgad efter dess tal | plantrader i rutor, ~8 byte per planta, uppdaterade i florans takt |
| fjärran | bortom ~1,5 km, och uppifrån där en planta är under en pixel | **kronskiktet**: terrängen höjd med vegetationens höjd, färgad med en geometrisk-optisk modell ur cellens statistik | sammandrag per cell, ~8 byte |

**Mellanbandet ritar de verkliga plantorna, förenklade.** I en ring mellan
300 m och 1,2 km ligger omkring 42 000 celler, med 6,5 plantor per cell
(M0:s jämvikt) omkring 275 000 plantor. Som impostorer är det två trianglar
var, vilket är lätt för grafikkortet. Över tråden blir det 2–4 MB första
gången rutorna hämtas och sedan bara ändringar, eftersom floran ändras i
dygns- eller veckotakt. Fördelen är avgörande: det är **samma** planta man
närmar sig, så ett träd i fältet på 1 km står kvar på samma plats när man
går fram till det.

Impostorerna förberäknas en gång i klienten ur närbandets modeller, i ett
litet bibliotek av former (avsnitt 10.3) och från flera vinklar
(oktaedriska impostorer). De skuggas med kronans BRDF och med en
skuggningsterm ur cellens täthet, så att ett bestånd blir mörkare inuti än i
brynet.

**Fjärranbandet ritar statistiken.** Per cell: plantor per m² (λ),
medelhöjd och högsta höjd, medelkronradie, bladarealindex (Λ), bladandel och
medelstruktur. Ur dem räknas:

- **profilen:** terrängens siluett höjs med vegetationens höjd, så att en
  skog på en ås bryter horisonten och ett skogsbryn blir en vägg;
- **ljuset:** andelen solbelyst krona, skuggad krona, solbelyst mark och
  skuggad mark, som funktion av sol, siktlinje och kronornas täthet, höjd och
  form (Li & Strahler 1992; fyra komponenter). Pixelns färg är summan av
  komponenternas reflektans, och hotspot och motljus följer av geometrin;
- **slutningen:** markens andel faller längs siktlinjen enligt 9.1 punkt 2.

**Övergångarna** tonas över 100–200 m med dithering, inte med genomskinlighet.
Kravet är mätbart: för varje cell i övergången ska medelluminansen vara
densamma ritad i båda banden, inom ett fastlagt tröskelvärde. Det är ett
test som går att köra automatiskt.

### 9.7 Kloner och kohorter

P8 föreslår kloner för gräs och örter och kohorter för groddplantor, så att
en slot bär många skott. A8 (TODO 1) väntar på beslutet om vad en modellplanta
motsvarar. Bilden måste klara båda: en slot med en yta och ett antal skott
ritas som en fläck av skott, utströdda med samma konvention som platsen i
cellen. Det är samma statistiska maskineri som fjärranbandet, tillämpat
nära.

### 9.8 Böljande fält

"Böljande" bärs i första hand av terrängen: släta fält över mjukt kuperad
mark, där låg sol ger mjuka ljusgradienter. Det kräver interpolerade normaler
(avsnitt 11) och solen ur modellen. **Vind i gräset finns inte i modellen**,
som räknar med en fast vind på 2 m/s i ET₀. Vågor som rör sig över ett fält
vore en konvention utan storhet bakom, och den ritas därför inte (avsnitt
16).

### 9.9 Vad bilden kommer att visa i dag — *ska mätas om efter 0295*

Med floran efter P2–P4 (bladarealindex 0,5, 275–314 g/m², 76–79 % av ljuset
till marken) visar bilden en gles stäpp: grönt mot horisonten, brunt under
fötterna, enstaka buskar i profil. **Skog uppstår i bilden när modellen
bygger skog**, alltså när P6 ger kronor och stjälkar som når höjd. Bilden
ska inte ligga före dynamiken.

### 9.10 Närbandet som det byggdes — *Byggt* (0315–0317)

Servern skickar varje planta i en cirkel kring kameran (10.3, protokoll 16).
Sidan (`web/js/flora.js`) ber om en cirkel på 325 m när kameran flyttat sig
25 m och ritar plantorna inom 300 m som instanser. Formbiblioteket är en
konvention, och formen väljs steglöst ur talen:

- **Kronan** är en ellipsoid med modellens kronradie som vågrät halvaxel och
  höjden L ur `vaxtgeometri`.
- **Styvheten**, `smoothstep(0,35; 0,65; struktur)`, går från tuva till buske
  som i stillbilden. En böjlig planta krymper i höjd när bladen dras in
  (0,35 + 0,65 · bladandel), och en styv krymper i bredd (√bladandel).
- **Stammen**: vid hög struktur och höjd lyfts kronans bas till 45 % av
  höjden, med vikten `smoothstep(0,5; 0,85; struktur) · smoothstep(1; 3; L)`,
  och en stam syns under kronan.
- **Färgen** är stillbildens: styv och böjlig grön, ±20 % per planta ur id,
  mot brunt när bladandelen faller. Kronan mörknar mot sin bas (0,55),
  konvention för självskugga. Ljuset är markens plus återkastet från marken
  på nedåtvända ytor (albedo 0,2); utan det var undersidorna svarta.
- **Platsen** i cellen är modellens, `store.pos_x`/`pos_y`
  (`docs/vaxternas-livscykel.md` 2): likformigt i sexhörningen ur id
  (0416; sedan 0498 även för plantor ur frö). Vyn och stillbilden läser
  fältet.
  Marken under plantan läses ur terrängens yta.
- **Kanten** tonas ut med dithering över de sista 60 m. Inom bandet ritar
  marken inte täckningens gröna ton, eftersom plantorna själva bär den där.

**Mätt** i `f6-256-utan-fauna-jamvikt`: 6 000–15 000 plantor inom 300 m,
131–320 kB per bildruta. Att bygga om instanserna tar 0,9 ms per bildruta
för 6 077 plantor. Bildtakten på arbetsstationen är inte mätt, eftersom
Firefox utan fönster ritar i mjukvara här. Bilder: `runs/bild3d/c1-*.png`.

Det bilden visar om modellen: kronorna är upp till 5 m i radie och 7 m
höga, och marken mellan dem är bar, fast 78 % av cellerna är slutna.
Slutenheten är anspråket på yta (rötterna), medan kronan är bladens
täckning `1 − exp(−k Λ)`. Utan skuggor (C5) är den bara marken ljus under
kronorna.

### 9.11 Mellanbandet som det byggdes — *Byggt* (0318–0320)

Användaren såg en skog av plantor inom 300 m och en slät grön matta bortom,
och ville se varje planta också längre bort, med lägre detaljrikedom.
Mellanbandet togs därför före cellstatistiken (C2) och fjärranbandet (C3).

- **Data:** plantraderna i rutor (0318), med tonen ur id (0319). Sidan ber
  om de rutor som ligger inom 1,5 km, och servern förnyar dem högst var 4:e
  sekund. I demovärlden är det hela världen, 440 000–460 000 plantor.
- **Formerna är närbandets**, med färre trianglar: kronan som ikosaeder (20
  trianglar mot 80), tuvan med 3 strån mot 7, och ingen stam, som är under en
  bildpunkt bortom 300 m.
- **Tuvan** är ny i båda banden. En planta ritas som krona med sannolikheten
  `s_styv` och annars som tuva, valt ur tonen, så att samma planta alltid får
  samma form och andelen kronor följer styvheten. Tuvan är strån som böjer sig
  utåt från basen, med höjden `L · (0,35 + 0,65 · bladandel)` och vidden
  kronradien, minst en tiondel av höjden (konvention).
- **Övergångarna** görs med dithering: över 240–300 m ritas varje pixel av
  precis ett av banden, och mellanbandet tonas ut över 1,3–1,5 km. Marken
  bär inte täckningens gröna ton där plantorna ritas.
- **Sidans arbete:** rutorna packas upp ur en kö, högst 4 ms per bild,
  eftersom markhöjden under 460 000 plantor tar 46 ms på en gång. Att bygga
  om instanserna tar 2 ms.

Bildtakten på arbetsstationen är inte mätt. Mellanbandet är omkring 11
miljoner hörn per bild. Bilder: `runs/bild3d/c4-*.png`.

**Vad bilden visade om modellen:** plantor står i havet. Frön gror i
havsceller, och efter 300 dygn står 0,76 % av plantorna där (2 300 stycken,
median 39 g), en andel som växer. Se öppna punkter och floran 10.10.

### 9.12 Plantan som sina skott — *Byggt* (0345–0351)

En planta är n skott av samma ärvda höjd (0344). Bilden ritar varje skott i
sin storlek. Modellens tal per planta:
- höjden h;
- antalet skott n (0345);
- skottets bladyta a med alla blad kvar, 20 m²/kg · M(h) · (1 − s(h)), och
  stjälkens diameter d (0350);
- bladandelen;
- plantans del av cellens täckta yta, radien r.

Resten är konvention och står i `flora.js` och i HUD:en. Förlagan är
gräsplantans byggnad (Kelvinsongs schema "Grassy grass plant", Wikimedia
Commons, återgivet på evolution.earthathome.org/grasses/morphology). Den
ger delarna men inga mått.

- **Skottet** är en stjälk med diametern d, ritad som ett band mot kameran,
  och L blad. Bladen sitter omväxlande, i två rader (180°) när skottet är
  böjligt som gräsets och i spiral (137,5°) när det är styvt. Styvheten är
  smoothstep(0,35; 0,65; s), och `s` följer av höjden.
- **Fästena:** böjliga skott har bladen från basen till knappt halva höjden
  (gräsets slidor), styva upp till nio tiondelar. Bladen täcker tillsammans
  sträckan från marken till h, som ljuspasset lägger dem (0342).
- **Bladet** har ytan a/L. Längden och bredden följer ur ytan och kvoten
  längd/bredd, som är 20 för böjliga och 2,5 för styva skott. Formen längs
  bladet är 1 − t² (strå) eller sin(πt) (skiva), med ytan 0,65 av längd ·
  bredd. Gräset på 0,2 m får blad på cirka 19 × 1 cm.
- **Böjningen:** bladet lämnar stjälken 20° (böjligt) till 55° (styvt) från
  lodlinjen och böjer sig nedåt, mer för böjliga blad. Det når inte över
  1,05 h; ett blad som skulle göra det lutas ut.
- **Betet** tar bladens toppar: längden går ned med bladandelen.
- **Fötterna** sprids över 0,75 r i en R2-följd, så att varje början av
  följden täcker fläcken jämnt.
- **Antalet ritade skott** är alla upp till ett tak som faller med
  avståndet (0353): 1 024 inom 6 m, 256 till 25 m, 64 till 90 m, 16 bortom
  120 m och 4 i mellanbandet, med 6, 4, 3, 3 respektive 2 blad per skott.
  Taket glesnar steglöst inom varje nivå mot nästa nivås. Ritas färre skott
  än plantan har, breddas bladen med n/K, högst 6 gånger (16 i
  mellanbandet). I 0351 var taken 128, 32, 8 och 3.
- **Höjden** varierar ±10 % mellan skotten.

**Mätt** i `oppen6`, frö 1, i Firefox utan fönster (0351):
- tid per bild: 1,4–1,7 ms på RTX 5060 Ti, varav floran 0,7–1,2 ms;
  19,3 ms på AMD Raphael, mot 27–28 ms med 0346:s former;
- 2,8–3,4 miljoner trianglar och 64–70 ritanrop per bild;
- självtestet OK.

**Bara en liten del av bladytan ritas.** Modellens bladyta är fem gånger den
täckta ytan (LAI 5 över den), och plantorna nära kameran har omkring tusen
skott var. De ritade skotten bär 18 % av bladytan inom 15 m, 8 % ut till
60 m och 3 % längre bort (`runs/c1/ritad-yta.js`). Marken mellan plantorna
syns därför bar, fast 89 % av cellerna är slutna.

Det mesta av bladytan syns inte ändå, eftersom bladen ligger i flera skikt.
Täckningen är 1 − e^(−k·LAI) ≈ 0,92. Bilden behöver det översta skiktet,
inte alla blad.

Bilder: `runs/bild3d/skott-ogon.png`, `skott-tva.png`, `skott-tio.png` och
`skott-hogt.png`.

**Taken höjda (0353).** Användaren: "Vi är fria att ändra antal skott som
ritas ut på olika avstånd." Mätt i `oppen6` på RTX 5060 Ti:

| | taken 0351 | taken 0353 |
|---|---|---|
| ritad andel av bladytan, nivå för nivå | 18 / 8 / 3 / 3 % | 79–83 / 55–58 / 18 / 6 / 4 % |
| grafikkortets tid per bild | 1,4–1,7 ms | 1,8–2,4 ms |
| trianglar per bild | 2,8–3,4 miljoner | 3,9–5,0 miljoner |
| bildtakt i sidan | 60/s | 60/s (16,7 ms) |

Bilder: `runs/bild3d/tak-*.png`. På AMD är taken inte mätta.

**Markens ton under plantorna (0352).** Före 0352 var marken jord där
plantorna ritas en och en, eftersom plantorna skulle bära täckningen själva.
Nu bär marken täckningens gröna ton även där, med samma konvention som
bortom banden: anspråket gånger 4, mot (0,10; 0,19; 0,06). De ritade skotten
står ovanpå som ett stickprov. Marken är platt, så tonen ligger på marknivå
fast bladen sitter upp till h. Sedan 0357 lyfts marken mot kronskiktets
höjd (9.15).

*Ersatt i 0359:* på land bär kronskiktet (9.16) den bladyta som inte ritas,
med bladens täckning ur Λ i stället för anspråket gånger 4. Tonen finns kvar
bara på botten under vatten. Anspråket överskattade täckningen: det mättas
vid 0,25, medan bladens täckning i `oppen6` har median 0,18.
Bilder: `runs/bild3d/mark-*.png`.

**De stående döda (0363).** Plantan ritas som sitt stående skott, levande
plus döda (0361, 0362): skottens antal och höjd räknas ur hela det stående
skottet. Ett blad är stående dött med sannolikheten lika med de dödas andel
av plantans bladyta, valt ur bladets och skottets nummer, så att samma blad
är dött från bild till bild. Det döda bladet ritas i halmens färg
(150, 130, 80), ±15 %. Bladandelen, det betade, gör nu bara bladen kortare.
Före 0363 drog den också färgen mot brunt, vilket var fel för betade blad.
I `oppen6` är de döda 22 % av bladytan i median. Bild:
`runs/bild3d/dod-nara.png` och `dod-hog.png`, med halmen överst och de döda
i de levandes färg underst.

*Ersatt:* 0346 ritade plantan som upp till 8 element, vart och ett n/K skott
med en bladklump. Elementens yta skulle täcka fläcken, och då blev klumparna
platta skivor som stråna stack upp genom (användaren, 3 december).

### 9.13 Bildens kostnad och gallringen — *Mätt*, *Byggt* (0347)

Inför mer verklighetstrogna plantor mättes var bildens tid går, i `oppen6`
med frö 1, i Firefox utan fönster, 1366 × 682 bildpunkter. Kamerorna står
1, 10 och 60 m över marken. Skripten ligger i `runs/c1/matning*.js`.

**Grafikkortet.** Maskinen har två. Användarens Firefox ritar på
processorns inbyggda grafik (AMD Raphael, radeonsi); RTX 5060 Ti driver
ingen skärm och används inte av webbläsaren. Firefox kan läggas på
NVIDIA-kortet med PRIME:

    __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json firefox

HUD:ens sista rad (0349) visar bildtiden, loopens JavaScript-tid och
grafikkortet som webbläsaren uppger det. Firefox ger ett grovt namn: AMD
visas som "Radeon HD 3200 Graphics, or similar" och RTX 5060 Ti som "NVIDIA
GeForce GTX 980, or similar".

**Metod.** Grafikkortets tid mäts som 30 bilder i följd med en enda
synkronisering efteråt. Synkroniseringen kostar 70–90 ms utan fönster, och
med en per bild skulle den dölja allt annat.

| | AMD Raphael | RTX 5060 Ti |
|---|---|---|
| hela scenen, ms per bild | 23–33 | 1,4–1,7 |
| utan floran | 12–20 | 0,5–0,9 |
| floran ensam, full upplösning / halv / kvarts | 21,8 / 11,8 / 8,4 | 1,1 / 0,8 / 0,7 |
| bildtakt i sidan, ms per bild | 30–68 (en mätning 156) | 16,6 (låst vid 60 Hz) |
| JavaScript per bild | 1–7 | 0,6–1 |

På AMD växer florans tid med antalet bildpunkter. Två tredjedelar av den
går till bildpunkterna (ljuset och luften räknas per bildpunkt, med
kantutjämning) och en tredjedel till hörnen. JavaScript tar en liten del:
uppackningen av närbandet kostar 1,4–5,6 ms per bildruta från servern,
som kommer 8–12 gånger i sekunden.

**Gallringen (0347).** Före 0347 räknades hörnen för alla plantor i banden
i varje bild, men bara 21–39 % av plantorna ligger i synfältet. Nu delas
varje band i kvadratiska bitar, var och en ett eget instansat nät med en
gränssfär, och three.js hoppar över bitarna utanför synfältet:
- bitarnas sida är 30 m i detaljnivån, 75 m i närbandet och 250 m i
  mellanbandet, omkring 125 bitar och 65 ritanrop per bild;
- de synliga bitarna ritas närmast först;
- utfall: 1,7–2,1 miljoner trianglar per bild mot 2,8–3,5 miljoner utan
  gallring;
- tid: RTX 5060 Ti 1,3–1,8 ms mot 1,6–2,0 ms; AMD 27,5–28,7 ms mot
  27,6–29,6 ms;
- bilden är densamma: noll bildpunkter skiljer mellan gallrat och ogallrat
  i alla tre kamerorna.

Gallringen sparar lite i dag, eftersom AMD begränsas av bildpunkterna och
NVIDIA-kortet knappt märker scenen. Den sparar mer när plantorna får fler
hörn.

**Slutsats för plantornas form:**
- på NVIDIA-kortet finns utrymme för omkring tio gånger fler hörn och
  bildpunkter vid 60 bilder per sekund;
- på AMD är det bildpunkterna som kostar. Ljuset per hörn i stället för per
  bildpunkt, färre ytor som ritas ovanpå varandra och lägre upplösning för
  plantorna är de vägar som återstår att mäta.

### 9.14 Terrängens egen skugga — *Byggt* (0354, C5 första delen)

Skuggtexturen räknas på grafikkortet (`terrang.js`, `SKUGGA_FRAG`). Den har
två texlar per cell över hela texturens yta, regionen och omlandet. För
varje texel marscherar en stråle mot solen över samma Catmull-Rom-yta som
terrängen:
- steget börjar på 2 m och växer 15 % per steg, 48 steg, till omkring 1,6 km;
- synligheten är den andel av solskivan som står över horisonten i strålens
  riktning, 0,5 + Δh / (s · 2α), med solskivans vinkeldiameter
  2α = 0,53° (`SOL_R` i atmosfar.js). Halvskuggan är alltså den som en
  skarp kant ger;
- texturen räknas om när höjden ändrats, eller när solen vridit sig mer än
  0,25° och minst en sekund gått.

Ljusfunktionen `ljusAv`, som terrängen, vattnet, plantorna och djuren delar,
dämpar solens direkta ljus med texturen under punkten. Himlens ljus är
oskuggat, och plantor och djur får markens skugga under sig.

**Mätt** i `oppen6`:
- passet tar 1,0 ms på RTX 5060 Ti och 18,6 ms på AMD Raphael, med
  658 × 658 texlar;
- vid solhöjden 3,8° ligger 9,5 % av texturen i skugga, och vid 30° ingen;
  regionens sluttningar är flackare än 30°;
- bilder: `runs/bild3d/c5-medutan.png` (sol 6°, med skugga överst, utan
  underst) och `runs/c1/skuggtextur-5.5.png` (texturen vid 3,8°).

**Plantornas skuggor (0355).** En skuggkarta från solen täcker ±50 m kring
kameran med 4096 × 4096 texlar, 2,4 cm per texel. Kartans mitt låses till
texelrutnätet, så att skuggorna inte fladdrar när kameran rör sig.
Närbandets tre närmaste nivåer, ut till 120 m, ritas in med samma
hörnskuggare som i bilden och samma avståndsnivåer.

Ljusfunktionen läser kartan för alla ytor:
- punkten flyttas 5 cm mot solen, så att en yta inte skuggar sig själv;
- djupet jämförs i 3 × 3 texlar;
- mot kartans kant, från 70 till 95 % av halva bredden, tonas skuggan bort,
  så att ingen strimma syns;
- bortom 50 m har plantorna bara terrängens skugga och sin konventionella
  självskugga mot basen. Djuren kastar ingen skugga.

**Mätt** i `oppen6` med solen låst på 25°:

| | RTX 5060 Ti | AMD Raphael |
|---|---|---|
| skuggpasset | 1,6 ms | 12,5 ms |
| bilden, med plantornas skugga | 3,85 ms | 64,6 ms |
| bilden, utan | 3,55 ms | 57 ms |
| bildtakt i sidan | 60/s | 12/s (83 ms) |

Skuggpasset ritar 7,1–7,6 miljoner trianglar. På AMD är bilden för tung
sedan 0353:s tak. Bilder: `runs/bild3d/c5b-tva.png`, med skugga överst och
utan underst.

### 9.15 Kronskiktets höjd — *Byggt* (0357, C3 första delen)

Marken lyfts till medelhöjden av den yta man ser uppifrån. I en cell täcker
bladen andelen `1 − e^(−kΛ)` på cellens bladviktade höjd (protokoll 23,
0356), och resten är mark på höjden noll. Lyftet är alltså höjden gånger
täckningen, med k = 0,5 som världens `light_extinction`. Det räknas per cell
i sidan, läggs i en egen textur och interpoleras bilinjärt mellan
cellcentrum i terrängens hörnskuggare. Normalen räknas på den lyfta ytan.

Nära kameran bär de ritade skotten det mesta av bladen (0353), så där ligger
marken kvar. I 0357 tonades lyftet in mellan 15 och 120 m (konvention).
Sedan 0359 räknas täckningen bara på den bladyta som inte ritas (9.16).
Övertoningen togs då bort, och plantornas och djurens nedre del doldes av
ytan även intill kameran. Sedan 0421 tonas lyftet in igen mellan 15 och
120 m (`LYFT_NARA_M`, konvention). Täckningens ton och ljus (9.16) gäller
som förut, så nära kameran bär kronskiktet den bladyta som inte ritas bara
i markens ton och ljus. Där står plantorna och djuren synliga på marken.
Ett djurs öga sitter centimeter över marken, så utan övertoningen hamnade
följekameran under ytan (0421).

**Mätt** i `oppen6`:
- lyftet är 0,27 m i medel och högst 0,82 m;
- skillnaden mot samma bild utan lyft är liten: 0,27 i medel per bildpunkt
  (av 255) i ögonhöjd, och 1,1 från 25 m höjd. Där ändras 1 respektive 4 %
  av bildpunkterna mer än 8. Världen är gles (Λ median 0,39), och kronskiktet
  ligger nära marken;
- bilden tar 4,15–4,35 ms på RTX 5060 Ti mot 3,95–4,3 ms utan, omväxlande
  körningar, alltså inom bruset;
- bilder: `runs/bild3d/c3-lag.png` och `c3-hog.png`, med lyft överst.

**Förbehåll:**
- djuren och vattnet står kvar på markens höjd, så bortom 15 m döljer ytan
  djurens nedre del där det växer tätt (fullt lyft först vid 120 m);
- terrängskuggan räknas på marken utan lyftet.

### 9.16 Kronskiktets ljus — *Byggt* (0359, C3)

**Kronskiktet bär den bladyta som inte ritas.** Klienten räknar per cell hur
stor del av bladytan som plantorna ritar (`flora.js`, `ritadAndel`), med
samma uttryck som hörnskuggaren:
- en planta med n skott ritas med mallens K skott, avtonade med avståndet,
  och bladen breddade högst `bredMax` gånger. Den ritade andelen är alltså
  `min(1, K · bredMax / n)`;
- andelen vägs med plantans bladyta `n · a · bladandel`;
- en cell inom närbandets mitt (270 m) får närbandets andel, annars
  mellanbandets (K = 4, bredMax 16), och noll där inget ritas.

Kronskiktets täthet är `kΛ · (1 − ritad andel)`. Den ersätter anspråkets
gröna ton (0352) och 0357:s övertoning mellan 15 och 120 m.

**Ljuset** är Li & Strahlers geometrisk-optiska modell (Li X, Strahler AH
(1992). Geometric-optical bidirectional reflectance modeling of the
discrete crown vegetation canopy: effect of crown shape and mutual
shadowing. *IEEE Trans. Geosci. Remote Sens.* 30: 276–292,
`refs/li-1992.pdf`). Pixeln delas i fyra andelar:

| andel | uttryck | källa |
|---|---|---|
| solbelyst mark Kg | `exp(−λπR² [sec θi' + sec θv' − O])` | ekv. 3 |
| solbelyst krona Kc | `F · (1 − Kg)`, `F = ½(1 + ⟨i',v'⟩) sec θv' / (sec θi' + sec θv' − O)` | ekv. 12–13, fallet med slumpvis höjd (f = F) |
| skuggad krona Kt | `(1 − exp(−λπR² sec θv')) − Kc` | |
| skuggad mark Kz | resten | |

- `θ' = atan(b/R · tan θ)`, med b/R ur cellen (0358);
- överlappet O följer ekv. 4 med h/b = 1, eftersom tuvan står på marken.
  Det interpoleras linjärt i azimuten upp till gränsen i ekv. 7;
- tätheten λπR² är kronskiktets täthet ovan. Rakt uppifrån syns marken då
  med `e^(−kΛ)`, som ljuspasset räknar;
- de solbelysta andelarna får solen och himlen, de skuggade bara himlen.
  Markens skuggor (0354–0355) dämpar solen i båda;
- markens albedo G är jorden utan grön ton. Kronans albedo C är plantornas
  bladfärg (`BLADFARG`, delad med `flora.js`) ur cellens struktur, med tonen
  i medel;
- sedan 0363 är kronskiktet det stående: tätheten räknas på levande och döda
  blad, `k(Λ + Λ_död)`, och färgen dras mot halmen efter de dödas andel.

Fallet med slumpvis höjd valdes eftersom kronornas höjder sprider sig mer
än kronorna är höga (ekv. 23 ger β nära 0). Därmed saknas skålformen, den
ömsesidiga skuggningen som ljusnar bilden mot horisonten.

**Mätt** (`runs/c1/li_prov.py`: samma formler som skuggaren, sol 30° från
zenit, rakt uppifrån, b/R 0,2, luminans):

| Λ | täckning | Kg | Kc | styv krona, fuktig jord | böjlig krona, torr jord |
|---|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 0,161 | 0,351 |
| 0,39 | 0,18 | 0,81 | 0,18 | 0,147 | 0,330 |
| 1,85 | 0,60 | 0,38 | 0,59 | 0,115 | 0,282 |
| 5,5 | 0,94 | 0,05 | 0,89 | 0,091 | 0,246 |

- **Hotspotten:** i huvudplanet med Λ 1,85 och b/R 1 stiger reflektansen
  från 0,044 vid 60° på skuggsidan till 0,116 där sikten sammanfaller med
  solen. Vid b/R 0,2 är kronorna så platta att toppen bara är 0,101–0,120.
- **Albedot:** provet "uppifrån ger bilden albedo inom litteraturens
  intervall" är inte avgjort. Oke (1987, `refs/oke-1987.pdf`, s. 131–132 och
  tabell 1.1) ger 0,18–0,25 för grön vegetation under 1 m med full
  täckning, men det är kortvågsalbedot med det nära infraröda. Bildens
  synliga reflektans för full täckning, 0,09 för styva och 0,25 för böjliga
  blad, går inte att jämföra med det. En källa för synligt albedo saknas i
  `refs/`. Reflektansen rakt uppifrån faller mot låg sol (0,117 vid 70° och
  0,032 vid 5°), medan Okes albedo stiger (fig. 4.14). Det ena är riktat och
  det andra halvsfäriskt, så inte heller det går att jämföra.
- **Kostnaden** mättes A/B i samma session, med ljuset utbytt mot bar mark i
  skuggaren: 4,45–4,6 mot 4,35–4,55 ms på RTX 5060 Ti, och 74,2–74,6 mot
  73,5–74,0 ms på AMD. Den ritade andelen per cell tar 0,1–0,15 ms för 5 329
  celler.
- **Bilder** (`oppen6`, sol 25° respektive 12°, kronskiktet överst och utan
  underst): `runs/bild3d/c3ljus-lag.png`, `c3ljus-hog.png`, `c3ljus-mot.png`.
  Landskapet är glesare än före 0359: marken mellan plantorna är bar nära
  kameran, och längre bort ger kronskiktet grönt efter bladens täckning.

**Förbehåll:**
- plantorna sprids 0,53 cellbredder från cellens centrum, och den ritade
  andelen förs till den cell där plantan står, inte den cell den hör till;
- kronans albedo är en färgkonvention (bladfärgen), inte en uppmätt
  reflektans;
- skålformen (Li & Strahlers fall med lika höjd) är inte byggd;
- övergångstestet (medelluminansen per cell lika i båda banden) är inte
  gjort.

## 10. Arkitekturen — *Beslutat* (2 december)

### 10.1 Rollerna

- **Simuleringens tråd** kopierar en gång per tick de fält som visas, efter
  att passen skrivit klart. Inget annat. Kopian är några tiotal MB vid 2048²
  och tar millisekunder (ska mätas).
- **Serverns tråd** bygger rutor och nivåer, kvantiserar och komprimerar.
  numpy och zlib släpper GIL:en för stora buffertar, men hur väl det håller
  ska mätas innan något byggs.
- **Klienten** bestämmer allt som rör bilden: kamera, band, lägen, färger.
  Kameran rör sig utan rundtur.

Principen från dagens server står kvar: en tittare bromsar aldrig
simuleringen, och en långsam klient hoppar över i stället för att köa.

### 10.2 Rutorna

Världen delas i rutor om 64×64 celler, 1 024 stycken vid 2048². Varje ruta
finns i nivåer (full, halv, fjärdedel …), nedskalade med medel för
kontinuerliga fält och med den vanligaste klassen för `wet_kind`. Varje ruta
och fält har ett versionsnummer. Klienten ber om rutor och nivåer efter
avståndet, och servern skickar bara det som ändrats sedan klienten fick det.
Fälten har olika takt: höjden aldrig, vattnet och markfukten per tick,
floran i sin egen takt.

Viewern ovanifrån flyttas till samma rutor; utzoomad hämtar den en grov nivå.
(Den flyttades i 0303 och är utfasad sedan 4 december, se 16.)

*Byggt i 0303 (protokoll 11).* Tre grupper efter takt: `hojd` (16 bitar,
versionen står still), `mark` (`wet_kind`, markfukt, temperatur, förna) och
`flora` (skottmassa, anspråk); en version per grupp och ruta. Nivåerna 0–6
(64 till 1 cell per sida) räknas ur nivå 0:s kvantiserade byte; lika många
klasser ger den lägsta, land före vatten. Förfrågan är halvöppna rektanglar
i rutor med nivå, `{"cmd": "tiles", "rects": [[tx0, ty0, tx1, ty1, L], …]}`,
som får gå över randen; den finaste nivån vinner. Bildrutan bär inga
cellfält, och anspråksraderna går som celler med rader och deras antal.
**Mätt vid 1024²:** bildrutan 0,8 ms mot 58; rutornas generation 20 ms per
bildruta i packartråden; hela världen på nivå 0 2,47 MB per vecka, 19 % mer
än den gamla bildrutan, eftersom zlib över 16 kB komprimerar sämre än över
hela fältet; en kamera i mitten (nivå 0 nära, 2 och 4 längre bort) 0,20 MB.

### 10.3 Vad som skickas

| data | form | takt |
|---|---|---|
| höjd | 16 bitar över världens spann, rutor och nivåer; klienten sparar den mellan anslutningar med scenario och frö som nyckel | en gång |
| vattenytans höjd, markfukt, förna, temperatur | 8–16 bitar per cell, rutor; vattenytan i 16 bitar i höjdens skala, noll där inget vatten står (*byggt i 0308*) | per tick, eller glesare långt bort |
| cellens vegetation: λ, höjd (medel, högsta), kronradie, Λ, bladandel, struktur | ~8 byte per cell, rutor | florans takt |
| plantor i mellanbandet: id, plats i cellen, höjd, krona, bladandel, struktur | ~8 byte per planta, rutor | florans takt |
| plantor i närbandet: som ovan med full precision plus rot och underskott för klickningen | ~20 byte per planta, cirkel kring kameran | florans takt |
| *byggt i 0422 (protokoll 27):* flödena över regionens rand: invandrade och utvandrade djur sedan start (`invandrade_total`, `utvandrade_total`), bredvid `births_total` och `deaths_total`, som bara räknar födslar och dödsfall i regionen. Räknarraden visar `djur`, `födda`, `döda`, `invandrade` och `utvandrade` | 2 skalärer | i bildrutan |
| *byggt i 0364 (protokoll 26):* kroppens delar per djur (`docs/djurens-anatomi.md` 4): mager massa, reserv, ram (den magra massan vid kroppens topp) och foster som våt massa i kg, askandelen och moderns id för en unge som diar (`fauna_mager_kg`, `fauna_reserv_kg`, `fauna_ram_kg`, `fauna_foster_kg`, `fauna_askandel`, `fauna_mor`) | 28 byte per djur | i bildrutan |
| *byggt i 0362 (protokoll 25):* de stående döda (0361). Plantan räknas som sitt stående skott, levande plus döda (höjd, skott, krona), och bär de dödas andel av bladytan (`flora_nara_dod`, `dod` i plantraderna). Cellen bär de dödas bladarealindex (`kron_dod`, 0–16), och kronskiktets höjd, radie, struktur och bladandel vägs med den stående bladytan | 1 byte per planta, 1 per cell | i bildrutan respektive florans takt |
| *byggt i 0358 (protokoll 24, C3):* kronornas form och färg per cell i rutgruppen `flora`: den ytviktade kronradien som log2 (`kron_radie`, 1 mm–16 m i steg om 4 %), strukturen och bladandelen (`kron_struktur`, `kron_bladandel`), vägda med kronornas yta | 3 byte per cell | i florans takt |
| *byggt i 0356 (protokoll 23, C2):* kronskiktet per cell i rutgruppen `flora`: bladarealindex Λ (`kron_lai`, 0–16 i steg om 1/16) och den bladviktade medelhöjden som log2 (`kron_hojd`, 4 mm–64 m i steg om 4 %), `viewframe.kronskikt` | 2 byte per cell | i florans takt |
| *byggt i 0350 (protokoll 22):* skottets form ur mekaniken, i båda banden (`flora_nara_skott_yta`, `flora_nara_skott_d`; `skott_yta`, `skott_d` i plantblocket): bladytan per skott med alla blad kvar, 20 m²/kg · M(h) · (1 − s(h)), och stjälkens diameter ur stödmassan utan nerverna, `viewframe.skott_form`; båda som log2 i 8 bitar (steg 8 % respektive 4 %) | 2 byte per planta | som raderna |
| *byggt i 0345 (protokoll 21):* plantans antal skott som log2 i 8 bitar (0–16, steg 4 % i antalet), i båda banden (`flora_nara_skott`, `skott` i plantblocket): skottmassan delad med massan hos ett skott av plantans höjd (`viewframe.skott_antal`, ur `phenotype.skott_tabell`, 0344), minst 1 | 1 byte per planta | som raderna |
| *byggt i 0319 (protokoll 18):* plantans ton, ett tal ur id i 8 bitar (`hash01`, salt 3), i båda banden (`flora_nara_ton`, `ton` i plantblocket), så att färg och form blir desamma för samma planta i när- och mellanbandet | 1 byte per planta | som raderna |
| *byggt i 0315 (protokoll 16):* `flora_nara_*` — id, plats i längdenheter (`viewframe.plats_i_cellen`), höjd och kronradie i m, bladandel och struktur i 8 bitar; rot och underskott följer med klickningen (D1) | 16 byte per planta komprimerat; cirkeln sätts med `{"cmd": "nara", "x", "y", "r"}` i längdenheter, högst 1 km | varje bildruta |
| *byggt i 0318 (protokoll 17):* mellanbandets plantor i rutgruppen `plantor`: per planta plats i rutan, höjd och kronradie i 16 bitar, bladandel och struktur i 8 (`PLANT_SPEC`); rutorna begärs med `{"cmd": "plantrutor", "rects": [[tx0, ty0, tx1, ty1], …]}` | 8,4 byte per planta komprimerat; hela 256²-världen 2,0 MB (9,4 och 2,2 MB med tonen, 0319) | ny ögonblicksbild högst var 4:e sekund (`PLANTOR_VAR_S`), genast för en nybegärd ruta |
| djur: **id**, position, riktning, massa, anspråk, kanaler | som i dag plus id; våt massa i kg (`fauna_massa_kg`, *byggt i 0311*) | per tick |

**Plantans geometri flyttas till `viewframe.py`** och får en ägare.
`platsbild.vaxtgeometri` anropar den. Höjden är Niklas & Enquist tills steg
4 ger en höjd i `phenotype.py`, och då byts källan utan protokollbyte.
**Formen skickas som tal, inte som klass**: höjd, krona, struktur och
bladandel, så att klienten väljer form steglöst ur formbiblioteket (en tuva
vid låg struktur, en buske i mitten, en krona på stam vid hög struktur och
höjd). Den gamla klassningen `s ≥ 0,5` försvinner.

**Djuren får id i bildrutan**, eftersom de ska interpoleras mellan rutor och
slotindex återanvänds (CLAUDE.md, princip 5).

### 10.4 Transporten

Servern får en WebSocket- och HTTP-del i standardbiblioteket: handskakningen
är en SHA-1 och några rader, och de statiska filerna serveras från repot.
SSH-tunneln står kvar som säkerhetsposition. Formatet är dagens, med
buffertarna på jämna 4-byte-gränser så att JavaScript kan läsa dem som
`Float32Array`, och zlib packas upp med `DecompressionStream("deflate")`.

*Byggt i 0304 (protokoll 12).* WebSocket och filerna i `web/` delar port
med pygame-klientens TCP: servern läser första raden och känner igen
`GET`. Buffertarna ligger på 8-byte-gränser. `webbprov.py` styr Firefox utan
fönster över WebDriver BiDi, så att sidan kan prövas på maskinen.

### 10.5 Klienten

En webbsida med WebGL2. Webbläsaren ger muslåsning för förstapersonsvy,
fungerar på vilken dator som helst och kräver ingen installation.
Alternativet, pygame med moderngl, behåller Python men lägger ett beroende
och OpenGL 3.3 på varje klient. Valet mellan three.js (sparad i repot) och
rå WebGL2 är avgjort: three.js, sparad i repot (avsnitt 16).

## 11. Terrängen och vattnet — *Beslutat* (2 december)

- **Höjdkarta som textur**, 2048² × 16 bitar = 8 MB på grafikkortet.
  Terrängen ritas som ett fast nät kring kameran (clipmap), tätt nära och
  glest långt bort, och nätets hörn hämtar höjden ur texturen. Antalet
  trianglar är omkring en halv miljon oavsett världens storlek.
- **Torusen** fås gratis med en textur som upprepas.
- **Hexförskjutningen** räknas i hörnskuggaren ur rad och kolumn; ingen
  triangulering.
- **Mjuka normaler** ur grannarnas höjd. Hexfacetterna försvinner.
- **Vattnet** är en egen yta på vattenytans höjd, klippt där det
  interpolerade djupet blir noll. Det ger mjuka stränder. Tonen tas ur
  djupet, och himlen speglas med Fresnel. Var stranden går mellan två
  cellcentrum är konvention.
- **Terrängens egen skugga** räknas ur höjdkartan på grafikkortet och räknas
  om när solhöjden ändras med årstiden. Nära kameran används skuggkartor i
  flera nivåer för plantor och djur.

### 11.1 Terrängen som den byggdes — *Byggt* (0307)

`web/js/terrang.js`. Avvikelserna från planen ovan och skälen till dem:

- **Höjden som flyttal i meter**, inte 16 bitar: en texel per cell, 16 MB vid
  2048². Den räknas en gång ur `elevation01` och världens höjdintervall.
- **Ytan mellan cellcentrum** är Catmull-Rom längs varje rad, i radens egen
  kolumnkoordinat (udda rader en halv kolumn förskjutna), och sedan mellan
  fyra rader. Den går genom varje cells höjd och har kontinuerlig lutning.
  Det är en konvention, och den står i HUD:en. Samma funktion finns i
  JavaScript, så att kameran går på samma yta som ritas.
- **Torusen** kommer av modulo i texturuppslaget (`texelFetch`), inte av en
  upprepad textur, eftersom höjden hämtas cell för cell. Bortom halva
  världen ersätts ytan av himlen vid horisonten (11.3, 0322).
- **Nätet** är nio nivåer om 128 × 128 rutor, steget 2 m · 2^L (2 m till
  512 m), var och en fäst vid sitt dubbla steg kring kameran. Det blir
  295 000 trianglar oavsett världens storlek, och ytterkanten ligger 65 km
  bort. Nära nivåns yttre kant morfas varannan hörnpunkt in på nästa nivås
  gitter. Det är indexet som morfas, inte positionen, så att hörnen får
  exakt samma bitar som grannnivåns.
- **Överlappet:** den grövre nivåns hörn inom den finares område, utom ett
  steg vid kanten, trycks ned under ytan, och den grövre ligger en aning
  bakom i djupled. Att i stället kasta den grövre nivåns pixlar gav hål vid
  horisonten (*Falsifierat* i 0307).
- **Markens färg** är en konvention: bar jord mörknar med markfukten,
  förnan drar mot brunt, och botten under sjö och hav är ljus sand. Det
  gröna på land är kronskiktet (9.16, 0359); anspråkets gröna ton finns kvar
  bara under vatten.
- **Ljuset** är solen ur bildrutan (12, A7) vid en klocka som är konvention
  (`[` och `]` ändrar den), med direkt ljus i proportion till solskenskvoten
  och diffust efter himlens ljushet. Luften är Koschmieders utsläckning vid
  30 km sikt mot en fast färg. Himlen och ljusets färg kommer i B4.
- **Rutorna** begärs efter avståndet från kameran: nivå 0 inom 1,5 km, sedan
  en nivå grövre för varje fördubbling av avståndet.
- **Ej byggt:** terrängens egen skugga (C5).

### 11.2 Vattnet som det byggdes — *Byggt* (0308, 0309)

`web/js/vatten.js`, med vattenytans höjd per cell ur protokoll 14 (0308).

- **Ytan** mellan cellcentrum är medlet av de våta grannarnas yta, viktat som
  markens färg. Torra celler räknas inte, så en sjö är plan ända ut till
  stranden. Vattnet ritas där ytan ligger över terrängens yta, och stranden
  går där terrängen möter vattnets nivå. Det är en konvention, eftersom
  terrängens yta också är det.
- **Nätet** är terrängens nio nivåer med delade uniformer. Ett hörn utan
  vatten läggs under marken, och per pixel räknas ytan och marken om. Pixeln
  kastas där djupet inte är positivt.
- **Färgen.** Vattnet ritas ogenomskinligt, och botten räknas i samma
  skuggare ur markens färg. Ljuset dämpas som T = exp(−κ · d · (1 + 1/cos θt)),
  där θt är brytningsvinkeln. κ = (0,45; 0,12; 0,08) per m är en konvention i
  rent vattens ordning, och grumlighet modelleras inte. Spridningen i
  vattenkroppen ger en volymfärg, också den en konvention. Reflexen är
  Fresnel (Schlick, F0 ≈ 0,020 ur n = 1,33) mot luftens färg tills himlen
  finns (B4), och solens glitter är en smal topp, eftersom ytans råhet inte
  modelleras.
- **Vad bilden visade om modellen** (öppna punkter i krönikan):
  sjönivåerna stod över sina bräddpunkter, i 428 av 435 sjöar i demovärlden.
  Restvolymen räknades i mm men lades till en höjd i längdenheter, sedan 0275.
  Sjöarna ritades därför som platåer. Rättat i 0313. Fåratröskeln följde dagens regn, så en
  torr dag efter regn kunde göra hela landet till fåra med några cm djup.
  Det syntes som en översvämning som kom och gick. Rättat i 0314.

### 11.3 Världen ritas en gång — *Byggt* (0322)

Terrängens nät når 65 km, och sikten är 30 km, men demovärlden är bara
2,75 × 2,4 km. Från höjden syntes därför samma sjöar och kullar om och om
igen i ett regelbundet mönster (användarens observation 3 december).

**Att lägga världen på ett klot övervägdes och valdes bort.** Ett klot med
samma yta som 256²-världen har radien 720 m. Horisonten låg då 50 m bort
från ögonhöjd, och marken sjönk 62 m på 300 m. Vid 1024² vore radien 2,9 km
och horisonten 100 m bort; jordens horisont ligger 4,7 km bort. Ett klot kan
dessutom inte täckas med bara sexhörningar. Världen är ett utsnitt av ett
landskap, och torusen ersätts av en öppen region med terrängen som ett fält
över planet (`docs/varldens-skala.md` 5.3, beslutat 3 december). Då finns
terrängen också bortom randen. **Beslutat 3 december:** bilden ritar
terrängen bortom randen, med havet och sjöarna ur omlandet men utan plantor
och djur. Luftperspektivet sätter gränsen för sikten som i dag, och randen
markeras svagt (P10 steg 7).

**Byggt:** torusen har ingen ny plats längre bort än halva världens minsta
utsträckning (`R`, 1,19 km vid 256²) från kameran, bara samma platser igen.
Luftperspektivet, som mark, vatten, plantor och djur delar (`iLuft` i
`terrang.js`), ersätter därför ytan bortom `R` med himlens ljus vid
horisonten i samma riktning, tonat över 0,7 `R`–`R`. Det är en konvention
och står i HUD:en: som om sikten tog slut där. Stillbilden (4) ritar på
samma sätt bara inom 48 %. Plantorna och djuren står redan i den kopia som
ligger närmast kameran, så varje planta ritas en gång.

**Mätt:** bilderna `runs/bild3d/fore-hogt.png` (före) och `en-hogt.png`,
`en-ovanfran.png`, `en-kulle.png` och `en-ogonhojd.png` (efter). Från 800 m
syns samma sjö upprepad före, och världen en gång efter. Koschmieder-provet,
som stänger av gränsen, ger fortfarande 0,8776 på 1 km och 0,7755 på 2 km
(högst 0,7 % avvikelse). Självtestet OK.

**Byggt på den öppna regionen (0337, P10 steg 7):**
- **Omlandet** följer med i den statiska posten (protokoll 19): höjden, den
  fyllda ytan och havet ur `drainage.omland`, ett fönster om
  (W + 2m) × (H + 2m) celler med m = `omland`. Höjdspannet täcker hela
  fönstret.
- **Texturerna** i webbklienten täcker fönstret, och regionens cell (r, c) är
  texeln (c + m, r + m). Uppslaget klampas där torusens viktes.
- **Bortom randen** ritas omlandets höjd, sjöar och hav men inga plantor,
  ingen förna och ingen täckning. Marken där får regionens medelfukt på land
  (konvention), eftersom modellen inte har någon markfukt utanför och en
  torr rand annars skulle synas som en fuktgräns.
- **Sjöarna i omlandet** står vid bräddnivån, den fyllda ytan, eftersom
  omlandet inte har någon vattenbalans. Regionens sjöar fylls och töms med
  året, så omlandet ser blötare ut än regionen under torrtiden (konvention).
- **Omlandets kant** tonas till himlen vid horisonten över den sista
  fjärdedelen av omlandets bredd (`uKant`, `uKantTon`), på samma sätt som
  torusens gräns.
- **Randen** är en svag ljus linje i marken, ungefär en pixel bred på alla
  avstånd. Sedan 0339 följer den sexhörningen, mellan randraden och ringen
  (inradien R + ½ radavstånd).
- **Den sexhörniga regionen** (0339, protokoll 20) fyller inte sin
  omslutande ruta. Bildrutans cellfält sprids därför ut i rutan, och
  anspråkens tabell och plantornas celler räknas om till rutans platser
  (`frame_from_pop`). Den statiska posten bär `radie` och `region_mask`.
  Klienten skriver bara regionens platser över omlandet, och HUD:ens andelar
  räknas över regionens celler.

**Mätt:** bilderna i `runs/bild-oppen/`, med `oppen6` (64², omland 128). Från
1,8 km rakt ovanför (`b-ovanfran.png`) syns regionen som en skogsruta i ett
3,4 km brett omland med sjöar, randen som en tunn linje och kanten tonad
till himlen. `d-randen-inifran.png` är tagen över kronorna vid randen.
Självtestet är OK på den öppna regionen (965 arrayer och block) och på
torusen `liten6` (1 027). Torusens bild rakt nedifrån är oförändrad.

**Kvar till steg 8:** `viewer_pygame` och `platsbild` viker fortfarande som
på torusen, och `band_lat`/`cell_lat` finns kvar. De går när torusen tas
bort. `viewer_pygame` byggs inte om, eftersom den är utfasad (16, beslut 2).

### 11.4 Cellnätet — *Byggt* (0360)

Användaren ville kunna se cellindelningen. Tangenten N slår på och av ett
svagt nät på terrängen:
- linjen går längs mittnormalen mellan de två närmaste cellcentrumen
  (Voronoi), så att den följer sexhörningarna i både regionen och omlandet;
- den är omkring en bildpunkt bred på alla avstånd, ljust grå, belyst som
  marken och lagd med 35 % över ytans färg;
- den tonas bort där cellerna blir mindre än omkring åtta bildpunkter, så
  att den inte blir ett brus mot horisonten;
- vatten och plantor täcker den, som de täcker marken.

Bilder: `runs/bild3d/nat-hog.png` (60 m) och `nat-lag.png` (ögonhöjd), med
nätet överst och utan underst.

## 12. Ljus, luft och färg — *Beslutat* (2 december)

- **Solen** ur modellens latitud, deklination och årstid. Ljusstyrkan ur
  instrålningen modellen redan räknar.
- **Atmosfären** fysiskt, med förberäknade tabeller för ljusspridning
  (Bruneton & Neyret 2008, Hillaire 2020). Rayleighdelen är fast; aerosolen
  och därmed sikten är konvention, förval 30 km.
- **Reflektansen** för blad, vissnade blad, jord (torr och fuktig), förna och
  vatten ur en liten tabell med källa (avsnitt 17).
- **Tonmappning** av ACES-typ och korrekt sRGB-hantering.
- **Molnskuggor** valfritt: andelen ur CRU-månaden, formen konvention.

### 12.1 Himlen och luften som de byggdes — *Byggt* (0310)

`web/js/atmosfar.js`. Avvikelserna från planen ovan och skälen till dem:

- **Tabellerna.** Hillaires transmission (256 × 64) och flerspridning
  Ψ_ms = L₂/(1 − f_ms) (32 × 32, 64 riktningar) räknas en gång. Himlens
  tabell (192 × 108, tät vid horisonten och mot solen) och markens
  instrålning från himlen räknas varje bild för kamerans höjd. Luftperspektivet
  räknas per pixel längs siktlinjen i 8 steg som tätnar mot kameran, i
  stället för Hillaires volym i skikt. Skälet är att avstånden i en värld på
  högst 22 km är korta, och att integralen då blir exakt i en homogen luft,
  vilket provet nedan kräver.
- **Talen** för luft och ozon är Hillaires referensatmosfär, skrivna ur minnet
  av hans och Brunetons kod. De är inte kontrollerade mot artikeln, som
  saknas i `refs/`. Aerosolens täthet vid marken är konvention, satt så att
  σ(550 nm) = 3,912/30 km. Skalhöjden (1,2 km), albedot (0,91) och
  asymmetrin (0,8) är Hillaires.
- **Ljusstyrkan tas inte ur modellens instrålning.** Modellens Rs är en
  dygnssumma med moln, men himlen här är klar, eftersom molnen inte
  modelleras. Exponeringen är automatisk: markens instrålning från sol och
  himmel ger den, ned till en gräns i mörker. Solskenskvoten står i HUD:en,
  märkt som oanvänd. Molnskuggor är inte byggda.
- **Världen på sfären.** Den plana världen läggs på planetens sfär kring
  kameran när luften räknas, så att avlägsen mark ligger lika lågt mot
  horisonten som i himlens tabell.
- **Mark och vatten** får solens ljus dämpat genom luften och himlens
  instrålning som en jämn kupol, (1 + n_y)/2. Vattnet speglar himlens tabell
  i den speglade riktningen, och glittret är en normerad topp.
- **Tonmappningen** är three.js ACES Filmic med sRGB-utdata.
- **Mätt:** kontrasten hos svarta tavlor mot himlen vid horisonten bakom
  dem, i grön kanal och linjärt (`prov.koschmieder`). Vid solhöjd 21,5°:
  0,881 på 1 km, 0,771 på 2 km och 0,524 på 5 km. Vid 5,8°: 0,876, 0,772 och
  0,525. Koschmieder ger 0,878, 0,770 och 0,521. Avvikelsen är högst 0,7 %,
  mot kravet 5 %. Provet döljer allt utom himlen (0321): efter mellanbandet
  (0320) stod plantorna mellan kameran och tavlorna, och kontrasten blev 0.

## 13. Djuren — *Beslutat* (2 december)

Ellipsoider med dagens storlekskonvention (`0,33 · M^(1/3)` m), riktning ur
bildrutan, rörelse interpolerad över en ticks längd. Vid 2048² kan en tick
ta sekunder (P8 räknar med 4–8 s utan åtgärder), så interpolationen bär
nästan all rörelse i bilden. Paus och en ny takt-kontroll (tick per sekund,
bara väggklocka) låter tittaren hinna med.

### 13.1 Djuren som de byggdes — *Byggt* (0311, 0312)

`web/js/djur.js`. Kroppen är en ellipsoid med längden `0,33 · M^(1/3)` m,
där M är den våta massan i kg ur bildrutan (protokoll 15, 0311). Bredden är
0,45 och höjden 0,55 av längden, och färgen är stillbildens brunt. Allt det
är konvention. Kropparna ritas i ett instansat nät med samma ljus och luft
som marken.

**Rörelsen** spelas upp på en egen klocka i modellens tick. Klockan går med
den uppskattade tickfarten, mätt över de åtta senaste rutorna, och styrs
mjukt mot den senaste ticken minus en och en halv ruta. Ett djur ritas linjärt
mellan de två rutor som omger klockans tick, per organism-id och längs
torusens kortaste väg. När servern är pausad går klockan fram till den
pausade ticken. Att spela upp efter rutornas ankomsttid är *Falsifierat*
(0312): rutorna kommer i skurar, och ett djur tog då 112 m på en enda bild.

**Mätt** (krav i 18): ett djur följdes över 183 tick i `f6-256`, i 1 870
bilder. Största steget per bild var 19 m, 99:e percentilen 9,2 m och medianen
1,0 m, medan rutornas steg var upp till 229 m (median 58 m). Den ritade banan
är rutornas räta linjer: i en kortare inspelning skiljer den sig från
interpolationen med 0,0 m, och klockan gick aldrig bakåt. En tick är ett
dygn, så djuren glider fort. Takten i bilden är serverns takt, och takt-
kontrollen kommer i D4.

### 13.2 Djuret som sina delar — *Förslag* (4 december)

Djuren är inte ritade med samma omsorg som plantorna. En planta ritas ur
modellens mått: höjd, skott, bladyta, stjälk, bladandel och de dödas andel
(9.12). Detaljnivån följer avståndet, och tonen ur id gör plantan lika i alla
band. Ett djur är en brun ellipsoid med en form på alla avstånd, och bara
storleken kommer ur modellen. Förslaget ger djuret samma uppbyggnad som
plantan: kroppen ritas ur de delar modellen bokför, och formen är en
konvention med förlaga.

**Ellipsoidens volym är för stor** (*räknat*). Volymen är
`π/6 · 0,45 · 0,55 · L³ = 0,13 L³`. Med `L = 0,33 · M^(1/3)` blir det
`0,0047 · M` m³, alltså 4,7 kg vatten per kg djur. Längden stämmer för ett
verkligt djur, men det beror på att ett verkligt djur har bål, huvud och ben
och inte är en fylld ellipsoid. Ritas kroppen ur sina delars volym, massan
delad med vävnadens densitet, följer längden av formen. Den behöver då ingen
egen konvention.

**Kroppen ur modellens delar:**

| del | modellens storhet | konvention |
|---|---|---|
| bålens volym | mager vävnad plus reserv, våt massa (`M_wet`) delad med vävnadens densitet | bålens längd mot tjocklek |
| hull och avmagring | fettet (`M_slow`) och massan mot kroppens topp (`M/M_peak`, metabolismen 8) | att fettet ger ett rundare tvärsnitt |
| buken | fostret, `gest_M / 0,20` som våt massa (metabolismen 2) | var buken sväller |
| huvud och käke | vapenvävnaden, `0,03 · predation · M_mager_våt` (metabolismen 11) | skallens form |
| benen | travfarten `1,09 · M^0,222` m/s (Heglund & Taylor 1988, `phenotype.py`) | benlängden ur steget (`docs/djurens-anatomi.md` 4.2) |
| skelettets grovlek | askandelen `s` (metabolismen 2) | att den syns som grövre ben |
| tonen | id, ±20 % som plantans | en grundfärg, eftersom modellen saknar pigment |

**Det som inte syns i kroppen**, eftersom modellen inte ger det någon:
- **Könet** (`_bearare`, regleringen 3): modellen har ingen könsskillnad i
  kroppen. Könet syns bara genom dräktigheten och den diande ungen, och i
  klickningen (D1).
- **Kosten** (`diet`): tarmens storlek `G = 0,028 · M^0,91` beror inte på
  kosten. Ska kosten synas måste biologin först ge den en kropp. Den byggs
  inte för bildens skull (CLAUDE.md, princip 1).
- **Sinnesnivån**: nervvävnaden på nivå 3 är omkring 0,25 % av massan och
  syns inte.

**Den diande ungen** står i modellen på moderns position (`mother_id`,
`dias`, regleringen 3). I dag ritas den i samma punkt och syns därför i
stort sett inte. Den ritas tätt intill modern, och det är konvention.

**Kadavren** (`world.carcass`, kg per cell) är en pool per cell. Ett dött
djur försvinner i dag ur bilden. Kadavret ritas som de stående döda: som en
liggande kropp per cell, med platsen ur cellens hash och storleken ur
poolen.

**Rörelsen inom dygnet.** I dag ritas djuret längs en rät linje mellan två
tick. Modellen räknar ut mer än så:
- delstegen: upp till åtta per tick, och djuret stannar där vattnet blir
  djupare än kroppen (synens-axlar 10);
- tidsbudgeten i skugga (0252): sömn, betestid, strövfart och travfart per
  djur.

Bilden spelar upp dygnet först när modellen tillämpar tidsbudgeten
(synens-axlar 10b). Att visa skuggbudgeten vore att visa ett beteende som
modellen inte har. Fram till dess:
- banan ritas genom delstegen;
- hållningen följer det vinnande anspråket, som konvention: födosök med
  huvudet nere, flykt i trav, termoreglering hopkrupen;
- gångcykeln drivs av den tillryggalagda sträckan och inte av tiden, så att
  benen följer marken vid varje uppspelningstakt.

**Detaljnivåerna.** Ett djur på 0,3–0,5 m är en bildpunkt vid 300–500 m.

| avstånd | ritas |
|---|---|
| under ~30 m | bål, huvud, fyra ben, gångcykel |
| ~30–200 m | bål och huvud |
| ~200–800 m | ellipsoid, utdithrad mot slutet |

Gallring i bitar som florans (9.13) behövs först vid tusentals djur.

**Vad som behövs:**

| | slag | innehåll |
|---|---|---|
| modell | instrument, bitprov, protokollbyte | kroppens delar per djur (mager, reserv, foster, vapen, `s`, `M/M_peak`), bärarflaggan, moderns id för diande ungar, delstegens bana |
| modell | instrument, bitprov, protokollbyte | kadavret per cell i en rutgrupp; händelserna per tick (anfall, parning, död) |
| modell | dynamik, egen körning | tidsbudgeten tillämpad (synens-axlar 10b), i faunans paket och inte för bildens skull |
| klient | | kroppen ur delarna efter förlagan, de tre nivåerna, tonen ur id, ungen vid modern, gångcykeln efter sträckan, hållningen efter anspråket, kadavren |
| klient | instrument | D1 och D3 (14) |

Ordningen: förlagan, instrumentpatchen med kroppens delar och delstegen,
kroppen i klienten, kadavren, D1, och dygnet när tidsbudgeten är byggd.

**Byggt i 0365** (4 december): kroppen ur delarna efter förlagan, tonen ur
id, ungen vid modern, gångcykeln efter sträckan och hållningen vid födosök.
Detaljnivåerna är två: inom 30 m tre benled med tassar, nos och svans, och
längre bort ett segment per ben. Djuren kastar skugga i plantornas
skuggkarta (9.14, 0355) inom 50 m. Kartans texel är 2,4 cm, så skuggan
blir kantig och benen syns knappt i den. Kvar av förslaget:
- delstegen;
- flyktens och termoregleringens hållning;
- den utdithrade nivån långt bort;
- kadavren.

**Förlagan och kroppens mått** står sedan 4 december i
`docs/djurens-anatomi.md`: hur förlagan ritats, steget, halsen, varianterna
och källorna om varför däggdjur skiljer sig. Bilden läser kroppen därifrån.
Tabellen ovan säger vilka av modellens storheter som syns. Anatomin säger
hur de blir mått.

## 14. Instrumentet — *Beslutat* (2 december)

Bilden är ett mätinstrument, och vyn i realtid ska vara ett bättre sådant:

- **Klicka** på en planta eller ett djur och se dess tal (id, massa, rot,
  struktur, bladunderskott; för djur energi, skada, anspråk).
- **Draperade fält**: markfukt, temperatur, förna, täckning, kväve, lagda
  över terrängen. Höjdkurvor ritas av fragmentskuggaren.
- **Perceptionen på marken**: djurets sektorkanaler och
  uppehållsfördelningen (protokoll 9) ritas som dekaler i landskapet.
- **Bildtexten** räknar upp de konventioner som gäller, som i stillbilden.
- **Markörerna över djuren** (D5, *Byggt* i 0366): ett djur är en
  bildpunkt på några hundra meters håll och skyms nära av plantorna. Med M
  får varje djur en tunn lodrät linje från ryggen och uppåt, 36 bildpunkter
  lång, med id och våt massa överst. Linjen sitter på den ritade kroppens
  plats och följer djuret. Markörerna syns genom plantorna. Terrängen
  skymmer dem sedan 0414 (användaren 5 december): bakom en höjd syns bara
  den del av linjen som når över krönet, räknad längs siktlinjen över
  markens höjd. Ligger hela linjen bakom krönet ritas ingenting. En
  etikett som skulle täcka en närmare utelämnas, men linjen ritas ändå.

- **Djurets ögon** (*Byggt* i 0415, användaren 5 december): ett klick på ett
  djur eller dess markör, vid siktet när musen är låst och annars under
  pekaren, sätter kameran i djurets öga. Blicken går längs djurets kurs
  strax under horisonten, och musen vrider den inom ±150° och ±60°.
  Bildvinkeln är 90°. Djurets hals och huvud ritas inte. Ögats plats i
  huvudet och synfältets gränser är konvention. Kameran ställs i samma
  bilds öga, efter att djuren ställts (0420).
- **Tillbaka till huvudkameran** (0419, användaren 5 december): V lämnar
  huvudkameran i ögats plats och blickriktning i ögonblicket för bytet, i
  flygläget, och djuret går vidare utan den. Bildvinkeln blir 70° igen.
  Ögat sitter centimeter över marken. Flygningens golv sänks därför till
  ögats höjd och det närmaste planet till 5 cm, och båda står kvar tills
  kameran flugits upp över ögonhöjden 1,7 m eller G trycks. Före 0419 gick
  huvudkameran tillbaka dit den var före valet.

- **Ljudet** (*Beslutat* 4 december, användaren, preciserat samma dag;
  *Förslag* form): det modellen låter, först kontaktropen
  (`docs/synens-axlar.md` 4), spelas i klienten, och det som hörs beror på
  kamerans avstånd till det som låter: bara det som är nära hörs. En tick
  är ett dygn, och ett rop i modellen betyder att djuret ropade någon gång
  under dygnet; tidpunkten inom dygnet finns inte. Ropen spelas därför inte
  som enstaka rop utan som ett **högfrekvent klickande eller surrande**,
  vars styrka följer ropen inom hörhåll från kameran. Varje rops bidrag
  räknas med modellens akustik (sfärisk spridning och markens
  överdämpning, under hörseltröskeln inget), riktningen med Web Audio.
  Klangen och tidpunkterna inom dygnet är **konvention**, nivån,
  riktningen och mängden modellens. Ropen skickas på tråden med tick,
  plats och id.

## 15. Konventioner — *Beslutat* (2 december)

Tillägg till tabellen i avsnitt 2:

| det som ritas | källa | status |
|---|---|---|
| plantans form ur höjd, krona och struktur | formbiblioteket | **konvention** |
| impostorns bild | förberäknad ur närbandets modell | **konvention** |
| kronskiktets ljus | Li & Strahler 1992, ur cellens λ, höjd, krona, Λ | modellens statistik, ritad med en optisk modell |
| solens läge | modellens latitud och årstid | modellens |
| sikten | 30 km | **konvention** |
| stranden mellan cellcentrum | interpolerat djup | **konvention** |
| molnens form | — | **konvention**, andelen modellens |
| skott i en klon eller kohort | utströdda ur slotens id | **konvention** |
| vind i gräset | — | **ritas inte** (avsnitt 16) |

## 16. Risker, öppna frågor och beslut

**Beslutat 2 december** (användaren antog förslagen):

1. **Realtid nu**, inte efter stillbilden (avsnitt 1).
2. **Webbläsaren med WebGL2** som klient. pygame-viewern ovanifrån står
   kvar och flyttas till rutorna. *Ändrat 4 december:* pygame-viewern är
   utfasad och ersatt av webbklienten. Den underhålls inte längre och tas
   bort (TODO P9).
3. **three.js sparad i repot**, med fast version och licensfilen bredvid,
   som ES-moduler utan byggsteg. Terrängen, vattnet och kronskiktet skrivs
   som egna skuggare.
4. **Ingen vind i gräset.** Förslaget var tyst på den punkten, och regeln mot
   försköning (avsnitt 6) avgör då: modellen har ingen vind. Den omprövas om
   modellen får ett vindfält, eller om användaren vill ha den som uttalad
   konvention.

**Risker som mäts före respektive steg (avsnitt 18):**

- Kopian i simuleringens tråd och packningen i serverns tråd vid 2048²:
  tid, och hur mycket GIL:en låter dem gå parallellt.
- Cellstatistiken (högsta höjd per cell kräver ett maximum över tiotals
  miljoner plantor) och dess kostnad per florasteg.
- Trafiken i verklig skala. Det finns inget scenario större än 256²; ett
  1024²- eller 2048²-scenario behövs först.
- Om impostorerna i mellanbandet ger rätt medelljus mot närbandet (9.6).

**Öppet:** formbibliotekets former före steg 4; hur en klon ritas innan A8 är
beslutat; sikten som konvention eller ur modellens fukt när den finns.

## 17. Källor — *Förslag*

Listade i `refs/README.md` avsnitt 9. Ingen finns ännu i `refs/`; talen i
avsnitt 9 som inte är egna räkningar ska beläggas där innan de förs in som
*Mätt* eller *Beslutat*.

## 18. Bygginstruktion — *Beslutat* (2 december)

Arbetspaketet är P9 i TODO.md. Varje steg är en patch med eget nummer (en
ändring per commit, CLAUDE.md princip 3), och KRONIKA.md får rad och sektion
i samma commit. Tre slag av steg:

- **Mätning**: ingen kod i simuleringen, bara ett utfall i krönikan.
- **Instrumentpatch** (server och protokoll): **bitprov** krävs, alltså
  rökprovet på ren HEAD och på arbetsträdet med tidtagningen bortfiltrerad,
  noll skillnad. Bildrutan får ändras; banan får det inte.
- **Klientpatch** (`web/`): rör inte simuleringen. Prövas med
  självtest i sidan (nedan) och med en bild ur en fast kamera, sparad under
  `runs/bild3d/`.

**Självtestet.** Servern kan med en flagga skicka en kontrollsumma per array
i rutans huvud, räknad i Python. Klienten räknar samma summa efter
avkodningen och visar *avkodning OK* eller vilket fält som skiljer. Det
ersätter en JavaScript-testsvit, eftersom maskinen saknar node. Sedan 0304
styr `webbprov.py` Firefox utan fönster (WebDriver BiDi), så självtestets
utfall, HUD:ens tal och bilden ur den fasta kameran läses av här.

**Protokollet** stegas en version per patch som ändrar det, och pygame-viewern
följer med i samma patch så att den aldrig står på ett annat protokoll än
servern. *Sedan 4 december* följer pygame-viewern inte med, eftersom den är
utfasad (16, beslut 2). Webbklienten följer med.

### Etapp A — grunden på servern

| steg | slag | innehåll | klart när |
|---|---|---|---|
| A1 | mätning | scenarier `f6-1024` och `f6-2048` (samma terrängform, delas med P8 steg 1); mät uppstart, minne, `frame_from_pop`, kopian av cellfälten och `pack` i verklig skala, och hur mycket packning i en annan tråd bromsar ticken | talen står i KRONIKA och i avsnitt 8 |
| A2 | instrument | protokoll 10: djurens id i bildrutan; höjden i 16 bitar i statiken | bitprov; pygame-viewern ritar som förut |
| A3 | instrument | plantans geometri flyttas från `platsbild.py` till `viewframe.py` med en ägare; formen som tal | bitprov; stillbilden ur samma underlag är byte för byte lika |
| A4 | instrument | ögonblicksbilden: simuleringens tråd kopierar, serverns tråd packar | bitprov; ms/tick med ansluten viewer mätt före och efter vid 256² och 1024² |
| A5 | instrument | protokoll 11, rutorna: 64×64 celler, nivåer, versioner, `tiles`-förfrågan; pygame-viewern flyttas till dem | bitprov; trafik och packning vid 1024² mätta mot A1 — *klart i 0303* (10.2) |
| A6 | instrument | WebSocket och statiska filer i `viewer_server.py`, standardbiblioteket; buffertarna på 4-byte-gränser; självtestets kontrollsummor | bitprov; en tom sida i webbläsaren visar *avkodning OK* och samma HUD-tal som pygame — *klart i 0304* (8-byte-gränser) |
| A7 | instrument | solens läge (höjd och riktning) och instrålningen som skalärer i bildrutan, räknade ur `klimat.py`, så att klienten inte bär en egen solmodell | bitprov — *klart i 0306*: deklination och solnedgångsvinkel; höjd och riktning räknas i klienten ur dem och en konventionell tid på dygnet |

### Etapp B — klienten, landskapet

| steg | innehåll | klart när |
|---|---|---|
| B1 | skelettet i `web/`: three.js (fast version, licens), anslutning, avkodare, kamera (WASD och mus; gå på marken eller flyg), HUD med konventionerna | självtestet går; kameran rör sig i en tom värld — *klart i 0305* |
| B2 | terrängen: höjdkarta som textur, clipmap, hexförskjutning, mjuka normaler, torus; höjden cachad i webbläsaren | fast kamera i demovärlden; inga sömmar vid torusranden — *klart i 0307* |
| B3 | vattnet: ytan på vattenytans höjd, klippt vid noll djup, ton ur djupet, Fresnel | sjöarna i stillbilden 5.2 känns igen, med mjuka stränder — *byggt i 0309*; havets stränder är mjuka, men sjöarna stod som platåer tills modellens sjönivå rättades (0313, 11.2) |
| B4 | himmel och luft: sol ur A7, förberäknad atmosfär (Hillaire 2020), sikt 30 km, tonmappning | kontrasten på 1 och 2 km stämmer med Koschmieder inom 5 % — *klart i 0310*: inom 0,4 % (12.1) |
| B5 | djuren: ellipsoider, interpolerade mellan rutor med id | ett djur går att följa över hundra tick utan hopp — *klart i 0312* (13.1) |

### Etapp C — floran

| steg | slag | innehåll | klart när |
|---|---|---|---|
| C1 | instrument + klient | närbandet: `view3d` med en cirkel kring kameran; formbiblioteket; instansiering | bitprov på servern; 40 000 plantor i 60 bilder/s på arbetsstationen — *byggt i 0315–0317* (9.10); bildtakten på arbetsstationen är inte mätt |
| C2 | mätning, sedan instrument | cellstatistiken i `viewframe.py`: λ, höjd (medel, högsta), krona, Λ, bladandel, struktur; kostnaden mätt vid 1024² innan den byggs in | bitprov; kostnad per florasteg i KRONIKA |
| C3 | klient | fjärranbandet: kronskiktet med Li & Strahlers fyra komponenter och siluetten; källorna i `refs/` först | uppifrån ger bilden albedo inom litteraturens intervall för samma täckning — *byggt i 0357–0359* (9.15–9.16); albedoprovet är inte avgjort: Oke ger kortvågsalbedo, en källa för synligt saknas |
| C4 | instrument + klient | mellanbandet: plantrader i rutor (~8 byte per planta), oktaedriska impostorer ur närbandets modeller, övergångar med dithering | övergångstestet: medelluminansen per cell lika i båda banden inom tröskeln — *byggt i 0318–0320* (9.11), utan impostorer: samma former med färre trianglar; övergångstestet är inte gjort |
| C5 | klient | skuggorna: terrängens egen ur höjdkartan, skuggkartor i nivåer nära | låg sol gör reliefen läsbar; ingen skuggstrimma vid bandgränserna — *byggt i 0354–0355* (9.14); strimmor vid bandgränserna är inte prövade |

### Etapp D — instrumentet

| steg | slag | innehåll |
|---|---|---|
| D1 | instrument + klient | klicka på planta eller djur och se talen (servern svarar på en förfrågan med id) |
| D2 | klient | draperade fält och höjdkurvor på terrängen |
| D3 | klient | perceptionens kanaler och uppehållsfördelningen som dekaler på marken |
| D4 | instrument | takt-kontrollen: tick per sekund som väggklocka, bakom `--serve-control` som pausen |
| D5 | klient | markörer över djuren: lodrät linje med id och massa, på och av med M — *byggt i 0366* (14) |

### Ordningen

A1 först, eftersom allt annat förutsätter siffror i verklig skala. A2–A5
följer i ordning. B1 kräver A6, eftersom klienten behöver WebSocket-delen för
att få data. Etapp C väntar på A5, eftersom plantraderna
ska gå i rutorna från början. Stillbilden (`platsbild.py`) står kvar som
referens: varje steg i B och C jämförs mot den från samma underlag och samma
kamera.


## 19. Planeten från rymden — *Byggt* (0526)

*Önskat (användaren 9 december):* hela planeten ska kunna visas i webbklienten,
som en förlängning av flygningen uppåt, och samma vy ska ge bokens planetbild,
senare med de platser som väljs för körningar utmärkta.

**Kartan.** `planetkarta.py` räknar hela klotet i ett rutnät efter latitud och
longitud. Höjden är skorpans (`terrain.skorpans_hojd`) i 1 024 × 2 048 rutor om
omkring 20 km. Det fraktala fältet tas inte med, eftersom det ger meter på den
skalan och hör till regionens terräng. Klimatet är det som en region på
platsen skulle få: `klimat_planet.klimat_for_plats` anropas i var och en av de
2 048 T21-noderna, och ger årsregnet före orografin, årsmedlet vid havsnivå,
amplituden och regnets toppmånad. Mellan noderna interpoleras de rättade talen
linjärt till ett likformigt rutnät om 64 × 128. Platsens egen väg interpolerar
prediktorerna och rättar sedan; skillnaden gäller bara bilden. Kartan räknas på
omkring 4 s (höjden 1 s, klimatet 3 s) och väger 4,3 MB. Land är 29,1 % av ytan
för frö 1.

**Servern.** `GET /planet.bin` ger kartan: fyra byte med huvudets längd, ett
JSON-huvud (frö, regionens position, arrayernas typ, form och plats) och
arrayerna (höjden int16 i meter, regnet och temperaturen float32). Servern
räknar den vid första förfrågan, i den anslutningens tråd, och sparar svaret.
`run_headless` sätter källan bara när världen ligger på klotet (randen är inte
torus). Annars svarar servern 404. Körningen läser ingenting av detta.

**Vyn** (`web/js/planet.js`). P öppnar och stänger den. Flygs kameran över
30 km öppnas den av sig själv över kamerans plats på klotet. Markkameran är
inte byggd för den höjden (det bortre planet är 40 km). När vyn stängs går
markkameran tillbaka till sitt läge, högst 24 km upp. Bilden räknas per
bildpunkt. Strålen skärs mot atmosfärens och klotets sfärer, och ljuset som
sprids in längs strålen räknas med `luftIntegral` och samma tabeller som
himlen över regionen (12.1). Det är alltså samma luft från marken till rymden.
Ytan belyses av solen genom luften, med transmissionen tagen en halv kilometer
över ytan. På själva ytan avgör avrundningen om klotet skuggar punkten, och
ytan blev svart med vitt brus. Solen står där modellens deklination och
klockan vid regionen sätter den, så nattsidan är mörk och `[` `]` flyttar den.

Lagren (L):

| lager | vad | status |
|---|---|---|
| natur | ytans reflektans ur årsregnet (öken, stäpp, gräs, skog) och temperaturen (tundra, is), havet efter djupet, belyst genom luften | **konvention** — klimatets bild, inte modellens flora |
| relief | höjdskikt, belyst genom luften | **konvention** |
| regn | rättat årsregn före orografin, logaritmisk skala 100–3 000 mm, jämnt belyst, utan luft | modellens (klimatet för en region på platsen) |
| temperatur | årsmedel på ytans höjd (havsnivåns minus 6,5 °C/km), −20–32 °C | modellens |

Över havet visas inga klimattal, eftersom rättelsen är anpassad på land.
Reliefen är överdriven 30 gånger i skuggningen, himlens ljus på ytan är en
sjättedel av solens, havet har ett matt glitter och exponeringen är fast
(3,5). Allt det är konvention och står i bildtexten. HUD:en visar kamerans
punkt, höjd, kurs och lutning, och under pekaren platsens höjd, årsregn och
årsmedel. Det är vyns instrument.

Regionen märks med en gul ring och andra platser med vita (`?platser=lat,lon;…`
i adressen). Ringarna hålls omkring 9 bildpunkter i radie (`ringPx`, större i en stor bild), eftersom en region
om några kilometer är mindre än en bildpunkt.

Styrningen: dra flyttar punkten under kameran, och marken följer pekaren
ungefär. Högerdrag eller skiftdrag vrider kursen och lutar blicken från
lodlinjen upp mot horisonten. Hjulet ändrar höjden mellan 100 och 80 000 km,
och WASD glider. H döljer texten för en bild. `webbprov.py --kanvas FIL`
sparar ritytan i dess egen upplösning. Ritytan kan göras större än skärmen
med `nep.renderer.setSize(B, H, false)`, eftersom Firefox utan fönster inte
följer `--storlek` och vägrar `setViewport` utan systemåtkomst.

**Prövat** (9 december, `oppen6`, Firefox utan fönster): kartan hämtas och
avkodas, alla fyra lagren ritas, nattsidan är mörk, och en bild om 2 000 ×
2 000 punkter tas ur ritytan. Bildtiden på grafikkortet är inte mätt.
Strålningen per bildpunkt är 32 steg genom luften, samma storleksordning
som luftperspektivet över regionen.

## 20. Skärmbilderna — *Byggt* (0554)

Användaren bad 10 december om skärmbilder ur viewern. De ska sparas i en
lämplig mapp och bära uppgifter om körningen, den simulerade och den
verkliga tiden och modellens version.

**B** i webbklienten sparar det som syns, i landskapet eller från rymden.
Markörerna följer med om de är på. HUD:en och konventionerna är text i
sidan och ritas inte in. Med H blir skärmen likadan som bilden. Texten
sparas i stället som metadata, rad för rad, som den stod på skärmen.

**Vägen.**
- Sidan lägger ritytan och markörernas yta i en duk och skickar den som
  PNG med `POST /bild`, tillsammans med vyns läge (`web/js/bild.js`).
- Servern lägger till körningens och modellens uppgifter och sparar
  (`ViewerServer._spara_bild`). I HUD:en står var filen hamnade.
- Simuleringen rörs inte, och banan är bitlik.

**Mappen.** En per körning:
`runs/bilder/<scenario>-fro<frö>-<start ÅÅÅÅMMDD-TTMMSS>/`. Den skapas vid
första bilden, och `--bild-dir` väljer en annan. Filerna heter
`<scenario>_ar<år>-m<månad>-d<dag>_<verklig tid>.png`, efter den simulerade
tiden och den verkliga. En JSON-fil med samma namn står bredvid.

**Metadatan** står både i PNG-filen och i JSON-filen. I PNG-filen ligger
den som iTXt-block: `Title`, `Description` på en rad, `Creation Time` och
hela posten under `nep-process`.
- `simulerad_tid`: t i månader, ticket, och år, månad och dag sedan start
  (en månad = 1/12 år, dygnen ur `world.DYGN`). Tiden är den bildruta
  sidan visade.
- `verklig_tid`: serverns klocka när bilden kom.
- `korning`: scenariots namn och fil, fröet, starttiden, hela kommandot och
  processens id.
- `modell`: commit, gren, senaste patchnummer ur git-loggen, commitens
  ämnesrad, och om trädet hade oincheckade ändringar, med filerna. Den läses
  när körningen startar, så den beskriver koden som körs.
- `vy`: landskapet eller planeten. I landskapet kamerans läge (x, y, z i
  meter, yaw och pitch i radianer, flygläget, djuret den följer), på
  planeten latitud, longitud och vyns konvention. Dessutom solens klocka
  (konvention), om markörerna ritades, HUD:ens rader, konventionerna och
  bildens storlek i bildpunkter.

**Prövat** (10 december, `oppen6`, Firefox utan fönster med
`webbprov.py`): en bild i landskapet med markörerna och en från rymden.
Metadatan läses ur PNG-filen med PIL. Rökprovet är bitlikt med 0553.

