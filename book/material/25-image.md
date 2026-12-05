# 25 Bilden — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller. Huvudkälla: `docs/bilden.md` (del I
stillbilden, del II realtiden), `web/js/`, `platsbild.py`.*

## Kapitlets bärande fråga

Hur kan en bild vara ett mätinstrument och inte en illustration? Läsaren ska
förstå att varje sak som ritas antingen är en storhet i modellen eller en
uttalad konvention, att bilden har avslöjat fel som tabellerna dolde, och
att ett landskap på avstånd ser ut som det gör av fysiska skäl: geometri,
luft och ljus i ett kronskikt.

---

## 25.1 Att se en modell

**I naturen.** Ögat läser proportioner direkt: höjd mot bredd, hur tätt det
står, om marken syns mellan stråna. En medelvärdesrad i en tabell gör inte
det. Inom fjärranalysen är bilden sedan länge ett mätinstrument: satelliter
mäter reflektans, och reflektansen översätts till bladyta och täckning med
optiska modeller (`lucht-2000`, MODIS BRDF/albedo). Samma tanke vänd åt
andra hållet: modellens tal görs till ljus, och ögat prövar om resultatet
liknar en verklig mark. [Jämförelsen med fjärranalysen som metodisk
förebild är underlagets formulering, inte dokumentets.]

**I modellen.** *Beslutat* 28 november (`docs/bilden.md` 1): "Bilden är ett
mätinstrument. Tabellerna säger hur mycket som står i en cell; bilden säger
om det ser ut som en flora." Två generationer:

- **Stillbilden** (`platsbild.py`, *Byggt* 0264). Kör ett scenario, sparar
  ett underlag (terräng, vatten, markfukt, förna, plantorna en och en, djuren)
  och ritar ur det från valda kameror (cell, ögonhöjd, riktning, lutning).
  Ritar på processorn med PIL i målarordning, utan djupbuffert. Bildens
  textrad räknar upp konventionerna. Läser simuleringen men skriver inget:
  banan är bitidentisk med och utan bild.
- **Vyn i realtid** (P9, *Beslutad* 2 december, byggd 0296–0366 och vidare):
  simuleringen kör på en server, en webbsida med WebGL2 och three.js ritar
  (`web/js/`), och man går, klättrar eller flyger i förstaperson. Servern
  skickar världen i rutor om 64×64 celler i flera upplösningar, så att
  trafiken beror på vad som syns och inte på världens storlek. Pygame-viewern
  ovanifrån är utfasad sedan 4 december.

Regeln som bär allt (`docs/bilden.md` 2 och 6): **bara modellens storheter,
och konventionerna utskrivna.** Ingen textur, inget gräs eller löv som
modellen inte har. Inga nya fält i världen för bildens skull. Modellens
statistik får ritas med en placering som är konvention, men ingenting ritas
som modellen saknar en storhet för. HUD:ens nedre rad räknar löpande upp de
konventioner som gäller (`main.js`, `state.konventioner`).

**Vad bilden avslöjade om modellen** (det starkaste materialet i kapitlet):

| vad som syntes | vad det var i modellen | patch |
|---|---|---|
| Från marken kronor 2–6 m höga och upp till tio meter breda och platta; en planta på 37 kg tog 95 % av sin cell | bladytan var 182 m²/kg, omkring nio gånger Wrights typiska tal; grönskan bars av en uppblåst bladyta, inte av massa | 0264 såg det, 0268 rättade (Wright 20 m²/kg) |
| Med verklig bladyta: bar jord, glesa smala kronor, en halvöken | floran hade en tiondel av en gräsmarks massa; näringen höll den där | 0268, `docs/bilden.md` 5.2 |
| Sjöarna stod som platåer, i 428 av 435 sjöar över sina bräddpunkter | restvolymen räknades i mm men lades till en höjd i längdenheter, sedan 0275 | 0313 |
| En översvämning som kom och gick: hela landet blev fåra några cm djup en torr dag efter regn | fåratröskeln följde dagens regn i stället för årets | 0314 |
| Plantor som stod i havet | frön grodde i havsceller; 0,76 % av plantorna efter 300 dygn, växande | sett i 0320; öppen punkt (P6, floran 10.10) |
| Från höjden samma sjöar och kullar om och om igen i ett regelbundet mönster | torusen: världen var 2,75 × 2,4 km och upprepades; mätningen därefter visade att sömmen var en vattendelare och världen en skål | 0322 (ritningen), sedan beslutet om den öppna regionen (P10, `docs/varldens-skala.md` 5.2–5.3) |
| Marken mellan plantorna bar fast 78–89 % av cellerna var "slutna" | slutenheten är rötternas anspråk på yta, kronan är bladens täckning; två olika storheter | 9.10, 9.12 |
| En planta kunde ritas i grannens cell | platsen i cellen var bildens konvention, en skiva som nådde utanför sexhörningen | 0416–0417: platsen blir modellens, där fröet landade |

**Förankring.** Kravet att bilden ska vara bitneutral prövas med bitprovet
(CLAUDE.md, princip 4). Självtestet i sidan jämför kontrollsummor per array
mellan server och klient ("avkodning OK", `docs/bilden.md` 18).

**Friheter.** Valet att rita i en webbläsare (three.js r187 sparad i repot,
ES-moduler utan byggsteg) är tekniskt; skälet är att det fungerar på vilken
dator som helst utan installation (10.5).

**Vägval.** Den 28 november var beslutet att vänta med realtid tills
stillbilden visat vad den kan mäta. Den 2 december ändrades det: användaren
ville röra sig genom världen, och del II skrevs och beslutades samma dag.

## 25.2 Nära, mellan och fjärran

**I naturen.** Vad som syns beror på avståndet och på skärmens (eller ögats)
upplösning. Ögat upplöser ungefär en bågminut [allmän kunskap — källa
behövs]; en skärm på 1 920 pixlar med 90° bildvinkel är omkring tre gånger
grövre (`docs/bilden.md` 9.1, egen räkning). Följderna (9.1, egna
räkningar):

- **Från marken klappar markplanet ihop.** På 1 km från ögonhöjd täcker en
  pixelrad 480 m mark i djupled. Det man ser är det som står upp: ett träd
  på 15 m är 18 pixlar högt på 1 km. Landskapet blir profiler: bryn, åsar,
  enstaka träd mot himlen.
- **Vegetationen sluter sig mot horisonten.** En siktlinje nära marken går
  allt längre genom vegetationsskiktet. Även en gles stäpp ser sluten ut på
  avstånd; därför ser ett glest gräsland grönt eller gyllene ut mot
  horisonten men brunt under fötterna. Formen för luckfrekvensen mot
  siktvinkeln är klassisk (Nilson 1971, saknas i refs/; Li & Strahler,
  `li-1992`).
- **Uppifrån öppnar sig mosaiken**: fläckar av skog och öppen mark, bryn,
  stråk längs fåror.

**I modellen.** Tre band ur samma plantor, så att ett träd på 1 km står kvar
på samma plats när man går fram till det (9.6):

| band | avstånd | ritas som | status |
|---|---|---|---|
| nära | 0–300 m | varje planta som sina skott: stjälk, blad i två rader (böjlig, gräsets) eller i spiral (styv), bladens längd och bredd ur bladytan; upp till 1 024 skott inom 6 m, färre längre bort | *Byggt* 0315–0317, 0345–0353 |
| mellan | 300 m – 1,5 km | varje planta med färre trianglar, 4 skott | *Byggt* 0318–0320 (utan de planerade impostorerna) |
| fjärran / kronskiktet | bortom, och den bladyta som inte ritas | terrängen lyft med kronskiktets höjd och färgad med Li & Strahlers geometrisk-optiska modell | *Byggt* 0356–0359 |

Det som ritas per planta är modellens: höjden (skottets ärvda höjd, 0344),
antalet skott (0345), skottets bladyta 20 m²/kg · M(h) · (1 − s(h)) och
stjälkens diameter (0350), bladandelen (betet gör bladen kortare), de
stående dödas andel (halmfärg, 0363) och platsen i cellen (0416–0417).
Övergångarna mellan banden görs med dithering, inte genomskinlighet.

Kronskiktet (9.16) bär den bladyta som inte ritas: klienten räknar per cell
hur stor del av bladytan de ritade skotten bär, och resten blir ett tätt
"tak" med täckningen 1 − e^(−kΛ). Nära kameran ritas 79–83 % av bladytan,
längre bort några procent (0353).

**Förankring.** Bladens täckning `1 − exp(−k Λ)` är ljuspassets egen
(Beer–Lambert i bladarean, Monsi & Saeki, `monsi-1953`; samma form i Oke,
`oke-1987` ekv. 4.13 s. 130 enligt refs/README). Plantans former har förlaga
i gräsplantans byggnad (Kelvinsongs schema "Grassy grass plant", Wikimedia
Commons), som ger delarna men inga mått (9.12).

**Friheter.** Formbiblioteket är konvention: bladens kvot längd/bredd (20
böjlig, 2,5 styv), bladens vinkel från stjälken (20–55°), bladformen
(1 − t² eller sin πt), fästena (gräsets slidor upp till knappt halva höjden),
±10 % höjdvariation mellan skott, R2-följden som sprider fötterna, taket
på antal ritade skott och breddningen av bladen när färre ritas. Tonen
±20 % per planta ur id (`hash01`). Mellanbandets impostorer och
övergångstestet (lika medelluminans i båda banden) är inte gjorda.

**Vägval.** Användaren såg en skog av plantor inom 300 m och en slät grön
matta bortom, och ville se varje planta också längre bort; därför byggdes
mellanbandet före fjärranbandet (9.11). Den första formen (0346, plantan
som upp till 8 klumpar) ersattes av skotten när klumparna blev platta skivor
som stråna stack upp genom (användaren, 3 december).

> **Formler för referens.**
> ★ Bladens täckning: `täckning = 1 − e^(−k·Λ)`, Λ bladarealindex
> (m² blad per m² mark), k ≈ 0,5 (världens `light_extinction`).
> Pixelns markdjup (9.1): djup ≈ D² · Δθ / H, med D avstånd, H ögonhöjd,
> Δθ vinkel per pixel (8,2·10⁻⁴ rad). Egen räkning i dokumentet.

## 25.3 Ljus och luft

**I naturen.**

- **Luften.** Kontrasten mellan ett föremål och himlen bakom avtar
  exponentiellt med avståndet, C = C₀ · e^(−σd), och den meteorologiska
  sikten är V = 3,912/σ, där 3,912 = −ln 0,02 (kontrasttröskeln 2 %)
  (Koschmieder 1924, *Theorie der horizontalen Sichtweite*, Beitr. Phys.
  freien Atmos. 12: 33–53, 171–181; saknas i refs/, uppgifterna ur
  refs/README; tröskeltolkningen är [allmän kunskap — källa behövs]). Vid 30
  km sikt finns 88 % av kontrasten kvar på 1 km, 77 % på 2 km och 52 % på
  5 km (9.3, egen räkning). Ljuset som sprids in längs siktlinjen är blått
  (Rayleighspridning i luftens molekyler) och vitt (aerosol, Mie) [allmän
  kunskap — källa behövs]. Därför blir avlägsen skog blågrå och fält bleka,
  och kulisserna skiljs åt av luften mellan dem. Himlens ljus räknas i
  realtidsgrafik med förberäknade tabeller (Bruneton & Neyret,
  `bruneton-2008`; Hillaire 2020, saknas i refs/).
- **Kronskiktets ljus.** En pixel över ett bestånd är en blandning av fyra
  ytor: solbelyst krona, skuggad krona, solbelyst mark och skuggad mark (Li &
  Strahler, `li-1992`). Andelarna beror på kronornas täthet, form och höjd
  och på vinklarna till sol och betraktare. Solbelyst mark följer en
  boolesk modell, K_g = exp(−λπR²[sec θi′ + sec θv′ − O]) (`li-1992` ekv. 3);
  formparametrar för barrträd, savann och buske i tabellen s. 280 (enligt
  refs/README).
- **Hotspot och motljus.** Med solen i ryggen göms skuggorna bakom det som
  kastar dem, och vegetationen lyser upp kring ens egen skuggas riktning.
  Mot solen blir samma landskap mörka siluetter med ljusa kanter. Det är
  kronans vinkelberoende reflektans (BRDF); MODIS använder kärnorna
  Ross-Thick och Li-Sparse (Wanner m.fl. 1995, saknas i refs/; Lucht m.fl.,
  `lucht-2000`).
- **Skog är mörk.** En krontäckning fångar ljuset i sina egna skuggor och
  luckor. Okes tabell över albedo per marktäcke (`oke-1987` tabell 1.1 s. 12,
  enligt refs/README): mörk våt mark 0,05, ljus torr 0,40; långt gräs (1 m)
  0,16, kort (0,02 m) 0,26; grödor och tundra 0,18–0,25; lövskog 0,15–0,20;
  barrskog 0,05–0,15; vatten 0,03–0,10; nysnö 0,95. Okes tal är
  kortvågsalbedo, alltså med nära infrarött.
- **Bladens optik.** Bladens reflektans och transmittans 400–2 500 nm kan
  räknas ur mesofyllets struktur N, klorofyllhalten och vattenhalten
  (PROSPECT, Jacquemoud & Baret, `jacquemoud-1990`); enhjärtbladiga blad har N
  nära 1 (refs/README skriver "enkimbladiga"). Grönt för att klorofyllet tar upp rött och blått
  [allmän kunskap — källa behövs].
- **Låg sol ger relief.** Långa skuggor gör böljande terräng läsbar.

**I modellen.**

- **Atmosfären** (`atmosfar.js`, *Byggt* 0310): Hillaires transmission och
  flerspridning räknas en gång, himlens tabell varje bild för kamerans höjd,
  luftperspektivet per pixel längs siktlinjen i 8 steg. Aerosolens täthet är
  satt så att σ(550 nm) = 3,912/30 km. Tonmappning ACES Filmic, sRGB.
- **Solen** (`sol.js`, 0306): höjd och riktning ur modellens latitud och
  deklination; tiden på dygnet är konvention (tangenterna `[` och `]`).
- **Terrängens skugga** (0354): en stråle mot solen per texel, 48 steg ut
  till 1,6 km, med solskivans vinkeldiameter 0,53° för halvskuggan.
  **Plantornas skuggor** (0355): skuggkarta ±50 m kring kameran, 2,4 cm per
  texel. Djuren kastar skugga i samma karta sedan 0365.
- **Kronskiktets ljus** (0359): Li & Strahlers fyra andelar, fallet med
  slumpvis kronhöjd (ekv. 12–13), med kronornas täthet, radie och b/R ur
  cellen (0356–0358). Sedan 0363 räknas levande och stående döda blad.
- **Vattnet** (0308–0309): ljuset dämpas som exp(−κ · d · (1 + 1/cos θt)),
  Fresnelreflex (Schlick, n = 1,33).

**Förankring.**

- Koschmiederprovet (`prov.koschmieder`): kontrasten hos svarta tavlor mot
  himlen vid 1, 2 och 5 km blev 0,881 / 0,771 / 0,524 vid solhöjd 21,5°, mot
  Koschmieders 0,878 / 0,770 / 0,521. Avvikelse högst 0,7 %, kravet var 5 %
  (12.1). Provet fick dölja allt utom himlen, eftersom mellanbandets plantor
  efter 0320 stod mellan kameran och tavlorna och kontrasten blev noll (0321).
- Li & Strahler (`li_prov.py`, 9.16): rakt uppifrån, sol 30° från zenit, ger
  luminansen 0,091–0,161 (styv krona, fuktig jord) och 0,246–0,351 (böjlig,
  torr) från full täckning till bar mark. Hotspotten syns: reflektansen stiger
  från 0,044 på skuggsidan till 0,116 där sikten sammanfaller med solen.
- **Albedoprovet är inte avgjort.** Bildens synliga reflektans går inte att
  jämföra med Okes kortvågsalbedo, och en källa för synligt albedo saknas.
  Reflektansen rakt uppifrån faller mot låg sol medan Okes albedo stiger
  (`oke-1987` fig. 4.14); det ena är riktat och det andra halvsfäriskt.

**Friheter.**

- **Klar himmel.** Molnen modelleras inte i bilden; modellens instrålning
  (en dygnssumma med moln) används inte för ljusstyrkan, exponeringen är
  automatisk. Solskenskvoten står i HUD:en märkt "visas, används inte".
- **Sikten 30 km** är konvention (aerosolens täthet).
- **Hillaires tal** för luft och ozon är skrivna ur minnet av hans och
  Brunetons kod och inte kontrollerade mot artikeln, som saknas (12.1).
- **Bladens färg är konvention**, inte PROSPECT: `BLADFARG` i `terrang.js`,
  styv (52, 96, 38), böjlig (112, 150, 60), halm (150, 130, 80). Jordens färg
  mörknar med markfukten och drar mot brunt med förnan. Bladens optik ur
  PROSPECT finns i refs/ men är inte byggd; dokumentet planerar en
  reflektanstabell med källa (12, 17).
- **Vattnets dämpning** κ = (0,45; 0,12; 0,08) per m är en konvention i rent
  vattens ordning; grumlighet modelleras inte.
- **Skålformen** (Li & Strahlers fall med lika kronhöjd, som ljusnar mot
  horisonten) är inte byggd.

> **Formler för referens.**
> ★ Koschmieder: `C = C₀ · e^(−σ·d)`, `V = 3,912 / σ` (σ i 1/km, V i km).
> Li & Strahler (`li-1992` ekv. 3): `K_g = exp(−λπR²[sec θi′ + sec θv′ − O])`,
> `θ′ = arctan(b/R · tan θ)`; λ kronor per m², R kronradie, b vertikal halvaxel.
> Vattnet: `T = exp(−κ · d · (1 + 1/cos θt))`.

## 25.4 Konventionerna

**I modellen.** Tabellerna i `docs/bilden.md` 2 och 15 skiljer modellens
storheter från konventionerna. Sammanställt:

| det som ritas | status |
|---|---|
| terrängens höjd, sjö, fåra, hav, markfukt, förna | modellens |
| plantans höjd, antal skott, bladyta, stjälk, bladandel, de dödas andel | modellens |
| plantans plats i cellen | modellens sedan 0416–0417 (förut konvention ur id) |
| täckningen och kronskiktets ljus | modellens statistik, ritad med en optisk modell (Li & Strahler) |
| solens läge över året | modellens (latitud, deklination) |
| **klockan**, tiden på dygnet | **konvention** (sol.js: "modellens minsta steg är dygnet"; se förbehåll nedan) |
| **himlen** klar, sikt 30 km, automatisk exponering | **konvention** |
| plantans form ur höjd, krona och struktur | **konvention** (formbiblioteket) |
| bladens och jordens färger | **konvention** |
| ytan mellan cellcentrum (Catmull-Rom) och stranden mellan cellerna | **konvention** |
| djurets form | **konvention med förlaga** (`docs/djurens-anatomi.md`: kroppen ur ram, mager massa, reserv och foster) |
| djurets kurs mellan två bildrutor, "en och en halv bildruta bakåt i modellens tid" | **konvention** |
| norr = −z | **konvention** |
| omlandet bortom randen: höjd, sjöar, hav, men inga plantor eller djur, regionens medelfukt | **konvention** |
| vind i gräset | **ritas inte**: modellen har ingen vind utom den fasta 2 m/s i ET₀ (beslut 2 december) |

**Förlagan.** Djuret ritas efter en förlaga som projektet ritat själv
(`docs/djurets-forlaga.svg`, kattschemat i Commons som förebild, steget ur
Heglund & Taylor 1988 `heglund-1988`); proportionerna är konvention, massan
och delarna modellens (*Byggt* 0365). Förut var djuret en brun ellipsoid
med 4,7 gånger för stor volym för sin massa (13.2).

**Instrumentet** (14): markörer över djuren med id och massa (M, 0366,
terrängen skymmer dem sedan 0414), cellnätet (N, 0360), kameran i ett valt
djurs ögon (klick, 0415; V tillbaka). Planerat men inte byggt: klicka och se
talen (D1), draperade fält (D2), perceptionen på marken (D3), ljudet (ropen
som surr inom hörhåll, *Beslutat* 4 december).

**Friheter.** Allt i tabellens konventionsrader. Principen: det som gör
landskapet vackert ska komma ur ljuset, luften och modellens egen variation,
inte ur tillägg (7).

**Förbehåll att kontrollera.**
- `sol.js` och `main.js` säger att klockan är konvention eftersom "modellens
  minsta steg är dygnet". Sedan 0398 är ticken en timme. Klockan i bilden är
  fortfarande fri (konvention), men motiveringen i kommentaren är inaktuell.
- `docs/bilden.md` 13.1 säger "en tick är ett dygn, så djuren glider fort",
  också skrivet före 0398.
- `docs/bilden.md` 17 säger att ingen av bildens källor finns i refs/, men
  refs/README.md märker `li-1992`, `lucht-2000`, `bruneton-2008`,
  `jacquemoud-1990` och `oke-1987` som **finns**. Saknas: Koschmieder 1924,
  Hillaire 2020, Wanner 1995, Nilson 1971.

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 25.1 | Samma plats före och efter Wrights bladyta (182 → 20 m²/kg) | bildpar | `runs/bild/f6-2.png` mot `runs/bild/f6-0268-2.png` (stillbilden, PIL) | finns; har textrad och minikarta, 1600×900 |
| 25.2 | Torusen upprepad från höjden mot världen ritad en gång | bildpar | `runs/bild3d/fore-hogt.png`, `en-hogt.png` | finns, med HUD |
| 25.3 | Regionen i sitt omland från 1,8 km | bild | `runs/bild-oppen/b-ovanfran.png` | finns, med HUD |
| 25.4 | Plantan som sina skott, nära | bild | `runs/bild3d/skott-ogon.png`, `tak-*.png` | finns, med HUD |
| 25.5 | Tre band: nära, mellan, kronskikt | schema | `docs/bilden.md` 9.6 | måste ritas |
| 25.6 | Kronskiktets ljus med och utan, medljus och motljus | bildpar | `runs/bild3d/c3ljus-lag.png`, `c3ljus-hog.png`, `c3ljus-mot.png` | finns (dubbelbilder överst/underst, utan HUD) |
| 25.7 | Terrängens skugga vid låg sol, med och utan | bildpar | `runs/bild3d/c5-medutan.png`, `c5b-tva.png` | finns |
| 25.8 | Li & Strahlers fyra andelar | schema | `li-1992`, `docs/bilden.md` 9.16 | måste ritas |
| 25.9 | Kontrasten mot avståndet, Koschmieder mot uppmätt | diagram | tal i `docs/bilden.md` 12.1 | går att göra |
| 25.10 | Pixelns fotavtryck på marken mot avståndet och ögonhöjden | diagram | tabellen i `docs/bilden.md` 9.1 | går att göra |
| 25.11 | Djuret efter förlagan, nära | bild | `runs/bild3d/djur-nara.png`, `djur-sida*.png` | finns, med HUD |
| 25.12 | De stående döda i halmens färg | bild | `runs/bild3d/dod-nara.png`, `dod-hog.png` | finns |
| 25.13 | Ur ett djurs ögon | bild | klienten sedan 0415 (`runs/bild3d/p0415/klick.js` är bara skriptet) | går att göra; ingen bild sparad |

**Fotoläge behövs.** Skärmbilderna ur webbklienten bär HUD:en (statusrader
överst, konventionsraden nederst, självtestets ruta uppe till höger), och
stillbilderna har textrad och minikarta. De är dessutom 1366×682 eller
1600×900, för lågt för tryck. Boken behöver ett fotoläge utan överlägg och
i högre upplösning. Det går att göra utan kodändring: `webbprov.py` har
`--storlek` och `--js`, så elementen `#hud`, `#konv` och `#selftest` kan
döljas med injicerad JavaScript före `--bild`. En riktig tangent för
fotoläge vore en klientpatch. Konventionsraden bör då i stället stå i
bildtexten i boken, i enlighet med regeln att konventionerna ska vara
utskrivna. Bildtakten på AMD-grafiken är 12/s med plantornas skuggor;
för fotografering spelar det ingen roll, men kör på NVIDIA-kortet via
PRIME om sidan ska vara interaktiv.

## Ännu inte i modellen

- Molnen och molnskuggor (andelen finns ur CRU, formen vore konvention).
- Bladens och markens reflektans ur en tabell med källa (PROSPECT finns i
  refs/ men är inte byggd).
- Mellanbandets impostorer och övergångstestet.
- Skålformen i kronskiktet.
- Klickningen (D1), draperade fält (D2), perceptionen på marken (D3),
  taktkontrollen (D4), ljudet.
- Kadavren, delstegen, flyktens hållning i djurens bild.
- Vind: modellen har inget vindfält, så bilden ritar ingen.
- Skog: "skog ritas när modellen har skog" (P9). I dag är floran en gles
  stäpp med bladarealindex runt 0,4–0,5.

## Källor i kapitlet

I refs/: `li-1992`, `lucht-2000`, `bruneton-2008`, `jacquemoud-1990`,
`oke-1987`, `monsi-1953`, `heglund-1988`, `wright-2004` (bladytan).
Saknas men behövs: Koschmieder 1924 (sikten), Hillaire 2020 (atmosfären,
fritt tillgänglig), Wanner m.fl. 1995 (BRDF-kärnorna), Nilson 1971
(luckfrekvensen), en källa för synligt albedo, en källa för ögats upplösning
och för Rayleigh/Mie-spridningen (lärobok).
