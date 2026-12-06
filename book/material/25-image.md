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


---

# Kapitel 25 (bilden) — källpass 6 december 2026

Kapitel: `book/chapters/25-image.tex` (304 rader, läget 0424). Underlag:
`book/material/25-image.md`, `docs/bilden.md`. Arbetsfiler: `k25/` (Crossref-
svar i `cr/`, OpenAlex i `oa/`, text i `txt/`, hämtlogg `hamtlogg.tsv`).
Inget i projektet är ändrat utom tolv nya pdf:er i `refs/inkommande/`.
Inga simuleringar eller projektskript har körts; `web/js/atmosfar.js` har
bara lästs.

Läsnivåer inom hakparentes: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand],
[ej verifierat mot källan].

Utfall: 24 nya poster (12 fulltext, 9 sammanfattning, 3 post). Därtill är de
befintliga nycklarna `hillaire-2020` (pdf hämtad och läst) och `wanner-1995`
(sammanfattningen läst) belagda, och `li-1992`, `lucht-2000`,
`bruneton-2008`, `jacquemoud-1990`, `oke-1987`, `wright-2004`, `monsi-1953`
och `heglund-1988` omlästa i `refs/` på de ställen kapitlet lutar sig mot.

---

## 1. Att se en modell (rad 23–102)

**Fjärranalysen som förebild (rad 27–31).** Lucht, Schaaf och Strahler
beskriver algoritmen bakom "a BRDF/albedo standard data product from NASA's
EOS-MODIS sensor": en kärnbaserad, halvempirisk BRDF-modell (Ross–Li,
"reciprocal RossThick–LiSparse") anpassas till reflektanser ur flera
vinklar och integreras över vinklarna till albedo (`lucht-2000`,
sammanfattningen s. 977) [läst på stället: sammanfattningen och avsnitt
III]. Artikeln räknar inte fram bladyta eller täckning; bladarealindex nämns
bara i förbigående (en kärnparameter är "in theory exponentially related to
leaf area index") [läst på stället]. Se avvikelse 2.

**Bladytan (rad 59–66).** Wright m.fl.: "LMA ranged from 14 to
1,500 g m⁻²" (`wright-2004`, avsnittet *Mass-based leaf traits*) [läst på
stället]. Omräknat är det en specifik bladyta på 0,67–71 m²/kg [egen
räkning]. Modellens gamla 182 m²/kg låg alltså 2,6 gånger över den högsta
bladytan i hela datamängden [egen räkning], och 20 m²/kg motsvarar
LMA 50 g/m² [egen räkning]. Något "typiskt värde" på 20 m²/kg har jag inte
hittat i artikelns huvudtext. Se avvikelse 3. Förnamnet Ian står i
författarraden ("Ian J. Wright") [läst].

**Visualisering som instrument (ämne 1; kapitlets text hänvisar inte dit
ännu).**
- Cleveland och McGill: grafisk perception som grund för diagram; en
  uppsättning elementära perceptuella uppgifter, ordnade efter hur noga
  människor utför dem, prövade i försök; slutsatsen att stapel-, cirkel- och
  skuggade kartdiagram behöver "radical surgery" (`cleveland-1984`) [läst
  sammanfattningen].
- Anscombe 1973, Tufte 1983, Grimm m.fl. 2005 och Grimm och Railsback 2012
  finns redan som poster (`anscombe-1973`, `tufte-1983`, `grimm-2005`,
  `grimm-2012`) och är inte omlästa i det här passet.
- Sheppard 2001, etisk kod för landskapsvisualisering (`sheppard-2001`)
  [bara bibliografiskt belagd; ingen sammanfattning hos Crossref eller
  OpenAlex].
- Färgskalor (hör också till ämne 4): Crameri, Shephard och Heron: regnbågs-
  och röd–gröna färgskalor förvränger data och utestänger läsare med
  färgsynsnedsättning; "worldwide 0.5% of women and 8% of men are subject to
  a colour-vision deficiency" (`crameri-2020`, s. 2 i pdf:en); med en skala
  som *jet* kan det visuella felet bli ">7% of the displayed data variation"
  (bildtexten till fig. 3, s. 5) [läst i fulltext]. Borland och Taylor:
  regnbågsskalan är ett dåligt val, med exempel och bättre skalor för flera
  slags visning (`borland-2007`) [läst sammanfattningen].

Kapitlet nämner ingen färgskala (draperade fält är bara planerade, rad
285–286), så färgkällorna behövs först när det byggs.

## 2. Nära, mellan och fjärran (rad 104–167)

**Ögats upplösning (rad 106–109, \note).** Ingen läst källa ger talet "en
bågminut" i klartext. Det som finns:
- Curcio m.fl.: tapparnas täthet i fovea är i medel 199 000 per mm²
  (100 000–324 000 mellan individer), mätt i åtta näthinnor från sju
  personer (`curcio-1990`) [läst sammanfattningen]. Med trekantspackning ger
  199 000/mm² ett avstånd på 2,4 µm mellan tapparnas mittpunkter [egen
  räkning]. Omräkningen till vinkel kräver näthinnans skala (omkring
  0,29 mm per grad), som jag inte har ur någon läst källa; med den blir
  avståndet omkring en halv bågminut och den finaste upplösta perioden
  knappt en bågminut [egen räkning med ett antaget tal; ej verifierat mot
  källan].
- Rossi och Roorda mätte den minsta upplösta vinkeln (MAR) och tapparnas
  avstånd i samma ögon med adaptiv optik hos fem personer: vid
  fixationspunkten stämde MAR "well with estimates of N_c" (tappmosaikens
  Nyquistgräns), men utanför den försämrades upplösningen fortare än
  tapparna glesnar (lutning 0,64 mot väntade 1) och följde i stället
  gangliecellernas mosaik; adaptiv optik sänker MAR med omkring 33 % hos
  normala observatörer (`rossi-2010`) [läst i fulltext, författarmanuset via
  NCBI E-utilities; talen i bågminuter står i figurerna, som jag inte har].
- Campbell och Green 1965 (`campbell-1965`), mätningen av ögats optik mot
  näthinnans upplösning [bara bibliografiskt belagd; filen gick inte att
  hämta].

Räkningarna i stycket håller: 90°/1 920 pixlar = 2,8 bågminuter per pixel,
alltså "about three times coarser" [egen räkning]; 8,2·10⁻⁴ rad · (1 000 m)²
/ 1,7 m = 480 m [egen räkning]; 15 m på 1 km = 0,015 rad = 18 pixlar [egen
räkning].

**Luckfrekvensen (rad 118–128, \note).** Nilson 1971 finns hos Crossref
(*Agricultural Meteorology* 8: 25–38, doi 10.1016/0002-1571(71)90092-6)
[bara bibliografiskt belagd; stängd hos Elsevier, ingen sammanfattning].
Vad artikeln räknar fram kan jag bara belägga med titeln. Li och Strahler
1992 citerar inte Nilson 1971: deras hänvisningar [15] och [16] är Nilson
och Kuusk 1989 och Nilson och Peterson 1991, nämnda som tvåströmslösningar
av strålningstransporten (s. 277), och andelen solbelyst mark K_g "can be
expressed easily using the Boolean model" efter Serra [20] och Strahler och
Jupp [21] (`li-1992`, s. 278–279 och litteraturlistan) [läst på stället].
Se avvikelse 1.

**Formerna (rad 133–135).** Bladens ställning i två rader eller i spiral är
fyllotaxi. Prusinkiewicz och Lindenmayer: "The regular arrangement of
lateral organs (leaves on a stem, scales on a cone axis, florets in a
composite flower head) is an important aspect of plant form, known as
phyllotaxis"; Fibonaccivinkeln 360°·τ⁻² ≈ 137,5° är nyckeln till den första
modellen (`prusinkiewicz-1990`, kap. 4, s. 99–100; pdf-sida 111) [läst i
fulltext: kap. 4 och ställena om divergensvinkeln; boken i övrigt
genomsökt, inte läst pärm till pärm]. Kapitlet anger ingen vinkel, och
modellens spiral är konvention; boken är en möjlig hänvisning för ordet.

**Nivåer av detalj (ämne 2, tekniken bakom banden).**
- Clark: en geometrisk hierarki håller den synliga komplexiteten under en
  fast gräns och ger "a meaningful way ... to vary the amount of detail
  presented in a scene" (`clark-1976`) [läst sammanfattningen].
- Deussen m.fl.: växtsamhällen ritas med instansiering; "approximate
  instancing" ersätter liknande plantor, grupper eller organ med instanser
  av representativa objekt; "we have generated scenes with up to 100,000
  detailed plant models", ingen scen över 150 MB (`deussen-1998`,
  sammanfattningen och avsnitt 1–2; pdf-sida 1–3) [läst i fulltext,
  författarnas version].
- Décoret m.fl.: "billboard clouds", en modell förenklas till en uppsättning
  plan med textur och genomskinlighet, valda girigt under en geometrisk
  feltröskel; träd nämns som svåra för vanlig nätförenkling
  (`decoret-2003`, sammanfattningen och inledningen) [läst i fulltext,
  HAL-versionen]. Det är tekniken bakom de planerade "middle-band
  billboards" (rad 158–160).
- Losasso och Hoppe: terrängen cachas i "a set of nested regular grids
  centered about the viewer", med övergångszoner mellan nivåerna; deras
  höjdkarta över USA är 216 000 × 93 600 punkter och 40 GB, komprimerad
  hundra gånger (`losasso-2004`, s. 769) [läst i fulltext, författarens
  version]. Modellens rutor om 64 × 64 celler i flera upplösningar (rad
  50–51) är en annan lösning på samma problem.

**Täckningen (rad 149–152).** I = I₀·e^(−KF) står i Monsi och Saeki
(`monsi-1953`, översättningen i *Annals of Botany* 95, s. 553) [läst på
stället].

## 3. Ljus och luft (rad 169–242)

**Koschmieder (rad 171–181, \note).** Originalet 1924 finns inte hos
Crossref och har inte gått att nå [ej verifierat mot källan]. Det som är
belagt:
- Förnamnet Harald: Crossref-posten för "Luftlicht und Sichtweite",
  *Die Naturwissenschaften* 26 (32): 521–528, 1938, doi 10.1007/bf01774261,
  har författaren "Harald Koschmieder" [bara bibliografiskt belagd].
  "German meteorologist" är inte belagt.
- Tröskeltolkningen: "horizontal visibility (V) can be defined via
  Koschmieder Eq. (1) ... the constant (k) is equal to 3.912, which assumes
  a contrast threshold of 2 % (Koschmieder, 1924)"; observatörens tröskel
  "can vary from 2 to 5 %" (efter Appel m.fl. 1985); V = k/β_ext
  (`singh-2017`, avsnitt 3.2, s. 2089) [läst i fulltext; andra hand för
  Koschmieder]. Samma artikel återger WMO:s definition av sikt: "distance at
  which the contrast of a given object with respect to its background is
  just equal to the contrast threshold of an observer" (s. 2085) [läst i
  fulltext; andra hand för WMO].
- Att WMO:s "meteorological optical range" räknas med tröskeln 5 % (alltså
  3,0/σ i stället för 3,912/σ) är min minnesbild och inte läst [ej
  verifierat mot källan]. Kapitlets ord "meteorological visibility" för
  2 %-sikten bör kontrolleras mot WMO-No. 8 innan det trycks.
- Lee och Shang: Koschmieders modell säger att sikten är omvänt
  proportionell mot luftens utsläckning; den fungerar när ett föremål av
  vanlig storlek ses på tiotals kilometer, men inte på hundratals meter när
  föremålets vinkelstorlek är mycket större än ögats upplösning
  (`lee-2016`) [läst sammanfattningen].
- Middleton 1952, *Vision Through the Atmosphere* (`middleton-1952`)
  [bara bibliografiskt belagd; hos Internet Archive bara som lån].
- Talen: σ = 3,912/30 km = 0,1304 per km; e^(−σd) = 0,878, 0,770 och 0,521
  vid 1, 2 och 5 km; −ln 0,02 = 3,912 [egen räkning]. Kapitlets tal stämmer.

**Rayleigh och Mie (rad 182–184, \note).**
- Strutt (senare Lord Rayleigh) 1871: "When light is scattered by particles
  which are very small compared with any of the wave-lengths, the ratio of
  the amplitudes of the vibrations of the scattered and incident light
  varies inversely as the square of the wave-length, and the intensity of
  the lights themselves as the inverse fourth power" (`strutt-1871`;
  *Scientific Papers* I, s. 91) [läst i fulltext, i omtrycket 1899;
  sidnumret i *Phil. Mag.* 41: 107–120 har jag inte].
- Rayleigh 1899: frågan är om himlens ljus kan förklaras "by diffraction
  from the molecules of air themselves" eller kräver främmande partiklar;
  "even in the absence of foreign particles we should still have a blue
  sky" (`rayleigh-1899`; *Scientific Papers* IV, s. 397), och "the light
  scattered from the molecules would suffice to give us a blue sky, not so
  very greatly darker than that actually enjoyed" (s. 403) [läst i fulltext,
  i omtrycket]. Det är 1899 års artikel som bär kapitlets "from the
  molecules of the air"; 1871 talar om små partiklar.
- Nishita m.fl.: "Scattering by small particles such as air molecules is
  called Rayleigh scattering, and scattering by aerosols such as dust is
  called Mie scattering"; spridningen omvänt proportionell mot fjärde
  potensen av våglängden, "This is why the sky appears blue in the daytime";
  skalhöjder 7 994 m för luften och 1,2 km för aerosolen; aerosolen sprider
  starkt framåt (`nishita-1993`, s. 176–177) [läst i fulltext: s. 175–177;
  filen är en skanning utan textlager, läst som bild].
- "White, from haze": Hillaire ger aerosolen ett och samma tal för alla tre
  färgkanalerna (σ_ms = 3,996·10⁻⁶ per m) och talar om "colorless Mie
  scattering" (`hillaire-2020`, tabell 1 s. 15 och s. 19) [läst i fulltext].
- Mie 1908 finns hos Crossref (se listan nedan) men är inte läst.

**Förberäknade tabeller (rad 185–187).** Bruneton och Neyret: transmissionen
och markens instrålning i 2D-tabeller och spridningen i en 4D-tabell
(`bruneton-2008`, avsnitt 3; pdf-sida 4) [läst på stället]. Hillaire:
uppslagstabeller för transmission (256 × 64), himmelsvy (200 × 100 på pc),
flerspridning (32 × 32) och luftperspektiv (32 × 32 × 32)
(`hillaire-2020`, tabell 2 s. 21) [läst i fulltext]. Äldre analytiska
himmelsmodeller, om kapitlet vill ha bakgrund: Preetham m.fl.
(`preetham-1999`) [läst sammanfattningen] och Hosek och Wilkie, som
anpassar en analytisk modell till en "brute force path tracer" och rättar
Preethams kända svagheter vid solnedgång och hög grumlighet, med markens
albedo som parameter (`hosek-2012`, s. 1–3 i förhandsversionen) [läst i
fulltext].

**Hillaires tal mot `atmosfar.js` (rad 234–236, \note).** Jämförelsen som
kapitlet säger är ogjord går nu att göra [`hillaire-2020` tabell 1 och
avsnitt 4, s. 15, läst i fulltext; koden bara läst]:

| storhet | Hillaire 2020 | `atmosfar.js` | utfall |
|---|---|---|---|
| Rayleigh, spridning | 5,802; 13,558; 33,1 ·10⁻⁶ m⁻¹ | `RAY_S` 5,802e-3; 13,558e-3; 33,1e-3 km⁻¹ | lika |
| Rayleigh, skalhöjd | 8 km | `RAY_H` 8,0 | lika |
| Mie, skalhöjd | 1,2 km | `MIE_H` 1,2 | lika |
| Mie, asymmetri | "By default, g = 0.8" | `MIE_G` 0,8 | lika |
| ozon, absorption | 0,650; 1,881; 0,085 ·10⁻⁶ m⁻¹ | `OZ_A` 0,650e-3; 1,881e-3; 0,085e-3 | lika |
| planetens och toppens radie | 6 360 och 6 460 km | `RP`, `RA` 6360, 6460 | lika |
| Mie, spridning och absorption | σ_ms = 3,996, σ_ma = 4,40 (kolumnen "Absorption") | `MIE_ALB = 3.996 / 4.40` = 0,908 | **tolkningsfråga** |
| himmelstabellens storlek | 200 × 100 (pc), 96 × 50 (mobil) | 192 × 108 | avviker, utan betydelse för fysiken |

Mie-raden: läst som tabellen står är 4,40 absorption, och då vore albedot
3,996/(3,996 + 4,40) = 0,48 [egen räkning]. Koden behandlar 4,40 som
utsläckning och får 0,908. Brunetons publicerade kod
(`atmosphere/demo/demo.cc` i hans förråd på GitHub, läst 6 december) har
`kMieSingleScatteringAlbedo = 0.9`, `kMieAngstromBeta = 5.328e-3` och
`kMieScaleHeight = 1200.0`, alltså utsläckningen 5,328·10⁻³/1 200 m =
4,44·10⁻⁶ m⁻¹ och spridningen 0,9 · 4,44 = 3,996·10⁻⁶ m⁻¹ [läst i koden;
egen räkning]. Modellens 0,908 ligger alltså nära Brunetons 0,9 och långt
från tabellens bokstavliga 0,48; att Hillaires "4,40" egentligen är
utsläckningen är min slutsats, inte något artikeln säger. Brunetons topp
ligger på 6 420 km (`kTopRadius`), Hillaires på 6 460; modellen följer
Hillaire. Våglängderna 680/550/440 nm i kodens kommentar står inte i
Hillaires text [ej verifierat mot källan]. Att modellens ozonprofil är
Hillaires tält (bredd 30 km kring 25 km) har jag inte kontrollerat i koden.

**Kronskiktets fyra ytor och hotspot (rad 189–198).** Li och Strahler:
pixeln som blandning av solbelyst och skuggad krona och bakgrund; hotspot
"when illumination and viewing positions coincide" (s. 276); hotspottens
bredd i azimut bestäms av kvoten R/h (`li-1992`, s. 279) [läst på stället].
Kärnorna: Wanner, Li och Strahler härleder en approximation till Ross
strålningstransport för litet bladarealindex och två approximationer till
Li och Strahlers geometrisk-optiska modell; kärnorna beror bara på sikt-
och solgeometrin, och modellerna "are being proposed for BRDF/albedo
processing for the moderate resolution imaging spectroradiometer (MODIS)
sensor of NASA's Earth Observing System" (`wanner-1995`) [läst
sammanfattningen]. Förnamnen: "Xiaowen Li and Alan H. Strahler" står i
`li-1992` [läst].

**Albedo (rad 198–202).** Okes tabell 1.1, s. 12 [läst som bild]: jord mörk
och våt 0,05, ljus och torr 0,40; öken 0,20–0,45; gräs långt (1,0 m) 0,16,
kort (0,02 m) 0,26; grödor och tundra 0,18–0,25; fruktodlingar 0,15–0,20;
lövskog kal 0,15, lövad 0,20; barrskog 0,05–0,15; vatten 0,03–0,10 vid
liten zenitvinkel och 0,10–1,00 vid stor; snö gammal 0,40, färsk 0,95; is
0,30–0,45 (hav) och 0,20–0,40 (glaciär). Tabellens källor är Sellers 1965,
List 1966, Paterson 1969 och Monteith 1973. Om skogens mörker: "the low
albedos are probably due to greater trapping", med apelsinodlingen som
exempel: ett enda bladlager reflekterar 32 %, hela kronskiktet 15 %
(`oke-1987`, s. 146; pdf-sida 171) [läst på stället]. Oke garderar med
"probably". Se avvikelse 5 om lövskogens tal och förnamnet.

**Synligt albedo (rad 227–230, "a source for visible albedo is missing").**
Kandidat: Gao m.fl., MODIS-albedo och BRDF på klimatmodellernas rutnät
(0,05°) och deras variation inom de stora vegetationstyperna (`gao-2005`)
[läst sammanfattningen; den ger inga tal]. Artikeln är fri hos förlaget för
människor men spärrad för automatiska klienter; om den har synligt band per
vegetationstyp i en tabell har jag inte kunnat se. Luckan står kvar.

**Bladens optik (rad 202–203).** PROSPECT räknar bladets reflektans och
transmittans 400–2 500 nm ur brytningsindex, en strukturparameter N för
mesofyllet, pigmenthalten C_a+b och vattenhalten C_w (`jacquemoud-1990`,
sammanfattningen s. 75) [läst på stället]. Kapitlets "inner structure,
chlorophyll and water" stämmer.

**Solens läge (rad 213–214).** Reda och Andreas: en algoritm för solens
zenit- och azimutvinkel "in the period from the year -2000 to 6000, with
uncertainties of ±0.0003°", efter Meeus; tidigare algoritmer hade
osäkerheter över ±0,01° (`reda-2008`, s. 1; pdf-sida 6) [läst i fulltext:
inledningen]. Modellen räknar solen ur latitud och deklination och behöver
inte den noggrannheten; rapporten är en hänvisning om en sådan önskas.
Solskivans bredd: kodens `SOL_R = 0.004654` rad ger diametern 0,533° [egen
räkning].

**Skuggor (rad 214–217).** Williams: skuggor ur djupbufferten, till en
kostnad av ungefär två gånger scenens rendering per ljuskälla
(`williams-1978`) [läst sammanfattningen]. Det är förlagan till
skuggkartan för plantor och djur; terrängens skugga i modellen är i stället
en stråle mot solen. Kajiya: en integralekvation som generaliserar en rad
renderingsalgoritmer (`kajiya-1986`) [läst sammanfattningen]; behövs bara
om kapitlet vill nämna renderingsekvationen.

**Koschmiederprovet (rad 220–225).** Av kapitlets egna tal blir
avvikelserna 0,34 %, 0,13 % och 0,58 % [egen räkning]; "at most 0.7 per
cent" står i `docs/bilden.md` 12.1 och täcker också mätningen vid solhöjd
5,8° (0,525 mot 0,521, som med de avrundade talen blir 0,8 %) [egen
räkning].

## 4. Konventionerna (rad 244–304)

**Förlagan (rad 275–277).** Författarraden i `heglund-1988` är "Norman C.
Heglund and C. Richard Taylor" [läst].

**Verktygen.** Kapitlet nämner varken three.js, WebGL, tonmappningen (ACES)
eller skuggkartor vid namn; det står "a web page draws the landscape with
the graphics card" (rad 48–49). Ingen hänvisning behövs så länge texten är
så. Om verktygen ska nämnas är three.js-dokumentationen och Khronos
WebGL-specifikation webbkällor utan Crossref-post; jag har inte lagt in
dem.

**Vertikal överdrift, kartografiska konventioner.** Kapitlet säger inget om
dem. Imhof 1982 finns hos Crossref (se listan), Bertin bara som recension
och utdrag. Inga poster tillagda.

---

## Tabell: nyckel, läsnivå, sparad pdf

| nyckel | läsnivå | sparad pdf (`refs/inkommande/`) | källa till filen |
|---|---|---|---|
| prusinkiewicz-1990 | fulltext (kap. 4 och sökta ställen) | prusinkiewicz-1990.pdf | algorithmicbotany.org (författarens elektroniska utgåva) |
| reda-2008 | fulltext (inledningen) | reda-2008.pdf | osti.gov |
| strutt-1871 | fulltext | strutt-1871.pdf | Internet Archive, Cornells skanning av *Scientific Papers* I (1899), utdrag: titelblad och s. 87–103 |
| rayleigh-1899 | fulltext | rayleigh-1899.pdf | Internet Archive, Cornells skanning av *Scientific Papers* IV, utdrag: titelblad och s. 397–405 |
| singh-2017 | fulltext (inledning och avsnitt 3.2) | singh-2017.pdf | acp.copernicus.org |
| rossi-2010 | fulltext (författarmanus, XML) | — (ingen pdf via E-utilities) | NCBI efetch, PMC2822659 |
| crameri-2020 | fulltext | crameri-2020.pdf | nature.com |
| nishita-1993 | fulltext (s. 175–177, läst som bild) | nishita-1993.pdf | nishitalab.org (författarens sida) |
| hosek-2012 | fulltext (förhandsversion, s. 1–3) | hosek-2012.pdf | cgg.mff.cuni.cz (författarnas sida) |
| deussen-1998 | fulltext (författarnas version, s. 1–3) | deussen-1998.pdf | algorithmicbotany.org |
| decoret-2003 | fulltext (HAL, inledningen) | decoret-2003.pdf | inria.hal.science, inria-00510175 |
| losasso-2004 | fulltext (författarens version, s. 1–2) | losasso-2004.pdf | hhoppe.com |
| curcio-1990 | sammanfattning | — | |
| lee-2016 | sammanfattning | — | |
| gao-2005 | sammanfattning | — | |
| preetham-1999 | sammanfattning | — | |
| clark-1976 | sammanfattning | — | |
| kajiya-1986 | sammanfattning | — | |
| williams-1978 | sammanfattning | — | |
| cleveland-1984 | sammanfattning | — | |
| borland-2007 | sammanfattning | — | |
| campbell-1965 | post | — | |
| sheppard-2001 | post | — | |
| middleton-1952 | post | — | |
| *hillaire-2020* (befintlig nyckel) | fulltext | hillaire-2020.pdf | sebh.github.io (författarens sida) |
| *wanner-1995* (befintlig nyckel) | sammanfattning | — | |
| *nilson-1971* (befintlig nyckel) | post | — | |
| *koschmieder-1924* (befintlig nyckel) | ej belagd | — | |

Förbehåll om läsnivån: flera av grafikartiklarna är lästa i de delar som
bär påståendena ovan (sammanfattning, inledning, de angivna sidorna), inte
från början till slut. De står som fulltext därför att texten är läst i
filen och inte i ett sammandrag, men den som vill hänvisa till något annat
i dem får läsa det stället.

De hela volymerna av Rayleighs *Scientific Papers* (I och IV) ligger kvar i
`k25/pdf/` som `rayleigh-sp1-full.pdf` och `rayleigh-sp4-full.pdf`; bara
utdragen är kopierade till `refs/inkommande/`. Posterna `strutt-1871` och
`rayleigh-1899` avser tidskriftsartiklarna (Crossref); det jag läst är
omtrycken.

## Rättelser till befintliga poster (references.bib)

Alla fyra har `keywords = {saknas}` och saknar doi och `verifiedat`.

- `nilson-1971`: *Agricultural Meteorology* 8: 25–38, 1971, doi
  10.1016/0002-1571(71)90092-6 [Crossref 2026-12-06]. Crossref har bara
  initialen "T."; förnamnet Tiit är inte belagt.
- `wanner-1995`: *Journal of Geophysical Research: Atmospheres* 100 (D10):
  21077–21089, 1995, doi 10.1029/95JD02371 [Crossref].
- `hillaire-2020`: Hillaire, Sébastien. *Computer Graphics Forum* 39 (4):
  13–22, 2020, doi 10.1111/cgf.14050 [Crossref]. Pdf finns nu.
- `koschmieder-1924`: finns inte hos Crossref. Posten har s. 33–53;
  `refs/README.md` har 33–53 och 171–181; Singh m.fl. 2017 skriver
  "Beiträge zur Physik der freien Atmosphäre, Meteorol. Z., 12, 33–55,
  1924". Sidorna är alltså inte belagda [ej verifierat mot källan].

## Kapitlets \note{...}

| rad | not | läge |
|---|---|---|
| 107–108 | source needed: visual acuity of the eye | **Delvis.** `curcio-1990` (tapptätheten, sammanfattning) och `rossi-2010` (upplösningen följer tappmosaiken vid fixationspunkten, fulltext) bär mekanismen; talet "en bågminut" står inte i någon läst text. `campbell-1965` gick inte att hämta. |
| 122–123 | Nilson 1971 not in refs; check | **Posten belagd, texten inte.** Crossref bekräftar uppgifterna; artikeln är stängd. Meningen om Li och Strahler stöds inte av `li-1992` (avvikelse 1). |
| 179–180 | Koschmieder not in refs; the threshold interpretation needs a source | **Tröskeln går att stänga** med `singh-2017` s. 2089 (3,912 förutsätter tröskeln 2 %). Originalet är inte nått. |
| 183–184 | source needed: Rayleigh and Mie scattering | **Går att stänga.** `strutt-1871` (λ⁻⁴), `rayleigh-1899` (luftens molekyler räcker), `nishita-1993` (Rayleigh för molekyler, Mie för aerosol). |
| 197–198 | Wanner 1995 not in refs | **Posten belagd, sammanfattningen läst;** pdf:en spärrad (Wiley, 403). |
| 236 | Hillaire 2020 not in refs | **Går att stänga.** Pdf hämtad; talen jämförda med `atmosfar.js` (tabellen ovan): lika, utom tolkningen av aerosolens absorption. |
| 289–291 | klockan: motiveringen i koden är inaktuell | Ingen källfråga; ett beslut för författaren. Oförändrat. |
| 297–299 | skärmbilderna, fotoläge | Ingen källfråga. Oförändrat. |

## Ställen där kapitlets text säger något källorna inte stöder

1. **Rad 121–125**, "The probability of a gap ... was worked out by Tiit
   Nilson in 1971, and Xiaowen Li and Alan Strahler built it into their
   model of discrete crowns". `li-1992` citerar inte Nilson 1971. Nilson
   förekommer där bara som Nilson och Kuusk 1989 och Nilson och Peterson
   1991, i uppräkningen av tvåströmslösningar för sammanhängande bestånd.
   Li och Strahlers andel solbelyst mark kommer ur den booleska modellen
   (Serra; Strahler och Jupp). Nilson 1971 är dessutom oläst; vad den
   "worked out" vilar på titeln.
2. **Rad 27–31**, "optical models of the canopy translate that into leaf
   area and cover; the albedo products of NASA's MODIS instruments are
   built in this way \parencite{lucht-2000}". `lucht-2000` beskriver hur
   reflektanser ur flera vinklar anpassas till en kärnbaserad BRDF-modell
   och integreras till albedo. Den räknar inte fram bladyta eller täckning.
   Hänvisningen bär albedot och vinkelberoendet, inte översättningen till
   bladyta.
3. **Rad 59–63**, "about nine times the typical value in Ian Wright's
   survey" och "Wright's 20 square metres per kilogram". `wright-2004` ger
   spannet LMA 14–1 500 g/m², alltså 0,67–71 m²/kg; ett typiskt värde på
   20 m²/kg har jag inte funnit i huvudtexten. 20 m²/kg är modellens val
   inom Wrights spann. Det källan bär är starkare än "nio gånger":
   182 m²/kg ligger utanför hela datamängden, 2,6 gånger över dess högsta
   värde [egen räkning].
4. **Rad 171–180**, Koschmieder. Att han 1924 "showed that the contrast
   between a dark object and the sky behind it falls off exponentially" är
   inte kontrollerat mot originalet; `singh-2017` och `lee-2016` säger bara
   att sikten är omvänt proportionell mot utsläckningen och att 3,912
   förutsätter tröskeln 2 %. "German meteorologist" är inte belagt.
   "Meteorological visibility" som namn på 2 %-sikten är inte belagt; WMO:s
   definition, som Singh återger, talar om observatörens kontrasttröskel
   utan tal, och Singh anger att tröskeln varierar mellan 2 och 5 %.
5. **Rad 199–202**, "Tim Oke's table gives ... 0.15–0.20 for deciduous".
   Tabellen har två tal, inte ett spann: 0,15 för kal lövskog och 0,20 för
   lövad. Övriga tal stämmer. Boken har "T. R. Oke"; "Tim" står inte i den.
   Orsaken ("a canopy traps light in its own shadows and gaps") har Oke med
   garderingen "probably due to greater trapping" (s. 146).
6. **Rad 106–107**, "The eye resolves about one minute of arc". Inget läst
   belägg för talet (se avsnitt 2 ovan).
7. **Rad 234–236**, "The constants of the air were written from memory of
   published code and not checked against the paper". Inaktuellt efter det
   här passet: talen stämmer med Hillaires tabell 1, med förbehållet om
   aerosolens absorption (4,40 står i absorptionskolumnen; modellens kod
   och Brunetons kod behandlar talet som utsläckning). Påståendet rör
   modellen; `atmosfar.js` rad 12–14 och `docs/bilden.md` 12.1 säger samma
   sak och är inte ändrade.
8. **Rad 222–223**, "at most 0.7 per cent off". Med de tre talparen i
   texten blir det högst 0,6 %; 0,7 hör till den andra solhöjden i
   `docs/bilden.md`. Ingen saklig skillnad.
9. **Rad 275–277**, "Norman Heglund and Richard Taylor". Källan har
   "Norman C. Heglund and C. Richard Taylor".

## Påståenden jag inte lyckades belägga

- Förnamnet **Tiit** (Nilson): Crossref har "T." i båda de poster jag såg.
- **"German meteorologist"** om Koschmieder; förnamnet Harald är belagt.
- **"Tim"** Oke.
- Ögats upplösning **en bågminut** som tal.
- Vad **Nilson 1971** innehåller utöver titeln.
- **Koschmieder 1924**: innehåll och sidnummer.
- Att **WMO** räknar sin optiska siktvidd med 5 %.
- Rad 157–158, gräsplantans schema hos **Wikimedia Commons**: inte
  kontrollerat (ingen bibliografisk källa; underlaget anger Kelvinsong).
- Rad 182–185, att fjärran skog blir **blågrå** och fält **bleka**: följer
  av spridningen men står inte så i någon läst källa.
- Rad 192–196, att skuggorna göms **"behind what casts them"** med solen i
  ryggen och att motljus ger **"dark silhouettes with bright rims"**:
  hotspotten stöds av `li-1992`; motljusets ljusa kanter står inte där.
- Leonardo om luftperspektivet: ingen sekundärkälla sökt; kapitlet nämner
  honom inte.

## Arbeten belagda mot Crossref utan post i kap25.bib

| arbete | doi |
|---|---|
| Strutt 1871, andra delen (appendix), *Phil. Mag.* 41: 274–279 | 10.1080/14786447108640479 |
| Koschmieder H. 1938. Luftlicht und Sichtweite. *Naturwissenschaften* 26: 521–528 | 10.1007/bf01774261 |
| Horvath H. 1971. On the applicability of the Koschmieder visibility formula. *Atmos. Environ.* 5: 177–184 | 10.1016/0004-6981(71)90081-3 |
| Horvath H. 1981. Atmospheric visibility. *Atmos. Environ.* 15: 1785–1796 | 10.1016/0004-6981(81)90214-6 |
| Mie G. 1908. Beiträge zur Optik trüber Medien. *Ann. Phys.* 330: 377–445 | 10.1002/andp.19083300302 |
| Bucholtz A. 1995. Rayleigh-scattering calculations for the terrestrial atmosphere. *Appl. Opt.* 34: 2765 | 10.1364/ao.34.002765 |
| Bohren & Fraser 1985. Colors of the sky. *Phys. Teach.* 23: 267–272 | 10.1119/1.2341808 |
| Zhang m.fl. 2022, medelsikt, *Atmos. Meas. Tech.* 15: 7259–7264 (läst; ger tröskeln bara som ε) | 10.5194/amt-15-7259-2022 |
| Schaaf m.fl. 2002. First operational BRDF, albedo nadir reflectance products from MODIS. *Remote Sens. Environ.* 83: 135–148 | 10.1016/s0034-4257(02)00091-3 |
| Gates m.fl. 1965. Spectral properties of plants. *Appl. Opt.* 4: 11 | 10.1364/ao.4.000011 |
| Michalsky 1988. *Solar Energy* 40: 227–235 | 10.1016/0038-092x(88)90045-x |
| Reda & Andreas 2004. *Solar Energy* 76: 577–589 (tidskriftsversionen; rättelse 2007, 81: 838) | 10.1016/j.solener.2003.12.003 |
| Cook & Torrance 1982. *ACM Trans. Graph.* 1: 7–24 | 10.1145/357290.357293 |
| Reinhard m.fl. 2002. Photographic tone reproduction. SIGGRAPH 2002: 267–276 | 10.1145/566570.566575 |
| Weber & Penn 1995. SIGGRAPH 95: 119–128 | 10.1145/218380.218427 |
| Lindstrom m.fl. 1996. SIGGRAPH 96: 109–118 | 10.1145/237170.237217 |
| Boulanger m.fl. 2009. *IEEE CG&A* 29 (1): 32–41 | 10.1109/mcg.2009.14 |
| Ware 1988. *IEEE CG&A* 8 (5): 41–49 | 10.1109/38.7760 |
| Harrower & Brewer 2003. *Cartogr. J.* 40: 27–37 | 10.1179/000870403235002042 |
| Cleveland & McGill 1985. *Science* 229: 828–833 | 10.1126/science.229.4716.828 |
| Lange 2001. *Landsc. Urban Plan.* 54: 163–182 | 10.1016/s0169-2046(01)00134-7 |
| Daniel & Meitner 2001. *J. Environ. Psychol.* 21: 61–72 | 10.1006/jevp.2000.0182 |
| Imhof 1982. *Cartographic Relief Presentation* (de Gruyter) | 10.1515/9783110844016 |
| Rossi m.fl. 2008, tappmosaiken och synskärpan, *J. Vision* 8 (17): 20 | 10.1167/8.17.20 |

Inte funna hos Crossref som egna verk: Koschmieder 1924; McCormick, DeFanti
och Brown 1987 (bara en notis med samma titel i *IEEE CG&A* 7: 69, doi
10.1109/mcg.1987.276849, och DeFanti m.fl. 1989 i *Computer* 22: 12–16);
Tukey 1977 (bara recensioner); Bertin (recensioner och ett utdrag); Luebke
m.fl. 2003 (bara kapitelposter). Inte sökta: Tufte 1990, Burley 2012,
WebGL-specifikationen, Pharr m.fl.

## Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten; inget kringgående har gjorts.

| verk | länk | vad som hände |
|---|---|---|
| gao-2005 | https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2004JD005190 (fri hos förlaget enligt OpenAlex); kopia hos ETH: https://doi.org/10.3929/ethz-c-000083305 | Wiley 403 (botkontroll); ETH svarade 500 |
| campbell-1965 | https://pmc.ncbi.nlm.nih.gov/articles/PMC1357668/ | Europe PMC 403; PMC gav en botkontrollsida i stället för filen |
| rossi-2010 (pdf) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2822659/ | texten läst via E-utilities; pdf:en inte försökt |
| clark-1976 | https://dl.acm.org/doi/10.1145/360349.360354 (fri enligt OpenAlex) | ACM 403 (botkontroll) |
| kajiya-1986; Cook & Torrance 1982; Weber & Penn 1995 | https://dl.acm.org/doi/10.1145/15886.15902, https://dl.acm.org/doi/10.1145/357290.357293, https://dl.acm.org/doi/10.1145/218380.218427 (fria enligt OpenAlex) | samma värd som ovan, inte försökta efter spärren |

Inte fria, eller oklart: `wanner-1995` (Wiley 403; stängd enligt OpenAlex),
`lee-2016` (AMS 403; stängd enligt OpenAlex), `nilson-1971` (Elsevier,
stängd), `middleton-1952` (Internet Archive bara som lån), `preetham-1999`
(den prövade författaradressen gav 404), WMO-No. 8 (bibliotekssidan gav
bara ett skal utan fil).
