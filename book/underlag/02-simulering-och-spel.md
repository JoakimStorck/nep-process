# 02 Simulering är inte ett spel — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Spel och simuleringar delar teknik — rutnät, tidssteg, fysikmotorer,
procedurell terräng, kameror — men de svarar på olika frågor. Ett spel ska
upplevas; en simulering ska stämma. Läsaren ska förstå de fyra skillnader som
styr nep-process (bevarande, inga spawnregler, fast tid, bilden som
instrument) och var de två ändå möts.

---

## 2.1 Spelets värld är till för spelaren

**I allmänhet.**

- Ett spels värld finns för att upplevas. Det som inte syns behöver inte
  räknas: spel simulerar ofta bara kring spelaren och fryser, förenklar
  eller tar bort det som är utom synhåll ("simulation LOD", despawn utanför
  kameran). [allmän kunskap — källa behövs; förslag: Gregory J (2018),
  *Game Engine Architecture*, 3:e uppl., CRC Press.]
- Svårighet och dramaturgi styrs aktivt: en "AI-regissör" kan sätta in
  fiender efter spelarens tillstånd (Valves *Left 4 Dead*, 2008), och
  "rubber banding" i bilspel låter de efterliggande komma ikapp. [allmän
  kunskap — källa behövs; förslag: Booth M (2009), "The AI Systems of Left 4
  Dead", föredrag vid AIIDE 2009.]
- I spel som *SimCity* och *SimEarth* är simuleringen själva spelet, men den
  är fortfarande avvägd för att vara läsbar och spelbar snarare än korrekt.
  [allmän kunskap — källa behövs; förslag: Wright W, intervjuer; för
  översikt Gregory 2018 eller kapitel 11.]

**I modellen.**

- **Världen räknas lika överallt, oavsett om någon tittar.** Hela regionen
  stegas varje tick; kameran påverkar inget i simuleringen.
- **Viewern får aldrig bromsa simuleringen** (`viewer_server.py`,
  modulens docstring): bildrutan läggs i ett fack och packas i en egen tråd,
  en gång oavsett antalet tittare och inte alls om ingen tittar; en långsam
  klient hoppar över bildrutor. "En gammal bild är värdelös, en tappad bild
  är gratis." *Byggt* (0299, 0304).
- **Bilden ändrar inte banan.** Stillbildsritaren `platsbild.py` "läser
  simuleringen men skriver inget i den: banan är bitidentisk med och utan
  bilden" (`docs/bilden.md` 1). Samma krav gäller instrumentpatchar i
  allmänhet (CLAUDE.md, princip 4).
- **Ingen dramaturgi.** Det finns inga regler som håller liv i en
  population för att den ska vara intressant. Scenariot `oppen6` beskrivs
  uttryckligen som "inte ekologiskt" (`docs/scenariers-anatomi.md` 3): det är
  rökprovet, och beståndet får gå ned.

**Friheter.** Klientens dygnsklocka (`web/js/main.js`, `klocka: 10.0`,
"soltid; konvention") och kamerans placering i djurets öga (0415) är
konventioner för betraktaren, inte modell.

---

## 2.2 Bevarande i stället för budget

**I allmänhet.**

- Spelekonomier byggs med "kranar och avlopp" (faucets and sinks): resurser
  skapas ur ingenting (en malmåder som fylls på, belöningar) och förstörs
  (avgifter, slitage), och designern justerar flödena tills ekonomin känns
  rätt. [allmän kunskap — källa behövs; förslag: Castronova E (2005),
  *Synthetic Worlds*, University of Chicago Press.]
- Fysikaliska simuleringar bygger i stället på bevarandelagar: massa,
  energi och rörelsemängd ändras bara genom flöden över gränser eller genom
  uttryckliga källor och sänkor. Numeriskt ger det *konservativa scheman*,
  där varje flöde dras från en cell och läggs till grannen i samma steg, så
  att summan bevaras exakt bortsett från avrundning (finita volymmetoden).
  [allmän kunskap — källa behövs; förslag: LeVeque RJ (2002), *Finite Volume
  Methods for Hyperbolic Problems*, Cambridge UP; Patankar SV (1980),
  *Numerical Heat Transfer and Fluid Flow*, Hemisphere.]
- I klimatmodeller var bristande bevarande länge ett känt problem
  ("flux correction"), och långa integrationer kräver scheman som inte
  läcker. [allmän kunskap — källa behövs; förslag: Arakawa A (1966),
  "Computational design for long-term numerical integration of the
  equations of fluid motion", *J. Comput. Phys.* 1: 119–143.]

**I modellen.**

- **Tvåstegsmetoden** är manifestets regel: "Flöden beräknas från föregående
  tillstånd och appliceras simultant som nettoförändringar"
  (`README.md`, Tekniska riktlinjer). Näringens diffusion tas över grannarna i
  regionen så att "varje par bidrar lika och motsatt, och massan bevaras
  exakt (2·10⁻¹⁶ efter 2 000 pass)" (`docs/varldens-skala.md` 5.3 punkt 5,
  0332).
- **Vilka storheter som bevaras, och varför inte alla:**
  - *Näringen (kvävet)* är sluten och prövas som invariant
    (`invariants.check_nutrient_balance`): fri näring + flora + fauna +
    förna + kadaver + det som är på väg = tillfört − förlorat. Den externa
    tillförseln är fysisk: vittring och kväve ur luften
    (`World.nutrient_input_pass`).
  - *Vattnet* är slutet över en absorberande rand
    (`check_water_balance`, tolerans 1e-9): markvatten och sjömagasin;
    vattnet i fårorna är i transit eftersom hydro löses till jämvikt. Ett år
    i `oppen6` sluter på 2,3·10⁻¹⁶ (logg 0417).
  - *Massan* kan inte slutas: floran bygger sin vävnad ur luftens kol och
    djuren andas ut sitt (`check_nutrient_balance`, docstring). Kolet är
    alltså ett öppet flöde, kvävet ett kretslopp.
  - *Energin* bokförs per djur i kroppens egen ledger (`Body`,
    `ledger_steps`, `ledger_bad_steps`, `agent.py`), med toleransen 1e-8
    absolut och 1e-12 relativt.
- **Inget försvinner i en glipa.** Frön som inte etablerar sig "blir detritus
  i sin målcell — fröregn föder marken" (`population.py`, spridningens
  docstring). Ett djur som lämnar regionen tar sitt kväve med sig och
  bokförs (`World._nutrient_utvandrat`); en invandrare bokförs som tillfört
  (`_nutrient_invandrat`).
- **Floran har ingen energi i strikt mening:** `store.energy` är för floran
  härledd diagnostik, inte tillstånd (CLAUDE.md).

**Förankring.** Toleranserna är satta efter lagringstypen, inte efter
modellen: näringens 1e-6 relativt därför att förnafälten är float32
(`check_nutrient_balance`, docstring), vattnets 1e-9 därför att balansen är
"exakt av strukturella skäl" (`check_water_balance`).

**Vägval.** Invariantsvitens modul säger fortfarande att total massa inte
prövas "förrän näringskretsloppet är på plats" (`invariants.py`, modulens
docstring); kretsloppet kom sedan och prövas. Se luckorna i rapporten.

> **Formler för referens.**
> ★ Balansen för en bevarad storhet: lager nu − lager vid start =
> tillfört − förlorat (för vattnet i mm·celler, för näringen i kg).

---

## 2.3 Ingenting uppstår ur tomma intet

**I allmänhet.**

- Spel använder *spawnregler*: fiender, djur och resurser sätts in där och
  när spelet behöver dem, ofta precis utanför kameran, och tas bort när de
  inte syns. [allmän kunskap — källa behövs; förslag: Gregory 2018;
  Nystrom R (2014), *Game Programming Patterns*, Genever Benning.]
- I ekologiska modeller är motsvarigheten invandring, och den behandlas som
  ett randvillkor: ett flöde av individer över gränsen, ofta med en egen
  källpopulation (källa–sänka, metapopulation). [allmän kunskap — källa
  behövs; förslag: Hanski I (1999), *Metapopulation Ecology*, Oxford UP;
  Pulliam HR (1988), "Sources, sinks, and population regulation", *Am. Nat.*
  132: 652–661.]
- Flödet av slumpvandrare över en linje följer av kinetisk gasteori:
  flödet per längdenhet är tätheten gånger medelfarten delat med π i två
  dimensioner. [allmän kunskap — källa behövs; förslag: Berg HC (1993),
  *Random Walks in Biology*, Princeton UP.]

**I modellen.**

- **Inga spawnregler.** Grundarna sätts in en gång (`fauna.insatts_vid`,
  `start` eller `jamvikt`), floran sås en gång ur jämviktsmodellen
  (`flora.sadd: jamvikt`, 0272, 0340). Därefter uppstår plantor bara ur frön
  och djur bara ur födslar och invandring. En sökning efter återsådd eller
  minimigränser i `population.py` ger inget.
- **Invandringen är ett flöde ur en population, inte en påfyllning**
  (`docs/varldens-skala.md` 5.3 punkt 5, *Beslutat* 4 december, *Byggt* 0371,
  `Population._step_invandring`):
  - omlandets randband har en yta (omkretsen gånger spridningssträckan,
    omkring 300 m) och en egen täthet;
  - randen är sluten: varje utvandrare läggs till bandet, varje invandrare
    tas ur det;
  - bandets täthet dras med en månads tidskonstant mot landskapets, ett
    årsmedel av regionens och bandets;
  - inflödet är `J = ρ_ute · d̄ / π` per längdenhet och tick, och hela randen
    får ett Poissonfördelat antal;
  - invandraren är en ny individ med nytt id, mallad på en levande individ i
    regionen, med muterad arvsmassa och kursen cosinusfördelad kring randens
    inåtnormal;
  - sedan 0390 kommer flockar in tillsammans.
- **Utvandrare dör inte.** Ett djur som går ut över randen "lämnar modellen
  och bokförs, men det dör inte" (5.3).
- **Spegeln för det som saknar identitet.** Frön och rotanspråk som når ut
  över randen speglas tillbaka, eftersom ett frö "inte har någon identitet
  förrän det landat" (5.3 punkt 5).

**Förankring.** Formeln för flödet över en linje; `w = √(4·D·τ)` för
bandets bredd. Mätt 4 december: djuren står 3,6 gånger tätare än medel inom
20 m från randen, och med tätheten vid randlinjen stämmer formeln med det
uppmätta utflödet (5.3).

**Friheter.** Bandets tidskonstant (en månad) och landskapets (tolv månader)
är valda, inte härledda (5.3). Antagandet att landskapet liknar regionen
"brister när regionen inte gör det: en fattig region får för lite
påfyllning".

**Vägval.** Den första invandringen (0336) var en spegelbild av utvandrarna.
Invandrarna studsade tillbaka (i `oppen6` gick 1 472 av 1 550 ut igen, med en
tick i median), och utbytet var mest samma djur fram och tillbaka. Det ledde
till randbandet med eget tillstånd (0371). En hård rand, en vägg, görs inte
(`docs/varldens-skala.md` 8).

> **Formler för referens.**
> ★ Inflödet över randen: `J = ρ · d̄ / π` individer per längdenhet och
> tick (ρ bandets täthet, d̄ medelförflyttningen per tick).
> Bandets bredd: `w = √(4 D τ)`, `D = ⟨d²⟩ / (4 dt)`.

---

## 2.4 Fast tid och bildrutans tid

**I allmänhet.**

- Spel ritar i bildrutans takt, som varierar. Fysik med variabelt tidssteg
  blir instabil och beror på maskinens fart; standardlösningen är ett fast
  fysiksteg med en ackumulator, och bilden interpoleras mellan två
  fysiktillstånd. [allmän kunskap — källa behövs; förslag: Fiedler G, "Fix
  Your Timestep!", bloggen *Gaffer on Games* (omkring 2004); Nystrom 2014,
  kapitlet "Game Loop".]
- Fysikmotorer för spel prioriterar stabilitet och fart framför
  noggrannhet: symplektisk Euler, impulsbaserade lösare med ett fast antal
  iterationer. [allmän kunskap — källa behövs; förslag: Millington I (2007),
  *Game Physics Engine Development*, Morgan Kaufmann; Catto E (2006), "Fast
  and simple physics using sequential impulses", GDC.]
- I vetenskaplig simulering bestäms tidssteget av processernas
  tidsskalor och av stabilitetsvillkor (CFL-villkoret för explicita scheman),
  inte av bildskärmen. [allmän kunskap — källa behövs; förslag: Courant R,
  Friedrichs K, Lewy H (1928), "Über die partiellen Differenzengleichungen
  der mathematischen Physik", *Math. Ann.* 100: 32–74.] Kapitel 3 går
  djupare.

**I modellen.**

- **Ticken har fast längd i modellens tid:** en timme
  (`world.TIMME = DYGN / 24`, 0398), satt i scenariot (`varld.dt`).
  Väggklockan påverkar den aldrig.
- **Bildrutans tid är väggklocka.** "Kadensen är väggklocka, inte tick.
  Simuleringen kan gå tusen tick i sekunden utan att någon behöver rita
  tusen bilder" (`viewer_server.py`).
- **Pausen sker mellan tick, aldrig i en tick**
  (`run_headless.py`, `server.wait_while_paused()` före `pop.step()`), och
  den pausade tiden räknas bort ur tidtagningen.
- **Simuleringen är inte realtid.** I `oppen6-256` tar ett simulerat dygn
  omkring 0,3 s (`docs/varldens-skala.md` 2.5), alltså går världen omkring
  300 000 gånger snabbare än verkligheten; florans veckopass ger toppar på
  370 ms, som syns "som ett hack" i realtidsbilden (2.3, T5).
- **Takterna** (kapitel 3): djuren varje tick, världen varje dygn, floran
  varje vecka. Bilden visar floran som den stod vid senaste veckopasset.

**Friheter.** Klienten ritar solen efter en egen klocka (`web/js/main.js`)
och interpolerar inte mellan ticken; djurens gångcykel i bilden är
konvention (`docs/bilden.md` 13).

---

## 2.5 Bilden som mätinstrument

**I allmänhet.**

- Visualisering i vetenskap är ett analysverktyg: ögat ser avvikelser i
  form och proportion som sammanfattande statistik döljer (Anscombes
  kvartett är standardexemplet). [allmän kunskap — källa behövs; förslag:
  Anscombe FJ (1973), "Graphs in statistical analysis", *Am. Stat.* 27:
  17–21; Tufte ER (1983), *The Visual Display of Quantitative Information*,
  Graphics Press.]
- Spelgrafik är i stället optimerad för intryck: effekter, färgsättning och
  detaljer som inte motsvarar något i spelets tillstånd.
- Fjärrsyn och vegetationsoptik har fysikaliska modeller för hur ett bestånd
  ser ut uppifrån (geometrisk-optiska modeller). [I `refs/`: `li-1992`, Li &
  Strahler 1992.]

**I modellen** (`docs/bilden.md` 1–2, 14–15, *Beslutat* och delvis *Byggt*):

- **"Bilden är ett mätinstrument."** "Tabellerna säger hur mycket som står i
  en cell; bilden säger om det ser ut som en flora" (1). Den fångar fel i
  proportionerna — höjd mot bredd, bladyta mot massa — som "gömmer sig i en
  medelvärdesrad".
- **Bara modellens storheter, och konventionerna utskrivna** (2): varje sak
  som ritas är antingen en storhet i modellen (terrängens höjd, plantans
  höjd ur skottets mekanik, antalet skott, bladytan) eller en uttalad
  konvention (djurets kroppsform, dis, sikten 30 km). HUD:en räknar upp de
  konventioner som ritas just nu (`web/js/main.js`, `state.konventioner`).
- **Vind i gräset ritas inte**, eftersom modellen räknar med en fast vind på
  2 m/s (9.8, 15).
- **Instrumentet** (14): klick på en planta eller ett djur visar dess tal;
  draperade fält; markörer över djuren (0366), skymda av terrängen (0414);
  kameran i ett djurs ögon (0415).
- **Bilden prövar sig själv:** självtestet visar att varje array avkodas till
  samma byte som servern packade (`web/js/main.js`), och luftperspektivet
  prövas mot Koschmieders lag med svarta tavlor på 1 och 2 km
  (`web/js/prov.js`).
- **Ett fall där bilden hittade ett modellfel:** plantan hade en cell men
  ingen plats i den, och bilden strödde ut den i en skiva som nådde in i
  grannens cell. Det ledde till att platsen blev modellens (0416) och sedan
  till att fröet står där det landade (0417), vilket ändrade dynamiken:
  plantorna blev 1,8 % fler (KRONIKA 0417).

**Förankring.** Li & Strahler 1992 (`refs/li-1992.pdf`, ekv. 3) för
kronskiktets fyra komponenter; Koschmieders lag (σ = 3,912/V) i
`web/js/prov.js`; Heglund 1988 för stegfrekvensen i gångcykeln
(`docs/bilden.md` 13.2).

**Friheter.** Tabellen i `docs/bilden.md` 2 och 15. Klonernas och skottens
utströdning ur id; plantans form ur ett formbibliotek; impostorer på
mellanavstånd.

---

## 2.6 Där simulering och spel möts

**I allmänhet.**

- **Procedurell generering.** Spel bygger terräng ur brus och ett frö, så att
  samma frö alltid ger samma värld (*Minecraft*, *No Man's Sky*); tekniken
  går tillbaka på Perlins brus och fraktal spektralsyntes. [allmän kunskap —
  källa behövs; förslag: Perlin K (1985), "An image synthesizer", *SIGGRAPH
  Comput. Graph.* 19(3): 287–296; Ebert DS m.fl. (2003), *Texturing and
  Modeling: A Procedural Approach*, 3:e uppl.; Shaker N, Togelius J, Nelson
  MJ (2016), *Procedural Content Generation in Games*, Springer.]
- **Determinism.** Strategispel med "lockstep" skickar bara spelarnas
  kommandon över nätet och kräver att varje maskin räknar bit för bit samma
  sak. [allmän kunskap — källa behövs; förslag: Bettner P & Terrano M
  (2001), "1500 Archers on a 28.8: Network Programming in Age of Empires and
  Beyond", GDC.] Samma krav som modellens bitidentiska bana (kapitel 5).
- **Dataorienterad design och entity-component-system** kommer från
  spelmotorerna (kapitel 4). [allmän kunskap — källa behövs; förslag: Acton
  M (2014), "Data-Oriented Design and C++", CppCon; Nystrom 2014, kapitlet
  "Data Locality".]
- **Detaljnivåer, impostorer och strömmade rutor** är spelmotorernas sätt
  att rita stora världar.

**I modellen.**

- **Terrängen är procedurell:** spektralsyntes över kontinuerliga
  koordinater med Hurstexponent och knäck i spektret (`terrain.py`,
  `docs/geologin-och-vattnet.md` 2). "Ett frö är en planet" (`docs/varldens-skala.md`
  5.4): `terrang.seed: 1` i scenariot bestämmer klotet. Skillnaden mot ett
  spel: spektrets lutning och relief är anpassade mot verkliga höjdmodeller
  (`refs/perron-2008.pdf`, `amante-2009.pdf`; `rapporter/2026-12-03-topografins-statistik.md`).
- **Klienten är spelteknik:** three.js och WebGL2 i webbläsaren, tre band
  (nära 0–300 m, mellan 300 m – 1,5 km med impostorer, fjärran som
  kronskikt), rutor i flera upplösningar, kameran i förstaperson
  (`docs/bilden.md` 9.6, 10).
- **Lockstepens krav** finns i projektet som bitprovet (kapitel 5).
- **Kameran i djurets öga** (0415): ögonhöjden följer kroppens massa (0,2 m
  för ett djur under ett kilo), synfältet ±150°.

**Friheter.** Ljudet (*Beslutat*, form *Förslag*): kontaktropen spelas som
ett "högfrekvent klickande eller surrande", med klang och tidpunkt som
konvention men nivå och riktning ur modellens akustik (`docs/bilden.md` 14).

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 2.1 | Spelets loop mot simuleringens: fast fysiksteg med ackumulator och interpolerad bild, mot fasta tick och en server som publicerar senaste rutan | schema | `viewer_server.py` (docstring), `run_headless.py` `_run_loop` | måste ritas |
| 2.2 | Kranar och avlopp mot bevarande: en spelekonomi bredvid näringens kretslopp med konton (vittring, luft, urlakning, rand) | schema/sankey | `invariants.nutrient_balance` (fälten `added`, `lost_dissolved`, `lost_sediment`, `lost_mineral`, `ut_rand`) | går att göra ur en körning |
| 2.3 | Randen som flöde: regionen, randbandet, in- och utflöde, och tätheten mot avståndet till randen (3,6 gånger nära randen) | schema + diagram | `docs/varldens-skala.md` 5.3; `runs/randen/randen.py` | går att göra |
| 2.4 | Invandrare som studsar: andel som gått ut igen efter 1 och 10 tick, spegel (0336) mot randband (0371) | diagram | 5.3 ("53 % / 79 %" mot "15 % / 76 %") | går att göra ur talen |
| 2.5 | Bilden med konventionstexten: en skärmbild med HUD och konventionslistan | bild | `runs/bild3d/` | finns |
| 2.6 | Plantan i fel cell: skivan före 0416 mot sexhörningen efter | bild | `runs/bild3d/p0416/ovanifran.png` | delvis finns (efter); före måste tas fram |

## Ännu inte i modellen

- Omlandets egen biologi; i dag är landskapets täthet ett glidande medel av
  regionen och bandet (`docs/varldens-skala.md` 5.3, 6).
- Konton för vatten och näring i omlandet (6.5 steg 2).
- Interpolation mellan tick i bilden, och väder och vind i bilden.

## Källor i kapitlet

- Från `refs/`: `li-1992`, `perron-2008`, `amante-2009`, `heglund-1988`.
- Saknas och behövs (allmän kunskap): Gregory 2018; Nystrom 2014; Fiedler
  (Gaffer on Games); Millington 2007; Catto 2006; Castronova 2005; LeVeque
  2002; Patankar 1980; Arakawa 1966; Courant, Friedrichs & Lewy 1928; Booth
  2009; Bettner & Terrano 2001; Perlin 1985; Ebert m.fl. 2003; Shaker m.fl.
  2016; Anscombe 1973; Tufte 1983; Hanski 1999; Pulliam 1988; Berg 1993;
  Acton 2014.
