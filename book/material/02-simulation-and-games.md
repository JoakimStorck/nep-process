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


---

# Kapitel 2 (A Simulation Is Not a Game) — källpass 6 december 2026

Kapitlet: `book/chapters/02-simulation-and-games.tex` (219 rader, läget 0425).
Radnummer avser den filen som den stod vid passet. Arbetsfiler:
`/home/joc/.claude/jobs/67be954b/tmp/k02/` (`dl/` hämtat, `txt/` text, `ocr/`
OCR av Courant 1928, `cr/` Crossref-svar). Klientnamn vid alla hämtningar:
`kallpass/1.0 (bibliographic check)`.

Läsnivåer: **fulltext** = jag har själv läst texten på de ställen som anges
(inte nödvändigtvis hela verket); **sammanfattning** = bara abstract;
**post** = bara bibliografiskt belagd.

Kapitlet citerar 17 nycklar (kontrollerat mot .tex): amante-2009,
anscombe-1973, arakawa-1966, bettner-2001, booth-2009, courant-1928,
ebert-2003, fiedler-2004, gregory-2018, hanski-1999, leveque-2002,
nystrom-2014, patankar-1980, perlin-1985, perron-2008, pulliam-1988,
tufte-1983. Listan i uppdraget stämmer med filen.

---

## 1. Redan citerade källor, ställe för ställe

### booth-2009 — Booth, "The AI Systems of Left 4 Dead" (bilder, 95 s.)
Läsnivå nu: **fulltext** (bildspelet, alla textbärande sidor genomsökta; s. 1–3,
51–62, 74–80, 88–95 lästa). Fil: `refs/inkommande/booth-2009.pdf` (fanns redan;
titelsidan "The AI Systems of Left 4 Dead / Michael Booth, Valve" — samma verk).

| rad | kapitlets påstående | dom | källans ordalydelse |
|---|---|---|---|
| 23 | "In Valve's *Left 4 Dead*" | STÄMMER | s. 1: "The AI Systems of Left 4 Dead / Michael Booth, Valve" |
| 23 | "of 2008" | GÅR INTE ATT FINNA i bilderna | Inget årtal för spelet i bildspelet. Belagt i stället i Valves eget pressmeddelande 21 november 2008 (valve-2008, se 2.1). |
| 23–24 | "an ``AI director''" | STÄMMER (källan skriver "AI Director" med versal) | s. 55: "Part of the collection of systems called the “AI Director”"; s. 79: "Another key system of the “AI Director”" |
| 24 | "sends in enemies according to how the players are faring" | STÄMMER | s. 79: "Estimate the “emotional intensity” of each Survivor / Track the max intensity of all 4 Survivors / If intensity is too high, remove major threats for awhile / Otherwise, create an interesting population of threats"; s. 80: intensiteten ökar "When injured by the Infected, proportional to damage taken", "When the player becomes incapacitated" |
| 23 | "Difficulty and drama are managed." (inledningen till exemplet) | AVVIKER i nyans | s. 92: "Algorithm adjusts pacing, not difficulty • Amplitude (difficulty) is not changed, frequency (pacing) is". Booth säger uttryckligen att regissören styr *takten*, inte svårigheten. Dramat stämmer (s. 78: "Algorithmically adjusting game pacing on the fly to maximize “drama” (player excitement/intensity)"); svårigheten gör det inte för just det här exemplet. |
| 25–26 | "racing games let those who fall behind catch up, a device known as rubber banding \parencite{booth-2009}" | GÅR INTE ATT FINNA | Orden "rubber", "racing", "catch up" finns inte i bildspelet. Hänvisningen står på fel källa; se melder-2013 i 2.1. |

Anm. om posten: konferens (AIIDE) och år 2009 står inte i själva bilderna;
posten stöder sig på Valves publikationssida (enligt `verifiedat`). Inte omprövat.

Bildspelet bär dessutom något kapitlet säger på rad 92–94 (spawnregler utom
synhåll), bättre än gregory-2018 som inte gått att läsa: s. 57 "Where is a spot
near the Survivors, not visible to any of them?"; s. 59 "The Active Area Set
(AAS) • The set of Navigation Areas surrounding the Survivor team • The AI
Director creates/destroys population as the AAS moves through the environment
• Allows for hundreds of enemies using a small set of reused entities".

### fiedler-2004 — Fiedler, "Fix Your Timestep!"
Läsnivå nu: **fulltext** (hela texten). Hämtad från
https://gafferongames.com/post/fix_your_timestep/ (200), sparad som text
`k02/txt/fiedler.txt`. Datum på sidan: "Jun 10, 2004" — stämmer med posten.

| rad | påstående | dom | källan |
|---|---|---|---|
| 130–131 | "A game draws at the rate of its frames, which varies with the machine and the scene." | STÄMMER i sak | "you may not know the display refresh rate ahead of time. VSYNC could be turned off, or you could be running on a slow computer which cannot update and render your frame fast enough" ("the scene" står inte; se Bettner nedan för renderingstid som varierar med vad som visas) |
| 131–132 | "Physics stepped at a variable rate becomes unstable and depends on the speed of the computer" | STÄMMER | avsnittet "Variable delta time": "the behavior of your physics simulation depends on the delta time you pass in. The effect could be subtle as your game having a slightly different “feel” depending on framerate or it could be as extreme as your spring simulation exploding to infinity, fast moving objects tunneling through walls and players falling through the floor!" |
| 132–134 | "a fixed physics step, with the picture interpolated between two physical states" | STÄMMER | "Free the physics": "a fixed delta time value for the simulation plus the ability to render at different framerates"; "The final touch": "interpolate between the previous and current physics state based on how much time is left in the accumulator" |
| 132 | "the standard solution" | GÅR INTE ATT FINNA | Fiedler kallar det inte standard. Nystrom kallar Fiedlers text "The classic article on game loops" (se nedan) — det är det närmaste. |

### nystrom-2014 — Nystrom, *Game Programming Patterns*
Läsnivå nu: **fulltext** för kapitlet "Game Loop" (hela), delar av "Data
Locality" och "Introduction". Webbutgåvan, https://gameprogrammingpatterns.com/game-loop.html
(200), text i `k02/txt/nystrom-gameloop.txt`. Webbutgåvan har inga sidnummer;
sidfoten säger "© 2009-2021 Robert Nystrom". Den tryckta upplagans sidor är inte
lästa.

| rad | påstående | dom | källan |
|---|---|---|---|
| 131–132 | variabelt steg ger instabil fysik som beror på datorns fart | STÄMMER | "we’ve made the game non-deterministic and unstable"; "game physics engines are approximations of the real laws of mechanics. To keep those approximations from blowing up, damping is applied. That damping is carefully tuned to a certain time step. Vary that, and the physics gets unstable." |
| 132–134 | fast steg, bilden interpolerad mellan två tillstånd | STÄMMER med nyans | "We’ll update the game using a fixed time step"; men Nystrom *extrapolerar* framåt ur hastigheten: "render(lag / MS_PER_UPDATE)", "So the extrapolation is a bit of a guess and sometimes ends up wrong." Interpolation mellan två beräknade tillstånd är Fiedlers variant, inte Nystroms. |
| 135 | "Game physics favours stability and speed over accuracy." (utan hänvisning) | delvis belagt här | "In order to run in real time, game physics engines are approximations of the real laws of mechanics." Att *stabilitet* går före noggrannhet står inte uttryckligen. |

Avsnittet "See Also": "The classic article on game loops is Glenn Fiedler’s
“Fix Your Timestep”. This chapter wouldn’t be the same without it."

### bettner-2001 — Bettner & Terrano, "1500 Archers on a 28.8"
Läsnivå nu: **fulltext** (hela artikeln). Hämtad från
https://www.gamedeveloper.com/programming/1500-archers-on-a-28-8-network-programming-in-age-of-empires-and-beyond
(200), text i `k02/txt/bettner.txt`. Datum "March 22, 2001" stämmer.

| rad | påstående | dom | källan |
|---|---|---|---|
| 197–198 | "Strategy games that send only the players' commands over the network" | STÄMMER | "Rather than passing the status of each unit in the game, the expectation was to run the exact same simulation on each machine, passing each an identical set of commands that were issued by the users at the same time." |
| 198–199 | "require every machine to compute exactly the same thing" | STÄMMER | "execute in exactly the same way at the same time and have identical games"; "Any simulation that ran differently was tagged as “out of sync” and the game stopped." |
| 199 | "bit for bit" | GÅR INTE ATT FINNA hos Bettner & Terrano | De skriver "exact same simulation", "identical", kontrollsummor ("As much as we check-summed the world…"). Orden om bitnivå står hos Fiedler 2014 (se 2.5): "Exact down to the bit-level." |
| 199–200 | "the makers of *Age of Empires* described what that demands" | STÄMMER | "the lessons learned creating the multiplayer (networking) code for the Age of Empires 1 & 2 games"; avsnittet "Hidden Problems": "very subtle differences would multiply over time. A deer slightly out of alignment when the random map was created would forage slightly differently"; "programmers were not used to having to write code that used the same number of calls to random within the simulation (yes, the random numbers were seeded and synchronized as well)". |

Anm. om posten: Game Developers nuvarande sida anger bara "Paul Bettner" i
författarraden; namnet Terrano förekommer inte alls på sidan (texten talar om
"Mark"). Medförfattaren Mark Terrano är belagd i posten via Gamasutras
utskriftsversion, som jag inte läst i det här passet.

### courant-1928 — Courant, Friedrichs & Lewy, Math. Ann. 100: 32–74
Läsnivå nu: **fulltext** (tyska originalet; s. 32–33 och 61–62 lästa, resten
genomsökt via OCR). Hämtad från Göttinger Digitalisierungszentrum,
https://gdz.sub.uni-goettingen.de/download/pdf/PPN235181684_0100/LOG_0005.pdf
(200; 44 sidor, skannade bilder utan textlager, egen OCR i
`k02/txt/courant-1928-ocr.txt`). Sparad: `refs/inkommande/courant-1928.pdf`.

| rad | påstående | dom | källan |
|---|---|---|---|
| 135–137 | "In scientific simulation the step is set by the time scales of the processes and by conditions of stability, never by the screen \parencite{courant-1928}" | STÄMMER för villkoret, men skärpt i ordvalet | s. 32–33: "…werden wir bei dem Anfangswertproblem hyperbolischer Gleichungen erkennen, daß die Konvergenz allgemein nur dann vorhanden ist, wenn die Verhältnisse der Gittermaschen in verschiedenen Richtungen gewissen Ungleichungen genügen, die durch die Lage der Charakteristiken zum Gitter bestimmt werden." s. 61: tidsmaskan h, rumsmaskan κh; "Läßt man im Falle κ < 1 die Maschenweite h gegen Null abnehmen, so kann die Lösung der Differenzengleichung im allgemeinen nicht gegen die Lösung der Differentialgleichung konvergieren." |

Det källan *inte* säger: (a) ordet "stabilitet" — CFL talar om *konvergens* och
beroendeområden (Abhängigkeitsgebiet); stabilitetsspråket är senare; (b)
"the time scales of the processes" — står inte; (c) "never by the screen" —
kapitlets eget. Villkoret gäller dessutom förhållandet mellan tidssteg och
rumssteg, inte tidssteget ensamt. Den engelska översättningen (courant-1967,
finns redan i book-extra.bib) har jag inte hämtat: IEEE Xplore svarade 202 med
tom kropp. Posten courant-1967 anger att ett tidigare pass läst en kopia på en
annan värd än utgivarens.

### perron-2008 och amante-2009
Läsnivå: **fulltext** (fanns i `refs/`; titelsidor och relevanta avsnitt lästa).

| rad | påstående | dom | källan |
|---|---|---|---|
| 205–207 | "the roughness of the land is fitted to the statistics of real elevation data \parencite{perron-2008, amante-2009}" | STÄMMER så långt att källorna är det de sägs vara; själva anpassningen är modellens egen uppgift och inte prövad | Perron m.fl. 2008: tvådimensionella effektspektra ur högupplösta höjdkartor över två landskap i Kalifornien (abstract, s. 1); spektrallutningar β = 2,8 m.m. (avsnitt 4.1). Amante & Eakins 2009: "ETOPO1 1 Arc-Minute Global Relief Model", NOAA Tech. Memo. NESDIS NGDC-24, mars 2009 (titelsidan). |

Motsägelse mot bokens egen text att notera: kapitel 13 (rad 175) säger att
modellens kurva räknades "from the 2022 edition of ETOPO". amante-2009 är
ETOPO1 från 2009, inte 2022 års utgåva. Om kapitel 2 menar samma anpassning
pekar hänvisningen på fel utgåva av datamängden.

### hutchinson-2007 (inte citerad i kapitel 2, men löser noten på rad 99)
Läsnivå: **fulltext** (fanns; `refs/inkommande/hutchinson-2007.pdf`, förtrycket,
47 s.). Ekv. 32 står på förtryckets s. 21: "The expected number of animals
crossing the path ahead within a distance a of the observer is then
∫₀^π ρ a v t sin θ dθ / π = 2ρavt/π. (32) Note that this is independent of the
speed of the observer." Per längd och tid alltså 2ρv/π, **räknat åt båda håll**.
Se 2.3 och punkt 9 i avsnitt 5.

### Källor som inte gick att läsa (EJ PRÖVAD)

| nyckel | rad | varför | vad som återstår att pröva |
|---|---|---|---|
| gregory-2018 | 20–22, 92–94 | Bok; Unpaywall: stängd. Internet Archive har 1:a och 2:a upplagan men bara som lån ("Item not available" för automatiska klienter). | Att spelmotorer "freeze, simplify or remove what is out of sight", och spawn/despawn utanför kameran, med sida i 3:e upplagan. Ersättningsbelägg finns: sunshine-hill-2013 s. 185 och booth-2009 s. 59 (se 2.1, 2.3). |
| leveque-2002 | 54–57 | Bok; Cambridge-utdraget (assets.cambridge.org) svarade 403; IA bara lån. | Definitionen av konservativt schema (flödet dras från en cell och läggs till grannen); sida. |
| patankar-1980 | 54–57 | Bok; ingen fri utgåva funnen. | Samma. |
| arakawa-1966 | 58–61 | Elsevier; Unpaywall: stängd, även omtrycket 1997 (J. Comput. Phys. 135: 103–114, doi 10.1006/jcph.1997.5697, Crossref). Crossref har inget abstract. | (a) "conserve energy exactly": Arakawas schema är känt för att bevara *både* medelkinetisk energi och medelkvadratvorticitet (enstrofi) [ej verifierat mot källan]; "energy" ensamt kan vara för snävt. (b) Titeln säger "equations of fluid motion: two-dimensional incompressible flow", inte atmosfären; kopplingen till atmosfärsmodeller måste läsas ur texten. (c) Orsaken ("small errors … grow until a long integration breaks down") — icke-linjär beräkningsinstabilitet [ej verifierat mot källan]. |
| hanski-1999 | 94–96 | Bok; Unpaywall: stängd. | Att invandring behandlas som flöde ur en befintlig population. "boundary condition" är kapitlets eget ord och bör inte läggas i källans mun. |
| pulliam-1988 | 94–96 | journals.uchicago.edu svarade 403; Crossref har inget abstract. | Samma. Tidigare maskingranskning (omg. 8) var mot sammanfattningen. |
| anscombe-1973 | 159–163 | tandfonline.com svarade 403. | "four small data sets, identical in mean, variance and correlation and wholly different when plotted" — talen och ordet "identical" [ej verifierat mot källan]. |
| tufte-1983 | 159–163 | Bok; IA bara lån. | Att Tufte återger Anscombes kvartett, med sida. |
| perlin-1985 | 192–196 | dl.acm.org svarade 403. Crossrefs abstract läst (nivå höjd till **sammanfattning**). | Se punkt 14 i avsnitt 5: abstractet nämner varken spel, terräng eller frö. |
| ebert-2003 | 192–196 | Bok; IA har 1994 års upplaga som lån. | Terräng ur brus (Musgraves kapitel), sida. |

Dom per ställe för dessa: **EJ PRÖVAD (källan inte åtkomlig)**.

---

## 2. Underlag per ämne ur nya källor

### 2.1 Spelets värld är till för spelaren (rad 17–28)

**Bara det som är nära spelaren räknas fullt.** Sunshine-Hill (2013, s. 185)
om spelens AI: "We’ll use lower quality locomotion and collision avoidance
systems for characters more than ten meters away, or simulate out-of-view
characters at a lower update rate, or (similar to visibility culling above)
delete characters entirely when they’re too far away." [läst i fulltext, s.
185–186] Samma sida om grafiken: "even things like visibility culling can be
considered part of LOD—after all, the lowest detail possible for an object is
to not render it at all." [läst i fulltext] Detta bär kapitlets rad 19–22
("freeze, simplify or remove what is out of sight") ord för ord bättre än en
oläst gregory-2018: *simplify* (lägre kvalitet på avstånd), *lägre
uppdateringstakt* utom synhåll, *remove* (tas bort). Ordet "freeze" står inte
hos Sunshine-Hill.

Tarn Adams (2015, s. 520), princip 3: "Operate at the level of what the player
sees or one layer below." [läst i fulltext, hela kapitlet s. 519–521] Det är en
speldesigners egen formulering av att det som inte upplevs inte behöver räknas.
Samma text, princip 4 (s. 520): "It’s helpful to base your simulation on
reality… We know the real world works, so if you fall back on reality, you can
usually get the simulation to work as well" [läst i fulltext] — användbart i
avsnittet om var spel och simuleringar möts.

**AI-regissören.** Se booth-2009 i avsnitt 1. Årtalet för spelet: Valves
pressmeddelande "Left 4 Dead Available at Retail Worldwide", daterat "21 Nov,
2008": "November 21st, 2008 - Valve® … today announced Valve's new zombie
thriller, Left 4 Dead™ (L4D) is now available at retailers worldwide for the PC
and the Xbox 360" (valve-2008) [läst i fulltext].

**Rubber banding (noten rad 26).** Melder (2013, s. 507): "Rubber-banding is a
technique used in racing games to keep the AI drivers near to the players in
order to maintain the excitement in races. In simple terms, when an
AI-controlled vehicle gets too far in front of the player, it will slow down to
allow the player to catch up and, similarly, AI-controlled vehicles behind the
player will gain a boost to their speed to help them catch up to the player. In
this way, the AI-controlled vehicles will appear to be attached to the player
via a rubber band, never getting too far from the player, hence the term
rubber-banding." [läst i fulltext, s. 507–508 och 512] S. 508: "When done
correctly, this effect can be unnoticeable to the player while keeping the
racing feeling close and exciting. However, when done poorly, it can leave the
player feeling cheated". [läst i fulltext]
Nyans mot kapitlets ordalydelse ("let those who fall behind catch up"):
hos Melder är det de *datorstyrda* bilarna som bromsas framför spelaren och
skjuts på bakom spelaren; att spelaren som halkat efter hinner ikapp är den ena
halvan. Formuleringen håller, men "keeps the computer's cars close to the
player, slowing those ahead and speeding those behind" är närmare källan.
Sidorna 507–512 är den tryckta bokens (står i pdf:en); Crossref anger e-bokens
536–543 för samma kapitel (doi 10.1201/b16725-48).

**Dynamisk svårighetsanpassning i allmänhet.** Hunicke & Chapman (2004,
abstract): "Video Games are boring when they are too easy and frustrating when
they are too hard. While most single-player games allow players to adjust basic
difficulty (easy, medium, hard, insane), their overall level of challenge is
often static in the face of individual player input." [läst i fulltext:
abstract, inledning, "Prior Work"] Samma text, "Commercial DDA": "Few
commercial developers have implemented adjustment systems for their games, and
even fewer have shipped them." [läst i fulltext] — en broms mot att skriva att
svårigheten "routinely" styrs. Hunicke 2005 (ACE-konferensen, s. 429–433) är
bara bibliografiskt belagd; dl.acm.org svarade 403 [bara bibliografiskt belagd].

**De som ligger efter får hjälp — som designprincip.** Hunicke, LeBlanc &
Zubek (2004, avsnittet "Dynamics", vid figuren "The feedback system in
Monopoly"): "we can imagine ways to fix Monopoly – either rewarding players who
are behind to keep them within a reasonable distance of the leaders, or making
progress more difficult for rich players. Of course – this might impact the
game’s ability to recreate the reality of monopoly practices – but reality
isn’t always “fun”." [läst i fulltext; AAAI:s pdf har inga sidnummer, stället
står på pdf:ens s. 3] Den sista satsen är ett rakt belägg för kapitlets
bärande motsats (spelet ska upplevas, simuleringen ska stämma).

**SimCity (rad 26–28).** Kapitlet hänvisar till kapitel 11 och har ingen källa
här. Inte prövat i det här passet (Forrester 1969 och Wright-intervjuer inte
hämtade).

### 2.2 Kranar och avlopp (noten rad 50)

Det jag faktiskt har läst använder paret **faucet/drain**, inte faucet/sink:

- Ludgate (2011): "These depict a game's MIMO model: money-in, money-out, the
  faucets and drains. … Many developers focus on trying to balance the creation
  and destruction of currency in their games lest their economies suffer
  destructive inflation." Och citatet av Lance Stites (om NCsofts *Aion*):
  "The faucet is the continued injection of 'currency', such as gold being
  acquired killing monsters or completing quests … That influx continues and
  fills the tub, so without the drain, the inflation would be extreme".
  [läst i fulltext; webbartikel utan sidor, daterad 2011-07-21 i sidans
  metadata] Slitage som avlopp: "Bring back item degradation, item loss."
  [läst i fulltext]
- Lehdonvirta (2008, förtrycket, avsnittet om *Ultima Online*): "due to bugs
  and design flaws, the economy experienced various crises such as
  hyperinflation, and today Ultima Online utilises a more simplistic
  faucet-drain economy (Simpson 1999)." [läst i fulltext, förtryckets s. 5 av
  8; bokens sidor 113–137 enligt förtryckets egen uppgift]
- Koster (2017): "Early on there was a failed closed economy, but even with the
  more typical faucet-drain economy that UO moved to…" [läst i fulltext, det
  stycket]. Koster var med och byggde spelet; observera att *Ultima Online*
  enligt både Koster och Lehdonvirta började med en **sluten** ekonomi som
  övergavs — ett historiskt exempel som passar kapitlets motsats mellan
  bevarande och kranar.

Ordet **sink**: Lehdonvirtas föredrag vid GDC 2014, "Economic Balancing and
Improved Monetization Through Clever Sink Design", sessionsbeskrivningen:
"it's important to design effective sinks, or mechanisms that remove items and
currency from the economy" (lehdonvirta-2014b) [läst sammanfattningen]. Unitys
handledning talar om "sources and sinks" (https://unity.com/how-to/what-game-economy-guide-part-1,
läst 2026-12-06; ingen post) [läst i fulltext, det avsnittet].

Det exakta paret "faucets and sinks" har jag **inte** funnit i någon källa jag
kunnat läsa. Lehdonvirta & Castronova (2014) har enligt Crossref kapitlen
"Macroeconomic Design" (s. 197–214) och "Macroeconomic Management" (s.
215–246), där termerna rimligen står [bara bibliografiskt belagd; direct.mit.edu
svarade 403]. Adams & Dormans (2012) är bara bibliografiskt belagd; deras
termer sägs vara "sources" och "drains" [ej verifierat mot källan].
Castronova 2005 är fortfarande inte belagd för orden.

Förslag: skriv "faucets and drains" (belagt i tre lästa källor), eller
"faucets and sinks" med Ludgate för kranen och Lehdonvirtas GDC-beskrivning för
sänkan. "a vein of ore that refills" har inget belägg i det lästa; "gold from
killing monsters or completing quests" har det (Stites hos Ludgate).

### 2.3 Flödet över en linje (noten rad 99) och spawnregler

Hutchinson & Waser (2007, ekv. 32, förtryckets s. 21): antalet djur som korsar
en sträcka av längd a under tiden t, när tätheten är ρ och alla rör sig rakt
med farten v i likformigt slumpade riktningar, är 2ρavt/π [läst i fulltext].
Det är båda riktningarna tillsammans. Flödet åt *ett* håll är hälften, ρv/π
[egen räkning: ρ·v·∫ cos θ dθ/(2π) över halvplanet = ρv/π]. Med en fördelning
av farter byts v mot medelfarten, eftersom uttrycket är linjärt i v [egen
räkning]. Titeln ("ideal gas" models of animal encounter) och abstractet
("These models, and their two-dimensional analogues…") bär "the kinetic theory
of gases, laid flat" [läst i fulltext]. Kapitel 24 (rad 458–462) säger redan
detta rätt, med "counting both directions … half of that crosses each way".

Spawn utom synhåll: booth-2009 s. 57 och 59 (se avsnitt 1) [läst i fulltext];
borttagning på avstånd: sunshine-hill-2013 s. 185 [läst i fulltext].

### 2.4 Fast tid och bildtid

Se fiedler-2004, nystrom-2014 och courant-1928 i avsnitt 1. Tillägg ur
Bettner & Terrano om att beräkningstiden per steg varierar med det som visas:
"the rendering time changed if the user was watching units, scrolling, or
sitting over unexplored terrain, and large paths or strategic planning by the
AI made the game turn fluctuate fairly wildly by as much as 200 msec." [läst i
fulltext] Det bär "varies with the machine and the scene" på rad 130–131.

### 2.5 Determinism och lockstep

Fiedler (2014): "Deterministic lockstep is a method of networking a system from
one computer to another by sending only the inputs that control that system,
rather than the state of that system." "Determinism means that given the same
initial condition and the same set of inputs your simulation gives exactly the
same result. … Exact down to the bit-level. So exact, you could take a checksum
of your entire physics state at the end of each frame and it would be
identical." [läst i fulltext; webbtext daterad Nov 29, 2014] Detta är belägget
för kapitlets "bit for bit" på rad 199.

Varför det är svårt: "Differences in floating point behavior between compilers,
OS’s and even instruction sets make it almost impossible to guarantee
determinism for floating point calculations." (Fiedler 2014) [läst i fulltext].
Fiedler (2010): "It is possible to get deterministic results for floating
calculations across multiple computers provided you use an executable built
with the same compiler, run on machines with the same architecture, and perform
some platform-specific tricks." [läst i fulltext, inledningen; daterad Feb 24,
2010] Fiedler 2004 knyter själv det fasta steget till detta: "What if you want
exact reproducibility from one run to the next given the same inputs? This
comes in handy when trying to network your physics simulation using
deterministic lockstep" [läst i fulltext].

### 2.6 Procedurell generering och Perlins brus

Togelius m.fl. (2011, förtryckets s. 1; tidskriftens s. 172): "Typically, PCG
algorithms create a specific content instance from a short description
(parameterisation or seed), which is in some way much smaller than the
“expanded” content instance. The generation process is often, but not always,
partly random." [läst i fulltext, författarens kopia, s. 1–3 av 15]. S. 3,
avsnitt II.D: "It is possible to conceive of deterministic generation
algorithms that always produce the same content given the same parameters, but
many algorithms (e.g. dungeon-generation algorithms in roguelike games) do
not." och "Completely deterministic PCG algorithms can be seen as a form of
data compression." [läst i fulltext] Exemplet *Elite* (Acornsoft 1984), s. 1:
"managed to keep hundreds of star systems in the few tens of kilobytes of
memory available on the hardware of the day by representing each planet as just
a few numbers" [läst i fulltext].

Smith (2015, s. 501–502): "One of the first examples of PCG was in the game
Elite [Braben 84] … unlike most modern games that incorporate PCG, Elite’s
content generation was entirely deterministic". S. 513: "keeping track of
random seeds so that bugs can be reproduced more easily" [läst i fulltext, s.
501–502 och 513].

Terräng: Adams (2015, s. 519): "Dwarf Fortress procedurally generates the
entire world from scratch. The process begins with an elevation map, generated
based on a randomized fractal." [läst i fulltext]

Perlins brus och årtalet: Perlin (2002, första sidan, tidskriftens s. 681): "Since its introduction 17
years ago [Perlin 1984; Perlin 1985; Perlin and Hoffert 1989], Noise has found
wide use in graphics". Referenslistan: "PERLIN, K., ACM SIGGRAPH 84 conference,
course in “Advanced Image Synthesis.”" och "PERLIN, K. 1985. An Image
Synthesizer." [läst i fulltext, författarens kopia, 2 s.] Bruset visades alltså
första gången 1984 (kurs) och publicerades 1985; "of 1985" håller för
publiceringen. Crossrefs abstract till perlin-1985: "Naturalistic visual
complexity is built up by composition of non-linear functions … Powerful
primitives are included for creating controlled stochastic effects. We
introduce the concept of “solid texture” to the field of CGI. We have used this
system to create very convincing representations of clouds, fire, water, stars,
marble, wood, rock, soap films and crystal." [läst sammanfattningen] Ingenting
om spel, terräng eller frö.

### 2.7 Datalayouten (rad 200–202)

Kapitlet säger utan hänvisning att datalayouten "was worked out in game
engines". Nystrom, kapitlet "Data Locality" (webbutgåvan): "Tony Albrecht’s
“Pitfalls of Object-Oriented Programming” is probably the most widely-read
introduction to designing your game’s data structures for cache-friendliness"
och hänvisningen till Richard Fabians bok *Data-Oriented Design* [läst i
fulltext, de ställena]. Det visar att spelutvecklare drev frågan, inte att den
"was worked out" där; acton-2014 finns redan i book-extra.bib och hör hemma i
kapitlet om organismer som data.

---

## 3. Tabell: nyckel, läsnivå, sparad pdf

### Redan införda

| nyckel | läsnivå före | läsnivå nu | fil |
|---|---|---|---|
| amante-2009 | (references.bib, "finns") | fulltext | `refs/amante-2009.pdf` (fanns) |
| perron-2008 | (references.bib, "finns") | fulltext | `refs/perron-2008.pdf` (fanns) |
| booth-2009 | post | **fulltext** | `refs/inkommande/booth-2009.pdf` (fanns) |
| fiedler-2004 | post | **fulltext** | webbtext: `k02/txt/fiedler.txt` |
| nystrom-2014 | post | **fulltext** (kap. Game Loop; delar av Data Locality) | webbtext: `k02/txt/nystrom-gameloop.txt`, `nystrom-dataloc.txt` |
| bettner-2001 | post | **fulltext** | webbtext: `k02/txt/bettner.txt` |
| courant-1928 | post | **fulltext** (s. 32–33, 61–62) | `refs/inkommande/courant-1928.pdf` (ny, GDZ) |
| perlin-1985 | post | **sammanfattning** (Crossrefs abstract) | — (dl.acm.org 403) |
| hutchinson-2007 | fulltext | fulltext (ekv. 32 omläst) | `refs/inkommande/hutchinson-2007.pdf` (fanns) |
| courant-1967 | fulltext (tidigare pass) | oförändrad, inte omläst | — |
| anscombe-1973 | post | post | — (tandfonline 403) |
| arakawa-1966 | post | post | — (stängd) |
| ebert-2003 | post | post | — |
| gregory-2018 | post | post | — |
| hanski-1999 | post | post | — |
| leveque-2002 | post | post | — (Cambridge-utdraget 403) |
| patankar-1980 | post | post | — |
| pulliam-1988 | post | post | — (uchicago 403) |
| tufte-1983 | post | post | — |

### Nya (kap02.bib)

| nyckel | läsnivå | fil |
|---|---|---|
| melder-2013 | fulltext (s. 507–508, 512) | `refs/inkommande/melder-2013.pdf` |
| sunshine-hill-2013 | fulltext (s. 185–186) | `refs/inkommande/sunshine-hill-2013.pdf` |
| adams-2015 | fulltext (hela, s. 519–521) | `refs/inkommande/adams-2015.pdf` |
| smith-2015 | fulltext (s. 501–502, 513) | `refs/inkommande/smith-2015.pdf` |
| hunicke-2004 | fulltext (avsnitten Dynamics/feedback) | `refs/inkommande/hunicke-2004.pdf` |
| hunicke-2004b | fulltext (abstract, inledning, Prior Work) | `refs/inkommande/hunicke-2004b.pdf` |
| hunicke-2005 | post | — (dl.acm.org 403) |
| togelius-2011 | fulltext (författarens kopia, s. 1–3) | `refs/inkommande/togelius-2011.pdf` |
| perlin-2002 | fulltext (hela, 2 s.) | `refs/inkommande/perlin-2002.pdf` |
| fiedler-2014 | fulltext | webbtext: `k02/txt/fiedler-lockstep.txt` |
| fiedler-2010 | fulltext (inledningen) | webbtext: `k02/txt/fiedler-fp.txt` |
| ludgate-2011 | fulltext | webbtext: `k02/txt/ludgate.txt` |
| koster-2017 | fulltext (stycket om ekonomin) | webbtext: `k02/txt/koster-uo.txt` |
| lehdonvirta-2008 | fulltext (förtrycket: abstract, UO-avsnittet) | `refs/inkommande/lehdonvirta-2008.pdf` |
| lehdonvirta-2014 | post | — (direct.mit.edu 403) |
| lehdonvirta-2014b | sammanfattning (sessionsbeskrivningen) | webbtext: `k02/txt/u-49e061.txt` |
| adams-2012 | post | — |
| valve-2008 | fulltext | webbtext: `k02/txt/l4d-news.txt` |

18 nya poster: 14 fulltext, 1 sammanfattning, 3 post.

---

## 4. Kapitlets \note{...}

| rad | noten | läge |
|---|---|---|
| 26 | "source needed: rubber banding in racing games" | **LÖST**: melder-2013, s. 507 (citat i 2.1). Flytta samtidigt bort rubber banding ur hänvisningen till booth-2009, som inte nämner det. |
| 50 | "source needed for the terms faucets and sinks; Castronova 2005 is verified as a book but not for these words" | **DELVIS LÖST**: "faucets and drains" belagt i fulltext (ludgate-2011, lehdonvirta-2008, koster-2017); "sinks" belagt i lehdonvirta-2014b (sammanfattning). Det exakta paret "faucets and sinks" inte funnet i läst källa; lehdonvirta-2014 och castronova-2005 inte åtkomliga. Se förslaget i 2.2. |
| 99 | "source needed for the flux ρv̄/π across a line in two dimensions; Berg 1993 is verified as a book but not for the formula" | **LÖST**: hutchinson-2007, ekv. 32 (2ρv/π åt båda håll; hälften åt varje håll). Kapitlet måste säga "in one direction" eller "into the region" — se punkt 9 i avsnitt 5. Berg 1993 behövs inte. |
| 152–153 | "check against the current cost per day" | Modellens egen uppgift; inte prövad. Räkningen i sig går ihop: 86 400 s / (1/3 s) ≈ 260 000, "some three hundred thousand" är generöst avrundat [egen räkning]. Underlaget (CLAUDE.md) anger ~0,6 s per dygn för `oppen6-256` och minnet ~0,29–0,47 s; vilken värld som är "the reference world" avgör. |

---

## 5. Ställen där texten säger något källorna inte stöder

1. **Rad 25–26.** Rubber banding hänvisas till booth-2009. Booth nämner varken
   racingspel eller rubber banding. Rätt källa: melder-2013 s. 507.
2. **Rad 23.** "Difficulty and drama are managed", följt av Left 4 Dead som
   exempel. Booth s. 92: "Algorithm adjusts pacing, not difficulty". Exemplet
   belägger dramat, inte svårigheten. För svårigheten: hunicke-2004b
   (dynamisk svårighetsanpassning) eller melder-2013.
3. **Rad 23.** "of 2008" står inte i booth-2009. Belagt av valve-2008.
4. **Rad 20–22 och 92–94.** gregory-2018 är inte läst av någon; påståendena
   ("freeze, simplify or remove", "often just outside the camera, and taken
   away when no one sees them") vilar på en oläst bok. Lästa belägg:
   sunshine-hill-2013 s. 185 (lägre kvalitet, lägre takt, borttagning);
   booth-2009 s. 57, 59 (skapas på en plats som ingen överlevande ser, skapas
   och förstörs när det aktiva området flyttar sig). "freeze" har inget läst
   belägg.
5. **Rad 26–28.** SimCity "tuned to be legible and playable rather than
   correct" — ingen källa i kapitlet (hänvisar till kap. 11).
6. **Rad 47–50.** "faucets and sinks": lästa källor säger "faucets and
   drains". "from nowhere" och "a vein of ore that refills" har inget läst
   belägg (Stites hos Ludgate: guld ur dödade monster och uppdrag). "the
   designer adjusts the taps until the economy feels right" är kapitlets eget;
   närmast står Ludgate: "Many developers focus on trying to balance the
   creation and destruction of currency".
7. **Rad 54–57.** leveque-2002 och patankar-1980 olästa. "apart from the
   rounding of the last digit" är kapitlets eget tillägg.
8. **Rad 58–61.** arakawa-1966 oläst. "to conserve energy exactly" och "schemes
   for the motion of the atmosphere" och orsakssatsen är obelagda mot källan;
   se tabellen i avsnitt 1 för vad som bör kontrolleras.
9. **Rad 97–99.** "the number crossing a line per unit length and time is
   their density times their mean speed, divided by π". Enligt hutchinson-2007
   ekv. 32 är antalet som korsar linjen 2ρv/π; ρv/π är flödet åt *ett* håll.
   Som det står är talet en faktor två för lågt. Kapitel 24 säger det rätt.
   Dessutom: källan förutsätter rak rörelse i slumpad riktning med farten v,
   inte "walkers moving at random" i betydelsen slumpvandring, och den talar
   om en fart v, inte en medelfart (medelfarten följer av linjäriteten [egen
   räkning]).
10. **Rad 94–96.** "an ecologist treats it as a boundary condition" med
    hanski-1999 och pulliam-1988: olästa; "boundary condition" är kapitlets
    eget ordval.
11. **Rad 132.** "the standard solution": varken Fiedler eller Nystrom säger
    standard. Nystrom: "The classic article on game loops".
12. **Rad 133–134.** "the picture interpolated between two physical states"
    med båda källorna: Fiedler interpolerar, Nystrom extrapolerar.
13. **Rad 135–137.** courant-1928: källan talar om konvergens och om
    förhållandet mellan tids- och rumsmaska, inte om "stability" eller "the
    time scales of the processes". "never by the screen" är kapitlets eget och
    står på en hänvisning från 1928.
14. **Rad 192–196.** "games build terrain from noise and a seed, so that the
    same seed always gives the same world, a technique that goes back to Ken
    Perlin's noise function of 1985 \parencite{perlin-1985, ebert-2003}".
    (a) Perlin 1985:s abstract handlar om bildsyntes och "solid texture", inte
    om spel, terräng eller frö. (b) "same seed, same world" är belagt hos
    togelius-2011 (förtryckets s. 1 och 3) och smith-2015, inte hos Perlin. (c) "goes back to"
    Perlin: procedurell fraktal terräng är äldre än Perlins brus (Fournier,
    Fussell & Carpenter 1982 brukar anges [ej verifierat mot källan];
    musgrave-1989 finns i book-extra.bib). Säkrare: "…a technique that leans
    on noise functions such as Ken Perlin's, published in 1985". (d) Perlin
    2002 daterar brusets första framträdande till en SIGGRAPH-kurs 1984.
15. **Rad 199.** "bit for bit" står inte hos Bettner & Terrano; fiedler-2014
    har "Exact down to the bit-level".
16. **Rad 200–202.** Datalayouten "was worked out in game engines": ingen
    hänvisning, och det lästa (Nystrom, Data Locality) säger mindre än så.
17. **Rad 159–165.** anscombe-1973 och tufte-1983 olästa; "the standard
    demonstration" är kapitlets eget. "Game graphics … are full of effects that
    correspond to nothing in the state of the game" saknar källa.
18. **Rad 205–207.** amante-2009 är ETOPO1 (2009); kapitel 13 säger att
    modellen använder 2022 års ETOPO.

## 6. Obelagda förnamn, yrken, nationaliteter, spelnamn och årtal

| rad | uppgift | läge |
|---|---|---|
| 23 | "Valve's" | belagt (booth-2009 s. 1; valve-2008) |
| 23 | "*Left 4 Dead* of 2008" | årtalet belagt av valve-2008, inte av den citerade källan |
| 27 | "*SimCity*" | ingen källa i kapitlet |
| 160 | "Francis Anscombe" | förnamnet **obelagt**: Crossref och posten har "F. J. Anscombe"; artikeln inte läst |
| 160–161 | "four small data sets" | antalet obelagt mot källan (inte läst) |
| 195 | "Ken Perlin" | förnamnet belagt (Crossref: "Ken Perlin"; perlin-2002) |
| 196 | "1985" | belagt för publiceringen; perlin-2002 anger också 1984 (kurs) |
| 199 | "*Age of Empires*" | belagt (bettner-2001) |
| 213–214 | "twenty centimetres … under a kilogram" | modellens egen uppgift, inte prövad |

Inga yrken, nationaliteter eller orter påstås om namngivna personer i kapitlet.

## 7. Arbeten belagda utan post

- Simpson, Zachary Booth (1999), "The In-game Economics of Ultima Online"
  (föredrag vid Computer Game Developer's Conference, San Jose, mars 2000,
  enligt Lehdonvirtas referenslista "Simpson, Zachary B. (1999). The In-game
  Economics…"). Citeras av lehdonvirta-2008 som källa till "faucet-drain
  economy" [andra hand]. Författarens sida
  (https://www.mine-control.com/zack/uoecon/uoecon.html) svarade 404; ingen
  post skriven eftersom titel och år bara är belagda i andra hand.
- Unity, "What is a game economy?" (handledning, del 1),
  https://unity.com/how-to/what-game-economy-guide-part-1, läst 2026-12-06:
  "Sources represent places or ways that players can get currency, and sinks
  represent places or ways that players spend currency." Odaterad; ingen post.
- Jimenez, E. (2009), "The Pure Advantage: Advanced Racing Game AI", Gamasutra
  — nämns i Melders referenslista (s. 512) [andra hand]; inte hämtad.
- Arakawa (1997), omtryck av 1966 års artikel, J. Comput. Phys. 135(2):
  103–114, doi 10.1006/jcph.1997.5697 (Crossref 2026-12-06). Stängd.
- Fabian, R., *Data-Oriented Design*, och Albrecht, T., "Pitfalls of
  Object-Oriented Programming" — nämns av Nystrom (Data Locality) [andra hand].
- Fournier, Fussell & Carpenter (1982) om fraktal terräng — ur minnet, inte
  kontrollerad [ej verifierat mot källan].

## 8. Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten; ingen kringväg har prövats.

| verk | länk | svar |
|---|---|---|
| anscombe-1973 | https://doi.org/10.1080/00031305.1973.10478966 | tandfonline 403 (kräver sannolikt abonnemang) |
| perlin-1985 | https://doi.org/10.1145/325165.325247 | dl.acm.org 403 (ACM:s äldre material är fritt läsbart i webbläsare) |
| hunicke-2005 | https://doi.org/10.1145/1178477.1178573 | dl.acm.org 403 (samma) |
| pulliam-1988 | https://doi.org/10.1086/284880 | journals.uchicago.edu 403 (abonnemang) |
| lehdonvirta-2014 | https://direct.mit.edu/books/book/3585/Virtual-EconomiesDesign-and-Analysis | direct.mit.edu 403; kapitlet "Macroeconomic Design", s. 197–214, är det som bör läsas för "faucets"/"sinks" |
| leveque-2002 (utdrag) | http://assets.cambridge.org/97805218/10876/excerpt/9780521810876_excerpt.pdf | 403 |
| courant-1967 | https://doi.org/10.1147/rd.112.0215 | ieeexplore 202 med tom kropp |
| Castronova, "On Virtual Economies", Game Studies 3(2) | http://www.gamestudies.org/0302/castronova/ | ingen anslutning (tidsgräns); fri tidskrift, värd att pröva för ekonomitermerna |
| Simpson 1999 | https://www.mine-control.com/zack/uoecon/uoecon.html | 404 på författarens sida |
| tufte-1983, gregory-2018 (2:a uppl.), castronova-2005, leveque-2002 | Internet Archive, t.ex. https://archive.org/details/bwb_C0-APD-987 (Tufte 1983), https://archive.org/details/syntheticworlds00edwa, https://archive.org/details/finitevolumemeth0000leve | bara som lån med inloggning; sökning i fulltexten lämnas inte ut till automatiska klienter |
| arakawa-1966 | https://doi.org/10.1016/0021-9991(66)90015-5 | stängd (Unpaywall: inga fria kopior); bibliotek |

## Anmärkningar om befintliga poster (inte ändrade)

- **booth-2009**: konferens och år står inte i bildspelet; posten bygger på
  Valves publikationssida. Ingen avvikelse funnen.
- **bettner-2001**: utgivarens nuvarande sida namnger bara Paul Bettner; Mark
  Terrano är belagd via utskriftsversionen som posten redan anger.
- **nystrom-2014**: webbutgåvans sidfot anger "© 2009-2021"; året 2014 gäller
  den tryckta boken. Citat ur webbutgåvan kan inte få sidnummer.
- **amante-2009** (references.bib): posten har ett `note`-fält och saknar
  utgivare/ort; titelsidan säger "National Geophysical Data Center, Marine
  Geology and Geophysics Division, Boulder, Colorado, March 2009".
- **courant-1967**: `verifiedat` anger läsning ur en kopia på en universitetsvärd
  som inte är utgivarens. Utgivarens värd lämnade inte ut filen till mig.
- **melder-2013** (ny): Crossref har e-bokens sidor 536–543; posten använder
  den tryckta bokens 507–512, som står i pdf:en.
- **hunicke-2004/-2004b** (nya): workshopens fullständiga namn står inte på
  AAAI:s sidor jag läst ("AAAI Workshop Papers 2004", WS-04-04, 20 juni 2004);
  booktitle är satt därefter och bör kompletteras om namnet beläggs.
