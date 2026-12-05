# 27 Iterationen — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller. Källor: `git log` (696 commits, 9 februari
– 5 december 2026), CLAUDE.md, TODO.md, KRONIKA.md (selektivt), första
raden i docs/arkiv/, rapporter/. Inte en krönika: materialet gäller *hur*
utvecklingen har gått till.*

## Kapitlets bärande fråga

Hur byggs en modell som ingen kan specificera i förväg? Läsaren ska förstå
att ordningen bestämdes av problemen snarare än av planen, att arbetet gick
i skurar med långa pauser emellan, och att en arbetsordning med dokument,
mätningar och regler växte fram som svar på konkreta misstag.

---

## 27.1 Planer och vad som hände

**I allmänhet.** Iterativ och inkrementell utveckling (korta cykler där varje
steg ger något som går att pröva) är ett etablerat sätt att bygga programvara
när kraven inte kan fastställas i förväg [allmän kunskap — källa behövs].
Forskningsprogrammering skiljer sig från produktutveckling genom att målet
ofta är en fråga och inte en funktion: koden är ett instrument för att ta
reda på något, och det man får reda på ändrar vad som ska byggas härnäst
[allmän kunskap — källa behövs]. Källförslag att söka: litteratur om
"research software engineering" och om agentbaserade modellers
utvecklingscykel (ODD-protokollet behandlas i kap. 10).

**Rytmen i repot.** Commits per ISO-vecka (`git log --format=%ad
--date=format:%G-v%V | sort | uniq -c`):

| vecka | datum (ungefär) | commits | vad som pågick |
|---|---|---|---|
| v07 | 9–15 feb | 17 | första fungerande version; genetik, temperatur, årstider, pygame-karta |
| v08 | 16–22 feb | 8 | metabolism med katabolism och anabolism, massa och energi per individ |
| v09 | 23 feb – 1 mar | 2 | dräktighet, loggning |
| *paus* | 2–30 mar | 0 | |
| v14 | 30 mar – 5 apr | 15 | sexuell fortplantning, predation, "manifest" fas 0–1: organism store och grid |
| v15 | 6–12 apr | 7 | diskret flora, världsarkitektur, hydro-skelett |
| *paus* | 9 apr – 27 jul | 0 | sexton veckor |
| v31 | 27 jul – 2 aug | 94 | invariantsvit, huvudlös körning, hexgeometri, näringskretsloppet slutet (28 juli: 32 commits) |
| v32 | 3–9 aug | 132 | växternas livscykel, rörelsen, perceptionen, Steg 7 geologin och vattnet (7001–7024) |
| v33 | 10–16 aug | 22 | 0178–0200: livshistoria, instrumentfel, näringsbalansen |
| *paus* | 14 aug – 18 sep | 0 | fem veckor |
| v38 | 14–20 sep | 52 | CLAUDE.md, numreringen från 0201, jämviktssådd, prestanda |
| v39 | 21–27 sep | 58 | parning, strid, rang; grunddokumenten skrivs (25 sep); dygnsticket (0250) |
| v41 | 5–11 okt | 5 | små rättelser 0253–0257 |
| *paus* | 11 okt – 27 nov | 0 | sju veckor |
| v48 | 23–29 nov | 51 | tarmen och bladen (0258–0263), bilden (0264), ljuset ur instrålningen, Wright, kvävet ur luften |
| v49 | 30 nov – 6 dec | 233 | vatten i mm, ET₀, realtidsbilden (P9), den öppna regionen (P10), planeten, sömnen, timticken, faunans kärna (3 dec 61, 4 dec 62, 5 dec 50) |

Mönstret: **fem skurar och fyra långa pauser**. Skurarna är täta (upp till
60 commits om dagen i december), pauserna är veckor till månader utan en
enda commit. Varje skur börjar med något som ändrar arbetssättet: i juli en
ny plan och patchfiler, i september CLAUDE.md, i november refs/ och
uppdelningen TODO/KRONIKA.

**Planerna.**
- *April:* ett "manifest" i README med faser (fas 0 organism store och grid,
  fas 1 världspassen, fas 2 diskret flora, fas 1.5 världsarkitekturen). Fas
  1.5 påbörjades efter fas 2.
- *Juli:* "Utvecklingsplanen från juli 2026" (står överst i KRONIKA.md), Del
  A målsättningar, Del B status, **Del C Ordningsfrågan**, Del D Steg 0–8.
  Planen konstaterade att "kapacitetsmodellen finns som arrayer och driver
  ingenting" och att världslagret hade "fält utan dynamik och utan
  konsumenter". Ordningsfrågan avgjordes med argument, inte med tidsplan:
  näringskretsloppet före hydro (hydro hade inga konsumenter), och hex före
  ekologin, eftersom kalibreringen annars måste göras två gånger.
  "Cellindexerade fält först, hex omedelbart därefter, all ekologi sedan i
  slutgeometrin." Hex kom på första dagen (28 juli). Stegen fick
  bokstavssuffix i takt med att de delades (Steg 4b–4l, 5a–5i, 6a–6c), och
  Steg 7 geologin och vattnet växte till den tabell där patchloggen
  fortfarande förs. Steg 8 "Acceleration" står kvar som rubrik.
- *29 november:* TODO.md hade vuxit till 9 700 rader med 183 klara och 84
  öppna punkter, "och planen framåt gick inte att läsa ut" (commit aa7943a).
  Den blev KRONIKA.md, och en ny kort plan skrevs: sju arbetspaket P1–P7.
- *2–5 december:* fem paket tillkom, P8–P12. P9 (bilden i realtid) beslutades
  2 december, P10 (den öppna världen) 3 december som "nästa paket", P11
  (planetens landskap) pausades samma dag, P12 (faunans kärna i arrayer)
  beslutades 5 december. Milstolpe M1 (vattnet med enheter) är vid 0417 inte
  genomförd som rapport, fast P2–P3 blev klara 30 november.

**Bakåtsteg och avbrott som syns i loggen:**
- Patchnumreringen avslutades efter 0200 och återinfördes samma dag (19
  september, commit 0e27ceb): "Datum skiljer inte två commits samma dag åt,
  och numren är redan projektets referensmetod."
- Torusen: byggd som hexagonal torus i juli, avvecklad i december (0323–0367)
  efter att bilden visat den och mätningen förklarat den (se 27.2).
- Pygame-viewern: byggd i februari, utfasad 4 december till förmån för
  webbklienten.
- Tidssteget: sekunder (februari–april), månader med 0,02 som steg (från
  29 juli), ett dygn (0250, 26 september), en timme (0398, 5 december).
  Dokumentet om tidssteget kallade 0,02 "ett arv från sekunderna".

**Förankring.** Talen ur `git log`; planerna ur KRONIKA.md (juliplanen) och
commitmeddelandet aa7943a.

## 27.2 Mekanismen som saknades

**Principen** (CLAUDE.md 1): "Bygg aldrig en ny motkraft för att nå ett
önskat utfall — hitta den saknade mekanismen i stället." I praktiken har det
betytt att ett problem ofta löstes någon annanstans än där det syntes, och
att ordningen därför bestämdes av problemen.

**Exempel 1: tarmen krävde blad (0258–0263, 28 november).**
1. 0258–0259: tarmens uppehållstid och genomflöde ur Müller m.fl. 2013
   (`muller-2013` tabell 5), först som instrument i skugga.
2. Försök 0260: aptiten ur tarmen som dynamik. **Alla 80 grundare svalt
   ihjäl inom 1,1 månad i alla fem frön.** Analysen: kostnaderna var inte
   för höga och tarmen inte för liten, eftersom Müllers tal är uppmätta. Det
   som skilde var födans kvalitet: djuren åt plantans medel, mest ved, och
   fick ut en tredjedel. Små växtätare väljer blad. "Den saknade mekanismen
   är troligen urvalet." Försöket drogs tillbaka och committades aldrig
   (diffen sparad i `runs/p260/`).
3. 0260 (numret återanvänt): bladen blir ett tillstånd hos plantan
   (bladunderskottet), bitidentiskt, utan skrivare.
4. 0261: betet tar bladen. 0262: återväxten går till bladen.
5. 0263: aptiten ur tarmen igen, nu med bladen som föda. Faunan överlever i
   tre frön av fem, boomar och kraschar; aptiten behålls "eftersom den nu
   har mekanism och källa", fast den inte reglerar boomen.

En fråga om djurens mage löstes alltså i växternas anatomi.

**Exempel 2: timticken krävde sömn, och sömnen krävde magens fyllnad
(5 december, P5 punkt 5).** Med timtick åt djuren dygnet runt. Sömnen
byggdes (0391), men med timtick föll intaget 34 %, "eftersom magens fyllnad
inte är ett tillstånd". Tarmens fyllnad byggdes (0392), sedan sömnen ur
tvåprocessmodellen (0393, `borbely-1982`, `daan-1984`). Först därefter blev
timticken förval (0398).

**Exempel 3: bilden avslöjade fel i modellen.** Se tabellen i underlaget till
kapitel 25: den uppblåsta bladytan (0264 → 0268), sjöarna som platåer
(0313, ett enhetsfel sedan 0275), fåratröskeln (0314), plantor i havet
(0320, öppen), plantans plats (0416–0417).

**Exempel 4: torusens söm.** Från höjden visade bilden samma sjöar och kullar
om och om igen (användarens observation 3 december). Bilden rättades först
(0322: världen ritas en gång). Mätningen därefter (`docs/varldens-skala.md`
5.2) visade att standardterrängens havsbassäng gjorde sömmen till en ås runt
hela världen: världen var en skål med havet i botten, ett slutet
avrinningsområde, "ett regelbundet gitter av likadana innanhav med 2,7 km
mellanrum". Torusen bar alltså en sluten massbalans, ett genflöde som gick
runt i sig självt och ett hav som skalade med världen. Samma dag beslutades
den öppna regionen och torusens avveckling (P10), och planeten (0329–0330).
Ett visuellt intryck ledde till en ny randmodell.

**Exempel 5: proteser som väntar på sin mekanism.** `ESTABLISH_CROWD` är
"protes för saknad underhållsrespiration — den avvecklas sist, efter
respirationen, en ändring per körning" (CLAUDE.md). Regeln: en heuristik tas
inte bort innan mekanismen som ersätter den finns och är mätt.

**Exempel 6: ett kalibrerat tal ersatt av fysik.** `water_per_kg` var "ett
kalibrerat tal utan enhet som sattes mot ett ljustak som inte längre finns"
(TODO 1). Vattnets pris blev 1 178 kg vatten per kg torrsubstans mot FAO:s
180–300. Det ersattes av vattnet i millimeter (0275) och ET₀ ur
Penman–Monteith (0278–0279), med priset 200 kg/kg. Granskningen 30 november
(`rapporter/2026-11-30-heuristik-granskning.md`) klassade omkring 180
konstanter och regler som A (fysik), B (empiri med källa), C (kalibrerad)
eller D (heuristik).

**Friheter.** Det är inte alltid möjligt: faunans tak `max_antal` står kvar
som teknisk gräns, och flera öppna beslut väntar på användaren (TODO 4).

## 27.3 Dokumenten som minne

Dokumentordningen växte fram steg för steg, varje gång som svar på ett
problem:

| när | vad | problemet det löste |
|---|---|---|
| april | README som "manifest" med faser | en riktning för arkitekturen |
| 28 juli | TODO.md som utvecklingsplan; designskisser i `docs/` | planen och skälen behövde stå någonstans |
| 29 juli | "Överlämning — läget i Steg 4" i planen, "skrivet för att tråden ska vara utbytbar" | att arbetet kunde fortsätta i en ny tråd utan förlust |
| 9 augusti | `docs/scenariers-anatomi.md` (0173) | vad som gör en körning ogiltig |
| 19 september | CLAUDE.md: arbetsordningen, principerna, rökprovet; patchfilerna till `patches/` | ett kontrakt för hur arbetet görs i trädet |
| 19 september | numret i committiteln (`0201: …`) | en referens som tål omskrivning, vilket hashen inte gör |
| 25 september | ett grunddokument per område, tabellen i CLAUDE.md; tolv äldre dokument till `docs/arkiv/`, var och en med raden "Arkiverat 25 september 2026. Gällande: … Historik, inte sanning." 92 hänvisningar flyttades | flera dokument sa olika saker om samma sak |
| 25 september | statusorden *Byggt*, *Mätt*, *Beslutat*, *Förslag*, *Falsifierat* per avsnitt | att skilja det som finns från det som är tänkt eller har fallit |
| 28 november | `refs/` med källorna i fulltext, namnregeln `förstaförfattare-år.pdf`, `refs/README.md` som förteckning (25 källor då; i dag omkring 150 poster, varav 127 med filnamn) | att tal ur litteraturen ska gå att kontrollera |
| 29 november | TODO.md (9 700 rader) delas: KRONIKA.md för historiken, en kort TODO.md för planen | planen gick inte att läsa ut |
| 30 november | `rapporter/` i IMRAD-form; milstolparna M0–M4 | utvärderingar som försök, skilda från sanningen |
| 1 december | regeln om numba-cachen i CLAUDE.md | en näringsläcka i takt med florapasset |
| 2 december | `ideer/` för det som inte är beslutat | tankar (maiarna) som varken var plan eller sanning |
| 4 december | nytt grunddokument: djurens anatomi | ett nytt område |

**Ordningen i dag** (CLAUDE.md): grunddokumentet är sanningen, TODO är planen
och inget annat, KRONIKA är historiken, rapporter är försök ("inte gällande
sanning"), ideer är tankar ("varken plan eller sanning"), refs är källorna.
"Revidera på plats, skriv inte ett nytt dokument bredvid." En ändring är
inte klar förrän dess rad och sektion finns i KRONIKA. Misslyckanden
dokumenteras lika noga som framgångar, "så att den inte prövas om".

**Storleken:** KRONIKA.md är omkring 15 400 rader; grunddokumenten tillsammans
omkring 11 000 rader (största: floran 2 450, synens axlar 1 765, världens
skala 1 698). Tabellen under Steg 7 har omkring 250 överstrukna (klara)
rader.

## 27.4 Att mäta före bygge

**Principen** (CLAUDE.md 2): "Ingen optimering och ingen mekanismändring utan
mätning först. Misslyckanden dokumenteras lika noga som framgångar."

**Exemplet som står i CLAUDE.md: 0117.** Tillväxtkärnan parallelliserades 4
augusti. Mätt på referensmaskinen vid 102 205 plantor blev den en procent
långsammare än den seriella på tolv kärnor. Orsaken var designen själv: varje
reduktion gjordes seriell, och Amdahl med en seriell andel över hälften ger
högst omkring 1,6 gånger. "Den räkningen gick att göra i förväg och gjordes
inte." Tillbakadragen samma dag (0119). Samma mätning visade att
kompileringen gav 1,27 gånger på referensmaskinen mot 2,12 i
utvecklingsmiljön: "Kvoter mellan njit och numpy bär alltså inte mellan
maskiner." Därav regeln att prestandabeslut fattas på mätningar gjorda här,
i realistisk skala.

**Fler mätningar före bygge:**
- Jorddjupet räknades offline (geologin 7.8) innan något byggdes, och
  föll på krav (b).
- Trådsvepet i 0204: parallelliseringen av hydro gav ingenting vid något
  trådantal, och med 24 trådar kostade trådstarten tio gånger svepet.
- Rötterna kring plantans plats (floran 10.12): skillnaden mot dagens regel
  räknas i förväg (63 % täckning mot 100 % vid samma summa), och täckningen
  mäts i ett körande bestånd före bygget.
- 0413: vägkostnaden samlad över alla djur, bitlik men utan mätbar vinst
  (300 → 295 ms per dygn), tillbakadragen.

**Bitprovet** (CLAUDE.md 4): för en ändring som inte ska ändra dynamiken
körs samma frö på ren HEAD och på arbetsträdet, och utskrifterna diffas med
tidtagningen bortfiltrerad. Noll skillnad krävs. Instrumentering och
dynamikändring blandas aldrig i samma commit (princip 3). Fyndet i 0204:
med `fastmath` och parallella loopar berodde banans sista bit på
kärnantalet, "sandlådan med en kärna och den här maskinen med 24 gav olika
banor i sista biten". Bitprovet görs därför mot HEAD med en tråd.

**Två vägar.** Floratillväxten har en numpy-väg som "äger semantiken" och en
numbakärna som ska ge samma resultat (divergens 1e-16). Faunans kropp
likaså sedan 0406 (`Body.step` mot `kropp_karna.py`, jämförda per djur och
tick med `kroppkoll.py`).

**Milstolpar** (TODO 2, beslutat 30 november). En fullständig utvärdering
efter varje ändring skulle göra varje cykel för lång. Därför:
- per ändring: rökprov och bitprov; en dynamikändring får en kort mätning
  med två frön, 50–100 år från jämviktsstarten, och utfallet står i
  commitmeddelandet;
- vid en milstolpe (M0–M4): en utvärdering som försök, omkring 150 år
  (floran ställer in sig på 75–140 år), minst tre frön, skriven som rapport;
- 500 år är aldrig ett regelbundet test, bara ett motiverat experiment
  (M0, 30 november: 500 år tar 4–6 timmar).
- Faunans korta mätningar har låg upplösning: med fyra frön syns bara
  effekter över ungefär 60 %; en effekt på 10 % kräver omkring 150 frön
  (TODO 2, mätt 5 december).

**Rökprovet** är invariantsviten över 90 dygn i `oppen6` (2 160 tick,
omkring 40 s). Invarianterna gäller bland annat näringens, vattnets och
energins bokföring.

> **Formler för referens.**
> ★ Amdahls lag: `S = 1 / ((1 − p) + p/N)`, där p är den parallella andelen
> och N antalet kärnor. Med p = 0,5 blir S högst 2 oavsett N.

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 27.1 | Commits per vecka februari–december, med pauserna | diagram | `git log --format=%ad --date=format:%G-v%V` | går att göra |
| 27.2 | Tarmen och bladen: kedjan 0258–0263 med det tillbakadragna försöket | schema | KRONIKA 0258–0263 | måste ritas |
| 27.3 | Torusen sedd från höjden, och sömnen som ås (höjdprofil) | bild + diagram | `runs/bild3d/fore-hogt.png`, tabellen i varldens-skala 5.2 | delvis finns |
| 27.4 | Dokumentens roller: sanning, plan, historik, försök, idé, källa | schema | CLAUDE.md | måste ritas |
| 27.5 | Amdahl: uppsnabbning mot kärnor för olika seriell andel, med 0117 inlagd | diagram | KRONIKA 0118 | går att göra |
| 27.6 | Tidsstegets historia: sekund, månad/50, dygn, timme | tidslinje | git log, 0250, 0398 | går att göra |

## Ännu inte i modellen

Gäller arbetssättet: M1–M4 är inte genomförda som rapporter; Steg 8
"Acceleration" i juliplanen står som rubrik; beslut som väntar på användaren
står i TODO 4.

## Källor i kapitlet

Ur repot: CLAUDE.md, TODO.md, KRONIKA.md, `git log`, docs/arkiv/, rapporter/.
I refs/ (som exempel på källor bakom mekanismerna): `muller-2013`,
`borbely-1982`, `daan-1984`. Saknas men behövs: en källa för iterativ och
inkrementell utveckling, en för forskningsprogrammering, och en för
Amdahls lag (Amdahl 1967 brukar anges; kontrollera innan den citeras).
