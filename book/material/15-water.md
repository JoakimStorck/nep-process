# 15 Vattnet — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Vart tar regnet vägen? Läsaren ska kunna följa en droppe genom modellen —
in i marken, upp genom en växt eller ut ur markytan, ned till grundvattnet,
ut i en bäck, en sjö eller havet — och förstå varför modellen löser vattnets
väg som en jämvikt varje dygn i stället för att låta det rinna cell för cell.

*Allmänt:* allt vatten räknas i millimeter vattenpelare sedan 0275; en
millimeter över en cell om 100 m² är 100 kg (`docs/geologin-och-vattnet.md`
7.1, *Byggt*). Terrängen och sjöarnas nivåer står kvar i längdenheten 10 m,
och sjöarnas volymer räknas om med 10 000 mm per enhet. Hydrologin går i
världspasset, en gång per simulerat dygn (`hydro.soil_pass`,
`hydro.route_reservoirs`, `World._hydro_pass_terrain`). Vattenbalansen är exakt
av strukturella skäl, med uppmätt drift omkring 10⁻¹⁴ av regnet.

## 15.1 Markvattnet

**I naturen.** Marken är en svamp. Efter ett kraftigt regn dränerar den tills
fältkapaciteten är nådd: den mängd vatten en väldränerad jord håller mot
tyngdkraften. När växterna sedan tar upp vatten binds resten allt hårdare vid
jordpartiklarna, tills vissningsgränsen nås och inget mer går att ta.
Skillnaden mellan fältkapacitet och vissningsgräns, gånger rotdjupet, är det
växttillgängliga vattnet, TAW (FAO-56, `allen-1998`, s. 161–162, ekv. 82).
För en mojord (loam) är skillnaden 0,13–0,18 m³ per m³ jord (tabell 19, s.
144), och betesmarkens rotdjup 0,5–1,5 m (tabell 22, s. 165), alltså 65–270 mm.
Redan före vissningsgränsen kan rötterna inte hämta vattnet tillräckligt
fort; den andel av TAW som växten kan ta utan stress kallas RAW = p · TAW,
med p omkring 0,6 för betesmark (ekv. 83, tabell 22). Jordens textur avgör
mycket: sand håller lite, lera mycket men hårt [allmän kunskap — källa behövs
utöver FAO tabell 19].

**I modellen.** *Byggt* (0275, 0286). Varje landcell har ett markvattenförråd
`soil_water` i mm, en hink med kapaciteten 150 mm (`soil_capacity`, mitten
av FAO:s 65–270). Per dygn (`hydro.soil_pass`, punktvis, utan grannar):

1. Regnet läggs till, gånger cellens orografiska faktor.
2. Den bara marken avdunstar ur ytskiktet (15.2).
3. Det som ligger över kapaciteten perkolerar till cellens grundvatten
   (15.3) — under fältkapaciteten dränerar ingenting, som i FAO-56.
4. Grundvattnet släpper sin andel som avrinning.

Därefter tar växterna sitt (15.2), och vatten som passerar cellen på väg
nedströms kan återinfiltrera (15.4). Havet och dränkta sjöceller har inget
markvatten; när en sjö sjunker blir stranden mark igen. Vid start står
marken på kapaciteten och sjöarna är fulla.

**Läsare:** växterna (vattnets inkomst och stressen under 40 % av TAW,
kapitel 17–18), nedbrytningen (fuktfunktionen, kapitel 16.3) och bilden.

*Mätt:* före enheterna låg markvattnet på 0,40–0,51 av kapaciteten och
följde terrängen svagt; växterna torkade ut sin egen mark mer än terrängen
skilde (skillnaden mot växtlös mark korrelerade 0,92 med biomassan;
geologin 4, *Mätt* 968a195). Efter 0282 låg markvattnets median på 141–143 mm
av 150 i `f6-256` vid 48° N.

**Förankring.** Kapaciteten är FAO-56:s TAW för mojord och betesmark.
Stressens tröskel p = 0,60 är FAO:s för betesmark (tabell 22).

**Friheter.**
- Samma jord överallt: ingen textur, inget jorddjup, inget rotdjup som
  skiljer platser åt. Det är huvudskälet att vattnet varierar svagt i rummet
  (geologin 6, *Mätt*: "platsen äger ingenting").
- Ett enda lager: ingen kapillär uppstigning, inget vatten under rotzonen
  utöver grundvattenmagasinet.
- Allt regn infiltrerar så länge det finns plats; ytavrinning när regnet
  faller fortare än marken suger (Hortons ytavrinning) finns inte, bara
  mättnadsöverskott.
- Ingen snö, ingen tjäle, ingen fördröjd vårflod.
- Vid start står marken på kapaciteten, vilket är ett antagande, inte en
  jämvikt.

**Vägval.** Före 0275 hade vattnet ingen enhet, och talen var satta mot
varandra och mot florans utfall. Mätningen i 7.1a visade att vattnet med
verklig nederbörd var 4–6 gånger för dyrt för växterna och markens kapacitet
2,5 gånger för liten. Det blev arbetspaketen P2–P3.

> **Formler för referens.**
> ★ `TAW = 1000 · (θFC − θWP) · Zr` mm (FAO-56 ekv. 82); 1000 · 0,15 · 1,0 =
> 150 mm.
> Stressen: `Ks = markvatten / ((1 − p) · TAW)` under `(1 − p) · TAW`, p 0,60.

## 15.2 Avdunstning och transpiration

**I naturen.** Vatten lämnar marken på två vägar. *Avdunstning* från
markytan går med full takt så länge ytan är våt, men när ytan torkat faller
den snabbt och kan nästan upphöra inom några dagar (FAO-56, s. 1). FAO
beskriver det med ett ytskikt om omkring 0,10 m: det lättavdunstade (REW,
8–10 mm i mojord) går med full takt, och därefter avtar avdunstningen till
noll när det som alls kan avdunsta (TEW, 16–22 mm) är borta (tabell 19, s.
144; ekv. 71–74). *Transpiration* är vatten som växten tar upp med rötterna och
släpper ut genom klyvöppningarna; nästan allt vatten som tas upp går den
vägen, och bara en liten del används i växten (s. 3). Fördelningen mellan de
två följer bladtäckningen: vid sådd kommer nästan all avdunstning från
marken, vid full täckning över 90 % från transpirationen (s. 3, figur 2).
Växterna betalar vatten för kol: AquaCrop normerar vattnets produktivitet
mot ET₀, så att biomassan är WP* gånger summan av transpiration delad med ET₀;
WP* är 15–20 g/m² för C3-växter och omkring 30 för C4 (`steduto-2012`, ekv. 5
s. 24, s. 240), nästan oberoende av vattenstress när näringen räcker.

**I modellen.** *Byggt* (0276–0279, 0285), enligt FAO-56:s dubbla Kc.

- **Markavdunstningen** (`hydro.soil_pass`): `Kc_max · ET₀ · Kr · (1 −
  bladtäckning)`, med `Kc_max` = 1,20 (FAO ekv. 72). `Kr` följer ytskiktets
  uttorkning `ytans_underskott`: 1 under REW = 9 mm, avtagande linjärt till 0
  vid TEW = 19 mm. Regnet väter ytan och nollar uttorkningen. Bladtäckningen
  är bladens ljusfångst `1 − exp(−0,5 · LAI)`, som floran skriver efter sin
  tillväxt och marken läser nästa dygn.
- **Sjöarna** avdunstar `1,05 · ET₀` från sin yta (FAO tabell 12, öppet vatten
  under 2 m).
- **Transpirationen** (`population.py`, 0285): potentialen vid full täckning
  är `Kcb · ET₀` med Kcb = 0,90 (betesmark 0,80–1,00, FAO tabell 17), och
  under 40 % av TAW begränsar stressfaktorn Ks. Varje kilo torrsubstans
  kostar `ET₀ · 1000 / WP*` kg vatten med WP* = 17 g/m² (0279): 180–290 kg/kg
  på sommaren, omkring 35 på vintern. Detaljerna hör till florans kapitel.

*Mätt, utvecklingen av vattenbudgeten* (`f6-256` på torusen vid 48° N,
två frön, år 90–100, mm per år och landcell; KRONIKA 0275–0286):

| patch | markavdunstning | transpiration | till havet | produktion g/m²·år |
|---|---|---|---|---|
| före 0275 | 434 (81 %) | 95 (18 %) | 2 | 58 |
| 0275 mm, 150 mm hink | 373 (71 %) | 153 (29 %) | 0 | 87 |
| 0276 ytskikt, duggregn | 505 (92 %) | 42 | 0 | 27 |
| 0277 regndagar | 450–459 (85 %) | 62–74 | 0–0,1 | 39–45 |
| 0279 vattnets pris ur ET₀ | 470–478 | 28–33 | 9–15 | 140–161 |
| 0282 nederbördens årstid | 419–431 | 44–45 | 41–55 | 195–198 |
| 0284 fukt och vind | 395–409 | — | 64–78 | 194–198 |
| 0286 grundvattnet | — | 129–146 | 3–6 | 219–226 |

Efter 0290 (kvävet) steg transpirationen till 160–179 mm. En fullständig
budget på den öppna regionen vid 30° N är inte mätt.

**Förankring.** REW, TEW, Kc_max, Kcb, p och sjöarnas Kc är FAO-56; WP* är
FAO 66. Förbehåll i koden: WP* gäller biomassan ovan jord, men här betalar
hela plantan med den (rotandelen omkring 0,55–0,7), så priset per kilo ovan
jord blir högre än källans.

**Friheter.**
- Markavdunstningen följer bara den bara marken; bladens skugga på marken är
  samma tal som ljusfångsten.
- Ingen interception: regn som fastnar på bladen och avdunstar därifrån
  finns inte.
- Transpirationen är en regional potential (en ET₀) fördelad efter varje
  cells täckning och markvatten.

**Vägval.** Tabellen ovan är själva vägvalet: varje rad är en mekanism som
ersatte en kalibrerad konstant, och flera gjorde floran sämre innan nästa
rättade den. Ytskiktet (0276) gjorde ensamt allt värre, eftersom regnet föll
som duggregn varje dag och ytan aldrig torkade; regndagarna (0277) var den
saknade mekanismen. Exemplet visar principen "mekanism före heuristik" i
praktiken.

> **Formler för referens.**
> ★ Den bara markens avdunstning: `E = 1,20 · ET₀ · Kr · (1 − f_täckt)`,
> `Kr = (TEW − D)/(TEW − REW)` för REW < D < TEW (FAO ekv. 72–74).
> Vattnets pris: `ET₀ · 1000 / WP*` kg vatten per kg torrsubstans
> (FAO 66 ekv. 5 omskriven).

## 15.3 Grundvattnet

**I naturen.** Det vatten som perkolerar förbi rötterna fyller grundvattnet,
som långsamt släpper det till bäckarna. Det är därför vattendrag rinner
mellan regnen: basflödet, den långsamt varierande delen av flödet som kommer
ur grundvatten, sjöar, våtmarker och smältande snö (Beck m.fl. 2013,
`beck-2013`, s. 7843–7844). Basflödets avtagande beskrivs som ett linjärt
magasin: utflödet är proportionellt mot förrådet, Q = κ S (ekv. 1, s. 7845).
I 3 394 avrinningsområden världen över var medianen för κ 0,08 per dygn i
tempererat klimat utan torrperiod (Köppen Cf) och 0,05 i klimat med kall
vinter (Df) (tabell 4, s. 7856). κ och basflödets andel hängde främst ihop med
avdunstningsbehovet, snödjupet och mängden ytvatten (sammanfattningen).

**I modellen.** *Byggt* (0286). Varje landcell har ett grundvattenmagasin
`grundvatten` i mm. Perkolationen över fältkapaciteten läggs i det, och
magasinet töms med andelen `1 − exp(−κ · dygn)` per dygn, κ = 0,08 (Beck, Cf).
Uttömningen blir cellens avrinning, som routas nedströms (15.4). Magasinet
ingår i vattenbalansen.

*Mätt (0286)*: grundvattnet höll marken under fältkapaciteten i stället för
att dränera den varje månad. Transpirationen steg, produktionen steg från
192–195 till 219–226 g/m² och år, och kvävet på land med två tredjedelar,
eftersom urlakningen nu bara sker när marken har varit mättad.

**Förankring.** κ är Becks median för Cf, med halveringstiden ln 2 / 0,08 ≈
9 dygn.

**Friheter.**
- Grundvattnet är ett magasin per cell, utan flöde i sidled och utan
  grundvattenyta. Det rinner inte under en vattendelare och kan inte väta en
  dalbotten underifrån.
- Ett κ för alla celler och alla klimat; vid 30° N borde ett annat Köppenband
  gälla.
- Inget djupt grundvatten med år till sekler i uppehållstid.

**Vägval.** Basflödet var tidigare 25 % av hela rotzonens vatten per månad,
utan källa, och tömde marken också under fältkapaciteten. Det ersattes av
magasinet (0286).

> **Formler för referens.**
> ★ `Q = κ · G`, κ 0,08 d⁻¹ (Beck ekv. 1, tabell 4); per dygn
> `q = G · (1 − e^(−κ Δt))`, exakt för magasinet oavsett tidssteg.

## 15.4 Bäckar, sjöar och hav

**I naturen.** Varje punkt på land tillhör ett avrinningsområde, avgränsat
av vattendelare. Vatten rinner utför längs den brantaste vägen, samlas i
allt större fåror och når till sist havet, eller en sänka utan utlopp. Fåror
bildas först när det uppströms området är tillräckligt stort; ovanför är
vattnet ytavrinning och markflöde (Montgomery & Dietrich, citerade i
`perron-2008`, s. 1). Sjöar fyller sänkorna tills vattnet når en tröskel och
rinner vidare, och de fungerar som magasin och fällor för sediment. Jordens
naturliga sjöar över 10 ha är 1,42 miljoner, täcker 1,8 % av landytan, har en
strandlinje fyra gånger havskustens och en median uppehållstid för vattnet
på 456 dagar (Messager m.fl. 2016, `messager-2016`, sammanfattningen). Med de
minsta sjöarna (över 0,002 km²) är de 117 miljoner och täcker 3,7 % av landytan
utanför glaciärerna (`verpoorter-2014`, sammanfattningen och s. 3). Hur stor
del av nederbörden som rinner av beror på klimatet; i ett fuktigt tempererat
klimat är den betydande [allmän kunskap — källa behövs; geologin 7.1a noterar
att källa saknas].

**I modellen.** *Byggt.* Dräneringsnätet (`drainage.build`) räknas **en gång**
när världen skapas, eftersom terrängen är statisk:

1. **Fylld höjd** med prioritetsflod från havet och från randen (omlandets
   bräddhöjder): den lägsta höjd varje cell kan ha och ändå ha en
   icke-stigande väg ut. Där den fyllda höjden är högre än marken ligger en
   sjö.
2. **Flödesriktning** mot den brantaste av de sex grannarna, i fylld höjd.
3. **Topologisk ordning** från källa till mynning (Kahns algoritm), så att ett
   enda svep samlar hela avrinningen.
4. **Sjöarnas hypsometri**: varje sänkas celler sorterade efter höjd med
   kumulativ volym, så att sjöns nivå är en funktion av magasinet.

Varje dygn (`hydro.route_reservoirs`): avrinningen från varje cell skickas
nedströms i den topologiska ordningen. Når den en sjös utlopp går den in i
sjöns magasin, och bara det som rinner över kapaciteten fortsätter. En
landcell som vattnet passerar tar upp det den har plats för, högst 98 mm per
månad (`reinfiltration_max`) — det är så dalar blir blötare än åsar. Det som
når havet är borta (havet är basnivån), och det som når en mynning vid
randen lämnar regionen och bokförs.

Det synliga vattnet är härlett (`hydro.derive_water`): havet står på noll,
sjön på sin magasinsnivå, och en cell är *fåra* om mer än 20 cellers
medelnederbörd passerar den per dygn (`channel_min_upslope`, räknat på årets
medel sedan 0314). Fårans djup är en förenklad Manningform,
`k · (q / √S)^0,4`.

*Mätt:*
- Sjöarna i de gällande regionerna (uträknat för underlaget ur
  `drainage.build`): `oppen6-256` 15,2 % sjö i 515 sjöar, den största 16 ha,
  medianen 3 celler; `oppen6` 18 %. `oppen6-1024-utan-fauna` 29,5 % (0368).
  Verkliga landskap har 1,8–3,7 % och nedisade upp till omkring 10 % (kapitel
  13.4).
- Fårorna var under 18 % av landet alla dagar i tio år och låg i dalarna
  (0314); de växer efter blöta perioder och krymper under torra.
- Sjönivåns enhet saknades 0275–0313, och sjöarna stod 10 000 gånger för högt
  (medeldjup 70 m). Efter rättelsen (0313) var medeldjupet 8 cm och det största
  1,05 m i `f6-256`.
- Avrinningen till havet varierade mellan 0 och 78 mm per år genom P2–P4
  (tabellen i 15.2); i en fuktig region borde den vara större.

**Förankring.** Prioritetsflod och brantaste fall är standardmetoder för
höjdmodeller [allmän kunskap — källa behövs]. Sjöarnas avdunstning är FAO.
Fåratröskeln, Manningkonstanten och återinfiltrationen är kalibrerade.

**Friheter.**
- `reinfiltration_max` = 98 mm/månad är "omräknad, inte härledd": ett tal
  från den enhetslösa tiden gånger skalan 98 mm per enhet.
- `channel_k` och exponenten 0,4 är kalibrerade så att fårornas djup stod
  still vid övergången till mm; fårans bredd modelleras inte.
- Fåratröskeln 20 cellers nederbörd är ett val, uttryckt skalfritt.
- Sjöarna börjar fulla och har inget eget liv (ingen skiktning, ingen is).
- Vatten som lämnar regionen och kommer tillbaka längre bort räknas inte
  tillbaka; ingen flod kommer in över randen.
- Havet är en absorberande rand: inget tidvatten, ingen salthalt, inget
  utbyte tillbaka.
- Sjöandelen är för hög eftersom terrängen inte är eroderad (kapitel 13.4).

**Vägval.** Återinfiltrationen var först en andel per cell, 25 %, och då
fanns 0,3 % av flödet kvar efter tjugo celler och inga fåror kunde bildas.
Med ett absolut tak sugs en liten bäck upp av marken medan en stor flod
korsar en torka, som efemära vattendrag gör (`hydro.py`).

> **Formler för referens.**
> Fårans djup: `d = k · (q / √S)^0,4` längdenheter, q genomflöde i mm·celler
> per dygn, S lutning (golv 0,001).
> Fåra om `q > 20 · P_år · Δt / 12`.
> Sjönivån: tröskelns höjd plus restvolymen delad med den dränkta ytan.

## 15.5 Varför vattnet löses till jämvikt

**I naturen.** Vatten i en bäck rör sig med storleksordningen en halv till
några meter per sekund [allmän kunskap — källa behövs]; det korsar en region
på några kilometer på timmar. Marken, grundvattnet och sjöarna arbetar
däremot på dagar till år: sjöarnas median uppehållstid är 456 dagar
(`messager-2016`), grundvattnets avtagande har halveringstiden omkring nio
dygn (`beck-2013`), och markvattnet styrs av veckor mellan regnen. Naturen har
alltså två tidsskalor i vattnet, en snabb för det som rinner och en långsam för
det som lagras.

**I modellen.** *Beslutat* (`docs/geologin-och-vattnet.md` 1 och 8, beslut 1)
och *Byggt*. Modellen låter det snabba nå jämvikt i varje pass och låter det
långsamma vara tillstånd:

- **Det som rinner** har inget eget tillstånd. Avrinningen routas genom hela
  nätet i ett svep, varje cell rörd exakt en gång, och fåravattnet räknas
  fram på nytt varje dygn ur genomflödet ("kanalvatten är i transit och
  lagras inte").
- **Det som lagras** är tillstånd: markvattnet, ytskiktets uttorkning,
  grundvattnet per cell och sjömagasinet per bassäng.
- **Allt som bara beror på terrängen** är statiskt och räknas en gång: fylld
  höjd, flödesriktning, ordning, lutning, sjöarnas hypsometri,
  vittringsvikten, orografin och temperaturens höjdavdrag. Därför får
  terrängen inte eroderas under körningen.

Ett explicit grannflöde skulle hålla vattnets fart under omkring en cell per
steg; med dagliga steg skulle en flod behöva år på att korsa en region på några
kilometer, en fördröjning som är numerik utan motsvarighet i naturen.
Kostnaden talar också för jämvikten: vid 256 × 256 celler tog ett explicit
grannflöde 2,83 ms per steg mot 0,18 ms för routingen över nätet (Numba,
geologin 1), och hela hydrologin 0,65 ms vid 65 536 celler (0204). Sjöarna är
per bassäng, inte per cell, så de kan inte "darra" kring en tröskel.

Vattenbalansen går ihop av konstruktion: routingen är en ren överföring,
magasinet en ren omfördelning. In är regn, ut är avdunstning, transpiration,
havet och randen. Uppmätt drift: omkring 10⁻¹⁴ av regnet (0326–0330).

**Förankring.** Uppehållstiderna ur Messager och Beck motiverar att sjöar och
grundvatten är tillstånd medan fåran inte är det. Kostnaderna är uppmätta.

**Friheter.**
- Inga översvämningar som förlopp (följer av jämvikten, geologin 9); en
  flodvåg finns inte.
- Världspasset går per dygn, fast ticken är en timme: ett skyfall verkar
  först vid nästa dygnspass.
- Jämvikten förutsätter att vattnet hinner igenom på ett dygn; i en region på
  hundra kilometer är det en gräns som inte prövats.

**Vägval.** Glesningen av hydrologin med en aktiv front, som planerades för
att ett tätt grannflöde skulle bli för dyrt, föll när jämviktslösningen visade
sig kosta mindre än näringens diffusion (`docs/varldens-skala.md` 4.1,
*Falsifierat som behov*).

> **Formler för referens.**
> Routingen: för varje cell c i topologisk ordning,
> `Q[nedströms(c)] += Q[c]` (efter sjöns magasin och återinfiltrationen).
> Balansen: `ΔS_mark + ΔS_grund + ΔS_sjö = P − E_mark − E_sjö − T − Q_hav − Q_rand`.

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 15.1 | Droppens väg: regn → ytskikt → rotzon → grundvatten → fåra → sjö → hav, med modellens fält vid varje steg | schema | geologin 1 (tvålagersdesignen), 4 | måste ritas |
| 15.2 | Jorden som svamp: fältkapacitet, vissningsgräns, TAW och RAW för sand, mo och lera | diagram | FAO-56 tabell 19 | går att göra |
| 15.3 | Ytskiktets uttorkning och Kr: avdunstningen efter ett regn, dag för dag | diagram | `hydro.soil_pass` med REW 9, TEW 19 | går att göra |
| 15.4 | Vattenbudgetens utveckling 0275–0286: staplar för markavdunstning, transpiration och avrinning | diagram | `runs/p275`, `runs/p277`, `runs/p279`, `runs/p0286` (`budget_s*.jsonl`); tabellen ovan | går att göra |
| 15.5 | Ett år i en cell: regn, markvatten, grundvatten och avrinning per dygn | diagram | `runs/p2-budget/probe_vatten.py` eller ny sond | går att göra |
| 15.6 | Basflödets avtagande: linjärt magasin med κ 0,05 och 0,08 per dygn | diagram | `beck-2013` tabell 4 | går att göra |
| 15.7 | Dräneringsnätet i `oppen6-256`: fåror, sjöar, mynningar, uppströms area | bild | `drainage.build` med scenariots terräng; `runs/oppen-vatten/bild.py` (måste anpassas) | går att göra |
| 15.8 | Prioritetsflod och fylld höjd: en sänka fylls till sin tröskel | schema | `drainage._priority_flood` | måste ritas |
| 15.9 | Sjön som magasin: hypsometrin, nivån ur volymen | schema | `drainage` hypsometri, `hydro.lake_levels` | måste ritas |
| 15.10 | Fönstret avgör sjöarna: samma celler i 256² och 1024², med och utan omland | bild | `runs/oppen-vatten/sjoar_i_fonster.py`, `omland.py` | går att göra |
| 15.11 | Landskapet i webbklienten eller `platsbild` med vatten och fuktig mark | bild | `platsbild.py`, web-klienten | går att göra |

## Ännu inte i modellen

- Jordens djup, textur och rotdjup som skiljer platser åt (geologin 7.2–7.8,
  *Förslag*; Heimsaths jämviktsdjup föll på krav (b) i 7.8).
- Grundvattenflöde i sidled och en grundvattenyta.
- Hortons ytavrinning, interception, kapillär uppstigning.
- Snö och vårflod.
- Inflöde över randen från omlandet (`docs/varldens-skala.md` 6).
- Översvämningar som förlopp; vattenväxternas villkor i dränkt mark är
  skissade i `docs/vaxternas-livscykel.md` 10.10.
- `flood_tolerance` är ett fält utan läsare (geologin 10).

## Källor i kapitlet

I refs/: `allen-1998` (FAO-56), `steduto-2012` (FAO 66), `beck-2013`,
`messager-2016`, `verpoorter-2014`, `perron-2008` (fårornas början, citerad).

Saknas men behövs: en källa för avrinningens andel av nederbörden i fuktigt
tempererat klimat (efterlyst i geologin 7.1a); en hydrologisk lärobok för
fältkapacitet, Hortons ytavrinning och flodhastigheter; en källa för
prioritetsflod och flödesriktning i höjdmodeller (t.ex. Barnes m.fl. 2014 —
inte kontrollerad); en källa för ett torrare klimats κ (Köppen B), om
scenariot vid 30° N ska få ett eget.

---

# Fördjupning 6 december: källunderlag

*Källpass för kapitlets fördjupning. Posterna står i `book-extra.bib`.*

Sammanställt 6 december 2026. BibLaTeX-posterna står i `kap15.bib` i samma katalog.

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref eller motsvarande, men ingen text är läst. [ej verifierat mot källan] = sakpåståendet är gängse uppgift eller minneskunskap som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa formler och tal.

**Återanvända nycklar** (finns redan, ingen ny post): `allen-1998`, `beck-2013`, `messager-2016` i `book/references.bib` och `courant-1928` i `book/book-extra.bib`. Posten `beck-2013` saknar DOI i dag; den är 10.1002/2013WR013918 (står i artikelns sidhuvud).

---

## 1. Varför jord håller vatten

**Krafterna.** Heath beskriver kapillariteten som två krafter: kohesion mellan vattenmolekylerna och adhesion mellan vatten och fasta ytor. De flesta porer i korniga material är av kapillär storlek, så vatten dras upp över grundvattenytan till en kapillärfrans (`heath-1983`, s. 16) [läst i fulltext]. Samma källa ger ungefärlig stighöjd: grov sand 125 mm, mellansand 250 mm, finsand 400 mm, silt 1 000 mm (tabell s. 16) [läst i fulltext]. Ju finare por, desto hårdare hålls vattnet.

**Porstorlek och potential** [egen räkning, Young–Laplace med ytspänningen 0,073 N/m; formeln själv är inte läst i någon av källorna här]: sugtrycket som tömmer en por med radien r är 2γ/r. Vid 33 kPa töms porer större än ungefär 9 µm i diameter, vid 1 500 kPa porer större än ungefär 0,2 µm. Vattnet mellan de två gränserna sitter alltså i porer mellan ungefär 0,2 och 9 µm.

**Lera håller mycket men ger lite.** Heaths tabell över porositet, specifik avgivning och specifik kvarhållning (volymprocent, s. 9) [läst i fulltext]: lera 50 / 2 / 48, sand 25 / 22 / 3, grus 20 / 19 / 1, "soil" 55 / 40 / 15. Leran rymmer dubbelt så mycket vatten som sanden men släpper en elftedel så mycket till dränering. För växterna ger FAO-56 typvärden (`allen-1998`, tabell 19, s. 144) [läst i fulltext]: sand θFC 0,07–0,17, θWP 0,02–0,07, tillgängligt 0,05–0,11 m³/m³; lättlera (loam) 0,20–0,30 / 0,07–0,17 / 0,13–0,18; mjälalera (silt loam) 0,22–0,36 / 0,09–0,21 / 0,13–0,19; lera 0,32–0,40 / 0,20–0,24 / 0,12–0,20. Leran håller alltså mest vatten vid fältkapacitet, men mer än hälften sitter under vissningsgränsen; det växttillgängliga vattnet är störst i de mellanfina jordarna och inte i leran. Total tillgänglig mängd: TAW = 1000(θFC − θWP)·Zr (ekv. 82, s. 162) [läst i fulltext].

**Vissningsgränsens historia.** Briggs och Shantz inför termen *wilting coefficient* och definierar den som markens vattenhalt (procent av torrvikt) när bladen först får en bestående minskning av vattenhalten (`briggs-1912`, s. 9) [läst i fulltext]. De anger spännvidden från 1 % i grov dynsand till 30 % eller mer i de tyngsta lerorna (s. 7), och i jämförelseserien 0,9 % i sand till 16,5 % i lerig jord (s. 58). Deras slutsats är att skillnaden mellan växtarter är "much less than have heretofore been supposed" och nästan obetydlig mot jordartens inverkan (s. 73–74). Den indirekta bestämningen: vissningskoefficient = fuktekvivalent / 1,84 (s. 58, 72–73), där fuktekvivalenten är vad jorden håller mot 1 000 g i centrifug (s. 73, not). Talet 15 atmosfärer finns inte hos Briggs och Shantz; det kom med tryckmembranet. Richards och Weaver 1943 (`richards-1943`) är den gängse originalhänvisningen [bara bibliografiskt belagd]. USDA:s handbok 60, redigerad av Richards, säger att 15-atmosfärsprocenten "for all practical purposes" kan användas som index för den permanenta vissningsprocenten, och att gränsen verkar vara en egenskap hos jorden, "substantially independent of the kind of plant" (`richards-1954`, s. 22–23) [läst i fulltext]. 15 atm = 1 520 kPa; "−1 500 kPa" och "15 bar" är avrundningar [egen räkning].

**Fältkapacitetens historia.** Veihmeyer och Hendrickson 1931 (`veihmeyer-1931`) är den gängse originalhänvisningen för begreppet [bara bibliografiskt belagd]. Handbok 60 har "1/3-atmosphere percentage" som laboratoriemetod 30, med extraktionstrycket 345 cm vattenpelare (= 33,8 kPa, s. 109–110), och "1/10-atmosphere percentage" som metod 29; för de sandiga jordarna på Yuma Mesa fann Bureau of Reclamation (1948) att tiondelsatmosfären "satisfactorily approximates" den övre gränsen i fält (s. 23) [läst i fulltext]. Det är belägget för −33 kPa och −10 kPa i sand. Att det var Richards och Weaver 1944 (J. Agric. Res. 69:215–235) som visade sambandet mellan tredjedelsatmosfären och fältkapaciteten är [ej verifierat mot källan]; handboken hänvisar till dem under metoderna 29–31, mer har jag inte kunnat läsa.

**Kritiken: ingen skarp konstant.** Redan handbok 60 är tydlig: den övre gränsen beror på hela profilen (porstorleksfördelning, ledningsförmåga, hur djupt det är uppvätt), och "no generally satisfactory laboratory method has been found" för den; fältprovtagning 1–3 dygn efter genomvätning är bästa metoden (s. 22–23, 110–111) [läst i fulltext]. Tumregeln där: för medelfina till fina jordar är övre gränsen ungefär dubbla nedre gränsen, vilket inte gäller grova jordar (s. 23). FAO-56 definierar fältkapaciteten som det en väldränerad jord håller mot tyngdkraften, "or the amount of water remaining when downward drainage has markedly decreased" (`allen-1998`, s. 161) [läst i fulltext]. Twarakavi m.fl. kallar fältkapaciteten "one of the most commonly used, and yet poorly defined, soil hydraulic properties" och finner att fasta trycknivåer ger "inaccurate results" (`twarakavi-2009`) [läst sammanfattningen]. Assouline och Or talar om "ambiguities and inconsistencies in various ad hoc definitions" och föreslår en jordegen karakteristisk längd i stället (`assouline-2014`) [läst sammanfattningen]. Saxton och Rawls skattar vattenhalterna ur textur och organiskt material ur USDA:s jorddatabas (`saxton-2006`) [läst sammanfattningen]; att de använder just 33 och 1 500 kPa står inte i sammanfattningen och är [ej verifierat mot källan].

Källor: `heath-1983`, `allen-1998`, `briggs-1912`, `richards-1954`, `richards-1943`, `veihmeyer-1931`, `twarakavi-2009`, `assouline-2014`, `saxton-2006`.

---

## 2. Hur avrinning uppstår

**Horton: infiltrationsöverskott.** Horton 1933 (`horton-1933`) [läst sammanfattningen; den handlar om termen "infiltration" och ger inga tal]. Kärncitatet, återgivet av Beven ur Horton 1933, s. 446–447: "Infiltration divides rainfall into two parts ... One part goes via overland flow and stream-channels to the sea as surface-runoff; the other goes initially into the soil ..." (`beven-2021`, s. 851–852) [läst i fulltext hos Beven, alltså i andra hand]. Regn som faller fortare än marken kan ta emot rinner av på ytan. Heath ger storleksordningen på infiltrationen: från omkring 25 mm/h i mogen skog på sandjord till några få mm/h i leriga och siltiga jordar och noll på hårdgjord yta (`heath-1983`, s. 5) [läst i fulltext]. Horton 1945 (`horton-1945`) är [bara bibliografiskt belagd].

**Mättnadsöverskott och variabla källområden.** Hewlett och Hibbert (`hewlett-1967`) [originalet ej läst; allt nedan ur `mcdonnell-2009`, läst i fulltext]. Vid Coweeta svarade bäckarna snabbt på regn "with seemingly no overland flow" utom vid bäckkanten (s. 288). Deras utgångspunkt: börja med antagandet "that all flow is subsurface flow until there is evidence otherwise" (citerat ur originalets s. 277). De gick igenom 200 vattenår från 15 små skogsklädda avrinningsområden; inget gav mer än en tredjedel av sin totala avrinning som snabbflöde, och direktavrinningen kunde vara upp till 50 % av ett skyfalls regn nästan utan ytavrinning (s. 291). Dunne och Black (`dunne-1970`) [läst sammanfattningen]: huvuddelen av stormavrinningen kom som ytavrinning från en liten del av området, där grundvattenytan nådde markytan; vattnet rann där 100 till 500 gånger fortare än i marken, de bidragande ytorna växte och krympte med säsong och under regnet, och underjordiskt flöde var en "relatively minor contributor".

**Vilken dominerar var.** Beven: i många delar av USA "overland flow is just not observed that often" (s. 851); i Appalachernas skogar sågs den "only rarely" (s. 853); vid Coweeta är den "rare, except in the immediate riparian area" (s. 862); vid Hubbard Brook skulle ytavrinning "be rarely observed" (s. 862, not 18). Av regnstatistik och Hortons egna infiltrationsmätningar följer att Horton knappast såg utbredd ytavrinning på sitt eget försöksområde oftare än vart andra till vart femte år (s. 854, med hänvisning till Beven 2004) [läst i fulltext]. Isotop- och kemiseparationer från 1969 och framåt visade att flödestoppen i många områden till stor del är vatten som fanns i marken före regnet (s. 862). Infiltrationsteorin lever kvar särskilt för halvtorra områden (s. 861) och "there are still catchments where the infiltration theory might indeed match" (s. 862), men Beven ger inga mätta andelar för torra och bara landskap, och konstaterar att teorins giltighetsgränser aldrig har bestämts (s. 863) [läst i fulltext]. Att Hortons mekanism dominerar på bar, skorpbildande eller hårdgjord mark i torra klimat är gängse lärobokspåstående men här [ej verifierat mot källan] med mätdata.

**Nyans värd att ha med.** "Variabla källområden" täcker två olika mekanismer. McDonnell: vid Coweeta, med djupt nedskurna sluttningar, var det lite mättnadsytavrinning (källområdet som en förlängning av bäcknätet, underjordiskt flöde), medan Dunne fann betydande mättnadsytavrinning på Sleepers Rivers moräntäckta, mjukt kuperade mark; Hewlett ska ha sagt till Dunne att han "was throwing the field back to Horton" (`mcdonnell-2009`, s. 292) [läst i fulltext].

Källor: `horton-1933`, `horton-1945`, `hewlett-1967`, `mcdonnell-2009`, `dunne-1970`, `beven-2021`, `heath-1983`.

---

## 3. Hur nederbörden på land fördelas

**Avdunstning mot avrinning.** Rodell m.fl., 2000–2010, satellitbaserat och budgetslutet: nederbörd på land 116 500 ± 5 100, evapotranspiration 70 600 ± 5 000, avrinning 45 900 ± 4 400 km³/år (`rodell-2015`, s. 8302) [läst i fulltext]. Det ger 61 % tillbaka till luften och 39 % som avrinning [egen räkning]. Samma artikel återger Oki och Kanaes tal: landnederbörd 111 000 och avrinning 45 500 km³/år (s. 8309–8310), alltså 59 % / 41 % [egen räkning], och Trenberth m.fl. 2011: avrinning 40 000 km³/år, som Rodell finner för låg (s. 8309) [läst i fulltext, i andra hand]. `oki-2006` och `trenberth-2007` själva är [läst sammanfattningen]; sammanfattningarna innehåller inga av talen. Trenberth 2007:s ofta citerade 113 / 73 / 40 tusen km³/år (65 % / 35 %) är [ej verifierat mot källan]. Spridningen mellan studierna är alltså ungefär 59–65 % avdunstning och 35–41 % avrinning.

**Transpirationens andel av evapotranspirationen.**

| studie | metod | T/ET | märkning |
|---|---|---|---|
| `jasechko-2013` | isotoper i stora sjöar och floder | 80–90 %; 62 000 ± 8 000 km³/år | läst sammanfattningen |
| klimatmodeller dessförinnan (enligt Jasechko) | modeller | 20–65 % | läst sammanfattningen |
| `good-2015` | isotopbudget med satellitdata | 64 ± 13 % | läst sammanfattningen |
| `wei-2017` | LAI-regression på platsmätningar, uppskalad | 57,2 ± 6,8 %; ensemblen 42,9–74,9 % (s. 2792, 2798) | läst i fulltext |
| CMIP5 (enligt Wei, s. 2792) | 21 klimatmodeller | 22–58 %, medel 43 % | läst i fulltext, andra hand |
| `schlesinger-2014` | sammanställning av platsmätningar | 61 % (± 15 %) | **ej verifierat mot källan**; bara bibliografiskt belagd |

Wei m.fl. anger hela spridningen i tidigare skattningar som 24–90 % (s. 2792) och förklarar Jasechkos höga tal delvis med ett för lågt interceptionsvärde (s. 2798) [läst i fulltext]. Schlaepfer m.fl. går längre: antagandet att sjöarnas isotoper integrerar hela avrinningsområdets avdunstning "is invalid and leads to substantial errors" (`schlaepfer-2014`, s. 1) [läst i fulltext]. Wei m.fl. finner också att växttypen spelar mindre roll än bladytan: 55–66 % för alla vegetationsklasser utom våtmark, 33 % (s. 2798). Säkert att skriva: växterna står för ungefär 60 % av det som går tillbaka till luften från land, med ett osäkerhetsspann på grovt 45–75 %, och den första isotopskattningen på 80–90 % har inte stått sig.

**Budykos kurva.** Budyko 1974 (`budyko-1974`) [boken ej läst; formeln läst i `donohue-2007`, ekv. 12, s. 985]. Med torrhetsindex Φ = (Rn/λ)/P, alltså tillgänglig energi uttryckt som avdunstning delad med nederbörd:

    E/P = sqrt( Φ · tanh(1/Φ) · (1 − exp(−Φ)) )

(Donohue skriver sista faktorn som 1 − cosh Φ + sinh Φ, vilket är samma sak [egen räkning].) Avrinningsandelen är Q/P = 1 − E/P. Budyko prövade sambandet mot 1 200 medelstora avrinningsområden (> 1 000 km²) och det förklarade omkring 90 % av variationen (`donohue-2007`, s. 985) [läst i fulltext]. Gränserna: E ≤ P (vattenbegränsat, Φ > 1) och E ≤ Rn/λ (energibegränsat, Φ < 1).

Varianter med en fri parameter [alla lästa i fulltext där de anges]:

- Tixeront–Fu (`andreassian-2019`, tabell 1, ekv. 3–4, s. 2340): E = P + E0 − (P^m + E0^m)^(1/m), det vill säga E/P = 1 + Φ − (1 + Φ^m)^(1/m), m > 1. Fu 1981 (Atmos. Sin. 5:23–31) är på kinesiska och bara belagd genom den artikelns litteraturlista; Tixeront 1964 hade samma formel nästan tjugo år tidigare (s. 2339).
- Turc–Mezentsev, som Choudhury 1999 använde: E/P = Φ / (1 + Φ^α)^(1/α), med α = 2,6 för fältytor (~1 km²) och 1,8 för stora bäcken (> 10⁶ km²) (`donohue-2007`, ekv. 13, s. 986).
- Zhang m.fl. 2001: E/P = (1 + wΦ)/(1 + wΦ + 1/Φ), w = 2,0 för skog och 0,5 för gräsmark (`donohue-2007`, ekv. 14, s. 986). Skog avdunstar alltså mer och ger mindre avrinning vid samma klimat.
- `zhang-2004` prövade Fus form mot över 470 avrinningsområden: medelabsolutfel 54 mm, 89 % av variansen förklarad, känsligast för områdets egenskaper kring Φ ≈ 1 [läst sammanfattningen].

Förväntad avrinningsandel Q/P [egen räkning ur formlerna ovan]:

| Φ | Budyko | Fu, m = 2,6 | Choudhury, α = 1,8 |
|---|---|---|---|
| 0,5 | 0,57 | 0,56 | 0,57 |
| 0,7 | 0,44 | 0,44 | 0,45 |
| 1,0 | 0,31 | 0,31 | 0,32 |
| 1,5 | 0,18 | 0,18 | 0,20 |
| 2,0 | 0,11 | 0,12 | 0,13 |
| 3,0 | 0,04 | 0,07 | 0,07 |

Fu med m = 2,6 sammanfaller med Budyko inom två procentenheter för Φ ≤ 2 [egen räkning; att m ≈ 2,6 är den gängse "Budyko-lika" parametern är ej verifierat mot källan]. Observera att världsmedlet 39 % avrinning motsvarar Φ ≈ 0,8 på kurvan.

Källor: `rodell-2015`, `oki-2006`, `trenberth-2007`, `jasechko-2013`, `good-2015`, `wei-2017`, `schlaepfer-2014`, `schlesinger-2014`, `budyko-1974`, `donohue-2007`, `andreassian-2019`, `zhang-2004`.

---

## 4. Vattnets fart

**Bäckar och floder.** Leopold och Maddock, bilaga A (`leopold-1953`, s. 54–55), ger medelhastigheten vid medelvattenföring för ett hundratal amerikanska mätstationer [läst i fulltext]. Av de 65 rader jag kunde läsa maskinellt ur den skannade tabellen och kontrollera mot Q/A ligger hastigheten mellan 0,6 och 4,8 fot/s (0,18–1,5 m/s), med medianen 1,8 fot/s (0,55 m/s); lägst Scioto River vid Circleville, högst Yellowstone vid Billings. (Förbehåll: OCR-läst tabell, 65 av ~100 rader.) Den hydrauliska geometrin: bredd, djup och hastighet växer som potenser av vattenföringen, vid en station med exponenterna 0,26, 0,40 och 0,34 (medel för 20 tvärsektioner, mest halvtorra områden, s. 9), nedströms med 0,5, 0,4 och 0,1 (s. 16 enligt registret; tabellen återges på flera ställen). Schulze m.fl. redovisar uppmätt medelhastighet vid 16 stora amerikanska mätstationer: 0,37 m/s (Humboldt) till 1,38 m/s (Missouri vid Nebraska City), de flesta 0,5–0,9 m/s (`schulze-2005`, tabell 1, s. 134) [läst i fulltext]. En halv meter i sekunden är 43 km per dygn [egen räkning]; Heath anger "10's of kilometers per day" för vatten på markytan (`heath-1983`, s. 5).

**Fynd som går emot intuitionen.** Hastigheten *ökar* nedströms. "Most geomorphologists are under the impression that the velocity of a stream is greater in the headwaters than in the lower reaches"; men ökningen i djup "overcompensates for the decreasing river slope" (`leopold-1953`, s. 14) [läst i fulltext]. Fjällbäcken ser snabbare ut än den är.

**Grundvatten.** Darcys lag med porositeten: v = (K/n)·(dh/dl) (`heath-1983`, s. 25) [läst i fulltext]. Heaths räkneexempel: grov sand, K = 60 m/dygn, lutning 1/1 000, n = 0,20 ger 0,3 m/dygn; lera, K = 0,0001 m/dygn, lutning 1/10, n = 0,50 ger 0,00002 m/dygn, alltså 7 mm per år [omräkningen egen]. Heath: grundvattnets fart "is greatly overestimated by many people"; jämför hellre med vattnet mitt i en mycket stor sjö som töms av en mycket liten bäck (s. 25). Hans översiktstabell (efter L'vovich 1979): atmosfären hundratals km per dygn, vatten på markytan tiotals km per dygn, vatten under markytan meter per år (s. 5). Förhållandet bäck mot sandakvifer är alltså omkring 10⁵ [egen räkning: 43 km/dygn mot 0,3 m/dygn]. Dunne och Black mätte ytavrinning 100–500 gånger snabbare än det ytnära markvattnet (`dunne-1970`) [läst sammanfattningen]. Darcys original från 1856 är inte kontrollerat och har ingen post.

**Uppehållstider.**

- Grundvatten, flödesvägar: nära bäcken tiotals till hundratals fot långa med restider från dagar till några år; de längsta och djupaste årtionden till årtusenden (`winter-1998`, pdf-s. 12; tryckt sidnummer ej kontrollerat) [läst i fulltext].
- Grundvatten, globalt: lagret i de översta 2 km är 22,6 (15,8–29,5) miljoner km³ och omsättningstiden 3,8 (2,7–5,0) tusen år enligt Gleeson m.fl.; äldre globala skattningar ligger mellan 0,6 och 10 tusen år (`befus-2017`, tabell 1, s. 5512) [läst i fulltext; `gleeson-2016` själv bara bibliografiskt belagd]. Omsättningen är mycket ojämn: medianen är 5 ± 3 omsättningar sedan senaste istidsmaximum, men under en tredjedel av landytan har lagret inte hunnit bytas en enda gång (`befus-2017`, s. 5511).
- Floder: ungefär en tredjedel av världens flodvatten är yngre än 2,3 ± 0,8 månader; 254 floder, medel 26 %, median 21 %, flödesvägt 34 %. Samtidigt är medeltransittiderna "years or even decades", och det unga vattnet kommer ur mindre än 0,1 % av grundvattenlagret (`jasechko-2016`, s. 126) [läst i fulltext]. Tryckvågen går fortare än vattnet: flödestoppen mäter "the celerity of hydraulic potentials rather than the velocity of the water itself, which can be orders of magnitude slower" (s. 126).
- Sjöar: medeluppehållstiden för alla naturliga sjöar ≥ 10 ha är 1 834 dygn (5,0 år), medianen 456 dygn; volymvägt 255 år, dominerat av de största; Bajkal 375 år (`messager-2016`, s. 4–5) [läst i fulltext].
- Markvatten och flodfåror (gängse "en till två månader" respektive "ett par veckor"): [ej verifierat mot källan].

Källor: `leopold-1953`, `schulze-2005`, `heath-1983`, `winter-1998`, `befus-2017`, `gleeson-2016`, `jasechko-2016`, `messager-2016`, `dunne-1970`.

---

## 5. Courant–Friedrichs–Lewy

**Originalet.** R. Courant, K. Friedrichs och H. Lewy, "Über die partiellen Differenzengleichungen der mathematischen Physik", Mathematische Annalen 100, 32–74 (1928) — befintlig nyckel `courant-1928` [bara bibliografiskt belagd; tyska originalet ej läst].

**Översättningen.** "On the Partial Difference Equations of Mathematical Physics", IBM Journal of Research and Development 11(2), 215–234, mars 1967 (`courant-1967`) [läst i fulltext]. Redaktörens not (s. 215): översättningen gjordes av Phyllis Fox vid AEC Computing Facility, New York University, och hade tidigare kommit som AEC-rapporten NYO-7689; Eugene Isaacson hade lämnat förslag. 1967 är alltså nytryck av en äldre översättning. Rapportens år (ofta uppgivet som 1956) är [ej verifierat mot källan].

**Vad artikeln säger.** Inledningen (s. 215): för begynnelsevärdesproblemet för hyperboliska ekvationer fås konvergens "only if the ratio of the mesh widths in different directions satisfies certain inequalities which in turn depend on the position of the characteristics relative to the mesh". Avsnitt 2 (s. 228): för vågekvationen u_tt − u_xx = 0 på ett rutnät med tidssteget h och rumssteget kh ligger differensekvationens beroendeområde antingen helt inom differentialekvationens (k < 1) eller omsluter det (k > 1). "From this follows a remarkable fact: if for the case k < 1 one lets h → 0, then the solution to the difference equation in general cannot converge to the solution of the differential equation": ändras begynnelsevärdena nära kanten av det sanna beroendeområdet ändras den sanna lösningen, men differenslösningen ser inte de punkterna [läst i fulltext].

**Två saker som skiljer sig från hur villkoret brukar återges.** (1) Artikeln handlar om *konvergens* och existensbevis, inte om numerisk stabilitet; orden "stabilitet" och "en cell per tidssteg" står inte där. Den moderna formen c·Δt/Δx ≤ 1 (informationen får inte hinna längre än en cell på ett steg) är samma villkor uttryckt för våghastigheten c (här c = 1 och Δx/Δt = k ≥ 1) [egen omskrivning]. (2) Artikeln skrevs 1928 som ren matematik, långt före datorerna; att den blev en stabilitetsregel för beräkningar kom senare [ej verifierat mot källan i detalj]. Räkneexempel [egen räkning]: en grund vågs fart är √(g·h), 3,1 m/s vid 1 m djup; med 100 m celler får tidssteget då vara högst omkring 30 s.

Källor: `courant-1928`, `courant-1967`.

---

## 6. Algoritmerna för höjdmodeller

**Flödesriktning mot brantaste granne (D8).** O'Callaghan och Mark 1984 (`ocallaghan-1984`) [bara bibliografiskt belagd; att metoden kallas D8 efter dem är ej verifierat mot källan]. Jenson och Domingue beskriver förfarandet i detalj (`jenson-1988`, avsnitten "Conditioning procedures" och "Flow directions", s. 1593–1594 i originalets sidräkning; kopian jag läste saknar sidbrytningen) [läst i fulltext]: flödesriktningen för en cell är riktningen mot en av de åtta grannarna, kodad 1, 2, 4 … 128; den väljs som grannen med störst avståndsvägt fall, höjdskillnaden delad med 1 för raka och √2 för diagonala grannar. Flödesackumulationen ger varje cell antalet celler som dränerar till den; celler över ett tröskelvärde bildar bäcknätet (med hänvisning till O'Callaghan och Mark).

**Fyllning av sänkor.** Jenson och Domingue: höjdmodeller "almost always contain depressions that hinder flow routing"; tidigare försök (O'Callaghan och Mark 1984; Mark 1983) *jämnade ut* höjddata, vilket tar bort grunda sänkor men lämnar djupa. Deras bidrag är att fylla varje sänka till den lägsta höjden på dess rand, så att varje cell får en väg ut till kanten, och att göra kedjan fylld modell → riktning → ackumulation till ett standardförfarande [läst i fulltext]. Wang och Liu konstaterar 2006 att "nearly all GIS and hydrologic software packages" använder den metoden (`wang-2006`) [läst sammanfattningen].

**Planchon och Darboux 2002** (`planchon-2002`) [läst sammanfattningen]: vänder på saken. I stället för att fylla sänkorna gradvis dränks hela ytan först under ett tjockt vattenlager, och sedan tas överskottet bort. "Only a few tens of code lines"; praktisk tid ~N^1,2, teoretisk N^1,5, mot N² för äldre metoder; sänkorna kan ersättas med en yta som är antingen exakt horisontell eller svagt lutande, det senare för att få ut ett dräneringsnät. Barnes m.fl. noterar att den snabba varianten är invecklad (48 konstanter, rekursion, fyrdubbelt nästlad loop) (`barnes-2014`, förtryckets s. 2) [läst i fulltext].

**Prioritetsflod.** Wang och Liu 2006 (`wang-2006`) [läst sammanfattningen]: begreppet *spill elevation* och en minsta-kostnad-sökning; flödesvägar och vattendelare bestäms i ett enda pass; O(N log N); över 30 gånger snabbare än Jenson–Domingue. Barnes, Lehman och Mulla 2014 (`barnes-2014`) [läst i fulltext, arXiv-versionen]: namnger algoritmen Priority-Flood och visar att den hade beskrivits oberoende av många. Översvämma modellen inåt från kanterna med en prioritetskö ordnad på höjd; den lägsta cellen tas alltid först. Tabell 1 (s. 3) räknar upp föregångarna: Ehlschlaeger 1989 var först med idén (O(n²)), Vincent och Soille 1991 för vattendelare i heltalsbilder, Soille och Gratin 1994 först med sänkfyllning, Wang och Liu 2006 första flyttalsvarianten. Barnes bidrag: optimal för både heltal (O(n)) och flyttal (O(n log n)); en förbättring med vanlig kö inne i sänkorna ger O(m log m), m ≤ n, och upp till 37 % kortare körtid; pseudokoden är 20 rader. Varianten som ger varje cell en garanterad D8-riktning ut till kanten tillskriver Barnes Metz m.fl. 2010–2011.

Källor: `ocallaghan-1984`, `jenson-1988`, `planchon-2002`, `wang-2006`, `barnes-2014`.

---

## 7. Mannings formel

**Vad den relaterar.** Medelhastigheten i en öppen fåra till hydraulisk radie, lutning och skrovlighet. I SI-enheter: v = (1/n)·R^(2/3)·S^(1/2), med v i m/s, R hydraulisk radie i m, S lutning i m/m (`schulze-2005`, ekv. 1, s. 133, där kallad Manning–Strickler) [läst i fulltext]. I fot-enheter står faktorn 1,486 framför, och S är energilinjens lutning (`arcement-1989`, ekv. 1, s. 1) [läst i fulltext]. Leopold och Maddock använder samma formel med djupet i stället för R, eftersom de är ungefär lika i naturliga flodsektioner (`leopold-1953`, ekv. 4, s. 14).

**Skrovligheten n.** Basvärden (`arcement-1989`, tabell 1, s. 4) [läst i fulltext]: sandbädd 0,012–0,026 efter kornstorlek 0,2–1,0 mm; betong 0,012–0,018; grovsand 0,026–0,035; grus 0,028–0,035; klappersten 0,030–0,050; block 0,040–0,070. Naturliga vattendrag: 0,015–0,07 under bräddfull vattenföring, upp till 0,25 för flöde över svämplanet (`schulze-2005`, s. 134, efter Fread 1993).

**Djupet i en bred fåra** [egen härledning ur formeln ovan]: i en fåra mycket bredare än djup är R ≈ h, och flödet per breddmeter är q = v·h = (1/n)·h^(5/3)·S^(1/2). Löst för djupet:

    h = (q·n/√S)^(3/5)

Djupet växer alltså med flödet upphöjt till 0,6, och hastigheten med q^0,4. Exempel [egen räkning]: q = 1 m²/s, n = 0,035, S = 0,001 ger h = 1,06 m och v = 0,94 m/s, i linje med de uppmätta flodhastigheterna under 4. Jämför Leopold och Maddocks empiriska exponent 0,40 för djupet mot vattenföringen vid en station, där även bredden ändras (s. 9).

**Historien.** Manning 1891 (`manning-1891`) och Chow 1959 (`chow-1959`) är [bara bibliografiskt belagda]. Enligt en historik på San Diego State Universitys webbplats (https://ponce.sdsu.edu/manning_history.html, läst via sammandrag 6 dec 2026, ingen bib-post) lade Manning fram formeln för Institution of Civil Engineers of Ireland den 4 december 1889, 73 år gammal; den trycktes 1891; han ogillade den själv, bland annat för att den var dimensionellt inkorrekt, och föreslog en annan; formen med 1/n spreds genom senare läroböcker (King 1918). Att Gauckler (1867) och Hagen hade formeln före Manning är [ej verifierat mot källan].

Källor: `manning-1891`, `chow-1959`, `arcement-1989`, `schulze-2005`, `leopold-1953`.

---

## 8. Köppenklass och basflödets recessionskonstant

Källa: `beck-2013`, läst i fulltext ur `refs/beck-2013.pdf`.

**Definitionen** (s. 7846–7847, ekv. 1–4): linjär reservoar, Q(t) = k·S(t), vilket ger Q(t) = Q(t−1)·exp(−k); k har enheten d⁻¹ och är "the rate of base flow decay". Stort k betyder snabb avklingning. Underlaget är 3 394 avrinningsområden; kartorna är skattade med neurala nät ur klimat och terräng, och tabell 4 ger medianen av de *globala kartorna* per klimattyp, inte av mätstationerna (s. 7852).

**Tabell 4, s. 7856: median av BFI och k för Köppen–Geigers huvudtyper.** Halveringstiden ln 2/k är [egen räkning].

| klimattyp | BFI (–) | k (d⁻¹) | halveringstid (dygn) |
|---|---|---|---|
| Af tropisk, regnskog | 0,77 | 0,05 | 14 |
| Am tropisk, monsun | 0,74 | 0,06 | 12 |
| Aw tropisk, savann | 0,71 | 0,08 | 9 |
| **BW torr, öken** | 0,49 | **0,27** | 2,6 |
| **BS torr, stäpp** | 0,57 | **0,17** | 4,1 |
| **Cs tempererad, torr sommar** | 0,65 | **0,09** | 7,7 |
| **Cw tempererad, torr vinter** | 0,67 | **0,07** | 9,9 |
| **Cf tempererad, ingen torrtid** | 0,63 | **0,08** | 8,7 |
| Ds kall, torr sommar | 0,77 | 0,05 | 14 |
| Dw kall, torr vinter | 0,74 | 0,07 | 9,9 |
| Df kall, ingen torrtid | 0,74 | 0,05 | 14 |
| ET polar, tundra | 0,64 | 0,05 | 14 |
| EF polar, frost | 0,70 | 0,04 | 17 |

Tabellen har bara tvåbokstavsnivån; underklasserna (Csa, Cfb och så vidare) står inte där. Texten (s. 7852): k går från 0,04 (EF) till 0,27 (BW), BFI från 0,49 (BW) till 0,77 (Ds). De torra klasserna har alltså tre till fem gånger snabbare avklingning än de fuktiga, och de subtropiska C-klasserna ligger samlade kring 0,07–0,09. Förbehåll som artikeln själv anger (s. 7857): k skattas sämre än BFI (test-R² 0,53 mot 0,65, tabell 2), varierar något med säsong, och beror på flödet om recessionen är olinjär.

---

## Alla nycklar

| nyckel | läge | ämne |
|---|---|---|
| `allen-1998` (befintlig) | läst i fulltext (tabell 19, s. 144; s. 161–162) | 1 |
| `andreassian-2019` | läst i fulltext | 3 |
| `arcement-1989` | läst i fulltext (s. 1, 4) | 7 |
| `assouline-2014` | läst sammanfattningen | 1 |
| `barnes-2014` | läst i fulltext (arXiv-versionen) | 6 |
| `beck-2013` (befintlig) | läst i fulltext | 8 |
| `befus-2017` | läst i fulltext (s. 5511–5512) | 4 |
| `beven-2021` | läst i fulltext | 2 |
| `briggs-1912` | läst i fulltext (OCR-text; s. 7, 9, 58, 72–74) | 1 |
| `budyko-1974` | ej läst; formeln i andra hand | 3 |
| `chow-1959` | ej läst | 7 |
| `courant-1928` (befintlig) | ej läst (tyska originalet) | 5 |
| `courant-1967` | läst i fulltext (s. 215, 228) | 5 |
| `donohue-2007` | läst i fulltext (s. 983–987) | 3 |
| `dunne-1970` | läst sammanfattningen | 2, 4 |
| `gleeson-2016` | ej läst; tal i andra hand | 4 |
| `good-2015` | läst sammanfattningen | 3 |
| `heath-1983` | läst i fulltext (s. 5, 9, 16, 25) | 1, 2, 4 |
| `hewlett-1967` | ej läst; i andra hand via McDonnell | 2 |
| `horton-1933` | läst sammanfattningen; citat i andra hand via Beven | 2 |
| `horton-1945` | ej läst | 2 |
| `jasechko-2013` | läst sammanfattningen | 3 |
| `jasechko-2016` | läst i fulltext (s. 126) | 4 |
| `jenson-1988` | läst i fulltext (kopia utan sidbrytning) | 6 |
| `leopold-1953` | läst i fulltext (s. 9, 14, 54–55) | 4, 7 |
| `manning-1891` | ej läst | 7 |
| `mcdonnell-2009` | läst i fulltext | 2 |
| `messager-2016` (befintlig) | läst i fulltext (s. 4–5) | 4 |
| `ocallaghan-1984` | ej läst | 6 |
| `oki-2006` | läst sammanfattningen; tal i andra hand via Rodell | 3 |
| `planchon-2002` | läst sammanfattningen | 6 |
| `richards-1943` | ej läst | 1 |
| `richards-1954` | läst i fulltext (s. 22–23, 109–111) | 1 |
| `rodell-2015` | läst i fulltext (s. 8302, 8309–8310) | 3 |
| `saxton-2006` | läst sammanfattningen | 1 |
| `schlaepfer-2014` | läst i fulltext (s. 1) | 3 |
| `schlesinger-2014` | ej läst | 3 |
| `schulze-2005` | läst i fulltext | 4, 7 |
| `trenberth-2007` | läst sammanfattningen | 3 |
| `twarakavi-2009` | läst sammanfattningen | 1 |
| `veihmeyer-1931` | ej läst | 1 |
| `wang-2006` | läst sammanfattningen | 6 |
| `wei-2017` | läst i fulltext | 3 |
| `winter-1998` | läst i fulltext (ett stycke) | 4 |
| `zhang-2004` | läst sammanfattningen | 3 |

Utan bib-post, eftersom de bibliografiska uppgifterna inte gick att kontrollera tillräckligt: Richards och Weaver 1944 (J. Agric. Res. 69:215–235; sedd bara i en sökträffs utdrag och som hänvisning i handbok 60), Fu 1981 (bara ur Andréassian och Saris litteraturlista), Tixeront 1964, Darcy 1856, Veihmeyer och Hendrickson 1949 (Soil Science 68:75–94 finns i Crossref som 10.1097/00010694-194907000-00007 men är inte läst och behövs inte).

## Påståenden jag inte lyckades belägga

1. Att Veihmeyer och Hendrickson 1931 definierar fältkapaciteten med de ord som brukar citeras, och att de själva skrev att den inte är en konstant. Inte läst; förlaget stänger artikeln.
2. Att Richards och Weaver (1943, 1944) är de som knöt 15 atmosfärer till vissningsgränsen och en tredjedels atmosfär till fältkapaciteten. Handbok 60 belägger att båda trycken var laboratoriestandard 1954 och hänvisar till dem, men originalen är inte lästa.
3. Att Saxton och Rawls 2006 definierar fältkapacitet och vissningsgräns som 33 och 1 500 kPa, och deras texturtabell. Bara sammanfattningen läst.
4. Trenberth m.fl. 2007: 113 / 73 / 40 tusen km³/år. Oki och Kanae 2006: evapotranspiration 65 500 km³/år och uppehållstider för flodvatten och markvatten. Inga av talen står i sammanfattningarna; Oki och Kanaes nederbörd och avrinning är belagda i andra hand via Rodell.
5. Schlesinger och Jasechko 2014: 61 % (± 15 %) transpiration och 39 ± 10 % av nederbörden. Förlagssidan svarade 403 och ingen öppen kopia hittades.
6. Mätta belägg för att infiltrationsöverskott dominerar i torra, bara eller skorpbildande landskap. Beven nämner halvtorra områden som teorins hemvist men ger inga tal.
7. Horton 1945 (ytavrinningens roll för erosion och dräneringsnätens lagar): inte läst.
8. Att "D8" härstammar från O'Callaghan och Mark 1984. Jenson och Domingue hänvisar till dem för utjämning av sänkor och för tröskeln på flödesackumulationen, inte uttryckligen för åttagrannarsregeln.
9. Gleeson m.fl. 2016: andelen modernt grundvatten (under 50 år; gängse uppgift under 6 %). Bara totalvolymen är belagd, i andra hand.
10. Budyko 1974 i original, och att Fu-parametern 2,6 är den vedertagna Budyko-lika.
11. Manning 1891: band och sidor (20:161–207) vilar på en bibliotekskatalog som jag bara såg som sökträff; Gauckler och Hagen som föregångare.
12. Årtalet för AEC-rapporten NYO-7689 och när CFL-villkoret först kallades ett stabilitetsvillkor.
13. Darcys storleksordningar i original; kapillärformeln (Young–Laplace) ur en läst källa. Porstorlekarna 9 och 0,2 µm är egen räkning.
14. Tryckt sidnummer i Winter m.fl. 1998 (bara pdf-sidan 12 är noterad).
