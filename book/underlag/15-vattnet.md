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
