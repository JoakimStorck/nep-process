# Bokens plan och vad den kräver av modellen

*Påbörjad 6 december 2026. Status: **Förslag** — ett resonemang som
användaren och Claude skriver färdigt tillsammans. Inget här är beslutat,
och inget arbetspaket i `TODO.md` är ändrat. Det som beslutas förs in i
`TODO.md` (arbetet) och i områdets grunddokument (designen).*

## 1. Bokens idé

Boken är en redogörelse för **hur världen fungerar som system**, med
simuleringen som det sammanhållande greppet som för berättelsen framåt: för
varje del av världen berättas först hur den fungerar i naturen, sedan hur
modellen bygger den, och sist vad modellen visar när den prövas mot fältet.

Boken blir därmed **modellens viktigaste dokumentation**. Den går inte
igenom koden. Den förklarar världen och redovisar en modell som låter oss
pröva förklaringen. Grunddokumenten i `docs/` finns kvar för den som ändrar
koden.

Av det följer arbetsordningen: **bokens plan säger vad modellen behöver
kunna.** Ett kapitel som ska resonera om något kräver att modellen har
mekanismen, eller att boken öppet säger att den saknas.

## 2. Varför en plats inte räcker

Nästan varje samband som kapitlen bygger på är en kurva över klimat:
avrinningens andel mot torrheten (Budyko, kapitel 15), grundvattnets
tömning per klimatklass (Beck, kapitel 15), produktionen mot regnet,
kroppens värmeförlust mot temperaturen. En värld ger en punkt på varje
kurva. Då kan modellen bara ha rätt eller fel nivå, och nivån är ofta fel
av ett känt skäl (bladytan är en tiondel av en ängs).

Med flera världar prövas modellen på **riktningen**: ger mer regn mer
avrinning, mer produktion och en större andel genom växterna? Det är ett
hårdare prov, och det ger boken något att resonera om: samma delsystem
under olika villkor.

## 3. Världarna

**Regeln:** varje värld tar sol, temperatur, regn, regndagar, regnets
årstid och jord från **samma verkliga plats**. Det löser dagens blandning
(sol för 30° N, normaler för 46–50° N). Världarna kan vara fönster på
samma planet, eftersom läget redan är en parameter i scenariofilen.

**Urvalet** bör spänna två axlar, torrhet och årstid, eftersom det är längs
dem modellen har eller kan få mekanismer. Ett förslag att utgå från:

| | värld | läge, ungefär | vad den låter boken resonera om |
|---|---|---|---|
| A | fuktig tempererad: äng och lövskog | 48–52° N, kustnära | ljuset som gräns, träd mot gräs, vattnets överskott |
| B | stäpp eller prärie | 45–50° N, inland | vattnet som gräns, kall vinter, gräsmarkens djur |
| C | savann | 10–15° N | regntid och torrtid, träd och gräs tillsammans, törst och vandring |
| D | halvöken | 25–30° N | vatten som händelse, torkans växter, djur som måste nå vatten |
| E | taiga eller tundra | 60–68° N | snö, tjäle, kort säsong, kroppens värme |

- Tre världar räcker för att börja: **A, B och D** ligger på
  torrhetsaxeln och kräver minst nytt. C och E kommer till när träd, törst
  och snö finns.
- Dagens värld vid 30° N är i praktiken en torr gräsmark med lånat regn.
  Den ersätts av B eller D.
- Tropisk regnskog föreslås inte: den kräver mest (skiktad krona,
  artrikedom) och ger boken minst nytt resonemang utöver A.
- [Att belägga innan det skrivs i boken: Whittakers diagram över biom mot
  temperatur och nederbörd som bokens karta över världarna.]

## 4. Vad bokens kapitel kräver av modellen

Läget är hämtat ur grunddokumenten och `TODO.md` den 6 december (0434).

### Floran (kapitel 17–19)

| krav | världar | läget i modellen | var det står |
|---|---|---|---|
| Bladytan och produktionen på rätt nivå | alla | bladarealindex 0,5 mot 4–7; produktion ovan jord en tiondel | `docs/vaxternas-livscykel.md` 10.6a |
| Höjd, stam och krona; höjdgränsen bort | A, C, E | höjden stoppad (steg 4); *Förslag* | 10.3; P6 punkt 2 |
| Gräs, buske och träd ur samma storheter, ingen växtklass | A, C, E | *Förslag* | 10.11; P6 punkt 5 |
| Bladens ekonomi: snabb mot sparsam | alla | *Förslag* | P6 punkt 1 |
| Vintervila och lövfällning | A, B, E | saknas; tillväxten är jämn över året | 10.6a (årstiden) |
| Torkans strategier: djupa rötter, vila i torrtid | B, C, D | saknas | — |
| C4-gräs | C, D | finns bara som ett tal i en källa | — |
| Kvävets kvarhållning (humus) | alla | *Förslag* | P4 |

### Vattnet och marken (kapitel 14–16)

| krav | världar | läget | var det står |
|---|---|---|---|
| Jordens textur och djup skiljer platser åt | alla | samma jord överallt; *Förslag* | P7 |
| Snö, tjäle och vårflod | B, E | saknas | — |
| Skyfall och ytavrinning på torr mark | D | saknas; regnet sprids över dygnet | kapitel 15 |
| Grundvattnets tömning per klimat | D | en konstant, satt för fuktigt tempererat | kapitel 15 |
| Väder mellan år | B, D | samma klimat varje år | — |
| Sjöarnas andel | alla | 15 % mot 2–4 % | kapitel 13; P11 |

### Djuren (kapitel 20–24)

| krav | världar | läget | var det står |
|---|---|---|---|
| Vätskebalans: kroppsvatten, dryck, födans vatten | C, D | *Förslag* | `docs/metabolismen.md` steg 4 |
| Törsten som anspråk; djuren söker vatten | C, D | *Förslag* | steg 5 |
| Avdunstningskylning i värme | C, D | *Förslag* | steg 6 |
| Isolering som ärftligt drag (päls), inte bara späck | B, E | isoleringen följer fettet | `docs/metabolismen.md` (värmen) |
| Vandring mellan vatten och bete, och med årstiden | C, D | betesvandring finns, vatten som mål saknas | `docs/synens-axlar.md` |
| Bete på träd: räckvidden avgör | A, C | betet når djurets höjd | P6 punkt 6 |
| Rovdjur som egen nisch | valfritt | predationen finns i koden, grundarna är växtätare (0370) | — |

### Det som boken kan redovisa som saknat

Eld (formar savannen), människan, havet, och allt under en cells storlek.
De nämns som friheter. Eld bör prövas mot källorna innan C skrivs: saknas
den, bör boken säga vad modellens savann därför inte kan visa.

## 5. Vad världarna ger boken

- **Ett återkommande grepp i del III:** varje kapitel slutar med samma
  mekanism i tre till fem världar, i en tabell eller figur.
- **Facit per värld är också modellens provsvit.** En tabell per värld,
  modell mot fält för varje storhet, körs vid varje milstolpe och är samma
  tabell som står i boken. Figurerna ritas av skript ur körningarna, så att
  de görs om när modellen ändras.
- **Samma grundare, olika världar.** Samma arvsmassa sås i varje värld, och
  efter hundra år har den blivit olika växter och djur. Det knyter ihop del
  II (evolution i datorn) med del III och är bokens starkaste demonstration.

## 6. Ordningen, som förslag

1. **Floran i en värld:** bladytan, höjden och bladens ekonomi. Bladytan är
   det största kända felet och drabbar alla världar, så den kommer först.
2. **Världarna som scenarier** med positionsregeln, och facit per värld.
   Här syns vad varje värld sedan kräver.
3. **Vattnet per klimat:** jorden per plats, snö, skyfall.
4. **Djurens vatten och värme:** vätskebalans, törst, kylning, päls.
5. **Utvärdering:** omkring 150 år per värld med minst tre frön, som
   rapport. Därefter **fryses bokversionen** av modellen.

Kostnaden är maskintid: floran svänger in på 75–140 år, och 150 år i
referensvärlden tar omkring tio timmar. Världarna bör vara små, och den
fulla utvärderingen görs bara vid milstolpar.

## 7. Det som inte behöver vänta

- Del I och II, förordet och kapitel 27–28.
- Naturvetenskapen i del III: fördjupningen kapitel för kapitel med ett
  källpass först (kapitel 15 är gjort, 13 och 14 pågår).
- Öppningsbilder och figurer som inte beror på körningar.
- Intervjuerna kapitel för kapitel, när användaren vill.

Modellrutorna i del III hålls korta tills världarna finns, eftersom de
skrivs om då.

## 8. Beslut som väntar

1. Vilka världar, och hur många från början?
2. Namngivna verkliga platser som förlagor, eller typer?
3. Vad måste fungera innan bokversionen fryses: riktningen längs axlarna,
   eller också nivåerna?
4. Går bokens krav före den pågående ordningen i `TODO.md` (P12 och
   framåt), eller vävs de in?
