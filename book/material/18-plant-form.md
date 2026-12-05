# 18 Plantans form — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

*Huvudkällor i repot: `docs/vaxternas-livscykel.md` 3.3–3.5, 7.5, 10.1,
10.3, 10.5, 10.11–10.11c, 10.12; KRONIKA 0124, 0270, 0341–0346, 0351–0353;
rapporten `rapporter/2026-11-30-floran-500-ar.md` 3.2; koden
`phenotype.py` (rad 1310–1500: `stjalk_styvhet`, `skott_stod`,
`skott_tabell`, `skott_hojd`), `population.py` (`_inkomst_flora_numpy`
avsnitt 1–3, `_tillvaxt_flora_numpy` avsnitt 1).*

## Kapitlets bärande fråga

Varför en växt ser ut som den gör: hur mycket den lägger i rötter och hur
mycket i skott, hur hög den blir, och vad det kostar att stå upp. Läsaren ska
förstå att formen är en kompromiss mellan resurser som ligger på olika ställen
(ljuset uppe, vattnet och kvävet nere) och att höjden är ett spel mot
grannarna, och se hur modellen bygger en planta ur mekanik: en stjälk som
måste bära sina blad, och en planta som är många sådana stjälkar.

---

## 18.1 Rot eller skott

**I naturen.** En landväxt hämtar sina resurser på två ställen som inte kan
nås av samma organ: kolet och ljuset ovan jord, vattnet och kvävet under.
Rötterna lever helt på bladens kol, bladen helt på rötternas vatten och
näring. Brouwer beskrev 1963 balansen som en **funktionell jämvikt**
(`brouwer-1963`, s. 31–33 i årsboken):

- Vid kvävebrist använder roten själv det mesta av det kväve den tar upp, och
  skottet hämmas först: "little nitrogen and/or phosphorus shows relatively
  much root and little shoot growth" (s. 32).
- Vid god tillgång händer det omvända, och jämvikten nås genom en
  överslängsreaktion, en svängning kring den nya nivån (s. 32).
- Det är plantans eget förråd av nitrat och inte halten i marken som avgör
  (s. 32), och vattnet verkar på samma sätt som kvävet (s. 33).
- Störs jämvikten, till exempel genom avbetning, ställer plantan in en ny
  (s. 32, fig. 5).

Bloom, Chapin och Mooney (1985) gav samma idé en ekonomisk form: en växt
bör fördela sin tillväxt så att den blir **lika begränsad av alla resurser**,
och fortsätta bygga blad eller rötter tills marginalintäkten är lika med
marginalkostnaden (`bloom-1985`, förutsägelse 2–3, s. 368). Det är motsatsen
till Liebigs minimilag som beskrivning (kapitel 19): en anpassad växt har
ingen ensam bristvara.

Poorters metaanalys (2012) gav storleksordningarna och en viktig reservation:
bladens andel av plantans massa ökar mest med näringen och minskar mest med
ljuset, och täta bestånd ger mer stam, men **"plants generally are less able
to adjust allocation than to alter organ morphology"** — variationen i
bladens massandel är oftast mindre än variationen i bladyta per massa
(`poorter-2012`, sammanfattningen s. 30). Rötternas omsättning är snabb: fina
rötter i gräsmark omsätts med 53 % per år (`gill-2000`, sammanfattningen), och
levande och döda fina rötter har samma kvävehalt, så rötterna återtar knappt
något kväve innan de dör (`gordon-2000`).

I gräsmark ligger det mesta av produktionen under jord: rötternas andel är
0,46–0,95 (`scurlock-2002`, tabell 5 och texten intill).

**I modellen.** *Byggt.*

- **Rotandelen ρ är ett ärftligt drag** (`_T_ROOT_ALLOC`, 0,02–0,98), fast
  under livet. Varje tillskott av vävnad delas `ρ : 1 − ρ` på rot och skott,
  så kroppens sammansättning är integralen av besluten
  (`docs/vaxternas-livscykel.md` 3.8).
- **Rotarean** är plantans anspråk på cellens mark:
  `A_rot = 6,7 · rot · (1 − s) / B_K` i cellareor. Andelen av cellens näring
  är `min(A, 1) / max(1, ΣA i cellen)`: under ΣA = 1 finns obesatt mark, över
  den späds alla lika. Det som når utanför cellen sprids jämnt på de sex
  grannarna (3.3).
- **Näringsupptaget** är det minsta av rötternas förmåga (`uptake_capacity ·
  0,03 · A_rot · grind(T) · dt`), plantans andel av cellens fria kväve och
  behovet upp till vuxenmassan (3.4).
- **Vattnet** delas efter bladen, inte rötterna (kapitel 17.4). Rötterna
  vinner alltså vatten bara indirekt: fler rötter ger mer kväve, mer kropp och
  fler blad.
- **Efter betning** har plantan mer rot än sin egen ρ, och överskottet fälls
  med högst `flora_root_dieback = 0,1` per månad (0124).
- **Rötterna andas** (fina rötter, 0293) och omsätts som resten av den
  labila vävnaden.

*Mätt:*

- Rotandelen har ett inre optimum och svarar på vilken resurs som binder
  (0065; 7.5).
- I 500-årsförsöket steg rotandelen **utan broms**, 0,014 per sekel genom
  hela körningen, till 0,76; bladarean sjönk i samma takt, och ljuset band
  under 2 % av plantorna, bara kring vintersolståndet. Bromsen finns i
  mekanismen men verkade inte i ett så glest bestånd (rapporten 3.2, 4).
- När vattnet flyttades till kolets inkomst (0270) blev rotandelen positivt
  vald i alla vattenkvintiler (β 0,011–0,044 mot ≤ 0,008 förut;
  `runs/selektion`, 10.6).
- När rötterna började andas (0293) föll rotandelen från 0,57 till 0,45 och
  ljuset band hälften av plantorna. Efter 0385 är den 0,455 i `oppen6-256`.

**Förankring.** Formen "ett ärftligt ρ med ett inre optimum" stöds av Poorter
(allokeringen är trög); Brouwers och Blooms plasticitet finns inte. Rötternas
andel av produktionen, 0,65–0,76 i de långa körningarna före 0293, låg inom
Scurlocks 0,46–0,95 (rapporten 3.4), men så länge den steg var
överensstämmelsen en fråga om när man mätte.

**Friheter.**

- **Anspråket är en heuristik** (användaren 5 december): regeln från florans
  första bygge antar att rotareorna lägger sig kant i kant utan överlapp tills
  cellen är full. Den saknar vetenskaplig förankring (3.3). Rötter som skivor
  kring plantans plats, med andel ur överlappet (zone-of-influence), är
  *Förslag* (10.12); utströdda skivor täcker `1 − e^(−ΣA)`, alltså 63 % vid
  ΣA = 1, där regeln räknar med 100 %.
- **`root_area_per_kg` = 6,7 och `uptake_rate_per_area` = 0,03** är omräknade
  från äldre regler (granskningen: C). Michaelis–Menten per rotyta är
  föreslagen ersättning (H15).
- **`flora_root_dieback` = 0,1 är kalibrerad mot faunan** ("ger flest djur",
  granskningen 3.5, H17).
- **Faktorn (1 − s) på rotarean** gör sedan 0344 rötternas yta per kilo
  beroende av skottens höjd: 0,62 under 0,3 m och 0,20 över 1 m (öppen punkt
  i `TODO.md` 6.1, iakttagen i 0345). Det är en kvarleva av tiden när `s` var
  ett eget drag.
- **Ingen plasticitet:** rotandelen är ärftlig och fast, inte en funktionell
  jämvikt inom plantan. Den gaussiska temperaturgrinden på upptaget och dess
  fria bredd saknar källa.

**Vägval.** Principen "en axel behöver något att svara på, inte bara en
kostnad" (§1 punkt 5) kom ur rot–skott: axeln låg död med fullt rimliga
avvägningar tills det den svarar på blev verkligt (0059, 0065). Samma läxa
upprepades i 0270, där rötterna inte valdes förrän vattnet begränsade kolet
också för fröna.

> **Formler för referens.**
> - Tillskottet: `rot += ρ · dm`, `skott += (1 − ρ) · dm`.
> - ★ Rotarea och andel: `A_rot = 6,7 · rot · (1 − s) / B_K`,
>   `andel = min(A, 1) / max(1, ΣA)`.
> - Upptag: `min(uptake_capacity · 0,03 · A_rot · grind(T) · dt, tillgång, behov)`.

---

## 18.2 Höjden som kapprustning

**I naturen.** Höjden ger företräde till ljuset: den högre skuggar den lägre
men inte tvärtom, och fördelen beror på den **relativa** höjden. En mutant som
håller bladen lite högre än de andra vinner, och när alla gjort likadant har
ingen vunnit något men alla betalar för stammen (`falster-2003`, manus, inledningen).
Falster och Westoby kallar det med Hardin en allmänningens tragedi: den
evolutionärt stabila strategin är högre och mer skuggande än den som skulle ge
mest produktion för hela beståndet; "that terrestrial vegetation growing in
productive locations has tall stems is not a triumph of biological
productivity" (manus, tema 4). Potentiell höjd spänner från omkring 5 cm till
över 50 m, och hela spannet kan finnas på en enda plats (manus, inledningen).

Givnish visade 1982 att spelet går att räkna (`givnish-1982`):

- **Kostnaden betalas alltid.** Andelen av ovanjordsmassan som är blad
  sjunker linjärt med bladens höjd: `f(h) = 0,832 − 0,0082 · h`, h i cm, hos
  18 försommarörter (ekv. 5, fig. 3, r² 0,85). Det är 0,75 vid 10 cm och 0,42
  vid 50 cm.
- **Vinsten beror på grannarna.** Fotosyntesen per bladmassa beror svagt på
  den relativa höjden där bladen är glesa och brant där de är täta (fig. 1b).
  ESS-höjden ges av `−f′(h*)/f(h*) = g′(0)/g(0)` (ekv. 4).
- **Uppmätt längs en gradient:** örternas maxhöjd fördubblas för var sjunde
  procentenhet örttäckning, `log₂ h[dm] = −4,03 + 0,138 · täckning[%]` (fig.
  2b). I glesa bestånd vinner de låga.

Falster och Westoby (2003) sammanfattar läget: bara en modell (Iwasa m.fl.
1985) förutsäger att olika höjder samexisterar, och villkoret är att
kostnaden för att hålla blad på en höjd växer **accelererande** med höjden
(manus s. 6). En blandning av strategier kräver fyra villkor: en resurs som
kan förköpas, en skala inom den (från fullt ljus till kompensationspunkten),
en hierarki, och att den som vinner hierarkin kräver en högre basnivå för att
bestå (manus s. 7–8). Utan det sista tar den högsta allt.

Westobys LHS-schema (1998) gör höjden vid mognad till en av tre axlar för
växtstrategier, bredvid bladens yta per massa och fröets massa. Höjden
uttrycker "the amount of growth attempted between disturbances": loppet om
ljuset startar om efter varje störning (`westoby-1998`, sammanfattningen, s.
219). Globalt är medelmaxhöjden 7,8 m inom 15° från ekvatorn och 27 cm vid
60–75° N, 29 gånger lägre; den bästa enskilda förklaringen är nederbörden i
den blötaste månaden (R² 0,256), och i kalla, torra och lågproduktiva system
finns hela spannet av höjder medan de riktigt låga saknas i varma och
produktiva (`moles-2009`, sammanfattningen).

**I modellen.** *Byggt* (0342, 0344).

- **Skottets höjd h är ett ärftligt drag** (`_T_SKOTT_HOJD`),
  log-likformigt mellan 1 cm och 10 m, med startintervallet 0,2–1,6 m.
- **Vinsten:** ljuset delas i skikt efter höjd i meter (Monsi & Saeki,
  kapitel 17.2).
- **Kostnaden:** stödandelen `s(h)` som stjälken kräver för att bära bladen
  på höjden h (18.3). Högt h ger mindre blad och rot per kilo (bladandelen
  `0,874 − 0,0093 · h` mot Givnishs `0,832 − 0,0082 · h`), men också
  kvävefattig och långlivad vävnad som omsätts långsamt och ruttnar sakta
  (kapitel 19). Lågt h ger en bladrik, snabb och kortlivad planta.
- Kostnaden per bladmassa växer mer än linjärt med höjden (10.11c), alltså
  Iwasas villkor.

*Mätt* (`runs/p344`, `f6-256-utan-fauna-jamvikt`, frö 1 och 2, 50 år, mot
0343):

| | 0343 | 0344 |
|---|---|---|
| höjd p5 / p50 / p95 vid slutet, m | 1,10 / 3,5 / 7,9 | 0,23 / 0,58 / 1,39 |
| plantor under 0,3 m | 0 % | 15 % (19 % av bladen) |
| korrelation log massa mot log höjd | 0,98 | 0,18 |
| florans massa, t | 2 620 | 3 330 (+27 %) |
| strukturandel, medel | 0,55 | 0,61, stigande |

- **Höjden lossnar från storleken:** plantor på 30 kg står på samma höjder
  som plantor på 100 g. En sjättedel av beståndet står under 0,3 m.
- **Selektionen har inte hunnit verka:** höjdfördelningen vid slutet är
  nästan startens; strukturandelen stiger stadigt (0,567 vid år 5 till 0,61
  vid år 50), alltså mot högre skott, och har inte planat ut. Om de låga
  strategierna står kvar går inte att säga efter 50 år. En längre mätning
  (~150 år) är nästa steg (`TODO.md` P6 punkt 5.3).

**Förankring.** Kostnadens form: `givnish-1982` ekv. 5 (kontroll, inte
anpassning: lutningen −0,0086 till −0,0093 mot −0,0082). Spelet:
`falster-2003`, `givnish-1982` ekv. 4. Vinstens form: `monsi-1953`.

**Friheter.**

- **Bladen ligger från marken till toppen** (varje planta en buske), så en hög
  planta skuggar bara en del av en låg plantas blad, och kapprustningen får
  lite skärpa. Kronans bas är *Beslutat*, inte byggt (kapitel 17.2).
- **Beståndet är för glest** för att ljuset ska binda mer än på vintern i
  många versioner; spelet har lite att spela om (Λ 0,5–1,9 mot 4–7).
- **Höjden skyddar inte mot betet** än. Djur på 0,3–2 kg når 19–36 % av
  bladen med den vågräta räckvidden och 48–76 % med huvudet sträckt (mätt 4
  december, 10.1), men betet läser inte höjden (P6 punkt 6, *Förslag*).
- **Ingen störning** utöver betet och döden: Westobys omstart av loppet
  efter en störning finns bara som enskilda dödsfall.
- **Höjdens tak 10 m** är valt; trädens förhållanden ligger utanför det
  mekaniken är förankrad för (18.4, förbehåll om Ω).

**Vägval.** Före 0344 var höjden den högsta pelare hela plantans
strukturmassa kunde bära (0341), så varje tung planta blev hög (korrelation
0,98) och "tuvorna blev lika höga som träden" i bilden (10.11). Användaren ville
ha låga växter som täcker marken. Kronans bas skulle inte ge dem: den behövs
först när beståndet sluter sig. Svaret blev att göra höjden till ett val med
en kostnad ur mekaniken (användarens utgångspunkt 3 december: "det spontana
för en växt är att växa lågt och brett, och högt bara om höjden lönar sig").

> **Formler för referens.**
> - ★ Givnishs kostnad: bladandel `f(h) = 0,832 − 0,0082 · h` (h i cm).
> - ESS-villkoret: `−f′(h*)/f(h*) = g′(0)/g(0)`.
> - Modellens bladandel ur mekaniken: `1 − s(h) ≈ 0,874 − 0,0093 · h`.

---

## 18.3 Stjälken som pelare

**I naturen.** En stjälk är en pelare som ska bära sin egen vikt och sina
blad. Greenhill räknade 1881 ut den högsta mast som kan stå utan att knäckas
av egen tyngd: den **kritiska längden** växer som `(E/ρ)^(1/3) · D^(2/3)`, med
konstanten 0,79 för en likformig pelare och diametern D (Greenhill 1881, i
`niklas-1995` eqn 1 och `niklas-1992` kap. 8). En last i toppen, som
bladen, knäcker en stjälk vid Eulers gräns `(π²/4) · EI/L²` (`niklas-1992`
kap. 8).

Talen ur Niklas:

- **Örtstjälkar** (76 arter, diameter ≤ 6 mm, höjd ≤ 0,55 m): styvheten E
  0,05–2 GN/m², färsk densitet 833–1 390 kg/m³ (`niklas-1995`, tabell 1).
  **Styvheten per vikt följer förvedningen** isometriskt:
  `E/ρg = 10^3,67 · VF%^0,98` m (tabell 2, r² 0,89), där VF är den
  lignifierade volymandelen. Förlängd till VF = 100 % hamnar linjen nära
  grön ved: mossa och ved på samma linje inom en faktor två (10.11a).
- **Säkerhetsfaktorn**, kritisk höjd delad med verklig höjd, är 5,6 i medel
  hos örtstjälkarna och faller som `D^−0,34` (s. 139); för träd omkring 4
  (McMahon 1973, via `niklas-1992`). Niklas skriver att trädens marginal
  troligen är barlast mot vinden.
- **Örtstjälkarna har bestämd tillväxt** och slutar växa under sin kritiska
  höjd (s. 141). En ihålig stjälk blir 26 % högre vid samma biomassa (s. 140).
- **Ved:** E 5,0–14,5 GN/m² för 33 arter (`niklas-1992`, tabell 2.3), och för
  grön ved `E = 1,36·10¹⁰ · g` N/m² (tabell 6.5), där g är den specifika
  vikten; E/ρ är alltså ungefär konstant. Vedens densitet är 0,1–1,5 g/cm³
  och omkring 0,5 i tempererade regioner (`chave-2009`, tabell 1–2). Det tät
  ved köper är inte höjd utan **överlevnad**: lägre dödlighet och motstånd
  mot embolier och röta (`chave-2009`, fig. 5b, avsnitt 3C).

Det som skiljer en ört från ett träd är alltså enligt källorna inte styvheten
per vikt, utan **storleken och varaktigheten**: örtens stjälk byggs om varje
säsong och stannar under en halvmeter, vedstammen ackumuleras (10.11a).

**I modellen.** *Byggt* (0341, 0343, 0344; `phenotype.skott_stod`,
`stjalk_styvhet`).

- Stjälken bär bladen i toppen (Euler) och sin egen vikt (Greenhill),
  linjärt kombinerade som i Givnishs bilaga A (ekv. A8). Ur det löses
  stjälkens tvärsnitt och därmed dess torrmassa för ett skott av höjden h med
  bladmassan P.
- **Styvheten följer förvedningen,** `E/ρg = 10^3,67 · (100 s)^0,98`, med
  strukturandelen s läst som lignifierad volymandel. Eftersom s själv beror
  på stjälken löses det som en fixpunkt.
- **Säkerhetsfaktorn är 1** (0343): plantan står precis på den kritiska
  längden.
- Torrdensiteten är 500 kg/m³ (vedens medel, Chave) och den färska 1 206
  kg/m³ (medianen i Niklas 1995 tabell 1).

*Mätt* (10.11a, `runs/c1/mekanik_hojd.py`, f6-256, 424 593 plantor):
med s som förvedning blev **alla plantor styva**; populationens s (0,35–0,78)
ligger över 90 % av örterna i Niklas tabell, och s förklarade bara 4 % av
höjdens spridning mot skottmassans 95 %. Kriteriet "falsifierat om" i 10.11
var uppfyllt: s är ingen strömbrytare mellan gräs och träd.

*Mätt* (10.11c, `runs/c2/givnish_kontroll.py`): mekaniken på Givnishs 18
örter med olika säkerhetsfaktorer:

| säkerhet | mekanikens stjälk / örternas | bladandel, mekanik − Givnish | linjen |
|---|---|---|---|
| 4 | 2,74 | −0,22 | 0,719 − 0,0126 · h |
| 2 | 1,25 | −0,04 | 0,868 − 0,0112 · h |
| **1** | **0,65** | **+0,09** | **0,934 − 0,0086 · h** |
| Givnishs örter | 1 | 0 | 0,832 − 0,0082 · h |

Med säkerheten 1 ligger lutningen inom 5 % av Givnishs och bladandelen inom
kriteriet ±0,1.

**Förankring.** Greenhill och Euler: `niklas-1992` kap. 8, `niklas-1995` eqn
1. Styvheten: `niklas-1995` tabell 2. Densiteterna: `chave-2009` tabell 2,
`niklas-1995` tabell 1. Kontrollen: `givnish-1982` fig. 3 och ekv. 5.

**Friheter.**

- **Säkerhetsfaktorn 1 är ett beslut,** inte ett mätt tal (användaren 3
  december). Skälet: faktorn är inget naturtal utan ett förhållande som står
  för laster modellen saknar (vind, regn, snö, skador), och i en värld med
  bara tyngdkraft är gränsen 1. Följden: höjden blir billigare än i naturen,
  örterna har omkring 1,5 gånger den stjälk gränsen kräver. Det drar mot höga
  plantor. **Vindlasten** är nästa mekanism (*Förslag*; Oke 1987, Niklas
  1992 kap. 9).
- **Torrdensiteten 500 kg/m³ är ett vedtal;** örtstjälkens saknar källa.
  Med 200–250 blir Givnish och Niklas samstämmiga (10.11c), och det
  motsvarar en torrhalt kring 0,2, ett överslag utan källa.
- **Bladens färskvikt per torrvikt** antas vara stjälkens (2,4), utan källa.
- **Ingen vedens densitet som egen axel** (beslut 3 december): E/ρ är
  konstant i ved, så axeln skulle inte skilja formerna; överlevnaden som tät
  ved köper bär s redan genom röterisken (kapitel 19).
- **Ingen ihålig stjälk, ingen bestämd tillväxt,** ingen säsongsvis ombyggnad.

**Vägval.** Höjden i bilden kom först ur Niklas & Enquists allometri
`L = 2,58 · M^0,264` (`niklas-2001`), som gav en böjlig planta på 23 kg ett
strå på 6 m. Mätningen 29 november visade att den allometrin applicerad på
modellens plantor skulle göra bladen oåtkomliga för djuren, eftersom plantorna
inte hade verkliga proportioner (10.1). Mekaniken ersatte allometrin i 0341,
först med bilden som enda läsare; exponenten ¼ på massan i Greenhills pelare
ligger nära Niklas & Enquists 0,264, så allometrin är vad mekaniken ger vid
konstant styvhet (10.11). Säkerhetsfaktorn 4 bytte i 0343 mot 1 efter
kontrollen mot Givnish.

> **Formler för referens.**
> - ★ Greenhill: `L_krit = 0,79 · (E/ρg)^(1/3) · D^(2/3)`.
> - Euler, last i toppen: `F_krit = (π²/4) · E·I / L²`, `I = π D⁴ / 64`.
> - Styvheten ur förvedningen: `E/ρg = 10^3,67 · VF%^0,98` m.
> - Modellens tvärsnitt A ur
>   `(E/ρg)·ρ_f/(4π)·A² − (f·h)³·ρ_f/7,837·A − φ·P·(f·h)²/(π²/4) = 0`, `S = ρ_d·A·h`.

---

## 18.4 Plantan som sina skott

**I naturen.** En gräs- eller örtplanta växer inte genom att bli högre utan
genom att bli fler: nya skott, tuvor, strån. Givnish skriver klonen som
`Z = n · (P + S + V)`, n skott med blad P, stjälk S och nerver V
(`givnish-1982`, ekv. 1). Varje skott har ett optimum i storlek: för få och
stora blad per skott kräver kraftiga nerver och bladskaft för att hålla ut
bladskivan, som växer snabbare än bladets massa (nerverna ∝ P^(7/4) för
elastiskt likformiga bladskivor; ekv. A13, efter McMahon & Kronauer 1976),
medan för många små skott kräver mycket stjälk per blad. Optimum ger störst
bladandel (ekv. 2). Bladmassan per skott hos försommarörterna stiger brant med
höjden (fig. 3).

Modulariteten är det som skiljer örtens livsform från trädets i källorna:
örtstjälkarna har bestämd tillväxt, är högst omkring en halvmeter och byggs om
varje säsong (`niklas-1995`, s. 141; 10.11a), medan vedstammen ackumuleras.
Klonal tillväxt (utlöpare, jordstammar, tuvor som delar sig) är hur många
gräs breder ut sig [allmän kunskap — källa behövs].

**I modellen.** *Byggt* (0344; `phenotype.skott_tabell`, `skott_hojd`).

- **Skottet är den mekaniska enheten.** Ett skott med höjden h har sitt
  optimala bladparti P*(h), sin stjälk S och sina nerver `V = Ω · P^(7/4)`.
  Stödandelen är `s(h) = (S + V) / (P* + S + V)` och skottets massa
  `M(h) = P* / (1 − s)`.
- **Plantan växer genom fler skott:** antalet är `n = skottmassa / M(h)`.
  Höjden i ljuset och i bilden är h.
- **Exempel** (kommentaren i `phenotype.py`): 0,2 m ger s 0,34 och ett skott
  på 0,5 g; 1 m ger s 0,75 och 17 g; 5 m ger s 0,97 och 3,3 kg.
- **En planta som väger mindre än ett skott** når inte sin höjd; den står på
  den höjd vars skott väger lika mycket som plantans skottmassa.
- `s(h)` och `M(h)` står i en tabell som numpy-vägen och kärnan delar;
  höjden läses tillbaka ur s, så storen får inget nytt fält.
- **Bilden** ritar plantan som en fläck av skott med modellens höjd, antal
  och stjälkdiameter (0345–0353): strån i två rader för böjliga skott,
  stjälkar med bladspiral för styva, upp till 1 024 skott nära kameran
  (`docs/bilden.md` 9.12). Bladens utformning är bildens konvention.

*Mätt:* P* ∝ h^1,41 mot uppmätta 1,39; bladandelen inom kriteriet (10.11c,
KRONIKA 0344). Med skotten får plantorna kvar sin massa men inte höjden: en
planta på 30 kg kan vara tusentals skott på 30 cm.

**Förankring.** `givnish-1982` ekv. 1, 2, A8, A13, fig. 3.
**Ω = 82 kg^(−3/4) är kalibrerad** mot bladmassan per skott hos Givnishs 18
örter (avläst ur fig. 3, `runs/c2/skott_optimum.py`); oberoende skattad ur den
stödvävnad mekaniken inte förklarar blir den 65.

**Friheter.**

- **Ω kommer ur örternas nerver,** inte ur trädens grenar: vid 20 m blir
  bladandelen 0,4 % mot 2–5 % i verkliga träd, så höga skott blir för dyra
  (förbehåll i `phenotype.py`).
- **Skotten är inga individer:** de föds och dör inte var för sig, och
  plantan har inget antal skott som tillstånd (det räknas ur massan).
- **Ingen klonal tillväxt:** plantan breder inte ut sig i grannceller med
  skott; anspråksraderna som skulle kunna bära det finns, men regeln är inte
  byggd (*Förslag*, 10.4 punkt 4, P6 punkt 3). Därmed saknas också
  strategiaxeln "breda ut sig lokalt mot sprida sig långt".
- **Vad en planta är (A8)** står öppet: skottstrukturen talar för en genet
  med många rameter, men utbredningen är en enskild plantas (kapitel 17.1).
- **En ung planta är överbyggd:** den har den stödandel höjden kräver redan
  innan den väger ett helt skott.

**Vägval.** Utan nerverna lönar det sig att samla alla blad på ett skott
(stjälken växer bara som P^½), och plantan blir en pelare igen; nervernas
P^(7/4) är det som ger skottet en optimal storlek och plantan dess form av
många skott (`phenotype.py`-kommentaren, 0344).

> **Formler för referens.**
> - ★ Klonen: `Z = n · (P + S + V)`; antalet skott `n = skottmassa / M(h)`.
> - Nerverna: `V = Ω · P^(7/4)`, Ω = 82 kg^(−3/4) (kalibrerad).
> - Stödandel och skottets massa: `s(h) = (S + V)/(P* + S + V)`, `M(h) = P*/(1 − s)`.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 18.1 | Brouwers funktionella jämvikt: rot och skott som byter kol mot kväve och vatten, med jämvikten som flyttar sig när kvävet minskar | schema | `brouwer-1963` s. 32, fig. 4–5 | måste ritas |
| 18.2 | Rotandelen i 500-årsförsöket (stiger utan broms) och bladarean som sjunker | diagram | `runs/p500/flora_500.png` (panel 3), `runs/p500/*.world.jsonl` | finns / går att göra |
| 18.3 | Rotandelens väg genom versionerna: 0,76 (p500) → 0,65 (0279) → 0,55 (0290) → 0,45 (0293) | diagram | tal ur KRONIKA och 10.6a | går att göra |
| 18.4 | Selektionsgradienter β för rotandel och strukturandel per vattenkvintil, före och efter 0270 | diagram | tabellerna i 10.5 och 10.6; `runs/selektion/analys.py` | går att göra |
| 18.5 | Rotskivor kring plantornas platser i en cell: kant i kant (regeln) mot utströdda (63 % täckning vid ΣA = 1) | schema | 10.12; platserna ur storen (0417) | går att göra |
| 18.6 | Givnishs spel: bladandelen f(h) faller med höjden, vinsten g(Δh) beror på grannarnas täthet; ESS-höjden i glest och tätt bestånd | schema | `givnish-1982` ekv. 4–5, fig. 1–2 | måste ritas |
| 18.7 | Bladandel mot höjd: Givnishs 18 örter (avlästa), deras linje, och mekanikens linjer för säkerhet 1, 2, 4 | diagram | `runs/c2/givnish_kontroll.py` | går att göra |
| 18.8 | Höjdfördelningen före och efter 0344 (histogram, logaritmisk axel), och massa mot höjd (korrelation 0,98 → 0,18) | diagram | `runs/p343`, `runs/p344/ny_s*.npz`, `runs/p344/analys.py` | går att göra |
| 18.9 | Greenhills pelare och Eulers topplast: stjälk med blad i toppen, kritisk längd, säkerhetsfaktor | schema | `niklas-1995` eqn 1, `niklas-1992` kap. 8 | måste ritas |
| 18.10 | Styvhet per vikt mot förvedning: Niklas 1995:s 76 örter och linjen förlängd till ved | diagram | `runs/c1/niklas1995_tabell1.csv` | går att göra |
| 18.11 | Höjden ur mekaniken för dagens plantor: Voigt, Reuss och ren ved (percentiler), mot Niklas & Enquists allometri | diagram | tabellen i 10.11a; `runs/c1/mekanik_hojd.py`, `mekanik_plantor.npz` | går att göra |
| 18.12 | Skottets byggnad: s(h) och M(h) från 1 cm till 10 m, med exempelskotten 0,2 m / 1 m / 5 m | diagram + schema | `phenotype.skott_tabell` | går att göra |
| 18.13 | Bilden före och efter: träd ur Niklas & Enquist (före 0341) mot skottfläckar (efter 0351–0353) | bild | `runs/c1/plats-efter.png` (före), `runs/bild3d/skott-ogon.png`, `skott-tio.png`, `skott-hogt.png` | finns |
| 18.14 | Moles: medelmaxhöjd mot latitud, med modellens två världar (30° och 48°) och höjdfördelning markerade | diagram | `moles-2009` fig. (avbildning kräver tillstånd); modellens tal ur `runs/p344` | måste ritas |

## Ännu inte i modellen

- **Plastisk rotandel** (Brouwer, Bloom): rotandelen som funktionell jämvikt
  inom plantan, inte bara ärftlig (granskningen H17).
- **Rötterna som skivor kring platsen** och andelen ur överlappet (*Förslag*,
  10.12); rotdjup som egenskap (*Förslag*, §10).
- **Michaelis–Menten-upptag per rotyta** med andningskostnad (H15).
- **Kronans bas ur kompensationspunkten** (*Beslutat*, väntar på täthet).
- **Vindlasten** som ger säkerhetsfaktorns marginal ur en last (*Förslag*,
  10.11c).
- **Höjden som skydd mot betet** och plantans minne av hur högt den är
  avbetad (*Förslag*, P6 punkt 6).
- **Klonal tillväxt** in i grannceller (*Förslag*, 10.4, P6 punkt 3).
- **Rötternas porositet** för växter i vatten (*Förslag*, 10.10).
- **Bestämd tillväxt och säsongsvis ombyggnad** av örtens skott.
- Rotarean utan faktorn (1 − s), eller med rötternas egen sammansättning
  (öppen punkt efter 0345).

## Källor i kapitlet

- I refs/: `brouwer-1963`, `bloom-1985`, `poorter-2012`, `gill-2000`,
  `gordon-2000`, `scurlock-2002`, `givnish-1982`, `falster-2003`,
  `westoby-1998`, `moles-2009`, `niklas-1992` (text utan sidnummer),
  `niklas-1995` (inskannad, inget textlager), `niklas-2001`, `chave-2009`,
  `monsi-1953`.
- Saknas och behövs: Iwasa m.fl. 1985 (den modell Falster & Westoby pekar ut
  som grunden; `refs/README.md` avsnitt 11), Greenhill 1881 (bara i andra
  hand), McMahon 1973, McMahon & Kronauer 1976 (bara via Givnish och Niklas),
  Oke 1987 (finns som `oke-1987.pdf`, men vindlasten är inte läst), en källa
  för örtstjälkars torrdensitet, en källa för klonal tillväxt hos gräs,
  Schwinning & Weiner 1998 (ingen åtkomst).
