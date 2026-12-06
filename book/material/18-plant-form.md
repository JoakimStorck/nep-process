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

---

# Fördjupning 6 december: källunderlag

# Kapitel 18 (plantans form): källunderlag för fördjupningen

Sammanställt 6 december 2026. BibLaTeX-posterna står i `kap18.bib` i samma katalog (48 nya poster, något över taket på omkring 45), läsnivåerna i `kap18.tsv`.

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref eller motsvarande, men ingen text är läst. [ej verifierat mot källan] = gängse uppgift eller minneskunskap som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa tal. [andra hand] = läst i en annan källa som återger den. Ingen källa i det här passet är läst genom ett sammanfattande hämtverktyg; nivån `hamtverktyg` förekommer därför inte.

**Återanvända nycklar** (finns redan, ingen ny post): `brouwer-1963`, `bloom-1985`, `poorter-2012`, `gill-2000`, `gordon-2000`, `scurlock-2002`, `givnish-1982`, `falster-2003`, `iwasa-1985`, `westoby-1998`, `moles-2009`, `greenhill-1881`, `mcmahon-1973`, `niklas-1992`, `niklas-1995`, `niklas-2001`, `chave-2009`, samt ur kapitel 17:s pass `kays-1974`, `harper-1977`, `barrett-2015`, `vangroenendael-1996`, `klimes-1997`, `dewitte-2010`. Posten `mcmahon-1973` i `references.bib` kan kompletteras med doi 10.1126/science.179.4079.1201, band 179, häfte 4079, s. 1201–1204 (Crossref); artikeln är nu läst och sparad.

**Om åtkomsten.** Fritt hämtbara var författarkopior (Jacksons labb vid Stanford), Internet Archive, J-STAGE, arXiv, PLoS, USDA Treesearch, WUR:s edepot och Nobelstiftelsen. Stängda eller spärrade för maskinell hämtning var Wiley, OUP (Annals of Botany, BioScience), Nature, Elsevier, University of Chicago Press, PMC:s pdf-visning, Biodiversity Heritage Library, Smithsonians och LSU:s arkiv samt WUR:s tidskriftssida (403). Jag har inte försökt gå runt spärrarna via arkivkopior. Sammanfattningar är lästa i OpenAlex och PubMed. Fulltexterna ligger som text under `k18/txt/` i jobbkatalogen. `canadell-1996` är inskannad utan textlager och läst med teckentolkning (tesseract); talen nedan är kontrollerade mot både sammanfattningen och resultatavsnittet.

---

## 1. Rot mot skott

**Brouwer.** Förnamnet är Rienk: biografin i Netherlands Journal of Agricultural Science 1983 heter "Biography of Professor Rienk Brouwer" och börjar "Rienk Brouwer was born in Oudehaske, …" (`vanandel-1983`) [bara bibliografiskt belagd; titel och första orden ur Crossref och OpenAlex]. År 1962 verkade han vid "Institute for Biological and Chemical Research on Field Crops and Herbage, Wageningen" (`brouwer-1962`, artikelhuvudet s. 399) [läst i fulltext]. Hans senare professur (Utrecht, enligt gängse uppgift) är [ej verifierat mot källan].

**Begreppet är från 1962, inte 1963.** Artikeln är ett föredrag hållet i Wageningen den 11 januari 1962 (fotnot s. 399). Där står: "In older plants, however, a fairly close balance can be found between root and shoot and will be described in this paper as a functional equilibrium" (s. 400). Sammanfattningen (s. 399) ger de tre riktningarna i en mening: "Increasing mineral supply tends to increase shoot growth relative to root growth; increasing water supply has the same effect; increasing light intensity promotes root growth at the expense of shoot growth." Fördelningen är enligt Brouwer "a question of competition" mellan organen om det som begränsar dem (`brouwer-1962`) [läst i fulltext].

**Thornley** gjorde 1972 jämvikten till en modell: en planta av bara rot och skott, två substrat (ett med kol, ett med kväve) som transporteras mellan delarna och förbrukas i tillväxten. Resultatet: vid stadig tillväxt är skottets totala aktivitet proportionell mot rotens (`thornley-1972`) [läst sammanfattningen]. Transport–motståndsformen (flöde efter koncentrationsskillnad, förbrukning efter koncentration) byggs upp i systerartikeln i samma häfte, s. 419–430 (doi 10.1093/oxfordjournals.aob.a084601) [läst sammanfattningen]. Ordet "resistance" och ekvationerna är [ej verifierat mot källan].

**Hur starkt svarar rotandelen?** Ur `poorter-2012` [läst i fulltext, fil i `refs/`]:

| faktor | svar | var |
|---|---|---|
| näring | "the strongest of all allocation responses", stor ökning av rot på bekostnad av stam och särskilt blad | s. 34 |
| ljus | tydligast i spannet 1–5 mol kvanta/m²·dygn, mättat över 20; ingen skillnad mellan sol- och skuggarter eller mellan ved och ört | s. 34 |
| torka | "only a small increase in RMF"; stark ökning först när biomassan mer än halverats | s. 34 |
| koldioxid | "little support for a functional equilibrium here" | s. 34 |
| kyla | rotandelen ökar | s. 34–36 |
| storlek | bladandelen hos örter faller från 0,54 till 0,35 mellan 3 mg och 100 g, "large" jämfört med miljöns verkan | s. 37 |

Kapitlets mening att Poorter fann allokeringen trög håller; det som saknas är att det största skiftet följer plantans storlek, inte miljön.

**Per biom.** Jackson m.fl. samlade 250 rotstudier i 11 biom (`jackson-1996`, sammanfattningen s. 389 och tabell 1) [läst i fulltext]:

| biom | rot/skott | rotmassa, kg/m² | andel av rötterna i översta 30 cm |
|---|---|---|---|
| tundra | 6,6 | 1,2 | 93 % |
| tempererad gräsmark | 3,7 | 1,4 | 83 % |
| tropisk gräsmark och savann | 0,7 | 1,4 | 57 % |
| tempererad lövskog | 0,23 | 4,2 | 65 % |
| barrskog, tempererad | 0,18 | 4,4 | 52 % |
| åker | 0,10 | 0,15 | 70 % |

Kvoten 3,7 betyder att 79 % av en tempererad gräsmarks biomassa ligger under jord [egen räkning: 3,7/4,7]. Gräs har 44 % av rötterna i de översta 10 cm, buskar 21 %; globalt ligger omkring 30, 50 och 75 % i de översta 10, 20 och 40 cm (sammanfattningen). Mokany m.fl. granskade 786 uppmätta kvoter och strök 62 % för otillräcklig eller okontrollerbar rotprovtagning; i de pålitliga sjunker kvoten med skottmassan, nederbörden, temperaturen och beståndets ålder och höjd, och världens rotkol blev 50 % större än tidigare skattat (`mokany-2006`) [läst sammanfattningen]. Mokanys kvot för tempererad gräsmark är [ej verifierat mot källan].

**Rotdjup.** Canadell m.fl.: 290 iakttagelser av 253 arter; från 0,3 m hos tundraarter till 68 m hos *Boscia albitrunca* i centrala Kalahari (funnen vid brunnsborrning); världsmedel 4,6 ± 0,5 m; 194 arter når minst 2 m, 50 minst 5 m, 22 minst 10 m. Per biom: tundra 0,5 ± 0,1 m, tempererad gräsmark 2,6 ± 0,2 m (n = 82, högst 6,3 m), öken 9,5 ± 2,4 m, tropisk gräsmark och savann 15,0 ± 5,4 m. Träd 7,0 ± 1,2 m, buskar 5,1 ± 0,8 m, örter 2,6 ± 0,1 m (`canadell-1996`, sammanfattningen s. 583 och resultaten) [läst i fulltext]. Men djupet är inte där rötterna ligger: i 475 profiler från 209 platser hade över 90 % av profilerna minst hälften av rötterna i de översta 0,3 m och 95 % i de översta 2 m; djupen ökar från 80° till 30° latitud, och djupa rötter hör till vattenbegränsade system (`schenk-2002`, sammanfattningen s. 311) [läst i fulltext]. I torra system (över 1 300 plantor) ökar rotsystemens storlek i ordningen ettåriga < fleråriga örter = gräs < halvbuskar < buskar < träd, och det *relativa* rotdjupet ökar med torkan fast det absoluta minskar (`schenk-2002b`, sammanfattningen s. 480) [läst i fulltext].

Källor: `brouwer-1962`, `vanandel-1983`, `thornley-1972`, `poorter-2012`, `jackson-1996`, `mokany-2006`, `canadell-1996`, `schenk-2002`, `schenk-2002b`, `bloom-1985`.

---

## 2. Präriens rötter

John Ernest Weaver (1884–1966, årtalen ur Internet Archives katalogpost) grävde i Nebraskas lössjord diken intill plantorna och följde rötterna för hand. *The Ecological Relations of Roots* (1919, Carnegie Institution of Washington, publikation 286, 128 s.) redovisar 33 präriearter, som han delar i tre grupper efter djup (`weaver-1919`, s. 18) [läst i fulltext]:

1. **Grunda**, sällan under 2 fot (0,6 m): "These consist wholly of grasses", bland dem *Koeleria cristata* och *Stipa spartea*.
2. **Medeldjupa**, väl under andra foten men sällan under 5 fot (1,5 m): bland dem *Andropogon scoparius* och *Bouteloua gracilis*.
3. **Djupa**: "Of the plants studied, 55 per cent have roots which extend beyond a depth of 5 feet; indeed, most of them to depths of from 7 to 9 feet and a few to a maximum depth of from 13 to 20 feet or more." Hit hör *Panicum virgatum* och *Andropogon furcatus* (big bluestem) och en rad örter och baljväxter.

I meter: 2,1–2,7 m för de flesta djupa, 4–6 m för de djupaste [egen räkning; samma omräkning gör `canadell-1996`, som kallar Weaver 1919 "the most complete study to date" av örters rotdjup]. Rekordet bland örterna är *Lygodesmia juncea*: pålroten var ofta 2 mm tjock på 16–18 fots djup, och en rot följdes till 20 fot 7 tum (6,3 m), där grävningen avbröts för rasrisken i lössen (avsnittet om arten) [läst i fulltext]. Det är samma 6,3 m som står som högsta värde för tempererad gräsmark hos Canadell. På de torrare slätterna (plains, 28 arter) var fördelningen nästan densamma: 11 % grunda mot präriens 18 % (sex gräs), 32 % mot 27 % medeldjupa och 57 % mot 55 % djupa. Men djupast gick prärien: arter av *Rosa*, *Lygodesmia*, *Liatris* och *Kuhnia* nådde 17–22 fot (5,2–6,7 m), "quite beyond the greatest depth (about 13 feet) attained by any plains plant"; Weaver gissar att slätternas jord aldrig är fuktig djupare än så (jämförelsen i slättkapitlets sammanfattning; sidnumret inte fastställt i den teckentolkade texten) [läst i fulltext]. Torrare mark gav alltså inte djupare rötter, vilket stämmer med `schenk-2002b`.

*Root Development of Field Crops* (1926, McGraw-Hill, 291 s.) för metoden vidare till grödorna: majs i väldränerad jord "frequently penetrates 6 feet or more deep" (1,8 m), medan rötterna i en torvmark med grundvattnet vid 2,5 fot stannar 18 tum över vattenytan (`weaver-1926`, kapitel III) [läst i fulltext, bara kapitel III].

**Hur mycket ligger under jord?** Weavers böcker ger djup och form, inte massa. Massan står hos `jackson-1996`: rot/skott 3,7 i tempererad gräsmark, alltså omkring fyra femtedelar under jord [egen räkning], mot en femtedel i skog (0,18–0,23 ger 15–19 % [egen räkning]). Av *produktionen* går 46–95 % under jord (`scurlock-2002`, redan i kapitlet). Den ofta återgivna bilden av präriegräs med rötter på tre till fem meter är alltså sann för djupet men missvisande för massan: 83 % av gräsmarkens rötter ligger i de översta 30 cm (`jackson-1996`, tabell 1).

Källor: `weaver-1919`, `weaver-1926`, `canadell-1996`, `jackson-1996`, `scurlock-2002`.

---

## 3. Höjden som kapprustning

**Spelet.** Utöver det kapitlet redan har ur `givnish-1982`, `iwasa-1985` och `falster-2003`: King räknade spelet för träd. Den evolutionärt stabila strategin är att växa på höjden tills trädet nått 87 % av den höjd där underhållet av stammen och förnyelsen av blad och rötter tar hela fotosyntesen; avkastningstabeller visar att medelstora träd i likåldriga bestånd följer det till 70–90 % av sin maxhöjd. Strategin "maximizes the competitive ability of the individual but reduces the collective wood production of older stands" (`king-1990`) [läst sammanfattningen]. Anten sammanfattar ljussidan: bestånd som maximerar hela beståndets fotosyntes är inte evolutionärt stabila; de kan invaderas av mutanter som är högre, håller bladen mer vågrätt eller har mer bladyta än optimalt, och verkliga plantor är just högre och bladrikare än optimeringsmodellerna förutsäger (`anten-2005`) [läst sammanfattningen].

**Samma tragedi under jord.** Gersani m.fl. odlade sojabönor antingen som "ägare" av en kruka eller två och två i dubbla utrymmet med dubbla näringen. De som delade gjorde 85 % mer rotmassa; ägarna gav 30 % mer frö per planta, med samma totala biomassa (`gersani-2001`) [läst sammanfattningen]. Dybzinski m.fl. räknade den stabila fördelningen mellan blad, ved och finrötter för träd som konkurrerar om ljus och kväve: den mest konkurrenskraftiga strategin maximerar inte tillväxten i monokultur, den är "that which creates conditions in which all others are 'worse'", och data från 152 bestånd stöder att avvägningen står mellan finrötter och ved, inte blad (`dybzinski-2011`) [läst sammanfattningen]. Hardins artikel är `hardin-1968` [bara bibliografiskt belagd]. Att Gersanis försök har kritiserats för att blanda ihop krukvolym och grannverkan är [ej verifierat mot källan].

**Jordbruket bröt spelet.** Borlaug berättar själv i Nobelföreläsningen (`borlaug-1970`) [läst i fulltext, webbtext utan sidnummer]: när gödslingen drev skördarna i Mexiko till 4 500 kg/ha "lodging (falling over of the plant) began to limit further increases in yields". Dvärgväxten hämtades ur det japanska vetet Norin 10, med korsningar från 1954; de nya sorternas möjliga skörd steg "from the previous high of four and a half thousand kilos per hectare to nine thousand", och de delades ut i Mexiko 1961. Mexikos medelskörd hade varit 750 kg/ha när programmet började. Säsongen 1969–1970 växte mexikanska sorter eller deras avkomlingar på 55 % av Pakistans 6 miljoner hektar vete och 35 % av Indiens 14 miljoner. Indiens veteskörd steg från rekordet 12,3 miljoner ton (1964–1965) till 20,0 (1970), Pakistans från 4,6 till 8,4. De gamla långstråiga sorterna gav 10 kg säd per kg tillfört kväve, de nya 20–25.

**Vad kortheten gör.** Austin m.fl. odlade 1978 i Cambridge tolv vetesorter från Little Joss (1908) och framåt sida vid sida, med nät mot liggsäd och svampmedel. De två bästa nya gav nära 40 % mer än Little Joss, men den totala torrsubstansen var densamma: vinsten låg i skördeindex (säd delat med säd plus halm), i lägre stråvikt per kvadratmeter. De bedömde att index kunde gå från omkring 50 till omkring 60 %, en vinst på omkring 25 % (`austin-1980`) [läst sammanfattningen]. Generna: vetets *Rht-B1* och *Rht-D1* är ortologer till *GAI* i backtrav och gör plantan okänslig för gibberellin; sorterna "are shorter, increase grain yield at the expense of straw biomass, and are more resistant to damage by wind and rain" (`peng-1999`) [läst sammanfattningen]. Risets *sd1* är i stället ett defekt enzym i gibberellinsyntesen (`hedden-2003`) [läst sammanfattningen].

**Kopplingen till spelteorin är uttalad.** Donald skrev 1968 att "a successful crop ideotype will be a weak competitor", så att plantorna i grödan konkurrerar så lite som möjligt med varandra (`donald-1968`; citatet [andra hand] ur `weiner-2010`, som också återger Harper 1977, s. 892: gruppselektion, sällsynt i naturen, "may be the most proper type of selection for improving the productivity of crop and forest plants") [Weiner läst i fulltext]. Det är Falster och Westobys tragedi läst baklänges: förädlaren väljer för beståndet, och får då den korta planta som det naturliga urvalet aldrig kan behålla.

**Utfallet i stort.** Mellan 1960 och 2000 släpptes över 8 000 moderna sorter av elva grödor; i utvecklingsländerna stod avkastningen per hektar, inte arealen, för 86 % av produktionsökningen under den senare perioden (1981–2000), och utan den internationella förädlingen hade deras skördar varit 13,9–18,6 % lägre (`evenson-2003`) [läst i fulltext]. Liggsädens mekanik behandlas i `berry-2004` [bara bibliografiskt belagd]; tal för skördeförlust vid liggsäd är inte belagda här.

Källor: `king-1990`, `anten-2005`, `gersani-2001`, `dybzinski-2011`, `hardin-1968`, `borlaug-1970`, `austin-1980`, `peng-1999`, `hedden-2003`, `donald-1968`, `weiner-2010`, `evenson-2003`, `berry-2004`.

---

## 4. Höjdens fördelning i världen

Det kapitlet redan har ur `moles-2009` stämmer med sammanfattningen (7,8 m inom 15° från ekvatorn, 27 cm vid 60–75° N, 29 gånger; nederbörden i den blötaste månaden, R² 0,256) [läst i fulltext, fil i `refs/`]. Ett tal som saknas i kapitlet: höjden faller inte jämnt utan med ett 2,4-faldigt språng vid tropikernas kant (P = 0,006).

Díaz m.fl. satte höjden i sitt sammanhang (`diaz-2016`) [läst i fulltext]. Sex drag (vuxen höjd, stammens densitet, bladets yta, bladmassa per yta, bladets kvävehalt och frömassa) för 46 085 arter ur 423 familjer (s. 167). Höjden spänner från 0,001 m till 90 m (tabell 1, s. 168; kärlväxter med höjdvärde 24 720). 74 % av variationen i det sexdimensionella rummet ligger i ett plan, och i planet finns två riktningar (s. 169): den ena "runs from short species tending to have small diaspores to tall species tending to have large diaspores", den andra är bladens ekonomi, från billiga, kväverika blad till dyra, kvävefattiga. Storlek och bladekonomi är alltså i stort sett oberoende av varandra: en hög växt kan ha snabba eller sega blad. Stammens densitet och frömassan ökar med höjden, men "at any given H there is considerable independent variation in both" (s. 169). Två täta fläckar i planet motsvarar örter respektive träd (s. 169–170).

För modellen: axlarna höjd och bladens ekonomi finns båda (kapitel 17 och 19), och att de är oberoende i naturen stöder att de är skilda ärftliga drag. Men i modellen binder mekaniken höjden till strukturandelen, och den till omsättningen (kapitlets "a short plant is leafy, fast and short-lived; a tall one is tough, slow and long-lived"). Hos Díaz är den kopplingen svag: bladens ekonomi varierar fritt vid given höjd.

Westobys LHS-schema (`westoby-1998`) finns redan i kapitlet.

Källor: `diaz-2016`, `moles-2009`, `westoby-1998`.

---

## 5. De högsta träden och gränsen

**Rekordet och gränsen.** Koch m.fl. klättrade i kustsekvojor (*Sequoia sempervirens*) i norra Kalifornien, bland dem "the tallest known tree on Earth (112.7 m)". Ur hur bladens egenskaper ändras med höjden räknade de fram en största möjlig höjd på 122–130 m, "barring mechanical damage", vilket stämmer med de högsta träd som finns belagda historiskt. Mekanismen: "increasing leaf water stress due to gravity and path length resistance may ultimately limit leaf expansion and photosynthesis for further height growth, even with ample soil moisture" (`koch-2004`) [läst sammanfattningen]. Deras mätvärden (vattenpotential, bladens massa per yta, kolisotoper) är [ej verifierat mot källan]. Bara tyngden av vattenpelaren ger 0,0098 MPa per meter, alltså 1,1 MPa vid 112,7 m, innan något flödesmotstånd räknats [egen räkning: ρgh].

**Hur vattnet kommer upp.** Dixon och Joly lade fram teorin 1894 (sammandrag) och i full form i Philosophical Transactions 1895 (`dixon-1895`, s. 563–564) [läst i fulltext]: avdunstningen i bladen lyfter saven "not however by establishing differences of gas-pressure, but by exerting a simple tensile stress on the liquid in the conduits". Vattnet hänger alltså i drag, som ett rep, och håller ihop av kohesionen; villkoren för att en sådan pelare ska vara stabil är enligt dem uppfyllda i ledningsvävnaden. Kapitlets läsare bör få årtalet rätt: 1894 är sammandraget i Proceedings, 1895 avhandlingen.

**Hydraulisk begränsning som hypotes.** Ryan och Yoder föreslog 1997 att det ökande motståndet i ett högre träd tvingar klyvöppningarna att stänga tidigare, så att fotosyntesen och därmed tillväxten avtar (`ryan-1997`) [bara en innehållsangivelse läst]. Nio år senare gick Ryan själv igenom 51 studier: klyvöppningarnas ledningsförmåga, fotosyntesen och den bladspecifika hydrauliska ledningsförmågan är "often, but not always, lower in taller trees"; hydraulisk begränsning av gasutbytet "is common, but not universal", och "no evidence supports the original expectation that hydraulic limitation of carbon assimilation is sufficient to explain observed declines in wood production" (`ryan-2006`, sammanfattningen s. 367) [läst i fulltext]. Han föreslår att frågan i stället bör vara om trädens tillväxt alls är kolbegränsad. Gränsen för *höjden* (Koch) och förklaringen till att gamla bestånd *växer sämre* är alltså två skilda saker, och bara den första står sig.

För modellen: taket 10 m är valt, och ingen hydraulik finns. Ingen av källorna ger en mekanisk gräns för höjden; se nästa avsnitt.

Källor: `koch-2004`, `dixon-1895`, `ryan-1997`, `ryan-2006`.

---

## 6. Stammen som pelare

**McMahon** (`mcmahon-1973`, s. 1201–1202) [läst i fulltext]: Greenhill visade att den kritiska höjden går som diametern upphöjt till 2/3, och att konstanten men inte exponenten ändras om pelaren är ihålig (med väggtjocklek i proportion till diametern), konisk eller paraboloid. Den högsta självbärande avsmalnande pelaren är 2,034 gånger så hög som en cylinder av samma volym och material (Keller och Niordson). McMahon lade in 576 rekordträd, "representing nearly every species found in the United States", med diametern 1,525 m över marken mot höjden. Inget träd ligger bortom knäckningslinjen, och en linje genom punktsvärmens mitt motsvarar träd "whose height in each case is only one-fourth of the critical buckling height". Han bygger på att kvoten E/ρ är "quite accurately constant in green woods". Kapitlets "trees keep a margin of about four" stämmer alltså med McMahon, med preciseringen att fyran är svärmens mitt bland *rekordträd*, inte en undre gräns.

**Niklas om säkerhetsfaktorn.** För 111 arter med självbärande stammar, från 0,03 cm till 3,0 m i diameter, följer den kritiska höjdens allometri den verkliga höjdens, så att säkerhetsfaktorn är ungefär konstant: "a general allometric 'rule,' Hcrit/H ≈ 4, appears to govern the evolution of plant size" (`niklas-1994`) [läst sammanfattningen]. Det skiljer sig från `niklas-1995` (redan i kapitlet), där 76 örter har 5,6 i medel, fallande med diametern. De två artiklarna är inte samstämmiga om huruvida faktorn beror på storleken; i en tredje artikel från samma år (Am. J. Bot. 81:345–351, doi 10.1002/j.1537-2197.1994.tb15453.x, ingen post här) är den storleksberoende för alla grupper utom träd [läst sammanfattningen].

**Och mot McMahon.** Tio år senare skrev Niklas och Spatz att reglerna höjd ∝ D^(2/3) och massa ∝ D^(8/3) "are violated by small and intermediate-sized plants" och lever kvar som nollhypoteser trots det; de föreslår en modell där tillväxt och hydraulik, inte mekanik, ger skalningen (`niklas-2004`; titeln säger det: "Growth and hydraulic (not mechanical) constraints govern the scaling of tree height and mass") [läst sammanfattningen]. Det berör modellen direkt: Greenhills pelare är hela förklaringen till höjdens kostnad där.

**Är E/ρ konstant i ved?** I 161 arters färska ved ökar styvheten och hållfastheten *mer än proportionellt* mot densiteten: "stems composed of denser green wood are disproportionately stiffer and stronger", och de mekaniska vinsterna "likely outweigh the extra cost" (`niklas-2010`) [läst sammanfattningen]. Det går emot McMahons antagande och mot kapitlets mening att tät ved inte köper höjd. Exponenten är inte läst.

**Skalningsteorin.** West, Brown och Enquists modell för växters kärlsystem (`west-1999`) [bara bibliografiskt belagd] och deras härledning av självgallringens −4/3 (`enquist-1998`, se avsnitt 8). Kritiken: Kozłowski och Konarzewski hävdar att modellen bara blir matematiskt konsistent om ämnesomsättningen är proportionell mot massan eller om antagandet om storleksoberoende slutkärl överges, att växters kärlsystem inte uppfyller antagandena, och att 3/4-skalningen "is by no means universal" (`kozlowski-2004`) [läst inledningen]. Muller-Landau m.fl. prövade förutsägelserna mot 10 tropiska urskogar, 367 ha och över 1,7 miljoner träd: "there are no universal scaling relationships of growth or mortality with size", och mönstren var "inconsistent with the predictions of metabolic ecology in all forests"; en modell där ljuset ändras med trädets storlek passade bättre (`mullerlandau-2006`) [läst sammanfattningen]. Kapitlets `niklas-2001` (höjd ∝ massa^0,264) hör till samma skola och bör läsas med den reservationen.

**Rörmodellen.** Shinozaki, Yoda, Hozumi och Kira fann i profildiagram från många växtsamhällen att mängden blad ovanför en nivå alltid är proportionell mot stammarnas och grenarnas sammanlagda tvärsnittsyta på den nivån. Stammen tolkas som "the assemblage of unit pipes each supporting a unit amount of photosynthetic organs"; i träd står de uttjänta rören, som burit blad på grenar som fallit, kvar i stammen bredvid de arbetande (`shinozaki-1964`, synopsis s. 97) [läst i fulltext]. Det är samma sak som kapitlets mening att örten bygger om sin stjälk varje säsong medan stammen ackumuleras, sagd med rör.

**Leonardos regel.** "All the branches of a tree at every stage of its height when put together are equal in thickness to the trunk" (citerat i `eloy-2011`, s. 1) [läst i fulltext; Leonardos anteckningsbok i andra hand]. Som formel: d^Δ = Σ dᵢ^Δ med Δ = 2; uppmätta värden ligger i 1,8 < Δ < 2,3 för många arter. Eloy härleder regeln ur en självlikformig krona vars grendiametrar är anpassade till *vindlasten*, inte tyngden. Minamino och Tateno fann i simuleringar att både modellen med jämn spänning och den med elastisk likformighet ger Leonardos regel när sidogrenarna är lätta och vinklarna små, och avviker när de är tunga; mätningar på bok (*Fagus crenata*) passade jämn spänning bäst (`minamino-2014`, sammanfattningen) [läst i fulltext]. Rörmodellen och Leonardos regel säger alltså samma sak om tvärsnitt, och de mekaniska förklaringarna pekar på vinden. Det stöder kapitlets förslag att säkerhetsmarginalen bör komma ur en vindlast.

**Gräsens ihåliga strån.** `niklas-1995` (redan i kapitlet) ger 26 % högre vid samma massa; McMahon att ihåligheten bara ändrar konstanten. Någon ny läst källa om stråets mekanik har jag inte; `berry-2004` är oläst.

Källor: `mcmahon-1973`, `niklas-1994`, `niklas-2004`, `niklas-2010`, `west-1999`, `kozlowski-2004`, `mullerlandau-2006`, `shinozaki-1964`, `eloy-2011`, `minamino-2014`, `berry-2004`.

---

## 7. Kostnaden för ved och stam, och varför gräs kan vara gräs

**Hur mycket är stöd?** Ur `poorter-2012` (s. 37) [läst i fulltext]: över 100 g finns bara träddata, och där växer stamandelen "reaching over 82% of total biomass at a size of 1000 kg. At this mass, the proportion of leaves drops to 2% … and that of roots to c. 16%". Under 100 g överlappar vedväxter och örter i stort (bladandel 0,60–0,28 mot 0,54–0,35), men stamandelen stiger fortare hos trädplantorna. De största stamandelarna finns i skogsbestånd, med små skillnader mellan breddgrader (s. 44); kalla biom (tundra, kalla öknar, tempererade gräsmarker) har de största rotandelarna (s. 44–45). Kapitlets "2 to 5 per cent" blad i verkliga träd har alltså stöd i den nedre änden (2 % vid ett ton); 5 % är inte belagt här.

**Tät eller lätt ved.** `chave-2009` finns i kapitlet. Tillägget är `niklas-2010` ovan: tät ved är oproportionerligt styvare, så kostnaden per styvhet sjunker med densiteten. Díaz: stammens densitet ökar med höjden men varierar mycket vid given höjd (`diaz-2016`, s. 169).

**Fytomeren och meristemets läge.** Manske sammanfattar gräsens byggnad (`manske-1999`) [läst i fulltext; en forskningsstations rapport som refererar läroböcker, inte en primärkälla]: skottet "is made up of repeated structural units called phytomers", var och en med ett blad (skiva och slida), en nod, en internod och en sidoknopp som kan bli ett nytt skott (s. 1, efter Beard 1973, Dahl 1995, Hyder 1974). Tillväxtzonerna, de interkalära meristemen, ligger "at the base of the blade, the base of the sheath, and the base of the internode" (efter Esau 1960), och de sitter kvar i basen, "a morphological (structural) feature that contributes to the grazing tolerance of grass plants by permitting the elevated part of the leaf blade to be removed without an accompanying cessation of growth" (s. 2). Ett blad som vuxit färdigt växer inte mer. Skott som bryter fram innanför bladslidan ger tuvor, de som bryter igenom den ger utlöpare och matta; och "vegetative growth is the dominant form of reproduction in semiarid and mesic grasslands" (s. 3–4, efter Belsky 1992 och Briske och Richards 1995). Blommande skott tål betning sämre än vegetativa.

**Var det betet som formade gräset?** Coughenour varnar för den slutsatsen: flera av dragen som gör att gräs tål betning "may have originally evolved in response to nongrazing selection pressures", till exempel torka, och är då exaptationer; fossilen visar att halvtorra miljöer, gräsmarker och betare uppstod och utvecklades tillsammans (`coughenour-1985`) [läst sammanfattningen]. Linder m.fl. räknar "absence of investment in wood (except in bamboos), and the presence of persistent buds at or below ground level" till det som ger gräsen tålighet mot upprepad avlövning "whether by fire, frost, drought or herbivores" (`linder-2018`) [läst sammanfattningen]. Gräset är alltså gräs därför att det avstått från veden och håller sina tillväxtpunkter vid marken; betet är en av fyra störningar som det draget svarar mot, inte nödvändigtvis dess orsak.

För modellen: höjden skyddar inte mot betet, och plantan har ingen skyddad bas. Det som betas är blad (kapitel 17), och ett avbetat blad växer om ur plantans förråd. Meristemets läge finns alltså inte som mekanism, bara som följd.

Källor: `poorter-2012`, `chave-2009`, `niklas-2010`, `diaz-2016`, `manske-1999`, `coughenour-1985`, `linder-2018`.

---

## 8. Plantan som sina skott

**Självgallringen.** Yoda, Kira, Ogawa och Hozumi beskrev 1963 hur medelvikten i täta, likåldriga bestånd följer tätheten med exponenten −3/2 (`yoda-1963`) [bara bibliografiskt belagd; ingen DOI, posten belagd genom referenslistan till `enquist-1998`]. Westobys översikt är `westoby-1984` [bara bibliografiskt belagd]. Den geometriska härledningen (yta per planta går som längd², massa som längd³) är [ej verifierat mot källan].

**Kritiken.** Weller gick igenom de 63 dataserier som åberopats som stöd: 19 visade ingen säker korrelation mellan biomassa och täthet, och 20 hade lutningar som skilde sig säkert från regelns (P < 0,05). Lutningarna varierade mer än man antagit, skilde sig mellan växtgrupper och följde skuggtåligheten hos skogsträd. Sambandet *mellan* arter och regeln *inom* ett bestånd "are apparently different phenomena" (`weller-1987`) [läst sammanfattningen]. Lonsdale höll med om att en −3/2-lag inte är belagd men menade att mycket av spridningen kom av att bestånd som inte gallrade sig räknats in; mellan arter fann han lutningen −0,379 i biomassa mot täthet i stället för −1/2 (`lonsdale-1990`) [läst sammanfattningen]. Kapitel 17:s pass har redan `kays-1974` (Kays och Harper om plantor och skott i en gräsvall) [bara bibliografiskt belagd].

**−4/3 i stället.** Enquist, Brown och West härledde ur 3/4-skalningen av resursförbrukningen att medelmassan bör gå som tätheten upphöjt till −4/3 (`enquist-1998`) [bara bibliografiskt belagd; innehållet sett bara i en sökträff, alltså ej verifierat mot källan]. Se kritiken av skalningsteorin i avsnitt 6.

**Gräsvallen.** Matthew m.fl. tillämpade regeln på betade och slagna vallar, där det är skott och inte plantor som gallras: större skott, färre per yta (size/density compensation). Eftersom hård avbetning minskar bladytan blir lutningen brantare än −3/2 i hårt betade vallar och går över i −3/2 vid högre grönmassa, där bladytan är konstant; teorin stämde med äldre data för engelskt rajgräs och lusern, och de föreslår ett produktivitetsindex ur avståndet till linjen (`matthew-1995`) [läst sammanfattningen]. Mekanismen i samma häfte (Sackville Hamilton m.fl., doi 10.1006/anbo.1995.1134, ingen post här): ett undertryckt skott dör när det inte längre håller bladen högt nog för en positiv kolbalans, så bladyteindex är konstant under gallringen [läst sammanfattningen].

**Hur många skott per kvadratmeter?** I en treårig jämförelse av betessystem på nyzeeländsk mjölkvall (engelskt rajgräs och vitklöver) stod rajgräset för 2 000–4 500 skott/m² och *Poa annua* för 1 500–1 700; "overall grass tiller densities were low (maximum ca. 6000/m²)" (`thom-1993`) [läst sammanfattningen]. Att fårbetade, kortklippta vallar når tiotusentals skott per kvadratmeter är [ej verifierat mot källan]. Storleksordningen för modellen: plantan på 30 kg som "thousands of shoots 30 centimetres tall" motsvarar alltså ett par kvadratmeter mjölkvall [egen räkning, grov].

**Klonen.** Harberd samlade 1 481 plantor rödsvingel (*Festuca rubra*) inom en ruta på 100 kvadratyard och fann få genotyper; "one of the genotypes occurs abundantly within an area of more than 240 yards diameter" (`harberd-1961`) [läst sammanfattningen]. 240 yard är 220 m [egen räkning]. Den ålder som brukar anges för klonen (omkring tusen år) står inte i sammanfattningen: [ej verifierat mot källan]. För klonal tillväxt i allmänhet räcker kapitel 17:s källor (`barrett-2015`, `vangroenendael-1996`, `dewitte-2010`); för gräsens tuvor och utlöpare `manske-1999`.

För modellen: antalet skott räknas ur massan och hålls inte som tillstånd, så ingen gallring av skott finns; självgallringen mellan *plantor* kommer ur ljusets och näringens delning. Matthews regel är ett möjligt prov: om modellens skottstorlek och skottantal per yta i betad och obetad mark lägger sig på en linje med lutning kring −3/2.

Källor: `yoda-1963`, `westoby-1984`, `weller-1987`, `lonsdale-1990`, `enquist-1998`, `matthew-1995`, `thom-1993`, `harberd-1961`, `kays-1974`, `manske-1999`.

---

## Nycklar, läsnivå och sparade pdf:er

Pdf:erna ligger i `refs/inkommande/<nyckel>.pdf`.

| nyckel | läsnivå | pdf sparad |
|---|---|---|
| `brouwer-1962` | fulltext | ja |
| `vanandel-1983` | post | nej (403) |
| `thornley-1972` | sammanfattning | nej |
| `mokany-2006` | sammanfattning | nej |
| `jackson-1996` | fulltext | ja |
| `canadell-1996` | fulltext (teckentolkad) | ja |
| `schenk-2002` | fulltext | ja |
| `schenk-2002b` | fulltext (sammanfattning och metod) | ja |
| `weaver-1919` | fulltext | ja (24 MB) |
| `weaver-1926` | fulltext (kapitel III) | ja (21 MB) |
| `king-1990` | sammanfattning | nej |
| `gersani-2001` | sammanfattning | nej (spärrsida) |
| `anten-2005` | sammanfattning | nej (fri i PMC, gick inte att hämta) |
| `dybzinski-2011` | sammanfattning | nej |
| `hardin-1968` | post | nej |
| `weiner-2010` | fulltext (JATS-text) | nej |
| `donald-1968` | post | nej |
| `austin-1980` | sammanfattning | nej |
| `hedden-2003` | sammanfattning | nej |
| `peng-1999` | sammanfattning | nej |
| `borlaug-1970` | fulltext (webbtext) | nej (ingen pdf) |
| `evenson-2003` | fulltext | ja |
| `diaz-2016` | fulltext | ja |
| `koch-2004` | sammanfattning | nej |
| `ryan-1997` | sammanfattning (bara innehållsangivelse) | nej |
| `ryan-2006` | fulltext | ja |
| `dixon-1895` | fulltext | ja |
| `niklas-1994` | sammanfattning | nej |
| `niklas-2004` | sammanfattning | nej (fri i PMC) |
| `niklas-2010` | sammanfattning | nej |
| `berry-2004` | post | nej |
| `west-1999` | post | nej |
| `kozlowski-2004` | sammanfattning (inledningen) | nej |
| `mullerlandau-2006` | sammanfattning | nej (fri kopia spärrad) |
| `shinozaki-1964` | fulltext | ja |
| `eloy-2011` | fulltext | ja (arXiv) |
| `minamino-2014` | fulltext | ja |
| `manske-1999` | fulltext | ja |
| `coughenour-1985` | sammanfattning | nej (fri hos BHL, spärrad) |
| `linder-2018` | sammanfattning | nej |
| `yoda-1963` | post | nej |
| `westoby-1984` | post | nej |
| `weller-1987` | sammanfattning | nej (fri hos Smithsonian, 403) |
| `lonsdale-1990` | sammanfattning | nej |
| `enquist-1998` | post | nej |
| `matthew-1995` | sammanfattning | nej |
| `thom-1993` | sammanfattning | nej (pdf spärrad) |
| `harberd-1961` | sammanfattning | nej |
| `mcmahon-1973` (befintlig nyckel) | fulltext | ja |

Summa: 48 nya nycklar, varav 17 lästa i fulltext, 23 i sammanfattning och 8 bara belagda. 16 pdf:er sparade (15 nya nycklar och den befintliga `mcmahon-1973`).

---

## Kapitlets `\note{...}`

| rad | not | läge | nyckel |
|---|---|---|---|
| 28 | check first name (Brouwer) | löst: Rienk; verksam vid IBS i Wageningen 1962. Årtalet bör dessutom bli 1962 | `vanandel-1983` (titeln), `brouwer-1962` (s. 399–400) |
| 206 | update when the 150-year run exists | ingen källfråga; väntar på körningen | — |
| 321 | source needed: clonal growth in grasses | löst: tuvor och utlöpare ur skottets läge mot bladslidan, vegetativ förökning dominerar i gräsmark; en rödsvingelklon över 220 m | `manske-1999` (s. 3–4), `harberd-1961`; allmänt `barrett-2015`, `vangroenendael-1996`, `dewitte-2010` |

Underlagets egen lista "saknas och behövs": McMahon 1973 är nu läst och sparad; Greenhill 1881 fortfarande bara i andra hand (nu också genom `mcmahon-1973`); McMahon och Kronauer 1976 är belagd (J. Theor. Biol. 59(2):443–466, doi 10.1016/0022-5193(76)90182-X, Crossref) men oläst och utan post; en källa för örtstjälkars torrdensitet är inte funnen.

---

## Ställen där kapitlets text säger något som källorna inte stöder

1. **Rad 27–29: "In 1963 … described the balance between them as a functional equilibrium."** Begreppet står redan i `brouwer-1962` (s. 400), ett föredrag från januari 1962. Skriv 1962, eller "in 1962 and 1963", och citera båda.
2. **Rad 247–249: vedens styvhet "grows with its density, so stiffness per weight is roughly constant. What dense wood buys is not height but survival".** McMahon antog konstant E/ρ, men `niklas-2010` finner i 161 arter att styvheten ökar mer än proportionellt mot densiteten, och att de mekaniska vinsterna troligen uppväger kostnaden. Meningen bör mildras; beslutet att inte ha vedens densitet som axel vilar delvis på samma antagande. (Bara sammanfattningen läst; exponenten okänd.)
3. **Rad 236–242: säkerhetsfaktorn 5,6 hos örter mot "about four" hos träd.** `niklas-1994` anger ≈ 4 som allmän regel för 111 arter från mossor till träd, oberoende av storleken. Skillnaden ört–träd är alltså inte entydig ens hos Niklas. Och McMahons fyra är mitten av svärmen bland rekordträd, inte ett mått på träd i allmänhet.
4. **Rad 360–365 och avsnittet om allometrin (`niklas-2001`): "the allometry is what the mechanics gives".** `niklas-2004` (samma författare) hävdar att skalningen av höjd och massa styrs av tillväxt och hydraulik, "not mechanical", och att 2/3-regeln bryts av små och medelstora plantor. `mullerlandau-2006` och `kozlowski-2004` ifrågasätter skalningsteorin som helhet. Likheten mellan exponenterna 1/4 och 0,264 bör inte läsas som bekräftelse.
5. **Rad 125–127: "Potential heights range from about five centimetres to more than fifty metres".** Falster och Westobys spann är snävt: `diaz-2016` har 0,001–90 m (tabell 1) och `koch-2004` det högsta levande trädet på 112,7 m.
6. **Rad 119–124: tragedin som allmän sanning.** Stämmer med `king-1990` och `anten-2005`. Men `dybzinski-2011` finner att avvägningen hos träd står mellan finrötter och ved, inte mellan blad och stam, och `ryan-2006` att det inte är belagt att höjdens hydrauliska kostnad förklarar gamla bestånds lägre produktion. "Not a triumph of biological productivity" är teori med svagt direkt stöd i mätningar.
7. **Rad 53–56: "roots take between 46 and 95 per cent of it"** gäller produktionen. Av den stående *biomassan* ligger omkring 79 % under jord i tempererad gräsmark (`jackson-1996`, kvot 3,7) [egen räkning]. Kapitlets inledning ("a mass of pale roots that often weighs as much as the shoot, or more") är i underkant för gräsmark: fyra gånger så mycket är biomets medel. Samtidigt strök `mokany-2006` 62 % av litteraturens kvoter som opålitliga, så talet bör ges med förbehåll.
8. **Rad 44–49: "Real plants are less flexible than the theory allows."** Stöds, men Poorters starkaste fynd saknas: plantans *storlek* flyttar fördelningen mer än miljön (s. 37), och svaret på torka är litet tills torkan är svår (s. 34). Modellens fasta rotandel avviker alltså mest genom att inte följa storleken.
9. **Rad 356–357: "against 2 to 5 per cent in real trees".** 2 % vid ett ton är belagt (`poorter-2012`, s. 37); 5 % är inte belagt i någon läst källa.
10. **Rad 250–252: "The herb rebuilds its stem every season and stays below half a metre".** Halvmetern är urvalet i `niklas-1995`, inte en gräns för örter; `diaz-2016` visar örter som en egen tät fläck i dragrummet men ger ingen sådan gräns. Formuleringen bör knytas till Niklas urval.
11. **Avsnittet om skotten:** kapitlet låter veden vara det som skiljer trädets livsform från örtens. `linder-2018` och `manske-1999` lägger till det andra halva skälet för gräsen: knoppar och tillväxtzoner vid marken. Det saknas helt i kapitlet och i modellen.

Det som stämmer och får stöd: Moles tal (rad 163–166); McMahons fyra som storleksordning; att marginalen är en vindfråga (`eloy-2011`, `king-1990`: större träd har tjockare stammar än väntat "to withstand disproportionately greater wind forces"); att vegetativ förökning dominerar i gräsmark; Bloom, Chapin och Mooneys bild som teori, med Poorters förbehåll.

---

## Påståenden jag inte lyckades belägga

1. Brouwers levnadsår och senare tjänster (professuren). Biografin (`vanandel-1983`) gick inte att hämta.
2. Thornleys ekvationer och ordet "transport-resistance"; bara sammanfattningarna är lästa.
3. Mokanys kvoter per biom (också för tempererad gräsmark) och Poorters biomvärden i figur 5.
4. Weavers sidnummer för enskilda arter (texten är teckentolkad) och rotmassa per yta; hans senare arbeten (Weaver och Darland 1949, Weaver 1958) är bara sedda i en referenslista.
5. Kritiken mot Gersanis försök (krukvolymen).
6. Donald 1968 i original; Austins tal per sort (stråhöjd, index); Heddens översikt utöver sammanfattningen; tal för hur mycket kortare dvärgvetet är.
7. Skördeförlust vid liggsäd och stråets mekanik (`berry-2004` oläst). Gräsens ihåliga strå har ingen ny läst källa.
8. Kochs mätvärden och metoden bakom 122–130 m; dagens rekordträd (Hyperion, omkring 115–116 m enligt gängse uppgift).
9. Ryan och Yoder 1997 i original.
10. Dixon och Jolys sammandrag från 1894 (Proc. R. Soc. 57); bara avhandlingen från 1895 är läst.
11. Greenhill 1881 i original; McMahon och Kronauer 1976.
12. West, Brown och Enquist 1999 och Enquist, Brown och West 1998 i original (båda bakom betalvägg); talen −4/3 och 3/4 är sedda bara i en sökträff.
13. Exponenten i `niklas-2010` och hela resonemanget i `niklas-2004`.
14. Leonardos egen anteckning i original (citatet är Eloys, ur Richters utgåva).
15. Yoda m.fl. 1963 och Westoby 1984 i original; härledningen av −3/2.
16. Skottäthet i fårbetad eller kortklippt vall (tiotusentals per m²) och i naturlig gräsmark; `thom-1993` ger bara mjölkvall. Matthews egna tal.
17. Harberds ålder på rödsvingelklonen.
18. Briske 1991 (kapitlet om gräsens utvecklingsmorfologi i Heitschmidt och Stuth) gick inte att nå; `manske-1999` står i dess ställe och är en sekundär sammanställning.
19. Örtstjälkars torrdensitet (underlagets öppna punkt): ingen källa funnen.
