# nep-process — Arbetsplan

*Skriven 29 november 2026, efter 0270. Det här är planen framåt och inget
annat. Historiken, med vad som gjorts, varför och vad det mätte, står i
`KRONIKA.md`. Den gällande sanningen per område står i grunddokumenten i
`docs/` (tabellen i CLAUDE.md). Planen uppdateras när ett paket avslutas,
ändras eller får ett beslut.*

---

## 1. Läget efter 0270

**Floran** har verkliga proportioner och en ljusbudget med källor:

- **Ljuset** kommer ur instrålningen: latitud, årstid och molnighet ur
  CRU-data, och ljusutnyttjandet ur Ruimy 1995 (0266–0267).
- **Bladytan** följer Wright 2004 (0268).
- **Kvävet** kommer ur luften, genom fixering och nedfall (0269).
- **Vattnet** begränsar kolets inkomst, så fröna betalar också för det (0270).

Tre resultat bär planen:

- **Vattnet binder 83 % av plantorna.** Vattenåtgången per kilo,
  `water_per_kg`, är fortfarande ett kalibrerat tal utan enhet, satt mot ett
  ljustak som inte längre finns.
- **Produktionen är 38 g/m² och år,** mot 200–500 i en verklig fuktig
  gräsmark (Scurlock). Den har ingen årstid som följer solen, utan är lägst
  på sommaren, som en vattengräns ger.
- **Den första splittrande selektionen har uppstått:** strukturandelen väljs
  nedåt där vattnet binder och uppåt där näringen gör det. Rotandelen väljs
  nu, men delar sig inte rent.

Två saker gör varje mätning dyrare än den behöver vara:

- **Startens transient.** Sådden lägger ut 714 g/m², och floran driver i mer
  än 25 år efter det.
- **Faunans tak.** Med mer föda boomar faunan upp till `max_antal`. Det kostar
  1,5–3 s per tick, och utfallet mäter taket, inte regleringen.

**Faunan** har aptit ur tarmen och betar blad (0258–0263). Den boomar och
kraschar fortfarande: konkurrensen är ren scramble, utan någon reglering som
verkar.

---

## 2. Arbetspaket i ordning

Varje paket mäts före och efter, en ändring per commit, med fem frön för
dynamiken. Grunddokumentet för varje paket står inom parentes.

### P1. Starten i jämvikt (`docs/vaxternas-livscykel.md` 10.4)

*Mål:* en körning ska börja nära sin jämvikt, så att mätningar inte blir
transienter och starten inte kostar miljontals plantor.

*Form, beslutad 29 november:* startläget räknas fram av en egen modell för
jämvikten. Den skattar jämvikten per cell ur cellens drivare (ljus, vatten,
kväve) med Liebigs struktur och några få parametrar, gemensamma för alla
celler och världar. Parametrarna lärs ur tidigare körningars sluttillstånd,
som sparas som träningsdata och aldrig som startvärde. Ingen sparad värld,
inga vikter per cell.

1. **Instrument:** spara sluttillståndet per cell med drivarna
   (bitidentiskt). *Klart i 0271* (`jamvikt.py`, `--jamvikt-ut`).
2. **Första anpassningen** mot fem frön efter 0270. *Klar:* massan per cell
   är brus, men väntevärdet följer markvattnet utan växter inom 1 %. Ljus och
   kväve kan inte identifieras ur en enda värld, så träningen måste spänna
   över inställningarna (latitud, bördighet, kväve, terräng).
3. **Starten ur skattningen**, mätt som drift under de första 100 månaderna.
   *Byggd i 0272* (`flora.sadd: jamvikt`). Driften sjönk kraftigt, i massa
   från 165 % till 49 % och i antal plantor från 480 % till 24 %, och körningen
   går fyra gånger fortare. Men den hamnar i ett annat tillstånd, med
   strukturandel 0,58 mot 0,69 och produktion 50 mot 38: den gamla jämvikten
   var formad av den överfulla sådden.
4. **Nästa:**
   - mät historieberoendet: konvergerar de två tillstånden på längre sikt?
   - låt modellen skatta egenskaperna (strukturandel, rotandel);
   - träna om på körningar som startat ur skattningen;
   - bredda träningen över inställningarna.

Hör hit: `flora.plantmassa` i scenariot har ingen läsare, och 23 % av de
sådda plantorna svälter ihjäl vid första ticken.

### P2. Vattnet i millimeter (`docs/geologin-och-vattnet.md` 7.1)

*Mål:* markvatten, nederbörd, avdunstning och transpiration i mm, med
konstanter som har enhet och källa. Hydrologin är densamma; nivåerna flyttas
bara där enheterna kräver det. `soil_capacity`, `et_max`, `rain_base` och
`water_per_kg` får enheter.

### P3. Vattnets pris ur klimatet (`docs/vaxternas-livscykel.md` 10.6 steg 3)

*Mål:* `water_per_kg` ersätts av `ET₀ · 1000 / WP*`, där WP* är 17 g/m² för
C3 (FAO 66). ET₀ räknas ur FAO-56 Penman–Monteith med klimatet. Dygnets
temperaturspann anpassas mot CRU, som solskenet i 0266. Vattnets pris får då
en årstid, och produktionen kan få sin.

*Förutsägelse:* lägre transpirationskvot på våren än på sommaren, och
produktionen förskjuts mot försommaren.

### P4. Kvävets kvarhållning: humus (`docs/geologin-och-vattnet.md` 7.5, 7.9)

*Mål:* det fria kvävet, 17 g/m² som lakas ut, binds i ett långsamt
organiskt förråd. Källa: Schmidt 2011, omsättning på år till decennier i
ytjorden. Booth 2005 visar att tre fjärdedelar av det mineraliserade tas upp
igen direkt.

### P5. Faunans reglering (`docs/design-regleringen.md`)

*Mål:* att faunan inte boomar till taket och kraschar.

- **Viktigaste fyndet hittills:** födan är inte lokalt knapp där djuren
  strider, så kraschen kommer ur något annat.
- **Första steget är en mätning:** var och när födan är knapp.
- **Beslutade inriktningar som väntar:** händelser längs banan i stället för
  i ändpunkterna (`docs/synens-axlar.md` 10b), och bete bara i strövfart, med
  en tidsbudget för vila, bete och förflyttning.

### P6. Florans strategier (`docs/vaxternas-livscykel.md` 10.3, 10.5)

I ordning:

1. **Bladekonomin:** LMA som axel mellan snabb och sparsam (Wright 2004).
2. **Kronan ur ljuset**, med kompensationspunkt ur Monsi & Saeki, och sedan
   stjälkens styvhet (steg 4).
3. **Symbiotisk fixering och klonal tillväxt.**

Skuggans nisch kan inte uppstå förrän beståndet sluter sig. Därför kommer
paketet efter P2–P4.

### P7. Platsens egenskaper (`docs/geologin-och-vattnet.md` 7)

Jorddjup och de egenskaper som platsen äger och beståndet inte kan ändra.
Heimsaths jämviktsdjup föll på krav (b). Hit hör också topografin, som är
flack (relief 5 m inom 100 m). Den kan bli en starkare växtbetingelse.

### P8. Skala: större världar och fler plantor (`docs/varldens-skala.md`)

*Mål:* att kunna köra världar på 1024² och 2048² celler, alltså 115 och 420
km² mot dagens 6,6. Det behövs för faunan, som är för fåtalig i f6-256 för att
slumpen vid grundandet inte ska avgöra, och för migration, flockstruktur och
artbildning. *Cellstorleken behålls* (100 m², 10 m, användarens beslut 30
november). Utan åtgärder kostar 2048² omkring 64 gånger mer, 4–8 s per tick,
och omkring 25 miljoner plantor.

1. **Profil vid 1024²** utan fauna: var tiden går (världens pass, florans
   kärna, spatialindex, anspråk, spridning) och minnet. Inget optimeras
   före profilen.
2. **Florans takt:** tillväxtpasset var sjunde dygn, i tre varianter mätta mot
   dygnstakten över minst 150 år och mot facittabellen i
   `rapporter/2026-11-30-floran-500-ar.md` 3.4:
   - (a) alla plantor var sjunde dygn;
   - (b) en sjundedel av plantorna varje dygn;
   - (c) en sjundedel av cellerna varje dygn, med alla plantor i en cell
     tillsammans. (c) är förslaget: rättvis konkurrens inom cellen och jämn
     kostnad. (b) gör uppdateringsfasen till en dold egenskap som påverkar
     fitness, och (a) låter vatten och kväve ligga orörda i sex dygn.

   Det avgörande måttet är hur mycket vatten- och kvävebudgeten flyttar sig.
   Därefter kommer världens långsamma pass (nedbrytning, urlakning, sediment)
   i egen takt, enligt kadensklasserna.
3. **Parallella rutor:** världen delas i block på var sin kärna, med
   kantutbyte för spridning, anspråk och djur. Parallelliseringen 0117 föll på
   Amdahl vid 256². De seriella delarna måste bort först, och det ska räknas
   igenom innan något byggs.
4. **Färre slots:** kloner för gräs och örter och kohorter för groddplantor
   (P6, `docs/vaxternas-livscykel.md` 10.4).

*Förväntan:* i storleksordningen hundra gånger tillsammans (kadensen 3–5,
rutorna 8–15 på 24 kärnor, färre slots 2–5), så att 2048² går ungefär som
256² gör i dag. Steg 2 prövas tidigt, eftersom det också kortar varje
långkörning.

---

## 3. Beslut som väntar på användaren

| beslut | paket | var det står |
|---|---|---|
| jordmodellens form efter att Heimsath föll | P7 | geologin 7.8 |
| MLP:ns kursutgång, där augustibeslutet om viktade drifter är ersatt i praktiken men aldrig återkallat | — | `docs/synens-axlar.md` |
| faunans tak: höja `max_antal`, mäta under taket eller vänta på P5 | P5 | KRONIKA 0270 |

---

## 4. Parkerat

Inte nu, men inte bortglömt:

- **Prestanda:** målet på 30 ms per tick, per-agent-Python och 65 anrop av
  `cell_of` per djur och tick. Floran först; skalningen står i P8.
- **Arter:** partnerval på synliga egenskaper (`docs/design-arter.md`).
- **Faunans kropp:** se listan i 5.3.
- **Scenarioformen:** `dt` i varje scenario, kalibreringsblock, och vem som
  vinner av fil och flagga.

---

## 5. Öppna punkter ur krönikan, sorterade

Krönikans tabell hade 84 öppna punkter den 29 november. Här står de som
fortfarande gäller, sorterade. Formuleringen är förkortad, och detaljen
finns i krönikan.

### 5.1 Hör till ett paket

- P1: världen skapas överfull, och transienten är 200–300 månader; sådden
  skapar plantor som inte bär sig; `flora.plantmassa` saknar läsare.
- P2–P3: markmodellens storheter saknar enhet; produktionen saknar årstid.
- P4: näringen är florans egen (mineraliseringen är 14 gånger vittringen),
  och bördigheten följer beståndet.
- P5: boom och krasch i alla körningar; konkurrensen är ren scramble;
  fortplantningen läser inte trängseln; livshistorien skenar under boomen;
  designskissen för reglering; förtur vid betet ger nästan inget; rang kräver
  återseende; födan är inte lokalt knapp där djuren strider; faunans tak;
  parningsmisslyckande under ~500 djur; parningsradien mot steget per tick;
  ticken som en rak linje mellan två ändpunkter; bete i varje tick.
- P6: olika växtstrategier uppstår inte; ingen planta når sin vuxenmassa;
  temperaturgrinden verkar inte på kolet; miljön varierar mest i cellskala.
- P7: jorddjupet ur Heimsath föll; topografin är flack; reliefens 53 m i
  scenariot stämmer inte med landets 20–29 m.

### 5.2 Små rättelser, oberoende av paketen

- Floran har ingen ålder i `store.age`.
- Etableringens trängsel räknar en annan storhet än upptaget
  (`vaxternas-livscykel.md` 12).
- Florans mutationsklämma är hårdkodad till ±2,5 mot `traits_clip` 4,0.
- Riskbedömningen läser motpartens arvsmassa.
- Döda fält: `risk_aversion`, `flee_radius`, `attack_energy_gain`,
  `ray_eccentricity`, `n_rays`, `store.sense_radius`, `store.sense_rate` och
  `flood_tolerance`.
- `check_sparse_fields` prövar inte `carcass`.
- Kostens avvägning ligger på fel komponent (`_digest`).
- Katabolismens behov räknas med `E_labile` och bryter ned 1,85 gånger för
  mycket.
- Kadavrets energi räknas med förnans konstant.
- Sektorpercepten läser `ray_len_front` från det första djuret.
- Världsloggens `nutrient_in_flora` saknar reserven och reproduktionspoolen.
- Sammanfattningen saknar väg för en körning utan fauna.
- Ett `cell_idx`-brott i p194, en slot av 1,2 miljoner.

### 5.3 Faunans kropp och livshistoria (parkerat)

- Hungern ser bara energi, inte kväve.
- Köttätare äter för lite per mål.
- `M_target` driver i stället för att väljas.
- `_T_N_POOL` nålas mot taket.
- Reserven belastar inte rörelsen.
- Graviditeter avbryts aldrig.
- Startdjuren har 6 % reserv.
- Skade- och reparationssystemet är nästan inert.
- Barnets startreserv betalas till 43–74 %.
- `M_peak_tau`, `dD_starve` och dödsfall med fett kvar.
- Reparationen betalas till 80–86 %.
- Nyfödda utrustas mot fel tak.
- `M_repro_frac` är för liten.
- Kullstorleken som ärftlig axel.
- Bäraren väljs på massa.
- `repro_cooldown_s` bär två saker.
- Anspråkens styrkor.
- Hanteringstiden.
- Tröttheten har månaders tidsskala.
- Värmeanspråken styr efter brus.
- Ärftliga loci beter sig som släktmarkörer.
- Bärarandelen −2,2 SD.
- Tre frön avgör inte populationens öde.
- Kontrollen av utdöendet vid månad 105.
- Hungern påverkar inte striden.

### 5.4 Avslutade eller inaktuella sedan krönikans tabell skrevs

- Bladytan på 182 m²/kg rättades i 0268.
- Ljustaket utgick i 0267, och ljuset har årstid sedan 0266.
- Födans smältbarhet löstes i 0261–0263.
- Flockningen är inte problemet (0233).
- Fröregnet halveras inte (p201).
- Steget mot synvidden är omformulerat (25 september).
