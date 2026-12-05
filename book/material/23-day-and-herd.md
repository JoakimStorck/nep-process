# 23 Dygnet och flocken — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller (sömnen: `docs/varldens-skala.md` 2.3;
flocken och sällskapet: `docs/synens-axlar.md` 4 och 11).*

## Kapitlets bärande fråga

Hur får en simulerad värld ett dygn: djur som blir lugna vid solnedgången,
somnar när sömntrycket når en tröskel och vaknar i gryningen? Och hur kan
djur som bara ser några meter genom ängen ändå hålla ihop i par och
flockar? Läsaren ska se att båda svaren byggs av samma slags mekanism, ett
behov som växer och mättas, och att flocken i modellen är halvvägs mellan
Reynolds boids och en flock byggd ur beteenden.

---

## 23.1 Sömnen

**I naturen.**

- *Tvåprocessmodellen.* Borbély 1982 (`borbely-1982`, sammanfattningen)
  delade sömnregleringen i två processer:
  - **Process S**, sömntrycket, stiger under vaken tid och faller
    exponentiellt under sömn. Trycket vid insomningen beror alltså på hur
    länge djuret varit vaket.
  - **Process C** är dygnsrytmen, en inre klocka oberoende av sömnen.

  Sömnens början och längd bestäms av de två tillsammans. Modellen gäller
  enligt Borbély även djur.
- *Förlorad sömn tas inte igen i tid.* Den ersätts i stället av djupare
  sömn. En försöksperson som varit vaken i 264 timmar sov sedan bara 14,4
  timmar (Gulevich m.fl. 1966, återgivet i Borbély 1982, s. 195). Eftersom
  S klingar av exponentiellt förlängs sömnen inte mycket (s. 199–200).
- *Trösklar.* Daan, Beersma & Borbély 1984 (`daan-1984`) gav modellen två
  trösklar som följer dygnsrytmen:
  - S stiger mot den övre tröskeln, och då somnar man;
  - S faller mot den nedre, och då vaknar man;
  - hos människa är uppbyggnaden 0,055 per timme och avklingningen 0,238
    per timme, alltså tidskonstanterna 18,2 och 4,2 h (IIA);
  - uppvaknandet blir mer samlat i tid än insomningen, och det faller ut ur
    vinklarna där S skär trösklarna (IIIC).
- *Sömnbehovet är ärftligt.* Hos sex inavlade musstammar varierar
  uppbyggnadens tidskonstant 5,3–12,6 h, medan avklingningens är 1,5–1,9 h
  och lika över stammarna (Franken m.fl. 2001, `franken-2001`, tabell 1).
  Stress och aktivitet under sömnberövandet bidrar inte nämnvärt till
  återhämtningen. Trycket kommer ur den vakna tiden (Discussion, s. 2620).
- *Hur mycket djur sover* varierar enormt. Fladdermöss och pungråttor sover
  18–20 h per dygn, elefant och giraff 3–4 h (Siegel 2005, `siegel-2005`,
  manusets s. 3–4). Mönstret har två delar:
  - köttätare sover mest och växtätare minst;
  - **bland växtätare sjunker sömnen med kroppens massa**, men inte bland
    köttätare och allätare.

  Siegel ger två förklaringar: stora betare är mer utsatta, och de måste
  vara vakna längre för att hinna äta tillräckligt av en energifattig föda
  (manusets s. 8).
- *Hjärnans takt sätter tidsskalorna.* Savage & West 2007 (`savage-2007`,
  sammanfattningen) förklarar varför en mus sover omkring 14 timmar och en
  elefant 3,5. Över 96 arter är det hjärnans ämnesomsättning, inte hela
  kroppens, som sätter sömnens tidsskalor. Datasetet går tillbaka på
  Allison & Cicchetti 1976 (`allison-1976`, skannad).
- *Kronotyp.* Individer skiljer sig i dygnsklockans fas, och skillnaden är
  delvis ärftlig. [allmän kunskap — källa behövs]
- *Halvsidig sömn.* Hos delfiner och sälar sover en hjärnhalva i taget
  (Siegel 2005). Det visar att sömnen är tvingande även där den är farlig.

**I modellen.**

- *Natten* (0391, *Byggt*, beslutat 5 december). Klockan är soltid, och
  sol- och nedgång kommer ur dagslängden (`klimat.solens_upp_och_nedgang`,
  FAO-56 ekv. 34). Från solnedgången **vilar** djuret
  (`Population._nattens_lage`). Det betyder att:
  - bara flykt, nedkylning och svält kan vinna anspråken
    (`NATTENS_VACKARE`);
  - vinner inget står djuret stilla och betar inte;
  - det ropar inte och svarar inte på rop;
  - två vilande parar sig inte.
- *Sömntrycket* (0393, *Byggt*). Sömntrycket `S` är ett tal per djur
  mellan 0 och 1 (`phenotype.somn_steg`).
  - Vaket stiger det mot 1 med tidskonstanten `τ_v`.
  - Sovande faller det mot 0 med `τ_s`.
  - På natten somnar djuret när `S ≥ H` och vaknar inte av sig självt.
  - På dagen somnar det inte, och den som sover vaknar när `S < H`.
  - Dygnsrytmen C är alltså solen, som styckvis konstanta trösklar: natt
    och dag.
- *Tröskeln H* väljs per djur så att ett ostört djur i jämvikt sover
  `somn_h_per_dygn(M)` timmar, med slut vid soluppgången (`somn_troskel`).
- *Följder som faller ut ur mekanismen:*
  - lugnet före insomningen;
  - gryningen förankrar fasen: den som somnat sent har högre tryck och
    somnar tidigare nästa kväll;
  - återhämtningssömn efter en störd natt;
  - korta nätter ger kortare sömn.
- *Den som väcks* av hot, kyla eller svält lämnar inte sömntillståndet.
  Det somnar om när väckaren inte längre vinner.
- **Inget slumpbrus** (*Beslutat*). Spridningen mellan djuren kommer ur
  kroppen och djurets egen historia.

**Förankring.**

- Sömnens längd är `9,47 · M^−0,159` timmar per dygn, anpassad i projektet
  till de 32 växtätarna i msleep-datasetet (Allison & Cicchetti 1976 och
  Savage & West 2007), med r = −0,88. Det ger 10,6 h vid 0,5 kg, 9,2 h vid
  1,2 kg och 8,5 h vid 2 kg. Regressionen är projektets egen, inte ett tal
  ur artiklarna.
- Tidskonstanterna är en tvåpunktsallometri mellan musen (Franken 2001:
  8,3 h och 1,7 h vid 0,029 kg) och människan (Daan 1984: 18,2 h och 4,2 h
  vid 70 kg, där massan är antagen). Det ger 12,1 h och 2,6 h vid 1,2 kg.
  Konstanterna är *Förslag* i grunddokumentet. De avgör hur stark
  återhämtningen blir, inte jämviktens sömn.
- *Mätt med timtick* (`runs/p0393`, `oppen6` frö 1–8, 150 dygn):
  - djuren sover 38 % av djurtimmarna och väcks 1,4 %;
  - andelen som sover per timme är 49 % kl. 19, 65 % kl. 20, 94 % kl. 21,
    100 % kl. 22–04, 4 % kl. 05 och 1 % på dagen;
  - insomningen sprids alltså över tre timmar, medan uppvaknandet samlas i
    gryningen, precis som Daan förutsade;
  - populationen ligger inom bruset mot sömnen på klockslag (0392).
- Formen bekräftas av källorna på tre punkter: trycket kommer ur vaken tid
  (Franken), återhämtningen är liten (Borbély, i modellen 0,75 h efter en
  hel natt utan sömn), och uppvaknandet är mer samlat (Daan).

**Friheter.**

- **Dygnsrytmen är solen.** Det finns ingen inre klocka, ingen fri
  dygnsrytm, och natten är lika varm som dagen.
- **Trösklarna är styckvis konstanta.** Daans trösklar följer en skev sinus
  med minimum kl. 05; modellen tar gränsfallet. Daans brus i trösklarna
  (sd 0,022 per halvtimme, IIIB) är medvetet utelämnat.
- **H är kalibrerad** mot msleep-regeln. Den är inte fri.
- **Sömnen är ett enda nattpass.** Mössen som tidskonstanterna kommer från
  är nattaktiva och sover i många pass, och tvåprocessmodellens antagande
  att S bestämmer sömnens längd motsägs delvis av Franken (s. 2619).
- **Djuren är dagaktiva.** Det valdes för att synen saknar ljusnivå, inte
  för att små betare är det. Många små gnagare är nattaktiva.
- **msleep-värdena är mestadels mätta i fångenskap**, och vilda djur kan
  sova mindre.
- **Kronotypen**, ett ärftligt locus för dygnsfasen, är beslutad men inte
  byggd.

**Vägval.**

- *Tarmen band.* Sömnen på klockslag (0391) tog en tredjedel av intaget.
  Djuret åt bara de vakna timmarna, och intaget per tick hade ett tak satt
  av tarmens genomflöde. Tarmens fyllnad som tillstånd (0392) behövdes
  innan timticken kunde bli förval (0398). Ett verkligt djur fyller magen
  på dagen och smälter på natten.
- *Hur sömnen ska styras.* Användaren frågade om den ska komma på klockslag,
  med slump eller ur trötthet. Valet blev två processer utan slump
  (5 december).

> **Formler för referens.**
> ★ Vaken: `S ← 1 − (1 − S)·exp(−dt/τ_v)`. Sovande: `S ← S·exp(−dt/τ_s)`
> (Franken 2001, ekv. 1–2).
> Tröskeln `H = (1 − e^(−W/τ_v)) / (1 − e^(−T/τ_s − W/τ_v))`, där T är
> sömnen och W = 24 − T.
> Sömnens längd `T = 9,47 · M^−0,159` h (projektets anpassning).

---

## 23.2 Flocken

**I naturen.**

- *Boids.* Reynolds datormodell från 1987 visade att tre lokala regler räcker
  för att en flock ska uppstå, utan ledare: håll avstånd (separation), sök
  dig mot grannarna (kohesion) och gå åt samma håll (alignment). [allmän
  kunskap — källa behövs] Senare modeller lade reglerna i zoner efter
  avstånd (Couzin m.fl. 2002). [allmän kunskap — källa behövs]
- *Stararna räknar grannar, inte meter.* Ballerini m.fl. 2008
  (`ballerini-2008`) rekonstruerade tredimensionella positioner i
  starflockar med några tusen fåglar. Varje fågel samverkar i medel med
  **sex till sju grannar**, oavsett avstånd. Det är en topologisk regel,
  inte en metrisk. Den håller ihop flocken när tätheten ändras, till
  exempel när en rovfågel slår.
- *Betande flockar växlar mellan två lägen.* Får sprider ut sig långsamt
  medan de betar för att öka betesytan per individ, och packar ihop vid
  uppbrott och fara (Ginelli m.fl. 2015, bara läst i sammanfattningen).
  Avståndet mellan närmaste grannar hos betande får är 1,7–8,6 m efter ras
  (Arnold & Dudzinski 1978, andrahandsuppgift).
- *Synkroniserad aktivitet.* Sannolikheten att ett får blir aktivt ökar med
  antalet aktiva och minskar med antalet vilande (Gautrais m.fl. 2007,
  sammanfattningen).
- *Följandet.* Pillot m.fl. 2011 (`pillot-2011`) lät en tränad tacka bryta
  upp ur grupper om 2–8. Takten att följa är `μ = α · D^β / S^γ`, där D är
  antalet som gått och S antalet som står kvar, med α = 0,19 s⁻¹, β = 1,16
  och γ = 0,6 (ekvation 1, figur 3G). De som gått drar, de som står kvar
  håller tillbaka. Det är en "dubbel mimetisk" regel, inte ett kvorum
  (sammanfattningen).
- *Vem som leder.*
  - Att en individ bestämmer kostar gruppen oftast mer i synkronisering än
    att majoriteten gör det (Conradt & Roper 2003, `conradt-2003`).
  - I par som tjänar på att beta tillsammans uppstår ledare utan särskilda
    egenskaper, och rollen följer reserverna (Rands m.fl. 2003, återgivet i
    `rands-2008`).
  - Zebrahonor som leder har tillfälligt höga energibehov (Fischhoff m.fl.
    2007, återgivet i Rands 2008).
- *Den själviska flocken.* Under hot söker varje individ mitten för att
  ställa andra mellan sig och rovdjuret (Hamilton 1971, inte läst).

**I modellen.** Flocken är i dag fortfarande boids, med påbyggnader som
inte är boids.

- *Flockanspråket* (`Agent._flock_anspravk`, *Byggt*, nivå 6, vardag).
  Reynolds tre regler blandas till en bäring (`styrning.blanda`):
  - **separation** bort från den närmaste när avståndet är under **en
    bållängd**, 16 cm vid 0,4 kg (0381; före 0381 var zonen 35 % av
    synvidden, 25–42 m, utan källa);
  - **kohesion** mot artfrändefältets tyngdpunkt, viktad med
    `|soc_bias|`;
  - **alignment** mot kamraternas medelkurs, viktad med affiniteten.

  Under `sociability` 0,5 vänds kohesionen till undvikande.
- *Flockens minne och ropet* (22.3–22.4). Den som inte ser någon går mot
  platsen där kamraten sågs, eller mot ropet.
- *Synen sätter avståndet.* Siktlinjen genom ängen (0375) betyder att
  kontakten bara finns på några meter.
- *Invandring i grupp* (0390). Invandraren tar med sig kamrater ur
  förlagans flock, var och en med sannolikheten lika med affiniteten
  (kap. 24).
- *Häckningsfasens dragning* (`breed_pull`). Djuret drar sin egen
  parningsfas mot kamraternas, viktat med affiniteten.

**Förankring.**

- Ballerini och Pillot förankrar *riktningen* för ombyggnaden, inte
  dagens kod. Kollisionsgränsen på en bållängd är geometri, inte en
  kalibrerad konstant.
- *Mätt:*
  - Separationen som bållängd (0381) gav par kvar inom 50 m efter tio tick
    0,31 → 0,54 och avståndet till en sedd artfrände 19–33 → 10–18 m.
  - Timticken (0398, `oppen6-256`, frö 1–4, ett år) gav par kvar inom
    50 m efter tio dygn 0,42 → 0,58 och födslarna 102 → 343. Djuren som
    står still och betar i timmar håller ihop bättre än djur som tar ett
    blint dygnssteg.
  - Klustringen mot slump var 3,7× i torusvärldens baslinje (0233).

**Friheter.**

- **Boidskrafterna står kvar** tills ersättningen är mätt (regeln i
  CLAUDE.md). Användaren har beslutat att de inte hör hemma i modellen
  (4 december). Kohesionen mot tyngdpunkten och alignmenten mot medelkursen
  är alltså tillfälliga.
- **Djuret ser en granne** i artfrändekanalen. Kohesionen läser
  sektorernas fält, alignmenten de egna kamraterna. Ingen topologisk regel
  med sex–sju grannar finns.
- **Ingen packning vid fara**, eftersom det inte finns några verkliga
  rovdjur i dagens scenarier.
- **`sociability` sätts i scenariot.** Grundarna får medel 0,8 med
  spridningen 0,5 i logitrummet. Grunddokumenten kallar den "låst", men
  koden muterar locuset fritt efter grundandet (`population.py`,
  `seed_fauna`; `genetics._mutate_traits`). Se slutrapporten.

**Vägval.** Socialt födosök prövades och föll (*Falsifierat* 4 december).
Där blandades flockens kurs in i födosökets riktning. Djuren fick sämre
föda utan att hålla ihop bättre. Användarens slutsats: det som håller en
betande flock samman är att den **står stilla medan den betar**, och det
är tidsbudgeten, inte en blandning av kurser.

> **Formler för referens.**
> `soc_bias = 2·sociability − 1`; tecknet vänder kohesionen till undvikande.
> ★ Pillots följande: `μ(D, S) = 0,19 s⁻¹ · D^1,16 / S^0,6` (byggs i steg c).

---

## 23.3 Sällskapet som behov

**I naturen.**

- *Social homeostas.* Matthews & Tye 2019 (`matthews-2019`, figur 1)
  föreslår att sällskap regleras som hunger och törst. En detektor mäter
  kontakten, den jämförs med ett börvärde, och effektorer återställer den.
- *Isolering driver sökandet.* Gnagare som isolerats 2–48 timmar ägnar mer
  tid åt socialt beteende (s. 6). Kortvarig isolering ökar sökandet, medan
  lång isolering i stället ger undvikande och aggression.
- *Mekanismen i hjärnan.* Efter 24 timmars isolering förstärks synapserna
  på dopaminneuronerna i dorsala raphe hos möss (Matthews m.fl. 2016,
  `matthews-2016`, fig. 1C). Svaret är starkare vid första kontakten
  efteråt.
  - Effekten är störst hos dominanta djur (fig. 7).
  - Bara en isoleringslängd prövades, och hos kontrollerna är ökningen
    bara en trend (fig. 6E).
- *Kontakt hos kor.* Kontakt definieras som inom 2,5 m minst 10 minuter per
  dygn, och definitionen tål ändringar till 1,5–3,0 m och 20–30 minuter
  (Hansson m.fl. 2023, `hansson-2023`, s. 2688, 2691). En ko har 22–29
  sådana kontakter per dygn i grupper om 73–76 (Marina 2024b, tabell 2).
- *Isolering stressar får.* Hos får är isolering en starkare stressor än
  hantering. [allmän kunskap — källa behövs; påståendet står i
  `docs/synens-axlar.md` 11 utan hänvisning]

**I modellen.** *Byggt i 0382*, steg b av "flockningen ur beteenden".

- *Kontakten* är summan av affiniteten till dem djuret såg i sin synrunda
  och till den det senast hörde ropa, högst ett (`Agent.plan_actions`).
- *Behovet* följer underskottet `1 − kontakten` med tidskonstanten ett dygn
  (`sallskapsbehov_tau_dygn`). En främling mättar lite eftersom affiniteten
  till den är låg.
- *Anspråket `sällskap`* (`Agent._sallskap_anspravk`, nivå vardag) har
  styrkan `behovet · soc_bias`. Det siktar mot, i ordning:
  1. de sedda, viktade med affiniteten;
  2. den senast hörda;
  3. flockens minne.

  Inom en bållängd från målet tystnar det.

**Förankring.**

- Formen, ett underskott mot ett börvärde, är Matthews & Tye figur 1.
- Tidskonstanten ett dygn är en storleksordning ur "2–48 timmar".
  Grunddokumentet kallar källan svag. Matthews 2016 varken bekräftar eller
  motsäger den.
- *Mätt vid dygnstick* (`oppen6-256`, frö 1–4, 400 tick, 0381 → 0382):
  - födslarna 87 → 125, medelbeståndet 166 → 196;
  - närmaste granne närmare i alla fyra frön;
  - men par inom 50 m höll ihop sämre (0,54 → 0,39), och frö 1 i `oppen6`
    dog ut;
  - behovet var nästan alltid fullt, median 1,0. Affiniteten når sällan
    högt när djuren ser varandra under 10 m och tar dygnssteg på 6–22 m.
- *Vid timtick* (`runs/p0417`, `oppen6`, ett år) vinner sällskapet 3–4 %
  av djurtickarna och är närvarande i 30–35 %.

**Friheter.**

- **Affinitetens tidskonstanter** (7,6 och 19 dygn) och behovets (1 dygn)
  är kalibrerade eller storleksordningar, inte uppmätta.
- **Djuret har ett börvärde, och det är fullt umgänge.** Ingen individuell
  skillnad i behov finns utöver `sociability`.
- **Kontakten räknas genom synen och ropet**, inte genom lukt eller
  beröring.

**Vägval.**

- *Ett första sällskapsbehov gav ingenting* (prövat 4 december, patchen i
  `patches/`). Hälften av flockens förlorade beslut skedde inne i den gamla
  separationszonen på 25–42 m, där bara separationen verkade. Mätningen
  visade alltså att det var zonen som band, och den rättades först (0381).
- *Byggordningen* för flockningen ur beteenden:
  - (a) kollisionsgränsen, *byggt* 0381;
  - (b) kontakten och behovet, *byggt* 0382;
  - (c) synkroniserad aktivitet och uppbrott med Pillots takt, väntar på
    tidsbudgeten;
  - (d) individavståndet ur betet, väntar på ätplatserna;
  - (e) boidskrafterna bort.

> **Formler för referens.**
> ★ Behovet följer underskottet: `B ← u + (B − u)·exp(−dt/τ)`, med
> `u = 1 − min(1, Σ affinitet)` och τ = 1 dygn.
> Anspråkets styrka är `B · soc_bias`.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 23.1 | Sömntrycket S över tre dygn med tröskeln H, natt och dag skuggade; ett ostört djur och ett som väcks två timmar | diagram | `phenotype.somn_steg`, `runs/p0393/tva.py` | går att göra |
| 23.2 | Andel sovande djur per timme på dygnet | diagram | tabellen i `docs/varldens-skala.md` 2.3 (0393); `runs/p0393/v93_s*.txt` | finns (tal), diagram går att göra |
| 23.3 | Sömn mot kroppsmassa hos växtätare och köttätare, med modellens kurva 9,47·M^−0,159 | diagram | msleep-datasetet finns inte i repot | data måste hämtas |
| 23.4 | Boids tre regler mot modellens kollisionsgräns (en bållängd) och kontakten genom sikt och rop | schema | `Agent._flock_anspravk` | måste ritas |
| 23.5 | Metriskt mot topologiskt grannskap (Ballerini) | schema | Ballerini 2008 | måste ritas |
| 23.6 | Pillots följande: takten μ(D, S) för grupper om 2–8 | diagram | ekvationen, Pillot 2011 fig. 3G | går att göra |
| 23.7 | Sällskapsbehovet som reglerkrets: detektor, börvärde, effektor (efter Matthews & Tye fig. 1), med modellens storheter | schema | `docs/synens-axlar.md` 11 | måste ritas |
| 23.8 | Sammanhållningen vid dygnstick och timtick: par kvar inom 50 m efter tio dygn | diagram | KRONIKA 0398 och 0381–0382 | går att göra (tal finns) |

## Ännu inte i modellen

- Kronotypen, ett ärftligt locus för dygnsfasen (*Beslutat* som senare steg).
- Världens dygnsvariation i temperatur och ljus. Natten är lika varm som
  dagen.
- Nattaktiva djur, och en ljusnivå i synen.
- Brus i sömntrösklarna (Daan IIIB), medvetet utelämnat.
- Synkroniserad aktivitet och uppbrott, Pillots följande (steg c). Det
  kräver tidsbudgeten eller en händelsekalender.
- Individavståndet ur betet (steg d), som kräver ätplatser inom cellen.
- Boidskrafterna borttagna (steg e).
- Packning vid fara och den själviska flocken, som kräver verkliga rovdjur.
- Rang som väger in i ledarskapet.
- Spaningens och ropets kostnad, och rovdjur som hör ropet.

## Källor i kapitlet

**Ur refs/:**

- `borbely-1982`, `daan-1984`, `franken-2001`, `siegel-2005`, `savage-2007`
  och `allison-1976` (skannad, utan textlager): sömnen;
- `ballerini-2008`, `pillot-2011`, `conradt-2003` och `rands-2008` (txt):
  flocken;
- `matthews-2019`, `matthews-2016`, `hansson-2023`, `marina-2024a` och
  `marina-2024b`: sällskapet.

**Saknas och behövs:**

- Reynolds 1987 (boids) och Couzin m.fl. 2002, ingen fil;
- Ginelli 2015 och Gautrais 2007, bara sammanfattningar, spärrade för
  automatisk hämtning;
- Rands 2003, saknas;
- Arnold & Dudzinski 1978, bara andrahandsuppgift;
- Hamilton 1971, inte sökt;
- en källa för fårens isoleringsstress;
- en källa för kronotypens ärftlighet;
- msleep-datasetet som fil för figur 23.3.
