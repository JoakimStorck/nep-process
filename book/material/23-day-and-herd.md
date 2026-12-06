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


---

# Kapitel 23 (dygnet och flocken): källunderlag

*Källpass 6 december 2026. Kapitlet: `book/chapters/23-day-and-herd.tex`
(291 rader, läget vid 0425). Underlag: `book/material/23-day-and-herd.md`,
`docs/synens-axlar.md` (4 och 11), `docs/varldens-skala.md` (2.3).
Arbetsfiler: `k23/` (cr = Crossref-poster, oa = OpenAlex-poster, pdf =
hämtade pdf:er, txt = textlager ur dem och ur fulltext-XML, reftxt =
textlager ur pdf:er som redan låg i `refs/` (OCR för allison-1976, som är en
bildskanning), `dl/*.xml` = fulltext ur NCBI E-utilities (efetch, db=pmc),
`dl/abstracts.txt`, `dl/pubmed-abs*.txt` = sammanfattningar ur
Crossref/OpenAlex/PubMed, `hamtlogg.tsv` = hämtförsök med http-kod).*

Läsnivåerna inom hakparentes efter varje påstående:
[läst i fulltext], [läst sammanfattningen], [bara bibliografiskt belagd],
[egen räkning], [andra hand], [ej verifierat mot källan].

**Om hämtningen.** Allt har gått med klientnamnet `kallpass/1.0
(bibliographic check)`. Spärrade värdar (403, 401, botkontroll) är noterade
och lämnade; listan står sist. Inga arkivkopior, speglar eller kurssidor har
använts. Nio artiklar är lästa som fulltext-XML ur NCBI E-utilities
(författarmanus i PMC: capellini-2008, strandburgpeshkin-2015, tomova-2020,
lee-2021, snydermackler-2020, cacioppo-2009, wright-2013, yetish-2015; samt
malungo-2021, som är öppen); de har ingen sparad pdf, och hänvisningarna
ges därför som avsnitt, inte som tidskriftssidor. Borbély m.fl. 2016 är läst
i det accepterade manuset ur Zürichs arkiv (ZORA; förlagets pdf där gav
401), så hänvisningarna är avsnittsnummer. Couzin 2005, Katz 2011, Helm &
Visser 2010 och Voirin 2014 är förlagets sättning ur Konstanz arkiv (KOPS);
Helm & Visser är där en skanning med OCR-fel i textlagret (5 läst som S),
och talen nedan är kontrollerade mot sammanfattningen hos Crossref. Europe
PMC:s REST-tjänst svarade 500 eller inte alls under hela passet; de
artiklar som bara finns där som skannad pdf eller förlagsdeponerad fulltext
(conradt-1998, dacosta-2004, kikusui-2006, cameron-2009, bennie-2014,
rattenborg-2017, herbertread-2011) är därför lästa bara i sammanfattning.

---

## 1. Sömnen

### 1.1 Tvåprocessmodellen (kapitlets r. 25–43)

Omläsning av `refs/borbely-1982.pdf`: sammanfattningen säger att processen
S sjunker exponentiellt under sömn och stiger under vaka, att nivån vid
insomningen "is therefore a function of prior waking time", att C antas
styras av en cirkadian oscillator och att "sleep propensity and the duration
of sleep are determined by the combined action of the two processes" (s. 195)
[läst i fulltext]. Modellen "also encompasses sleep regulation in animals"
(s. 195, sammanfattningen) [läst i fulltext]. Försökspersonen som var vaken
264 h och sedan sov 14,4 h: s. 195, efter Gulevich m.fl. 1966; där står också
en äldre iakttagelse, 90 h vaka följda av bara 10 h sömn (Blake & Gerard
1937) [läst i fulltext; människa]. "However, due to the exponential decline
of Process S, sleep duration is not much prolonged" (s. 199–200) [läst i
fulltext]. Författarens adress är "Institute of Pharmacology, University of
Zürich" (s. 195) [läst i fulltext].

Omläsning av `refs/daan-1984.pdf`: avklingningen 0,238 per timme och
uppbyggnaden 0,055 per timme (avsnitt IIA), alltså tidskonstanterna 4,2 h
och 18,2 h [läst i fulltext; egen räkning för inverserna; människa].
Tröskeln närmas med en skev sinus (IIIA); bruset i trösklarna är 0,022
(IIIB) [läst i fulltext]. Om spridningen: "the standard deviation of the
wake-up times is consistently smaller than that of sleep onset times, again
both in simulated and actual data. These features were not built into the
design of the model but are consequences of the angles at which S intersects
with the threshold curves" (avsnittet om intern synkronisering;
grunddokumentet anger IIIC) [läst i fulltext; människa i tidsisolering].
Daan m.fl. tillägger att kvoten mellan standardavvikelserna var något
större i data än i simuleringen, och föreslår att den övre tröskeln varierar
mer än den nedre (samma stycke) [läst i fulltext]. Tidskriftens sidspann är
R161–R183 (Crossref); `references.bib` har bara "R161".

Omvärderingen 2016 (`borbely-2016`, accepterat manus): modellen "remains
conceptually useful", men S och C växelverkar fortlöpande och är "not simply
independent or additive" (sammanfattningen, 3.2–3.4) [läst i fulltext].
EEG-långvågsaktiviteten speglar snarare avklingningens *takt* än S självt,
"as was originally postulated" (2.2) [läst i fulltext]. Starkt morgonljus,
som flyttar fram dygnsrytmen, flyttar också fram uppvaknandet nästa dag
utan att ändra långvågssömnen (2.2, efter Dijk m.fl. 1989) [läst i fulltext;
människa; arbetet bakom: andra hand]. Hos djur är vila–aktivitetsrytmen i
tvåprocessmodellen "implicitly a marker of both C and S" (2.2) [läst i
fulltext].

Två ställen i omvärderingen rör kapitlets friheter direkt (r. 127–129):

- "In several field studies, rodents that are typically nocturnal in the lab
  may become diurnal under naturalistic conditions": taggmöss (Levy m.fl.
  2007), guldhamster (Gattermann m.fl. 2008), husmus (Daan m.fl. 2011) och
  tuco-tuco (Tomotani m.fl. 2012) (3.5) [läst i fulltext; arbetena bakom:
  andra hand].
- "Mice that are nocturnal in the lab become diurnal when they do not
  receive their food ad libitum … but have to work to obtain it, as is usual
  in nature (Hut et al., 2011)"; låg temperatur och arbete för födan flyttar
  musens aktivitet från natt till dag medan SCN behåller sin fas mot ljuset
  (3.6) [läst i fulltext; mus; arbetena bakom: andra hand].

Frankens möss (omläsning av `refs/franken-2001.pdf`): tabell 1 ger
uppbyggnadens tidskonstant 5,3 h (stammen AK) till 12,6 h (D2) och
avklingningens 1,5–1,9 h [läst i fulltext; sex inavlade musstammar].
"Nonspecific factors that inevitably accompany the SD (e.g., increased
stress and activity) do not seem to be a major contributor to the subsequent
delta power rebound" (Discussion, om experiment 2) [läst i fulltext].

Tidskonstanternas skalning. Modellens tvåpunktsallometri mellan mus
(8,3 h och 1,7 h vid 0,029 kg) och människa (18,2 h och 4,2 h vid antagna
70 kg) motsvarar exponenterna 0,10 (uppbyggnad) och 0,12 (avklingning)
[egen räkning: ln(18,2/8,3)/ln(70/0,029) = 0,785/7,789; ln(4,2/1,7)/7,789].
Phillips m.fl. 2010 (`phillips-2010`) anpassar en fysiologisk sömnmodell till
17 arter i 7 ordningar och finner att den homeostatiska tidskonstanten
växer med kroppsmassan med exponenten 0,29 ± 0,10 hos icke-primater
(R² = 0,46; figur 4 och avsnittet "Homeostatic kinetics and brain size");
en härledning ur hjärnans volym och yta ger 0,23 [läst i fulltext].
Gnagare får korta tidskonstanter (omkring 10 min till 1 h), jaguar och
elefant längre (omkring 5–10 h) [läst i fulltext]. Förbehåll: Phillips
tidskonstant är en enda storhet i en annan modell (opossum 1,8 h, elefant
11 h, människa 45 h i figur 3) och är inte direkt jämförbar med Daans två
tal; riktningen (större djur, långsammare homeostat) är densamma, lutningen
två–tre gånger brantare än modellens [egen bedömning].

### 1.2 Sömnens mängd mot massa och levnadssätt (r. 51–65, 86–89)

Omläsning av `refs/siegel-2005.pdf` (författarmanus): fladdermöss och
opossum 18–20 h, elefant och giraff "as little as 3–4 hours" (manusets
s. 3–4) [läst i fulltext]. "Sleep time is inversely correlated with body
mass in herbivores … not significantly correlated in carnivores or
omnivores" (s. 4); figur 2:s text: växtätare R = −0,77 (P < 0,001,
d.f. 24), köttätare R = −0,28, alla arter R = −0,5 (n = 71) [läst i
fulltext]. De två förklaringarna är formulerade som hypoteser: stora
växtätare "may have evolved reduced sleep amounts because they are more
vulnerable to predators than small herbivores" (med hänvisning till Lima
m.fl. 2005), och "a second hypothesis is that these grazing animals may need
to spend more time awake in order to eat because of the low calorific
density of their food" (s. 8) [läst i fulltext]. Siegel påpekar att "often,
observations of only one or two individuals are the source of the reported
sleep amount of a given species", och att ålder och hälsa skiljer mellan
djur i det vilda och i djurpark (figur 2:s text) [läst i fulltext].

Omläsning av `refs/savage-2007.pdf`: "mice sleep ≈14 hours per day relative
to the 3.5 hours per day that elephants sleep. Data for 96 species of
mammals …" (sammanfattningen) [läst i fulltext]. **Datakällan:** "All of the
sleep data are from Zepelin (33) … most values for body mass were taken from
Meddis (27)" (Methods); Zepelin (33) är ett handbokskapitel från 1989,
Meddis (27) ett bokkapitel från 1983, och Allison & Cicchetti 1976 står i
referenslistan (nr 34) men är inte datakällan [läst i fulltext]. Se
avvikelse 3 nedan.

Omläsning av `refs/allison-1976.pdf` (OCR i `k23/reftxt/`): 39 arter med
fullständiga data, ofullständiga för ytterligare 21; långvågssömnen är
negativt kopplad till en faktor för storlek, paradoxal sömn till en faktor
för fara; rovdjur "are good sleepers", hårt jagade arter "poor sleepers"
(s. 732) [läst i fulltext, OCR]. Arterna är "studied in the laboratory"
(s. 732) [läst i fulltext, OCR].

Zepelin & Rechtschaffen 1974 (`zepelin-1974`): 53 däggdjursarter; den dagliga
sömnen korrelerar positivt med ämnesomsättningens takt och negativt med
största livslängd och hjärnvikt [läst sammanfattningen].

Lesku m.fl. 2006 (`lesku-2006`): med oberoende kontraster och stiganalys
sover arter med högre relativ basalomsättning mindre långvågssömn, och REM
är den enda sömnvariabeln som starkt påverkas av predationsrisken [läst
sammanfattningen].

**Capellini m.fl. 2008 (`capellini-2008`) är den viktigaste motvikten.**
Total sömntid varierar från 3 h (åsna) till 20 h (bältdjur) (inledningen).
Med fylogenetisk kontroll och bara jämförbara mätningar (EEG, minst 12 h
inspelning; 61 landlevande arter) gäller:

- sömnen korrelerar *inte* med kroppsmassan (total sömn: t58 = −1,46,
  R² = 0,04, P = 0,149) (Results);
- sömnen minskar hos mer växtätande arter (total sömn: t39 = −3,39,
  R² = 0,23, P = 0,002), vilket är "consistent with both increased predation
  pressure in herbivorous mammals, and greater foraging requirements"
  (Results);
- sömnen minskar när sovplatsen är mer utsatt, men också hos arter som
  sover socialt (Discussion);
- relativ basalomsättning är negativt korrelerad med sömnen (total sömn:
  t40 = −2,59, R² = 0,15, P = 0,013), tvärt emot energisparhypotesen
  (Results);
- inspelningar kortare än 12 h underskattar sömnen (t8 = −6,42, P = 0,0002)
  (Results);
- sömnkvoterna bär en stark fylogenetisk signal, mot Siegels uppfattning
  (Discussion).

[allt läst i fulltext; däggdjur, laboratoriemätningar]. Capellini prövar
inte växtätarna för sig, så Siegels samband inom växtätarna är inte
motsagt, men det är inte heller bekräftat med fylogenetisk kontroll [egen
bedömning].

Gravett m.fl. 2017 (`gravett-2017`) räknar om Siegels data (inledningen,
figur 1):

- alla däggdjur utom elefanten: TST = 17,946 · Mb^−0,076 (r² = 0,25,
  P = 0,0019), "although only 25% of the variance in TST is explained";
- bara växtätare utom elefanten: TST = 21,995 · Mb^−0,14 (r² = 0,67,
  P = 0,0611), "the regression only approaches significance". (Textlagret
  har tappat minustecknet och decimaltecknet, "Mb − 014"; exponenten −0,14
  följer av de förutsagda 2,45–2,81 h för 2 400–6 300 kg, med massan i
  gram.) [läst i fulltext; egen räkning för exponenten och enheten]

Omräknat till kilogram blir växtätarregressionen ungefär 8,4 · M^−0,14 h,
att jämföra med modellens 9,47 · M^−0,159: vid 1,2 kg 8,1 h mot 9,2 h, vid
4 000 kg 2,6 h mot 2,5 h [egen räkning: 21,995 · 1000^−0,14 = 8,36].
Projektets anpassning ligger alltså nära en oberoende räkning på Siegels
växtätare, men den oberoende räkningen når inte signifikans.

### 1.3 Sömn i det vilda mot i fångenskap (r. 125–126)

- Sengångare (*Bradypus variegatus*), tre vuxna honor med EEG i regnskog på
  Barro Colorado, Panama: 9,63 ± 0,51 h per dygn, "over 6 h less than
  previously reported in captivity", där 15,85 h uppmätts (Galvão de Moura
  Filho m.fl. 1983) (`rattenborg-2008`, sammanfattningen och Results) [läst
  i fulltext]. Författarna påpekar att fångenskapsstudien också innehöll
  ungdjur, vilket kan ha höjt talet (Discussion) [läst i fulltext].
- Två sengångararter i det vilda, en på fastlandet med rovdjur (*B.
  variegatus*, 9 djur) och en på en ö utan (*B. pygmaeus*, 6 djur): båda sov
  9–10 h per dygn; rovdjurstrycket påverkade *när* de sov, inte hur mycket
  (`voirin-2014`, sammanfattningen) [läst i fulltext].
- Afrikansk elefant, två vilda matriarker i Chobe nationalpark,
  aktivitetsmätare i snabeln i 35 dygn: i medel 2 h sömn per dygn, mest
  mellan kl. 02 och 06, "the shortest daily sleep time of any mammal
  recorded to date"; sömn liggande bara var tredje eller fjärde natt; vid
  fem tillfällen upp till 46 h utan sömn, utan återhämtningssömn efteråt
  (`gravett-2017`, sammanfattningen) [läst i fulltext]. Tidigare tal:
  3,10–6,90 h, med 3,17–3,36 h i det vilda (inledningen, tabell 1) [läst i
  fulltext; arbetena bakom: andra hand]. Mätningen är inaktivitet, inte EEG.
- Strimmig gnu (*Connochaetes taurinus*), två vuxna tjurar fångade i det
  vilda och hållna i hägn om 200 m², polysomnografi i 72 h: 4,53 ± 0,12 h
  sömn per dygn, varav REM 0,28 h; sömnen låg mest i mörkret, under de
  tidiga morgontimmarna, och var polyfasisk (34 NREM-episoder per dygn)
  (`malungo-2021`, Methods, Results och Discussion) [läst i fulltext]. Samma
  källa återger för tamdjur: ko 3,97 h, får 3,85 h, gris 7,82 h (Ruckebusch
  1972), get 5,4 h, giraff 4,6 h (beteende; Tobler & Schwierin 1996),
  arabisk oryx 6,60 h på vintern och 3,77 h på sommaren (Davimes m.fl. 2018)
  [andra hand genom malungo-2021; oryxtalen också i sammanfattningen av
  Davimes 2018, där 6,69 h står för vintern].
- Översikten Rattenborg m.fl. 2017 (`rattenborg-2017`): de första studierna
  i det vilda visar stor variation mellan individer, och att sömnens längd
  inte är fast ens inom en individ utan följer ekologiska krav [läst
  sammanfattningen].
- Människa utan elektriskt ljus (tre folk: hadza, san, tsimané): sömnperiod
  6,9–8,5 h, sömn 5,7–7,1 h; nästan en timme längre på vintern
  (`yetish-2015`, sammanfattningen) [läst i fulltext].

Modellens kurva mot de vilda talen [egen räkning med 9,47 · M^−0,159]:
vid 50 kg (antagen massa för ett får) 5,1 h, mot Ruckebuschs 3,85 h för får
[andra hand]; vid 4 000 kg 2,5 h mot Gravetts 2 h.

### 1.4 Sömn och predationsrisk

Allison & Cicchetti 1976 och Lesku 2006 ovan. Lima m.fl. 2005 (`lima-2005`)
är källan Siegel anför för att stora växtätare är mer utsatta; arbetet är
inte åtkomligt [bara bibliografiskt belagd]. Capellini 2008: sömnen minskar
med sovplatsens utsatthet (NREM: t57 = −3,16, R² = 0,15) [läst i fulltext].
Voirin 2014: rovdjur flyttar sömnen i tid hos sengångare [läst i fulltext].

### 1.5 Dygnsrytm, gryning och skymning (r. 82–104, 113–116, 123)

- Människor i tält en vecka i juli vid 40° N, bara naturligt ljus (åtta
  deltagare): den inre klockan låg omkring 2 h tidigare än under elektriskt
  ljus, melatoninets början föll nära solnedgången och dess slut före
  uppvaknandet strax efter soluppgången; sena kronotyper flyttades mest, så
  att skillnaderna mellan individer minskade (`wright-2013`, sammanfattningen
  och Results) [läst i fulltext; människa].
- Tre folk utan elektriskt ljus: insomningen kom 2,5–4,4 h efter
  solnedgången (medel 3,3 h); uppvaknandet låg i medel en timme *före*
  soluppgången hos tsimané och hadza, "but awakening was much closer to
  sunrise than sleep onset was to sunset"; "daily variation in sleep
  duration was strongly linked to time of onset, rather than offset";
  sömnen låg i den fallande temperaturen och uppvaknandet nära dygnets
  temperaturminimum; san vaknade på sommaren 1,0 h efter soluppgången,
  tsimané 1,4 h före (`yetish-2015`, sammanfattningen och Results) [läst i
  fulltext; människa].
- Elefanterna: insomningen i medel 7 h 31 min efter solnedgången (sd
  109 min), uppvaknandet i medel 95,7 min före soluppgången (sd 57,9 min);
  inget samband mellan insomning och solnedgång (`gravett-2017`, avsnittet
  "Timing of sleep onset and offset") [läst i fulltext; afrikansk elefant,
  två djur].
- Talgoxe (*Parus major*), 98 handuppfödda fåglar ur 20 kullar: den
  frilöpande perioden 23,83 ± 0,21 h (23,4–24,4 h) i svagt konstant ljus,
  ärftlighet h² = 0,86 ± 0,24 (`helm-2010`, sammanfattningen och Results)
  [läst i fulltext]. Inledningen kopplar kronotyp till periodlängd: kortare
  period, tidigare kronotyp [läst i fulltext].
- Människans kronotyp: 351 loci i 697 828 personer; de 5 % med flest
  "morgon"-alleler sover i medel 25 min tidigare än de 5 % med färst;
  SNP-ärftligheten 13,7 % (95 % KI 13,3–14,0 %), mot 12–21 % i tidigare
  arbeten (`jones-2019`, sammanfattningen och Results) [läst i fulltext].
- Dagaktiv, nattaktiv, skymningsaktiv: "the majority of mammals are
  nocturnal"; dagaktiva och skymningsaktiva arters artrikedom följer
  tillgången på användbart dagsljus respektive skymning (`bennie-2014`)
  [läst sammanfattningen]. Hut m.fl. 2012 om temporala nischer och
  "circadian thermoenergetics" [läst sammanfattningen, ingen post].
- Aschoff 1960, Pittendrigh & Daan 1976 och Daan & Aschoff 1975 (zeitgeber,
  medryckning, årstid och latitud) är belagda men inte lästa; se listan
  utan post.

---

## 2. Flocken

### 2.1 Regler och zoner (r. 134–143, 172–181, 221–224)

Reynolds 1987 är läst i tidigare pass (`book-extra.bib`). Couzin m.fl. 2002
är fortfarande oläst (stängd hos förlaget). Zonmodellen går att belägga med
lästa källor: i Couzin m.fl. 2005 (`couzin-2005`) försöker varje individ
hålla ett minsta avstånd α till de andra, och attraheras annars till och
riktar in sig efter grannar inom räckvidden ρ (s. 513) [läst i fulltext];
Katz m.fl. 2011 sammanfattar att modellerna bygger på "a short-range
repulsion, a longer-range attraction, and/or an alignment among interacting
individuals" (inledningen) [läst i fulltext].

Omläsning av `refs/ballerini-2008.pdf`: "airborne flocks of a few thousand
members"; "each bird interacts on average with a fixed number of neighbors
(six to seven), rather than with all neighbors within a fixed metric
distance"; en topologisk växelverkan behövs för att hålla ihop flocken
under störningar, "typically predation"; exemplet är en pilgrimsfalks
angrepp (s. 1232) [läst i fulltext; stare].

Vad mätningar på riktiga djur säger om boids tre regler:

- Guldstimfisk (*Notemigonus crysoleucas*), två och tre fiskar: "Alignment
  emerges from attraction and repulsion", alltså ingen egen
  inriktningskraft; fisken styr genom fartändring och sväng; svaret på två
  grannar är inte medelvärdet av svaren på var och en (`katz-2011`,
  sammanfattningen) [läst i fulltext].
- Moskitfisk (*Gambusia holbrooki*): attraktionen håller ihop gruppen, bara
  svaga belägg för inriktning efter grannen; repulsionen sker främst genom
  fartändring; "individuals only respond to their single nearest neighbor"
  (`herbertread-2011`) [läst sammanfattningen].
- Svärtor ("surf scoters"), flockar om hundratals på vattenytan: bäst
  passar en zonmodell med stark repulsion på kort håll, inriktning på
  mellanavstånd och attraktion längre ut, plus en svag växelverkan med en
  granne rakt fram (Lukeman m.fl. 2010) [läst sammanfattningen, ingen post].

Det ger kapitlet två saker. Beslutet att boidskrafterna inte hör hemma i
modellen (r. 221–222) har stöd för *inriktningen* (två fiskarter), men inte
entydigt (svärtorna). Och att modellens djur "attends to a single
neighbour" (r. 222–223) har en motsvarighet hos moskitfisken; Ballerinis
sex–sju är starar i luften, inte den enda uppmätta regeln.

### 2.2 Fåren (r. 145–160)

Omläsning av `refs/inkommande/ginelli-2015.pdf`: Merinofår; långsam
utbredning under betet avbryts av snabba hoppackningar som "are typically
triggered when an individual located at the group periphery starts running
toward the center of the group, recruiting more and more sheep"; "No
discernible external stimulus"; de största händelserna kommer med omkring
15 min mellanrum; den största ytan var bara omkring 37 % av hägnets, så
packningen beror troligen inte på att betesytan tog slut (s. 12729–12730)
[läst i fulltext]. Kapitlets text stämmer.

Omläsning av `refs/pillot-2011.pdf`: Merinos d'Arles-tackor, tre år gamla;
en tränad individ och 1, 3, 5 eller 7 naiva (N = 2, 4, 6, 8); ekvation 1
och anpassningen a = 0,19, b = 1,16, c = 0,6 (r² = 0,94, figur 3G); "95%
followed in less than twelve seconds" [läst i fulltext]. Kapitlets text
stämmer. Sidoanmärkning om modellen (inte en källfråga): med takten i
storleksordningen 0,19 per sekund blir sannolikheten över en timme,
1 − exp(−μ · 3600), praktiskt taget 1 för varje affinitet över några
tusendelar [egen räkning]; "the probability that Pillot's rate gives over
an hour" (r. 204–205) är alltså i praktiken en regel om *vem som får*
följa, inte en sannolikhet.

Toulet m.fl. 2015 (`toulet-2015`), samma grupp och metod: grupper om 8, 16
och 32 får med en tränad tacka i hägn om 50 × 50 m; grupperna når "an
effective consensus: either all uninformed individuals follow the trained
one … or none does"; utfallet beror på härmningen tillsammans med hur länge
stimulus varar (tiden den tränade går), och på gruppens storlek;
övergångstakten faller med N vid givet antal som gått (sammanfattningen,
Methods, figur 2) [läst i fulltext; får].

Ginelli-gruppens senare arbete (Gómez-Nava m.fl. 2022, *Nature Physics*:
växlande ledare och följare hos får) är belagt men inte läst.

Dumont & Boissy 2000 (`dumont-2000`) rör kapitlets öppna punkt (r. 225–234)
direkt: tackor (INRA 401) fick välja mellan ett föredraget bete 15 eller
50 m från bekanta får, ensamma eller med en, tre eller sex följeslagare.
"A sheep will move whether alone or with a few peers to a preferred feeding
site located close to the core of its social group. … Conversely, a sheep
will not leave its group to reach a preferred feeding site located further
away unless it is followed by several other peers" [läst sammanfattningen].
Verkliga får betalar alltså också ett pris i bete för att stanna hos
flocken; skillnaden mot modellen är att de *ser* det bättre betet [egen
bedömning].

Arnold & Dudzinski 1978 (1,7–8,6 m) och Gautrais m.fl. 2007 är oförändrat
andrahand respektive sammanfattning; ingen av dem lämnas ut fritt.

### 2.3 Ledarskap och uppbrott (r. 160–164)

Omläsning av `refs/conradt-2003.pdf`: synkroniseringskostnaderna är under de
flesta förhållanden "considerably higher for despotic than for democratic
groups"; demokratiska beslut är fördelaktigare främst för att de "tend to
produce less extreme decisions" (s. 155) [läst i fulltext; modell]. Kapitlets
"usually cost a group less" stämmer.

`refs/rands-2008.txt` är BMC Evol. Biol. 8:51 (par med olika egenskaper);
resultatet att ledare uppstår i par *utan* skillnader står i Rands m.fl.
2003 och återges i 2008 års inledning ("stable differences can emerge
between the individuals in their energetic reserves and the rôles they
perform within the pair") [läst i fulltext; om 2003: andra hand]. Se
avvikelse 6.

Nya källor:

- Couzin m.fl. 2005 (`couzin-2005`): i modellen räcker en liten andel
  informerade individer, som de andra inte kan känna igen, för att leda
  gruppen, och "the larger the group, the smaller the proportion of informed
  individuals needed" (s. 513) [läst i fulltext; modell]. Hos bisvärmar
  leder omkring 5 % (s. 513) [andra hand].
- Strandburg-Peshkin m.fl. 2015 (`strandburgpeshkin-2015`): 25 vilda
  anubisbabianer med GPS varje sekund; "Rather than preferentially following
  dominant individuals, baboons are more likely to follow when multiple
  initiators agree"; den dominanta hanen följdes inte oftare, rang
  korrelerade inte med framgång, ingen könsskillnad; vid konflikt väljer de
  en riktning om vinkeln är stor och kompromissar annars [läst i fulltext].
- Conradt & Roper 2005 (`conradt-2005`): konsensusbeslut är vanliga hos djur,
  och samarbete i beslutet är troligen regeln även vid intressekonflikt
  [läst sammanfattningen].
- Petit & Bon 2010: kollektiva uppbrott kan nås genom en blandning av
  individualiserade regler (fysiologi, energitillstånd, rang) och
  självorganiserade [läst sammanfattningen, ingen post].

### 2.4 Klyvning, synkronisering och flockens pris

- Aureli m.fl. 2008 (`aureli-2008`) föreslår att "fission-fusion" inte ska
  vara en samhällstyp utan en grad, mätt i tre dimensioner: variationen över
  tid i rumslig sammanhållning, i gruppstorlek och i gruppens sammansättning
  (s. 627–628) [läst i fulltext].
- Conradt 1998 (`conradt-1998`): kronhjortar i blandade könsgrupper är
  signifikant mindre synkroniserade i aktivitet än i enkönade; låg synkroni
  gör att blandade grupper oftare bryts upp [läst sammanfattningen].
- Ruckstuhl 1999: tjockhornsfår måste synkronisera aktiviteten efter
  gruppen, vilket kan kosta den som har en annan kroppsstorlek [läst
  sammanfattningen, ingen post].
- Michelena m.fl. 2010 (får, djärva och skygga): trängsel och dragning till
  artfränder styr sannolikheten att gå in i och lämna en betesfläck [läst
  sammanfattningen, ingen post].
- Dumont & Boissy 2000 ovan.
- Sibly 1983, Giraldeau & Caraco 2000, Krause & Ruxton 2002, Foster &
  Treherne 1981 och Ramseyer m.fl. 2009 är belagda men inte lästa.

### 2.5 Den själviska flocken (r. 164–166, 224–225)

Hamilton 1971 är fortfarande oläst (stängd). Påståendet på r. 164–166 kan
i stället bäras av King m.fl. 2012 (`king-2012`): 46 får och en vallhund
(australisk kelpie) med GPS varje sekund; flocken började röra sig när
hunden var omkring 70 m bort, och fåren visade "a strong attraction towards
the centre of the flock under threat"; resultatet "support the long-standing
assertion that individuals can respond to potential danger by moving towards
the centre of a fleeing group" (s. R561) [läst i fulltext; tamfår, en flock,
hunden är ett ställföreträdande rovdjur].

---

## 3. Sällskap som behov

### 3.1 Social homeostas (r. 238–246, 267–269)

Omläsning av `refs/matthews-2019.pdf`: detektor, kontrollcentrum med
börvärde och effektorer (figur 1) [läst i fulltext]. "Previously isolated
(2- to 48-h duration) juvenile and adult rodents spend more time engaged in
social behaviors. It is suggested that up to 7 days of isolation promotes
affiliative social behavior and social interest in rats, whereas in adult
mice, a significant increase in aggressive behavior was observed after 48 h,
but not 24 h of social isolation" (s. 6 i förhandsutgåvans paginering) [läst
i fulltext]. Aggressionen hos möss ligger alltså *inom* spannet 2–48 h;
översikten säger inte med egna ord att lång isolering ger undvikande. Se
avvikelse 8.

Det påståendet står i stället i Lee, Chen & Tye 2021 (`lee-2021`): "With
acute social isolation, animals from rodents to humans perform prosocial
behaviors (a rebound of social interaction, increased affiliative
behaviors) following social isolation for 24 h … However, with chronic
social isolation, flies, rodents, and humans display antisocial behaviors
(aggression, avoidance, social anxiety)" [läst i fulltext]. Förklaringen de
föreslår: ett kroniskt underskott flyttar börvärdet, så att återgången till
det tidigare optimala upplevs som ett överskott (sammanfattningen) [läst i
fulltext]. Efter tre dygns isolering leker och umgås råttor mer (Panksepp &
Beatty 1980) [andra hand]. Modellen har också en övre sida: trängsel är ett
överskott och höjer stresshormoner hos mus och babian [läst i fulltext;
arbetena bakom: andra hand].

Omläsning av `refs/matthews-2016.pdf`: 24 h isolering förstärker synapserna
på dopaminneuronerna i dorsala raphe (figur 1C), inte i VTA (figur 1A);
aktiviteten vid *första* kontakten med en ungmus är större hos isolerade
än hos grupphållna (figur 2) [läst i fulltext; mus]. Rangen: "Social rank
predicts the behavioral effect induced by optical manipulation"
(Highlights; figur 7), alltså hur mycket ljusstyrd aktivering eller hämning
av neuronerna ändrar beteendet [läst i fulltext]. Se avvikelse 9.

Hos människa: 40 vuxna, tio timmars påtvingad isolering respektive fasta;
efter isoleringen kände de sig ensamma och längtade efter umgänge, och
mitthjärnan (substantia nigra/VTA) svarade selektivt på sociala bilder
efter isolering och på matbilder efter fasta; svaren korrelerade med
självskattat begär (`tomova-2020`, sammanfattningen och Results) [läst i
fulltext]. Förbehåll i källan: jämfört med baslinjedagen var det snarare
svaret på den *icke* berövade signalen som sjönk än svaret på den berövade
som steg (Results) [läst i fulltext].

Cacioppo & Hawkley 2009 (`cacioppo-2009`): ensamheten som "an aversive
signal that evolved to motivate one to take action that minimizes threats
or damage to one's social body", jämförd med fysisk smärta; upplevd
isolering ger skärpt vaksamhet mot sociala hot [läst i fulltext; människa].

### 3.2 Isolering som stress hos flockdjur (underlagets "källa behövs")

- Får, lamm sju månader gamla, isolerade 24 h utan syn- eller
  känselkontakt: mer stående i vaksam hållning, mindre ätande och vila, mer
  läten; hjärtfrekvensen steg vid flytt och under isoleringen; kortisolet
  var signifikant förhöjt efter 1,5 och 3 h; vid den sjunde upprepningen
  fanns beteendeändringarna kvar men inte hormonsvaret (`cockram-1994`)
  [läst sammanfattningen].
- Får i social isolering: åsynen av bilder på bekanta fåransikten, jämfört
  med getansikten eller trianglar, sänker aktivitet och protestläten,
  hjärtfrekvens, kortisol och adrenalin (`dacosta-2004`) [läst
  sammanfattningen]. Det är ett stöd för att kontakten i modellen räknas
  genom *synen* [egen bedömning].
- Social buffring: hos starkt sociala däggdjur återhämtar sig individer
  bättre från påfrestningar när artfränder är närvarande; belagt hos
  gnagare, fåglar, primater och människa (`kikusui-2006`) [läst
  sammanfattningen]. Om buffringen uppstår beror på relationen mellan
  individerna (Hennessy m.fl. 2009) [läst sammanfattningen, ingen post].
  Det senare motsvarar modellens vägning med affinitet (r. 259–261) [egen
  bedömning].

Påståendet i `docs/synens-axlar.md` 11, att isolering hos får är en
*starkare* stressor än hantering, har jag inte belagt. Kandidaten Parrott
m.fl. 1994 (Res. Vet. Sci. 56: 234–239) är belagd men stängd, utan
sammanfattning hos Crossref.

### 3.3 Bandens värde

- Vilda babianer (chacma), honor: de som har starkare och stabilare band
  till andra honor lever signifikant längre; rang och bandens kvalitet
  verkar oberoende av varandra (`silk-2010`) [läst sammanfattningen]. Silk
  m.fl. 2003: honors socialitet är positivt kopplad till ungarnas
  överlevnad, 16 års data [läst sammanfattningen, ingen post].
- Förvildade hästar, fyra års data: social integration mellan *obesläktade*
  ston höjer både fölningstakt och fölens överlevnad, oberoende av
  habitat, grupptyp, rang och ålder, och minskar hingstarnas trakasserier
  (`cameron-2009`) [läst sammanfattningen].
- Översikten Snyder-Mackler m.fl. 2020 (`snydermackler-2020`): mått på
  social integration förutsäger livslängd i minst fyra däggdjursordningar;
  hos människa höjer social integration oddsen för överlevnad med 30–80 %
  i de tidigaste befolkningsstudierna (oddskvot 1,3–1,8) och 1,19–1,91 i
  senare metaanalyser; förbehållen är små stickprov, okontrollerad
  gruppstorlek och oklar orsaksriktning (avsnittet om social integration)
  [läst i fulltext].

### 3.4 Kontakten hos kor (r. 246–250)

Omläsning av `refs/hansson-2023.pdf`: kontakt = inom 2,5 m minst 10 minuter
per dygn (sammanfattningen, s. 2685) [läst i fulltext]. Omläsning av
`refs/marina-2024b.pdf`, tabell 2 (roterad i pdf:en, läst ur textlagret):
graden (antal kontakter) 23,29 och 22,10 i foderområdet och 29,43 och 24,47
i viloområdet för de två laktationsgrupperna; 73 respektive 76 kor [läst i
fulltext; vilken grupp som har vilket tal är inte säkert utläst ur det
roterade textlagret]. Kapitlets "22–29 … in groups of about 75" stämmer;
talen är per funktionsområde.

---

## Nyckel, läsnivå, sparad pdf

| nyckel | läsnivå | sparad pdf (`refs/inkommande/`) |
|---|---|---|
| borbely-2016 | fulltext (accepterat manus, ZORA) | borbely-2016.pdf |
| capellini-2008 | fulltext (författarmanus, PMC-XML) | – |
| rattenborg-2008 | fulltext (ZORA) | rattenborg-2008.pdf |
| gravett-2017 | fulltext | gravett-2017.pdf |
| phillips-2010 | fulltext | phillips-2010.pdf |
| helm-2010 | fulltext (KOPS, skanning) | helm-2010.pdf |
| jones-2019 | fulltext | jones-2019.pdf |
| voirin-2014 | fulltext (KOPS) | voirin-2014.pdf |
| malungo-2021 | fulltext (PMC-XML) | – |
| wright-2013 | fulltext (författarmanus, PMC-XML) | – |
| yetish-2015 | fulltext (författarmanus, PMC-XML) | – |
| couzin-2005 | fulltext (KOPS) | couzin-2005.pdf |
| katz-2011 | fulltext (KOPS) | katz-2011.pdf |
| aureli-2008 | fulltext (Oxfords arkiv) | aureli-2008.pdf |
| king-2012 | fulltext (UCL Discovery) | king-2012.pdf |
| toulet-2015 | fulltext | toulet-2015.pdf |
| strandburgpeshkin-2015 | fulltext (författarmanus, PMC-XML; utan supplementet) | – |
| tomova-2020 | fulltext (författarmanus, PMC-XML) | – |
| lee-2021 | fulltext (författarmanus, PMC-XML) | – |
| cacioppo-2009 | fulltext (författarmanus, PMC-XML) | – |
| snydermackler-2020 | fulltext (författarmanus, PMC-XML) | – |
| zepelin-1974 | sammanfattning | – |
| lesku-2006 | sammanfattning | – |
| rattenborg-2017 | sammanfattning | – |
| bennie-2014 | sammanfattning | – |
| conradt-1998 | sammanfattning | – |
| herbertread-2011 | sammanfattning | – |
| dumont-2000 | sammanfattning | – |
| conradt-2005 | sammanfattning | – |
| kikusui-2006 | sammanfattning | – |
| silk-2010 | sammanfattning | – |
| cameron-2009 | sammanfattning | – |
| dacosta-2004 | sammanfattning | – |
| cockram-1994 | sammanfattning | – |
| lima-2005 | post | – |

35 poster: 21 fulltext, 13 sammanfattning, 1 post. Tolv pdf:er sparade.

Om posterna: `zepelin-1974` finns hos Crossref som två delposter (s. 425–446
och 447–470) med nätdatum 2008 och utan volym; år 1974, volym 10 och
sidspannet 425–470 är tagna ur referenslistan i Savage & West 2007.
`conradt-1998`: Crossref anger s. 1359–1368, PubMed 1359–63; posten följer
PubMed. `jones-2019`: Crossrefs författarlista saknar "23andMe Research
Team", som står i artikelns författarrad och är inlagt. `wright-2013`:
"Jr." efter PubMed. `aureli-2008`: Crossref har vänt på "Di Fiore" och "van
Schaik"; rättat efter artikelns författarrad. `capellini-2008`: titeln står
i versaler hos Crossref och är satt i gemener. För `zepelin-1974` och
`conradt-1998` står avvikelsen från Crossref i postens verifiedat-fält.

Återanvända nycklar omlästa i detta pass (alla ur `refs/` eller
`refs/inkommande/`): borbely-1982, daan-1984, franken-2001, siegel-2005,
savage-2007, allison-1976 (OCR), allen-1998 (ekv. 34: N = 24/π · ωs,
stämmer), ballerini-2008, ginelli-2015, pillot-2011, conradt-2003,
rands-2008, matthews-2019, matthews-2016, hansson-2023, marina-2024b.

---

## Kapitlets \note{...}

| rad | noten | läge efter passet |
|---|---|---|
| 137 | Couzin et al. 2002 verified as a record, not read | Oförändrat: stängd hos förlaget, ingen fri kopia funnen. Meningen "Later models put the rules in zones of distance" kan bäras av `couzin-2005` (s. 513) och `katz-2011` (inledningen), båda lästa i fulltext; då kan noten strykas om hänvisningen byts eller kompletteras. |
| 151–152 | Arnold and Dudzinski: secondary source only | Oförändrat. Boken (Elsevier 1978) finns inte fritt; talet 1,7–8,6 m är inte kontrollerat. `arnold-1978` i `references.bib` har förlaget i ett note-fält. |
| 154–155 | Gautrais 2007 read only in abstract | Oförändrat: stängd (Anim. Behav.), HAL har posten utan fil. Crossref bekräftar posten (74(5): 1443–1454, doi 10.1016/j.anbehav.2007.02.020; doi saknas i `references.bib`). |
| 166 | Hamilton 1971 not read | Oförändrat för Hamilton (stängd, doi 10.1016/0022-5193(71)90189-5). Meningen kan i stället, eller också, bäras av `king-2012`, läst i fulltext: får rör sig mot flockens mitt när en hund närmar sig. |
| 229 | one run, one quarter; measured at 0425 | Projektets egen mätning; ingen källfråga. |

---

## Ställen där kapitlets text säger något källorna inte stöder

1. **r. 25, "the Swiss pharmacologist Alexander Borbély".** Källan ger
   adressen "Institute of Pharmacology, University of Zürich, Zürich,
   Switzerland" (s. 195). Nationalitet och yrke står inte i artikeln (och
   inte i 2016 års omvärdering). Antingen stryks "Swiss pharmacologist"
   eller skrivs "at the Institute of Pharmacology in Zürich".

2. **r. 41–43, "because the falling pressure meets its threshold at a
   steeper angle".** Daan m.fl. skriver bara att skillnaden i spridning är
   en följd "of the angles at which S intersects with the threshold curves".
   Att vinkeln är *brantare* vid uppvaknandet är en rimlig utläsning av
   geometrin men står inte så. Dessutom gäller iakttagelsen människor i
   tidsisolering (intern synkronisering), och Daan tillägger att data visade
   en större kvot än modellen, vilket de förklarar med mer variation i den
   övre tröskeln. "A striking prediction" bör vara "a consequence that was
   not built in".

3. **r. 56–61, "using data going back to the survey of Truett Allison and
   Domenic Cicchetti".** Savage & West skriver: "All of the sleep data are
   from Zepelin (33)" (handbokskapitel 1989), med kroppsmassor ur Meddis
   (1983) och andra. Allison & Cicchetti står i referenslistan men är inte
   datakällan. Samma sak gäller r. 88–89 ("Allison and Cicchetti's and
   Savage and West's data") och `docs/synens-axlar.md` r. 1271–1272:
   beskrivningen är msleep-datasetets egen, och den har jag inte kunnat
   kontrollera mot en primärkälla. Säkrast: "the 32 herbivores in the
   msleep compilation, whose sleep times Savage and West took from
   Zepelin's tables".

4. **r. 52–54, "among herbivores---but not among carnivores---sleep falls
   with body size".** Det står hos Siegel (R = −0,77 mot −0,28), men två
   lästa källor försvagar det: Capellini m.fl. 2008 finner med fylogenetisk
   kontroll ingen korrelation mellan sömn och kroppsmassa över 61 arter
   (R² = 0,04, P = 0,149), och Gravett m.fl. 2017 får på Siegels växtätare
   (utan elefanten) r² = 0,67 men P = 0,061, "only approaches significance".
   Kapitlet bör säga att sambandet är Siegels och omstritt. Siegels två
   förklaringar (r. 54–56) är hos honom hypoteser ("may have", "a second
   hypothesis"), och den första är Limas m.fl.

5. **r. 51–52, "elephants and giraffes three or four" hours.** Siegels tal.
   Två vilda afrikanska elefanter sov i medel 2 h per dygn (Gravett m.fl.
   2017); giraffens 4,6 h är en beteendemätning i djurpark (Tobler &
   Schwierin 1996, genom Malungo 2021). Sengångaren sov 9,6 h i det vilda
   mot 15,85 h i fångenskap (Rattenborg m.fl. 2008). Friheten på r. 125–126
   ("data, which come mostly from captive animals") kan alltså få ett tal
   och en källa.

6. **r. 162–164, hänvisningen `rands-2008` för att ledare uppstår "without
   special qualities".** Det resultatet är Rands m.fl. 2003 (*Nature* 423:
   432–434, `rands-2003` finns i `references.bib`); 2008 års artikel
   handlar om par där individerna *skiljer* sig. Antingen citeras
   `rands-2003` (oläst, "as reported by" 2008) eller båda.

7. **r. 164–166, "Under threat, each animal seeks the middle and puts
   others between itself and the predator" med Hamilton 1971, oläst.**
   Det uppmätta belägget hos får är King m.fl. 2012 (läst), som bör stå
   bredvid.

8. **r. 241–243, "short isolation increases the search for company, while
   long isolation brings avoidance and aggression instead" med
   `matthews-2019`.** Översikten säger att gnagare efter 2–48 h umgås mer,
   att upp till 7 dygn främjar tillgivet beteende hos råttor, och att
   vuxna möss blev aggressivare efter 48 h men inte efter 24 h (s. 6).
   Motsatsen akut/kroniskt med "aggression, avoidance, social anxiety" står
   uttryckligen i Lee, Chen & Tye 2021 (`lee-2021`), som bör vara
   hänvisningen. Märk också att aggressionen hos möss faller *inom* "two to
   48 hours".

9. **r. 243–246, "the response is strongest at the first contact afterwards
   and in dominant animals".** Matthews m.fl. 2016 visar (a) större
   neuronaktivitet vid första kontakten hos isolerade än hos grupphållna
   möss, och (b) att rangen förutsäger *beteendeeffekten av optisk
   aktivering eller hämning* av neuronerna (Highlights, figur 7). Att själva
   svaret (synapsförstärkningen eller aktiviteten) är starkast hos dominanta
   står inte. Förslag: "…and switching the neurons on or off changed the
   behaviour of dominant mice the most".

10. **r. 70–73 och 82–84 mot naturen (inte en felcitering, men en frihet som
    saknas i listan på r. 123–130).** Modellens djur vilar från
    solnedgången. De uppmätta dagaktiva däggdjuren somnar långt efter den:
    människor utan elektriskt ljus i medel 3,3 h efter solnedgången (Yetish
    m.fl. 2015), elefanter 7,5 h efter (Gravett m.fl. 2017). Däremot stöder
    samma källor modellens utfall att uppvaknandet är bundet till gryningen
    och insomningen spridd: uppvaknandet låg "much closer to sunrise than
    sleep onset was to sunset", och sömnens längd följde insomningens tid,
    inte uppvaknandets (Yetish). De vaknade dock oftast *före* soluppgången,
    nära temperaturens minimum, vilket rör friheten "the night is as warm as
    the day" (r. 123–124).

11. **r. 126–127, "Sleep is a single night's bout".** Friheten ställs mot
    mössen; den gäller lika mycket mot de stora växtätarna. Gnun sov i 34
    NREM-episoder per dygn och elefanterna polyfasiskt (Malungo m.fl. 2021;
    Gravett m.fl. 2017).

12. **r. 128–129, "many small rodents are nocturnal".** Stämmer med Bennie
    m.fl. 2014 ("the majority of mammals are nocturnal", sammanfattningen),
    men Borbély m.fl. 2016 (3.5–3.6) påpekar att gnagare som är nattaktiva i
    laboratoriet kan vara dagaktiva i fält, och att möss som måste arbeta
    för födan blir dagaktiva. Modellens val är alltså mindre onaturligt än
    texten antyder; det kan sägas med den källan.

13. **r. 150–151, "depending on breed" med `arnold-1978`.** Fortfarande
    andrahand; inte kontrollerat (se nottabellen).

Inga avvikelser funna på: r. 31–35 (264 h, 14,4 h, s. 195 och 199–200),
r. 40 (18 och 4 h), r. 45–49 (Franken, tabell 1), r. 56–59 (96 arter, 14 h,
3,5 h), r. 68–69 (FAO-56 ekv. 34), r. 138–143 (Ballerini), r. 145–150
(Ginelli, s. 12729–12730), r. 155–160 (Pillot, ekv. 1, figur 3G),
r. 160–162 (Conradt & Roper), r. 238–240 (Matthews & Tye, figur 1),
r. 246–250 (Hansson; Marina, tabell 2).

---

## Påståenden jag inte lyckades belägga

- Att isolering hos får är en starkare stressor än hantering
  (`docs/synens-axlar.md` r. 1623; underlagets "källa behövs"). Belagt är
  bara att isolering är en stressor (Cockram 1994, da Costa 2004, båda i
  sammanfattning).
- Avståndet 1,7–8,6 m mellan närmaste grannar hos betande får, efter ras
  (Arnold & Dudzinski 1978).
- Att msleep-datasetet är "sammanställt ur Allison & Cicchetti 1976 och
  Savage & West 2007" och har 83 arter varav 32 växtätare: datasetets egen
  dokumentation är inte hämtad, och Savage & West anger Zepelin 1989 som
  sömnkälla.
- Kapitlets egna mättal (r. 96–104, 183–194, 210–215, 269–274) är
  projektets och ligger utanför källpasset.
- Borbélys nationalitet och yrke (r. 25).
- Andelen nattaktiva däggdjursarter som tal (Bennie m.fl. 2014 är bara läst
  i sammanfattning, som säger "the majority").
- Sömnens mängd hos idisslare i primärkälla: Ruckebusch 1972 är stängd, och
  talen ovan är andrahand genom Malungo m.fl. 2021.
- Förnamnen i kapitlets löptext ("Serge Daan, Domien Beersma", "Paul
  Franken", "Jerome Siegel", "Van Savage and Geoffrey West", "Truett Allison
  and Domenic Cicchetti", "Craig Reynolds", "Michele Ballerini",
  "Marie-Hélène Pillot", "Gillian Matthews and Kay Tye"): Crossref bekräftar
  Serge Daan, Jerome M. Siegel, Van M. Savage, Geoffrey B. West, Truett
  Allison, Domenic V. Cicchetti, Paul Franken, Craig W. Reynolds,
  Marie-Hélène Pillot, Gillian A. Matthews och Kay M. Tye. Crossref har bara
  initialer för Beersma ("D. G.") och Ballerini ("M."); "Domien" och
  "Michele" är inte kontrollerade i detta pass.

---

## Arbeten belagda mot Crossref utan post

Alla kontrollerade mot Crossref 6 december 2026; inga är lästa i fulltext.

- Lukeman, R., Li, Y.-X. & Edelstein-Keshet, L. 2010. Inferring individual
  rules from collective behavior. *PNAS* 107(28): 12576–12580.
  doi 10.1073/pnas.1001763107. [läst sammanfattningen]
- Michelena, P., Jeanson, R., Deneubourg, J.-L. & Sibbald, A. M. 2010.
  Personality and collective decision-making in foraging herbivores. *Proc.
  R. Soc. B* 277(1684): 1093–1099. doi 10.1098/rspb.2009.1926. [läst
  sammanfattningen]
- Petit, O. & Bon, R. 2010. Decision-making processes: the case of
  collective movements. *Behavioural Processes* 84(3): 635–647.
  doi 10.1016/j.beproc.2010.04.009. [läst sammanfattningen]
- Ruckstuhl, K. E. 1999. To synchronise or not to synchronise: a dilemma for
  young bighorn males? *Behaviour* 136(6): 805–818.
  doi 10.1163/156853999501577. [läst sammanfattningen]
- Ruckstuhl, K. E. 1998. Foraging behaviour and sexual segregation in
  bighorn sheep. *Animal Behaviour* 56(1): 99–106.
  doi 10.1006/anbe.1998.0745.
- Hennessy, M. B., Kaiser, S. & Sachser, N. 2009. Social buffering of the
  stress response: diversity, mechanisms, and functions. *Frontiers in
  Neuroendocrinology* 30(4): 470–482. doi 10.1016/j.yfrne.2009.06.001.
  [läst sammanfattningen]
- Silk, J. B., Alberts, S. C. & Altmann, J. 2003. Social bonds of female
  baboons enhance infant survival. *Science* 302(5648): 1231–1234.
  doi 10.1126/science.1088580. [läst sammanfattningen]
- Hut, R. A., Kronfeld-Schor, N., van der Vinne, V. & De la Iglesia, H.
  2012. In search of a temporal niche: environmental factors. *Progress in
  Brain Research* 199: 281–304. doi 10.1016/B978-0-444-59427-3.00017-4.
  [läst sammanfattningen; volymen och undertiteln enligt PubMed 22877672]
- Roenneberg, T., Wirz-Justice, A. & Merrow, M. 2003. Life between clocks:
  daily temporal patterns of human chronotypes. *Journal of Biological
  Rhythms* 18(1): 80–90. doi 10.1177/0748730402239679.
- Davimes, J. G. m.fl. 2018. Seasonal variations in sleep of free-ranging
  Arabian oryx (*Oryx leucoryx*) under natural hyperarid conditions. *Sleep*
  41(5). doi 10.1093/sleep/zsy038. [läst sammanfattningen]
- Sueur, C. m.fl. 2011. Collective decision-making and fission–fusion
  dynamics: a conceptual framework. *Oikos* 120(11): 1608–1617.
  doi 10.1111/j.1600-0706.2011.19685.x.
- Gómez-Nava, L., Bon, R. & Peruani, F. 2022. Intermittent collective motion
  in sheep results from alternating the role of leader and follower. *Nature
  Physics* 18(12): 1494–1501. doi 10.1038/s41567-022-01769-8.
- Ramseyer, A., Boissy, A., Dumont, B. & Thierry, B. 2009. Decision making
  in group departures of sheep is a continuous process. *Animal Behaviour*
  78(1): 71–78. doi 10.1016/j.anbehav.2009.03.017.
- Foster, W. A. & Treherne, J. E. 1981. Evidence for the dilution effect in
  the selfish herd from fish predation on a marine insect. *Nature*
  293(5832): 466–467. doi 10.1038/293466a0.
- Sibly, R. M. 1983. Optimal group size is unstable. *Animal Behaviour*
  31(3): 947–948. doi 10.1016/S0003-3472(83)80250-4.
- Krause, J. & Ruxton, G. D. 2002. *Living in Groups*. Oxford University
  Press. doi 10.1093/oso/9780198508175.001.0001.
- Giraldeau, L.-A. & Caraco, T. 2000. *Social Foraging Theory*. Princeton
  University Press. doi 10.1515/9780691188348.
- Pittendrigh, C. S. & Daan, S. 1976. A functional analysis of circadian
  pacemakers in nocturnal rodents. *Journal of Comparative Physiology A*
  106(3): 291–331. doi 10.1007/BF01417859. (Crossref ger bara huvudtiteln
  för seriens delar; vilken del detta sidspann är, och dess undertitel, är
  inte kontrollerat.)
- Aschoff, J. 1960. Exogenous and endogenous components in circadian
  rhythms. *Cold Spring Harbor Symposia on Quantitative Biology* 25: 11–28.
  doi 10.1101/SQB.1960.025.01.004.
- Daan, S. & Aschoff, J. 1975. Circadian rhythms of locomotor activity in
  captive birds and mammals: their variations with season and latitude.
  *Oecologia* 18(4): 269–316. doi 10.1007/BF00345851.
- Campbell, S. S. & Tobler, I. 1984. Animal sleep: a review of sleep
  duration across phylogeny. *Neuroscience & Biobehavioral Reviews* 8(3):
  269–300. doi 10.1016/0149-7634(84)90054-X.
- Ruckebusch, Y. 1972. The relevance of drowsiness in the circadian cycle of
  farm animals. *Animal Behaviour* 20(4): 637–643.
  doi 10.1016/S0003-3472(72)80136-2.
- Parrott, R. F., Misson, B. H. & De La Riva, C. F. 1994. Differential
  stressor effects on the concentrations of cortisol, prolactin and
  catecholamines in the blood of sheep. *Research in Veterinary Science*
  56(2): 234–239. doi 10.1016/0034-5288(94)90109-0.
- Maor, R., Dayan, T., Ferguson-Gow, H. & Jones, K. E. 2017. Temporal niche
  expansion in mammals from a nocturnal ancestor after dinosaur extinction.
  *Nature Ecology & Evolution* 1(12): 1889–1895.
  doi 10.1038/s41559-017-0366-5.

Bara som sökträff hos Crossref (posten inte hämtad i sin helhet, uppgifterna
ur träfflistan): Tobler & Schwierin 1996, Behavioural sleep in the giraffe
(*Giraffa camelopardalis*) in a zoological garden, *Journal of Sleep
Research* 5: 21–32, doi 10.1046/j.1365-2869.1996.00010.x; Lesku m.fl. 2012,
Adaptive sleep loss in polygynous pectoral sandpipers, *Science* 337:
1654–1658, doi 10.1126/science.1220939; Boissy & Le Neindre 1997,
Behavioral, cardiac and cortisol responses to brief peer separation and
reunion in cattle, *Physiology & Behavior* 61: 693–699,
doi 10.1016/S0031-9384(96)00521-5; Sibbald, Shellard & Smart 2000, Effects
of space allowance on the grazing behaviour and spacing of sheep, *Applied
Animal Behaviour Science* 70: 49–62, doi 10.1016/S0168-1591(00)00145-3;
Boissy & Dumont 2002, Interactions between social and feeding motivations on
the grazing behaviour of herbivores, *Applied Animal Behaviour Science* 79:
233–245, doi 10.1016/S0168-1591(02)00152-1.

Rättelser till befintliga poster som passet stötte på (alla enligt Crossref
6 december 2026): `daan-1984` bör ha sidorna R161–R183 och doi
10.1152/ajpregu.1984.246.2.R161; `gautrais-2007` nummer 5 och doi
10.1016/j.anbehav.2007.02.020; `hamilton-1971` nummer 2 och doi
10.1016/0022-5193(71)90189-5; `savage-2007` nummer 3 och doi
10.1073/pnas.0610080104; `siegel-2005` nummer 7063 och doi
10.1038/nature04285; `allison-1976` nummer 4266 och doi
10.1126/science.982039; `franken-2001` nummer 8 och doi
10.1523/JNEUROSCI.21-08-02610.2001.

---

## Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten (403, botkontroll) eller tjänsten
svarade inte; filerna är öppna i en webbläsare.

| arbete | länk | vad som hände |
|---|---|---|
| rattenborg-2017 | https://royalsocietypublishing.org/doi/pdf/10.1098/rstb.2016.0251 (också PMC5647278) | 403 hos förlaget; Europe PMC 500 |
| bennie-2014 | https://pmc.ncbi.nlm.nih.gov/articles/PMC4183310/ | Europe PMC svarade inte; PMC-XML utan brödtext |
| conradt-1998 | https://pmc.ncbi.nlm.nih.gov/articles/PMC1689206/ | Europe PMC 500 (skannad pdf) |
| kikusui-2006 | https://pmc.ncbi.nlm.nih.gov/articles/PMC1764848/ | Europe PMC svarade inte |
| dacosta-2004 | https://pmc.ncbi.nlm.nih.gov/articles/PMC1691828/ | PMC-XML utan brödtext; Europe PMC nere |
| cameron-2009 | https://pmc.ncbi.nlm.nih.gov/articles/PMC2728983/ | som ovan |
| herbertread-2011 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3219133/ | som ovan |
| Lukeman 2010 | https://pmc.ncbi.nlm.nih.gov/articles/PMC2906562/ | som ovan |
| Michelena 2010 | https://pmc.ncbi.nlm.nih.gov/articles/PMC2842771/ | som ovan |
| silk-2010 | https://www.cell.com/article/S0960982210007219/pdf | inte försökt: samma värd gav 403 på king-2012 |
| Hut 2012 | https://research.rug.nl/files/224312722/In_search_of_a_temporal_niche_Environmental_factors.pdf | 403 (botkontroll) |
| Daan & Aschoff 1975 | https://research.rug.nl/files/14698765/1975OecologiaDaan.pdf | 403 (botkontroll) |
| Roenneberg 2003 | https://research.rug.nl/files/14504057/2003JBiolRhythmsRoenneberg1.pdf | 403 (botkontroll) |
| Aschoff 1960 | http://symposium.cshlp.org/content/25/11.full.pdf | 403 (botkontroll) |
| malungo-2021 (pdf) | https://www.sciencedirect.com/science/article/pii/S2667242121000130/pdf | 403; läst som PMC-XML i stället |
| tomova-2020 (preprint-pdf) | https://www.biorxiv.org/content/biorxiv/early/2020/11/17/2020.03.25.006643.full.pdf | 403; läst som PMC-XML i stället |
| borbely-2016 (förlagets sättning) | https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/jsr.12371 | inte försökt hos Wiley; ZORA:s förlags-pdf gav 401; manuset läst |
| Sueur 2011 (RVC:s arkiv) | http://researchonline.rvc.ac.uk/id/eprint/5659/ | 403 |
| Maor 2017 (preprint) | https://www.biorxiv.org/content/biorxiv/early/2017/04/02/123273.full.pdf | inte försökt: bioRxiv spärrade |
| de PMC-lästa utan pdf (capellini-2008, strandburgpeshkin-2015, lee-2021, snydermackler-2020, cacioppo-2009, wright-2013, yetish-2015) | https://pmc.ncbi.nlm.nih.gov/articles/PMC2674385/, …/PMC4801504/, …/PMC8580010/, …/PMC7398600/, …/PMC2752489/, …/PMC4020279/, …/PMC4720388/ | lästa som XML; pdf:en kan sparas för hand om den ska in i `refs/` |

Stängda, utan fri kopia funnen: couzin-2002, hamilton-1971, gautrais-2007
(HAL har bara posten), arnold-1978, lima-2005, lesku-2006, zepelin-1974,
dumont-2000, cockram-1994, conradt-2005, Petit & Bon 2010, Ramseyer 2009,
Pittendrigh & Daan 1976, Ruckebusch 1972, Parrott 1994, Sibly 1983, Foster
& Treherne 1981, Silk 2003.
