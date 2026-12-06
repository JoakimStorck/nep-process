# 20 Djurets kropp — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller (främst `docs/metabolismen.md`, för sömnen och
tarmen över dygnet `docs/varldens-skala.md` 2.3).*

## Kapitlets bärande fråga

Ett djur är en bokföring i två valutor, energi och kväve, som går genom en
tarm med begränsad volym och betalar för att hålla en kropp vid liv. Läsaren
ska förstå att allt kroppen gör (äter, växer, föder, svälter, åldras) i
modellen är poster i samma bok, och att former som aptitens tak, livslängdens
skalning och Gompertz-kurvan inte är inskrivna utan faller ut ur bokföringen
och Kleibers lag.

**Genomgående förbehåll för författaren.** Många av de mätta talen i
grunddokumentet kommer från körningar i augusti–september (patch 0212–0232) i
de gamla torusvärldarna (`f6-256`, `liten6`), med tick på 0,02 månad. Ticken
blev ett dygn i 0250 och en timme i 0398, och rökprovet är numera `oppen6`.
Mekanismerna är desamma, men talen är inte omätta i dagens värld. Varje tal
nedan bär därför sin patch.

---

## 20.1 Energi och kväve

**I naturen.**
- Ett djur har två oberoende behov. **Energin** kommer ur oxidation av kol:
  socker, fett och protein förbränns till koldioxid och vatten. **Kvävet** är
  byggmaterial. Det finns i proteinet och kan inte ersättas av energi
  [allmän kunskap — källa behövs]. Kvävehalten i protein är omkring 16 %,
  därav omräkningsfaktorn 6,25 (Jones faktor) [allmän kunskap — källa
  behövs].
- **Växter och djur har olika stökiometri.** Landväxternas blad har i medel
  C:N omkring 36. Växtätande insekter ligger omkring 6, med 46–48 % kol i
  båda (`elser-2000`, fig. 1, s. 578). Gröna blad håller omkring 2 % kväve av
  torrsubstansen: örter 2,12 %, gräs 1,94 % (`vergutz-2012`, tabell 2,
  s. 210). En växtätare måste alltså äta mycket kol för att få sitt kväve,
  och kvävet kan begränsa den även när energin räcker [allmän kunskap —
  källa behövs; den klassiska formuleringen är White 1993, *The Inadequate
  Environment*, som inte finns i refs/].
- **Kroppen förlorar kväve även i vila.** Proteinet omsätts och en del går
  förlorad som urea. Brodys tumregel är omkring 2 mg kväve per kcal
  basalmetabolism [allmän kunskap — källa behövs].
- **Massan är inte bevarad, men energin och grundämnena är det.** Kolet
  lämnar kroppen som koldioxid, så kroppens vikt är ingen bokföringsenhet.

**I modellen.** *Byggt* (`docs/metabolismen.md` 1).
- **Energin** är sluten per individ och tick. En huvudbok i `Body.step`
  (sektion 0B och 8) jämför in, ut och förrådets ändring. Energin är också
  sluten per population över loggintervallet (0210).
- **Näringen är kväve** (beslut 19 september). Den är en global hård
  invariant (`invariants.check_nutrient_balance`, 1e-6 relativt). Kvävet
  följer materialet från markens fria näring genom plantan och djuret till
  kadavret, spillningen och urean och tillbaka till marken. Fosfor delas
  inte ut (beslut 16.2).
- **Massan** är bara diagnostik.
- **Vatten** är ingen valuta för djuren. Vattenhalterna är fasta (20.2).
- **Liebigs lag för djuren.** Tillväxt, foster och mjölk byggs av protein ur
  en kvävepool. Reserven (fett och glykogen) är kvävefri. Kväve som djuret
  får i överskott deamineras: kolskelettets energi går till reserven och
  kvävet ut som urea till cellen (`Body.step` sektion 1).
- **Den endogena förlusten** är `ENDOGENOUS_N_PER_J = 4,8e-10` kg N per
  joule basal, alltså Brodys tal. Den tas ur poolen, och annars ur den magra
  vävnaden.

*Mätt:* populationens energirest 6e-15–9e-15 relativt (0210) och högst 2e-12
efter 0216–0217. Näringsinvarianten driver 5e-9–8e-9 över rökprovet (0216,
0217).

**Förankring.**
- 16 % kväve i protein (`phenotype.N_PER_KG_PROTEIN`).
- Plantans labila vävnad har 2,0 % kväve sedan 0290, ur Vergutz m.fl.
  (`phenotype.NUTRIENT_PER_KG_LABILE`; före 0290 3,3 %, som var C:N 30 felaktigt
  tillämpat på torrsubstansen).
- Strukturvävnaden har 0,2 % ("ved kring 500:1"). Den källan saknas.
- Brodys 2 mg N/kcal [källa behövs].

**Friheter.**
- Kväve och fosfor är samma "näring".
- Mineralerna (askan) har ingen källa. Askan byggs utan material och lämnar
  modellen vid katabolism.
- Vätskebalansen är inte byggd (*Förslag* 15.4–15.6: törst, dryck,
  avdunstningskylning).
- Hungern ser bara energin, inte kvävet. 38 % av ungarnas tick är
  energirika men kvävefattiga (`runs/dod`, öppen mekanism i 15).

**Vägval.** Kroppens kemi byggdes i 0216: torrsubstans per komponent, kväve
i proteinet, kvävefri reserv. Före dess var kroppen en enda massa med
energitätheten `E_labile = 9,3 MJ/kg`. Det talet lever kvar som omräkningstal
på nio ställen i `agent.py` (fälla 9 i `docs/metabolismen.md` 12), se 20.3 och
20.5.

> **Formler för referens.**
> Kväve per kg mager torrsubstans = 0,16 · (1 − s), där s är askandelen.
> Endogen kväveförlust = 4,8·10⁻¹⁰ kg N per J basalmetabolism (≈ 2 mg N/kcal).

---

## 20.2 Kroppens sammansättning

**I naturen.**
- **Mager vävnad är till nästan tre fjärdedelar vatten**, omkring 73 %
  (hydratiseringskonstanten) [allmän kunskap — källa behövs].
- **Glykogen lagras med vatten**, omkring 3 g per g, och är därför en tung
  reserv. Fettväv är omkring 85 % lipid [allmän kunskap — källa behövs].
- **Energitätheterna** (Atwater) är omkring 17 MJ/kg för kolhydrat och
  protein och omkring 38 för fett. Proteinets bruttovärde är högre, omkring
  23,6 MJ/kg, men urean bär bort skillnaden [allmän kunskap — källa
  behövs].
- **Fett per joule väger alltså en niondel av glykogen** räknat vått. Därför
  lagrar djur långsiktigt i fett och bara timmar–ett dygn i glykogen
  [allmän kunskap — källa behövs].
- **Hullet varierar mellan livsformer.** En liten gnagare som inte går i
  dvala bär 5–15 % fett. En jordekorre före dvalan bär omkring 40 %, en
  sjusovare eller en flyttfågel före flytten 50–60 % (tal i
  `phenotype.py`:s kommentar vid `reserve_cap`) [allmän kunskap — källa
  behövs].
- **Fria aminosyror** är en liten pool, 1–2 % av kroppsproteinet. Utöver
  den finns labilt protein, framför allt i lever och muskel, som kan tas i
  anspråk [allmän kunskap — källa behövs].

**I modellen.** *Byggt* (0215, 0216, 0222; `docs/metabolismen.md` 2, 4, 6).
- **Tillståndet är torrsubstans per fack.** Den våta massan härleds och
  lagras inte:
  - `M`: mager vävnad, protein och aska;
  - `M_fast`: glykogen;
  - `M_slow`: lipid;
  - `N_pool`: labilt protein och fria aminosyror;
  - `gest_M`: fostret.
- **Askandelen `s`** i den magra torrsubstansen är ärftlig, 0,05–0,85.
  Startdjuren har 0,09–0,41. Hög askandel sparar kväve, men kostar energi vid
  svält, eftersom bara proteinet kan brytas ned, och den gör kroppen tyngre.
- **Reservens tak är ärftligt**, `reserve_cap` 0,5·10⁶–1,1·10⁷ J per kg mager
  våt massa. Det motsvarar omkring 1,5–25 % kroppsfett om allt låg som fett
  (`Body.E_cap`).
- **Fördelningen mellan förråden är ärftlig.** Intaget fördelas i energi
  efter `fast_frac` (0,50–0,95) mellan glykogen och fett. Axelns kostnad är
  att glykogenet är tungt och fettet trögt (20.5).
- **Kvävepoolens tak är ärftligt** (0222), 1–10 % av `M`. Depån bärs som
  vävnad, så vid taket är kroppen 10 % tyngre och basalen 7 % högre.

*Mätt:*
- 0216 (`liten6`): fettandel 4–12 % av den våta massan, glykogen några
  gram, kvävepoolen tom hos omkring 30 % av djuren.
- 0222: kvävepoolens locus nålas mot taket, median 0,093 av 0,10. Det finns
  alltså inget inre optimum, och locus är "en konstant förklädd till gen".

**Förankring.**
- Vattenhalterna och energitätheterna är läroboksvärden (konstanterna i
  `phenotype.py` 760–770), utan refs-fil.
- Fettandelen i modellen (4–12 %) ligger i intervallet för små gnagare som
  inte går i dvala (5–15 %), och det är målvärdet i mätpunkterna
  (`docs/metabolismen.md` 19).

**Friheter.**
- Vattnet är fast, och kemin beror inte på hur törstigt djuret är (beslut
  16.1).
- Askan har ingen källa (20.1).
- Reservöverskott över taket oxideras i stället för att utsöndras, eftersom
  en kvävefri reserv i förnan hade skapat kväve ur ingenting (0216).
- Flytkraften härleds ur `s` med en kalibrering från tiden då `s` var
  växtlik. Den är inaktuell (`docs/metabolismen.md` 2).
- Startdjurens askandel och reserv är inte satta efter biologin. De har 6 %
  reserv (öppen rad, se 20.5).

> **Formler för referens.**
> Våt massa = M/0,27 + 4·M_fast + M_slow/0,85 + N_pool/0,27 (fostret räknas
> för sig: gest_M/0,20).
> Energi: glykogen och protein 17,2 MJ/kg torrt, lipid 37,7 MJ/kg.

---

## 20.3 Födan och tarmen

**I naturen.**
- **Växtens torrsubstans har tre delar.**
  - Cellinnehållet (socker, stärkelse, protein) smälts av djurets egna
    enzymer.
  - Cellväggens cellulosa och hemicellulosa kan inget däggdjur bryta ned
    självt. Mikrober i tarmen jäser dem till flyktiga fettsyror, och metan
    och värme går förlorade.
  - Ligninet passerar nästan orört.

  [allmän kunskap — källa behövs.]
- **Jäsningen sker i förmagen eller i baktarmen.** Müller m.fl. delar sina
  77 arter i blindtarmsjäsare, koloniska jäsare, förmagsjäsare som inte
  idisslar, och idisslare. Blindtarmsjäsarna (kanin, många gnagare) äter sin
  egen mjuka spillning, och de försöken räknades bara där detta inte
  hindrades (`muller-2013`, metoden).
- **Jarman–Bell-principen, den klassiska formen.** Resonemanget bygger på
  två skalningar:
  - tarmens volym växer som M¹;
  - energibehovet växer som M^0,75.

  Uppehållstiden borde då växa som M^0,25. Stora djur skulle alltså smälta
  segare föda bättre och tåla sämre kost. Principen bär på Bell 1971 och
  Jarman 1974, enligt `muller-2013` (avsnitt 1.1).
- **Vad Müller m.fl. fann i 77 arter** (`muller-2013`, sammanfattningen och
  tabell 3–5). Intag, smältbarhet och partiklarnas uppehållstid är uppmätta,
  och tarmens torrsubstans räknas ur dem:
  - uppehållstiden skalar grundare än M^0,25, med exponenten 0,16 över hela
    materialet;
  - tarmens innehåll skalar under 1,0 (0,93);
  - smältbarheten skalar knappt alls.

  Förklaringen till att stora djur tål sämre föda är i stället att
  **intaget skalar brantare än basalmetabolismen**. De äter relativt mer av
  sämre föda utan att smälta den bättre. Kurvaturen är tydlig (tabell 4):
  hos små arter skalar intaget lägre och uppehållstiden brantare. Under
  10 kg (n = 36, tabell 5) gäller:
  - intaget 0,045 · M^0,622 kg/dygn;
  - tarmens torrsubstans 0,028 · M^0,909 kg;
  - uppehållstiden 22,8 · M^0,297 h.
- **Clauss m.fl. går längre i översikten** (`clauss-2013`,
  sammanfattningen). En matsmältningsfördel av stor kropp stöds varken av
  begreppen eller av data. Förklaringen är ekologisk: stora djur måste ta
  den rikliga, sämre födan, medan små kan välja. Tarmens fyllnad
  (figur 6) är densamma i alla tre ryggradsdjursgrupperna.
- **Tarmen sätter taket.** Müllers ekvation 7 binder ihop tarmens innehåll,
  intaget och uppehållstiden: `DMC = DMI · MRT · (aID + 0,5 · aD)`. Den
  smälta delen försvinner längs vägen och tar i medel halva uppehållstiden i
  anspråk. Lättsmält föda ger därför ett högre tak (`muller-2013`, ekv. 7).
- **Intagstakten skalar som behovet.** Shipley m.fl.: högsta intagstakt
  ∝ M^0,71, samma skalning som det dagliga energibehovet. Tiden att bita av
  en tugga är 0,015 min oberoende av massan (`shipley-1994`,
  sammanfattningen).
- **Jäst andel av fibern:** 15–25 % hos kanin och 50–60 % hos nöt (tal i
  `docs/metabolismen.md` 3) [allmän kunskap — källa behövs].
- **Rytmen.** Ett djur fyller magen när det är vaket och smälter också när
  det sover. Tarmen töms kontinuerligt, intaget sker i skurar [allmän
  kunskap — källa behövs].

**I modellen.** *Byggt* (0197, 0217, 0241, 0258, 0261, 0263, 0392;
`docs/metabolismen.md` 3, `agent.py` `Agent._digest`, `tarmtak_kg`,
`tarm_tom`, `onskat_intag_kg`).
- **Födan** är levande växt, sedan 0261 bara **bladen**, och kadaver.
  Förnan är inte föda (0197).
- **Smältningen** (`Agent._digest`) delar torrsubstansen efter
  strukturandelen `s`:
  - **labilt** `1 − s`: andelen 0,80 · kostens verkningsgrad tas upp,
    17,2 MJ/kg;
  - **fiber** `s − 0,35 s²`: jäses till andelen `1 − exp(−k · τ)`, med
    17,5 MJ/kg minus 20 % i metan och värme;
  - **lignin** `0,35 s²`: passerar.
- **Uppehållstiden** är `τ = 22,8 · M^0,297` h (Müller, tabell 5). Det ger
  9 h vid 50 g, 23 h vid 1 kg och 37 h vid 5 kg. Den jästa andelen fibern
  blir 10 % vid 50 g, 22 % vid 1 kg och 26 % vid 2 kg (*räknat* ur
  `phenotype.py`).
- **Kostens verkningsgrad.** Kosten `diet` (0 betare, 1 asätare) ger
  verkningsgraden `(1−d)^0,7` för växt och `d^0,7` för kadaver. Den styr
  också den lättsmälta delen (öppen rad).
- **Tänderna.** Skärande tänder maler inte (0241): fiberjäsningen gånger
  `1 − predation`. Kadaver jäses inte.
- **Kvävet följer materialet.** Det som inte tas upp blir spillning med en
  sammansättning vald så att kvävet stämmer. Resten bokförs mot cellens fria
  näring.
- **Aptiten = det minsta av tarmens tak och energibehovet**
  (`onskat_intag_kg`):
  - **Energibehovet** är reservens lediga utrymme plus förra tickens
    förbrukning, delat med den senast uppmätta upptagsandelen. Utrymmet är en
    stock. Ett djur med tom reserv vill fylla den, och det är tarmen som
    håller igen. Hyperfagin efter svält faller alltså ut utan konstant.
  - **Tarmens tak vid dygnstick** är genomflödet
    `G · 24 h / (τ · (1 − aD/2))` med `G = 0,028 · M^0,909` kg torrt.
  - **Tarmens tak vid timtick** (0392, form A) är det lediga utrymmet
    `G − F`, där fyllnaden `F` är ett tillstånd som djuret äger. Den töms med
    `exp(−dt/τ')` varje timme, också under sömnen. Fyllnaden är bara ett tak.
    Födan krediteras när den äts, alltså i storleksordningen en halv
    uppehållstid för tidigt.
- **Viktigt för texten: jäsningen vilar i dag.** Sedan 0261 äter djuren bara
  blad, och bladen värderas med strukturandelen 0 (`Population`:s
  beteskärna ger energin `labilt · E_labile`). `Agent._digest` läser då
  `s = 0`, fiberandelen blir noll och jäsningen ger ingenting för växtföda.
  Mekanismen är byggd och kalibrerad men får inget material förrän djuren
  äter strukturvävnad igen. Det som i dag gör tarmen storleksberoende är
  fyllnaden och uppehållstiden, alltså taket på intaget, inte smältningen.

*Mätt:*
- **0217:** medianfloran (s = 0,567, före bladen) gav 7,6 MJ per kg torrt
  mot tidigare 3,2, varav fibern 22 %.
- **0260, försöket tillbakadraget:** med tarmen som enda tak svalt alla djur
  ihjäl inom en månad. De åt plantans medel, som var ved (aD ≈ 0,30), och
  tarmen gav 0,57 × basal mot förbränningens 1,30. Felet låg i födans
  kvalitet. Därav bladen (0260–0262).
- **0263:** aptiten 3,2–6 % av kroppen per dygn, och tarmen binder i
  57–99 % av djurtickarna. Smältbarheten är 0,66 i median.
- **0391–0392 med timtick** (`runs/p0392`, `oppen6` frö 1–8, 150 dygn):

  ```
                                      utan sömn   sömn (0391)   tarmen (0392)
  assimilerat g per djur och dygn        33,1        21,7          26,2
  assimilerat g per kg kropp (p50)       27,6        17,6          29,4
  massa p50, kg                          1,20        1,23          0,89
  födslar, summa                          509          39           436
  ```

  Sömnen tog 34 % av intaget, eftersom genomflödet per tick bara räknades
  de vakna timmarna. Med fyllnaden som tillstånd är intaget per kilo kropp
  återställt.
- **Vad som binder intaget** (frö 1, dygn 30–90, `runs/p0392/binder.py`):
  tarmen 47 % av djurtimmarna, inget ätande 46 % (mest natten),
  energibehovet 6 % och betet 1 %. Djuret fyller magen vid gryningen,
  12 g första timmen, och äter sedan 2 g i timmen i takt med genomflödet.

**Förankring.**
- `G(1 kg) = 0,028` kg ur Müller tabell 5. Clauss m.fl. figur 6 ger samma
  nivå, 0,02–0,04 kg vid 1 kg (*avläst*).
- Kontrollen av Müllers ekvation 7 mot tabellen vid 1 kg och aD 0,675:
  0,028 · 24 / (22,8 · 0,66) = 45 g per dygn mot tabellens 45.
- *Räknat ur dagens kod* vid aD 0,66: genomflödet 44 g torrt per dygn vid
  1 kg (4,4 % av kroppen) och 67 g vid 2 kg (3,4 %). Det ger omkring
  1,7 × basal i energi vid 1 kg.
- Uppehållstiden ligger inom Müllers konfidensintervall för små arter
  (exponenten 0,22–0,37).

**Friheter.**
- **En gemensam jäsningsform**: förmag och baktarm skiljs inte (beslut
  16.3).
- **Jäsningstakten `FERM_RATE_PER_H ≈ 0,0107/h` är kalibrerad**, inte
  uppmätt. Den är satt så att 26 % av fibern jäses vid 2 kg, mot kaninens
  15–25 %.
- **Ligninets andel `0,35 s²` är vald** så att ungt gräs får 0,1 %, `s` 0,57
  elva procent och ved 25 % (`phenotype.LIGNIN_SHARE_MAX`).
- Upptaget av det labila, 0,80, är en konstant.
- Kadavrets labila del värderas med växtens 17,2 MJ/kg, vilket underskattar
  fettet.
- Aptitens utrymme räknas i `E_labile` = 9,3 MJ/kg, fast det upptagna ger
  14–17 MJ/kg (fälla 9).
- Form A krediterar energin vid intaget. Form B (smältningen när födan
  lämnar tarmen) är inte byggd.
- Müllers data kommer från fångenskap, ofta på pelleterad föda, och är
  alltså intag vid fri tillgång på bättre föda än i modellen.

**Vägval.**
- **0252, budgeten i skugga.** Aptiten var 25–35 % av kroppsvikten per
  dygn. Behovet räknade reservens hela lediga utrymme som något som skulle
  fyllas inom ticken, alltså en stock som behandlades som en takt.
- **Användarens beslut 28 november:** taket är tarmen.
- **0258–0263** byggde det ur Müller.
- **0392:** timticken och sömnen tvingade fram fyllnaden som tillstånd.

> **Formler för referens.**
> ★ Tarmens tak: genomflöde = G / (τ · (1 − aD/2)), med G = 0,028·M^0,909 kg
> torrsubstans och τ = 22,8·M^0,297 h (Müller m.fl. 2013, tabell 5, ekv. 7).
> Jäst andel av fibern = 1 − exp(−0,0107/h · τ).
> Aptit = min(tarmens lediga utrymme, energibehovet).

---

## 20.4 Vad det kostar att leva

**I naturen.**
- **Kleibers lag.** Basalmetabolismen hos däggdjur skalar som M^0,75: BMR
  ≈ 293 kJ/dygn · M^0,75, alltså omkring 3,4 W per kg^0,75. Garland 1983
  ekv. 5 citerar Kleiber 1961 (`garland-1983`, ekv. 5). Musen bränner
  alltså per gram flera gånger mer än elefanten. Frågan om exponenten är 2/3
  eller 3/4 är omstridd [allmän kunskap — källa behövs].
- **Fältmetabolismen.** Den dagliga omsättningen hos frilevande däggdjur är
  omkring 800 kJ/dygn · M^0,71 enligt Garlands arbetsekvation, alltså
  2–3 × basal (`garland-1983`, ekv. 6–8).
- **Transportkostnaden.**
  - Små djur betalar mer per kilo och meter. Taylor m.fl. 1982 ger
    nettokostnaden ∝ M^−0,316 (`taylor-1982`, ingen åtkomst). Garland
    återger Taylors ekvation som 10 678 · M^0,70 J/km, alltså
    10,7 · M^−0,30 J per kg och meter (`garland-1983`, ekv. 4).
  - Heglund & Taylor fann att kostnaden per kilo och **steg** är nästan
    densamma för alla storlekar: 5,0 J kg⁻¹ per steg vid föredragen trav.
    Små djur betalar mer per meter för att de tar fler steg. En mus
    förbrukar per gram sex gånger mer än en häst vid motsvarande fart
    (`heglund-1988`, sammanfattningen och s. 302).
  - Pontzer: den effektiva benlängden (höftens höjd) förklarar 98 % av
    transportkostnadens variation mellan arter, utan egen effekt av massan
    (`pontzer-2007`, sammanfattningen).
- **Förflyttningen är en liten post.**
  - Garlands *ekologiska transportkostnad* är 1,39 · M^0,24 % av den dagliga
    omsättningen (`garland-1983`, ekv. 10). Den är 1–2 % för växtätare på
    0,1–1 kg och 3–5 % för rovdjur, som går 4,4 gånger längre
    (`garland-1983`, ekv. 1–3 och tabell 2).
  - Dagsvandringen skalar som M^0,25: 1,038 · M^0,25 km/dygn över 76 arter
    (ekv. 1).
- **Värmen.** Ett varmblodigt djur förlorar värme genom ytan, som växer som
  M^⅔, medan värmeproduktionen växer som M^0,75. Inom den termoneutrala
  zonen räcker ämnesomsättningens spillvärme. Under den måste djuret
  producera värme särskilt, och päls och fett sänker ledningsförmågan
  [allmän kunskap — källa behövs; Herreid & Kessel 1967 för
  ledningsförmågans allometri citeras i `docs/metabolismen.md` 5 men finns
  inte i refs/].
- **Proteinomsättningen ligger inne i basalen**, med 10–25 % av BMR
  [allmän kunskap — källa behövs]. Detta behövs för 20.7.

**I modellen.** *Byggt* (`docs/metabolismen.md` 5, `Body.step` 2–2D).

Alla kostnader dras en gång per tick ur reserven:
- **Basal** = `metabolism_scale · k_basal · M_carry^0,75`, med
  `k_basal = 9,0·10⁶` J per månad och kg^0,75 (3,42 W). `metabolism_scale`
  är ärftlig, 0,85–1,15.
- **`M_carry`** är allt kroppen bär: mager vävnad, reserv, kvävedepå,
  foster (0231), diande ungar (0218) och vapen (0240). Allt buret får
  underhåll via Kleiber på summan, utan egna kostnadskonstanter (beslut
  16.5).
- **Rörelsen** följer Taylor: `10,7 · M^−0,316` J/(kg·m) på den magra våta
  massan, gånger bansträckan. Vatten och lutning höjer kostnaden per meter i
  stället för att sänka farten (0174/0219).
- **Sinnena** kostar 0 / 0,73 / 2,60 / 5,00 % av basalen efter nivå (0232).
- **"Hjärnan"** (`compute`) är beslutsnätets kostnad. Den skalar med M¹ och
  aktiviteten och ligger på 2–3 % av basalen.
- **Termoregleringen** (0212): behovet är `K · (37 °C − T_omg)` med
  `K ∝ M^⅔ · (1 − isolering)`. Isoleringen kommer ur fettets andel
  (högst 0,55, halv vid 15 %). Den metaboliska värmen (basal, compute,
  sinnen, rörelse) täcker först, och bara resten produceras särskilt.
  Kroppstemperaturen integreras analytiskt.
- **Omsättningen** är en andel av basalen (20.7). Den som snålar på den
  betalar mindre basal.

*Mätt:*
- Termo/basal föll 0,50 → 0,02–0,03 när spillvärmen räknades (0212,
  `runs/p212`).
- Förflyttningen är 3,5–4,8 % av djurens kostnader (`runs/p270-fauna`,
  fyra frön).
- Sinnena landar på nivå 1 (efter 0232).

*Räknat ur koden:* basal 31 kJ/dygn vid 50 g, 296 vid 1 kg, 497 vid 2 kg och
989 vid 5 kg. Att gå en kilometer kostar ett djur på 1 kg 10,7 kJ, alltså
3,6 % av basalen.

**Förankring.**
- `k_basal` ger 3,42 W·kg^−0,75 mot Kleibers 3,39 enligt Garland ekv. 5.
  Revisionen mätte 3,42 över 0,5–4 kg.
- Rörelsekostnaden är Taylors (10,7 · M^−0,316). Exponenten skiljer sig
  marginellt från Garlands återgivning (−0,30).
- Pontzers tabell 1 ger råttan (0,21 kg) 19,5 och katten (3,9 kg)
  8,04 J kg⁻¹ m⁻¹. Modellens formel ger 17,6 och 6,9 (*räknat*).
- **Förflyttningens andel** i modellen (3,5–4,8 %) ligger över Garlands
  1–2 % för växtätare av samma storlek, i rovdjurens intervall.
  Modellens bansträcka, 1,4 km/dygn vid 1,2 kg, är vald för en "liten
  växtätare" och ligger över Garlands 0,9–1,0 km för icke-rovdjur vid 1 kg
  (*räknat* ur ekv. 1 och 3).

**Friheter.**
- **Värmeledningen `K`** är omkring 0,55 × Herreid & Kessels allometri.
  Isoleringskonstanterna är härledda mot en äldre termokostnad och inte
  omprövade.
- **Inget övre värmesvar:** överskottsvärme avges fritt, och det finns
  ingen avdunstningskylning (*Förslag* 15.6).
- **Byggarbetets värme** ingår inte i värmebalansen.
- **Rörelsen bär bara den magra massan:** fettet och fostret kostar inget
  att flytta (öppet sedan 0215).
- **Transportkostnaden är oberoende av farten.** Det är Taylors
  nettokostnad, och den är rimlig för gång och trav.
- **`compute` är en modellartefakt.** Den betalar för beslutsnätets storlek
  och inte för en biologisk hjärna. Den skalar med farten (M8, öppen).

**Vägval.**
- **0174/0219:** rörelsen kostade tidigare som dissipation mot ett
  luftmotstånd, och då blev det billigare att vada och att gå uppför än att
  gå på slät mark. Taylors transportkostnad ersatte det.
- **0212:** termoregleringen räknade inte ämnesomsättningens egen värme och
  var halva basalen.
- Revisionen 19 september fann att tre felaktiga storheter (termo,
  växtfödans energi, fettets täthet) förklarade ett femfaldigt ätande.

> **Formler för referens.**
> ★ Basalmetabolism ≈ 3,4 W · M^0,75 (Kleiber; modellen 9,0·10⁶ J per
> månad och kg^0,75).
> Transportkostnad = 10,7 · M^−0,316 J per kg och meter (Taylor m.fl. 1982).
> Värmebehov = K·(T_kropp − T_omg), K ∝ M^⅔·(1 − isolering); spillvärmen
> räknas först.

---

## 20.5 Reserv, svält och tillväxt

**I naturen.**
- **Svälten går i faser.** Först tar glykogenet slut (timmar till ett
  dygn). Sedan bärs djuret av fettet medan proteinet skonas. När fettet är
  slut bryts proteinet ned i snabb takt, och det är den fasen som dödar
  (Cahill; Castellini & Rea 1992) [allmän kunskap — källa behövs].
- **Fettets frisättning har en takt.** Ett djur kan dö av energibrist med
  fett kvar om det behöver mer än lipolysen ger [allmän kunskap — källa
  behövs].
- **Efter svält äter djuret mer än behovet** (hyperfagi) tills förråden är
  återfyllda [allmän kunskap — källa behövs].
- **Tillväxten** följer en sigmoid som planar ut mot vuxenmassan. Von
  Bertalanffys form (eller West m.fl. 2001:s ontogenetiska modell) bygger på
  att anabolismen skalar som en yta och underhållet som en volym [allmän
  kunskap — källa behövs].
- **Tillväxt kostar mer än materialet.** Att lagra ett kilo protein kostar
  omkring 24 MJ, ett kilo fett omkring 13 och ett kilo glykogen omkring 1
  (tal i `docs/metabolismen.md` 7 och 15) [allmän kunskap — källa behövs].

**I modellen.** *Byggt* (0180, 0189–0194, 0213, 0214, 0216, 0230;
`docs/metabolismen.md` 6–8).
- **Uttaget ur reserven:** glykogenet först, sedan fettet med ett tak på
  2 × basal per tick. Taket delas av alla uttag i ticken (0213).
- **Underskottet** täcks genom att mager vävnad bryts ned
  (`catabolism_eff` 0,90). Proteinets kväve går ut som urea, och askan
  lämnar modellen.
- **Svälten mäts mot kroppens egen topp**, `_M_peak`, som klingar av med
  12 månader:
  - döden kommer vid `M ≤ 0,65 · M_peak`;
  - svältskadan stiger linjärt från 0,85 till 0,65 av toppen;
  - konditionen (`weakness`) sänker farten (till 25 %) och reparationen
    (till 20 %) längs samma ramp (0230).
- **Hungern** läser reservens fyllnad och massan mot toppen.
- **Tillväxten är diskretionär.** Den görs efter underhållet och fostret,
  bara av det som återstår, och bara när reserven är fylld till 30–60 %
  (grinden).
  - Takten är von Bertalanffys derivata vid dagens massa mot den ärftliga
    vuxenmassan `M_target` (0,2–4,0 kg). `k` sätts per individ så att djuret
    har 95 % av målet vid sin ärftliga mognadsålder `A_mature` (5–20
    månader) (`agent.growth_k`).
  - Materialet är protein ur kvävepoolen. Syntesarbetet är 3,99 MJ per byggt
    kilo torrsubstans (`anabolism_eff` 0,70).

*Mätt:*
- Med taket per anrop tog fyra uttag 7,7 × basal per tick. Efter 0213 är
  det exakt 2,0.
- Tio procent av dödsfallen sker med fett kvar (efter 0193).
- 0263: grundarna, med 6 % reserv, kan inte äta ikapp under tarmens tak.
  Två frön av fem dog ut innan populationen kom igång (grundarflaskhalsen).

**Förankring.**
- `anabolism_eff` 0,70 ligger i däggdjurens intervall 0,5–0,75 (kommentar i
  `agent.py`, utan refs-fil).
- Dödströskeln 0,65 av toppen är modellens val. Talet är inte förankrat i
  `docs/metabolismen.md`.

**Friheter.**
- **Syntesarbetets härledning är inaktuell.** Den antar att reserven är ren
  labil massa à 9,3 MJ/kg, en premiss som föll i 0216. Verkliga
  inlagringskostnader är *Förslag* (1e).
- **Katabolismen räknar behovet i 9,3 MJ/kg** men får 17,2 ur proteinet.
  Omkring 1,85 gånger för mycket bryts ned och överskottet läggs i
  glykogenet. Energin stänger, men svältsignalen blir fel (fälla 9,
  **omätt**).
- **Svältskadan kan inte döda ensam** (40 månader vid full svält). Svälten
  dödar genom massan.
- **`M_peak_tau` = 12 månader** är längre än medianlivslängden.
- **Mognadsåldern är massfri.** Den borde skala som M^0,25 (öppen,
  storleksrevisionens rättelse 4).
- **Tillväxtkurvan** är vald som standardform, inte härledd ur kroppen.

**Vägval.**
- **p179:** svältskadan mättes mot den förväntade massan för åldern. Det
  gjorde tillväxtkurvan till ett löfte, och tre frön av tre dog ut. Den är
  *falsifierad* och ersatt av kroppens egen topp.
- **0193:** fettet mobiliserades mot depån i stället för mot
  ämnesomsättningen, och djuren dog med fett kvar.
- **0191 och 0214:** tillväxten och fostret låg bland de obligatoriska
  utgifterna (fälla 3).

> **Formler för referens.**
> Von Bertalanffy: dM/dt = 3k · M^⅔ · (M_∞^⅓ − M^⅓); k per individ ur
> M(A_mature) = 0,95 · M_target.
> Död av svält: M ≤ 0,65 · kroppens egen toppmassa.

---

## 20.6 Dräktighet och diande

**I naturen.**
- **Dräktigheten** blir längre med kroppens storlek, ungefär som M^0,25
  [allmän kunskap — källa behövs].
- **Laktationen** är den dyraste fasen i ett litet däggdjurs liv, 2–4 ×
  basal på toppen (kommentar i `phenotype.py`) [allmän kunskap — källa
  behövs].
- **Mjölken.** Små däggdjur har koncentrerad mjölk. Kaninens mjölk har
  omkring 30 % torrsubstans, varav 40 % protein, 45 % fett och 15 % laktos,
  och omkring 8 MJ per kg färsk mjölk. Verkningsgraden från moderns reserv
  till mjölk är 0,6–0,7 (ARC). [allmän kunskap — källa behövs, för alla
  tre.]
- **Avvänjningen.** Smådäggdjur avvänjs vid 20–40 % av vuxenvikten, när
  ungen klarar sig själv och inte när en klocka går ut [allmän kunskap —
  källa behövs].

**I modellen.** *Byggt* (0214, 0218, 0224, 0231; `docs/metabolismen.md` 9;
parning och kullstorlek i `docs/design-regleringen.md`, kapitel 24).
- **Fostret byggs efter moderns underhåll** och bara när det är fullt
  betalt.
  - Materialet är protein ur kvävepoolen. Saknas det kataboliserar modern
    egen vävnad, men bara ovanför dödströskeln.
  - Takten är `0,085 · (M_mager/1,2 kg)^0,75` kg torrt per månad. Med
    fostermassan ∝ M blir dräktigheten ∝ M^0,25.
  - Fostret **bärs** i `M_carry` (0231). Dess underhåll faller ut ur Kleiber,
    utan påslag.
- **Mjölken** har kaninmjölkens sammansättning (26,4 MJ/kg torrsubstans) och
  `MILK_EFF` 0,65.
  - Utbytet är högst 2 × moderns basal. Modern mjölkar aldrig under 10 % av
    sitt reservtak.
  - Ungen måste vara inom en cell från modern och bärs i `M_carry`.
  - Den avvänjs vid 25 % av sin vuxenmassa, med 0,6 · `A_mature` som
    tidsspärr.
- **Födseln:** golvet `M_birth_min` = 20 g betalas ur bärarens kvävepool och
  reserv. Kullstorleken är ärftlig, 1–6.

*Mätt:*
- Dräktigheten är 0,76–1,04 månader i median (`docs/design-regleringen.md`,
  Mätt).
- Ungarna växer 6–9 gånger medan de dias, men laktationen vände inte
  rekryteringen (0218).
- Före 0231 var en full kull 128 % av moderns kropp och bars gratis.

**Förankring.**
- Mjölkens sammansättning, verkningsgraden och avvänjningsandelen är
  läroboksvärden enligt kommentarerna i `phenotype.py` 778–805, utan
  refs-fil.
- Dräktighetens skalning M^0,25 är storleksrevisionens rättelse 2.

**Friheter.**
- Mjölkens sammansättning är fast (kanin).
- Ingen resorption av en avstannad graviditet.
- Kullen kan väga mer än modern (L7, öppen).
- Ungens startreserv räknas mot en fast `E_cap_per_M` och inte mot dess
  ärvda tak (L6).
- Kostnaden att föda är en andel av moderns *tak* (`repro_cost · E_cap`) och
  skalar alltså med lagringsförmågan (L8, öppen).

**Vägval.**
- **0224:** fosterbyggets takt var massfri, så dräktigheten gick som M¹, och
  kullintervallet föll till 1,44 månader. Små djur fick en
  fortplantningstakt som ingen biologi ger.
- **0231:** fostret bars inte. "Reproduktionen var nästan gratis"
  (revisionen, L4/M7).

> **Formler för referens.**
> Fosterbygge = 0,085 · (M/1,2 kg)^0,75 kg torrsubstans per månad →
> dräktighet ∝ M^0,25.
> Mjölk: högst 2 × moderns basal; verkningsgrad 0,65.

---

## 20.7 Åldrandet utan klocka

**I naturen.**
- **Gompertz lag (1825).** Hos många djur stiger dödsrisken efter
  könsmognaden ungefär exponentiellt med åldern [allmän kunskap — källa
  behövs].
- **Ingen enda form.** Jones m.fl. jämförde standardiserade
  ålderskurvor för 46 arter: 11 däggdjur, 12 andra ryggradsdjur, 10
  ryggradslösa, 12 kärlväxter och en alg. Variationen var stor, med
  stigande, konstanta, sjunkande, puckelformade och bågformade kurvor.
  Standardteorierna förklarar bara stigande dödlighet
  (`jones-2014`, sammanfattningen och s. 2).
- **Disposable soma.** Teorin om den förbrukningsbara kroppen ser åldrandet
  som en avvägning: begränsade resurser fördelas mellan reparation och
  underhåll å ena sidan och fortplantning å den andra (Kirkwood 1977,
  återgiven i `jones-2014` s. 2).
- **Livslängden skalar med storleken.** Hos däggdjur växer den ungefär som
  M^0,2–0,25, medan ämnesomsättningen per kilo går som M^−0,25.
  Livstidsomsättningen per kilo blir då ungefär densamma
  ("rate of living", den fria radikalteorin) [allmän kunskap — källa
  behövs].
- **Vilda djur dör sällan av ålderdom.** De dör av svält, predation eller
  sjukdom, för att åldrandet gjort dem sämre (KRONIKA 0229) [allmän kunskap
  — källa behövs].
- **Proteinomsättningen.** Kroppens protein byggs om med 2–3 % per dygn
  (fraktionell syntestakt), och det kostar 10–25 % av basalmetabolismen
  [allmän kunskap — källa behövs].

**I modellen.** *Byggt* (0225–0230; `docs/metabolismen.md` 10; beslut
16.6–16.7). **Det finns ingen klocka:** `death_h_age = 0`, ingen
kalenderterm, ingen programmerad åldersdöd.

- **Två flöden.**
  - **Omsättningen** ligger inne i basalen, med andelen 0,11. Den
    omsätter `Φ = 0,11 · basal / (M · E_synt)` kroppar per månad. Eftersom
    basalen ∝ M^0,75 blir Φ ∝ M^−0,25.
  - **Den utförda andelen** är `u = min(1, repair_capacity · e^(−0,15 W))`.
    `repair_capacity` är ärftlig, 0,95–1,60, och slitaget `W` (biologisk
    ålder) växer med 0,12 per månad plus en del av skadetakten. Den som
    snålar (`u` < 1) betalar mindre basal men lagar mindre.
  - **Den irreparabla resten** `A` växer med `Φ · (1 − u · (1 − 0,0031))`
    och återställs aldrig.
- **Den akuta skadan `D`.** Den kommer ur ansträngning, metabol stress,
  svält, kyla och anfall. Den lagas av en reparation som drivs av smärtan,
  kostar energi och har samma ärftliga tak.
- **Verkan.** `funktionell_andel = 1 − (D + A)` sänker marschfarten och
  födosökets bansträcka, och därmed betesytan (0229):

  ```
  skada upp → fart ned → bansträcka ned → betesyta ned → svält
  ```

- **Döden** inträffar när `D + A ≥ 1` (skada), när `M ≤ 0,65 · M_peak`
  (svält) eller av en slumpvis risk `0,01 · D` per månad.
- **Livslängden ∝ M^0,25 skrivs inte in någonstans.** Den följer av att
  omsättningen följer basalen per kilo.

*Mätt:*
- **0226** (`runs/p226`, `f6-256` frö 1):
  - Φ = 0,945 per månad, u = 0,990;
  - skadedöden steg från 0,2 till 17,7 %;
  - `repair_capacity` gick 0,863 → 1,281 och stannade där. Det var det
    första inre optimumet på en livshistorieaxel. I sex körningar ligger det
    på 1,21–1,50.
- **0229** (`runs/p229`): åldersspecifik dödsrisk per månad efter
  ungdomsfasen 0,102 → 0,157 → 0,236 → 0,313 (9–12, 12–18, 18–24 och 24–60
  månader). Utan åldrande (p224) var kurvan platt. **Gompertz-formen är
  ett utfall.** Skadedöden föll till 4,7 %, eftersom åldrandet dödar genom
  svälten.

*Ej mätt:*
- **Livslängdens skalning** är en strukturell följd och inte uppmätt i
  populationen. Det finns ingen körning i grunddokumentet som visar
  livslängd mot massa.
- **Gompertz-mätningen är gjord före dygns- och timticken** och är inte
  upprepad i `oppen6`.

**Förankring.**
- **Omsättningens andel, 0,11 av BMR,** har två oberoende ankare som möts.
  Energiandelen (10–25 %) och den uppmätta syntestakten (2–3 %/dygn) skär
  varandra vid 10–12 % (`agent.py`, kommentaren vid `TURNOVER_SHARE_BMR`;
  ankarna saknar refs-fil).
- **Den irreparabla andelen `IRREPARABLE_FRAC` = 0,0031 är kalibrerad** mot
  maxlivslängden: `A = 0,5` vid 150 månader för en växtätare på 2 kg, som
  ska bli 10–12 år. Den är satt mot en livslängd och inte mot ett
  populationsutfall.

**Friheter.**
- `IRREPARABLE_FRAC` är kalibrerad (se ovan).
- **Slitagets takt** (`wear_a0` 0,12/mån) och **reparationens avklingning**
  (`repair_W_decay` 0,15) är äldre kalibreringar, delvis från sekundskalans
  tid (kommentarer i `agent.py` 612–660).
- **`k_damage` = 0,06** och den slumpvisa risken 0,01 är valda.
- **Skissens "arbete åldrar" är inte byggt.** Φ följer basalen inklusive
  allt buret, men inte rörelse, termo eller compute.
- **Golvet 0,95 för `repair_capacity`** är härlett ur livscykeln: den
  snabbaste klocka som låter medianindividen mogna och bära en kull (0227).

**Vägval.**
- **Åldrande som kalenderterm, `dD_age = k · ålder`,** lagades bort av
  reparationen varje tick och var en andra klocka. *Falsifierad*, borttagen
  i 0226/0228.
- **Instrumentet i 0225** visade att skadan inte lagades för att det inte
  fanns något att laga (inflödet var för litet). Därav de två flödena.
- **I 0229 lästes först hela `move_factor`** av bansträckan.
  Medianlivslängden föll till 1,03 månader, eftersom konditionsmåttet var ett
  dolt storleksmått. *Falsifierad*.

> **Formler för referens.**
> ★ Omsättning Φ = 0,11 · basal / (M · E_synt) ∝ M^−0,25 → livslängd ∝ M^0,25.
> Irreparabel skada: dA/dt = Φ · (1 − u·(1 − 0,0031)).
> Funktionell andel = 1 − (D + A); död vid D + A ≥ 1.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 20.1 | Kroppens fack: torr och våt massa per fack (M, glykogen, fett, kvävepool, foster), med vattnet ritat för sig | schema | `phenotype.py` 760–770; `docs/metabolismen.md` 2 | måste ritas |
| 20.2 | Energins och kvävets väg genom kroppen i en tick: intag → kvävepool/reserv → basal, sinnen, rörelse, värme → katabolism → foster → tillväxt → skada/reparation; urea och spillning ut | flödesschema | `Body.step` sektion (0)–(8) i `agent.py` | måste ritas |
| 20.3 | Födans tre delar och vad tarmen gör med dem, med not om att bladen i dag har s = 0 | schema | `Agent._digest` | måste ritas |
| 20.4 | Müllers allometrier: intag, tarmens torrsubstans och uppehållstid mot massa, modellens fönster 0,05–5 kg markerat | diagram (log–log) | `refs/muller-2013.pdf` tabell 3 och 5; `phenotype.retention_time_h`, `tarm_torrsubstans_kg` | går att göra |
| 20.5 | Tarmen över dygnet: fyllnad och intag per klockslag med sömnen markerad | diagram | `runs/p0392/binder.py` (skriver intaget per timme), `runs/p0392/t92_s*.txt` | går att göra (kör binder.py) |
| 20.6 | Kleiber: basal mot massa, modellens `k_basal` mot Garlands ekv. 5, med transportkostnaden per km som andel | diagram | `garland-1983` ekv. 4–5, 8; `agent.AgentParams` | går att göra |
| 20.7 | Kostnadernas fördelning: basal, termo, rörelse, sinnen, compute, omsättning | stapel | poploggarnas energiflöden (`DIAG_FLUX_KEYS`) i `runs/p270-fauna` | går att göra |
| 20.8 | Tillväxtkurvan (von Bertalanffy) för tre `A_mature`, med grinden på reservfyllnaden | diagram | `agent.growth_curve_mass` | går att göra |
| 20.9 | De två flödena: omsättning inom basalen och den irreparabla resten | schema | `docs/metabolismen.md` 10 | måste ritas |
| 20.10 | Gompertz som utfall: åldersspecifik dödsrisk p224/p227/p229 | diagram | tabellen i KRONIKA 0229; `runs/p229/*.life.jsonl` (födslar och dödsfall per id) | går att göra |

## Ännu inte i modellen

- **Verklig inlagringskostnad** (protein ~24, fett ~13, glykogen ~1 MJ/kg),
  och byggvärmen i värmebalansen (*Förslag* 15.1e). Ersätter `E_labile` i
  syntesen, omsättningen och reparationen.
- **Djurens vätskebalans**, törsten och avdunstningskylningen (*Förslag*
  15.4–15.6).
- **Hunger som ser kvävet.**
- **Kadavrets fett och protein** som föda med egen kemi.
- **Resorption** av en avstannad graviditet.
- **Mognadsåldern kopplad till vuxenmassan.**
- **Reserven i rörelsen** och i kroppsdjupet.
- **Startdjurens reserv och askandel.**
- **Form B av tarmen** (smältningen när födan lämnar tarmen).
- **Intagstakten (Shipley) i den heta vägen.**
- **Separata förmags- och baktarmsjäsare** görs inte (`docs/metabolismen.md`
  18). Inte heller mineraler som valuta eller en egen dödsväg för ålderdom.

## Källor i kapitlet

**I refs/:**
- `muller-2013`, `clauss-2013`, `shipley-1994`: tarmen och intaget;
- `garland-1983`: Kleiber och Taylor i andra hand, dagsvandringen och den
  ekologiska transportkostnaden;
- `heglund-1988`, `pontzer-2007`: kostnaden per steg och benlängden;
- `jones-2014`: åldrandets mångfald och disposable soma;
- `elser-2000`, `vergutz-2012`: stökiometrin och bladens kväve.

**Saknas men behövs (för "I naturen"):**
- Kleiber 1932/1961 i original (citeras nu via Garland);
- Taylor, Heglund & Maloiy 1982 (`taylor-1982`, ingen åtkomst);
- Herreid & Kessel 1967 (värmeledningen);
- Gompertz 1825;
- Kirkwood 1977 (disposable soma);
- en källa för livslängdens skalning, t.ex. Speakman 2005 eller Lindstedt
  & Calder 1981;
- Brody 1945 (endogent kväve);
- en översikt om svältens faser (Castellini & Rea 1992);
- laktationens kostnad och mjölkens sammansättning (t.ex. Oftedal);
- dräktighetens skalning;
- fiberjäsningens andel hos kanin och nöt (talen 15–25 % och 50–60 % saknar
  källa i grunddokumentet).


---

# Kapitel 20 (djurets kropp): källunderlag för fördjupningen

Källpass 6 december 2026 mot `book/chapters/20-animal-body.tex` (414 rader,
läget `\asof{0424}`), underlaget `book/material/20-animal-body.md` och
`docs/metabolismen.md`. 40 nya poster i `kap20.bib`: 24 lästa i fulltext, 16
lästa i sammanfattning. Radnummer avser kapitelfilen. Sidnummer avser den
tryckta sidan där inget annat sägs.

Märkningen efter varje påstående: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand], [ej verifierat
mot källan].

Nycklar som redan fanns och återanvänds här utan ny post: `kleiber-1932`,
`taylor-1982`, `garland-1983`, `heglund-1988`, `pontzer-2007`, `muller-2013`,
`clauss-2013`, `shipley-1994`, `spalinger-1992`, `elser-2000`, `jones-2014`,
`sterner-2002`, `mattson-1980`, `white-1978`, `white-1993`, `mariotti-2008`,
`peters-1983`.

---

## 1. Metabolismens skalning

**Kleiber själv.** Kleiber sammanfattar 1947 sitt eget arbete från 1932:
13 grupper "from 150 gram ring doves to a 679 kg. steer"; variationskoefficienten
var 80 % per viktenhet och 34 % per ytenhet (`kleiber-1947`, s. 525) [läst i
fulltext]. Regressionen över 26 grupper 1947 är log M = 1,83 + 0,756 log W
(M i kcal/dygn, W i kg), och samma räkning på 1932 års tio däggdjursgrupper
ger 0,739 (s. 528) [läst i fulltext]. Nivån: 71 ± 1,8 kcal per kg^¾ (1932, tio
grupper), 69 ± 1,5 (1947, 26 grupper), 69 ± 1,2 (36 grupper tillsammans)
(s. 534) [läst i fulltext]. Slutsatsen: "from mice to cattle, averages 70
kcal. per kg.^¾ per day" (s. 538, punkt 8) [läst i fulltext]. 70 kcal/dygn =
292,9 kJ/dygn = 3,39 W [egen räkning], alltså kapitlets tal. Kleiber väljer ¾
framför Brodys 0,734 bland annat för att den är "mathematically simpler since
it can be calculated without logarithms" (s. 534) [läst i fulltext]. Elefant,
tumlare och val fanns i hans diagram men räknades inte med, eftersom
mätvillkoren inte var standard (s. 528) [läst i fulltext]. Kleiber var
1947 vid "Division of Animal Husbandry, College of Agriculture, University of
California, Davis" (s. 511) [läst i fulltext].

**Brody.** Brodys ekvation är 70,5 Cal per dygn per kg^0,734 (`brody-1945`,
kap. 13, s. 369; exponenten är OCR-skadad på det stället men står läsbar på
s. 370 och hos Kleiber 1947 s. 534) [läst i fulltext, OCR-text]. Uttrycket
"the mouse-to-elephant curve" är Brodys (s. 373, om kurva 3 i fig. 13.7)
[läst i fulltext, OCR-text]; White och Seymour skriver "Brody's famous
mouse-to-elephant curve" (`white-2003`, s. 4046) [läst i fulltext].

**Kritiken.** White och Seymour: 619 arter ur 19 ordningar, fem
storleksordningar i massa; alla data ger exponenten 0,69, vars
konfidensintervall utesluter både ¾ och ⅔ (s. 4047), och efter korrigering
för kroppstemperatur och uteslutning av bland annat idisslare (som inte är
postabsorptiva) 0,68 mellan arter och 0,65 mellan ordningar (s. 4048) [läst i
fulltext]. Ur Kleibers egna 13 punkter får de 0,737, utan idisslare 0,727, och
utan hundar och människor 0,667 (s. 4046) [läst i fulltext]. Dodds m.fl.:
för de 357 däggdjursarterna under 10 kg är exponenten 0,668 (95 %-intervall
0,643–0,693), och den stiger när större arter tas med: 0,698 upp till 100 kg,
0,707 upp till 1000 kg (`dodds-2001`, tabell på förtryckets s. 2) [läst i
fulltext]. Kolokotrones m.fl. 2010: sambandet är krökt i log–log och ingen ren
potenslag [läst sammanfattningen, PubMed 20360740; ingen post]. Glazier:
exponenter mellan omkring 0,1 och 1,6 har rapporterats, mest 0,5–1,0, och
variationen är systematisk, inte brus (`glazier-2022`, pdf-s. 3) [läst i
fulltext].

**West–Brown–Enquist.** Modellen härleder ¾ ur rymdfyllande fraktala
transportnät med storleksoberoende slutgrenar (`west-1997`) [läst
sammanfattningen]. Savage m.fl. visar att ¾ bara gäller i gränsen oändligt
stort nät; med ändlig storlek förutsäger modellen 0,81 över däggdjurens åtta
storleksordningar, "seemingly at odds with data" (`savage-2008`, s. 1–2) [läst
i fulltext].

**Fältmetabolismen.** Hudson m.fl.: 1498 individer av 133 arter i 28
ordningar, dubbelmärkt vatten; medelexponenten är 0,64 för däggdjur (95 %
0,564–0,716) och 0,71 för fåglar (0,625–0,795), med stor heterogenitet mellan
ordningar (`hudson-2013`, s. 1009) [läst i fulltext]. Speakman och Król: 0,647
för däggdjur och 0,658 för fåglar (`speakman-2010`) [läst sammanfattningen].
Nagy: 229 arter, från 0,23 kJ/dygn (gecko) till 52 500 kJ/dygn (säl); däggdjur
omkring 12 gånger och fåglar 20 gånger över lika stora reptiler; lutningarna
skiljer sig oftast från BMR:s och från 0,75 (`nagy-2005`) [läst
sammanfattningen]. Hou m.fl.: djurparksdäggdjur (120 arter, 0,025–3000 kg) äter
7,07·M^0,75 (W), vilket mot viloomsättningen 3,92 W/kg^¾ ger faktorn 1,8,
"somewhat less than that expected for wild animals" (`hou-2008`) [läst i
fulltext, XML].

**Taket.** Hammond och Diamond: uthålliga energibudgetar ligger inte över
omkring sju gånger viloomsättningen [läst sammanfattningen, PubMed 9087402;
ingen post]. Speakman och Króls värmeavgivningsteori: taket sätts av förmågan
att bli av med värme, och den förutsäger exponenten 0,63 för daglig omsättning
(`speakman-2010`) [läst sammanfattningen]. Prövning: Swiss-möss som diar vid
30 °C äter 15,0 ± 0,4 g/dygn mot 24,2 ± 0,3 vid 21 °C (38 % lägre), och
mjölkens energi är 77,8 mot 137,0 kJ/dygn (`zhao-2016`, s. 2 och tabell 1,
s. 5) [läst i fulltext].

## 2. Kroppens sammansättning

**Fettfri kropp.** Reid m.fl. sammanställer publicerade helkroppsanalyser av
nötkreatur: den fettfria tomma kroppen håller 72,91 ± 2,01 % vatten, 21,64 ±
1,53 % protein och 5,34 ± 0,95 % aska (`reid-1955`, s. 1357) [läst i
fulltext]. Den fettfria torrsubstansen är 80,26 ± 1,69 % protein och 19,74 %
aska (tabell 4, s. 1352, n = 251) [läst i fulltext]. Vattenhalten sjunker och
protein och aska stiger med åldern (korrelation −0,46, 0,44, 0,43; s. 1357)
[läst i fulltext]. Talet 73,2 % för "lean body mass" nämns som den vanliga
antagna konstanten (s. 1345, 1349) [läst i fulltext]; det går tillbaka på
Pace och Rathbun 1945 [bara bibliografiskt belagd; ingen post]. Moultons
"chemical maturity" (åldern då den fettfria kroppens halter blir nästan
konstanta; råtta 50 dygn, nöt 150–300 dygn, människa 500–1000 dygn; 3,9–4,6 %
av livslängden) återges av Reid (s. 1345) [andra hand].

**Kväve.** 21,64 % protein × 0,16 = 3,5 % kväve i den fettfria kroppen [egen
räkning]. Faktorn 6,25 (16 % kväve) används av Smuts: "2 mg. of nitrogen, or
12.5 mg. of conventional protein" (`smuts-1935`, s. 427) [läst i
fulltext]. `mariotti-2008` finns redan (sammanfattning).

**Den endogena förlusten.** Smuts mätte basalmetabolism och endogent kväve i
urinen på samma djur av fem arter: "The average ratio is approximately 2.00
mg. of endogenous nitrogen excreted for every calorie of basal heat"
(`smuts-1935`, s. 423; slutsatsen s. 430) [läst i fulltext]. Brody återger
det: kvoten "tends to be the same in small and large animals, namely, about 2
mg nitrogen per Cal" (`brody-1945`, s. 380), med Smuts tal per art: möss 1,92,
råttor 2,00, kaniner 2,04, svin 2,10, medel 1,99 mg urinkväve per Cal, över
20 g–79 kg; Terroine och Sorg-Matter 1928 fann 2,3–2,9 mg när spillningens
kväve räknas med (s. 380) [läst i fulltext, OCR-text]. "Cal" är kilokalori.

**Fett per livsform.** Myrspovar (*Limosa lapponica baueri*) som dog mot en
radarkupol i Alaska vid starten på en flygning om 11 000 km hade fettlaster
"among the highest ever recorded in birds (ca. 55% of fresh body mass)"
(`piersma-1998`) [läst sammanfattningen]. Kapitlets övriga tal (gnagare 5–15 %,
jordekorre 40 %, sjusovare 50–60 %) är inte belagda här.

**Vävnadens energi.** Biomassans energiinnehåll är i medel omkring 24 000 J/g
torrsubstans, med fyrfaldig variation mellan taxa och stadier (`hou-2008`)
[läst i fulltext, XML].

## 3. Föda och tarm

**Jarman–Bell i klassisk form.** Demment och Van Soest: tarmens kapacitet
växer linjärt med kroppsvikten, så kvoten mellan ämnesomsättning och
tarmkapacitet sjunker med storleken; uppehållstiden följer den kvoten; små
växtätare tvingas till snabb passage, baktarmsjäsning och lättsmält föda;
idisslandet lönar sig bara i ett mellanregister av storlekar (`demment-1985`)
[läst sammanfattningen]. Samma förutsägelse står hos Udén och Van Soest (med
hänvisning till Parra 1978): vid samma föda och intag per metabolisk vikt
borde mindre djur smälta fiber sämre (`uden-1982`, s. 267) [läst i fulltext].

**Fiberns smältbarhet mätt.** Moget timotejhö, cellväggens smältbarhet
(tabell 2, s. 268): stora kvigor (555 kg) 0,518, små kvigor (243 kg) 0,510,
getter 0,442, får 0,437, ponnyer 0,370, hästar 0,333, kaniner 0,073 (5,1 kg)
och 0,114 (1,3 kg) med koprofagi, 0,088 och 0,110 utan (`uden-1982`) [läst i
fulltext]. Cellulosan för sig: kvigor 0,53–0,59, kaniner 0,04–0,10 (samma
tabell) [läst i fulltext]. Kaninerna fick höet malet i pellets med tillskott,
eftersom de inte åt nog av höet (s. 268) [läst i fulltext]. Inom idisslarna
steg smältbarheten med kroppsvikten, inte hos de andra (s. 267, punkt 2) [läst
i fulltext].

**Smältningens värme.** Specifik dynamisk verkan står för 19–43 % av den
dagliga omsättningen hos frilevande ormar (`secor-2009`) [läst
sammanfattningen]. Hos Hou m.fl. ingår den i viloomsättningen hos växande djur
(`hou-2008`) [läst i fulltext, XML].

Müller, Clauss och Shipley fanns redan och är inte omlästa. Hofmann 1989,
Illius och Gordon 1992, Jarman 1974, Clauss 2007 och Van Soest 1994 är inte
lästa (se listan sist).

## 4. Levnadskostnaden

**Rörelsen.** Taylor m.fl.: 62 arter av fåglar och däggdjur; E/M = 10,7 ·
M^−0,316 · v + 6,03 · M^−0,303 (W/kg, M i kg, v i m/s); 90 % av värdena ligger
inom 25 % av det observerade (`taylor-1982`, befintlig nyckel) [läst
sammanfattningen, PubMed 7086334]. Det första ledet är kostnaden per meter
utöver ett fartoberoende led. Vid 1 kg och 0,5 m/s lägger det andra ledet
12 J per kg och meter till det förstas 10,7 [egen räkning].

**Värmen.** Scholander m.fl.: under den kritiska temperaturen är
värmeförlusten proportionell mot gradienten mellan kropp och luft (Newtons
avsvalningslag), och den kritiska gradienten är proportionell mot största
isolering gånger basalnivån (`scholander-1950`, sammanfattningen s. 256) [läst
i fulltext]. De större arktiska däggdjuren och fåglarna ökade inte
ämnesomsättningen vid −30 °C, och termoneutraliteten når troligen −40 till
−50 °C; hos tropiska arter är den kritiska gradienten ofta bara 10 °C (s. 256)
[läst i fulltext]. Fristoe m.fl.: basalmetabolismen växer brantare med massan
än den minsta värmeledningen — däggdjur 0,73 mot 0,56, fåglar 0,64 mot 0,51 —
så större djur tål kyla bättre (`fristoe-2015`, fig. 2, s. 15935; 211
fågelarter och 178 däggdjursarter i huvudanalysen) [läst i fulltext]. Herreid
och Kessel 1967 är inte läst [bara bibliografiskt belagd; ingen post].

**Proteinomsättningens andel.** Omkring 90 % av syreförbrukningen i
standardtillståndet är mitokondriell, 80 % av den är kopplad till
ATP-syntes, och av den delen går 25–30 % till proteinsyntes, 19–28 % till
Na⁺/K⁺-ATPas, 7–10 % till glukoneogenes (`rolfe-1997`) [läst
sammanfattningen]. 0,9 × 0,8 × 0,25–0,30 = 18–22 % av standardmetabolismen till
proteinsyntes [egen räkning].

## 5. Reserver, svält och tillväxt

**Svältens faser.** Fas 2 är den proteinsparande, där energin kommer ur fett.
"Once ∼80% of initial fat stores have been exhausted in both rats and birds,
protein utilization increases during the so-called phase 3"; lipidernas bidrag
sjunker då och proteinets ökar med upp till 55 % (`bertile-2016`, s. 2) [läst i
fulltext]. Av ruvande kungspingviner lämnade omkring 94 % boet i fas 2;
resten gick in i fas 3, och två tredjedelar av dem övergav ruvningen; i fångenskap
var aktiviteten i fas 3 3,5 gånger den i fas 2, en signal att äta igen (s. 2)
[läst i fulltext]. Pingviner, björnar och sälar fastar månader utan att
"svälta"; fastans biokemi skiljer sig från svältens (`castellini-1992`) [läst
sammanfattningen].

**Fettets takt.** Hos underätande människor är fettförrådets största
energiöverföring 290 ± 25 kJ per kg fett och dygn; ett underskott över det tas
direkt ur den fettfria massan (`alpert-2005`) [läst sammanfattningen]. Gränsen
är alltså proportionell mot fettmassan.

**Ätandet efter svält.** Strimmiga hamstrar hölls på 85 % av sitt intag i
fyra veckor och fick sedan äta fritt i fyra: kroppsmassa, fett och leptin sjönk
och steg igen, och "food intake increased shortly during refeeding", en kort
kompensatorisk tillväxt utan övervikt (`zhao-2013`, s. 1) [läst i fulltext].
Metaanalys av 88 arbeten i 11 klasser: kompensatorisk tillväxt och
ikappväxande finns brett, sänker direkta fitnesskomponenter, och endotermer
visar den oftare eftersom deras tillväxt är bestämd (`hector-2012`) [läst
sammanfattningen].

**Tillväxtkurvan.** Von Bertalanffy: dW/dt = η·W^m − κ·W^n (ekv. 5, s. 223),
uppbyggnad minus nedbrytning. När ämnesomsättningen följer ytregeln (m = ⅔)
blir viktkurvan sigmoid "with a point of inflexion at about one-third of the
final weight" och längdkurvan en avklingande exponential utan vändpunkt; formen
finns hos fisk, flera ryggradslösa klasser "and also, with certain
restrictions, in mammals" (`bertalanffy-1957`, s. 225) [läst i fulltext]. Han
skiljer tre metabola typer med var sin tillväxttyp (s. 219, 223–227) [läst i
fulltext]. Hou m.fl. bygger på West m.fl. 2001: dm/dt = (B₀/E_m)·m^¾·(1 −
(m/M)^¼) (`hou-2008`) [läst i fulltext, XML]; West m.fl. 2001 är inte läst.

**Tillväxtens kostnad.** Energin att syntetisera biomassan (E_m) skiljs från
energin som lagras i den (E_c ≈ 24 000 J/g torrt). Teoretiskt minimum för
biosyntes ur monomerer är omkring 2 400 J/g; kvoten γ = E_c/E_m är i medel
omkring 3 hos däggdjur och fåglar (spann 1–9), och Hous egen skattning ur
födointag är 2,71 ± 1,18 (0,6–5,3) (`hou-2008`) [läst i fulltext, XML]. Med γ
≈ 3 blir syntesarbetet omkring 8 kJ per gram torr vävnad, alltså en tredjedel
utöver innehållet [egen räkning].

**Mognadsåldern.** ln(t_sex) = 0,214·ln(M) − 1,34 (år, gram; n = 606 däggdjur,
r² = 0,50); tillväxttakten efter födseln K ∝ M^−0,297 (n = 204)
(`demagalhaes-2007`, manusets s. 7) [läst i fulltext].

## 6. Dräktighet och digivning

**Dräktighetens längd.** Danis och Rokas, 845 arter av högre däggdjur: sambandet
mellan dräktighetens längd och massan skiljer sig mellan grupper i både
förekomst och styrka. Lutningen för log massa (med livslängden som kovariat,
Pagels modell) är 0,11 hos gnagare (220 arter), 0,04 hos partåiga hovdjur
(156), 0,09 hos primater (128) och 0,13 hos rovdjur (121) (`danis-2024`,
tabell 1, s. 4) [läst i fulltext]. Inget signifikant samband hos fladdermöss,
säldjur, bältdjur (Cingulata), Pilosa, Afrosoricida eller uddatåiga hovdjur;
resultaten "challenge the notion that gestation length scales uniformly with
body mass" (s. 2–3) [läst i fulltext]. Den klassiska bilden är att
embryonalutvecklingen, som andra fysiologiska tider, går som M^¼
(`lindstedt-1981`) [läst sammanfattningen]. Clauss m.fl. 2014 bär titeln "Low
scaling of a life history variable" [bara bibliografiskt belagd; ingen post].

**Digivningens kostnad.** "Lactation is the time of greatest energy demand in
most mammals" (`zhao-2016`, s. 1) [läst i fulltext]. Swiss-möss vid 21 °C på
toppen: metaboliserbart intag 276,7 kJ/dygn, daglig omsättning 141,8, mjölkens
energi 137,0 (tabell 1, s. 5); viloomsättningen 135,2 ml O₂/h (s. 5) [läst i
fulltext]. Med 20,1 J per ml O₂ är viloomsättningen 65 kJ/dygn, så intaget är
4,2 gånger och mjölken 2,1 gånger den diande honans viloomsättning [egen
räkning]. Kapital- och inkomstavel: "capital breeding" finansierar
fortplantningen ur lagrat kapital, "income breeding" ur samtidigt intag;
begreppen används löst och behöver ett gemensamt mått (`stephens-2009`) [läst
sammanfattningen].

**Kaninens mjölk.** Hycole-honor över nio kullar: torrsubstans 31,3 → 30,6 %
dag 2 och 29,2 → 28,4 % dag 21; dag 21 protein 12,0–12,2, fett 12,6–13,2,
laktos 1,9–2,1, aska 1,7–1,8 (`ludwiczak-2021`, tabell 5–6, s. 6) [läst i
fulltext]. Tabellhuvudet anger g kg⁻¹, men storleken och löptexten visar att
talen är procent [läst i fulltext; min tolkning av enheten]. Dag 21 är då
proteinet 41 %, fettet 45 % och laktosen 7 % av torrsubstansen [egen räkning].
Översikten Maertens m.fl. 2006 (World Rabbit Science 14: 205–230) gick inte
att hämta.

**Avvänjningen.** Hos stora däggdjur (människoapor och andra antropoida
primater, hovdjur, säldjur) avvänjs ungen när den vuxit till fyra gånger
födelsevikten; diperiodens längd följer massan bara svagt och varierar med
moderns kondition (`lee-1991`) [läst sammanfattningen].

## 7. Åldrande

**Gompertz.** "If the average exhaustions of a man's power to avoid death were
such that at the end of equal infinitely small intervals of time, he lost equal
portions of his remaining power to oppose destruction … the intensity of his
mortality might be denoted by a·q^x" (`gompertz-1825`, art. 5, s. 518) [läst i
fulltext, s. 513–520]. Uppsatsen lästes i Royal Society 16 juni 1825 och är
ställd som brev till Francis Baily (s. 513) [läst i fulltext].

**Teorierna.** Williams: selektionen väger tidiga effekter tyngre än sena, så
gener som gynnar ungdomen på ålderns bekostnad sprids; ur det följer bland
annat att "low adult death rates should be associated with low rates of
senescence" (`williams-1957`, s. 404) [läst i fulltext]. Kirkwood: dödligheten
kan bero på "an energy-saving strategy of reduced error regulation in somatic
cells" (`kirkwood-1977`) [läst sammanfattningen]. Kronhjort: kindtänderna har
fast storlek och slits; hos 2 141 hanar och 739 honor bröt hanarnas tänder fram
mycket mindre än kroppsstorleken skulle ge, slets brantare och tog slut
tidigare, i linje med hanarnas kortare reproduktiva liv (`carranza-2004`) [läst
sammanfattningen].

**Åldrande i det vilda.** Williams 1957: "recognizably senile individuals are
not often found in the wild" (s. 398) och "in wild populations generally, it
probably seldom happens that senescence has more than a slight modifying
influence on mortality" (s. 404) [läst i fulltext]. Nussey m.fl.: 340 studier
av 175 arter visar senescens i det vilda (149 studier av 75 fågelarter, 165
studier av 79 däggdjursarter); föreställningen att vilda djur dör innan
åldrandet hinner märkas kallas "clearly fallacious" och förs tillbaka till
Medawar (`nussey-2013`, avsnitt 1.1 och litteraturgenomgången) [läst i fulltext, XML].

**Tänderna.** Rådjurshonor i norra Apenninerna: med mest framskridet
tandslitage var kroppsmassan 33,7 % lägre än hos lika stora djur med litet
slitage; "the crown of the teeth cannot be repaired once worn"
(`chirichella-2021`, s. 1, 8) [läst i fulltext]. Vildren: hos små,
födobegränsade honor slets tänderna dubbelt så fort som hos välnärda, och
reserverna tömdes under halva den reproduktiva åldern (Skogland 1988) [läst
sammanfattningen, OpenAlex; ingen post].

**Livslängden mot massan.** t_max = 4,88·M^0,153 (år, gram; n = 856 däggdjur);
efter korrektion för massa och fylogeni korrelerar basalmetabolismen inte med
livslängden hos högre däggdjur eller fåglar (`demagalhaes-2007`, manusets s. 1,
6) [läst i fulltext]. Speakman: exponenten för livslängd ligger mellan 0,15
och 0,3, för viloomsättning per gram mellan −0,2 och −0,33; produkten är
massoberoende när viloomsättningen används, men med daglig omsättning är
livstidsförbrukningen per gram "NOT independent of body mass": vävnad i mindre
djur förbrukar mer innan den dör (`speakman-2005`) [läst sammanfattningen].
Lindstedt och Calder: livslängden är en fast multipel av kortare fysiologiska
tider, som alla går ungefär som M^¼ (`lindstedt-1981`) [läst
sammanfattningen].

---

## Nycklar, läsnivå och sparade filer

Sparade i `/home/joc/code/nep-process/refs/inkommande/` om inget annat sägs.

| nyckel | läsnivå | sparad pdf |
|---|---|---|
| `white-2003` | fulltext | **inte i refs**; ligger i `tmp/k20/pdf/white-2003.pdf` (se not A) |
| `dodds-2001` | fulltext (förtryck) | `dodds-2001.pdf` |
| `savage-2008` | fulltext | `savage-2008.pdf` |
| `glazier-2022` | fulltext | `glazier-2022.pdf` |
| `kleiber-1947` | fulltext | `kleiber-1947.pdf` (31 s. ur häftet) |
| `hudson-2013` | fulltext | `hudson-2013.pdf` |
| `nagy-2005` | sammanfattning | — |
| `speakman-2010` | sammanfattning | — |
| `west-1997` | sammanfattning | — |
| `brody-1945` | fulltext (s. 369–380, OCR-text) | — (skanningen är 1,4 GB; texten i `tmp/k20/txt/brody-1945.djvu.txt`) |
| `smuts-1935` | fulltext | `smuts-1935.pdf` (31 s. ur häftet) |
| `reid-1955` | fulltext | `reid-1955.pdf` (16 s. ur häftet) |
| `piersma-1998` | sammanfattning | — |
| `uden-1982` | fulltext | `uden-1982.pdf` |
| `demment-1985` | sammanfattning | — |
| `scholander-1950` | fulltext | `scholander-1950.pdf` |
| `fristoe-2015` | fulltext | `fristoe-2015.pdf` |
| `secor-2009` | sammanfattning | — |
| `bertile-2016` | fulltext | `bertile-2016.pdf` |
| `castellini-1992` | sammanfattning | — |
| `alpert-2005` | sammanfattning | — |
| `zhao-2013` | fulltext (s. 1 och resultatens huvuddrag) | `zhao-2013.pdf` |
| `hector-2012` | sammanfattning | — |
| `bertalanffy-1957` | fulltext | `bertalanffy-1957.pdf` (15 s. ur häftet) |
| `hou-2008` | fulltext (XML) | — (XML i `tmp/k20/txt/hou-2008.ncbi.xml`) |
| `zhao-2016` | fulltext | `zhao-2016.pdf` |
| `ludwiczak-2021` | fulltext | `ludwiczak-2021.pdf` |
| `stephens-2009` | sammanfattning | — |
| `danis-2024` | fulltext | `danis-2024.pdf` |
| `lee-1991` | sammanfattning | — |
| `gompertz-1825` | fulltext (s. 513–520 av 71) | `gompertz-1825.pdf` |
| `williams-1957` | fulltext | `williams-1957.pdf` (14 s. ur häftet) |
| `kirkwood-1977` | sammanfattning | — |
| `nussey-2013` | fulltext (XML) | — (XML i `tmp/k20/txt/nussey-2013.ncbi.xml`) |
| `speakman-2005` | sammanfattning | — |
| `demagalhaes-2007` | fulltext (manus) | **inte i refs**; ligger i `tmp/k20/pdf/demagalhaes-2007.pdf` (se not A) |
| `lindstedt-1981` | sammanfattning | — |
| `rolfe-1997` | sammanfattning | — |
| `carranza-2004` | sammanfattning | — |
| `chirichella-2021` | fulltext | `chirichella-2021.pdf` |

**Not A.** `white-2003` och `demagalhaes-2007` är fria i PubMed Central, men
PMC:s egen sida svarade med Cloudflare-spärr. Jag hämtade dem ur Internet
Archives Wayback-kopia av PMC:s pdf innan jag fortsatte på samma sätt med en
längre lista, och det senare stoppades av behörighetskontrollen. De två
filerna är därför lästa men inte lagda i `refs/inkommande/`; den som äger
regeln får avgöra om de ska dit. Inga fler filer hämtades den vägen.

Fem pdf:er (`smuts-1935`, `kleiber-1947`, `reid-1955`, `williams-1957`,
`bertalanffy-1957`) är utklippta sidor ur hela tidskriftshäften i Internet
Archives mikrofilmssamling (`sim_…`), som är öppet nedladdningsbara där.
Häftena ligger kvar i `tmp/k20/dl/issues/`.

## Kapitlets `\note{...}`

| rad | noten | läge |
|---|---|---|
| 39 | kvävehalten i protein | **Delvis löst.** Faktorn 6,25 används i `smuts-1935` s. 427 [fulltext]; `mariotti-2008` finns (sammanfattning). Ingen läst källa härleder 16 %. |
| 47–48 | kvävet begränsar växtätare (White 1993) | **Inte löst här.** `white-1993`, `white-1978`, `mattson-1980` finns som poster, ingen läst i fulltext. |
| 52–53 | Brody 1945 | **Löst**, med rättelse: `brody-1945` s. 380 och `smuts-1935` s. 423, 430. Regeln är Smuts mätning (efter Terroine och Sorg-Matter), som Brody återger; se punkt 1 nedan. |
| 89–90 | vattenhalter, energitätheter, fett per livsform | **Delvis löst.** Vatten 72,9 % i fettfri kropp: `reid-1955` s. 1357. Fågel 55 %: `piersma-1998` (sammanfattning; en vadare, inte en sångfågel). Glykogenets vatten, fettvävens lipidhalt, 17 och 38 MJ/kg, gnagare, jordekorre och sjusovare: inte belagda. |
| 100–102 | fettintervallet står på tre sätt | Modellfråga, inte en källfråga. Inte löst. |
| 128–129 | cellväggar och jäsning | **Delvis löst.** Att alla däggdjur behöver tarmfloran för strukturkolhydraterna och att idisslare smälter fiber bäst, hästdjur sämre, kaniner sämst: `uden-1982` s. 267–268. Metanförlusten och ligninets orördhet: inte belagda. |
| 189–190 | mätt före munnens tak | Modellfråga. Inte löst. |
| 212 | Kleiber 1932 i original | **Löst.** `kleiber-1932` fanns redan (tabell 1 läst enligt posten); `kleiber-1947` s. 526–538 läst här. Se punkt 2–4 nedan. |
| 236 | termoreglering; Herreid och Kessel 1967 | **Delvis löst.** `scholander-1950` och `fristoe-2015` lästa; Herreid och Kessel inte åtkomlig. Se punkt 7. |
| 279–280 | svältens faser; von Bertalanffy; inlagringskostnad | **Delvis löst.** Faserna: `bertile-2016` s. 2 [fulltext], `castellini-1992` (sammanfattning). Von Bertalanffy: `bertalanffy-1957` s. 223–225. Kostnaden: `hou-2008`. Talen 24/13/1 MJ per kg i underlaget är inte belagda. |
| 317–318 | dräktighetens skalning, laktationens kostnad, kaninmjölk, avvänjningsmassa | **Delvis löst.** `danis-2024`, `zhao-2016`, `ludwiczak-2021`, `lee-1991`. Oftedal gick inte att nå. Se punkt 12–14. |
| 345 | Gompertz 1825 | **Löst.** `gompertz-1825`, art. 5, s. 518. |
| 359–361 | livslängdens skalning, döden i det vilda, proteinomsättningen | **Delvis löst.** `demagalhaes-2007`, `speakman-2005`, `lindstedt-1981`; `nussey-2013`, `williams-1957`; `rolfe-1997`. 2–3 % per dygn är inte belagt. Se punkt 15–17. |
| 390–394 | mätt i äldre version | Modellfråga. Inte löst. |

## Ställen där kapitlets text säger något som källorna inte stöder

1. **Rad 50–53, "some nitrogen escapes as urea, about two milligrams per
   kilocalorie of basal metabolism by Samuel Brody's rule of thumb"** (och rad
   68–69, "The loss at rest is Brody's number"). Mätningen är Smuts 1935: 2,00
   mg endogent urinkväve per kcal basalvärme, fem arter (mus, råtta, marsvin, kanin, svin; `smuts-1935`,
   s. 423, 430). Brody återger den och nämner Terroine och Sorg-Matter
   1928 som föregångare (`brody-1945`, s. 380). Talet gäller allt kväve i
   urinen på kvävefri kost, inte urea särskilt, och spillningens endogena kväve
   kommer till (Terroine: 2,3–2,9 mg totalt per kcal).
2. **Rad 4, bildtexten "Kleiber's mouse-to-elephant line as he drew it".**
   "Mouse-to-elephant" är Brodys kurva (`brody-1945`, s. 373; `white-2003`,
   s. 4046). Kleibers data 1932 gick från ringduva (150 g) till stut (679 kg);
   1947 skriver han "from mice to cattle" och håller elefanten utanför
   regressionen (`kleiber-1947`, s. 525, 528, 538).
3. **Rad 209–216, exponenten 0,75 som Kleibers fynd på 1930-talet.** 1932 års
   data ger 0,739 (tio däggdjursgrupper), 1947 års 0,756 (26 grupper); ¾ är en
   avrundning som Kleiber rekommenderar 1947, delvis för att den är lättare att
   räkna (`kleiber-1947`, s. 528, 534, 538). Nivån 70 kcal per kg^¾ och dygn
   står i 1947 års sammanfattning.
4. **Rad 213–217 och 22–25, Kleibers lag utan förbehåll.** I modellens
   storleksfönster (0,05–5 kg) pekar de stora sammanställningarna på ⅔ snarare
   än ¾: 0,668 för 357 arter under 10 kg (`dodds-2001`, förtryckets s. 2),
   0,69 för 619 arter och 0,68 efter korrektion (`white-2003`, s. 4047–4048).
   Sambandet är krökt (Kolokotrones 2010, sammanfattning) och exponenten
   varierar systematiskt mellan grupper (`glazier-2022`).
5. **Rad 217–219, "A free-living mammal spends two to three times its basal
   rate".** Fältmetabolismen skalar grundare än basalen: 0,64 (`hudson-2013`,
   s. 1009) och 0,647 (`speakman-2010`) mot 0,73 för basalen i samma slags
   material (`fristoe-2015`, s. 15935). Kvoten är alltså inte en konstant utan
   sjunker med storleken.
6. **Rad 221–224, "about 10.7 joules per kilogram and metre for a one-kilo
   animal, falling as mass to the power −0.3".** Taylors egen exponent är
   −0,316, och 10,7·M^−0,316 är bara lutningen mot farten. Ekvationen har också
   ett fartoberoende led, 6,03·M^−0,303 W/kg (`taylor-1982`, sammanfattningen).
   Den verkliga kostnaden per meter vid gångfart är därför högre än 10,7; vid
   0,5 m/s ungefär det dubbla [egen räkning]. Materialet omfattar fåglar och
   däggdjur, 62 arter. Förnamnet "Richard" står inte i någon läst källa
   (posten har C. R. Taylor).
7. **Rad 232–234, "loses heat through its surface, which grows as mass to the
   two-thirds".** Uppmätt minsta värmeledning hos däggdjur går som M^0,56 (fåglar
   0,51), alltså grundare än ytan (`fristoe-2015`, fig. 2, s. 15935).
   Slutsatsen att stora djur tål kyla bättre står kvar och blir starkare.
   Samma sak gäller modellens K ∝ M^⅔.
8. **Rad 86–88, "a dormouse, or a songbird before migration, 50–60".** Den
   lästa källan ger omkring 55 % för en vadare (myrspov) och kallar det bland
   de högsta fettlaster som uppmätts hos fåglar (`piersma-1998`,
   sammanfattningen). 50–60 % som ett vanligt tal för sångfåglar är inte
   belagt.
9. **Rad 192–193, "a fermentation rate calibrated to rabbits"** (underlagets
   15–25 % för kanin och modellens 22 % vid 1 kg, 26 % vid 2 kg). Uppmätt
   cellväggssmältbarhet hos kanin på moget timotejhö är 7–11 % (`uden-1982`,
   tabell 2, s. 268). Nötets 51–52 % stämmer med underlagets 50–60 %.
10. **Rad 273–275, "when the fat is gone protein is broken down fast".** Fas 3
    börjar när omkring 80 % av det ursprungliga fettet är förbrukat, alltså
    med en femtedel kvar (`bertile-2016`, s. 2). Det stöder i gengäld rad
    275–276 (död med fett kvar) bättre än en ren taktgräns gör.
11. **Rad 275–276 och 283–284, fettets takt.** Den enda lästa källan ger en
    gräns proportionell mot fettmassan (290 kJ per kg fett och dygn hos
    människa; `alpert-2005`). Modellens gräns är proportionell mot basalen
    (två gånger) och oberoende av hur mycket fett som finns.
12. **Rad 312, "Gestation lengthens with body size, roughly as mass to the
    power 0.25"** (och rad 323–324, där modellen får 0,25). Inom ordningarna
    är lutningen 0,04–0,13, och flera ordningar saknar samband (`danis-2024`,
    tabell 1, s. 4; s. 2–3). M^¼ är den klassiska allmänna tidsskalan
    (`lindstedt-1981`), inte ett mätt tal för dräktigheten i de lästa
    källorna.
13. **Rad 313–314, "two to four times the basal rate at its peak".** För
    Swiss-möss är intaget 4,2 gånger och mjölken 2,1 gånger viloomsättningen,
    räknat mot den diande honans egen, förhöjda viloomsättning (`zhao-2016`,
    s. 5; egen räkning). Mot basalen hos en hona som inte diar blir
    multipeln högre. Taket för uthållig omsättning anges till omkring sju
    gånger vilan (Hammond och Diamond 1997, sammanfattning).
14. **Rad 315–317, "weaned at 20–40 per cent of adult weight".** Den lästa
    källan ger fyra gånger födelsevikten, och gäller stora däggdjur
    (`lee-1991`, sammanfattningen). Att tröskeln är en vikt och inte en tid
    stöds; talet 20–40 % av vuxenvikten för smådäggdjur är inte belagt.
15. **Rad 354–356, "lifespan grows roughly as mass to the power 0.2–0.25 …
    so a kilogram of tissue spends about the same energy in a lifetime"** (och
    rad 382–383, modellens M^0,25). Största livslängd hos 856 däggdjursarter
    går som M^0,153 (`demagalhaes-2007`, s. 6); spannet i litteraturen är
    0,15–0,3 (`speakman-2005`). Konstant livstidsförbrukning gäller bara
    räknat på viloomsättning; med daglig omsättning förbrukar vävnad i små djur
    mer, och basalmetabolismens residual förklarar inte livslängden
    (`speakman-2005`; `demagalhaes-2007`, s. 1).
16. **Rad 356–358, "Wild animals rarely die of old age".** Hållbart som
    Williams skrev det 1957 (s. 398, 404), men Nussey m.fl. visar senescens i
    det vilda hos 175 arter och kallar den äldre föreställningen ett
    felslut (`nussey-2013`). Meningens andra halva (åldern gör dem sämre på att
    undgå svält och rovdjur) är den som källorna stöder; tandslitaget hos
    hjortdjur är ett mätt exempel (`chirichella-2021`; `carranza-2004`).
17. **Rad 358–359 och 369–370, omsättningen "10–25 per cent of basal" och
    modellens 11 %.** Proteinsyntesen tar 18–22 % av standardmetabolismen
    enligt den enda lästa källan (`rolfe-1997`; egen räkning ur
    sammanfattningens tal). Modellens 11 % ligger under det.
18. **Rad 97–99, askandelen som gen** (0,05–0,85 enligt underlaget). I den
    fettfria torrsubstansen hos 251 nötkreatur är askan 19,7 ± 1,7 %
    (`reid-1955`, tabell 4, s. 1352): i naturen nästan en konstant.
19. **Rad 263, "surplus heat is shed freely".** Värmeavgivningen är enligt
    `speakman-2010` den gräns som sätter taket för omsättningen, och möss som
    diar i värme äter 38 % mindre och ger 43 % mindre mjölkenergi
    (`zhao-2016`, s. 2, 5). Friheten är alltså inte liten för digivningen.
20. **Rad 277–278, "in the classic form of Ludwig von Bertalanffy".** Stöds,
    med två tillägg: vändpunkten ligger vid omkring en tredjedel av slutvikten,
    och formen gäller däggdjur "with certain restrictions"
    (`bertalanffy-1957`, s. 225).
21. **Rad 278–279, "building tissue costs more than its material"**, mot
    modellens 3,99 MJ per kg torrt. Källans medel är en syntesenergi på en
    tredjedel av innehållet, omkring 8 MJ per kg torrt, med spann 1–9 för
    kvoten (`hou-2008`; egen räkning).
22. **Rad 343, "the actuary Benjamin Gompertz".** Yrket står inte i uppsatsen
    (titelsidan har "Esq. F. R. S."). Inte belagt här.
23. **Rad 209–210, "a Swiss animal scientist working in California".**
    Kalifornien och ämnet (Animal Husbandry, Davis) står i `kleiber-1947`
    s. 511. "Swiss" står inte i någon läst källa.

## Påståenden jag inte lyckades belägga

- Glykogenets vatten (3 g per g), fettvävens 85 % lipid, energitätheterna 17
  och 38 MJ/kg, och "a ninth" (rad 81–86). Olsson och Saltin 1970 har en
  sammanfattning i OpenAlex som jag inte läste; ingen post.
- Fett hos gnagare (5–15 %), jordekorre (40 %), sjusovare (rad 86–88).
- Att glykogenet tar slut "within hours" (rad 273).
- Metan- och värmeförlusten vid jäsning och att ligninet passerar (rad
  125–128).
- Proteinomsättningens takt 2–3 % per dygn (rad 358–359).
- Avvänjning vid 20–40 % av vuxenvikten hos smådäggdjur (rad 315–317).
- Mjölkens verkningsgrad 0,6–0,7 (underlaget; "ARC").
- Inlagringskostnaderna 24, 13 och 1 MJ per kg (underlaget).
- Herreid och Kessels allometri för värmeledningen, som modellens K jämförs
  med (rad 262).
- "Swiss" om Kleiber, "actuary" om Gompertz, förnamnen Richard (Taylor),
  Norman (Heglund), Theodore (Garland), Thomas (Kirkwood; förnamnet står i
  Newcastle-arkivets post men inte i artikelns Crossref-post).
- Kvävets minimikrav i fodret (ämne 3): ingen källa läst.
- Fettreservens skalning med massan (Lindstedt och Boyce 1985; Calder 1984):
  inte åtkomliga.

## Belagda mot Crossref men utan post

Kontrollerade 6 december 2026 mot api.crossref.org; inte lästa utöver vad som
sägs.

| arbete | DOI | läge |
|---|---|---|
| Kolokotrones, Savage, Deeds, Fontana 2010, Curvature in metabolic scaling, Nature 464: 753–756 | 10.1038/nature08920 | sammanfattningen läst (PubMed) |
| Savage m.fl. 2004, The predominance of quarter-power scaling in biology, Funct. Ecol. 18: 257–282 | 10.1111/j.0269-8463.2004.00856.x | olästa |
| Glazier 2005, Beyond the '3/4-power law', Biol. Rev. 80: 611–662 | 10.1017/S1464793105006834 | oläst |
| Nagy 1987, Field Metabolic Rate and Food Requirement Scaling in Mammals and Birds, Ecol. Monogr. 57: 111–128 | 10.2307/1942620 | oläst |
| Hammond, Diamond 1997, Maximal sustained energy budgets in humans and animals, Nature 386: 457–462 | 10.1038/386457a0 | sammanfattningen läst (PubMed) |
| Moulton 1923, Age and chemical development in mammals, J. Biol. Chem. 57: 79–97 | 10.1016/S0021-9258(18)85527-2 | oläst (spärrad) |
| Pace, Rathbun 1945, Studies on body composition [III], J. Biol. Chem. 158: 685–691 | 10.1016/S0021-9258(19)51345-X | oläst (spärrad) |
| Wang m.fl. 1999, Hydration of fat-free body mass, Am. J. Clin. Nutr. 69: 833–841 | 10.1093/ajcn/69.5.833 | oläst (spärrad) |
| Olsson, Saltin 1970, Variation in Total Body Water with Muscle Glycogen Changes in Man, Acta Physiol. Scand. 80: 11–18 | 10.1111/j.1748-1716.1970.tb04764.x | oläst |
| Lindstedt, Boyce 1985, Seasonality, Fasting Endurance, and Body Size in Mammals, Am. Nat. 125: 873–878 | 10.1086/284385 | oläst |
| Illius, Gordon 1992, Modelling the nutritional ecology of ungulate herbivores, Oecologia 89: 428–434 | 10.1007/BF00317422 | oläst (betalvägg) |
| Hofmann 1989, Evolutionary steps of ecophysiological adaptation and diversification of ruminants, Oecologia 78: 443–457 | 10.1007/BF00378733 | oläst (betalvägg) |
| Jarman 1974, The Social Organisation of Antelope in Relation To Their Ecology, Behaviour 48: 215–267 | 10.1163/156853974X00345 | oläst |
| Clauss m.fl. 2007, A case of non-scaling in mammalian physiology?, Comp. Biochem. Physiol. A 148: 249–265 | 10.1016/j.cbpa.2007.05.024 | oläst (Zürich-arkivet spärrat) |
| Stevens, Hume 1998, Contributions of Microbes in Vertebrate Gastrointestinal Tract …, Physiol. Rev. 78: 393–427 | 10.1152/physrev.1998.78.2.393 | oläst |
| Schmidt-Nielsen 1972, Locomotion: Energy Cost of Swimming, Flying, and Running, Science 177: 222–228 | 10.1126/science.177.4045.222 | oläst |
| Herreid, Kessel 1967, Thermal conductance in birds and mammals, Comp. Biochem. Physiol. 21: 405–414 | 10.1016/0010-406X(67)90802-X | oläst |
| Cahill 1970, Starvation in Man, N. Engl. J. Med. 282: 668–675 | 10.1056/NEJM197003192821209 | oläst |
| Cahill 2006, Fuel Metabolism in Starvation, Annu. Rev. Nutr. 26: 1–22 | 10.1146/annurev.nutr.26.061505.111258 | sammanfattningen läst; den är självbiografisk och bär inga tal |
| McCue 2010, Starvation physiology, Comp. Biochem. Physiol. A 156: 1–18 | 10.1016/j.cbpa.2010.01.002 | sammanfattningen läst (PubMed); inga tal |
| Metcalfe, Monaghan 2001, Compensation for a bad start: grow now, pay later?, Trends Ecol. Evol. 16: 254–260 | 10.1016/S0169-5347(01)02124-3 | oläst |
| West, Brown, Enquist 2001, A general model for ontogenetic growth, Nature 413: 628–631 | 10.1038/35098076 | oläst |
| Zullinger m.fl. 1984, Fitting Sigmoidal Equations to Mammalian Growth Curves, J. Mammal. 65: 607–636 | 10.2307/1380844 | oläst |
| Gittleman, Thompson 1988, Energy Allocation in Mammalian Reproduction, Am. Zool. 28: 863–875 | 10.1093/icb/28.3.863 | sammanfattningen läst; inga tal (Smithsonians arkiv låg nere) |
| Speakman 2008, The physiological costs of reproduction in small mammals, Phil. Trans. R. Soc. B 363: 375–398 | 10.1098/rstb.2007.2145 | sammanfattningen läst; inga tal (PMC spärrad) |
| Jönsson 1997, Capital and Income Breeding as Alternative Tactics of Resource Use in Reproduction, Oikos 78: 57 (första sidan) | 10.2307/3545800 | oläst |
| Skibiel m.fl. 2013, The evolution of the nutrient composition of mammalian milks, J. Anim. Ecol. 82: 1254–1264 | 10.1111/1365-2656.12095 | oläst |
| Maertens, Lebas, Szendrő 2006, Rabbit milk: a review …, World Rabbit Sci. 14 (4) | 10.4995/wrs.2006.565 | oläst (tidskriftens server svarade inte; HAL spärrad) |
| Martin, MacLarnon 1985, Gestation period, neonatal size and maternal investment in placental mammals, Nature 313: 220–223 | 10.1038/313220a0 | oläst |
| Blueweiss m.fl. 1978, Relationships between body size and some life history parameters, Oecologia 37: 257–272 | 10.1007/BF00344996 | oläst (betalvägg) |
| Clauss m.fl. 2014, Low scaling of a life history variable, Mamm. Biol. 79: 9–16 | 10.1016/j.mambio.2013.01.002 | oläst (Zürich-arkivet spärrat) |
| Millar 1977, Adaptive Features of Mammalian Reproduction, Evolution 31: 370 (första sidan) | 10.2307/2407759 | oläst |
| Hamilton 1966, The moulding of senescence by natural selection, J. Theor. Biol. 12: 12–45 | 10.1016/0022-5193(66)90184-6 | oläst |
| Loe m.fl. 2003, Decelerating and sex-dependent tooth wear in Norwegian red deer, Oecologia 135: 346–353 | 10.1007/s00442-003-1192-9 | oläst (betalvägg) |
| Skogland 1988, Tooth Wear by Food Limitation and Its Life History Consequences in Wild Reindeer, Oikos 51: 238 (första sidan) | 10.2307/3565648 | sammanfattningen läst (OpenAlex) |
| Waterlow 1984, Protein turnover with special reference to man, Q. J. Exp. Physiol. 69: 409–438 | 10.1113/expphysiol.1984.sp002829 | sammanfattningen läst; inga tal |
| Capellini, Venditti, Barton 2011, Placentation and Maternal Investment in Mammals, Am. Nat. 177: 86–98 | 10.1086/657435 | oläst (Durham-arkivet spärrat) |
| Healy m.fl. 2014, Ecology and mode-of-life explain lifespan variation in birds and mammals, Proc. R. Soc. B 281: 20140298 | 10.1098/rspb.2014.0298 | oläst |

Inte funna i Crossref och inte belagda: Medawar 1952 (*An Unsolved Problem of
Biology*), Oftedal 1984 (Symp. Zool. Soc. Lond. 51), Calder 1984 (*Size,
Function, and Life History*; finns som utlåningsexemplar i Internet Archive,
inte fritt), Van Soest 1994, von Bertalanffy 1938 (Human Biology 10; häftet
finns i Internet Archive men lästes inte).
