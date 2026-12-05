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
