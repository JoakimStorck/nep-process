# B Storheter, enheter och ord — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller. Kort förklaring per ord, modellens tal där
det hjälper, och i vilka kapitel ordet bärs fram. Ordnat efter område.*

## Rum och tid

| ord | förklaring | kapitel |
|---|---|---|
| **ar** | 100 m², tio gånger tio meter. En cell är en ar; tusen celler är tio hektar (`docs/varldens-skala.md` 1) | 3, 13 |
| **cell** | världens minsta yta: en sexhörning på 100 m². Avståndet mellan två cellcentrum är 10,746 m. Fälten (vatten, näring, förna) är cellvisa; djurens plats är kontinuerlig | 3, 4 |
| **längdenhet** | 10 m; höjd, vattendjup och vågrätt avstånd räknas i den | 3, 13 |
| **region** | den simulerade världen, i dag en sexhörning av celler; `oppen6` har 64², `oppen6-256` 256² (omkring 6,6 km²), 2048² vore omkring 420 km² | 3, 13 |
| **omland, rand** | landskapet utanför regionen: terräng och vatten utan liv. Randen är mynning för vattnet och spegel för det som sprids; djur invandrar ur ett randband med eget tillstånd | 3, 13, 24 |
| **torus** | den gamla världsformen, där den som går ut i öster kommer in i väster. Avvecklad i december (0323–0367) | 3, 27 |
| **tick** | modellens tidssteg: en timme sedan 0398 (ett dygn 0250–0397). 730,5 tick per månad | 3, 23 |
| **månad** | modellens tidsenhet, 30,436875 dygn (365,2425/12) | 3 |
| **takt (kadens)** | hur ofta ett förlopp räknas: djurens snabba funktioner varje timme, florans tillväxt en gång i veckan (förval sedan 0288), geologin per månad. Ett förlopp räknas i den takt dess tidskonstant kräver | 3, 4 |
| **tidsstegsinvarians** | att utfallet inte ska bero på hur kort ticken är; mätt, och inte uppfyllt överallt (varldens-skala 9) | 3, 5 |
| **slot, id** | en organisms rad i tabellen (slot) återanvänds när den dör; dess id återanvänds aldrig. Kod som följer en individ använder id | 4 |

## Att veta att det stämmer

| ord | förklaring | kapitel |
|---|---|---|
| **invariant** | något som alltid ska gälla, till exempel att näringen inte försvinner eller uppstår ur intet; prövas under körningen | 5 |
| **rökprov** | invariantsviten över 90 dygn i `oppen6` (2 160 tick), körs före varje commit | 5, 27 |
| **bitprov, bitidentisk bana** | samma frö körs på den gamla och den nya koden; utskrifterna ska vara lika till sista biten. Kravet för ändringar som inte ska ändra dynamiken | 5, 27 |
| **frö (slumptalsfrö)** | talet som startar slumpgeneratorn; samma frö ger samma körning. Inte att förväxla med plantans frö | 5 |
| **transient** | det förlopp en körning går igenom innan den nått sin jämvikt; floran ställer in sig på 75–140 år | 5 |
| **jämviktsstart** | körningen börjar ur en skattning av jämvikten per cell i stället för i en överfull värld (0272) | 5, 19 |
| **statusorden** | *Byggt*, *Mätt*, *Beslutat*, *Förslag*, *Falsifierat*: varje avsnitt i grunddokumenten bär ett | 6, 27 |
| **kalibrerad konstant** | ett tal som satts mot modellens eget beteende och inte härletts eller hämtats ur en källa; märks i koden med vad det kalibrerades mot | 6 |
| **heuristik** | en regel utan mekanism och utan källa; projektets första princip är mekanism före heuristik | 6, 27 |
| **milstolpe** | en utvärdering som försök, omkring 150 år, med rapport (M0–M4) | 27 |

## Landskap, klimat och vatten

| ord | förklaring | kapitel |
|---|---|---|
| **hypsografisk kurva** | fördelningen av jordytans höjder, från djuphavet till bergen; planetens skorpa avbildas på jordens (0330) | 13 |
| **Hurstexponent, spektrum** | mått på hur ojämnheten i ett landskap växer med skalan; terrängen har H omkring 0,64–0,65 | 13 |
| **lapse rate** | temperaturens fall med höjden, omkring 6,5 °C per km | 14 |
| **PAR** | fotosyntetiskt aktiv strålning, ljuset 400–700 nm som växterna kan använda; MJ per m² och dygn | 14, 17 |
| **solskenskvot** | andelen av den möjliga soltiden som solen faktiskt skiner; ur CRU-data per månad | 14 |
| **CRU** | ett globalt klimatdataset med månadsmedel, som modellens klimat anpassas mot | 14 |
| **ET₀** | referensavdunstning: hur mycket vatten luften "vill" ha från en välvattnad gräsyta, mm per dygn; ur FAO-56 Penman–Monteith (0278) | 14, 15 |
| **mm (vatten)** | en millimeter vatten är en liter per m²; markvatten och nederbörd räknas så sedan 0275 | 15 |
| **TAW** | totalt tillgängligt vatten i rotzonen; 150 mm i modellen (FAO-56) | 15 |
| **transpiration, evapotranspiration** | växtens avdunstning genom bladen; summan med markens avdunstning | 15 |
| **vattnets pris** | hur många kg vatten en planta förbrukar per kg torrsubstans; omkring 200 i modellen, 180–300 enligt FAO | 15, 17 |
| **fåra, sjö, hav** | vattnets former i en cell: rinnande, stående i en sänka, under havsnivån | 15 |

## Näringen

| ord | förklaring | kapitel |
|---|---|---|
| **torrsubstans (TS)** | massan utan vatten. All växtmassa i modellen och djurens kemi räknas i torrsubstans; den våta massan härleds | 17, 20 |
| **g/m²·år** | produktion per yta och år, gram torrsubstans; modellens flora producerar omkring 140–240, varav ovan jord omkring 50–100; en fuktig tempererad gräsmark mer | 17, 19 |
| **C:N** | kvoten mellan kol och kväve i en vävnad; blad omkring 30, ved omkring 500 i modellens tabell; ju lägre, desto mer näring per kilo | 16, 20 |
| **förna (detritus)** | dött växtmaterial på och i marken, som bryts ned och frigör näring | 16 |
| **kadaver** | döda djur, en egen pool per cell | 16, 24 |
| **humus** | långsamt organiskt förråd i jorden, omsatt på år till sekler; inte byggt i modellen | 16, 26 |
| **mineralisering** | nedbrytningens frigörande av näring i form växterna kan ta upp | 16 |
| **kvävefixering, nedfall** | kväve som tas ur luften av bakterier eller faller med regnet; modellens tillförsel sedan 0269 | 16 |

## Plantan

| ord | förklaring | kapitel |
|---|---|---|
| **GPP, NPP** | bruttoprimärproduktion: allt kol växterna binder; nettoprimärproduktion: det som blir kvar efter växternas egen andning | 17 |
| **ljusutnyttjande (ε)** | gram torrsubstans per MJ absorberad PAR; 2,4 i modellen (Ruimy m.fl. 1995) | 17 |
| **bladarealindex (LAI, Λ)** | m² blad per m² mark. Modellens flora har omkring 0,4–0,5; en sluten gräsmark flera gånger mer | 17, 25 |
| **utsläckningskoefficient (k), Beer–Lambert** | hur snabbt ljuset avtar genom bladen; täckningen är 1 − e^(−kΛ), k ≈ 0,5 | 17, 25 |
| **kompensationspunkt** | den ljusnivå där ett blad tjänar lika mycket som det kostar; 3,7 % av fullt ljus över ett dygn | 17, 18 |
| **SLA, LMA** | specifik bladarea: m² blad per kg blad; 20 m²/kg i modellen (Wright m.fl. 2004, spannet 5–50). LMA är det omvända | 17, 18 |
| **strukturandel (s)** | andelen av plantans massa som är stöd (ved, nerver) i stället för blad; följer av skottets höjd sedan 0344 | 18 |
| **skott** | stjälk med blad av plantans ärvda höjd; en planta är ett antal skott | 18, 25 |
| **Greenhills kritiska höjd** | den högsta en pelare kan bli innan den knäcks under sin egen vikt; grunden för höjden ur stjälkens mekanik | 18 |
| **B_K** | florans massaskala, 11 kg | 19 |
| **etablering** | att ett frö som landat blir en planta som bär sig | 19 |
| **kolförråd** | plantans förråd mellan inkomsten (ljuset) och tillväxten (0385) | 17 |

## Djuret

| ord | förklaring | kapitel |
|---|---|---|
| **allometri** | hur en egenskap skalar med kroppens massa, ofta som en potens M^b | 20, 21 |
| **kg^0,75, Kleibers lag** | basalomsättningen växer som massan upphöjd till tre fjärdedelar; i modellen 3,4 W per kg^0,75 | 20 |
| **våt massa, mager massa, reserv** | hela kroppen med vatten; kroppen utan fett; fettet som buffert | 20, 21 |
| **askandel** | djurens strukturandel: den icke omsättbara delen av den magra torrsubstansen | 20 |
| **smältbarhet** | andelen av födan som tarmen kan ta upp; blad omkring 0,6–0,7, ved mycket mindre | 20 |
| **uppehållstid (τ)** | hur länge födan stannar i tarmen; 22,8 · M^0,297 timmar (Müller m.fl. 2013) | 20 |
| **travfart** | 1,09 · M^0,222 m/s (Heglund & Taylor 1988) | 21 |
| **förlaga** | den ritade mallen för djurets kropp, som bilden fyller med modellens mått | 21, 25 |
| **locus, drag, fenotyp** | ett ärftligt tal i arvsmassan; dess uttryck i kroppen | 24 |
| **synvidd, sektorer** | hur långt djuret ser och de riktningar det delar synfältet i | 22 |
| **behovstrappan** | ordningen mellan djurets anspråk, från nödläge till vardag: flykt, svält, nedkylning, jakt, parning, och sist födosök, termoreglering och flock (`docs/synens-axlar.md` 8) | 22 |
| **tvåprocessmodellen** | sömnen styrs av ett sömntryck som byggs upp i vaken tid och av dygnsrytmen (Borbély 1982) | 23 |
| **scramble, contest** | två former av konkurrens: alla får lika lite, eller några vinner och andra förlorar | 24, 26 |
| **boom och krasch** | populationen växer snabbt och kollapsar när födan är slut | 24, 26 |

## Bilden

| ord | förklaring | kapitel |
|---|---|---|
| **albedo** | andelen av det inkommande ljuset som en yta kastar tillbaka, över alla riktningar | 25 |
| **reflektans, BRDF** | samma sak för en viss riktning; BRDF beskriver hur reflektansen beror på sol- och siktvinkel | 25 |
| **hotspot** | den ljusa fläck kring betraktarens egen skugga där skuggorna göms bakom det som kastar dem | 25 |
| **sikt (V), Koschmieder** | det avstånd där kontrasten mot himlen sjunkit till 2 %; V = 3,912/σ. 30 km i bilden | 25 |
| **konvention** | något som ritas utan att modellen har en storhet för det, och som därför skrivs ut | 25 |

## Att observera i boken

- **"Frö"** har två betydelser (slumptal och plantans frö); välj ett annat
  ord för det ena i löptexten, t.ex. "slumpfrö".
- **"Takt"** används i dokumenten både om kadens och om fart per tid; i
  boken bör det reserveras för kadensen.
- **"Användaren"** är dokumentens ord för projektets ägare (se kap. 28).
- **Enheterna i koden** är längdenheter (10 m) och månader; boken bör räkna
  om till meter, dygn och år.
