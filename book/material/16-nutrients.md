# 16 Näringen — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Varifrån kommer det kväve som bygger växter och djur, hur många varv går det
genom de levande innan det försvinner, och vart försvinner det? Läsaren ska
förstå att ett ekosystem lever på sin egen återvinning, att tillförseln
utifrån är liten men avgör nivån, och att vatten bara flyttar näring nedför —
det är bara djuren som bär den uppför.

*Allmänt:* modellens "näring" är i praktiken **kväve** (`world.py`,
kommentaren till `kvave_ur_luften`; `docs/geologin-och-vattnet.md` 7.9). Det
finns ett enda näringsämne; fosfor och baskatjoner saknas. Näringen ligger i
fyra slags förråd: löst i marken (`World.nutrient`, kg per cell), i levande
växter och djur, i förnan (`detritus`, `detritus_n`) och i kadaver (`carcass`,
`carcass_n`). Näringsbalansen är en hård invariant inom 10⁻⁹
(`docs/varldens-skala.md` 6.3). Kretsloppet i ett schema
(`docs/geologin-och-vattnet.md` 5, *Byggt*):

```
vittring + kväve ur luften -> löst -> växter -> förna -> nedbrytning -> löst
                               |  urlakning nedströms   |  förnan följer vattnet
                               v                        v
                          hav / rand (förlust)     hav / rand (förlust)
```

## 16.1 Berget vittrar

**I naturen.** Berggrunden bryts ned fysiskt (frost, rötter, temperaturväxling)
och kemiskt (kolsyra och organiska syror löser mineralen), och därvid frigörs
fosfor, kalium, kalcium, magnesium och spårämnen [allmän kunskap — källa
behövs]. Vittringen och jordbildningen är samma process: Heimsath m.fl. (1997)
mätte att jord bildas ur berget i en takt som avtar exponentiellt med jordens
djup, "jordproduktionsfunktionen" (`heimsath-1997`, **ingen åtkomst**; formen
och storleksordningarna, P₀ 0,05–0,5 mm/år och h₀ omkring 0,5 m, står i
`docs/geologin-och-vattnet.md` 7.2). Kväve vittrar däremot nästan inte: det
kommer ur luften (16.2) [att berggrund ändå kan bidra med kväve lokalt är
allmän kunskap — källa behövs]. Gamla, djupt vittrade jordar blir därför fattiga
på fosfor medan kvävet byggs upp; unga jordar på färskt berg är rika på
mineralnäring [allmän kunskap — källa behövs, klassiskt Walker & Syers 1976].

**I modellen.** *Byggt* (`World.nutrient_input_pass`, `World._build_weathering`).
Vittringen är en tillförsel av löst näring per cell och tid:
`nutrient_input · bördighet · w`, där vikten `w = max(lutning, 0,001)^0,5`
normeras till medelvärdet ett över land och är noll i havet. Brant mark vittrar
mer, med tanken att färsk berggrund exponeras där materialet rör sig. Berget är
outtömligt och ligger direkt under ytan. `nutrient_input` = 4,6·10⁻⁵ kg per
cell och månad är **kalibrerad** mot jämvikten i en tidig körning (p201), och
`bordighet` = 4 i alla gällande scenarier är en multiplikator utan härledning
(`docs/scenariers-anatomi.md` 6: "bördighet 4,0 härledd: nej").

*Mätt:* vittringen ger omkring 0,027 g N per m² och år (geologin 7.9), en
tiondel av kvävet ur luften. Mineraliseringen ur förnan var fjorton gånger
vittringen före 0269, och vittringens rumsliga mönster drunknade: biomassan
mot vittringen ρ ≈ −0,1 (geologin 5, *Mätt* 118b2e4).

**Förankring.** Ingen. Exponenten 0,5 "är satt, inte härledd" (geologin 5).

**Friheter.**
- Vittringen är fel källa för kväve, och dokumentet säger det själv (7.4:
  "vilket ämne modellens näring föreställer" är öppet). Den står kvar som en
  liten tillförsel med rumslig struktur.
- Ingen jord: inget jorddjup, ingen textur, ingen moderbergart. Platsen
  "äger ingenting" som beståndet inte ändrar (geologin 6).
- Bördigheten är ett scenarioval.

**Vägval.** Markmodellen i geologin 7 föreslog att vittringen skulle bli
jordbildningen, `P(h) · ρ_berg · c_näring`, så att tunn jord blir färsk och
näringsrik men torr och djup jord fuktig men utlakad. Mätningen offline (7.8,
*Mätt* 28 november) fällde formen på den här terrängen: krökningen byter tecken
varannan cell, så jorddjupet blir finkornigare än fröspridningen, och halva
landet saknar jämvikt. Det öppna valet ligger i TODO P7.

> **Formler för referens.**
> Modellens vittring: `V = nutrient_input · bördighet · max(S, 10⁻³)^0,5 / ⟨·⟩_land`.
> Heimsaths jordproduktion (förslag, inte byggt): `P(h) = P₀ · e^(−h/h₀)`.

## 16.2 Kvävet ur luften

**I naturen.** Luften är 78 % kväve, men som N₂ med en trippelbindning som
nästan inga organismer kan bryta [allmän kunskap — källa behövs]. Två
naturliga processer gör kvävet tillgängligt (Galloway m.fl. 2004,
`galloway-2004`; Cleveland m.fl. 1999, `cleveland-1999`, inledningen):

- **Blixten** bildar kväveoxider som regnar ned inom dagar, 3–10 Tg N per år
  globalt, mest över tropiska kontinenter (`galloway-2004`, avsnittet om
  blixten).
- **Biologisk fixering** av bakterier och cyanobakterier med enzymet
  nitrogenas, fritt levande i marken eller i symbios med växter (baljväxternas
  rotknölar). Cleveland m.fl. sammanställde över hundra mätningar: naturliga
  ekosystem fixerar 100–290 Tg N per år, bästa skattning 195
  (sammanfattningen). I tempererad gräsmark är fixeringen 0,23–0,31 g N per m²
  och år, mest icke-symbiotisk (omkring 0,22), medan baljväxterna bara bidrar
  med 0,02–0,09 (tabell 5b och s. 632, enligt geologin 7.9). Fixeringen följer
  ekosystemets avdunstning: ungefär `0,234 · ET − 0,17` kg N per hektar och år
  med ET i cm (figur 1, s. 639, R² 0,63, avläst).

**Nedfallet** var förindustriellt 50–100 mg N per m² och år i avlägsna
landområden, några hundra nära befolkade områden 1860; i början av 1990-talet
fick stora delar av Europa, Nordamerika och Asien över 750 (`galloway-2004`,
enligt `refs/README.md` s. 172–173). En verklig gräsmarksjord har i medel 3,9
g kväve per kg jord och C:N 12,4, och den grova mineraliseringen är omkring en
procent av markens kväve per dygn, varav omkring tre fjärdedelar genast tas
upp igen av mikroberna (Booth m.fl. 2005, `booth-2005`, s. 147, tabell 3,
enligt geologin 7.9).

**I modellen.** *Byggt* (0269). `kvave_ur_luften` = 0,3 g N per m² och år läggs
som löst näring jämnt på varje cell som inte är hav, i varje världspass. Talet
är summans nedre del: fixeringen 0,23–0,31 (Cleveland) plus nedfallet
0,05–0,10 (Galloway). Startförrådet skalas med `Scenario.jamviktsfaktor`, den
totala tillförseln delad med vittringen (11,9 för det gamla `f6-256`), under
antagandet att jämvikten är linjär i tillförseln.

*Mätt:*
- **Före 0269** (geologin 7.9, `runs/kvave`): tillförseln var 0,027 g/m² och år
  ur vittringen, förrådet 1,4 g/m² och upptaget 0,45 g/m² och år. Kvävets
  uppehållstid var 53 år, och en atom gick omkring **17 varv** genom växterna
  innan den lämnade systemet. En fuktig gräsmark behöver 7,6 g/m² och år bara
  ovan jord (Scurlock, `scurlock-2002`, med modellens kvävehalt), alltså 20–60
  gånger mer.
- **Efter 0269** (`runs/p269`, fem frön, 300 månader): produktionen 62 g/m² och
  år (25 före), stående massa 122 g/m² (47). Vattnet blev den nya gränsen
  (65 % av plantorna vattenbundna), och kvävet samlades löst i marken, 17 g/m²,
  som lakades ut: förlusten 3 200 kg per år, dubbelt tillförseln. En verklig mark
  håller den mineraliska poolen liten genom mikrobernas och humusens bindning.
- Med vattnet och kvävet rättade (0275–0292) är produktionen 234–237 g/m² och år
  och kvävet på land omkring 21 g/m² (0292).

**Förankring.** 0,3 g N/m²·år ur Cleveland och Galloway. Uppehållstidens
räkning (förrådet = tillförseln × uppehållstiden) förutsade 14–21 g/m², och
uppmätt landade kvävet på land på 20–21 g/m² (0269, 0292).

**Friheter.**
- Fixeringen är ett randvillkor, inte en organism: ingen växt fixerar, och
  fixeringen följer inte avdunstningen som Cleveland visar (föreslaget när
  vattnet har enheter, geologin 7.9).
- Tillförseln är jämn i tiden och rummet; nedfallet följer inte regnet.
- Ingen immobilisering: allt mineraliserat kväve är fritt tillgängligt.
- Den symbiotiska fixeringen som växtegenskap, med en kostnad i kol på
  2,5–4 g C per g N, är ett förslag vars källa ska letas fram.

**Vägval.** Användarens beslut 29 november var alternativ B i geologin 7.9:
kvävet ur luften först, humusen sedan. Räkningen visade att källan ensam kunde
ta floran större delen av vägen; humusen förlänger bara uppehållstiden.

> **Formler för referens.**
> ★ Jämvikt: `förråd = tillförsel × uppehållstid`; 0,3 g/m²·år × 53 år ≈ 16 g/m².
> Per cell och världspass: `0,3 g/m²·år · 100 m² / 1000 · Δt/12` kg.
> Clevelands samband: `BNF ≈ 0,234 · ET − 0,17` kg N ha⁻¹ år⁻¹, ET i cm/år.

## 16.3 Förnan och nedbrytarna

**I naturen.** Döda blad, rötter, avföring och kadaver bryts ned av svampar,
bakterier och markdjur, och kvävet frigörs som ammonium (mineralisering)
[allmän kunskap — källa behövs]. Takten beror på materialets kvalitet — socker
och protein går fort, lignin och cellulosa långsamt — och på klimatet. Lloyd &
Taylor (1994) visade att markandningens temperaturberoende inte följer en fast
Q10 eller en enkel Arrhenius; den effektiva aktiveringsenergin avtar med
temperaturen, så att kall mark är *mer* känslig för uppvärmning
(`lloyd-1994`, sammanfattningen, ekv. 11). Fukten har ett optimum: torr mark
saknar vatten för enzymer och substrattransport, vattenmättad mark saknar
syre (Sierra m.fl. 2015, `sierra-2015`, sammanfattningen och tabell 2).
Markens organiska material omsätts på år till decennier i ytjorden men på
1 000–10 000 år på djupet, och det som avgör beständigheten är inte molekylerna
utan ekosystemet, framför allt mineralytornas skydd: "persistence of soil
organic carbon is primarily not a molecular property, but an ecosystem
property" (Schmidt m.fl. 2011, `schmidt-2011`, s. 49–50 och figur 1). Jorden
håller mer än tre gånger så mycket kol som atmosfären eller växterna (samma
ställe).

**I modellen.** *Byggt* (0289, 0292). Förna och kadaver är glesa fält per cell
(bara celler med förna rörs) med massa, strukturandel och eget kväve.

- **Två fraktioner.** Labilt material bryts ned med full takt, strukturellt med
  0,15 av den (`DECAY_SCALE_STRUCT`). Strukturfraktionens kväve är fast,
  0,2 % (som CENTURY:s strukturpool), och den labila fraktionen bär resten.
- **Takten** är `detritus_decay · f(T) · f(W)`, med `detritus_decay` = 0,077 per
  månad vid 10 °C och fuktig mark (`World._nedbrytningens_klimat`):
  - `f(T)` är Lloyd & Taylors kurva, 1 vid 10 °C: 0,30 vid 0 °C, 0,58 vid 5,
    1,57 vid 15 och 2,30 vid 20 (KRONIKA 0292).
  - `f(W) = 4W(1 − W)` för W ≤ 0,5 och 1 därutöver, där W är markvattnets andel
    av TAW (Bauer m.fl. 2008 i Sierra tabell 2; inga fria parametrar). Dränkta
    celler räknas som blöta.
- **Kadaver** bryts ned med 0,62 per månad, åtta gånger förnans takt, utan
  klimat.
- **Det frigjorda kvävet** läggs som löst näring i cellen, utom andelen
  `nutrient_loss_frac` = 1 %, som lämnar systemet (16.5).

*Mätt (0292, `runs/p0292`, två frön, 100 år):* med klimatet går nedbrytningen
långsammare i medel — vintern är kall och sommarens mark torr — och förnan
växer från 1,4 till 2,2 kg/m². Mer kväve binds i förnan och mindre lakas ut, så
kvävet på land steg till 21,3 g/m², medan det fria kvävet och produktionen
sjönk något (264 → 234–237 g/m² och år). Mineraliseringen följer nu värmen, och
hösten och vintern får lägre produktion.

**Förankring.** Temperaturkurvan och fuktfunktionen ur källorna, utan
anpassning. Referenstakten 0,077 per månad (0,92 per år) är **okällad**, ett
tal från en tidig fas som var konstant över året. Facit för förnans mängd i
tempererad fuktig gräsmark är inte funnet (`refs/README.md` 6).

**Friheter.**
- Ingen humus: förnan är markens enda organiska förråd, med en uppehållstid på
  ett par år. Humusen och immobiliseringen är P4:s återstående steg; andelen
  som humifieras saknar källa (Parton 1987 gick inte att hämta).
- Temperaturen är luftens, inte markens.
- Kadavren saknar klimat; deras takt är vald så att ett bestånd i kollaps inte
  kan leva på sina egna döda (`world.py`).
- Strukturandelen bär både nedbrytningstakt och kvävehalt (lignin och C:N i
  ett tal); sedan 0289 har kvävet ett eget fält, men takten styrs fortfarande
  av andelen.
- Inga nedbrytare som organismer: mikroberna är en takt.

**Vägval.** Förnans kväve var implicit, massa gånger en halt, vilket gjorde det
omöjligt att låta bladen ta tillbaka kväve före förnafallet. Det fick ett eget
fält i en bitidentisk patch (0289) innan stökiometrin ändrades (0290–0291).

> **Formler för referens.**
> ★ Lloyd & Taylor (ekv. 11): `f(T) = exp[308,56 · (1/56,02 − 1/(T − 227,13))]`,
> T i kelvin, normerad till 1 vid 10 °C.
> Fukten: `f(W) = 4W(1 − W)` för W ≤ 0,5, annars 1.
> Takten: `k = 0,077 mån⁻¹ · f(T) · f(W)`; strukturfraktionen 0,15 · k.

## 16.4 Växtens och djurets kemi

**I naturen.** Levande vävnad har en bestämd kemisk sammansättning, och olika
organismer har olika. Gröna blad har i medel 1,84 % kväve av torrsubstansen,
örter 2,12 % och gräs 1,94 %, med 44 % kol (Vergutz m.fl. 2012, `vergutz-2012`,
tabell 2, s. 210). Fina rötter har 1,1 % (11,0 g/kg, C:N 43) och grövre rötter
0,65 % (Gordon & Jackson 2000, `gordon-2000`, sammanfattningen). Innan bladen
fälls tar växten tillbaka i medel 62 % av kvävet, gräsen 75 % (Vergutz, s. 211,
fig. 4); rötterna tar knappt tillbaka något, eftersom levande och döda fina
rötter har samma halt (Gordon & Jackson). Djur är mycket kväverikare: bladens
C:N är i medel 36 mot insekternas omkring 6 (Elser m.fl. 2000, `elser-2000`,
fig. 1, s. 578). Växtätare lever därför i ett kvävefattigt överflöd och måste
äta mycket för att få tillräckligt protein [allmän kunskap — källa behövs].
Protein innehåller 16 % kväve (Jones faktor 6,25) [allmän kunskap — källa
behövs].

**I modellen.** *Byggt.*

- **Växternas vävnad** (`phenotype.py`, 0290): labil vävnad 2,0 % kväve
  (`NUTRIENT_PER_KG_LABILE`, mellan örter och gräs i Vergutz), struktur 0,2 %
  (`NUTRIENT_PER_KG_STRUCT`, utan källa). Samma tal gäller åt båda hållen: det
  som frigörs vid nedbrytningen är det som kostade att bygga, så seg vävnad är
  billig i kväve men fattig på energi.
- **Återtagningen** (0291): vid bladens förnafall går 62,1 % av det labila
  kvävet till plantans reserv (`flora_kvave_atertagning`); rötternas förna
  behåller sitt kväve.
- **Djurens kropp** (0216): kvävet sitter i proteinet, 0,16 kg per kg
  (`N_PER_KG_PROTEIN`). Födans kväve går till en pool av fria aminosyror;
  överskottet deamineras och går ut som urea i cellen där djuret står, och
  tillväxt och foster kan vara kvävebegränsade. Kadavret läggs som förna med
  sitt kväve.

*Mätt (0290):* när labil vävnad gick från 3,3 % till 2,0 % kväve kostade varje
kilo 40 % mindre kväve, och produktionen steg från 209–211 till 257 g/m² och år;
floran byggde mer skott än rot. Återtagningen (0291) gav en liten ökning till
264–265.

**Förankring.** Vergutz, Gordon & Jackson och Elser.

**Friheter.**
- Rot och skott har samma kvävehalt (2,0 %), fast fina rötter har 1,1 %; att
  skilja dem är en kvarstående del av P4.
- Strukturens 0,2 % saknar källa ("ved kring 500:1").
- Ett näringsämne: ingen fosfor, ingen kvot N:P, inget mineralinnehåll. Djurens
  aska har ingen källa och lämnar modellen.
- Reservens överskott oxideras i stället för att utsöndras (0216).

**Vägval.** Kvävehalten var 1/30, motiverad som "C:N 30:1" men tillämpad på
torrsubstansen; med 44 % kol ger C:N 30 bara 1,5 %. Felet hittades i
granskningen av heuristikerna (`rapporter/2026-11-30-heuristik-granskning.md`,
H7) och rättades i 0290.

> **Formler för referens.**
> Vävnadens kväve: `N = m · [0,020 · (1 − s) + 0,002 · s]`, s strukturandelen.
> C:N ur halterna: `C:N = 0,44 / N-andel`; 2,0 % ger 22, 0,2 % ger 220.
> Djurets kväve: `0,16 · protein`.

## 16.5 Vägen till havet

**I naturen.** Ostörda landekosystem är snåla: förlusterna är små mot det
interna flödet (`world.py`, kommentaren till `nutrient_loss_frac`; [källa
behövs]). Kväve lämnar ändå marken på tre vägar: *urlakning* av nitrat och löst
organiskt kväve med vattnet som rinner genom marken, *partikulär transport* av
förna och jord med ytvattnet, och *denitrifikation*, där bakterier i syrefattig
mark gör nitrat till kvävgas som återgår till luften [allmän kunskap — källa
behövs]. Partiklar rycks med när flödet är tillräckligt starkt och sjunker när
det saktar (Hjulströms diagram) [allmän kunskap — källa behövs]; sjöar blir
därför fällor. Det som når havet lagras i sedimenten på ekologisk tid. Vatten
flyttar alltså näring bara nedför; det enda som flyttar den uppför är
organismer som äter på ett ställe och lämnar avföring eller kadaver på ett
annat [allmän kunskap — källa behövs, t.ex. litteraturen om djurens
näringstransport].

**I modellen.** *Byggt* (`hydro.leach_pass`, `hydro.sediment_pass`,
`World.transport_pass`, `World.decomposition_pass`), i världspasset efter
vattnet:

- **Urlakningen**: den andel av markvattnet som lämnar cellen som avrinning tar
  samma andel av det lösta kvävet, gånger `leach_efficiency` = 0,6 (resten
  tänkt bundet till partiklar), ett steg nedströms per dygn. Takten kommer ur
  vattnets egen budget: en brant cell med mycket avrinning lakas fort, en flack
  dalbotten långsamt, och lågland samlar det som passerat ovanför.
- **Förnan följer vattnet** med takten `0,5 per månad · min(1, lutning/0,05)`;
  strukturmaterial rör sig med en fjärdedel av den takten. Sjöar har lutningen
  noll och blir fällor utan särskild regel.
- **Diffusion** av löst näring mellan grannceller, 0,20 per månad, utan flöde
  över randen.
- **Den diffusa förlusten**: 1 % av allt mineraliserat kväve lämnar systemet
  (`nutrient_loss_frac`), en platshållare för denitrifikationen.
- **Havet är sänka**: det som når det är begravt; det som når en mynning vid
  randen lämnar regionen och bokförs.

Fyra principer är *Beslutade* (geologin 5): den interna cirkulationen är
nästan förlustfri; sänkan är rumslig (förlust är transport, inte avgift);
startförrådet ska vara ett tillstånd processerna själva ger; och lokaliteten
är motriktningen — upptag ur egen cell, exkretion där djuret står och kadaver
där det dör får inte bli globala.

*Mätt:*
- Budgeten efter 0268 (geologin 7.9, land, kg per månad): vittring 11,9,
  mineralisering 172,5, urlakning in 136,0 och ut 118,8, diffusion −5,0,
  förnans transport −24,2, växternas upptag 197,8. Förlusterna per år: förna
  till havet 82 kg, löst 38, den diffusa förlusten 22.
- Efter kvävet ur luften (0269) dominerade det lösta: 3 200 kg per år, dubbelt
  tillförseln, eftersom vattenbundna växter inte kunde ta upp kvävet.
- Med grundvattnet (0286) kommer urlakningen bara när marken varit mättad, och
  kvävet på land steg med två tredjedelar.
- Förnans transport är ett reglage mellan land och vatten: vid takten 0,5
  kostade den 16 % av näringsstocken och gjorde vattnet rikare per cell än
  landet (`world.py`, mätt vid 64 × 128). Sorteringen av fint labilt material
  mot vattnet sker inte, eftersom det labila bryts ned fortare än det
  transporteras.

**Förankring.** Urlakningens form är härledd ur vattenbudgeten; effektiviteten
0,6, sedimentets takt och referenslutning, diffusionen och den diffusa
förlusten är **kalibrerade eller valda** utan källa.

**Friheter.**
- Ingen skillnad mellan nitrat och ammonium; allt löst kväve lakas lika.
- Förnan flyttas från alla celler med lutning, inte bara från fåror; takten
  0,5 per månad vid 5 % lutning är hög mot verkliga sluttningar.
- Diffusionen av löst näring i sidled saknar fysisk motsvarighet i den
  storleken och är en kvarleva från tiden före avrinningen.
- Denitrifikationen är 1 % av mineraliseringen överallt, inte en process i
  blöt och syrefattig mark.
- Det som rinner ut ur regionen kommer aldrig tillbaka, och inget kommer in
  ovanifrån.
- Sjöarnas sediment är en fälla men inget förråd som släpper näring igen.

**Vägval.** Den diffusa förlusten var först 10 % och tömde världen på 37 år;
den sänktes till 1 % (`world.py`). Sedan urlakningen och sedimentet fick
vägar (0202) bär den bara en liten del av förlusten.

> **Formler för referens.**
> ★ Urlakningen per dygn: `andel = 0,6 · q / (markvatten + q)`, där q är
> cellens avrinning; den andelen av det lösta går ett steg nedströms.
> Förnans transport: `0,5 mån⁻¹ · min(1, S/0,05)`, struktur × 0,25.
> Balansen: `Δförråd = vittring + luft − hav − rand − 0,01 · mineralisering`.

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 16.1 | Kvävets kretslopp i modellen: förråd och flöden i kg per år, med de 17 varven | schema | geologin 7.9 (budgeten), `runs/kvave/budget_s1.json` | måste ritas |
| 16.2 | Kvävets kretslopp i naturen: fixering, blixt, nedfall, mineralisering, immobilisering, urlakning, denitrifikation | schema | `galloway-2004`, `cleveland-1999`, `booth-2005` | måste ritas |
| 16.3 | Förrådet = tillförsel × uppehållstid: förutsägelsen 14–21 g/m² mot det uppmätta 20–21 | diagram | geologin 7.9, `runs/p269`, `runs/p0292` | går att göra |
| 16.4 | Nedbrytningens klimat: Lloyd & Taylors f(T) mot en fast Q10, och fuktfunktionen f(W) | diagram | `World._nedbrytningens_klimat`; ekvationerna | går att göra |
| 16.5 | Mineraliseringen över året före och efter 0292 | diagram | `runs/p0292/world_s*.jsonl`, `budget_s*.jsonl` | går att göra |
| 16.6 | Stökiometri: C:N i blad, rötter, förna, jord, insekter och däggdjur | diagram | `vergutz-2012`, `gordon-2000`, `elser-2000`, `booth-2005` | går att göra |
| 16.7 | Var kvävet ligger i en region: löst, förna, flora, med sjöarna som fällor | bild | världens fält `nutrient`, `detritus_n` ur en körning (`platsbild.py`-underlaget eller `viewframe.py`) | går att göra |
| 16.8 | Vägen till havet: urlakningens och förnans flöde nedströms längs fårorna | bild | `hydro.leach_pass`, `sediment_pass` med sondens ackumulatorer | går att göra |
| 16.9 | Djuren som motriktning: exkretion och kadaver uppför, mot vattnets flöde nedför | schema | geologin 5, princip 4 | måste ritas |

## Ännu inte i modellen

- Humus och mikrobernas immobilisering (P4, källa för humifieringen saknas).
- Jordens djup, textur och moderbergart; vittringen ur jordbildningen
  (geologin 7.2–7.8, *Förslag*, krav (b) föll).
- Fosfor och andra mineralnäringsämnen; en andra näringsaxel.
- Kvävefixerande växter som strategi, med fixeringens kolkostnad.
- Fixeringen fördelad efter avdunstningen (Cleveland).
- Denitrifikation som process i blöt mark; nitrat skilt från ammonium.
- Rot och skott med var sin kvävehalt; kadavrens klimat.
- Näringens konton mot omlandet (`docs/varldens-skala.md` 6.3).

## Källor i kapitlet

I refs/: `cleveland-1999`, `galloway-2004`, `booth-2005`, `schmidt-2011`,
`lloyd-1994`, `sierra-2015`, `vergutz-2012`, `gordon-2000`, `elser-2000`,
`scurlock-2002`; `heimsath-1997` (ingen åtkomst); `post-1985` och
`parton-1987` (ingen åtkomst).

Saknas men behövs: en lärobok i markbiologi och biogeokemi för vittring,
mineralisering, nitrifikation och denitrifikation; Walker & Syers (1976) om
fosforns utarmning; en källa för förnans mängd i tempererad fuktig gräsmark
(efterlyst i `refs/README.md` 6); skrymdensitet och matjordens djup (för att
räkna Booths halter till förråd per m²); fixeringens kolkostnad (Holland m.fl.
2023 föreslås i `refs/README.md`); en källa för djurens näringstransport i
landskapet.
