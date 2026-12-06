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

---

# Fördjupning 6 december: källunderlag

# Kapitel 16 (näringen): källunderlag för fördjupningen

Sammanställt 6 december 2026. BibLaTeX-posterna står i `kap16.bib` i samma katalog (68 nya poster).

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref eller motsvarande, men ingen text är läst. [ej verifierat mot källan] = sakpåståendet är gängse uppgift eller minneskunskap som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa tal. [andra hand] = läst i en annan källa som återger den.

**Återanvända nycklar** (finns redan i `book/references.bib`, ingen ny post): `heimsath-1997`, `parton-1987`, `post-1985`, `cleveland-1999`, `galloway-2004`, `booth-2005`, `schmidt-2011`, `lloyd-1994`, `sierra-2015`, `elser-2000`, `vergutz-2012`, `gordon-2000`, `scurlock-2002`. Tre av dem saknar DOI och fulla förnamn i dag: `heimsath-1997` är 10.1038/41056 (Arjun M. Heimsath, William E. Dietrich, Kunihiko Nishiizumi, Robert C. Finkel; Nature 388(6640):358–361), `parton-1987` är 10.2136/sssaj1987.03615995005100050015x, `post-1985` är 10.1038/317613a0 (Wilfred M. Post, John Pastor, Paul J. Zinke, Alan G. Stangenberger; Nature 317(6038):613–616). Alla tre kontrollerade mot Crossref.

**Om åtkomsten.** `heimsath-1997.pdf` finns inte i `refs/` (README säger "ingen åtkomst"), och jag kom inte åt artikeln: Nature och Springer kräver en kakväxling som jag inte gick runt. Sammanfattningar för Springer- och Nature-artiklar är därför hämtade ur OpenAlex och Europe PMC där de finns. Wiley, JSTOR, Annual Reviews och ScienceDirect var stängda. Fulltexter som lästes ligger som text under `k16/pdf/` i jobbkatalogen.

---

## 1. Varför just kväve

**Minimilagen.** Den brukar tillskrivas Liebig 1840, men van der Ploeg, Böhm och Kirkham visar att Carl Sprengel (1787–1859) publicerade en artikel 1826 som vederlade humusteorin och 1828 en längre tidskriftsartikel om markkemi och växternas mineralnäring som "contained in essence the Law of the Minimum"; Liebigs böcker 1840 och 1855 återger Sprengels lära. De föreslår namnet "Sprengel–Liebig Law of the Minimum" (`vanderploeg-1999`) [läst sammanfattningen]. Tunnbilden och Sprengels egen formulering är [ej verifierat mot källan].

**Kvävet begränsar på land.** LeBauer och Treseder gick igenom 126 kvävegödslingsförsök: växternas ovanjordiska tillväxt ökade i medel 29 % (svarskvot R = 1,29, 95 % konfidensintervall 1,22–1,35). Tempererad gräsmark svarade starkast av de tempererade biomen, R = 1,53 (1,37–1,71, n = 32); tempererad skog 1,19, tropisk skog 1,60, tropisk gräsmark 1,26, våtmark 1,16, tundra 1,35; öknen ensam gav inget säkert svar (1,11; 0,80–1,55; n = 3) (`lebauer-2008`, sammanfattningen och tabell 1, s. 374) [läst i fulltext]. Vitousek m.fl.: produktionen är begränsad av kvävetillgången "over much of Earth's surface ... particularly in temperate and boreal regions" (`vitousek-1997`) [läst i fulltext]. Vitousek och Howarth 1991 är standardhänvisningen för *varför* begränsningen kan bestå (`vitousek-1991`) [bara bibliografiskt belagd].

**Men fosforn är lika viktig.** Elser m.fl. samlade 653 sötvattens-, 243 marina och 173 landförsök (s. 1136): fosforbegränsningen är lika stark i alla tre miljöerna, kväve och fosfor är *likvärdiga* på land och i sötvatten, och båda tillsammans ger ett starkt synergistiskt svar, "contrary to some prevailing paradigms" (`elser-2007`, sammanfattningen och s. 1140) [läst i fulltext]. Lärobokssatsen "kväve på land, fosfor i sjöar" håller alltså inte i den formen.

**Unga och gamla jordar.** Walker och Syers (`walker-1976`) [bara bibliografiskt belagd; innehållet i andra hand]: fosforn binds allt hårdare genom mineralogiska omvandlingar över 10³–10⁵ år, så att tropiska ekosystem som aldrig nedisats oftare tros vara fosforbegränsade (`elser-2007`, s. 1135) [läst i fulltext]. Vitousek m.fl. kallar det utarmningsdriven begränsning, som slutar i det Walker och Syers kallade ett "terminal steady state" (`vitousek-2010`) [läst sammanfattningen].

Källor: `vanderploeg-1999`, `lebauer-2008`, `vitousek-1997`, `vitousek-1991`, `elser-2007`, `walker-1976`, `vitousek-2010`.

---

## 2. Vittring

**Vad berget ger.** Att vittringen frigör fosfor, kalium, kalcium och magnesium är lärobokskunskap; jag har ingen läst källa med tal. `chapin-2011` (lärobok) är [bara bibliografiskt belagd] och `vitousek-2010` nämner bara "weathering of P-containing minerals" [läst sammanfattningen]. Påståendet står kvar som [ej verifierat mot källan].

**Jordbildningens takt.** Heimsath m.fl. (`heimsath-1997`) [läst i sammandrag i andra hand, via ideas.repec.org:s återgivning av sammanfattningen]: två oberoende metoder i norra Kalifornien, sluttningens krökning och kosmogent ¹⁰Be och ²⁶Al i berget under olika djup jord, visar att jordproduktionen avtar exponentiellt med jorddjupet, "the first empirical soil production function". Talen (ur minnet 77 m per miljon år vid noll djup och e-faldigt avtagande per omkring 43 cm) är [ej verifierat mot källan]. Montgomerys sammanställning ger storleksordningarna (`montgomery-2007`, tabell 1) [läst i fulltext]: jordproduktion median 0,017 och medel 0,036 mm/år (n = 188); geologisk erosion median 0,029 och medel 0,173 mm/år (n = 925); erosion under naturlig vegetation median 0,013 mm/år (n = 65); plöjd åker median 1,54 och medel 3,94 mm/år (n = 448). Åkern eroderar alltså en till två tiopotenser fortare än jorden bildas, och en jordmån på decimetrar till en meter går åt på "a few hundred to a few thousand years". 0,017 mm/år är 17 mm per årtusende, eller en meter på omkring 60 000 år [egen räkning].

**Berget ger också kväve.** Holloway och Dahlgren: halterna går från spår (< 200 mg N/kg) i granit till över 1 000 mg N/kg i vissa sedimentära och metasedimentära bergarter; kvävet kommer ur organiskt material i sedimenten (`holloway-2002`) [läst sammanfattningen]. Houlton m.fl.: omkring 19–31 Tg N per år frigörs ur ytnära berg, varav 11–18 Tg vittrar kemiskt på plats; det höjer den förindustriella kvävebalansen på land med 8–26 %. Sedimentära och metasedimentära bergarter, som täcker omkring 75 % av jordytan, håller omkring 500–600 mg N/kg, magmatiska ofta under 100 (s. 58); berget kan stå för över 29 % av tillförseln till boreal skog, medan stora delar av Afrika saknar kväverikt berg (`houlton-2018`, sammanfattningen, s. 58 och s. 61–62; sidorna räknade i författarkopian) [läst i fulltext]. Sammanfattningens första mening: "Historical and contemporary views assume that nitrogen enters Earth's land-surface ecosystems from the atmosphere."

**Jämförelse med modellen** [egen räkning]: 11–18 Tg mot en biologisk fixering på 58–100 Tg (samma artikel, s. 61) är 11–31 %. Modellens vittring är en tiondel av kvävet ur luften (0,03 mot 0,3 g/m²·år). Den "felaktiga källan" har alltså ungefär rätt storlek globalt.

Källor: `heimsath-1997`, `montgomery-2007`, `holloway-2002`, `houlton-2018`, `chapin-2011`.

---

## 3. Kvävet i luften

**Trippelbindningen.** Omkring 78 % av atmosfären är N₂, otillgängligt "because of the strength of the triple bond"; bara ett begränsat antal bakterier och arkéer kan omvandla det (`galloway-2004`, s. 154) [läst i fulltext]. Bindningsenergin är 0,94 MJ/mol för N₂ mot 0,50 för O₂ (`schumann-2007`, s. 3842, efter Howard och Rees 1996) [läst i fulltext].

**Blixten.** Het blixtkanal (över 30 000 K) spjälkar O₂ och N₂ till NO. Schumann och Huntrieser, efter tre decenniers forskning: 44 ± 5 blixtar per sekund globalt, 15 (2–40) × 10²⁵ molekyler NO per blixt, det vill säga 3,5 kg N, och 5 ± 3 Tg N per år (`schumann-2007`, sammanfattningen och s. 3842) [läst i fulltext]. Galloway: 3–10 Tg, använt värde 5,4 (`galloway-2004`, s. 158); Fowler: 2–10, använt 5 (`fowler-2013`, avsnitt 2b) [lästa i fulltext].

**Biologisk fixering.** Hellriegel och Wilfarth 1888: baljväxterna kan inte själva ta upp luftens kväve; markens mikroorganismer måste medverka (`hellriegel-1888`; citatet i andra hand ur `galloway-2004`, s. 154, som tar det ur Smil 2001). Nitrogenaset förbrukar 16 ATP och 8 elektroner per N₂ (`lepetit-2023`, s. 5) [läst i fulltext]; enzymet arbetar "at ambient temperature and pressure" (`hoffman-2014`, inledningen) [läst]. Kolkostnaden: knölarna kan ta över 25 % av fotosyntesprodukterna, och kostnaden varierar "from 1.4 to 12 g C per gram fixed N" med art, stadium och miljö (`lepetit-2023`, s. 3, efter `schwember-2019`) [läst i fulltext; Schwember i andra hand]. Minchin och Wittys teoretiska intervall 2,78–4,81 g C/g N och sojamodellens 4,13 (Holland m.fl. 2023) såg jag bara som sökträff: [ej verifierat mot källan]. Gutschick behandlar energetiken, men sammanfattningen har inga tal (`gutschick-1981`) [läst sammanfattningen].

**Globala tal för land, och hur de har krympt.**

| källa | metod | naturlig fixering på land, Tg N/år | märkning |
|---|---|---|---|
| `cleveland-1999` | uppskalning av fältmätningar | 195 (100–290) | läst (i `refs/`) |
| `galloway-2004`, s. 161–162 | samma data, nedräknat | 128 "naturlig värld"; 120 år 1860; 107 i dag | läst i fulltext |
| `vitousek-2013`, avsnitt 3 | kvävebalans och ¹⁵N | 58 (40–100); 44 med bergets kväve | läst i fulltext |
| `daviesbarnard-2020` | metaanalys av fältmätningar | 88 (52–130) | läst sammanfattningen |

Galloway själv: "symbiotic BNF rates for several biome types are based on one-to-few published rates" (s. 158). Vitousek: 195 sänktes till 128 "largely because any higher estimate suggested too large a contribution of BNF relative to the quantity of N cycling within ecosystems". Davies-Barnard och Friedlingstein fann "no evidence for any statistically significant relationship between BNF and evapotranspiration" eller produktion, och att fritt levande fixerare står för minst en tredjedel.

**Människan.** Haber lämnade in patentet den 13 oktober 1908. Gödselkvävet är omkring 100 Tg per år; 2008 levde 48 % av mänskligheten på Haber–Bosch-kväve; processen kräver minst 32 MJ per kg N (`erisman-2008`, s. 636–638) [läst i fulltext]. Fowler: Haber–Bosch 120, odlingens fixering 60 (50–70), förbränning 30; total fixering 413 Tg, varav 210 antropogent; marin fixering 140 ± 50 (`fowler-2013`) [läst i fulltext]. Vitousek: 187 Tg antropogent 2005, en ökning av landets fixering med 320 % (190–470 %) i stället för de 100–150 % som äldre tal gav (`vitousek-2013`). "Ungefär lika mycket som naturen" gäller alltså bara om havet räknas in; mot naturlig fixering på land (58 + 5) är människans 210 Tg drygt tre gånger större [egen räkning].

Källor: `galloway-2004`, `schumann-2007`, `fowler-2013`, `hellriegel-1888`, `lepetit-2023`, `schwember-2019`, `hoffman-2014`, `gutschick-1981`, `minchin-2005`, `cleveland-1999`, `vitousek-2013`, `daviesbarnard-2020`, `erisman-2008`, `smil-2001`.

---

## 4. Nedfallet

Utan mänsklig påverkan är nedfallet "~0.5 kg N ha⁻¹ yr⁻¹ or less", alltså högst 50 mg N/m²·år; i stora delar av världen överstiger det nu 10 kg/ha (1 g/m²), mer än en tiopotens över det naturliga (`erisman-2008`, s. 638) [läst i fulltext]. Galloways karta för 1860: 50–100 mg N/m²·år i avlägsna landområden, upp till några hundra nära befolkade områden och 5–25 över hav (s. 167); nedfall över 750 mg fanns 1860 bara i en liten del av södra Asien, i början av 1990-talet över stora delar av Nordamerika, Europa och Asien, med betydande områden över 1 000 (s. 172–173) (`galloway-2004`) [läst i fulltext]. Observera att 1860 inte är förindustriellt i strikt mening; Erismans tal är lägre.

Dentener m.fl., 23 modeller: 11 % av världens naturliga vegetation får över 1 000 mg N/m²·år, den "kritiska belastningen" (USA 20 %, Västeuropa 30 %, Östeuropa 80 %, Sydasien 60 %); 36–51 % av allt nedfall hamnar i havet (`dentener-2006`) [läst sammanfattningen]. Bobbink m.fl.: före jordbruks- och industrirevolutionerna var nedfallet "a relatively unimportant source"; 1860 dominerade naturliga processer (omkring 120 Tg mot 16 antropogena), 2005 var det antropogena omkring 210 Tg (`bobbink-2010`, s. 31) [läst i fulltext]. I samma artikel ligger effekttrösklarna för känslig vegetation på 5–10 kg N/ha·år.

**För modellen** [egen räkning]: 0,3 g/m²·år är 3 kg/ha. Summan fixering 0,23–0,31 plus nedfall 0,05–0,10 står sig mot Galloway, men mot Erisman (högst 0,05) och mot de nedräknade fixeringstalen i avsnitt 3 ligger 0,3 snarare i överkant än i nederkant.

Källor: `erisman-2008`, `galloway-2004`, `dentener-2006`, `bobbink-2010`.

---

## 5. Förna och nedbrytning

**Olsons modell.** Förnan avtar exponentiellt, andelen kvar = exp(−k·t), och vid jämvikt är förrådet tillförseln delad med k (`olson-1963`) [bara bibliografiskt belagd; formeln är gängse men ej verifierat mot källan]. Halveringstiden är 0,693/k och 95 % är borta efter 3/k [egen räkning].

**Typiska k.** Zhang m.fl., 293 k-värden ur 70 studier: från 0,006 till 4,99 per år, median 0,30 och medel 0,58; biommedel från 1,3 i regnskog till 0,18 på tundra; gräsmarken ligger i mitten (ordningen i texten är RF > SW > BF > MF > GL > SL > CF > TU, som jag läser som regnskog, sumpmark, lövskog, blandskog, gräsmark, buskmark, barrskog, tundra), och förnatypernas ordning börjar med G, troligen gräs; medelvärdena per typ står bara i figur 4, som jag inte såg (`zhang-2008`, resultatavsnittet) [läst i fulltext via sammandrag; förkortningarnas tolkning är min]. Melillo m.fl.: k 0,08–0,47 per år för sex lövträdsarter, r² = 0,89 mot kvoten lignin:kväve (`melillo-1982`) [läst sammanfattningen]. Modellens referenstakt 0,077 per månad är 0,92 per år: halveringstid nio månader, alltså i den snabba delen av spannet [egen räkning].

**Klimat eller kvalitet?** Källorna säger emot varandra. Meentemeyer: verklig avdunstning ensam förklarar 51 % av variansen, ligninet 2 %; klimatet är "several orders of magnitude more important" (`meentemeyer-1978`). Aerts: globalt är klimatet bäst, inom en klimatregion kemin (`aerts-1997`). Cornwell m.fl., 818 arter i 66 försök: artskillnaderna är "much larger than previously thought and greater than climate-driven variation" (`cornwell-2008`). Zhang: C:N och total näring förklarar 70 %. Bradford m.fl.: platsmedelvärden blåser upp klimatets roll (`bradford-2016`) [alla lästa i sammanfattning].

**Temperatur och fukt.** Q10 = 2 är en tumregel; van 't Hoff fann "roughly double or triple", och Arrhenius ekvation ger Q10 nära 2 vid aktiveringsenergi kring 50 kJ/mol mellan 0 och 30 °C men *avtagande* Q10 med stigande temperatur (`davidson-2006`, ruta 1, s. 166) [läst i fulltext]. Modellens Lloyd–Taylor-kurva ger Q10 3,3 mellan 0 och 10 °C och 2,3 mellan 10 och 20 °C [egen räkning ur kapitlets tal]. LIDET-försökens bästa modell har tre pooler och klimatet som vattenstress gånger just Lloyd och Taylors funktion (`adair-2008`) [läst sammanfattningen].

**Mineralisering mot immobilisering.** Mooshammer m.fl. fann brytpunkten vid C:N 20 (± 4,6) i substratet: däröver är mikroberna kvävebegränsade och behåller kvävet, därunder släpper de ammonium (`mooshammer-2014`, s. 3–4) [läst i fulltext]. Manzoni m.fl., 2 600 förnapåsar: den kritiska kvoten stiger med förnans egen C:N, eftersom nedbrytarna sänker sin kolverkningsgrad (`manzoni-2010`); Parton m.fl., tio år på 21 platser: nettofrisättningen styrs av förnans begynnelsehalt av kväve oavsett klimat; rötter släpper kväve linjärt nästan utan immobilisering (`parton-2007`) [lästa i sammanfattning]. Modellens levande vävnad har C:N 22, precis vid tröskeln [egen räkning].

**CENTURY.** Förnan delas i strukturell och metabolisk del efter kvoten lignin:kväve; markens organiska material i aktiv, långsam och passiv pool med omsättningstider på typiskt 2, 20 och 1 000 år för tempererad gräsmark; ligninet går direkt till den långsamma poolen; leran styr hur mycket som blir passivt (`parton-1992`, s. 283) [läst i fulltext]. Originalet `parton-1987` är [läst sammanfattningen]: 24 gräsmarksplatser, fyra platsvariabler (temperatur, fukt, textur, växternas lignin). Rothamsted-modellen har halveringstider 0,165, 2,31, 1,69, 49,5 och 1 980 år (`jenkinson-1977`) [läst sammanfattningen].

Källor: `olson-1963`, `zhang-2008`, `melillo-1982`, `meentemeyer-1978`, `aerts-1997`, `cornwell-2008`, `bradford-2016`, `davidson-2006`, `lloyd-1994`, `adair-2008`, `mooshammer-2014`, `manzoni-2010`, `parton-2007`, `parton-1992`, `parton-1987`, `jenkinson-1977`.

---

## 6. Humus och markens förråd

**Hur mycket.** Världens jordar håller 133–140 Pg kväve i den översta metern och 1 462–1 548 Pg organiskt kol; C:N går från 9,9 i torra jordar till 25,8 i torvjordar (`batjes-1996`) [läst sammanfattningen]. Fördelat på omkring 130 miljoner km² isfritt land är det ungefär 1 kg N/m² [egen räkning; landarean är mitt antagande]. Gräsmarksjord: 45,2 g C och 3,9 g N per kg, C:N 12,4 (`booth-2005`, s. 147 och fig. 8) [läst i fulltext]. Med skrymdensiteten 1,3 g/cm³ (antagen) håller bara de översta 10 cm omkring 500 g N/m² [egen räkning]. I gräsmark ligger 42 % av meterns kol i de översta 20 cm (`jobbagy-2000`) [läst sammanfattningen]. Modellens 21 g/m² är alltså en femtiondel av en verklig gräsmarks förråd, inte en tiondel.

**Uppehållstider.** Organiskt material omsätts på år till decennier nära ytan, medan radiokolåldrar på 1 000 till över 10 000 år är vanliga på djupet (`schmidt-2011`, s. 49–50). Reaktivt kväve stannar "a few decades" i landekosystem, 10²–10³ år i torvmark (`fowler-2013`, sammanfattningen) [läst i fulltext]. Det stöder modellens 53 år.

**Den moderna synen.** Schmidt m.fl.: beständigheten är en egenskap hos ekosystemet, inte hos molekylen; deras tabell 1 pekar ut just CENTURY-typens kaskad av allt mer svårnedbrutna pooler som det som bör ersättas. Lehmann och Kleber går längre: "the available evidence does not support the formation of large-molecular-size and persistent 'humic substances' in soils. Instead, soil organic matter is a continuum of progressively decomposing organic compounds"; bland tusentals arbeten om humusämnen finns inte ett som oberoende visar att det som lakas ut med lut finns i jorden (`lehmann-2015`, s. 60–61) [läst i fulltext]. En långsam pool i modellen bör därför motiveras med mineralskydd och åtkomlighet, inte med "humifiering".

Källor: `batjes-1996`, `post-1985` (ej läst), `booth-2005`, `jobbagy-2000`, `schmidt-2011`, `fowler-2013`, `lehmann-2015`.

---

## 7. Stökiometri

**Redfield.** Planktonanalyser från många platser ger i medel atomkvoterna P:N:C = 1:16:106, och oxidationen kräver 276 syreatomer; havsvattnets nitrat, fosfat och karbonat varierar i nästan samma kvoter, 1:15:105 (`redfield-1958`, s. 206–207, tabell 1) [läst i fulltext]. Redfield prövar tre förklaringar (slump, organismernas anpassning, eller att organismerna styr havets kemi) och finner att den tredje "deserves serious consideration" (s. 210–211). Poängen för kapitlet: det är livet som sätter vattnets kemi, inte tvärtom.

**Växt mot djur.** Landväxternas blad har i medel C:N 36, växtätande insekter 6,5; landets näringsvävar är byggda på "an extremely nutrient-poor autotroph base" (`elser-2000`, fig. 1–2) [läst, i `refs/`]. Sterner och Elsers bok är standardverket (`sterner-2002`) [bara bibliografiskt belagd].

**Proteinets kväve.** Faktorn 6,25 förutsätter 16 % kväve i protein. Jones faktorer från 1931, "including 6.25 as the standard, default conversion factor", hade 2008 använts i 75 år. Mariotti m.fl.: när 6,25 används oavsett livsmedel är "protein" bara kväve i en annan enhet; de livsmedelsspecifika faktorerna är "scientifically flawed"; de föreslår 5,6 som förval (`mariotti-2008`) [läst sammanfattningen]. 5,6 motsvarar 17,9 % kväve i det som faktiskt är aminosyror, och säger att en del av kvävet inte sitter i protein [egen räkning och tolkning]. Jones cirkulär är inte läst och har ingen post.

**Vad det betyder för växtätare.** White: för de flesta djur, växtätare som rovdjur, är den viktigaste begränsningen "a relative shortage of nitrogenous food for the very young"; djuren lever i "a variably inadequate environment", begränsade underifrån (`white-1978`) [läst sammanfattningen]. Mattson: bristen är relativ, inte absolut; växter saknar oorganiskt kväve, djur saknar organiskt, och växtätarna har utvecklat beteenden, kroppsbyggnad och fysiologi för att klara det (`mattson-1980`) [läst början av sammanfattningen]. Mattsons tal för växters och djurs kvävehalt är [ej verifierat mot källan].

Källor: `redfield-1958`, `elser-2000`, `sterner-2002`, `mariotti-2008`, `white-1978`, `white-1993`, `mattson-1980`.

---

## 8. Vägen till havet

**Nitratet rör sig.** Nitrat är "a mobile anion that can move through soils to streams and groundwater, pulling cations with it" (`vitousek-1997`) [läst i fulltext]. Hubbard Brook: när ett avrinningsområde kalhöggs och hölls kalt steg bäckens nitrathalt 41 gånger första året och 56 gånger det andra, och nettoförlusten blev omkring 142 kg nitratkväve per hektar och år; i orörd skog är nederbördens nitrat normalt större än bäckens (`likens-1970`) [läst sammanfattningen]. Växterna är alltså det som håller kvävet kvar.

**Hur täta är orörda system?** Hedin m.fl., 31 bäckar i gammal oförorenad skog i södra Chile: 95 % av kväveförlusten var löst *organiskt* kväve, nitratet 0,2 % och ammonium 4,8 %; den förlusten styrs inte av växternas upptag (`hedin-1995`) [läst sammanfattningen]. Vitousek och Reiners: förlusterna är störst tidigt i successionen och i system i jämvikt, där inget netto byggs upp (`vitousek-1975`) [läst sammanfattningen]. "Snåla" betyder alltså att förlusten är liten mot det inre flödet, inte att systemet håller kvar det som kommer in.

**Denitrifikationen.** Markerna står för 22 % av världens denitrifikation, kontinentalsocklarnas sediment för 44 %, havets syrefattiga zoner 14 %, sötvatten omkring 20 % och estuarier 1 %; per ytenhet är takten i mark en tiondel av den i vatten (`seitzinger-2006`) [läst sammanfattningen]. Bouwman m.fl.: markens N₂-produktion var 52 Tg år 1900 och 96 Tg år 2000, mot tillförsel på 155 och 345 Tg (`bouwman-2013`) [läst sammanfattningen], alltså en tredjedel respektive drygt en fjärdedel av tillförseln [egen räkning]. Galloway: för orörda system på lång sikt bör fixeringen balanseras av denitrifikationen; 1860 var den övre gränsen 98 av 141 Tg, 70 %; floderna för 48 Tg till kusten; fördelningen mellan lagring och denitrifikation är "arguably the largest uncertainty" i alla kvävebudgetar (`galloway-2004`, s. 171–174) [läst i fulltext]. "At the scale of large river basins, the majority of nitrogen inputs to a region probably are denitrified" (`vitousek-1997`).

**Fosforn och partiklarna.** Att fosfor binds till partiklar och följer sedimentet är [ej verifierat mot källan].

**Hjulström.** Avhandlingen om Fyrisån. Erosionskurvan har ett minimum, inte i origo utan "within the range 0.1–0.5 mm": lös finsand är lättast att erodera, medan både lera (kohesion) och grövre sand och grus kräver högre fart. Den lägsta transportfarten är omkring två tredjedelar av erosionsfarten (efter Schaffernak). Mellan kurvorna kan material bäras utan att botten eroderas (`hjulstrom-1935`, s. 297–298 med fig. 17–18 för minimet, s. 320–321 för transportfarten) [läst i fulltext; OCR-läst skanning, sidnumren ungefärliga].

Källor: `vitousek-1997`, `likens-1970`, `hedin-1995`, `vitousek-1975`, `seitzinger-2006`, `bouwman-2013`, `galloway-2004`, `hjulstrom-1935`.

---

## 9. Djur som bär näring uppför

**Laxen och björnarna.** Träd och buskar vid lekbäckar får omkring 22–24 % av bladens kväve från lax, och sitkagranen växer märkbart fortare där (`helfield-2001`) [läst sammanfattningen]. På Kenaihalvön flyttade en vuxen brunbjörnshona i medel 37,2 ± 2,9 kg laxkväve per år upp på land (23,1–56,3), 96 % i urinen, 3 % i spillningen; 15,5–17,8 % av granbarrens kväve inom 500 m från bäcken kom från lax, och björnarna hade burit 83–84 % av det (`hilderbrand-1999`) [läst sammanfattningen]. Översikterna `naiman-2002` och `gende-2002` är [bara bibliografiskt belagda].

**Sjöfåglarna.** På öar i Californiaviken ger havet, inte landväxterna, mest energi på 16 av 19 öar; leddjuren är 85–560 gånger talrikare i strandzonen och 2,2 gånger talrikare på fågelöar (`polis-1996`). Guanon höjer markens kväve och fosfor upp till sex gånger och växternas halter 1,6–2,4 gånger (`anderson-1999`) [lästa i sammanfattning]. Globalt utsöndrar sjöfåglarna 591 Gg kväve och 99 Gg fosfor per år (`otero-2018`) [läst i fulltext].

**Betesdjuren.** Serengeti: växttillgängligt kväve och natrium är klart högre i hårt betade områden, och stängselförsök visar att djuren själva höjer kvävetillgången (`mcnaughton-1997`). Yellowstone: betarna höjer markens δ¹⁵N med 0,7 ‰, vilket tyder på att de *ökar* kväveförlusten genom urin- och spillningsfläckar (`frank-1997`). Augustine och Frank: bara 2,5 % av den betade ytan var nyligen träffad av urin; ändå är marken jämnare i liten skala där det betas, och författarna drar slutsatsen att den dominerande mekanismen går "through the plant community", inte genom fläckarna (`augustine-2001`) [alla lästa i sammanfattning]. `frank-1994` är [bara bibliografiskt belagd].

**Megafaunan.** Wolf m.fl. beskriver djurens transport som diffusion; spillningen bär storleksordningar mer än kropparna, och stora djur bidrar oproportionerligt (`wolf-2013`) [läst i fulltext]. Doughty m.fl.: förmågan växer som kroppsmassan upphöjt till 1,17; landdäggdjurens förmåga har fallit från 180 000 till 16 000 km² per år, omkring 8 %; havsdäggdjurens fosforlyft från 340 (260–430) till omkring 75 miljoner kg per år; sjöfåglar och vandringsfisk bar 146 miljoner kg fosfor per år från hav till land (fisken 140, fåglarna 6,3), nu under 4 % (`doughty-2016`) [läst i fulltext]. Det är modellräkningar ur allometri och utbredningskartor, med författarnas förbehåll att "each value has many uncertainties".

**Åt andra hållet.** Vid gnuernas korsning av Marafloden drunknar i medel 6 250 djur per år, 1 100 ton; halva torrvikten är ben som tar sju år att brytas ned (`subalusky-2017`) [läst sammanfattningen]. Djuren bär alltså också näring *ned* i vattnet.

Källor: `helfield-2001`, `hilderbrand-1999`, `naiman-2002`, `gende-2002`, `polis-1996`, `anderson-1999`, `otero-2018`, `mcnaughton-1997`, `frank-1994`, `frank-1997`, `augustine-2001`, `wolf-2013`, `doughty-2016`, `subalusky-2017`.

---

## Alla nycklar

| nyckel | läge | ämne |
|---|---|---|
| `adair-2008` | läst sammanfattningen | 5 |
| `aerts-1997` | läst sammanfattningen (slutsida saknas i posten) | 5 |
| `anderson-1999` | läst sammanfattningen | 9 |
| `augustine-2001` | läst sammanfattningen | 9 |
| `batjes-1996` | läst sammanfattningen | 6 |
| `bobbink-2010` | läst i fulltext (s. 31) | 4 |
| `booth-2005` (befintlig) | läst i fulltext (s. 147) | 6 |
| `bouwman-2013` | läst sammanfattningen | 8 |
| `bradford-2016` | läst sammanfattningen | 5 |
| `chapin-2011` | ej läst | 2 |
| `cleveland-1999` (befintlig) | i `refs/`; bara delvis omläst här (tabell 5b, avsnittet om avdunstningen) | 3 |
| `cornwell-2008` | läst sammanfattningen | 5 |
| `daviesbarnard-2020` | läst sammanfattningen | 3 |
| `davidson-2006` | läst i fulltext (s. 166) | 5 |
| `dentener-2006` | läst sammanfattningen | 4 |
| `doughty-2016` | läst i fulltext (via sammandrag av PMC-sidan) | 9 |
| `elser-2000` (befintlig) | läst i fulltext | 7 |
| `elser-2007` | läst i fulltext (s. 1135–1136, 1140) | 1 |
| `erisman-2008` | läst i fulltext (s. 636–638) | 3, 4 |
| `fowler-2013` | läst i fulltext (via sammandrag av PMC-sidan) | 3, 6 |
| `frank-1994` | ej läst | 9 |
| `frank-1997` | läst sammanfattningen | 9 |
| `galloway-2004` (befintlig) | läst i fulltext (s. 154, 158, 161–162, 167, 171–174) | 3, 4, 8 |
| `gende-2002` | ej läst | 9 |
| `gutschick-1981` | läst sammanfattningen (inga tal) | 3 |
| `hedin-1995` | läst sammanfattningen | 8 |
| `heimsath-1997` (befintlig) | ej läst; sammanfattningen i andra hand | 2 |
| `helfield-2001` | läst sammanfattningen | 9 |
| `hellriegel-1888` | ej läst; citat i andra hand | 3 |
| `hilderbrand-1999` | läst sammanfattningen | 9 |
| `hjulstrom-1935` | läst i fulltext (OCR, s. 297–298, 320–321) | 8 |
| `hoffman-2014` | inledningen läst | 3 |
| `holloway-2002` | läst sammanfattningen | 2 |
| `houlton-2018` | läst i fulltext | 2 |
| `jenkinson-1977` | läst sammanfattningen | 5 |
| `jobbagy-2000` | läst sammanfattningen | 6 |
| `lebauer-2008` | läst i fulltext (tabell 1, s. 374) | 1 |
| `lehmann-2015` | läst i fulltext (s. 60–61) | 6 |
| `lepetit-2023` | läst i fulltext (s. 3, 5) | 3 |
| `likens-1970` | läst sammanfattningen | 8 |
| `lloyd-1994` (befintlig) | i `refs/`; inte omläst här | 5 |
| `manzoni-2010` | läst sammanfattningen | 5 |
| `mariotti-2008` | läst sammanfattningen | 7 |
| `mattson-1980` | läst början av sammanfattningen | 7 |
| `mcnaughton-1997` | läst sammanfattningen | 9 |
| `meentemeyer-1978` | läst sammanfattningen | 5 |
| `melillo-1982` | läst sammanfattningen | 5 |
| `minchin-2005` | ej läst | 3 |
| `montgomery-2007` | läst i fulltext (via sammandrag av PMC-sidan; tabell 1) | 2 |
| `mooshammer-2014` | läst i fulltext (s. 3–4) | 5 |
| `naiman-2002` | ej läst | 9 |
| `olson-1963` | ej läst | 5 |
| `otero-2018` | läst i fulltext | 9 |
| `parton-1987` (befintlig) | läst sammanfattningen | 5 |
| `parton-1992` | läst i fulltext (s. 283) | 5 |
| `parton-2007` | läst sammanfattningen | 5 |
| `polis-1996` | läst sammanfattningen | 9 |
| `post-1985` (befintlig) | ej läst | 6 |
| `redfield-1958` | läst i fulltext (s. 206–207, 210–211) | 7 |
| `schmidt-2011` (befintlig) | läst i fulltext (s. 49–50, tabell 1) | 6 |
| `schumann-2007` | läst i fulltext (sammanfattningen, s. 3842) | 3 |
| `schwember-2019` | läst sammanfattningen; talet i andra hand | 3 |
| `seitzinger-2006` | läst sammanfattningen | 8 |
| `smil-2001` | ej läst | 3 |
| `sterner-2002` | ej läst | 7 |
| `subalusky-2017` | läst sammanfattningen | 9 |
| `vanderploeg-1999` | läst sammanfattningen | 1 |
| `vitousek-1975` | läst sammanfattningen | 8 |
| `vitousek-1991` | ej läst | 1 |
| `vitousek-1997` | läst i fulltext (textkopia utan sidbrytning) | 1, 8 |
| `vitousek-2010` | läst sammanfattningen | 1 |
| `vitousek-2013` | läst i fulltext (via sammandrag av PMC-sidan) | 3 |
| `walker-1976` | ej läst; innehållet i andra hand | 1 |
| `white-1978` | läst sammanfattningen | 7 |
| `white-1993` | ej läst | 7 |
| `wolf-2013` | läst i fulltext (sammanfattning och inledning) | 9 |
| `zhang-2008` | läst i fulltext (via sammandrag av förlagets sida) | 5 |

"Via sammandrag" betyder att texten lästes genom ett hämtverktyg som återger sidan i urval; talen är citerade ordagrant därifrån men bör ses en gång i originalet före tryck.

**Utan bib-post**, eftersom uppgifterna inte gick att kontrollera tillräckligt: Sprengel 1828 (bara känd genom `vanderploeg-1999`); Liebig 1840 (Crossref har bara 1841 års tryckning hos Vieweg, 10.5962/bhl.title.42117); Jones 1931 (USDA Circular 183, 22 s., augusti 1931, reviderad februari 1941, enligt bibliotekskataloger som jag bara såg som sökträffar; katalogsidorna svarade 403); Holland m.fl. 2023 (New Phytologist 240(2):744–756, 10.1111/nph.19203, finns i Crossref men förlagssidan svarade 403 och talet 4,13 g C/g N är oläst); Howard och Rees 1996 (Chemical Reviews 96:2965–2982, 10.1021/cr9500545, i Crossref, oläst).

---

## Kapitlets `\note{source needed ...}`: vad som nu kan lösas

| rad | noten | lösning | nyckel |
|---|---|---|---|
| 12 | kvävebegränsning i tempererad gräsmark | löst: R = 1,53, n = 32 | `lebauer-2008` (tabell 1, s. 374); nyans `elser-2007` |
| 39 | vittringen frigör P, K, Ca, Mg | delvis: lärobok belagd men oläst | `chapin-2011` |
| 45 | Heimsaths tal | inte löst: artikeln oläst; storleksordning ur Montgomery | `montgomery-2007` (tabell 1) |
| 48 | kvävet vittrar knappt; viss berggrund ger kväve | löst, och texten bör mildras | `houlton-2018`, `holloway-2002` |
| 50 | Walker och Syers | delvis: posten belagd, innehållet i andra hand | `walker-1976`, `elser-2007` s. 1135, `vitousek-2010` |
| 84 | trippelbindningen | löst: 0,94 MJ/mol | `galloway-2004` s. 154, `schumann-2007` s. 3842 |
| 143 | fixeringens kolkostnad 2,5–4 g C/g N | delvis: läst spann är 1,4–12; 2,5–4 är inte belagt | `lepetit-2023` s. 3 (`schwember-2019`) |
| 154 | nedbrytare och ammonium | delvis: mineralisering och mikrobernas upptag | `booth-2005`, `mooshammer-2014`, `parton-2007` |
| 181 | CENTURY kunde inte hämtas | delvis: poolerna och tiderna lästa; strukturpoolens 0,2 % kväve inte funnen | `parton-1992` s. 283 |
| 196 | förnans 2,2 kg/m² verkar hög | inte löst; se punkt 9 nedan | `zhang-2008` för k |
| 227 | växtätarens kvävefattiga överflöd | löst | `white-1978`, `mattson-1980`, `elser-2000` |
| 228 | protein 16 %, Jones faktor | löst med förbehåll | `mariotti-2008` |
| 262 | orörda system är snåla | löst med nyans | `hedin-1995`, `vitousek-1975`, `likens-1970` |
| 267 | de tre vägarna, denitrifikation | löst | `galloway-2004` s. 171–174, `seitzinger-2006`, `bouwman-2013`, `vitousek-1997` |
| 270 | Hjulströms diagram | löst | `hjulstrom-1935` (fig. 17–18) |
| 273 | djuren som näringstransport | löst | `doughty-2016`, `wolf-2013`, `hilderbrand-1999`, `helfield-2001`, `polis-1996`, `otero-2018`, `mcnaughton-1997`, `augustine-2001` |

---

## Ställen där kapitlets text säger något som källorna inte stöder

1. **Rad 94–95 och 139–140: "Across ecosystems, fixation rises with evapotranspiration."** Det är Clevelands samband från 1999. `daviesbarnard-2020` fann inget statistiskt säkert samband mellan fixering och avdunstning eller produktion. Friheten "the supply does not follow evapotranspiration as Cleveland found" bör skrivas om: det är inte längre klart att naturen gör det.
2. **Rad 90–92: 100–290 Tg, bästa skattning 195.** Talet är nedräknat tre gånger: 128 (`galloway-2004`, där Cleveland är medförfattare), 58 (40–100) (`vitousek-2013`) och 88 (52–130) (`daviesbarnard-2020`). Kapitlet bör ge historien, inte bara 1999 års tal. Följden för modellen: gräsmarkens 0,23–0,31 g/m²·år kommer ur samma uppskalning och är troligen i överkant, men ingen läst källa räknar om just gräsmarken.
3. **Rad 47–48: "It hardly weathers at all; it comes from the air."** För starkt. `houlton-2018`: 11–18 Tg N per år vittrar kemiskt, 8–26 % ovanpå den förindustriella balansen. Och modellens förhållande vittring till luft (en tiondel) råkar stämma med det globala.
4. **Rad 97–100: sidhänvisningen.** 50–100 mg N/m²·år står på s. 167 i `galloway-2004`, inte s. 172–173 (där står > 750). Talet gäller dessutom 1860 års karta, inte "before industry"; `erisman-2008` anger högst 50 mg utan mänsklig påverkan.
5. **Rad 321–322: "whose soil holds more than ten times as much nitrogen".** Underskattat. Batjes globala medel är omkring 1 kg N/m² i översta metern och Booths halt ger omkring 500 g/m² i de översta 10 cm, mot modellens 21: 25 till 50 gånger [egen räkning, med antagen skrymdensitet och landarea].
6. **Rad 268–270: "what reaches the sea is buried in its sediments."** Inte för kväve. `seitzinger-2006`: kontinentalsocklarnas sediment står för 44 % av världens denitrifikation; kvävet som når havet går till stor del tillbaka till luften som N₂. `galloway-2004` (s. 171): i orörda system balanseras fixeringen av denitrifikationen, inte av begravning.
7. **Rad 271–273: "The only thing that moves them up is an animal."** Luften gör det också: nedfallet (avsnitt 4) bär kväve uppströms, och i `hedin-1995` förklaras förlusten av de flesta ämnen nästan helt av tillförsel av marina aerosoler. "Det enda" bör bli "det enda utom vinden" eller liknande. Dessutom bär djuren näring åt båda håll (`subalusky-2017`), och i Yellowstone verkar betarna mest genom växtsamhället, inte genom urinfläckarna (`augustine-2001`).
8. **Rad 180–181: 0,2 % kväve "as in the structural pool of the CENTURY soil model".** Inte funnet i `parton-1992` eller i sammanfattningen av `parton-1987`. Ur minnet har CENTURY:s strukturpool C:N 150, vilket med 44 % kol är 0,29 %, inte 0,2 % [ej verifierat mot källan]. Hänvisningen bör strykas eller kontrolleras mot originalet.
9. **Rad 196–198: förnans 2,2 kg/m².** Med Olsons jämvikt är förrådet tillförseln delad med k. En tillförsel i storleksordningen modellens produktion, 0,235 kg/m²·år, och 2,2 kg i förråd ger effektivt k ≈ 0,1 per år [egen räkning; tillförseln är mitt antagande]. Det är långsammare än tundrans medel 0,18 i `zhang-2008` och långt under medianen 0,30, trots referenstakten 0,92. Noten har alltså fog för sig.
10. **Rad 206–210: "humus".** Ordet och tanken på humifiering är ifrågasatta (`lehmann-2015`); `schmidt-2011`, som kapitlet redan citerar, pekar ut CENTURY-typens pooler som det som bör ersättas. Förslaget håller som "en långsam pool", men bör inte kallas humus utan förbehåll.
11. **Rad 228: "protein, which is 16 per cent nitrogen".** Konvention, inte mätvärde: `mariotti-2008` kallar 6,25 vilseledande som allmän faktor och föreslår 5,6.
12. **Rad 261–262: "thrifty".** Stämmer för oorganiskt kväve i orörd skog, men 95 % av förlusten där är löst organiskt kväve som växterna inte styr (`hedin-1995`).
13. **Rad 10–12: "in most temperate grassland it is nitrogen that sets the limit".** Stöds av `lebauer-2008`, men `elser-2007` finner fosforn lika begränsande på land. Modellens enda näringsämne är en större frihet än texten antyder.
14. **Rad 85–87: blixten 3–10 Tg.** Stämmer med `galloway-2004` s. 158; nyare och snävare är 5 ± 3 (`schumann-2007`).

Det som stämmer och får stöd: uppehållstiden 53 år (`fowler-2013`: "a few decades"); "one of the strongest [bonds]" (0,94 MJ/mol); bladens C:N 36 mot insekternas omkring 6 (6,5 i `elser-2000`); Lloyd och Taylors avtagande känslighet (`davidson-2006`).

---

## Påståenden jag inte lyckades belägga

1. Heimsaths tal (P₀, h₀). Artikeln oläst; bara sammanfattningen i andra hand, utan tal.
2. Att vittringen frigör P, K, Ca och Mg, med tal per bergart. Ingen läst källa.
3. Walker och Syers 1976 i original; Vitousek och Howarth 1991 i original.
4. Sprengels och Liebigs egna formuleringar av minimilagen, och tunnbildens ursprung.
5. Kolkostnaden 2,5–4 g C per g N (kapitlets tal). Läst spann är 1,4–12; Minchin och Wittys 2,78–4,81 och Hollands 4,13 är bara sökträffar. Gutschicks tal är inte lästa.
6. Nitrogenasets fulla reaktionsformel ur en primärkälla (står som bild i `hoffman-2014`); 16 ATP och 8 elektroner är lästa i `lepetit-2023`, s. 5. Haber–Bosch-processens tryck och temperatur.
7. Olsons ekvationer och hans egna k-värden.
8. CENTURY:s kvävehalt i strukturpoolen (C:N 150 ur minnet) och 1987 års omsättningstider (ofta återgivna som 1,5, 25 och 1 000 år); lästa är 2, 20 och 1 000 år ur `parton-1992`.
9. Den kritiska kvoten "C:N 20–30" som lärobokstal; läst är brytpunkten 20 ± 4,6 hos `mooshammer-2014`.
10. Post m.fl. 1985: markens kväve per biom (ofta 95 Pg globalt). Oläst.
11. Sterner och Elser 2002: tal för C:N i växter och djur. Mattsons tal. Däggdjurens C:N.
12. Jones 1931 i original; proteiners faktiska kvävehalt per livsmedel.
13. Fosforns bindning till partiklar; hur mycket kväve och fosfor som begravs i sjö- och havssediment.
14. Naiman m.fl. 2002 och Gende m.fl. 2002 (laxens massflöden); Frank m.fl. 1994 (Yellowstones kvävebudget).
15. Uppmätt förna i tempererad fuktig gräsmark, g/m² (fortfarande inte funnen).
16. Skrymdensitet och matjordsdjup för att räkna Booths halter till förråd; 1,3 g/cm³ här är antagen.
17. Att Shields diagram har ersatt Hjulströms i praktiken (sökträff, oläst).
