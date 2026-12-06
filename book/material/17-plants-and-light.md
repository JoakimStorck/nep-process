# 17 Plantan och ljuset — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

*Huvudkällor i repot: `docs/vaxternas-livscykel.md` (avsnitt 1–3, 10.1–10.2c,
10.6–10.8; §2 och §3.6 ligger efter koden, se slutet av filen),
KRONIKA 0265–0270, 0279, 0285, 0293–0294, 0342, 0385, koden `phenotype.py`,
`world.py` (`WorldParams`, rad 495–590), `population.py`
(`_inkomst_flora_numpy`, `_ljus_i_skikt`, `_ljus_full_cell`, `_respiration`),
`flora_growth.py` (`inkomst_kernel`).*

## Kapitlets bärande fråga

Hur en växt gör kol av ljus, och vad som tar det ifrån den: grannarnas blad,
den egna andningen och vattnet som går ut genom klyvöppningarna. Läsaren ska
efter kapitlet förstå att modellens planta är en liten bokföring av kol, där
varje post (instrålning, fångst, brutto, andning, vattnets pris, förrådet)
har en källa, och att modellens flora ändå är en tiondel så produktiv som en
verklig gräsmark.

---

## 17.1 Vad en planta är i modellen

**I naturen.** En växt är modulär: den byggs av upprepade enheter (skott,
blad, rötter) som kan dö och ersättas medan individen lever vidare. Botaniken
skiljer därför på *geneten*, den genetiska individen som vuxit ur ett frö, och
*rameterna*, de fysiologiskt självständiga skotten eller tuvorna som en genet
kan bestå av [allmän kunskap — källa behövs]. Hos gräs och många örter kan en
genet breda ut sig klonalt över stora ytor och bli mycket gammal, medan varje
skott lever en säsong eller två [allmän kunskap — källa behövs]. Givnish
skriver en klon som `Z = n · (P + S + V)`: massan delas på n skott, vart och
ett med blad P, stjälk S och nerver V, och det är skottet och inte klonen som
har en höjd (`givnish-1982`, ekv. 1).

Torrsubstansens delar har olika ekonomi. Bladen är kväverika och kortlivade,
veden och stödvävnaden kvävefattig och långlivad. Gröna blad hos örter har
2,12 % kväve och gräs 1,94 % (`vergutz-2012`, tabell 2 s. 210), fina rötter
1,1 % (`gordon-2000`, sammanfattningen). Kolet är omkring 44 % av torrvikten i
gröna blad (`vergutz-2012`, tabell 2). Bladen lever mellan några månader och
flera år, och livslängden växer med bladets massa per yta (`wright-2004`;
lutningen LMA^1,71 enligt `docs/vaxternas-livscykel.md` 10.2 punkt 5).

**I modellen.** *Byggt.* En planta är en rad i den gemensamma
organism-storen (`kind == 1`) med massan i kg torrsubstans och ett antal fack
(`docs/vaxternas-livscykel.md` §2, `population.py`):

- **kroppen** `mass`, delad i rot (`flora_root_mass`) och skott; skottet är
  blad plus stam, där bladen är skottets labila del minus ett
  bladunderskott som betet skapar (0260–0262);
- **reserven** `flora_reserve`, kväve i kg, och **reproduktionspoolen**
  `flora_repro_pool`, kväve som fröna betalas med;
- **kolförrådet** `flora_kol`, icke-strukturella kolhydrater (0385, se 17.5),
  och **kolpoolen** `flora_carbon_pool`, kol som redan avsatts för frön;
- **de stående döda** (`flora_dod`, `flora_dod_struktur`, `flora_dod_n`):
  vissna blad och strån som står kvar utanför `mass` innan de faller (0361,
  kapitel 19).

All sammansättning bärs av en enda axel, **strukturandelen** `s`: den bärande,
icke omsättbara andelen av torrsubstansen. Den labila delen har 2,0 % kväve
(sedan 0290, ur Vergutz), strukturen 0,2 % (utan källa). Lignin
(`0,35 · s²`) och jäsbar fiber härleds ur `s` och läses av faunans
matsmältning. Sedan 0344 är `s` inte längre ett eget drag utan följer av
skottets ärvda höjd (kapitel 18).

Massaskalan är `B_K = 11 kg`, massan hos en planta vars rotsystem täcker en
cell (100 m²) vid standardsammansättningen. Den genetiska vuxenmassan är
0,25–4 gånger den, alltså 2,75–44 kg. Ingen planta når den i praktiken (7.4;
rapporten 2026-11-30, 3.4: median 0,52 kg mot 26 kg).

Plantan har en cell och sedan 0416–0417 en plats i den (`store.pos_x`,
`pos_y`), skriven vid födseln och aldrig ändrad: ett frö står där det landade,
en planta utan förälder likformigt i cellens sexhörning. Floran läser ännu
inte platsen; ljus, vatten och näring räknas per cell (`docs/vaxternas-livscykel.md`
§2, 10.12).

Floran räknas i två pass, båda i veckotakt som förval (0385): ett
**inkomstpass** (anspråk, näring, ljus, vatten, andning; ändrar ingen
vävnad) och ett **tillväxtpass** (förnafall, död, allokering, tillväxt,
sedan spridningen). Numpy-vägen äger semantiken, numba-kärnorna i
`flora_growth.py` ska ge samma resultat inom ~1e-16.

**Vad en modellplanta motsvarar är öppet (A8).** Det är ett uttryckligt
obeslutat beslut (`TODO.md` 1 punkt 2, rapporten 2026-11-30 bilaga A, A8;
granskningen H14, H16):

- Grunddokumentet säger i ett *Förslag* att "en planta är en genet, inte ett
  strå": medianplantan väger 0,3–3,6 kg beroende på version, alltså en tuva
  eller klon, och selektionen verkar på geneten
  (`docs/vaxternas-livscykel.md` 10.4).
- Sedan 0344 är plantan uttryckligen *n skott* av Givnishs slag (kapitel 18),
  så den inre byggnaden är en klons.
- Men plantan breder inte ut sig klonalt; den har en plats och en cell och
  sprider sig bara med frön. Fröet väger i populationen 0,16–0,25 kg
  (7.5; rapporten 3.2), vilket är en stickling eller rotknöl snarare än ett
  gräsfrö på milligram.
- Tätheten är omkring 0,08 plantor per m² (en per 12 m²) i `oppen6-256`
  efter 0385 och 4–8 per cell. Facit för plantor per m² saknas (A9) just
  därför att det kräver svaret på A8.
- Bilden ritar en planta som en fläck av upp till tusen skott
  (`docs/bilden.md` 9.7, 9.12), vilket är en tolkning av A8 och inte ett
  beslut.

**Förankring.** `B_K` och vuxenmassans intervall är kalibrerade, inte
härledda (granskningen 3.5: "C, satt för kvoten mellan konsumenter och
primärproduktion"). Kväve per kg labil vävnad: `vergutz-2012`, tabell 2.
Kolandelen 0,44: `vergutz-2012`, tabell 2. Klonens skottstruktur:
`givnish-1982`, ekv. 1.

**Friheter.**

- En axel `s` för hela plantans sammansättning; blad, stam och rot har inte
  var sin kvävehalt (fina rötter 1,1 % i naturen, i modellen 2,0 % som
  bladen). Rotens egen halt är en planerad egen ändring (KRONIKA 0290).
- Strukturens 0,2 % kväve saknar källa.
- Platsen i cellen är ett tal i float32 som ingen resursregel läser.
- Plantan har ingen ålder i `store.age` (rapportens A10); generationstiden
  går inte att läsa ur storen.
- Två fält, `growth_capacity` och `flood_tolerance`, sätts till noll och har
  ingen läsare (§6, §13).

**Vägval.** Massaskalan var först en halv gram, vilket gjorde djurens
biomassa 138 gånger växternas; `B_K` sattes om till 11 kg (kommentaren vid
`WorldParams.B_K`). Platsen i cellen var bildens konvention fram till 0416 och
blev modellens för att djuren ska kunna stå vid plantorna de betar (0417,
0418).

> **Formler för referens.**
> - Kväve per kg vävnad: `n(s) = 0,020 · (1 − s) + 0,002 · s` (kg N/kg TS).
> - Lignin: `0,35 · s²`.
> - Vuxenmassa: `0,25 … 4 · B_K`, `B_K = 11 kg`.

---

## 17.2 Ljuset i ett bestånd

**I naturen.** Monsi och Saeki mätte 1953 ljuset nedåt genom japanska ängar
och fann att logaritmen av ljuset sjunker nästan linjärt med bladarean
ovanför: `I = I₀ · e^(−K·F)`, där F är bladarealindex räknat uppifrån
(`monsi-1953`, ekv. 1, s. 553 i översättningen 2005). Det är Beer–Lamberts
lag, lånad från optiken. Fynden som gör artikeln klassisk:

- **K skiljer formerna åt.** Utsläckningskoefficienten låg mellan 0,3 och 1,5,
  med två grupper: 0,3–0,5 i gräsbestånd, med upprätta blad, och över omkring
  0,7 i ört- och buskbestånd med vågräta breda blad (s. 553, tabell 5). I
  tvåskiktade bestånd syns två lutningar: gräsets övre skikt släpper ned
  ljuset långsammare än örtskiktet under (s. 553, fig. 3B). Täta bestånd som
  *Petasites* har K över 1. Skillnaden följer bladens lutning (fig. 7).
- **Ängen är mörkare än skogen.** Vid marken i de flesta örtbestånd var ljuset
  bara 2–3 % av det infallande, och bladarealindex 4–7 eller mer, samma som i
  europeisk skog (s. 553). I lövskog låg marken på 2–20 % (s. 553, efter
  Geiger).
- **Bladen har en kompensationspunkt.** Under en viss ljusnivå täcker bladets
  fotosyntes inte dess andning: över dygnet 3,7 % av fullt ljus för solblad
  och 1,1 % för skuggblad (s. 559, fig. 8). Blad under den nivån bidrar inte,
  "or they will be shed in time" (s. 564). Ur det följer ett optimalt
  bladarealindex för beståndet.

Det gör ljuskonkurrensen **asymmetrisk**: den som har bladen högst tar ljuset
först och skuggar de lägre, men inte tvärtom. Konkurrensen om näring och
vatten i marken anses mer symmetrisk, ungefär i proportion till rotstorleken
(Schwinning & Weiner 1998, Weiner 1990; båda listade i `refs/README.md` men
utan fulltext, "ingen åtkomst").

Bladens yta per massa (SLA, inversen av LMA) är en av växtvärldens stora
axlar: LMA spänner 14–1 500 g/m², alltså 0,7–70 m² per kg (`wright-2004`;
`docs/vaxternas-livscykel.md` 10.2). Wright m.fl. samlade 2 548 arter på 175
platser och fann att 74 % av variationen i sex bladegenskaper ligger längs en
enda axel, från snabb till långsam avkastning på bladets investering
(`wright-2004`, s. 821–822, tabell 2). Örternas LMA ligger kring 50 g/m².

**I modellen.** *Byggt* (0267, 0268, 0342; `population._ljus_i_skikt`).

- **Bladarean** härleds varje pass ur kroppen, lagras inte: `SLA · blad /
  B_K` i cellareor, med `SLA` motsvarande 20 m² per kg blad (Wrights LMA
  ~50 g/m²). Bladen är skottets labila del minus bladunderskottet.
- **Cellens fångst** är `1 − e^(−k·Λ)` av PAR, med `k = 0,5` och Λ cellens
  bladarealindex.
- **Fångsten delas i skikt efter höjd i meter** (0342). Varje planta har sina
  blad jämnt fördelade från marken till skottets höjd (inget krontak), och
  får det ljus som bladen ovanför släpper igenom. Integralen har en sluten
  form: mellan två plantors toppar är bladtätheten konstant, och skiktet
  fångar `e^(−k·Λ_ovan) · (1 − e^(−k·ρ·Δh))`, delat efter plantornas täthet
  där. Summan över plantorna är exakt cellens fångst.
- **PAR** kommer ur världens läge och årstid: astronomin (FAO-56),
  solskenskvoten anpassad mot CRU-normaler för latitud och kontinentalitet
  (0266), och PAR-andelen 0,433 av globalstrålningen (`klimat.par_dygn`).
- **Höjden** kommer ur skottets mekanik (0344, kapitel 18).

*Mätt.* I glesa bestånd ger skiktningen nästan ingen skugga: vid
bladarealindex 0,25 i median fick den lägsta plantan i en cell 93 % av den
högstas ljus (10.5, `runs/gradient`). Efter 0342 steg florans massa med
omkring 10 % och medianplantan blev tre gånger tyngre på 50 år, men
strukturen delade sig inte: med bladen ända ned till marken skuggar en hög
planta bara en del av en låg plantas blad (KRONIKA 0342, `runs/p342`).

**Förankring.**

| tal | modellen | källa |
|---|---|---|
| k | 0,5 | `monsi-1953` tabell 5: 0,3–0,5 i gräs, > 0,7 i örter |
| SLA | 20 m²/kg | `wright-2004`: LMA ~50 g/m² för örter |
| PAR-andel | 0,433 | `morenocuenca-2025` (Lindenberg 52°N), `proutsos-2022`, `noriegagardea-2021` |
| solskenskvot | anpassad, restfel 0,09 | `new-2002` (CRU CL 2.0), 10.2c |
| asymmetri | ljus efter höjd, näring efter rotarea | Schwinning & Weiner 1998 (ingen fulltext) |

*Mot facit:* bladarealindex är 0,48 i `oppen6-256` efter 0385, och var
1,83–1,86 i `f6-256` efter 0295 (48° N, annan värld). Monsi & Saekis ängar
har 4–7. Ljuset vid marken blir därmed omkring 79 % respektive 40 % (räknat
ur Λ med k 0,5, inte mätt), mot 2–3 % i ängen. Kompensationspunkten (3,7 %)
nås först vid Λ ≈ 6,6, i 0,05 % av cellerna (10.11b).

**Friheter.**

- **Varje planta är en buske:** bladen ligger jämnt från marken till toppen.
  Kronans bas ur kompensationspunkten är *Beslutat* (eget fält, användaren 3
  december) men väntar på att beståndet ska bli tätt nog (10.3, 10.11b).
- **Ett k för alla.** Bladens lutning, som skiljer gräs från ört hos Monsi &
  Saeki, finns inte; k = 0,5 ligger i gräsgruppens övre ände.
- **SLA är fast** och samma för alla plantor; bladekonomin (Wright) som
  ärftlig axel är *Förslag* (P6 punkt 1).
- **Bladarean växer med massan,** inte med en bladmassa som plantan väljer.
- **PAR och dess dämpning är en per värld,** inte per cell: ingen lutning,
  ingen sluttningens exposition, ingen skugga från terrängen i floran (bilden
  har terrängskugga sedan 0354, men den är bildens).
- **De döda skuggar inte** (0361).
- **Kalibreringshistorik:** SLA var 182 m²/kg, satt så att en groddplanta
  hann växa snabbare än sitt förnafall under ett konstant ljustak; det var
  4–36 gånger för tunna blad (10.1 punkt 5).

**Vägval.** Ljuset var ett tak, `light_input` = 1,5 kg vävnad per cell och
månad, konstant över året. 0267 ersatte det med instrålningen och 0268 SLA
med Wrights. Skuggan var först en relativ rang `höjd/(höjd + h_ref · h̄)` med
höjden i kg och `h_ref = 1` utan källa; 0342 gjorde den till Monsi & Saekis
skiktning i meter när höjden fanns (0341).

> **Formler för referens.**
> - ★ Beer–Lambert: `I = I₀ · e^(−k·Λ)`; cellens fångst `1 − e^(−k·Λ)`.
> - Bladarea: `Λ_i = SLA · (skott_i · (1 − s_i) − D_i) / B_K` (cellareor).
> - Bladarea ovanför höjden z: `Λ(z) = Σ_j blad_j · max(0, H_j − z) / H_j`.
> - Plantans andel: `a_i = ∫₀^{H_i} k · (blad_i / H_i) · e^(−k·Λ(z)) dz`.

---

## 17.3 Fotosyntes och andning

**I naturen.** Fotosyntesen fångar ljusets energi i klorofyllet och binder
koldioxid till socker med enzymet Rubisco; hos de flesta tempererade växter
(C3) sker bindningen direkt, hos C4-gräs efter en koncentrerande förfas
[allmän kunskap — källa behövs]. Över ett bestånd och en säsong är det
användbara sambandet Monteiths: **produktionen är proportionell mot det
absorberade ljuset**. Monteith fann 1977 omkring 3 g torrsubstans per MJ
absorberad PAR, konstant över grödor och klimat i England (citerat i
`ruimy-1995`, s. 17). Naturlig vegetation har lägre och mer varierande
verkningsgrad än grödor (`ruimy-1995`, s. 17). Ruimy m.fl. sammanställde
flödesmätningar över slutna bestånd: dagliga data ligger på en linje med
lutningen 0,020 mol CO₂ per mol fotoner (tabell 2.2, n = 66), och gräsmarkers
initiala lutning i timdata är 0,025 mot grödornas 0,056 (tabell 2.1). Med
4,57 mol fotoner per MJ PAR (McCree, enligt `noriegagardea-2021`) blir
0,020 mol/mol omkring 1,1 g kol per MJ.

Allt som fotosyntesen binder går inte till tillväxt. Växten **andas**:

- *underhållsrespirationen* håller levande vävnad vid liv, framför allt
  proteinomsättning och transport; den är ungefär proportionell mot
  vävnadens kväve. Reich m.fl. fann över blad, stammar och rötter ett nästan
  isometriskt samband `log R = a + b · log N`; örters blad med 2 % kväve
  andas 12 nmol CO₂ per g och sekund vid 20 °C, omkring 2,8 % av sitt kol
  per dygn, och vid samma kväve andas rötter och stammar mer än blad
  (`reich-2008`, s. 795–798, tabell 1);
- *tillväxtrespirationen* är kostnaden för att bygga ny vävnad, omkring en
  fjärdedel av den nya biomassan (Ryan 1991, Cannell 2000, citerade i
  `running-2015`, s. 9).

Andningen stiger med temperaturen, ungefär en fördubbling per tio grader
(Q₁₀ ≈ 2), och hos bladen faller Q₁₀ med temperaturen (Tjoelker 2001, citerad
i `running-2015`, ekv. 1.11).

NASA:s satellitprodukt **MOD17** bygger på just den här kedjan och ger en
sammanhållen uppsättning tal per biom, kalibrerad mot flödestorn
(`running-2015`, tabell 2.2 s. 12, ekv. 1.1–1.13). För gräsmark:

- bruttoproduktionen `GPP = εmax · f(TMIN) · f(VPD) · APAR`, εmax = 0,86 g C
  per MJ APAR;
- f(TMIN) går linjärt från 0 vid −8 °C till 1 vid 12,02 °C i dygnets
  minimitemperatur; f(VPD) linjärt från 1 vid 650 Pa till 0 vid 5 300 Pa
  ångtrycksbrist;
- underhållsrespirationen 0,0098 per dygn för blad och 0,00819 för fina
  rötter, i kg C per kg C vid 20 °C;
- nettoproduktionen `NPP = 0,8 · (GPP − Rm)`.

Kylan begränsar i fuktig tempererad gräsmark tillväxten mer än fotosyntesen:
CO₂-upptaget fortsätter året runt, också under 0 °C (Wingler & Hennessy,
`wingler-2016`, s. 2). Det hör till 17.5 och kapitel 19.

**I modellen.** *Byggt* (0293–0294; `population._ljus_full_cell`,
`_respiration`, `inkomst_kernel`).

- **Bruttoproduktionen** per cell vid full fångst är MOD17:s εmax omräknad
  till vävnad med kolandelen 0,44, alltså 1,95 g TS per MJ, gånger
  världens `gpp_faktor = f(TMIN) · f(VPD)` (`world.py` rad 1068). TMIN är
  dygnsmedlet minus halva dygnsspannet (anpassat mot CRU), VPD ur
  luftfuktigheten (0284).
- **Underhållsrespirationen** dras per planta: bladen (skottets labila del
  minus underskottet) med 0,0098 per dygn och Q₁₀ = 3,22 − 0,046 T, och de
  fina rötterna (rotens labila del) med 0,00819 och Q₁₀ 2,0. Strukturen andas
  inte, som gräsmarkens ved i MOD17.
- **Nettot** `(GPP − Rm) / 1,25` går, begränsat av vattnet (17.4), till
  kolförrådet (17.5).
- **När andningen överstiger fotosyntesen** dras underskottet ur förrådet,
  och det förrådet inte räcker till betalas med vävnad: plantan krymper
  proportionellt i alla fack, och vävnadens kväve går till reserven (0294;
  sedan 0385 som en "kolskuld" i tillväxtpasset). En planta som inte bär sin
  andning svälter ihjäl (kapitel 19).

*Mätt* (`runs/p0293`, `runs/p0294`, `f6-256`, två frön, 100 år, år 90–100):

- MOD17 gav produktionen **facits årstid** för första gången: per kvartal
  från vårdagjämningen 387/175/126/57 g/m²·år mot 322/177/221/227 före;
  högst vår och försommar, nästan noll på vintern där kylan dämpar GPP och
  andningen tar resten (Wingler & Hennessy, s. 2 och 4).
- Rötterna blev dyra att hålla: rotandelen föll från 0,57 till 0,45, och
  ljuset band hälften av de växande plantorna (0,52 mot 0,18).
- Totalproduktionen föll (234–237 → 171–186 g/m²·år), ovan jord stod kvar
  (92–103). Respirationen är en verklig kostnad som Ruimys ε inte bar.

**Förankring.** Hela uppsättningen är MOD17:s gräsmark (`running-2015`,
tabell 2.2), tagen som helhet eftersom ε är kalibrerat ihop med
respirationen. Reich 2008 är en kontroll: dess bladandning (2,8 % per dygn)
är 2,8 gånger MOD17:s, men Reich mäter unga aktiva blad där
tillväxtrespirationen ingår (10.8). f(TMIN) = 0,4 vid 0 °C stämmer med
`wingler-2016` (upptag i kyla).

**Friheter.**

- **En dämpning för hela världen:** `gpp_faktor` räknas en gång per tick ur
  världens lufttemperatur och fuktighet, inte per cell och höjd.
- **Rm per kol, inte per kväve.** Reichs form per kväve är mekanismen bakom
  MOD17:s tal och kan ersätta dem när vävnaderna har var sin kvävehalt
  (10.8).
- **Strukturen andas inte** och kostar alltså inget att hålla; det har
  betydelse för höjden (kapitel 18, 10.11b punkt 2).
- **Ingen bladfysiologi:** ingen ljusmättnad per blad, inga sol- och
  skuggblad, ingen CO₂-halt. Bladens kväve påverkar inte fotosyntesen.
- **Temperaturens del på fotosyntesen är gemensam,** inte ärftlig; den
  ärftliga temperaturgrinden (T_opt, bredd) verkar bara på näringsupptaget
  (kapitel 19) och har ingen källa.

**Vägval.** Före 0293 var ljusutnyttjandet Ruimys 2,4 g TS/MJ, valt av
användaren 28 november. Det var ekosystemets nettoutbyte dagtid, där
respirationen delvis redan är avdragen, så en respiration ovanpå hade räknat
den två gånger. Bytet till MOD17 som helhet (ε och respiration tillsammans)
löste det och gav den mekanism, svälten, som ska ersätta både livslängden som
klocka och `ESTABLISH_CROWD` (granskningens H12, H14, H16).

> **Formler för referens.**
> - ★ Monteith: `produktion = ε · PAR · (1 − e^(−k·Λ))`.
> - MOD17: `GPP = εmax · f(TMIN) · f(VPD) · APAR`, εmax 0,86 g C/MJ.
> - `Rm = blad · 0,0098 · Q₁₀,b^((T−20)/10) + finrot · 0,00819 · 2,0^((T−20)/10)`
>   per dygn, `Q₁₀,b = 3,22 − 0,046 T`.
> - `NPP = 0,8 · (GPP − Rm)` (tillväxtrespirationen 25 % av NPP).

---

## 17.4 Vatten mot kol

**I naturen.** För att ta in koldioxid måste bladet öppna sina klyvöppningar,
och genom samma öppningar går vattenånga ut. Växten säljer vatten för kol, och
priset bestäms av luftens torka: ju större ångtrycksbrist, desto mer vatten per
gram kol [allmän kunskap — källa behövs]. När marken torkar stänger växten
klyvöppningarna och förlorar kolinkomsten.

FAO:s grödmodell AquaCrop gör det till en räkneregel: biomassan är
proportionell mot transpirationen delad med avdunstningsbehovet,
`B = WP* · Σ(Tr/ET₀)`, där den **normerade vattenproduktiviteten** WP* är
nästan konstant för en art oavsett vattenstress, så länge näringen räcker:
14–20 g/m² för C3-växter och omkring 30 för C4 (`steduto-2012`, ekv. 5 s. 24;
s. 240). Den sjunker vid kvävebrist (s. 24). Omräknat blir
transpirationskvoten 180–300 kg vatten per kg torrsubstans vid ET₀ 3–5 mm per
dygn. ET₀, referensavdunstningen, räknas med FAO-56:s Penman–Monteith ur
strålning, temperatur, luftfuktighet och vind (`allen-1998`, ekv. 6).
Transpirationen ur ett bestånd beror på hur mycket mark bladen täcker och hur
torr marken är: FAO-56:s "dubbla Kc" med en grundkoefficient Kcb för
transpirationen och en stressfaktor Ks som sjunker linjärt när marken
torkat ut mer än en andel p av det växttillgängliga vattnet (`allen-1998`,
ekv. 84; betesmark Kcb 0,80–1,00, tabell 17 s. 140; p 0,60, tabell 22 s. 165).

**I modellen.** *Byggt* (0270, 0275–0279, 0285; `docs/vaxternas-livscykel.md`
3.7, 10.6).

- **Cellens transpiration** är `Kcb · (1 − e^(−k·Λ)) · ET₀ · Ks` i mm, med Kcb
  0,90 och p 0,60. Plantans del följer blad gånger skugga, som ljuset. Den
  dras ur markvattnet *oavsett om plantan växer* (FAO-56).
- **Priset i vatten** för ett kilo vävnad är `ET₀ · 1000 / WP*` med WP* = 17
  g/m²: billigt en sval vår, dyrt en torr sommar.
- **Vattnet begränsar kolet, inte tillväxten:** kolets inkomst är det mindre
  av ljusinkomsten och det kol plantans transpiration räcker till. Det gäller
  därför också det kol som går till fröna.
- ET₀ räknas ur modellens eget klimat (0278), med luftfuktighet och vind ur
  CRU (0284).
- Rötterna har ingen roll för vattnet utöver att de inte finns: transpirationen
  delas efter blad, och det finns inget rotdjup.

*Mätt.*

- **0270, vattnet på kolet,** gav modellens första splittrande selektion:
  strukturandelen väljs nedåt där vattnet binder (β −0,076) och uppåt där
  näringen gör det (+0,047), och rotandelen blev positivt vald i alla
  vattenkvintiler (β 0,001–0,008 → 0,011–0,044) (`runs/p270`,
  `runs/selektion`; mer i kapitel 18).
- **0279, priset ur ET₀,** gav transpirationskvoten 200–204 kg/kg, inom FAO
  66:s 180–300 (10.6a). Det kalibrerade priset hade varit 1 176 kg/kg.
  Produktionen fördubblades (87 → 140–161 g/m²·år).

**Förankring.** WP* 17 g/m²: mitten av C3-intervallet (`steduto-2012`, s.
240). Kcb och p: `allen-1998`, tabell 17 och 22. Transpirationskvoten mot
facit: 200 kg/kg mot 180–300 (10.6a).

**Friheter.**

- **WP* gäller biomassan ovan jord,** men modellen låter hela plantan betala
  med den; med rotandel 0,45–0,65 blir priset per kg ovan jord 2–3 gånger
  källans (`world.py`-kommentaren; granskningen 3.5).
- **WP* gäller god kvävetillgång** (150–250 kg N/ha i källan); i modellen
  sjunker den inte vid kvävebrist.
- **Bara egen cell, inget rotdjup.** Rötterna drar inget vatten ur djupet,
  och en vattenmättad cell har inget markvatten alls: plantor i sjöar svälter
  av *torka* (fel mekanism, 10.10; det rätta är syrebrist i rötterna).
- **Vattnet som eget tillstånd per planta** är *Beslutat* (19 september)
  men inte byggt (§9).
- **Ingen stomatareglering per planta;** stressen är cellens Ks.

**Vägval.** Före 0270 begränsade vattnet bara kroppens tillväxt, och fröna
betalades ur ljuset ensamt: en vattenbunden planta satte lika många frön som
en obunden, och rotandelen var inte under selektion någonstans (|β| < 0,02;
10.5). Att flytta vattnet till kolets inkomst, "som i en verklig växt där
vattenbristen stänger klyvöppningarna", var en saknad koppling i mekanismen,
inte en brist i miljön.

> **Formler för referens.**
> - ★ Vattnets pris: `kg vatten per kg TS = ET₀[mm/dygn] · 1000 / WP*[g/m²]`
>   (≈ 180 vid 3 mm/dygn, ≈ 300 vid 5, WP* = 17).
> - `Tr_cell = Kcb · (1 − e^(−k·Λ)) · ET₀ · Ks`, `Ks = markvatten / ((1 − p) · TAW) ≤ 1`.
> - Kolets inkomst: `A_i = min(ljus_i, Tr_i / pris)`.

---

## 17.5 Kolförrådet

**I naturen.** Växter lagrar **icke-strukturella kolhydrater** (NSC): stärkelse
och lösliga sockerarter, hos gräs mest fruktaner. Martínez-Vilalta m.fl.
sammanställde säsongsmätningar för 179 arter ur 123 studier
(`martinezvilalta-2016`, sammanfattningen rad 26–52):

- NSC är i medel omkring 10 % av torrvikten, högst i bladen och lägst i
  stammen;
- örterna har högst och mest varierande halter;
- stärkelsen töms under växtsäsongen och fylls på vintern, särskilt i
  boreala och tempererade biom;
- säsongens minimum är i medel 46 % av maximum, och förrådet töms sällan
  helt. Författarna tolkar det dubbelt: stärkelsen är en reserv, medan
  sockerarterna har omedelbara funktioner (bland annat osmoreglering) och
  hålls över en kritisk nivå.

I vall är vattenlösliga kolhydrater 13–28 % av biomassan i december–januari
och 0,15 g/g i medel (BASGRA:s fältdata, `hoglind-2016`, rad 335–337), och
engelskt rajgräs håller 20–250 mg per g i skottet på våren (`gallagher-2015`,
s. 2; förädlade populationer). Wingler och Hennessy beskriver förrådets roll i
årstiden: i kyla hämmas celldelning och cellsträckning, växten blir
*sink-begränsad*, och fotosyntatet lagras som fruktaner som bär återväxten på
våren (`wingler-2016`, s. 2). Bloom, Chapin och Mooney formulerar det
ekonomiskt: "storage enables plants to acquire resources at minimal cost and
to use them at times of maximal benefit" (`bloom-1985`, förutsägelse 1).
Vallmodellen BASGRA har samma struktur: källan är fotosyntesen plus ett
omfördelat förråd, och sänkorna (blad, stam, rot, förrådet) har egna styrkor
(`hoglind-2016`, rad 137–149, 229–249).

**I modellen.** *Byggt* (0385; `docs/vaxternas-livscykel.md` 3.5).

- Inkomstpassets netto (17.3–17.4) går till plantans förråd `flora_kol`.
- Förrådet har ett tak, `0,20 · m`; kol som inte ryms **tas inte upp**,
  eftersom ackumulerat socker hämmar fotosyntesen. Vattnet transpireras
  ändå.
- Tillväxtpasset delar förrådet: andelen `repro_alloc` till kolpoolen för
  frön (tak vid 64 frön), resten till kroppen så långt reserven av kväve och
  vuxenmassan räcker (Liebig, kapitel 19). Det som inte byggs in står kvar.
- Ett negativt förråd (andningen större än inkomsten) är en skuld som
  betalas med vävnad i tillväxtpasset.
- Förrådet räknas inte i massan och äts inte av djuren. Vid död går det
  förlorat som kol, utan kväve.

*Mätt* (`runs/p0385`, `oppen6-256-utan-fauna`, frö 1–3, år 10–20, mot 0384):

| | 0384 | 0385 |
|---|---|---|
| produktion, g/m²·år | 66,4 | 83,2 (+25 %, frö för frö +23, +29, +25 %) |
| stående massa, g/m² | 136,5 | 170,5 |
| bladarealindex | 0,38 | 0,48 |
| plantor per m² | 0,075 | 0,081 |
| produktion per kvartal från vårdagjämningen | 52 / 47 / 78 / 89 | 76 / 68 / 87 / 103 |

Mest ökade våren och försommaren (+45 %): kol som förut gick förlorat när
tillväxten var begränsad av kvävet eller den vuxna storleken står nu kvar och
byggs in när näringen räcker. Spridningen mellan fröna är stor (sd 38 %), men
tecknet och storleken är desamma i alla tre.

**Förankring.** Taket 0,20 är mitten av vallens vinterintervall
(`hoglind-2016`), över Martínez-Vilaltas medel på 10 % (örterna högre).
Förrådets roll: `wingler-2016`, `bloom-1985`, `martinezvilalta-2016`.

**Friheter.**

- **Inget golv.** Källan säger att förrådet sällan töms; modellens planta
  tömmer det utan motstånd.
- **Ingen broms i kylan.** Förrådet finns, men inbyggnaden bromsas inte av
  temperaturen. Tillväxtens temperatur ur Peacock (`peacock-1975-I`,
  `peacock-1976`) är *Förslag* (10.7); en första form, en andel `f(T)` av
  förrådet per tick, byggdes och avvisades i 0281 (se Vägval). Följden: på
  vintern bygger modellens planta in sitt förråd om kvävet räcker.
- **Ett förråd, inga organ.** Ingen skillnad mellan stärkelse och socker,
  blad och rot.
- **Taket är en storleksordning,** inte ett mätt tal för modellens
  "växtform".
- Med förvalet i veckotakt räknas både inkomst och tillväxt var sjunde dygn;
  dygnstakt är ett val för milstolparna (användaren 5 december).

**Vägval.** Före 0385 gick allt i ett pass, och fotosyntat som inte byggdes
in samma pass försvann. Förrådet skissades redan 30 november (10.7) som
platsen dit vinterns kol skulle ta vägen när kylan bromsar tillväxten. Den
första formen, `bygg = f(T) · min(förråd, näring, rum)` per tick (0281), var
beroende av tidssteget och byggde in vinterns förråd redan vid 2 °C; toppen
kom i februari–april i stället för sen vår. Den avvisades, och förrådet kom
först i 0385, utan bromsen, när florapasset delades i två takter.

> **Formler för referens.**
> - Förrådet: `förråd += A` (om ljus ≥ andning), annars `förråd −= andning − ljus`;
>   `förråd ≤ 0,20 · m`.
> - Tillväxt: `dm = min(vuxenmassa − m, reserv / n(s), förråd − kol_till_frön)`.

---

## Nuläget i siffror mot verkliga gräsmarker

*Samlad tabell för kapitlets sista sidor eller en faktaruta. Kolumnerna är
olika versioner och, från 0340, en annan värld: `f6-256` ligger vid 48° N
(torus), `oppen6-256` vid 30° N och kontinentaliteten 0,55 (öppen
sexhörning). Ett aktuellt facit efter 0293–0385 i samma värld finns inte;
det är en lucka (se slutrapporten).*

| storhet | verklighet (källa) | p500, 0272, `f6-256` | 0279 | 0295, `f6-256` | 0385, `oppen6-256` |
|---|---|---|---|---|---|
| produktion totalt, g/m²·år | 700–2 000 (`scurlock-2002` tab. 6) | 60 | 140–161 | 231–233 | 83 |
| produktion ovan jord | 197–1 072, medel 508 i fuktig tempererad gräsmark; kall stäpp 69–330, medel 188 (`scurlock-2002` tab. 6) | 14 | 49–57 | 123–125 | ej uppmätt |
| rötternas andel av produktionen | 0,46–0,95 (`scurlock-2002` tab. 5 och text) | 0,76 | 0,65 | ~0,47 (räknat) | — |
| stående massa, g/m² | gräsmark 100–400 (`docs/varldens-skala.md` §9) | 103 | 275–314 | 448–451 | 170 |
| bladarealindex | 4–7 (`monsi-1953` tab. 5) | 0,18 | 0,48–0,54 | 1,83–1,86 | 0,48 |
| ljus vid marken | 2–3 % (`monsi-1953` s. 553) | 91 % | 76–79 % | ~40 % (räknat ur Λ) | ~79 % (räknat ur Λ) |
| vattnets pris, kg/kg | 180–300 (`steduto-2012`) | utan enhet | 200–204 | — | — |
| kväve på land, g/m² | ~700, mest organiskt (`booth-2005` s. 147; markdjup och densitet i omräkningen utan källa) | 10 | 15 | 25–26 | 39 |
| plantor per m² | källa saknas (A8, A9) | 0,08 | 0,10 | — | 0,081 |
| produktionens årstid | topp sen vår–försommar (`wingler-2016` s. 2, 4) | fel fas | jämn | rätt fas (från 0293) | vår högst, men vintern hög |

Läsning för författaren:

- Floran var en tiopotens för gles efter 500-årsförsöket (1/36 av Scurlocks
  medel ovan jord) och har närmat sig med en faktor 4–9 genom vattnets pris
  (0279), MOD17 (0293) och röterisken (0295). Den ligger nu på kall stäpp-nivå
  ovan jord i `f6-256` och under den i den torrare `oppen6-256`.
- Kvävet ligger fortfarande en storleksordning under en verklig mark, eftersom
  humusen saknas (P4; kapitel 16).
- Bladarealindex och ljuset vid marken är det som skiljer mest: beståndet
  sluter sig inte, så skiktningen, skuggans nisch och kronans bas har inget
  att verka på.
- Plantorna når aldrig sin vuxna storlek, och fröna är tio tusen gånger för
  tunga (kapitel 19).

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 17.1 | Modellplantans fack: rot, skott (blad + stam), stående döda, reserv, reproduktionspool, kolförråd, kolpool, med pilar för de två passen | schema | `docs/vaxternas-livscykel.md` §2–3 | måste ritas |
| 17.2 | Ljusets utsläckning: `I/I₀` mot bladarealindex för k = 0,3, 0,5, 0,9; Monsi & Saekis ängar (Λ 4–7, 2–3 % vid marken) och modellens Λ 0,18 / 0,48 / 1,85 markerade | diagram | formel; tal ur `monsi-1953` tab. 5 och tabellen ovan | går att göra |
| 17.3 | Ljuset i skikt: tre plantor av olika höjd i en cell med blad från marken, skikten och varje plantas andel | schema + diagram | `population._ljus_i_skikt` med påhittade plantor | går att göra |
| 17.4 | Kolets väg genom en planta: PAR → fångst → GPP (f(TMIN), f(VPD)) → − Rm → ÷ 1,25 → vattnets tak → förrådet → kropp / frön | flödesschema | 17.3–17.5 | måste ritas |
| 17.5 | MOD17:s dämpningar och andning: f(TMIN), f(VPD), och Rm för blad och rot mot T | diagram | konstanterna i `world.py` rad 518–536 | går att göra |
| 17.6 | Produktionens årstid före och efter 0293 och 0385 (staplar per kvartal) mot Wingler & Hennessys form | diagram | KRONIKA 0293, 0385; `runs/p0293/world_s*.jsonl`, `runs/p0385/jamfor.py` | går att göra |
| 17.7 | Vattnets pris mot ET₀ (linje 180–300 kg/kg) och modellens årsgång för ET₀ | diagram | formel; ET₀ ur världsloggen (`et0_mm_dygn`) | går att göra |
| 17.8 | Kolförrådets årsgång per kg planta, mot Martínez-Vilaltas minimum 46 % av maximum | diagram | kräver sond på `flora_kol` (finns inte i världsloggen) | går att göra, kräver sond |
| 17.9 | Modellen mot facit genom versionerna: produktion ovan jord och bladarealindex, p500 → 0279 → 0295 → 0385, mot Scurlocks intervall (logaritmisk axel) | diagram | tabellen ovan; `docs/vaxternas-livscykel.md` 10.6a | går att göra |
| 17.10 | Floran under 500 år: massa, produktion, egenskaper, kväve, bindning | diagram | `runs/p500/flora_500.png` (sex paneler) | finns |
| 17.11 | Wrights bladekonomi: LMA mot bladens livslängd och kväve, med modellens enda punkt (20 m²/kg) | diagram | `wright-2004` fig. 2 (avbildning kräver tillstånd); modellens punkt | måste ritas |

## Ännu inte i modellen

- **Kronans bas ur kompensationspunkten** (*Beslutat*, väntar på täthet; 10.3,
  10.11b, P6 punkt 5.4): blad i djupare skugga än 3,7 % fälls.
- **Bladekonomin som ärftlig axel** (LMA, *Förslag*, P6 punkt 1): tunna,
  kväverika, kortlivade blad mot sega och långlivade.
- **Bladens lutning** och därmed skillnaden i k mellan gräs och ört.
- **Fotosyntesens och tillväxtens temperatur per planta**; tillväxtens
  broms i kyla (Peacock) är *Förslag* (10.7).
- **Förrådets golv** och dess roll i överlevnad.
- **Vattnet per planta och rotdjupet** (*Beslutat* respektive *Förslag*, §9,
  §10).
- **Fotoperioden** som ljusbudgetens tidsprofil (*Förslag*, 7022).
- **Respiration per kväve** (Reich) när vävnaderna får var sin kvävehalt.
- **Ljus och temperatur per cell** (sluttningar, höjd).

## Källor i kapitlet

- I refs/: `monsi-1953`, `wright-2004`, `ruimy-1995`, `running-2015`,
  `reich-2008`, `steduto-2012`, `allen-1998`, `martinezvilalta-2016`,
  `hoglind-2016`, `gallagher-2015`, `wingler-2016`, `bloom-1985`,
  `vergutz-2012`, `gordon-2000`, `givnish-1982`, `scurlock-2002`,
  `booth-2005`, `noriegagardea-2021`, `morenocuenca-2025`, `proutsos-2022`,
  `new-2002`, `peacock-1975-I`, `peacock-1976`.
- Listade men utan fulltext: Schwinning & Weiner 1998, Weiner 1990 (ingen
  åtkomst), Monteith 1977 (citerad via `ruimy-1995`).
- Saknas och behövs för bokens allmänna text: en lärobok i växtfysiologi för
  fotosyntesens kemi, C3/C4 och klyvöppningarnas reglering; en källa för
  genet och ramet (klonal växtekologi); Tjoelker 2001 och Ryan 1991 finns
  bara som andrahandscitat i `running-2015`.

---

*Motsägelser mellan grunddokumentet och koden, funna under sammanställningen
(för slutrapporten, inte för boken):*

- `docs/vaxternas-livscykel.md` §3.6 anger fortfarande `light_use_efficiency =
  2,4` som ε; sedan 0293 är det MOD17:s εmax 0,86 g C/MJ gånger `gpp_faktor`
  (`population._ljus_full_cell`).
- §2 anger kväve per kg `(1−s)/30 + s/500`; sedan 0290 är den labila halten
  0,020 (`phenotype.NUTRIENT_PER_KG_LABILE`). Kommentaren vid
  `WorldParams.kvave_ur_luften` säger också 3,3 %.
- §3.7 skriver vattnets pris rätt, men 10.6 och §9 har kvar `water_per_kg`.
- §7 och §13 (nuläget, mätpunkterna) är från före 0266 och gäller inte.
- `TODO.md` §1 säger att ljusutnyttjandet kommer ur Ruimy 1995.

---

# Fördjupning 6 december: källunderlag för kapitel 17 (Plants and Light)

Sammanställt 6 december 2026. BibLaTeX-posterna står i `kap17.bib` i samma katalog (67 nya poster, ingen krock med `book-extra.bib` eller `references.bib`; `chapin-2011` står redan i `kap16.bib` från källpasset för kapitel 16 och har ingen post här).

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref eller motsvarande, men ingen text är läst. [ej verifierat mot källan] = sakpåståendet är gängse uppgift eller minneskunskap som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa tal.

**Förbehåll om läsningen.** Tre fulltexter (`hirose-2005`, `dewitte-2010`, `chapin-2003`) är lästa genom ett hämtverktyg som återger sidan med en språkmodell, inte som råtext. Citaten och tabellvärdena ur dem bör ögonkontrolleras mot pdf före tryck. Övriga fulltexter är lästa som råtext (pdf eller XML): `monsi-1953`, `steduto-2012`, `martinezvilalta-2016` (lokala), `arnaudhaond-2012`, `edgeloe-2022`, `baron-2019`, `thornley-2011` (Europe PMC), `field-1998`, `sala-1988`, `scurlock-2001`, `dewit-1958`, `briggs-1914` (OCR), `raes-2012`, samt datafilen i `stefan-2018`.

**Återanvända nycklar** (finns redan, ingen ny post): `monsi-1953`, `monteith-1977`, `scurlock-2002`, `steduto-2012`, `allen-1998`, `martinezvilalta-2016`, `wingler-2016`, `bloom-1985`, `ruimy-1995`, `running-2015`, `reich-2008`, `schwinning-1998`, `weiner-1990`. Posten `monteith-1977` i `references.bib` saknar DOI och fullt namn: DOI är 10.1098/rstb.1977.0140, författaren John Lennox Monteith, häfte 980 (Crossref). `briggs-1912` i `book-extra.bib` är en annan artikel (vissningskoefficienten) och ska inte förväxlas med `briggs-1913` och `briggs-1914` här.

---

## 1. Vad en planta är: genet, ramet och gamla kloner

**Begreppen.** Barrett definierar klonal tillväxt som att föräldragenotyper (*geneter*) bildar vegetativa moduler (*rameter*) som kan växa, fortplanta sig och ofta spridas självständigt, och kallar det den vanligaste formen av asexuell förökning hos blomväxter (`barrett-2015`) [läst sammanfattningen]. Standardverket är Harpers *Population Biology of Plants* (`harper-1977`, 892 s.) [bara bibliografiskt belagd]; att termen genet infördes av Kays och Harper 1974 (`kays-1974`) är gängse uppgift [ej verifierat mot källan]. Van Groenendael m.fl. beskriver klonaliteten som polyfyletisk, starkast företrädd bland enhjärtbladiga, och vanligare i kalla, näringsfattiga och skuggiga miljöer; förbindelsens livslängd och längd samvarierar negativt, vilket ger två strategier: fragmenterande kloner och kompakta, uthålliga (`vangroenendael-1996`) [läst sammanfattningen]. Hur stor andel av floran som är klonal (ofta sägs omkring två tredjedelar av Centraleuropas arter efter `klimes-1997`) har jag inte kunnat läsa [ej verifierat mot källan].

**Ålder och storlek.** De Witte och Stöcklin går igenom metoderna och ger en tabell (tabell 1) över uppskattade åldrar (`dewitte-2010`) [läst i fulltext, via hämtverktyg]:

| art | storlek | uppskattad ålder | ursprunglig källa enligt tabellen |
|---|---|---|---|
| *Festuca rubra* (rödsvingel) | 220 m i diameter | över 1 000 år | Harberd 1961 |
| *Carex curvula* (alpin starr) | 1,6 m | omkring 2 000 år | Steinger m.fl. 1996 |
| *Pteridium aquilinum* (örnbräken) | 489 m | 1 400 år | Oinonen 1967 |
| *Larrea tridentata* (kreosotbuske) | 16,6 m | 11 700 år | Vasek 1980 |
| *Populus tremuloides* (asp) | — | 10 000 år (Kemperman & Barnes 1976), 12 000 år (Ally m.fl. 2008) | |
| *Lomatia tasmanica* | 1 200 m | 43 600 år | Lynch m.fl. 1998 |
| *Pinus longaeva* (ej klonal, jämförelse) | — | omkring 4 800 år | |

Samma översikt varnar: "Age estimates are therefore generally less accurate than estimates of genet size", och förhållandet mellan storlek och ålder är inte alltid linjärt. Åldrarna är nästan alltid storlek delad med årlig tillväxt, inte mätta.

**Pando.** Aspklonen i Utah är belagd genetiskt som en enda individ över ungefär 43,6 hektar (209 stammar provtagna i 50-metersrutnät, sju mikrosatellitloci) (`dewoody-2008`) [läst sammanfattningen]. Antalet stammar anges av eLifes bedömning till omkring 47 000 (`pineau-2024`, eLifes bedömningstext) [läst sammanfattningen]. Den första kvantitativa åldersuppskattningen, ur somatiska mutationer, ger mellan ungefär 12 000 och 37 000 år (`pineau-2024`) [läst sammanfattningen]; arbetet är ett förtryck, och eLifes bedömning 2026 kallar beläggen för klonens ålder "incomplete". Den ofta upprepade uppgiften 80 000 år har jag inte funnit stöd för i någon läst källa [ej verifierat mot källan]. Vikten (omkring 6 000 ton) likaså [ej verifierat mot källan]. `mock-2008` är bakgrund om aspens kloner [bara bibliografiskt belagd].

**Posidonia.** I Medelhavet fann Arnaud-Haond m.fl. samma genotyp av *Posidonia oceanica* i ängar upp till 15 km från varandra. Med klonal tillväxt på 4 cm per år ger det "about 10,000 to several tens of thousands of years"; en räkning på delade genotyper mellan Formentera och Ibiza ger 80 000–200 000 år, vilket författarna själva kallar "an unlikely scenario". Sammanfattningen stannar vid "hundreds to thousands of years" (`arnaudhaond-2012`) [läst i fulltext]. I Shark Bay i Australien sträcker sig en enda polyploid klon av *Posidonia australis* över minst 180 km, "the largest known example of a clone in any environment on earth", med en uppskattad ålder på högst 4 500 år (ängarnas yta omkring 200 km², rhizomtillväxt 0,15–0,35 m per år) (`edgeloe-2022`) [läst i fulltext].

**För kapitlet.** Meningen "In grasses a single genet can spread over a large area and become very old" har stöd i rödsvingeln (220 m, över tusen år) och i alpstarren (2 000 år). Att varje skott lever "a season or two" är inte belagt här [ej verifierat mot källan].

Källor: `harper-1977`, `kays-1974`, `barrett-2015`, `vangroenendael-1996`, `klimes-1997`, `dewitte-2010`, `dewoody-2008`, `mock-2008`, `pineau-2024`, `arnaudhaond-2012`, `edgeloe-2022`.

---

## 2. Ljuset i ett bestånd

**Monsi och Saeki.** Ekvationen står som `I = I₀·e^(−KF)` (s. 553), där F är bladarealindex uppifrån. K låg "largely" mellan 0,3 och 1,5, i två grupper: omkring 0,3–0,5 "almost always in grass formations", över omkring 0,7 "in herb or shrub formations" (s. 553). Tabell 5 (s. 554) ger enskilda bestånd: *Miscanthus sinensis* 1,3 m högt, F 11,1, K 0,31, ljus vid marken 1,3 %; *Miscanthus sacchariflorus* 2,0–2,8 m, F 4,7–7,0, K 0,33–0,37, 0,6–2,0 %; *Petasites japonicus* F 3,1, K 1,4, 0,8 %; *Helianthus tuberosus* F 4,8, K 0,89, 1,7 %; *Sasa nipponica* F 4,9, K 0,78, 0,5 %. Marken i "most of the herbosa" hade 2–3 % av ljuset, bladarealindex "generally 4–7 or higher"; skogar i löv 2 % (gran, bok) till 20 % (tall, björk) efter Geiger (s. 553) (`monsi-1953`) [läst i fulltext]. Lägg märke till att bestånden är höga, täta japanska högörts- och gräsängar, en till tre meter höga, uppmätta vid sin höjdpunkt.

**Hirose 2005.** Monsi och Saeki "published the first mathematical model of canopy photosynthesis". Hirose sammanfattar K som 0,7–1,0 i bestånd med vågräta blad och 0,3–0,5 med upprätta blad. Under fullt ljus blir beståndets fotosyntes störst vid högt bladarealindex och upprätta blad, under svagt ljus vid lågt index och vågräta blad. Teorin byggdes senare ut med direkt och diffust ljus (de Wit 1965, Duncan m.fl. 1967) och med kvävets fördelning: bladens kvävegradient i ett bestånd är ett svar på ljusgradienten. Artikeln togs emot i väst först efter mer än tio år (`hirose-2005`) [läst i fulltext, via hämtverktyg; sammanfattningen också som råtext].

**Bladarealindex i världen.** Den globala sammanställningen (omkring 1 000 uppskattningar från nästan 400 platser, 1932–2000) ger per biom, före och efter att statistiska uteliggare tagits bort (`scurlock-2001`, tabell 6 s. 18) [läst i fulltext]:

| biom | antal | medel ± sd | min–max | efter rensning: medel ± sd | max |
|---|---|---|---|---|---|
| alla | 931 | 5,23 ± 4,08 | 0,002–47,0 | 4,51 ± 2,52 | 12,1 |
| **gräsmark** | 28 | 2,50 ± 2,98 | 0,29–15,4 | **1,71 ± 1,19** | 5,0 |
| öken | 6 | 1,31 ± 0,85 | 0,59–2,84 | 1,31 ± 0,85 | 2,84 |
| tundra | 13 | 2,69 ± 2,39 | 0,18–7,2 | 1,88 ± 1,47 | 5,3 |
| grödor | 88 | 4,22 ± 3,29 | 0,2–20,3 | 3,62 ± 2,06 | 8,7 |
| buskmark | 5 | 2,08 ± 1,58 | 0,4–4,5 | 2,08 ± 1,58 | 4,5 |
| boreal barrskog (städsegrön) | 94 | 3,50 ± 3,34 | 0,48–21,6 | 2,65 ± 1,31 | 6,21 |
| tempererad lövskog (lövfällande) | 187 | 5,12 ± 1,84 | 0,4–16,0 | 5,06 ± 1,60 | 8,8 |
| tempererad barrskog (städsegrön) | 215 | 6,70 ± 5,95 | 0,002–47,0 | 5,47 ± 3,37 | 15,0 |
| tropisk regnskog (städsegrön löv) | 61 | 4,90 ± 1,95 | 1,48–12,3 | 4,78 ± 1,70 | 8,0 |
| våtmark | 6 | 6,34 ± 2,29 | 2,5–8,4 | 6,34 ± 2,29 | 8,4 |
| planteringar | 77 | 8,72 ± 4,32 | 1,55–18,0 | 8,72 ± 4,32 | 18,0 |

Den publicerade artikeln ger samma ytterpunkter (1,3 ± 0,9 för öken, 8,7 ± 4,3 för planteringar, globalt 5,2 → 4,5 efter rensning) och säger att de lägsta värdena finns i "deserts < grasslands < tundra" (`asner-2003`) [läst sammanfattningen]. Chapin anger 3,5 för tempererad gräsmark (efter Gower 2002) (`chapin-2003`, tabell 1) [läst i fulltext, via hämtverktyg].

**Ljus vid marken** [egen räkning, `I/I₀ = e^(−kΛ)` med k = 0,5]: vid Λ = 1,71 (gräsmarkens rensade medel) når 43 % marken; vid 2,5 når 29 %; vid 3,5 når 17 %; vid 5 når 8 %; vid 7 når 3 %. Monsi och Saekis 2–3 % hör alltså till bestånd med Λ 5–7 och inte till en genomsnittlig gräsmark.

Källor: `monsi-1953`, `hirose-2005`, `asner-2003`, `scurlock-2001`, `chapin-2003`.

---

## 3. Fotosyntesens kemi i korthet

**Rubisco.** Enzymet som binder koldioxiden i Calvin–Benson-cykeln. Ellis kallade det 1979 världens vanligaste protein (`ellis-1979`) [bara bibliografiskt belagd]. Bar-On och Milo räknade om: omkring 0,7 Gt Rubisco på land och 0,03 Gt i havet, mer än en tiopotens över Ellis 0,04 Gt; över 90 % sitter i landväxternas blad, där det är omkring 3 % av bladmassan (som de sätter till omkring 30 Gt torrvikt). Men de skriver också att Ellis påstående "was not well established" och att "it is not clear that Rubisco is indeed the most abundant protein in the biosphere" (`baron-2019`) [läst i fulltext]. Långsamheten: den maximala hastigheten i provrör är omkring 3 reaktioner per sekund och enzym vid 25 °C, och den verkliga medelhastigheten på land är omkring 0,03 per sekund, hundra gånger lägre (samma källa) [läst i fulltext]. Att Rubiscos långsamhet och syrefel kan vara en nästan optimal kompromiss hävdas av `tcherkez-2006` [bara bibliografiskt belagd].

**Syrefelet.** Fotorespirationen börjar när Rubisco reagerar med syre i stället för koldioxid och bildar en giftig förening som måste återvinnas; den sänker i dag avkastningen av soja och vete i USA med 36 respektive 20 % enligt en regional modell (`walker-2016`) [läst sammanfattningen]. Ehleringer och Björkman mätte kvantutbytet vid 30 °C: C3-växter 0,0524 mol CO₂ per mol absorberade fotoner i vanlig luft (21 % syre) men 0,0733 i 2 % syre; C4-växter 0,0534 respektive 0,0538, alltså oberoende av syret. C3-växternas utbyte beror starkt på bladtemperaturen och koldioxidhalten, C4-växternas inte (`ehleringer-1977`) [läst sammanfattningen]. Syret kostar alltså C3-bladet 29 % av kvantutbytet vid 30 °C [egen räkning: 1 − 0,0524/0,0733].

**Calvin och C4.** Nobelpriset i kemi 1961 gick till Melvin Calvin "for his research on the carbon dioxide assimilation in plants" (`nobelprize-1961`) [läst i fulltext, prissidan]. Hatch och Slack visade 1966 i sockerrör att mer än 93 % av det bundna kolet efter omkring en sekund satt i malat, aspartat och oxalacetat, alltså fyrkolsyror, och först senare i 3-fosfoglycerat och socker (`hatch-1966`) [läst sammanfattningen]. C4 är en koncentrationsmekanism: anatomi och biokemi som höjer koldioxidhalten kring Rubisco. Den har uppstått oberoende mer än 45 gånger i 19 familjer, först hos gräsen, troligen under oligocen (24–35 miljoner år sedan), under sjunkande koldioxidhalt och ökande torka (`sage-2004`) [läst sammanfattningen]. C4-dominerade gräsmarker bredde ut sig globalt först mot slutet av miocen; C4-gräsens utbredning följer växtsäsongens temperatur (sexton studier), och förklaringen som ges är just kvantutbytets temperaturberoende (`ehleringer-1997`) [läst sammanfattningen].

**Andel.** C4-vegetation täcker 18,8 miljoner km² mot 87,4 för C3, och står för 35,3 Pg C per år eller omkring 23 % av landets bruttoproduktion (`still-2003`) [läst sammanfattningen]. Det är 18 % av den vegeterade ytan [egen räkning]. Att C4-arterna är omkring 3 % av kärlväxtarterna (omkring 7 500 arter) är gängse uppgift [ej verifierat mot källan]. En lärobok för helheten: `lambers-2008` [bara bibliografiskt belagd].

Källor: `ellis-1979`, `baron-2019`, `tcherkez-2006`, `walker-2016`, `ehleringer-1977`, `ehleringer-1997`, `nobelprize-1961`, `hatch-1966`, `sage-2004`, `still-2003`, `lambers-2008`.

---

## 4. Ljusutnyttjandets effektivitet

**Monteith.** 1972 ställde han upp produktionen som en kedja av verkningsgrader från solstrålningen utanför atmosfären till torrsubstansen (`monteith-1972`) [läst artikelns inledning; resten ej]. 1977: torrsubstansproduktionen hos korn, potatis, sockerbetor och äpplen i Storbritannien är starkt korrelerad med den *uppfångade* (intercepted) strålningen, och grödorna bildar "about 1.4 g per MJ solar energy, equivalent to 2.4% efficiency". Brittiska åkergrödor fångar bara omkring 40 % av årets solstrålning (`monteith-1977`) [läst sammanfattningen]. Talet gäller *total* solstrålning. Med PAR som ungefär hälften blir det omkring 2,8–3,3 g per MJ PAR [egen räkning, PAR-andel 0,43–0,50], vilket är kapitlets "about three grams". Monteiths två tal ger också energiinnehållet 17 kJ per g torrsubstans [egen räkning: 0,024 / 1,4·10⁻³].

**Spridningen.** Ruimy m.fl. 1994 lät verkningsgraden bero på biomet och fick global NPP på omkring 60 Gt C per år, men biomens medel stämde inte med fältdata (regnskogen för låg, odlingarna för höga) (`ruimy-1994`) [läst sammanfattningen]. I jämförelsen av tolv globala modeller bestämdes den rumsliga variationen i NPP inom en modell av det absorberade ljuset och skillnaderna mellan modeller av ljusutnyttjandet, och de två kompenserade varandra så att globala NPP hamnade inom "generally accepted values" (`ruimy-1999`) [läst sammanfattningen].

**Den teoretiska gränsen.** Zhu, Long och Ort: den högsta möjliga omvandlingen av solenergi till biomassa är 4,6 % för C3 vid 30 °C och 380 ppm koldioxid, och 6 % för C4; C4:s fördel försvinner när koldioxidhalten närmar sig 700 ppm (`zhu-2008`) [läst sammanfattningen]. Monteiths 2,4 % är alltså ungefär hälften av det teoretiska taket för C3 [egen räkning]. Modellens MOD17-tal, 0,86 g C per MJ absorberad PAR eller 1,95 g torrsubstans, motsvarar 3,3 % av absorberad PAR och omkring 1,4–1,7 % av total solstrålning [egen räkning, 17 kJ/g, PAR-andel 0,43–0,50], men det är brutto före andningen och därför inte direkt jämförbart med Monteiths netto.

**Ljusmättnad.** Bland vägarna att höja verkningsgraden nämns "improving the display of leaves in crop canopies to avoid light saturation of individual leaves" (`zhu-2010`) [läst sammanfattningen]; `long-2006` räknar sex sådana vägar som tillsammans kunde höja omvandlingen med omkring 50 % [läst sammanfattningen]. Mekanismen bakom, att ett enskilt C3-blad mättas vid en bråkdel av fullt solljus medan ett bestånd med blad i många skikt och vinklar fortsätter nästan linjärt, är just Monsi och Saekis resultat om upprätta blad och högt bladarealindex (`hirose-2005`). Vid vilken andel av fullt solljus ett blad mättas (ofta sägs en fjärdedel) har jag inte läst [ej verifierat mot källan].

Källor: `monteith-1972`, `monteith-1977`, `ruimy-1994`, `ruimy-1999`, `zhu-2008`, `zhu-2010`, `long-2006`.

---

## 5. Respirationen

**Två poster.** McCree mätte 1970 andningen hos vitklöver och fann `R = k·P + c·W`, där R är dygnets andning, P dygnets bruttofotosyntes och W plantans massa (alla i CO₂), med k = 0,25 och c = 0,015 per dygn (`mccree-1970`, återgiven i `thornley-2011`, ekv. 1 och texten därefter) [läst i fulltext hos Thornley 2011; originalet ej läst]. Tolkningen att den första termen är tillväxtens kostnad och den andra underhållets går tillbaka på Pirt 1965 och `thornley-1970` (enligt `thornley-2011`) [originalet bara bibliografiskt belagt]. Penning de Vries räknade ut kostnaderna biokemiskt: `penningdevries-1974` för biosyntesen [bara bibliografiskt belagd] och `penningdevries-1975` för underhållet. Där står att de viktigaste underhållsprocesserna är proteinomsättningen och den aktiva transporten som håller jonhalterna; bladens proteiner omsätts med omkring 100 mg per g protein och dygn, vilket kostar 7–13 mg glukos per g torrvikt och dygn, och jonerna 6–10 mg; summan är *lägre* än uppmätt underhållsrespiration (`penningdevries-1975`) [läst sammanfattningen]. Amthor sammanfattar trettio år: den enklaste ramen delar andningen i tillväxt och underhåll, en mer allmän knyter den till varje process den försörjer (biosyntes, transport av fotosyntat, jonupptag, kväveassimilation) (`amthor-2000`) [läst sammanfattningen].

**Kritiken.** Thornley själv skriver 2011 att uppdelningen är ett grepp snarare än biologi: "it is mistaken to interpret his second coefficient as a maintenance requirement", eftersom samma processer pågår i en växande och en vilande växt. Hans modell utan underhållspost ger kvoten andning genom bruttofotosyntes 0,4 vid jämvikt (`thornley-2011`, sammanfattningen och inledningen) [läst i fulltext].

**Hur mycket andas bort.** Waring, Landsberg och Williams fann i tolv skogar (Oregon, New South Wales, Massachusetts, Nya Zeeland) att NPP/GPP var 0,47 ± 0,04 (`waring-1998`) [läst sammanfattningen]. DeLucia m.fl. fann i 60 datapunkter ur 26 arbeten lutningen 0,53 men värden från 0,23 till 0,83; mer än hälften av studierna hade inte skattat GPP oberoende av NPP, och kvoten sjönk med beståndets ålder (`delucia-2007`) [läst sammanfattningen]. Collalti och Prentice: över 200 studier, medel 0,46 men standardavvikelse 0,12 och spann 0,22–0,79, "too large to be disregarded"; samtidigt finns acklimatisering som stabiliserar kvoten, så andningen bör inte modelleras oberoende av GPP (`collalti-2019`) [läst sammanfattningen]. Alla tre gäller skog; för gräsmark har jag ingen läst källa.

**Mot modellen.** MOD17:s `NPP = 0,8·(GPP − Rm)` lägger tillväxtens kostnad som en fjärdedel av NPP. McCrees k = 0,25 är en fjärdedel av *bruttofotosyntesen*, alltså en annan bas; de två ska inte blandas ihop i texten.

Källor: `mccree-1970`, `thornley-1970`, `thornley-2011`, `penningdevries-1974`, `penningdevries-1975`, `amthor-2000`, `waring-1998`, `delucia-2007`, `collalti-2019`.

---

## 6. Nettoprimärproduktion

**Jorden.** Field m.fl. kopplade en landmodell (CASA) och en havsmodell: 104,9 Pg C per år, varav land 56,4 (53,8 %) och hav 48,5. Landets delar (tabell 1, Pg C per år): tropisk regnskog 17,8; savanner 16,8; odlad mark 8,0; barr- och lövblandskog 3,1; städsegrön barrskog 3,1; fleråriga gräsmarker 2,4; lövfällande lövskog 1,5; lövfällande barrskog 1,4; buskar med bar mark 1,0; tundra 0,8; öken 0,5 (`field-1998`, löptexten och tabell 1) [läst i fulltext]. Tabellen ger totaler, inte per ytenhet.

**Per biom** (g torrsubstans per m² och år, total NPP; `chapin-2003`, tabell 1, som anger `saugier-2001` som källa) [läst i fulltext via hämtverktyg, andrahandsuppgift om Saugier]:

| biom | NPP, g TS/m²·år | säsong, dygn | bladarealindex |
|---|---|---|---|
| tropisk skog | 2 500 | 365 | 6,0 |
| tempererad skog | 1 550 | 250 | 6,0 |
| boreal skog | 380 | 150 | 3,5 |
| medelhavsbuskmark | 1 000 | 200 | 2,0 |
| tropisk savann och gräsmark | 1 080 | 200 | 5,0 |
| **tempererad gräsmark** | **750** | 150 | 3,5 |
| öken | 250 | 100 | 1,0 |
| arktisk tundra | 180 | 100 | 1,0 |
| grödor | 610 | 200 | 4,0 |

Chapins poäng med tabellen: NPP per år skiljer fjortonfalt mellan biomen, men per dygn av växtsäsong och per bladyta bara 3,3-falt. Whittakers egna tal (`whittaker-1975`, `whittaker-1975b`) har jag inte kunnat läsa [bara bibliografiskt belagda]; de gängse värdena därifrån (tempererad gräsmark 600, savann 900, tropisk regnskog 2 200, tundra 140, öken 90 g/m²·år) är [ej verifierat mot källan]. `chapin-2011` är läroboken [bara bibliografiskt belagd].

**Gräsmarken och regnet.** Sala m.fl. använde skördedata från 9 500 platser i centrala USA, sammanförda till regioner (MLRA; 100 stycken av frihetsgraderna att döma). För medelår:

> `ANPP = −34 + 0,6 · APPT`, r² = 0,90 (F₁,₉₈ = 935, P < 0,01),

med ANPP i g per m² och år ovan jord och APPT årsnederbörden i mm. Samma sak skriven som Noy-Meirs modell: `ANPP = 0,6 · (APPT − 56)`, "where 0.6 represents the average water-use efficiency". Inga andra klimatvariabler (potentiell avdunstning, temperatur) förbättrade modellen. På platsnivå tillkommer markens vattenhållande förmåga: `ANPP = 32 + 0,45·APPT − 352·WHC + 0,95·WHC·APPT` (R² = 0,67), där WHC är 0,05–0,2 som andel av markens torrvikt; under 370 mm är sandjord mer produktiv än lerjord, över 370 mm tvärtom (den omvända texturhypotesen) (`sala-1988`, s. 42–43) [läst i fulltext]. Räkneexempel [egen räkning]: 200 mm ger 86 g/m², 400 mm 206, 600 mm 326, 800 mm 446 g/m² ovan jord.

**Mellan år och mellan biom.** Knapp och Smith (elva LTER-platser, i medel tolv år): störst mellanårsvariation i ANPP i gräsmarker och gamla åkrar, minst i skog; över kontinenten följer ANPP nederbörden, men variationen i ANPP följer inte variationen i nederbörd, och de mest dynamiska biomen svarar starkare på våta år än på torra (`knapp-2001`) [läst sammanfattningen]. Huxman m.fl.: regnutnyttjandet (ANPP per mm) sjunker över biomen när nederbörden ökar, men under varje plats torraste år konvergerar öknar, gräsmarker och skogar mot samma högsta värde, det som är typiskt för torra ekosystem (`huxman-2004`) [läst sammanfattningen]. Talet för det gemensamma maximumet står inte i sammanfattningen [ej verifierat mot källan].

**Mot modellen.** Salas linje är det närmaste ett facit som går att räkna mot direkt: modellvärldens årsnederbörd ger en förväntad produktion ovan jord. Jag har inte gjort den räkningen (den kräver nederbörden ur en körning).

Källor: `field-1998`, `saugier-2001`, `chapin-2003`, `chapin-2011`, `whittaker-1975`, `whittaker-1975b`, `sala-1988`, `knapp-2001`, `huxman-2004`, `scurlock-2002`.

---

## 7. Vatten mot kol

**Dilemmat.** Klyvöppningarna "regulate the flow of gases in and out of leaves" och anpassar sig på alla tidsskalor från minuter till årtusenden (`hetherington-2003`) [läst sammanfattningen]. Teorin för optimal reglering, att bladet ska hålla marginalkostnaden i vatten per vunnet kol konstant över dagen, är `cowan-1977` [bara bibliografiskt belagd]. Uppgifterna att 300·10¹⁵ g koldioxid och 35·10¹⁸ g vattenånga passerar klyvöppningarna varje år tillskrivs Hetherington och Woodward i en senare översikt, men jag har bara sett det i en sökträff [ej verifierat mot källan]. `lawson-2014` behandlar hur snabbt klyvöppningarna hinner följa ljuset [läst sammanfattningen].

**Briggs och Shantz.** I Akron, Colorado, odlade de växter i förslutna zinkkärl med 115 kg jord, vägda två till tre gånger i veckan, och mätte "water requirement": upptaget vatten delat med producerad torrsubstans. Sammanfattningen (s. 57–62) (`briggs-1914`) [läst i fulltext, OCR]:

- 44 arter och sorter 1912, 55 år 1913; det svala året 1912 gav 77 % av vattenbehovet 1911 och 1913.
- Sädesslagen "fall rather naturally into two sections": lågt behov (hirs, sorghum, majs), från 261 för Kursk-hirs till 468 för sudangräs, och högt behov (vete, korn, havre, råg, lin), från 473 för Turkey-vete till 905 för lin (s. 61).
- Med prosohirs som 1: hirs 1,06; sorghum 1,10; majs 1,26; vete 1,76; korn 1,83; havre 2,04; råg 2,34; ris 2,42; lin 3,38.
- Av vilda växter har amaranter, buffelgräs och gramagräs, portlak och rysk tistel lågt behov "and compare favorably with millet and sorghum".
- Det skärmade försöksburen sänkte både strålningen och vattenbehovet med omkring 20 %.

En samtida recension ger medeltalen: hirs 310, sorghum 322, majs 368, sockerbeta 397, vete 513, korn 534, havre 597, lusern 831 (Botanical Gazette 59:70, 1915) [läst i fulltext, recensionen; talen 310 och 831 återfinns i originalets OCR-tabell]. `briggs-1913` är den första rapporten, från 1910–1911 [bara bibliografiskt belagd].

Iakttagelse [egen, ej i källan]: den "naturliga" tudelningen är C3 mot C4. Hirs, sorghum, majs, sudangräs, amaranter, buffel- och gramagräs, portlak och rysk tistel är alla C4-växter; Briggs och Shantz sorterade dem ett halvsekel innan Hatch och Slack beskrev mekanismen. Att de nämnda arterna är C4 är gängse uppgift [ej verifierat mot källan].

**Molekyler** [egen räkning ur Briggs och Shantz, med 44 % kol i torrsubstansen efter `vergutz-2012`]: 513 kg vatten per kg vete är 28 500 mol vatten per 36,6 mol kol, alltså omkring 780 vattenmolekyler per bunden kolatom; hirsens 310 ger omkring 470. För CAM-växter i Panama mättes 54 g vatten per g torrsubstans (*Aloe vera*) upp till 496 (en C3-CAM-art av *Clusia*) (`winter-2005`) [läst sammanfattningen]; 54 g/g är omkring 80 molekyler per kolatom [egen räkning].

**De Wit 1958.** Han räknade om Briggs och Shantz data och egna nederländska. Två lagar (avsnitt 2.4, s. 58) (`dewit-1958`) [läst i fulltext]:

- I klimat med mycket solsken: `P = m · W / E₀`, där P är torrsubstansen, W transpirationen och E₀ avdunstningen från fri vattenyta. På Great Plains är m = 20,7 för sorghum, 11,5 för vete och 5,5 för lusern (g torrsubstans · mm per kg vatten och dygn), eller 207, 115 och 55 kg per hektar och dygn.
- I klimat med lite solsken: `P = n · W`, oberoende av avdunstningen. I Nederländerna är n = 6,1 för betor, 3,4 för ärter och 2,6 för havre (g per kg vatten).
- Allmänt `P = y · W · E₀^(−x)`, med x omkring 1 på Great Plains och omkring 0 i Nederländerna.
- m och n är "at first approximation independent of weather, nutrient level of the soil and availability of water", så länge näringsnivån inte är "too low".

De nederländska n-värdena ger 164 kg vatten per kg torrsubstans för betor, 294 för ärter och 385 för havre [egen räkning: 1000/n].

**Tanner och Sinclair, och AquaCrop.** FAO 66 anger själv härledningen: vattenproduktivitetens konstans "has been demonstrated already in early studies of, among others, de Wit (1958) and was further advanced in studies by Tanner and Sinclair (1983), Hsiao and Bradford (1983) and Steduto et al. (2007)" (`steduto-2012`, s. 23–24) [läst i fulltext]. Ekvation 5 (s. 24) är `WP* = B / Σ(Tr/ETo)` vid en given koldioxidhalt, och WP* är "nearly constant for a given crop when mineral nutrients are not limiting, regardless of water stress except for extremely severe cases". Normeringen med ETo valdes framför ångtrycksbristen (VPD), som är den vanliga i litteraturen. Tanner och Sinclair själva: kapitlets centrala fråga är kvoten mellan biomassa och evapotranspiration och dess variabilitet (`tanner-1983`) [läst sammanfattningen]; kvoten mellan produktivitet och vattenförlust "was very conservative" och det finns få variabler att påverka den med (`sinclair-1984`) [läst sammanfattningen]. Att deras form är `B = k·T/VPD` är gängse uppgift [ej verifierat mot källan]. Steduto, Hsiao och Fereres visar på bladnivå att den normerade produktiviteten är proportionell mot luftens koldioxidhalt (`steduto-2007`) [läst sammanfattningen].

**Talen för WP\*.** AquaCrops referensmanual: "C4 crops with a WP* of 30–35 g/m² (or 0.30–0.35 ton per ha) and C3 crops with a WP* of 15–20 g/m²"; vissa baljväxter under 15 (`raes-2012`, kap. 3, s. 3-85) [läst i fulltext]. I FAO 66 står intervallet 14–20 g/m² i avsnittet om *tef*, som de värden två studier kom fram till för tef, "similar to values common for C3 species but much lower than the 30 g/m² found for other C4 species"; de allmänna värdena gäller grödor med optimal näring, 150–250 kg N per hektar (`steduto-2012`, s. 240) [läst i fulltext]. För majs justerades WP* för luftens koldioxidhalt från 32,4 g/m² år 1990 till 33,7 år 2000 (samma källa, majsavsnittet) [läst i fulltext].

Källor: `hetherington-2003`, `cowan-1977`, `lawson-2014`, `briggs-1913`, `briggs-1914`, `winter-2005`, `dewit-1958`, `tanner-1983`, `sinclair-1984`, `steduto-2007`, `steduto-2012`, `raes-2012`.

---

## 8. Kolförrådet

**Hur mycket.** Martínez-Vilalta m.fl.: icke-strukturella kolhydrater är omkring 10 % av torr växtbiomassa, högst i blad och lägst i stammar; halterna är högst och mest varierande hos örter och i barrträdens barr; säsongens minimum är 46 ± 2 % av maximum i medel över organ, lika mellan biom och växttyper, utom att städsegröna arter har högre minimum än örter (`martinezvilalta-2016`, sammanfattningen och resultatdelen) [läst i fulltext, lokalt]. Någon enkel procentsats "örter mot träd" ger artikeln inte i de delar jag läst.

**Ekonomin.** Chapin, Schulze och Mooneys översikt skiljer tre slag av lagring: ackumulation (det som blir över när tillgången överstiger behovet), reservbildning (som konkurrerar med tillväxten om resurserna) och återvinning (ur åldrande vävnad) (`chapin-1990`) [bara bibliografiskt belagd; indelningen ej verifierad mot källan]. Kapitlet har redan `bloom-1985` för den ekonomiska tanken.

**Fruktaner.** Hendry: generna för fruktansyntes har uppstått flera gånger; de fruktanrika blomväxtfamiljerna (bland dem gräsens och korgblommigas ordningar) uppstod i ett smalt fönster från oligocen till mellersta miocen (30–15 miljoner år sedan), samtidigt som säsongsregn och längre torrperioder. Dagens fruktanflora hör till tempererade och subtropiska trakter med säsongsvis eller sporadiskt regn "and not with regions of low temperatures", och han argumenterar för att fruktanernas naturliga funktion är att hålla tillväxten uppe under vattenbrist (`hendry-1993`) [läst sammanfattningen]. Att omkring 15 % av blomväxtarterna lagrar fruktaner är gängse uppgift efter samma källa [ej verifierat mot källan]. Biokemin: `pollock-1991` [bara bibliografiskt belagd].

**Återväxt efter bete.** Två fältnära mätningar går emot föreställningen att återväxten bärs av förrådet:

- Richards och Caldwell (två tuvgräs av släktet *Agropyron*): kolet ur reserverna översteg det samtidigt fotosyntetiserade kolet bara under 2,5 dygn efter avbetningen, när återväxten var som snabbast; när tillväxtpunkterna tagits bort, "the usual case" vid bete, vägde fotosyntesen genast tyngre. Skillnaderna i återväxt mellan och inom arter korrelerade inte med kolhydrathalter eller förrådens storlek; det som begränsar är meristemen (`richards-1985`) [läst sammanfattningen].
- Schnyder och de Visser (engelskt rajgräs, hårt avbetat, ¹³C- och ¹⁵N-märkning): "Carbohydrate reserves were an insignificant source of C for tiller growth after d 1". Reserverna var den dominerande *kväve*källan i omkring tre dygn, och omkring 60 % av reservkolet under de två första dygnen kom som aminosyror (`schnyder-1999`) [läst sammanfattningen].

`morvanbertrand-2001` behandlar fruktanerna i bladslidor och växande bladbaser vid samma återväxt [bara bibliografiskt belagd].

Källor: `martinezvilalta-2016`, `chapin-1990`, `bloom-1985`, `hendry-1993`, `pollock-1991`, `richards-1985`, `schnyder-1999`, `morvanbertrand-2001`.

---

## 9. Whittakers biomdiagram

**Källorna.** Originalet är `whittaker-1975` (2 uppl., Macmillan, 385 s.) [bara bibliografiskt belagd]; vilken figur diagrammet är där har jag inte kunnat se [ej verifierat mot källan]. Den version som i dag ritas om är figur 5.5 i `ricklefs-2008` (kapitel 5, "The biome concept") [bara bibliografiskt belagd], digitaliserad i R-paketet plotbiomes: figuren importerades ur pdf via Inkscape och PostScript, och polygonernas hörn lagrades som årsmedeltemperatur (°C) och årsnederbörd (cm) (`stefan-2018`, README och `html/Whittaker_biomes_dataset.Rmd`) [läst i fulltext]. Paketet har MIT-licens (DESCRIPTION), så datat kan användas för en egen ritning med hänvisning; själva figuren hos Ricklefs är upphovsrättsskyddad, och gränserna är alltså avlästa ur en lärobok och inte Whittakers egna tal.

**Gränserna.** Jag har läst datafilen `data/Whittaker_biomes.rda` (775 hörnpunkter, nio biom). Varje bioms yttre ram [läst ur datat; ramarna är polygonernas min och max, inte själva gränslinjerna]:

| biom (paketets namn) | temperatur, °C | nederbörd, mm/år |
|---|---|---|
| Tundra | −15,6 till −4,1 | 20–1 080 |
| Boreal forest | −6,7 till 4,4 | 190–2 010 |
| Temperate grassland/desert | −10,2 till 17,9 | 0–530 |
| Woodland/shrubland | −10,2 till 19,1 | 20–1 260 |
| Temperate seasonal forest | −0,7 till 19,2 | 380–2 350 |
| Temperate rain forest | 3,2 till 20,6 | 1 610–3 430 |
| Subtropical desert | 14,1 till 30,0 | 0–1 000 |
| Tropical seasonal forest/savanna | 17,9 till 29,6 | 530–2 810 |
| Tropical rain forest | 19,2 till 28,5 | 2 350–4 440 |

Hela diagrammet spänner −15,6 till 30,0 °C och 0 till 4 440 mm. För en egen figur räcker det att läsa in de 775 punkterna (filen är en vanlig R-datafil; jag avkodade den utan R).

**Mot modellen.** Referensvärlden vid 30° N hamnar, om den har under omkring 500 mm, i "Temperate grassland/desert" eller "Subtropical desert" beroende på årsmedeltemperaturen (gränsen går vid ungefär 14–18 °C i datat). Det är en läsning av ramarna ovan, inte en prövning mot modellens klimat.

Källor: `whittaker-1975`, `ricklefs-2008`, `stefan-2018`.

---

## Nycklar: läst eller inte

**Läst i fulltext (råtext):** `monsi-1953`, `steduto-2012`, `martinezvilalta-2016` (lokala pdf), `arnaudhaond-2012`, `edgeloe-2022`, `baron-2019`, `thornley-2011`, `field-1998`, `sala-1988`, `scurlock-2001`, `dewit-1958`, `briggs-1914` (OCR), `raes-2012`, `stefan-2018` (dokumentation och data), `nobelprize-1961` (prissidan).

**Läst i fulltext genom hämtverktyg (kontrollera citaten mot pdf):** `hirose-2005`, `dewitte-2010`, `chapin-2003` (tabell 1).

**Läst sammanfattningen:** `barrett-2015`, `vangroenendael-1996`, `dewoody-2008`, `pineau-2024` (plus eLifes bedömning), `asner-2003`, `hatch-1966`, `sage-2004`, `still-2003`, `ehleringer-1977`, `ehleringer-1997`, `walker-2016`, `monteith-1977`, `monteith-1972` (inledningen), `ruimy-1994`, `ruimy-1999`, `zhu-2008`, `zhu-2010`, `long-2006`, `penningdevries-1975`, `amthor-2000`, `waring-1998`, `delucia-2007`, `collalti-2019`, `knapp-2001`, `huxman-2004`, `hetherington-2003`, `lawson-2014`, `tanner-1983`, `sinclair-1984`, `steduto-2007`, `winter-2005`, `hendry-1993`, `richards-1985`, `schnyder-1999`.

**Bara bibliografiskt belagd (ej läst):** `harper-1977`, `kays-1974`, `klimes-1997` (svagt belagd, utan sidtal), `mock-2008`, `ellis-1979`, `tcherkez-2006`, `lambers-2008`, `mccree-1970` (innehållet via `thornley-2011`), `thornley-1970`, `penningdevries-1974`, `saugier-2001` (talen via `chapin-2003`), `chapin-2011` (posten i `kap16.bib`), `whittaker-1975`, `whittaker-1975b`, `cowan-1977`, `briggs-1913`, `chapin-1990`, `morvanbertrand-2001`, `pollock-1991`, `ricklefs-2008`.

**Poster med ofullständiga uppgifter:** `monteith-1972`, `kays-1974`, `richards-1985` har bara första sidan belagd; `still-2003` saknar artikelnummer; `klimes-1997` saknar sidtal; `saugier-2001` saknar redaktörer; `ricklefs-2008` saknar förlagsort; `mccree-1970` har en titelvariant.

---

## Kapitlets `\note{source needed ...}`

| not i kapitlet | kan lösas med | läge |
|---|---|---|
| `source needed: clonal plant ecology, genet and ramet` (17.1) | `barrett-2015` för definitionen; `dewitte-2010` (tabell 1) för stora och gamla gräskloner; `harper-1977` som standardverk | löst; Harper är oläst, Barrett bara sammanfattningen |
| `source needed: a plant physiology textbook, C3 and C4` (17.3) | `baron-2019` (Rubisco), `hatch-1966` och `sage-2004` (C4), `ehleringer-1977` (varför C4 lönar sig i värme), `still-2003` (andelen); `lambers-2008` som lärobok | löst med primärkällor; läroboken är oläst |
| `source needed: stomatal physiology` (17.4) | `hetherington-2003`; `briggs-1914` och `dewit-1958` för vattnets pris i mätta tal; `cowan-1977` för optimeringen | delvis: meningen om att växten stänger klyvöppningarna när marken torkar har ingen läst källa utöver `allen-1998` (Ks) och `steduto-2012` |

De två övriga noterna (bildens bladtjocklek; tabellens kolumner ur olika versioner) är inte källfrågor.

---

## Påståenden jag inte lyckades belägga

1. Andelen klonala arter i en flora (`klimes-1997` oläst; sidtalen obelagda).
2. Att termerna genet och ramet går tillbaka på `kays-1974` respektive äldre litteratur.
3. Pandos ålder 80 000 år och vikt 6 000 ton.
4. Att ett grässkott lever "a season or two".
5. C4-arternas andel av arterna (omkring 3 %, 7 500 arter); `sage-2004` är bara läst i sammanfattningen.
6. Vid vilken temperatur C4 går om C3 i kvantutbyte (sammanfattningen i `ehleringer-1977` ger likhet vid 30 °C, inte en korsningspunkt).
7. Vid vilken andel av fullt solljus ett C3-blad mättas.
8. Monteiths 1972 och Ruimys 1994 tal per biom (bara sammanfattning respektive inledning lästa).
9. McCrees och Thornleys original från 1970, och Penning de Vries byggkostnader per ämnesklass (g produkt per g glukos); `amthor-2000` ligger bakom betalvägg.
10. Whittakers egna NPP-tal per biom och vilken figur biomdiagrammet är i `whittaker-1975`.
11. Det gemensamma högsta regnutnyttjandet i `huxman-2004`.
12. De globala flödena genom klyvöppningarna och klyvöppningarnas andel av bladytan (`hetherington-2003` bara i sammanfattning).
13. Formen `B = k·T/VPD` hos `tanner-1983`, och gängse lärobokstal för transpirationskvoten hos C3, C4 och CAM (jag ger i stället mätta tal ur `briggs-1914` och `winter-2005`).
14. Tredelningen ackumulation, reservbildning, återvinning i `chapin-1990` (förlaget gav 403; en öppen kopia fanns bara på en server med ogiltigt certifikat, som jag inte hämtade från).
15. Att omkring 15 % av blomväxtarterna lagrar fruktaner.
16. NPP/GPP för gräsmark; alla tre källorna gäller skog.

---

## Ställen där kapitlets text säger mer än källorna

1. **Tabell 17-facit, "leaf area index 4–7" och "light at the ground 2–3 %" som verklig gräsmark.** Det är Monsi och Saekis en till tre meter höga japanska ängar på höjdpunkten. Den globala sammanställningen ger gräsmark 1,7 ± 1,2 (rensat; 2,5 ± 3,0 orensat, högst 5,0 efter rensning) (`scurlock-2001`, tabell 6), och Chapin anger 3,5. Vid Λ 1,7 når 43 % av ljuset marken. Modellens 1,8–1,9 vid 48° N ligger alltså *på* gräsmarkernas globala medel, och 0,5 vid 30° N inom spannet (0,29–5,0). Slutavsnittets "the leaf area a tenth or less, and most of the light reaches the ground" bör skrivas om: avståndet finns mot en tät fuktig äng, inte mot gräsmark i allmänhet.
2. **"A meadow is darker than a forest."** Källan säger att mörkret i örtbestånd "can often exceed that in lignosa" och ger skogen 2–20 %; ängarnas 2–3 % är lika mörkt som de mörkaste skogarna (gran, bok), inte mörkare än skog i allmänhet.
3. **Monteith: "about three grams of dry matter per megajoule of absorbed photosynthetically active light, nearly constant across crops and seasons".** Monteith 1977 anger 1,4 g per MJ *total* solstrålning som *fångats upp* (intercepted), för fyra grödor i Storbritannien. Tre gram per MJ PAR är en omräkning, och "absorbed" är inte Monteiths ord. Nu citeras han dessutom i andra hand; `monteith-1977` finns i `references.bib`.
4. **`\parencite[eq.~5, p.~240]{steduto-2012}`** slår ihop två ställen: ekvation 5 står på s. 24, talen på s. 240. Och på s. 240 är "14 to 20 g/m²" tefens uppmätta värden, som sägs likna C3-arternas; det är inte utskrivet som C3-intervallet. Det uttryckliga intervallet är 15–20 för C3 och 30–35 för C4 i `raes-2012` (s. 3-85). Modellens 17 ligger rätt i båda läsningarna.
5. **"a temperate plant spends 180 to 300 kilograms of water on a kilogram of dry matter".** Det är en egen omräkning (WP* 17, ETo 3–5 mm per dygn), inte ett tal i FAO 66. Mätta tal: 164–385 i Nederländerna (`dewit-1958`, ur n för betor, ärter, havre), men 473–905 för C3-säd i Colorado och 261–468 för C4 (`briggs-1914`). Tabellraden "water per dry matter 180–300" bör märkas som räknad, eller bytas mot de mätta spannen.
6. **Normeringen med ETo som allmän regel.** De Wit fann att produktionen per transpirerat vatten skalar med avdunstningen bara i soliga, torra klimat (exponenten x ≈ 1), medan den i Nederländerna var oberoende av avdunstningen (x ≈ 0). Meningen att priset är "cheap on a cool spring day, dear on a dry summer one" följer AquaCrop men har alltså ett känt förbehåll för molniga, fuktiga klimat.
7. **"Growth respiration ... about a quarter of the new biomass".** Stämmer med MOD17. Om McCree tas in i fördjupningen: hans 0,25 är en fjärdedel av bruttofotosyntesen, en annan bas.
8. **Förrådet "carry regrowth in spring" och betets återväxt.** Winglers mening gäller vårens tillväxt. För återväxt efter avbetning visar `richards-1985` och `schnyder-1999` att kolhydratförrådet bär högst ett par dygn; kväve ur reserverna och meristemen betyder mer. Om fördjupningen vill säga att förrådet bär återväxten efter bete saknas stöd.
9. **Fruktaner och kyla.** Kapitlet knyter fruktanerna till kylan (efter `wingler-2016`, som handlar om tempererad vall). Hendry hävdar att fruktanfloran biogeografiskt hör ihop med säsongstorka "and not with regions of low temperatures". De två utesluter inte varandra, men "in grasses mostly fructans" gäller tempererade (C3) gräs, inte gräs i allmänhet [det sista ej verifierat mot källan].
10. **"Rubisco" som världens vanligaste protein** (om fördjupningen vill skriva det): Bar-On och Milo, som höjde skattningen till 0,7 Gt, skriver själva att det inte är klarlagt.
