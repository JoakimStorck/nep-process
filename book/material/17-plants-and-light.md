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
