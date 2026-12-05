# 14 Klimatet — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Hur blir ett klimat ur en position på klotet? Läsaren ska förstå att solens
gång är ren astronomi, att temperaturen och molnen bara kan läsas av ur
mätningar, att nederbörden knappt alls går att förutsäga ur läget — och att
det som driver vattnet tillbaka upp i luften är en energibudget som
Penman–Monteith räknar ut.

*Allmänt om modellens klimat:* klimatet är **en skalär i tiden för hela
regionen** plus en statisk höjdmodifierare per cell (`docs/varldens-skala.md`
3; `world.py` `_update_temperature`). Det räknas i världspasset, som går en
gång per simulerat dygn även sedan ticken blev en timme (0398;
`PopParams.takt_varld_dygn = 1`). Klimatet har alltså ingen dygnsgång i
temperaturen; dygnets spann används bara som indata till avdunstningen och
tillväxten. *Byggt.*

## 14.1 Solen och årstiden

**I naturen.** Instrålningen vid atmosfärens topp bestäms helt av
astronomin: solkonstanten (0,0820 MJ m⁻² min⁻¹), avståndet till solen (som
varierar några procent över året), solens deklination och breddgraden
(FAO-56, `allen-1998`, ekv. 21–25, s. 46). Årstiderna kommer av
axellutningen, 23,44°: solens deklination vandrar mellan ±23,44° och ändrar
både solhöjden och dagslängden (ekv. 24–25, 34). Vid marken når bara en del
fram; den bestäms framför allt av molnen och beskrivs klassiskt med
Ångström–Prescotts samband mellan globalstrålningen och andelen soltimmar,
med FAO:s förvalda konstanter 0,25 och 0,50 (ekv. 35, s. 50). Av
globalstrålningen är omkring 43–45 % fotosyntetiskt aktiv (PAR, 400–700 nm):
0,433 ± 0,044 i åtta års mätningar vid Lindenberg (`morenocuenca-2025`,
sammanfattningen), 0,446 i Grekland (`proutsos-2022`), 0,40–0,55 i
litteraturen (`noriegagardea-2021`). Molnen styr också dygnets
temperaturspann: de minskar det med 25–50 % mot klara dagar och bestämmer
spannets geografi (Dai m.fl. 1999, `dai-1999`, sammanfattningen).

**I modellen.** `klimat.py` äger regeln, världen tillämpar den. *Byggt.*

- **Astronomin är exakt**, utan kalibrerade konstanter: deklinationen
  (`solens_deklination`), solnedgångsvinkeln och dagslängden
  (`solens_upp_och_nedgang`), och instrålningen vid atmosfärens topp
  (`extraterrestrisk_stralning`) enligt FAO-56 ekv. 21–25 och 34. Modellens
  tid t = 0 är astronomisk vårdagjämning; året är tolv månader och ett dygn
  är 1/30,44 månad. Södra halvklotet får årstiden vänd av latitudens tecken.
- **Molnen är anpassade mot mätdata**: solskenskvoten n/N ur läget och
  årstiden (`solskenskvot`) är en harmonisk funktion av latitud och
  kontinentalitet, anpassad mot CRU CL 2.0-normalerna 1961–90 på 427 698
  landrutor mellan 15° och 70° (New m.fl. 2002, `new-2002`; skripten i
  `runs/solsken`). Restfelet i årsmedlet är 0,092; latituden förklarar 60 %.
- **Globalstrålningen** ur Ångström (`globalstralning`), och **PAR** som 0,433
  av den (`par_dygn`).
- **Läsare:** floran (ljusets inkomst, `population.py` via `par_dygn`),
  sömnen (gryningen väcker djuren, 0391, via `solens_upp_och_nedgang`),
  bilden (solens läge, 0306) och avdunstningen (14.4).

*Uträknat för underlaget ur `klimat.py`* (5 december; kontinentalitet 0,55):

| läge | instrålning vid toppen, årsmedel | vid marken, årsmedel (min–max) | dagslängd vid sommarsolståndet |
|---|---|---|---|
| 30° N (de gällande scenarierna) | 31,5 MJ m⁻² d⁻¹ | 17,9 (11,0–23,7) | 13,9 h |
| 48° N (modellens förval) | 25,2 | 12,9 (3,8–23,1) | 15,8 h |
| 60° N | 20,2 | 9,3 (0,8–20,5) | 18,5 h |

**Förankring.** Astronomin är FAO-56 ekvation för ekvation. Solskenskvoten
och PAR-andelen är förankrade i CRU och Lindenbergmätningarna. Kända
svagheter (i `klimat.py`): årstidens amplitud i solskenet underskattas i
maritimt klimat på mellanbredd (±0,11 mot ±0,2), och vid 25–35° tar monsunens
molniga och Medelhavets klara sommar ut varandra, så årstiden blir svag där —
just där de gällande scenarierna ligger.

**Friheter.**
- Ångströms konstanter är FAO:s förval, inte kalibrerade för platsen.
- Molnen är ett medelår: inga molniga och klara dagar, inget väder i
  strålningen. Bara regnet har slump (14.3).
- Solens gång per timme används av sömnen men inte av ljusets inkomst, som
  räknas per dygn.

> **Formler för referens.**
> ★ Instrålningen vid toppen (FAO-56 ekv. 21):
> `Ra = (24·60/π) · Gsc · dr · [ωs sin φ sin δ + cos φ cos δ sin ωs]`, MJ m⁻² d⁻¹,
> med `δ = 0,409 sin(2πJ/365 − 1,39)` (ekv. 24), `ωs = arccos(−tan φ tan δ)`
> (ekv. 25) och dagslängden `N = 24 ωs / π` (ekv. 34).
> Ångström (ekv. 35): `Rs = (0,25 + 0,50 · n/N) · Ra`. PAR = 0,433 · Rs.

## 14.2 Temperaturen

**I naturen.** Temperaturen följer solen men släpar efter: marken och
framför allt havet lagrar värme, så den varmaste månaden kommer efter
solståndet. Havets tröghet dämpar också årstidens amplitud. Köpenhamn och
Moskva ligger på samma breddgrad men har 9 mot 5,8 °C i årsmedel och 8 mot
14,5 i årsamplitud (talen ur `klimat.py`s modulbeskrivning; [källa behövs]).
Över land är eftersläpningen ändå kort: i CRU-normalerna är den 0,83–0,96
månader i alla kontinentalitetsband (modellens egen analys av `new-2002`,
0280). Med höjden faller temperaturen: i standardatmosfären 6,5 °C per
kilometer, mellan den torradiabatiska takten 9,8 och den fuktiga omkring 5
[allmän kunskap — källa behövs]. Lokalt finns motsatsen: klara nätter rinner
kall luft ned i sänkor och ger inversioner på flera grader, och sydsluttningar
är varmare än nordsluttningar — skillnader som är verkliga på hundratals meter
(`docs/varldens-skala.md` 3.2; [allmän kunskap — källa behövs]).

**I modellen.** *Byggt.*

- **Årsmedel och amplitud** härleds ur latitud och kontinentalitet en gång
  när världen skapas (`klimat.arsmedeltemperatur`, `arsamplitud`), med
  koefficienter **anpassade** mot sjutton stationer från Singapore till
  Jakutsk, höjdkorrigerade till havsnivå. Restfel 1,96 °C i medel och 2,13 i
  amplitud.
- **Eftersläpningen** är anpassad mot CRU CL 2.0 (0280): 410 213 landrutor,
  `lag = L0 + L1 k + L2 p + L3 k p`. Vid 48° och k 0,55 ger den 1,01 månader
  mot CRU:s 0,97.
- **Luftens temperatur** är en sinus i tiden, `T_air = T_mean + T_amp ·
  sin(2π(t − lag)/12)`, samma för hela regionen.
- **Cellens temperatur** är `T_air` minus höjden över havet gånger 6,5 °C/km
  (`lapse_rate` 0,065 per längdenhet, `World._build_T_offset`). Sänkor under
  havsnivån värms inte.
- **Dygnets spann** Tmax − Tmin är anpassat mot CRU `dtr` (`klimat.dygnsspann`,
  0278; R² 0,48). Det ger dygnets minimitemperatur till bruttoproduktionens
  temperaturramp (MOD17, 0293) och värdena till avdunstningen (14.4).

*Uträknat för underlaget:* vid 30° N blir årsmedlet 21,7 °C ± 8,2 med 0,8
månaders eftersläpning; vid 48° N 10,9 ± 12,2 med 1,0 månad; vid 60° N
0,9 ± 14,3. Höjdmodifieraren spänner omkring 0,4 °C i `oppen6-256` (57 m
relief).

**Förankring.** Vid havsnivå och 48° ger CRU 10,5 °C mot modellens 10,9, och
amplituden 12,1 mot 12,2 (0280). Kända svagheter (i `klimat.py`): maritim
amplitud på hög latitud underskattas (Bergen 6,8 mot formelns 3,9), och
kontinentalitet nära 1 vid ekvatorn extrapolerar. Modellens höst var varmare
än CRU-rutornas (september 19,9 mot 14,0 °C, mätt i 0278 före 0280:s
omanpassning).

**Friheter.**
- Kontinentaliteten är en fri scenarioparameter (0,55), inte en följd av
  avståndet till havet.
- Ingen dygnsgång i lufttemperaturen; ingen variation mellan år; inget väder.
- Marktemperaturen saknas: allt som läser temperatur (även nedbrytningen,
  kapitel 16.3) läser luftens.
- Ingen kalluftsdränering, ingen sluttningsriktning (*Förslag*, väntar enligt
  `docs/geologin-och-vattnet.md` 9).
- Ingen snö och ingen tjäle: vintern under noll påverkar bara takterna.
- Världsfältets tillväxtgrind (`T0`, `T1`) läses bara av diagnostiken;
  floran har en egen ärftlig grind (rättelse 30 november, geologin 3).

**Vägval.** Latituden var en gång ett fält över cellerna, med trettio grader
mellan pol och ekvator över några kilometer. Den föll i 7013 och 7018: jordens
verkliga gradient ger 0,11 grader över 38 km. Latituden ska inte återinföras
som cellfält (`docs/varldens-skala.md` 3.1, *Falsifierat*).

> **Formler för referens.**
> ★ `T(t, cell) = T_mean + T_amp · sin(2π(t − lag)/12) − 0,0065 · z_m`
> med `T_mean = 25,93 − 49,20 x + k(4,83 − 50,35 x)`, `x = (φ/100)²`, och
> `T_amp = (4,51 + 21,73 k) · sin|φ|` (anpassade; °C, φ i grader, z i m).

## 14.3 Regnet

**I naturen.** Varm luft kan bära mer vattenånga, omkring 7 % mer per grad
(Clausius–Clapeyron) [allmän kunskap — källa behövs], men hur mycket som
faller beror på vad som lyfter luften: konvektion, fronter och berg. När
fuktig luft tvingas uppför ett berg kyls den och regnar ut; nederbörden
ökar därför med höjden. Dura m.fl. (2024) mätte denna höjdgradient i Frankrike
och fann i medel över 23 massiv i Alperna 4,7 % per 100 m på vintern och
2,8 % på sommaren (`dura-2024`, s. 2592, tabell 3 s. 2593); gradienten är
större vid massivens kanter än inuti (sammanfattningen). På läsidan blir det
regnskugga. Nederbörden är också intermittent: den faller på ett begränsat
antal dagar, och blöta dagar följer gärna på blöta [allmän kunskap — källa
behövs]. Nederbörden går dåligt att förutsäga ur latituden: Sahara och
monsun-Indien ligger båda kring 20° N och skiljer tre tusen millimeter
(`klimat.py`; [källa behövs]); i modellens egen mätning förklarade läget bara
26 % av spridningen i CRU (0266).

**I modellen.** *Byggt* (0275, 0277, 0282, 0283).

- **Årssumman** är världens egen parameter, `nederbord_mm_ar` = 551 mm,
  medianen i CRU CL 2.0 för 46–50° N och kontinentalitet 0,45–0,65 (4 817
  rutor; p10–p90 391–1 049 mm). Den härleds inte ur positionen.
- **Årstiden** är tolv månadsandelar ur samma rutor (`nederbord_manadsandel`,
  0282): topp i juni, minimum i mars och oktober, kvoten mellan blötaste och
  torraste månad 2,0. Andelarna interpoleras linjärt mellan månadernas mitt.
- **Regndagarna**: varje dygn regnar det med sannolikheten 134/365,25 (CRU
  `rd0`, median för läget), och dagens mängd är dygnets medel delat med den
  sannolikheten. Det ger 3–6 mm per regndag, i linje med CRU:s 3,1–5,7.
  Dagarna dras oberoende ur vädrets eget frö (`vader_fro`), och samma väder
  gäller i hela regionen.
- **Orografin**: per cell multipliceras regnet med `1 + 0,038 · z/100 m`
  (`nederbord_hojdgradient`), medlet av Duras vinter- och sommarvärde.
  Månadsbasen normeras så att årssumman över land blir 551 mm.

*Mätt (0282)*: med CRU:s årstid i stället för den gamla regeln faller mer av
regnet under vinterhalvåret, när avdunstningsbehovet är litet, och sparas i
marken till våren. Floran växte 60–90 % och vattendragen kom tillbaka.

**Förankring.** Årssumma, årstid och regndagar är CRU-medianer för läget;
orografin är Duras medel. I `oppen6-256` ger orografin omkring 2 % skillnad
mellan topp och dal.

**Friheter.**
- **Klimatets två lägen:** nederbörden, regndagarna, luftfuktigheten och
  vinden (14.4) är förvalen för 46–50° N, medan de gällande scenarierna ligger
  vid 30° N och får sin temperatur och strålning därifrån. Regionen har alltså
  ett mellaneuropeiskt regn i ett subtropiskt solklimat. Inget scenario sätter
  nederbörden för sitt läge.
- Regndagarna är oberoende (ingen Markovkedja; "regnperioder saknar källa",
  0277), och skurens mängd är densamma alla regndagar i en månad.
- Ingen regnskugga (den kräver en vindriktning), ingen snö.
- Duras gradient gäller Alpernas massiv på delregional skala; här används den
  på en kulle om 50 m.

**Vägval.** Nederbörden följde först temperaturen, "fördubbling per tio
grader", med Clausius–Clapeyron som motivering. Det gav kvoten 5,4 mellan
blötaste och torraste månad med toppen i juli, mot CRU:s 2,0. Clausius–Clapeyron
styr luftens kapacitet, inte nederbördens årstid; regeln ersattes av CRU:s
profil i 0282. Orografin var först +60 % på världens högsta punkt oavsett höjd,
alltså skalfri; den blev en absolut gradient i 0283.

> **Formler för referens.**
> `P(t, cell) = P_bas · andel(t) · (1 + 0,038 · z_m/100) · 1[regndag] / p_dag`,
> med `p_dag = 134/365,25` och `P_bas` normerad så att årssumman över land är
> 551 mm.

## 14.4 Luftens törst

**I naturen.** Avdunstning kräver energi och en luft som kan ta emot ångan:
det går åt 2,45 MJ för att avdunsta en millimeter vatten över en kvadratmeter
vid 20 °C, och ångan måste föras bort av vinden från en luft som inte redan är
mättad (FAO-56, `allen-1998`, s. 1–4). Strålning, temperatur, luftfuktighet
och vind är därför de fyra storheter som bestämmer hur törstig luften är.
Penmans kombinationsekvation förenar energibudgeten med ångtransporten, och
Monteith lade till växtytans motstånd [allmän kunskap — källa behövs för
Penman 1948 och Monteith 1965]. FAO-56 gjorde Penman–Monteith till
standardmetoden för referensavdunstningen ET₀: avdunstningen från en tänkt
gräsyta, 0,12 m hög, med ytmotståndet 70 s/m och albedot 0,23, välvattnad och
helt täckande (s. 15). ET₀ är luftens törst, oberoende av vad som faktiskt
växer; den verkliga avdunstningen är ET₀ gånger en växt- eller markfaktor,
begränsad av hur mycket vatten som finns (kapitel 15.2). Kvoten mellan
nederbörd och ET₀ skiljer fuktiga klimat från torra [allmän kunskap — källa
behövs].

**I modellen.** *Byggt* (0278, 0284). `klimat.et0_dygn` räknar FAO-56
Penman–Monteith (ekv. 6) en gång per världspass för hela regionen
(`World.et0_mm_dygn`):

- **Temperaturen** är dygnsmedlet; Tmax och Tmin är medlet ± halva det
  anpassade dygnsspannet (14.2).
- **Ångtrycket** ur den relativa luftfuktigheten per kalendermånad,
  `luftfuktighet_manad` (65–86 %, CRU `reh`, 0284).
- **Vinden** per kalendermånad ur CRU `wnd` på 10 m (3,0–4,1 m/s), omräknad
  till 2 m med FAO ekv. 47 (× 0,748).
- **Strålningen** är Ångströms globalstrålning (14.1), med nettostrålningen
  enligt ekv. 37–40 och markvärmeflödet noll per dygn (ekv. 42). Trycket
  följer höjden (ekv. 7–8).

ET₀ har fyra läsare: den bara markens avdunstning (`1,20 · ET₀`, kapitel
15.2), sjöarnas (`1,05 · ET₀`), transpirationen och vattnets pris för
växterna (`ET₀ · 1000 / WP*` kg vatten per kg torrsubstans, 0279). Därtill
läser bruttoproduktionen luftens ångtrycksbrist ur samma fuktighet (MOD17,
0293).

*Mätt och uträknat:* vid 48° N ger modellens klimat 849 mm per år (0284). Vid
30° N, där de gällande scenarierna ligger, ger samma formel med samma
månadsfuktighet och vind omkring 1 400 mm per år (uträknat för underlaget),
alltså 2,5 gånger regnet.

**Förankring.** Kontroll mot CRU (0278, `runs/dtr/et0_mot_cru.py`): vid 48° och
k 0,55 ger formeln 736 mm/år med CRU:s egen temperatur, spann och fuktighet;
modellens klimat gav då 865 mm, eftersom dess höst var för varm. Efter 0280
och 0284 är modellens värde 849 mm.

**Friheter.**
- Fuktigheten och vinden är förvalen för 46–50° N, även vid 30° N (14.3).
- ET₀ är ett tal för hela regionen; höjd, sluttningsriktning och
  skuggning ändrar den inte per cell.
- Dygnsspannet är anpassat mot läget men saknar torrhet och höjd, som styr
  det mest (R² 0,48).
- VPD till bruttoproduktionen räknas på dygnsmedlets mättnadstryck; MOD17
  använder dagsljusets medel, som är högre (kommentar i `world.py`).

**Vägval.** Avdunstningen drevs först av en kalibrerad konstant gånger
tillväxtens temperaturgrind. Med ET₀ (0278) blev den bara markens potentiella
avdunstning omkring 1 000 mm mot 530 mm regn, och floran svalt tills vattnets
pris också fick komma ur ET₀ (0279).

> **Formler för referens.**
> ★ FAO-56 Penman–Monteith (ekv. 6), mm/dygn:
> `ET₀ = [0,408 Δ (Rn − G) + γ · 900/(T + 273) · u₂ · (es − ea)] / [Δ + γ(1 + 0,34 u₂)]`
> Δ ångtryckskurvans lutning (kPa/°C), Rn nettostrålning och G markvärmeflöde
> (MJ m⁻² d⁻¹), γ psykrometerkonstanten (kPa/°C), T °C, u₂ vind på 2 m (m/s),
> es − ea ångtrycksbristen (kPa).
> Energi: 1 mm avdunstat = 2,45 MJ m⁻².

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 14.1 | Solens bana och dagslängden över året vid 30, 48 och 60° | diagram | `klimat.solens_upp_och_nedgang`, `extraterrestrisk_stralning` | går att göra |
| 14.2 | Instrålningen vid toppen och vid marken över året, med solskenskvoten | diagram | `klimat.extraterrestrisk_stralning`, `globalstralning`, `solskenskvot` | går att göra |
| 14.3 | Temperaturens årsgång mot instrålningen: eftersläpningen synlig | diagram | `klimat.py`; CRU `tmp` i `runs/hamtat-cru` | går att göra |
| 14.4 | Eftersläpningen över land i CRU: karta eller histogram, 0,83–0,96 månader | diagram | `runs/tfas/anpassa.py`, `runs/hamtat-cru/grid_10min_tmp.dat.gz` | går att göra |
| 14.5 | Köpenhamn och Moskva: samma breddgrad, olika klimat | diagram | stationsdata saknas i repot | måste ritas (källa behövs) |
| 14.6 | Nederbördens årstid: CRU:s medianprofil mot den gamla regeln (kvot 5,4) | diagram | `WorldParams.nederbord_manadsandel`, `runs/nederbord/anpassa.py` | går att göra |
| 14.7 | Ett simulerat år av regndagar med skurarnas mängd | diagram | `World._regn_idag` med `vader_fro` | går att göra |
| 14.8 | Orografisk nederbörd: luft som lyfts över ett berg, och Duras gradient | schema | `dura-2024` tabell 3 | måste ritas |
| 14.9 | Penman–Monteith som energibudget: strålning in, värme, ånga ut, vinden som för bort | schema | — | måste ritas |
| 14.10 | ET₀ och nederbörd per månad vid 30° och 48° N: när luften är törstigast | diagram | `klimat.et0_dygn` med förvalens fuktighet och vind | går att göra |
| 14.11 | Klimatet i bilden: solens läge och dagsljus i webbklienten | bild | `viewframe.py` (`stralning_toa_MJ`), web/js | går att göra |

## Ännu inte i modellen

- Kalluftsdränering och sluttningsriktning (*Förslag*,
  `docs/varldens-skala.md` 3.2, väntar enligt geologin 9).
- Regnskugga och vindriktning.
- Snö, tjäle och marktemperatur.
- Väder: molniga och klara dagar, mellanårsvariation i temperatur, regnperioder.
- Lufttemperaturens dygnsgång (världspasset går per dygn).
- Nederbörd, fuktighet och vind för andra lägen än 46–50° N; nederbörden
  härleds inte ur positionen (beslutat: läget förklarar för lite).
- Kontinentaliteten ur avståndet till havet (öppen).

## Källor i kapitlet

I refs/: `allen-1998` (FAO-56), `new-2002` (CRU CL 2.0), `dai-1999`,
`dura-2024`, `morenocuenca-2025`, `proutsos-2022`, `noriegagardea-2021`;
indirekt `running-2015` (MOD17, ångtrycksbristen i tillväxten).

Saknas men behövs: en lärobok i klimatologi för lapse rate, inversioner och
Clausius–Clapeyron; Penman (1948) och Monteith (1965) som originalen; en källa
för stationsdata (Köpenhamn, Moskva, Bergen) som `klimat.py` nämner; en källa
för torrhetsindex (nederbörd mot ET₀); `oke-1987` finns i refs/ och kan bära
energibudgeten vid markytan och albedot om författaren vill fördjupa.
