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

---

# Fördjupning 6 december: källunderlag

*Källpass för kapitlets fördjupning. Posterna står i `book-extra.bib`.*

Sammanställt 6 december 2026. BibLaTeX-posterna står i `kap14.bib` i samma katalog.

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref eller motsvarande, men ingen text är läst. [ej verifierat mot källan] = sakpåståendet är gängse uppgift eller minneskunskap som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa formler och tal.

**Återanvända nycklar** (finns redan i `book/references.bib`, ingen ny post): `allen-1998` (FAO-56), `new-2002` (CRU CL 2.0), `oke-1987`, `dai-1999`, `dura-2024`, `morenocuenca-2025`, `proutsos-2022`, `noriegagardea-2021`. De tre första är lästa på nytt ur `refs/` för det här passet. Sidnummer i FAO-56 är pdf-filens tryckta sidhuvuden.

**Det viktigaste för kapitlet, i korthet.** (1) Modellens klimat vid 30° N är enligt Köppen en varm stäpp, BSh, 23 mm från gränsen till fuktigt subtropiskt klimat (avsnitt 6). (2) Kapitlets tal för Köpenhamn och Moskva stämmer inte med normalerna 1991–2020, och meningen blandar ihop amplitud och spann (avsnitt 2). (3) Verkligt regn är mycket ojämnare än modellens: hälften av årsregnet faller på de 12 blötaste dagarna, mot omkring 60 i modellen (avsnitt 4). (4) UNEP:s gräns för hyperarid är 0,05 i de flesta källor men 0,03 i den vanligaste datamängden (avsnitt 5).

---

## 1. Solen och årstiderna

**Solarkonstanten.** FAO-56 räknar med 0,0820 MJ m⁻² min⁻¹ (`allen-1998`, s. 41 och ekv. 21 s. 46) [läst i fulltext], vilket är 1 367 W m⁻² [egen räkning: 0,0820 · 10⁶ / 60]. Oke ger samma tal, 1 367 W m⁻², med hänvisning till Wehrli 1985 (`oke-1987`, s. 18) [läst i fulltext]. Det bästa värdet i dag är lägre: 1 360,8 ± 0,5 W m⁻² vid solminimum 2008, mätt med instrumentet TIM på satelliten SORCE, mot det tidigare vedertagna 1 365,4 ± 1,3. Skillnaden beror på ströljus i de äldre radiometrarna, inte på solen (`kopp-2011`) [läst sammanfattningen]. NASA:s faktablad anger 1 361,0 (`williams-2024`) [läst i fulltext]. Modellens tal är alltså 0,4 % för högt [egen räkning: 1 366,7 / 1 360,8], vilket saknar betydelse bredvid molnens osäkerhet.

**Lutningen, inte avståndet.** Jordaxelns lutning är 23,44°, periheliet 147,095 och apheliet 152,100 miljoner km, excentriciteten 0,0167 (`williams-2024`) [läst i fulltext]. Avståndet varierar alltså ±1,7 % kring medelvärdet [egen räkning]. FAO-56 ekv. 23, `dr = 1 + 0,033 cos(2πJ/365)`, säger att instrålningen vid atmosfärens topp är 3,3 % över medel kring nyår och 3,3 % under i början av juli (`allen-1998`, s. 46) [läst i fulltext]. Jorden är närmast solen i januari och längst bort i juli, så norra halvklotet har vinter när solen är som närmast (`nasa-2025`) [läst i fulltext; populär sida, anger ingen lutningsvinkel]. Lutningen ändrar däremot dygnsinstrålningen vid 48° N med en faktor 4,9 mellan solstånden (se tabellen).

**Solstånden vid 30° och 48° N** [egen räkning ur FAO-56 ekv. 21, 23, 24, 25 och 34, med J = 172 och J = 355; middagshöjden som 90° − φ + δ med δ = ±23,44°, en formel som inte står i FAO-56]:

| | 30° N, juni | 30° N, december | 48° N, juni | 48° N, december |
|---|---|---|---|---|
| dagslängd (h) | 13,9 | 10,1 | 15,8 | 8,2 |
| solens middagshöjd | 83,4° | 36,6° | 65,4° | 18,6° |
| instrålning vid toppen, Ra (MJ m⁻² d⁻¹) | 41,2 | 19,7 | 41,8 | 8,6 |
| vid marken, klar dag (0,75 Ra) | 30,9 | 14,8 | 31,4 | 6,5 |
| vid marken, mulen dag (0,25 Ra) | 10,3 | 4,9 | 10,5 | 2,2 |

Värt att lyfta: vid sommarsolståndet får 48° N något *mer* per dygn vid atmosfärens topp än 30° N (41,8 mot 41,2), eftersom den längre dagen väger upp den lägre solen. Skillnaden mellan breddgraderna ligger helt i vintern (8,6 mot 19,7). Årsmedlen blir 31,5 och 25,2 [egen räkning, medel över 365 dygn], samma som kapitlets tabell.

**Hur mycket når marken.** Ångströms formel i FAO-56:s form är `Rs = (as + bs · n/N) · Ra` med förvalen as = 0,25 och bs = 0,50, där as är andelen som når marken en helt mulen dag och as + bs andelen en klar dag; konstanterna varierar med luftens fukt och stoft och med solens deklination (`allen-1998`, ekv. 35, s. 50) [läst i fulltext]. FAO-56 kallar den "the Angstrom formula" och nämner inte Prescott [läst i fulltext]. Ångströms artikel är `angstrom-1924` [bara bibliografiskt belagd]. Att Prescott 1940 skrev om formeln till att utgå från instrålningen vid atmosfärens topp i stället för en klar dags strålning är gängse uppgift [ej verifierat mot källan]; Prescotts artikel gick inte att belägga bibliografiskt (se listan sist).

**Den fotosyntetiskt aktiva delen.** Bandet 0,40–0,70 µm kallas PAR därför att bladens pigment absorberar där (`oke-1987`, s. 118) [läst i fulltext]. Kapitlets tre källor för andelen (0,433; 0,446; 0,40–0,55) står kvar oförändrade; jag har inte läst om dem i det här passet.

---

## 2. Temperaturen

**Eftersläpningen.** Stine, Huybers och Fung beskriver årscykeln i yttemperaturen med en fasförskjutning mot den lokala instrålningen och en förstärkning. Utanför tropikerna är eftersläpningen i medel 56 dygn över hav (standardavvikelse 11) och 29 dygn över land (standardavvikelse 6); land beskrivs som "more rapidly adjusting" och har större utslag per enhet instrålning (`stine-2009`, s. 436) [läst i fulltext]. Det är åtta veckor mot fyra. Modellens egen analys av CRU, 0,83–0,96 månader över land, är 25–29 dygn [egen räkning] och stämmer med detta. Prescott och Collins kartlade samma sak redan 1951: kuststationer är sena i fas och inlandsbäcken tidigast, och kontinenternas västkuster är senare än östkusterna (`prescott-1951`) [läst sammanfattningen]. McKinnon m.fl. förklarar mönstret med hur länge luften har färdats över hav respektive land; det måttet förklarar 84 % av variansen i årscykeln utanför tropikerna (`mckinnon-2013`) [läst sammanfattningen]. Mekanismen i liten skala, att en vattenmassas värmetröghet dämpar och försenar årstiderna vid stranden, står hos Oke (`oke-1987`, kapitel 3 och avsnittet om sjöar) [läst i fulltext, ett stycke].

**Kontinentalitet.** Indexen har den gemensamma formen `k = m·A / sin φ + n`, där A är årsspannet mellan varmaste och kallaste månadens medeltemperatur och φ latituden; formen går tillbaka på Zenker på 1890-talet (`conrad-1946`) [läst sammanfattningen]. Gorczyńskis index är `K = 1,7 · A / sin φ − 20,4` (`gorczynski-1920` [bara bibliografiskt belagd]; formeln läst i `vilcek-2016`, ekv. 2, s. 737 [läst i fulltext]), med klasserna 0–33 % övergångsmaritimt, 34–66 % kontinentalt, 67–100 % extremt kontinentalt; formeln ger negativa tal över hav (samma ställe). Conrads index anges i litteraturen som `K = 1,7 · A / sin(φ + 10°) − 14` [ej verifierat mot källan: Conrads artikel är inte läst, och `vilcek-2016` ekv. 3 trycker formeln som `1,7[A/(sin θ + 10)] − 14`, vilket måste vara ett sättfel].

**Stationsnormaler 1991–2020** (`wmo-2023`, filen `wmo_normals_9120_TAVG.csv`) [läst i fulltext]; index [egen räkning]:

| station | latitud | höjd (m) | kallaste månad | varmaste | årsmedel | årsspann A | Gorczyński |
|---|---|---|---|---|---|---|---|
| Valentia, Irland | 51,94° N | 24 | 7,4 | 15,4 | 11,1 | 8,0 | −3 |
| Irkutsk | 52,27° N | 467 | −17,6 | 19,0 | 1,4 | 36,6 | 58 |
| Sjælsmark, Själland | 55,88° N | 28 | 1,1 | 17,3 | 8,6 | 16,2 | 13 |
| Moskva (27612) | 55,83° N | 147 | −6,2 | 19,7 | 6,3 | 25,9 | 33 |
| Kazan | 55,73° N | 116 | −10,0 | 20,5 | 5,1 | 30,5 | 42 |
| Omsk | 55,02° N | 121 | −16,9 | 19,4 | 2,3 | 36,3 | 55 |
| Brest, Bretagne | 48,45° N | 94 | 7,1 | 17,1 | 11,7 | 10,0 | 2 |
| Glasgow, Montana | 48,21° N | 697 | −9,6 | 22,2 | 6,6 | 31,8 | 52 |
| Bergen (Florida) | 60,38° N | 12 | 2,3 | 15,6 | 8,4 | 13,3 | 6 |

Stationerna är inte höjdkorrigerade. Köpenhamns egen station (Landbohøjskolen) har bara nederbörd i den sammanställda filen (661,9 mm, 113 dagar med minst 1 mm); Sjælsmark och Roskilde (8,5 °C, spann 16,1) är de närmaste med temperatur. Det tydligaste paret på samma breddgrad är Valentia och Irkutsk: 8 graders årsspann mot 37. Somrarna skiljer bara några grader (15,4 mot 19,0); hela skillnaden ligger i vintern (7,4 mot −17,6).

**Fallet med höjden.** En torr luftmassa som stiger utan värmeutbyte kyls 9,8 °C per kilometer, den torradiabatiska takten; i mättad luft frigör kondensationen värme och takten blir lägre "men inte konstant". Den uppmätta temperaturprofilen över en plats (miljögradienten) är något annat och kan se ut hur som helst (`oke-1987`, s. 51–52) [läst i fulltext]. Oke ger inget tal för den fuktadiabatiska takten på det stället. Standardvärdet 6,5 °C/km står i FAO-56 som "constant lapse rate moist air = 0.0065 K m⁻¹" i härledningen av lufttrycket (`allen-1998`, bilaga 3, ekv. 3-2; samma tal i ekv. 7) [läst i fulltext]. Det kommer ur standardatmosfären (`noaa-1976`) [bara bibliografiskt belagd; pdf:ens textlager är oläsligt].

**Kalluft och sluttningar.** Om natten kyls luften närmast marken, glider nedför sluttningarna med omkring 2–3 m/s och samlas i dalbottnen, där temperaturen då *ökar* med höjden; frostrisken är störst i de lägsta lägena, och strax ovanför kalluftssjön ligger ett "värmebälte" som av hävd används för frukt och vin (`oke-1987`, s. 178–180) [läst i fulltext]. Sluttningens riktning styr den direkta solstrålningen: en nordsluttning på 45° får mycket lite direkt sol vid dagjämningen (s. 172) [läst i fulltext]. Tal för hur många grader en dalinversion är står i Okes figur 5.13, som jag inte har kunnat läsa av.

---

## 3. Varför det regnar där det regnar

**Hadley.** George Hadley skrev 1735 att solen ensam inte kan förklara passadvindarna: uppvärmningen vid ekvatorn drar luft in från norr och söder, men den luften kommer från breddgrader där jordytan rör sig långsammare österut och blir därför efter, så att vinden blir nordostlig norr om ekvatorn och sydostlig söder om. Den uppvärmda luften stiger, flyter mot polerna i höjden, svalnar och sjunker "bortom tropikerna", där den har överskott på fart österut och ger västvindar (`hadley-1735`, s. 58–62) [läst i fulltext, OCR-text]. Hadley räknar med att ekvatorn är längre än vändkretsarna "nearly in the Proportion of 1000 to 917". Han säger ingenting om regn eller öknar.

**Den moderna bilden.** Cirkulationen som bär Hadleys namn når från ekvatorn bara till omkring 30° på vardera halvklotet, med små säsongsförskjutningar; mellanbreddernas Ferrelceller går inte att förstå som axelsymmetriska utan drivs av virvlarna (`schneider-2006`, s. 656) [läst i fulltext, inledningen]. NOAA:s lärosida anger högtrycksband kring 30° N och S och vid polerna, lågtrycksband vid ekvatorn och 50–60°, och pekar på hur många öknar som ligger längs 30° (sydvästra USA, Mexiko, norra Afrika, Australien) (`noaa-2023`) [läst i utdrag]. Mekanismen i ett led till, att sjunkande luft värms adiabatiskt (9,8 °C/km) och därför blir torr och molnfri, står hos Oke som princip (`oke-1987`, s. 51–52 och avsnittet om subsidensinversioner) [läst i fulltext], men kopplingen till ökenbältet har jag inte läst i en primärkälla utöver NOAA-sidan.

**Clausius–Clapeyron.** Mättnadsångtrycket ökar med omkring 7 % per grad vid temperaturer typiska för den lägre troposfären (α ≈ 0,07 K⁻¹; `held-2006`, ekv. 1, s. 5686) [läst i fulltext]. Men den globala nederbörden ökar i klimatmodellerna bara med omkring 2 % per grad (median 1,7), eftersom den begränsas av energibudgeten och inte av luftens kapacitet (samma artikel, avsnittet kring figur 2) [läst i fulltext]. Trenberth m.fl. säger samma sak i klartext: luftens fuktinnehåll styrs av Clausius–Clapeyron, nederbördens mängd av ytans värmebudget genom avdunstningen (`trenberth-2003`) [läst sammanfattningen]. Roe ger tumregeln att tio graders avkylning halverar luftens mättnadsinnehåll (`roe-2005`, s. 648) [läst i fulltext]. Det är precis den regel modellen en gång använde för regnets årstid, och källorna stöder kapitlets slutsats att den gäller kapaciteten, inte regnet.

**Orografiskt regn och regnskugga.** Den klassiska bilden är en bergskedja tvärs mot den förhärskande vinden: lovartsidan får mycket mer nederbörd än läsidan, och regnskuggan syns som skarpa gränser i klimat, flora och fauna (`roe-2005`, s. 646) [läst i fulltext]. Roes exempel är Sydalperna på Nya Zeeland: 2–3 m per år på västra låglandet, 11–12 m omkring 20 km på lovartsidan om vattendelaren, och under 1 m på slätten i öster (s. 649) [läst i fulltext]. För stora bergskedjor ligger maximum på lovartsluttningen, för små kullar nära krönet; regnskuggan är "one of the most confident expectations in atmospheric science", men mönstret i liten skala är svårt (s. 664–665) [läst i fulltext]. Luftens fuktinnehåll avtar med höjden med en skalhöjd på omkring 4 km i tropikerna och 2 km på höga breddgrader (s. 648) [läst i fulltext].

**Spännvidden kring 20–30° N**, årsnederbörd 1991–2020 (`wmo-2023`, `wmo_normals_9120_PRCP.csv`) [läst i fulltext]:

| station | latitud | mm per år |
|---|---|---|
| Wadi Halfa, Sudan | 21,8° N | 0,6 |
| Assuan, Egypten | 24,0° N | 2,0 |
| Kairo (flygplatsen) | 30,1° N | 24,8 |
| Adrar, Algeriet | 27,8° N | 16,7 |
| Jacobabad, Pakistan | 28,3° N | 142 |
| New Delhi (Safdarjung) | 28,6° N | 759 |
| Houston (Intercontinental) | 30,0° N | 1 317 |
| Wuhan | 30,6° N | 1 310 |
| Kolkata (Alipore) | 22,5° N | 1 813 |
| Mumbai (Santacruz) | 19,1° N | 2 502 |
| Mahabaleshwar, Västra Ghats, 1 382 m | 17,9° N | 5 883 |
| Cherrapunji, 1 313 m | 25,3° N | 11 176 |

Mumbai får 2 390 av sina 2 502 mm under juni–september [egen räkning ur månadsvärdena 526 + 920 + 561 + 384]. Roe nämner att Cherrapunji fick 26,5 m under 1860–1861 (`roe-2005`, s. 646) [läst i fulltext]. Houston och Kairo ligger på samma breddgrad som modellens region och har nästan samma temperatur som den (årsmedel 21,4 respektive 22,5 °C, kallaste månad 12,1 och 14,4, varmaste 29,5 och 29,2; modellen 21,7, 13,4 och 29,9) men 1 317 respektive 25 mm regn. Modellens 551 mm ligger mellan dem.

---

## 4. Regnets statistik

**Våta dagar följer på våta.** Gabriel och Neumann visade 1962 att en Markovkedja, där sannolikheten för regn i dag beror på om det regnade i går, passar dygnsdata från Tel Aviv och förklarar fördelningen av torra och våta perioders längd (`gabriel-1962`) [läst sammanfattningen]. Richardson byggde 1981 en vädergenerator på samma kedja med exponentialfördelade mängder, och lät temperatur och solstrålning bero på om dagen är våt eller torr (`richardson-1981`) [läst sammanfattningen]. Efterföljaren WGEN använder en första ordningens Markovkedja för förekomsten och en gammafördelning med två parametrar för mängden; en våt dag är en dag med minst 0,01 tum (0,25 mm), och de fyra parametrarna hålls konstanta inom månaden (`richardson-1984`, avsnittet "Precipitation") [läst i fulltext]. Richardson fann gammafördelningen betydligt bättre än exponentialfördelningen; för formparametern under 1 avtar tätheten med mängden, "since small amounts occur more frequently than larger amounts" (samma ställe) [läst i fulltext].

**Hur stark är uthålligheten.** WGEN:s tabell A1 ger sannolikheten för regn efter en våt dag, P(W/W), och efter en torr, P(W/D), per månad för stationer i USA. I de 139 stationer som gick att läsa maskinellt ur tabellen (1 668 stationsmånader) är medianen 0,445 efter en våt dag och 0,217 efter en torr; regn är alltså dubbelt så sannolikt dagen efter regn. I 1 666 av de 1 668 stationsmånaderna är P(W/W) större än P(W/D) [egen räkning ur `richardson-1984`, tabell A1]. Exempel ur tabellen: Birmingham, Alabama, januari 0,491 mot 0,264; Phoenix, Arizona, juni 0,313 mot 0,022 [läst i fulltext]. Modellen drar varje dag oberoende med sannolikheten 134/365 = 0,37.

**Få dagar bär årsregnet.** Vid mätstationer världen över (GHCN-Daily, stationerna i GCOS ytnät) faller hälften av årsnederbörden på de 12 blötaste dagarna, i median över stationerna; tre fjärdedelar faller på de 30 blötaste (`pendergrass-2018`, s. 11 983) [läst i fulltext]. Den blötaste dagen bär 8,4 %, de två blötaste 15 %, de fem blötaste 30 % och de fjorton blötaste 55 % (tabell 1, s. 11 984) [läst i fulltext]. Klimatmodellerna är jämnare än verkligheten: där krävs 23 dagar för halva regnet vid samma punkter (samma tabell). I modellen bakom boken har alla regndagar i en månad samma mängd, så hälften av årsregnet kräver omkring 60 av de 134 regndagarna [egen räkning, ungefärlig: hälften av dagarna, något färre eftersom sommarens regndagar bär mer]. Modellens regn är alltså omkring fem gånger jämnare fördelat än verkligt regn.

**Översikt.** Wilks och Wilby går igenom vädergeneratorernas historia och påpekar att de vanliga teknikerna "often fail to capture wholly interannual variability" (`wilks-1999`) [läst sammanfattningen]. CRU-datamängden beskriver månadsnederbördens fördelning med en gammafördelning ur medel och variationskoefficient (`new-2002`, s. 7–8) [läst i fulltext].

---

## 5. Luftens törst

**Penman och Monteith.** Penman utgick 1948 från två kända angreppssätt, ett aerodynamiskt (ångans turbulenta transport) och ett energimässigt (avdunstningen som ett sätt att göra av med instrålningen). Hans bidrag var kombinationen, som eliminerar "the parameter measured with most difficulty—surface temperature" och för första gången gjorde det möjligt att räkna avdunstningen ur vanliga väderobservationer, även i efterhand. Han fann också att gräs med gott om vatten avdunstar en bråkdel av vad öppet vatten gör, med en årstidsgång (`penman-1948`) [läst sammanfattningen]. FAO-56 beskriver det så: Penman härledde 1948 en ekvation för avdunstningen från en öppen vattenyta ur soltimmar, temperatur, fuktighet och vind, och metoden utvidgades sedan till växtytor genom motståndsfaktorer; ytmotståndet beskriver ångans väg genom klyvöppningarna, bladytan och markytan, det aerodynamiska motståndet vägen från vegetationen uppåt (`allen-1998`, s. 18–19) [läst i fulltext]. Att det var Monteith som 1965 införde vegetationens motstånd (canopy resistance) sägs i en minnesartikel (`dolman-2014`) [läst sammanfattningen]; Monteiths egen text är `monteith-1965` [bara bibliografiskt belagd].

**Referensytan.** Definitionen lyder: "A hypothetical reference crop with an assumed crop height of 0.12 m, a fixed surface resistance of 70 s m⁻¹ and an albedo of 0.23." Den liknar en vidsträckt yta av grönt gräs med jämn höjd, i tillväxt, helt skuggande marken och med tillräckligt vatten (`allen-1998`, s. 23; ekv. 6 står på s. 24) [läst i fulltext]. Skälet till en tänkt yta är att verkligt gräs skiljer sig mellan sorter och klimat. FAO:s expertmöte hölls i maj 1990 (s. 23) [läst i fulltext].

**Typiska värden**, ET₀ i mm per dygn (`allen-1998`, tabell 2, s. 8) [läst i fulltext]:

| region | svalt (~10 °C) | måttligt (20 °C) | varmt (> 30 °C) |
|---|---|---|---|
| tropiker och subtropiker, fuktigt | 2–3 | 3–5 | 5–7 |
| tropiker och subtropiker, torrt | 2–4 | 4–6 | 6–8 |
| tempererat, fuktigt | 1–2 | 2–4 | 4–7 |
| tempererat, torrt | 1–3 | 4–7 | 6–9 |

Modellens 1 400 mm per år vid 30° N är 3,8 mm per dygn och 849 mm vid 48° N är 2,3 mm per dygn [egen räkning]; båda ligger inom tabellens intervall för sin temperatur.

**Torrhetsindex.** Indexet är kvoten mellan årsnederbörden och den potentiella avdunstningen, P/PET. Torrområden (drylands) är områden med P/PET < 0,65, indelade i hyperarid (< 0,05), arid (0,05–0,2), semiarid (0,2–0,5) och torr subhumid (0,5–0,65); de täcker omkring 41 % av landytan (`feng-2013`, s. 10081–10082, med hänvisning till Middleton och Thomas 1992 och Hulme 1996) [läst i fulltext]. Atlasen själv är `middleton-1997` (andra utgåvan) [bara bibliografiskt belagd]. Observera att den mest använda datamängden, Global-AI_PET v3, sätter gränsen för hyperarid vid 0,03 i stället för 0,05, med hänvisning till samma atlas, och räknar PET som FAO-56:s ET₀ (`zomer-2022`, s. 6) [läst i fulltext]. Gränsen 0,05 eller 0,03 beror alltså på vem man läser. Att UNEP:s ursprungliga index räknade PET med Thornthwaites metod, så att klassgränserna inte är kalibrerade för Penman–Monteith, är gängse uppgift [ej verifierat mot källan].

Modellens region: 551 / 1 400 = 0,39, semiarid. Vid 48° N: 551 / 849 = 0,65, precis på gränsen mellan torr subhumid och fuktig; med CRU:s egen temperatur och fuktighet (736 mm) blir kvoten 0,75, fuktig [egen räkning].

---

## 6. Klimatklassning

**Köppen.** Systemet växte fram i tre steg: värmezonerna 1884 (`koppen-1884`, engelsk översättning `koppen-2011`), klassningen efter växtvärlden 1900 (`koppen-1900`) och den slutliga formen 1936 (`koppen-1936`) [alla bara bibliografiskt belagda, de tre originalen i andra hand ur litteraturlistor]. Den sista kartan för hand är Rudolf Geigers från 1961 (`kottek-2006`, sammanfattningen) [läst i fulltext]. Peel m.fl. räknade om kartan ur långa stationsserier, interpolerade till ett rutnät på 0,1°; 4 279 platser har både nederbörd och temperatur (`peel-2007`, s. 1636). Globalt är B-klimaten störst med 30,2 % av landytan, sedan D 24,6 %, A 19,0 %, C 13,4 % och E 12,8 %, och den vanligaste enskilda typen är varm öken, BWh, med 14,2 % (`peel-2007`, sammanfattningen och s. 1642) [läst i fulltext]. Beck m.fl. gjorde en karta med 1 km upplösning för 1980–2016 med samma kriterier (`beck-2018`) [läst i fulltext].

**Kriterierna** (`peel-2007`, tabell 1, s. 1636; samma i `beck-2018`, tabell 2, s. 5) [läst i fulltext]. MAP är årsnederbörden i mm, MAT årsmedeltemperaturen i °C, T_hot och T_cold varmaste och kallaste månadens medeltemperatur.

- **B (torrt):** MAP < 10 · P_tröskel, där P_tröskel = 2 · MAT om 70 % av nederbörden faller under vinterhalvåret, 2 · MAT + 28 om 70 % faller under sommarhalvåret, annars 2 · MAT + 14. Sommar och vinter är det varmare respektive kallare av halvåren april–september och oktober–mars.
  - **BW (öken):** MAP < 5 · P_tröskel. **BS (stäpp):** MAP ≥ 5 · P_tröskel.
  - **h (varm):** MAT ≥ 18. **k (kall):** MAT < 18.
- **C (tempererat):** T_hot > 10 och 0 < T_cold < 18. **D (kallt):** T_hot > 10 och T_cold ≤ 0.
  - **s (torr sommar):** sommarens torraste månad < 40 mm och < en tredjedel av vinterns blötaste månad. **w (torr vinter):** vinterns torraste månad < en tiondel av sommarens blötaste. **f (ingen torrtid):** varken s eller w.
  - **a (het sommar):** T_hot ≥ 22. **b (varm sommar):** inte a, och minst fyra månader över 10 °C. **c (kall sommar):** inte a eller b, och en till tre månader över 10 °C.
- B har företräde framför A, C, D och E (`beck-2018`, s. 2) [läst i fulltext].

Tre saker skiljer källorna åt. (1) Gränsen mellan C och D: Köppen 1936 satte den vid −3 °C för kallaste månaden; Peel och Beck använder 0 °C efter Russell 1931 (`peel-2007`, s. 1635; `beck-2018`, s. 2, där min textutvinning ger "a 3 °C threshold" utan minustecken) [läst i fulltext]. Kottek m.fl. behåller −3 °C (`kottek-2006`, tabell 1, s. 260) [läst i fulltext]. (2) Säsongsvillkoret för P_tröskel: Peel och Beck skriver 70 %, Kottek "at least 2/3" (`kottek-2006`, ekv. 2.1, s. 262) [läst i fulltext]. (3) Kottek skriver BS som P > 5 · P_th och BW som P ≤ 5 · P_th, med tröskeln i samma enhet (mm) och faktorn 10 för B; det är samma gränser som Peels.

**Modellens klimat vid 30° N** [egen räkning]: MAT 21,7 °C, T_cold 13,4, T_hot 29,9, MAP 551 mm.

(a) Regnet jämnt fördelat med svag topp i juni. Mindre än 70 % faller under något halvår, alltså P_tröskel = 2 · 21,7 + 14 = 57,4. Gränsen för B är 10 · 57,4 = 574 mm. 551 < 574, alltså B. Gränsen mot öken är 5 · 57,4 = 287 mm. 551 ≥ 287, alltså BS. MAT 21,7 ≥ 18, alltså h. **Klass BSh, varm stäpp.** Marginalen är liten: med 23 mm mer regn (4 %) vore klimatet inte B, och då C (0 < 13,4 < 18, T_hot > 10), utan torrtid (f) och med het sommar (a): Cfa, fuktigt subtropiskt.

(b) Minst 70 % under sommarhalvåret. P_tröskel = 2 · 21,7 + 28 = 71,4. Gränsen för B är 714 mm; 551 < 714, alltså B. Gränsen mot öken är 357 mm; 551 ≥ 357, alltså BS. **Klass BSh**, nu med god marginal (163 mm).

För fullständighetens skull: om 70 % föll under vinterhalvåret vore P_tröskel 43,4 och gränsen 434 mm, och klimatet vore inte B. Samma regnmängd är alltså stäpp om den faller på sommaren och inte stäpp om den faller på vintern, vilket är Köppens sätt att ta hänsyn till avdunstningen. Med Kotteks 2/3-villkor blir (a) och (b) desamma.

**Ett klimat med MAT 10 °C, T_cold −1, T_hot 23, 551 mm jämnt fördelat** [egen räkning]. P_tröskel = 2 · 10 + 14 = 34; gränsen för B är 340 mm; 551 > 340, alltså inte B. T_hot 23 > 10. T_cold −1 ≤ 0 ger D enligt Peel och Beck; −1 > −3 ger C enligt Köppen 1936 och Kottek. Jämnt fördelat regn (omkring 46 mm per månad) är varken s (kräver under 40 mm) eller w, alltså f. T_hot 23 ≥ 22, alltså a. **Klass Dfa enligt Peel och Beck, Cfa enligt Köppen och Kottek.** Modellens förval vid 48° N (10,9 °C, spann ±12,2, alltså −1,3 och 23,1) hamnar på samma ställe, mitt på gränsen mellan de två skolorna.

---

## 7. CRU CL 2.0

Allt ur `new-2002` [läst i fulltext].

- **Vad:** ett rutnät med månadsmedel av markklimatet över jordens landytor utom Antarktis, interpolerat ur stationsmedel "for the period centred on 1961 to 1990" (s. 1).
- **Upplösning:** 10 bågminuter, omkring 18 × 18 km vid ekvatorn; öst–väst-måttet krymper till omkring 16 km vid 30° och 9 km vid 60° (s. 23).
- **Variabler:** åtta: nederbörd, antal våta dagar, temperatur, dygnets temperaturspann, relativ fuktighet, solskenstid, markfrostdagar och vindhastighet (s. 1). Nederbörden beskrivs också med gammafördelningens parametrar, så att månadsnederbörden kan räknas ut för en given återkomsttid.
- **Stationer** (figurrubrikerna, s. 3–7): nederbörd 27 075, nederbördens variationskoefficient 18 217, temperatur 12 783, dygnsspann 10 984, våta dagar 9 128, markfrost 9 068, fuktighet 5 110, solsken 4 792, vind 3 952. Löptexten avrundar ("some 27 000", "just over 3950").
- **Metod:** utjämnande tunnplattesplines (ANUSPLIN) som funktion av latitud, longitud och höjd (s. 9).
- **Våt dag:** tröskeln 0,1 mm; normaler med 1,0 mm räknades om empiriskt (s. 6).
- **Vinden:** mäts på 2–20 m höjd, oftast 10 m där höjden är känd; ingen korrektion gjordes (s. 4).
- **Osäkerhet** (korsvalidering, s. 10–13): temperaturen "close to 1°C in all regions"; dygnsspannet 1–4 °C; våta dagar 1–4 dygn per månad; fuktighet, solsken och markfrost 10–20 % av områdets medel (3–7 procentenheter för fuktighet och solsken). Nederbörden är sämst: från under 10 % av medlet i nordöstra Nordamerika till över 50 % i områden med varierande höjd och glesa stationer, som Sydamerika och Centralasien. Vinden har det glesaste nätet och stora fel.
- **Vad rutnätet inte ser:** regnskuggor och annan lokal topografisk verkan fångas bara där stationerna är täta nog; i glesa områden visar fälten klimatet i skalan över 25–50 km (s. 10). Stationerna är glesast i kalla, torra och bergiga områden och har en slagsida mot dalbottnar (s. 24).
- **Författarnas hemvist:** New vid Oxford, Lister vid CRU, Hulme vid Tyndall Centre (båda University of East Anglia), Makin vid IWMI i Colombo (s. 1). Arbetet beställdes av IWMI (s. 24).

---

## 8. Väder mellan år

Modellen har samma klimat varje år; verklig nederbörd har det inte.

- Årsnederbördens variationskoefficient (standardavvikelsen delad med medelvärdet) är starkt kopplad till hur säsongsbetonat regnet är: där regnet är koncentrerat till en säsong slår en avvikelse under den säsongen igenom på hela året. Fördelningen av årsnederbörd är positivt sned överallt, och ett års regn säger nästan ingenting om nästa års (mycket svag autokorrelation), men det finns långa svängningar (`fatichi-2012`) [läst sammanfattningen]. Underlaget är stationsdata ur GHCN version 2 och återanalyser.
- I CRU-datamängden är månadsnederbördens variationskoefficient "closely (inversely) related to mean precipitation", så nära att medelnederbörden användes som förklaringsvariabel i interpolationen (`new-2002`, s. 10) [läst i fulltext]. Det gäller månader, inte år.
- Påståendet att öknar har mer variabelt regn än andra biom håller i stort men inte i detalj: i 328 stationer i sydvästra USA ökar variabiliteten när nederbörden minskar, men många ökenplatser är inte mer variabla än gräsmarker och tallskog, och vissa är upp till fem gånger mer variabla (`davidowitz-2002`) [läst sammanfattningen].
- Ekologisk följd: i betesmarker där årsnederbördens variationskoefficient överstiger 33 % fann en genomgång av 58 studier ingen zonal betesskada, vilket stöder tanken att växtätarnas antal där styrs av torråren och inte av betet (`vonwehrden-2012`) [läst sammanfattningen]. Det är relevant för boken eftersom modellens fauna möter samma regn varje år.
- Klassikern är Conrads genomgång från 1941 (`conrad-1941`) [bara bibliografiskt belagd].

Jag har inte lyckats läsa ett belagt tal av typen "variationskoefficienten är omkring 15 % i fuktiga klimat och över 40 % i öknar"; se listan över obelagda påståenden.

---

## Nycklar

| nyckel | läst? | avsnitt |
|---|---|---|
| `allen-1998` (befintlig) | läst i fulltext (s. 8, 18–19, 23–24, 41, 46, 50; bilaga 3) | 1, 2, 5 |
| `angstrom-1924` | ej läst | 1 |
| `beck-2018` | läst i fulltext (s. 2, 5) | 6 |
| `conrad-1941` | ej läst | 8 |
| `conrad-1946` | läst sammanfattningen | 2 |
| `davidowitz-2002` | läst sammanfattningen | 8 |
| `dolman-2014` | läst sammanfattningen | 5 |
| `fatichi-2012` | läst sammanfattningen | 8 |
| `feng-2013` | läst i fulltext (s. 10081–10082) | 5 |
| `gabriel-1962` | läst sammanfattningen | 4 |
| `gorczynski-1920` | ej läst | 2 |
| `hadley-1735` | läst i fulltext (OCR) | 3 |
| `held-2006` | läst i fulltext (s. 5686 och avsnittet kring figur 2) | 3 |
| `koppen-1884` | ej läst | 6 |
| `koppen-1900` | ej läst | 6 |
| `koppen-1936` | ej läst | 6 |
| `koppen-2011` | ej läst | 6 |
| `kopp-2011` | läst sammanfattningen | 1 |
| `kottek-2006` | läst i fulltext (s. 259–260, 262–263) | 6 |
| `mckinnon-2013` | läst sammanfattningen | 2 |
| `middleton-1997` | ej läst | 5 |
| `monteith-1965` | ej läst | 5 |
| `nasa-2025` | läst i fulltext (populär webbsida) | 1 |
| `new-2002` (befintlig) | läst i fulltext | 4, 7, 8 |
| `noaa-1976` | ej läst (pdf oläslig) | 2 |
| `noaa-2023` | läst i utdrag (webbsida) | 3 |
| `oke-1987` (befintlig) | läst i fulltext (s. 18, 51–52, 118, 172, 178–180) | 1, 2, 3 |
| `peel-2007` | läst i fulltext (s. 1633, 1635–1636, 1642) | 6 |
| `pendergrass-2018` | läst i fulltext (s. 11 980–11 984) | 4 |
| `penman-1948` | läst sammanfattningen | 5 |
| `prescott-1951` | läst sammanfattningen | 2 |
| `richardson-1981` | läst sammanfattningen | 4 |
| `richardson-1984` | läst i fulltext (omsatt kopia) | 4 |
| `roe-2005` | läst i fulltext (s. 646–649, 664–665) | 3 |
| `schneider-2006` | läst i fulltext (s. 655–656) | 3 |
| `stine-2009` | läst i fulltext (s. 435–436) | 2 |
| `trenberth-2003` | läst sammanfattningen | 3 |
| `vilcek-2016` | läst i fulltext (s. 737) | 2 |
| `vonwehrden-2012` | läst sammanfattningen | 8 |
| `wilks-1999` | läst sammanfattningen | 4 |
| `williams-2024` | läst i fulltext (faktablad) | 1 |
| `wmo-2023` | läst i fulltext (tre datafiler) | 2, 3 |
| `zomer-2022` | läst i fulltext (s. 6) | 5 |

Utan bib-post, eftersom de bibliografiska uppgifterna inte gick att kontrollera: **Prescott 1940** ("Evaporation from a water surface in relation to solar radiation", Trans. R. Soc. South Australia 64; sidorna anges som 114–118 i gängse hänvisningar och som 114–125 i en litteraturlista jag såg som sökträff; ingen Crossref-post, och Biodiversity Heritage Library släppte inte in en automatisk sökning). Russell 1931 (ur Peels litteraturlista: University of California Publications in Geography 5, 1–41) och Wehrli 1985 (ur Oke) är bara nämnda i andra hand och behövs inte.

## Kapitlets `\note{source needed ...}` som nu kan lösas

| not i kapitlet | nyckel | förbehåll |
|---|---|---|
| Ångström 1924 and Prescott 1940 | `angstrom-1924`; formeln ur `allen-1998` ekv. 35 | Ångström är inte läst; Prescott 1940 har ingen belagd post. Säkrast är att skriva "Ångström's formula" som FAO-56 gör och stryka Prescott, eller behålla namnet utan hänvisning. |
| station normals for Copenhagen and Moscow | `wmo-2023` | Talen måste ändras, se nedan. |
| a climatology textbook for lapse rates, inversions and slope climate | `oke-1987` s. 51–52 (9,8 °C/km), s. 172 (sluttningar), s. 178–180 (kalluft, dalinversion); 6,5 °C/km ur `allen-1998` bilaga 3 | "about 5 for saturated air" och "several degrees" har ingen läst källa. |
| Clausius–Clapeyron and the 7 per cent per degree | `held-2006`, s. 5686 | Löst. |
| persistence of wet days | `gabriel-1962`, `richardson-1984` (tabell A1) | Löst, med tal. |
| annual rainfall, Sahara and India | `wmo-2023` | Löst; talen i avsnitt 3. |
| Monteith 1965; Penman 1948 as the original | `penman-1948`, `monteith-1965`, `dolman-2014` | Penman läst i sammanfattning, Monteith inte alls. |
| aridity index | `feng-2013` (klassgränserna), `middleton-1997` (ursprunget), `zomer-2022` (datamängden) | Löst; se anmärkningen om 0,05 mot 0,03. |

Noten "the two positions are flagged in the model's documents as worth a decision" är ingen källfråga. Köppenräkningen i avsnitt 6 ger den dock ett namn: regionen är BSh.

## Ställen där kapitlets text inte stöds av källorna

1. **Köpenhamn och Moskva** (avsnittet Temperature). Texten säger att Köpenhamn har årsmedel 9 °C "and a swing of 8 degrees between the mean of its warmest and coldest months" och Moskva 5,8 och 14,5. Skillnaden mellan varmaste och kallaste månad är i normalerna 1991–2020 omkring 16 grader på Själland (Sjælsmark 16,2, Roskilde 16,1) och 25,9 i Moskva; 8 är alltså halva spannet (amplituden), inte spannet. Moskvas årsmedel är 6,3 °C och halva spannet 12,9, inte 5,8 och 14,5. Själlands årsmedel är 8,5–8,6. Talen i texten kan komma ur en äldre normalperiod, som jag inte har kontrollerat, men 14,5 för Moskva ser för högt ut även då. Förslag: byt till normalerna 1991–2020 och skriv spannet rakt ut, eller byt paret mot Valentia och Irkutsk (8 mot 37 grader), som är tydligare.
2. **"about 5 for saturated air"** (samma avsnitt). Oke säger bara att den mättade takten är lägre och inte konstant. Talet är rimligt som typvärde i varm luft men obelagt här.
3. **"differ by three thousand millimetres a year"** (avsnittet Rain). Vid omkring 20° N är skillnaden mellan Wadi Halfa (0,6 mm) och Mumbai (2 502 mm) 2 500 mm; mot Västra Ghats (Mahabaleshwar, 5 883 mm) nästan 5 900; och vid 25° N mellan Assuan (2 mm) och Cherrapunji (11 176 mm) över 11 000. "Three thousand" är varken fel eller rätt; ett par namngivna stationer vore bättre.
4. **Penman, sidhänvisningen.** Meningen om Penman 1948 börjar på s. 18 och fortsätter på s. 19 i FAO-56; hänvisningen bör vara s. 18–19. FAO-56 säger dessutom att Penmans ekvation gällde en *öppen vattenyta*; kapitlets mening nämner inte det, och läsaren kan tro att den gällde gräs.
5. **"John Monteith later added the resistance of the plant's own surface."** Stöds av `dolman-2014` (canopy resistance), men inte av FAO-56, som på det stället inte nämner Monteith vid namn.
6. **"compiled by Mark New and colleagues at the Climatic Research Unit"** (rutan om solen). New var vid Oxford när artikeln skrevs; av de fyra författarna var det Lister som var vid CRU. Datamängden bär CRU:s namn, så meningen går att försvara, men "Mark New and colleagues, with the Climatic Research Unit" vore riktigare.
7. **Regnets ojämnhet** (rutan om regnet). Texten redovisar som frihet att regndagarna är oberoende och att alla regndagar i en månad ger samma mängd. Källorna visar hur stor friheten är: regn är dubbelt så sannolikt efter en våt dag som efter en torr (`richardson-1984`), och hälften av årsregnet faller på 12 dagar (`pendergrass-2018`) mot omkring 60 i modellen. För avrinning och infiltration (kapitel 15) är det troligen den största förenklingen i regnet, större än oberoendet.
8. **"central European rain under a subtropical sun"** (rutan om regnet och slutavsnittet). Påståendet står sig, men Köppen ger en mer precis bild: klimatet är inte exotiskt utan en vanlig varm stäpp (BSh), 23 mm från fuktigt subtropiskt. Houston har modellens temperatur och 1 317 mm, Kairo samma temperatur och 25 mm.
9. **Solarkonstanten.** Kapitlet nämner inget tal, men modellen räknar med FAO-56:s 1 367 W m⁻², som är 0,4 % över dagens bästa värde. Bör nämnas som frihet om talet tas in i texten.

Inget i kapitlets tabell över solen motsägs: årsmedlen 31,5 och 25,2 och dagslängderna 13,9 och 15,8 timmar får jag också.

## Påståenden jag inte lyckades belägga

1. Prescott 1940: bibliografiska uppgifter, och att det var Prescott som gav Ångströms formel dess nuvarande form (kvot mot instrålningen vid atmosfärens topp). Ångström 1924 är inte läst, så jag vet inte heller hur hans egen formel såg ut eller vilka konstanter han angav.
2. Att FAO-56:s förval 0,25 och 0,50 går tillbaka på en viss mätserie.
3. Conrads kontinentalitetsindex i original: formeln `1,7 · A / sin(φ + 10°) − 14` är bara sedd i en källa med sättfel.
4. Den fuktadiabatiska temperaturtakten som tal (omkring 5–6 °C/km), och att 6,5 °C/km står i U.S. Standard Atmosphere 1976 (pdf:en gick inte att läsa; talet är belagt ur FAO-56).
5. Hur många grader en dalinversion eller en skillnad mellan syd- och nordsluttning typiskt är.
6. Att ökenbältet kring 30° beror på Hadleycellens sjunkande gren, ur en vetenskaplig primärkälla eller lärobok; bara NOAA:s lärosida är läst, och den i utdrag. Schneider 2006 belägger cellens utsträckning men talar inte om öknar i det jag läst.
7. Kopp och Lean 2011: artikelnumret (brukar anges som L01706) står inte i Crossref och är inte kontrollerat. Bara sammanfattningen är läst.
8. Gabriel och Neumann 1962: de faktiska övergångssannolikheterna för Tel Aviv.
9. Richardson 1981: att den första versionen använde exponentialfördelning står i sammanfattningen, men inga tal är lästa.
10. Monteith 1965: innehållet. Att han införde ytmotståndet vilar på Dolman m.fl. 2014 (sammanfattningen), vars post dessutom bara är kontrollerad mot OpenAlex.
11. UNEP 1992/1997: klassgränserna i original, och att UNEP räknade PET med Thornthwaites metod. Gränserna är belagda i andra hand (Feng och Fu; Zomer m.fl., som avviker med 0,03).
12. Köppen 1884, 1900 och 1936 i original; att −3 °C och faktorerna 2 · T + 0/14/28 står hos Köppen 1936 vilar på Peel, Beck och Kottek.
13. Hur många stationer Peel 2007 bygger på sammanlagt (gängse uppgift 12 396 för nederbörd och 4 844 för temperatur); jag hittade inte talen i den text jag läste.
14. Ett tal för årsnederbördens variationskoefficient i fuktiga respektive torra klimat. Fatichi m.fl. 2012 och Conrad 1941 gick inte att läsa i fulltext (förlaget svarar 403, de öppna arkiven har ingen fil).
15. Stationsnormaler för 1961–1990, den period som CRU CL 2.0 och modellens anpassningar bygger på. Alla stationstal här är 1991–2020 och alltså något varmare än modellens underlag.
16. Tryckta sidnummer i `richardson-1984` (bara en omsatt kopia är läst).

## Planetens klimat (P14, 0520–0526) — underlag för avsnittet "A climate for a whole planet"

Fört in 9 december efter P14. Talen är modellens egna och står i
`docs/geologin-och-vattnet.md` 3.1, KRONIKA 0520–0525 och rapporterna
`rapporter/2026-12-09-klimatet-ur-planeten.md` och
`rapporter/2026-12-09-klimatet-pa-fyra-platser.md`. Regionens ET₀ med
planetens klimat (1 448 mm mot 316 mm regn, kvot 0,22) och de lånade
förvalens (1 398 mot 551) räknades för boken med världens egna metoder
(figurskriptet 14-10, `varldar.py`); Köppens tröskel ur samma tal: 20 · 20,3 +
140 = 546 mm (52 % av regnet faller oktober–mars, alltså varken sommar- eller
vinterregn), ökengränsen 273.

Källorna, med det som står om dem i `refs/README.md` (lästa när de fördes in
i refs, inte granskade mot boken):

- `paradise-2022` (ExoPlaSim): godtycklig landmask och topografi, slabhav om
  50 m, T21 30–60 s per år på 8–32 trådar (s. 11). Bokens "about half a
  minute on eight processors" är modellens egen mätning (35 s per år).
- `weaver-2001` (UVic): energi- och fuktbalansmodellen använder "prescribed
  present-day winds" (s. 361).
- `sun-2006`: GCM:er ger lätt regn för ofta och kraftigt för sällan (s. 916).
- `agnew-2000`: regional regression i Medelhavet; största höjden inom 100 km
  i en riktning väger tyngre än latitud och kustavstånd (tabell 5, s. 119).
- `new-2002`: CRU CL 2.0, redan i kapitlet.

Ej belagt med källa i texten: att PlaSim kommer från Hamburg (utelämnat), och
att GCM:er i allmänhet ger rätt mönster med bara land och höjd (bara modellens
eget prov på jorden redovisas).

Figurer: 13-1 (skorpan, `13-1-planeten.py`), 14-10 (omgjord: regionen med
planetens klimat mot förvalen), 14-11 (regn och temperatur på planeten,
`14-11-planetens-klimat.py`), öppningsbilden 13 ur webbklientens rymdvy
(`tools/oppningsbild_13.sh`, 0526).
