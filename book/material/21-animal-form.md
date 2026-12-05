# 21 Djurets form — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller (främst `docs/djurens-anatomi.md`; ätandet och
farterna i `docs/synens-axlar.md` 10 och 10b; transportkostnaden i
`docs/metabolismen.md` 5).*

## Kapitlets bärande fråga

Hur får ett djur som i modellen bara är en massa och en kemi en form, med
mun, ben, hals och steg? Läsaren ska förstå att kroppens mått räknas ur
massan med allometrier ur litteraturen. Modellen läser bara några av dem.
Resten är en ritad förlaga, där varje mått är märkt som antingen modellens
storhet eller en konvention. Kapitlet ska också visa var naturen skiljer
djuren åt (ben, hals, skalle) och varför modellen ännu inte gör det.

**Regeln som bär kapitlet** (`docs/djurens-anatomi.md`, inledningen). Ett mått
som modellen läser ägs av `phenotype.py` och har en källa. Ett mått som bara
bilden läser är en konvention och står som konvention. Ingen skillnad i form
införs för att den syns. Den måste komma ur något modellen bokför.

---

## 21.1 Måtten ur massan

**I naturen.**
- **Allometri.** Ett mått som växer som `y = a · M^b` växer i proportion
  till massan bara om b = 1.
  - Vid *geometrisk likformighet* växer alla längder som M^⅓ och ytor som
    M^⅔.
  - Vid *elastisk likformighet* (McMahon 1973) växer längder långsammare och
    diametrar fortare, så att benen tål sin last.

  [allmän kunskap — källa behövs.]
- **Ytan och volymen.** Ytan växer långsammare än volymen. Därför
  förlorar små djur värme fortare per kilo (kapitel 20.4), och därför blir
  stora djurs ben relativt grövre [allmän kunskap — källa behövs].
- **Kroppens längd** skalar som M^0,359 (Silva 1998, `silva-1998`, ingen
  åtkomst; talet ur sammanfattningen).
- **Benen** blir oproportionerligt längre med storleken: benlängden
  ∝ M^0,40 och benens massa ∝ M^1,0, i 44 arter
  (`kilbourne-2013`, sammanfattningen). Alexander m.fl. 1979 fann att de
  långa benbenen skalar nära geometrisk likformighet, M^0,31–0,35
  (`alexander-1979`, ingen åtkomst; talen återgivna i
  `docs/djurens-anatomi.md` 2).
- **Små djur går hukade.** Deras skelett är längre än höjden de står på, och
  skelettets längd överskattar därför den effektiva benlängden
  (`pontzer-2007`, s. 1753, 1760). Med storleken blir benen rakare.
  Den effektiva mekaniska fördelen följer
  `log EMA = −0,56 + 0,26 log M` upp till 274 kg (`hutchinson-2021`,
  fig. 3A, efter Biewener 2005).
- **Täthet.** Ett däggdjur har ungefär vattnets täthet, omkring 1 000
  kg/m³, och flyter nästan [allmän kunskap — källa behövs].

**I modellen.** Måtten som modellen läser, *Byggt*
(`docs/djurens-anatomi.md` 1):

| mått | formel | läses av | källa |
|---|---|---|---|
| kroppsdjupet | `(M_mager_våt / ρ)^⅓`, ρ ur askandelen (`phenotype.body_depth`) | vadningen; betesytans räckvidd | geometri |
| betesytans räckvidd | `4 · kroppsdjupet` (`graze_reach_k`) | betet i dag | vald |
| bålens längd | ur förlagan (`phenotype.balens_langd_m`), 16 / 27 cm vid 0,4 / 2 kg | flockens kollisionsgräns (0381) | förlagan, konvention |
| ögats höjd | ur förlagans hållning (`phenotype.ogonhojd_m`), 0,08 / 0,13 / 0,19 m stående vid 0,3 / 1 / 2 kg | sikten genom bladen (0375, 0380) | förlagan + Pontzer |
| munnens bredd | `8,6 · M^0,36` mm | bara budgeten i skugga (instrument) | Illius & Gordon 1987 |
| ätplatsens räckvidd | `0,5 · (M/60 kg)^⅓` m | bara budgeten i skugga | svag |
| travfarten | `1,09 · M^0,222` m/s | bara budgeten i skugga | Heglund & Taylor 1988 |
| vapnets massa | `0,03 · predation · M_mager` | kostnaden, striden | massa utan form |

- **Massan som ritas** är ramens massa. Det är toppmassan vid
  referensfettet 8 %, alltså samma storhet som svälten mäts mot (kapitel
  20.5). Skelett, steg, mun och räckvidd följer ramen. Omfånget följer det
  som finns i bålen just nu: den magra delen, fettet och fostret.
- **Ett avmagrat djur** blir smalare men inte kortare.

*Räknat* ur förlagan (`djurets_forlaga.kropp`):

```
M, kg          0,2    0,4    1,0    2,0    4,0
bålen, cm     12,6   15,9   21,6   27,2   34,3
höften h, cm   4,9    6,8   10,4   14,5   20,1
steget, cm    18,5   23,6   32,5   41,5   53,0
halsen, cm     1,8    2,8    4,8    7,1   10,5
munnen, mm     4,8    6,2    8,6   11,0   14,2
räckvidd, cm   7,5    9,4   12,8   16,1   20,3
travfart, m/s  0,76   0,89   1,09   1,27   1,48
```

**Förankring.**
- Kroppsdjupet är ren geometri ur massa och täthet. Det är "den enda
  djupskala i modellen som inte är vald" (`phenotype.body_depth`).
- Höftens höjd: Pontzer, se 21.3.
- Bålens längd ur förlagan, `∝ M^⅓`, ligger nära Silvas M^0,359.

**Friheter.**
- **Bålen och huvudet är konventioner.** Den magra volymens fördelning på
  delarna (bål 74 %, huvud 7 %, hals 3 %, ben 14 %, svans 2 %) är tagen
  efter katten, och bålens proportioner 1 : 0,40 : 0,36 är valda
  (`djurets_forlaga.KONV`).
- **Densiteten i förlagan** är 1 000 kg/m³, kroppen räknad som vatten.
- **Fettet ligger i bålen.**
- **`graze_reach_k` = 4 är valt.**
- **Måtten skalar bara med massan.** Två lika tunga djur har samma form
  utom hullet, vapnet och skelettet (21.4).

**Vägval.** Skalningsrevisionen efter 0222 fann att varje härledd term skalade
rätt men att varje konstant som kalibrerats vid en kroppsstorlek var massfri,
och att alla sådana gynnade det lilla djuret (`docs/metabolismen.md` 13). Därför
sätts nya mått som allometrier från början.

> **Formler för referens.**
> ★ y = a · M^b; längder ∝ M^⅓ vid geometrisk likformighet.
> Kroppsdjup = (M/ρ)^⅓.

---

## 21.2 Munnen och räckvidden

**I naturen.**
- **Munnens bredd sätter tuggan.** Illius & Gordon mätte framtändernas
  bredd hos 32 betande idisslare i British Museums samling, från bergsrörbock
  (30 kg) till vattenbuffel (1 200 kg). Bredden är `8,6 · W^0,36` mm och
  förklarar 84,8 % av variansen (`illius-1987`, s. 991). Clutton-Brock &
  Harvey ger `8,0 · M^0,33` för 26 hovdjur (`cluttonbrock-1983`, valfri bok,
  återgiven i `illius-1987`, inledningen).
- **Små djur klarar sig på kortare bete.** Illius & Gordons modell visar att
  tuggans storlek och energibehovet skalar olika med kroppen, så små djur
  kan leva på kortare gräs än stora. Det förklarar betessuccession och
  betesfacilitering (`illius-1987`, sammanfattningen). På mycket kort gräs
  är munnens bredd den enda obegränsade dimensionen, och då skalar intaget
  som den (s. 993).
- **Tuggan och tiden** (`shipley-1994`, sammanfattningen):
  - den största tuggan skalar som M^0,72;
  - tiden att bita av den är 0,015 min oberoende av massan;
  - den högsta intagstakten ∝ M^0,71, samma skalning som energibehovet.

  Tackor på 62 kg på rörsvingel tog som mest 91,5 mg per tugga och 5,61 g
  torrsubstans i minuten (`szymczak-2020`).
- **Höjden delar upp födan.** Bladens massa per tugga ökar med höjden i
  akaciornas kronor: 0,35 / 0,56 / 0,59 g vid 0,5 / 1,5 / 2,5 m i Tshokwane
  (`woolnough-2001`, tabell 2). Giraffer som når över de andra
  bladätarna slipper konkurrensen (`cameron-2007`). I fält skiljer höjden
  dock bara giraffen från de mindre (`dutoit-1990`, saknas,
  sammanfattningen).
- **Skallen och födan.** I 70 nu levande däggdjur har insektsätarna långa
  käkar, rovdjuren medellånga till korta och växtätarna korta käkar.
  Skillnaden sitter i hävstängerna. Växtätarna har hög mekanisk fördel för
  både tuggmuskeln och tinningmuskeln. Rovdjuren har låg för tuggmuskeln och
  hög för tinningmuskeln (`moralesgarcia-2021`, sammanfattningen).

**I modellen.**
- **Betet i dag** (*Byggt*, `Agent._svept_yta`, `docs/metabolismen.md` 3).
  Djuret betar av en kapsel `A = 2rL + πr²`:
  - `r = 4 · kroppsdjupet` (omkring 0,45 m vid 2 kg);
  - `L` är födosökets bansträcka (21.3).

  Det ätbara är bladen, minus en refug vid skottets bas (0261).
- **Munnen och ätplatsens räckvidd** finns bara i *budgeten i skugga*
  (0252), ett instrument som räknar vad ätandet skulle kosta i tid utan att
  styra något:
  - munnen `b = 8,6 · M^0,36` mm;
  - räckvidden `r_n = 0,5 · (M/60)^⅓` m;
  - tuggan `min(s_max, ρ · b²)`;
  - intagstakten `s / (0,015 min + s/R_tugg)`.
- **Två vågräta räckvidder.** Betesytans räckvidd (0,45 m vid 2 kg) och
  ätplatsens `r_n` (0,16 m) skiljer sig nästan tre gånger. Bara den första
  styr. När ätplatsmodellen byggs utgår `graze_reach_k`.
- **Tänderna.** Vapnet `predation` är tändernas skärpa. Skärande tänder
  maler inte, så fiberjäsningen gånger `1 − predation` (0241, *Byggt*).
  Kosten `diet` styr smältningen men ingen kroppsdel.
- **Status:**
  - ätplatsmodellen och ätandet (`docs/synens-axlar.md` 10b): *Förslag*;
  - tuggningen: *Beslutat* att den räknas, formen *Förslag*;
  - räckvidden uppåt `z_r`: *Förslag*, källa saknas.

*Mätt:*
- **0252** (`runs/p252`): med tuggan som biomassan under munnen kunde
  faunan inte äta. Den åtkomliga massan i egen cell var 6–8 g/m², tuggan
  under 0,5 mg och betet rymdes inte i den vakna tiden. Felet var aptiten
  och var djuren stod, inte mattan.
- **28 november** (`runs/atplats-geometri/probe.py`): kronorna täcker
  cellen, och mattan är rätt modell vid modellens täthet. Munnen fylls
  först vid omkring 75 g/m² åtkomligt hos ett djur på 2 kg. Modellens orörda
  mark har 12–41, så världen ligger i den glesa regimen, där intaget är
  proportionellt mot tätheten.

**Förankring.**
- Munnen ur Illius & Gordon; tuggans exponent och bittiden ur Shipley.
- `R_tugg` ≈ 70 g/min vid 62 kg är löst ur tackornas tid per tugga. Det
  är en liten skillnad mellan två tal och därför **känsligt**.
- Kontrollen åt andra hållet håller: 5,61 g/min skalat som M^0,71 ger
  0,49 g/min vid 2 kg. Ätplatsmodellen gav 0,50.

**Friheter.**
- **Illius & Gordons regression gäller 30–1 200 kg** och är förlängd till
  modellens 0,2–4 kg, mer än en tiopotens utanför materialet. Den gäller
  dessutom idisslare och inte smådäggdjur.
- **`r_n` är svagt förankrad**: mjölkgetters foderplatser upp till 55 cm
  från mitten, och getens vikt (60 kg) är antagen.
- **Ätplatsens halvvinkel, 10°,** är ett antagande (användaren 25
  september).
- **Skallen ritas bredare med vapnet**, och det är en konvention.
  Rovdjurets kortare nos är struken (Morales-García).

**Vägval.**
- Förlagan gav först rovdjuret en kortare nos, efter antagandet att betare
  har lång nos och rovdjur kort. Källan visade motsatsen för växtätarna, och
  ritningen rättades (`docs/djurens-anatomi.md` 4.8).
- Ätplatsmodellen (tuggan räknad mot plantorna) föreslogs i 0252 och
  återkallades 28 november, när plantgeometrin mättes.

> **Formler för referens.**
> ★ Munnens bredd b = 8,6 · M^0,36 mm (Illius & Gordon 1987).
> Intagstakt I = s / (t_bit + s/R_tugg), t_bit = 0,015 min (Shipley m.fl. 1994).
> Betesyta A = 2rL + πr².

---

## 21.3 Benen och farten

**I naturen.**
- **Farten och steget** (Heglund & Taylor, löpband, 16 arter från 30 g möss
  till 200 kg hästar; `heglund-1988`, sammanfattningen, ekv. 1, tabell 3):
  - Lägsta, föredragna och högsta uthålliga fart i trav och galopp skalar
    alla som ungefär M^0,2, och skillnaden mellan mus och häst är nio
    gånger.
  - Den föredragna travfarten är `1,09 · M^0,222` m/s.
  - Stegfrekvensen skalar som ungefär M^−0,15 (`3,35 · M^−0,130` steg/s vid
    föredragen trav).
  - Inom traven stiger frekvensen med farten. I galopp ökar den bara omkring
    10 % när farten fördubblas, så där växer farten genom steglängden.
  - Energin per kilo och steg är densamma för alla storlekar, 5,0 J vid
    föredragen trav.
- **Benlängden styr kostnaden, inte farten.**
  - Den effektiva benlängden förklarar 98 % av transportkostnaden mellan
    arter. Pontzers LiMb-modell: kostnaden per meter ∝ 1/benlängd, och
    skattningen över 28 arter är `90,28 · L_E^−0,77` J kg⁻¹ m⁻¹ med L_E i cm
    (`pontzer-2007`, ekv. 1, sammanfattningen).
  - Bakbenets längd förklarar bara 16 % av toppfarten hos 32 springande
    arter, och kvoten mellanfot/lårben ingenting (`garland-1993`,
    sammanfattningen).
  - Christiansen fann i 76 springande arter (minst 3,4 kg) ingen allometri
    för toppfarten (`christiansen-2002`, s. 695). Hans slutsats: djuren
    optimerar inte för toppfart, som de sällan använder, utan för rörelsens
    kostnad (sammanfattningen).
- **Toppfarten planar ut.** Över 100 kg planar den absoluta toppfarten ut
  och faller sedan. Sambandet är krökt. Morfologin optimerar kostnaden i
  marschfart, medan toppfarten har flera morfologiska lösningar
  (`hutchinson-2021`, s. 5).
- **Långa ben har ett pris.**
  - Långa segment ger låg effektiv mekanisk fördel. Giraffen går med 0,34
    och måste ta ut mer muskelkraft per kilo (`basu-2021`).
  - Längre ben har större tröghet, vilket ger sämre acceleration
    (`kilbourne-2013`).
  - Bland gnagare har bara de grävande byggt om de övre benen. Övriga sätt
    att röra sig ryms i en generalists byggnad (`hedrick-2020`).
- **Hur långt djur går.** Dagsvandringen är `1,038 · M^0,25` km/dygn över
  76 arter, och rovdjuren går 4,4 gånger längre än andra (`garland-1983`,
  ekv. 1–3).

**I modellen.** Tre "farter" som inte ska förväxlas (*Byggt*;
`docs/synens-axlar.md` 10, `docs/varldens-skala.md` 2.2,
`docs/metabolismen.md` 5):
- **Marschfarten** (0219), `v = 1 200 cellbredder/mån · (M_mager/2 kg)^0,2`.
  - Den är riktad förflyttning vid full gas, ett **dygnsmedel**: omkring
    0,4 km/dygn vid 2 kg. Den är ingen gångart.
  - Exponenten 0,2 är Heglund & Taylors. Konstanten ligger tre tiopotenser
    under travfarten, eftersom den räknar netto över tiden.
  - Den gås i delsteg om högst 3 celler (högst åtta), och djuret stannar
    vid vatten djupare än kroppen.
- **Födosökets bansträcka** (0223), `4 340 cellbredder/mån · (M/1,2 kg)^0,25`,
  alltså 1,4 km/dygn. Den skalar som Garlands dagsvandring. Den sätter
  betesytan och rörelsens kostnad, men den flyttar inte djuret.
- **Travfarten** (Heglund & Taylor) läses bara av budgeten i skugga och ger
  steglängden i förlagan. Klientens gångcykel drivs av den tillryggalagda
  sträckan (`docs/bilden.md` 13.2).
- **Vad som sänker farten.** Avmagring (`weakness`) och skada
  (`funktionell_andel`) sänker marschfarten. Skadan sänker också
  bansträckan, och därmed betet (kapitel 20.7).
- **Kursen.** `mobility` styr kursens persistens, inte farten.
- **Inget drag skiljer två lika tunga djurs ben eller fart åt**
  (`docs/djurens-anatomi.md` 4.7).

*Mätt:*
- **0219:** faunan överlevde för första gången. Utan delsteg hamnade djuren
  i vatten 53 % av tickarna, med delsteg 8 %.
- **0221:** halverad marschfart halverade beståndet.
- **Med timtick** (`runs/p0392/t92_s1.txt`, `oppen6`): djurens verkliga
  förflyttning är p50 3 m netto och 10 m bana per dygn. Det är långt under
  den notionella bansträckan, eftersom djuren mest står och betar inom sin
  cell.

**Förankring.**
- Steglängden vid föredragen trav är `λ = v/f = 0,325 · M^0,352` m, *räknad*
  ur Heglund & Taylor ekv. 1 och tabell 3 (ekv. 2 är oläslig i pdf:en). Den
  är 41,5 cm vid 2 kg.
- **Höftens höjd** är `h = 0,104 · M^0,472` m (0380). Den är en regression,
  *räknad* i log–log över de sju däggdjuren 0,2–74 kg med mätt höfthöjd i
  Pontzers tabell 1 (s. 1754; råtta, katt, hund, get, ren; r² = 0,98). Utan
  häst och elefant, som ligger utanför modellens massor; med dem blir
  exponenten 0,40.
  - Råttan på 0,20 kg har 4,9 cm, och kurvan ger 4,9.
  - Katten på 4 kg har 22 cm, och kurvan ger 20.
- **Exponenten** 0,472 ligger över Kilbourne & Hoffmans 0,40. Det speglar
  att små djur står hukade.

**Friheter.**
- **Benets längd är λ/2.** Den följer av konventionerna svängvinkel ±30°
  och stödfas 0,5 av steget. Benlängden mot steglängden står inte i källan.
- **Kurvan under 0,2 kg är extrapolerad** (1,2 cm vid 10 g), eftersom råttan
  är enda punkten under 4 kg.
- **Inga gångarter:** ingen övergång mellan trav och galopp och ingen
  toppfart. Flykten går i samma fart.
- **Ingen mekanisk fördel, ingen muskelkraft per kilo och ingen tröghet** i
  modellen. Priset för långa ben har ännu ingen plats.
- **`v_travel_ref` = 1 200** är ett nettotal, kalibrerat som en tredjedel av
  bansträckan (en slingrande bana). Bansträckans 4 340 är kalibrerad mot vad
  energimodellen redan betalade för, och valdes som "rätt för en liten
  växtätare" (`agent.py`, kommentaren vid `v_travel_ref`).

**Vägval.**
- **Före 0219** löstes farten ur en kraftbalans med massfria dragkonstanter.
  Den gav fart ∝ M^0,95: en unge på 0,1 kg rörde sig en fyrtiondel så fort
  som en vuxen. Ersatt av allometrin.
- **Före 0380** stod höften på λ/2, och djuret var högbent "nära
  dvärgantilopernas byggnad". Pontzers höfthöjd sänkte ögat, och därmed
  ändrades sikten genom bladen (mätt i 0380).

**Förslag: benens längd som ärftligt drag** (`docs/djurens-anatomi.md` 6, inte
byggt).
- **Nyttan** är en lägre kostnad per meter. Ett 20 % längre ben sparar
  omkring 0,7 % av energin, eftersom förflyttningen bara är 3,5–4,8 % av
  kostnaderna.
- **Priset som går att härleda** är blodtrycket. Huvudet över hjärtat
  kräver 77 mmHg per meter. Vänster kammare drar `4,08 · M^0,12` % av
  vilometabolismen, 4,5 % vid 2 kg (`seymour-2025`).
- **Priset som saknas** är mekanisk fördel och tröghet.
- **Regeln:** draget byggs inte förrän det har ett pris, eftersom ett drag
  med bara nytta driver benen mot sin övre gräns.

> **Formler för referens.**
> ★ Föredragen travfart v = 1,09 · M^0,222 m/s; stegfrekvens f = 3,35 ·
> M^−0,130 steg/s; steglängd λ = v/f = 0,325 · M^0,352 m (Heglund & Taylor 1988).
> Höftens höjd h = 0,104 · M^0,472 m (räknat ur Pontzer 2007, tabell 1).
> Marschfart ∝ M^0,2; bansträcka ∝ M^0,25 (Garland 1983).

---

## 21.4 Förlagan

**I naturen.**
- **Kroppsplanen.** Ett litet däggdjur har bål, huvud, hals, fyra ben i tre
  leder och en svans. Det är katten i Wikimedia Commons schema "Scheme cat
  anatomy" (CC BY-SA 2.5), som förlagan följer.
- **Huvud och hals följer benen hos hovdjuren** (`belyaev-2025`). Hos
  mega-växtätarna är huvudets och halsens längd omkring 65 % av bålen och
  benens längd 85–95 %. Elefanten bryter mönstret med snabeln, med omkring
  70 % mot 140 %. En kortare hals minskar momentet vid manken.
- **Långa halsar förklaras oftast av födosöket.** Hos giraffen var målet
  troligen högt bete. Hos kamel, vadare och strutsfåglar var benen målet och
  halsen följde (`wilkinson-2012`, saknas, sammanfattningen).
- **Att hålla huvudet högt kostar.** Giraffens vänstra kammare drar 16 % av
  vilometabolismen, mot 8,9 % hos ett vanligt däggdjur av samma vikt. Med
  höjden vunnen genom halsen ensam vore det 21 %. Benen lyfter hjärtat och
  sparar energi (`seymour-2025`, sammanfattningen och fig. 1–2).

**I modellen.**
- **Varför vi ritar förlagan själva** (*Beslutat* 4 december). Floran har
  gräsplantans schema som förlaga. Något motsvarande schema för ett litet
  däggdjur fanns inte, och artiklarna om kroppens och benens proportioner
  gick inte att nå (Silva 1998, Prothero 1992, Alexander m.fl. 1979, Fischer
  m.fl. 2002). Användaren beslöt därför:
  - delarna efter kattens schema;
  - måtten ur källorna och modellen;
  - utseendet "så att det passar".

  Användaren: "Benens längd och kroppens slankhet är sannolikt knutet till
  djurets snabbhet."
- **Skriptet** `djurets_forlaga.py` räknar varje mått och ritar
  `docs/djurets-forlaga.svg` och `docs/djurens-varianter.svg`. I ritningen är
  modellens storheter blå och konventionerna grå. Bilderna spåras inte av git
  och återskapas med `python djurets_forlaga.py`.
- **Förlagan används av modellen och bilden.** Klienten
  (`web/js/djur.js`) ritar kroppen efter samma formler. Modellen läser
  bålens längd och ögats höjd ur förlagan (21.1).
- **Förlagans mått vid 2 kg** (*Beslutat*, `docs/djurens-anatomi.md` 4.3):

  | mått | värde | ur |
  |---|---|---|
  | bålens längd | 27,2 cm | 74 % av den magra volymen plus fettet, 1 000 kg/m³, proportionerna 1 : 0,40 : 0,36 |
  | höftens höjd | 14,5 cm | `0,104 · M^0,472`, Pontzer (0380) |
  | benets längd | 20,8 cm | λ/2 (konvention) |
  | steget | 41,5 cm | Heglund & Taylor |
  | benets segment | 8,1 cm bak, 7,2 cm fram | tre i sicksack, böjda till h när djuret står |
  | huvudet | 8,8 × 5,3 cm | 7 % av den magra volymen; med fullt vapen 9,0 × 6,2 |
  | halsen | 7,1 cm, Ø 3,1 cm | härledd ur betet (nedan) |
  | munnen | 11 mm | Illius & Gordon |
  | räckvidden | 16,1 cm | `phenotype.rackvidd_m` |

- **Halsen följer benen** (*Beslutat*, 4.4). Halsen är så lång att munnen
  når marken på räckvidden när djuret betar med benen böjda till 80 % av
  höften och huvudet 65° nedåt. Halsen är alltså ingen egen proportion utan
  en följd av benen, räckvidden och huvudet.
  - Förlagan ger huvud och hals 77 % och bakbenet 90 % av bålen.
  - Det ligger i samma trakt som Belyaevs hovdjur, med förbehållet att
    källans djur är stora växtätare.
- **Varianterna** (*Förslag* som bild, 4.5): storleken (`M_target`
  0,2–4,0 kg), hullet (avmagrad till fullt förråd), vapnet (`predation`
  0–1), skelettet (askandelen ger benens grovlek), samt, som hypotes, ett
  drag för benens längd (× 0,6–1,3) som inte finns i modellen.

*Mätt (räknat i förlagan):* storleken ändrar knappt proportionerna. Formens
variation i dag kommer ur hullet. Vapnet och skelettet ger detaljer som syns
bara nära kameran (4.6).

**Förankring.**
- Blått i ritningen: steget (Heglund & Taylor), höften (Pontzer), munnen
  (Illius & Gordon), räckvidden (svag), vapnets massa (metabolismen 11),
  fettet och fostret (kroppens tillstånd).
- Halsens proportion stämmer med Belyaev.
- Ingen nos-skillnad med födan (Morales-García).

**Friheter.** Allt grått i ritningen:
- densiteten och volymandelarna efter katten;
- fettet i bålen;
- bålens och huvudets proportioner;
- svängvinkeln ±30° och stödfasen 0,5;
- benets tre segment och deras grundvinklar;
- betets huk till 0,8·h och huvudets −65°;
- att askandelen gör benen grövre (√(s/0,25));
- svansen (45 % av bålen), öronen och färgen.

Därtill:
- En katt är förlaga till en växtätare. Det är en konstnärlig frihet.
- Ståplatsen räknas från bålens mitt. Räknat från framfoten hade djuret
  behövt huka till 30 %.

**Vägval.**
- Halsen var tidigare 0,30 av bålen, och djuret behövde huka till 63 % för
  att nå marken. Därav regeln att halsen följer benen.
- 0380 bytte höften från λ/2 till Pontzers uppmätta höjd.

> **Formler för referens.**
> Halsens längd = avståndet från halsroten till den punkt där munnen når
> marken på räckvidden, med benen böjda till 0,8·h och huvudet −65° (geometri
> i `djurets_forlaga.hals_ur_betet`).

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 21.1 | Förlagan med mått, blått modell och grått konvention | bild | `docs/djurets-forlaga.svg` ur `djurets_forlaga.py` (finns i huvudträdet, ritad efter 0380) | finns |
| 21.2 | Varianterna: storlek, hull, vapen, skelett och det hypotetiska benlängdsdraget | bild | `docs/djurens-varianter.svg` | finns (se motsägelse om fettets spann nedan) |
| 21.3 | Måtten mot massan, log–log: munnen, räckvidden, höften, steget, bålen och travfarten över 0,2–4 kg, med källornas datafönster | diagram | `djurets_forlaga.kropp`, `phenotype.py` | går att göra |
| 21.4 | Pontzers höfthöjd: de sju däggdjuren och regressionen, med modellens massintervall | diagram | `refs/pontzer-2007.pdf` tabell 1 (råtta 0,20 kg / 4,9 cm, katt 4,0 / 22, get 23 / 42,9, hund 26,3 / 39,0, ren 73,5 / 98,8 och fler hundar) | går att göra |
| 21.5 | Tre farter i samma skala: travfarten (m/s), marschfarten (dygnsmedel), bansträckan och den uppmätta förflyttningen med timtick | diagram | `phenotype.fardfart_m_min`, `AgentParams.v_travel_ref`, `forage_path_rate`, `runs/p0392/t92_s*.txt` | går att göra |
| 21.6 | Två vågräta räckvidder: betesytans kapsel (4·kroppsdjup) mot ätplatsens sektor (r_n, ±10°) ovanifrån | schema | `Agent._svept_yta`, `phenotype.atplats_yta_m2` | måste ritas |
| 21.7 | Halsen följer benen: betande hållning med huk 0,8·h och huvudet −65°, och med benfaktor 0,6 / 1,0 / 1,3 | schema | `djurets_forlaga.hallning(k, "bete")` | går att göra (finns delvis i varianterna) |
| 21.8 | Giraffen, elanden och "elaffen": hjärtats höjd och vänsterkammarens kostnad | schema | `refs/seymour-2025.txt` fig. 1–2 | måste ritas |
| 21.9 | Käkarnas form mot födan (insektsätare, rovdjur, växtätare) | schema | `refs/moralesgarcia-2021.pdf` | måste ritas (efter källan) |

## Ännu inte i modellen

- **Benens längd som ärftligt drag** med verklig nytta och kostnad
  (*Förslag*, anatomi 6). Byggs inte förrän priset finns: mekanisk fördel,
  tröghet och blodtryck.
- **Räckvidden uppåt `z_r`** (*Förslag*, källa saknas). Att resa sig på
  bakbenen tas inte med i första steget.
- **Ätandet ur munnen och ätplatsen** (*Förslag*, synens-axlar 10b). Det
  ersätter betesytans kapsel. Då utgår `graze_reach_k`, och de två
  räckvidderna blir en.
- **Måtten in i `phenotype.py`** när modellen läser dem (höften, halsen).
- **Gångarter och toppfart.**
- **En kropp för kosten `diet`.** Födan ger i dag ingen form.

## Källor i kapitlet

**I refs/:**
- `illius-1987`, `shipley-1994`, `szymczak-2020`: munnen och tuggan;
- `heglund-1988`, `pontzer-2007`, `kilbourne-2013`, `garland-1983`,
  `garland-1993`, `christiansen-2002`, `hutchinson-2021`, `basu-2021`,
  `hedrick-2020`: benen och farten;
- `moralesgarcia-2021`: skallen;
- `belyaev-2025` (text), `seymour-2025` (text), `cameron-2007`,
  `woolnough-2001`: halsen och höjden.

**Saknas eller ingen åtkomst:**
- `silva-1998`, `prothero-1992`, `alexander-1979`, `fischer-2002`: kroppens
  och benens proportioner, hukande små däggdjur;
- `dutoit-1990`, `wilkinson-2012`: höjdens uppdelning, halsarna;
- `cluttonbrock-1983` (bok, valfri);
- McMahon 1973 (elastisk likformighet) [källa behövs].
